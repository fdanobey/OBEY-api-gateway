//! Axum wiring for the admin identity subsystem: the three-stage auth
//! middleware, pre-auth and self-service routes, the break-glass path, the
//! [`AdminIdentity`] extractor, and the admin-only management surface
//! (admin-sso-rbac-mfa, task 7; design.md §"Component 7").
//!
//! # Middleware pipeline (stage order is part of the contract)
//!
//! 1. `csrf_check` (admin/mod.rs, commit 6278e73) already runs FIRST and
//! untouched on every admin/dashboard request — nothing here repeats or
//! weakens it. The single exact-path exemption for `/admin/auth/callback`
//! lives in `csrf_check` itself (a cross-site IdP redirect cannot carry
//! `X-Requested-With`; safety there = single-use `state` + PKCE).
//! 2. Security-mode resolution via
//! `crate::admin::auth_policy::resolve_admin_security_mode`:
//! `LoopbackOpen` / `OpenWarnedLegacy` / `OpenOptIn` pass through
//! byte-identically — no session requirement, no redirect, no auth-route
//! interference. Only `Authenticated` proceeds to stage 3.
//! 3. Session validation + RBAC ([`auth_middleware`]): break-glass Basic
//! credentials only when `admin.auth.oidc.allow_basic_fallback` is
//! explicitly true AND SSO is enabled; otherwise a valid
//! `obey_admin_session` cookie is required and every non-pre-auth route
//! is checked through `rbac::permits`. Store failures fail closed with
//! 503 — never a pass-through.
//!
//! # Unauthenticated responses
//!
//! In `Authenticated` mode a request without a session receives:
//! * browser navigation (GET/HEAD whose `Accept` prefers HTML, or omits
//! it) → 302 to the login route;
//! * every other client → 401
//! `{"error":{"type":"authentication_required","redirect":"<admin>/auth/login"}}`
//! so the SPA can route to the login view without parsing HTML.
//!
//! # Pending-MFA tickets
//!
//! The second factor never travels with the username alone: a successful
//! password check mints a single-use random ticket (server-side, hashed
//! key, 5-minute TTL, bounded map) and `/auth/mfa/verify` requires
//! `{ticket, code}` or `{ticket, recovery_code}`.
//!
//! # Cookie scope
//!
//! The session cookie path defaults to the configured `admin.path`; the
//! dashboard accepts the same cookie because it shares the
//! session-validation middleware and the cookie path is prefixed by the
//! admin path (a custom admin path keeps working; the dashboard then
//! relies on the browser sending the cookie for any path only if the
//! admin path is a prefix — default `/admin` + `/dashboard` deployments
//! get a `/`-scoped cookie via [`cookie_path_for`]).

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use axum::{
    extract::{
        rejection::JsonRejection, FromRequestParts, Request, State,
    },
    http::{header, HeaderMap, Method, StatusCode},
    middleware::Next,
    response::{IntoResponse, Redirect, Response},
    routing::get,
    Json, Router,
};
use base64::Engine as _;
use chrono::Utc;

use super::rbac;
use super::session::{
    AdminIdentity, CookieSecurity, IssueError, SessionContext, SessionService, ValidationError,
};
use super::store::{AdminAuthStoreError, LoginMethod, NewAuditEvent, Role, StoredUser};
use super::users::{
    LocalLoginError, MfaVerifyError, ProvisionError, ResetMfaError, SsoProvisionInput, UserService,
};
use crate::config::AdminOidcConfig;
use crate::config::Config;
use crate::gateway::AppState;

/// Relative paths (under the mounted admin root) of every auth route.
pub mod paths {
 /// SSO login entry (begin the authorization-code + PKCE flow).
 pub const LOGIN: &str = "/auth/login";
 /// OIDC authorization callback (exact-path CSRF exemption target).
 pub const CALLBACK: &str = "/auth/callback";
 /// Local username + password (+ TOTP) login.
 pub const LOCAL_LOGIN: &str = "/auth/local/login";
 /// TOTP second-factor verification.
 pub const MFA_VERIFY: &str = "/auth/mfa/verify";
 /// Session logout.
 pub const LOGOUT: &str = "/auth/logout";
 /// Start TOTP enrollment (session required).
 pub const MFA_ENROLL: &str = "/auth/mfa/enroll";
 /// Disable TOTP (session required).
 pub const MFA_DISABLE: &str = "/auth/mfa/disable";
 /// List the caller's own sessions.
 pub const SESSIONS: &str = "/auth/sessions";
 /// User directory management (admin only).
 pub const USERS: &str = "/auth/users";
 /// SSO settings save (admin only, revision guarded).
 pub const SETTINGS: &str = "/auth/settings";
 /// Audit event view (admin only).
 pub const AUDIT: &str = "/auth/audit";

 /// True when `path` (surface-relative) is reachable without a session.
 pub fn is_pre_auth(path: &str) -> bool {
 matches!(
 trim_trailing_slash(path),
 LOGIN | CALLBACK | LOCAL_LOGIN | MFA_VERIFY | LOGOUT
 )
 }

 fn trim_trailing_slash(path: &str) -> &str {
 let trimmed = path.trim_end_matches('/');
 if trimmed.is_empty() {
 "/"
 } else {
 trimmed
 }
 }
}

// ---------------------------------------------------------------------------
// Audit action constants (middleware-local; `users.rs` owns the rest)
// ---------------------------------------------------------------------------

/// Successful login (any method: local, SSO, recovery code, break-glass,
/// and the pre-enrollment session).
pub(crate) const AUDIT_LOGIN_SUCCESS: &str = "auth.success";
/// A peer rejected by the shared brute-force throttle.
pub(crate) const AUDIT_THROTTLED: &str = "auth.throttled";
/// An RBAC (or enrollment-gate) authorization denial.
pub(crate) const AUDIT_DENIED: &str = "auth.denied";
/// Logout.
pub(crate) const AUDIT_LOGOUT: &str = "auth.logout";
/// TOTP enrollment completed (self-service).
pub(crate) const AUDIT_MFA_ENROLLED: &str = "user.mfa_enrolled";
/// TOTP enrollment disabled (self-service).
pub(crate) const AUDIT_MFA_DISABLED: &str = "user.mfa_disabled";
/// An admin revoked another user's session.
pub(crate) const AUDIT_SESSION_REVOKED: &str = "session.revoked";
/// SSO settings saved.
pub(crate) const AUDIT_SSO_SETTINGS_UPDATED: &str = "sso.settings.updated";

// ---------------------------------------------------------------------------
// Role bridge (store ↔ rbac)
// ---------------------------------------------------------------------------

/// The store persists its own `Role` enum; the permission matrix speaks
/// `rbac::Role`. The vocabulary is identical (admin/operator/viewer), so
/// the bridge is a total mapping.
fn rbac_role(role: Role) -> rbac::Role {
 match role {
 Role::Admin => rbac::Role::Admin,
 Role::Operator => rbac::Role::Operator,
 Role::Viewer => rbac::Role::Viewer,
 }
}

/// Inverse bridge: parse the wire vocabulary into the store enum. `None`
/// for anything outside the fixed set.
fn store_role(role: &str) -> Option<Role> {
 Role::parse(role)
}

// ---------------------------------------------------------------------------
// Pending-MFA tickets (password-checked, single-use, short-lived)
// ---------------------------------------------------------------------------

/// Lifetime of a pending-MFA ticket: the TOTP (or recovery code) factor
/// must be presented within this window after a successful password
/// check, or the ticket is treated as expired.
const PENDING_MFA_TTL: std::time::Duration = std::time::Duration::from_secs(5 * 60);

/// Upper bound on simultaneously pending tickets; the oldest is evicted
/// beyond this to cap memory under a login flood (mirrors
/// `oidc.rs` `PendingFlows`).
const PENDING_MFA_CAP: usize = 1024;

/// One password-checked login waiting for its second factor.
struct PendingMfa {
    user_id: String,
    created_at: std::time::Instant,
}

/// Bounded in-memory map of pending-MFA tickets keyed by the SHA-256 of
/// the ticket value (the raw ticket never sits in a map key). Mirrors the
/// `PendingFlows` discipline in `oidc.rs`: hashed keys, TTL on take,
/// oldest-evicted cap.
#[derive(Default)]
struct PendingMfaTickets {
    tickets: Mutex<HashMap<[u8; 32], PendingMfa>>,
}

impl PendingMfaTickets {
    fn hash_ticket(ticket: &str) -> [u8; 32] {
        let mut key = [0u8; 32];
        key.copy_from_slice(
            ring::digest::digest(&ring::digest::SHA256, ticket.as_bytes()).as_ref(),
        );
        key
    }

    /// Store a ticket for `user_id`; when the map is over the cap the
    /// oldest entry is evicted first.
    fn insert(&self, ticket: &str, user_id: &str) {
        let mut tickets = lock_tickets(&self.tickets);
        if tickets.len() >= PENDING_MFA_CAP {
            if let Some(oldest_key) = tickets
                .iter()
                .min_by_key(|(_, pending)| pending.created_at)
                .map(|(key, _)| *key)
            {
                tickets.remove(&oldest_key);
            }
        }
        tickets.insert(
            Self::hash_ticket(ticket),
            PendingMfa {
                user_id: user_id.to_string(),
                created_at: std::time::Instant::now(),
            },
        );
    }

    /// Remove and return the user id for `ticket`. Expired entries are
    /// dropped, not returned: a single call consumes the entry either way,
    /// which is what makes ticket replay fail.
    fn take(&self, ticket: &str) -> Option<String> {
        let key = Self::hash_ticket(ticket);
        let mut tickets = lock_tickets(&self.tickets);
        let pending = tickets.remove(&key)?;
        if pending.created_at.elapsed() > PENDING_MFA_TTL {
            return None;
        }
        Some(pending.user_id)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        lock_tickets(&self.tickets).len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Lock the ticket map; a poisoned mutex fails closed (empty-map
/// behaviour would be a silent auth bypass, so panic instead — the same
/// discipline as `oidc.rs` `PendingFlows`).
fn lock_tickets(
    tickets: &Mutex<HashMap<[u8; 32], PendingMfa>>,
) -> MutexGuard<'_, HashMap<[u8; 32], PendingMfa>> {
    tickets.lock().expect("pending-MFA ticket map poisoned")
}

// ---------------------------------------------------------------------------
// Manager
// ---------------------------------------------------------------------------

/// Constructed in `gateway/mod.rs` from config and shared through
/// `AppState.admin_auth`. Holds the SQLite-backed services plus the OIDC
/// client when SSO is enabled. Cheap to clone (`Arc` internally).
#[derive(Clone)]
pub struct AdminAuthManager {
    sessions: SessionService,
    users: UserService,
    oidc: Option<super::oidc::OidcClient>,
    /// Password-checked logins waiting for the second factor.
    pending_mfa: std::sync::Arc<PendingMfaTickets>,
}

impl std::fmt::Debug for AdminAuthManager {
 fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
 f.debug_struct("AdminAuthManager")
 .field("store.path", &self.sessions.store().path())
 .field("sso_enabled", &self.oidc.is_some())
 .finish_non_exhaustive()
 }
}

impl AdminAuthManager {
 /// Build the manager from the loaded config: open the admin-auth store
 /// (`admin.auth.store_path`, default `./admin-auth.db` alongside the other
 /// databases), then construct the `OidcClient` when SSO is enabled.
 ///
 /// A store-open failure aborts startup (same discipline as the
 /// virtual-key store) — the admin surface must never come up without
 /// its identity store. An invalid OIDC config also aborts: validation
 /// already rejected incomplete fields at load time, so reaching
 /// `from_config` with an error means the issuer/redirect pair is
 /// unusable and failing closed is the only safe outcome.
 pub fn from_config(
 config: &Config,
 admin_path: &str,
 ) -> Result<Self, AdminAuthManagerError> {
 let store_path = config
 .admin
 .auth
 .store_path
 .clone()
 .unwrap_or_else(|| "./admin-auth.db".to_string());
 let store = super::store::AdminAuthStore::open(&store_path)
 .map_err(AdminAuthManagerError::Store)?;
 let oidc = Self::build_oidc(&config.admin.auth.oidc, &config.server.public_url, admin_path)?;
        let sessions = SessionService::new(store.clone());
        let users = UserService::new(store);
        Ok(Self {
            sessions,
            users,
            oidc,
            pending_mfa: std::sync::Arc::new(PendingMfaTickets::default()),
        })
    }

 /// Build the OIDC client when (and only when) SSO is enabled. The
 /// redirect URL is `server.public_url` + the admin path + `/auth/callback`
 /// (validation already required `public_url` when SSO is on).
 fn build_oidc(
 oidc: &AdminOidcConfig,
 public_url: &Option<String>,
 admin_path: &str,
 ) -> Result<Option<super::oidc::OidcClient>, AdminAuthManagerError> {
 if !oidc.enabled {
 return Ok(None);
 }
 let base = public_url
 .as_deref()
 .map(|url| url.trim_end_matches('/'))
 .unwrap_or_default();
 let admin_path = admin_path.trim_end_matches('/');
 let redirect_url = format!("{base}{admin_path}/auth/callback");
 let client = super::oidc::OidcClient::from_config(oidc, redirect_url)
 .map_err(AdminAuthManagerError::Oidc)?;
 Ok(Some(client))
 }

 /// The session service.
 pub fn sessions(&self) -> &SessionService {
 &self.sessions
 }

 /// The user service.
 pub fn users(&self) -> &UserService {
 &self.users
 }

 /// The OIDC client, `Some` only when SSO is enabled.
 pub fn oidc(&self) -> Option<&super::oidc::OidcClient> {
 self.oidc.as_ref()
 }

    /// The store this manager serves (audit view and admin CRUD use it).
    pub fn store(&self) -> &super::store::AdminAuthStore {
        self.sessions.store()
    }

    /// The pending-MFA ticket map (password-checked logins awaiting the
    /// second factor).
    fn pending_mfa(&self) -> &std::sync::Arc<PendingMfaTickets> {
        &self.pending_mfa
    }
}

/// Startup failure of the admin-auth manager.
#[derive(Debug, thiserror::Error)]
pub enum AdminAuthManagerError {
 #[error("admin auth store error: {0}")]
 Store(#[from] AdminAuthStoreError),
 #[error("OIDC configuration error: {0}")]
 Oidc(#[from] super::oidc::OidcError),
}

// ---------------------------------------------------------------------------
// Three-stage middleware (stage 3 lives here; stages 1-2 in admin/mod.rs)
// ---------------------------------------------------------------------------

/// Outcome of resolving the request's identity before authorization.
enum IdentityResolution {
 /// A validated session identity.
 Session(AdminIdentity),
 /// No session: the caller decides between redirect and 401.
 Unauthenticated,
 /// The identity store failed: fail closed with 503.
 StoreUnavailable,
}

/// Stage 3 of the pipeline: session validation + RBAC. Runs after
/// `csrf_check` and the security-mode resolution in
/// `admin::admin_auth_middleware` (which keeps stage 1 and 2 unchanged).
///
/// * Break-glass Basic credentials are honored ONLY when
 /// `admin.auth.oidc.allow_basic_fallback` is true (default false) AND
/// SSO is enabled; a session with `login_method = "break-glass"` is issued
/// and audited.
/// * Pre-auth routes (`/auth/login`, `/auth/callback`, `/auth/local/login`,
/// `/auth/mfa/verify`, `/auth/logout`) skip the session requirement — the
/// handlers throttle failed attempts through the shared `AdminThrottleState`.
/// * Every other route requires a valid `obey_admin_session` cookie and a
/// passing `rbac::permits(role, method, path)` check. Denials answer 403
/// `{"error":{"type":"forbidden","message":"role X lacks permission for this action"}}`.
/// * Missing/expired session: browser navigation (GET/HEAD with an
/// HTML-preferring or absent `Accept`) → 302 to the login route; every
/// other client → 401 `authentication_required` carrying the redirect.
/// * ANY store error → 503 `authentication_unavailable` + `Retry-After: 5`.
pub async fn auth_middleware(state: AppState, request: Request, next: Next) -> Response {
    let path = request.uri().path().to_string();
    let method = request.method().clone();

    // Pre-auth surface: no session requirement. Throttling happens inside the
    // handlers (they feed the SAME `AdminThrottleState` on failure).
    if is_pre_auth_path(&state, &path) {
        return next.run(request).await;
    }

    // `axum::body::Body` is `!Sync`, so no `&Request` borrow may be held
    // across an await in this function (it would make the middleware
    // future `!Send` and unregister the `FromFn: Service` impl). Only the
    // header map — which is `Sync` — is passed into the async helpers.
    match resolve_identity(&state, request.headers()).await {
        IdentityResolution::Session(identity) => {
            authorize_or_deny(&state, request, identity, next).await
        }
        IdentityResolution::Unauthenticated => {
            unauthenticated_response(&state, &method, request.headers())
        }
        IdentityResolution::StoreUnavailable => store_unavailable_response(),
    }
}

/// Does the (absolute) request path hit the pre-auth login surface? Matches
/// the configured admin path prefix plus one of the five pre-auth routes.
pub fn is_pre_auth_path(state: &AppState, absolute_path: &str) -> bool {
 let relative = relative_to_admin_root(state, absolute_path);
 paths::is_pre_auth(&relative)
}

/// Resolve the identity for one request: session cookie first, then the
/// gated break-glass Basic path. Takes `&HeaderMap` (Sync) rather than
/// `&Request`: a request borrow held across the store await would make
/// the middleware future `!Send`.
async fn resolve_identity(state: &AppState, headers: &HeaderMap) -> IdentityResolution {
 // Break-glass (design: only when explicitly enabled AND SSO on).
 if let Some(identity) = break_glass_identity(state, headers).await {
 return IdentityResolution::Session(identity);
 }
 let Some(cookie) = session_cookie_value(headers) else {
 return IdentityResolution::Unauthenticated;
 };
 let now = Utc::now();
 let sessions = state.admin_auth.sessions().clone();
 let validate = tokio::task::spawn_blocking(move || sessions.validate(&cookie, &now));
 match validate.await {
 Ok(Ok(identity)) => IdentityResolution::Session(identity),
 Ok(Err(ValidationError::Store(_))) => IdentityResolution::StoreUnavailable,
 Ok(Err(_)) => IdentityResolution::Unauthenticated,
 Err(error) => {
 tracing::error!(
 error = %error,
 "Admin session validation task failed; failing closed"
 );
 IdentityResolution::StoreUnavailable
 }
 }
}

/// Break-glass Basic credentials → admin identity, when the operator
/// explicitly enabled the fallback AND SSO is enabled. Issues a session
/// with `login_method = break-glass` and audits the login.
async fn break_glass_identity(state: &AppState, headers: &HeaderMap) -> Option<AdminIdentity> {
 let (enabled, allow_fallback, username_env, password_env) = {
 let config = state.config.read().await;
 let auth = &config.admin.auth;
 (
 auth.oidc.enabled,
 auth.oidc.allow_basic_fallback,
 auth.username_env.clone(),
 auth.password_env.clone(),
 )
 };
 if !(enabled && allow_fallback) {
 return None;
 }
 let auth_header = headers
 .get(header::AUTHORIZATION)
 .and_then(|value| value.to_str().ok())?;
 let encoded = auth_header.strip_prefix("Basic ")?;
 let credentials = base64::engine::general_purpose::STANDARD
 .decode(encoded)
 .ok()
 .and_then(|decoded| String::from_utf8(decoded).ok())?;
 let (user, pass) = credentials.split_once(':')?;
 let expected_username = resolve_env_credential(username_env.as_deref())?;
 let expected_password = resolve_env_credential(password_env.as_deref())?;
 // Constant-time comparison, mirroring `admin::constant_time_eq`.
 if !constant_time_eq(user.as_bytes(), expected_username.as_bytes())
 || !constant_time_eq(pass.as_bytes(), expected_password.as_bytes())
 {
 return None;
 }
 // Credentials accepted: issue a break-glass session. The operator gets a
 // dedicated admin-role user row (`break-glass` usernames are namespaced
 // so they never collide with an SSO/local account) created on first use.
 let username = format!("break-glass:{expected_username}");
 let store = state.admin_auth.store().clone();
 let username_for_row = username.clone();
 let user_row = {
 let row = spawn_store(move || {
 store.create_or_get_user(&username_for_row, Some("Break-glass operator"), Role::Admin)
 })
 .await;
 match row {
 Ok((user, _created)) => user,
 Err(_) => return None,
 }
 };
 let method = LoginMethod::BreakGlass;
 let context = SessionContext {
 source_ip: crate::admin::admin_request_peer_ip(headers),
 user_agent: headers
 .get(header::USER_AGENT)
 .and_then(|value| value.to_str().ok())
 .map(str::to_string),
 };
 let now = Utc::now();
 let sessions = state.admin_auth.sessions().clone();
 let issue = tokio::task::spawn_blocking(move || {
 sessions.issue(&user_row, method, &context, false, &now)
 });
 let issued = match issue.await {
 Ok(Ok(issued)) => issued,
 _ => return None,
 };
    let peer = crate::admin::admin_request_peer_ip(headers)
        .unwrap_or_else(|| "unknown".to_string());
    // M5: break-glass logins are persisted too, not tracing-only.
    audit_event(
        state,
        NewAuditEvent {
            actor: Some(expected_username.clone()),
            method: Some(method.as_str().to_string()),
            action: Some(AUDIT_LOGIN_SUCCESS.into()),
            detail: Some(format!("method={}", method.as_str())),
            source_ip: Some(peer),
        },
    )
    .await;
    tracing::info!(
        target: "audit",
        action = AUDIT_LOGIN_SUCCESS,
        actor = %expected_username,
        method = "break-glass",
        outcome = "success",
        "Admin break-glass authentication succeeded"
    );
 Some(AdminIdentity {
 username: expected_username,
 role: Role::Admin,
 login_method: LoginMethod::BreakGlass,
 session_hash: issued.token_hash,
 })
}

/// Read an expected credential from the environment. A set-but-empty
/// variable fails closed (matches `admin::admin_auth_middleware`).
fn resolve_env_credential(env_var: Option<&str>) -> Option<String> {
 let env_var = env_var?;
 match std::env::var(env_var) {
 Ok(value) if value.is_empty() => None,
 Ok(value) => Some(value),
 Err(_) => None,
 }
}

/// Authorize a resolved identity through the RBAC matrix and run the
/// handler on success; emit the denial audit event otherwise.
async fn authorize_or_deny(
    state: &AppState,
    request: Request,
    identity: AdminIdentity,
    next: Next,
) -> Response {
    let path = request.uri().path().to_string();
    let method = request.method().clone();
    let relative = relative_to_admin_root(state, &path);
    let role = rbac_role(identity.role);
    // M4: enrollment gate first — a pre-enrollment session reaches only
    // the enrollment surface, regardless of the role's RBAC rights.
    if !is_pre_enrollment_path_allowed(&method, &relative)
        && session_is_pre_enrollment(state, &identity).await
    {
        return mfa_enrollment_forbidden(state, request, identity, &relative).await;
    }
    // M7: the admin-scoped session-management paths outrank the
    // unclassified-path fallback (which denies GETs for every role).
    if !admin_session_management_permits(&role, &method, &relative)
        && !rbac::permits(role, &method, &relative)
    {
        return deny_with_audit(state, request, identity, role, &relative, &method).await;
    }
    let mut request = request;
    request.extensions_mut().insert(identity);
    next.run(request).await
}

/// M4 enrollment-gate denial: 403 `mfa_enrollment_required` plus the
/// standard persisted denial audit (actor = session username).
async fn mfa_enrollment_forbidden(
    state: &AppState,
    request: Request,
    identity: AdminIdentity,
    relative: &str,
) -> Response {
    let (mut parts, _body) = request.into_parts();
    parts.extensions.insert(identity);
    let actor = crate::admin::admin_request_actor_from_parts(&parts);
    tracing::warn!(
        target: "audit",
        action = AUDIT_DENIED,
        actor = %actor,
        path = %relative,
        outcome = "denied",
        "Pre-enrollment session denied outside the enrollment surface"
    );
    let detail = format!("{} {} (mfa_enrollment_required)", parts.method, relative);
    let peer = crate::admin::admin_request_peer_ip(&parts.headers)
        .unwrap_or_else(|| "unknown".to_string());
    let event = NewAuditEvent {
        actor: Some(actor),
        method: Some("session".into()),
        action: Some(AUDIT_DENIED.into()),
        detail: Some(detail),
        source_ip: Some(peer),
    };
    let store = state.admin_auth.store().clone();
    if let Err(error) = spawn_store(move || store.insert_audit_event(&event)).await {
        tracing::error!(error = %error, "Denial audit insert failed");
        return store_unavailable_response();
    }
    mfa_enrollment_required_response()
}

/// Does the request's session carry the pre-enrollment restriction? The
/// marker is the persisted `login_method = "pre-enrollment"` on the
/// session row (surfaced as [`LoginMethod::PreEnrollment`] by
/// validation); the user row is authoritative on top, so finishing
/// enrollment lifts the restriction on the next request without
/// re-login. A store failure fails closed: the session stays restricted.
async fn session_is_pre_enrollment(state: &AppState, identity: &AdminIdentity) -> bool {
    if identity.login_method != LoginMethod::PreEnrollment {
        return false;
    }
    let store = state.admin_auth.store().clone();
    let username = identity.username.clone();
    match spawn_store(move || store.get_user_by_username(&username)).await {
        Ok(Some(user)) => !user_totp_enrolled(&user),
        Ok(None) => false,
        Err(error) => {
            tracing::error!(error = %error, "Pre-enrollment probe failed; failing closed");
            true
        }
    }
}

/// True when the route is on the pre-enrollment allow-list: the enroll
/// route, logout, and the own-sessions read (the SPA boot probe).
fn is_pre_enrollment_path_allowed(method: &Method, relative: &str) -> bool {
    let trimmed = relative.trim_end_matches('/');
    match *method {
        Method::POST => matches!(trimmed, paths::MFA_ENROLL | paths::LOGOUT),
        Method::GET | Method::HEAD => trimmed == paths::SESSIONS,
        _ => false,
    }
}

/// True when the user has a usable TOTP enrollment (enabled AND a
/// non-empty sealed seed — the same shape as the session service's
/// private `TotpEnrolled` check).
fn user_totp_enrolled(user: &StoredUser) -> bool {
    user.totp_enabled && user.totp_enc.as_deref().is_some_and(|seed| !seed.is_empty())
}

/// The admin-scoped session-management routes (M7): listing or revoking
/// ANOTHER user's sessions. These paths are not in the RBAC table (yet);
/// until the table lands they are authorized here: admin only. The
/// handlers re-check the role, so this only needs to outrank the
/// unclassified-path fallback (which denies GETs for every role).
fn admin_session_management_permits(role: &rbac::Role, method: &Method, relative: &str) -> bool {
    if !is_admin_session_management_path(relative) {
        return false;
    }
    let _ = method;
    matches!(*role, rbac::Role::Admin)
}

/// True for the two admin-scoped session-management path shapes.
fn is_admin_session_management_path(relative: &str) -> bool {
    admin_session_management_target(relative).is_some()
}

/// Extract `(username, optional session id)` from an admin-scoped
/// session-management path, or `None` when the path is not one.
fn admin_session_management_target(relative: &str) -> Option<(String, Option<String>)> {
    let trimmed = relative.trim_end_matches('/');
    let rest = trimmed.strip_prefix("/auth/users/")?;
    match rest.rsplit_once("/sessions") {
        Some((username, "")) => Some((username.to_string(), None)),
        Some((username, id)) if id.starts_with('/') => {
            Some((username.to_string(), Some(id.trim_start_matches('/').to_string())))
        }
        _ => None,
    }
}

/// RBAC denial with the standard tracing + persisted audit event. The
/// session identity is inserted into the request parts first so
/// `admin_request_actor_from_parts` prefers the session username over
/// the Basic header (B2 scope: this middleware persists its own denial
/// events; `emit_admin_audit` is unchanged).
async fn deny_with_audit(
    state: &AppState,
    request: Request,
    identity: AdminIdentity,
    role: rbac::Role,
    relative: &str,
    method: &Method,
) -> Response {
    let (mut parts, _body) = request.into_parts();
    parts.extensions.insert(identity);
    let actor = crate::admin::admin_request_actor_from_parts(&parts);
    tracing::warn!(
        target: "audit",
        action = AUDIT_DENIED,
        actor = %actor,
        role = %role,
        method = %method,
        path = %relative,
        outcome = "denied",
        "Admin RBAC denial"
    );
    // Persist the denial; a store failure here fails closed (503) rather
    // than serving a mutation whose denial record could not be written.
    if let Some(failure) = audit_insert_failure(state, parts, actor).await {
        return failure;
    }
    forbidden_response(&role)
}

/// Insert the denial audit event; returns a 503 response when the store
/// that must persist the audit trail is unavailable. Takes the request
/// parts by value: a `&Request` borrow held across the store await would
/// make the middleware future `!Send` (`axum::body::Body` is `!Sync`).
async fn audit_insert_failure(
 state: &AppState,
 parts: axum::http::request::Parts,
 actor: String,
) -> Option<Response> {
 let store = state.admin_auth.store().clone();
 let peer = crate::admin::admin_request_peer_ip(&parts.headers)
 .unwrap_or_else(|| "unknown".to_string());
 let event = NewAuditEvent {
 actor: Some(actor),
 method: Some("session".into()),
 action: Some("auth.denied".into()),
 detail: Some(format!(
 "{} {}",
 parts.method,
 relative_to_admin_root(state, parts.uri.path())
 )),
 source_ip: Some(peer),
 };
 match spawn_store(move || store.insert_audit_event(&event)).await {
 Ok(_) => None,
 Err(error) => {
 tracing::error!(error = %error, "Denial audit insert failed");
 Some(store_unavailable_response())
 }
 }
}

/// Run a store operation on the blocking pool.
async fn spawn_store<T, F>(task: F) -> Result<T, AdminAuthStoreError>
where
 F: FnOnce() -> Result<T, AdminAuthStoreError> + Send + 'static,
 T: Send + 'static,
{
 super::store::spawn_store_task(task).await
}

/// Surface-relative path for the RBAC matrix. `rbac::classify` already
/// strips a leading `/admin` or `/dashboard` segment, so passing the
/// absolute path is correct for both surfaces; the helper exists so the
/// audit detail logs the relative form too.
fn relative_to_admin_root(state: &AppState, absolute_path: &str) -> String {
 let admin_path = state
 .config
 .try_read()
 .map(|config| config.admin.path.clone())
 .unwrap_or_else(|_| "/admin".to_string());
 let admin_path = admin_path.trim_end_matches('/');
 absolute_path
 .strip_prefix(admin_path)
 .unwrap_or(absolute_path)
 .to_string()
}

/// Path scope for the session cookie.
///
/// The dashboard shares the session cookie when it is mounted, so the
/// scope must cover both mounts. Scope rules, in order:
/// * `dashboard.enabled == false` → the admin path only (the tightest
/// correct scope: nothing else reads the cookie);
/// * the admin path already prefixes the dashboard path (e.g. admin at
/// `/panel` + dashboard at `/panel/tools`) → the admin path;
/// * otherwise the longest shared *segment* prefix of the two paths —
/// `/` for the default `/admin` + `/dashboard` deployment (two mounts
/// that genuinely share nothing but the root), a shared parent like
/// `/tools` for `/tools/admin` + `/tools/dashboard`.
///
/// `Path=/` is therefore only ever the union scope of two mounts that
/// share no narrower prefix, never a default.
pub fn cookie_path_for(admin_path: &str, dashboard_path: &str, dashboard_enabled: bool) -> String {
    let admin = admin_path.trim_end_matches('/');
    if !dashboard_enabled {
        return admin.to_string();
    }
    let dashboard = dashboard_path.trim_end_matches('/');
    if admin == dashboard {
        return admin.to_string();
    }
    if dashboard.starts_with(&format!("{admin}/")) || admin.is_empty() {
        return admin.to_string();
    }
    let mut common = String::new();
    let mut prefix_end = 0usize;
    for (a, d) in admin.chars().zip(dashboard.chars()) {
        if a == d {
            common.push(a);
            if a == '/' {
                prefix_end = common.len();
            }
        } else {
            break;
        }
    }
    if prefix_end == 0 {
        "/".to_string()
    } else if prefix_end == 1 {
        // Only the root segment is shared.
        "/".to_string()
    } else {
        // Drop the trailing '/' of the shared parent ("/tools/" → "/tools").
        common[..prefix_end - 1].to_string()
    }
}

/// The admin/dashboard mount configuration that feeds the cookie scope.
struct CookieScope {
    admin_path: String,
    dashboard_path: String,
    dashboard_enabled: bool,
}

impl CookieScope {
    async fn load(state: &AppState) -> Self {
        let config = state.config.read().await;
        Self {
            admin_path: config.admin.path.clone(),
            dashboard_path: config.dashboard.path.clone(),
            dashboard_enabled: config.dashboard.enabled,
        }
    }

    fn path(&self) -> String {
        cookie_path_for(
            &self.admin_path,
            &self.dashboard_path,
            self.dashboard_enabled,
        )
    }
}

/// The value of the `obey_admin_session` cookie, when present.
pub fn session_cookie_value(headers: &HeaderMap) -> Option<String> {
 let cookie_header = headers
 .get(header::COOKIE)
 .and_then(|value| value.to_str().ok())?;
 cookie_header
 .split(';')
 .filter_map(|pair| pair.split_once('='))
 .find_map(|(name, value)| {
 (name.trim() == super::session::SESSION_COOKIE_NAME).then(|| value.trim().to_string())
 })
}

/// Unauthenticated response (Req 1.1, M8): browser navigation (GET/HEAD
/// with an HTML-preferring or absent `Accept`) is redirected to the
/// login route; every other client gets 401 `authentication_required`
/// JSON carrying the redirect target so the SPA can route without
/// parsing HTML.
fn unauthenticated_response(state: &AppState, method: &Method, headers: &HeaderMap) -> Response {
    let admin_path = state
        .config
        .try_read()
        .map(|config| config.admin.path.trim_end_matches('/').to_string())
        .unwrap_or_else(|_| "/admin".to_string());
    let login_route = format!("{admin_path}/auth/login");
    if is_read_method(method) && accepts_html_navigation(headers) {
        // GET/HEAD browser navigation: send the user to the login route.
        // SSO-enabled deployments redirect from there to the IdP;
        // otherwise the local login page is served.
        return Redirect::to(&login_route).into_response();
    }
    authentication_required_response(&login_route)
}

/// True when the request looks like a browser navigation for an HTML
/// document (an explicit `Accept: text/html` wins; a missing `Accept` is
/// treated as navigation too, matching common browser behaviour for
/// address-bar hits). API clients that accept JSON or `*/*` fall through
/// to the 401 envelope.
fn accepts_html_navigation(headers: &HeaderMap) -> bool {
    match headers.get(header::ACCEPT).and_then(|value| value.to_str().ok()) {
        Some(accept) => {
            let accept = accept.trim();
            accept.is_empty() || accept.contains("text/html")
        }
        None => true,
    }
}

/// True for methods that never mutate server state (redirect-safe).
fn is_read_method(method: &Method) -> bool {
    matches!(*method, Method::GET | Method::HEAD)
}

/// 401 envelope for a missing/expired session (Req 1.1).
fn authentication_required_response(login_route: &str) -> Response {
    error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_required",
        "Authentication required",
    )
    .with_redirect(login_route)
}

/// 401 envelope matching the legacy Basic-auth error shape (used by the
/// `AdminIdentity` extractor rejection and the login-flow failure paths).
fn unauthorized_response() -> Response {
    error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "Authentication required",
    )
    .into_response()
}

/// 403 envelope for an RBAC denial (design error scenario 5).
fn forbidden_response(role: &rbac::Role) -> Response {
    error_response(
        StatusCode::FORBIDDEN,
        "forbidden",
        &format!("role {role} lacks permission for this action"),
    )
    .into_response()
}

/// 429 envelope for a throttled peer (mirrors `admin::throttled_response`).
fn throttled_response(remaining: std::time::Duration) -> Response {
    error_response(
        StatusCode::TOO_MANY_REQUESTS,
        "authentication_throttled",
        "Too many failed authentication attempts; retry later",
    )
    .with_retry_after(remaining)
}

/// 503 fail-closed envelope (design error scenario 4): the identity store
/// is unavailable, so no request may pass.
fn store_unavailable_response() -> Response {
    error_response(
        StatusCode::SERVICE_UNAVAILABLE,
        "authentication_unavailable",
        "Authentication backend unavailable; retry shortly",
    )
    .with_retry_after(std::time::Duration::from_secs(5))
}

/// Store-failure logging + fail-closed response in one place (m2): log
/// the failure with `context` and answer 503.
fn store_failure(context: &'static str) -> Response {
    tracing::error!(context, "Admin-auth store operation failed; failing closed");
    store_unavailable_response()
}

/// The single JSON error-envelope builder (m3): serializes to
/// `{"error":{"type","message"[,"redirect"][,...]}}` with an optional
/// `Retry-After` header.
struct ErrorEnvelope {
    status: StatusCode,
    body: serde_json::Value,
    retry_after: Option<std::time::Duration>,
}

impl ErrorEnvelope {
    fn with_retry_after(mut self, remaining: std::time::Duration) -> Response {
        self.retry_after = Some(remaining);
        self.into_response()
    }

    /// Add the login redirect to the `error` object (Req 1.1: the 401
    /// body carries `redirect`; no `Location` header, which some clients
    /// would follow automatically).
    fn with_redirect(mut self, login_route: &str) -> Response {
        if let Some(error) = self.body.get_mut("error").and_then(|error| error.as_object_mut()) {
            error.insert("redirect".into(), serde_json::json!(login_route));
        }
        self.into_response()
    }

    /// Add one extra field to the `error` object (e.g. the pending-MFA
    /// ticket on the `mfa_required` challenge, or validation details).
    fn with_extra(mut self, key: &'static str, value: serde_json::Value) -> Response {
        if let Some(error) = self.body.get_mut("error").and_then(|error| error.as_object_mut()) {
            error.insert(key.into(), value);
        }
        self.into_response()
    }
}

impl IntoResponse for ErrorEnvelope {
    fn into_response(self) -> Response {
        let mut builder = Response::builder()
            .status(self.status)
            .header(header::CONTENT_TYPE, "application/json");
        if let Some(remaining) = self.retry_after {
            builder = builder.header(header::RETRY_AFTER, remaining.as_secs().max(1).to_string());
        }
        let body = serde_json::to_string(&self.body).unwrap_or_default();
        builder
            .body(axum::body::Body::from(body))
            .unwrap_or_else(|_| {
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    [(header::CONTENT_TYPE, "application/json")],
                    serde_json::to_string(&serde_json::json!({
                        "error": {
                            "message": "Authentication backend unavailable; retry shortly",
                            "type": "authentication_unavailable"
                        }
                    }))
                    .unwrap_or_default(),
                )
                    .into_response()
            })
    }
}

/// The one true JSON error envelope (m3): `{"error":{"type","message"}}`
/// plus optional `redirect` (401) and `Retry-After` (429/503).
fn error_response(status: StatusCode, type_: &'static str, message: &str) -> ErrorEnvelope {
    ErrorEnvelope {
        status,
        body: serde_json::json!({
            "error": { "type": type_, "message": message }
        }),
        retry_after: None,
    }
}

/// Constant-time byte comparison (mirrors `admin::constant_time_eq`).
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
 if a.len() != b.len() {
 // Still do work proportional to max length to avoid a length-based
 // timing leak (same discipline as the existing Basic-auth path).
 let max_len = a.len().max(b.len());
 let mut _acc: u8 = 1;
 for i in 0..max_len {
 let x = a.get(i).copied().unwrap_or(0);
 let y = b.get(i).copied().unwrap_or(0);
 _acc |= x ^ y;
 }
 return false;
 }
 let mut acc: u8 = 0;
 for (x, y) in a.iter().zip(b.iter()) {
 acc |= x ^ y;
 }
 acc == 0
}

// ---------------------------------------------------------------------------
// AdminIdentity extractor
// ---------------------------------------------------------------------------

/// Extractor reading the [`AdminIdentity`] request extension installed by
/// [`auth_middleware`]. Rejects with 401 when the middleware did not run
/// (or the route is mounted outside the auth pipeline).
impl<S> FromRequestParts<S> for AdminIdentity
where
 S: Send + Sync,
{
 type Rejection = Response;

 fn from_request_parts(
 parts: &mut axum::http::request::Parts,
 _state: &S,
 ) -> impl std::future::Future<Output = Result<Self, Self::Rejection>> + Send {
 let result = parts
 .extensions
 .get::<AdminIdentity>()
 .cloned()
 .ok_or_else(unauthorized_response);
 std::future::ready(result)
}}

/// Synthetic identity for the credential-free open modes (`LoopbackOpen`,
/// `OpenWarnedLegacy`, `OpenOptIn`), installed as a request extension by
/// `admin::admin_auth_middleware` on its pass-through path. The mode
/// resolution already decided the request is authorized; this only lets
/// identity-extractor handlers (the SPA's `auth/sessions` boot probe and
/// the audit actor helpers) answer instead of rejecting with 401 and
/// trapping the panel behind the login gate. Never persisted, never
/// issued as a session, and carries no cookie.
pub fn open_mode_identity() -> AdminIdentity {
 AdminIdentity {
  // "anonymous" preserves the documented open-mode audit actor
  // (`admin_request_actor` fallback); the identity exists only to
  // satisfy the extractor, not to attribute a person.
  username: "anonymous".to_string(),
  role: Role::Admin,
  login_method: LoginMethod::OpenMode,
  session_hash: String::new(),
 }
}

// ---------------------------------------------------------------------------
// Route handlers (pre-auth, self-service, admin-only)
// ---------------------------------------------------------------------------

/// Build the auth sub-router. Mounted by `admin::admin_routes` INSIDE the
/// same `route_layer(admin_auth_middleware)` as every other admin route so
/// stage 1 (csrf) and stage 2 (security mode) apply unchanged; stage 3
/// skips the session requirement for the pre-auth routes.
pub fn routes() -> Router<AppState> {
 Router::new()
 .route(paths::LOGIN, get(login_handler))
 .route(paths::CALLBACK, get(callback_handler))
 .route(paths::LOCAL_LOGIN, axum::routing::post(local_login_handler))
 .route(paths::MFA_VERIFY, axum::routing::post(mfa_verify_handler))
 .route(paths::LOGOUT, axum::routing::post(logout_handler))
 .route(paths::MFA_ENROLL, axum::routing::post(mfa_enroll_handler))
 .route(paths::MFA_DISABLE, axum::routing::post(mfa_disable_handler))
        .route(paths::SESSIONS, get(sessions_handler))
        .route(
            "/auth/sessions/{id}",
            axum::routing::delete(revoke_session_handler),
        )
        // M7: admin-scoped session management (other users' sessions).
        .route(
            "/auth/users/{username}/sessions",
            get(admin_list_user_sessions_handler),
        )
        .route(
            "/auth/users/{username}/sessions/{id}",
            axum::routing::delete(admin_revoke_user_session_handler),
        )
        .route(paths::USERS, get(list_users_handler).post(create_user_handler))
 .route(
 "/auth/users/{username}",
 axum::routing::put(update_user_role_handler).delete(delete_user_handler),
 )
 .route(
 "/auth/users/{username}/mfa/reset",
 axum::routing::post(reset_mfa_handler),
 )
 .route(paths::SETTINGS, axum::routing::put(save_sso_settings_handler))
 .route(paths::AUDIT, get(audit_handler))
}

/// GET /admin/auth/login — SSO: begin the OIDC flow and redirect; local
/// (SSO disabled): serve the login page (task 8 builds the UI; until then
/// a minimal HTML stub plus the JSON contract the SPA posts to).
async fn login_handler(State(state): State<AppState>) -> Response {
 let sso_enabled = state
 .config
 .try_read()
 .map(|config| config.admin.auth.oidc.enabled)
 .unwrap_or(false);
 if sso_enabled {
 let Some(client) = state.admin_auth.oidc() else {
 return operational_error_response(
 "SSO is enabled but the OIDC client is unavailable",
 StatusCode::SERVICE_UNAVAILABLE,
 );
 };
 let attempt = client.begin_login();
 return Redirect::to(&attempt.authorization_url).into_response();
 }
 login_page_response(&state).await
}

/// Minimal local-login page (task 8 replaces the body with the SPA
/// login view). Kept deliberately small and dependency-free.
async fn login_page_response(state: &AppState) -> Response {
    let admin_path = state
        .config
        .try_read()
        .map(|config| config.admin.path.trim_end_matches('/').to_string())
        .unwrap_or_else(|_| "/admin".to_string());
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        format!(
            r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>OBEY Admin Login</title></head>
<body>
<h1>OBEY API Admin</h1>
<p>Sign in with your local admin account.</p>
<p id="enrollment-note" hidden>MFA enrollment is required before the admin panel can be used. Complete the enrollment step after signing in.</p>
<form id="login" method="post" action="{admin_path}/auth/local/login">
<label>Username <input name="username" autocomplete="username" required></label>
<label>Password <input name="password" type="password" autocomplete="current-password" required></label>
<label>TOTP code (when enrolled) <input name="totp_code" autocomplete="one-time-code"></label>
<button type="submit">Sign in</button>
</form>
<script>
// The API contract: POST JSON {{username, password, totp_code?}} to the
// same action with X-Requested-With set (CSRF contract from the admin SPA).
document.getElementById('login').addEventListener('submit', async (event) => {{
event.preventDefault();
const form = new FormData(event.target);
const payload = {{username: form.get('username'), password: form.get('password')}};
const code = form.get('totp_code');
if (code) payload.totp_code = code;
const response = await fetch(event.target.action, {{
method: 'POST',
headers: {{'Content-Type': 'application/json', 'X-Requested-With': 'XMLHttpRequest'}},
body: JSON.stringify(payload)
}});
if (response.ok) {{ location.href = '{admin_path}/'; }}
else {{
const body = await response.json().catch(() => ({{}}));
if (body.error && body.error.type === 'mfa_enrollment_required') {{
document.getElementById('enrollment-note').hidden = false;
}}
alert((body.error && body.error.message) || 'Login failed');
}}
}});
</script>
</body></html>"#
        ),
    )
        .into_response()
}

/// GET /admin/auth/callback — OIDC authorization callback (the single
/// exact-path CSRF exemption; safety = single-use state + PKCE).
async fn callback_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    axum::extract::RawQuery(query): axum::extract::RawQuery,
) -> Response {
    let peer = crate::admin::admin_request_peer_ip(&headers)
        .unwrap_or_else(|| "unknown".into());
    let Some(client) = state.admin_auth.oidc().cloned() else {
        return operational_error_response("SSO is not enabled", StatusCode::NOT_FOUND);
    };
    let params = parse_callback_query(query.as_deref());
    let Some(state_param) = params.state.clone() else {
        record_callback_failure(&state, &peer).await;
        return operational_error_response(
            "Authorization callback missing state",
            StatusCode::BAD_REQUEST,
        );
    };
    match client
        .callback(
            &state_param,
            params.code.as_deref(),
            params.error.as_deref(),
        )
        .await
    {
        Ok(result) => match provision_sso_user(&state, result.identity.email.as_deref(), &headers).await {
            Ok(user) => finish_login(&state, user, LoginMethod::Sso, Some(&headers)).await,
            Err(error) => {
                tracing::warn!(
                    target: "audit",
                    action = super::users::AUDIT_SSO_REJECTED,
                    outcome = "denied",
                    error = %error,
                    "SSO provisioning rejected the identity"
                );
                match error {
                    // M9: name the restriction (not the user's email).
                    ProvisionError::DomainNotAllowed => sso_identity_error_page(
                        StatusCode::FORBIDDEN,
                        "Sign-in failed: your account is outside the domains allowed for single sign-on. Contact your administrator if you believe this is a mistake.",
                    ),
                    _ => sso_identity_error_page(
                        StatusCode::BAD_REQUEST,
                        "Sign-in failed: your identity could not be provisioned. Contact your administrator.",
                    ),
                }
            }
        },
        Err(error) => {
            record_callback_failure(&state, &peer).await;
            tracing::warn!(
                target: "audit",
                action = super::users::AUDIT_SSO_REJECTED,
                outcome = "denied",
                error = %error,
                "OIDC callback rejected"
            );
            // M6: step-specific, operator-readable failure page.
            let oidc_config = state
                .config
                .try_read()
                .map(|config| config.admin.auth.oidc.clone())
                .unwrap_or_default();
            oidc_error_page(&oidc_config, &error)
        }
    }
}

/// Step-specific, operator-readable error page for a failed OIDC step
/// (M6). Names the failed step and — where one exists — the configured
/// endpoint/issuer involved, so an operator can tell discovery failures
/// from token-exchange or claim-validation failures. Never includes
/// tokens, codes, secrets or the raw error chain (which can carry
/// upstream response bodies).
fn oidc_error_page(config: &AdminOidcConfig, error: &super::oidc::OidcError) -> Response {
    use super::oidc::OidcError;
    let discovery_url = config
        .issuer
        .as_deref()
        .map(|issuer| format!("{}/.well-known/openid-configuration", issuer.trim_end_matches('/')))
        .unwrap_or_else(|| "<unconfigured issuer>".to_string());
    let token_endpoint = config
        .token_endpoint
        .clone()
        .unwrap_or_else(|| "<issuer-declared token endpoint>".to_string());
    let message = match error {
        OidcError::StateReplay => {
            "Sign-in failed at state validation: this login attempt has already been used or has expired. Start sign-in again."
                .to_string()
        }
        OidcError::CallbackError => {
            "Sign-in failed at the identity provider: the provider returned an error for this login attempt."
                .to_string()
        }
        OidcError::CallbackMissingParam(param) => format!(
            "Sign-in failed at the callback: the identity provider response is missing the {param} parameter."
        ),
        OidcError::Disabled => {
            "Sign-in failed: single sign-on is not enabled on this gateway.".to_string()
        }
        OidcError::Config(detail) => format!("Sign-in failed at configuration: {detail}"),
        OidcError::Discovery(_) | OidcError::DiscoveryParse(_) => format!(
            "Sign-in failed at discovery: the issuer metadata could not be loaded from {discovery_url}."
        ),
        OidcError::DiscoveryMissingEndpoint(endpoint) => format!(
            "Sign-in failed at discovery: the issuer metadata at {discovery_url} does not declare a {endpoint} endpoint."
        ),
        OidcError::TokenExchange { status } => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the identity provider answered HTTP {status}."
        ),
        OidcError::TokenExchangeNetwork(_) => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the identity provider could not be reached."
        ),
        OidcError::TokenExchangeParse(_) => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the response could not be parsed."
        ),
        OidcError::TokenExchangeMissingIdToken => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the response did not include an ID token."
        ),
        OidcError::ClientAuthRejected => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the identity provider rejected this gateway's client credentials."
        ),
        OidcError::JwksFetch(_) | OidcError::JwksParse(_) => {
            "Sign-in failed at the signing-key fetch: the identity provider's JWKS could not be loaded."
                .to_string()
        }
        OidcError::JwksKeyNotFound => {
            "Sign-in failed at signature verification: the identity provider's JWKS has no key matching the ID token."
                .to_string()
        }
        OidcError::JwksParseMalformedKey(field) => format!(
            "Sign-in failed at signature verification: a JWKS key has a malformed {field} field."
        ),
        OidcError::MalformedToken => {
            "Sign-in failed at ID-token validation: the token is not a well-formed JWT.".to_string()
        }
        OidcError::SignatureVerification => {
            "Sign-in failed at ID-token signature verification.".to_string()
        }
        OidcError::UnsupportedAlgorithm => {
            "Sign-in failed at ID-token validation: only RS256 and ES256 are supported.".to_string()
        }
        OidcError::IssuerMismatch => {
            "Sign-in failed at ID-token validation: the issuer claim does not match the configured issuer."
                .to_string()
        }
        OidcError::AudienceMismatch => {
            "Sign-in failed at ID-token validation: the audience claim does not include this client."
                .to_string()
        }
        OidcError::AuthorizedPartyMismatch => {
            "Sign-in failed at ID-token validation: the authorized party does not match this client."
                .to_string()
        }
        OidcError::Expired => {
            "Sign-in failed at ID-token validation: the token is expired.".to_string()
        }
        OidcError::IssuedInTheFuture => {
            "Sign-in failed at ID-token validation: the issued-at claim is too far in the future (check the clock skew)."
                .to_string()
        }
        OidcError::NonceMismatch => {
            "Sign-in failed at ID-token validation: the nonce does not match this login attempt."
                .to_string()
        }
        OidcError::ClientSecretMissing(env_var) => format!(
            "Sign-in failed at the token endpoint {token_endpoint}: the client secret environment variable {env_var} is not set."
        ),
    };
    sso_identity_error_page(StatusCode::BAD_REQUEST, &message)
}

/// Browser-facing SSO failure page with a caller-chosen status.
fn sso_identity_error_page(status: StatusCode, message: &str) -> Response {
    let escaped = message
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    (
        status,
        [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
        format!(
            r#"<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Sign-in error</title></head>
<body><h1>Sign-in error</h1><p>{escaped}</p></body></html>"#
        ),
    )
        .into_response()
}

/// Feed one callback failure into the shared throttle + audit trail
/// (M10): state replays, bad codes and provider error responses all
/// count against the peer like a failed password.
async fn record_callback_failure(state: &AppState, peer: &str) {
    let _ = state.admin_throttle.record_failure(peer);
    audit_event(
        state,
        NewAuditEvent {
            actor: None,
            method: Some("sso".into()),
            action: Some(super::users::AUDIT_LOGIN_FAILED.into()),
            detail: Some("callback rejected".into()),
            source_ip: Some(peer.to_string()),
        },
    )
    .await;
}

/// Query params the callback accepts (code/state/error/error_description).
#[derive(Default)]
struct CallbackQuery {
 code: Option<String>,
 state: Option<String>,
 error: Option<String>,
}

fn parse_callback_query(query: Option<&str>) -> CallbackQuery {
 let mut parsed = CallbackQuery::default();
 for pair in query.unwrap_or_default().split('&').filter(|pair| !pair.is_empty()) {
 let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
 let value = percent_decode(value);
 match key {
 "code" => parsed.code = Some(value),
 "state" => parsed.state = Some(value),
 "error" => parsed.error = Some(value),
 _ => {}
 }
 }
 parsed
}

/// Minimal percent-decoding for query values (no `+`→space: OAuth
/// form-encoding is not required for these values and the OIDC client
/// compares them literally).
fn percent_decode(value: &str) -> String {
 let bytes = value.as_bytes();
 let mut out = Vec::with_capacity(bytes.len());
 let mut index = 0;
 while index < bytes.len() {
 match bytes[index] {
 b'%' if index + 2 < bytes.len() => {
 let hex = std::str::from_utf8(&bytes[index + 1..index + 3]).ok();
 if let Some(byte) = hex.and_then(|hex| u8::from_str_radix(hex, 16).ok()) {
 out.push(byte);
 index += 3;
 continue;
 }
 out.push(bytes[index]);
 index += 1;
 }
 other => {
 out.push(other);
 index += 1;
 }
 }
 }
 String::from_utf8_lossy(&out).into_owned()
}

/// Provision the verified SSO identity as a local user row, recording
/// the request's source IP on the provisioning audit event (m1).
async fn provision_sso_user(
    state: &AppState,
    email: Option<&str>,
    headers: &HeaderMap,
) -> Result<StoredUser, ProvisionError> {
    let allowed_domains = {
        let config = state.config.read().await;
        config.admin.auth.oidc.allowed_domains.clone()
    };
    let users = state.admin_auth.users().clone();
    let input_email = email.map(str::to_string);
    let source_ip = crate::admin::admin_request_peer_ip(headers);
    let provision = tokio::task::spawn_blocking(move || {
        let input = SsoProvisionInput {
            email: input_email.as_deref(),
            display_name: None,
            source_ip: source_ip.as_deref(),
        };
        users.provision_from_sso(&input, &allowed_domains)
    })
    .await
    .map_err(|error| ProvisionError::TaskFailed(error.to_string()))?;
    provision
}

/// POST /admin/auth/local/login — username + password (+ TOTP when
/// enrolled). Failures feed the shared `AdminThrottleState`. A recovery
/// code may replace the TOTP code for users enrolled in MFA.
///
/// M1 (no factor oracle): once the user is enrolled in TOTP, a wrong
/// password AND a wrong second factor both answer the same generic 401
/// `authentication_error` envelope, and both feed the throttle. A
/// password-only login for an enrolled user answers `mfa_required` with a
/// single-use pending-MFA ticket (B1) for `/auth/mfa/verify`.
#[derive(serde::Deserialize)]
struct LocalLoginRequest {
    username: String,
    password: String,
    #[serde(default)]
    totp_code: Option<String>,
    #[serde(default)]
    recovery_code: Option<String>,
}

async fn local_login_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<LocalLoginRequest>, JsonRejection>,
) -> Response {
    let Json(payload) = match payload {
        Ok(payload) => payload,
        Err(error) => return bad_request_response(&error.body_text()),
    };
    let peer = crate::admin::admin_request_peer_ip(&headers).unwrap_or_else(|| "unknown".into());
    let users = state.admin_auth.users().clone();
    let throttle = std::sync::Arc::clone(&state.admin_throttle);
    let authenticated = users
        .local_login(&payload.username, &payload.password, &peer, throttle.as_ref())
        .await;
    let authenticated = match authenticated {
        Ok(authenticated) => authenticated,
        Err(LocalLoginError::Throttled(_)) => {
            return throttled_with_audit(&state, &peer, None).await;
        }
        Err(LocalLoginError::InvalidCredentials) => {
            return unauthorized_credentials_response()
        }
        Err(error) => {
            tracing::error!(error = %error, "Local login failed on a store error; failing closed");
            return store_unavailable_response();
        }
    };
    // TOTP second factor when the user is enrolled. A recovery code is an
    // alternative credential for that same factor (design: lost-authenticator
    // path); it is consumed transactionally on success and its failure feeds
    // the shared throttle exactly like a TOTP failure.
    if authenticated.user.totp_enabled {
        if let Some(recovery_code) = payload.recovery_code.clone() {
            return match verify_recovery_code(&state, &authenticated.user.id, &recovery_code, &peer).await {
                Ok(user) => {
                    finish_login_with_note(&state, user, LoginMethod::Local, Some(&headers), true).await
                }
                Err(RecoveryCodeError::Throttled(remaining)) => {
                throttled_with_audit(&state, &peer, Some(remaining)).await
            }
                // M1: same generic envelope as a wrong password.
                Err(RecoveryCodeError::Invalid) => unauthorized_credentials_response(),
                Err(RecoveryCodeError::Store(error)) => {
                    tracing::error!(error = %error, "Recovery-code verify failed on a store error; failing closed");
                    store_unavailable_response()
                }
            };
        }
        let Some(code) = payload.totp_code.clone() else {
            // B1: mint a single-use pending-MFA ticket bound to the
            // password-checked user; the second factor is completed via
            // /auth/mfa/verify with {ticket, code}.
            return mfa_challenge_response(&state, &authenticated.user).await;
        };
        let throttle = std::sync::Arc::clone(&state.admin_throttle);
        let user_id = authenticated.user.id.clone();
        let verified = users
            .verify_totp(&user_id, &code, &peer, throttle.as_ref(), now_unix())
            .await;
        match verified {
            Ok(verified) => finish_login(&state, verified.user, LoginMethod::Local, Some(&headers)).await,
            Err(MfaVerifyError::Throttled) => throttled_with_audit(&state, &peer, None).await,
            // M1: same generic envelope as a wrong password.
            Err(MfaVerifyError::Invalid(_)) => unauthorized_credentials_response(),
            Err(error) => {
                tracing::error!(error = %error, "TOTP verify failed on a store error; failing closed");
                store_unavailable_response()
            }
        }
    } else {
        finish_login(&state, authenticated.user, LoginMethod::Local, Some(&headers)).await
    }
}

/// Outcome of verifying a recovery code in place of the TOTP factor.
enum RecoveryCodeError {
/// The peer is throttled: answer before any code work.
Throttled(std::time::Duration),
/// Unknown or already-used code (deliberately indistinguishable).
Invalid,
/// The identity store failed: fail closed.
Store(AdminAuthStoreError),
}

/// Verify (and consume) a recovery code for `user_id`, feeding failures
/// into the shared throttle like a TOTP failure. The user id is checked
/// against the code's owner so a code can never authenticate as a
/// different user; mismatch and unknown code are reported identically
/// (no existence oracle).
async fn verify_recovery_code(
state: &AppState,
user_id: &str,
code: &str,
peer: &str,
) -> Result<StoredUser, RecoveryCodeError> {
if let Some(remaining) = state.admin_throttle.backoff_remaining(peer) {
return Err(RecoveryCodeError::Throttled(remaining));
}
let store = state.admin_auth.store().clone();
let user_id_for_task = user_id.to_string();
let code = code.to_string();
let consumed = spawn_store(move || -> Result<Option<StoredUser>, AdminAuthStoreError> {
let owner = match super::totp::consume_recovery_code(&store, &code) {
Ok(owner) => Some(owner),
Err(super::totp::TotpError::InvalidCode) => None,
Err(super::totp::TotpError::Store(error)) => return Err(error),
Err(error) => return Err(AdminAuthStoreError::InvalidData(error.to_string())),
};
match owner {
// A code is bound to its owner: a mismatch is reported exactly
// like an unknown code (no cross-user or existence oracle).
Some(owner) if owner == user_id_for_task => Ok(store.get_user_by_id(&user_id_for_task)?),
_ => Ok(None),
}
})
.await;
match consumed {
Ok(Some(user)) => Ok(user),
Ok(None) => {
record_login_failure(state, peer, user_id).await;
Err(RecoveryCodeError::Invalid)
}
Err(error) => Err(RecoveryCodeError::Store(error)),
}
}

fn now_unix() -> u64 {
 std::time::SystemTime::now()
 .duration_since(std::time::UNIX_EPOCH)
 .map(|elapsed| elapsed.as_secs())
 .unwrap_or(0)
}

/// Response body of a successful login (contract for task 8's SPA).
#[derive(serde::Serialize)]
struct LoginSessionResponse {
    status: &'static str,
    username: String,
    role: String,
    /// Present after a recovery-code login (m7): how many unused
    /// recovery codes remain, so the UI can prompt regeneration.
    #[serde(skip_serializing_if = "Option::is_none")]
    recovery_codes_remaining: Option<usize>,
}

/// Issue the session cookie and audit the successful login. `headers`
/// feeds cookie security detection (HTTPS direct or via proxy) and the
/// session's source IP / user-agent attribution (m1).
/// `recovery` marks a login completed with a one-time recovery code so
/// the `auth.success` audit event notes the method without logging the
/// code itself.
async fn finish_login(
    state: &AppState,
    user: StoredUser,
    method: LoginMethod,
    headers: Option<&HeaderMap>,
) -> Response {
    finish_login_with_note(state, user, method, headers, false).await
}

/// [`finish_login`] with an explicit recovery-code marker (see there).
async fn finish_login_with_note(
    state: &AppState,
    user: StoredUser,
    method: LoginMethod,
    headers: Option<&HeaderMap>,
    recovery: bool,
) -> Response {
    let require_mfa = state
        .config
        .try_read()
        .map(|config| config.admin.auth.require_mfa)
        .unwrap_or(false);
    let scope = CookieScope::load(state).await;
    let sessions = state.admin_auth.sessions().clone();
    let user_for_issue = user.clone();
    let context = session_context_from(headers);
    let issue = tokio::task::spawn_blocking(move || {
        sessions.issue(&user_for_issue, method, &context, require_mfa, &Utc::now())
    });
    let issued = match issue.await {
        Ok(Ok(issued)) => issued,
        Ok(Err(IssueError::MfaEnrollmentRequired)) => {
            // M4: `require_mfa` blocks a full session for an unenrolled
            // admin/operator, but the user must still be able to REACH
            // the enroll route. Issue the dedicated pre-enrollment
            // session (marker `login_method = "pre-enrollment"`), which
            // the stage-3 middleware restricts to the enrollment surface.
            return issue_pre_enrollment_session(state, user, method, headers).await;
        }
        Ok(Err(error)) => {
            tracing::error!(error = %error, "Session issue failed; failing closed");
            return store_unavailable_response();
        }
        Err(error) => {
            tracing::error!(error = %error, "Session issue task failed; failing closed");
            return store_unavailable_response();
        }
    };
    finish_login_common(state, user, method, recovery, issued, headers, &scope).await
}

/// Shared tail of every successful login: persist the `auth.success`
/// audit event (M5), build the cookie and the response body (incl. the
/// remaining-recovery-codes field, m7).
async fn finish_login_common(
    state: &AppState,
    user: StoredUser,
    method: LoginMethod,
    recovery: bool,
    issued: super::session::IssuedSession,
    headers: Option<&HeaderMap>,
    scope: &CookieScope,
) -> Response {
    let peer = headers
        .and_then(crate::admin::admin_request_peer_ip)
        .unwrap_or_else(|| "unknown".to_string());
    let detail = if recovery {
        format!("method={} recovery_code=true", method.as_str())
    } else {
        format!("method={}", method.as_str())
    };
    audit_event(
        state,
        NewAuditEvent {
            actor: Some(user.username.clone()),
            method: Some(method.as_str().to_string()),
            action: Some(AUDIT_LOGIN_SUCCESS.into()),
            detail: Some(detail),
            source_ip: Some(peer),
        },
    )
    .await;
    tracing::info!(
        target: "audit",
        action = AUDIT_LOGIN_SUCCESS,
        actor = %user.username,
        method = %method.as_str(),
        recovery_code = recovery,
        outcome = "success",
        "Admin login succeeded"
    );
    let cookie = SessionService::cookie(
        &issued.token,
        CookieSecurity::detect_from(
            false,
            headers
                .and_then(|headers| headers.get("x-forwarded-proto"))
                .and_then(|value| value.to_str().ok()),
        ),
        &scope.path(),
    );
    let recovery_codes_remaining = if recovery {
        let store = state.admin_auth.store().clone();
        let user_id = user.id.clone();
        spawn_store(move || {
            Ok(store
                .list_recovery_codes(&user_id)?
                .into_iter()
                .filter(|code| !code.used)
                .count())
        })
        .await
        .ok()
    } else {
        None
    };
    let body = LoginSessionResponse {
        status: "ok",
        username: user.username.clone(),
        role: user.role.as_str().to_string(),
        recovery_codes_remaining,
    };
    (
        StatusCode::OK,
        [
            (header::SET_COOKIE, cookie),
            (header::CONTENT_TYPE, "application/json".to_string()),
        ],
        serde_json::to_string(&body).unwrap_or_default(),
    )
        .into_response()
}

/// Issue the pre-enrollment session for an unenrolled admin/operator
/// under `require_mfa` (M4), via the session service's dedicated
/// `issue_pre_enrollment` seam: the row carries the persisted
/// `login_method = "pre-enrollment"` marker, which the stage-3
/// middleware recognizes and restricts to the enrollment surface
/// (enroll + logout + own-sessions). The response keeps the
/// `mfa_enrollment_required` marker so the SPA routes to the enrollment
/// view while the cookie lets it reach the enroll route.
async fn issue_pre_enrollment_session(
    state: &AppState,
    user: StoredUser,
    method: LoginMethod,
    headers: Option<&HeaderMap>,
) -> Response {
    let scope = CookieScope::load(state).await;
    let sessions = state.admin_auth.sessions().clone();
    let context = session_context_from(headers);
    let user_for_issue = user.clone();
    let issued = tokio::task::spawn_blocking(move || {
        sessions.issue_pre_enrollment(&user_for_issue, &context, &Utc::now())
    })
    .await;
    let issued = match issued {
        Ok(Ok(issued)) => issued,
        Ok(Err(error)) => {
            tracing::error!(error = %error, "Pre-enrollment session issue failed; failing closed");
            return store_unavailable_response();
        }
        Err(error) => {
            tracing::error!(error = %error, "Pre-enrollment session task failed; failing closed");
            return store_unavailable_response();
        }
    };
    let peer = headers
        .and_then(crate::admin::admin_request_peer_ip)
        .unwrap_or_else(|| "unknown".to_string());
    audit_event(
        state,
        NewAuditEvent {
            actor: Some(user.username.clone()),
            method: Some(method.as_str().to_string()),
            action: Some(AUDIT_LOGIN_SUCCESS.into()),
            detail: Some("pre-enrollment session issued (mfa_enrollment_required)".into()),
            source_ip: Some(peer),
        },
    )
    .await;
    tracing::info!(
        target: "audit",
        action = AUDIT_LOGIN_SUCCESS,
        actor = %user.username,
        method = %method.as_str(),
        outcome = "success",
        "Admin pre-enrollment session issued"
    );
    let cookie = SessionService::cookie(
        &issued.token,
        CookieSecurity::detect_from(
            false,
            headers
                .and_then(|headers| headers.get("x-forwarded-proto"))
                .and_then(|value| value.to_str().ok()),
        ),
        &scope.path(),
    );
    let body = serde_json::json!({
        "error": {
            "message": "MFA enrollment required before a session can be issued",
            "type": "mfa_enrollment_required"
        }
    });
    (
        StatusCode::UNAUTHORIZED,
        [
            (header::SET_COOKIE, cookie),
            (header::CONTENT_TYPE, "application/json".to_string()),
        ],
        serde_json::to_string(&body).unwrap_or_default(),
    )
        .into_response()
}

/// Session metadata from the request (m1): source IP via the shared
/// peer-IP helper and the user agent.
fn session_context_from(headers: Option<&HeaderMap>) -> SessionContext {
    SessionContext {
        source_ip: headers.and_then(crate::admin::admin_request_peer_ip),
        user_agent: headers
            .and_then(|headers| headers.get(header::USER_AGENT))
            .and_then(|value| value.to_str().ok())
            .map(str::to_string),
    }
}

/// Persist one audit event through the blocking-pool seam (best effort:
/// the response is already committed at this point; failures are logged).
async fn audit_event(state: &AppState, event: NewAuditEvent) {
    let store = state.admin_auth.store().clone();
    if let Err(error) = spawn_store(move || store.insert_audit_event(&event)).await {
        tracing::error!(error = %error, "Audit event insert failed");
    }
}

/// 429 plus the standard `auth.throttled` audit event (M2), for every
/// path where the shared throttle rejects a peer. `remaining` (when the
/// caller already knows it) becomes the `Retry-After` value; otherwise
/// it is read from the throttle state.
async fn throttled_with_audit(
    state: &AppState,
    peer: &str,
    remaining: Option<std::time::Duration>,
) -> Response {
    tracing::warn!(
        target: "audit",
        action = AUDIT_THROTTLED,
        peer = %peer,
        outcome = "denied",
        "Admin authentication attempt rejected by brute-force throttle"
    );
    audit_event(
        state,
        NewAuditEvent {
            actor: None,
            method: None,
            detail: Some("throttled".into()),
            action: Some(AUDIT_THROTTLED.into()),
            source_ip: Some(peer.to_string()),
        },
    )
    .await;
    let remaining = remaining
        .or_else(|| state.admin_throttle.backoff_remaining(peer))
        .unwrap_or(std::time::Duration::from_secs(1));
    throttled_response(remaining)
}

/// 401 `mfa_required` carrying a fresh single-use pending-MFA ticket
/// (B1, n2: the one challenge builder — there is no username-based
/// variant and no per-call message).
async fn mfa_challenge_response(state: &AppState, user: &StoredUser) -> Response {
    let ticket = match SessionService::generate_token() {
        Ok(ticket) => ticket,
        Err(error) => {
            tracing::error!(error = %error, "Pending-MFA ticket generation failed");
            return store_unavailable_response();
        }
    };
    state.admin_auth.pending_mfa().insert(&ticket, &user.id);
    error_response(
        StatusCode::UNAUTHORIZED,
        "mfa_required",
        "TOTP verification required",
    )
    .with_extra("ticket", serde_json::json!(ticket))
}

/// POST /admin/auth/mfa/verify — complete the TOTP challenge. Requires a
/// pending-MFA ticket from a password-checked login plus the code (or a
/// recovery code); username-only verification does not exist (B1).
/// Failures feed the shared throttle; a wrong second factor answers the
/// same generic 401 as a wrong password (M1).
async fn mfa_verify_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Result<Json<MfaVerifyRequest>, JsonRejection>,
) -> Response {
    let Json(payload) = match payload {
        Ok(payload) => payload,
        Err(error) => return bad_request_response(&error.body_text()),
    };
    let peer = crate::admin::admin_request_peer_ip(&headers).unwrap_or_else(|| "unknown".into());
    if state.admin_throttle.backoff_remaining(&peer).is_some() {
        return throttled_with_audit(&state, &peer, None).await;
    }
    // B1: consume the single-use ticket; unknown, expired or replayed
    // tickets are rejected identically (no oracle).
    let Some(user_id) = state.admin_auth.pending_mfa().take(&payload.ticket) else {
        record_login_failure(&state, &peer, "unknown").await;
        return unauthorized_credentials_response();
    };
    let store = state.admin_auth.store().clone();
    let user_id_for_lookup = user_id.clone();
    let lookup = spawn_store(move || store.get_user_by_id(&user_id_for_lookup)).await;
    let user = match lookup {
        Ok(Some(user)) => user,
        Ok(None) => {
            record_login_failure(&state, &peer, "unknown").await;
            return unauthorized_credentials_response();
        }
        Err(error) => {
            tracing::error!(error = %error, "MFA verify user lookup failed; failing closed");
            return store_unavailable_response();
        }
    };
    if !user.totp_enabled {
        record_login_failure(&state, &peer, &user.username).await;
        return unauthorized_credentials_response();
    }
    // A recovery code may replace the TOTP code (lost-authenticator path).
    if let Some(recovery_code) = payload.recovery_code.clone() {
        return match verify_recovery_code(&state, &user.id, &recovery_code, &peer).await {
            Ok(user) => {
                finish_login_with_note(&state, user, LoginMethod::Local, Some(&headers), true).await
            }
            Err(RecoveryCodeError::Throttled(remaining)) => {
                throttled_with_audit(&state, &peer, Some(remaining)).await
            }
            // M1: same generic envelope as a wrong password.
            Err(RecoveryCodeError::Invalid) => unauthorized_credentials_response(),
            Err(RecoveryCodeError::Store(error)) => {
                tracing::error!(error = %error, "Recovery-code verify failed on a store error; failing closed");
                store_unavailable_response()
            }
        };
    }
    let users = state.admin_auth.users().clone();
    let throttle = std::sync::Arc::clone(&state.admin_throttle);
    let user_id = user.id.clone();
    let Some(code) = payload.code.clone() else {
        return bad_request_response("missing field `code`");
    };
    let peer_for_verify = peer.clone();
    let verified = users
        .verify_totp(&user_id, &code, &peer_for_verify, throttle.as_ref(), now_unix())
        .await;
    match verified {
        Ok(verified) => finish_login(&state, verified.user, LoginMethod::Local, Some(&headers)).await,
        Err(MfaVerifyError::Throttled) => throttled_with_audit(&state, &peer, None).await,
        // M1: same generic envelope as a wrong password.
        Err(MfaVerifyError::Invalid(_)) => unauthorized_credentials_response(),
        Err(error) => {
            tracing::error!(error = %error, "MFA verify failed on a store error; failing closed");
            store_unavailable_response()
        }
    }
}

#[derive(serde::Deserialize)]
struct MfaVerifyRequest {
    /// The single-use ticket from the `mfa_required` login response (B1).
    ticket: String,
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    recovery_code: Option<String>,
}

/// Feed one failure into the shared throttle + audit trail.
async fn record_login_failure(state: &AppState, peer: &str, username: &str) {
    let _ = state.admin_throttle.record_failure(peer);
    audit_event(
        state,
        NewAuditEvent {
            actor: Some(username.to_string()),
            method: Some("local".into()),
            action: Some(super::users::AUDIT_LOGIN_FAILED.into()),
            detail: Some("mfa verify failed".into()),
            source_ip: Some(peer.to_string()),
        },
    )
    .await;
}

/// POST /admin/auth/logout — revoke the session and clear the cookie.
async fn logout_handler(
 State(state): State<AppState>,
 headers: HeaderMap,
) -> Response {
 let Some(cookie) = session_cookie_value(&headers) else {
 return logout_response(&state).await;
 };
 let sessions = state.admin_auth.sessions().clone();
 let revoked = spawn_store(move || sessions.revoke_by_token(&cookie)).await;
 match revoked {
        Ok(true) => {
            tracing::info!(
                target: "audit",
                action = AUDIT_LOGOUT,
                outcome = "success",
                "Admin session revoked"
            );
        }
 Ok(false) => {}
 Err(error) => {
 tracing::error!(error = %error, "Session revoke failed; clearing cookie anyway");
 }
 }
 logout_response(&state).await
}

async fn logout_response(state: &AppState) -> Response {
    let scope = CookieScope::load(state).await;
    (
        StatusCode::OK,
        [
            (
                header::SET_COOKIE,
                SessionService::clear_cookie(&scope.path()),
            ),
            (header::CONTENT_TYPE, "application/json".to_string()),
        ],
        serde_json::to_string(&serde_json::json!({"status":"ok"})).unwrap_or_default(),
    )
        .into_response()
}

/// POST /admin/auth/mfa/enroll — start TOTP enrollment (any role). Returns
/// the secret, provisioning URI, QR SVG and the plaintext recovery codes
/// exactly once; the seed is sealed into the store before the response.
async fn mfa_enroll_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
) -> Response {
 let issuer = "OBEY-API";
 let account = identity.username.clone();
 let enrollment = match super::totp::enroll(issuer, &account) {
 Ok(enrollment) => enrollment,
 Err(error) => {
 tracing::error!(error = %error, "TOTP enrollment generation failed");
 return operational_error_response(
 "Could not generate an enrollment",
 StatusCode::INTERNAL_SERVER_ERROR,
 );
 }
 };
 let store = state.admin_auth.store().clone();
 let user_id = {
 let users = state.admin_auth.users();
 match spawn_store({
 let store = users.store().clone();
 let username = account.clone();
 move || store.get_user_by_username(&username)
 })
 .await
 {
 Ok(Some(user)) => user.id,
 Ok(None) => return unauthorized_response(),
 Err(error) => {
 tracing::error!(error = %error, "MFA enroll user lookup failed; failing closed");
 return store_unavailable_response();
 }
 }
 };
 let seal = {
 let store = store.clone();
 let secret = enrollment.secret.clone();
 let user_id = user_id.clone();
 let hashes = enrollment.recovery_code_hashes.clone();
 move || -> Result<(), super::totp::TotpError> {
 let sealed = super::totp::encrypt_seed(&store, &secret)?;
 store
 .set_totp(&user_id, Some(&sealed), true)
 .map_err(super::totp::TotpError::Store)?;
 store
 .replace_recovery_codes(&user_id, &hashes)
 .map_err(super::totp::TotpError::Store)?;
 Ok(())
 }
 };
    let sealed = tokio::task::spawn_blocking(seal).await;
    let sealed = match sealed {
        Ok(result) => result,
        Err(error) => {
            tracing::error!(error = %error, "MFA enroll task failed; failing closed");
            return store_unavailable_response();
        }
    };
    if let Err(error) = sealed {
        tracing::error!(error = %error, "MFA enroll persist failed; failing closed");
        return store_unavailable_response();
    }
    // M3: an enrollment change invalidates every OTHER session of the
    // user; the current one survives so the enrollment can complete.
    revoke_other_sessions(&state, &user_id, &identity.session_hash).await;
    tracing::info!(
        target: "audit",
        action = AUDIT_MFA_ENROLLED,
        actor = %identity.username,
        outcome = "success",
        "Admin MFA enrollment completed"
    );
    Json(serde_json::json!({
        "status": "ok",
        "secret": enrollment.secret,
        "uri": enrollment.uri,
        "qr_svg": enrollment.qr_svg,
        "recovery_codes": enrollment.recovery_codes,
    }))
    .into_response()
}

/// POST /admin/auth/mfa/disable — clear the caller's own TOTP enrollment.
/// Every OTHER session of the user is revoked (M3).
async fn mfa_disable_handler(
    State(state): State<AppState>,
    identity: AdminIdentity,
) -> Response {
    let user_id = match resolve_self_user_id(&state, &identity).await {
        Some(id) => id,
        None => return unauthorized_response(),
    };
    let store = state.admin_auth.store().clone();
    let user_id_for_clear = user_id.clone();
    let clear = move || store.set_totp(&user_id_for_clear, None, false);
    if let Err(error) = spawn_store(clear).await {
        tracing::error!(error = %error, "MFA disable failed; failing closed");
        return store_unavailable_response();
    }
    revoke_other_sessions(&state, &user_id, &identity.session_hash).await;
    tracing::info!(
        target: "audit",
        action = AUDIT_MFA_DISABLED,
        actor = %identity.username,
        outcome = "success",
        "Admin MFA enrollment disabled"
    );
    Json(serde_json::json!({"status":"ok"})).into_response()
}

/// Revoke every session of `user_id` except `keep_hash` (M3), through
/// the existing store methods (list + delete individually).
async fn revoke_other_sessions(state: &AppState, user_id: &str, keep_hash: &str) {
    let sessions = state.admin_auth.sessions().clone();
    let listed = {
        let sessions = sessions.clone();
        let user_id = user_id.to_string();
        spawn_store(move || sessions.list_for_user(&user_id)).await
    };
    let listed = match listed {
        Ok(listed) => listed,
        Err(error) => {
            tracing::warn!(error = %error, "Session list for MFA revocation failed");
            return;
        }
    };
    for session in listed {
        if session.token_hash == keep_hash {
            continue;
        }
        let sessions = sessions.clone();
        let hash = session.token_hash.clone();
        if let Err(error) = spawn_store(move || sessions.revoke(&hash)).await {
            tracing::warn!(error = %error, "Session revoke after MFA change failed");
        }
    }
}

/// Resolve the caller's user id from the session identity.
async fn resolve_self_user_id(state: &AppState, identity: &AdminIdentity) -> Option<String> {
 let store = state.admin_auth.store().clone();
 let username = identity.username.clone();
 match spawn_store(move || store.get_user_by_username(&username)).await {
 Ok(Some(user)) => Some(user.id),
 Ok(None) => None,
 Err(error) => {
 tracing::error!(error = %error, "Self user lookup failed; failing closed");
 None
 }
 }
}

/// GET /admin/auth/sessions — the caller's own sessions.
async fn sessions_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
) -> Response {
 // The open-mode identity is synthetic and user-less: there are no
 // session-store rows to list, so answer an empty list instead of a
 // 503 (a store probe for a user that cannot exist) or a 401.
 if identity.login_method == LoginMethod::OpenMode {
 return Json(serde_json::json!({ "sessions": [] })).into_response();
 }
 let Some(user_id) = resolve_self_user_id(&state, &identity).await else {
 return store_unavailable_response();
 };
 let sessions = state.admin_auth.sessions().clone();
 match spawn_store(move || sessions.list_for_user(&user_id)).await {
 Ok(sessions) => Json(serde_json::json!({
 "sessions": sessions
 .iter()
 .map(|session| serde_json::json!({
 "id": session.token_hash,
 "created_at": session.created_at,
 "last_used_at": session.last_used_at,
 "source_ip": session.source_ip,
 "user_agent": session.user_agent,
 "login_method": session.login_method.map(|method| method.as_str()),
 "expires_at": session.expires_at,
 }))
 .collect::<Vec<_>>()
 }))
 .into_response(),
 Err(error) => {
 tracing::error!(error = %error, "Session list failed; failing closed");
 store_unavailable_response()
 }
 }
}

/// DELETE /admin/auth/sessions/{id} — revoke one of the caller's own
/// sessions (identified by token hash).
async fn revoke_session_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 axum::extract::Path(id): axum::extract::Path<String>,
) -> Response {
 let Some(user_id) = resolve_self_user_id(&state, &identity).await else {
 return store_unavailable_response();
 };
 let sessions = state.admin_auth.sessions().clone();
 let owned: Result<Vec<super::session::SessionView>, AdminAuthStoreError> = {
 let sessions = sessions.clone();
 let user_id = user_id.clone();
 spawn_store(move || sessions.list_for_user(&user_id)).await
 };
 let owned = match owned {
 Ok(owned) => owned,
 Err(error) => {
 tracing::error!(error = %error, "Session ownership check failed; failing closed");
 return store_unavailable_response();
 }
 };
 if !owned.iter().any(|session| session.token_hash == id) {
 return not_found_response();
 }
    match spawn_store(move || sessions.revoke(&id)).await {
        Ok(true) => Json(serde_json::json!({"status":"ok"})).into_response(),
        Ok(false) => not_found_response(),
        Err(error) => {
            tracing::error!(error = %error, "Session revoke failed; failing closed");
            store_unavailable_response()
        }
    }
}

// ---------------------------------------------------------------------------
// Admin-scoped session management (M7)
// ---------------------------------------------------------------------------

/// GET /admin/auth/users/{username}/sessions — list another user's
/// sessions (admin only; the stage-3 middleware authorizes the path and
/// the handler re-checks the role).
async fn admin_list_user_sessions_handler(
    State(state): State<AppState>,
    identity: AdminIdentity,
    axum::extract::Path(username): axum::extract::Path<String>,
) -> Response {
    if identity.role != Role::Admin {
        return forbidden_response(&rbac_role(identity.role));
    }
    let store = state.admin_auth.store().clone();
    let username_for_lookup = username.clone();
    let target = spawn_store(move || store.get_user_by_username(&username_for_lookup)).await;
    let target = match target {
        Ok(Some(target)) => target,
        Ok(None) => return not_found_response(),
        Err(_) => return store_failure("Admin session list lookup failed"),
    };
    let sessions = state.admin_auth.sessions().clone();
    let user_id = target.id.clone();
    match spawn_store(move || sessions.list_for_user(&user_id)).await {
        Ok(sessions) => Json(serde_json::json!({
            "username": username,
            "sessions": sessions
                .iter()
                .map(|session| serde_json::json!({
                    "id": session.token_hash,
                    "created_at": session.created_at,
                    "last_used_at": session.last_used_at,
                    "source_ip": session.source_ip,
                    "user_agent": session.user_agent,
                    "login_method": session.login_method.map(|method| method.as_str()),
                    "expires_at": session.expires_at,
                }))
                .collect::<Vec<_>>()
        }))
        .into_response(),
        Err(error) => {
            tracing::error!(error = %error, "Admin session list failed; failing closed");
            store_unavailable_response()
        }
    }
}

/// DELETE /admin/auth/users/{username}/sessions/{id} — revoke one of
/// another user's sessions (admin only; the stage-3 middleware
/// authorizes the path and the handler re-checks the role).
async fn admin_revoke_user_session_handler(
    State(state): State<AppState>,
    identity: AdminIdentity,
    axum::extract::Path((username, id)): axum::extract::Path<(String, String)>,
) -> Response {
    if identity.role != Role::Admin {
        return forbidden_response(&rbac_role(identity.role));
    }
    let store = state.admin_auth.store().clone();
    let username_for_lookup = username.clone();
    let target = spawn_store(move || store.get_user_by_username(&username_for_lookup)).await;
    let target = match target {
        Ok(Some(target)) => target,
        Ok(None) => return not_found_response(),
        Err(_) => return store_failure("Admin session revoke lookup failed"),
    };
    let sessions = state.admin_auth.sessions().clone();
    let owned: Result<Vec<super::session::SessionView>, AdminAuthStoreError> = {
        let sessions = sessions.clone();
        let user_id = target.id.clone();
        spawn_store(move || sessions.list_for_user(&user_id)).await
    };
    let owned = match owned {
        Ok(owned) => owned,
        Err(_) => return store_failure("Admin session ownership check failed"),
    };
    if !owned.iter().any(|session| session.token_hash == id) {
        return not_found_response();
    }
    match spawn_store(move || sessions.revoke(&id)).await {
        Ok(true) => {
            tracing::info!(
                target: "audit",
                action = AUDIT_SESSION_REVOKED,
                actor = %identity.username,
                target = %username,
                outcome = "success",
                "Admin revoked a user session"
            );
            Json(serde_json::json!({"status":"ok"})).into_response()
        }
        Ok(false) => not_found_response(),
        Err(error) => {
            tracing::error!(error = %error, "Admin session revoke failed; failing closed");
            store_unavailable_response()
        }
    }
}

// ---------------------------------------------------------------------------
// Admin-only user management
// ---------------------------------------------------------------------------

/// A user row as the management API exposes it (no secrets).
fn user_view(user: &StoredUser) -> serde_json::Value {
 serde_json::json!({
 "id": user.id,
 "username": user.username,
 "display_name": user.display_name,
 "role": user.role.as_str(),
 "totp_enabled": user.totp_enabled,
 "created_at": user.created_at,
 "last_login_at": user.last_login_at,
 })
}

/// GET /admin/auth/users — list users; POST — create a local user.
async fn list_users_handler(
 State(state): State<AppState>,
 _identity: AdminIdentity,
) -> Response {
 let store = state.admin_auth.store().clone();
 match spawn_store(move || store.list_users()).await {
 Ok(users) => Json(serde_json::json!({
 "users": users.iter().map(user_view).collect::<Vec<_>>()
 }))
 .into_response(),
 Err(error) => {
 tracing::error!(error = %error, "User list failed; failing closed");
 store_unavailable_response()
 }
 }
}

#[derive(serde::Deserialize)]
struct CreateUserRequest {
 username: String,
 password: String,
 role: Option<String>,
}

async fn create_user_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 payload: Result<Json<CreateUserRequest>, JsonRejection>,
) -> Response {
 let Json(payload) = match payload {
 Ok(payload) => payload,
 Err(error) => return bad_request_response(&error.body_text()),
 };
 let role = match payload.role.as_deref() {
 None => Role::Viewer,
 Some(role) => match store_role(role) {
 Some(role) => role,
 None => {
 return bad_request_response("role must be one of admin, operator, viewer")
 }
 },
 };
 let users = state.admin_auth.users().clone();
 let actor = identity.username.clone();
 let username = payload.username.clone();
 let created = users
 .create_local_user(&username, &payload.password, role)
 .await;
 let user = match created {
 Ok(user) => user,
 Err(ProvisionError::PasswordTooShort) => {
 return bad_request_response(&format!(
 "password must be at least {} characters",
 super::users::MIN_PASSWORD_CHARS
 ))
 }
        Err(ProvisionError::Store(
            super::store::AdminAuthStoreError::Database(ref error),
        )) if is_duplicate_user_error(error) => {
            return conflict_response("a user with that username already exists");
        }
 Err(error) => {
 tracing::error!(error = %error, "User creation failed; failing closed");
 return store_unavailable_response();
 }
 };
 tracing::info!(
 target: "audit",
 action = super::users::AUDIT_USER_CREATED,
 actor = %actor,
 target = %user.username,
 outcome = "success",
 "Admin user created"
 );
 (StatusCode::CREATED, Json(user_view(&user))).into_response()
}

/// True for the SQLite unique-constraint violation on `users.username`.
fn is_duplicate_user_error(error: &rusqlite::Error) -> bool {
 matches!(
 error,
 rusqlite::Error::SqliteFailure(failure, _)
 if failure.code == rusqlite::ErrorCode::ConstraintViolation
 )
}

/// PUT /admin/auth/users/{username} — change a user's role.
#[derive(serde::Deserialize)]
struct UpdateRoleRequest {
 role: String,
}

async fn update_user_role_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 axum::extract::Path(username): axum::extract::Path<String>,
 payload: Result<Json<UpdateRoleRequest>, JsonRejection>,
) -> Response {
 let Json(payload) = match payload {
 Ok(payload) => payload,
 Err(error) => return bad_request_response(&error.body_text()),
 };
 let role = match store_role(&payload.role) {
 Some(role) => role,
 None => return bad_request_response("role must be one of admin, operator, viewer"),
 };
 let store = state.admin_auth.store().clone();
 let username_for_lookup = username.clone();
 let target = spawn_store(move || store.get_user_by_username(&username_for_lookup)).await;
 let target = match target {
 Ok(Some(target)) => target,
 Ok(None) => return not_found_response(),
 Err(error) => {
 tracing::error!(error = %error, "Role update lookup failed; failing closed");
 return store_unavailable_response();
 }
 };
 let users = state.admin_auth.users().clone();
 let actor = identity.username.clone();
 let user_id = target.id.clone();
 let new_role = role;
 let changed = tokio::task::spawn_blocking(move || users.set_role(&user_id, new_role, &actor))
 .await
 .map_err(|error| ProvisionError::TaskFailed(error.to_string()))
 .and_then(|result| result);
 if let Err(error) = changed {
 tracing::error!(error = %error, "Role update failed; failing closed");
 return store_unavailable_response();
 }
 // A downgrade (or any change) revokes the target's sessions so the new
 // role takes effect everywhere immediately.
 let sessions = state.admin_auth.sessions().clone();
 let revoke_user_id = target.id.clone();
 if let Err(error) =
 spawn_store(move || sessions.revoke_user(&revoke_user_id)).await
 {
 tracing::warn!(error = %error, "Post-role-change session revocation failed");
 }
 Json(serde_json::json!({"status":"ok"})).into_response()
}

/// DELETE /admin/auth/users/{username} — remove a user.
async fn delete_user_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 axum::extract::Path(username): axum::extract::Path<String>,
) -> Response {
 let store = state.admin_auth.store().clone();
 let username_for_lookup = username.clone();
 let target = spawn_store(move || store.get_user_by_username(&username_for_lookup)).await;
 let target = match target {
 Ok(Some(target)) => target,
 Ok(None) => return not_found_response(),
 Err(error) => {
 tracing::error!(error = %error, "User delete lookup failed; failing closed");
 return store_unavailable_response();
 }
 };
 let users = state.admin_auth.users().clone();
 let actor = identity.username.clone();
 let user_id = target.id.clone();
 let deleted = tokio::task::spawn_blocking(move || users.delete(&user_id, &actor))
 .await
 .map_err(|error| ProvisionError::TaskFailed(error.to_string()))
 .and_then(|result| result);
 if let Err(error) = deleted {
 tracing::error!(error = %error, "User delete failed; failing closed");
 return store_unavailable_response();
 }
 Json(serde_json::json!({"status":"ok"})).into_response()
}

/// POST /admin/auth/users/{username}/mfa/reset — admin MFA reset.
async fn reset_mfa_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 axum::extract::Path(username): axum::extract::Path<String>,
) -> Response {
 let store = state.admin_auth.store().clone();
 let username_for_lookup = username.clone();
 let target = spawn_store(move || store.get_user_by_username(&username_for_lookup)).await;
 let target = match target {
 Ok(Some(target)) => target,
 Ok(None) => return not_found_response(),
 Err(error) => {
 tracing::error!(error = %error, "MFA reset lookup failed; failing closed");
 return store_unavailable_response();
 }
 };
 let users = state.admin_auth.users().clone();
 let actor = identity.username.clone();
 let user_id = target.id.clone();
 let reset = tokio::task::spawn_blocking(move || users.reset_mfa(&user_id, &actor)).await;
 let reset = match reset {
 Ok(result) => result,
 Err(error) => {
 tracing::error!(error = %error, "MFA reset task failed; failing closed");
 return store_unavailable_response();
 }
 };
 if let Err(error) = reset {
 match error {
 ResetMfaError::UserNotFound(_) => return not_found_response(),
 error => {
 tracing::error!(error = %error, "MFA reset failed; failing closed");
 return store_unavailable_response();
 }
 }
 }
 Json(serde_json::json!({"status":"ok"})).into_response()
}

// ---------------------------------------------------------------------------
// SSO settings save (revision guarded) + audit view
// ---------------------------------------------------------------------------

/// PUT /admin/auth/settings — save the SSO section under
/// `CONFIG_WRITE_LOCK` with the `X-Obey-Config-Revision` guard (409 on
/// stale), matching every other whole-config mutation from commit
/// 6278e73.
#[derive(serde::Deserialize)]
struct SaveSettingsRequest {
 oidc: AdminOidcConfig,
}

async fn save_sso_settings_handler(
 State(state): State<AppState>,
 identity: AdminIdentity,
 headers: HeaderMap,
 payload: Result<Json<SaveSettingsRequest>, JsonRejection>,
) -> Response {
 let Json(payload) = match payload {
 Ok(payload) => payload,
 Err(error) => return bad_request_response(&error.body_text()),
 };
 // Same whole-config write lock as PUT/reload/restore (Req 6.4).
 let _write_guard = crate::admin::CONFIG_WRITE_LOCK.lock().await;
 if let Some(conflict) = crate::admin::config_revision_guard_conflict(&state, &headers).await {
 return conflict;
 }
 let mut candidate = state.config.read().await.clone();
 candidate.admin.auth.oidc = payload.oidc;
 if let Err(errors) = candidate.validate() {
 return validation_error_response(&errors);
 }
 // Stamp the resolved security mode (Req 1.10), like every save path.
 candidate.admin.security_mode =
 Some(crate::admin::auth_policy::resolve_admin_security_mode(&candidate));
 if let Err(rejection) =
 crate::gateway::precheck_runtime_config_update(&state, &candidate).await
 {
 return rejection.into_response();
 }
 if let Err(error) = crate::config::save_config(state.config_path.as_ref(), &candidate) {
 return operational_error_response(
 &format!("Failed to write configuration: {error}"),
 StatusCode::INTERNAL_SERVER_ERROR,
 );
 }
 if let Err(rejection) =
 crate::gateway::apply_runtime_config_update(&state, candidate).await
 {
 return rejection.into_response();
 }
 tracing::info!(
 target: "audit",
 action = AUDIT_SSO_SETTINGS_UPDATED,
 actor = %identity.username,
 outcome = "success",
 "SSO settings saved"
 );
 Json(serde_json::json!({"status":"ok"})).into_response()
}

/// GET /admin/auth/audit — newest audit events (admin only).
async fn audit_handler(
 State(state): State<AppState>,
 _identity: AdminIdentity,
 axum::extract::Query(params): axum::extract::Query<AuditQuery>,
) -> Response {
 let limit = params.limit.unwrap_or(100).clamp(1, 1000) as usize;
 let prefix = params.class.clone().unwrap_or_default();
 let store = state.admin_auth.store().clone();
 match spawn_store(move || store.list_audit_events(&prefix, limit)).await {
 Ok(events) => Json(serde_json::json!({
 "events": events
 .iter()
 .map(|event| serde_json::json!({
 "id": event.id,
 "ts": event.ts,
 "actor": event.actor,
 "method": event.method,
 "detail": event.detail,
 "action": event.action,
 "source_ip": event.source_ip,
 }))
 .collect::<Vec<_>>()
 }))
 .into_response(),
 Err(error) => {
 tracing::error!(error = %error, "Audit list failed; failing closed");
 store_unavailable_response()
 }
 }
}

#[derive(serde::Deserialize)]
struct AuditQuery {
 #[serde(default)]
 class: Option<String>,
 #[serde(default)]
 limit: Option<u32>,
}

// ---------------------------------------------------------------------------
// Small response helpers (m3: thin named wrappers over `error_response`)
// ---------------------------------------------------------------------------

fn bad_request_response(message: &str) -> Response {
    error_response(StatusCode::BAD_REQUEST, "validation_error", message).into_response()
}

fn validation_error_response(errors: &[crate::config::validation::ValidationError]) -> Response {
    let details: Vec<String> = errors.iter().map(ToString::to_string).collect();
    error_response(StatusCode::BAD_REQUEST, "validation_error", "validation failed")
        .with_extra("details", serde_json::json!(details))
}

fn conflict_response(message: &str) -> Response {
    error_response(StatusCode::CONFLICT, "conflict", message).into_response()
}

fn not_found_response() -> Response {
    error_response(StatusCode::NOT_FOUND, "not_found", "Resource not found").into_response()
}

/// The one generic credential-failure envelope (M1): a wrong password and
/// a wrong second factor are indistinguishable to the client.
fn unauthorized_credentials_response() -> Response {
    error_response(
        StatusCode::UNAUTHORIZED,
        "authentication_error",
        "Invalid username, password, or verification code",
    )
    .into_response()
}

/// 401 with a machine-readable MFA-enrollment-required marker the SPA
/// uses to route to the enrollment view (M4/n3).
fn mfa_enrollment_required_response() -> Response {
    error_response(
        StatusCode::UNAUTHORIZED,
        "mfa_enrollment_required",
        "MFA enrollment required before a session can be issued",
    )
    .into_response()
}

fn operational_error_response(message: &str, status: StatusCode) -> Response {
    error_response(status, "operational_error", message).into_response()
}

#[cfg(test)]
mod tests {
 use super::*;
 use axum::http::Method;

 #[test]
 fn manager_is_send_and_sync() {
 fn assert_send_sync<T: Send + Sync>() {}
 assert_send_sync::<AdminAuthManager>();
 assert_send_sync::<crate::gateway::AppState>();
 }

 #[test]
 fn pre_auth_surface_is_exactly_the_login_routes() {
 for path in [
 paths::LOGIN,
 paths::CALLBACK,
 paths::LOCAL_LOGIN,
 paths::MFA_VERIFY,
 paths::LOGOUT,
 ] {
 assert!(paths::is_pre_auth(path), "{path} must be pre-auth");
 }
 for path in [
 paths::MFA_ENROLL,
 paths::MFA_DISABLE,
 paths::SESSIONS,
 paths::USERS,
 paths::SETTINGS,
 paths::AUDIT,
 "/config",
 ] {
 assert!(!paths::is_pre_auth(path), "{path} must require a session");
 }
 }

#[test]
fn cookie_path_default_scopes_to_root_for_admin_and_dashboard() {
    assert_eq!(cookie_path_for("/admin", "/dashboard", true), "/");
}

#[test]
fn cookie_path_without_dashboard_scopes_to_the_admin_path() {
    // M11: nothing else reads the cookie, so the tightest scope wins.
    assert_eq!(cookie_path_for("/admin", "/dashboard", false), "/admin");
}

#[test]
fn cookie_path_custom_admin_path_ignores_unrelated_dashboard() {
    // `/panel` and `/dashboard` share only `/`, so the common prefix is `/`.
    assert_eq!(cookie_path_for("/panel", "/dashboard", true), "/");
}

#[test]
fn cookie_path_identical_paths_scope_to_the_path() {
    assert_eq!(cookie_path_for("/admin", "/admin", true), "/admin");
}

#[test]
fn cookie_path_shared_parent_scopes_to_the_parent() {
    assert_eq!(cookie_path_for("/tools/admin", "/tools/dashboard", true), "/tools");
}

#[test]
fn cookie_path_admin_prefixing_dashboard_keeps_the_admin_path() {
    assert_eq!(cookie_path_for("/panel", "/panel/tools", true), "/panel");
}

 #[test]
 fn percent_decoding_handles_encodings() {
 assert_eq!(percent_decode("a%20b"), "a b");
 assert_eq!(percent_decode("abc"), "abc");
 assert_eq!(percent_decode("bad%zz"), "bad%zz");
 }

 #[test]
 fn callback_query_parses_code_state_and_error() {
 let parsed = parse_callback_query(Some("code=abc&state=xyz&error=access_denied"));
 assert_eq!(parsed.code.as_deref(), Some("abc"));
 assert_eq!(parsed.state.as_deref(), Some("xyz"));
 assert_eq!(parsed.error.as_deref(), Some("access_denied"));
 }

 #[test]
 fn session_cookie_extraction_prefers_the_admin_cookie() {
 let mut headers = HeaderMap::new();
 headers.insert(
 header::COOKIE,
 "theme=dark; obey_admin_session=tok123; other=x".parse().unwrap(),
 );
 assert_eq!(
 session_cookie_value(&headers).as_deref(),
 Some("tok123")
 );
 }

 #[test]
 fn session_cookie_absent_is_none() {
 assert!(session_cookie_value(&HeaderMap::new()).is_none());
 }

 #[test]
 fn constant_time_compare_matches_only_equal_inputs() {
 assert!(constant_time_eq(b"secret", b"secret"));
 assert!(!constant_time_eq(b"secret", b"secreT"));
 assert!(!constant_time_eq(b"short", b"a-longer-value"));
 }

#[test]
fn role_parse_rejects_unknown_roles() {
 assert!(store_role("root").is_none());
 assert!(store_role("admin").is_some());
}

 #[test]
 fn read_methods_are_redirect_safe() {
 for method in [Method::GET, Method::HEAD] {
 assert!(is_read_method(&method));
 }
 for method in [Method::POST, Method::PUT, Method::DELETE, Method::PATCH] {
 assert!(!is_read_method(&method));
 }
 }

#[test]
fn rbac_denies_viewer_config_write() {
    assert!(!rbac::permits(
        rbac::Role::Viewer,
        &Method::POST,
        "/config"
    ));
}

#[test]
fn pending_mfa_ticket_is_single_use_and_bound_to_its_user() {
    let tickets = PendingMfaTickets::default();
    tickets.insert("ticket-1", "user-a");
    assert_eq!(tickets.len(), 1);
    assert_eq!(tickets.take("ticket-1").as_deref(), Some("user-a"));
    assert!(tickets.is_empty(), "take consumes the ticket");
    assert_eq!(tickets.take("ticket-1"), None, "replay yields nothing");
    assert_eq!(tickets.take("unknown"), None);
}

#[test]
fn pending_mfa_ticket_cap_evicts_the_oldest() {
    let tickets = PendingMfaTickets::default();
    for index in 0..=PENDING_MFA_CAP {
        tickets.insert(&format!("ticket-{index}"), "user-a");
    }
    assert_eq!(tickets.len(), PENDING_MFA_CAP);
    // The oldest (first) ticket was evicted; the newest survives.
    assert_eq!(tickets.take("ticket-0"), None);
    assert!(tickets
        .take(&format!("ticket-{PENDING_MFA_CAP}"))
        .is_some());
}

#[test]
fn admin_session_management_paths_are_recognized() {
    assert_eq!(
        admin_session_management_target("/auth/users/alice/sessions"),
        Some(("alice".to_string(), None))
    );
    assert_eq!(
        admin_session_management_target("/auth/users/alice/sessions/abc123"),
        Some(("alice".to_string(), Some("abc123".to_string())))
    );
    assert_eq!(admin_session_management_target("/auth/users/alice"), None);
    assert_eq!(admin_session_management_target("/auth/sessions/abc"), None);
}

#[test]
fn admin_session_management_is_admin_only() {
    assert!(admin_session_management_permits(
        &rbac::Role::Admin,
        &Method::GET,
        "/auth/users/alice/sessions"
    ));
    for role in [rbac::Role::Operator, rbac::Role::Viewer] {
        assert!(!admin_session_management_permits(
            &role,
            &Method::GET,
            "/auth/users/alice/sessions"
        ));
        assert!(!admin_session_management_permits(
            &role,
            &Method::DELETE,
            "/auth/users/alice/sessions/abc"
        ));
    }
}

#[test]
fn pre_enrollment_allow_list_is_enroll_logout_and_own_sessions() {
    assert!(is_pre_enrollment_path_allowed(&Method::POST, paths::MFA_ENROLL));
    assert!(is_pre_enrollment_path_allowed(&Method::POST, paths::LOGOUT));
    assert!(is_pre_enrollment_path_allowed(&Method::GET, paths::SESSIONS));
    assert!(!is_pre_enrollment_path_allowed(&Method::POST, paths::MFA_DISABLE));
    assert!(!is_pre_enrollment_path_allowed(&Method::GET, paths::USERS));
    assert!(!is_pre_enrollment_path_allowed(&Method::GET, "/config"));
}

#[test]
fn html_navigation_detection_prefers_explicit_html() {
    let mut html = HeaderMap::new();
    html.insert(
        header::ACCEPT,
        "text/html,application/xhtml+xml".parse().unwrap(),
    );
    assert!(accepts_html_navigation(&html));
    let mut json = HeaderMap::new();
    json.insert(header::ACCEPT, "application/json".parse().unwrap());
    assert!(!accepts_html_navigation(&json));
    assert!(accepts_html_navigation(&HeaderMap::new()));
}

#[tokio::test]
async fn authentication_required_envelope_carries_the_redirect() {
    let response = authentication_required_response("/admin/auth/login");
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["error"]["type"], "authentication_required");
    assert_eq!(json["error"]["redirect"], "/admin/auth/login");
    // No Location header: clients must not auto-follow a 401.
    // (The redirect travels in the body per Req 1.1.)
}

#[tokio::test]
async fn mfa_required_envelope_carries_the_ticket() {
    let response = error_response(
        StatusCode::UNAUTHORIZED,
        "mfa_required",
        "TOTP verification required",
    )
    .with_extra("ticket", serde_json::json!("ticket-xyz"));
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let json: serde_json::Value = serde_json::from_slice(&body).expect("json");
    assert_eq!(json["error"]["type"], "mfa_required");
    assert_eq!(json["error"]["ticket"], "ticket-xyz");
}

#[tokio::test]
async fn throttled_envelope_sets_retry_after() {
    let response = throttled_response(std::time::Duration::from_secs(9));
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        response.headers().get(header::RETRY_AFTER).unwrap(),
        "9"
    );
}
}
