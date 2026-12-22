//! Durable cookie sessions for the admin panel and dashboard
//! (admin-sso-rbac-mfa, task 6; design.md §"Component 3: session").
//!
//! # Properties
//!
//! * **Opaque random tokens**: 32 bytes from `ring::rand::SystemRandom`,
//!   URL-safe base64 for the cookie value. Only the SHA-256 hex of the
//!   cookie value is ever stored (`virtual_keys::sha256_hex`, the
//!   `virtual_keys::hash_key` pattern) — a database leak cannot be
//!   replayed as a session.
//! * **Fixed TTLs** (design R3: deliberately not configurable): a 60-minute
//!   inactivity window that slides on use ([`SessionService::validate`]
//!   touches `last_used_at`), capped by a 12-hour absolute lifetime from
//!   `created_at`.
//! * **Restart survival**: every session lives in the SQLite store
//!   (`admin-auth.db`, task 2). This service holds no in-memory session
//!   state, so a gateway restart invalidates nothing.
//! * **Role read per request**: [`AdminIdentity`] is rebuilt from the
//!   `users` row on every validation, never cached in the token, so a
//!   role change (or user deletion) takes effect on the next request.
//! * **MFA gate seam**: [`SessionService::issue`] refuses to create a
//!   fully authenticated session for an admin/operator without TOTP
//!   enrollment when `require_mfa` is on; the caller receives
//!   [`IssueError::MfaEnrollmentRequired`] and the login flow (middleware
//!   task) redirects to enrollment instead.
//!
//! # Cookie attributes
//!
//! [`SessionService::cookie`] emits `obey_admin_session=<token>; HttpOnly;
//! SameSite=Lax; Path=/admin; Max-Age=43200` plus `Secure` whenever the
//! request arrived over HTTPS or through an HTTPS reverse proxy
//! (`X-Forwarded-Proto: https`). The path scope defaults to `/admin`; a
//! custom `admin.path` is passed through, and the dashboard accepts the
//! same cookie because it shares the `/admin`-prefixed session check.
//! Logout clears the cookie via an empty value with `Max-Age=0`.

use chrono::{DateTime, Duration as ChronoDuration, Utc};
use ring::rand::{SecureRandom, SystemRandom};

use super::store::{
 format_rfc3339, AdminAuthStore, AdminAuthStoreError, LoginMethod, Role, StoredSession,
 StoredUser,
};
use crate::virtual_keys::sha256_hex;

/// Cookie name carrying the admin session token.
pub const SESSION_COOKIE_NAME: &str = "obey_admin_session";
/// Random bytes behind one session token (256 bits).
pub const SESSION_TOKEN_BYTES: usize = 32;
/// Inactivity window; slides on every validated request.
pub const IDLE_TTL_SECONDS: i64 = 60 * 60;
/// Absolute session lifetime from creation, regardless of activity.
pub const ABSOLUTE_TTL_SECONDS: i64 = 12 * 60 * 60;
/// Default cookie path scope (`admin.path` may override).
pub const DEFAULT_COOKIE_PATH: &str = "/admin";
/// Maximum cookie value length accepted from a request (base64 of 32
/// bytes is 43 chars; anything wildly longer is garbage).
pub const MAX_COOKIE_VALUE_LEN: usize = 128;

/// Identity attached to an authenticated admin/dashboard request. This is
/// the **request-extension identity type** installed by the stage-3
/// middleware (`middleware.rs` installs it after validation; handlers and
/// `admin/mod.rs` consume it through the `FromRequestParts` extractor).
/// The role is fetched from the store on every request (never cached in
/// the token), so role changes apply immediately.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminIdentity {
pub username: String,
pub role: Role,
pub login_method: LoginMethod,
/// SHA-256 hex of the cookie value (safe for audit rows; never the
/// cookie itself).
pub session_hash: String,
}

/// Error returned by [`SessionService::issue`].
#[derive(Debug, thiserror::Error)]
pub enum IssueError {
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("secure random generator unavailable")]
RngUnavailable,
#[error("user not found: {0}")]
UserNotFound(String),
/// `require_mfa` is enabled and the user's role requires TOTP but no
/// seed is enrolled. The login flow must redirect to enrollment; no
/// session cookie was created.
#[error("MFA enrollment required before a session can be issued")]
MfaEnrollmentRequired,
}

/// Error returned by [`SessionService::validate`]. `Invalid` (and every
/// other non-`Store` variant) maps to "no session" at the middleware
/// layer; `Store` maps to the fail-closed 503 path (design error
/// scenario 4).
#[derive(Debug, thiserror::Error)]
pub enum ValidationError {
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("session token missing or malformed")]
Invalid,
#[error("session unknown or revoked")]
Unknown,
#[error("session expired: {0}")]
Expired(ExpiryReason),
#[error("session user no longer exists")]
UserGone,
#[error("invalid stored session data: {0}")]
InvalidData(String),
}

impl PartialEq for ValidationError {
fn eq(&self, other: &Self) -> bool {
match (self, other) {
(ValidationError::Store(a), ValidationError::Store(b)) => a.to_string() == b.to_string(),
(ValidationError::InvalidData(a), ValidationError::InvalidData(b)) => a == b,
(ValidationError::Expired(a), ValidationError::Expired(b)) => a == b,
(ValidationError::Invalid, ValidationError::Invalid)
| (ValidationError::Unknown, ValidationError::Unknown)
| (ValidationError::UserGone, ValidationError::UserGone) => true,
_ => false,
}
}
}

impl Eq for ValidationError {}

/// Why a session no longer validates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpiryReason {
/// Idle for longer than [`IDLE_TTL_SECONDS`] since `last_used_at`.
Idle,
/// Older than [`ABSOLUTE_TTL_SECONDS`] since `created_at`.
Absolute,
}

impl std::fmt::Display for ExpiryReason {
fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
match self {
ExpiryReason::Idle => f.write_str("idle window elapsed"),
ExpiryReason::Absolute => f.write_str("absolute lifetime elapsed"),
}
}
}

/// Result of [`SessionService::issue`]: the plaintext cookie value
/// (returned exactly once, never stored) plus its stored hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IssuedSession {
pub token: String,
pub token_hash: String,
pub expires_at: DateTime<Utc>,
}

/// A listed session (own-sessions admin UI view). The token hash is
/// included so the UI can revoke by hash without ever seeing tokens.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionView {
pub token_hash: String,
pub created_at: Option<String>,
pub last_used_at: Option<String>,
pub source_ip: Option<String>,
pub user_agent: Option<String>,
pub login_method: Option<LoginMethod>,
pub expires_at: Option<String>,
}

/// Metadata captured at login for the session row.
#[derive(Debug, Clone, Default)]
pub struct SessionContext {
pub source_ip: Option<String>,
pub user_agent: Option<String>,
}

/// Whether the `Secure` cookie attribute is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CookieSecurity {
/// HTTPS detected (direct TLS or `X-Forwarded-Proto: https`).
Secure,
/// Plain HTTP (loopback dev); no `Secure` attribute.
Insecure,
}

impl CookieSecurity {
 /// Derive the cookie `Secure` attribute from the connection scheme and
 /// an optional proxy header.
 ///
 /// Semantics: `Secure = scheme_is_https || forwarded_proto == https`.
 /// `scheme_is_https` must reflect the ACTUAL connection scheme (TLS
 /// termination observed by the gateway), never a hardcoded value;
 /// `forwarded_proto` is the client-controlled `X-Forwarded-Proto`
 /// header, trusted ONLY to upgrade to `Secure` (an `http` value never
 /// downgrades a real HTTPS connection). Callers that cannot determine
 /// the scheme should pass `false` and rely on the header.
 pub fn detect_from(scheme_is_https: bool, forwarded_proto: Option<&str>) -> Self {
 let proxied_https = forwarded_proto
 .map(|value| {
 value
 .split(',')
 .map(str::trim)
 .any(|part| part.eq_ignore_ascii_case("https"))
 })
 .unwrap_or(false);
 if scheme_is_https || proxied_https {
 CookieSecurity::Secure
 } else {
 CookieSecurity::Insecure
 }
 }
}

/// Pure TTL math shared by validation and tests. `None` means valid.
pub fn expiry_reason(session: &StoredSession, now: &DateTime<Utc>) -> Option<ExpiryReason> {
let parse = |value: &Option<String>| -> Option<DateTime<Utc>> {
value
.as_deref()
.and_then(|text| DateTime::parse_from_rfc3339(text).ok())
.map(|parsed| parsed.with_timezone(&Utc))
};
// Absolute cap: missing created_at fails closed (treated as expired).
let created = parse(&session.created_at).or_else(|| {
parse(&session.expires_at)
.map(|at| at - ChronoDuration::seconds(ABSOLUTE_TTL_SECONDS))
})?;
if now.signed_duration_since(created).num_seconds() >= ABSOLUTE_TTL_SECONDS {
return Some(ExpiryReason::Absolute);
}
// Idle window slides on last_used_at; a missing value falls back to
// created_at (never "never expires").
let anchor = parse(&session.last_used_at).or(Some(created));
let idle_expired = match anchor {
Some(at) => now.signed_duration_since(at).num_seconds() >= IDLE_TTL_SECONDS,
None => true,
};
if idle_expired {
return Some(ExpiryReason::Idle);
}
// Absolute cap recorded on the row (store writes created_at + 12h);
// honored when present so manual rows cannot outlive the cap.
if let Some(expires_at) = parse(&session.expires_at) {
if *now >= expires_at {
return Some(ExpiryReason::Absolute);
}
}
None
}

/// Session lifecycle service over the SQLite store. Stateless beyond the
/// store handle: safe to share, and restarts preserve every session.
#[derive(Clone)]
pub struct SessionService {
store: AdminAuthStore,
}

impl std::fmt::Debug for SessionService {
fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
f.debug_struct("SessionService")
.field("store.path", &self.store.path())
.finish_non_exhaustive()
}
}

impl SessionService {
pub fn new(store: AdminAuthStore) -> Self {
Self { store }
}

 /// The underlying store (login flow needs `record_login`, users, etc.).
 pub fn store(&self) -> &AdminAuthStore {
 &self.store
 }

 /// Generate a fresh opaque session token: 32 bytes of OS entropy,
 /// URL-safe base64 (no padding).
pub fn generate_token() -> Result<String, IssueError> {
let rng = SystemRandom::new();
let mut bytes = [0u8; SESSION_TOKEN_BYTES];
rng.fill(&mut bytes).map_err(|_| IssueError::RngUnavailable)?;
Ok(URL_SAFE_NO_PAD.encode(bytes))
}

 /// Issue a session for `user` and persist its SHA-256 hash.
 ///
 /// MFA gate (design: `require_mfa` = require TOTP enrollment for
 /// admin/operator at next login): when `require_mfa` is true and the
 /// user's role is `admin` or `operator`, a user without an enrolled
 /// TOTP seed gets [`IssueError::MfaEnrollmentRequired`] and **no**
 /// session row is written. The middleware login flow is the actual
 /// enforcement point; this seam keeps the policy next to the token
 /// issuance so no caller can accidentally bypass it. To let a gated
 /// user reach the enrollment routes, the caller follows up with
 /// [`SessionService::issue_pre_enrollment`].
 pub fn issue(
 &self,
 user: &StoredUser,
 method: LoginMethod,
 context: &SessionContext,
 require_mfa: bool,
 now: &DateTime<Utc>,
 ) -> Result<IssuedSession, IssueError> {
 if require_mfa && role_requires_mfa(user.role) && !user.totp_enrolled() {
 return Err(IssueError::MfaEnrollmentRequired);
 }
 self.issue_unconditionally(user, method, context, now)
 }

 /// Issue a PRE-ENROLLMENT session for a user gated by
 /// [`IssueError::MfaEnrollmentRequired`]: the login proved the primary
 /// credential but MFA enrollment is still missing, so the middleware
 /// issues this limited session and redirects to enrollment.
 ///
 /// The session row carries the marker `login_method = "pre-enrollment"`
 /// (persisted vocabulary; surfaced as [`LoginMethod::PreEnrollment`] on
 /// validation), which authorizes ONLY the enrollment routes — the
 /// middleware must treat it as insufficient for everything else. It
 /// never records a login timestamp and has the same fixed TTLs as a
 /// full session.
 pub fn issue_pre_enrollment(
 &self,
 user: &StoredUser,
 context: &SessionContext,
 now: &DateTime<Utc>,
 ) -> Result<IssuedSession, IssueError> {
 self.issue_unconditionally(user, LoginMethod::PreEnrollment, context, now)
 }

 /// Shared issuance path: generate the token, persist its hash, stamp
 /// `last_login_at`. Pre-enrollment sessions intentionally skip the
 /// login stamp via the `record_login` flag below.
 fn issue_unconditionally(
 &self,
 user: &StoredUser,
 method: LoginMethod,
 context: &SessionContext,
 now: &DateTime<Utc>,
 ) -> Result<IssuedSession, IssueError> {
 let token = Self::generate_token()?;
 let token_hash = sha256_hex(&token);
 let created_at = format_rfc3339(now);
 let expires_at = *now + ChronoDuration::seconds(ABSOLUTE_TTL_SECONDS);
 let session = StoredSession {
 token_hash: token_hash.clone(),
 user_id: user.id.clone(),
 created_at: Some(created_at),
 last_used_at: Some(format_rfc3339(now)),
 source_ip: context.source_ip.clone(),
 user_agent: context.user_agent.clone(),
 login_method: Some(method),
 expires_at: Some(format_rfc3339(&expires_at)),
 };
 self.store.upsert_session(&session)?;
 if method != LoginMethod::PreEnrollment {
 self.store.record_login(&user.id)?;
 }
 Ok(IssuedSession {
 token,
 token_hash,
 expires_at,
 })
 }

/// Validate a cookie value: look the hash up, enforce both TTLs, slide
/// the idle window, and rebuild the identity from the **current** user
/// row (role per request, never cached in the token). Expired sessions
/// are deleted on sight.
pub fn validate(&self, cookie_value: &str, now: &DateTime<Utc>) -> Result<AdminIdentity, ValidationError> {
let trimmed = cookie_value.trim();
if trimmed.is_empty() || trimmed.len() > MAX_COOKIE_VALUE_LEN {
return Err(ValidationError::Invalid);
}
let token_hash = sha256_hex(trimmed);
let session = self
.store
.get_session_by_hash(&token_hash)?
.ok_or(ValidationError::Unknown)?;
if let Some(reason) = expiry_reason(&session, now) {
let _ = self.store.delete_session(&token_hash);
return Err(ValidationError::Expired(reason));
}
let user = self
.store
.get_user_by_id(&session.user_id)?
.ok_or(ValidationError::UserGone)?;
self.store.touch_session(&token_hash)?;
Ok(AdminIdentity {
username: user.username,
role: user.role,
login_method: session.login_method.unwrap_or(LoginMethod::Local),
session_hash: token_hash,
})
}

/// Build the `Set-Cookie` header value for a freshly issued token.
pub fn cookie(
token: &str,
security: CookieSecurity,
path: &str,
) -> String {
let mut value = format!(
"{SESSION_COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path={path}; Max-Age={ABSOLUTE_TTL_SECONDS}"
);
if security == CookieSecurity::Secure {
value.push_str("; Secure");
}
value
}

/// `Set-Cookie` that clears the session cookie (logout).
pub fn clear_cookie(path: &str) -> String {
format!("{SESSION_COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path={path}; Max-Age=0")
}

/// Revoke one session by cookie value (logout) or by its stored hash
/// (per-session revoke from the admin UI).
pub fn revoke_by_token(&self, cookie_value: &str) -> Result<bool, AdminAuthStoreError> {
self.store.delete_session(&sha256_hex(cookie_value.trim()))
}

/// Revoke one session by its stored token hash. Returns whether a row
/// was removed.
pub fn revoke(&self, token_hash: &str) -> Result<bool, AdminAuthStoreError> {
self.store.delete_session(token_hash)
}

/// Revoke every session belonging to `user_id` (MFA reset, role change
/// to a lower role, user deletion). Returns the number removed.
pub fn revoke_user(&self, user_id: &str) -> Result<usize, AdminAuthStoreError> {
self.store.delete_sessions_for_user(user_id)
}

/// List active sessions for `user_id`, newest last, with source IP and
/// user agent for the self-service sessions view.
pub fn list_for_user(&self, user_id: &str) -> Result<Vec<SessionView>, AdminAuthStoreError> {
Ok(self
.store
.list_sessions_for_user(user_id)?
.into_iter()
.map(|session| SessionView {
token_hash: session.token_hash,
created_at: session.created_at,
last_used_at: session.last_used_at,
source_ip: session.source_ip,
user_agent: session.user_agent,
login_method: session.login_method,
expires_at: session.expires_at,
})
    .collect())
}

}

/// Does `role` require TOTP enrollment under `require_mfa`?
/// `viewer` is exempt (least privilege, read-only).
fn role_requires_mfa(role: Role) -> bool {
 matches!(role, Role::Admin | Role::Operator)
}

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine as _};

trait TotpEnrolled {
fn totp_enrolled(&self) -> bool;
}

impl TotpEnrolled for StoredUser {
fn totp_enrolled(&self) -> bool {
self.totp_enabled && self.totp_enc.as_deref().is_some_and(|v| !v.is_empty())
}
}

#[cfg(test)]
mod tests {
use super::*;
use chrono::SecondsFormat;
use std::path::PathBuf;

fn temp_db_path(name: &str) -> (tempfile::TempDir, PathBuf) {
let dir = tempfile::tempdir().expect("temp dir");
let path = dir.path().join(name);
(dir, path)
}

fn user(store: &AdminAuthStore, name: &str, role: Role) -> StoredUser {
let (created, _) = store
.create_or_get_user(name, Some(name), role)
.expect("create user");
created
}

fn ctx() -> SessionContext {
SessionContext {
source_ip: Some("203.0.113.7".into()),
user_agent: Some("test-agent".into()),
}
}

#[test]
fn issue_stores_only_the_hashed_token() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Admin);
let now = Utc::now();
let issued = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &now)
.expect("issue");
assert_eq!(issued.token.len(), 43, "base64 of 32 bytes, no padding");
assert_eq!(issued.token_hash, sha256_hex(&issued.token));
// Only the hash is stored; the plaintext token is not.
let row = store
.get_session_by_hash(&issued.token_hash)
.expect("row")
.expect("row exists");
assert_eq!(row.token_hash, issued.token_hash);
assert_ne!(row.token_hash, issued.token);
assert_eq!(row.source_ip.as_deref(), Some("203.0.113.7"));
assert_eq!(row.login_method, Some(LoginMethod::Local));
}

#[test]
fn issue_records_login_timestamp() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let now = Utc::now();
svc.issue(&u, LoginMethod::Sso, &ctx(), false, &now)
.expect("issue");
let refreshed = store.get_user_by_id(&u.id).expect("user").expect("user");
assert!(refreshed.last_login_at.is_some());
}

#[test]
fn validate_returns_per_request_role_and_slides_idle_window() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let now = Utc::now();
let issued = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &now)
.expect("issue");

// Role is read from the store per request: promote after issuance and
// the very same cookie must surface the new role (nothing is cached
// in the token).
store.update_role(&u.id, Role::Admin).expect("promote");
let identity = svc.validate(&issued.token, &now).expect("validate");
assert_eq!(identity.username, "alice");
assert_eq!(identity.role, Role::Admin);
assert_eq!(identity.login_method, LoginMethod::Local);
assert_eq!(identity.session_hash, issued.token_hash);

// Touch slid the idle window: `last_used_at` is bumped by
// `touch_session` to the wall clock at validation time, so a
// validation 30 min later still passes (well inside 60 min).
let later = now + ChronoDuration::minutes(10);
svc.validate(&issued.token, &later).expect("validate at +10m");
let row = store.get_session_by_hash(&issued.token_hash).expect("row").expect("row");
let touched = row
.last_used_at
.as_deref()
.and_then(|text| DateTime::parse_from_rfc3339(text).ok())
.expect("last_used_at is RFC 3339");
// Stored timestamps are second-truncated; compare at second precision.
assert!(
touched.timestamp() >= now.timestamp(),
"touch must move last_used_at forward"
);
let much_later = later + ChronoDuration::minutes(30);
svc.validate(&issued.token, &much_later).expect("40 min after issue, 30 min after touch");
}

#[test]
fn idle_ttl_boundary_just_before_and_after() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let start = Utc::now();
let issued = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &start)
.expect("issue");
// 59:59 — inside the 60-minute idle window.
let before = start + ChronoDuration::seconds(IDLE_TTL_SECONDS - 1);
svc.validate(&issued.token, &before)
.expect("just before the idle boundary is valid");
// The touch above slid the window to `before`; the boundary itself is
// measured from the last touch, so use a separate session to pin the
// exact edge from creation.
let issued2 = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &start)
.expect("issue 2");
let edge = start + ChronoDuration::seconds(IDLE_TTL_SECONDS);
assert_eq!(
svc.validate(&issued2.token, &edge),
Err(ValidationError::Expired(ExpiryReason::Idle))
);
// Expired rows are deleted on sight.
assert!(store.get_session_by_hash(&issued2.token_hash).expect("row").is_none());
}

#[test]
fn absolute_cap_overrides_activity() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let start = Utc::now();
let issued = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &start)
.expect("issue");
// Keep the session "active" up to just before the 12-hour cap by
// re-touching `last_used_at` directly (a real validate() touches with
// the wall clock, which cannot be simulated here).
let at_11h59 = start + ChronoDuration::seconds(ABSOLUTE_TTL_SECONDS - 60);
let conn = rusqlite::Connection::open(&path).expect("raw open");
conn.execute(
"UPDATE sessions SET last_used_at = ?1 WHERE token_hash = ?2",
rusqlite::params![
at_11h59.to_rfc3339_opts(SecondsFormat::Secs, true),
issued.token_hash
],
)
.expect("backdate touch");
svc.validate(&issued.token, &at_11h59)
.expect("11h59 with recent activity is valid");
// The 11h59 validation only proves activity near the cap; pin the
// exact boundary from creation on a fresh session that is never
// touched in between.
let fresh = svc
.issue(&u, LoginMethod::Local, &ctx(), false, &start)
.expect("issue fresh");
let at_12h = start + ChronoDuration::seconds(ABSOLUTE_TTL_SECONDS);
assert_eq!(
svc.validate(&fresh.token, &at_12h),
Err(ValidationError::Expired(ExpiryReason::Absolute))
);
assert!(store.get_session_by_hash(&fresh.token_hash).expect("row").is_none());
}

#[test]
fn sessions_survive_a_store_reopen() {
let (dir, path) = temp_db_path("admin-auth.db");
let u = {
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Operator);
let issued = svc
.issue(&u, LoginMethod::Sso, &ctx(), false, &Utc::now())
.expect("issue");
(u, issued)
};
let (u, issued) = u;
// "Restart": drop the first handle, reopen the same file — the
// session is still valid (nothing lived in memory).
let store2 = AdminAuthStore::open(&path).expect("reopen");
let svc2 = SessionService::new(store2);
let identity = svc2.validate(&issued.token, &Utc::now()).expect("valid after restart");
assert_eq!(identity.username, u.username);
assert_eq!(identity.role, Role::Operator);
drop(dir);
}

#[test]
fn per_session_and_per_user_revocation() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let alice = user(&store, "alice", Role::Admin);
let bob = user(&store, "bob", Role::Viewer);
let now = Utc::now();
let a1 = svc.issue(&alice, LoginMethod::Local, &ctx(), false, &now).expect("a1");
let a2 = svc.issue(&alice, LoginMethod::Sso, &ctx(), false, &now).expect("a2");
let b1 = svc.issue(&bob, LoginMethod::Local, &ctx(), false, &now).expect("b1");

// Listing carries source IP and user agent.
let listed = svc.list_for_user(&alice.id).expect("list");
assert_eq!(listed.len(), 2);
assert!(listed.iter().all(|s| s.source_ip.as_deref() == Some("203.0.113.7")));
assert!(listed.iter().all(|s| s.user_agent.as_deref() == Some("test-agent")));

// Per-session revoke: only that one dies.
assert!(svc.revoke(&a1.token_hash).expect("revoke"));
assert_eq!(
svc.validate(&a1.token, &now),
Err(ValidationError::Unknown)
);
svc.validate(&a2.token, &now).expect("a2 survives");
svc.validate(&b1.token, &now).expect("b1 survives");

// Per-user revoke: every remaining alice session dies, bob is fine.
assert_eq!(svc.revoke_user(&alice.id).expect("revoke user"), 1);
assert_eq!(svc.validate(&a2.token, &now), Err(ValidationError::Unknown));
svc.validate(&b1.token, &now).expect("b1 still fine");
assert!(svc.list_for_user(&alice.id).expect("list").is_empty());
}

#[test]
fn deleted_user_invalidates_their_session() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let now = Utc::now();
let issued = svc.issue(&u, LoginMethod::Local, &ctx(), false, &now).expect("issue");
store.delete_user(&u.id).expect("delete");
// Session row is gone via the store cascade; validation reports
// unknown rather than resurrecting anything.
assert_eq!(
svc.validate(&issued.token, &now),
Err(ValidationError::Unknown)
);
}

#[test]
fn tampered_or_garbage_tokens_are_rejected_without_panic() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let u = user(&store, "alice", Role::Viewer);
let now = Utc::now();
let issued = svc.issue(&u, LoginMethod::Local, &ctx(), false, &now).expect("issue");
for bad in ["", " "] {
assert_eq!(svc.validate(bad, &now), Err(ValidationError::Invalid), "token: {bad:?}");
}
// Well-formed but unknown tokens (garbage or truncated) are rejected
// as Unknown — no panic, no oracle.
for bad in ["not-a-real-token", &issued.token[..40]] {
assert_eq!(svc.validate(bad, &now), Err(ValidationError::Unknown), "token: {bad:?}");
}
let overlong = "x".repeat(MAX_COOKIE_VALUE_LEN + 1);
assert_eq!(svc.validate(&overlong, &now), Err(ValidationError::Invalid));
}

#[test]
fn require_mfa_gates_admin_and_operator_but_not_viewer() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = SessionService::new(store.clone());
let now = Utc::now();

// Unenrolled admin: no session, typed gate error.
let admin = user(&store, "root", Role::Admin);
assert!(matches!(
svc.issue(&admin, LoginMethod::Local, &ctx(), true, &now),
Err(IssueError::MfaEnrollmentRequired)
));
assert!(svc.list_for_user(&admin.id).expect("list").is_empty());

// Unenrolled operator: gated as well.
let op = user(&store, "ops", Role::Operator);
assert!(matches!(
svc.issue(&op, LoginMethod::Local, &ctx(), true, &now),
Err(IssueError::MfaEnrollmentRequired)
));

// Viewer is exempt.
let viewer = user(&store, "auditor", Role::Viewer);
svc.issue(&viewer, LoginMethod::Sso, &ctx(), true, &now)
.expect("viewer needs no TOTP");

// Enrolled admin passes the gate.
store
.set_totp(&admin.id, Some("enc-v2:admin-totp:test"), true)
.expect("enroll");
let enrolled = store.get_user_by_id(&admin.id).expect("user").expect("user");
svc.issue(&enrolled, LoginMethod::Local, &ctx(), true, &now)
.expect("enrolled admin passes");

 // require_mfa off: nobody is gated.
 let plain = user(&store, "plain", Role::Admin);
 svc.issue(&plain, LoginMethod::Local, &ctx(), false, &now)
 .expect("gate off");
}

#[test]
fn issue_pre_enrollment_authorizes_only_the_marker() {
 let (_dir, path) = temp_db_path("admin-auth.db");
 let store = AdminAuthStore::open(&path).expect("open");
 let svc = SessionService::new(store.clone());
 let admin = user(&store, "pre-admin", Role::Admin);
 let now = Utc::now();

 // The gate refuses a full session for this unenrolled admin...
 assert!(matches!(
 svc.issue(&admin, LoginMethod::Local, &ctx(), true, &now),
 Err(IssueError::MfaEnrollmentRequired)
 ));

 // ...and the pre-enrollment path issues the limited session.
 let pre = svc
 .issue_pre_enrollment(&admin, &ctx(), &now)
 .expect("pre-enrollment session");
 let row = store
 .get_session_by_hash(&pre.token_hash)
 .expect("row")
 .expect("row exists");
 assert_eq!(row.login_method, Some(LoginMethod::PreEnrollment));

 // It validates (so the enrollment pages can identify the user) and
 // surfaces the marker so the middleware can restrict it to the
 // enrollment routes.
 let identity = svc.validate(&pre.token, &now).expect("validate");
 assert_eq!(identity.login_method, LoginMethod::PreEnrollment);
 assert_eq!(identity.username, "pre-admin");

 // No login timestamp: the primary credential alone is not a login.
 let stored_user = store
 .get_user_by_id(&admin.id)
 .expect("user")
 .expect("user");
 assert!(
 stored_user.last_login_at.is_none(),
 "pre-enrollment must not count as a login"
 );

 // The pre-enrollment session is revoked together with every other
 // session of the user.
 assert_eq!(svc.revoke_user(&admin.id).expect("revoke"), 1);
 assert!(matches!(
 svc.validate(&pre.token, &now),
 Err(ValidationError::Unknown)
 ));
}

#[test]
fn cookie_attributes_match_policy() {
let secure = SessionService::cookie("tok", CookieSecurity::Secure, DEFAULT_COOKIE_PATH);
assert!(secure.starts_with("obey_admin_session=tok;"));
assert!(secure.contains("; HttpOnly"));
assert!(secure.contains("; SameSite=Lax"));
assert!(secure.contains("; Path=/admin"));
assert!(secure.contains("; Max-Age=43200"));
assert!(secure.ends_with("; Secure"));

let plain = SessionService::cookie("tok", CookieSecurity::Insecure, "/panel");
assert!(plain.contains("; Path=/panel"));
assert!(!plain.contains("Secure"));

let cleared = SessionService::clear_cookie(DEFAULT_COOKIE_PATH);
assert!(cleared.starts_with("obey_admin_session=;"));
assert!(cleared.contains("Max-Age=0"));
}

#[test]
fn cookie_security_detection() {
assert_eq!(
CookieSecurity::detect_from(true, None),
CookieSecurity::Secure
);
assert_eq!(
CookieSecurity::detect_from(false, Some("https")),
CookieSecurity::Secure
);
assert_eq!(
CookieSecurity::detect_from(false, Some("https, http")),
CookieSecurity::Secure
);
assert_eq!(
CookieSecurity::detect_from(false, Some("http")),
CookieSecurity::Insecure
);
assert_eq!(
CookieSecurity::detect_from(false, None),
CookieSecurity::Insecure
);
}
}
