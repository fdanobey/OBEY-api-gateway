//! User provisioning and management for the admin panel
//! (admin-sso-rbac-mfa, task 6; design.md §"Component 6: users").
//!
//! # Responsibilities
//!
//! * **SSO auto-provisioning** ([`UserService::provision_from_sso`]): a
//!   verified OIDC identity becomes a `viewer` (least privilege;
//!   promotion happens in the admin UI) via
//!   `AdminAuthStore::create_or_get_user`. The email domain must match
//!   `allowed_domains` when the list is non-empty (empty = allow-all);
//!   comparison is case-insensitive. Rejected domains surface as
//!   [`ProvisionError::DomainNotAllowed`] and are recorded as
//!   `sso.login.rejected` audit events.
//! * **Local users** ([`UserService::create_local_user`]): Argon2id PHC
//!   hashes produced under `spawn_blocking` (memory-hard KDF work never
//!   runs on a Tokio worker). Passwords shorter than
//!   [`MIN_PASSWORD_CHARS`] are rejected with a typed error.
//! * **MFA reset** ([`UserService::reset_mfa`]): clears the sealed TOTP
//!   seed, the enabled flag, the replay counter and every recovery code,
//!   writes an audit event, and revokes all of the user's sessions.
//! * **Login throttle seam**: [`UserService::local_login`] and
//!   [`UserService::verify_totp`] feed failures into the EXISTING
//!   `AdminThrottleState` (`crate::admin::AdminThrottleState`) through
//!   the small [`ThrottleSink`] trait — no new throttle state is
//!   introduced, and `admin/mod.rs` stays untouched.
//!
//! # Secrets discipline
//!
//! Only PHC password hashes ever reach the store; plaintext passwords
//! exist for the duration of one call. Errors never carry password
//! material, and audit details carry usernames only.

use argon2::password_hash::{PasswordHasher, PasswordVerifier};
use argon2::Argon2;

use super::store::{
 now_rfc3339, AdminAuthStore, AdminAuthStoreError, NewAuditEvent, Role, StoredUser,
};
use super::totp::{self, TotpError};

/// Minimum local-user password length (characters, not bytes).
pub const MIN_PASSWORD_CHARS: usize = 12;

/// Audit action for a rejected SSO domain.
pub const AUDIT_SSO_REJECTED: &str = "sso.login.rejected";
/// Audit action for a local login failure.
pub const AUDIT_LOGIN_FAILED: &str = "auth.failed";
/// Audit action for a local-user creation.
pub const AUDIT_USER_CREATED: &str = "user.created";
/// Audit action for a role change.
pub const AUDIT_ROLE_CHANGED: &str = "user.role_changed";
/// Audit action for a user deletion.
pub const AUDIT_USER_DELETED: &str = "user.deleted";
/// Audit action for an admin MFA reset.
pub const AUDIT_MFA_RESET: &str = "user.mfa_reset";

/// Typed errors for provisioning and user management.
#[derive(Debug, thiserror::Error)]
pub enum ProvisionError {
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("email domain is not in the SSO allow-list")]
DomainNotAllowed,
#[error("identity carries no email address to provision against")]
MissingEmail,
#[error("password must be at least {MIN_PASSWORD_CHARS} characters")]
PasswordTooShort,
#[error("password hashing failed")]
HashFailed,
#[error("invalid stored password hash")]
InvalidHash,
#[error("blocking task failed: {0}")]
TaskFailed(String),
#[error("user not found: {0}")]
UserNotFound(String),
}

/// Local-login failure: either the throttle already blocks the peer, or
/// the credentials were wrong (indistinguishably — no user-enumeration
/// oracle; a failure has already been fed to the throttle).
#[derive(Debug, thiserror::Error)]
pub enum LocalLoginError {
#[error("peer is throttled; retry after {0:?}")]
Throttled(std::time::Duration),
#[error("invalid username or password")]
InvalidCredentials,
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("invalid stored password hash")]
InvalidHash,
#[error("blocking task failed: {0}")]
TaskFailed(String),
}

/// Error from TOTP verification with throttle feeding.
#[derive(Debug, thiserror::Error)]
pub enum MfaVerifyError {
#[error("peer is throttled; retry later")]
Throttled,
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("TOTP verification failed: {0}")]
Invalid(#[from] TotpError),
}

/// Error from the admin MFA reset.
#[derive(Debug, thiserror::Error)]
pub enum ResetMfaError {
#[error("admin auth store error: {0}")]
Store(#[from] AdminAuthStoreError),
#[error("user not found: {0}")]
UserNotFound(String),
}

/// Input identity for [`UserService::provision_from_sso`].
#[derive(Debug, Clone, Copy)]
pub struct SsoProvisionInput<'a> {
/// Verified `email` claim (required for provisioning; the address
/// becomes the username).
pub email: Option<&'a str>,
/// Display name (OIDC `name` claim), stored on first provisioning.
pub display_name: Option<&'a str>,
/// Best-effort peer IP for audit attribution.
pub source_ip: Option<&'a str>,
}

// ------------------------------------------------------------------
// Throttle seam
// ------------------------------------------------------------------

/// Minimal feeding interface satisfied by the existing
/// `crate::admin::AdminThrottleState` (impl below), so this module never
/// creates or duplicates throttle state. `admin/mod.rs` is not touched;
/// production wiring passes the `AppState` throttle, tests use a
/// counting fake.
pub trait ThrottleSink: Send + Sync {
/// Record a failed attempt for `peer`; `Some(remaining)` once the
/// peer earned a backoff (threshold reached), `None` below it.
fn record_failure(&self, peer: &str) -> Option<std::time::Duration>;
/// Remaining backoff for `peer`, or `None` when not throttled.
fn backoff_remaining(&self, peer: &str) -> Option<std::time::Duration>;
}

impl ThrottleSink for crate::admin::AdminThrottleState {
fn record_failure(&self, peer: &str) -> Option<std::time::Duration> {
crate::admin::AdminThrottleState::record_failure(self, peer)
}

fn backoff_remaining(&self, peer: &str) -> Option<std::time::Duration> {
crate::admin::AdminThrottleState::backoff_remaining(self, peer)
}
}

/// Outcome of a successful local login or TOTP verification: the
/// authenticated user row. Kept as a named wrapper (rather than a bare
/// `StoredUser`) because `middleware.rs` destructures `.user` on this
/// type at several call sites; removing the wrapper is a middleware-
/// owned refactor.
#[derive(Debug, Clone, PartialEq)]
pub struct AuthenticatedUser {
 pub user: StoredUser,
}

/// User-directory service over the SQLite store.
#[derive(Clone)]
pub struct UserService {
store: AdminAuthStore,
}

impl std::fmt::Debug for UserService {
fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
f.debug_struct("UserService")
.field("store.path", &self.store.path())
.finish_non_exhaustive()
}
}

/// PHC string used for the equal-cost dummy verify on unknown usernames.
/// Valid Argon2id parameters with an unmatched hash — never verifies.
const DUMMY_VERIFY_HASH: &str =
 "$argon2id$v=19$m=19456,t=2,p=1$c29tZXNhbHRzb21lc2FsdA$RdescudvJCsgg3s+Q+3VO5j02+PWl1vFG2zmsQAHMzU";

impl UserService {
pub fn new(store: AdminAuthStore) -> Self {
Self { store }
}

/// The underlying store.
pub fn store(&self) -> &AdminAuthStore {
&self.store
}

// ------------------------------------------------------------------
// SSO provisioning
// ------------------------------------------------------------------

/// Provision (or fetch) the local user behind a verified SSO identity.
///
/// * Username = the email address (trimmed, lowercased).
/// * New users land as [`Role::Viewer`] — least privilege; promotion
///   happens in the admin UI (design: "SSO user has no role yet").
/// * `allowed_domains` empty = allow-all. A non-empty list requires the
///   email's domain (case-insensitive) to match one entry; a mismatch
///   is [`ProvisionError::DomainNotAllowed`] plus a
///   `sso.login.rejected` audit event, and no user row is created.
pub fn provision_from_sso(
&self,
identity: &SsoProvisionInput<'_>,
allowed_domains: &[String],
) -> Result<StoredUser, ProvisionError> {
let username = identity
.email
.map(str::trim)
.filter(|email| !email.is_empty())
.map(str::to_lowercase)
.ok_or(ProvisionError::MissingEmail)?;
if !Self::domain_allowed(&username, allowed_domains) {
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(username),
method: Some("sso".into()),
action: Some(AUDIT_SSO_REJECTED.into()),
detail: Some("email domain not in the SSO allow-list".into()),
source_ip: identity.source_ip.map(str::to_string),
})?;
return Err(ProvisionError::DomainNotAllowed);
}
let (user, created) = self
.store
.create_or_get_user(&username, identity.display_name, Role::Viewer)?;
if created {
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(username.clone()),
method: Some("sso".into()),
action: Some(AUDIT_USER_CREATED.into()),
detail: Some("auto-provisioned from SSO as viewer".into()),
source_ip: identity.source_ip.map(str::to_string),
})?;
}
self.store.record_login(&user.id)?;
Ok(user)
}

/// Does `email`'s domain match the allow-list? Empty list = allow-all;
/// entries compare case-insensitively, with or without a leading `@`.
/// An email without an `@` never matches a non-empty list.
pub fn domain_allowed(email: &str, allowed_domains: &[String]) -> bool {
if allowed_domains.is_empty() {
return true;
}
let Some(domain) = email.rsplit_once('@').map(|(_, domain)| domain) else {
return false;
};
allowed_domains.iter().any(|allowed| {
allowed
.trim()
.trim_start_matches('@')
.eq_ignore_ascii_case(domain)
})
}

// ------------------------------------------------------------------
// Local users
// ------------------------------------------------------------------

/// Hash a password with Argon2id (library defaults: m=19456, t=2, p=1)
/// under `spawn_blocking`, so the memory-hard KDF never runs on a
/// Tokio worker. Returns the PHC string (`$argon2id$v=19$...`).
pub async fn hash_password(password: String) -> Result<String, ProvisionError> {
tokio::task::spawn_blocking(move || {
let argon2 = Argon2::default();
argon2
.hash_password(password.as_bytes())
.map(|hash| hash.to_string())
.map_err(|_| ProvisionError::HashFailed)
})
.await
.map_err(|error| ProvisionError::TaskFailed(error.to_string()))?
}

/// Verify a password against a stored Argon2id PHC string under
/// `spawn_blocking`. `Ok(true)` on match, `Ok(false)` on mismatch, and
/// typed errors for corrupt hashes or task failure.
pub async fn verify_password(
password: String,
password_hash: String,
) -> Result<bool, ProvisionError> {
tokio::task::spawn_blocking(move || {
let parsed = argon2::password_hash::phc::PasswordHash::new(&password_hash)
.map_err(|_| ProvisionError::InvalidHash)?;
Ok(Argon2::default()
.verify_password(password.as_bytes(), &parsed)
.is_ok())
})
.await
.map_err(|error| ProvisionError::TaskFailed(error.to_string()))?
}

/// Create a local user with an Argon2id password hash. The password
/// must be at least [`MIN_PASSWORD_CHARS`] characters (typed rejection
/// otherwise); hashing runs under `spawn_blocking` and the PHC string
/// is persisted through `set_password_hash`. Duplicate usernames fail
/// with the store's constraint error.
pub async fn create_local_user(
&self,
username: &str,
password: &str,
role: Role,
) -> Result<StoredUser, ProvisionError> {
if password.chars().count() < MIN_PASSWORD_CHARS {
return Err(ProvisionError::PasswordTooShort);
}
let hash = Self::hash_password(password.to_string()).await?;
let user = StoredUser {
id: uuid::Uuid::new_v4().to_string(),
username: username.to_string(),
display_name: Some(username.to_string()),
role,
password_hash: Some(hash.clone()),
totp_enc: None,
totp_enabled: false,
last_totp_step: None,
created_at: Some(now_rfc3339()),
last_login_at: None,
};
self.store.create_user(&user)?;
self.store.set_password_hash(&user.id, Some(&hash))?;
self.store.insert_audit_event(&NewAuditEvent {
actor: Some("system".into()),
method: Some("local".into()),
action: Some(AUDIT_USER_CREATED.into()),
detail: Some(format!("created local user {username}")),
source_ip: None,
})?;
Ok(user)
}

/// Local username + password login.
///
/// Failure feeding: when the password does not verify (or the user has
/// no local password at all), exactly one failure is recorded on
/// `throttle` for `peer` and an `auth.failed` audit event is written; a
/// peer already throttled is rejected with [`LocalLoginError::Throttled`]
/// *before* any password work (and without recording another failure).
///
/// A nonexistent username follows the same path as a wrong password —
/// including an equal-cost dummy Argon2id verify, so response timing
/// does not become a user-enumeration oracle.
pub async fn local_login(
&self,
username: &str,
password: &str,
peer: &str,
throttle: &dyn ThrottleSink,
) -> Result<AuthenticatedUser, LocalLoginError> {
if let Some(remaining) = throttle.backoff_remaining(peer) {
return Err(LocalLoginError::Throttled(remaining));
}
let lookup = self
.store
.get_user_by_username(username)
.map_err(LocalLoginError::Store)?;
let outcome = match lookup {
Some(user) if user.password_hash.as_deref().is_some_and(|h| !h.is_empty()) => {
let hash = user.password_hash.clone().expect("checked above");
let verified = Self::verify_password(password.to_string(), hash)
.await
.map_err(|error| match error {
ProvisionError::InvalidHash => LocalLoginError::InvalidHash,
ProvisionError::TaskFailed(message) => LocalLoginError::TaskFailed(message),
other => LocalLoginError::TaskFailed(other.to_string()),
})?;
verified.then_some(user)
}
_ => {
// Equal-cost dummy verify: the peer learns nothing about which
// part of the credential was wrong.
let _ = Self::verify_password(password.to_string(), DUMMY_VERIFY_HASH.to_string()).await;
None
}
};
match outcome {
Some(user) => Ok(AuthenticatedUser { user }),
None => {
throttle.record_failure(peer);
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(username.to_string()),
method: Some("local".into()),
action: Some(AUDIT_LOGIN_FAILED.into()),
detail: Some("local login failed".into()),
source_ip: Some(peer.to_string()),
})?;
Err(LocalLoginError::InvalidCredentials)
}
}
}

/// TOTP second-factor verification for the MFA login step, with
/// throttle feeding: a failed code records exactly one failure on
/// `throttle` for `peer`; a throttled peer is rejected before any TOTP
/// work. On success the accepted step has been persisted by
/// `totp::verify_and_record` (same-step replay protection).
pub async fn verify_totp(
&self,
user_id: &str,
code: &str,
peer: &str,
throttle: &dyn ThrottleSink,
now_unix: u64,
) -> Result<AuthenticatedUser, MfaVerifyError> {
if throttle.backoff_remaining(peer).is_some() {
return Err(MfaVerifyError::Throttled);
}
let store = self.store.clone();
let user_id_owned = user_id.to_string();
let code = code.to_string();
let verify = tokio::task::spawn_blocking(move || {
totp::verify_and_record(&store, &user_id_owned, &code, now_unix)
})
.await
.map_err(|error| AdminAuthStoreError::TaskFailed(error.to_string()))?;
match verify {
Ok(_verified) => {
let user = self
.store
.get_user_by_id(user_id)?
.ok_or_else(|| {
AdminAuthStoreError::InvalidData("user vanished during mfa verify".into())
})?;
Ok(AuthenticatedUser { user })
}
Err(error) => {
throttle.record_failure(peer);
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(user_id.to_string()),
method: Some("local".into()),
action: Some(AUDIT_LOGIN_FAILED.into()),
detail: Some(format!("totp verify failed: {error}")),
source_ip: Some(peer.to_string()),
})?;
Err(MfaVerifyError::Invalid(error))
}
}
}

/// Set a user's role (admin UI action) with an audit event.
pub fn set_role(&self, user_id: &str, role: Role, actor: &str) -> Result<(), ProvisionError> {
self.store.update_role(user_id, role)?;
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(actor.to_string()),
method: Some("local".into()),
action: Some(AUDIT_ROLE_CHANGED.into()),
detail: Some(format!("role of {user_id} set to {}", role.as_str())),
source_ip: None,
})?;
Ok(())
}

/// Delete a user. The store purges dependent sessions, recovery codes
/// and TOTP state in the same transaction (cascade session
/// invalidation).
pub fn delete(&self, user_id: &str, actor: &str) -> Result<(), ProvisionError> {
self.store.delete_user(user_id)?;
self.store.insert_audit_event(&NewAuditEvent {
actor: Some(actor.to_string()),
method: Some("local".into()),
action: Some(AUDIT_USER_DELETED.into()),
detail: Some(format!("deleted user {user_id}")),
source_ip: None,
})?;
Ok(())
}

/// Admin MFA reset: clears the sealed TOTP seed, `totp_enabled` and the
/// replay counter (`set_totp(None, false)` nulls all three) plus every
/// recovery code, records a `user.mfa_reset` audit event, and revokes
/// ALL of the user's sessions so the reset takes effect everywhere.
pub fn reset_mfa(&self, user_id: &str, actor: &str) -> Result<(), ResetMfaError> {
// Fail early (and without side effects) on an unknown user.
self.store
.get_user_by_id(user_id)?
.ok_or_else(|| ResetMfaError::UserNotFound(user_id.to_string()))?;
self.store
.set_totp(user_id, None, false)
.map_err(ResetMfaError::Store)?;
self.store
.delete_recovery_codes(user_id)
.map_err(ResetMfaError::Store)?;
self.store
.delete_sessions_for_user(user_id)
.map_err(ResetMfaError::Store)?;
self.store
.insert_audit_event(&NewAuditEvent {
actor: Some(actor.to_string()),
method: Some("local".into()),
action: Some(AUDIT_MFA_RESET.into()),
detail: Some(format!("MFA reset for {user_id}")),
source_ip: None,
})
.map_err(ResetMfaError::Store)?;
Ok(())
}
}

#[cfg(test)]
mod tests {
use super::*;
use crate::admin::ADMIN_THROTTLE_MAX_FAILURES;
use crate::admin_auth::session::{SessionContext, SessionService, ValidationError};
use crate::admin_auth::store::LoginMethod;
use chrono::Utc;
use std::path::PathBuf;
use std::sync::Mutex;

fn temp_db_path(name: &str) -> (tempfile::TempDir, PathBuf) {
let dir = tempfile::tempdir().expect("temp dir");
let path = dir.path().join(name);
(dir, path)
}

fn service() -> (tempfile::TempDir, UserService) {
let (dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
(dir, UserService::new(store))
}

fn sso(email: &str) -> SsoProvisionInput<'_> {
SsoProvisionInput {
email: Some(email),
display_name: Some("Display Name"),
source_ip: Some("198.51.100.9"),
}
}

#[test]
fn sso_provisions_as_viewer_and_is_idempotent() {
let (_dir, svc) = service();
let user = svc
.provision_from_sso(&sso("Alice@Example.com"), &[])
.expect("provision");
assert_eq!(user.role, Role::Viewer, "least privilege on first login");
assert_eq!(user.username, "alice@example.com", "lowercased");
assert!(user.password_hash.is_none(), "SSO users have no local password");

// Second login returns the same row (no duplicate) and keeps a
// promotion: get-or-create never downgrades an existing role.
svc.store()
.update_role(&user.id, Role::Operator)
.expect("promote");
let again = svc
.provision_from_sso(&sso("alice@example.com"), &[])
.expect("provision again");
assert_eq!(again.id, user.id);
assert_eq!(again.role, Role::Operator);

let audit = svc.store().list_audit_events("user.", 10).expect("audit");
assert_eq!(
audit.iter().filter(|e| e.action.as_deref() == Some(AUDIT_USER_CREATED)).count(),
1,
"created exactly once"
);
assert!(
svc.store()
.list_audit_events(AUDIT_SSO_REJECTED, 10)
.expect("audit")
.is_empty()
);
}

#[test]
fn domain_allow_list_empty_means_allow_all() {
assert!(UserService::domain_allowed("a@b.com", &[]));
assert!(UserService::domain_allowed("no-at-sign", &[]));
}

#[test]
fn domain_allow_list_enforcement_is_case_insensitive() {
let allowed = vec!["Example.COM".to_string(), "@other.org".to_string()];
assert!(UserService::domain_allowed("u@example.com", &allowed));
assert!(UserService::domain_allowed("u@EXAMPLE.com", &allowed));
assert!(UserService::domain_allowed("u@other.org", &allowed));
assert!(!UserService::domain_allowed("u@evil.com", &allowed));
assert!(!UserService::domain_allowed("no-at-sign", &allowed));
// Subdomain suffixes do not match; only exact domains do.
assert!(!UserService::domain_allowed("u@sub.example.com", &allowed));
}

#[test]
fn rejected_domain_is_a_typed_error_and_audited() {
let (_dir, svc) = service();
let allowed = vec!["example.com".to_string()];
let error = svc
.provision_from_sso(&sso("mallory@evil.example"), &allowed)
.expect_err("must reject");
assert!(matches!(error, ProvisionError::DomainNotAllowed), "{error:?}");
// No user row was created.
assert!(svc
.store()
.get_user_by_username("mallory@evil.example")
.expect("lookup")
.is_none());
let audit = svc.store().list_audit_events(AUDIT_SSO_REJECTED, 10).expect("audit");
assert_eq!(audit.len(), 1);
assert_eq!(audit[0].actor.as_deref(), Some("mallory@evil.example"));
assert_eq!(audit[0].source_ip.as_deref(), Some("198.51.100.9"));
}

#[test]
fn missing_email_is_a_typed_error() {
let (_dir, svc) = service();
let error = svc
.provision_from_sso(
&SsoProvisionInput {
email: None,
display_name: None,
source_ip: None,
},
&[],
)
.expect_err("must reject");
assert!(matches!(error, ProvisionError::MissingEmail));
let blank = svc
.provision_from_sso(
&SsoProvisionInput {
email: Some(" "),
display_name: None,
source_ip: None,
},
&[],
)
.expect_err("must reject");
assert!(matches!(blank, ProvisionError::MissingEmail));
}

#[tokio::test]
async fn argon2id_roundtrip_and_phc_format() {
 let hash = UserService::hash_password("correct horse battery staple".into())
 .await
 .expect("hash");
 assert!(hash.starts_with("$argon2id$"), "PHC string: {hash}");
 // Assert the algorithm id only, not the exact cost parameters: the
 // library defaults may change between argon2 releases without the
 // persisted format becoming invalid.
 let parsed = argon2::password_hash::phc::PasswordHash::new(&hash)
 .expect("PHC string must parse");
 assert_eq!(parsed.algorithm.as_str(), "argon2id");
 assert!(
 UserService::verify_password("correct horse battery staple".into(), hash.clone())
 .await
 .expect("verify"),
 "correct password verifies"
 );
 assert!(
 !UserService::verify_password("wrong password!".into(), hash)
 .await
 .expect("verify"),
 "wrong password fails"
 );
}

#[tokio::test]
async fn corrupt_stored_hash_is_a_typed_error() {
let error = UserService::verify_password("whatever password".into(), "not-a-phc-string".into())
.await
.expect_err("must reject");
assert!(matches!(error, ProvisionError::InvalidHash));
}

#[tokio::test]
async fn create_local_user_persists_hash_and_rejects_short_passwords() {
let (_dir, svc) = service();
let short = svc
.create_local_user("bob", "short", Role::Admin)
.await
.expect_err("too short");
assert!(matches!(short, ProvisionError::PasswordTooShort));
assert!(svc.store().get_user_by_username("bob").expect("lookup").is_none());

let eleven = "a".repeat(MIN_PASSWORD_CHARS - 1);
assert!(matches!(
svc.create_local_user("bob", &eleven, Role::Admin)
.await
.expect_err("11 chars"),
ProvisionError::PasswordTooShort
));

let exact = "a".repeat(MIN_PASSWORD_CHARS);
svc.create_local_user("bob", &exact, Role::Admin)
.await
.expect("12 chars accepted");
let stored = svc
.store()
.get_user_by_username("bob")
.expect("lookup")
.expect("row");
let phc = stored.password_hash.expect("hash persisted");
assert!(phc.starts_with("$argon2id$"));
// The persisted hash verifies against the original password.
assert!(
UserService::verify_password(exact.clone(), phc)
.await
.expect("verify"),
"roundtrip"
);

// Duplicate username: the store's constraint error surfaces.
let dup = svc
.create_local_user("bob", &exact, Role::Viewer)
.await
.expect_err("duplicate");
assert!(matches!(dup, ProvisionError::Store(_)));
}

/// Counting fake standing in for `AdminThrottleState`.
struct CountingThrottle {
failures: Mutex<Vec<String>>,
throttled_peers: Mutex<Vec<String>>,
}

impl CountingThrottle {
fn new() -> Self {
Self {
failures: Mutex::new(Vec::new()),
throttled_peers: Mutex::new(Vec::new()),
}
}

fn failure_count(&self, peer: &str) -> usize {
self.failures
.lock()
.unwrap()
.iter()
.filter(|p| p.as_str() == peer)
.count()
}

fn set_throttled(&self, peer: &str) {
self.throttled_peers.lock().unwrap().push(peer.to_string());
}
}

impl ThrottleSink for CountingThrottle {
fn record_failure(&self, peer: &str) -> Option<std::time::Duration> {
self.failures.lock().unwrap().push(peer.to_string());
let count = self.failure_count(peer);
if count >= ADMIN_THROTTLE_MAX_FAILURES as usize {
Some(std::time::Duration::from_secs(15))
} else {
None
}
}
fn backoff_remaining(&self, peer: &str) -> Option<std::time::Duration> {
if self.throttled_peers.lock().unwrap().iter().any(|p| p == peer) {
Some(std::time::Duration::from_secs(15))
} else {
None
}
}
}

/// The real `AdminThrottleState` used as the production `ThrottleSink`:
/// failures increment and the throttle trips after the threshold.
struct RealThrottle(crate::admin::AdminThrottleState);

impl ThrottleSink for RealThrottle {
fn record_failure(&self, peer: &str) -> Option<std::time::Duration> {
self.0.record_failure(peer)
}
fn backoff_remaining(&self, peer: &str) -> Option<std::time::Duration> {
self.0.backoff_remaining(peer)
}
}

#[tokio::test]
async fn local_login_success_and_wrong_password_feeds_throttle() {
let (_dir, svc) = service();
let password = "tr0ub4dor&3xample";
let user = svc
.create_local_user("carol", password, Role::Operator)
.await
.expect("create");
let throttle = CountingThrottle::new();

// Correct credentials: no failure recorded.
let ok = svc
.local_login("carol", password, "10.0.0.1", &throttle)
.await
.expect("login ok");
assert_eq!(ok.user.id, user.id);
assert_eq!(throttle.failure_count("10.0.0.1"), 0);

// Wrong password: exactly one failure fed, indistinguishable error.
let wrong = svc
.local_login("carol", "not-the-password", "10.0.0.1", &throttle)
.await
.expect_err("wrong password");
assert!(matches!(wrong, LocalLoginError::InvalidCredentials));
assert_eq!(throttle.failure_count("10.0.0.1"), 1);
// The audit trail recorded the failure.
assert_eq!(
svc.store()
.list_audit_events(AUDIT_LOGIN_FAILED, 10)
.expect("audit")
.len(),
1
);
}

#[tokio::test]
async fn unknown_username_matches_wrong_password_behavior() {
let (_dir, svc) = service();
let throttle = CountingThrottle::new();
svc.create_local_user("dave", "dave-password-123", Role::Viewer)
.await
.expect("create");

// Unknown user: same error variant and same throttle feeding as a
// wrong password (no user-enumeration oracle).
let unknown = svc
.local_login("ghost", "dave-password-123", "10.0.0.2", &throttle)
.await
.expect_err("unknown user");
assert!(matches!(unknown, LocalLoginError::InvalidCredentials));
assert_eq!(throttle.failure_count("10.0.0.2"), 1);

// A real user without a local password (SSO-only) follows the same path.
svc.provision_from_sso(&sso("sso-only@example.com"), &[])
.expect("provision");
let sso_only = svc
.local_login("sso-only@example.com", "anything-at-all", "10.0.0.3", &throttle)
.await
.expect_err("no local password");
assert!(matches!(sso_only, LocalLoginError::InvalidCredentials));
assert_eq!(throttle.failure_count("10.0.0.3"), 1);
}

#[tokio::test]
async fn throttled_peer_is_rejected_before_password_work() {
let (_dir, svc) = service();
svc.create_local_user("erin", "erin-password-123", Role::Viewer)
.await
.expect("create");
let throttle = CountingThrottle::new();
throttle.set_throttled("10.0.0.4");
let error = svc
.local_login("erin", "erin-password-123", "10.0.0.4", &throttle)
.await
.expect_err("throttled");
assert!(matches!(error, LocalLoginError::Throttled(_)));
// No failure recorded: a throttled attempt must not extend the lockout.
assert_eq!(throttle.failure_count("10.0.0.4"), 0);
}

#[tokio::test]
async fn throttle_eventually_trips_with_the_real_state() {
let (_dir, svc) = service();
svc.create_local_user("frank", "frank-password-123", Role::Viewer)
.await
.expect("create");
let throttle = RealThrottle(crate::admin::AdminThrottleState::default());
for _ in 0..ADMIN_THROTTLE_MAX_FAILURES {
let error = svc
.local_login("frank", "wrong-password-00", "192.0.2.1", &throttle)
.await
.expect_err("wrong password");
assert!(matches!(error, LocalLoginError::InvalidCredentials));
}
// Threshold reached: the very next attempt is rejected up front with
// the backoff, even with the correct password.
let blocked = svc
.local_login("frank", "frank-password-123", "192.0.2.1", &throttle)
.await
.expect_err("must be throttled");
assert!(matches!(blocked, LocalLoginError::Throttled(_)));
// A different peer is unaffected.
svc.local_login("frank", "frank-password-123", "192.0.2.2", &throttle)
.await
.expect("other peer logs in");
}

#[tokio::test]
async fn totp_verify_feeds_throttle_and_accepts_a_valid_code() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open_with_key(&path, [9u8; 32]).expect("open keyed");
let svc = UserService::new(store.clone());
let user = svc
.create_local_user("gina", "gina-password-123", Role::Admin)
.await
.expect("create");
// Enroll TOTP directly through the totp module.
let enrollment = totp::enroll("OBEY Gateway", "gina").expect("enroll");
let sealed = totp::encrypt_seed(&store, &enrollment.secret).expect("seal");
store
.set_totp(&user.id, Some(&sealed), true)
.expect("persist seed");

let throttle = CountingThrottle::new();
let now = std::time::SystemTime::now()
.duration_since(std::time::UNIX_EPOCH)
.expect("clock")
.as_secs();

// Wrong code: one failure fed, typed error, no step recorded.
let wrong = svc
.verify_totp(&user.id, "000000", "10.1.0.1", &throttle, now)
.await
.expect_err("wrong code");
assert!(matches!(wrong, MfaVerifyError::Invalid(_)));
assert_eq!(throttle.failure_count("10.1.0.1"), 1);

// Correct code verifies and records the step.
let secret = totp::base32_decode(&enrollment.secret).expect("decode");
let code = totp::hotp(&secret, now / totp::PERIOD_SECONDS);
let ok = svc
.verify_totp(&user.id, &code, "10.1.0.1", &throttle, now)
.await
.expect("valid code");
assert_eq!(ok.user.id, user.id);
assert_eq!(throttle.failure_count("10.1.0.1"), 1, "success adds no failure");

// Replaying the same step is rejected (replay protection) and feeds
// the throttle.
let replay = svc
.verify_totp(&user.id, &code, "10.1.0.1", &throttle, now)
.await
.expect_err("replay");
assert!(matches!(replay, MfaVerifyError::Invalid(_)));
assert_eq!(throttle.failure_count("10.1.0.1"), 2);
}

#[tokio::test]
async fn totp_verify_rejects_a_throttled_peer() {
let (_dir, svc) = service();
let user = svc
.create_local_user("hank", "hank-password-123", Role::Viewer)
.await
.expect("create");
let throttle = CountingThrottle::new();
throttle.set_throttled("10.2.0.1");
let error = svc
.verify_totp(&user.id, "123456", "10.2.0.1", &throttle, 0)
.await
.expect_err("throttled");
assert!(matches!(error, MfaVerifyError::Throttled));
assert_eq!(throttle.failure_count("10.2.0.1"), 0, "no failure while throttled");
}

#[tokio::test]
async fn mfa_reset_clears_totp_recovery_and_sessions() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open_with_key(&path, [11u8; 32]).expect("open keyed");
let svc = UserService::new(store.clone());
let sessions = SessionService::new(store.clone());
let user = svc
.create_local_user("iris", "iris-password-123", Role::Admin)
.await
.expect("create");
let enrollment = totp::enroll("OBEY Gateway", "iris").expect("enroll");
let sealed = totp::encrypt_seed(&store, &enrollment.secret).expect("seal");
store
.set_totp(&user.id, Some(&sealed), true)
.expect("persist seed");
store
.record_totp_step(&user.id, 42)
.expect("record step");
store
.replace_recovery_codes(&user.id, &enrollment.recovery_code_hashes)
.expect("recovery codes");
let now = Utc::now();
let issued = sessions
.issue(&store.get_user_by_id(&user.id).expect("user").expect("user"), LoginMethod::Local, &SessionContext::default(), false, &now)
.expect("issue");

svc.reset_mfa(&user.id, "root-admin").expect("reset");

let cleared = store.get_user_by_id(&user.id).expect("user").expect("user");
assert!(cleared.totp_enc.is_none(), "seed cleared");
assert!(!cleared.totp_enabled, "flag cleared");
assert_eq!(cleared.last_totp_step, None, "replay counter reset");
assert!(store.list_recovery_codes(&user.id).expect("codes").is_empty());
// Session invalidation: the cookie no longer validates.
assert_eq!(
sessions.validate(&issued.token, &now),
Err(ValidationError::Unknown)
);
// Audit event recorded with the acting admin.
let audit = store
.list_audit_events(AUDIT_MFA_RESET, 10)
.expect("audit");
assert_eq!(audit.len(), 1);
assert_eq!(audit[0].actor.as_deref(), Some("root-admin"));
}

#[test]
fn mfa_reset_unknown_user_has_no_side_effects() {
let (_dir, svc) = service();
let error = svc.reset_mfa("no-such-id", "root-admin").expect_err("unknown");
assert!(matches!(error, ResetMfaError::UserNotFound(_)));
assert!(svc
.store()
.list_audit_events(AUDIT_MFA_RESET, 10)
.expect("audit")
.is_empty());
}

#[tokio::test]
async fn delete_user_cascades_session_invalidation() {
let (_dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let svc = UserService::new(store.clone());
let sessions = SessionService::new(store.clone());
let user = svc
.create_local_user("jack", "jack-password-123", Role::Viewer)
.await
.expect("create");
let now = Utc::now();
let issued = sessions
.issue(
&store.get_user_by_id(&user.id).expect("user").expect("user"),
LoginMethod::Local,
&SessionContext::default(),
false,
&now,
)
.expect("issue");
svc.delete(&user.id, "root-admin").expect("delete");
assert!(store.get_user_by_id(&user.id).expect("user").is_none());
assert_eq!(
sessions.validate(&issued.token, &now),
Err(ValidationError::Unknown),
"sessions die with the user"
);
let audit = store
.list_audit_events(AUDIT_USER_DELETED, 10)
.expect("audit");
assert_eq!(audit.len(), 1);
}

#[test]
fn set_role_updates_and_audits() {
let (_dir, svc) = service();
let user = svc
.provision_from_sso(&sso("kate@example.com"), &[])
.expect("provision");
svc.set_role(&user.id, Role::Operator, "root-admin")
.expect("set role");
let updated = svc
.store()
.get_user_by_id(&user.id)
.expect("user")
.expect("user");
assert_eq!(updated.role, Role::Operator);
let audit = svc
.store()
.list_audit_events(AUDIT_ROLE_CHANGED, 10)
.expect("audit");
assert_eq!(audit.len(), 1);
assert_eq!(audit[0].actor.as_deref(), Some("root-admin"));
}
}
