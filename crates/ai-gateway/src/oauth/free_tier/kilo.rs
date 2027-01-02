//! Kilo credential-lifecycle manager (task 5 of the
//! `oauth-free-tier-stacking` spec).
//!
//! [`KiloTokenManager`] owns the whole credential lifecycle for the
//! `kilo` free-tier preset:
//!
//! * **Session state machine** â€”
//! [`KiloSessionState::Unauthenticated`]/`Pending`/`Authenticated`/
//! `Expired`/`NeedsRelogin`.
//! * **Login** â€” `start_login` runs the same first-party device-auth
//! flow the official Kilo CLI uses (`POST /api/device-auth/codes` on
//! `api.kilo.ai`, then `GET /api/device-auth/codes/{code}` until the
//! user approves) and spawns the poll; a second call while a login is
//! in flight returns the SAME verification URL + user code (in-flight
//! dedupe).
//! * **Token lifetime** â€” the approved token is a long-lived API
//! token (the CLI treats it as non-expiring); the manager stores it
//! with a one-year horizon and no refresh token, so there is
//! deliberately no refresh machinery. An expired or rejected token
//! requires a re-login.
//! * **Readiness probe (Req 2.4)** â€” after a successful login the
//! manager probes `GET {base_url}/models` with the new Bearer; only a
//! passing probe flips the session to `Authenticated { ready: true }`.
//! A failed probe keeps the token (it is valid credential material)
//! but reports `Authenticated { ready: false }`.
//! * **Logout (Req 5.5)** â€” cancels any in-flight login, clears the
//! in-memory cache, and wipes every token from the store file.
//!
//! # Why not the RFC 8628 UTS device grant
//!
//! Kilo's UTS device grant requires a CIMD-hosted client metadata
//! document or a Kilo-assigned partner client id; the loopback
//! `/register` DCR endpoint only issues `authorization_code` clients
//! and rejects the device-code grant type. The first-party
//! `api.kilo.ai/api/device-auth` flow is what the official CLI uses
//! and needs no client id at all.
//!
//! # Endpoints injectability
//!
//! [`KiloEndpoints`] bundles the device-auth base URL and the
//! model-list probe base URL; production wiring is
//! [`KiloEndpoints::production`] and tests inject wiremock URLs so
//! the manager is fully drivable without real network access.
//!
//! # Security invariants
//!
//! * Token material is never logged (Req 5.4): access tokens and
//! device codes only flow through `#[tracing::instrument(skip(...))]`
//! boundaries and types with redacted `Debug` impls
//! ([`KiloCredentialCache`], [`KiloStoredCredentials`]).
//! * The in-memory token cache avoids per-request disk I/O; the
//! encrypted file is only touched on login, load, logout.
//! * No async lock guard is ever held across an `.await`: the
//! session-state and cache locks are separate `RwLock`s, written in
//! short critical sections that are dropped before the next await.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::{watch, Mutex, RwLock};
use tokio::task::JoinHandle;

use super::super::error::OAuthError;
use super::presets::KILO_DEFAULT_BASE_URL;
use super::store::{FreeTierCredentialStore, KiloStoredCredentials};
use crate::oauth::error::{scrub_secrets, truncate_error_body};

/// First-party Kilo API base hosting the device-auth endpoints the
/// official Kilo CLI uses (`/api/device-auth/codes`).
pub const KILO_DEVICE_AUTH_BASE_URL: &str = "https://api.kilo.ai";

/// Lifetime assumed for the approved device-auth token. Kilo's CLI
/// treats the token as non-expiring; the router stores a one-year
/// horizon so the session state machine has a concrete expiry and an
/// over-aged token forces a re-login.
const KILO_TOKEN_LIFETIME_SECS: u64 = 365 * 24 * 60 * 60;

/// Total-request timeout for a single device-auth round-trip: keeps
/// the admin login endpoint inside its 5 s budget even when Kilo hangs.
const DEVICE_AUTH_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Total-request timeout for the readiness model-list probe.
const READINESS_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Session state machine for the Kilo credential lifecycle (design
/// Component 3).
///
/// Mirrors the Copilot session shape with Kilo-specific semantics:
/// `Pending` covers an in-flight device-auth login, `Expired` marks a
/// token past its stored horizon (re-login required), and
/// `NeedsRelogin` marks a session whose token was rejected upstream.
/// Serialized with a `state` tag for the admin status endpoint;
/// carries only safe metadata, never token material.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase", tag = "state")]
pub enum KiloSessionState {
/// No stored credentials; user has not logged in.
Unauthenticated,
/// A device-auth login is in flight (user code issued).
Pending,
/// Access token held. `expires_at` is a Unix timestamp (seconds);
/// `ready` reports whether the readiness model-list probe passed
/// (Req 2.4). A token can be valid but not ready (probe failed).
Authenticated { expires_at: u64, ready: bool },
/// The token is past its stored horizon; re-login required.
Expired,
/// The access token was rejected upstream (401/403); re-login is
/// required.
NeedsRelogin,
}

/// Injectable endpoint set for the Kilo manager: the first-party
/// device-auth base URL and the gateway base URL used for the
/// readiness model-list probe. Production defaults come from the
/// constants above; wiremock tests inject mock URLs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KiloEndpoints {
/// First-party Kilo API base hosting `/api/device-auth/codes`.
pub device_auth_base_url: String,
/// Kilo gateway base URL (`{base_url}/models` is probed for
/// readiness; dispatch resolves preset base URLs separately).
pub base_url: String,
}

impl KiloEndpoints {
/// Production Kilo AI Gateway endpoints.
pub fn production() -> Self {
Self {
device_auth_base_url: KILO_DEVICE_AUTH_BASE_URL.to_string(),
base_url: KILO_DEFAULT_BASE_URL.to_string(),
}
}

/// Production endpoints with the readiness probe pointed at the
/// configured provider's effective `base_url` (the gateway wiring
/// passes the provider's resolved base URL so a custom
/// Kilo-compatible endpoint is probed instead of the default).
pub fn with_base_url(base_url: impl Into<String>) -> Self {
let base_url = base_url.into();
Self {
// An empty override means "no provider base URL configured":
// fall back to the preset default.
base_url: if base_url.trim().is_empty() {
KILO_DEFAULT_BASE_URL.to_string()
} else {
base_url
},
..Self::production()
}
}
}

/// Non-secret view of an in-flight device-grant login, returned by
/// [`KiloTokenManager::start_login`] on both fresh and deduped calls.
///
/// The verification URL and user code are exactly the values the human
/// user must see; nothing secret-shaped is carried (the device code
/// stays inside the manager).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginPrompt {
/// URL the user visits to approve the request.
pub verification_uri: String,
/// Short code the user types at the verification URL.
pub user_code: String,
/// Device-code lifetime in seconds (for UI countdowns).
pub expires_in: u64,
}

/// What a call to [`KiloTokenManager::start_login`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoginStart {
/// A fresh device flow was started; the poll task is in flight.
Started(LoginPrompt),
/// A login was already in flight (Req 2.3); the SAME verification
/// URL and user code are returned without starting a second flow.
InFlight(LoginPrompt),
}

/// In-memory snapshot of the credential material the manager needs on
/// the hot path.
///
/// Token fields are redacted by the manual `Debug` impl.
#[derive(Clone)]
struct KiloCredentialCache {
/// Access token used as the upstream Bearer. Never logged.
access_token: String,
/// Expiry of `access_token` as a Unix timestamp (seconds).
access_expires_at: u64,
}

impl fmt::Debug for KiloCredentialCache {
fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
f.debug_struct("KiloCredentialCache")
.field("access_token", &"<redacted>")
.field("access_expires_at", &self.access_expires_at)
.finish()
}
}

/// In-flight device-auth login bookkeeping (Req 2.3 dedupe target).
struct InFlightLogin {
prompt: LoginPrompt,
/// Cancellation sender for the poll task.
cancel: watch::Sender<bool>,
/// Handle to the spawned poll task (aborted on logout).
task: JoinHandle<()>,
}

impl InFlightLogin {
/// Abort the poll task. Idempotent — tokio `JoinHandle::abort` on an
/// already-finished task is a no-op.
fn abort(&self) {
self.task.abort();
}
}

/// State of the login slot while [`KiloTokenManager::start_login`]
/// runs its device-code round-trip.
enum LoginSlot {
/// Device-code issuance in progress; no prompt to show yet.
Starting,
/// Code issued; the poll task is running with a publishable prompt.
InFlight(InFlightLogin),
}

/// Kilo credential-lifecycle manager (design Component 3).
///
/// Cheap to share as an `Arc<KiloTokenManager>`; all mutable state
/// sits behind `RwLock` / `Mutex`. Mirrors the Copilot
/// `CopilotTokenManager` orchestration patterns with Kilo-specific
/// semantics (first-party device auth, readiness probe).
pub struct KiloTokenManager {
store: Arc<FreeTierCredentialStore<KiloStoredCredentials>>,
session_state: Arc<RwLock<KiloSessionState>>,
/// In-memory credential cache â€” the hot path (get_access_token)
/// never touches the disk (Req 5.1 "cache the token").
cache: Arc<RwLock<Option<KiloCredentialCache>>>,
/// Login slot (Req 2.3 dedupe target). `None` when no login is
/// pending. See [`LoginSlot`] for the two in-flight phases.
login: Arc<Mutex<Option<LoginSlot>>>,
/// Serializes every store mutation (load â†’ mutate â†’ save/delete)
/// across the login and logout paths, so a login persist can never
/// interleave with logout's wipe and resurrect tokens after the user
/// logged out. Never held across a network await â€” only around the
/// synchronous store critical section.
store_write: Arc<Mutex<()>>,
/// Bumped under `store_write` by every logout. A login that began
/// before the logout re-checks this before persisting and discards
/// its result when the generation moved, so a stale persist can never
/// overwrite the wipe.
logout_generation: Arc<AtomicU64>,
/// Last terminal device-auth login error message (Req 2.5),
/// surfaced through the admin status snapshot. `None` after a
/// successful login or logout.
last_login_error: Arc<Mutex<Option<String>>>,
http_client: reqwest::Client,
/// Injectable endpoints (production constants by default; wiremock
/// URLs under test).
endpoints: RwLock<KiloEndpoints>,
/// Negative-result cache for store reads: set once a store load
/// comes back empty, so the per-request hot path in api-key mode (no
/// OAuth session) is a pure in-memory read instead of disk +
/// decrypt. Reset on login/logout/session load.
store_known_empty: Arc<AtomicBool>,
}

/// Empty credential payload.
fn empty_credentials() -> KiloStoredCredentials {
KiloStoredCredentials {
client_id: String::new(),
access_token: String::new(),
refresh_token: String::new(),
access_expires_at: 0,
refresh_expires_at: 0,
scope: String::new(),
updated_at: 0,
}
}

/// Parsed device-auth approval: the minted token (metadata fields
/// like `userId`/`userEmail` are logged at debug only, never stored).
struct KiloLoginTokens {
access_token: String,
}

impl KiloTokenManager {
/// Construct a manager over an existing store and HTTP client with
/// explicitly injected endpoints (the design's
/// `new(store, endpoints, http)` signature; production wiring passes
/// [`KiloEndpoints::production`]).
///
/// The initial state is [`KiloSessionState::Unauthenticated`]; call
/// [`Self::load_existing_session`] afterwards to reconcile with
/// whatever is already on disk.
pub fn new(
store: FreeTierCredentialStore<KiloStoredCredentials>,
endpoints: KiloEndpoints,
http_client: reqwest::Client,
) -> Self {
Self::with_endpoints(store, http_client, endpoints)
}

/// Construct a manager with explicitly injected endpoints (tests
/// point these at wiremock); Copilot-blueprint argument order.
pub fn with_endpoints(
store: FreeTierCredentialStore<KiloStoredCredentials>,
http_client: reqwest::Client,
endpoints: KiloEndpoints,
) -> Self {
Self {
store: Arc::new(store),
session_state: Arc::new(RwLock::new(KiloSessionState::Unauthenticated)),
cache: Arc::new(RwLock::new(None)),
login: Arc::new(Mutex::new(None)),
store_write: Arc::new(Mutex::new(())),
logout_generation: Arc::new(AtomicU64::new(0)),
last_login_error: Arc::new(Mutex::new(None)),
http_client,
endpoints: RwLock::new(endpoints),
store_known_empty: Arc::new(AtomicBool::new(false)),
}
}

/// Read any credentials already on disk, prime the in-memory cache,
/// and reconcile [`Self::session_state`] (restart restore).
///
/// Mapping:
/// * No file / unreadable blob â†’ `Unauthenticated` (a corrupt store
/// is a warn + unauthenticated, design Error Handling 7).
/// * Stored access token still valid â†’ `Authenticated { ready:
/// true }` (the probe is a login-time gate; a token that worked
/// before the restart is served without a new probe).
/// * Access token expired â†’ `Expired` (re-login required; the
/// first-party token carries no refresh chain).
#[tracing::instrument(skip(self))]
pub async fn load_existing_session(&self) -> Result<(), OAuthError> {
let credentials = match self.store.load() {
Ok(creds) => creds,
Err(e) => {
tracing::warn!(
error = %e,
"kilo: stored credential file is unreadable; treating as unauthenticated"
);
None
}
};

let now = now_unix_secs();
let mut cache = self.cache.write().await;
let mut state = self.session_state.write().await;
match credentials {
None => {
*cache = None;
*state = KiloSessionState::Unauthenticated;
self.store_known_empty.store(true, Ordering::Release);
}
Some(creds) if !creds.access_token.is_empty() && creds.access_expires_at > now => {
*cache = Some(KiloCredentialCache {
access_token: creds.access_token,
access_expires_at: creds.access_expires_at,
});
*state = KiloSessionState::Authenticated {
expires_at: creds.access_expires_at,
ready: true,
};
self.store_known_empty.store(false, Ordering::Release);
}
Some(creds) if !creds.access_token.is_empty() => {
*cache = None;
*state = KiloSessionState::Expired;
self.store_known_empty.store(false, Ordering::Release);
}
// Token-less payload (e.g. a legacy registration-only stub):
// no credential to restore.
Some(_) => {
*cache = None;
*state = KiloSessionState::Unauthenticated;
self.store_known_empty.store(false, Ordering::Release);
}
}
Ok(())
}

/// Snapshot the current session state for read-only consumers
/// (admin status endpoint, router eligibility checks).
pub async fn session_state(&self) -> KiloSessionState {
self.session_state.read().await.clone()
}

/// Last terminal device-auth login error (Req 2.5), for the admin
/// status snapshot. `None` when the last login succeeded, was
/// cancelled, or the session was logged out / re-loaded.
///
/// Carries only the actionable `Display` text of the terminal
/// error (e.g. denial / code expiry) â€” never token material.
pub async fn last_login_error(&self) -> Option<String> {
self.last_login_error.lock().await.clone()
}

/// Start a device-auth login (Req 2.1 / 2.3).
///
/// A fresh call requests a device code from Kilo's first-party
/// device-auth endpoint and spawns the poll task; the session flips
/// to `Pending` and the user-facing prompt is returned. If a login is
/// already in flight (including the brief issuance round-trip of
/// another caller), the SAME verification URL and user code are
/// returned ([`LoginStart::InFlight`]) without issuing a second
/// device code.
///
/// The login mutex is NOT held across the network round-trip
/// (bounded by the 5 s issuance timeout): the slot is reserved with a
/// [`LoginSlot::Starting`] placeholder so cancel / logout are never
/// blocked behind the network call, and the code is published (or the
/// reservation cleared) when it settles.
#[tracing::instrument(skip(self))]
pub async fn start_login(&self) -> Result<LoginStart, OAuthError> {
// Req 2.3 dedupe, phase 1 â€” reserve the slot, return an
// already-published prompt, or fall in behind another caller's
// issuance round-trip.
enum Role {
/// We reserved the slot and perform the network leg.
Issuer,
/// An in-flight login is already published; dedupe onto it.
Dedupe(LoginPrompt),
/// Another caller is issuing a device code right now; wait
/// (bounded by the issuance timeout) for their prompt.
WaitExisting,
}
let role = {
let mut login = self.login.lock().await;
match login.as_ref() {
Some(LoginSlot::InFlight(in_flight)) => {
if !in_flight.task.is_finished() {
Role::Dedupe(in_flight.prompt.clone())
} else {
// A finished task is indistinguishable from no
// login; clear the slot and become the issuer.
let finished = login.take();
if let Some(LoginSlot::InFlight(finished)) = finished {
finished.abort();
}
*login = Some(LoginSlot::Starting);
Role::Issuer
}
}
Some(LoginSlot::Starting) => Role::WaitExisting,
None => {
*login = Some(LoginSlot::Starting);
Role::Issuer
}
}
};
match role {
Role::Dedupe(prompt) => return Ok(LoginStart::InFlight(prompt)),
Role::WaitExisting => {
// Another caller's issuance is in flight. Wait briefly for
// them to publish (their round-trip is bounded by the
// device-code timeout) and dedupe onto the published
// prompt. If their issuance failed (slot back to None),
// start our own flow â€” the failed caller released the
// reservation.
for _ in 0..100 {
tokio::time::sleep(Duration::from_millis(100)).await;
let login = self.login.lock().await;
match login.as_ref() {
Some(LoginSlot::InFlight(in_flight)) => {
return Ok(LoginStart::InFlight(in_flight.prompt.clone()));
}
Some(LoginSlot::Starting) => continue,
None => break,
}
}
// Slot is free (their issuance failed or was cleared):
// recurse to take the issuer role ourselves.
return Box::pin(self.start_login()).await;
}
Role::Issuer => {}
}
// Lock released: cancel/logout run freely while the network
// round-trip is in flight.

let endpoints = self.endpoints.read().await.clone();
let code = match request_device_auth_code(&self.http_client, &endpoints.device_auth_base_url).await
{
Ok(code) => code,
Err(e) => {
// Issuance failed: release the reservation so the next
// caller can retry (or pick up another waiter's flow).
self.clear_starting_slot().await;
return Err(e);
}
};

let prompt = LoginPrompt {
verification_uri: code.verification_url.clone(),
user_code: code.user_code.clone(),
expires_in: code.expires_in,
};

// Publish the code: re-acquire the slot and install the in-flight
// login. Only proceed when OUR reservation survived (logout may
// have cleared it mid-flight).
let published = {
let mut login = self.login.lock().await;
match login.as_ref() {
Some(LoginSlot::Starting) => {
// Flip to Pending before spawning so a status poll
// racing the spawn still observes the in-flight login.
{
let mut state = self.session_state.write().await;
*state = KiloSessionState::Pending;
}

let (cancel_tx, cancel_rx) = watch::channel(false);
let task = {
let http_client = self.http_client.clone();
let manager_endpoints = endpoints.clone();
let store = self.store.clone();
let session_state = self.session_state.clone();
let cache = self.cache.clone();
let login_slot = self.login.clone();
let last_login_error = self.last_login_error.clone();
let store_known_empty = self.store_known_empty.clone();
let store_write = self.store_write.clone();
let logout_generation = self.logout_generation.clone();
tokio::spawn(async move {
Self::run_login(
&http_client,
&manager_endpoints,
code,
cancel_rx,
store,
session_state,
cache,
login_slot,
last_login_error,
store_known_empty,
store_write,
logout_generation,
)
.await;
})
};
*login = Some(LoginSlot::InFlight(InFlightLogin {
prompt: prompt.clone(),
cancel: cancel_tx,
task,
}));
true
}
_ => false,
}
};
if !published {
// Logout resolved while our issuance was in flight: nothing
// was spawned, no task exists to abort, and the session was
// never flipped to Pending by us. Surface a retryable error;
// the slot semantics guarantee no orphaned device code.
tracing::warn!("kilo: login slot changed during device-code issuance; aborting start");
return Err(OAuthError::InvalidTokenResponse(
"login state changed during device-code issuance; retry the login".to_string(),
));
}

Ok(LoginStart::Started(prompt))
}

/// Clear a [`LoginSlot::Starting`] reservation left behind by a
/// failed device-code issuance. Only clears the slot when it is still
/// in the `Starting` phase â€” a published (or absent) slot is left
/// untouched.
async fn clear_starting_slot(&self) {
let mut login = self.login.lock().await;
if matches!(login.as_ref(), Some(LoginSlot::Starting)) {
*login = None;
}
}

/// Cancel an in-flight login (admin cancel endpoint). Idempotent.
///
/// Sends the cancellation signal and lets the poll task observe it
/// (the poll races every await against the watch channel), restore
/// the pre-login session state, and clear its own slot. The task is
/// NOT aborted here so the graceful state restore always runs;
/// [`Self::complete_logout`] force-aborts any remaining task after
/// signalling.
#[tracing::instrument(skip(self))]
pub async fn cancel_login(&self) {
let login = self.login.lock().await;
if let Some(LoginSlot::InFlight(in_flight)) = login.as_ref() {
let _ = in_flight.cancel.send(true);
}
}

/// Body of the spawned login task (Req 2.2 / 2.4 / 2.5).
///
/// Polls the first-party device-auth endpoint, then — on approval —
/// persists the minted token BEFORE flipping the session out of
/// `Pending`, runs the readiness model-list probe, and only then
/// reports `Authenticated { ready }`. Terminal errors return the
/// session to its on-disk truth so a failed first login never leaves
/// a misleading state behind. Terminal failures (denial / code expiry
/// / endpoint errors) also persist their actionable message into
/// `last_login_error` so the admin status endpoint can surface WHY
/// the login ended (Req 2.5); a successful login or a deliberate
/// cancellation clears it.
#[tracing::instrument(skip(http_client, manager_endpoints, code, cancel, store, session_state, cache, login_slot, last_login_error, store_known_empty, store_write, logout_generation))]
async fn run_login(
http_client: &reqwest::Client,
manager_endpoints: &KiloEndpoints,
code: DeviceAuthCode,
cancel: watch::Receiver<bool>,
store: Arc<FreeTierCredentialStore<KiloStoredCredentials>>,
session_state: Arc<RwLock<KiloSessionState>>,
cache: Arc<RwLock<Option<KiloCredentialCache>>>,
login_slot: Arc<Mutex<Option<LoginSlot>>>,
last_login_error: Arc<Mutex<Option<String>>>,
store_known_empty: Arc<AtomicBool>,
store_write: Arc<Mutex<()>>,
logout_generation: Arc<AtomicU64>,
) {
// Captured before the poll starts: the persist step compares it
// to detect a logout that happened while polling.
let login_generation = logout_generation.load(Ordering::Acquire);
let approval = match poll_device_auth_code(
http_client,
&manager_endpoints.device_auth_base_url,
&code,
cancel,
)
.await
{
Ok(approval) => approval,
Err(OAuthError::DeviceGrantCancelled) => {
// Deliberate cancellation — restore the pre-login
// state. Not a failure: leave any previous
// last-login-error untouched (cancel is not a denial).
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
Err(e) => {
tracing::warn!(error = %e, "kilo: device-auth login failed");
// Req 2.5: surface the specific terminal outcome (e.g.
// denied / expired) through the status snapshot instead of
// dropping it on the floor.
*last_login_error.lock().await = Some(e.to_string());
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
};

// Parse the approval, persist BEFORE use (Req 5.2), and prime the
// cache.
let tokens = match parse_login_tokens(&approval) {
Ok(tokens) => tokens,
Err(e) => {
tracing::warn!(error = %e, "kilo: device-auth approval was missing a token");
*last_login_error.lock().await = Some(e.to_string());
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
};

let now = now_unix_secs();
// Store critical section under `store_write`: a logout that lands
// while the poll was upstream has already wiped (and bumped the
// generation) — in that case the login persists nothing, so a
// logged-out session is never resurrected by a late approval.
let credentials = {
let _write = store_write.lock().await;
if logout_generation.load(Ordering::Acquire) != login_generation {
tracing::info!("kilo: logout raced the login poll; discarding the approved token");
*last_login_error.lock().await =
Some("login was superseded by a logout; start a new login".to_string());
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
let mut credentials = store.load().unwrap_or(None).unwrap_or_else(empty_credentials);
// The first-party flow has no OAuth client_id; keep the field
// empty so legacy DCR client_ids never leak into requests.
credentials.client_id = String::new();
credentials.access_token = tokens.access_token.clone();
credentials.refresh_token = String::new();
credentials.access_expires_at = now.saturating_add(KILO_TOKEN_LIFETIME_SECS);
credentials.refresh_expires_at = 0;
credentials.scope = String::new();
credentials.updated_at = now;
if let Err(e) = store.save(&credentials) {
tracing::warn!(error = %e, "kilo: failed to persist the login token; session left pending-free");
*last_login_error.lock().await = Some(format!("failed to persist credentials: {e}"));
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
credentials
};
store_known_empty.store(false, Ordering::Release);

// Cache before flipping the state so a racing get_access_token
// never observes Authenticated with an empty cache.
*cache.write().await = Some(KiloCredentialCache {
access_token: credentials.access_token.clone(),
access_expires_at: credentials.access_expires_at,
});

// Req 2.4: readiness model-list probe BEFORE reporting ready.
let ready = Self::probe_ready(http_client, manager_endpoints, &tokens.access_token).await;
{
let mut state = session_state.write().await;
*state = KiloSessionState::Authenticated {
expires_at: credentials.access_expires_at,
ready,
};
}
tracing::info!(ready, "kilo: login completed");

// Successful login clears the surfaced login error (Req 2.5).
*last_login_error.lock().await = None;

// Clear the in-flight slot so a subsequent start_login begins a
// fresh flow.
Self::clear_login_slot(&login_slot).await;
}

/// Restore the session to its on-disk truth after a terminal login
/// outcome (cancelled/denied/expired/failed persist).
async fn reset_login_state(
store: &Arc<FreeTierCredentialStore<KiloStoredCredentials>>,
session_state: &Arc<RwLock<KiloSessionState>>,
cache: &Arc<RwLock<Option<KiloCredentialCache>>>,
) {
let stored = store.load().unwrap_or(None);
let now = now_unix_secs();
let mut cache_guard = cache.write().await;
let mut state = session_state.write().await;
match stored {
Some(creds) if !creds.access_token.is_empty() && creds.access_expires_at > now => {
*cache_guard = Some(KiloCredentialCache {
access_token: creds.access_token,
access_expires_at: creds.access_expires_at,
});
*state = KiloSessionState::Authenticated {
expires_at: creds.access_expires_at,
ready: true,
};
}
Some(creds) if !creds.access_token.is_empty() => {
*cache_guard = None;
*state = KiloSessionState::Expired;
}
// Token-less payload: no credential existed before the login, so
// a failed/cancelled login returns to Unauthenticated.
_ => {
*cache_guard = None;
*state = KiloSessionState::Unauthenticated;
}
}
}

/// Clear the in-flight login slot (called by the poll task when it
/// reaches a terminal state; aborts nothing — the caller IS the
/// task).
async fn clear_login_slot(login_slot: &Arc<Mutex<Option<LoginSlot>>>) {
let mut slot = login_slot.lock().await;
if let Some(LoginSlot::InFlight(in_flight)) = slot.take() {
in_flight.abort();
}
}

/// Resolve the Kilo access token for dispatch (Req 5.1).
///
/// Serves from the in-memory cache only while the session is
/// `Authenticated`; an `Expired`/`NeedsRelogin`/`Pending` session
/// reports `None` even when a token is still cached (a rejected token
/// must fail over instead of being re-served). The first-party token
/// has no refresh chain, so an expired token needs a re-login.
pub async fn get_access_token(&self) -> Option<String> {
if !matches!(
*self.session_state.read().await,
KiloSessionState::Authenticated { .. }
) {
return None;
}
let cache = self.cache.read().await;
match cache.as_ref() {
Some(creds) if creds.access_expires_at > now_unix_secs() => {
Some(creds.access_token.clone())
}
_ => None,
}
}

/// No refresh chain exists for the first-party Kilo token: a forced
/// refresh is never able to mint a new token, so this always reports
/// `None` (callers fall back to re-login).
pub async fn force_refresh(&self) -> Option<String> {
None
}

/// Mark the session `NeedsRelogin` after an upstream 401/403 on the
/// access token (router rescue hook).
pub async fn mark_needs_relogin(&self) {
let mut state = self.session_state.write().await;
*state = KiloSessionState::NeedsRelogin;
}

/// Wipe the token from the store, cancel any in-flight login, clear
/// the in-memory cache, and reset the session to `Unauthenticated`.
pub async fn complete_logout(&self) -> Result<(), OAuthError> {
{
let login = self.login.lock().await;
match login.as_ref() {
Some(LoginSlot::InFlight(in_flight)) => {
let _ = in_flight.cancel.send(true);
in_flight.abort();
}
Some(LoginSlot::Starting) | None => {}
}
}
{
let _write = self.store_write.lock().await;
self.logout_generation.fetch_add(1, Ordering::AcqRel);
let deleted = self.store.delete().is_ok();
if !deleted {
tracing::warn!("kilo: failed to delete the store");
}
}
*self.cache.write().await = None;
*self.session_state.write().await = KiloSessionState::Unauthenticated;
*self.last_login_error.lock().await = None;
self.store_known_empty.store(true, Ordering::Release);
*self.login.lock().await = None;
Ok(())
}

/// Readiness probe (Req 2.4): `GET {base_url}/models` with the new
/// Bearer. Any 2xx counts as ready; transport errors and non-2xx
/// count as not-ready (the token is kept, only the flag is false).
#[tracing::instrument(skip(http, endpoints, access_token))]
async fn probe_ready(
http: &reqwest::Client,
endpoints: &KiloEndpoints,
access_token: &str,
) -> bool {
let url = format!("{}/models", endpoints.base_url.trim_end_matches('/'));
match http
.get(&url)
.header("authorization", format!("Bearer {access_token}"))
.timeout(READINESS_PROBE_TIMEOUT)
.send()
.await
{
Ok(response) => response.status().is_success(),
Err(e) => {
tracing::warn!(error = %e, "kilo: readiness model-list probe failed");
false
}
}
}

}

// ---- first-party device-auth wire client --------------------------------
//
// The same flow the official Kilo CLI uses: POST /api/device-auth/codes
// issues a user code, GET /api/device-auth/codes/{code} is polled until
// the user approves (200 with a token), denies (403), or the code
// expires (410). 202 = still pending.

/// Total-request timeout for a single device-auth poll round-trip.
const DEVICE_AUTH_POLL_TIMEOUT: Duration = Duration::from_secs(10);

/// Poll cadence for the device-auth status endpoint (the CLI polls
/// every 3 s; the endpoint has no mandated interval).
const DEVICE_AUTH_POLL_INTERVAL: Duration = Duration::from_secs(3);

/// A pending device-auth code issued by `POST /api/device-auth/codes`.
/// `code` is secret-shaped (whoever holds it can poll for the token)
/// and is redacted by the manual `Debug` impl.
pub struct DeviceAuthCode {
code: String,
user_code: String,
verification_url: String,
expires_in: u64,
}

impl fmt::Debug for DeviceAuthCode {
fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
f.debug_struct("DeviceAuthCode")
.field("code", &"<redacted>")
.field("user_code", &self.user_code)
.field("verification_url", &self.verification_url)
.field("expires_in", &self.expires_in)
.finish()
}
}

/// Approved device-auth payload: the minted token plus optional
/// issuer-reported metadata. Token material is redacted in `Debug`.
pub struct DeviceAuthApproval {
token: String,
user_id: Option<String>,
user_email: Option<String>,
}

impl fmt::Debug for DeviceAuthApproval {
fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
f.debug_struct("DeviceAuthApproval")
.field("token", &"<redacted>")
.field("user_id", &self.user_id)
.field("user_email", &self.user_email)
.finish()
}
}

/// Request a device-auth code from Kilo's first-party endpoint.
///
/// # Errors
///
/// - Transport failure (including the issuance timeout) →
/// [`OAuthError::DeviceGrantNetwork`]
/// - Non-success HTTP → [`OAuthError::DeviceGrantHttp`] (truncated body)
/// - Malformed JSON → [`OAuthError::DeviceGrantHttp`] with status 200
#[tracing::instrument(skip(http))]
pub async fn request_device_auth_code(
http: &reqwest::Client,
device_auth_base_url: &str,
) -> Result<DeviceAuthCode, OAuthError> {
let url = format!(
"{}/api/device-auth/codes",
device_auth_base_url.trim_end_matches('/')
);
let response = http
.post(&url)
.header("accept", "application/json")
.timeout(DEVICE_AUTH_REQUEST_TIMEOUT)
.send()
.await
.map_err(OAuthError::DeviceGrantNetwork)?;

let status = response.status();
if !status.is_success() {
let body = response.text().await.unwrap_or_default();
return Err(OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body(scrub_secrets(&body)),
});
}

let payload: serde_json::Value = response
.json()
.await
.map_err(|e| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body(format!("device-auth response was not JSON: {e}")),
})?;
let read = |field: &str| {
payload
.get(field)
.and_then(|value| value.as_str())
.map(str::to_string)
};
let code = read("code")
.filter(|code| !code.is_empty())
.ok_or_else(|| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body("device-auth response carried no code".to_string()),
})?;
let user_code = read("user_code")
.filter(|code| !code.is_empty())
.ok_or_else(|| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body("device-auth response carried no user_code".to_string()),
})?;
let verification_url = read("verificationUrl")
.filter(|url| !url.is_empty())
.ok_or_else(|| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body("device-auth response carried no verificationUrl".to_string()),
})?;
let expires_in = payload
.get("expiresIn")
.and_then(|value| value.as_u64())
.unwrap_or(600);

Ok(DeviceAuthCode {
code,
user_code,
verification_url,
expires_in,
})
}

/// Poll the device-auth status endpoint until a terminal state.
///
/// `202 {"status":"pending"}` keeps polling at
/// [`DEVICE_AUTH_POLL_INTERVAL`]; `200 {"status":"approved", token}`
/// returns the approval; `403` maps to
/// [`OAuthError::DeviceGrantDenied`]; `410` and the `expires_in`
/// horizon map to [`OAuthError::DeviceGrantExpired`]. Cancellation
/// is observed on every await.
#[tracing::instrument(skip(http, code, cancel))]
async fn poll_device_auth_code(
http: &reqwest::Client,
device_auth_base_url: &str,
code: &DeviceAuthCode,
mut cancel: watch::Receiver<bool>,
) -> Result<DeviceAuthApproval, OAuthError> {
let url = format!(
"{}/api/device-auth/codes/{}",
device_auth_base_url.trim_end_matches('/'),
code.code
);
let deadline = tokio::time::Instant::now() + Duration::from_secs(code.expires_in.max(1));
loop {
if tokio::time::Instant::now() >= deadline {
return Err(OAuthError::DeviceGrantExpired);
}
let response = {
let request = http
.get(&url)
.header("accept", "application/json")
.timeout(DEVICE_AUTH_POLL_TIMEOUT)
.send();
tokio::select! {
biased;
_ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
sent = request => sent,
}
}
.map_err(OAuthError::DeviceGrantNetwork)?;
let status = response.status();

match status.as_u16() {
202 => {}
403 => return Err(OAuthError::DeviceGrantDenied),
410 => return Err(OAuthError::DeviceGrantExpired),
s if (200..300).contains(&s) => {
let body = tokio::select! {
biased;
_ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
body = response.text() => body,
}
.map_err(OAuthError::DeviceGrantNetwork)?;
let payload: serde_json::Value = serde_json::from_str(&body).map_err(|e| {
OAuthError::DeviceGrantHttp {
status: s,
body: truncate_error_body(format!("approval was not JSON: {e}")),
}
})?;
let token = payload
.get("token")
.and_then(|value| value.as_str())
.filter(|token| !token.is_empty())
.ok_or_else(|| OAuthError::DeviceGrantHttp {
status: s,
body: truncate_error_body("approval carried no token".to_string()),
})?
.to_string();
return Ok(DeviceAuthApproval {
token,
user_id: payload
.get("userId")
.and_then(|value| value.as_str())
.map(str::to_string),
user_email: payload
.get("userEmail")
.and_then(|value| value.as_str())
.map(str::to_string),
});
}
other => {
return Err(OAuthError::DeviceGrantHttp {
status: other,
body: truncate_error_body("unexpected device-auth status".to_string()),
})
}
}

tokio::select! {
biased;
_ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
_ = tokio::time::sleep(DEVICE_AUTH_POLL_INTERVAL) => {}
}
}
}

/// Current wall-clock time as seconds since the Unix epoch, clamped
/// at 0 (same helper as the Copilot manager).
fn now_unix_secs() -> u64 {
SystemTime::now()
.duration_since(UNIX_EPOCH)
.map(|d| d.as_secs())
.unwrap_or(0)
}

/// Parse the approved device-auth payload (login path).
fn parse_login_tokens(approval: &DeviceAuthApproval) -> Result<KiloLoginTokens, OAuthError> {
let access_token = approval
.token
.clone();
if access_token.is_empty() {
return Err(OAuthError::InvalidTokenResponse(
"device-auth approval carried no token".to_string(),
));
}
Ok(KiloLoginTokens {
access_token,
})
}

#[cfg(test)]
mod tests {
use super::*;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn test_client() -> reqwest::Client {
reqwest::Client::builder().build().unwrap()
}

fn code_body(expires_in: u64) -> serde_json::Value {
serde_json::json!({
"code": "req-code-secret-1",
"user_code": "ABCD-1234",
"device_code": "dc-secret-1",
"verificationUrl": "https://app.kilo.ai/device-auth?code=ABCD-1234",
"expiresIn": expires_in,
"requestingClient": null
})
}

/// Issuance: POST /api/device-auth/codes with an empty JSON body
/// (no client_id), parsing code/user_code/verificationUrl/expiresIn.
#[tokio::test]
async fn device_auth_issuance_parses_all_fields() {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/api/device-auth/codes"))
.respond_with(ResponseTemplate::new(200).set_body_json(code_body(599)))
.expect(1)
.mount(&server)
.await;

let code = request_device_auth_code(&test_client(), &server.uri())
.await
.expect("issuance should succeed");
assert_eq!(code.user_code, "ABCD-1234");
assert_eq!(
code.verification_url,
"https://app.kilo.ai/device-auth?code=ABCD-1234"
);
assert_eq!(code.expires_in, 599);
// Secret-shaped code never appears in Debug output.
assert!(!format!("{code:?}").contains("req-code-secret-1"));
server.verify().await;
}

/// Issuance failure surfaces as a scrubbed DeviceGrantHttp error.
#[tokio::test]
async fn device_auth_issuance_http_error_is_scrubbed() {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/api/device-auth/codes"))
.respond_with(ResponseTemplate::new(429).set_body_string("Too many pending authorization requests. token=sekrit123"))
.mount(&server)
.await;

let result = request_device_auth_code(&test_client(), &server.uri()).await;
match result {
Err(OAuthError::DeviceGrantHttp { status: 429, body }) => {
assert!(body.contains("Too many pending"));
assert!(!body.contains("sekrit123"), "token-shaped material must be scrubbed");
}
other => panic!("expected DeviceGrantHttp 429, got {other:?}"),
}
}

/// Poll mapping: 202 keeps polling, 200 approved returns the token,
/// 403 denied, 410 expired.
#[tokio::test]
async fn device_auth_poll_maps_statuses() {
let server = MockServer::start().await;
// First poll pending, second approved.
Mock::given(method("GET"))
.and(path("/api/device-auth/codes/req-code-secret-1"))
.respond_with(
ResponseTemplate::new(202).set_body_string(r#"{"status":"pending"}"#),
)
.up_to_n_times(1)
.mount(&server)
.await;
Mock::given(method("GET"))
.and(path("/api/device-auth/codes/req-code-secret-1"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"status": "approved",
"token": "kilo-device-token-1",
"userId": "user_123",
"userEmail": "user@example.test"
})))
.expect(1)
.mount(&server)
.await;

let code = DeviceAuthCode {
code: "req-code-secret-1".to_string(),
user_code: "ABCD-1234".to_string(),
verification_url: "https://app.kilo.ai/device-auth".to_string(),
expires_in: 600,
};
let (cancel_tx, cancel_rx) = watch::channel(false);
let approval = poll_device_auth_code(&test_client(), &server.uri(), &code, cancel_rx)
.await
.expect("approved poll returns the token");
assert_eq!(approval.token, "kilo-device-token-1");
assert_eq!(approval.user_id.as_deref(), Some("user_123"));
assert!(!format!("{approval:?}").contains("kilo-device-token-1"));
drop(cancel_tx);
server.verify().await;

// 403 denied.
let server = MockServer::start().await;
Mock::given(method("GET"))
.and(path("/api/device-auth/codes/req-code-secret-1"))
.respond_with(ResponseTemplate::new(403))
.mount(&server)
.await;
let (_tx, rx) = watch::channel(false);
let denied = poll_device_auth_code(&test_client(), &server.uri(), &code, rx).await;
assert!(matches!(denied, Err(OAuthError::DeviceGrantDenied)));

// 410 expired.
let server = MockServer::start().await;
Mock::given(method("GET"))
.and(path("/api/device-auth/codes/req-code-secret-1"))
.respond_with(ResponseTemplate::new(410))
.mount(&server)
.await;
let (_tx, rx) = watch::channel(false);
let expired = poll_device_auth_code(&test_client(), &server.uri(), &code, rx).await;
assert!(matches!(expired, Err(OAuthError::DeviceGrantExpired)));
}

/// The provider base URL override drives the readiness probe target;
/// an empty override falls back to the preset default (R23).
#[test]
fn endpoints_with_base_url_overrides_only_the_probe_base() {
let custom = KiloEndpoints::with_base_url("https://kilo.example.test/api/v1/");
assert_eq!(custom.base_url, "https://kilo.example.test/api/v1/");
assert_eq!(custom.device_auth_base_url, KILO_DEVICE_AUTH_BASE_URL);

let blank = KiloEndpoints::with_base_url(" ");
assert_eq!(blank.base_url, KILO_DEFAULT_BASE_URL);
assert_eq!(blank, KiloEndpoints::production());
}

/// A stored token past its horizon is not served and needs a
/// re-login (no refresh chain exists).
#[tokio::test]
async fn expired_stored_token_is_not_served() {
let dir = tempfile::tempdir().expect("temp store dir").keep();
let store = FreeTierCredentialStore::new(dir.join("free_tier_kilo_expired.enc"));
store
.save(&KiloStoredCredentials {
client_id: String::new(),
access_token: "expired-token-1".to_string(),
refresh_token: String::new(),
access_expires_at: now_unix_secs().saturating_sub(10),
refresh_expires_at: 0,
scope: String::new(),
updated_at: now_unix_secs(),
})
.expect("seed expired token");

let manager = KiloTokenManager::new(store, KiloEndpoints::production(), test_client());
manager.load_existing_session().await.unwrap();
assert_eq!(manager.session_state().await, KiloSessionState::Expired);
assert_eq!(manager.get_access_token().await, None);
assert_eq!(manager.force_refresh().await, None);
}

/// Login happy path over wiremock: issuance + approval + models probe
/// stores the token encrypted, reports authenticated-ready, and
/// serves the Bearer.
#[tokio::test]
async fn login_stores_device_auth_token_and_reports_authenticated_ready() {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/api/device-auth/codes"))
.respond_with(ResponseTemplate::new(200).set_body_json(code_body(599)))
.expect(1)
.mount(&server)
.await;
Mock::given(method("GET"))
.and(path("/api/device-auth/codes/req-code-secret-1"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"status": "approved",
"token": "kilo-device-token-login",
"userId": "user_123"
})))
.mount(&server)
.await;
Mock::given(method("GET"))
.and(path("/api/v1/models"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"data": [{ "id": "kilo-auto/free" }]
})))
.mount(&server)
.await;

let dir = tempfile::tempdir().expect("temp store dir").keep();
let store = FreeTierCredentialStore::new(dir.join("free_tier_kilo_login.enc"));
let endpoints = KiloEndpoints {
device_auth_base_url: server.uri(),
base_url: format!("{}/api/v1", server.uri()),
};
let manager =
KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints);
let start = manager.start_login().await.expect("login should start");
let LoginStart::Started(prompt) = &start else {
panic!("expected a fresh login, got {start:?}");
};
assert_eq!(prompt.user_code, "ABCD-1234");
assert_eq!(manager.session_state().await, KiloSessionState::Pending);

for _ in 0..500 {
if let KiloSessionState::Authenticated { ready: true, .. } =
manager.session_state().await
{
break;
}
tokio::time::sleep(Duration::from_millis(10)).await;
}
match manager.session_state().await {
KiloSessionState::Authenticated { ready, .. } => assert!(ready),
other => panic!("expected authenticated-ready, got {other:?}"),
}

let stored = store.load().unwrap().expect("credentials stored");
assert_eq!(stored.access_token, "kilo-device-token-login");
assert_eq!(stored.refresh_token, "");
assert!(stored.access_expires_at > now_unix_secs());
assert!(manager.get_access_token().await.as_deref() == Some("kilo-device-token-login"));

// The raw store file never holds the token in plaintext.
let raw = std::fs::read_to_string(store.file_path()).unwrap();
assert!(!raw.contains("kilo-device-token-login"));
}
}
