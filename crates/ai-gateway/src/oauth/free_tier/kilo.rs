//! Kilo credential-lifecycle manager (task 5 of the
//! `oauth-free-tier-stacking` spec).
//!
//! [`KiloTokenManager`] owns the whole credential lifecycle for the
//! `kilo` free-tier preset around the task 2â€“4 primitives
//! ([`super::device_grant`], [`super::store`]):
//!
//! * **Session state machine** â€”
//! [`KiloSessionState::Unauthenticated`]/`Pending`/`Authenticated`/
//! `Expired`/`NeedsRelogin`.
//! * **One-time RFC 7591 dynamic client registration (Req 2.1)** â€” the
//! first login registers this installation at Kilo's registration
//! endpoint; the issued `client_id` is persisted encrypted inside
//! [`KiloStoredCredentials`] and reused on every later login, so DCR
//! runs at most once per installation.
//! * **Login (Req 2.1â€“2.6)** â€” `start_login` requests a device grant
//! with scope `kilo-gateway:inference` and spawns the poll; a second
//! call while a login is in flight returns the SAME verification URL +
//! user code (in-flight dedupe).
//! * **Refresh-token rotation, persist-before-use (Req 5.2)** â€” every
//! successful login or refresh writes the rotated refresh token to
//! the encrypted store BEFORE the new access token is served.
//! * **Background refresh (Req 5.1)** â€” 60 s tick; refresh when the
//! cached access token is within the 5-min pre-expiry window;
//! transient failures back off `2 s / 4 s / 8 s` for at most 3
//! attempts. All cadence constants come from
//! [`crate::oauth::lifecycle`] (shared with the OpenAI and Copilot
//! managers).
//! * **Refresh rejection (design Error 3)** â€” a dead-chain OAuth
//! error on refresh (`invalid_grant` / `invalid_client` /
//! `unauthorized_client`) marks the session `Expired` AND wipes the
//! encrypted store (a dead refresh chain has no future value);
//! transient 5xx/network failures, malformed payloads and any other
//! 4xx mark `Expired` but RETAIN the store so the next tick can
//! retry the still-valid chain. A refresh token past its own
//! `refresh_expires_at` is treated like `invalid_grant` (wipe,
//! retain `client_id`) without an upstream call.
//! * **Restart recovery (Req 5.3)** â€” a session restored as
//! `Expired` (expired access token, live refresh token) is recovered
//! by the background loop's next tick and by the inline
//! `get_access_token` refresh, without a re-login.
//! * **Inline refresh (Req 5.1)** â€” [`KiloTokenManager::get_access_token`]
//! refreshes ONCE inline when the cached token is expired or within
//! the pre-expiry window, before failing the attempt.
//! * **Readiness probe (Req 2.4)** â€” after a successful login or
//! refresh the manager probes `GET {base_url}/models` with the new
//! Bearer; only a passing probe flips the session to
//! `Authenticated { ready: true }`. A failed probe keeps the token
//! (it is valid credential material) but reports
//! `Authenticated { ready: false }`.
//! * **Logout (Req 5.5)** â€” cancels the refresh task (abort-safe),
//! cancels any in-flight login, clears the in-memory cache, and wipes
//! every token from the store file. Only the public `client_id` is
//! retained so the next login reuses the RFC 7591 registration
//! instead of registering this installation a second time.
//!
//! # Endpoints injectability
//!
//! [`KiloEndpoints`] bundles the registration, device-grant and
//! model-list endpoints plus the gateway base URL; production wiring
//! is [`KiloEndpoints::production`] and tests inject wiremock URLs so
//! the manager is fully drivable without real network access.
//!
//! # Security invariants
//!
//! * Token material is never logged (Req 5.4): access token, refresh
//! token and device codes only flow through
//! `#[tracing::instrument(skip(...))]` boundaries and types with
//! redacted `Debug` impls ([`KiloCredentialCache`],
//! [`KiloStoredCredentials`], [`DeviceCodeGrant`], [`DeviceGrantOutcome`]).
//! * The in-memory token cache avoids per-request disk I/O; the
//! encrypted file is only touched on login, refresh, load, logout.
//! * No async lock guard is ever held across an `.await`: the
//! session-state and cache locks are separate `RwLock`s, written in
//! short critical sections that are dropped before the next await.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::{watch, Mutex, RwLock};
use tokio::task::JoinHandle;

use super::super::error::OAuthError;
use super::super::lifecycle::{
backoff_delay_secs, BACKOFF_MAX_ATTEMPTS, REFRESH_TICK_INTERVAL, REFRESH_WINDOW_SECS,
};
use super::device_grant::{
poll_for_token, request_device_code, DeviceCodeGrant, DeviceGrantEndpointSet, DeviceGrantOutcome,
};
use super::presets::KILO_DEFAULT_BASE_URL;
use super::store::{FreeTierCredentialStore, KiloStoredCredentials};
use crate::oauth::error::{scrub_secrets, truncate_error_body};

/// RFC 7591 dynamic client registration endpoint (Kilo AI Gateway).
pub const KILO_REGISTRATION_URL: &str = "https://uts.kiloapps.io/register";

/// Device authorization endpoint (RFC 8628 Â§3.1; Kilo AI Gateway).
pub const KILO_DEVICE_CODE_URL: &str = "https://uts.kiloapps.io/device_authorization";

/// Token endpoint (device-grant polling and refresh; Kilo AI Gateway).
pub const KILO_TOKEN_URL: &str = "https://uts.kiloapps.io/token";

/// OAuth scope requested from the Kilo AI Gateway.
pub const KILO_OAUTH_SCOPE: &str = "kilo-gateway:inference";

/// Client name sent during RFC 7591 dynamic client registration.
const KILO_DCR_CLIENT_NAME: &str = "OBEY API Router";

/// Device-code grant type registered during DCR (RFC 8628 Â§3.4).
const DEVICE_CODE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Public-client token endpoint auth method (RFC 7591 `none`).
const TOKEN_ENDPOINT_AUTH_METHOD_NONE: &str = "none";

/// Refresh grant type registered during DCR (RFC 6749 Â§6).
const REFRESH_TOKEN_GRANT_TYPE: &str = "refresh_token";

/// Total-request timeout for the DCR round-trip: keeps the admin login
/// endpoint inside its 5 s budget even when Kilo hangs.
const DCR_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Total-request timeout for a single refresh round-trip (longer
/// than the device-code budget; refreshes run off the request path).
const REFRESH_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Total-request timeout for the readiness model-list probe.
const READINESS_PROBE_TIMEOUT: Duration = Duration::from_secs(10);

/// Session state machine for the Kilo credential lifecycle (design
/// Component 3).
///
/// Mirrors the Copilot session shape with Kilo-specific semantics:
/// `Pending` covers an in-flight device-grant login, `Expired` marks a
/// dead refresh chain (re-login required), and `NeedsRelogin` marks a
/// session whose token was rejected upstream while the chain might
/// still be valid. Serialized with a `state` tag for the admin status
/// endpoint; carries only safe metadata, never token material.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase", tag = "state")]
pub enum KiloSessionState {
/// No stored credentials; user has not logged in.
Unauthenticated,
/// A device-grant login is in flight (user code issued).
Pending,
/// Access token held. `expires_at` is a Unix timestamp (seconds);
/// `ready` reports whether the readiness model-list probe passed
/// (Req 2.4). A token can be valid but not ready (probe failed).
Authenticated { expires_at: u64, ready: bool },
/// The refresh chain is dead (`invalid_grant` on refresh) or the
/// token expired with no usable refresh token; re-login required.
Expired,
/// The access token was rejected upstream (401/403) while the
/// refresh chain might still be valid; re-login is required but the
/// store is retained for the inline/next-tick refresh retry.
NeedsRelogin,
}

/// Injectable endpoint set for the Kilo manager: the RFC 7591
/// registration endpoint, the device-grant endpoints, and the gateway
/// base URL used for the readiness model-list probe. Production
/// defaults come from the constants above; wiremock tests inject mock
/// URLs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KiloEndpoints {
/// RFC 7591 dynamic client registration endpoint.
pub registration_url: String,
/// Device authorization endpoint (device code issuance).
pub device_code_url: String,
/// Token endpoint (device-grant polling and refresh).
pub token_url: String,
/// Kilo gateway base URL (`{base_url}/models` is probed for
/// readiness; dispatch resolves preset base URLs separately).
pub base_url: String,
}

impl KiloEndpoints {
/// Production Kilo AI Gateway endpoints.
pub fn production() -> Self {
Self {
registration_url: KILO_REGISTRATION_URL.to_string(),
device_code_url: KILO_DEVICE_CODE_URL.to_string(),
token_url: KILO_TOKEN_URL.to_string(),
base_url: KILO_DEFAULT_BASE_URL.to_string(),
}
}

/// Production OAuth endpoints with the readiness probe pointed at
/// the configured provider's effective `base_url` (the gateway
/// wiring passes the provider's resolved base URL so a custom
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
/// Public OAuth client id (RFC 7591-registered; not a secret).
client_id: String,
/// Short-lived access token used as the upstream Bearer. Never
/// logged.
access_token: String,
/// Rotating refresh token. Never logged.
refresh_token: String,
/// Expiry of `access_token` as a Unix timestamp (seconds).
access_expires_at: u64,
/// Expiry of `refresh_token` as a Unix timestamp (seconds).
refresh_expires_at: u64,
/// Space-separated OAuth scope string granted by the issuer.
scope: String,
}

impl fmt::Debug for KiloCredentialCache {
fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
f.debug_struct("KiloCredentialCache")
.field("client_id", &self.client_id)
.field("access_token", &"<redacted>")
.field("refresh_token", &"<redacted>")
.field("access_expires_at", &self.access_expires_at)
.field("refresh_expires_at", &self.refresh_expires_at)
.field("scope", &self.scope)
.finish()
}
}

/// In-flight device-grant login bookkeeping (Req 2.3 dedupe target).
struct InFlightLogin {
prompt: LoginPrompt,
/// Cancellation sender for the poll task.
cancel: watch::Sender<bool>,
/// Handle to the spawned poll task (aborted on logout).
task: JoinHandle<()>,
}

impl InFlightLogin {
/// Abort the poll task. Idempotent â€” tokio `JoinHandle::abort` on an
/// already-finished task is a no-op.
fn abort(&self) {
self.task.abort();
}
}

/// State of the login slot while [`KiloTokenManager::start_login`]
/// runs its registration + device-grant round-trip.
enum LoginSlot {
/// Registration and/or device-code issuance in progress; no prompt
/// to show yet.
Starting,
/// Grant issued; the poll task is running with a publishable prompt.
InFlight(InFlightLogin),
}

/// Kilo credential-lifecycle manager (design Component 3).
///
/// Cheap to share as an `Arc<KiloTokenManager>`; all mutable state
/// sits behind `RwLock` / `Mutex`. Mirrors the Copilot
/// `CopilotTokenManager` orchestration patterns with Kilo-specific
/// semantics (RFC 7591 registration, rotating refresh tokens,
/// readiness probe).
pub struct KiloTokenManager {
store: Arc<FreeTierCredentialStore<KiloStoredCredentials>>,
session_state: Arc<RwLock<KiloSessionState>>,
/// In-memory credential cache â€” the hot path (get_access_token)
/// never touches the disk (Req 5.1 "cache the token").
cache: Arc<RwLock<Option<KiloCredentialCache>>>,
/// Login slot (Req 2.3 dedupe target). `None` when no login is
/// pending. See [`LoginSlot`] for the two in-flight phases.
login: Arc<Mutex<Option<LoginSlot>>>,
/// Background refresh task handle; aborted on logout. A synchronous
/// mutex: never held across an await, so async access is safe and
/// `start_refresh_loop` can record the handle without a spawn hop.
refresh_task: StdMutex<Option<JoinHandle<()>>>,
/// Single-flight guard around the refresh round-trip: N concurrent
/// dispatches at token expiry coalesce onto ONE refresh instead of
/// bursting the token endpoint (and racing refresh-token rotation â€”
/// reusing a rotated token earns `invalid_grant`).
single_flight: Arc<Mutex<()>>,
/// Serializes every store mutation (load â†’ mutate â†’ save/delete)
/// across the login, refresh and logout paths, so a dispatch-path
/// refresh persist can never interleave with logout's wipe and
/// resurrect tokens after the user logged out. Never held across a
/// network await â€” only around the synchronous store critical section.
store_write: Arc<Mutex<()>>,
/// Bumped under `store_write` by every logout. A refresh that began
/// before the logout re-checks this before persisting and discards
/// its result when the generation moved, so a stale persist can never
/// overwrite the wipe.
logout_generation: Arc<AtomicU64>,
/// Last terminal device-grant login error message (Req 2.5),
/// surfaced through the admin status snapshot. `None` after a
/// successful login or logout.
last_login_error: Arc<Mutex<Option<String>>>,
/// Weak self-reference for spawned child tasks (login/refresh) to
/// reach manager methods that need `Arc<Self>` (refresh-loop
/// restart) without forcing callers of [`Self::start_login`] to hold
/// an Arc. Populated by [`Self::start_refresh_loop`] /
/// [`Self::set_self_reference`]; stays `None` only until either is
/// called (gateway wiring always calls `start_refresh_loop`).
self_ref: StdMutex<Option<Weak<KiloTokenManager>>>,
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

/// Empty credential payload (registration-only baseline).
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

/// Parsed device-grant token payload (login path): access token,
/// optional rotating refresh token, lifetime, granted scope.
struct KiloLoginTokens {
access_token: String,
refresh_token: Option<String>,
expires_in: u64,
scope: Option<String>,
refresh_expires_in: Option<u64>,
}

/// Parsed refresh response (refresh path): same shape, refresh token
/// expected but tolerated absent (non-rotating issuers).
struct KiloRefreshedTokens {
access_token: String,
refresh_token: Option<String>,
expires_in: u64,
scope: Option<String>,
refresh_expires_in: Option<u64>,
}

/// Classification of a failed refresh round-trip.
#[derive(Debug, PartialEq, Eq)]
enum RefreshFailure {
/// A dead-chain OAuth error (`invalid_grant`, `invalid_client`,
/// `unauthorized_client`): the refresh chain is dead. Session â†’
/// `Expired`, store WIPED (design Error 3).
Rejected,
/// Transient 5xx / network / malformed payload: the chain may still
/// be valid. Session â†’ `Expired`, store RETAINED so the next tick
/// can retry.
Transient,
}

/// What the stored refresh chain looks like for an `Expired` session.
enum RefreshChain {
/// A refresh token that has not passed its own expiry: a refresh
/// may recover the session (Req 5.3).
Live,
/// A refresh token that is past its `refresh_expires_at`: the chain
/// is unrecoverable, so it is reconciled like `invalid_grant` (wipe,
/// retain `client_id`) WITHOUT an upstream call.
Dead,
/// No refresh token held: nothing to recover from.
Absent,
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
refresh_task: StdMutex::new(None),
single_flight: Arc::new(Mutex::new(())),
store_write: Arc::new(Mutex::new(())),
logout_generation: Arc::new(AtomicU64::new(0)),
last_login_error: Arc::new(Mutex::new(None)),
self_ref: StdMutex::new(None),
http_client,
endpoints: RwLock::new(endpoints),
store_known_empty: Arc::new(AtomicBool::new(false)),
}
}

/// Read any credentials already on disk, prime the in-memory cache,
/// and reconcile [`Self::session_state`] (Req 5.3 restart restore).
///
/// Mapping:
/// * No file / unreadable blob â†’ `Unauthenticated` (a corrupt store
/// is a warn + unauthenticated, design Error Handling 7).
/// * Stored access token still valid â†’ `Authenticated { ready:
/// true }` (the probe is a login-time gate; a token that worked
/// before the restart is served without a new probe).
/// * Access token expired, refresh token held â†’ `Expired` until the
/// background loop's first refresh restores `Authenticated`
/// (restart wiring calls `start_refresh_loop` afterwards).
/// * Access token expired, no refresh token â†’ `Expired`.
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
client_id: creds.client_id,
access_token: creds.access_token,
refresh_token: creds.refresh_token,
access_expires_at: creds.access_expires_at,
refresh_expires_at: creds.refresh_expires_at,
scope: creds.scope,
});
*state = KiloSessionState::Authenticated {
expires_at: creds.access_expires_at,
ready: true,
};
self.store_known_empty.store(false, Ordering::Release);
}
Some(creds) if has_usable_credential(&creds) => {
*cache = None;
*state = KiloSessionState::Expired;
self.store_known_empty.store(false, Ordering::Release);
}
// Registration-only payload (public client_id, no tokens — e.g.
// after logout or a first-login DCR): no credential to restore.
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

/// Last terminal device-grant login error (Req 2.5), for the admin
/// status snapshot. `None` when the last login succeeded, was
/// cancelled, or the session was logged out / re-loaded.
///
/// Carries only the actionable `Display` text of the terminal
/// error (e.g. denial / device-code expiry) â€” never token material.
pub async fn last_login_error(&self) -> Option<String> {
self.last_login_error.lock().await.clone()
}

/// Start a device-grant login (Req 2.1 / 2.3).
///
/// A fresh call ensures an RFC 7591 `client_id` (registering this
/// installation on first use and persisting it encrypted), requests
/// a device grant and spawns the poll task; the session flips to
/// `Pending` and the user-facing prompt is returned. If a login is
/// already in flight (including the brief registration + issuance
/// round-trip of another caller), the SAME verification URL and user
/// code are returned ([`LoginStart::InFlight`]) without issuing a
/// second device code.
///
/// The login mutex is NOT held across the network round-trips
/// (bounded by the DCR/device-code 5 s timeouts): the slot is
/// reserved with a [`LoginSlot::Starting`] placeholder so cancel /
/// logout are never blocked behind the network call, and the grant
/// is published (or the reservation cleared) when it settles.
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
// DCR + device-code timeouts) and dedupe onto the
// published prompt. If their issuance failed (slot back to
// None), start our own flow â€” the failed caller released
// the reservation.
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
// round-trips are in flight.

// Req 2.1: ensure a client_id â€” reuse the persisted one, or
// register this installation once and persist it encrypted.
let client_id = match self.ensure_client_id().await {
Ok(client_id) => client_id,
Err(e) => {
self.clear_starting_slot().await;
return Err(e);
}
};

let endpoints = self.endpoints.read().await.clone();
let grant_endpoints = DeviceGrantEndpointSet {
device_code_url: endpoints.device_code_url.clone(),
token_url: endpoints.token_url.clone(),
client_id: client_id.clone(),
scope: KILO_OAUTH_SCOPE.to_string(),
};
let grant = match request_device_code(&self.http_client, &grant_endpoints).await {
Ok(grant) => grant,
Err(e) => {
// Issuance failed: release the reservation so the next
// caller can retry (or pick up another waiter's flow).
self.clear_starting_slot().await;
return Err(e);
}
};

let prompt = LoginPrompt {
verification_uri: grant.verification_uri.clone(),
user_code: grant.user_code.clone(),
expires_in: grant.expires_at.saturating_sub(now_unix_secs()),
};

// Publish the grant: re-acquire the slot and install the in-flight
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
let poll_endpoints = grant_endpoints.clone();
let store = self.store.clone();
let session_state = self.session_state.clone();
let cache = self.cache.clone();
let login_slot = self.login.clone();
let last_login_error = self.last_login_error.clone();
let store_known_empty = self.store_known_empty.clone();
let store_write = self.store_write.clone();
let logout_generation = self.logout_generation.clone();
let manager_self = self.self_reference();
tokio::spawn(async move {
Self::run_login(
&http_client,
&manager_endpoints,
&poll_endpoints,
client_id.clone(),
grant,
cancel_rx,
store,
session_state,
cache,
login_slot,
last_login_error,
manager_self,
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
/// failed registration/device-code issuance. Only clears the slot
/// when it is still in the `Starting` phase â€” a published (or
/// absent) slot is left untouched.
async fn clear_starting_slot(&self) {
let mut login = self.login.lock().await;
if matches!(login.as_ref(), Some(LoginSlot::Starting)) {
*login = None;
}
}

/// Resolve the OAuth `client_id` for device-grant requests (Req
/// 2.1): the persisted one when the store already holds it, else a
/// fresh RFC 7591 registration whose `client_id` is persisted
/// encrypted immediately (DCR at most once per installation).
async fn ensure_client_id(&self) -> Result<String, OAuthError> {
if let Some(client_id) = self.cached_client_id().await {
return Ok(client_id);
}
if self.store_known_empty.load(Ordering::Acquire) {
return self.register_client_id().await;
}
match self.store.load() {
Ok(Some(creds)) if !creds.client_id.is_empty() => Ok(creds.client_id),
Ok(_) => {
self.store_known_empty.store(true, Ordering::Release);
self.register_client_id().await
}
Err(e) => {
// Unreadable store: nothing reusable on disk; register (the
// save below overwrites the corrupt blob).
tracing::warn!(
error = %e,
"kilo: store unreadable while resolving client_id; re-registering"
);
self.register_client_id().await
}
}
}

/// The cached `client_id`, when a credential is primed in memory.
async fn cached_client_id(&self) -> Option<String> {
self.cache
.read()
.await
.as_ref()
.map(|creds| creds.client_id.clone())
.filter(|client_id| !client_id.is_empty())
}

/// Perform RFC 7591 dynamic client registration and persist the
/// issued `client_id` encrypted before first use (Req 2.1). A
/// registration that cannot be persisted is not used: the next
/// login would re-register, so a crash never orphans a client_id.
async fn register_client_id(&self) -> Result<String, OAuthError> {
let registration_url = self.endpoints.read().await.registration_url.clone();
let response = self
.http_client
.post(&registration_url)
.timeout(DCR_REQUEST_TIMEOUT)
.json(&serde_json::json!({
"client_name": KILO_DCR_CLIENT_NAME,
"grant_types": [DEVICE_CODE_GRANT_TYPE, REFRESH_TOKEN_GRANT_TYPE],
"token_endpoint_auth_method": TOKEN_ENDPOINT_AUTH_METHOD_NONE,
"scope": KILO_OAUTH_SCOPE,
}))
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
let payload = response
.json::<serde_json::Value>()
.await
.map_err(|e| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body(format!("registration response was not JSON: {e}")),
})?;
let client_id = payload
.get("client_id")
.and_then(|value| value.as_str())
.filter(|client_id| !client_id.is_empty())
.ok_or_else(|| OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body("registration response carried no client_id".to_string()),
})?
.to_string();

// Persist the client_id encrypted: when a credential is already
// stored, keep its tokens; otherwise write a registration-only
// payload the next login completes. Under `store_write` so the
// read-modify-write cannot interleave with a refresh persist or a
// logout wipe.
let client_id = {
let _write = self.store_write.lock().await;
let mut credentials = self.store.load().unwrap_or(None).unwrap_or_else(empty_credentials);
credentials.client_id = client_id.clone();
credentials.updated_at = now_unix_secs();
self.store.save(&credentials)?;
self.store_known_empty.store(false, Ordering::Release);
credentials.client_id
};
Ok(client_id)
}

/// Record the manager's own `Arc` so spawned child tasks (login /
/// refresh) can call `Arc<Self>`-consuming methods such as the
/// post-login refresh-loop restart. Called by
/// [`Self::start_refresh_loop`] (gateway wiring always invokes it);
/// direct construction in tests may call it explicitly.
pub fn set_self_reference(self: &Arc<Self>) {
let mut slot = self.self_ref.lock().expect("self_ref mutex poisoned");
*slot = Some(Arc::downgrade(self));
}

/// Upgrade the recorded self-reference, if one was set.
fn self_reference(&self) -> Option<Arc<KiloTokenManager>> {
self.self_ref
.lock()
.expect("self_ref mutex poisoned")
.as_ref()
.and_then(Weak::upgrade)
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
/// Polls the device-grant token endpoint, then â€” on success â€”
/// persists the token set (rotated refresh token included) BEFORE
/// flipping the session out of `Pending`, runs the readiness
/// model-list probe, and only then reports `Authenticated { ready }`.
/// Terminal errors return the session to its on-disk truth so a
/// failed first login never leaves a misleading state behind.
/// Terminal device-grant failures (denial / code expiry / endpoint
/// errors) also persist their actionable message into
/// `last_login_error` so the admin status endpoint can surface WHY
/// the login ended (Req 2.5); a successful login or a deliberate
/// cancellation clears it.
#[tracing::instrument(skip(http_client, manager_endpoints, poll_endpoints, grant, cancel, store, session_state, cache, login_slot, last_login_error, manager_self, store_known_empty))]
async fn run_login(
http_client: &reqwest::Client,
manager_endpoints: &KiloEndpoints,
poll_endpoints: &DeviceGrantEndpointSet,
client_id: String,
grant: DeviceCodeGrant,
cancel: watch::Receiver<bool>,
store: Arc<FreeTierCredentialStore<KiloStoredCredentials>>,
session_state: Arc<RwLock<KiloSessionState>>,
cache: Arc<RwLock<Option<KiloCredentialCache>>>,
login_slot: Arc<Mutex<Option<LoginSlot>>>,
last_login_error: Arc<Mutex<Option<String>>>,
manager_self: Option<Arc<KiloTokenManager>>,
store_known_empty: Arc<AtomicBool>,
store_write: Arc<Mutex<()>>,
logout_generation: Arc<AtomicU64>,
) {
// Captured before the poll starts: the persist step compares it
// to detect a logout that happened while polling.
let login_generation = logout_generation.load(Ordering::Acquire);
let outcome = match poll_for_token(http_client, poll_endpoints, &grant, cancel).await {
Ok(outcome) => outcome,
Err(OAuthError::DeviceGrantCancelled) => {
// Deliberate cancellation â€” restore the pre-login
// state. Not a failure: leave any previous
// last-login-error untouched (cancel is not a denial).
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
Err(e) => {
tracing::warn!(error = %e, "kilo: device-grant login failed");
// Req 2.5: surface the specific terminal outcome (e.g.
// access_denied / expired_token) through the status
// snapshot instead of dropping it on the floor.
*last_login_error.lock().await = Some(e.to_string());
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
};

// Parse the grant payload, persist BEFORE use (Req 5.2), and prime
// the cache.
let tokens = match parse_login_tokens(&outcome) {
Ok(tokens) => tokens,
Err(e) => {
tracing::warn!(error = %e, "kilo: device-grant payload was missing an access token");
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
tracing::info!("kilo: logout raced the login poll; discarding the approved tokens");
*last_login_error.lock().await =
Some("login was superseded by a logout; start a new login".to_string());
Self::reset_login_state(&store, &session_state, &cache).await;
Self::clear_login_slot(&login_slot).await;
return;
}
let mut credentials = store.load().unwrap_or(None).unwrap_or_else(empty_credentials);
credentials.client_id = client_id;
credentials.access_token = tokens.access_token.clone();
credentials.refresh_token = tokens.refresh_token.clone().unwrap_or_default();
credentials.access_expires_at = now.saturating_add(tokens.expires_in);
credentials.refresh_expires_at = tokens
.refresh_expires_in
.unwrap_or(0)
.saturating_add(now);
credentials.scope = tokens.scope.clone().unwrap_or_else(|| KILO_OAUTH_SCOPE.to_string());
credentials.updated_at = now;
if let Err(e) = store.save(&credentials) {
tracing::warn!(error = %e, "kilo: failed to persist login tokens; session left pending-free");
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
client_id: credentials.client_id.clone(),
access_token: credentials.access_token.clone(),
refresh_token: credentials.refresh_token.clone(),
access_expires_at: credentials.access_expires_at,
refresh_expires_at: credentials.refresh_expires_at,
scope: credentials.scope.clone(),
});

// Req 2.4: readiness model-list probe BEFORE reporting ready.
let ready = probe_ready(http_client, manager_endpoints, &tokens.access_token).await;
{
let mut state = session_state.write().await;
*state = KiloSessionState::Authenticated {
expires_at: credentials.access_expires_at,
ready,
};
}
tracing::info!(ready, "kilo: login completed");

// Successful login clears the surfaced login error (Req 2.5) and
// revives the background refresh loop (logout aborted the previous
// one; restart is idempotent so no loops ever stack). Skipped only
// when the manager was never wired with a self reference
// (unit-test harnesses).
*last_login_error.lock().await = None;
if let Some(manager) = manager_self.as_ref() {
manager.restart_refresh_loop();
}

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
client_id: creds.client_id,
access_token: creds.access_token,
refresh_token: creds.refresh_token,
access_expires_at: creds.access_expires_at,
refresh_expires_at: creds.refresh_expires_at,
scope: creds.scope,
});
*state = KiloSessionState::Authenticated {
expires_at: creds.access_expires_at,
ready: true,
};
}
Some(creds) if has_usable_credential(&creds) => {
*cache_guard = None;
*state = KiloSessionState::Expired;
}
// Registration-only payload: no credential existed before the
// login, so a failed/cancelled login returns to Unauthenticated.
_ => {
*cache_guard = None;
*state = KiloSessionState::Unauthenticated;
}
}
}

/// Clear the in-flight login slot (called by the poll task when it
/// reaches a terminal state; aborts nothing â€” the caller IS the
/// task).
async fn clear_login_slot(login_slot: &Arc<Mutex<Option<LoginSlot>>>) {
let mut slot = login_slot.lock().await;
if let Some(LoginSlot::InFlight(in_flight)) = slot.take() {
in_flight.abort();
}
}

/// Resolve the Kilo access token for dispatch (Req 5.1).
///
/// * Hot path: serve from the in-memory cache when the token is
/// outside the pre-expiry window â€” no disk I/O, no network.
/// * When the cached token is within the pre-expiry window (or
/// expired, or the cache is empty while a session exists on disk),
/// refresh ONCE inline â€” single-flight, so concurrent callers at
/// token-expiry coalesce onto ONE refresh (racing refresh-token
/// rotation would burn the chain).
/// * `Expired` sessions also take the inline refresh when the store
/// still holds a (non-expired) refresh token: a restart that finds an
/// expired access token must recover through the refresh chain, not
/// demand a re-login (Req 5.3).
/// * `None` when the session is not authenticated.
#[tracing::instrument(skip(self))]
pub async fn get_access_token(&self) -> Option<String> {
// Clone the state out so the read guard is dropped BEFORE any arm
// awaits: the Expired arm may reconcile a dead chain, which takes
// the state write lock (a held read guard would deadlock).
let state = self.session_state.read().await.clone();
match state {
KiloSessionState::Authenticated { .. } | KiloSessionState::NeedsRelogin => {}
KiloSessionState::Expired => {
// Restart recovery (Req 5.3): the access token is gone but
// the refresh chain may still be alive.
if !self.expired_session_refreshable().await {
return None;
}
}
_ => return None,
}
{
let cache = self.cache.read().await;
if let Some(creds) = cache.as_ref() {
if !token_needs_refresh(creds.access_expires_at, now_unix_secs()) {
return Some(creds.access_token.clone());
}
// Within the window (or just expired) â†’ fall through to the
// inline refresh.
} else {
// Authenticated but empty cache (e.g. restart raced the
// load): fall through to the inline refresh too.
}
}

match self.refresh_single_flight().await {
Ok(token) => Some(token),
Err(e) => {
tracing::warn!(error = %e, "kilo: inline token refresh failed");
None
}
}
}

/// Force an immediate refresh, bypassing the unexpired-cache
/// short-circuit (router 401-rescue hook).
///
/// Marks the cached token as expired first, so the refresh cannot
/// be skipped, then performs a single-flight refresh: a
/// revoked-but-unexpired cached token is replaced with a freshly
/// minted one (or the session lands in `Expired`/`NeedsRelogin` on
/// a refresh rejection). Concurrent callers coalesce onto one
/// refresh, same as the inline path.
#[tracing::instrument(skip(self))]
pub async fn force_refresh(&self) -> Option<String> {
// Same guard discipline as get_access_token: drop the state read
// before an arm awaits the dead-chain reconciliation.
let state = self.session_state.read().await.clone();
match state {
KiloSessionState::Authenticated { .. } | KiloSessionState::NeedsRelogin => {}
// Expired with a live refresh chain: the forced refresh is the
// recovery attempt (same rule as get_access_token).
KiloSessionState::Expired => {
if !self.expired_session_refreshable().await {
return None;
}
}
_ => return None,
}

// Invalidate the cached bearer by treating it as expired; the
// store copy keeps its real expiry (it will be overwritten by the
// refresh below anyway).
{
let mut cache = self.cache.write().await;
if let Some(creds) = cache.as_mut() {
creds.access_expires_at = 0;
}
}

self.refresh_single_flight().await.ok()
}


/// Single-flight wrapper around [`Self::refresh_once`]: the first
/// caller at token-expiry performs the refresh while concurrent
/// callers wait on the same mutex; after it completes, each waiter
/// re-reads the cache and only refreshes again if the refreshed
/// token is still unusable (it never is on the success path â€” the
/// winner's cache write satisfies everyone).
async fn refresh_single_flight(&self) -> Result<String, OAuthError> {
let _guard = self.single_flight.lock().await;
// Re-check under the lock: the winner may have refreshed while we
// were queued behind the mutex.
{
let cache = self.cache.read().await;
if let Some(creds) = cache.as_ref() {
if !token_needs_refresh(creds.access_expires_at, now_unix_secs()) {
return Ok(creds.access_token.clone());
}
}
}
self.refresh_once().await
}

/// Perform a single refresh attempt against the rotating refresh
/// token (cached, falling back to the store), apply rotation
/// persist-before-use, and run the readiness probe on the new
/// access token.
async fn refresh_once(&self) -> Result<String, OAuthError> {
// Snapshot the cached identity so it survives the cache swap below
// (client_id and scope must stay stable across refreshes).
let (client_id, refresh_token, refresh_expires_at, scope) = {
let cache = self.cache.read().await;
match cache.as_ref() {
Some(creds) => (
creds.client_id.clone(),
creds.refresh_token.clone(),
creds.refresh_expires_at,
creds.scope.clone(),
),
None => match self.store.load()? {
Some(stored) => (
stored.client_id,
stored.refresh_token,
stored.refresh_expires_at,
stored.scope,
),
None => {
return Err(OAuthError::InvalidTokenResponse(
"no stored kilo credentials to refresh".to_string(),
))
}
},
}
};
if refresh_token.is_empty() {
return Err(OAuthError::InvalidTokenResponse(
"no stored kilo refresh token; re-login required".to_string(),
));
}
// The refresh token has its own lifetime: once it has passed, the
// chain is dead no matter what the token endpoint would say. Wipe
// like an invalid_grant (retain the public client_id) WITHOUT an
// upstream round-trip.
if refresh_token_expired(refresh_expires_at) {
tracing::warn!("kilo: refresh token past its expiry; marking session expired and wiping the store");
self.expire_and_wipe_store().await;
return Err(OAuthError::SessionExpired { status: 401 });
}

let token_url = self.endpoints.read().await.token_url.clone();
// Capture the logout generation BEFORE the round-trip: if a logout
// lands while we are upstream, the persist below must be discarded.
let generation = self.logout_generation.load(Ordering::Acquire);
match refresh_access_token(&self.http_client, &token_url, &client_id, &refresh_token).await {
Ok(tokens) => {
self.apply_refreshed_tokens(client_id, tokens, scope, generation)
.await
}
Err(RefreshFailure::Rejected) => {
// Design Error 3: the refresh chain is dead. Expired AND
// wipe the store â€” a dead chain has no future value.
tracing::warn!("kilo: refresh rejected; marking session expired and wiping the store");
self.expire_and_wipe_store().await;
Err(OAuthError::SessionExpired { status: 401 })
}
Err(RefreshFailure::Transient) => {
// The chain may still be valid (5xx / network / unclassified
// 4xx): keep the store so the next tick (or inline attempt)
// can retry.
tracing::warn!("kilo: transient refresh failure; store retained for the next tick");
let mut state = self.session_state.write().await;
*state = KiloSessionState::Expired;
Err(OAuthError::TokenRefreshHttp {
status: 503,
body: "kilo refresh failed transiently; retained for retry".to_string(),
})
}
}
}
/// `Expired`-state gate for the inline paths: `true` when a refresh
/// may recover the session. A dead chain (refresh token past its own
/// expiry) is reconciled to the wiped state here — the same outcome
/// as `invalid_grant` — so dispatch never serves from it and the
/// store never keeps a token that can no longer mint anything.
async fn expired_session_refreshable(&self) -> bool {
match self.inspect_refresh_chain().await {
RefreshChain::Live => true,
RefreshChain::Dead => {
tracing::warn!(
"kilo: refresh token past its expiry; marking session expired and wiping the store"
);
self.expire_and_wipe_store().await;
false
}
RefreshChain::Absent => false,
}
}

/// Inspect the refresh chain (cache-first, store fallback). Must
/// NOT be called while the caller holds a cache read guard — tokio's
/// write-preferring `RwLock` can deadlock on a nested read.
async fn inspect_refresh_chain(&self) -> RefreshChain {
let (refresh_token, refresh_expires_at) =
if let Some(creds) = self.cache.read().await.as_ref() {
(creds.refresh_token.clone(), creds.refresh_expires_at)
} else {
match self.store.load() {
Ok(Some(stored)) => (stored.refresh_token, stored.refresh_expires_at),
_ => (String::new(), 0),
}
};
if refresh_token.is_empty() {
RefreshChain::Absent
} else if refresh_token_expired(refresh_expires_at) {
RefreshChain::Dead
} else {
RefreshChain::Live
}
}

/// Persist + cache a successful refresh result and flip the session
/// to `Authenticated { ready }` after the readiness probe.
///
/// Persist-before-use (Req 5.2): the rotated refresh token hits the
/// encrypted store before the new access token is returned to any
/// caller.
///
/// The store critical section (load â†’ mutate â†’ save) runs under
/// `store_write`, mutually exclusive with logout's wipe. When a
/// logout landed while the refresh was upstream (`generation` no
/// longer matches), the result is discarded instead of persisted â€”
/// a stale refresh must never resurrect a logged-out session.
async fn apply_refreshed_tokens(
&self,
client_id: String,
tokens: KiloRefreshedTokens,
scope: String,
generation: u64,
) -> Result<String, OAuthError> {
let credentials = {
let _write = self.store_write.lock().await;
if self.logout_generation.load(Ordering::Acquire) != generation {
tracing::info!("kilo: logout raced the refresh; discarding the refreshed tokens");
return Err(OAuthError::SessionExpired { status: 401 });
}
let now = now_unix_secs();
let mut credentials = self.store.load().unwrap_or(None).unwrap_or_else(empty_credentials);
credentials.client_id = client_id;
credentials.access_token = tokens.access_token.clone();
if let Some(rotated) = tokens.refresh_token.as_ref() {
credentials.refresh_token = rotated.clone();
}
credentials.access_expires_at = now.saturating_add(tokens.expires_in);
credentials.refresh_expires_at = match tokens.refresh_expires_in {
Some(secs) => now.saturating_add(secs),
// Issuer did not report a refresh lifetime: keep the previous
// absolute expiry (already a Unix timestamp — never re-based).
None => credentials.refresh_expires_at,
};
credentials.scope = tokens.scope.clone().unwrap_or(scope);
credentials.updated_at = now;
self.store.save(&credentials)?;
self.store_known_empty.store(false, Ordering::Release);
credentials
};

// Cache before flipping the state so a racing get_access_token
// never observes Authenticated with an empty cache.
*self.cache.write().await = Some(KiloCredentialCache {
client_id: credentials.client_id.clone(),
access_token: credentials.access_token.clone(),
refresh_token: credentials.refresh_token.clone(),
access_expires_at: credentials.access_expires_at,
refresh_expires_at: credentials.refresh_expires_at,
scope: credentials.scope.clone(),
});

// Req 2.4: readiness probe gates the `ready` flag (refresh path
// included; a probe failure keeps the token but flags not-ready).
let endpoints = self.endpoints.read().await.clone();
let ready = probe_ready(&self.http_client, &endpoints, &credentials.access_token).await;
{
let mut state = self.session_state.write().await;
*state = KiloSessionState::Authenticated {
expires_at: credentials.access_expires_at,
ready,
};
}
Ok(credentials.access_token.clone())
}

/// Mark the session `Expired` and wipe every token from the store,
/// retaining only the public `client_id` so the next login reuses
/// the RFC 7591 registration (DCR at most once per installation,
/// Req 2.1). Runs under `store_write` so it cannot interleave with
/// an in-flight refresh persist.
async fn expire_and_wipe_store(&self) {
let _write = self.store_write.lock().await;
let retained_client_id = self
.store
.load()
.ok()
.flatten()
.map(|creds| creds.client_id)
.filter(|client_id| !client_id.is_empty());
match retained_client_id {
Some(client_id) => {
let stub = KiloStoredCredentials {
client_id,
access_token: String::new(),
refresh_token: String::new(),
access_expires_at: 0,
refresh_expires_at: 0,
scope: KILO_OAUTH_SCOPE.to_string(),
updated_at: now_unix_secs(),
};
if let Err(e) = self.store.save(&stub) {
tracing::warn!(error = %e, "kilo: failed to wipe tokens from the store");
}
}
None => {
if let Err(e) = self.store.delete() {
tracing::warn!(error = %e, "kilo: failed to delete the store");
}
}
}
*self.cache.write().await = None;
let mut state = self.session_state.write().await;
*state = KiloSessionState::Expired;
}

/// Logout (Req 5.5): cancel any in-flight login, abort the background
/// refresh task (abort-safe â€” no task leaks), clear the in-memory
/// cache, wipe every token from the store file (retaining only the
/// public `client_id` for DCR reuse), and reset the session to
/// `Unauthenticated`. Idempotent.
///
/// The login task is aborted AND awaited before the store is
/// wiped: a task past its persist await could otherwise run its
/// synchronous `store.save` after logout's wipe and resurrect the
/// session.
#[tracing::instrument(skip(self))]
pub async fn complete_logout(&self) -> Result<(), OAuthError> {
// Signal cancellation first (lets the poll task wind down), then
// abort whatever remains so no task outlives the logout â€” and
// make the abort observable before the state is reset.
self.cancel_login().await;
self.stop_refresh_loop();
let login_task = {
let mut login = self.login.lock().await;
match login.take() {
Some(LoginSlot::InFlight(in_flight)) => {
in_flight.abort();
Some(in_flight.task)
}
Some(LoginSlot::Starting) => {
// A start_login issuance round-trip is in flight;
// it observes the cleared slot on completion (and
// aborts its task). Nothing to await here.
None
}
None => None,
}
};
// Await the aborted login task to completion: once abort() is
// called, this resolves promptly (JoinError::cancelled is
// expected and ignored); a task already past its final await
// still finishes its synchronous store work BEFORE we wipe the
// store below â€” that ordering is the point.
if let Some(task) = login_task {
let _ = task.await;
}
// `store_deleted` reports whether the wipe removed the file outright
// (no client_id to retain) — only then is the negative-result cache
// correct (mirrors the OrcaRouter manager).
let store_deleted = self.wipe_tokens_for_logout().await;
*self.cache.write().await = None;
{
let mut state = self.session_state.write().await;
*state = KiloSessionState::Unauthenticated;
}
// Login error is stale after logout. The negative-result cache is
// primed ONLY when the store file is actually gone; a retained
// client_id stub must keep the hot path reading the store.
*self.last_login_error.lock().await = None;
self.store_known_empty
.store(store_deleted, Ordering::Release);
Ok(())
}

/// Wipe every token from the store, retaining only the public
/// `client_id` (DCR reuse; Req 2.1). Called by logout (and only
/// logout; the refresh-rejection path uses `expire_and_wipe_store`).
///
/// Runs under `store_write` and bumps `logout_generation` first, so
/// (a) the wipe is mutually exclusive with any refresh persist and
/// (b) a refresh that was already upstream when logout started sees
/// the moved generation and discards its result. Returns `true`
/// when the store file was deleted (no client_id retained).
async fn wipe_tokens_for_logout(&self) -> bool {
let _write = self.store_write.lock().await;
self.logout_generation.fetch_add(1, Ordering::AcqRel);
let retained_client_id = self
.store
.load()
.ok()
.flatten()
.map(|creds| creds.client_id)
.filter(|client_id| !client_id.is_empty());
match retained_client_id {
Some(client_id) => {
let stub = KiloStoredCredentials {
client_id,
access_token: String::new(),
refresh_token: String::new(),
access_expires_at: 0,
refresh_expires_at: 0,
scope: String::new(),
updated_at: now_unix_secs(),
};
if let Err(e) = self.store.save(&stub) {
tracing::warn!(error = %e, "kilo: failed to wipe tokens from the store");
}
false
}
None => {
let deleted = self.store.delete().is_ok();
if !deleted {
tracing::warn!("kilo: failed to delete the store");
}
deleted
}
}
}

/// Spawn the background refresh task (Req 5.1).
///
/// Must be called on an `Arc<Self>`. Calling more than once
/// replaces the stored handle; the previous task is NOT aborted
/// automatically â€” call [`Self::stop_refresh_loop`] for
/// deterministic shutdown (logout and the idempotent
/// [`Self::restart_refresh_loop`] do this).
///
/// The handle is recorded synchronously (error-free): an immediate
/// stop/logout can never miss the recorded handle and leak the loop.
pub fn start_refresh_loop(self: Arc<Self>) {
// Record the self reference first so login tasks spawned from
// now on can restart this loop after a successful login.
self.set_self_reference();
let manager = self.clone();
let handle = tokio::spawn(async move {
manager.run_refresh_loop().await;
});
*self.refresh_task.lock().expect("refresh_task mutex poisoned") = Some(handle);
}

/// Idempotent (re)start of the background refresh loop: stop any
/// existing loop first, then start a fresh one. Used after a
/// successful login so a logout-then-re-login cycle keeps background
/// refresh alive without stacking loops.
fn restart_refresh_loop(self: &Arc<Self>) {
self.stop_refresh_loop();
self.clone().start_refresh_loop();
}

/// Abort the background refresh task if one is running.
pub fn stop_refresh_loop(&self) {
let mut slot = self.refresh_task.lock().expect("refresh_task mutex poisoned");
if let Some(handle) = slot.take() {
handle.abort();
}
}

/// Body of the background refresh task (Req 5.1 / 5.3).
///
/// Ticks every [`REFRESH_TICK_INTERVAL`] (60 s); when the cached
/// access token is within [`REFRESH_WINDOW_SECS`] (5 min) of expiry,
/// refreshes with the shared 2 s/4 s/8 s Ã— [`BACKOFF_MAX_ATTEMPTS`]
/// backoff on transient failures. A rejected refresh chain lands in
/// `Expired` with the store wiped; exhausted transient failures land
/// in `Expired` with the store retained (recoverable on the next
/// tick).
///
/// Restart recovery (Req 5.3): an `Expired` session whose cache is
/// empty but whose store still holds a live refresh token (restart
/// with an expired access token) is refreshed on the next tick too,
/// so the session resumes background refresh without a re-login.
async fn run_refresh_loop(self: Arc<Self>) {
// Restart recovery (Req 5.3) runs immediately: a session the wiring
// just restored as `Expired` (expired access token, live refresh
// token) must not wait a full cadence to come back.
if self.recover_expired_session_once().await {
self.refresh_with_backoff().await;
}

let mut interval = tokio::time::interval(REFRESH_TICK_INTERVAL);
// Skip the immediate first tick: wait a full cadence before the
// first check so startup I/O doesn't race disk init (mirrors the
// Copilot manager).
interval.tick().await;

loop {
interval.tick().await;

let now = now_unix_secs();
let cached_needs_refresh = {
let cache = self.cache.read().await;
cache
.as_ref()
.map(|creds| token_needs_refresh(creds.access_expires_at, now))
};
// `None` = empty cache: restart with an expired access token, where
// the store may still hold a usable refresh chain. Only `Expired`
// qualifies — `Unauthenticated`/`Pending` have nothing to recover
// and `NeedsRelogin` always carries a cache. (Checked AFTER the
// cache guard is dropped: the chain inspection takes its own read.)
let needs_refresh = match cached_needs_refresh {
Some(needs) => needs,
None => self.recover_expired_session_once().await,
};
if !needs_refresh {
continue;
}

self.refresh_with_backoff().await;
}
}

/// Whether the loop's restart-recovery case applies right now: the
/// session is `Expired` with an empty cache but the store still
/// holds a live refresh token.
async fn recover_expired_session_once(&self) -> bool {
let cache_empty = self.cache.read().await.is_none();
if !cache_empty {
return false;
}
if !matches!(
*self.session_state.read().await,
KiloSessionState::Expired
) {
return false;
}
matches!(self.inspect_refresh_chain().await, RefreshChain::Live)
}

/// One refresh attempt with the shared backoff schedule on transient
/// failures (Req 5.1: 2 s / 4 s / 8 s, at most
/// [`BACKOFF_MAX_ATTEMPTS`] attempts). A rejection short-circuits
/// immediately — retrying a dead chain only storms the endpoint.
async fn refresh_with_backoff(&self) {
let mut last_err: Option<OAuthError> = None;
for attempt in 0..BACKOFF_MAX_ATTEMPTS {
match self.refresh_single_flight().await {
Ok(_) => {
last_err = None;
break;
}
Err(OAuthError::SessionExpired { .. }) => {
last_err = None;
break;
}
Err(e) => {
tracing::warn!(
error = %e,
attempt,
"kilo: refresh loop attempt failed; backing off"
);
last_err = Some(e);
tokio::time::sleep(Duration::from_secs(backoff_delay_secs(attempt))).await;
}
}
}
if let Some(e) = last_err {
tracing::warn!(error = %e, "kilo: refresh loop tick failed");
}
}

/// Mark the session `NeedsRelogin` after an upstream 401/403 on the
/// access token (router rescue hook). The encrypted store is
/// RETAINED: the refresh chain may still mint a working token, so
/// the next inline attempt or tick retries the refresh.
pub async fn mark_needs_relogin(&self) {
let mut state = self.session_state.write().await;
*state = KiloSessionState::NeedsRelogin;
}

/// The public RFC 7591 `client_id` for this installation, when one
/// is persisted or cached.
pub async fn client_id(&self) -> Option<String> {
if let Some(client_id) = self.cached_client_id().await {
return Some(client_id);
}
if self.store_known_empty.load(Ordering::Acquire) {
return None;
}
self.store
.load()
.ok()
.flatten()
.map(|creds| creds.client_id)
.filter(|client_id| !client_id.is_empty())
}
}

/// Whether an access token expiring at `expires_at` is inside the
/// pre-expiry refresh window ([`REFRESH_WINDOW_SECS`]) or already
/// expired.
fn token_needs_refresh(expires_at: u64, now: u64) -> bool {
expires_at.saturating_sub(now) <= REFRESH_WINDOW_SECS
}

/// Whether a refresh token expiring at `refresh_expires_at` (Unix
/// seconds; 0 = no issuer-reported expiry) is past its lifetime.
fn refresh_token_expired(refresh_expires_at: u64) -> bool {
refresh_expires_at != 0 && now_unix_secs() >= refresh_expires_at
}

/// Whether the payload holds any credential material (as opposed to a
/// registration-only stub carrying just the public `client_id`).
fn has_usable_credential(creds: &KiloStoredCredentials) -> bool {
!creds.access_token.is_empty() || !creds.refresh_token.is_empty()
}

/// Parse the device-grant token payload (login path).
fn parse_login_tokens(outcome: &DeviceGrantOutcome) -> Result<KiloLoginTokens, OAuthError> {
let access_token = outcome
.token_payload
.get("access_token")
.and_then(|value| value.as_str())
.filter(|token| !token.is_empty())
.ok_or_else(|| {
OAuthError::InvalidTokenResponse("device grant carried no access_token".to_string())
})?
.to_string();
Ok(KiloLoginTokens {
access_token,
refresh_token: outcome
.token_payload
.get("refresh_token")
.and_then(|value| value.as_str())
.map(str::to_string),
expires_in: outcome
.token_payload
.get("expires_in")
.and_then(|value| value.as_u64())
.unwrap_or(0),
scope: outcome
.token_payload
.get("scope")
.and_then(|value| value.as_str())
.map(str::to_string),
refresh_expires_in: outcome
.token_payload
.get("refresh_expires_in")
.and_then(|value| value.as_u64()),
})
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

/// One refresh round-trip against the token endpoint
/// (`grant_type=refresh_token`, RFC 6749 Â§6).
///
/// Classification (design Error 3):
/// * 2xx with an `access_token` â†’ success (rotated `refresh_token`
/// optional but expected).
/// * An OAuth error code that proves the chain is dead —
/// `invalid_grant`, `invalid_client`, `unauthorized_client` â†’
/// [`RefreshFailure::Rejected`] (store wiped).
/// * Everything else â€” 5xx, transport failure, malformed success
/// payload, non-JSON 4xx, and any other 4xx/OAuth error (e.g.
/// `invalid_request`, `temporarily_unavailable`, rate limiting) â†’
/// [`RefreshFailure::Transient`]: the chain may still be valid, so
/// the store is retained for the next tick rather than destroyed.
#[tracing::instrument(skip(http, token_url, client_id, refresh_token))]
async fn refresh_access_token(
http: &reqwest::Client,
token_url: &str,
client_id: &str,
refresh_token: &str,
) -> Result<KiloRefreshedTokens, RefreshFailure> {
let response = http
.post(token_url)
.header("accept", "application/json")
.form(&[
("grant_type", REFRESH_TOKEN_GRANT_TYPE),
("client_id", client_id),
("refresh_token", refresh_token),
])
.timeout(REFRESH_REQUEST_TIMEOUT)
.send()
.await
.map_err(|_| RefreshFailure::Transient)?;
let status = response.status();
let body = response.text().await.map_err(|_| RefreshFailure::Transient)?;
let payload: serde_json::Value = match serde_json::from_str(&body) {
Ok(payload) => payload,
Err(_) => {
// A non-JSON body never proves the chain dead — not even on a
// 4xx (a proxy/edge error page would otherwise wipe a
// possibly-valid refresh chain). Transient, store retained.
return Err(RefreshFailure::Transient);
}
};
match payload.get("error").and_then(|value| value.as_str()) {
Some("invalid_grant" | "invalid_client" | "unauthorized_client") => {
return Err(RefreshFailure::Rejected);
}
// Any other OAuth error code is not evidence of a dead chain.
Some(_) => return Err(RefreshFailure::Transient),
None => {}
}
if !status.is_success() {
// A JSON error body without a recognized dead-chain code (or
// none at all) stays transient so the chain is retried.
return Err(RefreshFailure::Transient);
}
let access_token = payload
.get("access_token")
.and_then(|value| value.as_str())
.filter(|token| !token.is_empty())
.ok_or(RefreshFailure::Transient)?
.to_string();
Ok(KiloRefreshedTokens {
access_token,
refresh_token: payload
.get("refresh_token")
.and_then(|value| value.as_str())
.map(str::to_string),
expires_in: payload
.get("expires_in")
.and_then(|value| value.as_u64())
.unwrap_or(0),
scope: payload
.get("scope")
.and_then(|value| value.as_str())
.map(str::to_string),
refresh_expires_in: payload
.get("refresh_expires_in")
.and_then(|value| value.as_u64()),
})
}

/// Current wall-clock time as seconds since the Unix epoch, clamped
/// at 0 (same helper as the Copilot manager).
fn now_unix_secs() -> u64 {
SystemTime::now()
.duration_since(UNIX_EPOCH)
.map(|d| d.as_secs())
.unwrap_or(0)
}

#[cfg(test)]
mod tests {
use super::*;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn test_client() -> reqwest::Client {
reqwest::Client::builder().build().unwrap()
}

async fn refresh_over(server: &MockServer, status: u16, body: String) -> Result<KiloRefreshedTokens, RefreshFailure> {
Mock::given(method("POST"))
.and(path("/token"))
.respond_with(ResponseTemplate::new(status).set_body_string(body))
.mount(server)
.await;
refresh_access_token(&test_client(), &format!("{}/token", server.uri()), "cid", "rt")
.await
}

/// Only the dead-chain OAuth codes wipe; `invalid_request` and
/// friends are transient so the store is retained (R14).
#[tokio::test]
async fn refresh_classification_reserves_rejection_for_dead_chain_codes() {
for code in ["invalid_grant", "invalid_client", "unauthorized_client"] {
let server = MockServer::start().await;
let result = refresh_over(&server, 400, format!(r#"{{"error":"{code}"}}"#)).await;
assert!(matches!(result, Err(RefreshFailure::Rejected)), "{code} must be Rejected");
}

for code in ["invalid_request", "temporarily_unavailable", "server_error"] {
let server = MockServer::start().await;
let result = refresh_over(&server, 400, format!(r#"{{"error":"{code}"}}"#)).await;
assert!(matches!(result, Err(RefreshFailure::Transient)), "{code} must be Transient");
}

// Non-JSON bodies never prove the chain dead, on any status.
for status in [400u16, 401, 403, 429] {
let server = MockServer::start().await;
let result = refresh_over(&server, status, "<html>edge error</html>".to_string()).await;
assert!(matches!(result, Err(RefreshFailure::Transient)), "non-JSON {status} must be Transient");
}

// A JSON body with an unrecognized shape on a 4xx is transient too.
let server = MockServer::start().await;
let result = refresh_over(&server, 404, r#"{"message":"not found"}"#.to_string()).await;
assert!(matches!(result, Err(RefreshFailure::Transient)));
}

/// Success parsing still requires an access_token.
#[tokio::test]
async fn refresh_classification_success_and_malformed_success() {
let server = MockServer::start().await;
let ok = refresh_over(
&server,
200,
r#"{"access_token":"at-1","refresh_token":"rt-2","expires_in":600}"#.to_string(),
)
.await
.expect("2xx with access_token is a success");
assert!(ok.access_token == "at-1");
assert!(ok.refresh_token.as_deref() == Some("rt-2"));

let server = MockServer::start().await;
let malformed = refresh_over(&server, 200, r#"{"token_type":"bearer"}"#.to_string()).await;
assert!(matches!(malformed, Err(RefreshFailure::Transient)));
}

/// The provider base URL override drives the readiness probe target;
/// an empty override falls back to the preset default (R23).
#[test]
fn endpoints_with_base_url_overrides_only_the_probe_base() {
let custom = KiloEndpoints::with_base_url("https://kilo.example.test/api/v1/");
assert_eq!(custom.base_url, "https://kilo.example.test/api/v1/");
assert_eq!(custom.registration_url, KILO_REGISTRATION_URL);
assert_eq!(custom.device_code_url, KILO_DEVICE_CODE_URL);
assert_eq!(custom.token_url, KILO_TOKEN_URL);

let blank = KiloEndpoints::with_base_url("   ");
assert_eq!(blank.base_url, KILO_DEFAULT_BASE_URL);
assert_eq!(blank, KiloEndpoints::production());
}

/// The refresh-expiry predicate treats 0 as "no reported expiry".
#[test]
fn refresh_token_expiry_predicate() {
let now = now_unix_secs();
assert!(!refresh_token_expired(0), "0 = no expiry reported");
assert!(!refresh_token_expired(now + 3600));
assert!(refresh_token_expired(now - 1));
assert!(refresh_token_expired(now));
}
}
