//! OrcaRouter credential manager (task 6 of the
//! `oauth-free-tier-stacking` spec).
//!
//! [`OrcaRouterManager`] owns the credential lifecycle of the
//! `orca-router` free-tier preset on top of the task 3–4 primitives
//! ([`super::store`], [`super::device_grant`]). It mirrors the GitHub
//! Copilot manager (`oauth/github_copilot/manager.rs`) and the Kilo
//! manager (task 5) in shape, with one deliberate difference: **there
//! is no refresh machinery**. The API key OrcaRouter mints on approval
//! does not expire, so no background refresh loop exists and nothing
//! ticks.
//!
//! * **Session state machine** —
//! [`OrcaSessionState::Unauthenticated`] / `Pending` / `Authenticated`
//! / `NeedsRelogin`.
//! * **Login** — [`OrcaRouterManager::start_login`] runs the RFC 8628
//! device grant against OrcaRouter's endpoints and spawns the poll
//! task; a second call while a login is in flight returns the SAME
//! verification URL + user code (in-flight dedupe). On approval the
//! minted `sk-orca-…` API key is parsed out of the token payload
//! ([`extract_api_key`]) and stored encrypted
//! ([`OrcaRouterStoredCredentials`]) BEFORE the session flips to
//! `Authenticated`.
//! * **Terminal poll errors** — `access_denied` stops polling and
//! surfaces an actionable message; `expired_token` / `invalid_grant`
//! stop polling and report that the login expired. Both return the
//! session to its pre-login on-disk truth and record the actionable
//! message for the admin status snapshot.
//! * **Cancellation** — [`OrcaRouterManager::cancel_login`] signals the
//! poll task, which restores the pre-login state and clears its own
//! slot.
//! * **Logout** — [`OrcaRouterManager::complete_logout`] aborts the
//! poll task, wipes the store file and resets the session to
//! `Unauthenticated`.
//! * **Upstream rejection** — [`OrcaRouterManager::mark_relogin_required`]
//! flips an authenticated session to `NeedsRelogin` while RETAINING the
//! encrypted key: it is wiped only by an explicit logout or replaced by
//! a successful re-login.
//!
//! # Endpoints injectability
//!
//! Production wiring is [`production_endpoints`]; tests inject wiremock
//! URLs through the same [`DeviceGrantEndpointSet`] the device-grant
//! client takes, so the manager is fully drivable without network
//! access.
//!
//! # Security invariants
//!
//! The API key, the device code and the raw token payload are never
//! logged: every secret-bearing type carries a redacted `Debug` impl
//! (`CachedApiKey`, `DeviceCodeGrant`, `DeviceGrantOutcome`,
//! `OrcaRouterStoredCredentials`) and every `#[tracing::instrument]`
//! boundary skips its secret arguments.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use tokio::sync::{watch, Mutex, RwLock};
use tokio::task::JoinHandle;

use super::device_grant::{
    poll_for_token, request_device_code, DeviceCodeGrant, DeviceGrantEndpointSet,
    DeviceGrantOutcome,
};
use super::store::{FreeTierCredentialStore, OrcaRouterStoredCredentials};
use crate::oauth::error::OAuthError;

/// Device authorization endpoint for OrcaRouter (RFC 8628 §3.1).
pub const ORCA_ROUTER_DEVICE_CODE_URL: &str = "https://api.orcarouter.ai/v1/auth/device";

/// Token endpoint for OrcaRouter device-grant polling (RFC 8628 §3.4).
pub const ORCA_ROUTER_TOKEN_URL: &str = "https://api.orcarouter.ai/v1/auth/token";

/// Public static client id presented to both device-grant endpoints.
///
/// OrcaRouter's device authorization is anonymous — no per-install
/// client secret is involved — so this is a public, static identifier
/// for the router (RFC 8628 device grants target public clients), never
/// a credential. Injectable through [`DeviceGrantEndpointSet`] for
/// tests.
pub const ORCA_ROUTER_PUBLIC_CLIENT_ID: &str = "obey-api-router";

/// Prefix of the API key OrcaRouter mints on device-grant approval.
pub const ORCA_ROUTER_API_KEY_PREFIX: &str = "sk-orca-";

/// Token-payload fields inspected for the minted API key, in priority
/// order (see [`extract_api_key`]).
const API_KEY_FIELDS: [&str; 2] = ["api_key", "access_token"];

/// Production OrcaRouter device-grant endpoints.
///
/// OrcaRouter's device auth is anonymous and requests no scope, so the
/// scope is left empty — the device-grant client omits it entirely.
pub fn production_endpoints() -> DeviceGrantEndpointSet {
    DeviceGrantEndpointSet {
        device_code_url: ORCA_ROUTER_DEVICE_CODE_URL.to_string(),
        token_url: ORCA_ROUTER_TOKEN_URL.to_string(),
        client_id: ORCA_ROUTER_PUBLIC_CLIENT_ID.to_string(),
        scope: String::new(),
    }
}

/// Session state machine for the OrcaRouter credential lifecycle.
///
/// Mirrors the Kilo manager's state enum shape: `Pending` covers an
/// in-flight device-grant login and `NeedsRelogin` means the upstream
/// rejected the stored key while the encrypted key is still retained on
/// disk. Serialized with a `state` tag for the admin status endpoint;
/// carries only safe metadata, never token material.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase", tag = "state")]
pub enum OrcaSessionState {
    /// No stored credentials; the user has not logged in.
    Unauthenticated,
    /// A device-grant login is in flight (user code issued).
    Pending,
    /// A minted API key is held and used as the upstream Bearer.
    Authenticated,
    /// The upstream rejected the key (401/403). The encrypted key stays
    /// on disk and is only reused after a successful re-login.
    NeedsRelogin,
}

/// Non-secret view of an in-flight device-grant login, returned by
/// [`OrcaRouterManager::start_login`] on both fresh and deduped calls.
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

/// What a call to [`OrcaRouterManager::start_login`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoginStart {
    /// A fresh device grant was started; the poll task is in flight.
    Started(LoginPrompt),
    /// A login was already in flight; the SAME verification URL and
    /// user code are returned without starting a second flow.
    InFlight(LoginPrompt),
}

/// Extract the API key OrcaRouter minted on device-grant approval.
///
/// # Assumptions
///
/// * OrcaRouter's approval response is assumed to carry an
/// RFC 8628 `access_token` (the device-grant session token) alongside
/// the minted key. This is also a contract of the task-4 client:
/// [`super::device_grant::poll_for_token`] only surfaces a payload as a
/// successful grant when it contains `access_token`; an `api_key`-only
/// response would end the poll as a terminal `DeviceGrantHttp` before
/// reaching this hook.
/// * The minted key itself is assumed to appear either as a dedicated
/// `api_key` field (preferred) or as an access-token-shaped field, and
/// to start with [`ORCA_ROUTER_API_KEY_PREFIX`] (`sk-orca-`). The
/// prefix is the parse hook's contract: it keeps the device-grant
/// session token — or any unrelated bearer — from being persisted as
/// the upstream credential.
///
/// Returns `None` when no candidate field carries such a key.
fn extract_api_key(payload: &serde_json::Value) -> Option<String> {
    API_KEY_FIELDS.iter().find_map(|field| {
        payload
            .get(field)
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|value| value.starts_with(ORCA_ROUTER_API_KEY_PREFIX))
            .map(str::to_string)
    })
}

/// Extract the optional issuer-reported metadata persisted next to the
/// key: a `user_id` string and a `scope` string.
fn payload_metadata(payload: &serde_json::Value) -> (Option<String>, Option<String>) {
    let user_id = payload
        .get("user_id")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    let scope = payload
        .get("scope")
        .and_then(serde_json::Value::as_str)
        .map(str::to_string);
    (user_id, scope)
}

/// In-memory cached API key for the dispatch hot path.
///
/// Manual redacted `Debug` impl: an accidental `{:?}` (manager debug,
/// tracing capture, panic message) can never leak Bearer material.
#[derive(Clone)]
struct CachedApiKey(String);

impl fmt::Debug for CachedApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachedApiKey")
            .field("api_key", &"<redacted>")
            .finish()
    }
}

/// In-flight device-grant login bookkeeping (dedupe target).
struct InFlightLogin {
    prompt: LoginPrompt,
    /// Cancellation sender for the poll task.
    cancel: watch::Sender<bool>,
    /// Handle to the spawned poll task (aborted on logout).
    task: JoinHandle<()>,
}

impl InFlightLogin {
    /// Abort the poll task. Idempotent — tokio `JoinHandle::abort` on
    /// an already-finished task is a no-op.
    fn abort(&self) {
        self.task.abort();
    }
}

/// State of the login slot while
/// [`OrcaRouterManager::start_login`] runs its device-grant round-trip.
///
/// `Starting` marks that the (lock-free) network leg is in flight so a
/// concurrent caller dedupes onto it instead of issuing a second device
/// code; it carries no prompt yet — deduped callers wait for the grant
/// to publish [`LoginSlot::InFlight`].
enum LoginSlot {
    /// Device-code issuance in progress; no prompt to show yet.
    Starting,
    /// Grant issued; the poll task is running with a publishable prompt.
    InFlight(InFlightLogin),
}

/// OrcaRouter credential-lifecycle manager.
///
/// Cheap to share as an `Arc<OrcaRouterManager>`; all mutable state
/// sits behind `RwLock` / `Mutex`. There is deliberately no refresh
/// task: the minted API key does not expire, so the only background
/// work is the login poll task, which never outlives its login.
pub struct OrcaRouterManager {
    store: FreeTierCredentialStore<OrcaRouterStoredCredentials>,
    session_state: Arc<RwLock<OrcaSessionState>>,
    /// In-memory credential cache — the hot path (`get_api_key`) never
    /// touches the disk once primed.
    cache: Arc<RwLock<Option<CachedApiKey>>>,
    /// Login slot (dedupe target). `None` when no login is pending.
    login: Arc<Mutex<Option<LoginSlot>>>,
    /// Last terminal device-grant login error message, surfaced through
    /// the admin status snapshot. `None` after a successful login or
    /// logout.
    last_login_error: Arc<Mutex<Option<String>>>,
    /// In-memory re-login flag set by
    /// [`Self::mark_relogin_required`]; retained keys stay on disk.
    relogin_required: Arc<AtomicBool>,
    /// Negative-result cache for the store fallback in `get_api_key`:
    /// set once a store load comes back empty so the logged-out hot
    /// path is a pure in-memory read. Reset on login and logout.
    store_known_empty: Arc<AtomicBool>,
    /// Serializes every store mutation (save/delete) across the login
    /// poll task and logout, so a late login persist can never
    /// overwrite logout's wipe. Never held across a network await.
    store_write: Arc<Mutex<()>>,
    /// Bumped under `store_write` by every logout; the login task
    /// compares the generation it captured before polling and
    /// discards an approval that lands after a logout.
    logout_generation: Arc<AtomicU64>,
    http_client: reqwest::Client,
    /// Injectable endpoints (production constants by default; wiremock
    /// URLs under test).
    endpoints: DeviceGrantEndpointSet,
}

impl fmt::Debug for OrcaRouterManager {
    /// Redacted: only the store path, the public endpoints and the
    /// re-login flag are emitted; the cached key never appears.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrcaRouterManager")
            .field("store", &self.store)
            .field("endpoints", &self.endpoints)
            .field(
                "relogin_required",
                &self.relogin_required.load(Ordering::Acquire),
            )
            .finish()
    }
}

impl OrcaRouterManager {
    /// Construct a manager over an existing store, an endpoint set and
    /// an HTTP client.
    ///
    /// The initial state is [`OrcaSessionState::Unauthenticated`]; call
    /// [`Self::load_existing_session`] afterwards to reconcile with
    /// whatever is already on disk.
    pub fn new(
        store: FreeTierCredentialStore<OrcaRouterStoredCredentials>,
        endpoints: DeviceGrantEndpointSet,
        http: reqwest::Client,
    ) -> Self {
        Self {
            store,
            session_state: Arc::new(RwLock::new(OrcaSessionState::Unauthenticated)),
            cache: Arc::new(RwLock::new(None)),
            login: Arc::new(Mutex::new(None)),
            last_login_error: Arc::new(Mutex::new(None)),
            relogin_required: Arc::new(AtomicBool::new(false)),
            store_known_empty: Arc::new(AtomicBool::new(false)),
            store_write: Arc::new(Mutex::new(())),
            logout_generation: Arc::new(AtomicU64::new(0)),
            http_client: http,
            endpoints,
        }
    }

    /// Read any credentials already on disk, prime the in-memory cache,
    /// and reconcile [`Self::session_state`].
    ///
    /// Mapping:
    /// * No file / unreadable blob → `Unauthenticated` (a corrupt store
    /// is a warn + unauthenticated, never a startup failure).
    /// * Stored key present → `Authenticated`, or `NeedsRelogin` when
    /// [`Self::mark_relogin_required`] flagged this manager instance.
    pub async fn load_existing_session(&self) -> Result<(), OAuthError> {
        let credentials = match self.store.load() {
            Ok(creds) => creds,
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    "orcarouter: stored credential file is unreadable; treating as unauthenticated"
                );
                None
            }
        };

        let mut cache = self.cache.write().await;
        let mut state = self.session_state.write().await;
        match credentials.filter(|creds| !creds.api_key.is_empty()) {
            None => {
                *cache = None;
                *state = OrcaSessionState::Unauthenticated;
                self.relogin_required.store(false, Ordering::Release);
                self.store_known_empty.store(true, Ordering::Release);
            }
            Some(creds) => {
                self.store_known_empty.store(false, Ordering::Release);
                if self.relogin_required.load(Ordering::Acquire) {
                    // Key retained on disk; dispatch stays gated off.
                    *cache = None;
                    *state = OrcaSessionState::NeedsRelogin;
                } else {
                    *cache = Some(CachedApiKey(creds.api_key));
                    *state = OrcaSessionState::Authenticated;
                }
            }
        }
        Ok(())
    }

    /// Snapshot the current session state for read-only consumers
    /// (admin status endpoint, router eligibility checks).
    pub async fn session_state(&self) -> OrcaSessionState {
        self.session_state.read().await.clone()
    }

    /// Last terminal device-grant login error, for the admin status
    /// snapshot. `None` when the last login succeeded, was cancelled,
    /// or the session was logged out.
    ///
    /// Carries only the actionable `Display` text of the terminal error
    /// (denial / code expiry / unusable token payload) — never token
    /// material.
    pub async fn last_login_error(&self) -> Option<String> {
        self.last_login_error.lock().await.clone()
    }

    /// Start a device-grant login.
    ///
    /// A fresh call requests a device grant and spawns the poll task;
    /// the session flips to `Pending` and the user-facing prompt is
    /// returned. If a login is already in flight (including the brief
    /// device-code issuance round-trip of another caller), the SAME
    /// verification URL and user code are returned
    /// ([`LoginStart::InFlight`]) without issuing a second device code.
    ///
    /// The login mutex is NOT held across the issuance round-trip
    /// (bounded by the device-grant client's 5 s timeout): the slot is
    /// reserved with a [`LoginSlot::Starting`] placeholder so cancel /
    /// logout are never blocked behind the network call, and the grant
    /// is published (or the reservation cleared) when it settles.
    #[tracing::instrument(skip(self))]
    pub async fn start_login(&self) -> Result<LoginStart, OAuthError> {
        // This caller's role in the current login slot.
        enum Role {
            /// We reserved the slot and perform the network leg.
            Issuer,
            /// An in-flight login is already published; dedupe onto it.
            Dedupe(LoginPrompt),
            /// Another caller is issuing a device code right now; wait
            /// (bounded by the issuance timeout) for their prompt.
            WaitExisting,
        }

        loop {
            let role = {
                let mut login = self.login.lock().await;
                match login.as_ref() {
                    Some(LoginSlot::InFlight(in_flight)) => {
                        if !in_flight.task.is_finished() {
                            Role::Dedupe(in_flight.prompt.clone())
                        } else {
                            // A finished task is indistinguishable from
                            // no login; clear the slot and become the
                            // issuer.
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
                Role::Issuer => break,
                Role::WaitExisting => {
                    // Another caller's issuance is in flight. Wait
                    // briefly for them to publish (their round-trip is
                    // bounded by the device-grant client's 5 s timeout)
                    // and dedupe onto the published prompt. If their
                    // issuance failed (slot back to None), loop around
                    // and start our own flow.
                    let mut published: Option<LoginPrompt> = None;
                    for _ in 0..100 {
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                        let login = self.login.lock().await;
                        match login.as_ref() {
                            Some(LoginSlot::InFlight(in_flight)) => {
                                published = Some(in_flight.prompt.clone());
                                break;
                            }
                            Some(LoginSlot::Starting) => continue,
                            None => break,
                        }
                    }
                    if let Some(prompt) = published {
                        return Ok(LoginStart::InFlight(prompt));
                    }
                    // Slot is free (their issuance failed or was
                    // cleared): loop to take the issuer role ourselves.
                }
            }
        }
        // Lock released: cancel/logout run freely while the grant
        // round-trip is in flight.

        let grant = match request_device_code(&self.http_client, &self.endpoints).await {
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

        // Publish the grant: re-acquire the slot and install the
        // in-flight login. Only proceed when OUR reservation survived
        // (logout may have cleared it mid-flight).
        let published = {
            let mut login = self.login.lock().await;
            match login.as_ref() {
                Some(LoginSlot::Starting) => {
                    // Flip to Pending before spawning so a status poll
                    // racing the spawn still observes the in-flight
                    // login.
                    *self.session_state.write().await = OrcaSessionState::Pending;

                    let (cancel_tx, cancel_rx) = watch::channel(false);
                    let task = tokio::spawn(Self::run_login(
                        self.http_client.clone(),
                        self.endpoints.clone(),
                        grant,
                        cancel_rx,
                        self.store.clone(),
                        Arc::clone(&self.session_state),
                        Arc::clone(&self.cache),
                        Arc::clone(&self.login),
                        Arc::clone(&self.last_login_error),
                    Arc::clone(&self.relogin_required),
                    Arc::clone(&self.store_known_empty),
                    Arc::clone(&self.store_write),
                    Arc::clone(&self.logout_generation),
                ));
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
            // never flipped to Pending by us. Surface a retryable
            // error; the slot semantics guarantee no orphaned device
            // code.
            tracing::warn!("orcarouter: login slot changed during device-code issuance; aborting start");
            return Err(OAuthError::InvalidTokenResponse(
                "login state changed during device-code issuance; retry the login".to_string(),
            ));
        }

        Ok(LoginStart::Started(prompt))
    }

    /// Clear a [`LoginSlot::Starting`] reservation left behind by a
    /// failed device-code issuance. Only clears the slot when it is
    /// still in the `Starting` phase — a published (or absent) slot is
    /// left untouched.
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

    /// Body of the spawned login task.
    ///
    /// Polls the device-grant token endpoint, then — on approval —
    /// parses the minted API key out of the token payload and stores it
    /// encrypted BEFORE flipping the session to `Authenticated`.
    /// Terminal errors return the session to its on-disk truth so a
    /// failed first login never leaves a misleading state behind, and
    /// persist their actionable message into `last_login_error` so the
    /// admin status endpoint can surface WHY the login ended; a
    /// successful login or a deliberate cancellation clears it.
    #[tracing::instrument(skip_all)]
    async fn run_login(
        http_client: reqwest::Client,
        endpoints: DeviceGrantEndpointSet,
        grant: DeviceCodeGrant,
        cancel: watch::Receiver<bool>,
        store: FreeTierCredentialStore<OrcaRouterStoredCredentials>,
        session_state: Arc<RwLock<OrcaSessionState>>,
        cache: Arc<RwLock<Option<CachedApiKey>>>,
        login_slot: Arc<Mutex<Option<LoginSlot>>>,
        last_login_error: Arc<Mutex<Option<String>>>,
    relogin_required: Arc<AtomicBool>,
    store_known_empty: Arc<AtomicBool>,
    store_write: Arc<Mutex<()>>,
    logout_generation: Arc<AtomicU64>,
) {
    // Captured before the poll starts: the persist step compares it to
    // detect a logout that happened while polling.
    let login_generation = logout_generation.load(Ordering::Acquire);
    let outcome: DeviceGrantOutcome =
            match poll_for_token(&http_client, &endpoints, &grant, cancel).await {
                Ok(outcome) => outcome,
                Err(OAuthError::DeviceGrantCancelled) => {
                    // Deliberate cancellation — restore the pre-login
                    // state. Not a failure: leave any previous
                    // last-login-error untouched.
                    Self::reset_login_state(&store, &session_state, &cache, &relogin_required)
                        .await;
                    return;
                }
                Err(e) => {
                    tracing::warn!(error = %e, "orcarouter: device-grant login failed");
                    // Terminal poll error (access_denied / expired_token
                    // / invalid_grant / endpoint failure): polling has
                    // stopped; surface the actionable message.
                    *last_login_error.lock().await = Some(e.to_string());
                    Self::reset_login_state(&store, &session_state, &cache, &relogin_required)
                        .await;
                    return;
                }
            };

        let persisted = match extract_api_key(&outcome.token_payload) {
            Some(api_key) => {
                let (user_id, scope) = payload_metadata(&outcome.token_payload);
                Self::persist_and_authenticate(
                    &store,
                    api_key,
                    user_id,
                    scope,
                    &session_state,
                    &cache,
                    &relogin_required,
                    &store_known_empty,
                    &store_write,
                    &logout_generation,
                    login_generation,
                )
                .await
            }
            None => {
                // The grant succeeded but carried no `sk-orca-` key:
                // refuse to persist an unusable credential.
                let message = format!(
                    "device grant approved but the token payload carried no \
                     {ORCA_ROUTER_API_KEY_PREFIX} API key"
                );
                tracing::warn!("orcarouter: {message}");
                *last_login_error.lock().await = Some(message);
                Self::reset_login_state(&store, &session_state, &cache, &relogin_required).await;
                return;
            }
        };

        match persisted {
            Ok(()) => {
                tracing::info!("orcarouter: login completed and session authenticated");
                // A successful login clears the surfaced login error.
                *last_login_error.lock().await = None;
            }
            Err(e) => {
                tracing::warn!(error = %e, "orcarouter: storing the minted API key failed");
                *last_login_error.lock().await = Some(e.to_string());
                Self::reset_login_state(&store, &session_state, &cache, &relogin_required).await;
            }
        }

        // Clear the in-flight slot so a subsequent start_login begins a
        // fresh flow.
        let mut slot = login_slot.lock().await;
        if let Some(LoginSlot::InFlight(in_flight)) = slot.take() {
            in_flight.abort();
        }
    }

/// Store the minted key encrypted, prime the cache, clear the
/// re-login flag (the retained key was replaced) and flip the
/// session to `Authenticated`.
///
/// The cache is primed before the state flips so a racing
/// `get_api_key` never observes `Authenticated` with an empty
/// cache.
///
/// The save runs under `store_write`, mutually exclusive with
/// logout's delete, and is skipped when a logout landed while the
/// poll was upstream (`logout_generation` moved past
/// `login_generation`) — a late approval must never resurrect a
/// logged-out session. A superseded login surfaces as an error so
/// the caller resets the session to its on-disk truth.
#[tracing::instrument(skip_all)]
async fn persist_and_authenticate(
    store: &FreeTierCredentialStore<OrcaRouterStoredCredentials>,
    api_key: String,
    user_id: Option<String>,
    scope: Option<String>,
    session_state: &Arc<RwLock<OrcaSessionState>>,
    cache: &Arc<RwLock<Option<CachedApiKey>>>,
    relogin_required: &Arc<AtomicBool>,
    store_known_empty: &Arc<AtomicBool>,
    store_write: &Arc<Mutex<()>>,
    logout_generation: &Arc<AtomicU64>,
    login_generation: u64,
) -> Result<(), OAuthError> {
    {
        let _write = store_write.lock().await;
        if logout_generation.load(Ordering::Acquire) != login_generation {
            return Err(OAuthError::InvalidTokenResponse(
                "login was superseded by a logout; start a new login".to_string(),
            ));
        }
        let credentials = OrcaRouterStoredCredentials {
            api_key: api_key.clone(),
            user_id,
            scope,
            updated_at: now_unix_secs(),
        };
        store.save(&credentials)?;
        store_known_empty.store(false, Ordering::Release);
    }
    relogin_required.store(false, Ordering::Release);
    *cache.write().await = Some(CachedApiKey(api_key));
    *session_state.write().await = OrcaSessionState::Authenticated;
    Ok(())
}

    /// Restore the session to its on-disk truth after a terminal login
    /// outcome (cancelled / denied / expired / unusable payload).
    async fn reset_login_state(
        store: &FreeTierCredentialStore<OrcaRouterStoredCredentials>,
        session_state: &Arc<RwLock<OrcaSessionState>>,
        cache: &Arc<RwLock<Option<CachedApiKey>>>,
        relogin_required: &Arc<AtomicBool>,
    ) {
        let stored = store
            .load()
            .unwrap_or(None)
            .filter(|creds| !creds.api_key.is_empty());
        let mut cache_guard = cache.write().await;
        let mut state = session_state.write().await;
        match stored {
            Some(_) if relogin_required.load(Ordering::Acquire) => {
                *cache_guard = None;
                *state = OrcaSessionState::NeedsRelogin;
            }
            Some(creds) => {
                *cache_guard = Some(CachedApiKey(creds.api_key));
                *state = OrcaSessionState::Authenticated;
            }
            None => {
                *cache_guard = None;
                *state = OrcaSessionState::Unauthenticated;
            }
        }
    }

    /// Resolve the OrcaRouter API key for dispatch.
    ///
    /// `Some` only while the session is
    /// [`OrcaSessionState::Authenticated`]: a `NeedsRelogin` session
    /// retains the encrypted key on disk (wiped only by
    /// [`Self::complete_logout`], replaced on re-login) but must not
    /// keep dispatching with a key the upstream already rejected.
    ///
    /// Served from the in-memory cache; falls back to the store (and
    /// primes the cache) when no login or load has primed it yet. The
    /// negative-result cache keeps the logged-out hot path free of disk
    /// I/O.
    #[tracing::instrument(skip(self))]
    pub async fn get_api_key(&self) -> Option<String> {
        {
            let state = self.session_state.read().await;
            if *state != OrcaSessionState::Authenticated {
                return None;
            }
        }
        if let Some(cached) = self.cache.read().await.as_ref().map(|key| key.0.clone()) {
            return Some(cached);
        }
        if self.store_known_empty.load(Ordering::Acquire) {
            return None;
        }
        let loaded = self
            .store
            .load()
            .ok()
            .flatten()
            .map(|creds| creds.api_key)
            .filter(|api_key| !api_key.is_empty());
        match loaded {
            Some(api_key) => {
                *self.cache.write().await = Some(CachedApiKey(api_key.clone()));
                Some(api_key)
            }
            None => {
                self.store_known_empty.store(true, Ordering::Release);
                None
            }
        }
    }

    /// Flag the session for re-login after an upstream 401/403.
    ///
    /// The encrypted key is RETAINED on disk — the user should not have
    /// to re-run the device grant from scratch — and is wiped only by
    /// [`Self::complete_logout`] or replaced by a successful re-login.
    /// [`Self::get_api_key`] returns `None` while flagged so dispatch
    /// stops presenting the rejected key.
    ///
    /// The flag is in-memory: it survives [`Self::load_existing_session`]
    /// on this manager instance, but a fresh process re-derives
    /// `Authenticated` from the stored key until the upstream rejects it
    /// again. Sessions with no stored key are left untouched (there is
    /// nothing to re-login into).
    #[tracing::instrument(skip(self))]
    pub async fn mark_relogin_required(&self) {
        self.relogin_required.store(true, Ordering::Release);
        let cached = self.cache.read().await.is_some();
        let stored = self
            .store
            .load()
            .ok()
            .flatten()
            .is_some_and(|creds| !creds.api_key.is_empty());
        if cached || stored {
            *self.session_state.write().await = OrcaSessionState::NeedsRelogin;
        }
    }

    /// Log out: cancel any in-flight login, abort its poll task, wipe
    /// the encrypted store, clear the in-memory cache and reset the
    /// session to `Unauthenticated`. Idempotent.
    ///
    /// The login task is aborted AND awaited before the store is
    /// deleted: a task past its poll await could otherwise run its
    /// synchronous `store.save` after logout's `store.delete` and
    /// resurrect the session.
    ///
    /// Clearing the preset's usage tracker is the free-tier usage
    /// registry's job (a later task of this spec): this manager owns
    /// only the credential.
    #[tracing::instrument(skip(self))]
    pub async fn complete_logout(&self) -> Result<(), OAuthError> {
        // Signal cancellation first (lets the poll task wind down), then
        // abort whatever remains so no task outlives the logout — and
        // make the abort observable before the state is reset.
        self.cancel_login().await;
        let login_task = {
            let mut login = self.login.lock().await;
            match login.take() {
                Some(LoginSlot::InFlight(in_flight)) => {
                    in_flight.abort();
                    Some(in_flight.task)
                }
                // A start_login issuance round-trip is in flight; it
                // observes the cleared slot on completion (and aborts
                // its task). Nothing to await here.
                Some(LoginSlot::Starting) | None => None,
            }
        };
        // Await the aborted login task to completion: once abort() is
        // called this resolves promptly (JoinError::cancelled is
        // expected and ignored); a task already past its final await
        // still finishes its synchronous store work BEFORE we delete the
        // store below — that ordering is the point.
        if let Some(task) = login_task {
            let _ = task.await;
        }
        // Wipe under `store_write` and bump the generation FIRST: a
        // login poll that was already upstream when logout started
        // sees the moved generation and refuses to persist its
        // approval over the wipe.
        {
            let _write = self.store_write.lock().await;
            self.logout_generation.fetch_add(1, Ordering::AcqRel);
            self.store.delete()?;
        }
        *self.cache.write().await = None;
        *self.session_state.write().await = OrcaSessionState::Unauthenticated;
        // Login error and re-login flag are stale after logout; the
        // store is now empty so prime the negative-result cache for the
        // hot path.
        *self.last_login_error.lock().await = None;
        self.relogin_required.store(false, Ordering::Release);
        self.store_known_empty.store(true, Ordering::Release);
        Ok(())
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::test_support::shared_data_dir;
    use std::sync::atomic::AtomicU64;
    use std::time::Duration;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // ---- test scaffolding -------------------------------------------------

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().build().unwrap()
    }

    /// Hermetic store: unique file name per test inside the shared
    /// per-process secrets directory (master key pre-created).
    fn unique_store() -> FreeTierCredentialStore<OrcaRouterStoredCredentials> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        FreeTierCredentialStore::new(shared_data_dir().join(format!(
            "free_tier_orca_router_mgr_{n}.enc"
        )))
    }

    fn endpoints(server: &MockServer) -> DeviceGrantEndpointSet {
        DeviceGrantEndpointSet {
            device_code_url: format!("{}/v1/auth/device", server.uri()),
            token_url: format!("{}/v1/auth/token", server.uri()),
            client_id: ORCA_ROUTER_PUBLIC_CLIENT_ID.to_string(),
            scope: String::new(),
        }
    }

    fn device_grant_body(user_code: &str) -> serde_json::Value {
        serde_json::json!({
            "device_code": "dc-orca-secret-1",
            "user_code": user_code,
            "verification_uri": "https://orcarouter.ai/device",
            "expires_in": 900,
            "interval": 1
        })
    }

    const TEST_API_KEY: &str = "sk-orca-test-5f4e3d2c1b0a9e8d7c6f";

    fn approved_token_body() -> serde_json::Value {
        serde_json::json!({
            // RFC 8628 session token: required for the task-4 client to
            // surface the payload; NOT the upstream credential (no
            // `sk-orca-` prefix, so the parse hook skips it).
            "access_token": "orca_device_session_8f1e2d3c4b5a6978",
            "api_key": TEST_API_KEY,
            "user_id": "user_orca_1234",
            "scope": "free",
            "token_type": "bearer"
        })
    }

    fn pending_token_body() -> serde_json::Value {
        serde_json::json!({"error": "authorization_pending"})
    }

    async fn mount_device_grant(server: &MockServer, user_code: &str, expect: u64) {
        Mock::given(method("POST"))
            .and(path("/v1/auth/device"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(device_grant_body(user_code)),
            )
            .expect(expect)
            .mount(server)
            .await;
    }

    async fn mount_token(server: &MockServer, body: serde_json::Value, expect: Option<u64>) {
        let mut mock = Mock::given(method("POST"))
            .and(path("/v1/auth/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body));
        if let Some(n) = expect {
            mock = mock.expect(n);
        }
        mock.mount(server).await;
    }

    /// Drive a full successful login (device grant + immediate poll
    /// approval) and return the manager once the session is
    /// authenticated.
    async fn logged_in_manager(server: &MockServer) -> OrcaRouterManager {
        mount_device_grant(server, "ORCA-1234", 1).await;
        mount_token(server, approved_token_body(), Some(1)).await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
        manager
    }

    /// Poll the session state until it matches the expected variant
    /// (bounded).
    async fn wait_for_state(manager: &OrcaRouterManager, expected: OrcaSessionState) {
        for _ in 0..500 {
            if manager.session_state().await == expected {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "session state did not settle as expected (wanted {expected:?}, got {:?})",
            manager.session_state().await
        );
    }

    async fn token_request_count(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .iter()
            .filter(|request| request.url.path() == "/v1/auth/token")
            .count()
    }

    /// Deterministically prove the poll task has stopped: the token
    /// endpoint request count must hold flat across a window that
    /// spans at least one full poll interval (1 s) plus scheduling
    /// margin, confirmed by a second sample taken `interval` later.
    /// Unlike a fixed sleep this cannot pass by accident when a tick
    /// is delayed under load — the window is measured from the
    /// FIRST stable sample, not from the test's own start.
    async fn wait_for_polling_stopped(server: &MockServer) {
        // Let any in-flight poll land before taking the baseline.
        let settle = Duration::from_millis(200);
        let baseline = tokio::time::Instant::now() + settle;
        while tokio::time::Instant::now() < baseline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        let first = token_request_count(server).await;
        let first_at = tokio::time::Instant::now();
        // Span >= one full interval after the baseline sample.
        let horizon = first_at + Duration::from_millis(1200);
        loop {
            tokio::time::sleep(Duration::from_millis(50)).await;
            let now = tokio::time::Instant::now();
            let count = token_request_count(server).await;
            assert!(
                count == first,
                "polling must have stopped: {first} -> {count} token requests"
            );
            if now >= horizon {
                break;
            }
        }
    }

    // ---- login ------------------------------------------------------------

    /// Login happy path: the minted `sk-orca-` key is stored encrypted,
    /// served by `get_api_key`, and the wire requests carry the
    /// anonymous client id (no scope) plus the device grant.
    #[tokio::test]
    async fn login_stores_sk_orca_api_key_and_authenticates() {
        let server = MockServer::start().await;
        let manager = logged_in_manager(&server).await;

        assert_eq!(
            manager.get_api_key().await.as_deref(),
            Some(TEST_API_KEY)
        );
        assert!(manager.last_login_error().await.is_none());

        // Persisted encrypted and decryptable with the key intact.
        let stored = manager
            .store
            .load()
            .expect("store must be readable")
            .expect("credentials must be persisted");
        assert_eq!(stored.api_key, TEST_API_KEY);
        assert_eq!(stored.user_id.as_deref(), Some("user_orca_1234"));
        assert_eq!(stored.scope.as_deref(), Some("free"));
        let raw = std::fs::read_to_string(manager.store.file_path()).unwrap();
        assert!(!raw.contains(TEST_API_KEY), "key must not land in plaintext");

        // Wire shape: anonymous client id, no scope, device grant.
        let requests = server.received_requests().await.expect("requests recorded");
        let device_body = requests
            .iter()
            .find(|r| r.url.path() == "/v1/auth/device")
            .map(|r| String::from_utf8_lossy(&r.body).into_owned())
            .expect("device-code request");
        assert!(device_body.contains("client_id=obey-api-router"));
        assert!(!device_body.contains("scope="));
        let token_body = requests
            .iter()
            .find(|r| r.url.path() == "/v1/auth/token")
            .map(|r| String::from_utf8_lossy(&r.body).into_owned())
            .expect("token request");
        assert!(
            token_body.contains("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code")
        );
        assert!(token_body.contains("device_code=dc-orca-secret-1"));
        server.verify().await;
    }

    /// The prompt carries the user-facing values and never the device
    /// code.
    #[tokio::test]
    async fn login_prompt_carries_user_code_without_the_device_code() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-PROMPT", 1).await;
        mount_token(&server, approved_token_body(), Some(1)).await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        let started = manager.start_login().await.expect("login should start");
        let LoginStart::Started(prompt) = &started else {
            panic!("expected a fresh login, got {started:?}");
        };
        assert_eq!(prompt.user_code, "ORCA-PROMPT");
        assert_eq!(prompt.verification_uri, "https://orcarouter.ai/device");
        assert!(
            prompt.expires_in > 0 && prompt.expires_in <= 900,
            "unexpected expires_in {}",
            prompt.expires_in
        );
        assert!(!format!("{started:?}").contains("dc-orca-secret-1"));
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
    }

    /// An access-token-shaped key field is accepted too.
    #[tokio::test]
    async fn access_token_shaped_key_field_is_accepted() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-ALT", 1).await;
        mount_token(
            &server,
            serde_json::json!({
                "access_token": "sk-orca-from-access-token",
                "token_type": "bearer"
            }),
            Some(1),
        )
        .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
        assert_eq!(
            manager.get_api_key().await.as_deref(),
            Some("sk-orca-from-access-token")
        );
    }

    /// A payload without an `sk-orca-` key is refused: nothing is
    /// persisted, the session stays unauthenticated and the reason is
    /// surfaced.
    #[tokio::test]
    async fn token_payload_without_orca_key_fails_login_without_persisting() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-BAD", 1).await;
        mount_token(
            &server,
            serde_json::json!({ "access_token": "gho-not-an-orca-key" }),
            Some(1),
        )
        .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;

        let error = manager
            .last_login_error()
            .await
            .expect("failure is surfaced");
        assert!(
            error.contains(ORCA_ROUTER_API_KEY_PREFIX),
            "unexpected error: {error}"
        );
        assert!(manager.store.load().expect("readable").is_none());
        assert_eq!(manager.get_api_key().await, None);
        server.verify().await;
    }

    // ---- dedupe -----------------------------------------------------------

    /// A second `start_login` while a login is in flight returns the
    /// SAME device/user code and issues no second device code.
    #[tokio::test]
    async fn start_login_while_in_flight_returns_the_same_user_code() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-DEDUP", 1).await;
        mount_token(&server, pending_token_body(), None).await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        let first = manager.start_login().await.expect("first login starts");
        let second = manager.start_login().await.expect("second login dedupes");

        let (LoginStart::Started(first_prompt), LoginStart::InFlight(second_prompt)) =
            (&first, &second)
        else {
            panic!(
                "expected Started then InFlight, got {first:?} / {second:?}"
            );
        };
        assert_eq!(first_prompt, second_prompt);
        assert_eq!(first_prompt.user_code, "ORCA-DEDUP");
        assert_eq!(manager.session_state().await, OrcaSessionState::Pending);

        // Exactly one device-code issuance reached the provider.
        server.verify().await;

        manager.cancel_login().await;
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;
    }

    // ---- terminal poll outcomes ------------------------------------------

    /// `access_denied` is terminal: polling stops and the actionable
    /// denial message is surfaced.
    #[tokio::test]
    async fn access_denied_stops_polling_and_surfaces_actionable_error() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-DENY", 1).await;
        mount_token(
            &server,
            serde_json::json!({ "error": "access_denied" }),
            Some(1),
        )
        .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;

        let error = manager
            .last_login_error()
            .await
            .expect("denial is surfaced");
        assert!(error.contains("denied"), "unexpected error: {error}");
        assert_eq!(manager.get_api_key().await, None);
        assert!(manager.store.load().expect("readable").is_none());

        // Terminal: no further polls after the denial.
        wait_for_polling_stopped(&server).await;
        server.verify().await;
    }

    /// `expired_token` is terminal: polling stops and the login is
    /// reported as expired.
    #[tokio::test]
    async fn expired_token_stops_polling_and_reports_login_expired() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-EXPIRED", 1).await;
        mount_token(
            &server,
            serde_json::json!({ "error": "expired_token" }),
            Some(1),
        )
        .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;

        let error = manager
            .last_login_error()
            .await
            .expect("expiry is surfaced");
        assert!(error.contains("expired"), "unexpected error: {error}");
        assert!(error.contains("new login"), "unexpected error: {error}");
        assert_eq!(manager.get_api_key().await, None);

        wait_for_polling_stopped(&server).await;
        server.verify().await;
    }

    /// `invalid_grant` is treated as expiry (terminal).
    #[tokio::test]
    async fn invalid_grant_stops_polling_and_reports_login_expired() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-INVALID", 1).await;
        mount_token(
            &server,
            serde_json::json!({ "error": "invalid_grant" }),
            Some(1),
        )
        .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;

        let error = manager
            .last_login_error()
            .await
            .expect("expiry is surfaced");
        assert!(error.contains("expired"), "unexpected error: {error}");
        server.verify().await;
    }

    // ---- cancel / logout --------------------------------------------------

    /// `cancel_login` stops the poll task and returns the session to
    /// `Unauthenticated` without recording a login error.
    #[tokio::test]
    async fn cancel_login_stops_polling_and_returns_unauthenticated() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-CANCEL", 1).await;
        mount_token(&server, pending_token_body(), None).await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("login should start");
        assert_eq!(manager.session_state().await, OrcaSessionState::Pending);

        manager.cancel_login().await;
        wait_for_state(&manager, OrcaSessionState::Unauthenticated).await;
        assert!(manager.last_login_error().await.is_none());
        assert!(manager.store.load().expect("readable").is_none());

        // Polling stopped: proven across a window spanning >= one full
        // poll interval (1 s), measured from the first stable sample.
        wait_for_polling_stopped(&server).await;
    }

    /// After logout the slot is free: the next `start_login` begins a
    /// fresh flow.
    #[tokio::test]
    async fn logout_frees_the_login_slot_for_a_fresh_flow() {
        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-RETRY", 2).await;
        mount_token(&server, approved_token_body(), Some(2)).await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("first login starts");
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
        manager.complete_logout().await.expect("logout succeeds");

        assert!(matches!(
            manager.start_login().await.expect("second login starts"),
            LoginStart::Started(_)
        ));
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
        server.verify().await;
    }

    /// `complete_logout` wipes the store file and resets the session.
    #[tokio::test]
    async fn complete_logout_wipes_store_and_resets_session() {
        let server = MockServer::start().await;
        let manager = logged_in_manager(&server).await;
        assert!(manager.store.file_path().exists());

        manager.complete_logout().await.expect("logout succeeds");
        assert!(!manager.store.file_path().exists());
        assert!(manager.store.load().expect("readable").is_none());
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::Unauthenticated
        );
        assert_eq!(manager.get_api_key().await, None);
        assert!(manager.last_login_error().await.is_none());

        // Idempotent.
        manager
            .complete_logout()
            .await
            .expect("second logout succeeds");
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::Unauthenticated
        );
    }

    // ---- re-login ---------------------------------------------------------

    /// `mark_relogin_required` flips the state but retains the encrypted
    /// key on disk; dispatch stops receiving it.
    #[tokio::test]
    async fn mark_relogin_required_retains_store_file_but_flips_state() {
        let server = MockServer::start().await;
        let manager = logged_in_manager(&server).await;

        manager.mark_relogin_required().await;
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::NeedsRelogin
        );

        // Key retained, decryptable, unchanged.
        let stored = manager
            .store
            .load()
            .expect("store must be readable")
            .expect("key must be retained");
        assert_eq!(stored.api_key, TEST_API_KEY);
        assert!(manager.store.file_path().exists());
        // ...but not handed out for dispatch.
        assert_eq!(manager.get_api_key().await, None);
    }

    /// The re-login flag survives a session load on the same manager;
    /// a fresh manager over the same store re-derives `Authenticated`.
    #[tokio::test]
    async fn load_existing_session_reports_needs_relogin_when_flagged() {
        let server = MockServer::start().await;
        let manager = logged_in_manager(&server).await;

        manager.mark_relogin_required().await;
        manager
            .load_existing_session()
            .await
            .expect("load succeeds");
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::NeedsRelogin
        );
        assert_eq!(manager.get_api_key().await, None);

        let fresh = OrcaRouterManager::new(
            manager.store.clone(),
            endpoints(&server),
            test_client(),
        );
        fresh.load_existing_session().await.expect("load succeeds");
        assert_eq!(fresh.session_state().await, OrcaSessionState::Authenticated);
        assert_eq!(fresh.get_api_key().await.as_deref(), Some(TEST_API_KEY));
    }

    /// No store file loads as `Unauthenticated`.
    #[tokio::test]
    async fn load_without_stored_credentials_is_unauthenticated() {
        let server = MockServer::start().await;
        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager
            .load_existing_session()
            .await
            .expect("load succeeds");
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::Unauthenticated
        );
        assert_eq!(manager.get_api_key().await, None);
    }

    /// A successful re-login replaces the stored key and clears the
    /// re-login flag.
    #[tokio::test]
    async fn relogin_replaces_the_key_and_clears_the_relogin_flag() {
        /// Mints the original key on the first approval and a
        /// replacement on the second, so one server drives both
        /// logins.
        struct ReplacementKeyOnSecondApproval;
        impl wiremock::Respond for ReplacementKeyOnSecondApproval {
            fn respond(&self, _request: &wiremock::Request) -> ResponseTemplate {
                static APPROVALS: AtomicU64 = AtomicU64::new(0);
                let key = if APPROVALS.fetch_add(1, Ordering::SeqCst) == 0 {
                    TEST_API_KEY
                } else {
                    "sk-orca-replacement-key-2"
                };
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "access_token": "orca_device_session_replacement",
                    "api_key": key
                }))
            }
        }

        let server = MockServer::start().await;
        mount_device_grant(&server, "ORCA-RELOGIN", 2).await;
        Mock::given(method("POST"))
            .and(path("/v1/auth/token"))
            .respond_with(ReplacementKeyOnSecondApproval)
            .mount(&server)
            .await;

        let manager = OrcaRouterManager::new(unique_store(), endpoints(&server), test_client());
        manager.start_login().await.expect("first login starts");
        wait_for_state(&manager, OrcaSessionState::Authenticated).await;
        assert_eq!(manager.get_api_key().await.as_deref(), Some(TEST_API_KEY));

        manager.mark_relogin_required().await;
        assert_eq!(
            manager.session_state().await,
            OrcaSessionState::NeedsRelogin
        );

        manager.start_login().await.expect("re-login starts");
        for _ in 0..500 {
            if manager.get_api_key().await.as_deref() == Some("sk-orca-replacement-key-2") {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            manager.get_api_key().await.as_deref(),
            Some("sk-orca-replacement-key-2")
        );
        let stored = manager
            .store
            .load()
            .expect("store must be readable")
            .expect("key must be persisted");
        assert_eq!(stored.api_key, "sk-orca-replacement-key-2");

        // Flag cleared: a reload stays Authenticated.
        manager
            .load_existing_session()
            .await
            .expect("load succeeds");
        assert_eq!(manager.session_state().await, OrcaSessionState::Authenticated);
        server.verify().await;
    }

    // ---- redaction --------------------------------------------------------

    /// `Debug` output of the manager, the login start and the stored
    /// credentials never contains the API key or the device code.
    #[tokio::test]
    async fn debug_output_contains_no_secret_material() {
        let server = MockServer::start().await;
        let manager = logged_in_manager(&server).await;

        let debug = format!("{manager:?}");
        assert!(debug.contains("OrcaRouterManager"));
        assert!(!debug.contains(TEST_API_KEY));

        let cache_debug = format!("{:?}", manager.cache.read().await);
        assert!(cache_debug.contains("<redacted>"));
        assert!(!cache_debug.contains(TEST_API_KEY));

        let stored = manager
            .store
            .load()
            .expect("store must be readable")
            .expect("credentials must be persisted");
        let stored_debug = format!("{stored:?}");
        assert!(stored_debug.contains("<redacted>"));
        assert!(!stored_debug.contains(TEST_API_KEY));

        let payload = DeviceGrantOutcome {
            token_payload: approved_token_body(),
        };
        assert!(!format!("{payload:?}").contains(TEST_API_KEY));
    }

    /// Production endpoint constants match OrcaRouter's documented
    /// device-grant URLs and request no scope.
    #[test]
    fn production_endpoints_match_orca_router_urls() {
        let endpoints = production_endpoints();
        assert_eq!(endpoints.device_code_url, "https://api.orcarouter.ai/v1/auth/device");
        assert_eq!(endpoints.token_url, "https://api.orcarouter.ai/v1/auth/token");
        assert!(endpoints.scope.is_empty());
        assert!(!endpoints.client_id.is_empty());
    }
}
