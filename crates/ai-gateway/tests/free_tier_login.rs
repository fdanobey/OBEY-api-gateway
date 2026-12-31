//! Integration tests for the Kilo free-tier OAuth credential lifecycle
//! (spec `oauth-free-tier-stacking`, task 5; Req 2.1–2.6, 5.1–5.5).
//!
//! Drives the REAL [`KiloTokenManager`] end to end over wiremock:
//! one-time RFC 7591 dynamic client registration (client_id persisted
//! encrypted and reused), device-grant login to `Authenticated` with
//! the token set stored encrypted, in-flight login dedupe, refresh-
//! token rotation persisted BEFORE first use of the new access token,
//! refresh-rejection handling (`invalid_grant` wipes the store;
//! transient 5xx retains it), logout wipe, and login cancellation —
//! with every endpoint pointed at the mock server via the manager's
//! injectable [`KiloEndpoints`] (no request ever leaves the loopback
//! interface).
//!
//! Isolation: the suite binary shares one process, so the tests never
//! mutate the process-global `AI_GATEWAY_DATA_DIR` (that would break
//! parallel encrypt/decrypt round-trips in other suite files, per the
//! `secrets_key_rotation` isolation contract). Instead, following the
//! `secrets_demo_paths` precedent for real envelope round-trips, each
//! test gets a unique credential store file inside its own temp dir
//! and encryption uses the same ambient master key the rest of the
//! suite already shares (every `GatewayServer::new` loads it). Token
//! literals never appear in assertion messages or failure output —
//! comparisons are boolean with static messages.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

use ai_gateway::oauth::free_tier::kilo::{
KiloEndpoints, KiloSessionState, KiloTokenManager, LoginStart,
};
use ai_gateway::oauth::free_tier::store::{FreeTierCredentialStore, KiloStoredCredentials};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// ---- fixture constants (non-secret assertions never print these) -------

const CLIENT_ID: &str = "cid-integration-kilo";
const DEVICE_CODE: &str = "dc-integration-kilo-1";
const USER_CODE: &str = "KILO-1234";
const VERIFICATION_URI: &str = "https://kilo.ai/device";
const ACCESS_TOKEN: &str = "kilo-access-integration-1";
const REFRESH_TOKEN: &str = "kilo-refresh-integration-1";
const ROTATED_ACCESS_TOKEN: &str = "kilo-access-integration-2";
const ROTATED_REFRESH_TOKEN: &str = "kilo-refresh-integration-2";

const REGISTER_PATH: &str = "/register";
const DEVICE_CODE_PATH: &str = "/device_authorization";
const TOKEN_PATH: &str = "/token";
const MODELS_PATH: &str = "/api/v1/models";

// ---- isolation scaffolding ----------------------------------------------

/// Unique credential-store path for one test.
fn unique_store() -> FreeTierCredentialStore<KiloStoredCredentials> {
static COUNTER: AtomicU64 = AtomicU64::new(0);
let n = COUNTER.fetch_add(1, Ordering::SeqCst);
let dir = tempfile::tempdir().expect("temp store dir").keep();
FreeTierCredentialStore::new(dir.join(format!("free_tier_kilo_{n}.enc")))
}

fn test_client() -> reqwest::Client {
reqwest::Client::builder().build().unwrap()
}

/// All endpoint legs pointed at one wiremock server.
fn endpoints(server: &MockServer) -> KiloEndpoints {
KiloEndpoints {
registration_url: format!("{}{}", server.uri(), REGISTER_PATH),
device_code_url: format!("{}{}", server.uri(), DEVICE_CODE_PATH),
token_url: format!("{}{}", server.uri(), TOKEN_PATH),
base_url: format!("{}{}", server.uri(), "/api/v1"),
}
}

fn now_unix_secs() -> u64 {
SystemTime::now()
.duration_since(SystemTime::UNIX_EPOCH)
.map(|d| d.as_secs())
.unwrap_or(0)
}

// ---- wiremock fixtures ---------------------------------------------------

fn device_grant_body(expires_in: u64) -> serde_json::Value {
serde_json::json!({
"device_code": DEVICE_CODE,
"user_code": USER_CODE,
"verification_uri": VERIFICATION_URI,
"expires_in": expires_in,
"interval": 0
})
}

/// Token payload with a rotating refresh token and a 600 s access
/// lifetime (the Kilo documented shape).
fn token_body(access_token: &str, refresh_token: &str, expires_in: u64) -> serde_json::Value {
serde_json::json!({
"access_token": access_token,
"token_type": "Bearer",
"expires_in": expires_in,
"refresh_token": refresh_token,
"refresh_expires_in": 2_592_000u64,
"scope": "kilo-gateway:inference"
})
}

async fn mount_registration(server: &MockServer) {
Mock::given(method("POST"))
.and(path(REGISTER_PATH))
.respond_with(
ResponseTemplate::new(201)
.set_body_json(serde_json::json!({ "client_id": CLIENT_ID })),
)
.expect(1)
.mount(server)
.await;
}

async fn mount_device_grant(server: &MockServer, expires_in: u64) {
Mock::given(method("POST"))
.and(path(DEVICE_CODE_PATH))
.respond_with(
ResponseTemplate::new(200).set_body_json(device_grant_body(expires_in)),
)
.expect(1)
.mount(server)
.await;
}

/// Device-grant issuance without a strict request count (multi-login
/// tests re-issue grants).
async fn mount_device_grant_unlimited(server: &MockServer, expires_in: u64) {
Mock::given(method("POST"))
.and(path(DEVICE_CODE_PATH))
.respond_with(
ResponseTemplate::new(200).set_body_json(device_grant_body(expires_in)),
)
.mount(server)
.await;
}

/// Token issuance without a strict request count (multi-login tests).
async fn mount_token_issue_unlimited(server: &MockServer) {
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200).set_body_json(token_body(ACCESS_TOKEN, REFRESH_TOKEN, 600)),
)
.mount(server)
.await;
}

async fn mount_token_issue(server: &MockServer) {
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(token_body(ACCESS_TOKEN, REFRESH_TOKEN, 600)),
)
.up_to_n_times(1)
.mount(server)
.await;
}

async fn mount_models_ok(server: &MockServer) {
Mock::given(method("GET"))
.and(path(MODELS_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "data": [{ "id": "qwen:free" }] })),
)
.mount(server)
.await;
}

/// Poll the session state until it reports the expected
/// authenticated-readiness (or deliberately fails to reach it).
async fn wait_for_authenticated(manager: &KiloTokenManager, expect_ready: bool) {
for _ in 0..500 {
match manager.session_state().await {
KiloSessionState::Authenticated { ready, .. } if ready == expect_ready => return,
_ => {}
}
tokio::time::sleep(Duration::from_millis(10)).await;
}
panic!(
"session did not settle as authenticated-ready={expect_ready}: {:?}",
manager.session_state().await
);
}

/// Poll until the session leaves `Pending` for a non-authenticated
/// terminal state, then return it.
async fn wait_for_settled(manager: &KiloTokenManager) -> KiloSessionState {
for _ in 0..500 {
let state = manager.session_state().await;
if state != KiloSessionState::Pending {
return state;
}
tokio::time::sleep(Duration::from_millis(10)).await;
}
panic!("session never left Pending");
}

// ---- DCR once-and-reuse (Req 2.1) ---------------------------------------

/// First login performs RFC 7591 registration exactly once, persists
/// the issued client_id inside the encrypted store, and the NEXT
/// login (new manager, same store — the restart case) reuses it
/// without a second registration round-trip.
#[tokio::test]
async fn dcr_runs_once_and_client_id_is_reused_across_restart() {
let server = MockServer::start().await;
mount_registration(&server).await;
mount_device_grant_unlimited(&server, 900).await;
mount_token_issue_unlimited(&server).await;
mount_models_ok(&server).await;

let store = unique_store();
let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

// The client_id lives inside the encrypted store payload.
let stored = store.load().unwrap().expect("credentials stored");
assert!(stored.client_id == CLIENT_ID, "client_id must be persisted");
assert_eq!(stored.scope, "kilo-gateway:inference");

// Restart: a fresh manager over the SAME store must not re-register
// (the registration mock stays at its single expected hit).
let manager2 = KiloTokenManager::with_endpoints(store, test_client(), endpoints(&server));
manager2.load_existing_session().await.unwrap();
manager2.complete_logout().await.unwrap();
manager2
.start_login()
.await
.expect("second login over the same store should start");
wait_for_authenticated(&manager2, true).await;

server.verify().await; // exactly ONE registration happened
}

// ---- login → authenticated (Req 2.2/2.4/5.2) ----------------------------

/// A successful device-grant login stores the access + rotating
/// refresh tokens encrypted, reports authenticated-ready, and serves
/// the access token.
#[tokio::test]
async fn login_stores_tokens_and_reports_authenticated_ready() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
let start = manager.start_login().await.expect("login should start");
match &start {
LoginStart::Started(prompt) => {
assert_eq!(prompt.verification_uri, VERIFICATION_URI);
assert_eq!(prompt.user_code, USER_CODE);
}
other => panic!("expected a fresh login start, got {other:?}"),
}
assert_eq!(manager.session_state().await, KiloSessionState::Pending);

wait_for_authenticated(&manager, true).await;

let stored = store.load().unwrap().expect("credentials stored");
assert!(stored.access_token == ACCESS_TOKEN, "access token must be stored");
assert!(stored.refresh_token == REFRESH_TOKEN, "rotated refresh token must be stored");
assert!(
stored.access_expires_at > now_unix_secs(),
"stored access expiry must be in the future"
);
let served = manager.get_access_token().await;
assert!(served.as_deref() == Some(ACCESS_TOKEN), "access token must be served");
}

// ---- login dedupe (Req 2.3) ----------------------------------------------

/// A second `start_login` while a login is in flight returns the SAME
/// verification URI + user code with an in-flight status, and issues
/// no second device code.
#[tokio::test]
async fn second_start_login_while_in_flight_returns_same_prompt() {
let server = MockServer::start().await;
mount_registration(&server).await;
// Keep the poll pending so the login stays in flight.
Mock::given(method("POST"))
.and(path(DEVICE_CODE_PATH))
.respond_with(ResponseTemplate::new(200).set_body_json(device_grant_body(900)))
.expect(1)
.mount(&server)
.await;
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "error": "authorization_pending" })),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
let first = manager.start_login().await.expect("first login starts");
let second = manager.start_login().await.expect("second login dedupes");

let (first_prompt, second_prompt) = match (first, second) {
(LoginStart::Started(a), LoginStart::InFlight(b)) => (a, b),
other => panic!("expected Started then InFlight, got {other:?}"),
};
assert_eq!(first_prompt, second_prompt, "deduped prompt must be identical");
assert_eq!(second_prompt.user_code, USER_CODE);
assert_eq!(second_prompt.verification_uri, VERIFICATION_URI);

manager.cancel_login().await;
// The poll task restores the pre-login state asynchronously.
let settled = wait_for_settled(&manager).await;
assert_eq!(settled, KiloSessionState::Unauthenticated);
server.verify().await; // exactly one device-code issuance
}

// ---- rotation persist-before-use (Req 5.2) -------------------------------

/// On refresh, the rotated refresh token is written to the encrypted
/// store BEFORE the new access token is served: the store already
/// holds the rotated pair when `get_access_token` returns.
#[tokio::test]
async fn refresh_persists_rotated_refresh_token_before_use() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

// Force refresh; the token endpoint rotates both tokens.
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200).set_body_json(token_body(
ROTATED_ACCESS_TOKEN,
ROTATED_REFRESH_TOKEN,
600,
)),
)
.expect(1)
.mount(&server)
.await;

let served = manager.force_refresh().await;
assert!(
served.as_deref() == Some(ROTATED_ACCESS_TOKEN),
"rotated access token must be served after refresh"
);
// The rotated refresh token was persisted before the access token
// was handed out (Req 5.2): the store holds the ROTATED pair now.
let stored = store.load().unwrap().expect("credentials stored");
assert!(
stored.refresh_token == ROTATED_REFRESH_TOKEN,
"rotated refresh token must already be on disk"
);
assert!(stored.access_token == ROTATED_ACCESS_TOKEN);
}

// ---- refresh rejection (Req 5.1 / design Error 3) ------------------------

/// `invalid_grant` on refresh marks the session Expired AND wipes the
/// encrypted store (a dead refresh chain has no future value).
#[tokio::test]
async fn refresh_rejection_invalid_grant_expires_and_wipes_store() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

// The refresh is rejected with invalid_grant.
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(400)
.set_body_json(serde_json::json!({ "error": "invalid_grant" })),
)
.expect(1)
.mount(&server)
.await;

let served = manager.force_refresh().await;
assert!(served.is_none(), "no token may be served after a rejected refresh");
assert_eq!(manager.session_state().await, KiloSessionState::Expired);

// Store wiped: no access/refresh token material survives.
let stored = store.load().unwrap();
let wiped = match stored {
Some(creds) => creds.access_token.is_empty() && creds.refresh_token.is_empty(),
None => true,
};
assert!(wiped, "invalid_grant must wipe the stored tokens");
}

// ---- refresh rejection: transient 5xx retains the store -------------------

/// A transient 5xx on refresh marks the session Expired but RETAINS
/// the encrypted store so the next tick can retry the still-valid
/// chain.
#[tokio::test]
async fn refresh_transient_5xx_expires_but_retains_store() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(ResponseTemplate::new(503).set_body_string("upstream unavailable"))
.mount(&server)
.await;

let served = manager.force_refresh().await;
assert!(served.is_none(), "no token may be served after a transient failure");
assert_eq!(manager.session_state().await, KiloSessionState::Expired);

// Store retained: the refresh chain survives for the next retry.
let stored = store.load().unwrap().expect("store must be retained");
assert!(
stored.refresh_token == REFRESH_TOKEN,
"transient failure must retain the refresh token"
);
}

// ---- logout wipe (Req 5.5) -----------------------------------------------

/// Logout wipes the tokens from the store, clears the in-memory
/// cache, and resets the session to Unauthenticated. The public
/// client_id is retained so a later login reuses the registration.
#[tokio::test]
async fn logout_wipes_tokens_and_resets_session() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

manager.complete_logout().await.expect("logout succeeds");

assert_eq!(manager.session_state().await, KiloSessionState::Unauthenticated);
assert!(manager.get_access_token().await.is_none(), "cache must be cleared");
let stored = store.load().unwrap();
let tokens_gone = match stored.as_ref() {
Some(creds) => creds.access_token.is_empty() && creds.refresh_token.is_empty(),
None => true,
};
assert!(tokens_gone, "logout must wipe the stored tokens");
assert!(
stored.as_ref().map(|creds| creds.client_id.as_str()) == Some(CLIENT_ID),
"logout must retain the public client_id for DCR reuse"
);
}

// ---- cancel (Req 2.2) ------------------------------------------------------

/// Cancelling an in-flight login stops the poll task and returns the
/// session to Unauthenticated (no credential existed yet).
#[tokio::test]
async fn cancel_login_restores_unauthenticated_state() {
let server = MockServer::start().await;
mount_registration(&server).await;
Mock::given(method("POST"))
.and(path(DEVICE_CODE_PATH))
.respond_with(ResponseTemplate::new(200).set_body_json(device_grant_body(900)))
.mount(&server)
.await;
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "error": "authorization_pending" })),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
assert_eq!(manager.session_state().await, KiloSessionState::Pending);

manager.cancel_login().await;

let state = wait_for_settled(&manager).await;
assert_eq!(state, KiloSessionState::Unauthenticated);
}

// ---- terminal poll errors (Req 2.5/2.6) ------------------------------------

/// `access_denied` is terminal: the session returns to a non-
/// authenticated state with an actionable message, and the poll task
/// does not keep running.
#[tokio::test]
async fn access_denied_is_terminal_with_actionable_message() {
let server = MockServer::start().await;
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "error": "access_denied" })),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");

let state = wait_for_settled(&manager).await;
assert_eq!(state, KiloSessionState::Unauthenticated);
let message = manager.last_login_error().await;
assert!(
message.as_deref().is_some_and(|m| m.contains("denied")),
"status must surface an actionable denial message, got {message:?}"
);
}

/// `expired_token` is terminal: the session returns to a non-
/// authenticated state with an actionable message.
#[tokio::test]
async fn expired_token_is_terminal_with_actionable_message() {
let server = MockServer::start().await;
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
Mock::given(method("POST"))
.and(path(TOKEN_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "error": "expired_token" })),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");

let state = wait_for_settled(&manager).await;
assert_eq!(state, KiloSessionState::Unauthenticated);
let message = manager.last_login_error().await;
assert!(
message
.as_deref()
.is_some_and(|m| m.contains("expired") || m.contains("new login")),
"status must surface an actionable expiry message, got {message:?}"
);
}

// ---- readiness probe (Req 2.4) ---------------------------------------------

/// A failing model-list probe keeps the token (valid credential
/// material) but reports authenticated-not-ready.
#[tokio::test]
async fn failed_readiness_probe_keeps_token_but_not_ready() {
let server = MockServer::start().await;
let store = unique_store();
mount_registration(&server).await;
mount_device_grant(&server, 900).await;
mount_token_issue(&server).await;
Mock::given(method("GET"))
.and(path(MODELS_PATH))
.respond_with(ResponseTemplate::new(500))
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, false).await;

// Token still stored + served; only readiness is false.
let stored = store.load().unwrap().expect("credentials stored");
assert!(stored.access_token == ACCESS_TOKEN, "probe failure must not discard the token");
assert!(
manager.get_access_token().await.as_deref() == Some(ACCESS_TOKEN),
"token remains servable despite the failed probe"
);
}

// ---- restart restore (Req 5.3) ----------------------------------------------

/// A manager constructed over a store that already holds a valid
/// token restores the session as authenticated-ready without any
/// network round-trip.
#[tokio::test]
async fn load_existing_session_restores_authenticated_state() {
    let server = MockServer::start().await;
    let store = unique_store();
    mount_registration(&server).await;
    mount_device_grant(&server, 900).await;
    mount_token_issue(&server).await;
    mount_models_ok(&server).await;

    let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
    manager.start_login().await.expect("login should start");
    wait_for_authenticated(&manager, true).await;

    // Fresh manager over the same store = restart. The login mocks above
    // are exhausted, so any network call would fail the test.
    let manager2 = KiloTokenManager::with_endpoints(store, test_client(), endpoints(&server));
    manager2.load_existing_session().await.unwrap();
    match manager2.session_state().await {
        KiloSessionState::Authenticated { ready: true, .. } => {}
        other => panic!("restart must restore authenticated-ready, got {other:?}"),
    }
    assert!(
        manager2.get_access_token().await.as_deref() == Some(ACCESS_TOKEN),
        "restored session must serve the stored token"
    );
}

/// Restart with an EXPIRED access token but a valid refresh token
/// (Req 5.3 resume): the session loads as `Expired`, and the inline
/// `get_access_token` refresh recovers it to `Authenticated` through
/// the still-valid chain — no re-login needed.
#[tokio::test]
async fn restart_with_expired_access_token_recovers_via_refresh() {
    let server = MockServer::start().await;
    let store = unique_store();
    let now = now_unix_secs();
    store
        .save(&KiloStoredCredentials {
            client_id: CLIENT_ID.to_string(),
            access_token: "kilo-access-long-expired".to_string(),
            refresh_token: REFRESH_TOKEN.to_string(),
            access_expires_at: now - 3600,
            refresh_expires_at: now + 86_400,
            scope: "kilo-gateway:inference".to_string(),
            updated_at: now,
        })
        .expect("seed expired store");

    // Refresh round-trip + readiness probe.
    Mock::given(method("POST"))
        .and(path(TOKEN_PATH))
        .respond_with(ResponseTemplate::new(200).set_body_json(token_body(
            ROTATED_ACCESS_TOKEN,
            ROTATED_REFRESH_TOKEN,
            600,
        )))
        .expect(1)
        .mount(&server)
        .await;
    mount_models_ok(&server).await;

    let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
    manager.load_existing_session().await.unwrap();
    assert_eq!(
        manager.session_state().await,
        KiloSessionState::Expired,
        "expired access + live refresh must load as Expired"
    );

    let served = manager.get_access_token().await;
    assert!(
        served.as_deref() == Some(ROTATED_ACCESS_TOKEN),
        "inline refresh must recover the expired session through the refresh chain"
    );
    assert!(
        matches!(
            manager.session_state().await,
            KiloSessionState::Authenticated { ready: true, .. }
        ),
        "recovered session must be authenticated-ready, got {:?}",
        manager.session_state().await
    );
    let stored = store.load().unwrap().expect("store retained");
    assert!(
        stored.refresh_token == ROTATED_REFRESH_TOKEN,
        "rotated refresh token must be persisted"
    );
}

/// The background loop recovers an `Expired`-with-live-refresh
/// session on its next tick without any dispatch-path call.
#[tokio::test]
async fn refresh_loop_recovers_expired_session_with_live_refresh_token() {
    let server = MockServer::start().await;
    let store = unique_store();
    let now = now_unix_secs();
    store
        .save(&KiloStoredCredentials {
            client_id: CLIENT_ID.to_string(),
            access_token: "kilo-access-long-expired".to_string(),
            refresh_token: REFRESH_TOKEN.to_string(),
            access_expires_at: now - 3600,
            refresh_expires_at: now + 86_400,
            scope: "kilo-gateway:inference".to_string(),
            updated_at: now,
        })
        .expect("seed expired store");

    Mock::given(method("POST"))
        .and(path(TOKEN_PATH))
        .respond_with(ResponseTemplate::new(200).set_body_json(token_body(
            ROTATED_ACCESS_TOKEN,
            ROTATED_REFRESH_TOKEN,
            600,
        )))
        .mount(&server)
        .await;
    mount_models_ok(&server).await;

    let manager = std::sync::Arc::new(KiloTokenManager::with_endpoints(
        store.clone(),
        test_client(),
        endpoints(&server),
    ));
    manager.load_existing_session().await.unwrap();
    assert_eq!(manager.session_state().await, KiloSessionState::Expired);
    manager.clone().start_refresh_loop();

    // The loop recovers an Expired-with-live-refresh session
    // immediately on start (Req 5.3), bounded here by a generous
    // wall-clock guard.
    let mut settled = false;
    for _ in 0..200 {
        if matches!(
            manager.session_state().await,
            KiloSessionState::Authenticated { .. }
        ) {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(settled, "refresh loop must recover the expired session");
    let stored = store.load().unwrap().expect("store retained");
    assert!(stored.refresh_token == ROTATED_REFRESH_TOKEN);
}

/// A 4xx refresh error that is NOT a dead-chain code (here:
/// `invalid_request`) must NOT wipe the store — the chain may still
/// be valid, so the session lands in `Expired` with the store
/// retained for the next retry.
#[tokio::test]
async fn refresh_non_dead_chain_4xx_is_transient_and_retains_store() {
    let server = MockServer::start().await;
    let store = unique_store();
    mount_registration(&server).await;
    mount_device_grant(&server, 900).await;
    mount_token_issue(&server).await;
    mount_models_ok(&server).await;

    let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
    manager.start_login().await.expect("login should start");
    wait_for_authenticated(&manager, true).await;

    Mock::given(method("POST"))
        .and(path(TOKEN_PATH))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(serde_json::json!({ "error": "invalid_request" })),
        )
        .mount(&server)
        .await;

    let served = manager.force_refresh().await;
    assert!(served.is_none());
    assert_eq!(manager.session_state().await, KiloSessionState::Expired);
    let stored = store.load().unwrap().expect("store must be retained");
    assert!(
        stored.refresh_token == REFRESH_TOKEN,
        "non dead-chain 4xx must retain the refresh token"
    );
}

/// A non-JSON 4xx refresh error (e.g. a proxy/edge error page) must
/// be classified transient and keep the store.
#[tokio::test]
async fn refresh_non_json_4xx_is_transient_and_retains_store() {
    let server = MockServer::start().await;
    let store = unique_store();
    mount_registration(&server).await;
    mount_device_grant(&server, 900).await;
    mount_token_issue(&server).await;
    mount_models_ok(&server).await;

    let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
    manager.start_login().await.expect("login should start");
    wait_for_authenticated(&manager, true).await;

    Mock::given(method("POST"))
        .and(path(TOKEN_PATH))
        .respond_with(ResponseTemplate::new(429).set_body_string("<html>rate limited</html>"))
        .mount(&server)
        .await;

    let served = manager.force_refresh().await;
    assert!(served.is_none());
    assert_eq!(manager.session_state().await, KiloSessionState::Expired);
    let stored = store.load().unwrap().expect("store must be retained");
    assert!(
        stored.refresh_token == REFRESH_TOKEN,
        "non-JSON 4xx must retain the refresh token"
    );
}

/// A refresh token past its own `refresh_expires_at` is a dead chain:
/// the store is wiped (client_id retained) WITHOUT any upstream
/// round-trip.
#[tokio::test]
async fn expired_refresh_token_wipes_store_without_upstream_call() {
    let server = MockServer::start().await;
    let store = unique_store();
    let now = now_unix_secs();
    store
        .save(&KiloStoredCredentials {
            client_id: CLIENT_ID.to_string(),
            access_token: "kilo-access-long-expired".to_string(),
            refresh_token: REFRESH_TOKEN.to_string(),
            access_expires_at: now - 7200,
            refresh_expires_at: now - 3600,
            scope: "kilo-gateway:inference".to_string(),
            updated_at: now,
        })
        .expect("seed dead-chain store");

    let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
    manager.load_existing_session().await.unwrap();
    assert_eq!(manager.session_state().await, KiloSessionState::Expired);

    // No token-endpoint mock: any upstream call would 404 and be
    // observable in the request log below.
    let served = manager.get_access_token().await;
    assert!(served.is_none(), "dead refresh chain must not serve a token");
    assert_eq!(manager.session_state().await, KiloSessionState::Expired);
    let requests = server.received_requests().await.expect("requests recorded");
    assert!(
        requests.iter().all(|r| r.url.path() != TOKEN_PATH),
        "expired refresh token must short-circuit before any upstream call"
    );
    let stored = store.load().unwrap().expect("client_id stub retained");
    assert!(
        stored.refresh_token.is_empty() && stored.access_token.is_empty(),
        "expired refresh chain must be wiped"
    );
    assert!(stored.client_id == CLIENT_ID, "public client_id must be retained");
}
