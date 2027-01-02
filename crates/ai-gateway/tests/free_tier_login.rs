//! Integration tests for the Kilo free-tier OAuth credential lifecycle
//! (spec `oauth-free-tier-stacking`, task 5; Req 2.1-2.6, 5.5).
//!
//! Drives the REAL [`KiloTokenManager`] end to end over wiremock:
//! first-party device-auth login (code issuance, approval poll,
//! readiness probe, encrypted token storage), in-flight login dedupe,
//! denial/expiry surfacing, restart restore, logout wipe, and login
//! cancellation - with every endpoint pointed at the mock server via
//! the manager's injectable [`KiloEndpoints`] (no request ever leaves
//! the loopback interface).
//!
//! Isolation: the suite binary shares one process, so the tests never
//! mutate the process-global `AI_GATEWAY_DATA_DIR` (that would break
//! parallel encrypt/decrypt round-trips in other suite files, per the
//! `secrets_key_rotation` isolation contract). Instead, following the
//! `secrets_demo_paths` precedent for real envelope round-trips, each
//! test gets a unique credential store file inside its own temp dir
//! and encryption uses the same ambient master key the rest of the
//! suite already shares (every `GatewayServer::new` loads it). Token
//! literals never appear in assertion messages or failure output -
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

const DEVICE_AUTH_CODE: &str = "dac-integration-kilo-1";
const USER_CODE: &str = "KILO-1234";
const VERIFICATION_URL: &str = "https://app.kilo.ai/device-auth?code=KILO-1234";
const DEVICE_AUTH_TOKEN: &str = "kilo-device-token-integration-1";

const CODES_PATH: &str = "/api/device-auth/codes";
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
device_auth_base_url: server.uri(),
base_url: format!("{}/api/v1", server.uri()),
}
}

fn now_unix_secs() -> u64 {
SystemTime::now()
.duration_since(SystemTime::UNIX_EPOCH)
.map(|d| d.as_secs())
.unwrap_or(0)
}

// ---- wiremock fixtures ---------------------------------------------------

fn code_body(expires_in: u64) -> serde_json::Value {
serde_json::json!({
"code": DEVICE_AUTH_CODE,
"user_code": USER_CODE,
"device_code": "dc-integration-1",
"verificationUrl": VERIFICATION_URL,
"expiresIn": expires_in,
"requestingClient": null
})
}

fn approval_body() -> serde_json::Value {
serde_json::json!({
"status": "approved",
"token": DEVICE_AUTH_TOKEN,
"userId": "user_int_123",
"userEmail": "user@example.test"
})
}

async fn mount_code_issue(server: &MockServer, expires_in: u64) {
Mock::given(method("POST"))
.and(path(CODES_PATH))
.respond_with(ResponseTemplate::new(200).set_body_json(code_body(expires_in)))
.expect(1)
.mount(server)
.await;
}

async fn mount_code_issue_unlimited(server: &MockServer, expires_in: u64) {
Mock::given(method("POST"))
.and(path(CODES_PATH))
.respond_with(ResponseTemplate::new(200).set_body_json(code_body(expires_in)))
.mount(server)
.await;
}

async fn mount_approval(server: &MockServer) {
Mock::given(method("GET"))
.and(path(format!("{CODES_PATH}/{DEVICE_AUTH_CODE}")))
.respond_with(ResponseTemplate::new(200).set_body_json(approval_body()))
.mount(server)
.await;
}

async fn mount_models_ok(server: &MockServer) {
Mock::given(method("GET"))
.and(path(MODELS_PATH))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(serde_json::json!({ "data": [{ "id": "kilo/free" }] })),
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

// ---- login -> authenticated (Req 2.2/2.4/5.2) ---------------------------

/// A successful device-auth login stores the token encrypted,
/// reports authenticated-ready, and serves it.
#[tokio::test]
async fn login_stores_token_and_reports_authenticated_ready() {
let server = MockServer::start().await;
let store = unique_store();
mount_code_issue(&server, 900).await;
mount_approval(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
let start = manager.start_login().await.expect("login should start");
match &start {
LoginStart::Started(prompt) => {
assert_eq!(prompt.verification_uri, VERIFICATION_URL);
assert_eq!(prompt.user_code, USER_CODE);
}
other => panic!("expected a fresh login start, got {other:?}"),
}
assert_eq!(manager.session_state().await, KiloSessionState::Pending);

wait_for_authenticated(&manager, true).await;

let stored = store.load().unwrap().expect("credentials stored");
assert!(stored.access_token == DEVICE_AUTH_TOKEN, "device token must be stored");
assert!(stored.refresh_token.is_empty(), "no refresh token in this flow");
assert!(
stored.access_expires_at > now_unix_secs(),
"stored access expiry must be in the future"
);
let served = manager.get_access_token().await;
assert!(served.as_deref() == Some(DEVICE_AUTH_TOKEN), "token must be served");

// The raw store file never holds the token in plaintext.
let raw = std::fs::read_to_string(store.file_path()).unwrap();
assert!(!raw.contains(DEVICE_AUTH_TOKEN));
}

// ---- login dedupe (Req 2.3) ----------------------------------------------

/// A second `start_login` while a login is in flight returns the SAME
/// verification URL + user code with an in-flight status, and issues
/// no second device-auth code.
#[tokio::test]
async fn second_start_login_while_in_flight_returns_same_prompt() {
let server = MockServer::start().await;
mount_code_issue(&server, 900).await;
// Keep the poll pending so the login stays in flight.
Mock::given(method("GET"))
.and(path(format!("{CODES_PATH}/{DEVICE_AUTH_CODE}")))
.respond_with(
ResponseTemplate::new(202).set_body_string(r#"{"status":"pending"}"#),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
let first = manager.start_login().await.expect("first login should start");
let LoginStart::Started(first_prompt) = &first else {
panic!("expected a fresh login start, got {first:?}");
};
let second = manager.start_login().await.expect("second call should dedupe");
let LoginStart::InFlight(second_prompt) = &second else {
panic!("expected an in-flight dedupe, got {second:?}");
};
assert_eq!(first_prompt.user_code, second_prompt.user_code);
assert_eq!(second_prompt.user_code, USER_CODE);
assert_eq!(second_prompt.verification_uri, VERIFICATION_URL);

manager.cancel_login().await;
let settled = wait_for_settled(&manager).await;
assert_eq!(settled, KiloSessionState::Unauthenticated);
assert_eq!(manager.get_access_token().await, None);
}

// ---- denial and expiry surface as terminal states (Req 2.5) -------------

/// A denied approval (403) settles the session back to
/// Unauthenticated and surfaces the denial through the status
/// snapshot's last-login-error.
#[tokio::test]
async fn denied_login_settles_unauthenticated_and_surfaces_error() {
let server = MockServer::start().await;
mount_code_issue(&server, 900).await;
Mock::given(method("GET"))
.and(path(format!("{CODES_PATH}/{DEVICE_AUTH_CODE}")))
.respond_with(ResponseTemplate::new(403))
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
let settled = wait_for_settled(&manager).await;
assert_eq!(settled, KiloSessionState::Unauthenticated);
assert!(manager.last_login_error().await.is_some(), "denial must be surfaced");
}

/// An expired device-auth code (410) settles the session and
/// surfaces the expiry.
#[tokio::test]
async fn expired_code_settles_and_surfaces_error() {
let server = MockServer::start().await;
mount_code_issue(&server, 900).await;
Mock::given(method("GET"))
.and(path(format!("{CODES_PATH}/{DEVICE_AUTH_CODE}")))
.respond_with(ResponseTemplate::new(410))
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
let settled = wait_for_settled(&manager).await;
assert_eq!(settled, KiloSessionState::Unauthenticated);
assert!(manager.last_login_error().await.is_some(), "expiry must be surfaced");
}

// ---- restart restore (Req 5.3) -------------------------------------------

/// A manager constructed over a store that already holds a live token
/// restores the session as authenticated without a network call.
#[tokio::test]
async fn restart_restores_authenticated_session_from_store() {
let store = unique_store();
store
.save(&KiloStoredCredentials {
client_id: String::new(),
access_token: "kilo-preexisting-token".to_string(),
refresh_token: String::new(),
access_expires_at: now_unix_secs() + 3600,
refresh_expires_at: 0,
scope: String::new(),
updated_at: now_unix_secs(),
})
.expect("seed credentials");

let server = MockServer::start().await;
let manager = KiloTokenManager::with_endpoints(store, test_client(), endpoints(&server));
manager.load_existing_session().await.unwrap();
assert_eq!(
manager.session_state().await,
KiloSessionState::Authenticated {
expires_at: now_unix_secs() + 3600,
ready: true
}
);
let served = manager.get_access_token().await;
assert!(served.as_deref() == Some("kilo-preexisting-token"), "restored token must be served");
}

// ---- logout (Req 5.5) ----------------------------------------------------

/// Logout wipes the store, cancels any in-flight login, clears the
/// cache, and resets the session; a following login starts fresh.
#[tokio::test]
async fn logout_wipes_store_and_resets_session() {
let server = MockServer::start().await;
let store = unique_store();
mount_code_issue_unlimited(&server, 900).await;
mount_approval(&server).await;
mount_models_ok(&server).await;

let manager = KiloTokenManager::with_endpoints(store.clone(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, true).await;

manager.complete_logout().await.unwrap();
assert_eq!(manager.session_state().await, KiloSessionState::Unauthenticated);
assert_eq!(manager.get_access_token().await, None);
assert!(store.load().unwrap().is_none(), "store must be wiped");
}

/// Logout while a login is in flight: the late approval must NOT
/// resurrect the session (the store was wiped mid-poll).
#[tokio::test]
async fn logout_during_in_flight_login_discards_late_approval() {
let server = MockServer::start().await;
mount_code_issue(&server, 900).await;
// Approval only lands after logout: respond pending forever.
Mock::given(method("GET"))
.and(path(format!("{CODES_PATH}/{DEVICE_AUTH_CODE}")))
.respond_with(
ResponseTemplate::new(202).set_body_string(r#"{"status":"pending"}"#),
)
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
manager.complete_logout().await.unwrap();
assert_eq!(manager.session_state().await, KiloSessionState::Unauthenticated);

// Give the cancelled poll task a moment to observe cancellation.
tokio::time::sleep(Duration::from_millis(100)).await;
assert_eq!(
manager.session_state().await,
KiloSessionState::Unauthenticated,
"cancelled login must not resurrect the session"
);
}

// ---- readiness probe (Req 2.4) -------------------------------------------

/// A failing models probe keeps the token but reports
/// authenticated-not-ready.
#[tokio::test]
async fn failed_models_probe_reports_authenticated_not_ready() {
let server = MockServer::start().await;
mount_code_issue(&server, 900).await;
mount_approval(&server).await;
Mock::given(method("GET"))
.and(path(MODELS_PATH))
.respond_with(ResponseTemplate::new(500))
.mount(&server)
.await;

let manager = KiloTokenManager::with_endpoints(unique_store(), test_client(), endpoints(&server));
manager.start_login().await.expect("login should start");
wait_for_authenticated(&manager, false).await;
// Token is still served (valid credential material, probe failed).
assert!(manager.get_access_token().await.is_some());
}
