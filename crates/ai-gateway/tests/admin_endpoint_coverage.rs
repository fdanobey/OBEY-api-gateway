//! Route-level integration tests for previously untested admin endpoints
//! (spec `admin-panel-parity-remediation`, Requirement 20.1 legs a/b/d/f/g/i;
//! findings F-27, F-28, F-30, F-32, F-33, F-38 — task 25).
//!
//! Every test drives the REAL gateway router (`GatewayServer::new` +
//! `build_router` + `tower::ServiceExt::oneshot`) — no live server, no
//! real network. Mock upstreams are wiremock servers on loopback.
//!
//! Coverage:
//! - (a, F-27) circuit-breaker states/reset flow + `metrics/reset-active`
//!   `previous_count` shape;
//! - (b, F-28) `/admin/config/reload` with invalid on-disk YAML → 400 and
//!   the live config unchanged;
//! - (d, F-30) `/admin/test-connection` success path with a stored OAuth
//!   session and a wiremock Codex upstream;
//! - (f, F-32) `/admin/keys` 401 auth-gating plus the full-router virtual
//!   key lifecycle (create → use on `/v1/chat/completions` → revoke → 403);
//! - (g, F-33) `/admin/updates/check` route with a stubbed checker;
//! - (i, F-38) `/admin/security-status` for all four security modes.
//!
//! Conventions: every state-changing admin request carries
//! `X-Requested-With: XMLHttpRequest` (CSRF gate) and each test uses a
//! distinct `X-Forwarded-For` peer IP (203.0.113.70+) so the per-peer
//! admin throttle never bleeds across tests. Databases are isolated per
//! test via `common::isolate_databases`.

use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{AdminAuthConfig, AdminSecurityMode, Config};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::oauth::manager::OAuthManager;
use ai_gateway::oauth::store::OAuthTokenStore;

use crate::common;
use crate::common::EnvVarGuard;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Build the full router over an isolated-database config.
async fn build_app(mut config: Config) -> axum::Router {
 common::isolate_databases(&mut config);
 GatewayServer::new(config, None).await.unwrap().build_router()
}

/// Build the full router AND keep the server (tests that need the AppState).
async fn build_server(mut config: Config) -> GatewayServer {
 common::isolate_databases(&mut config);
 GatewayServer::new(config, None).await.unwrap()
}

/// Send one request through the router and return `(status, JSON body)`.
/// A response with an empty body parses to `Value::Null`.
async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, Value) {
 let resp = app.oneshot(req).await.unwrap();
 let status = resp.status();
 let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
 let json = if bytes.is_empty() {
 Value::Null
 } else {
 serde_json::from_slice(&bytes).unwrap_or_else(|error| {
 panic!(
 "response body is not JSON ({error}): {}",
 String::from_utf8_lossy(&bytes)
 )
 })
 };
 (status, json)
}

/// GET an admin path (no CSRF header needed — safe method).
async fn admin_get(app: axum::Router, peer: &str, uri: &str) -> (StatusCode, Value) {
 let req = Request::get(uri)
 .header("x-forwarded-for", peer)
 .body(Body::empty())
 .unwrap();
 send(app, req).await
}

/// State-changing admin request with the CSRF custom header and a JSON
/// body (`None` sends an empty body).
async fn admin_send(
 app: axum::Router,
 method: axum::http::Method,
 peer: &str,
 uri: &str,
 body: Option<&Value>,
) -> (StatusCode, Value) {
 let mut builder = Request::builder()
 .method(method)
 .uri(uri)
 .header("x-forwarded-for", peer)
 .header("x-requested-with", "XMLHttpRequest");
 let body = match body {
 Some(value) => {
 builder = builder.header(header::CONTENT_TYPE, "application/json");
 Body::from(value.to_string())
 }
 None => Body::empty(),
 };
 let req = builder.body(body).unwrap();
 send(app, req).await
}

async fn admin_post(
 app: axum::Router,
 peer: &str,
 uri: &str,
 body: Option<&Value>,
) -> (StatusCode, Value) {
 admin_send(app, axum::http::Method::POST, peer, uri, body).await
}

fn basic_auth(user: &str, pass: &str) -> String {
 format!(
 "Basic {}",
 base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
 )
}

// ---------------------------------------------------------------------------
// Leg (a) — F-27: circuit-breaker states/reset + metrics/reset-active
// ---------------------------------------------------------------------------

/// Open a breaker (three failures against the default threshold), read it
/// back through `GET /admin/circuit-breaker/states` as `open`, clear it
/// via `POST /admin/circuit-breaker/reset`, and confirm the states list
/// no longer carries an `open` entry.
#[tokio::test]
async fn circuit_breaker_states_report_open_then_reset_clears() {
 let server = build_server(common::budget_test_config(None, None)).await;
 let app = server.build_router();
 let provider = "budget-provider";
 let peer = "203.0.113.70";

 // Baseline: fresh gateway has no breaker entries.
 let (status, body) = admin_get(app.clone(), peer, "/admin/circuit-breaker/states").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(
 body["states"].as_array().map(Vec::is_empty),
 Some(true),
 "fresh gateway must report no breaker entries: {body}"
 );

 // Trip the breaker: record failures directly on the router-owned breaker
 // (same handle the dispatch path uses; default threshold is 3).
 let cb = server.state.router.get_circuit_breaker(provider).await;
 for _ in 0..server.state.config.read().await.circuit_breaker.failure_threshold {
 cb.record_failure(None).await;
 }
 assert!(!cb.is_available().await, "breaker must be open after threshold failures");

 // GET states shows the provider as `open`.
 let (status, body) = admin_get(app.clone(), peer, "/admin/circuit-breaker/states").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 let entry = body["states"]
 .as_array()
 .expect("states array")
 .iter()
 .find(|entry| entry["provider"] == json!(provider))
 .unwrap_or_else(|| panic!("breaker for {provider} missing: {body}"));
 assert_eq!(entry["state"], json!("open"), "{body}");

 // POST reset (specific provider) → 200 with the provider named.
 let (status, body) = admin_post(
 app.clone(),
 peer,
 "/admin/circuit-breaker/reset",
 Some(&json!({ "provider": provider })),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["status"], json!("ok"));
 assert_eq!(body["provider"], json!(provider));

 // States no longer carry the reset breaker.
 let (status, body) = admin_get(app, peer, "/admin/circuit-breaker/states").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert!(
 body["states"]
 .as_array()
 .expect("states array")
 .iter()
 .all(|entry| entry["provider"] != json!(provider)),
 "reset breaker must be gone: {body}"
 );
}

/// `POST /admin/metrics/reset-active` returns the `previous_count` shape:
/// the pre-reset active-request counter, which the test seeds by calling
/// `Metrics::start_request` directly (counter drift recovery scenario).
#[tokio::test]
async fn reset_active_reports_previous_count_shape() {
 let server = build_server(common::budget_test_config(None, None)).await;
 let app = server.build_router();
 let peer = "203.0.113.71";

 // Seed drift: two started-but-never-completed requests.
 server.state.metrics.start_request();
 server.state.metrics.start_request();

 let (status, body) = admin_post(app.clone(), peer, "/admin/metrics/reset-active", None).await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["status"], json!("ok"));
 assert_eq!(body["previous_count"], json!(2), "{body}");
 assert_eq!(
 server.state.metrics.reset_active_requests(),
 0,
 "counter must read zero after the admin reset"
 );

 // Idempotent second reset reports the already-zero counter.
 let (status, body) = admin_post(app, peer, "/admin/metrics/reset-active", None).await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["previous_count"], json!(0), "{body}");
}

// ---------------------------------------------------------------------------
// Leg (b) — F-28: reload with invalid on-disk YAML
// ---------------------------------------------------------------------------

/// `POST /admin/config/reload` with invalid YAML on disk answers 400 with
/// a `configuration_error` envelope and leaves the live config serving the
/// pre-reload values.
#[tokio::test]
async fn reload_with_invalid_disk_config_returns_400_and_keeps_live_config() {
 let mut config = common::budget_test_config(None, None);
 config.server.port = 18080;
 let dir = tempfile::tempdir().unwrap();
 let path = dir.path().join("config.yaml");
 let server = GatewayServer::new(config.clone(), Some(path.clone()))
 .await
 .unwrap();
 let app = server.build_router();
 let peer = "203.0.113.72";
 std::fs::write(&path, serde_yaml::to_string(&config).unwrap()).unwrap();

 // Corrupt the on-disk config.
 std::fs::write(&path, "server: [unclosed\nproviders: {").unwrap();

 let (status, body) = admin_post(app.clone(), peer, "/admin/config/reload", None).await;
 assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
 assert_eq!(body["error"]["type"], json!("configuration_error"), "{body}");
 assert!(
 body["error"]["message"]
 .as_str()
 .is_some_and(|message| message.contains("validation failed")),
 "{}",
 body
 );

 // Live config unchanged: still the original port, not a partial parse.
 let live_port = server.state.config.read().await.server.port;
 assert_eq!(live_port, 18080, "live config must survive a failed reload");
 // And GET /admin/config still serves the old values.
 let (status, body) = admin_get(app, peer, "/admin/config").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["server"]["request_timeout_seconds"], json!(30), "{body}");
}

// ---------------------------------------------------------------------------
// Leg (d) — F-30: test-connection success with a stored OAuth session
// ---------------------------------------------------------------------------

/// Build a three-segment JWT whose payload carries the nested
/// `chatgpt_account_id` claim (Codex CLI convention) the Codex client
/// extracts; header and signature are opaque.
fn codex_jwt(account_id: &str) -> String {
 use base64::engine::general_purpose::URL_SAFE_NO_PAD;
 let payload_b64 = URL_SAFE_NO_PAD.encode(
 serde_json::to_vec(&json!({
 "https://api.openai.com/auth": { "chatgpt_account_id": account_id }
 }))
 .unwrap(),
 );
 format!("hhh.{payload_b64}.sss")
}

/// `POST /admin/test-connection` succeeds end to end against a wiremock
/// Codex upstream when a valid OAuth session is stored: the probe returns
/// `{status: "ok", model, latency_ms}` and the upstream saw the Bearer
/// token plus the `chatgpt-account-id` header.
///
/// The OAuth session is seeded the same way the gateway's own startup
/// loads one: an `OAuthManager` over a token file in the production
/// on-disk format, then swapped onto `AppState` before `build_router()`
/// captures it — mirroring the manager-swap pattern of
/// github_copilot_admin.rs. The blob is encrypted against an explicit
/// test key (never the operator's master key), so the test is hermetic
/// inside the shared suite binary.
#[tokio::test]
async fn test_connection_succeeds_with_stored_oauth_session_against_mock_codex() {
 // --- wiremock Codex upstream (Responses API SSE) -----------------------
 let upstream = MockServer::start().await;
 let sse_body = concat!(
 "event: response.created\n",
 "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_test\",\"model\":\"gpt-4.1-nano\"}}\n\n",
 "event: response.output_text.delta\n",
 "data: {\"type\":\"response.output_text.delta\",\"sequence_number\":1,\"item_id\":\"item_1\",\"delta\":\"hi\"}\n\n",
 "event: response.completed\n",
 "data: {\"type\":\"response.completed\",\"sequence_number\":2,\"response\":{\"id\":\"resp_test\",\"model\":\"gpt-4.1-nano\",\"output\":[{\"type\":\"message\",\"id\":\"item_1\",\"content\":[{\"type\":\"output_text\",\"text\":\"hi\"}]}],\"usage\":{\"input_tokens\":3,\"output_tokens\":1,\"total_tokens\":4}}}\n\n",
 );
 Mock::given(method("POST"))
 .and(path("/backend-api/codex/responses"))
 .respond_with(
 ResponseTemplate::new(200)
 .insert_header("content-type", "text/event-stream")
 .set_body_string(sse_body),
 )
 .expect(1)
 .mount(&upstream)
 .await;

 // --- config with one Codex provider pointed at the mock ----------------
 let mut config = common::budget_test_config(None, None);
 config.providers[0].auth_method = Some("oauth".to_string());
 config.providers[0].codex_base_url_override = Some(format!(
 "{}/backend-api/codex/responses",
 upstream.uri()
 ));
 config.providers[0].codex_model_override = Some("gpt-4.1-nano".to_string());
 // The Codex dispatch target is validated by the caller-tier SSRF guard:
 // loopback is forbidden by default, so allow private hosts explicitly.
 config.security.outbound_fetch.caller.allow_private_hosts = true;
 config.security.outbound_fetch.caller.allow_http = true;

 common::isolate_databases(&mut config);
 let mut server = GatewayServer::new(config, None).await.unwrap();

// --- seed a stored OAuth session ----------------------------------------
// Encrypt with the production enc-v2 primitive against an explicit
// test key (`OAuthTokenStore::with_key` seam): the shared suite binary
// has no AI_GATEWAY_DATA_DIR isolation, so going through
// `encrypt_provider_secret` would resolve (and possibly create) the
// operator's real %APPDATA% master key and race other tests. With the
// injected key the blob is hermetic yet byte-identical in format.
let account_id = "acct-test-connection";
let token_json = serde_json::to_string(&serde_json::json!({
"access_token": codex_jwt(account_id),
"refresh_token": "rt-test-connection",
"expires_at": std::time::SystemTime::now()
.duration_since(std::time::UNIX_EPOCH)
.unwrap()
.as_secs()
+ 3600,
"scopes": "openid profile email"
}))
.unwrap();
let dir = tempfile::tempdir().unwrap();
let token_path = dir.path().join("oauth_tokens.enc");
let token_key = [0x5a_u8; 32];
std::fs::write(
&token_path,
ai_gateway::secrets::encrypt_provider_secret_with_key(&token_key, &token_json).unwrap(),
)
.unwrap();
let manager = Arc::new(OAuthManager::new(
OAuthTokenStore::with_key(token_path, token_key),
reqwest::Client::new(),
));
 manager.load_existing_session().await.unwrap();
 assert!(manager.get_access_token().await.is_some(), "seeded session must authenticate");
 server.state.oauth_manager = Some(manager);

 let app = server.build_router();
 let peer = "203.0.113.73";

 let (status, body) = admin_post(
 app,
 peer,
 "/admin/test-connection",
 Some(&json!({ "provider_name": "budget-provider" })),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["status"], json!("ok"), "{body}");
 assert_eq!(body["model"], json!("gpt-4.1-nano"), "{body}");
 assert!(
 body["latency_ms"].as_u64().is_some(),
 "probe must report a latency: {body}"
 );

 // The mock saw exactly one dispatch with the Codex credential headers.
 let received = upstream.received_requests().await.unwrap();
 assert_eq!(received.len(), 1, "exactly one upstream probe expected");
 let auth = received[0]
 .headers
 .get("authorization")
 .and_then(|value| value.to_str().ok())
 .unwrap_or_default();
 assert!(auth.starts_with("Bearer "), "probe must send the OAuth bearer");
 let sent_account = received[0]
 .headers
 .get("chatgpt-account-id")
 .and_then(|value| value.to_str().ok())
 .unwrap_or_default();
 assert_eq!(sent_account, account_id, "account id must come from the JWT");
}

// ---------------------------------------------------------------------------
// Leg (f) — F-32: /admin/keys auth gating + full-router VK lifecycle
// ---------------------------------------------------------------------------

/// With admin Basic auth enabled, `/admin/keys` answers 401 (with
/// `WWW-Authenticate`) for a credential-less GET and for a POST that
/// carries the CSRF header — the key store is never reachable without
/// credentials. With credentials, the same GET succeeds.
#[tokio::test]
async fn admin_keys_require_credentials_when_auth_enabled() {
 let user_env = "ADMIN_ENDPOINT_COVERAGE_KEYS_USER";
 let pass_env = "ADMIN_ENDPOINT_COVERAGE_KEYS_PASS";
 let _user = EnvVarGuard::new(user_env, "admin");
 let _pass = EnvVarGuard::new(pass_env, "secret");

 let mut config = common::budget_test_config(None, None);
 config.admin.auth = AdminAuthConfig {
 enabled: true,
 username_env: Some(user_env.to_string()),
 password_env: Some(pass_env.to_string()),
 allow_unauthenticated_non_loopback: false,
 };
 let app = build_app(config).await;
 let peer = "203.0.113.74";

 // GET without credentials → 401.
 let req = Request::get("/admin/keys")
 .header("x-forwarded-for", peer)
 .body(Body::empty())
 .unwrap();
 let (status, headers, _) = send_with_headers(app.clone(), req).await;
 assert_eq!(status, StatusCode::UNAUTHORIZED);
 assert!(headers.get(header::WWW_AUTHENTICATE).is_some());

 // POST without credentials (CSRF header present, so the 401 comes from
 // auth, not the CSRF gate) → 401.
 let (status, body) = admin_post(
 app.clone(),
 peer,
 "/admin/keys",
 Some(&json!({ "name": "blocked" })),
 )
 .await;
 assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
 assert_ne!(body["error"]["type"], json!("csrf_rejection"), "{body}");

 // With credentials the same GET succeeds.
 let req = Request::get("/admin/keys")
 .header("x-forwarded-for", peer)
 .header("authorization", basic_auth("admin", "secret"))
 .body(Body::empty())
 .unwrap();
 let (status, _, body) = send_with_headers(app, req).await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["total"], json!(0), "{body}");
}

/// Send a request and return `(status, headers, JSON body)`.
async fn send_with_headers(
 app: axum::Router,
 req: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, Value) {
 let resp = app.oneshot(req).await.unwrap();
 let status = resp.status();
 let headers = resp.headers().clone();
 let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024).await.unwrap();
 let json = if bytes.is_empty() {
 Value::Null
 } else {
 serde_json::from_slice(&bytes).unwrap_or_else(|error| {
 panic!(
 "response body is not JSON ({error}): {}",
 String::from_utf8_lossy(&bytes)
 )
 })
 };
 (status, headers, json)
}

/// Full-router virtual-key lifecycle: create a key through
/// `POST /admin/keys`, use it on `/v1/chat/completions` against a wiremock
/// upstream, revoke it through `POST /admin/keys/{id}/revoke`, and confirm
/// the same key is now rejected with 403.
#[tokio::test]
async fn virtual_key_lifecycle_create_use_revoke_forbids() {
 // Wiremock OpenAI-shaped upstream.
 let upstream = MockServer::start().await;
 common::vk_mount_openai_chat_json(&upstream, common::VK_TEST_MODEL).await;

 let mut config = common::vk_test_config(&upstream.uri(), common::VK_TEST_MODEL);
 common::isolate_databases(&mut config);
 let app = GatewayServer::new(config, None)
 .await
 .unwrap()
 .build_router();
 let peer = "203.0.113.75";

 // 1. Create the key through the admin API (loopback-open mode; CSRF header).
 let (status, body) = admin_post(
 app.clone(),
 peer,
 "/admin/keys",
 Some(&json!({ "name": "lifecycle-key" })),
 )
 .await;
 assert_eq!(status, StatusCode::CREATED, "{body}");
 let key_id = body["id"].as_str().expect("key id").to_string();
 let plaintext = body["key"].as_str().expect("plaintext key").to_string();
 assert!(plaintext.starts_with("vk_"), "expected vk_ prefix: {plaintext:?}");

 // 2. Use the key on /v1/chat/completions → routed to the mock upstream.
 let (status, _, bytes) = common::vk_chat_request(app.clone(), Some(&plaintext), "gpt-4").await;
 assert_eq!(status, StatusCode::OK, "key must authenticate: {bytes:?}");
 let response: Value = serde_json::from_slice(&bytes).unwrap();
 assert_eq!(response["choices"][0]["message"]["content"], json!("Hello!"));

 // 3. Revoke through the admin API.
 let (status, body) = admin_post(
 app.clone(),
 peer,
 &format!("/admin/keys/{key_id}/revoke"),
 None,
 )
 .await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["status"], json!("revoked"), "{body}");

 // 4. The revoked key is rejected with 403 on the very next request.
 let (status, _, bytes) = common::vk_chat_request(app, Some(&plaintext), "gpt-4").await;
 assert_eq!(status, StatusCode::FORBIDDEN, "revoked key must be 403: {bytes:?}");
 let denial: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
 assert!(
 denial["error"]
 .as_str()
 .is_some_and(|message| message.contains("revoked")),
 "denial must name the revocation: {denial}"
 );
}

// ---------------------------------------------------------------------------
// Leg (g) — F-33: /admin/updates/check with a stubbed checker
// ---------------------------------------------------------------------------

/// `POST /admin/updates/check` triggers exactly one manifest fetch and
/// answers 200 with the refreshed snapshot. The checker's manifest client
/// is production-wired to `https://github.com/...` and the release repo
/// is a fixed constant, so the fetch outcome depends on the environment
/// (offline: refused; online: a real manifest). This test is therefore
/// network-agnostic and pins the route contract plus snapshot
/// CONSISTENCY instead of one outcome: every documented field is
/// present, `current_version` is unchanged, `last_check_at` is
/// recorded either way (Req 3.5: failure is user-safe state, not an
/// error), and error/success states agree — `last_error` set forces
/// `update_available == false`, while a null `last_error` requires the
/// fetched `latest_version`/`released_at`.
#[tokio::test]
async fn updates_check_returns_snapshot_and_records_check_time() {
  let server = build_server(common::budget_test_config(None, None)).await;
  let app = server.build_router();
  let peer = "203.0.113.76";

  // Before: no check has run.
  let (status, body) = admin_get(app.clone(), peer, "/admin/updates/status").await;
  assert_eq!(status, StatusCode::OK, "{body}");
  assert_eq!(body["last_check_at"], Value::Null, "{body}");
  let current_version = body["current_version"].as_str().unwrap().to_string();

  // Trigger the on-demand check. The production checker fetches the real
  // release manifest; whether that succeeds depends on network access, so
  // the route must answer 200 with the snapshot and a recorded
  // `last_check_at` in both cases (Req 3.5).
  let (status, body) = admin_post(app.clone(), peer, "/admin/updates/check", None).await;
  assert_eq!(status, StatusCode::OK, "{body}");
  for field in [
  "current_version",
  "latest_version",
  "released_at",
  "update_available",
  "applicable",
  "mode",
  "last_check_at",
  "last_error",
  "apply_in_progress",
  ] {
  assert!(
  body.get(field).is_some(),
  "check response must carry `{field}`: {body}"
  );
  }
  assert_eq!(body["current_version"], json!(current_version), "{body}");
  assert!(
  body["last_check_at"].as_str().is_some_and(|at| !at.is_empty()),
  "check must record last_check_at: {body}"
  );
  assert_eq!(body["apply_in_progress"], json!(false), "{body}");
  // The check route omits the rollback procedure (status-only field).
  assert_eq!(body["rollback_procedure"], Value::Null, "{body}");

  // Snapshot consistency, independent of network availability: an error
  // state can never advertise an update, and a successful fetch must
  // carry the fetched manifest summary with no stale error.
  match body["last_error"].as_str() {
  Some(error) => {
   assert!(!error.is_empty(), "last_error must be user-safe text: {body}");
   assert_eq!(
   body["update_available"],
   json!(false),
   "error state must not advertise an update: {body}"
   );
   assert_eq!(
   body["latest_version"],
   Value::Null,
   "a first-check failure fetches no manifest: {body}"
   );
  }
  None => {
   assert!(
   body["latest_version"].as_str().is_some_and(|v| !v.is_empty()),
   "successful fetch must surface latest_version: {body}"
   );
   assert!(
   body["released_at"].as_str().is_some_and(|at| !at.is_empty()),
   "successful fetch must surface released_at: {body}"
   );
   // `update_available` must agree with the fetched version, whichever
   // way the real manifest compares to the running build.
   let latest = body["latest_version"].as_str().unwrap();
   let newer = semver::Version::parse(latest).ok().zip(
   semver::Version::parse(&current_version).ok(),
   ).is_some_and(|(l, c)| l.cmp_precedence(&c).is_gt());
   assert_eq!(
   body["update_available"],
   json!(newer),
   "update_available must track the fetched version: {body}"
   );
  }
  }

 // The shared state reflects the completed check.
 let (status, body) = admin_get(app, peer, "/admin/updates/status").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert!(body["last_check_at"].as_str().is_some(), "{body}");
}

// ---------------------------------------------------------------------------
// Leg (i) — F-38: /admin/security-status four modes
// ---------------------------------------------------------------------------

/// Drive the config into each of the four `AdminSecurityMode`s and assert
/// `/admin/security-status` reports the right kebab-case wire name and the
/// `unauthenticated_non_loopback` exposure flag.
#[tokio::test]
async fn security_status_discriminates_all_four_modes() {
 // --- Authenticated: Basic auth enabled (any bind) ----------------------
 let mut config = common::budget_test_config(None, None);
 config.admin.auth.enabled = true;
 config.admin.auth.username_env = Some("ADMIN_SEC_STATUS_USER".to_string());
 config.admin.auth.password_env = Some("ADMIN_SEC_STATUS_PASS".to_string());
 let _user = EnvVarGuard::new("ADMIN_SEC_STATUS_USER", "admin");
 let _pass = EnvVarGuard::new("ADMIN_SEC_STATUS_PASS", "secret");
 let app = build_app(config).await;
 let req = Request::get("/admin/security-status")
 .header("x-forwarded-for", "203.0.113.77")
 .header("authorization", basic_auth("admin", "secret"))
 .body(Body::empty())
 .unwrap();
 let (status, _, body) = send_with_headers(app, req).await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["mode"], json!("authenticated"), "{body}");
 assert_eq!(body["unauthenticated_non_loopback"], json!(false), "{body}");

 // --- LoopbackOpen: marker-less config on a loopback bind ----------------
 let mut config = common::budget_test_config(None, None);
 config.server.host = "127.0.0.1".to_string();
 let app = build_app(config).await;
 let (status, body) = admin_get(app, "203.0.113.78", "/admin/security-status").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["mode"], json!("loopback-open"), "{body}");
 assert_eq!(body["unauthenticated_non_loopback"], json!(false), "{body}");

 // --- OpenWarnedLegacy: marker-less config, no auth section, non-loopback -
 let mut config = common::budget_test_config(None, None);
 config.server.host = "0.0.0.0".to_string();
 // budget_test_config builds AdminConfig::default() (no auth section in
 // YAML terms), which resolves to the loudly-warned legacy open mode.
 let app = build_app(config).await;
 let (status, body) = admin_get(app, "203.0.113.79", "/admin/security-status").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["mode"], json!("open-warned-legacy"), "{body}");
 assert_eq!(body["unauthenticated_non_loopback"], json!(true), "{body}");

 // --- OpenOptIn: explicit marker + acknowledgment on a non-loopback bind --
 let mut config = common::budget_test_config(None, None);
 config.server.host = "0.0.0.0".to_string();
 config.admin.security_mode = Some(AdminSecurityMode::OpenOptIn);
 config.admin.auth.allow_unauthenticated_non_loopback = true;
 let app = build_app(config).await;
 let (status, body) = admin_get(app, "203.0.113.80", "/admin/security-status").await;
 assert_eq!(status, StatusCode::OK, "{body}");
 assert_eq!(body["mode"], json!("open-opt-in"), "{body}");
 assert_eq!(body["unauthenticated_non_loopback"], json!(true), "{body}");
}
