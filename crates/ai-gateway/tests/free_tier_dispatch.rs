//! Integration tests for free-tier preset dispatch (spec
//! `oauth-free-tier-stacking`, task 8; Req 4.1–4.6).
//!
//! Drives the REAL gateway router (`Router::route_request` /
//! `route_request_streaming`) against wiremock upstreams — the repo's
//! no-port-binding oneshot pattern — with a `FreeTierCredentialRegistry`
//! holding real Kilo / OrcaRouter managers whose stores live in
//! per-test temp dirs (`free_tier_login.rs` precedent; the suite
//! process never mutates `AI_GATEWAY_DATA_DIR`, and encryption uses the
//! ambient master key every `GatewayServer::new` already shares).
//!
//! Coverage:
//! - buffered + streaming dispatch with an authenticated preset bearer
//! (upstream `Authorization` header asserted; never the api_key)
//! - unauthenticated preset candidate skipped (`free_tier_auth_skip`
//! ledger row) and the request served by the next candidate
//! - Kilo 401 rescue: ONE forced refresh + ONE re-dispatch (token
//! endpoint hit exactly once), then success on the re-dispatch
//! - OrcaRouter revoked key: NO rescue — `free_tier_auth_revoked`
//! ledger row, relogin flagged (key retained on disk), next candidate
//! serves
//! - registry survives `apply_runtime_config_update` (startup lifetime)
//! - ADR 0002: one rate token per real upstream request on the preset
//! path, including the rescue re-dispatch
//!
//! No real network: every upstream is a wiremock server. No token
//! literals appear in assertion output (boolean comparisons only).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use ai_gateway::active_requests::{
 ActivePhase, ActiveRequestInfo, ActiveRequestRegistry, RequestKind,
};
use ai_gateway::config::{Config, ModelGroup, Provider, ProviderModel};
use ai_gateway::metrics::Metrics;
use ai_gateway::models::openai::{Message, OpenAIRequest};
use ai_gateway::oauth::free_tier::catalog::FreeTierCatalogSync;
use ai_gateway::oauth::free_tier::device_grant::DeviceGrantEndpointSet;
use ai_gateway::oauth::free_tier::kilo::{KiloEndpoints, KiloSessionState, KiloTokenManager};
use ai_gateway::oauth::free_tier::orca_router::{OrcaRouterManager, OrcaSessionState};
use ai_gateway::oauth::free_tier::presets::FreeTierPreset;
use ai_gateway::oauth::free_tier::registry::{
 FreeTierCredentialRegistry, FreeTierLoginStart, FreeTierSessionState,
};
use ai_gateway::oauth::free_tier::store::{
 FreeTierCredentialStore, KiloStoredCredentials, OrcaRouterStoredCredentials,
};
use ai_gateway::oauth::UsageTracker;
use ai_gateway::router::router::{Router, StreamingResponse, ToolCompressionRestore};
use tokio::sync::RwLock;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// ─── Shared helpers (github_copilot_dispatch.rs harness pattern) ──────────

fn unique_store_path(tag: &str) -> std::path::PathBuf {
 static COUNTER: AtomicU64 = AtomicU64::new(0);
 let n = COUNTER.fetch_add(1, Ordering::SeqCst);
 let dir = tempfile::tempdir().expect("temp store dir").keep();
 dir.join(format!("free_tier_{tag}_{n}.enc"))
}

fn now_plus(secs: u64) -> u64 {
 SystemTime::now()
 .duration_since(SystemTime::UNIX_EPOCH)
 .unwrap()
 .as_secs()
 + secs
}

fn test_provider(name: &str, base_url: String) -> Provider {
 Provider {
 name: name.to_string(),
 provider_type: "openai".to_string(),
 base_url: Some(base_url),
 api_key_env: None,
 api_key_encrypted: None,
 api_secret_env: None,
 api_secret_encrypted: None,
 auth_method: None,
 resolved_api_key: None,
 resolved_api_secret: None,
 region: None,
 timeout_seconds: 30,
 ttfb_timeout_seconds: Some(5),
 total_timeout_seconds: Some(5),
 buffered_upstream_streaming: None,
 disable_parallel_tool_calls: false,
 zero_data_retention: false,
 rate_limit_max_wait_ms: None,
 max_connections: 10,
 rate_limit_per_minute: 0,
 custom_headers: Default::default(),
 user_agent: None,
 connection_pool: Default::default(),
 budget: None,
 manual_models: vec![],
 global_inference_profile: false,
 cross_region_inference: false,
 prompt_caching: false,
 compression: None,
 memory: None,
 custom_vpc_endpoint: false,
 reasoning: true,
 codex_base_url_override: None,
 codex_model_override: None,
 instructions_override: None,
 max_rate_limit_cooldown_seconds: None,
 free_tier_preset: None,
 }
}

/// Device-oauth preset provider: `auth_method: device-oauth` +
/// `free_tier_preset`. Carries a decoy api_key to prove the preset
/// bearer wins and no api_key fallback exists on this path.
fn preset_provider(name: &str, base_url: String, preset: &str) -> Provider {
 let mut p = test_provider(name, base_url);
 p.auth_method = Some("device-oauth".to_string());
 p.free_tier_preset = Some(preset.to_string());
 p.resolved_api_key = Some("decoy-configured-key".to_string());
 p
}

fn test_model_named(provider: &str, model: &str, priority: u32) -> ProviderModel {
 ProviderModel {
 weight: 1,
 provider: provider.to_string(),
 model: model.to_string(),
 cost_per_million_input_tokens: 0.0,
 cost_per_million_output_tokens: 0.0,
 priority,
 structured_output_passthrough: None,
 tier: None,
 context_window: 0,
 specializations: vec![],
 cache_min_tokens: None,
 cache_support: None,
 cost_per_million_cache_read_input_tokens: None,
 cost_per_million_cache_creation_input_tokens: None,
 cost_per_million_reasoning_tokens: None,
 reasoning_family: None,
 reasoning_parameter: None,
 accepted_efforts: None,
 deprecation_date: None,
 replacement_model: None,
 }
}

fn test_group(models: Vec<ProviderModel>) -> ModelGroup {
 ModelGroup {
 strategy: Default::default(),
 name: "test-group".to_string(),
 version_fallback_enabled: false,
 compression: None,
 structured_output: None,
 memory: None,
 max_output_tokens: None,
 models,
 }
}

fn base_config() -> Config {
 Config {
 prompt_library: Default::default(),
 security: Default::default(),
 server: ai_gateway::config::ServerConfig {
 host: "0.0.0.0".to_string(),
 port: 8080,
 request_timeout_seconds: 30,
 max_request_size_mb: 10,
 public_url: None,
 },
 tls: None,
 admin: Default::default(),
 dashboard: Default::default(),
 cors: Default::default(),
 providers: vec![],
 model_groups: vec![],
 circuit_breaker: Default::default(),
 retry: Default::default(),
 logging: Default::default(),
 semantic_cache: None,
 exact_cache: Default::default(),
 prometheus: None,
 context: Default::default(),
 compression: Default::default(),
 structured_output: None,
 first_launch_completed: false,
 tray: Default::default(),
 codex_instructions_url: None,
 streaming: None,
 virtual_keys: Default::default(),
 loop_detection: Default::default(),
 guardrails: None,
 tool_compression: Default::default(),
 model_attestation: None,
 smart_routing: Default::default(),
 memory: None,
 xhigh_models_allowlist: Default::default(),
 reasoning_models_allowlist: Default::default(),
 codex_search: None,
 web_search: None,
 cache_aware_routing: Default::default(),
 reasoning_compat: Default::default(),
 webhooks: Default::default(),
 opentelemetry: Default::default(),
 model_deprecations: Default::default(),
 performance_alerts: Default::default(),
 usage_anomaly_alerts: Default::default(),
 config_history: Default::default(),
 updates: Default::default(),
 secrets: Default::default(),
 }
}

/// Preset provider first, plain fallback second.
fn preset_config(preset_base: &str, preset: &str, fallback_base: &str) -> Config {
 let mut config = base_config();
 config.retry.max_retries_per_provider = 0;
 // The router opens no SQLite databases, but isolate the paths anyway
 // (repo test pattern) so nothing touches ./logs.db / ./keys.db.
 crate::common::isolate_databases(&mut config);
 config.providers = vec![
 preset_provider("preset", preset_base.to_string(), preset),
 test_provider("fallback", fallback_base.to_string()),
 ];
 config.model_groups = vec![test_group(vec![
 test_model_named("preset", "preset-model", 1),
 test_model_named("fallback", "upstream-model", 2),
 ])];
 config
}

fn chat_request(stream: bool) -> OpenAIRequest {
 OpenAIRequest {
 model: "test-group".to_string(),
 messages: vec![Message {
 role: "user".to_string(),
 content: serde_json::json!("hello"),
 extra: Default::default(),
 }],
 stream,
 temperature: None,
 max_tokens: None,
 extra: Default::default(),
 }
}

fn completion_response(model: &str) -> serde_json::Value {
 serde_json::json!({
 "id": "chatcmpl-test",
 "object": "chat.completion",
 "created": 1,
 "model": model,
 "choices": [{
 "index": 0,
 "message": {"role": "assistant", "content": "ok"},
 "finish_reason": "stop"
 }],
 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
 })
}

fn sse_body(model: &str) -> String {
 format!(
 "data: {{\"id\":\"chatcmpl-sse\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"ok\"}},\"finish_reason\":null}}]}}\n\n\
 data: {{\"id\":\"chatcmpl-sse\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":1,\"total_tokens\":2}}}}\n\n\
 data: [DONE]\n\n"
 )
}

fn test_metrics() -> Arc<Metrics> {
 Arc::new(Metrics::new())
}

fn ledger_handle() -> ai_gateway::active_requests::ActiveRequestHandle {
 ActiveRequestRegistry::new().register(ActiveRequestInfo {
 trace_id: "free-tier-dispatch-trace".to_string(),
 requested_model: "test-group".to_string(),
 model_group: None,
 provider: None,
 model: None,
 attempt: 0,
 phase: ActivePhase::Pending,
 stall_reason: None,
 last_error: None,
 virtual_key_id: None,
 started_at_ms: 0,
 kind: RequestKind::Chat,
 origin: None,
 smart_routing_logged: false,
 failed_attempts: Vec::new(),
 attempt_rows_total: 0,
 rate_limit_wait_done: false,
 outcome_logged: false,
 breaker_skips_recorded: false,
 deprecation_skips_recorded: false,
 reasoning_relay: None,
 suppress_reasoning_content_relay: false,
 served_model: None,
 })
}

fn header_value<'r>(request: &'r wiremock::Request, name: &str) -> Option<&'r str> {
 request.headers.get(name).and_then(|v| v.to_str().ok())
}

// ─── Registry / manager fixtures ───────────────────────────────────────────

fn kilo_endpoints(server: &MockServer) -> KiloEndpoints {
 KiloEndpoints {
 registration_url: format!("{}/register", server.uri()),
 device_code_url: format!("{}/device_authorization", server.uri()),
 token_url: format!("{}/token", server.uri()),
 base_url: format!("{}/api/v1", server.uri()),
 }
}

/// Registry with an Authenticated Kilo session (unexpired access
/// token + refresh token on disk); the token endpoint is wiremock'd at
/// `token_server` for the 401-rescue exchange.
async fn kilo_registry(token_server: &MockServer, access_token: &str) -> Arc<FreeTierCredentialRegistry> {
 let store = FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo"));
 store
 .save(&KiloStoredCredentials {
 client_id: "cid-dispatch-test".to_string(),
 access_token: access_token.to_string(),
 refresh_token: "kilo-refresh-dispatch-1".to_string(),
 access_expires_at: now_plus(600),
 refresh_expires_at: now_plus(2_592_000),
 scope: "kilo-gateway:inference".to_string(),
 updated_at: now_plus(0),
 })
 .unwrap();
 let manager = Arc::new(KiloTokenManager::with_endpoints(
 store,
 reqwest::Client::new(),
 kilo_endpoints(token_server),
 ));
 manager.load_existing_session().await.unwrap();
 assert!(matches!(
 manager.session_state().await,
 KiloSessionState::Authenticated { .. }
 ));
 let registry = FreeTierCredentialRegistry::new();
 registry.register_kilo(manager);
 registry.register_usage_tracker(
 FreeTierPreset::Kilo,
 Arc::new(UsageTracker::new()),
 );
 Arc::new(registry)
}

/// Registry over a TRACKED OrcaRouter store path (key retention is
/// assertable after the revoked-key failover).
async fn orca_registry_at(
 store_path: std::path::PathBuf,
 api_key: &str,
) -> Arc<FreeTierCredentialRegistry> {
 let store = FreeTierCredentialStore::<OrcaRouterStoredCredentials>::new(store_path);
 store
 .save(&OrcaRouterStoredCredentials {
 api_key: api_key.to_string(),
 user_id: Some("user-dispatch-test".to_string()),
 scope: None,
 updated_at: now_plus(0),
 })
 .unwrap();
 let manager = Arc::new(OrcaRouterManager::new(
 store,
 DeviceGrantEndpointSet {
 device_code_url: "http://orca.invalid/device".to_string(),
 token_url: "http://orca.invalid/token".to_string(),
 client_id: "obey-api-router".to_string(),
 scope: String::new(),
 },
 reqwest::Client::new(),
 ));
 manager.load_existing_session().await.unwrap();
 assert_eq!(manager.session_state().await, OrcaSessionState::Authenticated);
 let registry = FreeTierCredentialRegistry::new();
 registry.register_orca_router(manager);
 registry.register_usage_tracker(
 FreeTierPreset::OrcaRouter,
 Arc::new(UsageTracker::new()),
 );
 Arc::new(registry)
}

/// Empty registry: no managers registered (the no-login case).
fn unauthenticated_registry() -> Arc<FreeTierCredentialRegistry> {
 Arc::new(FreeTierCredentialRegistry::new())
}

async fn mount_chat_ok(server: &MockServer, model: &str, expect: u64) {
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(200).set_body_json(completion_response(model)))
 .expect(expect)
 .mount(server)
 .await;
}

// ─── Buffered + streaming dispatch with a preset bearer ───────────────────

/// Buffered dispatch on an authenticated Kilo preset: the upstream
/// receives the preset Bearer (never the decoy api_key) and the
/// response is attributed to the preset provider.
#[tokio::test]
async fn buffered_dispatch_carries_preset_bearer() {
 let preset = MockServer::start().await;
 let token_server = MockServer::start().await;
 mount_chat_ok(&preset, "preset-model", 1).await;

 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "kilo", "http://fallback.invalid"))),
 test_metrics(),
 );
 router.set_free_tier_registry(kilo_registry(&token_server, "kilo-dispatch-bearer-1").await);

 let response = router
 .route_request(&chat_request(false), Some(ledger_handle()), ToolCompressionRestore::default(), false)
 .await
 .expect("preset dispatch succeeds");
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("preset"))
 );

 let requests = preset.received_requests().await.unwrap();
 assert_eq!(requests.len(), 1);
 let bearer = header_value(&requests[0], "authorization").expect("authorization header");
 assert_eq!(bearer, "Bearer kilo-dispatch-bearer-1", "preset bearer must be sent");
assert_ne!(
bearer, "Bearer decoy-configured-key",
"api_key must never be used for a device-oauth preset provider"
);
preset.verify().await;
}

/// R2 (Option B): a provider written exactly as the docs show —
/// `free_tier_preset: kilo` and NO `auth_method` — dispatches with the
/// preset bearer. The runtime seams key off the preset's auth kind,
/// never the `auth_method` literal (nothing materializes the derived
/// default), so the documented zero-config shape must not degrade to
/// an api_key send or an empty Authorization header.
#[tokio::test]
async fn buffered_dispatch_carries_preset_bearer_without_auth_method() {
let preset = MockServer::start().await;
let token_server = MockServer::start().await;
mount_chat_ok(&preset, "preset-model", 1).await;

let mut config = preset_config(&preset.uri(), "kilo", "http://fallback.invalid");
config.providers[0].auth_method = None; // the documented shape
let mut router = Router::new(Arc::new(RwLock::new(config)), test_metrics());
router.set_free_tier_registry(kilo_registry(&token_server, "kilo-dispatch-bearer-omitted").await);

let response = router
.route_request(&chat_request(false), Some(ledger_handle()), ToolCompressionRestore::default(), false)
.await
.expect("docs-shape preset dispatch succeeds");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("preset"))
);

let requests = preset.received_requests().await.unwrap();
assert_eq!(requests.len(), 1);
let bearer = header_value(&requests[0], "authorization").expect("authorization header");
assert_eq!(
bearer, "Bearer kilo-dispatch-bearer-omitted",
"omitted auth_method must still resolve the preset bearer at the seams"
);
assert_ne!(
bearer, "Bearer decoy-configured-key",
"api_key must never be used for a device-oauth preset provider"
);
preset.verify().await;
}

/// R2 (Option B), eligibility side: the same docs-shape provider with
/// NO login is skipped BEFORE dispatch (one `free_tier_auth_skip`
/// ledger row) and the fallback serves — the gate must not be fooled
/// by the missing `auth_method` literal into treating it as a plain
/// api-key provider.
#[tokio::test]
async fn unauthenticated_preset_without_auth_method_skips_and_fallback_serves() {
let preset = MockServer::start().await;
let fallback = MockServer::start().await;
mount_chat_ok(&fallback, "upstream-model", 1).await;

let mut config = preset_config(&preset.uri(), "kilo", &fallback.uri());
config.providers[0].auth_method = None; // the documented shape
let mut router = Router::new(Arc::new(RwLock::new(config)), test_metrics());
router.set_free_tier_registry(unauthenticated_registry());

let handle = ledger_handle();
let response = router
.route_request(&chat_request(false), Some(handle.clone()), ToolCompressionRestore::default(), false)
.await
.expect("fallback serves");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("fallback"))
);
assert_eq!(
preset.received_requests().await.unwrap().len(),
0,
"unauthenticated preset must be skipped before any upstream attempt"
);
let rows = handle.take_failed_attempts();
assert!(
rows.iter().any(|row| row.error_class.as_deref() == Some("free_tier_auth_skip")),
"the skip must land as a free_tier_auth_skip ledger row: {rows:?}"
);
fallback.verify().await;
}

/// Streaming client request rides the buffered dispatch (the preset
/// provider is a plain openai-compatible upstream, so pass-through may
/// apply) — either way the upstream Bearer is the preset credential.
#[tokio::test]
async fn streaming_dispatch_carries_preset_bearer() {
 let preset = MockServer::start().await;
 let token_server = MockServer::start().await;
 // Serve both wire shapes: SSE for a stream:true upstream request and
 // JSON for the buffered path's stream:false fallback.
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(
 ResponseTemplate::new(200)
 .insert_header("content-type", "text/event-stream")
 .set_body_string(sse_body("preset-model")),
 )
 .mount(&preset)
 .await;

 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "kilo", "http://fallback.invalid"))),
 test_metrics(),
 );
 router.set_free_tier_registry(kilo_registry(&token_server, "kilo-dispatch-bearer-2").await);

 let response = match router
 .route_request_streaming(&chat_request(true), Some(ledger_handle()), ToolCompressionRestore::default(), false)
 .await
 .expect("streaming dispatch succeeds")
 {
 StreamingResponse::Buffered(response) => response,
 StreamingResponse::PassThrough { .. } => {
 // Pass-through relay: the upstream request still carried the
 // preset bearer.
 let requests = preset.received_requests().await.unwrap();
 assert_eq!(requests.len(), 1);
 let bearer = header_value(&requests[0], "authorization").expect("authorization header");
 assert!(bearer == "Bearer kilo-dispatch-bearer-2", "preset bearer must reach the upstream");
 return;
 }
 };
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("preset"))
 );
 let requests = preset.received_requests().await.unwrap();
 assert_eq!(requests.len(), 1);
 let bearer = header_value(&requests[0], "authorization").expect("authorization header");
 assert!(bearer == "Bearer kilo-dispatch-bearer-2", "preset bearer must reach the upstream");
}

// ─── Eligibility skip: unauthenticated preset skipped, fallback serves ─────

/// A preset provider without a login is skipped BEFORE dispatch: one
/// `free_tier_auth_skip` ledger row, no upstream attempt, and the
/// fallback candidate serves the request.
#[tokio::test]
async fn unauthenticated_preset_skips_and_fallback_serves() {
 let preset = MockServer::start().await;
 let fallback = MockServer::start().await;
 mount_chat_ok(&fallback, "upstream-model", 1).await;

 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "kilo", &fallback.uri()))),
 test_metrics(),
 );
 router.set_free_tier_registry(unauthenticated_registry());

 let handle = ledger_handle();
 let response = router
 .route_request(&chat_request(false), Some(handle.clone()), ToolCompressionRestore::default(), false)
 .await
 .expect("fails over to the fallback provider");
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("fallback"))
 );

 let ledger = handle.take_failed_attempts();
 let skip = ledger
 .iter()
 .find(|a| a.error_class.as_deref() == Some("free_tier_auth_skip"))
 .expect("free_tier_auth_skip ledger row");
 assert_eq!(skip.provider, "preset");
 assert_eq!(skip.status_code, Some(401));
 assert!(
 !ledger
 .iter()
 .any(|a| a.provider == "preset" && a.error_class.as_deref() != Some("free_tier_auth_skip")),
 "ledger: {ledger:?}"
 );
 // Nothing was sent to the preset upstream — and crucially NOT with
 // the decoy api_key either (no fallback across auth methods).
 assert_eq!(preset.received_requests().await.unwrap().len(), 0);
 fallback.verify().await;
}

// ─── Kilo 401 rescue: one refresh + one re-dispatch ────────────────────────

/// First dispatch 401 → the rescue forces ONE refresh (single token
/// endpoint hit) and ONE re-dispatch with the fresh bearer, which
/// succeeds. Dispatch count = 2, token exchange count = 1.
#[tokio::test]
async fn kilo_401_rescues_once_with_refresh_and_succeeds() {
 let preset = MockServer::start().await;
 let token_server = MockServer::start().await;

 // First dispatch (stale bearer) 401; the re-dispatch (fresh bearer)
 // falls through to the success mock.
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(401).set_body_string("token revoked"))
 .up_to_n_times(1)
 .expect(1)
 .mount(&preset)
 .await;
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(200).set_body_json(completion_response("preset-model")))
 .expect(1)
 .mount(&preset)
 .await;
 // Forced-refresh exchange: exactly ONE hit minting the fresh bearer.
 Mock::given(method("POST"))
 .and(path("/token"))
 .respond_with(
 ResponseTemplate::new(200).set_body_json(serde_json::json!({
 "access_token": "kilo-dispatch-bearer-refreshed",
 "token_type": "Bearer",
 "expires_in": 600,
 "refresh_token": "kilo-refresh-dispatch-2",
 "refresh_expires_in": 2_592_000u64,
 "scope": "kilo-gateway:inference"
 })),
 )
 .expect(1)
 .mount(&token_server)
 .await;

 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "kilo", "http://fallback.invalid"))),
 test_metrics(),
 );
 router.set_free_tier_registry(kilo_registry(&token_server, "kilo-dispatch-bearer-stale").await);

 let response = router
 .route_request(&chat_request(false), Some(ledger_handle()), ToolCompressionRestore::default(), false)
 .await
 .expect("rescue re-dispatch succeeds");
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("preset"))
 );

 preset.verify().await;
 token_server.verify().await;
 assert_eq!(preset.received_requests().await.unwrap().len(), 2, "exactly one re-dispatch");
 // Count only real refresh exchanges — the same mock server also
 // receives the post-refresh readiness probe (GET {base_url}/models).
 let exchanges = token_server
 .received_requests()
 .await
 .unwrap()
 .iter()
 .filter(|r| r.method.as_str() == "POST" && r.url.path() == "/token")
 .count();
 assert_eq!(exchanges, 1, "exactly one refresh exchange");
 let requests = preset.received_requests().await.unwrap();
 assert_eq!(
 header_value(&requests[1], "authorization"),
 Some("Bearer kilo-dispatch-bearer-refreshed"),
 "re-dispatch must carry the refreshed bearer"
 );
}

// ─── OrcaRouter revoked key: no rescue, fail over, key retained ────────────

/// An upstream 401 on the non-refreshable OrcaRouter key gets NO
/// rescue: the router records a `free_tier_auth_revoked` row, flags
/// relogin (key still on disk), and the fallback candidate serves.
#[tokio::test]
async fn orca_revoked_key_fails_over_without_rescue() {
 let preset = MockServer::start().await;
 let fallback = MockServer::start().await;

 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(401).set_body_string("bad key"))
 .expect(1)
 .mount(&preset)
 .await;
 mount_chat_ok(&fallback, "upstream-model", 1).await;

 let store_path = unique_store_path("orca-revoked");
 // Build the registry over a TRACKED store path so key retention is
 // verifiable below.
 let registry = orca_registry_at(store_path.clone(), "sk-orca-revoked-test").await;

 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "orca-router", &fallback.uri()))),
 test_metrics(),
 );
 router.set_free_tier_registry(registry.clone());

 let handle = ledger_handle();
 let response = router
 .route_request(&chat_request(false), Some(handle.clone()), ToolCompressionRestore::default(), false)
 .await
 .expect("fails over to the fallback provider");
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("fallback"))
 );

 let ledger = handle.take_failed_attempts();
 let revoked = ledger
 .iter()
 .find(|a| a.error_class.as_deref() == Some("free_tier_auth_revoked"))
 .expect("free_tier_auth_revoked ledger row");
 assert_eq!(revoked.provider, "preset");
 // NO rescue: exactly one upstream hit on the preset provider.
 assert_eq!(preset.received_requests().await.unwrap().len(), 1, "no re-dispatch for a non-refreshable key");
 // Key RETAINED on disk (relogin, not logout) and dispatch gated off.
 assert!(
 std::path::Path::new(&store_path).exists(),
 "encrypted key must be retained for relogin"
 );
 assert_eq!(
 registry.session_state(FreeTierPreset::OrcaRouter).await,
 FreeTierSessionState::NeedsRelogin
 );
 assert!(registry.resolve_bearer(FreeTierPreset::OrcaRouter).await.is_none());
 fallback.verify().await;
}

// ─── Registry survives config hot-reload (startup lifetime) ────────────────

/// The registry attached at startup is the SAME Arc after a config
/// hot-reload — `apply_runtime_config_update` never rebuilds or clears
/// it (startup-lifetime invariant, same as `copilot_manager`).
#[tokio::test]
async fn registry_survives_config_reload() {
 let storage_dir = std::env::temp_dir().join(format!(
 "obey-gw-free-tier-{}",
 uuid::Uuid::new_v4().simple()
 ));
 std::fs::create_dir_all(&storage_dir).unwrap();

 let mut config = base_config();
 config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
 config.virtual_keys.database_path =
 storage_dir.join("keys.db").to_string_lossy().into_owned();
 config.providers.push(preset_provider(
 "preset",
 "http://preset.invalid".to_string(),
 "kilo",
 ));
 config.model_groups = vec![test_group(vec![test_model_named("preset", "preset-model", 1)])];

 let server =
 ai_gateway::gateway::GatewayServer::new(config, None).await.expect("gateway starts");
 let registry = server
 .state
 .free_tier_registry
 .clone()
 .expect("registry attached at startup (master key available in the suite process)");
 assert_eq!(
 registry.session_state(FreeTierPreset::Kilo).await,
 FreeTierSessionState::Unauthenticated,
 "fresh store: no login yet, manager present"
 );

 // Hot-reload with a modified config (retry bump proves the config
 // actually swapped, not a no-op rejection).
 let mut reloaded = base_config();
 reloaded.logging.database_path =
 storage_dir.join("logs.db").to_string_lossy().into_owned();
 reloaded.virtual_keys.database_path =
 storage_dir.join("keys.db").to_string_lossy().into_owned();
 reloaded.retry.max_retries_per_provider = 2;
 reloaded.providers.push(preset_provider(
 "preset",
 "http://preset.invalid".to_string(),
 "kilo",
 ));
 reloaded.model_groups =
 vec![test_group(vec![test_model_named("preset", "preset-model", 1)])];

 ai_gateway::gateway::apply_runtime_config_update(&server.state, reloaded)
 .await
 .expect("reload applies");

 // SAME Arc: pointer identity proves the registry was not rebuilt.
 assert!(
 Arc::ptr_eq(
 &registry,
 &server.state.free_tier_registry.clone().expect("registry still attached")
 ),
 "hot-reload must not rebuild the free-tier registry"
 );
 // Session state and bearer resolution still work through it.
 assert_eq!(
 registry.session_state(FreeTierPreset::Kilo).await,
 FreeTierSessionState::Unauthenticated
 );
 assert!(registry.resolve_bearer(FreeTierPreset::Kilo).await.is_none());

 let _ = std::fs::remove_dir_all(&storage_dir);
}

// ─── ADR 0002: one token per real upstream request on the preset path ─────

/// The preset bearer path (including the 401-rescue re-dispatch)
/// debits exactly one provider rate token per real upstream request.
#[tokio::test]
async fn preset_dispatch_debits_one_rate_token_per_upstream_request() {
 let preset = MockServer::start().await;
 let token_server = MockServer::start().await;

 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(401).set_body_string("token revoked"))
 .up_to_n_times(1)
 .expect(1)
 .mount(&preset)
 .await;
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(ResponseTemplate::new(200).set_body_json(completion_response("preset-model")))
 .expect(1)
 .mount(&preset)
 .await;
 Mock::given(method("POST"))
 .and(path("/token"))
 .respond_with(
 ResponseTemplate::new(200).set_body_json(serde_json::json!({
 "access_token": "kilo-dispatch-bearer-metered",
 "token_type": "Bearer",
 "expires_in": 600,
 "refresh_token": "kilo-refresh-dispatch-3",
 "refresh_expires_in": 2_592_000u64,
 "scope": "kilo-gateway:inference"
 })),
 )
 .expect(1)
 .mount(&token_server)
 .await;

 let mut config = preset_config(&preset.uri(), "kilo", "http://fallback.invalid");
 // 60/min refills 1 token/s: negligible drift over a sub-second case.
 config.providers[0].rate_limit_per_minute = 60;
 let mut router = Router::new(Arc::new(RwLock::new(config)), test_metrics());
 router.set_free_tier_registry(kilo_registry(&token_server, "kilo-dispatch-bearer-metered-stale").await);

 let before = router.get_rate_limiter("preset").await.get_tokens().await;
 let response = router
 .route_request(&chat_request(false), Some(ledger_handle()), ToolCompressionRestore::default(), false)
 .await
 .expect("rescued dispatch succeeds");
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("preset"))
 );

 let sent = preset.received_requests().await.unwrap().len();
 let consumed = before - router.get_rate_limiter("preset").await.get_tokens().await;
 assert_eq!(sent, 2, "one dispatch + one rescue re-dispatch");
 assert_eq!(
 consumed.round() as usize,
 sent,
 "tokens consumed ({consumed:.3}) must equal upstream requests ({sent})"
 );
 token_server.verify().await;
}

// ─── Wall-clock latency budgets for the free-tier login/dispatch path ──────
// (#[ignore] by default: run with `cargo test -p ai-gateway -- --ignored`)

/// Kilo registry over a TRACKED store path so the hot-path test can
/// assert the credential file's metadata is never touched by
/// `resolve_bearer`.
async fn kilo_registry_tracked(
 token_server: &MockServer,
 access_token: &str,
 store_path: std::path::PathBuf,
) -> Arc<FreeTierCredentialRegistry> {
 let store = FreeTierCredentialStore::<KiloStoredCredentials>::new(store_path);
 store
 .save(&KiloStoredCredentials {
 client_id: "cid-dispatch-test".to_string(),
 access_token: access_token.to_string(),
 refresh_token: "kilo-refresh-dispatch-1".to_string(),
 access_expires_at: now_plus(3600),
 refresh_expires_at: now_plus(2_592_000),
 scope: "kilo-gateway:inference".to_string(),
 updated_at: now_plus(0),
 })
 .unwrap();
 let manager = Arc::new(KiloTokenManager::with_endpoints(
 store,
 reqwest::Client::new(),
 kilo_endpoints(token_server),
 ));
 manager.load_existing_session().await.unwrap();
 assert!(matches!(
 manager.session_state().await,
 KiloSessionState::Authenticated { .. }
 ));
 let registry = FreeTierCredentialRegistry::new();
 registry.register_kilo(manager);
 registry.register_usage_tracker(
 FreeTierPreset::Kilo,
 Arc::new(UsageTracker::new()),
 );
 Arc::new(registry)
}

/// Login latency budget: `start_login` returns within
/// 5 s because only the DCR + device-code issuance is awaited — the
/// token poll runs in a spawned background task. The wiremock grant
/// endpoint answers immediately and the token endpoint stays
/// `authorization_pending`, so a passing run proves the caller was
/// never parked on the poll.
///
/// Margin: the client caps issuance itself at 5 s
/// (`DEVICE_CODE_REQUEST_TIMEOUT`); this asserts the manager-level
/// round-trip lands well inside that budget on a loaded machine.
#[tokio::test]
#[ignore = "wall-clock login budget: run with --ignored"]
async fn free_tier_login_initiation_completes_within_5s() {
 let server = MockServer::start().await;
 Mock::given(method("POST"))
 .and(path("/register"))
 .respond_with(
 ResponseTemplate::new(201)
 .set_body_json(serde_json::json!({ "client_id": "cid-perf-login" })),
 )
 .expect(1)
 .mount(&server)
 .await;
 Mock::given(method("POST"))
 .and(path("/device_authorization"))
 .respond_with(
 ResponseTemplate::new(200).set_body_json(serde_json::json!({
 "device_code": "dc-perf-login",
 "user_code": "KILO-PERF",
 "verification_uri": "https://kilo.ai/device",
 "expires_in": 900,
 "interval": 0
 })),
 )
 .expect(1)
 .mount(&server)
 .await;
 // Poll endpoint: pending forever — the background poll must never
 // gate the caller's return.
 Mock::given(method("POST"))
 .and(path("/token"))
 .respond_with(
 ResponseTemplate::new(200)
 .set_body_json(serde_json::json!({ "error": "authorization_pending" })),
 )
 .mount(&server)
 .await;

 let manager = Arc::new(KiloTokenManager::with_endpoints(
 FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("perf-login")),
 reqwest::Client::new(),
 kilo_endpoints(&server),
 ));
 let registry = FreeTierCredentialRegistry::new();
 registry.register_kilo(manager);
 registry.register_usage_tracker(FreeTierPreset::Kilo, Arc::new(UsageTracker::new()));

 let started = Instant::now();
 let outcome = registry
 .start_login(FreeTierPreset::Kilo)
 .await
 .expect("kilo manager is registered");
 let elapsed = started.elapsed(); assert!(
 matches!(outcome, Ok(FreeTierLoginStart::Started(_))),
 "a fresh login must start a device flow, got {outcome:?}"
 );
 // Budget 5 s; 4.5 s leaves margin for a loaded CI machine (the
 // issuance round-trip itself is loopback wiremock, i.e. milliseconds).
 assert!(
 elapsed < Duration::from_millis(4500),
 "login initiation must stay inside the 5 s budget, took {elapsed:?}"
 );
 server.verify().await;
 registry.cancel_login(FreeTierPreset::Kilo).await;
}

/// Dispatch hot-path budget: with an authenticated session
/// the dispatch path's bearer resolution is an in-memory cache read —
/// no disk I/O, no network. Asserted two ways:
/// 1. 100 sequential `resolve_bearer` calls complete in < 1 s
/// (in-memory scale; a disk read per call would still be fast on a
/// warm cache, so the metadata check below carries the real weight).
/// 2. The credential store file's last-write time is unchanged across
/// the calls (nothing rewrote or re-created it). Windows reliably
/// reflects writes in mtime; atime is deliberately not asserted
/// (NTFS last-access updates are disabled by default).
#[tokio::test]
#[ignore = "wall-clock hot-path budget: run with --ignored"]
async fn free_tier_dispatch_hot_path_is_in_memory() {
 let token_server = MockServer::start().await;
 let store_path = unique_store_path("perf-hot-path");
 let registry = kilo_registry_tracked(&token_server, "kilo-perf-hot-path-1", store_path.clone()).await;

 let mtime_before = std::fs::metadata(&store_path)
 .expect("store file exists")
 .modified()
 .expect("store mtime is available");

 const CALLS: usize = 100;
 let started = Instant::now();
 for _ in 0..CALLS {
 let bearer = registry.resolve_bearer(FreeTierPreset::Kilo).await;
 assert!(
 bearer.as_deref() == Some("kilo-perf-hot-path-1"),
 "every hot-path call must resolve the cached bearer"
 );
 }
 let elapsed = started.elapsed();

 let mtime_after = std::fs::metadata(&store_path)
 .expect("store file still exists")
 .modified()
 .expect("store mtime is available");
 assert_eq!(
 mtime_before, mtime_after,
 "hot path must not write the credential store"
 );
 // 100 calls in < 1 s is ~10 ms/call — ~4 orders of magnitude above
 // the actual in-memory read, so a loaded CI machine cannot flake it
 // while any per-call disk round-trip pattern would still show up in
 // the mtime check above.
 assert!(
 elapsed < Duration::from_secs(1),
 "100 in-memory bearer resolutions must stay below 1 s, took {elapsed:?}"
 );
}

/// Non-blocking budget: a hung `/models` fetch must never
/// block startup-equivalent reads or request dispatch.
///
/// `spawn_background_sync` runs an immediate `refresh_if_due`, which
/// awaits the (delayed) catalog fetch on its own task — the sync
/// handle itself stays responsive: `enabled_models()` is a lock-only
/// snapshot read that returns the empty pre-fetch catalog instantly,
/// and a oneshot dispatch through the router completes while the
/// fetch is still pending.
///
/// Budgets: `enabled_models` < 250 ms (real cost: a rwlock read), the
/// dispatch completes well inside the 3 s wiremock delay (asserted
/// < 2 s), and the catalog is still empty afterwards (the fetch has
/// not resolved yet).
#[tokio::test]
#[ignore = "wall-clock non-blocking sync budget: run with --ignored"]
async fn free_tier_catalog_sync_does_not_block_startup_or_dispatch() {
 let preset = MockServer::start().await;
 let token_server = MockServer::start().await;
 // The catalog endpoint hangs for 3 s — longer than this test's
 // dispatch budget, so the fetch is guaranteed still pending.
 let catalog_server = MockServer::start().await;
 Mock::given(method("GET"))
 .and(path("/api/v1/models"))
 .respond_with(
 ResponseTemplate::new(200)
 .set_delay(Duration::from_secs(3))
 .set_body_json(serde_json::json!({
 "data": [{ "id": "qwen/qwen3-32b:free" }]
 })),
 )
 .mount(&catalog_server)
 .await;
 mount_chat_ok(&preset, "preset-model", 1).await;

 let registry = kilo_registry(&token_server, "kilo-perf-catalog-1").await;
 let sync = Arc::new(FreeTierCatalogSync::with_registry(
 FreeTierPreset::Kilo,
 registry.clone(),
 reqwest::Client::new(),
 format!("{}/api/v1", catalog_server.uri()),
 "preset".to_string(),
 ));
 let bg = sync.spawn_background_sync();

 // Snapshot read while the fetch is pending: must return instantly.
 let started = Instant::now();
 let models = sync.enabled_models().await;
 let snapshot_elapsed = started.elapsed();
 assert!(models.is_empty(), "pre-fetch catalog must be empty");
 assert!(
 snapshot_elapsed < Duration::from_millis(250),
 "enabled_models must be a lock-only read, took {snapshot_elapsed:?}"
 );

 // Dispatch through the real router while the fetch is still pending.
 let mut router = Router::new(
 Arc::new(RwLock::new(preset_config(&preset.uri(), "kilo", "http://fallback.invalid"))),
 test_metrics(),
 );
 router.set_free_tier_registry(registry);
 let started = Instant::now();
 let response = router
 .route_request(&chat_request(false), Some(ledger_handle()), ToolCompressionRestore::default(), false)
 .await
 .expect("dispatch completes while the catalog fetch is pending");
 let dispatch_elapsed = started.elapsed();
 assert_eq!(
 response.extra.get("gateway_provider"),
 Some(&serde_json::json!("preset"))
 );
 assert!(
 dispatch_elapsed < Duration::from_secs(2),
 "dispatch must not wait on the pending catalog fetch, took {dispatch_elapsed:?}"
 );
 assert!(
 sync.enabled_models().await.is_empty(),
 "the delayed fetch must still be pending at this point"
 );
 preset.verify().await;

 bg.abort();
}
