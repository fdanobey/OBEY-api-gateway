//! Integration tests for free-tier quota classification and cooldown
//! integration (spec `oauth-free-tier-stacking`, task 9).
//!
//! Drives the REAL gateway router (`Router::route_request`) against
//! wiremock upstreams — the repo's no-port-binding oneshot pattern —
//! mirroring `free_tier_dispatch.rs`: a device-oauth preset provider
//! with an authenticated registry (per-test temp store dirs) first,
//! plain fallback second.
//!
//! Coverage:
//! - Kilo quota envelope (`rate_limit_exceeded` on HTTP 400) →
//! provider cooldown applied (Retry-After honored) and the next
//! candidate serves; no circuit-breaker failure recorded
//! - bare 429 on a preset → same cooldown + failover, quota state
//! recorded on the preset's usage tracker
//! - OrcaRouter prompt-cap envelope (`free_rate_limited` + prompt
//! reason) → immediate failover with NO cooldown (asserted via the
//! metrics cooldown store AND the limiter), breaker untouched
//! - bare 429 on an API-token preset (bazaarlink) → quota rejection
//! recorded on the preset's usage tracker and served by the admin
//! `/usage` endpoint (R6 part 3; token presets have tracker slots)
//!
//! No real network: every upstream is a wiremock server.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use ai_gateway::active_requests::{
ActivePhase, ActiveRequestInfo, ActiveRequestRegistry, RequestKind,
};
use ai_gateway::config::{Config, ModelGroup, Provider, ProviderModel};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::metrics::Metrics;
use ai_gateway::models::openai::{Message, OpenAIRequest};
use ai_gateway::oauth::free_tier::device_grant::DeviceGrantEndpointSet;
use ai_gateway::oauth::free_tier::kilo::{KiloEndpoints, KiloSessionState, KiloTokenManager};
use ai_gateway::oauth::free_tier::orca_router::{OrcaRouterManager, OrcaSessionState};
use ai_gateway::oauth::free_tier::presets::FreeTierPreset;
use ai_gateway::oauth::free_tier::registry::FreeTierCredentialRegistry;
use ai_gateway::oauth::free_tier::store::{
FreeTierCredentialStore, KiloStoredCredentials, OrcaRouterStoredCredentials,
};
use ai_gateway::oauth::usage_tracker::QuotaRejectionReason;
use ai_gateway::oauth::UsageTracker;
use ai_gateway::router::circuit_breaker::CircuitState;
use ai_gateway::router::router::{Router, ToolCompressionRestore};
use tokio::sync::RwLock;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

// ─── Shared helpers (free_tier_dispatch.rs harness pattern) ───────────────

fn unique_store_path(tag: &str) -> std::path::PathBuf {
static COUNTER: AtomicU64 = AtomicU64::new(0);
let n = COUNTER.fetch_add(1, Ordering::SeqCst);
let dir = tempfile::tempdir().expect("temp store dir").keep();
dir.join(format!("free_tier_quota_{tag}_{n}.enc"))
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
preset_config_with_retries(preset_base, preset, fallback_base, 0)
}

/// Same, with an explicit same-provider retry budget — the quota
/// tests use this to prove a preset quota rejection never retries the
/// same provider even when the transport budget would allow it.
fn preset_config_with_retries(
preset_base: &str,
preset: &str,
fallback_base: &str,
max_retries: u32,
) -> Config {
let mut config = base_config();
config.retry.max_retries_per_provider = max_retries;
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

fn chat_request() -> OpenAIRequest {
OpenAIRequest {
model: "test-group".to_string(),
messages: vec![Message {
role: "user".to_string(),
content: serde_json::json!("hello"),
extra: Default::default(),
}],
stream: false,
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

fn test_metrics() -> Arc<Metrics> {
Arc::new(Metrics::new())
}

fn ledger_handle() -> ai_gateway::active_requests::ActiveRequestHandle {
ActiveRequestRegistry::new().register(ActiveRequestInfo {
trace_id: "free-tier-quota-trace".to_string(),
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

fn kilo_endpoints(server: &MockServer) -> KiloEndpoints {
KiloEndpoints {
registration_url: format!("{}/register", server.uri()),
device_code_url: format!("{}/device_authorization", server.uri()),
token_url: format!("{}/token", server.uri()),
base_url: format!("{}/api/v1", server.uri()),
}
}

async fn mount_chat_ok(server: &MockServer, model: &str, expect: u64) {
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(200).set_body_json(completion_response(model)))
.expect(expect)
.mount(server)
.await;
}

// ─── Registry fixtures ─────────────────────────────────────────────────────

/// Registry with an Authenticated Kilo session and a usage tracker
/// the test keeps a handle on (quota state assertions).
async fn kilo_registry(
token_server: &MockServer,
access_token: &str,
tracker: Arc<UsageTracker>,
) -> Arc<FreeTierCredentialRegistry> {
let store = FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo"));
store
.save(&KiloStoredCredentials {
client_id: "cid-quota-test".to_string(),
access_token: access_token.to_string(),
refresh_token: "kilo-refresh-quota-1".to_string(),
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
registry.register_usage_tracker(FreeTierPreset::Kilo, tracker);
Arc::new(registry)
}

/// Registry over a TRACKED OrcaRouter store path with a usage tracker
/// handle (quota state assertions).
async fn orca_registry_at(
store_path: std::path::PathBuf,
api_key: &str,
tracker: Arc<UsageTracker>,
) -> Arc<FreeTierCredentialRegistry> {
let store = FreeTierCredentialStore::<OrcaRouterStoredCredentials>::new(store_path);
store
.save(&OrcaRouterStoredCredentials {
api_key: api_key.to_string(),
user_id: Some("user-quota-test".to_string()),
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
registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker);
Arc::new(registry)
}

// ─── Quota RateLimit: Kilo envelope → cooldown + failover ──────────────────

/// A Kilo quota envelope (`error_type: rate_limit_exceeded` on HTTP
/// 400) puts the preset provider into cooldown (Retry-After honored)
/// and fails over to the next candidate WITHOUT recording a
/// circuit-breaker failure; the last-known quota state lands on the
/// preset's usage tracker.
#[tokio::test]
async fn kilo_quota_envelope_cools_down_and_fails_over() {
let preset = MockServer::start().await;
let fallback = MockServer::start().await;
let token_server = MockServer::start().await;

Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(
ResponseTemplate::new(400)
.insert_header("retry-after", "7")
.set_body_string(r#"{"error_type": "rate_limit_exceeded"}"#),
)
.expect(1)
.mount(&preset)
.await;
mount_chat_ok(&fallback, "upstream-model", 1).await;

let tracker = Arc::new(UsageTracker::new());
let registry = kilo_registry(&token_server, "kilo-quota-bearer-1", tracker.clone()).await;

let metrics = test_metrics();
let mut router = Router::new(
Arc::new(RwLock::new(preset_config_with_retries(
&preset.uri(),
"kilo",
&fallback.uri(),
2,
))),
metrics.clone(),
);
router.set_free_tier_registry(registry);

let response = router
.route_request(&chat_request(), Some(ledger_handle()), ToolCompressionRestore::default(), false)
.await
.expect("fails over to the fallback provider");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("fallback"))
);

// Cooldown applied on the SAME store the 429 path uses.
let remaining = router
.get_rate_limiter("preset")
.await
.cooldown_remaining()
.await
.expect("preset must be cooled down after a quota rate limit");
assert!(
remaining <= Duration::from_secs(7) && remaining > Duration::from_secs(0),
"Retry-After 7s must bound the cooldown, got {remaining:?}"
);
assert!(
metrics.provider_cooldown_remaining_secs("preset").is_some(),
"metrics cooldown store must carry the quota cooldown"
);

// Breaker untouched by the quota class.
assert_eq!(
router.get_circuit_breaker("preset").await.get_state().await,
CircuitState::Closed,
"quota-class failures must not open the circuit breaker"
);

// Last-known quota state recorded on the preset's tracker.
let rejection = tracker.last_quota_rejection().await;
assert!(rejection.is_some(), "quota rejection must be recorded on the tracker");

// Req 7.1 with a real retry budget: exactly ONE request reached the
// preset — the quota RateLimit class must never retry the same
// provider, even at max_retries_per_provider = 2 (the wiremock
// `.expect(1)` above fails the test on a second request).
preset.verify().await;
fallback.verify().await;
}

// ─── Bare 429 on a preset: cooldown + tracker state ────────────────────────

/// A plain HTTP 429 (no envelope) on a preset provider keeps the
/// rate-limit-class handling: cooldown applied, next candidate
/// serves, quota state recorded with the rate_limit reason.
#[tokio::test]
async fn preset_429_cools_down_and_records_quota_state() {
let preset = MockServer::start().await;
let fallback = MockServer::start().await;
let token_server = MockServer::start().await;

Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(429).set_body_string("rate limited"))
.expect(1)
.mount(&preset)
.await;
mount_chat_ok(&fallback, "upstream-model", 1).await;

let tracker = Arc::new(UsageTracker::new());
let registry = kilo_registry(&token_server, "kilo-quota-bearer-2", tracker.clone()).await;

let mut router = Router::new(
Arc::new(RwLock::new(preset_config_with_retries(
&preset.uri(),
"kilo",
&fallback.uri(),
2,
))),
test_metrics(),
);
router.set_free_tier_registry(registry);

let response = router
.route_request(&chat_request(), Some(ledger_handle()), ToolCompressionRestore::default(), false)
.await
.expect("fails over to the fallback provider");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("fallback"))
);

assert!(
router
.get_rate_limiter("preset")
.await
.cooldown_remaining()
.await
.is_some(),
"preset must be cooled down after a bare 429"
);

let rejection = tracker
.last_quota_rejection()
.await
.expect("quota rejection recorded");
assert_eq!(rejection.reason, "rate_limit");
assert!(rejection.at_unix > 0);

// Req 7.1 with a real retry budget: the bare 429 (quota RateLimit
// class on a preset) must not retry the same provider — wiremock's
// `.expect(1)` fails on a second request at max_retries = 2.
preset.verify().await;
fallback.verify().await;
}

// ─── PromptCap: immediate failover, NO cooldown ────────────────────────────

/// An OrcaRouter prompt-cap envelope (`free_rate_limited` + prompt
/// reason) fails over immediately WITHOUT cooling the provider down
/// (request-specific limit) and WITHOUT a breaker failure; the
/// quota state is still recorded, with the prompt_cap reason.
#[tokio::test]
async fn orca_prompt_cap_fails_over_without_cooldown() {
let preset = MockServer::start().await;
let fallback = MockServer::start().await;

Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(
ResponseTemplate::new(400).set_body_string(
r#"{"error": {"code": "free_rate_limited", "metadata": {"reason": "prompt_too_long"}}}"#,
),
)
.expect(1)
.mount(&preset)
.await;
mount_chat_ok(&fallback, "upstream-model", 1).await;

let tracker = Arc::new(UsageTracker::new());
let registry = orca_registry_at(
unique_store_path("orca-prompt-cap"),
"sk-orca-prompt-cap-test",
tracker.clone(),
)
.await;

let metrics = test_metrics();
let mut router = Router::new(
Arc::new(RwLock::new(preset_config(&preset.uri(), "orca-router", &fallback.uri()))),
metrics.clone(),
);
router.set_free_tier_registry(registry);

let response = router
.route_request(&chat_request(), Some(ledger_handle()), ToolCompressionRestore::default(), false)
.await
.expect("fails over to the fallback provider");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("fallback"))
);

// NO cooldown: neither the limiter nor the metrics store.
assert!(
router
.get_rate_limiter("preset")
.await
.cooldown_remaining()
.await
.is_none(),
"prompt-cap must NOT cool the provider down"
);
assert_eq!(
metrics.provider_cooldown_remaining_secs("preset"),
None,
"prompt-cap must not write a metrics cooldown"
);

// Breaker untouched by the quota class.
assert_eq!(
router.get_circuit_breaker("preset").await.get_state().await,
CircuitState::Closed,
"prompt-cap must not open the circuit breaker"
);

// Quota state still recorded — with the prompt_cap reason.
let rejection = tracker
.last_quota_rejection()
.await
.expect("quota rejection recorded");
assert_eq!(rejection.reason, "prompt_cap");

preset.verify().await;
fallback.verify().await;
}

// ─── Token-preset quota recording (R6 part 3) ──────────────────────────────

/// BazaarLink provider: API-token auth (a configured key), free-tier
/// preset declared. No device-oauth gate applies to it.
fn token_preset_provider(name: &str, base_url: String, preset: &str) -> Provider {
let mut p = test_provider(name, base_url);
p.free_tier_preset = Some(preset.to_string());
p.resolved_api_key = Some("bazaarlink-static-token-1".to_string());
p
}

/// Config with a token-preset provider first, plain fallback second.
fn token_preset_config(preset_base: &str, preset: &str, fallback_base: &str) -> Config {
let mut config = base_config();
config.retry.max_retries_per_provider = 0;
crate::common::isolate_databases(&mut config);
config.providers = vec![
token_preset_provider("preset", preset_base.to_string(), preset),
test_provider("fallback", fallback_base.to_string()),
];
config.model_groups = vec![test_group(vec![
test_model_named("preset", "auto:free", 1),
test_model_named("fallback", "upstream-model", 2),
])];
config
}

/// R6 part 3 (Req 7.1/8.2/8.3): a bare 429 on an API-token preset
/// provider (bazaarlink) records a quota rejection on the preset's
/// usage tracker — exactly like the device-oauth presets — and the
/// admin `/usage` endpoint serves it. Before this fix token presets
/// had no tracker slot, so quota rejections were dropped and `/usage`
/// answered not-configured for a traffic-carrying provider.
#[tokio::test]
async fn token_preset_429_records_quota_rejection_and_usage_serves_it() {
let preset = MockServer::start().await;
let fallback = MockServer::start().await;

Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(
ResponseTemplate::new(429)
.insert_header("retry-after", "11")
.set_body_string("rate limited"),
)
.expect(1)
.mount(&preset)
.await;
mount_chat_ok(&fallback, "upstream-model", 1).await;

// Real gateway wiring: the registry carries tracker slots for the
// token presets (registered at startup) and the router is the one the
// admin router shares state with.
let gateway = GatewayServer::new(
token_preset_config(&preset.uri(), "bazaarlink", &fallback.uri()),
None,
)
.await
.expect("gateway starts");
let registry = gateway
.state
.free_tier_registry
.clone()
.expect("registry attached at startup (master key available in the suite process)");
let tracker = registry
.usage_tracker(FreeTierPreset::BazaarLink)
.expect("bazaarlink must have a tracker slot at startup wiring");

let mut router = Router::new(
Arc::new(RwLock::new(
gateway.state.config.read().await.clone(),
)),
gateway.state.metrics.clone(),
);
router.set_free_tier_registry(registry.clone());

let response = router
.route_request(&chat_request(), Some(ledger_handle()), ToolCompressionRestore::default(), false)
.await
.expect("fails over to the fallback provider");
assert_eq!(
response.extra.get("gateway_provider"),
Some(&serde_json::json!("fallback"))
);

// Quota rejection recorded on the TOKEN preset's tracker.
let rejection = tracker
.last_quota_rejection()
.await
.expect("token-preset quota rejection must be recorded");
assert_eq!(rejection.reason, "rate_limit");
assert!(rejection.at_unix > 0);
assert_eq!(
rejection.retry_after_secs,
Some(11),
"the upstream Retry-After must be forwarded"
);

// The admin usage endpoint serves it — never not-configured.
let app = gateway.build_router();
let resp = app
.oneshot(
axum::http::Request::get("/admin/free-tier/bazaarlink/usage")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(resp.status(), axum::http::StatusCode::OK);
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
.await
.unwrap();
let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
assert_eq!(json["preset"], "bazaarlink", "{json}");
assert_eq!(json["last_quota_rejection"]["reason"], "rate_limit", "{json}");
assert_eq!(json["last_quota_rejection"]["retry_after_secs"], 11, "{json}");

preset.verify().await;
fallback.verify().await;
}

// ─── Tracker epoch discipline ──────────────────────────────────────────────

/// `clear()` drops the recorded quota state with the rest of the
/// snapshot (logout path), per the tracker's epoch discipline.
#[tokio::test]
async fn tracker_clear_drops_quota_rejection_state() {
let tracker = UsageTracker::new();
assert!(tracker.last_quota_rejection().await.is_none());
tracker
.record_quota_rejection(QuotaRejectionReason::RateLimit, Some(60))
.await;
let rejection = tracker
.last_quota_rejection()
.await
.expect("recorded");
assert_eq!(rejection.reason, "rate_limit");
assert_eq!(rejection.retry_after_secs, Some(60));

tracker.clear().await;
assert!(
tracker.last_quota_rejection().await.is_none(),
"clear() must drop the quota rejection state"
);
}
