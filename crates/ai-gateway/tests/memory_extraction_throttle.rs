//! Integration test for the `memory-extraction-per-namespace-throttle`
//! spec (Task 5): a large `memory.auto_extract_min_interval_seconds`
//! bounds automatic extraction to one provider call per caller namespace
//! per interval.
//!
//! Coverage map (spec `memory-extraction-per-namespace-throttle`):
//! * With `auto_extract_min_interval_seconds: 3600`, the first chat turn
//! of a namespace dispatches exactly one extraction request to the
//! pinned provider.
//! * A second chat turn of the SAME namespace inside the interval never
//! reaches the provider; the dropped job is counted in
//! `obey_memory_extraction_jobs_total{outcome="throttled"}` on the
//! `/metrics` scrape endpoint.
//!
//! The two turns carry different user messages so the second job is not
//! deduped (the dedupe key hashes namespace, new messages and response):
//! only the throttle can drop it.
//!
//! Conventions follow `memory_remediation.rs`: the full Axum router is
//! driven through `tower::ServiceExt::oneshot()` (no port binding), a
//! loopback wiremock server plays the upstream provider, and
//! `common::isolate_databases` keeps parallel tests on separate SQLite
//! files.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{Config, EnforcementMode, PrometheusConfig};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::memory::MemoryConfig;
use ai_gateway::virtual_keys::models::{CreateKeyParams, CreateKeyResponse};

use crate::common;

/// Gateway plus its router and the temp dir holding the memory database.
/// `server` is declared first so its SQLite handles close before the temp
/// dir is removed; `dir` is kept alive for the same reason and read by
/// `memory_db_path` when a test needs to inspect the database.
struct Fixture {
    server: GatewayServer,
    app: axum::Router,
    dir: tempfile::TempDir,
}

impl Fixture {
    fn memory_db_path(&self) -> std::path::PathBuf {
        self.dir.path().join("memory.db")
    }
}

/// Upstream that answers every chat completion with a fixed reply. The
/// same mock serves client turns and internal extraction calls; the two
/// are told apart by the extraction system prompt in the request body.
async fn chat_upstream() -> MockServer {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(200).set_body_json(json!({
"id": "chatcmpl-throttle",
"object": "chat.completion",
"created": 1_700_000_000_i64,
"model": "gpt-4.1-nano",
"choices": [{
"index": 0,
"message": {"role": "assistant", "content": "Noted."},
"finish_reason": "stop"
}],
"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
})))
.mount(&server)
.await;
server
}

/// Gateway with memory enabled, automatic extraction pinned at the
/// wiremock provider, `auto_extract_min_turns: 1` (the first turn
/// qualifies) and a one-hour per-namespace minimum interval. Prometheus
/// is enabled so `/metrics` can be scraped; virtual keys are required so
/// both turns share one keyed namespace.
async fn throttled_gateway(upstream: &MockServer) -> Fixture {
let dir = tempfile::tempdir().expect("temp dir");
let upstream_uri = upstream.uri();
let mut config: Config = common::budget_test_config(None, None);
// Full-config validation (run by every save path) rejects port 0.
config.server.port = 8080;
config.memory = Some(MemoryConfig {
enabled: true,
database_path: dir.path().join("memory.db").to_string_lossy().into_owned(),
auto_extract_enabled: true,
auto_extract_provider: "budget-provider".to_owned(),
auto_extract_model: "gpt-4.1-nano".to_owned(),
auto_extract_min_turns: 1,
auto_extract_min_interval_seconds: 3_600,
..MemoryConfig::default()
});
config.providers[0].base_url = Some(upstream_uri);
// The exact-match cache is looked up before memory runs; disable it so
// no earlier turn can answer a later one from the cache.
config.exact_cache.enabled = false;
config.retry.max_retries_per_provider = 0;
config.retry.backoff_sequence_seconds = vec![1];
config.virtual_keys.enforcement = EnforcementMode::Required;
config.prometheus = Some(PrometheusConfig {
enabled: true,
path: "/metrics".to_string(),
});
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None)
.await
.expect("gateway starts");
let app = server.build_router();
Fixture { server, app, dir }
}

async fn create_key(fixture: &Fixture) -> CreateKeyResponse {
fixture
.server
.state
.virtual_key_manager
.create_key(CreateKeyParams {
name: None,
budget_limit_usd: None,
token_budget: None,
budget_window: None,
requests_per_minute: None,
tokens_per_minute: None,
max_output_tokens: None,
model_access: None,
expires_in: None,
loop_detection: None,
priority: None,
budget_carryover: None,
})
.await
.expect("virtual key created")
}

fn bearer(key: &CreateKeyResponse) -> String {
format!("Bearer {}", key.key)
}

/// One non-streaming `budget-group` turn authenticated as `auth`.
fn chat_turn(auth: &str, content: &str) -> Request<Body> {
Request::post("/v1/chat/completions")
.header("content-type", "application/json")
.header("authorization", auth)
.body(Body::from(
json!({
"model": "budget-group",
"messages": [{"role": "user", "content": content}]
})
.to_string(),
))
.unwrap()
}

async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
let response = app.clone().oneshot(request).await.unwrap();
let status = response.status();
let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
.await
.unwrap();
let body = if bytes.is_empty() {
Value::Null
} else {
serde_json::from_slice(&bytes).unwrap_or(Value::String(
String::from_utf8_lossy(&bytes).into_owned(),
))
};
(status, body)
}

/// Extraction requests the upstream received, told apart from client
/// turns by the extraction system prompt.
async fn extraction_calls(upstream: &MockServer) -> usize {
upstream
.received_requests()
.await
.unwrap()
.iter()
.filter(|request| {
String::from_utf8_lossy(&request.body).contains("memory extraction assistant")
})
.count()
}

/// Poll until exactly `expected` extraction requests reached the mock,
/// so the queue is drained before the next turn is sent.
async fn wait_for_extraction_calls(upstream: &MockServer, expected: usize) {
let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
loop {
let calls = extraction_calls(upstream).await;
if calls == expected {
return;
}
assert!(
tokio::time::Instant::now() < deadline,
"extraction calls never reached {expected} (saw {calls})"
);
tokio::time::sleep(std::time::Duration::from_millis(25)).await;
}
}

/// Hold for a bounded window and fail as soon as the extraction count
/// deviates from `expected`: a throttled second job must never dispatch.
async fn assert_extraction_calls_stay(upstream: &MockServer, expected: usize) {
let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(2_500);
while tokio::time::Instant::now() < deadline {
let calls = extraction_calls(upstream).await;
assert_eq!(
calls, expected,
"a throttled extraction job still dispatched a provider request"
);
tokio::time::sleep(std::time::Duration::from_millis(100)).await;
}
}

async fn metrics_text(app: &axum::Router) -> String {
let (status, body) = send(
app,
Request::get("/metrics").body(Body::empty()).unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "{body}");
match body {
Value::String(text) => text,
other => panic!("/metrics did not return text: {other}"),
}
}

/// Value of one labeled `obey_memory_extraction_jobs_total` counter.
fn job_total(metrics: &str, outcome: &str) -> u64 {
let prefix = format!("obey_memory_extraction_jobs_total{{outcome=\"{outcome}\"}} ");
metrics
.lines()
.find_map(|line| line.strip_prefix(&prefix))
.and_then(|value| value.trim().parse().ok())
.unwrap_or_else(|| panic!("no {outcome} counter in metrics output"))
}

#[tokio::test]
async fn throttle_bounds_provider_extraction_calls_per_namespace() {
let upstream = chat_upstream().await;
let fixture = throttled_gateway(&upstream).await;
let auth = bearer(&create_key(&fixture).await);

// Turn 1 qualifies for extraction (min_turns 1) and dispatches exactly
// one provider call for the key's namespace.
let (status, body) = send(
&fixture.app,
chat_turn(
&auth,
"We deploy the billing service on Thursdays before the weekend freeze.",
),
)
.await;
assert_eq!(status, StatusCode::OK, "{body}");
wait_for_extraction_calls(&upstream, 1).await;

// Turn 2 of the SAME namespace (same key): different user text, so the
// job is not a duplicate and only the per-namespace interval can drop
// it.
let (status, body) = send(
&fixture.app,
chat_turn(
&auth,
"The staging database rotates its credentials every night at midnight.",
),
)
.await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_extraction_calls_stay(&upstream, 1).await;

// The dropped job is counted and observable on the /metrics scrape.
    let metrics = metrics_text(&fixture.app).await;
    assert_eq!(job_total(&metrics, "queued"), 1, "{metrics}");
    assert_eq!(job_total(&metrics, "completed"), 1, "{metrics}");
    assert_eq!(
        job_total(&metrics, "throttled"),
        1,
        "expected exactly one throttled extraction job, got:\n{metrics}"
    );
    assert_eq!(job_total(&metrics, "duplicate"), 0, "{metrics}");
    assert!(
        fixture.memory_db_path().exists(),
        "the memory database lives in the fixture's temp dir"
    );
}
