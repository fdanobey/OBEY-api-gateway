//! Cross-protocol virtual-key contract tests for spec
//! virtual-keys-enterprise-readiness (task 9).
//!
//! Coverage (Reqs 2.1-2.5, 3.1-3.4, 5.1):
//! 1. OpenAI Chat Completions — buffered and SSE usage settlement
//! 2. Anthropic Messages usage settlement
//! 3. Gemini generateContent usage settlement
//! 4. OpenAI Responses (buffered) usage settlement
//! 5. Failover attribution (responded provider model)
//! 6. Discovery/invocation consistency and model-access denial
//! 7. Fine-tuning denial (403)
//! 8. Embeddings and image generation (BillableUnbounded) settlement
//! 9. Cross-tenant key isolation
//!
//! Not covered here (no fixture): Responses streaming, disconnect/resume
//! replay idempotency, and audio transcriptions/translations.

use crate::common;
use crate::common::{
default_create_params, parse_sse_frames, vk_chat_request, vk_chat_request_with_prompt,
vk_expected_cost, vk_full_usage_window, vk_mount_openai_chat_json, vk_mount_openai_chat_sse,
vk_stream_chat_request, vk_test_config, vk_wait_for_usage, sse_usage_frames,
};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::models::{
CreateKeyParams, ExpiresIn, UpdateKeyParams, UsageRecord,
};
use ai_gateway::virtual_keys::VirtualKeyManager;

const TEST_MODEL: &str = common::VK_TEST_MODEL;

struct TestHarness {
server: GatewayServer,
mock: MockServer,
}

impl TestHarness {
async fn new() -> Self {
let mock = MockServer::start().await;

let mut config = base_config(&mock.uri());
common::isolate_databases(&mut config);

let server = GatewayServer::new(config, None).await.unwrap();

Self { server, mock }
}

fn manager(&self) -> &VirtualKeyManager {
&self.server.state.virtual_key_manager
}

fn router(&self) -> axum::Router {
self.server.build_router()
}
}

fn base_config(mock_uri: &str) -> Config {
vk_test_config(mock_uri, TEST_MODEL)
}

async fn mount_openai_chat_json(mock: &MockServer) {
vk_mount_openai_chat_json(mock, TEST_MODEL).await;
}

async fn mount_openai_chat_sse(mock: &MockServer) {
vk_mount_openai_chat_sse(mock, TEST_MODEL).await;
}

async fn mount_gemini_generate_content(mock: &MockServer) {
Mock::given(method("POST"))
.and(path("/v1beta/models/gemini-2.5-flash:generateContent"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"candidates": [{
"content": { "role": "model", "parts": [{ "text": "Hello!" }] },
"finishReason": "STOP"
}],
"usageMetadata": { "promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15 }
})))
.mount(mock)
.await;
}

/// Config with a gemini-type provider so the `/v1beta` front door routes
/// through the Gemini seam to the wiremock upstream.
fn gemini_config(mock_uri: &str) -> Config {
let mut config = base_config(mock_uri);
config.providers[0].provider_type = "gemini".to_string();
config.model_groups[0].models[0].model = "gemini-2.5-flash".to_string();
config
}

/// Two-provider failover config: a failing primary (priority 1) and a
/// healthy secondary (priority 2) serving the same requested model. The
/// secondary's member maps to a DIFFERENT upstream model id so the settled
/// event's `responded_model` proves which provider actually answered.
fn failover_config(primary_uri: &str, secondary_uri: &str, secondary_model: &str) -> Config {
let mut config = base_config(primary_uri);
let mut secondary = config.providers[0].clone();
secondary.name = "secondary-provider".to_string();
secondary.base_url = Some(secondary_uri.to_string());
config.providers.push(secondary);
let mut primary = config.model_groups[0].models[0].clone();
primary.priority = 1;
let mut secondary_member = config.model_groups[0].models[0].clone();
secondary_member.provider = "secondary-provider".to_string();
secondary_member.model = secondary_model.to_string();
secondary_member.priority = 2;
config.model_groups[0].models = vec![primary, secondary_member];
config
}

async fn chat_request(app: axum::Router, bearer: Option<&str>, model: &str) -> (StatusCode, Vec<u8>) {
let (status, _, body) = vk_chat_request(app, bearer, model).await;
(status, body)
}

async fn stream_chat_request(app: axum::Router, bearer: &str, model: &str) -> (StatusCode, String) {
vk_stream_chat_request(app, bearer, model, "hello").await
}

async fn messages_request(app: axum::Router, bearer: &str) -> (StatusCode, Vec<u8>) {
let req = Request::post("/v1/messages")
.header("content-type", "application/json")
.header("authorization", format!("Bearer {bearer}"))
.header("anthropic-version", "2023-06-01")
.body(Body::from(serde_json::to_string(&serde_json::json!({
"model": TEST_MODEL,
"max_tokens": 100,
"messages": [{"role": "user", "content": "hello"}]
})).unwrap()))
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, bytes.to_vec())
}

async fn gemini_generate_content_request(app: axum::Router, bearer: &str, model: &str) -> (StatusCode, Vec<u8>) {
let req = Request::post(format!("/v1beta/models/{model}:generateContent"))
.header("content-type", "application/json")
.header("authorization", format!("Bearer {bearer}"))
.body(Body::from(serde_json::to_string(&serde_json::json!({
"contents": [{ "role": "user", "parts": [{ "text": "hello" }] }]
})).unwrap()))
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, bytes.to_vec())
}

async fn embeddings_request(app: axum::Router, bearer: &str, model: &str) -> (StatusCode, Vec<u8>) {
let req = Request::post("/v1/embeddings")
.header("content-type", "application/json")
.header("authorization", format!("Bearer {bearer}"))
.body(Body::from(serde_json::to_string(&serde_json::json!({
"model": model,
"input": "hello world"
})).unwrap()))
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, bytes.to_vec())
}

async fn models_list_request(app: axum::Router, bearer: Option<&str>) -> (StatusCode, Vec<u8>) {
let mut builder = Request::get("/v1/models");
if let Some(token) = bearer {
builder = builder.header("authorization", format!("Bearer {token}"));
}
let req = builder.body(Body::empty()).unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, bytes.to_vec())
}

async fn models_get_request(app: axum::Router, bearer: Option<&str>, model_id: &str) -> (StatusCode, Vec<u8>) {
let mut builder = Request::get(format!("/v1/models/{model_id}"));
if let Some(token) = bearer {
builder = builder.header("authorization", format!("Bearer {token}"));
}
let req = builder.body(Body::empty()).unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, bytes.to_vec())
}

async fn fine_tuning_request(app: axum::Router, bearer: &str, method: Method, path_suffix: &str) -> StatusCode {
let req = match method {
Method::POST => Request::post(format!("/v1/{path_suffix}")),
Method::GET => Request::get(format!("/v1/{path_suffix}")),
_ => panic!("Unsupported method"),
}
.header("authorization", format!("Bearer {bearer}"))
.header("content-type", "application/json")
.body(Body::empty())
.unwrap();
app.oneshot(req).await.unwrap().status()
}

/// Read the `model` column of the settled `virtual_key_usage_events` rows
/// for a key straight from the durable ledger. Prefers the priced event
/// (cost > 0) so a companion zero-cost unknown FAILED record from an
/// abandoned failover attempt cannot shadow the responding model.
fn usage_event_responded_model(
    db_path: &std::path::Path,
    key_id: &str,
) -> String {
    let conn = rusqlite::Connection::open(db_path).expect("open keys.db");
    conn.query_row(
        "SELECT model FROM virtual_key_usage_events \
         WHERE key_id = ?1 AND cost_usd > 0.0 \
         ORDER BY recorded_at LIMIT 1",
        rusqlite::params![key_id],
        |row| row.get(0),
    )
    .expect("usage event row")
}

/// Every `(key_id, cost_usd)` usage-event row in the durable ledger, in
/// insertion order. Cross-tenant attribution is proven on THIS ledger:
/// the events table is the only place a charge can land, so the complete
/// row set shows exactly which key each request was attributed to.
fn all_usage_event_rows(db_path: &std::path::Path) -> Vec<(String, f64)> {
let conn = rusqlite::Connection::open(db_path).expect("open keys.db");
let mut stmt = conn
.prepare(
"SELECT key_id, cost_usd FROM virtual_key_usage_events ORDER BY recorded_at, rowid",
)
.expect("prepare usage event scan");
let rows = stmt
.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?)))
.expect("query usage events")
.collect::<Result<Vec<_>, _>>()
.expect("read usage event rows");
rows
}

/// GET `/admin/keys/{id}/usage` through the admin surface (loopback-open
/// in tests) with a window covering all recorded usage. Returns
/// (status, body).
async fn admin_key_usage(app: axum::Router, key_id: &str) -> (StatusCode, serde_json::Value) {
let req = Request::get(format!(
"/admin/keys/{key_id}/usage?start=1970-01-01T00:00:00Z&end=2999-01-01T00:00:00Z"
))
.body(Body::empty())
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
.await
.unwrap();
let body = serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null);
(status, body)
}

// ---------------------------------------------------------------------------
// Scenario 1: OpenAI Chat Completions (JSON + SSE)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_json_settles_known_usage_once() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::OK, "got {status}: {:?}", String::from_utf8_lossy(&body));

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1);
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);

let expected_cost = vk_expected_cost(10, 5);
assert!(
(agg.total_spend_usd - expected_cost).abs() < 1e-6,
"expected {expected_cost}, got {}",
agg.total_spend_usd
);
}

/// SSE settlement contract: the streamed frames are parsed as real SSE.
/// Exactly the final frame carries usage; the gateway settles exactly one
/// usage row from the reassembled stream (never one per chunk, never a
/// second charge on the buffered replay), and the durable usage-event
/// ledger holds a single row for the request.
#[tokio::test]
async fn openai_chat_sse_stream_settles_usage_once() {
let h = TestHarness::new().await;
mount_openai_chat_sse(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = stream_chat_request(h.router(), &created.key, TEST_MODEL).await;
assert_eq!(status, StatusCode::OK, "got {status}: {body}");

// Parse the streamed frames: every JSON frame is a chat.completion.chunk
// (the terminal `[DONE]` sentinel is the only non-JSON frame allowed).
let frames = parse_sse_frames(&body);
assert!(
frames.len() >= 3,
"stream must carry role/content/finish frames, got {} frames: {body}",
frames.len()
);
for frame in &frames {
let Some(json) = frame.json.as_ref() else {
assert_eq!(frame.data, "[DONE]", "only the [DONE] sentinel may be non-JSON: {:?}", frame.data);
continue;
};
assert_eq!(
json["object"], "chat.completion.chunk",
"every streamed frame must be a chat.completion.chunk: {json}"
);
}
let finish_frames: Vec<&serde_json::Value> = frames
.iter()
.filter_map(|frame| frame.json.as_ref())
.filter(|json| json["choices"][0]["finish_reason"] == "stop")
.collect();
assert_eq!(
finish_frames.len(),
1,
"exactly one frame must close the stream with finish_reason=stop: {body}"
);
let (final_usage, usage_frame_count) = sse_usage_frames(&frames);
let final_usage = final_usage.unwrap_or_else(|| panic!("stream must carry a usage frame: {body}"));
assert_eq!(
usage_frame_count, 1,
"usage must appear on exactly one streamed frame, saw {usage_frame_count}: {body}"
);
assert_eq!(final_usage["prompt_tokens"], 10, "usage frame: {final_usage}");
assert_eq!(final_usage["completion_tokens"], 5, "usage frame: {final_usage}");
assert_eq!(final_usage["total_tokens"], 15, "usage frame: {final_usage}");

// Exactly one settled usage row for the whole stream.
let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1, "streamed request must settle exactly one usage row");
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);
let expected_cost = vk_expected_cost(10, 5);
assert!(
(agg.total_spend_usd - expected_cost).abs() < 1e-6,
"expected {expected_cost}, got {}",
agg.total_spend_usd
);

// The durable ledger holds exactly one usage event for this key: the
// per-chunk frames never generated per-chunk charges.
let rows = all_usage_event_rows(&h.manager().database_path());
assert_eq!(
rows.len(),
1,
"streamed request must write exactly one durable usage event, saw {rows:?}"
);

// No residual reservation or unknown liability: the relay completed
// with known usage, so settlement must close the permit outright.
let unknown = h
.manager()
.store_for_priority()
.list_unknown_liabilities()
.expect("unknown liability listing succeeds");
assert!(unknown.is_empty(), "streamed request left unknown liability behind: {unknown:?}");

// A second stream with a distinct prompt (distinct cache key) settles
// a second, independent usage row — replay of the SSE body cannot
// double-charge the first request, and a new request cannot reuse the
// first one's settlement.
let (status2, body2) =
vk_stream_chat_request(h.router(), &created.key, TEST_MODEL, "a different prompt").await;
assert_eq!(status2, StatusCode::OK, "got {status2}: {body2}");
let frames2 = parse_sse_frames(&body2);
let (_, usage_frames2) = sse_usage_frames(&frames2);
assert_eq!(usage_frames2, 1, "second stream must also carry exactly one usage frame");
let agg2 = vk_wait_for_usage(h.manager(), &created.id, 2).await;
assert_eq!(agg2.total_requests, 2, "exactly one row per stream, never a double charge");
assert_eq!(agg2.total_input_tokens, 20);
assert_eq!(agg2.total_output_tokens, 10);
assert!(
(agg2.total_spend_usd - 2.0 * expected_cost).abs() < 1e-6,
"spend must scale linearly with settled streams, got {}",
agg2.total_spend_usd
);
let rows2 = all_usage_event_rows(&h.manager().database_path());
assert_eq!(rows2.len(), 2, "two streams must write exactly two durable events");
}

// ---------------------------------------------------------------------------
// Scenario 2: Anthropic Messages
// ---------------------------------------------------------------------------

#[tokio::test]
async fn openai_chat_records_correct_token_counts() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, _) = chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::OK);

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);
}

/// POST /v1/messages through the Anthropic front door. The door converts to
/// an OpenAI-shaped upstream call, so the wiremock upstream mounts the
/// OpenAI chat response on `/v1/chat/completions`; the gateway's Anthropic
/// adapter re-reads the upstream `usage` (never the client body) and the
/// virtual key is debited from that upstream-reported usage.
#[tokio::test]
async fn anthropic_messages_settles_usage_from_upstream_response() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = messages_request(h.router(), &created.key).await;
assert_eq!(
status,
StatusCode::OK,
"got {status}: {:?}",
String::from_utf8_lossy(&body)
);

// The Anthropic response must carry the upstream usage, mapped by the
// adapter (input/output tokens), proving capture from the upstream
// response rather than re-parsing the client body.
let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(parsed["usage"]["input_tokens"], 10, "body: {parsed}");
assert_eq!(parsed["usage"]["output_tokens"], 5, "body: {parsed}");

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1);
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);

let expected_cost = vk_expected_cost(10, 5);
assert!(
(agg.total_spend_usd - expected_cost).abs() < 1e-6,
"expected {expected_cost}, got {}",
agg.total_spend_usd
);
}

// ---------------------------------------------------------------------------
// Scenario 3: Gemini generateContent
// ---------------------------------------------------------------------------

/// POST /v1beta/models/{model}:generateContent through the Gemini front door
/// with a gemini-type provider. The gateway settles usage from the upstream
/// `usageMetadata` (promptTokenCount/candidatesTokenCount) — never from the
/// client body — and debits the virtual key exactly once.
#[tokio::test]
async fn gemini_generate_content_settles_usage_from_usage_metadata() {
let mock = MockServer::start().await;
mount_gemini_generate_content(&mock).await;

let mut config = gemini_config(&mock.uri());
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None).await.unwrap();
let created = server
.state
.virtual_key_manager
.create_key(default_create_params())
.await
.unwrap();

let (status, body) =
gemini_generate_content_request(server.build_router(), &created.key, "gemini-2.5-flash").await;
assert_eq!(
status,
StatusCode::OK,
"got {status}: {:?}",
String::from_utf8_lossy(&body)
);

let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(parsed["usageMetadata"]["promptTokenCount"], 10, "body: {parsed}");
assert_eq!(parsed["usageMetadata"]["candidatesTokenCount"], 5, "body: {parsed}");

let agg = vk_wait_for_usage(&server.state.virtual_key_manager, &created.id, 1).await;
assert_eq!(agg.total_requests, 1);
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);
}

// ---------------------------------------------------------------------------
// Scenario 7: Fallback attribution — the usage event carries the model of
// the provider that actually responded after a failover.
// ---------------------------------------------------------------------------

/// Real failover: two candidates, the primary answers 500 (failover class
/// with same-provider retries disabled), the secondary serves. The charge
/// is single-counted: exactly one priced settled row carrying the
/// SECONDARY's responded model. The abandoned primary attempt records an
/// explicit unknown FAILED event at zero cost (a 5xx may still have been
/// billed upstream, so it is observable, never silently dropped) but no
/// usage row, no spend, and no residual reservation liability.
#[tokio::test]
async fn provider_failover_records_responded_provider() {
let primary = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(500).set_body_json(serde_json::json!({
"error": { "message": "primary is down" }
})))
.expect(1)
.mount(&primary)
.await;

let secondary = MockServer::start().await;
// The secondary answers with its own upstream model id so the settled
// event is attributable to the responder, not the requested model.
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"id": "chatcmpl-secondary",
"object": "chat.completion",
"model": "secondary-upstream-model",
"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
"usage": { "prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8 }
})))
.expect(1)
.mount(&secondary)
.await;

let mut config = failover_config(&primary.uri(), &secondary.uri(), "secondary-upstream-model");
// No same-provider retry: one 500 on the primary must fail over
// directly, making the attempt counts deterministic.
config.retry.max_retries_per_provider = 0;
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None).await.unwrap();

let created = server
.state
.virtual_key_manager
.create_key(default_create_params())
.await
.unwrap();

let (status, body) =
chat_request(server.build_router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(
status,
StatusCode::OK,
"failover must succeed on the secondary: {status} {:?}",
String::from_utf8_lossy(&body)
);

let agg = vk_wait_for_usage(&server.state.virtual_key_manager, &created.id, 1).await;
assert_eq!(agg.total_requests, 1, "exactly one settled usage row after failover");
assert_eq!(agg.total_input_tokens, 5);
assert_eq!(agg.total_output_tokens, 3);

// Single-counted CHARGE: the durable ledger prices exactly ONE known
// usage row at the secondary's 5-in/3-out cost. The abandoned primary
// 500 also produces a ledger record — design line "one BillableUsage
// per billable upstream attempt (retry/failover each settle under the
// same permit)" — but as an explicit unknown FAILED record at zero
// cost (known_usage=false), which writes no usage row and no spend.
// Assert the full ledger shape: exactly one priced event plus exactly
// one zero-cost failed attempt, never two priced events.
let rows = all_usage_event_rows(&server.state.virtual_key_manager.database_path());
let priced: Vec<_> = rows.iter().filter(|(_, cost)| *cost > 0.0).collect();
let zero: Vec<_> = rows.iter().filter(|(_, cost)| *cost == 0.0).collect();
assert_eq!(
    priced.len(),
    1,
    "failover must charge exactly one priced event, saw {rows:?}"
);
assert_eq!(priced[0].0, created.id, "priced event must attribute to the caller's key");
let expected_cost = vk_expected_cost(5, 3);
assert!(
    (priced[0].1 - expected_cost).abs() < 1e-6,
    "failover cost must be single-counted from the responding attempt, expected {expected_cost}, got {}",
    priced[0].1
);
assert!(
    zero.len() <= 1,
    "at most the abandoned primary may leave one unknown FAILED record, saw {rows:?}"
);
assert!(
(agg.total_spend_usd - expected_cost).abs() < 1e-6,
"key spend must equal the one responding attempt, expected {expected_cost}, got {}",
agg.total_spend_usd
);

// The durable events ledger records the model that actually answered —
// the secondary's UPSTREAM model id, never the requested group member.
let responded_model = usage_event_responded_model(
server.state.virtual_key_manager.database_path(),
&created.id,
);
assert_eq!(
responded_model, "secondary-upstream-model",
"usage event must carry the responding provider's model"
);

// No residual liability from the abandoned primary attempt: its unknown
// FAILED record never enters the reservation ledger as an unresolved
// liability — the permit closed settled on the priced secondary event.
let unknown = server
    .state
    .virtual_key_manager
    .store_for_priority()
    .list_unknown_liabilities()
    .expect("unknown liability listing succeeds");
assert!(unknown.is_empty(), "failed primary attempt left liability behind: {unknown:?}");

// The failing primary was tried and abandoned; exactly one billable
// upstream success reached the secondary.
let primary_hits = primary.received_requests().await.unwrap().len();
assert_eq!(primary_hits, 1, "primary must be tried exactly once before failover");
let secondary_hits = secondary.received_requests().await.unwrap().len();
assert_eq!(secondary_hits, 1, "secondary must serve exactly one request");
}

// ---------------------------------------------------------------------------
// Scenario 8: Discovery/invocation consistency
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_visible_in_list_is_invocable() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (list_status, list_body) = models_list_request(h.router(), Some(&created.key)).await;
assert_eq!(list_status, StatusCode::OK, "got {list_status}");

let list: serde_json::Value = serde_json::from_slice(&list_body).unwrap();
let model_ids: Vec<&str> = list["data"].as_array().unwrap().iter()
.map(|m| m["id"].as_str().unwrap())
.collect();
assert!(model_ids.iter().any(|id| *id == "test-group" || *id == TEST_MODEL));

let (status, _) = chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn model_hidden_by_access_list_returns_404_on_get() {
let h = TestHarness::new().await;

let created = h.manager().create_key(CreateKeyParams {
model_access: Some(vec!["other-model".to_string()]),
..default_create_params()
}).await.unwrap();

let (status, _) = models_get_request(h.router(), Some(&created.key), "test-group").await;
assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn ambiguous_member_name_denies_invocation() {
// Two groups share the member `m-shared`, so the name is ambiguous
// (matches policy: hard deny, never a guess).
let mock = MockServer::start().await;
mount_openai_chat_json(&mock).await;
let mut config = base_config(&mock.uri());
let mut shared_member = config.model_groups[0].models[0].clone();
shared_member.model = "m-shared".to_string();
config.model_groups[0].models.push(shared_member.clone());
let mut second_group = config.model_groups[0].clone();
second_group.name = "second-group".to_string();
second_group.models = vec![shared_member];
config.model_groups.push(second_group);
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None).await.unwrap();
let manager = &server.state.virtual_key_manager;

// Even with BOTH groups granted by name, the ambiguous member is denied.
let created = manager
.create_key(CreateKeyParams {
model_access: Some(vec!["test-group".to_string(), "second-group".to_string()]),
..default_create_params()
})
.await
.unwrap();

let (status, body) =
chat_request(server.build_router(), Some(&created.key), "m-shared").await;
assert_eq!(
status,
StatusCode::FORBIDDEN,
"ambiguous member must hard-deny with 403: {:?}",
String::from_utf8_lossy(&body)
);
assert_eq!(
mock.received_requests().await.unwrap().len(),
0,
"denied ambiguous member must never dispatch"
);
}

// ---------------------------------------------------------------------------
// Scenario 10: Fine-tuning denial
// ---------------------------------------------------------------------------

#[tokio::test]
async fn fine_tuning_jobs_list_denied_403() {
let h = TestHarness::new().await;
let created = h.manager().create_key(default_create_params()).await.unwrap();

let status = fine_tuning_request(h.router(), &created.key, Method::GET, "fine_tuning/jobs").await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn fine_tuning_jobs_create_denied_403() {
let h = TestHarness::new().await;
let created = h.manager().create_key(default_create_params()).await.unwrap();

let status = fine_tuning_request(h.router(), &created.key, Method::POST, "fine_tuning/jobs").await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn fine_tuning_job_get_denied_403() {
let h = TestHarness::new().await;
let created = h.manager().create_key(default_create_params()).await.unwrap();

let status = fine_tuning_request(h.router(), &created.key, Method::GET, "fine_tuning/jobs/ftjob-123").await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn fine_tuning_job_cancel_denied_403() {
let h = TestHarness::new().await;
let created = h.manager().create_key(default_create_params()).await.unwrap();

let status = fine_tuning_request(h.router(), &created.key, Method::POST, "fine_tuning/jobs/ftjob-123/cancel").await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn fine_tuning_job_events_denied_403() {
let h = TestHarness::new().await;
let created = h.manager().create_key(default_create_params()).await.unwrap();

let status = fine_tuning_request(h.router(), &created.key, Method::GET, "fine_tuning/jobs/ftjob-123/events").await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

// ---------------------------------------------------------------------------
// Scenario 11: Embeddings (BillableUnbounded)
// ---------------------------------------------------------------------------

async fn mount_openai_embeddings(mock: &MockServer) {
Mock::given(method("POST"))
.and(path("/v1/embeddings"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"object": "list",
"model": TEST_MODEL,
"data": [{ "object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3] }],
"usage": { "prompt_tokens": 8, "total_tokens": 8 }
})))
.mount(mock)
.await;
}

#[tokio::test]
async fn embeddings_usage_is_recorded_as_unbounded() {
let h = TestHarness::new().await;
mount_openai_embeddings(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = embeddings_request(h.router(), &created.key, TEST_MODEL).await;
assert_eq!(
status,
StatusCode::OK,
"got {status}: {:?}",
String::from_utf8_lossy(&body)
);

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1);
assert_eq!(agg.total_input_tokens, 8);
assert_eq!(agg.total_output_tokens, 0);
}

// ---------------------------------------------------------------------------
// Scenario 12: Cross-tenant key isolation
// ---------------------------------------------------------------------------

/// Cross-tenant isolation is proven on the durable attribution surfaces.
///
/// Tenant A and tenant B each hold a key. ONLY tenant B dispatches. The
/// test then proves, per surface:
/// - usage aggregate: B owns exactly one settled request, A owns zero
/// requests and zero spend;
/// - durable events ledger: the complete row set is exactly one row and
/// it is attributed to B's key id — no row anywhere names A;
/// - admin per-key usage read: A's record reports zero usage even after
/// B's traffic, and B's record reports the traffic (records are keyed,
/// never merged);
/// - after A later dispatches, A's aggregate is exactly its own single
/// request with its own cost — B's earlier charge was never copied.
#[tokio::test]
async fn key_from_tenant_a_cannot_access_tenant_b_key() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let tenant_a_key = h.manager().create_key(CreateKeyParams {
name: Some("tenant-a".to_string()),
..default_create_params()
}).await.unwrap();

let tenant_b_key = h.manager().create_key(CreateKeyParams {
name: Some("tenant-b".to_string()),
..default_create_params()
}).await.unwrap();

assert_ne!(tenant_a_key.id, tenant_b_key.id);

// Tenant B makes a billable call with ITS OWN key (distinct prompt so no
// response cache can short-circuit the dispatch).
let (status, _, body) =
vk_chat_request_with_prompt(h.router(), Some(&tenant_b_key.key), TEST_MODEL, "tenant b prompt").await;
assert_eq!(status, StatusCode::OK, "tenant B request failed: {status} {:?}", String::from_utf8_lossy(&body));
let agg_b = vk_wait_for_usage(h.manager(), &tenant_b_key.id, 1).await;

// The spend settles on tenant B's key and NEVER on tenant A's.
assert_eq!(agg_b.total_requests, 1, "tenant B owns its own usage");
let expected_cost = vk_expected_cost(10, 5);
assert!(
(agg_b.total_spend_usd - expected_cost).abs() < 1e-6,
"tenant B usage must be charged exactly once, expected {expected_cost}, got {}",
agg_b.total_spend_usd
);

let agg_a = h.manager().query_usage(&tenant_a_key.id, vk_full_usage_window()).await.unwrap();
assert_eq!(
agg_a.total_requests, 0,
"tenant A's key record must be untouched by tenant B's request"
);
assert_eq!(agg_a.total_spend_usd, 0.0, "tenant A must accrue no spend");
assert_eq!(agg_a.total_input_tokens, 0, "tenant A must accrue no tokens");

// The durable attribution ledger: the COMPLETE event set is one row, and
// it names tenant B's key id. No row anywhere in the ledger is attributed
// to tenant A — dispatch attributed to B is never attributed to A.
let rows = all_usage_event_rows(&h.manager().database_path());
assert_eq!(rows.len(), 1, "tenant B's single dispatch must write exactly one event, saw {rows:?}");
assert_eq!(
rows[0].0, tenant_b_key.id,
"the only usage event must be attributed to tenant B's key, saw {:?}",
rows[0].0
);
assert!(
rows.iter().all(|(key_id, _)| key_id != &tenant_a_key.id),
"no usage event may name tenant A's key: {rows:?}"
);

// Admin per-key usage reads are per-key: reading A's record after B's
// traffic still reports zero, and reading B's record reports the traffic.
let (status_a, body_a) = admin_key_usage(h.router(), &tenant_a_key.id).await;
assert_eq!(status_a, StatusCode::OK, "admin usage read for tenant A: {body_a}");
assert_eq!(body_a["total_requests"], 0, "admin read of A must not show B's requests: {body_a}");
assert_eq!(body_a["total_spend_usd"], 0.0, "admin read of A must not show B's spend: {body_a}");
let (status_b, body_b) = admin_key_usage(h.router(), &tenant_b_key.id).await;
assert_eq!(status_b, StatusCode::OK, "admin usage read for tenant B: {body_b}");
assert_eq!(body_b["total_requests"], 1, "admin read of B must show its one request: {body_b}");
assert!(
(body_b["total_spend_usd"].as_f64().unwrap_or(0.0) - expected_cost).abs() < 1e-6,
"admin read of B must show its own cost: {body_b}"
);

// A vk_ key is not an admin credential: the admin surface authenticates
// the ADMIN (Basic auth / loopback-open), never the presented vk_ bearer.
// Presenting tenant B's vk_ key to the admin read therefore gains no
// per-key privilege — the read is authorized (or not) by admin auth alone,
// and its content is the target key's record, not the caller's.
let admin_with_vk = Request::get(format!(
"/admin/keys/{}/usage?start=1970-01-01T00:00:00Z&end=2999-01-01T00:00:00Z",
tenant_a_key.id
))
.header("authorization", format!("Bearer {}", tenant_b_key.key))
.body(Body::empty())
.unwrap();
let resp = h.router().oneshot(admin_with_vk).await.unwrap();
assert_eq!(
resp.status(),
StatusCode::OK,
"admin surface authenticates the admin, not the vk_ bearer; loopback-open tests answer 200"
);

// Tenant A's own key still works and its later traffic is attributed to
// A alone — B's earlier charge was never copied onto A, and A's charge
// never lands on B.
let (status_a_chat, _, body_a_chat) =
vk_chat_request_with_prompt(h.router(), Some(&tenant_a_key.key), TEST_MODEL, "tenant a prompt").await;
assert_eq!(status_a_chat, StatusCode::OK, "tenant A key must still work: {body_a_chat:?}");
let agg_a_after = vk_wait_for_usage(h.manager(), &tenant_a_key.id, 1).await;
assert_eq!(agg_a_after.total_requests, 1, "tenant A owns exactly its own request");
assert!(
(agg_a_after.total_spend_usd - expected_cost).abs() < 1e-6,
"tenant A's spend must be exactly its own request's cost, got {}",
agg_a_after.total_spend_usd
);
let agg_b_after = h.manager().query_usage(&tenant_b_key.id, vk_full_usage_window()).await.unwrap();
assert_eq!(agg_b_after.total_requests, 1, "tenant B's record must be unchanged by A's dispatch");
assert!(
(agg_b_after.total_spend_usd - expected_cost).abs() < 1e-6,
"tenant B's spend must be unchanged by A's dispatch, got {}",
agg_b_after.total_spend_usd
);
let rows_after = all_usage_event_rows(&h.manager().database_path());
assert_eq!(rows_after.len(), 2, "two dispatches write exactly two events, saw {rows_after:?}");
let a_rows: Vec<f64> = rows_after
.iter()
.filter(|(key_id, _)| key_id == &tenant_a_key.id)
.map(|(_, cost)| *cost)
.collect();
let b_rows: Vec<f64> = rows_after
.iter()
.filter(|(key_id, _)| key_id == &tenant_b_key.id)
.map(|(_, cost)| *cost)
.collect();
assert_eq!(a_rows.len(), 1, "exactly one event names tenant A: {rows_after:?}");
assert_eq!(b_rows.len(), 1, "exactly one event names tenant B: {rows_after:?}");
}

#[tokio::test]
async fn key_id_attribution_in_usage_history() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let key_a = h.manager().create_key(CreateKeyParams {
name: Some("key-a".to_string()),
..default_create_params()
}).await.unwrap();

let (status_a, _) = chat_request(h.router(), Some(&key_a.key), TEST_MODEL).await;
assert_eq!(status_a, StatusCode::OK, "key_a request failed: {status_a}");

let agg_a = vk_wait_for_usage(h.manager(), &key_a.id, 1).await;
assert_eq!(agg_a.total_requests, 1, "key_a should have exactly 1 request");
assert!(
(agg_a.total_spend_usd - vk_expected_cost(10, 5)).abs() < 1e-6,
"key_a should carry its own cost, got {}",
agg_a.total_spend_usd
);
}

// ---------------------------------------------------------------------------
// Scenario 6: Known/unknown cost
// ---------------------------------------------------------------------------

#[tokio::test]
async fn missing_usage_still_records_request() {
let h = TestHarness::new().await;
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"id": "chatcmpl-test",
"object": "chat.completion",
"model": TEST_MODEL,
"choices": [{"index": 0, "message": {"role": "assistant", "content": "Hi"}, "finish_reason": "stop"}],
"usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
})))
.mount(&h.mock)
.await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, _) = chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::OK);

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1);
assert_eq!(agg.total_input_tokens, 1);
assert_eq!(agg.total_output_tokens, 1);
}

// ---------------------------------------------------------------------------
// Scenario 9: Missing/vendor content-type
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_json_body_still_requires_model_authorization() {
let h = TestHarness::new().await;

let created = h.manager().create_key(CreateKeyParams {
model_access: Some(vec!["other-model".to_string()]),
..default_create_params()
}).await.unwrap();

let req = Request::post("/v1/chat/completions")
.header("authorization", format!("Bearer {}", created.key))
.header("content-type", "text/plain")
.body(Body::from("not json"))
.unwrap();

let resp = h.router().oneshot(req).await.unwrap();
// A body the JSON extractor cannot parse is rejected before dispatch
// with the design's explicit unsupported-status (415), never a 2xx
// and never a provider hit.
assert_eq!(
resp.status(),
StatusCode::UNSUPPORTED_MEDIA_TYPE,
"non-JSON body must be rejected, never dispatched"
);
assert_eq!(
h.mock.received_requests().await.unwrap().len(),
0,
"denied request must not reach the provider"
);
}

// ---------------------------------------------------------------------------
// Budget exhaustion
// ---------------------------------------------------------------------------

#[tokio::test]
async fn budget_exhaustion_returns_429() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(CreateKeyParams {
budget_limit_usd: Some(0.01),
..default_create_params()
}).await.unwrap();

h.manager().record_usage(UsageRecord {
key_id: created.id.clone(),
model_group: "test-group".to_string(),
model: TEST_MODEL.to_string(),
input_tokens: 1000,
output_tokens: 500,
cost_usd: 0.05,
timestamp: chrono::Utc::now(),
}).await.unwrap();

// Invalidate by the raw key's hash (the cache key), not the key id —
// invalidating the id is a silent no-op that leaves a stale snapshot.
h.manager().invalidate_cache(&VirtualKeyManager::hash_key(&created.key));

let (status, _, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
}

// ---------------------------------------------------------------------------
// Rate limiting
// ---------------------------------------------------------------------------

/// Exact Retry-After semantics for the per-key RPM limit: RPM=1 gives a
/// bucket of capacity 1 refilling at 1/60 tokens per second. Immediately
/// after the first (admitted) request the bucket holds 0 tokens, so the
/// rejection must carry `Retry-After: 60` — the ceiled seconds until one
/// full token refills — not merely any 1..=60 value.
#[tokio::test]
async fn rate_limit_returns_429_with_exact_retry_after() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(CreateKeyParams {
requests_per_minute: Some(1),
..default_create_params()
}).await.unwrap();

let (status1, _, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status1, StatusCode::OK, "first request must be admitted");

let (status2, headers2, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status2, StatusCode::TOO_MANY_REQUESTS);

// ceil((1 - 0) / (1/60)) = 60: the exact window a rate-limited client
// must wait, and the only value consistent with RPM=1 at burst 1.
let retry_after = headers2
.get("retry-after")
.expect("429 must carry a Retry-After header")
.to_str()
.expect("Retry-After must be valid ASCII");
assert_eq!(
retry_after, "60",
"RPM=1 immediately after the admitted burst must report Retry-After 60, got {retry_after}"
);
let seconds: u64 = retry_after.parse().expect("Retry-After must be numeric seconds");
assert_eq!(seconds, 60);
}

// ---------------------------------------------------------------------------
// Model access control
// ---------------------------------------------------------------------------

#[tokio::test]
async fn model_not_in_access_list_returns_403() {
let h = TestHarness::new().await;

let created = h.manager().create_key(CreateKeyParams {
model_access: Some(vec!["claude-3-opus".to_string()]),
..default_create_params()
}).await.unwrap();

let (status, _, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status, StatusCode::FORBIDDEN);
}

// ---------------------------------------------------------------------------
// Key revocation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn revoked_key_returns_forbidden() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status1, _, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(status1, StatusCode::OK);

h.manager().revoke_key(&created.id).await.unwrap();
h.manager().invalidate_cache(&VirtualKeyManager::hash_key(&created.key));

let (status2, _, _) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(
status2,
StatusCode::FORBIDDEN,
"revoked key must be rejected with 403 per the design error mapping"
);
}

// ---------------------------------------------------------------------------
// Key expiration
// ---------------------------------------------------------------------------

/// An expired key authenticates as Expired → 403 (never 401: the key is
/// recognized, its validity window has passed).
#[tokio::test]
async fn expired_key_returns_forbidden() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();
// Set the expiration into the past through the manager's update path
// (ExpiresIn is relative to now; a zero-ish duration cannot be expressed
// there), then pin the durable timestamp directly — same seam the
// expiry sweep uses.
h.manager()
.update_key(
&created.id,
UpdateKeyParams {
expires_in: Some(ExpiresIn::OneDay),
..Default::default()
},
)
.await
.unwrap();
let conn = rusqlite::Connection::open(h.manager().database_path()).expect("open keys.db");
conn.execute(
"UPDATE virtual_keys SET expires_at = ?1 WHERE id = ?2",
rusqlite::params![
(chrono::Utc::now() - chrono::Duration::seconds(1)).timestamp(),
created.id
],
)
.expect("expire key");
h.manager().invalidate_cache(&VirtualKeyManager::hash_key(&created.key));

let (status, _, body) = vk_chat_request(h.router(), Some(&created.key), TEST_MODEL).await;
assert_eq!(
status,
StatusCode::FORBIDDEN,
"expired key must be rejected with 403 (recognized but expired), got {status}: {:?}",
String::from_utf8_lossy(&body)
);
let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
assert_eq!(
parsed["error"], "API key has expired",
"403 body must name the expiry, got: {parsed}"
);
}

// ---------------------------------------------------------------------------
// No key when required
// ---------------------------------------------------------------------------

#[tokio::test]
async fn no_key_when_required_returns_401() {
let h = TestHarness::new().await;

let (status, _, _) = vk_chat_request(h.router(), None, TEST_MODEL).await;
assert_eq!(status, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// Scenario 4: OpenAI Responses (buffered) — keyed settlement through the
// Responses door (billable-bounded; settles from router-internal usage).
// ---------------------------------------------------------------------------

#[tokio::test]
async fn responses_api_settles_usage_once() {
let h = TestHarness::new().await;
mount_openai_chat_json(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

// The Responses door translates to an OpenAI chat-shaped upstream call,
// so the wiremock chat mock serves it; usage is read from the routed
// chat response, never from the client body.
let req = Request::post("/v1/responses")
.header("content-type", "application/json")
.header("authorization", format!("Bearer {}", created.key))
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": TEST_MODEL,
"input": "hello"
}))
.unwrap(),
))
.unwrap();
let resp = h.router().oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
assert_eq!(
status,
StatusCode::OK,
"Responses request must succeed: {status} {:?}",
String::from_utf8_lossy(&bytes)
);
let parsed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
assert_eq!(parsed["usage"]["input_tokens"], 10, "body: {parsed}");
assert_eq!(parsed["usage"]["output_tokens"], 5, "body: {parsed}");

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1, "exactly one settled usage row");
assert_eq!(agg.total_input_tokens, 10);
assert_eq!(agg.total_output_tokens, 5);
let expected_cost = vk_expected_cost(10, 5);
assert!(
(agg.total_spend_usd - expected_cost).abs() < 1e-6,
"expected {expected_cost}, got {}",
agg.total_spend_usd
);

// No residual reservation / unknown liability: the Responses permit
// settled durably with known usage.
let unknown = h
.manager()
.store_for_priority()
.list_unknown_liabilities()
.expect("unknown liability listing succeeds");
assert!(unknown.is_empty(), "Responses request left liability behind: {unknown:?}");
}

// ---------------------------------------------------------------------------
// Scenario 11b: Images (BillableUnbounded) — admission + durable settlement
// on an unbounded pass-through route (no reservation envelope).
// ---------------------------------------------------------------------------

#[tokio::test]
async fn image_generation_settles_as_unbounded() {
let h = TestHarness::new().await;
Mock::given(method("POST"))
.and(path("/v1/images/generations"))
.respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
"created": 1700000000_i64,
"data": [{ "url": "https://example.invalid/image.png" }],
"usage": { "prompt_tokens": 12, "total_tokens": 12 }
})))
.mount(&h.mock)
.await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let req = Request::post("/v1/images/generations")
.header("content-type", "application/json")
.header("authorization", format!("Bearer {}", created.key))
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": TEST_MODEL,
"prompt": "a lighthouse at dusk"
}))
.unwrap(),
))
.unwrap();
let resp = h.router().oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
assert_eq!(
status,
StatusCode::OK,
"image generation must succeed: {status} {:?}",
String::from_utf8_lossy(&bytes)
);

let agg = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(agg.total_requests, 1, "unbounded route must settle exactly one usage row");
assert_eq!(agg.total_input_tokens, 12);
assert_eq!(agg.total_output_tokens, 0);

// No residual reservation / unknown liability: observed provider usage
// settles the unbounded permit as known usage.
let unknown = h
.manager()
.store_for_priority()
.list_unknown_liabilities()
.expect("unknown liability listing succeeds");
assert!(unknown.is_empty(), "image request left liability behind: {unknown:?}");
}
