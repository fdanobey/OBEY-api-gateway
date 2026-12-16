//! Stream-param one-shot fallback independence (spec
//! `routing-failover-remediation`, F-08 / F-14 / F-32, task 7).
//!
//! The buffered dispatch loop asks the provider for an SSE stream and
//! reassembles it (ADR 0001). When the provider rejects the upstream
//! stream request, the gateway retries the same provider once with
//! plain `stream:false`. These tests pin:
//!
//! - the fallback fires even at `max_retries_per_provider: 0` (the
//! mechanism one-shot runs on a bounded allowance OUTSIDE the
//! transport retry bound);
//! - an unrelated 400 body does NOT trigger the fallback (token-bounded
//! matching, not substring);
//! - a stream-param 422 triggers the same one-shot fallback (extended
//! trigger statuses 400|404|422 for stream-param-shaped bodies).
//!
//! Harness follows the repo conventions: wiremock upstreams, the full
//! `GatewayServer` router exercised via `tower::ServiceExt::oneshot`
//! (no ports bound, no live server), and `common::isolate_databases`
//! for SQLite isolation.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;

use crate::common;

const FALLBACK_GROUP: &str = "stream-fallback-group";

/// An SSE body for a GLM-style turn: reasoning, content, finish_reason and
/// the `include_usage` frame — the shape the buffered dispatch reassembles
/// (mirrors router.rs's STREAMED_TURN_SSE fixture).
const STREAMED_TURN_SSE: &str = concat!(
": keep-alive\n\n",
"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_content\":\"thinking\"}}],\"usage\":null}\n\n",
"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}],\"usage\":null}\n\n",
"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
"data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"total_tokens\":120}}\n\n",
"data: [DONE]\n\n",
);

fn chat_request() -> Request<Body> {
Request::post("/v1/chat/completions")
.header("content-type", "application/json")
.body(Body::from(
serde_json::json!({
"model": FALLBACK_GROUP,
"messages": [{ "role": "user", "content": "stream fallback probe" }],
"stream": false
})
.to_string(),
))
.unwrap()
}

/// Single-provider scenario config with transport retries disabled, so
/// any surviving same-provider retry must come from the mechanism
/// one-shot allowance. Exact caching and routing stickiness are off so
/// repeated probes always traverse the wire.
fn zero_retry_config(provider_uri: &str) -> Config {
let mut config: Config = serde_json::from_value(serde_json::json!({
"server": { "host": "127.0.0.1", "port": 0 },
"providers": [{
"name": "p",
"type": "openai",
"base_url": provider_uri,
}],
"model_groups": [{
"name": FALLBACK_GROUP,
"models": [{ "provider": "p", "model": "upstream-model", "priority": 1 }],
}],
}))
.expect("stream-fallback scenario configuration should deserialize");
config.retry.max_retries_per_provider = 0;
config.exact_cache.enabled = false;
config.cache_aware_routing.stickiness_ttl_seconds = 0;
common::isolate_databases(&mut config);
config
}

async fn scenario_app(config: Config) -> axum::Router {
let server = GatewayServer::new(config, None).await.unwrap();
server.build_router()
}

/// Mount the rejection + healthy-SSE pair on one provider: the first
/// chat request answers `status` with `body`, every later one returns a
/// healthy SSE turn. Returns the parsed JSON bodies of every request
/// the mock received, in arrival order.
async fn mount_rejection_then_sse(server: &MockServer, status: u16, body: &str) {
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(ResponseTemplate::new(status).set_body_string(body.to_string()))
.up_to_n_times(1)
.mount(server)
.await;
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(
ResponseTemplate::new(200)
.insert_header("content-type", "text/event-stream")
.set_body_string(STREAMED_TURN_SSE),
)
.mount(server)
.await;
}

async fn received_chat_bodies(server: &MockServer) -> Vec<serde_json::Value> {
server
.received_requests()
.await
.unwrap()
.iter()
.map(|r| serde_json::from_slice(&r.body).unwrap())
.collect()
}

/// (a) `max_retries_per_provider: 0` + stream-param 400 — the one-shot
/// `stream:false` fallback still fires on the same provider: exactly two
/// upstream requests (stream:true probe, then stream:false retry), and
/// the client gets a 200 from the same provider.
#[tokio::test]
async fn stream_param_400_falls_back_to_stream_false_at_zero_retries() {
let mock = MockServer::start().await;
mount_rejection_then_sse(
&mock,
400,
r#"{"error":{"message":"Unsupported parameter: 'stream' is not permitted on this model. Extra inputs are not permitted for stream on this model","type":"invalid_request_error"}}"#,
)
.await;
let app = scenario_app(zero_retry_config(&mock.uri())).await;

let response = app.oneshot(chat_request()).await.unwrap();

assert_eq!(
response.status(),
StatusCode::OK,
"the one-shot stream:false fallback must rescue the request"
);
let bodies = received_chat_bodies(&mock).await;
assert_eq!(bodies.len(), 2, "probe + stream:false retry, got {bodies:?}");
assert_eq!(
bodies[0].get("stream"),
Some(&serde_json::json!(true)),
"the buffered dispatch probes with the upstream stream first"
);
assert_eq!(
bodies[1].get("stream"),
Some(&serde_json::json!(false)),
"the one-shot retry must ask for plain stream:false"
);
}

/// (b) An unrelated 400 body — no stream-param token — must NOT trigger
/// the stream:false fallback: the provider sees exactly one request and
/// the failure surfaces to the client (single-provider failures project
/// as the gateway's aggregated 502, per the failover layer's contract).
#[tokio::test]
async fn unrelated_400_does_not_trigger_stream_fallback() {
let mock = MockServer::start().await;
mount_rejection_then_sse(
&mock,
400,
r#"{"error":{"message":"Invalid value for max_tokens: must be a positive integer","type":"invalid_request_error"}}"#,
)
.await;
let app = scenario_app(zero_retry_config(&mock.uri())).await;

let response = app.oneshot(chat_request()).await.unwrap();

assert_eq!(
response.status(),
StatusCode::BAD_GATEWAY,
"an unrelated 400 must surface as a failed request, not trigger the stream fallback"
);
let bodies = received_chat_bodies(&mock).await;
assert_eq!(bodies.len(), 1, "no fallback request, got {bodies:?}");
assert_eq!(
bodies[0].get("stream"),
Some(&serde_json::json!(true)),
"the lone probe carried the upstream stream request"
);
}

/// (c) A stream-param 422 triggers the same one-shot fallback: the
/// trigger statuses are 400|404|422 whenever the body is stream-param
/// shaped, and the mechanism allowance covers `max_retries_per_provider: 0`.
#[tokio::test]
async fn stream_param_422_falls_back_to_stream_false() {
let mock = MockServer::start().await;
mount_rejection_then_sse(
&mock,
422,
r#"{"error":{"message":"stream is not supported by this deployment; resend without stream","type":"invalid_request_error"}}"#,
)
.await;
let app = scenario_app(zero_retry_config(&mock.uri())).await;

let response = app.oneshot(chat_request()).await.unwrap();

assert_eq!(
response.status(),
StatusCode::OK,
"a stream-param 422 must trigger the one-shot stream:false fallback"
);
let bodies = received_chat_bodies(&mock).await;
assert_eq!(bodies.len(), 2, "probe + stream:false retry, got {bodies:?}");
assert_eq!(bodies[1].get("stream"), Some(&serde_json::json!(false)));
}

/// (d) F-16 tightening: a 404 whose body merely MENTIONS "stream" without
/// any param-rejection cue must NOT trigger the stream:false fallback.
/// Only the pairing (stream cue + rejection cue) fires the resend.
#[tokio::test]
async fn stream_mention_without_rejection_cue_does_not_trigger_fallback() {
let mock = MockServer::start().await;
mount_rejection_then_sse(
&mock,
404,
r#"{"error":{"message":"The model gpt-4 was not found; see the stream field docs for details","type":"not_found_error"}}"#,
)
.await;
let app = scenario_app(zero_retry_config(&mock.uri())).await;

let response = app.oneshot(chat_request()).await.unwrap();

assert_eq!(
response.status(),
StatusCode::BAD_GATEWAY,
"a mere 'stream' mention without a rejection cue must not trigger the stream fallback"
);
let bodies = received_chat_bodies(&mock).await;
assert_eq!(
bodies.len(),
1,
"no fallback request for a rejection-cue-free body, got {bodies:?}"
);
}
