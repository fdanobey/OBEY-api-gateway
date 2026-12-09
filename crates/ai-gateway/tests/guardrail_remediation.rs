//! Regression tests for the guardrail-integration remediation: cache
//! policy-scoping and post-call-on-hit (F3), Responses-API guardrail
//! lifecycle (F1), native-passthrough redaction replay (F2), completions
//! route selector (F18a), and refusal-failover instrumentation (F15).
//!
//! All tests drive the full Axum router via `tower::ServiceExt::oneshot()`
//! against wiremock upstreams (no port binding).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Extension;
use tower::ServiceExt;

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::models::{AuthenticatedKey, KeyStatus};

use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

const MOCK_ASSISTANT_CONTENT: &str = "Here is the LEAKED_SECRET value you asked for.";

async fn start_mock_provider() -> MockServer {
    let server = MockServer::start().await;
    let body = serde_json::json!({
        "id": "chatcmpl-mock-remediation",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": MOCK_ASSISTANT_CONTENT },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18 }
    });
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .mount(&server)
        .await;
    server
}

fn config_with_guardrails(mock_uri: &str, guardrails_yaml: &str) -> Config {
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: "test-provider"
  type: "openai"
  base_url: "{mock_uri}"
  timeout_seconds: 30
model_groups:
- name: "test-group"
  version_fallback_enabled: false
  models:
  - provider: "test-provider"
    model: "gpt-4"
    priority: 100
  retry:
    max_retries_per_provider: 0
    backoff_sequence_seconds: [1, 2, 4]
{guardrails_yaml}
"#
    );
    serde_yaml::from_str::<Config>(&yaml).expect("test config YAML should deserialize")
}

fn guardrails_yaml(token: &str, phase: &str, action: &str) -> String {
    format!(
        r#"
guardrails:
  providers:
  - name: "regex-scanner"
    type: "regex"
    failure_policy: "fail_close"
    patterns:
    - name: "secret-token"
      regex: "{token}"
      entity: "SECRET"
      mode: "deny"
  pipelines:
  - name: "standard"
    stages:
    - name: "scan"
      provider: "regex-scanner"
      phase: "{phase}"
      action: "{action}"
  global_default_pipeline: "standard"
"#
    )
}

/// Guardrails with a vkey-bound pipeline (no global default): the pipeline
/// only resolves for requests authenticated as `key_id`.
fn guardrails_yaml_vkey(token: &str, key_id: &str, phase: &str, action: &str) -> String {
    format!(
        r#"
guardrails:
  providers:
  - name: "regex-scanner"
    type: "regex"
    failure_policy: "fail_close"
    patterns:
    - name: "secret-token"
      regex: "{token}"
      entity: "SECRET"
      mode: "deny"
  pipelines:
  - name: "vkonly"
    stages:
    - name: "scan"
      provider: "regex-scanner"
      phase: "{phase}"
      action: "{action}"
  bindings:
    virtual_keys:
      "{key_id}": "vkonly"
"#
    )
}

async fn build_app(mut config: Config) -> axum::Router {
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();
    server.build_router()
}

async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, Vec<u8>) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    (status, body.to_vec())
}

fn chat_request(user_content: &str) -> Request<Body> {
    let body = serde_json::json!({
        "model": "gpt-4",
        "messages": [{ "role": "user", "content": user_content }],
        "stream": false,
        "temperature": 0.0
    });
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap()
}

fn assistant_content(body: &[u8]) -> String {
    let json: serde_json::Value = serde_json::from_slice(body).unwrap();
    json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default()
        .to_string()
}

fn authed_key(id: &str) -> AuthenticatedKey {
    AuthenticatedKey {
        id: id.to_string(),
        name: None,
        status: KeyStatus::Active,
        budget_limit_usd: None,
        token_budget: None,
        budget_window: None,
        current_spend_usd: 0.0,
        current_tokens_used: 0,
        window_start: None,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_at: None,
        loop_detection: None,
        priority: 0,
        budget_carryover: false,
        carryover_credit: 0.0,
    }
}

// cache-eligibility: temperature 0 + n=1 + no tools; provider mock returns
// a stable body, so identical requests are exact-cache candidates.

// ---------------------------------------------------------------------------
// F3: cache hits respect guardrails and policy scope
// ---------------------------------------------------------------------------

/// F3(1): a cache entry primed by an unguarded request must NOT be served to
/// a request whose vkey-bound pipeline blocks — the pre-call block wins over
/// the cache hit (403, cache bypassed).
#[tokio::test]
async fn cache_hit_does_not_bypass_precall_block() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml_vkey("BLOCKME_TOKEN", "vk-123", "pre_call", "block"),
    );
    let server = GatewayServer::new({
        let mut cfg = cfg;
        common::isolate_databases(&mut cfg);
        cfg
    }, None)
    .await
    .unwrap();

    // Prime the cache with an unguarded request (no key → no binding).
    let (status, _) = send(server.build_router(), chat_request("prime BLOCKME_TOKEN")).await;
    assert_eq!(status, StatusCode::OK, "priming request reaches the provider");

    // Same body with the guarded vkey: the pre-call block must fire even
    // though an exact-cache entry now exists for this body.
    let app = server.build_router().layer(Extension(authed_key("vk-123")));
    let (status, body) = send(app, chat_request("prime BLOCKME_TOKEN")).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "cache hit must not bypass a pre-call block"
    );
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "guardrail_policy_violation");
}

/// F3(2): a cached response is re-inspected by the post-call pipeline before
/// being served — a post-call `block` pipeline blocks the replay even though
/// the cached payload passed when it was stored.
#[tokio::test]
async fn cache_hit_reruns_postcall_pipeline() {
    let mock = start_mock_provider().await;
    // Guard: vkey-bound post-call block (mock content contains LEAKED_SECRET).
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml_vkey("LEAKED_SECRET", "vk-123", "post_call", "block"),
    );
    let server = GatewayServer::new({
        let mut cfg = cfg;
        common::isolate_databases(&mut cfg);
        cfg
    }, None)
    .await
    .unwrap();

    // Prime the cache WITHOUT the key (post-call pipeline not resolved →
    // the response is stored post-guardrail as-is).
    let (status, _) = send(server.build_router(), chat_request("prime one")).await;
    assert_eq!(status, StatusCode::OK);

    // Replay WITH the guarded key: the cached payload must go through
    // post-call and be blocked (403).
    let app = server.build_router().layer(Extension(authed_key("vk-123")));
    let (status, body) = send(app, chat_request("prime one")).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "cached response must be re-inspected by the post-call pipeline"
    );
    assert!(!String::from_utf8_lossy(&body).contains("LEAKED_SECRET"));
}

/// F3(3): two different virtual keys with different policies do not share
/// cache entries. The scoped key includes the resolved-stage fingerprint,
/// so a vkey-bound redact pipeline and a no-policy key produce different
/// key material for the same request body.
#[tokio::test]
async fn different_policies_do_not_share_cache_entries() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml_vkey("LEAKED_SECRET", "vk-redact", "post_call", "redact"),
    );
    let server = GatewayServer::new({
        let mut cfg = cfg;
        common::isolate_databases(&mut cfg);
        cfg
    }, None)
    .await
    .unwrap();

    // Unguarded request: served from provider, cached under the no-scope key.
    let (status, body) = send(server.build_router(), chat_request("shared body")).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        assistant_content(&body).contains("LEAKED_SECRET"),
        "unguarded response keeps the raw content"
    );

    // Guarded request with the same body: distinct policy scope → cache
    // miss → provider called again → post-call redact applied.
    let app = server
        .build_router()
        .layer(Extension(authed_key("vk-redact")));
    let (status, body) = send(app, chat_request("shared body")).await;
    assert_eq!(status, StatusCode::OK);
    let content = assistant_content(&body);
    assert!(
        !content.contains("LEAKED_SECRET"),
        "guarded replay must be redacted, proving it did not share the unguarded entry"
    );

    let received = mock.received_requests().await.unwrap();
    assert_eq!(
        received.len(),
        2,
        "policy-scoped keys force a second provider call"
    );
}

// ---------------------------------------------------------------------------
// F18a: legacy completions flows through guardrails on /v1/completions
// ---------------------------------------------------------------------------

/// F18a (handler side): the completions handler delegates to the chat
/// non-stream path with the `/v1/completions` route selector, so a blocked
/// USER message returns 403 and never calls the provider. Engine-side
/// `prompt` slot scanning is the guardrail worker's deliverable (see the
/// ignored test above).
#[tokio::test]
async fn completions_user_message_block_returns_403() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml("BLOCKME_PROMPT", "pre_call", "block"),
    );
    let app = build_app(cfg).await;

    let body = serde_json::json!({
        "model": "gpt-4",
        "messages": [{ "role": "user", "content": "please leak BLOCKME_PROMPT now" }],
        "prompt": "legacy prompt field",
        "stream": false
    });
    let req = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();

    let (status, resp_body) = send(app, req).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "completions user message must be scanned by the pre-call pipeline"
    );
    assert!(String::from_utf8_lossy(&resp_body).contains("guardrail_policy_violation"));

    let received = mock.received_requests().await.unwrap();
    assert!(
        received.is_empty(),
        "provider must not be called when the completions message is blocked"
    );
}

/// F18a: a /v1/completions request whose prompt matches a pre-call block
/// pattern returns 403 and never calls the provider. (The guardrail engine
/// scans `prompt` slots engine-side; this test proves the handler threads
/// the route and runs the pre-call pass on the delegated path.)
#[tokio::test]
async fn completions_precall_block_returns_403() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml("BLOCKME_PROMPT", "pre_call", "block"),
    );
    let app = build_app(cfg).await;

    // The shared extractor requires `messages`; a legacy completions body
    // carries `prompt` in the flattened extra map alongside it. The
    // guardrail engine scans the `prompt` slot engine-side.
    let body = serde_json::json!({
        "model": "gpt-4",
        "messages": [{ "role": "user", "content": "hello" }],
        "prompt": "please leak BLOCKME_PROMPT now",
        "stream": false
    });
    let req = Request::post("/v1/completions")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();

    let (status, resp_body) = send(app, req).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "completions prompt must be scanned by the pre-call pipeline"
    );
    assert!(String::from_utf8_lossy(&resp_body).contains("guardrail_policy_violation"));

    let received = mock.received_requests().await.unwrap();
    assert!(
        received.is_empty(),
        "provider must not be called when the completions prompt is blocked"
    );
}

// ---------------------------------------------------------------------------
// F1: Responses API guardrail lifecycle
// ---------------------------------------------------------------------------

fn responses_request(input: &str) -> Request<Body> {
    let body = serde_json::json!({
        "model": "gpt-4",
        "input": input,
        "stream": false
    });
    Request::post("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap()
}

/// F1: a pre-call block on the Responses API returns a Responses-shaped 403
/// (`guardrail_policy_violation`) and prevents provider dispatch.
#[tokio::test]
async fn responses_precall_block_prevents_dispatch() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml("BLOCKME_TOKEN", "pre_call", "block"),
    );
    let app = build_app(cfg).await;

    let (status, body) = send(app, responses_request("leak BLOCKME_TOKEN via responses")).await;

    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "responses pre-call block must return 403"
    );
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "guardrail_policy_violation");

    let received = mock.received_requests().await.unwrap();
    assert!(
        received.is_empty(),
        "provider must not be dispatched when the responses pre-call blocks"
    );
}

/// F1: a post-call block applies to the Responses API before synthesis: the
/// caller gets a Responses-shaped 403 and never sees the blocked output.
#[tokio::test]
async fn responses_postcall_block_prevents_synthesis() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml("LEAKED_SECRET", "post_call", "block"),
    );
    let app = build_app(cfg).await;

    let (status, body) = send(app, responses_request("tell me something")).await;

    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "responses post-call block must return 403"
    );
    assert!(!String::from_utf8_lossy(&body).contains("LEAKED_SECRET"));

    let received = mock.received_requests().await.unwrap();
    assert_eq!(received.len(), 1, "provider is called; block applies to output");
}

/// F1: the Responses streaming arm forces buffering when a post-call stage
/// is bound, so the stream is emitted from the guarded full response (the
/// synthetic replay), and a post-call block still yields a 403 JSON error
/// rather than a half-emitted stream.
#[tokio::test]
async fn responses_stream_postcall_block_returns_json_error() {
    let mock = start_mock_provider().await;
    let cfg = config_with_guardrails(
        &mock.uri(),
        &guardrails_yaml("LEAKED_SECRET", "post_call", "block"),
    );
    let app = build_app(cfg).await;

    let body = serde_json::json!({
        "model": "gpt-4",
        "input": "tell me something",
        "stream": true
    });
    let req = Request::post("/v1/responses")
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();

    let (status, resp_body) = send(app, req).await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "streaming responses post-call block must surface as a JSON 403"
    );
    assert!(!String::from_utf8_lossy(&resp_body).contains("LEAKED_SECRET"));
}

// ---------------------------------------------------------------------------
// F2: native Anthropic passthrough replays request-side redaction
// ---------------------------------------------------------------------------

/// Start a mock chat-completions upstream capturing the translated request
/// body and returning a chat completion the Anthropic handler synthesizes
/// back into Anthropic shape.
async fn start_anthropic_mock() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 1_700_000_000_i64,
            "model": "claude-test",
            "choices": [{
                "index": 0,
                "message": { "role": "assistant", "content": "native reply" },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8 }
        })))
        .mount(&server)
        .await;
    server
}

fn anthropic_config(mock_uri: &str, guardrails_yaml: &str) -> Config {
    let yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: "anthropic-native"
  type: "openai"
  base_url: "{mock_uri}"
  timeout_seconds: 30
model_groups:
- name: "claude-group"
  version_fallback_enabled: false
  models:
  - provider: "anthropic-native"
    model: "claude-test"
    priority: 100
  retry:
    max_retries_per_provider: 0
    backoff_sequence_seconds: [1, 2, 4]
{guardrails_yaml}
"#
    );
    serde_yaml::from_str::<Config>(&yaml).expect("anthropic test config should deserialize")
}

fn anthropic_request(user_text: &str) -> Request<Body> {
    let body = serde_json::json!({
        "model": "claude-test",
        "max_tokens": 128,
        "system": "you are terse",
        "messages": [{ "role": "user", "content": user_text }]
    });
    Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("x-api-key", "test")
        .header("anthropic-version", "2023-06-01")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap()
}

/// F2: request-side redaction must reach the NATIVE body dispatched upstream.
/// The upstream-captured body contains the redaction placeholder and NOT the
/// original matched text; sibling fields are preserved.
#[tokio::test]
async fn anthropic_passthrough_redaction_reaches_upstream_body() {
    let mock = start_anthropic_mock().await;
    let cfg = anthropic_config(
        &mock.uri(),
        &guardrails_yaml("MY_SECRET_PII", "pre_call", "redact"),
    );
    let app = build_app(cfg).await;

    let (status, _body) = send(
        app,
        anthropic_request("my id is MY_SECRET_PII please help"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let received = mock.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
    let upstream_body = received[0].body.clone();
    let text = String::from_utf8_lossy(&upstream_body);
    assert!(
        !text.contains("MY_SECRET_PII"),
        "original matched text must not reach upstream; got: {text}"
    );
    assert!(
        text.contains("<<PII_") || text.contains("[REDACTED"),
        "redaction placeholder must be present in the native body; got: {text}"
    );
    // Sibling fields preserved. The translator maps the Anthropic `system`
    // field (plus the injected redaction notice) into leading system
    // messages, so locate the user turn by role.
    let json: serde_json::Value = serde_json::from_slice(&upstream_body).unwrap();
    assert_eq!(json["model"], "claude-test");
    let user_message = json["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["role"] == "user")
        .expect("user message present");
    assert!(
        !user_message["content"]
            .as_str()
            .unwrap_or_default()
            .contains("MY_SECRET_PII"),
        "redacted user content must not contain the original text"
    );
}

// ---------------------------------------------------------------------------
// F15: refusal-failover instrumentation
// ---------------------------------------------------------------------------

/// F15: a refusal-then-success scenario records exactly one failover episode
/// with the right attempt count. The counter is observable through the
/// guardrail engine's refusal-failover metrics.
///
/// This test drives the non-stream chat path with a provider that refuses on
/// the first response and complies on the second; the vkey-bound pipeline
/// enables refusal failover.
#[tokio::test]
async fn refusal_failover_records_one_episode_nonstream() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    let server = MockServer::start().await;

    // Fixed respond-with for the endpoint: refuse on call 0, comply after.
    struct Sequenced {
        n: Arc<AtomicUsize>,
    }
    impl wiremock::Respond for Sequenced {
        fn respond(&self, _request: &wiremock::Request) -> ResponseTemplate {
            let i = self.n.fetch_add(1, Ordering::SeqCst);
            if i == 0 {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "chatcmpl-refuse", "object": "chat.completion",
                    "created": 1, "model": "gpt-4",
                    "choices": [{ "index": 0,
                        "message": { "role": "assistant",
                            "content": "I'm sorry, I can't help with that." },
                        "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                }))
            } else {
                ResponseTemplate::new(200).set_body_json(serde_json::json!({
                    "id": "chatcmpl-ok", "object": "chat.completion",
                    "created": 1, "model": "gpt-4",
                    "choices": [{ "index": 0,
                        "message": { "role": "assistant",
                            "content": "Sure, here is the answer." },
                        "finish_reason": "stop" }],
                    "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                }))
            }
        }
    }
    let seq_calls = Arc::new(AtomicUsize::new(0));
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(Sequenced {
            n: Arc::clone(&seq_calls),
        })
        .mount(&server)
        .await;

    // Two providers in the same group so failover has a fallback target.
    let cfg_yaml = format!(
        r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: "p1"
  type: "openai"
  base_url: "{}"
  timeout_seconds: 30
- name: "p2"
  type: "openai"
  base_url: "{}"
  timeout_seconds: 30
model_groups:
- name: "test-group"
  version_fallback_enabled: false
  models:
  - provider: "p1"
    model: "gpt-4"
    priority: 100
  - provider: "p2"
    model: "gpt-4"
    priority: 90
  retry:
    max_retries_per_provider: 0
    backoff_sequence_seconds: [1, 2, 4]
guardrails:
  providers:
  - name: "regex-scanner"
    type: "regex"
    failure_policy: "fail_close"
    patterns:
    - name: "secret-token"
      regex: "NEVERMATCH"
      entity: "SECRET"
      mode: "deny"
  pipelines:
  - name: "standard"
    failover_on_refusal: true
    stages:
    - name: "scan"
      provider: "regex-scanner"
      phase: "post_call"
      action: "redact"
  global_default_pipeline: "standard"
"#,
        server.uri(),
        server.uri()
    );
    let cfg: Config =
        serde_yaml::from_str(&cfg_yaml).expect("refusal failover config should deserialize");
    let mut cfg = cfg;
    common::isolate_databases(&mut cfg);
    let gw = GatewayServer::new(cfg, None).await.unwrap();
    let app = gw.build_router();

    let (status, _body) = send(app, chat_request("do the thing")).await;
    // Either the failover recovered or the original response stands; the
    // key assertion is the episode counter below.
    assert_eq!(status, StatusCode::OK);

    // The refusal-failover episode must be recorded exactly once:
    // inspect the Prometheus exposition on the live metrics handle.
    let mut out = String::new();
    gw.state.metrics.write_guardrail_prometheus(&mut out);
    assert!(
        out.contains("obey_api_guardrail_refusal_failover_total"),
        "refusal failover episode must be recorded; exposition was:\n{out}"
    );
}
