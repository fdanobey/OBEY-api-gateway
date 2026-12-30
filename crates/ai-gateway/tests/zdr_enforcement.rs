//! Integration tests for fail-closed zero-data-retention enforcement
//! (spec `fail-closed-zdr-enforcement`, Tasks 9 + 10).
//!
//! Drives the full Axum router via `tower::ServiceExt::oneshot()` (no port
//! binding) with wiremock upstreams and `common::isolate_databases`:
//! * `X-Obey-ZDR: true` routes only to attested providers (higher-priority
//!   unattested candidates are policy-excluded), and served responses carry
//!   `X-Obey-ZDR-Enforced: true`.
//! * Fail-closed rejections: no attested candidate → 422 `zdr_unsatisfiable`;
//! attested-but-gated → 503 (open breaker / deprecation hold / saturated
//! slots) / 429 (cooldown); malformed header → 400 naming the header
//! without echoing the value.
//! * ZDR requests bypass the response cache entirely (no read, no write).
//! * Per-door native error envelopes (Anthropic, Gemini, Responses). A
//! streaming request rejected before the head commits gets the door-native
//! 422 JSON envelope — SSE error frames remain only for mid-stream failures.
//! * Request-log outcome rows record `zdr_enforced` and the
//!   `zdr_unsatisfiable` error class; flag propagation through the refusal
//!   re-dispatch and structured-output corrective-retry paths.

use crate::common;

use std::time::Duration;

use ai_gateway::config::{Config, EnforcementMode, StreamingConfig};
use ai_gateway::gateway::GatewayServer;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const GROUP: &str = "zdr-group";

fn completion_body(content: &str) -> Value {
    json!({
        "id": "chatcmpl-zdr-test",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": content },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// Mock OpenAI-compatible upstream on `/v1/chat/completions`.
async fn chat_upstream(content: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_body(content)))
        .mount(&server)
        .await;
    server
}

/// One model group whose members are `(provider_name, base_url, attested)`
/// in priority order (first entry = highest priority).
fn zdr_config(providers: &[(&str, String, bool)]) -> Config {
    let provider_values: Vec<Value> = providers
        .iter()
        .map(|(name, url, attested)| {
            json!({ "name": name, "type": "openai", "base_url": url, "zero_data_retention": attested })
        })
        .collect();
    let models: Vec<Value> = providers
        .iter()
        .enumerate()
        .map(|(index, (name, _, _))| {
            json!({ "provider": name, "model": "gpt-4", "priority": index + 1 })
        })
        .collect();
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": provider_values,
        "model_groups": [{ "name": GROUP, "models": models }]
    }))
    .expect("test configuration should deserialize");
    config.virtual_keys.enforcement = EnforcementMode::Disabled;
    config.retry.max_retries_per_provider = 0;
    config.retry.backoff_sequence_seconds = vec![1];
    config.retry.jitter_enabled = false;
    common::isolate_databases(&mut config);
    config
}

fn chat_request(body: Value, zdr: Option<&str>) -> Request<Body> {
    let mut builder = Request::post("/v1/chat/completions").header("content-type", "application/json");
    if let Some(value) = zdr {
        builder = builder.header("x-obey-zdr", value);
    }
    builder.body(Body::from(body.to_string())).unwrap()
}

fn simple_body(prompt: &str) -> Value {
    json!({
        "model": GROUP,
        "messages": [{ "role": "user", "content": prompt }]
    })
}

async fn oneshot_json(
    app: axum::Router,
    request: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, Value) {
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, headers, body)
}

/// Poll `/dashboard/logs` until `done` holds or `timeout` passes.
async fn poll_logs(
    server: &GatewayServer,
    timeout: Duration,
    done: impl Fn(&[Value]) -> bool,
) -> Vec<Value> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let response = server
            .build_router()
            .oneshot(Request::get("/dashboard/logs").body(Body::empty()).unwrap())
            .await
            .unwrap();
        let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
            .await
            .unwrap();
        let rows: Vec<Value> = serde_json::from_slice(&bytes).expect("dashboard logs JSON");
        if done(&rows) || tokio::time::Instant::now() >= deadline {
            return rows;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

// ---------------------------------------------------------------------------
// 1. ZDR routes only to the attested provider
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_request_routes_only_to_attested_provider() {
    let unattested = chat_upstream("unattested served").await;
    let attested = chat_upstream("attested served").await;
    let config = zdr_config(&[
        ("unattested", unattested.uri(), false),
        ("attested", attested.uri(), true),
    ]);
    let server = GatewayServer::new(config, None).await.unwrap();

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(
        body["choices"][0]["message"]["content"], "attested served",
        "ZDR request must be served by the attested provider"
    );
    assert_eq!(
        headers.get("x-obey-zdr-enforced").and_then(|v| v.to_str().ok()),
        Some("true")
    );
    let hits = unattested.received_requests().await.unwrap();
    assert!(
        hits.is_empty(),
        "unattested provider must never be dispatched under ZDR: {hits:?}"
    );
    assert_eq!(attested.received_requests().await.unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// 2. Fail-closed 422 when no provider is attested
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_request_fails_closed_with_422_when_no_attested_provider() {
    let only = chat_upstream("should never be served").await;
    let config = zdr_config(&[("plain-provider", only.uri(), false)]);
    let server = GatewayServer::new(config, None).await.unwrap();

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {body}");
    let error = &body["error"];
    let message = error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(GROUP),
        "message must name the model: {message}"
    );
    assert!(
        !message.contains("plain-provider"),
        "message must never leak provider names: {message}"
    );
    assert!(
        !body.to_string().contains("plain-provider"),
        "body must never leak provider names: {body}"
    );
    assert_eq!(error["code"], "zdr_unsatisfiable", "body: {body}");
    assert!(headers.get("x-obey-zdr-enforced").is_none());
    assert!(only.received_requests().await.unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// 3. Fail-closed when the attested provider is transiently gated
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_request_fails_closed_when_attested_provider_gated() {
    let gated = chat_upstream("never reached").await;
    let mut config = zdr_config(&[("attested", gated.uri(), true)]);
    config.circuit_breaker.failure_threshold = 1;
    let server = GatewayServer::new(config, None).await.unwrap();

    // Force the attested provider's breaker open (threshold 1: a single
    // recorded failure opens it).
    let breaker = server.state.router.get_circuit_breaker("attested:gpt-4").await;
    breaker.record_failure(None).await;
    assert!(!breaker.is_available().await);

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {body}");
    assert_eq!(body["error"]["code"], "zdr_unsatisfiable", "body: {body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains(GROUP), "message must name the model: {message}");
    assert!(headers.get("x-obey-zdr-enforced").is_none());
    assert!(gated.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn zdr_request_fails_closed_with_429_when_attested_provider_cooling() {
    let gated = chat_upstream("never reached").await;
    let config = zdr_config(&[("attested", gated.uri(), true)]);
    let server = GatewayServer::new(config, None).await.unwrap();

    // Active upstream rate-limit cooldown: the same durable store the
    // routing pre-filter consults (`provider_cooldown_remaining_secs`).
    let until = (chrono::Utc::now() + chrono::Duration::minutes(5)).timestamp() as u64;
    server
        .state
        .metrics
        .set_provider_cooldown("attested", "rate limited".to_string(), until);

    let (status, _headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "body: {body}");
    assert_eq!(body["error"]["code"], "zdr_unsatisfiable", "body: {body}");
    assert!(gated.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn zdr_request_fails_closed_when_attested_provider_deprecated() {
    let gated = chat_upstream("never reached").await;
    let config = zdr_config(&[("attested", gated.uri(), true)]);
    let server = GatewayServer::new(config, None).await.unwrap();

    // Deprecation hold (model-deprecation-alerts Req 5.2): the attested
    // provider's model is marked runtime-gone, so selection drops it.
    server
        .state
        .deprecation_state
        .record_runtime_gone("attested", "gpt-4", chrono::Utc::now());

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    // Transient gate: 503, never the permanent 422.
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {body}");
    assert_eq!(body["error"]["code"], "zdr_unsatisfiable", "body: {body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains(GROUP), "message must name the model: {message}");
    assert!(headers.get("x-obey-zdr-enforced").is_none());
    assert!(gated.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn zdr_request_fails_closed_when_attested_provider_saturated() {
    // Slow upstream (3 s) so the holder keeps the single slot occupied.
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_body("served by the slot holder"))
                .set_delay(Duration::from_secs(3)),
        )
        .mount(&upstream)
        .await;
    let mut config = zdr_config(&[("attested", upstream.uri(), true)]);
    // Single in-flight slot + 1 s slot wait: the second request parks for
    // the wait window, then rejects.
    config.providers[0].max_connections = 1;
    config.providers[0].total_timeout_seconds = Some(1);
    let server = GatewayServer::new(config, None).await.unwrap();

    // Hold the only slot with the slow request.
    let holder_router = server.build_router();
    let holder = tokio::spawn(async move {
        holder_router
            .oneshot(chat_request(simple_body("hold the slot"), Some("true")))
            .await
            .map(|_| ())
            .unwrap();
    });
    tokio::time::sleep(Duration::from_millis(300)).await;

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    // Transient gate: 503, never the permanent 422.
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "body: {body}");
    assert_eq!(body["error"]["code"], "zdr_unsatisfiable", "body: {body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains(GROUP), "message must name the model: {message}");
    assert!(headers.get("x-obey-zdr-enforced").is_none());

    // Let the holder finish so its outcome row lands.
    tokio::time::timeout(Duration::from_secs(10), holder)
        .await
        .expect("holder request completes")
        .unwrap();
    // Only the holder's send ever reached the upstream: the saturated try
    // rejected at slot acquisition, before dispatch.
    assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// 4. Malformed header → 400 naming the header, value never echoed
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_request_with_malformed_header_returns_400() {
    let upstream = chat_upstream("unused").await;
    let config = zdr_config(&[("attested", upstream.uri(), true)]);
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();

    let (status, _headers, body) =
        oneshot_json(app.clone(), chat_request(simple_body("hello"), Some("yes"))).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    let text = body.to_string();
    assert!(text.contains("X-Obey-ZDR"), "must name the header: {text}");
    assert!(!text.contains("yes"), "must never echo the value: {text}");

    // Anthropic door: native envelope, not an OpenAI-shaped 400.
    let anthropic = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-obey-zdr", "yes")
        .body(Body::from(
            json!({
                "model": GROUP,
                "max_tokens": 64,
                "messages": [{ "role": "user", "content": "hello" }]
            })
            .to_string(),
        ))
        .unwrap();
    let (status, _headers, body) = oneshot_json(app.clone(), anthropic).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    assert_eq!(body["type"], "error", "Anthropic envelope expected: {body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "body: {body}");
    let text = body.to_string();
    assert!(text.contains("X-Obey-ZDR"), "must name the header: {text}");
    assert!(!text.contains("yes"), "must never echo the value: {text}");

    // Gemini door: native envelope, not an OpenAI-shaped 400.
    let gemini = Request::post("/v1beta/models/{model}:generateContent")
        .header("content-type", "application/json")
        .header("x-obey-zdr", "yes")
        .body(Body::from(
            json!({ "contents": [{ "role": "user", "parts": [{ "text": "hello" }] }] }).to_string(),
        ))
        .unwrap();
    let (status, _headers, body) = oneshot_json(app, gemini).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
    let error = &body["error"];
    assert_eq!(error["code"], 400, "body: {body}");
    assert_eq!(error["status"], "INVALID_ARGUMENT", "body: {body}");
    let text = body.to_string();
    assert!(text.contains("X-Obey-ZDR"), "must name the header: {text}");
    assert!(!text.contains("yes"), "must never echo the value: {text}");
}

// ---------------------------------------------------------------------------
// 5. ZDR bypasses the response cache (no read, no write)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_request_bypasses_response_cache() {
    let unattested = chat_upstream("cached unattested answer").await;
    let attested = chat_upstream("fresh attested answer").await;
    let config = zdr_config(&[
        ("unattested", unattested.uri(), false),
        ("attested", attested.uri(), true),
    ]);
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();
    let body = simple_body("cache probe");

    // Prime the exact cache through the unattested provider (non-ZDR).
    let (status, _headers, first) = oneshot_json(app.clone(), chat_request(body.clone(), None)).await;
    assert_eq!(status, StatusCode::OK, "body: {first}");
    assert_eq!(first["choices"][0]["message"]["content"], "cached unattested answer");
    // Replay: served from cache (provider still has exactly one hit).
    let (status, _headers, replayed) =
        oneshot_json(app.clone(), chat_request(body.clone(), None)).await;
    assert_eq!(status, StatusCode::OK, "body: {replayed}");
    assert_eq!(unattested.received_requests().await.unwrap().len(), 1);

    // Same body under ZDR: must hit the attested provider, not the cache.
    let (status, headers, zdr) = oneshot_json(app.clone(), chat_request(body.clone(), Some("true"))).await;
    assert_eq!(status, StatusCode::OK, "body: {zdr}");
    assert_eq!(zdr["choices"][0]["message"]["content"], "fresh attested answer");
    assert_eq!(attested.received_requests().await.unwrap().len(), 1);
    assert_eq!(
        headers.get("x-obey-zdr-enforced").and_then(|v| v.to_str().ok()),
        Some("true")
    );

    // ZDR wrote nothing: a non-ZDR replay still serves the ORIGINAL
    // unattested cache entry (not the ZDR response).
    let (status, _headers, after) = oneshot_json(app, chat_request(body, None)).await;
    assert_eq!(status, StatusCode::OK, "body: {after}");
    assert_eq!(
        after["choices"][0]["message"]["content"], "cached unattested answer",
        "ZDR response must not be written to the cache"
    );
    assert_eq!(unattested.received_requests().await.unwrap().len(), 1);
}

// ---------------------------------------------------------------------------
// 6. Non-ZDR requests unaffected by attestation
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_zdr_request_unaffected_by_attestation() {
    let unattested = chat_upstream("priority answer").await;
    let attested = chat_upstream("fallback answer").await;
    let config = zdr_config(&[
        ("unattested", unattested.uri(), false),
        ("attested", attested.uri(), true),
    ]);
    let server = GatewayServer::new(config, None).await.unwrap();

    let (status, headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), None)).await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(
        body["choices"][0]["message"]["content"], "priority answer",
        "higher-priority unattested provider must keep serving non-ZDR traffic"
    );
    assert!(headers.get("x-obey-zdr-enforced").is_none());
    assert_eq!(unattested.received_requests().await.unwrap().len(), 1);
    assert!(attested.received_requests().await.unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// 7. Per-door native rejection envelopes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn per_door_native_envelopes() {
    let upstream = chat_upstream("never reached").await;
    let config = zdr_config(&[("plain-provider", upstream.uri(), false)]);
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();

    // Anthropic door: native error envelope with the code in the message.
    let anthropic = Request::post("/v1/messages")
        .header("content-type", "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-obey-zdr", "true")
        .body(Body::from(
            json!({
                "model": GROUP,
                "max_tokens": 64,
                "messages": [{ "role": "user", "content": "hello" }]
            })
            .to_string(),
        ))
        .unwrap();
    let (status, _headers, body) = oneshot_json(app.clone(), anthropic).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {body}");
    assert_eq!(body["type"], "error", "body: {body}");
    assert_eq!(body["error"]["type"], "invalid_request_error", "body: {body}");
    let message = body["error"]["message"].as_str().unwrap_or_default();
    assert!(message.contains("zdr_unsatisfiable"), "code must ride the message: {message}");
    assert!(message.contains(GROUP), "message must name the model: {message}");
    assert!(!body.to_string().contains("plain-provider"), "no provider names: {body}");

    // Gemini door: native envelope with the code in the message.
    let gemini = Request::post("/v1beta/models/{model}:generateContent")
        .header("content-type", "application/json")
        .header("x-obey-zdr", "true")
        .body(Body::from(
            json!({ "contents": [{ "role": "user", "parts": [{ "text": "hello" }] }] }).to_string(),
        ))
        .unwrap();
    let (status, _headers, body) = oneshot_json(app.clone(), gemini).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {body}");
    let error = &body["error"];
    assert_eq!(error["code"], 422, "body: {body}");
    assert_eq!(error["status"], "INVALID_ARGUMENT", "body: {body}");
    let message = error["message"].as_str().unwrap_or_default();
    assert!(message.contains("zdr_unsatisfiable"), "code must ride the message: {message}");
    assert!(!body.to_string().contains("plain-provider"), "no provider names: {body}");

    // Responses door: OpenAI-shaped envelope with a code field.
    let responses = Request::post("/v1/responses")
        .header("content-type", "application/json")
        .header("x-obey-zdr", "true")
        .body(Body::from(
            json!({ "model": GROUP, "input": "hello" }).to_string(),
        ))
        .unwrap();
    let (status, _headers, body) = oneshot_json(app, responses).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {body}");
    assert_eq!(body["error"]["code"], "zdr_unsatisfiable", "body: {body}");
}

// ---------------------------------------------------------------------------
// 8. Streaming rejection returns 422 before the head commits (early event)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_streaming_rejection_returns_422_before_head_commits() {
    let upstream = chat_upstream("never reached").await;
    let mut config = zdr_config(&[("plain-provider", upstream.uri(), false)]);
    config.streaming = Some(StreamingConfig {
        emit_early_event: true,
        passthrough_enabled: false,
        ..StreamingConfig::default()
    });
    let server = GatewayServer::new(config, None).await.unwrap();

    let (status, headers, body) = oneshot_json(
        server.build_router(),
        chat_request(
            json!({
                "model": GROUP,
                "messages": [{ "role": "user", "content": "hello" }],
                "stream": true
            }),
            Some("true"),
        ),
    )
    .await;

    // The routing outcome is knowable before the head commits, so the
    // rejection is a door-native HTTP 422 — never a committed 200 SSE head.
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "body: {body}");
    let content_type = headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.starts_with("application/json"),
        "the rejection must be the JSON envelope, not text/event-stream: {content_type}"
    );
    let error = &body["error"];
    assert_eq!(error["code"], "zdr_unsatisfiable", "body: {body}");
    assert_eq!(error["type"], "invalid_request_error", "body: {body}");
    let message = error["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(GROUP),
        "message must name the model: {message}"
    );
    assert!(
        message.contains("attested"),
        "message must state the attested shortfall: {message}"
    );
    assert!(
        headers.get("x-obey-zdr-enforced").is_none(),
        "a rejected stream must never carry the enforcement header: {headers:?}"
    );
    assert!(upstream.received_requests().await.unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// 9. Request-log marker + rejection error class
// ---------------------------------------------------------------------------

#[tokio::test]
async fn zdr_enforced_flag_recorded_in_request_log() {
    let unattested = chat_upstream("unattested answer").await;
    let attested = chat_upstream("attested answer").await;
    let config = zdr_config(&[
        ("unattested", unattested.uri(), false),
        ("attested", attested.uri(), true),
    ]);
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();

    // Served ZDR request.
    let (status, _headers, body) =
        oneshot_json(app.clone(), chat_request(simple_body("zdr row"), Some("true"))).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    // Non-ZDR request (distinct prompt defeats the cache).
    let (status, _headers, body) =
        oneshot_json(app.clone(), chat_request(simple_body("plain row"), None)).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    // Rejected ZDR request: route the rejection through a second server
    // whose only provider is unattested.
    drop(app);
    let only = chat_upstream("never reached").await;
    let rejected_config = zdr_config(&[("plain-provider", only.uri(), false)]);
    let rejected_server = GatewayServer::new(rejected_config, None).await.unwrap();
    let (_status, _headers, _body) = oneshot_json(
        rejected_server.build_router(),
        chat_request(simple_body("rejected row"), Some("true")),
    )
    .await;

    let rows = poll_logs(&server, Duration::from_secs(5), |rows| {
        rows.iter().any(|row| row["zdr_enforced"] == json!(true))
            && rows.iter().filter(|row| row["path"] == "/v1/chat/completions").count() >= 2
    })
    .await;
    let served = rows
        .iter()
        .find(|row| row["zdr_enforced"] == json!(true))
        .expect("served ZDR outcome row");
    assert_eq!(served["status_code"], 200);
    assert_eq!(served["provider"], "attested");
    let plain = rows
        .iter()
        .find(|row| row["path"] == "/v1/chat/completions" && row["zdr_enforced"] == json!(false))
        .expect("non-ZDR outcome row");
    assert_eq!(plain["status_code"], 200);

    let rejected_rows = poll_logs(&rejected_server, Duration::from_secs(5), |rows| {
        rows.iter()
            .any(|row| row["error_class"] == "zdr_unsatisfiable")
    })
    .await;
    let rejected = rejected_rows
        .iter()
        .find(|row| row["error_class"] == "zdr_unsatisfiable")
        .expect("rejected ZDR outcome row");
    assert_eq!(rejected["status_code"], 422);
    assert_eq!(rejected["zdr_enforced"], json!(true));
}

// ---------------------------------------------------------------------------
// 10. Mid-stream failure after content: the committed head keeps the
//     enforcement header and the stream surfaces the standard SSE error
// ---------------------------------------------------------------------------

/// Serve one SSE chunk then truncate: the head advertises a content-length
/// larger than what is written, so the client sees a mid-body transport
/// error (premature EOF) — the mid-stream failure class.
async fn start_truncated_sse_mock() -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let (mut socket, _) = match tokio::time::timeout(Duration::from_secs(10), listener.accept()).await {
            Ok(accepted) => accepted.expect("truncated SSE mock: accept() failed"),
            Err(_) => panic!("truncated SSE mock: the gateway never connected within 10s"),
        };
        let mut scratch = [0u8; 8192];
        let _ = tokio::time::timeout(Duration::from_secs(5), socket.read(&mut scratch)).await;
        let advertised: usize = 64 * 1024;
        let head = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {advertised}\r\n\r\n"
        );
        socket.write_all(head.as_bytes()).await.unwrap();
        let chunk = format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl-zdr-stream",
                "object": "chat.completion.chunk",
                "created": 1700000000_i64,
                "model": "gpt-4",
                "choices": [{
                    "index": 0,
                    "delta": { "content": "partial" },
                    "finish_reason": null
                }]
            })
        );
        socket.write_all(chunk.as_bytes()).await.unwrap();
        socket.shutdown().await.unwrap();
    });
    format!("http://{addr}")
}

#[tokio::test]
async fn zdr_streaming_mid_stream_failure_surfaces_sse_error_frame() {
    // Routing RESOLVES (the single provider is attested and healthy); the
    // upstream delivers one content chunk then truncates the body — the
    // mid-stream failure class. The 200 head and its headers are already
    // committed, so the failure surfaces as the standard SSE error frame.
    let uri = start_truncated_sse_mock().await;
    let mut config = zdr_config(&[("attested", uri, true)]);
    config.streaming = Some(StreamingConfig {
        emit_early_event: true,
        passthrough_enabled: true,
        retry_on_stream_truncation: false,
        ..StreamingConfig::default()
    });
    let server = GatewayServer::new(config, None).await.unwrap();

    let request = chat_request(
        json!({
            "model": GROUP,
            "messages": [{ "role": "user", "content": "hello" }],
            "stream": true
        }),
        Some("true"),
    );
    let response = server.build_router().oneshot(request).await.unwrap();
    let status = response.status();
    // Headers are captured before the body streams.
    let headers = response.headers().clone();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let raw = String::from_utf8_lossy(&bytes).to_string();

    // Route resolution: the head commits 200 text/event-stream WITH the
    // enforcement header (a mid-stream failure cannot un-commit it).
    assert_eq!(status, StatusCode::OK, "stream commits a 200 head: {raw}");
    let content_type = headers
        .get("content-type")
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    assert!(
        content_type.starts_with("text/event-stream"),
        "a resolved route commits an SSE head: {content_type}"
    );
    assert_eq!(
        headers.get("x-obey-zdr-enforced").and_then(|v| v.to_str().ok()),
        Some("true"),
        "the header asserts route resolution and must survive a mid-stream failure: {headers:?}"
    );

    // Standard mid-stream error frame (integration.rs pattern): a `data:`
    // line carrying an `error` object, then the terminal [DONE].
    let data_lines: Vec<&str> = raw
        .lines()
        .filter_map(|line| line.strip_prefix("data:").map(str::trim_start))
        .filter(|payload| !payload.is_empty())
        .collect();
    let error_line = data_lines
        .iter()
        .rev()
        .find(|payload| payload.starts_with('{') && payload.contains("\"error\""))
        .expect("the stream must carry the standard SSE error frame");
    let error_json: Value =
        serde_json::from_str(error_line).expect("error frame must be valid JSON");
    assert!(
        error_json["error"]["message"]
            .as_str()
            .is_some_and(|message| !message.is_empty()),
        "error frame must include a non-empty message: {error_json}"
    );
    assert!(
        error_json["error"]["type"]
            .as_str()
            .is_some_and(|kind| !kind.is_empty()),
        "error frame must include an error type: {error_json}"
    );
    assert_eq!(
        data_lines.last().copied(),
        Some("[DONE]"),
        "stream must terminate with [DONE]: {raw}"
    );
    assert!(
        raw.contains("partial"),
        "the content chunk before the failure must have been forwarded: {raw}"
    );
}

// ---------------------------------------------------------------------------
// 11. Flag-propagation spot checks
// ---------------------------------------------------------------------------

/// ZDR request whose first attested provider refuses (guardrail
/// refusal re-dispatch): the re-dispatch must never touch the unattested
/// provider — only the (attested) fallback may serve.
#[tokio::test]
async fn zdr_survives_refusal_failover_redispatch() {
    fn reply(content: &str) -> Value {
        completion_body(content)
    }

    let refusing = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply(
            "I'm sorry, I cannot help with that request.",
        )))
        .mount(&refusing)
        .await;
    let clean = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply("clean answer")))
        .mount(&clean)
        .await;
    let unattested = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply("leak")))
        .mount(&unattested)
        .await;

    let mut config = zdr_config(&[
        ("refusing", refusing.uri(), true),
        ("unattested", unattested.uri(), false),
        ("clean", clean.uri(), true),
    ]);
    config.guardrails = Some(serde_yaml::from_str(
        "providers:\n  - name: noop\n    type: regex\n    failure_policy: fail_open\n    patterns:\n      - name: never-match\n        regex: XYZZY_NEVER_MATCH_12345\n        entity: NOOP\n        mode: deny\npipelines:\n  - name: refusal-pipeline\n    failover_on_refusal: true\n    stages:\n      - name: noop-scan\n        provider: noop\n        phase: post_call\n        action: allow\nglobal_default_pipeline: refusal-pipeline\n",
    )
    .unwrap());
    let server = GatewayServer::new(config, None).await.unwrap();

    let (status, _headers, body) =
        oneshot_json(server.build_router(), chat_request(simple_body("hello"), Some("true"))).await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_ne!(
        body["choices"][0]["message"]["content"], "leak",
        "re-dispatch must never touch the unattested provider"
    );
    assert!(
        unattested.received_requests().await.unwrap().is_empty(),
        "re-dispatch must never touch the unattested provider"
    );
    let clean_hits = clean.received_requests().await.unwrap().len();
    let refusing_hits = refusing.received_requests().await.unwrap().len();
    assert!(
        clean_hits >= 1 || refusing_hits >= 1,
        "the attested chain must have served the request (refusing={refusing_hits}, clean={clean_hits})"
    );
}

/// Structured-output corrective retry: the retry dispatch keeps the ZDR
/// flag, so the corrective round never reaches the unattested provider.
#[tokio::test]
async fn zdr_survives_structured_output_corrective_retry() {
    let upstream = MockServer::start().await;
    // First call returns invalid JSON, the corrective retry returns a valid
    // object; both land on the same attested provider.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_body("not json")))
        .up_to_n_times(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_body(r#"{"answer":"ok"}"#)))
        .mount(&upstream)
        .await;
    let unattested = chat_upstream("leak").await;

    let mut config = zdr_config(&[
        ("attested", upstream.uri(), true),
        ("unattested", unattested.uri(), false),
    ]);
    config.structured_output = Some(serde_json::from_value(json!({
        "enabled": true,
        "max_retries": 1
    }))
    .unwrap());
    let server = GatewayServer::new(config, None).await.unwrap();

    let mut body = simple_body("hello");
    body["temperature"] = json!(0.0);
    body["response_format"] = json!({
        "type": "json_schema",
        "json_schema": {
            "name": "answer",
            "strict": true,
            "schema": {
                "type": "object",
                "properties": { "answer": { "type": "string" } },
                "required": ["answer"],
                "additionalProperties": false
            }
        }
    });
    let (status, _headers, body) =
        oneshot_json(server.build_router(), chat_request(body, Some("true"))).await;

    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert!(
        unattested.received_requests().await.unwrap().is_empty(),
        "corrective retry must never touch the unattested provider"
    );
    assert!(
        upstream.received_requests().await.unwrap().len() >= 2,
        "the corrective retry must have re-dispatched to the attested provider"
    );
}

// Smart-routing cascade flag propagation is covered by the router-level
// unit tests (the `enforce_zdr` parameter threads through
// `smart_routing_plan` explicitly); an end-to-end fixture would need the
// full classifier/plan configuration, which out weighs its QA value here.
