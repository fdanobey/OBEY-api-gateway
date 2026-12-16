//! Byte-capped upstream body reads (spec `routing-failover-remediation`,
//! F-07 / F-10, Requirement 7, task 6).
//!
//! `read_upstream_body` (buffered SSE dispatch) and the pass-through /
//! fine-tuning body reads abort with the `body_too_large` error class as
//! soon as the assembled buffer would exceed
//! `guardrail::stream::MAX_STREAM_BUFFER_BYTES`, instead of growing gateway
//! memory without bound. The failure participates in failover exactly like
//! other body-read errors and writes a `#attempt` ledger row.

use std::time::Duration;

use ai_gateway::config::{Config, EnforcementMode};
use ai_gateway::error::{error_class_for, GatewayError};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::guardrail::stream::MAX_STREAM_BUFFER_BYTES;
use ai_gateway::logger::LogEntry;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

const ATTEMPT_PATH: &str = "/v1/chat/completions#attempt";

/// An SSE body that stays under the wire cap after the frame prefix is
/// added, so the first chunk already crosses the cap on its own.
fn oversized_sse_body() -> String {
    format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n",
        "x".repeat(MAX_STREAM_BUFFER_BYTES + 1)
    )
}

fn healthy_sse_body() -> &'static str {
    concat!(
        "data: {\"id\":\"chatcmpl-healthy\",\"object\":\"chat.completion.chunk\",\"created\":1,",
        "\"model\":\"gpt-4\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"fallback ok\"},",
        "\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1,",
        "\"total_tokens\":2}}\n\n",
        "data: [DONE]\n\n"
    )
}

fn chat_group_config(oversized_uri: &str, healthy_uri: &str) -> Config {
    let mut config: Config = serde_json::from_value(serde_json::json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [
            { "name": "oversized", "type": "openai", "base_url": oversized_uri },
            { "name": "healthy", "type": "openai", "base_url": healthy_uri }
        ],
        "model_groups": [{
            "name": "cap-group",
            "models": [
                { "provider": "oversized", "model": "gpt-4", "priority": 1 },
                { "provider": "healthy", "model": "gpt-4", "priority": 2 }
            ]
        }]
    }))
    .expect("test configuration should deserialize");
    // Same-provider retries would re-pull the oversized body; failover is
    // the behavior under test.
    config.retry.max_retries_per_provider = 0;
    config.streaming = Some(ai_gateway::config::StreamingConfig {
        emit_early_event: true,
        passthrough_enabled: false,
        ..ai_gateway::config::StreamingConfig::default()
    });
    common::isolate_databases(&mut config);
    config
}

fn pass_through_config(oversized_uri: &str, healthy_uri: &str) -> Config {
    let mut config: Config = serde_json::from_value(serde_json::json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [
            { "name": "oversized", "type": "openai", "base_url": oversized_uri },
            { "name": "healthy", "type": "openai", "base_url": healthy_uri }
        ],
        "model_groups": [{
            "name": "cap-group",
            "models": [
                { "provider": "oversized", "model": "gpt-4", "priority": 1 },
                { "provider": "healthy", "model": "gpt-4", "priority": 2 }
            ]
        }]
    }))
    .expect("test configuration should deserialize");
    config.virtual_keys.enforcement = EnforcementMode::Disabled;
    common::isolate_databases(&mut config);
    config
}

async fn logs(server: &GatewayServer) -> Vec<LogEntry> {
    let response = server
        .build_router()
        .oneshot(Request::get("/dashboard/logs").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let body = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&body).expect("dashboard logs should be LogEntry JSON")
}

/// Poll the log until `done` holds or ~5 s pass; returns the last read.
async fn poll_logs(server: &GatewayServer, done: impl Fn(&[LogEntry]) -> bool) -> Vec<LogEntry> {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let rows = logs(server).await;
        if done(&rows) || tokio::time::Instant::now() >= deadline {
            return rows;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

async fn stream_to_string(response: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// F-07: the buffered dispatch aborts an oversized streamed upstream body
/// with the `body_too_large` class, writes a `#attempt` ledger row for the
/// oversized provider, and fails over to the healthy provider.
#[tokio::test]
async fn oversized_buffered_body_fails_over_and_logs_body_too_large_attempt() {
    let oversized = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(oversized_sse_body()),
        )
        .expect(1)
        .mount(&oversized)
        .await;
    let healthy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(healthy_sse_body()),
        )
        .expect(1)
        .mount(&healthy)
        .await;

    let server = GatewayServer::new(
        chat_group_config(&oversized.uri(), &healthy.uri()),
        None,
    )
    .await
    .unwrap();

    let response = server
        .build_router()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({
                        "model": "cap-group",
                        "messages": [{ "role": "user", "content": "hello" }],
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    // Failover rescued the request: the healthy provider answered.
    assert_eq!(response.status(), StatusCode::OK);
    let body = stream_to_string(response).await;
    assert!(body.contains("fallback ok"), "body: {body}");

    let rows = poll_logs(&server, |rows| {
        rows.iter()
            .any(|row| row.path == ATTEMPT_PATH && row.provider == "oversized")
    })
    .await;

    let attempt = rows
        .iter()
        .find(|row| row.path == ATTEMPT_PATH && row.provider == "oversized")
        .expect("body_too_large #attempt row for the oversized provider");
    assert_eq!(
        attempt.error_class.as_deref(),
        Some("body_too_large"),
        "row: {attempt:?}"
    );
    assert_eq!(attempt.status_code, 502, "row: {attempt:?}");
    assert!(attempt.duration_ms > 0, "row: {attempt:?}");
    oversized.verify().await;
    healthy.verify().await;
}

/// F-10: a pass-through body over the cap fails the oversized provider with
/// the `body_too_large` class and fails over to the healthy provider.
#[tokio::test]
async fn oversized_pass_through_body_fails_over_with_body_too_large_class() {
    let oversized = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_string("x".repeat(MAX_STREAM_BUFFER_BYTES + 1)),
        )
        .expect(1)
        .mount(&oversized)
        .await;
    let healthy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "object": "list",
            "data": [{ "object": "embedding", "index": 0, "embedding": [0.1] }],
            "model": "gpt-4"
        })))
        .expect(1)
        .mount(&healthy)
        .await;

    let server = GatewayServer::new(
        pass_through_config(&oversized.uri(), &healthy.uri()),
        None,
    )
    .await
    .unwrap();

    let response = server
        .build_router()
        .oneshot(
            Request::post("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "model": "cap-group", "input": "hello" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK, "failover should rescue");
    let body = stream_to_string(response).await;
    assert!(body.contains("\"object\":\"list\""), "body: {body}");
    oversized.verify().await;
    healthy.verify().await;
}

/// F-10: with no healthy alternative, the pass-through aggregate surfaces
/// the `body_too_large` class instead of a generic failure.
#[tokio::test]
async fn oversized_pass_through_body_surfaces_body_too_large_when_all_fail() {
    let oversized = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_string("x".repeat(MAX_STREAM_BUFFER_BYTES + 1)),
        )
        .mount(&oversized)
        .await;

    let server = GatewayServer::new(
        pass_through_config(&oversized.uri(), &oversized.uri()),
        None,
    )
    .await
    .unwrap();

    let response = server
        .build_router()
        .oneshot(
            Request::post("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "model": "cap-group", "input": "hello" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    // No `last_http_response` (the read failed, no response was returned),
    // so the aggregate error is returned.
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = stream_to_string(response).await;
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    let attempts = json["error"]["attempts"]
        .as_array()
        .expect("attempts array in aggregate error body");
    assert_eq!(attempts.len(), 2, "both providers tried: {attempts:?}");
    assert!(
        attempts
            .iter()
            .all(|a| a["error_class"] == "body_too_large"),
        "every attempt carries body_too_large: {attempts:?}"
    );
}

/// F-10: the fine-tuning proxy read is capped too. The route has a single
/// provider and no failover, so the classified error reaches the client.
#[tokio::test]
async fn oversized_fine_tuning_body_is_rejected() {
    let oversized = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/fine_tuning/jobs"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_string("x".repeat(MAX_STREAM_BUFFER_BYTES + 1)),
        )
        .mount(&oversized)
        .await;

    let server = GatewayServer::new(pass_through_config(&oversized.uri(), &oversized.uri()), None)
        .await
        .unwrap();

    let response = server
        .build_router()
        .oneshot(
            Request::get("/v1/fine_tuning/jobs")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    // Body-read failures map to 502 (DD8); the upstream's HTTP 200 is not
    // relayed as the client status of a failed read.
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = stream_to_string(response).await;
    // Content-free client body (Req 4.1): the classified reason stays in the
    // error_class; the message is generic, not the raw failure text.
    let json: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(json["error"]["type"], "provider_error");
    assert_eq!(json["error"]["error_class"], "body_too_large");
    assert_eq!(json["error"]["message"], "upstream request failed");
}

/// The cap is inclusive: a body exactly at `MAX_STREAM_BUFFER_BYTES` passes
/// through unchanged (and stays byte-exact — binary-safe, no UTF-8
/// round-trip).
#[tokio::test]
async fn pass_through_body_at_cap_is_relayed_unchanged() {
    let upstream = MockServer::start().await;
    let at_cap = vec![0xFFu8; MAX_STREAM_BUFFER_BYTES];
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/octet-stream")
                .set_body_bytes(at_cap.clone()),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    let server = GatewayServer::new(pass_through_config(&upstream.uri(), &upstream.uri()), None)
        .await
        .unwrap();

    let response = server
        .build_router()
        .oneshot(
            Request::post("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({ "model": "cap-group", "input": "hello" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), MAX_STREAM_BUFFER_BYTES + 1)
        .await
        .unwrap();
    assert_eq!(bytes.len(), MAX_STREAM_BUFFER_BYTES);
    assert_eq!(&bytes[..], &at_cap[..]);
}

/// Error-class contract: the cap error is content-free and maps to
/// `body_too_large` regardless of the upstream status it carries.
#[test]
fn body_too_large_error_class_mapping() {
    let err = GatewayError::Provider {
        provider: "p".to_string(),
        message: format!(
            "Upstream response body exceeded the {} byte limit",
            MAX_STREAM_BUFFER_BYTES
        ),
        status_code: Some(200),
    };
    assert_eq!(error_class_for(&err), "body_too_large");

    let non_2xx = GatewayError::Provider {
        provider: "p".to_string(),
        message: format!(
            "Upstream response body exceeded the {} byte limit",
            MAX_STREAM_BUFFER_BYTES
        ),
        status_code: Some(503),
    };
    assert_eq!(error_class_for(&non_2xx), "body_too_large");
}
