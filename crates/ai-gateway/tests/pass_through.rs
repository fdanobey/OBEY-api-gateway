//! Pass-through attempt ledger and honest exhaustion errors (spec
//! `routing-failover-remediation`, F-11 / F-13, Requirement 4.4 + 11.1,
//! task 8).
//!
//! `route_provider_pass_through` records every failed target — non-2xx
//! responses AND transport failures — in the request's attempt ledger
//! (`#attempt` rows with duration + error class), and returns
//! `AllProvidersFailed` when every target fails instead of relaying the
//! last non-2xx upstream response as a successful gateway answer. The
//! 2xx fast path and its response shape are unchanged.

use ai_gateway::config::{Config, EnforcementMode};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::logger::LogEntry;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

const ATTEMPT_PATH: &str = "/v1/chat/completions#attempt";

/// One model group with `(provider_name, base_url)` members in priority
/// order; pass-through endpoints resolve the group by name.
fn pass_through_config(providers: &[(&str, String)]) -> Config {
    let provider_values: Vec<serde_json::Value> = providers
        .iter()
        .map(|(name, url)| json!({ "name": name, "type": "openai", "base_url": url }))
        .collect();
    let models: Vec<serde_json::Value> = providers
        .iter()
        .enumerate()
        .map(|(index, (name, _))| {
            json!({ "provider": name, "model": "upstream-model", "priority": index + 1 })
        })
        .collect();
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": provider_values,
        "model_groups": [{ "name": "pt-group", "models": models }]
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
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(5);
    loop {
        let rows = logs(server).await;
        if done(&rows) || tokio::time::Instant::now() >= deadline {
            return rows;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

async fn embeddings_request(app: axum::Router) -> (StatusCode, serde_json::Value) {
    let response = app
        .oneshot(
            Request::post("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({ "model": "pt-group", "input": "hello" }).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = serde_json::from_slice(&bytes).expect("response body should be JSON");
    (status, body)
}

/// F-11: a failed embeddings try on the primary writes a `#attempt`
/// ledger row (duration + error class) and the request fails over to the
/// healthy secondary. Exactly one ledger row: the failed try only.
#[tokio::test]
async fn pass_through_failover_records_attempt_row_for_failed_target() {
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(503)
                .set_body_json(json!({ "error": { "message": "upstream exploded" } })),
        )
        .expect(1)
        .mount(&failing)
        .await;
    let healthy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [{ "object": "embedding", "index": 0, "embedding": [0.1] }],
                "model": "upstream-model",
                "usage": { "prompt_tokens": 1, "total_tokens": 1 }
            })),
        )
        .expect(1)
        .mount(&healthy)
        .await;

    let server = GatewayServer::new(
        pass_through_config(&[("failing", failing.uri()), ("healthy", healthy.uri())]),
        None,
    )
    .await
    .unwrap();

    let (status, body) = embeddings_request(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(body["object"], "list", "2xx response shape is unchanged");
    failing.verify().await;
    healthy.verify().await;

    let rows = poll_logs(&server, |rows| {
        rows.iter()
            .any(|row| row.path == ATTEMPT_PATH && row.provider == "failing")
    })
    .await;
    let attempt = rows
        .iter()
        .find(|row| row.path == ATTEMPT_PATH && row.provider == "failing")
        .expect("failed pass-through try must write a #attempt ledger row");
    assert_eq!(attempt.status_code, 503);
    assert_eq!(
        attempt.error_class.as_deref(),
        Some("upstream_http_503"),
        "row: {attempt:?}"
    );
    assert_eq!(
        attempt.model, "upstream-model",
        "the row names the attempted provider model"
    );
    // Duration presence is asserted on the ProviderAttempt shape in the
    // in-crate router test; the log row flattens it to u64.
    // Exactly one attempt row: the healthy secondary never produces one.
    assert_eq!(
        rows.iter()
            .filter(|row| row.path == ATTEMPT_PATH)
            .count(),
        1,
        "rows: {rows:?}"
    );
}

/// F-13: when every target answers non-2xx, the gateway returns an
/// honest aggregated 502 instead of relaying the last upstream response
/// as a successful answer.
#[tokio::test]
async fn pass_through_exhaustion_returns_all_providers_failed_not_last_response() {
    let first = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(500).set_body_json(json!({ "error": { "message": "boom" } })),
        )
        .expect(1)
        .mount(&first)
        .await;
    let second = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(422)
                .set_body_json(json!({ "error": { "message": "invalid embedding input" } })),
        )
        .expect(1)
        .mount(&second)
        .await;

    let server = GatewayServer::new(
        pass_through_config(&[("first", first.uri()), ("second", second.uri())]),
        None,
    )
    .await
    .unwrap();

    let (status, body) = embeddings_request(server.build_router()).await;
    assert_eq!(
        status,
        StatusCode::BAD_GATEWAY,
        "exhausted non-2xx targets must surface as an aggregated 502, not the last upstream status: {body}"
    );
    assert_eq!(body["error"]["type"], "all_providers_failed");
    let attempts = body["error"]["attempts"]
        .as_array()
        .expect("aggregated error carries per-target attempts");
    assert_eq!(attempts.len(), 2, "body: {body}");
    assert_eq!(attempts[0]["error_class"], "upstream_http_500");
    assert_eq!(attempts[0]["status_code"], 500);
    assert_eq!(attempts[1]["error_class"], "upstream_http_422");
    assert_eq!(attempts[1]["status_code"], 422);
    first.verify().await;
    second.verify().await;

    // Every failed target lands in the ledger, not just the last one.
    let rows = poll_logs(&server, |rows| {
        rows.iter()
            .filter(|row| row.path == ATTEMPT_PATH)
            .count()
            >= 2
    })
    .await;
    let attempt_rows: Vec<&LogEntry> = rows
        .iter()
        .filter(|row| row.path == ATTEMPT_PATH)
        .collect();
    assert_eq!(attempt_rows.len(), 2, "rows: {rows:?}");
    // The dashboard returns newest-first, so assert by provider.
    let first_row = attempt_rows
        .iter()
        .find(|row| row.provider == "first")
        .expect("first target's failed try is in the ledger");
    let second_row = attempt_rows
        .iter()
        .find(|row| row.provider == "second")
        .expect("second target's failed try is in the ledger");
    assert_eq!(first_row.status_code, 500);
    assert_eq!(second_row.status_code, 422);
}

/// F-11: transport failures record a ledger row too, with the
/// content-free network class and a concrete status (502), exactly like
/// chat-path tries.
#[tokio::test]
async fn pass_through_transport_failure_records_network_error_attempt_row() {
    let server = GatewayServer::new(
        pass_through_config(&[("dead", "http://127.0.0.1:9".to_string())]),
        None,
    )
    .await
    .unwrap();

    let (status, body) = embeddings_request(server.build_router()).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "body: {body}");
    assert_eq!(body["error"]["type"], "all_providers_failed");

    let rows = poll_logs(&server, |rows| {
        rows.iter()
            .any(|row| row.path == ATTEMPT_PATH && row.provider == "dead")
    })
    .await;
    let attempt = rows
        .iter()
        .find(|row| row.path == ATTEMPT_PATH && row.provider == "dead")
        .expect("transport failure must write a #attempt ledger row");
    assert_eq!(attempt.status_code, 502);
    assert_eq!(
        attempt.error_class.as_deref(),
        Some("network_error"),
        "row: {attempt:?}"
    );
    // A refused loopback connect takes ~2s on Windows, so this try's
    // duration is definitively non-zero.
    assert!(
        attempt.duration_ms > 0,
        "ledger row carries the try duration: {attempt:?}"
    );
}

/// ADR-0002 note: pass-through requests are real upstream requests, so
/// the existing rate-limit debit behavior is unchanged — exactly one
/// token consumed per real upstream send (the failed primary and the
/// healthy secondary each consumed one), no new debits, none removed.
#[tokio::test]
async fn pass_through_failover_keeps_existing_rate_debit_behavior() {
    let failing = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(500).set_body_json(json!({ "error": { "message": "boom" } })),
        )
        .expect(1)
        .mount(&failing)
        .await;
    let healthy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [{ "object": "embedding", "index": 0, "embedding": [0.1] }],
                "model": "upstream-model",
                "usage": { "prompt_tokens": 1, "total_tokens": 1 }
            })),
        )
        .expect(1)
        .mount(&healthy)
        .await;

    // 60/min refills 1 token/s: negligible over a sub-second case, so
    // token deltas read as whole debits.
    let mut config = pass_through_config(&[("failing", failing.uri()), ("healthy", healthy.uri())]);
    for provider in &mut config.providers {
        provider.rate_limit_per_minute = 60;
        provider.rate_limit_max_wait_ms = Some(0);
    }
    let server = GatewayServer::new(config, None).await.unwrap();

    let state = server.state.clone();
    let before_failing = state.router.get_rate_limiter("failing").await.get_tokens().await;
    let before_healthy = state.router.get_rate_limiter("healthy").await.get_tokens().await;

    let (status, _) = embeddings_request(server.build_router()).await;
    assert_eq!(status, StatusCode::OK);
    failing.verify().await;
    healthy.verify().await;

    let consumed_failing = before_failing - state.router.get_rate_limiter("failing").await.get_tokens().await;
    let consumed_healthy = before_healthy - state.router.get_rate_limiter("healthy").await.get_tokens().await;
    assert_eq!(
        consumed_failing.round() as usize, 1,
        "exactly one debit for the failed primary send ({consumed_failing:.3})"
    );
    assert_eq!(
        consumed_healthy.round() as usize, 1,
        "exactly one debit for the serving secondary send ({consumed_healthy:.3})"
    );
}
