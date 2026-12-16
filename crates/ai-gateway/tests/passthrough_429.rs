//! Pass-through 429 must not erode the circuit breaker
//! (spec `routing-failover-remediation`, F-05 / task 5).
//!
//! `send_provider_pass_through` mirrors chat routing's 429 semantics:
//! a rate-limit-class upstream response applies the dedicated upstream
//! cooldown (RateLimiter + metrics store) and must NOT record a
//! circuit-breaker failure. Only non-rate-limit failures hit the breaker.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;

use crate::common;

/// Pass-through upstream answers `/v1/embeddings` with a 429.
async fn start_rate_limited_provider() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(429).set_body_json(serde_json::json!({
            "error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    server
}

fn pass_through_config(provider_uri: &str) -> Config {
    serde_yaml::from_str(&format!(
        "server:\n  host: 127.0.0.1\n  port: 0\nproviders:\n  - name: p\n    type: openai\n    base_url: {provider_uri}\n    timeout_seconds: 30\nmodel_groups:\n  - name: g\n    models:\n      - provider: p\n        model: upstream-model\n"
    ))
    .unwrap()
}

/// A pass-through 429 applies the provider cooldown but leaves the
/// circuit breaker Closed: rate limiting is governed exclusively by the
/// dedicated cooldown, never by breaker erosion.
#[tokio::test]
async fn pass_through_429_applies_cooldown_without_breaker_failure() {
    let mock = start_rate_limited_provider().await;
    let mut config = pass_through_config(&mock.uri());
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();
    let state = server.state.clone();
    let app = server.build_router();

    let response = app
        .oneshot(
            Request::post("/v1/embeddings")
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::json!({"model": "g", "input": "hello"}).to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();

 // F-13 (Req 4.4): an exhausted non-2xx upstream answer is never relayed
 // as a successful gateway response — the client sees the aggregated
 // 502. The upstream 429 itself still applies the cooldown without
 // touching the breaker (the behavior under test).
 assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
 mock.verify().await;

    let breaker = state.router.get_circuit_breaker("p:upstream-model").await;
    assert!(
        breaker.is_available().await,
        "pass-through 429 must not record a circuit-breaker failure"
    );

    assert!(
        state
            .metrics
            .provider_cooldown_remaining_secs("p")
            .is_some(),
        "pass-through 429 must apply the provider cooldown"
    );
}
