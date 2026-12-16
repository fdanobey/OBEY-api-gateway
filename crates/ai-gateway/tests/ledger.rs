//! Attempt-ledger completeness for routing skips (routing-failover-remediation
//! F-12, F-19): a provider-slot reject and a selection-dropped runtime-gone
//! model each leave one content-free `#attempt` row, so the operator can see
//! in the Errors tab why a request failed over instead of inferring it from
//! the upstream traffic that never happened.

use crate::common;

use std::time::Duration;

use ai_gateway::config::{Config, StreamingConfig};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::logger::LogEntry;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const ATTEMPT_PATH: &str = "/v1/chat/completions#attempt";

fn completion_body() -> serde_json::Value {
    json!({
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "Hello from mock provider" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// One model group whose members are `(provider_name, base_url)` in priority
/// order. `slot_limits` optionally caps a provider's in-flight slots and
/// shortens its slot wait (derived from `total_timeout_seconds`).
fn ledger_config(
    providers: &[(&str, String)],
    slot_limits: Option<(&str, u32, u64)>,
) -> Config {
    let provider_values: Vec<serde_json::Value> = providers
        .iter()
        .map(|(name, url)| {
            let mut value = json!({ "name": name, "type": "openai", "base_url": url });
            if let Some((limited, max_connections, total_timeout)) = slot_limits {
                if limited == *name {
                    value["max_connections"] = json!(max_connections);
                    value["total_timeout_seconds"] = json!(total_timeout);
                }
            }
            value
        })
        .collect();
    let models: Vec<serde_json::Value> = providers
        .iter()
        .enumerate()
        .map(|(index, (name, _))| json!({ "provider": name, "model": "gpt-4", "priority": index + 1 }))
        .collect();
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": provider_values,
        "model_groups": [{ "name": "ledger-group", "models": models }]
    }))
    .expect("test configuration should deserialize");
    config.retry.max_retries_per_provider = 0;
    config.retry.backoff_sequence_seconds = vec![1];
    config.retry.jitter_enabled = false;
    config.streaming = Some(StreamingConfig {
        emit_early_event: true,
        passthrough_enabled: false,
        ..StreamingConfig::default()
    });
    common::isolate_databases(&mut config);
    config
}

fn chat_request() -> Request<Body> {
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": "ledger-group",
                "messages": [{ "role": "user", "content": "hello" }]
            })
            .to_string(),
        ))
        .unwrap()
}

async fn logs(server: &GatewayServer) -> Vec<LogEntry> {
    let response = server
        .build_router()
        .oneshot(Request::get("/dashboard/logs").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    serde_json::from_slice(&body).expect("dashboard logs should be LogEntry JSON")
}

/// Poll the log until `done` holds or `timeout` passes; returns the last read.
async fn poll_logs(
    server: &GatewayServer,
    timeout: Duration,
    done: impl Fn(&[LogEntry]) -> bool,
) -> Vec<LogEntry> {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let rows = logs(server).await;
        if done(&rows) || tokio::time::Instant::now() >= deadline {
            return rows;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// F-12: a provider whose in-flight slots stay exhausted rejects with the
/// usual saturated-provider 503 AND leaves one `slot_saturated` `#attempt`
/// row. Before this, the reject surfaced only as the request's terminal 503
/// with no per-try evidence in the ledger.
#[tokio::test]
async fn slot_saturated_reject_writes_attempt_ledger_row() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_body())
                .set_delay(Duration::from_secs(3)),
        )
        .mount(&upstream)
        .await;
    // Single slot + 1 s slot wait: the second request parks for the wait
    // window, then rejects.
    let server = GatewayServer::new(
        ledger_config(
            &[("tiny-provider", upstream.uri())],
            Some(("tiny-provider", 1, 1)),
        ),
        None,
    )
    .await
    .unwrap();

    // Hold the only slot with a slow request.
    let holder_router = server.build_router();
    let holder = tokio::spawn(async move {
        holder_router
            .oneshot(chat_request())
            .await
            .map(|_| ())
            .unwrap()
    });
    tokio::time::sleep(Duration::from_millis(300)).await;

    let rejected = server
        .build_router()
        .oneshot(chat_request())
        .await
        .unwrap();
    // Terminal status is the AllProvidersFailed aggregate (502); the
    // saturated try itself is evidenced by the `slot_saturated` ledger row.
    assert_eq!(
        rejected.status(),
        StatusCode::BAD_GATEWAY,
        "a single saturated provider fails the request"
    );

    // Let the holder finish so its outcome row lands and the log settles.
    tokio::time::timeout(Duration::from_secs(10), holder)
        .await
        .expect("holder request completes")
        .unwrap();

    let rows = poll_logs(&server, Duration::from_secs(5), |rows| {
        rows.iter()
            .any(|row| row.path == ATTEMPT_PATH && row.error_class.as_deref() == Some("slot_saturated"))
    })
    .await;
    let saturated: Vec<&LogEntry> = rows
        .iter()
        .filter(|row| row.path == ATTEMPT_PATH && row.error_class.as_deref() == Some("slot_saturated"))
        .collect();
    assert_eq!(saturated.len(), 1, "exactly one slot_saturated row: {rows:?}");
    assert_eq!(saturated[0].status_code, 503);
    assert_eq!(saturated[0].provider, "tiny-provider");
    assert!(saturated[0].duration_ms > 0, "{:?}", saturated[0]);
}

/// F-19: a group member dropped by selection because it is marked runtime-
/// gone leaves one content-free `deprecation_skip` `#attempt` row, while the
/// healthy member serves the request. Before this, the drop was invisible in
/// the ledger (the client only saw which provider answered).
#[tokio::test]
async fn gone_model_selection_drop_writes_deprecation_skip_row() {
    let gone = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_string("must not be reached"))
        .expect(0)
        .mount(&gone)
        .await;
    let healthy = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_body()))
        .mount(&healthy)
        .await;
    let server = GatewayServer::new(
        ledger_config(&[("gone-provider", gone.uri()), ("healthy-provider", healthy.uri())], None),
        None,
    )
    .await
    .unwrap();
    server
        .state
        .deprecation_state
        .record_runtime_gone("gone-provider", "gpt-4", chrono::Utc::now());

    let response = server
        .build_router()
        .oneshot(chat_request())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let rows = poll_logs(&server, Duration::from_secs(5), |rows| {
        rows.iter()
            .any(|row| row.error_class.as_deref() == Some("deprecation_skip"))
    })
    .await;
    let skips: Vec<&LogEntry> = rows
        .iter()
        .filter(|row| row.path == ATTEMPT_PATH && row.error_class.as_deref() == Some("deprecation_skip"))
        .collect();
    assert_eq!(skips.len(), 1, "exactly one deprecation_skip row: {rows:?}");
    assert_eq!(skips[0].provider, "gone-provider");
    assert_eq!(skips[0].status_code, 503);
    gone.verify().await;
    healthy.verify().await;
}
