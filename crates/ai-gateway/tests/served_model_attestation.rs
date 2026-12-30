//! Served-model attestation counter/log call sites and end-to-end ledger
//! behavior (spec `served-model-attestation`, Task 4.2).
//!
//! Every upstream attempt that produces a response records exactly one
//! `obey_api_served_model_{inspected,mismatch,unknown}_total` counter,
//! keyed by the DISPATCHED `(provider, model)` pair (design D3), and a
//! mismatch additionally emits one structured warn (D6). The claim is
//! the upstream response's `model` field — persisted verbatim on the
//! outcome row's `served_model` column with the read-derived
//! `served_model_mismatch` flag (D5 rule).
//!
//! Harness follows the repo conventions: wiremock upstreams, the full
//! `GatewayServer` router exercised via `tower::ServiceExt::oneshot`
//! (no ports bound, no live server), and `common::isolate_databases`
//! for SQLite isolation.

use ai_gateway::config::{Config, EnforcementMode};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::logger::{LogEntry, LogFilter};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::json;
use std::time::Duration;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

const OUTCOME_PATH: &str = "/v1/chat/completions";
const GROUP: &str = "attestation-group";
const PROVIDER: &str = "attestation-provider";
const DISPATCHED_MODEL: &str = "gpt-4o";
const MISMATCH_PROVIDER: &str = "attestation-mismatch";
const HEALTHY_PROVIDER: &str = "attestation-healthy";

/// JSON chat completion body with an explicit served-model claim.
fn completion_json(served_model: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-attestation",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": served_model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "hi" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// SSE turn whose chunks carry `served_model` as their `model` claim,
/// a content delta, and a final usage frame (the shape the buffered
/// dispatch reassembles per ADR 0001).
fn sse_body(served_model: &str) -> String {
    format!(
        concat!(
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"hi\"}}}}],\"usage\":null}}\n\n",
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"{model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":null}}\n\n",
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"{model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":5,\"total_tokens\":15}}}}\n\n",
            "data: [DONE]\n\n"
        ),
        model = served_model
    )
}

/// Single-provider, single-model config: provider `PROVIDER` exposing
/// `DISPATCHED_MODEL` through group `GROUP`. Prometheus enabled on
/// `/metrics` so counter assertions can read the exposition.
fn attestation_config(upstream_uri: &str) -> Config {
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [{ "name": PROVIDER, "type": "openai", "base_url": upstream_uri }],
        "model_groups": [{
        "name": GROUP,
        "models": [{ "provider": PROVIDER, "model": DISPATCHED_MODEL, "priority": 1 }]
        }],
        "prometheus": { "enabled": true, "path": "/metrics" }
    }))
    .expect("attestation test configuration should deserialize");
    config.virtual_keys.enforcement = EnforcementMode::Disabled;
    // Deliberately NON-zero: a retry budget proves a mismatch is not
    // retry-eligible (a same-provider retry would still pass with budget 0).
    config.retry.max_retries_per_provider = 1;
    config.retry.backoff_sequence_seconds = vec![1];
    config.retry.jitter_enabled = false;
    config.exact_cache.enabled = false;
    config.cache_aware_routing.stickiness_ttl_seconds = 0;
    common::isolate_databases(&mut config);
    config
}

/// `block`-policy variant of [`attestation_config`] for the failover tests:
/// the same single group now exposes two providers (priority 1 = the
/// mismatching upstream, priority 2 = the healthy alternate) and the
/// served-model attestation policy is set to `block`.
fn block_config(first_upstream_uri: &str, second_upstream_uri: &str) -> Config {
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [
            { "name": MISMATCH_PROVIDER, "type": "openai", "base_url": first_upstream_uri },
            { "name": HEALTHY_PROVIDER, "type": "openai", "base_url": second_upstream_uri }
        ],
        "model_groups": [{
        "name": GROUP,
        "models": [
            { "provider": MISMATCH_PROVIDER, "model": DISPATCHED_MODEL, "priority": 1 },
            { "provider": HEALTHY_PROVIDER, "model": DISPATCHED_MODEL, "priority": 2 }
        ]
        }],
        "model_attestation": { "policy": "block" },
        "prometheus": { "enabled": true, "path": "/metrics" }
    }))
    .expect("attestation test configuration should deserialize");
    config.virtual_keys.enforcement = EnforcementMode::Disabled;
    // Non-zero retry budget (see `attestation_config`): every block test
    // still asserts each candidate is hit exactly once.
    config.retry.max_retries_per_provider = 1;
    config.retry.backoff_sequence_seconds = vec![1];
    config.retry.jitter_enabled = false;
    config.exact_cache.enabled = false;
    config.cache_aware_routing.stickiness_ttl_seconds = 0;
    common::isolate_databases(&mut config);
    config
}

fn chat_request(stream: bool) -> Request<Body> {
    Request::post(OUTCOME_PATH)
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": GROUP,
                "messages": [{ "role": "user", "content": "hello" }],
                "stream": stream
            })
            .to_string(),
        ))
        .unwrap()
}

async fn read_body(response: axum::response::Response) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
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

/// Poll the log until `done` holds over ALL rows, with the same 5 s / 50 ms
/// cadence as [`poll_logs`]. Returns the last read.
///
/// Use this when a test needs TWO rows that land in separate writes (an
/// `#attempt` row and the terminal outcome row): polling for the first row
/// alone can snapshot the log before the second one lands.
async fn poll_logs_for(server: &GatewayServer, done: impl Fn(&[LogEntry]) -> bool) -> Vec<LogEntry> {
    poll_logs(server, done).await
}

/// Parses `/metrics` text into a map of `sample_line_without_value -> value`
/// for attestation counters only, so tests compare exact series and counts.
fn attestation_samples(body: &str) -> std::collections::BTreeMap<String, f64> {
    body.lines()
        .filter(|l| l.starts_with("obey_api_served_model_"))
        .map(|l| {
            let (series, value) = l.rsplit_once(' ').expect("sample has a value");
            (series.to_string(), value.trim().parse::<f64>().expect("numeric value"))
        })
        .collect()
}

fn assert_attestation_samples(body: &str, expected: &[(String, f64)]) {
    let actual = attestation_samples(body);
    let expected: std::collections::BTreeMap<String, f64> = expected
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
    assert_eq!(actual, expected, "attestation counter samples must match exactly");
}

/// Builds the exact Prometheus sample line (series + value) for an
/// attestation counter, matching the exposition's label order and
/// no-space formatting from `served_model::write_prometheus`.
fn attestation_sample(metric: &str, provider: &str, model: &str, value: f64) -> (String, f64) {
    (
        format!("{metric}{{provider=\"{provider}\",model=\"{model}\"}}"),
        value,
    )
}

/// `GET /admin/circuit-breaker/states` payload: `{ "states": [...] }`, each
/// entry `{ "provider": "<provider:model>", "state": "closed"|"open"|"half_open" }`.
async fn circuit_breaker_states(server: &GatewayServer) -> serde_json::Value {
    let response = server
        .build_router()
        .oneshot(
            Request::get("/admin/circuit-breaker/states")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let text = read_body(response).await;
    serde_json::from_str(&text).expect("circuit breaker states payload is JSON")
}

async fn metrics(server: &GatewayServer) -> String {
    let response = server
        .build_router()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "metrics endpoint should be enabled");
    read_body(response).await
}

async fn outcome_row(server: &GatewayServer) -> LogEntry {
    let rows = poll_logs(server, |rows| {
        rows.iter()
            .any(|row| row.path == OUTCOME_PATH && row.status_code == 200)
    })
    .await;
    rows.iter()
        .find(|row| row.path == OUTCOME_PATH && row.status_code == 200)
        .expect("a 200 outcome row must be logged")
        .clone()
}

/// Buffered mismatch: JSON upstream claims `gpt-4o-mini` for a dispatched
/// `gpt-4o`. The outcome row persists the claim + mismatch flag, and
/// exactly one mismatch counter fires — never the inspected counter.
#[tokio::test]
async fn buffered_mismatch_persists_column_and_increments_counter() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    read_body(response).await;
    upstream.verify().await;

    let row = outcome_row(&server).await;
    assert_eq!(row.served_model.as_deref(), Some("gpt-4o-mini"));
    assert!(row.served_model_mismatch, "row: {row:?}");

    // Exactly one mismatch counter for the dispatched pair — and no other
    // attestation series (map equality rules out an inspected/unknown hit).
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_mismatch_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// ADR 0001 buffered dispatch: a NON-streaming client request still asks
/// the upstream for SSE and reassembles. The reassembled claim is
/// persisted and flagged, while the client sees normal JSON.
#[tokio::test]
async fn sse_reassembled_mismatch_persists_claim() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = read_body(response).await;
    let json: serde_json::Value = serde_json::from_str(&body)
        .expect("client must receive a reassembled JSON completion");
    assert_eq!(json["choices"][0]["message"]["content"], "hi");
    upstream.verify().await;

    let row = outcome_row(&server).await;
    assert_eq!(row.served_model.as_deref(), Some("gpt-4o-mini"));
    assert!(row.served_model_mismatch, "row: {row:?}");
}

/// Pass-through relay: a streaming client request forwards the upstream
/// SSE chunks verbatim while the relay records the first claim on the
/// handle; the outcome row carries it with the mismatch flag.
#[tokio::test]
async fn passthrough_stream_records_served_model_claim() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(true)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = read_body(response).await;
    assert!(body.contains("data:"), "client must receive SSE frames: {body}");
    assert!(body.contains("[DONE]"), "stream must terminate: {body}");
    upstream.verify().await;

    let row = outcome_row(&server).await;
    assert_eq!(row.served_model.as_deref(), Some("gpt-4o-mini"));
    assert!(row.served_model_mismatch, "row: {row:?}");

    // Pass-through mismatch fires exactly one counter for the dispatched pair.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_mismatch_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// No observable claim (no `model` field): `served_model` stays NULL,
/// no mismatch flag, and the unknown counter increments.
#[tokio::test]
async fn unknown_claim_persists_null_and_increments_unknown_counter() {
    let upstream = MockServer::start().await;
    let mut body = completion_json("ignored");
    body.as_object_mut().unwrap().remove("model");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    read_body(response).await;
    upstream.verify().await;

    let row = outcome_row(&server).await;
    assert_eq!(row.served_model, None, "row: {row:?}");
    assert!(!row.served_model_mismatch, "row: {row:?}");

    // No claim at all: exactly one unknown counter, nothing else.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_unknown_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// Date-suffix resolution (`gpt-4o` → `gpt-4o-2024-08-06`) is documented
/// alias-to-snapshot resolution per D5, NOT a mismatch: the inspected
/// counter increments.
#[tokio::test]
async fn matching_claim_increments_inspected_counter() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_json("gpt-4o-2024-08-06")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    read_body(response).await;
    upstream.verify().await;

    let row = outcome_row(&server).await;
    assert!(!row.served_model_mismatch, "row: {row:?}");

    // Date-suffix resolution counts as inspected — exactly once.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_inspected_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// Default policy (`log`) never alters responses: both a buffered and a
/// streaming mismatch answer 200 with the upstream content intact and no
/// error event.
#[tokio::test]
async fn log_policy_leaves_buffered_and_streaming_responses_unchanged() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")))
        .up_to_n_times(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body("gpt-4o-mini")),
        )
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    // Buffered (non-streaming client request, JSON upstream answer). The
    // gateway must NOT rewrite the upstream claim: the full JSON body is
    // exactly the upstream completion object with `model` still
    // `gpt-4o-mini`, and no attestation key is injected anywhere.
    let buffered = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(buffered.status(), StatusCode::OK);
    let buffered_body = read_body(buffered).await;
    let buffered_json: serde_json::Value =
        serde_json::from_str(&buffered_body).expect("buffered answer is JSON");
    assert_eq!(buffered_json, completion_json("gpt-4o-mini"));
    assert_eq!(buffered_json["model"], json!("gpt-4o-mini"));
    assert!(!buffered_body.contains("gateway_served_model"));

    // Streaming (pass-through relay). Exact ordered payload sequence: the
    // early `role` event, then the three relayed upstream frames in order
    // (content delta, finish frame, usage-only frame), then a single
    // terminal `[DONE]`. No error object and no attestation key anywhere.
    let streamed = server.build_router().oneshot(chat_request(true)).await.unwrap();
    assert_eq!(streamed.status(), StatusCode::OK);
    let streamed_headers = streamed.headers().clone();
    let streamed_body = read_body(streamed).await;
    let payloads = sse_data_payloads(&streamed_body);
    let early: serde_json::Value =
        serde_json::from_str(payloads[0]).expect("first payload is the early event");
    assert_eq!(
        early["choices"][0]["delta"],
        json!({ "role": "assistant" }),
        "first frame must be the early role event: {streamed_body}"
    );
    assert_eq!(early["object"], json!("chat.completion.chunk"));
    let content: serde_json::Value = serde_json::from_str(payloads[1]).expect("content chunk");
    assert_eq!(content["choices"][0]["delta"]["content"], json!("hi"));
    assert_eq!(content["model"], json!("gpt-4o-mini"));
    let finish: serde_json::Value = serde_json::from_str(payloads[2]).expect("finish chunk");
    assert_eq!(finish["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(finish["choices"][0]["delta"], json!({}));
    let usage: serde_json::Value = serde_json::from_str(payloads[3]).expect("usage chunk");
    assert_eq!(
        usage["usage"],
        json!({ "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 })
    );
    assert_eq!(usage["choices"], json!([]));
    assert_eq!(
        payloads.len(),
        5,
        "exactly early + 3 relayed frames + [DONE]: {streamed_body}"
    );
    assert_eq!(payloads[4], "[DONE]", "stream must terminate: {streamed_body}");
    for payload in &payloads[..4] {
        let value: serde_json::Value = serde_json::from_str(payload).expect("payload is JSON");
        assert!(
            value.get("error").is_none(),
            "log policy must not inject an error frame: {streamed_body}"
        );
    }
    assert!(
        !streamed_body.contains("gateway_served_model"),
        "log policy must not leak attestation data: {streamed_body}"
    );
    for (name, _value) in streamed_headers.iter() {
        let lower = name.as_str().to_ascii_lowercase();
        assert!(
            !lower.contains("attestation") && !lower.contains("served"),
            "no attestation-specific response header expected: {name}"
        );
    }
}

/// The served-model column is telemetry only: a mismatch row costs the
/// same as a matching-claim control and names the same provider/model.
#[tokio::test]
async fn served_model_column_does_not_alter_routing_or_cost() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")))
        .up_to_n_times(1)
        .mount(&upstream)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-2024-08-06")),
        )
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    // Mismatch request.
    let mismatch_response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(mismatch_response.status(), StatusCode::OK);
    read_body(mismatch_response).await;
    let mismatch_row = outcome_row(&server).await;

    // Matching-claim control (same usage, so cost must be identical).
    let control_response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(control_response.status(), StatusCode::OK);
    read_body(control_response).await;
    let rows = poll_logs(&server, |rows| {
        rows.iter()
            .filter(|row| row.path == OUTCOME_PATH && row.status_code == 200)
            .count()
            >= 2
    })
    .await;
    let control_row = rows
        .iter()
        .filter(|row| row.path == OUTCOME_PATH && row.status_code == 200)
        .find(|row| row.trace_id != mismatch_row.trace_id)
        .expect("the control request logs its own outcome row");

    assert_eq!(mismatch_row.cost, control_row.cost);
    assert_eq!(mismatch_row.provider, control_row.provider);
    assert_eq!(mismatch_row.responded_model, control_row.responded_model);
    assert_ne!(mismatch_row.served_model, control_row.served_model);
}

/// Read projections stay aligned: `/dashboard/logs`, `/dashboard/errors`
/// and the logger's own query path all carry `served_model` together
/// with the `served_model_mismatch` flag.
///
/// R11: the error-tab half drives a MISMATCH-CLASS failure (block policy,
/// single mismatching provider → 502 terminal row with class
/// `model_attestation_mismatch`) instead of an unrelated upstream 500, so
/// the assertion exercises a row that actually carries a claim instead of
/// passing vacuously on two absent fields.
#[tokio::test]
async fn read_projections_stay_aligned() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    read_body(response).await;
    upstream.verify().await;
    let row = outcome_row(&server).await;

    // `/dashboard/logs` RAW JSON carries both keys with exact values on the
    // served_model row (raw `serde_json::Value`, not a `LogEntry`
    // deserialization that would manufacture defaults).
    let logs_json = serde_json::to_value(&logs(&server).await).unwrap();
    let logs_rows = logs_json.as_array().expect("logs payload is an array");
    let logs_row = logs_rows
        .iter()
        .find(|entry| entry["trace_id"] == json!(row.trace_id))
        .expect("the attested outcome row is present");
    assert_eq!(logs_row["served_model"], json!("gpt-4o-mini"));
    assert_eq!(logs_row["served_model_mismatch"], json!(true));
    assert_eq!(logs_row["status_code"], json!(200));
    assert_eq!(logs_row["error_class"], json!(null));

    // Error-tab half: a MISMATCH-CLASS failure row. `block` policy with a
    // single mismatching provider leaves no candidate to fail over to, so
    // the terminal outcome is a 502 whose class is
    // `model_attestation_mismatch` and whose claim is the blocked response's
    // `model`.
    let mismatching = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&mismatching)
        .await;
    let failed_server =
        GatewayServer::new(attestation_block_single_config(&mismatching.uri()), None)
            .await
            .unwrap();
    let failed_response = failed_server
        .build_router()
        .oneshot(chat_request(false))
        .await
        .unwrap();
    assert_eq!(failed_response.status(), StatusCode::BAD_GATEWAY);
    read_body(failed_response).await;
    mismatching.verify().await;

    // Wait for the terminal row to land, then read BOTH projections. Each
    // must surface the same 502 outcome row with the claim and the flag.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    let (logs_json, errors_json) = loop {
        let logs_json = serde_json::to_value(&logs(&failed_server).await).unwrap();
        let errors_json = dashboard_errors(&failed_server).await;
        let logs_ready = terminal_502_outcome(&logs_json).is_some_and(|row| {
            row["served_model"] == json!("gpt-4o-mini")
                && row["served_model_mismatch"] == json!(true)
        });
        let errors_ready = terminal_502_outcome(&errors_json).is_some_and(|row| {
            row["served_model"] == json!("gpt-4o-mini")
                && row["served_model_mismatch"] == json!(true)
        });
        if (logs_ready && errors_ready) || tokio::time::Instant::now() >= deadline {
            break (logs_json, errors_json);
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };

	for (label, payload) in [("logs", &logs_json), ("errors", &errors_json)] {
		let outcome = terminal_502_outcome(payload).unwrap_or_else(|| {
			panic!("the 502 terminal outcome row must appear on /dashboard/{label}: {payload}")
		});
		assert_eq!(
			outcome["path"],
			json!(OUTCOME_PATH),
			"/dashboard/{label} outcome path"
		);
		assert_eq!(outcome["status_code"], json!(502), "/dashboard/{label} status");
		assert_eq!(
			outcome["error_class"],
			json!("model_attestation_mismatch"),
			"/dashboard/{label} class"
		);
		assert_eq!(
			outcome["served_model"],
			json!("gpt-4o-mini"),
			"/dashboard/{label} served_model"
		);
		assert_eq!(
			outcome["served_model_mismatch"],
			json!(true),
			"/dashboard/{label} served_model_mismatch"
		);
	}

	// The Errors tab filters to status >= 400 (`recent_errors` sets
	// `min_status_code: Some(400)`), so the successful (200) log-policy
	// mismatch row on the FIRST server must never appear there — even
	// though it carries a claim and the mismatch flag.
	let first_server_errors = dashboard_errors(&server).await;
	let first_server_error_rows = first_server_errors
		.as_array()
		.expect("errors payload is an array");
	assert!(
		first_server_error_rows
			.iter()
			.all(|entry| entry["status_code"].as_u64().is_some_and(|code| code >= 400)),
		"/dashboard/errors must only carry status >= 400 rows: {first_server_errors}"
	);
	assert!(
		!first_server_error_rows
			.iter()
			.any(|entry| entry["trace_id"] == json!(row.trace_id)),
		"the 200 log-policy mismatch row must not appear on /dashboard/errors: {first_server_errors}"
	);

    // Structural check (second pass): every row that carries a claim on
    // either projection also carries the flag — the two keys never split.
    for (label, payload) in [("logs", &logs_json), ("errors", &errors_json)] {
        for row in payload.as_array().expect("projection payload is an array") {
            if row.get("served_model").is_some() {
                assert!(
                    row.get("served_model_mismatch").is_some(),
                    "served_model must never ride the {label} projection without its flag: {row}"
                );
            }
        }
    }

    // Logger query path: the stored entry itself carries the claim and
    // the read-derived mismatch flag.
    let entries = server
        .state
        .logger
        .query(LogFilter {
            trace_id: Some(row.trace_id.clone()),
            ..LogFilter::default()
        })
        .expect("logger query succeeds");
    let queried = entries
        .iter()
        .find(|entry| entry.path == OUTCOME_PATH)
        .expect("the outcome row is queryable by trace id");
    assert_eq!(queried.served_model.as_deref(), Some("gpt-4o-mini"));
    assert!(queried.served_model_mismatch);
}

/// Raw `/dashboard/errors?limit=25` payload (Errors tab projection).
async fn dashboard_errors(server: &GatewayServer) -> serde_json::Value {
    let response = server
        .build_router()
        .oneshot(
            Request::get("/dashboard/errors?limit=25")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let text = read_body(response).await;
    serde_json::from_str(&text).expect("errors payload is JSON")
}

/// The terminal outcome row (`path == OUTCOME_PATH`, status 502) inside a
/// projection payload, if present.
fn terminal_502_outcome(payload: &serde_json::Value) -> Option<&serde_json::Value> {
    payload.as_array().and_then(|rows| {
        rows.iter()
            .find(|row| row["path"] == json!(OUTCOME_PATH) && row["status_code"] == json!(502))
    })
}

/// `#attempt` marker rows for the chat outcome path (the per-try ledger
/// the failover machinery drains through `log_outcome`).
const ATTEMPT_PATH: &str = "/v1/chat/completions#attempt";

/// `block` policy + buffered mismatch with a healthy alternate: the
/// mismatching candidate is skipped (exactly one hit, one mismatch
/// counter, one `#attempt` ledger row with the attestation class) and
/// the healthy candidate serves the request.
#[tokio::test]
async fn block_buffered_mismatch_fails_over_to_healthy_candidate() {
    let mismatch_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&mismatch_server)
        .await;
    let healthy_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o")),
        )
        .expect(1)
        .mount(&healthy_server)
        .await;
    let server = GatewayServer::new(
        block_config(&mismatch_server.uri(), &healthy_server.uri()),
        None,
    )
    .await
    .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = read_body(response).await;
    let json: serde_json::Value = serde_json::from_str(&body).expect("healthy answer is JSON");
    assert_eq!(json["choices"][0]["message"]["content"], "hi");
    mismatch_server.verify().await;
    healthy_server.verify().await;
    // Non-zero retry budget (`max_retries_per_provider = 1`): each
    // candidate is still hit EXACTLY once — a mismatch is never retried.
    assert_eq!(
        mismatch_server.received_requests().await.unwrap().len(),
        1,
        "the blocked candidate must not be retried"
    );
    assert_eq!(
        healthy_server.received_requests().await.unwrap().len(),
        1,
        "the healthy candidate serves exactly once"
    );

	// The blocked attempt lands in the ledger with the attestation class,
	// AND the healthy outcome row is written. Both rows land in separate
	// writes, so poll until BOTH are present before asserting on the
	// snapshot (polling for the attempt row alone can race the outcome row).
	let rows = poll_logs_for(&server, |rows| {
		rows.iter().any(|row| {
			row.path == ATTEMPT_PATH
				&& row.error_class.as_deref() == Some("model_attestation_mismatch")
		}) && rows.iter().any(|row| row.path == OUTCOME_PATH && row.status_code == 200)
	})
	.await;
    let attempt_rows: Vec<&LogEntry> = rows
        .iter()
        .filter(|row| row.path == ATTEMPT_PATH)
        .collect();
    assert_eq!(
        attempt_rows.len(),
        1,
        "exactly one #attempt row for the blocked try: {attempt_rows:?}"
    );
    let attempt = attempt_rows[0];
    assert_eq!(attempt.provider, MISMATCH_PROVIDER);
    assert_eq!(attempt.model, DISPATCHED_MODEL);
    assert_eq!(attempt.error_class.as_deref(), Some("model_attestation_mismatch"));
    // R14: the buffered block-failover path records the mismatching claim on
    // the request handle, so this `#attempt` row carries the claim and the
    // read-derived mismatch flag (streaming mismatch rows already did).
    assert_eq!(
        attempt.served_model.as_deref(),
        Some("gpt-4o-mini"),
        "buffered mismatch #attempt row must carry the blocked claim: {attempt:?}"
    );
    assert_eq!(
        attempt.responded_model.as_deref(),
        Some(DISPATCHED_MODEL),
        "buffered mismatch #attempt row must carry the dispatch target: {attempt:?}"
    );
    assert!(
        attempt.served_model_mismatch,
        "buffered mismatch #attempt row must flag the mismatch: {attempt:?}"
    );

    // R14 (no pollution): the handle slot is request-level first-wins, but
    // the healthy candidate's outcome row takes its claim from the
    // per-response `gateway_served_model` extra, so the SUCCESS row must
    // still describe the healthy response — never the blocked claim.
    let outcome = rows
        .iter()
        .find(|row| row.path == OUTCOME_PATH && row.status_code == 200)
        .expect("the healthy outcome row is logged");
    assert_eq!(
        outcome.served_model.as_deref(),
        Some("gpt-4o"),
        "success row must carry the healthy claim, not the blocked one: {outcome:?}"
    );
    assert_eq!(outcome.responded_model.as_deref(), Some(DISPATCHED_MODEL));
    assert!(
        !outcome.served_model_mismatch,
        "success row must not be flagged as a mismatch: {outcome:?}"
    );

    // Exactly one mismatch counter for the blocked candidate and exactly
    // one inspected counter for the healthy one — nothing else.
    assert_attestation_samples(
        &metrics(&server).await,
        &[
            attestation_sample(
                "obey_api_served_model_inspected_total",
                HEALTHY_PROVIDER,
                DISPATCHED_MODEL,
                1.0,
            ),
            attestation_sample(
                "obey_api_served_model_mismatch_total",
                MISMATCH_PROVIDER,
                DISPATCHED_MODEL,
                1.0,
            ),
        ],
    );
}

/// `block` policy + every candidate mismatching: each blocked try gets
/// its own `#attempt` row carrying ITS OWN claim (the providers claim
/// different substitutes), and the terminal outcome is a 502 whose class
/// is `model_attestation_mismatch` and whose claim is the LAST attempt's.
#[tokio::test]
async fn block_buffered_all_candidates_mismatch_returns_502() {
    let first_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&first_server)
        .await;
    let second_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-nano")),
        )
        .expect(1)
        .mount(&second_server)
        .await;
    let server = GatewayServer::new(
        block_config(&first_server.uri(), &second_server.uri()),
        None,
    )
    .await
    .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = read_body(response).await;
    assert!(
        body.contains("model_attestation_mismatch"),
        "the client-visible error must name the class: {body}"
    );
    first_server.verify().await;
    second_server.verify().await;
    // Non-zero retry budget (`max_retries_per_provider = 1`): each blocked
    // candidate is still hit EXACTLY once — a mismatch is never retried.
    assert_eq!(
        first_server.received_requests().await.unwrap().len(),
        1,
        "the first blocked candidate must not be retried"
    );
    assert_eq!(
        second_server.received_requests().await.unwrap().len(),
        1,
        "the second blocked candidate must not be retried"
    );

	// One #attempt row per blocked candidate, both carrying the class and
	// the request-level claim. The providers claim different substitutes
	// (`gpt-4o-mini` vs `gpt-4o-nano`), which pins the exact semantics:
	// the handle slot is FIRST-wins per request, so both `#attempt` rows
	// record the FIRST blocked claim — never the second candidate's.
	let rows = poll_logs_for(&server, |rows| {
		rows.iter()
			.filter(|row| row.path == ATTEMPT_PATH && row.error_class.as_deref() == Some("model_attestation_mismatch"))
			.count()
			>= 2
			&& rows.iter().any(|row| row.path == OUTCOME_PATH && row.status_code == 502)
	})
	.await;
	let attempt_rows: Vec<&LogEntry> = rows
		.iter()
		.filter(|row| row.path == ATTEMPT_PATH)
		.collect();
	assert_eq!(
		attempt_rows.len(),
		2,
		"one #attempt row per blocked candidate: {attempt_rows:?}"
	);
	let first_attempt = attempt_rows
		.iter()
		.find(|row| row.provider == MISMATCH_PROVIDER)
		.expect("the priority-1 blocked try is logged");
	assert_eq!(first_attempt.model, DISPATCHED_MODEL);
	assert_eq!(first_attempt.error_class.as_deref(), Some("model_attestation_mismatch"));
	assert_eq!(
		first_attempt.served_model.as_deref(),
		Some("gpt-4o-mini"),
		"p1's own claim (also the request-level first claim): {first_attempt:?}"
	);
	assert_eq!(first_attempt.responded_model.as_deref(), Some(DISPATCHED_MODEL));
	assert!(
		first_attempt.served_model_mismatch,
		"p1's #attempt row must flag the mismatch: {first_attempt:?}"
	);
	let second_attempt = attempt_rows
		.iter()
		.find(|row| row.provider == HEALTHY_PROVIDER)
		.expect("the priority-2 blocked try is logged");
	assert_eq!(second_attempt.model, DISPATCHED_MODEL);
	assert_eq!(second_attempt.error_class.as_deref(), Some("model_attestation_mismatch"));
	assert_eq!(
		second_attempt.served_model.as_deref(),
		Some("gpt-4o-mini"),
		"p2's #attempt row carries the FIRST blocked claim (handle slot is first-wins), not its own: {second_attempt:?}"
	);
	assert_eq!(second_attempt.responded_model.as_deref(), Some(DISPATCHED_MODEL));
	assert!(
		second_attempt.served_model_mismatch,
		"p2's #attempt row must flag the mismatch: {second_attempt:?}"
	);

	// Terminal outcome row: 502 with the attestation class (derived from
	// the LAST attempt by `error_class_for`) and the request-level claim
	// (first-wins handle slot backfilled into the `from_error` context).
	let outcome = rows
		.iter()
		.find(|row| row.path == OUTCOME_PATH && row.status_code == 502)
		.expect("a 502 outcome row must be logged");
	assert_eq!(
		outcome.error_class.as_deref(),
		Some("model_attestation_mismatch"),
		"outcome: {outcome:?}"
	);
	assert_eq!(
		outcome.served_model.as_deref(),
		Some("gpt-4o-mini"),
		"terminal row carries the first-wins request claim: {outcome:?}"
	);
	assert!(
		outcome.served_model_mismatch,
		"terminal row must flag the mismatch: {outcome:?}"
	);

	// Each blocked candidate fired exactly one mismatch counter for the
	// shared dispatched pair — and nothing else.
	assert_attestation_samples(
		&metrics(&server).await,
		&[
			attestation_sample(
				"obey_api_served_model_mismatch_total",
				MISMATCH_PROVIDER,
				DISPATCHED_MODEL,
				1.0,
			),
			attestation_sample(
				"obey_api_served_model_mismatch_total",
				HEALTHY_PROVIDER,
				DISPATCHED_MODEL,
				1.0,
			),
		],
	);
}

/// Buffered `block` coverage never touches the circuit breaker: with
/// `circuit_breaker.failure_threshold = 1` a single counted failure would
/// open the breaker instantly, so a mismatch that ends 502 must leave NO
/// breaker entry for the mismatching `provider:model` (or a `closed` one
/// with zero failures) and must not increment any provider-failure
/// counter the exposition exposes.
#[tokio::test]
async fn block_buffered_mismatch_never_trips_circuit_breaker() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let mut config = attestation_block_single_config(&upstream.uri());
    config.circuit_breaker.failure_threshold = 1;
    let server = GatewayServer::new(config, None).await.unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    read_body(response).await;
    upstream.verify().await;

    // The terminal 502 row is logged before the breaker is inspected.
    poll_logs_for(&server, |rows| {
        rows.iter()
            .any(|row| row.path == OUTCOME_PATH && row.status_code == 502)
    })
    .await;

    let breaker_key = format!("{PROVIDER}:{DISPATCHED_MODEL}");
    let states = circuit_breaker_states(&server).await;
    let entries = states["states"]
        .as_array()
        .expect("states payload is an array");
    let entry = entries
        .iter()
        .find(|entry| entry["provider"] == json!(breaker_key));
    match entry {
        // The mismatch path creates no breaker at all (early return before
        // `get_circuit_breaker`), which is the strongest guarantee.
        None => {}
        Some(entry) => {
            assert_eq!(
                entry["state"], json!("closed"),
                "a mismatch must never open the breaker: {states}"
            );
        }
    }
    // No open/half-open breaker exists for any provider after the block.
    assert!(
        entries
            .iter()
            .all(|entry| entry["state"] == json!("closed")),
        "no breaker may be open or half_open after a blocked mismatch: {states}"
    );

    // The exposition exposes NO provider-health/breaker failure counter
    // (`record_provider_failure_with_reason` feeds only the admin health
    // snapshot, and the buffered block path never calls it), so the
    // breaker assertions above carry that guarantee. The one
    // failure-shaped series that DOES exist is the per-attempt LEDGER
    // counter, which the spec requires for every failed try: pin it to
    // exactly one 502 attempt row (no retry, no extra failure rows).
    let text = metrics(&server).await;
    let attempt_failure_samples: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("obey_api_provider_attempt_failures_total{"))
        .collect();
    assert_eq!(
        attempt_failure_samples,
        vec![format!(
            "obey_api_provider_attempt_failures_total{{provider=\"{PROVIDER}\",model=\"{DISPATCHED_MODEL}\",status_code=\"502\"}} 1"
        )
        .as_str()],
        "exactly one ledger attempt-failure row for the blocked try: {text}"
    );

    // The attestation counters themselves still fired exactly once.
    assert_attestation_samples(
        &text,
        &[attestation_sample(
            "obey_api_served_model_mismatch_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

// -- Task 5.2: streaming-path `block` enforcement (US-4.5/4.6/4.7) ---------

/// One-line SSE content chunk carrying `served_model` as its `model`
/// claim (used to build mid-stream sequences).
fn sse_claim_chunk(served_model: &str, content: &str) -> String {
 format!(
 "data: {}\n\n",
 json!({
 "id": "c1",
 "object": "chat.completion.chunk",
 "created": 1,
 "model": served_model,
 "choices": [{ "index": 0, "delta": { "content": content }, "finish_reason": null }]
 })
 )
}

/// Content chunk with NO `model` field (nothing to attest).
fn sse_anonymous_chunk(content: &str) -> String {
 format!(
 "data: {}\n\n",
 json!({
 "id": "c1",
 "object": "chat.completion.chunk",
 "created": 1,
 "choices": [{ "index": 0, "delta": { "content": content }, "finish_reason": null }]
 })
 )
}

fn sse_terminal() -> String {
 "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n".to_string()
}

/// SSE `data:` payloads of a streamed body, in order.
fn sse_data_payloads(body: &str) -> Vec<&str> {
 body.lines()
 .filter_map(|line| line.strip_prefix("data: "))
 .collect()
}

/// US-4.5: `block` + a first-chunk mismatch on the priority-1 provider
/// fails over BEFORE any content reaches the client. The client sees the
/// healthy candidate's content and a single `[DONE]`, with no error frame;
/// the blocked try lands in the ledger with the attestation class and
/// exactly one mismatch counter, the healthy one exactly one inspected.
#[tokio::test]
async fn block_first_chunk_mismatch_fails_over_to_next_candidate() {
 let mismatch_server = MockServer::start().await;
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(
 ResponseTemplate::new(200)
 .insert_header("content-type", "text/event-stream")
 .set_body_string(format!(
 "{}{}",
 sse_claim_chunk("gpt-4o-mini", "wrong model"),
 sse_terminal()
 )),
 )
 .expect(1)
 .mount(&mismatch_server)
 .await;
 let healthy_server = MockServer::start().await;
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(
 ResponseTemplate::new(200)
 .insert_header("content-type", "text/event-stream")
 .set_body_string(format!(
 "{}{}",
 sse_claim_chunk("gpt-4o", "right model"),
 sse_terminal()
 )),
 )
 .expect(1)
 .mount(&healthy_server)
 .await;
 let server = GatewayServer::new(
 block_config(&mismatch_server.uri(), &healthy_server.uri()),
 None,
 )
 .await
 .unwrap();

    let response = server.build_router().oneshot(chat_request(true)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = read_body(response).await;
    mismatch_server.verify().await;
    healthy_server.verify().await;
    // Non-zero retry budget (`max_retries_per_provider = 1`): each
    // candidate is still hit EXACTLY once — a mismatch is never retried.
    assert_eq!(
        mismatch_server.received_requests().await.unwrap().len(),
        1,
        "the blocked candidate must not be retried"
    );
    assert_eq!(
        healthy_server.received_requests().await.unwrap().len(),
        1,
        "the healthy candidate serves exactly once"
    );

 // The healthy candidate's content is delivered and the stream ends cleanly.
 assert!(
 body.contains("\"right model\""),
 "healthy candidate's content must reach the client: {body}"
 );
 let payloads = sse_data_payloads(&body);
 assert_eq!(
 payloads.last().copied(),
 Some("[DONE]"),
 "stream must end with [DONE]: {body}"
 );
 assert!(
 !body.contains("\"error\""),
 "pre-content failover must not leak an error frame: {body}"
 );
 assert!(
 !body.contains("wrong model"),
 "the blocked candidate's content must never be forwarded: {body}"
 );

 // The blocked try is in the ledger with the attestation class.
 let rows = poll_logs(&server, |rows| {
 rows.iter().any(|row| {
 row.path == ATTEMPT_PATH
 && row.error_class.as_deref() == Some("model_attestation_mismatch")
 })
 })
 .await;
 let attempt_rows: Vec<&LogEntry> = rows
 .iter()
 .filter(|row| row.path == ATTEMPT_PATH && row.provider == MISMATCH_PROVIDER)
 .collect();
 assert_eq!(
 attempt_rows.len(),
 1,
 "exactly one #attempt row for the blocked streaming try: {attempt_rows:?}"
 );
 assert_eq!(
 attempt_rows[0].error_class.as_deref(),
 Some("model_attestation_mismatch")
 );
 // R5: the blocked attempt's ledger row records the substitute claim
 // and derives the mismatch flag (the dispatched model is the
 // comparison target on exactly this row).
 assert_eq!(
 attempt_rows[0].served_model.as_deref(),
 Some("gpt-4o-mini"),
 "mismatch #attempt row must record the substitute claim: {attempt_rows:?}"
 );
 assert_eq!(
 attempt_rows[0].responded_model.as_deref(),
 Some(DISPATCHED_MODEL),
 "mismatch #attempt row carries the dispatched comparison target: {attempt_rows:?}"
 );
 assert!(
 attempt_rows[0].served_model_mismatch,
 "mismatch #attempt row must derive the mismatch flag: {attempt_rows:?}"
 );

 // Terminal outcome row for the served request carries the healthy claim.
 let rows = poll_logs(&server, |rows| {
 rows.iter()
 .any(|row| row.path == OUTCOME_PATH && row.status_code == 200)
 })
 .await;
 let outcome = rows
 .iter()
 .find(|row| row.path == OUTCOME_PATH && row.status_code == 200)
 .expect("a 200 outcome row must be logged");
 assert_eq!(outcome.served_model.as_deref(), Some("gpt-4o"));
 assert!(!outcome.served_model_mismatch, "outcome: {outcome:?}");

    // Exactly one mismatch counter for the blocked candidate and exactly
    // one inspected counter for the healthy one — the healthy candidate
    // never counts as mismatch (map equality rules out every extra series).
    assert_attestation_samples(
        &metrics(&server).await,
        &[
            attestation_sample(
                "obey_api_served_model_inspected_total",
                HEALTHY_PROVIDER,
                DISPATCHED_MODEL,
                1.0,
            ),
            attestation_sample(
                "obey_api_served_model_mismatch_total",
                MISMATCH_PROVIDER,
                DISPATCHED_MODEL,
                1.0,
            ),
        ],
    );
}

/// US-4.6: `block` + a mid-stream mismatch (content already forwarded) —
/// no failover is possible even when a healthy alternate EXISTS; the
/// client gets an SSE error frame typed `model_attestation_mismatch`
/// immediately before the sole `[DONE]`, the provider is hit exactly
/// once (no retry), the alternate is never consulted, and the ledger
/// records the failure class on the `#attempt` row while the outcome row
/// keeps the already-committed 200 (headers went out before the relay ran).
#[tokio::test]
async fn block_midstream_mismatch_emits_sse_error_and_fails_outcome() {
	let upstream = MockServer::start().await;
	Mock::given(method("POST"))
		.and(path("/v1/chat/completions"))
		.respond_with(
			ResponseTemplate::new(200)
				.insert_header("content-type", "text/event-stream")
				.set_body_string(format!(
					"{}{}{}",
					sse_anonymous_chunk("hello"),
					sse_claim_chunk("gpt-4o-mini", "more"),
					sse_terminal()
				)),
		)
		.expect(1)
		.mount(&upstream)
		.await;
	// Unused healthy alternate (priority 2, matching claim): proves no
	// failover is attempted after content has already streamed.
	let alternate = MockServer::start().await;
	Mock::given(method("POST"))
		.and(path("/v1/chat/completions"))
		.respond_with(
			ResponseTemplate::new(200)
				.insert_header("content-type", "text/event-stream")
				.set_body_string(format!(
					"{}{}",
					sse_claim_chunk("gpt-4o", "right model"),
					sse_terminal()
				)),
		)
		// Zero requests expected: wiremock verifies the mock was never hit.
		.expect(0)
		.mount(&alternate)
		.await;
	let server = GatewayServer::new(
		block_config(&upstream.uri(), &alternate.uri()),
		None,
	)
	.await
	.unwrap();

	let response = server.build_router().oneshot(chat_request(true)).await.unwrap();
	// The early event already committed a 200 SSE stream before the relay ran.
	assert_eq!(response.status(), StatusCode::OK);
	let body = read_body(response).await;
	upstream.verify().await;
	alternate.verify().await;

	// Pre-mismatch content is delivered; the mismatching chunk is not.
	assert!(body.contains("\"content\":\"hello\""), "pre-mismatch content: {body}");
	assert!(
		!body.contains("\"content\":\"more\""),
		"the mismatching chunk's content must not be forwarded: {body}"
	);
	assert!(
		!body.contains("right model"),
		"no failover content may appear after a mid-stream block: {body}"
	);

	// The typed error payload sits IMMEDIATELY before the sole [DONE].
	let payloads = sse_data_payloads(&body);
	assert_eq!(
		payloads.last().copied(),
		Some("[DONE]"),
		"error frame must be followed by [DONE]: {body}"
	);
	let error_payload: serde_json::Value =
		serde_json::from_str(payloads[payloads.len() - 2]).expect("payload before [DONE] is JSON");
	assert_eq!(
		error_payload["error"]["type"],
		json!("model_attestation_mismatch"),
		"the frame immediately before [DONE] must be the typed error: {body}"
	);
	assert!(
		error_payload.get("choices").is_none(),
		"the error frame must not carry choices: {body}"
	);
	let done_count = payloads.iter().filter(|payload| **payload == "[DONE]").count();
	assert_eq!(done_count, 1, "a single [DONE] must terminate the stream: {body}");

	// Exactly one #attempt row (the failed try) — no failover row — and it
	// carries the attestation failure class.
	let rows = poll_logs_for(&server, |rows| {
		rows.iter()
			.any(|row| row.path == ATTEMPT_PATH && row.error_class.as_deref() == Some("model_attestation_mismatch"))
			&& rows.iter()
				.any(|row| row.path == OUTCOME_PATH && row.served_model.is_some())
	})
	.await;
	let attempt_rows: Vec<&LogEntry> = rows
		.iter()
		.filter(|row| row.path == ATTEMPT_PATH)
		.collect();
	assert_eq!(
		attempt_rows.len(),
		1,
		"exactly the failed attempt row, no failover: {attempt_rows:?}"
	);
	assert_eq!(
		attempt_rows[0].provider,
		MISMATCH_PROVIDER,
		"the failed try belongs to the mismatching provider: {attempt_rows:?}"
	);
	assert_eq!(
		attempt_rows[0].error_class.as_deref(),
		Some("model_attestation_mismatch")
	);
	assert_eq!(attempt_rows[0].served_model.as_deref(), Some("gpt-4o-mini"));

	// Terminal outcome row. Headers (200) were already committed before
	// the relay ran, so the ledger keeps status 200 for the row itself;
	// the failure is recorded through the `#attempt` row's error_class
	// (asserted above) plus the persisted claim + mismatch flag here.
	let outcome = rows
		.iter()
		.find(|row| row.path == OUTCOME_PATH && row.served_model.is_some())
		.expect("the outcome row must be logged");
	assert_eq!(outcome.served_model.as_deref(), Some("gpt-4o-mini"));
	assert!(outcome.served_model_mismatch, "outcome: {outcome:?}");
	assert_eq!(outcome.status_code, 200, "outcome: {outcome:?}");
	assert_eq!(
		outcome.error_class.as_deref(),
		None,
		"the already-committed 200 outcome row carries no error class; the class lives on the #attempt row: {outcome:?}"
	);

	// Exactly one mismatch counter for the blocked try — and no inspected
	// counter for the never-consulted alternate.
	assert_attestation_samples(
		&metrics(&server).await,
		&[attestation_sample(
			"obey_api_served_model_mismatch_total",
			MISMATCH_PROVIDER,
			DISPATCHED_MODEL,
			1.0,
		)],
	);
}

/// Single-provider `block`-policy config for the mid-stream test (no
/// alternate to fail over to).
fn attestation_block_single_config(upstream_uri: &str) -> Config {
 let mut config = attestation_config(upstream_uri);
 config.model_attestation = Some(ai_gateway::config::ModelAttestationConfig {
 policy: ai_gateway::config::AttestationPolicy::Block,
 });
 config
}

/// Default `log` policy: a streaming first-chunk mismatch is recorded
/// but never blocked — content flows, `[DONE]` terminates, no error frame.
#[tokio::test]
async fn log_policy_streaming_mismatch_is_not_blocked() {
 let upstream = MockServer::start().await;
 Mock::given(method("POST"))
 .and(path("/v1/chat/completions"))
 .respond_with(
 ResponseTemplate::new(200)
 .insert_header("content-type", "text/event-stream")
 .set_body_string(format!(
 "{}{}",
 sse_claim_chunk("gpt-4o-mini", "hi"),
 sse_terminal()
 )),
 )
 .expect(1)
 .mount(&upstream)
 .await;
 let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
 .await
 .unwrap();

 let response = server.build_router().oneshot(chat_request(true)).await.unwrap();
 assert_eq!(response.status(), StatusCode::OK);
 let body = read_body(response).await;
 upstream.verify().await;

 assert!(body.contains("\"content\":\"hi\""), "content must flow under log policy: {body}");
 assert!(
 !body.contains("\"error\""),
 "log policy must not inject an error frame: {body}"
 );
 let payloads = sse_data_payloads(&body);
 assert_eq!(payloads.last().copied(), Some("[DONE]"), "clean [DONE]: {body}");

 let row = outcome_row(&server).await;
 assert_eq!(row.served_model.as_deref(), Some("gpt-4o-mini"));
 assert!(row.served_model_mismatch, "row: {row:?}");
}

// -- Review remediation (R1/R2): block policy never parks a mismatching --
// -- fallback candidate; the counter fires once per obtained response. --

/// JSON chat completion carrying only `reasoning_content` (no `content`,
/// no tool calls) with an explicit served-model claim.
fn reasoning_only_completion_json(served_model: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-attestation",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": served_model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": null, "reasoning_content": "Let me think about this." },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// JSON chat completion cut off by `finish_reason: "length"` with partial
/// content and an explicit served-model claim.
fn truncated_completion_json(served_model: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-attestation",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": served_model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "partial answer that got cut" },
            "finish_reason": "length"
        }],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// JSON chat completion with empty `choices` â€” rejected by
/// `response_has_content` even though the request succeeded upstream.
fn empty_completion_json(served_model: &str) -> serde_json::Value {
    json!({
        "id": "chatcmpl-attestation",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": served_model,
        "choices": [],
        "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
    })
}

/// R1: under `block`, a reasoning-only mismatching turn is never parked as
/// a last-resort candidate. Single provider, no alternate: the request ends
/// 502 with the attestation class instead of serving the reasoning content.
#[tokio::test]
async fn block_buffered_reasoning_only_mismatch_is_not_served_as_last_resort() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(reasoning_only_completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_block_single_config(&upstream.uri()), None)
        .await
        .unwrap();

    // Tool-using request so the reasoning-only branch is in play.
    let request = Request::post(OUTCOME_PATH)
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": GROUP,
                "messages": [{ "role": "user", "content": "hello" }],
                "tools": [{ "type": "function", "function": { "name": "noop", "parameters": { "type": "object" } } }],
                "stream": false
            })
            .to_string(),
        ))
        .unwrap();
    let response = server.build_router().oneshot(request).await.unwrap();
    assert_eq!(
        response.status(),
        StatusCode::BAD_GATEWAY,
        "a blocked reasoning-only mismatch must not be served as a last resort"
    );
    let body = read_body(response).await;
    assert!(
        body.contains("model_attestation_mismatch"),
        "terminal error must carry the attestation class: {body}"
    );
    assert!(
        !body.contains("Let me think about this"),
        "mismatching reasoning content must never reach the client: {body}"
    );
    upstream.verify().await;

    // Exactly one mismatch counter for the blocked try — nothing else.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_mismatch_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// R1: under `block`, a truncated mismatching partial is never parked as a
/// last-resort candidate. Single provider: 502 with the class, no partial
/// content served.
#[tokio::test]
async fn block_buffered_truncated_mismatch_is_not_served_as_last_resort() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(truncated_completion_json("gpt-4o-mini")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_block_single_config(&upstream.uri()), None)
        .await
        .unwrap();

    // An explicit max_tokens makes the finish_reason=length turn count as
    // a suspicious truncation (completion well below the cap).
    let request = Request::post(OUTCOME_PATH)
        .header("content-type", "application/json")
        .body(Body::from(
            json!({
                "model": GROUP,
                "messages": [{ "role": "user", "content": "hello" }],
                "max_tokens": 400,
                "stream": false
            })
            .to_string(),
        ))
        .unwrap();
    let response = server.build_router().oneshot(request).await.unwrap();
    assert_eq!(
        response.status(),
        StatusCode::BAD_GATEWAY,
        "a blocked truncated mismatch must not be served as a last resort"
    );
    let body = read_body(response).await;
    assert!(
        body.contains("model_attestation_mismatch"),
        "terminal error must carry the attestation class: {body}"
    );
    assert!(
        !body.contains("partial answer"),
        "mismatching partial content must never reach the client: {body}"
    );
    upstream.verify().await;

    // Exactly one mismatch counter for the blocked try — nothing else.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_mismatch_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// R2: a response rejected by `response_has_content` (empty `choices`) still
/// obtained a claim, so the counter fires even though nothing was served.
#[tokio::test]
async fn empty_response_still_counts_unknown_or_inspected_counter() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(empty_completion_json("gpt-4o")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    let _ = read_body(response).await;
    upstream.verify().await;

    // Claim present + matching -> Inspected, counted exactly once even
    // though the response was rejected as empty.
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_inspected_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}

/// R2: a plain successful response records the counter exactly once.
#[tokio::test]
async fn no_double_counting_on_success() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(completion_json("gpt-4o")),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let server = GatewayServer::new(attestation_config(&upstream.uri()), None)
        .await
        .unwrap();

    let response = server.build_router().oneshot(chat_request(false)).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    read_body(response).await;
    upstream.verify().await;

    // Inspected counter is exactly 1 — never 2 (map equality pins both the
    // series set and the count, so a `10`/`11` regression cannot pass).
    assert_attestation_samples(
        &metrics(&server).await,
        &[attestation_sample(
            "obey_api_served_model_inspected_total",
            PROVIDER,
            DISPATCHED_MODEL,
            1.0,
        )],
    );
}
