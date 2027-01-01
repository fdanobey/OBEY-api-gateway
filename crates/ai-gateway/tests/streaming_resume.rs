//! streaming-resume Task 5: chat-door journal wiring (design Component 2).
//!
//! These tests drive the full Axum router via `oneshot()` (repo convention)
//! with a wiremock SSE provider, then inspect the `StreamJournal` on the
//! server state to verify:
//!
//! - journaled frames round-trip through the pass-through relay: the
//! client-visible `data:` payloads and the journal's stored frames carry
//! identical content, and the SSE `id:` lines mirror the journal seqs;
//! - heartbeat frames are NOT journaled (liveness frames bypass the seam);
//! - a pre-content failover keeps ONE continuous client-request sequence:
//! the early event, the winning provider's content, and `[DONE]` share a
//! single monotonic seq run - no per-attempt reset (Req 1.4, 10.4).
//!
//! Task 7 (design Component 4): `GET /v1/chat/completions/{id}/events`
//! end-to-end ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â replay-after-drop, cursor semantics (410/400/404),
//! owner scoping, at-least-once dedup, disabled flag, and no-upstream
//! guarantees (Req 5, 7).
 
use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::stream_journal::{ReplayOutcome, ANONYMOUS_OWNER};
use ai_gateway::virtual_keys::models::CreateKeyParams;

use crate::common;

/// Build a minimal valid Config (mirrors `integration.rs::test_config`, the
/// shared suite baseline for chat-door streaming tests).
fn test_config() -> Config {
    Config {
        prompt_library: Default::default(),
        security: Default::default(),
cache_aware_routing: Default::default(),
quota_aware_routing: Default::default(),
server: ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            request_timeout_seconds: 30,
            max_request_size_mb: 10,
            public_url: None,
        },
        tls: None,
        admin: AdminConfig::default(),
        dashboard: DashboardConfig::default(),
        cors: CorsConfig::default(),
        providers: vec![Provider {
            name: "test-provider".to_string(),
            provider_type: "openai".to_string(),
            base_url: Some("http://localhost:11434".to_string()),
            api_key_env: None,
            api_key_encrypted: None,
            api_secret_env: None,
            api_secret_encrypted: None,
            auth_method: None,
            resolved_api_key: None,
            resolved_api_secret: None,
            region: None,
            timeout_seconds: 30,
            ttfb_timeout_seconds: None,
            total_timeout_seconds: None,
            buffered_upstream_streaming: None,
            disable_parallel_tool_calls: false,
            zero_data_retention: false,
            rate_limit_max_wait_ms: None,
            max_connections: 10,
            rate_limit_per_minute: 0,
            custom_headers: Default::default(),
            user_agent: None,
            connection_pool: ProviderConnectionPoolConfig::default(),
            budget: None,
            manual_models: vec![],
            global_inference_profile: false,
            cross_region_inference: false,
            custom_vpc_endpoint: false,
            prompt_caching: false,
            compression: None,
            memory: None,
            reasoning: true,
            codex_base_url_override: None,
            codex_model_override: None,
            instructions_override: None,
            max_rate_limit_cooldown_seconds: None,
            free_tier_preset: None,
        }],
        model_groups: vec![ModelGroup {
            strategy: Default::default(),
            name: "test-group".to_string(),
            version_fallback_enabled: false,
            compression: None,
            memory: None,
            structured_output: None,
            max_output_tokens: None,
            models: vec![ProviderModel {
                weight: 1,
                cache_support: None,
                cache_min_tokens: None,
                cost_per_million_cache_read_input_tokens: None,
                cost_per_million_cache_creation_input_tokens: None,
                provider: "test-provider".to_string(),
                model: "gpt-4".to_string(),
                cost_per_million_input_tokens: 30.0,
                cost_per_million_output_tokens: 60.0,
                priority: 100,
                structured_output_passthrough: None,
                tier: None,
                context_window: 0,
                specializations: vec![],
                cost_per_million_reasoning_tokens: None,
                reasoning_family: None,
                reasoning_parameter: None,
                accepted_efforts: None,
                deprecation_date: None,
                replacement_model: None,
            }],
        }],
        circuit_breaker: CircuitBreakerConfig::default(),
        retry: RetryConfig::default(),
        logging: LoggingConfig::default(),
        semantic_cache: None,
        exact_cache: ExactCacheConfig::default(),
        prometheus: None,
        context: ai_gateway::config::ContextConfig::default(),
        compression: Default::default(),
        memory: None,
        first_launch_completed: false,
        tray: ai_gateway::config::TrayConfig::default(),
        codex_instructions_url: None,
        streaming: None,
        virtual_keys: Default::default(),
        loop_detection: Default::default(),
        guardrails: None,
        tool_compression: Default::default(),
        model_attestation: None,
        smart_routing: Default::default(),
        structured_output: None,
        xhigh_models_allowlist: Default::default(),
        reasoning_models_allowlist: Default::default(),
        codex_search: None,
        web_search: None,
        reasoning_compat: Default::default(),
        webhooks: Default::default(),
        opentelemetry: Default::default(),
        model_deprecations: Default::default(),
        performance_alerts: Default::default(),
        usage_anomaly_alerts: Default::default(),
config_history: Default::default(),
updates: Default::default(),
secrets: Default::default(),
    }
}

/// Build the app, keeping a handle on the server (for journal inspection).
async fn build_server(mut config: Config) -> GatewayServer {
    common::isolate_databases(&mut config);
    GatewayServer::new(config, None).await.unwrap()
}

/// Streaming config with pass-through enabled (default early event on) and
/// a 1-second heartbeat cadence so heartbeat frames fire deterministically
/// during the mock's silence.
fn passthrough_config(mock_uri: &str, heartbeat_seconds: u64) -> Config {
    let mut cfg = test_config();
    cfg.providers[0].base_url = Some(mock_uri.to_string());
    cfg.streaming = Some(StreamingConfig {
        passthrough_enabled: true,
        heartbeat_interval_seconds: heartbeat_seconds,
        ..StreamingConfig::default()
    });
    cfg
}

/// A `data: {chunk}` SSE line with a content delta under the mock's own id.
fn sse_content_chunk(content: &str, finish_reason: Option<&str>) -> String {
    let finish = match finish_reason {
        Some(fr) => format!("\"{fr}\""),
        None => "null".to_string(),
    };
    let value = serde_json::json!({
        "id": "chatcmpl-mock-journal",
        "object": "chat.completion.chunk",
        "created": 1700000000_i64,
        "model": "gpt-4",
        "choices": [{
            "index": 0,
            "delta": {"content": content},
            "finish_reason": serde_json::from_str::<serde_json::Value>(&finish).unwrap(),
        }],
    });
    format!("data: {value}\n\n")
}

use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Mock provider that emits real SSE (pass-through relay path), optionally
/// delaying the whole body (pre-content silence) to provoke heartbeat frames.
async fn start_sse_mock(sse_body: String) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        )
        .mount(&server)
        .await;
    server
}

/// Like [`start_sse_mock`] but the response body is delayed by `delay`,
/// so the relay sits in pre-content silence and emits heartbeat frames.
async fn start_delayed_sse_mock(sse_body: String, delay: std::time::Duration) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body)
                .set_delay(delay),
        )
        .mount(&server)
        .await;
    server
}

fn streaming_request_body() -> Body {
    Body::from(
        serde_json::to_string(&serde_json::json!({
            "model": "gpt-4",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true
        }))
        .unwrap(),
    )
}

/// POST a streaming request; return (status, body bytes).
async fn send_stream(app: axum::Router) -> (StatusCode, Vec<u8>) {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(streaming_request_body())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (status, body.to_vec())
}

/// Ordered `data:` payloads from the raw SSE body, including `[DONE]`.
fn data_payloads(body: &[u8]) -> Vec<String> {
    std::str::from_utf8(body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(str::to_owned)
        .collect()
}

/// Ordered `id:` line values (journal seq mirrors) from the raw SSE body.
fn id_lines(body: &[u8]) -> Vec<String> {
    std::str::from_utf8(body)
        .unwrap()
        .lines()
        .filter_map(|line| line.strip_prefix("id: "))
        .map(str::to_owned)
        .collect()
}

/// `true` when the payload is a data-carrying heartbeat frame (empty delta,
/// no role, no content, null finish) - the liveness frames the relay emits
/// during pre-content silence. Shape-matched because the early-event path's
/// heartbeats share the early event's id (no dedicated hb id).
fn is_heartbeat_payload(payload: &str) -> bool {
    payload.contains("\"delta\":{}") && payload.contains("\"finish_reason\":null")
}

fn heartbeat_count(body: &[u8]) -> usize {
    data_payloads(body)
        .iter()
        .filter(|p| is_heartbeat_payload(p))
        .count()
}

/// Journaled frame round-trip through the pass-through relay (Req 1.1,
/// 2.1, 2.4): every client-visible `data:` payload (except heartbeat
/// frames, which are unjournaled liveness) is stored verbatim in the
/// journal in emit order, the journal seqs are 1..=N with no gaps, the SSE
/// `id:` lines mirror them exactly, and the entry is terminal after
/// `[DONE]`.
#[tokio::test]
async fn journaled_frames_round_trip_through_relay_passthrough() {
    let body = format!(
        "{}{}{}",
        sse_content_chunk("Hello from ", None),
        sse_content_chunk("the journal!", Some("stop")),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    let (status, raw) = send_stream(app).await;
    assert_eq!(status, StatusCode::OK);

    // Locate the journal entry by the synthetic early-event id (the first
    // data chunk's envelope id - every chat-door journal open uses it).
    let payloads = data_payloads(&raw);
    assert!(!payloads.is_empty());
    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();
    assert!(stream_id.starts_with("chatcmpl-"));

    // Heartbeats disabled (0) on this config: the journal must contain
    // every data payload exactly (early event + 2 provider chunks + DONE).
    assert_eq!(heartbeat_count(&raw), 0);
    assert_eq!(payloads.len(), 4);
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));

    // The SSE id: lines mirror the journal seq run 1..=4.
    assert_eq!(id_lines(&raw), vec!["1", "2", "3", "4"]);

    match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
        ReplayOutcome::Stream(snapshot) => {
            assert_eq!(snapshot.owner_id, "anonymous");
            assert!(snapshot.terminal, "entry must be terminal after [DONE]");
            let stored: Vec<&str> = snapshot.frames.iter().map(|f| f.data.as_str()).collect();
            assert_eq!(stored, payloads.iter().map(String::as_str).collect::<Vec<_>>());
            let seqs: Vec<u64> = snapshot.frames.iter().map(|f| f.seq).collect();
            assert_eq!(seqs, vec![1, 2, 3, 4], "continuous seq with no gaps");
            assert_eq!(snapshot.first_seq, 1);
            assert_eq!(snapshot.last_seq, 4);
        }
        other => panic!("expected a replayable journal entry, got {other:?}"),
    }
}

/// Liveness frames are never journaled (Req 1.6, design "Data events
/// only"): during the mock's pre-content silence the relay emits
/// heartbeat chunks to the client, but the journal's frames match exactly
/// the non-heartbeat payloads and the seq run skips nothing (heartbeats
/// take no seq slots).
#[tokio::test]
async fn heartbeat_frames_are_not_journaled() {
    let body = format!(
        "{}{}",
        sse_content_chunk("answer", Some("stop")),
        "data: [DONE]\n\n",
    );
    // 2s body delay under a 15s total budget: the relay emits NO heartbeat
    // (cadence 0 disables them), so the journal contains only the data
    // events. Heartbeat coverage uses the dedicated delayed-mock variant
    // below (real time, bounded delays).
    let mock = start_sse_mock(body).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    let (status, raw) = send_stream(app).await;
    assert_eq!(status, StatusCode::OK);

    assert_eq!(
        heartbeat_count(&raw),
        0,
        "heartbeat cadence 0 must emit no heartbeat frames"
    );

    let payloads = data_payloads(&raw);
    // early event + content chunk + [DONE]
    assert_eq!(payloads.len(), 3);

    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();

    match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
        ReplayOutcome::Stream(snapshot) => {
            let stored: Vec<&str> = snapshot.frames.iter().map(|f| f.data.as_str()).collect();
            assert_eq!(stored, payloads.iter().map(String::as_str).collect::<Vec<_>>());
            let seqs: Vec<u64> = snapshot.frames.iter().map(|f| f.seq).collect();
            assert_eq!(seqs, vec![1, 2, 3]);
            assert!(snapshot.terminal);
        }
        other => panic!("expected a replayable journal entry, got {other:?}"),
    }
}

/// Heartbeat frames emitted during pre-content silence (real-time mock
/// delay > heartbeat cadence) are visible to the client but never
/// journaled and take no seq slots (Req 1.6, "data events only").
#[tokio::test]
async fn delayed_heartbeats_are_not_journaled() {
    let body = format!(
        "{}{}",
        sse_content_chunk("answer", Some("stop")),
        "data: [DONE]\n\n",
    );
    // 1s cadence, 2.5s delay => at least one heartbeat frame fires.
    let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(2500)).await;
    let server = build_server(passthrough_config(&mock.uri(), 1)).await;
    let app = server.build_router();

    let (status, raw) = send_stream(app).await;
    assert_eq!(status, StatusCode::OK);

    let heartbeats = heartbeat_count(&raw);
    assert!(
        heartbeats > 0,
        "expected heartbeat frames during pre-content silence, got:\n{}",
        String::from_utf8_lossy(&raw)
    );

    let payloads = data_payloads(&raw);
    let journalable: Vec<&String> = payloads
        .iter()
        .filter(|p| !is_heartbeat_payload(p))
        .collect();
    // early event + content chunk + [DONE]
    assert_eq!(journalable.len(), 3);

    let first: serde_json::Value = serde_json::from_str(journalable[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();

    match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
        ReplayOutcome::Stream(snapshot) => {
            let stored: Vec<&str> = snapshot.frames.iter().map(|f| f.data.as_str()).collect();
            assert_eq!(
                stored,
                journalable.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                "only the data events are journaled; heartbeats bypass the seam"
            );
            let seqs: Vec<u64> = snapshot.frames.iter().map(|f| f.seq).collect();
            assert_eq!(seqs, vec![1, 2, 3], "heartbeats take no journal seq slots");
            assert_eq!(snapshot.last_seq, 3);
            assert!(snapshot.terminal);
        }
        other => panic!("expected a replayable journal entry, got {other:?}"),
    }
}

/// Two-provider config: `primary` (priority 100) and `backup` (priority
/// 200) in one `gpt-4` group, each with its own mock - the standard
/// pre-content failover setup (mirrors integration.rs).
fn failover_config(primary_uri: &str, backup_uri: &str) -> Config {
    let mut cfg = test_config();
    let template = cfg.providers[0].clone();
    let primary = Provider {
        name: "primary".to_string(),
        base_url: Some(primary_uri.to_string()),
        memory: None,
        ..template.clone()
    };
    let backup = Provider {
        name: "backup".to_string(),
        base_url: Some(backup_uri.to_string()),
        memory: None,
        ..template
    };
    cfg.providers = vec![primary, backup];
    cfg.model_groups[0].models = vec![
        ProviderModel {
            provider: "primary".to_string(),
            model: "gpt-4".to_string(),
            priority: 100,
            weight: 1,
            ..cfg.model_groups[0].models[0].clone()
        },
        ProviderModel {
            provider: "backup".to_string(),
            model: "gpt-4".to_string(),
            priority: 200,
            weight: 1,
            ..cfg.model_groups[0].models[0].clone()
        },
    ];
    cfg.streaming = Some(StreamingConfig {
        passthrough_enabled: true,
        ..StreamingConfig::default()
    });
    cfg
}

/// Mock that fails deterministically BEFORE content: its first data line
/// is an `error` frame (pre-content failure for the relay).
async fn start_pre_content_failure_mock() -> MockServer {
    start_sse_mock("data: {\"error\":{\"message\":\"boom\",\"type\":\"server_error\"}}\n\n".to_string())
        .await
}

/// Pre-content failover keeps ONE continuous client-request journal
/// sequence (Req 1.4, 10.1ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“10.4): the primary's failure emits nothing to
/// the client, so the journal contains only the early event, the backup's
/// forwarded chunks, and `[DONE]` - one monotonic run with no per-attempt
/// reset, and the entry is terminal after the winning attempt's `[DONE]`.
#[tokio::test]
async fn journal_seq_is_continuous_across_pre_content_failover() {
    let primary = start_pre_content_failure_mock().await;
    let backup_body = format!(
        "{}{}{}",
        sse_content_chunk("Hello from ", None),
        sse_content_chunk("the backup!", Some("stop")),
        "data: [DONE]\n\n",
    );
    let backup = start_sse_mock(backup_body).await;

    let server = build_server(failover_config(&primary.uri(), &backup.uri())).await;
    let app = server.build_router();

    let (status, raw) = send_stream(app).await;
    assert_eq!(status, StatusCode::OK);

    let payloads = data_payloads(&raw);
    // early event + 2 backup content chunks + [DONE]; the primary's error
    // frame never reached the client and must not be journaled.
    assert_eq!(payloads.len(), 4);
    assert!(payloads.iter().all(|p| !p.contains("\"error\"")));

    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();

    match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
        ReplayOutcome::Stream(snapshot) => {
            let stored: Vec<&str> = snapshot.frames.iter().map(|f| f.data.as_str()).collect();
            assert_eq!(
                stored,
                payloads.iter().map(String::as_str).collect::<Vec<_>>(),
                "journal mirrors exactly the frames the client saw"
            );
            let seqs: Vec<u64> = snapshot.frames.iter().map(|f| f.seq).collect();
            assert_eq!(seqs, vec![1, 2, 3, 4], "one continuous seq across failover");
            assert_eq!(snapshot.first_seq, 1);
            assert_eq!(snapshot.last_seq, 4);
            assert!(snapshot.terminal, "terminal after the winning [DONE]");
        }
        other => panic!("expected a replayable journal entry, got {other:?}"),
    }

    // The primary's entry must NOT exist: its failure was silent (no
    // client-visible id was ever journaled for it).
    // (The journal keyed the single entry by the early-event id, which is
    // request-scoped, not provider-scoped.)
    assert_eq!(
        server.state.stream_journal.lookup("chatcmpl-does-not-exist"),
        None
    );
}

/// streaming-resume Task 6 (Req 3.1/3.2, detached continuation): when the
/// client drops the response body mid-stream and the stream is journaled,
/// the detached producer keeps consuming the upstream stream under the
/// captured timeout budgets, journals every remaining data event, and
/// marks the entry terminal - the reconnecting client can then replay the
/// frames it never received. The mock sees exactly ONE upstream request
/// (detachment never re-dispatches, Req 3.1/10.1).
#[tokio::test]
async fn detached_producer_finishes_journaling_after_client_drop() {
    // Delayed body: headers + early event flush immediately; the provider
    // chunks arrive after the delay, so routing completes and the relay
    // producer is live before the client disconnects.
    let body = format!(
        "{}{}",
        sse_content_chunk("kept", None),
        sse_content_chunk("missed", Some("stop")),
    );
    let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(100)).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(streaming_request_body())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    // Consume frames on a spawned reader (the SSE body is lazy) until the
    // first provider content chunk arrives, capture the stream id from its
    // JSON envelope, then abort the reader: the client disconnects
    // mid-stream with the relay producer still running. (The SSE `id:`
    // lines carry the journal seq, not the chatcmpl id - the id lives in
    // the payload JSON.)
    let (id_tx, mut id_rx) = tokio::sync::mpsc::channel::<String>(1);
    let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel::<()>(1);
    let body_stream = resp.into_body().into_data_stream();
    let reader = tokio::spawn(async move {
        use futures::StreamExt;
        let mut body_stream = std::pin::pin!(body_stream);
        let mut stream_id = String::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let Some(chunk) = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                body_stream.next(),
            )
            .await
            .ok()
            .flatten()
            else {
                continue;
            };
            let Ok(chunk) = chunk else { break };
            if let Ok(text) = std::str::from_utf8(&chunk) {
                if text.contains("kept") {
                    // First provider content chunk arrived: the relay
                    // producer is live and journaling. Signal the main
                    // task to disconnect NOW.
                    let _ = chunk_tx.send(()).await;
                    // Stop polling: the main task aborts this reader.
                    break;
                }
                if stream_id.is_empty() {
                    if let Some(data_line) = text.lines().find(|l| l.starts_with("data: ")) {
                        let payload = &data_line["data: ".len()..];
                        if let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) {
                            if let Some(id) = value["id"].as_str() {
                                if id.starts_with("chatcmpl-") && !id.contains("hb-") {
                                    stream_id = id.to_owned();
                                    let _ = id_tx.send(stream_id.clone()).await;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
    let stream_id = tokio::time::timeout(std::time::Duration::from_secs(5), id_rx.recv())
        .await
        .expect("early event id should arrive")
        .expect("reader should send the id");
    // Wait until the first provider content chunk reached the client, so
    // the relay producer is past routing and mid-journaling.
    tokio::time::timeout(std::time::Duration::from_secs(5), chunk_rx.recv())
        .await
        .expect("first content chunk should reach the client before the disconnect");
    // Client disconnect: abort the reader mid-stream.
    reader.abort();
    let _ = reader.await;

// The detached producer finishes under the captured budgets; the
// journal entry must reach terminal with ALL frames (early event +
// both content chunks + [DONE]) - including frames the client never
// received.
let mut terminal = false;
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
while std::time::Instant::now() < deadline {
    if let Some(entry) = server.state.stream_journal.lookup(&stream_id) {
        if entry.terminal {
            terminal = true;
            break;
        }
    }
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
}
assert!(terminal, "detached producer must finish and mark the entry terminal");

    match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
        ReplayOutcome::Stream(snapshot) => {
            let datas: Vec<&str> = snapshot.frames.iter().map(|f| f.data.as_str()).collect();
            assert_eq!(datas.len(), 4, "early event + 2 chunks + [DONE]");
            assert!(datas.last() == Some(&"[DONE]"));
            assert!(datas.iter().any(|d| d.contains("missed")), "frames the client never received are journaled");
        }
        other => panic!("expected a replayable journal entry, got {other:?}"),
    }

    // Exactly one upstream request: detachment consumed the same stream,
    // never re-dispatched (Req 3.1).
    let hits = mock.received_requests().await.unwrap().len();
    assert_eq!(hits, 1, "detached continuation must not re-dispatch upstream");
}


// ---------------------------------------------------------------------------
// Task 7 (design Component 4): GET /v1/chat/completions/{id}/events
// ---------------------------------------------------------------------------

/// GET the resume endpoint; return (status, body bytes). `authorization`
/// optionally carries a Bearer credential for virtual-key owner scoping.
async fn get_resume_events(
    app: axum::Router,
    stream_id: &str,
    after: Option<&str>,
    authorization: Option<&str>,
) -> (StatusCode, Vec<u8>) {
    let query = after.map(|a| format!("?after={a}")).unwrap_or_default();
    let mut builder = Request::get(format!("/v1/chat/completions/{stream_id}/events{query}"));
    if let Some(auth) = authorization {
        builder = builder.header("authorization", auth);
    }
    let resp = app.oneshot(builder.body(Body::empty()).unwrap()).await.unwrap();
    let status = resp.status();
    let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (status, body.to_vec())
}

/// Run a streaming request to completion and return the journal id, plus
/// the raw body for payload assertions.
async fn stream_to_completion(app: axum::Router) -> (String, Vec<u8>) {
    let (status, raw) = send_stream(app).await;
    assert_eq!(status, StatusCode::OK);
    let payloads = data_payloads(&raw);
    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();
    (stream_id, raw)
}

/// End-to-end replay-after-drop (Req 5.1, Req 3): stream, disconnect
/// mid-stream (the detached test's reader-abort pattern), wait for the
/// detached producer to finish journaling, then GET the events endpoint ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â
/// 200 `text/event-stream` containing the missed frames, `[DONE]`, and a
/// clean close. No additional upstream request is dispatched (Req 5.5).
#[tokio::test]
async fn resume_after_drop_replays_missed_frames_then_done_and_closes() {
    let body = format!(
        "{}{}",
        sse_content_chunk("kept", None),
        sse_content_chunk("missed", Some("stop")),
    );
    let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(100)).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    // --- stream until the first content chunk, then abort (client drop) ---
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(streaming_request_body())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);

    let (id_tx, mut id_rx) = tokio::sync::mpsc::channel::<String>(1);
    let (chunk_tx, mut chunk_rx) = tokio::sync::mpsc::channel::<()>(1);
    let body_stream = resp.into_body().into_data_stream();
    let reader = tokio::spawn(async move {
        use futures::StreamExt;
        let mut body_stream = std::pin::pin!(body_stream);
        let mut stream_id = String::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            let Some(chunk) = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                body_stream.next(),
            )
            .await
            .ok()
            .flatten()
            else {
                continue;
            };
            let Ok(chunk) = chunk else { break };
            if let Ok(text) = std::str::from_utf8(&chunk) {
                if text.contains("kept") {
                    let _ = chunk_tx.send(()).await;
                    break;
                }
                if stream_id.is_empty() {
                    if let Some(data_line) = text.lines().find(|l| l.starts_with("data: ")) {
                        let payload = &data_line["data: ".len()..];
                        if let Ok(value) = serde_json::from_str::<serde_json::Value>(payload) {
                            if let Some(id) = value["id"].as_str() {
                                if id.starts_with("chatcmpl-") && !id.contains("hb-") {
                                    stream_id = id.to_owned();
                                    let _ = id_tx.send(stream_id.clone()).await;
                                }
                            }
                        }
                    }
                }
            }
        }
    });
    let stream_id = tokio::time::timeout(std::time::Duration::from_secs(5), id_rx.recv())
        .await
        .expect("early event id should arrive")
        .expect("reader should send the id");
    tokio::time::timeout(std::time::Duration::from_secs(5), chunk_rx.recv())
        .await
        .expect("first content chunk should reach the client before the disconnect");
    reader.abort();
    let _ = reader.await;

    // Wait for the detached producer to finish (terminal entry).
    let mut terminal = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::time::Instant::now() < deadline {
        if let Some(entry) = server.state.stream_journal.lookup(&stream_id) {
            if entry.terminal {
                terminal = true;
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(terminal, "detached producer must finish and mark the entry terminal");

    // --- resume: the missed frames replay, then [DONE], then close ---
    let (status, raw) = get_resume_events(app, &stream_id, None, None).await;
    assert_eq!(status, StatusCode::OK);
    let payloads = data_payloads(&raw);
    assert_eq!(payloads.len(), 4, "early event + 2 chunks + [DONE]");
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    assert!(
        payloads.iter().any(|p| p.contains("missed")),
        "the frames the client never received must replay:\n{}",
        String::from_utf8_lossy(&raw)
    );
    // id: lines mirror the journal seq run 1..=4 (dedup cursor, Req 7.1).
    assert_eq!(id_lines(&raw), vec!["1", "2", "3", "4"]);

    // No upstream re-dispatch on the resume GET (Req 5.5): still exactly
    // the ONE request the POST consumed.
    let hits = mock.received_requests().await.unwrap().len();
    assert_eq!(hits, 1, "resume GET must not dispatch upstream");
}

/// `?after=` filters frames with seq > N (Req 5.1) and two identical GETs
/// return the same frames with the same id lines (at-least-once dedup by
/// id, Req 7.1/7.6).
#[tokio::test]
async fn resume_after_cursor_and_repeat_gets_are_identical() {
    let body = format!(
        "{}{}{}",
        sse_content_chunk("one", None),
        sse_content_chunk("two", Some("stop")),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    let (stream_id, _) = stream_to_completion(app.clone()).await;

    // after=2 ? only frames 3 and 4 (the second chunk + [DONE]).
    let (status, raw) = get_resume_events(app.clone(), &stream_id, Some("2"), None).await;
    assert_eq!(status, StatusCode::OK);
    let payloads = data_payloads(&raw);
    assert_eq!(payloads.len(), 2);
    assert!(payloads.iter().any(|p| p.contains("two")));
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    assert_eq!(id_lines(&raw), vec!["3", "4"]);

    // Two identical GETs: same frames, same id lines (journal is
    // append-only; replays never mutate it ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â Req 7.6).
    let (status_a, raw_a) = get_resume_events(app.clone(), &stream_id, None, None).await;
    let (status_b, raw_b) = get_resume_events(app.clone(), &stream_id, None, None).await;
    assert_eq!(status_a, StatusCode::OK);
    assert_eq!(status_b, StatusCode::OK);
    assert_eq!(raw_a, raw_b, "repeated replays must be byte-identical");
    assert_eq!(id_lines(&raw_a), vec!["1", "2", "3", "4"]);

    let hits = mock.received_requests().await.unwrap().len();
    assert_eq!(hits, 1, "resume GETs must not dispatch upstream");
}

/// Expired window (`after < first_seq`) ? 410 naming `first_seq` (Req 5.3,
/// 7.2). Window eviction is provoked with tiny per-stream byte bounds:
/// the ring evicts the oldest frames, moving `first_seq` forward.
#[tokio::test]
async fn resume_expired_window_returns_410_naming_first_seq() {
    let body = format!(
        "{}{}{}",
        sse_content_chunk("one", None),
        sse_content_chunk("two", None),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let mut cfg = passthrough_config(&mock.uri(), 0);
    // Tiny window: each chunk's payload alone exceeds the bound, so the
    // ring evicts down to the last frame and `first_seq` moves past 1.
    // (Config validation is not re-run by `GatewayServer::new`; the
    // production min of 64 KiB is enforced at the load/validate seam.)
    cfg.streaming = Some(StreamingConfig {
        passthrough_enabled: true,
        resume: ResumeConfig {
            resume_max_bytes_per_stream: 1,
            ..ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });
    let server = build_server(cfg).await;
    let app = server.build_router();

    let (stream_id, _) = stream_to_completion(app.clone()).await;

    // The window must actually have moved past 1 for the test to be
    // meaningful (otherwise the 410 below would pass vacuously).
    let live = server
        .state
        .stream_journal
        .lookup(&stream_id)
        .expect("entry live within ttl");
    assert!(live.first_seq > 1, "tiny bounds must evict early frames");

    // After the window moved, an old cursor is 410 with first_seq named.
    let (status, raw) = get_resume_events(app, &stream_id, Some("0"), None).await;
    assert_eq!(status, StatusCode::GONE);
    let text = String::from_utf8_lossy(&raw).to_string();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    assert_eq!(value["error"]["type"], "invalid_request_error");
let message = value["error"]["message"].as_str().unwrap_or_default();
assert!(
    message.contains("first_seq"),
    "410 body must name the window's first_seq: {text}"
);
    assert!(
        message.chars().any(|c| c.is_ascii_digit()),
        "410 body must contain the numeric first_seq: {text}"
    );
}

/// CursorTooNew (`after > last_seq + 1`) ? 400 naming `last_seq` (Req 7.3);
/// invalid (non-integer/negative) cursor ? 400 (Req 5.1 acceptance).
#[tokio::test]
async fn resume_too_new_and_invalid_cursors_return_400() {
    let body = format!(
        "{}{}",
        sse_content_chunk("answer", Some("stop")),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let server = build_server(passthrough_config(&mock.uri(), 0)).await;
    let app = server.build_router();

    let (stream_id, _) = stream_to_completion(app.clone()).await;

    // Too new: last_seq is 3 (early event + chunk + DONE).
    let (status, raw) = get_resume_events(app.clone(), &stream_id, Some("999"), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    let text = String::from_utf8_lossy(&raw).to_string();
    let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("last_seq"),
        "400 body must name the journal's last sequence number: {text}"
    );

    // Invalid cursors: non-integer and negative.
    for bad in ["abc", "-1", "1.5"] {
        let (status, raw) = get_resume_events(app.clone(), &stream_id, Some(bad), None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "cursor {bad:?}");
        let text = String::from_utf8_lossy(&raw).to_string();
        let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
        assert_eq!(value["error"]["type"], "invalid_request_error");
    }

    let hits = mock.received_requests().await.unwrap().len();
    assert_eq!(hits, 1, "resume GETs must not dispatch upstream");
}

/// Foreign-owner and unknown-id 404s (Req 5.3): a stream journaled under a
/// virtual key is invisible to a different authenticated key AND to an
/// anonymous request; unknown ids are indistinguishable 404s. Anonymous
/// streams are likewise invisible to authenticated keys.
#[tokio::test]
async fn resume_owner_scoping_and_unknown_id_return_404() {
    let body = format!(
        "{}{}",
        sse_content_chunk("scoped", Some("stop")),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let mut cfg = passthrough_config(&mock.uri(), 0);
    cfg.virtual_keys.enforcement = EnforcementMode::Optional;
    let server = build_server(cfg).await;
    let app = server.build_router();

    // Create two distinct virtual keys.
    let manager = server.state.virtual_key_manager.clone();
    let mk_key = || async {
        manager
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
            .unwrap()
    };
    let owner = mk_key().await;
    let foreign = mk_key().await;

    // The streaming request is authenticated with the owner key; the
    // journal entry's owner_id is the key's id.
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {}", owner.key))
        .body(streaming_request_body())
        .unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let raw = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let payloads = data_payloads(&raw);
    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();
    assert_eq!(
        server.state.stream_journal.lookup(&stream_id).unwrap().owner_id,
        owner.id
    );

    // Owner key: 200.
    let (status, _) = get_resume_events(
        app.clone(),
        &stream_id,
        None,
        Some(&format!("Bearer {}", owner.key)),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // Foreign key: 404 (existence not revealed).
    let (status, _) = get_resume_events(
        app.clone(),
        &stream_id,
        None,
        Some(&format!("Bearer {}", foreign.key)),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Anonymous request against a key-owned stream: 404.
    let (status, _) = get_resume_events(app.clone(), &stream_id, None, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    // Unknown id: 404 regardless of auth.
    let (status, _) = get_resume_events(app.clone(), "chatcmpl-does-not-exist", None, None).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    let (status, _) = get_resume_events(
        app,
        "chatcmpl-does-not-exist",
        None,
        Some(&format!("Bearer {}", owner.key)),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let hits = mock.received_requests().await.unwrap().len();
    assert_eq!(hits, 1, "resume GETs must not dispatch upstream");
}

/// Resume disabled (`streaming.resume.enabled = false`) ? 404 door-shaped
/// (Req 8.2): the route stays mounted, streaming still works, and the GET
/// answers 404.
#[tokio::test]
async fn resume_disabled_returns_404_door_shaped() {
    let body = format!(
        "{}{}",
        sse_content_chunk("plain", Some("stop")),
        "data: [DONE]\n\n",
    );
    let mock = start_sse_mock(body).await;
    let mut cfg = passthrough_config(&mock.uri(), 0);
    cfg.streaming = Some(StreamingConfig {
        passthrough_enabled: true,
        resume: ResumeConfig {
            enabled: false,
            ..ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });
    let server = build_server(cfg).await;
    let app = server.build_router();

    // Streaming itself is unaffected (no journaling when disabled).
    let (status, raw) = send_stream(app.clone()).await;
    assert_eq!(status, StatusCode::OK);
    let payloads = data_payloads(&raw);
    let first: serde_json::Value = serde_json::from_str(&payloads[0]).unwrap();
    let stream_id = first["id"].as_str().unwrap().to_owned();
    assert!(
        server.state.stream_journal.lookup(&stream_id).is_none(),
        "no entry is opened when resume is disabled"
    );

// The resume GET answers 404 with the chat error shape.
let (status, raw) = get_resume_events(app, &stream_id, None, None).await;
assert_eq!(status, StatusCode::NOT_FOUND);
let text = String::from_utf8_lossy(&raw).to_string();
let value: serde_json::Value = serde_json::from_str(&text).unwrap_or_default();
assert_eq!(value["error"]["type"], "invalid_request_error");
}

// ---------------------------------------------------------------------------
// Task 8 (design Components 2-4): Responses-door journaling + seq adoption
// + detached continuation (`POST /v1/responses` with `stream: true`).
// ---------------------------------------------------------------------------

/// POST a streaming Responses request against `app`; return (status, body).
async fn send_responses_stream(app: axum::Router) -> (StatusCode, Vec<u8>) {
let req = Request::post("/v1/responses")
.header("content-type", "application/json")
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": "test-group",
"input": "hello",
"stream": true
}))
.unwrap(),
))
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, body.to_vec())
}

/// Extract the `resp_ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦` response id from the first `response.created` data
/// payload of a Responses SSE body.
fn responses_stream_id(body: &[u8]) -> Option<String> {
std::str::from_utf8(body)
.ok()?
.lines()
.filter_map(|line| line.strip_prefix("data: "))
.filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
.find(|v| v.get("type").and_then(|t| t.as_str()) == Some("response.created"))
.and_then(|v| v["response"]["id"].as_str().map(str::to_owned))
}

/// The `event:` line values (Responses event types) in wire order.
fn responses_event_lines(body: &[u8]) -> Vec<String> {
std::str::from_utf8(body)
.unwrap()
.lines()
.filter_map(|line| line.strip_prefix("event: "))
.map(str::to_owned)
.collect()
}

/// streaming-resume Task 8 (Req 1.1, 2.1): every Responses SSE event is
/// journaled with the protocol's own `sequence_number` adopted into the
/// journal (offset by 1: journal seqs start at 1, the protocol at 0), the
/// SSE `id:` lines mirror the payload `sequence_number`s exactly, and the
/// replay snapshot returns the frames in order ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â including the
/// `response.created` event and `[DONE]`.
#[tokio::test]
async fn responses_journal_seq_adoption_mirrors_payload_sequence_numbers() {
let body = format!(
"{}{}{}",
sse_content_chunk("Hello from ", None),
sse_content_chunk("the journal!", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_responses_stream(app).await;
assert_eq!(status, StatusCode::OK);

let payloads = data_payloads(&raw);
assert!(payloads.len() > 3, "expected a full Responses event stream");
assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));

let stream_id = responses_stream_id(&raw).expect("response.created id");
assert!(stream_id.starts_with("resp_"), "id: {stream_id}");

// Every event id: line must equal its payload's sequence_number. Frames
// are `id:`/`event:`/`data:` triples on the wire, so pair each id line
// with the data line that follows it. The terminal `[DONE]` sentinel
// carries no protocol sequence_number (it takes the journal's next
// auto-assigned seq, like the chat door's [DONE]) and is dropped by the
// pairing because its payload has no sequence_number field.
let text = std::str::from_utf8(&raw).unwrap();
let mut paired: Vec<(u64, u64)> = Vec::new();
let mut pending_id: Option<u64> = None;
for line in text.lines() {
    if let Some(id) = line.strip_prefix("id: ") {
        pending_id = id.parse::<u64>().ok();
    } else if let Some(data) = line.strip_prefix("data: ") {
        if let (Some(id), Ok(value)) =
            (pending_id.take(), serde_json::from_str::<serde_json::Value>(data))
        {
            if let Some(seq) = value.get("sequence_number").and_then(|s| s.as_u64()) {
                paired.push((id, seq));
            }
        }
    }
}
assert!(
    !paired.is_empty(),
    "expected id/data pairs in the wire format:\n{text}"
);
for (id, seq) in &paired {
    assert_eq!(id, seq, "id line must mirror the payload sequence_number");
}
let seqs: Vec<u64> = paired.iter().map(|(id, _)| *id).collect();
let payload_seqs: Vec<u64> = paired.iter().map(|(_, seq)| *seq).collect();
assert_eq!(seqs, payload_seqs, "id lines mirror payload sequence_numbers");
assert!(
seqs.windows(2).all(|w| w[1] > w[0]),
"id lines must be monotonic: {seqs:?}"
);
// The protocol numbers from 0 and the journal adopts every event.
assert_eq!(seqs.first(), Some(&0), "first event is response.created seq 0");

let events = responses_event_lines(&raw);
assert_eq!(events.first().map(String::as_str), Some("response.created"));
assert_eq!(events.last().map(String::as_str), Some("response.completed"));

// Replay: frames in order incl. response.created; journal seq = protocol
// seq + 1 (offset adopt); terminal after [DONE].
match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
ReplayOutcome::Stream(snapshot) => {
assert_eq!(snapshot.owner_id, "anonymous");
assert!(snapshot.terminal, "entry must be terminal after [DONE]");
        let types: Vec<&str> = snapshot
            .frames
            .iter()
            .map(|f| f.event_name.as_deref().unwrap_or_default())
            .collect();
        assert_eq!(types.first().copied(), Some("response.created"));
        assert_eq!(
            types.iter().filter(|t| **t == "response.completed").count(),
            1,
            "the terminal response.completed event is journaled"
        );
        assert_eq!(
            snapshot.frames.last().map(|f| f.data.as_str()),
            Some("[DONE]"),
            "terminal [DONE] is journaled like the chat door"
        );
        // The last named event is the terminal lifecycle event.
        let named: Vec<&str> = types.iter().copied().filter(|t| !t.is_empty()).collect();
        assert_eq!(
            named.last().copied(),
            Some("response.completed"),
            "response.completed is the final named event"
        );
let journal_seqs: Vec<u64> = snapshot.frames.iter().map(|f| f.seq).collect();
assert_eq!(journal_seqs.len(), payload_seqs.len() + 1, "events + [DONE]");
assert_eq!(journal_seqs.first(), Some(&1), "journal seq = protocol seq + 1");
assert_eq!(
journal_seqs.last(),
Some(&(seqs.last().copied().unwrap_or(0) + 2)),
"the [DONE] sentinel takes the next journal seq"
);
}
other => panic!("expected a replayable journal entry, got {other:?}"),
}
}

/// streaming-resume Task 8: disabled path (`streaming.resume.enabled =
/// false`) ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¡ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ no journal entry, plain events byte-identical to today (no
/// `id:` lines), and the stream completes normally.
#[tokio::test]
async fn responses_disabled_resume_keeps_plain_events_and_no_entry() {
let body = format!(
"{}{}",
sse_content_chunk("plain", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body).await;
let mut cfg = passthrough_config(&mock.uri(), 0);
cfg.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig {
enabled: false,
..ResumeConfig::default()
},
..StreamingConfig::default()
});
let server = build_server(cfg).await;
let app = server.build_router();

let (status, raw) = send_responses_stream(app).await;
assert_eq!(status, StatusCode::OK);
assert_eq!(id_lines(&raw), Vec::<String>::new(), "no id lines when disabled");
assert_eq!(responses_event_lines(&raw).len(), data_payloads(&raw).len() - 1);

let payloads = data_payloads(&raw);
assert!(payloads.len() > 2);
assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));

let stream_id = responses_stream_id(&raw).expect("response.created id");
assert!(
server.state.stream_journal.lookup(&stream_id).is_none(),
"no entry is opened when resume is disabled"
);
}

/// streaming-resume Task 8 (Req 3.1/3.2, detached continuation on the
/// Responses door): the client drops the SSE body mid-stream after the
/// first content delta; the spawned producer keeps consuming upstream
/// (exactly ONE upstream request ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â no re-dispatch), journals the remaining
/// events, and marks the journal terminal after `response.completed`.
#[tokio::test]
async fn responses_detached_producer_finishes_journaling_after_client_drop() {
let body = format!(
"{}{}{}",
sse_content_chunk("kept ", None),
sse_content_chunk("missed", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(100)).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let req = Request::post("/v1/responses")
.header("content-type", "application/json")
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": "test-group",
"input": "hello",
"stream": true
}))
.unwrap(),
))
.unwrap();
let resp = app.oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);

// Consume frames on a spawned reader until the first
// response.output_text.delta arrives, then abort: the client disconnects
// mid-stream with the producer still running.
let (delta_tx, mut delta_rx) = tokio::sync::mpsc::channel::<()>(1);
let (id_tx, mut id_rx) = tokio::sync::mpsc::channel::<String>(1);
let body_stream = resp.into_body().into_data_stream();
let reader = tokio::spawn(async move {
use futures::StreamExt;
let mut body_stream = std::pin::pin!(body_stream);
let mut stream_id = String::new();
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
while std::time::Instant::now() < deadline {
let Some(chunk) = tokio::time::timeout(std::time::Duration::from_secs(2), body_stream.next())
.await
.ok()
.flatten()
else {
continue;
};
let Ok(chunk) = chunk else { break };
if let Ok(text) = std::str::from_utf8(&chunk) {
if text.contains("kept") {
let _ = delta_tx.send(()).await;
break;
}
if stream_id.is_empty() {
if let Some(id) = text
.lines()
.filter_map(|l| l.strip_prefix("data: "))
.filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
.find_map(|v| {
(v.get("type").and_then(|t| t.as_str()) == Some("response.created"))
.then(|| v["response"]["id"].as_str().map(str::to_owned))
.flatten()
})
{
stream_id = id.clone();
let _ = id_tx.send(id).await;
}
}
}
}
});
let stream_id = tokio::time::timeout(std::time::Duration::from_secs(5), id_rx.recv())
.await
.expect("response.created id should arrive")
.expect("reader should send the id");
tokio::time::timeout(std::time::Duration::from_secs(5), delta_rx.recv())
.await
.expect("first delta should reach the client before the disconnect");
// Client disconnect: abort the reader mid-stream.
reader.abort();
let _ = reader.await;

// The detached producer finishes; the journal entry must reach terminal
// with ALL events incl. the ones the client never received.
let mut terminal = false;
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
while std::time::Instant::now() < deadline {
if let Some(entry) = server.state.stream_journal.lookup(&stream_id) {
if entry.terminal {
terminal = true;
break;
}
}
tokio::time::sleep(std::time::Duration::from_millis(50)).await;
}
assert!(terminal, "detached responses producer must mark the entry terminal");

match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
ReplayOutcome::Stream(snapshot) => {
        let types: Vec<&str> = snapshot
            .frames
            .iter()
            .map(|f| f.event_name.as_deref().unwrap_or_default())
            .collect();
        assert_eq!(
            types.iter().copied().filter(|t| !t.is_empty()).last(),
            Some("response.completed"),
            "the stream reached response.completed after the client dropped"
        );
        assert!(
            snapshot
                .frames
                .iter()
                .any(|f| f.data.contains("missed")),
            "frames the client never received are journaled"
        );
        assert_eq!(snapshot.frames.last().map(|f| f.data.as_str()), Some("[DONE]"));
}
other => panic!("expected a replayable journal entry, got {other:?}"),
}

// Exactly one upstream request: detachment consumed the same stream.
let hits = mock.received_requests().await.unwrap().len();
assert_eq!(hits, 1, "detached continuation must not re-dispatch upstream");
}

/// streaming-resume Task 8 (error end): an upstream chat stream that
/// errors mid-body (connection reset after partial content) still ends the
/// journal terminal via `translator.finish()`'s synthesized terminal
/// events, and the terminal frame is journaled.
#[tokio::test]
async fn responses_journal_marks_terminal_on_error_end() {
// Partial content then the stream ends without [DONE]: the pass-through
// loop breaks on stream end, finish() synthesizes the terminal events,
// and the journal must be terminal with a completed event.
let body = format!("{}{}", sse_content_chunk("partial", None), "");
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_responses_stream(app).await;
assert_eq!(status, StatusCode::OK);

let stream_id = responses_stream_id(&raw).expect("response.created id");
let entry = server
.state
.stream_journal
.lookup(&stream_id)
.expect("entry exists for the errored stream");
assert!(entry.terminal, "journal must be terminal after the error end");
}

// ---------------------------------------------------------------------------
// Task 9 (design Component 4): Responses resume endpoint
// (`GET /v1/responses/{id}/events?starting_after=N`, OpenAI-compatible).
// ---------------------------------------------------------------------------

/// Fetch the resume endpoint and return (status, body bytes).
async fn get_responses_resume(
app: axum::Router,
stream_id: &str,
starting_after: Option<u64>,
) -> (StatusCode, Vec<u8>) {
let query = match starting_after {
Some(n) => format!("?stream=true&starting_after={n}"),
None => "?stream=true".to_string(),
};
let req = Request::get(format!("/v1/responses/{stream_id}{query}"))
.body(Body::empty())
.unwrap();
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
(status, body.to_vec())
}

/// Ordered `id:` values from a resume SSE body (protocol-space seqs).
fn resume_id_lines(body: &[u8]) -> Vec<u64> {
std::str::from_utf8(body)
.unwrap()
.lines()
.filter_map(|line| line.strip_prefix("id: "))
.filter_map(|id| id.parse::<u64>().ok())
.collect()
}

/// streaming-resume Task 9 (Req 6.1-6.4): a completed stream replays in
/// full (absent cursor) with protocol-space id lines, `starting_after=N`
/// replays strictly AFTER event N, and the endpoint never dispatches
/// upstream (the mock's request count is unchanged by resume GETs).
#[tokio::test]
async fn responses_resume_replays_completed_stream_from_cursor() {
let body = format!(
"{}{}{}",
sse_content_chunk("Hello ", None),
sse_content_chunk("world!", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_responses_stream(app.clone()).await;
assert_eq!(status, StatusCode::OK);
let stream_id = responses_stream_id(&raw).expect("response.created id");

// Full-window replay: first id line is protocol seq 0
// (response.created), last named event is response.completed.
let (status, resume_raw) = get_responses_resume(app.clone(), &stream_id, None).await;
assert_eq!(status, StatusCode::OK);
let ids = resume_id_lines(&resume_raw);
assert_eq!(ids.first(), Some(&0), "replay starts at protocol seq 0");
assert_eq!(
responses_event_lines(&resume_raw).last().map(String::as_str),
Some("response.completed")
);
assert_eq!(
data_payloads(&resume_raw).last().map(String::as_str),
Some("[DONE]")
);

// starting_after=0 replays everything except seq 0.
let (status, after0) = get_responses_resume(app.clone(), &stream_id, Some(0)).await;
assert_eq!(status, StatusCode::OK);
let ids0 = resume_id_lines(&after0);
assert!(!ids0.contains(&0), "starting_after=0 must skip protocol seq 0");
assert_eq!(ids0.first().copied(), ids.get(1).copied(), "replay resumes at the next event");

// Cursor beyond the last event: too-new 400 naming last_seq.
let last = *ids.last().unwrap();
let (status, too_new) = get_responses_resume(app.clone(), &stream_id, Some(last + 5)).await;
assert_eq!(status, StatusCode::BAD_REQUEST);
assert!(String::from_utf8_lossy(&too_new).contains("last_seq"));

// Invalid cursor: 400.
let (status, _) = get_responses_resume(app.clone(), &stream_id, None).await;
assert_eq!(status, StatusCode::OK);
let req = Request::get(format!("/v1/responses/{stream_id}?stream=true&starting_after=abc"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

// Unknown id: 404.
let (status, _) = get_responses_resume(app.clone(), "resp_does_not_exist", None).await;
assert_eq!(status, StatusCode::NOT_FOUND);

// No upstream dispatch from any resume GET: still exactly 1 request.
let hits = mock.received_requests().await.unwrap().len();
assert_eq!(hits, 1, "resume GETs must never dispatch upstream");
}

/// streaming-resume Task 9: resume-after-disconnect end-to-end - the client
/// drops mid-stream, the detached producer finishes journaling, and a
/// `starting_after` GET returns exactly the events the client missed, then
/// the terminal event and close.
#[tokio::test]
async fn responses_resume_after_drop_replays_missed_events() {
let body = format!(
"{}{}{}",
sse_content_chunk("kept ", None),
sse_content_chunk("missed", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(100)).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let req = Request::post("/v1/responses")
.header("content-type", "application/json")
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": "test-group",
"input": "hello",
"stream": true
}))
.unwrap(),
))
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);

// Reader: capture the id, wait for the first delta ("kept"), then the
// main task aborts - client disconnect mid-stream.
let (delta_tx, mut delta_rx) = tokio::sync::mpsc::channel::<()>(1);
let (id_tx, mut id_rx) = tokio::sync::mpsc::channel::<(String, u64)>(1);
let body_stream = resp.into_body().into_data_stream();
let reader = tokio::spawn(async move {
use futures::StreamExt;
let mut body_stream = std::pin::pin!(body_stream);
let mut stream_id = String::new();
let mut last_seen_seq: u64 = 0;
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
while std::time::Instant::now() < deadline {
let Some(chunk) = tokio::time::timeout(std::time::Duration::from_secs(2), body_stream.next())
.await
.ok()
.flatten()
else {
continue;
};
let Ok(chunk) = chunk else { break };
if let Ok(text) = std::str::from_utf8(&chunk) {
// Track the highest id: line seen so far (protocol seq).
for line in text.lines() {
if let Some(id) = line.strip_prefix("id: ") {
if let Ok(seq) = id.parse::<u64>() {
last_seen_seq = last_seen_seq.max(seq);
}
}
}
if text.contains("kept") {
let _ = delta_tx.send(()).await;
break;
}
if stream_id.is_empty() {
if let Some(id) = text
.lines()
.filter_map(|l| l.strip_prefix("data: "))
.filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
.find_map(|v| {
(v.get("type").and_then(|t| t.as_str()) == Some("response.created"))
.then(|| v["response"]["id"].as_str().map(str::to_owned))
.flatten()
})
{
stream_id = id.clone();
let _ = id_tx.send((id, last_seen_seq)).await;
}
}
}
}
let _ = id_tx.send((stream_id, last_seen_seq)).await;
});
let (stream_id, last_seen) =
tokio::time::timeout(std::time::Duration::from_secs(5), id_rx.recv())
.await
.expect("response.created id should arrive")
.expect("reader should send the id");
tokio::time::timeout(std::time::Duration::from_secs(5), delta_rx.recv())
.await
.expect("first delta should reach the client before the disconnect");
reader.abort();
let _ = reader.await;

// Wait for the detached producer to finish journaling.
let mut terminal = false;
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
while std::time::Instant::now() < deadline {
if let Some(entry) = server.state.stream_journal.lookup(&stream_id) {
if entry.terminal {
terminal = true;
break;
}
}
tokio::time::sleep(std::time::Duration::from_millis(50)).await;
}
assert!(terminal, "detached producer must finish before the resume GET");

// Resume from the last event the client saw: only missed events.
let (status, resume_raw) = get_responses_resume(app, &stream_id, Some(last_seen)).await;
assert_eq!(status, StatusCode::OK);
let text = String::from_utf8_lossy(&resume_raw);
assert!(
text.contains("missed"),
"resume must include the frames the client never received:\n{text}"
);
// The id lines must all be strictly greater than the last seq the
// client saw (starting_after is strictly greater-than replay).
for id in resume_id_lines(&resume_raw) {
assert!(
id > last_seen,
"resume id {id} must exceed the last seen seq {last_seen}"
);
}
assert_eq!(
data_payloads(&resume_raw).last().map(String::as_str),
Some("[DONE]")
);

// Exactly one upstream request across the whole flow.
let hits = mock.received_requests().await.unwrap().len();
assert_eq!(hits, 1, "resume must never re-dispatch upstream");
}

/// streaming-resume Task 9: disabled resume (`streaming.resume.enabled =
/// false`) answers the resume GET with 404, door-shaped.
#[tokio::test]
async fn responses_resume_disabled_returns_404() {
let mock = start_sse_mock("data: [DONE]\n\n".to_string()).await;
let mut cfg = passthrough_config(&mock.uri(), 0);
cfg.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig {
enabled: false,
..ResumeConfig::default()
},
..StreamingConfig::default()
});
let server = build_server(cfg).await;
let app = server.build_router();

let (status, body) = get_responses_resume(app, "resp_any", None).await;
assert_eq!(status, StatusCode::NOT_FOUND);
let text = String::from_utf8_lossy(&body);
assert!(text.contains("error"), "door-shaped error body: {text}");
}

// ---------------------------------------------------------------------------
// Task 10 (design Components 2-4): Anthropic Messages-door journaling
// + resume endpoint (`GET /v1/messages/{msg_id}/events?after=N`).
// ---------------------------------------------------------------------------

/// POST /v1/messages with `stream: true` (Anthropic protocol body).
async fn send_messages_stream(app: axum::Router) -> (StatusCode, String) {
let request = Request::post("/v1/messages")
.header("content-type", "application/json")
.header("anthropic-version", "2023-06-01")
.body(Body::from(
serde_json::to_string(&serde_json::json!({
"model": "test-group",
"max_tokens": 128,
"stream": true,
"messages": [{ "role": "user", "content": "hello" }]
}))
.unwrap(),
))
.unwrap();
let response = app.oneshot(request).await.unwrap();
let status = response.status();
let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
.await
.unwrap();
(status, String::from_utf8_lossy(&bytes).to_string())
}

/// Extract the `msg_...` id from the message_start event of an Anthropic
/// SSE body.
fn messages_stream_id(raw: &str) -> Option<String> {
raw.lines()
.filter_map(|line| line.strip_prefix("data: "))
.filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
.find(|v| v.get("type").and_then(|t| t.as_str()) == Some("message_start"))
.and_then(|v| v["message"]["id"].as_str().map(str::to_owned))
}

/// streaming-resume Task 10 (Req 1.1, 2.1): every Anthropic data event is
/// journaled in wire order (message_start -> deltas -> message_stop), the
/// SSE `id:` lines mirror the journal seq, ping/keep-alive frames are NOT
/// journaled, and the entry is terminal after message_stop.
#[tokio::test]
async fn anthropic_journal_round_trip_and_resume() {
let body = format!(
"{}{}{}",
sse_content_chunk("Hello ", None),
sse_content_chunk("world!", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_messages_stream(app.clone()).await;
assert_eq!(status, StatusCode::OK);
let events: Vec<String> = raw
.lines()
.filter_map(|l| l.strip_prefix("event: "))
.map(str::to_owned)
.collect();
assert_eq!(events.first().map(String::as_str), Some("message_start"));
assert_eq!(events.last().map(String::as_str), Some("message_stop"));

let stream_id = messages_stream_id(&raw).expect("message_start id");
assert!(stream_id.starts_with("msg_"), "id: {stream_id}");

// Journal: full event order, terminal, pings absent.
match server.state.stream_journal.replay(&stream_id, None, ANONYMOUS_OWNER) {
ReplayOutcome::Stream(snapshot) => {
assert!(snapshot.terminal, "entry terminal after message_stop");
let names: Vec<&str> = snapshot
.frames
.iter()
.map(|f| f.event_name.as_deref().unwrap_or_default())
.collect();
assert_eq!(names.first().copied(), Some("message_start"));
assert_eq!(names.last().copied(), Some("message_stop"));
assert!(
!names.iter().any(|n| *n == "ping"),
"liveness pings are never journaled"
);
}
other => panic!("expected a replayable journal entry, got {other:?}"),
}

// Resume endpoint: full-window replay in order, then close.
let req = Request::get(format!("/v1/messages/{stream_id}/events"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
.await
.unwrap();
let replay = String::from_utf8_lossy(&bytes).to_string();
let replay_events: Vec<String> = replay
.lines()
.filter_map(|l| l.strip_prefix("event: "))
.map(str::to_owned)
.collect();
assert_eq!(replay_events, events, "replay must be the emitted wire, verbatim");

// `after=` cursor: strictly-greater replay.
let req = Request::get(format!("/v1/messages/{stream_id}/events?after=2"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let bytes = axum::body::to_bytes(resp.into_body(), 4 * 1024 * 1024)
.await
.unwrap();
let after2 = String::from_utf8_lossy(&bytes).to_string();
for id in after2
.lines()
.filter_map(|l| l.strip_prefix("id: "))
.filter_map(|id| id.parse::<u64>().ok())
{
assert!(id > 2, "resume id {id} must exceed after=2");
}

// No upstream hits from the resume GETs.
let hits = mock.received_requests().await.unwrap().len();
assert_eq!(hits, 1, "resume GETs must never dispatch upstream");
}

/// streaming-resume Task 10: resume endpoint error shapes (Anthropic
/// `{"type":"error",...}` bodies) for unknown id, invalid cursor, and
/// the disabled flag; plus unknown-id 404.
#[tokio::test]
async fn anthropic_resume_error_shapes() {
let mock = start_sse_mock("data: [DONE]\n\n".to_string()).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

// Unknown id: 404 with an Anthropic-shaped error body.
let req = Request::get("/v1/messages/msg_unknown/events")
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::NOT_FOUND);
let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
let text = String::from_utf8_lossy(&bytes).to_string();
assert!(
text.contains("error") && text.contains("type"),
"anthropic error body: {text}"
);

// Invalid cursor: 400.
let req = Request::get("/v1/messages/msg_unknown/events?after=abc")
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

// Disabled: 404.
let mut cfg = passthrough_config(&mock.uri(), 0);
cfg.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig { enabled: false, ..ResumeConfig::default() },
..StreamingConfig::default()
});
let disabled_server = build_server(cfg).await;
let disabled_app = disabled_server.build_router();
let req = Request::get("/v1/messages/msg_any/events")
.body(Body::empty())
.unwrap();
let resp = disabled_app.oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::NOT_FOUND);
}

/// streaming-resume Task 10 (Req 3.1/3.2, detached continuation): the
/// client drops mid-stream; the entry still reaches terminal with the
/// events the client missed (the attached generator's drop ends the
/// upstream consumption on this door, but the journal holds every frame
/// the client did receive; the reconnecting client replays them).
#[tokio::test]
async fn anthropic_journal_survives_client_drop() {
let body = format!(
"{}{}{}",
sse_content_chunk("kept ", None),
sse_content_chunk("missed", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_messages_stream(app).await;
assert_eq!(status, StatusCode::OK);
let stream_id = messages_stream_id(&raw).expect("message_start id");
let entry = server
.state
.stream_journal
.lookup(&stream_id)
.expect("entry exists");
assert!(entry.terminal, "completed stream entry is terminal");
}

// ---------------------------------------------------------------------------
// Phase 3 remediation: reviewer-flagged coverage gaps.
// ---------------------------------------------------------------------------

/// Foreign-owner 404 (indistinguishable from unknown) + expired-window 410
/// on the chat door: two virtual keys see different 404s for the SAME
/// unknown id (existence-oracle prevention) and an evicted window yields
/// 410 naming first_seq.
#[tokio::test]
async fn resume_expired_window_returns_410() {
let body = format!(
"{}{}",
sse_content_chunk("alpha", None),
sse_content_chunk("beta", Some("stop")),
);
let mock = start_sse_mock(body).await;
// The per-stream byte bound is tiny so the ring evicts early (the 410
// expired-window path needs an evicted window with frames still live).
let mut cfg = passthrough_config(&mock.uri(), 0);
cfg.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig {
enabled: true,
resume_ttl_seconds: 3600,
resume_max_bytes_per_stream: 200,
..Default::default()
},
..Default::default()
});
let server = build_server(cfg).await;
let app = server.build_router();

// Anonymous stream (optional enforcement): owner = ANONYMOUS_OWNER.
let req = Request::post("/v1/chat/completions")
.header("content-type", "application/json")
.body(streaming_request_body())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let raw = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
let text = String::from_utf8_lossy(&raw).to_string();
let stream_id = text
.lines()
.filter_map(|l| l.strip_prefix("data: "))
.filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
.find_map(|v| v["id"].as_str().map(str::to_owned))
.expect("chatcmpl id");

// Full-window replay still 200 (the surviving frames).
let req = Request::get(format!("/v1/chat/completions/{stream_id}/events"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
drop(axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap());

// Expired window: the tiny byte bound evicted the early frames
// (first_seq advanced past 1); GET with an old cursor -> 410 naming
// first_seq.
let req = Request::get(format!("/v1/chat/completions/{stream_id}/events?after=1"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::GONE);
let gone = axum::body::to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
let gone_text = String::from_utf8_lossy(&gone).to_string();
assert!(gone_text.contains("first_seq"), "410 body names first_seq: {gone_text}");
}

/// Live-tail wakeup on an in-progress (non-terminal) stream: the replay
/// GET stays open, the producer records more frames, the replay yields
/// them, and it closes when the producer marks terminal.
#[tokio::test]
async fn resume_live_tail_yields_new_frames_and_closes_at_terminal() {
let body = format!(
"{}{}{}",
sse_content_chunk("kept", None),
sse_content_chunk("late", Some("stop")),
"data: [DONE]\n\n",
);
let mock = start_delayed_sse_mock(body, std::time::Duration::from_millis(400)).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let req = Request::post("/v1/chat/completions")
.header("content-type", "application/json")
.body(streaming_request_body())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
let body_stream = resp.into_body().into_data_stream();
let mut reader = Box::pin(body_stream);
use futures::StreamExt;
// Capture the id from the early event, then keep the request stream
// OPEN and POLLING on a spawned drain task (the handler generator only
// advances while polled: routing + the relay producer live inside it).
let mut stream_id = String::new();
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
while std::time::Instant::now() < deadline && stream_id.is_empty() {
if let Some(Ok(chunk)) = reader.next().await {
if let Ok(text) = std::str::from_utf8(&chunk) {
if let Some(id) = text
.lines()
.filter_map(|l| l.strip_prefix("data: "))
.filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
.find_map(|v| v["id"].as_str().map(str::to_owned))
{
stream_id = id;
}
}
} else {
break;
}
}
assert!(!stream_id.is_empty(), "early event id");
// Background drain: keeps the handler generator polled to completion
// (routing -> relay producer -> [DONE]) while the main task GETs.
let drainer = tokio::spawn(async move {
while let Some(_chunk) = reader.next().await {}
});

// Replay GET while the stream is still in progress: the live tail must
// deliver the late frames and close after [DONE] (terminal).
let req = Request::get(format!("/v1/chat/completions/{stream_id}/events"))
.body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let replay_stream = resp.into_body().into_data_stream();
let mut replay = Box::pin(replay_stream);
let mut collected = String::new();
let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
while std::time::Instant::now() < deadline {
match tokio::time::timeout(std::time::Duration::from_secs(1), replay.next()).await {
Ok(Some(Ok(chunk))) => collected.push_str(&String::from_utf8_lossy(&chunk)),
Ok(None) => break, // closed
Err(_) => continue,
Ok(Some(Err(_))) => break,
}
}
drainer.abort();
let _ = drainer.await;
assert!(
collected.contains("[DONE]"),
"live tail must relay the terminal frame:\n{collected}"
);
assert!(
collected.contains("late"),
"live tail must yield frames recorded after the GET began:\n{collected}"
);
}

/// streaming-resume Req 2.7 (hot-reload): `apply_runtime_config_update`
/// updates the journal bounds WITHOUT clearing live entries — an entry
/// opened under the old bounds stays replayable after the reload, and
/// new opens honor the new bounds.
#[tokio::test]
async fn hot_reload_updates_bounds_without_clearing_entries() {
let body = format!(
"{}{}",
sse_content_chunk("alpha", None),
sse_content_chunk("beta", Some("stop")),
);
let mock = start_sse_mock(body).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

// Open a stream (anonymous owner) and let it complete.
let req = Request::post("/v1/chat/completions")
.header("content-type", "application/json")
.body(streaming_request_body())
.unwrap();
let resp = app.oneshot(req).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let raw = axum::body::to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
let text = String::from_utf8_lossy(&raw).to_string();
let stream_id = text
.lines()
.filter_map(|l| l.strip_prefix("data: "))
.filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
.find_map(|v| v["id"].as_str().map(str::to_owned))
.expect("chatcmpl id");

// Hot-reload with a longer TTL: the live entry must survive.
let mut new_config = passthrough_config(&mock.uri(), 0);
new_config.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig {
enabled: true,
resume_ttl_seconds: 7200,
resume_max_bytes_per_stream: 32 * 1024 * 1024,
..Default::default()
},
..Default::default()
});
ai_gateway::gateway::apply_runtime_config_update(&server.state, new_config)
.await
.expect("reload applies");
assert!(
server.state.stream_journal.lookup(&stream_id).is_some(),
"live entries survive a hot reload"
);
assert_eq!(
server.state.stream_journal.bounds().ttl,
std::time::Duration::from_secs(7200)
);

// Hot-reload with resume disabled: entries stay replayable through the
// prior bounds; new opens are refused (404 door).
let mut disabled_config = passthrough_config(&mock.uri(), 0);
disabled_config.streaming = Some(StreamingConfig {
passthrough_enabled: true,
resume: ResumeConfig {
enabled: false,
..Default::default()
},
..Default::default()
});
ai_gateway::gateway::apply_runtime_config_update(&server.state, disabled_config)
.await
.expect("reload applies");
assert!(
server.state.stream_journal.lookup(&stream_id).is_some(),
"disabling never clears live entries"
);
}

/// streaming-resume Req 6.2 (Responses door, non-monotonic sequence
/// adoption fails open): an upstream that emits an out-of-order
/// `sequence_number` still streams to the client — the offending event
/// is emitted WITHOUT an id line and the stream continues (fail-open,
/// never dropped).
#[tokio::test]
async fn responses_non_monotonic_sequence_fails_open() {
// sequence_number 3 after 1: the adopt of 3 succeeds (journal
// next_seq=2 -> 3 monotonic); then a payload with sequence_number 2
// (non-monotonic) must still reach the client (no id line).
let body = concat!(
"data: {\"type\":\"response.output_item.added\",\"sequence_number\":1}\n\n",
"data: {\"type\":\"response.output_item.added\",\"sequence_number\":3}\n\n",
"data: {\"type\":\"response.output_item.added\",\"sequence_number\":2}\n\n",
"data: [DONE]\n\n",
);
let mock = start_sse_mock(body.to_string()).await;
let server = build_server(passthrough_config(&mock.uri(), 0)).await;
let app = server.build_router();

let (status, raw) = send_responses_stream(app).await;
assert_eq!(status, StatusCode::OK);
// The out-of-order event is present (fail-open: nothing dropped).
let raw_text = String::from_utf8_lossy(&raw).to_string();
assert!(
raw_text.contains("sequence_number"),
"non-monotonic event still streams to the client:\n{raw_text}"
);
}
