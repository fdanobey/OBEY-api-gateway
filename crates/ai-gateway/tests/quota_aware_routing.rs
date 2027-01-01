//! Integration tests for quota-aware routing (spec quota-aware-routing,
//! Task 9).
//!
//! Drives the real gateway via `tower::ServiceExt::oneshot()` against
//! wiremock upstreams — no bound ports, isolated SQLite databases —
//! following the same conventions as `routing_strategy.rs` and
//! `prompt_cache_routing.rs`.
//!
//! Seeding discipline: quota state is always observed the way production
//! observes it — a real dispatch whose upstream response carries
//! `x-ratelimit-*` headers (the shared `parse_quota_windows` grammar).
//! Selection is observed black-box through which upstream receives the
//! next request. Recorded windows are asserted through the public admin
//! view (`GET /admin/quota`).
//!
//! Fixture layout: every test config declares the warm-up groups
//! (`warm-*`, one provider each, unique model names) alongside the
//! two-provider `quota-group` up front, so warm-ups need no config
//! reload. Hot-reload is exercised only where the scenario is about
//! reload behavior ((d) preserve, (i) disable).
//!
//! Scenarios (a)-(i) map one-to-one to the tests below.

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::*;
use ai_gateway::gateway::{apply_runtime_config_update, GatewayServer};
use ai_gateway::models::openai::{Message, OpenAIRequest};
use ai_gateway::router::router::{StreamingResponse, ToolCompressionRestore};

use crate::common;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn base_config() -> Config {
    let mut config = Config {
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
        providers: vec![],
        model_groups: vec![],
        circuit_breaker: CircuitBreakerConfig::default(),
        retry: RetryConfig::default(),
        logging: LoggingConfig::default(),
        semantic_cache: None,
        exact_cache: ExactCacheConfig::default(),
        prometheus: None,
        context: ContextConfig::default(),
        compression: Default::default(),
        memory: None,
        first_launch_completed: false,
        tray: TrayConfig::default(),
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
    };
    // Zero same-provider retries keeps failover unambiguous: a second
    // upstream hit proves selection moved on.
    config.retry.max_retries_per_provider = 0;
    config
}

fn provider(name: &str, base_url: &str) -> Provider {
    Provider {
        name: name.to_string(),
        provider_type: "openai".to_string(),
        base_url: Some(base_url.to_string()),
        api_key_env: None,
        api_key_encrypted: None,
        api_secret_env: None,
        api_secret_encrypted: None,
        auth_method: None,
        resolved_api_key: None,
        resolved_api_secret: None,
        region: None,
        timeout_seconds: 30,
        ttfb_timeout_seconds: Some(5),
        total_timeout_seconds: Some(5),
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
    }
}

fn model(provider_name: &str, model_name: &str, priority: u32, cost: f64) -> ProviderModel {
    ProviderModel {
        weight: 1,
        provider: provider_name.to_string(),
        model: model_name.to_string(),
        priority,
        cost_per_million_input_tokens: cost,
        cost_per_million_output_tokens: cost,
        structured_output_passthrough: None,
        tier: None,
        context_window: 0,
        specializations: vec![],
        cache_min_tokens: None,
        cache_support: None,
        cost_per_million_cache_read_input_tokens: None,
        cost_per_million_cache_creation_input_tokens: None,
        cost_per_million_reasoning_tokens: None,
        reasoning_family: None,
        reasoning_parameter: None,
        accepted_efforts: None,
        deprecation_date: None,
        replacement_model: None,
    }
}

fn group(name: &str, models: Vec<ProviderModel>) -> ModelGroup {
    ModelGroup {
        strategy: RoutingStrategy::Priority,
        name: name.to_string(),
        version_fallback_enabled: false,
        compression: None,
        memory: None,
        structured_output: None,
        max_output_tokens: None,
        models,
    }
}

/// Warm group for one provider: `warm-{provider}` serving
/// `warm-{provider}-model` (unique model name keeps group resolution
/// unambiguous alongside the two-provider group).
fn warm_group(provider_name: &str) -> ModelGroup {
    group(
        &format!("warm-{provider_name}"),
        vec![model(
            provider_name,
            &format!("warm-{provider_name}-model"),
            1,
            1.0,
        )],
    )
}

fn chat_request(model_name: &str) -> OpenAIRequest {
    OpenAIRequest {
        model: model_name.to_string(),
        messages: vec![Message {
            role: "user".to_string(),
            content: serde_json::json!("hello"),
            extra: Default::default(),
        }],
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    }
}

fn ok_body() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-quota-routing",
        "object": "chat.completion",
        "created": 1700000000_i64,
        "model": "quota-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
}

/// 200 mock with OpenAI-style quota headers implying `remaining/limit`
/// headroom, resetting in `reset_secs`.
async fn mount_quota_ok(server: &MockServer, limit: u64, remaining: u64, reset_secs: u64) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(ok_body())
                .insert_header("x-ratelimit-limit-requests", limit.to_string())
                .insert_header("x-ratelimit-remaining-requests", remaining.to_string())
                .insert_header("x-ratelimit-reset-requests", format!("{reset_secs}s")),
        )
        .mount(server)
        .await;
}

async fn mount_ok(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_body()))
        .mount(server)
        .await;
}

async fn chat_count(server: &MockServer) -> usize {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .filter(|r| r.url.path() == "/v1/chat/completions")
        .count()
}

/// Dispatch one buffered client request through the gateway and return the
/// serving provider (the gateway stamps `gateway_provider` in the response
/// extras).
async fn serve_once(server: &GatewayServer, model_name: &str) -> String {
    let response = server
        .state
        .router
        .route_request(
            &chat_request(model_name),
            None,
            ToolCompressionRestore::default(),
            false,
        )
        .await
        .expect("dispatch succeeds");
    response
        .extra
        .get("gateway_provider")
        .and_then(|v| v.as_str())
        .unwrap_or_default()
        .to_string()
}

/// Candidate order for the named group, straight from the selection seam.
async fn selection_order(server: &GatewayServer, group_name: &str) -> Vec<String> {
    let resolved = server
        .state
        .config
        .read()
        .await
        .model_groups
        .iter()
        .find(|g| g.name == group_name)
        .cloned()
        .unwrap_or_else(|| panic!("group {group_name} must be configured"));
    let order = server
        .state
        .router
        .select_provider_order(&resolved, false)
        .await
        .expect("selection succeeds");
    order.into_iter().map(|pm| pm.provider).collect()
}

/// One plain client request via the axum router (HTTP surface, as in
/// `admin_quota.rs`).
async fn post_chat(app: axum::Router, model_name: &str) -> StatusCode {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&serde_json::json!({
                "model": model_name,
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .unwrap(),
        ))
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

/// One real dispatch against the provider's warm group: records its quota
/// windows from the upstream response headers.
async fn warm_up(server: &GatewayServer, provider_name: &str) {
    let app = server.build_router();
    let status = post_chat(app, &format!("warm-{provider_name}-model")).await;
    assert_eq!(status, StatusCode::OK, "warm-up on {provider_name}");
}

/// The `/admin/quota` providers array.
async fn admin_quota(server: &GatewayServer) -> serde_json::Value {
    let app = server.build_router();
    let req = Request::get("/admin/quota").body(Body::empty()).unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    json["providers"].clone()
}

/// `(limit, remaining)` of the provider's first recorded window.
async fn admin_windows(server: &GatewayServer, provider: &str) -> Option<(u64, u64)> {
    let providers = admin_quota(server).await;
    let entry = providers
        .as_array()?
        .iter()
        .find(|p| p["provider"] == provider)?;
    let windows = entry["windows"].as_array()?;
    let window = windows.first()?;
    Some((window["limit"].as_u64()?, window["remaining"].as_u64()?))
}

/// Cooldown expiry from the admin view (`exhausted_until`).
async fn admin_exhausted_until(server: &GatewayServer, provider: &str) -> Option<u64> {
    let providers = admin_quota(server).await;
    providers
        .as_array()?
        .iter()
        .find(|p| p["provider"] == provider)?
        .get("exhausted_until")
        .and_then(|v| v.as_u64())
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

async fn tokens_left(server: &GatewayServer, provider: &str) -> f64 {
    server
        .state
        .router
        .get_rate_limiter(provider)
        .await
        .get_tokens()
        .await
}

// ---------------------------------------------------------------------------
// (a) Equal-priority headroom preference without a failed attempt
// ---------------------------------------------------------------------------

/// Provider A reports ~10% headroom, provider B ~100%. Equal priority, B
/// costlier — so the baseline cost order would pick A. The quota key must
/// flip the preference to B on the very next selection, with no failed
/// attempt (no 429, no cooldown) in between.
#[tokio::test]
async fn headroom_preference_without_failed_attempt() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_quota_ok(&a, 100, 10, 3600).await; // 10% headroom
    mount_quota_ok(&b, 100, 100, 3600).await; // fresh

    let mut config = base_config();
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    // Warm-up: one real dispatch per provider records the windows.
    warm_up(&server, "a").await;
    warm_up(&server, "b").await;

    // The recorded windows are the differential signal (10/100 vs 100/100).
    assert_eq!(admin_windows(&server, "a").await, Some((100, 10)));
    assert_eq!(admin_windows(&server, "b").await, Some((100, 100)));

    // Order: fresh B ahead of cheap A — no failed attempt involved.
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["b".to_string(), "a".to_string()],
        "fresh provider must sort first"
    );

    // End-to-end: the next real dispatch lands on B without any 429.
    assert_eq!(chat_count(&a).await, 1, "warm-up only");
    assert_eq!(chat_count(&b).await, 1, "warm-up only");
    assert_eq!(serve_once(&server, "quota-model").await, "b");
    assert_eq!(chat_count(&a).await, 1, "no request may land on a");
    assert_eq!(chat_count(&b).await, 2, "b serves the request");
}

// ---------------------------------------------------------------------------
// (b) Cooldown gate precedence
// ---------------------------------------------------------------------------

/// A provider in an active upstream cooldown is dropped from the candidate
/// list entirely (health gate before ordering) — ordering never resurrects
/// it, even though its recorded quota windows look fresh.
#[tokio::test]
async fn cooldown_gate_excludes_provider_before_ordering() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_quota_ok(&a, 100, 10, 3600).await; // low headroom
    mount_quota_ok(&b, 100, 100, 3600).await; // fresh

    let mut config = base_config();
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    warm_up(&server, "a").await;
    warm_up(&server, "b").await;

    // Sanity without cooldown: headroom puts fresh `b` ahead of `a`
    // (despite a's cost advantage).
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["b".to_string(), "a".to_string()]
    );

    // Put a REAL upstream cooldown on b (the same pair of stores a 429
    // populates: per-router limiter cooldown + metrics deadline). The gate
    // must now drop `b` outright — quota ordering (which reads b's fresh
    // windows) never gets a chance to rank it.
    let limiter = server.state.router.get_rate_limiter("b").await;
    limiter.apply_cooldown(Duration::from_secs(600)).await;
    server
        .state
        .metrics
        .set_provider_cooldown("b", "rate limited".to_string(), now_unix() + 600);

    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["a".to_string()],
        "cooled provider must be excluded from candidates entirely"
    );

    // End-to-end: traffic lands on `a`, never on the cooled `b`.
    assert_eq!(serve_once(&server, "quota-model").await, "a");
    assert_eq!(chat_count(&b).await, 1, "cooled b never re-served");
}

// ---------------------------------------------------------------------------
// (c) 429 -> next-selection deprioritization
// ---------------------------------------------------------------------------

/// Provider A is fresh (quota order ranks it first), provider B is nearly
/// spent. A real 429 from A applies its cooldown: A's headroom reads 0.0
/// (cooldown-derived) and the next selection prefers B.
#[tokio::test]
async fn four_twenty_nine_deprioritizes_next_selection() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_quota_ok(&a, 100, 100, 3600).await; // fresh: ranks first
    mount_quota_ok(&b, 100, 10, 3600).await; // nearly spent

    let mut config = base_config();
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    warm_up(&server, "a").await;
    warm_up(&server, "b").await;

    // Precondition: quota order ranks fresh A first.
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["a".to_string(), "b".to_string()]
    );

    // A answers 429 once for the routed model (Retry-After present, so
    // the cooldown is a real upstream signal). With zero same-provider
    // retries the request fails over to B and A enters a cooldown. The
    // higher mock priority wins over the warm-up 200 mounted first.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({"model": "quota-model"})))
        .respond_with(
            ResponseTemplate::new(429)
                .set_body_string("rate limited")
                .insert_header("retry-after", "60"),
        )
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&a)
        .await;
    assert_eq!(serve_once(&server, "quota-model").await, "b");
    assert_eq!(chat_count(&a).await, 2, "warm-up + the 429 try");

    // Cooldown-derived state: the admin view reports A's exhaustion, and
    // the next selection excludes A outright (gate) — ordering cannot
    // resurrect it.
    assert!(
        admin_exhausted_until(&server, "a").await.is_some(),
        "a's 429 cooldown must surface in the quota view"
    );
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["b".to_string()],
        "cooled a must not re-enter selection"
    );

    // Next dispatch stays on B; A is never retried while cooled.
    assert_eq!(serve_once(&server, "quota-model").await, "b");
    assert_eq!(chat_count(&a).await, 2, "a stays cooled");
    assert_eq!(chat_count(&b).await, 3, "warm-up + failover + next dispatch");
}

// ---------------------------------------------------------------------------
// (d) Hot-reload preserves the store
// ---------------------------------------------------------------------------

/// `apply_runtime_config_update` must NOT clear the quota store (observa-
/// tional state, not routing state): after a reload, the warm-up windows
/// are still populated and the headroom ordering still applies.
#[tokio::test]
async fn hot_reload_preserves_quota_store() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_quota_ok(&a, 100, 10, 3600).await;
    mount_quota_ok(&b, 100, 100, 3600).await;

    let mut config = base_config();
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config.clone(), None).await.unwrap();

    warm_up(&server, "a").await;
    warm_up(&server, "b").await;

    // Hot-reload with an otherwise identical config.
    apply_runtime_config_update(&server.state, config)
        .await
        .expect("reload applies");

    // Store still populated after the reload.
    assert_eq!(admin_windows(&server, "a").await, Some((100, 10)));
    assert_eq!(admin_windows(&server, "b").await, Some((100, 100)));

    // And the ordering key still works post-reload.
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["b".to_string(), "a".to_string()]
    );
}

// ---------------------------------------------------------------------------
// (e) Streaming pass-through uses the same ordering
// ---------------------------------------------------------------------------

/// With `stream: true` and pass-through enabled, the same headroom
/// preference is observed: the costlier-but-fresh provider B serves the
/// streaming request.
#[tokio::test]
async fn streaming_passthrough_uses_quota_ordering() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    // Pass-through responses: SSE body with quota headers (the streaming
    // arm records windows from the same header grammar).
    for (server, limit, remaining) in [(&a, 100u64, 10u64), (&b, 100, 100)] {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .insert_header("x-ratelimit-limit-requests", limit.to_string())
                    .insert_header("x-ratelimit-remaining-requests", remaining.to_string())
                    .insert_header("x-ratelimit-reset-requests", "3600s")
                    .set_body_string("data: [DONE]\n\n"),
            )
            .mount(server)
            .await;
    }

    let mut config = base_config();
    config.streaming = Some(StreamingConfig {
        passthrough_enabled: true,
        ..Default::default()
    });
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    // Warm-up through the streaming arm (the mocks speak SSE): the
    // pass-through arm records the windows from the same headers.
    for provider_name in ["a", "b"] {
        let mut request = chat_request(&format!("warm-{provider_name}-model"));
        request.stream = true;
        server
            .state
            .router
            .route_request_streaming(&request, None, ToolCompressionRestore::default(), false)
            .await
            .unwrap_or_else(|e| panic!("warm-up on {provider_name}: {e}"));
    }

    // Streaming request: selection must reuse the same quota ordering.
    let mut request = chat_request("quota-model");
    request.stream = true;
    let response = server
        .state
        .router
        .route_request_streaming(&request, None, ToolCompressionRestore::default(), false)
        .await
        .expect("streaming dispatch succeeds");
    match response {
        StreamingResponse::PassThrough { provider, .. } => {
            assert_eq!(provider, "b", "fresh provider serves the stream");
        }
        StreamingResponse::Buffered(response) => {
            let served = response
                .extra
                .get("gateway_provider")
                .and_then(|v| v.as_str())
                .unwrap_or_default();
            assert_eq!(
                served, "b",
                "fresh provider must serve (buffered fallback still quota-ordered)"
            );
        }
    }
    assert_eq!(chat_count(&a).await, 1, "warm-up only");
    assert_eq!(chat_count(&b).await, 2, "b serves the stream");
}

// ---------------------------------------------------------------------------
// (f) ADR 0002 single-token invariant under quota routing
// ---------------------------------------------------------------------------

/// Mirrors `single_request_consumes_exactly_one_provider_rate_token`:
/// exactly one provider rate token is consumed per real upstream request,
/// here in a quota-routing scenario where the quota post-pass reorders
/// candidates before dispatch.
#[tokio::test]
async fn single_rate_token_per_upstream_request_with_quota_routing() {
    let a = MockServer::start().await;
    let b = MockServer::start().await;
    mount_quota_ok(&a, 100, 10, 3600).await;
    mount_quota_ok(&b, 100, 100, 3600).await;

    let mut config = base_config();
    // Bounded buckets (6/min refills 0.1 token/s: negligible sub-second)
    // make the invariant observable: tokens consumed must equal upstream
    // requests.
    config.providers = vec![provider("a", &a.uri()), provider("b", &b.uri())];
    config.providers[0].rate_limit_per_minute = 6;
    config.providers[1].rate_limit_per_minute = 6;
    config.model_groups = vec![
        group(
            "quota-group",
            vec![model("a", "quota-model", 1, 1.0), model("b", "quota-model", 1, 10.0)],
        ),
        warm_group("a"),
        warm_group("b"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    warm_up(&server, "a").await;
    warm_up(&server, "b").await;

    let before_a = tokens_left(&server, "a").await;
    let before_b = tokens_left(&server, "b").await;

    // Quota routing sends this dispatch to b (headroom key over cost).
    assert_eq!(serve_once(&server, "quota-model").await, "b");

    let sent_a = chat_count(&a).await - 1; // minus warm-up
    let sent_b = chat_count(&b).await - 1;
    let consumed_a = (before_a - tokens_left(&server, "a").await).round() as i64;
    let consumed_b = (before_b - tokens_left(&server, "b").await).round() as i64;
    assert_eq!(sent_a, 0, "quota routing must skip a");
    assert_eq!(sent_b, 1, "exactly one upstream request");
    assert_eq!(
        consumed_b, sent_b as i64,
        "tokens consumed must equal upstream requests (ADR 0002)"
    );
    assert_eq!(consumed_a, 0);
}

// ---------------------------------------------------------------------------
// (g) Reset-window tiebreak
// ---------------------------------------------------------------------------

/// Equal headroom fractions (inside the 0.05 band) with different reset
/// times: the sooner-resetting provider wins the tie even though it is
/// costlier — here observed end-to-end through which upstream is hit.
#[tokio::test]
async fn reset_window_tiebreak_prefers_sooner_reset() {
    let slow = MockServer::start().await;
    let fast = MockServer::start().await;
    // Same fraction 0.5 on both; reset 7200s vs 300s.
    mount_quota_ok(&slow, 1000, 500, 7200).await;
    mount_quota_ok(&fast, 1000, 500, 300).await;

    let mut config = base_config();
    config.providers = vec![
        provider("slow-reset", &slow.uri()),
        provider("fast-reset", &fast.uri()),
    ];
    // Baseline cost order prefers slow-reset (cheap); the tiebreak must
    // override it.
    config.model_groups = vec![
        group(
            "quota-group",
            vec![
                model("slow-reset", "quota-model", 1, 1.0),
                model("fast-reset", "quota-model", 1, 10.0),
            ],
        ),
        warm_group("slow-reset"),
        warm_group("fast-reset"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    warm_up(&server, "slow-reset").await;
    warm_up(&server, "fast-reset").await;

    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["fast-reset".to_string(), "slow-reset".to_string()],
        "sooner reset wins inside the equivalence band"
    );

    assert_eq!(serve_once(&server, "quota-model").await, "fast-reset");
    assert_eq!(chat_count(&slow).await, 1, "warm-up only");
    assert_eq!(chat_count(&fast).await, 2, "fast-reset serves");
}

// ---------------------------------------------------------------------------
// (h) Reserve-floor demote-only
// ---------------------------------------------------------------------------

/// A known candidate below `reserve_floor` sorts after an unknown candidate
/// (demote-only), but is NOT excluded: when it is the only provider it
/// still receives traffic.
#[tokio::test]
async fn reserve_floor_demotes_below_floor_but_never_excludes() {
    let low = MockServer::start().await;
    let unknown = MockServer::start().await;
    // 5% headroom < 0.10 default floor.
    mount_quota_ok(&low, 100, 5, 3600).await;
    mount_ok(&unknown).await; // no quota headers ever -> unknown

    let mut config = base_config();
    config.providers = vec![
        provider("low-quota", &low.uri()),
        provider("unknown-quota", &unknown.uri()),
    ];
    // Unknown is costlier; the floor demotion must still put it first.
    config.model_groups = vec![
        group(
            "quota-group",
            vec![
                model("low-quota", "quota-model", 1, 1.0),
                model("unknown-quota", "quota-model", 1, 10.0),
            ],
        ),
        // The only-candidate group for the not-excluded half: pre-declared
        // so no reload interferes with the recorded windows.
        group(
            "only-low",
            vec![model("low-quota", "only-low-model", 1, 1.0)],
        ),
        warm_group("low-quota"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();

    warm_up(&server, "low-quota").await;

    // Demoted below the (costlier) unknown candidate, still in the list.
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["unknown-quota".to_string(), "low-quota".to_string()],
        "below-floor candidate demotes behind unknown but stays in the list"
    );

    // Not excluded: as the only candidate it still serves traffic.
    assert_eq!(serve_once(&server, "only-low-model").await, "low-quota");
    assert_eq!(chat_count(&low).await, 2, "warm-up + served request");
}

// ---------------------------------------------------------------------------
// (i) Disable takes effect on next selection
// ---------------------------------------------------------------------------

/// With recorded quota that WOULD reorder (fresh-but-costly ahead of
/// nearly-spent-but-cheap), flipping `quota_aware_routing.enabled` to
/// false via a config update changes the next selection back to the pure
/// cost order — and the quota_routing order-change counter stops moving.
#[tokio::test]
async fn disable_applies_on_next_selection() {
    let cheap = MockServer::start().await;
    let fresh = MockServer::start().await;
    mount_quota_ok(&cheap, 100, 5, 3600).await; // 5% headroom
    mount_quota_ok(&fresh, 100, 100, 3600).await;

    let mut config = base_config();
    config.providers = vec![
        provider("cheap-spent", &cheap.uri()),
        provider("costly-fresh", &fresh.uri()),
    ];
    config.model_groups = vec![
        group(
            "quota-group",
            vec![
                model("cheap-spent", "quota-model", 1, 1.0),
                model("costly-fresh", "quota-model", 1, 10.0),
            ],
        ),
        warm_group("cheap-spent"),
        warm_group("costly-fresh"),
    ];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config.clone(), None).await.unwrap();

    warm_up(&server, "cheap-spent").await;
    warm_up(&server, "costly-fresh").await;

    // Enabled: headroom puts costly-fresh ahead of cheap-spent (both in
    // ordering and in the real dispatch).
    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["costly-fresh".to_string(), "cheap-spent".to_string()]
    );
    assert_eq!(serve_once(&server, "quota-model").await, "costly-fresh");
    let quota_changes_enabled = server
        .state
        .metrics
        .snapshot()
        .quota_routing_by_model_group
        .into_iter()
        .filter(|(group_name, _)| group_name == "quota-group")
        .map(|(_, count)| count)
        .sum::<u64>();
    assert!(
        quota_changes_enabled >= 1,
        "the enabled-phase reorder must have been counted"
    );

    // Disable the feature; next selection returns to the cost order.
    config.quota_aware_routing.enabled = false;
    apply_runtime_config_update(&server.state, config)
        .await
        .expect("reload applies");

    assert_eq!(
        selection_order(&server, "quota-group").await,
        vec!["cheap-spent".to_string(), "costly-fresh".to_string()],
        "disabled flag must stop headroom ordering on the next selection"
    );
    assert_eq!(serve_once(&server, "quota-model").await, "cheap-spent");

// The counter gains nothing from the disabled-phase selections.
let quota_changes_after = server
.state
.metrics
.snapshot()
.quota_routing_by_model_group
.into_iter()
.filter(|(group_name, _)| group_name == "quota-group")
.map(|(_, count)| count)
.sum::<u64>();
assert_eq!(
quota_changes_after, quota_changes_enabled,
"disabled flag means zero quota reads and zero recorded reorders"
);
}

/// Spec R6.2 names the validated admin config-save pipeline: toggling
/// `quota_aware_routing.enabled` through `PUT /admin/config` (validated,
/// persisted, hot-applied) must change the very next selection — not
/// just a direct `apply_runtime_config_update` call. The existing
/// direct-update test above stays as-is; this one drives the same
/// disable through the admin endpoint and asserts the same outcome.
#[tokio::test]
async fn disable_via_admin_config_save_applies_on_next_selection() {
let cheap = MockServer::start().await;
let fresh = MockServer::start().await;
mount_quota_ok(&cheap, 100, 5, 3600).await; // 5% headroom
mount_quota_ok(&fresh, 100, 100, 3600).await;

let mut config = base_config();
config.server.port = 8080; // PUT validation rejects port 0
config.providers = vec![
provider("cheap-spent", &cheap.uri()),
provider("costly-fresh", &fresh.uri()),
];
config.model_groups = vec![
group(
"quota-group",
vec![
model("cheap-spent", "quota-model", 1, 1.0),
model("costly-fresh", "quota-model", 1, 10.0),
],
),
warm_group("cheap-spent"),
warm_group("costly-fresh"),
];
common::isolate_databases(&mut config);
// The admin save pipeline persists to disk, so the server needs a real
// config path (temp dir keeps it out of the repo tree).
let config_dir = tempfile::tempdir().expect("temp config dir").keep();
let config_path = config_dir.join("config.yaml");
let server = GatewayServer::new(config, Some(config_path.clone()))
.await
.unwrap();

warm_up(&server, "cheap-spent").await;
warm_up(&server, "costly-fresh").await;

// Enabled: headroom puts costly-fresh ahead of cheap-spent.
assert_eq!(
selection_order(&server, "quota-group").await,
vec!["costly-fresh".to_string(), "cheap-spent".to_string()]
);

// Toggle the flag off through the validated admin save pipeline.
let app = server.build_router();
let get = Request::get("/admin/config").body(Body::empty()).unwrap();
let resp = app.clone().oneshot(get).await.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
.await
.unwrap();
let mut live: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
assert_eq!(live["quota_aware_routing"]["enabled"], serde_json::json!(true));
live["quota_aware_routing"]["enabled"] = serde_json::json!(false);
let put = Request::put("/admin/config")
.header("content-type", "application/json")
.header("x-requested-with", "XMLHttpRequest")
.body(Body::from(live.to_string()))
.unwrap();
let resp = app.clone().oneshot(put).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
.await
.unwrap();
assert_eq!(
status,
StatusCode::OK,
"PUT /admin/config must accept the quota toggle: {}",
String::from_utf8_lossy(&bytes)
);

// Persisted to YAML by the save pipeline.
let saved: Config =
serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
assert!(
!saved.quota_aware_routing.enabled,
"the disabled flag must reach the persisted config"
);

// Next selection ignores quota ordering: back to the cost order, and a
// real dispatch lands on the cheap provider.
assert_eq!(
selection_order(&server, "quota-group").await,
vec!["cheap-spent".to_string(), "costly-fresh".to_string()],
"admin-save disable must stop headroom ordering on the next selection"
);
assert_eq!(serve_once(&server, "quota-model").await, "cheap-spent");
}
