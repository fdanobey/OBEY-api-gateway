//! Integration tests for the per-model-group routing strategy selector
//! (spec strategy-picker-breadth, Task 9).
//!
//! Drives the real router — `Router::route_request` dispatches against
//! wiremock upstreams and the public `Router::select_provider_order`
//! ordering API — following the repo's no-port-binding pattern with
//! isolated temp databases (`common::isolate_databases`).
//!
//! Coverage:
//! - `round_robin` rotation advances only on real dispatches
//! - `weighted` 3:1 split lands in the 65-85% band over 600 orderings
//! - `least_used` orders the provider with fewer recorded requests first
//! - health gates (open breaker + upstream cooldown) drop a candidate
//! before every non-priority strategy runs
//! - the version-fallback re-sort stays dominant under `weighted`
//! - sticky-cache promotion wins over `round_robin` rotation
//! - hot-reload resets the rotation counter (restart at the head)
//! - streaming -> buffered re-entry advances the counter once per request

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use ai_gateway::config::{
    CacheAwareRouting, Config, ModelGroup, Provider, ProviderModel, RoutingStrategy, ServerConfig,
};
use ai_gateway::gateway::{apply_runtime_config_update, GatewayServer};
use ai_gateway::metrics::Metrics;
use ai_gateway::models::openai::{Message, OpenAIRequest};
use ai_gateway::router::router::{Router, ToolCompressionRestore};
use tokio::sync::RwLock;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

// ---------------------------------------------------------------------------
// Helpers (free_tier_dispatch.rs / github_copilot_dispatch.rs harness pattern)
// ---------------------------------------------------------------------------

fn base_config() -> Config {
    let mut config = Config {
        prompt_library: Default::default(),
        security: Default::default(),
        server: ServerConfig {
            host: "0.0.0.0".to_string(),
            port: 8080,
            request_timeout_seconds: 30,
            max_request_size_mb: 10,
            public_url: None,
        },
        tls: None,
        admin: Default::default(),
        dashboard: Default::default(),
        cors: Default::default(),
        providers: vec![],
        model_groups: vec![],
        circuit_breaker: Default::default(),
        retry: Default::default(),
        logging: Default::default(),
        semantic_cache: None,
        exact_cache: Default::default(),
        prometheus: None,
        context: Default::default(),
        compression: Default::default(),
        structured_output: None,
        first_launch_completed: false,
        tray: Default::default(),
        codex_instructions_url: None,
        streaming: None,
        virtual_keys: Default::default(),
        loop_detection: Default::default(),
        guardrails: None,
        tool_compression: Default::default(),
        model_attestation: None,
        smart_routing: Default::default(),
        memory: None,
        xhigh_models_allowlist: Default::default(),
        reasoning_models_allowlist: Default::default(),
        codex_search: None,
        web_search: None,
cache_aware_routing: Default::default(),
quota_aware_routing: Default::default(),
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
    config.retry.max_retries_per_provider = 0;
    config
}

fn test_metrics() -> Arc<Metrics> {
    Arc::new(Metrics::new())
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
        connection_pool: Default::default(),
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

fn model(provider_name: &str, model_name: &str, priority: u32, weight: u32) -> ProviderModel {
    ProviderModel {
        weight,
        provider: provider_name.to_string(),
        model: model_name.to_string(),
        cost_per_million_input_tokens: 1.0,
        cost_per_million_output_tokens: 1.0,
        priority,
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

fn group(
    strategy: RoutingStrategy,
    name: &str,
    version_fallback: bool,
    models: Vec<ProviderModel>,
) -> ModelGroup {
    ModelGroup {
        strategy,
        name: name.to_string(),
        version_fallback_enabled: version_fallback,
        compression: None,
        memory: None,
        structured_output: None,
        max_output_tokens: None,
        models,
    }
}

fn provider_names(order: &[ProviderModel]) -> Vec<&str> {
    order.iter().map(|pm| pm.provider.as_str()).collect()
}

fn completion_body() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-strategy-test",
        "object": "chat.completion",
        "created": 1,
        "model": "upstream-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    })
}

/// Unlimited 200 chat-completion mock on the wiremock upstream.
async fn mount_ok(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_body()))
        .mount(server)
        .await;
}

fn chat_request(group_name: &str, turn: &str) -> OpenAIRequest {
    OpenAIRequest {
        model: group_name.to_string(),
        messages: vec![Message {
            role: "user".to_string(),
            content: serde_json::json!(turn),
            extra: Default::default(),
        }],
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    }
}

/// Multi-turn conversation request: the system + first exchange form the
/// stable prefix (`StickyCache::compute_prefix_hash` hashes everything up
/// to the last user turn), the final user turn is the tail.
fn convo_request(group_name: &str, system: &str, turn: &str) -> OpenAIRequest {
    OpenAIRequest {
        model: group_name.to_string(),
        messages: vec![
            Message {
                role: "system".to_string(),
                content: serde_json::json!(system),
                extra: Default::default(),
            },
            Message {
                role: "user".to_string(),
                content: serde_json::json!("first question"),
                extra: Default::default(),
            },
            Message {
                role: "assistant".to_string(),
                content: serde_json::json!("first answer"),
                extra: Default::default(),
            },
            Message {
                role: "user".to_string(),
                content: serde_json::json!(turn),
                extra: Default::default(),
            },
        ],
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    }
}

fn cache_aware() -> CacheAwareRouting {
    CacheAwareRouting {
        enabled: true,
        stickiness_ttl_seconds: 300,
        default_cache_min_tokens: 1,
        cost_sort_hit_rate: 0.8,
    }
}

fn unix_now_plus(secs: u64) -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + secs
}

fn served_provider(response: &ai_gateway::models::openai::OpenAIResponse) -> String {
    response
        .extra
        .get("gateway_provider")
        .and_then(|value| value.as_str())
        .unwrap_or_default()
        .to_string()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// `round_robin`: real dispatches rotate the head through every candidate
/// (a, b, c, a...). Preview calls never advance the counter, so the dispatch
/// path through `route_request` is what proves rotation. Every dispatch
/// carries a distinct conversation prefix: the default config keeps the
/// reasoning-compat conversation affinity live, and a repeated prefix would
/// be sticky-promoted back over the rotation (covered by its own test).
#[tokio::test]
async fn round_robin_rotates_across_sequential_dispatches() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    let gamma = MockServer::start().await;
    mount_ok(&alpha).await;
    mount_ok(&beta).await;
    mount_ok(&gamma).await;

    let mut config = base_config();
    config.providers = vec![
        provider("alpha", &alpha.uri()),
        provider("beta", &beta.uri()),
        provider("gamma", &gamma.uri()),
    ];
    let rotate_group = group(
        RoutingStrategy::RoundRobin,
        "rotate-group",
        false,
        vec![
            model("alpha", "m-alpha", 1, 1),
            model("beta", "m-beta", 2, 1),
            model("gamma", "m-gamma", 3, 1),
        ],
    );
    config.model_groups = vec![rotate_group.clone()];
    common::isolate_databases(&mut config);
    let router = Router::new(Arc::new(RwLock::new(config)), test_metrics());

    let mut served = Vec::new();
    for (index, turn) in ["one", "two", "three", "four"].iter().enumerate() {
        let response = router
            .route_request(
                &convo_request("rotate-group", &format!("persona {index}"), turn),
                None,
                ToolCompressionRestore::default(),
                false,
            )
            .await
            .expect("dispatch succeeds");
        served.push(served_provider(&response));
    }

    assert_eq!(served, vec!["alpha", "beta", "gamma", "alpha"]);
    assert_eq!(alpha.received_requests().await.unwrap().len(), 2);
    assert_eq!(beta.received_requests().await.unwrap().len(), 1);
    assert_eq!(gamma.received_requests().await.unwrap().len(), 1);
}

/// `weighted`: a 3:1 weight split draws the heavy provider first ~75% of
/// the time. The RNG is the router's per-call thread rng, so the assertion
/// is a statistical band over many real orderings.
///
/// Band math (review G1): head picks are Binomial(n, p=0.75) trials, so
/// sigma = sqrt(n*p*(1-p)). For n=600: mean 450, sigma ~= 10.6; the 65-85%
/// band is 390..510 successes, i.e. 60 from the mean on each side (~5.7
/// sigma). The normal tail beyond 5.7 sigma is ~1e-9 per side, so the
/// per-run flake risk is ~1 in 100M — negligible next to the previous
/// 400-draw setup (~1 in 277k).
#[tokio::test]
async fn weighted_three_to_one_split_lands_in_band() {
let mut config = base_config();
config.providers = vec![
provider("alpha", "http://127.0.0.1:1"),
provider("beta", "http://127.0.0.1:1"),
];
let weighted_group = group(
RoutingStrategy::Weighted,
"weighted-group",
false,
vec![model("alpha", "m-alpha", 1, 3), model("beta", "m-beta", 1, 1)],
);
config.model_groups = vec![weighted_group.clone()];
common::isolate_databases(&mut config);
let router = Router::new(Arc::new(RwLock::new(config)), test_metrics());

let iterations = 600u32;
let mut alpha_heads = 0u32;
for _ in 0..iterations {
let order = router
.select_provider_order(&weighted_group, false)
.await
.unwrap();
assert_eq!(order.len(), 2, "weighted draw keeps every candidate");
if order[0].provider == "alpha" {
alpha_heads += 1;
}
}

let ratio = f64::from(alpha_heads) / f64::from(iterations);
assert!(
(0.65..=0.85).contains(&ratio),
"3:1 weighted head ratio {ratio:.3} landed outside the 65-85% band"
);
}

/// `least_used`: the provider with fewer completed+failed requests is
/// ordered head, and the real dispatch follows that ordering instead of
/// the baseline priority order.
#[tokio::test]
async fn least_used_prefers_provider_with_fewer_requests() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    mount_ok(&alpha).await;
    mount_ok(&beta).await;

    let mut config = base_config();
    config.providers = vec![provider("alpha", &alpha.uri()), provider("beta", &beta.uri())];
    let usage_group = group(
        RoutingStrategy::LeastUsed,
        "usage-group",
        false,
        vec![model("alpha", "m-alpha", 1, 1), model("beta", "m-beta", 2, 1)],
    );
    config.model_groups = vec![usage_group.clone()];
    common::isolate_databases(&mut config);
    let metrics = test_metrics();
    let router = Router::new(Arc::new(RwLock::new(config)), metrics.clone());

    // Provider alpha (highest priority) has served 3 requests; beta has no
    // history. least_used must order beta ahead of alpha.
    for _ in 0..3 {
        metrics.record_provider_success("alpha", 10);
    }

    let order = router
        .select_provider_order(&usage_group, false)
        .await
        .unwrap();
    assert_eq!(provider_names(&order), vec!["beta", "alpha"]);

    let response = router
        .route_request(
            &chat_request("usage-group", "turn"),
            None,
            ToolCompressionRestore::default(),
            false,
        )
        .await
        .expect("dispatch succeeds");
    assert_eq!(served_provider(&response), "beta");
}

/// Health gates run BEFORE the strategy: a candidate whose circuit breaker
/// is open (here: the head) and one in an upstream rate-limit cooldown are
/// dropped for every non-priority strategy, in preview orderings and on the
/// real dispatch path alike.
#[tokio::test]
async fn health_gate_precedence_never_resurrects_broken_candidate() {
    for strategy in [
        RoutingStrategy::RoundRobin,
        RoutingStrategy::LeastUsed,
        RoutingStrategy::Weighted,
        RoutingStrategy::LeastLatency,
    ] {
        let alpha = MockServer::start().await;
        let beta = MockServer::start().await;
        let gamma = MockServer::start().await;
        mount_ok(&alpha).await;
        mount_ok(&beta).await;
        mount_ok(&gamma).await;

        let mut config = base_config();
        config.circuit_breaker.failure_threshold = 3;
        config.circuit_breaker.backoff_sequence_seconds = vec![300];
        config.providers = vec![
            provider("alpha", &alpha.uri()),
            provider("beta", &beta.uri()),
            provider("gamma", &gamma.uri()),
        ];
        let gated_group = group(
            strategy,
            "gated-group",
            false,
            vec![
                model("alpha", "m-alpha", 1, 1),
                model("beta", "m-beta", 2, 1),
                model("gamma", "m-gamma", 3, 1),
            ],
        );
        config.model_groups = vec![gated_group.clone()];
        common::isolate_databases(&mut config);
        let metrics = test_metrics();
        let router = Router::new(Arc::new(RwLock::new(config)), metrics.clone());

        // Open the head candidate's per-model breaker (threshold 3) and put
        // the second candidate into an upstream cooldown.
        let breaker = router.get_circuit_breaker("alpha:m-alpha").await;
        for _ in 0..3 {
            breaker.record_failure(None).await;
        }
        metrics.set_provider_cooldown("beta", "rate limited".to_string(), unix_now_plus(300));

        for _ in 0..25 {
            let order = router
                .select_provider_order(&gated_group, false)
                .await
                .unwrap();
            assert_eq!(
                provider_names(&order),
                vec!["gamma"],
                "gated candidates must be dropped before the {strategy:?} strategy runs"
            );
        }

        let response = router
            .route_request(
                &chat_request("gated-group", "turn"),
                None,
                ToolCompressionRestore::default(),
                false,
            )
            .await
            .expect("dispatch succeeds");
        assert_eq!(served_provider(&response), "gamma");
        assert!(
            alpha.received_requests().await.unwrap().is_empty(),
            "breaker-open candidate must never be dispatched"
        );
        assert!(
            beta.received_requests().await.unwrap().is_empty(),
            "cooldown candidate must never be dispatched"
        );
    }
}

/// The version-fallback re-sort stays dominant over the randomized
/// `weighted` draw: the newest dated candidate keeps the head across many
/// orderings and the full order stays version-descending.
#[tokio::test]
async fn version_fallback_dominant_under_weighted() {
    let mut config = base_config();
    config.providers = vec![
        provider("alpha", "http://127.0.0.1:1"),
        provider("beta", "http://127.0.0.1:1"),
        provider("gamma", "http://127.0.0.1:1"),
    ];
    let versioned_group = group(
        RoutingStrategy::Weighted,
        "versioned-group",
        true,
        vec![
            model("alpha", "m-2024-01-01", 1, 1),
            model("beta", "m-2024-06-01", 1, 1),
            model("gamma", "m-2024-03-01", 1, 1),
        ],
    );
    config.model_groups = vec![versioned_group.clone()];
    common::isolate_databases(&mut config);
    let router = Router::new(Arc::new(RwLock::new(config)), test_metrics());

    for _ in 0..50 {
        let order = router
            .select_provider_order(&versioned_group, false)
            .await
            .unwrap();
        assert_eq!(provider_names(&order), vec!["beta", "gamma", "alpha"]);
    }
}

/// Sticky-cache promotion is applied after ordering and beats the
/// `round_robin` rotation: the second turn of a conversation stays on the
/// provider that served the first turn even though the rotation counter
/// advanced, while a different conversation prefix (sticky miss) does get
/// the rotated head.
#[tokio::test]
async fn sticky_promotion_wins_over_round_robin_rotation() {
    let alpha = MockServer::start().await;
    let beta = MockServer::start().await;
    let gamma = MockServer::start().await;
    mount_ok(&alpha).await;
    mount_ok(&beta).await;
    mount_ok(&gamma).await;

    let mut config = base_config();
    config.cache_aware_routing = cache_aware();
    config.providers = vec![
        provider("alpha", &alpha.uri()),
        provider("beta", &beta.uri()),
        provider("gamma", &gamma.uri()),
    ];
    config.model_groups = vec![group(
        RoutingStrategy::RoundRobin,
        "sticky-group",
        false,
        vec![
            model("alpha", "m-alpha", 1, 1),
            model("beta", "m-beta", 2, 1),
            model("gamma", "m-gamma", 3, 1),
        ],
    )];
    common::isolate_databases(&mut config);
    let router = Router::new(Arc::new(RwLock::new(config)), test_metrics());

    // Turn 1: rotation 0 serves the head (alpha) and pins the prefix.
    let first = convo_request("sticky-group", "You are terse.", "turn one");
    let response = router
        .route_request(&first, None, ToolCompressionRestore::default(), false)
        .await
        .expect("dispatch succeeds");
    assert_eq!(served_provider(&response), "alpha");

    // Turn 2: same conversation prefix. Rotation advanced to 1 (the head
    // would be beta), but sticky promotion moves alpha back to the head.
    let second = convo_request("sticky-group", "You are terse.", "turn two");
    let response = router
        .route_request(&second, None, ToolCompressionRestore::default(), false)
        .await
        .expect("dispatch succeeds");
    assert_eq!(served_provider(&response), "alpha");
    let entry = router
        .sticky_entry_for_request(&second)
        .expect("sticky entry recorded for the conversation prefix");
    assert_eq!(entry.provider_id, "alpha");

    // Control: a different conversation prefix misses the sticky cache, so
    // the advanced rotation serves gamma — rotation is live, and the turn-2
    // pin above really overrode it.
    let control = convo_request("sticky-group", "You are thorough.", "turn three");
    let response = router
        .route_request(&control, None, ToolCompressionRestore::default(), false)
        .await
        .expect("dispatch succeeds");
    assert_eq!(served_provider(&response), "gamma");
}

/// Hot-reloading the config resets the rotation counter and takes effect
/// on the next dispatch. Review G2: the group runs as `round_robin` BEFORE
/// the reload and the counter is advanced past the head first. THREE
/// pre-reload dispatches leave the counter at 3 — an ODD offset, which is
/// what makes the reset observable with two providers: a reload that
/// forgot `clear_rotation_counters` would keep drawing offset 3 (beta)
/// for the first post-reload dispatch, while the reset restarts at
/// offset 0 (alpha). (Two pre-reload dispatches would NOT do: offset 2 is
/// 0 mod 2, indistinguishable from a reset.)
#[tokio::test]
async fn hot_reload_switching_strategy_takes_effect_next_request() {
let alpha = MockServer::start().await;
let beta = MockServer::start().await;
mount_ok(&alpha).await;
mount_ok(&beta).await;

let mut config = base_config();
config.providers = vec![provider("alpha", &alpha.uri()), provider("beta", &beta.uri())];
config.model_groups = vec![group(
RoutingStrategy::RoundRobin,
"reload-group",
false,
vec![model("alpha", "m-alpha", 1, 1), model("beta", "m-beta", 2, 1)],
)];
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None).await.unwrap();

// Pre-reload: round_robin advances the counter — dispatches 1-3 consume
// offsets 0, 1, 2 (alpha, beta, alpha), leaving the counter at 3.
// Distinct conversation prefixes keep the default reasoning-compat
// affinity from sticky-pinning the sequence (not this test's subject).
for (index, (turn, expected)) in [
("one", "alpha"),
("two", "beta"),
("three", "alpha"),
]
.iter()
.enumerate()
{
let response = server
.state
.router
.route_request(
&convo_request("reload-group", &format!("persona {index}"), turn),
None,
ToolCompressionRestore::default(),
false,
)
.await
.expect("dispatch succeeds");
assert_eq!(served_provider(&response), *expected);
}

// Hot-reload the same config (strategy unchanged): the reload resets the
// rotation counter alongside the other routing-affinity state.
let mut reloaded = server.state.config.read().await.clone();
reloaded.model_groups[0].strategy = RoutingStrategy::RoundRobin;
apply_runtime_config_update(&server.state, reloaded)
.await
.expect("reload applies");
assert_eq!(
server.state.config.read().await.model_groups[0].strategy,
RoutingStrategy::RoundRobin
);

// The next dispatches restart at the head (counter reset by the reload):
// offsets 0 and 1 (alpha, beta). Without the reset the counter stood at
// 3 and these two dispatches would serve beta then alpha.
let fourth = server
.state
.router
.route_request(
&convo_request("reload-group", "persona four", "four"),
None,
ToolCompressionRestore::default(),
false,
)
.await
.expect("dispatch succeeds");
assert_eq!(served_provider(&fourth), "alpha");

let fifth = server
.state
.router
.route_request(
&convo_request("reload-group", "persona five", "five"),
None,
ToolCompressionRestore::default(),
false,
)
.await
.expect("dispatch succeeds");
assert_eq!(served_provider(&fifth), "beta");
}

/// Streaming -> buffered re-entry consumes exactly ONE rotation slot per
/// client request (review G3 / F1a): the streaming entry point draws the
/// offset (`RotationSlot::Draw`) and the buffered re-plan it falls back
/// to REUSES it (`RotationSlot::Reuse`), so a run of streaming requests
/// that all take the buffered fallback still rotates a, b, a, b... —
/// a, a, b, b would mean each request advanced the counter twice.
/// Pass-through is disabled to force every request down the re-entry path.
#[tokio::test]
async fn streaming_buffered_reentry_advances_rotation_once_per_request() {
let alpha = MockServer::start().await;
let beta = MockServer::start().await;
mount_ok(&alpha).await;
mount_ok(&beta).await;

let mut config = base_config();
config.streaming = Some(ai_gateway::config::StreamingConfig {
passthrough_enabled: false,
..Default::default()
});
config.providers = vec![provider("alpha", &alpha.uri()), provider("beta", &beta.uri())];
config.model_groups = vec![group(
RoutingStrategy::RoundRobin,
"reentry-group",
false,
vec![model("alpha", "m-alpha", 1, 1), model("beta", "m-beta", 2, 1)],
)];
common::isolate_databases(&mut config);
let router = Router::new(Arc::new(RwLock::new(config)), test_metrics());

let mut served = Vec::new();
for (index, turn) in ["one", "two", "three", "four"].iter().enumerate() {
let mut request = convo_request("reentry-group", &format!("persona {index}"), turn);
request.stream = true;
let response = router
.route_request_streaming_excluding(
&request,
&[],
None,
ToolCompressionRestore::default(),
false,
)
.await
.expect("streaming dispatch succeeds");
let ai_gateway::router::StreamingResponse::Buffered(response) = response else {
panic!("pass-through is disabled: every request must buffer");
};
served.push(served_provider(&response));
}

assert_eq!(served, vec!["alpha", "beta", "alpha", "beta"]);
assert_eq!(alpha.received_requests().await.unwrap().len(), 2);
assert_eq!(beta.received_requests().await.unwrap().len(), 2);
}
