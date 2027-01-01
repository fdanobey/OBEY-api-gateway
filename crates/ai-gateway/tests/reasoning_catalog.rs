//! Integration tests for the reasoning-model catalog (spec:
//! reasoning-model-catalog, Task 7).
//!
//! Two layers:
//! - Raw fixture validation with `serde_json::Value` (mirrors the generator
//!   script's `-ValidateFixtures` mode), so the committed
//!   `scripts/fixtures/reasoning/catalog.json` is checked independently of
//!   the runtime catalog module.
//! - Pinned regression matrix against `reasoning_compat::catalog`
//!   (`lookup` + `resolve_target_profile`) plus end-to-end router tests via
//!   `tower::ServiceExt::oneshot()` with a wiremock provider (same harness
//!   conventions as `tests/reasoning_failover_compat.rs`).

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::reasoning_compat::catalog;
use ai_gateway::reasoning_compat::config::{ReasoningFamily, ReasoningParamShape};
use ai_gateway::reasoning_compat::normalize::EffortValue;
use ai_gateway::reasoning_compat::ReasoningCompatConfig;

use crate::common;

// ---------------------------------------------------------------------------
// Raw fixture validation
// ---------------------------------------------------------------------------

const CATALOG_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../scripts/fixtures/reasoning/catalog.json"
);

const VALID_FAMILIES: [&str; 8] = [
    "anthropic_manual",
    "anthropic_adaptive",
    "openai_reasoning",
    "deepseek",
    "openrouter",
    "gemini",
    "xai",
    "none",
];

const VALID_SHAPES: [&str; 5] = [
    "thinking_budget",
    "adaptive",
    "reasoning_effort",
    "reasoning_max_tokens",
    "none",
];

const VALID_EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// Validate the raw catalog fixture: schema version, strict ascending
/// unique `match` ordering, vocabulary membership for family / shape /
/// efforts, alias targets present in the entry's accepted set, and a
/// default effort on every mandatory model.
fn validate_catalog_json(raw: &str) -> Result<(), String> {
    let doc: serde_json::Value =
        serde_json::from_str(raw).map_err(|err| format!("unparseable fixture: {err}"))?;

    if doc.get("schema_version").and_then(serde_json::Value::as_u64) != Some(1) {
        return Err("schema_version must be 1".to_string());
    }

    let models = doc
        .get("models")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| "models must be an array".to_string())?;

    let mut previous_key: Option<&str> = None;
    for (index, model) in models.iter().enumerate() {
        let key = model
            .get("match")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("models[{index}] is missing a string 'match'"))?;
        if previous_key.is_some_and(|previous| previous >= key) {
            return Err(format!(
                "models[{index}] 'match' '{key}' is not strictly ascending"
            ));
        }
        previous_key = Some(key);

        let family = model
            .get("family")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("models[{index}] ('{key}') is missing a string 'family'"))?;
        if !VALID_FAMILIES.contains(&family) {
            return Err(format!(
                "models[{index}] ('{key}') has unknown family '{family}'"
            ));
        }

        let shape = model
            .get("shape")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| format!("models[{index}] ('{key}') is missing a string 'shape'"))?;
        if !VALID_SHAPES.contains(&shape) {
            return Err(format!(
                "models[{index}] ('{key}') has unknown shape '{shape}'"
            ));
        }

        let accepted = model
            .get("accepted_efforts")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| {
                format!("models[{index}] ('{key}') is missing an 'accepted_efforts' array")
            })?;
        if accepted.is_empty() {
            return Err(format!(
                "models[{index}] ('{key}') has an empty accepted_efforts"
            ));
        }
        let mut accepted_values: Vec<&str> = Vec::with_capacity(accepted.len());
        for effort in accepted {
            let effort = effort.as_str().ok_or_else(|| {
                format!("models[{index}] ('{key}') has a non-string accepted effort")
            })?;
            if !VALID_EFFORTS.contains(&effort) {
                return Err(format!(
                    "models[{index}] ('{key}') has unknown accepted effort '{effort}'"
                ));
            }
            accepted_values.push(effort);
        }

        if let Some(aliases) = model.get("effort_aliases").and_then(serde_json::Value::as_object) {
            for (from, to) in aliases {
                let to = to.as_str().ok_or_else(|| {
                    format!("models[{index}] ('{key}') has a non-string alias target for '{from}'")
                })?;
                if !VALID_EFFORTS.contains(&from.as_str()) {
                    return Err(format!(
                        "models[{index}] ('{key}') has unknown alias key '{from}'"
                    ));
                }
                if !VALID_EFFORTS.contains(&to) {
                    return Err(format!(
                        "models[{index}] ('{key}') has unknown alias target '{to}'"
                    ));
                }
                if !accepted_values.contains(&to) {
                    return Err(format!(
                        "models[{index}] ('{key}') alias '{from}' -> '{to}' \
                         targets an effort outside accepted_efforts"
                    ));
                }
            }
        }

        let mandatory = model
            .get("mandatory")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let default_effort = model.get("default_effort").filter(|v| !v.is_null());
        if let Some(default_effort) = default_effort {
            let default_effort = default_effort.as_str().ok_or_else(|| {
                format!("models[{index}] ('{key}') has a non-string default_effort")
            })?;
            if !VALID_EFFORTS.contains(&default_effort) {
                return Err(format!(
                    "models[{index}] ('{key}') has unknown default_effort '{default_effort}'"
                ));
            }
            if !accepted_values.contains(&default_effort) {
                return Err(format!(
                    "models[{index}] ('{key}') default_effort '{default_effort}' \
                     is not in accepted_efforts"
                ));
            }
        } else if mandatory {
            return Err(format!(
                "models[{index}] ('{key}') is mandatory but has no default_effort"
            ));
        }
    }

    Ok(())
}

#[test]
fn fixture_passes_schema_validation() {
    let raw = std::fs::read_to_string(CATALOG_FIXTURE).expect("read committed catalog fixture");
    validate_catalog_json(&raw).expect("committed catalog fixture must be valid");
}

#[test]
fn corrupted_fixture_fails_schema_validation() {
    let raw = std::fs::read_to_string(CATALOG_FIXTURE).expect("read committed catalog fixture");

    let bumped_schema = raw.replacen("\"schema_version\": 1", "\"schema_version\": 2", 1);
    assert_ne!(bumped_schema, raw, "schema bump must apply");
    assert!(validate_catalog_json(&bumped_schema).is_err(), "schema_version 2 must fail");

    let unsorted = raw.replacen(
        "{\"match\":\"@cf/deepseek-ai/deepseek-v4.1-flash-1017\"",
        "{\"match\":\"zzz-out-of-order\"",
        1,
    );
    assert_ne!(unsorted, raw, "unsorted mutation must apply");
    assert!(
        validate_catalog_json(&unsorted).is_err(),
        "non-ascending match keys must fail"
    );

 let empty_accepted = raw.replacen(
 "\"accepted_efforts\":[\"none\", \"high\", \"max\"]",
 "\"accepted_efforts\":[]",
 1,
 );
    assert_ne!(empty_accepted, raw, "empty-accepted mutation must apply");
    assert!(
        validate_catalog_json(&empty_accepted).is_err(),
        "empty accepted_efforts must fail"
    );

    let dangling_alias = raw.replacen(
        "\"effort_aliases\":{\"low\": \"high\", \"medium\": \"high\", \"xhigh\": \"max\", \"minimal\": \"none\"}",
        "\"effort_aliases\":{\"low\": \"high\", \"medium\": \"high\", \"xhigh\": \"medium\", \"minimal\": \"none\"}",
        1,
    );
    assert_ne!(dangling_alias, raw, "alias mutation must apply");
    assert!(
        validate_catalog_json(&dangling_alias).is_err(),
        "alias target outside accepted_efforts must fail"
    );

 let mandatory_without_default = raw.replacen(
 "\"mandatory\":true,\"default_effort\":\"max\",\"accepted_efforts\":[\"none\", \"high\", \"max\"]",
 "\"mandatory\":true,\"default_effort\":null,\"accepted_efforts\":[\"none\", \"high\", \"max\"]",
 1,
 );
    assert_ne!(
        mandatory_without_default, raw,
        "mandatory-without-default mutation must apply"
    );
    assert!(
        validate_catalog_json(&mandatory_without_default).is_err(),
        "mandatory model without default_effort must fail"
    );
}

// ---------------------------------------------------------------------------
// Pinned regression matrix (runtime catalog module)
// ---------------------------------------------------------------------------

/// Minimal `ProviderModel` with no reasoning overrides, so the catalog is
/// the only source of reasoning metadata.
fn catalog_model(model: &str) -> ProviderModel {
    ProviderModel {
        weight: 1,
        provider: "catalog-provider".to_string(),
        model: model.to_string(),
        priority: 1,
        cost_per_million_input_tokens: 1.0,
        cost_per_million_output_tokens: 1.0,
        cost_per_million_cache_read_input_tokens: None,
        cost_per_million_cache_creation_input_tokens: None,
        cache_min_tokens: None,
        cache_support: None,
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
    }
}

#[test]
fn catalog_pins_family_shape_and_glm_effort_contract() {
    let glm = catalog::lookup("z-ai/glm-5.2").expect("z-ai/glm-5.2 is catalogued");
    assert_eq!(glm.family, ReasoningFamily::OpenAIReasoning);
    assert_eq!(glm.shape, ReasoningParamShape::ReasoningEffort);
    assert!(glm.mandatory);
    assert_eq!(glm.default_effort, Some(EffortValue::Max));
    let mut accepted = glm.accepted_efforts.clone();
    accepted.sort_by_key(|effort| effort.ordinal());
    assert_eq!(
        accepted,
        vec![EffortValue::None, EffortValue::High, EffortValue::Max]
    );
    assert_eq!(
        glm.effort_aliases.get(&EffortValue::Low),
        Some(&EffortValue::High)
    );
    assert_eq!(
        glm.effort_aliases.get(&EffortValue::Medium),
        Some(&EffortValue::High)
    );
    assert_eq!(
        glm.effort_aliases.get(&EffortValue::XHigh),
        Some(&EffortValue::Max)
    );
    assert_eq!(
        glm.effort_aliases.get(&EffortValue::Minimal),
        Some(&EffortValue::None)
    );

    let adaptive = catalog::lookup("anthropic/claude-opus-4-7")
        .expect("anthropic/claude-opus-4-7 is catalogued");
    assert_eq!(adaptive.family, ReasoningFamily::AnthropicAdaptive);
    assert_eq!(adaptive.shape, ReasoningParamShape::Adaptive);

    let manual = catalog::lookup("anthropic/claude-opus-4-5")
        .expect("anthropic/claude-opus-4-5 is catalogued");
    assert_eq!(manual.family, ReasoningFamily::AnthropicManual);
    assert_eq!(manual.shape, ReasoningParamShape::ThinkingBudget);

    let o3_mini = catalog::lookup("openai/o3-mini").expect("openai/o3-mini is catalogued");
    assert_eq!(o3_mini.family, ReasoningFamily::OpenAIReasoning);
    assert_eq!(o3_mini.shape, ReasoningParamShape::ReasoningEffort);

    let gpt5 = catalog::lookup("openai/gpt-5").expect("openai/gpt-5 is catalogued");
    assert_eq!(gpt5.family, ReasoningFamily::OpenAIReasoning);

    let deepseek =
        catalog::lookup("deepseek-ai/deepseek-r1").expect("deepseek-ai/deepseek-r1 is catalogued");
    assert_eq!(deepseek.family, ReasoningFamily::DeepSeek);

    let gemini = catalog::lookup("google/gemini-3-pro-preview")
        .expect("google/gemini-3-pro-preview is catalogued");
    assert_eq!(gemini.family, ReasoningFamily::Gemini);

    let grok = catalog::lookup("x-ai/grok-4.20").expect("x-ai/grok-4.20 is catalogued");
    assert_eq!(grok.family, ReasoningFamily::XAI);
}

#[test]
fn resolve_target_profile_merges_catalog_glm() {
    let profile = catalog::resolve_target_profile(&catalog_model("z-ai/glm-5.2"));
    assert_eq!(profile.family, ReasoningFamily::OpenAIReasoning);
    assert_eq!(profile.shape, ReasoningParamShape::ReasoningEffort);
    assert!(profile.mandatory);
    assert_eq!(profile.default_effort, Some(EffortValue::Max));
 let mut glm_accepted = catalog::lookup("z-ai/glm-5.2")
 .expect("z-ai/glm-5.2 is catalogued")
 .accepted_efforts
 .clone();
 glm_accepted.sort_by_key(|effort| effort.ordinal());
 assert_eq!(
 glm_accepted,
 vec![EffortValue::None, EffortValue::High, EffortValue::Max]
 );
    assert_eq!(
        profile.effort_aliases.get(&EffortValue::Medium),
        Some(&EffortValue::High)
    );
}

#[test]
fn catalog_miss_falls_back_to_name_heuristics() {
    assert!(catalog::lookup("gpt-4o").is_none(), "gpt-4o must miss the catalog");
    let profile = catalog::resolve_target_profile(&catalog_model("gpt-4o"));
    assert_eq!(profile.family, ReasoningFamily::None);
    assert!(!profile.mandatory);
    assert_eq!(profile.default_effort, None);
}

// ---------------------------------------------------------------------------
// End-to-end router tests (wiremock upstream, isolated databases)
// ---------------------------------------------------------------------------

/// Minimal valid Config with default reasoning-compat settings, mirroring
/// `tests/reasoning_failover_compat.rs`.
fn catalog_config() -> Config {
    Config {
        prompt_library: Default::default(),
        security: Default::default(),
        cache_aware_routing: CacheAwareRouting {
            enabled: false,
            stickiness_ttl_seconds: 300,
            default_cache_min_tokens: 1,
            cost_sort_hit_rate: 0.8,
        },
        reasoning_compat: ReasoningCompatConfig::default(),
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
        retry: RetryConfig {
            max_retries_per_provider: 0,
            ..RetryConfig::default()
        },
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

/// OpenAI-compatible mock provider (passthrough sanitize behavior).
fn provider(name: &str, uri: &str) -> Provider {
    Provider {
        name: name.to_string(),
        provider_type: "openai".to_string(),
        base_url: Some(uri.to_string()),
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
    }
}

fn group(name: &str, models: Vec<ProviderModel>) -> ModelGroup {
    ModelGroup {
        strategy: Default::default(),
        name: name.to_string(),
        version_fallback_enabled: false,
        compression: None,
        memory: None,
        structured_output: None,
        max_output_tokens: None,
        models,
    }
}

fn plain_usage() -> serde_json::Value {
    serde_json::json!({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
}

/// Mount a chat-completions success mock expecting exactly `expect` hits.
async fn mount_success(server: &MockServer, usage: serde_json::Value, expect: u64) {
    let body = serde_json::json!({
        "id": "chatcmpl-catalog-test",
        "object": "chat.completion",
        "created": 1700000000_i64,
        "model": "test-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": usage
    });
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(expect)
        .mount(server)
        .await;
}

/// POST /v1/chat/completions with an arbitrary JSON body.
async fn post_chat_json(
    app: axum::Router,
    body: serde_json::Value,
) -> (StatusCode, serde_json::Value) {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

/// JSON bodies the mock provider received, in order.
async fn received_bodies(server: &MockServer) -> Vec<serde_json::Value> {
    server
        .received_requests()
        .await
        .unwrap_or_default()
        .iter()
        .map(|req| serde_json::from_slice(&req.body).expect("provider body is valid JSON"))
        .collect()
}

/// Chat request against the catalog group; `effort` lands in
/// `reasoning_effort` when `Some`.
fn glm_request(effort: Option<&str>) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": "catalog-group",
        "max_tokens": 20000,
        "messages": [{"role": "user", "content": "solve it"}]
    });
    if let Some(effort) = effort {
        body["reasoning_effort"] = serde_json::json!(effort);
    }
    body
}

/// Spawn a gateway whose single model is the catalogued GLM anchor, with
/// the wiremock server as its upstream.
async fn glm_gateway(upstream: &MockServer) -> axum::Router {
    let mut config = catalog_config();
    config.providers = vec![provider("catalog-provider", &upstream.uri())];
    config.model_groups = vec![group(
        "catalog-group",
        vec![catalog_model("z-ai/glm-5.2")],
    )];
    common::isolate_databases(&mut config);
    let server = GatewayServer::new(config, None).await.unwrap();
    server.build_router()
}

#[tokio::test]
async fn glm_high_effort_reaches_upstream_unchanged() {
    let upstream = MockServer::start().await;
    let app = glm_gateway(&upstream).await;
    mount_success(&upstream, plain_usage(), 1).await;

    let (status, _) = post_chat_json(app, glm_request(Some("high"))).await;
    assert_eq!(status, StatusCode::OK);

    let bodies = received_bodies(&upstream).await;
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["model"], "z-ai/glm-5.2");
    assert_eq!(bodies[0]["reasoning_effort"], "high");
    assert_ne!(bodies[0]["reasoning_effort"], "none");
}

#[tokio::test]
async fn glm_medium_effort_is_aliased_to_high_upstream() {
    let upstream = MockServer::start().await;
    let app = glm_gateway(&upstream).await;
    mount_success(&upstream, plain_usage(), 1).await;

    let (status, _) = post_chat_json(app, glm_request(Some("medium"))).await;
    assert_eq!(status, StatusCode::OK);

    let bodies = received_bodies(&upstream).await;
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["reasoning_effort"], "high");
}

#[tokio::test]
async fn glm_missing_effort_gets_mandatory_default_max_upstream() {
    let upstream = MockServer::start().await;
    let app = glm_gateway(&upstream).await;
    mount_success(&upstream, plain_usage(), 1).await;

    let (status, _) = post_chat_json(app, glm_request(None)).await;
    assert_eq!(status, StatusCode::OK);

    let bodies = received_bodies(&upstream).await;
    assert_eq!(bodies.len(), 1);
    assert_eq!(bodies[0]["reasoning_effort"], "max");
}
