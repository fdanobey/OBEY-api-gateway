//! F-18 (spec `routing-failover-remediation`, task 12): the resolved
//! provider API key must be the ONLY `Authorization` header reaching the
//! upstream, and the gateway-fixed `Content-Type: application/json` must
//! be the only `Content-Type` — regardless of what a provider's
//! `custom_headers` map contains (`RequestBuilder::header` appends, so
//! unfiltered entries would duplicate both headers).
//!
//! Covers both dispatch paths: buffered dispatch (non-streaming client
//! request) and the streaming pass-through loop (SSE relay), each against
//! a wiremock upstream.

use std::collections::HashMap;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{Config, Provider};

use crate::common;

const PROVIDER_KEY: &str = "provider-real-key";

const STREAMED_TURN_SSE: &str = concat!(
    "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"}}],\"usage\":null}\n\n",
    "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"upstream-model\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
    "data: [DONE]\n\n",
);

fn header_values<'r>(request: &'r wiremock::Request, name: &str) -> Vec<&'r str> {
    request
        .headers
        .get_all(name)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .collect()
}

fn evil_custom_headers() -> HashMap<String, String> {
    let mut headers = HashMap::new();
    headers.insert(
        "Authorization".to_string(),
        "Bearer evil".to_string(),
    );
    headers.insert(
        "authorization".to_string(),
        "bearer evil".to_string(),
    );
    headers.insert("Content-Type".to_string(), "text/plain".to_string());
    headers.insert("X-Custom".to_string(), "custom-value".to_string());
    headers
}

fn test_provider(name: &str, base_url: String) -> Provider {
    Provider {
        name: name.to_string(),
        provider_type: "openai".to_string(),
        base_url: Some(base_url),
        api_key_env: None,
        api_key_encrypted: None,
        api_secret_env: None,
        api_secret_encrypted: None,
        auth_method: None,
        resolved_api_key: Some(PROVIDER_KEY.to_string()),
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
        custom_headers: evil_custom_headers(),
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

fn auth_header_config(upstream_uri: &str) -> Config {
    let mut config: Config = serde_json::from_value(serde_json::json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [],
        "model_groups": [],
    }))
    .expect("auth-header test configuration should deserialize");
    common::isolate_databases(&mut config);
    config.providers = vec![test_provider("auth-header-provider", upstream_uri.to_string())];
    config.model_groups = vec![ai_gateway::config::ModelGroup {
        strategy: Default::default(),
        name: "auth-header-group".to_string(),
        version_fallback_enabled: false,
        compression: None,
        structured_output: None,
        memory: None,
        max_output_tokens: None,
        models: vec![ai_gateway::config::ProviderModel {
            weight: 1,
            provider: "auth-header-provider".to_string(),
            model: "upstream-model".to_string(),
            cost_per_million_input_tokens: 0.0,
            cost_per_million_output_tokens: 0.0,
            cost_per_million_cache_read_input_tokens: None,
            cost_per_million_cache_creation_input_tokens: None,
            cache_min_tokens: None,
            cache_support: None,
            structured_output_passthrough: None,
            priority: 100,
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
    }];
    config
}

async fn build_app(config: Config) -> axum::Router {
    let server = ai_gateway::gateway::GatewayServer::new(config, None)
        .await
        .expect("gateway starts");
    server.build_router()
}

fn chat_body(stream: bool) -> Body {
    Body::from(
        serde_json::json!({
            "model": "auth-header-group",
            "messages": [{ "role": "user", "content": "header probe" }],
            "stream": stream
        })
        .to_string(),
    )
}

fn completion_response() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-auth-header",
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

fn assert_single_auth_and_content_type(request: &wiremock::Request) {
    let auth_values = header_values(request, "authorization");
    assert_eq!(
        auth_values,
        vec![format!("Bearer {PROVIDER_KEY}").as_str()],
        "exactly one Authorization header carrying the provider key must reach the upstream"
    );
    let content_types = header_values(request, "content-type");
    assert_eq!(
        content_types,
        vec!["application/json"],
        "exactly one gateway-set Content-Type header must reach the upstream"
    );
    // The benign custom header still travels.
    assert_eq!(
        header_values(request, "x-custom"),
        vec!["custom-value"],
        "non-conflicting custom headers must still be forwarded"
    );
}

/// Buffered dispatch path (non-streaming request): custom `Authorization`
/// entries in any case, and a custom `Content-Type`, are dropped; the
/// resolved provider key is the only Authorization header upstream.
#[tokio::test]
async fn buffered_dispatch_sends_exactly_one_authorization_header() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_response()))
        .expect(1)
        .mount(&upstream)
        .await;
    let app = build_app(auth_header_config(&upstream.uri())).await;

    let response = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(chat_body(false))
                .unwrap(),
        )
        .await
        .expect("gateway answers");
    assert_eq!(response.status(), StatusCode::OK);

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1, "exactly one upstream request");
    assert_single_auth_and_content_type(&requests[0]);
}

/// Streaming pass-through path: same guarantee while the upstream relays
/// SSE — the custom Authorization/Content-Type entries never reach the
/// upstream request built by the streaming dispatch loop.
#[tokio::test]
async fn streaming_dispatch_sends_exactly_one_authorization_header() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(STREAMED_TURN_SSE),
        )
        .expect(1)
        .mount(&upstream)
        .await;
    let mut config = auth_header_config(&upstream.uri());
    config.streaming = Some(ai_gateway::config::StreamingConfig {
        passthrough_enabled: true,
        ..Default::default()
    });
    let app = build_app(config).await;

    let response = app
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(chat_body(true))
                .unwrap(),
        )
        .await
        .expect("gateway answers");
    assert_eq!(response.status(), StatusCode::OK);
    axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("stream body drains");

    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1, "exactly one upstream request");
    assert_single_auth_and_content_type(&requests[0]);
}
