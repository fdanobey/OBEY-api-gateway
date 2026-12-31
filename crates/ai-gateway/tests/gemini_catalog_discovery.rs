//! Integration tests for gemini model-catalog discovery (spec
//! `gemini-model-catalog-discovery`, Task 7).
//!
//! Drives the full Axum router via `tower::ServiceExt::oneshot()` (no port
//! binding, per repo conventions) with per-test isolated SQLite databases
//! via `common::isolate_databases`. The gemini upstream is a wiremock
//! `MockServer` serving paged `GET /v1beta/models` responses; the
//! gateway's background `GeminiCatalogSync` is awaited with a bounded
//! poll (deadline + small sleeps, never sleep-only).
//!
//! Coverage map (Task 7 list):
//! a. paged catalog sync → `/v1/models` (owned_by = provider name,
//! context_window / max_completion_tokens mapped from
//! inputTokenLimit / outputTokenLimit) and `/v1beta/models`
//! (Gemini `models/{id}` shape with inputTokenLimit/outputTokenLimit)
//! b. reload re-point: base_url change through POST /admin/config/reload
//! swaps the catalog to the new upstream's ids and drops the old ones
//! c. provider removal: reload without a gemini provider removes the
//! catalog ids from `/v1/models`

use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// Provider name used in every test; doubles as the expected `owned_by`.
const GEMINI_PROVIDER: &str = "gemini-test";

/// Bounded wait for the background catalog sync to land in the models
/// listing: poll with a deadline and small sleeps, panicking with the
/// last observed body when the condition never holds.
async fn wait_for_ids<F>(server: &GatewayServer, uri: &str, condition: F)
where
    F: Fn(&[String]) -> bool,
{
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let ids = list_ids(server, uri).await;
        if condition(&ids) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "timed out waiting for {uri}; last ids: {ids:?}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
}

/// GET a models listing and return the entry ids (`data[].id` for the
/// OpenAI shape, `models[].name` stripped of `models/` for the Gemini shape).
async fn list_ids(server: &GatewayServer, uri: &str) -> Vec<String> {
    let response = server
        .build_router()
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    body["data"]
        .as_array()
        .map(|entries| {
            entries
                .iter()
                .filter_map(|m| m["id"].as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_else(|| {
            body["models"]
                .as_array()
                .expect("models listing array")
                .iter()
                .filter_map(|m| m["name"].as_str().map(str::to_owned))
                .map(|name| {
                    name.strip_prefix("models/").unwrap_or(&name).to_owned()
                })
                .collect()
        })
}

/// GET a URI through the router, returning (status, parsed JSON body).
async fn get_json(server: &GatewayServer, uri: &str) -> (StatusCode, Value) {
    let response = server
        .build_router()
        .oneshot(Request::get(uri).body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap())
}

fn gemini_provider(base_url: &str) -> Provider {
    Provider {
        name: GEMINI_PROVIDER.to_string(),
        provider_type: "gemini".to_string(),
        base_url: Some(base_url.to_string()),
        api_key_env: None,
        api_key_encrypted: None,
        api_secret_env: None,
        api_secret_encrypted: None,
        auth_method: None,
        resolved_api_key: Some("test-gemini-key".to_string()),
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
        memory: None,
        budget: None,
        manual_models: vec![],
        global_inference_profile: false,
        cross_region_inference: false,
        custom_vpc_endpoint: false,
        prompt_caching: false,
        compression: None,
        reasoning: true,
        codex_base_url_override: None,
        codex_model_override: None,
        instructions_override: None,
        max_rate_limit_cooldown_seconds: None,
        free_tier_preset: None,
    }
}

fn base_config(gemini_base_url: &str) -> Config {
    let mut config = common::budget_test_config(None, None);
    common::isolate_databases(&mut config);
    config.providers.push(gemini_provider(gemini_base_url));
    config
}

/// Point the config's gemini provider at an env-var-backed key so the
/// reload path (`load_and_validate_config`) can re-resolve it from the
/// process environment; `resolved_api_key` is `#[serde(skip)]` and never
/// survives the on-disk YAML round-trip. The guard sets the var before
/// boot, so startup resolution takes the same path.
fn use_env_var_key(config: &mut Config, env_var: &'static str) -> common::EnvVarGuard {
    let guard = common::EnvVarGuard::new(env_var, "test-gemini-catalog-key-0001");
    let gemini = config
        .providers
        .iter_mut()
        .find(|p| p.provider_type == "gemini")
        .unwrap();
    gemini.resolved_api_key = None;
    gemini.api_key_env = Some(env_var.to_string());
    guard
}

fn catalog_page(models: &[(&str, u64, u64)], next_page_token: Option<&str>) -> Value {
    let mut page = json!({
        "models": models
            .iter()
            .map(|(name, input, output)| json!({
                "name": format!("models/{name}"),
                "displayName": name,
                "inputTokenLimit": input,
                "outputTokenLimit": output,
            }))
            .collect::<Vec<_>>(),
    });
    if let Some(token) = next_page_token {
        page["nextPageToken"] = json!(token);
    }
    page
}

/// Mount a two-page paged catalog on the mock upstream: `models` are
/// split across pages, joined by a `nextPageToken` of `"page-2"`.
async fn mount_paged_catalog(server: &MockServer, first: &[(&str, u64, u64)], second: &[(&str, u64, u64)]) {
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(query_param("pageSize", "50"))
        .and(query_param_is_missing("pageToken"))
        .respond_with(ResponseTemplate::new(200).set_body_json(catalog_page(
            first,
            Some("page-2"),
        )))
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(query_param("pageToken", "page-2"))
        .respond_with(ResponseTemplate::new(200).set_body_json(catalog_page(
            second,
            None,
        )))
        .mount(server)
        .await;
}

// ---------------------------------------------------------------------------
// a. paged sync → /v1/models + /v1beta/models
// ---------------------------------------------------------------------------

#[tokio::test]
async fn gemini_catalog_models_appear_in_openai_and_gemini_model_listings() {
    let upstream = MockServer::start().await;
    mount_paged_catalog(
        &upstream,
        &[("gemini-2.5-pro", 1_048_576, 65_536)],
        &[("gemini-2.0-flash", 1_048_576, 8_192)],
    )
    .await;

    let server = GatewayServer::new(base_config(&upstream.uri()), None)
        .await
        .unwrap();

    // Bounded wait for the background sync's first fetch to land.
    wait_for_ids(&server, "/v1/models", |ids| {
        ids.iter().any(|id| id == "gemini-2.5-pro")
            && ids.iter().any(|id| id == "gemini-2.0-flash")
    })
    .await;

    // OpenAI shape: both pages' ids, owned_by = provider name, limits mapped.
    let (status, body) = get_json(&server, "/v1/models").await;
    assert_eq!(status, StatusCode::OK);
    let data = body["data"].as_array().expect("data array");
    let entry = |id: &str| {
        data.iter()
            .find(|m| m["id"] == json!(id))
            .unwrap_or_else(|| panic!("no entry '{id}' in data: {data:?}"))
    };
    let pro = entry("gemini-2.5-pro");
    assert_eq!(pro["owned_by"], json!(GEMINI_PROVIDER));
    assert_eq!(pro["context_window"], json!(1_048_576));
    assert_eq!(pro["max_completion_tokens"], json!(65_536));
    let flash = entry("gemini-2.0-flash");
    assert_eq!(flash["owned_by"], json!(GEMINI_PROVIDER));
    assert_eq!(flash["max_completion_tokens"], json!(8_192));

    // Gemini shape: `models/{id}` resource names with the token limits.
    let (status, body) = get_json(&server, "/v1beta/models").await;
    assert_eq!(status, StatusCode::OK);
    let models = body["models"].as_array().expect("models array");
    let gemini_entry = |id: &str| {
        models
            .iter()
            .find(|m| m["name"] == json!(format!("models/{id}")))
            .unwrap_or_else(|| panic!("no gemini entry '{id}' in: {models:?}"))
    };
    let pro = gemini_entry("gemini-2.5-pro");
    assert_eq!(pro["inputTokenLimit"], json!(1_048_576));
    assert_eq!(pro["outputTokenLimit"], json!(65_536));
    let flash = gemini_entry("gemini-2.0-flash");
    assert_eq!(flash["inputTokenLimit"], json!(1_048_576));
    assert_eq!(flash["outputTokenLimit"], json!(8_192));
}

// ---------------------------------------------------------------------------
// b. reload re-point (base_url → mock B)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn reload_repointing_base_url_swaps_the_served_catalog() {
    let mock_a = MockServer::start().await;
    mount_paged_catalog(&mock_a, &[("gemini-a-only", 32_768, 8_192)], &[]).await;
    let mock_b = MockServer::start().await;
    mount_paged_catalog(&mock_b, &[("gemini-b-only", 65_536, 4_096)], &[]).await;

    let temp = tempfile::tempdir().expect("temp dir for reload config");
    let config_path = temp.path().join("config.yaml");

    // Config v1 points at mock A. The reload handler re-reads and
    // validates the on-disk YAML, so the port must be non-zero (unlike
    // the in-memory oneshot tests, which never bind).
    let mut config_v1 = base_config(&mock_a.uri());
    config_v1.server.port = 18097;
    let _key_guard = use_env_var_key(&mut config_v1, "GEMINI_CATALOG_TEST_KEY_A");
    std::fs::write(
        &config_path,
        serde_yaml::to_string(&config_v1).expect("serialize config v1"),
    )
    .expect("write config v1");

    let server = GatewayServer::new(config_v1.clone(), Some(config_path.clone()))
        .await
        .expect("gateway starts with config v1");

    wait_for_ids(&server, "/v1/models", |ids| {
        ids.iter().any(|id| id == "gemini-a-only")
    })
    .await;

    // Config v2: same provider name, base_url re-pointed at mock B.
    let mut config_v2 = config_v1.clone();
    let gemini = config_v2
        .providers
        .iter_mut()
        .find(|p| p.provider_type == "gemini")
        .unwrap();
    gemini.base_url = Some(mock_b.uri());
    std::fs::write(
        &config_path,
        serde_yaml::to_string(&config_v2).expect("serialize config v2"),
    )
    .expect("write config v2");

    let reload = server
        .build_router()
        .oneshot(
            Request::post("/admin/config/reload")
                .header("x-requested-with", "XMLHttpRequest")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("reload endpoint response");
    assert_eq!(reload.status(), StatusCode::OK);

    // Bounded wait: the rebuilt sync fetches mock B's catalog.
    wait_for_ids(&server, "/v1/models", |ids| {
        ids.iter().any(|id| id == "gemini-b-only")
    })
    .await;

    let ids = list_ids(&server, "/v1/models").await;
    assert!(
        !ids.iter().any(|id| id == "gemini-a-only"),
        "mock A's ids must be gone after the re-point; got: {ids:?}"
    );
}

// ---------------------------------------------------------------------------
// c. provider removal
// ---------------------------------------------------------------------------

#[tokio::test]
async fn reload_removing_the_gemini_provider_drops_the_catalog_ids() {
    let upstream = MockServer::start().await;
    mount_paged_catalog(&upstream, &[("gemini-removable", 32_768, 8_192)], &[]).await;

    let temp = tempfile::tempdir().expect("temp dir for reload config");
    let config_path = temp.path().join("config.yaml");

    let mut config_v1 = base_config(&upstream.uri());
    config_v1.server.port = 18098;
    let _key_guard = use_env_var_key(&mut config_v1, "GEMINI_CATALOG_TEST_KEY_B");
    std::fs::write(
        &config_path,
        serde_yaml::to_string(&config_v1).expect("serialize config v1"),
    )
    .expect("write config v1");

    let server = GatewayServer::new(config_v1.clone(), Some(config_path.clone()))
        .await
        .expect("gateway starts with config v1");

    wait_for_ids(&server, "/v1/models", |ids| {
        ids.iter().any(|id| id == "gemini-removable")
    })
    .await;

    // Config v2: no gemini provider at all (the budget provider stays so
    // the config still passes the at-least-one-provider validation).
    let mut config_v2 = config_v1.clone();
    config_v2
        .providers
        .retain(|p| p.provider_type != "gemini");
    std::fs::write(
        &config_path,
        serde_yaml::to_string(&config_v2).expect("serialize config v2"),
    )
    .expect("write config v2");

    let reload = server
        .build_router()
        .oneshot(
            Request::post("/admin/config/reload")
                .header("x-requested-with", "XMLHttpRequest")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .expect("reload endpoint response");
    assert_eq!(reload.status(), StatusCode::OK);

    // The catalog swap is synchronous with the reload, but poll anyway
    // for determinism against in-flight listing requests.
    wait_for_ids(&server, "/v1/models", |ids| {
        !ids.iter().any(|id| id == "gemini-removable")
    })
    .await;
}
