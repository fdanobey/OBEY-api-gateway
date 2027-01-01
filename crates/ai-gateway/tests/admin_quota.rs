//! Integration tests for `GET /admin/quota` (quota-aware-routing, Task 7).
//!
//! Covers:
//! - 200 with the expected JSON shape (provider, windows with
//! kind/resource/limit/remaining/resets_at/is_percentage, exhausted_until,
//! stale, source fields) once quota windows have been recorded
//! - auth-required behavior: with admin Basic auth enabled, an
//!   unauthenticated GET is rejected exactly like every other admin route
//! - no token material in the payload: the response carries only numeric
//!   quota metadata and timestamps, never secrets or raw header values
//!
//! Quota state is seeded the way production seeds it: one chat dispatch
//! against a wiremock upstream whose response carries `x-ratelimit-*`
//! headers — recorded by the router's response path, then read back via
//! the admin endpoint. All requests go through the full router via
//! `tower::ServiceExt::oneshot()` — no live server. Databases are isolated
//! per test via `common::isolate_databases`.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use base64::Engine as _;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{AdminAuthConfig, Config};
use ai_gateway::gateway::GatewayServer;

use crate::common;
use crate::common::EnvVarGuard;

const PROVIDER_NAME: &str = "budget-provider";

/// Chat-completion body carrying OpenAI-style rate-limit headers.
fn ok_body_with_quota_headers() -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-quota-test",
        "object": "chat.completion",
        "created": 1700000000_i64,
        "model": "gpt-4.1-nano",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    })
}

/// Config with the provider pointed at `uri`.
fn quota_test_config(uri: &str) -> Config {
    let mut config = common::budget_test_config(None, None);
    config.providers[0].base_url = Some(uri.to_string());
    config
}

async fn build_app(mut config: Config) -> axum::Router {
    common::isolate_databases(&mut config);
    GatewayServer::new(config, None).await.unwrap().build_router()
}

async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, serde_json::Value) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let json = if bytes.is_empty() {
        serde_json::Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap()
    };
    (status, json)
}

/// Mount an upstream mock that answers one chat completion with
/// `x-ratelimit-{limit,remaining,reset}-requests` headers.
async fn mount_quota_upstream(upstream: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(ok_body_with_quota_headers())
                .insert_header("x-ratelimit-limit-requests", "100")
                .insert_header("x-ratelimit-remaining-requests", "25")
                .insert_header("x-ratelimit-reset-requests", "60"),
        )
        .mount(upstream)
        .await;
}

async fn post_chat(app: axum::Router) -> StatusCode {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            serde_json::to_string(&serde_json::json!({
                "model": "budget-group",
                "messages": [{"role": "user", "content": "hello quota"}]
            }))
            .unwrap(),
        ))
        .unwrap();
    app.oneshot(req).await.unwrap().status()
}

// ---------------------------------------------------------------------------
// GET /admin/quota — shape
// ---------------------------------------------------------------------------

/// After one upstream response with rate-limit headers, the endpoint
/// returns 200 with one entry per observed provider carrying every
/// documented field and the recorded window values.
#[tokio::test]
async fn quota_get_returns_expected_shape() {
    let upstream = MockServer::start().await;
    mount_quota_upstream(&upstream).await;
    let app = build_app(quota_test_config(&upstream.uri())).await;

    let status = post_chat(app.clone()).await;
    assert_eq!(status, StatusCode::OK, "seeding chat dispatch");

    let (status, json) = send(
        app,
        Request::get("/admin/quota").body(Body::empty()).unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    let providers = json["providers"].as_array().expect("providers array");
    assert_eq!(providers.len(), 1, "{json}");
    let entry = &providers[0];
    assert_eq!(entry["provider"], PROVIDER_NAME);
    assert_eq!(entry["source"], "upstream_headers");
    assert_eq!(entry["stale"], false);
    // exhausted_until is null: no upstream cooldown is active.
    assert!(entry["exhausted_until"].is_null(), "{json}");
    assert!(entry["updated_at_unix"].is_u64(), "{json}");
    assert!(entry["observed_at_unix"].is_u64(), "{json}");
 let windows = entry["windows"].as_array().expect("windows array");
 assert_eq!(windows.len(), 1, "{json}");
 assert_eq!(windows[0]["limit"], 100);
 assert_eq!(windows[0]["remaining"], 25);
 assert_eq!(windows[0]["is_percentage"], false);
 assert!(windows[0]["resets_at"].is_u64(), "{json}");
 // Server-provided window semantics: the seeded x-ratelimit-*-requests
 // headers parse to a short requests window (60s reset < 24h).
 assert_eq!(windows[0]["kind"], "short", "{json}");
 assert_eq!(windows[0]["resource"], "requests", "{json}");
}

/// Without any recorded observation the endpoint still answers 200 with an
/// empty provider list — read-only state, never an error.
#[tokio::test]
async fn quota_get_empty_when_nothing_recorded() {
    let upstream = MockServer::start().await;
    let app = build_app(quota_test_config(&upstream.uri())).await;

    let (status, json) = send(
        app,
        Request::get("/admin/quota").body(Body::empty()).unwrap(),
    )
    .await;

    assert_eq!(status, StatusCode::OK, "{json}");
    assert_eq!(json["providers"], serde_json::json!([]), "{json}");
}

// ---------------------------------------------------------------------------
// Auth gating
// ---------------------------------------------------------------------------

/// With admin Basic auth enabled, an unauthenticated GET /admin/quota is
/// rejected (401 + WWW-Authenticate) like every other admin route; with
/// credentials it succeeds.
#[tokio::test]
async fn quota_get_requires_admin_auth() {
    let user_env = "ADMIN_QUOTA_TEST_USER";
    let pass_env = "ADMIN_QUOTA_TEST_PASS";
    let _user = EnvVarGuard::new(user_env, "admin");
    let _pass = EnvVarGuard::new(pass_env, "secret");

    let upstream = MockServer::start().await;
    let mut config = quota_test_config(&upstream.uri());
    config.admin.auth = AdminAuthConfig {
        enabled: true,
        username_env: Some(user_env.to_string()),
        password_env: Some(pass_env.to_string()),
        ..Default::default()
    };
    let app = build_app(config).await;

    // Unauthenticated → 401, same as other admin routes.
    let resp = app
        .clone()
        .oneshot(
            Request::get("/admin/quota")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    assert!(resp.headers().get("www-authenticate").is_some());

    // Authenticated → 200.
    let credentials = base64::engine::general_purpose::STANDARD.encode("admin:secret");
    let (status, json) = send(
        app,
        Request::get("/admin/quota")
            .header("authorization", format!("Basic {credentials}"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    assert!(json["providers"].is_array(), "{json}");
}

// ---------------------------------------------------------------------------
// No secrets in the payload
// ---------------------------------------------------------------------------

/// The serialized payload contains no token material: no Bearer token, no
/// API key, no raw authorization header value — only provider names,
/// numeric quota metadata and timestamps, and exactly the documented keys.
#[tokio::test]
async fn quota_get_payload_contains_no_token_material() {
    let upstream = MockServer::start().await;
    mount_quota_upstream(&upstream).await;
    let app = build_app(quota_test_config(&upstream.uri())).await;

    let status = post_chat(app.clone()).await;
    assert_eq!(status, StatusCode::OK, "seeding chat dispatch");

    let (status, json) = send(
        app,
        Request::get("/admin/quota").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");

    let serialized = serde_json::to_string(&json).unwrap();
    for forbidden in ["Bearer", "api_key", "apiKey", "sk-", "authorization"] {
        assert!(
            !serialized.to_ascii_lowercase().contains(&forbidden.to_ascii_lowercase()),
            "payload leaks token material ({forbidden}): {serialized}"
        );
    }
    // Exactly the documented keys — nothing beyond numeric quota metadata.
    let entry = &json["providers"][0];
    let mut keys: Vec<&str> = entry.as_object().unwrap().keys().map(String::as_str).collect();
    keys.sort_unstable();
    assert_eq!(
        keys,
        [
            "exhausted_until",
            "observed_at_unix",
            "provider",
            "source",
            "stale",
            "updated_at_unix",
            "windows",
        ]
    );
}
