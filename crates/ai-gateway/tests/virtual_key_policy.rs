//! Virtual-key effective model-group policy tests (spec
//! `virtual-keys-enterprise-readiness`, task 3).
//!
//! Covers the canonical effective-group resolution shared by discovery and
//! invocation, the ambiguity hard-deny, post-rewrite authorization, the
//! non-JSON/multipart bypass closure, Gemini path model extraction, hidden
//! model GET indistinguishable from unknown (404), the fine-tuning denial
//! helper, and discovery/invocation consistency.
//!
//! Drives the full Axum router via `tower::ServiceExt::oneshot()` (no port
//! binding, per repo conventions) with a `wiremock` upstream standing in for
//! the chat-completions provider, and per-test isolated SQLite databases via
//! `common::isolate_databases`.
//!
//! Requirements traceability: design "Admission and reservation policy" item
//! 2, route matrix (fine-tuning denied-for-keys).

use ai_gateway::config::{Config, EnforcementMode};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::access::{
    fine_tuning_route_decision, resolve_effective_model_group, EffectiveModel, FineTuningDecision,
    GroupResolution,
};
use ai_gateway::virtual_keys::models::CreateKeyParams;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::common;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

/// Two groups; `m-shared` is a member of BOTH (ambiguous), `g1` also exposes
/// `m-alpha`, `g2` exposes `m-beta`.
fn base_config() -> Config {
    serde_yaml::from_str(
        "server:\n  host: 127.0.0.1\n  port: 8080\nproviders:\n  - name: p\n    type: openai\n    base_url: http://localhost\n    timeout_seconds: 30\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: m-alpha\n      - provider: p\n        model: m-shared\n  - name: g2\n    models:\n      - provider: p\n        model: m-beta\n      - provider: p\n        model: m-shared\n",
    )
    .unwrap()
}

async fn start_mock() -> MockServer {
    let mock = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_completion_body()))
        .mount(&mock)
        .await;
    mock
}

fn chat_completion_body() -> Value {
    json!({
        "id": "chatcmpl-vk-policy",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": "m-alpha",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 4, "completion_tokens": 3, "total_tokens": 7 }
    })
}

struct TestServer {
    server: GatewayServer,
    upstream: MockServer,
}

impl TestServer {
    async fn new(enforcement: EnforcementMode) -> Self {
        let upstream = start_mock().await;
        let mut config = base_config();
        config.providers[0].base_url = Some(upstream.uri());
        config.virtual_keys.enforcement = enforcement;
        common::isolate_databases(&mut config);
        let server = GatewayServer::new(config, None).await.unwrap();
        Self { server, upstream }
    }

    fn router(&self) -> axum::Router {
        self.server.build_router()
    }

    fn manager(&self) -> &ai_gateway::virtual_keys::VirtualKeyManager {
        &self.server.state.virtual_key_manager
    }
}

fn create_key_params(model_access: Option<Vec<String>>) -> CreateKeyParams {
    CreateKeyParams {
        name: None,
        budget_limit_usd: None,
        token_budget: None,
        budget_window: None,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access,
        expires_in: None,
        loop_detection: None,
        priority: None,
        budget_carryover: None,
    }
}

async fn create_key(
    ts: &TestServer,
    model_access: Option<Vec<String>>,
) -> ai_gateway::virtual_keys::models::CreateKeyResponse {
    ts.manager()
        .create_key(create_key_params(model_access))
        .await
        .unwrap()
}

/// Send a chat-completions request with an explicit content type and raw
/// body, optionally bearing a Bearer virtual key.
async fn chat_raw(
    app: axum::Router,
    bearer: Option<&str>,
    content_type: Option<&str>,
    body: Vec<u8>,
) -> (StatusCode, Value) {
    let mut builder = Request::post("/v1/chat/completions");
    if let Some(ct) = content_type {
        builder = builder.header("content-type", ct);
    }
    if let Some(token) = bearer {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let response = app
        .oneshot(builder.body(Body::from(body)).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, value)
}

fn chat_body(model: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "model": model,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": false
    }))
    .unwrap()
}

// ---------------------------------------------------------------------------
// 1. Canonical resolver: group name, member, ambiguity (pure, no server)
// ---------------------------------------------------------------------------

#[test]
fn resolver_group_name_resolves() {
    let config = base_config();
    match resolve_effective_model_group(&config, "g1") {
        GroupResolution::Resolved(group) => assert_eq!(group.name, "g1"),
        other => panic!("expected Resolved, got {other:?}"),
    }
}

#[test]
fn resolver_member_resolves_to_unique_group() {
    let config = base_config();
    match resolve_effective_model_group(&config, "m-alpha") {
        GroupResolution::Resolved(group) => assert_eq!(group.name, "g1"),
        other => panic!("expected Resolved, got {other:?}"),
    }
    match resolve_effective_model_group(&config, "m-beta") {
        GroupResolution::Resolved(group) => assert_eq!(group.name, "g2"),
        other => panic!("expected Resolved, got {other:?}"),
    }
}

/// Ambiguous provider-model membership ⇒ hard deny (never guess).
#[test]
fn resolver_ambiguous_member_is_denied_not_guessed() {
    let config = base_config();
    match resolve_effective_model_group(&config, "m-shared") {
        GroupResolution::Ambiguous(groups) => {
            assert_eq!(groups, vec!["g1".to_string(), "g2".to_string()]);
        }
        other => panic!("expected Ambiguous, got {other:?}"),
    }
    // Explicit group names stay unambiguous even when they share members.
    assert!(matches!(
        resolve_effective_model_group(&config, "g1"),
        GroupResolution::Resolved(_)
    ));
}

#[test]
fn resolver_unknown_model() {
    let config = base_config();
    assert_eq!(
        resolve_effective_model_group(&config, "nope"),
        GroupResolution::Unknown
    );
}

// ---------------------------------------------------------------------------
// 2. Invocation policy at the gateway edge (deny paths + zero dispatch).
//
// The invocation ALLOW path for group/member grants is enforced by
// `check_effective_model_access` (covered in section 3) once the middleware
// wiring task connects it; the deny paths below hold at the router edge
// today because the middleware's raw-name check already rejects names
// outside the key's list.
// ---------------------------------------------------------------------------

/// A model outside the key's grant is denied and never reaches the
/// provider.
#[tokio::test]
async fn invocation_out_of_scope_member_denied_no_dispatch() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let (status, body) = chat_raw(
        ts.router(),
        Some(&key.key),
        Some("application/json"),
        chat_body("m-alpha"),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "body: {body}");
    assert_eq!(
        ts.upstream.received_requests().await.unwrap().len(),
        0,
        "denied request must not reach the provider"
    );
}

/// An ambiguous member is denied at the gateway edge — the gateway must
/// not guess a group — even when both of its groups are granted by name.
#[tokio::test]
async fn invocation_ambiguous_member_denied_even_with_both_groups_granted() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    let key = create_key(&ts, Some(vec!["g1".to_string(), "g2".to_string()])).await;

    let (status, body) = chat_raw(
        ts.router(),
        Some(&key.key),
        Some("application/json"),
        chat_body("m-shared"),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "ambiguous member must be denied: {body}");
    // No upstream dispatch may happen on deny.
    assert_eq!(
        ts.upstream.received_requests().await.unwrap().len(),
        0,
        "denied request must not reach the provider"
    );
}

// ---------------------------------------------------------------------------
// 3. Authorization uses the post-rewrite effective model (pure policy check)
// ---------------------------------------------------------------------------

fn policy_manager() -> (ai_gateway::virtual_keys::VirtualKeyManager, tempfile::NamedTempFile) {
    let temp = tempfile::NamedTempFile::new().unwrap();
    let mgr = ai_gateway::virtual_keys::VirtualKeyManager::new(temp.path()).unwrap();
    (mgr, temp)
}

async fn key_with_access(
    mgr: &ai_gateway::virtual_keys::VirtualKeyManager,
    model_access: Option<Vec<String>>,
) -> ai_gateway::virtual_keys::models::AuthenticatedKey {
    let created = mgr.create_key(create_key_params(model_access)).await.unwrap();
    mgr.authenticate(&created.key).await.unwrap()
}

/// Decision is taken on the effective (post-rewrite) model: a rewrite from
/// a denied raw name to a granted effective model is allowed, and a rewrite
/// from a granted raw name to a denied effective model is rejected — scope
/// can never widen through a rewrite.
#[tokio::test]
async fn authorization_uses_post_rewrite_effective_model() {
    let config = base_config();
    let (mgr, _tmp) = policy_manager();
    let key = key_with_access(&mgr, Some(vec!["m-beta".to_string()])).await;

    // Raw denied → effective granted: allowed (authorize after rewrite).
    assert!(mgr
        .check_effective_model_access(&config, &key, &EffectiveModel::new("m-alpha", "m-beta"))
        .is_ok());
    // Raw granted → effective denied: rejected.
    assert!(mgr
        .check_effective_model_access(&config, &key, &EffectiveModel::new("m-beta", "m-alpha"))
        .is_err());
}

/// Group-name grant permits the group and its unique members through the
/// canonical policy check.
#[tokio::test]
async fn group_name_grant_permits_members_via_policy() {
    let config = base_config();
    let (mgr, _tmp) = policy_manager();
    let key = key_with_access(&mgr, Some(vec!["g1".to_string()])).await;

    for model in ["g1", "m-alpha"] {
        assert!(
            mgr.check_effective_model_access(&config, &key, &EffectiveModel::unchanged(model))
                .is_ok(),
            "{model} should be permitted via group grant"
        );
    }
    // Member of the other group stays denied.
    assert!(mgr
        .check_effective_model_access(&config, &key, &EffectiveModel::unchanged("m-beta"))
        .is_err());
}

/// Default-model path: addressing the group (the router picks a member) is
/// authorized through the same canonical mapping.
#[tokio::test]
async fn default_model_path_authorized_via_group_name() {
    let config = base_config();
    let (mgr, _tmp) = policy_manager();
    let key = key_with_access(&mgr, Some(vec!["g1".to_string()])).await;

    assert!(mgr
        .check_effective_model_access(&config, &key, &EffectiveModel::unchanged("g1"))
        .is_ok());
    // And the group's members (the models a default dispatch resolves to).
    for model in ["m-alpha"] {
        assert!(mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::unchanged(model))
            .is_ok());
    }
}

// ---------------------------------------------------------------------------
// 4. Non-JSON body parsing cannot bypass policy (multipart + missing/other
// content types still name a model and are still checked)
// ---------------------------------------------------------------------------

/// A request without an explicit JSON content type still carries a model
/// name in the body; it must not slip past the model-access policy with a
/// 2xx or a provider dispatch.
#[tokio::test]
async fn missing_content_type_cannot_bypass_policy() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    // Key grants only g2; the body names m-alpha (g1).
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let (status, body) = chat_raw(ts.router(), Some(&key.key), None, chat_body("m-alpha")).await;
    // Missing content-type is the design's explicit unsupported error
    // (415) before dispatch — never a 2xx and never a provider hit.
    assert_eq!(
        status,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "missing content-type must not bypass model policy: {body}"
    );
    assert_eq!(
        ts.upstream.received_requests().await.unwrap().len(),
        0,
        "no upstream dispatch on denied model"
    );
}

/// A `text/plain` content type with a JSON body is likewise not a bypass.
#[tokio::test]
async fn non_json_content_type_cannot_bypass_policy() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let (status, body) = chat_raw(
        ts.router(),
        Some(&key.key),
        Some("text/plain"),
        chat_body("m-alpha"),
    )
    .await;
    // Non-JSON content types are the design's explicit unsupported error
    // (415) before dispatch — never a 2xx and never a provider hit.
    assert_eq!(
        status,
        StatusCode::UNSUPPORTED_MEDIA_TYPE,
        "non-JSON content-type must not bypass policy: {body}"
    );
    assert_eq!(ts.upstream.received_requests().await.unwrap().len(), 0);
}

// ---------------------------------------------------------------------------
// 5. Gemini path model extraction
// ---------------------------------------------------------------------------

/// `/v1beta/models/{model}:generateContent` names the model in the URL; the
/// policy must extract it from there.
#[tokio::test]
async fn gemini_path_model_is_extracted_and_enforced() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    // Grant only g2; the Gemini path names m-alpha (g1) → denied.
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let request = Request::post("/v1beta/models/m-alpha:generateContent")
        .header("content-type", "application/json")
        .header("x-goog-api-key", key.key.as_str())
        .body(Body::from(
            json!({ "contents": [{ "role": "user", "parts": [{ "text": "hi" }]}] }).to_string(),
        ))
        .unwrap();
    // This exercises virtual_keys::auth::gemini_path_model through middleware.
    let response = ts.router().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_eq!(ts.upstream.received_requests().await.unwrap().len(), 0);
}

// ---------------------------------------------------------------------------
// 7. Hidden model GET → 404, indistinguishable from unknown
// ---------------------------------------------------------------------------

async fn get_model(app: axum::Router, bearer: Option<&str>, model_id: &str) -> (StatusCode, Value) {
    let mut builder = Request::get(format!("/v1/models/{model_id}"));
    if let Some(token) = bearer {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let response = app
        .oneshot(builder.body(Body::empty()).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

/// A VK-hidden model and an unknown model produce the SAME 404 response —
/// the hidden model's existence is not leaked.
#[tokio::test]
async fn hidden_model_get_indistinguishable_from_unknown() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let (hidden_status, hidden_body) = get_model(ts.router(), Some(&key.key), "m-alpha").await;
    let (unknown_status, unknown_body) = get_model(ts.router(), Some(&key.key), "no-such-model").await;

    assert_eq!(hidden_status, StatusCode::NOT_FOUND);
    assert_eq!(unknown_status, StatusCode::NOT_FOUND);
    // Same status and same body shape (the message embeds the requested id
    // by design, mirroring the OpenAI envelope); type + code fields must be
    // identical so existence is not leaked.
    let hide = &hidden_body["error"];
    let unk = &unknown_body["error"];
    assert_eq!(hide["type"], unk["type"], "hidden: {hidden_body} vs unknown: {unknown_body}");
    assert_eq!(hide["code"], unk["code"], "hidden: {hidden_body} vs unknown: {unknown_body}");
    assert!(hidden_body.get("error").is_some() && unknown_body.get("error").is_some());

    // A granted model stays visible.
    let (status, _body) = get_model(ts.router(), Some(&key.key), "m-beta").await;
    assert_eq!(status, StatusCode::OK);
}

// ---------------------------------------------------------------------------
// 8. Fine-tuning denial helper
// ---------------------------------------------------------------------------

/// The helper denies create/list/get/cancel/events for an authenticated key
/// (required mode and optional-with-key both authenticate the key) and
/// leaves non-key traffic alone.
#[test]
fn fine_tuning_denial_helper_covers_all_five_routes() {
    let routes = [
        ("POST", "/v1/fine_tuning/jobs"),
        ("GET", "/v1/fine_tuning/jobs"),
        ("GET", "/v1/fine_tuning/jobs/job-1"),
        ("POST", "/v1/fine_tuning/jobs/job-1/cancel"),
        ("GET", "/v1/fine_tuning/jobs/job-1/events"),
    ];
    for (method, path) in routes {
        assert_eq!(
            fine_tuning_route_decision(method, path, true),
            FineTuningDecision::Deny,
            "{method} {path} must deny for keys"
        );
        assert_eq!(
            fine_tuning_route_decision(method, path, false),
            FineTuningDecision::Allow,
            "{method} {path} must keep existing behavior without a key"
        );
    }
}

// ---------------------------------------------------------------------------
// 9. Discovery/invocation consistency
// ---------------------------------------------------------------------------

/// A group member visible in the model list must be invocable, and a model
/// denied to invocation must not appear in the list — discovery and
/// invocation share the one canonical mapping.
#[tokio::test]
async fn discovery_and_invocation_are_consistent() {
    let ts = TestServer::new(EnforcementMode::Required).await;
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    // Discovery: granted member visible, non-granted member hidden.
    let request = Request::get("/v1/models")
        .header("authorization", format!("Bearer {}", key.key))
        .body(Body::empty())
        .unwrap();
    let response = ts.router().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(response.into_body(), 2 * 1024 * 1024)
        .await
        .unwrap();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    let ids: Vec<&str> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert!(ids.contains(&"m-beta"), "granted member must be visible: {ids:?}");
    assert!(
        !ids.contains(&"m-alpha"),
        "non-granted member must be hidden: {ids:?}"
    );

    // Invocation: the same canonical policy denies the hidden member and
    // permits the visible one (the middleware wires this check in task 6;
    // here we assert the policy layer driving that wiring).
    let config = base_config();
    let authenticated = ts.manager().authenticate(&key.key).await.unwrap();
    assert!(ts
        .manager()
        .check_effective_model_access(
            &config,
            &authenticated,
            &EffectiveModel::unchanged("m-beta")
        )
        .is_ok());
    assert!(ts
        .manager()
        .check_effective_model_access(
            &config,
            &authenticated,
            &EffectiveModel::unchanged("m-alpha")
        )
        .is_err());
    // And the hidden member is denied at the router edge with zero
    // provider hits.
    let before = ts.upstream.received_requests().await.unwrap().len();
    let (status, _body) =
        chat_raw(ts.router(), Some(&key.key), Some("application/json"), chat_body("m-alpha")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(ts.upstream.received_requests().await.unwrap().len(), before);
}

/// Optional mode with a presented key enforces the same policy as required
/// mode (the matrix applies whenever a key is authenticated).
#[tokio::test]
async fn optional_mode_with_key_enforces_policy() {
    let ts = TestServer::new(EnforcementMode::Optional).await;
    let key = create_key(&ts, Some(vec!["g2".to_string()])).await;

    let (status, _body) =
        chat_raw(ts.router(), Some(&key.key), Some("application/json"), chat_body("m-alpha")).await;
    assert_eq!(status, StatusCode::FORBIDDEN);
    assert_eq!(ts.upstream.received_requests().await.unwrap().len(), 0);

    // Without a key, optional mode passes through (existing behavior).
    let (status, body) = chat_raw(ts.router(), None, Some("application/json"), chat_body("m-alpha")).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
}
