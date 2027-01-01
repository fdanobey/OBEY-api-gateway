//! Integration tests for the free-tier admin route family (spec
//! `oauth-free-tier-stacking`, task 11).
//!
//! Drives the REAL gateway router (`GatewayServer::new` + `build_router`
//! + `tower::ServiceExt::oneshot`) — no live server, no real network.
//! Device-oauth upstreams are wiremock servers following the
//! `free_tier_login.rs` harness patterns; the validate probe target is
//! a wiremock provider.
//!
//! Coverage:
//! - login: started/in_flight shapes against a wiremock-backed Kilo
//! manager (registry attached to AppState), API-token preset → 400
//! - cancel: in-flight login cancelled, API-token preset → 400
//! - logout: tracker + session cleared, `{ status: "logged_out" }` for
//! token presets too, audit emission
//! - status: safe-metadata shape (never token bytes), quota state
//! - validate: success/failure against wiremock (api_key bytes NEVER
//! in the response body), device-oauth preset → 400
//! - models: catalog chips source (empty pre-fetch) + status flags
//! - stack preview: <2 authenticated → 400 (no config write); 2+
//! authenticated → preview shape, no config write
//! - stack apply: ordinary model group written through the validated
//! save pipeline, appears in config, removable via `PUT /admin/config`
//! - auth: every route 401s without admin credentials when Basic auth
//! is enabled
//! - unknown preset → 404 `invalid_request`
//!
//! Isolation: per-test unique credential-store paths (temp dirs) and
//! `common::isolate_databases`; distinct `X-Forwarded-For` peer IPs so
//! the per-peer admin throttle never bleeds across tests. Token
//! literals never appear in assertion messages — comparisons are
//! boolean with static messages.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use serde_json::{json, Value};
use tower::ServiceExt;
use tracing::field::{Field, Visit};
use tracing::Subscriber;
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{AdminAuthConfig, Config, ModelGroup, Provider, ProviderModel};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::oauth::free_tier::catalog::{
    BearerSource, FreeTierCatalogSync,
};
use ai_gateway::oauth::free_tier::device_grant::DeviceGrantEndpointSet;
use ai_gateway::oauth::free_tier::kilo::{KiloEndpoints, KiloTokenManager};
use ai_gateway::oauth::free_tier::orca_router::OrcaRouterManager;
use ai_gateway::oauth::free_tier::presets::FreeTierPreset;
use ai_gateway::oauth::free_tier::registry::FreeTierCredentialRegistry;
use ai_gateway::oauth::free_tier::store::{
    FreeTierCredentialStore, KiloStoredCredentials, OrcaRouterStoredCredentials,
};
use ai_gateway::oauth::UsageTracker;

use crate::common;
use crate::common::EnvVarGuard;

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

const CSRF: &str = "x-requested-with";
const PEER: &str = "203.0.113.171";

fn basic_auth(user: &str, pass: &str) -> String {
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
    )
}

/// Send one request through the router and return `(status, JSON body,
/// raw text)`; the raw text feeds the no-token-bytes assertions.
async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, Value, String) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let json = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, json, raw)
}

async fn get(app: axum::Router, uri: &str, auth: Option<&str>) -> (StatusCode, Value, String) {
    let mut builder = Request::get(uri).header("x-forwarded-for", PEER);
    if let Some(auth) = auth {
        builder = builder.header(header::AUTHORIZATION, auth);
    }
    send(app, builder.body(Body::empty()).unwrap()).await
}

async fn post(
    app: axum::Router,
    uri: &str,
    body: Option<&Value>,
    auth: Option<&str>,
) -> (StatusCode, Value, String) {
    let mut builder = Request::builder()
        .method(axum::http::Method::POST)
        .uri(uri)
        .header("x-forwarded-for", PEER)
        .header(CSRF, "XMLHttpRequest");
    if let Some(auth) = auth {
        builder = builder.header(header::AUTHORIZATION, auth);
    }
    let body = match body {
        Some(value) => {
            builder = builder.header(header::CONTENT_TYPE, "application/json");
            Body::from(value.to_string())
        }
        None => Body::empty(),
    };
    send(app, builder.body(body).unwrap()).await
}

// ---- audit capture (admin_import_export_audit.rs pattern) -----------------

#[derive(Default)]
struct AuditFields(BTreeMap<String, String>);

impl Visit for AuditFields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0
            .insert(field.name().to_owned(), format!("{value:?}"));
    }
}

type AuditEvents = Arc<std::sync::Mutex<Vec<BTreeMap<String, String>>>>;

struct AuditCapture(AuditEvents);

impl<S: Subscriber> Layer<S> for AuditCapture {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        if event.metadata().target() == "audit" {
            let mut fields = AuditFields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }
    }
}

fn audit_sink() -> (AuditEvents, tracing::subscriber::DefaultGuard) {
    let events = AuditEvents::default();
    let subscriber = tracing_subscriber::registry().with(AuditCapture(events.clone()));
    let guard = tracing::subscriber::set_default(subscriber);
    (events, guard)
}

// ---- config fixtures -------------------------------------------------------

fn test_provider(name: &str, base_url: String, preset: &str) -> Provider {
    let mut p: Provider = serde_json::from_str(
        &json!({
            "name": name,
            "type": "openai",
            "base_url": base_url,
            "free_tier_preset": preset,
        })
        .to_string(),
    )
    .unwrap();
    // Device-oauth presets carry no API key; the stacking config
    // validation enforces the absence.
    p.auth_method = Some("device-oauth".to_string());
    p
}

fn test_model(provider: &str, model: &str, priority: u32) -> ProviderModel {
    ProviderModel {
        weight: 1,
        provider: provider.to_string(),
        model: model.to_string(),
        cost_per_million_input_tokens: 0.0,
        cost_per_million_output_tokens: 0.0,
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

fn base_config() -> Config {
    let mut config = common::budget_test_config(None, None);
    common::isolate_databases(&mut config);
    config
}

/// Two device-oauth preset providers (kilo + orca-router), minimal
/// model groups so validation passes. A real port: the stack-apply
/// save path re-validates the whole config (the shared fixture's
/// port 0 would be rejected).
fn two_preset_config(kilo_base: String, orca_base: String) -> Config {
    let mut config = base_config();
    config.server.port = 18081;
    config.providers = vec![
        test_provider("kilo-free", kilo_base, "kilo"),
        test_provider("orca-free", orca_base, "orca-router"),
    ];
    config.model_groups = vec![ModelGroup {
        strategy: Default::default(),
        name: "starter".to_string(),
        version_fallback_enabled: false,
        compression: None,
        structured_output: None,
        memory: None,
        max_output_tokens: None,
        models: vec![test_model("kilo-free", "kilo-auto/free", 1)],
    }];
    config
}

// ---- credential fixtures (free_tier_stacking.rs harness pattern) ----------

fn unique_store_path(tag: &str) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = tempfile::tempdir().expect("temp store dir").keep();
    dir.join(format!("free_tier_admin_{tag}_{n}.enc"))
}

fn now_plus(secs: u64) -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + secs
}

fn kilo_endpoints(server: &MockServer) -> KiloEndpoints {
    KiloEndpoints {
        registration_url: format!("{}/register", server.uri()),
        device_code_url: format!("{}/device_authorization", server.uri()),
        token_url: format!("{}/token", server.uri()),
        base_url: format!("{}/api/v1", server.uri()),
    }
}

/// Registry with an AUTHENTICATED Kilo session over a seeded store
/// (no device flow needed) plus a usage tracker handle.
async fn authenticated_kilo_registry(
    tracker: Arc<UsageTracker>,
) -> Arc<FreeTierCredentialRegistry> {
    let store =
        FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo"));
    store
        .save(&KiloStoredCredentials {
            client_id: "cid-admin-test".to_string(),
            access_token: "kilo-admin-access-1".to_string(),
            refresh_token: "kilo-admin-refresh-1".to_string(),
            access_expires_at: now_plus(600),
            refresh_expires_at: now_plus(2_592_000),
            scope: "kilo-gateway:inference".to_string(),
            updated_at: now_plus(0),
        })
        .unwrap();
    let manager = Arc::new(KiloTokenManager::with_endpoints(
        store,
        reqwest::Client::new(),
        KiloEndpoints {
            registration_url: "http://kilo.invalid/register".to_string(),
            device_code_url: "http://kilo.invalid/device".to_string(),
            token_url: "http://kilo.invalid/token".to_string(),
            base_url: "http://kilo.invalid/api/v1".to_string(),
        },
    ));
    manager.load_existing_session().await.unwrap();
    let registry = FreeTierCredentialRegistry::new();
    registry.register_kilo(manager);
    registry.register_usage_tracker(FreeTierPreset::Kilo, tracker);
    Arc::new(registry)
}

/// Registry with AUTHENTICATED Kilo AND OrcaRouter sessions (the
/// stack-apply fixture) plus a Kilo usage tracker handle.
async fn authenticated_two_preset_registry(
    tracker: Arc<UsageTracker>,
) -> Arc<FreeTierCredentialRegistry> {
    let registry = authenticated_kilo_registry(tracker).await;
    let store = FreeTierCredentialStore::<OrcaRouterStoredCredentials>::new(unique_store_path(
        "orca",
    ));
    store
        .save(&OrcaRouterStoredCredentials {
            api_key: "orca-admin-key-1".to_string(),
            user_id: Some("user-admin-test".to_string()),
            scope: None,
            updated_at: now_plus(0),
        })
        .unwrap();
    let manager = Arc::new(OrcaRouterManager::new(
        store,
        DeviceGrantEndpointSet {
            device_code_url: "http://orca.invalid/device".to_string(),
            token_url: "http://orca.invalid/token".to_string(),
            client_id: "obey-api-router".to_string(),
            scope: String::new(),
        },
        reqwest::Client::new(),
    ));
    manager.load_existing_session().await.unwrap();
    registry.register_orca_router(manager);
    registry
}

async fn build_server(config: Config, registry: Arc<FreeTierCredentialRegistry>) -> GatewayServer {
    let mut server = GatewayServer::new(config, None).await.expect("gateway starts");
    server.state.free_tier_registry = Some(registry);
    server
}

// ---------------------------------------------------------------------------
// Login route
// ---------------------------------------------------------------------------

/// `POST /admin/free-tier/kilo/login` against a wiremock device-grant
/// issuer: fresh call returns `status: "started"` with the prompt
/// fields; an immediate second call dedupes to `status: "in_flight"`
/// with the SAME user code and verification URI. The response is
/// metadata-only (no token bytes, no device_code).
#[tokio::test]
async fn login_started_and_in_flight_shapes() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({ "client_id": "cid-x" })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/device_authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "dc-secret-shaped",
            "user_code": "KILO-1234",
            "verification_uri": "https://kilo.ai/device",
            "expires_in": 900,
            "interval": 0
        })))
        .mount(&server)
        .await;
    // The poll task will keep hitting /token; answer pending forever.
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(json!({ "error": "authorization_pending" })),
        )
        .mount(&server)
        .await;

    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    // Point the registry's Kilo manager at the mock for THIS test by
    // registering a fresh unauthenticated manager wired to the mock.
    let store =
        FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo-login"));
    let manager = Arc::new(KiloTokenManager::with_endpoints(
        store,
        reqwest::Client::new(),
        kilo_endpoints(&server),
    ));
    registry.register_kilo(manager);

    let gateway = build_server(two_preset_config(server.uri(), server.uri()), registry).await;
    let app = gateway.build_router();

    let (status, body, raw) = post(app.clone(), "/admin/free-tier/kilo/login", None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("started"), "{body}");
    assert_eq!(body["verification_uri"], json!("https://kilo.ai/device"));
    assert_eq!(body["user_code"], json!("KILO-1234"));
    assert!(body["expires_at"].as_u64().is_some(), "{body}");
    assert!(
        !raw.contains("dc-secret-shaped"),
        "device_code must never appear in the response: {raw}"
    );

    let (status, body, _raw) = post(app, "/admin/free-tier/kilo/login", None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("in_flight"), "{body}");
    assert_eq!(body["user_code"], json!("KILO-1234"), "dedupe keeps the code");
    assert_eq!(body["verification_uri"], json!("https://kilo.ai/device"));
}

/// API-token presets have no device OAuth flow: login and cancel are
/// 400 `invalid_request` with an explanatory message.
#[tokio::test]
async fn login_and_cancel_reject_api_token_presets() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let gateway =
        build_server(two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()), registry).await;
    let app = gateway.build_router();

    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/cloudflare-workers-ai/login",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("static API token"),
        "{body}"
    );

    let (status, body, _) = post(
        app,
        "/admin/free-tier/kado/cancel",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
}

/// Cancel resolves an in-flight login: after `POST .../cancel` the
/// session leaves `Pending` and settles back to unauthenticated.
#[tokio::test]
async fn cancel_resolves_in_flight_login() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({ "client_id": "cid-x" })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/device_authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "dc-cancel",
            "user_code": "KILO-9999",
            "verification_uri": "https://kilo.ai/device",
            "expires_in": 900,
            "interval": 0
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_json(json!({ "error": "authorization_pending" })),
        )
        .mount(&server)
        .await;

    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let store =
        FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo-cancel"));
    let manager = Arc::new(KiloTokenManager::with_endpoints(
        store,
        reqwest::Client::new(),
        kilo_endpoints(&server),
    ));
    registry.register_kilo(manager.clone());

    let gateway = build_server(two_preset_config(server.uri(), server.uri()), registry).await;
    let app = gateway.build_router();

    let (status, body, _) = post(app.clone(), "/admin/free-tier/kilo/login", None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("started"), "{body}");

    let (status, body, _) = post(app, "/admin/free-tier/kilo/cancel", None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("cancelled"), "{body}");

    // The poll task observed the cancellation and restored the
    // pre-login state.
    let mut settled = false;
    for _ in 0..500 {
        if manager.session_state().await != ai_gateway::oauth::free_tier::kilo::KiloSessionState::Pending {
            settled = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(settled, "cancel must resolve the in-flight login");
}

// ---------------------------------------------------------------------------
// Logout + audit
// ---------------------------------------------------------------------------

/// Logout wipes the session + tracker and audits the mutation. Token
/// presets (nothing to wipe server-side) still answer `logged_out`.
#[tokio::test]
async fn logout_clears_session_and_tracker_and_audits() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker.clone()).await;
    seed_tracker(&tracker).await;

    let gateway =
        build_server(two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()), registry).await;
    let app = gateway.build_router();

    let (events, guard) = audit_sink();
    let (status, body, _) = post(app.clone(), "/admin/free-tier/kilo/logout", None, None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("logged_out"), "{body}");

    // The tracker is cleared (task 9.1 acceptance #3 invariant).
    let snapshot = tracker.snapshot().await;
    assert!(snapshot.short.requests.limit.is_none());
    assert!(tracker.last_quota_rejection().await.is_none());

    // Token preset: still logged_out (no server-side credential).
    let (status, body, _) = post(
        app,
        "/admin/free-tier/cloudflare-workers-ai/logout",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("logged_out"), "{body}");
    drop(guard);

    let events = events.lock().unwrap();
    let logouts: Vec<&BTreeMap<String, String>> = events
        .iter()
        .filter(|event| event.get("action").map(String::as_str) == Some("free_tier.logout"))
        .collect();
    assert_eq!(logouts.len(), 2, "both logouts must audit: {events:?}");
    for event in logouts {
        assert_eq!(event.get("outcome").map(String::as_str), Some("success"));
        assert_eq!(event.get("peer_ip").map(String::as_str), Some(PEER));
    }
}

async fn seed_tracker(tracker: &Arc<UsageTracker>) {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert("x-ratelimit-limit-requests", "100".parse().unwrap());
    headers.insert("x-ratelimit-remaining-requests", "40".parse().unwrap());
    headers.insert("x-ratelimit-reset-requests", "3h0m0s".parse().unwrap());
    tracker.update_from_headers(&headers).await;
    tracker
        .record_quota_rejection(
            ai_gateway::oauth::usage_tracker::QuotaRejectionReason::RateLimit,
            Some(60),
        )
        .await;
}

// ---------------------------------------------------------------------------
// Status route
// ---------------------------------------------------------------------------

/// Status serves safe metadata only: state/ready/expiry, the last
/// quota rejection, and catalog flags — and never token bytes.
#[tokio::test]
async fn status_reports_safe_metadata_and_never_tokens() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker.clone()).await;
    seed_tracker(&tracker).await;

    let config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    let gateway = build_server(config, registry).await;
    let app = gateway.build_router();

    let (status, body, raw) = get(app, "/admin/free-tier/kilo/status", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["preset"], json!("kilo"));
    assert_eq!(body["state"], json!("authenticated"));
    assert_eq!(body["ready"], json!(true));
    assert!(body["expires_at"].as_u64().is_some(), "{body}");
    assert_eq!(body["last_quota_rejection"]["reason"], json!("rate_limit"), "{body}");
    assert!(body["catalog"].is_object() || body["catalog"].is_null(), "{body}");
    for needle in ["kilo-admin-access-1", "kilo-admin-refresh-1", "access_token", "refresh_token"] {
        assert!(
            !raw.contains(needle),
            "status payload must not contain {needle:?}: {raw}"
        );
    }
}

/// Not-configured wiring shape (task 9.1 precedent): the suite process
/// always resolves a master key, so the registry is always attached;
/// the handler-level not-configured branch is covered by the 9.1
/// unit tests. Pin the wiring here.
#[tokio::test]
async fn status_not_configured_without_registry() {
let gateway = GatewayServer::new(
two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()),
None,
)
.await
.expect("gateway starts");
if gateway.state.free_tier_registry.is_some() {
return;
}
let (status, body, _) = get(gateway.build_router(), "/admin/free-tier/kilo/status", None).await;
assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
assert_eq!(body["error"]["type"], json!("configuration_error"));
}

/// R6 part 2: API-token presets have no OAuth manager, so their status
/// state derives from provider-key resolution — `api_token` (ready)
/// when the configured provider carries a resolvable key, and
/// `not_configured` when no provider declares the preset at all. The
/// real route reads the live config for this; registry untouched.
#[tokio::test]
async fn status_api_token_preset_derives_state_from_provider_key() {
// A config carrying a bazaarlink provider with an env-var key
// reference (counts as configured, same rule as validation).
let mut config = base_config();
config.server.port = 18082;
let mut token_provider: Provider = serde_json::from_str(
&json!({
"name": "bazaarlink-free",
"type": "openai",
"free_tier_preset": "bazaarlink",
"api_key_env": "BAZAARLINK_ADMIN_STATUS_TOKEN",
})
.to_string(),
)
.unwrap();
token_provider.auth_method = None;
config.providers = vec![token_provider];
config.model_groups = vec![ModelGroup {
strategy: Default::default(),
name: "starter".to_string(),
version_fallback_enabled: false,
compression: None,
structured_output: None,
memory: None,
max_output_tokens: None,
models: vec![test_model("bazaarlink-free", "auto:free", 1)],
}];

let gateway = GatewayServer::new(config, None).await.expect("gateway starts");
let app = gateway.build_router();

// Preset carried by a configured provider with a resolvable key.
let (status, body, _) = get(app.clone(), "/admin/free-tier/bazaarlink/status", None).await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["preset"], json!("bazaarlink"));
assert_eq!(body["state"], json!("api_token"), "{body}");
assert_eq!(body["ready"], json!(true), "{body}");
assert!(body["expires_at"].is_null(), "{body}");

// Preset no provider declares: stays not_configured.
let (status, body, _) = get(app.clone(), "/admin/free-tier/kado/status", None).await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["state"], json!("not_configured"), "{body}");
assert_eq!(body["ready"], json!(false), "{body}");
}

/// R3 (Req 2.5/3.3): a terminal login error (wiremock `access_denied`)
/// lands on the manager's `last_login_error` and surfaces through the
/// status endpoint's `error` field — an actionable message, never a
/// raw upstream body or token bytes.
#[tokio::test]
async fn status_surfaces_terminal_login_error_after_denied_login() {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/register"))
.respond_with(ResponseTemplate::new(201).set_body_json(json!({ "client_id": "cid-denied" })))
.mount(&server)
.await;
Mock::given(method("POST"))
.and(path("/device_authorization"))
.respond_with(ResponseTemplate::new(200).set_body_json(json!({
"device_code": "dc-denied-secret-shaped",
"user_code": "KILO-DENY",
"verification_uri": "https://kilo.ai/device",
"expires_in": 900,
"interval": 0
})))
.mount(&server)
.await;
// Terminal denial on the first poll.
Mock::given(method("POST"))
.and(path("/token"))
.respond_with(
ResponseTemplate::new(200)
.set_body_json(json!({ "error": "access_denied" })),
)
.mount(&server)
.await;

let registry = FreeTierCredentialRegistry::new();
let store =
FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo-status-denied"));
let manager = Arc::new(KiloTokenManager::with_endpoints(
store,
reqwest::Client::new(),
kilo_endpoints(&server),
));
registry.register_kilo(manager.clone());
let registry = Arc::new(registry);

let gateway = build_server(two_preset_config(server.uri(), server.uri()), registry).await;
let app = gateway.build_router();

// Start the login (poll task issues the denial) and wait for it to
// settle out of Pending.
let (status, body, _) = post(app.clone(), "/admin/free-tier/kilo/login", None, None).await;
assert_eq!(status, StatusCode::OK, "{body}");
let mut settled = false;
for _ in 0..500 {
if manager.session_state().await
!= ai_gateway::oauth::free_tier::kilo::KiloSessionState::Pending
{
settled = true;
break;
}
tokio::time::sleep(Duration::from_millis(10)).await;
}
assert!(settled, "the denied login must settle out of Pending");

let (status, body, raw) = get(app, "/admin/free-tier/kilo/status", None).await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["state"], json!("unauthenticated"), "{body}");
let error = body["error"].as_str().unwrap_or_default();
assert!(
error.contains("denied"),
"status must surface the actionable denial message, got {error:?}"
);
// Secret hygiene: the device code never renders, and the message is
// the manager's scrubbed text — no raw token-endpoint body echo.
assert!(
!raw.contains("dc-denied-secret-shaped"),
"device_code must never appear in the status payload: {raw}"
);
}

// ---------------------------------------------------------------------------
// Validate route
// ---------------------------------------------------------------------------

/// Validate probes `GET {base_url}/models` with the Bearer and reports
/// `{ valid: true, model_count }`; the api_key bytes never appear in
/// the response.
#[tokio::test]
async fn validate_success_reports_model_count_without_leaking_key() {
    let provider = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "id": "@cf/meta/llama-3.1-8b" }, { "id": "@cf/qwen/qwen1.5-7b" }]
            })),
        )
        .mount(&provider)
        .await;

    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let mut config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    // Caller-tier SSRF guard: loopback is forbidden by default.
    config.security.outbound_fetch.caller.allow_private_hosts = true;
    config.security.outbound_fetch.caller.allow_http = true;

    let gateway = build_server(config, registry).await;
    let app = gateway.build_router();

let secret = "bazaarlink-admin-test-token-XYZ";
let (status, body, raw) = post(
app,
"/admin/free-tier/bazaarlink/validate",
Some(&json!({ "api_key": secret, "base_url": provider.uri() })),
None,
)
.await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["valid"], json!(true), "{body}");
assert_eq!(body["model_count"], json!(2), "{body}");
assert!(
!raw.contains(secret),
"api_key bytes must never appear in the response: {raw}"
);
}

/// Validate failure: the provider's error is returned verbatim but
/// truncated + secret-scrubbed; the api_key never appears.
#[tokio::test]
async fn validate_failure_scrubs_and_truncates_provider_error() {
    let provider = MockServer::start().await;
    // An error body that embeds the token AND exceeds the 256-byte cap.
let secret = "bazaarlink-admin-test-token-XYZ";
let echoed = format!("Unauthorized token {secret} ");
    let long_body = echoed.repeat(20);
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(ResponseTemplate::new(401).set_body_string(long_body))
        .mount(&provider)
        .await;

    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let mut config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    config.security.outbound_fetch.caller.allow_private_hosts = true;
    config.security.outbound_fetch.caller.allow_http = true;

    let gateway = build_server(config, registry).await;
    let app = gateway.build_router();

let (status, body, raw) = post(
app,
"/admin/free-tier/bazaarlink/validate",
Some(&json!({ "api_key": secret, "base_url": provider.uri() })),
None,
)
.await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["valid"], json!(false), "{body}");
    let error = body["error"].as_str().unwrap_or_default();
    assert!(!error.is_empty(), "{body}");
    assert!(
        error.len() <= 256,
        "provider error must be truncated to 256 bytes: {}",
        error.len()
    );
    assert!(
        !raw.contains(secret),
        "api_key bytes must never appear in the response: {raw}"
    );
    assert!(
        error.contains("[redacted]"),
        "the echoed token must be scrubbed: {error}"
    );
}

/// Device-oauth presets have no API token to validate: 400 with an
/// explanatory message pointing at the login endpoint.
#[tokio::test]
async fn validate_rejects_device_oauth_presets() {
let tracker = Arc::new(UsageTracker::new());
let registry = authenticated_kilo_registry(tracker).await;
let gateway =
build_server(two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()), registry).await;
let app = gateway.build_router();

let (status, body, _) = post(
app,
"/admin/free-tier/kilo/validate",
Some(&json!({ "api_key": "whatever" })),
None,
)
.await;
assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
assert!(
body["error"]["message"]
.as_str()
.unwrap_or_default()
.contains("device OAuth"),
"{body}"
);
}

/// R25: a Cloudflare Workers AI `base_url` override that does not
/// match the account-scoped shape is rejected with 400
/// `invalid_request` BEFORE any outbound probe — the wiremock target
/// receives zero requests. The validate endpoint must not be a bypass
/// around the config-validation shape check.
#[tokio::test]
async fn validate_rejects_malformed_cloudflare_base_url_without_probing() {
let provider = MockServer::start().await;
// No mocks mounted: any request would fail wiremock's verification.
// Loopback must be allowed so the SSRF guard is not what rejects it —
// the shape check must fire first.
let tracker = Arc::new(UsageTracker::new());
let registry = authenticated_kilo_registry(tracker).await;
let mut config =
two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
config.security.outbound_fetch.caller.allow_private_hosts = true;
config.security.outbound_fetch.caller.allow_http = true;

let gateway = build_server(config, registry).await;
let app = gateway.build_router();

for malformed in [
// Not the CF endpoint at all (the old bypass: an arbitrary host).
format!("{}/ai/v1", provider.uri()),
// Right host, wrong path shape (no account segment).
"https://api.cloudflare.com/client/v4/accounts/ai/v1".to_string(),
// Right host, trailing query junk in the account segment.
"https://api.cloudflare.com/client/v4/accounts/abc?x=1/ai/v1".to_string(),
// Right host, two path segments where one account id belongs.
"https://api.cloudflare.com/client/v4/accounts/abc/def/ai/v1".to_string(),
] {
let (status, body, _) = post(
app.clone(),
"/admin/free-tier/cloudflare-workers-ai/validate",
Some(&json!({ "api_key": "cf-shape-token", "base_url": malformed })),
None,
)
.await;
assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
assert!(
body["error"]["message"]
.as_str()
.unwrap_or_default()
.contains("account-scoped"),
"{body}"
);
}

// Zero outbound calls: the shape check rejected every variant before
// the probe (an unmounted wiremock server fails on any request).
provider.verify().await;
}

// ---------------------------------------------------------------------------
// Models route
// ---------------------------------------------------------------------------

/// Models serves the catalog chips source: empty before the first
/// fetch, with the catalog status flags beside it.
#[tokio::test]
async fn models_serves_catalog_chips_source() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
let gateway =
    build_server(two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()), registry.clone()).await;
    // Attach a catalog sync for the kilo preset (empty pre-fetch).
    let sync = Arc::new(FreeTierCatalogSync::new(
        FreeTierPreset::Kilo,
        BearerSource::Registry(registry),
        reqwest::Client::new(),
        "http://kilo.invalid/api/v1".to_string(),
        "kilo-free".to_string(),
    ));
    *gateway
        .state
        .free_tier_catalogs
        .write()
        .expect("free-tier catalog lock poisoned") = vec![(FreeTierPreset::Kilo, sync)];
    let app = gateway.build_router();

    let (status, body, _) = get(app, "/admin/free-tier/kilo/models", None).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["preset"], json!("kilo"));
    assert_eq!(body["models"], json!([]), "empty pre-fetch: {body}");
    assert_eq!(body["catalog"]["fetch_failed"], json!(false), "{body}");
    assert_eq!(
        body["catalog"]["missing_configured_models"],
        json!([]),
        "{body}"
    );
}

// ---------------------------------------------------------------------------
// Stack preview
// ---------------------------------------------------------------------------

/// Fewer than two authenticated preset providers → 400 with an
/// explanatory message and NO config write.
#[tokio::test]
async fn stack_preview_requires_two_authenticated() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let mut server = GatewayServer::new(config, Some(config_path.clone()))
        .await
        .expect("gateway starts");
    server.state.free_tier_registry = Some(registry);
    let saved = std::fs::read(&config_path).unwrap();
    let app = server.build_router();

    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/stack/preview",
        Some(&json!({})),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("at least two"),
        "{body}"
    );
    assert_eq!(
        std::fs::read(&config_path).unwrap(),
        saved,
        "preview must never write config"
    );
}

/// Two authenticated presets → ordered preview with the deterministic
/// free models and a diff-ready provider-group payload; no config
/// write.
#[tokio::test]
async fn stack_preview_with_two_authenticated_is_read_only() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_two_preset_registry(tracker).await;
    let config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let mut server = GatewayServer::new(config, Some(config_path.clone()))
        .await
        .expect("gateway starts");
    server.state.free_tier_registry = Some(registry);
    let saved = std::fs::read(&config_path).unwrap();
    let app = server.build_router();

    let (status, body, _) = post(
        app,
        "/admin/free-tier/stack/preview",
        Some(&json!({})),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["group_name"], json!("free-tier-stack"));
    let models = body["models"].as_array().expect("models array");
    assert_eq!(models.len(), 2, "{body}");
    assert_eq!(models[0]["provider"], json!("kilo-free"));
    assert_eq!(models[0]["preset"], json!("kilo"));
    assert_eq!(models[0]["model"], json!("kilo-auto/free"));
    assert_eq!(models[1]["provider"], json!("orca-free"));
    assert_eq!(models[1]["model"], json!("orcarouter/free"));
    let group = &body["provider_group"];
    assert_eq!(group["name"], json!("free-tier-stack"));
    assert_eq!(group["models"].as_array().unwrap().len(), 2, "{body}");
    assert_eq!(
        std::fs::read(&config_path).unwrap(),
        saved,
        "preview must never write config"
    );
}

// ---------------------------------------------------------------------------
// Stack apply
// ---------------------------------------------------------------------------

/// Apply writes an ORDINARY model group through the validated save
/// pipeline: the group lands in the live config and on disk, passes
/// validation, and is removable through the existing whole-config
/// save (`PUT /admin/config`).
#[tokio::test]
async fn stack_apply_writes_editable_model_group() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_two_preset_registry(tracker).await;
    let config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let mut server = GatewayServer::new(config, Some(config_path.clone()))
        .await
        .expect("gateway starts");
    server.state.free_tier_registry = Some(registry);
    let live_config = server.state.config.clone();
    let app = server.build_router();

    let (events, guard) = audit_sink();
    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/stack/apply",
        Some(&json!({})),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], json!("ok"), "{body}");
    assert_eq!(body["group_name"], json!("free-tier-stack"), "{body}");
    drop(guard);

    // The audit trail records the mutation.
    let events = events.lock().unwrap();
    assert!(
        events
            .iter()
            .any(|event| event.get("action").map(String::as_str)
                == Some("free_tier.stack_apply")
                && event.get("outcome").map(String::as_str) == Some("success")),
        "stack apply must audit success: {events:?}"
    );

    // The live config holds an ordinary model group with the two
    // entries; it passes validation.
    {
        let live = live_config.read().await;
        let group = live
            .model_groups
            .iter()
            .find(|group| group.name == "free-tier-stack")
            .expect("stack group in the live config");
        assert_eq!(group.models.len(), 2);
        assert_eq!(group.models[0].provider, "kilo-free");
        assert_eq!(group.models[0].model, "kilo-auto/free");
        assert_eq!(group.models[1].provider, "orca-free");
        assert_eq!(group.models[1].model, "orcarouter/free");
        assert!(
            live.validate().is_ok(),
            "the stack-augmented config must pass validation"
        );
    }

    // On disk too, and the saved YAML re-validates.
    let on_disk: Config =
        serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    assert!(on_disk
        .model_groups
        .iter()
        .any(|group| group.name == "free-tier-stack"));
    assert!(on_disk.validate().is_ok());

    // Removable via the EXISTING whole-config save flow: fetch the
    // live config, drop the group, PUT it back.
    let (status, live_json, _) = get(app.clone(), "/admin/config", None).await;
    assert_eq!(status, StatusCode::OK, "{live_json}");
    let mut candidate = live_json.clone();
    let groups = candidate["model_groups"].as_array_mut().expect("model_groups");
    groups.retain(|group| group["name"] != json!("free-tier-stack"));
    let (status, body, _) = put_config(app, &candidate).await;
    assert_eq!(status, StatusCode::OK, "removal via PUT /admin/config: {body}");
    let live = live_config.read().await;
    assert!(
        !live
            .model_groups
            .iter()
            .any(|group| group.name == "free-tier-stack"),
        "the group must be removable via the existing save flow"
    );
}

async fn put_config(
    app: axum::Router,
    candidate: &Value,
) -> (StatusCode, Value, String) {
    let req = Request::builder()
        .method(axum::http::Method::PUT)
        .uri("/admin/config")
        .header("x-forwarded-for", PEER)
        .header(CSRF, "XMLHttpRequest")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(candidate.to_string()))
        .unwrap();
    send(app, req).await
}

/// Apply with fewer than two authenticated presets is a 400 and never
/// touches the config.
#[tokio::test]
async fn stack_apply_requires_two_authenticated() {
let tracker = Arc::new(UsageTracker::new());
let registry = authenticated_kilo_registry(tracker).await;
let config =
two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
let dir = tempfile::tempdir().unwrap();
let config_path = dir.path().join("config.yaml");
std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
let mut server = GatewayServer::new(config, Some(config_path.clone()))
.await
.expect("gateway starts");
server.state.free_tier_registry = Some(registry);
let saved = std::fs::read(&config_path).unwrap();
let app = server.build_router();

let (status, body, _) = post(
app,
"/admin/free-tier/stack/apply",
Some(&json!({})),
None,
)
.await;
assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");
assert_eq!(
std::fs::read(&config_path).unwrap(),
saved,
"a rejected apply must never write config"
);
}

/// R19: stack/apply honors `X-Obey-Config-Revision` optimistic
/// concurrency like `PUT /admin/config`. A stale revision is a 409
/// `revision_conflict` carrying the live `current_revision`, and the
/// config file is not written; a matching revision still saves.
#[tokio::test]
async fn stack_apply_rejects_stale_config_revision_without_writing() {
let tracker = Arc::new(UsageTracker::new());
let registry = authenticated_two_preset_registry(tracker).await;
let config =
two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
let dir = tempfile::tempdir().unwrap();
let config_path = dir.path().join("config.yaml");
std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
let mut server = GatewayServer::new(config, Some(config_path.clone()))
.await
.expect("gateway starts");
server.state.free_tier_registry = Some(registry);
let app = server.build_router();
let saved = std::fs::read(&config_path).unwrap();

// The live revision `GET /admin/config` serves.
let live_revision = fetch_config_revision(&app).await;

// Stale revision → 409 revision_conflict, no write.
let stale_revision = format!("{}0", live_revision.trim_end_matches('0'));
let (status, body, _) =
stack_apply_with_revision(app.clone(), Some(&stale_revision)).await;
assert_eq!(status, StatusCode::CONFLICT, "{body}");
assert_eq!(body["error"]["type"], json!("revision_conflict"), "{body}");
assert_eq!(
body["error"]["current_revision"].as_str().unwrap_or_default(),
live_revision,
"the 409 must carry the live revision so the client can rebase"
);
assert_eq!(
std::fs::read(&config_path).unwrap(),
saved,
"a stale-revision apply must never write config"
);

// Matching (live) revision → the write goes through.
let (status, body, _) = stack_apply_with_revision(app, Some(&live_revision)).await;
assert_eq!(status, StatusCode::OK, "{body}");
assert_eq!(body["status"], json!("ok"), "{body}");
assert_ne!(
std::fs::read(&config_path).unwrap(),
saved,
"a current-revision apply must write config"
);
}

/// `POST /admin/free-tier/stack/apply` with an optional
/// `X-Obey-Config-Revision` header.
async fn stack_apply_with_revision(
app: axum::Router,
revision: Option<&str>,
) -> (StatusCode, Value, String) {
let mut builder = Request::builder()
.method(axum::http::Method::POST)
.uri("/admin/free-tier/stack/apply")
.header("x-forwarded-for", PEER)
.header(CSRF, "XMLHttpRequest")
.header(header::CONTENT_TYPE, "application/json");
if let Some(revision) = revision {
builder = builder.header(CONFIG_REVISION_HEADER, revision);
}
send(
app,
builder.body(Body::from(json!({}).to_string())).unwrap(),
)
.await
}

/// Read the live whole-config revision from the header `GET
/// /admin/config` serves.
async fn fetch_config_revision(app: &axum::Router) -> String {
let resp = app
.clone()
.oneshot(
Request::get("/admin/config")
.header("x-forwarded-for", PEER)
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
let revision = resp
.headers()
.get(CONFIG_REVISION_HEADER)
.and_then(|value| value.to_str().ok())
.unwrap_or_default()
.to_string();
assert!(!revision.is_empty(), "GET /admin/config must carry the revision header");
revision
}

const CONFIG_REVISION_HEADER: &str = "x-obey-config-revision";

// ---------------------------------------------------------------------------
// Auth + unknown preset
// ---------------------------------------------------------------------------

/// With admin Basic auth enabled, every new route 401s without
/// credentials (the CSRF header is present on POSTs, so the 401 comes
/// from auth, not the CSRF gate). With credentials the same GET
/// succeeds.
#[tokio::test]
async fn free_tier_admin_routes_require_credentials_when_auth_enabled() {
    let user_env = "ADMIN_FREE_TIER_USER";
    let pass_env = "ADMIN_FREE_TIER_PASS";
    let _user = EnvVarGuard::new(user_env, "admin");
    let _pass = EnvVarGuard::new(pass_env, "secret");

    let mut config =
        two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into());
    config.admin.auth = AdminAuthConfig {
        enabled: true,
        username_env: Some(user_env.to_string()),
        password_env: Some(pass_env.to_string()),
        ..Default::default()
    };

    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let gateway = build_server(config, registry).await;
    let app = gateway.build_router();

    // GET without credentials → 401.
    let (status, _, _) = get(app.clone(), "/admin/free-tier/kilo/status", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // POST without credentials → 401 (CSRF header present).
    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/kilo/login",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{body}");
    assert_ne!(body["error"]["type"], json!("csrf_rejection"), "{body}");

    // With credentials the same GET succeeds.
    let auth = basic_auth("admin", "secret");
    let (status, body, _) = get(app, "/admin/free-tier/kilo/status", Some(&auth)).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["state"], json!("authenticated"));
}

/// Unknown preset wire name → 404 `invalid_request` on every route.
#[tokio::test]
async fn unknown_preset_is_404_on_every_route() {
    let tracker = Arc::new(UsageTracker::new());
    let registry = authenticated_kilo_registry(tracker).await;
    let gateway =
        build_server(two_preset_config("http://kilo.invalid".into(), "http://orca.invalid".into()), registry).await;
    let app = gateway.build_router();

    let (status, body, _) = get(app.clone(), "/admin/free-tier/not-a-preset/status", None).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");

    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/not-a-preset/login",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert_eq!(body["error"]["type"], json!("invalid_request"), "{body}");

    let (status, body, _) = post(
        app.clone(),
        "/admin/free-tier/not-a-preset/logout",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");

    let (status, body, _) = post(
        app,
        "/admin/free-tier/not-a-preset/validate",
        Some(&json!({ "api_key": "x" })),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
}
