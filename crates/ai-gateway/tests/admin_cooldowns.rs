//! Admin parity tests for the retry cooldown knobs (F-26) and the
//! reload reset disclosure (F-34), part of `routing-failover-remediation`.
//!
//! All requests go through the full admin router via
//! `tower::ServiceExt::oneshot()` — no live server. The config file is a
//! temp path so PUT persists outside the repo tree.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;

use crate::common;

/// One openai provider + one model group; port 8080 because PUT validation
/// rejects port 0.
fn base_config() -> Config {
let mut config = common::budget_test_config(None, None);
config.server.port = 8080;
config
}

async fn build_app(mut config: Config) -> (axum::Router, std::path::PathBuf) {
common::isolate_databases(&mut config);
let config_dir = tempfile::tempdir().expect("temp config dir").keep();
let config_path = config_dir.join("config.yaml");
let server = GatewayServer::new(config, Some(config_path.clone()))
.await
.unwrap();
(server.build_router(), config_path)
}

async fn send(app: axum::Router, req: Request<Body>) -> (StatusCode, serde_json::Value) {
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
.await
.unwrap();
let json = if bytes.is_empty() {
serde_json::Value::Null
} else {
serde_json::from_slice(&bytes).unwrap()
};
(status, json)
}

async fn get_config(app: axum::Router) -> serde_json::Value {
let (status, json) = send(app, Request::get("/admin/config").body(Body::empty()).unwrap()).await;
assert_eq!(status, StatusCode::OK, "GET /admin/config: {json}");
json
}

async fn put_config(app: axum::Router, body: &serde_json::Value) -> (StatusCode, serde_json::Value) {
send(
app,
        Request::put("/admin/config")
        .header("content-type", "application/json")
        .header("x-requested-with", "XMLHttpRequest")
.body(Body::from(body.to_string()))
.unwrap(),
)
.await
}

/// F-26: both cooldown fields round-trip through GET/PUT /admin/config —
/// GET exposes the configured values, PUT persists them to YAML, and a
/// follow-up GET returns the saved values.
#[tokio::test]
async fn admin_config_round_trips_rate_limit_cooldowns() {
let (app, config_path) = build_app(base_config()).await;

// Defaults are visible on the initial GET.
let mut config = get_config(app.clone()).await;
assert_eq!(config["retry"]["max_rate_limit_cooldown_seconds"], 86400);
assert_eq!(config["retry"]["default_rate_limit_cooldown_seconds"], 30);

// Edit both knobs and save.
config["retry"]["max_rate_limit_cooldown_seconds"] = serde_json::json!(604800);
config["retry"]["default_rate_limit_cooldown_seconds"] = serde_json::json!(45);
let (status, body) = put_config(app.clone(), &config).await;
assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

// Persisted to the YAML file.
let saved: Config =
serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
assert_eq!(saved.retry.max_rate_limit_cooldown_seconds, 604800);
assert_eq!(saved.retry.default_rate_limit_cooldown_seconds, 45);

// And served back by GET.
let config = get_config(app).await;
assert_eq!(config["retry"]["max_rate_limit_cooldown_seconds"], 604800);
assert_eq!(config["retry"]["default_rate_limit_cooldown_seconds"], 45);
}

/// F-29: a custom retry backoff array survives an admin save that does not
/// touch it (the PUT body carries the sequence verbatim, and YAML + GET
/// preserve every element — no derived-parameter regeneration server-side).
#[tokio::test]
async fn admin_config_preserves_custom_backoff_sequence_on_save() {
let mut initial = base_config();
initial.retry.backoff_sequence_seconds = vec![5, 10, 20, 40, 300];
let (app, config_path) = build_app(initial).await;

let mut config = get_config(app.clone()).await;
assert_eq!(
config["retry"]["backoff_sequence_seconds"],
serde_json::json!([5, 10, 20, 40, 300])
);

// "Unrelated" edit: change only an unrelated retry knob, echo the custom
// sequence back untouched.
config["retry"]["max_retries_per_provider"] = serde_json::json!(2);
let (status, body) = put_config(app.clone(), &config).await;
assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

let saved: Config =
serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
assert_eq!(saved.retry.backoff_sequence_seconds, vec![5, 10, 20, 40, 300]);

let config = get_config(app).await;
assert_eq!(
config["retry"]["backoff_sequence_seconds"],
serde_json::json!([5, 10, 20, 40, 300])
);
}

/// F-7: a custom circuit-breaker backoff array survives an admin save that
/// does not touch it — the PUT body carries the sequence verbatim (the UI
/// preserves it via the `derivedFrom` snapshot) and YAML + GET return every
/// element unchanged, with no derived-parameter regeneration server-side.
#[tokio::test]
async fn admin_config_preserves_custom_breaker_backoff_sequence_on_save() {
    let mut initial = base_config();
    initial.circuit_breaker.backoff_sequence_seconds = vec![7, 14, 28, 56, 300];
    let (app, config_path) = build_app(initial).await;

    let mut config = get_config(app.clone()).await;
    assert_eq!(
        config["circuit_breaker"]["backoff_sequence_seconds"],
        serde_json::json!([7, 14, 28, 56, 300])
    );

    // "Unrelated" edit: change only the failure threshold, echo the custom
    // breaker sequence back untouched.
    config["circuit_breaker"]["failure_threshold"] = serde_json::json!(5);
    let (status, body) = put_config(app.clone(), &config).await;
    assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

    let saved: Config =
        serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(
        saved.circuit_breaker.backoff_sequence_seconds,
        vec![7, 14, 28, 56, 300]
    );

    let config = get_config(app).await;
    assert_eq!(
        config["circuit_breaker"]["backoff_sequence_seconds"],
        serde_json::json!([7, 14, 28, 56, 300])
    );
}

/// F-34: the reload endpoint response discloses that applying the config
/// reset runtime state, naming the breaker reset.
#[tokio::test]
async fn reload_response_discloses_runtime_state_reset() {
let config = base_config();
let (app, config_path) = build_app(config.clone()).await;
// reload re-reads the file; write the current config so it validates.
std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();

let (status, body) = send(
app,
    Request::post("/admin/config/reload")
    .header("x-requested-with", "XMLHttpRequest")
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "POST /admin/config/reload: {body}");
assert_eq!(body["status"], "ok");

let reset = &body["runtime_state_reset"];
assert!(
reset.is_object(),
"reload response must carry the runtime_state_reset disclosure: {body}"
);
let message = reset["message"].as_str().unwrap_or_default();
assert!(
message.contains("circuit breakers"),
"disclosure must name the breaker reset: {message}"
);
assert_eq!(reset["circuit_breakers"], true);
assert_eq!(reset["rate_limiters"], true);
assert_eq!(reset["retry_budgets"], true);
assert_eq!(reset["sticky_cache"], true);
}
