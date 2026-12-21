use std::fs;
use std::path::{Path, PathBuf};

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::memory::MemoryConfig;
use axum::body::{to_bytes, Body};
use axum::http::{header, Method, Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use crate::common;

const REVISION: &str = "x-obey-config-revision";
const CONFIG: &str = "/admin/config";
const RELOAD: &str = "/admin/config/reload";

struct ConfigApp {
    router: axum::Router,
    path: PathBuf,
    peer: &'static str,
    _dir: tempfile::TempDir,
}

impl ConfigApp {
    async fn new(mut config: Config, peer: &'static str) -> Self {
        common::isolate_databases(&mut config);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let server = GatewayServer::new(config.clone(), Some(path.clone()))
            .await
            .unwrap();
        write_config(&path, &config);
        Self {
            router: server.build_router(),
            path,
            peer,
            _dir: dir,
        }
    }

    async fn request(
        &self,
        method: Method,
        uri: &str,
        body: Option<&Value>,
        revision: Option<&str>,
    ) -> (StatusCode, Option<String>, Value) {
        let mut request = Request::builder()
            .method(method.clone())
            .uri(uri)
            .header("x-forwarded-for", self.peer);
        if method != Method::GET {
            request = request.header("x-requested-with", "XMLHttpRequest");
        }
        if let Some(revision) = revision {
            request = request.header(REVISION, revision);
        }
        let body = match body {
            Some(body) => {
                request = request.header(header::CONTENT_TYPE, "application/json");
                Body::from(body.to_string())
            }
            None => Body::empty(),
        };
        let response = self.router.clone().oneshot(request.body(body).unwrap()).await.unwrap();
        let status = response.status();
        let revision = response.headers().get(REVISION).map(|value| value.to_str().unwrap().to_owned());
        let bytes = to_bytes(response.into_body(), 4 * 1024 * 1024).await.unwrap();
        let body = serde_json::from_slice(&bytes).unwrap_or_else(|err| {
            panic!("{method} {uri} returned {status} with invalid JSON ({err}): {}", String::from_utf8_lossy(&bytes));
        });
        (status, revision, body)
    }

    async fn get(&self) -> (String, Value) {
        let (status, revision, body) = self.request(Method::GET, CONFIG, None, None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let revision = revision.expect("GET /admin/config omitted the revision header");
        assert!(!revision.is_empty());
        (revision, body)
    }

    fn saved_config(&self) -> Config {
        serde_yaml::from_str(&fs::read_to_string(&self.path).unwrap()).unwrap()
    }
}

fn base_config() -> Config {
    let mut config = common::budget_test_config(None, None);
    config.server.port = 8080;
    config
}

fn write_config(path: &Path, config: &Config) {
    fs::write(path, serde_yaml::to_string(config).unwrap()).unwrap();
}

fn assert_revision_conflict(status: StatusCode, body: &Value, current: &str) {
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "revision_conflict", "{body}");
    assert_eq!(body["error"]["current_revision"], current, "{body}");
}

#[tokio::test]
async fn put_with_tool_compression_section_persists_through_get() {
    let app = ConfigApp::new(base_config(), "203.0.113.10").await;
    let (_, mut candidate) = app.get().await;
    let settings = &mut candidate["tool_compression"];
    settings["enabled"] = json!(true);
    settings["progressive_disclosure"] = json!(true);
    settings["disclosure_max_tools"] = json!(7);

    let (status, _, applied) = app.request(Method::PUT, CONFIG, Some(&candidate), None).await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    assert!(applied.get("partial_apply").is_none(), "{applied}");

    let (_, fetched) = app.get().await;
    let saved = serde_json::to_value(app.saved_config()).unwrap();
    for config in [fetched, saved] {
        assert_eq!(config["tool_compression"]["enabled"], true);
        assert_eq!(config["tool_compression"]["progressive_disclosure"], true);
        assert_eq!(config["tool_compression"]["disclosure_max_tools"], 7);
    }
}

#[tokio::test]
async fn put_of_fetched_config_preserves_advanced_fields() {
    let mut config = base_config();
    config.logging.level = "debug".to_owned();
    config.cors.allow_credentials = true;
    config.loop_detection.ema_alpha = 0.25;
    config.providers[0]
        .custom_headers
        .insert("X-Test-Header".to_owned(), "${ROUNDTRIP_TEST_ENV}".to_owned());
    let app = ConfigApp::new(config, "203.0.113.11").await;
    let (_, seeded) = app.get().await;

    let (status, _, applied) = app.request(Method::PUT, CONFIG, Some(&seeded), None).await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    assert!(applied.get("partial_apply").is_none(), "{applied}");

    let (_, fetched) = app.get().await;
    let saved = serde_json::to_value(app.saved_config()).unwrap();
    for config in [fetched, saved] {
        assert_eq!(config["logging"]["level"], "debug");
        assert_eq!(config["cors"]["allow_credentials"], true);
        assert_eq!(config["loop_detection"]["ema_alpha"].as_f64(), Some(0.25));
        assert_eq!(
            config["providers"][0]["custom_headers"]["X-Test-Header"],
            "${ROUNDTRIP_TEST_ENV}"
        );
    }
}

#[tokio::test]
async fn pre_publish_apply_rejection_restores_file_and_discloses_rollback() {
    let app = ConfigApp::new(base_config(), "203.0.113.12").await;
    let prior_bytes = fs::read(&app.path).unwrap();
    let blocker = app.path.with_file_name("not-a-directory");
    fs::write(&blocker, b"blocks the memory database parent path").unwrap();
    let (revision, mut candidate) = app.get().await;
    candidate["memory"] = serde_json::to_value(MemoryConfig {
        enabled: true,
        database_path: blocker.join("memory.db").to_string_lossy().into_owned(),
        ..Default::default()
    }).unwrap();

    let (status, _, body) = app.request(Method::PUT, CONFIG, Some(&candidate), None).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "apply_rejected", "{body}");
    assert_eq!(body["error"]["rejection_type"], "invalid_configuration", "{body}");
    assert_eq!(body["error"]["field"], "memory", "{body}");
    assert_eq!(body["error"]["rolled_back"], true, "{body}");
    assert!(body.get("partial_apply").is_none(), "{body}");
    assert_eq!(fs::read(&app.path).unwrap(), prior_bytes);

    // The revision legitimately moves: the rejected apply records the memory
    // rejection in memory_reload_error, which GET /admin/config serves.
    let (live_revision, live) = app.get().await;
    assert_ne!(live_revision, revision);
    assert!(live["memory"].is_null());
    assert!(live["memory_reload_error"].as_str().is_some_and(|e| !e.is_empty()), "{live}");
    let (stable_revision, _) = app.get().await;
    assert_eq!(stable_revision, live_revision);
}

// The runtime precheck rejects invalid memory settings before publishing.
// The lib test atomic_apply_post_publish_memory_failure_returns_partial_apply
// exercises the post-publish failure envelope directly.

#[tokio::test]
async fn stale_config_revision_put_conflicts_and_current_revision_applies() {
    let app = ConfigApp::new(base_config(), "203.0.113.13").await;
    let prior_bytes = fs::read(&app.path).unwrap();
    let (revision, mut candidate) = app.get().await;
    let prior_timeout = candidate["server"]["request_timeout_seconds"].clone();
    candidate["server"]["request_timeout_seconds"] = json!(45);

    let (status, _, conflict) = app.request(Method::PUT, CONFIG, Some(&candidate), Some("stale")).await;
    assert_revision_conflict(status, &conflict, &revision);
    assert_eq!(fs::read(&app.path).unwrap(), prior_bytes);
    let (still_current, unchanged) = app.get().await;
    assert_eq!(still_current, revision);
    assert_eq!(unchanged["server"]["request_timeout_seconds"], prior_timeout);

    let (status, _, applied) = app.request(Method::PUT, CONFIG, Some(&candidate), Some(&revision)).await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    let (updated_revision, after) = app.get().await;
    assert_eq!(after["server"]["request_timeout_seconds"], 45);
    assert_ne!(updated_revision, revision);
}

#[tokio::test]
async fn reload_with_superseded_revision_conflicts_and_keeps_live_config() {
    let app = ConfigApp::new(base_config(), "203.0.113.14").await;
    let (old_revision, mut candidate) = app.get().await;
    candidate["server"]["request_timeout_seconds"] = json!(45);
    let (status, _, applied) = app.request(Method::PUT, CONFIG, Some(&candidate), Some(&old_revision)).await;
    assert_eq!(status, StatusCode::OK, "{applied}");
    let (current_revision, _) = app.get().await;
    assert_ne!(current_revision, old_revision);

    let mut edited = app.saved_config();
    edited.server.request_timeout_seconds = 77;
    write_config(&app.path, &edited);

    let (status, _, conflict) = app.request(Method::POST, RELOAD, None, Some(&old_revision)).await;
    assert_revision_conflict(status, &conflict, &current_revision);
    let (still_current, live) = app.get().await;
    assert_eq!(still_current, current_revision);
    assert_eq!(live["server"]["request_timeout_seconds"], 45);

    let (status, _, reloaded) = app.request(Method::POST, RELOAD, None, Some(&current_revision)).await;
    assert_eq!(status, StatusCode::OK, "{reloaded}");
    let (_, live) = app.get().await;
    assert_eq!(live["server"]["request_timeout_seconds"], 77);
}
