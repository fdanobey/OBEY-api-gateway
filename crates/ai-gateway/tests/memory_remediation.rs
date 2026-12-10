//! Persistent-memory remediation integration tests.
//!
//! FEAT-002 (TASK §3.4, §3.11; findings F2, F20, F21): non-destructive memory
//! admin saves through `PATCH /admin/config/memory` (RFC 7386 merge patch
//! with `base_revision`), the `X-Obey-Memory-Revision` guard on the
//! full-config PUT, atomic rejection of restart-required changes
//! (`memory.database_path`) on PUT and on reload-from-disk, and one memory
//! construction path so reload-enabled memory publishes dashboard eviction
//! events exactly once.
//!
//! Every test runs against a temp config file and temp databases
//! (`common::isolate_databases`); no network calls are made.

use std::path::PathBuf;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;

use ai_gateway::config::{AdminAuthConfig, Config};
use ai_gateway::dashboard::{hashed_namespace, MemoryEventType};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::memory::{MemoryConfig, MemoryQdrantConfig};

use crate::common;

const PATTERN: &str = "PROJECT-[0-9]{4}";
const PROMPT: &str = "You are a helpful assistant.";

/// Gateway plus its router, config file and the temp dir holding the
/// memory database and config file. `server` is declared first so its
/// SQLite handles close before the temp dir is removed.
struct Fixture {
    server: GatewayServer,
    app: axum::Router,
    config_path: PathBuf,
    dir: tempfile::TempDir,
}

impl Fixture {
    fn memory_db_path(&self, file: &str) -> String {
        self.dir.path().join(file).to_string_lossy().into_owned()
    }

    fn yaml_bytes(&self) -> Vec<u8> {
        std::fs::read(&self.config_path).expect("config file readable")
    }

    fn saved_config(&self) -> Config {
        serde_yaml::from_slice(&self.yaml_bytes()).expect("saved config parses")
    }

    async fn live_config(&self) -> Config {
        self.server.state.config.read().await.clone()
    }

    fn write_config(&self, config: &Config) {
        std::fs::write(&self.config_path, serde_yaml::to_string(config).unwrap()).unwrap();
    }
}

/// Memory section carrying every field the old memory tab dropped or reset.
fn memory_with_hidden_fields(database_path: String, enabled: bool) -> MemoryConfig {
    MemoryConfig {
        enabled,
        database_path,
        max_memories_per_namespace: 2,
        custom_sensitive_patterns: vec![PATTERN.to_owned()],
        default_prompts: vec![PROMPT.to_owned()],
        ..MemoryConfig::default()
    }
}

fn qdrant_with_hidden_fields() -> MemoryQdrantConfig {
    MemoryQdrantConfig {
        qdrant_url: "http://127.0.0.1:6334".to_owned(),
        embedding_provider: "budget-provider".to_owned(),
        embedding_model: "text-embedding-3-small".to_owned(),
        similarity_threshold: 0.55,
        retrieval_timeout_seconds: 9,
        retrieval_query_max_chars: 777,
        ..MemoryQdrantConfig::default()
    }
}

/// Builds a gateway whose config file exists on disk. `memory` receives the
/// temp dir so it can place the memory database inside it.
async fn gateway(memory: impl FnOnce(&std::path::Path) -> Option<MemoryConfig>) -> Fixture {
    gateway_with(memory, |_| {}).await
}

async fn gateway_with(
    memory: impl FnOnce(&std::path::Path) -> Option<MemoryConfig>,
    customize: impl FnOnce(&mut Config),
) -> Fixture {
    let dir = tempfile::tempdir().expect("temp dir");
    let mut config = common::budget_test_config(None, None);
    // Full-config validation (run by every save path) rejects port 0.
    config.server.port = 8080;
    config.memory = memory(dir.path());
    customize(&mut config);
    common::isolate_databases(&mut config);
    let config_path = dir.path().join("config.yaml");
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let server = GatewayServer::new(config, Some(config_path.clone()))
        .await
        .expect("gateway starts");
    let app = server.build_router();
    Fixture {
        server,
        app,
        config_path,
        dir,
    }
}

async fn send(app: &axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .unwrap();
    let body = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::String(
            String::from_utf8_lossy(&bytes).into_owned(),
        ))
    };
    (status, body)
}

async fn get_config(fixture: &Fixture) -> Value {
    let (status, body) = send(
        &fixture.app,
        Request::get("/admin/config").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body
}

async fn current_revision(fixture: &Fixture) -> String {
    get_config(fixture).await["memory_revision"]
        .as_str()
        .expect("GET /admin/config returns memory_revision")
        .to_owned()
}

async fn patch_memory(fixture: &Fixture, base_revision: &str, changes: Value) -> (StatusCode, Value) {
    send(
        &fixture.app,
        Request::patch("/admin/config/memory")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({"base_revision": base_revision, "changes": changes}).to_string(),
            ))
            .unwrap(),
    )
    .await
}

fn put_config(config: &Config, revision: Option<&str>) -> Request<Body> {
    let mut builder = Request::put("/admin/config").header("content-type", "application/json");
    if let Some(revision) = revision {
        builder = builder.header("X-Obey-Memory-Revision", revision);
    }
    builder
        .body(Body::from(serde_json::to_string(config).unwrap()))
        .unwrap()
}

fn post_reload() -> Request<Body> {
    Request::post("/admin/config/reload")
        .body(Body::empty())
        .unwrap()
}

fn assert_hidden_fields_kept(memory: &MemoryConfig) {
    assert_eq!(memory.custom_sensitive_patterns, vec![PATTERN.to_owned()]);
    assert_eq!(memory.default_prompts, vec![PROMPT.to_owned()]);
    let qdrant = memory.qdrant.as_ref().expect("qdrant section kept");
    assert!((qdrant.similarity_threshold - 0.55).abs() < 1e-6);
    assert_eq!(qdrant.retrieval_timeout_seconds, 9);
    assert_eq!(qdrant.retrieval_query_max_chars, 777);
}

/// Memory disabled so the Qdrant section is configuration only (no client
/// is built and no connection is attempted).
async fn gateway_with_hidden_fields() -> Fixture {
    gateway(|dir| {
        let mut memory =
            memory_with_hidden_fields(dir.join("memory.db").to_string_lossy().into_owned(), false);
        memory.qdrant = Some(qdrant_with_hidden_fields());
        Some(memory)
    })
    .await
}

#[tokio::test]
async fn patch_one_field_keeps_hidden_memory_settings_live_and_on_disk() {
    let fixture = gateway_with_hidden_fields().await;
    let revision = current_revision(&fixture).await;

    let (status, body) = patch_memory(&fixture, &revision, json!({"max_injection_tokens": 0})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["status"], "ok");
    assert_eq!(body["memory"]["max_injection_tokens"], 0);
    assert_ne!(body["memory_revision"], json!(revision));
    assert_eq!(body["memory_revision"], json!(current_revision(&fixture).await));

    let live = fixture.live_config().await.memory.expect("live memory section");
    assert_eq!(live.max_injection_tokens, 0, "zero must round-trip");
    assert_hidden_fields_kept(&live);
    let saved = fixture.saved_config().memory.expect("saved memory section");
    assert_eq!(saved, live, "saved YAML matches the live memory section");
    assert_hidden_fields_kept(&saved);
}

#[tokio::test]
async fn patch_running_memory_applies_to_the_live_system_and_keeps_lists() {
    let fixture = gateway(|dir| {
        Some(memory_with_hidden_fields(
            dir.join("memory.db").to_string_lossy().into_owned(),
            true,
        ))
    })
    .await;
    let system = fixture.server.state.memory_system.read().await.clone().unwrap();
    let revision = current_revision(&fixture).await;

    let (status, body) =
        patch_memory(&fixture, &revision, json!({"max_injection_tokens": 42})).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let running = system.config.read().await.clone();
    assert_eq!(running.max_injection_tokens, 42);
    assert_eq!(running.custom_sensitive_patterns, vec![PATTERN.to_owned()]);
    assert_eq!(running.default_prompts, vec![PROMPT.to_owned()]);
    let saved = fixture.saved_config().memory.unwrap();
    assert_eq!(saved.custom_sensitive_patterns, vec![PATTERN.to_owned()]);
    assert_eq!(saved.default_prompts, vec![PROMPT.to_owned()]);
}

#[tokio::test]
async fn patch_null_resets_to_defaults_and_absent_keys_stay() {
    let fixture = gateway_with_hidden_fields().await;
    let revision = current_revision(&fixture).await;
    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"max_injection_tokens": 7, "qdrant": {"retrieval_query_max_chars": 0}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let revision = body["memory_revision"].as_str().unwrap().to_owned();

    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"max_injection_tokens": null, "qdrant": {"similarity_threshold": null}}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let live = fixture.live_config().await.memory.unwrap();
    assert_eq!(live.max_injection_tokens, MemoryConfig::default().max_injection_tokens);
    let qdrant = live.qdrant.as_ref().unwrap();
    assert!((qdrant.similarity_threshold - MemoryQdrantConfig::default().similarity_threshold).abs() < 1e-6);
    // Absent keys are untouched, including the explicit zero set above.
    assert_eq!(qdrant.retrieval_query_max_chars, 0);
    assert_eq!(qdrant.retrieval_timeout_seconds, 9);
    assert_eq!(live.custom_sensitive_patterns, vec![PATTERN.to_owned()]);

    let revision = body["memory_revision"].as_str().unwrap().to_owned();
    let (status, body) = patch_memory(&fixture, &revision, json!({"qdrant": null})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let live = fixture.live_config().await.memory.unwrap();
    assert!(live.qdrant.is_none(), "null removes the qdrant section");
    assert_eq!(live.default_prompts, vec![PROMPT.to_owned()]);
    assert!(fixture.saved_config().memory.unwrap().qdrant.is_none());
}

#[tokio::test]
async fn patch_rejects_unknown_keys_and_malformed_bodies() {
    let fixture = gateway_with_hidden_fields().await;
    let before = fixture.yaml_bytes();
    let revision = current_revision(&fixture).await;

    for changes in [json!({"surprise": true}), json!({"qdrant": {"bogus": 1}})] {
        let (status, body) = patch_memory(&fixture, &revision, changes).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert!(
            body["error"]["message"].as_str().unwrap().contains("unknown field"),
            "{body}"
        );
    }
    let (status, body) = patch_memory(&fixture, &revision, json!([1, 2])).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let (status, body) = send(
        &fixture.app,
        Request::patch("/admin/config/memory")
            .header("content-type", "application/json")
            .body(Body::from(json!({"changes": {}}).to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(fixture.yaml_bytes(), before);
}

#[tokio::test]
async fn patch_invalid_value_changes_neither_file_nor_live_config() {
    let fixture = gateway_with_hidden_fields().await;
    let before_bytes = fixture.yaml_bytes();
    let before_live = fixture.live_config().await;
    let revision = current_revision(&fixture).await;

    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"max_injection_tokens": 1_000_000, "show_feedback": false}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let details = body["error"]["details"].to_string();
    assert!(details.contains("memory.max_injection_tokens"), "{body}");
    assert_eq!(fixture.yaml_bytes(), before_bytes);
    assert_eq!(fixture.live_config().await, before_live);
    assert_eq!(current_revision(&fixture).await, revision);
}

#[tokio::test]
async fn patch_with_stale_base_revision_conflicts_and_keeps_first_change() {
    let fixture = gateway_with_hidden_fields().await;
    let stale = current_revision(&fixture).await;

    let (status, first) = patch_memory(&fixture, &stale, json!({"max_injection_tokens": 11})).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    let (status, body) = patch_memory(&fixture, &stale, json!({"max_injection_tokens": 22})).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "revision_conflict");
    assert_eq!(body["error"]["current_revision"], first["memory_revision"]);
    assert_eq!(fixture.live_config().await.memory.unwrap().max_injection_tokens, 11);
    assert_eq!(fixture.saved_config().memory.unwrap().max_injection_tokens, 11);
}

#[tokio::test]
async fn put_with_stale_memory_revision_conflicts_only_when_memory_changes() {
    let fixture = gateway_with_hidden_fields().await;
    let stale = current_revision(&fixture).await;
    let (status, body) = patch_memory(&fixture, &stale, json!({"max_injection_tokens": 11})).await;
    assert_eq!(status, StatusCode::OK, "{body}");

    // A full save built from the stale read would undo the PATCH.
    let mut stale_write = fixture.live_config().await;
    stale_write.memory.as_mut().unwrap().max_injection_tokens = 500;
    let (status, body) = send(&fixture.app, put_config(&stale_write, Some(&stale))).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "revision_conflict");
    assert_eq!(fixture.live_config().await.memory.unwrap().max_injection_tokens, 11);

    // The same stale header with an unchanged memory section is accepted.
    let mut other_section = fixture.live_config().await;
    other_section.server.request_timeout_seconds = 45;
    let (status, body) = send(&fixture.app, put_config(&other_section, Some(&stale))).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["memory_revision"], json!(current_revision(&fixture).await));
    let live = fixture.live_config().await;
    assert_eq!(live.server.request_timeout_seconds, 45);
    assert_eq!(live.memory.unwrap().max_injection_tokens, 11);
}

async fn running_memory_fixture() -> Fixture {
    gateway(|dir| {
        Some(memory_with_hidden_fields(
            dir.join("memory.db").to_string_lossy().into_owned(),
            true,
        ))
    })
    .await
}

#[tokio::test]
async fn put_database_path_change_is_rejected_before_any_write() {
    let fixture = running_memory_fixture().await;
    let system = fixture.server.state.memory_system.read().await.clone().unwrap();
    let before_bytes = fixture.yaml_bytes();
    let before_live = fixture.live_config().await;

    let mut attempted = before_live.clone();
    let memory = attempted.memory.as_mut().unwrap();
    memory.database_path = fixture.memory_db_path("moved.db");
    memory.max_injection_tokens = 99;
    let (status, body) = send(&fixture.app, put_config(&attempted, None)).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "restart_required");
    assert_eq!(body["error"]["field"], "memory.database_path");

    assert_eq!(fixture.yaml_bytes(), before_bytes, "YAML must stay byte-identical");
    assert_eq!(fixture.live_config().await, before_live);
    assert_eq!(system.config.read().await.max_injection_tokens, 500);
    let current = fixture.server.state.memory_system.read().await.clone().unwrap();
    assert!(std::sync::Arc::ptr_eq(&system, &current));

    // The PATCH path applies the same rule.
    let revision = current_revision(&fixture).await;
    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"database_path": fixture.memory_db_path("moved.db")}),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["field"], "memory.database_path");
    assert_eq!(fixture.yaml_bytes(), before_bytes);
}

#[tokio::test]
async fn reload_with_database_path_change_is_rejected_and_reported() {
    let fixture = running_memory_fixture().await;
    let before_live = fixture.live_config().await;

    let mut edited = before_live.clone();
    let memory = edited.memory.as_mut().unwrap();
    memory.database_path = fixture.memory_db_path("moved.db");
    memory.max_injection_tokens = 99;
    fixture.write_config(&edited);

    let (status, body) = send(&fixture.app, post_reload()).await;
    assert_eq!(status, StatusCode::CONFLICT, "{body}");
    assert_eq!(body["error"]["type"], "restart_required");
    assert_eq!(body["error"]["field"], "memory.database_path");
    assert_eq!(fixture.live_config().await, before_live);
    let reported = get_config(&fixture).await;
    let error = reported["memory_reload_error"].as_str().expect("memory_reload_error shown");
    assert!(error.contains("memory.database_path"), "{error}");
    assert_eq!(reported["memory"]["max_injection_tokens"], 500, "GET shows the active config");

    // Restoring the file and reloading clears the rejection.
    fixture.write_config(&before_live);
    let (status, body) = send(&fixture.app, post_reload()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(get_config(&fixture).await.get("memory_reload_error").is_none());
}

/// Creates `count` distinct entries in one namespace through the admin API.
async fn admin_create_entries(fixture: &Fixture, namespace: &str, count: usize) {
    for index in 0..count {
        let (status, body) = send(
            &fixture.app,
            Request::post("/admin/memory/entries")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "namespace": namespace,
                        "content": format!("Remediation capacity fact number {index}"),
                        "memory_type": "fact"
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
    }
}

fn eviction_events(fixture: &Fixture, namespace: &str) -> Vec<u32> {
    let hashed = hashed_namespace(namespace);
    fixture
        .server
        .state
        .memory_events
        .subscribe()
        .replay
        .into_iter()
        .filter(|event| event.event_type == MemoryEventType::Eviction && event.namespace == hashed)
        .map(|event| event.count)
        .collect()
}

fn disabled_memory_fixture_config(dir: &std::path::Path) -> Option<MemoryConfig> {
    Some(memory_with_hidden_fields(
        dir.join("memory.db").to_string_lossy().into_owned(),
        false,
    ))
}

async fn reload_with_memory_enabled(fixture: &Fixture, enabled: bool) {
    let mut config = fixture.live_config().await;
    config.memory.as_mut().unwrap().enabled = enabled;
    fixture.write_config(&config);
    let (status, body) = send(&fixture.app, post_reload()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn reload_enabled_memory_publishes_capacity_evictions() {
    let fixture = gateway(disabled_memory_fixture_config).await;
    assert!(fixture.server.state.memory_system.read().await.is_none());

    reload_with_memory_enabled(&fixture, true).await;
    assert!(fixture.server.state.memory_system.read().await.is_some());

    // Capacity 2: the third create evicts one entry.
    admin_create_entries(&fixture, "user::evict", 3).await;
    assert_eq!(eviction_events(&fixture, "user::evict"), vec![1]);
}

#[tokio::test]
async fn repeated_enable_disable_reloads_publish_each_eviction_once() {
    let fixture = gateway(disabled_memory_fixture_config).await;
    reload_with_memory_enabled(&fixture, true).await;
    let first = std::sync::Arc::downgrade(
        fixture.server.state.memory_system.read().await.as_ref().unwrap(),
    );
    reload_with_memory_enabled(&fixture, false).await;
    assert!(
        fixture.server.state.memory_system.read().await.is_none(),
        "disabling memory drops the running system"
    );
    // Nothing keeps the disabled system alive, so its decay scheduler is
    // cancelled by Drop instead of running next to the next one.
    assert!(first.upgrade().is_none(), "disabled memory system must be released");
    reload_with_memory_enabled(&fixture, true).await;
    reload_with_memory_enabled(&fixture, true).await;

    admin_create_entries(&fixture, "user::repeat", 4).await;
    assert_eq!(eviction_events(&fixture, "user::repeat"), vec![1, 1]);
}

#[tokio::test]
async fn patch_memory_config_requires_admin_auth() {
    let user_env = "MEMORY_REMEDIATION_ADMIN_TEST_USER";
    let pass_env = "MEMORY_REMEDIATION_ADMIN_TEST_PASS";
    std::env::set_var(user_env, "admin-user");
    std::env::set_var(pass_env, "admin-pass");
    let fixture = gateway_with(disabled_memory_fixture_config, |config| {
        config.admin.auth = AdminAuthConfig {
            enabled: true,
            username_env: Some(user_env.to_string()),
            password_env: Some(pass_env.to_string()),
            allow_unauthenticated_non_loopback: false,
        };
    })
    .await;
    let before = fixture.yaml_bytes();
    let (status, _) = patch_memory(&fixture, "any", json!({"max_injection_tokens": 1})).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(fixture.yaml_bytes(), before);
    std::env::remove_var(user_env);
    std::env::remove_var(pass_env);
}
