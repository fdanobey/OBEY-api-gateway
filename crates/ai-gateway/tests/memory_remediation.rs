//! Persistent-memory remediation integration tests.
//!
//! FEAT-009 (TASK §3.8, §7 F5/F22): `/v1/responses` (buffered, streamed,
//! structured input items, `previous_response_id`) injects recalled memory
//! before its pre-call guardrail and extracts only new input; the Anthropic
//! and Gemini front doors extract like Chat Completions and the Gemini
//! native passthrough body carries the recalled block; memory feedback is
//! off by default and, when enabled, never touches structured-output or
//! tool-call turns, precedes the SSE finish chunk and is absent from
//! pass-through relays.
//!
//! FEAT-006 (TASK §3.9; finding F9): without Qdrant the lexical retrieval
//! query is the newest user text within `memory.retrieval_query_max_chars`;
//! older turns beyond the budget and system prompts never select memories.
//!
//! FEAT-005 (TASK §3.5, §3.7; findings F3, F6): only the current turn is
//! extracted, so deleted, edited and merged memories are not recreated by
//! later turns; automatic extraction goes through the router and a bounded
//! queue, and its failures never change the client response.
//!
//! FEAT-004 (TASK §3.6; findings F4, F12): two virtual keys never see each
//! other's memories in upstream request bodies, anonymous callers get no
//! memory unless `memory.anonymous_access: shared`, and
//! `X-Obey-Memory-Project` separates the projects of one key.
//!
//! FEAT-003 (TASK §3.1–§3.3; finding F1): built-in detection, a configured
//! `custom_http` PII provider on wiremock selected through
//! `memory.pii_provider`, fail-closed/fail-open policy, reload without
//! restart, config validation, and every memory write path leaving SQLite,
//! FTS, the vector tier and logs free of rejected content.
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
//! (`common::isolate_databases`); network calls go only to loopback
//! wiremock servers.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use uuid::Uuid;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{AdminAuthConfig, Config, StreamingConfig};
use ai_gateway::dashboard::{hashed_namespace, MemoryEventType};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::guardrail::config::{
    FailurePolicy, GuardrailConfig, GuardrailProviderConfig, GuardrailProviderType,
    ProviderSettings,
};
use ai_gateway::config::EnforcementMode;
use ai_gateway::memory::{
    explicit_project_context, AdminCreateError, AnonymousMemoryAccess, ContextType,
    EnqueueOutcome, ExtractionMessage, ExtractionPolicy, ExtractionRole, MemoryConfig,
    MemoryEntry, MemoryError, MemoryExtractionProvider, MemoryExtractionProviderError,
    MemoryExtractionProviderRequest, MemoryQdrantConfig, MemorySystem, MemoryType,
    MemoryVectorTier, NamespaceGenerations, PiiProviderFailureMode, ResolvedNamespace,
    StructuredMemoryCandidate, VectorMatch,
};
use ai_gateway::virtual_keys::models::{CreateKeyParams, CreateKeyResponse};

use crate::common;
use crate::common::EnvVarGuard;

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
        // CSRF middleware (Req 2): state-changing admin requests need the
        // custom header or they 403 `csrf_rejection`.
        .header("X-Requested-With", "XMLHttpRequest")
        .body(Body::from(
            json!({"base_revision": base_revision, "changes": changes}).to_string(),
        ))
        .unwrap(),
    )
    .await
}

fn put_config(config: &Config, revision: Option<&str>) -> Request<Body> {
    let mut builder = Request::put("/admin/config")
        .header("content-type", "application/json")
        .header("X-Requested-With", "XMLHttpRequest");
    if let Some(revision) = revision {
        builder = builder.header("X-Obey-Memory-Revision", revision);
    }
    builder
        .body(Body::from(serde_json::to_string(config).unwrap()))
        .unwrap()
}

fn post_reload() -> Request<Body> {
    Request::post("/admin/config/reload")
        .header("X-Requested-With", "XMLHttpRequest")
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
        .header("X-Requested-With", "XMLHttpRequest")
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
            .header("X-Requested-With", "XMLHttpRequest")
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
// Unique env-var names per test binary: env is process-global, so
// parallel tests never collide on these keys. The guards restore the
// prior value (or remove the var) on every exit path, including a
// failed assertion mid-test.
let _user = EnvVarGuard::new(user_env, "admin-user");
let _pass = EnvVarGuard::new(pass_env, "admin-pass");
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
}

// ---------------------------------------------------------------------------
// FEAT-003: sensitive-content protection (F1)
// ---------------------------------------------------------------------------

const PII_PROVIDER: &str = "memory-pii";
/// Flagged by the mock provider but by no built-in detector.
const PROVIDER_ONLY_PII: &str = "The escalation contact is Jordan Placeholder in accounting";
const CLEAN_NOTE: &str = "The quartzbeacon release ships on Tuesday evening";

/// `custom_http` guardrail provider at `{server_uri}/scan`; eligible for
/// memory only by explicit name (no pipeline uses it).
fn pii_guardrails(server_uri: &str, timeout_seconds: u64) -> GuardrailConfig {
    GuardrailConfig {
        providers: vec![GuardrailProviderConfig {
            name: PII_PROVIDER.to_owned(),
            provider_type: GuardrailProviderType::CustomHttp,
            failure_policy: FailurePolicy::FailClose,
            timeout_seconds,
            settings: ProviderSettings {
                url: Some(format!("{server_uri}/scan")),
                ..Default::default()
            },
        }],
        ..GuardrailConfig::default()
    }
}

/// The wiremock servers listen on plain-HTTP loopback.
fn allow_loopback_http(config: &mut Config) {
    config.security.outbound_fetch.caller.allow_private_hosts = true;
    config.security.outbound_fetch.caller.allow_http = true;
}

/// Wire format of `tests/guardrail_custom_http.rs`.
fn pii_flagged() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "findings": [{ "entity_label": "PERSON", "start": 0, "end": 6, "score": 0.9 }]
    }))
}

fn pii_clear() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({ "findings": [] }))
}

fn pii_outage() -> ResponseTemplate {
    ResponseTemplate::new(500).set_body_string("pii backend down")
}

async fn pii_server(response: ResponseTemplate) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/scan"))
        .respond_with(response)
        .mount(&server)
        .await;
    server
}

async fn pii_calls(server: &MockServer) -> usize {
    server.received_requests().await.unwrap().len()
}

fn running_memory(dir: &std::path::Path) -> MemoryConfig {
    MemoryConfig {
        enabled: true,
        database_path: dir.join("memory.db").to_string_lossy().into_owned(),
        ..MemoryConfig::default()
    }
}

/// Running memory that names the wiremock provider; `upstream` (when
/// given) serves the chat completions of `budget-group`.
async fn pii_gateway(
    server: &MockServer,
    policy: PiiProviderFailureMode,
    timeout_seconds: u64,
    upstream: Option<&MockServer>,
) -> Fixture {
    let server_uri = server.uri();
    let upstream_uri = upstream.map(MockServer::uri);
    gateway_with(
        |dir| {
            Some(MemoryConfig {
                pii_provider: Some(PII_PROVIDER.to_owned()),
                pii_provider_failure_policy: policy,
                // The chat request of these tests carries no virtual key;
                // shared anonymous access (explicit opt-in) keeps it on the
                // memory write path.
                anonymous_access: AnonymousMemoryAccess::Shared,
                ..running_memory(dir)
            })
        },
        move |config| {
            config.guardrails = Some(pii_guardrails(&server_uri, timeout_seconds));
            allow_loopback_http(config);
            if let Some(upstream_uri) = upstream_uri {
                config.providers[0].base_url = Some(upstream_uri);
            }
        },
    )
    .await
}

async fn admin_create(fixture: &Fixture, content: &str) -> (StatusCode, Value) {
    send(
        &fixture.app,
        Request::post("/admin/memory/entries")
        .header("content-type", "application/json")
        .header("X-Requested-With", "XMLHttpRequest")
        .body(Body::from(
                json!({"namespace": "user::pii", "content": content, "memory_type": "fact"})
                    .to_string(),
            ))
            .unwrap(),
    )
    .await
}

fn memory_rows(database_path: &str) -> i64 {
    let connection = rusqlite::Connection::open(database_path).unwrap();
    connection
        .query_row("SELECT count(*) FROM memories", [], |row| row.get(0))
        .unwrap()
}

/// FTS index hits for one token (reads the index, not the content table).
fn fts_matches(database_path: &str, token: &str) -> i64 {
    let connection = rusqlite::Connection::open(database_path).unwrap();
    connection
        .query_row(
            "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH ?1",
            [token],
            |row| row.get(0),
        )
        .unwrap()
}

async fn memory_metrics(fixture: &Fixture) -> String {
    let system = fixture.server.state.memory_system.read().await.clone().unwrap();
    system.metrics.gather()
}

#[tokio::test]
async fn configured_pii_provider_is_invoked_and_its_findings_reject_admin_writes() {
    let server = pii_server(pii_flagged()).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 2, None).await;

    let (status, body) = admin_create(&fixture, PROVIDER_ONLY_PII).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "sensitive_content");
    assert_eq!(pii_calls(&server).await, 1, "one provider call per write");

    // Built-in detection rejects a synthetic email before the provider is
    // asked, so already-detected values are not sent out.
    let (status, body) =
        admin_create(&fixture, "Reach the release team at jordan.placeholder@example.com today").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "sensitive_content");
    assert_eq!(pii_calls(&server).await, 1);
    assert_eq!(memory_rows(&fixture.memory_db_path("memory.db")), 0);
}

#[tokio::test]
async fn pii_provider_outage_fails_closed_without_storing() {
    let server = pii_server(pii_outage()).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 2, None).await;

    let (status, body) = admin_create(&fixture, CLEAN_NOTE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(!body.to_string().contains("quartzbeacon"), "{body}");
    assert_eq!(pii_calls(&server).await, 1);
    let database = fixture.memory_db_path("memory.db");
    assert_eq!(memory_rows(&database), 0);
    assert_eq!(fts_matches(&database, "quartzbeacon"), 0);
    assert!(memory_metrics(&fixture)
        .await
        .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_closed\"} 1\n"));
}

#[tokio::test]
async fn pii_provider_malformed_response_fails_closed_without_storing() {
    let server = pii_server(ResponseTemplate::new(200).set_body_string("not json")).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 2, None).await;

    let (status, body) = admin_create(&fixture, CLEAN_NOTE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert!(body.to_string().contains("MalformedResponse"), "{body}");
    let database = fixture.memory_db_path("memory.db");
    assert_eq!(memory_rows(&database), 0);
    assert_eq!(fts_matches(&database, "quartzbeacon"), 0);
}

#[tokio::test]
async fn pii_provider_timeout_fails_closed_without_storing() {
    let server = pii_server(pii_clear().set_delay(std::time::Duration::from_secs(5))).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 1, None).await;

    let (status, body) = admin_create(&fixture, CLEAN_NOTE).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
    assert_eq!(memory_rows(&fixture.memory_db_path("memory.db")), 0);
}

#[tokio::test]
async fn chat_succeeds_while_a_provider_outage_skips_explicit_memory() {
    let server = pii_server(pii_outage()).await;
    let upstream = MockServer::start().await;
    common::mount_ok_mock(&upstream, 1).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 2, Some(&upstream)).await;

    let (status, body) = send(
        &fixture.app,
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "model": "budget-group",
                    "messages": [{"role": "user", "content": format!("Remember this: {CLEAN_NOTE}.")}]
                })
                .to_string(),
            ))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(pii_calls(&server).await, 1, "the explicit trigger was inspected");
    assert_eq!(memory_rows(&fixture.memory_db_path("memory.db")), 0);
    assert!(memory_metrics(&fixture)
        .await
        .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_closed\"} 1\n"));
}

#[tokio::test]
async fn fail_open_stores_when_the_provider_is_down() {
    let server = pii_server(pii_outage()).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailOpen, 2, None).await;

    let (status, body) = admin_create(&fixture, CLEAN_NOTE).await;
    assert_eq!(status, StatusCode::CREATED, "{body}");
    assert_eq!(memory_rows(&fixture.memory_db_path("memory.db")), 1);
    assert!(memory_metrics(&fixture)
        .await
        .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_open\"} 1\n"));
    // Built-in detection still applies under fail_open.
    let (status, _) = admin_create(&fixture, "Card 4111 1111 1111 1111 pays the vendor").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn patch_adding_a_custom_pattern_rejects_the_next_write_without_restart() {
    let fixture = gateway(|dir| Some(running_memory(dir))).await;
    let system = fixture.server.state.memory_system.read().await.clone().unwrap();

    let (status, body) = admin_create(&fixture, "Ticket ZETA-4242 tracks the rollout plan").await;
    assert_eq!(status, StatusCode::CREATED, "{body}");

    let revision = current_revision(&fixture).await;
    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"custom_sensitive_patterns": ["ZETA-[0-9]{4}"]}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    let (status, body) = admin_create(&fixture, "Ticket ZETA-9999 tracks the second rollout").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "sensitive_content");
    let current = fixture.server.state.memory_system.read().await.clone().unwrap();
    assert!(std::sync::Arc::ptr_eq(&system, &current), "no restart or rebuild");
}

#[tokio::test]
async fn reload_switches_the_pii_provider_without_restart() {
    let flagging = pii_server(pii_flagged()).await;
    let clearing = pii_server(pii_clear()).await;
    let flagging_uri = flagging.uri();
    let fixture = gateway_with(
        |dir| Some(running_memory(dir)),
        move |config| {
            config.guardrails = Some(pii_guardrails(&flagging_uri, 2));
            allow_loopback_http(config);
        },
    )
    .await;
    let system = fixture.server.state.memory_system.read().await.clone().unwrap();

    // custom_http is never auto-selected.
    let (status, _) = admin_create(&fixture, PROVIDER_ONLY_PII).await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(pii_calls(&flagging).await, 0);

    let revision = current_revision(&fixture).await;
    let (status, body) =
        patch_memory(&fixture, &revision, json!({"pii_provider": PII_PROVIDER})).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, _) = admin_create(&fixture, "The second escalation contact is Avery Sample").await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(pii_calls(&flagging).await, 1);

    // A reload that changes only `guardrails` re-binds memory as well.
    let mut config = fixture.live_config().await;
    config.guardrails = Some(pii_guardrails(&clearing.uri(), 2));
    fixture.write_config(&config);
    let (status, body) = send(&fixture.app, post_reload()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let (status, _) = admin_create(&fixture, "The third escalation contact is Riley Example").await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(pii_calls(&clearing).await, 1);
    assert_eq!(pii_calls(&flagging).await, 1);
    let current = fixture.server.state.memory_system.read().await.clone().unwrap();
    assert!(std::sync::Arc::ptr_eq(&system, &current), "no restart or rebuild");
}

#[tokio::test]
async fn invalid_patterns_and_provider_references_are_rejected_by_field() {
    let fixture = gateway(|dir| Some(running_memory(dir))).await;
    let before = fixture.yaml_bytes();

    let mut attempted = fixture.live_config().await;
    attempted.memory.as_mut().unwrap().custom_sensitive_patterns = vec!["(?<hunter2".to_owned()];
    let (status, body) = send(&fixture.app, put_config(&attempted, None)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let text = body.to_string();
    assert!(text.contains("memory.custom_sensitive_patterns[0]"), "{text}");
    assert!(!text.contains("hunter2"), "{text}");

    let revision = current_revision(&fixture).await;
    let (status, body) = patch_memory(
        &fixture,
        &revision,
        json!({"custom_sensitive_patterns": ["ok", "(?<hunter2"]}),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    let text = body.to_string();
    assert!(text.contains("memory.custom_sensitive_patterns[1]"), "{text}");
    assert!(!text.contains("hunter2"), "{text}");

    let (status, body) =
        patch_memory(&fixture, &revision, json!({"pii_provider": "missing-provider"})).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert!(body.to_string().contains("memory.pii_provider"), "{body}");

    assert_eq!(fixture.yaml_bytes(), before, "rejected updates never reach the file");
}

#[tokio::test]
async fn stats_expose_the_active_protection_without_endpoints() {
    let server = pii_server(pii_clear()).await;
    let fixture = pii_gateway(&server, PiiProviderFailureMode::FailClosed, 2, None).await;

    let (status, stats) = send(
        &fixture.app,
        Request::get("/admin/memory/stats").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{stats}");
    let protection = &stats["sensitive_protection"];
    assert_eq!(protection["selection_status"], "explicit");
    assert_eq!(protection["pii_provider"]["name"], PII_PROVIDER);
    assert_eq!(protection["pii_provider"]["type"], "custom_http");
    assert_eq!(protection["pii_provider"]["timeout_seconds"], 2);
    assert_eq!(protection["failure_policy"], "fail_closed");
    assert_eq!(protection["allow_sensitive_storage"], false);
    let address = server.address().to_string();
    assert!(!stats.to_string().contains(&address), "provider endpoint is not exposed");
}

// --- Write paths: rejected content reaches no store, index, tier or log ---

/// Sensitive by built-in detection (email); `marker` finds it in FTS/logs.
fn sensitive_text(marker: &str) -> String {
    format!("Remember this: {marker} contact is jordan.placeholder@example.com for access")
}

struct RecordingTier {
    events: Mutex<Vec<String>>,
}

#[async_trait]
impl MemoryVectorTier for RecordingTier {
    async fn index(&self, entry: &MemoryEntry) -> Result<(), MemoryError> {
        self.events.lock().unwrap().push(format!("index:{}", entry.id));
        Ok(())
    }

    async fn search(
        &self,
        _query: &str,
        _namespaces: &[String],
        _limit: usize,
    ) -> Result<Vec<VectorMatch>, MemoryError> {
        Ok(Vec::new())
    }

    async fn delete_entry(&self, id: Uuid) -> Result<(), MemoryError> {
        self.events.lock().unwrap().push(format!("delete:{id}"));
        Ok(())
    }
}

/// Extraction and consolidation provider with a settable answer.
struct ScriptedProvider {
    candidates: Mutex<Vec<StructuredMemoryCandidate>>,
}

#[async_trait]
impl MemoryExtractionProvider for ScriptedProvider {
    async fn extract(
        &self,
        _request: MemoryExtractionProviderRequest,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        Ok(self.candidates.lock().unwrap().clone())
    }
}

#[derive(Clone)]
struct LogSink(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for LogSink {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Memory system with a recording tier and a scripted provider. Field order
/// drops the system (and its SQLite handle) before the temp dir.
struct WritePathFixture {
    system: Arc<MemorySystem>,
    tier: Arc<RecordingTier>,
    provider: Arc<ScriptedProvider>,
    logs: Arc<Mutex<Vec<u8>>>,
    _log_guard: tracing::subscriber::DefaultGuard,
    database: String,
    _dir: tempfile::TempDir,
}

impl WritePathFixture {
    async fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let database = dir.path().join("memory.db").to_string_lossy().into_owned();
        // Captures this test thread, which runs every spawned task too
        // (current-thread runtime).
        let logs = Arc::new(Mutex::new(Vec::new()));
        let sink = LogSink(logs.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::DEBUG)
            .with_writer(move || sink.clone())
            .finish();
        let log_guard = tracing::subscriber::set_default(subscriber);
        let provider = Arc::new(ScriptedProvider {
            candidates: Mutex::new(Vec::new()),
        });
        let config = MemoryConfig {
            enabled: true,
            database_path: database.clone(),
            auto_extract_enabled: true,
            auto_extract_provider: "internal".to_owned(),
            auto_extract_model: "extractor".to_owned(),
            auto_extract_min_turns: 1,
            ..MemoryConfig::default()
        };
        let system = Arc::new(
            MemorySystem::new_with_vector(config, None, Some(provider.clone()), None)
                .await
                .unwrap(),
        );
        let tier = Arc::new(RecordingTier {
            events: Mutex::new(Vec::new()),
        });
        system
            .set_vector_tier(Some(tier.clone() as Arc<dyn MemoryVectorTier>))
            .await;
        Self {
            system,
            tier,
            provider,
            logs,
            _log_guard: log_guard,
            database,
            _dir: dir,
        }
    }

    fn namespace() -> ResolvedNamespace {
        ResolvedNamespace {
            user_scope: "user::paths".to_owned(),
            context_scope: None,
        }
    }

    async fn create_clean(&self, content: &str) -> MemoryEntry {
        let entry = self
            .system
            .admin_create("user::paths".to_owned(), content.to_owned(), MemoryType::Fact)
            .await
            .unwrap();
        self.wait_for_tier_event(&format!("index:{}", entry.id)).await;
        entry
    }

    async fn wait_for_tier_event(&self, event: &str) {
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !self.tier.events.lock().unwrap().iter().any(|seen| seen == event) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("vector index event");
    }

    /// Rejected content never reached SQLite, FTS, the vector tier or logs.
    async fn assert_untouched(&self, marker: &str, tier_before: &[String]) {
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
        let connection = rusqlite::Connection::open(&self.database).unwrap();
        let rows: i64 = connection
            .query_row(
                "SELECT count(*) FROM memories WHERE content LIKE ?1",
                [format!("%{marker}%")],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(rows, 0, "memories row for {marker}");
        assert_eq!(fts_matches(&self.database, marker), 0, "FTS entry for {marker}");
        assert_eq!(
            self.tier.events.lock().unwrap().as_slice(),
            tier_before,
            "vector tier untouched"
        );
        let logs = self.logs();
        assert!(!logs.contains(marker), "{logs}");
        assert!(!logs.contains("jordan.placeholder"), "{logs}");
    }

    fn logs(&self) -> String {
        String::from_utf8(self.logs.lock().unwrap().clone()).unwrap()
    }

    /// The capture works: the extractor's content-free rejection line is there.
    fn assert_rejection_logged(&self) {
        let logs = self.logs();
        assert!(logs.contains("discarding sensitive memory extraction"), "{logs}");
    }
}

#[tokio::test]
async fn explicit_trigger_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    let counts = fixture
        .system
        .extract_explicit_response(
            &[ExtractionMessage::caller(
                ExtractionRole::User,
                sensitive_text("explicitmarker"),
            )],
            0,
            &WritePathFixture::namespace(),
            NamespaceGenerations::default(),
            None,
        )
        .await
        .unwrap();
    assert_eq!(counts.sensitive_rejected, 1);
    assert_eq!(counts.stored, 0);
    fixture.assert_untouched("explicitmarker", &[]).await;
    fixture.assert_rejection_logged();
}

#[tokio::test]
async fn automatic_extraction_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    *fixture.provider.candidates.lock().unwrap() = vec![StructuredMemoryCandidate {
        content: sensitive_text("automaticmarker"),
        memory_type: MemoryType::Fact,
    }];
    let outcome = fixture
        .system
        .schedule_automatic_extraction(
            &[ExtractionMessage::caller(
                ExtractionRole::User,
                "What is the release plan for this week?",
            )],
            0,
            "The release ships on Tuesday.",
            &WritePathFixture::namespace(),
            NamespaceGenerations::default(),
            None,
        )
        .await;
    assert_eq!(outcome, EnqueueOutcome::Queued, "automatic extraction must be queued");
    wait_for_extraction_jobs(&fixture.system, "completed", 1).await;
    let metrics = fixture.system.metrics.gather();
    assert!(
        metrics.contains("obey_memory_stores_total{extraction_method=\"async_llm\"} 0\n"),
        "{metrics}"
    );
    fixture.assert_untouched("automaticmarker", &[]).await;
    fixture.assert_rejection_logged();
}

#[tokio::test]
async fn compression_heuristic_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    let counts = fixture
        .system
        .extractor
        .persist_compression_candidates(
            vec![StructuredMemoryCandidate {
                content: sensitive_text("compressionmarker"),
                memory_type: MemoryType::Decision,
            }],
            &WritePathFixture::namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        )
        .await
        .unwrap();
    assert_eq!(counts.sensitive_rejected, 1);
    fixture.assert_untouched("compressionmarker", &[]).await;
    fixture.assert_rejection_logged();
}

#[tokio::test]
async fn admin_create_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    let result = fixture
        .system
        .admin_create(
            "user::paths".to_owned(),
            sensitive_text("createmarker"),
            MemoryType::Fact,
        )
        .await;
    assert!(matches!(result, Err(AdminCreateError::SensitiveContent)));
    fixture.assert_untouched("createmarker", &[]).await;
}

#[tokio::test]
async fn admin_edit_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    let entry = fixture
        .create_clean("The deployment pipeline runs nightly builds")
        .await;
    let tier_before = fixture.tier.events.lock().unwrap().clone();

    let result = fixture
        .system
        .admin_edit(entry.id, &sensitive_text("editmarker"), "fact")
        .await;
    assert!(matches!(result, Err(AdminCreateError::SensitiveContent)));
    let stored = fixture.system.store.get_entry_by_id(entry.id).unwrap().unwrap();
    assert_eq!(stored.content, entry.content);
    fixture.assert_untouched("editmarker", &tier_before).await;
}

#[tokio::test]
async fn consolidation_merge_path_rejects_sensitive_content_everywhere() {
    let fixture = WritePathFixture::new().await;
    let a = fixture
        .create_clean("The deployment target for staging is fly.io in the eu-west region")
        .await;
    let b = fixture
        .create_clean("The deployment target for staging is fly.io in the eu-central region")
        .await;
    let tier_before = fixture.tier.events.lock().unwrap().clone();
    *fixture.provider.candidates.lock().unwrap() = vec![StructuredMemoryCandidate {
        content: json!([{
            "action": "merge",
            "source_ids": [a.id.to_string(), b.id.to_string()],
            "merged_content": sensitive_text("mergemarker")
        }])
        .to_string(),
        memory_type: MemoryType::Fact,
    }];

    let job_id = fixture.system.start_consolidation_job().await.unwrap();
    let counts = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let status = fixture.system.consolidation_job_status().await.unwrap();
            assert_eq!(status.job_id, job_id);
            if let Some(counts) = status.counts {
                return counts;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("consolidation job finishes");
    assert_eq!(counts.merged, 0);
    assert_eq!(counts.superseded, 0);
    let listed = fixture
        .system
        .store
        .list_entries_with_superseded("user::paths", 10, 0, true)
        .unwrap();
    assert_eq!(listed.entries.len(), 2);
    assert!(listed.entries.iter().all(|entry| entry.superseded_by.is_none()));
    fixture.assert_untouched("mergemarker", &tier_before).await;
}

// ---------------------------------------------------------------------------
// FEAT-004: namespace isolation by default (TASK §3.6; findings F4, F12)
// ---------------------------------------------------------------------------

const SHARED_FACT: &str = "The alpha deployment runs on the quartz cluster";
const RECALL_MARKER: &str = "[Recalled memories]";

/// Upstream that answers every chat completion with a fixed reply.
async fn chat_upstream() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-isolation",
            "object": "chat.completion",
            "created": 1_700_000_000_i64,
            "model": "gpt-4.1-nano",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Noted."},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        })))
        .mount(&server)
        .await;
    server
}

/// Running memory (default `anonymous_access` unless overridden) behind the
/// given virtual-key enforcement, routing `budget-group` to `upstream`.
async fn isolation_gateway(
    upstream: &MockServer,
    enforcement: EnforcementMode,
    anonymous_access: AnonymousMemoryAccess,
) -> Fixture {
    let upstream_uri = upstream.uri();
    gateway_with(
        |dir| {
            Some(MemoryConfig {
                anonymous_access,
                ..running_memory(dir)
            })
        },
        move |config| {
            config.providers[0].base_url = Some(upstream_uri);
            config.virtual_keys.enforcement = enforcement;
            // The exact-match cache is looked up before memory runs, so an
            // identical earlier turn without recalled memories would answer
            // later turns from the cache and hide the memory path.
            config.exact_cache.enabled = false;
        },
    )
    .await
}

async fn create_key(fixture: &Fixture) -> CreateKeyResponse {
    fixture
        .server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: None,
            budget_limit_usd: None,
            token_budget: None,
            budget_window: None,
            requests_per_minute: None,
            tokens_per_minute: None,
            max_output_tokens: None,
            model_access: None,
            expires_in: None,
            loop_detection: None,
            priority: None,
            budget_carryover: None,
        })
        .await
        .expect("virtual key created")
}

async fn live_memory(fixture: &Fixture) -> Arc<MemorySystem> {
    fixture
        .server
        .state
        .memory_system
        .read()
        .await
        .clone()
        .expect("memory running")
}

async fn seed(fixture: &Fixture, namespace: &str, content: &str) {
    live_memory(fixture)
        .await
        .admin_create(namespace.to_owned(), content.to_owned(), MemoryType::Fact)
        .await
        .expect("seed memory");
}

/// Sends one non-streaming `budget-group` turn and returns the body the
/// upstream received for it.
async fn chat_turn(
    fixture: &Fixture,
    upstream: &MockServer,
    headers: &[(&str, &str)],
    content: &str,
) -> Value {
    let mut builder =
        Request::post("/v1/chat/completions").header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder
        .body(Body::from(
            json!({
                "model": "budget-group",
                "messages": [{"role": "user", "content": content}]
            })
            .to_string(),
        ))
        .unwrap();
    let (status, body) = send(&fixture.app, request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let received = upstream.received_requests().await.unwrap();
    serde_json::from_slice(&received.last().expect("upstream called").body).unwrap()
}

fn upstream_text(body: &Value) -> String {
    body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|message| message["content"].as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

fn bearer(key: &CreateKeyResponse) -> String {
    format!("Bearer {}", key.key)
}

#[tokio::test]
async fn virtual_keys_never_receive_each_others_memories() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Required,
        AnonymousMemoryAccess::Disabled,
    )
    .await;
    let alice = create_key(&fixture).await;
    let bob = create_key(&fixture).await;
    seed(&fixture, &format!("user::{}", alice.id), SHARED_FACT).await;
    seed(
        &fixture,
        &format!("user::{}", bob.id),
        "The alpha deployment runs on the beryl cluster",
    )
    .await;
    // A shared-namespace entry is unreachable for keyed callers too.
    seed(
        &fixture,
        "user::default",
        "The alpha deployment runs on the jasper cluster",
    )
    .await;
    let question = "Which cluster runs the alpha deployment?";

    let alice_text = upstream_text(
        &chat_turn(&fixture, &upstream, &[("authorization", &bearer(&alice))], question).await,
    );
    assert!(alice_text.contains(RECALL_MARKER), "{alice_text}");
    assert!(alice_text.contains("quartz"), "{alice_text}");
    assert!(!alice_text.contains("beryl") && !alice_text.contains("jasper"), "{alice_text}");

    let bob_text = upstream_text(
        &chat_turn(&fixture, &upstream, &[("authorization", &bearer(&bob))], question).await,
    );
    assert!(bob_text.contains("beryl"), "{bob_text}");
    assert!(!bob_text.contains("quartz") && !bob_text.contains("jasper"), "{bob_text}");

    // An explicit write by one key lands only in its own namespace.
    chat_turn(
        &fixture,
        &upstream,
        &[("authorization", &bearer(&bob))],
        "Remember this: the alpha deployment window is Friday night.",
    )
    .await;
    let memory = live_memory(&fixture).await;
    assert_eq!(memory.store.namespace_count(&format!("user::{}", alice.id)).unwrap(), 1);
    assert_eq!(memory.store.namespace_count(&format!("user::{}", bob.id)).unwrap(), 2);
    let alice_text = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[("authorization", &bearer(&alice))],
            "When is the alpha deployment window?",
        )
        .await,
    );
    assert!(!alice_text.contains("Friday"), "{alice_text}");
}

#[tokio::test]
async fn anonymous_requests_get_no_memory_by_default() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Disabled,
        AnonymousMemoryAccess::Disabled,
    )
    .await;
    seed(&fixture, "user::default", SHARED_FACT).await;

    let text = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[],
            "Remember this: the alpha deployment cluster is quartz.",
        )
        .await,
    );
    assert!(!text.contains(RECALL_MARKER), "{text}");
    let memory = live_memory(&fixture).await;
    assert_eq!(memory.store.stats().unwrap().total_count, 1, "nothing stored");
    assert!(memory
        .metrics
        .gather()
        .contains("obey_memory_requests_skipped_total{reason=\"no_trusted_identity\"} 1\n"));
}

#[tokio::test]
async fn shared_anonymous_access_keeps_the_user_default_namespace() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Disabled,
        AnonymousMemoryAccess::Shared,
    )
    .await;
    seed(&fixture, "user::default", SHARED_FACT).await;

    let text = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[],
            "Remember this: the alpha deployment cluster is quartz.",
        )
        .await,
    );
    assert!(text.contains(RECALL_MARKER) && text.contains("quartz"), "{text}");
    let memory = live_memory(&fixture).await;
    assert_eq!(memory.store.namespace_count("user::default").unwrap(), 2);
    assert_eq!(memory.store.stats().unwrap().total_count, 2);
}

#[tokio::test]
async fn project_header_separates_projects_of_one_key() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Required,
        AnonymousMemoryAccess::Disabled,
    )
    .await;
    let key = create_key(&fixture).await;
    let auth = bearer(&key);
    let ContextType::Project(alpha_hash) = explicit_project_context("alpha") else {
        panic!("explicit project context");
    };
    let alpha_namespace = format!("user::{}::project::{alpha_hash}", key.id);

    chat_turn(
        &fixture,
        &upstream,
        &[("authorization", &auth), ("x-obey-memory-project", "alpha")],
        "Remember this: the release train ships on Tuesday evenings.",
    )
    .await;
    let memory = live_memory(&fixture).await;
    assert_eq!(memory.store.namespace_count(&alpha_namespace).unwrap(), 1);

    let question = "When does the release train ship?";
    let beta_text = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[("authorization", &auth), ("x-obey-memory-project", "beta")],
            question,
        )
        .await,
    );
    assert!(!beta_text.contains("Tuesday"), "{beta_text}");

    let alpha_text = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[("authorization", &auth), ("x-obey-memory-project", " alpha ")],
            question,
        )
        .await,
    );
    assert!(alpha_text.contains("Tuesday"), "{alpha_text}");

    // An invalid header is ignored: detection applies, nothing escapes.
    let escaped = upstream_text(
        &chat_turn(
            &fixture,
            &upstream,
            &[("authorization", &auth), ("x-obey-memory-project", "user::other")],
            question,
        )
        .await,
    );
    assert!(!escaped.contains("Tuesday"), "{escaped}");
    for namespace in memory.store.list_namespaces().unwrap() {
        assert!(
            namespace.namespace.starts_with(&format!("user::{}", key.id)),
            "{}",
            namespace.namespace
        );
    }
}

// ---------------------------------------------------------------------------
// FEAT-005: new-turn extraction, stale-write protection, routed bounded
// queue (TASK §3.5, §3.7; findings F3, F6)
// ---------------------------------------------------------------------------

const TRIGGER_TURN: &str = "Remember this: the release train ships on Tuesday evenings.";

/// Sends one `budget-group` turn with the whole conversation `messages`
/// and returns the client response body.
async fn conversation_turn(fixture: &Fixture, headers: &[(&str, &str)], messages: Value) -> Value {
    let mut builder =
        Request::post("/v1/chat/completions").header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let request = builder
        .body(Body::from(
            json!({"model": "budget-group", "messages": messages}).to_string(),
        ))
        .unwrap();
    let (status, body) = send(&fixture.app, request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    body
}

/// Turn 2 of the conversation whose turn 1 was [`TRIGGER_TURN`].
fn second_turn() -> Value {
    json!([
        {"role": "user", "content": TRIGGER_TURN},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "What should we prepare before the next release?"}
    ])
}

/// A keyed gateway after turn 1 stored the trigger memory.
async fn keyed_gateway_with_trigger_memory() -> (MockServer, Fixture, String, MemoryEntry) {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Required,
        AnonymousMemoryAccess::Disabled,
    )
    .await;
    let auth = bearer(&create_key(&fixture).await);
    conversation_turn(
        &fixture,
        &[("authorization", &auth)],
        json!([{"role": "user", "content": TRIGGER_TURN}]),
    )
    .await;
    let entries = live_memory(&fixture).await.store.export_all().unwrap();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].content, TRIGGER_TURN);
    let entry = entries.into_iter().next().unwrap();
    (upstream, fixture, auth, entry)
}

fn extraction_metric(system: &MemorySystem, prefix: &str) -> u64 {
    system
        .metrics
        .gather()
        .lines()
        .find_map(|line| line.strip_prefix(prefix))
        .and_then(|value| value.parse().ok())
        .unwrap_or_else(|| panic!("metric {prefix} missing"))
}

fn job_total(system: &MemorySystem, outcome: &str) -> u64 {
    extraction_metric(
        system,
        &format!("obey_memory_extraction_jobs_total{{outcome=\"{outcome}\"}} "),
    )
}

/// Polls the memory metrics until `outcome` reached `expected` jobs.
async fn wait_for_extraction_jobs(system: &MemorySystem, outcome: &str, expected: u64) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    while job_total(system, outcome) < expected {
        assert!(
            tokio::time::Instant::now() < deadline,
            "{outcome} never reached {expected}: {}",
            system.metrics.gather()
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn deleted_trigger_memory_is_not_recreated_by_the_next_turn() {
    let (_upstream, fixture, auth, entry) = keyed_gateway_with_trigger_memory().await;
    let memory = live_memory(&fixture).await;
    assert!(memory.admin_delete(entry.id).await.unwrap());

    conversation_turn(&fixture, &[("authorization", &auth)], second_turn()).await;

    assert!(memory.store.export_all().unwrap().is_empty());
}

#[tokio::test]
async fn read_only_trigger_turn_is_not_stored_by_the_next_writable_turn() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Required,
        AnonymousMemoryAccess::Disabled,
    )
    .await;
    let auth = bearer(&create_key(&fixture).await);
    conversation_turn(
        &fixture,
        &[("authorization", &auth), ("x-obey-memory-mode", "read-only")],
        json!([{"role": "user", "content": TRIGGER_TURN}]),
    )
    .await;
    let memory = live_memory(&fixture).await;
    assert!(memory.store.export_all().unwrap().is_empty());

    conversation_turn(&fixture, &[("authorization", &auth)], second_turn()).await;

    assert!(memory.store.export_all().unwrap().is_empty());
}

#[tokio::test]
async fn edited_memory_is_not_restored_by_the_next_turn() {
    let (_upstream, fixture, auth, entry) = keyed_gateway_with_trigger_memory().await;
    let memory = live_memory(&fixture).await;
    let edited = "The release train ships on Thursday mornings now.";
    memory
        .admin_edit(entry.id, edited, "fact")
        .await
        .unwrap()
        .expect("entry exists");

    conversation_turn(&fixture, &[("authorization", &auth)], second_turn()).await;

    let entries = memory.store.export_all().unwrap();
    assert_eq!(entries.len(), 1, "{entries:?}");
    assert_eq!(entries[0].id, entry.id);
    assert_eq!(entries[0].content, edited);
}

#[tokio::test]
async fn merged_sources_stay_superseded_after_the_next_turn() {
    let (_upstream, fixture, auth, entry) = keyed_gateway_with_trigger_memory().await;
    let memory = live_memory(&fixture).await;
    let other = memory
        .admin_create(
            entry.namespace.clone(),
            "The release train also ships on Friday mornings.".to_owned(),
            MemoryType::Fact,
        )
        .await
        .unwrap();
    let merged = memory
        .store
        .create_merged_entry_with_supersession(
            &entry.namespace,
            "The release train ships on Tuesday evenings and Friday mornings.",
            MemoryType::Fact,
            &[entry.id, other.id],
        )
        .unwrap();

    conversation_turn(&fixture, &[("authorization", &auth)], second_turn()).await;

    let listed = memory
        .store
        .list_entries_with_superseded(&entry.namespace, 10, 0, true)
        .unwrap()
        .entries;
    assert_eq!(listed.len(), 3, "{listed:?}");
    for source in [entry.id, other.id] {
        let row = listed.iter().find(|row| row.id == source).unwrap();
        assert_eq!(row.superseded_by, Some(merged.id));
    }
    let active = memory
        .store
        .list_entries(&entry.namespace, 10, 0)
        .unwrap()
        .entries;
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, merged.id);
}

/// Running memory with automatic extraction through `budget-group` for
/// anonymous callers (shared opt-in); extraction calls reach `upstream` like
/// client calls and are told apart by the extraction system prompt.
async fn extraction_gateway(upstream: &MockServer, queue_capacity: u32) -> Fixture {
    let upstream_uri = upstream.uri();
    gateway_with(
        move |dir| {
            Some(MemoryConfig {
                anonymous_access: AnonymousMemoryAccess::Shared,
                auto_extract_enabled: true,
                auto_extract_model_group: "budget-group".to_owned(),
                auto_extract_min_turns: 1,
                auto_extract_queue_capacity: queue_capacity,
                ..running_memory(dir)
            })
        },
        move |config| {
            config.providers[0].base_url = Some(upstream_uri);
            config.exact_cache.enabled = false;
            config.retry.max_retries_per_provider = 0;
            config.retry.backoff_sequence_seconds = vec![1];
        },
    )
    .await
}

fn extraction_requests() -> wiremock::MockBuilder {
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_string_contains("memory extraction assistant"))
}

async fn extraction_calls(upstream: &MockServer) -> usize {
    upstream
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter(|request| {
            String::from_utf8_lossy(&request.body).contains("memory extraction assistant")
        })
        .count()
}

#[tokio::test]
async fn extraction_provider_failure_leaves_the_client_response_unchanged() {
    let upstream = chat_upstream().await;
    extraction_requests()
        .respond_with(ResponseTemplate::new(500).set_body_string("extractor down"))
        .with_priority(1)
        .mount(&upstream)
        .await;
    let fixture = extraction_gateway(&upstream, 64).await;

    let body = conversation_turn(
        &fixture,
        &[],
        json!([{"role": "user", "content": "We deploy the reporting service on Mondays."}]),
    )
    .await;

    assert_eq!(body["choices"][0]["message"]["content"], "Noted.", "{body}");
    let memory = live_memory(&fixture).await;
    wait_for_extraction_jobs(&memory, "provider_failed", 1).await;
    assert_eq!(job_total(&memory, "queued"), 1);
    assert_eq!(job_total(&memory, "completed"), 0);
    // No automatic retry: one upstream extraction call.
    assert_eq!(extraction_calls(&upstream).await, 1);
    assert_eq!(memory.store.stats().unwrap().total_count, 0);
}

#[tokio::test]
async fn request_flood_keeps_the_extraction_queue_bounded_and_counts_drops() {
    const CAPACITY: u32 = 3;
    const REQUESTS: u64 = 500;
    let upstream = chat_upstream().await;
    extraction_requests()
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({
                    "id": "chatcmpl-extract",
                    "object": "chat.completion",
                    "created": 1_700_000_000_i64,
                    "model": "gpt-4.1-nano",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "[]"},
                        "finish_reason": "stop"
                    }]
                }))
                .set_delay(std::time::Duration::from_secs(5)),
        )
        .with_priority(1)
        .mount(&upstream)
        .await;
    let fixture = extraction_gateway(&upstream, CAPACITY).await;
    let memory = live_memory(&fixture).await;
    let depth_prefix = "obey_memory_extraction_queue_depth ";

    let mut max_depth = 0;
    for index in 0..REQUESTS {
        conversation_turn(
            &fixture,
            &[],
            json!([{"role": "user", "content": format!("Flood question number {index} about the build")}]),
        )
        .await;
        max_depth = max_depth.max(extraction_metric(&memory, depth_prefix));
    }
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    assert!(max_depth <= u64::from(CAPACITY), "queue depth reached {max_depth}");
    let queued = job_total(&memory, "queued");
    let full = job_total(&memory, "queue_full");
    // Every delivered turn produced exactly one enqueue result.
    assert_eq!(
        queued + full + job_total(&memory, "namespace_limit") + job_total(&memory, "duplicate"),
        REQUESTS
    );
    assert!(full > 0, "no drops were counted");
    // Accepted jobs are waiting (at most CAPACITY), running (one worker)
    // or already sent upstream.
    let started = extraction_calls(&upstream).await as u64;
    assert!(
        queued <= u64::from(CAPACITY) + 1 + started,
        "queued {queued}, upstream calls {started}"
    );
    println!(
        "flood: {REQUESTS} turns, queued {queued}, queue_full {full}, max depth {max_depth}, upstream extraction calls {started}"
    );
}

// ---------------------------------------------------------------------------
// FEAT-006: bounded lexical retrieval without Qdrant (F9.1, F9.3)
// ---------------------------------------------------------------------------

/// Sends one `budget-group` conversation and returns the recalled-memory
/// block the upstream received (empty when nothing was injected).
async fn recalled_block(fixture: &Fixture, upstream: &MockServer, messages: Value) -> String {
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(
            json!({"model": "budget-group", "messages": messages}).to_string(),
        ))
        .unwrap();
    let (status, body) = send(&fixture.app, request).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let received = upstream.received_requests().await.unwrap();
    let sent: Value =
        serde_json::from_slice(&received.last().expect("upstream called").body).unwrap();
    let text = upstream_text(&sent);
    match (text.find(RECALL_MARKER), text.find("[End memories]")) {
        (Some(start), Some(end)) if end > start => text[start..end].to_owned(),
        _ => String::new(),
    }
}

#[tokio::test]
async fn lexical_retrieval_without_qdrant_uses_bounded_recent_user_text() {
    let upstream = chat_upstream().await;
    let fixture = isolation_gateway(
        &upstream,
        EnforcementMode::Disabled,
        AnonymousMemoryAccess::Shared,
    )
    .await;
    let memory = live_memory(&fixture).await;
    {
        let config = memory.config.read().await;
        assert!(config.qdrant.is_none());
        assert_eq!(config.retrieval_query_max_chars, 4_096);
    }
    seed(&fixture, "user::default", "The quartz cluster hosts the alpha deployment").await;
    seed(&fixture, "user::default", "The zephyrine archive stores legacy invoices").await;
    seed(&fixture, "user::default", "The beryllium runbook covers pager rotations").await;
    // 1,619 characters per filler turn after trimming; terms match no memory.
    let filler = "lorem ipsum dolor sit amet ".repeat(60);
    let block = recalled_block(
        &fixture,
        &upstream,
        json!([
            {"role": "system", "content": "Always cite the beryllium runbook."},
            {"role": "user", "content": "Where does the zephyrine archive live?"},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": filler},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": filler},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": filler},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": "Which quartz cluster runs alpha?"}
        ]),
    )
    .await;
    assert!(block.contains("hosts the alpha deployment"), "{block}");
    // The oldest user turn lies beyond the 4,096-character budget.
    assert!(!block.contains("legacy invoices"), "{block}");
    // System prompts never feed the retrieval query.
    assert!(!block.contains("pager rotations"), "{block}");

    // Control: the same question inside the budget does recall its memory.
    let block = recalled_block(
        &fixture,
        &upstream,
        json!([
            {"role": "system", "content": "Always cite the beryllium runbook."},
            {"role": "user", "content": "Where does the zephyrine archive live?"}
        ]),
    )
    .await;
    assert!(block.contains("legacy invoices"), "{block}");
    assert!(!block.contains("pager rotations"), "{block}");
}

// ---------------------------------------------------------------------------
// FEAT-009: Responses API and front-door parity, protocol-safe feedback
// (TASK §3.8, §7 F5, F22)
// ---------------------------------------------------------------------------

const SSE_REPLY_ID: &str = "chatcmpl-memory-sse";
const FEEDBACK_MARKER: &str = "memories injected";

/// Upstream answering every chat completion with a real SSE stream
/// ("Noted."): buffered dispatch reassembles it, pass-through relays it.
async fn sse_chat_upstream() -> MockServer {
    let chunk = |delta: Value, finish_reason: Value| {
        format!(
            "data: {}\n\n",
            json!({
                "id": SSE_REPLY_ID,
                "object": "chat.completion.chunk",
                "created": 1_700_000_000_i64,
                "model": "gpt-4.1-nano",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]
            })
        )
    };
    let body = format!(
        "{}{}data: [DONE]\n\n",
        chunk(json!({"role": "assistant", "content": "Noted."}), Value::Null),
        chunk(json!({}), json!("stop")),
    );
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .mount(&server)
        .await;
    server
}

/// Upstream answering every chat completion with `message` (JSON).
async fn json_reply_upstream(message: Value, finish_reason: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-memory-json",
            "object": "chat.completion",
            "created": 1_700_000_000_i64,
            "model": "gpt-4.1-nano",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        })))
        .mount(&server)
        .await;
    server
}

/// Running memory behind required virtual keys (exact cache off), routing
/// `budget-group` to `upstream`; returns the fixture and one key whose user
/// namespace holds [`SHARED_FACT`].
async fn keyed_memory_gateway(
    upstream: &MockServer,
    show_feedback: bool,
    customize: impl FnOnce(&mut Config),
) -> (Fixture, CreateKeyResponse) {
    let upstream_uri = upstream.uri();
    let fixture = gateway_with(
        |dir| {
            Some(MemoryConfig {
                show_feedback,
                ..running_memory(dir)
            })
        },
        move |config| {
            config.providers[0].base_url = Some(upstream_uri);
            config.virtual_keys.enforcement = EnforcementMode::Required;
            config.exact_cache.enabled = false;
            customize(config);
        },
    )
    .await;
    let key = create_key(&fixture).await;
    seed(&fixture, &format!("user::{}", key.id), SHARED_FACT).await;
    (fixture, key)
}

fn buffered_streaming(config: &mut Config) {
    config.streaming = Some(StreamingConfig {
        passthrough_enabled: false,
        ..StreamingConfig::default()
    });
}

async fn post_json(
    fixture: &Fixture,
    uri: &str,
    headers: &[(&str, &str)],
    body: Value,
) -> (StatusCode, Value) {
    let mut builder = Request::post(uri).header("content-type", "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    send(&fixture.app, builder.body(Body::from(body.to_string())).unwrap()).await
}

async fn last_upstream_body(upstream: &MockServer) -> Value {
    let received = upstream.received_requests().await.unwrap();
    serde_json::from_slice(&received.last().expect("upstream called").body).unwrap()
}

/// `data:` payloads of an SSE response body.
fn sse_payloads(body: &Value) -> Vec<String> {
    body.as_str()
        .expect("SSE body")
        .lines()
        .filter_map(|line| line.strip_prefix("data:"))
        .map(|data| data.trim().to_owned())
        .collect()
}

/// Polls until `namespace` holds `expected` entries (detached extraction).
async fn wait_for_namespace_count(fixture: &Fixture, namespace: &str, expected: u64) {
    let memory = live_memory(fixture).await;
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        let count = memory.store.namespace_count(namespace).unwrap();
        if count >= expected {
            assert_eq!(count, expected, "{namespace}");
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "{namespace} has {count} entries, expected {expected}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn responses_requests_carry_recalled_memory_and_store_new_input_triggers() {
    let upstream = sse_chat_upstream().await;
    let (fixture, key) = keyed_memory_gateway(&upstream, false, |_| {}).await;
    let auth = bearer(&key);
    let namespace = format!("user::{}", key.id);
    let memory = live_memory(&fixture).await;

    // Buffered: the recalled block reaches the upstream body.
    let (status, body) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth)],
        json!({"model": "budget-group", "input": "Which cluster runs the alpha deployment?"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.to_string().contains("Noted."), "{body}");
    let sent = upstream_text(&last_upstream_body(&upstream).await);
    assert!(sent.contains(RECALL_MARKER) && sent.contains("quartz"), "{sent}");

    // Buffered trigger: stored before the response returns.
    let (status, body) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth)],
        json!({
            "model": "budget-group",
            "input": "Remember this: the alpha deployment window is Friday night."
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 2);

    // Streamed structured input items: recall injected upstream, the
    // trigger stored after completion, the client events untouched.
    let (status, body) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth)],
        json!({
            "model": "budget-group",
            "stream": true,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [{
                    "type": "input_text",
                    "text": "Remember this: the alpha deployment cluster drains on Mondays."
                }]
            }]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let events = body.as_str().expect("SSE body");
    assert!(events.contains("response.completed"), "{events}");
    assert!(!events.contains(RECALL_MARKER) && !events.contains(FEEDBACK_MARKER), "{events}");
    let sent = upstream_text(&last_upstream_body(&upstream).await);
    assert!(sent.contains(RECALL_MARKER) && sent.contains("quartz"), "{sent}");
    wait_for_namespace_count(&fixture, &namespace, 3).await;
}

#[tokio::test]
async fn responses_read_only_turn_and_previous_response_history_are_not_extracted() {
    let upstream = sse_chat_upstream().await;
    let (fixture, key) = keyed_memory_gateway(&upstream, false, |_| {}).await;
    let auth = bearer(&key);
    let namespace = format!("user::{}", key.id);
    let memory = live_memory(&fixture).await;
    let trigger = "Remember this: the alpha deployment cluster is quartz.";

    let (status, first) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth), ("x-obey-memory-mode", "read-only")],
        json!({"model": "budget-group", "store": true, "input": trigger}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{first}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 1, "read-only stores nothing");
    let first_id = first["id"].as_str().expect("response id").to_owned();

    let (status, second) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth)],
        json!({
            "model": "budget-group",
            "store": true,
            "previous_response_id": first_id,
            "input": "Which cluster runs the alpha deployment?"
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{second}");
    // The history (with its trigger) is replayed upstream with one fresh
    // recalled block, but the history trigger is not extracted.
    let sent = upstream_text(&last_upstream_body(&upstream).await);
    assert!(sent.contains(trigger), "{sent}");
    assert_eq!(sent.matches(RECALL_MARKER).count(), 1, "{sent}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 1);

    // Stored responses keep the client's own input and instructions.
    for id in [first_id.as_str(), second["id"].as_str().expect("response id")] {
        let stored = fixture
            .server
            .state
            .responses_store
            .get_response(&key.id, id)
            .unwrap()
            .expect("response stored");
        let input = serde_json::to_string(&stored.input_items).unwrap();
        assert!(!input.contains(RECALL_MARKER), "{input}");
        assert!(stored.instructions.is_none());
    }
}

#[tokio::test]
async fn responses_recalled_memory_is_inspected_by_the_pre_call_guardrail() {
    let upstream = sse_chat_upstream().await;
    // Blocks any request carrying "quartz", which only the recalled
    // memory contains.
    let guardrails: GuardrailConfig = serde_yaml::from_str(
        "providers:\n  - name: recall-regex\n    type: regex\n    failure_policy: fail_close\n    patterns:\n      - name: recalled-cluster\n        regex: 'quartz'\n        entity: CLUSTER\n        mode: deny\npipelines:\n  - name: recall-check\n    stages:\n      - name: check\n        provider: recall-regex\n        phase: pre_call\n        action: block\nglobal_default_pipeline: recall-check\n",
    )
    .expect("guardrail config");
    let (fixture, key) =
        keyed_memory_gateway(&upstream, false, move |config| config.guardrails = Some(guardrails))
            .await;
    let auth = bearer(&key);

    for stream in [false, true] {
        let (status, body) = post_json(
            &fixture,
            "/v1/responses",
            &[("authorization", &auth)],
            json!({
                "model": "budget-group",
                "stream": stream,
                "input": "Which cluster runs the alpha deployment?"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{body}");
        assert_eq!(body["error"]["type"], "guardrail_policy_violation", "{body}");
    }
    assert!(upstream.received_requests().await.unwrap().is_empty());

    // Without recall the same request passes the guardrail.
    let (status, body) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &auth), ("x-obey-memory-mode", "off")],
        json!({"model": "budget-group", "input": "Which cluster runs the alpha deployment?"}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
}

#[tokio::test]
async fn responses_extraction_stores_and_sends_the_pre_call_redacted_text() {
    let upstream = sse_chat_upstream().await;
    // Redacts a contact name that no memory detector recognizes.
    let guardrails: GuardrailConfig = serde_yaml::from_str(
        "providers:\n  - name: name-regex\n    type: regex\n    failure_policy: fail_close\n    patterns:\n      - name: contact-name\n        regex: 'Jordan Placeholder'\n        entity: PERSON\n        mode: deny\npipelines:\n  - name: redact-names\n    stages:\n      - name: redact\n        provider: name-regex\n        phase: pre_call\n        action: redact\nglobal_default_pipeline: redact-names\n",
    )
    .expect("guardrail config");
    let (fixture, key) = keyed_memory_gateway(&upstream, false, move |config| {
        config.guardrails = Some(guardrails);
        let memory = config.memory.as_mut().expect("memory section");
        memory.auto_extract_enabled = true;
        memory.auto_extract_model_group = "budget-group".to_owned();
        memory.auto_extract_min_turns = 1;
    })
    .await;
    let namespace = format!("user::{}", key.id);
    let memory = live_memory(&fixture).await;

    let (status, body) = post_json(
        &fixture,
        "/v1/responses",
        &[("authorization", &bearer(&key))],
        json!({
            "model": "budget-group",
            "input": "Remember this: the escalation contact is Jordan Placeholder in accounting."
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");

    // The explicit trigger is stored with the pre-call placeholder.
    let entries = memory.store.list_entries(&namespace, 10, 0).unwrap().entries;
    let trigger = entries
        .iter()
        .find(|entry| entry.content.contains("escalation contact"))
        .unwrap_or_else(|| panic!("trigger not stored: {entries:?}"));
    assert!(!trigger.content.contains("Jordan Placeholder"), "{trigger:?}");
    assert!(trigger.content.contains("<<PII_"), "{trigger:?}");

    // Automatic extraction sends the extraction model the redacted turn.
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    let payload = loop {
        let extraction = upstream
            .received_requests()
            .await
            .unwrap()
            .iter()
            .map(|request| String::from_utf8_lossy(&request.body).into_owned())
            .find(|body| body.contains("memory extraction assistant"));
        if let Some(payload) = extraction {
            break payload;
        }
        assert!(tokio::time::Instant::now() < deadline, "no extraction call");
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    };
    assert!(payload.contains("escalation contact"), "{payload}");
    assert!(!payload.contains("Jordan Placeholder"), "{payload}");
}

#[tokio::test]
async fn anthropic_and_gemini_front_doors_store_explicit_triggers() {
    let upstream = sse_chat_upstream().await;
    let (fixture, key) = keyed_memory_gateway(&upstream, false, |_| {}).await;
    let auth = bearer(&key);
    let namespace = format!("user::{}", key.id);
    let memory = live_memory(&fixture).await;
    let anthropic = [("authorization", auth.as_str()), ("anthropic-version", "2023-06-01")];
    let messages = |content: &str, stream: bool| {
        json!({
            "model": "budget-group",
            "max_tokens": 64,
            "stream": stream,
            "messages": [{"role": "user", "content": content}]
        })
    };
    let gemini = [("x-goog-api-key", key.key.as_str())];
    let contents = |text: &str| json!({"contents": [{"role": "user", "parts": [{"text": text}]}]});

    let (status, body) = post_json(
        &fixture,
        "/v1/messages",
        &anthropic,
        messages("Remember this: the alpha deployment window is Friday night.", false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!body.to_string().contains(FEEDBACK_MARKER), "{body}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 2);

    let (status, body) = post_json(
        &fixture,
        "/v1/messages",
        &anthropic,
        messages("Remember this: the beta rollout pauses on Mondays.", true),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(!body.to_string().contains(FEEDBACK_MARKER), "{body}");
    wait_for_namespace_count(&fixture, &namespace, 3).await;

    let (status, body) = post_json(
        &fixture,
        "/v1beta/models/budget-group:generateContent",
        &gemini,
        contents("Remember this: the gamma cluster restarts at noon."),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 4);

    let (status, body) = post_json(
        &fixture,
        "/v1beta/models/budget-group:streamGenerateContent?alt=sse",
        &gemini,
        contents("Remember this: the delta backups finish before dawn."),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    wait_for_namespace_count(&fixture, &namespace, 5).await;

    // Read-only keeps the front door from writing.
    let (status, body) = post_json(
        &fixture,
        "/v1/messages",
        &[
            ("authorization", auth.as_str()),
            ("anthropic-version", "2023-06-01"),
            ("x-obey-memory-mode", "read-only"),
        ],
        messages("Remember this: the epsilon queue drains every hour.", false),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(memory.store.namespace_count(&namespace).unwrap(), 5);
}

#[tokio::test]
async fn gemini_native_passthrough_body_carries_the_recalled_block() {
    let upstream = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-2.5-flash:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "Noted."}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 2, "totalTokenCount": 12},
            "responseId": "resp-memory-passthrough",
            "modelVersion": "gemini-2.5-flash"
        })))
        .mount(&upstream)
        .await;
    let (fixture, key) = keyed_memory_gateway(&upstream, false, |config| {
        config.providers[0].provider_type = "gemini".to_owned();
        config.providers[0].resolved_api_key = Some("PROVIDER-KEY-test".to_owned());
        config.model_groups[0].models[0].model = "gemini-2.5-flash".to_owned();
    })
    .await;

    let (status, body) = post_json(
        &fixture,
        "/v1beta/models/budget-group:generateContent",
        &[("x-goog-api-key", key.key.as_str())],
        json!({
            "systemInstruction": {"parts": [{"text": "Be terse."}]},
            "contents": [{"role": "user", "parts": [{"text": "Which cluster runs the alpha deployment?"}]}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert!(body.to_string().contains("Noted."), "{body}");
    let sent = last_upstream_body(&upstream).await;
    let parts = sent["systemInstruction"]["parts"].as_array().expect("system parts");
    let recalled = parts[0]["text"].as_str().expect("recalled text");
    assert!(
        recalled.starts_with(RECALL_MARKER)
            && recalled.ends_with("[End memories]")
            && recalled.contains("quartz"),
        "{sent}"
    );
    assert_eq!(parts[1]["text"], "Be terse.", "{sent}");
    assert_eq!(parts.len(), 2, "{sent}");
    assert_eq!(
        sent["contents"][0]["parts"][0]["text"],
        "Which cluster runs the alpha deployment?"
    );
}

#[tokio::test]
async fn memory_feedback_is_off_by_default_and_opt_in_marks_plain_text_replies() {
    let upstream = chat_upstream().await;
    for show_feedback in [false, true] {
        let (fixture, key) = keyed_memory_gateway(&upstream, show_feedback, |_| {}).await;
        let body = conversation_turn(
            &fixture,
            &[("authorization", &bearer(&key))],
            json!([{"role": "user", "content": "Remember this: the alpha deployment cluster drains on Mondays."}]),
        )
        .await;
        let content = body["choices"][0]["message"]["content"].as_str().expect("content");
        if show_feedback {
            assert_eq!(
                content,
                "Noted.\n\n---\n📝 1 memories injected | 1 memories stored"
            );
        } else {
            assert_eq!(content, "Noted.", "default responses are never modified");
        }
    }
}

#[tokio::test]
async fn opted_in_feedback_leaves_structured_output_and_tool_call_turns_unchanged() {
    let question = json!([{"role": "user", "content": "Which cluster runs the alpha deployment?"}]);

    let json_reply = json_reply_upstream(
        json!({"role": "assistant", "content": "{\"cluster\":\"quartz\"}"}),
        "stop",
    )
    .await;
    let (fixture, key) = keyed_memory_gateway(&json_reply, true, |_| {}).await;
    let auth = bearer(&key);
    let (status, body) = post_json(
        &fixture,
        "/v1/chat/completions",
        &[("authorization", &auth)],
        json!({
            "model": "budget-group",
            "messages": question.clone(),
            "response_format": {"type": "json_object"}
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["choices"][0]["message"]["content"], "{\"cluster\":\"quartz\"}");
    // Control: the same turn without a response format gets feedback.
    let body = conversation_turn(&fixture, &[("authorization", &auth)], question.clone()).await;
    assert!(
        body["choices"][0]["message"]["content"]
            .as_str()
            .is_some_and(|content| content.contains(FEEDBACK_MARKER)),
        "{body}"
    );

    let tool_reply = json_reply_upstream(
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_memory",
                "type": "function",
                "function": {"name": "lookup_cluster", "arguments": "{\"service\":\"alpha\"}"}
            }]
        }),
        "tool_calls",
    )
    .await;
    let (fixture, key) = keyed_memory_gateway(&tool_reply, true, buffered_streaming).await;
    let auth = bearer(&key);
    let body = conversation_turn(&fixture, &[("authorization", &auth)], question.clone()).await;
    assert_eq!(body["choices"][0]["message"]["tool_calls"][0]["id"], "call_memory");
    assert!(!body.to_string().contains(FEEDBACK_MARKER), "{body}");

    let (status, body) = post_json(
        &fixture,
        "/v1/chat/completions",
        &[("authorization", &auth)],
        json!({"model": "budget-group", "stream": true, "messages": question}),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let payloads = sse_payloads(&body);
    assert!(payloads.iter().all(|payload| !payload.contains(FEEDBACK_MARKER)), "{body}");
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"));
    let finish: Value = serde_json::from_str(&payloads[payloads.len() - 2]).unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], "tool_calls", "{body}");
}

#[tokio::test]
async fn opted_in_streaming_feedback_precedes_the_finish_chunk() {
    let upstream = chat_upstream().await;
    let (fixture, key) = keyed_memory_gateway(&upstream, true, buffered_streaming).await;
    let (status, body) = post_json(
        &fixture,
        "/v1/chat/completions",
        &[("authorization", &bearer(&key))],
        json!({
            "model": "budget-group",
            "stream": true,
            "messages": [{"role": "user", "content": "Which cluster runs the alpha deployment?"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let payloads = sse_payloads(&body);
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"), "{body}");
    let chunks: Vec<Value> = payloads[..payloads.len() - 1]
        .iter()
        .map(|payload| serde_json::from_str(payload).expect("JSON chunk"))
        .collect();
    let feedback = chunks
        .iter()
        .position(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .is_some_and(|content| content.contains(FEEDBACK_MARKER))
        })
        .unwrap_or_else(|| panic!("feedback chunk missing: {body}"));
    let finish = chunks
        .iter()
        .position(|chunk| !chunk["choices"][0]["finish_reason"].is_null())
        .unwrap_or_else(|| panic!("finish chunk missing: {body}"));
    assert!(feedback < finish, "{body}");
    assert_eq!(finish, chunks.len() - 1, "nothing follows the finish chunk: {body}");
    assert_eq!(chunks[feedback]["id"], chunks[finish]["id"], "{body}");
}

#[tokio::test]
async fn pass_through_relay_emits_no_feedback_chunk() {
    let upstream = sse_chat_upstream().await;
    let (fixture, key) = keyed_memory_gateway(&upstream, true, |_| {}).await;
    let (status, body) = post_json(
        &fixture,
        "/v1/chat/completions",
        &[("authorization", &bearer(&key))],
        json!({
            "model": "budget-group",
            "stream": true,
            "messages": [{"role": "user", "content": "Which cluster runs the alpha deployment?"}]
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    // Recall was injected, so a feedback line would have been due.
    let sent = upstream_text(&last_upstream_body(&upstream).await);
    assert!(sent.contains(RECALL_MARKER), "{sent}");
    let payloads = sse_payloads(&body);
    assert!(
        payloads.iter().any(|payload| payload.contains(SSE_REPLY_ID)),
        "upstream chunks relayed: {body}"
    );
    assert!(payloads.iter().all(|payload| !payload.contains(FEEDBACK_MARKER)), "{body}");
    assert_eq!(payloads.last().map(String::as_str), Some("[DONE]"), "{body}");
}
