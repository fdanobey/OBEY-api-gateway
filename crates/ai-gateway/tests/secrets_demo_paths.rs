//! Integration tests for the secrets-request-ledger-remediation spec
//! (Task 12, Requirements 24.1–24.7 plus the log-cleanup endpoints from
//! Task 3). These pin already-implemented behavior; they never re-implement.
//!
//! The keyless-routing criterion (Req 24.3) is exercised through the
//! decisions front door (`POST /v1/decisions`): that is the routing path
//! that carries the auth-class `#attempt` guard (F-29) and skips upstream
//! dispatch entirely for keyless candidates.

use ai_gateway::config::load_and_validate_config;
use ai_gateway::logger::LogFilter;
use ai_gateway::secrets::{decrypt_for_purpose_with_key, encrypt_for_purpose_with_key};
use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::MockServer;

use crate::common;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Minimal config with one OpenAI-compatible provider pointed at `base_url`
/// and a single model group serving "demo-model"; databases isolated.
fn demo_config(provider_name: &str, base_url: &str) -> ai_gateway::config::Config {
    let mut config: ai_gateway::config::Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 18080 },
        "providers": [{
            "name": provider_name,
            "type": "openai",
            "base_url": base_url,
            "manual_models": ["demo-model"],
            "api_key_env": "demo-api-key-1",
        }],
        "model_groups": [{
            "name": "demo",
            "models": [{"provider": provider_name, "model": "demo-model"}],
        }],
    }))
    .expect("demo config deserializes");
    config.retry.max_retries_per_provider = 0;
    config.retry.backoff_sequence_seconds = vec![1];
    common::isolate_databases(&mut config);
    config
}

/// Minimal decisions config with one keyless provider candidate.
fn keyless_decision_config(base_url: &str) -> ai_gateway::config::Config {
    let mut config: ai_gateway::config::Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 18080 },
        "providers": [{
            "name": "keyless-jev",
            "type": "jev",
            "base_url": base_url,
            "manual_models": ["jev-1.13.0"],
        }],
        "model_groups": [],
    }))
    .expect("keyless decision config deserializes");
    config.retry.max_retries_per_provider = 0;
    config.retry.backoff_sequence_seconds = vec![1];
    // Deliberately NOT setting resolved_api_key / api_key_env: the candidate
    // is keyless, which is the F-29 precondition.
    common::isolate_databases(&mut config);
    config
}

/// Issue a oneshot JSON request and parse the JSON response body.
async fn oneshot_json(app: axum::Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app
        .oneshot(request)
        .await
        .expect("router answers the request");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
        .await
        .expect("response body buffers");
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body)
}

/// Issue a oneshot `GET` against the given path.
async fn get_json(app: axum::Router, path: &str) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .expect("GET request builds"),
    )
    .await
}

/// Issue a oneshot `PUT /admin/config` with a JSON config body.
async fn put_admin_config(app: axum::Router, body: Value) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("PUT")
        .uri("/admin/config")
        .header("content-type", "application/json")
        .header("x-requested-with", "XMLHttpRequest")
            .body(Body::from(body.to_string()))
            .expect("PUT request builds"),
    )
    .await
}

/// Issue a oneshot `POST /admin/logs/cleanup`.
async fn post_log_cleanup(app: axum::Router) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("POST")
            .uri("/admin/logs/cleanup")
        .header("x-requested-with", "XMLHttpRequest")
            .body(Body::empty())
            .expect("cleanup request builds"),
    )
    .await
}

/// Issue a oneshot `DELETE /admin/logs?trace_id=<id>`.
async fn delete_logs_by_trace(app: axum::Router, trace_id: &str) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("DELETE")
            .uri(format!("/admin/logs?trace_id={trace_id}"))
        .header("x-requested-with", "XMLHttpRequest")
            .body(Body::empty())
            .expect("DELETE request builds"),
    )
    .await
}

/// Issue a oneshot `POST /v1/decisions` with the canonical request body.
async fn post_decision(app: axum::Router, model: &str) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("POST")
            .uri("/v1/decisions")
            .header("content-type", "application/json")
            .body(Body::from(
                json!({
                    "model": model,
                    "state": { "messages": [{ "role": "user", "content": "the printer is on fire" }] },
                    "questions": {
                        "is_urgent": { "type": "noul" },
                        "department": { "type": "choice", "criteria": { "options": ["billing", "technical"] } },
                        "sentiment": { "type": "score", "criteria": { "levels": ["calm", "angry"] } }
                    }
                })
                .to_string(),
            ))
            .expect("decision request builds"),
    )
    .await
}

// ---------------------------------------------------------------------------
// Req 24.1 (F-27): a real encrypted provider secret loads from YAML
// ---------------------------------------------------------------------------

/// A config YAML carrying a REAL `encrypt_provider_secret` envelope (enc-v2)
/// loads through `load_and_validate_config` and resolves back to the
/// plaintext key. The envelope is generated via the secrets API against the
/// shared test data dir, never hand-rolled.
#[test]
fn config_yaml_with_real_encrypted_secret_loads_and_resolves_plaintext() {
    let plaintext = "sk-demo-f27-plain-0123456789abcdef";
    let envelope =
        ai_gateway::secrets::encrypt_provider_secret(plaintext).expect("test envelope encrypts");

    let dir = tempfile::tempdir().expect("temp config dir");
    let config_path = dir.path().join("config.yaml");
    let yaml = format!(
        "server:\n  host: 127.0.0.1\n  port: 18081\nproviders:\n  - name: f27-demo\n    type: openai\n    base_url: http://127.0.0.1:9/v1\n    manual_models:\n      - demo-model\n    api_key_encrypted: '{envelope}'\nmodel_groups:\n  - name: demo\n    models:\n      - provider: f27-demo\n        model: demo-model\n"
    );
    std::fs::write(&config_path, yaml).expect("config yaml writes");

    let config = load_and_validate_config(&config_path).expect("config with enc-v2 envelope loads");
    let provider = config
        .providers
        .iter()
        .find(|provider| provider.name == "f27-demo")
        .expect("provider present");
    assert_eq!(
        provider.resolve_api_key().as_deref(),
        Some(plaintext),
        "enc-v2 envelope must resolve back to the plaintext"
    );
    assert_ne!(
        provider.resolve_api_key().as_deref(),
        Some(envelope.as_str()),
        "the envelope itself must never leak out as the key"
    );
}

// ---------------------------------------------------------------------------
// Req 24.2 (F-28): plaintext PUT is encrypted on save
// ---------------------------------------------------------------------------

/// PUTting a plaintext key through /admin/config persists an
/// `api_key_encrypted` envelope to config.yaml and the literal plaintext is
/// absent from the file bytes.
#[tokio::test]
async fn admin_config_put_encrypts_plaintext_key_in_saved_yaml() {
    let dir = tempfile::tempdir().expect("temp config dir");
    let config_path = dir.path().join("config.yaml");
    let plaintext = "sk-demo-f28-plaintext-0123456789abcdef";

    let config = demo_config("f28-demo", "http://127.0.0.1:9/v1");
    let server = ai_gateway::gateway::GatewayServer::new(config, Some(config_path.clone()))
        .await
        .expect("gateway starts");
    let app = server.build_router();

    let (status, body) = put_admin_config(
        app,
        json!({
            "server": { "host": "127.0.0.1", "port": 18080 },
            "providers": [{
                "name": "f28-demo",
                "type": "openai",
                "base_url": "http://127.0.0.1:9/v1",
                "manual_models": ["demo-model"],
                "api_key_env": plaintext,
            }],
            "model_groups": [{
                "name": "demo",
                "models": [{"provider": "f28-demo", "model": "demo-model"}],
            }],
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {body}");

    let saved = std::fs::read_to_string(&config_path).expect("config.yaml was saved");
    assert!(
        !saved.contains(plaintext),
        "plaintext key must not appear in config.yaml"
    );
    assert!(
        saved.contains("api_key_encrypted"),
        "saved config must carry the encrypted envelope field"
    );
}

// ---------------------------------------------------------------------------
// Req 24.3 (F-29): keyless providers get an auth-class ledger row and
// zero upstream requests
// ---------------------------------------------------------------------------

/// A decision routed to a keyless provider candidate records an auth-class
/// ledger row for the failed try and makes ZERO upstream requests (the mock
/// server has no expectations configured; any dispatch would be recorded).
///
/// The auth-class attempt is surfaced on the request's outcome row: the
/// decisions router folds the attempt into the `AllProvidersFailed`
/// aggregate (its attempt sidecar is empty by design at this terminal
/// site), so the class is pinned from the outcome row's `error_class`.
#[tokio::test]
async fn keyless_decision_candidate_gets_auth_class_ledger_row_and_zero_upstream_requests() {
    let mock = MockServer::start().await;

    // No api_key_env / api_key_encrypted / resolved_api_key: keyless.
    let config = keyless_decision_config(&mock.uri());
    let server = ai_gateway::gateway::GatewayServer::new(config, None)
        .await
        .expect("gateway starts");
    let app = server.build_router();

    let (status, body) = post_decision(app, "jev-1.13.0").await;
    assert_eq!(
        status,
        StatusCode::BAD_GATEWAY,
        "keyless candidate cannot serve traffic, body: {body}"
    );

    // Zero upstream requests: wiremock recorded nothing at all.
    let received = mock
        .received_requests()
        .await
        .expect("wiremock request recording");
    assert!(
        received.is_empty(),
        "keyless provider must never be called upstream, got {received:?}"
    );

    // The response aggregate names the auth failure.
    assert_eq!(
        body["error"]["attempts"][0]["error_class"],
        json!("auth"),
        "the aggregated error must carry the auth class, body: {body}"
    );

    // The ledger outcome row for the failed try is auth-class and 502.
    let rows = server
        .state
        .logger
        .query(LogFilter::default())
        .expect("ledger query succeeds");
    let auth_rows: Vec<&ai_gateway::logger::LogEntry> = rows
        .iter()
        .filter(|row| row.error_class.as_deref() == Some("auth"))
        .collect();
    assert_eq!(
        auth_rows.len(),
        1,
        "one auth-class ledger row expected, rows: {rows:?}, body: {body}"
    );
    assert_eq!(auth_rows[0].provider, "keyless-jev");
    assert_eq!(auth_rows[0].status_code, 502, "row: {:?}", auth_rows[0]);
}

// ---------------------------------------------------------------------------
// Req 24.4 (F-37): garbage ciphertext -> undecryptable status
// ---------------------------------------------------------------------------

/// A provider stored with garbage ciphertext reports
/// `api_key_status: "undecryptable"` and `api_key_configured: false`.
#[tokio::test]
async fn garbage_ciphertext_reports_undecryptable_key_status() {
    let mut config = demo_config("f37-demo", "http://127.0.0.1:9/v1");
    config.providers[0].api_key_env = None;
    config.providers[0].api_key_encrypted = Some("enc-v2:garbage-ciphertext".to_string());
    let server = ai_gateway::gateway::GatewayServer::new(config, None)
        .await
        .expect("gateway starts");

    let (status, body) = get_json(server.build_router(), "/admin/config").await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let entry = body["providers"]
        .as_array()
        .expect("providers array in config response")
        .iter()
        .find(|provider| provider["name"] == json!("f37-demo"))
        .expect("f37-demo present in the response");
    assert_eq!(
        entry["api_key_status"],
        json!("undecryptable"),
        "status must flag the stored-but-undecryptable key, entry: {entry}"
    );
    assert_eq!(
        entry["api_key_configured"],
        json!(false),
        "an undecryptable key must not count as configured, entry: {entry}"
    );
}

// ---------------------------------------------------------------------------
// Req 24.5 (F-38): foreign ciphertext -> undecryptable status
// ---------------------------------------------------------------------------

/// A config imported with ciphertext encrypted under a DIFFERENT master key
/// (machine-binding export/import) reports undecryptable status.
#[tokio::test]
async fn foreign_ciphertext_reports_undecryptable_key_status() {
    // Encrypt under a foreign key the runtime never loaded.
    let foreign_key = [42u8; 32];
    let envelope = encrypt_for_purpose_with_key(
        &foreign_key,
        "provider_key",
        "sk-demo-f38-foreign-0123456789abcdef",
    )
    .expect("foreign envelope encrypts");

    let mut config = demo_config("f38-demo", "http://127.0.0.1:9/v1");
    config.providers[0].api_key_env = None;
    config.providers[0].api_key_encrypted = Some(envelope);
    let server = ai_gateway::gateway::GatewayServer::new(config, None)
        .await
        .expect("gateway starts");

    let (provider, status_body) = {
        let (status, body) = get_json(server.build_router(), "/admin/config").await;
        assert_eq!(status, StatusCode::OK, "body: {body}");
        let entry = body["providers"]
            .as_array()
            .expect("providers array in config response")
            .iter()
            .find(|provider| provider["name"] == json!("f38-demo"))
            .expect("f38-demo present in the response")
            .clone();
        (entry, body)
    };
    assert_eq!(
        provider["api_key_status"],
        json!("undecryptable"),
        "foreign ciphertext must be flagged undecryptable, body: {status_body}"
    );
    assert_eq!(
        provider["api_key_configured"],
        json!(false),
        "foreign ciphertext must not count as configured, body: {status_body}"
    );
}

// ---------------------------------------------------------------------------
// Req 24.6 (F-39): master-key rotation fails closed for VK/OAuth secrets
// ---------------------------------------------------------------------------

/// Secrets encrypted under an old master key do NOT decrypt after rotation:
/// decrypting with a fresh key returns an error, never the plaintext.
#[test]
fn rotated_master_key_fails_closed_for_virtual_key_and_oauth_secrets() {
    let old_key = [7u8; 32];
    let new_key = [9u8; 32];

    // Simulate the rotation: encrypt under the old key, decrypt with the new.
    for purpose in ["virtual_key", "oauth_token"] {
        let plaintext = format!("sk-demo-f39-{purpose}-0123456789abcdef");
        let ciphertext = encrypt_for_purpose_with_key(&old_key, purpose, &plaintext)
            .expect("old-key envelope encrypts");

        let decrypted = decrypt_for_purpose_with_key(&new_key, purpose, &ciphertext);
        assert!(
            decrypted.is_err(),
            "{purpose}: rotated key must fail closed, got {:?}",
            decrypted.ok()
        );

        // Control: the SAME envelope still decrypts under the original key,
        // proving the ciphertext is intact and only the rotated key fails.
        assert_eq!(
            decrypt_for_purpose_with_key(&old_key, purpose, &ciphertext)
                .ok()
                .as_deref(),
            Some(plaintext.as_str()),
            "{purpose}: original key must still decrypt its own envelope"
        );
    }
}

// ---------------------------------------------------------------------------
// Req 24.7 (F-40): redacted-at-rest snapshot restore is refused
// ---------------------------------------------------------------------------

/// A `redacted_at_rest` config-history snapshot refuses restore and the
/// refusal names the affected keys. The snapshot is seeded the way the
/// store's own remediation path persists it (direct row insert with
/// `redacted_at_rest = 1` and a redacted payload).
#[test]
fn redacted_at_rest_snapshot_restore_is_refused_and_names_keys() {
    use ai_gateway::config_history::{HistoryStore, HistoryStoreError};

    let dir = tempfile::tempdir().expect("temp history dir");
    let db_path = dir.path().join("history.db");

    // Opening the store first creates the schema.
    drop(HistoryStore::new(&db_path).expect("history store opens"));

    let yaml = "server:\n  host: 127.0.0.1\n  port: 18082\nproviders:\n  - name: f40-demo\n    type: openai\n    base_url: http://127.0.0.1:9/v1\n    api_key_env: '[configured]'\n    manual_models:\n      - demo-model\n";

    // Seed a redacted-at-rest snapshot directly, mirroring the store's
    // capture-time redaction fallback (`redacted_key_paths` flags the
    // `[configured]` placeholder, so the refusal names the key).
    let conn = rusqlite::Connection::open(&db_path).expect("db opens");
    conn.execute(
        "INSERT INTO config_snapshots
         (created_at, source, payload_encrypted, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path)
         VALUES (?1, 'api-save', ?2, ?3, ?4, '[]', 1, NULL, '')",
        rusqlite::params![
            chrono::Utc::now().timestamp(),
            yaml,
            "0".repeat(64),
            yaml.len() as i64,
        ],
    )
    .expect("redacted snapshot row inserts");
    let snapshot_id = conn.last_insert_rowid();
    drop(conn);

    // The refusal must surface from a freshly-opened store over the same DB.
    let store = HistoryStore::new(&db_path).expect("history store reopens");
    match store.fetch_decrypted(snapshot_id) {
        Err(HistoryStoreError::RedactedAtRest { keys, .. }) => {
            assert!(
                keys.contains("api_key"),
                "refusal must name the affected key, got: {keys}"
            );
        }
        other => panic!("expected RedactedAtRest, got {other:?}"),
    }

    // The snapshot stays listed and inspectable; only the payload read is refused.
    assert!(
        store
            .get_snapshot_meta(snapshot_id)
            .expect("meta reads")
            .expect("snapshot exists")
            .redacted_at_rest,
        "the snapshot must remain visible with its redacted flag"
    );
}

// ---------------------------------------------------------------------------
// Log cleanup endpoints (Task 3 scope)
// ---------------------------------------------------------------------------

/// Seeded ledger rows are erased by trace id and by the retention cleanup.
#[tokio::test]
async fn log_cleanup_and_trace_delete_endpoints_remove_seeded_rows() {
    let dir = tempfile::tempdir().expect("temp log dir");
    let db_path = dir.path().join("logs.db");

    // Build the gateway first so its logger owns the DB, then seed rows
    // through the same logger the endpoints act on (single-writer lock).
    let mut config = demo_config("cleanup-demo", "http://127.0.0.1:9/v1");
    config.logging.database_path = db_path.to_string_lossy().to_string();
    config.logging.retention_days = 1;
    let server = ai_gateway::gateway::GatewayServer::new(config, None)
        .await
        .expect("gateway starts");
    let app = server.build_router();

    let seeded_trace = "trace-demo-cleanup-1";
    server
        .state
        .logger
        .log(common::sample_log_entry(
            seeded_trace,
            chrono::Utc::now().timestamp(),
            "cleanup-demo",
            "demo-model",
            0.0,
            common::LogEntryOverrides::default(),
        ))
        .expect("seed log row enqueues");

    // Sanity: the row exists before the endpoint runs.
    let before = server
        .state
        .logger
        .query(LogFilter {
            trace_id: Some(seeded_trace.to_string()),
            ..Default::default()
        })
        .expect("pre-delete query succeeds");
    assert_eq!(before.len(), 1, "seeded row exists before delete");

    // DELETE by trace id removes exactly the matching rows.
    let (status, body) = delete_logs_by_trace(app.clone(), seeded_trace).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    let after_delete = server
        .state
        .logger
        .query(LogFilter {
            trace_id: Some(seeded_trace.to_string()),
            ..Default::default()
        })
        .expect("post-delete query succeeds");
    assert!(
        after_delete.is_empty(),
        "trace rows must be gone, got {after_delete:?}"
    );

    // Seed a second row aged past the 1-day retention window; the FIFO
    // writer command channel makes it durable before the cleanup command
    // runs, so cleanup must delete exactly this row.
    let aged_trace = "trace-demo-cleanup-aged";
    server
        .state
        .logger
        .log(common::sample_log_entry(
            aged_trace,
            chrono::Utc::now().timestamp() - 3 * 24 * 60 * 60,
            "cleanup-demo",
            "demo-model",
            0.0,
            common::LogEntryOverrides::default(),
        ))
        .expect("aged log row enqueues");

    // POST /admin/logs/cleanup returns {deleted: n}.
    let (status, body) = post_log_cleanup(app).await;
    assert_eq!(status, StatusCode::OK, "body: {body}");
    assert_eq!(
        body.get("deleted").and_then(Value::as_u64),
        Some(1),
        "cleanup must delete exactly the one aged row, got {body}"
    );

    // The aged row is gone from the ledger.
    let aged_after = server
        .state
        .logger
        .query(LogFilter {
            trace_id: Some(aged_trace.to_string()),
            ..Default::default()
        })
        .expect("post-cleanup query succeeds");
    assert!(
        aged_after.is_empty(),
        "aged row must be erased by retention cleanup, got {aged_after:?}"
    );
}
