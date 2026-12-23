//! Integration tests for the master-key-kms-rotation spec (Task 9).
//!
//! Covers the end-to-end rotation and KMS-mode scenarios from the design's
//! Testing Strategy (Integration): full rotation through the admin endpoint,
//! legacy-key upgrade plus first rotation, KMS mode (wrapped at-rest key
//! file, fail-fast startup, config-driven mode migration), rotation timing,
//! log/API redaction, and the concurrent-rotation 409 contract.
//!
//! Isolation model: this file is its OWN `[[test]]` target (see
//! crates/ai-gateway/Cargo.toml), because it sets the process-global
//! `AI_GATEWAY_DATA_DIR` to per-test temp directories. The master-key
//! directory is resolved from that variable at call time, so sharing a
//! process with the main suite would let other files' `GatewayServer`
//! builds race these tests' key files. Each run restores the variable on
//! every exit path via `common::EnvVarGuard` and takes a process-wide
//! lock ([`rotation_env_lock`]) so the tests within this target serialize
//! their env mutations. Every file the tests assert on lives inside the
//! test's own temp data dir.
//!
//! The fake KMS used here is NOT localstack: `secrets::kms::test_support` is
//! `#[cfg(test)]`-gated (unit builds only), so the KMS scenarios drive the
//! real `KmsWrapper` against a local wiremock server through the SDK's
//! test-only endpoint override (`AI_GATEWAY_KMS_ENDPOINT_URL`). The fake
//! round-trips ciphertext blobs and records every call so the tests can
//! assert on KMS traffic. No new dependencies.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};

use ai_gateway::config::{Config, KmsConfig};
use ai_gateway::gateway::GatewayServer;
use ai_gateway::secrets;
use axum::body::Body;
use axum::http::{Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

mod common;

// ---------------------------------------------------------------------------
// Process-global state guards
// ---------------------------------------------------------------------------

/// Serializes every test in this file. `tests/common` ships no general
/// env-mutating lock (only `child_spawn_lock`, which guards `PATH` swaps
/// and child spawns), so this file-local lock is the serializer for the
/// globals THESE tests mutate:
///
/// * `AI_GATEWAY_DATA_DIR` — the master-key directory, re-read per call.
///   The suite's other in-process files never set it: `admin_endpoint_coverage`
///   and the secrets tests use `*_with_key` seams precisely to avoid it, and
///   the only other `AI_GATEWAY_DATA_DIR` mutators (`github_copilot_*`) run
///   in their own `[[test]]` binaries (separate processes), so they cannot
///   race this file.
/// * `AI_GATEWAY_KMS_ENDPOINT_URL` / `AWS_*` — read by the AWS SDK's
///   test-only endpoint override; no other suite file sets them.
/// * the `secrets` master-key cache and the KMS factory cell — both keyed
///   on the resolved data-dir path, which this lock pins per test.
fn rotation_env_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Resets the process-wide KMS factory cell to local mode when dropped —
/// on EVERY exit path including assertion panics — mirroring the unit
/// tests' `FactoryGuard` in `secrets/kms.rs`. Without this, a panicking KMS
/// assertion would leak an armed factory (pointing at a dead wiremock
/// endpoint) into the rest of the suite process.
struct KmsFactoryGuard;

impl KmsFactoryGuard {
    /// Arm the factory for `config` and reset it on drop.
    fn arm(config: &KmsConfig) -> Self {
        secrets::configure_from_config(config);
        Self
    }
}

impl Drop for KmsFactoryGuard {
    fn drop(&mut self) {
        secrets::configure_from_config(&KmsConfig::default());
    }
}

/// A per-test isolated master-key directory with `AI_GATEWAY_DATA_DIR`
/// pointed at it for the guard's lifetime.
struct DataDir {
    _env: common::EnvVarGuard,
    dir: PathBuf,
}

impl DataDir {
    fn new() -> Self {
        let dir = tempfile::tempdir()
            .expect("temp data dir")
            .keep();
        std::fs::create_dir_all(&dir).expect("data dir creatable");
        let env = common::EnvVarGuard::new(
            "AI_GATEWAY_DATA_DIR",
            &dir.to_string_lossy(),
        );
        Self { _env: env, dir }
    }

    fn master_key(&self) -> PathBuf {
        self.dir.join("master.key")
    }

    /// Every `master.key*` entry in the data dir (the key file plus any
    /// sidecar/backup/temp file a regression might introduce).
    fn master_key_files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.dir)
            .expect("data dir readable")
            .map(|entry| {
                entry
                    .expect("dir entry")
                    .file_name()
                    .to_string_lossy()
                    .into_owned()
            })
            .filter(|name| name.starts_with("master.key"))
            .collect();
        names.sort();
        names
    }
}

// ---------------------------------------------------------------------------
// Config / server helpers
// ---------------------------------------------------------------------------

/// Minimal gateway config with `provider_count` providers, each carrying a
/// REAL `encrypt_provider_secret` envelope for its API key, one model group,
/// and databases isolated into a temp dir.
fn rotation_config(provider_count: usize) -> Config {
    let mut config: Config = serde_json::from_value(json!({
        "server": { "host": "127.0.0.1", "port": 18080 },
        "providers": [],
        "model_groups": [{
            "name": "demo",
            "models": [{ "provider": "rot-0", "model": "demo-model" }],
        }],
    }))
    .expect("rotation config deserializes");

    let mut providers = Vec::with_capacity(provider_count);
    for index in 0..provider_count {
        let mut provider: ai_gateway::config::Provider = serde_json::from_value(json!({
            "name": format!("rot-{index}"),
            "type": "openai",
            "base_url": "http://127.0.0.1:9/v1",
            "manual_models": ["demo-model"],
        }))
        .expect("provider deserializes");
        provider.api_key_encrypted = Some(
            secrets::encrypt_provider_secret(&format!("sk-rotation-plain-{index}-0123456789abcdef"))
                .expect("provider key encrypts under the isolated master key"),
        );
        providers.push(provider);
    }
    config.providers = providers;

    config.retry.max_retries_per_provider = 0;
    config.retry.backoff_sequence_seconds = vec![1];
    common::isolate_databases(&mut config);
    // The rotation/conflict counters are asserted through /metrics.
    config.prometheus = Some(ai_gateway::config::PrometheusConfig {
        enabled: true,
        path: "/metrics".to_string(),
    });
    config
}

/// Persist `config` as the gateway's config file and start a gateway wired
/// to it (config-history capture + rotation save-apply need a real path).
async fn start_gateway(config: &Config, dir: &DataDir) -> (GatewayServer, PathBuf) {
    let config_path = dir.dir.join("config.yaml");
    let yaml = serde_yaml::to_string(config).expect("config serializes");
    std::fs::write(&config_path, yaml).expect("config file writes");
    let server = GatewayServer::new(config.clone(), Some(config_path.clone()))
        .await
        .expect("gateway starts");
    (server, config_path)
}

async fn oneshot_json(app: Router, request: Request<Body>) -> (StatusCode, Value) {
    let response = app
        .oneshot(request)
        .await
        .expect("router answers the request");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 4 * 1024 * 1024)
        .await
        .expect("response body buffers");
    let body = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, body)
}

async fn oneshot_text(app: Router, request: Request<Body>) -> (StatusCode, String) {
    let response = app
        .oneshot(request)
        .await
        .expect("router answers the request");
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 8 * 1024 * 1024)
        .await
        .expect("response body buffers");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn post_rotate(app: Router) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("POST")
            .uri("/admin/secrets/rotate-key")
            .header("content-type", "application/json")
            .header("x-requested-with", "XMLHttpRequest")
            .body(Body::from("{}"))
            .expect("rotate request builds"),
    )
    .await
}

async fn get_key_status(app: Router) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("GET")
            .uri("/admin/secrets/key-status")
            .header("x-requested-with", "XMLHttpRequest")
            .body(Body::empty())
            .expect("status request builds"),
    )
    .await
}

async fn get_admin_config(app: Router) -> Value {
    let (status, body) = oneshot_json(
        app,
        Request::builder()
            .method("GET")
            .uri("/admin/config")
            .header("x-requested-with", "XMLHttpRequest")
            .body(Body::empty())
            .expect("config GET builds"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "admin config GET succeeds: {body}");
    body
}

async fn put_admin_config(app: Router, body: &Value) -> (StatusCode, Value) {
    oneshot_json(
        app,
        Request::builder()
            .method("PUT")
            .uri("/admin/config")
            .header("content-type", "application/json")
            .header("x-requested-with", "XMLHttpRequest")
            .body(Body::from(body.to_string()))
            .expect("config PUT builds"),
    )
    .await
}

// ---------------------------------------------------------------------------
// Key-file parsing helpers (the on-disk contract, not the internal type)
// ---------------------------------------------------------------------------

/// Parse the body of an `obey-key-v1:<json>` key file.
fn parse_versioned_key_file(path: &Path) -> Value {
    let raw = std::fs::read_to_string(path).expect("key file readable");
    let json = raw
        .strip_prefix("obey-key-v1:")
        .unwrap_or_else(|| panic!("key file is versioned, got: {raw:?}"));
    serde_json::from_str(json).expect("key file JSON parses")
}

fn version_numbers(key_file: &Value) -> Vec<u64> {
    let mut versions: Vec<u64> = key_file["versions"]
        .as_array()
        .expect("versions array")
        .iter()
        .map(|entry| entry["version"].as_u64().expect("version number"))
        .collect();
    versions.sort_unstable();
    versions
}

// ---------------------------------------------------------------------------
// Fake KMS (wiremock) — the SDK's test-only endpoint override drives the
// real KmsWrapper at a local mock instead of localstack.
// ---------------------------------------------------------------------------

const KMS_KEY_ID: &str = "alias/obey-test-master-key";

/// Wiremock-backed KMS: `Encrypt` returns `plaintext` xor-ed with a tag and
/// base64'd (reversible, so `Decrypt` can invert it), and every request is
/// recorded so tests can count KMS calls.
struct FakeKms {
    _server: MockServer,
    _endpoint_env: common::EnvVarGuard,
    _creds: Vec<common::EnvVarGuard>,
}

impl FakeKms {
    async fn start() -> Self {
        let server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/"))
            .respond_with(|request: &wiremock::Request| {
                let target = request
                    .headers
                    .get("x-amz-target")
                    .map(|value| value.to_str().unwrap_or(""))
                    .unwrap_or("");
                let body: Value = serde_json::from_slice(&request.body).unwrap_or(Value::Null);
                let field = if target.ends_with("Encrypt") {
                    "Plaintext"
                } else {
                    "CiphertextBlob"
                };
                let input = body
                    .get(field)
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let decoded = decode_kms_base64(&input);
                let output = if target.ends_with("Encrypt") {
                    decoded
                        .iter()
                        .map(|byte| byte ^ 0xA5)
                        .collect::<Vec<u8>>()
                } else {
                    decoded
                        .iter()
                        .map(|byte| byte ^ 0xA5)
                        .collect::<Vec<u8>>()
                };
                let response_key = if target.ends_with("Encrypt") {
                    "CiphertextBlob"
                } else {
                    "Plaintext"
                };
                ResponseTemplate::new(200).set_body_json(
                    json!({ response_key: encode_kms_base64(&output), "KeyId": KMS_KEY_ID }),
                )
            })
            .mount(&server)
            .await;

        let endpoint_env =
            common::EnvVarGuard::new("AI_GATEWAY_KMS_ENDPOINT_URL", &server.uri());
        let creds = vec![
            common::EnvVarGuard::new("AWS_ACCESS_KEY_ID", "test-access-key"),
            common::EnvVarGuard::new("AWS_SECRET_ACCESS_KEY", "test-secret-key"),
            common::EnvVarGuard::new("AWS_REGION", "us-east-1"),
        ];

        Self {
            _server: server,
            _endpoint_env: endpoint_env,
            _creds: creds,
        }
    }

    async fn kms_calls(&self) -> usize {
        self._server.received_requests().await.unwrap_or_default().len()
    }
}

fn encode_kms_base64(bytes: &[u8]) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn decode_kms_base64(value: &str) -> Vec<u8> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(value)
        .unwrap_or_default()
}

fn kms_config(enabled: bool) -> KmsConfig {
    serde_json::from_value(json!({ "enabled": enabled, "key_id": KMS_KEY_ID }))
        .expect("kms config deserializes")
}

// ---------------------------------------------------------------------------
// Req 2.1 / 2.2 / 3.4 / 4.1 / 4.2 / 4.7: full rotation end to end
// ---------------------------------------------------------------------------

/// Full rotation through `POST /admin/secrets/rotate-key`: every config
/// secret is re-encrypted onto the new version in ONE batched save-apply,
/// the saved YAML still decrypts, and the version census reports all
/// ciphertexts on the new version.
#[tokio::test]
async fn full_rotation_re_encrypts_every_secret_in_one_save_apply() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let config = rotation_config(4);
    let (server, config_path) = start_gateway(&config, &data_dir).await;

    let before_snapshots = server.state.config_history.list(0, 100).unwrap().1;
    let before_applied = server
        .state
        .config_history
        .latest_applied_hash()
        .unwrap()
        .unwrap_or_default();

    let app = server.build_router();
    let (status, report) = post_rotate(app).await;
    assert_eq!(status, StatusCode::OK, "rotation succeeds: {report}");
    let version_created = report["version_created"].as_u64().expect("version_created");
    assert!(
        version_created >= 2,
        "first rotation creates a new version, got {version_created}"
    );
    // Every config-held provider key plus every encrypted config-history
    // snapshot is re-encrypted onto the new version.
    let re_encrypted = report["secrets_re_encrypted"].as_u64().expect("secrets_re_encrypted");
    assert_eq!(
        re_encrypted,
        4 + before_snapshots as u64,
        "all provider keys and config snapshots re-encrypt: {report}"
    );
    assert_eq!(
        report["secrets_failed"].as_u64(),
        Some(0),
        "no blob fails: {report}"
    );

    // The persisted config still decrypts end to end.
    let reloaded =
        ai_gateway::config::load_and_validate_config(&config_path).expect("rotated config loads");
    for provider in &reloaded.providers {
        let plaintext = provider.resolve_api_key().expect("api key resolves");
        assert!(
            plaintext.starts_with("sk-rotation-plain-"),
            "decrypted key preserved for {}: {plaintext:?}",
            provider.name
        );
    }

    // Every config ciphertext now sits on the new version.
    let (status, key_status) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "key-status succeeds: {key_status}");
    assert_eq!(key_status["format"], "versioned", "{key_status}");
    assert_eq!(
        key_status["current_version"].as_u64(),
        Some(version_created),
        "{key_status}"
    );
    let on_version = key_status["secrets_on_version"]
        .as_object()
        .expect("secrets_on_version object");
    assert_eq!(
        on_version.get(&version_created.to_string()),
        Some(&json!(4)),
        "all four secrets on v{version_created}: {key_status}"
    );
    assert_eq!(
        on_version.len(),
        1,
        "no ciphertext left on a retired version: {key_status}"
    );

    // Exactly ONE save-apply: the pre-rotation bytes are byte-identical to
    // the snapshot startup captured, so the rotation's own capture dedups
    // (no new row) while the applied hash advances. A second save-apply
    // would capture the rotated bytes under a new hash and add a row.
    let after_snapshots = server.state.config_history.list(0, 100).unwrap().1;
    assert_eq!(
        after_snapshots,
        before_snapshots,
        "rotation performs a single batched save-apply (snapshot rows {} -> {})",
        before_snapshots,
        after_snapshots
    );
    let after_applied = server
        .state
        .config_history
        .latest_applied_hash()
        .unwrap()
        .unwrap_or_default();
    assert_ne!(
        before_applied, after_applied,
        "the single save-apply recorded a new applied hash"
    );
}

// ---------------------------------------------------------------------------
// Req 2.2 / 3.4: legacy raw-base64 key upgrade plus first rotation
// ---------------------------------------------------------------------------

/// A legacy raw-base64 `master.key` loads as version 1 without being
/// rewritten, then the first rotation converts it in place: version 1 is
/// retained inside the versioned file, no sidecar file appears, and the
/// secrets sealed under the legacy key still decrypt.
#[tokio::test]
async fn legacy_key_upgrades_to_versioned_file_on_first_rotation() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();

    // Seed a legacy raw-base64 key file: 32 bytes, base64, single line.
    let legacy_key = [0x42_u8; 32];
    std::fs::write(
        data_dir.master_key(),
        format!("{}\n", encode_kms_base64(&legacy_key)),
    )
    .expect("legacy key file writes");

    // Seed a provider secret sealed under the legacy key.
    let mut config = rotation_config(0);
    let mut provider: ai_gateway::config::Provider = serde_json::from_value(json!({
        "name": "legacy-provider",
        "type": "openai",
        "base_url": "http://127.0.0.1:9/v1",
        "manual_models": ["demo-model"],
    }))
    .expect("provider deserializes");
    provider.api_key_encrypted = Some(
        secrets::encrypt_provider_secret_with_key(&legacy_key, "sk-legacy-plain-0123456789abcdef")
            .expect("legacy envelope encrypts"),
    );
    config.providers = vec![provider];

    let legacy_bytes = std::fs::read(data_dir.master_key()).expect("legacy bytes readable");
    let (server, _config_path) = start_gateway(&config, &data_dir).await;
    let startup_snapshots = server.state.config_history.list(0, 100).unwrap().1 as u64;

    // Loading the legacy key must NOT rewrite the file.
    assert_eq!(
        std::fs::read(data_dir.master_key()).expect("key file readable"),
        legacy_bytes,
        "loading a legacy key leaves the file untouched"
    );
    assert_eq!(
        secrets::decrypt_provider_secret(
            config.providers[0].api_key_encrypted.as_deref().unwrap()
        )
        .expect("legacy-sealed secret decrypts after load"),
        "sk-legacy-plain-0123456789abcdef"
    );

    let (status, report) = post_rotate(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "first rotation succeeds: {report}");
    assert_eq!(report["version_created"].as_u64(), Some(2), "{report}");
    assert_eq!(
        report["secrets_re_encrypted"].as_u64(),
        Some(1 + startup_snapshots),
        "{report}"
    );

    // In-file legacy retention: version 1 is still present.
    let key_file = parse_versioned_key_file(&data_dir.master_key());
    assert_eq!(
        version_numbers(&key_file),
        vec![1, 2],
        "legacy material retained as version 1: {key_file}"
    );

    // No sidecar/backup file: exactly one master.key* entry.
    assert_eq!(
        data_dir.master_key_files(),
        vec!["master.key".to_string()],
        "rotation converts the legacy file in place"
    );

    // Old secrets still decrypt (retained version 1).
    assert_eq!(
        secrets::decrypt_provider_secret(
            config.providers[0].api_key_encrypted.as_deref().unwrap()
        )
        .expect("legacy-sealed secret still decrypts after rotation"),
        "sk-legacy-plain-0123456789abcdef"
    );

    // ... and the re-encrypted secret decrypts too.
    let (status, key_status) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{key_status}");
    assert_eq!(key_status["format"], "versioned", "{key_status}");
    assert_eq!(key_status["current_version"].as_u64(), Some(2), "{key_status}");
}

// ---------------------------------------------------------------------------
// Req 4.1 / 4.2 / 4.4 / 4.7: KMS mode
// ---------------------------------------------------------------------------

/// KMS mode keeps the key file all-wrapped (no base64 key material on
/// disk), secrets still decrypt, and the request path makes no KMS calls
/// after load (the key stays in process memory).
#[tokio::test]
async fn kms_mode_keeps_key_file_wrapped_and_decrypts_without_kms_calls() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let kms = FakeKms::start().await;
    let _factory = KmsFactoryGuard::arm(&kms_config(true));

    // Seed a provider secret before the gateway starts so the rotation has
    // real work; the master key is created (and wrapped) on first use.
    let mut config = rotation_config(0);
    let mut provider: ai_gateway::config::Provider = serde_json::from_value(json!({
        "name": "kms-provider",
        "type": "openai",
        "base_url": "http://127.0.0.1:9/v1",
        "manual_models": ["demo-model"],
    }))
    .expect("provider deserializes");
    provider.api_key_encrypted = Some(
        secrets::encrypt_provider_secret("sk-kms-plain-0123456789abcdef")
            .expect("secret encrypts under the wrapped master key"),
    );
    config.providers = vec![provider];
    config.secrets.master_key.kms = kms_config(true);

    let (server, _config_path) = start_gateway(&config, &data_dir).await;
    let kms_snapshots = server.state.config_history.list(0, 100).unwrap().1 as u64;

    // A freshly created key file starts in local mode even with KMS armed:
    // the mode flip is the migration hook's job (the same hook the config
    // save path drives). Flip it, then observe KMS traffic.
    secrets::migrate_key_file_mode(true).expect("key file wraps under the fake KMS");
    let calls_after_wrap = kms.kms_calls().await;
    assert!(
        calls_after_wrap > 0,
        "wrapping the key file went through the fake KMS"
    );

    // Decrypt paths hit the in-memory key, never KMS.
    for _ in 0..5 {
        assert_eq!(
            secrets::decrypt_provider_secret(
                config.providers[0].api_key_encrypted.as_deref().unwrap()
            )
            .expect("secret decrypts in KMS mode"),
            "sk-kms-plain-0123456789abcdef"
        );
    }
    assert_eq!(
        kms.kms_calls().await,
        calls_after_wrap,
        "decryption after load makes no KMS calls"
    );

    // Rotation stays wrapped: every version carries `wrapped`, none `key`.
    let (status, report) = post_rotate(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "KMS-mode rotation succeeds: {report}");
    assert_eq!(
        report["secrets_re_encrypted"].as_u64(),
        Some(1 + kms_snapshots),
        "{report}"
    );

    let key_file = parse_versioned_key_file(&data_dir.master_key());
    let versions = key_file["versions"].as_array().expect("versions array");
    assert!(!versions.is_empty(), "key file has versions");
    for entry in versions {
        assert!(
            entry["key"].as_str().is_none(),
            "no plaintext key material in a KMS-mode file: {entry}"
        );
        let wrapped = entry["wrapped"].as_str().expect("version carries a wrapped blob");
        assert!(
            !wrapped.is_empty(),
            "wrapped blob is non-empty: {entry}"
        );
    }

    // The rotated secret still decrypts, and still without extra KMS calls
    // beyond the rotation's own wrap/unwrap round-trips.
    let calls_after_rotation = kms.kms_calls().await;
    assert_eq!(
        secrets::decrypt_provider_secret(
            config.providers[0].api_key_encrypted.as_deref().unwrap()
        )
        .expect("secret decrypts after KMS-mode rotation"),
        "sk-kms-plain-0123456789abcdef"
    );
    assert_eq!(
        kms.kms_calls().await,
        calls_after_rotation,
        "post-rotation decryption makes no KMS calls"
    );

    // Key-status reports KMS state without leaking wrapped blobs.
    let (status, key_status) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{key_status}");
    assert_eq!(key_status["kms"]["enabled"], json!(true), "{key_status}");
    assert_eq!(key_status["kms"]["key_id"], json!(KMS_KEY_ID), "{key_status}");
    assert!(
        !key_status.to_string().contains("wrapped"),
        "key-status never exposes wrapped blobs: {key_status}"
    );
}

/// Fail-fast startup: a KMS-mode config whose key file cannot be unwrapped
/// surfaces the error instead of silently falling back.
#[tokio::test]
async fn kms_startup_fails_fast_when_unwrap_fails() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();

    // A key file that claims KMS wrapping but was wrapped by another
    // install: unwrapping it must fail closed.
    let foreign = json!({
        "install_id": "0000000000000000",
        "versions": [{
            "version": 1,
            "created_at": 1,
            "retired_at": null,
            "wrapped": encode_kms_base64(b"not-a-real-kms-blob"),
        }],
    });
    std::fs::write(
        data_dir.master_key(),
        format!("obey-key-v1:{foreign}"),
    )
    .expect("wrapped key file writes");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "__type": "AccessDeniedException",
            "message": "The ciphertext was encrypted under a different context",
        })))
        .mount(&server)
        .await;

    let _endpoint_env =
        common::EnvVarGuard::new("AI_GATEWAY_KMS_ENDPOINT_URL", &server.uri());
    let _creds = vec![
        common::EnvVarGuard::new("AWS_ACCESS_KEY_ID", "test-access-key"),
        common::EnvVarGuard::new("AWS_SECRET_ACCESS_KEY", "test-secret-key"),
        common::EnvVarGuard::new("AWS_REGION", "us-east-1"),
    ];

    let mut config = rotation_config(0);
    config.secrets.master_key.kms = kms_config(true);
    // GatewayServer::new arms the factory from the config; the guard
    // resets it on every exit path (this test EXPECTS startup to fail).
    let _factory = KmsFactoryGuard::arm(&kms_config(true));

    let startup = GatewayServer::new(config, Some(data_dir.dir.join("config.yaml"))).await;
    let message = match startup {
        Ok(_server) => panic!("startup must fail fast when the wrapped key cannot be unwrapped"),
        Err(error) => error.to_string(),
    };
    assert!(
        message.contains("KMS") || message.contains("master key"),
        "the startup error names the master-key failure: {message}"
    );
}

/// Config-driven mode migration: toggling `secrets.master_key.kms.enabled`
/// through `PUT /admin/config` re-encodes the key file in place, without a
/// restart and without a rotation.
#[tokio::test]
async fn admin_config_toggle_flips_key_file_mode_without_restart() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    // Keeps the fake KMS endpoint + credentials env alive for the test.
    let _kms = FakeKms::start().await;
    // The admin handler arms the factory when KMS is enabled; the guard
    // resets it to local mode on every exit path.
    let _factory = KmsFactoryGuard::arm(&kms_config(false));
    let mut config = rotation_config(0);
    let mut provider: ai_gateway::config::Provider = serde_json::from_value(json!({
        "name": "migrate-provider",
        "type": "openai",
        "base_url": "http://127.0.0.1:9/v1",
        "manual_models": ["demo-model"],
    }))
    .expect("provider deserializes");
    provider.api_key_encrypted = Some(
        secrets::encrypt_provider_secret("sk-migrate-plain-0123456789abcdef")
            .expect("secret encrypts in local mode"),
    );
    config.providers = vec![provider];
    let (server, config_path) = start_gateway(&config, &data_dir).await;

    // Local mode: versioned file carries `key`, and `wrapped` is null.
    let local_file = parse_versioned_key_file(&data_dir.master_key());
    assert!(
        local_file["versions"][0]["key"].as_str().is_some(),
        "local mode stores key material: {local_file}"
    );
    assert!(
        local_file["versions"][0]["wrapped"].as_str().is_none(),
        "local mode stores no wrapped blob: {local_file}"
    );

    // Enable KMS through the admin config endpoint; the handler arms the
    // new factory and re-encodes the key file before it answers 200.
    let mut updated = get_admin_config(server.build_router()).await;
    updated["secrets"]["master_key"]["kms"] = json!({
        "enabled": true,
        "key_id": KMS_KEY_ID,
    });
    let (status, body) = put_admin_config(server.build_router(), &updated).await;
    assert_eq!(status, StatusCode::OK, "enabling KMS succeeds: {body}");

    let wrapped_file = parse_versioned_key_file(&data_dir.master_key());
    assert!(
        wrapped_file["versions"][0]["wrapped"].as_str().is_some(),
        "KMS mode stores a wrapped blob: {wrapped_file}"
    );
    assert!(
        wrapped_file["versions"][0]["key"].as_str().is_none(),
        "KMS mode drops plaintext key material: {wrapped_file}"
    );
    assert_eq!(
        std::fs::read_to_string(&config_path)
            .expect("config readable")
            .contains("enabled: true"),
        true,
        "the KMS toggle persisted to the config file"
    );

    // The secret still decrypts after the mode flip.
    assert_eq!(
        secrets::decrypt_provider_secret(
            config.providers[0].api_key_encrypted.as_deref().unwrap()
        )
        .expect("secret decrypts after wrap migration"),
        "sk-migrate-plain-0123456789abcdef"
    );

    // Disable KMS again: the file flips back to local mode.
    let mut updated = get_admin_config(server.build_router()).await;
    updated["secrets"]["master_key"]["kms"] = json!({ "enabled": false, "key_id": "" });
    let (status, body) = put_admin_config(server.build_router(), &updated).await;
    assert_eq!(status, StatusCode::OK, "disabling KMS succeeds: {body}");

    let unwrapped_file = parse_versioned_key_file(&data_dir.master_key());
    assert!(
        unwrapped_file["versions"][0]["key"].as_str().is_some(),
        "disabling KMS restores local key material: {unwrapped_file}"
    );
    assert!(
        unwrapped_file["versions"][0]["wrapped"].as_str().is_none(),
        "disabling KMS removes the wrapped blob: {unwrapped_file}"
    );
}

// ---------------------------------------------------------------------------
// Req 7.2 / 8.1: rotation timing budget
// ---------------------------------------------------------------------------

/// Functional half (default profile): rotating a modest secret census
/// (16 provider keys) succeeds and re-encrypts every secret and snapshot.
#[tokio::test]
async fn rotation_of_small_secret_census_re_encrypts_everything() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let config = rotation_config(16);
    let (server, _config_path) = start_gateway(&config, &data_dir).await;
    let timing_snapshots = server.state.config_history.list(0, 100).unwrap().1 as u64;

    let (status, report) = post_rotate(server.build_router()).await;

    assert_eq!(status, StatusCode::OK, "rotation succeeds: {report}");
    assert_eq!(
        report["secrets_re_encrypted"].as_u64(),
        Some(16 + timing_snapshots),
        "all sixteen secrets and snapshots re-encrypt: {report}"
    );
    assert_eq!(
        report["secrets_failed"].as_u64(),
        Some(0),
        "no blob fails: {report}"
    );
}

/// Wall-clock budget (spec Req 8.1: ≤ 100 secrets rotate within 5 seconds,
/// excluding KMS round-trips). Latency assertions are `#[ignore]`-gated per
/// AGENTS.md ("Performance / Latency Budget Tests") so a loaded CI machine
/// cannot flake the default suite; run with `--ignored`.
#[ignore]
#[tokio::test]
async fn rotation_of_small_secret_census_completes_within_budget() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let config = rotation_config(16);
    let (server, _config_path) = start_gateway(&config, &data_dir).await;
    let timing_snapshots = server.state.config_history.list(0, 100).unwrap().1 as u64;

    let started = std::time::Instant::now();
    let (status, report) = post_rotate(server.build_router()).await;
    let elapsed = started.elapsed();

    assert_eq!(status, StatusCode::OK, "rotation succeeds: {report}");
    assert_eq!(
        report["secrets_re_encrypted"].as_u64(),
        Some(16 + timing_snapshots),
        "all sixteen secrets and snapshots re-encrypt: {report}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(5),
        "rotation finished in {elapsed:?}, budget is 5s"
    );
}

// ---------------------------------------------------------------------------
// Req 8.3: no key material in API responses or on-disk artifacts
// ---------------------------------------------------------------------------

/// Rotation responses and key-status never carry key material or wrapped
/// blobs (the log-scan guarantee, asserted on the API surface because the
/// suite has no tracing-capture helper and adding one would need a new
/// dependency).
#[tokio::test]
async fn rotation_api_surfaces_never_leak_key_material() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let config = rotation_config(3);
    let (server, _config_path) = start_gateway(&config, &data_dir).await;

    let (status, report) = post_rotate(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{report}");
    let report_text = report.to_string();
    for needle in ["key", "wrapped", "nonce", "ciphertext"] {
        assert!(
            !report_text.contains(&format!("\"{needle}\"")),
            "rotation report has no {needle:?} field: {report_text}"
        );
    }
    assert!(
        !report_text.contains("sk-rotation-plain"),
        "rotation report has no plaintext secret: {report_text}"
    );

    let (status, key_status) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{key_status}");
    let status_text = key_status.to_string();
    for needle in ["\"key\"", "\"wrapped\"", "nonce", "ciphertext"] {
        assert!(
            !status_text.contains(needle),
            "key-status has no {needle} material: {status_text}"
        );
    }
    assert!(
        !status_text.contains("sk-rotation-plain"),
        "key-status has no plaintext secret: {status_text}"
    );

    // Metrics name counters only.
    let (status, metrics) = oneshot_text(
        server.build_router(),
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .expect("metrics request builds"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "metrics endpoint answers");
    assert!(
        metrics.contains("obey_api_master_key_rotations_total"),
        "metrics expose the rotation counter"
    );
    assert!(
        metrics.contains("obey_api_master_key_rotation_conflicts_total"),
        "metrics expose the conflict counter"
    );
    assert!(
        !metrics.contains("sk-rotation-plain"),
        "metrics carry no plaintext secret"
    );
}

// ---------------------------------------------------------------------------
// Req 8.1 / 8.3: concurrent rotation conflicts
// ---------------------------------------------------------------------------

/// A rotation triggered while the per-path rotation lock is held answers
/// 409 with the conflict payload, no double rotation happens, and the
/// conflict is counted. Deterministic (remediation R3, finding 1): instead
/// of racing two requests, the test holds the lock the same way a live
/// rotation does — mirroring the lib test
/// `admin::rotate_key_answers_409_while_rotation_in_progress` — so the
/// outcome never depends on machine speed.
#[tokio::test]
async fn concurrent_rotations_conflict_without_double_rotation() {
    let _lock = rotation_env_lock();
    let data_dir = DataDir::new();
    let config = rotation_config(3);
    let (server, _config_path) = start_gateway(&config, &data_dir).await;
    let conflict_snapshots = server.state.config_history.list(0, 100).unwrap().1 as u64;

    let (status, before) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{before}");
    let start_version = before["current_version"].as_u64().expect("start version");

    // Hold the rotation lock exactly like an in-progress rotation: load the
    // key (creates the per-path lock), lock it, record the start time.
    secrets::load_or_create_master_key().expect("master key loads");
    let key_path = secrets::master_key_path().expect("key path");
    let rotation_lock = secrets::rotation_lock(&key_path).expect("rotation lock");
    let held = rotation_lock.lock().await;
    let started_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_secs();
    secrets::set_rotation_started_at(&key_path, Some(started_at));

    // ONE request while the lock is held: must be refused with 409.
    let (status, loser) = post_rotate(server.build_router()).await;
    assert_eq!(status, StatusCode::CONFLICT, "must refuse overlap: {loser}");
    assert_eq!(loser["error"], "rotation in progress", "{loser}");
    assert_eq!(loser["requested_via"], "admin", "{loser}");
    let reported_start = loser["started_at"].as_u64().expect("started_at present");
    assert!(
        reported_start.abs_diff(started_at) <= 5,
        "409 reports the real lock-acquisition time: {loser}"
    );

    // Release the lock and clear the recorded start, exactly like the
    // pipeline's drop guards do when a rotation finishes.
    secrets::set_rotation_started_at(&key_path, None);
    drop(held);

    // A second rotation now succeeds and creates exactly one new version.
    let (status, winner) = post_rotate(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "rotation after release succeeds: {winner}");
    assert_eq!(
        winner["version_created"].as_u64(),
        Some(start_version + 1),
        "exactly one new version: {winner}"
    );
    assert_eq!(
        winner["secrets_re_encrypted"].as_u64(),
        Some(3 + conflict_snapshots),
        "the winner re-encrypted the whole census: {winner}"
    );

    let (status, after) = get_key_status(server.build_router()).await;
    assert_eq!(status, StatusCode::OK, "{after}");
    assert_eq!(
        after["current_version"].as_u64(),
        Some(start_version + 1),
        "the key file advanced exactly one version: {after}"
    );

    let key_file = parse_versioned_key_file(&data_dir.master_key());
    let versions = version_numbers(&key_file);
    assert_eq!(
        versions.last().copied(),
        Some(start_version + 1),
        "key file has exactly one new version: {versions:?}"
    );
    assert_eq!(
        versions.len(),
        start_version as usize + 1,
        "no extra versions appended: {versions:?}"
    );

    // The conflict is counted.
    let (status, metrics) = oneshot_text(
        server.build_router(),
        Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .expect("metrics request builds"),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let conflict_line = metrics
        .lines()
        .find(|line| line.starts_with("obey_api_master_key_rotation_conflicts_total"))
        .expect("conflict counter is exposed");
    let value = conflict_line
        .split_whitespace()
        .last()
        .and_then(|value| value.parse::<u64>().ok())
        .expect("counter value parses");
    assert_eq!(value, 1, "exactly one conflict counted: {conflict_line}");
}
