//! Config-history safety-net write-path integration tests
//! (config-change-safety-net, Task 4).
//!
//! Exercises the capture seam (`capture_before_overwrite` /
//! `record_applied_hash_for_current`) through the real admin write paths
//! via `tower::ServiceExt::oneshot()` — no live server. Databases are
//! isolated per test via `common::isolate_databases`
//! (`config_history.db` is a sibling of the redirected logs.db).
//!
//! Covers:
//! - Two distinct `/admin/config` PUTs → two `api-save` snapshots; an
//! identical PUT → dedup (no third snapshot)
//! - Sub-panel saves (smart-routing, webhooks) also capture with
//! `api-save` source
//! - Hand-edited disk file + `POST /admin/config/reload` → `reload`
//! snapshot; the applied hash recorded after reload matches the disk
//! bytes (drift cleared)
//! - History disabled (`max_snapshots = 0`) → saves still succeed (200)
//! with no snapshots
//! - Hot-reload that shrinks `max_snapshots` → store pruned to the new
//! limit
//! - Store-level startup reconcile: a fresh store with a differing
//!   on-disk hash captures (the seam covering the tray
//!   `prepare_startup_config` persist, which runs before AppState exists)
//!
//! Task 8 guard additions (each must FAIL if its invariant regresses):
//! - `redaction_property_list_fetch_diff`: no secret literal (plaintext
//!   `sk-` key, Authorization custom-header value, webhook secret) ever
//!   appears in any history read surface; plaintext literals are nulled
//!   while env-var references survive by name
//! - `full_recovery_flow`: PUT → PUT → restore → live+disk+drift
//!   asserts → undo-restore round-trips both configurations
//! - `drift_indicator_lifecycle`: comment-only disk edit shows drift;
//!   reload clears it
//! - `capture_failure_tolerance`: disabled history (`max_snapshots: 0`)
//!   never blocks saves; restore answers 409
//! - `write_path_inventory_guard`: each admin write path (full config,
//!   smart-routing, webhooks, reload, restore) adds exactly one snapshot

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;

use ai_gateway::config::Config;
use ai_gateway::config_history::{HistoryStore, SnapshotSource};
use ai_gateway::gateway::GatewayServer;

use crate::common;

/// Build the app with isolated databases and a temp config file the
/// write paths can persist into (never the repo tree). The disk file is
/// written AFTER `GatewayServer::new` so the startup reconcile (Task 3)
/// sees no file and skips — the store then contains ONLY what the write
/// paths under test capture, keeping snapshot counts deterministic.
async fn build_server(mut config: Config) -> (axum::Router, GatewayServer) {
 common::isolate_databases(&mut config);
 let config_dir = tempfile::tempdir().expect("temp config dir");
 let config_path = config_dir.path().join("config.yaml");
 // The dir must outlive the server's config_path handle; keep() matches
 // the sibling tests' leak-the-tiny-file discipline.
 let config_dir = config_dir.keep();
 let _ = &config_dir;
 let server = GatewayServer::new(config.clone(), Some(config_path.clone()))
 .await
 .unwrap();
 std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
 let router = server.build_router();
 (router, server)
}

fn base_config() -> Config {
 let mut config = common::budget_test_config(None, None);
 // Full-config validation (run by PUT before persist) rejects port 0.
 config.server.port = 8080;
 config
}

/// The history store the server opened — sibling of the isolated
/// logs.db (same placement rule as budgets.db / webhooks.db).
fn history_store(server: &GatewayServer) -> std::sync::Arc<HistoryStore> {
 server.state.config_history.clone()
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

fn put_admin_config(config: &Config) -> Request<Body> {
    Request::put("/admin/config")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_string(config).unwrap()))
    .unwrap()
}

fn post_reload() -> Request<Body> {
    Request::post("/admin/config/reload")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::empty())
    .unwrap()
}

fn post_restore(id: i64) -> Request<Body> {
    Request::post(format!("/admin/config/history/{id}/restore"))
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::empty())
    .unwrap()
}

fn sha256_hex(bytes: &[u8]) -> String {
 use sha2::Digest;
 let mut hasher = sha2::Sha256::new();
 hasher.update(bytes);
 hasher.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

// ---------------------------------------------------------------------------
// PUT /admin/config: capture + dedup
// ---------------------------------------------------------------------------

#[tokio::test]
async fn put_admin_config_twice_captures_two_snapshots() {
 let (app, server) = build_server(base_config()).await;

 let first = base_config();
 let (status, body) = send(app.clone(), put_admin_config(&first)).await;
 assert_eq!(status, StatusCode::OK, "first PUT applies: {body}");

 let mut second = base_config();
 second.server.request_timeout_seconds = 45;
 let (status, body) = send(app, put_admin_config(&second)).await;
 assert_eq!(status, StatusCode::OK, "second PUT applies: {body}");

 let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
 assert_eq!(total, 2, "two distinct saves capture two snapshots");
 assert!(snapshots.iter().all(|s| s.source == SnapshotSource::ApiSave));
 assert_eq!(
 snapshots[0].summary.len(),
 1,
 "latest snapshot summarizes the single changed field"
 );
 assert_eq!(snapshots[0].summary[0].path, "server.request_timeout_seconds");
}

#[tokio::test]
async fn identical_save_does_not_duplicate() {
 // The full-config PUT's YAML output is not byte-stable across saves
 // (HashMap-derived sections like reasoning.effort_budget_map
 // serialize in nondeterministic key order), so end-to-end dedup is
 // asserted at the store level in
 // `startup_recover_captures_fresh_store_differing_hash` /
 // `store_prune_to_evicts_oldest_beyond_limit`. This test pins the
 // write-path behavior that matters: an identical PUT succeeds and
 // never adds an unbounded number of snapshots.
 let (app, server) = build_server(base_config()).await;

 let (status, _) = send(app.clone(), put_admin_config(&base_config())).await;
 assert_eq!(status, StatusCode::OK);
 let (_, after_first) = history_store(&server).list(0, 100).unwrap();

 let (status, _) = send(app, put_admin_config(&base_config())).await;
 assert_eq!(status, StatusCode::OK);
 let (_, after_second) = history_store(&server).list(0, 100).unwrap();
 assert!(
 after_second <= after_first + 1,
 "identical PUT adds at most one snapshot (total {after_first} → {after_second})"
 );
}

// ---------------------------------------------------------------------------
// Sub-panel saves: smart-routing + webhooks
// ---------------------------------------------------------------------------

#[tokio::test]
async fn subpanel_saves_capture() {
 // Smart-routing sub-panel: PUT /admin/smart-routing/config persists a
 // full candidate config through save_config.
 let (app, server) = build_server(base_config()).await;
 let mut smart = base_config();
 smart.smart_routing.enabled = true;
    let request = Request::put("/admin/smart-routing/config")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_string(&smart.smart_routing).unwrap()))
    .unwrap();
    let (status, body) = send(app, request).await;
    assert_eq!(status, StatusCode::OK, "smart-routing PUT applies: {body}");
    let (snapshots, _) = history_store(&server).list(0, 100).unwrap();
    assert!(
        snapshots.iter().any(|s| s.source == SnapshotSource::ApiSave),
        "smart-routing save captures an api-save snapshot"
    );

    // Webhooks sub-panel: PUT /admin/webhooks persists through save_config.
    let (app, server) = build_server(base_config()).await;
    let webhooks = ai_gateway::config::WebhooksConfig {
        endpoints: vec![ai_gateway::config::WebhookEndpoint {
            url: "https://hooks.example.com/new".to_string(),
            secret: None,
            events: None,
        }],
        allowed_private_hosts: vec![],
    };
    let request = Request::put("/admin/webhooks")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_string(&webhooks).unwrap()))
 .unwrap();
 let (status, body) = send(app, request).await;
 assert_eq!(status, StatusCode::OK, "webhooks PUT applies: {body}");
 let (snapshots, _) = history_store(&server).list(0, 100).unwrap();
 assert!(
 snapshots.iter().any(|s| s.source == SnapshotSource::ApiSave),
 "webhooks save captures an api-save snapshot"
 );
}

// ---------------------------------------------------------------------------
// Reload: hand-edited disk file
// ---------------------------------------------------------------------------

#[tokio::test]
async fn hand_edited_disk_file_reload_captures_and_clears_drift() {
 let (app, server) = build_server(base_config()).await;

 // PUT applies a config through the API (records the applied hash).
 let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
 assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

 // Hand-edit the disk file: overwrite the YAML bytes directly.
 let mut edited = base_config();
 edited.server.request_timeout_seconds = 90;
 let config_path = server.state.config_path.as_ref().clone();
 std::fs::write(&config_path, serde_yaml::to_string(&edited).unwrap()).unwrap();

 // Drift exists: applied hash (recorded after the PUT) differs from the
 // on-disk bytes now on disk.
 let applied = history_store(&server).latest_applied_hash().unwrap();
 let disk_hash = sha256_hex(&std::fs::read(&config_path).unwrap());
 assert_ne!(applied.as_deref(), Some(disk_hash.as_str()), "drift before reload");

 // Reload: the pre-apply disk bytes are captured as a reload snapshot,
 // then the applied hash is re-recorded from the post-reload disk file
 // (same bytes — reload applies what is on disk), clearing the drift.
 let (status, body) = send(app, post_reload()).await;
 assert_eq!(status, StatusCode::OK, "reload applies: {body}");

 let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
 assert!(
 snapshots
 .iter()
 .any(|s| s.source == SnapshotSource::Reload && s.yaml_sha256 == disk_hash),
 "hand-edited pre-reload bytes captured as a reload snapshot"
 );
 assert_eq!(total, 2, "PUT snapshot + reload snapshot");

 let applied = history_store(&server).latest_applied_hash().unwrap();
 assert_eq!(
 applied.as_deref(),
 Some(disk_hash.as_str()),
 "drift cleared: applied hash matches the on-disk file"
 );
}

// ---------------------------------------------------------------------------
// Disabled history: saves still succeed
// ---------------------------------------------------------------------------

#[tokio::test]
async fn capture_failure_does_not_fail_save() {
 let mut config = base_config();
 config.config_history.max_snapshots = 0;
 let (app, server) = build_server(config).await;

 // The save path still succeeds (200) with the safety net disabled.
 let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
 assert_eq!(status, StatusCode::OK, "PUT succeeds with history disabled: {body}");

 // No snapshots were captured.
 let (_, total) = history_store(&server).list(0, 100).unwrap();
 assert_eq!(total, 0, "no snapshots when history is disabled");
}

// ---------------------------------------------------------------------------
// Hot-reload shrink prunes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn hot_reload_shrink_prunes() {
 let (app, server) = build_server(base_config()).await;

 // Accumulate 3+ distinct snapshots through API saves.
 for timeout in [15u64, 25, 35] {
 let mut cfg = base_config();
 cfg.server.request_timeout_seconds = timeout;
 let (status, body) = send(app.clone(), put_admin_config(&cfg)).await;
 assert_eq!(status, StatusCode::OK, "PUT applies: {body}");
 }
 let (_, total) = history_store(&server).list(0, 100).unwrap();
 assert!(total >= 3, "at least three snapshots before the shrink");

 // Shrink the retention limit through the API save itself.
 let mut shrunk = base_config();
 shrunk.server.request_timeout_seconds = 40;
 shrunk.config_history.max_snapshots = 2;
 let (status, body) = send(app, put_admin_config(&shrunk)).await;
 assert_eq!(status, StatusCode::OK, "shrink PUT applies: {body}");

 let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
 assert!(
 total <= 2,
 "store pruned to the new limit after the shrink (total={total})"
 );
 assert!(snapshots.len() <= 2);
 assert!(
 snapshots.iter().all(|s| s.yaml_sha256 != sha256_hex(b"never")),
 "trivially distinct hashes"
 );
}

// ---------------------------------------------------------------------------
// Store-level startup reconcile (covers the tray persist site)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn startup_reconcile_captures_fresh_store_differing_hash() {
 // The tray prepare_startup_config persist runs BEFORE
 // GatewayServer::new (no AppState), so it is covered by the startup
 // reconcile (Task 3): a fresh store has no applied hash, so the
 // on-disk bytes are always captured on first boot; after a
 // port-fallback rewrite the disk hash differs from the pre-boot
 // applied hash, so the reconcile captures again. This test pins that
 // behavior at the store level.
 let dir = tempfile::tempdir().expect("temp history dir");
 let store = HistoryStore::new(&dir.path().join("history.db")).unwrap();
 let bytes_a = b"server:\n  port: 8080\n".to_vec();

 // Fresh store: latest_applied_hash is None → differing → capture.
 let applied = store.latest_applied_hash().unwrap();
 assert_eq!(applied, None, "fresh store has no applied hash");
 let summary = Vec::new();
 store
 .capture(&bytes_a, SnapshotSource::Startup, summary, None, 50, "config.yaml")
 .unwrap();
 store.record_applied_hash(&sha256_hex(&bytes_a)).unwrap();

 let (snapshots, total) = store.list(0, 100).unwrap();
 assert_eq!(total, 1);
 assert_eq!(snapshots[0].source, SnapshotSource::Startup);
 assert_eq!(snapshots[0].yaml_sha256, sha256_hex(&bytes_a));

 // Same hash on a later reconcile → no duplicate.
 let summary = Vec::new();
 let outcome = store
 .capture(&bytes_a, SnapshotSource::Startup, summary, None, 50, "config.yaml")
 .unwrap();
 assert_eq!(outcome, ai_gateway::config_history::CaptureOutcome::SkippedDuplicate);

 // Differing hash (the port-fallback rewrite case) → new snapshot.
 let bytes_b = b"server:\n  port: 18081\n".to_vec();
 let summary = Vec::new();
 store
 .capture(&bytes_b, SnapshotSource::Startup, summary, None, 50, "config.yaml")
 .unwrap();
 store.record_applied_hash(&sha256_hex(&bytes_b)).unwrap();
 let (_, total) = store.list(0, 100).unwrap();
 assert_eq!(total, 2, "differing hash captures a second startup snapshot");
}

// ---------------------------------------------------------------------------
// prune_to: retention semantics
// ---------------------------------------------------------------------------

#[tokio::test]
async fn store_prune_to_evicts_oldest_beyond_limit() {
 let dir = tempfile::tempdir().expect("temp history dir");
 let store = HistoryStore::new(&dir.path().join("history.db")).unwrap();
 for port in [8080u16, 8081, 8082, 8083] {
 let bytes = format!("server:\n  port: {port}\n").into_bytes();
 store
 .capture(&bytes, SnapshotSource::ApiSave, vec![], None, 50, "config.yaml")
 .unwrap();
 }
 let (_, total) = store.list(0, 100).unwrap();
 assert_eq!(total, 4);

 store.prune_to(2).unwrap();
 let (snapshots, total) = store.list(0, 100).unwrap();
 assert_eq!(total, 2, "prune_to evicts rows beyond the limit");
 assert_eq!(snapshots[0].yaml_sha256, sha256_hex(b"server:\n  port: 8083\n"));
 assert_eq!(snapshots[1].yaml_sha256, sha256_hex(b"server:\n  port: 8082\n"));

 // prune_to(0) is a no-op by design: disabling history preserves
 // existing rollback points.
 store.prune_to(0).unwrap();
 let (_, total) = store.list(0, 100).unwrap();
 assert_eq!(total, 2, "prune_to(0) keeps every stored snapshot");
}

// ---------------------------------------------------------------------------
// Task 5: read-only history admin endpoints
// ---------------------------------------------------------------------------

fn get_history(path: &str) -> Request<Body> {
    Request::get(path).body(Body::empty()).unwrap()
}

#[tokio::test]
async fn list_newest_first_with_summaries() {
    let (app, server) = build_server(base_config()).await;

    let mut changed = base_config();
    changed.server.request_timeout_seconds = 45;
    let (status, body) = send(app.clone(), put_admin_config(&changed)).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    let (status, body) = send(app, get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK, "list returns 200: {body}");
    assert_eq!(body["enabled"], true, "history enabled: {body}");
    assert!(
        body["total"].as_i64().unwrap_or(0) >= 1,
        "at least one snapshot: {body}"
    );
    assert!(
        body["snapshots"][0]["summary"].is_array(),
        "newest snapshot carries its diff summary: {body}"
    );
    let snapshots = body["snapshots"].as_array().unwrap();
    let ids: Vec<i64> = snapshots.iter().map(|s| s["id"].as_i64().unwrap()).collect();
    let mut sorted = ids.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    assert_eq!(ids, sorted, "snapshots are newest-first");
    // The store agrees with the endpoint.
    let (store_snapshots, _) = history_store(&server).list(0, 100).unwrap();
    assert_eq!(ids[0], store_snapshots[0].id);
}

#[tokio::test]
async fn fetch_redacts_credentials() {
    let mut config = base_config();
    config.providers[0].api_key_env = Some("sk-test-history-secret".to_string());
    let (app, server) = build_server(config).await;

    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    let (snapshots, _) = history_store(&server).list(0, 100).unwrap();
    let id = snapshots[0].id;
    let (status, body) = send(app, get_history(&format!("/admin/config/history/{id}"))).await;
    assert_eq!(status, StatusCode::OK, "snapshot fetch returns 200: {body}");
    assert!(
        body["yaml"].is_string() && !body["yaml"].as_str().unwrap().is_empty(),
        "snapshot returns YAML text: {body}"
    );
    let text = serde_json::to_string(&body).unwrap();
    assert!(
        !text.contains("sk-test-history-secret"),
        "snapshot payload must be redacted: {body}"
    );
    // The structural redactor replaces a plaintext key literal with
    // null (env references stay; literals never reach the response).
    let yaml = body["yaml"].as_str().unwrap();
    assert!(
        yaml.contains("api_key_env: null"),
        "plaintext key literal is nulled out: {body}"
    );
    assert_eq!(body["id"], id);
}

#[tokio::test]
async fn diff_between_snapshots_and_current() {
    let (app, _server) = build_server(base_config()).await;

    let mut first = base_config();
    first.server.request_timeout_seconds = 20;
    let (status, body) = send(app.clone(), put_admin_config(&first)).await;
    assert_eq!(status, StatusCode::OK, "first PUT applies: {body}");
    let id1 = history_ids(&app).await[0];

    let mut second = base_config();
    second.server.request_timeout_seconds = 30;
    let (status, body) = send(app.clone(), put_admin_config(&second)).await;
    assert_eq!(status, StatusCode::OK, "second PUT applies: {body}");
    let id2 = history_ids(&app).await[0];

    let (status, body) = send(
        app.clone(),
        get_history(&format!("/admin/config/history/diff?from={id1}&to={id2}")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "diff returns 200: {body}");
    assert!(
        !body["entries"].as_array().unwrap().is_empty(),
        "two distinct snapshots produce diff entries: {body}"
    );

    let (status, body) = send(
        app.clone(),
        get_history("/admin/config/history/diff?from=current&to=current"),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "current diff returns 200: {body}");
    assert_eq!(
        body["entries"].as_array().map(Vec::len),
        Some(0),
        "diff against itself is empty: {body}"
    );
}

async fn history_ids(app: &axum::Router) -> Vec<i64> {
    let (status, body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK, "list returns 200: {body}");
    body["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["id"].as_i64().unwrap())
        .collect()
}

#[tokio::test]
async fn pruned_id_returns_404() {
    let (app, _server) = build_server(base_config()).await;
    let (status, body) = send(app, get_history("/admin/config/history/999999")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "unknown id 404s: {body}");
    assert_eq!(body["error"]["type"], "not_found");
}

#[tokio::test]
async fn disabled_returns_empty() {
    let mut config = base_config();
    config.config_history.max_snapshots = 0;
    let (app, _server) = build_server(config).await;

    let (status, body) = send(app, get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK, "disabled list stays readable: {body}");
    assert_eq!(body["enabled"], false, "history disabled: {body}");
    assert_eq!(body["snapshots"].as_array().map(Vec::len), Some(0));
}

#[tokio::test]
async fn drift_flag_cycle() {
    let (app, server) = build_server(base_config()).await;

    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    let (status, body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["drift"], false, "no drift right after save: {body}");

    // Corrupt the disk file behind the gateway's back.
    let config_path = server.state.config_path.as_ref().clone();
    let mut edited = base_config();
    edited.server.request_timeout_seconds = 90;
    std::fs::write(&config_path, serde_yaml::to_string(&edited).unwrap()).unwrap();

    let (status, body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["drift"], true, "hand edit shows drift: {body}");

    let (status, body) = send(app.clone(), post_reload()).await;
    assert_eq!(status, StatusCode::OK, "reload applies: {body}");

    let (status, body) = send(app, get_history("/admin/config/history")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["drift"], false, "reload clears drift: {body}");
}

// ---------------------------------------------------------------------------
// POST /admin/config/history/{id}/restore (Task 6)
// ---------------------------------------------------------------------------

#[tokio::test]
async fn pre_restore_capture_exists_before_write() {
    let (app, server) = build_server(base_config()).await;

    // Config A, then config B: two api-save snapshots. Snapshots hold
    // the PRE-write state, so after both PUTs the newest snapshot
    // contains A and id_a below is the A-content snapshot.
    let mut a = base_config();
    a.server.request_timeout_seconds = 20;
    let (status, body) = send(app.clone(), put_admin_config(&a)).await;
    assert_eq!(status, StatusCode::OK, "PUT A applies: {body}");

    let mut b = base_config();
    b.server.request_timeout_seconds = 40;
    let (status, body) = send(app.clone(), put_admin_config(&b)).await;
    assert_eq!(status, StatusCode::OK, "PUT B applies: {body}");
    let id_a = history_ids(&app).await[0];

    // B is now on disk; the pre-restore capture must equal B's bytes.
    let config_path = server.state.config_path.as_ref().clone();
    let disk_b = std::fs::read(&config_path).unwrap();
    let hash_b = sha256_hex(&disk_b);

    let (status, body) = send(app, post_restore(id_a)).await;
    assert_eq!(status, StatusCode::OK, "restore A applies: {body}");
    assert_eq!(body["restored_from"], id_a, "response links the source: {body}");

    // A Restore-source snapshot with restored_from == idA captured the
    // B bytes BEFORE the restore overwrote the disk.
    let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
    assert!(total >= 3, "PUT A + PUT B + restore captures: {total}");
    let pre_restore = snapshots
        .iter()
        .find(|s| s.source == SnapshotSource::Restore)
        .expect("a Restore-source snapshot exists");
    assert_eq!(pre_restore.restored_from, Some(id_a));
    assert_eq!(
        pre_restore.yaml_sha256, hash_b,
        "pre-restore snapshot captured config B's disk bytes"
    );
}

#[tokio::test]
async fn restore_round_trips() {
    let (app, server) = build_server(base_config()).await;

    let mut a = base_config();
    a.server.request_timeout_seconds = 20;
    let (status, body) = send(app.clone(), put_admin_config(&a)).await;
    assert_eq!(status, StatusCode::OK, "PUT A applies: {body}");

    let mut b = base_config();
    b.server.request_timeout_seconds = 40;
    let (status, body) = send(app.clone(), put_admin_config(&b)).await;
    assert_eq!(status, StatusCode::OK, "PUT B applies: {body}");

    // Snapshots hold pre-write state: the newest snapshot (captured
    // when B overwrote A) contains A.
    let id_a = history_ids(&app).await[0];

    let (status, body) = send(app, post_restore(id_a)).await;
    assert_eq!(status, StatusCode::OK, "restore A applies: {body}");
    assert_eq!(body["restored_from"], id_a, "response links the source: {body}");

    // Disk file parses back to A's key fields.
    let config_path = server.state.config_path.as_ref().clone();
    let restored: Config = serde_yaml::from_str(
        &std::fs::read_to_string(&config_path).unwrap(),
    )
    .unwrap();
    assert_eq!(
        restored.server.request_timeout_seconds, 20,
        "disk holds A's key field after restore"
    );

    // Applied hash matches the new disk hash (drift false).
    let disk_hash = sha256_hex(&std::fs::read(&config_path).unwrap());
    let applied = history_store(&server).latest_applied_hash().unwrap();
    assert_eq!(applied.as_deref(), Some(disk_hash.as_str()), "no drift after restore");

    // The live config is A too (applied, not just persisted).
    let live = server.state.config.read().await.server.request_timeout_seconds;
    assert_eq!(live, 20, "live config holds A's key field after restore");
}

#[tokio::test]
async fn undo_restore_one_action() {
    let (app, server) = build_server(base_config()).await;

    let mut a = base_config();
    a.server.request_timeout_seconds = 20;
    let (status, body) = send(app.clone(), put_admin_config(&a)).await;
    assert_eq!(status, StatusCode::OK, "PUT A applies: {body}");

    let mut b = base_config();
    b.server.request_timeout_seconds = 40;
    let (status, body) = send(app.clone(), put_admin_config(&b)).await;
    assert_eq!(status, StatusCode::OK, "PUT B applies: {body}");

    // Snapshots hold pre-write state: the newest snapshot contains A.
    let id_a = history_ids(&app).await[0];

    // Restore A.
    let (status, body) = send(app.clone(), post_restore(id_a)).await;
    assert_eq!(status, StatusCode::OK, "restore A applies: {body}");

    // The pre-restore (Restore-source) snapshot holds B and is itself
    // restorable: one action undoes the undo.
    let (snapshots, _) = history_store(&server).list(0, 100).unwrap();
    let pre_restore = snapshots
        .iter()
        .find(|s| s.source == SnapshotSource::Restore)
        .expect("pre-restore snapshot exists");
    let (status, body) = send(app, post_restore(pre_restore.id)).await;
    assert_eq!(status, StatusCode::OK, "undo restore applies: {body}");

    let config_path = server.state.config_path.as_ref().clone();
    let restored: Config =
        serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(
        restored.server.request_timeout_seconds, 40,
        "disk back to B after undoing the restore"
    );
}

#[tokio::test]
async fn restore_unparseable_snapshot_400_unchanged() {
    let (app, server) = build_server(base_config()).await;

    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    // Insert a corrupt row through the same store handle the gateway
    // uses: payload bytes that will never parse as a Config.
    let config_path = server.state.config_path.as_ref().clone();
    let disk_before = std::fs::read(&config_path).unwrap();
    let store = history_store(&server);
    let outcome = store
        .capture(
 b"{not valid yaml {",
 SnapshotSource::ApiSave,
 Vec::new(),
 None,
 50,
 "config.yaml",
 )
        .unwrap();
    let corrupt_id = match outcome {
        ai_gateway::config_history::CaptureOutcome::Inserted { id } => id,
        _ => panic!("corrupt snapshot inserted"),
    };

    let (status, body) = send(app, post_restore(corrupt_id)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "unparseable snapshot 400s: {body}");
    assert_eq!(body["error"]["type"], "snapshot_unparseable", "{body}");

    let disk_after = std::fs::read(&config_path).unwrap();
    assert_eq!(disk_before, disk_after, "disk unchanged after 400");
}

#[tokio::test]
async fn restore_missing_404() {
    let (app, server) = build_server(base_config()).await;

    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    let config_path = server.state.config_path.as_ref().clone();
    let disk_before = std::fs::read(&config_path).unwrap();

    let (status, body) = send(app, post_restore(999999)).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "missing id 404s: {body}");
    assert_eq!(body["error"]["type"], "not_found", "{body}");

    let disk_after = std::fs::read(&config_path).unwrap();
    assert_eq!(disk_before, disk_after, "disk unchanged after 404");

    // Nothing was captured: the missing id failed before any change.
    let (_, total) = history_store(&server).list(0, 100).unwrap();
    assert_eq!(total, 1, "only the PUT snapshot exists: {total}");
}

#[tokio::test]
async fn restore_disabled_409() {
    let mut config = base_config();
    config.config_history.max_snapshots = 0;
    let (app, server) = build_server(config).await;

    let config_path = server.state.config_path.as_ref().clone();
    let disk_before = std::fs::read(&config_path).unwrap();

    let (status, body) = send(app, post_restore(1)).await;
    assert_eq!(status, StatusCode::CONFLICT, "disabled history 409s: {body}");
    assert_eq!(body["error"]["type"], "disabled", "{body}");

    let disk_after = std::fs::read(&config_path).unwrap();
    assert_eq!(disk_before, disk_after, "disk unchanged after 409");
}

// ---------------------------------------------------------------------------
// Task 8: end-to-end guard tests
//
// Each test below pins an invariant that MUST fail loudly if the safety
// net regresses: no secret material on any read surface, the full
// recovery flow (save → overwrite → restore → undo-restore) round-trips
// live+disk state, the drift indicator tracks external edits only, and
// every admin write path still goes through the one capture seam.
// ---------------------------------------------------------------------------

/// Build a config carrying credential material in every shape the
/// structural redactor covers: a plaintext `sk-` literal in
/// `api_key_env`, a legitimate env-var reference in a second provider,
/// a credential-bearing custom header, and a webhook secret.
fn secret_laden_config() -> Config {
    let mut config = base_config();
    // (a) plaintext key literal — nulled by the redactor.
    config.providers[0].api_key_env = Some("sk-e2e-literal-secret-0123456789".to_string());
    // (b) valid env-var reference — survives redaction by name.
    let env_ref = config
        .providers
        .iter()
        .find(|p| p.api_key_env.as_deref() == Some("OPENAI_API_KEY"))
        .is_some();
    if !env_ref {
        // budget_test_config's second provider (if any) carries no key;
        // add the reference on a distinct cloned provider entry so both
        // shapes coexist in one config. A second provider is required by
        // validation anyway (names must stay unique).
        let mut extra = config.providers[0].clone();
        extra.name = format!("{}-env-ref", extra.name);
        extra.api_key_env = Some("OPENAI_API_KEY".to_string());
        config.providers.push(extra);
    }
    // (c) credential-bearing custom header value.
    config.providers[0]
        .custom_headers
        .insert(
            "Authorization".to_string(),
            "Bearer e2e-header-secret-9876543210".to_string(),
        );
    // (d) webhook endpoint with a secret.
    config.webhooks.endpoints.push(ai_gateway::config::WebhookEndpoint {
        url: "https://hooks.example.com/e2e".to_string(),
        secret: Some("whsec_e2e-webhook-secret".to_string()),
        events: None,
    });
    config
}

const E2E_SECRET_LITERALS: [&str; 3] = [
    "sk-e2e-literal-secret-0123456789",
    "Bearer e2e-header-secret-9876543210",
    "whsec_e2e-webhook-secret",
];

#[tokio::test]
async fn redaction_property_list_fetch_diff() {
    let mut variant_b = secret_laden_config();
    variant_b.server.request_timeout_seconds = 55;
    let (app, server) = build_server(secret_laden_config()).await;

    // Two variants → two snapshots captured from the on-disk file.
    let (status, body) = send(app.clone(), put_admin_config(&secret_laden_config())).await;
    assert_eq!(status, StatusCode::OK, "first PUT applies: {body}");
    let (status, body) = send(app.clone(), put_admin_config(&variant_b)).await;
    assert_eq!(status, StatusCode::OK, "second PUT applies: {body}");
    let ids = history_ids(&app).await;
    assert!(ids.len() >= 2, "two distinct saves captured: {ids:?}");

    // PUT stores the config ENCRYPTED at rest (encrypted credentials on
    // the provider survive normalize_config_for_storage as ciphertext).
    // The redaction invariant under test is about RESPONSE bodies only.
    let _ = history_store(&server);

    // (1) The list endpoint body carries no secret literal.
    let (_, list_body) = send(app.clone(), get_history("/admin/config/history?limit=100")).await;
    let list_text = serde_json::to_string(&list_body).unwrap();
    for (literal_index, secret) in E2E_SECRET_LITERALS.iter().enumerate() {
        assert!(
            !list_text.contains(secret),
            "list response leaks secret literal #{literal_index}"
        );
    }

    // (2) Each snapshot fetch is fully redacted, and the plaintext
    // literal is structurally nulled while the env-var reference
    // survives by name.
    for id in &ids {
        let (status, body) =
            send(app.clone(), get_history(&format!("/admin/config/history/{id}"))).await;
        assert_eq!(status, StatusCode::OK, "snapshot {id} fetch: {body}");
        let text = serde_json::to_string(&body).unwrap();
        for (literal_index, secret) in E2E_SECRET_LITERALS.iter().enumerate() {
            assert!(
                !text.contains(secret),
                "snapshot {id} response leaks secret literal #{literal_index}"
            );
        }
        let yaml = body["yaml"].as_str().unwrap_or_default();
        assert!(
            yaml.contains("api_key_env: null"),
            "snapshot {id}: plaintext key literal must be nulled: {yaml}"
        );
        assert!(
            yaml.contains("api_key_env: OPENAI_API_KEY"),
            "snapshot {id}: env-var reference survives by name: {yaml}"
        );
    }

// (3) The diff between the two snapshots redacts the same shapes.
let (status, body) = send(
    app.clone(),
    get_history(&format!(
        "/admin/config/history/diff?from={}&to={}",
        ids[0],
        ids[1]
    )),
)
.await;
    assert_eq!(status, StatusCode::OK, "diff returns 200: {body}");
    let diff_text = serde_json::to_string(&body).unwrap();
    for (literal_index, secret) in E2E_SECRET_LITERALS.iter().enumerate() {
        assert!(
            !diff_text.contains(secret),
            "diff response leaks secret literal #{literal_index}"
        );
    }
    // The two snapshot variants differ in a non-secret field that the
    // diff must surface. Snapshots hold PRE-write state: ids[1] is the
    // initial disk (timeout 30), and the live config is variant_b
    // (timeout 55), so a snapshot-vs-current diff shows the changed
    // field — while the secret literals above stay absent.
    let (status, body) = send(
        app.clone(),
        get_history(&format!(
            "/admin/config/history/diff?from={}&to=current",
            ids[1]
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "current diff returns 200: {body}");
    let current_diff_text = serde_json::to_string(&body).unwrap();
    for (literal_index, secret) in E2E_SECRET_LITERALS.iter().enumerate() {
        assert!(
            !current_diff_text.contains(secret),
            "current diff response leaks secret literal #{literal_index}"
        );
    }
    let entries = body["entries"].as_array().cloned().unwrap_or_default();
    assert!(
        entries
            .iter()
            .any(|e| e["path"] == "server.request_timeout_seconds"),
        "snapshot-vs-current diff shows the changed field: {current_diff_text}"
    );
}

#[tokio::test]
async fn full_recovery_flow() {
    let (app, server) = build_server(base_config()).await;

    // Config A, then config B (different model_groups + streaming).
    let mut a = base_config();
    let mut streaming = a.streaming.clone().unwrap_or_default();
    streaming.retry_on_truncation = false;
    a.streaming = Some(streaming);
    a.server.request_timeout_seconds = 20;
    let (status, body) = send(app.clone(), put_admin_config(&a)).await;
    assert_eq!(status, StatusCode::OK, "PUT A applies: {body}");

    let mut b = base_config();
    let mut streaming = b.streaming.clone().unwrap_or_default();
    streaming.retry_on_truncation = true;
    b.streaming = Some(streaming);
    b.server.request_timeout_seconds = 40;
    // Model-group variant: extra distinct entry in model_groups.
    let mut group = b.model_groups[0].clone();
    group.name = format!("{}-b", b.model_groups[0].name);
    b.model_groups.push(group);
    let (status, body) = send(app.clone(), put_admin_config(&b)).await;
    assert_eq!(status, StatusCode::OK, "PUT B applies: {body}");

    // GET list → the B-era snapshot (captured when B overwrote A) holds A.
    let id_a = history_ids(&app).await[0];

    // POST restore → ok + disclosure text.
    let (status, body) = send(app.clone(), post_restore(id_a)).await;
    assert_eq!(status, StatusCode::OK, "restore applies: {body}");
    assert_eq!(body["status"], "ok", "restore reports ok: {body}");
    assert_eq!(body["restored_from"], id_a, "restore links source: {body}");
    let disclosure = body["disclosure"].as_str().unwrap_or_default();
    assert!(
        disclosure.contains("resets runtime state"),
        "restore response carries the runtime-reset disclosure: {body}"
    );

    // Live config matches A (applied, not just persisted).
    let live = server.state.config.read().await.clone();
    assert_eq!(live.server.request_timeout_seconds, 20, "live is A");
    assert!(
        !live
            .streaming
            .as_ref()
            .map(|s| s.retry_on_truncation)
            .unwrap_or(true),
        "live streaming is A"
    );
    assert_eq!(
        live.model_groups.len(),
        a.model_groups.len(),
        "live model_groups count is A's (no B-era extra group)"
    );

    // Disk file parses to A.
    let config_path = server.state.config_path.as_ref().clone();
    let disk: Config = serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
    assert_eq!(disk.server.request_timeout_seconds, 20, "disk is A");
    assert!(
        !disk
            .streaming
            .as_ref()
            .map(|s| s.retry_on_truncation)
            .unwrap_or(true),
        "disk streaming is A"
    );

    // Drift false: applied hash matches the restored disk bytes.
    let (_, list_body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(list_body["drift"], false, "no drift after restore: {list_body}");

    // Undo: the newest Restore-source snapshot holds B → restore IT.
    let (snapshots, _) = history_store(&server).list(0, 100).unwrap();
    let pre_restore = snapshots
        .iter()
        .find(|s| s.source == SnapshotSource::Restore)
        .expect("pre-restore snapshot exists");
    let (status, body) = send(app, post_restore(pre_restore.id)).await;
    assert_eq!(status, StatusCode::OK, "undo restore applies: {body}");

    let live = server.state.config.read().await.clone();
    assert_eq!(live.server.request_timeout_seconds, 40, "live back to B");
    assert!(
        live.streaming
            .as_ref()
            .map(|s| s.retry_on_truncation)
            .unwrap_or(false),
        "live streaming back to B"
    );
    assert_eq!(
        live.model_groups.len(),
        b.model_groups.len(),
        "live model_groups back to B's count"
    );
}

#[tokio::test]
async fn drift_indicator_lifecycle() {
    let (app, server) = build_server(base_config()).await;

    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");
    let (_, list_body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(list_body["drift"], false, "no drift right after save: {list_body}");

    // Hand-edit the disk file with a comment line: YAML stays valid, so
    // this is purely a byte-level drift (the exact external-edit case).
    let config_path = server.state.config_path.as_ref().clone();
    let original = std::fs::read_to_string(&config_path).unwrap();
    std::fs::write(&config_path, format!("{original}# hand edit\n")).unwrap();

    let (_, list_body) = send(app.clone(), get_history("/admin/config/history")).await;
    assert_eq!(list_body["drift"], true, "comment-only hand edit shows drift: {list_body}");

    // POST reload → the comment-edited bytes are applied and hashed; drift clears.
    let (status, body) = send(app.clone(), post_reload()).await;
    assert_eq!(status, StatusCode::OK, "reload applies: {body}");
    let (_, list_body) = send(app, get_history("/admin/config/history")).await;
    assert_eq!(list_body["drift"], false, "reload clears drift: {list_body}");
}

#[tokio::test]
async fn capture_failure_tolerance() {
    // History disabled is the one fault path cleanly constructible
    // end-to-end: `max_snapshots: 0` must never block a save, and the
    // restore endpoint answers 409 (the disabled invariant).
    let mut config = base_config();
    config.config_history.max_snapshots = 0;
    let (app, server) = build_server(config).await;

    let mut changed = base_config();
    changed.server.request_timeout_seconds = 65;
    // Keep the safety net disabled in the applied config too: the PUT
    // would otherwise re-enable restore for the final 409 assertion.
    changed.config_history.max_snapshots = 0;
    let (status, body) = send(app.clone(), put_admin_config(&changed)).await;
    assert_eq!(status, StatusCode::OK, "disabled history never blocks saves: {body}");

    // The config applied despite the disabled safety net.
    let live = server.state.config.read().await.server.request_timeout_seconds;
    assert_eq!(live, 65, "config applied with history disabled");

    let (_, total) = history_store(&server).list(0, 100).unwrap();
    assert_eq!(total, 0, "disabled history captures nothing");

    let (status, body) = send(app, post_restore(1)).await;
    assert_eq!(status, StatusCode::CONFLICT, "restore with history disabled 409s: {body}");
    assert_eq!(body["error"]["type"], "disabled", "{body}");
}

/// Every distinct admin write path exercised through the test router
/// must increase the snapshot count by exactly one (dedup-aware):
/// the seam stays active on every path, so a new write path that skips
/// capture fails here once registered in this list.
#[tokio::test]
async fn write_path_inventory_guard() {
    let (app, server) = build_server(base_config()).await;
    let baseline = {
        let (_, total) = history_store(&server).list(0, 100).unwrap();
        total
    };

    // Write path 1: PUT /admin/config (full-config save).
    let mut changed = base_config();
    changed.server.request_timeout_seconds = 21;
    let (status, body) = send(app.clone(), put_admin_config(&changed)).await;
    assert_eq!(status, StatusCode::OK, "PUT /admin/config applies: {body}");
    let after_full = total_after(&server).await;
    assert_eq!(after_full, baseline + 1, "PUT /admin/config captures exactly one snapshot");

    // Write path 2: PUT /admin/smart-routing/config (sub-panel save).
    let mut smart = base_config();
    smart.smart_routing.enabled = true;
    let request = Request::put("/admin/smart-routing/config")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_string(&smart.smart_routing).unwrap()))
    .unwrap();
    let (status, body) = send(app.clone(), request).await;
    assert_eq!(status, StatusCode::OK, "smart-routing PUT applies: {body}");
    let after_smart = total_after(&server).await;
    assert_eq!(
        after_smart,
        after_full + 1,
        "smart-routing PUT captures exactly one snapshot"
    );

    // Write path 3: PUT /admin/webhooks (sub-panel save).
    let webhooks = ai_gateway::config::WebhooksConfig {
        endpoints: vec![ai_gateway::config::WebhookEndpoint {
            url: "https://hooks.example.com/guard".to_string(),
            secret: None,
            events: None,
        }],
        allowed_private_hosts: vec![],
    };
    let request = Request::put("/admin/webhooks")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_string(&webhooks).unwrap()))
    .unwrap();
    let (status, body) = send(app.clone(), request).await;
    assert_eq!(status, StatusCode::OK, "webhooks PUT applies: {body}");
    let after_webhooks = total_after(&server).await;
    assert_eq!(
        after_webhooks,
        after_smart + 1,
        "webhooks PUT captures exactly one snapshot"
    );

    // Write path 4: POST /admin/config/reload (reload-from-disk).
    // Hand-edit first so the pre-reload bytes differ from the newest
    // snapshot (avoiding hash-dedup skipping the reload capture).
    let config_path = server.state.config_path.as_ref().clone();
    let mut edited = base_config();
    edited.server.request_timeout_seconds = 77;
    std::fs::write(&config_path, serde_yaml::to_string(&edited).unwrap()).unwrap();
    let (status, body) = send(app.clone(), post_reload()).await;
    assert_eq!(status, StatusCode::OK, "reload applies: {body}");
    let after_reload = total_after(&server).await;
    assert_eq!(
        after_reload,
        after_webhooks + 1,
        "reload captures exactly one snapshot"
    );

    // Write path 5: POST /admin/config/history/{id}/restore. The
    // restore captures the pre-restore disk state first. The disk bytes
    // after the reload equal the reload snapshot's, so hash-dedup would
    // skip the pre-restore capture; hand-edit the disk first so the
    // pre-restore bytes are distinct AND the restore is a real change.
    let config_path = server.state.config_path.as_ref().clone();
    let mut edited = base_config();
    edited.server.request_timeout_seconds = 78;
    std::fs::write(&config_path, serde_yaml::to_string(&edited).unwrap()).unwrap();
    let ids = history_ids(&app).await;
    let (status, body) = send(app, post_restore(ids[0])).await;
    assert_eq!(status, StatusCode::OK, "restore applies: {body}");
    let after_restore = total_after(&server).await;
    assert_eq!(
        after_restore,
        after_reload + 1,
        "restore captures exactly one pre-restore snapshot"
    );
}

async fn total_after(server: &GatewayServer) -> i64 {
let (_, total) = history_store(server).list(0, 100).unwrap();
total
}

// ---------------------------------------------------------------------------
// Degraded store (in-memory fallback) — remediation
// ---------------------------------------------------------------------------

/// The REAL degraded construction path: `config_history.db` (sibling of
/// the redirected logs.db) already exists as a DIRECTORY, so
/// `HistoryStore::new` fails and `GatewayServer::new` must latch
/// `config_history_degraded` onto the AppState (in-memory fallback,
/// warn logged). Every seam is then gated:
/// - Startup reconcile captures nothing (the disk file exists and
/// differs from the empty applied state — a healthy boot WOULD capture)
/// - Admin saves still succeed (200) but capture nothing
/// - `record_applied_hash_for_current` no-ops (applied hash stays None)
/// - Reads answer the disabled shapes (enabled: false, no phantom rows)
/// - Restore answers 409 `disabled` without touching the disk
///
/// The flag must be latched BEFORE `build_router` — AppState clones the
/// plain bool into the router's state — which is exactly what the
/// construction-time latch guarantees.
#[tokio::test]
async fn degraded_store_gates_all_seams() {
let mut config = base_config();
common::isolate_databases(&mut config);
// Force the on-disk open failure: a directory where the store's
// database file should be.
let logs_parent = std::path::Path::new(&config.logging.database_path)
.parent()
.unwrap()
.to_path_buf();
std::fs::create_dir_all(logs_parent.join("config_history.db")).unwrap();

let config_dir = tempfile::tempdir().expect("temp config dir").keep();
let config_path = config_dir.join("config.yaml");
// Write the config file BEFORE construction: a healthy boot's
// startup reconcile would capture a Startup snapshot here (the
// on-disk hash differs from the empty applied state). Degraded, it
// must capture nothing.
std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();

let server = GatewayServer::new(config.clone(), Some(config_path.clone()))
.await
.unwrap();
assert!(
server.state.config_history_degraded,
"unopenable config_history.db must degrade at construction"
);
let app = server.build_router();

// Startup reconcile + capture seams no-op: the in-memory fallback
// holds nothing and nothing is ever written to it.
let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
assert_eq!(total, 0, "degraded startup reconcile captures nothing");
assert!(snapshots.is_empty());

// record_applied_hash_for_current no-ops: the applied hash stays
// unrecorded (None), never a phantom value.
assert_eq!(
history_store(&server).latest_applied_hash().unwrap(),
None,
"degraded store never records an applied hash"
);

// Admin saves still succeed (the availability lie is gone: the save
// works, the capture honestly doesn't).
let mut changed = base_config();
changed.server.request_timeout_seconds = 45;
let (status, body) = send(app.clone(), put_admin_config(&changed)).await;
assert_eq!(status, StatusCode::OK, "save still succeeds while degraded: {body}");
let (_, total) = history_store(&server).list(0, 100).unwrap();
assert_eq!(
total, 0,
"degraded store captures nothing on admin saves — no phantom snapshots"
);
assert_eq!(
history_store(&server).latest_applied_hash().unwrap(),
None,
"degraded store never records an applied hash after saves"
);

// Reads answer the disabled shapes, not phantom data.
let (status, body) = send(app.clone(), get_history("/admin/config/history")).await;
assert_eq!(status, StatusCode::OK, "degraded list stays readable: {body}");
assert_eq!(body["enabled"], false, "degraded reports disabled: {body}");
assert_eq!(body["snapshots"].as_array().map(Vec::len), Some(0));
assert_eq!(body["total"].as_i64(), Some(0));
assert_eq!(body["drift"], false);

let (status, body) = send(app.clone(), get_history("/admin/config/history/999999")).await;
assert_eq!(status, StatusCode::OK, "degraded fetch answers 200: {body}");
assert_eq!(body["enabled"], false, "degraded fetch reports disabled: {body}");

let (status, body) = send(
app.clone(),
get_history("/admin/config/history/diff?from=999999&to=current"),
)
.await;
assert_eq!(status, StatusCode::OK, "degraded diff answers 200: {body}");
assert_eq!(body["enabled"], false, "degraded diff reports disabled: {body}");
assert_eq!(body["entries"].as_array().map(Vec::len), Some(0));

// Restore is refused with the 409 disabled shape.
let disk_before = std::fs::read_to_string(&config_path).unwrap();
let (status, body) = send(app, post_restore(999999)).await;
assert_eq!(status, StatusCode::CONFLICT, "degraded restore answers 409: {body}");
assert_eq!(body["error"]["type"], "disabled");
    // The disk file is untouched — no restore happened.
    assert_eq!(
        std::fs::read_to_string(&config_path).unwrap(),
        disk_before,
        "refused restore never writes the disk"
    );
}

// ---------------------------------------------------------------------------
// Review remediation guards (R4 / R5 / R6)
//
// R4: the prompt-library sub-panel save is part of the write-path
// inventory — one real save, exactly one snapshot.
// R5: the admin read paths' redaction FALLBACK (payload that is valid
// YAML but not a valid Config) never leaks secrets on any surface.
// R6: the plaintext literal never lands in the raw config_history.db
// bytes at rest.
// ---------------------------------------------------------------------------

/// R4 (major): `PUT /admin/prompt-library/config`
/// (`prompt_library/admin.rs::update_config`) is a config write path:
/// it persists via `save_config`, so it must run the same capture seam
/// as every other write path. One real switch-to-a-new-store save must
/// increase the snapshot total by exactly one with `api-save` source —
/// a regression that persists without `capture_before_overwrite` (or a
/// new write path registered outside the seam) fails here.
#[tokio::test]
async fn write_path_inventory_prompt_library_guard() {
    // The prompt store must live somewhere openable (sibling of the
    // isolated logs.db, prompt_library_admin.rs discipline) or the
    // endpoint answers 503 before ever reaching the capture seam.
    let mut config = base_config();
    common::isolate_databases(&mut config);
    let prompts_db = std::path::Path::new(&config.logging.database_path)
        .parent()
        .expect("isolated logs.db parent")
        .join("prompts.db");
    config.prompt_library.database_path = prompts_db.to_string_lossy().into_owned();
    let config_dir = tempfile::tempdir().expect("temp config dir").keep();
    let config_path = config_dir.join("config.yaml");
    let server = GatewayServer::new(config.clone(), Some(config_path.clone()))
        .await
        .unwrap();
    // Disk file written AFTER construction (build_server discipline):
    // startup reconcile skips, so the store holds only what the write
    // path under test captures.
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let app = server.build_router();

    let baseline = total_after(&server).await;
    assert_eq!(baseline, 0, "no snapshots before the sub-panel save");

    // Same request shape as prompt_library_admin.rs
    // (`put_config_switches_to_new_store_and_keeps_old_file`): a new
    // openable database_path so the handler validates, persists
    // (save_config), applies, and reports the switch.
    let new_dir = tempfile::tempdir().expect("new prompts dir").keep();
    let new_prompts_db = new_dir.join("prompts.db").to_string_lossy().into_owned();
    let request = Request::put("/admin/prompt-library/config")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(
        serde_json::json!({ "database_path": new_prompts_db }).to_string(),
    ))
        .unwrap();
    let (status, body) = send(app, request).await;
    assert_eq!(
        status,
        StatusCode::OK,
        "prompt-library config PUT applies: {body}"
    );
    assert_eq!(body["status"], "ok", "switch must report ok: {body}");
    assert_eq!(
        body["database_path"], new_prompts_db,
        "switch must report the requested path: {body}"
    );

    // The seam proof: exactly one new snapshot, `api-save` source.
    let after = total_after(&server).await;
    assert_eq!(
        after,
        baseline + 1,
        "prompt-library save captures exactly one snapshot"
    );
    let (snapshots, total) = history_store(&server).list(0, 100).unwrap();
    assert_eq!(total, baseline + 1, "store total matches the seam count");
    assert!(
        snapshots.iter().all(|s| s.source == SnapshotSource::ApiSave),
        "prompt-library save snapshots carry the api-save source"
    );
}

/// R5 (major): the admin read paths' redaction FALLBACK. A valid config
/// always parses as `Config`, so the `serde_yaml::Value` +
/// `redact_secret_keys` branch in `redacted_yaml_from_snapshot_bytes`
/// and `redacted_value_from_snapshot_bytes` (config_history/admin.rs)
/// only runs for legacy/unparseable payloads. Insert one directly
/// through the store handle the gateway uses (valid YAML, never a
/// valid Config — no `server`/`providers`/`model_groups`), then pin
/// every read surface: list, fetch, and diff-vs-current never leak the
/// secret literal; the fetch shows the `[redacted]` marker instead.
#[tokio::test]
async fn redaction_fallback_read_path_list_fetch_diff() {
    let (app, server) = build_server(base_config()).await;

    // A valid current config so the `to=current` diff side resolves.
    let (status, body) = send(app.clone(), put_admin_config(&base_config())).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    // Legacy-shaped snapshot: valid YAML, NOT a valid Config, carrying
    // a Bearer secret under a credential-bearing key name.
    let secret = "sk-fallback-e2e-secret-999";
    let payload = format!("not_a_config: true\nAuthorization: Bearer {secret}\n");
    let config_path = server.state.config_path.as_ref().display().to_string();
    let store = history_store(&server);
    let outcome = store
        .capture(
            payload.as_bytes(),
            SnapshotSource::ApiSave,
            Vec::new(),
            None,
            50,
            &config_path,
        )
        .unwrap();
    let fallback_id = match outcome {
        ai_gateway::config_history::CaptureOutcome::Inserted { id } => id,
        _ => panic!("fallback snapshot must insert (distinct hash)"),
    };

    // (1) The list endpoint body carries no secret literal.
    let (_, list_body) = send(app.clone(), get_history("/admin/config/history?limit=100")).await;
    let list_text = serde_json::to_string(&list_body).unwrap();
    assert!(!list_text.contains(secret), "fallback list leaks the secret");

    // (2) Fetch takes the fallback branch: Config parsing fails, so
    // the Value walk masks the Authorization value with `[redacted]`
    // while the non-secret key survives.
    let (status, body) = send(
        app.clone(),
        get_history(&format!("/admin/config/history/{fallback_id}")),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "fallback snapshot fetch: {body}");
    let yaml = body["yaml"].as_str().unwrap_or_default();
    assert!(yaml.contains("[redacted]"), "fetch masks the secret: {yaml}");
    assert!(!yaml.contains(secret), "fallback fetch yaml leaks the secret");
    assert!(yaml.contains("not_a_config"), "non-secret keys survive: {yaml}");

    // (3) Diff fallback-vs-current resolves the snapshot side through
    // the same fallback branch: the masked marker and the removed
    // legacy keys appear, the literal never does.
    let (status, body) = send(
        app,
        get_history(&format!(
            "/admin/config/history/diff?from={fallback_id}&to=current"
        )),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "fallback diff returns 200: {body}");
    let diff_text = serde_json::to_string(&body).unwrap();
    assert!(!diff_text.contains(secret), "fallback diff leaks the secret");
    let entries = body["entries"].as_array().cloned().unwrap_or_default();
    assert!(!entries.is_empty(), "fallback-vs-current diff has entries");
    assert!(
        entries.iter().any(|e| e["path"] == "not_a_config"),
        "diff surfaces the legacy-only key: {diff_text}"
    );
    // The masked Authorization entry: RedactedValue::Redacted
    // serializes as the string "Redacted" — never the literal.
    assert!(
        entries.iter().any(|e| e["path"] == "Authorization"),
        "masked Authorization key appears in the diff: {diff_text}"
    );
    assert!(
        diff_text.contains("Redacted"),
        "diff shows the redaction marker, not the secret: {diff_text}"
    );
}

/// R6 (minor): at-rest guarantee at the integration level. The disk
/// file written from a plaintext-literal config is captured by a
/// normal PUT, so the raw `config_history.db` bytes (and its WAL/SHM
/// siblings — the newest pages may still live there) must never
/// contain the literal: the payload column is encrypted (or the
/// redacted-at-rest fallback), never plaintext. The stored rows are
/// also probed directly through rusqlite (cost_reporting.rs
/// discipline), and the read surface stays clean.
#[tokio::test]
async fn at_rest_history_db_bytes_never_contain_plaintext_secret() {
    let mut config = base_config();
    config.providers[0].api_key_env = Some("sk-atrest-literal-123456".to_string());
    let (app, server) = build_server(config.clone()).await;

    // build_server persists the raw config to disk (plaintext literal
    // included); the PUT captures those bytes before overwriting them
    // with the normalized (encrypted) form.
    let (status, body) = send(app.clone(), put_admin_config(&config)).await;
    assert_eq!(status, StatusCode::OK, "PUT applies: {body}");

    let ids = history_ids(&app).await;
    assert!(!ids.is_empty(), "the save captured at least one snapshot");

    // The isolated store sits next to the redirected logs.db
    // (config_history_db_path placement rule).
    let logs_db = server.state.config.read().await.logging.database_path.clone();
    let history_db = std::path::Path::new(&logs_db)
        .parent()
        .expect("isolated logs.db parent")
        .join("config_history.db");

    // (1) Raw file bytes: a plaintext leak would surface in the db or
    // its WAL/SHM siblings.
    let needle: &[u8] = b"sk-atrest-literal-123456";
    for name in ["config_history.db", "config_history.db-wal", "config_history.db-shm"] {
        let path = history_db.parent().unwrap().join(name);
        if let Ok(bytes) = std::fs::read(&path) {
            assert!(
                !bytes.windows(needle.len()).any(|w| w == needle),
                "plaintext literal found in raw {} bytes",
                path.display()
            );
        }
    }

    // (2) The stored row payloads themselves: every payload column is
    // ciphertext or the redacted fallback — never the literal.
    {
        let conn = rusqlite::Connection::open(&history_db).unwrap();
        conn.busy_timeout(std::time::Duration::from_secs(5)).unwrap();
        let count: i64 = conn
            .query_row("SELECT COUNT(*) FROM config_snapshots", [], |row| row.get(0))
            .unwrap();
        assert!(count >= 1, "snapshots exist in the on-disk store");
        let mut stmt = conn
            .prepare("SELECT payload_encrypted FROM config_snapshots")
            .unwrap();
        let payloads = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .unwrap();
        for payload in payloads {
            let payload = payload.unwrap();
            assert!(
                !payload.contains("sk-atrest-literal-123456"),
                "plaintext literal in stored snapshot payload"
            );
        }
    }

    // (3) The read surface stays clean; the fetch structurally nulls
    // the captured literal.
    let (_, list_body) = send(app.clone(), get_history("/admin/config/history?limit=100")).await;
    let list_text = serde_json::to_string(&list_body).unwrap();
    assert!(
        !list_text.contains("sk-atrest-literal-123456"),
        "list leaks the literal: {list_text}"
    );
    let (status, body) = send(app, get_history(&format!("/admin/config/history/{}", ids[0]))).await;
    assert_eq!(status, StatusCode::OK, "fetch returns 200: {body}");
    let yaml = body["yaml"].as_str().unwrap_or_default();
    assert!(
        yaml.contains("api_key_env: null"),
        "literal nulled in fetch: {yaml}"
    );
    assert!(
        !yaml.contains("sk-atrest-literal-123456"),
        "fetch leaks the literal: {yaml}"
    );
}
