//! Config-history admin endpoints
//! (config-change-safety-net, Tasks 5 and 6).
//!
//! Read-only surfaces over the snapshot store: list with drift state,
//! fetch one snapshot (redacted), and a two-sided diff (snapshot ids or
//! `current`). Every read path redacts before it serializes. The
//! history store is sync-only, so all store access runs through
//! `spawn_blocking`, matching the capture seam (`capture_before_overwrite`)
//! and the cost-report query discipline. The config read lock is held
//! only to copy values out, never across an await point.
//!
//! A disabled history (`max_snapshots = 0`) returns explicit empty
//! state, not errors: reads stay available so the panel can render.
//! The restore POST is the exception — it needs an enabled store, so
//! it answers 409 `disabled`. A DEGRADED store (on-disk open failed,
//! in-memory fallback active — remediation) answers the same shapes
//! as the disabled path on every endpoint: reads report
//! `enabled: false` with empty bodies (phantom in-memory rows are
//! never surfaced) and restore answers 409 `disabled`.

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::json;

use crate::admin::emit_admin_audit;
use crate::config_history::diff::{diff_configs, redact_form};
use crate::config_history::{SnapshotSource, SnapshotSummary};
use crate::gateway::AppState;

#[derive(Debug, Deserialize)]
struct ListParams {
    offset: Option<i64>,
    limit: Option<i64>,
}

#[derive(Debug, Deserialize)]
struct DiffParams {
    from: String,
    to: String,
}

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(list_history))
        .route("/diff", get(diff_history))
        .route("/{id}", get(get_snapshot))
        .route("/{id}/restore", post(restore_snapshot))
}

fn store_error_response(error: &crate::config_history::HistoryStoreError) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({
            "error": {
                "message": error.to_string(),
                "type": "history_store_error"
            }
        })),
    )
        .into_response()
}

fn join_error_response(error: &str, context: &str) -> Response {
    store_error_response(&crate::config_history::HistoryStoreError::Open(format!(
        "{context} task failed: {error}"
    )))
}

fn not_found_response(id: i64) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": {
                "message": format!("Snapshot {id} not found"),
                "type": "not_found"
            }
        })),
    )
        .into_response()
}

fn bad_request_response(message: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message,
                "type": "snapshot_unparseable"
            }
        })),
    )
        .into_response()
}

/// GET /admin/config/history — newest-first summaries plus drift state.
///
/// Drift compares the on-disk config bytes' hash with the recorded
/// applied hash. An unreadable config file is NOT drift (the file may
/// be mid-write or transiently locked): it reports `drift: false`
/// with a warning log, matching the capture seam's lenient posture.
async fn list_history(State(state): State<AppState>, Query(params): Query<ListParams>) -> Response {
let max_snapshots = state.config.read().await.config_history.max_snapshots;
if state.config_history_degraded {
// Degraded store (remediation): the in-memory fallback may hold
// rows from earlier this process, but they vanish on restart —
// reporting them would be phantom data. Answer the disabled shape
// so the panel shows the true state.
tracing::warn!(
"config history: list requested while store is degraded (in-memory fallback)"
);
let _ = params;
return (StatusCode::OK, Json(json!({
"snapshots": [],
"total": 0,
"drift": false,
"enabled": false
})))
.into_response();
}
if max_snapshots == 0 {
        return (StatusCode::OK, Json(json!({
            "snapshots": [],
            "total": 0,
            "drift": false,
            "enabled": false
        })))
            .into_response();
    }
    let offset = params.offset.unwrap_or(0).max(0);
    let limit = params.limit.unwrap_or(20).clamp(1, 100);
    let config_path = state.config_path.as_ref().clone();
    let store = state.config_history.clone();

    let outcome = tokio::task::spawn_blocking(move || {
        let (snapshots, total) = store.list(offset, limit)?;
        let drift = match std::fs::read(&config_path) {
            Ok(bytes) => {
                let disk_hash = crate::config_history::store::sha256_hex(&bytes);
                store
                    .latest_applied_hash()?
                    .is_none_or(|applied| applied != disk_hash)
            }
            Err(error) => {
                tracing::warn!(
                    path = %config_path.display(),
                    error = %error,
                    "config history: drift check skipped (config file unreadable)"
                );
                false
            }
        };
        Ok::<_, crate::config_history::HistoryStoreError>((snapshots, total, drift))
    })
    .await;

    match outcome {
        Ok(Ok((snapshots, total, drift))) => (
            StatusCode::OK,
            Json(json!({
                "snapshots": snapshots,
                "total": total,
                "drift": drift,
                "enabled": true
            })),
        )
            .into_response(),
        Ok(Err(error)) => store_error_response(&error),
        Err(error) => join_error_response(&error.to_string(), "history list"),
    }
}

/// GET /admin/config/history/{id} — one snapshot as redacted YAML plus
/// its row metadata. The payload bytes are decrypted (or already
/// redacted-at-rest), parsed, redacted, and re-serialized: the raw
/// plaintext payload never reaches the response.
async fn get_snapshot(State(state): State<AppState>, Path(id): Path<i64>) -> Response {
let max_snapshots = state.config.read().await.config_history.max_snapshots;
if state.config_history_degraded {
// Degraded store (remediation): reads would surface phantom
// in-memory rows; answer the disabled shape instead.
tracing::warn!(
"config history: snapshot {id} requested while store is degraded (in-memory fallback)"
);
return (StatusCode::OK, Json(json!({ "enabled": false }))).into_response();
}
if max_snapshots == 0 {
return (StatusCode::OK, Json(json!({ "enabled": false }))).into_response();
}
    let store = state.config_history.clone();

    let outcome = tokio::task::spawn_blocking(move || -> Result<Option<SnapshotDetail>, String> {
        let bytes = store
            .fetch_decrypted(id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| NOT_FOUND.to_string())?;
        let meta = store
            .get_snapshot_meta(id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| NOT_FOUND.to_string())?;
        let yaml = redacted_yaml_from_snapshot_bytes(&bytes)?;
        Ok(Some(SnapshotDetail { meta, yaml }))
    })
    .await;

    match outcome {
        Ok(Ok(Some(detail))) => (StatusCode::OK, Json(json!({
            "id": detail.meta.id,
            "created_at": detail.meta.created_at,
            "source": detail.meta.source,
            "yaml_sha256": detail.meta.yaml_sha256,
            "size_bytes": detail.meta.size_bytes,
            "summary": detail.meta.summary,
 "redacted_at_rest": detail.meta.redacted_at_rest,
 "restored_from": detail.meta.restored_from,
 "config_path": detail.meta.config_path,
 "yaml": detail.yaml
        })))
            .into_response(),
        Ok(Ok(None)) => not_found_response(id),
        Ok(Err(message)) if message == NOT_FOUND => not_found_response(id),
        Ok(Err(message)) => bad_request_response(message),
        Err(error) => join_error_response(&error.to_string(), "history fetch"),
    }
}

/// GET /admin/config/history/diff?from={id|current}&to={id|current} —
/// redacted diff entries between two snapshots, either side of which
/// may be `current` (the live config). `from == to` yields no entries.
async fn diff_history(
State(state): State<AppState>,
Query(params): Query<DiffParams>,
) -> Response {
let max_snapshots = state.config.read().await.config_history.max_snapshots;
if state.config_history_degraded {
// Degraded store (remediation): diffs would surface phantom
// in-memory snapshots; answer the disabled shape instead.
tracing::warn!(
"config history: diff requested while store is degraded (in-memory fallback)"
);
return (StatusCode::OK, Json(json!({
"entries": [],
"enabled": false
})))
.into_response();
}
if max_snapshots == 0 {
        return (StatusCode::OK, Json(json!({
            "entries": [],
            "enabled": false
        })))
            .into_response();
    }

    // Snapshot the live config now (lock held only for the clone).
    let current_form = if params.from == "current" || params.to == "current" {
        Some(redact_form(&state.config.read().await.clone()))
    } else {
        None
    };

    let from = params.from;
    let to = params.to;
    let store = state.config_history.clone();

    let outcome = tokio::task::spawn_blocking(move || -> Result<DiffOutcome, String> {
        let resolve =
            |side: &str| -> Result<serde_json::Value, String> {
                if side == "current" {
                    return current_form.clone().ok_or_else(|| MISSING_CURRENT.to_string());
                }
                let id: i64 = side
                    .parse()
                    .map_err(|_| format!("'{}' is neither a snapshot id nor 'current'", side))?;
                let bytes = store
                    .fetch_decrypted(id)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| NOT_FOUND.to_string())?;
                redacted_value_from_snapshot_bytes(&bytes)
            };
        let old = resolve(&from)?;
        let new = resolve(&to)?;
        Ok(DiffOutcome::Entries(diff_configs(&old, &new)))
    })
    .await;

    match outcome {
        Ok(Ok(DiffOutcome::Entries(entries))) => {
            (StatusCode::OK, Json(json!({ "entries": entries }))).into_response()
        }
        Ok(Err(message)) if message == NOT_FOUND => {
            not_found_diff_response("Snapshot not found")
        }
        Ok(Err(message)) if message == MISSING_CURRENT => {
            not_found_diff_response("No config loaded")
        }
        Ok(Err(message)) if message.starts_with('\'') => bad_request_response(message),
        Ok(Err(message)) => bad_request_response(message),
        Err(error) => join_error_response(&error.to_string(), "history diff"),
    }
}

enum DiffOutcome {
    Entries(Vec<crate::config_history::diff::ConfigDiffEntry>),
}

struct SnapshotDetail {
    meta: SnapshotSummary,
    yaml: String,
}

/// Sentinel error strings shared between the blocking closure and the
/// handler match, so the right HTTP shape (404 vs 400) is derived
/// without boxing error enums.
const NOT_FOUND: &str = "__snapshot_not_found__";
const MISSING_CURRENT: &str = "__current_missing__";
/// Sentinel for a snapshot payload that failed serde_yaml parsing.
const SNAPSHOT_UNPARSEABLE: &str = "__snapshot_unparseable__";

/// POST /admin/config/history/{id}/restore — one-action validated
/// rollback (config-change-safety-net, Task 6).
///
/// ORDER IS SPEC-CRITICAL:
/// 1. A disabled history (`max_snapshots = 0`) answers 409 — restore
///    needs the store to durably capture the pre-restore state first.
/// 2. Fetch + decrypt + parse the snapshot BEFORE anything changes; a
///    missing id is 404 with nothing captured, an unparseable payload
///    is 400 with state unchanged.
/// 3. PRE-RESTORE CAPTURE FIRST: the CURRENT on-disk bytes are
///    captured with source `Restore` and `restored_from = Some(id)` so
///    the pre-restore state is itself a restorable snapshot before any
///    write happens. The capture is best-effort — the restore never
///    fails because history capture failed (same discipline as the
///    `capture_before_overwrite` seam).
/// 4. Validate the snapshot config. Validation errors answer 400 with
///    details; the disk file and live state are untouched, and the
///    snapshot remains viewable/exportable.
/// 5. Reuse the exact `update_config` pipeline: `save_config` →
///    `apply_runtime_config_update` → `record_applied_hash_for_current`.
///    No second write path; validation happened before ANY write, so
///    partial application is impossible.
async fn restore_snapshot(
	State(state): State<AppState>,
	headers: HeaderMap,
	Path(id): Path<i64>,
) -> Response {
	let target = id.to_string();
	// Same whole-config write lock as PUT/PATCH/reload
	// (admin-panel-parity-remediation Req 6.3; F-09): the revision check
	// and the restore below run as one step, so a concurrent save cannot
	// interleave. An optional stale `X-Obey-Config-Revision` conflicts
	// before anything is captured or written (Req 6.2).
	let _write_guard = crate::admin::CONFIG_WRITE_LOCK.lock().await;
	if let Some(conflict) =
		crate::admin::config_revision_guard_conflict(&state, &headers).await
	{
		emit_admin_audit(&headers, "config_history.restore", &target, "failure");
		return conflict;
	}
	let max_snapshots = state.config.read().await.config_history.max_snapshots;
    if state.config_history_degraded {
    // Degraded store (remediation): restore would technically work
    // against the in-memory fallback, but its pre-restore capture
    // would vanish on restart (the rollback point is a lie) and the
    // restored snapshot itself disappears after a restart. 409 like
    // the disabled path — restore needs a durable store.
    tracing::warn!(
    "config history: restore {id} refused while store is degraded (in-memory fallback)"
    );
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return (
    StatusCode::CONFLICT,
    Json(json!({
    "error": {
    "message": "Config history is unavailable: the snapshot store could not be opened on disk (degraded). Fix the store's database path/permissions and restart to enable restore.",
    "type": "disabled"
    }
    })),
    )
    .into_response();
    }
    if max_snapshots == 0 {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return (
    StatusCode::CONFLICT,
    Json(json!({
    "error": {
    "message": "Config history is disabled: set config_history.max_snapshots > 0 to enable restore",
    "type": "disabled"
    }
    })),
    )
    .into_response();
    }

    // Fetch + decrypt + parse the snapshot BEFORE any change. A missing
    // id is 404 with nothing captured; unparseable bytes are 400.
    let store = state.config_history.clone();
    let fetched = tokio::task::spawn_blocking(
        move || -> Result<crate::config::Config, String> {
            let bytes = store
                .fetch_decrypted(id)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| NOT_FOUND.to_string())?;
            serde_yaml::from_slice::<crate::config::Config>(&bytes)
                .map_err(|_| SNAPSHOT_UNPARSEABLE.to_string())
        },
    )
    .await;
    let snapshot_config = match fetched {
    Ok(Ok(config)) => config,
    Ok(Err(message)) if message == NOT_FOUND => {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return not_found_response(id);
    }
    Ok(Err(message)) if message == SNAPSHOT_UNPARSEABLE => {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return bad_request_response("Snapshot payload is not a parseable config".to_string());
    }
    Ok(Err(message)) => {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return bad_request_response(message);
    }
    Err(error) => {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return join_error_response(&error.to_string(), "history restore fetch");
    }
    };

    // PRE-RESTORE CAPTURE FIRST — before ANY change. Read the current
    // disk bytes, summarize (current form → snapshot form, redacted on
    // both sides), and capture with source Restore + restored_from.
    // Best-effort: a failure only warns, the restore proceeds.
 let config_path = state.config_path.as_ref().clone();
 let store = state.config_history.clone();
 let snapshot_form = redact_form(&snapshot_config);
 let capture = tokio::task::spawn_blocking(move || -> Result<(), String> {
 let disk_bytes = match std::fs::read(&config_path) {
 Ok(bytes) => bytes,
 Err(error) => {
 tracing::warn!(
 path = %config_path.display(),
 error = %error,
 "config history: pre-restore capture skipped (config file unreadable)"
 );
 return Ok(());
 }
 };
 let summary = match serde_yaml::from_slice::<crate::config::Config>(&disk_bytes) {
 Ok(disk) => diff_configs(&redact_form(&disk), &snapshot_form),
 Err(_) => Vec::new(),
 };
 let config_path_str = config_path.display().to_string();
 if let Err(error) = store.capture(
 &disk_bytes,
 SnapshotSource::Restore,
 summary,
 Some(id),
 max_snapshots,
 &config_path_str,
 ) {
 tracing::warn!(error = %error, "config history: pre-restore snapshot capture failed");
 }
 Ok(())
 })
 .await;
    if capture.is_err() {
        tracing::warn!("config history: pre-restore capture task failed");
    }

    // Validate BEFORE any write (same rule as update_config): a failed
    // validation leaves the disk file, live state, and store untouched.
    if let Err(errors) = snapshot_config.validate() {
    let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": "Snapshot configuration validation failed",
    "type": "validation_error",
    "details": msgs
    }
    })),
    )
    .into_response();
    }

    // Restart-required or invalid component changes are rejected before
    // the write, so the disk file and live state stay untouched.
    if let Err(rejection) =
    crate::gateway::precheck_runtime_config_update(&state, &snapshot_config).await
    {
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    return rejection.into_response();
    }

// Reuse the exact update_config pipeline pieces (no second write
// path): save_config → apply_runtime_config_update → record applied
// hash. The security-mode stamp from update_config is not repeated
// here: the snapshot preserves the mode the config had when it was
// live, and re-resolving it is a pure function of the same config.
// Atomic save/apply (Req 5.1): keep the exact bytes being replaced so
// a pre-publish apply rejection can restore them. The pre-restore
// capture above is NOT reused for this — it is best-effort (a failed
// capture only warns), so rollback must not depend on it.
let config_path = state.config_path.as_ref().clone();
let saved = {
    let config_path = config_path.clone();
    let config_to_write = snapshot_config.clone();
    tokio::task::spawn_blocking(move || -> Result<(Option<Vec<u8>>, crate::config::Config), String> {
        let prior_file_bytes = std::fs::read(&config_path).ok();
        crate::config::validation::save_config(&config_path, &config_to_write)?;
        Ok((prior_file_bytes, config_to_write))
    })
    .await
    .unwrap_or_else(|error| Err(format!("config save task failed to run: {error}")))
};
let (prior_file_bytes, snapshot_config) = match saved {
    Ok((prior, config)) => (prior, config),
    Err(e) => {
        tracing::error!("Failed to write restored config file: {}", e);
        emit_admin_audit(&headers, "config_history.restore", &target, "failure");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": "Failed to write configuration file",
                    "type": "io_error"
                }
            })),
        )
            .into_response();
    }
};

if let Err(rejection) =
    crate::gateway::apply_runtime_config_update(&state, snapshot_config.clone()).await
{
    emit_admin_audit(&headers, "config_history.restore", &target, "failure");
    // Post-publish partial apply (Req 5.2): the live config WAS swapped
    // and only the memory component failed to reload — disclose instead
    // of erroring. Every other rejection is pre-publish: restore the
    // prior on-disk bytes so disk is not silently ahead of live.
    if crate::admin::is_post_publish_memory_failure(&rejection) {
        tracing::error!(
            "Restored config saved and published but memory reload failed: {}",
            rejection.message
        );
        return crate::admin::atomic_apply_partial_response(&state, &rejection.message).await;
    }
    return crate::admin::atomic_apply_rejected_response(&state, prior_file_bytes.as_deref(), &rejection);
}
    crate::config_history::record_applied_hash_for_current(&state).await;
    emit_admin_audit(&headers, "config_history.restore", &target, "success");

    tracing::info!("Configuration restored from snapshot {id} to {}", config_path.display());

    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "restored_from": id,
            "disclosure": "Applying the restored configuration resets runtime state (circuit breakers, rate limiters, retry budgets, sticky cache, HTTP clients) exactly like any config reload."
        })),
    )
        .into_response()
}
fn not_found_diff_response(message: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": {
                "message": message,
                "type": "not_found"
            }
        })),
    )
        .into_response()
}

/// Parse snapshot payload bytes into a fully redacted YAML string.
/// Structural redaction first (typed Config path); a payload that
/// fails typed parsing falls back to the store's key-name redaction
/// walk (the same one its no-master-key fallback uses) so
/// secret-bearing keys are still masked.
fn redacted_yaml_from_snapshot_bytes(bytes: &[u8]) -> Result<String, String> {
    if let Ok(config) = serde_yaml::from_slice::<crate::config::Config>(bytes) {
        let redacted = redact_form(&config);
        return serde_yaml::to_string(&redacted)
            .map_err(|e| format!("redacted snapshot serialization failed: {e}"));
    }
    match serde_yaml::from_slice::<serde_yaml::Value>(bytes) {
        Ok(mut value) => {
            crate::config_history::store::redact_secret_keys(&mut value);
            serde_yaml::to_string(&value)
                .map_err(|e| format!("redacted snapshot serialization failed: {e}"))
        }
        Err(e) => Err(format!("snapshot payload unparseable: {e}")),
    }
}

/// Parse snapshot payload bytes into a redacted serde_json Value.
fn redacted_value_from_snapshot_bytes(bytes: &[u8]) -> Result<serde_json::Value, String> {
    if let Ok(config) = serde_yaml::from_slice::<crate::config::Config>(bytes) {
        return Ok(redact_form(&config));
    }
    match serde_yaml::from_slice::<serde_yaml::Value>(bytes) {
        Ok(mut value) => {
            crate::config_history::store::redact_secret_keys(&mut value);
            serde_json::to_value(&value)
                .map_err(|e| format!("redacted snapshot conversion failed: {e}"))
        }
        Err(e) => Err(format!("snapshot payload unparseable: {e}")),
    }
}
