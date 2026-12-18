pub mod admin;
pub mod diff;
pub mod store;

pub use store::{
    CaptureOutcome, HistoryStore, HistoryStoreError, SnapshotSource, SnapshotSummary,
};

/// Capture a snapshot of the on-disk config file before a write path
/// overwrites it (config-change-safety-net, Task 4).
///
/// Best-effort by contract: a disabled history (`max_snapshots = 0`), a
/// degraded in-memory fallback store, an unreadable config file, or a
/// store failure only logs — the triggering save is NEVER failed or
/// delayed by capture errors. The config read lock is held only to copy
/// `max_snapshots` out, never across an await. Store work runs on the
/// blocking pool (the store is sync-only).
///
/// Degraded stores (remediation): when
/// `state.config_history_degraded` is set the capture no-ops — writing
/// into the in-memory fallback would "succeed" and then vanish on
/// restart, an availability lie. The flag is a plain bool, immutable
/// after construction, so the read needs no lock.
///
/// `replacing` is the new config the caller is about to persist; the
/// redacted diff of (disk form, replacing form) becomes the snapshot
/// summary. A disk file that fails to parse yields an empty summary —
/// the snapshot payload is the raw bytes, which remain restorable.
///
/// Actor identity (finding F-34, Req 18.2): callers with a known
/// requester use `capture_before_overwrite_by`; this wrapper records
/// the `"system"` actor for startup/background captures.
pub async fn capture_before_overwrite(
    state: &crate::gateway::AppState,
    source: SnapshotSource,
    replacing: &crate::config::Config,
) {
    capture_before_overwrite_by(state, source, replacing, "system", None).await;
}

/// `capture_before_overwrite` with an explicit actor identity: `actor`
/// is the admin Basic-auth username (or `"anonymous"`/`"system"`) and
/// `peer_ip` the best-effort client address, both persisted on the
/// snapshot summary row (Req 18.2).
pub async fn capture_before_overwrite_by(
    state: &crate::gateway::AppState,
    source: SnapshotSource,
    replacing: &crate::config::Config,
    actor: &str,
    peer_ip: Option<&str>,
) {
    if state.config_history_degraded {
        tracing::warn!(
            "config history: capture skipped (store degraded: running on the in-memory fallback)"
        );
        return;
    }
    let max_snapshots = state.config.read().await.config_history.max_snapshots;
    if max_snapshots == 0 {
        return;
    }
    let config_path = state.config_path.as_ref().clone();
    let store = state.config_history.clone();
    let replacing = replacing.clone();
    let config_path_str = config_path.display().to_string();
    let actor = actor.to_string();
    let peer_ip = peer_ip.map(str::to_string);
    let outcome = tokio::task::spawn_blocking(move || {
        let bytes = match std::fs::read(&config_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(
                    path = %config_path.display(),
                    error = %error,
                    "config history: capture skipped (config file unreadable)"
                );
                return;
            }
        };
        let summary = match serde_yaml::from_slice::<crate::config::Config>(&bytes) {
            Ok(disk) => diff::diff_configs(&diff::redact_form(&disk), &diff::redact_form(&replacing)),
            Err(_) => Vec::new(),
        };
        if let Err(error) = store.capture_by(
            &bytes,
            source,
            summary,
            None,
            max_snapshots,
            &config_path_str,
            &actor,
            peer_ip.as_deref(),
        ) {
            tracing::warn!(error = %error, "config history: snapshot capture failed");
        }
    })
    .await;
    if outcome.is_err() {
        tracing::warn!("config history: capture task failed");
    }
}

/// Record the applied hash of the current on-disk config file after a
/// successful save+apply (config-change-safety-net, Task 4). Callers
/// invoke this AFTER the new config is persisted and applied; it hashes
/// the bytes now on disk and updates `applied_state`. Best-effort: a
/// missing file or store failure only logs. A degraded store skips the
/// write entirely — the in-memory fallback's applied hash would be
/// lost on restart and could mask real drift after recovery.
pub async fn record_applied_hash_for_current(state: &crate::gateway::AppState) {
if state.config_history_degraded {
return;
}
let max_snapshots = state.config.read().await.config_history.max_snapshots;
    if max_snapshots == 0 {
        return;
    }
    let config_path = state.config_path.as_ref().clone();
    let store = state.config_history.clone();
    let outcome = tokio::task::spawn_blocking(move || {
        let bytes = match std::fs::read(&config_path) {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(
                    path = %config_path.display(),
                    error = %error,
                    "config history: applied-hash recording skipped (config file unreadable)"
                );
                return;
            }
        };
        if let Err(error) = store.record_applied_hash(&crate::config_history::store::sha256_hex(
            &bytes,
        )) {
            tracing::warn!(error = %error, "config history: recording applied hash failed");
        }
    })
    .await;
    if outcome.is_err() {
        tracing::warn!("config history: applied-hash task failed");
    }
}
