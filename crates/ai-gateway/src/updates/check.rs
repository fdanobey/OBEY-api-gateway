//! Update-system background checker and shared update state.

use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use semver::Version;
use serde::Serialize;
use tokio::sync::{watch, Mutex, RwLock};

use crate::updates::install_mode::InstallMode;
use crate::updates::manifest::{
    fetch_manifest, is_newer, Asset, AssetKind, Manifest, ManifestClient, ManifestError, Platform,
};

/// Release repository the checker polls (fixed by design: the only
/// config surface is `updates.enabled`).
const UPDATE_REPO: &str = "fdanobey/OBEY-api-gateway";
/// Fixed daily cadence (requirement 3.1; not configurable).
const CHECK_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
/// Delay before the first check after startup (mirrors the
/// model-deprecation scanner's startup-scan pattern and keeps
/// `GatewayServer::new` test-safe: no fetch fires at construction).
const STARTUP_DELAY: Duration = Duration::from_secs(15);

/// Platform the checker selects assets for. Unsupported targets keep
/// a placeholder value so checks stay informational (no matching
/// asset is published for them, so `applicable` is `None`).
#[cfg(all(windows, target_arch = "x86_64"))]
const CURRENT_PLATFORM: Platform = Platform::WindowsX86_64;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const CURRENT_PLATFORM: Platform = Platform::LinuxX86_64;
#[cfg(not(any(
    all(windows, target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "x86_64")
)))]
const CURRENT_PLATFORM: Platform = Platform::WindowsX86_64;

fn current_version() -> Version {
    Version::parse(env!("CARGO_PKG_VERSION")).expect("CARGO_PKG_VERSION is valid semver")
}

/// Asset kind the running variant consumes (docker deployments are
/// check-only, so they track the portable artifact informationally).
fn kind_for_mode(mode: InstallMode) -> AssetKind {
    match mode {
        InstallMode::Installer => AssetKind::Installer,
        InstallMode::Docker | InstallMode::Portable => AssetKind::Portable,
    }
}

fn mode_label(mode: InstallMode) -> &'static str {
    match mode {
        InstallMode::Docker => "docker",
        InstallMode::Installer => "installer",
        InstallMode::Portable => "portable",
    }
}

/// Version plus release timestamp of the newest seen manifest.
#[derive(Debug, Clone)]
pub struct ManifestSummary {
    pub version: Version,
    pub released_at: String,
}

/// In-memory update state (update-system design, Component 3).
#[derive(Debug, Clone)]
pub struct UpdateState {
    pub current_version: Version,
    pub latest: Option<ManifestSummary>,
    pub applicable: Option<Asset>,
    pub mode: InstallMode,
    pub last_check_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
    pub apply_in_progress: bool,
}

impl Default for UpdateState {
    fn default() -> Self {
        Self::new()
    }
}

impl UpdateState {
    pub fn new() -> Self {
        Self {
            current_version: current_version(),
            latest: None,
            applicable: None,
            mode: InstallMode::detect(),
            last_check_at: None,
            last_error: None,
            apply_in_progress: false,
        }
    }

    /// True when the manifest reports a strictly newer version AND an
    /// artifact applicable to this deployment exists.
    pub fn update_available(&self) -> bool {
        self.latest
            .as_ref()
            .is_some_and(|latest| is_newer(&self.current_version, &latest.version))
            && self.applicable.is_some()
    }
}

/// Serializable snapshot for the admin API (update-system task 7).
#[derive(Debug, Clone, Serialize)]
pub struct UpdateSnapshot {
    pub current_version: String,
    pub latest_version: Option<String>,
    pub released_at: Option<String>,
    pub update_available: bool,
    pub applicable: Option<Asset>,
    pub mode: &'static str,
    pub last_check_at: Option<String>,
    pub last_error: Option<String>,
    pub apply_in_progress: bool,
}

impl UpdateSnapshot {
    pub fn from_state(state: &UpdateState) -> Self {
        Self {
            current_version: state.current_version.to_string(),
            latest_version: state
                .latest
                .as_ref()
                .map(|latest| latest.version.to_string()),
            released_at: state.latest.as_ref().map(|latest| latest.released_at.clone()),
            update_available: state.update_available(),
            applicable: state.applicable.clone(),
            mode: mode_label(state.mode),
            last_check_at: state.last_check_at.map(|at| at.to_rfc3339()),
            last_error: state.last_error.clone(),
            apply_in_progress: state.apply_in_progress,
        }
    }
}

/// Apply one completed fetch to the shared state: success records the
/// manifest summary and the applicable asset; failure records only
/// the user-safe error and last-check time (no other state changes —
/// requirement 3.5). No lock is held across the fetch itself: callers
/// complete the fetch first and pass the result in.
pub async fn perform_check(
    state: &Arc<RwLock<UpdateState>>,
    result: Result<Manifest, ManifestError>,
) {
    let mut guard = state.write().await;
    guard.last_check_at = Some(Utc::now());
    match result {
        Ok(manifest) => {
            let kind = kind_for_mode(guard.mode);
            let applicable = manifest.asset_for(CURRENT_PLATFORM, kind).cloned();
            guard.latest = Some(ManifestSummary {
                version: manifest.version,
                released_at: manifest.released_at,
            });
            guard.applicable = applicable;
            guard.last_error = None;
        }
        Err(error) => {
            tracing::warn!(error = %error, "update manifest check failed");
            guard.last_error = Some(error.to_string());
        }
    }
}

/// Daily update checker. The background loop is spawned only by
/// [`crate::gateway::GatewayServer::start_with_shutdown`] (when
/// `updates.enabled`) and started/stopped on hot-reload by
/// `apply_runtime_config_update` — construction alone never fetches.
pub struct UpdateChecker {
    state: Arc<RwLock<UpdateState>>,
    client: Option<ManifestClient>,
    shutdown_tx: watch::Sender<bool>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl UpdateChecker {
    pub fn new(state: Arc<RwLock<UpdateState>>) -> Self {
        Self {
            state,
            client: ManifestClient::new().ok(),
            shutdown_tx: watch::channel(false).0,
            task: Mutex::new(None),
        }
    }

    /// One on-demand check (requirement 3.2): a fresh single-fetch
    /// immediately, outside the schedule. Deliberately not gated on
    /// `updates.enabled` — the operator asked explicitly.
    pub async fn trigger_check(&self) {
        let result = match &self.client {
            Some(client) => fetch_manifest(client, UPDATE_REPO).await,
            None => Err(ManifestError::Client),
        };
        perform_check(&self.state, result).await;
    }

    /// Start the daily loop if it is not already running. Resets the
    /// shutdown flag so a freshly subscribed receiver stays alive.
    pub async fn ensure_running(self: &Arc<Self>) {
        let mut guard = self.task.lock().await;
        if guard.is_some() {
            return;
        }
        let _ = self.shutdown_tx.send(false);
        let checker = Arc::clone(self);
        let shutdown = self.shutdown_tx.subscribe();
        let handle = tokio::spawn(async move {
            checker.run_loop(shutdown).await;
        });
        *guard = Some(handle);
    }

    /// Stop the daily loop (hot-reload disable): wake it and wait for
    /// the loop task to exit.
    pub async fn stop(&self) {
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.task.lock().await.take() {
            let _ = handle.await;
        }
    }

    async fn run_loop(self: Arc<Self>, mut shutdown: watch::Receiver<bool>) {
        let first = tokio::time::Instant::now() + STARTUP_DELAY;
        let mut interval = tokio::time::interval_at(first, CHECK_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                changed = shutdown.changed() => {
                    if changed.is_err() || *shutdown.borrow() {
                        break;
                    }
                }
                _ = interval.tick() => {
                    // Exactly one fetch attempt per tick (the
                    // manifest client is single-attempt by
                    // construction); no config lock is held across
                    // the await.
                    let result = match &self.client {
                        Some(client) => fetch_manifest(client, UPDATE_REPO).await,
                        None => Err(ManifestError::Client),
                    };
                    perform_check(&self.state, result).await;
                }
            }
        }
        tracing::debug!("update checker background loop stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_with(version: &str) -> Arc<RwLock<UpdateState>> {
        let mut state = UpdateState::new();
        state.current_version = Version::parse(version).unwrap();
        Arc::new(RwLock::new(state))
    }

    fn manifest_with(version: &str) -> Manifest {
        Manifest {
            version: Version::parse(version).unwrap(),
            released_at: "2026-12-01T00:00:00Z".to_string(),
            assets: vec![Asset {
                name: "ai-gateway-windows-x86_64.zip".to_string(),
                url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v1.1.0/ai-gateway-windows-x86_64.zip".to_string(),
                sha256: "a".repeat(64),
                platform: Platform::WindowsX86_64,
                kind: AssetKind::Portable,
            }],
        }
    }

    #[tokio::test]
    async fn perform_check_success_updates_state() {
        let state = state_with("1.0.0");
        state.write().await.last_error = Some("older failure".to_string());
        perform_check(&state, Ok(manifest_with("1.1.0"))).await;
        let guard = state.read().await;
        assert_eq!(guard.latest.as_ref().unwrap().version, Version::parse("1.1.0").unwrap());
        assert!(guard.applicable.is_some() || guard.mode == InstallMode::Installer);
        assert!(guard.last_error.is_none());
        assert!(guard.last_check_at.is_some());
        assert!(guard.update_available());
    }

    #[tokio::test]
    async fn perform_check_failure_only_sets_error() {
        let state = state_with("1.0.0");
        perform_check(&state, Ok(manifest_with("1.1.0"))).await;
        perform_check(&state, Err(ManifestError::Fetch)).await;
        let guard = state.read().await;
        assert!(guard.last_error.is_some());
        assert!(guard.latest.is_some());
        assert!(guard.applicable.is_some());
        assert!(guard.update_available());
    }

    #[tokio::test]
    async fn same_version_is_not_newer() {
        let state = state_with("1.1.0");
        perform_check(&state, Ok(manifest_with("1.1.0"))).await;
        assert!(!state.read().await.update_available());
    }

    #[tokio::test]
    async fn kind_for_mode_mapping() {
        assert_eq!(kind_for_mode(InstallMode::Installer), AssetKind::Installer);
        assert_eq!(kind_for_mode(InstallMode::Portable), AssetKind::Portable);
        assert_eq!(kind_for_mode(InstallMode::Docker), AssetKind::Portable);
    }

    #[tokio::test]
    async fn checker_stops_and_restarts() {
        let checker = Arc::new(UpdateChecker::new(state_with("1.0.0")));
        checker.ensure_running().await;
        assert!(checker.task.lock().await.is_some());
        checker.stop().await;
        assert!(checker.task.lock().await.is_none());
        checker.ensure_running().await;
        assert!(checker.task.lock().await.is_some());
        checker.stop().await;
    }
}
