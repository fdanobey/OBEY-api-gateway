// The tray feature is still being wired up: several helper methods and fields
// are defined ahead of their call sites. Allow dead_code across the tray
// submodules so an in-progress `--features tray` build stays warning-clean.
#[allow(dead_code)]
mod icon;
#[allow(dead_code)]
mod manager;
#[allow(dead_code)]
mod menu;
#[allow(dead_code)]
mod notification;
mod single_instance;
#[allow(dead_code)]
mod splash;

use std::fs;
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use crate::config::Config;

pub use icon::TrayIconHandle;
pub use manager::TrayManager;
pub use menu::{TrayMenu, TrayMenuAction};
pub use notification::NotificationManager;
pub use single_instance::{InstanceError, SingleInstanceGuard};
pub use splash::SplashScreen;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerStatus {
    pub is_running: bool,
    pub address: String,
    pub admin_path: String,
    pub dashboard_path: String,
    /// URL scheme derived from `tls.enabled` (Req 25.2; F-46): `https`
    /// when TLS is enabled, otherwise `http`.
    pub scheme: String,
}

impl ServerStatus {
    pub fn new(config: &Config) -> Self {
        Self {
            is_running: false,
            address: format!(
                "{}:{}",
                client_host_for_bind_host(&config.server.host),
                config.server.port
            ),
            admin_path: config.admin.path.clone(),
            dashboard_path: config.dashboard.path.clone(),
            scheme: url_scheme_for_tls(config.tls.as_ref().is_some_and(|tls| tls.enabled)),
        }
    }
}

/// URL scheme for browser-facing URLs (Req 25.2; F-46): `https` when
/// `tls.enabled`, else `http`.
pub fn url_scheme_for_tls(tls_enabled: bool) -> String {
    if tls_enabled {
        "https".to_string()
    } else {
        "http".to_string()
    }
}

impl ServerStatus {
    pub fn dashboard_url(&self) -> String {
        format!(
            "{}://{}{}",
            self.scheme,
            self.address,
            normalized_route_prefix(&self.dashboard_path)
        )
    }

    pub fn admin_url(&self) -> String {
        format!(
            "{}://{}{}",
            self.scheme,
            self.address,
            normalized_route_prefix(&self.admin_path)
        )
    }
}

/// Resolve the port the tray gateway will bind (preferred, or the
/// nearest available fallback) and rewrite `config_path` when the
/// configured port was taken (Req 25.5; F-49). Returns the updated
/// config together with the still-HELD probe listener (Req 25.11;
/// F-55): the caller must bind the port right after calling
/// [`PortProbe::release_for_bind`] so the probe→bind window stays
/// closed.
pub fn prepare_startup_config(
mut config: Config,
config_path: &Path,
) -> Result<(Config, PortProbe), TrayError> {
let probe = select_available_port_probe(&config.server.host, config.server.port)?;

if probe.port != config.server.port {
let configured_port = config.server.port;
config.server.port = probe.port;
// Stamp the resolved security mode (Req 1.10 / 25.5; F-49): this is
// a config write, so it persists the migrated marker exactly like
// every admin save path.
config.admin.security_mode =
Some(crate::admin::auth_policy::resolve_admin_security_mode(&config));
// Config-history safety net (Req 25.5; F-49): snapshot the PRE-rewrite
// bytes (the ORIGINAL configured port) before the overwrite. This
// persist runs BEFORE GatewayServer::new, so no AppState exists yet —
// open the history store directly at its documented sibling path. The
// capture follows the admin pattern (best-effort: never fails the
// rewrite).
capture_port_fallback_in_history(config_path, &config, configured_port);
crate::config::save_config(config_path, &config).map_err(TrayError::Configuration)?;

tracing::warn!(
bind_host = %config.server.host,
configured_port,
selected_port = probe.port,
config_path = %config_path.display(),
"Configured server port was unavailable; updated configuration to use a fallback port"
);
}

Ok((config, probe))
}

/// Config-history capture for the port-fallback rewrite (Req 25.5;
/// F-49). Mirrors `config_history::capture_before_overwrite_by`
/// (actor "system", source Startup) but talks to a fresh on-disk
/// store because the rewrite runs before `GatewayServer::new` builds
/// the shared one. Best-effort by contract: a disabled history
/// (`max_snapshots = 0`), an unreadable config file, or a store
/// failure only logs — the rewrite is never failed or delayed. The
/// pre-rewrite bytes themselves carry the ORIGINAL configured port,
/// so a restore brings it back; the diff summary shows
/// `server.port original -> fallback`.
fn capture_port_fallback_in_history(
config_path: &Path,
rewritten: &Config,
configured_port: u16,
) {
let max_snapshots = rewritten.config_history.max_snapshots;
if max_snapshots == 0 {
return;
}
let pre_bytes = match fs::read(config_path) {
Ok(bytes) => bytes,
Err(error) => {
tracing::warn!(
path = %config_path.display(),
%error,
"config history: port-fallback capture skipped (config file unreadable)"
);
return;
}
};
let store = match crate::config_history::HistoryStore::new(&config_history_db_path(
&rewritten.logging.database_path,
)) {
Ok(store) => store,
Err(error) => {
tracing::warn!(%error, "config history: port-fallback capture skipped (store open failed)");
return;
}
};
let summary = match serde_yaml::from_slice::<Config>(&pre_bytes) {
Ok(disk) => crate::config_history::diff::diff_configs(
&crate::config_history::diff::redact_form(&disk),
&crate::config_history::diff::redact_form(rewritten),
),
Err(_) => Vec::new(),
};
if let Err(error) = store.capture_by(
&pre_bytes,
crate::config_history::SnapshotSource::Startup,
summary,
None,
max_snapshots,
&config_path.display().to_string(),
"system",
None,
) {
tracing::warn!(error = %error, "config history: port-fallback snapshot capture failed");
return;
}
tracing::warn!(
configured_port,
selected_port = rewritten.server.port,
"config history: captured the pre-rewrite config (original port) before the port-fallback rewrite"
);
}

/// First-launch config persist (Req 25.1; F-45). The HTTP server is
/// already listening when this runs, so `PUT /admin/config` can run
/// concurrently. It takes the SAME config write lock as the admin save
/// paths (`admin::CONFIG_WRITE_LOCK`) and builds the persisted form
/// from the LIVE config under the lock — a concurrent admin save that
/// landed first is preserved instead of being clobbered by the stale
/// startup copy. The lock is held across capture → save → applied-hash
/// so the whole persist is one step (Req 6.3 discipline).
///
/// Config-history safety net (config-change-safety-net, Task 4):
/// capture the pre-overwrite bytes (source Startup — the persist is
/// part of the tray boot flow, not an admin save) before the write,
/// then record the applied hash afterwards. Best-effort: capture
/// failures never fail the first-launch persist.
pub async fn persist_first_launch_config(
state: &crate::gateway::AppState,
config_path: &Path,
) -> Result<(), TrayError> {
let _write_guard = crate::admin::CONFIG_WRITE_LOCK.lock().await;

let mut persisted = state.config.read().await.clone();
persisted.first_launch_completed = true;

crate::config_history::capture_before_overwrite(
state,
crate::config_history::SnapshotSource::Startup,
&persisted,
)
.await;

let config_path = config_path.to_path_buf();
let saved = tokio::task::spawn_blocking(move || crate::config::save_config(&config_path, &persisted))
.await
.map_err(|error| {
TrayError::Configuration(format!("first-launch config save task failed to run: {error}"))
})?;
saved.map_err(TrayError::Configuration)?;

crate::config_history::record_applied_hash_for_current(state).await;
Ok(())
}

/// `config_history.db` path for the pre-gateway port-fallback capture:
/// a sibling of the logs database — the same placement rule
/// `GatewayServer::new` uses (`config_history_db_path` there), so the
/// snapshot lands in the store the boot about to open.
fn config_history_db_path(logging_database_path: &str) -> PathBuf {
Path::new(logging_database_path)
.parent()
.filter(|parent| !parent.as_os_str().is_empty())
.unwrap_or_else(|| Path::new("."))
.join("config_history.db")
}

pub fn client_host_for_bind_host(host: &str) -> &str {
    match host {
        "0.0.0.0" | "::" | "[::]" => "127.0.0.1",
        _ => host,
    }
}

/// Decide whether the tray should post the admin lockout notification for
/// this config (spec: tray-frictionless-auth, Component 2). True only when
/// the admin panel is enabled AND the resolved admin security mode fails
/// closed to `Authenticated`; every open mode (`LoopbackOpen`,
/// `OpenWarnedLegacy`, `OpenOptIn`) stays silent, and a DISABLED admin
/// panel never warns about lockout at all (Req 25.13; F-57).
pub fn should_notify_admin_locked_out(config: &Config) -> bool {
config.admin.enabled
&& crate::admin::auth_policy::resolve_admin_security_mode(config)
== crate::config::AdminSecurityMode::Authenticated
}

/// (Req 25.11; F-55) Close the TOCTOU window between probing a port
/// and the server binding it: the probe listener is HELD until the
/// caller is about to bind, then released right before the bind via
/// [`PortProbe::release_for_bind`]. While held, no other process can
/// bind the same addr:port (Windows/macOS exclusive bind semantics),
/// so the fallback pick stays authoritative up to the real bind. The
/// server must bind immediately after the release; a loss to a racing
/// binder in that final gap surfaces as the usual bind error.
pub struct PortProbe {
listener: Option<TcpListener>,
pub port: u16,
}

impl PortProbe {
/// Drop the held listener so the server can bind the port. Must be
/// called immediately before the real bind.
pub fn release_for_bind(&mut self) {
self.listener = None;
}
}

/// (Req 25.11; F-55) Pick a port for `host` and hold the probe
/// listener until just before the server bind, so a port that is free
/// at probe time cannot be taken by another process before the bind
/// (the previous probe-then-drop design left that window open). The
/// probe listener is the real bind-hold: it stays bound until
/// [`PortProbe::release_for_bind`].
pub fn select_available_port_probe(host: &str, preferred_port: u16) -> Result<PortProbe, TrayError> {
if let Some(listener) = try_hold_port(host, preferred_port) {
return Ok(PortProbe {
listener: Some(listener),
port: preferred_port,
});
}

let higher_ports =
((preferred_port as u32 + 1).max(1024)..=u16::MAX as u32).map(|port| port as u16);
let lower_ports = (1024..preferred_port.max(1024)).map(|port| port as u16);

for candidate in higher_ports.chain(lower_ports) {
if let Some(listener) = try_hold_port(host, candidate) {
return Ok(PortProbe {
listener: Some(listener),
port: candidate,
});
}
}

Err(TrayError::Io(std::io::Error::new(
std::io::ErrorKind::AddrNotAvailable,
format!("No available fallback port found for host {host}"),
)))
}

fn try_hold_port(host: &str, port: u16) -> Option<TcpListener> {
TcpListener::bind((host, port)).ok()
}

#[cfg(test)]
fn port_is_available(host: &str, port: u16) -> bool {
TcpListener::bind((host, port)).is_ok()
}

fn normalized_route_prefix(path: &str) -> String {
    if path == "/" {
        return "/".to_string();
    }

    let trimmed = path.trim_end_matches('/');
    if trimmed.is_empty() {
        "/".to_string()
    } else {
        format!("{}/", trimmed)
    }
}

#[derive(Debug, Clone)]
pub struct TrayAssets {
    pub icon_path: PathBuf,
    pub logo_path: PathBuf,
}

const EMBEDDED_ICON_BYTES: &[u8] = include_bytes!("../../../../Assets/icon.ico");
const EMBEDDED_LOGO_BYTES: &[u8] = include_bytes!("../../../../Assets/logo.jpg");

impl Default for TrayAssets {
    fn default() -> Self {
        Self::resolve().unwrap_or_else(|_| Self {
            icon_path: PathBuf::from("Assets/icon.ico"),
            logo_path: PathBuf::from("Assets/logo.jpg"),
        })
    }
}

impl TrayAssets {
    pub fn resolve() -> Result<Self, TrayError> {
        Ok(Self {
            icon_path: resolve_or_extract_asset("icon.ico", EMBEDDED_ICON_BYTES)?,
            logo_path: resolve_or_extract_asset("logo.jpg", EMBEDDED_LOGO_BYTES)?,
        })
    }
}

fn resolve_or_extract_asset(file_name: &str, contents: &[u8]) -> Result<PathBuf, TrayError> {
    let mut candidates = Vec::new();

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join("Assets").join(file_name));
        }
    }

    if let Ok(current_dir) = std::env::current_dir() {
        candidates.push(current_dir.join("Assets").join(file_name));
    }

    #[cfg(target_os = "windows")]
    if let Ok(appdata) = std::env::var("APPDATA") {
        candidates.push(
            PathBuf::from(appdata)
                .join("ai-gateway")
                .join("Assets")
                .join(file_name),
        );
    }

    for candidate in &candidates {
        if candidate.exists() {
            return Ok(candidate.clone());
        }
    }

    let output_path = candidates
        .into_iter()
        .next()
        .unwrap_or_else(|| PathBuf::from("Assets").join(file_name));

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)?;
    }

    fs::write(&output_path, contents)?;
    Ok(output_path)
}

#[derive(Debug, thiserror::Error)]
pub enum TrayError {
    #[error("tray icon error: {0}")]
    Icon(String),
    #[error("tray menu error: {0}")]
    Menu(String),
    #[error("configuration error: {0}")]
    Configuration(String),
    #[error("tray notification error: {0}")]
    Notification(String),
    #[allow(dead_code)] // reserved error variant; not yet constructed
    #[error("splash screen error: {0}")]
    Splash(String),
 #[error("single instance error: {0}")]
 SingleInstance(#[from] InstanceError),
 #[error("browser launch error: {0}")]
 BrowserLaunch(String),
 #[error("I/O error: {0}")]
 Io(#[from] std::io::Error),
    #[error("image error: {0}")]
    Image(#[from] image::ImageError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{
        AdminConfig, CircuitBreakerConfig, ContextConfig, CorsConfig, DashboardConfig,
        ExactCacheConfig, LoggingConfig, ModelGroup, Provider, ProviderConnectionPoolConfig,
        ProviderModel, RetryConfig, ServerConfig, TrayConfig,
    };

    fn test_config(host: &str, port: u16) -> Config {
        Config {
            server: ServerConfig {
                host: host.to_string(),
                port,
                request_timeout_seconds: 30,
                max_request_size_mb: 10,
                public_url: None,
            },
            tls: None,
            admin: AdminConfig::default(),
            dashboard: DashboardConfig::default(),
            cors: CorsConfig::default(),
            providers: vec![Provider {
                name: "test-provider".to_string(),
                provider_type: "openai".to_string(),
                base_url: Some("http://localhost:11434".to_string()),
                api_key_env: None,
                api_key_encrypted: None,
                api_secret_env: None,
                api_secret_encrypted: None,
                auth_method: None,
                resolved_api_key: None,
                resolved_api_secret: None,
                region: None,
                timeout_seconds: 30,
                ttfb_timeout_seconds: None,
                total_timeout_seconds: None,
                buffered_upstream_streaming: None,
                disable_parallel_tool_calls: false,
                zero_data_retention: false,
                rate_limit_max_wait_ms: None,
                max_connections: 10,
                rate_limit_per_minute: 0,
        custom_headers: Default::default(),
        user_agent: None,
        connection_pool: ProviderConnectionPoolConfig::default(),
                budget: None,
                manual_models: vec![],
                global_inference_profile: false,
                cross_region_inference: false,
                custom_vpc_endpoint: false,
 prompt_caching: false,
 compression: None,
 memory: None,
 reasoning: true,
                codex_base_url_override: None,
                codex_model_override: None,
                instructions_override: None,
                max_rate_limit_cooldown_seconds: None,
                free_tier_preset: None,
            }],
 model_groups: vec![ModelGroup {
 strategy: Default::default(),
 name: "default".to_string(),
 version_fallback_enabled: false,
 compression: None,
 memory: None,
 structured_output: None,
 max_output_tokens: None,
 models: vec![ProviderModel {
 weight: 1,
 provider: "test-provider".to_string(),
 model: "gpt-4".to_string(),
 cost_per_million_input_tokens: 0.0,
 cost_per_million_output_tokens: 0.0,
 priority: 100,
 structured_output_passthrough: None,
 tier: None,
 context_window: 0,
 specializations: vec![],
 cost_per_million_cache_read_input_tokens: None,
 cost_per_million_cache_creation_input_tokens: None,
 cache_min_tokens: None,
 cache_support: None,
 cost_per_million_reasoning_tokens: None,
 reasoning_family: None,
 reasoning_parameter: None,
 accepted_efforts: None,
 deprecation_date: None,
 replacement_model: None,
 }],
 }],
            circuit_breaker: CircuitBreakerConfig::default(),
            retry: RetryConfig::default(),
            logging: LoggingConfig::default(),
            semantic_cache: None,
            exact_cache: ExactCacheConfig::default(),
            prometheus: None,
            context: ContextConfig::default(),
 compression: Default::default(),
 memory: None,
 first_launch_completed: false,
            tray: TrayConfig::default(),
            codex_instructions_url: None,
            streaming: None,
 virtual_keys: Default::default(),
 loop_detection: Default::default(),
 structured_output: None,
 guardrails: None,
 tool_compression: Default::default(),
 model_attestation: None,
            smart_routing: Default::default(),
            xhigh_models_allowlist: Default::default(),
            reasoning_models_allowlist: Default::default(),
 codex_search: None,
 web_search: None,
            cache_aware_routing: Default::default(),
            reasoning_compat: Default::default(),
            webhooks: Default::default(),
            opentelemetry: Default::default(),
 model_deprecations: Default::default(),
 performance_alerts: Default::default(),
 security: Default::default(),
 prompt_library: Default::default(),
 usage_anomaly_alerts: Default::default(),
 config_history: Default::default(),
 updates: Default::default(),
 secrets: Default::default(),
 }
}

    #[test]
    fn test_server_status_uses_loopback_host_for_wildcard_bind_address() {
        let status = ServerStatus::new(&test_config("0.0.0.0", 8080));

        assert_eq!(status.address, "127.0.0.1:8080");
        assert_eq!(status.dashboard_url(), "http://127.0.0.1:8080/dashboard/");
        assert_eq!(status.admin_url(), "http://127.0.0.1:8080/admin/");
    }

#[test]
fn test_prepare_startup_config_reassigns_busy_port_and_persists_it() {
let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
let occupied_port = listener.local_addr().unwrap().port();
let tempdir = tempfile::tempdir().unwrap();
let config_path = tempdir.path().join("config.yaml");
let mut config = test_config("127.0.0.1", occupied_port);
// Keep the pre-rewrite history capture inside the temp directory.
config.logging.database_path = tempdir.path().join("logs.db").display().to_string();

crate::config::save_config(&config_path, &config).unwrap();

let (updated, mut probe) = prepare_startup_config(config, &config_path).unwrap();
let reloaded = crate::config::load_and_validate_config(&config_path).unwrap();

assert_ne!(updated.server.port, occupied_port);
assert_eq!(reloaded.server.port, updated.server.port);
// Req 25.11 (F-55): the probe listener is held until released.
assert!(
port_is_available("127.0.0.1", updated.server.port) == false,
"probe listener must still hold the selected port"
);
probe.release_for_bind();
assert!(port_is_available("127.0.0.1", updated.server.port));
}

/// Req 25.5 (F-49): the port-fallback rewrite captures the PRE-rewrite
/// bytes (original configured port) into config history and stamps the
/// resolved security mode on the persisted config.
#[test]
fn tray_startup_integrity_port_fallback_captures_history_and_stamps_security_mode() {
let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
let occupied_port = listener.local_addr().unwrap().port();
let tempdir = tempfile::tempdir().unwrap();
let root = tempdir.path();
let config_path = root.join("config.yaml");

let mut config = test_config("127.0.0.1", occupied_port);
// Loopback bind + no auth section resolves to LoopbackOpen; the stamp
// must persist exactly that marker.
config.admin.security_mode = None;
config.admin.auth_section_present = false;
config.config_history.max_snapshots = 10;
config.logging.database_path = root.join("logs.db").display().to_string();
let original_yaml = serde_yaml::to_string(&config).unwrap();
std::fs::write(&config_path, &original_yaml).unwrap();

let (updated, probe) = prepare_startup_config(config, &config_path).unwrap();
let mut probe = probe;
probe.release_for_bind();

// The pre-rewrite snapshot restores the ORIGINAL configured port.
let store = crate::config_history::HistoryStore::new(&root.join("config_history.db")).unwrap();
let (snapshots, total) = store.list(0, 10).unwrap();
assert_eq!(total, 1, "exactly the pre-rewrite snapshot is expected");
let snapshot = &snapshots[0];
assert_eq!(snapshot.source, crate::config_history::SnapshotSource::Startup);
let restored = store.fetch_decrypted(snapshot.id).unwrap().unwrap();
let restored: Config = serde_yaml::from_slice(&restored).unwrap();
assert_eq!(
restored.server.port, occupied_port,
"the snapshot must carry the original configured port"
);
assert_ne!(updated.server.port, occupied_port);

// The summary diff discloses the port change (operator-facing).
let port_changes: Vec<_> = snapshot
.summary
.iter()
.filter(|entry| entry.path == "server.port")
.collect();
assert_eq!(port_changes.len(), 1, "summary must disclose server.port");

// The persisted config carries the stamped resolved security mode.
let reloaded = crate::config::load_and_validate_config(&config_path).unwrap();
assert_eq!(
reloaded.admin.security_mode,
Some(crate::config::AdminSecurityMode::LoopbackOpen),
"the rewrite must stamp the resolved security mode like every save path"
);
}

/// Req 25.11 (F-55): the probe holds the selected port against a second
/// binder until released.
#[test]
fn tray_startup_integrity_port_probe_holds_selected_port_until_released() {
let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
let preferred_port = listener.local_addr().unwrap().port();
drop(listener);

let mut probe = select_available_port_probe("127.0.0.1", preferred_port).unwrap();
assert_eq!(probe.port, preferred_port);
assert!(
TcpListener::bind(("127.0.0.1", preferred_port)).is_err(),
"the held probe must block a second binder on the selected port"
);

probe.release_for_bind();
assert!(
TcpListener::bind(("127.0.0.1", preferred_port)).is_ok(),
"the port must be bindable again right after the release"
);
}

/// Req 25.13 (F-57): a disabled admin panel never warns about lockout.
#[test]
fn tray_startup_integrity_should_notify_is_false_when_admin_panel_disabled() {
let mut config = auth_policy_test_config(
"server:\n host: 0.0.0.0\n port: 0\nproviders: []\nmodel_groups: []\n",
);
config.admin.enabled = false;
config.admin.auth.enabled = true;
assert!(!should_notify_admin_locked_out(&config));
}

    fn auth_policy_test_config(yaml: &str) -> Config {
        serde_yaml::from_str(yaml).expect("test config must parse")
    }

    #[test]
    fn should_notify_admin_locked_out_is_true_for_authenticated_config() {
        let mut config = auth_policy_test_config(
            "server:\n  host: 0.0.0.0\n  port: 0\nproviders: []\nmodel_groups: []\n",
        );
        config.admin.auth.enabled = true;
        assert!(should_notify_admin_locked_out(&config));
    }

    #[test]
    fn should_notify_admin_locked_out_is_true_for_non_loopback_explicit_auth_section() {
        let mut config = auth_policy_test_config(
            "server:\n  host: 0.0.0.0\n  port: 0\nproviders: []\nmodel_groups: []\n",
        );
        config.admin.auth_section_present = true;
        assert!(should_notify_admin_locked_out(&config));
    }

    #[test]
    fn should_notify_admin_locked_out_is_false_for_loopback_open_config() {
        let mut config = auth_policy_test_config(
            "server:\n  host: 127.0.0.1\n  port: 0\nproviders: []\nmodel_groups: []\n",
        );
        config.admin.auth_section_present = true;
        assert!(!should_notify_admin_locked_out(&config));
    }

    #[test]
    fn should_notify_admin_locked_out_is_false_for_open_warned_legacy_config() {
        let mut config = auth_policy_test_config(
            "server:\n  host: 192.168.1.110\n  port: 0\nproviders: []\nmodel_groups: []\n",
        );
        config.admin.auth_section_present = false;
        assert!(!should_notify_admin_locked_out(&config));
    }

#[test]
fn should_notify_admin_locked_out_is_false_for_open_opt_in_config() {
    let mut config = auth_policy_test_config(
        "server:\n  host: 192.168.1.110\n  port: 0\nproviders: []\nmodel_groups: []\n",
    );
    config.admin.auth.allow_unauthenticated_non_loopback = true;
    config.admin.auth_section_present = false;
    assert!(!should_notify_admin_locked_out(&config));
}

/// Req 25.2 (F-46): browser URLs derive their scheme from `tls.enabled`.
#[test]
fn tray_runtime_hardening_urls_are_https_when_tls_enabled() {
    let mut config = test_config("127.0.0.1", 8443);
    config.tls = Some(crate::config::TlsConfig {
        enabled: true,
        cert_path: "certs/cert.pem".to_string(),
        key_path: "certs/key.pem".to_string(),
    });

    let status = ServerStatus::new(&config);
    assert_eq!(status.scheme, "https");
    assert!(status.admin_url().starts_with("https://127.0.0.1:8443/"));
    assert!(status.dashboard_url().starts_with("https://127.0.0.1:8443/"));
    assert!(!status.admin_url().contains("http://"));
}

/// Req 25.2 (F-46): without TLS the URLs stay plain http.
#[test]
fn tray_runtime_hardening_urls_are_http_when_tls_disabled() {
    let mut config = test_config("127.0.0.1", 8080);
    config.tls = Some(crate::config::TlsConfig {
        enabled: false,
        cert_path: "certs/cert.pem".to_string(),
        key_path: "certs/key.pem".to_string(),
    });

    let status = ServerStatus::new(&config);
    assert_eq!(status.scheme, "http");
    assert_eq!(status.admin_url(), "http://127.0.0.1:8080/admin/");
    assert_eq!(status.dashboard_url(), "http://127.0.0.1:8080/dashboard/");
}
}
