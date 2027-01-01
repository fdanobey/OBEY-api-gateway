use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::LazyLock;

use crate::compression::config::{
    CompressionConfig, ModelGroupCompressionOverride, ProviderCompressionOverride,
};
use crate::guardrail::GuardrailConfig;
use crate::memory::{MemoryConfig, ModelGroupMemoryOverride, ProviderMemoryOverride};
use crate::oauth::free_tier::presets::FreeTierPreset;
use crate::prompt_library::PromptLibraryConfig;
use crate::reasoning_compat::config::{ReasoningFamily, ReasoningParamShape};
use crate::reasoning_compat::ReasoningCompatConfig;
use crate::secrets;
use crate::security::outbound_fetch::OutboundFetchConfig;
use crate::smart_routing::config::SmartRoutingConfig;
use crate::smart_routing::tier::{SmartRoutingTier, TaskType};
use crate::structured_output::config::{StructuredOutputConfig, StructuredOutputOverride};
use crate::telemetry::TelemetryConfig;
use crate::tool_compression::config::ToolCompressionConfig;

pub mod validation;
pub use validation::{
    bootstrap_config_if_missing, load_and_validate_config, resolve_config_path, save_config,
};

/// Pre-compiled regex for environment variable substitution
/// Compiled once at startup using LazyLock for thread-safe lazy initialization
static ENV_VAR_REGEX: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\$\{([A-Z_][A-Z0-9_]*)\}")
        .expect("Invalid regex pattern for environment variable substitution")
});

/// Resolve environment variable references in a string
/// Supports ${ENV_VAR} syntax
pub(crate) fn resolve_env_var_in_string(value: &str) -> String {
    let mut result = value.to_string();

    for cap in ENV_VAR_REGEX.captures_iter(value) {
        let env_var = &cap[1];
        if let Ok(env_value) = std::env::var(env_var) {
            result = result.replace(&format!("${{{}}}", env_var), &env_value);
        }
    }

    result
}

/// Main configuration structure for the OBEY-API gateway
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Config {
    pub server: ServerConfig,
    #[serde(default)]
    pub tls: Option<TlsConfig>,
    #[serde(default)]
    pub admin: AdminConfig,
    #[serde(default)]
    pub dashboard: DashboardConfig,
    #[serde(default)]
    pub cors: CorsConfig,
    pub providers: Vec<Provider>,
    pub model_groups: Vec<ModelGroup>,
    #[serde(default)]
    pub circuit_breaker: CircuitBreakerConfig,
    #[serde(default)]
    pub retry: RetryConfig,
    #[serde(default)]
    pub logging: LoggingConfig,
    #[serde(default)]
    pub semantic_cache: Option<SemanticCacheConfig>,
    /// Tier-1 in-memory exact-match response cache.
    /// Defaults to enabled — see [`ExactCacheConfig::default`].
    #[serde(default)]
    pub exact_cache: ExactCacheConfig,
    #[serde(default)]
    pub prometheus: Option<PrometheusConfig>,
    #[serde(default)]
    pub context: ContextConfig,
    /// Token compression defaults. Disabled unless explicitly enabled.
    #[serde(default)]
    pub compression: CompressionConfig,
    /// Global persistent-memory settings. Absent configuration leaves memory
    /// unconfigured for backward compatibility.
    #[serde(default)]
    pub memory: Option<MemoryConfig>,
    /// Versioned prompt-library settings. Absent section applies
    /// [PromptLibraryConfig::default].
    #[serde(default)]
    pub prompt_library: PromptLibraryConfig,
    #[serde(default)]
    pub first_launch_completed: bool,
    #[serde(default)]
    pub tray: TrayConfig,
    /// Optional override for the Codex system-prompt source URL.
    /// Defaults to [`crate::codex::instructions::DEFAULT_CODEX_INSTRUCTIONS_URL`]
    /// at fetch time when absent. See [`crate::codex::instructions`].
    #[serde(default)]
    pub codex_instructions_url: Option<String>,
    /// Streaming reliability settings (early SSE events, keep-alive, true
    /// streaming pass-through, truncation retry). Absent section applies
    /// [`StreamingConfig::default`]. See [`StreamingConfig`].
    #[serde(default)]
    pub streaming: Option<StreamingConfig>,
    /// Virtual key management (caller authentication and usage governance).
    /// Absent section applies [`VirtualKeysConfig::default`] (enforcement
    /// disabled). See [`VirtualKeysConfig`].
    #[serde(default)]
    pub virtual_keys: VirtualKeysConfig,
    /// Runtime agent-loop detection settings. Disabled by default.
    #[serde(default)]
    pub loop_detection: crate::loop_detection::LoopDetectionConfig,
    /// Global structured-output defaults. Absent configuration leaves the
    /// feature unconfigured for backward compatibility.
    #[serde(default)]
    pub structured_output: Option<StructuredOutputConfig>,
    /// Guardrail pipelines (opt-in pre-call/post-call policy enforcement).
    /// Absent section disables all guardrail processing. See
    /// [`crate::guardrail::GuardrailConfig`].
    #[serde(default)]
    pub guardrails: Option<GuardrailConfig>,
    /// Tool definition compression middleware. Absent section defaults to
    /// disabled with zero performance impact. See
    /// [`crate::tool_compression::config::ToolCompressionConfig`].
    #[serde(default)]
    pub tool_compression: ToolCompressionConfig,
    /// Served-model attestation (spec served-model-attestation). `None`
    /// means observability-only defaults (policy = log).
    #[serde(default)]
    pub model_attestation: Option<ModelAttestationConfig>,
    /// Complexity- and task-aware model routing. Disabled by default.
    #[serde(default)]
    pub smart_routing: SmartRoutingConfig,
    /// Additional model identifiers that accept Codex `xhigh` reasoning effort.
    #[serde(default)]
    pub xhigh_models_allowlist: Vec<String>,
    /// Additional model identifiers that accept Codex reasoning parameters.
    #[serde(default)]
    pub reasoning_models_allowlist: Vec<String>,
    /// Codex Search feature configuration. Absent section defaults to
    /// enabled-when-codex-provider-exists with default timeout/iterations.
    /// See [`crate::codex::search::config::CodexSearchConfig`].
    #[serde(default)]
    pub codex_search: Option<crate::codex::search::config::CodexSearchConfig>,
    /// Provider-agnostic web search tool injection (tavily/brave/exa/
    /// searxng/codex backends). Absent section leaves the feature
    /// disabled. See [`crate::web_search::config::WebSearchConfig`].
    #[serde(default)]
    pub web_search: Option<crate::web_search::config::WebSearchConfig>,
    /// Prompt-cache-aware routing (sticky provider selection, cache-control
    /// breakpoint injection, cached-token-aware cost sorting). Absent section
    /// applies [`CacheAwareRouting::default`] (disabled). See the
    /// `prompt-cache-routing` spec.
    #[serde(default)]
    pub cache_aware_routing: CacheAwareRouting,
    /// Quota-aware routing (provider quota/budget reservation awareness).
    /// Absent section applies [`QuotaAwareRouting::default`] (enabled with
    /// 15-minute staleness and 10% reserve floor). See the
    /// `quota-aware-routing` spec.
    #[serde(default)]
    pub quota_aware_routing: QuotaAwareRouting,
    /// Reasoning-state failover compatibility (detect → strip/preserve →
    /// normalize → cost attribution). Absent section applies
    /// [`ReasoningCompatConfig::default`] (enabled). See
    /// [`crate::reasoning_compat`].
    #[serde(default)]
    pub reasoning_compat: ReasoningCompatConfig,
    /// Security hardening (outbound-fetch SSRF guard, later components).
    /// Absent section applies [`SecurityConfig::default`] (strictest caller
    /// tier). See [`crate::security`].
    #[serde(default)]
    pub security: SecurityConfig,
    /// Master-key rotation and optional AWS KMS protection settings. Absent
    /// section applies [`SecretsConfig::default`] (fully local key, 30-day
    /// retired-version retention, KMS disabled). See the
    /// `master-key-kms-rotation` spec.
    #[serde(default)]
    pub secrets: SecretsConfig,
    /// Budget-alert webhook delivery. Absent section applies
    /// [`WebhooksConfig::default`] (empty endpoints = fully dormant —
    /// there is no enabled flag). See the `budget-alerts-unified-webhooks`
    /// spec.
    #[serde(default)]
    pub webhooks: WebhooksConfig,
    /// OpenTelemetry trace export. Absent section applies
    /// [`TelemetryConfig::default`] (fully disabled, no OTLP network
    /// activity). See the `opentelemetry-trace-export` spec.
    #[serde(default)]
    pub opentelemetry: TelemetryConfig,
    /// Model deprecation detection and alerting. Absent section applies
    /// [`ModelDeprecationsConfig::default`] (30-day warning window). See
    /// the `model-deprecation-alerts` spec.
#[serde(default)]
pub model_deprecations: ModelDeprecationsConfig,
/// Performance anomaly detection. Absent section applies
/// [`PerformanceAlertsConfig::default`] (enabled). See the
/// `performance-alerts` spec.
#[serde(default)]
pub performance_alerts: PerformanceAlertsConfig,
    /// Usage-anomaly detection. Absent section applies
    /// [`UsageAnomalyAlertsConfig::default`] (enabled). See the
    /// `usage-anomaly-alerts` spec.
    #[serde(default)]
    pub usage_anomaly_alerts: UsageAnomalyAlertsConfig,
    /// Config-change safety net. Absent section applies
    /// [`ConfigHistoryConfig::default`] (50 snapshots). See the
    /// `config-change-safety-net` spec.
    #[serde(default)]
    pub config_history: ConfigHistoryConfig,
    /// In-app update checks. Absent section applies
    /// [`UpdatesConfig::default`] (enabled). See the `update-system`
    /// spec.
    #[serde(default)]
    pub updates: UpdatesConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
/// `updates:` section (update-system spec): the single `enabled`
/// knob behind the daily update check and the admin Updates card.
pub struct UpdatesConfig {
    pub enabled: bool,
}

impl Default for UpdatesConfig {
    fn default() -> Self {
        Self {
            enabled: true,
        }
    }
}

/// `model_deprecations:` configuration section root
/// (model-deprecation-alerts, Req 2.2). Absent section applies defaults;
/// detection with zero configured overrides is fully dormant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ModelDeprecationsConfig {
    /// Days before a deprecated model's retirement date to start emitting
    /// warning alerts. Valid range 1..=365.
    pub warn_days_before: u32,
}

impl Default for ModelDeprecationsConfig {
fn default() -> Self {
Self {
warn_days_before: 30,
}
}
}

/// `performance_alerts:` configuration section root
/// (performance-alerts, Req 4.1). Absent section applies defaults
/// (enabled); thresholds, baseline window, grace, and cadence are fixed
/// constants. Unknown keys are rejected (`deny_unknown_fields`) so
/// typos fail at write time instead of silently no-opping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerformanceAlertsConfig {
/// Master switch for performance anomaly detection and emission.
pub enabled: bool,
}

impl Default for PerformanceAlertsConfig {
 fn default() -> Self {
 Self {
 enabled: true,
 }
 }
}

/// `usage_anomaly_alerts:` configuration section root
/// (usage-anomaly-alerts, Req 5.1). Absent section applies defaults
/// (enabled); thresholds, baseline window, grace, and cadence are fixed
/// constants. Unknown keys are rejected (`deny_unknown_fields`) so
/// typos fail at write time instead of silently no-opping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct UsageAnomalyAlertsConfig {
/// Master switch for usage-anomaly detection and emission.
pub enabled: bool,
}

impl Default for UsageAnomalyAlertsConfig {
    fn default() -> Self {
        Self {
            enabled: true,
        }
    }
}

/// `config_history:` configuration section root
/// (config-change-safety-net, Req 7.1). Exactly one knob: the snapshot
/// retention cap (0 disables history). The store path is always derived
/// from the logs-db placement rule, never configured. Unknown keys are
/// rejected (`deny_unknown_fields`) so typos fail at write time instead
/// of silently no-opping.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct ConfigHistoryConfig {
    /// Maximum retained config snapshots (0 disables the safety net).
    /// Valid range 0..=10_000.
    pub max_snapshots: u32,
}

impl Default for ConfigHistoryConfig {
    fn default() -> Self {
        Self {
            max_snapshots: 50,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrayConfig {
    #[serde(default = "default_true")]
    pub show_notifications: bool,
    #[serde(default = "default_true")]
    pub auto_open_browser: bool,
    #[serde(default = "default_splash_duration")]
    pub splash_duration_ms: u64,
}

/// `security:` configuration section root. Absent section applies defaults
/// (strictest outbound-fetch rules); legacy YAML loads unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct SecurityConfig {
    /// Outbound-fetch (SSRF) guard settings. See [`OutboundFetchConfig`].
    pub outbound_fetch: OutboundFetchConfig,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        Self {
            outbound_fetch: OutboundFetchConfig::default(),
        }
    }
}

/// Whether AWS KMS master-key protection is compiled into this build.
/// KMS is an optional component; validation rejects `kms.enabled = true`
/// with "KMS support not compiled in" when this is `false`.
pub const KMS_SUPPORT_COMPILED: bool = true;

/// `secrets:` configuration section root (master-key-kms-rotation,
/// Req 3.1, 4.1). Absent section applies defaults; the master key stays
/// a fully local, unversioned-compatible file and no AWS SDK calls occur.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SecretsConfig {
    /// Master-key rotation settings. See [`MasterKeyConfig`].
    pub master_key: MasterKeyConfig,
}

impl Default for SecretsConfig {
    fn default() -> Self {
        Self {
            master_key: MasterKeyConfig::default(),
        }
    }
}

/// `secrets.master_key:` settings (master-key-kms-rotation, Req 3.1,
/// 4.1): how long retired key versions stay decryptable and whether the
/// key file is KMS-wrapped.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MasterKeyConfig {
    /// Days a retired key version is retained for decrypt fallback
    /// before pruning. Default 30.
    pub retention_days: u32,
    /// Optional AWS KMS envelope protection of the master key. See
    /// [`KmsConfig`].
    pub kms: KmsConfig,
}

impl Default for MasterKeyConfig {
    fn default() -> Self {
        Self {
            retention_days: 30,
            kms: KmsConfig::default(),
        }
    }
}

/// `secrets.master_key.kms:` settings (master-key-kms-rotation,
/// Req 4.1, 4.3). Disabled by default; enabling requires a non-blank
/// `key_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct KmsConfig {
    /// Master switch for KMS envelope protection of the master key.
    pub enabled: bool,
    /// KMS key reference (alias, key ID, key ARN, or alias ARN) passed
    /// through to the KMS client. Required when `enabled` is true.
    pub key_id: String,
}

impl Default for KmsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            key_id: String::new(),
        }
    }
}

/// Budget-alert event types deliverable to webhook endpoints
/// (budget-alerts-unified-webhooks, Req 3.2). Serialized exactly as the
/// event `type` strings receivers match on. The `webhook.test` type used
/// for admin test sends is synthesized by the webhooks module and is not
/// a configurable event filter value. `model.deprecated`
/// (model-deprecation-alerts spec), `budget.forecast.warning`
/// (spend-pace-forecasting spec), `performance.anomaly`
/// (performance-alerts spec), and `usage.anomaly`
/// (usage-anomaly-alerts spec) ride the same filter; unset endpoint
/// filters are default-on for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BudgetEventType {
#[serde(rename = "budget.warning")]
BudgetWarning,
#[serde(rename = "budget.exhausted")]
BudgetExhausted,
#[serde(rename = "budget.reset")]
BudgetReset,
#[serde(rename = "model.deprecated")]
ModelDeprecated,
#[serde(rename = "budget.forecast.warning")]
BudgetForecastWarning,
#[serde(rename = "performance.anomaly")]
PerformanceAnomaly,
#[serde(rename = "usage.anomaly")]
UsageAnomaly,
}

/// A single webhook receiver (budget-alerts-unified-webhooks, Req 3.1).
/// The URL is the endpoint identity; `events` of `None` subscribes the
/// endpoint to every budget event type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebhookEndpoint {
    pub url: String,
    /// Standard Webhooks HMAC secret; `None` = unsigned delivery.
    #[serde(default)]
    pub secret: Option<String>,
    /// Event filter; `None` = all event types.
    #[serde(default)]
    pub events: Option<Vec<BudgetEventType>>,
}

/// `webhooks:` configuration section root (budget-alerts-unified-webhooks,
/// Req 3.1, 3.3). Absent or empty section = fully dormant; there is no
/// enabled flag — an empty `endpoints` list is the off state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct WebhooksConfig {
    /// Receiver endpoints; the URL is the endpoint identity.
    pub endpoints: Vec<WebhookEndpoint>,
    /// Exact-match hostname allowlist: permits private addresses AND
    /// plain `http` for the listed hosts only.
    pub allowed_private_hosts: Vec<String>,
}

impl Default for WebhooksConfig {
    fn default() -> Self {
        Self {
            endpoints: Vec::new(),
            allowed_private_hosts: Vec::new(),
        }
    }
}

impl Default for TrayConfig {
    fn default() -> Self {
        Self {
            show_notifications: true,
            auto_open_browser: true,
            splash_duration_ms: default_splash_duration(),
        }
    }
}

/// Enforcement policy for served-model attestation (spec
/// served-model-attestation). `Log` (default) only records the claim,
/// mismatch metrics, and a structured warn; `Block` additionally fails
/// mismatched responses via the existing failover machinery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AttestationPolicy {
    #[default]
    Log,
    Block,
}

/// Served-model attestation settings (spec served-model-attestation).
/// Observability (ledger column + counters) is always on; only blocking
/// requires opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ModelAttestationConfig {
    #[serde(default)]
    pub policy: AttestationPolicy,
}

impl Config {
    /// Effective attestation policy: `Log` when the section is absent.
    pub fn attestation_policy(&self) -> AttestationPolicy {
        self.model_attestation
            .map(|config| config.policy)
            .unwrap_or_default()
    }
}

fn default_splash_duration() -> u64 {
    3000
}

/// Server configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    #[serde(default = "default_request_timeout")]
    pub request_timeout_seconds: u64,
    #[serde(default = "default_max_request_size")]
    pub max_request_size_mb: u64,
    /// Externally reachable base URL of this gateway (e.g.
    /// `https://gateway.example.com`), without a trailing slash. The OIDC
    /// redirect URL is derived from it (spec admin-sso-rbac-mfa), so config
    /// validation requires it when `admin.auth.oidc.enabled` is true.
    /// Unset by default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_url: Option<String>,
}

fn default_request_timeout() -> u64 {
    30
}

fn default_ttfb_timeout() -> u64 {
    30
}

fn default_total_timeout() -> u64 {
    300
}

fn default_thinking_ttfb_timeout() -> u64 {
    120
}

fn default_thinking_total_timeout() -> u64 {
    600
}

/// Returns `true` when the model name matches known reasoning / thinking model
/// patterns across providers (OpenAI o-series, DeepSeek-R1, Claude reasoning, QwQ, etc.).
pub fn is_thinking_model(model: &str) -> bool {
    let m = model.to_lowercase();

    // OpenAI o-series reasoning models (o1, o1-preview, o1-mini, o3, o3-mini, o4-mini, etc.)
    if (m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4"))
        && m.chars().nth(2).map_or(true, |c| c == '-' || c == ' ')
    {
        return true;
    }

    // DeepSeek reasoning
    if m.contains("deepseek-r1") || m.contains("deepseek-reasoner") {
        return true;
    }

    // Qwen QwQ reasoning
    if m.contains("qwq") {
        return true;
    }

    // Claude reasoning models (claude-3.5-sonnet-v2+, claude-3-opus, claude-4+)
    if m.contains("claude") {
        if m.contains("claude-3-5-sonnet") {
            if let Some(pos) = m.find("-v") {
                let after_v = &m[pos + 2..];
                if let Some(version) = after_v.chars().next().and_then(|c| c.to_digit(10)) {
                    if version >= 2 {
                        return true;
                    }
                }
            }
        }
        if m.contains("claude-3-opus") || m.contains("claude-4") || m.contains("claude-5") {
            return true;
        }
    }

    false
}

fn default_max_request_size() -> u64 {
    10
}

/// TLS configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlsConfig {
    pub enabled: bool,
    pub cert_path: String,
    pub key_path: String,
}

/// Admin panel configuration
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdminConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_admin_path")]
    pub path: String,
    #[serde(default)]
    pub auth: AdminAuthConfig,
    /// Migration marker (Req 1.10). None means the configuration predates the
    /// security-hardening spec; resolution then depends on the `auth` section's
    /// YAML presence (see `auth_section_present`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub security_mode: Option<AdminSecurityMode>,
    /// True when the loaded YAML contained an explicit `admin.auth` section.
    /// Populated by the custom deserializer below; never serialized.
    #[serde(skip)]
    pub auth_section_present: bool,
}

impl Default for AdminConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: "/admin".to_string(),
            auth: AdminAuthConfig::default(),
            security_mode: None,
            auth_section_present: false,
        }
    }
}

/// Custom deserializer recording whether the `auth` section was explicitly present.
impl<'de> Deserialize<'de> for AdminConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RawAdminConfig {
            #[serde(default = "default_true")]
            enabled: bool,
            #[serde(default = "default_admin_path")]
            path: String,
            #[serde(default)]
            auth: AuthSection,
            #[serde(default)]
            security_mode: Option<AdminSecurityMode>,
        }

        let raw = RawAdminConfig::deserialize(deserializer)?;
        Ok(AdminConfig {
            enabled: raw.enabled,
            path: raw.path,
            auth: raw.auth.config,
            security_mode: raw.security_mode,
            auth_section_present: raw.auth.present,
        })
    }
}

/// Wrapper distinguishing "no `auth` key in YAML" from "key present but
/// null/empty". Field deserialization only runs when the key exists in the
/// map, so any parse here (including null → default config) marks the
/// section present; `Default` (missing key) marks it absent.
#[derive(Default)]
struct AuthSection {
    present: bool,
    config: AdminAuthConfig,
}

impl<'de> Deserialize<'de> for AuthSection {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let config = Option::<AdminAuthConfig>::deserialize(deserializer)?.unwrap_or_default();
        Ok(AuthSection {
            present: true,
            config,
        })
    }
}

fn default_admin_path() -> String {
    "/admin".to_string()
}

/// Resolved admin security posture (spec: black-october-security-hardening, Req 1).
///
/// The mode is derived at config load by `admin::auth_policy::resolve_admin_security_mode`
/// and drives middleware enforcement plus startup/UI warnings. `security_mode` in YAML
/// is an explicit migration marker written by the admin config save path (Req 1.10);
/// its absence means the configuration predates this spec (legacy).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AdminSecurityMode {
    /// Basic auth required for all admin/dashboard access.
    Authenticated,
    /// Admin open without credentials; binding is loopback only.
    LoopbackOpen,
    /// Legacy config (no `admin.auth` section): behavior preserved, loudly warned.
    OpenWarnedLegacy,
    /// Explicit operator opt-in to unauthenticated non-loopback access (Req 1.4).
    OpenOptIn,
}

impl AdminSecurityMode {
    /// Kebab-case wire label mirroring the serde representation used by
    /// the config schema and the `/admin/security-status` payload.
    pub fn wire_name(self) -> &'static str {
        match self {
            AdminSecurityMode::Authenticated => "authenticated",
            AdminSecurityMode::LoopbackOpen => "loopback-open",
            AdminSecurityMode::OpenWarnedLegacy => "open-warned-legacy",
            AdminSecurityMode::OpenOptIn => "open-opt-in",
        }
    }
}

/// Admin authentication configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdminAuthConfig {
    #[serde(default)]
    pub enabled: bool,
    pub username_env: Option<String>,
    pub password_env: Option<String>,
    /// Explicit operator acknowledgment exposing admin without credentials on a
    /// non-loopback bind (Req 1.4). Default false; startup/UI warnings accompany it.
    #[serde(default)]
    pub allow_unauthenticated_non_loopback: bool,
    /// OIDC single sign-on settings (spec admin-sso-rbac-mfa). Absent section
    /// applies [`AdminOidcConfig::default`] (SSO disabled).
    #[serde(default)]
    pub oidc: AdminOidcConfig,
    /// Path of the admin-auth SQLite store (users, sessions, TOTP seeds,
    /// recovery-code hashes, audit events). `None` keeps the store alongside
    /// the other gateway databases; works with SSO off (local users).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store_path: Option<String>,
    /// Require TOTP enrollment for admin/operator users at next login
    /// (spec admin-sso-rbac-mfa). Default false.
    #[serde(default)]
    pub require_mfa: bool,
}

impl Default for AdminAuthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            username_env: None,
            password_env: None,
            allow_unauthenticated_non_loopback: false,
            oidc: AdminOidcConfig::default(),
            store_path: None,
            require_mfa: false,
        }
    }
}

/// OIDC single sign-on configuration for the admin panel and dashboard
/// (spec admin-sso-rbac-mfa), nested under `admin.auth.oidc`.
///
/// Static validation only: enabling SSO requires `issuer`, `client_id` and
/// `client_secret_env`, plus `server.public_url` (the redirect URL cannot be
/// derived without it). Issuer reachability is deliberately NOT probed at
/// config-save time — a failing IdP surfaces as a login-time error.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminOidcConfig {
    /// Master switch. Off by default; existing Basic-auth behavior is
    /// preserved byte-identically while disabled.
    #[serde(default)]
    pub enabled: bool,
    /// OIDC issuer identifier, e.g. `https://idp.example.com`. Discovery is
    /// fetched from `{issuer}/.well-known/openid-configuration` at login time.
    #[serde(default)]
    pub issuer: Option<String>,
    /// Client ID issued by the IdP for this gateway.
    #[serde(default)]
    pub client_id: Option<String>,
    /// Environment variable name holding the client secret — never a literal
    /// secret (matches `username_env`/`password_env` discipline).
    #[serde(default)]
    pub client_secret_env: Option<String>,
    /// YAML-only override; OIDC discovery fills the endpoint when unset.
    #[serde(default)]
    pub authorization_endpoint: Option<String>,
    /// YAML-only override; OIDC discovery fills the endpoint when unset.
    #[serde(default)]
    pub token_endpoint: Option<String>,
    /// YAML-only override; OIDC discovery fills the endpoint when unset.
    #[serde(default)]
    pub jwks_endpoint: Option<String>,
    /// Email-domain allow-list for ID-token identities. Empty (default)
    /// means allow-all; a non-empty list rejects any login whose email domain
    /// does not match an entry.
    #[serde(default)]
    pub allowed_domains: Vec<String>,
    /// Explicit opt-in to accept the Basic-auth credential as a break-glass
    /// path while SSO is enabled. Default false.
    #[serde(default)]
    pub allow_basic_fallback: bool,
}

impl Default for AdminOidcConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            issuer: None,
            client_id: None,
            client_secret_env: None,
            authorization_endpoint: None,
            token_endpoint: None,
            jwks_endpoint: None,
            allowed_domains: Vec::new(),
            allow_basic_fallback: false,
        }
    }
}

impl AdminAuthConfig {
    /// Resolve admin username from environment variable at runtime
    /// Returns None if no username_env is configured or the environment variable is unset
    #[allow(dead_code)]
    pub fn resolve_username(&self) -> Option<String> {
        self.username_env
            .as_ref()
            .and_then(|env_var| std::env::var(env_var).ok())
    }

    /// Resolve admin password from environment variable at runtime
    /// Returns None if no password_env is configured or the environment variable is unset
    #[allow(dead_code)]
    pub fn resolve_password(&self) -> Option<String> {
        self.password_env
            .as_ref()
            .and_then(|env_var| std::env::var(env_var).ok())
    }
}

/// Dashboard configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DashboardConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_dashboard_path")]
    pub path: String,
    #[serde(default = "default_metrics_interval")]
    pub metrics_update_interval_seconds: u64,
}

impl Default for DashboardConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            path: "/dashboard".to_string(),
            metrics_update_interval_seconds: 1,
        }
    }
}

fn default_dashboard_path() -> String {
    "/dashboard".to_string()
}

fn default_metrics_interval() -> u64 {
    1
}

fn default_true() -> bool {
    true
}

/// CORS configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorsConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_allowed_origins")]
    pub allowed_origins: Vec<String>,
    #[serde(default = "default_allowed_methods")]
    pub allowed_methods: Vec<String>,
    #[serde(default = "default_allowed_headers")]
    pub allowed_headers: Vec<String>,
    /// Allow credentialed cross-origin requests
    /// (`Access-Control-Allow-Credentials: true`).
    /// Rejected at validation when combined with wildcard origins
    /// (black-october-security-hardening, Req 4.2).
    #[serde(default)]
    pub allow_credentials: bool,
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            allowed_origins: default_allowed_origins(),
            allowed_methods: vec!["GET".to_string(), "POST".to_string(), "OPTIONS".to_string()],
            allowed_headers: vec!["Content-Type".to_string(), "Authorization".to_string()],
            allow_credentials: false,
        }
    }
}

fn default_allowed_origins() -> Vec<String> {
    // SECURITY (black-october-security-hardening, Req 4.1): empty default —
    // no CORS headers are emitted when no origins are configured.
    Vec::new()
}

fn default_allowed_methods() -> Vec<String> {
    vec!["GET".to_string(), "POST".to_string(), "OPTIONS".to_string()]
}

fn default_allowed_headers() -> Vec<String> {
    vec!["Content-Type".to_string(), "Authorization".to_string()]
}

/// Provider configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provider {
    pub name: String,
    #[serde(rename = "type")]
    pub provider_type: String,
    pub base_url: Option<String>,
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub api_key_encrypted: Option<String>,
    pub api_secret_env: Option<String>,
    #[serde(default)]
    pub api_secret_encrypted: Option<String>,
    /// Authentication method override. When set to `Some("oauth")`, the router
    /// resolves the Bearer token from the OAuth token store instead of
    /// `api_key_env` / `api_key_encrypted`. Currently only supported for
    /// `provider_type: openai`. See [`crate::oauth`].
    #[serde(default)]
    pub auth_method: Option<String>,
    #[serde(skip, default)]
    pub resolved_api_key: Option<String>,
    #[serde(skip, default)]
    pub resolved_api_secret: Option<String>,
    pub region: Option<String>,
    /// Legacy single timeout field — used as `total_timeout_seconds` when the
    /// split fields are not set. Kept for backward compatibility.
    #[serde(default = "default_request_timeout")]
    pub timeout_seconds: u64,
    /// Time-to-first-byte timeout: maximum seconds to wait for the provider to
    /// start sending a response (first byte / thinking stream start).
    /// Default: 30 s (standard models), 120 s (thinking models).
    #[serde(default)]
    pub ttfb_timeout_seconds: Option<u64>,
    /// Total round-trip timeout: maximum seconds for the entire request
    /// (including reading the full response body).
    /// Default: 300 s (standard models), 600 s (thinking models).
    #[serde(default)]
    pub total_timeout_seconds: Option<u64>,
    /// Fetch buffered (non-streaming) responses from the provider as an SSE
    /// stream (`stream: true` + `stream_options.include_usage`) and reassemble
    /// them inside the gateway. Bytes flowing keep the request alive, so a long
    /// generation is not cut off by the TTFB timeout or an upstream proxy idle
    /// limit. `ttfb_timeout_seconds` then covers headers plus the first body
    /// chunk, and `streaming.chunk_timeout_seconds` bounds gaps between chunks.
    /// Default: `true` for every provider type except `bedrock` (which has its
    /// own dispatch). Set `false` to restore plain `stream: false` requests.
    #[serde(default)]
    pub buffered_upstream_streaming: Option<bool>,
    /// Send `parallel_tool_calls: false` on every request to this provider
    /// that carries tools, so the model emits at most one tool call per
    /// turn. Overrides the client's value. Default: `false` (client value,
    /// if any, is forwarded unchanged).
    #[serde(default)]
    pub disable_parallel_tool_calls: bool,
    /// Zero data retention attestation: requests carrying `X-Obey-ZDR: true`
    /// only route to providers with this flag.
    #[serde(default)]
    pub zero_data_retention: bool,
    #[serde(default = "default_max_connections")]
    pub max_connections: u32,
    #[serde(default)]
    pub rate_limit_per_minute: u32,
    /// Longest time (ms) the primary candidate waits for its next local
    /// rate-limit token before the request fails over. The wait never exceeds
    /// the time to refill one token. `0` disables waiting. Range 0-60000;
    /// default 10000 (covers one token at 8/min). See ADR 0002.
    #[serde(default)]
    pub rate_limit_max_wait_ms: Option<u64>,
    #[serde(default)]
    pub custom_headers: HashMap<String, String>,
    /// Optional User-Agent string sent with every request to this provider.
    /// Supports `${ENV_VAR}` substitution. Ignored when `custom_headers`
    /// already defines a `User-Agent` header (case-insensitive).
    #[serde(default)]
    pub user_agent: Option<String>,
    #[serde(default)]
    pub connection_pool: ProviderConnectionPoolConfig,
    #[serde(default)]
    pub budget: Option<ProviderBudgetConfig>,
    /// Manually specified models for this provider.
    /// These are always included in /v1/models responses, even if the
    /// provider's own /v1/models endpoint returns nothing.
    #[serde(default)]
    pub manual_models: Vec<String>,
    /// Enable global inference (Bedrock AWS SDK mode only).
    /// When true, supported models use their `global.` inference profile ID.
    /// Mantle/API-key model IDs are never modified.
    #[serde(default)]
    pub global_inference_profile: bool,
    /// Enable geographic cross-region inference (Bedrock AWS SDK mode only).
    /// When true, supported model IDs receive a region-group prefix (for
    /// example `us.`). Mantle/API-key model IDs are never modified.
    #[serde(default)]
    pub cross_region_inference: bool,
    /// Enable prompt caching for supported Bedrock models (Claude 3.5+).
    /// When true, the gateway includes prompt caching headers in requests.
    #[serde(default)]
    pub prompt_caching: bool,
    /// Optional provider-specific token compression override.
    #[serde(default)]
    pub compression: Option<ProviderCompressionOverride>,
    /// Optional provider-specific persistent-memory override.
    #[serde(default)]
    pub memory: Option<ProviderMemoryOverride>,
    /// Use a custom VPC endpoint for Bedrock (Bedrock only).
    /// When true, the base_url field is used as-is instead of auto-generating
    /// the Bedrock Mantle endpoint from the region.
    #[serde(default)]
    pub custom_vpc_endpoint: bool,
    /// Enable reasoning/extended thinking for supported Bedrock models.
    /// When true, the gateway includes the `thinking` parameter in requests
    /// to models that support extended thinking (Claude 3.5 Sonnet+).
    #[serde(default = "default_true")]
    pub reasoning: bool,

    /// Override the Codex backend URL. Only honoured for oauth+openai providers.
    #[serde(default)]
    pub codex_base_url_override: Option<String>,

    /// Pin the Codex model independent of the client's requested model.
    /// May be any non-empty string the Codex backend accepts.
    #[serde(default)]
    pub codex_model_override: Option<String>,

    /// Replace the Codex system prompt entirely for this provider.
    #[serde(default)]
    pub instructions_override: Option<String>,

    /// Per-provider maximum cooldown (seconds) for upstream-driven
    /// rate-limit windows. Use this to opt a provider into very long
    /// cooldowns without changing the global default.
    ///
    /// Concrete examples:
    /// - Nano-GPT (weekly account quotas): `604800` (7d).
    /// - OpenAI / Anthropic (minute-bucket): leave unset; the global
    ///   default of 24h is enough headroom.
    ///
    /// Falls back to `RetryConfig.max_rate_limit_cooldown_seconds` when
    /// unset.
    #[serde(default)]
    pub max_rate_limit_cooldown_seconds: Option<u64>,

    /// Free-tier preset this provider is stacked from (wire name of
    /// `FreeTierPreset`, e.g. `kilo`, `cloudflare-workers-ai`). Resolution
    /// against the preset table and per-preset validation are handled by the
    /// free-tier feature — see [`crate::oauth::free_tier`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub free_tier_preset: Option<String>,
}

impl Provider {
    /// Resolve the effective TTFB timeout for a given model.
    /// Priority: explicit `ttfb_timeout_seconds` > model-aware default.
    pub fn effective_ttfb_timeout(&self, model: &str) -> u64 {
        if let Some(t) = self.ttfb_timeout_seconds {
            return t;
        }
        if is_thinking_model(model) {
            default_thinking_ttfb_timeout()
        } else {
            default_ttfb_timeout()
        }
    }

    /// Whether buffered dispatch should request an SSE stream from the
    /// provider. Explicit `buffered_upstream_streaming` wins; otherwise on for
    /// every provider type except `bedrock`.
    pub fn effective_buffered_upstream_streaming(&self) -> bool {
        self.buffered_upstream_streaming
            .unwrap_or(self.provider_type != "bedrock")
    }

    /// Bounded wait for the primary candidate's next rate-limit token.
    pub fn effective_rate_limit_max_wait(&self) -> std::time::Duration {
        std::time::Duration::from_millis(
            self.rate_limit_max_wait_ms
                .unwrap_or(DEFAULT_RATE_LIMIT_MAX_WAIT_MS),
        )
    }

/// Effective base URL (Req 1.1): `github-copilot` providers default
/// to [`GITHUB_COPILOT_DEFAULT_BASE_URL`] when no `base_url` is set;
/// providers stacked from a free-tier preset (oauth-free-tier-stacking)
/// default to the preset's `default_base_url` (Cloudflare Workers AI has
/// none — its account-scoped endpoint must be configured explicitly);
/// other providers pass their configured `base_url` through.
/// Consumed by the router dispatch task of the
/// github-copilot-oauth-provider spec.
#[allow(dead_code)]
pub fn effective_base_url(&self) -> Option<&str> {
self.base_url.as_deref().or(match self.provider_type.as_str() {
"github-copilot" => Some(GITHUB_COPILOT_DEFAULT_BASE_URL),
_ => self
.free_tier_preset
.as_deref()
.and_then(FreeTierPreset::from_wire)
.and_then(|preset| preset.default_base_url()),
})
}

    /// Resolve the effective total (round-trip) timeout for a given model.
    /// Priority: explicit `total_timeout_seconds` > legacy `timeout_seconds`
    /// (when non-default) > model-aware default.
    pub fn effective_total_timeout(&self, model: &str) -> u64 {
        if let Some(t) = self.total_timeout_seconds {
            return t;
        }
        // If the user set the legacy field to something other than the old
        // default (30), honour it as the total timeout for backward compat.
        if self.timeout_seconds != default_request_timeout() {
            return self.timeout_seconds;
        }
        if is_thinking_model(model) {
            default_thinking_total_timeout()
        } else {
            default_total_timeout()
        }
    }

    /// Model-agnostic total-timeout fallback mirroring
    /// [`Provider::effective_total_timeout`] without a model: explicit
    /// `total_timeout_seconds` > legacy `timeout_seconds` (when non-default)
    /// > the 300s non-thinking default. Used for config validation, which
    /// runs before any request (and therefore any model) exists.
    pub fn effective_total_timeout_default(&self) -> u64 {
        if let Some(t) = self.total_timeout_seconds {
            return t;
        }
        if self.timeout_seconds != default_request_timeout() {
            return self.timeout_seconds;
        }
        default_total_timeout()
    }

    /// Resolve API key from environment variable at runtime
    /// Returns None if no api_key_env is configured or the environment variable is unset
    pub fn resolve_api_key(&self) -> Option<String> {
        if let Some(resolved) = self.resolved_api_key.as_ref() {
            if !resolved.is_empty() {
                return Some(resolved.clone());
            }
        }

        self.api_key_env.as_ref().and_then(|env_var| {
            if env_var.is_empty() || !secrets::is_env_var_reference(env_var) {
                None
            } else {
                std::env::var(env_var).ok()
            }
        })
    }

 pub fn has_encrypted_api_key(&self) -> bool {
 self.api_key_encrypted
 .as_deref()
 .is_some_and(secrets::is_encrypted_secret)
 }

 /// True when an encrypted key is stored but cannot be decrypted with the
 /// current master key (missing or rotated). Decrypt-verified lazily against
 /// the resolved key; resolves false when no encrypted key is stored.
 pub fn has_undecryptable_api_key(&self) -> bool {
 self.has_encrypted_api_key()
 && self.resolved_api_key.is_none()
 && self
 .api_key_encrypted
 .as_deref()
 .is_some_and(|encrypted| secrets::decrypt_provider_secret(encrypted).is_err())
 }

 pub fn has_plaintext_api_key_input(&self) -> bool {
 self.api_key_env
 .as_deref()
 .is_some_and(secrets::looks_like_plaintext_secret)
 }

 pub fn has_api_key_configured(&self) -> bool {
 self.resolve_api_key().is_some()
 || self.has_encrypted_api_key() && !self.has_undecryptable_api_key()
 || self
 .api_key_env
 .as_deref()
 .is_some_and(secrets::is_env_var_reference)
 }

    /// Resolve API secret from environment variable at runtime
    /// Returns None if no api_secret_env is configured or the environment variable is unset
    pub fn resolve_api_secret(&self) -> Option<String> {
        if let Some(resolved) = self.resolved_api_secret.as_ref() {
            if !resolved.is_empty() {
                return Some(resolved.clone());
            }
        }

        self.api_secret_env.as_ref().and_then(|env_var| {
            if env_var.is_empty() || !secrets::is_env_var_reference(env_var) {
                None
            } else {
                std::env::var(env_var).ok()
            }
        })
    }

 pub fn has_encrypted_api_secret(&self) -> bool {
 self.api_secret_encrypted
 .as_deref()
 .is_some_and(secrets::is_encrypted_secret)
 }

 /// True when an encrypted secret is stored but cannot be decrypted with
 /// the current master key.
 pub fn has_undecryptable_api_secret(&self) -> bool {
 self.has_encrypted_api_secret()
 && self.resolved_api_secret.is_none()
 && self
 .api_secret_encrypted
 .as_deref()
 .is_some_and(|encrypted| secrets::decrypt_provider_secret(encrypted).is_err())
 }

    pub fn has_plaintext_api_secret_input(&self) -> bool {
        self.api_secret_env
            .as_deref()
            .is_some_and(secrets::looks_like_plaintext_secret)
    }

 pub fn has_api_secret_configured(&self) -> bool {
 self.resolve_api_secret().is_some()
 || self.has_encrypted_api_secret() && !self.has_undecryptable_api_secret()
 || self
 .api_secret_env
 .as_deref()
 .is_some_and(secrets::is_env_var_reference)
 }

    /// Resolve custom headers with environment variable substitution
    /// Supports ${ENV_VAR} syntax in header values
    pub fn resolve_custom_headers(&self) -> HashMap<String, String> {
        self.custom_headers
            .iter()
            .map(|(key, value)| {
                let resolved_value = resolve_env_var_in_string(value);
                (key.clone(), resolved_value)
            })
            .collect()
    }

    /// Resolve the configured User-Agent with `${ENV_VAR}` substitution.
    /// Returns None when unset or set to an empty string.
    pub fn resolve_user_agent(&self) -> Option<String> {
        self.user_agent
            .as_deref()
            .map(resolve_env_var_in_string)
            .filter(|ua| !ua.is_empty())
    }

    /// Effective outgoing headers for this provider: custom headers with
    /// env-var substitution, plus the configured `user_agent` injected as
    /// `User-Agent` unless a custom header already defines one.
    pub fn effective_custom_headers(&self) -> HashMap<String, String> {
        let mut headers = self.resolve_custom_headers();
        if let Some(user_agent) = self.resolve_user_agent() {
            let has_user_agent = headers
                .keys()
                .any(|key| key.eq_ignore_ascii_case("user-agent"));
            if !has_user_agent {
                headers.insert("User-Agent".to_string(), user_agent);
            }
        }
        headers
    }
}

/// Default `rate_limit_max_wait_ms`: one token at 8/min refills in 7.5 s.
pub const DEFAULT_RATE_LIMIT_MAX_WAIT_MS: u64 = 10_000;

/// Default API base for `github-copilot` providers (Req 1.1,
/// github-copilot-oauth-provider spec). The endpoint set is unofficial,
/// may change or break, and is shared by major third-party clients
/// (opencode with GitHub's announced partnership support, LiteLLM,
/// copilot-api) — see `config.example.yaml` for the support-status note.
/// Consumed by `Provider::effective_base_url` and the router dispatch
/// task of the spec.
#[allow(dead_code)]
pub const GITHUB_COPILOT_DEFAULT_BASE_URL: &str = "https://api.githubcopilot.com";

/// Upper bound accepted for `rate_limit_max_wait_ms`.
pub const MAX_RATE_LIMIT_MAX_WAIT_MS: u64 = 60_000;

fn default_max_connections() -> u32 {
    100
}

/// Reset policy for persistent provider budgets. Mirrors the virtual-key
/// `BudgetWindow` semantics: `manual` (the default) preserves today's
/// behavior — spend only clears via an explicit admin reset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetResetPolicy {
    Daily,
    Weekly,
    Monthly,
    Manual,
}

impl Default for BudgetResetPolicy {
    fn default() -> Self {
        Self::Manual
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderConnectionPoolConfig {
    #[serde(default = "default_pool_max_idle_per_host")]
    pub max_idle_per_host: u32,
    #[serde(default = "default_pool_idle_timeout_seconds")]
    pub idle_timeout_seconds: u64,
}

impl Default for ProviderConnectionPoolConfig {
    fn default() -> Self {
        Self {
            max_idle_per_host: default_pool_max_idle_per_host(),
            idle_timeout_seconds: default_pool_idle_timeout_seconds(),
        }
    }
}

fn default_pool_max_idle_per_host() -> u32 {
    10
}

fn default_pool_idle_timeout_seconds() -> u64 {
    90
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderBudgetConfig {
    pub limit_usd: f64,
    /// Budget reset policy. `None` behaves as [`BudgetResetPolicy::Manual`]
    /// (zero-config compatibility with configs that only set `limit_usd`).
    #[serde(default)]
    pub reset_policy: Option<BudgetResetPolicy>,
    /// Warning-threshold override for this provider
    /// (budget-alerts-unified-webhooks, Req 1.8). `None` = default 80;
    /// valid range 1..=100 (the exhausted line is fixed at 100).
    #[serde(default)]
    pub alert_threshold_percent: Option<u8>,
}

/// Per-model-group routing strategy selector (strategy-picker-breadth).
/// Chooses how providers are picked within a model group when several
/// are eligible. Defaults to `priority` (today's Priority -> Cost ->
/// Latency ordering).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RoutingStrategy {
    Priority,
    RoundRobin,
    LeastUsed,
    Weighted,
    LeastLatency,
}

impl RoutingStrategy {
    /// Snake_case name matching the serde representation; used by the
    /// `routing_strategy` structured log line.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Priority => "priority",
            Self::RoundRobin => "round_robin",
            Self::LeastUsed => "least_used",
            Self::Weighted => "weighted",
            Self::LeastLatency => "least_latency",
        }
    }
}

impl Default for RoutingStrategy {
    fn default() -> Self {
        Self::Priority
    }
}

/// Model group configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGroup {
    pub name: String,
    #[serde(default)]
    pub version_fallback_enabled: bool,
    /// Per-model-group routing strategy (strategy-picker-breadth).
    /// Absent `strategy` deserializes as `priority`.
    #[serde(default)]
    pub strategy: RoutingStrategy,
    /// Optional model-group token compression override.
    #[serde(default)]
    pub compression: Option<ModelGroupCompressionOverride>,
    /// Optional model-group persistent-memory override.
    #[serde(default)]
    pub memory: Option<ModelGroupMemoryOverride>,
 /// Optional model-group structured-output override.
 #[serde(default)]
 pub structured_output: Option<StructuredOutputOverride>,
 /// Optional output-token ceiling for this group (response-output-caps,
 /// Req 2.1). `None` = no group-level cap.
 #[serde(default)]
 pub max_output_tokens: Option<u32>,
 pub models: Vec<ProviderModel>,
}

/// Provider model configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderModel {
    pub provider: String,
    pub model: String,
    #[serde(default)]
    pub cost_per_million_input_tokens: f64,
    #[serde(default)]
    pub cost_per_million_output_tokens: f64,
    #[serde(default = "default_priority")]
    pub priority: u32,
    /// Relative draw probability for the `weighted` strategy. Valid range
    /// 1..=1000, enforced in validation.
    #[serde(default = "default_model_weight")]
    pub weight: u32,
    /// Explicitly enable or disable native structured-output passthrough for
    /// this provider/model entry. `None` defers to higher-level policy.
    #[serde(default)]
    pub structured_output_passthrough: Option<bool>,
    /// Optional smart-routing capability tier. `None` preserves legacy routing.
    #[serde(default)]
    pub tier: Option<SmartRoutingTier>,
    /// Maximum model context in tokens. `0` means unknown capacity.
    #[serde(default)]
    pub context_window: u32,
    /// Task categories this model should be preferred for within its tier.
    #[serde(default)]
    pub specializations: Vec<TaskType>,
    /// Price per million cache-read input tokens. `None` falls back to
    /// `cost_per_million_input_tokens` as the read price.
    #[serde(default)]
    pub cost_per_million_cache_read_input_tokens: Option<f64>,
    /// Price per million cache-creation (write) input tokens. `None` falls
    /// back to `cost_per_million_input_tokens` as the write price.
    #[serde(default)]
    pub cost_per_million_cache_creation_input_tokens: Option<f64>,
    /// Minimum uncached prefix tokens required before a cache breakpoint is
    /// placed for this model. `None` defers to
    /// `cache_aware_routing.default_cache_min_tokens`.
    #[serde(default)]
    pub cache_min_tokens: Option<u32>,
    /// How this provider model supports prompt caching. `None` means no
    /// cache handling (no injection, base input pricing).
    #[serde(default)]
    pub cache_support: Option<PromptCacheSupport>,
    /// Price per million reasoning (thinking) tokens. `None` prices
    /// reasoning tokens as regular output tokens (legacy behavior).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_million_reasoning_tokens: Option<f64>,
    /// Reasoning family this model belongs to. `None` defers to runtime
    /// classification (e.g. `is_thinking_model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_family: Option<ReasoningFamily>,
    /// Reasoning parameter shape this model accepts. `None` defers to
    /// family-based defaults during normalization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_parameter: Option<ReasoningParamShape>,
    /// Accepted reasoning-effort values override for this model. `None`
    /// defers to the reasoning catalog, then name heuristics. Values must
    /// be from the documented effort vocabulary: none, minimal, low,
    /// medium, high, xhigh, max.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accepted_efforts: Option<Vec<String>>,
    /// Operator-declared deprecation date (ISO 8601 `YYYY-MM-DD` or full
    /// datetime) for this provider model. `None` = not deprecated by
    /// config (model-deprecation-alerts, Req 2.2).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deprecation_date: Option<String>,
    /// Replacement model identifier suggested to callers of a deprecated
    /// model. `None` = no replacement declared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement_model: Option<String>,
}

fn default_priority() -> u32 {
    100
}

fn default_model_weight() -> u32 {
    1
}

impl ProviderModel {
    /// Calculate total cost for a request
    #[inline]
    pub fn total_cost(&self) -> f64 {
        self.cost_per_million_input_tokens + self.cost_per_million_output_tokens
    }
}

/// How a provider model supports upstream prompt caching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum PromptCacheSupport {
    /// The provider caches prompts automatically (OpenAI-style discounting);
    /// the gateway never injects cache markers.
    Automatic,
    /// The provider requires explicit `cache_control` breakpoints
    /// (Anthropic-style). `max_breakpoints` must be 1..=4.
    Explicit {
        /// Maximum number of cache breakpoints the provider accepts.
        max_breakpoints: u32,
    },
}

/// Circuit breaker configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    #[serde(default = "default_failure_threshold")]
    pub failure_threshold: u32,
    #[serde(default = "default_backoff_sequence")]
    pub backoff_sequence_seconds: Vec<u64>,
    #[serde(default = "default_success_threshold")]
    pub success_threshold: u32,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: 3,
            backoff_sequence_seconds: vec![5, 10, 20, 40, 300],
            success_threshold: 1,
        }
    }
}

fn default_failure_threshold() -> u32 {
    3
}

fn default_backoff_sequence() -> Vec<u64> {
    vec![5, 10, 20, 40, 300]
}

fn default_success_threshold() -> u32 {
    1
}

/// Retry configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RetryConfig {
    #[serde(default = "default_max_retries")]
    pub max_retries_per_provider: u32,
    #[serde(default = "default_retry_backoff")]
    pub backoff_sequence_seconds: Vec<u64>,
    #[serde(default = "default_retry_jitter_enabled")]
    pub jitter_enabled: bool,
    #[serde(default = "default_retry_jitter_ratio")]
    pub jitter_ratio: f64,
    /// Default upper bound (seconds) for an upstream-driven rate-limit
    /// cooldown. A provider that returns 429 with `Retry-After: 86400` is
    /// kept out of failover for up to this many seconds.
    ///
    /// Default: 86400 (24h). Cap covers daily quotas without burning
    /// weekly quotas. Override per-provider via
    /// `Provider.max_rate_limit_cooldown_seconds` for accounts with
    /// longer reset windows (e.g. Nano-GPT weekly).
    #[serde(default = "default_max_rate_limit_cooldown")]
    pub max_rate_limit_cooldown_seconds: u64,
    /// Cooldown applied when the upstream signals a rate-limit but
    /// provides no usable `Retry-After` / `retry_after_ms` value.
    /// Default: 30s.
    #[serde(default = "default_rate_limit_cooldown_default")]
    pub default_rate_limit_cooldown_seconds: u64,
    /// Bounded wait for the primary provider's own `Retry-After` after an
    /// upstream 429. `0` disables the wait (today's behavior). Range
    /// 0-60000 ms; 15000 is the recommended value.
    #[serde(default = "default_upstream_retry_after_max_wait_ms")]
    pub upstream_retry_after_max_wait_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self {
            max_retries_per_provider: 1,
            backoff_sequence_seconds: vec![1, 2, 4],
            jitter_enabled: true,
            jitter_ratio: 0.2,
            max_rate_limit_cooldown_seconds: default_max_rate_limit_cooldown(),
            default_rate_limit_cooldown_seconds: default_rate_limit_cooldown_default(),
            upstream_retry_after_max_wait_ms: default_upstream_retry_after_max_wait_ms(),
        }
    }
}

fn default_max_retries() -> u32 {
    1
}

fn default_retry_backoff() -> Vec<u64> {
    vec![1, 2, 4]
}

fn default_retry_jitter_enabled() -> bool {
    true
}

fn default_retry_jitter_ratio() -> f64 {
    0.2
}

fn default_max_rate_limit_cooldown() -> u64 {
    24 * 60 * 60 // 24h: covers daily quotas, leaves weekly for per-provider override
}

fn default_rate_limit_cooldown_default() -> u64 {
    30
}

fn default_upstream_retry_after_max_wait_ms() -> u64 {
    // 0 = opt-in: preserves today's 429 failover behavior on upgrade
    // (retry-failover-core-overhaul spec, DD-C).
    0
}

/// Logging configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoggingConfig {
 /// Fallback tracing filter when `RUST_LOG` is unset (read from the raw
 /// config file before tracing initializes). Precedence: `RUST_LOG` >
 /// `logging.level` > `info`.
 #[serde(default = "default_log_level")]
 pub level: String,
    #[serde(default = "default_database_path")]
    pub database_path: String,
    #[serde(default)]
    pub request_body_logging: bool,
    #[serde(default)]
    pub response_body_logging: bool,
    #[serde(default = "default_max_body_size")]
    pub max_body_size_bytes: usize,
    #[serde(default = "default_excluded_fields")]
    pub excluded_fields: Vec<String>,
    #[serde(default = "default_retention_days")]
    pub retention_days: u32,
    #[serde(default = "default_cleanup_schedule")]
    pub cleanup_schedule_hours: u32,
}

impl Default for LoggingConfig {
    fn default() -> Self {
        Self {
            level: "info".to_string(),
            database_path: "./logs.db".to_string(),
            request_body_logging: false,
            response_body_logging: false,
            max_body_size_bytes: 10000,
            excluded_fields: vec!["api_key".to_string(), "authorization".to_string()],
            retention_days: 30,
            cleanup_schedule_hours: 24,
        }
    }
}

fn default_log_level() -> String {
    "info".to_string()
}

fn default_database_path() -> String {
    "./logs.db".to_string()
}

fn default_max_body_size() -> usize {
    10000
}

fn default_excluded_fields() -> Vec<String> {
    vec!["api_key".to_string(), "authorization".to_string()]
}

fn default_retention_days() -> u32 {
    30
}

fn default_cleanup_schedule() -> u32 {
    24
}

/// Semantic cache configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticCacheConfig {
    pub enabled: bool,
    pub qdrant_url: String,
    #[serde(default = "default_collection_name")]
    pub collection_name: String,
    #[serde(default = "default_similarity_threshold")]
    pub similarity_threshold: f32,
    pub embedding_provider: String,
    pub embedding_model: String,
    #[serde(default = "default_ttl")]
    pub ttl_seconds: u64,
    #[serde(default = "default_max_cache_size")]
    pub max_cache_size: usize,
}

fn default_collection_name() -> String {
    "OBEY_API_cache".to_string()
}

fn default_similarity_threshold() -> f32 {
    0.95
}

fn default_ttl() -> u64 {
    3600
}

fn default_max_cache_size() -> usize {
    10000
}

/// Tier-1 in-memory exact-match cache configuration.
///
/// Catches byte-for-byte identical retries (and stream/non-stream variants
/// of the same request) with zero embedding overhead.  Independent of the
/// optional [`SemanticCacheConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExactCacheConfig {
    /// Master switch.  Default: enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Maximum number of cached entries before oldest-first eviction.
    #[serde(default = "default_exact_max_entries")]
    pub max_entries: usize,
    /// Per-entry TTL in seconds.
    #[serde(default = "default_exact_ttl")]
    pub ttl_seconds: u64,
    /// Maximum temperature for a request to be considered cacheable.
    /// Higher temperatures imply non-determinism and are not cached.
    #[serde(default = "default_exact_temperature_threshold")]
    pub temperature_threshold: f32,
}

impl Default for ExactCacheConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_entries: default_exact_max_entries(),
            ttl_seconds: default_exact_ttl(),
            temperature_threshold: default_exact_temperature_threshold(),
        }
    }
}

fn default_exact_max_entries() -> usize {
    5000
}

fn default_exact_ttl() -> u64 {
    3600
}

fn default_exact_temperature_threshold() -> f32 {
    0.15
}

/// Prompt-cache-aware routing configuration.
///
/// Controls prefix-hash sticky provider selection, cache-control
/// breakpoint injection, and cached-token-aware cost sorting. All fields
/// have defaults so an absent or partial `cache_aware_routing` section
/// keeps existing configs loading unchanged. See the `prompt-cache-routing`
/// spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheAwareRouting {
    /// Master switch. Default: disabled.
    #[serde(default)]
    pub enabled: bool,
    /// TTL in seconds for prefix-hash → provider affinity entries.
    /// `0` disables stickiness (allowed even when `enabled` is true).
    #[serde(default = "default_stickiness_ttl_seconds")]
    pub stickiness_ttl_seconds: u64,
    /// Fallback minimum uncached prefix tokens for models without an
    /// explicit `cache_min_tokens`.
    #[serde(default = "default_cache_min_tokens")]
    pub default_cache_min_tokens: u32,
    /// Assumed cache hit rate (0.0–1.0 inclusive) used by the routing cost
    /// sort when weighting cache-read vs uncached input prices. `0.0`
    /// keeps cost sorting identical to the uncached behavior.
    #[serde(default = "default_cost_sort_hit_rate")]
    pub cost_sort_hit_rate: f64,
}

impl Default for CacheAwareRouting {
    fn default() -> Self {
        Self {
            enabled: false,
            stickiness_ttl_seconds: default_stickiness_ttl_seconds(),
            default_cache_min_tokens: default_cache_min_tokens(),
            cost_sort_hit_rate: default_cost_sort_hit_rate(),
        }
    }
}

fn default_stickiness_ttl_seconds() -> u64 {
    300
}

fn default_cache_min_tokens() -> u32 {
    1024
}

fn default_cost_sort_hit_rate() -> f64 {
    0.0
}

/// Quota-aware routing configuration.
///
/// Controls whether the router considers provider quota/budget reservation
/// staleness and reserve floor when selecting a provider. All fields have
/// defaults so an absent or partial `quota_aware_routing` section keeps
/// existing configs loading unchanged. See the `quota-aware-routing` spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuotaAwareRouting {
    /// Master switch. Default: enabled.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Max age in seconds for quota/budget data before it is considered
    /// stale and ignored. Must be > 0.
    #[serde(default = "default_quota_staleness_seconds")]
    pub staleness_seconds: u64,
    /// Minimum fraction (0.0–1.0) of remaining quota to reserve as a floor;
    /// providers below this floor are deprioritized. Must be in [0.0, 1.0].
    #[serde(default = "default_quota_reserve_floor")]
    pub reserve_floor: f32,
}

impl Default for QuotaAwareRouting {
    fn default() -> Self {
        Self {
            enabled: true,
            staleness_seconds: default_quota_staleness_seconds(),
            reserve_floor: default_quota_reserve_floor(),
        }
    }
}

fn default_quota_staleness_seconds() -> u64 {
    900
}

fn default_quota_reserve_floor() -> f32 {
    0.10
}

/// Prometheus metrics configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PrometheusConfig {
    pub enabled: bool,
    #[serde(default = "default_metrics_path")]
    pub path: String,
}

fn default_metrics_path() -> String {
    "/metrics".to_string()
}

/// Context management configuration
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContextConfig {
    /// Enable automatic context truncation
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Truncation strategy: "remove_oldest" or "sliding_window"
    #[serde(default = "default_truncation_strategy")]
    pub truncation_strategy: String,
    /// Window size for sliding window strategy (number of messages to keep)
    #[serde(default = "default_sliding_window_size")]
    pub sliding_window_size: usize,
    /// Cache TTL for model capabilities in seconds
    #[serde(default = "default_capabilities_cache_ttl")]
    pub capabilities_cache_ttl_seconds: u64,
    /// Maximum retries for context truncation
    #[serde(default = "default_max_truncation_retries")]
    pub max_truncation_retries: usize,
    /// Default context window (tokens) used when model capabilities are unknown
    /// and no limit can be parsed from the provider error. Defaults to 32768.
    #[serde(default = "default_context_window")]
    pub default_context_window: u32,
    /// Check the context budget before every upstream request. Defaults to
    /// false (today's reactive behavior).
    #[serde(default)]
    pub proactive_enforcement: bool,
    /// What happens when a request cannot fit the selected model:
    /// "reject", "route_larger_context", "reduce", or "route_then_reduce".
    #[serde(default = "default_overflow_policy")]
    pub overflow_policy: String,
    /// How context is reduced when the policy calls for reduction:
    /// "remove_oldest", "sliding_window", "clear_tools_then_remove",
    /// or "summarize_then_trim".
    #[serde(default = "default_reduction_strategy")]
    pub reduction_strategy: String,
    /// Number of recent tool results kept when clearing old tool outputs.
    #[serde(default = "default_tool_result_keep_recent")]
    pub tool_result_keep_recent: usize,
    /// Tool names whose results are never cleared.
    #[serde(default)]
    pub tool_result_exclude_tools: Vec<String>,
    /// Placeholder text substituted for cleared tool results.
    #[serde(default = "default_tool_result_placeholder")]
    pub tool_result_placeholder: String,
    /// Summary trigger as a percentage of the context budget.
    #[serde(default = "default_summarize_trigger_percent")]
    pub summarize_trigger_percent: u32,
    /// Summary target as a percentage of the context budget.
    #[serde(default = "default_summarize_target_percent")]
    pub summarize_target_percent: u32,
    /// Summarizer model required when reduction_strategy is
    /// "summarize_then_trim".
    #[serde(default)]
    pub summarize_model: Option<String>,
    /// Timeout for the summarizer call in seconds.
    #[serde(default = "default_summarize_timeout_seconds")]
    pub summarize_timeout_seconds: u64,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            truncation_strategy: "remove_oldest".to_string(),
            sliding_window_size: 10,
            capabilities_cache_ttl_seconds: 3600,
            max_truncation_retries: 3,
            default_context_window: 32768,
            proactive_enforcement: false,
            overflow_policy: default_overflow_policy(),
            reduction_strategy: default_reduction_strategy(),
            tool_result_keep_recent: default_tool_result_keep_recent(),
            tool_result_exclude_tools: Vec::new(),
            tool_result_placeholder: default_tool_result_placeholder(),
            summarize_trigger_percent: default_summarize_trigger_percent(),
            summarize_target_percent: default_summarize_target_percent(),
            summarize_model: None,
            summarize_timeout_seconds: default_summarize_timeout_seconds(),
        }
    }
}

fn default_truncation_strategy() -> String {
    "remove_oldest".to_string()
}

fn default_sliding_window_size() -> usize {
    10
}

fn default_capabilities_cache_ttl() -> u64 {
    3600
}

fn default_max_truncation_retries() -> usize {
    3
}

fn default_context_window() -> u32 {
    32768
}

fn default_overflow_policy() -> String {
    "reduce".to_string()
}

fn default_reduction_strategy() -> String {
    "remove_oldest".to_string()
}

fn default_tool_result_keep_recent() -> usize {
    3
}

fn default_tool_result_placeholder() -> String {
    "[Earlier tool output omitted to meet the context budget.]".to_string()
}

fn default_summarize_trigger_percent() -> u32 {
    80
}

fn default_summarize_target_percent() -> u32 {
    65
}

fn default_summarize_timeout_seconds() -> u64 {
    10
}

/// Streaming reliability configuration.
///
/// Controls early synthetic SSE events, keep-alive cadence, true streaming
/// pass-through, inter-chunk timeouts, and truncation retry. All fields have
/// defaults matching the gateway's safe behavior so existing configs continue
/// working without a `streaming` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamingConfig {
    /// Emit a synthetic `role: assistant` event before the provider responds,
    /// resetting the client's idle timer.
    #[serde(default = "default_true")]
    pub emit_early_event: bool,

    /// Keep-alive interval in seconds (0 = disabled, use axum default).
    #[serde(default = "default_keepalive_interval")]
    pub keepalive_interval_seconds: u64,

    /// Enable true streaming pass-through for compatible providers.
    #[serde(default = "default_true")]
    pub passthrough_enabled: bool,

    /// Inter-chunk timeout: max seconds between SSE data events from provider.
    #[serde(default = "default_chunk_timeout")]
    pub chunk_timeout_seconds: u64,

    /// Retry with next provider when `finish_reason` is "length" and the
    /// response appears truncated.
    #[serde(default = "default_true")]
    pub retry_on_truncation: bool,

    /// Retry a pre-content stream truncation (the upstream dropped the
    /// connection mid-body before any content reached the client — e.g.
    /// `unexpected EOF during chunk size line`). When enabled, the gateway
    /// makes one same-provider retry for such transient transport failures
    /// before excluding the provider and failing over to the next one.
    #[serde(default = "default_true")]
    pub retry_on_stream_truncation: bool,

    /// Relay reasoning-only deltas to the client while a buffered dispatch
    /// waits for the full upstream response. Disable to restore the legacy
    /// behavior where nothing is relayed during buffering.
    #[serde(default = "default_true")]
    pub relay_reasoning_progress: bool,

    /// Data-carrying heartbeat cadence in seconds while a streaming response
    /// is otherwise silent (no relay frames, no upstream content): the
    /// gateway emits an empty-delta `chat.completion.chunk` `data:` event so
    /// clients whose chunk timers ignore SSE comment keep-alives never starve
    /// during long provider stalls or silent buffered dispatch. 0 disables
    /// (comment keep-alives alone, the legacy behavior).
    #[serde(default = "default_heartbeat_interval")]
    pub heartbeat_interval_seconds: u64,

    /// Carry a placeholder synthetic reasoning delta on heartbeat chunks
    /// (placeholder-reasoning-blob). Opt-in: some clients only count
    /// parsed reasoning/content deltas as stream progress — empty-delta
    /// heartbeats keep the connection alive but those clients still show a
    /// stall (and may abort) during long silent prefill (e.g. near-context-
    /// limit payloads). When enabled, heartbeat chunks carry a rotating
    /// placeholder `delta.reasoning` phase line ("Processing the request
    /// context…") which those clients render as thinking progress. The
    /// placeholder stops permanently at the first real reasoning/content
    /// delta and the final replay is unchanged. Requires
    /// `heartbeat_interval_seconds > 0`.
#[serde(default = "default_false")]
pub placeholder_reasoning: bool,

/// Stream resume (reconnect replay) settings: journaled SSE frames are
/// retained per stream so a reconnecting client can replay the window
/// it missed. See the `streaming-resume` spec.
#[serde(default)]
pub resume: ResumeConfig,
}

/// Stream resume (reconnect replay) configuration.
///
/// Controls whether streaming responses are journaled for replay and how
/// long a per-stream journal is retained. All fields have defaults so an
/// absent `streaming.resume` section keeps resume on with safe bounds;
/// `streaming.resume.enabled: false` restores the legacy behavior (no
/// journaling, no replay).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResumeConfig {
/// Enable stream resume: journal SSE frames per stream so reconnecting
/// clients can replay missed events via the resume endpoints.
#[serde(default = "default_true")]
pub enabled: bool,

/// How long a completed or in-flight stream's journal is retained for
/// replay, in seconds (60–86_400 inclusive).
#[serde(default = "default_resume_ttl_seconds")]
pub resume_ttl_seconds: u64,

/// Per-stream journal byte ceiling (minimum 65_536 = 64 KiB). The oldest
/// journaled frames are evicted once a stream's retained bytes exceed
/// this bound.
#[serde(default = "default_resume_max_bytes_per_stream")]
pub resume_max_bytes_per_stream: usize,
}

impl Default for ResumeConfig {
fn default() -> Self {
Self {
enabled: true,
resume_ttl_seconds: default_resume_ttl_seconds(),
resume_max_bytes_per_stream: default_resume_max_bytes_per_stream(),
}
}
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            emit_early_event: true,
            keepalive_interval_seconds: default_keepalive_interval(),
            passthrough_enabled: true,
            chunk_timeout_seconds: default_chunk_timeout(),
            retry_on_truncation: true,
            retry_on_stream_truncation: true,
            relay_reasoning_progress: true,
            heartbeat_interval_seconds: default_heartbeat_interval(),
            placeholder_reasoning: false,
            resume: ResumeConfig::default(),
        }
    }
}

impl StreamingConfig {
    /// Streaming Reliability is active when the early synthetic SSE event or a
    /// custom keep-alive interval is enabled (`0` = axum default = disabled).
    pub fn reliability_enabled(&self) -> bool {
        self.emit_early_event || self.keepalive_interval_seconds > 0
    }
}

fn default_keepalive_interval() -> u64 {
    5
}

fn default_heartbeat_interval() -> u64 {
    15
}

fn default_false() -> bool {
    false
}

fn default_chunk_timeout() -> u64 {
    60
}

fn default_resume_ttl_seconds() -> u64 {
    900
}

fn default_resume_max_bytes_per_stream() -> usize {
    16_777_216
}

/// Virtual key management configuration.
///
/// Controls whether the gateway enforces caller authentication via virtual
/// keys and where key records are persisted. Defaults to enforcement
/// `disabled` so the feature is fully opt-in and existing deployments are
/// unaffected. See the `virtual-key-management` spec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualKeysConfig {
    /// Enforcement mode: `disabled` (default), `optional`, or `required`.
    #[serde(default = "default_enforcement")]
    pub enforcement: EnforcementMode,
    /// Path to the SQLite database used for key storage and usage tracking.
    #[serde(default = "default_keys_db_path")]
    pub database_path: String,
}

impl Default for VirtualKeysConfig {
    fn default() -> Self {
        Self {
            enforcement: default_enforcement(),
            database_path: default_keys_db_path(),
        }
    }
}

/// Virtual key enforcement mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnforcementMode {
    /// Ignore virtual keys entirely; route using provider keys directly.
    Disabled,
    /// Validate and track `vk_`-prefixed keys when present; pass others through.
    Optional,
    /// Reject any request that does not present a valid virtual key.
    Required,
}

impl Default for EnforcementMode {
    fn default() -> Self {
        Self::Disabled
    }
}

fn default_enforcement() -> EnforcementMode {
    EnforcementMode::Disabled
}

fn default_keys_db_path() -> String {
    "./keys.db".to_string()
}

#[cfg(test)]
mod streaming_config_tests {
    use super::*;

    #[test]
    fn streaming_reliability_enabled_reflects_early_event_and_keepalive() {
        assert!(StreamingConfig::default().reliability_enabled());
        for (emit_early_event, keepalive_interval_seconds, expected) in
            [(false, 0, false), (false, 10, true), (true, 0, true)]
        {
            let cfg = StreamingConfig {
                emit_early_event,
                keepalive_interval_seconds,
                ..StreamingConfig::default()
            };
            assert_eq!(cfg.reliability_enabled(), expected);
        }
    }

    // Streaming Reliability, Task 1.3: StreamingConfig deserialization
    // **Validates: Requirements 7.3**

#[test]
fn test_streaming_config_deserialize_all_fields_present() {
    let yaml = r#"
emit_early_event: false
keepalive_interval_seconds: 10
passthrough_enabled: false
chunk_timeout_seconds: 30
retry_on_truncation: false
retry_on_stream_truncation: false
relay_reasoning_progress: false
heartbeat_interval_seconds: 0
placeholder_reasoning: true
resume:
  enabled: false
  resume_ttl_seconds: 3600
  resume_max_bytes_per_stream: 1048576
"#;
    let cfg: StreamingConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(
        cfg,
        StreamingConfig {
            emit_early_event: false,
            keepalive_interval_seconds: 10,
            passthrough_enabled: false,
            chunk_timeout_seconds: 30,
            retry_on_truncation: false,
            retry_on_stream_truncation: false,
            relay_reasoning_progress: false,
            heartbeat_interval_seconds: 0,
            placeholder_reasoning: true,
            resume: ResumeConfig {
                enabled: false,
                resume_ttl_seconds: 3600,
                resume_max_bytes_per_stream: 1_048_576,
            },
        }
    );
}

    #[test]
    fn test_streaming_config_deserialize_empty_section_applies_defaults() {
        // An empty `streaming: {}` section should fill every field from defaults.
        let cfg: StreamingConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(cfg, StreamingConfig::default());
        assert!(cfg.emit_early_event);
        assert_eq!(cfg.keepalive_interval_seconds, 5);
        assert!(cfg.passthrough_enabled);
        assert_eq!(cfg.chunk_timeout_seconds, 60);
        assert!(cfg.retry_on_truncation);
        assert!(cfg.retry_on_stream_truncation);
    }

    #[test]
    fn test_streaming_config_deserialize_partial_fields_default_the_rest() {
        // Fields omitted from a present section fall back to their defaults.
        let yaml = "keepalive_interval_seconds: 15";
        let cfg: StreamingConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(cfg.keepalive_interval_seconds, 15);
        assert!(cfg.emit_early_event);
        assert!(cfg.passthrough_enabled);
        assert_eq!(cfg.chunk_timeout_seconds, 60);
        assert!(cfg.retry_on_truncation);
        assert!(cfg.retry_on_stream_truncation);
    }

    // Buffered reasoning progress relay, Task 3: relay_reasoning_progress
    // defaults to on so existing configs gain the relay without edits.

    #[test]
    fn test_streaming_config_relay_reasoning_progress_default_is_true() {
        assert!(StreamingConfig::default().relay_reasoning_progress);
    }

    #[test]
    fn test_streaming_config_absent_section_defaults_relay_reasoning_progress_true() {
        // A config document with no top-level `streaming` key deserializes to
        // `None`; callers fall back to `StreamingConfig::default()` at use
        // time, which must have the relay enabled.
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 100
"#;
        let cfg: crate::config::Config = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.streaming.is_none());
        assert!(cfg.streaming.unwrap_or_default().relay_reasoning_progress);
    }

    #[test]
    fn test_streaming_config_relay_reasoning_progress_false_round_trips() {
        let cfg: StreamingConfig = serde_yaml::from_str("relay_reasoning_progress: false").unwrap();
        assert!(!cfg.relay_reasoning_progress);
        let serialized = serde_yaml::to_string(&cfg).unwrap();
        assert!(serialized.contains("relay_reasoning_progress: false"));
    }

    // Data-carrying heartbeat chunks: heartbeat_interval_seconds defaults to 15
// so existing configs gain the heartbeat without edits; 0 disables.

#[test]
fn test_streaming_config_heartbeat_interval_default_is_15() {
    assert_eq!(
        StreamingConfig::default().heartbeat_interval_seconds,
        15,
        "heartbeat default must be 15s"
    );
}

#[test]
fn test_streaming_config_absent_section_defaults_heartbeat_15() {
    let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  timeout_seconds: 30
model_groups:
- name: "default"
  version_fallback_enabled: false
  models:
  - provider: "openai"
    model: "gpt-4"
    priority: 100
"#;
    let cfg: crate::config::Config = serde_yaml::from_str(yaml).unwrap();
    assert!(cfg.streaming.is_none());
    assert_eq!(
        cfg.streaming.unwrap_or_default().heartbeat_interval_seconds,
        15
    );
}

#[test]
fn test_streaming_config_heartbeat_interval_zero_round_trips() {
    let cfg: StreamingConfig = serde_yaml::from_str("heartbeat_interval_seconds: 0").unwrap();
    assert_eq!(cfg.heartbeat_interval_seconds, 0);
    let serialized = serde_yaml::to_string(&cfg).unwrap();
    assert!(serialized.contains("heartbeat_interval_seconds: 0"));
}

// Placeholder reasoning blobs: opt-in, off by default so existing configs
// keep pure empty-delta heartbeats.

#[test]
fn test_streaming_config_placeholder_reasoning_default_is_false() {
    assert!(!StreamingConfig::default().placeholder_reasoning);
}

#[test]
fn test_streaming_config_placeholder_reasoning_true_round_trips() {
    let cfg: StreamingConfig = serde_yaml::from_str("placeholder_reasoning: true").unwrap();
    assert!(cfg.placeholder_reasoning);
    let serialized = serde_yaml::to_string(&cfg).unwrap();
    assert!(serialized.contains("placeholder_reasoning: true"));
}

// Stream resume, Task 3: ResumeConfig defaults and serde round-trip.
// **Validates: Requirements 8.1**

#[test]
fn test_streaming_config_resume_defaults_when_section_absent() {
    // An empty `streaming:` section and a partially populated one both fill
    // `resume` from ResumeConfig::default().
    let empty: StreamingConfig = serde_yaml::from_str("{}").unwrap();
    assert_eq!(empty.resume, ResumeConfig::default());
    let partial: StreamingConfig = serde_yaml::from_str("keepalive_interval_seconds: 15").unwrap();
    assert_eq!(partial.resume, ResumeConfig::default());
}

#[test]
fn test_resume_config_defaults() {
    let default = ResumeConfig::default();
    assert!(default.enabled);
    assert_eq!(default.resume_ttl_seconds, 900);
    assert_eq!(default.resume_max_bytes_per_stream, 16_777_216);
}

#[test]
fn test_resume_config_absent_section_defaults() {
    // A config document with no top-level `streaming` key deserializes to
    // `None`; callers fall back to `StreamingConfig::default()` at use
    // time, which must carry the resume defaults.
    let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  timeout_seconds: 30
model_groups:
- name: "default"
  version_fallback_enabled: false
  models:
  - provider: "openai"
    model: "gpt-4"
    priority: 100
"#;
    let cfg: crate::config::Config = serde_yaml::from_str(yaml).unwrap();
    assert!(cfg.streaming.is_none());
    assert_eq!(
        cfg.streaming.unwrap_or_default().resume,
        ResumeConfig::default()
    );
}

#[test]
fn test_resume_config_partial_fields_default_the_rest() {
    let yaml = r#"
resume:
  resume_ttl_seconds: 120
"#;
    let cfg: StreamingConfig = serde_yaml::from_str(yaml).unwrap();
    assert!(cfg.resume.enabled);
    assert_eq!(cfg.resume.resume_ttl_seconds, 120);
    assert_eq!(cfg.resume.resume_max_bytes_per_stream, 16_777_216);
}

#[test]
fn test_resume_config_round_trips() {
    let yaml = r#"
resume:
  enabled: false
  resume_ttl_seconds: 3600
  resume_max_bytes_per_stream: 65536
"#;
    let cfg: StreamingConfig = serde_yaml::from_str(yaml).unwrap();
    assert!(!cfg.resume.enabled);
    assert_eq!(cfg.resume.resume_ttl_seconds, 3600);
    assert_eq!(cfg.resume.resume_max_bytes_per_stream, 65_536);
    let serialized = serde_yaml::to_string(&cfg).unwrap();
    assert!(serialized.contains("resume_ttl_seconds: 3600"));
    assert!(serialized.contains("resume_max_bytes_per_stream: 65536"));
    // Round-trip: the serialized form parses back to the same config.
    let reparsed: StreamingConfig = serde_yaml::from_str(&serialized).unwrap();
    assert_eq!(reparsed, cfg);
}

// Context Overflow Management, Task 1.3: ContextConfig deserialization
    // **Validates: Requirements US-4, US-6**

    #[test]
    fn test_context_config_deserialize_empty_section_applies_defaults() {
        // An absent or empty `context:` section fills every field from defaults.
        let cfg: ContextConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(cfg, ContextConfig::default());
        assert!(!cfg.proactive_enforcement);
        assert_eq!(cfg.overflow_policy, "reduce");
        assert_eq!(cfg.reduction_strategy, "remove_oldest");
        assert_eq!(cfg.tool_result_keep_recent, 3);
        assert!(cfg.tool_result_exclude_tools.is_empty());
        assert_eq!(
            cfg.tool_result_placeholder,
            "[Earlier tool output omitted to meet the context budget.]"
        );
        assert_eq!(cfg.summarize_trigger_percent, 80);
        assert_eq!(cfg.summarize_target_percent, 65);
        assert_eq!(cfg.summarize_model, None);
        assert_eq!(cfg.summarize_timeout_seconds, 10);
    }

    #[test]
    fn test_context_config_deserialize_partial_fields_default_the_rest() {
        let yaml = r#"
            proactive_enforcement: true
            overflow_policy: route_then_reduce
            summarize_model: gpt-4o-mini
        "#;
        let cfg: ContextConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.proactive_enforcement);
        assert_eq!(cfg.overflow_policy, "route_then_reduce");
        assert_eq!(cfg.summarize_model.as_deref(), Some("gpt-4o-mini"));
        assert_eq!(cfg.reduction_strategy, "remove_oldest");
        assert_eq!(cfg.tool_result_keep_recent, 3);
        assert!(cfg.tool_result_exclude_tools.is_empty());
        assert_eq!(
            cfg.tool_result_placeholder,
            "[Earlier tool output omitted to meet the context budget.]"
        );
        assert_eq!(cfg.summarize_trigger_percent, 80);
        assert_eq!(cfg.summarize_target_percent, 65);
        assert_eq!(cfg.summarize_timeout_seconds, 10);
    }

    #[test]
    fn test_context_config_deserialize_all_overflow_fields_present() {
        let yaml = r#"
            enabled: true
            truncation_strategy: sliding_window
            proactive_enforcement: true
            overflow_policy: reject
            reduction_strategy: summarize_then_trim
            tool_result_keep_recent: 5
            tool_result_exclude_tools: [fetch, search]
            tool_result_placeholder: "[omitted]"
            summarize_trigger_percent: 90
            summarize_target_percent: 50
            summarize_model: claude-3-5-haiku
            summarize_timeout_seconds: 30
        "#;
        let cfg: ContextConfig = serde_yaml::from_str(yaml).unwrap();
        assert!(cfg.proactive_enforcement);
        assert_eq!(cfg.overflow_policy, "reject");
        assert_eq!(cfg.reduction_strategy, "summarize_then_trim");
        assert_eq!(cfg.tool_result_keep_recent, 5);
        assert_eq!(cfg.tool_result_exclude_tools, vec!["fetch", "search"]);
        assert_eq!(cfg.tool_result_placeholder, "[omitted]");
        assert_eq!(cfg.summarize_trigger_percent, 90);
        assert_eq!(cfg.summarize_target_percent, 50);
        assert_eq!(cfg.summarize_model.as_deref(), Some("claude-3-5-haiku"));
        assert_eq!(cfg.summarize_timeout_seconds, 30);
        assert_eq!(cfg.truncation_strategy, "sliding_window");
    }

    #[test]
    fn structured_output_yaml_deserializes_at_every_config_level() {
        let yaml = r#"
server:
  host: 127.0.0.1
  port: 8080
providers:
  - name: openai
    type: openai
model_groups:
  - name: default
    structured_output:
      max_retries: 3
      passthrough_providers: [openai]
    models:
      - provider: openai
        model: gpt-4o
        structured_output_passthrough: true
structured_output:
  enabled: true
  max_retries: 2
  retry_temperature: 0.4
  passthrough_providers: [openai]
"#;

        let config: Config = serde_yaml::from_str(yaml).unwrap();
        let global = config.structured_output.as_ref().unwrap();
        assert!(global.enabled);
        assert_eq!(global.max_retries, 2);
        assert_eq!(global.retry_temperature, 0.4);
        assert_eq!(global.passthrough_providers, vec!["openai"]);

        let group_override = config.model_groups[0].structured_output.as_ref().unwrap();
        assert_eq!(group_override.max_retries, Some(3));
        assert_eq!(
            group_override.passthrough_providers.as_deref(),
            Some(["openai".to_string()].as_slice())
        );
        assert_eq!(
            config.model_groups[0].models[0].structured_output_passthrough,
            Some(true)
        );
    }

    #[test]
    fn structured_output_yaml_fields_default_to_none_when_absent() {
        let model: ProviderModel =
            serde_yaml::from_str("provider: openai\nmodel: gpt-4o\n").unwrap();
        assert_eq!(model.structured_output_passthrough, None);
        assert_eq!(model.tier, None);
        assert_eq!(model.context_window, 0);
        assert!(model.specializations.is_empty());

        let group: ModelGroup = serde_yaml::from_str(
            "name: default\nmodels:\n  - provider: openai\n    model: gpt-4o\n",
        )
        .unwrap();
        assert_eq!(group.structured_output, None);
    }

    #[test]
    fn provider_model_cache_fields_default_to_none_when_absent() {
        // Existing (pre-cache) model YAML must load unchanged.
        let legacy: ProviderModel =
            serde_yaml::from_str("provider: openai\nmodel: gpt-4o\n").unwrap();
        assert_eq!(legacy.cost_per_million_cache_read_input_tokens, None);
        assert_eq!(legacy.cost_per_million_cache_creation_input_tokens, None);
        assert_eq!(legacy.cache_min_tokens, None);
        assert_eq!(legacy.cache_support, None);
    }

    #[test]
    fn provider_model_cache_fields_deserialize_when_present() {
        let model: ProviderModel = serde_yaml::from_str(
            r#"
provider: anthropic
model: claude-3-7-sonnet
cost_per_million_cache_read_input_tokens: 0.30
cost_per_million_cache_creation_input_tokens: 3.75
cache_min_tokens: 2048
cache_support:
  type: explicit
  max_breakpoints: 4
"#,
        )
        .unwrap();
        assert_eq!(model.cost_per_million_cache_read_input_tokens, Some(0.30));
        assert_eq!(
            model.cost_per_million_cache_creation_input_tokens,
            Some(3.75)
        );
        assert_eq!(model.cache_min_tokens, Some(2048));
        assert_eq!(
            model.cache_support,
            Some(PromptCacheSupport::Explicit { max_breakpoints: 4 })
        );

        let automatic: ProviderModel = serde_yaml::from_str(
            "provider: openai\nmodel: gpt-4o\ncache_support:\n  type: automatic\n",
        )
        .unwrap();
        assert_eq!(automatic.cache_support, Some(PromptCacheSupport::Automatic));
    }

    #[test]
    fn cache_aware_routing_section_defaults_and_deserializes() {
        // Absent section applies defaults (disabled).
        let config: Config = serde_yaml::from_str(
            "server:\n  host: 127.0.0.1\n  port: 8080\nproviders: []\nmodel_groups: []\n",
        )
        .unwrap();
        assert_eq!(config.cache_aware_routing, CacheAwareRouting::default());
        assert!(!config.cache_aware_routing.enabled);

        // Empty section fills every field from defaults.
        let empty: CacheAwareRouting = serde_yaml::from_str("{}").unwrap();
        assert_eq!(empty, CacheAwareRouting::default());
        assert_eq!(empty.stickiness_ttl_seconds, 300);
        assert_eq!(empty.default_cache_min_tokens, 1024);
        assert_eq!(empty.cost_sort_hit_rate, 0.0);

        // Partial section defaults the rest.
        let yaml = "enabled: true\nstickiness_ttl_seconds: 60";
        let partial: CacheAwareRouting = serde_yaml::from_str(yaml).unwrap();
        assert!(partial.enabled);
        assert_eq!(partial.stickiness_ttl_seconds, 60);
        assert_eq!(partial.default_cache_min_tokens, 1024);
        assert_eq!(partial.cost_sort_hit_rate, 0.0);

        // Full section round-trips.
        let full: CacheAwareRouting = serde_yaml::from_str(
        "enabled: true\nstickiness_ttl_seconds: 600\ndefault_cache_min_tokens: 512\ncost_sort_hit_rate: 0.8",
    )
    .unwrap();
        assert_eq!(
            full,
            CacheAwareRouting {
                enabled: true,
                stickiness_ttl_seconds: 600,
                default_cache_min_tokens: 512,
                cost_sort_hit_rate: 0.8,
            }
        );
    }

    #[test]
    fn provider_model_smart_routing_fields_deserialize_and_default() {
        let legacy: ProviderModel =
            serde_yaml::from_str("provider: openai\nmodel: gpt-4o\n").unwrap();
        assert_eq!(legacy.tier, None);
        assert_eq!(legacy.context_window, 0);
        assert!(legacy.specializations.is_empty());

        let configured: ProviderModel = serde_yaml::from_str(
            r#"
provider: openai
model: gpt-4o
tier: balanced
context_window: 128000
specializations: [code_generation, factual_qa]
"#,
        )
        .unwrap();
        assert_eq!(configured.tier, Some(SmartRoutingTier::Balanced));
        assert_eq!(configured.context_window, 128_000);
        assert_eq!(
            configured.specializations,
            vec![TaskType::CodeGeneration, TaskType::FactualQA]
        );
    }

    #[test]
    fn memory_yaml_deserializes_at_every_config_level_and_serializes_snake_case() {
        let yaml = r#"
server:
  host: 127.0.0.1
  port: 8080
providers:
  - name: openai
    type: openai
    memory:
      enabled: true
      injection_strategy: synthetic_message
      max_injection_tokens: 250
model_groups:
  - name: default
    memory:
      enabled: false
      injection_strategy: system_prompt_prefix
      max_injection_tokens: 125
    models:
      - provider: openai
        model: gpt-4o
memory:
  enabled: true
  injection_strategy: synthetic_message
"#;

        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(
            config.memory.as_ref().unwrap().injection_strategy,
            crate::memory::InjectionStrategy::SyntheticMessage
        );
        assert_eq!(
            config.providers[0].memory.as_ref().unwrap().enabled,
            Some(true)
        );
        assert_eq!(
            config.model_groups[0]
                .memory
                .as_ref()
                .unwrap()
                .max_injection_tokens,
            Some(125)
        );

        let serialized = serde_yaml::to_string(&config).unwrap();
        assert!(serialized.contains("injection_strategy: synthetic_message"));
        assert!(serialized.contains("injection_strategy: system_prompt_prefix"));
        assert!(!serialized.contains("SyntheticMessage"));
        assert!(!serialized.contains("SystemPromptPrefix"));
    }

    #[test]
    fn absent_memory_fields_deserialize_to_none() {
        let yaml = r#"
server:
  host: 127.0.0.1
  port: 8080
providers:
  - name: openai
    type: openai
model_groups:
  - name: default
    models:
      - provider: openai
        model: gpt-4o
"#;

        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert!(config.memory.is_none());
        assert!(config.providers[0].memory.is_none());
        assert!(config.model_groups[0].memory.is_none());
        assert!(config.validate().is_ok());
    }

    #[test]
    fn codex_model_allowlists_deserialize_and_default() {
        let absent: Config = serde_yaml::from_str(
            r#"
server:
  host: 127.0.0.1
  port: 8080
providers:
  - name: openai
    type: openai
model_groups:
  - name: default
    models:
      - provider: openai
        model: gpt-4o
"#,
        )
        .unwrap();
        assert!(absent.xhigh_models_allowlist.is_empty());
        assert!(absent.reasoning_models_allowlist.is_empty());

        let configured: Config = serde_yaml::from_str(
            r#"
server:
  host: 127.0.0.1
  port: 8080
providers:
  - name: openai
    type: openai
model_groups:
  - name: default
    models:
      - provider: openai
        model: gpt-4o
xhigh_models_allowlist: [custom-xhigh]
reasoning_models_allowlist: [custom-reasoning]
"#,
        )
        .unwrap();
        assert_eq!(configured.xhigh_models_allowlist, ["custom-xhigh"]);
        assert_eq!(configured.reasoning_models_allowlist, ["custom-reasoning"]);
    }

    #[test]
    fn test_config_missing_streaming_section_defaults_to_none() {
        // A config document with no top-level `streaming` key deserializes to
        // `None`; callers fall back to `StreamingConfig::default()` at use time.
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 100
"#;
        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert!(config.streaming.is_none());
    }
}

// reasoning-model-catalog, Task 5: accepted_efforts serde round-trips
#[cfg(test)]
mod accepted_efforts_config_tests {
    use super::*;

    fn base_model() -> ProviderModel {
        ProviderModel {
            weight: 1,
            provider: "openai".to_string(),
            model: "gpt-5.2".to_string(),
            cost_per_million_input_tokens: 1.0,
            cost_per_million_output_tokens: 2.0,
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
        }
    }

    #[test]
    fn accepted_efforts_round_trips_when_set() {
        let model = ProviderModel {
            accepted_efforts: Some(vec!["high".to_string(), "max".to_string()]),
            weight: 1,
            ..base_model()
        };
        let serialized = serde_yaml::to_string(&model).unwrap();
        assert!(serialized.contains("accepted_efforts:"));
        let deserialized: ProviderModel = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(deserialized, model);
        assert_eq!(
            deserialized.accepted_efforts,
            Some(vec!["high".to_string(), "max".to_string()])
        );
    }

#[test]
fn accepted_efforts_omitted_when_none() {
    let serialized = serde_yaml::to_string(&base_model()).unwrap();
    assert!(!serialized.contains("accepted_efforts"));
    let deserialized: ProviderModel = serde_yaml::from_str(&serialized).unwrap();
    assert!(deserialized.accepted_efforts.is_none());
}
}

// strategy-picker-breadth, Task 1: RoutingStrategy serde round-trips
#[cfg(test)]
mod routing_strategy_config_tests {
    use super::*;

    #[test]
    fn routing_strategy_round_trips_all_snake_case_names() {
        for (name, expected) in [
            ("priority", RoutingStrategy::Priority),
            ("round_robin", RoutingStrategy::RoundRobin),
            ("least_used", RoutingStrategy::LeastUsed),
            ("weighted", RoutingStrategy::Weighted),
            ("least_latency", RoutingStrategy::LeastLatency),
        ] {
            let parsed: RoutingStrategy = serde_yaml::from_str(name).unwrap();
            assert_eq!(parsed, expected);
            let serialized = serde_yaml::to_string(&expected).unwrap();
            assert_eq!(serialized.trim(), name);
        }
    }

    #[test]
    fn routing_strategy_defaults_to_priority() {
        assert_eq!(
            RoutingStrategy::default(),
            RoutingStrategy::Priority
        );
        let group: ModelGroup = serde_yaml::from_str(
            "name: g\nmodels:\n- provider: openai\n  model: gpt-4o\n",
        )
        .unwrap();
        assert_eq!(group.strategy, RoutingStrategy::Priority);
    }
}

// Feature: github-copilot-oauth-provider, Task 1: config schema
// **Validates: Requirements 1.1, 1.2, 8.1**
#[cfg(test)]
mod github_copilot_config_tests {
    use super::*;

    #[test]
    fn github_copilot_provider_parses_with_defaults() {
        // Req 1.1: type github-copilot parses with auth_method defaulting to
        // device-oauth; no base_url required, no other provider-specific
        // fields.
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "copilot"
    type: "github-copilot"
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "copilot"
        model: "gpt-4o"
        priority: 100
"#;
        let config: Config = serde_yaml::from_str(yaml).unwrap();
        let provider = &config.providers[0];
        assert_eq!(provider.provider_type, "github-copilot");
        assert_eq!(provider.auth_method, None);
        assert_eq!(provider.base_url, None);
        // Default API base applies at resolution time (Req 1.1).
        assert_eq!(
            provider.effective_base_url(),
            Some("https://api.githubcopilot.com")
        );
    }

    #[test]
    fn github_copilot_auth_method_api_key_parses() {
        // Req 8.1: PAT through the existing api_key_env mechanism.
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "copilot-pat"
    type: "github-copilot"
    auth_method: "api-key"
    api_key_env: "COPILOT_PAT"
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "copilot-pat"
        model: "gpt-4o"
        priority: 100
"#;
        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(
            config.providers[0].auth_method.as_deref(),
            Some("api-key")
        );
        assert_eq!(
            config.providers[0].api_key_env.as_deref(),
            Some("COPILOT_PAT")
        );
    }

    #[test]
    fn github_copilot_snake_case_auth_method_round_trips() {
        let provider = Provider {
            name: "copilot".to_string(),
            provider_type: "github-copilot".to_string(),
            auth_method: Some("device-oauth".to_string()),
            ..test_copilot_provider()
        };
        let yaml = serde_yaml::to_string(&provider).unwrap();
        assert!(yaml.contains("auth_method: device-oauth"));
        let back: Provider = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(back.auth_method.as_deref(), Some("device-oauth"));
        assert_eq!(back.provider_type, "github-copilot");
    }

    #[test]
    fn github_copilot_effective_base_url_explicit_wins() {
        let provider = Provider {
            base_url: Some("https://proxy.example.com".to_string()),
            ..test_copilot_provider()
        };
        assert_eq!(
            provider.effective_base_url(),
            Some("https://proxy.example.com")
        );
    }

    #[test]
    fn other_provider_types_keep_base_url_none_default() {
        let provider = Provider {
            provider_type: "openai".to_string(),
            ..test_copilot_provider()
        };
        assert_eq!(provider.effective_base_url(), None);
    }

    fn test_copilot_provider() -> Provider {
        Provider {
            name: "copilot".to_string(),
            provider_type: "github-copilot".to_string(),
            base_url: None,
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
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
        }
    }
}

#[cfg(test)]
mod runtime_resolution_tests {
    use super::*;
    use std::env;

    #[test]
    fn test_provider_resolve_api_key() {
        env::set_var("TEST_API_KEY", "sk-test123");

        let provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
            api_key_env: Some("TEST_API_KEY".to_string()),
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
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
        };

        assert_eq!(provider.resolve_api_key(), Some("sk-test123".to_string()));

        env::remove_var("TEST_API_KEY");
    }

    #[test]
    fn test_provider_resolve_api_key_none() {
        let provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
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
        };

        assert_eq!(provider.resolve_api_key(), None);
    }

    #[test]
    fn test_provider_resolve_custom_headers() {
        env::set_var("CUSTOM_TOKEN", "token123");

        let mut headers = HashMap::new();
        headers.insert("X-API-Key".to_string(), "${CUSTOM_TOKEN}".to_string());
        headers.insert("X-Static".to_string(), "static-value".to_string());

        let provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: headers,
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
        };

        let resolved = provider.resolve_custom_headers();
        assert_eq!(resolved.get("X-API-Key"), Some(&"token123".to_string()));
        assert_eq!(resolved.get("X-Static"), Some(&"static-value".to_string()));

        env::remove_var("CUSTOM_TOKEN");
    }

    #[test]
    fn test_provider_effective_custom_headers_user_agent() {
        env::set_var("TEST_UA_TOKEN", "ua-token");

        let mut provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
            user_agent: Some("my-app/1.0 (${TEST_UA_TOKEN})".to_string()),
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
        };

        // Env substitution applies to the user agent.
        assert_eq!(
            provider.resolve_user_agent(),
            Some("my-app/1.0 (ua-token)".to_string())
        );
        // UA is injected into the effective header set.
        let effective = provider.effective_custom_headers();
        assert_eq!(
            effective.get("User-Agent"),
            Some(&"my-app/1.0 (ua-token)".to_string())
        );

        // An explicit User-Agent custom header takes precedence.
        provider
            .custom_headers
            .insert("user-agent".to_string(), "explicit/2.0".to_string());
        let effective = provider.effective_custom_headers();
        assert_eq!(
            effective.get("user-agent"),
            Some(&"explicit/2.0".to_string())
        );
        assert_eq!(effective.get("User-Agent"), None);

        // An empty user_agent resolves to None and injects nothing.
        provider.user_agent = Some(String::new());
        assert_eq!(provider.resolve_user_agent(), None);
        provider.custom_headers.clear();
        assert!(provider.effective_custom_headers().is_empty());

        env::remove_var("TEST_UA_TOKEN");
    }

    #[test]
    fn buffered_upstream_streaming_defaults_by_provider_type() {
        let parse = |yaml: &str| -> Provider { serde_yaml::from_str(yaml).unwrap() };

        // YAML without the field parses and leaves it unset.
        for provider_type in ["openai", "nvidia_nim", "ollama"] {
            let provider = parse(&format!("name: p\ntype: {provider_type}\n"));
            assert_eq!(provider.buffered_upstream_streaming, None);
            assert!(
                provider.effective_buffered_upstream_streaming(),
                "{provider_type} should stream upstream by default"
            );
        }

        let bedrock = parse("name: b\ntype: bedrock\n");
        assert!(!bedrock.effective_buffered_upstream_streaming());

        // An explicit value always wins.
        let opted_out = parse("name: p\ntype: openai\nbuffered_upstream_streaming: false\n");
        assert_eq!(opted_out.buffered_upstream_streaming, Some(false));
        assert!(!opted_out.effective_buffered_upstream_streaming());

        let opted_in = parse("name: b\ntype: bedrock\nbuffered_upstream_streaming: true\n");
        assert!(opted_in.effective_buffered_upstream_streaming());
    }

    #[test]
    fn test_provider_resolve_api_key_prefers_runtime_secret() {
        let provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
            api_key_env: Some("OPENAI_API_KEY".to_string()),
            api_key_encrypted: Some("enc-v1:abc:def".to_string()),
            api_secret_env: None,
            api_secret_encrypted: None,
            auth_method: None,
            resolved_api_key: Some("decrypted-key".to_string()),
            resolved_api_secret: None,
            region: None,
            timeout_seconds: 30,
            ttfb_timeout_seconds: None,
            total_timeout_seconds: None,
            buffered_upstream_streaming: None,
            disable_parallel_tool_calls: false,
            zero_data_retention: false,
            rate_limit_max_wait_ms: None,
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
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
        };

        assert_eq!(
            provider.resolve_api_key(),
            Some("decrypted-key".to_string())
        );
    }

    #[test]
    fn test_provider_plaintext_secret_detection() {
        let provider = Provider {
            name: "test".to_string(),
            provider_type: "openai".to_string(),
            base_url: None,
            api_key_env: Some("sk-test-secret-12345678901234567890".to_string()),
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
            max_connections: 100,
            rate_limit_per_minute: 0,
            custom_headers: HashMap::new(),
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
        };

        assert!(provider.has_plaintext_api_key_input());
        assert!(!provider.resolve_api_key().is_some());
    }

    #[test]
    fn test_admin_auth_resolve_credentials() {
        env::set_var("ADMIN_USER", "admin");
        env::set_var("ADMIN_PASS", "secret");

        let auth = AdminAuthConfig {
            enabled: true,
            username_env: Some("ADMIN_USER".to_string()),
            password_env: Some("ADMIN_PASS".to_string()),
            ..Default::default()
        };

        assert_eq!(auth.resolve_username(), Some("admin".to_string()));
        assert_eq!(auth.resolve_password(), Some("secret".to_string()));

        env::remove_var("ADMIN_USER");
        env::remove_var("ADMIN_PASS");
    }
}

#[cfg(test)]
mod admin_security_config_tests {
    use super::*;

    // black-october-security-hardening, Task 1: AdminSecurityMode + auth-section
    // presence detection.
    // **Validates: Requirements 1.1, 1.2, 1.4**

    #[test]
    fn test_admin_auth_section_present_when_key_exists() {
        let admin: AdminConfig = serde_yaml::from_str("auth:\n  enabled: true\n").unwrap();
        assert!(admin.auth_section_present);
        assert!(admin.auth.enabled);

        // Present but null still counts as an explicit section.
        let admin: AdminConfig = serde_yaml::from_str("auth:\n").unwrap();
        assert!(admin.auth_section_present);
        assert_eq!(admin.auth, AdminAuthConfig::default());
    }

    #[test]
    fn test_admin_auth_section_absent_when_key_missing() {
        let admin: AdminConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert!(!admin.auth_section_present);
        assert_eq!(admin.auth, AdminAuthConfig::default());

        // Whole section absent.
        let admin: AdminConfig = serde_yaml::from_str("{}").unwrap();
        assert!(!admin.auth_section_present);

        // Programmatic construction is never marked present.
        let admin = AdminConfig::default();
        assert!(!admin.auth_section_present);
    }

    #[test]
    fn test_admin_security_mode_parses_all_kebab_case_variants() {
        for (yaml_value, expected) in [
            ("authenticated", AdminSecurityMode::Authenticated),
            ("loopback-open", AdminSecurityMode::LoopbackOpen),
            ("open-warned-legacy", AdminSecurityMode::OpenWarnedLegacy),
            ("open-opt-in", AdminSecurityMode::OpenOptIn),
        ] {
            let admin: AdminConfig =
                serde_yaml::from_str(&format!("security_mode: {yaml_value}\n")).unwrap();
            assert_eq!(admin.security_mode, Some(expected));

            // Round-trip through serialization preserves the kebab-case tag.
            let serialized = serde_yaml::to_string(&admin).unwrap();
            assert!(serialized.contains(yaml_value));
        }
    }

    #[test]
    fn test_admin_config_defaults_are_legacy() {
        let admin = AdminConfig::default();
        assert_eq!(admin.security_mode, None);
        assert!(!admin.auth_section_present);

        let parsed: AdminConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(parsed.security_mode, None);
        assert!(!parsed.auth_section_present);
    }

    #[test]
    fn test_admin_allow_unauthenticated_non_loopback_defaults_and_parses() {
        // Absent section/field → false.
        let admin: AdminConfig = serde_yaml::from_str("{}").unwrap();
        assert!(!admin.auth.allow_unauthenticated_non_loopback);

        // Explicit true parses.
        let admin: AdminConfig =
            serde_yaml::from_str("auth:\n  allow_unauthenticated_non_loopback: true\n").unwrap();
        assert!(admin.auth.allow_unauthenticated_non_loopback);
        assert!(admin.auth_section_present);
    }
}

#[cfg(test)]
mod retry_config_tests {
    use super::*;

    // retry-failover-core-overhaul, Task 6: upstream Retry-After wait config.
    // **Validates: Requirements 3.5, 3.7, 3.8**

    #[test]
    fn test_retry_config_absent_field_defaults_to_zero() {
        // Old config YAML without the new key keeps today's behavior (0 =
        // wait disabled) — backward compatibility on upgrade (Req 3.5/3.8).
        let yaml = r#"
max_retries_per_provider: 2
backoff_sequence_seconds: [1, 2]
jitter_enabled: false
jitter_ratio: 0.1
"#;
        let cfg: RetryConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(cfg.upstream_retry_after_max_wait_ms, 0);

        // Empty section and Default agree.
        let cfg: RetryConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(cfg, RetryConfig::default());
        assert_eq!(cfg.upstream_retry_after_max_wait_ms, 0);
    }

    #[test]
    fn test_retry_config_upstream_retry_after_max_wait_ms_round_trips() {
        let cfg: RetryConfig =
            serde_yaml::from_str("upstream_retry_after_max_wait_ms: 15000\n").unwrap();
        assert_eq!(cfg.upstream_retry_after_max_wait_ms, 15000);

        let serialized = serde_yaml::to_string(&cfg).unwrap();
        let round_tripped: RetryConfig = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(round_tripped, cfg);
        assert_eq!(round_tripped.upstream_retry_after_max_wait_ms, 15000);
    }
}

#[cfg(test)]
mod usage_anomaly_alerts_config_tests {
    use super::*;

    // usage-anomaly-alerts, Task 4: UsageAnomalyAlertsConfig section
    // + BudgetEventType::UsageAnomaly wire name.
    // **Validates: Requirements 5.1, 5.2, 3.2**

    #[test]
    fn usage_anomaly_alerts_config_round_trips_both_states() {
        for enabled in [true, false] {
            let section = UsageAnomalyAlertsConfig { enabled };
            let serialized = serde_yaml::to_string(&section).unwrap();
            assert_eq!(serialized, format!("enabled: {enabled}\n"));
            let reparsed: UsageAnomalyAlertsConfig =
                serde_yaml::from_str(&serialized).unwrap();
            assert_eq!(reparsed, section);
        }
    }

    #[test]
    fn usage_anomaly_alerts_absent_section_defaults_enabled() {
        // Absent section (whole Config without `usage_anomaly_alerts`)
        // and empty section both apply the default: enabled.
        assert!(UsageAnomalyAlertsConfig::default().enabled);
        let empty: UsageAnomalyAlertsConfig = serde_yaml::from_str("{}").unwrap();
        assert!(empty.enabled);
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers: []
model_groups: []
"#;
        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert!(config.usage_anomaly_alerts.enabled);
    }

    #[test]
    fn usage_anomaly_alerts_unknown_key_rejected_naming_the_field() {
        let yaml = "enabled: true\nanabled: false\n";
        let error = serde_yaml::from_str::<UsageAnomalyAlertsConfig>(yaml)
            .expect_err("unknown key must be rejected");
        assert!(
            error.to_string().contains("anabled"),
            "error should name the unknown field: {error}"
        );
    }

#[test]
fn usage_anomaly_event_type_serializes_to_wire_name() {
    // The wire name receivers match on, round-tripped through the
    // serde rename (Req 3.2); default-on rides the unset filter.
    assert_eq!(
        serde_json::to_string(&BudgetEventType::UsageAnomaly).unwrap(),
        "\"usage.anomaly\""
    );
    let yaml = r#"
endpoints:
- url: "https://hooks.example.com/alerts"
  events: ["usage.anomaly"]
- url: "https://hooks.example.com/all"
"#;
    let webhooks: WebhooksConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(
        webhooks.endpoints[0].events,
        Some(vec![BudgetEventType::UsageAnomaly])
    );
    assert_eq!(webhooks.endpoints[1].events, None);
}
}

#[cfg(test)]
mod config_history_config_tests {
    use super::*;

    // config-change-safety-net, Task 3: ConfigHistoryConfig section.
    // **Validates: Requirements 7.1, 7.2, 2.6**

    #[test]
    fn config_history_defaults_to_50_and_enabled() {
        let default = ConfigHistoryConfig::default();
        assert_eq!(default.max_snapshots, 50);
        let empty: ConfigHistoryConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(empty.max_snapshots, 50);
    }

    #[test]
    fn config_history_absent_section_defaults_through_real_load() {
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers: []
model_groups: []
"#;
        let config: Config = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.config_history.max_snapshots, 50);
    }

    #[test]
    fn config_history_section_round_trips() {
        let section = ConfigHistoryConfig { max_snapshots: 7 };
        let serialized = serde_yaml::to_string(&section).unwrap();
        assert_eq!(serialized, "max_snapshots: 7\n");
        let reparsed: ConfigHistoryConfig = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(reparsed, section);
    }

    #[test]
    fn config_history_unknown_key_rejected_naming_the_field() {
        let yaml = "max_snapshots: 10\nmx_snapshots: 20\n";
        let error = serde_yaml::from_str::<ConfigHistoryConfig>(yaml)
            .expect_err("unknown key must be rejected");
        assert!(
            error.to_string().contains("mx_snapshots"),
            "error should name the unknown field: {error}"
        );
    }
}

#[cfg(test)]
mod updates_config_tests {
    use super::*;

    const BASE_YAML: &str = "\
server: { host: '127.0.0.1', port: 8080 }
providers: []
model_groups: []
";

    #[test]
    fn updates_config_defaults_to_enabled_and_round_trips_disabled() {
        let config: Config = serde_yaml::from_str(BASE_YAML).unwrap();
        assert!(config.updates.enabled);

        let config: Config = serde_yaml::from_str(&format!("{BASE_YAML}updates: {{}}\n")).unwrap();
        assert!(config.updates.enabled);

        let yaml = format!("{BASE_YAML}updates: {{ enabled: false }}\n");
        let config: Config = serde_yaml::from_str(&yaml).unwrap();
        assert!(!config.updates.enabled);

        let serialized = serde_yaml::to_string(&config).unwrap();
        let reparsed: Config = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(reparsed.updates, config.updates);
    }

    #[test]
    fn updates_config_rejects_unknown_settings() {
        let yaml = format!("{BASE_YAML}updates: {{ check_interval: 60 }}\n");
        let error = serde_yaml::from_str::<Config>(&yaml).unwrap_err();
        assert!(error.to_string().contains("unknown field `check_interval`"));
    }
}

// Feature: fail-closed-zdr-enforcement, Task 1: provider ZDR attestation flag
#[cfg(test)]
mod zero_data_retention_config_tests {
    use super::*;

    #[test]
    fn zero_data_retention_defaults_to_false_when_absent() {
        let yaml = r#"
name: "zdr-less"
type: "openai"
api_key_env: "OPENAI_API_KEY"
"#;
        let provider: Provider = serde_yaml::from_str(yaml).unwrap();
        assert!(!provider.zero_data_retention);
    }

    #[test]
    fn zero_data_retention_true_round_trips() {
        let yaml = r#"
name: "zdr-provider"
type: "openai"
zero_data_retention: true
"#;
        let provider: Provider = serde_yaml::from_str(yaml).unwrap();
        assert!(provider.zero_data_retention);

        let serialized = serde_yaml::to_string(&provider).unwrap();
        assert!(serialized.contains("zero_data_retention: true"));
        let deserialized: Provider = serde_yaml::from_str(&serialized).unwrap();
        assert_eq!(deserialized, provider);
        assert!(deserialized.zero_data_retention);

        let json = serde_json::to_string(&provider).unwrap();
        let deserialized: Provider = serde_json::from_str(&json).unwrap();
        assert_eq!(deserialized, provider);
        assert!(deserialized.zero_data_retention);
    }
}


#[cfg(test)]
mod admin_oidc_config_tests {
    use super::*;

    // admin-sso-rbac-mfa, Task 1: AdminOidcConfig + store_path/require_mfa
    // schema additions and their static validation rules.
    // **Validates: Requirements 1.1, 4.1, 4.3, 5.2, 5.5**

    const BASE_YAML: &str = "server: { host: '127.0.0.1', port: 8080 }\nproviders:\n- name: 'test'\n  type: 'openai'\n  base_url: 'https://api.openai.com/v1'\nmodel_groups: []\n";

    fn base_config() -> Config {
    serde_yaml::from_str(BASE_YAML).expect("base config must parse")
    }

    #[test]
    fn oidc_absent_section_parses_to_defaults() {
    // No `admin.auth.oidc` key at all → disabled SSO with defaults, and the
    // auth section itself keeps its pre-existing defaults.
    let config = base_config();
    assert_eq!(config.admin.auth.oidc, AdminOidcConfig::default());
    assert!(!config.admin.auth.oidc.enabled);
    assert!(config.admin.auth.oidc.issuer.is_none());
    assert!(config.admin.auth.oidc.client_id.is_none());
    assert!(config.admin.auth.oidc.client_secret_env.is_none());
    assert!(config.admin.auth.oidc.authorization_endpoint.is_none());
    assert!(config.admin.auth.oidc.token_endpoint.is_none());
    assert!(config.admin.auth.oidc.jwks_endpoint.is_none());
    assert!(config.admin.auth.oidc.allowed_domains.is_empty());
    assert!(!config.admin.auth.oidc.allow_basic_fallback);
    assert_eq!(config.admin.auth.store_path, None);
    assert!(!config.admin.auth.require_mfa);

    // Empty section and explicit null both equal the default.
    let empty: AdminOidcConfig = serde_yaml::from_str("{}").unwrap();
    assert_eq!(empty, AdminOidcConfig::default());
    let config: Config =
    serde_yaml::from_str(&format!("{BASE_YAML}admin:\n auth:\n oidc:\n")).unwrap();
    assert_eq!(config.admin.auth.oidc, AdminOidcConfig::default());
    }

    #[test]
    fn oidc_section_parses_full_shape_and_round_trips() {
    let yaml = format!(
     "{BASE_YAML}admin:\n  auth:\n    enabled: false\n    store_path: './admin-auth.db'\n    require_mfa: true\n    oidc:\n      enabled: true\n      issuer: 'https://idp.example.com'\n      client_id: 'obey-gateway'\n      client_secret_env: 'OIDC_CLIENT_SECRET'\n      authorization_endpoint: 'https://idp.example.com/authorize'\n      token_endpoint: 'https://idp.example.com/token'\n      jwks_endpoint: 'https://idp.example.com/.well-known/jwks.json'\n      allowed_domains: ['example.com']\n      allow_basic_fallback: true\n"
    );
    let mut config: Config = serde_yaml::from_str(&yaml).unwrap();
    config.server.public_url = Some("https://gateway.example.com".to_string());
    let oidc = &config.admin.auth.oidc;
    assert!(oidc.enabled);
    assert_eq!(oidc.issuer.as_deref(), Some("https://idp.example.com"));
    assert_eq!(oidc.client_id.as_deref(), Some("obey-gateway"));
    assert_eq!(oidc.client_secret_env.as_deref(), Some("OIDC_CLIENT_SECRET"));
    assert_eq!(
    oidc.authorization_endpoint.as_deref(),
    Some("https://idp.example.com/authorize")
    );
    assert_eq!(
    oidc.token_endpoint.as_deref(),
    Some("https://idp.example.com/token")
    );
    assert_eq!(
    oidc.jwks_endpoint.as_deref(),
    Some("https://idp.example.com/.well-known/jwks.json")
    );
    assert_eq!(oidc.allowed_domains, vec!["example.com".to_string()]);
    assert!(oidc.allow_basic_fallback);
    assert_eq!(
    config.admin.auth.store_path.as_deref(),
    Some("./admin-auth.db")
    );
    assert!(config.admin.auth.require_mfa);

    // Serialization round-trip preserves every field.
    let serialized = serde_yaml::to_string(&config).unwrap();
    let reparsed: Config = serde_yaml::from_str(&serialized).unwrap();
    assert_eq!(reparsed.admin.auth, config.admin.auth);
    assert_eq!(reparsed.server.public_url, config.server.public_url);
    }

    #[test]
    fn oidc_enabled_without_required_fields_is_rejected_naming_each_field() {
    let yaml = format!(
     "{BASE_YAML}admin:\n  auth:\n    oidc:\n      enabled: true\n      issuer: 'https://idp.example.com'\n      client_id: 'obey-gateway'\n"
    );
    let mut config: Config = serde_yaml::from_str(&yaml).unwrap();
    config.server.public_url = Some("https://gateway.example.com".to_string());
    let errors = config.validate().expect_err("enabled SSO without client_secret_env must fail");
    let messages: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    assert!(
    messages.iter().any(|m| m.contains("client_secret_env")),
    "error must name the missing field: {messages:?}"
    );
    assert!(
    !messages.iter().any(|m| m.contains("issuer")),
    "issuer is set and must not be reported: {messages:?}"
    );
    assert!(
    !messages.iter().any(|m| m.contains("client_id")),
    "client_id is set and must not be reported: {messages:?}"
    );

     // All three missing at once: each field is named.
     let yaml = format!(
     "{BASE_YAML}admin:\n  auth:\n    oidc:\n      enabled: true\n"
     );
     let mut config: Config = serde_yaml::from_str(&yaml).unwrap();
     config.server.public_url = Some("https://gateway.example.com".to_string());
     let errors = config.validate().expect_err("enabled SSO without any field must fail");
    let messages: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    for field in ["issuer", "client_id", "client_secret_env"] {
    assert!(
    messages.iter().any(|m| m.contains(field)),
    "error must name {field}: {messages:?}"
    );
    }
    }

    #[test]
    fn oidc_enabled_without_public_url_is_rejected_naming_it() {
    let yaml = format!(
     "{BASE_YAML}admin:\n  auth:\n    oidc:\n      enabled: true\n      issuer: 'https://idp.example.com'\n      client_id: 'obey-gateway'\n      client_secret_env: 'OIDC_CLIENT_SECRET'\n"
    );
    let config: Config = serde_yaml::from_str(&yaml).unwrap();
    let errors = config
    .validate()
    .expect_err("enabled SSO without server.public_url must fail");
    let messages: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    assert!(
    messages
    .iter()
    .any(|m| m.contains("server.public_url")),
    "error must name server.public_url: {messages:?}"
    );
    }

    #[test]
    fn oidc_disabled_config_stays_valid_without_required_fields() {
    // SSO off: no field requirements apply, and no public_url is needed.
    let yaml = format!(
     "{BASE_YAML}admin:\n  auth:\n    oidc:\n      enabled: false\n      allowed_domains: ['example.com']\n    require_mfa: false\n"
    );
    let config: Config = serde_yaml::from_str(&yaml).unwrap();
    assert!(config.validate().is_ok());
}
}

// Feature: served-model-attestation, Task 1.2: attestation config section.
#[cfg(test)]
mod model_attestation_config_tests {
    use super::*;

    const BASE_YAML: &str = "\
server: { host: '127.0.0.1', port: 8080 }
providers: []
model_groups: []
";

    #[test]
    fn model_attestation_defaults_to_log_when_absent() {
        let config: Config = serde_yaml::from_str(BASE_YAML).unwrap();
        assert_eq!(config.attestation_policy(), AttestationPolicy::Log);
        assert!(config.model_attestation.is_none());
    }

    #[test]
    fn model_attestation_block_policy_parses() {
        let yaml = format!("{BASE_YAML}model_attestation:\n  policy: block\n");
        let config: Config = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(config.attestation_policy(), AttestationPolicy::Block);
        assert_eq!(
            config.model_attestation.map(|section| section.policy),
            Some(AttestationPolicy::Block)
        );
    }

    #[test]
    fn model_attestation_bogus_policy_fails_config_load() {
        let yaml = format!("{BASE_YAML}model_attestation:\n  policy: bogus\n");
        let error = serde_yaml::from_str::<Config>(&yaml)
            .expect_err("unknown policy must be rejected");
        assert!(
            error.to_string().contains("policy"),
            "error should name the policy field: {error}"
        );
    }
}
