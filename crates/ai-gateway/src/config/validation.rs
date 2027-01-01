use super::*;
use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

use crate::guardrail::GuardrailConfig;
use crate::memory::MemoryConfigError;
use crate::oauth::free_tier::presets::{AuthKind, FreeTierPreset};
use crate::prompt_library::config::PromptLibraryConfigError;
use crate::secrets;
use crate::smart_routing::config::MAX_CONTEXT_WINDOW_TOKENS;
use crate::structured_output::config::StructuredOutputConfigError;

const DEFAULT_CONFIG_TEMPLATE: &str = include_str!("../../config.example.yaml");

const DEFAULT_TEMPLATE_HOST_LINE: &str = "  host: \"0.0.0.0\"";

/// Upper bound for `tray.splash_duration_ms` (admin-panel-parity-remediation
/// Req 25.6; F-50): a huge value would stall first-launch boot.
pub const MAX_SPLASH_DURATION_MS: u64 = 30_000;

/// Route identifiers the gateway actually emits in `BindingSelector`s, i.e.
/// the exact strings `bindings.routes` entries must use to match. Verified
/// against the handlers' selector constructions (chat, messages, gemini,
/// responses, completions).
pub const KNOWN_GUARDRAIL_ROUTES: &[&str] = &[
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
    "/v1beta/models/{model}:generateContent",
    "/v1beta/models/{model}:streamGenerateContent",
];

#[derive(Debug, thiserror::Error)]
#[allow(dead_code)]
pub enum ValidationError {
#[error("Missing required field: {0}")]
MissingField(String),

#[error("{0}")]
Raw(String),

#[error("Invalid value for field '{field}': {value}. Expected: {expected}")]
InvalidValue {
field: String,
value: String,
expected: String,
},

    #[error("Port number must be in range 1-65535, got: {0}")]
    InvalidPort(u16),

    #[error("Timeout value must be positive, got: {0}")]
    InvalidTimeout(u64),

    #[error("At least one provider must be configured")]
    NoProviders,

    #[error("Model group '{0}' must contain at least one model")]
    EmptyModelGroup(String),

    #[error("Model in group '{group}' is missing provider field")]
    MissingProviderField { group: String },

    #[error("Model in group '{group}' is missing model identifier field")]
    MissingModelField { group: String },

    #[error("Environment variable '{0}' is not set")]
    MissingEnvVar(String),

    #[error("Bedrock provider '{0}' requires a region to be configured")]
    MissingBedrockRegion(String),

    #[error(
        "Codex field '{field}' is only valid on oauth+openai providers (provider: '{provider}')"
    )]
    InvalidCodexField { provider: String, field: String },

    // --- Guardrail pipeline validation (Req 1.1, 1.2, 1.9, 1.10, 6.3, 6.6, 7.6, 5.1) ---
    #[error("Guardrail pipeline name must be non-empty")]
    GuardrailEmptyPipelineName,

    #[error("Duplicate guardrail pipeline name: '{0}'")]
    GuardrailDuplicatePipeline(String),

    #[error("Guardrail pipeline '{0}' must contain at least one stage")]
    GuardrailEmptyPipeline(String),

    #[error("Duplicate guardrail provider name: '{0}'")]
    GuardrailDuplicateProvider(String),

    #[error("Guardrail pipeline '{pipeline}' stage {stage_index} references undeclared provider '{provider}'")]
    GuardrailUndeclaredProvider {
        pipeline: String,
        stage_index: usize,
        provider: String,
    },

    #[error("Guardrail binding target '{target}' references undefined pipeline '{pipeline}'")]
    GuardrailUndefinedBindingPipeline { target: String, pipeline: String },

    #[error("Guardrail global_default_pipeline references undefined pipeline '{0}'")]
    GuardrailUndefinedGlobalDefault(String),

    #[error("Guardrail provider '{provider}' (presidio) requires at least one entity type")]
    GuardrailPresidioNoEntities { provider: String },

    #[error("Guardrail provider '{provider}' field '{field}' must be within {min}..={max}, got: {value}")]
    GuardrailThresholdOutOfRange {
        provider: String,
        field: String,
        value: f32,
        min: f32,
        max: f32,
    },

    #[error("Guardrail provider '{provider}' (regex) declares {count} patterns, exceeding the maximum of {max}")]
    GuardrailTooManyPatterns {
        provider: String,
        count: usize,
        max: usize,
    },

    #[error("Guardrail pipeline '{pipeline_name}' stage {stage_index} uses action '{action}' which is invalid for phase '{phase}'")]
    GuardrailInvalidPhaseAction {
        pipeline_name: String,
        stage_index: usize,
        phase: String,
        action: String,
    },

    #[error("Guardrail provider '{provider}' unicode_stego field '{field}' must be within {min}..={max}, got: {value}")]
    GuardrailStegoThresholdOutOfRange {
        provider: String,
        field: String,
        value: u32,
        min: u32,
        max: u32,
    },

#[error("Guardrail pipeline '{pipeline_name}' refusal_phrase_list entry {index} is invalid: {reason} (pattern: '{pattern}')")]
GuardrailInvalidRefusalPhrase {
pipeline_name: String,
index: usize,
pattern: String,
reason: String,
},

#[error(
"Guardrail provider '{provider}' timeout_seconds must be within {min}..={max}, got: {value}"
)]
GuardrailTimeoutOutOfRange {
provider: String,
value: u64,
min: u64,
max: u64,
},

#[error(
"Guardrails max_reinjection_entries must be within {min}..={max}, got: {value}"
)]
GuardrailReinjectionEntriesOutOfRange { value: usize, min: usize, max: usize },

#[error(
"Guardrail binding target '{target}' ({kind}) does not match any configured {kind}. \
The binding will never apply; fix the identifier or remove the binding"
)]
GuardrailUnknownBindingTarget { target: String, kind: String },

#[error(
"Guardrail virtual-key binding '{target}' can only take effect when virtual-key \
enforcement is 'optional' or 'required' (current mode: 'disabled'); requests without an \
authenticated virtual key resolve no key-scoped bindings"
)]
GuardrailVirtualKeyBindingIneffective { target: String, mode: String },

#[error(
"Guardrail provider '{provider}' sets unicode_stego thresholds at the provider top \
level; they must be nested under a 'unicode_stego:' block, otherwise they are silently \\
ignored"
)]
GuardrailStegoSettingsNotNested { provider: String },

#[error(
"Guardrail failover_on_refusal binding '{identifier}' is ambiguous: the same identifier \
appears in multiple binding categories ({categories}), so the legacy shared map cannot \
resolve it deterministically. Move the binding into the category-specific map \
(failover_on_refusal_virtual_keys / failover_on_refusal_model_groups / failover_on_refusal_routes)"
)]
GuardrailAmbiguousFailoverBinding {
identifier: String,
categories: String,
},

    // --- CORS validation (black-october-security-hardening, Req 4.2) ---
    #[error(
        "Invalid CORS configuration: wildcard origin '*' combined with Authorization-header \
         access. {reason}. Fix: replace '*' in cors.allowed_origins with the explicit list of \
         trusted origins (e.g. ['http://localhost:3000']); wildcard CORS that lets any website \
         send Authorization headers enables browser-based cross-origin attacks (the OpenCode \
         localhost-attack class) where a malicious page on a LAN client reads gateway responses"
    )]
    CorsWildcardWithCredentials { reason: String },

    // --- Admin SSO validation (admin-sso-rbac-mfa, Req 1.1/4.1/4.3) ---
    #[error(
        "admin.auth.oidc.enabled is true but admin.auth.oidc.{0} is not set. \
         Fix: set admin.auth.oidc.{0} (or set admin.auth.oidc.enabled: false to disable SSO)"
    )]
    AdminOidcMissingField(&'static str),

    #[error(
        "admin.auth.oidc.enabled is true but server.public_url is not set. The OIDC \
         redirect URL is derived from server.public_url + the admin path, so SSO \
         cannot form a login redirect without it. Fix: set server.public_url to the \
         externally reachable gateway base URL (e.g. \"https://gateway.example.com\")"
    )]
    AdminOidcMissingPublicUrl,
            }

pub type ValidationResult<T> = Result<T, Vec<ValidationError>>;

const ACCEPTED_EFFORT_VOCABULARY_NOTE: &str =
    "a non-empty list of efforts from: none, minimal, low, medium, high, xhigh, max";

/// Save-time validation warning hook for `github-copilot` providers
/// (Req 5.3, github-copilot-oauth-provider spec): warn — never block —
/// when an explicit `models` list contains identifiers absent from the
/// fetched Copilot model catalog. Full catalog wiring lands in a later
/// task; the catalog component calls this helper with the fetched
/// catalog identifiers. Returns the unknown identifiers (those not in
/// `catalog_models`), preserving the provider's order.
#[allow(dead_code)]
pub fn unknown_copilot_models<'a>(
    provider_models: &[String],
    catalog_models: &[&'a str],
) -> Vec<String> {
    let catalog: std::collections::HashSet<&str> =
        catalog_models.iter().copied().collect();
    provider_models
        .iter()
        .filter(|model| !catalog.contains(model.as_str()))
        .cloned()
        .collect()
            }

/// Parses a `deprecation_date` config value (model-deprecation-alerts,
/// Req 2.2): an ISO 8601 calendar date (`YYYY-MM-DD`) or a full ISO 8601
/// datetime (RFC 3339). `None` = unparseable.
pub(crate) fn parse_deprecation_date(value: &str) -> Option<chrono::NaiveDate> {
    if let Ok(date) = chrono::NaiveDate::parse_from_str(value, "%Y-%m-%d") {
        return Some(date);
    }
    chrono::DateTime::parse_from_rfc3339(value)
        .ok()
        .map(|datetime| datetime.date_naive())
            }

/// Returns the offending credential channel when wildcard CORS origins are
/// combined with Authorization-header exposure (black-october-security-
/// hardening, Req 4.2). `None` when the combination is safe.
fn cors_wildcard_credentials_reason(cors: &CorsConfig) -> Option<String> {
    if !cors.enabled || !cors.allowed_origins.iter().any(|o| o == "*") {
        return None;
    }
    if cors
        .allowed_headers
        .iter()
        .any(|h| h.eq_ignore_ascii_case("authorization") || h == "*")
    {
        Some(
            "cors.allowed_headers includes 'Authorization' (or the wildcard \
            '*', which covers it) while cors.allowed_origins includes '*'"
                .to_string(),
        )
    } else if cors.allow_credentials {
        Some(
            "cors.allow_credentials is true while cors.allowed_origins \
             includes '*'"
                .to_string(),
        )
    } else {
        None
    }
            }

/// Whether a literal-IP webhook host falls into a forbidden private
/// address class (loopback, link-local incl. cloud metadata, CGNAT,
/// unique-local, multicast, broadcast, unspecified, RFC1918, and the
/// v6 mapped/NAT64 forms). Reuses the delivery-time classifier from
/// the outbound-fetch SSRF guard (black-october-security-hardening,
/// Component 3) so save-time and delivery-time rules can never drift;
/// hostname (non-literal) hosts return `false` here — they are
/// resolved and re-checked per delivery attempt instead (validation
/// never performs DNS).
fn webhook_host_is_private_address(host: &str) -> bool {
    let trimmed = host
        .trim_start_matches('[')
        .trim_end_matches(']');
    match trimmed.parse::<std::net::IpAddr>() {
        Ok(ip) => {
            crate::security::outbound_fetch::forbidden_ip_reason(ip).is_some()
        }
        Err(_) => false,
    }
            }

/// Wire names accepted for `Provider::free_tier_preset`
/// (oauth-free-tier-stacking). Kept in sync with
/// [`FreeTierPreset::from_wire`].
const FREE_TIER_PRESET_WIRE_NAMES: &str =
"kilo, orca-router, cloudflare-workers-ai, bazaarlink, kado";

/// Whether a Cloudflare Workers AI `base_url` matches the account-scoped
/// shape `https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1`
/// exactly (one non-empty account-id path segment, no query, fragment, or
/// trailing junk). Checked with plain string checks — no new deps.
pub(crate) fn cloudflare_workers_ai_base_url_ok(url: &str) -> bool {
const PREFIX: &str = "https://api.cloudflare.com/client/v4/accounts/";
const SUFFIX: &str = "/ai/v1";

let Some(rest) = url.strip_prefix(PREFIX) else {
return false;
};
let Some(account_id) = rest.strip_suffix(SUFFIX) else {
return false;
};

// Exactly one path segment: non-empty, no further separators or other
// URL syntax that would change the endpoint shape.
!account_id.is_empty()
&& !account_id.contains('/')
&& !account_id.contains('?')
&& !account_id.contains('#')
}

/// Whether a decision-provider base URL's transport satisfies the same
/// rule `SystemOneClient::new` enforces (smart_routing/systemone/
/// client.rs): HTTPS always; HTTP only on a loopback/private/localhost
/// host (the documented self-hosted exception — credentials never
/// leave the machine/network); every other scheme is rejected.
/// Decisions-api spec, Req 2.1.
fn decision_base_url_transport_ok(url: &reqwest::Url) -> bool {
    match url.scheme() {
        "https" => true,
        "http" => {
            let Some(host) = url.host_str() else {
                return false;
            };
            let host = host.trim_start_matches('[').trim_end_matches(']');
            if host.eq_ignore_ascii_case("localhost") {
                return true;
            }
            match host.parse::<std::net::IpAddr>() {
                Ok(std::net::IpAddr::V4(ip)) => ip.is_loopback() || ip.is_private(),
                Ok(std::net::IpAddr::V6(ip)) => ip.is_loopback(),
                Err(_) => false,
            }
        }
        _ => false,
    }
            }

/// Resolve configuration file path using priority order:
/// 1. --config CLI flag
/// 2. CONFIG_PATH environment variable
/// 3. ./config.yaml
/// 4. %APPDATA%/ai-gateway/config.yaml (Windows only)
pub fn resolve_config_path(cli_path: Option<PathBuf>) -> PathBuf {
    // Priority 1: CLI flag
    if let Some(path) = cli_path {
        return path;
    }

    // Priority 2: CONFIG_PATH env var
    if let Ok(path) = env::var("CONFIG_PATH") {
        return PathBuf::from(path);
    }

    // Priority 3: ./config.yaml
    let local_path = PathBuf::from("./config.yaml");
    if local_path.exists() {
        return local_path;
    }

    // Priority 4: %APPDATA%/ai-gateway/config.yaml (Windows)
    #[cfg(target_os = "windows")]
    {
        if let Ok(appdata) = env::var("APPDATA") {
            let appdata_path = PathBuf::from(appdata)
                .join("ai-gateway")
                .join("config.yaml");
            if appdata_path.exists() {
                return appdata_path;
            }
        }
    }

    // Default fallback
    local_path
            }

/// Validate `secrets.master_key.kms` (master-key-kms-rotation, Req 4.1,
/// 4.3). Pure helper: `kms_compiled` is passed in so the compiled-out
/// message path is unit-testable even though KMS is always compiled in
/// this build.
fn validate_master_key_kms(kms: &KmsConfig, kms_compiled: bool) -> Result<(), ValidationError> {
    if !kms.enabled {
        return Ok(());
    }

    if !kms_compiled {
        return Err(ValidationError::InvalidValue {
            field: "secrets.master_key.kms.enabled".to_string(),
            value: "true".to_string(),
            expected: "KMS support not compiled in".to_string(),
        });
    }

    if kms.key_id.trim().is_empty() {
        return Err(ValidationError::InvalidValue {
            field: "secrets.master_key.kms.key_id".to_string(),
            value: kms.key_id.clone(),
            expected: "secrets.master_key.kms.key_id is required when secrets.master_key.kms.enabled is true"
                .to_string(),
        });
    }

    Ok(())
}

/// Validate `secrets.master_key.retention_days` (master-key-kms-rotation,
/// Req 3.1): 0 would retire-and-prune a version in the same rotation
/// (destroying the decrypt fallback for any blob the re-encrypt missed),
/// and anything beyond 10 years defeats the key-hygiene point of
/// rotation.
const MAX_RETENTION_DAYS: u32 = 3650;

fn validate_master_key_retention_days(retention_days: u32) -> Result<(), ValidationError> {
    if retention_days == 0 || retention_days > MAX_RETENTION_DAYS {
        return Err(ValidationError::InvalidValue {
            field: "secrets.master_key.retention_days".to_string(),
            value: retention_days.to_string(),
            expected: format!(
                "secrets.master_key.retention_days must be between 1 and {MAX_RETENTION_DAYS} days"
            ),
        });
    }
    Ok(())
}

impl Config {
    pub fn validate(&self) -> ValidationResult<()> {
        let mut errors = Vec::new();

        // Validate port range (21.9)
        if self.server.port == 0 {
            errors.push(ValidationError::InvalidPort(self.server.port));
        }

        // Validate timeout values (21.10)
        if self.server.request_timeout_seconds == 0 {
            errors.push(ValidationError::InvalidTimeout(
                self.server.request_timeout_seconds,
            ));
        }

        // Validate compression configuration before it reaches the live request path.
        if let Err(compression_errors) = self.compression.validate() {
            errors.extend(compression_errors.into_iter().map(|error| {
                ValidationError::InvalidValue {
                    field: error.field,
                    value: error.message,
                    expected: "a valid token compression configuration".to_string(),
                }
            }));
        }

        // Validate loop detection before the configuration reaches runtime state.
        if let Err(loop_errors) = self.loop_detection.validate() {
            errors.extend(
                loop_errors
                    .into_iter()
                    .map(|error| ValidationError::InvalidValue {
                        field: "loop_detection".to_string(),
                        value: error.to_string(),
                        expected: "a valid loop detection configuration".to_string(),
                    }),
            );
        }

        // Validate master-key rotation settings (master-key-kms-rotation,
        // Req 3.1, 4.1, 4.3): enabling KMS requires a non-blank key
        // reference and is rejected outright when KMS support is compiled
        // out of this build.
        if let Err(error) =
            validate_master_key_kms(&self.secrets.master_key.kms, KMS_SUPPORT_COMPILED)
        {
            errors.push(error);
        }
        if let Err(error) = validate_master_key_retention_days(self.secrets.master_key.retention_days)
        {
            errors.push(error);
        }

        // Validate CORS (black-october-security-hardening, Req 4.2): wildcard
        // origins must not be combined with Authorization-header exposure
        // (allowed_headers) or credentialed access.
        if let Some(reason) = cors_wildcard_credentials_reason(&self.cors) {
            errors.push(ValidationError::CorsWildcardWithCredentials { reason });
        }

        // Validate webhook endpoints (budget-alerts-unified-webhooks,
        // Req 3.1-3.3): URLs must parse, https-only unless the host is an
        // exact-match entry in allowed_private_hosts, event filters
        // restricted to the known budget event types (enforced at
        // deserialization; the enum admits no other values).
        for (index, endpoint) in self.webhooks.endpoints.iter().enumerate() {
            let field_path = format!("webhooks.endpoints[{index}].url");
            match reqwest::Url::parse(&endpoint.url) {
                Ok(url) => {
                    let host = url.host_str().unwrap_or_default();
                    let scheme = url.scheme();
                    // Case-insensitive to match delivery-time semantics
                    // (outbound_fetch::host_in_private_allowlist).
                    let allowlisted = self
                        .webhooks
                        .allowed_private_hosts
                        .iter()
                        .any(|allowed| allowed.eq_ignore_ascii_case(host));
                    if scheme != "https" && !(scheme == "http" && allowlisted) {
                        errors.push(ValidationError::InvalidValue {
                            field: field_path.clone(),
                            value: endpoint.url.clone(),
                            expected: "an https URL (http is allowed only for hosts listed in webhooks.allowed_private_hosts)"
                                .to_string(),
                        });
                    }
                    // Private-address defense at save time: literal-IP hosts
                    // (v4 and bracketed v6) are checked against the same
                    // forbidden classes the delivery-time SSRF guard uses —
                    // https://127.0.0.1/... or https://[::1]/... must not
                    // pass config validation unless the host is allowlisted.
                    // Hostnames that need DNS are NOT resolved here (no
                    // network I/O in validation); delivery-time validation
                    // re-resolves them with fresh DNS per attempt.
                    if !allowlisted && webhook_host_is_private_address(host) {
                        errors.push(ValidationError::InvalidValue {
                            field: field_path,
                            value: endpoint.url.clone(),
                            expected: "a webhook URL whose host is not a loopback, link-local, CGNAT, unique-local, multicast, broadcast, unspecified, or RFC1918 private address (allowlist it in webhooks.allowed_private_hosts to override)".to_string(),
                        });
                    }
                }
Err(_) => {
            errors.push(ValidationError::InvalidValue {
field: field_path,
value: endpoint.url.clone(),
expected: "a valid URL".to_string(),
            });
            }
            }
            }

// Validate the virtual-key store path (virtual-keys-enterprise-readiness
// Req 4.2): the path must be non-blank. A *change* to a non-default path
// is NOT a validation error — it is applied to the config but reported as
// restart-required by the admin save/reload/restore status surface,
// because the active key store cannot be hot-swapped (see
// `virtual_keys_database_path_change` below).
if self.virtual_keys.database_path.trim().is_empty() {
            errors.push(ValidationError::InvalidValue {
field: "virtual_keys.database_path".to_string(),
value: self.virtual_keys.database_path.clone(),
expected: "a non-blank path to the virtual-key SQLite database".to_string(),
            });
            }

// Validate OpenTelemetry trace export (opentelemetry-trace-export,
        // Req 1.2, 1.3, 1.5): endpoint required and an http/https URL when
        // enabled; sampling_ratio bounds always; every field validated even
        // when disabled so a broken dormant config is reported.
        if let Err(telemetry_errors) = self.opentelemetry.validate() {
            errors.extend(telemetry_errors.into_iter().map(|error| {
                ValidationError::InvalidValue {
                    field: error.field,
                    value: error.value,
                    expected: error.expected,
                }
            }));
        }

        let configured_provider_names: std::collections::HashSet<&str> = self
            .providers
            .iter()
            .map(|provider| provider.name.as_str())
            .collect();
        let configured_model_group_names: std::collections::HashSet<&str> = self
            .model_groups
            .iter()
            .map(|group| group.name.as_str())
            .collect();

        if let Err(smart_routing_errors) = self.smart_routing.validate() {
            errors.extend(smart_routing_errors.into_iter().map(|error| {
                ValidationError::InvalidValue {
                    field: format!("smart_routing.{}", error.field),
                    value: error.message,
                    expected: "a valid smart routing configuration".to_string(),
                }
            }));
        }

        for group in self.smart_routing.model_group_overrides.keys() {
            if !configured_model_group_names.contains(group.as_str()) {
                errors.push(ValidationError::InvalidValue {
                    field: format!("smart_routing.model_group_overrides.{group}"),
                    value: group.clone(),
                    expected: "the exact name of a configured model group".to_string(),
                });
            }
        }
        for group in self.smart_routing.budget_limits.keys() {
            if !configured_model_group_names.contains(group.as_str()) {
                errors.push(ValidationError::InvalidValue {
                    field: format!("smart_routing.budget_limits.{group}"),
                    value: group.clone(),
                    expected: "the exact name of a configured model group".to_string(),
                });
            }
        }

        if let Some(memory) = &self.memory {
            self.validate_memory_config("memory", memory.validate(), &mut errors);
            self.validate_memory_config(
                "memory",
                memory.validate_with_provider_names(configured_provider_names.iter().copied()),
                &mut errors,
            );

            if let crate::memory::PiiProviderChoice::Invalid(message) =
                crate::memory::select_pii_provider(memory, self.guardrails.as_ref())
            {
                errors.push(ValidationError::InvalidValue {
                    field: "memory.pii_provider".to_string(),
                    value: message,
                    expected: "the name of a presidio, regex or custom_http provider in guardrails.providers"
                        .to_string(),
                });
            }

            let consolidation_group = memory.consolidation_model_group.trim();
            if !consolidation_group.is_empty()
                && !configured_model_group_names.contains(consolidation_group)
            {
                errors.push(ValidationError::InvalidValue {
                    field: "memory.consolidation_model_group".to_string(),
                    value: memory.consolidation_model_group.clone(),
                    expected: "the exact name of a configured model group".to_string(),
                });
            }

            let extract_group = memory.auto_extract_model_group.trim();
            if !extract_group.is_empty() && !configured_model_group_names.contains(extract_group) {
                errors.push(ValidationError::InvalidValue {
                    field: "memory.auto_extract_model_group".to_string(),
                    value: memory.auto_extract_model_group.clone(),
                    expected: "the exact name of a configured model group".to_string(),
                });
            }

            if let Some(qdrant) = &memory.qdrant {
                let embedding_provider = qdrant.embedding_provider.trim();
                if !embedding_provider.is_empty()
                    && !configured_provider_names.contains(embedding_provider)
                {
                    errors.push(ValidationError::InvalidValue {
                        field: "memory.qdrant.embedding_provider".to_string(),
                        value: qdrant.embedding_provider.clone(),
                        expected: "the exact name of a configured provider".to_string(),
                    });
                }
            }
        }

        // Validate the versioned prompt library (prompt-library-versioning,
        // Req 6.1): path type and bounds on load and hot-reload.
        self.validate_prompt_library_config(
            "prompt_library",
            self.prompt_library.validate(),
            &mut errors,
        );

        if let Some(structured_output) = &self.structured_output {
            self.validate_structured_output_config(
                "structured_output",
                structured_output.validate(),
                &mut errors,
            );
            self.warn_for_unknown_structured_output_providers(
                "structured_output",
                &structured_output.passthrough_providers,
                &configured_provider_names,
            );
        }

        self.warn_for_unknown_tool_compression_disabled_providers(&configured_provider_names);

        // Validate at least one provider (21.7)
        if self.providers.is_empty() {
            errors.push(ValidationError::NoProviders);
        }

// Duplicate provider names collide in the router's name-keyed
// client/discovery caches (the first entry would silently win and
// receive the second provider's misrouted, credentialed traffic),
// so uniqueness is enforced for every provider regardless of type.
let mut seen_provider_names = std::collections::HashSet::new();
// R16 (oauth-free-tier-stacking): the SAME free_tier_preset on two
// providers is rejected here too. Every per-preset surface (OAuth
// session/manager, usage tracker, catalog sync, cooldown lookup) is
// keyed by preset, not provider — duplicates would silently share one
// session and tracker while the registry/catalog take only the first.
// First declarer wins the slot; each later duplicate names both.
let mut seen_free_tier_presets: std::collections::HashMap<&str, &str> =
std::collections::HashMap::new();
for provider in &self.providers {
if !seen_provider_names.insert(provider.name.as_str()) {
errors.push(ValidationError::InvalidValue {
field: format!("providers[{}].name", provider.name),
value: provider.name.clone(),
expected: "a unique provider name — duplicate names silently collide in the router's per-name client caches".to_string(),
});
}

if let Some(preset_wire) = provider.free_tier_preset.as_deref() {
if let Some(first_name) = seen_free_tier_presets.insert(preset_wire, provider.name.as_str()) {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.free_tier_preset", provider.name),
value: preset_wire.to_string(),
expected: format!(
"a free_tier_preset no other provider declares — preset '{}' is already stacked by provider '{}' (one provider per preset: OAuth session, usage tracker and catalog are keyed by preset)",
preset_wire, first_name
),
});
}
}
}

        // Validate provider timeouts and env vars
        for provider in &self.providers {
            if let Some(memory) = &provider.memory {
                self.validate_memory_config(
                    &format!("providers.{}.memory", provider.name),
                    memory.validate(),
                    &mut errors,
                );
            }

            if provider.timeout_seconds == 0 {
                errors.push(ValidationError::InvalidTimeout(provider.timeout_seconds));
            }

            if let Some(t) = provider.ttfb_timeout_seconds {
                if t == 0 {
                    errors.push(ValidationError::InvalidTimeout(t));
                }
            }

            if let Some(t) = provider.total_timeout_seconds {
            if t == 0 {
            errors.push(ValidationError::InvalidTimeout(t));
            }
            }

        // routing-failover-remediation, F-33: TTFB must not exceed the
        // effective total timeout — otherwise the gateway would never
        // reach the total-timeout failover path. When the per-provider
        // total is unset it inherits the legacy `timeout_seconds` (when
        // non-default) or the 300s default, so compare against the same
        // model-agnostic fallback `effective_total_timeout` uses.
        if let Some(ttfb) = provider.ttfb_timeout_seconds {
            let total = provider
                .total_timeout_seconds
                .unwrap_or_else(|| provider.effective_total_timeout_default());
            if ttfb > total {
                errors.push(ValidationError::InvalidValue {
                    field: format!("providers.{}.ttfb_timeout_seconds", provider.name),
                    value: ttfb.to_string(),
                    expected: format!(
                        "<= providers.{}.total_timeout_seconds ({total} seconds)",
                        provider.name
                    ),
                });
            }
        }

            if let Some(wait) = provider.rate_limit_max_wait_ms {
                if wait > MAX_RATE_LIMIT_MAX_WAIT_MS {
                    errors.push(ValidationError::InvalidValue {
                        field: format!("providers.{}.rate_limit_max_wait_ms", provider.name),
                        value: wait.to_string(),
                        expected: format!("0-{} milliseconds", MAX_RATE_LIMIT_MAX_WAIT_MS),
                    });
                }
            }

            if provider.connection_pool.max_idle_per_host == 0 {
                errors.push(ValidationError::InvalidValue {
                    field: format!(
                        "providers.{}.connection_pool.max_idle_per_host",
                        provider.name
                    ),
                    value: provider.connection_pool.max_idle_per_host.to_string(),
                    expected: "a positive integer".to_string(),
                });
            }

            if provider.connection_pool.idle_timeout_seconds == 0 {
                errors.push(ValidationError::InvalidValue {
                    field: format!(
                        "providers.{}.connection_pool.idle_timeout_seconds",
                        provider.name
                    ),
                    value: provider.connection_pool.idle_timeout_seconds.to_string(),
                    expected: "a positive integer".to_string(),
                });
            }

            if let Some(budget) = &provider.budget {
                if !budget.limit_usd.is_finite() || budget.limit_usd <= 0.0 {
                    errors.push(ValidationError::InvalidValue {
                        field: format!("providers.{}.budget.limit_usd", provider.name),
                        value: budget.limit_usd.to_string(),
                        expected: "a positive finite dollar amount".to_string(),
                    });
                }

                // Warning-threshold bounds (budget-alerts-unified-webhooks,
                // Req 1.8): 1..=100; None = default 80.
                if let Some(alert_threshold_percent) = budget.alert_threshold_percent {
                    if !(1..=100).contains(&alert_threshold_percent) {
                        errors.push(ValidationError::InvalidValue {
                            field: format!(
                                "providers.{}.budget.alert_threshold_percent",
                                provider.name
                            ),
                            value: alert_threshold_percent.to_string(),
                            expected: "a percentage between 1 and 100".to_string(),
                        });
                    }
                }
            }

            // Warn about missing API key env vars but don't block startup (configurable via UI)
            if let Some(ref env_var) = provider.api_key_env {
                if !env_var.is_empty()
                    && secrets::is_env_var_reference(env_var)
                    && env::var(env_var).is_err()
                    && provider.resolved_api_key.is_none()
                {
                    tracing::warn!("Environment variable '{}' for provider '{}' is not set — provider will be unavailable until configured", env_var, provider.name);
                }
            }

            if provider.api_key_encrypted.is_some() && provider.resolved_api_key.is_none() {
                tracing::warn!(
                    "Encrypted API key for provider '{}' could not be resolved — provider will be unavailable until the key is re-entered",
                    provider.name
                );
            }

            if let Some(ref env_var) = provider.api_secret_env {
                if !env_var.is_empty() && env::var(env_var).is_err() {
                    tracing::warn!("Environment variable '{}' for provider '{}' is not set — provider will be unavailable until configured", env_var, provider.name);
                }
            }

            // OAuth auth_method is only supported for OpenAI providers (6.1, 6.5)
            if provider.auth_method.as_deref() == Some("oauth")
                && provider.provider_type != "openai"
            {
                errors.push(ValidationError::InvalidValue {
                    field: format!("providers.{}.auth_method", provider.name),
                    value: "oauth".to_string(),
                    expected: "auth_method 'oauth' is only supported for provider_type 'openai'"
                        .to_string(),
                });
            }

            // Feature: github-copilot-oauth-provider, Task 1
            // **Validates: Requirements 1.1, 1.2, 8.1**
            // type × auth_method matrix: device-oauth (default) or api-key
            // (PAT resolved through the existing api_key/api_key_env
            // mechanism — never a silent fallback, Req 8.3). base_url is
            // optional and defaults to GITHUB_COPILOT_DEFAULT_BASE_URL.
            if provider.provider_type == "github-copilot" {
                let auth_method = provider.auth_method.as_deref().unwrap_or("device-oauth");

                if auth_method == "api-key" {
                    if !provider.has_api_key_configured() {
                        errors.push(ValidationError::InvalidValue {
                            field: format!("providers.{}.auth_method", provider.name),
                            value: "api-key".to_string(),
                            expected: "auth_method 'api-key' requires api_key or api_key_env to be set for github-copilot providers (no credential source — configure a PAT before enabling api-key auth)".to_string(),
                        });
                    }
} else if auth_method != "device-oauth" {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.auth_method", provider.name),
value: auth_method.to_string(),
expected: "auth_method 'device-oauth' (default) or 'api-key' for provider_type 'github-copilot'".to_string(),
});
}
}

// Feature: oauth-free-tier-stacking, Task 2
// **Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5**
// free_tier_preset resolution and per-preset auth-kind consistency.
// The preset's auth kind derives auth_method when the knob is omitted
// (operators never set it for stacked providers); an explicit
// mismatching auth_method is an error, never a silent override.
// The derivation is NOT materialized onto the provider (R2, Option
// B): no single normalization point covers YAML load, hot reload and
// the admin save paths alike, so every runtime seam keys off the
// preset's `auth_kind()` instead of the `auth_method` literal.
if let Some(preset_wire) = provider.free_tier_preset.as_deref() {
let field_preset = format!("providers.{}.free_tier_preset", provider.name);

match FreeTierPreset::from_wire(preset_wire) {
None => errors.push(ValidationError::InvalidValue {
field: field_preset,
value: preset_wire.to_string(),
expected: format!(
"one of the known free-tier presets ({})",
FREE_TIER_PRESET_WIRE_NAMES
),
}),
Some(preset) => {
if provider.provider_type != "openai" {
errors.push(ValidationError::InvalidValue {
field: field_preset,
value: preset_wire.to_string(),
expected: "free_tier_preset requires provider_type 'openai'".to_string(),
});
}

let explicit_auth_method = provider.auth_method.as_deref();
match preset.auth_kind() {
AuthKind::DeviceOauth => {
// Derived default: an omitted auth_method means device-oauth
// for device-OAuth presets (same treatment the
// github-copilot hook gives an omitted knob).
if let Some(method) = explicit_auth_method {
if method != "device-oauth" {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.auth_method", provider.name),
value: method.to_string(),
expected: format!(
"auth_method 'device-oauth' (default) for free_tier_preset '{preset_wire}' — device-OAuth presets do not take an API key"
),
});
}
}
if provider.api_key_env.is_some() || provider.api_key_encrypted.is_some() {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.api_key_env", provider.name),
value: "set".to_string(),
expected: format!(
"no api_key_env or api_key_encrypted on free_tier_preset '{preset_wire}' — device-OAuth presets authenticate through the OAuth token store"
),
});
}
}
AuthKind::ApiToken => {
if explicit_auth_method == Some("device-oauth") {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.auth_method", provider.name),
value: "device-oauth".to_string(),
expected: format!(
"an api-key auth_method for free_tier_preset '{preset_wire}' — API-token presets do not support device-oauth"
),
});
}
if !provider.has_api_key_configured() {
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.api_key_env", provider.name),
value: "missing".to_string(),
expected: format!(
"a resolvable api_key_env or api_key_encrypted for free_tier_preset '{preset_wire}' (API-token presets require a static token)"
),
});
}
}
}

// Cloudflare Workers AI is account-scoped: no default base URL,
// so the explicit endpoint must match the account-scoped shape.
if preset == FreeTierPreset::CloudflareWorkersAi {
let field_base_url = format!("providers.{}.base_url", provider.name);
match provider.base_url.as_deref() {
Some(url) if cloudflare_workers_ai_base_url_ok(url) => {}
Some(url) => errors.push(ValidationError::InvalidValue {
field: field_base_url,
value: url.to_string(),
expected: "the account-scoped shape 'https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1' required by free_tier_preset 'cloudflare-workers-ai'".to_string(),
}),
None => errors.push(ValidationError::InvalidValue {
field: field_base_url,
value: "unset".to_string(),
expected: "an explicit account-scoped base_url 'https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1' (free_tier_preset 'cloudflare-workers-ai' has no default base URL)".to_string(),
}),
}
}
}
}
} else if provider.auth_method.as_deref() == Some("device-oauth")
&& provider.provider_type == "openai"
{
// Requirement 1.3: device-oauth on a plain openai provider is
// unsupported — it is only meaningful for free-tier presets and
// the github-copilot provider type.
errors.push(ValidationError::InvalidValue {
field: format!("providers.{}.auth_method", provider.name),
value: "device-oauth".to_string(),
expected: "auth_method 'device-oauth' on provider_type 'openai' requires a free_tier_preset (kilo or orca-router) — otherwise use 'oauth' or an api-key method".to_string(),
});
}

            // Codex-specific field validation (Req 10.6)
            let is_codex_capable = provider.auth_method.as_deref() == Some("oauth")
                && provider.provider_type == "openai";

            if !is_codex_capable {
                if provider.codex_base_url_override.is_some() {
                    errors.push(ValidationError::InvalidCodexField {
                        provider: provider.name.clone(),
                        field: "codex_base_url_override".to_string(),
                    });
                }
                if provider.codex_model_override.is_some() {
                    errors.push(ValidationError::InvalidCodexField {
                        provider: provider.name.clone(),
                        field: "codex_model_override".to_string(),
                    });
                }
                if provider.instructions_override.is_some() {
                    errors.push(ValidationError::InvalidCodexField {
                        provider: provider.name.clone(),
                        field: "instructions_override".to_string(),
                    });
                }
            }

            // Req 10.9 — codex_model_override must be non-empty when set
            if let Some(ref m) = provider.codex_model_override {
                if m.trim().is_empty() {
                    errors.push(ValidationError::InvalidCodexField {
                        provider: provider.name.clone(),
                        field: "codex_model_override (must be non-empty)".to_string(),
                    });
                }
            }

            // Req 12.6 — ToS warning when Codex provider active with admin auth disabled
            if is_codex_capable && !self.admin.auth.enabled {
                tracing::warn!(
                    provider = %provider.name,
                    "Codex provider active with admin auth disabled — ToS risk: \
                     a shared ChatGPT session over an unauthenticated admin panel \
                     violates OpenAI terms. Enable admin.auth.enabled = true."
                );
            }

            // Bedrock-specific validation (9.1, 9.2)
            if provider.provider_type == "bedrock" {
                if provider.region.is_none() {
                    errors.push(ValidationError::MissingBedrockRegion(provider.name.clone()));
                }

                if !provider.has_api_key_configured() {
                    tracing::warn!(
                        "Bedrock provider '{}' has no API key configured — authentication is required for Bedrock Mantle endpoints",
                        provider.name
                    );
                }

                if provider.custom_vpc_endpoint
                    && provider.base_url.as_deref().unwrap_or("").is_empty()
                {
                    errors.push(ValidationError::InvalidValue {
                        field: format!("providers.{}.base_url", provider.name),
                        value: "empty".to_string(),
                        expected: "a URL when custom_vpc_endpoint is enabled".to_string(),
                    });
                }
            }

            // Decision-provider validation (decisions-api, Req 2.1, 2.2):
            // `jev` / `laya` family providers and generic wire-compatible
            // `systemone` providers. base_url is mandatory and its transport must
            // satisfy the SystemOneClient rule (https always; http only on a
            // loopback/private host for self-hosted). Query and fragment
            // components are rejected because the client appends path segments
            // (`{base}/v1/systemone`) that would land inside the query string.
            // A resolvable key input is required via the same key-resolution
            // check other provider types use.
            if matches!(
                provider.provider_type.as_str(),
                "jev" | "laya" | "systemone"
            ) {
                let field_base_url = format!("providers.{}.base_url", provider.name);
                match provider.base_url.as_deref() {
                    Some(url) if !url.trim().is_empty() => match reqwest::Url::parse(url.trim()) {
                        Ok(parsed)
                            if decision_base_url_transport_ok(&parsed)
                                && parsed.query().is_none_or(|q| q.is_empty())
                                && parsed.fragment().is_none_or(|f| f.is_empty()) => {}
                        Ok(_) => {
                            errors.push(ValidationError::InvalidValue {
                                field: field_base_url,
                                value: url.to_string(),
                                expected: "an https URL without query or fragment (http allowed only on a loopback, private, or localhost host for self-hosted endpoints)".to_string(),
                            });
                        }
                        Err(_) => {
                            errors.push(ValidationError::InvalidValue {
                                field: field_base_url,
                                value: url.to_string(),
                                expected: "a valid URL".to_string(),
                            });
                        }
                    },
                    _ => {
                        errors.push(ValidationError::InvalidValue {
                            field: field_base_url,
                            value: "empty".to_string(),
                            expected: "a required https URL (or loopback/private host) for decision providers".to_string(),
                        });
                    }
                }

                if !provider.has_api_key_configured() {
                    errors.push(ValidationError::InvalidValue {
                        field: format!("providers.{}.api_key_env", provider.name),
                        value: "missing".to_string(),
                        expected: "a resolvable api_key_env or a stored API key for decision providers".to_string(),
                    });
                }

                // Family providers: explicit manual_models entries must contain the
                // family token (word-delimited, case-insensitive —
                // SystemOneFamily::is_family_model); cross-family ids are rejected.
                let family = match provider.provider_type.as_str() {
                    "jev" => Some(crate::smart_routing::systemone::SystemOneFamily::JEV),
                    "laya" => Some(crate::smart_routing::systemone::SystemOneFamily::LAYA),
                    _ => None,
                };

                if let Some(family) = family {
                    for id in &provider.manual_models {
                        if !family.is_family_model(id) {
                            errors.push(ValidationError::InvalidValue {
                                field: format!(
                                    "providers.{}.manual_models",
                                    provider.name
                                ),
                                value: id.clone(),
                                expected: format!(
                                    "a manual_models entry containing the '{}' family token",
                                    family.name
                                ),
                            });
                        }
                    }
                }

                // Generic systemone providers: explicit manual_models ids are the
                // only routing contract — at least one is required, and `auto`
                // (family-alias style) plus whitespace-only entries are rejected.
                if provider.provider_type == "systemone" {
                    if provider.manual_models.is_empty() {
                        errors.push(ValidationError::InvalidValue {
                            field: format!("providers.{}.manual_models", provider.name),
                            value: "empty".to_string(),
                            expected: "at least one explicit model id for provider_type 'systemone' (explicit ids are the only routing contract)".to_string(),
                        });
                    } else {
                        for id in &provider.manual_models {
                            if id.trim().eq_ignore_ascii_case("auto") {
                                errors.push(ValidationError::InvalidValue {
                                    field: format!(
                                        "providers.{}.manual_models",
                                        provider.name
                                    ),
                                    value: id.clone(),
                                    expected: "an explicit model id — 'auto' is not supported for provider_type 'systemone'".to_string(),
                                });
                            } else if id.trim().is_empty() {
                                errors.push(ValidationError::InvalidValue {
                                    field: format!(
                                        "providers.{}.manual_models",
                                        provider.name
                                    ),
                                    value: id.clone(),
                                    expected: "a non-empty model id — whitespace-only manual_models entries can never match a request".to_string(),
                                });
                            }
                        }
                    }
                }
            }
        }

            if !self.retry.jitter_ratio.is_finite() || !(0.0..=1.0).contains(&self.retry.jitter_ratio) {
            errors.push(ValidationError::InvalidValue {
            field: "retry.jitter_ratio".to_string(),
            value: self.retry.jitter_ratio.to_string(),
            expected: "a number between 0.0 and 1.0".to_string(),
            });
            }

// routing-failover-remediation, F-01/F-20/F-33: validate circuit
// breaker and retry ranges so a bad config fails at load AND hot-reload.
// Circuit breaker backoff sequence must be non-empty and every entry
// must be in (0, 3600] seconds.
            if self.circuit_breaker.backoff_sequence_seconds.is_empty() {
            errors.push(ValidationError::InvalidValue {
            field: "circuit_breaker.backoff_sequence_seconds".to_string(),
            value: "[]".to_string(),
            expected: "a non-empty list of positive seconds (0, 3600]".to_string(),
            });
            }
            for (index, secs) in
            self.circuit_breaker.backoff_sequence_seconds.iter().enumerate()
            {
            if *secs == 0 || *secs > 3600 {
            errors.push(ValidationError::InvalidValue {
            field: format!(
            "circuit_breaker.backoff_sequence_seconds[{index}]"
            ),
            value: secs.to_string(),
            expected: "a value in (0, 3600] seconds".to_string(),
            });
            }
            }

// Circuit breaker thresholds must be at least 1.
            if self.circuit_breaker.failure_threshold < 1 {
            errors.push(ValidationError::InvalidValue {
            field: "circuit_breaker.failure_threshold".to_string(),
            value: self.circuit_breaker.failure_threshold.to_string(),
            expected: "an integer >= 1".to_string(),
            });
            }
            if self.circuit_breaker.success_threshold < 1 {
            errors.push(ValidationError::InvalidValue {
            field: "circuit_breaker.success_threshold".to_string(),
            value: self.circuit_breaker.success_threshold.to_string(),
            expected: "an integer >= 1".to_string(),
            });
            }

// Retry backoff sequence: every entry must be in (0, 3600] seconds.
            for (index, secs) in self.retry.backoff_sequence_seconds.iter().enumerate()
            {
            if *secs == 0 || *secs > 3600 {
errors.push(ValidationError::InvalidValue {
            field: format!("retry.backoff_sequence_seconds[{index}]"),
            value: secs.to_string(),
            expected: "a value in (0, 3600] seconds".to_string(),
});
            }
            }

// Retry max_retries_per_provider must be <= 10.
            if self.retry.max_retries_per_provider > 10 {
errors.push(ValidationError::InvalidValue {
            field: "retry.max_retries_per_provider".to_string(),
            value: self.retry.max_retries_per_provider.to_string(),
            expected: "an integer <= 10".to_string(),
});
}

        // retry-failover-core-overhaul, Req 3.7: Retry-After wait bound.
        if self.retry.upstream_retry_after_max_wait_ms > 60_000 {
            errors.push(ValidationError::InvalidValue {
                field: "retry.upstream_retry_after_max_wait_ms".to_string(),
                value: self.retry.upstream_retry_after_max_wait_ms.to_string(),
                expected: "a value between 0 and 60000 milliseconds (0 disables the Retry-After wait)".to_string(),
            });
        }

        if self.tray.splash_duration_ms == 0 {
            errors.push(ValidationError::InvalidValue {
                field: "tray.splash_duration_ms".to_string(),
                value: self.tray.splash_duration_ms.to_string(),
                expected: "a positive integer in milliseconds".to_string(),
            });
        }

        // Upper bound (Req 25.6; F-50): a huge splash duration would stall
        // first-launch boot behind the splash screen.
        if self.tray.splash_duration_ms > MAX_SPLASH_DURATION_MS {
            errors.push(ValidationError::InvalidValue {
                field: "tray.splash_duration_ms".to_string(),
                value: self.tray.splash_duration_ms.to_string(),
                expected: format!("at most {MAX_SPLASH_DURATION_MS} milliseconds"),
            });
        }

        // Validate streaming config (Req 7.4, 7.5).
        // The whole `streaming` section is re-read on hot-reload via
        // `apply_runtime_config_update`, which validates through this path.
        if let Some(ref streaming) = self.streaming {
            // keepalive_interval_seconds must be within 0–60 (0 = disabled).
            if streaming.keepalive_interval_seconds > 60 {
                errors.push(ValidationError::InvalidValue {
                    field: "streaming.keepalive_interval_seconds".to_string(),
                    value: streaming.keepalive_interval_seconds.to_string(),
                    expected: "a value between 0 and 60 seconds".to_string(),
                });
            }

        // chunk_timeout_seconds must be at least 5 seconds.
        if streaming.chunk_timeout_seconds < 5 {
            errors.push(ValidationError::InvalidValue {
                field: "streaming.chunk_timeout_seconds".to_string(),
                value: streaming.chunk_timeout_seconds.to_string(),
                expected: "at least 5 seconds".to_string(),
            });
        }

        // Stream resume (streaming-resume spec, Req 8.1): the journal TTL
        // must be within 60–86_400 seconds and the per-stream byte bound
        // must be at least 64 KiB.
        if !(60..=86_400).contains(&streaming.resume.resume_ttl_seconds) {
            errors.push(ValidationError::InvalidValue {
                field: "streaming.resume.resume_ttl_seconds".to_string(),
                value: streaming.resume.resume_ttl_seconds.to_string(),
                expected: "a value between 60 and 86400 seconds".to_string(),
            });
        }

        if streaming.resume.resume_max_bytes_per_stream < 65_536 {
            errors.push(ValidationError::InvalidValue {
                field: "streaming.resume.resume_max_bytes_per_stream".to_string(),
                value: streaming.resume.resume_max_bytes_per_stream.to_string(),
                expected: "at least 65536 bytes".to_string(),
            });
        }
    }

        // Validate cache-aware routing (prompt-cache-routing spec, Req 3 & 4).
        // An absent section deserializes to disabled defaults and is valid.
        if !self.cache_aware_routing.cost_sort_hit_rate.is_finite()
            || !(0.0..=1.0).contains(&self.cache_aware_routing.cost_sort_hit_rate)
        {
            errors.push(ValidationError::InvalidValue {
                field: "cache_aware_routing.cost_sort_hit_rate".to_string(),
                value: self.cache_aware_routing.cost_sort_hit_rate.to_string(),
                expected: "a number between 0.0 and 1.0".to_string(),
            });
        }

        // stickiness_ttl_seconds: 0 is allowed (stickiness disabled), even
        // when cache-aware routing is enabled — warn so the intent is visible.
        if self.cache_aware_routing.enabled && self.cache_aware_routing.stickiness_ttl_seconds == 0
        {
            tracing::warn!(
                "cache_aware_routing.enabled is true but stickiness_ttl_seconds is 0 — \
prefix stickiness is disabled and routing uses normal priority/cost/latency sorting"
            );
        }

        // Validate quota-aware routing (quota-aware-routing spec, Task 1).
        // An absent section deserializes to enabled defaults and is valid.
        if self.quota_aware_routing.staleness_seconds == 0 {
            errors.push(ValidationError::InvalidValue {
                field: "quota_aware_routing.staleness_seconds".to_string(),
                value: self.quota_aware_routing.staleness_seconds.to_string(),
                expected: "a positive integer (> 0 seconds)".to_string(),
            });
        }
        if !(0.0..=1.0).contains(&self.quota_aware_routing.reserve_floor) {
            errors.push(ValidationError::InvalidValue {
                field: "quota_aware_routing.reserve_floor".to_string(),
                value: self.quota_aware_routing.reserve_floor.to_string(),
                expected: "a number between 0.0 and 1.0".to_string(),
            });
        }

        // Validate reasoning_compat (reasoning-failover-compat spec, Task 6
        // wiring): effort-map completeness/budget floors and per_provider
        // override keys referencing configured providers. Runs on load and
        // hot-reload alongside the other section validations.
        let known_provider_names: Vec<&str> = self
            .providers
            .iter()
            .map(|provider| provider.name.as_str())
            .collect();
        if let Err(reasoning_compat_errors) = self.reasoning_compat.validate(&known_provider_names)
        {
            errors.extend(reasoning_compat_errors.into_iter().map(|error| {
                ValidationError::InvalidValue {
                    field: "reasoning_compat".to_string(),
                    value: error,
                    expected: "a valid reasoning compatibility configuration".to_string(),
                }
            }));
        }

        if let Some(ref codex_search) = self.codex_search {
            if let Err(msg) = codex_search.validate() {
                errors.push(ValidationError::InvalidValue {
                    field: "codex_search".to_string(),
                    value: msg,
                    expected: "a valid codex search configuration".to_string(),
                });
            }

            let has_codex_provider = self
                .providers
                .iter()
                .any(|p| p.auth_method.as_deref() == Some("oauth") && p.provider_type == "openai");

        if codex_search.effective_enabled(has_codex_provider) && !has_codex_provider {
            tracing::warn!(
                "codex_search.enabled is true but no Codex (oauth+openai) provider is configured — \
                search tools will not be injected and no upstream search calls will be made"
            );
        }
    }

if let Some(ref web_search) = self.web_search {
if let Err(msg) = web_search.validate() {
// The section's validator already produces field-level messages
// (`web_search.<field> ...`); pass them through verbatim instead of
// re-wrapping them against the section-level `web_search` field.
errors.push(ValidationError::Raw(msg));
}
}

        // Validate admin auth env vars (21.5)
        if self.admin.auth.enabled {
            if let Some(ref env_var) = self.admin.auth.username_env {
                if env::var(env_var).is_err() {
                    tracing::warn!("Admin auth env var '{}' is not set — admin auth will be disabled until configured", env_var);
                }
            }
            if let Some(ref env_var) = self.admin.auth.password_env {
                if env::var(env_var).is_err() {
                    tracing::warn!("Admin auth env var '{}' is not set — admin auth will be disabled until configured", env_var);
                }
            }
        }

        // Validate admin SSO (admin-sso-rbac-mfa, Req 1.1/4.1/4.3). Static checks
        // only - issuer reachability is deliberately NOT probed here (no network
        // I/O in validation); an unreachable IdP surfaces as a login-time error.
        if self.admin.auth.oidc.enabled {
            if self.admin.auth.oidc.issuer.is_none() {
                errors.push(ValidationError::AdminOidcMissingField("issuer"));
            }
            if self.admin.auth.oidc.client_id.is_none() {
                errors.push(ValidationError::AdminOidcMissingField("client_id"));
            }
            if self.admin.auth.oidc.client_secret_env.is_none() {
                errors.push(ValidationError::AdminOidcMissingField("client_secret_env"));
            }
            if self.server.public_url.is_none() {
                errors.push(ValidationError::AdminOidcMissingPublicUrl);
            }
        }

 // Validate model groups (21.8)
 for group in &self.model_groups {
 if let Some(memory) = &group.memory {
 self.validate_memory_config(
 &format!("model_groups.{}.memory", group.name),
 memory.validate(),
 &mut errors,
 );
 }

 // Output-cap bound (response-output-caps, Req 2.5): zero would
 // clamp every request to an unusable completion, so require >= 1.
 if group.max_output_tokens == Some(0) {
 errors.push(ValidationError::InvalidValue {
 field: format!("model_groups.{}.max_output_tokens", group.name),
 value: "0".to_string(),
 expected: "a positive integer".to_string(),
 });
 }

 if group.models.is_empty() {
 errors.push(ValidationError::EmptyModelGroup(group.name.clone()));
 }

            if let Some(structured_output) = &group.structured_output {
                let scope = format!("model_groups.{}.structured_output", group.name);
                self.validate_structured_output_config(
                    &scope,
                    structured_output.validate(),
                    &mut errors,
                );
                if let Some(passthrough_providers) =
                    structured_output.passthrough_providers.as_deref()
                {
                    self.warn_for_unknown_structured_output_providers(
                        &scope,
                        passthrough_providers,
                        &configured_provider_names,
                    );
                }
            }

            // Validate each model has provider and model fields (4.3)
            for model in &group.models {
                if model.provider.is_empty() {
                    errors.push(ValidationError::MissingProviderField {
                        group: group.name.clone(),
                    });
                }
                if model.model.is_empty() {
                    errors.push(ValidationError::MissingModelField {
                        group: group.name.clone(),
                    });
                }
                if model.context_window > MAX_CONTEXT_WINDOW_TOKENS {
                    errors.push(ValidationError::InvalidValue {
                        field: format!(
                            "model_groups.{}.models.{}.context_window",
                            group.name, model.model
                        ),
                        value: model.context_window.to_string(),
                        expected: format!(
                            "0 for unknown, or a token count in 1..={MAX_CONTEXT_WINDOW_TOKENS}"
                        ),
                    });
                }

                // Weight bound (strategy-picker-breadth, Req 2.4): validated
                // unconditionally so a bad value is caught even when the
                // group strategy is not `weighted`.
                if !(1..=1000).contains(&model.weight) {
                    errors.push(ValidationError::InvalidValue {
                        field: format!(
                            "model_groups.{}.models.{}.weight",
                            group.name, model.model
                        ),
                        value: model.weight.to_string(),
                        expected: "an integer between 1 and 1000".to_string(),
                    });
                }

                if let Some(PromptCacheSupport::Explicit { max_breakpoints }) = &model.cache_support
                {
                    if !(1..=4).contains(max_breakpoints) {
                        errors.push(ValidationError::InvalidValue {
                            field: format!(
                                "model_groups.{}.models.{}.cache_support.max_breakpoints",
                                group.name, model.model
                            ),
                            value: max_breakpoints.to_string(),
                            expected: "a value between 1 and 4".to_string(),
                        });
                    }
                }

            let mut specializations = std::collections::HashSet::new();
            for specialization in &model.specializations {
                if !specializations.insert(*specialization) {
                    errors.push(ValidationError::InvalidValue {
                        field: format!(
                            "model_groups.{}.models.{}.specializations",
                            group.name, model.model
                        ),
                        value: format!("duplicate {specialization:?}"),
                        expected: "each task type at most once".to_string(),
                    });
                }
            }

            // Validate deprecation fields (model-deprecation-alerts,
            // Req 2.2, 7.4): dates must parse as ISO 8601, replacements
            // must be non-blank when present.
            if let Some(deprecation_date) = &model.deprecation_date {
                if parse_deprecation_date(deprecation_date).is_none() {
                    errors.push(ValidationError::InvalidValue {
                        field: format!(
                            "model_groups.{}.models.{}.deprecation_date (provider: {})",
                            group.name, model.model, model.provider
                        ),
                        value: deprecation_date.clone(),
                        expected: "an ISO 8601 date (YYYY-MM-DD) or full ISO 8601 datetime"
                            .to_string(),
                    });
                }
            }
            if let Some(replacement_model) = &model.replacement_model {
                if replacement_model.trim().is_empty() {
                    errors.push(ValidationError::InvalidValue {
                        field: format!(
                            "model_groups.{}.models.{}.replacement_model (provider: {})",
                            group.name, model.model, model.provider
                        ),
                        value: replacement_model.clone(),
                        expected: "a non-blank model identifier".to_string(),
                    });
                }
            }

            if let Some(accepted_efforts) = &model.accepted_efforts {
                let field = format!(
                    "model_groups.{}.models.{}.accepted_efforts (provider: {})",
                    group.name, model.model, model.provider
                );
                if accepted_efforts.is_empty() {
                    errors.push(ValidationError::InvalidValue {
                        field: field.clone(),
                        value: "[]".to_string(),
                        expected: ACCEPTED_EFFORT_VOCABULARY_NOTE.to_string(),
                    });
                }
                for effort in accepted_efforts {
                    if crate::reasoning_compat::normalize::EffortValue::parse(effort).is_none() {
                        errors.push(ValidationError::InvalidValue {
                            field: field.clone(),
                            value: effort.clone(),
                            expected: ACCEPTED_EFFORT_VOCABULARY_NOTE.to_string(),
                        });
                    }
                }
            }
        }
    }

        // Validate model deprecations section (model-deprecation-alerts,
        // Req 2.2): warning window must cover at least one day and at most
        // a year; validated even when the section is absent so a broken
        // dormant value is reported.
        if !(1..=365).contains(&self.model_deprecations.warn_days_before) {
            errors.push(ValidationError::InvalidValue {
                field: "model_deprecations.warn_days_before".to_string(),
                value: self.model_deprecations.warn_days_before.to_string(),
                expected: "a value between 1 and 365".to_string(),
            });
        }

        // Validate config history section (config-change-safety-net,
        // Req 7.2): retention cap within 0..=10_000 (0 = disabled);
        // validated even when the section is absent so a broken
        // dormant value is reported.
        if self.config_history.max_snapshots > 10_000 {
            errors.push(ValidationError::InvalidValue {
                field: "config_history.max_snapshots".to_string(),
                value: self.config_history.max_snapshots.to_string(),
                expected: "a value between 0 and 10000".to_string(),
            });
        }

        // Validate guardrail pipelines (Req 1.1, 1.2, 1.9, 1.10, 6.3, 6.6, 7.6, 8.7).
        // Runs only when the opt-in `guardrails` section is present; an absent
        // section disables all guardrail processing and skips validation.
        if let Some(ref guardrails) = self.guardrails {
            self.validate_guardrails(guardrails, &mut errors);
        }

        // Validate context truncation strategy (F1)
        let valid_strategies = ["remove_oldest", "sliding_window"];
        if !valid_strategies.contains(&self.context.truncation_strategy.as_str()) {
            errors.push(ValidationError::InvalidValue {
                field: "context.truncation_strategy".to_string(),
                value: self.context.truncation_strategy.clone(),
                expected: "one of: remove_oldest, sliding_window".to_string(),
            });
        }

        // Validate context overflow policy (US-2)
        let valid_overflow_policies = [
            "reject",
            "route_larger_context",
            "reduce",
            "route_then_reduce",
        ];
        if !valid_overflow_policies.contains(&self.context.overflow_policy.as_str()) {
            errors.push(ValidationError::InvalidValue {
                field: "context.overflow_policy".to_string(),
                value: self.context.overflow_policy.clone(),
                expected: "one of: reject, route_larger_context, reduce, route_then_reduce"
                    .to_string(),
            });
        }

        // Validate context reduction strategy (US-3)
        let valid_reduction_strategies = [
            "remove_oldest",
            "sliding_window",
            "clear_tools_then_remove",
            "summarize_then_trim",
        ];
        if !valid_reduction_strategies.contains(&self.context.reduction_strategy.as_str()) {
            errors.push(ValidationError::InvalidValue {
                field: "context.reduction_strategy".to_string(),
                value: self.context.reduction_strategy.clone(),
                expected: "one of: remove_oldest, sliding_window, clear_tools_then_remove, summarize_then_trim"
                    .to_string(),
            });
        }

        if self.context.reduction_strategy == "summarize_then_trim"
            && self.context.summarize_model.is_none()
        {
            errors.push(ValidationError::InvalidValue {
                field: "context.summarize_model".to_string(),
                value: "None".to_string(),
                expected: "a model name when context.reduction_strategy is summarize_then_trim"
                    .to_string(),
            });
        }

        if self.context.summarize_trigger_percent == 0
            || self.context.summarize_trigger_percent > 100
        {
            errors.push(ValidationError::InvalidValue {
                field: "context.summarize_trigger_percent".to_string(),
                value: self.context.summarize_trigger_percent.to_string(),
                expected: "a percentage between 1 and 100".to_string(),
            });
        }

        // Cross-field check only when the trigger itself is in range, so a
        // bad trigger is reported on the trigger field alone (N-2) instead
        // of cascading a spurious error onto the target field.
        if self.context.summarize_trigger_percent >= 1
            && self.context.summarize_trigger_percent <= 100
            && self.context.summarize_target_percent >= self.context.summarize_trigger_percent
        {
            errors.push(ValidationError::InvalidValue {
                field: "context.summarize_target_percent".to_string(),
                value: self.context.summarize_target_percent.to_string(),
                expected: "strictly less than context.summarize_trigger_percent".to_string(),
            });
        }

        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

fn validate_memory_config(
&self,
scope: &str,
result: Result<(), Vec<MemoryConfigError>>,
errors: &mut Vec<ValidationError>,
) {
if let Err(memory_errors) = result {
errors.extend(
memory_errors
.into_iter()
.map(|error| ValidationError::InvalidValue {
field: format!("{scope}.{}", error.field),
value: error.message,
expected: "a valid persistent memory configuration".to_string(),
}),
);
}
}

    fn validate_prompt_library_config(
        &self,
        scope: &str,
        result: Result<(), Vec<PromptLibraryConfigError>>,
        errors: &mut Vec<ValidationError>,
    ) {
        if let Err(prompt_library_errors) = result {
            errors.extend(
                prompt_library_errors
                    .into_iter()
                    .map(|error| ValidationError::InvalidValue {
                        field: format!("{scope}.{}", error.field),
                        value: error.message,
                        expected: "a valid prompt library configuration".to_string(),
                    }),
            );
        }
    }

    fn validate_structured_output_config(
        &self,
        scope: &str,
        result: Result<(), Vec<StructuredOutputConfigError>>,
        errors: &mut Vec<ValidationError>,
    ) {
        if let Err(structured_output_errors) = result {
            errors.extend(structured_output_errors.into_iter().map(|error| {
                let field = match &error {
                    StructuredOutputConfigError::InvalidRange { field, .. } => {
                        format!("{scope}.{field}")
                    }
                    StructuredOutputConfigError::TooManyPassthroughProviders { .. } => {
                        format!("{scope}.passthrough_providers")
                    }
                    StructuredOutputConfigError::PassthroughProviderTooLong { index, .. } => {
                        format!("{scope}.passthrough_providers[{index}]")
                    }
                };

                ValidationError::InvalidValue {
                    field,
                    value: error.to_string(),
                    expected: "a valid structured output configuration".to_string(),
                }
            }));
        }
    }

    fn warn_for_unknown_structured_output_providers(
        &self,
        scope: &str,
        passthrough_providers: &[String],
        configured_provider_names: &std::collections::HashSet<&str>,
    ) {
        for provider_name in passthrough_providers {
            if !configured_provider_names.contains(provider_name.as_str()) {
                tracing::warn!(
                    scope,
                    provider = %provider_name,
                    "Structured-output passthrough provider does not match a configured provider"
                );
            }
        }
    }

    fn warn_for_unknown_tool_compression_disabled_providers(
        &self,
        configured_provider_names: &std::collections::HashSet<&str>,
    ) {
        for provider_name in &self.tool_compression.disabled_providers {
            if !configured_provider_names.contains(provider_name.as_str()) {
                tracing::warn!(
                    provider = %provider_name,
                    "Tool-compression disabled provider does not match a configured provider"
                );
            }
        }
    }

    /// Validate the opt-in guardrail configuration section.
    ///
    /// Collects every violation into `errors` (matching the accumulate-then-
    /// report pattern used throughout [`Config::validate`]) so a single load
    /// surfaces all problems at once.
    fn validate_guardrails(&self, guardrails: &GuardrailConfig, errors: &mut Vec<ValidationError>) {
        use crate::guardrail::{GuardrailProviderType, PolicyAction, StagePhase};
        use std::collections::HashSet;

        /// Maximum regex patterns per regex provider (Req 5.1).
        const MAX_REGEX_PATTERNS: usize = 256;

        /// Maximum stego suppression threshold (indirect-injection defense).
        const MAX_STEGO_THRESHOLD: u32 = 1000;

        /// Phase × action validity matrix (design §2.4). `replace_with_policy_message`
        /// is invalid for the two inbound phases; all other actions are valid
        /// everywhere.
        fn phase_allows_action(phase: StagePhase, action: PolicyAction) -> bool {
            match (phase, action) {
                (
                    StagePhase::PreCall | StagePhase::ToolResult,
                    PolicyAction::ReplaceWithPolicyMessage,
                ) => false,
                _ => true,
            }
        }

        // Collect declared provider names and detect duplicates. Provider-type
        // specific settings are validated in the same pass.
        let mut provider_names: HashSet<&str> = HashSet::new();
        for provider in &guardrails.providers {
            if !provider_names.insert(provider.name.as_str()) {
                errors.push(ValidationError::GuardrailDuplicateProvider(
                    provider.name.clone(),
                ));
            }

        // Presidio: entity list must be non-empty (Req 6.3).
        if provider.provider_type == GuardrailProviderType::Presidio
            && provider.settings.entities.is_empty()
        {
            errors.push(ValidationError::GuardrailPresidioNoEntities {
                provider: provider.name.clone(),
            });
        }

        // Provider timeout bounds: 0 is never valid (a zero-duration scan
        // timeout fails every fail_close request), and values above 30s
        // exceed what the engine/provider pair supports coherently.
        {
            use crate::guardrail::providers::presidio::{MAX_TIMEOUT_SECS, MIN_TIMEOUT_SECS};
            let value = provider.timeout_seconds;
            if !(MIN_TIMEOUT_SECS..=MAX_TIMEOUT_SECS).contains(&value) {
                errors.push(ValidationError::GuardrailTimeoutOutOfRange {
                    provider: provider.name.clone(),
                    value,
                    min: MIN_TIMEOUT_SECS,
                    max: MAX_TIMEOUT_SECS,
                });
            }
        }

            // Threshold ranges must be within 0.0..=1.0:
            //   - presidio confidence_threshold (Req 6.6)
            //   - semantic allow/deny thresholds (Req 7.6)
            let thresholds = [
                (
                    "confidence_threshold",
                    provider.settings.confidence_threshold,
                ),
                ("allow_threshold", provider.settings.allow_threshold),
                ("deny_threshold", provider.settings.deny_threshold),
            ];
            for (field, value) in thresholds {
                if let Some(v) = value {
                    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                        errors.push(ValidationError::GuardrailThresholdOutOfRange {
                            provider: provider.name.clone(),
                            field: field.to_string(),
                            value: v,
                            min: 0.0,
                            max: 1.0,
                        });
                    }
                }
            }

            // Regex provider: pattern count cap (Req 5.1).
            if provider.provider_type == GuardrailProviderType::Regex
                && provider.settings.patterns.len() > MAX_REGEX_PATTERNS
            {
                errors.push(ValidationError::GuardrailTooManyPatterns {
                    provider: provider.name.clone(),
                    count: provider.settings.patterns.len(),
                    max: MAX_REGEX_PATTERNS,
                });
            }

            // unicode_stego provider: suppression thresholds must be within
            // 0..=1000 (indirect-injection defense, task 1.3).
 if provider.provider_type == GuardrailProviderType::UnicodeStego {
 // Misplaced-key feedback: stego thresholds belong under the nested
 // `unicode_stego:` block. When they were written at the provider top
 // level, the flattened settings struct silently swallowed them and
 // the provider ran with defaults — surface that as an error.
 if serde_json::to_value(provider).map(|v| {
 v.get("zero_width_threshold").is_some()
 || v.get("tag_chars_threshold").is_some()
 || v.get("bidi_threshold").is_some()
 || v.get("detect_zero_width").is_some()
 || v.get("detect_tag_chars").is_some()
 || v.get("detect_bidi").is_some()
 || v.get("detect_mixed_script").is_some()
 })
 .unwrap_or(false)
 {
 errors.push(ValidationError::GuardrailStegoSettingsNotNested {
 provider: provider.name.clone(),
 });
 }
 let stego = &provider.settings.unicode_stego;
                let thresholds = [
                    ("zero_width_threshold", stego.zero_width_threshold),
                    ("tag_chars_threshold", stego.tag_chars_threshold),
                    ("bidi_threshold", stego.bidi_threshold),
                ];
                for (field, value) in thresholds {
                    if value > MAX_STEGO_THRESHOLD {
                        errors.push(ValidationError::GuardrailStegoThresholdOutOfRange {
                            provider: provider.name.clone(),
                            field: field.to_string(),
                            value,
                            min: 0,
                            max: MAX_STEGO_THRESHOLD,
                        });
                    }
                }
            }

            // Req 8.7: each provider must declare a failure_policy. The field is
            // a required, non-Option `FailurePolicy`, so its presence (and
            // validity) is structurally guaranteed at deserialization time;
            // no additional runtime check is required here.
        }

        // Collect defined pipeline names, enforcing uniqueness, non-empty names,
        // and at least one stage per pipeline (Req 1.1). Stage provider
        // references are validated against the declared provider set (Req 1.2,
        // 1.9). `PolicyAction` and `StagePhase` are enums, so invalid action or
        // phase values are rejected at deserialization; validity is structurally
        // guaranteed here.
        let mut pipeline_names: HashSet<&str> = HashSet::new();
        for pipeline in &guardrails.pipelines {
            if pipeline.name.trim().is_empty() {
                errors.push(ValidationError::GuardrailEmptyPipelineName);
            }
            if !pipeline_names.insert(pipeline.name.as_str()) {
                errors.push(ValidationError::GuardrailDuplicatePipeline(
                    pipeline.name.clone(),
                ));
            }

            if pipeline.stages.is_empty() {
                errors.push(ValidationError::GuardrailEmptyPipeline(
                    pipeline.name.clone(),
                ));
            }

            for (stage_index, stage) in pipeline.stages.iter().enumerate() {
                if !provider_names.contains(stage.provider.as_str()) {
                    errors.push(ValidationError::GuardrailUndeclaredProvider {
                        pipeline: pipeline.name.clone(),
                        stage_index,
                        provider: stage.provider.clone(),
                    });
                }

                // Phase × action validity matrix (design §2.4, task 1.3).
                if !phase_allows_action(stage.phase, stage.action) {
                    errors.push(ValidationError::GuardrailInvalidPhaseAction {
                        pipeline_name: pipeline.name.clone(),
                        stage_index,
                        phase: stage.phase.as_str().to_string(),
                        action: serde_json::to_string(&stage.action)
                            .unwrap_or_default()
                            .trim_matches('"')
                            .to_string(),
                    });
                }
            }

            // Req 12.2, 12.13: validate refusal_phrase_list override entries.
            // Each entry must be non-empty and compilable as a case-insensitive regex.
            if let Some(ref phrases) = pipeline.refusal_phrase_list {
                for (index, pattern) in phrases.iter().enumerate() {
                    if pattern.is_empty() {
                        errors.push(ValidationError::GuardrailInvalidRefusalPhrase {
                            pipeline_name: pipeline.name.clone(),
                            index,
                            pattern: pattern.clone(),
                            reason: "empty refusal phrase".to_string(),
                        });
                    } else if let Err(e) = regex::RegexBuilder::new(pattern)
                        .case_insensitive(true)
                        .build()
                    {
                        errors.push(ValidationError::GuardrailInvalidRefusalPhrase {
                            pipeline_name: pipeline.name.clone(),
                            index,
                            pattern: pattern.clone(),
                            reason: e.to_string(),
                        });
                    }
                }
            }
        }

        // global_default_pipeline, if set, must reference a defined pipeline.
        if let Some(ref default_name) = guardrails.global_default_pipeline {
            if !pipeline_names.contains(default_name.as_str()) {
                errors.push(ValidationError::GuardrailUndefinedGlobalDefault(
                    default_name.clone(),
                ));
            }
        }

        // Every binding (virtual_keys / model_groups / routes) must reference a
        // defined pipeline; undefined → error identifying binding target and
        // pipeline name (Req 1.10).
        let binding_groups: [(&str, &std::collections::HashMap<String, String>); 3] = [
            ("virtual_keys", &guardrails.bindings.virtual_keys),
            ("model_groups", &guardrails.bindings.model_groups),
            ("routes", &guardrails.bindings.routes),
        ];
        for (kind, map) in binding_groups {
            for (target, pipeline_name) in map {
                if !pipeline_names.contains(pipeline_name.as_str()) {
                    errors.push(ValidationError::GuardrailUndefinedBindingPipeline {
                        target: format!("{kind}.{target}"),
                        pipeline: pipeline_name.clone(),
                    });
                }
            }
        }

        // Binding TARGET validation: a binding whose target identifier does
        // not match any configured virtual key, model group, or known route
        // silently never applies — surface it as an actionable error.
        // Dynamic targets (virtual keys created at runtime via the admin API)
        // are validated structurally (non-empty) rather than existentially.
        for target in guardrails.bindings.virtual_keys.keys() {
            if target.trim().is_empty() {
                errors.push(ValidationError::GuardrailUnknownBindingTarget {
                    target: target.clone(),
                    kind: "virtual key".to_string(),
                });
            }
        }
        for target in guardrails.bindings.model_groups.keys() {
            let known = self.model_groups.iter().any(|g| g.name == *target);
            if target.trim().is_empty() || !known {
                errors.push(ValidationError::GuardrailUnknownBindingTarget {
                    target: target.clone(),
                    kind: "model group".to_string(),
                });
            }
        }
        for target in guardrails.bindings.routes.keys() {
            if target.trim().is_empty() || !KNOWN_GUARDRAIL_ROUTES.contains(&target.as_str()) {
                errors.push(ValidationError::GuardrailUnknownBindingTarget {
                    target: target.clone(),
                    kind: "route".to_string(),
                });
            }
        }

        // Virtual-key binding prerequisite: key-scoped bindings only resolve
        // for requests authenticated with a virtual key, which requires the
        // virtual-key enforcement mode to be 'optional' or 'required'.
        if !guardrails.bindings.virtual_keys.is_empty() {
            let disabled = matches!(
                self.virtual_keys.enforcement,
                crate::config::EnforcementMode::Disabled
            );
            if disabled {
                for target in guardrails.bindings.virtual_keys.keys() {
                    errors.push(ValidationError::GuardrailVirtualKeyBindingIneffective {
                        target: target.clone(),
                        mode: "disabled".to_string(),
                    });
                }
            }
        }

        // Re-injection entry cap: enforce the documented 1..=10,000 range so
        // an out-of-range operator value is rejected instead of silently
        // clamped at runtime.
        {
            const MIN_REINJECTION_ENTRIES: usize = 1;
            const MAX_CONFIGURABLE_REINJECTION_ENTRIES: usize = 10_000;
            let value = guardrails.max_reinjection_entries;
            if !(MIN_REINJECTION_ENTRIES..=MAX_CONFIGURABLE_REINJECTION_ENTRIES).contains(&value)
            {
                errors.push(
                    ValidationError::GuardrailReinjectionEntriesOutOfRange {
                        value,
                        min: MIN_REINJECTION_ENTRIES,
                        max: MAX_CONFIGURABLE_REINJECTION_ENTRIES,
                    },
                );
            }
        }

        // Legacy failover_on_refusal binding ambiguity: one shared map across
        // three identifier categories collides when the same identifier is
        // bound in more than one category.
        if !guardrails.bindings.failover_on_refusal.is_empty() {
            for identifier in guardrails.bindings.failover_on_refusal.keys() {
                let categories: Vec<&str> = [
                    ("virtual_keys", guardrails.bindings.virtual_keys.contains_key(identifier)),
                    (
                        "model_groups",
                        guardrails.bindings.model_groups.contains_key(identifier),
                    ),
                    ("routes", guardrails.bindings.routes.contains_key(identifier)),
                ]
                .into_iter()
                .filter(|(_, present)| *present)
                .map(|(name, _)| name)
                .collect();
                if categories.len() > 1 {
                    errors.push(ValidationError::GuardrailAmbiguousFailoverBinding {
                        identifier: identifier.clone(),
                        categories: categories.join(", "),
                    });
                }
            }
        }
    }
}

/// Outcome of comparing the pending config's `virtual_keys.database_path`
/// against the path the active key store was opened with.
///
/// The key store is opened once at startup and is never hot-swapped:
/// switching the file under a live gateway would split usage history and
/// reservations between two databases (Req 4.2 forbids the drift), so a
/// changed path is applied to the saved config but only activated on the
/// next restart.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VirtualKeysDatabasePathStatus {
/// Pending config matches the active store; nothing to restart.
Active {
/// Path the running key store was opened with.
database_path: String,
},
/// Pending config names a different path. The active store keeps serving
/// every read and write until a restart activates the pending path.
RestartRequired {
/// Path the running key store was opened with.
active_database_path: String,
/// Path the saved config will use after the next restart.
pending_database_path: String,
},
}

/// Classify the pending `virtual_keys.database_path` against the active
/// key store's startup path (virtual-keys-enterprise-readiness Req 4.2).
///
/// Used by every save path (API save, reload-from-disk, history restore)
/// to report the change consistently. Path comparison is
/// byte-for-byte on the trimmed string: no canonicalization, because the
/// active store is identified by the exact path it was opened with.
pub fn virtual_keys_database_path_status(
active_database_path: &str,
pending_database_path: &str,
) -> VirtualKeysDatabasePathStatus {
let pending = pending_database_path.trim();
let active = active_database_path.trim();
if pending == active {
VirtualKeysDatabasePathStatus::Active {
database_path: active.to_string(),
}
} else {
VirtualKeysDatabasePathStatus::RestartRequired {
active_database_path: active.to_string(),
pending_database_path: pending.to_string(),
}
}
}

/// True when the configuration carries any encrypted payload protected by
/// the master key: provider keys/secrets, the web-search key, and guardrail
/// provider keys (all share the one master key). OAuth/Copilot token blobs
/// live in separate stores and are deliberately out of scope.
fn config_has_encrypted_payloads(config: &Config) -> bool {
    config
        .providers
        .iter()
        .any(|provider| provider.has_encrypted_api_key() || provider.has_encrypted_api_secret())
        || config.web_search.as_ref().is_some_and(|web_search| {
            web_search
                .api_key_encrypted
                .as_deref()
                .is_some_and(secrets::is_encrypted_secret)
        })
        || config.guardrails.as_ref().is_some_and(|guardrails| {
            guardrails.providers.iter().any(|provider| {
                provider
                    .settings
                    .api_key_encrypted
                    .as_deref()
                    .is_some_and(secrets::is_encrypted_secret)
            })
        })
}

/// Count stored ciphertexts per master-key version (master-key-kms-rotation
/// Req 5.1). Walks the same encrypted-payload surface as
/// [`config_has_encrypted_payloads`] — provider `api_key_encrypted` /
/// `api_secret_encrypted`, the web-search key, guardrail provider keys,
/// the memory Qdrant key and the smart-routing Jev key — and, for each
/// blob, determines which retained key version decrypts it (current
/// first, then retained newest-first). Ciphertexts no version decrypts
/// (corrupt or foreign-key blobs) are not counted; they are already
/// surfaced separately as `undecryptable`. Never returns key material,
/// only version → count.
pub fn compute_version_counts(config: &Config) -> BTreeMap<u32, u64> {
    let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
    let mut record = |purpose: &str, ciphertext: &str| {
        if !secrets::is_encrypted_secret(ciphertext) {
            return;
        }
        if let Some(version) = secrets::decrypting_version_for(purpose, ciphertext) {
            *counts.entry(version).or_insert(0) += 1;
        }
    };

    for provider in &config.providers {
        // Both provider fields are sealed under the `provider_secret`
        // purpose (see `encrypt_provider_secret` and the decrypt loop in
        // `load_and_validate_config`).
        if let Some(ciphertext) = provider.api_key_encrypted.as_deref() {
            record("provider_secret", ciphertext);
        }
        if let Some(ciphertext) = provider.api_secret_encrypted.as_deref() {
            record("provider_secret", ciphertext);
        }
    }
    if let Some(ciphertext) = config
        .web_search
        .as_ref()
        .and_then(|web_search| web_search.api_key_encrypted.as_deref())
    {
        record("web_search_key", ciphertext);
    }
    if let Some(guardrails) = config.guardrails.as_ref() {
        for ciphertext in guardrails
            .providers
            .iter()
            .filter_map(|provider| provider.settings.api_key_encrypted.as_deref())
        {
            record("guardrail_key", ciphertext);
        }
    }
    // The memory Qdrant key and the smart-routing Jev key are sealed
    // under the `provider_secret` envelope purpose (the admin save path
    // encrypts them via `normalize_memory_qdrant_credentials` /
    // `normalize_smart_routing_credentials`; the decrypt sites are
    // `memory::config::MemoryQdrantConfig::resolve_api_key` and
    // `smart_routing::config::JevConfig::resolve_api_key`).
    if let Some(ciphertext) = config
        .memory
        .as_ref()
        .and_then(|memory| memory.qdrant.as_ref())
        .and_then(|qdrant| qdrant.api_key_encrypted.as_deref())
    {
        record("provider_secret", ciphertext);
    }
    if let Some(ciphertext) = config
        .smart_routing
        .jev
        .as_ref()
        .and_then(|jev| jev.api_key_encrypted.as_deref())
    {
        record("provider_secret", ciphertext);
    }
    counts
}

/// Count-aware prune over the CONFIG-held ciphertexts only (Req 3.3).
/// The startup path in `load_and_validate_config` deliberately does NOT
/// use this: it merges the out-of-config store references first (see
/// `secrets::collect_store_version_references`) because a config-only
/// count would prune versions whose only ciphertexts live in the token
/// files or the SQLite stores. Kept for tests and config-only callers.
pub fn prune_expired_versions_with_counts(
    config: &Config,
    retention_days: u32,
) -> Result<Vec<u32>, secrets::SecretError> {
    let counts = compute_version_counts(config);
    secrets::prune_expired_versions(retention_days, &counts)
}

/// Key-status snapshot for the resolved master key, served from the
/// secrets-module cache keyed on key-file generation plus the caller's
/// config generation so repeated reads never re-enumerate the config
/// (Req 5.1). KMS state mirrors `secrets.master_key.kms` — no key
/// material is ever included.
pub fn key_status_cached(
    config: &Config,
    config_generation: u64,
) -> Result<secrets::KeyStatus, secrets::SecretError> {
    let kms = secrets::KmsStatus {
        enabled: config.secrets.master_key.kms.enabled,
        key_id: config.secrets.master_key.kms.key_id.clone(),
        // Most recent KMS unwrap failure (error class only, never key
        // material) from the secrets module's per-path cache.
        last_error: secrets::last_kms_error(),
    };
    secrets::key_status_cached(
        config_generation,
        kms,
        config.secrets.master_key.retention_days,
        || compute_version_counts(config),
    )
}

pub fn load_and_validate_config(path: &Path) -> Result<Config, String> {
 // Check if file exists (21.1)
 if !path.exists() {
 return Err(format!(
 "Configuration file not found at expected path: {}",
 path.display()
 ));
 }

 // Read file
 let contents = std::fs::read_to_string(path)
 .map_err(|e| format!("Failed to read configuration file: {}", e))?;

 // Parse YAML (21.2)
 let mut config: Config =
 serde_yaml::from_str(&contents).map_err(|e| format!("Invalid YAML syntax: {}", e))?;

 // Req 3.3 (secrets-request-ledger-remediation): detect a master key that
 // was created fresh by this load while encrypted payloads already exist —
 // the signature of a lost or rotated master.key. Checked before any
 // decrypt call so the Fresh signal comes from the key creation itself.
 let has_encrypted_payloads = config_has_encrypted_payloads(&config);
 if has_encrypted_payloads {
 match secrets::load_or_create_master_key_with_status() {
 Ok((_, secrets::MasterKeyStatus::Fresh)) => {
 let data_dir = secrets::storage_dir_path()
 .map(|dir| dir.display().to_string())
 .unwrap_or_else(|_| "<unresolved data directory>".to_string());
 tracing::error!(
 data_dir = %data_dir,
 "A fresh master key was created but encrypted provider keys already exist in the \
 configuration. Those keys cannot be decrypted with the new key. Restore the \
 master.key backup into the data directory, or re-enter the provider keys in \
 the admin UI. Until then the affected providers are unavailable (undecryptable)."
 );
 }
 Ok(_) => {}
 Err(error) => {
 tracing::warn!(
 error = %error,
 "Could not load or create the master key while loading configuration"
 );
 }
 }
 }

 for provider in &mut config.providers {
 // Handle api_key
 provider.resolved_api_key = None;

 if let Some(encrypted) = provider.api_key_encrypted.as_deref() {
 match secrets::decrypt_provider_secret(encrypted) {
 Ok(decrypted) => provider.resolved_api_key = Some(decrypted),
 Err(error) => tracing::warn!(
 provider = %provider.name,
 error = %error,
 "Failed to decrypt provider API key — the master.key may be missing or \
 rotated; restore the master.key backup or re-enter the key (undecryptable)"
 ),
 }
 } else if let Some(api_key_env) = provider.api_key_env.as_deref() {
 if secrets::looks_like_plaintext_secret(api_key_env) {
 provider.resolved_api_key = Some(api_key_env.to_string());
 }
 }

 // Handle api_secret
 provider.resolved_api_secret = None;

 if let Some(encrypted) = provider.api_secret_encrypted.as_deref() {
 match secrets::decrypt_provider_secret(encrypted) {
 Ok(decrypted) => provider.resolved_api_secret = Some(decrypted),
 Err(error) => tracing::warn!(
 provider = %provider.name,
 error = %error,
 "Failed to decrypt provider API secret — the master.key may be missing or \
 rotated; restore the master.key backup or re-enter the secret (undecryptable)"
 ),
 }
 } else if let Some(api_secret_env) = provider.api_secret_env.as_deref() {
 if secrets::looks_like_plaintext_secret(api_secret_env) {
 provider.resolved_api_secret = Some(api_secret_env.to_string());
 }
 }
 }

    // Validate configuration (21.3, 21.4, 41.2, 41.4)
    config.validate().map_err(|errors| {
        let error_messages: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        format!(
            "Configuration validation failed:\n - {}",
            error_messages.join("\n - ")
        )
    })?;

    // Count-aware retention prune (Req 3.3): retired versions past the
    // configured window are pruned unless the just-loaded config still
    // stores ciphertext only they can decrypt. CONSERVATIVE by design: a
    // config-only count would see 0 references for versions whose only
    // ciphertexts live in the OAuth/Copilot token files, the virtual-key
    // store, config-history snapshots or TOTP seeds — pruning those at
    // startup would destroy them permanently. The out-of-config store
    // references are therefore gathered too, and when ANY store scan
    // fails or is unavailable the whole prune is skipped. Best-effort —
    // a prune failure never blocks startup or hot-reload.
    let retention_days = config.secrets.master_key.retention_days;
    match secrets::collect_store_version_references(&config) {
        Some(store_counts) => {
            let mut counts = compute_version_counts(&config);
            for (version, count) in store_counts {
                *counts.entry(version).or_insert(0) += count;
            }
            match secrets::prune_expired_versions(retention_days, &counts) {
                Ok(pruned_versions) => {
                    for version in &pruned_versions {
                        tracing::info!(
                            event = "master_key_version_pruned",
                            version = *version,
                            "Startup prune removed an expired retired master-key version"
                        );
                    }
                }
                Err(error) => tracing::warn!(
                    error = %error,
                    "Could not prune expired master-key versions while loading configuration"
                ),
            }
        }
        None => tracing::debug!(
            "Startup master-key prune skipped: an out-of-config secret store could not be scanned"
        ),
    }

    Ok(config)
}

pub(crate) fn default_bind_host() -> &'static str {
    #[cfg(feature = "tray")]
    {
        "127.0.0.1"
    }
    #[cfg(not(feature = "tray"))]
    {
        "0.0.0.0"
    }
}

fn rendered_config_template() -> String {
    let host = default_bind_host();
    if host == "0.0.0.0" {
        return DEFAULT_CONFIG_TEMPLATE.to_string();
    }

    let replacement = format!(
        "  host: \"{}\" # tray default: local-only bind so admin is credential-free; set 0.0.0.0 plus admin auth deliberately for LAN exposure",
        host
    );
    // Byte-exact replacement: preserve every other byte of the template,
    // including CRLF terminators and any missing final newline.
    let mut rendered = String::with_capacity(DEFAULT_CONFIG_TEMPLATE.len() + replacement.len());
    let mut replaced = false;
    for segment in DEFAULT_CONFIG_TEMPLATE.split_inclusive('\n') {
        let body = segment.trim_end_matches(['\r', '\n']);
        if body == DEFAULT_TEMPLATE_HOST_LINE {
            rendered.push_str(&replacement);
            rendered.push_str(&segment[body.len()..]);
            replaced = true;
        } else {
            rendered.push_str(segment);
        }
    }
    if replaced {
        rendered
    } else {
        tracing::warn!(
            "Default config template no longer contains the expected host line {:?} — writing unmodified template",
            DEFAULT_TEMPLATE_HOST_LINE
        );
        DEFAULT_CONFIG_TEMPLATE.to_string()
    }
}

pub fn bootstrap_config_if_missing(path: &Path) -> Result<bool, String> {
    if path.exists() {
        return Ok(false);
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create configuration directory: {}", e))?;
        }
    }

    std::fs::write(path, rendered_config_template())
        .map_err(|e| format!("Failed to create default configuration file: {}", e))?;

    Ok(true)
}

/// Staging path for [`atomic_write`]: same directory as the target
/// (same filesystem, so the final rename is atomic), unique per process
/// and call so concurrent saves never share a staging file.
fn atomic_write_temp_path(path: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let mut temp = path.as_os_str().to_owned();
    temp.push(format!(
        ".tmp-{}-{}",
        std::process::id(),
        SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    PathBuf::from(temp)
}

/// Atomic file replace (Req 18.1): write `contents` to `temp_path`
/// (same directory as the target, so the final rename is atomic),
/// fsync it, then rename it over `path`. A crash before the rename
/// leaves the previous file byte-identical; a failed write or rename
/// removes the staging file instead of leaving debris.
///
/// The rename retries up to [`ATOMIC_RENAME_ATTEMPTS`] times with a
/// short sleep between attempts: on Windows, `rename` over a
/// destination that is briefly open elsewhere (AV scanners, indexers,
/// a concurrent reader) fails with `PermissionDenied` even though the
/// caller holds no lock — the condition is transient, so the last
/// error is returned only after the bounded retries are exhausted.
fn atomic_write_via(path: &Path, temp_path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let mut file = match std::fs::File::create(temp_path) {
        Ok(file) => file,
        Err(error) => {
            let _ = std::fs::remove_file(temp_path);
            return Err(error);
        }
    };
    let result = std::io::Write::write_all(&mut file, contents).and_then(|()| file.sync_all());
    drop(file);
    if let Err(error) = result {
        let _ = std::fs::remove_file(temp_path);
        return Err(error);
    }
    let mut attempt = 1;
    loop {
        match std::fs::rename(temp_path, path) {
            Ok(()) => return Ok(()),
            Err(_) if attempt < ATOMIC_RENAME_ATTEMPTS => {
                // Transient Windows destination-open window: brief
                // backoff, then try the rename again.
                attempt += 1;
                std::thread::sleep(ATOMIC_RENAME_RETRY_DELAY);
            }
            Err(error) => {
                let _ = std::fs::remove_file(temp_path);
                return Err(error);
            }
        }
    }
}

/// Rename attempts in [`atomic_write_via`] before the last error is
/// surfaced (bounded retry for transient Windows `PermissionDenied`).
const ATOMIC_RENAME_ATTEMPTS: u32 = 3;

/// Delay between [`atomic_write_via`] rename attempts.
const ATOMIC_RENAME_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(50);

/// Atomic file replace with an auto-generated staging path in the
/// target's directory.
pub(crate) fn atomic_write(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    atomic_write_via(path, &atomic_write_temp_path(path), contents)
}

/// Persist `config` as YAML at `path` via an atomic temp-file+rename
/// (Req 18.1), so an interrupted save never truncates the previous
/// config file. Callers capture config-history bytes BEFORE calling
/// this (see admin `capture_before_overwrite_by`).
pub fn save_config(path: &Path, config: &Config) -> Result<(), String> {
    let yaml = serde_yaml::to_string(config)
        .map_err(|e| format!("Failed to serialize configuration: {}", e))?;

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create configuration directory: {}", e))?;
        }
    }

    atomic_write(path, yaml.as_bytes())
        .map_err(|e| format!("Failed to write configuration file: {}", e))
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;
    use std::io::Write;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct CapturedWriter(Arc<Mutex<Vec<u8>>>);

    impl Write for CapturedWriter {
        fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buffer);
            Ok(buffer.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    // Helper to create minimal valid config
    fn minimal_valid_config() -> Config {
        Config {
            security: Default::default(),
            server: ServerConfig {
                host: "0.0.0.0".to_string(),
                port: 8080,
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
                base_url: Some("https://api.openai.com/v1".to_string()),
                api_key_env: None, // No env var required for test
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
 name: "test-group".to_string(),
 version_fallback_enabled: false,
 compression: None,
 memory: None,
 structured_output: None,
 max_output_tokens: None,
 models: vec![ProviderModel {
                    weight: 1,
                    provider: "test-provider".to_string(),
                    model: "gpt-4".to_string(),
                    cost_per_million_input_tokens: 10.0,
                    cost_per_million_output_tokens: 30.0,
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
            prompt_library: Default::default(),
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
            quota_aware_routing: Default::default(),
            reasoning_compat: Default::default(),
            webhooks: Default::default(),
            opentelemetry: Default::default(),
            model_deprecations: Default::default(),
            performance_alerts: Default::default(),
            usage_anomaly_alerts: Default::default(),
config_history: Default::default(),
updates: Default::default(),
secrets: Default::default(),
        }
}

    #[test]
    fn smart_routing_unknown_group_keys_are_rejected() {
        let mut config = minimal_valid_config();
        config.smart_routing.model_group_overrides.insert(
            "missing-override".to_string(),
            crate::smart_routing::config::SmartRoutingOverride::default(),
        );
        config.smart_routing.budget_limits.insert(
            "missing-budget".to_string(),
            crate::smart_routing::config::BudgetLimits {
                hourly_limit_usd: Some(1.0),
                ..Default::default()
            },
        );

        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field == "smart_routing.model_group_overrides.missing-override"
        )));
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "smart_routing.budget_limits.missing-budget"
        )));
    }

    #[test]
    fn cache_aware_routing_hit_rate_boundaries_are_valid() {
        for hit_rate in [0.0, 1.0] {
            let mut config = minimal_valid_config();
            config.cache_aware_routing.enabled = true;
            config.cache_aware_routing.cost_sort_hit_rate = hit_rate;
            assert!(
                config.validate().is_ok(),
                "hit_rate {hit_rate} should be valid"
            );
        }
    }

    #[test]
    fn cache_aware_routing_hit_rate_out_of_range_is_rejected() {
        for hit_rate in [1.5, -0.1] {
            let mut config = minimal_valid_config();
            config.cache_aware_routing.enabled = true;
            config.cache_aware_routing.cost_sort_hit_rate = hit_rate;
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, .. }
                    if field == "cache_aware_routing.cost_sort_hit_rate"
                )),
                "hit_rate {hit_rate} should be rejected"
            );
        }
    }

    #[test]
    fn absent_cache_aware_routing_section_is_valid() {
        // Defaults from an absent section: disabled, valid hit rate.
        let config = minimal_valid_config();
        assert!(!config.cache_aware_routing.enabled);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn zero_stickiness_ttl_with_enabled_routing_is_allowed() {
        // ttl 0 = stickiness disabled; allowed even when enabled.
        let mut config = minimal_valid_config();
        config.cache_aware_routing.enabled = true;
        config.cache_aware_routing.stickiness_ttl_seconds = 0;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn absent_quota_aware_routing_section_is_valid() {
        // Defaults from an absent section: enabled, staleness 900, floor 0.10.
        let config = minimal_valid_config();
        assert!(config.quota_aware_routing.enabled);
        assert_eq!(config.quota_aware_routing.staleness_seconds, 900);
        assert!((config.quota_aware_routing.reserve_floor - 0.10).abs() < f32::EPSILON);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn quota_aware_routing_zero_staleness_is_rejected() {
        let mut config = minimal_valid_config();
        config.quota_aware_routing.staleness_seconds = 0;
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ValidationError::InvalidValue { field, .. }
                if field == "quota_aware_routing.staleness_seconds"
            )),
            "staleness_seconds 0 should be rejected"
        );
    }

    #[test]
    fn quota_aware_routing_reserve_floor_out_of_range_is_rejected() {
        for floor in [-0.1f32, 1.1] {
            let mut config = minimal_valid_config();
            config.quota_aware_routing.reserve_floor = floor;
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, .. }
                    if field == "quota_aware_routing.reserve_floor"
                )),
                "reserve_floor {floor} should be rejected"
            );
        }
    }

    // retry-failover-core-overhaul, Task 6: Retry-After wait bound.
    // **Validates: Requirements 3.7, 3.8**

    #[test]
    fn upstream_retry_after_max_wait_ms_boundaries_are_valid() {
        // 0 (disabled, default) and 60000 (cap) both pass validation.
        for wait_ms in [0u64, 60_000] {
            let mut config = minimal_valid_config();
            config.retry.upstream_retry_after_max_wait_ms = wait_ms;
            assert!(
                config.validate().is_ok(),
                "wait_ms {wait_ms} should be valid"
            );
        }
    }

    #[test]
    fn upstream_retry_after_max_wait_ms_above_cap_is_rejected() {
        let mut config = minimal_valid_config();
        config.retry.upstream_retry_after_max_wait_ms = 60_001;
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field == "retry.upstream_retry_after_max_wait_ms"
        )));
    }

    #[test]
    fn explicit_cache_breakpoint_boundaries_are_valid() {
        for max_breakpoints in [1u32, 4] {
            let mut config = minimal_valid_config();
            config.model_groups[0].models[0].cache_support =
                Some(PromptCacheSupport::Explicit { max_breakpoints });
            assert!(
                config.validate().is_ok(),
                "max_breakpoints {max_breakpoints} should be valid"
            );
        }
    }

    #[test]
    fn explicit_cache_breakpoints_out_of_range_are_rejected() {
        for max_breakpoints in [0u32, 5] {
            let mut config = minimal_valid_config();
            config.model_groups[0].models[0].cache_support =
                Some(PromptCacheSupport::Explicit { max_breakpoints });
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, .. }
                    if field
                        == "model_groups.test-group.models.gpt-4.cache_support.max_breakpoints"
                )),
                "max_breakpoints {max_breakpoints} should be rejected"
            );
        }
    }

    #[test]
    fn provider_model_context_and_duplicate_specializations_are_rejected() {
        let mut config = minimal_valid_config();
        let model = &mut config.model_groups[0].models[0];
        model.context_window = MAX_CONTEXT_WINDOW_TOKENS + 1;
        model.specializations = vec![
            crate::smart_routing::tier::TaskType::CodeGeneration,
            crate::smart_routing::tier::TaskType::CodeGeneration,
        ];

        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. } if field.ends_with(".context_window")
        )));
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. } if field.ends_with(".specializations")
        )));
    }

#[test]
fn provider_model_zero_and_plausible_context_windows_are_valid() {
    let mut config = minimal_valid_config();
    config.model_groups[0].models[0].context_window = 0;
    assert!(config.validate().is_ok());
    config.model_groups[0].models[0].context_window = 1_000_000;
    assert!(config.validate().is_ok());
}

#[test]
fn provider_zero_data_retention_flag_is_valid_in_both_states() {
    // ZDR attestation is a routing hint only — validation accepts the
    // flag set or unset, and an absent field deserializes to `false`
    // (spec fail-closed-zdr-enforcement; no new validation rules).
    for attested in [false, true] {
        let mut config = minimal_valid_config();
        config.providers[0].zero_data_retention = attested;
        assert!(
            config.validate().is_ok(),
            "zero_data_retention = {attested} should validate cleanly"
        );
    }

    let yaml = "name: \"openai\"\ntype: \"openai\"\nbase_url: \"https://api.openai.com/v1\"\ntimeout_seconds: 30\nmax_connections: 100\n";
    let provider: Provider = serde_yaml::from_str(yaml).unwrap();
    assert!(
        !provider.zero_data_retention,
        "absent zero_data_retention must default to false"
    );
}

    // --- CORS validation (black-october-security-hardening, Req 4.2) ---

    #[test]
    fn cors_wildcard_with_authorization_header_is_rejected() {
        let mut config = minimal_valid_config();
        config.cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string(), "Authorization".to_string()],
            allow_credentials: false,
        };
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::CorsWildcardWithCredentials { reason }
                if reason.contains("Authorization")
        )));
    }

    #[test]
    fn cors_wildcard_with_allow_credentials_is_rejected() {
        let mut config = minimal_valid_config();
        config.cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: true,
        };
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::CorsWildcardWithCredentials { reason }
            if reason.contains("allow_credentials")
        )));
    }

    /// C11: a literal `"*"` in allowed_headers covers Authorization, so a
    /// wildcard origin plus wildcard headers must be rejected as an
    /// Authorization-exposing combo.
    #[test]
    fn cors_wildcard_origin_with_wildcard_headers_is_rejected() {
        let mut config = minimal_valid_config();
        config.cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["*".to_string()],
            allow_credentials: false,
        };
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::CorsWildcardWithCredentials { reason }
            if reason.contains("Authorization")
        )));
    }

    #[test]
    fn cors_explicit_origins_with_authorization_are_valid() {
        let mut config = minimal_valid_config();
        config.cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["http://localhost:3000".to_string()],
            allowed_methods: vec!["GET".to_string(), "POST".to_string()],
            allowed_headers: vec!["Content-Type".to_string(), "Authorization".to_string()],
            allow_credentials: true,
        };
        assert!(config.validate().is_ok());
    }

    #[test]
    fn cors_wildcard_alone_without_auth_combo_is_valid() {
        let mut config = minimal_valid_config();
        config.cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        };
        assert!(config.validate().is_ok());
    }

    #[test]
    fn cors_empty_default_origins_are_valid() {
        // New default (Req 4.1): empty allowed_origins, no CORS headers emitted.
        let config = minimal_valid_config();
        assert!(config.cors.allowed_origins.is_empty());
        assert!(config.validate().is_ok());
    }

            #[test]
fn cors_disabled_wildcard_auth_combo_is_not_flagged() {
    // Validation only guards enabled CORS; a disabled section is inert.
    let mut config = minimal_valid_config();
    config.cors = CorsConfig {
        enabled: false,
        allowed_origins: vec!["*".to_string()],
        allowed_methods: vec!["GET".to_string()],
        allowed_headers: vec!["Authorization".to_string()],
        allow_credentials: true,
    };
    assert!(config.validate().is_ok());
}

    #[test]
    fn provider_model_accepted_efforts_valid_values_pass() {
        let mut config = minimal_valid_config();
        config.model_groups[0].models[0].accepted_efforts = Some(
            ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert!(config.validate().is_ok());

        config.model_groups[0].models[0].accepted_efforts =
            Some(vec![" High ".to_string(), "XHIGH".to_string()]);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn provider_model_accepted_efforts_invalid_value_is_rejected() {
        let mut config = minimal_valid_config();
        config.model_groups[0].models[0].accepted_efforts =
            Some(vec!["high".to_string(), "ultra".to_string()]);
        let errors = config.validate().unwrap_err();
        let error = errors
            .iter()
            .find_map(|e| match e {
                ValidationError::InvalidValue { field, value, expected } => Some((
                    field.as_str(),
                    value.as_str(),
                    expected.as_str(),
                )),
                _ => None,
            })
            .expect("expected an InvalidValue error");
        assert!(
            error.0.contains("models.gpt-4.accepted_efforts"),
            "field should name the model: {}",
            error.0
        );
        assert_eq!(error.1, "ultra");
        for effort in ["none", "minimal", "low", "medium", "high", "xhigh", "max"] {
            assert!(error.2.contains(effort), "expected set should list {effort}");
        }
    }

    #[test]
    fn provider_model_accepted_efforts_empty_list_is_rejected() {
        let mut config = minimal_valid_config();
        config.model_groups[0].models[0].accepted_efforts = Some(vec![]);
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field.contains("models.gpt-4.accepted_efforts")
        )));
    }

// --- routing-failover-remediation, F-01/F-20/F-33: routing config
// validation ranges ---

            #[test]
            fn circuit_breaker_empty_backoff_sequence_is_rejected() {
            let mut config = minimal_valid_config();
            config.circuit_breaker.backoff_sequence_seconds = vec![];
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "circuit_breaker.backoff_sequence_seconds"
            )));
}

            #[test]
            fn circuit_breaker_backoff_value_zero_is_rejected() {
            let mut config = minimal_valid_config();
            config.circuit_breaker.backoff_sequence_seconds = vec![5, 0, 10];
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "circuit_breaker.backoff_sequence_seconds[1]"
            )));
}

            #[test]
            fn circuit_breaker_backoff_value_above_3600_is_rejected() {
            let mut config = minimal_valid_config();
            config.circuit_breaker.backoff_sequence_seconds = vec![5, 3601];
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "circuit_breaker.backoff_sequence_seconds[1]"
            )));
}

            #[test]
            fn circuit_breaker_failure_threshold_zero_is_rejected() {
            let mut config = minimal_valid_config();
            config.circuit_breaker.failure_threshold = 0;
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "circuit_breaker.failure_threshold"
            )));
}

            #[test]
            fn circuit_breaker_success_threshold_zero_is_rejected() {
            let mut config = minimal_valid_config();
            config.circuit_breaker.success_threshold = 0;
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "circuit_breaker.success_threshold"
            )));
}

            #[test]
            fn retry_max_retries_per_provider_above_ten_is_rejected() {
            let mut config = minimal_valid_config();
            config.retry.max_retries_per_provider = 11;
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "retry.max_retries_per_provider"
            )));
}

            #[test]
            fn retry_backoff_value_zero_is_rejected() {
            let mut config = minimal_valid_config();
            config.retry.backoff_sequence_seconds = vec![1, 0, 4];
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "retry.backoff_sequence_seconds[1]"
            )));
}

            #[test]
            fn retry_backoff_value_above_3600_is_rejected() {
            let mut config = minimal_valid_config();
            config.retry.backoff_sequence_seconds = vec![1, 3601];
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "retry.backoff_sequence_seconds[1]"
            )));
}

            #[test]
            fn provider_ttfb_greater_than_total_is_rejected() {
            let mut config = minimal_valid_config();
            config.providers[0].ttfb_timeout_seconds = Some(30);
            config.providers[0].total_timeout_seconds = Some(10);
            let errors = config.validate().unwrap_err();
            assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "providers.test-provider.ttfb_timeout_seconds"
            )));
}

#[test]
fn provider_ttfb_less_or_equal_total_is_valid() {
    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(10);
    config.providers[0].total_timeout_seconds = Some(30);
    assert!(config.validate().is_ok());

    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(30);
    config.providers[0].total_timeout_seconds = Some(30);
    assert!(config.validate().is_ok());
}

/// F-33 (review finding): with no explicit total timeout, TTFB is compared
/// against the effective fallback (legacy `timeout_seconds` when non-default,
/// else 300s) — a ttfb of 400 can never reach the total-timeout path.
#[test]
fn provider_ttfb_above_effective_default_total_is_rejected() {
    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(400);
    config.providers[0].total_timeout_seconds = None;
    config.providers[0].timeout_seconds = 30;
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "providers.test-provider.ttfb_timeout_seconds"
    )));
}

#[test]
fn provider_ttfb_below_effective_default_total_is_valid() {
    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(10);
    config.providers[0].total_timeout_seconds = None;
    config.providers[0].timeout_seconds = 30;
    assert!(config.validate().is_ok());
}

/// The effective-fallback comparison honours a non-default legacy
/// `timeout_seconds` the same way `effective_total_timeout` does.
#[test]
fn provider_ttfb_above_non_default_legacy_total_is_rejected() {
    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(60);
    config.providers[0].total_timeout_seconds = None;
    config.providers[0].timeout_seconds = 45;
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "providers.test-provider.ttfb_timeout_seconds"
    )));

    let mut config = minimal_valid_config();
    config.providers[0].ttfb_timeout_seconds = Some(45);
    config.providers[0].total_timeout_seconds = None;
    config.providers[0].timeout_seconds = 45;
    assert!(config.validate().is_ok());
}

// --- Master-key rotation config validation (master-key-kms-rotation,
// Req 3.1, 4.1, 4.3) ---

#[test]
fn secrets_master_key_defaults_retention_30_kms_disabled() {
    let config = minimal_valid_config();
    assert_eq!(config.secrets.master_key.retention_days, 30);
    assert!(!config.secrets.master_key.kms.enabled);
    assert_eq!(config.secrets.master_key.kms.key_id, "");
    assert!(config.validate().is_ok());
}

#[test]
fn secrets_master_key_section_serde_defaults_when_partial() {
    let yaml = r#"
master_key:
  retention_days: 7
"#;
    let secrets: SecretsConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(secrets.master_key.retention_days, 7);
    assert!(!secrets.master_key.kms.enabled);
    assert_eq!(secrets.master_key.kms.key_id, "");
}

#[test]
fn secrets_master_key_kms_enabled_requires_key_id() {
    let mut config = minimal_valid_config();
    config.secrets.master_key.kms.enabled = true;
    config.secrets.master_key.kms.key_id = "   ".to_string();
    let errors = config.validate().unwrap_err();
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, expected, .. }
                if field == "secrets.master_key.kms.key_id"
                    && expected == "secrets.master_key.kms.key_id is required when secrets.master_key.kms.enabled is true"
        )),
        "expected the key_id-required error naming the knob, got: {errors:?}"
    );
}

#[test]
fn secrets_master_key_kms_enabled_with_key_id_is_valid() {
    let mut config = minimal_valid_config();
    config.secrets.master_key.kms.enabled = true;
    config.secrets.master_key.kms.key_id = "alias/obey-master".to_string();
    assert!(config.validate().is_ok());
}

#[test]
fn secrets_master_key_kms_compiled_out_is_rejected() {
    let mut kms = KmsConfig::default();
    kms.enabled = true;
    kms.key_id = "alias/obey-master".to_string();
    let error = validate_master_key_kms(&kms, false).unwrap_err();
    assert!(
        matches!(
            &error,
            ValidationError::InvalidValue { expected, .. }
                if expected == "KMS support not compiled in"
        ),
        "expected the compiled-out error, got: {error:?}"
    );
    assert!(validate_master_key_kms(&kms, true).is_ok());
}

#[test]
fn secrets_master_kms_disabled_ignores_key_id() {
    let mut kms = KmsConfig::default();
    kms.key_id = " ".to_string();
    assert!(validate_master_key_kms(&kms, false).is_ok());
}

/// R1b finding 7: `retention_days` must be 1..=3650; 0 would prune a
/// retired version in the same rotation and anything beyond 10 years
/// defeats rotation hygiene. The error names the knob and the range.
#[test]
fn secrets_master_key_retention_days_range_is_enforced() {
    let mut config = minimal_valid_config();
    config.secrets.master_key.retention_days = 0;
    let errors = config.validate().unwrap_err();
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, expected, .. }
            if field == "secrets.master_key.retention_days"
            && expected == "secrets.master_key.retention_days must be between 1 and 3650 days"
        )),
        "expected the retention-range error naming the knob, got: {errors:?}"
    );

    let mut config = minimal_valid_config();
    config.secrets.master_key.retention_days = 3651;
    assert!(
        config.validate().is_err(),
        "retention beyond 10 years must be rejected"
    );

    let mut config = minimal_valid_config();
    config.secrets.master_key.retention_days = 3650;
    assert!(config.validate().is_ok());
    config.secrets.master_key.retention_days = 1;
    assert!(config.validate().is_ok());
}

// --- Webhook config validation (budget-alerts-unified-webhooks,
// Req 3.1-3.3, 1.8) ---

#[test]
fn webhooks_absent_section_defaults_to_empty_and_validates() {
    let config = minimal_valid_config();
    assert!(config.webhooks.endpoints.is_empty());
    assert!(config.webhooks.allowed_private_hosts.is_empty());
    assert!(config.validate().is_ok());
}

#[test]
fn webhooks_section_serde_round_trips() {
    let yaml = r#"
endpoints:
  - url: "https://hooks.example.com/alerts"
    secret: "whsec_example"
    events: ["budget.warning", "budget.exhausted", "budget.reset"]
  - url: "https://hooks.example.com/all"
allowed_private_hosts: ["hooks.internal"]
"#;
    let webhooks: WebhooksConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(
        webhooks,
        WebhooksConfig {
            endpoints: vec![
                WebhookEndpoint {
                    url: "https://hooks.example.com/alerts".to_string(),
                    secret: Some("whsec_example".to_string()),
                    events: Some(vec![
                        BudgetEventType::BudgetWarning,
                        BudgetEventType::BudgetExhausted,
                        BudgetEventType::BudgetReset,
                    ]),
                },
                WebhookEndpoint {
                    url: "https://hooks.example.com/all".to_string(),
                    secret: None,
                    events: None,
                },
            ],
            allowed_private_hosts: vec!["hooks.internal".to_string()],
        }
    );

    // Round-trip: serialize → deserialize is identity, and event names
    // serialize as the exact wire strings receivers match on.
    let serialized = serde_yaml::to_string(&webhooks).unwrap();
    assert!(serialized.contains("budget.warning"));
    assert!(serialized.contains("budget.exhausted"));
    assert!(serialized.contains("budget.reset"));
    let reparsed: WebhooksConfig = serde_yaml::from_str(&serialized).unwrap();
    assert_eq!(reparsed, webhooks);
}

#[test]
fn webhooks_unknown_event_name_rejected() {
    let yaml = r#"
endpoints:
 - url: "https://hooks.example.com/alerts"
   events: ["budget.exploded"]
"#;
    assert!(serde_yaml::from_str::<WebhooksConfig>(yaml).is_err());
}

#[test]
fn webhooks_forecast_event_in_default_filter_and_explicit_round_trip() {
    // Unset endpoint filters subscribe to every event type, including
    // budget.forecast.warning (spend-pace-forecasting, Req 3.1).
    let yaml = r#"
endpoints:
 - url: "https://hooks.example.com/alerts"
   events: ["budget.forecast.warning"]
 - url: "https://hooks.example.com/all"
    "#;
    let webhooks: WebhooksConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(
        webhooks.endpoints,
        vec![
            WebhookEndpoint {
                url: "https://hooks.example.com/alerts".to_string(),
                secret: None,
                events: Some(vec![BudgetEventType::BudgetForecastWarning]),
            },
            WebhookEndpoint {
                url: "https://hooks.example.com/all".to_string(),
                secret: None,
                events: None,
            },
        ]
    );

    // Round-trip: serialize → deserialize is identity, and the forecast
    // event name serializes as the exact wire string receivers match on.
    let serialized = serde_yaml::to_string(&webhooks).unwrap();
    assert!(serialized.contains("budget.forecast.warning"));
    let reparsed: WebhooksConfig = serde_yaml::from_str(&serialized).unwrap();
    assert_eq!(reparsed, webhooks);
}

#[test]
fn webhooks_unknown_forecast_event_variant_rejected() {
    let yaml = r#"
endpoints:
 - url: "https://hooks.example.com/alerts"
   events: ["budget.forecast.exhausted"]
    "#;
    assert!(serde_yaml::from_str::<WebhooksConfig>(yaml).is_err());
}

#[test]
fn webhooks_invalid_url_rejected() {
    let mut config = minimal_valid_config();
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "not a url".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));
}

#[test]
fn webhooks_http_url_rejected_unless_exact_host_allowlisted() {
    // Plain http, no allowlist.
    let mut config = minimal_valid_config();
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));

    // Substring/suffix host entries are NOT exact matches.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("hooks.internal.example.com".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));
}

#[test]
fn webhooks_http_url_accepted_when_exact_host_allowlisted() {
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("hooks.internal".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());

    // https URLs remain valid with or without an allowlist entry.
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "https://hooks.example.com/alerts".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());
}

#[test]
fn webhooks_allowlist_matching_is_case_insensitive() {
    // Uppercase YAML allowlist entry + matching-case (lowercase) URL
    // host is accepted — parity with delivery-time eq_ignore_ascii_case.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("HOOKS.INTERNAL".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());

    // Mixed-case host NOT in the (case-differing) list is rejected.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("hooks.internal".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://Hooks.Other:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));
}

#[test]
fn webhooks_private_literal_ip_https_url_rejected_unless_allowlisted() {
    // https + private literal v4: rejected without an allowlist entry.
    for url in [
        "https://127.0.0.1/hook",
        "https://10.0.0.5/x",
        "https://192.168.1.20/x",
        "https://169.254.169.254/latest/meta-data",
        "https://100.64.0.1/x",
        "https://0.0.0.0/x",
        "https://255.255.255.255/x",
        "https://224.0.0.1/x",
    ] {
        let mut config = minimal_valid_config();
        config.webhooks.endpoints.push(WebhookEndpoint {
            url: url.to_string(),
            secret: None,
            events: None,
        });
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ValidationError::InvalidValue { field, .. }
                if field == "webhooks.endpoints[0].url"
            )),
            "private literal host must be rejected: {url}"
        );
    }

    // IPv6 literal private (the URL lib keeps brackets in host_str):
    // rejected unless the bracketed form is allowlisted — fail-closed.
    let mut config = minimal_valid_config();
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "https://[::1]/x".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));

    // Allowlisted bracketed v6 form is accepted.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("[::1]".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "https://[::1]/x".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());

    // Public literal IP stays valid.
    let mut config = minimal_valid_config();
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "https://8.8.8.8/hook".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());
}

#[test]
fn webhooks_trailing_dot_host_requires_exact_allowlist_entry() {
    // `hooks.internal.` (trailing dot) is a distinct hostname from
    // `hooks.internal`; only an exact allowlist entry permits it.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("hooks.internal".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal.:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));

    // The exact trailing-dot entry itself does permit it.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("hooks.internal.".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://hooks.internal.:8080/alerts".to_string(),
        secret: None,
        events: None,
    });
    assert!(config.validate().is_ok());
}

#[test]
fn webhooks_userinfo_url_rejected() {
    // http://allowed@evil/ — userinfo is not the host; the effective
    // host is `evil`, which is not allowlisted, so plain http fails.
    let mut config = minimal_valid_config();
    config
        .webhooks
        .allowed_private_hosts
        .push("allowed".to_string());
    config.webhooks.endpoints.push(WebhookEndpoint {
        url: "http://allowed@evil/hook".to_string(),
        secret: None,
        events: None,
    });
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "webhooks.endpoints[0].url"
    )));
}

#[test]
fn budget_alert_threshold_percent_bounds_are_validated() {
    for threshold in [0u8, 101] {
        let mut config = minimal_valid_config();
        config.providers[0].budget = Some(ProviderBudgetConfig {
            limit_usd: 50.0,
            reset_policy: None,
            alert_threshold_percent: Some(threshold),
        });
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ValidationError::InvalidValue { field, .. }
                if field == "providers.test-provider.budget.alert_threshold_percent"
            )),
            "threshold {threshold} should be rejected"
        );
    }

    for threshold in [1u8, 100] {
        let mut config = minimal_valid_config();
        config.providers[0].budget = Some(ProviderBudgetConfig {
            limit_usd: 50.0,
            reset_policy: None,
            alert_threshold_percent: Some(threshold),
        });
        assert!(
            config.validate().is_ok(),
            "threshold {threshold} should be valid"
        );
    }
}

    // Context Overflow Management, Task 1.3: validation of the new
    // ContextConfig overflow fields. **Validates: Requirements US-2, US-3**

    fn context_overflow_error_fields(config: &Config) -> Vec<String> {
        config
            .validate()
            .expect_err("config should be invalid")
            .iter()
            .filter_map(|error| match error {
                ValidationError::InvalidValue { field, .. } if field.starts_with("context.") => {
                    Some(field.clone())
                }
                _ => None,
            })
            .collect()
    }

    #[test]
    fn context_overflow_defaults_are_valid() {
        let config = minimal_valid_config();
        assert!(!config.context.proactive_enforcement);
        assert_eq!(config.context.overflow_policy, "reduce");
        assert_eq!(config.context.reduction_strategy, "remove_oldest");
        assert!(config.validate().is_ok());
    }

    #[test]
    fn context_overflow_policy_values_are_validated() {
        for policy in [
            "reject",
            "route_larger_context",
            "reduce",
            "route_then_reduce",
        ] {
            let mut config = minimal_valid_config();
            config.context.overflow_policy = policy.to_string();
            assert!(config.validate().is_ok(), "policy {policy} should be valid");
        }

        let mut config = minimal_valid_config();
        config.context.overflow_policy = "explode".to_string();
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.overflow_policy".to_string()]
        );
    }

    #[test]
    fn context_reduction_strategy_values_are_validated() {
        for strategy in ["remove_oldest", "sliding_window", "clear_tools_then_remove"] {
            let mut config = minimal_valid_config();
            config.context.reduction_strategy = strategy.to_string();
            assert!(
                config.validate().is_ok(),
                "strategy {strategy} should be valid"
            );
        }

        let mut config = minimal_valid_config();
        config.context.reduction_strategy = "compress".to_string();
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.reduction_strategy".to_string()]
        );
    }

    #[test]
    fn context_summarize_then_trim_requires_summarize_model() {
        let mut config = minimal_valid_config();
        config.context.reduction_strategy = "summarize_then_trim".to_string();
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.summarize_model".to_string()]
        );

        config.context.summarize_model = Some("gpt-4o-mini".to_string());
        assert!(config.validate().is_ok());
    }

    #[test]
    fn context_summarize_target_must_be_strictly_below_trigger() {
        let mut config = minimal_valid_config();
        config.context.summarize_target_percent = 80;
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.summarize_target_percent".to_string()]
        );

        let mut config = minimal_valid_config();
        config.context.summarize_target_percent = 90;
        config.context.summarize_trigger_percent = 90;
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.summarize_target_percent".to_string()]
        );
    }

    #[test]
    fn context_summarize_trigger_percent_must_be_in_range_1_to_100() {
        let mut config = minimal_valid_config();
        config.context.summarize_trigger_percent = 101;
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.summarize_trigger_percent".to_string()]
        );

        let mut config = minimal_valid_config();
        config.context.summarize_trigger_percent = 0;
        assert_eq!(
            context_overflow_error_fields(&config),
            vec!["context.summarize_trigger_percent".to_string()],
            "trigger=0 must be reported on the trigger field, not on target"
        );

        let mut config = minimal_valid_config();
        config.context.summarize_trigger_percent = 100;
        config.context.summarize_target_percent = 99;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_load_config_resolves_plaintext_provider_key_to_runtime_only() {
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        std::fs::write(
            &path,
            r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 100
"#,
        )
        .unwrap();

        let config = load_and_validate_config(&path).unwrap();
        assert_eq!(
            config.providers[0].resolved_api_key.as_deref(),
            Some("sk-test-12345678901234567890")
        );
        assert!(!config.first_launch_completed);
        assert_eq!(config.tray, TrayConfig::default());
    }

#[test]
fn test_save_config_persists_tray_fields() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("nested").join("config.yaml");

    let mut config = minimal_valid_config();
    config.first_launch_completed = true;
    config.tray = TrayConfig {
        show_notifications: false,
        auto_open_browser: false,
        splash_duration_ms: 1500,
    };

    save_config(&path, &config).unwrap();

    let reloaded = load_and_validate_config(&path).unwrap();
    assert!(reloaded.first_launch_completed);
    assert_eq!(reloaded.tray, config.tray);
}

/// Req 25.6 (F-50): `tray.splash_duration_ms` has an upper bound so a
/// huge value cannot stall first-launch boot.
#[test]
fn tray_startup_integrity_splash_duration_above_bound_is_rejected() {
    let mut config = minimal_valid_config();
    config.tray.splash_duration_ms = MAX_SPLASH_DURATION_MS + 1;

    let errors = config.validate().unwrap_err();
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. } if field == "tray.splash_duration_ms"
        )),
        "expected a tray.splash_duration_ms bound error, got: {errors:?}"
    );
}

/// Req 25.6 (F-50): the exact bound stays valid (<= 30,000 ms).
#[test]
fn tray_startup_integrity_splash_duration_at_bound_is_accepted() {
    let mut config = minimal_valid_config();
    config.tray.splash_duration_ms = MAX_SPLASH_DURATION_MS;

    assert!(config.validate().is_ok());
}

/// Req 18.1: `save_config` writes via a same-directory temp file plus
/// rename, so a successful save leaves no staging debris behind and
/// the final file holds the full serialized config.
#[test]
fn test_save_config_writes_atomically_and_leaves_no_temp_file() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("config.yaml");

    let config = minimal_valid_config();
    save_config(&path, &config).unwrap();

    let entries: Vec<_> = std::fs::read_dir(tempdir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        vec!["config.yaml".to_string()],
        "atomic save must rename the temp file into place, not leave debris"
    );

    let reloaded = load_and_validate_config(&path).unwrap();
    assert_eq!(reloaded.providers[0].name, "test-provider");
}

/// Req 18.1: an interrupted save (temp write fails) must leave the
/// previous config file byte-identical — the target is only ever
/// replaced by a successful rename, never by a partial write.
#[test]
fn test_save_config_interrupted_save_leaves_prior_config_intact() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("config.yaml");

    let original = minimal_valid_config();
    save_config(&path, &original).unwrap();
    let original_bytes = std::fs::read(&path).unwrap();

    // Simulate an interrupted save at the staging-file level: hand the
    // helper a staging path that cannot be created (its parent is a
    // file), so the failure happens before the target is touched.
    let blocked_temp = path.with_file_name("blocked.tmp");
    std::fs::write(&blocked_temp, b"not-a-directory").unwrap();
    let blocked = blocked_temp.join("staging.yaml");
    let staged = atomic_write_via(&path, &blocked, b"partial write that must never land").unwrap_err();
    assert!(
        staged.raw_os_error().is_some(),
        "expected the staging write to fail, got {staged:?}"
    );
    std::fs::remove_file(&blocked_temp).unwrap();

    // A failed rename also cleans up its staging file: the target path
    // is occupied by a non-empty directory, which `rename` cannot
    // replace, so the write succeeds but the publish step fails.
    let dir_target = tempdir.path().join("config-dir");
    std::fs::create_dir(&dir_target).unwrap();
    std::fs::write(dir_target.join("marker"), b"keep").unwrap();
    let staged_for_dir = dir_target.join("staging.yaml");
    assert!(atomic_write_via(&dir_target, &staged_for_dir, b"replacement").is_err());
    assert!(!staged_for_dir.exists(), "failed publish must remove the staging file");
    assert_eq!(std::fs::read(dir_target.join("marker")).unwrap(), b"keep");

    // The prior config survives byte-for-byte and still parses.
    assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
    let reloaded = load_and_validate_config(&path).unwrap();
    assert_eq!(reloaded.providers[0].name, "test-provider");
}

/// Req 3.3: a fresh master key created while encrypted payloads exist in
/// config must surface the regeneration signal — the loaded providers stay
/// undecryptable (resolved key None) rather than silently configured.
#[test]
fn test_fresh_master_key_with_encrypted_payloads_leaves_keys_undecryptable() {
 let scoped = crate::secrets::test_support::scoped_data_dir();
 let tempdir = tempfile::tempdir().unwrap();
 let path = tempdir.path().join("config.yaml");

 let mut config = minimal_valid_config();
 let encrypted = secrets::encrypt_provider_secret("sk-fresh-key-signal-test-value").unwrap();
 config.providers[0].api_key_env = None;
 config.providers[0].api_key_encrypted = Some(encrypted.clone());
 config.providers[0].resolved_api_key = None;
 save_config(&path, &config).unwrap();

 // Rotate the master key: delete the live one so the next load creates a
 // fresh key while the encrypted payload is already stored in config.
 let key_path = secrets::master_key_path().unwrap();
 std::fs::remove_file(&key_path).unwrap();
 crate::secrets::test_support::reset_master_key_cache();

 let loaded = load_and_validate_config(&path).unwrap();
 assert!(
 loaded.providers[0].resolved_api_key.is_none(),
 "fresh master key must not decrypt the stored payload"
 );
 assert!(loaded.providers[0].has_undecryptable_api_key());
 assert!(!loaded.providers[0].has_api_key_configured());

 drop(scoped);
}

/// The fresh-master-key detection scan must cover every encrypted blob in
/// the config, not only provider keys/secrets: a web-search or guardrail
/// key must also trigger the regeneration signal.
#[test]
fn test_encrypted_payload_scan_covers_web_search_and_guardrail_keys() {
 let mut config = minimal_valid_config();
 assert!(
 !config_has_encrypted_payloads(&config),
 "no encrypted payloads configured"
 );

 // A non-encrypted value in the field is not a payload.
 config.web_search = Some(crate::web_search::config::WebSearchConfig {
 api_key_encrypted: Some("not-encrypted".to_string()),
 ..Default::default()
 });
 assert!(!config_has_encrypted_payloads(&config));

 let encrypted = secrets::encrypt_for_purpose("web_search_key", "tavily-key-value").unwrap();
 config.web_search.as_mut().unwrap().api_key_encrypted = Some(encrypted.clone());
 assert!(
 config_has_encrypted_payloads(&config),
 "web_search.api_key_encrypted must be in scope"
 );

 config.web_search = None;
 config.guardrails = Some(GuardrailConfig {
 providers: vec![crate::guardrail::config::GuardrailProviderConfig {
 name: "moderation".to_string(),
 provider_type: crate::guardrail::config::GuardrailProviderType::OpenaiModeration,
 failure_policy: crate::guardrail::config::FailurePolicy::FailClose,
 timeout_seconds: 5,
 settings: crate::guardrail::config::ProviderSettings {
 api_key_encrypted: Some(encrypted.clone()),
 ..Default::default()
 },
 }],
 ..Default::default()
 });
 assert!(
 config_has_encrypted_payloads(&config),
 "guardrails providers settings.api_key_encrypted must be in scope"
 );

 // Provider blobs still count on their own.
 config.web_search = None;
 config.guardrails = None;
 config.providers[0].api_key_encrypted = Some(encrypted);
 assert!(config_has_encrypted_payloads(&config));
}

/// End-to-end: a fresh master key created while only a web-search key is
/// encrypted still enters the regeneration-detection branch (the payload
/// stays undecryptable after load).
#[test]
fn test_fresh_master_key_with_only_web_search_key_is_detected() {
 let scoped = crate::secrets::test_support::scoped_data_dir();
 let tempdir = tempfile::tempdir().unwrap();
 let path = tempdir.path().join("config.yaml");

 let mut config = minimal_valid_config();
 let encrypted = secrets::encrypt_for_purpose("web_search_key", "tavily-fresh-key-signal").unwrap();
 config.web_search = Some(crate::web_search::config::WebSearchConfig {
 backend: Some("tavily".to_string()),
 api_key_encrypted: Some(encrypted),
 ..Default::default()
 });
 save_config(&path, &config).unwrap();

 let key_path = secrets::master_key_path().unwrap();
 std::fs::remove_file(&key_path).unwrap();
 crate::secrets::test_support::reset_master_key_cache();

 let loaded = load_and_validate_config(&path).unwrap();
 let web_search = loaded.web_search.as_ref().unwrap();
 assert!(
 web_search.resolve_api_key().is_none(),
 "fresh master key must not decrypt the stored web-search payload"
 );

 drop(scoped);
}

/// master-key-kms-rotation Req 5.1: version counts aggregate every
/// encrypted payload surface (provider key/secret, web-search, guardrail)
/// per decrypting key version, across mixed versions.
#[test]
fn test_compute_version_counts_across_mixed_versions() {
 let scoped = crate::secrets::test_support::scoped_data_dir();

 // Two ciphertexts sealed under v1 (provider key + api secret).
 let mut config = minimal_valid_config();
 config.providers[0].api_key_encrypted = Some(secrets::encrypt_provider_secret("sk-v1-key-1").unwrap());
 config.providers[0].api_secret_encrypted =
 Some(secrets::encrypt_provider_secret("v1-secret-1").unwrap());

 // Rotate: one more provider ciphertext sealed under v2.
 let (v2, _) = crate::secrets::append_new_version().unwrap();
 let mut v2_provider = config.providers[0].clone();
 v2_provider.name = "v2-provider".to_string();
 v2_provider.api_key_encrypted = Some(secrets::encrypt_provider_secret("sk-v2-key-1").unwrap());
 v2_provider.api_secret_encrypted = None;
 config.providers.push(v2_provider);

 let counts = compute_version_counts(&config);
 assert_eq!(counts.get(&1), Some(&2), "two v1 ciphertexts expected");
 assert_eq!(counts.get(&v2), Some(&1), "one v2 ciphertext expected");
 assert_eq!(counts.values().sum::<u64>(), 3);

 // Web-search and guardrail blobs join the count of their sealing
 // version (still v2 — the current version after rotation).
 config.web_search = Some(crate::web_search::config::WebSearchConfig {
 backend: Some("tavily".to_string()),
 api_key_encrypted: Some(secrets::encrypt_for_purpose("web_search_key", "tavily-key").unwrap()),
 ..Default::default()
 });
 config.guardrails = Some(GuardrailConfig {
 providers: vec![crate::guardrail::config::GuardrailProviderConfig {
 name: "moderation".to_string(),
 provider_type: crate::guardrail::config::GuardrailProviderType::OpenaiModeration,
 failure_policy: crate::guardrail::config::FailurePolicy::FailClose,
 timeout_seconds: 5,
 settings: crate::guardrail::config::ProviderSettings {
 api_key_encrypted: Some(
 secrets::encrypt_for_purpose("guardrail_key", "guardrail-key").unwrap(),
 ),
 ..Default::default()
 },
 }],
 ..Default::default()
 });

 let counts = compute_version_counts(&config);
 assert_eq!(counts.get(&v2), Some(&3), "web-search + guardrail blobs count on v2");

 // An undecryptable blob (fresh foreign ciphertext) is not counted
 // anywhere; it is surfaced separately as `undecryptable`.
 config.providers[0].api_key_encrypted = Some("enc-v2:provider_secret:AAAA:BBBB".to_string());
 let counts = compute_version_counts(&config);
 assert_eq!(counts.get(&1), Some(&1), "only the decryptable v1 blob remains counted");

 // R1b finding 1: the memory Qdrant key and the smart-routing Jev key
 // (sealed under `provider_secret`) join the count of their sealing
 // version — a rotation must not leave them on a retired version.
 config.memory = Some(crate::memory::MemoryConfig {
 qdrant: Some(crate::memory::MemoryQdrantConfig {
 api_key_encrypted: Some(secrets::encrypt_provider_secret("qdrant-count-key").unwrap()),
 ..Default::default()
 }),
 ..Default::default()
 });
 config.smart_routing.jev = Some(crate::smart_routing::config::JevConfig {
 api_key_encrypted: Some(secrets::encrypt_provider_secret("jev-count-key").unwrap()),
 ..Default::default()
 });
 let counts = compute_version_counts(&config);
 let current = crate::secrets::current_key_version().unwrap();
 assert_eq!(
 counts.get(&current),
 Some(&5),
 "v2 provider key + web-search + guardrail + qdrant + jev blobs all count on the current version: {counts:?}"
 );
 drop(scoped);
}

/// Req 5.1: the cached status wrapper reuses the enumeration for the same
/// config generation and re-enumerates when the generation moves.
#[test]
fn test_key_status_cached_by_config_generation() {
 let scoped = crate::secrets::test_support::scoped_data_dir();
 let config = minimal_valid_config();

 let first = key_status_cached(&config, 3).unwrap();
 let second = key_status_cached(&config, 3).unwrap();
 assert_eq!(first, second);
 assert_eq!(first.retention_days, 30);
 assert_eq!(first.current_version, crate::secrets::current_key_version().unwrap());

 let rotated = key_status_cached(&config, 4).unwrap();
 assert_eq!(rotated.current_version, first.current_version);
 drop(scoped);
}

/// Req 3.3 via key-status counts: the count-aware prune keeps a retired
/// version that still protects a stored ciphertext and prunes the stale
/// one (the time-only startup hook would have removed both).
#[test]
fn test_prune_with_counts_keeps_versions_protecting_configured_secrets() {
    let scoped = crate::secrets::test_support::scoped_data_dir();
    let key_path = secrets::master_key_path().unwrap();
    secrets::load_or_create_master_key().unwrap();

    // v1 seals a config blob that stays configured.
    let mut config = minimal_valid_config();
    config.providers[0].api_key_encrypted = Some(secrets::encrypt_provider_secret("sk-keep-v1").unwrap());

    // v2 seals nothing; v3 is current.
    crate::secrets::append_new_version().unwrap();
    crate::secrets::append_new_version().unwrap();

    // Age out both retired versions (retired_at = 1s past the epoch).
    let body = std::fs::read_to_string(&key_path)
        .map(|contents| contents.strip_prefix("obey-key-v1:").unwrap().to_string())
        .map(|json| {
            let mut body: serde_json::Value = serde_json::from_str(&json).unwrap();
            for version in body["versions"].as_array_mut().unwrap() {
                if version["retired_at"].is_null() {
                    continue;
                }
                version["retired_at"] = serde_json::json!(1);
            }
            serde_json::to_string(&body).unwrap()
        })
        .unwrap();
    std::fs::write(&key_path, format!("obey-key-v1:{body}")).unwrap();
    crate::secrets::test_support::reset_master_key_cache();

    let pruned = prune_expired_versions_with_counts(&config, 30).unwrap();
    assert_eq!(pruned, vec![2], "only the ciphertext-free version is pruned");
    assert_eq!(compute_version_counts(&config).get(&1), Some(&1));
    drop(scoped);
}

// Feature: ai-gateway, Property 11: API Key Storage
    // **Validates: Requirements 12.8, 19.2**
    proptest! {
        #[test]
        fn prop_api_keys_stored_as_env_var_names(
            api_key in "[A-Z_][A-Z0-9_]{0,50}",
            api_secret in "[A-Z_][A-Z0-9_]{0,50}",
        ) {
            // Property: For any configuration file, API keys shall be stored only as
            // environment variable names, never as literal values.

            let mut config = minimal_valid_config();

            // Set API key and secret as environment variable names
            config.providers[0].api_key_env = Some(api_key.clone());
            config.providers[0].api_secret_env = Some(api_secret.clone());

            // Serialize to YAML (simulating config file storage)
            let yaml = serde_yaml::to_string(&config).unwrap();

            // Verify that the YAML contains the env var names
            prop_assert!(yaml.contains(&api_key),
                "Config should contain env var name: {}", api_key);
            prop_assert!(yaml.contains(&api_secret),
                "Config should contain env var name: {}", api_secret);

            // Verify that the YAML does NOT contain literal API key patterns
            // Common API key patterns: sk-..., Bearer ..., etc.
            let literal_key_patterns = [
                "sk-[a-zA-Z0-9]{20,}",  // OpenAI style
                "Bearer [a-zA-Z0-9]{20,}",  // Bearer token
                "[a-f0-9]{32,}",  // Hex keys
                "AKIA[A-Z0-9]{16}",  // AWS access key
            ];

            for pattern in &literal_key_patterns {
                let re = regex::Regex::new(pattern).unwrap();
                prop_assert!(!re.is_match(&yaml),
                    "Config should not contain literal API key matching pattern: {}", pattern);
            }
        }

        #[test]
        fn prop_admin_auth_stored_as_env_var_names(
            username_env in "[A-Z_][A-Z0-9_]{0,50}",
            password_env in "[A-Z_][A-Z0-9_]{0,50}",
        ) {
            // Property: Admin credentials should also be stored as env var names

            let mut config = minimal_valid_config();
            config.admin.auth.enabled = true;
            config.admin.auth.username_env = Some(username_env.clone());
            config.admin.auth.password_env = Some(password_env.clone());

            // Serialize to YAML
            let yaml = serde_yaml::to_string(&config).unwrap();

            // Verify env var names are present
            prop_assert!(yaml.contains(&username_env),
                "Config should contain username env var: {}", username_env);
            prop_assert!(yaml.contains(&password_env),
                "Config should contain password env var: {}", password_env);

            // Verify no literal passwords (common patterns)
            let password_patterns = [
                r#"password:\s*"[^"]{8,}""#,  // Quoted password
                r#"password:\s*[a-zA-Z0-9]{8,}"#,  // Unquoted password
            ];

            for pattern in &password_patterns {
                let re = regex::Regex::new(pattern).unwrap();
                prop_assert!(!re.is_match(&yaml),
                    "Config should not contain literal password matching pattern: {}", pattern);
            }
        }

        #[test]
        fn prop_custom_headers_may_contain_env_refs(
            header_value in "[A-Z_][A-Z0-9_]{0,50}",
        ) {
            // Property: Custom headers can reference env vars but should not contain literal secrets

            let mut config = minimal_valid_config();
            config.providers[0].custom_headers.insert(
                "X-API-Key".to_string(),
                format!("${{{}}}", header_value)  // ${ENV_VAR} format
            );

            let yaml = serde_yaml::to_string(&config).unwrap();

            // Should contain the env var reference
            prop_assert!(yaml.contains(&header_value),
                "Config should contain env var reference: {}", header_value);
        }
    }

    // Feature: ai-gateway, Property 9: Configuration Validation Rejection
    // **Validates: Requirements 12.6, 12.7, 21.1-21.4, 41.2, 41.4, 41.5**
    proptest! {
        #[test]
        fn prop_invalid_port_rejected(port in prop::num::u16::ANY) {
            if port == 0 {
                let mut config = minimal_valid_config();
                config.server.port = port;

                let result = config.validate();
                prop_assert!(result.is_err(), "Port 0 should be rejected");
            }
        }

        #[test]
        fn prop_zero_timeout_rejected(timeout in prop::num::u64::ANY) {
            if timeout == 0 {
                let mut config = minimal_valid_config();
                config.server.request_timeout_seconds = timeout;

                let result = config.validate();
                prop_assert!(result.is_err(), "Zero timeout should be rejected");
            }
        }

        #[test]
        fn prop_no_providers_rejected(_dummy in prop::num::u8::ANY) {
            let mut config = minimal_valid_config();
            config.providers.clear();

            let result = config.validate();
            prop_assert!(result.is_err(), "Config with no providers should be rejected");
        }

        #[test]
        fn prop_empty_model_group_rejected(_dummy in prop::num::u8::ANY) {
            let mut config = minimal_valid_config();
            config.model_groups[0].models.clear();

            let result = config.validate();
            prop_assert!(result.is_err(), "Model group with no models should be rejected");
        }

        #[test]
        fn prop_missing_provider_field_rejected(_dummy in prop::num::u8::ANY) {
            let mut config = minimal_valid_config();
            config.model_groups[0].models[0].provider = String::new();

            let result = config.validate();
            prop_assert!(result.is_err(), "Model with empty provider should be rejected");
        }

        #[test]
        fn prop_missing_model_field_rejected(_dummy in prop::num::u8::ANY) {
            let mut config = minimal_valid_config();
            config.model_groups[0].models[0].model = String::new();

            let result = config.validate();
            prop_assert!(result.is_err(), "Model with empty model identifier should be rejected");
        }

        #[test]
        fn prop_valid_config_accepted(
            port in 1u16..=65535u16,
            timeout in 1u64..=3600u64,
        ) {
            let mut config = minimal_valid_config();
            config.server.port = port;
            config.server.request_timeout_seconds = timeout;

            let result = config.validate();
            prop_assert!(result.is_ok(), "Valid config should be accepted: {:?}", result);
        }
    }

    // Feature: openai-oauth-login, OAuth auth_method validation
    // **Validates: Requirements 6.1, 6.5**

    #[test]
    fn test_oauth_auth_method_rejected_for_non_openai_provider() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "bedrock".to_string();
        config.providers[0].region = Some("us-east-1".to_string());
        config.providers[0].auth_method = Some("oauth".to_string());

        let result = config.validate();
        assert!(
            result.is_err(),
            "auth_method 'oauth' on non-openai provider should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| match e {
                ValidationError::InvalidValue { field, value, .. } =>
                    field.contains("auth_method") && value == "oauth",
                _ => false,
            }),
"Should contain InvalidValue error for auth_method"
);
}

// Virtual-key database-path safety (virtual-keys-enterprise-readiness
// Req 4.2): a path change is restart-required, never silently applied.
// **Validates: Requirement 4.2**

#[test]
fn virtual_keys_blank_database_path_is_rejected() {
let mut config = minimal_valid_config();
config.virtual_keys.database_path = "  ".to_string();
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|error| matches!(
error,
ValidationError::InvalidValue { field, .. }
if field == "virtual_keys.database_path"
)),
"blank path must be rejected: {errors:?}"
);
}

#[test]
fn virtual_keys_default_database_path_is_accepted() {
let config = minimal_valid_config();
assert_eq!(config.virtual_keys.database_path, "./keys.db");
assert!(config.validate().is_ok());
}

#[test]
fn virtual_keys_database_path_status_reports_active_when_unchanged() {
let status = virtual_keys_database_path_status("./keys.db", "./keys.db");
assert_eq!(
status,
VirtualKeysDatabasePathStatus::Active {
database_path: "./keys.db".to_string(),
}
);
}

#[test]
fn virtual_keys_database_path_status_reports_restart_required_when_changed() {
let status = virtual_keys_database_path_status("./keys.db", "/var/lib/obey/keys.db");
assert_eq!(
status,
VirtualKeysDatabasePathStatus::RestartRequired {
active_database_path: "./keys.db".to_string(),
pending_database_path: "/var/lib/obey/keys.db".to_string(),
}
);
}

/// Save path: persisting a config that changes the path does NOT touch the
/// active store — the status classifier compares the pending value against
/// the startup path and reports restart-required.
#[test]
fn virtual_keys_database_path_save_reports_restart_required_and_keeps_active_store() {
let config_dir = std::env::temp_dir().join(format!(
"obey-vk-path-save-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let active_path = config_dir.join("keys-active.db");
let config_path = config_dir.join("config.yaml");
let active = active_path.to_string_lossy().into_owned();

// The active store file exists and holds data; a save that points the
// config elsewhere must not remove or move it.
std::fs::write(&active_path, b"active-store").unwrap();

let mut config = minimal_valid_config();
config.virtual_keys.database_path = config_dir.join("keys-pending.db").to_string_lossy().into_owned();
save_config(&config_path, &config).unwrap();

let reloaded = load_and_validate_config(&config_path).unwrap();
let status = virtual_keys_database_path_status(&active, &reloaded.virtual_keys.database_path);
assert!(
matches!(status, VirtualKeysDatabasePathStatus::RestartRequired { .. }),
"a saved path change must report restart-required"
);
// Active store untouched.
assert_eq!(std::fs::read(&active_path).unwrap(), b"active-store");
std::fs::remove_dir_all(&config_dir).ok();
}

/// Reload path: the same classification applies to a config reloaded from
/// disk — the pending value is visible, the active store still serves.
#[test]
fn virtual_keys_database_path_reload_reports_restart_required_and_keeps_active_store() {
let config_dir = std::env::temp_dir().join(format!(
"obey-vk-path-reload-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let active_path = config_dir.join("keys-active.db");
let config_path = config_dir.join("config.yaml");
let active = active_path.to_string_lossy().into_owned();
std::fs::write(&active_path, b"active-store").unwrap();

let mut config = minimal_valid_config();
config.virtual_keys.database_path = active.clone();
save_config(&config_path, &config).unwrap();
// Operator edits the file to point at a new store, then reloads.
config.virtual_keys.database_path = config_dir.join("keys-new.db").to_string_lossy().into_owned();
save_config(&config_path, &config).unwrap();

let reloaded = load_and_validate_config(&config_path).unwrap();
let status = virtual_keys_database_path_status(&active, &reloaded.virtual_keys.database_path);
assert!(
matches!(status, VirtualKeysDatabasePathStatus::RestartRequired { .. }),
"a reloaded path change must report restart-required"
);
assert_eq!(std::fs::read(&active_path).unwrap(), b"active-store");
std::fs::remove_dir_all(&config_dir).ok();
}

/// Restore path: a restored snapshot carrying a different path classifies
/// exactly like save/reload — restart-required, active store unchanged.
#[test]
fn virtual_keys_database_path_restore_reports_restart_required_and_keeps_active_store() {
let config_dir = std::env::temp_dir().join(format!(
"obey-vk-path-restore-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let active_path = config_dir.join("keys-active.db");
let active = active_path.to_string_lossy().into_owned();
std::fs::write(&active_path, b"active-store").unwrap();

// Snapshot config as it would be restored: pending path differs.
let mut snapshot = minimal_valid_config();
snapshot.virtual_keys.database_path = config_dir.join("keys-restored.db").to_string_lossy().into_owned();

let status = virtual_keys_database_path_status(&active, &snapshot.virtual_keys.database_path);
assert!(
matches!(status, VirtualKeysDatabasePathStatus::RestartRequired { .. }),
"a restored path change must report restart-required"
);
assert_eq!(std::fs::read(&active_path).unwrap(), b"active-store");
std::fs::remove_dir_all(&config_dir).ok();
}

/// Whitespace-only differences do not count as a change (trimmed
/// comparison), so operators are not told to restart for formatting.
#[test]
fn virtual_keys_database_path_status_trims_before_comparing() {
let status = virtual_keys_database_path_status("./keys.db", "  ./keys.db  ");
assert_eq!(
status,
VirtualKeysDatabasePathStatus::Active {
database_path: "./keys.db".to_string(),
}
);
}

// Streaming Reliability, Task 1.3: StreamingConfig validation
// **Validates: Requirements 7.4**

#[test]
fn valid_enabled_memory_config_is_accepted() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            auto_extract_enabled: true,
            auto_extract_provider: "test-provider".to_string(),
            auto_extract_model: "gpt-4o-mini".to_string(),
            ..Default::default()
        });

        assert!(config.validate().is_ok());
    }

    #[test]
    fn memory_local_validation_errors_are_aggregated_with_scoped_fields() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            database_path: " ".to_string(),
            max_injection_tokens: 10_001,
            auto_extract_enabled: true,
            auto_extract_provider: " ".to_string(),
            auto_extract_model: String::new(),
            auto_extract_min_turns: 0,
            auto_extract_timeout_seconds: 0,
            decay_schedule_hours: 0,
            max_memories_per_namespace: 0,
            ..Default::default()
        });

        let errors = config.validate().unwrap_err();
        let fields: Vec<&str> = errors
            .iter()
            .filter_map(|error| match error {
                ValidationError::InvalidValue { field, .. } if field.starts_with("memory.") => {
                    Some(field.as_str())
                }
                _ => None,
            })
            .collect();

        for field in [
            "memory.database_path",
            "memory.max_injection_tokens",
            "memory.auto_extract_provider",
            "memory.auto_extract_model",
            "memory.auto_extract_min_turns",
            "memory.auto_extract_timeout_seconds",
            "memory.decay_schedule_hours",
            "memory.max_memories_per_namespace",
        ] {
            assert!(fields.contains(&field), "missing {field}: {errors:?}");
        }
    }

    #[test]
    fn missing_memory_provider_references_are_rejected_at_field_level() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_provider: "missing-auto".to_string(),
            auto_extract_model: "extractor".to_string(),
            qdrant: Some(crate::memory::MemoryQdrantConfig {
                qdrant_url: "https://qdrant.example.com".to_string(),
                embedding_provider: "missing-embedding".to_string(),
                embedding_model: "embedder".to_string(),
                ..Default::default()
            }),
            ..Default::default()
        });

        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, value, .. }
                if field == "memory.auto_extract_provider" && value.contains("missing-auto")
        )));
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, value, .. }
                if field == "memory.qdrant.embedding_provider" && value == "missing-embedding"
        )));
    }

    #[test]
    fn invalid_memory_custom_pattern_is_reported_by_index_without_the_pattern() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            custom_sensitive_patterns: vec!["OK-[0-9]+".to_string(), "(?<hunter2".to_string()],
            ..Default::default()
        });

        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, value, .. }
                if field == "memory.custom_sensitive_patterns[1]"
                    && value == "is not a valid regular expression"
        )), "{errors:?}");
        assert!(!format!("{errors:?}").contains("hunter2"));
    }

    fn memory_guardrail_provider(
        name: &str,
        provider_type: crate::guardrail::config::GuardrailProviderType,
    ) -> crate::guardrail::config::GuardrailProviderConfig {
        crate::guardrail::config::GuardrailProviderConfig {
            name: name.to_string(),
            provider_type,
            failure_policy: crate::guardrail::config::FailurePolicy::FailClose,
            timeout_seconds: 5,
            settings: crate::guardrail::config::ProviderSettings {
                endpoint: Some("https://presidio.example.com/analyze".to_string()),
                entities: vec!["EMAIL_ADDRESS".to_string()],
                ..Default::default()
            },
        }
    }

    fn pii_provider_errors(config: &Config) -> Vec<String> {
        match config.validate() {
            Ok(()) => Vec::new(),
            Err(errors) => errors
                .into_iter()
                .filter_map(|error| match error {
                    ValidationError::InvalidValue { field, value, .. }
                        if field == "memory.pii_provider" =>
                    {
                        Some(value)
                    }
                    _ => None,
                })
                .collect(),
        }
    }

    #[test]
    fn memory_pii_provider_reference_is_validated() {
        use crate::guardrail::config::{GuardrailConfig, GuardrailProviderType};
        let mut config = minimal_valid_config();
        config.guardrails = Some(GuardrailConfig {
            providers: vec![
                memory_guardrail_provider("presidio-a", GuardrailProviderType::Presidio),
                memory_guardrail_provider("presidio-b", GuardrailProviderType::Presidio),
                memory_guardrail_provider("moderation", GuardrailProviderType::OpenaiModeration),
            ],
            ..Default::default()
        });

        config.memory = Some(crate::memory::MemoryConfig {
            pii_provider: Some("missing".to_string()),
            ..Default::default()
        });
        let errors = pii_provider_errors(&config);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("missing"));

        config.memory = Some(crate::memory::MemoryConfig {
            pii_provider: Some("moderation".to_string()),
            ..Default::default()
        });
        let errors = pii_provider_errors(&config);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("openai_moderation"));

        // Two presidio providers and no explicit name: ambiguous, not an error.
        config.memory = Some(crate::memory::MemoryConfig::default());
        assert!(pii_provider_errors(&config).is_empty());

        config.memory = Some(crate::memory::MemoryConfig {
            pii_provider: Some("presidio-b".to_string()),
            ..Default::default()
        });
        assert!(pii_provider_errors(&config).is_empty());
    }

    #[test]
    fn memory_consolidation_model_group_must_name_a_configured_group() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            consolidation_enabled: true,
            consolidation_model_group: "missing-group".to_string(),
            ..Default::default()
        });
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, value, .. }
                if field == "memory.consolidation_model_group" && value == "missing-group"
        )));

        config.memory = Some(crate::memory::MemoryConfig {
            consolidation_enabled: true,
            consolidation_model_group: "test-group".to_string(),
            ..Default::default()
        });
        config.validate().unwrap();
    }

    #[test]
    fn memory_auto_extract_model_group_must_name_a_configured_group() {
        let mut config = minimal_valid_config();
        config.memory = Some(crate::memory::MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_model_group: "missing-group".to_string(),
            ..Default::default()
        });
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, value, .. }
                if field == "memory.auto_extract_model_group" && value == "missing-group"
        )));
        // A group replaces the provider/model pair: neither is required.
        assert!(!errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field == "memory.auto_extract_provider" || field == "memory.auto_extract_model"
        )), "{errors:?}");

        config.memory = Some(crate::memory::MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_model_group: "test-group".to_string(),
            ..Default::default()
        });
        config.validate().unwrap();
    }

    #[test]
    fn invalid_provider_and_model_group_memory_overrides_are_aggregated() {
        let mut config = minimal_valid_config();
        config.providers[0].memory = Some(crate::memory::ProviderMemoryOverride {
            max_injection_tokens: Some(10_001),
            ..Default::default()
        });
        config.model_groups[0].memory = Some(crate::memory::ModelGroupMemoryOverride {
            max_injection_tokens: Some(10_001),
            ..Default::default()
        });

        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field == "providers.test-provider.memory.max_injection_tokens"
        )));
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
                if field == "model_groups.test-group.memory.max_injection_tokens"
        )));
    }

    #[test]
    fn test_streaming_keepalive_above_max_rejected() {
        let mut config = minimal_valid_config();
        config.streaming = Some(StreamingConfig {
            keepalive_interval_seconds: 61,
            ..StreamingConfig::default()
        });

        let result = config.validate();
        assert!(
            result.is_err(),
            "keepalive_interval_seconds > 60 should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "streaming.keepalive_interval_seconds"
            )),
            "Should contain InvalidValue error for keepalive_interval_seconds"
        );
    }

    #[test]
    fn structured_output_validation_aggregates_global_and_all_group_errors() {
        let mut config = minimal_valid_config();
        config.structured_output = Some(crate::structured_output::config::StructuredOutputConfig {
            max_retries: 6,
            retry_temperature: 3.0,
            ..Default::default()
        });
        config.model_groups[0].structured_output =
            Some(crate::structured_output::config::StructuredOutputOverride {
                max_retries: Some(7),
                retry_temperature: Some(f32::NAN),
                ..Default::default()
            });

        let errors = config.validate().unwrap_err();
        let structured_output_fields: Vec<&str> = errors
            .iter()
            .filter_map(|error| match error {
                ValidationError::InvalidValue { field, .. }
                    if field.contains("structured_output") =>
                {
                    Some(field.as_str())
                }
                _ => None,
            })
            .collect();

        assert_eq!(structured_output_fields.len(), 4);
        assert!(structured_output_fields.contains(&"structured_output.max_retries"));
        assert!(structured_output_fields.contains(&"structured_output.retry_temperature"));
        assert!(structured_output_fields
            .contains(&"model_groups.test-group.structured_output.max_retries"));
        assert!(structured_output_fields
            .contains(&"model_groups.test-group.structured_output.retry_temperature"));
    }

    #[test]
    fn unknown_structured_output_passthrough_provider_warns_without_failing_validation() {
        use tracing::subscriber::with_default;

        let output = Arc::new(Mutex::new(Vec::new()));
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .without_time()
            .with_writer({
                let output = Arc::clone(&output);
                move || CapturedWriter(Arc::clone(&output))
            })
            .finish();

        let mut config = minimal_valid_config();
        config.structured_output = Some(crate::structured_output::config::StructuredOutputConfig {
            passthrough_providers: vec!["not-configured".to_string()],
            ..Default::default()
        });
        config.model_groups[0].structured_output =
            Some(crate::structured_output::config::StructuredOutputOverride {
                passthrough_providers: Some(vec!["also-not-configured".to_string()]),
                ..Default::default()
            });

    assert!(with_default(subscriber, || config.validate()).is_ok());

    let warnings = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert_eq!(
        warnings
            .matches(
                "Structured-output passthrough provider does not match a configured provider"
            )
            .count(),
        2
    );
    assert!(warnings.contains("not-configured"));
    assert!(warnings.contains("also-not-configured"));
    assert!(!warnings.contains("schema"));
}

#[test]
fn unknown_tool_compression_disabled_provider_warns_without_failing_validation() {
    use tracing::subscriber::with_default;

    let output = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer({
            let output = Arc::clone(&output);
            move || CapturedWriter(Arc::clone(&output))
        })
        .finish();

    let mut config = minimal_valid_config();
    config.tool_compression.disabled_providers = vec!["not-configured".to_string()];

    assert!(with_default(subscriber, || config.validate()).is_ok());

    let warnings = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert!(warnings.contains(
        "Tool-compression disabled provider does not match a configured provider"
    ));
    assert!(warnings.contains("not-configured"));
}

#[test]
fn known_tool_compression_disabled_providers_do_not_warn() {
    use tracing::subscriber::with_default;

    let output = Arc::new(Mutex::new(Vec::new()));
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer({
            let output = Arc::clone(&output);
            move || CapturedWriter(Arc::clone(&output))
        })
        .finish();

    let mut config = minimal_valid_config();
    config.tool_compression.disabled_providers = vec!["test-provider".to_string()];

    assert!(with_default(subscriber, || config.validate()).is_ok());

    let warnings = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert!(!warnings.contains(
        "Tool-compression disabled provider does not match a configured provider"
    ));
}

    #[test]
    fn test_streaming_keepalive_at_max_accepted() {
        let mut config = minimal_valid_config();
        config.streaming = Some(StreamingConfig {
            keepalive_interval_seconds: 60,
            ..StreamingConfig::default()
        });

        let result = config.validate();
        assert!(
            result.is_ok(),
            "keepalive_interval_seconds == 60 should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_streaming_keepalive_zero_accepted() {
        // 0 disables keep-alive (axum default) and is within the valid range.
        let mut config = minimal_valid_config();
        config.streaming = Some(StreamingConfig {
            keepalive_interval_seconds: 0,
            ..StreamingConfig::default()
        });

        let result = config.validate();
        assert!(
            result.is_ok(),
            "keepalive_interval_seconds == 0 should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_streaming_chunk_timeout_below_min_rejected() {
        let mut config = minimal_valid_config();
        config.streaming = Some(StreamingConfig {
            chunk_timeout_seconds: 4,
            ..StreamingConfig::default()
        });

        let result = config.validate();
        assert!(
            result.is_err(),
            "chunk_timeout_seconds < 5 should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "streaming.chunk_timeout_seconds"
            )),
            "Should contain InvalidValue error for chunk_timeout_seconds"
        );
    }

    #[test]
    fn test_streaming_chunk_timeout_at_min_accepted() {
        let mut config = minimal_valid_config();
        config.streaming = Some(StreamingConfig {
            chunk_timeout_seconds: 5,
            ..StreamingConfig::default()
        });

        let result = config.validate();
        assert!(
            result.is_ok(),
            "chunk_timeout_seconds == 5 should be accepted: {:?}",
            result
        );
    }

#[test]
fn test_streaming_default_config_accepted() {
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig::default());

    let result = config.validate();
    assert!(
        result.is_ok(),
        "Default StreamingConfig should be accepted: {:?}",
        result
    );
}

// Stream resume, Task 3: streaming.resume bounds validation.
// **Validates: Requirements 8.1**

#[test]
fn test_streaming_resume_ttl_below_min_rejected() {
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig {
        resume: crate::config::ResumeConfig {
            resume_ttl_seconds: 59,
            ..crate::config::ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });

    let result = config.validate();
    assert!(
        result.is_err(),
        "resume_ttl_seconds < 60 should be rejected"
    );
    let errors = result.unwrap_err();
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::InvalidValue { field, .. }
            if field == "streaming.resume.resume_ttl_seconds"
        )),
        "Should contain InvalidValue error for resume_ttl_seconds"
    );
}

#[test]
fn test_streaming_resume_ttl_above_max_rejected() {
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig {
        resume: crate::config::ResumeConfig {
            resume_ttl_seconds: 86_401,
            ..crate::config::ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });

    let result = config.validate();
    assert!(
        result.is_err(),
        "resume_ttl_seconds > 86400 should be rejected"
    );
    let errors = result.unwrap_err();
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::InvalidValue { field, .. }
            if field == "streaming.resume.resume_ttl_seconds"
        )),
        "Should contain InvalidValue error for resume_ttl_seconds"
    );
}

#[test]
fn test_streaming_resume_max_bytes_below_min_rejected() {
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig {
        resume: crate::config::ResumeConfig {
            resume_max_bytes_per_stream: 65_535,
            ..crate::config::ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });

    let result = config.validate();
    assert!(
        result.is_err(),
        "resume_max_bytes_per_stream < 65536 should be rejected"
    );
    let errors = result.unwrap_err();
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ValidationError::InvalidValue { field, .. }
            if field == "streaming.resume.resume_max_bytes_per_stream"
        )),
        "Should contain InvalidValue error for resume_max_bytes_per_stream"
    );
}

#[test]
fn test_streaming_resume_bounds_at_minima_accepted() {
    // 60 seconds and exactly 64 KiB are the inclusive lower bounds.
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig {
        resume: crate::config::ResumeConfig {
            resume_ttl_seconds: 60,
            resume_max_bytes_per_stream: 65_536,
            ..crate::config::ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });

    let result = config.validate();
    assert!(
        result.is_ok(),
        "Resume bounds at minima should be accepted: {:?}",
        result
    );
}

#[test]
fn test_streaming_resume_ttl_at_max_accepted() {
    let mut config = minimal_valid_config();
    config.streaming = Some(StreamingConfig {
        resume: crate::config::ResumeConfig {
            resume_ttl_seconds: 86_400,
            ..crate::config::ResumeConfig::default()
        },
        ..StreamingConfig::default()
    });

    let result = config.validate();
    assert!(
        result.is_ok(),
        "resume_ttl_seconds = 86400 should be accepted: {:?}",
        result
    );
}

    #[test]
    fn test_oauth_auth_method_accepted_for_openai_provider() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "openai".to_string();
        config.providers[0].auth_method = Some("oauth".to_string());

        let result = config.validate();
        assert!(
            result.is_ok(),
            "auth_method 'oauth' on openai provider should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_no_auth_method_accepted_for_any_provider() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "anthropic".to_string();
        config.providers[0].auth_method = None;

        let result = config.validate();
        assert!(
            result.is_ok(),
            "No auth_method should be accepted for any provider: {:?}",
            result
        );
    }

    // Feature: decisions-api, Task 1: validation of decision provider
    // types (jev / laya / systemone). **Validates: Requirements 2.1, 2.2**

    /// Minimal decision provider on a valid config: https base_url and a
    /// stored key input (sk- plaintext in api_key_env is lifted into
    /// resolved_api_key by load_and_validate_config; the fixture mirrors
    /// that load path so has_api_key_configured sees a stored key).
    fn decision_config(provider_type: &str, manual_models: &[&str]) -> Config {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = provider_type.to_string();
        config.providers[0].base_url = Some("https://api.typesafe.ai".to_string());
        config.providers[0].api_key_env = Some("sk-decision-test-key-0123456789".to_string());
        config.providers[0].resolved_api_key =
            Some("sk-decision-test-key-0123456789".to_string());
        config.providers[0].manual_models =
            manual_models.iter().map(|id| id.to_string()).collect();
        config
    }

#[test]
fn test_valid_jev_laya_systemone_providers_accepted() {
for (provider_type, manual_models) in [
("jev", vec!["jev-1.13.0"]),
("laya", vec!["laya-2.0.0"]),
("systemone", vec!["drex-2.1"]),
] {
let config = decision_config(provider_type, &manual_models);
let result = config.validate();
assert!(
result.is_ok(),
"{provider_type} decision provider should be accepted: {:?}",
result
);
}
}

// Feature: gemini-native-front-door, task 8b: the "gemini" provider type
// is a valid provider_type value (dispatch seam lives in the router; this
// guards the config surface so a gemini provider block validates cleanly).
#[test]
fn test_gemini_provider_type_accepted() {
let mut config = minimal_valid_config();
config.providers[0].provider_type = "gemini".to_string();
config.providers[0].base_url = Some("https://generativelanguage.googleapis.com".to_string());
config.providers[0].api_key_env = Some("AIza-test-key-0123456789".to_string());
config.providers[0].resolved_api_key = Some("AIza-test-key-0123456789".to_string());
config.providers[0].manual_models = vec!["gemini-2.5-flash".to_string()];

let result = config.validate();
assert!(
result.is_ok(),
"gemini provider type should be accepted: {:?}",
result
);
}

    #[test]
    fn test_decision_provider_missing_base_url_rejected() {
        let mut config = decision_config("jev", &["jev-1.13.0"]);
        config.providers[0].base_url = None;

        let result = config.validate();
        assert!(result.is_err(), "missing base_url should be rejected");
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.base_url"
            )),
            "Should contain InvalidValue error for base_url, got: {errors:?}"
        );
    }

    #[test]
    fn test_decision_provider_http_public_base_url_rejected() {
        let mut config = decision_config("laya", &["laya-2.0.0"]);
        config.providers[0].base_url = Some("http://api.laya-ai.com".to_string());

        let result = config.validate();
        assert!(
            result.is_err(),
            "http base_url on a public host should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.base_url"
            )),
            "Should contain InvalidValue error for base_url, got: {errors:?}"
        );
    }

    #[test]
    fn test_decision_provider_private_http_base_url_accepted() {
        let mut config = decision_config("systemone", &["drex-2.1"]);
        config.providers[0].base_url = Some("http://127.0.0.1:8080".to_string());

        let result = config.validate();
        assert!(
            result.is_ok(),
            "http on loopback should be accepted for self-hosted: {:?}",
            result
        );
    }

    #[test]
    fn test_decision_provider_https_public_base_url_accepted() {
        let config = decision_config("systemone", &["drex-2.1"]);

        let result = config.validate();
        assert!(
            result.is_ok(),
            "https on a public host should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_decision_provider_non_http_scheme_on_loopback_rejected() {
        for url in ["ftp://127.0.0.1", "gopher://10.0.0.1"] {
            let mut config = decision_config("systemone", &["drex-2.1"]);
            config.providers[0].base_url = Some(url.to_string());

            let result = config.validate();
            assert!(
                result.is_err(),
                "{url} should be rejected — only https (or http on loopback/private hosts) is allowed"
            );
            let errors = result.unwrap_err();
            assert!(
                errors.iter().any(|e| matches!(
                    e,
                    ValidationError::InvalidValue { field, .. }
                        if field == "providers.test-provider.base_url"
                )),
                "Should contain InvalidValue error for base_url, got: {errors:?}"
            );
        }
    }

    #[test]
    fn test_decision_provider_base_url_with_query_rejected() {
        let mut config = decision_config("jev", &["jev-1.13.0"]);
        config.providers[0].base_url = Some("https://api.typesafe.ai?a=b".to_string());

        let result = config.validate();
        assert!(
            result.is_err(),
            "base_url with a query component should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.base_url"
            )),
            "Should contain InvalidValue error for base_url, got: {errors:?}"
        );
    }

    #[test]
    fn test_decision_provider_base_url_with_fragment_rejected() {
        let mut config = decision_config("jev", &["jev-1.13.0"]);
        config.providers[0].base_url = Some("https://api.typesafe.ai#frag".to_string());

        let result = config.validate();
        assert!(
            result.is_err(),
            "base_url with a fragment component should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.base_url"
            )),
            "Should contain InvalidValue error for base_url, got: {errors:?}"
        );
    }

    #[test]
    fn test_decision_provider_missing_key_input_rejected() {
        let mut config = decision_config("jev", &["jev-1.13.0"]);
        config.providers[0].api_key_env = None;
        config.providers[0].api_key_encrypted = None;
        config.providers[0].resolved_api_key = None;

        let result = config.validate();
        assert!(result.is_err(), "missing key input should be rejected");
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.api_key_env"
            )),
            "Should contain InvalidValue error for api_key_env, got: {errors:?}"
        );
    }

    #[test]
    fn test_jev_provider_cross_family_manual_models_rejected() {
        let config = decision_config("jev", &["jev-1.13.0", "laya-2.0.0"]);

        let result = config.validate();
        assert!(result.is_err(), "cross-family manual_models should be rejected");
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, value, .. }
                    if field == "providers.test-provider.manual_models" && value == "laya-2.0.0"
            )),
            "Should contain InvalidValue error naming manual_models and the cross-family id, got: {errors:?}"
        );
    }

    #[test]
    fn test_systemone_provider_without_manual_models_rejected() {
        let config = decision_config("systemone", &[]);

        let result = config.validate();
        assert!(
            result.is_err(),
            "systemone without manual_models should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers.test-provider.manual_models"
            )),
            "Should contain InvalidValue error for manual_models, got: {errors:?}"
        );
    }

    #[test]
    fn test_systemone_provider_auto_manual_models_rejected() {
        let config = decision_config("systemone", &["auto"]);

        let result = config.validate();
        assert!(
            result.is_err(),
            "systemone with 'auto' in manual_models should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, value, .. }
                    if field == "providers.test-provider.manual_models" && value == "auto"
            )),
            "Should contain InvalidValue error naming manual_models and 'auto', got: {errors:?}"
        );
    }

    #[test]
    fn test_systemone_provider_whitespace_manual_models_rejected() {
        let config = decision_config("systemone", &[" "]);

        let result = config.validate();
        assert!(
            result.is_err(),
            "systemone with a whitespace-only manual_models id should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, value, .. }
                    if field == "providers.test-provider.manual_models" && value == " "
            )),
            "Should contain InvalidValue error naming manual_models and the whitespace-only id, got: {errors:?}"
        );
    }

    #[test]
    fn test_duplicate_provider_names_rejected() {
        let mut config = minimal_valid_config();
        let duplicate = config.providers[0].clone();
        config.providers.push(duplicate.clone());

        let result = config.validate();
        assert!(result.is_err(), "duplicate provider names should be rejected");
        let errors = result.unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, .. }
                    if field == "providers[test-provider].name"
            )),
            "Should contain InvalidValue error naming the duplicate provider, got: {errors:?}"
        );
    }

    #[test]
    fn test_unique_provider_names_accepted() {
        let mut config = minimal_valid_config();
        let mut second = config.providers[0].clone();
        second.name = "second-provider".to_string();
        config.providers.push(second);

        let result = config.validate();
        assert!(
            result.is_ok(),
            "unique provider names should be accepted: {:?}",
            result
        );
    }

    // Feature: github-copilot-oauth-provider, Task 1: config schema and
    // validation for the github-copilot provider type.
    // **Validates: Requirements 1.1, 1.2, 8.1, 5.3 (warning hook)**

    /// minimal `github-copilot` provider on a valid config (Req 1.1): no
    /// base_url required, no other provider-specific fields.
    fn copilot_config(auth_method: Option<&str>) -> Config {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "github-copilot".to_string();
        config.providers[0].base_url = None;
        config.providers[0].api_key_env = None;
        config.providers[0].auth_method = auth_method.map(str::to_string);
        config
    }

    #[test]
    fn test_github_copilot_device_oauth_accepted_without_base_url() {
        let config = copilot_config(Some("device-oauth"));
        let result = config.validate();
        assert!(
            result.is_ok(),
            "device-oauth github-copilot provider should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_github_copilot_default_auth_method_is_device_oauth() {
        let config = copilot_config(None);
        let result = config.validate();
        assert!(
            result.is_ok(),
            "github-copilot provider without auth_method should default to device-oauth and be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_github_copilot_api_key_accepted_with_resolvable_key() {
        let mut config = copilot_config(Some("api-key"));
        // Existing mechanism (Req 8.1): api_key_env naming a set env var.
        env::set_var("TEST_COPILOT_PAT", "ghp_testtoken123");
        config.providers[0].api_key_env = Some("TEST_COPILOT_PAT".to_string());
        let result = config.validate();
        env::remove_var("TEST_COPILOT_PAT");
        assert!(
            result.is_ok(),
            "api-key github-copilot provider with resolvable PAT should be accepted: {:?}",
            result
        );
    }

#[test]
fn test_github_copilot_api_key_accepted_with_encrypted_key() {
 let mut config = copilot_config(Some("api-key"));
 let encrypted = secrets::encrypt_provider_secret("ghp_testtoken123").unwrap();
 config.providers[0].api_key_encrypted = Some(encrypted);
 let result = config.validate();
 assert!(
 result.is_ok(),
 "api-key github-copilot provider with encrypted key stored should be accepted: {:?}",
 result
 );
}

/// Req 3.1: an encrypted key that cannot be decrypted no longer counts as
/// a configured credential source.
#[test]
fn test_github_copilot_api_key_rejected_with_undecryptable_key() {
 let mut config = copilot_config(Some("api-key"));
 config.providers[0].api_key_encrypted = Some("enc-v1:not-a-real-cipher".to_string());
 let errors = config.validate().unwrap_err();
 assert!(
 errors.iter().any(|e| matches!(
 e,
 ValidationError::InvalidValue { field, value, .. }
 if field == "providers.test-provider.auth_method" && value == "api-key"
 )),
 "api-key with an undecryptable stored key should be rejected: {errors:?}"
 );
}

    #[test]
    fn test_github_copilot_api_key_rejected_without_key() {
        let config = copilot_config(Some("api-key"));
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, value, .. }
                    if field == "providers.test-provider.auth_method" && value == "api-key"
            )),
            "api-key without resolvable key should be rejected: {errors:?}"
        );
    }

    #[test]
    fn test_github_copilot_api_key_rejected_when_env_var_unset() {
        // Existing api_key mechanism (Req 8.1): a syntactically valid
        // env-var NAME counts as configured (the variable may be set at
        // runtime; an unset var is warn-only for every provider type,
        // never a hard error). Only a truly missing credential source is
        // rejected — see test_github_copilot_api_key_rejected_without_key.
        let mut config = copilot_config(Some("api-key"));
        config.providers[0].api_key_env =
            Some("DEFINITELY_UNSET_COPILOT_PAT_ENV".to_string());
        let result = config.validate();
        assert!(
            result.is_ok(),
            "api-key with env var name configured should follow the existing warn-not-block env resolution: {:?}",
            result
        );

        // A value that is neither an env var name (uppercase convention)
        // nor a recognizable plaintext PAT nor an encrypted secret is NOT
        // a resolvable credential through the existing mechanism.
        config.providers[0].api_key_env = Some("not-a-key".to_string());
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::InvalidValue { field, value, .. }
                    if field == "providers.test-provider.auth_method" && value == "api-key"
            )),
            "api-key with an unresolvable api_key_env value should be rejected: {errors:?}"
        );
    }

    #[test]
    fn test_github_copilot_unknown_auth_method_rejected() {
        for bad in ["oauth", "pat", "device", ""] {
            let config = copilot_config(Some(bad));
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|e| matches!(
                    e,
                    ValidationError::InvalidValue { field, value, .. }
                        if field == "providers.test-provider.auth_method" && value == bad
                )),
                "unknown auth_method {bad:?} should be rejected: {errors:?}"
            );
        }
    }

    #[test]
    fn test_github_copilot_load_and_hot_reload_validation_matrix() {
        // Req 1.2: the same validation path backs config load and hot
        // reload (load_and_validate_config / Config::validate), so the
        // accept/reject matrix must hold through file round-trips too.
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "copilot"
    type: "github-copilot"
    {auth_line}
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "copilot"
        model: "gpt-4o"
        priority: 100
"#;

        // device-oauth (explicit) loads.
        std::fs::write(
            &path,
            base_yaml.replace("{auth_line}", "auth_method: device-oauth"),
        )
        .unwrap();
        let config = load_and_validate_config(&path).unwrap();
        assert_eq!(
            config.providers[0].auth_method.as_deref(),
            Some("device-oauth")
        );

        // api-key without a key fails both load and re-validate (hot-reload
        // path re-runs Config::validate).
        std::fs::write(
            &path,
            base_yaml.replace("{auth_line}", "auth_method: api-key"),
        )
        .unwrap();
        assert!(load_and_validate_config(&path).is_err());
        let reloaded: Config = serde_yaml::from_str(
            &std::fs::read_to_string(&path).unwrap(),
        )
        .unwrap();
        assert!(reloaded.validate().is_err());

        // unknown auth_method fails load.
        std::fs::write(
            &path,
            base_yaml.replace("{auth_line}", "auth_method: oauth"),
        )
        .unwrap();
        assert!(load_and_validate_config(&path).is_err());

        // api-key with a plaintext literal PAT (existing api_key mechanism,
        // Req 8.1) loads and resolves at runtime only.
        std::fs::write(
            &path,
            base_yaml.replace(
                "{auth_line}",
                "auth_method: api-key\n    api_key_env: \"ghp_testtoken123456789012345\"",
            ),
        )
        .unwrap();
        let config = load_and_validate_config(&path).unwrap();
        assert_eq!(
            config.providers[0].resolved_api_key.as_deref(),
            Some("ghp_testtoken123456789012345")
        );
    }

    #[test]
    fn test_github_copilot_explicit_base_url_still_accepted() {
        let mut config = copilot_config(Some("device-oauth"));
        config.providers[0].base_url =
            Some("https://api.githubcopilot.com".to_string());
        let result = config.validate();
        assert!(
            result.is_ok(),
            "explicit base_url on github-copilot should be accepted: {:?}",
            result
        );
    }

#[test]
fn test_github_copilot_default_base_url_applied() {
let config = copilot_config(None);
assert_eq!(
config.providers[0].effective_base_url(),
Some(GITHUB_COPILOT_DEFAULT_BASE_URL),
"github-copilot without base_url must resolve the default API base"
);
assert_eq!(
GITHUB_COPILOT_DEFAULT_BASE_URL, "https://api.githubcopilot.com",
"default Copilot API base constant must match the spec"
);
}

// Feature: oauth-free-tier-stacking, Task 2: free_tier_preset validation
// and preset default base_url resolution.
// **Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5**

/// Minimal preset-stacked provider on a valid config: openai type, no
/// base_url, no key, auth_method as given.
fn free_tier_config(preset: &str, auth_method: Option<&str>) -> Config {
let mut config = minimal_valid_config();
config.providers[0].provider_type = "openai".to_string();
config.providers[0].base_url = None;
config.providers[0].api_key_env = None;
config.providers[0].api_key_encrypted = None;
config.providers[0].auth_method = auth_method.map(str::to_string);
config.providers[0].free_tier_preset = Some(preset.to_string());
config
}

#[test]
fn test_free_tier_unknown_preset_rejected() {
for bad in ["unknown", "KILO", "kilo ", ""] {
let config = free_tier_config(bad, None);
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, expected }
if field == "providers.test-provider.free_tier_preset"
&& value == bad
&& expected.contains("kilo")
&& expected.contains("kado")
)),
"unknown free_tier_preset {bad:?} should be rejected naming the allowed set: {errors:?}"
);
}
}

#[test]
fn test_free_tier_preset_requires_openai_provider_type() {
let mut config = free_tier_config("kilo", None);
config.providers[0].provider_type = "anthropic".to_string();
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, .. }
if field == "providers.test-provider.free_tier_preset"
)),
"preset on a non-openai provider_type should be rejected: {errors:?}"
);
}

#[test]
fn test_device_oauth_on_openai_without_preset_rejected() {
let config = free_tier_config("kilo", Some("device-oauth"));
let mut plain = config;
plain.providers[0].free_tier_preset = None;
let errors = plain.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.auth_method" && value == "device-oauth"
)),
"device-oauth on an openai provider without a preset should be rejected: {errors:?}"
);
}

#[test]
fn test_device_oauth_preset_derives_auth_method_when_omitted() {
for preset in ["kilo", "orca-router"] {
let config = free_tier_config(preset, None);
assert!(
config.validate().is_ok(),
"{preset} without auth_method should derive device-oauth and be accepted: {:?}",
config.validate()
);
}
}

#[test]
fn test_device_oauth_preset_accepts_explicit_device_oauth() {
for preset in ["kilo", "orca-router"] {
let config = free_tier_config(preset, Some("device-oauth"));
assert!(
config.validate().is_ok(),
"{preset} with explicit device-oauth should be accepted: {:?}",
config.validate()
);
}
}

/// R2 (Option B): a provider written exactly as the docs show —
/// `free_tier_preset: kilo` and NO `auth_method` — must (a) validate
/// and (b) be recognizable as a device-oauth preset provider at every
/// runtime seam, which key off `free_tier_preset` + the preset's
/// `auth_kind()` (never the `auth_method` literal, since nothing
/// materializes the derived default onto the provider).
#[test]
fn test_device_oauth_preset_without_auth_method_resolves_at_runtime_seams() {
for (preset, kind) in [
("kilo", AuthKind::DeviceOauth),
("orca-router", AuthKind::DeviceOauth),
("cloudflare-workers-ai", AuthKind::ApiToken),
("bazaarlink", AuthKind::ApiToken),
("kado", AuthKind::ApiToken),
] {
let config = free_tier_config(preset, None);
let provider = &config.providers[0];
assert!(
provider.auth_method.is_none(),
"fixture must keep auth_method omitted (the documented shape)"
);
// The exact seam predicate used by router.rs: the preset resolves
// from `free_tier_preset` alone and carries its own auth kind.
let seam = provider
.free_tier_preset
.as_deref()
.and_then(FreeTierPreset::from_wire)
.map(|p| p.auth_kind());
assert_eq!(
seam,
Some(kind),
"{preset} without auth_method must resolve to auth kind {kind:?} at the runtime seams"
);
}
}

/// R16: the SAME free_tier_preset on two providers is rejected, naming
/// both providers; distinct presets are accepted.
#[test]
fn test_duplicate_free_tier_preset_rejected_naming_both_providers() {
// Matrix over every preset: the rule is preset-agnostic.
for preset in ["kilo", "orca-router", "cloudflare-workers-ai", "bazaarlink", "kado"] {
let mut config = free_tier_config(preset, None);
let mut second = config.providers[0].clone();
second.name = "preset-dup".to_string();
// API-token presets need a resolvable key on the duplicate too, or
// the key rule (not the duplicate rule) would be the only error.
if FreeTierPreset::from_wire(preset).is_some_and(|p| p.auth_kind() == AuthKind::ApiToken) {
second.api_key_env = Some("DUP_PRESET_TOKEN".to_string());
}
config.providers.push(second.clone());
if preset == "cloudflare-workers-ai" {
// Only the CF base-URL shape is under test elsewhere; keep the
// duplicate rule the single distinguishing error here.
config.providers[0].base_url = Some(
"https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1".to_string(),
);
second.base_url = config.providers[0].base_url.clone();
config.providers[1] = second;
}

let errors = config.validate().unwrap_err();
let rendered: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
assert!(
rendered.iter().any(|message| {
message.contains("providers.preset-dup.free_tier_preset")
&& message.contains(preset)
&& message.contains("test-provider")
}),
"duplicate {preset} must be rejected naming both providers: {rendered:?}"
);
}
}

/// R16 negative control: DISTINCT presets across providers stay valid.
#[test]
fn test_distinct_free_tier_presets_across_providers_are_accepted() {
let mut config = free_tier_config("kilo", None);
let mut orca = config.providers[0].clone();
orca.name = "orca-free".to_string();
orca.free_tier_preset = Some("orca-router".to_string());
config.providers.push(orca);
assert!(
config.validate().is_ok(),
"distinct device-oauth presets on distinct providers must be accepted: {:?}",
config.validate()
);

// Same for two API-token presets with resolvable keys.
let mut config = free_tier_config("bazaarlink", None);
config.providers[0].api_key_env = Some("BAZAARLINK_API_TOKEN".to_string());
let mut kado = config.providers[0].clone();
kado.name = "kado-free".to_string();
kado.free_tier_preset = Some("kado".to_string());
kado.api_key_env = Some("KADO_API_TOKEN".to_string());
config.providers.push(kado);
assert!(
config.validate().is_ok(),
"distinct API-token presets on distinct providers must be accepted: {:?}",
config.validate()
);
}

#[test]
fn test_device_oauth_preset_rejects_mismatching_auth_method() {
for preset in ["kilo", "orca-router"] {
for bad in ["api-key", "oauth", "pat"] {
let config = free_tier_config(preset, Some(bad));
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.auth_method" && value == bad
)),
"{preset} with auth_method {bad:?} should be rejected: {errors:?}"
);
}
}
}

#[test]
fn test_device_oauth_preset_rejects_api_key_env() {
for preset in ["kilo", "orca-router"] {
let mut config = free_tier_config(preset, None);
config.providers[0].api_key_env = Some("KILO_API_KEY".to_string());
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, .. }
if field == "providers.test-provider.api_key_env"
)),
"{preset} with api_key_env should be rejected (device-OAuth presets never take a key): {errors:?}"
);
}
}

#[test]
fn test_device_oauth_preset_rejects_encrypted_api_key() {
for preset in ["kilo", "orca-router"] {
let mut config = free_tier_config(preset, None);
config.providers[0].api_key_encrypted = Some("enc-v1:abc:def".to_string());
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, .. }
if field == "providers.test-provider.api_key_env"
)),
"{preset} with api_key_encrypted should be rejected: {errors:?}"
);
}
}

#[test]
fn test_api_token_preset_accepts_resolvable_key_without_auth_method() {
let mut config = free_tier_config("bazaarlink", None);
// Existing api_key mechanism: an env-var NAME counts as configured
// (unset at runtime is warn-only for every provider type).
config.providers[0].api_key_env = Some("BAZAARLINK_API_TOKEN".to_string());
assert!(
config.validate().is_ok(),
"bazaarlink with a resolvable key should be accepted: {:?}",
config.validate()
);
}

#[test]
fn test_api_token_preset_rejects_device_oauth_auth_method() {
for preset in ["bazaarlink", "kado"] {
let mut config = free_tier_config(preset, Some("device-oauth"));
config.providers[0].api_key_env = Some("PRESET_API_TOKEN".to_string());
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.auth_method" && value == "device-oauth"
)),
"{preset} with auth_method device-oauth should be rejected: {errors:?}"
);
}
}

#[test]
fn test_api_token_preset_rejects_missing_key() {
for preset in ["bazaarlink", "kado"] {
let config = free_tier_config(preset, None);
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.api_key_env" && value == "missing"
)),
"{preset} without a resolvable key should be rejected: {errors:?}"
);
}
}

#[test]
fn test_cloudflare_workers_ai_requires_explicit_base_url() {
let mut config = free_tier_config("cloudflare-workers-ai", None);
config.providers[0].api_key_env = Some("CF_API_TOKEN".to_string());
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.base_url" && value == "unset"
)),
"cloudflare-workers-ai without base_url should be rejected: {errors:?}"
);
}

#[test]
fn test_cloudflare_workers_ai_accepts_account_scoped_base_url() {
let mut config = free_tier_config("cloudflare-workers-ai", None);
config.providers[0].api_key_env = Some("CF_API_TOKEN".to_string());
config.providers[0].base_url = Some(
"https://api.cloudflare.com/client/v4/accounts/5a1f2b3c4d5e6f7a8b9c0d1e2f3a4b5c/ai/v1".to_string(),
);
assert!(
config.validate().is_ok(),
"cloudflare-workers-ai with the account-scoped base_url shape should be accepted: {:?}",
config.validate()
);
}

#[test]
fn test_cloudflare_workers_ai_rejects_wrong_base_url_shape() {
for bad in [
"http://api.cloudflare.com/client/v4/accounts/abc123/ai/v1",
"https://api.cloudflare.com/client/v4/accounts/abc123/ai",
"https://api.cloudflare.com/client/v4/accounts//ai/v1",
"https://api.cloudflare.com/client/v4/accounts/a/b/ai/v1",
"https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1?x=1",
"https://example.com/client/v4/accounts/abc123/ai/v1",
] {
let mut config = free_tier_config("cloudflare-workers-ai", None);
config.providers[0].api_key_env = Some("CF_API_TOKEN".to_string());
config.providers[0].base_url = Some(bad.to_string());
let errors = config.validate().unwrap_err();
assert!(
errors.iter().any(|e| matches!(
e,
ValidationError::InvalidValue { field, value, .. }
if field == "providers.test-provider.base_url" && value == bad
)),
"cloudflare-workers-ai with base_url {bad:?} should be rejected: {errors:?}"
);
}
}

#[test]
fn test_free_tier_default_base_url_applied_per_preset() {
for (preset, default_base) in [
("kilo", "https://ai-gateway.kilo.ai/api/v1"),
("orca-router", "https://api.orcarouter.ai/v1"),
("bazaarlink", "https://api.bazaarlink.ai/v1"),
("kado", "https://api.kado.so/v1"),
] {
let config = free_tier_config(preset, None);
assert_eq!(
config.providers[0].effective_base_url(),
Some(default_base),
"{preset} without base_url must resolve the preset default"
);
}
}

#[test]
fn test_free_tier_explicit_base_url_wins_over_preset_default() {
let mut config = free_tier_config("kilo", None);
config.providers[0].base_url = Some("https://proxy.example.com/v1".to_string());
assert_eq!(
config.providers[0].effective_base_url(),
Some("https://proxy.example.com/v1"),
"explicit base_url must win over the preset default"
);
}

#[test]
fn test_cloudflare_workers_ai_has_no_default_base_url() {
let config = free_tier_config("cloudflare-workers-ai", None);
assert_eq!(
config.providers[0].effective_base_url(),
None,
"cloudflare-workers-ai is account-scoped and has no preset default base URL"
);
}

#[test]
fn test_free_tier_load_and_hot_reload_validation_matrix() {
// Req 1.2/4: load (load_and_validate_config) and hot reload
// (Config::validate on the re-read file) share the same rules.
let tempdir = tempfile::tempdir().unwrap();
let path = tempdir.path().join("config.yaml");

    let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "free"
    type: "openai"
    {extra_lines}
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "free"
        model: "kilo-auto/free"
        priority: 100
"#;

// kilo without auth_method loads (device-oauth derived at validation).
std::fs::write(
&path,
base_yaml.replace("{extra_lines}", "free_tier_preset: kilo"),
)
.unwrap();
let config = load_and_validate_config(&path).unwrap();
assert_eq!(
config.providers[0].effective_base_url(),
Some("https://ai-gateway.kilo.ai/api/v1"),
"loaded kilo provider must resolve the preset default base URL"
);
// R2 (Option B): the loaded provider keeps `auth_method` unset — the
// derived default is NOT materialized — and must still resolve as a
// device-oauth preset provider at the runtime seams (the exact
// predicate the router uses; nothing keys off the literal).
assert_eq!(config.providers[0].auth_method, None);
let seam = config.providers[0]
.free_tier_preset
.as_deref()
.and_then(FreeTierPreset::from_wire)
.filter(|preset| preset.auth_kind() == AuthKind::DeviceOauth);
assert_eq!(
seam,
Some(FreeTierPreset::Kilo),
"loaded docs-shape kilo provider must resolve as device-oauth at the seams"
);

// Unknown preset fails load and re-validate.
std::fs::write(
&path,
base_yaml.replace("{extra_lines}", "free_tier_preset: nope"),
)
.unwrap();
// R11: assert the SPECIFIC validation message, never bare `is_err()`
// — an unrelated parse failure would otherwise satisfy the check
// vacuously.
let error = load_and_validate_config(&path).unwrap_err();
assert!(
error.contains("providers.free.free_tier_preset") && error.contains("nope"),
"unknown preset must be rejected by the free_tier_preset rule: {error}"
);
let reloaded: Config =
serde_yaml::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
let errors = reloaded.validate().unwrap_err();
assert!(
errors.iter().any(|e| e.to_string().contains("providers.free.free_tier_preset")),
"unknown preset must fail re-validation on the preset rule: {errors:?}"
);

// cloudflare-workers-ai without the explicit account-scoped
// base_url fails load.
std::fs::write(
&path,
base_yaml.replace(
"{extra_lines}",
"free_tier_preset: cloudflare-workers-ai\n    api_key_env: \"CF_API_TOKEN\"",
),
)
.unwrap();
let error = load_and_validate_config(&path).unwrap_err();
assert!(
error.contains("providers.free.base_url")
&& error.contains("https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1"),
"missing CF base_url must be rejected by the account-scoped shape rule: {error}"
);

// cloudflare-workers-ai with the explicit shape loads.
std::fs::write(
&path,
base_yaml.replace(
"{extra_lines}",
"free_tier_preset: cloudflare-workers-ai\n    api_key_env: \"CF_API_TOKEN\"\n    base_url: \"https://api.cloudflare.com/client/v4/accounts/abc123/ai/v1\"",
),
)
.unwrap();
assert!(load_and_validate_config(&path).is_ok());

// bazaarlink without a key fails load.
std::fs::write(
&path,
base_yaml.replace("{extra_lines}", "free_tier_preset: bazaarlink"),
)
.unwrap();
let error = load_and_validate_config(&path).unwrap_err();
assert!(
error.contains("providers.free.api_key_env")
&& error.contains("bazaarlink")
&& error.contains("static token"),
"keyless bazaarlink must be rejected by the API-token key rule: {error}"
);

// kilo with an explicit mismatching auth_method fails load.
std::fs::write(
&path,
base_yaml.replace(
"{extra_lines}",
"free_tier_preset: kilo\n    auth_method: api-key",
),
)
.unwrap();
let error = load_and_validate_config(&path).unwrap_err();
assert!(
error.contains("providers.free.auth_method")
&& error.contains("device-oauth")
&& error.contains("kilo"),
"kilo + auth_method api-key must be rejected by the auth-kind rule: {error}"
);
}

    #[test]
    fn test_unknown_copilot_models_warning_hook() {
        // Req 5.3 hook: warn (not block) on models absent from the fetched
        // catalog. Full wiring arrives with the catalog task.
        let provider_models = vec![
            "gpt-5-codex".to_string(),
            "claude-sonnet-4.5".to_string(),
            "not-in-catalog".to_string(),
        ];
        let catalog = ["gpt-5-codex", "claude-sonnet-4.5", "gpt-4.1"];
        let unknown = unknown_copilot_models(&provider_models, &catalog);
        assert_eq!(unknown, vec!["not-in-catalog".to_string()]);

        // All-known list warns about nothing.
        let all_known = vec!["gpt-4.1".to_string()];
        assert!(unknown_copilot_models(&all_known, &catalog).is_empty());

        // Empty provider list is trivially clean.
        assert!(unknown_copilot_models(&[], &catalog).is_empty());
    }

    // Feature: bedrock-ui-integration, Bedrock validation rules
    // **Validates: Requirements 9.1, 9.2**

    #[test]
    fn test_bedrock_provider_without_region_rejected() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "bedrock".to_string();
        config.providers[0].region = None;

        let result = config.validate();
        assert!(
            result.is_err(),
            "Bedrock provider without region should be rejected"
        );
        let errors = result.unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| matches!(e, ValidationError::MissingBedrockRegion(_))),
            "Should contain MissingBedrockRegion error"
        );
    }

    #[test]
    fn test_bedrock_provider_with_region_accepted() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "bedrock".to_string();
        config.providers[0].region = Some("us-east-1".to_string());

        let result = config.validate();
        assert!(
            result.is_ok(),
            "Bedrock provider with region should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_non_bedrock_provider_without_region_accepted() {
        let mut config = minimal_valid_config();
        config.providers[0].provider_type = "openai".to_string();
        config.providers[0].region = None;

        let result = config.validate();
        assert!(
            result.is_ok(),
            "Non-bedrock provider without region should be accepted: {:?}",
            result
        );
    }

    // Feature: bedrock-ui-integration, Property 4: Provider config Bedrock fields round-trip through serialization
    // **Validates: Requirements 8.1, 3.2**
    proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        #[test]
        fn prop_provider_bedrock_fields_roundtrip(
            global_inference_profile in proptest::bool::ANY,
            prompt_caching in proptest::bool::ANY,
            reasoning in proptest::bool::ANY,
            region in proptest::option::of(
                proptest::sample::select(vec![
                    "us-east-1", "us-west-2",
                    "eu-west-1", "eu-west-3", "eu-central-1",
                    "ap-northeast-1", "ap-southeast-1", "ap-southeast-2", "ap-south-1",
                    "sa-east-1", "ca-central-1", "us-gov-west-1",
                ])
            ),
        ) {
            let provider = Provider {
                name: "bedrock-test".to_string(),
                provider_type: "bedrock".to_string(),
                base_url: Some("https://bedrock-mantle.us-east-1.api.aws/v1".to_string()),
                api_key_env: None,
                api_key_encrypted: None,
                api_secret_env: None,
                api_secret_encrypted: None,
                auth_method: None,
                resolved_api_key: None,
                resolved_api_secret: None,
                region: region.map(|s| s.to_string()),
                timeout_seconds: 30,
                ttfb_timeout_seconds: None,
                total_timeout_seconds: None,
                buffered_upstream_streaming: None,
                disable_parallel_tool_calls: false,
                zero_data_retention: false,
                rate_limit_max_wait_ms: None,
                max_connections: 100,
                rate_limit_per_minute: 0,
        custom_headers: Default::default(),
        user_agent: None,
        connection_pool: ProviderConnectionPoolConfig::default(),
                budget: None,
                manual_models: vec![],
                global_inference_profile,
                cross_region_inference: false,
                custom_vpc_endpoint: false,
                prompt_caching,
                compression: None,
                memory: None,
                reasoning,
                codex_base_url_override: None,
                codex_model_override: None,
                instructions_override: None,
                max_rate_limit_cooldown_seconds: None,
                free_tier_preset: None,
            };

            // Serialize to YAML
            let yaml = serde_yaml::to_string(&provider).unwrap();

            // Deserialize back
            let deserialized: Provider = serde_yaml::from_str(&yaml).unwrap();

            // Assert all Bedrock-specific fields round-trip identically
            prop_assert_eq!(
                deserialized.global_inference_profile, global_inference_profile,
                "global_inference_profile mismatch after round-trip"
            );
            prop_assert_eq!(
                deserialized.prompt_caching, prompt_caching,
                "prompt_caching mismatch after round-trip"
            );
            prop_assert_eq!(
                deserialized.reasoning, reasoning,
                "reasoning mismatch after round-trip"
            );
            prop_assert_eq!(
                deserialized.region, region.map(|s| s.to_string()),
                "region mismatch after round-trip"
            );
        }
    }

    // Feature: openai-oauth-login, Property 6: Backward Compatibility
    // For all valid Provider YAML configs lacking `auth_method`, deserialization
    // succeeds and `auth_method` is `None`.
    // **Validates: Requirements 6.5**
    proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        #[test]
        fn prop_provider_without_auth_method_deserializes_with_none(
            name in "[a-z][a-z0-9_-]{0,20}",
provider_type in proptest::sample::select(vec![
"openai", "anthropic", "bedrock", "google", "azure", "custom", "gemini",
]),
            base_url in proptest::option::of("https://api\\.example\\.com/v1"),
            api_key_env in proptest::option::of("[A-Z_][A-Z0-9_]{2,20}"),
            timeout in 1u64..=600u64,
            max_connections in 1u32..=500u32,
        ) {
            // Build a YAML string that does NOT include `auth_method`
            let mut yaml = format!(
                "name: \"{name}\"\ntype: \"{provider_type}\"\ntimeout_seconds: {timeout}\nmax_connections: {max_connections}\n"
            );
            if let Some(url) = &base_url {
                yaml.push_str(&format!("base_url: \"{url}\"\n"));
            }
            if let Some(key) = &api_key_env {
                yaml.push_str(&format!("api_key_env: \"{key}\"\n"));
            }

            // Deserialize — must succeed
            let provider: Provider = serde_yaml::from_str(&yaml)
                .expect("Provider YAML without auth_method must deserialize successfully");

            // auth_method must be None (backward compatible default)
            prop_assert_eq!(
                provider.auth_method, None,
                "Provider without auth_method field must deserialize with auth_method == None"
            );

            // Sanity: other fields parsed correctly
            prop_assert_eq!(&provider.name, &name);
            prop_assert_eq!(&provider.provider_type, provider_type);
            prop_assert_eq!(provider.timeout_seconds, timeout);
            prop_assert_eq!(provider.max_connections, max_connections);
        }
    }

    // Feature: codex-backend-translation, Property 6: Config Backward Compatibility
    // For all YAML provider configs lacking the three new Codex fields,
    // deserialization succeeds and each new Option<String> field equals None.
    // **Validates: Requirements 10.6, 10.9**
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(50))]

        #[test]
        fn prop_config_backward_compat(
            name in "[a-z]{3,10}",
            provider_type in prop_oneof![
                Just("openai".to_string()),
                Just("anthropic".to_string()),
                Just("bedrock".to_string()),
                Just("ollama".to_string()),
            ],
            auth_method in prop_oneof![
                Just(None::<String>),
                Just(Some("api_key".to_string())),
                Just(Some("oauth".to_string())),
            ],
        ) {
            // Build a YAML string WITHOUT the three new Codex fields
            let auth_line = match &auth_method {
                Some(m) => format!("auth_method: {m}\n"),
                None => String::new(),
            };
            let yaml = format!(
                "name: {name}\ntype: {provider_type}\n{auth_line}timeout_seconds: 30\nmax_connections: 100\n"
            );

            let provider: Provider = serde_yaml::from_str(&yaml).unwrap();
            prop_assert_eq!(provider.codex_base_url_override, None);
            prop_assert_eq!(provider.codex_model_override, None);
            prop_assert_eq!(provider.instructions_override, None);
        }
    }

    // Feature: guardrail-pipelines, Task 3.1: guardrail configuration validation
    // **Validates: Requirements 1.1, 1.2, 1.9, 1.10, 6.3, 6.6, 7.6, 8.7**

    use crate::guardrail::{
        FailurePolicy, GuardrailBindings, GuardrailConfig, GuardrailProviderConfig,
        GuardrailProviderType, InstructionInsertionMode, PipelineConfig, PolicyAction,
        ProviderSettings, RegexPatternConfig, RegexRuleMode, StageConfig, StagePhase,
    };

    fn regex_provider(name: &str) -> GuardrailProviderConfig {
        GuardrailProviderConfig {
            name: name.to_string(),
            provider_type: GuardrailProviderType::Regex,
            failure_policy: FailurePolicy::FailClose,
            timeout_seconds: 5,
            settings: ProviderSettings {
                patterns: vec![RegexPatternConfig {
                    name: "key".to_string(),
                    regex: "sk-[A-Za-z0-9]+".to_string(),
                    entity: "API_KEY".to_string(),
                    mode: RegexRuleMode::Deny,
                }],
                ..Default::default()
            },
        }
    }

    fn stage(name: &str, provider: &str) -> StageConfig {
        StageConfig {
            name: name.to_string(),
            provider: provider.to_string(),
            phase: StagePhase::PreCall,
            action: PolicyAction::Block,
        }
    }

    /// A minimal guardrail config: one regex provider, one single-stage pipeline.
    fn minimal_guardrails() -> GuardrailConfig {
        GuardrailConfig {
            providers: vec![regex_provider("scanner")],
            pipelines: vec![PipelineConfig {
                name: "standard".to_string(),
                stages: vec![stage("block-keys", "scanner")],
                redaction_notice_instruction: None,
                instruction_insertion_mode: InstructionInsertionMode::default(),
                failover_on_refusal: false,
            refusal_phrase_list: None,
            tool_result: crate::guardrail::config::ToolResultPhaseConfig::default(),
            tool_call: crate::guardrail::config::ToolCallPhaseConfig::default(),
        }],
        global_default_pipeline: None,
        bindings: GuardrailBindings::default(),
        ..Default::default()
    }
}

    fn config_with_guardrails(guardrails: GuardrailConfig) -> Config {
        let mut config = minimal_valid_config();
        config.guardrails = Some(guardrails);
        config
    }

    #[test]
    fn test_guardrail_valid_config_accepted() {
        let config = config_with_guardrails(minimal_guardrails());
        let result = config.validate();
        assert!(
            result.is_ok(),
            "Valid guardrail config should be accepted: {:?}",
            result
        );
    }

    #[test]
    fn test_guardrail_none_section_accepted() {
        // Absent guardrails section disables validation entirely.
        let config = minimal_valid_config();
        assert!(config.guardrails.is_none());
        assert!(config.validate().is_ok());
    }

    // Feature: indirect-injection-defense, task 1.3/1.4 — phase × action
    // matrix and unicode_stego threshold bounds.

    #[test]
    fn test_guardrail_matrix_rejects_replace_in_inbound_phases() {
        for phase in [StagePhase::PreCall, StagePhase::ToolResult] {
            let mut guardrails = minimal_guardrails();
            guardrails.pipelines[0].stages = vec![StageConfig {
                name: "bad".to_string(),
                provider: "scanner".to_string(),
                phase,
                action: PolicyAction::ReplaceWithPolicyMessage,
            }];
            let config = config_with_guardrails(guardrails);
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|e| matches!(
                    e,
                    ValidationError::GuardrailInvalidPhaseAction {
                        phase: p, ..
                    } if p == phase.as_str()
                )),
                "phase {phase:?} + replace_with_policy_message must be rejected: {errors:?}"
            );
        }
    }

    #[test]
    fn test_guardrail_matrix_accepts_all_actions_in_outbound_and_tool_call_phases() {
        for phase in [StagePhase::PostCall, StagePhase::ToolCall] {
            for action in [
                PolicyAction::Allow,
                PolicyAction::Block,
                PolicyAction::Mask,
                PolicyAction::Redact,
                PolicyAction::ReplaceWithPolicyMessage,
            ] {
                let mut guardrails = minimal_guardrails();
                guardrails.pipelines[0].stages = vec![StageConfig {
                    name: "ok".to_string(),
                    provider: "scanner".to_string(),
                    phase,
                    action,
                }];
                let config = config_with_guardrails(guardrails);
                assert!(
                    config.validate().is_ok(),
                    "phase {phase:?} + {action:?} must be accepted"
                );
            }
        }
    }

    #[test]
    fn test_guardrail_matrix_accepts_field_actions_in_inbound_phases() {
        // allow/block/mask/redact are valid in every phase (design §2.4 rows
        // 1–2).
        for phase in [StagePhase::PreCall, StagePhase::ToolResult] {
            for action in [
                PolicyAction::Allow,
                PolicyAction::Block,
                PolicyAction::Mask,
                PolicyAction::Redact,
            ] {
                let mut guardrails = minimal_guardrails();
                guardrails.pipelines[0].stages = vec![StageConfig {
                    name: "ok".to_string(),
                    provider: "scanner".to_string(),
                    phase,
                    action,
                }];
                let config = config_with_guardrails(guardrails);
                assert!(
                    config.validate().is_ok(),
                    "phase {phase:?} + {action:?} must be accepted"
                );
            }
        }
    }

    fn stego_provider(name: &str) -> GuardrailProviderConfig {
        GuardrailProviderConfig {
            name: name.to_string(),
            provider_type: GuardrailProviderType::UnicodeStego,
            failure_policy: FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: ProviderSettings::default(),
        }
    }

    #[test]
    fn test_guardrail_stego_defaults_accepted() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(stego_provider("stego"));
        guardrails.pipelines[0].stages.push(StageConfig {
            name: "tool-result-scan".to_string(),
            provider: "stego".to_string(),
            phase: StagePhase::ToolResult,
            action: PolicyAction::Mask,
        });
        let config = config_with_guardrails(guardrails);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_guardrail_stego_threshold_out_of_range_rejected() {
        for field in [
            "zero_width_threshold",
            "tag_chars_threshold",
            "bidi_threshold",
        ] {
            let mut guardrails = minimal_guardrails();
            let mut provider = stego_provider("stego");
            let yaml = format!("{field}: 1001");
            provider.settings.unicode_stego =
                serde_yaml::from_str(&yaml).expect("valid stego settings");
            guardrails.providers.push(provider);
            let config = config_with_guardrails(guardrails);
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|e| matches!(
                    e,
                    ValidationError::GuardrailStegoThresholdOutOfRange {
                        field: f, value: 1001, ..
                    } if f == field
                )),
                "{field} = 1001 must be rejected: {errors:?}"
            );
        }
    }

    #[test]
    fn test_guardrail_stego_threshold_upper_bound_accepted() {
        let mut guardrails = minimal_guardrails();
        let mut provider = stego_provider("stego");
        provider.settings.unicode_stego = serde_yaml::from_str(
            "zero_width_threshold: 1000\ntag_chars_threshold: 1000\nbidi_threshold: 1000\n",
        )
        .expect("valid stego settings");
        guardrails.providers.push(provider);
        let config = config_with_guardrails(guardrails);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_guardrail_empty_pipeline_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.pipelines[0].stages.clear();
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailEmptyPipeline(name) if name == "standard"
            )),
            "Should reject a pipeline with no stages: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_duplicate_pipeline_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.pipelines.push(PipelineConfig {
        name: "standard".to_string(),
        stages: vec![stage("dup", "scanner")],
        redaction_notice_instruction: None,
        instruction_insertion_mode: InstructionInsertionMode::default(),
        failover_on_refusal: false,
        refusal_phrase_list: None,
        tool_result: crate::guardrail::config::ToolResultPhaseConfig::default(),
        tool_call: crate::guardrail::config::ToolCallPhaseConfig::default(),
    });
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailDuplicatePipeline(name) if name == "standard"
            )),
            "Should reject duplicate pipeline names: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_undeclared_provider_rejected_with_context() {
        let mut guardrails = minimal_guardrails();
        // Stage index 1 references an undeclared provider.
        guardrails.pipelines[0]
            .stages
            .push(stage("second", "missing-provider"));
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailUndeclaredProvider { pipeline, stage_index, provider }
                    if pipeline == "standard" && *stage_index == 1 && provider == "missing-provider"
            )),
            "Should identify pipeline, stage index, and provider name: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_undefined_binding_pipeline_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails
            .bindings
            .model_groups
            .insert("gpt-4o-group".to_string(), "nonexistent".to_string());
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailUndefinedBindingPipeline { target, pipeline }
                    if target == "model_groups.gpt-4o-group" && pipeline == "nonexistent"
            )),
            "Should identify binding target and undefined pipeline: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_binding_to_defined_pipeline_accepted() {
        let mut guardrails = minimal_guardrails();
        guardrails
            .bindings
            .routes
            .insert("/v1/chat/completions".to_string(), "standard".to_string());
        let config = config_with_guardrails(guardrails);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_guardrail_undefined_global_default_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.global_default_pipeline = Some("ghost".to_string());
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailUndefinedGlobalDefault(name) if name == "ghost"
            )),
            "Should reject global_default_pipeline referencing an undefined pipeline: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_defined_global_default_accepted() {
        let mut guardrails = minimal_guardrails();
        guardrails.global_default_pipeline = Some("standard".to_string());
        let config = config_with_guardrails(guardrails);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn test_guardrail_presidio_empty_entities_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(GuardrailProviderConfig {
            name: "pii".to_string(),
            provider_type: GuardrailProviderType::Presidio,
            failure_policy: FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: ProviderSettings {
                endpoint: Some("http://presidio:3000/analyze".to_string()),
                entities: vec![], // empty → rejected (Req 6.3)
                ..Default::default()
            },
        });
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailPresidioNoEntities { provider } if provider == "pii"
            )),
            "Should reject presidio provider with empty entity list: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_confidence_threshold_out_of_range_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(GuardrailProviderConfig {
            name: "pii".to_string(),
            provider_type: GuardrailProviderType::Presidio,
            failure_policy: FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: ProviderSettings {
                endpoint: Some("http://presidio:3000/analyze".to_string()),
                entities: vec!["EMAIL_ADDRESS".to_string()],
                confidence_threshold: Some(1.5), // out of range (Req 6.6)
                ..Default::default()
            },
        });
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailThresholdOutOfRange { provider, field, .. }
                    if provider == "pii" && field == "confidence_threshold"
            )),
            "Should reject confidence_threshold outside 0.0..=1.0: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_semantic_thresholds_out_of_range_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(GuardrailProviderConfig {
            name: "semantic".to_string(),
            provider_type: GuardrailProviderType::Semantic,
            failure_policy: FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: ProviderSettings {
                allow_threshold: Some(-0.1), // out of range (Req 7.6)
                deny_threshold: Some(2.0),   // out of range (Req 7.6)
                ..Default::default()
            },
        });
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        let out_of_range: Vec<&str> = errors
            .iter()
            .filter_map(|e| match e {
                ValidationError::GuardrailThresholdOutOfRange { field, .. } => Some(field.as_str()),
                _ => None,
            })
            .collect();
        assert!(
            out_of_range.contains(&"allow_threshold") && out_of_range.contains(&"deny_threshold"),
            "Should reject both semantic thresholds outside 0.0..=1.0: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_threshold_at_bounds_accepted() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(GuardrailProviderConfig {
            name: "semantic".to_string(),
            provider_type: GuardrailProviderType::Semantic,
            failure_policy: FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: ProviderSettings {
                allow_threshold: Some(0.0),
                deny_threshold: Some(1.0),
                ..Default::default()
            },
        });
        let config = config_with_guardrails(guardrails);
        assert!(
            config.validate().is_ok(),
            "Thresholds at 0.0 and 1.0 bounds should be accepted"
        );
    }

    #[test]
    fn test_guardrail_regex_pattern_cap_rejected() {
        let mut guardrails = minimal_guardrails();
        let patterns: Vec<RegexPatternConfig> = (0..257)
            .map(|i| RegexPatternConfig {
                name: format!("p{i}"),
                regex: "a".to_string(),
                entity: "X".to_string(),
                mode: RegexRuleMode::Deny,
            })
            .collect();
        guardrails.providers[0].settings.patterns = patterns;
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailTooManyPatterns { provider, count, max }
                    if provider == "scanner" && *count == 257 && *max == 256
            )),
            "Should reject regex provider exceeding 256 patterns: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_duplicate_provider_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.providers.push(regex_provider("scanner"));
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailDuplicateProvider(name) if name == "scanner"
            )),
            "Should reject duplicate provider names: {:?}",
            errors
        );
    }

    // Feature: guardrail-pipelines, Task 16.3: Refusal_Phrase_List override validation
    // **Validates: Requirements 12.2, 12.13**

    #[test]
    fn test_guardrail_refusal_phrase_list_empty_entry_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.pipelines[0].refusal_phrase_list = Some(vec![
            "i can't help".to_string(),
            "".to_string(), // empty → rejected (Req 12.13)
        ]);
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailInvalidRefusalPhrase { pipeline_name, index, reason, .. }
                    if pipeline_name == "standard" && *index == 1 && reason == "empty refusal phrase"
            )),
            "Should reject empty refusal phrase entry: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_refusal_phrase_list_invalid_regex_rejected() {
        let mut guardrails = minimal_guardrails();
        guardrails.pipelines[0].refusal_phrase_list = Some(vec![
            "i can'?t (help|assist)".to_string(), // valid
            "(unclosed".to_string(),              // invalid regex → rejected (Req 12.13)
        ]);
        let config = config_with_guardrails(guardrails);

        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ValidationError::GuardrailInvalidRefusalPhrase { pipeline_name, index, pattern, .. }
                    if pipeline_name == "standard" && *index == 1 && pattern == "(unclosed"
            )),
            "Should reject uncompilable regex refusal phrase entry: {:?}",
            errors
        );
    }

    #[test]
    fn test_guardrail_refusal_phrase_list_valid_entries_accepted() {
        let mut guardrails = minimal_guardrails();
        guardrails.pipelines[0].refusal_phrase_list = Some(vec![
            "i can'?t (help|assist) with".to_string(),
            "i'?m (sorry|unable)".to_string(),
            "as an ai".to_string(),
        ]);
        let config = config_with_guardrails(guardrails);
        assert!(
            config.validate().is_ok(),
            "Valid refusal phrase list should be accepted"
        );
    }

    #[test]
    fn test_guardrail_refusal_phrase_list_none_accepted() {
        // When refusal_phrase_list is None, default list is used — no validation needed.
        let guardrails = minimal_guardrails();
        assert!(guardrails.pipelines[0].refusal_phrase_list.is_none());
        let config = config_with_guardrails(guardrails);
        assert!(config.validate().is_ok());
    }

    // ---------------------------------------------------------------------
    // Feature: guardrail-pipelines, Task 3.2 — Property 3: Pipeline
    // configuration validation.
    // **Validates: Requirements 1.1, 1.2, 1.9, 1.10**
    //
    // For any generated guardrail configuration, validation succeeds *if and
    // only if* every pipeline name is unique, every pipeline has at least one
    // stage, every stage references a declared provider, and every binding
    // references a defined pipeline; otherwise it fails with an error that
    // identifies the offending pipeline name / stage index / provider name /
    // binding target.
    //
    // Generators are deliberately constrained so the ONLY possible validation
    // failures are the four Property-3 conditions: the three declared providers
    // are always unique and valid; pipeline names are always non-empty; there
    // is no global default; and no thresholds / entities / pattern caps are
    // exercised. This lets the test independently recompute expected validity
    // and match it exactly (both directions of the iff). `PolicyAction` and
    // `StagePhase` are enums, so an invalid action/phase is unrepresentable and
    // rejected at deserialization — validity is structurally guaranteed and not
    // separately generated here.

    /// Provider names declared by every generated config.
    const P3_DECLARED_PROVIDERS: [&str; 3] = ["p0", "p1", "p2"];
    /// Candidate provider references for stages; the last two are undeclared.
    const P3_PROVIDER_REFS: [&str; 5] = ["p0", "p1", "p2", "ghostA", "ghostB"];
    /// Candidate pipeline names (a small pool so duplicates arise naturally).
    const P3_PIPELINE_NAMES: [&str; 3] = ["pipeA", "pipeB", "pipeC"];
    /// Candidate binding pipeline references; `undefX` is never a defined name.
    const P3_BINDING_REFS: [&str; 4] = ["pipeA", "pipeB", "pipeC", "undefX"];

    #[derive(Debug, Clone)]
    struct P3Stage {
        provider_ref: String,
        action: PolicyAction,
        phase: StagePhase,
    }

    #[derive(Debug, Clone)]
    struct P3Pipeline {
        name: String,
        stages: Vec<P3Stage>,
    }

    #[derive(Debug, Clone)]
    struct P3Binding {
        kind: usize, // 0 = virtual_keys, 1 = model_groups, 2 = routes
        target: String,
        pipeline_ref: String,
    }

    fn p3_arb_action() -> impl Strategy<Value = PolicyAction> {
        prop::sample::select(vec![
            PolicyAction::Allow,
            PolicyAction::Block,
            PolicyAction::Mask,
            PolicyAction::Redact,
            PolicyAction::ReplaceWithPolicyMessage,
        ])
    }

    fn p3_arb_phase() -> impl Strategy<Value = StagePhase> {
        prop::sample::select(vec![
            StagePhase::PreCall,
            StagePhase::PostCall,
            StagePhase::ToolResult,
            StagePhase::ToolCall,
        ])
    }

    fn p3_arb_stage() -> impl Strategy<Value = P3Stage> {
        (
            0usize..P3_PROVIDER_REFS.len(),
            p3_arb_action(),
            p3_arb_phase(),
        )
            .prop_map(|(pidx, action, phase)| P3Stage {
                provider_ref: P3_PROVIDER_REFS[pidx].to_string(),
                action,
                phase,
            })
    }

    fn p3_arb_pipeline() -> impl Strategy<Value = P3Pipeline> {
        (
            0usize..P3_PIPELINE_NAMES.len(),
            prop::collection::vec(p3_arb_stage(), 0..=3),
        )
            .prop_map(|(nidx, stages)| P3Pipeline {
                name: P3_PIPELINE_NAMES[nidx].to_string(),
                stages,
            })
    }

    fn p3_arb_binding() -> impl Strategy<Value = P3Binding> {
        (0usize..3, 0usize..4, 0usize..P3_BINDING_REFS.len()).prop_map(|(kind, tidx, ridx)| {
            // Targets are always valid for their kind (model groups t0..t3
            // exist in the generated config; routes come from the known
            // list) so target validation never fails here.
            let target = match kind {
                2 => KNOWN_GUARDRAIL_ROUTES[tidx].to_string(),
                _ => format!("t{tidx}"),
            };
            P3Binding {
                kind,
                target,
                pipeline_ref: P3_BINDING_REFS[ridx].to_string(),
            }
        })
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_guardrail_config_validation_iff(
            gen_pipelines in prop::collection::vec(p3_arb_pipeline(), 1..=4),
            gen_bindings in prop::collection::vec(p3_arb_binding(), 0..=4),
        ) {
            use std::collections::{HashMap, HashSet};

            // --- Build the guardrail config from the generated data. ---
            let providers: Vec<GuardrailProviderConfig> =
                P3_DECLARED_PROVIDERS.iter().map(|n| regex_provider(n)).collect();

            let pipeline_configs: Vec<PipelineConfig> = gen_pipelines
                .iter()
                .map(|p| PipelineConfig {
                    name: p.name.clone(),
                    stages: p
                        .stages
                        .iter()
                        .enumerate()
                        .map(|(i, s)| StageConfig {
                            name: format!("s{i}"),
                            provider: s.provider_ref.clone(),
                            phase: s.phase,
                            action: s.action,
                        })
                        .collect(),
        redaction_notice_instruction: None,
        instruction_insertion_mode: InstructionInsertionMode::default(),
        failover_on_refusal: false,
        refusal_phrase_list: None,
        tool_result: crate::guardrail::config::ToolResultPhaseConfig::default(),
        tool_call: crate::guardrail::config::ToolCallPhaseConfig::default(),
    })
    .collect();

            let mut binding_cfg = GuardrailBindings::default();
            for b in &gen_bindings {
                let map = match b.kind {
                    0 => &mut binding_cfg.virtual_keys,
                    1 => &mut binding_cfg.model_groups,
                    _ => &mut binding_cfg.routes,
                };
                map.insert(b.target.clone(), b.pipeline_ref.clone());
            }

            let guardrails = GuardrailConfig {
                providers,
                pipelines: pipeline_configs,
                global_default_pipeline: None,
                bindings: binding_cfg.clone(),
                ..Default::default()
            };
            let mut config = config_with_guardrails(guardrails);
            // Virtual-key bindings require enforcement other than disabled,
            // and model-group bindings require the group to exist.
            config.virtual_keys.enforcement = crate::config::EnforcementMode::Optional;
            let base_group = config.model_groups[0].clone();
            for i in 0..4 {
                let mut group = base_group.clone();
                group.name = format!("t{i}");
                config.model_groups.push(group);
            }

            // --- Independently recompute expected validity + offending items. ---
            let declared: HashSet<&str> = P3_DECLARED_PROVIDERS.iter().copied().collect();
            let defined: HashSet<&str> =
                gen_pipelines.iter().map(|p| p.name.as_str()).collect();

            // Req 1.1: duplicate pipeline names.
            let mut seen: HashSet<&str> = HashSet::new();
            let mut dup_names: HashSet<&str> = HashSet::new();
            for p in &gen_pipelines {
                if !seen.insert(p.name.as_str()) {
                    dup_names.insert(p.name.as_str());
                }
            }

            // Req 1.1: pipelines must contain at least one stage.
            let empty_names: HashSet<&str> = gen_pipelines
                .iter()
                .filter(|p| p.stages.is_empty())
                .map(|p| p.name.as_str())
                .collect();

            // Req 1.2 / 1.9: stages referencing an undeclared provider,
            // identified by (pipeline name, stage index, provider name).
            let mut undeclared: Vec<(String, usize, String)> = Vec::new();
            for p in &gen_pipelines {
                for (i, s) in p.stages.iter().enumerate() {
                    if !declared.contains(s.provider_ref.as_str()) {
                        undeclared.push((p.name.clone(), i, s.provider_ref.clone()));
                    }
                }
            }

            // Req 1.10: bindings referencing an undefined pipeline, identified
            // by (binding target, pipeline name).
            let mut undefined_bindings: Vec<(String, String)> = Vec::new();
            let binding_kinds: [(&str, &HashMap<String, String>); 3] = [
                ("virtual_keys", &binding_cfg.virtual_keys),
                ("model_groups", &binding_cfg.model_groups),
                ("routes", &binding_cfg.routes),
            ];
            for (kind, map) in binding_kinds {
                for (target, pref) in map {
                    if !defined.contains(pref.as_str()) {
                        undefined_bindings.push((format!("{kind}.{target}"), pref.clone()));
                    }
                }
            }

            // Design §2.4: phase × action matrix — `replace_with_policy_message`
            // is invalid for the two inbound phases.
            let matrix_violations: Vec<(&str, usize)> = gen_pipelines
                .iter()
                .flat_map(|p| p.stages.iter().enumerate().map(move |(i, s)| (p, i, s)))
                .filter(|(_, _, s)| {
                    matches!(
                        (s.phase, s.action),
                        (
                            StagePhase::PreCall | StagePhase::ToolResult,
                            PolicyAction::ReplaceWithPolicyMessage
                        )
                    )
                })
                .map(|(p, i, _)| (p.name.as_str(), i))
                .collect();

    let expected_valid = dup_names.is_empty()
        && empty_names.is_empty()
        && undeclared.is_empty()
        && undefined_bindings.is_empty()
        && matrix_violations.is_empty();

            // --- Property: validation succeeds iff no offending condition. ---
            let result = config.validate();
            prop_assert_eq!(
                result.is_ok(),
                expected_valid,
                "validate().is_ok() must equal expected_valid; errors: {:?}",
                result.as_ref().err()
            );

            // --- When invalid, each offending item is identified with context. ---
            if let Err(errors) = result {
                for name in &dup_names {
                    prop_assert!(
                        errors.iter().any(|e| matches!(
                            e,
                            ValidationError::GuardrailDuplicatePipeline(n) if n == name
                        )),
                        "missing GuardrailDuplicatePipeline for {:?} in {:?}",
                        name, errors
                    );
                }
                for name in &empty_names {
                    prop_assert!(
                        errors.iter().any(|e| matches!(
                            e,
                            ValidationError::GuardrailEmptyPipeline(n) if n == name
                        )),
                        "missing GuardrailEmptyPipeline for {:?} in {:?}",
                        name, errors
                    );
                }
                for (pname, sidx, prov) in &undeclared {
                    prop_assert!(
                        errors.iter().any(|e| matches!(
                            e,
                            ValidationError::GuardrailUndeclaredProvider { pipeline, stage_index, provider }
                                if pipeline == pname && stage_index == sidx && provider == prov
                        )),
                        "missing GuardrailUndeclaredProvider for ({:?}, {}, {:?}) in {:?}",
                        pname, sidx, prov, errors
                    );
                }
                for (target, pref) in &undefined_bindings {
                    prop_assert!(
                        errors.iter().any(|e| matches!(
                            e,
                            ValidationError::GuardrailUndefinedBindingPipeline { target: t, pipeline }
                                if t == target && pipeline == pref
                        )),
                        "missing GuardrailUndefinedBindingPipeline for ({:?}, {:?}) in {:?}",
                        target, pref, errors
                    );
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Feature: guardrail-pipelines, Task 16.6 — Property 34: Refusal
    // phrase-list validation rejects malformed entries.
    // **Validates: Requirements 12.13**
    //
    // For any generated refusal_phrase_list, validation rejects the config iff
    // the list contains an empty entry OR an uncompilable regex entry, and
    // identifies the offending entry via GuardrailInvalidRefusalPhrase. A valid,
    // non-empty list of compilable regex/phrase entries passes validation.

    /// Generate a string that is a valid regex when compiled case-insensitively.
    /// Uses a fixed pool of known-valid patterns to avoid slow filtering.
    fn arb_valid_regex_phrase() -> impl Strategy<Value = String> {
        prop::sample::select(vec![
            "i can'?t (help|assist) with".to_string(),
            "i'?m (sorry|unable)".to_string(),
            "as an ai".to_string(),
            "i must decline".to_string(),
            "i cannot comply".to_string(),
            "not able to".to_string(),
            "refuse to".to_string(),
            "will not help".to_string(),
            "against my (policy|guidelines)".to_string(),
            "harmful content".to_string(),
        ])
    }

    /// Generate a string that is NOT compilable as a regex.
    fn arb_invalid_regex() -> impl Strategy<Value = String> {
        // Unbalanced parens/brackets produce regex compile errors.
        prop::sample::select(vec![
            "[invalid".to_string(),
            "(unclosed".to_string(),
            "(?P<bad".to_string(),
            "[z-a]".to_string(),
            "***".to_string(),
            "+start".to_string(),
            "(?:".to_string(),
        ])
    }

    /// The three categories an entry can fall into.
    #[derive(Debug, Clone)]
    enum PhraseEntry {
        Valid(String),
        Empty,
        InvalidRegex(String),
    }

    fn arb_phrase_entry() -> impl Strategy<Value = PhraseEntry> {
        prop_oneof![
            3 => arb_valid_regex_phrase().prop_map(PhraseEntry::Valid),
            1 => Just(PhraseEntry::Empty),
            1 => arb_invalid_regex().prop_map(PhraseEntry::InvalidRegex),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_refusal_phrase_list_validation_rejects_malformed(
            entries in prop::collection::vec(arb_phrase_entry(), 1..=8),
        ) {
            // Build refusal_phrase_list from generated entries.
            let phrase_list: Vec<String> = entries
                .iter()
                .map(|e| match e {
                    PhraseEntry::Valid(s) => s.clone(),
                    PhraseEntry::Empty => String::new(),
                    PhraseEntry::InvalidRegex(s) => s.clone(),
                })
                .collect();

            let mut guardrails = minimal_guardrails();
            guardrails.pipelines[0].refusal_phrase_list = Some(phrase_list.clone());
            let config = config_with_guardrails(guardrails);

            // Independently compute which entries are malformed.
            let malformed_indices: Vec<(usize, &str)> = entries
                .iter()
                .enumerate()
                .filter_map(|(i, e)| match e {
                    PhraseEntry::Empty => Some((i, "empty")),
                    PhraseEntry::InvalidRegex(_) => Some((i, "regex_error")),
                    PhraseEntry::Valid(_) => None,
                })
                .collect();

            let expected_valid = malformed_indices.is_empty();
            let result = config.validate();

            // Property: validation passes iff no malformed entry exists.
            prop_assert_eq!(
                result.is_ok(),
                expected_valid,
                "validate().is_ok() = {} but expected_valid = {}; phrase_list: {:?}",
                result.is_ok(),
                expected_valid,
                phrase_list
            );

            // When invalid, each malformed entry triggers GuardrailInvalidRefusalPhrase.
            if let Err(ref errors) = result {
                for (idx, kind) in &malformed_indices {
                    let found = errors.iter().any(|e| match e {
                        ValidationError::GuardrailInvalidRefusalPhrase {
                            pipeline_name,
                            index,
                            pattern,
                            reason,
                        } => {
                            pipeline_name == "standard"
                                && *index == *idx
                                && pattern == &phrase_list[*idx]
                                && match *kind {
                                    "empty" => reason.contains("empty"),
                                    _ => !reason.is_empty(), // regex error has non-empty reason
                                }
                        }
                        _ => false,
                    });
                    prop_assert!(
                        found,
                        "missing GuardrailInvalidRefusalPhrase for index {} ({:?}) in {:?}",
                        idx,
                        kind,
                        errors
                    );
                }
            }
        }
    }

    #[test]
    fn test_default_config_template_contains_expected_host_line() {
        // Template-stability guard: the bootstrap host replace targets the
        // exact `  host: "0.0.0.0"` line; if the template drifts, the tray
        // replace would silently miss.
        assert!(
            DEFAULT_CONFIG_TEMPLATE
                .lines()
                .any(|line| line == DEFAULT_TEMPLATE_HOST_LINE),
            "DEFAULT_CONFIG_TEMPLATE must contain the exact line {:?} for the tray host replace",
            DEFAULT_TEMPLATE_HOST_LINE
        );
    }

    #[cfg(not(feature = "tray"))]
    #[test]
    fn test_bootstrap_headless_writes_template_byte_identical() {
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        let created = bootstrap_config_if_missing(&path).unwrap();
        assert!(created);

        let written = std::fs::read_to_string(&path).unwrap();
        assert_eq!(written, DEFAULT_CONFIG_TEMPLATE);
        assert!(written.lines().any(|line| line == DEFAULT_TEMPLATE_HOST_LINE));
    }

    #[cfg(feature = "tray")]
    #[test]
    fn test_bootstrap_tray_writes_loopback_host_with_comment() {
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        let created = bootstrap_config_if_missing(&path).unwrap();
        assert!(created);

        let written = std::fs::read_to_string(&path).unwrap();
        assert_eq!(default_bind_host(), "127.0.0.1");
        assert!(written.contains(
            "  host: \"127.0.0.1\" # tray default: local-only bind so admin is credential-free; set 0.0.0.0 plus admin auth deliberately for LAN exposure"
        ));
        assert!(!written.contains("  host: \"0.0.0.0\""));
        assert_ne!(written, DEFAULT_CONFIG_TEMPLATE);

        // Strict one-line diff: exactly one element (the host line + its
        // original terminator) differs; every other byte is preserved.
        let expected_tray_line = "  host: \"127.0.0.1\" # tray default: local-only bind so admin is credential-free; set 0.0.0.0 plus admin auth deliberately for LAN exposure";
        let written_segments: Vec<&str> = written.split_inclusive('\n').collect();
        let template_segments: Vec<&str> = DEFAULT_CONFIG_TEMPLATE.split_inclusive('\n').collect();
        assert_eq!(
            written_segments.len(),
            template_segments.len(),
            "tray bootstrap must not change the template's line count"
        );
        let diffs: Vec<usize> = (0..written_segments.len())
            .filter(|&i| written_segments[i] != template_segments[i])
            .collect();
        assert_eq!(
            diffs.len(),
            1,
            "exactly one line must differ; differing indices: {:?}",
            diffs
        );
        let diff = diffs[0];
        assert_eq!(
            written_segments[diff].trim_end_matches(['\r', '\n']),
            expected_tray_line
        );
        assert_eq!(
            template_segments[diff].trim_end_matches(['\r', '\n']),
            DEFAULT_TEMPLATE_HOST_LINE
        );
        // The replacement keeps the original line's trailing terminator bytes.
        assert_eq!(
            &written_segments[diff][expected_tray_line.len()..],
            &template_segments[diff][DEFAULT_TEMPLATE_HOST_LINE.len()..]
        );
    }

    #[test]
    fn test_bootstrap_is_noop_when_config_exists() {
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        let original = "server:\n  host: \"192.168.1.10\"\n";
        std::fs::write(&path, original).unwrap();

        let created = bootstrap_config_if_missing(&path).unwrap();
        assert!(!created);

        let unchanged = std::fs::read_to_string(&path).unwrap();
        assert_eq!(unchanged, original);
    }

    #[test]
    fn test_bootstrapped_config_loads_with_default_bind_host() {
        let tempdir = tempfile::tempdir().unwrap();
        let path = tempdir.path().join("config.yaml");

        assert!(bootstrap_config_if_missing(&path).unwrap());

        let config = load_and_validate_config(&path).unwrap();
        assert_eq!(config.server.host, default_bind_host());
    }
    // --- OpenTelemetry config validation (opentelemetry-trace-export,
    // Req 1.1-1.5) ---

    fn telemetry_config(enabled: bool, endpoint: Option<&str>, sampling_ratio: f64) -> Config {
        let mut config = minimal_valid_config();
        config.opentelemetry = crate::telemetry::TelemetryConfig {
            enabled,
            endpoint: endpoint.map(str::to_string),
            sampling_ratio,
            ..Default::default()
        };
        config
    }

    #[test]
    fn opentelemetry_absent_section_is_valid_and_disabled() {
        let config = minimal_valid_config();
        assert!(!config.opentelemetry.enabled);
        assert!(config.validate().is_ok());
    }

    #[test]
    fn opentelemetry_enabled_missing_endpoint_rejected() {
        for endpoint in [None, Some("")] {
            let config = telemetry_config(true, endpoint, 1.0);
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, .. }
                    if field == "opentelemetry.endpoint"
                )),
                "endpoint {endpoint:?} should be rejected when enabled"
            );
        }
    }

    #[test]
    fn opentelemetry_enabled_invalid_endpoint_url_rejected() {
        for endpoint in [
            "not-a-url",
            "ftp://collector:4318/v1/traces",
            "localhost:4318/v1/traces",
        ] {
            let config = telemetry_config(true, Some(endpoint), 1.0);
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, expected, .. }
                    if field == "opentelemetry.endpoint"
                        && expected.contains("http/https URL")
                )),
                "endpoint {endpoint} should be rejected"
            );
        }
    }

    #[test]
    fn opentelemetry_enabled_valid_http_and_https_endpoints_accepted() {
        for endpoint in [
            "http://localhost:4318/v1/traces",
            "https://collector.internal:4318/v1/traces",
        ] {
            let config = telemetry_config(true, Some(endpoint), 1.0);
            assert!(
                config.validate().is_ok(),
                "endpoint {endpoint} should be valid"
            );
        }
    }

    #[test]
    fn opentelemetry_sampling_ratio_out_of_range_rejected_with_range() {
        for ratio in [1.5, -0.1] {
            let config = telemetry_config(true, Some("http://localhost:4318/v1/traces"), ratio);
            let errors = config.validate().unwrap_err();
            assert!(
                errors.iter().any(|error| matches!(
                    error,
                    ValidationError::InvalidValue { field, expected, .. }
                    if field == "opentelemetry.sampling_ratio"
                        && expected.contains("[0.0, 1.0]")
                )),
                "sampling_ratio {ratio} should be rejected with the allowed range"
            );
        }
    }

    #[test]
    fn opentelemetry_sampling_ratio_boundaries_accepted() {
        for ratio in [0.0, 1.0] {
            let config = telemetry_config(true, Some("http://localhost:4318/v1/traces"), ratio);
            assert!(
                config.validate().is_ok(),
                "sampling_ratio {ratio} should be valid"
            );
        }
    }

    #[test]
    fn opentelemetry_disabled_but_invalid_is_still_rejected() {
        // Dormant-but-broken configs are reported (Req 1.5): ratio out of
        // bounds and a malformed endpoint both fail even with enabled=false.
        let config = telemetry_config(false, Some("not-a-url"), 1.0);
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "opentelemetry.endpoint"
        )));

        let config = telemetry_config(false, None, 2.0);
        let errors = config.validate().unwrap_err();
        assert!(errors.iter().any(|error| matches!(
            error,
            ValidationError::InvalidValue { field, .. }
            if field == "opentelemetry.sampling_ratio"
        )));
    }

#[test]
fn opentelemetry_disabled_missing_endpoint_is_valid() {
    // No endpoint requirement while dormant (only ratio/URL validity
    // apply when disabled).
    let config = telemetry_config(false, None, 1.0);
    assert!(config.validate().is_ok());
}

// --- Model deprecations config validation (model-deprecation-alerts,
// Req 2.2, 7.4) ---

#[test]
fn model_deprecations_absent_section_applies_defaults_and_validates() {
    // Dormant-default pattern: minimal_valid_config has no
    // `model_deprecations:` source section — the struct default applies
    // (30-day warning window) and the config still validates.
    let config = minimal_valid_config();
    assert_eq!(config.model_deprecations.warn_days_before, 30);
    assert!(config.validate().is_ok());

    // Same via YAML: a config without the `model_deprecations:` key
    // deserializes with the default section.
    let yaml = r#"
warn_days_before: 45
"#;
    let with_section: ModelDeprecationsConfig = serde_yaml::from_str(yaml).unwrap();
    assert_eq!(with_section.warn_days_before, 45);
}

#[test]
fn model_deprecations_section_serde_round_trips_with_model_fields() {
    // Section-level round-trip: serialize → deserialize is identity.
    let section = ModelDeprecationsConfig { warn_days_before: 14 };
    let serialized = serde_yaml::to_string(&section).unwrap();
    let reparsed: ModelDeprecationsConfig = serde_yaml::from_str(&serialized).unwrap();
    assert_eq!(reparsed, section);

    // Per-model fields round-trip through a model group and keep the
    // exact wire strings receivers match on.
    let mut config = minimal_valid_config();
    config.model_deprecations = section;
    config.model_groups[0].models[0].deprecation_date =
        Some("2027-01-15".to_string());
    config.model_groups[0].models[0].replacement_model =
        Some("gpt-4-successor".to_string());
    let serialized_group = serde_yaml::to_string(&config.model_groups).unwrap();
    assert!(serialized_group.contains("deprecation_date: 2027-01-15"));
    assert!(serialized_group.contains("replacement_model: gpt-4-successor"));
    let reparsed_groups: Vec<ModelGroup> =
        serde_yaml::from_str(&serialized_group).unwrap();
    assert_eq!(reparsed_groups, config.model_groups);
    assert_eq!(
        reparsed_groups[0].models[0].deprecation_date.as_deref(),
        Some("2027-01-15")
    );
    assert_eq!(
        reparsed_groups[0].models[0].replacement_model.as_deref(),
        Some("gpt-4-successor")
    );

    // Absent per-model keys deserialize to None (backward compatible).
    let legacy_yaml = r#"
name: legacy-group
models:
- provider: test-provider
  model: legacy-model
"#;
    let legacy_group: ModelGroup = serde_yaml::from_str(legacy_yaml).unwrap();
    assert_eq!(legacy_group.models[0].deprecation_date, None);
    assert_eq!(legacy_group.models[0].replacement_model, None);
}

#[test]
fn model_deprecations_invalid_date_rejected_with_group_provider_model() {
    let mut config = minimal_valid_config();
    config.model_groups[0].models[0].deprecation_date = Some("15.01.2027".to_string());
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, value, .. }
        if field == "model_groups.test-group.models.gpt-4.deprecation_date (provider: test-provider)"
            && value == "15.01.2027"
    )));
}

#[test]
fn model_deprecations_valid_iso8601_date_and_datetime_accepted() {
    for date in ["2027-01-15", "2027-01-15T00:00:00Z"] {
        let mut config = minimal_valid_config();
        config.model_groups[0].models[0].deprecation_date = Some(date.to_string());
        assert!(
            config.validate().is_ok(),
            "deprecation_date {date} should be valid"
        );
    }
}

#[test]
fn model_deprecations_blank_replacement_model_rejected() {
    let mut config = minimal_valid_config();
    config.model_groups[0].models[0].replacement_model = Some("   ".to_string());
    let errors = config.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "model_groups.test-group.models.gpt-4.replacement_model (provider: test-provider)"
    )));
}

#[test]
fn model_deprecations_warn_days_before_bounds_validated() {
    // 0 and 366 rejected (0 would disable warnings entirely; 366 exceeds
    // a year of lead time).
    for warn_days_before in [0u32, 366] {
        let mut config = minimal_valid_config();
        config.model_deprecations.warn_days_before = warn_days_before;
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ValidationError::InvalidValue { field, value, .. }
                if field == "model_deprecations.warn_days_before"
                    && value == &warn_days_before.to_string()
            )),
            "warn_days_before {warn_days_before} should be rejected"
        );
    }
        // 1 and 365 accepted (boundary values).
        for warn_days_before in [1u32, 365] {
            let mut config = minimal_valid_config();
            config.model_deprecations.warn_days_before = warn_days_before;
            assert!(
                config.validate().is_ok(),
                "warn_days_before {warn_days_before} should be valid"
            );
        }
    }

    // --- Config history config validation (config-change-safety-net,
    // Req 7.2) ---

    #[test]
    fn config_history_max_snapshots_bounds_validated() {
        // 0 (disabled) and 10_000 accepted; 10_001 rejected.
        for max_snapshots in [0u32, 10_000] {
            let mut config = minimal_valid_config();
            config.config_history.max_snapshots = max_snapshots;
            assert!(
                config.validate().is_ok(),
                "max_snapshots {max_snapshots} should be valid"
            );
        }
        let mut config = minimal_valid_config();
        config.config_history.max_snapshots = 10_001;
        let errors = config.validate().unwrap_err();
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ValidationError::InvalidValue { field, value, .. }
                if field == "config_history.max_snapshots" && value == "10001"
            )),
            "max_snapshots 10001 should be rejected"
        );
    }

 // --- Performance alerts config validation (performance-alerts,
 // Req 4.1) ---

 #[test]
 fn performance_alerts_absent_section_applies_defaults_and_validates() {
 // Absent section default: enabled (Req 4.1).
 let config = minimal_valid_config();
 assert!(config.performance_alerts.enabled);
 assert!(config.validate().is_ok());

 // Explicit section parses.
 let yaml = "enabled: false";
 let section: PerformanceAlertsConfig = serde_yaml::from_str(yaml).unwrap();
 assert!(!section.enabled);

 // Empty section applies defaults.
 let empty: PerformanceAlertsConfig = serde_yaml::from_str("{}").unwrap();
 assert_eq!(empty, PerformanceAlertsConfig::default());
 }

 #[test]
 fn performance_alerts_section_serde_round_trips() {
 for enabled in [true, false] {
 let section = PerformanceAlertsConfig { enabled };
 let serialized = serde_yaml::to_string(&section).unwrap();
 assert_eq!(serialized, format!("enabled: {enabled}\n"));
 let reparsed: PerformanceAlertsConfig =
 serde_yaml::from_str(&serialized).unwrap();
 assert_eq!(reparsed, section);
 }
 }

 #[test]
 fn performance_alerts_absent_section_defaults_through_real_load() {
 // The real entry point shared by startup and hot-reload
 // (`load_and_validate_config`) deserializes the full document, so
 // a complete config without a `performance_alerts` section loads
 // with the absent-section default enabled (Req 4.1).
 let tempdir = tempfile::tempdir().unwrap();
 let path = tempdir.path().join("config.yaml");
 std::fs::write(
 &path,
 r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
"#,
 )
 .unwrap();
 let config = load_and_validate_config(&path).unwrap();
 assert!(config.performance_alerts.enabled);
 }

 #[test]
 fn performance_alerts_unknown_key_rejected_naming_the_field() {
 // Through the same real load path (hot-reload deserializes this way
 // too): an unknown key under `performance_alerts` is rejected by
 // `deny_unknown_fields` with the field named, so typos fail at
 // write time instead of silently no-opping.
 let tempdir = tempfile::tempdir().unwrap();
 let path = tempdir.path().join("config.yaml");
 std::fs::write(
 &path,
 r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
performance_alerts:
  performence: true
"#,
 )
 .unwrap();
 let error = load_and_validate_config(&path)
 .expect_err("unknown key must be rejected");
 assert!(
 error.contains("performence"),
 "error should name the unknown field: {error}"
 );
 }

 #[test]
 fn performance_alerts_default_filter_includes_performance_anomaly() {
 // Default endpoint filters are `events` absent = all types, so
 // `performance.anomaly` rides default-on (Req 4.1): None subscribes
 // to every variant, and the wire name round-trips through the
 // serde rename receivers match on.
 let endpoint = WebhookEndpoint {
 url: "https://hooks.example.com/all".to_string(),
 secret: None,
 events: None,
 };
 assert!(endpoint.events.is_none());

 // An explicit filter naming the variant parses and round-trips
 // as the exact wire string.
 let yaml = r#"
 endpoints:
 - url: "https://hooks.example.com/alerts"
   events: ["performance.anomaly"]
 - url: "https://hooks.example.com/all"
 "#;
 let webhooks: WebhooksConfig = serde_yaml::from_str(yaml).unwrap();
 assert_eq!(
 webhooks.endpoints[0].events,
 Some(vec![BudgetEventType::PerformanceAnomaly])
 );
 assert_eq!(webhooks.endpoints[1].events, None);
 let serialized = serde_yaml::to_string(&webhooks).unwrap();
 assert!(serialized.contains("performance.anomaly"));
 let reparsed: WebhooksConfig = serde_yaml::from_str(&serialized).unwrap();
 assert_eq!(reparsed, webhooks);
 }

 #[test]
 fn performance_alerts_explicit_filter_excluding_it_unchanged() {
 // An explicit filter list without performance.anomaly keeps parsing
 // unchanged (explicit lists are respected as-is).
 let yaml = r#"
 endpoints:
 - url: "https://hooks.example.com/alerts"
   events: ["budget.warning", "budget.exhausted"]
 "#;
 let webhooks: WebhooksConfig = serde_yaml::from_str(yaml).unwrap();
 assert_eq!(
 webhooks.endpoints[0].events,
 Some(vec![
 BudgetEventType::BudgetWarning,
 BudgetEventType::BudgetExhausted,
 ])
 );
 assert!(!webhooks.endpoints[0]
 .events
 .as_ref()
 .unwrap()
 .contains(&BudgetEventType::PerformanceAnomaly));
}

// --- Usage anomaly alerts config validation (usage-anomaly-alerts,
// Req 5.1) ---

#[test]
fn usage_anomaly_alerts_absent_section_applies_defaults_and_validates() {
 // Absent section default: enabled (Req 5.1).
 let config = minimal_valid_config();
 assert!(config.usage_anomaly_alerts.enabled);
 assert!(config.validate().is_ok());

 // Explicit section parses.
 let yaml = "enabled: false";
 let section: UsageAnomalyAlertsConfig = serde_yaml::from_str(yaml).unwrap();
 assert!(!section.enabled);

 // Empty section applies defaults.
 let empty: UsageAnomalyAlertsConfig = serde_yaml::from_str("{}").unwrap();
 assert_eq!(empty, UsageAnomalyAlertsConfig::default());
}

#[test]
fn usage_anomaly_alerts_section_serde_round_trips() {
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
fn usage_anomaly_alerts_absent_section_defaults_through_real_load() {
 // The real entry point shared by startup and hot-reload
 // (`load_and_validate_config`) deserializes the full document, so
 // a complete config without a `usage_anomaly_alerts` section loads
 // with the absent-section default enabled (Req 5.1), and an
 // explicit `enabled: false` round-trips through the same path.
 let base_yaml = r#"server:
   host: "127.0.0.1"
   port: 8080
   request_timeout_seconds: 30
   max_request_size_mb: 10
providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  api_key_env: "sk-test-12345678901234567890"
  timeout_seconds: 30
model_groups:
- name: "default"
  version_fallback_enabled: false
  models:
  - provider: "openai"
    model: "gpt-4"
"#;
 let tempdir = tempfile::tempdir().unwrap();
 let path = tempdir.path().join("config.yaml");
 std::fs::write(&path, base_yaml).unwrap();
 let config = load_and_validate_config(&path).unwrap();
 assert!(config.usage_anomaly_alerts.enabled);

 std::fs::write(
 &path,
 format!("{base_yaml}usage_anomaly_alerts:\n  enabled: false\n"),
 )
 .unwrap();
 let config = load_and_validate_config(&path).unwrap();
 assert!(!config.usage_anomaly_alerts.enabled);
}

 // --- Model-group output caps (response-output-caps, Req 2.1, 2.5, 2.6) ---

#[test]
fn model_group_max_output_tokens_yaml_absent_present_and_invalid() {
    let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
"#;

    // Absent: parses to None (identical to pre-field configs).
    let absent: Config = serde_yaml::from_str(&format!(
        "{base_yaml}    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n"
    ))
    .unwrap();
    assert_eq!(absent.model_groups[0].max_output_tokens, None);
    assert!(absent.validate().is_ok());

    // Present: parses and validates.
    let present: Config = serde_yaml::from_str(&format!(
        "{base_yaml}    max_output_tokens: 4096\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n"
    ))
    .unwrap();
    assert_eq!(present.model_groups[0].max_output_tokens, Some(4096));
    assert!(present.validate().is_ok());

    // Invalid: 0 parses but is rejected by validation with the field name.
    let zero: Config = serde_yaml::from_str(&format!(
        "{base_yaml}    max_output_tokens: 0\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n"
    ))
    .unwrap();
    let errors = zero.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, value, expected }
        if field == "model_groups.default.max_output_tokens"
            && value == "0"
            && expected == "a positive integer"
    )));

    // Invalid: a negative literal fails u32 deserialization outright.
    let negative: Result<Config, _> = serde_yaml::from_str(&format!(
        "{base_yaml}    max_output_tokens: -1\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n"
    ));
    assert!(negative.is_err());
}

#[test]
fn model_group_max_output_tokens_zero_rejected_on_load_and_reload() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("config.yaml");

    // Initial load with a valid cap succeeds.
    std::fs::write(
        &path,
        r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    max_output_tokens: 2048
    models:
      - provider: "openai"
        model: "gpt-4"
"#,
    )
    .unwrap();
    let config = load_and_validate_config(&path).unwrap();
    assert_eq!(config.model_groups[0].max_output_tokens, Some(2048));

    // Hot-reload path re-runs the same `Config::validate`, so an edited
    // cap of 0 is rejected with the field-annotated error.
    let reloaded: Config = serde_yaml::from_str(
        &std::fs::read_to_string(&path)
            .unwrap()
            .replace("max_output_tokens: 2048", "max_output_tokens: 0"),
    )
    .unwrap();
    let errors = reloaded.validate().unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ValidationError::InvalidValue { field, .. }
        if field == "model_groups.default.max_output_tokens"
    )));
}

#[test]
fn model_group_max_output_tokens_reload_applies_new_cap_without_restart() {
    let tempdir = tempfile::tempdir().unwrap();
    let path = tempdir.path().join("config.yaml");

    let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    max_output_tokens: 2048
    models:
      - provider: "openai"
        model: "gpt-4"
"#;

    // Load → operator lowers the group cap → hot-reload reads the new
    // value with no restart (R2.6): reload re-reads and re-validates the
    // file, and the config value observed by subsequent requests changes.
    std::fs::write(&path, base_yaml).unwrap();
    let first = load_and_validate_config(&path).unwrap();
    assert_eq!(first.model_groups[0].max_output_tokens, Some(2048));

    std::fs::write(&path, base_yaml.replace("max_output_tokens: 2048", "max_output_tokens: 512"))
        .unwrap();
    let second = load_and_validate_config(&path).unwrap();
    assert_eq!(second.model_groups[0].max_output_tokens, Some(512));
    assert_ne!(
        first.model_groups[0].max_output_tokens,
        second.model_groups[0].max_output_tokens
    );
}

// --- Model weight bounds (strategy-picker-breadth, Req 2.4) ---

#[test]
fn model_group_weight_bounds_1_to_1000_enforced_unconditionally() {
let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    "#;

// weight: 1 passes (lower bound).
let one: Config = serde_yaml::from_str(&format!(
"{base_yaml}strategy: priority\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n        weight: 1\n"
))
.unwrap();
assert!(one.validate().is_ok());

// weight: 1000 passes (upper bound).
let thousand: Config = serde_yaml::from_str(&format!(
"{base_yaml}strategy: priority\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n        weight: 1000\n"
))
.unwrap();
assert!(thousand.validate().is_ok());

// weight: 0 fails with the field path and value.
let zero: Config = serde_yaml::from_str(&format!(
"{base_yaml}strategy: priority\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n        weight: 0\n"
))
.unwrap();
let errors = zero.validate().unwrap_err();
assert!(errors.iter().any(|error| matches!(
error,
ValidationError::InvalidValue { field, value, expected }
if field == "model_groups.default.models.gpt-4.weight"
&& value == "0"
&& expected == "an integer between 1 and 1000"
)));

// weight: 1001 fails with the field path and value.
let thousand_one: Config = serde_yaml::from_str(&format!(
"{base_yaml}strategy: priority\n    models:\n      - provider: \"openai\"\n        model: \"gpt-4\"\n        weight: 1001\n"
))
.unwrap();
let errors = thousand_one.validate().unwrap_err();
assert!(errors.iter().any(|error| matches!(
error,
ValidationError::InvalidValue { field, value, expected }
if field == "model_groups.default.models.gpt-4.weight"
&& value == "1001"
&& expected == "an integer between 1 and 1000"
)));
}

/// Req 2.4, review G5: `weight` must be a positive integer. Negative and
/// fractional values deserialize (u32 serde accepts neither, so they are
/// rejected at the YAML layer) and a bare string is rejected likewise —
/// none of them may ever reach the config struct.
#[test]
fn model_group_weight_rejects_negative_fractional_and_string_values() {
let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    strategy: weighted
    models:
      - provider: "openai"
        model: "gpt-4"
        weight: "#;

// weight: -1 is rejected at deserialize time (u32 field).
let negative: Result<Config, _> =
serde_yaml::from_str(&format!("{base_yaml}-1\n"));
assert!(
negative.is_err(),
"negative weight must fail YAML deserialization"
);

// weight: 1.5 is rejected at deserialize time (u32 field).
let fractional: Result<Config, _> =
serde_yaml::from_str(&format!("{base_yaml}1.5\n"));
assert!(
fractional.is_err(),
"fractional weight must fail YAML deserialization"
);

// weight: "2" (a quoted string) is rejected at deserialize time.
let string: Result<Config, _> =
serde_yaml::from_str(&format!("{base_yaml}\"2\"\n"));
assert!(
string.is_err(),
"string weight must fail YAML deserialization"
);
}

#[test]
fn model_group_unknown_strategy_rejected_at_deserialization() {
    let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    strategy: banana
    models:
      - provider: "openai"
        model: "gpt-4"
"#;

    let result: Result<Config, _> = serde_yaml::from_str(base_yaml);
    assert!(result.is_err());
    let message = result.err().unwrap().to_string();
    assert!(
        message.contains("banana"),
        "expected serde error to name the bad value 'banana': {message}"
    );
    assert!(
        message.contains("round_robin"),
        "expected serde error to list accepted variants including 'round_robin': {message}"
    );
}

#[test]
fn model_group_strategy_absent_defaults_to_priority() {
    let base_yaml = r#"server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "sk-test-12345678901234567890"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
"#;

    let config: Config = serde_yaml::from_str(base_yaml).unwrap();
    assert_eq!(config.model_groups[0].strategy, RoutingStrategy::Priority);
}
}
