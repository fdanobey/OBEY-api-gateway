//! Persistent-memory configuration and field-level validation.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use super::InjectionStrategy;
use crate::guardrail::config::{GuardrailConfig, GuardrailProviderType};

const MAX_DATABASE_PATH_CHARS: usize = 4_096;
const MAX_INJECTION_TOKENS: u32 = 10_000;
const MAX_AUTO_EXTRACT_MIN_TURNS: u32 = 100;
const MAX_AUTO_EXTRACT_TIMEOUT_SECONDS: u64 = 600;
const MAX_AUTO_EXTRACT_MIN_INTERVAL_SECONDS: u64 = 86_400;
const MAX_DECAY_SCHEDULE_HOURS: u32 = 8_760;
const MAX_CONSOLIDATION_CONCURRENT_BATCHES: u32 = 8;
const MAX_AUTO_EXTRACT_QUEUE_CAPACITY: u32 = 1_024;
const MAX_AUTO_EXTRACT_CONCURRENT: u32 = 8;
const MAX_MEMORIES_PER_NAMESPACE: u32 = 100_000;
const MAX_QDRANT_COLLECTION_CHARS: usize = 255;
const MAX_RETRIEVAL_QUERY_CHARS: u64 = 65_536;

/// Global persistent-memory settings from the top-level `memory` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryConfig {
    pub enabled: bool,
    pub database_path: String,
    pub injection_strategy: InjectionStrategy,
    pub max_injection_tokens: u32,
    /// Characters of caller user text used for lexical (FTS5) retrieval:
    /// the newest user message first, then older user messages newest to
    /// oldest while the budget lasts. System, assistant and tool messages
    /// never count. Range 1..=65536. The Qdrant embedding query is this same
    /// text cut to `qdrant.retrieval_query_max_chars` when that is non-zero,
    /// so the smaller of the two limits governs vector retrieval.
    pub retrieval_query_max_chars: usize,
    pub auto_extract_enabled: bool,
    pub auto_extract_provider: String,
    pub auto_extract_model: String,
    pub auto_extract_min_turns: u32,
    /// Wall-clock ceiling for one automatic extraction provider call. On
    /// timeout the extraction is discarded and logged; the request itself
    /// already completed. Range 1..=600s.
    pub auto_extract_timeout_seconds: u64,
    /// Minimum seconds between automatic extractions per caller namespace
    /// (`user_scope`). 0 disables the throttle. Range 0..=86400s.
    pub auto_extract_min_interval_seconds: u64,
    /// When non-empty, automatic extraction routes through this model group
    /// (failover, rate limits) and `auto_extract_provider`/`auto_extract_model`
    /// are ignored.
    pub auto_extract_model_group: String,
    /// Automatic extraction jobs that may wait for a worker; further jobs
    /// are dropped and counted. Range 1..=1024.
    pub auto_extract_queue_capacity: u32,
    /// Automatic extraction provider calls running at once. Range 1..=8.
    pub auto_extract_max_concurrent: u32,
    pub decay_schedule_hours: u32,
    pub consolidation_enabled: bool,
    pub consolidation_provider: String,
    pub consolidation_model: String,
    /// When non-empty, consolidation batches route through this model group
    /// like a normal request (smart routing, failover, cascade, rate limits)
    /// and the `consolidation_provider`/`consolidation_model` pair is ignored.
    pub consolidation_model_group: String,
    /// Maximum number of consolidation batches processed concurrently
    /// during one pass. Range 1..=8.
    pub consolidation_max_concurrent_batches: u32,
    pub max_memories_per_namespace: u32,
    pub allow_sensitive_storage: bool,
    /// Append a memory activity line to Chat Completions text replies.
    /// Default `false` (TASK §3.8): responses are unchanged unless enabled.
    /// Structured-output and tool-call turns, pass-through streaming relays
    /// and the Responses, Anthropic and Gemini front doors never get it.
    pub show_feedback: bool,
    pub qdrant: Option<MemoryQdrantConfig>,
    pub default_prompts: Vec<String>,
    pub custom_sensitive_patterns: Vec<String>,
    /// Name of the guardrail provider (`guardrails.providers`, type
    /// `presidio`, `regex` or `custom_http`) that inspects every memory
    /// write. Unset: the only `presidio` provider is used, if exactly one
    /// exists (see [`select_pii_provider`]).
    pub pii_provider: Option<String>,
    /// What a memory write does when the PII provider fails or times out.
    pub pii_provider_failure_policy: PiiProviderFailureMode,
    /// Memory for requests without a virtual key. `disabled` (default):
    /// no retrieval, injection or extraction. `shared`: every such caller
    /// reads and writes the one `user::default` namespace.
    pub anonymous_access: AnonymousMemoryAccess,
}

/// Memory access for callers without a trusted identity (virtual key).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnonymousMemoryAccess {
    /// No memory for anonymous requests.
    #[default]
    Disabled,
    /// Anonymous requests intentionally share `user::default`.
    Shared,
}

/// Memory-write behavior when the PII provider cannot complete inspection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PiiProviderFailureMode {
    /// Skip the write; the inference request is unaffected.
    #[default]
    FailClosed,
    /// Store when built-in and custom detection find nothing.
    FailOpen,
}

impl PiiProviderFailureMode {
    pub fn label(self) -> &'static str {
        match self {
            Self::FailClosed => "fail_closed",
            Self::FailOpen => "fail_open",
        }
    }
}

/// Result of [`select_pii_provider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PiiProviderChoice {
    /// No provider configured or eligible; built-in and custom detection only.
    None,
    /// `memory.pii_provider` names an eligible provider.
    Explicit(String),
    /// `memory.pii_provider` is unset and exactly one `presidio` provider exists.
    Automatic(String),
    /// `memory.pii_provider` is unset and several `presidio` providers exist;
    /// none is selected.
    Ambiguous(Vec<String>),
    /// `memory.pii_provider` names a missing or ineligible provider.
    Invalid(String),
}

/// Guardrail provider types that can inspect memory writes.
const PII_ELIGIBLE_PROVIDER_TYPES: &str = "presidio, regex or custom_http";

fn guardrail_type_label(provider_type: GuardrailProviderType) -> &'static str {
    match provider_type {
        GuardrailProviderType::Regex => "regex",
        GuardrailProviderType::Presidio => "presidio",
        GuardrailProviderType::OpenaiModeration => "openai_moderation",
        GuardrailProviderType::Lakera => "lakera",
        GuardrailProviderType::CustomHttp => "custom_http",
        GuardrailProviderType::Semantic => "semantic",
        GuardrailProviderType::UnicodeStego => "unicode_stego",
    }
}

/// Deterministic PII provider selection (TASK §3.2): an explicit
/// `memory.pii_provider` must name a `presidio`, `regex` or `custom_http`
/// guardrail provider; when unset, exactly one `presidio` provider is
/// selected automatically, several are ambiguous and none is selected.
pub fn select_pii_provider(
    memory: &MemoryConfig,
    guardrails: Option<&GuardrailConfig>,
) -> PiiProviderChoice {
    let providers = guardrails.map_or(&[][..], |config| config.providers.as_slice());
    if let Some(name) = memory
        .pii_provider
        .as_deref()
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        return match providers.iter().find(|provider| provider.name == name) {
            None => PiiProviderChoice::Invalid(format!(
                "names guardrail provider {name:?}, which is not declared in guardrails.providers"
            )),
            Some(provider)
                if !matches!(
                    provider.provider_type,
                    GuardrailProviderType::Presidio
                        | GuardrailProviderType::Regex
                        | GuardrailProviderType::CustomHttp
                ) =>
            {
                PiiProviderChoice::Invalid(format!(
                    "names guardrail provider {name:?} of type {}; memory PII inspection supports {PII_ELIGIBLE_PROVIDER_TYPES} providers",
                    guardrail_type_label(provider.provider_type)
                ))
            }
            Some(_) => PiiProviderChoice::Explicit(name.to_owned()),
        };
    }
    let mut presidio = providers
        .iter()
        .filter(|provider| provider.provider_type == GuardrailProviderType::Presidio)
        .map(|provider| provider.name.clone())
        .collect::<Vec<_>>();
    match presidio.len() {
        0 => PiiProviderChoice::None,
        1 => PiiProviderChoice::Automatic(presidio.remove(0)),
        _ => PiiProviderChoice::Ambiguous(presidio),
    }
}

/// Where consolidation batches are sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConsolidationRoute {
    /// Route through this model group like a normal request.
    ModelGroup(String),
    /// Send to exactly one provider:model.
    Pinned { provider: String, model: String },
}

impl ConsolidationRoute {
    /// Returns the `(provider, model)` request target. An empty provider
    /// means "route `model` through normal model-group resolution".
    pub fn request_target(&self) -> (String, String) {
        match self {
            Self::ModelGroup(group) => (String::new(), group.clone()),
            Self::Pinned { provider, model } => (provider.clone(), model.clone()),
        }
    }
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            database_path: "./memory.db".to_owned(),
            injection_strategy: InjectionStrategy::SystemPromptPrefix,
            max_injection_tokens: 500,
            retrieval_query_max_chars: 4_096,
            auto_extract_enabled: false,
            auto_extract_provider: String::new(),
            auto_extract_model: String::new(),
            auto_extract_min_turns: 4,
            auto_extract_timeout_seconds: 30,
            auto_extract_min_interval_seconds: 0,
            auto_extract_model_group: String::new(),
            auto_extract_queue_capacity: 64,
            auto_extract_max_concurrent: 1,
            decay_schedule_hours: 24,
            consolidation_enabled: false,
            consolidation_provider: String::new(),
            consolidation_model: String::new(),
            consolidation_model_group: String::new(),
            consolidation_max_concurrent_batches: 2,
            max_memories_per_namespace: 1_000,
            allow_sensitive_storage: false,
            show_feedback: false,
            qdrant: None,
            default_prompts: Vec::new(),
            custom_sensitive_patterns: Vec::new(),
            pii_provider: None,
            pii_provider_failure_policy: PiiProviderFailureMode::FailClosed,
            anonymous_access: AnonymousMemoryAccess::Disabled,
        }
    }
}

impl MemoryConfig {
    /// Resolves the request-scoped memory settings one field at a time.
    ///
    /// Model-group values have precedence over provider values, which have
    /// precedence over the global configuration. Explicit `false` and zero token
    /// values are preserved at every override level.
    pub fn resolve(
        &self,
        provider: Option<&ProviderMemoryOverride>,
        model_group: Option<&ModelGroupMemoryOverride>,
    ) -> EffectiveMemoryConfig {
        EffectiveMemoryConfig {
            enabled: model_group
                .and_then(|config| config.enabled)
                .or_else(|| provider.and_then(|config| config.enabled))
                .unwrap_or(self.enabled),
            injection_strategy: model_group
                .and_then(|config| config.injection_strategy)
                .or_else(|| provider.and_then(|config| config.injection_strategy))
                .unwrap_or(self.injection_strategy),
            max_injection_tokens: model_group
                .and_then(|config| config.max_injection_tokens)
                .or_else(|| provider.and_then(|config| config.max_injection_tokens))
                .unwrap_or(self.max_injection_tokens),
            show_feedback: model_group
                .and_then(|config| config.show_feedback)
                .or_else(|| provider.and_then(|config| config.show_feedback))
                .unwrap_or(self.show_feedback),
        }
    }

    /// Validates all local memory fields and cross-field dependencies.
    ///
    /// Provider existence is intentionally checked separately by
    /// [`Self::validate_with_provider_names`] once the parent configuration has
    /// access to the complete provider list.
    pub fn validate(&self) -> MemoryValidationResult<()> {
        let mut errors = Vec::new();

        validate_database_path(&self.database_path, &mut errors);
        validate_u32_range(
            "max_injection_tokens",
            self.max_injection_tokens,
            0,
            MAX_INJECTION_TOKENS,
            &mut errors,
        );
        validate_u64_range(
            "retrieval_query_max_chars",
            u64::try_from(self.retrieval_query_max_chars).unwrap_or(u64::MAX),
            1,
            MAX_RETRIEVAL_QUERY_CHARS,
            &mut errors,
        );
        validate_u32_range(
            "auto_extract_min_turns",
            self.auto_extract_min_turns,
            1,
            MAX_AUTO_EXTRACT_MIN_TURNS,
            &mut errors,
        );
        validate_u64_range(
            "auto_extract_timeout_seconds",
            self.auto_extract_timeout_seconds,
            1,
            MAX_AUTO_EXTRACT_TIMEOUT_SECONDS,
            &mut errors,
        );
        validate_u64_range(
            "auto_extract_min_interval_seconds",
            self.auto_extract_min_interval_seconds,
            0,
            MAX_AUTO_EXTRACT_MIN_INTERVAL_SECONDS,
            &mut errors,
        );
        validate_u32_range(
            "auto_extract_queue_capacity",
            self.auto_extract_queue_capacity,
            1,
            MAX_AUTO_EXTRACT_QUEUE_CAPACITY,
            &mut errors,
        );
        validate_u32_range(
            "auto_extract_max_concurrent",
            self.auto_extract_max_concurrent,
            1,
            MAX_AUTO_EXTRACT_CONCURRENT,
            &mut errors,
        );
        validate_u32_range(
            "decay_schedule_hours",
            self.decay_schedule_hours,
            1,
            MAX_DECAY_SCHEDULE_HOURS,
            &mut errors,
        );
        validate_u32_range(
            "consolidation_max_concurrent_batches",
            self.consolidation_max_concurrent_batches,
            1,
            MAX_CONSOLIDATION_CONCURRENT_BATCHES,
            &mut errors,
        );
        validate_u32_range(
            "max_memories_per_namespace",
            self.max_memories_per_namespace,
            1,
            MAX_MEMORIES_PER_NAMESPACE,
            &mut errors,
        );

        // With a model group the provider/model pair is ignored.
        if self.auto_extract_enabled && self.auto_extract_model_group.trim().is_empty() {
            validate_nonempty(
                "auto_extract_provider",
                &self.auto_extract_provider,
                "must not be empty when auto_extract_enabled is true and auto_extract_model_group is empty",
                &mut errors,
            );
            validate_nonempty(
                "auto_extract_model",
                &self.auto_extract_model,
                "must not be empty when auto_extract_enabled is true and auto_extract_model_group is empty",
                &mut errors,
            );
        }

        if let Some(qdrant) = &self.qdrant {
            qdrant.validate_into(&mut errors);
        }

        // The pattern itself is never echoed: it may describe the secret.
        for (index, pattern) in self.custom_sensitive_patterns.iter().enumerate() {
            if regex::Regex::new(pattern).is_err() {
                errors.push(MemoryConfigError::new(
                    format!("custom_sensitive_patterns[{index}]"),
                    "is not a valid regular expression",
                ));
            }
        }

        validation_result(errors)
    }

    /// Resolves the effective consolidation provider/model pair.
    ///
    /// Empty `consolidation_provider`/`consolidation_model` values fall back to
    /// the auto-extraction pair (requirement 3.7). Returns `None` when neither
    /// pair resolves to a non-empty provider and model.
    pub fn resolve_consolidation_pair(&self) -> Option<(String, String)> {
        let provider = if self.consolidation_provider.trim().is_empty() {
            self.auto_extract_provider.trim()
        } else {
            self.consolidation_provider.trim()
        };
        let model = if self.consolidation_model.trim().is_empty() {
            self.auto_extract_model.trim()
        } else {
            self.consolidation_model.trim()
        };
        if provider.is_empty() || model.is_empty() {
            None
        } else {
            Some((provider.to_owned(), model.to_owned()))
        }
    }

    /// Resolves where consolidation batches are sent.
    ///
    /// A non-empty `consolidation_model_group` wins; otherwise the
    /// provider/model pair from [`Self::resolve_consolidation_pair`] is used as
    /// a pinned single-model route. Returns `None` when neither resolves.
    pub fn resolve_consolidation_route(&self) -> Option<ConsolidationRoute> {
        let group = self.consolidation_model_group.trim();
        if !group.is_empty() {
            return Some(ConsolidationRoute::ModelGroup(group.to_owned()));
        }
        self.resolve_consolidation_pair()
            .map(|(provider, model)| ConsolidationRoute::Pinned { provider, model })
    }

    /// Resolves where automatic extraction requests are sent: a non-empty
    /// `auto_extract_model_group` wins, else the pinned
    /// `auto_extract_provider`/`auto_extract_model` pair. `None` when
    /// neither is complete.
    pub fn resolve_auto_extract_route(&self) -> Option<ConsolidationRoute> {
        let group = self.auto_extract_model_group.trim();
        if !group.is_empty() {
            return Some(ConsolidationRoute::ModelGroup(group.to_owned()));
        }
        let provider = self.auto_extract_provider.trim();
        let model = self.auto_extract_model.trim();
        (!provider.is_empty() && !model.is_empty()).then(|| ConsolidationRoute::Pinned {
            provider: provider.to_owned(),
            model: model.to_owned(),
        })
    }

    /// Validates local fields and resolves the auto-extraction provider name.
    ///
    /// The Wave 1 parent integration should pass every configured provider name
    /// from the top-level configuration into this method.
    pub fn validate_with_provider_names<'a, I>(
        &self,
        provider_names: I,
    ) -> MemoryValidationResult<()>
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut errors = self.validate().err().unwrap_or_default();
        let configured: HashSet<&str> = provider_names.into_iter().collect();

        // A model group is checked by the parent configuration against the
        // configured groups; the ignored pair is not validated.
        if self.auto_extract_enabled
            && self.auto_extract_model_group.trim().is_empty()
            && !self.auto_extract_provider.trim().is_empty()
        {
            if !configured.contains(self.auto_extract_provider.trim()) {
                errors.push(MemoryConfigError::new(
                    "auto_extract_provider",
                    format!(
                        "has unresolved value {:?}; expected the name of a configured provider",
                        self.auto_extract_provider
                    ),
                ));
            }
        }

        // With a consolidation model group the provider/model pair is ignored,
        // so it is not validated; the group name is checked by the parent
        // configuration against the configured model groups.
        if self.consolidation_enabled && self.consolidation_model_group.trim().is_empty() {
            // Requirement 3.7: empty consolidation fields fall back to the
            // auto-extraction pair; validation fails only when the resolved
            // pair is incomplete or the provider is not configured.
            let provider = if self.consolidation_provider.trim().is_empty() {
                self.auto_extract_provider.trim()
            } else {
                self.consolidation_provider.trim()
            };
            if provider.is_empty() {
                errors.push(MemoryConfigError::new(
                    "consolidation_provider",
                    "must not be empty when consolidation_enabled is true and no auto_extract_provider fallback is configured",
                ));
            } else if !configured.contains(provider) {
                errors.push(MemoryConfigError::new(
                    "consolidation_provider",
                    format!(
                        "has unresolved value {provider:?}; expected the name of a configured provider"
                    ),
                ));
            }

            let model = if self.consolidation_model.trim().is_empty() {
                self.auto_extract_model.trim()
            } else {
                self.consolidation_model.trim()
            };
            if model.is_empty() {
                errors.push(MemoryConfigError::new(
                    "consolidation_model",
                    "must not be empty when consolidation_enabled is true and no auto_extract_model fallback is configured",
                ));
            }
        }

        validation_result(errors)
    }
}

/// Optional Qdrant vector retrieval settings.
///
/// `qdrant_url` is the gRPC endpoint (`http://` or `https://`; only an exact
/// port 6333 is rewritten to 6334). The API key follows the Jev classifier
/// convention: `api_key` is input only and is encrypted into
/// `api_key_encrypted` by the admin save path; `api_key_env` names an
/// environment variable. No key keeps unauthenticated local deployments
/// working. `Debug` output redacts all three key fields.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MemoryQdrantConfig {
    pub qdrant_url: String,
    /// Plaintext API key (YAML or admin input). Never serialized; the admin
    /// save path encrypts it into `api_key_encrypted`.
    #[serde(skip_serializing)]
    pub api_key: Option<String>,
    /// Encrypted API key written by the admin save path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_encrypted: Option<String>,
    /// Environment variable holding the API key (for example
    /// `QDRANT_API_KEY`). A literal key typed here is encrypted on the next
    /// admin save; read as a literal until then.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_key_env: Option<String>,
    /// Read-only status that `GET /admin/config` adds. Accepted and ignored
    /// on input so a GET → PUT round trip passes `deny_unknown_fields`;
    /// never serialized and cleared by the admin save path.
    #[serde(skip_serializing)]
    pub api_key_configured: Option<bool>,
    pub qdrant_collection: String,
    pub similarity_threshold: f32,
    pub embedding_provider: String,
    pub embedding_model: String,
    pub fts_weight: f32,
    pub vector_weight: f32,
    /// Wall-clock ceiling for a single retrieval (embed + Qdrant search) on the
    /// request-serving path. On timeout, retrieval falls back to the local FTS5
    /// lexical results instead of blocking the request. Keeps a slow or
    /// unreachable embedding provider from stalling routing. Range 1..=120s.
    pub retrieval_timeout_seconds: u64,
    /// Maximum characters of the retrieval query sent to the embedding
    /// model. The embedding query is the lexical retrieval text (bounded by
    /// the top-level `memory.retrieval_query_max_chars`, newest user message
    /// first) cut to its first this-many characters, so embedding latency
    /// does not grow with conversation length. `0` applies no extra cap: the
    /// top-level limit alone governs.
    pub retrieval_query_max_chars: usize,
    /// Manual override for the embedding vector dimension.
    /// When set, bypasses both the lookup table and the probe-on-first-store
    /// logic, using this value directly when creating or validating a Qdrant
    /// collection. Existing configs without this field deserialize as `None`.
    pub vector_dimension: Option<u64>,
}

impl Default for MemoryQdrantConfig {
    fn default() -> Self {
        Self {
            qdrant_url: String::new(),
            api_key: None,
            api_key_encrypted: None,
            api_key_env: None,
            api_key_configured: None,
            qdrant_collection: "obey_memories".to_owned(),
            similarity_threshold: 0.7,
            embedding_provider: String::new(),
            embedding_model: String::new(),
            fts_weight: 0.4,
            vector_weight: 0.6,
            retrieval_timeout_seconds: 5,
            retrieval_query_max_chars: 4096,
            vector_dimension: None,
        }
    }
}

impl fmt::Debug for MemoryQdrantConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted = |value: &Option<String>| value.as_ref().map(|_| "[redacted]");
        formatter
            .debug_struct("MemoryQdrantConfig")
            .field("qdrant_url", &self.qdrant_url)
            .field("api_key", &redacted(&self.api_key))
            .field("api_key_encrypted", &redacted(&self.api_key_encrypted))
            .field("api_key_env", &redacted(&self.api_key_env))
            .field("api_key_configured", &self.api_key_configured)
            .field("qdrant_collection", &self.qdrant_collection)
            .field("similarity_threshold", &self.similarity_threshold)
            .field("embedding_provider", &self.embedding_provider)
            .field("embedding_model", &self.embedding_model)
            .field("fts_weight", &self.fts_weight)
            .field("vector_weight", &self.vector_weight)
            .field("retrieval_timeout_seconds", &self.retrieval_timeout_seconds)
            .field("retrieval_query_max_chars", &self.retrieval_query_max_chars)
            .field("vector_dimension", &self.vector_dimension)
            .finish()
    }
}

impl MemoryQdrantConfig {
    /// The Qdrant API key: `api_key`, then the decrypted `api_key_encrypted`,
    /// then `api_key_env` (an environment variable when it looks like one,
    /// otherwise a literal key not yet encrypted by an admin save). An unset
    /// variable yields `None`; its name is never sent as a key.
    pub fn resolve_api_key(&self) -> Option<String> {
        let non_empty = |value: &str| {
            let value = value.trim();
            (!value.is_empty()).then(|| value.to_owned())
        };
        if let Some(key) = self.api_key.as_deref().and_then(non_empty) {
            return Some(key);
        }
        if let Some(encrypted) = self.api_key_encrypted.as_deref() {
            match crate::secrets::decrypt_provider_secret(encrypted) {
                Ok(key) => {
                    if let Some(key) = non_empty(&key) {
                        return Some(key);
                    }
                }
                Err(error) => tracing::warn!(
                    error = %error,
                    "memory Qdrant API key could not be decrypted"
                ),
            }
        }
        let reference = self.api_key_env.as_deref().and_then(non_empty)?;
        if crate::secrets::is_env_var_reference(&reference)
            && !crate::secrets::looks_like_plaintext_secret(&reference)
        {
            std::env::var(&reference).ok().as_deref().and_then(non_empty)
        } else {
            Some(reference)
        }
    }

    /// True when any API-key input is configured (it may still fail to
    /// resolve, for example an unset environment variable).
    pub fn has_api_key_configured(&self) -> bool {
        let present = |value: &Option<String>| {
            value
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty())
        };
        present(&self.api_key)
            || self
                .api_key_encrypted
                .as_deref()
                .is_some_and(crate::secrets::is_encrypted_secret)
            || present(&self.api_key_env)
    }

    /// Validates URL, collection, threshold, embedding, and weight fields.
    pub fn validate(&self) -> MemoryValidationResult<()> {
        let mut errors = Vec::new();
        self.validate_into(&mut errors);
        validation_result(errors)
    }

    fn validate_into(&self, errors: &mut Vec<MemoryConfigError>) {
        validate_http_url("qdrant.qdrant_url", &self.qdrant_url, errors);
        validate_char_range(
            "qdrant.qdrant_collection",
            &self.qdrant_collection,
            1,
            MAX_QDRANT_COLLECTION_CHARS,
            errors,
        );
        validate_f32_range(
            "qdrant.similarity_threshold",
            self.similarity_threshold,
            0.0,
            1.0,
            errors,
        );
        validate_nonempty(
            "qdrant.embedding_provider",
            &self.embedding_provider,
            "must not be empty when Qdrant is configured",
            errors,
        );
        validate_nonempty(
            "qdrant.embedding_model",
            &self.embedding_model,
            "must not be empty when Qdrant is configured",
            errors,
        );
        validate_weight("qdrant.fts_weight", self.fts_weight, errors);
        validate_weight("qdrant.vector_weight", self.vector_weight, errors);

        let weight_sum = self.fts_weight + self.vector_weight;
        if self.fts_weight.is_finite() && self.vector_weight.is_finite() && weight_sum <= 0.0 {
            errors.push(MemoryConfigError::new(
                "qdrant.fts_weight/qdrant.vector_weight",
                format!(
                    "sum is {weight_sum}; expected finite non-negative weights with a sum greater than 0"
                ),
            ));
        }

        if let Some(d) = self.vector_dimension {
            if d == 0 || d > 65536 {
                errors.push(MemoryConfigError::new(
                    "qdrant.vector_dimension",
                    format!("has value {d}; expected a value in 1..=65536"),
                ));
            }
        }

        if self.retrieval_timeout_seconds == 0 || self.retrieval_timeout_seconds > 120 {
            errors.push(MemoryConfigError::new(
                "qdrant.retrieval_timeout_seconds",
                format!(
                    "has value {}; expected a value in 1..=120",
                    self.retrieval_timeout_seconds
                ),
            ));
        }
    }
}

/// Provider-scoped fields that may override global memory behavior.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderMemoryOverride {
    pub enabled: Option<bool>,
    pub injection_strategy: Option<InjectionStrategy>,
    pub max_injection_tokens: Option<u32>,
    pub show_feedback: Option<bool>,
}

impl ProviderMemoryOverride {
    pub fn validate(&self) -> MemoryValidationResult<()> {
        validate_override_tokens(self.max_injection_tokens)
    }
}

/// Model-group-scoped fields that may override provider or global behavior.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelGroupMemoryOverride {
    pub enabled: Option<bool>,
    pub injection_strategy: Option<InjectionStrategy>,
    pub max_injection_tokens: Option<u32>,
    pub show_feedback: Option<bool>,
}

impl ModelGroupMemoryOverride {
    pub fn validate(&self) -> MemoryValidationResult<()> {
        validate_override_tokens(self.max_injection_tokens)
    }
}

/// Fully resolved memory settings for one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveMemoryConfig {
    pub enabled: bool,
    pub injection_strategy: InjectionStrategy,
    pub max_injection_tokens: u32,
    pub show_feedback: bool,
}

/// One structured, field-addressable memory configuration failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryConfigError {
    pub field: String,
    pub message: String,
}

impl MemoryConfigError {
    pub fn new(field: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            field: field.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for MemoryConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid memory.{}: {}", self.field, self.message)
    }
}

impl std::error::Error for MemoryConfigError {}

/// Aggregated result returned by memory configuration validation.
pub type MemoryValidationResult<T> = Result<T, Vec<MemoryConfigError>>;

fn validate_override_tokens(value: Option<u32>) -> MemoryValidationResult<()> {
    let mut errors = Vec::new();
    if let Some(value) = value {
        validate_u32_range(
            "max_injection_tokens",
            value,
            0,
            MAX_INJECTION_TOKENS,
            &mut errors,
        );
    }
    validation_result(errors)
}

fn validate_database_path(value: &str, errors: &mut Vec<MemoryConfigError>) {
    validate_nonempty("database_path", value, "must not be empty", errors);
    if value.contains('\0') {
        errors.push(MemoryConfigError::new(
            "database_path",
            format!(
                "contains a NUL character in {value:?}; expected a path without NUL characters"
            ),
        ));
    }
    validate_max_chars("database_path", value, MAX_DATABASE_PATH_CHARS, errors);
}

fn validate_nonempty(
    field: &str,
    value: &str,
    constraint: &str,
    errors: &mut Vec<MemoryConfigError>,
) {
    if value.trim().is_empty() {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value:?}; {constraint}"),
        ));
    }
}

fn validate_max_chars(field: &str, value: &str, max: usize, errors: &mut Vec<MemoryConfigError>) {
    let length = value.chars().count();
    if length > max {
        errors.push(MemoryConfigError::new(
            field,
            format!("has {length} characters; expected at most {max} characters"),
        ));
    }
}

fn validate_char_range(
    field: &str,
    value: &str,
    min: usize,
    max: usize,
    errors: &mut Vec<MemoryConfigError>,
) {
    let length = value.chars().count();
    if !(min..=max).contains(&length) {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value:?} ({length} characters); expected {min}..={max} characters"),
        ));
    }
}

fn validate_u64_range(
    field: &str,
    value: u64,
    min: u64,
    max: u64,
    errors: &mut Vec<MemoryConfigError>,
) {
    if !(min..=max).contains(&value) {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value}; expected a value in {min}..={max}"),
        ));
    }
}

fn validate_u32_range(
    field: &str,
    value: u32,
    min: u32,
    max: u32,
    errors: &mut Vec<MemoryConfigError>,
) {
    if !(min..=max).contains(&value) {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value}; expected a value in {min}..={max}"),
        ));
    }
}

fn validate_f32_range(
    field: &str,
    value: f32,
    min: f32,
    max: f32,
    errors: &mut Vec<MemoryConfigError>,
) {
    if !value.is_finite() || !(min..=max).contains(&value) {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value}; expected a finite value in {min}..={max}"),
        ));
    }
}

fn validate_weight(field: &str, value: f32, errors: &mut Vec<MemoryConfigError>) {
    if !value.is_finite() || value < 0.0 {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value}; expected a finite non-negative value"),
        ));
    }
}

fn validate_http_url(field: &str, value: &str, errors: &mut Vec<MemoryConfigError>) {
    let remainder = value
        .strip_prefix("http://")
        .or_else(|| value.strip_prefix("https://"));
    let Some(remainder) = remainder else {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value:?}; expected an absolute HTTP or HTTPS URL"),
        ));
        return;
    };

    let authority = remainder.split(['/', '?', '#']).next().unwrap_or_default();
    let invalid_characters = authority
        .chars()
        .any(|character| character.is_whitespace() || character.is_control());
    let has_credentials = authority.contains('@');
    let host = authority_host(authority);

    if authority.is_empty() || host.is_empty() || invalid_characters || has_credentials {
        errors.push(MemoryConfigError::new(
            field,
            format!(
                "has value {value:?}; expected an HTTP or HTTPS URL with a host and no credentials"
            ),
        ));
        return;
    }
    // The same parser the client connection uses (`normalize_qdrant_url`).
    if let Err(error) = reqwest::Url::parse(value) {
        errors.push(MemoryConfigError::new(
            field,
            format!("has value {value:?}; expected a valid HTTP or HTTPS URL ({error})"),
        ));
    }
}

fn authority_host(authority: &str) -> &str {
    if authority.starts_with('[') {
        return authority
            .find(']')
            .map(|end| &authority[1..end])
            .unwrap_or_default();
    }
    authority.split(':').next().unwrap_or_default()
}

fn validation_result(errors: Vec<MemoryConfigError>) -> MemoryValidationResult<()> {
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn has_error(errors: &[MemoryConfigError], field: &str, message: &str) -> bool {
        errors
            .iter()
            .any(|error| error.field == field && error.message.contains(message))
    }

    fn qdrant_config() -> MemoryQdrantConfig {
        MemoryQdrantConfig {
            qdrant_url: "https://qdrant.example.com:6333".to_owned(),
            embedding_provider: "embeddings".to_owned(),
            embedding_model: "text-embedding-3-small".to_owned(),
            ..MemoryQdrantConfig::default()
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn property_configuration_precedence_is_field_local(
            global_enabled in any::<bool>(),
            provider_enabled in proptest::option::of(any::<bool>()),
            model_enabled in proptest::option::of(any::<bool>()),
            global_strategy_synthetic in any::<bool>(),
            provider_strategy_synthetic in proptest::option::of(any::<bool>()),
            model_strategy_synthetic in proptest::option::of(any::<bool>()),
            global_tokens in 0u32..=MAX_INJECTION_TOKENS,
            provider_tokens in proptest::option::of(0u32..=MAX_INJECTION_TOKENS),
            model_tokens in proptest::option::of(0u32..=MAX_INJECTION_TOKENS),
            global_feedback in any::<bool>(),
            provider_feedback in proptest::option::of(any::<bool>()),
            model_feedback in proptest::option::of(any::<bool>()),
        ) {
            let strategy = |synthetic| if synthetic {
                InjectionStrategy::SyntheticMessage
            } else {
                InjectionStrategy::SystemPromptPrefix
            };
            let global = MemoryConfig {
                enabled: global_enabled,
                injection_strategy: strategy(global_strategy_synthetic),
                max_injection_tokens: global_tokens,
                show_feedback: global_feedback,
                ..MemoryConfig::default()
            };
            let provider = ProviderMemoryOverride {
                enabled: provider_enabled,
                injection_strategy: provider_strategy_synthetic.map(strategy),
                max_injection_tokens: provider_tokens,
                show_feedback: provider_feedback,
            };
            let model = ModelGroupMemoryOverride {
                enabled: model_enabled,
                injection_strategy: model_strategy_synthetic.map(strategy),
                max_injection_tokens: model_tokens,
                show_feedback: model_feedback,
            };

            let effective = global.resolve(Some(&provider), Some(&model));

            prop_assert_eq!(
                effective.enabled,
                model_enabled.or(provider_enabled).unwrap_or(global_enabled)
            );
            prop_assert_eq!(
                effective.injection_strategy,
                model_strategy_synthetic
                    .or(provider_strategy_synthetic)
                    .map(strategy)
                    .unwrap_or_else(|| strategy(global_strategy_synthetic))
            );
            prop_assert_eq!(
                effective.max_injection_tokens,
                model_tokens.or(provider_tokens).unwrap_or(global_tokens)
            );
            prop_assert_eq!(
                effective.show_feedback,
                model_feedback.or(provider_feedback).unwrap_or(global_feedback)
            );
        }
    }

    #[test]
    fn show_feedback_defaults_off_and_keeps_an_explicit_opt_in() {
        let absent: MemoryConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert!(!absent.show_feedback);
        assert!(!absent.resolve(None, None).show_feedback);
        let opted_in: MemoryConfig =
            serde_yaml::from_str("enabled: true\nshow_feedback: true\n").unwrap();
        assert!(opted_in.show_feedback);
        assert!(opted_in.resolve(None, None).show_feedback);
    }

    #[test]
    fn serde_defaults_match_documented_values() {
        let config: MemoryConfig = serde_yaml::from_str("{}").unwrap();

        assert_eq!(config, MemoryConfig::default());
        assert!(!config.enabled);
        assert_eq!(config.database_path, "./memory.db");
        assert_eq!(
            config.injection_strategy,
            InjectionStrategy::SystemPromptPrefix
        );
        assert_eq!(config.max_injection_tokens, 500);
        assert!(!config.auto_extract_enabled);
        assert!(config.auto_extract_provider.is_empty());
        assert!(config.auto_extract_model.is_empty());
        assert_eq!(config.auto_extract_min_turns, 4);
        assert_eq!(config.auto_extract_timeout_seconds, 30);
        assert_eq!(config.decay_schedule_hours, 24);
        assert_eq!(config.consolidation_max_concurrent_batches, 2);
        assert_eq!(config.max_memories_per_namespace, 1_000);
        assert!(!config.allow_sensitive_storage);
        assert!(!config.show_feedback);
        assert!(config.qdrant.is_none());
        assert!(config.default_prompts.is_empty());
        assert!(config.custom_sensitive_patterns.is_empty());
        assert!(config.pii_provider.is_none());
        assert_eq!(
            config.pii_provider_failure_policy,
            PiiProviderFailureMode::FailClosed
        );
        config.validate().unwrap();
    }

    #[test]
    fn ranges_are_inclusive_and_zero_tokens_disable_without_invalidating() {
        for tokens in [0, MAX_INJECTION_TOKENS] {
            let config = MemoryConfig {
                max_injection_tokens: tokens,
                auto_extract_min_turns: if tokens == 0 { 1 } else { 100 },
                auto_extract_timeout_seconds: if tokens == 0 {
                    1
                } else {
                    MAX_AUTO_EXTRACT_TIMEOUT_SECONDS
                },
                decay_schedule_hours: if tokens == 0 { 1 } else { 8_760 },
                consolidation_max_concurrent_batches: if tokens == 0 { 1 } else { 8 },
                max_memories_per_namespace: if tokens == 0 { 1 } else { 100_000 },
                ..MemoryConfig::default()
            };
            config.validate().unwrap();
        }

        for (field, config) in [
            (
                "max_injection_tokens",
                MemoryConfig {
                    max_injection_tokens: 10_001,
                    ..MemoryConfig::default()
                },
            ),
            (
                "auto_extract_min_turns",
                MemoryConfig {
                    auto_extract_min_turns: 0,
                    ..MemoryConfig::default()
                },
            ),
            (
                "auto_extract_timeout_seconds",
                MemoryConfig {
                    auto_extract_timeout_seconds: MAX_AUTO_EXTRACT_TIMEOUT_SECONDS + 1,
                    ..MemoryConfig::default()
                },
            ),
            (
                "decay_schedule_hours",
                MemoryConfig {
                    decay_schedule_hours: 8_761,
                    ..MemoryConfig::default()
                },
            ),
            (
                "max_memories_per_namespace",
                MemoryConfig {
                    max_memories_per_namespace: 100_001,
                    ..MemoryConfig::default()
                },
            ),
            (
                "auto_extract_timeout_seconds",
                MemoryConfig {
                    auto_extract_timeout_seconds: 0,
                    ..MemoryConfig::default()
                },
            ),
            (
                "consolidation_max_concurrent_batches",
                MemoryConfig {
                    consolidation_max_concurrent_batches: 0,
                    ..MemoryConfig::default()
                },
            ),
            (
                "consolidation_max_concurrent_batches",
                MemoryConfig {
                    consolidation_max_concurrent_batches: MAX_CONSOLIDATION_CONCURRENT_BATCHES + 1,
                    ..MemoryConfig::default()
                },
            ),
        ] {
            assert!(has_error(
                &config.validate().unwrap_err(),
                field,
                "expected"
            ));
        }

        assert_eq!(
            ProviderMemoryOverride {
                max_injection_tokens: Some(0),
                ..ProviderMemoryOverride::default()
            }
            .validate(),
            Ok(())
        );
        assert!(ModelGroupMemoryOverride {
            max_injection_tokens: Some(10_001),
            ..ModelGroupMemoryOverride::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn database_path_constraints_are_aggregated() {
        let config = MemoryConfig {
            database_path: format!("{}\0", "x".repeat(MAX_DATABASE_PATH_CHARS)),
            ..MemoryConfig::default()
        };
        let errors = config.validate().unwrap_err();

        assert!(has_error(&errors, "database_path", "NUL"));
        assert!(has_error(&errors, "database_path", "at most 4096"));
        assert!(MemoryConfig {
            database_path: " ".to_owned(),
            ..MemoryConfig::default()
        }
        .validate()
        .is_err());
    }

    #[test]
    fn auto_extract_requires_provider_model_and_resolved_provider() {
        let config = MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_provider: " ".to_owned(),
            auto_extract_model: String::new(),
            ..MemoryConfig::default()
        };
        let errors = config.validate().unwrap_err();
        assert!(has_error(
            &errors,
            "auto_extract_provider",
            "enabled is true"
        ));
        assert!(has_error(&errors, "auto_extract_model", "enabled is true"));

        let config = MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_provider: "missing".to_owned(),
            auto_extract_model: "extractor-model".to_owned(),
            ..MemoryConfig::default()
        };
        assert!(has_error(
            &config
                .validate_with_provider_names(["openai", "anthropic"])
                .unwrap_err(),
            "auto_extract_provider",
            "unresolved value"
        ));
        config
            .validate_with_provider_names(["missing", "openai"])
            .unwrap();
    }

    #[test]
    fn auto_extract_model_group_replaces_the_pair_and_wins_routing() {
        let defaults = MemoryConfig::default();
        assert!(defaults.auto_extract_model_group.is_empty());
        assert_eq!(defaults.auto_extract_queue_capacity, 64);
        assert_eq!(defaults.auto_extract_max_concurrent, 1);
        assert_eq!(defaults.resolve_auto_extract_route(), None);

        let grouped = MemoryConfig {
            auto_extract_enabled: true,
            auto_extract_model_group: " extract-group ".to_owned(),
            ..MemoryConfig::default()
        };
        grouped.validate().unwrap();
        grouped.validate_with_provider_names(["openai"]).unwrap();
        assert_eq!(
            grouped.resolve_auto_extract_route(),
            Some(ConsolidationRoute::ModelGroup("extract-group".to_owned()))
        );

        let both = MemoryConfig {
            auto_extract_provider: "missing".to_owned(),
            auto_extract_model: "m".to_owned(),
            ..grouped.clone()
        };
        both.validate_with_provider_names(["openai"]).unwrap();
        assert_eq!(
            both.resolve_auto_extract_route(),
            Some(ConsolidationRoute::ModelGroup("extract-group".to_owned()))
        );

        let pinned = MemoryConfig {
            auto_extract_provider: " openai ".to_owned(),
            auto_extract_model: "gpt-4.1-mini".to_owned(),
            ..MemoryConfig::default()
        };
        assert_eq!(
            pinned.resolve_auto_extract_route(),
            Some(ConsolidationRoute::Pinned {
                provider: "openai".to_owned(),
                model: "gpt-4.1-mini".to_owned(),
            })
        );
    }

    #[test]
    fn auto_extract_queue_settings_are_range_checked() {
        for (capacity, concurrent, valid) in [
            (1, 1, true),
            (1_024, 8, true),
            (0, 1, false),
            (1_025, 1, false),
            (64, 0, false),
            (64, 9, false),
        ] {
            let config = MemoryConfig {
                auto_extract_queue_capacity: capacity,
                auto_extract_max_concurrent: concurrent,
                ..MemoryConfig::default()
            };
            assert_eq!(config.validate().is_ok(), valid, "{capacity}/{concurrent}");
        }
        let errors = MemoryConfig {
            auto_extract_queue_capacity: 0,
            auto_extract_max_concurrent: 9,
            ..MemoryConfig::default()
        }
        .validate()
        .unwrap_err();
        assert!(has_error(&errors, "auto_extract_queue_capacity", "1..=1024"));
        assert!(has_error(&errors, "auto_extract_max_concurrent", "1..=8"));
        let yaml: MemoryConfig = serde_yaml::from_str(
            "auto_extract_model_group: extract\nauto_extract_queue_capacity: 8\nauto_extract_max_concurrent: 2\n",
        )
        .unwrap();
        assert_eq!(yaml.auto_extract_model_group, "extract");
        assert_eq!(yaml.auto_extract_queue_capacity, 8);
        assert_eq!(yaml.auto_extract_max_concurrent, 2);
    }

    #[test]
    fn auto_extract_min_interval_defaults_to_zero_and_is_range_checked() {
        assert_eq!(MemoryConfig::default().auto_extract_min_interval_seconds, 0);

        for value in [0, 86_400] {
            let config = MemoryConfig {
                auto_extract_min_interval_seconds: value,
                ..MemoryConfig::default()
            };
            config.validate().unwrap();
        }

        let config = MemoryConfig {
            auto_extract_min_interval_seconds: 86_401,
            ..MemoryConfig::default()
        };
        let errors = config.validate().unwrap_err();
        assert!(
            has_error(
                &errors,
                "auto_extract_min_interval_seconds",
                "expected a value in 0..=86400"
            ),
            "{errors:?}"
        );
    }

    #[test]
    fn lexical_retrieval_query_limit_defaults_and_is_range_checked() {
        let defaults = MemoryConfig::default();
        assert_eq!(defaults.retrieval_query_max_chars, 4_096);
        assert!(defaults.qdrant.is_none(), "the limit applies without Qdrant");
        for (chars, valid) in [(1, true), (65_536, true), (0, false), (65_537, false)] {
            let config = MemoryConfig {
                retrieval_query_max_chars: chars,
                ..MemoryConfig::default()
            };
            assert_eq!(config.validate().is_ok(), valid, "{chars}");
        }
        let errors = MemoryConfig {
            retrieval_query_max_chars: 0,
            ..MemoryConfig::default()
        }
        .validate()
        .unwrap_err();
        assert!(has_error(&errors, "retrieval_query_max_chars", "1..=65536"));
        let yaml: MemoryConfig = serde_yaml::from_str(
        "retrieval_query_max_chars: 1200\nqdrant:\n qdrant_url: http://127.0.0.1:6334\n embedding_provider: openai\n embedding_model: text-embedding-3-small\n retrieval_query_max_chars: 300\n",
    )
    .unwrap();
        assert_eq!(yaml.retrieval_query_max_chars, 1_200);
        assert_eq!(yaml.qdrant.unwrap().retrieval_query_max_chars, 300);
    }

    #[test]
    fn consolidation_defaults_are_off_and_legacy_configs_validate_unchanged() {
        let config: MemoryConfig = serde_yaml::from_str(
            r#"
enabled: true
database_path: ./state/memory.db
auto_extract_enabled: true
auto_extract_provider: openai
auto_extract_model: gpt-4.1-mini
decay_schedule_hours: 48
"#,
        )
        .unwrap();
        assert!(!config.consolidation_enabled);
        assert!(config.consolidation_provider.is_empty());
        assert!(config.consolidation_model.is_empty());
        config.validate_with_provider_names(["openai"]).unwrap();
        assert_eq!(config.resolve_consolidation_pair().unwrap().0, "openai");
        assert_eq!(MemoryConfig::default().resolve_consolidation_pair(), None);
    }

    #[test]
    fn consolidation_max_concurrent_batches_defaults_to_two_when_key_absent() {
        let config: MemoryConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(config.consolidation_max_concurrent_batches, 2);
        config.validate().unwrap();

        let config: MemoryConfig = serde_yaml::from_str(
            r#"
enabled: true
database_path: ./state/memory.db
consolidation_enabled: true
consolidation_provider: openai
consolidation_model: gpt-4.1-mini
"#,
        )
        .unwrap();
        assert_eq!(config.consolidation_max_concurrent_batches, 2);
        config.validate_with_provider_names(["openai"]).unwrap();
    }

    #[test]
    fn consolidation_max_concurrent_batches_accepts_bounds_and_rejects_out_of_range() {
        for value in [1, 8] {
            let config = MemoryConfig {
                consolidation_max_concurrent_batches: value,
                ..MemoryConfig::default()
            };
            config.validate().unwrap();
        }

        for (field, value, message) in [
            (
                "consolidation_max_concurrent_batches",
                0,
                "expected a value in 1..=8",
            ),
            (
                "consolidation_max_concurrent_batches",
                9,
                "expected a value in 1..=8",
            ),
        ] {
            let config = MemoryConfig {
                consolidation_max_concurrent_batches: value,
                ..MemoryConfig::default()
            };
            let errors = config.validate().unwrap_err();
            assert!(
                has_error(&errors, field, message),
                "value {value}: {errors:?}"
            );
        }
    }

    #[test]
    fn consolidation_enabled_with_unresolved_provider_is_a_field_error() {
        let config = MemoryConfig {
            consolidation_enabled: true,
            consolidation_provider: "missing".to_owned(),
            consolidation_model: "consolidator".to_owned(),
            ..MemoryConfig::default()
        };
        let errors = config
            .validate_with_provider_names(["openai", "anthropic"])
            .unwrap_err();
        assert!(has_error(
            &errors,
            "consolidation_provider",
            "unresolved value"
        ));
        config
            .validate_with_provider_names(["missing", "openai"])
            .unwrap();
    }

    #[test]
    fn consolidation_falls_back_to_auto_extract_pair() {
        let config = MemoryConfig {
            consolidation_enabled: true,
            auto_extract_provider: "openai".to_owned(),
            auto_extract_model: "gpt-4.1-mini".to_owned(),
            ..MemoryConfig::default()
        };
        config.validate_with_provider_names(["openai"]).unwrap();
        assert_eq!(
            config.resolve_consolidation_pair(),
            Some(("openai".to_owned(), "gpt-4.1-mini".to_owned()))
        );

        // Mixed fallback: explicit provider, model from auto-extract.
        let config = MemoryConfig {
            consolidation_enabled: true,
            consolidation_provider: "anthropic".to_owned(),
            auto_extract_provider: "openai".to_owned(),
            auto_extract_model: "gpt-4.1-mini".to_owned(),
            ..MemoryConfig::default()
        };
        config
            .validate_with_provider_names(["openai", "anthropic"])
            .unwrap();
        assert_eq!(
            config.resolve_consolidation_pair(),
            Some(("anthropic".to_owned(), "gpt-4.1-mini".to_owned()))
        );
    }

    #[test]
    fn consolidation_enabled_with_no_resolvable_pair_is_an_error() {
        // Neither consolidation_* nor auto_extract_* set at all.
        let config = MemoryConfig {
            consolidation_enabled: true,
            ..MemoryConfig::default()
        };
        let errors = config.validate_with_provider_names(["openai"]).unwrap_err();
        assert!(has_error(
            &errors,
            "consolidation_provider",
            "must not be empty"
        ));
        assert!(has_error(
            &errors,
            "consolidation_model",
            "must not be empty"
        ));

        // Fallback provider exists but neither model resolves.
        let config = MemoryConfig {
            consolidation_enabled: true,
            auto_extract_provider: "openai".to_owned(),
            ..MemoryConfig::default()
        };
        let errors = config.validate_with_provider_names(["openai"]).unwrap_err();
        assert!(has_error(
            &errors,
            "consolidation_model",
            "must not be empty"
        ));
    }

    #[test]
    fn consolidation_with_provider_but_no_model_is_a_field_error() {
        let config = MemoryConfig {
            consolidation_enabled: true,
            consolidation_provider: "openai".to_owned(),
            ..MemoryConfig::default()
        };
        let errors = config.validate_with_provider_names(["openai"]).unwrap_err();
        assert!(has_error(
            &errors,
            "consolidation_model",
            "must not be empty"
        ));
        assert_eq!(
            errors
                .iter()
                .filter(|error| error.field == "consolidation_provider")
                .count(),
            0
        );
    }

    #[test]
    fn consolidation_model_group_skips_pair_validation() {
        let config = MemoryConfig {
            consolidation_enabled: true,
            consolidation_model_group: "consolidation".to_owned(),
            ..MemoryConfig::default()
        };
        config.validate_with_provider_names(["openai"]).unwrap();
    }

    #[test]
    fn consolidation_route_prefers_group_then_pair_then_none() {
        let config = MemoryConfig {
            consolidation_model_group: " consolidation ".to_owned(),
            consolidation_provider: "openai".to_owned(),
            consolidation_model: "gpt-4.1-mini".to_owned(),
            ..MemoryConfig::default()
        };
        let route = config.resolve_consolidation_route().unwrap();
        assert_eq!(route, ConsolidationRoute::ModelGroup("consolidation".to_owned()));
        assert_eq!(
            route.request_target(),
            (String::new(), "consolidation".to_owned())
        );

        let config = MemoryConfig {
            auto_extract_provider: "openai".to_owned(),
            auto_extract_model: "gpt-4.1-mini".to_owned(),
            ..MemoryConfig::default()
        };
        let route = config.resolve_consolidation_route().unwrap();
        assert_eq!(
            route,
            ConsolidationRoute::Pinned {
                provider: "openai".to_owned(),
                model: "gpt-4.1-mini".to_owned(),
            }
        );
        assert_eq!(
            route.request_target(),
            ("openai".to_owned(), "gpt-4.1-mini".to_owned())
        );

        assert_eq!(MemoryConfig::default().resolve_consolidation_route(), None);
    }

    #[test]
    fn consolidation_model_group_deserializes_from_yaml() {
        let config: MemoryConfig = serde_yaml::from_str(
            r#"
enabled: true
consolidation_enabled: true
consolidation_model_group: consolidation
"#,
        )
        .unwrap();
        assert_eq!(config.consolidation_model_group, "consolidation");
        config.validate_with_provider_names(["openai"]).unwrap();
        assert!(MemoryConfig::default().consolidation_model_group.is_empty());
    }

    #[test]
    fn invalid_qdrant_schemes_hosts_and_credentials_are_rejected() {
        for url in [
            "grpc://qdrant.example.com",
            "http://",
            "https:///collections",
            "https://user:pass@qdrant.example.com",
            "HTTP://qdrant.example.com",
        ] {
            let mut qdrant = qdrant_config();
            qdrant.qdrant_url = url.to_owned();
            let config = MemoryConfig {
                qdrant: Some(qdrant),
                ..MemoryConfig::default()
            };
            assert!(has_error(
                &config.validate().unwrap_err(),
                "qdrant.qdrant_url",
                "HTTP or HTTPS URL"
            ));
        }
    }

    #[test]
    fn qdrant_urls_the_client_cannot_parse_are_rejected() {
        for url in ["http://localhost:99999", "http://localhost:6334x"] {
            let mut qdrant = qdrant_config();
            qdrant.qdrant_url = url.to_owned();
            let errors = qdrant.validate().unwrap_err();
            assert!(
                has_error(&errors, "qdrant.qdrant_url", "expected a valid HTTP or HTTPS URL"),
                "{url}: {errors:?}"
            );
        }
        for url in ["http://localhost:63330", "http://[::1]:6333", "https://qdrant.example.com"] {
            let mut qdrant = qdrant_config();
            qdrant.qdrant_url = url.to_owned();
            assert!(qdrant.validate().is_ok(), "{url}");
        }
    }

    #[test]
    fn qdrant_debug_and_serialization_never_show_key_material() {
        let config = MemoryConfig {
            qdrant: Some(MemoryQdrantConfig {
                api_key: Some("fake-qdrant-debug-literal".to_owned()),
                api_key_encrypted: Some("enc-v1:fake-debug-nonce:fake-debug-cipher".to_owned()),
                api_key_env: Some("fake-qdrant-env-literal-key".to_owned()),
                ..qdrant_config()
            }),
            ..MemoryConfig::default()
        };
        let debug = format!("{config:?}");
        for secret in [
            "fake-qdrant-debug-literal",
            "fake-debug-cipher",
            "fake-qdrant-env-literal-key",
        ] {
            assert!(!debug.contains(secret), "Debug leaked key material: {debug}");
        }
        assert!(debug.contains("[redacted]"));

        let yaml = serde_yaml::to_string(&config).unwrap();
        assert!(!yaml.contains("fake-qdrant-debug-literal"), "{yaml}");
        assert!(!yaml.contains("api_key:"), "{yaml}");
        // Unset key fields are not written, so existing files stay unchanged.
        let plain = serde_yaml::to_string(&qdrant_config()).unwrap();
        assert!(!plain.contains("api_key"), "{plain}");
        // The GET status flag is accepted on input and never written back.
        let echoed: MemoryQdrantConfig = serde_json::from_value(serde_json::json!({
            "qdrant_url": "http://localhost:6334",
            "api_key_configured": true
        }))
        .unwrap();
        assert!(!serde_json::to_string(&echoed).unwrap().contains("api_key_configured"));
    }

    #[test]
    fn qdrant_threshold_weights_collection_and_embedding_fields_are_validated() {
        let mut qdrant = qdrant_config();
        qdrant.qdrant_collection = String::new();
        qdrant.similarity_threshold = f32::NAN;
        qdrant.embedding_provider = " ".to_owned();
        qdrant.embedding_model = String::new();
        qdrant.fts_weight = -0.1;
        qdrant.vector_weight = f32::INFINITY;
        let errors = MemoryConfig {
            qdrant: Some(qdrant),
            ..MemoryConfig::default()
        }
        .validate()
        .unwrap_err();

        for field in [
            "qdrant.qdrant_collection",
            "qdrant.similarity_threshold",
            "qdrant.embedding_provider",
            "qdrant.embedding_model",
            "qdrant.fts_weight",
            "qdrant.vector_weight",
        ] {
            assert!(errors.iter().any(|error| error.field == field), "{field}");
        }

        let mut qdrant = qdrant_config();
        qdrant.fts_weight = 0.0;
        qdrant.vector_weight = 0.0;
        let errors = MemoryConfig {
            qdrant: Some(qdrant),
            ..MemoryConfig::default()
        }
        .validate()
        .unwrap_err();
        assert!(has_error(
            &errors,
            "qdrant.fts_weight/qdrant.vector_weight",
            "sum greater than 0"
        ));
    }

    #[test]
    fn injection_strategy_deserializes_as_snake_case_through_all_configs() {
        let global: MemoryConfig =
            serde_yaml::from_str("injection_strategy: synthetic_message").unwrap();
        let provider: ProviderMemoryOverride =
            serde_yaml::from_str("injection_strategy: system_prompt_prefix").unwrap();
        let model: ModelGroupMemoryOverride =
            serde_yaml::from_str("injection_strategy: synthetic_message").unwrap();

        assert_eq!(
            global.injection_strategy,
            InjectionStrategy::SyntheticMessage
        );
        assert_eq!(
            provider.injection_strategy,
            Some(InjectionStrategy::SystemPromptPrefix)
        );
        assert_eq!(
            model.injection_strategy,
            Some(InjectionStrategy::SyntheticMessage)
        );
    }

    #[test]
    fn valid_full_configuration_deserializes_and_validates() {
        let config: MemoryConfig = serde_yaml::from_str(
            r#"
enabled: true
database_path: ./state/memory.db
injection_strategy: synthetic_message
max_injection_tokens: 10000
auto_extract_enabled: true
auto_extract_provider: openai
auto_extract_model: gpt-4.1-mini
auto_extract_min_turns: 12
decay_schedule_hours: 48
max_memories_per_namespace: 5000
allow_sensitive_storage: true
show_feedback: false
default_prompts: ["default assistant"]
custom_sensitive_patterns: ["SECRET-[0-9]+"]
qdrant:
  qdrant_url: https://qdrant.example.com:6333
  qdrant_collection: project_memories
  similarity_threshold: 0.25
  embedding_provider: openai
  embedding_model: text-embedding-3-small
  fts_weight: 0.3
  vector_weight: 0.7
"#,
        )
        .unwrap();

        config.validate_with_provider_names(["openai"]).unwrap();
        assert_eq!(
            config.injection_strategy,
            InjectionStrategy::SyntheticMessage
        );
        assert_eq!(config.qdrant.unwrap().qdrant_collection, "project_memories");
    }

    #[test]
    fn resolution_is_field_local_with_model_group_precedence() {
        let global = MemoryConfig {
            enabled: true,
            injection_strategy: InjectionStrategy::SystemPromptPrefix,
            max_injection_tokens: 500,
            show_feedback: true,
            ..MemoryConfig::default()
        };
        let provider = ProviderMemoryOverride {
            enabled: Some(false),
            injection_strategy: Some(InjectionStrategy::SyntheticMessage),
            max_injection_tokens: Some(750),
            show_feedback: Some(false),
        };
        let model_group = ModelGroupMemoryOverride {
            enabled: Some(true),
            injection_strategy: None,
            max_injection_tokens: Some(0),
            show_feedback: None,
        };

        assert_eq!(
            global.resolve(Some(&provider), Some(&model_group)),
            EffectiveMemoryConfig {
                enabled: true,
                injection_strategy: InjectionStrategy::SyntheticMessage,
                max_injection_tokens: 0,
                show_feedback: false,
            }
        );
    }

    #[test]
    fn resolution_falls_back_independently_and_preserves_explicit_false() {
        let global = MemoryConfig {
            enabled: true,
            injection_strategy: InjectionStrategy::SyntheticMessage,
            max_injection_tokens: 250,
            show_feedback: true,
            ..MemoryConfig::default()
        };
        let provider = ProviderMemoryOverride {
            enabled: Some(false),
            max_injection_tokens: Some(0),
            ..ProviderMemoryOverride::default()
        };
        let model_group = ModelGroupMemoryOverride {
            show_feedback: Some(false),
            ..ModelGroupMemoryOverride::default()
        };

        assert_eq!(
            global.resolve(Some(&provider), Some(&model_group)),
            EffectiveMemoryConfig {
                enabled: false,
                injection_strategy: InjectionStrategy::SyntheticMessage,
                max_injection_tokens: 0,
                show_feedback: false,
            }
        );
        assert_eq!(
            global.resolve(None, None),
            EffectiveMemoryConfig {
                enabled: true,
                injection_strategy: InjectionStrategy::SyntheticMessage,
                max_injection_tokens: 250,
                show_feedback: true,
            }
        );
    }

    #[test]
    fn override_validation_accepts_bounds_and_rejects_out_of_range_tokens() {
        for tokens in [0, MAX_INJECTION_TOKENS] {
            ProviderMemoryOverride {
                max_injection_tokens: Some(tokens),
                ..ProviderMemoryOverride::default()
            }
            .validate()
            .unwrap();
            ModelGroupMemoryOverride {
                max_injection_tokens: Some(tokens),
                ..ModelGroupMemoryOverride::default()
            }
            .validate()
            .unwrap();
        }

        for errors in [
            ProviderMemoryOverride {
                max_injection_tokens: Some(MAX_INJECTION_TOKENS + 1),
                ..ProviderMemoryOverride::default()
            }
            .validate()
            .unwrap_err(),
            ModelGroupMemoryOverride {
                max_injection_tokens: Some(MAX_INJECTION_TOKENS + 1),
                ..ModelGroupMemoryOverride::default()
            }
            .validate()
            .unwrap_err(),
        ] {
            assert!(has_error(
                &errors,
                "max_injection_tokens",
                "expected a value in 0..=10000"
            ));
        }
    }

    #[test]
    fn unknown_fields_are_rejected_at_every_level() {
        assert!(serde_yaml::from_str::<MemoryConfig>("surprise: true").is_err());
        assert!(serde_yaml::from_str::<MemoryQdrantConfig>("surprise: true").is_err());
        assert!(serde_yaml::from_str::<ProviderMemoryOverride>("surprise: true").is_err());
        assert!(serde_yaml::from_str::<ModelGroupMemoryOverride>("surprise: true").is_err());
    }

    // **Validates: Requirements 3.1, 3.2, 3.3, 3.4**
    //
    // Preservation: MemoryQdrantConfig YAML without vector_dimension field
    // deserializes correctly. Currently the struct has no such field, so any
    // valid YAML for the current fields works. After the fix adds the field,
    // this test verifies it defaults to None (backward compatible).
    #[test]
    fn preservation_qdrant_config_without_vector_dimension_deserializes() {
        let yaml = r#"
qdrant_url: https://qdrant.example.com:6333
qdrant_collection: obey_memories
similarity_threshold: 0.7
embedding_provider: openai
embedding_model: text-embedding-3-small
fts_weight: 0.4
vector_weight: 0.6
"#;
        let config: MemoryQdrantConfig = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(config.qdrant_url, "https://qdrant.example.com:6333");
        assert_eq!(config.qdrant_collection, "obey_memories");
        assert!((config.similarity_threshold - 0.7).abs() < f32::EPSILON);
        assert_eq!(config.embedding_provider, "openai");
        assert_eq!(config.embedding_model, "text-embedding-3-small");
        assert!((config.fts_weight - 0.4).abs() < f32::EPSILON);
        assert!((config.vector_weight - 0.6).abs() < f32::EPSILON);
        assert_eq!(config.vector_dimension, None);
    }

    // **Validates: Requirements 3.4**
    //
    // Preservation: MemoryQdrantConfig::default() remains stable. This captures
    // the current default field values to guard against accidental regressions.
    #[test]
    fn preservation_qdrant_config_default_unchanged() {
        let defaults = MemoryQdrantConfig::default();
        assert_eq!(defaults.qdrant_url, "");
        assert_eq!(defaults.qdrant_collection, "obey_memories");
        assert!((defaults.similarity_threshold - 0.7).abs() < f32::EPSILON);
        assert_eq!(defaults.embedding_provider, "");
        assert_eq!(defaults.embedding_model, "");
        assert!((defaults.fts_weight - 0.4).abs() < f32::EPSILON);
        assert!((defaults.vector_weight - 0.6).abs() < f32::EPSILON);
        assert_eq!(defaults.retrieval_timeout_seconds, 5);
        assert_eq!(defaults.retrieval_query_max_chars, 4096);
        assert_eq!(defaults.vector_dimension, None);
    }

    // **Validates: Requirements 3.3, 3.4**
    //
    // Preservation: Validation continues to pass for valid MemoryQdrantConfig
    // without a vector_dimension field. After the fix, this proves configs
    // without the optional field remain valid.
    #[test]
    fn preservation_qdrant_config_validation_passes_without_vector_dimension() {
        let config = MemoryQdrantConfig {
            qdrant_url: "https://qdrant.example.com:6333".to_owned(),
            qdrant_collection: "obey_memories".to_owned(),
            similarity_threshold: 0.7,
            embedding_provider: "openai".to_owned(),
            embedding_model: "text-embedding-3-small".to_owned(),
            fts_weight: 0.4,
            vector_weight: 0.6,
            vector_dimension: None,
            ..MemoryQdrantConfig::default()
        };
        config.validate().unwrap();
    }

    // **Validates: Requirements 3.4**
    //
    // Preservation: Empty/default YAML deserializes to MemoryQdrantConfig::default()
    // confirming serde(default) behavior is stable.
    #[test]
    fn preservation_qdrant_config_empty_yaml_matches_default() {
        let config: MemoryQdrantConfig = serde_yaml::from_str("{}").unwrap();
        assert_eq!(config, MemoryQdrantConfig::default());
    }

    #[test]
    fn invalid_custom_patterns_name_the_index_without_echoing_the_pattern() {
        let config = MemoryConfig {
            custom_sensitive_patterns: vec![
                "VALID-[0-9]+".to_owned(),
                "(?<hunter2".to_owned(),
            ],
            ..MemoryConfig::default()
        };

        let errors = config.validate().unwrap_err();
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(errors[0].field, "custom_sensitive_patterns[1]");
        assert_eq!(errors[0].message, "is not a valid regular expression");
        assert!(!errors[0].to_string().contains("hunter2"));
    }

    #[test]
    fn pii_provider_fields_deserialize_with_snake_case_policy() {
        let config: MemoryConfig = serde_yaml::from_str(
            "pii_provider: memory-pii\npii_provider_failure_policy: fail_open\n",
        )
        .unwrap();
        assert_eq!(config.pii_provider.as_deref(), Some("memory-pii"));
        assert_eq!(
            config.pii_provider_failure_policy,
            PiiProviderFailureMode::FailOpen
        );
        assert!(serde_yaml::from_str::<MemoryConfig>("pii_provider_failure_policy: skip\n").is_err());
    }

    #[test]
    fn anonymous_access_defaults_to_disabled_and_accepts_shared() {
        assert_eq!(
            MemoryConfig::default().anonymous_access,
            AnonymousMemoryAccess::Disabled
        );
        let config: MemoryConfig = serde_yaml::from_str("enabled: true\n").unwrap();
        assert_eq!(config.anonymous_access, AnonymousMemoryAccess::Disabled);
        let shared: MemoryConfig = serde_yaml::from_str("anonymous_access: shared\n").unwrap();
        assert_eq!(shared.anonymous_access, AnonymousMemoryAccess::Shared);
        assert_eq!(
            serde_json::to_value(&shared).unwrap()["anonymous_access"],
            "shared"
        );
        assert!(serde_yaml::from_str::<MemoryConfig>("anonymous_access: open\n").is_err());
    }

    fn guardrail_provider(
        name: &str,
        provider_type: GuardrailProviderType,
    ) -> crate::guardrail::config::GuardrailProviderConfig {
        crate::guardrail::config::GuardrailProviderConfig {
            name: name.to_owned(),
            provider_type,
            failure_policy: crate::guardrail::config::FailurePolicy::FailClose,
            timeout_seconds: 5,
            settings: Default::default(),
        }
    }

    fn guardrails(providers: Vec<crate::guardrail::config::GuardrailProviderConfig>) -> GuardrailConfig {
        GuardrailConfig {
            providers,
            ..GuardrailConfig::default()
        }
    }

    #[test]
    fn pii_provider_selection_is_deterministic() {
        let unset = MemoryConfig::default();
        assert_eq!(select_pii_provider(&unset, None), PiiProviderChoice::None);
        let regex_only = guardrails(vec![guardrail_provider("pii-regex", GuardrailProviderType::Regex)]);
        assert_eq!(
            select_pii_provider(&unset, Some(&regex_only)),
            PiiProviderChoice::None,
            "regex and custom_http are eligible only by explicit name"
        );

        let one = guardrails(vec![
            guardrail_provider("moderation", GuardrailProviderType::OpenaiModeration),
            guardrail_provider("presidio-a", GuardrailProviderType::Presidio),
        ]);
        assert_eq!(
            select_pii_provider(&unset, Some(&one)),
            PiiProviderChoice::Automatic("presidio-a".to_owned())
        );

        let two = guardrails(vec![
            guardrail_provider("presidio-a", GuardrailProviderType::Presidio),
            guardrail_provider("presidio-b", GuardrailProviderType::Presidio),
            guardrail_provider("pii-http", GuardrailProviderType::CustomHttp),
        ]);
        assert_eq!(
            select_pii_provider(&unset, Some(&two)),
            PiiProviderChoice::Ambiguous(vec!["presidio-a".to_owned(), "presidio-b".to_owned()])
        );

        for name in ["presidio-b", "pii-http"] {
            let explicit = MemoryConfig {
                pii_provider: Some(name.to_owned()),
                ..MemoryConfig::default()
            };
            assert_eq!(
                select_pii_provider(&explicit, Some(&two)),
                PiiProviderChoice::Explicit(name.to_owned())
            );
        }
        let blank = MemoryConfig {
            pii_provider: Some("  ".to_owned()),
            ..MemoryConfig::default()
        };
        assert_eq!(
            select_pii_provider(&blank, Some(&one)),
            PiiProviderChoice::Automatic("presidio-a".to_owned()),
            "a blank name means automatic"
        );
    }

    #[test]
    fn unknown_and_ineligible_pii_providers_are_invalid() {
        let config = guardrails(vec![
            guardrail_provider("moderation", GuardrailProviderType::OpenaiModeration),
            guardrail_provider("semantic", GuardrailProviderType::Semantic),
        ]);
        let missing = MemoryConfig {
            pii_provider: Some("missing".to_owned()),
            ..MemoryConfig::default()
        };
        assert!(matches!(
            select_pii_provider(&missing, Some(&config)),
            PiiProviderChoice::Invalid(message) if message.contains("missing") && message.contains("not declared")
        ));
        assert!(matches!(
            select_pii_provider(&missing, None),
            PiiProviderChoice::Invalid(_)
        ));
        for (name, label) in [("moderation", "openai_moderation"), ("semantic", "semantic")] {
            let ineligible = MemoryConfig {
                pii_provider: Some(name.to_owned()),
                ..MemoryConfig::default()
            };
            assert!(matches!(
                select_pii_provider(&ineligible, Some(&config)),
                PiiProviderChoice::Invalid(message) if message.contains(label)
            ));
        }
    }
}
