//! Core types for the persistent memory store.
//!
//! Feature implementations live in sibling modules. Only modules whose files
//! exist in the current implementation wave are declared here.

pub mod admin;
pub mod config;
pub mod consolidation;
pub mod context_detector;
pub mod decay;
pub mod extraction_adapter;
pub mod extractor;
pub mod injector;
pub mod metrics;
pub mod namespace;
pub mod scoring;
pub mod sensitive;
pub mod store;
pub(crate) mod validation;
pub mod vector;
pub mod vector_worker;

pub use config::{
    select_pii_provider, AnonymousMemoryAccess, ConsolidationRoute, EffectiveMemoryConfig,
    MemoryConfig,
    MemoryConfigError, MemoryQdrantConfig, MemoryValidationResult, ModelGroupMemoryOverride,
    PiiProviderChoice, PiiProviderFailureMode, ProviderMemoryOverride,
};
pub use consolidation::{
    group_candidates, parse_decisions, run_consolidation, ConsolidationContext,
    ConsolidationCounts, ConsolidationError, ConsolidationProgress, ConsolidationProgressSnapshot,
    Decision,
};
pub use context_detector::{sanitize_label, ContextDetector, DetectedContext};
pub use decay::{ConsolidationHook, DecayScheduler, EvictionEventPublisher, EvictionSink};
pub use extraction_adapter::GatewayExtractionAdapter;
pub use extractor::{
    conversation_turns, extraction_context, new_turn_start, new_user_messages,
    AsyncExtractionRequest, CompressionExtractionInput, CompressionMessageSnapshot,
    CompressionRemovalReport, EnqueueOutcome, ExtractionCounts, ExtractionMessage,
    ExtractionMessageOrigin, ExtractionPolicy, ExtractionRole, MemoryExtractionProvider,
    MemoryExtractionProviderError, MemoryExtractionProviderRequest, MemoryExtractor,
    StructuredMemoryCandidate, DEFAULT_EXTRACTION_QUEUE_CAPACITY, EXTRACTION_CONTEXT_MAX_CHARS,
    EXTRACTION_CONTEXT_PREFIX, MAX_QUEUED_JOBS_PER_NAMESPACE, MAX_THROTTLE_ENTRIES,
    MEMORY_EXTRACTION_INTERNAL_TAG, THROTTLE_STALE_AFTER,
};
pub use injector::{
    available_budget, extract_injected_block, format_memories, merge_retrieval_scores,
    remove_injected_block, retrieve_with_vector_fallback, strip_formatting, MemoryInjector,
};
pub use metrics::{ConsolidationLastPass, MemoryMetrics};
pub use namespace::{
    explicit_project_context, is_valid_project_id, sanitize_vk_id, validate_namespace,
    MemoryIdentity, MAX_NAMESPACE_CHARS, MAX_PROJECT_ID_CHARS, MAX_VK_ID_CHARS,
};
pub use scoring::{apply_decay, rank_score, ranked_score, recency_boost};
pub use sensitive::{
    PiiProviderErrorKind, PiiProviderSelection, PiiProviderSummary, PiiSelectionStatus,
    ResolvedPiiProvider, SensitiveCategory, SensitiveContentScanner, SensitiveMatchSource,
    SensitiveProtection, SensitiveProtectionSummary, SensitiveScanError, SensitiveScanOptions,
    SensitiveScanResult,
};
pub use store::{
    EvictedEntry, MemoryEntryInput, MemoryEntryPage, MemoryNamespace, MemorySort,
    MemorySortField, MemoryStats, MemoryStore, NewMemoryEntry, StoreOptions, StoreOutcome,
};
pub use vector::{
    MemoryVectorTier, QdrantConnector, QdrantMemoryVectorTier, VectorErrorClass, VectorMatch,
    VectorPoint, VectorPointPage, VectorTierConnector,
};
pub use vector_worker::{
    VectorJob, VectorJobSender, VectorReconcileError, VectorReconcileReport, VectorRecreateError,
    VectorTierState, VectorTierStatus,
};

#[cfg(test)]
mod property_tests;
#[cfg(test)]
mod store_property_tests;

use std::path::Path;
use std::sync::{Arc, Mutex, Once};
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use uuid::Uuid;

use crate::compression::token_counter::TokenCounter;
use crate::models::openai::OpenAIRequest;

use decay::DisabledConsolidationHook;
use validation::validate_memory_content;
use vector_worker::{VectorIndexWorker, VectorSchedule, VectorTierSlot};

/// Errors produced by memory configuration, persistence, and processing.
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    /// A SQLite persistence operation failed.
    #[error("memory store error: {0}")]
    Store(#[from] rusqlite::Error),

    /// Memory content exceeded the allowed character count.
    #[error("memory content is too long: {length} characters (maximum {max})")]
    ContentTooLong { length: usize, max: usize },

    /// Memory content did not meet the minimum character count.
    #[error("memory content is too short: {length} characters (minimum {min})")]
    ContentTooShort { length: usize, min: usize },

    /// Memory configuration is invalid.
    #[error("memory configuration error: {0}")]
    Config(String),

    /// The request conflicts with the current state of the store.
    ///
    /// Carries a sanitized, client-safe static message (no internal detail)
    /// and maps to HTTP 409 at the admin layer, matching the conflict-status
    /// convention of the supersede endpoint.
    #[error("{0}")]
    Conflict(&'static str),

    /// An optional Qdrant operation failed.
    #[error("memory Qdrant error: {0}")]
    Qdrant(String),

    /// Memory extraction failed.
    #[error("memory extraction error: {0}")]
    Extraction(String),

    /// A blocking store task was cancelled or panicked before completing.
    ///
    /// Synchronous SQLite work is dispatched to the blocking thread pool so it
    /// cannot occupy an async worker; this is distinct from a SQL-level failure.
    #[error("memory blocking task error: {0}")]
    TaskFailed(String),
}

/// Run a blocking memory-store operation on the blocking thread pool.
///
/// [`MemoryStore`] holds a `std::sync::Mutex<Connection>` and every method does
/// synchronous SQLite I/O, including FTS5 scans and write transactions. Awaiting
/// those inline parks a Tokio worker for the lock wait plus the query; because a
/// single connection serializes all callers, sufficient concurrency can occupy
/// every worker and stall the gateway. Mirrors the decay module's `run_cycle`,
/// which already dispatched its store work this way.
async fn spawn_store_task<T, F>(task: F) -> Result<T, MemoryError>
where
    F: FnOnce() -> Result<T, MemoryError> + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(task).await {
        Ok(result) => result,
        Err(error) => Err(MemoryError::TaskFailed(error.to_string())),
    }
}

/// Administrative creation was rejected before or during persistence.
#[derive(Debug, thiserror::Error)]
pub enum AdminCreateError {
    #[error("namespace must use non-empty ASCII segments separated by '::'")]
    InvalidNamespace,
    #[error("{0}")]
    InvalidContent(String),
    #[error("content contains sensitive information")]
    SensitiveContent,
    #[error("sensitive-content scan failed: {0}")]
    Scan(String),
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

/// Memory classification used for namespace assignment and decay behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryType {
    Preference,
    Fact,
    Context,
    Decision,
}

/// A single persistent memory record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: Uuid,
    pub namespace: String,
    pub content: String,
    pub memory_type: MemoryType,
    pub relevance_score: f64,
    pub created_at: DateTime<Utc>,
    pub last_accessed_at: DateTime<Utc>,
    pub access_count: u64,
    pub source_request_id: Option<Uuid>,
    /// When the entry content was last edited; `None` for never-edited entries.
    ///
    /// Serialized as RFC 3339 like the other timestamps. Deserialization also
    /// accepts integer epoch seconds, the format emitted before schema v5.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_optional_timestamp"
    )]
    pub updated_at: Option<DateTime<Utc>>,
    /// Entry that superseded this one; `None` while the entry is active.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<Uuid>,
}

/// Accept `null`, an RFC 3339 string, or integer epoch seconds.
fn deserialize_optional_timestamp<'de, D>(
    deserializer: D,
) -> Result<Option<DateTime<Utc>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::de::Error;

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum TimestampRepr {
        EpochSeconds(i64),
        Rfc3339(String),
    }

    match Option::<TimestampRepr>::deserialize(deserializer)? {
        None => Ok(None),
        Some(TimestampRepr::EpochSeconds(seconds)) => DateTime::<Utc>::from_timestamp(seconds, 0)
            .map(Some)
            .ok_or_else(|| D::Error::custom("timestamp is outside the supported range")),
        Some(TimestampRepr::Rfc3339(text)) => DateTime::parse_from_rfc3339(&text)
            .map(|timestamp| Some(timestamp.with_timezone(&Utc)))
            .map_err(D::Error::custom),
    }
}

/// Context classification produced by automatic context detection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextType {
    /// A project detected from file paths, carrying its 16-character hash.
    Project(String),
    /// An agent detected from a system prompt, carrying its 16-character hash.
    Agent(String),
    /// User-level fallback with relevance-only retrieval.
    User,
}

/// User and optional context scopes used for isolated retrieval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedNamespace {
    pub user_scope: String,
    pub context_scope: Option<String>,
}

/// Per-request memory override from `X-Obey-Memory-Mode` (memory spec
/// Req 8.1-8.3). `Configured` is the default: no override, configured
/// memory behavior applies unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryMode {
    /// Skip memory retrieval/injection and extraction for this request.
    Off,
    /// Inject memories as usual but skip extraction for this request.
    ReadOnly,
    /// No override: apply configured memory behavior.
    Configured,
}

impl MemoryMode {
    /// True when extraction may run: only the default (no override)
    /// permits it — `Off` and `ReadOnly` both skip extraction
    /// (Req 8.1/8.2).
    pub fn extraction_allowed(self) -> bool {
        matches!(self, MemoryMode::Configured)
    }
}

/// Namespace generations captured when a request starts; a write whose
/// target generation moved since then is stale.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NamespaceGenerations {
    pub user: u64,
    pub context: Option<u64>,
}

/// Where request-scoped memory writes made below the handler (the router's
/// compression heuristic) may land. Installed by the handler around routing
/// with `router::scope_memory_write`; absent means "write nothing".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryWriteScope {
    /// The caller's resolved namespace.
    pub namespace: ResolvedNamespace,
    /// `false` for read-only requests.
    pub extraction_allowed: bool,
    /// Index of the first message of the current turn.
    pub new_turn_start: usize,
    /// Namespace generations captured before routing.
    pub generations: Option<NamespaceGenerations>,
}

/// Placement strategy for recalled memories in an outgoing request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InjectionStrategy {
    SystemPromptPrefix,
    SyntheticMessage,
}

/// A ranked memory candidate with its estimated injection cost.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredMemory {
    pub entry: MemoryEntry,
    /// Ranking score: relevance × importance × recency × scope.
    pub final_score: f64,
    /// Lexical relevance in `[0.0, 1.0]` (relative bm25 weighted by term
    /// coverage); `0.0` when the candidate came from vector search only.
    pub lexical_score: f64,
    /// Vector similarity in `[0.0, 1.0]`; `0.0` without a vector match.
    pub vector_score: f64,
    pub estimated_tokens: u32,
}

/// Memory operation metadata collected for a single request cycle.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct InjectionResult {
    pub memories_injected: u32,
    pub injection_tokens: u32,
    pub memories_stored: u32,
    pub sensitive_rejected: u32,
}

/// Result of one request-side memory orchestration pass.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRequestResult {
    pub context: ContextType,
    pub namespace: ResolvedNamespace,
    pub injection: InjectionResult,
    /// Lifecycle generations of `namespace`, read before injection; every
    /// extraction write of this request checks them.
    pub generations: NamespaceGenerations,
    /// The recalled-memory envelope injected into the request (`None` when
    /// nothing was injected). Later guardrail passes may rewrite the copy in
    /// the request; [`extract_injected_block`] reads that current text.
    pub injected_block: Option<String>,
}

/// Result of response-side explicit extraction and background scheduling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryResponseResult {
    pub extraction: ExtractionCounts,
    pub automatic_extraction: EnqueueOutcome,
}

struct DisabledExtractionProvider;

#[async_trait]
impl MemoryExtractionProvider for DisabledExtractionProvider {
    async fn extract(
        &self,
        _request: MemoryExtractionProviderRequest,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        Err(MemoryExtractionProviderError::new(
            "automatic memory extraction provider is disabled",
        ))
    }
}

static SENSITIVE_STORAGE_WARNING: Once = Once::new();

/// Lifecycle states of a consolidation background job (requirement 3.3).
///
/// The string forms are the stable, snake_case wire values surfaced by the
/// admin status endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ConsolidationJobState {
    Running,
    Completed,
    Failed,
}

/// One in-memory consolidation job record (requirements 3.1/3.3).
///
/// Counters and error classes only — never memory content, provider
/// payloads, or credentials (C9). A new job replaces the previous record so
/// the registry holds at most one job, mirroring the training manager.
#[derive(Debug)]
pub struct ConsolidationJob {
    pub job_id: Uuid,
    pub state: ConsolidationJobState,
    pub started_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    progress: Arc<consolidation::ConsolidationProgress>,
    /// Infrastructure-level error class when the pass itself failed
    /// (never per-batch outcomes, which the progress counters carry).
    error_class: Option<&'static str>,
    /// Result counts once the pass finished; `None` while running.
    pub counts: Option<ConsolidationCounts>,
}

impl ConsolidationJob {
    fn new(job_id: Uuid) -> Self {
        Self {
            job_id,
            state: ConsolidationJobState::Running,
            started_at: Utc::now(),
            finished_at: None,
            progress: Arc::new(consolidation::ConsolidationProgress::default()),
            error_class: None,
            counts: None,
        }
    }

    /// Content-free error-class summary in stable snake_case (C9/C10):
    /// the infrastructure error class plus per-batch outcome counters.
    fn error_summary(&self) -> Vec<(&'static str, u64)> {
        let snapshot = self.progress.snapshot();
        let mut summary = Vec::new();
        if let Some(class) = self.error_class {
            summary.push((class, 1));
        }
        if snapshot.provider_errors > 0 {
            summary.push(("provider_error", snapshot.provider_errors));
        }
        if snapshot.skipped_batches > 0 {
            summary.push(("skipped_batch", snapshot.skipped_batches));
        }
        summary
    }

    fn finish(&mut self, counts: ConsolidationCounts, error_class: Option<&'static str>) {
        self.counts = Some(counts);
        self.error_class = error_class;
        // Requirement 3.3: every batch failed => failed; at least one
        // successful batch => completed with the (possibly non-empty)
        // error summary. Provider errors and skips are disjoint outcome
        // classes, so their sum equals the failed-batch count.
        let snapshot = self.progress.snapshot();
        let failed_batches = counts.provider_errors as u64 + counts.skipped_batches as u64;
        let every_batch_failed =
            snapshot.batches_done > 0 && failed_batches >= snapshot.batches_done;
        self.state = if error_class.is_some() || every_batch_failed {
            ConsolidationJobState::Failed
        } else {
            ConsolidationJobState::Completed
        };
        self.finished_at = Some(Utc::now());
    }
}

/// Typed, content-free status payload for the admin status endpoint
/// (requirement 3.3): identifiers, states, timestamps, progress counters,
/// and stable snake_case error classes — never memory content, provider
/// payloads, or credentials (C9).
#[derive(Debug, Clone, Serialize)]
pub struct ConsolidationJobStatus {
    pub job_id: Uuid,
    pub state: ConsolidationJobState,
    pub started_at: DateTime<Utc>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<DateTime<Utc>>,
    pub namespaces_total: u64,
    pub namespaces_done: u64,
    pub batches_total: u64,
    pub batches_done: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub error_summary: Vec<ConsolidationJobErrorClass>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counts: Option<ConsolidationCounts>,
    /// Provider failures per content-free error class (e.g.
    /// `upstream_http_502`, `consolidation_timeout`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub provider_error_classes: Vec<ConsolidationJobErrorClass>,
    /// Trace id of the most recent provider failure that carried one.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_error_trace_id: Option<String>,
}

/// One stable snake_case error class with its occurrence count (C10).
#[derive(Debug, Clone, Serialize)]
pub struct ConsolidationJobErrorClass {
    pub class: String,
    pub count: u64,
}

/// Runs one bounded consolidation pass after each decay cycle (requirement
/// 3.6) and backs the background execution shared by the on-demand admin
/// job trigger (requirements 3.1/3.5) and the post-decay hook.
struct MemoryConsolidationRunner {
    store: Arc<MemoryStore>,
    provider: Arc<dyn MemoryExtractionProvider>,
    scanner: Arc<SensitiveContentScanner>,
    vector_jobs: VectorJobSender,
    config: Arc<RwLock<MemoryConfig>>,
    metrics: Arc<MemoryMetrics>,
    /// Serializes passes: the post-decay hook and the manual admin trigger
    /// share one gate so two concurrent passes can never read the same
    /// active sources and double-merge them.
    pass_gate: Arc<tokio::sync::Mutex<()>>,
    /// Shared in-memory job registry (owned by [`MemorySystem`]); the
    /// manual trigger and the post-decay hook both register their passes
    /// here so the admin status endpoint observes every background pass.
    job: Arc<tokio::sync::Mutex<Option<ConsolidationJob>>>,
}

impl MemoryConsolidationRunner {
    /// Single construction path for the startup hook, the hot-reload hook,
    /// and the manual admin trigger so the three call sites cannot drift.
    fn new(
        store: Arc<MemoryStore>,
        provider: Arc<dyn MemoryExtractionProvider>,
        scanner: Arc<SensitiveContentScanner>,
        vector_jobs: VectorJobSender,
        config: Arc<RwLock<MemoryConfig>>,
        metrics: Arc<MemoryMetrics>,
        pass_gate: Arc<tokio::sync::Mutex<()>>,
        job: Arc<tokio::sync::Mutex<Option<ConsolidationJob>>>,
    ) -> Self {
        Self {
            store,
            provider,
            scanner,
            vector_jobs,
            config,
            metrics,
            pass_gate,
            job,
        }
    }

    /// Convenience wrapper mirroring [`Self::new`] for callers holding a
    /// [`MemorySystem`] reference, such as the manual admin trigger and the
    /// hot-reload hook replacement.
    fn from_system(
        system: &MemorySystem,
        pass_gate: Arc<tokio::sync::Mutex<()>>,
        job: Arc<tokio::sync::Mutex<Option<ConsolidationJob>>>,
    ) -> Self {
        Self::new(
            Arc::clone(&system.store),
            Arc::clone(&system.extraction_provider),
            Arc::clone(&system.sensitive_scanner),
            system.vector.sender(),
            Arc::clone(&system.config),
            Arc::clone(&system.metrics),
            pass_gate,
            job,
        )
    }

    /// Build the context for one pass from the current config snapshot.
    ///
    /// `None` when consolidation is disabled (background passes only — a
    /// manual trigger passes `require_enabled = false` so an explicit
    /// operator request runs even while background consolidation is off) or
    /// when the provider/model pair does not resolve through the requirement
    /// 3.7 fallback chain.
    ///
    /// The batch concurrency bound comes from the configured
    /// `consolidation_max_concurrent_batches` key so hot-reloaded values
    /// apply to the next pass without a restart.
    async fn context_for_pass(
        &self,
        require_enabled: bool,
        progress: Option<Arc<consolidation::ConsolidationProgress>>,
    ) -> Option<ConsolidationContext> {
        let config = self.config.read().await.clone();
        if require_enabled && !config.consolidation_enabled {
            return None;
        }
        let (provider_name, model) = config.resolve_consolidation_route()?.request_target();
        Some(ConsolidationContext {
            store: Arc::clone(&self.store),
            provider: Arc::clone(&self.provider),
            scanner: Arc::clone(&self.scanner),
            vector_jobs: Some(self.vector_jobs.clone()),
            allow_sensitive_storage: config.allow_sensitive_storage,
            provider_name,
            model,
            maximum_concurrent_provider_calls: config.consolidation_max_concurrent_batches as usize,
            provider_timeout: (!self.provider.enforces_own_deadline())
                .then(|| Duration::from_secs(120)),
            progress,
        })
    }

    /// Run one pass, record its counts (requirement 3.6), and log completion.
    async fn execute_pass(
        &self,
        context: ConsolidationContext,
    ) -> Result<ConsolidationCounts, MemoryError> {
    let counts = run_consolidation(context).await?;
    tracing::info!(
        merged = counts.merged,
        superseded = counts.superseded,
        kept = counts.kept,
        skipped_batches = counts.skipped_batches,
        provider_errors = counts.provider_errors,
        stale_decisions = counts.stale_decisions,
        pruned = counts.pruned,
        "memory consolidation pass completed"
    );
        self.metrics.record_consolidation_pass(counts);
        Ok(counts)
    }

    /// Validate-then-spawn one background pass (requirements 3.1/3.5),
    /// updating the shared job registry around the same execution path the
    /// post-decay hook uses. Returns the job id immediately; the spawned
    /// task holds the owned gate guard for the whole pass, so admission
    /// (gate occupancy) and job-record occupancy are atomic — a second
    /// trigger while this pass is running or pending observes a locked
    /// gate and never overwrites the running job record.
    async fn spawn_pass(
        self: &Arc<Self>,
        gate: tokio::sync::OwnedMutexGuard<()>,
    ) -> Uuid {
        let job_id = Uuid::new_v4();
        let job_record = ConsolidationJob::new(job_id);
        let progress = Arc::clone(&job_record.progress);
        *self.job.lock().await = Some(job_record);
        let runner = Arc::clone(self);
        tokio::spawn(async move {
            runner
                .run_pass_to_completion(gate, progress, false)
                .await;
        });
        job_id
    }

    /// Hold the gate, run one pass, and fold the outcome into the registry
    /// record (state, counts, error classes — no content, C9).
    async fn run_pass_to_completion(
        &self,
        gate: tokio::sync::OwnedMutexGuard<()>,
        progress: Arc<consolidation::ConsolidationProgress>,
        require_enabled: bool,
    ) {
        // The owned guard handed over by the caller (admission) is held
        // for the whole pass so no second pass can start over the same
        // sources while this one runs.
        let _gate = gate;
        let Some(context) = self.context_for_pass(require_enabled, Some(progress)).await else {
            if let Some(record) = self.job.lock().await.as_mut() {
                record.finish(
                    ConsolidationCounts::default(),
                    Some("consolidation_provider_unconfigured"),
                );
            }
            return;
        };
        let result = self.execute_pass(context).await;
        if let Some(record) = self.job.lock().await.as_mut() {
            match result {
                Ok(counts) => record.finish(counts, None),
                Err(_) => record.finish(
                    ConsolidationCounts::default(),
                    Some("pass_infrastructure_error"),
                ),
            }
        }
    }

    /// Try to admit one background pass (manual trigger or post-decay
    /// hook) by acquiring the shared gate without waiting. `Ok` carries
    /// the owned guard the spawned task will hold for the pass; `Err` is
    /// the sanitized conflict for a pass that is already running.
    fn try_admit_pass(
        &self,
    ) -> Result<tokio::sync::OwnedMutexGuard<()>, MemoryError> {
        self.pass_gate
            .clone()
            .try_lock_owned()
            .map_err(|_| MemoryError::Conflict("consolidation already in progress"))
    }
}

#[async_trait]
impl ConsolidationHook for MemoryConsolidationRunner {
    async fn run_consolidation_pass(&self) {
        // Requirement 3.5: the decay hook uses the same background-job
        // execution path as the manual trigger — same shared pass gate
        // (admission is the same atomic try-lock), same context
        // construction, same `execute_pass`, and the same job registry,
        // so scheduled passes are visible in the status endpoint too. A
        // hook firing while another pass holds the gate skips gracefully.
        let Ok(gate) = self.try_admit_pass() else {
            tracing::info!("memory consolidation pass skipped: another pass is running");
            return;
        };
        let job_record = ConsolidationJob::new(Uuid::new_v4());
        let progress = Arc::clone(&job_record.progress);
        *self.job.lock().await = Some(job_record);
        self.run_pass_to_completion(gate, progress, true).await;
    }
}

type EvictionPublisherSlot = Arc<std::sync::RwLock<Option<Arc<dyn EvictionEventPublisher>>>>;

/// Coordinates persistent storage, context detection, injection, extraction, and decay.
pub struct MemorySystem {
    pub store: Arc<MemoryStore>,
    pub context_detector: Arc<ContextDetector>,
    pub injector: Arc<MemoryInjector>,
    pub extractor: Arc<MemoryExtractor>,
    pub metrics: Arc<MemoryMetrics>,
    pub config: Arc<RwLock<MemoryConfig>>,
    /// Installed vector tier (read by retrieval); written only by `vector`.
    vector_tier: VectorTierSlot,
    /// Sole owner of vector writes, retries and the connection supervisor.
    vector: VectorIndexWorker,
    sensitive_scanner: Arc<SensitiveContentScanner>,
    decay_scheduler: Mutex<DecayScheduler>,
    /// Dashboard eviction sink shared with the decay scheduler; also receives
    /// capacity evictions from admin creates. One slot, so setting it again
    /// replaces it instead of adding a second subscriber.
    /// Shared with the extractor, which publishes extraction evictions.
    eviction_publisher: EvictionPublisherSlot,
    extraction_provider: Arc<dyn MemoryExtractionProvider>,
    extraction_provider_available: bool,
    /// Shared consolidation pass gate: one holder at a time across the
    /// post-decay hook and the manual admin trigger.
    consolidation_pass_gate: Arc<tokio::sync::Mutex<()>>,
    /// In-memory consolidation job registry owned by this system (no
    /// persistent job storage); holds at most the most recent job record.
    consolidation_job: Arc<tokio::sync::Mutex<Option<ConsolidationJob>>>,
}

impl MemorySystem {
    /// Initializes SQLite and starts the decay scheduler.
    ///
    /// The extraction provider may be omitted only while automatic extraction is
    /// disabled. Wave 10's gateway adapter can be supplied through this boundary
    /// without coupling the memory module to router dispatch.
    pub async fn new(
        config: MemoryConfig,
        pii_provider: Option<ResolvedPiiProvider>,
        extraction_provider: Option<Arc<dyn MemoryExtractionProvider>>,
    ) -> Result<Self, MemoryError> {
        Self::new_with_vector(config, pii_provider, extraction_provider, None).await
    }

    pub async fn new_with_vector(
        config: MemoryConfig,
        pii_provider: Option<ResolvedPiiProvider>,
        extraction_provider: Option<Arc<dyn MemoryExtractionProvider>>,
        vector_tier: Option<Arc<dyn MemoryVectorTier>>,
    ) -> Result<Self, MemoryError> {
        validate_config(&config)?;
        if config.auto_extract_enabled && extraction_provider.is_none() {
            return Err(MemoryError::Config(
                "auto_extract_enabled requires a memory extraction provider adapter".to_owned(),
            ));
        }
        warn_sensitive_storage_once(&config);

        let metrics = Arc::new(MemoryMetrics::new());
        let store = Arc::new(MemoryStore::with_metrics(
            Path::new(&config.database_path),
            metrics.clone(),
        )?);
        let context_detector = Arc::new(ContextDetector::new(config.default_prompts.clone()));
        let injector = Arc::new(MemoryInjector::with_metrics(
            store.clone(),
            TokenCounter::new(),
            metrics.clone(),
        ));
        let scanner = Arc::new(
            SensitiveContentScanner::new(&config.custom_sensitive_patterns, pii_provider)
                .map_err(|error| MemoryError::Config(error.to_string()))?
                .with_metrics(metrics.clone()),
        );
        let extraction_provider_available = extraction_provider.is_some();
        let provider = extraction_provider.unwrap_or_else(|| Arc::new(DisabledExtractionProvider));
        let vector_ready = vector_tier.is_some();
        let vector_tier: VectorTierSlot = Arc::new(RwLock::new(vector_tier));
        let vector = VectorIndexWorker::start(
            Arc::clone(&store),
            Arc::clone(&vector_tier),
            vector_ready,
            VectorSchedule::default(),
        );
        let eviction_publisher: EvictionPublisherSlot = Arc::new(std::sync::RwLock::new(None));
        let extraction_evictions = Arc::clone(&eviction_publisher);
        let stored_jobs = vector.sender();
        let evicted_jobs = vector.sender();
        let extractor = MemoryExtractor::with_metrics(
            store.clone(),
            scanner.clone(),
            Arc::clone(&provider),
            config.auto_extract_max_concurrent as usize,
            Duration::from_secs(config.auto_extract_timeout_seconds),
            metrics.clone(),
        )?
        .with_stored_entry_callback(Arc::new(move |entry| {
            stored_jobs.enqueue(VectorJob::Index(entry.id));
        }))
        .with_evicted_entries_callback(Arc::new(move |evicted| {
            publish_capacity_evictions(&extraction_evictions, evicted);
            enqueue_evicted_deletes(&evicted_jobs, evicted);
        }));
        extractor.configure_queue(
            config.auto_extract_queue_capacity as usize,
            config.auto_extract_max_concurrent as usize,
        );
        let extractor = Arc::new(extractor);
    let config = Arc::new(RwLock::new(config));
    let consolidation_pass_gate = Arc::new(tokio::sync::Mutex::new(()));
    let consolidation_job = Arc::new(tokio::sync::Mutex::new(None));
    let consolidation_hook: Arc<dyn ConsolidationHook> =
        if config.read().await.consolidation_enabled {
            Arc::new(MemoryConsolidationRunner::new(
                Arc::clone(&store),
                Arc::clone(&provider),
                Arc::clone(&scanner),
                vector.sender(),
                Arc::clone(&config),
                Arc::clone(&metrics),
                Arc::clone(&consolidation_pass_gate),
                Arc::clone(&consolidation_job),
            ))
        } else {
            Arc::new(DisabledConsolidationHook)
        };
        let decay_jobs = vector.sender();
        let decay_scheduler = DecayScheduler::with_parts(
            (*store).clone(),
            config.read().await.decay_schedule_hours,
            config.read().await.max_memories_per_namespace as usize,
            metrics.clone(),
            consolidation_hook,
            Some(Arc::new(move |evicted: &[EvictedEntry]| {
                enqueue_evicted_deletes(&decay_jobs, evicted)
            })),
        )?;

        Ok(Self {
            store,
            context_detector,
            injector,
            extractor,
            metrics,
            config,
            vector_tier,
            vector,
            sensitive_scanner: scanner.clone(),
            decay_scheduler: Mutex::new(decay_scheduler),
            eviction_publisher,
        extraction_provider: provider,
        extraction_provider_available,
        consolidation_pass_gate,
        consolidation_job,
    })
}

    /// Validates and stores one administrator-created entry.
    pub async fn admin_create(
        &self,
        namespace: String,
        content: String,
        memory_type: MemoryType,
    ) -> Result<MemoryEntry, AdminCreateError> {
        self.admin_create_with_evictions(namespace, content, memory_type)
            .await
            .map(|(entry, _evicted)| entry)
    }

    /// [`MemorySystem::admin_create`] plus the entries the namespace capacity
    /// limit evicted in the same transaction.
    async fn admin_create_with_evictions(
        &self,
        namespace: String,
        content: String,
        memory_type: MemoryType,
    ) -> Result<(MemoryEntry, Vec<EvictedEntry>), AdminCreateError> {
        if !validate_namespace(&namespace) {
            return Err(AdminCreateError::InvalidNamespace);
        }
        validate_memory_content(&content)
            .map_err(|error| AdminCreateError::InvalidContent(error.to_string()))?;

        let config = self.config.read().await.clone();
        let scan = self
            .sensitive_scanner
            .scan_with_options(
                &content,
                SensitiveScanOptions {
                    allow_sensitive_storage: config.allow_sensitive_storage,
                },
            )
            .await
            .map_err(|error| AdminCreateError::Scan(error.to_string()))?;
        if scan.contains_sensitive {
            return Err(AdminCreateError::SensitiveContent);
        }

        let store = Arc::clone(&self.store);
        let options = StoreOptions {
            max_memories_per_namespace: config.max_memories_per_namespace as usize,
            expected_generation: None,
            skip_duplicates: false,
        };
        let outcome = spawn_store_task(move || {
            store.store_entry_checked(
                NewMemoryEntry {
                    namespace,
                    content,
                    memory_type,
                    source_request_id: None,
                },
                options,
            )
        })
        .await
        .map_err(AdminCreateError::Memory)?;
        let StoreOutcome::Stored { entry, evicted } = outcome else {
            // Unreachable with these options: no duplicate or generation check ran.
            return Err(AdminCreateError::Memory(MemoryError::Conflict(
                "memory store rejected the entry",
            )));
        };
        publish_capacity_evictions(&self.eviction_publisher, &evicted);
        enqueue_evicted_deletes(&self.vector.sender(), &evicted);
        self.vector.enqueue(VectorJob::Index(entry.id));
        Ok((entry, evicted))
    }

    /// Validates and synchronously edits one stored entry, then re-indexes it.
    ///
    /// The same length and sensitive-content screening applied to
    /// [`MemorySystem::admin_create`] runs before any write; on success the
    /// entry is queued for re-indexing (the upsert replaces its point, which
    /// has the entry id). Returns `Ok(None)` when `id` does not match a
    /// stored entry; editing an entry that a consolidation merge already
    /// superseded is rejected with a conflict error (the entry is dead weight
    /// and must not be re-indexed); vector work never fails the store commit.
    pub async fn admin_edit(
        &self,
        id: Uuid,
        content: &str,
        memory_type: &str,
    ) -> Result<Option<MemoryEntry>, AdminCreateError> {
        validate_memory_content(content)
            .map_err(|error| AdminCreateError::InvalidContent(error.to_string()))?;

        let config = self.config.read().await.clone();
        let scan = self
            .sensitive_scanner
            .scan_with_options(
                content,
                SensitiveScanOptions {
                    allow_sensitive_storage: config.allow_sensitive_storage,
                },
            )
            .await
            .map_err(|error| AdminCreateError::Scan(error.to_string()))?;
        if scan.contains_sensitive {
            return Err(AdminCreateError::SensitiveContent);
        }

        // Reject superseded entries before any write: fetch and update run
        // in one blocking task against the same connection so a concurrent
        // supersession cannot slip between the check and the update; the
        // conflict error maps to 409 at the admin layer (the entry is dead
        // weight and must not be re-indexed).
        let store = Arc::clone(&self.store);
        let content = content.to_owned();
        let memory_type = memory_type.to_owned();
        let updated = match spawn_store_task(move || {
            let existing = store.get_entry_by_id(id)?;
            match existing {
                None => Ok(None),
                Some(entry) => {
                    if entry.superseded_by.is_some() {
                        return Err(MemoryError::Conflict("memory entry is already superseded"));
                    }
                    store.update_entry(id, &content, &memory_type)
                }
            }
        })
        .await
        {
            Ok(updated) => updated,
            Err(error) => return Err(AdminCreateError::Memory(error)),
        };
        match updated {
            None => Ok(None),
            Some(entry) => {
                self.vector.enqueue(VectorJob::Index(entry.id));
                Ok(Some(entry))
            }
        }
    }

    /// Deletes one entry, then queues the removal of its vector point
    /// (retried until applied, also across Qdrant outages).
    ///
    /// Returns `Ok(false)` when `id` does not match a stored entry; vector
    /// work never fails the store commit.
    pub async fn admin_delete(&self, id: Uuid) -> Result<bool, MemoryError> {
        let store = Arc::clone(&self.store);
        let deleted = spawn_store_task(move || {
            let Some(entry) = store.get_entry_by_id(id)? else {
                return Ok(None);
            };
            Ok(store.delete_entry(id)?.then_some(entry.namespace))
        })
        .await?;
        let Some(namespace) = deleted else {
            return Ok(false);
        };
        self.vector.enqueue(VectorJob::Delete { id, namespace });
        Ok(true)
    }

    /// Clears a namespace, then queues the removal of its vector points
    /// (exact `namespace` payload match).
    ///
    /// Vector work never fails the store commit.
    pub async fn admin_clear(&self, namespace: &str) -> Result<u64, MemoryError> {
        let store = Arc::clone(&self.store);
        let namespace_for_store = namespace.to_owned();
        let deleted =
            spawn_store_task(move || store.delete_namespace(&namespace_for_store)).await?;
        self.vector
            .enqueue(VectorJob::DeleteNamespace(namespace.to_owned()));
        Ok(deleted)
    }

    /// Start one consolidation pass as a background job (Req 3.1) and
    /// return its job id immediately; the pass runs outside the HTTP
    /// request behind the shared pass gate, sharing the context
    /// construction, execution, and metric recording of the post-decay
    /// background hook (Req 3.5) so both paths cannot drift.
    ///
    /// A manual operator trigger runs even while `consolidation_enabled`
    /// is false, as long as the provider/model pair resolves; it is the
    /// caller's responsibility to answer 503 when the pair does not
    /// resolve. When a background (or other manual) pass is already
    /// running, this answers a conflict error instead of racing it; the
    /// sanitized `Conflict` message maps to HTTP 409 at the admin layer
    /// without leaking any internal detail.
    pub async fn start_consolidation_job(&self) -> Result<Uuid, MemoryError> {
        if self
            .config
            .read()
            .await
            .resolve_consolidation_route()
            .is_none()
        {
            return Err(MemoryError::Config(
                "consolidation provider is not configured".to_owned(),
            ));
        }
        // Admission is the atomic gate acquisition itself: the owned guard
        // is handed straight to the spawned task, so gate occupancy and
        // job-record occupancy cannot be interleaved. A second trigger
        // while a pass (manual job or post-decay hook) is running or
        // pending finds the gate locked and answers the conflict error.
        let gate = self
            .consolidation_pass_gate
            .clone()
            .try_lock_owned()
            .map_err(|_| MemoryError::Conflict("consolidation already in progress"))?;
        let runner = Arc::new(MemoryConsolidationRunner::from_system(
            self,
            Arc::clone(&self.consolidation_pass_gate),
            Arc::clone(&self.consolidation_job),
        ));
        Ok(runner.spawn_pass(gate).await)
    }

    /// Content-free snapshot of the most recent consolidation job for the
    /// admin status endpoint (Req 3.3). `None` before the first trigger.
    pub async fn consolidation_job_status(&self) -> Option<ConsolidationJobStatus> {
        let registry = self.consolidation_job.lock().await;
        registry.as_ref().map(|record| {
            let progress = record.progress.snapshot();
            ConsolidationJobStatus {
                job_id: record.job_id,
                state: record.state,
                started_at: record.started_at,
                finished_at: record.finished_at,
                namespaces_total: progress.namespaces_total,
                namespaces_done: progress.namespaces_done,
                batches_total: progress.batches_total,
                batches_done: progress.batches_done,
                error_summary: record
                    .error_summary()
                    .into_iter()
                    .map(|(class, count)| ConsolidationJobErrorClass {
                        class: class.to_owned(),
                        count,
                    })
                    .collect(),
                counts: record.counts,
                provider_error_classes: record
                    .progress
                    .provider_error_classes()
                    .into_iter()
                    .map(|(class, count)| ConsolidationJobErrorClass { class, count })
                    .collect(),
                last_error_trace_id: record.progress.last_provider_error_trace_id(),
            }
        })
    }

    /// Sets the dashboard eviction publisher for decay-cycle and capacity
    /// evictions. Replaces any previous publisher.
    pub fn set_eviction_publisher(
        &self,
        publisher: Arc<dyn EvictionEventPublisher>,
    ) -> Result<(), MemoryError> {
        self.decay_scheduler
            .lock()
            .map_err(|_| {
                MemoryError::Config("memory decay scheduler mutex was poisoned".to_owned())
            })?
            .set_eviction_publisher(Arc::clone(&publisher));
        *self
            .eviction_publisher
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(publisher);
        Ok(())
    }

    /// Installs the PII provider protection the gateway resolved from the
    /// configuration (startup and every reload). Replaces the previous one.
    pub fn set_pii_provider(&self, protection: SensitiveProtection) {
        self.sensitive_scanner.set_pii_provider(protection);
    }

    /// Content- and credential-free view of the active sensitive-content
    /// protection for the admin stats endpoint.
    pub async fn sensitive_protection_summary(&self) -> SensitiveProtectionSummary {
        let config = self.config.read().await;
        self.sensitive_scanner
            .summary(config.allow_sensitive_storage, config.pii_provider_failure_policy)
    }

    /// `true` when `identity` has a memory namespace: a virtual key, or no
    /// key under `anonymous_access: shared`. A refusal is counted in
    /// `obey_memory_requests_skipped_total{reason="no_trusted_identity"}`;
    /// callers check this before preparing request data for memory.
    pub async fn admit(&self, identity: &MemoryIdentity) -> bool {
        let anonymous_access = self.config.read().await.anonymous_access;
        self.admit_with(identity, anonymous_access)
    }

    fn admit_with(
        &self,
        identity: &MemoryIdentity,
        anonymous_access: AnonymousMemoryAccess,
    ) -> bool {
        let admitted = ResolvedNamespace::resolve_for(identity, &ContextType::User, anonymous_access)
            .is_some();
        if !admitted {
            self.metrics.record_request_skipped_no_trusted_identity();
        }
        admitted
    }

    /// Detects context, resolves the caller's namespace, and injects memories.
    ///
    /// `Ok(None)` means the request gets no memory: mode `off`, or no
    /// trusted identity while anonymous access is disabled. An explicit
    /// project in `identity` replaces automatic detection.
    ///
    /// `query` is the bounded lexical retrieval text (newest user message
    /// first, at most `memory.retrieval_query_max_chars`); the embedding
    /// query is its first `qdrant.retrieval_query_max_chars` characters.
    #[allow(clippy::too_many_arguments)]
    pub async fn process_request(
        &self,
        request: &mut OpenAIRequest,
        query: &str,
        model_context_window: u32,
        post_truncation_tokens: u32,
        effective_config: EffectiveMemoryConfig,
        identity: &MemoryIdentity,
        mode: MemoryMode,
    ) -> Result<Option<MemoryRequestResult>, MemoryError> {
        if mode == MemoryMode::Off {
            return Ok(None);
        }
        let anonymous_access = self.config.read().await.anonymous_access;
        if !self.admit_with(identity, anonymous_access) {
            return Ok(None);
        }
        let detected = match identity.explicit_project.as_deref() {
            Some(project) => DetectedContext {
                context: explicit_project_context(project),
                display_name: sanitize_label(project),
            },
            None => self.context_detector.detect_with_label(request),
        };
        let context = detected.context;
        let Some(namespace) = ResolvedNamespace::resolve_for(identity, &context, anonymous_access)
        else {
            return Ok(None);
        };
        self.metrics
            .record_project_detection(context_namespace_type(&context));
        let context_kind = match &context {
            ContextType::Project(_) => "project",
            ContextType::Agent(_) => "agent",
            ContextType::User => "user",
        };
        // `upsert_namespace_labels` is a synchronous SQLite write and
        // `retrieve_lexical` runs an FTS5 + bm25 scan; both take the single
        // connection mutex. Run them on the blocking pool so a slow query cannot
        // park an async worker — with memory enabled this sits on the path of
        // every chat request, so inline execution let concurrent traffic occupy
        // every worker thread at once.
        let store = Arc::clone(&self.store);
        let label_scope = namespace
            .context_scope
            .as_deref()
            .unwrap_or(&namespace.user_scope)
            .to_owned();
        let display_name = detected.display_name.clone();
        // Generations are captured here, before the response exists: an admin
        // delete, edit, merge or clear after this point makes every later
        // extraction write of this request stale (TASK §3.5).
        let generation_scopes = (namespace.user_scope.clone(), namespace.context_scope.clone());
        let generations = spawn_store_task(move || {
            store.upsert_namespace_labels(&label_scope, context_kind, display_name.as_deref(), None)?;
            let (user_scope, context_scope) = generation_scopes;
            Ok(NamespaceGenerations {
                user: store.namespace_generation(&user_scope)?,
                context: context_scope
                    .as_deref()
                    .map(|scope| store.namespace_generation(scope))
                    .transpose()?,
            })
        })
        .await?;

        let (injection, injected_block) = if effective_config.enabled {
            let injector = Arc::clone(&self.injector);
            let retrieval_namespace = namespace.clone();
            let retrieval_query = query.to_owned();
            let lexical = spawn_store_task(move || {
                injector.retrieve_lexical(&retrieval_namespace, &retrieval_query, None)
            })
            .await?;
            let candidates = if let (Some(tier), Some(qdrant)) = (
                self.vector_tier.read().await.clone(),
                self.config.read().await.qdrant.clone(),
            ) {
                retrieve_with_vector_fallback(
                    Arc::clone(&self.store),
                    tier.as_ref(),
                    &namespace,
                    injector::embedding_query(query, qdrant.retrieval_query_max_chars),
                    lexical,
                    qdrant.fts_weight,
                    qdrant.vector_weight,
                    std::time::Duration::from_secs(qdrant.retrieval_timeout_seconds),
                )
                .await
            } else {
                lexical
            };
            let (injection, selected_ids, injected_block) = self.injector.inject_candidates(
                request,
                candidates,
                effective_config.injection_strategy,
                model_context_window,
                post_truncation_tokens,
                effective_config.max_injection_tokens,
            );
            if !selected_ids.is_empty() {
                // The access update is a synchronous SQLite write; keep it
                // off the async workers like retrieval above.
                let store = Arc::clone(&self.store);
                spawn_store_task(move || store.update_access_metadata(&selected_ids, Utc::now()))
                    .await?;
            }
            (injection, injected_block)
        } else {
            (InjectionResult::default(), None)
        };

        Ok(Some(MemoryRequestResult {
            context,
            namespace,
            injection,
            generations,
            injected_block,
        }))
    }

    /// Explicit-trigger extraction from the current turn (messages at
    /// `new_turn_start` and later), checked against the request's captured
    /// `generations`.
    pub async fn extract_explicit_response(
        &self,
        messages: &[ExtractionMessage],
        new_turn_start: usize,
        namespace: &ResolvedNamespace,
        generations: NamespaceGenerations,
        request_id: Option<Uuid>,
    ) -> Result<ExtractionCounts, MemoryError> {
        let config = self.config.read().await.clone();
        if !config.enabled {
            return Ok(ExtractionCounts::default());
        }
        let extraction = self
            .extractor
            .extract_explicit(
                messages,
                new_turn_start,
                namespace,
                generations,
                request_id,
                extraction_policy(&config),
            )
            .await?;
        // Stored entries were queued for indexing by the extractor; pending
        // retries belong to the vector worker's due scan, not to responses.
        Ok(extraction)
    }

    /// Queue provider extraction of the current turn after the response was
    /// delivered. Never waits: a full queue, a duplicate job or a caller at
    /// its queue share drops the job (counted in metrics).
    pub async fn schedule_automatic_extraction(
        &self,
        messages: &[ExtractionMessage],
        new_turn_start: usize,
        response_content: &str,
        namespace: &ResolvedNamespace,
        generations: NamespaceGenerations,
        request_id: Option<Uuid>,
    ) -> EnqueueOutcome {
        let config = self.config.read().await.clone();
        if !config.enabled || !config.auto_extract_enabled {
            return EnqueueOutcome::Disabled;
        }
        let Some(route) = config.resolve_auto_extract_route() else {
            return EnqueueOutcome::Disabled;
        };
        self.extractor.try_enqueue(AsyncExtractionRequest {
            route,
            minimum_turns: config.auto_extract_min_turns,
            total_turns: conversation_turns(messages).saturating_add(1),
            min_interval: Duration::from_secs(config.auto_extract_min_interval_seconds),
            context: extraction_context(messages, new_turn_start),
            new_messages: new_user_messages(messages, new_turn_start),
            response: response_content.to_owned(),
            namespace: namespace.clone(),
            generations,
            source_request_id: request_id,
            policy: extraction_policy(&config),
        })
    }

    /// Performs explicit extraction and then queues optional provider extraction.
    ///
    /// The caller must invoke this method only after the response has been
    /// delivered. This API never claims delivery occurred; invocation is the
    /// ordering boundary, and automatic work is queued only after explicit
    /// extraction completes.
    pub async fn process_response(
        &self,
        messages: &[ExtractionMessage],
        new_turn_start: usize,
        response_content: &str,
        namespace: &ResolvedNamespace,
        generations: NamespaceGenerations,
        request_id: Option<Uuid>,
    ) -> Result<MemoryResponseResult, MemoryError> {
        let extraction = self
            .extract_explicit_response(messages, new_turn_start, namespace, generations, request_id)
            .await?;
        let automatic_extraction = self
            .schedule_automatic_extraction(
                messages,
                new_turn_start,
                response_content,
                namespace,
                generations,
                request_id,
            )
            .await;
        Ok(MemoryResponseResult {
            extraction,
            automatic_extraction,
        })
    }

    /// Install a tier directly (tests and embedders without a connector):
    /// stops any connection supervisor; `None` disables the vector tier.
    pub async fn set_vector_tier(&self, tier: Option<Arc<dyn MemoryVectorTier>>) {
        self.vector.install(tier).await;
    }

    /// (Re)connect the vector tier through `connector` in the background,
    /// with bounded retries; `None` disables it. The previous supervisor is
    /// stopped and the current tier cleared, so exactly one supervisor runs.
    pub async fn configure_vector_tier(&self, connector: Option<Arc<dyn VectorTierConnector>>) {
        self.vector.configure(connector).await;
    }

    /// Content-free connection status of the vector tier.
    pub fn vector_status(&self) -> VectorTierStatus {
        self.vector.status()
    }

    /// Queue one vector job (never waits).
    pub fn enqueue_vector_job(&self, job: VectorJob) {
        self.vector.enqueue(job);
    }

    /// One bounded reconciliation pass over the collection.
    pub async fn reconcile_vectors(&self) -> Result<VectorReconcileReport, VectorReconcileError> {
        self.vector.reconcile().await
    }

    /// Delete the Qdrant collection, queue every entry for re-indexing and
    /// restart the connection supervisor (which recreates the collection).
    pub async fn recreate_vector_collection(&self) -> Result<(), VectorRecreateError> {
        self.vector.recreate_collection().await
    }

    /// Run the vector due scan now instead of at the next 60 s tick.
    #[cfg(test)]
    pub(crate) fn request_vector_scan(&self) {
        self.vector.request_scan();
    }

    /// The settings checks [`MemorySystem::reload`] runs before mutating
    /// anything, without needing a running system. The gateway precheck calls
    /// it before saving or publishing a config; `database_path` changes are
    /// checked separately against the running system.
    pub fn validate_reload(config: &MemoryConfig) -> Result<(), MemoryError> {
        validate_config(config)
    }

    /// Applies a validated hot reload while preserving the open store.
    ///
    /// Changing the SQLite path requires a process restart. Every successful
    /// reload replaces the config snapshot and restarts the scheduler once.
    pub async fn reload(&self, new_config: MemoryConfig) -> Result<(), MemoryError> {
        Self::validate_reload(&new_config)?;
        if new_config.auto_extract_enabled && !self.extraction_provider_available {
            return Err(MemoryError::Config(
                "auto_extract_enabled requires a memory extraction provider adapter".to_owned(),
            ));
        }

        let current_path = self.config.read().await.database_path.clone();
        if new_config.database_path != current_path {
            return Err(MemoryError::Config(
                "database_path change requires a gateway restart".to_owned(),
            ));
        }
        // The extractor and consolidation share this scanner, so the new
        // patterns apply to the next write on every path.
        self.sensitive_scanner
            .replace_custom_patterns(&new_config.custom_sensitive_patterns)
            .map_err(|error| MemoryError::Config(error.to_string()))?;
        warn_sensitive_storage_once(&new_config);

        // The vector tier is not touched here: the gateway reconfigures it
        // (`configure_vector_tier`) only when the Qdrant settings or the
        // embedding provider changed.
        self.extractor
            .set_provider_timeout(Duration::from_secs(new_config.auto_extract_timeout_seconds));
        self.extractor.configure_queue(
            new_config.auto_extract_queue_capacity as usize,
            new_config.auto_extract_max_concurrent as usize,
        );
        *self.config.write().await = new_config.clone();
        {
            let mut scheduler = self.decay_scheduler.lock().map_err(|_| {
                MemoryError::Config("memory decay scheduler mutex was poisoned".to_owned())
            })?;
            // Refresh the consolidation hook from the new config before the
            // restart re-spawns the background task. The shared pass gate is
            // carried over so an in-flight pass still excludes the manual trigger.
        let hook: Arc<dyn ConsolidationHook> = if new_config.consolidation_enabled {
            Arc::new(MemoryConsolidationRunner::from_system(
                self,
                Arc::clone(&self.consolidation_pass_gate),
                Arc::clone(&self.consolidation_job),
            ))
        } else {
            Arc::new(DisabledConsolidationHook)
        };
            scheduler.set_consolidation_hook(hook);
            scheduler.restart_decay_scheduler(
                new_config.decay_schedule_hours,
                new_config.max_memories_per_namespace as usize,
            )?;
        }
        Ok(())
    }
}

/// Queue the point delete of every evicted row (capacity and decay).
fn enqueue_evicted_deletes(jobs: &VectorJobSender, evicted: &[EvictedEntry]) {
    for entry in evicted {
        jobs.enqueue(VectorJob::Delete {
            id: entry.id,
            namespace: entry.namespace.clone(),
        });
    }
}

/// Reports capacity evictions (admin creates and extraction writes) to the
/// dashboard publisher, one event per namespace (the same shape as
/// decay-cycle evictions).
fn publish_capacity_evictions(slot: &EvictionPublisherSlot, evicted: &[EvictedEntry]) {
    if evicted.is_empty() {
        return;
    }
    let publisher = slot
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    let Some(publisher) = publisher else {
        return;
    };
    let mut counts: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
    for entry in evicted {
        *counts.entry(entry.namespace.as_str()).or_default() += 1;
    }
    for (namespace, count) in counts {
        publisher.publish_eviction(namespace, count);
    }
}

fn context_namespace_type(context: &ContextType) -> metrics::NamespaceType {
    match context {
        ContextType::Project(_) => metrics::NamespaceType::Project,
        ContextType::Agent(_) => metrics::NamespaceType::Agent,
        ContextType::User => metrics::NamespaceType::User,
    }
}

fn extraction_policy(config: &MemoryConfig) -> ExtractionPolicy {
    ExtractionPolicy {
        allow_sensitive_storage: config.allow_sensitive_storage,
        max_memories_per_namespace: config.max_memories_per_namespace as usize,
    }
}

fn validate_config(config: &MemoryConfig) -> Result<(), MemoryError> {
    config.validate().map_err(|errors| {
        MemoryError::Config(
            errors
                .into_iter()
                .map(|error| error.to_string())
                .collect::<Vec<_>>()
                .join("; "),
        )
    })
}

fn warn_sensitive_storage_once(config: &MemoryConfig) {
    if config.allow_sensitive_storage {
        SENSITIVE_STORAGE_WARNING.call_once(|| {
            tracing::warn!(
                "memory sensitive-content protection is bypassed; sensitive data may be persisted"
            );
        });
    }
}

/// Format the optional user-visible memory activity suffix.
///
/// Structured-output suppression and `show_feedback` are caller policy; this
/// helper suppresses feedback when:
/// - All counters are zero, OR
/// - Only injection occurred (no storage/rejection) and it is NOT the first
///   message in the thread. This avoids noisy per-message feedback when the
///   system is simply re-injecting existing memories without learning anything
///   new.
pub fn format_feedback_suffix(
    injected: u32,
    stored: u32,
    sensitive_rejected: u32,
    is_thread_start: bool,
) -> Option<String> {
    if injected == 0 && stored == 0 && sensitive_rejected == 0 {
        return None;
    }

    // Only show injection-only feedback at thread start; mid-conversation
    // messages only get feedback when new memories are stored or rejected.
    if stored == 0 && sensitive_rejected == 0 && !is_thread_start {
        return None;
    }

    let mut suffix = format!("\n\n---\n📝 {injected} memories injected | {stored} memories stored");
    if sensitive_rejected > 0 {
        suffix.push_str(&format!(
            " ({sensitive_rejected} rejected: sensitive content)"
        ));
    }
    Some(suffix)
}

/// Shared test doubles for vector tiers used across this module's tests.
///
/// Kept as a `#[cfg(test)]` submodule of this file so every `mod.rs` test
/// imports one fake instead of drifting copies; other test files still use
/// their own fakes (cross-file unification is a follow-up).
#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use uuid::Uuid;

    use super::{MemoryEntry, MemoryError, MemoryVectorTier, VectorMatch};

    /// Records index/delete calls for sequencing assertions, and the
    /// namespaces of every search separately.
    pub(crate) struct RecordingVectorTier {
        pub fail_deletes: bool,
        pub events: Mutex<Vec<String>>,
        pub searches: Mutex<Vec<Vec<String>>>,
    }

    impl RecordingVectorTier {
        pub fn new() -> Self {
            Self {
                fail_deletes: false,
                events: Mutex::new(Vec::new()),
                searches: Mutex::new(Vec::new()),
            }
        }

        pub fn events(&self) -> Vec<String> {
            self.events.lock().unwrap().clone()
        }

        pub fn searches(&self) -> Vec<Vec<String>> {
            self.searches.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl MemoryVectorTier for RecordingVectorTier {
        async fn index(&self, entry: &MemoryEntry) -> Result<(), MemoryError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("index:{}", entry.id));
            Ok(())
        }

        async fn search(
            &self,
            _query: &str,
            namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<VectorMatch>, MemoryError> {
            self.searches.lock().unwrap().push(namespaces.to_vec());
            Ok(Vec::new())
        }

        async fn delete_entry(&self, id: Uuid) -> Result<(), MemoryError> {
            self.events.lock().unwrap().push(format!("delete:{id}"));
            if self.fail_deletes {
                return Err(MemoryError::Qdrant("mock delete failure".to_owned()));
            }
            Ok(())
        }

        async fn delete_namespace(&self, namespace: &str) -> Result<(), MemoryError> {
            self.events
                .lock()
                .unwrap()
                .push(format!("delete_namespace:{namespace}"));
            if self.fail_deletes {
                return Err(MemoryError::Qdrant("mock delete failure".to_owned()));
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::{json, Map};
    use tempfile::tempdir;

    use super::test_support::RecordingVectorTier;
    use super::*;

    struct FailingVectorTier;

    #[async_trait]
    impl MemoryVectorTier for FailingVectorTier {
        async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
            Err(MemoryError::Qdrant("mock index failure".to_owned()))
        }

        async fn search(
            &self,
            _query: &str,
            _namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<VectorMatch>, MemoryError> {
            Err(MemoryError::Qdrant("mock search failure".to_owned()))
        }
    }

    struct SuccessfulVectorTier;

    #[async_trait]
    impl MemoryVectorTier for SuccessfulVectorTier {
        async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
            Ok(())
        }

        async fn search(
            &self,
            _query: &str,
            _namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<VectorMatch>, MemoryError> {
            Ok(Vec::new())
        }
    }

    struct TestExtractionProvider {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl MemoryExtractionProvider for TestExtractionProvider {
        async fn extract(
            &self,
            _request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(Vec::new())
        }
    }

    /// Extraction provider whose calls park while paused, used to hold a
    /// consolidation pass mid-flight for gate-contention tests. Unpaused
    /// calls return immediately with a valid empty decisions array so a
    /// completed pass reports zero counts without a skipped batch.
    struct PausableExtractionProvider {
        calls: AtomicUsize,
        paused: Mutex<bool>,
        release: tokio::sync::Notify,
    }

    impl Default for PausableExtractionProvider {
        fn default() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                paused: Mutex::new(false),
                release: tokio::sync::Notify::new(),
            }
        }
    }

    impl PausableExtractionProvider {
        /// Park subsequent provider calls until the returned guard drops.
        async fn hold(&self) -> ReleaseGuard<'_> {
            *self.paused.lock().unwrap() = true;
            ReleaseGuard { provider: self }
        }
    }

    struct ReleaseGuard<'a> {
        provider: &'a PausableExtractionProvider,
    }

    impl Drop for ReleaseGuard<'_> {
        fn drop(&mut self) {
            *self.provider.paused.lock().unwrap() = false;
            // notify_one stores a permit when nothing is parked yet, so a
            // release that races the call's parking cannot be lost.
            self.provider.release.notify_one();
        }
    }

    #[async_trait]
    impl MemoryExtractionProvider for PausableExtractionProvider {
        async fn extract(
            &self,
            _request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            while *self.paused.lock().unwrap() {
                self.release.notified().await;
            }
            Ok(vec![StructuredMemoryCandidate {
                content: "[]".to_owned(),
                memory_type: MemoryType::Fact,
            }])
        }
    }

    async fn wait_for_calls(provider: &PausableExtractionProvider, expected: usize) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while provider.calls.load(Ordering::SeqCst) < expected {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("provider calls must be recorded");
    }

    fn request(content: &str) -> OpenAIRequest {
        OpenAIRequest {
            model: "gpt-4o-mini".to_owned(),
            messages: vec![crate::models::openai::Message {
                role: "user".to_owned(),
                content: json!(content),
                extra: Map::new(),
            }],
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Map::new(),
        }
    }

    async fn system(config: MemoryConfig) -> MemorySystem {
        MemorySystem::new(config, None, None).await.unwrap()
    }

    fn key_identity(vk_id: &str) -> MemoryIdentity {
        MemoryIdentity {
            virtual_key_id: Some(vk_id.to_owned()),
            explicit_project: None,
        }
    }

    fn enabled_effective() -> EffectiveMemoryConfig {
        EffectiveMemoryConfig {
            enabled: true,
            injection_strategy: InjectionStrategy::SystemPromptPrefix,
            max_injection_tokens: 500,
            show_feedback: true,
        }
    }

    async fn system_with_shared_fact(anonymous_access: AnonymousMemoryAccess) -> MemorySystem {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            anonymous_access,
            ..MemoryConfig::default()
        })
        .await;
        system
            .store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::default".to_owned(),
                    content: "Use alpha project stable Rust conventions.".to_owned(),
                    memory_type: MemoryType::Decision,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        system
    }

    #[tokio::test]
    async fn anonymous_requests_get_no_memory_unless_shared_access_is_enabled() {
        let system = system_with_shared_fact(AnonymousMemoryAccess::Disabled).await;
        let anonymous = MemoryIdentity::default();
        assert!(!system.admit(&anonymous).await);

        let mut outgoing = request("alpha project Rust");
        let original = serde_json::to_value(&outgoing).unwrap();
        let result = system
            .process_request(
                &mut outgoing,
                "alpha project Rust",
                128_000,
                100,
                enabled_effective(),
                &anonymous,
                MemoryMode::Configured,
            )
            .await
            .unwrap();
        assert_eq!(result, None);
        assert_eq!(serde_json::to_value(outgoing).unwrap(), original);
        assert!(system
            .metrics
            .gather()
            .contains("obey_memory_requests_skipped_total{reason=\"no_trusted_identity\"} 2\n"));
        assert_eq!(system.store.stats().unwrap().total_count, 1);

        let shared = system_with_shared_fact(AnonymousMemoryAccess::Shared).await;
        assert!(shared.admit(&anonymous).await);
        let mut outgoing = request("alpha project Rust");
        let result = shared
            .process_request(
                &mut outgoing,
                "alpha project Rust",
                128_000,
                100,
                enabled_effective(),
                &anonymous,
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("shared anonymous access resolves user::default");
        assert_eq!(result.namespace.user_scope, "user::default");
        assert_eq!(result.injection.memories_injected, 1);
        assert!(shared
            .metrics
            .gather()
            .contains("obey_memory_requests_skipped_total{reason=\"no_trusted_identity\"} 0\n"));
    }

    #[tokio::test]
    async fn explicit_project_and_off_mode_shape_the_request_namespace() {
        let system = system_with_shared_fact(AnonymousMemoryAccess::Disabled).await;
        let identity = MemoryIdentity {
            virtual_key_id: Some("vk-a".to_owned()),
            explicit_project: Some("gateway.v2".to_owned()),
        };
        let mut outgoing = request("Inspect /srv/other/src/a.rs and /srv/other/tests/b.rs");
        let result = system
            .process_request(
                &mut outgoing,
                "alpha",
                128_000,
                100,
                enabled_effective(),
                &identity,
                MemoryMode::ReadOnly,
            )
            .await
            .unwrap()
            .expect("a virtual key resolves a namespace");
        let expected = explicit_project_context("gateway.v2");
        let ContextType::Project(hash) = &expected else {
            panic!("explicit project context");
        };
        assert_eq!(result.context, expected);
        assert_eq!(result.namespace.user_scope, "user::vk-a");
        assert_eq!(
            result.namespace.context_scope,
            Some(format!("user::vk-a::project::{hash}"))
        );

        let off = system
            .process_request(
                &mut request("alpha"),
                "alpha",
                128_000,
                100,
                enabled_effective(),
                &identity,
                MemoryMode::Off,
            )
            .await
            .unwrap();
        assert_eq!(off, None);
    }

    #[tokio::test]
    async fn memory_system_initializes_sqlite_and_disabled_calls_are_noops() {
        let temp = tempdir().unwrap();
        let database_path = temp.path().join("memory.db");
        let config = MemoryConfig {
            database_path: database_path.to_string_lossy().into_owned(),
            ..MemoryConfig::default()
        };
        let system = system(config).await;
        assert!(database_path.is_file());

        let mut outgoing = request("alpha project");
        let original = serde_json::to_value(&outgoing).unwrap();
        let result = system
            .process_request(
                &mut outgoing,
                "alpha project",
                128_000,
                10,
                EffectiveMemoryConfig {
                    enabled: false,
                    injection_strategy: InjectionStrategy::SystemPromptPrefix,
                    max_injection_tokens: 500,
                    show_feedback: true,
                },
                &key_identity("vk"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("a virtual key resolves a namespace");
        assert_eq!(result.injection, InjectionResult::default());
        assert_eq!(serde_json::to_value(outgoing).unwrap(), original);

        let response = system
            .process_response(
                &[ExtractionMessage::caller(
                    ExtractionRole::User,
                    "Remember this disabled fact.",
                )],
                0,
                "answer",
                &result.namespace,
                result.generations,
                None,
            )
            .await
            .unwrap();
        assert_eq!(response.extraction, ExtractionCounts::default());
        assert_eq!(response.automatic_extraction, EnqueueOutcome::Disabled);
        assert_eq!(system.store.stats().unwrap().total_count, 0);
    }

    /// Counts index calls and fails every one (an indexing outage).
    #[derive(Default)]
    struct OutageVectorTier {
        index_calls: AtomicUsize,
    }

    #[async_trait]
    impl MemoryVectorTier for OutageVectorTier {
        async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
            self.index_calls.fetch_add(1, Ordering::SeqCst);
            Err(MemoryError::Qdrant("Qdrant upsert failed: unavailable".to_owned()))
        }

        async fn search(
            &self,
            _query: &str,
            _namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<VectorMatch>, MemoryError> {
            Ok(Vec::new())
        }
    }

    fn retry_deadline(system: &MemorySystem, id: Uuid) -> Option<i64> {
        system
            .store
            .connection()
            .unwrap()
            .query_row(
                "SELECT vector_next_retry_at FROM memories WHERE id = ?1",
                [id.to_string()],
                |row| row.get(0),
            )
            .unwrap()
    }

    #[tokio::test]
    async fn responses_during_an_indexing_outage_add_no_index_attempts() {
        let tier = Arc::new(OutageVectorTier::default());
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let entry = system
            .admin_create(
                "user::outage".to_owned(),
                "Indexed once while Qdrant is down.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while system.store.vector_status(entry.id).unwrap().unwrap().0 != "retry" {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the failed index is scheduled for a retry");
        let deadline = retry_deadline(&system, entry.id);
        assert!(deadline.is_some());

        let namespace = ResolvedNamespace {
            user_scope: "user::outage".to_owned(),
            context_scope: None,
        };
        for _ in 0..2 {
            system
                .process_response(
                    &[ExtractionMessage::caller(
                        ExtractionRole::User,
                        "What does the deploy pipeline look like?",
                    )],
                    0,
                    "It uses canaries.",
                    &namespace,
                    NamespaceGenerations::default(),
                    None,
                )
                .await
                .unwrap();
        }
        for _ in 0..50 {
            tokio::task::yield_now().await;
        }
        assert_eq!(tier.index_calls.load(Ordering::SeqCst), 1);
        assert_eq!(retry_deadline(&system, entry.id), deadline);
        assert_eq!(system.store.vector_status(entry.id).unwrap().unwrap().1, 1);
    }

    #[tokio::test]
    async fn capacity_and_decay_evictions_delete_vector_points() {
        let tier = Arc::new(RecordingVectorTier::new());
        let mut config = vector_config();
        config.max_memories_per_namespace = 2;
        let system = MemorySystem::new_with_vector(
            config,
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let mut created = Vec::new();
        for content in [
            "First capacity eviction candidate.",
            "Second capacity eviction candidate.",
            "Third capacity eviction candidate.",
        ] {
            let (entry, evicted) = system
                .admin_create_with_evictions(
                    "user::capacity".to_owned(),
                    content.to_owned(),
                    MemoryType::Fact,
                )
                .await
                .unwrap();
            created.push((entry, evicted));
        }
        let evicted = created[2].1.clone();
        assert_eq!(evicted.len(), 1);
        wait_for_event(&tier, &format!("delete:{}", evicted[0].id)).await;

        // Decay: rows written past the cap are evicted by the next cycle.
        for content in [
            "Decay eviction candidate one.",
            "Decay eviction candidate two.",
            "Decay eviction candidate three.",
        ] {
            system
                .store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::decay-evict".to_owned(),
                        content: content.to_owned(),
                        memory_type: MemoryType::Context,
                        source_request_id: None,
                    },
                    Some(10),
                )
                .unwrap();
        }
        let result = {
            let scheduler = system.decay_scheduler.lock().unwrap();
            scheduler.run_once().await.unwrap()
        };
        let decay_evicted = result
            .evicted
            .iter()
            .filter(|entry| entry.namespace == "user::decay-evict")
            .collect::<Vec<_>>();
        assert_eq!(decay_evicted.len(), 1);
        wait_for_event(&tier, &format!("delete:{}", decay_evicted[0].id)).await;
    }

    /// Waits until the vector worker marked `id` indexed, so later
    /// lifecycle steps never race its index job.
    async fn wait_for_indexed(system: &MemorySystem, id: Uuid) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while system
                .store
                .vector_status(id)
                .unwrap()
                .is_none_or(|status| status.0 != "indexed")
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the vector worker indexes the entry");
    }

    async fn wait_for_event(tier: &RecordingVectorTier, event: &str) {
        tokio::time::timeout(Duration::from_secs(2), async {
            while !tier.events().iter().any(|seen| seen == event) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("expected tier event {event}: {:?}", tier.events()));
    }

    #[tokio::test]
    async fn admin_insert_survives_vector_failure_and_retry_transitions_to_indexed() {
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            qdrant: Some(MemoryQdrantConfig {
                qdrant_url: "http://localhost:6333".to_owned(),
                embedding_provider: "mock".to_owned(),
                embedding_model: "text-embedding-3-small".to_owned(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let system =
            MemorySystem::new_with_vector(config, None, None, Some(Arc::new(FailingVectorTier)))
                .await
                .unwrap();
        let entry = system
            .admin_create(
                "user::vector".to_owned(),
                "Vector indexing remains asynchronous.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                if system
                    .store
                    .vector_status(entry.id)
                    .unwrap()
                    .is_some_and(|status| status.0 == "retry")
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(system.store.get_entry_by_id(entry.id).unwrap().is_some());
        let retry = system.store.vector_status(entry.id).unwrap().unwrap();
        assert_eq!(retry.0, "retry");
        assert_eq!(retry.1, 1);
        assert!(retry.2.unwrap().contains("mock index failure"));

        system
            .set_vector_tier(Some(Arc::new(SuccessfulVectorTier)))
            .await;
        system
            .store
            .connection()
            .unwrap()
            .execute(
                "UPDATE memories SET vector_next_retry_at = NULL WHERE id = ?1",
                [entry.id.to_string()],
            )
            .unwrap();
        // The worker's due scan retries it (normally every 60 s).
        system.request_vector_scan();
        tokio::time::timeout(Duration::from_secs(2), async {
            while system.store.vector_status(entry.id).unwrap().unwrap().0 != "indexed" {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the due retry indexes the entry");
    }

    fn vector_config() -> MemoryConfig {
        MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            qdrant: Some(MemoryQdrantConfig {
                qdrant_url: "http://localhost:6333".to_owned(),
                embedding_provider: "mock".to_owned(),
                embedding_model: "text-embedding-3-small".to_owned(),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    async fn wait_for_events(tier: &RecordingVectorTier, expected: usize) -> Vec<String> {
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                let events = tier.events();
                if events.len() >= expected {
                    return events;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("tier events must be recorded")
    }

    #[tokio::test]
    async fn admin_edit_rejects_disallowed_content_before_write() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..Default::default()
        })
        .await;
        let entry = system
            .admin_create(
                "user::edit".to_owned(),
                "Original safe stored content.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();

        let rejected = system
            .admin_edit(entry.id, "api key sk-ABCDEFGHIJKLMNOPQRSTUVWXY", "fact")
            .await
            .unwrap_err();
        assert!(matches!(rejected, AdminCreateError::SensitiveContent));
        let short = system
            .admin_edit(entry.id, "tiny two", "fact")
            .await
            .unwrap_err();
        assert!(matches!(short, AdminCreateError::InvalidContent(_)));
        let single_word = system
            .admin_edit(entry.id, "sufficiently-long-word", "fact")
            .await
            .unwrap_err();
        assert!(matches!(single_word, AdminCreateError::InvalidContent(_)));
        let stored = system.store.get_entry_by_id(entry.id).unwrap().unwrap();
        assert_eq!(stored.content, "Original safe stored content.");
    }

    #[tokio::test]
    async fn admin_edit_updates_store_and_tier_observes_a_reindex() {
        let tier = Arc::new(RecordingVectorTier::new());
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let entry = system
            .admin_create(
                "user::edit".to_owned(),
                "Vector indexing remains asynchronous.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        let create_events = wait_for_events(&tier, 1).await;
        assert_eq!(create_events[0], format!("index:{}", entry.id));
        wait_for_indexed(&system, entry.id).await;

        let updated = system
            .admin_edit(entry.id, "Edited content stays safe.", "decision")
            .await
            .unwrap()
            .expect("entry must exist");
        assert_eq!(updated.content, "Edited content stays safe.");
        assert_eq!(updated.memory_type, MemoryType::Decision);
        assert!(updated.updated_at.is_some());

        // The upsert replaces the point (point id = entry id), so the edit
        // needs no delete and never leaves the entry without a point.
        let events = wait_for_events(&tier, 2).await;
        assert_eq!(
            events,
            vec![format!("index:{}", entry.id), format!("index:{}", entry.id)]
        );
        assert_eq!(
            system.store.get_entry_by_id(entry.id).unwrap().unwrap(),
            updated
        );
        tokio::time::timeout(Duration::from_secs(2), async {
            while system.store.vector_status(entry.id).unwrap().unwrap().0 != "indexed" {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the edited content is indexed");
    }

    #[tokio::test]
    async fn admin_edit_returns_none_for_missing_id() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..Default::default()
        })
        .await;
        assert!(system
            .admin_edit(Uuid::from_u128(4242), "Missing entry content.", "fact")
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn admin_edit_rejects_superseded_entry_without_write_or_reindex() {
        let tier = Arc::new(RecordingVectorTier::new());
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let source = system
            .admin_create(
                "user::superseded-edit".to_owned(),
                "First entry that will be superseded.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        let survivor = system
            .admin_create(
                "user::superseded-edit".to_owned(),
                "Second entry that supersedes the first.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        wait_for_indexed(&system, source.id).await;
        wait_for_indexed(&system, survivor.id).await;
        let marked = system
            .store
            .mark_superseded(&[source.id], survivor.id)
            .unwrap();
        assert_eq!(marked, 1);

        let error = system
            .admin_edit(source.id, "Attempting to edit dead weight.", "fact")
            .await
            .unwrap_err();
        match error {
            AdminCreateError::Memory(MemoryError::Conflict(message)) => {
                assert_eq!(message, "memory entry is already superseded");
            }
            other => panic!("expected superseded-entry conflict, got {other:?}"),
        }

        // No write, no re-index: content unchanged and no new tier events
        // beyond the two create-index calls.
        let stored = system.store.get_entry_by_id(source.id).unwrap().unwrap();
        assert_eq!(stored.content, "First entry that will be superseded.");
        let events = wait_for_events(&tier, 2).await;
        assert_eq!(events.len(), 2);
    }

    #[tokio::test]
    async fn manual_job_rejects_while_a_pass_is_running() {
        let provider = Arc::new(PausableExtractionProvider::default());
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            consolidation_enabled: true,
            consolidation_provider: "provider".to_owned(),
            consolidation_model: "model".to_owned(),
            ..Default::default()
        };
        let system = MemorySystem::new_with_vector(config, None, Some(provider.clone()), None)
            .await
            .unwrap();
        seed_near_duplicates(&system);

 // Park the provider so the background pass holds the gate while the
 // manual trigger tries to start.
 let release = provider.hold().await;
 let background = {
     let runner = MemoryConsolidationRunner::from_system(
         &system,
         Arc::clone(&system.consolidation_pass_gate),
         Arc::clone(&system.consolidation_job),
     );
     tokio::spawn(async move { runner.run_consolidation_pass().await })
 };
 wait_for_calls(&provider, 1).await;

        let error = system.start_consolidation_job().await.unwrap_err();
        assert!(error
            .to_string()
            .contains("consolidation already in progress"));

        drop(release);
        background.await.unwrap();

        // Gate released: a manual background job runs again and reaches a
        // terminal state through the registry.
        let job_id = system.start_consolidation_job().await.unwrap();
        let status = wait_for_terminal_job_status(&system, job_id).await;
        assert_eq!(status.state, ConsolidationJobState::Completed);
        assert!(provider.calls.load(Ordering::SeqCst) >= 2);
    }

    #[tokio::test]
    async fn manual_pass_released_gate_lets_background_hook_run() {
        let provider = Arc::new(PausableExtractionProvider::default());
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            consolidation_enabled: true,
            consolidation_provider: "provider".to_owned(),
            consolidation_model: "model".to_owned(),
            ..Default::default()
        };
        let system = MemorySystem::new_with_vector(config, None, Some(provider.clone()), None)
            .await
            .unwrap();
        seed_near_duplicates(&system);

        // Manual background job completes while no background pass holds the
        // gate; the paused provider returns empty candidates, so nothing
        // merges but the provider call count still advances.
        let job_id = system.start_consolidation_job().await.unwrap();
        let status = wait_for_terminal_job_status(&system, job_id).await;
        assert_eq!(status.state, ConsolidationJobState::Completed);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);

 // The background hook then serializes behind the same gate instead
 // of racing the completed manual pass. It now runs through the same
 // job lifecycle, so its pass must surface in the registry.
 let runner = MemoryConsolidationRunner::from_system(
     &system,
     Arc::clone(&system.consolidation_pass_gate),
     Arc::clone(&system.consolidation_job),
 );
 runner.run_consolidation_pass().await;
 assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
 let status = system.consolidation_job_status().await.unwrap();
 assert_eq!(status.state, ConsolidationJobState::Completed);
 assert_eq!(status.namespaces_done, 1);
 assert_eq!(status.batches_done, 1);
    }

    /// Poll the job registry until the given job reaches a terminal state.
    async fn wait_for_terminal_job_status(
        system: &MemorySystem,
        job_id: Uuid,
    ) -> ConsolidationJobStatus {
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let status = system
                    .consolidation_job_status()
                    .await
                    .expect("job record must exist after a trigger");
                assert_eq!(status.job_id, job_id, "registry must keep the latest job");
                if status.state != ConsolidationJobState::Running {
                    return status;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("consolidation job must reach a terminal state")
    }

/// Requirement 3.4 (job-drop/abort semantics, lib-test stand-in for a
/// gateway shutdown): a job aborted mid-batch leaves the store
/// transactionally consistent — no partial batch is written and the
/// durable state reopens untouched, so a later pass resumes from it and
/// runs to completion over the same sources.
#[tokio::test]
async fn aborted_mid_pass_job_leaves_store_transactionally_consistent() {
 let temp = tempdir().unwrap();
 let database_path = temp.path().join("consolidation-consistency.db");
 let provider = Arc::new(PausableExtractionProvider::default());
 let config = MemoryConfig {
  enabled: true,
  database_path: database_path.to_string_lossy().into_owned(),
  consolidation_provider: "provider".to_owned(),
  consolidation_model: "model".to_owned(),
  ..Default::default()
 };
 let system = MemorySystem::new_with_vector(config, None, Some(provider.clone()), None)
  .await
  .unwrap();
 seed_near_duplicates(&system);

 // Drive the job's spawned task directly so the test owns its
 // JoinHandle and can abort it mid-batch exactly like a gateway
 // shutdown aborting the spawned pass. Admission uses the same
 // try-lock the manual trigger uses; the record is installed in the
 // shared registry first, mirroring `spawn_pass`.
 let gate = system
  .consolidation_pass_gate
  .clone()
  .try_lock_owned()
  .expect("gate must be free before the job starts");
 let runner = Arc::new(MemoryConsolidationRunner::from_system(
  &system,
  Arc::clone(&system.consolidation_pass_gate),
  Arc::clone(&system.consolidation_job),
 ));
 let job_id = Uuid::new_v4();
 let job_record = ConsolidationJob::new(job_id);
 let progress = Arc::clone(&job_record.progress);
 *system.consolidation_job.lock().await = Some(job_record);

 // Park the provider so the job stalls inside its only batch, before
 // any store write.
 let release = provider.hold().await;
 let task = tokio::spawn(async move {
  runner.run_pass_to_completion(gate, progress, false).await;
 });
 wait_for_calls(&provider, 1).await;
 let listed = system
  .store
  .list_entries_with_superseded("user::consolidation", 50, 0, true)
  .unwrap();
 assert_eq!(listed.entries.len(), 2);
 assert!(
  listed
   .entries
   .iter()
   .all(|entry| entry.superseded_by.is_none()),
  "no partial batch may be visible while the job is parked mid-batch"
 );

 // Abort the pass task mid-batch and await its termination.
 task.abort();
 let joined = task.await;
 assert!(
  joined.is_err(),
  "the aborted pass task must terminate as cancelled, got {joined:?}"
 );
 // Release the parked provider call so the subsequent pass can answer.
 drop(release);

 // The registry still reports the job as running (the aborted task can
 // no longer finish it); a restart has no durable job state, only the
 // store. The gate guard died with the task, so a new pass is admitted.
 let status = system.consolidation_job_status().await.unwrap();
 assert_eq!(status.job_id, job_id);
 assert_eq!(status.state, ConsolidationJobState::Running);
 assert!(
  system.consolidation_pass_gate.try_lock().is_ok(),
  "the gate must be released when the aborted task drops its guard"
 );

 // Reopen the durable state from a second store instance (WAL permits
 // the concurrent reader): both sources remain active and unsuperseded,
 // so the next pass resumes from the intact pre-pass state.
 let reopened = MemoryStore::new(&database_path).unwrap();
 let reopened_page = reopened
  .list_entries_with_superseded("user::consolidation", 50, 0, true)
  .unwrap();
 assert_eq!(reopened_page.entries.len(), 2);
 assert!(reopened_page
  .entries
  .iter()
  .all(|entry| entry.superseded_by.is_none()));
 drop(reopened);

 // A subsequent pass over the same sources runs to completion once the
 // provider answers, proving the store was left resumable, and the
 // registry record advances to a terminal state for the new job.
 let job_id = system.start_consolidation_job().await.unwrap();
 let status = wait_for_terminal_job_status(&system, job_id).await;
 assert_eq!(status.state, ConsolidationJobState::Completed);
 let active = system
  .store
  .list_entries("user::consolidation", 50, 0)
  .unwrap();
 assert_eq!(active.entries.len(), 2, "empty decisions keep both active");
}

    #[tokio::test]
    async fn admin_delete_survives_vector_delete_failure_and_keeps_it_pending() {
        let tier = Arc::new(RecordingVectorTier {
            fail_deletes: true,
            ..RecordingVectorTier::new()
        });
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let entry = system
            .admin_create(
                "user::edit".to_owned(),
                "Vector indexing remains asynchronous.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        wait_for_events(&tier, 1).await;
        wait_for_indexed(&system, entry.id).await;

        assert!(system
            .admin_delete(entry.id)
            .await
            .expect("delete must succeed despite tier delete failure"));
        let events = wait_for_events(&tier, 2).await;
        assert_eq!(events[1], format!("delete:{}", entry.id));
        assert!(system.store.get_entry_by_id(entry.id).unwrap().is_none());
        // The failed point delete is kept for a retry with backoff.
        let key = entry.id.to_string();
        tokio::time::timeout(Duration::from_secs(2), async {
            while system.store.vector_delete_attempts(&key).unwrap() != 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the failed delete is recorded");
    }

    #[tokio::test]
    async fn default_trait_delete_methods_are_noops() {
        struct BareTier;
        #[async_trait]
        impl MemoryVectorTier for BareTier {
            async fn index(&self, _entry: &MemoryEntry) -> Result<(), MemoryError> {
                Ok(())
            }
            async fn search(
                &self,
                _query: &str,
                _namespaces: &[String],
                _limit: usize,
            ) -> Result<Vec<VectorMatch>, MemoryError> {
                Ok(Vec::new())
            }
        }
        let tier = BareTier;
        tier.delete_entry(Uuid::new_v4()).await.unwrap();
        tier.delete_namespace("user::bare").await.unwrap();
    }

    #[tokio::test]
    async fn admin_delete_and_clear_trigger_tier_deletes_best_effort() {
        let tier = Arc::new(RecordingVectorTier::new());
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let first = system
            .admin_create(
                "user::purge".to_owned(),
                "First purge candidate content.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        let second = system
            .admin_create(
                "user::purge".to_owned(),
                "Second purge candidate content.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        wait_for_events(&tier, 2).await;
        wait_for_indexed(&system, first.id).await;
        wait_for_indexed(&system, second.id).await;

        assert!(system.admin_delete(first.id).await.unwrap());
        assert!(!system.admin_delete(first.id).await.unwrap());
        assert_eq!(system.admin_clear("user::purge").await.unwrap(), 1);
        assert_eq!(
            system.store.get_entry_by_id(second.id).unwrap(),
            None,
            "second entry must be cleared with the namespace"
        );

        // Jobs run concurrently, so the two deletes may land in either order.
        let events = wait_for_events(&tier, 4).await;
        let mut deletes = events[2..].to_vec();
        deletes.sort();
        assert_eq!(
            deletes,
            vec![
                format!("delete:{}", first.id),
                "delete_namespace:user::purge".to_owned()
            ]
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(tier.events().len(), 4, "a missing id issues no second delete");
    }

    #[tokio::test]
    async fn request_vector_search_uses_the_sqlite_namespace_pair() {
        let tier = Arc::new(RecordingVectorTier::new());
        let system = MemorySystem::new_with_vector(
            vector_config(),
            None,
            None,
            Some(tier.clone() as Arc<dyn MemoryVectorTier>),
        )
        .await
        .unwrap();
        let identity = MemoryIdentity {
            virtual_key_id: Some("vk-filter".to_owned()),
            explicit_project: Some("filter-repo".to_owned()),
        };
        let mut outgoing = request("canary deploy steps");
        let result = system
            .process_request(
                &mut outgoing,
                "canary deploy steps",
                128_000,
                100,
                enabled_effective(),
                &identity,
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("a keyed request gets memory");
        let context_scope = result
            .namespace
            .context_scope
            .clone()
            .expect("an explicit project sets the context scope");
        assert_eq!(
            tier.searches(),
            vec![vec![result.namespace.user_scope.clone(), context_scope]]
        );
    }

    #[test]
    fn normalized_merge_uses_normalized_weight_sum() {
        let first = sample_entry();
        let mut second = sample_entry();
        second.id = Uuid::from_u128(2);
        second.content = "Second vector candidate".to_owned();
        // Both entries were last accessed `now`, so recency is 1.0 and the
        // factor is the importance (relevance_score 0.75, no context scope).
        let now = first.last_accessed_at;
        let merged = merge_retrieval_scores(
            vec![ScoredMemory {
                entry: first.clone(),
                final_score: 2.0,
                lexical_score: 1.0,
                vector_score: 0.0,
                estimated_tokens: 0,
            }],
            vec![(second.clone(), 0.5)],
            2.0,
            1.0,
            None,
            now,
        );
        assert_eq!(merged[0].entry.id, first.id);
        assert!((merged[0].final_score - (2.0 / 3.0) * 0.75).abs() < 1.0e-9);
        assert!((merged[1].final_score - (1.0 / 3.0) * 0.5 * 0.75).abs() < 1.0e-9);
        assert_eq!(merged[0].lexical_score, 1.0);
        assert_eq!(merged[1].vector_score, 0.5);
    }

    #[tokio::test]
    async fn vector_retrieval_failure_returns_fts_unchanged() {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
        let lexical = vec![ScoredMemory {
            entry: sample_entry(),
            final_score: 0.75,
            lexical_score: 1.0,
            vector_score: 0.0,
            estimated_tokens: 0,
        }];
        let namespace = ResolvedNamespace {
            user_scope: lexical[0].entry.namespace.clone(),
            context_scope: None,
        };
        let returned = retrieve_with_vector_fallback(
            store,
            &FailingVectorTier,
            &namespace,
            "query",
            lexical.clone(),
            0.4,
            0.6,
            std::time::Duration::from_secs(5),
        )
        .await;
        assert_eq!(returned, lexical);
    }

    #[tokio::test]
    async fn auto_extract_requires_adapter_when_enabled() {
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            auto_extract_enabled: true,
            auto_extract_provider: "provider".to_owned(),
            auto_extract_model: "model".to_owned(),
            ..MemoryConfig::default()
        };
        let error = match MemorySystem::new(config, None, None).await {
            Ok(_) => panic!("automatic extraction unexpectedly initialized without an adapter"),
            Err(error) => error,
        };
        assert!(error
            .to_string()
            .contains("requires a memory extraction provider"));
    }

    #[tokio::test]
    async fn reload_preserves_store_and_rejects_database_path_changes() {
        let mut config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        };
        let system = system(config.clone()).await;
        let stored = system
            .store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::reload".to_owned(),
                    content: "Persist across configuration reloads.".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();

        config.max_injection_tokens = 321;
        config.decay_schedule_hours = 2;
        system.reload(config.clone()).await.unwrap();
        assert_eq!(system.config.read().await.max_injection_tokens, 321);
        assert!(system.store.get_entry_by_id(stored.id).unwrap().is_some());

        config.database_path = "other-memory.db".to_owned();
        let error = system.reload(config).await.unwrap_err();
        assert!(error.to_string().contains("requires a gateway restart"));
        assert!(system.store.get_entry_by_id(stored.id).unwrap().is_some());
    }

    #[tokio::test]
    async fn decay_cycle_triggers_consolidation_when_enabled_and_not_when_disabled() {
        let provider = Arc::new(TestExtractionProvider {
            calls: AtomicUsize::new(0),
        });

        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            consolidation_enabled: true,
            consolidation_provider: "provider".to_owned(),
            consolidation_model: "model".to_owned(),
            ..MemoryConfig::default()
        };
        let system = MemorySystem::new_with_vector(config, None, Some(provider.clone()), None)
            .await
            .unwrap();
        seed_near_duplicates(&system);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);

        let scheduler = system.decay_scheduler.lock().unwrap();
        scheduler.run_once().await.unwrap();
        drop(scheduler);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(system.metrics.last_consolidation_pass().is_some());

        // Disabled (default): no provider call on decay completion.
        let disabled_provider = Arc::new(TestExtractionProvider {
            calls: AtomicUsize::new(0),
        });
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        };
        let disabled =
            MemorySystem::new_with_vector(config, None, Some(disabled_provider.clone()), None)
                .await
                .unwrap();
        seed_near_duplicates(&disabled);
        let scheduler = disabled.decay_scheduler.lock().unwrap();
        scheduler.run_once().await.unwrap();
        drop(scheduler);
        assert_eq!(disabled_provider.calls.load(Ordering::SeqCst), 0);
        assert!(disabled.metrics.last_consolidation_pass().is_none());
    }

    fn seed_near_duplicates(system: &MemorySystem) {
        for content in [
            "The deploy target is fly.io eu-west",
            "The deploy target is fly.io eu-west region",
        ] {
            system
                .store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::consolidation".to_owned(),
                        content: content.to_owned(),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap();
        }
    }

    #[tokio::test]
    async fn reload_applies_consolidation_settings_without_dropping_store() {
        let provider = Arc::new(TestExtractionProvider {
            calls: AtomicUsize::new(0),
        });
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        };
        let system =
            MemorySystem::new_with_vector(config.clone(), None, Some(provider.clone()), None)
                .await
                .unwrap();
        seed_near_duplicates(&system);
        let stored = system
            .store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::consolidation-reload".to_owned(),
                    content: "Survives consolidation hot reload.".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();

        let mut enabled = config.clone();
        enabled.consolidation_enabled = true;
        enabled.consolidation_provider = "provider".to_owned();
        enabled.consolidation_model = "model".to_owned();
        system.reload(enabled).await.unwrap();
        assert!(system.config.read().await.consolidation_enabled);

        let scheduler = system.decay_scheduler.lock().unwrap();
        scheduler.run_once().await.unwrap();
        drop(scheduler);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(system.store.get_entry_by_id(stored.id).unwrap().is_some());
    }

    #[tokio::test]
    async fn request_and_response_round_trip_injects_then_extracts() {
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        };
        let system = system(config).await;
        system
            .store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::roundtrip".to_owned(),
                    content: "Use alpha project stable Rust conventions.".to_owned(),
                    memory_type: MemoryType::Decision,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();

        let mut outgoing = request("alpha project Rust");
        let request_result = system
            .process_request(
                &mut outgoing,
                "alpha project Rust",
                128_000,
                100,
                EffectiveMemoryConfig {
                    enabled: true,
                    injection_strategy: InjectionStrategy::SystemPromptPrefix,
                    max_injection_tokens: 500,
                    show_feedback: true,
                },
                &key_identity("roundtrip"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("a virtual key resolves a namespace");
        assert_eq!(request_result.injection.memories_injected, 1);

        assert_eq!(
            request_result.generations,
            NamespaceGenerations {
                user: 0,
                context: None
            }
        );
        let response_result = system
            .process_response(
                &[ExtractionMessage::caller(
                    ExtractionRole::User,
                    "Remember this beta project uses SQLite.",
                )],
                0,
                "Acknowledged.",
                &request_result.namespace,
                request_result.generations,
                Some(Uuid::from_u128(99)),
            )
            .await
            .unwrap();
        assert_eq!(response_result.extraction.stored, 1);
        assert_eq!(response_result.automatic_extraction, EnqueueOutcome::Disabled);
        assert_eq!(system.store.namespace_count("user::roundtrip").unwrap(), 2);
    }

    /// Qdrant disabled: lexical-only retrieval injects strong matches in
    /// rank order within the token budget (a year-old strong match included),
    /// never an unrelated memory, and updates access metadata (off the async
    /// workers) only for the injected entries.
    #[tokio::test]
    async fn lexical_only_injection_ranks_old_strong_matches_within_the_budget() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        })
        .await;
        let now = Utc::now();
        let stored = |id: u128, days: i64, content: &str| {
            let mut entry = sample_entry();
            entry.id = Uuid::from_u128(id);
            entry.namespace = "user::budget".to_owned();
            entry.content = content.to_owned();
            entry.memory_type = MemoryType::Fact;
            entry.relevance_score = 1.0;
            entry.access_count = 0;
            entry.last_accessed_at = now - chrono::Duration::days(days);
            system.store.store_entry(entry, None).unwrap()
        };
        let year_old = stored(1, 365, "The billing service retries failed invoices hourly");
        let fresh = stored(2, 2, "Billing invoices are archived after ninety days");
        let unrelated = stored(3, 400, "Weekend hiking trail closes at sunset");
        for (id, content) in [
            (4, "Kitchen inventory counts happen weekly"),
            (5, "Office plants need water on Mondays"),
            (6, "Parking passes renew each spring"),
        ] {
            stored(id, 1, content);
        }
        // Query terms: billing, retry, failed, invoices. The year-old entry
        // matches three (one rare: "failed") and ranks first despite its age:
        // 0.875 × (0.5 + 0.5 / 37.5) ≈ 0.45 against the fresh entry's
        // ≈ 0.47 × 0.75 × 0.92 ≈ 0.32.
        let query = "how does billing retry failed invoices";
        let one_block = format_memories(&[ScoredMemory {
            entry: year_old.clone(),
            final_score: 1.0,
            lexical_score: 1.0,
            vector_score: 0.0,
            estimated_tokens: 0,
        }])
        .unwrap();
        let budget = TokenCounter::new().count_text("gpt-4o-mini", &one_block);
        let effective = |max_injection_tokens| EffectiveMemoryConfig {
            max_injection_tokens,
            ..enabled_effective()
        };

        let mut tight = request(query);
        let result = system
            .process_request(
                &mut tight,
                query,
                128_000,
                100,
                effective(budget),
                &key_identity("budget"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.injection.memories_injected, 1);
        assert!(result.injection.injection_tokens <= budget);
        assert_eq!(tight.messages[0].content, json!(one_block));
        assert_eq!(result.injected_block.as_deref(), Some(one_block.as_str()));
        assert_eq!(extract_injected_block(&tight), Some(one_block.clone()));
        let accessed = system.store.get_entry_by_id(year_old.id).unwrap().unwrap();
        assert_eq!(accessed.access_count, 1);
        assert!(accessed.last_accessed_at > year_old.last_accessed_at);
        let untouched = system.store.get_entry_by_id(fresh.id).unwrap().unwrap();
        assert_eq!(untouched.access_count, 0);
        assert_eq!(
            untouched.last_accessed_at.timestamp(),
            fresh.last_accessed_at.timestamp()
        );

        let mut roomy = request(query);
        let result = system
            .process_request(
                &mut roomy,
                query,
                128_000,
                100,
                effective(500),
                &key_identity("budget"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(result.injection.memories_injected, 2);
        let block = roomy.messages[0].content_as_text();
        let first = block.find(&year_old.content).expect("strong match injected");
        let second = block.find(&fresh.content).expect("second match injected");
        assert!(first < second, "{block}");
        assert!(!block.contains(&unrelated.content));
        assert_eq!(
            system
                .store
                .get_entry_by_id(unrelated.id)
                .unwrap()
                .unwrap()
                .access_count,
            0
        );
    }

    /// The request captures each scope's generation; a lifecycle change
    /// after that makes the turn's explicit write stale (F3.6).
    #[tokio::test]
    async fn request_generations_make_later_writes_stale_after_a_lifecycle_change() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        })
        .await;
        let doomed = system
            .admin_create(
                "user::gen".to_owned(),
                "Use alpha project stable Rust conventions.".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        let mut outgoing = request("alpha project Rust");
        let captured = system
            .process_request(
                &mut outgoing,
                "alpha project Rust",
                128_000,
                100,
                enabled_effective(),
                &key_identity("gen"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("namespace");
        assert_eq!(captured.generations.user, 0);

        // An admin delete lands while the request is in flight.
        assert!(system.admin_delete(doomed.id).await.unwrap());
        let counts = system
            .extract_explicit_response(
                &[ExtractionMessage::caller(
                    ExtractionRole::User,
                    "I prefer tabs for every Rust file.",
                )],
                0,
                &captured.namespace,
                captured.generations,
                None,
            )
            .await
            .unwrap();
        assert_eq!(counts.stored, 0);
        assert_eq!(counts.stale_skipped, 1);
        assert_eq!(system.store.namespace_count("user::gen").unwrap(), 0);

        // The next request captures the new generation and writes again.
        let mut next = request("alpha project Rust");
        let fresh = system
            .process_request(
                &mut next,
                "alpha project Rust",
                128_000,
                100,
                enabled_effective(),
                &key_identity("gen"),
                MemoryMode::Configured,
            )
            .await
            .unwrap()
            .expect("namespace");
        assert_eq!(fresh.generations.user, 1);
        let counts = system
            .extract_explicit_response(
                &[ExtractionMessage::caller(
                    ExtractionRole::User,
                    "I prefer tabs for every Rust file.",
                )],
                0,
                &fresh.namespace,
                fresh.generations,
                None,
            )
            .await
            .unwrap();
        assert_eq!(counts.stored, 1);
    }

    #[tokio::test]
    async fn configured_adapter_is_used_for_background_extraction() {
        let provider = Arc::new(TestExtractionProvider {
            calls: AtomicUsize::new(0),
        });
        let config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            auto_extract_enabled: true,
            auto_extract_provider: "provider".to_owned(),
            auto_extract_model: "model".to_owned(),
            auto_extract_min_turns: 2,
            ..MemoryConfig::default()
        };
        let system = MemorySystem::new(config, None, Some(provider.clone()))
            .await
            .unwrap();
        let result = system
            .process_response(
                &[ExtractionMessage::caller(ExtractionRole::User, "question")],
                0,
                "answer",
                &ResolvedNamespace::resolve(Some("adapter"), &ContextType::User),
                NamespaceGenerations::default(),
                None,
            )
            .await
            .unwrap();
        assert_eq!(result.automatic_extraction, EnqueueOutcome::Queued);
        system.extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(system
            .metrics
            .gather()
            .contains("obey_memory_extraction_jobs_total{outcome=\"completed\"} 1\n"));
    }

    /// Reload resizes the queue: the next jobs use the new capacity.
    #[tokio::test]
    async fn reload_resizes_the_extraction_queue() {
        let provider = Arc::new(PausableExtractionProvider::default());
        let mut config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            auto_extract_enabled: true,
            auto_extract_provider: "provider".to_owned(),
            auto_extract_model: "model".to_owned(),
            auto_extract_min_turns: 1,
            auto_extract_queue_capacity: 8,
            ..MemoryConfig::default()
        };
        let system = MemorySystem::new(config.clone(), None, Some(provider.clone()))
            .await
            .unwrap();
        let guard = provider.hold().await;
        let enqueue = |index: usize| {
            let system = &system;
            async move {
                system
                    .schedule_automatic_extraction(
                        &[ExtractionMessage::caller(
                            ExtractionRole::User,
                            format!("question number {index}"),
                        )],
                        0,
                        "answer",
                        &ResolvedNamespace::resolve(Some(&format!("caller{index}")), &ContextType::User),
                        NamespaceGenerations::default(),
                        None,
                    )
                    .await
            }
        };
        // One job runs (parked in the provider); the next 8 fill the queue.
        assert_eq!(enqueue(0).await, EnqueueOutcome::Queued);
        wait_for_calls(&provider, 1).await;
        for index in 1..=8 {
            assert_eq!(enqueue(index).await, EnqueueOutcome::Queued, "job {index}");
        }
        assert_eq!(enqueue(9).await, EnqueueOutcome::Full);

        config.auto_extract_queue_capacity = 2;
        system.reload(config).await.unwrap();
        // The 8 queued jobs still count against the new capacity of 2.
        assert_eq!(enqueue(10).await, EnqueueOutcome::Full);
        drop(guard);
        system.extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 9);
        assert_eq!(enqueue(11).await, EnqueueOutcome::Queued);
        system.extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 10);
        let metrics = system.metrics.gather();
        assert!(metrics.contains("obey_memory_extraction_jobs_total{outcome=\"queue_full\"} 2\n"), "{metrics}");
        assert!(metrics.contains("obey_memory_extraction_queue_depth 0\n"), "{metrics}");
    }

    /// Hot reload swaps the per-namespace minimum interval without a
    /// restart: a positive interval throttles the next job of a namespace,
    /// and reloading back to 0 lets the following job queue again.
    #[tokio::test]
    async fn reload_applies_the_auto_extract_minimum_interval_without_restart() {
        let provider = Arc::new(TestExtractionProvider {
            calls: AtomicUsize::new(0),
        });
        let mut config = MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            auto_extract_enabled: true,
            auto_extract_provider: "provider".to_owned(),
            auto_extract_model: "model".to_owned(),
            auto_extract_min_turns: 1,
            ..MemoryConfig::default()
        };
        let system = MemorySystem::new(config.clone(), None, Some(provider.clone()))
            .await
            .unwrap();
        let enqueue = |content: String| {
            let system = &system;
            async move {
                system
                    .schedule_automatic_extraction(
                        &[ExtractionMessage::caller(
                            ExtractionRole::User,
                            content.as_str(),
                        )],
                        0,
                        "answer",
                        &ResolvedNamespace::resolve(Some("interval"), &ContextType::User),
                        NamespaceGenerations::default(),
                        None,
                    )
                    .await
            }
        };
        let enqueue_as = |caller: &'static str, content: String| {
            let system = &system;
            async move {
                system
                    .schedule_automatic_extraction(
                        &[ExtractionMessage::caller(
                            ExtractionRole::User,
                            content.as_str(),
                        )],
                        0,
                        "answer",
                        &ResolvedNamespace::resolve(Some(caller), &ContextType::User),
                        NamespaceGenerations::default(),
                        None,
                    )
                    .await
            }
        };

        // Interval 0 (default): consecutive jobs of a namespace are accepted.
        assert_eq!(
            enqueue("first question".to_owned()).await,
            EnqueueOutcome::Queued
        );
        system.extractor.wait_for_idle().await;

        // The throttle stamp survives a reload, so a namespace that already
        // ran a job starts throttled; a fresh namespace accepts one job.
        config.auto_extract_min_interval_seconds = 3600;
        system.reload(config.clone()).await.unwrap();
        assert_eq!(
            enqueue("second question".to_owned()).await,
            EnqueueOutcome::Throttled,
            "the reload applies the interval to the already-stamped namespace"
        );
        assert_eq!(
            enqueue_as("interval-fresh", "third question".to_owned()).await,
            EnqueueOutcome::Queued
        );
        assert_eq!(
            enqueue_as("interval-fresh", "fourth question".to_owned()).await,
            EnqueueOutcome::Throttled,
            "a second job of the same namespace within the interval is dropped"
        );
        let metrics = system.metrics.gather();
        assert!(metrics
            .contains("obey_memory_extraction_jobs_total{outcome=\"throttled\"} 2\n"), "{metrics}");
        system.extractor.wait_for_idle().await;

        config.auto_extract_min_interval_seconds = 0;
        system.reload(config).await.unwrap();
        assert_eq!(
            enqueue("fifth question".to_owned()).await,
            EnqueueOutcome::Queued,
            "reloading back to 0 clears the throttle"
        );
        system.extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 3);
    }

    fn sample_entry() -> MemoryEntry {
        let created_at = DateTime::<Utc>::from_timestamp(1_700_000_000, 0)
            .expect("sample timestamp must be valid");
        let last_accessed_at = DateTime::<Utc>::from_timestamp(1_700_000_100, 0)
            .expect("sample timestamp must be valid");

        MemoryEntry {
            id: Uuid::from_u128(1),
            namespace: "user::default::project::0123456789abcdef".to_string(),
            content: "Use repository serde conventions.".to_string(),
            memory_type: MemoryType::Decision,
            relevance_score: 0.75,
            created_at,
            last_accessed_at,
            access_count: 3,
            source_request_id: Some(Uuid::from_u128(2)),
            updated_at: None,
            superseded_by: None,
        }
    }

    #[test]
    fn feedback_suffix_formats_activity_and_sensitive_rejections() {
        // All zeros → always None regardless of thread position
        assert_eq!(format_feedback_suffix(0, 0, 0, true), None);
        assert_eq!(format_feedback_suffix(0, 0, 0, false), None);

        // Storage occurred → shown regardless of thread position
        assert_eq!(
            format_feedback_suffix(2, 1, 0, true).as_deref(),
            Some("\n\n---\n📝 2 memories injected | 1 memories stored")
        );
        assert_eq!(
            format_feedback_suffix(2, 1, 0, false).as_deref(),
            Some("\n\n---\n📝 2 memories injected | 1 memories stored")
        );

        // Sensitive rejection → shown regardless of thread position
        assert_eq!(
            format_feedback_suffix(0, 0, 1, true).as_deref(),
            Some(
                "\n\n---\n📝 0 memories injected | 0 memories stored (1 rejected: sensitive content)"
            )
        );
        assert_eq!(
            format_feedback_suffix(0, 0, 1, false).as_deref(),
            Some(
                "\n\n---\n📝 0 memories injected | 0 memories stored (1 rejected: sensitive content)"
            )
        );

        // Injection only at thread start → shown
        assert_eq!(
            format_feedback_suffix(14, 0, 0, true).as_deref(),
            Some("\n\n---\n📝 14 memories injected | 0 memories stored")
        );

        // Injection only mid-conversation → suppressed
        assert_eq!(format_feedback_suffix(14, 0, 0, false), None);
    }

    #[test]
    fn memory_type_serde_uses_snake_case() {
        let cases = [
            (MemoryType::Preference, "\"preference\""),
            (MemoryType::Fact, "\"fact\""),
            (MemoryType::Context, "\"context\""),
            (MemoryType::Decision, "\"decision\""),
        ];

        for (memory_type, serialized) in cases {
            assert_eq!(serde_json::to_string(&memory_type).unwrap(), serialized);
            assert_eq!(
                serde_json::from_str::<MemoryType>(serialized).unwrap(),
                memory_type
            );
        }
    }

    #[test]
    fn injection_strategy_serde_uses_snake_case() {
        let cases = [
            (
                InjectionStrategy::SystemPromptPrefix,
                "\"system_prompt_prefix\"",
            ),
            (InjectionStrategy::SyntheticMessage, "\"synthetic_message\""),
        ];

        for (strategy, serialized) in cases {
            assert_eq!(serde_json::to_string(&strategy).unwrap(), serialized);
            assert_eq!(
                serde_json::from_str::<InjectionStrategy>(serialized).unwrap(),
                strategy
            );
        }
    }

    #[test]
    fn core_structs_preserve_field_semantics() {
        let entry = sample_entry();
        let scored = ScoredMemory {
            entry: entry.clone(),
            final_score: 1.125,
            lexical_score: 0.75,
            vector_score: 0.5,
            estimated_tokens: 12,
        };
        let namespace = ResolvedNamespace {
            user_scope: "user::default".to_string(),
            context_scope: Some(entry.namespace.clone()),
        };
        let result = InjectionResult {
            memories_injected: 1,
            injection_tokens: scored.estimated_tokens,
            memories_stored: 2,
            sensitive_rejected: 3,
        };

        assert_eq!(scored.entry, entry);
        assert_eq!(scored.final_score, 1.125);
        assert_eq!(namespace.user_scope, "user::default");
        assert_eq!(
            namespace.context_scope.as_deref(),
            Some(scored.entry.namespace.as_str())
        );
        assert_eq!(result.memories_injected, 1);
        assert_eq!(result.injection_tokens, 12);
        assert_eq!(result.memories_stored, 2);
        assert_eq!(result.sensitive_rejected, 3);
        assert_eq!(
            ContextType::Project("0123456789abcdef".into()),
            ContextType::Project("0123456789abcdef".into())
        );
        assert_ne!(
            ContextType::Agent("0123456789abcdef".into()),
            ContextType::User
        );
    }

    #[test]
    fn memory_entry_serde_round_trip_preserves_fields() {
        let entry = sample_entry();
        let serialized = serde_json::to_string(&entry).unwrap();
        let deserialized: MemoryEntry = serde_json::from_str(&serialized).unwrap();

        assert_eq!(deserialized, entry);
    }

    #[test]
    fn content_errors_report_character_limits_without_content() {
        let too_long = MemoryError::ContentTooLong {
            length: 4_097,
            max: 4_096,
        };
        let too_short = MemoryError::ContentTooShort { length: 4, min: 5 };

        assert_eq!(
            too_long.to_string(),
            "memory content is too long: 4097 characters (maximum 4096)"
        );
        assert_eq!(
            too_short.to_string(),
            "memory content is too short: 4 characters (minimum 5)"
        );
    }

    #[test]
    fn rusqlite_errors_convert_to_store_errors() {
        let error: MemoryError = rusqlite::Error::InvalidQuery.into();

        assert!(matches!(
            error,
            MemoryError::Store(rusqlite::Error::InvalidQuery)
        ));
    }

    #[test]
    fn updated_at_serializes_as_rfc3339_and_accepts_integer_input() {
        let mut entry = sample_entry();
        let edited_at = DateTime::<Utc>::from_timestamp(1_700_000_500, 0).unwrap();
        entry.updated_at = Some(edited_at);
        let value = serde_json::to_value(&entry).unwrap();
        assert_eq!(value["updated_at"], "2023-11-14T22:21:40Z");
        assert_eq!(value["created_at"], "2023-11-14T22:13:20Z", "same format as siblings");
        assert_eq!(serde_json::from_value::<MemoryEntry>(value.clone()).unwrap(), entry);

        let mut integer_input = value.clone();
        integer_input["updated_at"] = json!(1_700_000_500_i64);
        assert_eq!(
            serde_json::from_value::<MemoryEntry>(integer_input).unwrap().updated_at,
            Some(edited_at)
        );
        let mut offset_input = value.clone();
        offset_input["updated_at"] = json!("2023-11-15T00:21:40+02:00");
        assert_eq!(
            serde_json::from_value::<MemoryEntry>(offset_input).unwrap().updated_at,
            Some(edited_at)
        );
        let mut null_input = value.clone();
        null_input["updated_at"] = serde_json::Value::Null;
        assert_eq!(
            serde_json::from_value::<MemoryEntry>(null_input).unwrap().updated_at,
            None
        );
        for invalid in [json!("not a timestamp"), json!(true), json!(i64::MAX)] {
            let mut invalid_input = value.clone();
            invalid_input["updated_at"] = invalid;
            assert!(serde_json::from_value::<MemoryEntry>(invalid_input).is_err());
        }

        let never_edited = serde_json::to_value(sample_entry()).unwrap();
        assert!(never_edited.get("updated_at").is_none(), "None is omitted");
        let mut absent = never_edited.clone();
        absent.as_object_mut().unwrap().remove("updated_at");
        assert_eq!(
            serde_json::from_value::<MemoryEntry>(absent).unwrap().updated_at,
            None
        );
    }

    #[tokio::test]
    async fn admin_create_applies_the_shared_content_rules() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..Default::default()
        })
        .await;
        for (content, message) in [
            ("Hello", "content must be at least 3 words"),
            ("two words", "content must be at least 3 words"),
            ("tiny", "content must be at least 5 characters"),
        ] {
            match system
                .admin_create("user::create".to_owned(), content.to_owned(), MemoryType::Fact)
                .await
            {
                Err(AdminCreateError::InvalidContent(actual)) => assert_eq!(actual, message),
                other => panic!("{content:?} must be rejected, got {other:?}"),
            }
        }
        let too_long = format!("{} b c", "a".repeat(4_094));
        assert!(matches!(
            system
                .admin_create("user::create".to_owned(), too_long, MemoryType::Fact)
                .await,
            Err(AdminCreateError::InvalidContent(message))
                if message == "content must be at most 4096 characters"
        ));
        assert_eq!(system.store.namespace_count("user::create").unwrap(), 0);
        assert!(system
            .admin_create("user::create".to_owned(), "three whole words".to_owned(), MemoryType::Fact)
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn admin_create_reports_capacity_evictions() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            max_memories_per_namespace: 1,
            ..Default::default()
        })
        .await;
        let (first, evicted) = system
            .admin_create_with_evictions(
                "user::evict".to_owned(),
                "first capacity bound entry".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        assert!(evicted.is_empty());
        // Lower the survivor's score so the new entry outranks it.
        system
            .store
            .connection()
            .unwrap()
            .execute(
                "UPDATE memories SET relevance_score = 0.1 WHERE id = ?1",
                [first.id.to_string()],
            )
            .unwrap();
        let (second, evicted) = system
            .admin_create_with_evictions(
                "user::evict".to_owned(),
                "second capacity bound entry".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        assert_eq!(
            evicted,
            vec![EvictedEntry {
                id: first.id,
                namespace: "user::evict".to_owned()
            }]
        );
        assert!(system.store.get_entry_by_id(second.id).unwrap().is_some());
        assert_eq!(system.store.namespace_count("user::evict").unwrap(), 1);
    }

    struct RecordingPublisher(Mutex<Vec<(String, u64)>>);

    impl EvictionEventPublisher for RecordingPublisher {
        fn publish_eviction(&self, namespace: &str, count: u64) {
            self.0.lock().unwrap().push((namespace.to_owned(), count));
        }
    }

    /// Capacity evictions caused by extraction writes reach the dashboard
    /// publisher like admin-create and decay evictions.
    #[tokio::test]
    async fn extraction_capacity_evictions_reach_the_eviction_publisher() {
        let system = system(MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            max_memories_per_namespace: 1,
            ..Default::default()
        })
        .await;
        let publisher = Arc::new(RecordingPublisher(Mutex::new(Vec::new())));
        system.set_eviction_publisher(publisher.clone()).unwrap();
        let namespace = ResolvedNamespace {
            user_scope: "user::evict".to_owned(),
            context_scope: None,
        };
        for text in [
            "Remember this the first capacity fact.",
            "Remember this the second capacity fact.",
        ] {
            let counts = system
                .extract_explicit_response(
                    &[ExtractionMessage::caller(ExtractionRole::User, text)],
                    0,
                    &namespace,
                    NamespaceGenerations::default(),
                    None,
                )
                .await
                .unwrap();
            assert_eq!(counts.stored, 1);
        }
        assert_eq!(
            *publisher.0.lock().unwrap(),
            vec![("user::evict".to_owned(), 1)]
        );
        assert_eq!(system.store.namespace_count("user::evict").unwrap(), 1);
    }
}
