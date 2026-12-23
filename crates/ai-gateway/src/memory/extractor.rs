//! Explicit and provider-assisted extraction for persistent memories.
//!
//! This module deliberately has no router dependency. Callers translate their
//! request messages into [`ExtractionMessage`] values and invoke explicit
//! extraction only after the response has been delivered. Automatic extraction
//! uses an injected provider trait rather than recursively calling the public
//! HTTP API.

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use regex::Regex;
use sha2::{Digest, Sha256};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use uuid::Uuid;

use crate::compression::protection::{ProtectedRange, ProtectionScanner};

use super::config::ConsolidationRoute;
use super::metrics::{ExtractionJobOutcome, MemoryMetrics, StoreMethod};
use super::sensitive::{SensitiveContentScanner, SensitiveScanOptions};
use super::store::{EvictedEntry, MemoryStore, NewMemoryEntry, StoreOptions, StoreOutcome};
use super::validation::{
    validate_memory_content, MemoryContentError, MAX_MEMORY_CHARS, MIN_MEMORY_CHARS,
};
use super::{
    spawn_store_task, MemoryEntry, MemoryError, MemoryType, NamespaceGenerations,
    ResolvedNamespace,
};

pub const MEMORY_EXTRACTION_INTERNAL_TAG: &str = "memory_extraction";

/// Default bound of the automatic extraction queue (`auto_extract_queue_capacity`).
pub const DEFAULT_EXTRACTION_QUEUE_CAPACITY: usize = 64;

/// Queued (not yet started) automatic extraction jobs allowed per caller
/// (`ResolvedNamespace::user_scope`), so one caller cannot fill the queue.
pub const MAX_QUEUED_JOBS_PER_NAMESPACE: usize = 4;

/// Longest prior assistant message sent to the provider as context.
pub const EXTRACTION_CONTEXT_MAX_CHARS: usize = 2_000;

/// Marks the prior assistant message the provider may read but must not
/// extract from.
pub const EXTRACTION_CONTEXT_PREFIX: &str = "[Context only — do not extract]";

/// Hard cap of the per-namespace throttle map; when inserting a new key
/// would exceed it, the entry with the oldest stamp is evicted first.
pub const MAX_THROTTLE_ENTRIES: usize = 1_024;

/// Prune the throttle map of entries not accepted for this long.
pub const THROTTLE_STALE_AFTER: Duration = Duration::from_secs(24 * 60 * 60);

/// At most one prune sweep per this many accepted enqueues (amortized).
const THROTTLE_PRUNE_INTERVAL: u64 = 64;

/// Patterns that indicate image or binary content which must never be
/// persisted as text memories. These match both raw image data URIs and
/// JSON-encoded image part shapes that clients send.
const IMAGE_DATA_PATTERNS: &[&str] = &[
	"data:image/",
	"\"type\":\"image_url\"",
	"\"type\":\"input_image\"",
	"\"type\":\"image\"",
	"[{\"type\":\"image",
	"image_url\":{\"url\":",
];

static TRIGGER_RE: LazyLock<Regex> = LazyLock::new(|| {
	Regex::new(
		r"(?i)\b(my preference is|remember this|always use|never use|save this|i prefer)\b",
	)
	.expect("memory trigger regex must compile")
});

static DECISION_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(we decided|the approach is|going with|let(?:'|’)s use|the plan is)\b")
        .expect("compression decision regex must compile")
});

static PREFERENCE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b(i prefer|my preference is|always use|never use)\b")
        .expect("compression preference regex must compile")
});

static BARE_UNIX_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[\s(\[{'"`])(?P<path>(?:\.{0,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+)"#)
        .expect("bare Unix path regex must compile")
});

const MAX_COMPRESSION_CANDIDATES: usize = 10;

/// Message roles understood by extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionRole {
    User,
    Assistant,
    Other,
}

/// Origin distinguishes caller conversation from gateway-injected wrappers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtractionMessageOrigin {
    Caller,
    Injected,
}

/// Router-independent conversation message used by both extraction paths.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractionMessage {
    pub role: ExtractionRole,
    pub content: String,
    pub origin: ExtractionMessageOrigin,
}

impl ExtractionMessage {
    pub fn caller(role: ExtractionRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            origin: ExtractionMessageOrigin::Caller,
        }
    }

    pub fn injected(role: ExtractionRole, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            origin: ExtractionMessageOrigin::Injected,
        }
    }
}

/// Per-call storage controls resolved by the parent orchestration layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractionPolicy {
    pub allow_sensitive_storage: bool,
    pub max_memories_per_namespace: usize,
}

impl Default for ExtractionPolicy {
    fn default() -> Self {
        Self {
            allow_sensitive_storage: false,
            max_memories_per_namespace: 1_000,
        }
    }
}

/// Observable result shared by explicit and automatic extraction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExtractionCounts {
    pub stored: u32,
    pub rejected: u32,
    pub sensitive_rejected: u32,
    pub duplicates_skipped: u32,
    /// Candidates whose required PII inspection failed (`fail_closed`); the
    /// rest of that batch was skipped without writing.
    pub inspection_failures: u32,
    /// Candidates skipped because their target namespace had a lifecycle
    /// change (delete, edit, merge, supersede, clear) after the request
    /// captured its generation.
    pub stale_skipped: u32,
}

/// One structured memory returned by an internal extraction provider.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructuredMemoryCandidate {
    pub content: String,
    pub memory_type: MemoryType,
}

/// Parent-supplied message state on either side of one compression pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionMessageSnapshot<'a> {
    pub message_id: &'a str,
    pub content: &'a str,
    pub tokens: u32,
}

/// Parent-supplied accounting for a message removed or reduced by compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionRemovalReport<'a> {
    pub message_id: &'a str,
    pub tokens_before: u32,
    pub tokens_after: u32,
}

/// Borrowed input to the lock-free compression heuristic.
#[derive(Debug, Clone, Copy)]
pub struct CompressionExtractionInput<'a> {
    pub before: &'a [CompressionMessageSnapshot<'a>],
    pub after: &'a [CompressionMessageSnapshot<'a>],
    pub removals: &'a [CompressionRemovalReport<'a>],
}

/// Provider call payload. The tag and bypass bit must be preserved by adapters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryExtractionProviderRequest {
    /// Provider name. Empty means "route `model` through normal model-group
    /// resolution" (the direct adapter answers class `provider_not_found`).
    pub provider: String,
    pub model: String,
    pub messages: Vec<ExtractionMessage>,
    pub internal_tag: &'static str,
    pub bypass_memory: bool,
}

/// Sanitized provider failure. Adapters must not include conversation content.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct MemoryExtractionProviderError {
    pub message: String,
    /// Content-free failure class (e.g. `network_error`, `upstream_http_502`).
    pub error_class: Option<String>,
    /// Trace id of the gateway request that carried the call, when known.
    pub trace_id: Option<String>,
}

impl MemoryExtractionProviderError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            error_class: None,
            trace_id: None,
        }
    }

    pub fn with_error_class(mut self, class: impl Into<String>) -> Self {
        self.error_class = Some(class.into());
        self
    }

    pub fn with_trace_id(mut self, trace_id: impl Into<String>) -> Self {
        self.trace_id = Some(trace_id.into());
        self
    }
}

/// Internal, mockable provider boundary for structured fact extraction.
#[async_trait]
pub trait MemoryExtractionProvider: Send + Sync {
    async fn extract(
        &self,
        request: MemoryExtractionProviderRequest,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError>;

    /// When true the consolidation pass applies no outer timeout because the
    /// provider bounds each call by the gateway request deadline itself.
    fn enforces_own_deadline(&self) -> bool {
        false
    }
}

/// Index of the first message of the current turn: the message after the
/// last assistant message, or `0` when the conversation has none.
///
/// Only caller messages at or after this index are extraction candidates
/// (TASK §3.5): history was eligible on the turn it was submitted, under the
/// memory mode of that turn.
pub fn new_turn_start(messages: &[ExtractionMessage]) -> usize {
    messages
        .iter()
        .rposition(|message| message.role == ExtractionRole::Assistant)
        .map_or(0, |index| index + 1)
}

/// Caller user and assistant messages of the whole conversation, the
/// count `auto_extract_min_turns` is compared against (plus one for the
/// response).
pub fn conversation_turns(messages: &[ExtractionMessage]) -> u32 {
    let turns = messages
        .iter()
        .filter(|message| {
            matches!(message.role, ExtractionRole::User | ExtractionRole::Assistant)
                && message.origin == ExtractionMessageOrigin::Caller
        })
        .count();
    u32::try_from(turns).unwrap_or(u32::MAX)
}

/// Caller user messages of the current turn.
pub fn new_user_messages(
    messages: &[ExtractionMessage],
    new_turn_start: usize,
) -> Vec<ExtractionMessage> {
    messages
        .iter()
        .skip(new_turn_start)
        .filter(|message| {
            message.role == ExtractionRole::User
                && message.origin == ExtractionMessageOrigin::Caller
        })
        .cloned()
        .collect()
}

/// The assistant message just before the current turn, marked context only
/// and cut to its last [`EXTRACTION_CONTEXT_MAX_CHARS`] characters (the end
/// of that message is what the new user message answers). `None` when the
/// turn has no preceding assistant text.
pub fn extraction_context(
    messages: &[ExtractionMessage],
    new_turn_start: usize,
) -> Option<ExtractionMessage> {
    let previous = messages.get(new_turn_start.checked_sub(1)?)?;
    if previous.role != ExtractionRole::Assistant {
        return None;
    }
    let text = previous.content.trim();
    if text.is_empty() {
        return None;
    }
    let length = text.chars().count();
    let text = if length > EXTRACTION_CONTEXT_MAX_CHARS {
        let tail = text
            .chars()
            .skip(length - EXTRACTION_CONTEXT_MAX_CHARS)
            .collect::<String>();
        format!("…{tail}")
    } else {
        text.to_owned()
    };
    Some(ExtractionMessage::injected(
        ExtractionRole::Assistant,
        format!("{EXTRACTION_CONTEXT_PREFIX}\n{text}"),
    ))
}

/// Owned input for one automatic extraction job: only the turn that was
/// just answered, never the whole conversation.
#[derive(Debug, Clone)]
pub struct AsyncExtractionRequest {
    /// Pinned `provider:model` or a model group.
    pub route: ConsolidationRoute,
    pub minimum_turns: u32,
    /// Caller user and assistant messages of the full conversation plus one
    /// for the response (`auto_extract_min_turns` semantics).
    pub total_turns: u32,
    /// Per-namespace minimum time between accepted extraction jobs; zero
    /// disables throttling.
    pub min_interval: Duration,
    /// Prior assistant message, origin `Injected`, for interpretation only.
    pub context: Option<ExtractionMessage>,
    /// Caller user messages of the current turn.
    pub new_messages: Vec<ExtractionMessage>,
    /// The assistant reply delivered for this turn.
    pub response: String,
    pub namespace: ResolvedNamespace,
    /// Generations captured when the request started; a write whose target
    /// namespace changed since then is skipped.
    pub generations: NamespaceGenerations,
    pub source_request_id: Option<Uuid>,
    pub policy: ExtractionPolicy,
}

impl AsyncExtractionRequest {
    /// Messages sent to the provider: context, new user messages, response.
    pub fn provider_messages(&self) -> Vec<ExtractionMessage> {
        self.context
            .iter()
            .cloned()
            .chain(self.new_messages.iter().cloned())
            .chain(std::iter::once(ExtractionMessage::caller(
                ExtractionRole::Assistant,
                self.response.clone(),
            )))
            .collect()
    }

    /// Dedupe key: SHA-256 of the namespace, the new messages and the response.
    fn dedupe_key(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        let mut field = |bytes: &[u8]| {
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        };
        field(self.namespace.user_scope.as_bytes());
        field(
            self.namespace
                .context_scope
                .as_deref()
                .unwrap_or_default()
                .as_bytes(),
        );
        for message in &self.new_messages {
            field(message.content.as_bytes());
        }
        field(self.response.as_bytes());
        hasher.finalize().into()
    }
}

/// Result of [`MemoryExtractor::try_enqueue`]. Only `Queued` runs a job;
/// nothing is retried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnqueueOutcome {
    Queued,
    /// The same namespace, new messages and response are already queued or running.
    Duplicate,
    /// The caller already has [`MAX_QUEUED_JOBS_PER_NAMESPACE`] jobs waiting.
    NamespaceLimit,
    /// `auto_extract_queue_capacity` jobs are waiting.
    Full,
    /// The caller namespace accepted a job less than `min_interval` ago.
    Throttled,
    /// Memory or automatic extraction is off, or no runtime is available.
    Disabled,
    /// The conversation is shorter than `auto_extract_min_turns`.
    InsufficientTurns,
}

/// Terminal state of one dequeued job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JobOutcome {
    Completed,
    Stale,
    ProviderFailed,
    TimedOut,
}

impl JobOutcome {
    fn metric(self) -> ExtractionJobOutcome {
        match self {
            Self::Completed => ExtractionJobOutcome::Completed,
            Self::Stale => ExtractionJobOutcome::Stale,
            Self::ProviderFailed => ExtractionJobOutcome::ProviderFailed,
            Self::TimedOut => ExtractionJobOutcome::TimedOut,
        }
    }
}

type StoredEntryCallback = Arc<dyn Fn(MemoryEntry) + Send + Sync>;
type EvictedEntriesCallback = Arc<dyn Fn(&[EvictedEntry]) + Send + Sync>;

/// Everything a write or a queue worker needs; cloned into workers.
#[derive(Clone)]
struct ExtractionContext {
    store: Arc<MemoryStore>,
    sensitive_scanner: Arc<SensitiveContentScanner>,
    provider: Arc<dyn MemoryExtractionProvider>,
    /// Shared so config hot-reload can retune the provider timeout without
    /// rebuilding the extractor (and dropping its callbacks).
    provider_timeout: Arc<std::sync::RwLock<Duration>>,
    metrics: Arc<MemoryMetrics>,
    stored_entry_callback: Option<StoredEntryCallback>,
    evicted_entries_callback: Option<EvictedEntriesCallback>,
}

/// Extracts and persists explicit or provider-produced memory candidates.
pub struct MemoryExtractor {
    context: Arc<ExtractionContext>,
    queue: ExtractionQueue,
}

impl MemoryExtractor {
    pub fn new(
        store: Arc<MemoryStore>,
        sensitive_scanner: Arc<SensitiveContentScanner>,
        provider: Arc<dyn MemoryExtractionProvider>,
        maximum_concurrent_provider_calls: usize,
        provider_timeout: Duration,
    ) -> Result<Self, MemoryError> {
        Self::with_metrics(
            store,
            sensitive_scanner,
            provider,
            maximum_concurrent_provider_calls,
            provider_timeout,
            Arc::new(MemoryMetrics::new()),
        )
    }

    /// `maximum_concurrent_provider_calls` is the worker count of the
    /// automatic extraction queue; the queue holds
    /// [`DEFAULT_EXTRACTION_QUEUE_CAPACITY`] jobs until
    /// [`Self::configure_queue`] changes it.
    pub(crate) fn with_metrics(
        store: Arc<MemoryStore>,
        sensitive_scanner: Arc<SensitiveContentScanner>,
        provider: Arc<dyn MemoryExtractionProvider>,
        maximum_concurrent_provider_calls: usize,
        provider_timeout: Duration,
        metrics: Arc<MemoryMetrics>,
    ) -> Result<Self, MemoryError> {
        if maximum_concurrent_provider_calls == 0 {
            return Err(MemoryError::Config(
                "maximum concurrent memory extraction calls must be at least 1".to_owned(),
            ));
        }
        if provider_timeout.is_zero() {
            return Err(MemoryError::Config(
                "memory extraction provider timeout must be greater than zero".to_owned(),
            ));
        }
        Ok(Self {
            queue: ExtractionQueue::new(
                DEFAULT_EXTRACTION_QUEUE_CAPACITY,
                maximum_concurrent_provider_calls,
                metrics.clone(),
            ),
            context: Arc::new(ExtractionContext {
                store,
                sensitive_scanner,
                provider,
                provider_timeout: Arc::new(std::sync::RwLock::new(provider_timeout)),
                metrics,
                stored_entry_callback: None,
                evicted_entries_callback: None,
            }),
        })
    }

    /// Retune the per-call provider timeout, e.g. on config hot-reload.
    ///
    /// Returns the previous value. A job reads the timeout when a worker
    /// starts it. Zero durations are ignored because construction-time
    /// validation excludes them.
    pub(crate) fn set_provider_timeout(&self, provider_timeout: Duration) -> Duration {
        let mut guard = self
            .context
            .provider_timeout
            .write()
            .expect("memory extraction timeout lock poisoned");
        let previous = *guard;
        if !provider_timeout.is_zero() {
            *guard = provider_timeout;
        }
        previous
    }

    /// Resize the automatic extraction queue (capacity and worker count,
    /// both at least 1). A change closes the current channel: its workers
    /// finish the jobs already queued and exit, and the next job starts a
    /// new channel and workers with the new settings.
    pub(crate) fn configure_queue(&self, capacity: usize, max_concurrent: usize) {
        self.queue.configure(capacity.max(1), max_concurrent.max(1));
    }

    pub(crate) fn with_stored_entry_callback(mut self, callback: StoredEntryCallback) -> Self {
        Arc::make_mut(&mut self.context).stored_entry_callback = Some(callback);
        self
    }

    /// Receives the entries a write evicted for namespace capacity.
    pub(crate) fn with_evicted_entries_callback(
        mut self,
        callback: EvictedEntriesCallback,
    ) -> Self {
        Arc::make_mut(&mut self.context).evicted_entries_callback = Some(callback);
        self
    }

    /// Scan caller-authored user messages of the current turn (index
    /// `new_turn_start` and later) for all defined explicit triggers.
    ///
    /// Sensitive scanning completes before each write; every write is one
    /// checked insert on the blocking pool (duplicate and generation checks
    /// in its transaction).
    pub async fn extract_explicit(
        &self,
        messages: &[ExtractionMessage],
        new_turn_start: usize,
        namespace: &ResolvedNamespace,
        generations: NamespaceGenerations,
        source_request_id: Option<Uuid>,
        policy: ExtractionPolicy,
    ) -> Result<ExtractionCounts, MemoryError> {
        let candidates = new_user_messages(messages, new_turn_start)
            .iter()
            .flat_map(|message| explicit_candidates(&message.content))
            .collect::<Vec<_>>();

        store_candidates(
            &self.context,
            candidates,
            &WriteTarget {
                namespace,
                generations,
                source_request_id,
                policy,
            },
            StoreMethod::Explicit,
        )
        .await
    }

    /// Extract candidates from messages removed or reduced by more than 50%.
    ///
    /// This method performs no database or async work and is safe to call while the
    /// parent compression hook holds its own locks. The returned candidates must be
    /// persisted only after those locks are released.
    pub fn compression_candidates(
        &self,
        input: CompressionExtractionInput<'_>,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryError> {
        let scanner = ProtectionScanner::new()
            .map_err(|error| MemoryError::Extraction(format!("protection scanner: {error}")))?;
        Ok(compression_candidates_with_scanner(input, &scanner))
    }

    /// Persist previously collected compression candidates after lock release.
    pub async fn persist_compression_candidates(
        &self,
        candidates: Vec<StructuredMemoryCandidate>,
        namespace: &ResolvedNamespace,
        generations: NamespaceGenerations,
        source_request_id: Option<Uuid>,
        policy: ExtractionPolicy,
    ) -> Result<ExtractionCounts, MemoryError> {
        store_candidates(
            &self.context,
            candidates,
            &WriteTarget {
                namespace,
                generations,
                source_request_id,
                policy,
            },
            StoreMethod::Heuristic,
        )
        .await
    }

    /// Queue an automatic extraction job without waiting. Call only after
    /// the response was delivered. Every outcome except `Disabled` and
    /// `InsufficientTurns` is counted in `obey_memory_extraction_jobs_total`;
    /// a failed job is not retried.
    pub fn try_enqueue(&self, job: AsyncExtractionRequest) -> EnqueueOutcome {
        if job.total_turns < job.minimum_turns {
            return EnqueueOutcome::InsufficientTurns;
        }
        self.queue.try_enqueue(job, &self.context)
    }

    /// Wait until no job is queued or running (tests only).
    #[cfg(test)]
    pub(crate) async fn wait_for_idle(&self) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !self.queue.is_idle() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("memory extraction queue never became idle");
    }
}

/// Bounded automatic extraction queue: one tokio mpsc channel and a fixed
/// worker pool, started on the first job. Duplicate jobs and a full caller
/// share are rejected before the channel; nothing waits for room.
struct ExtractionQueue {
    shared: Arc<QueueShared>,
    control: std::sync::Mutex<QueueControl>,
}

struct QueueControl {
    capacity: usize,
    max_concurrent: usize,
    /// Present while workers of the current channel run.
    sender: Option<mpsc::Sender<QueuedJob>>,
    /// Current and draining workers, aborted when the queue drops.
    workers: Vec<JoinHandle<()>>,
}

/// Per-caller bookkeeping: queued (not yet started) jobs and the time the
/// last job was accepted (the throttle stamp).
#[derive(Debug, Clone, Copy, Default)]
struct NamespaceStamps {
    queued: usize,
    /// When the last job of this namespace was accepted; `None` until then.
    last_accepted: Option<tokio::time::Instant>,
}

#[derive(Default)]
struct QueueState {
    /// Dedupe keys of queued and running jobs.
    pending: HashSet<[u8; 32]>,
    /// Queued (not yet started) jobs and throttle stamps per caller namespace.
    queued_per_namespace: HashMap<String, NamespaceStamps>,
    queued: usize,
    running: usize,
    /// Accepted enqueues since the last throttle-map prune sweep.
    prune_tick: u64,
}

struct QueueShared {
    state: std::sync::Mutex<QueueState>,
    metrics: Arc<MemoryMetrics>,
}

struct QueuedJob {
    key: [u8; 32],
    caller: String,
    request: AsyncExtractionRequest,
}

impl ExtractionQueue {
    fn new(capacity: usize, max_concurrent: usize, metrics: Arc<MemoryMetrics>) -> Self {
        Self {
            shared: Arc::new(QueueShared {
                state: std::sync::Mutex::new(QueueState::default()),
                metrics,
            }),
            control: std::sync::Mutex::new(QueueControl {
                capacity,
                max_concurrent,
                sender: None,
                workers: Vec::new(),
            }),
        }
    }

    fn configure(&self, capacity: usize, max_concurrent: usize) {
        let mut control = lock(&self.control);
        if control.capacity == capacity && control.max_concurrent == max_concurrent {
            return;
        }
        control.capacity = capacity;
        control.max_concurrent = max_concurrent;
        // Dropping the only sender lets the current workers drain the
        // channel and exit.
        control.sender = None;
    }

    fn try_enqueue(
        &self,
        job: AsyncExtractionRequest,
        context: &Arc<ExtractionContext>,
    ) -> EnqueueOutcome {
        let mut control = lock(&self.control);
        if control.sender.is_none() {
            let Ok(runtime) = tokio::runtime::Handle::try_current() else {
                return EnqueueOutcome::Disabled;
            };
            let (sender, receiver) = mpsc::channel(control.capacity);
            let receiver = Arc::new(tokio::sync::Mutex::new(receiver));
            control.workers.retain(|worker| !worker.is_finished());
            for _ in 0..control.max_concurrent {
                control.workers.push(runtime.spawn(run_worker(
                    receiver.clone(),
                    context.clone(),
                    self.shared.clone(),
                )));
            }
            control.sender = Some(sender);
        }
        let capacity = control.capacity;
        let Some(sender) = control.sender.as_ref() else {
            return EnqueueOutcome::Disabled;
        };

        let key = job.dedupe_key();
        let caller = job.namespace.user_scope.clone();
        let min_interval = job.min_interval;
        let metrics = &self.shared.metrics;
        // The state lock is held across `try_send`, so a worker cannot
        // dequeue the job before it is counted.
        let mut state = lock(&self.shared.state);
        if state.pending.contains(&key) {
            metrics.record_extraction_job(ExtractionJobOutcome::Duplicate);
            return EnqueueOutcome::Duplicate;
        }
        if min_interval > Duration::ZERO {
            // Throttle checks also amortize the prune sweep: an
            // all-throttled workload never accepts an enqueue, so the
            // accepted-only tick would leave stale stamps behind.
            state.prune_tick = state.prune_tick.wrapping_add(1);
            if state.prune_tick % THROTTLE_PRUNE_INTERVAL == 0 {
                Self::prune_stale_stamps(&mut state);
            }
            let since_accepted = state
                .queued_per_namespace
                .get(&caller)
                .and_then(|stamps| stamps.last_accepted)
                .map(|last| last.elapsed());
            if let Some(since) = since_accepted.filter(|since| *since < min_interval) {
                // Metadata only: a hashed scope, never the caller identity.
                metrics.record_extraction_job(ExtractionJobOutcome::Throttled);
                tracing::debug!(
                    scope = scope_hash_prefix(&caller),
                    retry_in_secs = min_interval.saturating_sub(since).as_secs(),
                    "memory extraction job dropped: per-namespace minimum interval not elapsed"
                );
                return EnqueueOutcome::Throttled;
            }
        }
        if state
            .queued_per_namespace
            .get(&caller)
            .map(|stamps| stamps.queued)
            .unwrap_or(0)
            >= MAX_QUEUED_JOBS_PER_NAMESPACE
        {
            metrics.record_extraction_job(ExtractionJobOutcome::NamespaceLimit);
            tracing::debug!(
                limit = MAX_QUEUED_JOBS_PER_NAMESPACE,
                "memory extraction job dropped: caller already has the maximum queued jobs"
            );
            return EnqueueOutcome::NamespaceLimit;
        }
        // Also bounds jobs still draining from a channel replaced by a resize.
        if state.queued >= capacity {
            return queue_full(metrics, capacity);
        }
        match sender.try_send(QueuedJob {
            key,
            caller: caller.clone(),
            request: job,
        }) {
            Ok(()) => {
                state.pending.insert(key);
                Self::record_accepted(&mut state, &caller);
                state.queued += 1;
                metrics.record_extraction_job(ExtractionJobOutcome::Queued);
                metrics.set_extraction_queue_depth(state.queued);
                EnqueueOutcome::Queued
            }
            Err(mpsc::error::TrySendError::Full(_)) => queue_full(metrics, capacity),
            Err(mpsc::error::TrySendError::Closed(_)) => EnqueueOutcome::Disabled,
        }
    }

/// Count and stamp one accepted enqueue, enforcing the map cap and the
/// amortized stale sweep.
fn record_accepted(state: &mut QueueState, caller: &str) {
    if let Some(stamps) = state.queued_per_namespace.get_mut(caller) {
        stamps.queued += 1;
        stamps.last_accepted = Some(tokio::time::Instant::now());
    } else {
        if state.queued_per_namespace.len() >= MAX_THROTTLE_ENTRIES {
            // Oldest stamp among callers without waiting jobs first; a
            // caller with queued jobs only loses its share count (the
            // global `queued` bound still holds), so it is the fallback.
            let evict = state
                .queued_per_namespace
                .iter()
                .filter(|(_, stamps)| stamps.queued == 0)
                .min_by_key(|(_, stamps)| stamps.last_accepted)
                .or_else(|| {
                    state
                        .queued_per_namespace
                        .iter()
                        .min_by_key(|(_, stamps)| stamps.last_accepted)
                })
                .map(|(namespace, _)| namespace.clone());
            if let Some(oldest) = evict {
                state.queued_per_namespace.remove(&oldest);
            }
        }
        state.queued_per_namespace.insert(
            caller.to_owned(),
            NamespaceStamps {
                queued: 1,
                last_accepted: Some(tokio::time::Instant::now()),
            },
        );
    }
    state.prune_tick = state.prune_tick.wrapping_add(1);
    if state.prune_tick % THROTTLE_PRUNE_INTERVAL == 0 {
        Self::prune_stale_stamps(state);
    }
}

/// Remove throttle stamps that can no longer throttle anything: the
/// configured interval is capped at 24 h, so older stamps are pure
/// memory. Entries with waiting jobs keep their share count.
fn prune_stale_stamps(state: &mut QueueState) {
    state.queued_per_namespace.retain(|_, stamps| {
        stamps.queued > 0
            || stamps
                .last_accepted
                .is_none_or(|last| last.elapsed() < THROTTLE_STALE_AFTER)
    });
}

#[cfg(test)]
fn is_idle(&self) -> bool {
    let state = lock(&self.shared.state);
    state.queued == 0 && state.running == 0
}
}

impl Drop for ExtractionQueue {
    fn drop(&mut self) {
        let control = self
            .control
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for worker in &control.workers {
            worker.abort();
        }
    }
}

fn queue_full(metrics: &MemoryMetrics, capacity: usize) -> EnqueueOutcome {
    metrics.record_extraction_job(ExtractionJobOutcome::QueueFull);
    tracing::warn!(
        capacity,
        "memory extraction queue is full; dropping the job"
    );
    EnqueueOutcome::Full
}

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// First 8 bytes of SHA-256 as 16 lowercase hex characters: a loggable
/// scope tag that matches the dashboard's `hashed_namespace` without
/// revealing the caller namespace.
fn scope_hash_prefix(namespace: &str) -> String {
    let digest = Sha256::digest(namespace.as_bytes());
    let mut hash = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        write!(&mut hash, "{byte:02x}").expect("writing to a String cannot fail");
    }
    hash
}

impl QueueShared {
    fn started(&self, caller: &str) {
        let mut state = lock(&self.state);
        state.queued = state.queued.saturating_sub(1);
        if let Some(stamps) = state.queued_per_namespace.get_mut(caller) {
            stamps.queued = stamps.queued.saturating_sub(1);
            // The throttle stamp outlives the queued count: a caller with
            // no waiting jobs stays throttled until `min_interval`
            // elapses, so the entry is only dropped by the prune sweep.
        }
        state.running += 1;
        self.metrics.set_extraction_queue_depth(state.queued);
    }

    fn finished(&self, key: &[u8; 32], outcome: JobOutcome) {
        let mut state = lock(&self.state);
        state.pending.remove(key);
        state.running = state.running.saturating_sub(1);
        self.metrics.record_extraction_job(outcome.metric());
    }
}

async fn run_worker(
    receiver: Arc<tokio::sync::Mutex<mpsc::Receiver<QueuedJob>>>,
    context: Arc<ExtractionContext>,
    shared: Arc<QueueShared>,
) {
    loop {
        let next = receiver.lock().await.recv().await;
        let Some(job) = next else {
            return;
        };
        shared.started(&job.caller);
        let outcome = run_job(&context, job.request).await;
        shared.finished(&job.key, outcome);
    }
}

/// One provider call bounded by `auto_extract_timeout_seconds`, then the
/// checked writes. Failures are logged without content and never retried.
async fn run_job(context: &ExtractionContext, job: AsyncExtractionRequest) -> JobOutcome {
    let (provider, model) = job.route.request_target();
    let provider_request = MemoryExtractionProviderRequest {
        provider,
        model,
        messages: job.provider_messages(),
        internal_tag: MEMORY_EXTRACTION_INTERNAL_TAG,
        bypass_memory: true,
    };
    let timeout = *context
        .provider_timeout
        .read()
        .expect("memory extraction timeout lock poisoned");
    let candidates =
        match tokio::time::timeout(timeout, context.provider.extract(provider_request)).await {
            Err(_) => {
                tracing::warn!(
                    timeout_seconds = timeout.as_secs(),
                    "memory extraction provider timed out"
                );
                return JobOutcome::TimedOut;
            }
            Ok(Err(error)) => {
                tracing::warn!(
                    error = %error,
                    error_class = error.error_class.as_deref().unwrap_or("other"),
                    "memory extraction provider failed"
                );
                return JobOutcome::ProviderFailed;
            }
            Ok(Ok(candidates)) => candidates,
        };
    match store_candidates(
        context,
        candidates,
        &WriteTarget {
            namespace: &job.namespace,
            generations: job.generations,
            source_request_id: job.source_request_id,
            policy: job.policy,
        },
        StoreMethod::AsyncLlm,
    )
    .await
    {
        Ok(counts) if counts.stale_skipped > 0 => JobOutcome::Stale,
        Ok(_) => JobOutcome::Completed,
        Err(error) => {
            tracing::warn!(error = %error, "memory extraction storage failed");
            JobOutcome::ProviderFailed
        }
    }
}

pub(crate) fn compression_candidates_with_scanner(
    input: CompressionExtractionInput<'_>,
    scanner: &ProtectionScanner,
) -> Vec<StructuredMemoryCandidate> {
    let after_by_id = input
        .after
        .iter()
        .map(|snapshot| (snapshot.message_id, snapshot))
        .collect::<std::collections::HashMap<_, _>>();
    let removal_by_id = input
        .removals
        .iter()
        .map(|report| (report.message_id, report))
        .collect::<std::collections::HashMap<_, _>>();
    let mut ranked = Vec::new();
    let mut sequence = 0usize;

    for before in input.before {
        let (tokens_before, tokens_after) = removal_by_id
            .get(before.message_id)
            .map(|report| (report.tokens_before, report.tokens_after))
            .unwrap_or_else(|| {
                (
                    before.tokens,
                    after_by_id
                        .get(before.message_id)
                        .map(|snapshot| snapshot.tokens)
                        .unwrap_or(0),
                )
            });
        if tokens_before == 0 || tokens_after.saturating_mul(2) >= tokens_before {
            continue;
        }

        let protected = scanner.scan(before.content);
        let code_ranges = code_block_ranges(before.content);
        for range in &code_ranges {
            push_ranked_candidate(
                &mut ranked,
                &mut sequence,
                0,
                MemoryType::Context,
                &before.content[range.clone()],
            );
        }
        for range in protected {
            if code_ranges.iter().any(|code| ranges_overlap(code, &range)) {
                continue;
            }
            let text = before.content[range].trim();
            if looks_like_path(text) {
                push_ranked_candidate(&mut ranked, &mut sequence, 3, MemoryType::Context, text);
            }
        }
        for matched in DECISION_RE.find_iter(before.content) {
            let sentence = sentence_containing(before.content, matched.start(), matched.end());
            push_ranked_candidate(
                &mut ranked,
                &mut sequence,
                1,
                MemoryType::Decision,
                sentence,
            );
        }
        for matched in PREFERENCE_RE.find_iter(before.content) {
            let sentence = sentence_containing(before.content, matched.start(), matched.end());
            push_ranked_candidate(
                &mut ranked,
                &mut sequence,
                2,
                MemoryType::Preference,
                sentence,
            );
        }
        for captures in BARE_UNIX_PATH_RE.captures_iter(before.content) {
            if let Some(path) = captures.name("path") {
                push_ranked_candidate(
                    &mut ranked,
                    &mut sequence,
                    3,
                    MemoryType::Context,
                    path.as_str(),
                );
            }
        }
    }

    ranked.sort_by_key(|candidate| (candidate.priority, candidate.sequence));
    let mut unique = HashSet::new();
    ranked
        .into_iter()
        .filter(|candidate| unique.insert(candidate.candidate.content.clone()))
        .take(MAX_COMPRESSION_CANDIDATES)
        .map(|candidate| candidate.candidate)
        .collect()
}

struct RankedCompressionCandidate {
    priority: u8,
    sequence: usize,
    candidate: StructuredMemoryCandidate,
}

fn push_ranked_candidate(
    ranked: &mut Vec<RankedCompressionCandidate>,
    sequence: &mut usize,
    priority: u8,
    memory_type: MemoryType,
    content: &str,
) {
    let content = content.trim();
    if (MIN_MEMORY_CHARS..=MAX_MEMORY_CHARS).contains(&content.chars().count()) {
        ranked.push(RankedCompressionCandidate {
            priority,
            sequence: *sequence,
            candidate: StructuredMemoryCandidate {
                content: content.to_owned(),
                memory_type,
            },
        });
        *sequence = sequence.saturating_add(1);
    }
}

fn code_block_ranges(content: &str) -> Vec<Range<usize>> {
    let fence = Regex::new(
        r"(?ms)^ {0,3}(?P<marker>`{3,}|~{3,})[^\r\n]*\r?\n.*?^ {0,3}(?:`{3,}|~{3,})[^\r\n]*",
    )
    .expect("code fence regex must compile");
    let indented =
        Regex::new(r"(?m)(?:^ {4}[^\r\n]*(?:\r?\n|$))+").expect("indented code regex must compile");
    let mut ranges = fence
        .find_iter(content)
        .chain(indented.find_iter(content))
        .map(|matched| matched.range())
        .collect::<Vec<_>>();
    ranges.sort_by_key(|range| range.start);
    ranges
}

fn sentence_containing(content: &str, start: usize, end: usize) -> &str {
    let sentence_start = content[..start]
        .rfind(['.', '!', '?', '\n', '\r'])
        .map(|index| index + 1)
        .unwrap_or(0);
    let sentence_end = content[end..]
        .char_indices()
        .find_map(|(offset, character)| {
            matches!(character, '.' | '!' | '?' | '\n' | '\r')
                .then_some(end + offset + character.len_utf8())
        })
        .unwrap_or(content.len());
    content[sentence_start..sentence_end].trim()
}

fn looks_like_path(text: &str) -> bool {
    text.starts_with('/')
        || text.starts_with("./")
        || text.starts_with("../")
        || text.as_bytes().get(1) == Some(&b':')
        || (text.contains('/') && !text.contains(char::is_whitespace))
}

fn ranges_overlap(left: &Range<usize>, right: &ProtectedRange) -> bool {
	left.start < right.end && right.start < left.end
}

/// Return true if the candidate content looks like an encoded image or
/// binary blob. These must never be persisted as text memories — they
/// bloat storage, break search, and can re-inject incompatible image
/// parts into non-vision models later.
fn looks_like_image_or_binary(content: &str) -> bool {
	IMAGE_DATA_PATTERNS.iter().any(|pat| content.contains(pat))
}

pub(crate) fn explicit_candidates(message: &str) -> Vec<StructuredMemoryCandidate> {
    let matches = TRIGGER_RE.find_iter(message).collect::<Vec<_>>();
    if let Some(trigger) = matches
        .first()
        .filter(|trigger| message[..trigger.start()].trim().is_empty())
    {
        return vec![StructuredMemoryCandidate {
            content: message.trim().to_owned(),
            memory_type: classify_trigger(trigger.as_str()),
        }];
    }

    matches
        .into_iter()
        .map(|trigger| {
            let sentence_end = message[trigger.end()..]
                .char_indices()
                .find_map(|(offset, character)| {
                    matches!(character, '.' | '!' | '?' | '\n' | '\r')
                        .then_some(trigger.end() + offset + character.len_utf8())
                })
                .unwrap_or(message.len());
            StructuredMemoryCandidate {
                content: message[trigger.start()..sentence_end].trim().to_owned(),
                memory_type: classify_trigger(trigger.as_str()),
            }
        })
        .collect()
}

fn classify_trigger(trigger: &str) -> MemoryType {
    if trigger.eq_ignore_ascii_case("i prefer")
        || trigger.eq_ignore_ascii_case("always use")
        || trigger.eq_ignore_ascii_case("never use")
        || trigger.eq_ignore_ascii_case("my preference is")
    {
        MemoryType::Preference
    } else if trigger.eq_ignore_ascii_case("save this") {
        MemoryType::Context
    } else {
        MemoryType::Fact
    }
}
fn namespace_for_type<'a>(namespace: &'a ResolvedNamespace, memory_type: MemoryType) -> &'a str {
    match memory_type {
        MemoryType::Preference => &namespace.user_scope,
        MemoryType::Fact | MemoryType::Context | MemoryType::Decision => namespace
            .context_scope
            .as_deref()
            .unwrap_or(&namespace.user_scope),
    }
}

/// Where one extraction batch is written and under which checks.
struct WriteTarget<'a> {
    namespace: &'a ResolvedNamespace,
    generations: NamespaceGenerations,
    source_request_id: Option<Uuid>,
    policy: ExtractionPolicy,
}

impl WriteTarget<'_> {
    /// Generation captured for `target_namespace`: the context generation
    /// for the context scope (unchecked when it was not captured), the user
    /// generation otherwise.
    fn expected_generation(&self, target_namespace: &str) -> Option<u64> {
        if self.namespace.context_scope.as_deref() == Some(target_namespace) {
            self.generations.context
        } else {
            Some(self.generations.user)
        }
    }
}

async fn store_candidates(
    context: &ExtractionContext,
    candidates: Vec<StructuredMemoryCandidate>,
    target: &WriteTarget<'_>,
    method: StoreMethod,
) -> Result<ExtractionCounts, MemoryError> {
    let namespace = target.namespace;
    let policy = target.policy;
    let mut counts = ExtractionCounts::default();

	let candidates = {
		let mut below_minimum_word_count = 0u32;
		let mut no_value_meta = 0u32;
		let mut kept = Vec::with_capacity(candidates.len());
		for candidate in candidates {
			match validate_memory_content(candidate.content.trim()) {
				Ok(()) => kept.push(candidate),
				Err(
					MemoryContentError::TooShort {
						length: character_count,
						..
					}
					| MemoryContentError::TooLong {
						length: character_count,
						..
					},
				) => {
					counts.rejected = counts.rejected.saturating_add(1);
					tracing::warn!(
						character_count,
						"discarding memory extraction outside content length limits"
					);
				}
				Err(MemoryContentError::TooFewWords { .. }) => {
					counts.rejected = counts.rejected.saturating_add(1);
					below_minimum_word_count = below_minimum_word_count.saturating_add(1);
				}
				Err(MemoryContentError::NoValueMeta) => {
					counts.rejected = counts.rejected.saturating_add(1);
					no_value_meta = no_value_meta.saturating_add(1);
				}
			}
		}
		if below_minimum_word_count > 0 {
			tracing::warn!(
				"({below_minimum_word_count}) memory candidates discarded due to minimum word count not being met"
			);
		}
		if no_value_meta > 0 {
			tracing::warn!(
				"({no_value_meta}) memory candidates discarded because the model answered with a no-value meta statement instead of a memory"
			);
		}
		kept
	};

    for candidate in candidates {
        let content = candidate.content.trim();

	// Reject image or binary content that would pollute the text search
	// index and cause issues when re-injected into non-vision models.
	if looks_like_image_or_binary(content) {
		counts.rejected = counts.rejected.saturating_add(1);
		// Metadata only: candidate text never reaches the logs.
		tracing::warn!(
			character_count = content.chars().count(),
			reason = "image_or_binary",
			"discarding memory extraction that looks like encoded image or binary data"
		);
		continue;
	}

	let target_namespace = namespace_for_type(namespace, candidate.memory_type);
        let scan = match context
            .sensitive_scanner
            .scan_with_options(
                content,
                SensitiveScanOptions {
                    allow_sensitive_storage: policy.allow_sensitive_storage,
                },
            )
            .await
        {
            Ok(scan) => scan,
            Err(error) => {
                // Required inspection failed (fail_closed): nothing that was
                // not inspected is written. The client response is unaffected.
                counts.inspection_failures = counts.inspection_failures.saturating_add(1);
                tracing::warn!(
                    namespace = target_namespace,
                    error = %error,
                    "memory PII inspection failed; skipping the rest of this extraction batch"
                );
                break;
            }
        };
        if scan.contains_sensitive {
            counts.rejected = counts.rejected.saturating_add(1);
            counts.sensitive_rejected = counts.sensitive_rejected.saturating_add(1);
            tracing::warn!(
                namespace = target_namespace,
                sensitive_match_count = scan.match_count,
                sensitive_sources = ?scan.sources,
                "discarding sensitive memory extraction"
            );
            continue;
        }

        // One checked insert per candidate on the blocking pool: generation,
        // duplicate (superseded rows included) and capacity in one
        // transaction, and no connection lock held across an await.
        let store = Arc::clone(&context.store);
        let input = NewMemoryEntry {
            namespace: target_namespace.to_owned(),
            content: content.to_owned(),
            memory_type: candidate.memory_type,
            source_request_id: target.source_request_id,
        };
        let options = StoreOptions {
            max_memories_per_namespace: policy.max_memories_per_namespace,
            expected_generation: target.expected_generation(target_namespace),
            skip_duplicates: true,
        };
        match spawn_store_task(move || store.store_entry_checked(input, options)).await? {
            StoreOutcome::Stored { entry, evicted } => {
                if !evicted.is_empty() {
                    if let Some(callback) = &context.evicted_entries_callback {
                        callback(&evicted);
                    }
                }
                if let Some(callback) = &context.stored_entry_callback {
                    callback(entry);
                }
                counts.stored = counts.stored.saturating_add(1);
                context.metrics.record_store(method);
            }
            StoreOutcome::Duplicate { .. } => {
                counts.duplicates_skipped = counts.duplicates_skipped.saturating_add(1);
            }
            StoreOutcome::StaleGeneration => {
                counts.stale_skipped = counts.stale_skipped.saturating_add(1);
                tracing::debug!(
                    namespace = target_namespace,
                    "memory extraction skipped: the namespace changed after the request started"
                );
            }
        }
    }

    Ok(counts)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use tokio::sync::Notify;

    use super::*;

    struct MockProvider {
        response: MockResponse,
        calls: AtomicUsize,
        active: AtomicUsize,
        maximum_active: AtomicUsize,
        entered: Notify,
        release: Notify,
        /// Messages of every provider request, in call order.
        requests: std::sync::Mutex<Vec<Vec<ExtractionMessage>>>,
    }

    enum MockResponse {
        Candidates(Vec<StructuredMemoryCandidate>),
        Failure,
        Block,
    }

    impl MockProvider {
        fn new(response: MockResponse) -> Self {
            Self {
                response,
                calls: AtomicUsize::new(0),
                active: AtomicUsize::new(0),
                maximum_active: AtomicUsize::new(0),
                entered: Notify::new(),
                release: Notify::new(),
                requests: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<Vec<ExtractionMessage>> {
            self.requests.lock().unwrap().clone()
        }

        fn record_active(&self, active: usize) {
            let mut observed = self.maximum_active.load(Ordering::SeqCst);
            while active > observed {
                match self.maximum_active.compare_exchange(
                    observed,
                    active,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(current) => observed = current,
                }
            }
        }
    }

    #[async_trait]
    impl MemoryExtractionProvider for MockProvider {
        async fn extract(
            &self,
            request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            assert_eq!(request.internal_tag, MEMORY_EXTRACTION_INTERNAL_TAG);
            assert!(request.bypass_memory);
            // Caller user/assistant messages, plus at most a leading
            // context-only prior assistant message.
            assert!(request.messages.iter().enumerate().all(|(index, message)| {
                let caller = matches!(
                    message.role,
                    ExtractionRole::User | ExtractionRole::Assistant
                ) && message.origin == ExtractionMessageOrigin::Caller;
                let context = index == 0
                    && message.role == ExtractionRole::Assistant
                    && message.origin == ExtractionMessageOrigin::Injected
                    && message.content.starts_with(EXTRACTION_CONTEXT_PREFIX);
                caller || context
            }));
            self.requests.lock().unwrap().push(request.messages.clone());
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.response {
                MockResponse::Candidates(candidates) => Ok(candidates.clone()),
                MockResponse::Failure => Err(MemoryExtractionProviderError::new(
                    "mock provider unavailable",
                )),
                MockResponse::Block => {
                    let active = self.active.fetch_add(1, Ordering::SeqCst) + 1;
                    self.record_active(active);
                    self.entered.notify_one();
                    self.release.notified().await;
                    self.active.fetch_sub(1, Ordering::SeqCst);
                    Ok(Vec::new())
                }
            }
        }
    }

    fn namespace() -> ResolvedNamespace {
        ResolvedNamespace {
            user_scope: "user::test".to_owned(),
            context_scope: Some("user::test::project::abc".to_owned()),
        }
    }

    fn test_extractor(
        provider: Arc<MockProvider>,
        concurrency: usize,
        timeout: Duration,
    ) -> (MemoryExtractor, Arc<MemoryStore>) {
        let store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
        let scanner = Arc::new(SensitiveContentScanner::new(&[], None).unwrap());
        let extractor =
            MemoryExtractor::new(store.clone(), scanner, provider, concurrency, timeout).unwrap();
        (extractor, store)
    }

    /// Automatic job for `messages` (whole conversation) answered by
    /// `response`, built the way `MemorySystem` builds it.
    fn job_for(
        messages: &[ExtractionMessage],
        response: &str,
        namespace: ResolvedNamespace,
    ) -> AsyncExtractionRequest {
        let start = new_turn_start(messages);
        AsyncExtractionRequest {
            route: ConsolidationRoute::Pinned {
                provider: "internal-provider".to_owned(),
                model: "extractor-model".to_owned(),
            },
            minimum_turns: 2,
            total_turns: conversation_turns(messages) + 1,
            min_interval: Duration::ZERO,
            context: extraction_context(messages, start),
            new_messages: new_user_messages(messages, start),
            response: response.to_owned(),
            namespace,
            generations: NamespaceGenerations::default(),
            source_request_id: Some(Uuid::from_u128(7)),
            policy: ExtractionPolicy::default(),
        }
    }

    fn async_request(question: &str) -> AsyncExtractionRequest {
        job_for(
            &[ExtractionMessage::caller(ExtractionRole::User, question)],
            "answer",
            namespace(),
        )
    }

    /// Runs `future` on a current-thread runtime: store writes use the
    /// blocking pool, so the plain `futures` executor is not enough.
    fn run<F: std::future::Future>(future: F) -> F::Output {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(future)
    }

    fn job_count(extractor: &MemoryExtractor, outcome: &str) -> u64 {
        let text = extractor.context.metrics.gather();
        let prefix = format!("obey_memory_extraction_jobs_total{{outcome=\"{outcome}\"}} ");
        text.lines()
            .find_map(|line| line.strip_prefix(&prefix))
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("no {outcome} counter in {text}"))
    }

    fn queue_depth(extractor: &MemoryExtractor) -> u64 {
        let text = extractor.context.metrics.gather();
        text.lines()
            .find_map(|line| line.strip_prefix("obey_memory_extraction_queue_depth "))
            .and_then(|value| value.parse().ok())
            .expect("queue depth gauge")
    }

    /// Releases blocked provider calls until the queue is idle.
    async fn release_until_idle(extractor: &MemoryExtractor, provider: &MockProvider) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !extractor.queue.is_idle() {
                provider.release.notify_one();
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("queue drains");
    }

    #[tokio::test]
    async fn explicit_triggers_are_case_insensitive_and_classified() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
        let messages = vec![
            ExtractionMessage::caller(
                ExtractionRole::User,
                "I PREFER tabs and concise diagnostics.",
            ),
            ExtractionMessage::caller(
                ExtractionRole::User,
                "Before the task, REMEMBER THIS repository targets Rust. SaVe ThIs build context.",
            ),
            ExtractionMessage::caller(ExtractionRole::Assistant, "always use ignored"),
            ExtractionMessage::injected(ExtractionRole::User, "never use injected wrappers"),
        ];

        // Start 0: every caller user message is in range for this test.
        let counts = extractor
            .extract_explicit(
                &messages,
                0,
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();

        assert_eq!(counts.stored, 3);
        let user_entries = store.list_entries("user::test", 10, 0).unwrap().entries;
        assert_eq!(user_entries.len(), 1);
        assert_eq!(user_entries[0].memory_type, MemoryType::Preference);
        assert_eq!(user_entries[0].content, messages[0].content);
        let context_entries = store
            .list_entries("user::test::project::abc", 10, 0)
            .unwrap()
            .entries;
        assert!(context_entries.iter().any(|entry| {
            entry.memory_type == MemoryType::Fact
                && entry.content == "REMEMBER THIS repository targets Rust."
        }));
        assert!(context_entries.iter().any(|entry| {
            entry.memory_type == MemoryType::Context && entry.content == "SaVe ThIs build context."
        }));
    }

    #[tokio::test]
    async fn explicit_extraction_rejects_sensitive_and_skips_exact_duplicates() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
    let messages = vec![
        ExtractionMessage::caller(
            ExtractionRole::User,
            "Please remember this URL https://user:password@example.invalid.",
        ),
        ExtractionMessage::caller(ExtractionRole::User, "Remember this stable fact."),
        ExtractionMessage::caller(ExtractionRole::User, "Remember this stable fact."),
    ];

        let first = extractor
            .extract_explicit(
                &messages,
                new_turn_start(&messages),
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        assert_eq!(first.stored, 1);
        assert_eq!(first.rejected, 1);
        assert_eq!(first.sensitive_rejected, 1);
        assert_eq!(first.duplicates_skipped, 1);

        let second = extractor
            .extract_explicit(
                &messages,
                new_turn_start(&messages),
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        assert_eq!(second.stored, 0);
        assert_eq!(second.rejected, 1);
        assert_eq!(second.duplicates_skipped, 2);
        assert_eq!(
            store.namespace_count("user::test::project::abc").unwrap(),
            1
        );
    }

#[derive(Clone)]
struct LogCapture(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for LogCapture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn captured_warnings() -> Arc<std::sync::Mutex<Vec<u8>>> {
    Arc::new(std::sync::Mutex::new(Vec::new()))
}

fn word_count_warning_count(output: &Arc<std::sync::Mutex<Vec<u8>>>) -> (usize, String) {
    let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    (
        text.matches("memory candidates discarded due to minimum word count not being met")
            .count(),
        text,
    )
}

#[test]
fn word_count_rejections_emit_one_aggregated_warning_line_per_batch() {
    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
    let candidates = vec![
        StructuredMemoryCandidate {
            content: "prefer tabs".to_owned(),
            memory_type: MemoryType::Preference,
        },
        StructuredMemoryCandidate {
            content: "short one".to_owned(),
            memory_type: MemoryType::Context,
        },
        StructuredMemoryCandidate {
            content: "one-worded".to_owned(),
            memory_type: MemoryType::Fact,
        },
        StructuredMemoryCandidate {
            content: "The project uses SQLite for storage".to_owned(),
            memory_type: MemoryType::Fact,
        },
    ];

    let output = captured_warnings();
    let capture = LogCapture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    let namespace = namespace();
    let counts = tracing::subscriber::with_default(subscriber, || {
        run(extractor.persist_compression_candidates(
            candidates,
            &namespace,
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        ))
    })
    .unwrap();

    assert_eq!(counts.rejected, 3);
    assert_eq!(counts.stored, 1);
    assert_eq!(
        store.namespace_count("user::test::project::abc").unwrap(),
        1
    );
    let (warning_count, text) = word_count_warning_count(&output);
    assert_eq!(warning_count, 1);
    let lines = text.lines().collect::<Vec<_>>();
    assert_eq!(lines.len(), 1, "{text}");
    assert!(lines[0].starts_with(" WARN "), "{text}");
    assert!(lines[0].ends_with(
        "(3) memory candidates discarded due to minimum word count not being met"
    ), "{text}");
    assert_eq!(store.namespace_count("user::test").unwrap(), 0);
    let stored_content = store
        .list_entries("user::test::project::abc", 10, 0)
        .unwrap()
        .entries;
    assert_eq!(stored_content.len(), 1);
    assert_eq!(
        stored_content[0].content,
        "The project uses SQLite for storage"
    );
}

#[test]
fn word_count_warning_precedes_storage_errors_and_preserves_length_priority() {
    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
    let candidates = [
        "The project uses SQLite",
        "short",
        "two words",
        "tiny",
    ]
    .into_iter()
    .map(|content| StructuredMemoryCandidate {
        content: content.to_owned(),
        memory_type: MemoryType::Fact,
    })
    .chain(std::iter::once(StructuredMemoryCandidate {
        content: "x".repeat(MAX_MEMORY_CHARS + 1),
        memory_type: MemoryType::Fact,
    }))
    .collect();
    let output = captured_warnings();
    let capture = LogCapture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    let result = tracing::subscriber::with_default(subscriber, || {
        run(extractor.persist_compression_candidates(
            candidates,
            &namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy {
                max_memories_per_namespace: 0,
                ..ExtractionPolicy::default()
            },
        ))
    });

    assert!(matches!(result, Err(MemoryError::Config(_))));
    let (warning_count, text) = word_count_warning_count(&output);
    assert_eq!(warning_count, 1, "{text}");
    assert!(text.contains(
        "(2) memory candidates discarded due to minimum word count not being met"
    ), "{text}");
    assert_eq!(
        text.matches("discarding memory extraction outside content length limits").count(),
        2,
        "{text}"
    );
    assert_eq!(store.namespace_count("user::test::project::abc").unwrap(), 0);
}

#[test]
fn batches_without_word_count_rejections_emit_no_warning() {
    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
    let candidates = vec![
        StructuredMemoryCandidate {
            content: "The project uses SQLite for storage".to_owned(),
            memory_type: MemoryType::Fact,
        },
        StructuredMemoryCandidate {
            content: "The team prefers tabs over spaces".to_owned(),
            memory_type: MemoryType::Preference,
        },
    ];

    let output = captured_warnings();
    let capture = LogCapture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        run(extractor.persist_compression_candidates(
            candidates,
            &namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        ))
    })
    .unwrap();

    let (warning_count, _) = word_count_warning_count(&output);
    assert_eq!(warning_count, 0);
    assert_eq!(
        store.namespace_count("user::test::project::abc").unwrap(),
        1
    );
    assert_eq!(store.namespace_count("user::test").unwrap(), 1);
}

#[test]
fn empty_batches_emit_no_word_count_warning() {
    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let (extractor, _) = test_extractor(provider, 1, Duration::from_secs(1));

    let output = captured_warnings();
    let capture = LogCapture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        run(extractor.persist_compression_candidates(
            Vec::new(),
            &namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        ))
    })
    .unwrap();

    let (warning_count, _) = word_count_warning_count(&output);
    assert_eq!(warning_count, 0);
}

    /// D10: `auto_extract_min_turns` counts caller user and assistant
    /// messages of the whole conversation plus the response; system and
    /// injected messages do not count.
    #[tokio::test]
    async fn min_turns_count_the_conversation_and_provider_candidates_use_namespaces() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(vec![
            StructuredMemoryCandidate {
                content: "Prefer concise diagnostics".to_owned(),
                memory_type: MemoryType::Preference,
            },
            StructuredMemoryCandidate {
                content: "The project uses SQLite".to_owned(),
                memory_type: MemoryType::Fact,
            },
        ])));
        let (extractor, store) = test_extractor(provider.clone(), 1, Duration::from_secs(1));
        let mut messages = vec![
            ExtractionMessage::caller(ExtractionRole::Other, "system wrapper"),
            ExtractionMessage::injected(ExtractionRole::User, "memory wrapper"),
            ExtractionMessage::caller(ExtractionRole::User, "question"),
        ];
        let mut request = job_for(&messages, "answer", namespace());
        request.minimum_turns = 4;
        assert_eq!(request.total_turns, 2);
        assert_eq!(extractor.try_enqueue(request), EnqueueOutcome::InsufficientTurns);

        messages.splice(
            0..0,
            [
                ExtractionMessage::caller(ExtractionRole::User, "earlier question"),
                ExtractionMessage::caller(ExtractionRole::Assistant, "earlier answer"),
            ],
        );
        let mut request = job_for(&messages, "answer", namespace());
        request.minimum_turns = 4;
        assert_eq!(request.total_turns, 4);
        assert_eq!(extractor.try_enqueue(request), EnqueueOutcome::Queued);
        extractor.wait_for_idle().await;

        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(job_count(&extractor, "completed"), 1);
        assert_eq!(store.namespace_count("user::test").unwrap(), 1);
        assert_eq!(
            store.namespace_count("user::test::project::abc").unwrap(),
            1
        );
    }

    #[tokio::test]
    async fn async_provider_failure_and_timeout_are_non_fatal() {
        let failure = Arc::new(MockProvider::new(MockResponse::Failure));
        let (failure_extractor, _) = test_extractor(failure, 1, Duration::from_secs(1));
        assert_eq!(
            failure_extractor.try_enqueue(async_request("question")),
            EnqueueOutcome::Queued
        );
        failure_extractor.wait_for_idle().await;
        assert_eq!(job_count(&failure_extractor, "provider_failed"), 1);
        assert_eq!(job_count(&failure_extractor, "completed"), 0);

        let blocked = Arc::new(MockProvider::new(MockResponse::Block));
        let (timeout_extractor, _) = test_extractor(blocked.clone(), 1, Duration::from_millis(20));
        assert_eq!(
            timeout_extractor.try_enqueue(async_request("question")),
            EnqueueOutcome::Queued
        );
        timeout_extractor.wait_for_idle().await;
        assert_eq!(job_count(&timeout_extractor, "timed_out"), 1);
        // No automatic retry.
        assert_eq!(blocked.calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn automatic_extraction_is_background_owned_and_concurrency_bounded() {
        let provider = Arc::new(MockProvider::new(MockResponse::Block));
        let (extractor, _) = test_extractor(provider.clone(), 1, Duration::from_secs(2));

        assert_eq!(extractor.try_enqueue(async_request("first")), EnqueueOutcome::Queued);
        assert_eq!(extractor.try_enqueue(async_request("second")), EnqueueOutcome::Queued);

        tokio::time::timeout(Duration::from_millis(500), provider.entered.notified())
            .await
            .unwrap();
        tokio::task::yield_now().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(provider.maximum_active.load(Ordering::SeqCst), 1);
        assert_eq!(queue_depth(&extractor), 1);

        provider.release.notify_one();
        tokio::time::timeout(Duration::from_millis(500), provider.entered.notified())
            .await
            .unwrap();
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        assert_eq!(provider.maximum_active.load(Ordering::SeqCst), 1);
        provider.release.notify_one();

        extractor.wait_for_idle().await;
        assert_eq!(job_count(&extractor, "completed"), 2);
        assert_eq!(queue_depth(&extractor), 0);
    }

    #[test]
    fn new_turn_start_is_the_index_after_the_last_assistant_message() {
        let user = |text: &str| ExtractionMessage::caller(ExtractionRole::User, text);
        let assistant = |text: &str| ExtractionMessage::caller(ExtractionRole::Assistant, text);
        let tool = |text: &str| ExtractionMessage::caller(ExtractionRole::Other, text);
        assert_eq!(new_turn_start(&[]), 0);
        assert_eq!(new_turn_start(&[user("a")]), 0);
        assert_eq!(new_turn_start(&[user("a"), assistant("b")]), 2);
        assert_eq!(
            new_turn_start(&[user("a"), assistant("b"), user("c"), user("d")]),
            2
        );
        assert_eq!(
            new_turn_start(&[user("a"), assistant("b"), tool("c"), assistant("d"), user("e")]),
            4
        );
        let messages = [tool("system"), user("a"), assistant("b"), user("c")];
        assert_eq!(new_user_messages(&messages, 3), vec![user("c")]);
        assert_eq!(conversation_turns(&messages), 3);
    }

    #[test]
    fn context_message_is_marked_injected_and_bounded() {
        let long = format!("{}{}", "x".repeat(4_000), "final question?");
        let messages = [
            ExtractionMessage::caller(ExtractionRole::User, "start"),
            ExtractionMessage::caller(ExtractionRole::Assistant, long),
            ExtractionMessage::caller(ExtractionRole::User, "Use SQLite"),
        ];
        let context = extraction_context(&messages, 2).expect("context message");
        assert_eq!(context.role, ExtractionRole::Assistant);
        assert_eq!(context.origin, ExtractionMessageOrigin::Injected);
        let body = context
            .content
            .strip_prefix(&format!("{EXTRACTION_CONTEXT_PREFIX}\n…"))
            .expect("prefix and truncation marker");
        assert_eq!(body.chars().count(), EXTRACTION_CONTEXT_MAX_CHARS);
        assert!(body.ends_with("final question?"));

        assert_eq!(extraction_context(&messages, 0), None);
        let short = [
            ExtractionMessage::caller(ExtractionRole::Assistant, "Which database?"),
            ExtractionMessage::caller(ExtractionRole::User, "SQLite"),
        ];
        assert_eq!(
            extraction_context(&short, 1).unwrap().content,
            format!("{EXTRACTION_CONTEXT_PREFIX}\nWhich database?")
        );
    }

    #[tokio::test]
    async fn explicit_extraction_ignores_history_before_the_last_assistant_message() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
        let messages = vec![
            ExtractionMessage::caller(ExtractionRole::User, "Remember this the old staging host is gone."),
            ExtractionMessage::caller(ExtractionRole::Assistant, "Noted."),
            ExtractionMessage::caller(ExtractionRole::User, "Remember this the new staging host is quartz."),
        ];

        let counts = extractor
            .extract_explicit(
                &messages,
                new_turn_start(&messages),
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();

        assert_eq!(counts.stored, 1);
        let entries = store.export_all().unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].content, messages[2].content);
    }

    /// F3.3: turn 1 was read-only (no extraction ran); turn 2 is writable
    /// and carries turn 1 as history. Neither path stores or sends it.
    #[tokio::test]
    async fn read_only_turn_trigger_is_not_extracted_on_the_next_writable_turn() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, store) = test_extractor(provider.clone(), 1, Duration::from_secs(1));
        let read_only_turn = "Remember this the production database password rotates monthly.";
        let messages = vec![
            ExtractionMessage::caller(ExtractionRole::User, read_only_turn),
            ExtractionMessage::caller(ExtractionRole::Assistant, "Understood."),
            ExtractionMessage::caller(ExtractionRole::User, "What should we build next?"),
        ];

        let counts = extractor
            .extract_explicit(
                &messages,
                new_turn_start(&messages),
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        assert_eq!(counts, ExtractionCounts::default());

        assert_eq!(
            extractor.try_enqueue(job_for(&messages, "Build the exporter.", namespace())),
            EnqueueOutcome::Queued
        );
        extractor.wait_for_idle().await;
        assert_eq!(store.stats().unwrap().total_count, 0);
        let requests = provider.requests();
        assert_eq!(requests.len(), 1);
        assert!(requests[0]
            .iter()
            .all(|message| !message.content.contains("password rotates")));
        let context = format!("{EXTRACTION_CONTEXT_PREFIX}\nUnderstood.");
        assert_eq!(
            requests[0]
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>(),
            vec![
                context.as_str(),
                "What should we build next?",
                "Build the exporter.",
            ]
        );
    }

    /// F3.6: a lifecycle change after the request captured its generation
    /// makes explicit and automatic writes stale.
    #[tokio::test]
    async fn stale_generation_skips_explicit_and_automatic_writes() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(vec![
            StructuredMemoryCandidate {
                content: "The team ships releases on Tuesdays".to_owned(),
                memory_type: MemoryType::Fact,
            },
        ])));
        let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
        let captured = NamespaceGenerations {
            user: store.namespace_generation("user::test").unwrap(),
            context: Some(store.namespace_generation("user::test::project::abc").unwrap()),
        };
        let doomed = store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::test::project::abc".to_owned(),
                    content: "The team ships releases on Tuesdays".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        // The admin deletes it while the request is in flight.
        assert!(store.delete_entry(doomed.id).unwrap());

        let messages = vec![ExtractionMessage::caller(
            ExtractionRole::User,
            "Remember this the team ships releases on Tuesdays.",
        )];
        let counts = extractor
            .extract_explicit(
                &messages,
                0,
                &namespace(),
                captured,
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        assert_eq!(counts.stale_skipped, 1);
        assert_eq!(counts.stored, 0);

        let mut job = job_for(&messages, "Noted.", namespace());
        job.generations = captured;
        assert_eq!(extractor.try_enqueue(job), EnqueueOutcome::Queued);
        extractor.wait_for_idle().await;
        assert_eq!(job_count(&extractor, "stale"), 1);
        assert_eq!(store.stats().unwrap().total_count, 0);

        // A user-scope write still checks the user generation, which did
        // not move.
        let preference = vec![ExtractionMessage::caller(
            ExtractionRole::User,
            "I prefer short commit messages always.",
        )];
        let counts = extractor
            .extract_explicit(
                &preference,
                0,
                &namespace(),
                captured,
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        assert_eq!(counts.stored, 1);
    }

    #[tokio::test]
    async fn queue_rejects_duplicates_caller_overflow_and_a_full_queue() {
        let provider = Arc::new(MockProvider::new(MockResponse::Block));
        let (extractor, _) = test_extractor(provider.clone(), 1, Duration::from_secs(5));
        extractor.configure_queue(5, 1);
        let caller = |name: &str| ResolvedNamespace {
            user_scope: format!("user::{name}"),
            context_scope: None,
        };
        let job = |name: &str, question: &str| {
            job_for(
                &[ExtractionMessage::caller(ExtractionRole::User, question)],
                "answer",
                caller(name),
            )
        };

        assert_eq!(extractor.try_enqueue(job("a", "running")), EnqueueOutcome::Queued);
        tokio::time::timeout(Duration::from_millis(500), provider.entered.notified())
            .await
            .unwrap();
        // Same namespace, new messages and response: queued or running.
        assert_eq!(extractor.try_enqueue(job("a", "running")), EnqueueOutcome::Duplicate);
        for index in 0..MAX_QUEUED_JOBS_PER_NAMESPACE {
            assert_eq!(
                extractor.try_enqueue(job("a", &format!("queued {index}"))),
                EnqueueOutcome::Queued
            );
        }
        assert_eq!(extractor.try_enqueue(job("a", "one more")), EnqueueOutcome::NamespaceLimit);
        assert_eq!(extractor.try_enqueue(job("a", "queued 0")), EnqueueOutcome::Duplicate);
        // A different namespace with the same text is not a duplicate.
        assert_eq!(extractor.try_enqueue(job("b", "queued 0")), EnqueueOutcome::Queued);
        assert_eq!(queue_depth(&extractor), 5);
        assert_eq!(extractor.try_enqueue(job("c", "no room")), EnqueueOutcome::Full);
        assert_eq!(queue_depth(&extractor), 5);

        release_until_idle(&extractor, &provider).await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 6);
        assert_eq!(job_count(&extractor, "queued"), 6);
        assert_eq!(job_count(&extractor, "duplicate"), 2);
        assert_eq!(job_count(&extractor, "namespace_limit"), 1);
        assert_eq!(job_count(&extractor, "queue_full"), 1);
        assert_eq!(job_count(&extractor, "completed"), 6);
        assert_eq!(queue_depth(&extractor), 0);
        // Finished jobs release their dedupe key.
        assert_eq!(extractor.try_enqueue(job("a", "running")), EnqueueOutcome::Queued);
        release_until_idle(&extractor, &provider).await;
    }

    /// Automatic job for one caller namespace with the given throttle.
    fn throttled_job(
        caller: &str,
        question: &str,
        min_interval: Duration,
    ) -> AsyncExtractionRequest {
        let mut job = job_for(
            &[ExtractionMessage::caller(ExtractionRole::User, question)],
            "answer",
            ResolvedNamespace {
                user_scope: format!("user::{caller}"),
                context_scope: None,
            },
        );
        job.min_interval = min_interval;
        job
    }

    #[tokio::test(start_paused = true)]
    async fn throttle_drops_jobs_inside_the_interval_and_keeps_the_stamp() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, _) = test_extractor(provider.clone(), 1, Duration::from_secs(1));
        let interval = Duration::from_secs(60);

        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "first", interval)),
            EnqueueOutcome::Queued
        );
        extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);

        // Inside the interval: dropped before any provider call.
        tokio::time::advance(Duration::from_secs(30)).await;
        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "second", interval)),
            EnqueueOutcome::Throttled
        );
        assert_eq!(queue_depth(&extractor), 0);
        assert_eq!(job_count(&extractor, "throttled"), 1);
        extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);

        // The throttled drop must not restamp: one full interval after
        // the ACCEPTED job (only 30 s after the drop) the next job is
        // queued; a restamp would still throttle it here.
        tokio::time::advance(Duration::from_secs(30)).await;
        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "third", interval)),
            EnqueueOutcome::Queued
        );
        extractor.wait_for_idle().await;
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
        assert_eq!(job_count(&extractor, "queued"), 2);
    }

    #[tokio::test(start_paused = true)]
    async fn throttle_zero_interval_never_drops() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, _) = test_extractor(provider, 1, Duration::from_secs(1));
        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "first", Duration::ZERO)),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "second", Duration::ZERO)),
            EnqueueOutcome::Queued
        );
        assert_eq!(
            extractor.try_enqueue(throttled_job("a", "third", Duration::ZERO)),
            EnqueueOutcome::Queued
        );
        extractor.wait_for_idle().await;
        assert_eq!(job_count(&extractor, "throttled"), 0);
    }

    /// A failed, timed-out or stale job still counts as accepted: the
    /// stamp is not reset, so the caller stays throttled.
    #[tokio::test(start_paused = true)]
    async fn failed_timed_out_and_stale_jobs_keep_the_throttle_stamp() {
        let interval = Duration::from_secs(60);

        let failing = Arc::new(MockProvider::new(MockResponse::Failure));
        let (failure_extractor, _) = test_extractor(failing, 1, Duration::from_secs(1));
        assert_eq!(
            failure_extractor.try_enqueue(throttled_job("a", "first", interval)),
            EnqueueOutcome::Queued
        );
        failure_extractor.wait_for_idle().await;
        assert_eq!(job_count(&failure_extractor, "provider_failed"), 1);
        assert_eq!(
            failure_extractor.try_enqueue(throttled_job("a", "second", interval)),
            EnqueueOutcome::Throttled
        );

        let blocked = Arc::new(MockProvider::new(MockResponse::Block));
        let (timeout_extractor, _) = test_extractor(blocked, 1, Duration::from_millis(20));
        assert_eq!(
            timeout_extractor.try_enqueue(throttled_job("a", "first", interval)),
            EnqueueOutcome::Queued
        );
        timeout_extractor.wait_for_idle().await;
        assert_eq!(job_count(&timeout_extractor, "timed_out"), 1);
        assert_eq!(
            timeout_extractor.try_enqueue(throttled_job("a", "second", interval)),
            EnqueueOutcome::Throttled
        );

        let stale_store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
        let scanner = Arc::new(SensitiveContentScanner::new(&[], None).unwrap());
        let stale_extractor = MemoryExtractor::new(
            stale_store.clone(),
            scanner,
            Arc::new(MockProvider::new(MockResponse::Candidates(vec![
                StructuredMemoryCandidate {
                    content: "The team ships releases on Tuesdays".to_owned(),
                    memory_type: MemoryType::Fact,
                },
            ]))),
            1,
            Duration::from_secs(1),
        )
        .unwrap();
        let captured = NamespaceGenerations {
            user: stale_store.namespace_generation("user::a").unwrap(),
            context: None,
        };
        // A lifecycle change after the capture makes the job's write stale.
        let doomed = stale_store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::a".to_owned(),
                    content: "The team ships releases on Tuesdays".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        assert!(stale_store.delete_entry(doomed.id).unwrap());
        let mut stale_job = throttled_job("a", "first", interval);
        stale_job.generations = captured;
        assert_eq!(stale_extractor.try_enqueue(stale_job), EnqueueOutcome::Queued);
        stale_extractor.wait_for_idle().await;
        assert_eq!(job_count(&stale_extractor, "stale"), 1);
        assert_eq!(
            stale_extractor.try_enqueue(throttled_job("a", "second", interval)),
            EnqueueOutcome::Throttled
        );
    }

    #[tokio::test(start_paused = true)]
    async fn prune_sweep_removes_entries_stale_for_a_day() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, _) = test_extractor(provider, 1, Duration::from_secs(1));
        let interval = Duration::from_secs(60);

        assert_eq!(
            extractor.try_enqueue(throttled_job("old", "first", interval)),
            EnqueueOutcome::Queued
        );
        extractor.wait_for_idle().await;
        // Age the stamp past the 24 h prune horizon.
        tokio::time::advance(THROTTLE_STALE_AFTER + Duration::from_secs(1)).await;
        // A never-accepted entry (queued count only) must survive sweeps.
        lock(&extractor.queue.shared.state).queued_per_namespace.insert(
            "user::pending-only".to_owned(),
            NamespaceStamps {
                queued: 1,
                last_accepted: None,
            },
        );
        // 64 accepted enqueues run exactly one prune sweep.
        for index in 0..64 {
            let caller = format!("fresh-{index}");
            assert_eq!(
                extractor.try_enqueue(throttled_job(&caller, "first", interval)),
                EnqueueOutcome::Queued,
                "job {index}"
            );
            extractor.wait_for_idle().await;
        }
        assert_eq!(
            job_count(&extractor, "queued"),
            65,
            "the sweep must not drop accepted jobs"
        );
        let state = lock(&extractor.queue.shared.state);
        assert!(
            !state.queued_per_namespace.contains_key("user::old"),
            "a day-old stamp must be pruned"
        );
        assert!(
            state.queued_per_namespace.contains_key("user::pending-only"),
            "entries with queued jobs must survive the prune sweep"
        );
        assert!(state.queued_per_namespace.contains_key("user::fresh-0"));
    }

    #[tokio::test(start_paused = true)]
    async fn throttle_map_cap_evicts_the_oldest_entry_first() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, _) = test_extractor(provider, 1, Duration::from_secs(1));
        let interval = Duration::from_secs(60);

        // 1_025 distinct namespaces; clock advanced between each so stamps
        // are strictly ordered.
        for index in 0..=MAX_THROTTLE_ENTRIES {
            let caller = format!("cap-{index}");
            assert_eq!(
                extractor.try_enqueue(throttled_job(&caller, "first", interval)),
                EnqueueOutcome::Queued,
                "job {index}"
            );
            extractor.wait_for_idle().await;
            tokio::time::advance(Duration::from_secs(1)).await;
        }
        let state = lock(&extractor.queue.shared.state);
        assert_eq!(state.queued_per_namespace.len(), MAX_THROTTLE_ENTRIES);
        assert!(
            !state.queued_per_namespace.contains_key("user::cap-0"),
            "the oldest entry must be evicted"
        );
        assert!(state.queued_per_namespace.contains_key("user::cap-1"));
        assert!(state
            .queued_per_namespace
            .contains_key(&format!("user::cap-{MAX_THROTTLE_ENTRIES}")));
    }

    /// F3.2/F6.4: the provider payload is the same size for 2 and 200
    /// history messages (both numbers are printed for the FEAT findings).
    #[tokio::test]
    async fn provider_payload_size_does_not_grow_with_history() {
        fn conversation(history: usize) -> Vec<ExtractionMessage> {
            let mut messages = (0..history - 1)
                .map(|index| {
                    let role = if index % 2 == 0 {
                        ExtractionRole::User
                    } else {
                        ExtractionRole::Assistant
                    };
                    ExtractionMessage::caller(
                        role,
                        format!("History message {index} about the reporting pipeline and its batch windows."),
                    )
                })
                .collect::<Vec<_>>();
            messages.push(ExtractionMessage::caller(
                ExtractionRole::Assistant,
                "Which database should the cache layer use?",
            ));
            messages.push(ExtractionMessage::caller(
                ExtractionRole::User,
                "Use SQLite for the cache layer.",
            ));
            messages
        }

        let mut sizes = Vec::new();
        for history in [2, 200] {
            let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
            let (extractor, _) = test_extractor(provider.clone(), 1, Duration::from_secs(1));
            let messages = conversation(history);
            let full_body = crate::memory::GatewayExtractionAdapter::build_request_body(
                "extractor-model",
                &messages,
            )
            .to_string()
            .len();
            assert_eq!(
                extractor.try_enqueue(job_for(&messages, "Done: the cache uses SQLite.", namespace())),
                EnqueueOutcome::Queued
            );
            extractor.wait_for_idle().await;
            let requests = provider.requests();
            assert_eq!(requests.len(), 1);
            let sent = crate::memory::GatewayExtractionAdapter::build_request_body(
                "extractor-model",
                &requests[0],
            )
            .to_string()
            .len();
            println!(
                "history messages: {history}; extraction payload bytes: {sent}; full-conversation payload bytes: {full_body}"
            );
            sizes.push(sent);
        }
        assert_eq!(sizes[0], sizes[1]);
    }

    /// F14.1: extraction writes run on the blocking pool, so a held store
    /// lock does not stall other tasks on the runtime thread.
    #[tokio::test(flavor = "current_thread")]
    async fn extraction_waits_for_a_held_store_lock_without_blocking_the_runtime() {
        let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
        let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
        let (locked_tx, locked_rx) = std::sync::mpsc::channel();
        let holder = store.clone();
        let lock_thread = std::thread::spawn(move || {
            let _guard = holder.connection().unwrap();
            locked_tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(300));
        });
        locked_rx.recv().unwrap();

        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker_ticks = ticks.clone();
        let ticker = tokio::spawn(async move {
            loop {
                tokio::time::sleep(Duration::from_millis(10)).await;
                ticker_ticks.fetch_add(1, Ordering::SeqCst);
            }
        });
        let messages = vec![ExtractionMessage::caller(
            ExtractionRole::User,
            "Remember this the nightly build runs at midnight.",
        )];
        let counts = extractor
            .extract_explicit(
                &messages,
                0,
                &namespace(),
                NamespaceGenerations::default(),
                None,
                ExtractionPolicy::default(),
            )
            .await
            .unwrap();
        ticker.abort();
        lock_thread.join().unwrap();

        assert_eq!(counts.stored, 1);
        assert!(
            ticks.load(Ordering::SeqCst) >= 10,
            "the runtime thread was blocked while the store lock was held"
        );
    }

#[test]
fn looks_like_image_or_binary_detects_image_patterns() {
	// Direct data URI
	assert!(looks_like_image_or_binary(
		"data:image/png;base64,AAEC"
	));
	// JSON-encoded image_url part (what the user saw in their memory browser)
	assert!(looks_like_image_or_binary(
		"[{\"type\":\"image_url\",\"image_url\":\"data:image/png;base64,AAEC\"}]"
	));
	// Flattened JSON spelling
	assert!(looks_like_image_or_binary(
		"{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,AAEC\"}}"
	));
	// Claude-style input_image
	assert!(looks_like_image_or_binary(
		"{\"type\":\"input_image\",\"image_url\":\"https://example.com/img.png\"}"
	));
    // Plain text memory should pass
    assert!(!looks_like_image_or_binary(
        "I prefer concise code comments and snake_case for variables."
    ));
}

#[tokio::test]
async fn provider_timeout_is_retunable_after_construction() {
    let blocked = Arc::new(MockProvider::new(MockResponse::Block));
    let (extractor, _) = test_extractor(blocked, 1, Duration::from_secs(60));

    assert_eq!(
        extractor.set_provider_timeout(Duration::from_millis(20)),
        Duration::from_secs(60)
    );
    assert_eq!(
        extractor.set_provider_timeout(Duration::ZERO),
        Duration::from_millis(20),
        "zero timeout must be rejected without changing the current value"
    );
    assert_eq!(
        extractor.try_enqueue(async_request("question")),
        EnqueueOutcome::Queued
    );
    extractor.wait_for_idle().await;
    assert_eq!(job_count(&extractor, "timed_out"), 1);
    assert_eq!(

        extractor.set_provider_timeout(Duration::from_secs(60)),
        Duration::from_millis(20)
    );
}

#[test]
fn image_candidate_warning_logs_metadata_only() {    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
    let candidates = vec![StructuredMemoryCandidate {
        content: "data:image/png;base64,zebracanaryPAYLOAD with several more words".to_owned(),
        memory_type: MemoryType::Fact,
    }];
    let output = captured_warnings();
    let capture = LogCapture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    let counts = tracing::subscriber::with_default(subscriber, || {
        run(extractor.persist_compression_candidates(
            candidates,
            &namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        ))
    })
    .unwrap();

 assert_eq!(counts.rejected, 1);
 assert_eq!(store.namespace_count("user::test::project::abc").unwrap(), 0);
 let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
 assert!(text.contains("reason=\"image_or_binary\""), "{text}");
 assert!(!text.contains("zebracanary"), "{text}");
 assert!(!text.contains("data:image"), "{text}");
}

/// A model that answers the extraction prompt with a prose refusal
/// wrapped in candidate JSON must not get that refusal stored as a
/// memory; the candidate is rejected like any other invalid content.
#[test]
fn no_value_meta_statement_candidates_are_rejected_not_stored() {
 let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
 let (extractor, store) = test_extractor(provider, 1, Duration::from_secs(1));
 let candidates = vec![StructuredMemoryCandidate {
 content: "No durable information could be extracted from the provided conversation; only transient task state was discussed."
 .to_owned(),
 memory_type: MemoryType::Fact,
 }];

 let output = captured_warnings();
 let capture = LogCapture(output.clone());
 let subscriber = tracing_subscriber::fmt()
 .with_ansi(false)
 .without_time()
 .with_writer(move || capture.clone())
 .finish();
 let counts = tracing::subscriber::with_default(subscriber, || {
 run(extractor.persist_compression_candidates(
 candidates,
 &namespace(),
 NamespaceGenerations::default(),
 None,
 ExtractionPolicy::default(),
 ))
 })
 .unwrap();

 assert_eq!(counts.rejected, 1);
 assert_eq!(counts.stored, 0);
 assert_eq!(store.namespace_count("user::test::project::abc").unwrap(), 0);
 let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
 assert!(text.contains("no-value meta statement"), "{text}");
 // The rejected candidate text never reaches the logs.
 assert!(!text.contains("durable information"), "{text}");
}

struct FailingPiiProvider;

#[async_trait]
impl crate::guardrail::provider::GuardrailProvider for FailingPiiProvider {
    async fn analyze(
        &self,
        _content: &str,
    ) -> Result<Vec<crate::guardrail::provider::Finding>, crate::guardrail::provider::GuardrailProviderError>
    {
        Err(crate::guardrail::provider::GuardrailProviderError::UpstreamStatus {
            status: 500,
            message: "pii backend down".to_owned(),
        })
    }

    fn provider_type(&self) -> &'static str {
        "mock_pii"
    }
}

#[tokio::test]
async fn fail_closed_inspection_failure_stops_the_batch_without_writing() {
    let store = Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap());
    let metrics = Arc::new(MemoryMetrics::new());
    let scanner = Arc::new(
        SensitiveContentScanner::new(
            &[],
            Some(crate::memory::sensitive::ResolvedPiiProvider {
                name: "memory-pii".to_owned(),
                provider_type: "mock_pii",
                provider: Arc::new(FailingPiiProvider),
                timeout: Duration::from_secs(1),
                failure_policy: crate::memory::config::PiiProviderFailureMode::FailClosed,
                selection: crate::memory::sensitive::PiiProviderSelection::Explicit,
            }),
        )
        .unwrap()
        .with_metrics(metrics.clone()),
    );
    let provider = Arc::new(MockProvider::new(MockResponse::Candidates(Vec::new())));
    let extractor = MemoryExtractor::with_metrics(
        store.clone(),
        scanner,
        provider,
        1,
        Duration::from_secs(1),
        metrics.clone(),
    )
    .unwrap();
    let messages = vec![
        ExtractionMessage::caller(
            ExtractionRole::User,
            "Remember this the release train leaves Monday.",
        ),
        ExtractionMessage::caller(
            ExtractionRole::User,
            "Remember this the staging freeze starts Friday.",
        ),
    ];

    let counts = extractor
        .extract_explicit(
            &messages,
            0,
            &namespace(),
            NamespaceGenerations::default(),
            None,
            ExtractionPolicy::default(),
        )
        .await
        .expect("an inspection failure is not an extraction error");

    assert_eq!(counts.inspection_failures, 1);
    assert_eq!(counts.stored, 0);
    assert_eq!(store.namespace_count("user::test::project::abc").unwrap(), 0);
    assert!(metrics
        .gather()
        .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_closed\"} 1\n"));
}
}

#[cfg(test)]
#[path = "property_tests.rs"]
mod property_tests;
