//! Opt-in background consolidation of near-duplicate and contradictory memories.
//!
//! The engine groups active entries within a namespace deterministically, asks
//! the extraction provider for strict-JSON merge/supersede/keep decisions, and
//! applies each merge transactionally. Grouping and parsing are pure functions;
//! provider failure or invalid decisions skip a batch before writes. A write
//! failure after prior decisions is reported with the actual committed counts.

use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use super::extractor::{
    ExtractionMessage, ExtractionRole, MemoryExtractionProvider, MemoryExtractionProviderRequest,
};
use super::sensitive::{SensitiveContentScanner, SensitiveScanOptions};
use super::store::MemoryStore;
use super::validation::{is_no_value_meta_statement, validate_memory_content, MemoryContentError};
use super::vector_worker::{VectorJob, VectorJobSender};
use super::{
    spawn_store_task, MemoryEntry, MemoryError, MemoryType, MEMORY_EXTRACTION_INTERNAL_TAG,
};

/// Maximum entries sent to the provider in one consolidation batch.
const MAX_ENTRIES_PER_PROVIDER_CALL: usize = 40;

/// Minimum normalized token-set similarity for two entries to group.
const SIMILARITY_THRESHOLD: f64 = 0.6;

/// Maximum entries examined per namespace in one pass.
const MAX_ENTRIES_PER_NAMESPACE: usize = 1_000;

/// Errors produced while parsing consolidation decisions.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ConsolidationError {
    #[error("consolidation decisions are not valid JSON")]
    MalformedJson,
    #[error("consolidation decision {index} does not match the required schema")]
    SchemaMismatch { index: usize },
    #[error("consolidation decision {index} references an unknown entry id")]
    UnknownId { index: usize },
}

/// One provider decision about a candidate group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// Fold every source into one new entry superseding them all.
    Merge {
        source_ids: Vec<Uuid>,
        merged_content: String,
    },
    /// Mark one entry as superseded by another active entry.
    Supersede {
        superseded_id: Uuid,
        superseded_by_id: Uuid,
    },
    /// Leave the entry untouched.
    Keep { id: Uuid },
}

/// Strictly-typed provider decision as returned in JSON.
#[derive(Debug, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
enum RawDecision {
    Merge {
        source_ids: Vec<String>,
        merged_content: String,
    },
    Supersede {
        superseded_id: String,
        superseded_by_id: String,
    },
    Keep {
        id: String,
    },
}

/// Counts recorded for one consolidation pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidationCounts {
    pub merged: u32,
    pub superseded: u32,
    pub kept: u32,
    pub skipped_batches: u32,
    pub provider_errors: u32,
    /// Merge and supersede decisions not written because one of their
    /// entries was edited, deleted or superseded during the provider call.
    #[serde(default)]
    pub stale_decisions: u32,
    /// No-value meta statements ("nothing could be extracted ...") that
    /// earlier extraction runs stored before the validation rule existed;
    /// deleted without a provider call.
    #[serde(default)]
    pub pruned: u32,
}

/// Live progress counters for one running pass, shared with the job
/// registry so the admin status endpoint can observe namespaces and
/// batches as they complete without touching pass internals (C9: the
/// counters carry no memory content).
#[derive(Debug, Default)]
pub struct ConsolidationProgress {
    namespaces_total: AtomicU64,
    namespaces_done: AtomicU64,
    batches_total: AtomicU64,
    batches_done: AtomicU64,
    provider_errors: AtomicU64,
    skipped_batches: AtomicU64,
    /// Provider failures per content-free error class.
    provider_error_classes: std::sync::Mutex<std::collections::BTreeMap<String, u64>>,
    /// Trace id of the most recent provider failure that carried one.
    last_provider_error_trace_id: std::sync::Mutex<Option<String>>,
}

impl ConsolidationProgress {
    /// Provider failure counts per error class, in class-name order.
    pub fn provider_error_classes(&self) -> Vec<(String, u64)> {
        self.provider_error_classes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(class, count)| (class.clone(), *count))
            .collect()
    }

    /// Trace id of the most recent provider failure that carried one.
    pub fn last_provider_error_trace_id(&self) -> Option<String> {
        self.last_provider_error_trace_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn record_provider_error(&self, class: &str, trace_id: Option<&str>) {
        *self
            .provider_error_classes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(class.to_owned())
            .or_insert(0) += 1;
        if let Some(trace_id) = trace_id {
            *self
                .last_provider_error_trace_id
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(trace_id.to_owned());
        }
    }

    /// Content-free snapshot of the counters for status reporting.
    pub fn snapshot(&self) -> ConsolidationProgressSnapshot {
        ConsolidationProgressSnapshot {
            namespaces_total: self.namespaces_total.load(Ordering::SeqCst),
            namespaces_done: self.namespaces_done.load(Ordering::SeqCst),
            batches_total: self.batches_total.load(Ordering::SeqCst),
            batches_done: self.batches_done.load(Ordering::SeqCst),
            provider_errors: self.provider_errors.load(Ordering::SeqCst),
            skipped_batches: self.skipped_batches.load(Ordering::SeqCst),
        }
    }

    fn set_namespaces_total(&self, total: u64) {
        self.namespaces_total.store(total, Ordering::SeqCst);
    }

    fn finish_namespace(&self) {
        self.namespaces_done.fetch_add(1, Ordering::SeqCst);
    }

    fn add_batches(&self, batches: u64) {
        self.batches_total.fetch_add(batches, Ordering::SeqCst);
    }

    fn finish_batch(&self, provider_error: bool, skipped: bool) {
        self.batches_done.fetch_add(1, Ordering::SeqCst);
        if provider_error {
            self.provider_errors.fetch_add(1, Ordering::SeqCst);
        }
        if skipped {
            self.skipped_batches.fetch_add(1, Ordering::SeqCst);
        }
    }
}

/// Immutable, content-free copy of [`ConsolidationProgress`] counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ConsolidationProgressSnapshot {
    pub namespaces_total: u64,
    pub namespaces_done: u64,
    pub batches_total: u64,
    pub batches_done: u64,
    pub provider_errors: u64,
    pub skipped_batches: u64,
}

/// Group active entries into provider-call batches.
///
/// Entries are bucketed by namespace and memory type, then chained into groups
/// with a fixed normalized token-set similarity rule. Groups holding two or
/// more entries are near-duplicate batches; singletons are returned as
/// one-entry "kept" groups so callers can account for them. Pure: no I/O and
/// no provider involvement.
pub fn group_candidates(entries: &[MemoryEntry]) -> Vec<Vec<MemoryEntry>> {
    let mut buckets: Vec<(String, MemoryType, Vec<usize>)> = Vec::new();
    for (position, entry) in entries.iter().enumerate() {
        let index = match buckets.iter().position(|(namespace, memory_type, _)| {
            namespace == &entry.namespace && *memory_type == entry.memory_type
        }) {
            Some(index) => index,
            None => {
                buckets.push((entry.namespace.clone(), entry.memory_type, Vec::new()));
                buckets.len() - 1
            }
        };
        buckets[index].2.push(position);
    }
    buckets.sort_by(|left, right| {
        left.0
            .cmp(&right.0)
            .then_with(|| memory_type_rank(left.1).cmp(&memory_type_rank(right.1)))
    });

    let mut groups = Vec::new();
    for (_, _, positions) in buckets {
        let mut remaining: Vec<usize> = positions;
        // Preserve input order inside each bucket so grouping is deterministic.
        remaining.sort_unstable();
        while !remaining.is_empty() {
            let first = remaining[0];
            let mut group = vec![first];
            let mut rest = Vec::with_capacity(remaining.len() - 1);
            for &candidate in &remaining[1..] {
                if normalized_similarity(&entries[first].content, &entries[candidate].content)
                    >= SIMILARITY_THRESHOLD
                {
                    group.push(candidate);
                } else {
                    rest.push(candidate);
                }
            }
            remaining = rest;
            groups.push(
                group
                    .into_iter()
                    .map(|position| entries[position].clone())
                    .collect::<Vec<_>>(),
            );
        }
    }
    groups
}

fn memory_type_rank(memory_type: MemoryType) -> u8 {
    match memory_type {
        MemoryType::Preference => 0,
        MemoryType::Fact => 1,
        MemoryType::Context => 2,
        MemoryType::Decision => 3,
    }
}

/// Normalized token-set similarity on lowercased alphanumeric tokens.
fn normalized_similarity(left: &str, right: &str) -> f64 {
    let left_tokens = normalized_tokens(left);
    let right_tokens = normalized_tokens(right);
    if left_tokens.is_empty() || right_tokens.is_empty() {
        return 0.0;
    }
    let shared = left_tokens.intersection(&right_tokens).count();
    shared as f64 / (left_tokens.len() + right_tokens.len() - shared) as f64
}

fn normalized_tokens(content: &str) -> HashSet<String> {
    content
        .split(|character: char| !character.is_ascii_alphanumeric())
        .filter(|token| !token.is_empty())
        .map(|token| token.to_ascii_lowercase())
        .collect()
}

/// Parse provider output into decisions, accepting only strict JSON.
///
/// Every referenced id must appear in `valid_ids`; malformed JSON, unknown
/// schema shapes, and unknown ids are errors so the caller skips the batch.
pub fn parse_decisions(
    json: &str,
    valid_ids: &HashSet<Uuid>,
) -> Result<Vec<Decision>, ConsolidationError> {
    let raw = serde_json::from_str::<Vec<serde_json::Value>>(json)
        .map_err(|_| ConsolidationError::MalformedJson)?;
    let mut decisions = Vec::with_capacity(raw.len());
    for (index, value) in raw.iter().enumerate() {
        if !value.is_object() {
            return Err(ConsolidationError::SchemaMismatch { index });
        }
        let decision = match serde_json::from_value::<RawDecision>(value.clone()) {
            Ok(raw) => raw,
            Err(_) => return Err(ConsolidationError::SchemaMismatch { index }),
        };
        let decision = match decision {
            RawDecision::Merge {
                source_ids,
                merged_content,
            } => {
                let mut ids = Vec::with_capacity(source_ids.len());
                for id in &source_ids {
                    ids.push(
                        parse_valid_id(id, valid_ids)
                            .ok_or(ConsolidationError::UnknownId { index })?,
                    );
                }
                if ids.is_empty() || merged_content.trim().is_empty() {
                    return Err(ConsolidationError::SchemaMismatch { index });
                }
                Decision::Merge {
                    source_ids: ids,
                    merged_content,
                }
            }
            RawDecision::Supersede {
                superseded_id,
                superseded_by_id,
            } => Decision::Supersede {
                superseded_id: parse_valid_id(&superseded_id, valid_ids)
                    .ok_or(ConsolidationError::UnknownId { index })?,
                superseded_by_id: parse_valid_id(&superseded_by_id, valid_ids)
                    .ok_or(ConsolidationError::UnknownId { index })?,
            },
            RawDecision::Keep { id } => Decision::Keep {
                id: parse_valid_id(&id, valid_ids)
                    .ok_or(ConsolidationError::UnknownId { index })?,
            },
        };
        decisions.push(decision);
    }
    Ok(decisions)
}

fn parse_valid_id(raw: &str, valid_ids: &HashSet<Uuid>) -> Option<Uuid> {
    let id = Uuid::parse_str(raw).ok()?;
    valid_ids.contains(&id).then_some(id)
}

/// Inputs for one consolidation pass over every namespace.
#[derive(Clone)]
pub struct ConsolidationContext {
    pub store: Arc<MemoryStore>,
    pub provider: Arc<dyn MemoryExtractionProvider>,
    pub scanner: Arc<SensitiveContentScanner>,
    /// Vector worker queue: the merged entry is indexed and superseded
    /// sources lose their points through it (tracked and retried).
    pub vector_jobs: Option<VectorJobSender>,
    pub allow_sensitive_storage: bool,
    pub provider_name: String,
    pub model: String,
    /// Maximum batches processed concurrently within one pass
    /// (requirement 4.1).
    pub maximum_concurrent_provider_calls: usize,
    /// Outer timeout per provider call. `None` = no outer timeout, the
    /// provider enforces its own deadline.
    pub provider_timeout: Option<Duration>,
    /// Shared progress counters for the background-job status endpoint;
    /// `None` for direct callers that do not report progress.
    pub progress: Option<Arc<ConsolidationProgress>>,
}

/// Run one consolidation pass across all namespaces.
///
/// Every namespace is grouped deterministically up front (listing is
/// sequential so the snapshot of active sources is fixed before the first
/// provider call), then the disjoint batches of ALL namespaces are
/// flattened into one pass-wide bounded stream — parallelism is no longer
/// per-namespace, so many namespaces with one batch each still reach the
/// configured concurrency. Outcomes fold incrementally as each batch
/// completes, so progress counters and the error summary update per batch
/// instead of after the slowest one. Provider errors and parse failures
/// skip their batch with sanitized logging; merged content passes the
/// same sensitive scan and validation as manual creation before any store
/// write.
pub async fn run_consolidation(
    context: ConsolidationContext,
) -> Result<ConsolidationCounts, MemoryError> {
    if context.maximum_concurrent_provider_calls == 0 {
        return Err(MemoryError::Config(
            "consolidation batch concurrency must be at least 1".to_owned(),
        ));
    }
    if context.provider_timeout.is_some_and(|timeout| timeout.is_zero()) {
        return Err(MemoryError::Config(
            "consolidation provider timeout must be greater than zero".to_owned(),
        ));
    }
    let namespaces = {
        let store = Arc::clone(&context.store);
        spawn_store_task(move || store.list_namespaces()).await?
    };

    let mut counts = ConsolidationCounts::default();
    if let Some(progress) = context.progress.as_ref() {
        progress.set_namespaces_total(namespaces.len() as u64);
    }
    // Snapshot every namespace's batches before dispatching: listing is
    // sequential, so the active-source set a pass merges is fixed before
    // the first provider call and cannot shift under concurrent batches.
    let mut all_batches = Vec::new();
    // Per-namespace count of batches whose outcomes have not been folded
    // yet; a namespace finishes when its last batch outcome lands.
    let mut namespace_remaining = Vec::new();
    for namespace in namespaces {
        let namespace_name = namespace.namespace.clone();
        let mut entries = Vec::new();
        while entries.len() < MAX_ENTRIES_PER_NAMESPACE {
            let offset = entries.len();
            let page = {
                let store = Arc::clone(&context.store);
                let namespace = namespace_name.clone();
                spawn_store_task(move || {
                    store.list_entries(&namespace, MAX_ENTRIES_PER_NAMESPACE - offset, offset)
                })
                .await?
            };
        let page_len = page.entries.len();
        entries.extend(page.entries);
        if page_len < page.limit || entries.len() >= page.total_count as usize {
            break;
        }
    }
    // Prune no-value meta statements ("no durable information could be
    // extracted ...") that earlier extraction runs stored before the
    // validation rule existed. Pure store work: no provider call, and a
    // row edited since the snapshot is left untouched.
    let mut pruned_entries = Vec::new();
    entries.retain(|entry| {
        if is_no_value_meta_statement(&entry.content) {
            pruned_entries.push(entry.clone());
            false
        } else {
            true
        }
    });
    for entry in &pruned_entries {
        if prune_no_value_entry(&context, entry).await {
            counts.pruned = saturating_count(counts.pruned as usize + 1);
        }
    }
    let groups = group_candidates(&entries);
        // Reject singletons and cap oversized groups up front so the
        // per-batch work is pure dispatch; overflow entries stay untouched
        // and are accounted as kept, matching the sequential pass.
        let mut batches = Vec::new();
        for mut group in groups {
            if group.len() < 2 {
                counts.kept += 1;
                continue;
            }
            if group.len() > MAX_ENTRIES_PER_PROVIDER_CALL {
                let overflow = group.len() - MAX_ENTRIES_PER_PROVIDER_CALL;
                counts.kept = saturating_count(counts.kept as usize + overflow);
                group.truncate(MAX_ENTRIES_PER_PROVIDER_CALL);
            }
            batches.push(group);
        }
        if let Some(progress) = context.progress.as_ref() {
            progress.add_batches(batches.len() as u64);
        }
        if batches.is_empty() {
            // Nothing to dispatch for this namespace; it is done the
            // moment its (empty) batch set is folded.
            if let Some(progress) = context.progress.as_ref() {
                progress.finish_namespace();
            }
            continue;
        }
        namespace_remaining.push(AtomicU64::new(batches.len() as u64));
        let namespace_index = namespace_remaining.len() - 1;
        all_batches.extend(
            batches
                .into_iter()
                .map(move |group| (namespace_index, group)),
        );
    }
    // Pass-wide bounded parallelism (requirement 4.1): flatten the
    // disjoint batches of every namespace into one stream dispatched up
    // to `maximum_concurrent_provider_calls` at once, and fold each
    // outcome incrementally (while-next) as it completes — every
    // per-batch outcome is an additive counter so the totals match the
    // sequential pass exactly, and progress/error counters update per
    // batch instead of after the slowest one. Each outcome carries its
    // namespace index because `buffer_unordered` emits in completion
    // order, not dispatch order.
    let mut namespace_stream =
        futures::stream::iter(all_batches.into_iter().map(|(namespace_index, group)| {
            let context = &context;
            async move {
                let outcome = process_batch(context, &group).await;
                (namespace_index, outcome)
            }
        }))
        .buffer_unordered(context.maximum_concurrent_provider_calls);
    while let Some((namespace_index, outcome)) = namespace_stream.next().await {
        match outcome {
            BatchOutcome::Applied(applied) => {
                counts.merged = saturating_count(counts.merged as usize + applied.merged);
                counts.superseded =
                    saturating_count(counts.superseded as usize + applied.superseded);
                counts.kept = saturating_count(counts.kept as usize + applied.kept);
                counts.stale_decisions =
                    saturating_count(counts.stale_decisions as usize + applied.stale);
                if let Some(progress) = context.progress.as_ref() {
                    progress.finish_batch(false, false);
                }
            }
            BatchOutcome::ProviderError { class, trace_id } => {
                counts.provider_errors += 1;
                if let Some(progress) = context.progress.as_ref() {
                    progress.record_provider_error(&class, trace_id.as_deref());
                    progress.finish_batch(true, false);
                }
            }
            BatchOutcome::BatchSkipped => {
                counts.skipped_batches += 1;
                if let Some(progress) = context.progress.as_ref() {
                    progress.finish_batch(false, true);
                }
            }
        }
        // Per-namespace progress: the namespace is done when its last
        // batch outcome has been folded. The stream emits outcomes in
        // completion order, so each outcome decrements its own
        // namespace's remaining-batch counter.
        finish_namespace_outcome(&namespace_remaining, namespace_index, context.progress.as_deref());
    }
    Ok(counts)
}

/// Decrement the remaining-batch count of one namespace after an outcome
/// was folded, marking namespace progress when its last batch landed.
/// Outcome arrival order is completion order, so each folded outcome
/// consumes exactly one remaining slot of the namespace it belongs to.
fn finish_namespace_outcome(
    namespace_remaining: &[AtomicU64],
    namespace_index: usize,
    progress: Option<&ConsolidationProgress>,
) {
    let Some(remaining) = namespace_remaining.get(namespace_index) else {
        return;
    };
    if remaining.fetch_sub(1, Ordering::SeqCst) == 1 {
        if let Some(progress) = progress {
            progress.finish_namespace();
        }
    }
}

/// Delete one stored no-value meta statement and queue the removal of its
/// vector point. Returns `true` when the entry was pruned (or its vector
/// point is gone), so the caller drops it from further grouping; a row
/// that changed since the snapshot stays and returns `false`.
async fn prune_no_value_entry(context: &ConsolidationContext, entry: &MemoryEntry) -> bool {
    let store = Arc::clone(&context.store);
    let snapshot = entry.clone();
    match spawn_store_task(move || store.delete_entry_if_unchanged(&snapshot)).await {
        Ok(Some(_)) => {
            if let Some(jobs) = context.vector_jobs.as_ref() {
                jobs.enqueue(VectorJob::Delete {
                    id: entry.id,
                    namespace: entry.namespace.clone(),
                });
            }
            true
        }
        Ok(None) => false,
        Err(error) => {
            tracing::warn!(error = %error, "memory consolidation prune delete failed");
            false
        }
    }
}

enum BatchOutcome {
    Applied(AppliedCounts),
    ProviderError {
        class: String,
        trace_id: Option<String>,
    },
    BatchSkipped,
}

#[derive(Default)]
struct AppliedCounts {
    merged: usize,
    superseded: usize,
    kept: usize,
    stale: usize,
}

/// Result of writing one merge decision.
enum MergeWrite {
    /// Committed; the number of sources marked superseded.
    Applied(usize),
    /// A source changed since the batch was read; nothing was written.
    Stale,
    Failed,
}

fn saturating_count(count: usize) -> u32 {
    count.min(u32::MAX as usize) as u32
}

/// Route kind and target for the provider-failure warn line. Group mode has
/// no provider of its own (the router picks one per attempt), so it logs the
/// group name; the attempted providers are in the error summary.
fn log_route(context: &ConsolidationContext) -> (&'static str, String) {
    if context.provider_name.is_empty() {
        ("model_group", context.model.clone())
    } else {
        ("pinned", format!("{}/{}", context.provider_name, context.model))
    }
}

/// Ask the provider for decisions on one batch and apply them.
///
/// The provider returns raw decision JSON through its candidate contents (the
/// shared [`MemoryExtractionProvider`] boundary is text-in/text-out). All
/// decisions are checked before writing; if a later write fails, committed
/// decisions retain their counts and the remaining decisions are abandoned.
async fn process_batch(context: &ConsolidationContext, group: &[MemoryEntry]) -> BatchOutcome {
    let valid_ids = group.iter().map(|entry| entry.id).collect::<HashSet<_>>();
    let request = MemoryExtractionProviderRequest {
        provider: context.provider_name.clone(),
        model: context.model.clone(),
        messages: vec![ExtractionMessage::injected(
            ExtractionRole::User,
            batch_prompt(group),
        )],
        internal_tag: MEMORY_EXTRACTION_INTERNAL_TAG,
        bypass_memory: true,
    };

    let provider_call = context.provider.extract(request);
    let provider_result = match context.provider_timeout {
        Some(timeout) => tokio::time::timeout(timeout, provider_call).await,
        None => Ok(provider_call.await),
    };
    let raw_output = match provider_result {
        Err(_) => {
            let class = "consolidation_timeout";
            let (route, target) = log_route(context);
            tracing::warn!(
                error_class = %class,
                route,
                target = %target,
                error = "provider call exceeded the consolidation timeout",
                "memory consolidation provider failed"
            );
            return BatchOutcome::ProviderError {
                class: class.to_owned(),
                trace_id: None,
            };
        }
        Ok(Err(error)) => {
            // The message is sanitized by contract: adapters never include
            // conversation content.
            let class = error.error_class.unwrap_or_else(|| "other".to_owned());
            let (route, target) = log_route(context);
            tracing::warn!(
                error_class = %class,
                trace_id = ?error.trace_id,
                route,
                target = %target,
                error = %error.message,
                "memory consolidation provider failed"
            );
            return BatchOutcome::ProviderError {
                class,
                trace_id: error.trace_id,
            };
        }
        Ok(Ok(candidates)) => candidates
            .into_iter()
            .map(|candidate| candidate.content)
            .collect::<Vec<_>>()
            .join(""),
    };

    let decisions = match parse_decisions(&raw_output, &valid_ids) {
        Ok(decisions) => decisions,
        Err(error) => {
            tracing::warn!(error = %error, batch_size = group.len(), "memory consolidation decisions rejected");
            return BatchOutcome::BatchSkipped;
        }
    };

    for decision in &decisions {
        if let Decision::Merge {
            source_ids,
            merged_content,
        } = decision
        {
            if !validate_merge(context, group, source_ids, merged_content).await {
                return BatchOutcome::BatchSkipped;
            }
        }
    }

    let mut applied = AppliedCounts::default();
    for decision in decisions {
        if !apply_decision(context, group, decision, &mut applied).await {
            if applied.merged == 0 && applied.superseded == 0 && applied.kept == 0 {
                return BatchOutcome::BatchSkipped;
            }
            tracing::warn!(
                merged = applied.merged,
                superseded = applied.superseded,
                kept = applied.kept,
                "memory consolidation batch partially applied"
            );
            break;
        }
    }
    BatchOutcome::Applied(applied)
}

async fn apply_decision(
    context: &ConsolidationContext,
    group: &[MemoryEntry],
    decision: Decision,
    applied: &mut AppliedCounts,
) -> bool {
    match decision {
        Decision::Merge {
            source_ids,
            merged_content,
        } => match apply_merge(context, group, &source_ids, &merged_content).await {
            MergeWrite::Applied(marked) => {
                applied.merged += 1;
                applied.superseded += marked;
            }
            MergeWrite::Stale => applied.stale += 1,
            MergeWrite::Failed => return false,
        },
        Decision::Supersede {
            superseded_id,
            superseded_by_id,
        } => {
            let find = |id: Uuid| group.iter().find(|entry| entry.id == id).cloned();
            let (Some(superseded), Some(superseded_by)) =
                (find(superseded_id), find(superseded_by_id))
            else {
                tracing::warn!("memory consolidation supersede has invalid entries");
                return false;
            };
            // Checked against the batch snapshot in the write transaction:
            // an admin change made during the provider call wins.
            let marked = match spawn_store_task({
                let store = Arc::clone(&context.store);
                let superseded = superseded.clone();
                move || store.mark_superseded_if_unchanged(&superseded, &superseded_by)
            })
            .await
            {
                Ok(Some(marked)) => marked,
                Ok(None) => {
                    tracing::info!(
                        "memory consolidation supersede skipped: an entry changed during the provider call"
                    );
                    applied.stale += 1;
                    return true;
                }
                Err(_) => {
                    tracing::warn!("memory consolidation supersede failed");
                    return false;
                }
            };
            applied.superseded += marked;
            if marked != 0 {
                enqueue_vector_delete(context, &superseded);
            }
        }
        Decision::Keep { id } => {
            if group.iter().any(|entry| entry.id == id) {
                applied.kept += 1;
            }
        }
    }
    true
}

/// Validate a merge before any batch write.
async fn validate_merge(
    context: &ConsolidationContext,
    group: &[MemoryEntry],
    source_ids: &[Uuid],
    merged_content: &str,
) -> bool {
    let sources = source_ids
        .iter()
        .filter_map(|id| group.iter().find(|entry| &entry.id == id))
        .collect::<Vec<_>>();
    if sources.len() != source_ids.len()
        || sources.is_empty()
        || source_ids.iter().collect::<HashSet<_>>().len() != source_ids.len()
    {
        tracing::warn!("memory consolidation merge has invalid sources");
        return false;
    }
    let namespace = &sources[0].namespace;
    let memory_type = sources[0].memory_type;
    if sources
        .iter()
        .any(|entry| &entry.namespace != namespace || entry.memory_type != memory_type)
    {
        tracing::warn!("memory consolidation merge mixes namespaces or types");
        return false;
    }
	match validate_memory_content(merged_content) {
		Ok(()) => {}
		Err(MemoryContentError::TooFewWords { .. }) => {
			tracing::warn!("memory consolidation merged content is below minimum word count");
			return false;
		}
		Err(MemoryContentError::NoValueMeta) => {
			tracing::warn!("memory consolidation merged content is a no-value meta statement");
			return false;
		}
		Err(MemoryContentError::TooShort { .. } | MemoryContentError::TooLong { .. }) => {
			tracing::warn!("memory consolidation merged content has invalid length");
			return false;
		}
	}
    let scan = match context
        .scanner
        .scan_with_options(
            merged_content,
            SensitiveScanOptions {
                allow_sensitive_storage: context.allow_sensitive_storage,
            },
        )
        .await
    {
        Ok(scan) => scan,
        Err(_) => {
            tracing::warn!("memory consolidation sensitive scan failed");
            return false;
        }
    };
    if scan.contains_sensitive {
        tracing::warn!("memory consolidation merged content rejected as sensitive");
        return false;
    }
    true
}

/// Persist one prevalidated merge atomically and update vectors.
///
/// `Applied` carries the number of sources marked superseded. The store
/// helper's transaction requires every source UPDATE to affect exactly one
/// row (or the whole merge rolls back), so a successful commit marks
/// exactly `source_ids.len()` rows. The sources are checked against the
/// batch snapshot in that transaction: one edited, deleted or superseded
/// during the provider call makes the merge `Stale`.
async fn apply_merge(
    context: &ConsolidationContext,
    group: &[MemoryEntry],
    source_ids: &[Uuid],
    merged_content: &str,
) -> MergeWrite {
    let Some(first) = group.iter().find(|entry| entry.id == source_ids[0]) else {
        return MergeWrite::Failed;
    };
    let namespace = first.namespace.clone();
    let memory_type = first.memory_type;
    let merged = {
        let store = Arc::clone(&context.store);
        let content = merged_content.to_owned();
        let sources = source_ids
            .iter()
            .filter_map(|id| group.iter().find(|entry| entry.id == *id).cloned())
            .collect::<Vec<_>>();
        match spawn_store_task(move || {
            store.create_merged_entry_if_sources_unchanged(
                &namespace,
                &content,
                memory_type,
                &sources,
            )
        })
        .await
        {
            Ok(Some(merged)) => merged,
            Ok(None) => {
                tracing::info!(
                    "memory consolidation merge skipped: a source changed during the provider call"
                );
                return MergeWrite::Stale;
            }
            Err(_) => {
                tracing::warn!("memory consolidation merge write failed");
                return MergeWrite::Failed;
            }
        }
    };
    if let Some(jobs) = context.vector_jobs.as_ref() {
        jobs.enqueue(VectorJob::Index(merged.id));
    }
    for id in source_ids {
        if let Some(source) = group.iter().find(|entry| entry.id == *id) {
            enqueue_vector_delete(context, source);
        }
    }
    MergeWrite::Applied(source_ids.len())
}

/// Queue the point delete of a superseded source (superseded entries are
/// not vector-eligible).
fn enqueue_vector_delete(context: &ConsolidationContext, source: &MemoryEntry) {
    if let Some(jobs) = context.vector_jobs.as_ref() {
        jobs.enqueue(VectorJob::Delete {
            id: source.id,
            namespace: source.namespace.clone(),
        });
    }
}

/// Render one batch as compact JSON for the provider prompt.
///
/// Content is embedded because the provider must see it to merge; this is the
/// same data the extraction path already sends to the configured provider.
fn batch_prompt(group: &[MemoryEntry]) -> String {
    let entries = group
        .iter()
        .map(|entry| {
            serde_json::json!({
                "id": entry.id.to_string(),
                "content": entry.content,
            })
        })
        .collect::<Vec<_>>();
    serde_json::json!({
        "entries": entries,
        "instructions": "Decide for each entry group: merge near-duplicates into one entry, \
    supersede contradictions, or keep. Respond ONLY as a JSON array of decisions: \
    [{\"action\":\"merge\",\"source_ids\":[...],\"merged_content\":\"...\"}, \
    {\"action\":\"supersede\",\"superseded_id\":\"...\",\"superseded_by_id\":\"...\"}, \
    {\"action\":\"keep\",\"id\":\"...\"}]",
    })
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::memory::extractor::MemoryExtractionProviderError;
    use crate::memory::store::NewMemoryEntry;
    use crate::memory::StructuredMemoryCandidate;

    fn entry(id: u128, namespace: &str, memory_type: MemoryType, content: &str) -> MemoryEntry {
        let now = chrono::Utc::now();
        MemoryEntry {
            id: Uuid::from_u128(id),
            namespace: namespace.to_owned(),
            content: content.to_owned(),
            memory_type,
            relevance_score: 1.0,
            created_at: now,
            last_accessed_at: now,
            access_count: 0,
            source_request_id: None,
            updated_at: None,
            superseded_by: None,
        }
    }

    #[test]
    fn near_duplicates_in_same_namespace_and_type_group() {
        let entries = vec![
            entry(
                1,
                "user::a",
                MemoryType::Fact,
                "The deploy target is fly.io eu-west",
            ),
            entry(
                2,
                "user::a",
                MemoryType::Fact,
                "The deploy target is fly.io eu-west region",
            ),
            entry(
                3,
                "user::a",
                MemoryType::Fact,
                "Rust is the primary language",
            ),
        ];
        let groups = group_candidates(&entries);
        assert_eq!(groups.len(), 2);
        let batch = groups
            .iter()
            .find(|group| group.len() == 2)
            .expect("near-duplicates must form one batch");
        assert_eq!(batch[0].id, Uuid::from_u128(1));
        assert_eq!(batch[1].id, Uuid::from_u128(2));
    }

    #[test]
    fn different_type_or_namespace_never_group() {
        let entries = vec![
            entry(
                1,
                "user::a",
                MemoryType::Fact,
                "The deploy target is fly.io eu-west",
            ),
            entry(
                2,
                "user::a",
                MemoryType::Preference,
                "The deploy target is fly.io eu-west",
            ),
            entry(
                3,
                "user::b",
                MemoryType::Fact,
                "The deploy target is fly.io eu-west",
            ),
        ];
        let groups = group_candidates(&entries);
        assert_eq!(groups.len(), 3);
        assert!(groups.iter().all(|group| group.len() == 1));
    }

    #[test]
    fn grouping_is_deterministic_across_runs() {
        let entries = vec![
            entry(1, "user::a", MemoryType::Fact, "alpha beta gamma delta"),
            entry(2, "user::a", MemoryType::Fact, "alpha beta gamma epsilon"),
            entry(
                3,
                "user::a",
                MemoryType::Fact,
                "unrelated single entry here",
            ),
        ];
        let first = group_candidates(&entries);
        let second = group_candidates(&entries);
        assert_eq!(first, second);
    }

    fn valid_ids(ids: &[u128]) -> HashSet<Uuid> {
        ids.iter().map(|&id| Uuid::from_u128(id)).collect()
    }

    #[test]
    fn parse_accepts_merge_supersede_and_keep() {
        let ids = valid_ids(&[1, 2, 3]);
        let json = format!(
            "[{{\"action\":\"merge\",\"source_ids\":[\"{}\",\"{}\"],\"merged_content\":\"combined\"}}, \
             {{\"action\":\"supersede\",\"superseded_id\":\"{}\",\"superseded_by_id\":\"{}\"}}, \
             {{\"action\":\"keep\",\"id\":\"{}\"}}]",
            Uuid::from_u128(1),
            Uuid::from_u128(2),
            Uuid::from_u128(3),
            Uuid::from_u128(1),
            Uuid::from_u128(2),
        );
        let decisions = parse_decisions(&json, &ids).unwrap();
        assert_eq!(
            decisions,
            vec![
                Decision::Merge {
                    source_ids: vec![Uuid::from_u128(1), Uuid::from_u128(2)],
                    merged_content: "combined".to_owned(),
                },
                Decision::Supersede {
                    superseded_id: Uuid::from_u128(3),
                    superseded_by_id: Uuid::from_u128(1),
                },
                Decision::Keep {
                    id: Uuid::from_u128(2),
                },
            ]
        );
    }

    #[test]
    fn parse_rejects_malformed_json_and_wrong_schema() {
        let ids = valid_ids(&[1]);
        assert_eq!(
            parse_decisions("not json", &ids).unwrap_err(),
            ConsolidationError::MalformedJson
        );
        let wrong_schema = format!(
            "[{{\"action\":\"vanish\",\"id\":\"{}\"}}]",
            Uuid::from_u128(1)
        );
        assert_eq!(
            parse_decisions(&wrong_schema, &ids).unwrap_err(),
            ConsolidationError::SchemaMismatch { index: 0 }
        );
    }

    #[test]
    fn parse_rejects_unknown_ids() {
        let ids = valid_ids(&[1]);
        let unknown = format!(
            "[{{\"action\":\"keep\",\"id\":\"{}\"}}]",
            Uuid::from_u128(99)
        );
        assert_eq!(
            parse_decisions(&unknown, &ids).unwrap_err(),
            ConsolidationError::UnknownId { index: 0 }
        );
        let unparseable = "[{\"action\":\"keep\",\"id\":\"zero\"}]";
        assert_eq!(
            parse_decisions(unparseable, &ids).unwrap_err(),
            ConsolidationError::UnknownId { index: 0 }
        );
    }

    #[test]
    fn parse_rejects_empty_merge_sources_and_blank_content() {
        let ids = valid_ids(&[1]);
        let no_sources = "[{\"action\":\"merge\",\"source_ids\":[],\"merged_content\":\"x\"}]";
        assert_eq!(
            parse_decisions(no_sources, &ids).unwrap_err(),
            ConsolidationError::SchemaMismatch { index: 0 }
        );
        let blank = format!(
            "[{{\"action\":\"merge\",\"source_ids\":[\"{}\"],\"merged_content\":\"   \"}}]",
            Uuid::from_u128(1)
        );
        assert_eq!(
            parse_decisions(&blank, &ids).unwrap_err(),
            ConsolidationError::SchemaMismatch { index: 0 }
        );
    }

    /// Fake provider returning fixed candidate contents; records call count
    /// and the largest message payload seen (mirrors extractor.rs fakes).
    struct FakeConsolidationProvider {
        contents: std::sync::Mutex<Vec<String>>,
        fail: bool,
        /// Answer each call with one merge decision covering the batch's own
        /// entry ids, so multi-batch fixtures work under any dispatch order.
        merge_all: bool,
        calls: AtomicUsize,
        max_payload_entries: AtomicUsize,
    }

    impl FakeConsolidationProvider {
        fn decisions(raw_json: String) -> Self {
            Self {
                contents: std::sync::Mutex::new(vec![raw_json]),
                fail: false,
                merge_all: false,
                calls: AtomicUsize::new(0),
                max_payload_entries: AtomicUsize::new(0),
            }
        }

        fn merging() -> Self {
            Self {
                contents: std::sync::Mutex::new(Vec::new()),
                fail: false,
                merge_all: true,
                calls: AtomicUsize::new(0),
                max_payload_entries: AtomicUsize::new(0),
            }
        }

        fn failing() -> Self {
            Self {
                contents: std::sync::Mutex::new(Vec::new()),
                fail: true,
                merge_all: false,
                calls: AtomicUsize::new(0),
                max_payload_entries: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl MemoryExtractionProvider for FakeConsolidationProvider {
        async fn extract(
            &self,
            request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            assert_eq!(request.internal_tag, MEMORY_EXTRACTION_INTERNAL_TAG);
            assert!(request.bypass_memory);
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err(MemoryExtractionProviderError::new(
                    "mock consolidation provider unavailable",
                ));
            }
            let payload: serde_json::Value =
                serde_json::from_str(&request.messages[0].content).unwrap();
            let entries = payload["entries"].as_array().unwrap();
            let size = entries.len();
            self.max_payload_entries.fetch_max(size, Ordering::SeqCst);
            if self.merge_all {
                let source_ids = entries
                    .iter()
                    .map(|entry| entry["id"].as_str().unwrap().to_owned())
                    .collect::<Vec<_>>();
                let decision = serde_json::json!([{
                    "action": "merge",
                    "source_ids": source_ids,
                    "merged_content": "Deployments run on fly.io in eu-west.",
                }])
                .to_string();
                return Ok(vec![StructuredMemoryCandidate {
                    content: decision,
                    memory_type: MemoryType::Fact,
                }]);
            }
            Ok(self
                .contents
                .lock()
                .unwrap()
                .iter()
                .map(|content| StructuredMemoryCandidate {
                    content: content.clone(),
                    memory_type: MemoryType::Fact,
                })
                .collect())
        }
    }

    async fn test_context(
        provider: Arc<FakeConsolidationProvider>,
        vector_jobs: Option<VectorJobSender>,
    ) -> (ConsolidationContext, Arc<MemoryStore>) {
        test_context_with_concurrency(provider, vector_jobs, 1).await
    }

    async fn test_context_with_concurrency(
        provider: Arc<dyn MemoryExtractionProvider>,
        vector_jobs: Option<VectorJobSender>,
        max_concurrent_batches: usize,
    ) -> (ConsolidationContext, Arc<MemoryStore>) {
        let store = Arc::new(MemoryStore::new(std::path::Path::new(":memory:")).unwrap());
        let scanner = Arc::new(SensitiveContentScanner::new(&[], None).unwrap());
        let context = ConsolidationContext {
            store: store.clone(),
            provider: provider as Arc<dyn MemoryExtractionProvider>,
            scanner,
            vector_jobs,
            allow_sensitive_storage: false,
            provider_name: "internal-provider".to_owned(),
            model: "consolidator-model".to_owned(),
            maximum_concurrent_provider_calls: max_concurrent_batches,
            provider_timeout: Some(Duration::from_secs(2)),
            progress: None,
        };
        (context, store)
    }

    /// Seed two active near-duplicate entries directly into the store.
    async fn seed_near_duplicates(store: &MemoryStore) -> (Uuid, Uuid) {
        let first = store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::test".to_owned(),
                    content: "The deploy target is fly.io eu-west".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        let second = store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::test".to_owned(),
                    content: "The deploy target is fly.io eu-west region".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        (first.id, second.id)
    }

    fn merge_decisions_json(sources: &[Uuid]) -> String {
        let ids = sources
            .iter()
            .map(|id| format!("\"{id}\""))
            .collect::<Vec<_>>()
            .join(",");
        format!(
            "[{{\"action\":\"merge\",\"source_ids\":[{ids}],\"merged_content\":\"Deployments run on fly.io in eu-west.\"}}]"
        )
    }

    #[tokio::test]
    async fn happy_path_merges_duplicates_and_supersedes_sources() {
        let provider = Arc::new(FakeConsolidationProvider::decisions(String::new()));
        let (jobs, mut queued) = VectorJobSender::detached();
        let (mut context, store) = test_context(provider.clone(), Some(jobs)).await;
        let (first, second) = seed_near_duplicates(&store).await;

        // The provider sees the batch and answers with a merge decision.
        *provider.contents.lock().unwrap() = vec![merge_decisions_json(&[first, second])];
        let counts = run_consolidation(context.clone()).await.unwrap();

        assert_eq!(counts.merged, 1);
        assert_eq!(counts.superseded, 2);
        assert_eq!(counts.kept, 0);
        assert_eq!(counts.skipped_batches, 0);
        assert_eq!(counts.provider_errors, 0);

        let active = store.list_entries("user::test", 10, 0).unwrap();
        assert_eq!(active.entries.len(), 1);
        assert_eq!(
            active.entries[0].content,
            "Deployments run on fly.io in eu-west."
        );
        let archived = store
            .list_entries_with_superseded("user::test", 10, 0, true)
            .unwrap();
        assert_eq!(archived.entries.len(), 3);
        for source in [first, second] {
            let entry = store.get_entry_by_id(source).unwrap().unwrap();
            assert_eq!(entry.superseded_by, Some(active.entries[0].id));
        }

        // The vector worker queue got the merged index plus both source deletes.
        let mut jobs = Vec::new();
        while let Ok(job) = queued.try_recv() {
            jobs.push(job);
        }
        let delete = |id: Uuid| VectorJob::Delete {
            id,
            namespace: "user::test".to_owned(),
        };
        assert_eq!(
            jobs,
            vec![
                VectorJob::Index(active.entries[0].id),
                delete(first),
                delete(second)
            ]
        );

        context.provider = Arc::new(FakeConsolidationProvider::failing());
    }

    /// Holds each call until a permit is released, then answers with
    /// `decisions`.
    struct GatedConsolidationProvider {
        decisions: std::sync::Mutex<String>,
        entered: tokio::sync::Notify,
        release: tokio::sync::Semaphore,
    }

    #[async_trait]
    impl MemoryExtractionProvider for GatedConsolidationProvider {
        async fn extract(
            &self,
            _request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            self.entered.notify_one();
            self.release.acquire().await.unwrap().forget();
            Ok(vec![StructuredMemoryCandidate {
                content: self.decisions.lock().unwrap().clone(),
                memory_type: MemoryType::Fact,
            }])
        }
    }

    #[tokio::test]
    async fn admin_edits_during_the_provider_call_make_its_decisions_stale() {
        let provider = Arc::new(GatedConsolidationProvider {
            decisions: std::sync::Mutex::new(String::new()),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Semaphore::new(0),
        });
        let (jobs, mut queued) = VectorJobSender::detached();
        let (context, store) =
            test_context_with_concurrency(provider.clone(), Some(jobs), 1).await;
        let seed = |content: &str| {
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::test".to_owned(),
                        content: content.to_owned(),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap()
                .id
        };
        let merge_a = seed("The deploy target is fly.io eu-west");
        let merge_b = seed("The deploy target is fly.io eu-west region");
        let old = seed("The deploy target is fly.io eu-west zone");
        let new = seed("The deploy target is fly.io eu-west cluster");
        *provider.decisions.lock().unwrap() = format!(
            "[{{\"action\":\"merge\",\"source_ids\":[\"{merge_a}\",\"{merge_b}\"],\
             \"merged_content\":\"Deployments run on fly.io in eu-west.\"}},\
             {{\"action\":\"supersede\",\"superseded_id\":\"{old}\",\"superseded_by_id\":\"{new}\"}}]"
        );

        let pass = tokio::spawn(run_consolidation(context.clone()));
        provider.entered.notified().await;
        // An admin edits a merge source and the superseding entry while the
        // provider holds the batch.
        let edited_source = "The deploy target is fly.io eu-west region two";
        store
            .update_entry(merge_b, edited_source, "fact")
            .unwrap()
            .unwrap();
        store
            .update_entry(new, "The deploy target is fly.io eu-west cluster b", "fact")
            .unwrap()
            .unwrap();
        provider.release.add_permits(1);
        let counts = pass.await.unwrap().unwrap();

        assert_eq!(counts.stale_decisions, 2);
        assert_eq!(
            (counts.merged, counts.superseded, counts.skipped_batches),
            (0, 0, 0)
        );
        let active = store.list_entries("user::test", 10, 0).unwrap();
        assert_eq!(active.entries.len(), 4, "nothing was merged or superseded");
        assert_eq!(
            store.get_entry_by_id(merge_b).unwrap().unwrap().content,
            edited_source,
            "the edit stands"
        );
        assert!(queued.try_recv().is_err(), "stale decisions queue no vector work");

        // The same decisions on unchanged entries are written.
        provider.release.add_permits(1);
        let counts = run_consolidation(context).await.unwrap();
        assert_eq!(counts.stale_decisions, 0);
        assert_eq!((counts.merged, counts.superseded), (1, 3));
        for (id, by_merge) in [(merge_a, true), (merge_b, true), (old, false)] {
            let superseded_by = store.get_entry_by_id(id).unwrap().unwrap().superseded_by;
            if by_merge {
                assert!(superseded_by.is_some_and(|by| by != new));
            } else {
                assert_eq!(superseded_by, Some(new));
            }
        }
    }

    #[tokio::test]
    async fn provider_error_skips_batch_and_continues_other_namespaces() {
        let provider = Arc::new(FakeConsolidationProvider::failing());
        let (context, store) = test_context(provider.clone(), None).await;
        let (first, _second) = seed_near_duplicates(&store).await;
        store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::other".to_owned(),
                    content: "Completely different project context entry".to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.provider_errors, 1);
        assert_eq!(counts.skipped_batches, 0);
        assert_eq!(counts.kept, 1);
        // Nothing changed in the failing namespace.
        assert!(store.get_entry_by_id(first).unwrap().is_some());
        assert_eq!(
            store
                .list_entries("user::test", 10, 0)
                .unwrap()
                .entries
                .len(),
            2
        );
        assert_eq!(provider.calls(), 1);
    }

    #[tokio::test]
    async fn malformed_decisions_skip_the_batch() {
        let provider = Arc::new(FakeConsolidationProvider::decisions("not json".to_owned()));
        let (context, store) = test_context(provider, None).await;
        seed_near_duplicates(&store).await;

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.skipped_batches, 1);
        assert_eq!(counts.merged, 0);
        assert_eq!(
            store
                .list_entries("user::test", 10, 0)
                .unwrap()
                .entries
                .len(),
            2
        );
    }

    #[tokio::test]
    async fn sensitive_merged_content_is_skipped() {
        let provider = Arc::new(FakeConsolidationProvider::decisions(String::new()));
        let (mut context, store) = test_context(provider.clone(), None).await;
        let (first, second) = seed_near_duplicates(&store).await;
        *provider.contents.lock().unwrap() = vec![format!(
            "[{{\"action\":\"merge\",\"source_ids\":[\"{first}\",\"{second}\"],\"merged_content\":\"The api key is sk-abcdefghijklmnopqrst\"}}]"
        )];

        let counts = run_consolidation(context.clone()).await.unwrap();

        assert_eq!(counts.skipped_batches, 1);
        assert_eq!(counts.merged, 0);
        assert_eq!(
            store
                .list_entries("user::test", 10, 0)
                .unwrap()
                .entries
                .len(),
            2
        );
        assert!(store
            .get_entry_by_id(first)
            .unwrap()
            .unwrap()
            .superseded_by
            .is_none());

        // allow_sensitive_storage bypasses the scan and the merge applies.
        context.allow_sensitive_storage = true;
        let counts = run_consolidation(context).await.unwrap();
        assert_eq!(counts.merged, 1);
    }

#[tokio::test]
async fn single_word_merged_content_is_skipped() {
    let provider = Arc::new(FakeConsolidationProvider::decisions(String::new()));
    let (context, store) = test_context(provider.clone(), None).await;
    let (first, second) = seed_near_duplicates(&store).await;
    *provider.contents.lock().unwrap() = vec![format!(
        "[{{\"action\":\"merge\",\"source_ids\":[\"{first}\",\"{second}\"],\"merged_content\":\"sufficiently-long-single-word\"}}]"
    )];

    let counts = run_consolidation(context).await.unwrap();

    assert_eq!(counts.skipped_batches, 1);
    assert_eq!(counts.merged, 0);
    assert_eq!(
        store
            .list_entries("user::test", 10, 0)
            .unwrap()
            .entries
            .len(),
        2
    );
    assert!(store
        .get_entry_by_id(first)
        .unwrap()
        .unwrap()
        .superseded_by
        .is_none());
}

/// Legacy no-value meta statements stored before the validation rule are
/// deleted by a pass without any provider call, and their vector points
/// are queued for removal.
#[tokio::test]
async fn pass_prunes_stored_no_value_meta_statements() {
    let provider = Arc::new(FakeConsolidationProvider::decisions("[]".to_owned()));
    let (jobs, mut queued) = VectorJobSender::detached();
    let (context, store) = test_context(provider.clone(), Some(jobs)).await;
    let junk = [
        "No durable information could be extracted from the provided conversation; only transient task state was discussed.",
        "Nothing worth remembering was found in the provided conversation.",
    ]
    .map(|content| {
        store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::test".to_owned(),
                    content: content.to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap()
            .id
    });
    let keeper = seed_near_duplicates(&store).await;

    let counts = run_consolidation(context).await.unwrap();

    assert_eq!(counts.pruned, 2);
    // The only provider call is the legitimate near-duplicate batch of
    // the two keeper entries; pruning itself never dispatches.
    assert_eq!(provider.calls(), 1);
    assert_eq!(provider.max_payload_entries.load(Ordering::SeqCst), 2);
    for id in junk {
        assert!(store.get_entry_by_id(id).unwrap().is_none());
    }
    // Real entries are untouched.
    for id in [keeper.0, keeper.1] {
        assert!(store.get_entry_by_id(id).unwrap().is_some());
    }
    let mut deletes = Vec::new();
    while let Ok(job) = queued.try_recv() {
        if let VectorJob::Delete { id, .. } = job {
            deletes.push(id);
        }
    }
    assert_eq!(deletes.len(), 2, "{deletes:?}");
    assert!(deletes.iter().all(|id| junk.contains(id)));
}

/// A no-value meta statement edited during the pass is not deleted.
#[tokio::test]
async fn prune_leaves_entries_edited_during_the_pass() {
    let provider = Arc::new(FakeConsolidationProvider::decisions("[]".to_owned()));
    let (context, store) = test_context(provider, None).await;
    let junk_id = store
        .store_entry(
            NewMemoryEntry {
                namespace: "user::test".to_owned(),
                content: "No durable information could be extracted from this conversation."
                    .to_owned(),
                memory_type: MemoryType::Fact,
                source_request_id: None,
            },
            None,
        )
        .unwrap()
        .id;

    // Simulate the race directly: the snapshot no longer matches the row
    // by the time the checked delete runs.
    let snapshot = store.get_entry_by_id(junk_id).unwrap().unwrap();
    store
        .update_entry(junk_id, "The deploy target is fly.io eu-west", "fact")
        .unwrap()
        .unwrap();
    assert_eq!(store.delete_entry_if_unchanged(&snapshot).unwrap(), None);
    assert!(store.get_entry_by_id(junk_id).unwrap().is_some());
    drop(context);
}

    #[tokio::test]
    async fn batches_are_capped_at_forty_entries_per_provider_call() {
        let provider = Arc::new(FakeConsolidationProvider::decisions("[]".to_owned()));
        let (context, store) = test_context(provider.clone(), None).await;
        for index in 0..45 {
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::cap".to_owned(),
                        content: format!("Shared alpha beta gamma token number {index}"),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap();
        }

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(provider.calls(), 1);
        assert_eq!(
            provider.max_payload_entries.load(Ordering::SeqCst),
            MAX_ENTRIES_PER_PROVIDER_CALL
        );
        // One capped batch (provider answered []) plus the five overflow
        // entries fall outside the cap and are accounted as kept.
        assert_eq!(counts.kept, 5);
        assert_eq!(counts.skipped_batches, 0);
    }

    #[tokio::test]
    async fn namespaces_beyond_the_list_limit_are_fully_paginated() {
        // MAX_LIST_LIMIT clamps every list_entries page to 200 rows; a
        // near-duplicate pair seeded as the two oldest entries lands on the
        // second page (listing is created_at DESC). Without pagination the pair
        // is never listed, never grouped, and the provider is never called.
        let provider = Arc::new(FakeConsolidationProvider::decisions(String::new()));
        let (context, store) = test_context(provider.clone(), None).await;

        let base = 1_700_000_000i64;
        let filler_count = crate::memory::store::MAX_LIST_LIMIT;
        for index in 0..filler_count {
            store
                .store_entry(
                    MemoryEntry {
                        id: Uuid::from_u128(1_000 + index as u128),
                        namespace: "user::paged".to_owned(),
                        content: format!("omega{index} sigma{index} tau{index} rho{index}"),
                        memory_type: MemoryType::Fact,
                        relevance_score: 1.0,
                        created_at: chrono::DateTime::<chrono::Utc>::from_timestamp(
                            base + index as i64,
                            0,
                        )
                        .unwrap(),
                        last_accessed_at: chrono::DateTime::<chrono::Utc>::from_timestamp(
                            base + index as i64,
                            0,
                        )
                        .unwrap(),
                        access_count: 0,
                        source_request_id: None,
                        updated_at: None,
                        superseded_by: None,
                    },
                    None,
                )
                .unwrap();
        }
        let pair_base = base - 10;
        let mut pair_ids = Vec::new();
        for offset in 0..2 {
            let content = if offset == 0 {
                "The deploy target is fly.io eu-west".to_owned()
            } else {
                "The deploy target is fly.io eu-west region".to_owned()
            };
            let entry = store
                .store_entry(
                    MemoryEntry {
                        id: Uuid::from_u128(2_000 + offset),
                        namespace: "user::paged".to_owned(),
                        content,
                        memory_type: MemoryType::Fact,
                        relevance_score: 1.0,
                        created_at: chrono::DateTime::<chrono::Utc>::from_timestamp(
                            pair_base - offset as i64,
                            0,
                        )
                        .unwrap(),
                        last_accessed_at: chrono::DateTime::<chrono::Utc>::from_timestamp(
                            pair_base - offset as i64,
                            0,
                        )
                        .unwrap(),
                        access_count: 0,
                        source_request_id: None,
                        updated_at: None,
                        superseded_by: None,
                    },
                    None,
                )
                .unwrap();
            pair_ids.push(entry.id);
        }

        *provider.contents.lock().unwrap() = vec![merge_decisions_json(&pair_ids)];
        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(
            provider.calls(),
            1,
            "the second-page pair must reach the provider"
        );
        assert_eq!(counts.merged, 1);
        assert_eq!(counts.superseded, 2);
        // The dissimilar fillers stay kept (one group each); the pair was merged.
        assert_eq!(counts.kept as usize, filler_count);
        let active = store.list_entries("user::paged", 10, 0).unwrap();
        assert_eq!(active.total_count, 201);
    }

    #[tokio::test]
    async fn batch_with_any_invalid_merge_is_skipped_before_writes() {
        // The whole decision set is validated before any write: a valid merge
        // followed by an invalid (sensitive) merge must skip the batch with
        // nothing persisted, not apply the first merge and then stop.
        let provider = Arc::new(FakeConsolidationProvider::decisions(String::new()));
        let (context, store) = test_context(provider.clone(), None).await;
        let (first, second) = seed_near_duplicates(&store).await;
        // A second near-duplicate pair in another namespace shares the batch?
        // No: batches never mix namespaces, so put both decisions in one batch
        // by making the single group's decision list contain two merges: one
        // valid for the real pair and one whose sources are the same pair but
        // with sensitive merged content.
        let ids = [first, second];
        let id_list = ids
            .iter()
            .map(|id| format!("\"{id}\""))
            .collect::<Vec<_>>()
            .join(",");
        *provider.contents.lock().unwrap() = vec![format!(
        "[{{\"action\":\"merge\",\"source_ids\":[{id_list}],\"merged_content\":\"Deployments run on fly.io in eu-west.\"}}, \
          {{\"action\":\"merge\",\"source_ids\":[{id_list}],\"merged_content\":\"The api key is sk-abcdefghijklmnopqrst\"}}]"
    )];

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.skipped_batches, 1);
        assert_eq!(counts.merged, 0);
        assert_eq!(counts.superseded, 0);
        assert_eq!(
            store
                .list_entries("user::test", 10, 0)
                .unwrap()
                .entries
                .len(),
            2
        );
        assert!(store
            .get_entry_by_id(first)
            .unwrap()
            .unwrap()
            .superseded_by
            .is_none());
    }

    /// Seed `pairs` disjoint near-duplicate pairs in one namespace so a single
    /// pass dispatches `pairs` independent batches. Every pair carries unique
    /// anchor tokens (`kappa{i}`/`omega{i}`); cross-pair token-set similarity
    /// lands at 3/7 < 0.6, well below the grouping threshold, while the pair
    /// itself stays at 5/6 >= 0.6.
    async fn seed_multi_namespace_fixture(store: &MemoryStore, pairs: usize) {
        for index in 0..pairs {
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::parallel".to_owned(),
                        content: format!("deploy target follows kappa{index} omega{index}"),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap();
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: "user::parallel".to_owned(),
                        content: format!("deploy target follows kappa{index} omega{index} note"),
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap();
        }
    }

/// Capture the store state the namespace must reach after the pass: one
/// active merged entry per seeded pair, both sources superseded by it.
/// The merged entry's fresh UUID is normalized to a fixed marker so id
/// generation cannot change the comparison across runs; rows are sorted
/// by content so completion order cannot change it either. Each state
/// row pairs the merged content with the normalized contents of exactly
/// the two sources it superseded, so a wrong source-to-merge association
/// (one batch's decision applied to another batch's entries) fails the
/// comparison instead of hiding behind identical merged contents.
async fn snapshot_store_state(
    store: &MemoryStore,
    pairs: usize,
) -> Vec<(String, String)> {
    let active = store.list_entries("user::parallel", 1000, 0).unwrap();
    assert_eq!(active.entries.len(), pairs);
    let archived = store
        .list_entries_with_superseded("user::parallel", 1000, 0, true)
        .unwrap();
    assert_eq!(archived.entries.len(), 3 * pairs);
    let mut state = Vec::new();
    for merged in &active.entries {
        let mut sources = archived
            .entries
            .iter()
            .filter(|entry| entry.superseded_by == Some(merged.id))
            .collect::<Vec<_>>();
        assert_eq!(sources.len(), 2, "each pair must supersede both sources");
        sources.sort_by(|left, right| left.content.cmp(&right.content));
        let source_key = sources
            .iter()
            .map(|entry| normalize_snapshot_content(&entry.content))
            .collect::<Vec<_>>()
            .join(" | ");
        state.push((normalize_snapshot_content(&merged.content), source_key));
    }
    state.sort();
    // Every merged entry must own a distinct source pair; duplicate keys
    // mean two merges claimed the same sources (wrong association).
    let mut distinct = state.clone();
    distinct.dedup();
    assert_eq!(distinct.len(), state.len(), "source pairs must be distinct");
    state
}

/// Whitespace-normalized comparison form of stored content: trims and
/// collapses runs of whitespace so only real content differences — not
/// incidental spacing — can change a snapshot comparison.
fn normalize_snapshot_content(content: &str) -> String {
    content.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[tokio::test]
async fn output_is_identical_at_concurrency_one_and_four() {
    // Requirement 4.2: the same multi-batch fixture must produce identical
    // final store state and pass counts at concurrency 1 and 4.
    let pair_count = 8;
    let mut results = Vec::new();
    for concurrency in [1usize, 4] {
        let provider = Arc::new(FakeConsolidationProvider::merging());
        let (context, store) =
            test_context_with_concurrency(provider.clone(), None, concurrency).await;
        seed_multi_namespace_fixture(&store, pair_count).await;
        let counts = run_consolidation(context).await.unwrap();
        let state = snapshot_store_state(&store, pair_count).await;
        results.push((counts, state, provider.calls()));
    }

    let (sequential_counts, sequential_state, sequential_calls) = results.remove(0);
    let (parallel_counts, parallel_state, parallel_calls) = results.remove(0);
    assert_eq!(sequential_counts, parallel_counts);
    assert_eq!(sequential_state, parallel_state);
    assert_eq!(sequential_calls, pair_count);
    assert_eq!(parallel_calls, pair_count);
    assert_eq!(sequential_counts.merged, pair_count as u32);
    assert_eq!(sequential_counts.superseded, 2 * pair_count as u32);

    // Overlap assertions with a coordinated provider: at concurrency 4
    // the fixture's batches must actually execute concurrently — four
    // calls in flight at once — and the in-flight count must never
    // exceed the configured bound. Sequential execution could never
    // assemble the wave, so these assertions fail the instantly-ready
    // provider that once passed this test.
    let wave = 4;
    let provider = Arc::new(OverlapConsolidationProvider::new(wave));
    let (context, store) = test_context_with_concurrency(provider.clone(), None, wave).await;
    seed_multi_namespace_fixture(&store, pair_count).await;
    let counts = run_consolidation(context).await.unwrap();
    assert_eq!(counts.merged, pair_count as u32);
    assert_eq!(provider.calls(), pair_count);
    assert_eq!(
        provider.max_in_flight(),
        wave,
        "at concurrency {wave} exactly {wave} batches must overlap at the \
         provider boundary"
    );
    assert!(
        provider.max_in_flight() <= wave,
        "in-flight provider calls must never exceed the configured bound"
    );
    snapshot_store_state(&store, pair_count).await;
}

/// Requirement 4.1 (pass-wide parallelism): namespaces with one batch
/// each must still reach the configured concurrency together — the
/// disjoint batches are flattened across namespaces into one bounded
/// stream, not dispatched per namespace. Four namespaces × one batch
/// each at concurrency 4 must assemble one four-way barrier wave; under
/// per-namespace dispatch the wave could never form. Per-namespace
/// progress accounting must still land: every namespace counts as done
/// once its (single) batch outcome is folded.
#[tokio::test]
async fn single_batch_namespaces_flatten_into_one_pass_wide_stream() {
    let namespaces = 4;
    let wave = 4;
    let provider = Arc::new(OverlapConsolidationProvider::new(wave));
    let progress = Arc::new(ConsolidationProgress::default());
    let (mut context, store) =
        test_context_with_concurrency(provider.clone(), None, wave).await;
    for index in 0..namespaces {
        for content in [
            format!("alpha project follows nu{index} psi{index}"),
            format!("alpha project follows nu{index} psi{index} tail"),
        ] {
            store
                .store_entry(
                    NewMemoryEntry {
                        namespace: format!("user::flat{index}"),
                        content,
                        memory_type: MemoryType::Fact,
                        source_request_id: None,
                    },
                    None,
                )
                .unwrap();
        }
    }
    context.progress = Some(Arc::clone(&progress));
    let counts = run_consolidation(context).await.unwrap();

    assert_eq!(counts.merged, namespaces as u32);
    assert_eq!(counts.superseded, 2 * namespaces as u32);
    assert_eq!(provider.calls(), namespaces);
    assert_eq!(
        provider.max_in_flight(),
        wave,
        "four one-batch namespaces must overlap at concurrency {wave}"
    );
    let snapshot = progress.snapshot();
    assert_eq!(snapshot.namespaces_total, namespaces as u64);
    assert_eq!(snapshot.namespaces_done, namespaces as u64);
    assert_eq!(snapshot.batches_total, namespaces as u64);
    assert_eq!(snapshot.batches_done, namespaces as u64);
}

/// Delaying provider whose per-call latency can be forced so the wall-time
/// reduction from bounded parallelism is observable.
struct DelayedConsolidationProvider {
    delay: Duration,
    calls: AtomicUsize,
}

impl DelayedConsolidationProvider {
    fn new(delay: Duration) -> Self {
        Self {
            delay,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl MemoryExtractionProvider for DelayedConsolidationProvider {
    async fn extract(
        &self,
        _request: MemoryExtractionProviderRequest,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(self.delay).await;
        Ok(vec![StructuredMemoryCandidate {
            content: "[]".to_owned(),
            memory_type: MemoryType::Fact,
        }])
    }
}

/// Merging provider that coordinates concurrent calls through in-flight
/// counters and a cyclic barrier so the concurrency identity test can
/// assert real overlap: every wave of `wave_size` calls parks at the
/// barrier until all of them are in flight simultaneously, then each
/// answers with a merge decision covering its own batch's entry ids
/// (disjoint across concurrent calls). A barrier (not a polled counter)
/// makes the rendezvous race-free: no participant can observe a
/// partially assembled wave and strand its siblings.
struct OverlapConsolidationProvider {
    calls: AtomicUsize,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    barrier: tokio::sync::Barrier,
}

impl OverlapConsolidationProvider {
    fn new(wave_size: usize) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            barrier: tokio::sync::Barrier::new(wave_size),
        }
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn max_in_flight(&self) -> usize {
        self.max_in_flight.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl MemoryExtractionProvider for OverlapConsolidationProvider {
    async fn extract(
        &self,
        request: MemoryExtractionProviderRequest,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let entered = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_in_flight.fetch_max(entered, Ordering::SeqCst);
        // Park at the barrier until the full wave is concurrently in
        // flight. At concurrency N the first N dispatched batches meet
        // here; if execution were sequential, the wave could never
        // assemble and the provider timeout would fail the pass.
        self.barrier.wait().await;
        let payload: serde_json::Value =
            serde_json::from_str(&request.messages[0].content).unwrap();
        let source_ids = payload["entries"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["id"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        let decision = serde_json::json!([{
            "action": "merge",
            "source_ids": source_ids,
            "merged_content": "Deployments run on fly.io in eu-west.",
        }])
        .to_string();
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(vec![StructuredMemoryCandidate {
            content: decision,
            memory_type: MemoryType::Fact,
        }])
    }
}

    #[tokio::test]
    #[ignore]
    async fn wall_time_reduces_with_bounded_parallelism() {
        // NFR Performance: a multi-batch pass finishes faster when the
        // provider tolerates concurrent requests. Six batches at 60 ms each:
        // sequential ~360 ms; concurrency 4 should approach two batch times.
        let delay = Duration::from_millis(60);
        let pair_count = 6;

        let provider = Arc::new(DelayedConsolidationProvider::new(delay));
        let (context, store) = test_context_with_concurrency(provider, None, 1).await;
        seed_multi_namespace_fixture(&store, pair_count).await;
        let sequential_start = std::time::Instant::now();
        run_consolidation(context).await.unwrap();
        let sequential_elapsed = sequential_start.elapsed();

        let provider = Arc::new(DelayedConsolidationProvider::new(delay));
        let (context, store) = test_context_with_concurrency(provider, None, 4).await;
        seed_multi_namespace_fixture(&store, pair_count).await;
        let parallel_start = std::time::Instant::now();
        run_consolidation(context).await.unwrap();
        let parallel_elapsed = parallel_start.elapsed();

        assert!(parallel_elapsed < sequential_elapsed,
        "parallel pass ({parallel_elapsed:?}) must be faster than sequential ({sequential_elapsed:?})");
    }

    /// Provider failing with a classified, traced error.
    struct ClassifiedFailingProvider;

    #[async_trait]
    impl MemoryExtractionProvider for ClassifiedFailingProvider {
        async fn extract(
            &self,
            _request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            Err(MemoryExtractionProviderError::new("boom")
                .with_error_class("upstream_http_502")
                .with_trace_id("trace-x"))
        }
    }

    #[tokio::test]
    async fn provider_error_class_and_trace_reach_progress() {
        let (mut context, store) =
            test_context_with_concurrency(Arc::new(ClassifiedFailingProvider), None, 1).await;
        let progress = Arc::new(ConsolidationProgress::default());
        context.progress = Some(progress.clone());
        seed_near_duplicates(&store).await;

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.provider_errors, 1);
        assert_eq!(
            progress.provider_error_classes(),
            vec![("upstream_http_502".to_owned(), 1)]
        );
        assert_eq!(
            progress.last_provider_error_trace_id().as_deref(),
            Some("trace-x")
        );
    }

    #[tokio::test]
    async fn slow_provider_is_classified_as_consolidation_timeout() {
        let provider = Arc::new(DelayedConsolidationProvider::new(Duration::from_millis(500)));
        let (mut context, store) = test_context_with_concurrency(provider, None, 1).await;
        context.provider_timeout = Some(Duration::from_millis(50));
        let progress = Arc::new(ConsolidationProgress::default());
        context.progress = Some(progress.clone());
        seed_near_duplicates(&store).await;

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.provider_errors, 1);
        assert_eq!(
            progress.provider_error_classes(),
            vec![("consolidation_timeout".to_owned(), 1)]
        );
        assert_eq!(progress.last_provider_error_trace_id(), None);
    }

    #[tokio::test]
    async fn no_outer_timeout_lets_a_delayed_provider_complete() {
        let provider = Arc::new(DelayedConsolidationProvider::new(Duration::from_millis(50)));
        let (mut context, store) =
            test_context_with_concurrency(provider.clone(), None, 1).await;
        context.provider_timeout = None;
        seed_near_duplicates(&store).await;

        let counts = run_consolidation(context).await.unwrap();

        assert_eq!(counts.provider_errors, 0);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
    }
}
