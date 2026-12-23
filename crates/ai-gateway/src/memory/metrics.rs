//! Best-effort Prometheus counters for persistent-memory operations.

use std::fmt::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use chrono::{DateTime, Utc};

use super::config::PiiProviderFailureMode;
use super::consolidation::ConsolidationCounts;

const RETRIEVALS_METRIC: &str = "obey_memory_retrievals_total";
const STORES_METRIC: &str = "obey_memory_stores_total";
const INJECTION_TOKENS_METRIC: &str = "obey_memory_injection_tokens_total";
const PROJECT_DETECTIONS_METRIC: &str = "obey_memory_project_detections_total";
const DECAY_EVICTIONS_METRIC: &str = "obey_memory_decay_evictions_total";
const CONSOLIDATION_MERGED_METRIC: &str = "obey_memory_consolidation_merged_total";
const CONSOLIDATION_SUPERSEDED_METRIC: &str = "obey_memory_consolidation_superseded_total";
const CONSOLIDATION_KEPT_METRIC: &str = "obey_memory_consolidation_kept_total";
const CONSOLIDATION_PRUNED_METRIC: &str = "obey_memory_consolidation_pruned_total";
const CONSOLIDATION_SKIPPED_METRIC: &str = "obey_memory_consolidation_skipped_batches_total";
const CONSOLIDATION_PROVIDER_ERRORS_METRIC: &str =
    "obey_memory_consolidation_provider_errors_total";
const PII_INSPECTION_FAILURES_METRIC: &str = "obey_memory_pii_inspection_failures_total";
const REQUESTS_SKIPPED_METRIC: &str = "obey_memory_requests_skipped_total";
const EXTRACTION_JOBS_METRIC: &str = "obey_memory_extraction_jobs_total";
const EXTRACTION_QUEUE_DEPTH_METRIC: &str = "obey_memory_extraction_queue_depth";
const PII_FAILURE_POLICIES: [PiiProviderFailureMode; 2] =
    [PiiProviderFailureMode::FailClosed, PiiProviderFailureMode::FailOpen];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NamespaceType {
    Project,
    Agent,
    User,
}

impl NamespaceType {
    pub(crate) fn from_namespace(namespace: &str) -> Self {
        if namespace.contains("::project::") {
            Self::Project
        } else if namespace.contains("::agent::") {
            Self::Agent
        } else {
            Self::User
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Project => "project",
            Self::Agent => "agent",
            Self::User => "user",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StoreMethod {
    Explicit,
    AsyncLlm,
    Heuristic,
}

impl StoreMethod {
    fn label(self) -> &'static str {
        match self {
            Self::Explicit => "explicit",
            Self::AsyncLlm => "async_llm",
            Self::Heuristic => "heuristic",
        }
    }
}

/// Automatic extraction job outcomes, the `outcome` label of
/// `obey_memory_extraction_jobs_total`: enqueue results (`queued`,
/// `duplicate`, `namespace_limit`, `queue_full`), throttled drops
/// (`throttled`), and terminal states of dequeued jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtractionJobOutcome {
    Queued,
    Duplicate,
    NamespaceLimit,
    QueueFull,
    Completed,
    ProviderFailed,
    TimedOut,
    Stale,
    Throttled,
}

impl ExtractionJobOutcome {
    const ALL: [Self; 9] = [
        Self::Queued,
        Self::Duplicate,
        Self::NamespaceLimit,
        Self::QueueFull,
        Self::Completed,
        Self::ProviderFailed,
        Self::TimedOut,
        Self::Stale,
        Self::Throttled,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Duplicate => "duplicate",
            Self::NamespaceLimit => "namespace_limit",
            Self::QueueFull => "queue_full",
            Self::Completed => "completed",
            Self::ProviderFailed => "provider_failed",
            Self::TimedOut => "timed_out",
            Self::Stale => "stale",
            Self::Throttled => "throttled",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Queued => 0,
            Self::Duplicate => 1,
            Self::NamespaceLimit => 2,
            Self::QueueFull => 3,
            Self::Completed => 4,
            Self::ProviderFailed => 5,
            Self::TimedOut => 6,
            Self::Stale => 7,
            Self::Throttled => 8,
        }
    }
}

/// Counters and completion timestamp for the most recent consolidation pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConsolidationLastPass {
    pub counts: ConsolidationCounts,
    pub completed_at: DateTime<Utc>,
}

/// Fixed-cardinality, infallible counters owned by one memory system.
#[derive(Debug, Default)]
pub struct MemoryMetrics {
    retrievals: [AtomicU64; 3],
    stores: [AtomicU64; 3],
    injection_tokens: AtomicU64,
    project_detections: [AtomicU64; 3],
    decay_evictions: AtomicU64,
    consolidation_merged: AtomicU64,
    consolidation_superseded: AtomicU64,
    consolidation_kept: AtomicU64,
    consolidation_pruned: AtomicU64,
    consolidation_skipped_batches: AtomicU64,
    consolidation_provider_errors: AtomicU64,
    /// PII provider failures, indexed fail_closed / fail_open.
    pii_inspection_failures: [AtomicU64; 2],
    /// Requests that got no memory because the caller has no namespace.
    requests_skipped_no_trusted_identity: AtomicU64,
    /// Automatic extraction jobs by [`ExtractionJobOutcome`].
    extraction_jobs: [AtomicU64; 9],
    /// Automatic extraction jobs waiting for a worker (gauge).
    extraction_queue_depth: AtomicU64,
    last_consolidation_pass: Mutex<Option<ConsolidationLastPass>>,
}

impl MemoryMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn record_retrievals(&self, namespace_type: NamespaceType, count: u64) {
        saturating_add(&self.retrievals[namespace_type.index()], count);
    }

    pub(crate) fn record_store(&self, method: StoreMethod) {
        saturating_add(&self.stores[method.index()], 1);
    }

    pub(crate) fn record_injection_tokens(&self, count: u64) {
        saturating_add(&self.injection_tokens, count);
    }

    pub(crate) fn record_project_detection(&self, context_type: NamespaceType) {
        saturating_add(&self.project_detections[context_type.index()], 1);
    }

    pub(crate) fn record_decay_evictions(&self, count: u64) {
        saturating_add(&self.decay_evictions, count);
    }

    /// One PII provider call that failed or timed out during a memory write.
    pub(crate) fn record_pii_inspection_failure(&self, policy: PiiProviderFailureMode) {
        saturating_add(&self.pii_inspection_failures[pii_policy_index(policy)], 1);
    }

    /// One request without a virtual key while `anonymous_access` is `disabled`.
    pub(crate) fn record_request_skipped_no_trusted_identity(&self) {
        saturating_add(&self.requests_skipped_no_trusted_identity, 1);
    }

    /// One automatic extraction enqueue result or finished job.
    pub(crate) fn record_extraction_job(&self, outcome: ExtractionJobOutcome) {
        saturating_add(&self.extraction_jobs[outcome.index()], 1);
    }

    /// Current number of queued automatic extraction jobs.
    pub(crate) fn set_extraction_queue_depth(&self, depth: usize) {
        self.extraction_queue_depth
            .store(u64::try_from(depth).unwrap_or(u64::MAX), Ordering::Relaxed);
    }

    /// Merge one consolidation pass into the counters and last-pass summary.
    pub(crate) fn record_consolidation_pass(&self, counts: ConsolidationCounts) {
        saturating_add(&self.consolidation_merged, u64::from(counts.merged));
        saturating_add(
            &self.consolidation_superseded,
            u64::from(counts.superseded),
        );
    saturating_add(&self.consolidation_kept, u64::from(counts.kept));
    saturating_add(&self.consolidation_pruned, u64::from(counts.pruned));
    saturating_add(
        &self.consolidation_skipped_batches,
        u64::from(counts.skipped_batches),
    );
        saturating_add(
            &self.consolidation_provider_errors,
            u64::from(counts.provider_errors),
        );
        if let Ok(mut last) = self.last_consolidation_pass.lock() {
            *last = Some(ConsolidationLastPass {
                counts,
                completed_at: Utc::now(),
            });
        }
    }

    /// Snapshot of the most recent consolidation pass, if one completed.
    pub fn last_consolidation_pass(&self) -> Option<ConsolidationLastPass> {
        self.last_consolidation_pass.lock().ok().and_then(|guard| *guard)
    }

    /// Gather this memory system's complete Prometheus text exposition.
    pub fn gather(&self) -> String {
        let mut output = String::new();
        self.write_prometheus(&mut output);
        output
    }

    /// Append this memory system's complete Prometheus text exposition.
    pub fn write_prometheus(&self, output: &mut String) {
        output.push_str("# HELP obey_memory_retrievals_total Total memory entries retrieved\n");
        output.push_str("# TYPE obey_memory_retrievals_total counter\n");
        for namespace_type in NamespaceType::ALL {
            write_labeled_counter(
                output,
                RETRIEVALS_METRIC,
                "namespace_type",
                namespace_type.label(),
                load(&self.retrievals[namespace_type.index()]),
            );
        }

        output.push_str("# HELP obey_memory_stores_total Total memory entries stored\n");
        output.push_str("# TYPE obey_memory_stores_total counter\n");
        for method in StoreMethod::ALL {
            write_labeled_counter(
                output,
                STORES_METRIC,
                "extraction_method",
                method.label(),
                load(&self.stores[method.index()]),
            );
        }

        output.push_str(
            "# HELP obey_memory_injection_tokens_total Total tokens injected from memory\n",
        );
        output.push_str("# TYPE obey_memory_injection_tokens_total counter\n");
        write_counter(
            output,
            INJECTION_TOKENS_METRIC,
            load(&self.injection_tokens),
        );

        output.push_str(
            "# HELP obey_memory_project_detections_total Context detection completions\n",
        );
        output.push_str("# TYPE obey_memory_project_detections_total counter\n");
        for context_type in NamespaceType::ALL {
            write_labeled_counter(
                output,
                PROJECT_DETECTIONS_METRIC,
                "context_type",
                context_type.label(),
                load(&self.project_detections[context_type.index()]),
            );
        }

        output.push_str(
            "# HELP obey_memory_decay_evictions_total Memories evicted during decay cycles\n",
        );
        output.push_str("# TYPE obey_memory_decay_evictions_total counter\n");
        write_counter(output, DECAY_EVICTIONS_METRIC, load(&self.decay_evictions));

        output.push_str(
            "# HELP obey_memory_consolidation_merged_total Memories merged by consolidation passes\n",
        );
        output.push_str("# TYPE obey_memory_consolidation_merged_total counter\n");
        write_counter(
            output,
            CONSOLIDATION_MERGED_METRIC,
            load(&self.consolidation_merged),
        );

        output.push_str(
            "# HELP obey_memory_consolidation_superseded_total Memories superseded by consolidation passes\n",
        );
        output.push_str("# TYPE obey_memory_consolidation_superseded_total counter\n");
        write_counter(
            output,
            CONSOLIDATION_SUPERSEDED_METRIC,
            load(&self.consolidation_superseded),
        );

output.push_str(
"# HELP obey_memory_consolidation_kept_total Memories left untouched by consolidation passes\n",
);
output.push_str("# TYPE obey_memory_consolidation_kept_total counter\n");
write_counter(
output,
CONSOLIDATION_KEPT_METRIC,
load(&self.consolidation_kept),
);

output.push_str(
"# HELP obey_memory_consolidation_pruned_total No-value meta-statement memories deleted by consolidation passes\n",
);
output.push_str("# TYPE obey_memory_consolidation_pruned_total counter\n");
write_counter(
output,
CONSOLIDATION_PRUNED_METRIC,
load(&self.consolidation_pruned),
);

        output.push_str(
            "# HELP obey_memory_consolidation_skipped_batches_total Batches skipped by consolidation passes\n",
        );
        output.push_str("# TYPE obey_memory_consolidation_skipped_batches_total counter\n");
        write_counter(
            output,
            CONSOLIDATION_SKIPPED_METRIC,
            load(&self.consolidation_skipped_batches),
        );

        output.push_str(
            "# HELP obey_memory_consolidation_provider_errors_total Provider failures during consolidation passes\n",
        );
        output.push_str("# TYPE obey_memory_consolidation_provider_errors_total counter\n");
        write_counter(
            output,
            CONSOLIDATION_PROVIDER_ERRORS_METRIC,
            load(&self.consolidation_provider_errors),
        );

        output.push_str(
            "# HELP obey_memory_pii_inspection_failures_total Memory-write PII provider failures by failure policy\n",
        );
        output.push_str("# TYPE obey_memory_pii_inspection_failures_total counter\n");
        for policy in PII_FAILURE_POLICIES {
            write_labeled_counter(
                output,
                PII_INSPECTION_FAILURES_METRIC,
                "policy",
                policy.label(),
                load(&self.pii_inspection_failures[pii_policy_index(policy)]),
            );
        }

        output.push_str(
            "# HELP obey_memory_requests_skipped_total Requests that received no memory processing, by reason\n",
        );
        output.push_str("# TYPE obey_memory_requests_skipped_total counter\n");
        write_labeled_counter(
            output,
            REQUESTS_SKIPPED_METRIC,
            "reason",
            "no_trusted_identity",
            load(&self.requests_skipped_no_trusted_identity),
        );

        output.push_str(
            "# HELP obey_memory_extraction_jobs_total Automatic memory extraction jobs by outcome\n",
        );
        output.push_str("# TYPE obey_memory_extraction_jobs_total counter\n");
        for outcome in ExtractionJobOutcome::ALL {
            write_labeled_counter(
                output,
                EXTRACTION_JOBS_METRIC,
                "outcome",
                outcome.label(),
                load(&self.extraction_jobs[outcome.index()]),
            );
        }

        output.push_str(
            "# HELP obey_memory_extraction_queue_depth Automatic memory extraction jobs waiting for a worker\n",
        );
        output.push_str("# TYPE obey_memory_extraction_queue_depth gauge\n");
        write_counter(
            output,
            EXTRACTION_QUEUE_DEPTH_METRIC,
            load(&self.extraction_queue_depth),
        );
    }
}

fn pii_policy_index(policy: PiiProviderFailureMode) -> usize {
    match policy {
        PiiProviderFailureMode::FailClosed => 0,
        PiiProviderFailureMode::FailOpen => 1,
    }
}

impl NamespaceType {
    const ALL: [Self; 3] = [Self::Project, Self::Agent, Self::User];

    fn index(self) -> usize {
        match self {
            Self::Project => 0,
            Self::Agent => 1,
            Self::User => 2,
        }
    }
}

impl StoreMethod {
    const ALL: [Self; 3] = [Self::Explicit, Self::AsyncLlm, Self::Heuristic];

    fn index(self) -> usize {
        match self {
            Self::Explicit => 0,
            Self::AsyncLlm => 1,
            Self::Heuristic => 2,
        }
    }
}

fn saturating_add(counter: &AtomicU64, value: u64) {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_add(value);
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

fn load(counter: &AtomicU64) -> u64 {
    counter.load(Ordering::Relaxed)
}

fn write_labeled_counter(
    output: &mut String,
    metric: &str,
    label_name: &str,
    label_value: &str,
    value: u64,
) {
    let _ = writeln!(output, "{metric}{{{label_name}=\"{label_value}\"}} {value}");
}

fn write_counter(output: &mut String, metric: &str, value: u64) {
    let _ = writeln!(output, "{metric} {value}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_names_and_exact_bounded_labels_are_stable() {
        let metrics = MemoryMetrics::new();
        metrics.record_retrievals(NamespaceType::Project, 2);
        metrics.record_retrievals(NamespaceType::Agent, 3);
        metrics.record_retrievals(NamespaceType::User, 4);
        metrics.record_store(StoreMethod::Explicit);
        metrics.record_store(StoreMethod::AsyncLlm);
        metrics.record_store(StoreMethod::Heuristic);
        metrics.record_injection_tokens(17);
        metrics.record_project_detection(NamespaceType::Project);
        metrics.record_project_detection(NamespaceType::Agent);
        metrics.record_project_detection(NamespaceType::User);
    metrics.record_decay_evictions(5);

    let output = metrics.gather();

    assert!(output.contains("obey_memory_retrievals_total{namespace_type=\"project\"} 2\n"));
    assert!(output.contains("obey_memory_retrievals_total{namespace_type=\"agent\"} 3\n"));
    assert!(output.contains("obey_memory_retrievals_total{namespace_type=\"user\"} 4\n"));
    assert!(output.contains("obey_memory_stores_total{extraction_method=\"explicit\"} 1\n"));
    assert!(output.contains("obey_memory_stores_total{extraction_method=\"async_llm\"} 1\n"));
    assert!(output.contains("obey_memory_stores_total{extraction_method=\"heuristic\"} 1\n"));
    assert!(output.contains("obey_memory_injection_tokens_total 17\n"));
    assert!(
        output.contains("obey_memory_project_detections_total{context_type=\"project\"} 1\n")
    );
    assert!(output.contains("obey_memory_project_detections_total{context_type=\"agent\"} 1\n"));
    assert!(output.contains("obey_memory_project_detections_total{context_type=\"user\"} 1\n"));
    assert!(output.contains("obey_memory_decay_evictions_total 5\n"));
    assert!(output
        .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_closed\"} 0\n"));
    assert!(output.contains("obey_memory_pii_inspection_failures_total{policy=\"fail_open\"} 0\n"));
    assert!(output
        .contains("obey_memory_requests_skipped_total{reason=\"no_trusted_identity\"} 0\n"));
    metrics.record_request_skipped_no_trusted_identity();
    assert!(metrics
        .gather()
        .contains("obey_memory_requests_skipped_total{reason=\"no_trusted_identity\"} 1\n"));
    for label in [
        "queued",
        "duplicate",
        "namespace_limit",
        "queue_full",
        "completed",
        "provider_failed",
        "timed_out",
        "stale",
        "throttled",
    ] {
        assert!(
            output.contains(&format!(
                "obey_memory_extraction_jobs_total{{outcome=\"{label}\"}} 0\n"
            )),
            "{label}"
        );
    }
    assert!(output.contains("obey_memory_extraction_jobs_total{outcome=\"throttled\"} 0\n"));
    assert!(output.contains("# TYPE obey_memory_extraction_queue_depth gauge\n"));
    assert!(output.contains("obey_memory_extraction_queue_depth 0\n"));
    metrics.record_extraction_job(ExtractionJobOutcome::QueueFull);
    metrics.record_extraction_job(ExtractionJobOutcome::QueueFull);
    metrics.record_extraction_job(ExtractionJobOutcome::Throttled);
    metrics.set_extraction_queue_depth(3);
    let updated = metrics.gather();
    assert!(updated.contains("obey_memory_extraction_jobs_total{outcome=\"queue_full\"} 2\n"));
    assert!(updated.contains("obey_memory_extraction_jobs_total{outcome=\"throttled\"} 1\n"));
    assert!(updated.contains("obey_memory_extraction_queue_depth 3\n"));
    assert_eq!(output.matches("outcome=").count(), 9);
    assert_eq!(output.matches("namespace_type=").count(), 3);
    assert_eq!(output.matches("extraction_method=").count(), 3);
    assert_eq!(output.matches("context_type=").count(), 3);
}

#[test]
fn consolidation_passes_accumulate_counters_and_last_pass_summary() {
    let metrics = MemoryMetrics::new();
    metrics.record_consolidation_pass(ConsolidationCounts {
        merged: 2,
        superseded: 3,
        kept: 5,
        skipped_batches: 1,
        provider_errors: 0,
        stale_decisions: 0,
        pruned: 1,
    });
    metrics.record_consolidation_pass(ConsolidationCounts {
        merged: 1,
        superseded: 2,
        kept: 7,
        skipped_batches: 0,
        provider_errors: 4,
        stale_decisions: 0,
        pruned: 0,
    });

    let output = metrics.gather();
    assert!(output.contains("obey_memory_consolidation_merged_total 3\n"));
    assert!(output.contains("obey_memory_consolidation_superseded_total 5\n"));
    assert!(output.contains("obey_memory_consolidation_kept_total 12\n"));
    assert!(output.contains("obey_memory_consolidation_pruned_total 1\n"));
    assert!(output.contains("obey_memory_consolidation_skipped_batches_total 1\n"));
    assert!(output.contains("obey_memory_consolidation_provider_errors_total 4\n"));

    let last = metrics.last_consolidation_pass().unwrap();
    assert_eq!(
        last.counts,
        ConsolidationCounts {
            merged: 1,
            superseded: 2,
            kept: 7,
            skipped_batches: 0,
            provider_errors: 4,
            stale_decisions: 0,
            pruned: 0,
        }
    );
    assert!(last.completed_at <= Utc::now());
    assert!(metrics.last_consolidation_pass().is_some());
}

#[test]
fn last_consolidation_pass_is_none_before_any_pass() {
    let metrics = MemoryMetrics::new();
    assert!(metrics.last_consolidation_pass().is_none());
}

    #[test]
    fn exposition_never_contains_raw_namespaces() {
        let raw_namespace = "user::private-key::project::0123456789abcdef";
        let metrics = MemoryMetrics::new();
        metrics.record_retrievals(NamespaceType::from_namespace(raw_namespace), 1);

        let output = metrics.gather();

        assert!(!output.contains(raw_namespace));
        assert!(!output.contains("private-key"));
        assert!(output.contains("namespace_type=\"project\""));
    }

    #[test]
    fn counters_saturate_without_returning_failures() {
        let metrics = MemoryMetrics::new();
        metrics.record_injection_tokens(u64::MAX);
        metrics.record_injection_tokens(1);

        let output = metrics.gather();

        assert!(output.contains(&format!(
            "obey_memory_injection_tokens_total {}\n",
            u64::MAX
        )));
    }
}
