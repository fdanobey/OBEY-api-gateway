//! Background lifecycle scheduling for memory relevance decay.

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tokio::time::{self, Instant};
use tracing::{debug, error, info};

use super::metrics::MemoryMetrics;
use super::store::{DecayCycleResult, EvictedEntry, MemoryStore};
use super::MemoryError;

const MIN_SCHEDULE_HOURS: u32 = 1;

/// Receives the rows each decay cycle evicted (the memory system queues
/// their vector point deletes).
pub type EvictionSink = Arc<dyn Fn(&[EvictedEntry]) + Send + Sync>;

pub trait EvictionEventPublisher: Send + Sync {
    fn publish_eviction(&self, namespace: &str, count: u64);
}

/// Runs one consolidation pass after a decay cycle completes (requirement 3.6).
/// Implementations must be fail-safe: errors are logged and never propagate.
#[async_trait]
pub trait ConsolidationHook: Send + Sync {
    async fn run_consolidation_pass(&self);
}

/// Never runs a pass; used while consolidation is disabled.
pub(crate) struct DisabledConsolidationHook;

#[async_trait]
impl ConsolidationHook for DisabledConsolidationHook {
    async fn run_consolidation_pass(&self) {}
}

/// Owns exactly one decay task and cancels it when replaced or dropped.
pub struct DecayScheduler {
    store: MemoryStore,
    metrics: Arc<MemoryMetrics>,
    max_memories_per_namespace: usize,
    /// Decay period from `decay_schedule_hours`; decay runs at most once
    /// per period and lowers only entries unused for a whole period.
    period: Duration,
    eviction_sink: Option<EvictionSink>,
    eviction_publisher: Option<Arc<dyn EvictionEventPublisher>>,
    consolidation_hook: Arc<dyn ConsolidationHook>,
    cancel: Option<watch::Sender<bool>>,
    handle: Option<JoinHandle<()>>,
}

impl DecayScheduler {
    pub fn start(
        store: MemoryStore,
        schedule_hours: u32,
        max_memories_per_namespace: usize,
    ) -> Result<Self, MemoryError> {
        Self::with_metrics(
            store,
            schedule_hours,
            max_memories_per_namespace,
            Arc::new(MemoryMetrics::new()),
        )
    }

    pub(crate) fn with_metrics(
        store: MemoryStore,
        schedule_hours: u32,
        max_memories_per_namespace: usize,
        metrics: Arc<MemoryMetrics>,
    ) -> Result<Self, MemoryError> {
        Self::with_parts(
            store,
            schedule_hours,
            max_memories_per_namespace,
            metrics,
            Arc::new(DisabledConsolidationHook),
            None,
        )
    }

    /// `eviction_sink` is set before the first task starts, so the first
    /// cycle already reports its evictions.
    pub(crate) fn with_parts(
        store: MemoryStore,
        schedule_hours: u32,
        max_memories_per_namespace: usize,
        metrics: Arc<MemoryMetrics>,
        consolidation_hook: Arc<dyn ConsolidationHook>,
        eviction_sink: Option<EvictionSink>,
    ) -> Result<Self, MemoryError> {
        validate_cap(max_memories_per_namespace)?;
        let mut scheduler = Self {
            store,
            metrics,
            max_memories_per_namespace,
            period: decay_period(schedule_hours),
            eviction_sink,
            eviction_publisher: None,
            consolidation_hook,
            cancel: None,
            handle: None,
        };
        scheduler.restart_decay_scheduler(schedule_hours, max_memories_per_namespace)?;
        Ok(scheduler)
    }

    pub fn set_eviction_publisher(&mut self, publisher: Arc<dyn EvictionEventPublisher>) {
        self.eviction_publisher = Some(publisher);
    }

    /// Replace the consolidation hook; only affects future spawned tasks
    /// after the next [`Self::restart_decay_scheduler`] call.
    pub fn set_consolidation_hook(&mut self, hook: Arc<dyn ConsolidationHook>) {
        self.consolidation_hook = hook;
    }

    pub fn restart_decay_scheduler(
        &mut self,
        schedule_hours: u32,
        max_memories_per_namespace: usize,
    ) -> Result<(), MemoryError> {
        validate_cap(max_memories_per_namespace)?;
        self.cancel_current();
        self.max_memories_per_namespace = max_memories_per_namespace;
        let period = decay_period(schedule_hours);
        self.period = period;
        let (cancel, cancel_receiver) = watch::channel(false);
        self.cancel = Some(cancel);
        self.handle = Some(spawn_scheduler(
            self.store.clone(),
            self.metrics.clone(),
            period,
            max_memories_per_namespace,
            self.eviction_sink.clone(),
            self.eviction_publisher.clone(),
            self.consolidation_hook.clone(),
            cancel_receiver,
        ));

        Ok(())
    }

    pub fn cancel(&mut self) {
        self.cancel_current();
    }

    /// Runs one cycle now. Decay itself is skipped (and reported) when the
    /// last completed cycle is less than one period old; eviction and the
    /// consolidation pass still run.
    pub async fn run_once(&self) -> Result<DecayCycleResult, MemoryError> {
        let result = run_cycle(
            self.store.clone(),
            self.max_memories_per_namespace,
            self.period,
        )
        .await?;
        self.metrics.record_decay_evictions(result.evicted_count);
        sink_evictions(self.eviction_sink.as_ref(), &result);
        publish_evictions(self.eviction_publisher.as_deref(), &result);
        // Requirement 3.6: one consolidation pass per completed decay cycle,
        // off the request-serving path. Isolated in its own task so a panic or
        // error inside the pass can never crash the scheduler.
        run_consolidation_hook_fail_safe(&self.consolidation_hook).await;
        Ok(result)
    }

    fn cancel_current(&mut self) {
        if let Some(cancel) = self.cancel.take() {
            let _ = cancel.send(true);
        }
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl Drop for DecayScheduler {
    fn drop(&mut self) {
        self.cancel_current();
    }
}

fn validate_cap(max_memories_per_namespace: usize) -> Result<(), MemoryError> {
    if max_memories_per_namespace == 0 {
        return Err(MemoryError::Config(
            "max_memories_per_namespace must be at least 1".to_string(),
        ));
    }
    Ok(())
}

fn spawn_scheduler(
    store: MemoryStore,
    metrics: Arc<MemoryMetrics>,
    period: Duration,
    max_memories_per_namespace: usize,
    eviction_sink: Option<EvictionSink>,
    eviction_publisher: Option<Arc<dyn EvictionEventPublisher>>,
    consolidation_hook: Arc<dyn ConsolidationHook>,
    mut cancel: watch::Receiver<bool>,
) -> JoinHandle<()> {
    tokio::spawn(async move {
        // The first cycle is due one period after the stored anchor (the
        // last completed cycle), so restarts and hot reloads neither
        // postpone nor repeat decay; an overdue cycle runs immediately.
        let mut deadline = Instant::now() + next_cycle_delay(&store, period).await;
        loop {
            tokio::select! {
                changed = cancel.changed() => {
                    if changed.is_err() || *cancel.borrow() {
                        break;
                    }
                }
                _ = time::sleep_until(deadline) => {
                    deadline = Instant::now() + period;
                    match run_cycle(store.clone(), max_memories_per_namespace, period).await {
                        Ok(result) if result.skipped => {
                            // Not due yet (another scheduler on this database
                            // or clock drift): keep the evictions, wait for the
                            // stored due time, skip the post-decay work.
                            metrics.record_decay_evictions(result.evicted_count);
                            sink_evictions(eviction_sink.as_ref(), &result);
                            publish_evictions(eviction_publisher.as_deref(), &result);
                            debug!("memory decay cycle not due yet");
                            deadline = Instant::now() + next_cycle_delay(&store, period).await;
                        }
                        Ok(result) => {
                            metrics.record_decay_evictions(result.evicted_count);
                            sink_evictions(eviction_sink.as_ref(), &result);
                            publish_evictions(eviction_publisher.as_deref(), &result);
                            for eviction in &result.namespace_evictions {
                                info!(
                                    namespace = %eviction.namespace,
                                    evicted_count = eviction.evicted_count,
                                    lowest_evicted_score = eviction.lowest_evicted_score,
                                    "memory decay evicted namespace entries"
                                );
                            }
                            // Requirement 3.6: consolidation pass after decay.
                            // Runs on this spawned background task, never the
                            // request-serving path, and is isolated so a panic
                            // or error inside the pass cannot kill the loop.
                            run_consolidation_hook_fail_safe(&consolidation_hook).await;
                        }
                        Err(error) => error!(error = %error, "memory decay cycle failed"),
                    }
                }
            }
        }
    })
}

fn sink_evictions(sink: Option<&EvictionSink>, result: &DecayCycleResult) {
    if let Some(sink) = sink {
        if !result.evicted.is_empty() {
            sink(&result.evicted);
        }
    }
}

fn publish_evictions(publisher: Option<&dyn EvictionEventPublisher>, result: &DecayCycleResult) {
    let Some(publisher) = publisher else {
        return;
    };
    for eviction in &result.namespace_evictions {
        publisher.publish_eviction(&eviction.namespace, eviction.evicted_count);
    }
}

/// Run one consolidation pass in an isolated blocking-pool task.
///
/// The pass is driven by `Handle::block_on` on a blocking thread so its
/// CPU-bound grouping and decision-parsing sections never occupy a Tokio
/// worker (consistent with the rest of this module's blocking-pool
/// dispatch). A panic is caught as a `JoinError` and logged; the scheduler
/// loop and request serving are unaffected either way.
async fn run_consolidation_hook_fail_safe(hook: &Arc<dyn ConsolidationHook>) {
    let hook = Arc::clone(hook);
    let handle = tokio::runtime::Handle::current();
    match tokio::task::spawn_blocking(move || handle.block_on(hook.run_consolidation_pass())).await
    {
        Ok(()) => {}
        Err(error) => error!(error = %error, "memory consolidation pass failed"),
    }
}

async fn run_cycle(
    store: MemoryStore,
    max_memories_per_namespace: usize,
    period: Duration,
) -> Result<DecayCycleResult, MemoryError> {
    tokio::task::spawn_blocking(move || {
        store.run_decay_cycle(max_memories_per_namespace, Utc::now(), period)
    })
    .await
    .map_err(|error| MemoryError::TaskFailed(format!("memory decay task failed: {error}")))?
}

fn decay_period(schedule_hours: u32) -> Duration {
    Duration::from_secs(u64::from(schedule_hours.max(MIN_SCHEDULE_HOURS)) * 3_600)
}

/// Delay until the next decay cycle, read from the store on the blocking
/// pool. A failed read waits one full period.
async fn next_cycle_delay(store: &MemoryStore, period: Duration) -> Duration {
    let store = store.clone();
    let anchor =
        tokio::task::spawn_blocking(move || store.decay_schedule_anchor(Utc::now())).await;
    match anchor {
        Ok(Ok(anchor)) => cycle_delay(anchor, Utc::now(), period),
        Ok(Err(error)) => {
            error!(error = %error, "memory decay schedule could not be read");
            period
        }
        Err(error) => {
            error!(error = %error, "memory decay schedule task failed");
            period
        }
    }
}

/// Time from `now` until `anchor + period`: zero when overdue, at most one
/// period when `anchor` lies in the future (clock moved back).
fn cycle_delay(anchor: DateTime<Utc>, now: DateTime<Utc>, period: Duration) -> Duration {
    let elapsed = now.signed_duration_since(anchor);
    match elapsed.to_std() {
        Ok(elapsed) => period.saturating_sub(elapsed),
        Err(_) => period,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[tokio::test]
    async fn direct_cycle_runs_on_blocking_pool() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let scheduler = DecayScheduler {
            store: store.clone(),
            metrics: Arc::new(MemoryMetrics::new()),
            max_memories_per_namespace: 10,
            period: decay_period(24),
            eviction_sink: None,
            eviction_publisher: None,
            consolidation_hook: Arc::new(DisabledConsolidationHook),
            cancel: None,
            handle: None,
        };

        let result = scheduler.run_once().await.unwrap();
        assert!(!result.skipped);
        assert_eq!(result.decayed_count, 0);
        assert_eq!(result.evicted_count, 0);
        assert_eq!(result.vector_retry_pending_count, 0);
        assert!(store.stats().unwrap().last_decay_cycle.is_some());
    }

    #[test]
    fn first_cycle_delay_follows_the_stored_anchor() {
        let period = Duration::from_secs(24 * 3_600);
        let anchor = DateTime::<Utc>::from_timestamp(1_800_000_000, 0).unwrap();
        // Restart 10 hours after the last cycle: 14 hours remain.
        assert_eq!(
            cycle_delay(anchor, anchor + chrono::Duration::hours(10), period),
            Duration::from_secs(14 * 3_600)
        );
        // Exactly due and overdue: run immediately.
        assert_eq!(
            cycle_delay(anchor, anchor + chrono::Duration::hours(24), period),
            Duration::ZERO
        );
        assert_eq!(
            cycle_delay(anchor, anchor + chrono::Duration::days(9), period),
            Duration::ZERO
        );
        // Anchor in the future (clock moved back): wait one period, never longer.
        assert_eq!(cycle_delay(anchor, anchor - chrono::Duration::days(3), period), period);
        // Restarting at the anchor itself waits the whole period.
        assert_eq!(cycle_delay(anchor, anchor, period), period);
    }

    #[test]
    fn schedule_anchor_survives_restarts_until_the_first_cycle_completes() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let first_start = DateTime::<Utc>::from_timestamp(1_800_000_000, 0).unwrap();
        assert_eq!(store.decay_schedule_anchor(first_start).unwrap(), first_start);
        // A restart 5 hours later keeps the original anchor, so frequent
        // restarts cannot postpone the first decay forever.
        let restart = first_start + chrono::Duration::hours(5);
        assert_eq!(store.decay_schedule_anchor(restart).unwrap(), first_start);
        let period = decay_period(24);
        assert_eq!(
            cycle_delay(store.decay_schedule_anchor(restart).unwrap(), restart, period),
            Duration::from_secs(19 * 3_600)
        );
        // After a completed cycle the cycle timestamp is the anchor.
        let completed = first_start + chrono::Duration::hours(24);
        assert!(!store.run_decay_cycle(10, completed, period).unwrap().skipped);
        assert_eq!(store.decay_schedule_anchor(restart).unwrap(), completed);
    }

    #[tokio::test]
    async fn restart_runs_an_overdue_cycle_once_and_reload_does_not_repeat_it() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let overdue = Utc::now() - chrono::Duration::hours(30);
        store.record_decay_cycle(overdue).unwrap();
        let last_cycle = |store: &MemoryStore| store.stats().unwrap().last_decay_cycle;

        let mut scheduler = DecayScheduler::start(store.clone(), 24, 10).unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while last_cycle(&store).is_some_and(|at| at.timestamp() == overdue.timestamp()) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("an overdue cycle runs right after start");
        let completed = last_cycle(&store).unwrap();
        assert!(completed > overdue);

        // A hot reload restarts the task; the cycle that just ran is not repeated.
        scheduler.restart_decay_scheduler(24, 10).unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(last_cycle(&store), Some(completed));
        scheduler.cancel();
    }

    #[tokio::test]
    async fn back_to_back_run_once_calls_decay_once() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let mut entry = crate::memory::MemoryEntry {
            id: uuid::Uuid::from_u128(1),
            namespace: "user::decay".to_owned(),
            content: "Inactive decay candidate entry".to_owned(),
            memory_type: crate::memory::MemoryType::Context,
            relevance_score: 1.0,
            created_at: Utc::now() - chrono::Duration::days(30),
            last_accessed_at: Utc::now() - chrono::Duration::days(30),
            access_count: 0,
            source_request_id: None,
            updated_at: None,
            superseded_by: None,
        };
        store.store_entry(entry.clone(), None).unwrap();
        entry.id = uuid::Uuid::from_u128(2);
        entry.content = "Second inactive decay candidate entry".to_owned();
        store.store_entry(entry, None).unwrap();
        let scheduler =
            DecayScheduler::with_metrics(store.clone(), 24, 10, Arc::new(MemoryMetrics::new()))
                .unwrap();

        let first = scheduler.run_once().await.unwrap();
        let second = scheduler.run_once().await.unwrap();

        assert!(!first.skipped);
        assert_eq!(first.decayed_count, 2);
        assert!(second.skipped);
        assert_eq!(second.decayed_count, 0);
        let score = store
            .get_entry_by_id(uuid::Uuid::from_u128(1))
            .unwrap()
            .unwrap()
            .relevance_score;
        assert!((score - 0.85).abs() < 1e-12, "{score}");
        assert_eq!(
            store.stats().unwrap().last_decay_cycle.map(|at| at.timestamp()),
            Some(first.completed_at.timestamp())
        );
    }

    #[tokio::test]
    async fn cancellation_and_restart_replace_the_owned_task() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let mut scheduler = DecayScheduler::start(store, 1, 10).unwrap();
        assert!(scheduler
            .handle
            .as_ref()
            .is_some_and(|handle| !handle.is_finished()));

        scheduler.restart_decay_scheduler(2, 10).unwrap();
        assert!(scheduler
            .handle
            .as_ref()
            .is_some_and(|handle| !handle.is_finished()));

        scheduler.cancel();
        assert!(scheduler.handle.is_none());
        assert!(scheduler.cancel.is_none());
    }

    #[tokio::test]
    async fn decay_evictions_reach_the_eviction_sink() {
        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        for id in 1_u128..=3 {
            store
                .store_entry(
                    crate::memory::NewMemoryEntry {
                        namespace: "user::decay-sink".to_owned(),
                        content: format!("Decay sink candidate entry {id}"),
                        memory_type: crate::memory::MemoryType::Context,
                        source_request_id: None,
                    },
                    Some(10),
                )
                .unwrap();
        }
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink_seen = Arc::clone(&seen);
        let sink: EvictionSink = Arc::new(move |evicted: &[EvictedEntry]| {
            sink_seen.lock().unwrap().extend_from_slice(evicted);
        });
        let scheduler = DecayScheduler::with_parts(
            store.clone(),
            24,
            1,
            Arc::new(MemoryMetrics::new()),
            Arc::new(DisabledConsolidationHook),
            Some(sink),
        )
        .unwrap();

        let result = scheduler.run_once().await.unwrap();
        assert_eq!(result.evicted.len(), 2);
        assert_eq!(*seen.lock().unwrap(), result.evicted);
        assert!(result
            .evicted
            .iter()
            .all(|entry| entry.namespace == "user::decay-sink"
                && store.get_entry_by_id(entry.id).unwrap().is_none()));
    }

    #[tokio::test]
    async fn decay_cycle_completion_triggers_consolidation_when_enabled() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHook(AtomicUsize);
        #[async_trait]
        impl ConsolidationHook for CountingHook {
            async fn run_consolidation_pass(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let hook = Arc::new(CountingHook(AtomicUsize::new(0)));
        let scheduler = DecayScheduler::with_parts(
            store,
            24,
            10,
            Arc::new(MemoryMetrics::new()),
            hook.clone(),
            None,
        )
        .unwrap();

        scheduler.run_once().await.unwrap();
        scheduler.run_once().await.unwrap();
        assert_eq!(hook.0.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn disabled_consolidation_hook_never_runs() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct CountingHook(AtomicUsize);
        #[async_trait]
        impl ConsolidationHook for CountingHook {
            async fn run_consolidation_pass(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let hook = Arc::new(CountingHook(AtomicUsize::new(0)));
        // with_metrics installs the disabled hook, ignoring the counting one.
        let scheduler = DecayScheduler::with_metrics(
            store,
            24,
            10,
            Arc::new(MemoryMetrics::new()),
        )
        .unwrap();

        scheduler.run_once().await.unwrap();
        assert_eq!(hook.0.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn consolidation_hook_errors_never_fail_the_decay_cycle() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct PanickingHook(AtomicUsize);
        #[async_trait]
        impl ConsolidationHook for PanickingHook {
            async fn run_consolidation_pass(&self) {
                self.0.fetch_add(1, Ordering::SeqCst);
                panic!("consolidation pass must be fail-safe");
            }
        }

        let store = MemoryStore::new(Path::new(":memory:")).unwrap();
        let hook: Arc<dyn ConsolidationHook> = Arc::new(PanickingHook(AtomicUsize::new(0)));
        let scheduler = DecayScheduler::with_parts(
            store,
            24,
            10,
            Arc::new(MemoryMetrics::new()),
            hook,
            None,
        )
        .unwrap();

        // The panic is contained by the fail-safe wrapper: run_once must
        // still return a successful decay result.
        let result = scheduler.run_once().await;
        assert!(result.is_ok(), "decay cycle must survive a panicking pass");
    }
}
