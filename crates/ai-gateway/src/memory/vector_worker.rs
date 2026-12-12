//! Vector lifecycle synchronization, recovery and bounded retries
//! (TASK §3.10; findings F16, F18, F19).
//!
//! SQLite is the authority. Every vector write of a memory system goes
//! through its one [`VectorIndexWorker`]: a bounded queue of [`VectorJob`]s
//! that carry ids only, an in-flight set that coalesces duplicate jobs, and
//! a due scan every 60 s. Durable retry state lives in the `memories.vector_*`
//! columns (index) and `memory_vector_pending_deletes` (deletes), so retry
//! deadlines survive ordinary requests and restarts. An index job re-reads
//! the row after the upsert and removes the point when the entry was deleted
//! or superseded meanwhile, so a stale job cannot resurrect it.
//!
//! The connection supervisor builds the tier in the background with bounded
//! backoff: the gateway starts and serves lexical retrieval while Qdrant is
//! down, the tier is installed when Qdrant comes back, and persistent errors
//! (credentials, dimension, configuration) stop the retries.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use chrono::{DateTime, Utc};
use rand::RngExt;
use serde::Serialize;
use tokio::sync::{mpsc, Notify, RwLock};
use tokio::task::{JoinHandle, JoinSet};
use tokio::time::MissedTickBehavior;
use uuid::Uuid;

use super::store::{MemoryStore, PendingVectorDelete};
use super::vector::{
    MemoryVectorTier, VectorErrorClass, VectorTierConnector, VECTOR_INDEX_TIMEOUT,
};
use super::{spawn_store_task, MemoryError};

/// Shared slot holding the installed tier; `None` while not connected.
pub(crate) type VectorTierSlot = Arc<RwLock<Option<Arc<dyn MemoryVectorTier>>>>;

const VECTOR_JOB_QUEUE_CAPACITY: usize = 256;
/// Tier calls running at once.
const VECTOR_WORKER_CONCURRENCY: usize = 4;
const DUE_SCAN_INTERVAL: Duration = Duration::from_secs(60);
/// Rows read per due scan (index retries and pending deletes each).
const DUE_SCAN_LIMIT: usize = 50;
/// Due scans per interval: a full batch triggers another scan once the
/// in-flight set drains, at most this many times per interval.
const MAX_SCANS_PER_INTERVAL: u32 = 20;
const INDEX_RETRY_BASE: Duration = Duration::from_secs(30);
const INDEX_RETRY_CAP: Duration = Duration::from_secs(3_600);
const CONNECT_RETRY_BASE: Duration = Duration::from_secs(5);
const CONNECT_RETRY_CAP: Duration = Duration::from_secs(600);
/// Upper bound for one connection attempt.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(60);
const JITTER_MIN: f64 = 0.9;
const JITTER_MAX: f64 = 1.1;
/// Index passes per job while the row keeps changing under it; after that
/// the row stays pending for the due scan.
const MAX_INDEX_PASSES: usize = 3;
const RECONCILE_PAGE_SIZE: usize = 256;
const RECONCILE_MAX_PAGES: usize = 20;
/// Key prefix of a namespace-wide pending delete.
const NAMESPACE_DELETE_PREFIX: &str = "namespace:";

/// One unit of vector work. Jobs carry identities only: the worker reads
/// the current row from SQLite before and after every tier call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VectorJob {
    /// Index the entry's current content (skipped when missing, superseded,
    /// already indexed or waiting for its retry deadline).
    Index(Uuid),
    /// Remove the entry's point.
    Delete { id: Uuid, namespace: String },
    /// Remove every point whose `namespace` payload equals this namespace.
    DeleteNamespace(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum JobKey {
    Index(Uuid),
    Delete(Uuid),
    Namespace(String),
}

impl VectorJob {
    fn key(&self) -> JobKey {
        match self {
            Self::Index(id) => JobKey::Index(*id),
            Self::Delete { id, .. } => JobKey::Delete(*id),
            Self::DeleteNamespace(namespace) => JobKey::Namespace(namespace.clone()),
        }
    }
}

/// Connection state of the vector tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VectorTierState {
    /// No Qdrant configured.
    Disabled,
    /// Connecting or waiting for the next attempt; lexical retrieval only.
    Connecting,
    /// Tier installed.
    Ready,
    /// Stopped on a persistent error; fix the configuration and save.
    Failed,
}

/// Content-free vector tier status for `GET /admin/memory/stats`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct VectorTierStatus {
    pub state: VectorTierState,
    /// Class of the last failed connection attempt.
    pub error_class: Option<VectorErrorClass>,
    /// Connection attempts made by the current supervisor.
    pub attempts: u32,
    /// When the next connection attempt runs (connecting only).
    pub next_attempt_at: Option<DateTime<Utc>>,
}

impl VectorTierStatus {
    fn with_state(state: VectorTierState) -> Self {
        Self {
            state,
            error_class: None,
            attempts: 0,
            next_attempt_at: None,
        }
    }
}

/// Outcome of one reconciliation pass.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct VectorReconcileReport {
    /// Points read from the collection.
    pub scanned: u64,
    /// Points removed because no active entry of this store owns them.
    pub deleted: u64,
    /// Entries queued for (re)indexing.
    pub requeued: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum VectorReconcileError {
    #[error("the memory vector tier is not ready")]
    NotReady,
    #[error(transparent)]
    Memory(#[from] MemoryError),
}

#[derive(Debug, thiserror::Error)]
pub enum VectorRecreateError {
    #[error("Qdrant is not configured in memory settings")]
    NotConfigured,
    #[error("{0}")]
    Failed(String),
}

type ClockFn = Arc<dyn Fn() -> DateTime<Utc> + Send + Sync>;
type JitterFn = Arc<dyn Fn() -> f64 + Send + Sync>;

/// Wall clock and jitter source for retry deadlines; injectable for tests.
#[derive(Clone)]
pub(crate) struct VectorSchedule {
    now: ClockFn,
    jitter: JitterFn,
}

impl Default for VectorSchedule {
    fn default() -> Self {
        Self {
            now: Arc::new(Utc::now),
            jitter: Arc::new(|| rand::rng().random_range(JITTER_MIN..=JITTER_MAX)),
        }
    }
}

impl VectorSchedule {
    #[cfg(test)]
    pub(crate) fn new(now: ClockFn, jitter: JitterFn) -> Self {
        Self { now, jitter }
    }

    fn now(&self) -> DateTime<Utc> {
        (self.now)()
    }

    fn jitter(&self) -> f64 {
        (self.jitter)().clamp(JITTER_MIN, JITTER_MAX)
    }
}

/// Delay before the next index or delete attempt after `failures` earlier
/// failures: `min(30 s × 2^failures, 1 h) × jitter` (jitter in 0.9–1.1).
pub(crate) fn index_retry_delay(failures: u64, jitter: f64) -> Duration {
    backoff(INDEX_RETRY_BASE, INDEX_RETRY_CAP, failures, jitter)
}

/// Delay after the `attempt`-th failed connection attempt (1-based):
/// `min(5 s × 2^(attempt-1), 10 min) × jitter`.
pub(crate) fn connect_retry_delay(attempt: u32, jitter: f64) -> Duration {
    backoff(
        CONNECT_RETRY_BASE,
        CONNECT_RETRY_CAP,
        u64::from(attempt.saturating_sub(1)),
        jitter,
    )
}

fn backoff(base: Duration, cap: Duration, exponent: u64, jitter: f64) -> Duration {
    let exponent = i32::try_from(exponent.min(32)).unwrap_or(32);
    let delay = (base.as_secs_f64() * 2_f64.powi(exponent)).min(cap.as_secs_f64());
    Duration::from_secs_f64(delay * jitter.clamp(JITTER_MIN, JITTER_MAX))
}

fn deadline_after(start: DateTime<Utc>, delay: Duration) -> DateTime<Utc> {
    start + chrono::Duration::from_std(delay).unwrap_or_else(|_| chrono::Duration::hours(2))
}

fn namespace_delete_key(namespace: &str) -> String {
    format!("{NAMESPACE_DELETE_PREFIX}{namespace}")
}

fn pending_delete_job(pending: &PendingVectorDelete) -> Option<VectorJob> {
    if let Ok(id) = Uuid::parse_str(&pending.key) {
        return Some(VectorJob::Delete {
            id,
            namespace: pending.namespace.clone(),
        });
    }
    pending
        .key
        .starts_with(NAMESPACE_DELETE_PREFIX)
        .then(|| VectorJob::DeleteNamespace(pending.namespace.clone()))
}

struct StatusCell {
    generation: u64,
    status: VectorTierStatus,
}

/// State shared by the worker loop, its jobs, the supervisor and senders.
struct VectorShared {
    store: Arc<MemoryStore>,
    tier: VectorTierSlot,
    jobs: mpsc::Sender<VectorJob>,
    /// Queued or running jobs; the value asks an index job to run once more.
    claims: Mutex<HashMap<JobKey, bool>>,
    status: Mutex<StatusCell>,
    /// Bumped by every (re)configuration; a supervisor of an older
    /// generation can no longer install a tier or report status.
    generation: AtomicU64,
    scan_now: Notify,
    backlog: AtomicBool,
    schedule: VectorSchedule,
}

impl VectorShared {
    fn status(&self) -> VectorTierStatus {
        self.status
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .status
            .clone()
    }

    /// Replace the status unless a newer configuration took over.
    fn set_status(&self, generation: u64, status: VectorTierStatus) -> bool {
        let mut cell = self.status.lock().unwrap_or_else(PoisonError::into_inner);
        if cell.generation > generation {
            return false;
        }
        cell.generation = generation;
        cell.status = status;
        true
    }

    fn next_generation(&self) -> u64 {
        self.generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn is_current(&self, generation: u64) -> bool {
        self.generation.load(Ordering::SeqCst) == generation
    }

    /// Claim `key`; `false` when a job for it is already queued or running
    /// (an index job is then asked to run once more if `rerun_if_busy`).
    fn claim(&self, key: &JobKey, rerun_if_busy: bool) -> bool {
        let mut claims = self.claims.lock().unwrap_or_else(PoisonError::into_inner);
        match claims.get_mut(key) {
            Some(rerun) => {
                if rerun_if_busy && matches!(key, JobKey::Index(_)) {
                    *rerun = true;
                }
                false
            }
            None => {
                claims.insert(key.clone(), false);
                true
            }
        }
    }

    /// End one run: `true` (claim kept) when another run was requested.
    fn finish_run(&self, key: &JobKey) -> bool {
        let mut claims = self.claims.lock().unwrap_or_else(PoisonError::into_inner);
        match claims.get_mut(key) {
            Some(rerun) if *rerun => {
                *rerun = false;
                true
            }
            _ => {
                claims.remove(key);
                false
            }
        }
    }

    fn release(&self, key: &JobKey) {
        self.claims
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(key);
    }

    fn idle(&self) -> bool {
        self.claims
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Queue `job` without waiting. Nothing is queued while no Qdrant is
    /// configured. A full queue records the job durably instead (index:
    /// the row is marked pending; delete: a pending-delete row), so the
    /// due scan picks it up.
    fn submit(&self, job: VectorJob, rerun_if_busy: bool) {
        if self.status().state == VectorTierState::Disabled {
            return;
        }
        let key = job.key();
        if !self.claim(&key, rerun_if_busy) {
            return;
        }
        if let Err(error) = self.jobs.try_send(job) {
            self.release(&key);
            let job = match error {
                mpsc::error::TrySendError::Full(job) => {
                    tracing::warn!(
                        "memory vector queue is full; the job is kept for the next due scan"
                    );
                    job
                }
                mpsc::error::TrySendError::Closed(job) => job,
            };
            self.persist_unqueued(job);
        }
    }

    fn persist_unqueued(&self, job: VectorJob) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let store = Arc::clone(&self.store);
        let now = self.schedule.now();
        runtime.spawn_blocking(move || {
            let result = match &job {
                VectorJob::Index(id) => store.mark_vector_pending(*id).map(drop),
                VectorJob::Delete { id, namespace } => {
                    store.queue_vector_delete(&id.to_string(), namespace, now)
                }
                VectorJob::DeleteNamespace(namespace) => {
                    store.queue_vector_delete(&namespace_delete_key(namespace), namespace, now)
                }
            };
            if let Err(error) = result {
                tracing::warn!(error = %error, "failed to record an unqueued memory vector job");
            }
        });
    }
}

/// Cheap handle that queues vector jobs; never waits, never fails.
#[derive(Clone)]
pub struct VectorJobSender {
    shared: Arc<VectorShared>,
}

impl VectorJobSender {
    /// Queue `job`. A job for an id that is already queued or running is
    /// coalesced; an index job then runs once more after the current run,
    /// so the newest content is indexed.
    pub fn enqueue(&self, job: VectorJob) {
        self.shared.submit(job, true);
    }

    /// A sender with no worker behind it, for tests that inspect queued jobs.
    #[cfg(test)]
    pub(crate) fn detached() -> (Self, mpsc::Receiver<VectorJob>) {
        let store = MemoryStore::new(std::path::Path::new(":memory:"))
            .expect("in-memory memory store should initialize");
        let (shared, receiver) = VectorShared::new(
            Arc::new(store),
            Arc::new(RwLock::new(None)),
            VectorTierState::Ready,
            VectorSchedule::default(),
        );
        (Self { shared }, receiver)
    }
}

impl VectorShared {
    fn new(
        store: Arc<MemoryStore>,
        tier: VectorTierSlot,
        state: VectorTierState,
        schedule: VectorSchedule,
    ) -> (Arc<Self>, mpsc::Receiver<VectorJob>) {
        let (jobs, receiver) = mpsc::channel(VECTOR_JOB_QUEUE_CAPACITY);
        let shared = Arc::new(Self {
            store,
            tier,
            jobs,
            claims: Mutex::new(HashMap::new()),
            status: Mutex::new(StatusCell {
                generation: 0,
                status: VectorTierStatus::with_state(state),
            }),
            generation: AtomicU64::new(0),
            scan_now: Notify::new(),
            backlog: AtomicBool::new(false),
            schedule,
        });
        (shared, receiver)
    }
}

struct Supervisor {
    handle: Option<JoinHandle<()>>,
    connector: Option<Arc<dyn VectorTierConnector>>,
}

/// The vector worker and connection supervisor of one memory system.
/// Dropping it aborts the worker, its running jobs and the supervisor.
pub(crate) struct VectorIndexWorker {
    shared: Arc<VectorShared>,
    worker: JoinHandle<()>,
    supervisor: tokio::sync::Mutex<Supervisor>,
}

impl VectorIndexWorker {
    /// Start the worker. `ready` tells whether `tier` already holds a tier
    /// (state `ready`) or not (state `disabled` until configured).
    pub(crate) fn start(
        store: Arc<MemoryStore>,
        tier: VectorTierSlot,
        ready: bool,
        schedule: VectorSchedule,
    ) -> Self {
        let state = if ready {
            VectorTierState::Ready
        } else {
            VectorTierState::Disabled
        };
        let (shared, receiver) = VectorShared::new(store, tier, state, schedule);
        let worker = tokio::spawn(run_worker(Arc::clone(&shared), receiver));
        Self {
            shared,
            worker,
            supervisor: tokio::sync::Mutex::new(Supervisor {
                handle: None,
                connector: None,
            }),
        }
    }

    pub(crate) fn sender(&self) -> VectorJobSender {
        VectorJobSender {
            shared: Arc::clone(&self.shared),
        }
    }

    pub(crate) fn enqueue(&self, job: VectorJob) {
        self.shared.submit(job, true);
    }

    pub(crate) fn status(&self) -> VectorTierStatus {
        self.shared.status()
    }

    /// Replace the connection: the previous supervisor is aborted and the
    /// tier cleared; with a connector a new supervisor connects in the
    /// background (`connecting`), without one the tier is `disabled`.
    pub(crate) async fn configure(&self, connector: Option<Arc<dyn VectorTierConnector>>) {
        let mut supervisor = self.supervisor.lock().await;
        let initial = if connector.is_some() {
            VectorTierState::Connecting
        } else {
            VectorTierState::Disabled
        };
        let generation = self.stop_locked(&mut supervisor, initial).await;
        supervisor.connector = connector.clone();
        if let Some(connector) = connector {
            self.spawn_locked(&mut supervisor, connector, generation);
        }
    }

    /// Install `tier` directly (tests and embedders without a connector);
    /// stops any supervisor.
    pub(crate) async fn install(&self, tier: Option<Arc<dyn MemoryVectorTier>>) {
        let mut supervisor = self.supervisor.lock().await;
        if let Some(handle) = supervisor.handle.take() {
            handle.abort();
        }
        let generation = self.shared.next_generation();
        let ready = tier.is_some();
        {
            let mut slot = self.shared.tier.write().await;
            *slot = tier;
            let state = if ready {
                VectorTierState::Ready
            } else {
                VectorTierState::Disabled
            };
            self.shared
                .set_status(generation, VectorTierStatus::with_state(state));
        }
        if ready {
            self.shared.scan_now.notify_one();
        }
    }

    /// Delete the collection, queue every entry for re-indexing and restart
    /// the supervisor, which recreates the collection on connect.
    pub(crate) async fn recreate_collection(&self) -> Result<(), VectorRecreateError> {
        let mut supervisor = self.supervisor.lock().await;
        let connector = supervisor
            .connector
            .clone()
            .ok_or(VectorRecreateError::NotConfigured)?;
        let generation = self
            .stop_locked(&mut supervisor, VectorTierState::Connecting)
            .await;
        let deleted = connector.delete_collection().await;
        if deleted.is_ok() {
            let store = Arc::clone(&self.shared.store);
            if let Err(error) =
                spawn_store_task(move || store.mark_all_vector_entries_pending()).await
            {
                tracing::warn!(error = %error, "failed to queue memory entries for re-indexing after the collection was deleted");
            }
        }
        // Reconnect either way, so a failed delete leaves the tier as it was.
        self.spawn_locked(&mut supervisor, connector, generation);
        deleted.map_err(|(_, message)| VectorRecreateError::Failed(message))
    }

    pub(crate) async fn reconcile(&self) -> Result<VectorReconcileReport, VectorReconcileError> {
        reconcile(&self.shared).await
    }

    #[cfg(test)]
    pub(crate) fn request_scan(&self) {
        self.shared.scan_now.notify_one();
    }

    /// Abort the supervisor, start a new generation and clear the tier.
    async fn stop_locked(&self, supervisor: &mut Supervisor, state: VectorTierState) -> u64 {
        if let Some(handle) = supervisor.handle.take() {
            handle.abort();
        }
        let generation = self.shared.next_generation();
        let mut slot = self.shared.tier.write().await;
        *slot = None;
        self.shared
            .set_status(generation, VectorTierStatus::with_state(state));
        generation
    }

    fn spawn_locked(
        &self,
        supervisor: &mut Supervisor,
        connector: Arc<dyn VectorTierConnector>,
        generation: u64,
    ) {
        supervisor.handle = Some(tokio::spawn(supervise(
            Arc::clone(&self.shared),
            connector,
            generation,
        )));
    }
}

impl Drop for VectorIndexWorker {
    fn drop(&mut self) {
        self.worker.abort();
        if let Some(handle) = self.supervisor.get_mut().handle.take() {
            handle.abort();
        }
    }
}

/// The worker loop: runs queued jobs (bounded concurrency) and the due scan.
/// Running jobs live in the loop's `JoinSet`, so aborting the loop aborts them.
async fn run_worker(shared: Arc<VectorShared>, mut receiver: mpsc::Receiver<VectorJob>) {
    let mut running = JoinSet::new();
    let mut interval = tokio::time::interval(DUE_SCAN_INTERVAL);
    interval.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let mut scans_left = MAX_SCANS_PER_INTERVAL;
    loop {
        tokio::select! {
            Some(_) = running.join_next(), if !running.is_empty() => {}
            job = receiver.recv(), if running.len() < VECTOR_WORKER_CONCURRENCY => match job {
                Some(job) => {
                    running.spawn(run_job(Arc::clone(&shared), job));
                }
                None => break,
            },
            _ = interval.tick() => {
                scans_left = MAX_SCANS_PER_INTERVAL - 1;
                scan_due(&shared).await;
            }
            () = shared.scan_now.notified() => {
                if scans_left > 0 {
                    scans_left -= 1;
                    scan_due(&shared).await;
                }
            }
        }
    }
}

/// Releases a job's claim if the job ends without finishing normally.
struct ClaimGuard<'a> {
    shared: &'a VectorShared,
    key: &'a JobKey,
    armed: bool,
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.shared.release(self.key);
        }
    }
}

async fn run_job(shared: Arc<VectorShared>, job: VectorJob) {
    let key = job.key();
    let mut guard = ClaimGuard {
        shared: &shared,
        key: &key,
        armed: true,
    };
    loop {
        match &job {
            VectorJob::Index(id) => index_entry(&shared, *id).await,
            VectorJob::Delete { id, namespace } => {
                apply_delete(&shared, DeleteTarget::Entry(*id), namespace).await;
            }
            VectorJob::DeleteNamespace(namespace) => {
                apply_delete(&shared, DeleteTarget::Namespace(namespace), namespace).await;
            }
        }
        if !shared.finish_run(&key) {
            break;
        }
    }
    guard.armed = false;
    drop(guard);
    if shared.idle() && shared.backlog.swap(false, Ordering::SeqCst) {
        shared.scan_now.notify_one();
    }
}

/// Queue due index retries and pending deletes (bounded batches).
async fn scan_due(shared: &Arc<VectorShared>) {
    if shared.tier.read().await.is_none() {
        return;
    }
    let now = shared.schedule.now();
    let store = Arc::clone(&shared.store);
    let due = spawn_store_task(move || {
        Ok((
            store.list_pending_vector_retries(now, DUE_SCAN_LIMIT)?,
            store.list_due_vector_deletes(now, DUE_SCAN_LIMIT)?,
        ))
    })
    .await;
    let (retries, deletes) = match due {
        Ok(due) => due,
        Err(error) => {
            tracing::warn!(error = %error, "memory vector due scan failed");
            return;
        }
    };
    if retries.len() >= DUE_SCAN_LIMIT || deletes.len() >= DUE_SCAN_LIMIT {
        shared.backlog.store(true, Ordering::SeqCst);
    }
    for candidate in retries {
        shared.submit(VectorJob::Index(candidate.entry.id), false);
    }
    for pending in &deletes {
        match pending_delete_job(pending) {
            Some(job) => shared.submit(job, false),
            None => tracing::warn!("skipping an unreadable pending memory vector delete"),
        }
    }
}

/// Index the entry's current content. The row is read before the upsert
/// and checked again when marking it indexed; a row that was deleted or
/// superseded meanwhile loses the point just written, a changed row is
/// indexed again.
async fn index_entry(shared: &Arc<VectorShared>, id: Uuid) {
    let mut upserted_namespace: Option<String> = None;
    for _ in 0..MAX_INDEX_PASSES {
        let store = Arc::clone(&shared.store);
        let target = match spawn_store_task(move || store.vector_index_target(id)).await {
            Ok(target) => target,
            Err(error) => {
                tracing::warn!(entry_id = %id, error = %error, "memory vector index skipped: store read failed");
                return;
            }
        };
        let target = match target {
            Some(target) if target.entry.superseded_by.is_none() => target,
            _ => {
                // Deleted or superseded: never keep a point for it.
                if let Some(namespace) = upserted_namespace {
                    apply_delete(shared, DeleteTarget::Entry(id), &namespace).await;
                }
                return;
            }
        };
        let now = shared.schedule.now();
        if target.status == "indexed" || target.next_retry_at.is_some_and(|at| at > now) {
            // Up to date, or waiting for its retry deadline.
            return;
        }
        let Some(tier) = shared.tier.read().await.clone() else {
            // Not connected: the row stays pending for the due scan after
            // the tier is installed.
            return;
        };
        let failure =
            match tokio::time::timeout(VECTOR_INDEX_TIMEOUT, tier.index(&target.entry)).await {
                Ok(Ok(())) => None,
                Ok(Err(error)) => Some(error.to_string()),
                Err(_) => Some("vector indexing timed out".to_owned()),
            };
        if let Some(error) = failure {
            schedule_index_retry(shared, id, target.retry_count, now, error).await;
            return;
        }
        upserted_namespace = Some(target.entry.namespace.clone());
        let store = Arc::clone(&shared.store);
        let hash = target.content_hash.clone();
        match spawn_store_task(move || {
            store.mark_vector_indexed_if_current(id, hash.as_deref(), now)
        })
        .await
        {
            Ok(true) => return,
            // Changed, superseded or deleted after the read: check again.
            Ok(false) => {}
            Err(error) => {
                tracing::warn!(entry_id = %id, error = %error, "failed to mark memory vector indexed");
                return;
            }
        }
    }
    tracing::debug!(entry_id = %id, "memory entry kept changing during indexing; left for the due scan");
}

async fn schedule_index_retry(
    shared: &Arc<VectorShared>,
    id: Uuid,
    failures: u64,
    attempted_at: DateTime<Utc>,
    error: String,
) {
    let next_retry_at = deadline_after(
        attempted_at,
        index_retry_delay(failures, shared.schedule.jitter()),
    );
    let store = Arc::clone(&shared.store);
    let message = error.clone();
    match spawn_store_task(move || {
        store.mark_vector_retry(id, attempted_at, next_retry_at, &message)
    })
    .await
    {
        Ok(_) => tracing::warn!(
            entry_id = %id,
            failures = failures.saturating_add(1),
            next_retry_at = %next_retry_at,
            error = %error,
            "memory vector indexing failed; retry scheduled"
        ),
        Err(store_error) => {
            tracing::warn!(entry_id = %id, error = %store_error, "failed to record a memory vector retry")
        }
    }
}

#[derive(Clone, Copy)]
enum DeleteTarget<'a> {
    Entry(Uuid),
    Namespace(&'a str),
}

impl DeleteTarget<'_> {
    fn key(&self) -> String {
        match self {
            Self::Entry(id) => id.to_string(),
            Self::Namespace(namespace) => namespace_delete_key(namespace),
        }
    }
}

/// Run one delete. Without a connected tier it is recorded as a pending
/// delete; a failure schedules a retry with backoff. `true` when applied.
async fn apply_delete(
    shared: &Arc<VectorShared>,
    target: DeleteTarget<'_>,
    namespace: &str,
) -> bool {
    if shared.status().state == VectorTierState::Disabled {
        return false;
    }
    let key = target.key();
    let namespace = namespace.to_owned();
    let tier = shared.tier.read().await.clone();
    let Some(tier) = tier else {
        let store = Arc::clone(&shared.store);
        let now = shared.schedule.now();
        if let Err(error) =
            spawn_store_task(move || store.queue_vector_delete(&key, &namespace, now)).await
        {
            tracing::warn!(error = %error, "failed to record a pending memory vector delete");
        }
        return false;
    };
    let attempted_at = shared.schedule.now();
    let result = match target {
        DeleteTarget::Entry(id) => {
            tokio::time::timeout(VECTOR_INDEX_TIMEOUT, tier.delete_entry(id)).await
        }
        DeleteTarget::Namespace(scope) => {
            tokio::time::timeout(VECTOR_INDEX_TIMEOUT, tier.delete_namespace(scope)).await
        }
    };
    let failure = match result {
        Ok(Ok(())) => None,
        Ok(Err(error)) => Some(error.to_string()),
        Err(_) => Some("vector delete timed out".to_owned()),
    };
    let reindex_namespace = matches!(target, DeleteTarget::Namespace(_));
    let jitter = shared.schedule.jitter();
    let store = Arc::clone(&shared.store);
    let outcome = spawn_store_task(move || match failure {
        None => {
            store.clear_vector_delete(&key)?;
            // Entries written to the namespace since the clear may have
            // lost their points to this delete: index them again.
            let requeued = if reindex_namespace {
                store.mark_namespace_vectors_pending(&namespace)?
            } else {
                0
            };
            Ok(DeleteOutcome::Applied { requeued })
        }
        Some(error) => {
            let failures = store.vector_delete_attempts(&key)?;
            let next_attempt_at = deadline_after(attempted_at, index_retry_delay(failures, jitter));
            store.record_vector_delete_failure(&key, &namespace, next_attempt_at, &error)?;
            Ok(DeleteOutcome::Retry {
                failures: failures.saturating_add(1),
                next_attempt_at,
                error,
            })
        }
    })
    .await;
    match outcome {
        Ok(DeleteOutcome::Applied { requeued }) => {
            if requeued > 0 {
                shared.scan_now.notify_one();
            }
            true
        }
        Ok(DeleteOutcome::Retry {
            failures,
            next_attempt_at,
            error,
        }) => {
            tracing::warn!(
                failures,
                next_attempt_at = %next_attempt_at,
                error = %error,
                "memory vector delete failed; retry scheduled"
            );
            false
        }
        Err(error) => {
            tracing::warn!(error = %error, "failed to record a memory vector delete");
            false
        }
    }
}

enum DeleteOutcome {
    Applied {
        requeued: u64,
    },
    Retry {
        failures: u64,
        next_attempt_at: DateTime<Utc>,
        error: String,
    },
}

/// Connect until success or a persistent failure, then install the tier,
/// queue unindexed rows and run one reconciliation pass.
async fn supervise(
    shared: Arc<VectorShared>,
    connector: Arc<dyn VectorTierConnector>,
    generation: u64,
) {
    let mut attempts: u32 = 0;
    loop {
        attempts = attempts.saturating_add(1);
        let outcome = match tokio::time::timeout(CONNECT_TIMEOUT, connector.connect()).await {
            Ok(outcome) => outcome,
            Err(_) => Err((
                VectorErrorClass::Unavailable,
                "vector tier connection timed out".to_owned(),
            )),
        };
        match outcome {
            Ok(tier) => {
                {
                    let mut slot = shared.tier.write().await;
                    if !shared.is_current(generation) {
                        return;
                    }
                    *slot = Some(tier);
                    shared.set_status(
                        generation,
                        VectorTierStatus {
                            attempts,
                            ..VectorTierStatus::with_state(VectorTierState::Ready)
                        },
                    );
                }
                tracing::info!(attempts, "memory vector tier connected");
                match reconcile(&shared).await {
                    Ok(report) => tracing::info!(
                        scanned = report.scanned,
                        deleted = report.deleted,
                        requeued = report.requeued,
                        "memory vector reconciliation completed"
                    ),
                    Err(error) => {
                        tracing::warn!(error = %error, "memory vector reconciliation failed")
                    }
                }
                return;
            }
            Err((class, message)) if class.is_persistent() => {
                shared.set_status(
                    generation,
                    VectorTierStatus {
                        state: VectorTierState::Failed,
                        error_class: Some(class),
                        attempts,
                        next_attempt_at: None,
                    },
                );
                tracing::warn!(
                    error_class = ?class,
                    error = %message,
                    "memory vector tier cannot connect; retrying stopped, lexical retrieval continues; fix the Qdrant settings and save"
                );
                return;
            }
            Err((class, message)) => {
                let delay = connect_retry_delay(attempts, shared.schedule.jitter());
                let next_attempt_at = deadline_after(shared.schedule.now(), delay);
                if !shared.set_status(
                    generation,
                    VectorTierStatus {
                        state: VectorTierState::Connecting,
                        error_class: Some(class),
                        attempts,
                        next_attempt_at: Some(next_attempt_at),
                    },
                ) {
                    return;
                }
                tracing::warn!(
                    error_class = ?class,
                    error = %message,
                    attempts,
                    next_attempt_at = %next_attempt_at,
                    "memory vector tier unavailable; lexical retrieval continues; retrying"
                );
                tokio::time::sleep(delay).await;
            }
        }
    }
}

/// One bounded pass: queue `not_configured` rows, read at most
/// `RECONCILE_MAX_PAGES` pages of points, delete points of a namespace this
/// store knows that no active entry owns, and re-index entries whose point
/// lacks the right `namespace` payload. Points of any other namespace, or
/// without one, are left alone: they may belong to another memory database
/// writing to the same collection.
async fn reconcile(
    shared: &Arc<VectorShared>,
) -> Result<VectorReconcileReport, VectorReconcileError> {
    let tier = shared
        .tier
        .read()
        .await
        .clone()
        .ok_or(VectorReconcileError::NotReady)?;
    let mut report = VectorReconcileReport::default();
    let store = Arc::clone(&shared.store);
    report.requeued =
        spawn_store_task(move || store.mark_unconfigured_vector_entries_pending()).await?;
    let mut offset = None;
    for _ in 0..RECONCILE_MAX_PAGES {
        let page = tokio::time::timeout(
            VECTOR_INDEX_TIMEOUT,
            tier.scroll_point_ids(offset, RECONCILE_PAGE_SIZE),
        )
        .await
        .map_err(|_| MemoryError::Qdrant("Qdrant scroll timed out".to_owned()))??;
        report.scanned = report.scanned.saturating_add(page.points.len() as u64);
        let ids = page.points.iter().map(|point| point.id).collect::<Vec<_>>();
        let namespaces = page
            .points
            .iter()
            .filter_map(|point| point.namespace.clone())
            .collect::<BTreeSet<_>>();
        let store = Arc::clone(&shared.store);
        let (active, known) = spawn_store_task(move || {
            Ok((
                store.active_entry_namespaces(&ids)?,
                store.known_namespaces(&namespaces)?,
            ))
        })
        .await?;
        let mut stale_payload = Vec::new();
        for point in &page.points {
            match active.get(&point.id) {
                None => {
                    let Some(namespace) = point
                        .namespace
                        .as_deref()
                        .filter(|namespace| known.contains(*namespace))
                    else {
                        continue;
                    };
                    let key = JobKey::Delete(point.id);
                    if shared.claim(&key, false) {
                        if apply_delete(shared, DeleteTarget::Entry(point.id), namespace).await {
                            report.deleted = report.deleted.saturating_add(1);
                        }
                        shared.release(&key);
                    }
                }
                Some(namespace) if point.namespace.as_deref() != Some(namespace.as_str()) => {
                    stale_payload.push(point.id);
                }
                Some(_) => {}
            }
        }
        if !stale_payload.is_empty() {
            let store = Arc::clone(&shared.store);
            let marked =
                spawn_store_task(move || store.mark_vector_entries_pending(&stale_payload)).await?;
            report.requeued = report.requeued.saturating_add(marked);
        }
        offset = page.next_offset;
        if offset.is_none() {
            break;
        }
    }
    shared.scan_now.notify_one();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::Path;
    use std::sync::atomic::{AtomicI64, AtomicUsize};

    use async_trait::async_trait;

    use super::*;
    use crate::memory::vector::{VectorMatch, VectorPoint, VectorPointPage};
    use crate::memory::{MemoryEntry, MemoryType, NewMemoryEntry};

    /// A tier keeping its points in memory; `fail` makes every call fail,
    /// `gate` holds `index` calls until released.
    #[derive(Default)]
    struct FakeTier {
        points: Mutex<HashMap<Uuid, String>>,
        index_calls: AtomicUsize,
        delete_calls: AtomicUsize,
        fail: AtomicBool,
        gate: Option<Arc<tokio::sync::Semaphore>>,
        entered: Notify,
    }

    impl FakeTier {
        fn gated() -> (Arc<Self>, Arc<tokio::sync::Semaphore>) {
            let gate = Arc::new(tokio::sync::Semaphore::new(0));
            (
                Arc::new(Self {
                    gate: Some(Arc::clone(&gate)),
                    ..Self::default()
                }),
                gate,
            )
        }

        fn point_ids(&self) -> HashSet<Uuid> {
            self.points.lock().unwrap().keys().copied().collect()
        }

        fn check(&self) -> Result<(), MemoryError> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(MemoryError::Qdrant(
                    "Qdrant upsert failed: unavailable".to_owned(),
                ));
            }
            Ok(())
        }
    }

    #[async_trait]
    impl MemoryVectorTier for FakeTier {
        async fn index(&self, entry: &MemoryEntry) -> Result<(), MemoryError> {
            self.index_calls.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_one();
            if let Some(gate) = &self.gate {
                gate.acquire().await.unwrap().forget();
            }
            self.check()?;
            self.points
                .lock()
                .unwrap()
                .insert(entry.id, entry.namespace.clone());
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

        async fn delete_entry(&self, id: Uuid) -> Result<(), MemoryError> {
            self.delete_calls.fetch_add(1, Ordering::SeqCst);
            self.check()?;
            self.points.lock().unwrap().remove(&id);
            Ok(())
        }

        async fn delete_namespace(&self, namespace: &str) -> Result<(), MemoryError> {
            self.check()?;
            self.points
                .lock()
                .unwrap()
                .retain(|_, point_namespace| point_namespace != namespace);
            Ok(())
        }

        async fn scroll_point_ids(
            &self,
            offset: Option<Uuid>,
            limit: usize,
        ) -> Result<VectorPointPage, MemoryError> {
            let mut ids = self.point_ids().into_iter().collect::<Vec<_>>();
            ids.sort();
            let start = offset.map_or(0, |offset| {
                ids.iter().position(|id| *id == offset).unwrap_or(ids.len())
            });
            let points = self.points.lock().unwrap().clone();
            let page = ids
                .iter()
                .skip(start)
                .take(limit)
                .map(|id| VectorPoint {
                    id: *id,
                    namespace: Some(points[id].clone()).filter(|namespace| !namespace.is_empty()),
                })
                .collect();
            Ok(VectorPointPage {
                points: page,
                next_offset: ids.get(start + limit).copied(),
            })
        }
    }

    struct TestClock(AtomicI64);

    impl TestClock {
        fn new() -> Arc<Self> {
            Arc::new(Self(AtomicI64::new(1_900_000_000)))
        }
        fn now(&self) -> DateTime<Utc> {
            DateTime::from_timestamp(self.0.load(Ordering::SeqCst), 0).unwrap()
        }
        fn advance(&self, seconds: i64) {
            self.0.fetch_add(seconds, Ordering::SeqCst);
        }
    }

    fn fixed_schedule(clock: &Arc<TestClock>) -> VectorSchedule {
        let clock = Arc::clone(clock);
        VectorSchedule::new(Arc::new(move || clock.now()), Arc::new(|| 1.0))
    }

    fn store() -> Arc<MemoryStore> {
        Arc::new(MemoryStore::new(Path::new(":memory:")).unwrap())
    }

    fn insert(store: &MemoryStore, namespace: &str, content: &str) -> MemoryEntry {
        store
            .store_entry(
                NewMemoryEntry {
                    namespace: namespace.to_owned(),
                    content: content.to_owned(),
                    memory_type: MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap()
    }

    fn worker_with(
        store: &Arc<MemoryStore>,
        tier: Option<Arc<FakeTier>>,
        clock: &Arc<TestClock>,
    ) -> VectorIndexWorker {
        let ready = tier.is_some();
        let slot: VectorTierSlot = Arc::new(RwLock::new(
            tier.map(|tier| tier as Arc<dyn MemoryVectorTier>),
        ));
        VectorIndexWorker::start(Arc::clone(store), slot, ready, fixed_schedule(clock))
    }

    /// Polls every 10 ms (virtual time under `start_paused`), up to 30 s.
    async fn eventually(what: &str, mut condition: impl FnMut() -> bool) {
        for _ in 0..3_000 {
            if condition() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for {what}");
    }

    fn vector_row(store: &MemoryStore, id: Uuid) -> (String, Option<i64>, i64) {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT vector_index_status, vector_next_retry_at, vector_retry_count
                 FROM memories WHERE id = ?1",
                [id.to_string()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .unwrap()
    }

    fn pending_delete_count(store: &MemoryStore) -> i64 {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memory_vector_pending_deletes",
                [],
                |row| row.get(0),
            )
            .unwrap()
    }

    #[test]
    fn backoff_schedules_double_and_cap_with_bounded_jitter() {
        let index = (0..9)
            .map(|failures| index_retry_delay(failures, 1.0).as_secs())
            .collect::<Vec<_>>();
        assert_eq!(index, vec![30, 60, 120, 240, 480, 960, 1_920, 3_600, 3_600]);
        assert_eq!(index_retry_delay(u64::MAX, 1.0), Duration::from_secs(3_600));
        assert_eq!(index_retry_delay(0, 0.9).as_secs(), 27);
        assert_eq!(index_retry_delay(0, 1.1).as_secs(), 33);
        assert_eq!(index_retry_delay(7, 1.1).as_secs(), 3_960);
        // Out-of-range jitter is clamped to ±10 %.
        assert_eq!(index_retry_delay(0, 5.0).as_secs(), 33);
        assert_eq!(index_retry_delay(0, 0.0).as_secs(), 27);

        let connect = (1..=10)
            .map(|attempt| connect_retry_delay(attempt, 1.0).as_secs())
            .collect::<Vec<_>>();
        assert_eq!(connect, vec![5, 10, 20, 40, 80, 160, 320, 600, 600, 600]);

        let jitter = VectorSchedule::default();
        for _ in 0..100 {
            let value = jitter.jitter();
            assert!((JITTER_MIN..=JITTER_MAX).contains(&value), "{value}");
        }
    }

    #[tokio::test]
    async fn failed_index_attempts_back_off_and_recover() {
        let store = store();
        let clock = TestClock::new();
        let tier = Arc::new(FakeTier::default());
        tier.fail.store(true, Ordering::SeqCst);
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let entry = insert(&store, "user::backoff", "Backoff schedule test content");
        let start = clock.now().timestamp();

        worker.enqueue(VectorJob::Index(entry.id));
        eventually("first retry", || vector_row(&store, entry.id).0 == "retry").await;
        assert_eq!(
            vector_row(&store, entry.id),
            ("retry".to_owned(), Some(start + 30), 1)
        );

        // Not due yet: a scan does nothing.
        worker.request_scan();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(tier.index_calls.load(Ordering::SeqCst), 1);

        clock.advance(30);
        worker.request_scan();
        eventually("second retry", || vector_row(&store, entry.id).2 == 2).await;
        assert_eq!(
            vector_row(&store, entry.id),
            ("retry".to_owned(), Some(start + 30 + 60), 2)
        );

        tier.fail.store(false, Ordering::SeqCst);
        clock.advance(60);
        worker.request_scan();
        eventually("indexed", || vector_row(&store, entry.id).0 == "indexed").await;
        assert_eq!(
            vector_row(&store, entry.id),
            ("indexed".to_owned(), None, 0)
        );
        assert_eq!(tier.point_ids(), HashSet::from([entry.id]));
        assert_eq!(tier.index_calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn concurrent_enqueues_of_one_id_index_it_once() {
        let store = store();
        let clock = TestClock::new();
        let (tier, gate) = FakeTier::gated();
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let entry = insert(&store, "user::dedupe", "Concurrent enqueue dedupe content");

        let sender = worker.sender();
        let tasks = (0..16)
            .map(|_| {
                let sender = sender.clone();
                tokio::spawn(async move { sender.enqueue(VectorJob::Index(entry.id)) })
            })
            .collect::<Vec<_>>();
        for task in tasks {
            task.await.unwrap();
        }
        tier.entered.notified().await;
        // More enqueues while the call is running are coalesced too.
        for _ in 0..8 {
            worker.enqueue(VectorJob::Index(entry.id));
        }
        gate.add_permits(16);
        eventually("indexed", || vector_row(&store, entry.id).0 == "indexed").await;
        eventually("idle", || worker.shared.idle()).await;
        assert_eq!(tier.index_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn deleting_during_a_slow_index_leaves_no_point() {
        let store = store();
        let clock = TestClock::new();
        let (tier, gate) = FakeTier::gated();
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let entry = insert(&store, "user::slow", "Slow index racing a delete");

        worker.enqueue(VectorJob::Index(entry.id));
        tier.entered.notified().await;
        assert!(store.delete_entry(entry.id).unwrap());
        worker.enqueue(VectorJob::Delete {
            id: entry.id,
            namespace: entry.namespace.clone(),
        });
        eventually("delete issued", || {
            tier.delete_calls.load(Ordering::SeqCst) == 1
        })
        .await;
        // The slow upsert now lands after the delete...
        gate.add_permits(1);
        // ...and the job's re-check removes the point it just wrote.
        eventually("second delete", || {
            tier.delete_calls.load(Ordering::SeqCst) == 2
        })
        .await;
        eventually("idle", || worker.shared.idle()).await;
        assert!(tier.point_ids().is_empty());
    }

    #[tokio::test]
    async fn an_edit_during_indexing_is_indexed_with_the_new_content() {
        let store = store();
        let clock = TestClock::new();
        let (tier, gate) = FakeTier::gated();
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let entry = insert(&store, "user::edit-race", "Content before the edit lands");

        worker.enqueue(VectorJob::Index(entry.id));
        tier.entered.notified().await;
        store
            .update_entry(entry.id, "Content after the edit landed", "fact")
            .unwrap()
            .unwrap();
        worker.enqueue(VectorJob::Index(entry.id));
        gate.add_permits(2);
        eventually("indexed", || vector_row(&store, entry.id).0 == "indexed").await;
        eventually("idle", || worker.shared.idle()).await;
        assert_eq!(tier.index_calls.load(Ordering::SeqCst), 2);
        let target = store.vector_index_target(entry.id).unwrap().unwrap();
        assert_eq!(target.status, "indexed");
    }

    #[tokio::test]
    async fn deletes_issued_during_an_outage_are_applied_after_recovery() {
        let store = store();
        let clock = TestClock::new();
        let tier = Arc::new(FakeTier::default());
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let entry = insert(&store, "user::outage", "Delete during an outage content");
        worker.enqueue(VectorJob::Index(entry.id));
        eventually("indexed", || tier.point_ids().contains(&entry.id)).await;

        tier.fail.store(true, Ordering::SeqCst);
        assert!(store.delete_entry(entry.id).unwrap());
        worker.enqueue(VectorJob::Delete {
            id: entry.id,
            namespace: entry.namespace.clone(),
        });
        eventually("pending delete", || pending_delete_count(&store) == 1).await;
        assert_eq!(
            store.vector_delete_attempts(&entry.id.to_string()).unwrap(),
            1
        );
        assert!(tier.point_ids().contains(&entry.id));

        tier.fail.store(false, Ordering::SeqCst);
        clock.advance(31);
        worker.request_scan();
        eventually("pending delete applied", || {
            pending_delete_count(&store) == 0
        })
        .await;
        assert!(tier.point_ids().is_empty());
    }

    #[tokio::test]
    async fn deletes_without_a_connected_tier_wait_for_it() {
        let store = store();
        let clock = TestClock::new();
        let worker = worker_with(&store, None, &clock);
        let entry = insert(&store, "user::later", "Deleted before Qdrant connected");

        // Disabled (no Qdrant configured): nothing is recorded.
        worker.enqueue(VectorJob::Delete {
            id: entry.id,
            namespace: entry.namespace.clone(),
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(pending_delete_count(&store), 0);

        // Configured but not connected: the delete is kept.
        let connector = Arc::new(ScriptedConnector::new(vec![], None));
        worker
            .configure(Some(connector.clone() as Arc<dyn VectorTierConnector>))
            .await;
        worker.enqueue(VectorJob::Delete {
            id: entry.id,
            namespace: entry.namespace.clone(),
        });
        eventually("queued delete", || pending_delete_count(&store) == 1).await;

        let tier = Arc::new(FakeTier::default());
        tier.points
            .lock()
            .unwrap()
            .insert(entry.id, entry.namespace.clone());
        worker
            .install(Some(Arc::clone(&tier) as Arc<dyn MemoryVectorTier>))
            .await;
        eventually("applied after connect", || {
            pending_delete_count(&store) == 0
        })
        .await;
        assert!(tier.point_ids().is_empty());
    }

    #[tokio::test]
    async fn namespace_deletes_keep_neighbouring_namespaces_and_requeue_new_entries() {
        let store = store();
        let clock = TestClock::new();
        let tier = Arc::new(FakeTier::default());
        let worker = worker_with(&store, Some(Arc::clone(&tier)), &clock);
        let cleared = insert(&store, "user::team", "Entry in the cleared namespace");
        let child = insert(
            &store,
            "user::team::child",
            "Entry in a neighbouring namespace",
        );
        for entry in [&cleared, &child] {
            worker.enqueue(VectorJob::Index(entry.id));
        }
        eventually("indexed", || tier.point_ids().len() == 2).await;

        worker.enqueue(VectorJob::DeleteNamespace("user::team".to_owned()));
        // The cleared namespace's row still exists here (an entry written
        // after the clear), so it is indexed again; the neighbour keeps its
        // point and is never re-indexed.
        eventually("re-indexed", || {
            tier.index_calls.load(Ordering::SeqCst) == 3
        })
        .await;
        eventually("idle", || worker.shared.idle()).await;
        assert_eq!(tier.point_ids(), HashSet::from([cleared.id, child.id]));
        assert_eq!(vector_row(&store, cleared.id).0, "indexed");
        assert_eq!(vector_row(&store, child.id).0, "indexed");
    }

    /// Connector answering from a script, then `final_outcome` forever
    /// (`None`: never completes).
    struct ScriptedConnector {
        script: Mutex<Vec<VectorErrorClass>>,
        tier: Option<Arc<FakeTier>>,
        calls: AtomicUsize,
        live: Arc<AtomicUsize>,
        deleted_collections: AtomicUsize,
    }

    impl ScriptedConnector {
        fn new(script: Vec<VectorErrorClass>, tier: Option<Arc<FakeTier>>) -> Self {
            Self {
                script: Mutex::new(script),
                tier,
                calls: AtomicUsize::new(0),
                live: Arc::new(AtomicUsize::new(0)),
                deleted_collections: AtomicUsize::new(0),
            }
        }
    }

    struct LiveGuard(Arc<AtomicUsize>);

    impl Drop for LiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    #[async_trait]
    impl VectorTierConnector for ScriptedConnector {
        async fn connect(&self) -> Result<Arc<dyn MemoryVectorTier>, (VectorErrorClass, String)> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.live.fetch_add(1, Ordering::SeqCst);
            let _live = LiveGuard(Arc::clone(&self.live));
            let next = {
                let mut script = self.script.lock().unwrap();
                (!script.is_empty()).then(|| script.remove(0))
            };
            if let Some(class) = next {
                return Err((class, format!("scripted {class:?}")));
            }
            match &self.tier {
                Some(tier) => Ok(Arc::clone(tier) as Arc<dyn MemoryVectorTier>),
                None => std::future::pending().await,
            }
        }

        async fn delete_collection(&self) -> Result<(), (VectorErrorClass, String)> {
            self.deleted_collections.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test(start_paused = true)]
    async fn connector_failing_twice_then_succeeding_becomes_ready_without_restart() {
        let store = store();
        let pending = insert(&store, "user::recover", "Written while Qdrant was down");
        let worker = VectorIndexWorker::start(
            Arc::clone(&store),
            Arc::new(RwLock::new(None)),
            false,
            VectorSchedule::new(Arc::new(Utc::now), Arc::new(|| 1.0)),
        );
        let tier = Arc::new(FakeTier::default());
        let connector = Arc::new(ScriptedConnector::new(
            vec![VectorErrorClass::Unavailable, VectorErrorClass::Unavailable],
            Some(Arc::clone(&tier)),
        ));
        worker
            .configure(Some(connector.clone() as Arc<dyn VectorTierConnector>))
            .await;
        assert_eq!(worker.status().state, VectorTierState::Connecting);

        eventually("first failure", || worker.status().attempts == 1).await;
        let status = worker.status();
        assert_eq!(status.state, VectorTierState::Connecting);
        assert_eq!(status.error_class, Some(VectorErrorClass::Unavailable));
        assert!(status.next_attempt_at.is_some());

        eventually("ready", || worker.status().state == VectorTierState::Ready).await;
        assert_eq!(
            worker.status(),
            VectorTierStatus {
                state: VectorTierState::Ready,
                error_class: None,
                attempts: 3,
                next_attempt_at: None,
            }
        );
        assert_eq!(connector.calls.load(Ordering::SeqCst), 3);
        // The entry written during the outage is indexed after recovery.
        eventually("indexed", || tier.point_ids().contains(&pending.id)).await;
    }

    #[tokio::test(start_paused = true)]
    async fn persistent_connect_failures_stop_retrying() {
        for class in [
            VectorErrorClass::AuthFailed,
            VectorErrorClass::DimensionMismatch,
            VectorErrorClass::InvalidConfig,
        ] {
            let worker = VectorIndexWorker::start(
                store(),
                Arc::new(RwLock::new(None)),
                false,
                VectorSchedule::default(),
            );
            let connector = Arc::new(ScriptedConnector::new(vec![class; 10], None));
            worker
                .configure(Some(connector.clone() as Arc<dyn VectorTierConnector>))
                .await;
            eventually("failed", || {
                worker.status().state == VectorTierState::Failed
            })
            .await;
            tokio::time::sleep(Duration::from_secs(7_200)).await;
            assert_eq!(connector.calls.load(Ordering::SeqCst), 1, "{class:?}");
            assert_eq!(worker.status().error_class, Some(class));
            assert_eq!(worker.status().attempts, 1);
        }
    }

    #[tokio::test]
    async fn repeated_configuration_keeps_exactly_one_supervisor() {
        let worker = VectorIndexWorker::start(
            store(),
            Arc::new(RwLock::new(None)),
            false,
            VectorSchedule::default(),
        );
        let connector = Arc::new(ScriptedConnector::new(vec![], None));
        for round in 1..=4 {
            worker
                .configure(Some(connector.clone() as Arc<dyn VectorTierConnector>))
                .await;
            eventually("connect call", || {
                connector.calls.load(Ordering::SeqCst) == round
            })
            .await;
            eventually("one live supervisor", || {
                connector.live.load(Ordering::SeqCst) == 1
            })
            .await;
        }
        worker.configure(None).await;
        eventually("no supervisor", || {
            connector.live.load(Ordering::SeqCst) == 0
        })
        .await;
        assert_eq!(worker.status().state, VectorTierState::Disabled);
        drop(worker);
    }

    #[tokio::test]
    async fn reconcile_deletes_only_orphans_and_requeues_stale_payloads() {
        let store = store();
        let clock = TestClock::new();
        let tier = Arc::new(FakeTier::default());
        let active = insert(&store, "user::keep", "Active entry keeps its point");
        let superseded = insert(&store, "user::keep", "Superseded entry loses its point");
        let mislabelled = insert(&store, "user::keep", "Point without a namespace payload");
        store.mark_superseded(&[superseded.id], active.id).unwrap();
        for entry in [&active, &mislabelled] {
            store
                .mark_vector_indexed_if_current(
                    entry.id,
                    Some(&crate::memory::store::content_hash(&entry.content)),
                    clock.now(),
                )
                .unwrap();
        }
        let orphan = Uuid::new_v4();
        // The orphan's namespace was cleared, so this store knows it.
        store.delete_namespace("user::gone").unwrap();
        {
            let mut points = tier.points.lock().unwrap();
            points.insert(active.id, "user::keep".to_owned());
            points.insert(superseded.id, "user::keep".to_owned());
            points.insert(mislabelled.id, String::new());
            points.insert(orphan, "user::gone".to_owned());
        }
        let worker = worker_with(&store, None, &clock);
        assert!(matches!(
            worker.reconcile().await,
            Err(VectorReconcileError::NotReady)
        ));

        worker
            .install(Some(Arc::clone(&tier) as Arc<dyn MemoryVectorTier>))
            .await;
        let report = worker.reconcile().await.unwrap();
        assert_eq!(report.scanned, 4);
        assert_eq!(report.deleted, 2);
        assert_eq!(report.requeued, 1);
        eventually("payload rewritten", || {
            tier.points
                .lock()
                .unwrap()
                .get(&mislabelled.id)
                .map(String::as_str)
                == Some("user::keep")
        })
        .await;
        assert_eq!(tier.point_ids(), HashSet::from([active.id, mislabelled.id]));
    }

    #[tokio::test]
    async fn reconcile_keeps_points_of_namespaces_this_store_never_held() {
        let store = store();
        let clock = TestClock::new();
        let tier = Arc::new(FakeTier::default());
        let mine = insert(&store, "user::mine", "Entry of this memory database");
        store
            .mark_vector_indexed_if_current(
                mine.id,
                Some(&crate::memory::store::content_hash(&mine.content)),
                clock.now(),
            )
            .unwrap();
        let deleted = insert(&store, "user::mine", "Entry deleted while Qdrant was down");
        assert!(store.delete_entry(deleted.id).unwrap());
        // Another gateway with its own memory database shares the collection.
        let foreign = Uuid::new_v4();
        let unlabelled = Uuid::new_v4();
        {
            let mut points = tier.points.lock().unwrap();
            points.insert(mine.id, "user::mine".to_owned());
            points.insert(deleted.id, "user::mine".to_owned());
            points.insert(foreign, "user::other-gateway".to_owned());
            points.insert(unlabelled, String::new());
        }
        let worker = worker_with(&store, None, &clock);
        worker
            .install(Some(Arc::clone(&tier) as Arc<dyn MemoryVectorTier>))
            .await;

        let report = worker.reconcile().await.unwrap();

        assert_eq!(report.scanned, 4);
        assert_eq!(report.deleted, 1);
        assert_eq!(
            tier.point_ids(),
            HashSet::from([mine.id, foreign, unlabelled]),
            "only the orphan of a known namespace is deleted"
        );
    }

    #[tokio::test]
    async fn recreate_queues_every_entry_and_restarts_the_supervisor() {
        let store = store();
        let entry = insert(
            &store,
            "user::recreate",
            "Entry indexed again after recreate",
        );
        let tier = Arc::new(FakeTier::default());
        let worker = VectorIndexWorker::start(
            Arc::clone(&store),
            Arc::new(RwLock::new(None)),
            false,
            VectorSchedule::default(),
        );
        assert!(matches!(
            worker.recreate_collection().await,
            Err(VectorRecreateError::NotConfigured)
        ));
        let connector = Arc::new(ScriptedConnector::new(vec![], Some(Arc::clone(&tier))));
        worker
            .configure(Some(connector.clone() as Arc<dyn VectorTierConnector>))
            .await;
        eventually("indexed", || vector_row(&store, entry.id).0 == "indexed").await;

        worker.recreate_collection().await.unwrap();
        assert_eq!(connector.deleted_collections.load(Ordering::SeqCst), 1);
        eventually("reconnected", || {
            connector.calls.load(Ordering::SeqCst) == 2
        })
        .await;
        eventually("ready", || worker.status().state == VectorTierState::Ready).await;
        eventually("re-indexed", || {
            tier.index_calls.load(Ordering::SeqCst) == 2
        })
        .await;
        eventually("indexed again", || {
            vector_row(&store, entry.id).0 == "indexed"
        })
        .await;
    }
}
