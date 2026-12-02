//! Stream journal (streaming-resume spec, Component 1): a bounded
//! write-before-send event log with TTL reaping and replay cursors.
//!
//! The journal is deliberately dumb: entries store rendered frame data plus
//! seq numbers and timestamps Ã¢â‚¬â€ no protocol parsing, no owner logic beyond
//! an id string. Every operation is fail-open: a disabled flag, an id
//! conflict, or an aggregate-ceiling rejection simply means the stream
//! proceeds unjournaled.
//!
//! Locking discipline (repo DashMap convention): clone the
//! `Arc<Mutex<JournalEntry>>` out of the map and drop the map guard before
//! locking. `bounds` uses a `std::sync::RwLock` and the per-entry state a
//! `std::sync::Mutex` because both are only ever held for short synchronous
//! critical sections Ã¢â‚¬â€ never across an `.await`. The `Notify` for live-tail
//! wakeups is `Arc`-cloned out of the entry so waiters can register without
//! holding the entry mutex.

pub mod replay;

use dashmap::DashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::Notify;

use crate::metrics::Metrics;

/// Hard cap on the number of retained data events per stream.
pub(crate) const MAX_EVENTS_PER_STREAM: usize = 16_384;
/// Hard aggregate ceiling on total journaled bytes across all live entries;
/// `open` fails open when reached.
pub(crate) const AGGREGATE_CEILING_BYTES: usize = 256 * 1024 * 1024;

/// Owner id recorded when a stream has no authenticated virtual key.
pub const ANONYMOUS_OWNER: &str = "anonymous";

/// A rendered data event stored in the journal ring. `data` is the SSE
/// payload exactly as sent; `event_name` is the `event:` line when present.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JournaledFrame {
    pub seq: u64,
    pub event_name: Option<String>,
    pub data: String,
}

/// Input to `JournalHandle::record`.
#[derive(Debug, Clone)]
pub struct RenderedFrame {
    pub event_name: Option<String>,
    pub data: String,
}

/// Hot-reloadable journal bounds.
///
/// `enabled: false` stops new `open`s; already-open entries finish under the
/// per-stream byte bound they were opened with (Req 8.4).
#[derive(Debug, Clone)]
pub struct ResumeBounds {
    pub enabled: bool,
    pub ttl: Duration,
    pub max_bytes_per_stream: usize,
}

impl Default for ResumeBounds {
    fn default() -> Self {
        Self {
            enabled: true,
            ttl: Duration::from_secs(900),
            max_bytes_per_stream: 16 * 1024 * 1024,
        }
    }
}

/// One stream's journal: a ring of frames, its seq window, byte total,
/// liveness clock, terminal flag, and waiter wakeup.
#[derive(Debug)]
pub struct JournalEntry {
    pub(crate) owner_id: String,
    pub(crate) frames: VecDeque<JournaledFrame>,
    /// Seq of the oldest retained frame (window start).
    pub(crate) first_seq: u64,
    /// Seq to assign to the next recorded frame.
    pub(crate) next_seq: u64,
    pub(crate) bytes_total: usize,
    pub(crate) last_append: Instant,
    pub(crate) terminal: bool,
    pub(crate) notify: Arc<Notify>,
}

impl JournalEntry {
    fn new(owner_id: &str) -> Self {
        Self {
            owner_id: owner_id.to_owned(),
            frames: VecDeque::new(),
            first_seq: 1,
            next_seq: 1,
            bytes_total: 0,
            last_append: Instant::now(),
            terminal: false,
            notify: Arc::new(Notify::new()),
        }
    }
}

/// Locks an entry's mutex, tolerating poisoning (fail-open: state may be
/// inconsistent but the stream path never panics).
fn lock_entry(entry: &Mutex<JournalEntry>) -> MutexGuard<'_, JournalEntry> {
    entry.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Cheap-clone write handle to one journal entry (RelayHandle-style).
///
/// `record` is infallible and never blocks the stream; the per-stream byte
/// bound is snapshotted at `open` so hot-reload changes only affect future
/// entries.
#[derive(Debug, Clone)]
pub struct JournalHandle {
    entry: Arc<Mutex<JournalEntry>>,
    live_bytes: Arc<AtomicUsize>,
    max_bytes: usize,
    /// Journal id, kept for debug logging (ids and counts only, never
    /// payload contents).
    id: Arc<str>,
    /// Metrics sink for `record*` (events journaled) and evict logging;
    /// `None` while the journal is unwired.
    metrics: Option<Arc<Metrics>>,
}

impl JournalHandle {
/// Records a frame, assigning the next seq. Returns the assigned seq.
///
/// Fail-open at seq exhaustion: when the 64-bit sequence space wraps
/// (`checked_add` fails), the frame is journaled unnumbered-safe Ã¢â‚¬â€ it
/// is still recorded (data preserved) but `next_seq` stops advancing
/// beyond `u64::MAX`, and `record` returns `u64::MAX`.
pub fn record(&self, frame: RenderedFrame) -> u64 {
let mut entry = lock_entry(&self.entry);
let seq = entry.next_seq;
let bytes = frame.data.len();
entry.frames.push_back(JournaledFrame {
seq,
event_name: frame.event_name,
data: frame.data,
});
entry.next_seq = seq.checked_add(1).unwrap_or(seq);
entry.bytes_total = entry.bytes_total.saturating_add(bytes);
entry.last_append = Instant::now();
self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
let evicted = evict_locked(&mut entry, self.max_bytes, &self.live_bytes);
entry.notify.notify_waiters();
drop(entry);
if let Some(metrics) = &self.metrics {
metrics.record_stream_resume_event_journaled();
}
if evicted > 0 {
tracing::debug!(
stream_id = %self.entry_id(),
evicted_frames = evicted,
"journal ring eviction"
);
}
seq
}

    /// Records a frame adopting an explicit seq (the Responses door, where
    /// the upstream `sequence_number` must agree with the SSE `id:` mirror).
    ///
    /// Fails open returning `None` Ã¢â‚¬â€ nothing journaled, nothing rewritten Ã¢â‚¬â€
    /// when the adopted seq is non-monotonic (`seq < next_seq`).
pub fn record_with_seq(&self, seq: u64, frame: RenderedFrame) -> Option<u64> {
let mut entry = lock_entry(&self.entry);
if seq < entry.next_seq {
return None;
}
let bytes = frame.data.len();
entry.frames.push_back(JournaledFrame {
seq,
event_name: frame.event_name,
data: frame.data,
});
entry.next_seq = seq.checked_add(1).unwrap_or(seq);
entry.bytes_total = entry.bytes_total.saturating_add(bytes);
entry.last_append = Instant::now();
self.live_bytes.fetch_add(bytes, Ordering::Relaxed);
        let evicted = evict_locked(&mut entry, self.max_bytes, &self.live_bytes);
        entry.notify.notify_waiters();
        drop(entry);
        if let Some(metrics) = &self.metrics {
            metrics.record_stream_resume_event_journaled();
        }
        if evicted > 0 {
            tracing::debug!(
                stream_id = %self.entry_id(),
                evicted_frames = evicted,
                "journal ring eviction"
            );
        }
        Some(seq)
    }

    /// Marks the entry terminal (final frame seen) and wakes live-tail
    /// waiters so they can close.
    pub fn mark_terminal(&self) {
        let mut entry = lock_entry(&self.entry);
        entry.terminal = true;
        entry.last_append = Instant::now();
        entry.notify.notify_waiters();
    }

    /// The journal id this handle writes to (logging only).
    fn entry_id(&self) -> &str {
        &self.id
    }
}

/// Ring eviction at bounds, called with the entry already locked: the hard
/// event cap always applies; the byte bound keeps at least the newest frame
/// so a single oversized frame cannot evict itself (memory is bounded by
/// `max_bytes` + one frame). Updates `first_seq` at the window edge.
/// Returns the number of evicted frames (0 = no eviction).
fn evict_locked(
    entry: &mut MutexGuard<'_, JournalEntry>,
    max_bytes: usize,
    live_bytes: &AtomicUsize,
) -> usize {
    let mut evicted = 0usize;
    while entry.frames.len() > MAX_EVENTS_PER_STREAM
        || (entry.bytes_total > max_bytes && entry.frames.len() > 1)
    {
        match entry.frames.pop_front() {
            Some(evicted_frame) => {
                entry.bytes_total -= evicted_frame.data.len();
                live_bytes.fetch_sub(evicted_frame.data.len(), Ordering::Relaxed);
                evicted += 1;
            }
            None => break,
        }
    }
    entry.first_seq = entry
        .frames
        .front()
        .map(|frame| frame.seq)
        .unwrap_or(entry.next_seq);
    evicted
}

/// Summary view of a live entry for resume handlers (owner, seq window,
/// terminal flag) so foreign-key requests can be 404ed before any replay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveEntry {
    pub owner_id: String,
    pub first_seq: u64,
    pub last_seq: u64,
    pub terminal: bool,
}

/// Result of `StreamJournal::replay`.
///
/// `Stream` carries the frames after the cursor plus the live entry handle
/// (and its `Notify`) so the caller can build a live tail: await
/// `notified()`, then re-lock the entry for newly recorded frames.
#[derive(Debug)]
pub enum ReplayOutcome {
Stream(JournalSnapshot),
Expired { first_seq: u64 },
Unknown,
/// Owner mismatch: the door maps this to the same 404 as `Unknown`
/// (indistinguishable, no existence oracle).
Foreign,
CursorTooNew { last_seq: u64 },
}

/// Replay payload: frames after the cursor, the entry window, the terminal
/// flag, and the handles needed for a live tail.
#[derive(Debug)]
pub struct JournalSnapshot {
    pub owner_id: String,
    pub frames: Vec<JournaledFrame>,
    pub entry: Arc<Mutex<JournalEntry>>,
    /// `Arc` clone of the entry's `Notify` for live-tail waits.
    pub notify: Arc<Notify>,
    pub first_seq: u64,
    pub last_seq: u64,
    pub terminal: bool,
}

/// Registry of live journal entries with aggregate-byte ceiling, TTL
/// reaping, and hot-reloadable bounds.
///
/// Metrics seam (streaming-resume Task 11, Req 9.1): an optional
/// `Arc<Metrics>` attached post-construction via [`StreamJournal::set_metrics`]
/// (gateway/mod.rs owns construction, so the hook is wired after the fact).
/// No handle attached Ã¢â€¡â€™ all counting is a no-op. Every hook is a plain
/// atomic op Ã¢â‚¬â€ metrics can never block or fail the journal path.
pub struct StreamJournal {
    entries: DashMap<String, Arc<Mutex<JournalEntry>>>,
    /// `std::sync::RwLock`: read-and-clone only, never held across an await.
    bounds: RwLock<ResumeBounds>,
    live_bytes: Arc<AtomicUsize>,
    /// Optional metrics sink; `None` until `set_metrics` is called.
    metrics: RwLock<Option<Arc<Metrics>>>,
}

impl Default for StreamJournal {
    fn default() -> Self {
        Self::new(ResumeBounds::default())
    }
}

impl StreamJournal {
    pub fn new(bounds: ResumeBounds) -> Self {
        Self {
            entries: DashMap::new(),
            bounds: RwLock::new(bounds),
            live_bytes: Arc::new(AtomicUsize::new(0)),
            metrics: RwLock::new(None),
        }
    }

    /// Attaches the shared metrics registry (streaming-resume Task 11).
    /// Called once during `GatewayServer` wiring:
    /// `state.stream_journal.set_metrics(state.metrics.clone())`.
    /// Short lock; the `Arc` is cloned out per use, never held across an
    /// await.
    pub fn set_metrics(&self, metrics: Arc<Metrics>) {
        *self
            .metrics
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(metrics);
    }

    /// Clones the optional metrics handle out (no-op when unwired).
    fn metrics_handle(&self) -> Option<Arc<Metrics>> {
        self.metrics
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Current bounds (cloned out under a short read lock).
    pub fn bounds(&self) -> ResumeBounds {
        self.bounds
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Current TTL (reaper cadence input).
    pub fn ttl(&self) -> Duration {
        self.bounds().ttl
    }

    /// Hot-reload hook: `enabled: false` stops new `open`s; live entries
    /// finish under the bounds they were opened with.
    pub fn update_bounds(&self, bounds: ResumeBounds) {
        *self
            .bounds
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = bounds;
    }

    /// Opens a journal entry for `id` owned by `owner` (virtual key id or
    /// [`ANONYMOUS_OWNER`]).
    ///
    /// Returns `None` Ã¢â‚¬â€ fail-open, the stream proceeds unjournaled Ã¢â‚¬â€ when
    /// disabled, the id already exists, or the aggregate ceiling is reached.
    pub fn open(&self, id: &str, owner: &str) -> Option<JournalHandle> {
        if !self.bounds().enabled {
            return None;
        }
        let metrics = self.metrics_handle();
        if self.live_bytes.load(Ordering::Relaxed) >= AGGREGATE_CEILING_BYTES {
            if let Some(metrics) = &metrics {
                metrics.record_stream_resume_ceiling_reached();
            }
            tracing::debug!(
                stream_id = %id,
                live_bytes = self.live_bytes.load(Ordering::Relaxed),
                "journal open rejected: aggregate ceiling reached"
            );
            return None;
        }
        use dashmap::mapref::entry::Entry;
        let entry = match self.entries.entry(id.to_owned()) {
            Entry::Occupied(_) => return None,
            Entry::Vacant(vacant) => {
                vacant.insert(Arc::new(Mutex::new(JournalEntry::new(owner))))
            }
        };
        // Clone the Arc out of the map guard, then drop the guard (repo
        // DashMap convention: never hold a shard guard past this point).
        let entry = entry.value().clone();
        if let Some(metrics) = &metrics {
            metrics.record_stream_resume_entry_created();
            metrics.inc_stream_resume_live_entries();
        }
        tracing::debug!(stream_id = %id, owner = %owner, "journal entry opened");
        Some(JournalHandle {
            entry,
            live_bytes: self.live_bytes.clone(),
            max_bytes: self.bounds().max_bytes_per_stream,
            id: Arc::from(id),
            metrics,
        })
    }

    /// Clones the `Arc<Mutex<JournalEntry>>` out of the map (guard dropped
    /// before any locking, per the repo DashMap convention).
    fn entry_arc(&self, id: &str) -> Option<Arc<Mutex<JournalEntry>>> {
        self.entries.get(id).map(|kv| kv.value().clone())
    }

    /// Summary of a live entry for resume handlers.
    pub fn lookup(&self, id: &str) -> Option<LiveEntry> {
        let entry = self.entry_arc(id)?;
        let entry = lock_entry(&entry);
        Some(LiveEntry {
            owner_id: entry.owner_id.clone(),
            first_seq: entry.first_seq,
            last_seq: entry.next_seq.saturating_sub(1),
            terminal: entry.terminal,
        })
    }

/// Replay from a cursor. `None` replays from the start; `after ==
/// last_seq + 1` yields an empty live tail.
///
/// - owner mismatch Ã¢â€¡â€™ `Foreign` (indistinguishable from `Unknown` at the
///   door: both map to 404 Ã¢â‚¬â€ no existence oracle via cursor-dependent
///   410/400 bodies)
/// - `after < first_seq` Ã¢â€¡â€™ `Expired { first_seq }` (window evicted)
/// - `after > last_seq + 1` Ã¢â€¡â€™ `CursorTooNew { last_seq }`
/// - unknown id Ã¢â€¡â€™ `Unknown`
///
/// The owner check runs BEFORE any cursor evaluation, under the same
/// entry lock as the snapshot, so a foreign key can never learn window
/// state (Req 5.3, 9.4: existence-oracle prevention).
pub fn replay(&self, id: &str, after: Option<u64>, owner: &str) -> ReplayOutcome {
let entry = match self.entry_arc(id) {
Some(entry) => entry,
None => return ReplayOutcome::Unknown,
};
let entry_guard = lock_entry(&entry);
if entry_guard.owner_id != owner {
return ReplayOutcome::Foreign;
}
let last_seq = entry_guard.next_seq.saturating_sub(1);
// Absent cursor = from the start of the retained window.
let after = after.unwrap_or(entry_guard.first_seq.saturating_sub(1));
if after < entry_guard.first_seq.saturating_sub(1) {
if let Some(metrics) = self.metrics_handle() {
metrics.record_stream_resume_replay_expired();
}
return ReplayOutcome::Expired {
first_seq: entry_guard.first_seq,
};
}
if after > last_seq && after != last_seq.checked_add(1).unwrap_or(u64::MAX) {
return ReplayOutcome::CursorTooNew { last_seq };
}
        let snapshot = JournalSnapshot {
            owner_id: entry_guard.owner_id.clone(),
            frames: entry_guard
                .frames
                .iter()
                .filter(|frame| frame.seq > after)
                .cloned()
                .collect(),
            entry: entry.clone(),
            notify: entry_guard.notify.clone(),
            first_seq: entry_guard.first_seq,
            last_seq,
            terminal: entry_guard.terminal,
        };
        let frame_count = snapshot.frames.len();
        drop(entry_guard);
        if let Some(metrics) = self.metrics_handle() {
            metrics.record_stream_resume_replay_served();
        }
        tracing::debug!(
            stream_id = %id,
            after = after,
            frames = frame_count,
            "journal replay served"
        );
        ReplayOutcome::Stream(snapshot)
    }

    /// Reaps entries whose TTL (clock = `last_append`) has expired, whether
    /// terminal or not; releases their bytes from the aggregate total.
    pub fn sweep(&self) {
        self.sweep_at(Instant::now());
    }

    /// `sweep` with an injected clock (test seam; the reaper passes
    /// `Instant::now()`).
    pub fn sweep_at(&self, now: Instant) {
        let ttl = self.ttl();
        let mut doomed = Vec::new();
for kv in self.entries.iter() {
let entry = kv.value().clone();
let entry_guard = lock_entry(&entry);
// Saturating: a concurrent append may have advanced `last_append`
// past the reaper's captured `now` Ã¢â‚¬â€ never panic on clock skew.
if now.saturating_duration_since(entry_guard.last_append) > ttl {
doomed.push(kv.key().clone());
}
}
        let metrics = self.metrics_handle();
        for id in doomed {
            if let Some((_, entry)) = self.entries.remove(&id) {
                let bytes = lock_entry(&entry).bytes_total;
                self.live_bytes.fetch_sub(bytes, Ordering::Relaxed);
                if let Some(metrics) = &metrics {
                    metrics.dec_stream_resume_live_entries();
                }
                tracing::debug!(stream_id = %id, "journal entry reaped: TTL expired");
            }
        }
    }

    /// Total journaled bytes across live entries.
    pub fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        JournaledFrame, LiveEntry, RenderedFrame, ReplayOutcome, ResumeBounds, StreamJournal,
        ANONYMOUS_OWNER, MAX_EVENTS_PER_STREAM,
    };
    use crate::metrics::Metrics;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn frame(data: &str) -> RenderedFrame {
        RenderedFrame {
            event_name: Some("message".to_owned()),
            data: data.to_owned(),
        }
    }

    fn record_many(handle: &super::JournalHandle, count: usize, data_len: usize) {
        for i in 0..count {
            handle.record(RenderedFrame {
                event_name: None,
                data: "x".repeat(data_len) + &i.to_string(),
            });
        }
    }

    #[test]
    fn seq_assignment_is_monotonic() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        assert_eq!(handle.record(frame("a")), 1);
        assert_eq!(handle.record(frame("b")), 2);
        assert_eq!(handle.record(frame("c")), 3);
        match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => {
                assert_eq!(
                    snapshot
                        .frames
                        .iter()
                        .map(|f| f.seq)
                        .collect::<Vec<_>>(),
                    vec![1, 2, 3]
                );
            }
            other => panic!("expected Stream, got {other:?}"),
        }
    }

    #[test]
    fn seq_adopt_rejects_non_monotonic() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        assert_eq!(handle.record(frame("a")), 1);
        assert_eq!(handle.record(frame("b")), 2);
        // Monotonic adopt (gap allowed): seq 10 adopted, next auto = 11.
        assert_eq!(handle.record_with_seq(10, frame("c")), Some(10));
        // Non-monotonic adopts: behind next_seq and duplicate of the last.
        assert_eq!(handle.record_with_seq(5, frame("d")), None);
        assert_eq!(handle.record_with_seq(10, frame("e")), None);
        // Rejected adopts must not journal or rewrite anything.
        assert_eq!(handle.record(frame("f")), 11);
        let live = journal.lookup("s").expect("live");
        assert_eq!(live.last_seq, 11);
    }

    #[test]
    fn ring_eviction_advances_first_seq() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        record_many(&handle, MAX_EVENTS_PER_STREAM + 5, 8);
        let live = journal.lookup("s").expect("live");
        assert_eq!(live.first_seq, 6);
        assert_eq!(live.last_seq, (MAX_EVENTS_PER_STREAM + 5) as u64);
        match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => {
                assert_eq!(snapshot.frames.len(), MAX_EVENTS_PER_STREAM);
                assert_eq!(snapshot.frames.first().map(|f| f.seq), Some(6));
            }
            other => panic!("expected Stream, got {other:?}"),
        }
    }

    #[test]
    fn byte_eviction_advances_first_seq() {
        let bounds = ResumeBounds {
            max_bytes_per_stream: 32,
            ..ResumeBounds::default()
        };
        let journal = StreamJournal::new(bounds);
        let handle = journal.open("s", "owner").expect("open");
        record_many(&handle, 10, 16);
        let live = journal.lookup("s").expect("live");
        // Window trimmed from the front; at least the newest frame kept.
        assert!(live.first_seq > 1);
        let bytes = match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => snapshot
                .frames
                .iter()
                .map(|f| f.data.len())
                .sum::<usize>(),
            other => panic!("expected Stream, got {other:?}"),
        };
        assert!(bytes <= 32 + 17, "bytes {bytes} exceeds bound + one frame");
    }

    #[test]
    fn ttl_reaping_uses_injected_clock() {
        let bounds = ResumeBounds {
            ttl: Duration::from_secs(2),
            ..ResumeBounds::default()
        };
        let journal = StreamJournal::new(bounds);
        let handle = journal.open("s", "owner").expect("open");
        handle.record(frame("a"));
        let bytes_before = journal.live_bytes();
        assert!(bytes_before > 0);

        let start = Instant::now();
        // Fresh: not reaped before the TTL.
        journal.sweep_at(start + Duration::from_secs(1));
        assert!(journal.lookup("s").is_some());
        // Expired: reaped after the TTL; bytes released.
        journal.sweep_at(start + Duration::from_secs(3));
        assert!(journal.lookup("s").is_none());
        assert_eq!(journal.live_bytes(), 0);
        match journal.replay("s", None, "owner") {
            ReplayOutcome::Unknown => {}
            other => panic!("expected Unknown, got {other:?}"),
        }
    }

    #[test]
    fn terminal_marking() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(frame("a"));
        assert!(!journal.lookup("s").expect("live").terminal);
        handle.mark_terminal();
        assert_eq!(
            journal.lookup("s"),
            Some(LiveEntry {
                owner_id: "owner".to_owned(),
                first_seq: 1,
                last_seq: 1,
                terminal: true,
            })
        );
        match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => assert!(snapshot.terminal),
            other => panic!("expected Stream, got {other:?}"),
        }
    }

    #[test]
    fn cursor_edges_expired_and_too_new() {
        let bounds = ResumeBounds {
            max_bytes_per_stream: 32,
            ..ResumeBounds::default()
        };
        let journal = StreamJournal::new(bounds);
        let handle = journal.open("s", "owner").expect("open");
        // Seqs 1..=3 (16+16+10 = 42 bytes); the 32-byte bound evicts
        // frame 1 (leaving 26), so the retained window is 2..=3.
        handle.record_with_seq(
            1,
            RenderedFrame { event_name: None, data: "0123456789abcdef".to_owned() },
        );
        handle.record_with_seq(
            2,
            RenderedFrame { event_name: None, data: "0123456789ABCDEF".to_owned() },
        );
        handle.record_with_seq(
            3,
            RenderedFrame { event_name: None, data: "0123456789".to_owned() },
        );
        assert_eq!(journal.lookup("s").expect("live").first_seq, 2);

        // after < first_seq - 1 (below the retained window) Ã¢â€¡â€™ Expired.
        match journal.replay("s", Some(0), "owner") {
            ReplayOutcome::Expired { first_seq } => assert_eq!(first_seq, 2),
            other => panic!("expected Expired, got {other:?}"),
        }
        // after > last_seq + 1 Ã¢â€¡â€™ CursorTooNew.
        match journal.replay("s", Some(5), "owner") {
            ReplayOutcome::CursorTooNew { last_seq } => assert_eq!(last_seq, 3),
            other => panic!("expected CursorTooNew, got {other:?}"),
        }
        // Boundary: after == last_seq + 1 is a valid empty live tail.
        match journal.replay("s", Some(4), "owner") {
            ReplayOutcome::Stream(snapshot) => assert!(snapshot.frames.is_empty()),
            other => panic!("expected Stream, got {other:?}"),
        }
        // after == first_seq - 1 replays the whole retained window.
        match journal.replay("s", Some(1), "owner") {
            ReplayOutcome::Stream(snapshot) => {
                assert_eq!(
                    snapshot.frames.iter().map(|f| f.seq).collect::<Vec<_>>(),
                    vec![2, 3]
                );
            }
            other => panic!("expected Stream, got {other:?}"),
        }
        // Absent cursor on an evicted window also replays the retained
        // window from its start (None Ã¢â€¡â€™ first_seq - 1).
        match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => {
                assert_eq!(
                    snapshot.frames.iter().map(|f| f.seq).collect::<Vec<_>>(),
                    vec![2, 3]
                );
            }
            other => panic!("expected Stream, got {other:?}"),
        }
        // Unknown id.
        assert!(matches!(journal.replay("missing", None, "owner"), ReplayOutcome::Unknown));
    }

    #[test]
    fn owner_scoping_exposes_owner() {
        let journal = StreamJournal::default();
        let alice = journal.open("s1", "alice").expect("open");
        let anon = journal.open("s2", ANONYMOUS_OWNER).expect("open");
        alice.record(frame("a"));
        anon.record(frame("b"));
        assert_eq!(journal.lookup("s1").expect("live").owner_id, "alice");
        assert_eq!(journal.lookup("s2").expect("live").owner_id, ANONYMOUS_OWNER);
match journal.replay("s1", None, "alice") {
ReplayOutcome::Stream(snapshot) => {
assert_eq!(snapshot.owner_id, "alice");
}
other => panic!("expected Stream, got {other:?}"),
}
// Foreign owner: indistinguishable from unknown (no existence oracle).
assert!(matches!(
journal.replay("s1", None, "mallory"),
ReplayOutcome::Foreign
));
}

#[test]
fn bounds_hot_update_disables_new_opens() {
        let journal = StreamJournal::default();
        assert!(journal.open("live", "owner").is_some());
        let mut disabled = ResumeBounds::default();
        disabled.enabled = false;
        journal.update_bounds(disabled);
        assert!(journal.open("fresh", "owner").is_none());
        assert!(!journal.bounds().enabled);
        // Live entry is still readable and replayable.
        assert!(journal.lookup("live").is_some());
        assert!(matches!(journal.replay("live", None, "owner"), ReplayOutcome::Stream(_)));
    }

    #[test]
    fn bounds_hot_update_live_entry_finishes_under_prior_bounds() {
        let journal = StreamJournal::new(ResumeBounds {
            max_bytes_per_stream: 64,
            ..ResumeBounds::default()
        });
        let handle = journal.open("s", "owner").expect("open");
        // Shrink the per-stream bound; the open handle keeps its snapshot.
        journal.update_bounds(ResumeBounds {
            max_bytes_per_stream: 8,
            ..ResumeBounds::default()
        });
        record_many(&handle, 8, 16);
        let live = journal.lookup("s").expect("live");
        assert_eq!(live.last_seq, 8);
        // The old 64-byte bound applied (a fresh entry would hold ~1 frame).
        let retained = match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => snapshot.frames.len(),
            other => panic!("expected Stream, got {other:?}"),
        };
        assert!(retained >= 2, "live entry should keep the prior bound");
    }

    #[test]
    fn ceiling_fail_open() {
        let journal = StreamJournal::default();
        journal.test_set_live_bytes(super::AGGREGATE_CEILING_BYTES);
        assert!(journal.open("s", "owner").is_none());
        journal.test_set_live_bytes(super::AGGREGATE_CEILING_BYTES - 1);
        assert!(journal.open("s", "owner").is_some());
    }

    #[test]
    fn open_rejects_duplicate_ids() {
        let journal = StreamJournal::default();
        assert!(journal.open("s", "owner").is_some());
        assert!(journal.open("s", "other").is_none());
        // The original owner is unchanged.
        assert_eq!(journal.lookup("s").expect("live").owner_id, "owner");
    }

    #[tokio::test]
    async fn record_wakes_notify_waiters() {
        let journal = Arc::new(StreamJournal::default());
        let handle = journal.open("s", "owner").expect("open");
        let notify = match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => snapshot.notify,
            other => panic!("expected Stream, got {other:?}"),
        };
        let mut waiter = std::pin::pin!(notify.notified());
        waiter.as_mut().enable();
        handle.record(frame("a"));
        // Bounded wait: the record above must have woken the waiter.
        tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("waiter woken by record");
    }

    #[tokio::test]
    async fn mark_terminal_wakes_notify_waiters() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        let notify = match journal.replay("s", None, "owner") {
            ReplayOutcome::Stream(snapshot) => snapshot.notify,
            other => panic!("expected Stream, got {other:?}"),
        };
        let mut waiter = std::pin::pin!(notify.notified());
        waiter.as_mut().enable();
        handle.mark_terminal();
        tokio::time::timeout(Duration::from_secs(1), waiter)
            .await
            .expect("waiter woken by mark_terminal");
    }

    impl StreamJournal {
        #[cfg(test)]
        fn test_set_live_bytes(&self, value: usize) {
            self.live_bytes.store(value, Ordering::Relaxed);
        }
    }

#[test]
fn journaled_frame_roundtrip_shape() {
    let journal = StreamJournal::default();
    let handle = journal.open("s", "owner").expect("open");
    handle.record(RenderedFrame {
        event_name: Some("delta".to_owned()),
        data: r#"{"x":1}"#.to_owned(),
    });
    match journal.replay("s", None, "owner") {
        ReplayOutcome::Stream(snapshot) => {
            assert_eq!(
                snapshot.frames,
                vec![JournaledFrame {
                    seq: 1,
                    event_name: Some("delta".to_owned()),
                    data: r#"{"x":1}"#.to_owned(),
                }]
            );
        }
        other => panic!("expected Stream, got {other:?}"),
    }
}

/// Task 11 (Req 9.1): counters/gauge advance through the `set_metrics`
/// seam on open/record/replay/expired-replay/TTL-reap, and ring eviction
/// keeps counting journaled events.
#[test]
fn metrics_counters_advance_on_open_record_replay_reap() {
    let metrics = Arc::new(Metrics::new());
    let journal = StreamJournal::new(ResumeBounds {
        max_bytes_per_stream: 32,
        ..ResumeBounds::default()
    });
    journal.set_metrics(metrics.clone());
    let snap = |metrics: &Arc<Metrics>| metrics.snapshot();

    journal.open("s", "owner").expect("open");
    assert_eq!(snap(&metrics).stream_resume_entries_created_total, 1);
    assert_eq!(snap(&metrics).stream_resume_live_entries, 1);

    // Two records; the 32-byte bound evicts older frames but every
    // record still counts as one journaled event.
    let handle = journal.open("s2", "owner").expect("open");
    assert_eq!(snap(&metrics).stream_resume_entries_created_total, 2);
    assert_eq!(snap(&metrics).stream_resume_live_entries, 2);
    handle.record(frame("0123456789abcdef"));
    handle.record(frame("0123456789ABCDEF"));
    handle.record(frame("0123456789"));
    assert_eq!(snap(&metrics).stream_resume_events_journaled_total, 3);

    // Serving a replay (any Stream outcome) counts once.
    match journal.replay("s2", None, "owner") {
        ReplayOutcome::Stream(_) => {}
        other => panic!("expected Stream, got {other:?}"),
    }
    assert_eq!(snap(&metrics).stream_resume_replays_served_total, 1);

    // Expired-window replay (after below the retained window) counts
    // the 410 path, not the served path.
    match journal.replay("s2", Some(0), "owner") {
        ReplayOutcome::Expired { .. } => {}
        other => panic!("expected Expired, got {other:?}"),
    }
    assert_eq!(snap(&metrics).stream_resume_replays_expired_total, 1);
    assert_eq!(snap(&metrics).stream_resume_replays_served_total, 1);

    // TTL reap decrements the live-entries gauge and releases bytes.
    let start = Instant::now();
    journal.sweep_at(start + Duration::from_secs(1800));
    assert_eq!(snap(&metrics).stream_resume_live_entries, 0);
    assert_eq!(journal.live_bytes(), 0);
}

/// Task 11: a journal opened at the aggregate ceiling counts the
/// ceiling-reached counter and fails open.
#[test]
fn metrics_ceiling_reached_counter_advances() {
    let metrics = Arc::new(Metrics::new());
    let journal = StreamJournal::default();
    journal.set_metrics(metrics.clone());

    journal.test_set_live_bytes(super::AGGREGATE_CEILING_BYTES);
    assert!(journal.open("s", "owner").is_none());
    assert_eq!(metrics.snapshot().stream_resume_ceiling_reached_total, 1);
    assert_eq!(metrics.snapshot().stream_resume_entries_created_total, 0);
    // Below the ceiling opens normally and counts creation.
    journal.test_set_live_bytes(super::AGGREGATE_CEILING_BYTES - 1);
    assert!(journal.open("s", "owner").is_some());
    assert_eq!(metrics.snapshot().stream_resume_entries_created_total, 1);
}

/// Task 11: an unwired journal (no `set_metrics`) still works Ã¢â‚¬â€ the seam
/// is a default no-op.
#[test]
fn metrics_seam_is_optional_noop() {
    let journal = StreamJournal::default();
    let handle = journal.open("s", "owner").expect("open");
    handle.record(frame("a"));
    handle.mark_terminal();
    assert!(matches!(journal.replay("s", None, "owner"), ReplayOutcome::Stream(_)));
    journal.sweep();
    // No metrics instance: nothing to assert beyond "did not panic".
}

/// Task 11: replay of a ring-evicted window with a stale cursor counts
/// the expired path.
#[test]
fn metrics_expired_replay_after_ring_eviction() {
    let metrics = Arc::new(Metrics::new());
    let bounds = ResumeBounds {
        max_bytes_per_stream: 32,
        ..ResumeBounds::default()
    };
    let journal = StreamJournal::new(bounds);
    journal.set_metrics(metrics.clone());

    let handle = journal.open("s", "owner").expect("open");
    record_many(&handle, 5, 16);
    // The 32-byte bound evicted the earliest frames.
    assert!(journal.lookup("s").expect("live").first_seq > 1);
    assert!(matches!(journal.replay("s", Some(0), "owner"), ReplayOutcome::Expired { .. }));
    assert_eq!(metrics.snapshot().stream_resume_replays_expired_total, 1);
    assert_eq!(metrics.snapshot().stream_resume_replays_served_total, 0);
}
}
