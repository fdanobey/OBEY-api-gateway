//! Replay-stream engine (streaming-resume spec, design Component 4's shared
//! replay body, built on Component 1): turns a resolved
//! [`ReplayOutcome::Stream`] snapshot into the SSE body stream shared by all
//! three resume doors.
//!
//! Shape — verbatim replay, then live tail:
//!
//! 1. Every snapshot frame is re-emitted byte-identically to how it was
//!    first sent: the journal-assigned seq in the `id:` line, the `event:`
//!    line when journaled, the payload in `data:`, blank-line terminator
//!    (axum renders the composed [`Event`]; multi-line payloads re-split
//!    into per-line `data: ` segments exactly as on the original send).
//! 2. Live tail: await the entry's [`Notify`], re-snapshot frames with
//!    `seq > last-sent`, emit those, repeat. Keep-alive comment events fire
//!    on the given cadence while waiting and nothing new arrived. When the
//!    entry is terminal AND all frames are sent, the stream closes.
//! 3. Terminal entries never emit keep-alives after the final frame: the
//!    tail closes on the terminal wakeup (or, if the wakeup raced, on the
//!    next tick — which checks terminal before emitting a comment), and
//!    after close the stream yields nothing further.
//!
//! No upstream dispatch happens on ANY path in this module — a resume is a
//! pure read-back of journaled bytes.
//!
//! Fail-open (design line 86): the live tail holds the entry through a
//! [`Weak`](std::sync::Weak) reference; when the TTL reaper removes the
//! entry and the last producer handle drops, the tail closes cleanly
//! instead of parking forever on keep-alives — no error frame is ever
//! emitted onto a live stream.
//!
//! Composition: door handlers resolve their door-shaped errors themselves
//! (unknown/foreign ⇒ 404, expired ⇒ 410, too-new/invalid cursor ⇒ 400,
//! flag-disabled ⇒ 404) and pass only the success case here. The returned
//! stream is consumed exactly like every other SSE door body:
//! `Sse::new(replay_stream(snapshot, interval))` — the engine owns the
//! keep-alive cadence internally (mirroring `build_keepalive`'s interval
//! and `: keepalive` text), so no additional `Sse::keep_alive` layer is
//! needed; per-door headers (trace id, attempt counts) attach to the
//! `Sse` response as usual.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::response::sse::Event;

use super::{JournalSnapshot, ReplayOutcome};

/// Parsed `after=`/`starting_after` cursor value (the raw string is
/// pre-extracted by the door handlers, which map [`CursorChoice::Invalid`]
/// to their door-shaped 400).
///
/// Absent or empty ⇒ [`CursorChoice::FromStart`]; non-integer or negative ⇒
/// [`CursorChoice::Invalid`] (`u64::from_str` rejects a `-` sign and any
/// non-digit, so no separate negative check is needed). `+5` is rejected
/// (a sign character is not an integer); `07` is accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CursorChoice {
    FromStart,
    After(u64),
    Invalid,
}

/// Parse a pre-extracted `after=`/`starting_after` query value into a
/// [`CursorChoice`]. The cursor grammar is strictly digits: sign characters
/// (`+`/`-`) are rejected, so negative ⇒ [`CursorChoice::Invalid`] and
/// non-integers likewise.
pub fn parse_cursor(raw: Option<&str>) -> CursorChoice {
    let Some(raw) = raw else {
        return CursorChoice::FromStart;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return CursorChoice::FromStart;
    }
    if !trimmed.starts_with(|c: char| c.is_ascii_digit()) {
        return CursorChoice::Invalid;
    }
    match trimmed.parse::<u64>() {
        Ok(after) => CursorChoice::After(after),
        Err(_) => CursorChoice::Invalid,
    }
}

/// Keep-alive cadence from streaming-config seconds, mirroring
/// `build_keepalive`'s 0-mapping: `0` falls back to axum's default 15 s
/// interval, any other value is the interval in seconds.
pub fn keepalive_interval_from(seconds: u64) -> Duration {
    if seconds == 0 {
        Duration::from_secs(15)
    } else {
        Duration::from_secs(seconds)
    }
}

/// Render one journaled frame back to an SSE [`Event`] byte-identically to
/// its original send: the exact composition the emit-site seam
/// (`journal_event`) used — `Event::default().id(seq).event(name).data(payload)`
/// — so axum produces the identical wire bytes, including the `id:` line
/// carrying the frame's seq.
fn frame_event(seq: u64, event_name: Option<&str>, data: &str) -> Event {
    let mut event = Event::default().id(seq.to_string());
    if let Some(name) = event_name {
        event = event.event(name);
    }
    event.data(data)
}

/// The shared replay-stream engine: build the 200 SSE body stream from a
/// resolved [`ReplayOutcome::Stream`] snapshot.
///
/// `keep_alive_interval` is the cadence from the streaming config
/// ([`keepalive_interval_from`] applies `build_keepalive`'s 0-mapping).
/// Door handlers handle the already-rendered error responses themselves;
/// this function focuses on the success-path SSE body.
pub fn replay_stream(
snapshot: JournalSnapshot,
keep_alive_interval: Duration,
) -> impl futures::Stream<Item = Result<Event, Infallible>> + Send + 'static {
let JournalSnapshot {
frames,
notify,
terminal,
entry,
last_seq,
..
} = snapshot;
// Weak reference for fail-open reaper handling: the registry and the
// producer's JournalHandle hold the strong refs; once both are gone the
// live tail closes instead of parking on keep-alives forever.
let entry = Arc::downgrade(&entry);

async_stream::stream! {
// Live-edge resume (empty snapshot): seed `last_sent` from the
// window's last seq (= the cursor the door resolved) so the first
// tail drain does NOT re-emit retained frames the client already
// has (duplicate-frame bug on after == last_seq resumes).
let mut last_sent: u64 = frames
.last()
.map(|frame| frame.seq)
.unwrap_or(last_seq);

// ---- Phase 1: verbatim replay of the snapshot frames ----
for frame in &frames {
yield Ok::<_, Infallible>(frame_event(
frame.seq,
frame.event_name.as_deref(),
&frame.data,
));
last_sent = frame.seq;
}
// Snapshot already terminal: all frames were just sent — close
// without ever emitting a keep-alive after the final frame.
if terminal {
return;
}

// ---- Phase 2: live tail ----
// The waiter future is created BEFORE the first state drain and
// re-armed each pass with `enable()` (tokio's documented wait-many
// pattern). Draining BEFORE the first wait catches frames appended
// between the snapshot and generator start (their notify_waiters()
// fired with no waiter registered — the tick fallback would delay
// them a full keep-alive interval otherwise); a notify landing
// between drain and re-arm is caught by the tick fallback.
let mut waiter = std::pin::pin!(notify.notified());
let mut tick = Box::pin(tokio::time::sleep(keep_alive_interval));
loop {
waiter.as_mut().enable();
// Re-check the entry: upgrade fails when the entry was reaped
// mid-tail (TTL) and no producer holds it — close (fail-open).
let Some(entry) = entry.upgrade() else {
return;
};
// Sync critical section: clone the unsent frames out under the
// entry lock; the std Mutex guard is never held across a yield.
let (terminal, new_frames) = {
let guard = entry
.lock()
.unwrap_or_else(|poisoned| poisoned.into_inner());
(
guard.terminal,
guard
.frames
.iter()
.filter(|frame| frame.seq > last_sent)
.cloned()
.collect::<Vec<_>>(),
)
};
for frame in new_frames {
yield Ok(frame_event(
frame.seq,
frame.event_name.as_deref(),
&frame.data,
));
last_sent = frame.seq;
}
// Terminal AND all frames sent (the drain above emitted every
// frame with seq > last_sent) ⇒ close.
if terminal {
return;
}
let tick_fired = tokio::select! {
_ = &mut waiter => false,
_ = &mut tick => true,
};
if tick_fired {
// Comment only on a silent interval (a data frame resets the
// client idle timer itself, matching how axum's
// KeepAliveStream resets on every event) — and never once
// the entry is terminal (no keep-alive after the final
// frame). Keep-alives carry no seq: data events only
// (Req 1.4/1.5).
yield Ok(Event::default().comment("keepalive"));
tick
.as_mut()
.reset(tokio::time::Instant::now() + keep_alive_interval);
}
}
}
}

/// Variant of [`replay_stream`] that applies a seq-mapping function to each
/// frame's `id:` line before rendering (e.g., the Responses door's protocol
/// seq offset: journal seq = protocol seq + 1). The `map_fn` receives the
/// journaled seq and returns the protocol-space seq to render on the wire.
pub fn replay_stream_mapped(
snapshot: JournalSnapshot,
keep_alive_interval: Duration,
map_fn: impl Fn(u64) -> u64 + Send + 'static,
) -> impl futures::Stream<Item = Result<Event, Infallible>> + Send + 'static {
let JournalSnapshot {
frames,
notify,
terminal,
entry,
last_seq,
..
} = snapshot;
let entry = Arc::downgrade(&entry);

async_stream::stream! {
// Live-edge resume (empty snapshot): seed from the window's last seq
// so the first tail drain does not re-emit retained frames.
let mut last_sent: u64 = frames
.last()
.map(|frame| frame.seq)
.unwrap_or(last_seq);

// ---- Phase 1: verbatim replay of the snapshot frames (with mapped seq) ----
for frame in &frames {
let wire_seq = map_fn(frame.seq);
yield Ok::<_, Infallible>(frame_event(
wire_seq,
frame.event_name.as_deref(),
&frame.data,
));
last_sent = frame.seq;
}
if terminal {
return;
}

// ---- Phase 2: live tail (drain-before-wait; see replay_stream) ----
let mut waiter = std::pin::pin!(notify.notified());
let mut tick = Box::pin(tokio::time::sleep(keep_alive_interval));
loop {
waiter.as_mut().enable();
let Some(entry) = entry.upgrade() else {
return;
};
let (terminal, new_frames) = {
let guard = entry
.lock()
.unwrap_or_else(|poisoned| poisoned.into_inner());
(
guard.terminal,
guard
.frames
.iter()
.filter(|frame| frame.seq > last_sent)
.cloned()
.collect::<Vec<_>>(),
)
};
for frame in new_frames {
let wire_seq = map_fn(frame.seq);
yield Ok(frame_event(
wire_seq,
frame.event_name.as_deref(),
&frame.data,
));
last_sent = frame.seq;
}
if terminal {
return;
}
let tick_fired = tokio::select! {
_ = &mut waiter => false,
_ = &mut tick => true,
};
if tick_fired {
if !terminal {
yield Ok(Event::default().comment("keepalive"));
}
tick
.as_mut()
.reset(tokio::time::Instant::now() + keep_alive_interval);
}
}
}
}

/// Variant taking the pre-resolved [`ReplayOutcome`] the door handler
/// already holds: `Some(stream)` for the success case, `None` for every
/// error shape (unknown/expired/too-new), which the handler renders as its
/// door-shaped 404/410/400 response.
pub fn replay_outcome_stream(
    outcome: ReplayOutcome,
    keep_alive_interval: Duration,
) -> Option<impl futures::Stream<Item = Result<Event, Infallible>> + Send + 'static> {
match outcome {
ReplayOutcome::Stream(snapshot) => Some(replay_stream(snapshot, keep_alive_interval)),
ReplayOutcome::Expired { .. }
| ReplayOutcome::Unknown
| ReplayOutcome::Foreign
| ReplayOutcome::CursorTooNew { .. } => None,
}
}

#[cfg(test)]
mod tests {
    use super::{parse_cursor, replay_stream, CursorChoice};
    use crate::stream_journal::{RenderedFrame, ReplayOutcome, StreamJournal};
    use axum::response::sse::Event;
    use axum::response::IntoResponse;
    use futures::StreamExt;
    use std::convert::Infallible;
    use std::sync::Arc;
    use std::time::Duration;

    /// Long enough that no keep-alive fires within the 1 s test bounds.
    const LONG_KEEPALIVE: Duration = Duration::from_secs(10);
    /// Short cadence for keep-alive/reaper tests.
    const SHORT_KEEPALIVE: Duration = Duration::from_millis(20);

    /// Render an [`Event`] to its SSE wire bytes (axum `Event` exposes no
    /// field accessors; this mirrors the axum sse tests' approach — a
    /// single-event `Sse` body collected via `to_bytes`), the same helper
    /// pattern as `handlers.rs`'s `event_to_sse_text`.
    async fn event_text(event: Event) -> String {
        let stream = futures::stream::iter(vec![Ok::<_, Infallible>(event)]);
        let resp = axum::response::Sse::new(stream).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .expect("collect single-event body");
        String::from_utf8(body.to_vec()).expect("utf-8")
    }

fn snapshot_of(journal: &StreamJournal, id: &str, after: Option<u64>) -> crate::stream_journal::JournalSnapshot {
match journal.replay(id, after, "owner") {
ReplayOutcome::Stream(snapshot) => snapshot,
other => panic!("expected Stream, got {other:?}"),
}
}

    // ---------------- cursor parsing ----------------

    #[test]
    fn cursor_absent_is_from_start() {
        assert_eq!(parse_cursor(None), CursorChoice::FromStart);
    }

    #[test]
    fn cursor_empty_is_from_start() {
        assert_eq!(parse_cursor(Some("")), CursorChoice::FromStart);
        assert_eq!(parse_cursor(Some("   ")), CursorChoice::FromStart);
    }

    #[test]
    fn cursor_valid_integer() {
        assert_eq!(parse_cursor(Some("0")), CursorChoice::After(0));
        assert_eq!(parse_cursor(Some("42")), CursorChoice::After(42));
        assert_eq!(parse_cursor(Some(" 7 ")), CursorChoice::After(7));
        assert_eq!(
            parse_cursor(Some("18446744073709551615")),
            CursorChoice::After(u64::MAX)
        );
    }

    #[test]
    fn cursor_invalid_non_integer() {
        assert_eq!(parse_cursor(Some("abc")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("1.5")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("1e3")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("0x10")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("1_000")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("+5")), CursorChoice::Invalid);
    }

    #[test]
    fn cursor_negative_is_invalid() {
        // u64::from_str rejects a leading '-': negative ⇒ Invalid.
        assert_eq!(parse_cursor(Some("-1")), CursorChoice::Invalid);
        assert_eq!(parse_cursor(Some("-999999")), CursorChoice::Invalid);
    }

    // ---------------- snapshot replay: order + byte-exactness ----------------

    #[tokio::test]
    async fn snapshot_replays_frames_in_order_with_exact_id_lines() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: r#"{"a":1}"#.to_owned(),
        });
        handle.record(RenderedFrame {
            event_name: Some("delta".to_owned()),
            data: r#"{"b":2}"#.to_owned(),
        });
        handle.mark_terminal();

        let snapshot = snapshot_of(&journal, "s", None);
        let mut stream = Box::pin(replay_stream(snapshot, LONG_KEEPALIVE));

        let first = stream.next().await.expect("frame 1");
        assert_eq!(
            event_text(first.expect("infallible")).await,
            "id: 1\ndata: {\"a\":1}\n\n"
        );
        let second = stream.next().await.expect("frame 2");
        assert_eq!(
            event_text(second.expect("infallible")).await,
            "id: 2\nevent: delta\ndata: {\"b\":2}\n\n"
        );
        assert!(stream.next().await.is_none(), "terminal closes the stream");
    }

    #[tokio::test]
    async fn multi_line_data_resplits_into_data_lines() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: "line1\nline2".to_owned(),
        });
        handle.mark_terminal();

        let snapshot = snapshot_of(&journal, "s", None);
        let mut stream = Box::pin(replay_stream(snapshot, LONG_KEEPALIVE));

        let frame = stream.next().await.expect("multi-line frame");
        assert_eq!(
            event_text(frame.expect("infallible")).await,
            "id: 1\ndata: line1\ndata: line2\n\n"
        );
    }

    // ---------------- live tail: Notify wakeup ----------------

    #[tokio::test]
    async fn live_tail_wakes_on_notify_and_yields_new_frame() {
        let journal = Arc::new(StreamJournal::default());
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: "first".to_owned(),
        });

        let snapshot = snapshot_of(&journal, "s", None);
        // LONG_KEEPALIVE: no keep-alive may precede the new frame inside the
        // 1 s bounds below.
        let mut stream = Box::pin(replay_stream(snapshot, LONG_KEEPALIVE));

        let first = stream.next().await.expect("snapshot frame");
        assert_eq!(
            event_text(first.expect("infallible")).await,
            "id: 1\ndata: first\n\n"
        );

        // Record after a short delay: the live tail must wake from Notify
        // and yield the new frame. The producer reuses the existing handle
        // (open would fail on the duplicate id).
        let producer = {
            let handle = handle.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                handle.record(RenderedFrame {
                    event_name: None,
                    data: "second".to_owned(),
                });
                handle.mark_terminal();
            })
        };

        let second = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("live tail woke within bound")
            .expect("new frame event");
        assert_eq!(
            event_text(second.expect("infallible")).await,
            "id: 2\ndata: second\n\n"
        );
        producer.await.expect("producer clean");

        // Terminal + all frames sent ⇒ close without further keep-alives.
        let closed = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("terminal close within bound");
        assert!(closed.is_none(), "stream must end after the terminal frame");
    }

    // ---------------- terminal close without keep-alive ----------------

    #[tokio::test]
    async fn terminal_snapshot_closes_without_keepalive() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: "done".to_owned(),
        });
        handle.mark_terminal();

        // Snapshot taken AFTER terminal marking, so replay closes in
        // phase 1 — no keep-alive comment ever, even on a short cadence.
        let snapshot = snapshot_of(&journal, "s", None);
        let mut stream = Box::pin(replay_stream(snapshot, SHORT_KEEPALIVE));

        let frame = stream.next().await.expect("replayed frame");
        assert_eq!(
            event_text(frame.expect("infallible")).await,
            "id: 1\ndata: done\n\n"
        );

        let closed = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("terminal close within bound");
        assert!(closed.is_none(), "no keep-alive after the final frame");
    }

    // ---------------- keep-alive emission while waiting ----------------

    #[tokio::test(start_paused = true)]
    async fn keepalive_emits_while_waiting_for_live_frames() {
        // start_paused makes time deterministic: awaiting next() auto-
        // advances to each keep-alive deadline (nothing has recorded yet),
        // surfacing exactly one comment per interval — no flaky sleeps.
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: "first".to_owned(),
        });

        let snapshot = snapshot_of(&journal, "s", None);
        let mut stream = Box::pin(replay_stream(snapshot, SHORT_KEEPALIVE));

        let first = stream.next().await.expect("snapshot frame");
        assert_eq!(
            event_text(first.expect("infallible")).await,
            "id: 1\ndata: first\n\n"
        );

        let ka1 = stream.next().await.expect("keep-alive comment");
        assert_eq!(
            event_text(ka1.expect("infallible")).await,
            ": keepalive\n\n"
        );
        let ka2 = stream.next().await.expect("second keep-alive comment");
        assert_eq!(
            event_text(ka2.expect("infallible")).await,
            ": keepalive\n\n"
        );

        // A record + terminal mark wakes the tail and closes the stream.
        handle.record(RenderedFrame {
            event_name: None,
            data: "final".to_owned(),
        });
        handle.mark_terminal();
        let last = stream.next().await.expect("final frame");
        assert_eq!(
            event_text(last.expect("infallible")).await,
            "id: 2\ndata: final\n\n"
        );
        assert!(stream.next().await.is_none(), "closes after terminal");
    }

    // ---------------- fail-open: reaped entry closes the tail ----------------

    #[tokio::test]
    async fn reaped_entry_closes_tail_without_error() {
        let journal = StreamJournal::default();
        let handle = journal.open("s", "owner").expect("open");
        handle.record(RenderedFrame {
            event_name: None,
            data: "only".to_owned(),
        });

        let snapshot = snapshot_of(&journal, "s", None);
        let mut stream = Box::pin(replay_stream(snapshot, SHORT_KEEPALIVE));

        let frame = stream.next().await.expect("replayed frame");
        assert_eq!(
            event_text(frame.expect("infallible")).await,
            "id: 1\ndata: only\n\n"
        );

        // Sweep the entry out from under the live tail (TTL reaper race):
        // drop the last producer handle and force the TTL. The next tick
        // (≤ SHORT_KEEPALIVE) finds the entry gone and closes the tail
        // cleanly — no error event, no parked keep-alive loop.
        drop(handle);
        journal.sweep_at(std::time::Instant::now() + Duration::from_secs(10_000));
        let closed = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("close within bound after reap");
        assert!(closed.is_none());
    }
}
