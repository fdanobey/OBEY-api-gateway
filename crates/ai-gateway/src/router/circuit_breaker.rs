use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

/// Circuit breaker states
#[derive(Debug, Clone, PartialEq)]
pub enum CircuitState {
    /// Circuit is closed, requests flow normally
    Closed,
    /// Circuit is open, requests are rejected
    Open {
        opened_at: Instant,
        retry_after: Duration,
    },
    /// Circuit is half-open, allowing test requests
    HalfOpen,
}

/// Default backoff sequence [5s, 10s, 20s, 40s, 300s]
fn default_backoff_sequence() -> Vec<Duration> {
    vec![
        Duration::from_secs(5),
        Duration::from_secs(10),
        Duration::from_secs(20),
        Duration::from_secs(40),
        Duration::from_secs(300),
    ]
}

/// Circuit breaker for provider failure detection
pub struct CircuitBreaker {
    state: Arc<RwLock<CircuitState>>,
    failure_threshold: u32,
    backoff_sequence: Vec<Duration>,
    current_backoff_index: AtomicUsize,
    consecutive_failures: AtomicUsize,
    /// Consecutive probe successes recorded while HalfOpen
    half_open_success_count: AtomicU32,
    /// Number of consecutive half-open probe successes required to close
    success_threshold: u32,
    /// True while a half-open probe claim is held
    probe_in_flight: AtomicBool,
/// The half-open probe claim: the owning task (so the claimant's own
/// repeated availability checks — selection filter, then the dispatch
/// loop's re-check — stay admitted) and the instant it was taken
/// (bounding how long a lost claim can block recovery)
probe_claim: Mutex<Option<(Option<tokio::task::Id>, Instant)>>,
/// Instant the breaker last transitioned Closed -> Open; used to
/// identify stale in-flight successes (dispatched before the open)
opened_at: Arc<RwLock<Option<Instant>>>,
/// `PROBE_CLAIM_LEASE`, or a shorter value in tests
probe_claim_lease: Duration,
}

/// A probe claim older than this may be stolen by the next caller. The
/// claim is normally released when the probe resolves; the lease only
/// matters when a caller claimed the probe but never dispatched (for
/// example, it was skipped by a pre-dispatch gate), which would
/// otherwise block recovery until the breaker map is reset.
const PROBE_CLAIM_LEASE: Duration = Duration::from_secs(30);

impl CircuitBreaker {
    /// Create a new circuit breaker with default backoff sequence [5s, 10s, 20s, 40s, 300s]
    #[allow(dead_code)]
    pub fn new(failure_threshold: u32) -> Self {
        Self::with_backoff_sequence(failure_threshold, default_backoff_sequence())
    }

    /// Create a circuit breaker with custom backoff sequence.
    ///
    /// Defensive layers (findings F-01/F-33): an empty `backoff_sequence`
    /// falls back to the default [5s, 10s, 20s, 40s, 300s] ladder, and a
    /// `failure_threshold` of 0 is treated as 1, so no config input can
    /// panic the request path on index-out-of-bounds or make the breaker
    /// permanently unopenable.
    pub fn with_backoff_sequence(failure_threshold: u32, backoff_sequence: Vec<Duration>) -> Self {
        Self {
            state: Arc::new(RwLock::new(CircuitState::Closed)),
            failure_threshold: failure_threshold.max(1),
            backoff_sequence: if backoff_sequence.is_empty() {
                default_backoff_sequence()
            } else {
                backoff_sequence
            },
            current_backoff_index: AtomicUsize::new(0),
            consecutive_failures: AtomicUsize::new(0),
            half_open_success_count: AtomicU32::new(0),
            success_threshold: 1,
 probe_in_flight: AtomicBool::new(false),
 probe_claim: Mutex::new(None),
 opened_at: Arc::new(RwLock::new(None)),
 probe_claim_lease: PROBE_CLAIM_LEASE,
 }
}

/// Builder: require `success_threshold` consecutive half-open probe
/// successes before the breaker transitions back to Closed (F-02).
/// A value of 0 is treated as 1.
pub fn with_success_threshold(mut self, success_threshold: u32) -> Self {
 self.success_threshold = success_threshold.max(1);
 self
}

/// Test-only builder: shorten the probe-claim lease so the steal path
/// can be exercised without sleeping for the production 30 s.
#[cfg(test)]
pub(crate) fn with_probe_claim_lease(mut self, lease: Duration) -> Self {
 self.probe_claim_lease = lease;
 self
}

    /// Check if the circuit breaker allows requests
    ///
    /// The Closed hot path takes only a read lock (F-27). Transitions
    /// (Open -> HalfOpen) use a write lock after a double-checked state
    /// read. When the open window expires, exactly one caller is admitted
    /// as the half-open probe; concurrent callers are refused until the
    /// probe resolves (F-03). While HalfOpen with the probe gate free
    /// (previous probe resolved but `success_threshold` not yet met),
    /// the next caller claims the gate as the next probe.
    pub async fn is_available(&self) -> bool {
        // Read-lock fast path: the Closed hot path never takes the
        // write lock.
        {
            let state = self.state.read().await;
            if matches!(&*state, CircuitState::Closed) {
                return true;
            }
        }

        // Double-checked transition path: re-check the state under the
        // write lock, since it may have changed in between.
        let mut state = self.state.write().await;
        match &*state {
            CircuitState::Closed => true,
            CircuitState::HalfOpen => self.try_claim_probe(),
            CircuitState::Open {
                opened_at,
                retry_after,
            } => {
                // Check if enough time has passed to transition to half-open
                if opened_at.elapsed() >= *retry_after && self.try_claim_probe() {
                    *state = CircuitState::HalfOpen;
                    self.half_open_success_count.store(0, Ordering::SeqCst);
                    true
                } else {
                    false
                }
            }
        }
    }

    /// Atomically claim the single half-open probe slot. Returns true for
    /// the one caller that wins the claim.
    ///
    /// The claim is owned by the calling task: the same task's repeated
    /// checks (provider selection filters, then the dispatch loop's
    /// re-check for the same request) stay admitted. Other tasks are
    /// refused while the claim is held. A claim older than
    /// `PROBE_CLAIM_LEASE` can be stolen so a claimant that never
    /// dispatched cannot block recovery forever.
    fn try_claim_probe(&self) -> bool {
        let current = tokio::task::try_id();
        let mut claim = self.probe_claim.lock().unwrap();
        if let Some((owner, claimed_at)) = *claim {
            // Plain Option equality: `None == None` (a `block_on` caller
            // without a task id) counts as the same owner, while distinct
            // spawned tasks always carry distinct ids.
 let same_owner = owner == current;
 if same_owner && claimed_at.elapsed() < self.probe_claim_lease {
 // The claimant's own repeated check stays admitted.
 return true;
 }
 if !same_owner && claimed_at.elapsed() < self.probe_claim_lease {
 // A different task holds a live claim: refuse.
 return false;
 }
 // Lease expired: the previous claimant never dispatched or
 // resolved; steal the claim so recovery cannot stall. The
 // gate flag is still set from the original claim (only
 // `release_probe` clears it), so a compare_exchange here
 // would always fail: take the claim unconditionally instead.
 }
 self.probe_in_flight.store(true, Ordering::SeqCst);
 *claim = Some((current, Instant::now()));
 true
}

/// Release the probe claim (the probe resolved or never dispatched).
///
/// `owner` is the calling task's id. A stale claimant — one whose
/// claim was stolen after the lease expired — must not release the
/// newer claim, so the claim is cleared only when it is absent or
/// still held by the caller (a `None` owner matches the `block_on`
/// no-task-id case, mirroring `try_claim_probe`'s ownership check).
fn release_probe(&self, owner: Option<tokio::task::Id>) {
 let mut claim = self.probe_claim.lock().unwrap();
 match *claim {
 Some((current_owner, _)) if current_owner != owner => {
 // The claim now belongs to a different task: leave it held.
 return;
 }
 _ => {}
 }
 *claim = None;
 self.probe_in_flight.store(false, Ordering::SeqCst);
}

    /// Whether a success/failure belongs to a request dispatched before
    /// the breaker opened. `None` (unknown) is treated as fresh.
    async fn dispatched_before_open(&self, dispatched_at: Option<Instant>) -> bool {
        match dispatched_at {
            Some(dispatched) => self
                .opened_at
                .read()
                .await
                .map(|opened| dispatched < opened)
                .unwrap_or(false),
            None => false,
        }
    }

    /// Record a successful request
    ///
    /// `dispatched_at` is the instant the request was dispatched; `None`
    /// means unknown and is treated as fresh. A stale in-flight success
    /// (dispatched before the breaker opened) must not close the breaker
    /// or reset the backoff ladder (F-24); only the half-open probe
    /// sequence re-closes the breaker (F-02).
    pub async fn record_success(&self, dispatched_at: Option<Instant>) {
        let mut state = self.state.write().await;
        match *state {
            CircuitState::HalfOpen => {
                // A stale in-flight success says nothing about current
                // health: ignore it without closing the breaker, resetting
                // the ladder, or releasing the probe gate (the real probe
                // may still be in flight).
                if self.dispatched_before_open(dispatched_at).await {
                    return;
                }
 let successes = self.half_open_success_count.fetch_add(1, Ordering::SeqCst) + 1;
 // The probe resolved: release the gate so the next probe
 // can be admitted when the threshold is not yet met.
 self.release_probe(tokio::task::try_id());
                if successes >= self.success_threshold {
                    self.consecutive_failures.store(0, Ordering::SeqCst);
                    self.current_backoff_index.store(0, Ordering::SeqCst);
                    self.half_open_success_count.store(0, Ordering::SeqCst);
                    *state = CircuitState::Closed;
                }
            }
            CircuitState::Closed => {
                self.consecutive_failures.store(0, Ordering::SeqCst);
                self.current_backoff_index.store(0, Ordering::SeqCst);
            }
            CircuitState::Open { .. } => {
                // Not a probe: a success recorded while the breaker is
                // open must not close it or reset the backoff ladder —
                // recovery is driven exclusively by the half-open probe
                // sequence (F-24, Req 2).
            }
        }
    }

/// Record a failed request
///
/// `dispatched_at` is the instant the request was dispatched; `None`
/// means unknown and is treated as fresh. A stale in-flight failure
/// (dispatched before the breaker opened) must not re-open the
/// breaker, escalate the backoff ladder, or release the probe gate
/// while the breaker is HalfOpen (symmetric to the success guard).
pub async fn record_failure(&self, dispatched_at: Option<Instant>) {
 {
 let state = self.state.write().await;
 if matches!(&*state, CircuitState::HalfOpen)
 && self.dispatched_before_open(dispatched_at).await
 {
 // A stale in-flight failure says nothing about current
 // health: ignore it without touching state, the backoff
 // index, or the probe gate.
 return;
 }
 }

 let failures = self.consecutive_failures.fetch_add(1, Ordering::SeqCst) + 1;

        if failures >= self.failure_threshold as usize {
            let backoff_index = self.current_backoff_index.load(Ordering::SeqCst);
            let retry_after =
                self.backoff_sequence[backoff_index.min(self.backoff_sequence.len() - 1)];

            let mut state = self.state.write().await;
            match *state {
                CircuitState::HalfOpen => {
                    // Failed in half-open, increase backoff
                    let next_index = (backoff_index + 1).min(self.backoff_sequence.len() - 1);
                    self.current_backoff_index
                        .store(next_index, Ordering::SeqCst);
                    let new_retry_after = self.backoff_sequence[next_index];
                    *state = CircuitState::Open {
                        opened_at: Instant::now(),
                        retry_after: new_retry_after,
                    };
 self.record_opened_at().await;
 // The failed probe resolved: release the gate and
 // reset the half-open success streak.
 self.half_open_success_count.store(0, Ordering::SeqCst);
 self.release_probe(tokio::task::try_id());
 }
                CircuitState::Open { .. } => {
                    // Late failure from a request that already passed the
                    // availability check: leave the existing window
                    // untouched. Resetting `opened_at` here would slide
                    // the open window under sustained concurrent failures
                    // (recovery would only begin backoff-after-last-failure,
                    // potentially never), so the half-open probe must stay
                    // anchored to the moment the breaker originally opened.
                }
 CircuitState::Closed => {
 // Transition to open
 *state = CircuitState::Open {
 opened_at: Instant::now(),
 retry_after,
 };
 self.record_opened_at().await;
 // Req 2.2 AC 3: the half-open success streak cannot
 // survive the Closed -> Open transition.
 self.half_open_success_count.store(0, Ordering::SeqCst);
 }
            }
        }
    }

    /// Store the instant of the most recent Closed/HalfOpen -> Open
    /// transition. Called while the state write lock is held.
    async fn record_opened_at(&self) {
        *self.opened_at.write().await = Some(Instant::now());
    }

    /// Get current state (for testing/monitoring)
    pub async fn get_state(&self) -> CircuitState {
        self.state.read().await.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::time::sleep;

    #[tokio::test]
    async fn test_circuit_breaker_starts_closed() {
        let cb = CircuitBreaker::new(3);
        assert!(cb.is_available().await);
        assert_eq!(cb.get_state().await, CircuitState::Closed);
    }

    #[tokio::test]
    async fn test_circuit_breaker_opens_after_threshold() {
        let cb = CircuitBreaker::new(3);

        // Record failures up to threshold
        cb.record_failure(None).await;
        cb.record_failure(None).await;
        assert!(cb.is_available().await);

        cb.record_failure(None).await;
        assert!(!cb.is_available().await);

        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_secs(5));
            }
            _ => panic!("Expected Open state"),
        }
    }

    #[tokio::test]
    async fn test_circuit_breaker_transitions_to_half_open() {
        // Short backoff keeps the wall-clock wait tiny; the default 5 s first
        // backoff value is asserted in test_circuit_breaker_opens_after_threshold.
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)]);

        cb.record_failure(None).await;
        assert!(!cb.is_available().await);

        // Wait for backoff period
        sleep(Duration::from_millis(60)).await;

        assert!(cb.is_available().await);
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
    }

    #[tokio::test]
    async fn test_circuit_breaker_closes_on_success() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)]);

        cb.record_failure(None).await;
        assert!(!cb.is_available().await);

        sleep(Duration::from_millis(60)).await;

        // is_available transitions to half-open
        assert!(cb.is_available().await);
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);

        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::Closed);
    }

    #[tokio::test]
    async fn test_circuit_breaker_exponential_backoff() {
        let cb = CircuitBreaker::with_backoff_sequence(
            1,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(30),
            ],
        );

        // First failure: 10ms backoff
        cb.record_failure(None).await;
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(10));
            }
            _ => panic!("Expected Open state"),
        }

        // Transition to half-open and fail again: 20ms backoff
        sleep(Duration::from_millis(15)).await;
        assert!(cb.is_available().await);
        cb.record_failure(None).await;
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(20));
            }
            _ => panic!("Expected Open state"),
        }

        // Transition to half-open and fail again: 30ms backoff
        sleep(Duration::from_millis(25)).await;
        assert!(cb.is_available().await);
        cb.record_failure(None).await;
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(30));
            }
            _ => panic!("Expected Open state"),
        }
    }

    #[tokio::test]
    async fn test_circuit_breaker_max_backoff() {
        // Use shorter durations for testing
        let cb = CircuitBreaker::with_backoff_sequence(
            1,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(30),
                Duration::from_millis(40),
                Duration::from_millis(50),
            ],
        );

        // Fail repeatedly to reach max backoff
        for i in 0..6 {
            cb.record_failure(None).await;
            let state = cb.get_state().await;
            if let CircuitState::Open { retry_after, .. } = state {
                sleep(retry_after + Duration::from_millis(5)).await;
                assert!(cb.is_available().await);
            }

            // After 5th failure, should be capped at 50ms
            if i >= 4 {
                match cb.get_state().await {
                    CircuitState::Open { retry_after, .. } => {
                        assert_eq!(retry_after, Duration::from_millis(50));
                    }
                    CircuitState::HalfOpen => {
                        // Expected after waiting
                    }
                    _ => panic!("Unexpected state"),
                }
            }
        }
    }

    #[tokio::test]
    async fn test_circuit_breaker_resets_backoff_on_success() {
        // Use short durations for testing
        let cb = CircuitBreaker::with_backoff_sequence(
            1,
            vec![
                Duration::from_millis(10),
                Duration::from_millis(20),
                Duration::from_millis(30),
            ],
        );

        // Fail and increase backoff
        cb.record_failure(None).await;
        sleep(Duration::from_millis(15)).await;
        assert!(cb.is_available().await);
        cb.record_failure(None).await;

        // Should be at 20ms backoff
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(20));
            }
            _ => panic!("Expected Open state"),
        }

        // Success should reset
        sleep(Duration::from_millis(25)).await;
        assert!(cb.is_available().await);
        cb.record_success(None).await;

        // Next failure should start at 10ms again
        cb.record_failure(None).await;
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(10));
            }
            _ => panic!("Expected Open state"),
        }
    }

    #[tokio::test]
    async fn test_default_backoff_sequence() {
        let cb = CircuitBreaker::new(1);
        assert_eq!(
            cb.backoff_sequence,
            vec![
                Duration::from_secs(5),
                Duration::from_secs(10),
                Duration::from_secs(20),
                Duration::from_secs(40),
                Duration::from_secs(300),
            ]
        );
    }

    /// Late failures recorded while the breaker is already open must not
    /// restart the open window: the half-open probe fires backoff after the
    /// breaker originally opened, not backoff after the last in-flight
    /// failure.
    #[tokio::test]
    async fn test_open_window_does_not_slide_on_late_failures() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(200)]);

        cb.record_failure(None).await;
        let opened_at = match cb.get_state().await {
            CircuitState::Open { opened_at, .. } => opened_at,
            _ => panic!("Expected Open state"),
        };

        // Simulate concurrent in-flight requests that already passed the
        // availability check and then failed while the breaker was open.
        cb.record_failure(None).await;
        cb.record_failure(None).await;

        match cb.get_state().await {
            CircuitState::Open {
                opened_at: after, ..
            } => {
                assert!(
                    after == opened_at,
                    "opened_at must not slide on late failures"
                );
            }
            _ => panic!("Expected Open state"),
        }
    }

    /// (a) An empty backoff sequence must fall back to the default ladder
    /// instead of panicking on index access (F-01/F-33).
    #[tokio::test]
    async fn test_empty_backoff_sequence_falls_back_to_default() {
        let cb = CircuitBreaker::with_backoff_sequence(1, Vec::new());
        assert_eq!(
            cb.backoff_sequence,
            vec![
                Duration::from_secs(5),
                Duration::from_secs(10),
                Duration::from_secs(20),
                Duration::from_secs(40),
                Duration::from_secs(300),
            ]
        );

        // Trigger the open transition: must not panic on the default index.
        cb.record_failure(None).await;
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_secs(5));
            }
            _ => panic!("Expected Open state"),
        }
    }

    /// (b) A failure threshold of 0 must be treated as 1 (F-33).
    #[tokio::test]
    async fn test_zero_failure_threshold_is_treated_as_one() {
        let cb = CircuitBreaker::with_backoff_sequence(0, vec![Duration::from_millis(50)]);
        assert_eq!(cb.failure_threshold, 1);

        cb.record_failure(None).await;
        assert!(
            !cb.is_available().await,
            "breaker must open after one failure"
        );
    }

    /// (c) `success_threshold` counts consecutive half-open probe successes
    /// before the breaker closes (F-02).
    #[tokio::test]
    async fn test_success_threshold_requires_consecutive_successes() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)])
            .with_success_threshold(3);
        assert_eq!(cb.success_threshold, 3);

        cb.record_failure(None).await;
        assert!(!cb.is_available().await);
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);

        // First two probe successes only accumulate the counter; the breaker
        // stays half-open and admits exactly one follow-up probe each time.
        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
        assert_eq!(cb.half_open_success_count.load(Ordering::SeqCst), 1);
        assert!(cb.is_available().await);

        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
        assert_eq!(cb.half_open_success_count.load(Ordering::SeqCst), 2);
        assert!(cb.is_available().await);

        // Third consecutive success closes the breaker and resets the counter.
        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::Closed);
        assert_eq!(cb.half_open_success_count.load(Ordering::SeqCst), 0);
    }

    /// (c) A success threshold of 0 must be treated as 1 (F-33).
    #[tokio::test]
    async fn test_zero_success_threshold_is_treated_as_one() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)])
            .with_success_threshold(0);
        assert_eq!(cb.success_threshold, 1);

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::Closed);
    }

    /// (c) A stale in-flight success — dispatched before the breaker opened —
    /// must not close the breaker or reset the backoff ladder (F-24).
    #[tokio::test]
    async fn test_stale_success_does_not_close_breaker() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)]);

        // Dispatch a request while the breaker is still closed ...
        let dispatched = Instant::now();
        // ... then the breaker opens (another request failed).
        cb.record_failure(None).await;
        let opened_at = match cb.get_state().await {
            CircuitState::Open { opened_at, .. } => Some(opened_at),
            _ => panic!("Expected Open state"),
        };
        assert!(opened_at.unwrap() > dispatched);

        // The stale request now reports success: the breaker must stay open
        // with its original window and must not reset the backoff ladder.
        cb.record_success(Some(dispatched)).await;
        match cb.get_state().await {
            CircuitState::Open {
                opened_at: after,
                retry_after,
            } => {
                assert!(after > dispatched);
                assert_eq!(retry_after, Duration::from_millis(50));
            }
            _ => panic!("Expected Open state after stale success"),
        }

        // A fresh probe success after the backoff still closes the breaker.
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        cb.record_success(None).await;
        assert_eq!(cb.get_state().await, CircuitState::Closed);
    }

    /// (c) The half-open success counter resets when the breaker
    /// transitions Closed -> Open (Req 2.2 AC 3).
    #[tokio::test]
    async fn test_success_counter_resets_on_open_transition() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)])
            .with_success_threshold(2);

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        cb.record_success(None).await;
        assert_eq!(cb.half_open_success_count.load(Ordering::SeqCst), 1);

        // Escalate to open again: the counter must reset.
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        cb.record_failure(None).await;
        assert_eq!(cb.half_open_success_count.load(Ordering::SeqCst), 0);
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(50));
            }
            _ => panic!("Expected Open state"),
        }
    }

    /// (d) Half-open admits exactly one probe; callers in other tasks are
    /// refused until the probe resolves, while the claimant's own re-checks
    /// (selection filter + dispatch re-check) stay admitted (F-03).
    #[tokio::test]
    async fn test_half_open_admits_single_probe() {
        let cb = Arc::new(CircuitBreaker::with_backoff_sequence(
            1,
            vec![Duration::from_millis(50)],
        ));

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;

        // First caller wins the probe.
        assert!(cb.is_available().await);
        assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
        assert!(cb.probe_in_flight.load(Ordering::SeqCst));

        // The claimant's own re-check (same task) stays admitted: selection
        // filters and the dispatch loop both call `is_available`.
        assert!(cb.is_available().await);
        assert!(cb.is_available().await);

        // Callers in other tasks are refused while the probe is in flight.
        let other = {
            let cb = cb.clone();
            tokio::spawn(async move { cb.is_available().await })
        };
        assert!(!other.await.unwrap());

        // The probe resolves (failure): the gate releases and the backoff
        // index escalates exactly as before.
        cb.record_failure(None).await;
        assert!(!cb.probe_in_flight.load(Ordering::SeqCst));
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                // The sequence has one entry, so the escalated index stays at
                // the single (maximum) value.
                assert_eq!(retry_after, Duration::from_millis(50));
            }
            _ => panic!("Expected Open state after failed probe"),
        }
    }

    /// (d) A failed half-open probe escalates the backoff index exactly as
    /// before and releases the probe gate (F-03).
    #[tokio::test]
    async fn test_failed_probe_escalates_backoff_and_releases_gate() {
        let cb = CircuitBreaker::with_backoff_sequence(
            1,
            vec![Duration::from_millis(50), Duration::from_millis(80)],
        );

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        assert!(cb.probe_in_flight.load(Ordering::SeqCst));

        cb.record_failure(None).await;
        assert!(!cb.probe_in_flight.load(Ordering::SeqCst));
        match cb.get_state().await {
            CircuitState::Open { retry_after, .. } => {
                assert_eq!(retry_after, Duration::from_millis(80));
            }
            _ => panic!("Expected Open state after failed probe"),
        }
    }

    /// (d) A successful half-open probe releases the probe gate (F-03).
    #[tokio::test]
    async fn test_successful_probe_releases_gate() {
        let cb = CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)]);

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;
        assert!(cb.is_available().await);
        assert!(cb.probe_in_flight.load(Ordering::SeqCst));

        cb.record_success(None).await;
        assert!(!cb.probe_in_flight.load(Ordering::SeqCst));
        assert_eq!(cb.get_state().await, CircuitState::Closed);
    }

    /// (d) Under real concurrency, exactly one caller is admitted as the
    /// half-open probe (F-03).
    #[tokio::test]
    async fn test_concurrent_half_open_admits_exactly_one() {
        let cb = Arc::new(CircuitBreaker::with_backoff_sequence(
            1,
            vec![Duration::from_millis(50)],
        ));

        cb.record_failure(None).await;
        sleep(Duration::from_millis(60)).await;

        let barrier = Arc::new(tokio::sync::Barrier::new(17));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let cb = cb.clone();
            let barrier = barrier.clone();
            handles.push(tokio::spawn(async move {
                barrier.wait().await;
                cb.is_available().await
            }));
        }
        barrier.wait().await;

        let mut admitted = 0;
        for handle in handles {
            if handle.await.unwrap() {
                admitted += 1;
            }
        }
 assert_eq!(admitted, 1, "exactly one probe must be admitted");
 assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
}

/// (d) A claimant that never dispatched (never released its claim)
/// must not wedge the breaker in HalfOpen forever: once the claim
/// lease expires, a different task's availability check steals the
/// claim and is admitted (review finding 1).
///
/// Real (short) sleeps, not `tokio::time::pause`: the breaker's
/// windows are measured with `std::time::Instant`, which paused
/// time does not advance. The configurable lease keeps the wait at
/// a few hundred milliseconds instead of the production 30 s.
#[tokio::test]
async fn test_expired_probe_claim_is_stolen_by_next_caller() {
 let cb = Arc::new(
 CircuitBreaker::with_backoff_sequence(1, vec![Duration::from_millis(50)])
 .with_probe_claim_lease(Duration::from_millis(200)),
 );

 cb.record_failure(None).await;
 sleep(Duration::from_millis(60)).await;

 // First caller wins the probe and never dispatches — the claim
 // is never released.
 assert!(cb.is_available().await);
 assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
 assert!(cb.probe_in_flight.load(Ordering::SeqCst));

 // Within the lease, a different task is still refused.
 let refused = {
 let cb = cb.clone();
 tokio::spawn(async move { cb.is_available().await })
 };
 assert!(!refused.await.unwrap());

 // Past the lease, a different task steals the claim and is
 // admitted.
 sleep(Duration::from_millis(250)).await;
 let stolen = {
 let cb = cb.clone();
 tokio::spawn(async move { cb.is_available().await })
 };
 assert!(
 stolen.await.unwrap(),
 "an expired probe claim must be stealable by the next caller"
 );
}
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
           #![proptest_config(ProptestConfig {
               cases: 10,
               .. ProptestConfig::default()
           })]

           /// **Validates: Requirements 9.2-9.6**
           ///
           /// Property 4: Circuit Breaker State Transitions
           ///
           /// For any circuit breaker, the state transitions shall follow:
           /// - Closed → (after failure) → Open
           /// - Open → (after backoff) → HalfOpen
           /// - HalfOpen → (after test success) → Closed
           /// - HalfOpen → (after test failure) → Open with increased backoff
           #[test]
           fn prop_circuit_breaker_state_transitions(
               failure_threshold in 1u32..=5,
               backoff_ms in prop::collection::vec(10u64..=100, 2..=5)
           ) {
               tokio::runtime::Runtime::new().unwrap().block_on(async {
                   let backoff_durations: Vec<Duration> = backoff_ms.iter()
                       .map(|&ms| Duration::from_millis(ms))
                       .collect();

                   let cb = CircuitBreaker::with_backoff_sequence(
                       failure_threshold,
                       backoff_durations.clone(),
                   );

                   // Initial state: Closed
                   assert_eq!(cb.get_state().await, CircuitState::Closed);
                   assert!(cb.is_available().await);

                   // Transition: Closed → Open (after threshold failures)
                   for _ in 0..failure_threshold {
                       cb.record_failure(None).await;
                   }

                   assert!(!cb.is_available().await);
                   match cb.get_state().await {
                       CircuitState::Open { retry_after, .. } => {
                           assert_eq!(retry_after, backoff_durations[0]);
                       }
                       _ => panic!("Expected Open state after failures"),
                   }

                   // Transition: Open → HalfOpen (after backoff)
                   tokio::time::sleep(backoff_durations[0] + Duration::from_millis(5)).await;
                   assert!(cb.is_available().await);
                   assert_eq!(cb.get_state().await, CircuitState::HalfOpen);

    // Transition: HalfOpen → Closed (after success)
    cb.record_success(None).await;
    assert_eq!(cb.get_state().await, CircuitState::Closed);
    assert!(cb.is_available().await);

                   // Transition: HalfOpen → Open with increased backoff (after failure)
                   for _ in 0..failure_threshold {
                       cb.record_failure(None).await;
                   }
                   tokio::time::sleep(backoff_durations[0] + Duration::from_millis(5)).await;
                   assert!(cb.is_available().await);
                   assert_eq!(cb.get_state().await, CircuitState::HalfOpen);

                   cb.record_failure(None).await;

                   assert!(!cb.is_available().await);
                   match cb.get_state().await {
                       CircuitState::Open { retry_after, .. } => {
                           let expected_backoff = backoff_durations.get(1)
                               .copied()
                               .unwrap_or(*backoff_durations.last().unwrap());
                           assert_eq!(retry_after, expected_backoff);
                       }
                       _ => panic!("Expected Open state with increased backoff"),
                   }
               });
           }

           /// **Validates: Requirements 9.7, 9.8**
           ///
           /// Property 5: Circuit Breaker Backoff Sequence
           ///
           /// For any sequence of circuit breaker failures, the backoff times shall follow
           /// the sequence [5s, 10s, 20s, 40s, 300s] with 300s as the maximum.
           #[test]
           fn prop_circuit_breaker_backoff_sequence(
               failure_threshold in 1u32..=1,
           ) {
               tokio::runtime::Runtime::new().unwrap().block_on(async {
                   // Use very short durations for testing (divide by 1000)
                   // This maintains the sequence ratios while keeping tests fast
                   let test_sequence = vec![
                       Duration::from_millis(5),    // 5s -> 5ms
                       Duration::from_millis(10),   // 10s -> 10ms
                       Duration::from_millis(20),   // 20s -> 20ms
                       Duration::from_millis(40),   // 40s -> 40ms
                       Duration::from_millis(300),  // 300s -> 300ms
                   ];

                   let cb = CircuitBreaker::with_backoff_sequence(
                       failure_threshold,
                       test_sequence.clone(),
                   );

                   // Verify the backoff sequence is correctly configured
                   assert_eq!(cb.backoff_sequence, test_sequence);

                   // Test progression through the backoff sequence
                   for i in 0..test_sequence.len() {
                       // Trigger failures to open the circuit
                       for _ in 0..failure_threshold {
                           cb.record_failure(None).await;
                       }

                       // Verify the circuit is open with correct backoff
                       assert!(!cb.is_available().await);
                       match cb.get_state().await {
                           CircuitState::Open { retry_after, .. } => {
                               assert_eq!(
                                   retry_after,
                                   test_sequence[i],
                                   "Failure iteration {}: expected backoff {:?}, got {:?}",
                                   i, test_sequence[i], retry_after
                               );
                           }
                           _ => panic!("Expected Open state after failures at iteration {}", i),
                       }

                       // Wait for backoff and transition to half-open
                       tokio::time::sleep(test_sequence[i] + Duration::from_millis(2)).await;
                       assert!(cb.is_available().await);
                       assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
                   }

                   // Verify maximum backoff is capped at the last value (300ms in test)
                   // After exhausting the sequence, further failures should stay at max
                   for _ in 0..failure_threshold {
                       cb.record_failure(None).await;
                   }

                   match cb.get_state().await {
                       CircuitState::Open { retry_after, .. } => {
                           assert_eq!(
                               retry_after,
                               *test_sequence.last().unwrap(),
                               "Backoff should be capped at maximum value"
                           );
                       }
                       _ => panic!("Expected Open state"),
                   }
               });
           }

           /// **Validates: Requirements 9.9**
           ///
           /// Property 6: Circuit Breaker Reset
           ///
           /// For any circuit breaker in Open state, a successful request shall reset
           /// the backoff time to 5 seconds and transition to Closed state.
           #[test]
           fn prop_circuit_breaker_reset(
               failure_threshold in 1u32..=3,
               backoff_ms in prop::collection::vec(10u64..=100, 3..=5),
               num_failures_before_success in 1usize..=4,
           ) {
               tokio::runtime::Runtime::new().unwrap().block_on(async {
                   let backoff_durations: Vec<Duration> = backoff_ms.iter()
                       .map(|&ms| Duration::from_millis(ms))
                       .collect();

                   let cb = CircuitBreaker::with_backoff_sequence(
                       failure_threshold,
                       backoff_durations.clone(),
                   );

                   // Progress through multiple failure cycles to increase backoff
                   let max_iterations = num_failures_before_success.min(backoff_durations.len());
                   for i in 0..max_iterations {
                       // Trigger failures to open the circuit
                       for _ in 0..failure_threshold {
                           cb.record_failure(None).await;
                       }

                       // Verify circuit is open with expected backoff
                       assert!(!cb.is_available().await);
                       match cb.get_state().await {
                           CircuitState::Open { retry_after, .. } => {
                               assert_eq!(retry_after, backoff_durations[i]);
                           }
                           _ => panic!("Expected Open state at iteration {}", i),
                       }

                       // Wait for backoff and transition to half-open
                       tokio::time::sleep(backoff_durations[i] + Duration::from_millis(2)).await;
                       assert!(cb.is_available().await);
                       assert_eq!(cb.get_state().await, CircuitState::HalfOpen);
                   }

    // Now record a successful request - this should reset everything
    cb.record_success(None).await;

                   // Verify circuit is closed
                   assert_eq!(cb.get_state().await, CircuitState::Closed);
                   assert!(cb.is_available().await);

                   // Trigger failures again - backoff should reset to first value
                   for _ in 0..failure_threshold {
                       cb.record_failure(None).await;
                   }

                   // Verify circuit is open with FIRST backoff value (reset)
                   assert!(!cb.is_available().await);
                   match cb.get_state().await {
                       CircuitState::Open { retry_after, .. } => {
                           assert_eq!(
                               retry_after,
                               backoff_durations[0],
                               "After success, backoff should reset to first value {:?}, got {:?}",
                               backoff_durations[0], retry_after
                           );
                       }
                       _ => panic!("Expected Open state after reset"),
                   }
               });
           }
       }
}
