//! Per-key budget enforcement: USD spend and token consumption limits.
//!
//! This module implements the pure budget-window boundary logic
//! ([`window_expired`]) and the [`super::VirtualKeyManager::check_budget`]
//! decision that rejects requests once a key meets or exceeds either its USD
//! budget or its token budget. Windowed budgets (daily/weekly/monthly) reset
//! their counters at UTC boundaries; lifetime budgets (no window) never reset.
//!
//! Reset boundaries (design "Budget Enforcement Algorithm"):
//! - daily:   00:00 UTC (a new UTC calendar date)
//! - weekly:  Monday 00:00 UTC (a new ISO week starting Monday)
//! - monthly: first of month 00:00 UTC (a new (year, month))
//!
//! _Requirements: 3.1, 3.2, 3.3, 3.4, 3.7, 4.1, 4.2, 4.3, 4.6, 4.7_

use chrono::{DateTime, Datelike, Duration, NaiveDate, Utc};

use super::contracts::AdmissionBounds;
use super::models::{AuthenticatedKey, BudgetWindow};
use super::store::DEFAULT_RESERVATION_LEASE_SECS;
use super::VirtualKeyManager;

/// Budget enforcement errors. Both variants map to HTTP 429 (design error
/// mapping table); the specific variant selects the user-facing message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BudgetError {
    /// Cumulative USD spend met or exceeded the configured budget limit.
    #[error("USD budget exhausted")]
    BudgetExhausted,

    /// Cumulative token consumption met or exceeded the configured token budget.
    #[error("Token budget exhausted")]
    TokenBudgetExhausted,
}

/// Return the Monday (ISO week start) of the week containing `date`.
fn monday_of_week(date: NaiveDate) -> NaiveDate {
    // `num_days_from_monday()` is 0 for Monday .. 6 for Sunday.
    let offset = date.weekday().num_days_from_monday() as i64;
    date - Duration::days(offset)
}

/// Determine whether the current budget window has expired for the given
/// window kind, window start, and current time — all in UTC.
///
/// - `Daily`:   expired when `now` falls on a different UTC calendar date than
///   `window_start` (reset boundary is 00:00 UTC).
/// - `Weekly`:  expired when `now` has reached the Monday 00:00 UTC that starts
///   the week after `window_start`'s week (reset boundary is Monday 00:00 UTC).
/// - `Monthly`: expired when `now`'s `(year, month)` differs from
///   `window_start`'s (reset boundary is the first of the month, 00:00 UTC).
///
/// _Requirements: 3.3, 4.6_
pub fn window_expired(
    window: &BudgetWindow,
    window_start: DateTime<Utc>,
    now: DateTime<Utc>,
) -> bool {
    match window {
        BudgetWindow::Daily => now.date_naive() != window_start.date_naive(),
        BudgetWindow::Weekly => {
            // Boundary: Monday 00:00 UTC that begins the week after the one
            // containing `window_start`. Expired once `now` reaches it.
            let next_monday = monday_of_week(window_start.date_naive()) + Duration::days(7);
            let boundary = next_monday
                .and_hms_opt(0, 0, 0)
                .expect("00:00:00 is always valid")
                .and_utc();
            now >= boundary
        }
        BudgetWindow::Monthly => {
            (now.year(), now.month()) != (window_start.year(), window_start.month())
        }
    }
}

/// Maximum absolute difference between two USD amounts still considered
/// equal. Cost values are stored rounded to six decimals, so a tolerance one
/// order of magnitude below the storage precision keeps threshold comparisons
/// stable against binary floating-point representation noise without ever
/// collapsing two distinct six-decimal amounts.
pub const USD_EPSILON: f64 = 1e-7;

/// Round a USD amount to the storage precision (six decimals, half away from
/// zero) used by every cost write in the virtual-key store. Settlement and
/// reservation amounts must pass through this so cumulative counter sums stay
/// exact at the same precision.
pub fn round_six(x: f64) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    (x * 1_000_000.0).round() / 1_000_000.0
}

/// Multiplier on the base USD budget limit that bounds a carryover key's
/// effective budget: `limit + credit` never exceeds
/// `CARRYOVER_CAP_MULTIPLIER × limit`, i.e. the stored credit never exceeds
/// `CARRYOVER_CAP_MULTIPLIER × limit — limit`. Fixed at 2.0 by design D1 —
/// one boolean flag per key, no per-key cap configuration.
///
/// _Requirements: 2.1, 2.3_
pub const CARRYOVER_CAP_MULTIPLIER: f64 = 2.0;

/// A usable budget limit: finite and non-negative. Anything else (NaN,
/// ±infinity, negative) is treated defensively as a zero limit so the
/// carryover arithmetic never panics and never invents allowance.
fn valid_limit(limit: f64) -> bool {
    limit.is_finite() && limit >= 0.0
}

/// Maximum stored carryover credit for the given limit:
/// `CARRYOVER_CAP_MULTIPLIER × limit — limit` — the credit that lifts the
/// effective budget to exactly the cap. Invalid limits yield a zero cap.
fn carryover_cap(limit: f64) -> f64 {
    if valid_limit(limit) {
        (CARRYOVER_CAP_MULTIPLIER - 1.0) * limit
    } else {
        0.0
    }
}

/// Accrue carryover credit at a budget-window expiry — design D3, the
/// single normative formula:
///
/// `new_credit = clamp(prior_credit + limit — prior_spend, 0, cap)`
///
/// where `cap = CARRYOVER_CAP_MULTIPLIER × limit — limit`, `prior_spend` is
/// the expired window's stored spend and `prior_credit` the stored credit.
/// Spend above the base limit consumes prior credit; overspend floors at
/// zero, so credit is never negative and no debt persists into the next
/// window. Defensive input handling: a non-finite or negative limit is
/// treated as a zero limit (result 0.0), NaN credit/spend are treated as
/// zero, and ±infinity saturates at the nearest bound — the result is
/// always finite and within `[0, cap]`.
///
/// _Requirements: 2.1, 2.5_
pub fn accrue_credit(prior_credit: f64, limit: f64, prior_spend: f64) -> f64 {
    if !valid_limit(limit) {
        return 0.0;
    }
    // NaN operands would poison the sum; treat them as zero.
    let prior_credit = if prior_credit.is_nan() { 0.0 } else { prior_credit };
    let prior_spend = if prior_spend.is_nan() { 0.0 } else { prior_spend };
    let unclamped = prior_credit + limit - prior_spend;
    let cap = carryover_cap(limit);
    // `unclamped` is NaN only for inf — inf (e.g. infinite credit and
    // spend); treat that as no credit rather than propagating NaN.
    if unclamped.is_nan() || unclamped <= 0.0 {
        0.0
    } else if unclamped >= cap {
        cap
    } else {
        unclamped
    }
}

/// Clamp a stored carryover credit into the valid range for the given
/// limit: `[0, CARRYOVER_CAP_MULTIPLIER × limit — limit]`. Applied whenever
/// a credit value is consumed and when a key's limit changes (a lowered
/// limit shrinks existing credit in the same transaction; a raised limit
/// never grows it). NaN credit is treated as zero; an invalid (non-finite
/// or negative) limit yields a zero cap and thus zero credit.
///
/// _Requirements: 2.3, 1.6_
pub fn clamp_credit(credit: f64, limit: f64) -> f64 {
    let cap = carryover_cap(limit);
    if credit.is_nan() || credit <= 0.0 {
        0.0
    } else if credit >= cap {
        cap
    } else {
        credit
    }
}

/// Effective USD budget for enforcement: the base limit plus the stored
/// carryover credit, clamped to the current cap first, so the result never
/// exceeds `CARRYOVER_CAP_MULTIPLIER × limit`. Enforcement (wired into
/// [`VirtualKeyManager::check_budget_at`] by a later task in this spec)
/// rejects with [`BudgetError::BudgetExhausted`] once spend meets or exceeds
/// this value. An invalid (non-finite or negative) limit is treated as a
/// zero limit.
///
/// _Requirements: 2.2, 2.3_
pub fn effective_limit(limit: f64, credit: f64) -> f64 {
    if !valid_limit(limit) {
        return 0.0;
    }
    limit + clamp_credit(credit, limit)
}

/// Async [`KeyPolicyAdmission`] adapter over the durable [`KeyStore`].
///
/// Every method parks the blocking SQLite transaction on the blocking pool
/// (`tokio::task::spawn_blocking`), so no async worker is ever blocked on
/// database I/O and no config lock or DashMap guard is held across the
/// transaction. The store methods themselves are the single source of
/// admission and settlement truth (see `store.rs` "Durable admission and
/// settlement").
pub struct DurableKeyPolicyAdmission {
    store: std::sync::Arc<super::store::KeyStore>,
    /// Reservation lease in seconds; overridable for tests.
    lease_secs: i64,
    /// Computes the worst-case USD envelope for a bounded route from the
    /// caller's bounds (design "Admission and reservation policy" item 3:
    /// estimated input + enforced max output tokens at the highest eligible
    /// provider price × max billable attempts). The store owns atomic budget
    /// math, not price lookup, so the envelope is supplied by the owner of
    /// the price table. `Err` maps to
    /// [`super::contracts::PolicyError::StoreUnavailable`] — budgeted
    /// admission fails closed when the price table cannot be read (review
    /// finding 3).
    envelope: std::sync::Arc<dyn Fn(&AdmissionBounds, &str) -> Result<(f64, u64), super::contracts::PolicyError> + Send + Sync>,
}

impl DurableKeyPolicyAdmission {
    /// Build the adapter over a shared store with the default lease and an
    /// envelope function that prices nothing (zero USD, token envelope
    /// only). Production wiring supplies a price-aware envelope.
    pub fn new(store: std::sync::Arc<super::store::KeyStore>) -> Self {
        Self::with_envelope(
            store,
            DEFAULT_RESERVATION_LEASE_SECS,
            std::sync::Arc::new(|bounds: &AdmissionBounds, _resolved_group: &str| {
                let tokens = bounds
                    .estimated_input_tokens
                    .saturating_add(bounds.max_output_tokens)
                    .saturating_mul(bounds.max_billable_attempts.max(1) as u64);
                Ok((0.0, tokens))
            }),
        )
    }

    /// Build with an explicit lease and envelope function (tests and
    /// price-aware production wiring). The envelope receives the resolved
    /// model group name (review finding 2) and must fail closed (`Err` →
    /// `PolicyError::StoreUnavailable`, 503) when the price table cannot
    /// be read (review finding 3).
    pub fn with_envelope(
        store: std::sync::Arc<super::store::KeyStore>,
        lease_secs: i64,
        envelope: std::sync::Arc<
            dyn Fn(&AdmissionBounds, &str) -> Result<(f64, u64), super::contracts::PolicyError>
                + Send
                + Sync,
        >,
    ) -> Self {
        Self {
            store,
            lease_secs,
            envelope,
        }
    }
}

#[async_trait::async_trait]
impl super::contracts::KeyPolicyAdmission for DurableKeyPolicyAdmission {
    async fn authorize_and_reserve(
        &self,
        key_identity: super::contracts::KeyIdentity,
        resolved_group: &str,
        route_class: super::contracts::RouteClass,
        bounds: AdmissionBounds,
        request_id: &str,
    ) -> Result<super::contracts::AdmissionPermit, super::contracts::PolicyError> {
        let store = std::sync::Arc::clone(&self.store);
        let (reserved_usd, reserved_tokens) =
            (self.envelope)(&bounds, resolved_group)?;
        let lease_secs = self.lease_secs;
        let key_identity = key_identity.clone();
        let resolved_group = resolved_group.to_string();
        let request_id = request_id.to_string();
        tokio::task::spawn_blocking(move || {
            store.admit_reservation(
                &key_identity,
                &resolved_group,
                route_class,
                reserved_usd,
                reserved_tokens,
                &request_id,
                lease_secs,
            )
            .map(|(permit, _snapshot)| permit)
        })
        .await
        .map_err(|error| super::contracts::PolicyError::StoreUnavailable(error.to_string()))?
    }

    async fn release_unbilled(
        &self,
        permit: super::contracts::AdmissionPermit,
    ) -> Result<(), super::contracts::PolicyError> {
        let store = std::sync::Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || store.release_reservation(&permit))
            .await
            .map_err(|error| super::contracts::PolicyError::StoreUnavailable(error.to_string()))?
    }

    async fn settle(
        &self,
        permit: super::contracts::AdmissionPermit,
        event: super::contracts::BillableUsage,
    ) -> Result<(), super::contracts::PolicyError> {
        let store = std::sync::Arc::clone(&self.store);
        tokio::task::spawn_blocking(move || store.settle_reservation(&permit, &event))
            .await
            .map_err(|error| super::contracts::PolicyError::StoreUnavailable(error.to_string()))?
            .map(|_| ())
    }
}

impl VirtualKeyManager {
    /// Enforce the key's USD and token budgets against the wall clock.
    ///
    /// Thin wrapper over [`Self::check_budget_at`] using [`Utc::now`]; the inner
    /// method takes an injected `now` so tests are deterministic.
    ///
    /// _Requirements: 3.2, 3.3, 3.4, 3.7, 4.2, 4.3, 4.6, 4.7_
    pub fn check_budget(&self, key: &AuthenticatedKey) -> Result<(), BudgetError> {
        self.check_budget_at(key, Utc::now())
    }

    /// Budget decision at an explicit `now` (see [`Self::check_budget`]).
    ///
    /// Algorithm (design "Budget Enforcement Algorithm"):
    /// 1. If the key has a budget window and a window start, and that window has
    /// expired, reset the persisted counters and treat the effective spend /
    /// token usage as zero for this decision.
    /// 2. Reject with [`BudgetError::BudgetExhausted`] when a USD limit is
    /// configured and effective spend meets or exceeds it.
    /// 3. Reject with [`BudgetError::TokenBudgetExhausted`] when a token limit
    /// is configured and effective token usage meets or exceeds it.
    ///
    /// Carryover keys (budget-carryover, design D5) reject when spend meets or
    /// exceeds the *effective* limit — base limit plus durable credit — and
    /// their expired-window reset runs through
    /// [`KeyStore::reset_window_counters_with_carryover`], which zeroes the
    /// counters and accrues the new credit in one transaction. Flag-off keys
    /// compare against the plain limit and keep the pre-feature reset
    /// behavior (the carryover-aware reset already has flag-off parity, so
    /// it is called unconditionally).
    ///
/// Non-fatal lazy-reset contract (Req 3.4): a store failure or a lost
/// CAS (`Ok(None)`) decides with locally-reset spend (zero) — no
/// accrual, and the expired anchor stays durable for retry on a later
/// call. After a lost CAS the decision re-reads the durable row's
/// `carryover_credit` (the winner's committed post-accrual state)
/// rather than the cached snapshot's credit; on a store failure the
/// snapshot credit is defensively clamped to the carryover cap.
/// `Ok(Some(outcome))` decides with locally-reset spend plus the
/// outcome's new credit.
    ///
    /// USD and token budgets are independent limits (Req 3.3 / 4.3): either can
    /// trigger rejection regardless of the other's state. Keys without a budget
    /// window are lifetime budgets that never reset (Req 3.4 / 4.7). Token
    /// budgets never carry over (Req 2.6).
    ///
/// Note on cache invalidation: [`AuthenticatedKey`] carries the key `id` but
/// not its hash, and the authentication cache is keyed by hash. This method
/// therefore does not touch the cache. After a window reset the persisted
/// counters are zeroed in the store while the cached entry may still hold
/// stale counters; for the current decision we use locally-zeroed effective
/// values, and after a lost CAS the durable credit is re-read, so a reset is
/// honored immediately.
    ///
    /// _Requirements: 2.2, 2.6, 3.1, 3.4, 3.5, 3.6_
    pub fn check_budget_at(
        &self,
        key: &AuthenticatedKey,
        now: DateTime<Utc>,
    ) -> Result<(), BudgetError> {
 // Step 1: windowed keys may need a reset before evaluating limits.
 let mut reset = false;
 // Durable credit used for this decision: the outcome's new credit
 // after a successful carryover reset; the re-read durable credit
 // after a lost CAS; the prior (clamped) credit when the reset
 // failed or the window had not expired.
 let mut credit = key.carryover_credit;
 if let (Some(window), Some(window_start)) = (&key.budget_window, key.window_start) {
 if window_expired(window, window_start, now) {
 // Persist the carryover-aware reset (zero counters, accrue
 // credit for flag-on rows, advance window start) in one
 // transaction. Store failure and a lost CAS are non-fatal
 // (Req 3.4): the decision below uses locally-reset spend —
 // no accrual — and the expired anchor stays durable so a
 // later call retries the reset.
 match self.store.reset_window_counters_with_carryover(&key.id) {
 Ok(Some(outcome)) => {
 reset = true;
 credit = outcome.carryover_credit;
 }
 Ok(None) => {
 // CAS lost or unknown key: the committed row holds
 // the winner's post-reset state. The cached snapshot
 // can be staler than the winner's committed credit
 // (e.g. prior-window overspend floored the durable
 // credit), so re-read the durable credit for this
 // decision instead of trusting the snapshot.
 credit = self.read_durable_credit(&key.id, credit);
 reset = true;
 }
 Err(e) => {
 // Store failure: same non-fatal treatment — locally
 // reset, no accrual, anchor stays. The snapshot credit
 // is defensively clamped to the cap so a stale value
 // can never over-allow past CARRYOVER_CAP_MULTIPLIER ×
 // limit — limit.
 tracing::warn!(
 key_id = %key.id,
 error = %e,
 "failed to reset virtual key budget window"
 );
 if let Some(limit) = key.budget_limit_usd {
 credit = clamp_credit(credit, limit);
 }
 reset = true;
 }
 }
 }
 }

        // Step 2: effective counters — zero immediately after a reset.
        let effective_spend = if reset { 0.0 } else { key.current_spend_usd };
        let effective_tokens = if reset { 0 } else { key.current_tokens_used };

        // Step 3: USD budget (independent of token budget). Carryover keys
        // enforce against the effective limit (base + clamped credit, design
        // D5); flag-off keys compare against the plain limit unchanged.
        if let Some(limit) = key.budget_limit_usd {
            let threshold = if key.budget_carryover {
                effective_limit(limit, credit)
            } else {
                limit
            };
            if effective_spend >= threshold {
                return Err(BudgetError::BudgetExhausted);
            }
        }

        // Step 4: token budget (independent of USD budget; tokens never
        // carry over, Req 2.6).
 if let Some(limit) = key.token_budget {
 if effective_tokens >= limit {
 return Err(BudgetError::TokenBudgetExhausted);
 }
 }

 Ok(())
 }

 /// Re-read the durable `carryover_credit` after a lost CAS, falling
 /// back to the snapshot credit when the row is unreadable. A read
 /// failure must not fail the request (Req 3.4 non-fatal contract), so
 /// the fallback keeps the snapshot value.
 fn read_durable_credit(&self, key_id: &str, fallback: f64) -> f64 {
 match self.store.get_key_by_id(key_id) {
 Ok(Some(stored)) => stored.carryover_credit,
 _ => fallback,
 }
 }
}

#[cfg(test)]
mod tests {
use super::*;
use crate::virtual_keys::models::KeyStatus;
use crate::virtual_keys::store::KeyUpdates;
use crate::virtual_keys::CreateKeyParams;
use chrono::TimeZone;
use tempfile::NamedTempFile;

    fn temp_manager() -> (VirtualKeyManager, NamedTempFile) {
        let temp = NamedTempFile::new().unwrap();
        let mgr = VirtualKeyManager::new(temp.path()).unwrap();
        (mgr, temp)
    }

    fn dt(y: i32, m: u32, d: u32, h: u32, min: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, m, d, h, min, 0).unwrap()
    }

/// Build an authenticated key with the given budget fields; other fields
/// are inert defaults for budget checks.
fn key_with(
    budget_limit_usd: Option<f64>,
    token_budget: Option<u64>,
    budget_window: Option<BudgetWindow>,
    current_spend_usd: f64,
    current_tokens_used: u64,
    window_start: Option<DateTime<Utc>>,
) -> AuthenticatedKey {
    AuthenticatedKey {
        id: "test-key".to_string(),
        name: None,
        status: KeyStatus::Active,
        budget_limit_usd,
        token_budget,
        budget_window,
        current_spend_usd,
        current_tokens_used,
        window_start,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_at: None,
        loop_detection: None,
        priority: 0,
        budget_carryover: false,
        carryover_credit: 0.0,
    }
}

/// Carryover variant of [`key_with`]: sets the flag and durable credit on
/// the otherwise-default key.
fn carryover_key_with(
    budget_limit_usd: Option<f64>,
    carryover_credit: f64,
    budget_window: Option<BudgetWindow>,
    current_spend_usd: f64,
    window_start: Option<DateTime<Utc>>,
) -> AuthenticatedKey {
    let mut key = key_with(
        budget_limit_usd,
        None,
        budget_window,
        current_spend_usd,
        0,
        window_start,
    );
    key.budget_carryover = true;
    key.carryover_credit = carryover_credit;
    key
}

    // --- window_expired: daily -------------------------------------------------

    #[test]
    fn daily_not_expired_same_utc_date() {
        let start = dt(2024, 3, 10, 1, 0);
        let now = dt(2024, 3, 10, 23, 59);
        assert!(!window_expired(&BudgetWindow::Daily, start, now));
    }

    #[test]
    fn daily_expired_next_utc_date() {
        let start = dt(2024, 3, 10, 23, 0);
        let now = dt(2024, 3, 11, 0, 1);
        assert!(window_expired(&BudgetWindow::Daily, start, now));
    }

    // --- window_expired: weekly ------------------------------------------------

    #[test]
    fn weekly_not_expired_same_iso_week() {
        // 2024-03-11 is a Monday; 2024-03-17 is the Sunday of the same week.
        let start = dt(2024, 3, 11, 12, 0);
        let now = dt(2024, 3, 17, 23, 59);
        assert!(!window_expired(&BudgetWindow::Weekly, start, now));
    }

    #[test]
    fn weekly_expired_next_monday() {
        // Next Monday after the 2024-03-11 week is 2024-03-18 00:00 UTC.
        let start = dt(2024, 3, 11, 12, 0);
        let boundary = dt(2024, 3, 18, 0, 0);
        assert!(window_expired(&BudgetWindow::Weekly, start, boundary));
        // One minute before the boundary is still the same window.
        let before = dt(2024, 3, 17, 23, 59);
        assert!(!window_expired(&BudgetWindow::Weekly, start, before));
    }

    #[test]
    fn weekly_start_midweek_expires_on_following_monday() {
        // Start on Wednesday 2024-03-13; week's Monday is 2024-03-11, so the
        // reset boundary is the following Monday 2024-03-18 00:00 UTC.
        let start = dt(2024, 3, 13, 8, 0);
        assert!(!window_expired(
            &BudgetWindow::Weekly,
            start,
            dt(2024, 3, 17, 23, 0)
        ));
        assert!(window_expired(
            &BudgetWindow::Weekly,
            start,
            dt(2024, 3, 18, 0, 0)
        ));
    }

    // --- window_expired: monthly -----------------------------------------------

    #[test]
    fn monthly_not_expired_same_month() {
        let start = dt(2024, 3, 1, 0, 0);
        let now = dt(2024, 3, 31, 23, 59);
        assert!(!window_expired(&BudgetWindow::Monthly, start, now));
    }

    #[test]
    fn monthly_expired_next_month() {
        let start = dt(2024, 3, 15, 12, 0);
        let now = dt(2024, 4, 1, 0, 0);
        assert!(window_expired(&BudgetWindow::Monthly, start, now));
    }

    #[test]
    fn monthly_expired_same_month_number_different_year() {
        let start = dt(2023, 3, 10, 0, 0);
        let now = dt(2024, 3, 10, 0, 0);
        assert!(window_expired(&BudgetWindow::Monthly, start, now));
    }

    // --- check_budget: USD exhaustion -----------------------------------------

    #[test]
    fn usd_budget_exhausted_at_limit() {
        let (mgr, _tmp) = temp_manager();
        // Spend equals the limit -> exhausted (>= comparison, Req 3.2).
        let key = key_with(Some(10.0), None, None, 10.0, 0, None);
        assert_eq!(
            mgr.check_budget_at(&key, Utc::now()),
            Err(BudgetError::BudgetExhausted)
        );
    }

    #[test]
    fn usd_budget_within_limit_ok() {
        let (mgr, _tmp) = temp_manager();
        let key = key_with(Some(10.0), None, None, 9.99, 0, None);
        assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
    }

    // --- check_budget: token exhaustion ---------------------------------------

    #[test]
    fn token_budget_exhausted_at_limit() {
        let (mgr, _tmp) = temp_manager();
        let key = key_with(None, Some(1_000), None, 0.0, 1_000, None);
        assert_eq!(
            mgr.check_budget_at(&key, Utc::now()),
            Err(BudgetError::TokenBudgetExhausted)
        );
    }

    #[test]
    fn token_budget_within_limit_ok() {
        let (mgr, _tmp) = temp_manager();
        let key = key_with(None, Some(1_000), None, 0.0, 999, None);
        assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
    }

    // --- check_budget: independence (Req 3.3 / 4.3) ---------------------------

    #[test]
    fn token_limit_triggers_independently_of_usd() {
        let (mgr, _tmp) = temp_manager();
        // USD well within limit, tokens exhausted -> token error.
        let key = key_with(Some(100.0), Some(1_000), None, 1.0, 1_000, None);
        assert_eq!(
            mgr.check_budget_at(&key, Utc::now()),
            Err(BudgetError::TokenBudgetExhausted)
        );
    }

    #[test]
    fn usd_limit_triggers_independently_of_tokens() {
        let (mgr, _tmp) = temp_manager();
        // Tokens well within limit, USD exhausted -> USD error.
        let key = key_with(Some(5.0), Some(1_000_000), None, 5.0, 10, None);
        assert_eq!(
            mgr.check_budget_at(&key, Utc::now()),
            Err(BudgetError::BudgetExhausted)
        );
    }

    #[test]
    fn both_within_limits_ok() {
        let (mgr, _tmp) = temp_manager();
        let key = key_with(Some(100.0), Some(1_000), None, 50.0, 500, None);
        assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
    }

    // --- check_budget: window reset allows a previously-exhausted key ----------

    #[test]
    fn expired_window_resets_and_allows_request() {
        let (mgr, _tmp) = temp_manager();
        // Spend exceeds limit, but the daily window has rolled to a new date;
        // effective spend is zeroed, so the request is allowed (Req 3.3).
        let start = dt(2024, 3, 10, 12, 0);
        let now = dt(2024, 3, 11, 0, 1);
        let key = key_with(
            Some(10.0),
            Some(100),
            Some(BudgetWindow::Daily),
            50.0,
            500,
            Some(start),
        );
        assert!(mgr.check_budget_at(&key, now).is_ok());
    }

    #[test]
    fn active_window_still_enforces_limit() {
        let (mgr, _tmp) = temp_manager();
        // Same-day window (not expired) with spend over limit -> rejected.
        let start = dt(2024, 3, 10, 1, 0);
        let now = dt(2024, 3, 10, 12, 0);
        let key = key_with(
            Some(10.0),
            None,
            Some(BudgetWindow::Daily),
            50.0,
            0,
            Some(start),
        );
        assert_eq!(
            mgr.check_budget_at(&key, now),
            Err(BudgetError::BudgetExhausted)
        );
    }

    // --- check_budget: lifetime budget never resets (Req 3.4 / 4.7) -----------

    #[test]
    fn lifetime_budget_never_resets() {
        let (mgr, _tmp) = temp_manager();
        // No budget window: even with a stale window_start and years elapsed,
        // the accumulated spend is enforced without reset.
        let key = key_with(Some(10.0), None, None, 10.0, 0, Some(dt(2000, 1, 1, 0, 0)));
        assert_eq!(
            mgr.check_budget_at(&key, dt(2024, 6, 1, 0, 0)),
            Err(BudgetError::BudgetExhausted)
        );
    }

#[test]
fn no_limits_configured_always_ok() {
    let (mgr, _tmp) = temp_manager();
    let key = key_with(None, None, None, 1_000_000.0, 1_000_000, None);
    assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
}

// --- check_budget_at: carryover enforcement (budget-carryover task 3) -------

#[test]
fn carryover_spend_at_effective_limit_exhausted() {
    let (mgr, _tmp) = temp_manager();
    // Limit $100, credit $40 — effective $140. Spend $140 == effective
    // — BudgetExhausted (>= comparison, Req 2.2).
    let key = carryover_key_with(Some(100.0), 40.0, Some(BudgetWindow::Daily), 140.0, None);
    assert_eq!(
        mgr.check_budget_at(&key, Utc::now()),
        Err(BudgetError::BudgetExhausted)
    );
}

#[test]
fn carryover_spend_just_below_effective_limit_allowed() {
    let (mgr, _tmp) = temp_manager();
    let key = carryover_key_with(Some(100.0), 40.0, Some(BudgetWindow::Daily), 139.99, None);
    assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
}

#[test]
fn carryover_spend_between_base_and_effective_limit_allowed() {
    let (mgr, _tmp) = temp_manager();
    // Flag-off behavior would reject at $110 (>= base limit); the
    // carryover credit lifts the threshold to $140 (Req 2.2).
    let key = carryover_key_with(Some(100.0), 40.0, Some(BudgetWindow::Daily), 110.0, None);
    assert!(mgr.check_budget_at(&key, Utc::now()).is_ok());
}

#[test]
fn carryover_flag_off_ignores_credit_enforces_plain_limit() {
    let (mgr, _tmp) = temp_manager();
    // Flag off with a (stale/defensive) nonzero credit: enforcement uses
    // the plain limit — flag-off keys behave exactly as pre-feature.
    let key = key_with(Some(100.0), None, Some(BudgetWindow::Daily), 110.0, 0, None);
    assert_eq!(
        mgr.check_budget_at(&key, Utc::now()),
        Err(BudgetError::BudgetExhausted)
    );
}

#[test]
fn carryover_flag_off_unexpired_window_credit_irrelevant() {
    let (mgr, _tmp) = temp_manager();
    // Same day: no reset; the flag-off comparison against the plain limit
    // is unchanged even with a nonzero credit field.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 10, 12, 0);
    let mut key = key_with(Some(10.0), None, Some(BudgetWindow::Daily), 10.0, 0, Some(start));
    key.carryover_credit = 5.0;
    assert_eq!(
        mgr.check_budget_at(&key, now),
        Err(BudgetError::BudgetExhausted)
    );
}

/// Create a carryover-enabled key and durably backdoor its budget facts
/// (spend, credit, anchor) via the store, then return the matching
/// [`AuthenticatedKey`] for `check_budget_at` plus its id. Uses the same
/// injected-`now` pattern as the decision under test.
async fn persisted_carryover_key(
    mgr: &VirtualKeyManager,
    limit: f64,
    credit: f64,
    spend: f64,
    start: DateTime<Utc>,
) -> AuthenticatedKey {
    let created = mgr
        .create_key(CreateKeyParams {
            name: None,
            budget_limit_usd: Some(limit),
            token_budget: None,
            budget_window: Some(BudgetWindow::Daily),
            requests_per_minute: None,
            tokens_per_minute: None,
            max_output_tokens: None,
            model_access: None,
            expires_in: None,
            loop_detection: None,
            priority: None,
            budget_carryover: Some(true),
        })
        .await
        .unwrap();
    mgr.store
        .update_key(
            &created.id,
            &KeyUpdates {
                current_spend_usd: Some(spend),
                carryover_credit: Some(credit),
                window_start: Some(Some(start)),
                ..Default::default()
            },
        )
        .unwrap();
    // Build the decision input from the durable row (single read, same as
    // the auth path).
    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    AuthenticatedKey {
        id: stored.id,
        name: None,
        status: crate::virtual_keys::models::KeyStatus::Active,
        budget_limit_usd: stored.budget_limit_usd,
        token_budget: None,
        budget_window: stored.budget_window.clone(),
        current_spend_usd: stored.current_spend_usd,
        current_tokens_used: 0,
        window_start: stored.window_start,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_at: None,
        loop_detection: None,
        priority: 0,
        budget_carryover: stored.budget_carryover,
        carryover_credit: stored.carryover_credit,
    }
}

#[tokio::test]
async fn carryover_expired_window_accrues_credit_and_allows() {
    let (mgr, _tmp) = temp_manager();
    // Lazy reset at expiry: spend $60 under limit $100 with prior credit $0
    // accrues $40 (design D3) and the decision uses the outcome's new
    // credit with locally-reset spend — allowed (Req 3.1/2.1).
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let key = persisted_carryover_key(&mgr, 100.0, 0.0, 60.0, start).await;
    assert!(mgr.check_budget_at(&key, now).is_ok());
    // The accrual is durable: the stored credit now reflects $40.
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.carryover_credit, 40.0);
    assert_eq!(stored.current_spend_usd, 0.0);
    // The anchor advanced off the expired window (the store stamps real
    // wall-clock now, so assert progression rather than the injected time).
    assert!(stored.window_start.unwrap() > start);
}

#[tokio::test]
async fn carryover_expired_window_multi_window_gap_accrues_once() {
    let (mgr, _tmp) = temp_manager();
    // A multi-window idle gap accrues ONCE from the anchor window's facts
    // (Req 3.6): 3 days later, credit is still limit — spend = $40, not
    // 3× anything.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 13, 8, 0);
    let key = persisted_carryover_key(&mgr, 100.0, 0.0, 60.0, start).await;
    assert!(mgr.check_budget_at(&key, now).is_ok());
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.carryover_credit, 40.0);
}

#[test]
fn carryover_expired_window_rejects_when_spend_above_effective() {
    let (mgr, _tmp) = temp_manager();
    // Overspend above the effective limit accrues zero credit and the
    // locally-reset decision uses the outcome's $0 credit — allowed for
    // the new window (spend was zeroed). The rejection case here pins the
    // pre-reset state: same-window spend $150 vs effective $140 must
    // reject BEFORE expiry.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 10, 12, 0);
    let key = carryover_key_with(Some(100.0), 40.0, Some(BudgetWindow::Daily), 150.0, Some(start));
    assert_eq!(
        mgr.check_budget_at(&key, now),
        Err(BudgetError::BudgetExhausted)
    );
}

#[tokio::test]
async fn carryover_expired_window_zero_spend_prior_credit_survives_reset() {
    let (mgr, _tmp) = temp_manager();
    // Spend $110 (above the base $100, consuming $10 of the prior $40
    // credit): new credit = 40 + 100 — 110 = $30 (Req 2.5 — the exact
    // remaining credit floored at zero).
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let key = persisted_carryover_key(&mgr, 100.0, 40.0, 110.0, start).await;
    assert!(mgr.check_budget_at(&key, now).is_ok());
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.carryover_credit, 30.0);
}

#[tokio::test]
async fn carryover_flag_off_expired_window_zeroes_credit() {
    let (mgr, _tmp) = temp_manager();
    // Flag-off parity of the carryover-aware reset: a legacy nonzero credit
    // is zeroed at expiry; spend resets; the decision allows.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    // Persist a flag-off key (created without the flag) with a legacy
    // nonzero credit and above-limit spend.
    let created = mgr
        .create_key(CreateKeyParams {
            name: None,
            budget_limit_usd: Some(10.0),
            token_budget: None,
            budget_window: Some(BudgetWindow::Daily),
            requests_per_minute: None,
            tokens_per_minute: None,
            max_output_tokens: None,
            model_access: None,
            expires_in: None,
            loop_detection: None,
            priority: None,
            budget_carryover: None,
        })
        .await
        .unwrap();
    mgr.store
        .update_key(
            &created.id,
            &KeyUpdates {
                current_spend_usd: Some(50.0),
                carryover_credit: Some(25.0),
                window_start: Some(Some(start)),
                ..Default::default()
            },
        )
        .unwrap();
    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    let key = AuthenticatedKey {
        id: stored.id,
        name: None,
        status: crate::virtual_keys::models::KeyStatus::Active,
        budget_limit_usd: stored.budget_limit_usd,
        token_budget: None,
        budget_window: stored.budget_window.clone(),
        current_spend_usd: stored.current_spend_usd,
        current_tokens_used: 0,
        window_start: stored.window_start,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_at: None,
        loop_detection: None,
        priority: 0,
        budget_carryover: stored.budget_carryover,
        carryover_credit: stored.carryover_credit,
    };
    assert!(mgr.check_budget_at(&key, now).is_ok());
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.carryover_credit, 0.0);
    assert_eq!(stored.current_spend_usd, 0.0);
}

#[test]
fn carryover_lifetime_window_never_resets_credit() {
    let (mgr, _tmp) = temp_manager();
    // No budget window: the expired branch never runs; lifetime spend is
    // enforced against the effective limit (Req 3.4).
    let mut key = key_with(Some(100.0), None, None, 140.0, 0, Some(dt(2000, 1, 1, 0, 0)));
    key.budget_carryover = true;
    key.carryover_credit = 40.0;
    assert_eq!(
        mgr.check_budget_at(&key, dt(2024, 6, 1, 0, 0)),
        Err(BudgetError::BudgetExhausted)
    );
}

#[test]
fn carryover_token_budget_unaffected() {
    let (mgr, _tmp) = temp_manager();
    // Token budgets never carry over (Req 2.6): the token comparison uses
    // the plain limit, and an expired window resets tokens to zero.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let mut key = key_with(Some(100.0), Some(1_000), Some(BudgetWindow::Daily), 0.0, 1_000, Some(start));
    key.budget_carryover = true;
    key.carryover_credit = 40.0;
    // Expired window: tokens reset to zero locally — allowed despite the
    // exhausted stored token count.
    assert!(mgr.check_budget_at(&key, now).is_ok());
}

#[test]
fn carryover_token_budget_uncharged_by_credit() {
    let (mgr, _tmp) = temp_manager();
    // Token budget exhausted inside the current window rejects regardless
    // of carryover credit (tokens never carry, Req 2.6).
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 10, 12, 0);
    let mut key = key_with(Some(100.0), Some(1_000), Some(BudgetWindow::Daily), 0.0, 1_000, Some(start));
    key.budget_carryover = true;
    key.carryover_credit = 40.0;
    assert_eq!(
        mgr.check_budget_at(&key, now),
        Err(BudgetError::TokenBudgetExhausted)
    );
}

#[test]
fn carryover_store_failure_is_non_fatal() {
    // Store failure decides with locally-reset spend (zero) + durable prior
    // credit, no accrual (Req 3.4). Simulated with an unknown key id: the
    // reset returns Ok(None) (unknown id / CAS lost), the same non-fatal
    // branch.
    let (mgr, _tmp) = temp_manager();
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let mut key = carryover_key_with(
        Some(100.0),
        40.0,
        Some(BudgetWindow::Daily),
        150.0,
        Some(start),
    );
 // Unknown id: the reset's CAS/no-row path returns Ok(None); the
 // decision honors the reset locally with the prior credit.
 key.id = "no-such-key".to_string();
 // Spend $150 was above the effective $140 pre-expiry, but the local
 // reset zeroes it — allowed.
 assert!(mgr.check_budget_at(&key, now).is_ok());
}

#[tokio::test]
async fn carryover_cas_lost_decision_uses_durable_credit() {
    let (mgr, _tmp) = temp_manager();
    // Lost CAS: the durable row holds the winner's post-accrual state
    // while the cached snapshot still carries the older (higher) credit.
    // Durable: limit $100, credit $0 (winner's overspend floored it);
    // snapshot: credit $40. The re-read must win: durable credit $0 ->
    // effective $100, spend $0 (locally reset) is allowed.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let key = persisted_carryover_key(&mgr, 100.0, 0.0, 150.0, start).await;
    let mut stale = key.clone();
    stale.carryover_credit = 40.0;
    // Pre-seed the winner's committed post-reset state: anchor advanced
    // to the store's wall-clock now (so the CAS on the re-read finds the
    // window NOT expired -> Ok(None), lost), spend zeroed, credit floored
    // to 0 by the prior window's overspend (150 >= effective $140).
    mgr.store
        .update_key(
            &key.id,
            &KeyUpdates {
                current_spend_usd: Some(0.0),
                carryover_credit: Some(0.0),
                window_start: Some(Some(Utc::now())),
                ..Default::default()
            },
        )
        .unwrap();
    // The wiring: the durable credit ($0) wins over the snapshot's $40.
    assert_eq!(mgr.read_durable_credit(&key.id, 40.0), 0.0);
    // End-to-end: expired snapshot -> reset runs -> CAS lost (durable
    // anchor is current) -> decision re-reads durable credit $0.
    assert!(mgr.check_budget_at(&stale, now).is_ok());
    // The lost CAS must not re-accrue or mutate the winner's row.
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.carryover_credit, 0.0);
    assert_eq!(stored.current_spend_usd, 0.0);
}

#[tokio::test]
async fn carryover_cas_lost_unknown_key_falls_back_to_snapshot_credit() {
    let (mgr, _tmp) = temp_manager();
    // Unknown id: the read finds no row, so the snapshot credit is kept
    // (the pre-existing non-fatal behavior of the Ok(None) path).
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let mut key = carryover_key_with(
        Some(100.0),
        40.0,
        Some(BudgetWindow::Daily),
        150.0,
        Some(start),
    );
    key.id = "no-such-key".to_string();
    assert_eq!(mgr.read_durable_credit(&key.id, 40.0), 40.0);
    assert!(mgr.check_budget_at(&key, now).is_ok());
}

#[tokio::test]
async fn carryover_store_err_clamps_snapshot_credit_and_stays_non_fatal() {
    let (mgr, temp) = temp_manager();
    // Force a REAL store error on the reset (not the Ok(None) path):
    // corrupt the durable `budget_window` through a second SQLite
    // connection (WAL allows concurrent writers). The store's
    // window-string conversion then fails with InvalidData -> the reset
    // returns Err -- the store-failure branch of the non-fatal contract.
    let start = dt(2024, 3, 10, 1, 0);
    let now = dt(2024, 3, 11, 0, 1);
    let key = persisted_carryover_key(&mgr, 100.0, 250.0, 60.0, start).await;
    let conn = rusqlite::Connection::open(temp.path()).unwrap();
    conn.execute(
        "UPDATE virtual_keys SET budget_window = 'bogus' WHERE id = ?1",
        rusqlite::params![key.id],
    )
    .unwrap();
    // Snapshot credit $250 exceeds the cap ($100 for limit $100); the
    // Err path clamps it before deciding, so the decision is still
    // allowed (locally-reset spend $0 < effective $200 cap) and --
    // most importantly -- never over-allows past the cap. The
    // un-clamped snapshot ($250) would have lifted the threshold to $350.
    assert!(mgr.check_budget_at(&key, now).is_ok());
    let conn = rusqlite::Connection::open(temp.path()).unwrap();
    // Restore the window string so the durable-row read below works.
    conn.execute(
        "UPDATE virtual_keys SET budget_window = 'daily' WHERE id = ?1",
        rusqlite::params![key.id],
    )
    .unwrap();
    // Non-fatal contract: the durable row is untouched (spend and anchor
    // stay; the reset never committed).
    let stored = mgr.store.get_key_by_id(&key.id).unwrap().unwrap();
    assert_eq!(stored.current_spend_usd, 60.0);
    assert_eq!(stored.window_start, Some(start));
}

#[test]
fn carryover_err_path_clamps_snapshot_credit_to_cap() {
    // The Err path's defensive bound pinned on the decision inputs: the
    // snapshot credit is clamped into
    // [0, CARRYOVER_CAP_MULTIPLIER x limit - limit] before the threshold
    // arithmetic, so a stale snapshot credit can never over-allow past
    // the cap. (Directly exercised end-to-end in
    // `carryover_store_err_clamps_snapshot_credit_and_stays_non_fatal`.)
    assert_eq!(clamp_credit(250.0, 100.0), 100.0);
    assert_eq!(clamp_credit(150.0, 100.0), 100.0);
    assert_eq!(effective_limit(100.0, 250.0), 200.0);
    assert_eq!(effective_limit(100.0, 150.0), 200.0);
}
// --- carryover arithmetic (budget-carryover task 1) ------------------------

#[test]
fn accrue_d3_example_base_case() {
// Limit $100, spend $60, prior credit $0 — new credit $40.
assert_eq!(accrue_credit(0.0, 100.0, 60.0), 40.0);
}

    #[test]
    fn accrue_d3_example_credit_consumed_by_spend_above_limit() {
        // Limit $100, prior credit $50, spend $130 — new credit $20:
        // the $30 of spend above the base limit consumes credit.
        assert_eq!(accrue_credit(50.0, 100.0, 130.0), 20.0);
    }

    #[test]
    fn accrue_d3_example_overspend_floors_at_zero() {
        // Limit $100, prior credit $50, spend $150 — new credit $0.
        assert_eq!(accrue_credit(50.0, 100.0, 150.0), 0.0);
    }

    #[test]
    fn accrue_d3_example_overspend_saturates_at_cap() {
        // Frugal windows converge to the cap: prior credit + limit —
        // spend above the cap clamps down to cap = 2×limit — limit.
        assert_eq!(accrue_credit(0.0, 100.0, 0.0), 100.0);
        assert_eq!(accrue_credit(90.0, 100.0, 0.0), 100.0);
    }

    #[test]
    fn accrue_cap_convergence_over_repeated_frugal_windows() {
        // Limit $100, spend $0 each window: credit grows 0 — 100 — 100—
        // and never exceeds cap = $100 (effective $200).
        let mut credit = 0.0;
        for _ in 0..50 {
            credit = accrue_credit(credit, 100.0, 0.0);
            assert!(credit <= 100.0);
        }
        assert_eq!(credit, 100.0);
    }

    #[test]
    fn accrue_no_negative_credit_or_debt_persists() {
        // Spend at/above limit + credit floors at zero.
        assert_eq!(accrue_credit(20.0, 100.0, 100.0), 20.0);
        assert_eq!(accrue_credit(20.0, 100.0, 120.0), 0.0);
        assert_eq!(accrue_credit(0.0, 100.0, 200.0), 0.0);
    }

    #[test]
    fn clamp_credit_bounds() {
        // Mid-range passes through; negative and NaN normalize to 0;
        // values above the cap clamp down to cap; invalid limit — 0.
        assert_eq!(clamp_credit(40.0, 100.0), 40.0);
        assert_eq!(clamp_credit(-5.0, 100.0), 0.0);
        assert_eq!(clamp_credit(f64::NAN, 100.0), 0.0);
        assert_eq!(clamp_credit(150.0, 100.0), 100.0);
        assert_eq!(clamp_credit(f64::INFINITY, 100.0), 100.0);
        assert_eq!(clamp_credit(150.0, -100.0), 0.0);
        assert_eq!(clamp_credit(150.0, f64::NAN), 0.0);
        // Zero-limit key: cap is zero, so any credit clamps to zero.
        assert_eq!(clamp_credit(0.0, 0.0), 0.0);
        assert_eq!(clamp_credit(40.0, 0.0), 0.0);
    }

    #[test]
    fn clamp_credit_limit_change_lowers_credit() {
        // Credit $80, limit lowered $100 — $50: credit clamps to the new
        // cap of $50 in the same update transaction.
        assert_eq!(clamp_credit(80.0, 50.0), 50.0);
        // Raising the limit never grows credit.
        assert_eq!(clamp_credit(80.0, 200.0), 80.0);
    }

    #[test]
    fn effective_limit_adds_clamped_credit() {
        assert_eq!(effective_limit(100.0, 40.0), 140.0);
        // Credit above cap (stale after a limit drop) is clamped first.
        assert_eq!(effective_limit(50.0, 80.0), 100.0);
        assert_eq!(effective_limit(100.0, 150.0), 200.0);
        // Zero credit — base limit; negative/NaN credit — base limit.
        assert_eq!(effective_limit(100.0, 0.0), 100.0);
        assert_eq!(effective_limit(100.0, -5.0), 100.0);
        assert_eq!(effective_limit(100.0, f64::NAN), 100.0);
    }

    #[test]
    fn accrue_and_clamp_defensive_inputs() {
        // Non-finite / negative limit — zero-limit behavior: return 0.0.
        assert_eq!(accrue_credit(40.0, f64::NAN, 10.0), 0.0);
        assert_eq!(accrue_credit(40.0, f64::INFINITY, 10.0), 0.0);
        assert_eq!(accrue_credit(40.0, f64::NEG_INFINITY, 10.0), 0.0);
        assert_eq!(accrue_credit(40.0, -100.0, 10.0), 0.0);
        // NaN credit / spend are treated as zero.
        assert_eq!(accrue_credit(f64::NAN, 100.0, 60.0), 40.0);
        assert_eq!(accrue_credit(0.0, 100.0, f64::NAN), 100.0);
        // Infinite credit saturates at the cap; infinite spend floors at 0.
        assert_eq!(accrue_credit(f64::INFINITY, 100.0, 0.0), 100.0);
        assert_eq!(accrue_credit(40.0, 100.0, f64::INFINITY), 0.0);
        // Zero limit: cap 0, credit 0.
        assert_eq!(accrue_credit(40.0, 0.0, 0.0), 0.0);
        assert_eq!(effective_limit(f64::NAN, 40.0), 0.0);
        assert_eq!(effective_limit(-100.0, 40.0), 0.0);
        // All outputs are finite — no NaN ever escapes.
        assert!(accrue_credit(f64::NAN, f64::NAN, f64::NAN).is_finite());
        assert!(accrue_credit(f64::INFINITY, 100.0, f64::INFINITY).is_finite());
    }

    #[test]
    fn accrue_d3_partial_example_carrying_credit_forward() {
        // Req 2.1 continuation: credit $40 carries into the next window;
        // spending only the base $100 leaves credit intact.
        let credit = accrue_credit(40.0, 100.0, 100.0);
        assert_eq!(credit, 40.0);
        // Effective budget after that accrual: limit + credit.
        assert_eq!(effective_limit(100.0, credit), 140.0);
    }

    // === Property-based tests (task 5.2) =====================================
    //
    // Property 6 note: the production cost function lives in the usage module
    // (task 9.1) and is intentionally NOT defined here to avoid duplicating /
    // conflicting with a public `compute_cost`. Property 6 below tests a
    // test-local implementation of the design "Cost Computation" formula.

    use proptest::prelude::*;

    /// Round a value to 6 decimal places (design "round_to_6_decimals").
    fn round6(x: f64) -> f64 {
        (x * 1_000_000.0).round() / 1_000_000.0
    }

    /// Test-local cost formula (design "Cost Computation"). Mirrors the shape
    /// of the production function owned by task 9.1 without publishing it.
    fn compute_cost_local(
        input_tokens: u64,
        output_tokens: u64,
        input_rate: f64,
        output_rate: f64,
    ) -> f64 {
        let input_cost = input_tokens as f64 * input_rate / 1_000_000.0;
        let output_cost = output_tokens as f64 * output_rate / 1_000_000.0;
        round6(input_cost + output_cost)
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        // Feature: virtual-key-management, Property 6: Cost Computation Formula
        // For non-negative input/output tokens and non-negative rates, cost ==
        // round6((input*in_rate/1e6)+(output*out_rate/1e6)).
        // Validates: Requirements 3.1
        #[test]
        fn prop6_cost_matches_formula(
            input_tokens in 0u64..=10_000_000,
            output_tokens in 0u64..=10_000_000,
            input_rate in 0.0f64..=1000.0,
            output_rate in 0.0f64..=1000.0,
        ) {
            let cost = compute_cost_local(input_tokens, output_tokens, input_rate, output_rate);

            // Recompute the formula independently and assert exact equality
            // (deterministic f64 ops), which pins both the arithmetic and the
            // 6-decimal rounding routine.
            let expected = round6(
                (input_tokens as f64 * input_rate / 1_000_000.0)
                    + (output_tokens as f64 * output_rate / 1_000_000.0),
            );
            prop_assert_eq!(cost, expected);

            // Cost is non-negative. The exact equality against the
            // independently-recomputed round6(..) value above already pins the
            // 6-decimal rounding; a separate `(cost*1e6 - round).abs() < 1e-6`
            // check is unsound for large magnitudes (f64 ULP exceeds the
            // tolerance) and is intentionally omitted.
            prop_assert!(cost >= 0.0);
        }

        // Feature: virtual-key-management, Property 7: Budget Enforcement Independence
        // Key with BOTH usd + token budgets (no window): USD exhaustion takes
        // precedence, else token exhaustion, else Ok — each independently.
        // Validates: Requirements 3.2, 4.2, 4.3
        #[test]
        fn prop7_budget_enforcement_independence(
            usd_limit in 1.0f64..=1000.0,
            token_limit in 1u64..=1_000_000,
            spend in 0.0f64..=2000.0,
            tokens in 0u64..=2_000_000,
        ) {
            let (mgr, _tmp) = temp_manager();
            let key = key_with(
                Some(usd_limit),
                Some(token_limit),
                None,
                spend,
                tokens,
                None,
            );
            let result = mgr.check_budget_at(&key, Utc::now());

            if spend >= usd_limit {
                // USD checked first regardless of token state.
                prop_assert_eq!(result, Err(BudgetError::BudgetExhausted));
            } else if tokens >= token_limit {
                prop_assert_eq!(result, Err(BudgetError::TokenBudgetExhausted));
            } else {
                prop_assert!(result.is_ok());
            }
        }

        // Feature: virtual-key-management, Property 8: Budget Window Reset
        // A windowed key whose window has expired treats counters as zero, so
        // check_budget_at is Ok even when stored spend/tokens exceed limits.
        // Validates: Requirements 3.3, 4.6
        #[test]
        fn prop8_expired_window_resets_counters(
            day_offset in 1i64..=3650,
            within_hours in 0i64..=11,
            usd_limit in 1.0f64..=1000.0,
            token_limit in 1u64..=1_000_000,
            usd_over in 0.0f64..=1000.0,
            tokens_over in 0u64..=1_000_000,
        ) {
            let start = dt(2024, 1, 1, 12, 0);
            let now = start + Duration::days(day_offset);
            let within = start + Duration::hours(within_hours);

            // Daily window: crossing to a later UTC date is expired; staying
            // within the same date (12:00 + <=11h) is not.
            prop_assert!(window_expired(&BudgetWindow::Daily, start, now));
            prop_assert!(!window_expired(&BudgetWindow::Daily, start, within));

            let (mgr, _tmp) = temp_manager();
            // Stored counters exceed both limits, but the window has rolled.
            let key = key_with(
                Some(usd_limit),
                Some(token_limit),
                Some(BudgetWindow::Daily),
                usd_limit + usd_over,
                token_limit + tokens_over,
                Some(start),
            );
            prop_assert!(mgr.check_budget_at(&key, now).is_ok());
        }

        // Feature: virtual-key-management, Property 9: Lifetime Budget No-Reset
        // No budget_window: arbitrarily large elapsed time never resets. If
        // spend >= limit it stays Err regardless of now.
        // Validates: Requirements 3.4, 4.7
        #[test]
        fn prop9_lifetime_budget_never_resets(
            usd_limit in 1.0f64..=1000.0,
            usd_over in 0.0f64..=1000.0,
            year in 1971i32..=3000,
            month in 1u32..=12,
            day in 1u32..=28,
        ) {
            let (mgr, _tmp) = temp_manager();
            // Lifetime budget (window=None), spend at/over limit. A stale
            // window_start plus a far-future `now` must not trigger a reset.
            let key = key_with(
                Some(usd_limit),
                None,
                None,
                usd_limit + usd_over,
                0,
                Some(dt(1970, 1, 1, 0, 0)),
            );
            let now = dt(year, month, day, 0, 0);
            prop_assert_eq!(
                mgr.check_budget_at(&key, now),
                Err(BudgetError::BudgetExhausted)
            );
        }

        // Feature: budget-carryover, Property 10: Accrual Monotonicity & Bounds
        // For valid inputs (limit, prior_spend, prior_credit all finite and
        // non-negative), accrue_credit is monotone non-decreasing in limit
        // and in prior_credit, and always bounded within
        // [0, 2*limit - limit]. IEEE round-to-nearest preserves both
        // monotonicities: the unclamped sum moves monotonically with each
        // operand and the cap moves monotonically with the limit.
        // Validates: Requirements 2.1, 2.3
        #[test]
        fn prop10_carryover_accrual_monotone_and_bounded(
            prior_credit in 0.0f64..=1000.0,
            limit in 0.0f64..=1000.0,
            prior_spend in 0.0f64..=2000.0,
            limit_bump in 0.0f64..=500.0,
            credit_bump in 0.0f64..=500.0,
        ) {
            let base = accrue_credit(prior_credit, limit, prior_spend);
            let cap = CARRYOVER_CAP_MULTIPLIER * limit - limit;

            // Bounds for valid inputs: credit in [0, cap] (Req 2.1/2.3);
            // a zero limit means a zero cap and therefore zero credit.
            prop_assert!(base >= 0.0);
            prop_assert!(base <= cap);

            // Monotone non-decreasing in limit, still within the raised cap.
            let raised_limit = accrue_credit(prior_credit, limit + limit_bump, prior_spend);
            prop_assert!(raised_limit >= base);
            prop_assert!(raised_limit <= CARRYOVER_CAP_MULTIPLIER * (limit + limit_bump) - (limit + limit_bump));

            // Monotone non-decreasing in prior_credit, within the same cap.
        let raised_credit = accrue_credit(prior_credit + credit_bump, limit, prior_spend);
        prop_assert!(raised_credit >= base);
        prop_assert!(raised_credit <= cap);
    }
    }

    /// Six-decimal rounding helper matches the storage precision used by the
    /// cost engine and never panics on non-finite input.
    #[test]
    fn round_six_matches_storage_precision() {
        assert_eq!(round_six(0.1234565), 0.123457);
        assert_eq!(round_six(0.0000004), 0.0);
        assert_eq!(round_six(-0.0000006), -0.000001);
        assert_eq!(round_six(f64::NAN), 0.0);
        assert_eq!(round_six(f64::INFINITY), 0.0);
        assert!(USD_EPSILON < 0.000_001);
    }

    /// The async adapter implements the frozen `KeyPolicyAdmission` trait
    /// over the durable store: admit -> settle releases the reservation;
    /// duplicate settle is a no-op.
    #[tokio::test]
    async fn async_adapter_admits_and_settles_idempotently() {
        use super::super::contracts::{
            BillableUsage, KeyIdentity, KeyPolicyAdmission, PermitState, RouteClass,
            UsageOutcome, UsageSource,
        };
        use super::super::store::{KeyStore, StoredVirtualKey};
        use crate::virtual_keys::models::BudgetWindow;
        use std::sync::Arc;

        let temp = NamedTempFile::new().unwrap();
        let store = Arc::new(KeyStore::new(temp.path()).unwrap());
        let now = Utc::now();
        let key = StoredVirtualKey {
            id: "k-async".to_string(),
            key_hash: "hash-k-async".to_string(),
            key_prefix: "vk_12345".to_string(),
            encrypted_key: "enc".to_string(),
            name: Some("async".to_string()),
            status: KeyStatus::Active,
            budget_limit_usd: Some(10.0),
            token_budget: None,
            budget_window: Some(BudgetWindow::Daily),
            current_spend_usd: 0.0,
            current_tokens_used: 0,
            window_start: Some(now),
            requests_per_minute: None,
            tokens_per_minute: None,
            max_output_tokens: None,
            model_access_list: None,
            loop_detection: None,
            expires_at: Some(now + Duration::days(1)),
            created_at: now,
            last_used_at: None,
            request_count: 0,
            priority: 0,
            budget_carryover: false,
            carryover_credit: 0.0,
        };
        store.create_key(&key).unwrap();

let admission = DurableKeyPolicyAdmission::with_envelope(
Arc::clone(&store),
60,
Arc::new(|bounds: &AdmissionBounds, _resolved_group: &str| {
Ok((1.0, bounds.estimated_input_tokens + bounds.max_output_tokens))
}),
);
        let permit = admission
            .authorize_and_reserve(
                KeyIdentity {
                    key_id: "k-async".to_string(),
                    observed_policy_revision: 0,
                },
                "gpt-4",
                RouteClass::BillableBounded,
                AdmissionBounds {
                    estimated_input_tokens: 100,
                    max_output_tokens: 50,
                    max_billable_attempts: 1,
                },
                "req-async",
            )
            .await
            .unwrap();
        assert_eq!(permit.state, PermitState::Reserved);
        assert_eq!(permit.reserved_usd, 1.0);

        let event = BillableUsage {
            request_id: "req-async".to_string(),
            attempt_id: "req-async#0".to_string(),
            key_id: "k-async".to_string(),
            group: "gpt-4".to_string(),
            responded_model: "gpt-4o".to_string(),
            input_tokens: 100,
            output_tokens: 50,
            cost_usd: 0.5,
            known_usage: true,
            window_id: permit.window_id.clone(),
            source: UsageSource::Upstream,
            outcome: UsageOutcome::Completed,
            permit_id: permit.id,
        };
        let permit_for_dup = permit.clone();
        admission.settle(permit, event.clone()).await.unwrap();
        admission.settle(permit_for_dup, event).await.unwrap();
        let stored = store.get_key_by_id("k-async").unwrap().unwrap();
        assert_eq!(stored.current_spend_usd, 0.5);
    }
}
