//! Frozen policy and accounting contracts for Virtual Key admission and
//! normalized usage settlement (spec `virtual-keys-enterprise-readiness`).
//!
//! These types are the narrow seam between the producers (credential
//! middleware, router, protocol adapters) and the admission/accounting
//! modules implemented by later tasks. Nothing here performs budget math,
//! touches SQLite, or is wired into a request path yet.
//!
//! # Stable identity
//!
//! * **Permit id** ([`AdmissionPermit::id`]) — opaque UUID v4 minted once by
//!   [`KeyPolicyAdmission::authorize_and_reserve`] and persisted with the
//!   reservation row. It is the join key between a reservation and its
//!   settlement.
//! * **Logical request id** — the gateway trace id (`X-Request-Id` when the
//!   client supplies one, otherwise a generated UUID v4; see
//!   `router::trace_id::generate_trace_id`). One per client request; the
//!   attempt ledger and every usage event derived from the request share it.
//! * **Attempt id** ([`BillableUsage::attempt_id`]) —
//!   `"{logical_request_id}#{n}"`, where `n` is the monotonic ordinal of
//!   billable upstream sends within the request, assigned when the send
//!   actually starts. Buffered replay and stream resumption re-read the
//!   persisted ordinal instead of allocating a new one, so replayed or
//!   resumed delivery can never mint a second billable identity for the
//!   same upstream work. The ordinal is durable, so the id survives
//!   restart.
//! * **Event id** ([`BillableUsage::event_id`]) — the settlement ledger's
//!   idempotency key. Retries of the same accounting call, duplicate
//!   completion notifications, and post-restart replays all collapse onto
//!   the same key.
//! * **Window id** ([`BudgetWindowId`]) — the durable budget-window anchor
//!   plus a generation counter that increments on every rollover and manual
//!   reset. In-flight usage is attributed to the window selected at
//!   admission; a settlement arriving after the window moved is attributed
//!   to the original window through an explicit transaction.
//!
//! # Settle / release ownership
//!
//! The component that holds the permit owns exactly one terminal
//! transition: [`KeyPolicyAdmission::settle`] when at least one billable
//! upstream attempt happened, [`KeyPolicyAdmission::release_unbilled`]
//! when none did. Both are idempotent — a duplicate call for the same
//! permit/event is a no-op, never a double charge. Dropping a permit
//! without calling either is not a release: the durable reservation stays
//! outstanding until its lease expires.
//!
//! # Restart behavior
//!
//! Reservations and events are durable rows; in-memory permit values are
//! request-scoped only. After a restart, the background sweeper recovers
//! reservations with expired leases from durable attempt/outcome state:
//! known usage settles exactly once, unobserved usage becomes an explicit
//! [`PermitState::Unknown`] liability. Known charges are never silently
//! discarded and an abandoned reservation never permanently blocks the key.
//!
//! # Unknown usage
//!
//! Missing upstream usage (abandoned stream, unparseable body, disconnect
//! before usage arrived) is recorded with
//! [`UsageSource::Unknown`]/`known_usage == false` and keeps its bounded
//! reservation until reconciliation or a conservative charge. Unknown spend
//! is observable as an unknown liability and is never presented as
//! confirmed zero.
//!
//! # Enforceable bounds and accuracy caveats
//!
//! [`RouteClass::BillableBounded`] routes admit a reservation envelope
//! built from [`AdmissionBounds`] (estimated input + enforced maximum
//! output at the highest eligible provider price × maximum billable
//! attempts). The envelope is a pre-dispatch upper bound, not an exact
//! charge: actual settlement uses provider-reported usage, overreported
//! usage is fully charged, and an upstream billing violation surfaces as an
//! exceeded bound. Routes classified [`RouteClass::BillableUnbounded`] have
//! opaque or unobservable upstream pricing (per-image, audio-duration,
//! opaque pass-through bodies): admission still checks status, expiry, RPM
//! and the durable balance, but no reservation envelope exists and **no
//! hard per-key budget is claimed** there — accounting happens after the
//! fact from whatever the upstream reports.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use axum::http::StatusCode;

/// Route classification driving admission and accounting behavior for every
/// route mounted inside the Virtual Key middleware.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteClass {
    /// Token-metered model work with a defensible reservation envelope.
    /// Admission reserves bounded capacity; usage settles per billable
    /// attempt with normalized tokens and cost.
    BillableBounded,
    /// Real upstream spend whose envelope is opaque or unobservable before
    /// dispatch (per-image or audio-duration pricing, opaque pass-through
    /// bodies). Admission still enforces status/expiry/RPM and rejects on an
    /// already-exhausted durable balance, but reserves nothing and no hard
    /// per-key budget is claimed.
    BillableUnbounded,
    /// Control and discovery routes: no permit, no reservation, no usage
    /// event. Authentication and model-visibility filtering still apply.
    NonBillable,
    /// Denied before dispatch for any authenticated virtual key — including
    /// `optional` enforcement mode with a presented key. No upstream call,
    /// no budget or rate debit. Non-key traffic keeps its existing mode
    /// behavior.
    DeniedForKeys,
}

impl RouteClass {
    /// Whether the route can produce billable upstream work.
    pub fn is_billable(self) -> bool {
        matches!(self, Self::BillableBounded | Self::BillableUnbounded)
    }

    /// Whether a reservation-based hard budget may be advertised for this
    /// route. Always false for unbounded/opaque upstream work.
    pub fn admits_hard_budget(self) -> bool {
        matches!(self, Self::BillableBounded)
    }
}

/// Reservation envelope requested at admission. The admission module turns
/// this into `reserved_usd`/`reserved_tokens`; it contains no prices and no
/// budget math.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdmissionBounds {
    /// Estimated input tokens for the request (prompt, tools, system).
    pub estimated_input_tokens: u64,
    /// Enforced maximum output tokens (operator per-key cap or provider
    /// ceiling) used as the output half of the envelope.
    pub max_output_tokens: u64,
    /// Maximum billable upstream attempts this admission may spawn
    /// (retries/failover included), bounding the worst-case charge.
    pub max_billable_attempts: u32,
}

/// Durable identity of the budget window a permit or event belongs to.
///
/// `anchor` is the window-start timestamp selected at admission;
/// `generation` increments on every rollover and manual reset so a late
/// settlement can detect that the live window moved without reattributing
/// the event.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetWindowId {
    /// Window-start anchor chosen at admission.
    pub anchor: DateTime<Utc>,
    /// Monotonic generation; bumped by rollover and manual reset.
    pub generation: u64,
}

/// Lifecycle state of an [`AdmissionPermit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermitState {
    /// Capacity is reserved and the request may dispatch.
    Reserved,
    /// Known usage settled exactly once; unused reservation released.
    Settled,
    /// Upstream usage was never observed. The bounded reservation is
    /// retained as an explicit liability until reconciliation or
    /// conservative charge; never presented as confirmed zero.
    Unknown,
    /// No billable upstream work happened; the reservation was returned
    /// without charging.
    Released,
}

impl PermitState {
    /// Whether this state is terminal (no further settlement expected).
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Settled | Self::Unknown | Self::Released)
    }
}

/// Request-scoped permit returned by a successful admission.
///
/// Carries no credential material. `id` is the durable join key between the
/// reservation and its settlement; `policy_revision` and `window_id` pin the
/// exact policy and window the admission decided against.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionPermit {
    /// Opaque UUID v4, minted once at admission and persisted with the
    /// reservation row.
    pub id: Uuid,
    /// Virtual key the reservation is charged to.
    pub key_id: String,
    /// Gateway trace id of the client request; shared with the attempt
    /// ledger and every derived usage event.
    pub logical_request_id: String,
    /// Durable policy revision verified inside the admission transaction.
    /// Mutations (edit/revoke/reset) increment it, so a decision made
    /// against an older revision is detectable.
    pub policy_revision: u64,
    /// Durable window anchor plus generation selected at admission.
    pub window_id: BudgetWindowId,
    /// Reserved cost ceiling in USD; always nonnegative. Zero for
    /// [`RouteClass::BillableUnbounded`] and [`RouteClass::NonBillable`].
    pub reserved_usd: f64,
    /// Reserved token ceiling. Zero where no token envelope applies.
    pub reserved_tokens: u64,
    /// Deadline after which an unsettled reservation is recoverable by the
    /// background sweeper.
    pub lease_expires_at: DateTime<Utc>,
    /// Current lifecycle state of the permit.
    pub state: PermitState,
}

/// Minimal key identity handed to admission.
///
/// Deliberately excludes cached constraints: `authorize_and_reserve` reads
/// authoritative durable state inside its transaction. `observed_policy_revision`
/// is the revision the caller saw when authenticating; when the durable
/// revision differs, admission fails closed instead of dispatching on a
/// stale cached policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyIdentity {
    /// Virtual key id (never the `vk_` secret or its hash).
    pub key_id: String,
    /// Policy revision observed by the caller's authentication snapshot.
    pub observed_policy_revision: u64,
}

/// Policy-level admission failure. Maps to the design's HTTP error table:
/// `Denied` → 403, budget/rate exhaustion → 429, `BoundsUnavailable` →
/// explicit configuration error before dispatch, `StoreUnavailable` → 503
/// fail-closed. Protocol-specific envelopes are applied by the caller.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyError {
    /// Policy denial: expired/revoked key, model not permitted, or
    /// fine-tuning denied for virtual keys. No budget or rate debit.
    #[error("virtual key policy denied: {reason}")]
    Denied { reason: String },

    /// Durable USD spend (plus outstanding reservations) reached the limit.
    #[error("USD budget exhausted")]
    BudgetExhausted,

    /// Durable token spend (plus outstanding reservations) reached the
    /// token budget.
    #[error("token budget exhausted")]
    TokenBudgetExhausted,

    /// Per-key RPM/TPM rejection; carries the computed retry hint.
    #[error("virtual key rate limit exceeded")]
    RateLimited { retry_after_seconds: Option<u64> },

    /// A budgeted route cannot offer bounded enforcement (no defensible
    /// upper bound for the adapter/provider combination). Surfaced before
    /// dispatch as an explicit configuration error.
    #[error("bounded admission unavailable for this route: {reason}")]
    BoundsUnavailable { reason: String },

    /// Admission state could not be read or written. Budgeted admission
    /// fails closed; never dispatches on cached balances.
    #[error("admission state unavailable: {0}")]
    StoreUnavailable(String),
}

impl PolicyError {
    /// HTTP status for this error per the design error-mapping table.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::Denied { .. } => StatusCode::FORBIDDEN,
            Self::BudgetExhausted | Self::TokenBudgetExhausted => StatusCode::TOO_MANY_REQUESTS,
            Self::RateLimited { .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::BoundsUnavailable { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::StoreUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    /// `Retry-After` seconds for rate-limit rejections, if computed.
    pub fn retry_after_seconds(&self) -> Option<u64> {
        match self {
            Self::RateLimited {
                retry_after_seconds,
            } => *retry_after_seconds,
            _ => None,
        }
    }
}

/// Where a usage event's numbers came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageSource {
    /// Provider-reported usage for a real upstream attempt.
    Upstream,
    /// Served from the semantic cache; attributed tokens/cost of the cached
    /// outcome, no new upstream charge.
    Cache,
    /// Gateway-derived estimate under the documented estimation policy.
    Estimate,
    /// Upstream usage missing (abandoned stream, unparseable body). The
    /// liability is retained, never assumed zero.
    Unknown,
}

/// Terminal accounting outcome of a billable attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UsageOutcome {
    /// Response delivered to the client.
    Completed,
    /// Client vanished after billable upstream work.
    Disconnected,
    /// Upstream failure after billable work; known usage may still be
    /// reported and settled.
    Failed,
    /// Adjusted by the background sweeper or operator reconciliation.
    Reconciled,
}

/// Normalized usage event: exactly one per billable upstream attempt or
/// cache outcome, independent of the response wire format.
///
/// Identity is stable across retries, buffered replay, stream resumption,
/// and restart: `request_id` is the logical request id, `attempt_id` is
/// `"{request_id}#{billable-attempt ordinal}"` (see module docs), and
/// [`Self::event_id`] is the settlement idempotency key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BillableUsage {
    /// Logical request id (gateway trace id) shared with the attempt ledger.
    pub request_id: String,
    /// `"{request_id}#{n}"` — durable billable-attempt identity.
    pub attempt_id: String,
    /// Virtual key charged for this event.
    pub key_id: String,
    /// Effective model group the attempt was authorized against.
    pub group: String,
    /// Provider model that actually answered (post-rewrite/fallback).
    pub responded_model: String,
    /// Normalized input (prompt) tokens.
    pub input_tokens: u64,
    /// Normalized output (completion) tokens.
    pub output_tokens: u64,
    /// Cost in USD, rounded to six decimals, matching router cost engine
    /// attribution (cache and reasoning adjustments included).
    pub cost_usd: f64,
    /// True only when the token counts are authoritative (provider-reported
    /// or cache-attributed); false for estimates and unknown usage.
    pub known_usage: bool,
    /// Window this event is attributed to (selected at admission).
    pub window_id: BudgetWindowId,
    /// Origin of the numbers.
    pub source: UsageSource,
    /// Terminal outcome of the attempt.
    pub outcome: UsageOutcome,
    /// Permit this event settles; join key to the reservation row.
    pub permit_id: Uuid,
}

impl BillableUsage {
    /// Stable idempotency key for the settlement ledger.
    ///
    /// Equal to `attempt_id`, which already encodes the logical request id
    /// plus the durable billable-attempt ordinal — so duplicate settlement
    /// calls, buffered replays, stream resumptions, and post-restart
    /// deliveries all collapse onto one key.
    pub fn event_id(&self) -> &str {
        &self.attempt_id
    }
}

/// Completion notification handed to [`KeyPolicyAdmission::settle`]: the
/// permit being closed plus the normalized event that closes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SettlementNotice {
    /// Permit whose reservation is being settled.
    pub permit: AdmissionPermit,
    /// Normalized usage for exactly one billable attempt.
    pub usage: BillableUsage,
}

/// Admission and settlement seam. Implemented by the durable budget/store
/// modules (task 2); invoked by the router and protocol adapters once they
/// are wired (later tasks). No method performs remote I/O while holding a
/// database transaction or a config/DashMap guard.
#[async_trait::async_trait]
pub trait KeyPolicyAdmission: Send + Sync {
    /// Authorize the effective model group and reserve bounded capacity.
    ///
    /// Called once per client request, after the effective group is
    /// resolved (aliases/defaults/rewrites applied) and before the first
    /// upstream send. On `Err`, nothing is reserved and no budget or
    /// rate-limit debit occurs.
    async fn authorize_and_reserve(
        &self,
        key_identity: KeyIdentity,
        resolved_group: &str,
        route_class: RouteClass,
        bounds: AdmissionBounds,
        request_id: &str,
    ) -> Result<AdmissionPermit, PolicyError>;

    /// Release a permit whose request produced no billable upstream work
    /// (post-permit validation failure, guardrail block, cancellation
    /// before the first send). Idempotent; transitions
    /// [`PermitState::Reserved`] → [`PermitState::Released`].
    async fn release_unbilled(&self, permit: AdmissionPermit) -> Result<(), PolicyError>;

    /// Settle exactly one billable attempt against its permit: charge known
    /// usage once (idempotent on [`BillableUsage::event_id`]), release the
    /// unused reservation, and update counters/history atomically. Unknown
    /// usage transitions the permit to [`PermitState::Unknown`] with the
    /// bounded liability retained.
    async fn settle(&self, permit: AdmissionPermit, event: BillableUsage) -> Result<(), PolicyError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Event identity is the attempt id: stable across duplicate settlement
    /// calls and serde roundtrips (restart safety).
    #[test]
    fn event_id_is_attempt_id_and_survives_serde() {
        let usage = BillableUsage {
            request_id: "req-1".to_string(),
            attempt_id: "req-1#0".to_string(),
            key_id: "key-1".to_string(),
            group: "gpt-4o".to_string(),
            responded_model: "gpt-4o-2024-08-06".to_string(),
            input_tokens: 10,
            output_tokens: 5,
            cost_usd: 0.000_123,
            known_usage: true,
            window_id: BudgetWindowId {
                anchor: Utc::now(),
                generation: 3,
            },
            source: UsageSource::Upstream,
            outcome: UsageOutcome::Completed,
            permit_id: Uuid::new_v4(),
        };
        assert_eq!(usage.event_id(), "req-1#0");

        let roundtripped: BillableUsage =
            serde_json::from_str(&serde_json::to_string(&usage).unwrap()).unwrap();
        assert_eq!(roundtripped, usage);
        assert_eq!(roundtripped.event_id(), usage.event_id());
    }

    /// Route classification helpers: unbounded work never claims a hard
    /// budget, non-billable and denied routes are not billable.
    #[test]
    fn route_class_budget_claims() {
        assert!(RouteClass::BillableBounded.is_billable());
        assert!(RouteClass::BillableBounded.admits_hard_budget());
        assert!(RouteClass::BillableUnbounded.is_billable());
        assert!(!RouteClass::BillableUnbounded.admits_hard_budget());
        assert!(!RouteClass::NonBillable.is_billable());
        assert!(!RouteClass::DeniedForKeys.is_billable());
        assert!(!RouteClass::DeniedForKeys.admits_hard_budget());
    }

    /// Policy errors map to the design's HTTP statuses.
    #[test]
    fn policy_error_status_mapping() {
        assert_eq!(
            PolicyError::Denied { reason: "model".into() }.status_code(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            PolicyError::BudgetExhausted.status_code(),
            StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            PolicyError::TokenBudgetExhausted.status_code(),
            StatusCode::TOO_MANY_REQUESTS
        );
        let limited = PolicyError::RateLimited {
            retry_after_seconds: Some(7),
        };
        assert_eq!(limited.status_code(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(limited.retry_after_seconds(), Some(7));
        assert_eq!(
            PolicyError::BoundsUnavailable { reason: "no bound".into() }.status_code(),
            StatusCode::INTERNAL_SERVER_ERROR
        );
        assert_eq!(
            PolicyError::StoreUnavailable("io".into()).status_code(),
            StatusCode::SERVICE_UNAVAILABLE
        );
    }

    /// Permit state terminality matches the settle/release ownership rules.
    #[test]
    fn permit_state_terminality() {
        assert!(!PermitState::Reserved.is_terminal());
        assert!(PermitState::Settled.is_terminal());
        assert!(PermitState::Unknown.is_terminal());
        assert!(PermitState::Released.is_terminal());
    }
}
