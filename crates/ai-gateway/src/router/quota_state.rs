//! In-memory per-provider quota state (quota-aware-routing, Task 2).
//!
//! Upstream rate-limit windows are recorded per provider name — tagged
//! with the shared parser's kind/resource ([`QuotaWindow`]) — and read
//! back through an immutable [`QuotaSnapshot`], mirroring the
//! `LatencyTracker` snapshot pattern used for provider selection.
//!
//! Concurrency contract:
//! - Storage is a sharded `DashMap<String, Arc<RwLock<ProviderQuotaState>>>`.
//! - Each per-entry `std::sync::RwLock` is held only for short synchronous
//! writes (`record_windows` / `record_parsed_windows`) and copies
//! (`snapshot`); no lock guard is ever
//!   held across an `.await`, and read paths never take a tokio lock.
//! - Record failures (e.g. a poisoned lock) log at `warn` and increment the
//!   `quota_state_record_failures_total` counter; they never panic.
//!
//! Upstream 429 cooldowns are not mirrored here: the metrics store's
//! `provider_cooldown_remaining_secs` stays the single authority and is
//! consulted at snapshot/query time.

use crate::metrics::Metrics;
use crate::oauth::usage_tracker::{
    QuotaResource, QuotaWindow, QuotaWindowFamily, QuotaWindowKind, RateLimitWindow,
};
use dashmap::DashMap;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Last applied quota observation for one provider.
#[derive(Debug, Clone, Default)]
struct ProviderQuotaState {
    /// Windows exactly as reported upstream, tagged with their parsed
    /// kind (short/weekly/anthropic_*) and resource (requests/tokens).
    windows: Vec<QuotaWindow>,
    /// Observation time supplied by the caller. Guards monotonic writes
    /// and drives the staleness horizon.
    observed_at: u64,
    /// Wall-clock time the store applied this update.
    updated_at: u64,
}

/// Remaining-quota headroom for one provider.
///
/// `fraction` is `min(remaining / limit)` across the provider's known,
/// unreset windows; percentage windows (`is_percentage`, limit ~= 100)
/// normalize through the same division. `0.0` means exhausted — either a
/// window reported `remaining == 0` or an active upstream cooldown forced
/// it. `resets_in_secs` is when the binding window (or cooldown) lifts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Headroom {
    /// Remaining quota as a fraction of the limit (0.0..=1.0).
    pub fraction: f32,
    /// Seconds until the binding window resets; `None` when unknown.
    pub resets_in_secs: Option<u64>,
}

/// Admin-facing per-window view: the stored [`QuotaWindow`] flattened
/// into serde-safe strings and numerics. `kind`/`resource` come straight
/// from the shared header parser (`"short"`, `"weekly"`,
/// `"anthropic_requests"`, ... / `"requests"`, `"tokens"`) so the admin
/// UI never has to re-derive window semantics from reset distances.
#[derive(Debug, Clone, Serialize)]
pub struct ProviderQuotaWindow {
    /// Parsed window kind, snake_case (e.g. `"short"`, `"weekly"`,
    /// `"anthropic_requests"`).
    pub kind: String,
    /// Whether the window counts `"requests"` or `"tokens"`.
    pub resource: String,
    /// Header grammar the window was parsed from, snake_case.
    pub family: String,
    /// Maximum allowed in this window, when reported.
    pub limit: Option<u64>,
    /// Remaining in this window, when reported.
    pub remaining: Option<u64>,
    /// Absolute reset time (Unix seconds), when reported.
    pub resets_at: Option<u64>,
    /// `true` when limit/remaining are percentages (0–100).
    pub is_percentage: bool,
}

impl From<&QuotaWindow> for ProviderQuotaWindow {
    fn from(parsed: &QuotaWindow) -> Self {
        Self {
            kind: quota_window_kind_name(parsed.kind).to_string(),
            resource: quota_resource_name(parsed.resource).to_string(),
            family: quota_window_family_name(parsed.family).to_string(),
            limit: parsed.window.limit,
            remaining: parsed.window.remaining,
            resets_at: parsed.window.resets_at,
            is_percentage: parsed.window.is_percentage,
        }
    }
}

/// Snake_case wire name for a parsed window kind (the admin payload
/// contract; keeps the view independent from the enum's derive).
pub(crate) fn quota_window_kind_name(kind: QuotaWindowKind) -> &'static str {
    match kind {
        QuotaWindowKind::Short => "short",
        QuotaWindowKind::Weekly => "weekly",
        QuotaWindowKind::Premium => "premium",
        QuotaWindowKind::AnthropicRequests => "anthropic_requests",
        QuotaWindowKind::AnthropicTokens => "anthropic_tokens",
        QuotaWindowKind::AnthropicInputTokens => "anthropic_input_tokens",
        QuotaWindowKind::AnthropicOutputTokens => "anthropic_output_tokens",
    }
}

/// Snake_case wire name for a window resource.
pub(crate) fn quota_resource_name(resource: QuotaResource) -> &'static str {
    match resource {
        QuotaResource::Requests => "requests",
        QuotaResource::Tokens => "tokens",
    }
}

/// Snake_case wire name for a header family.
pub(crate) fn quota_window_family_name(family: QuotaWindowFamily) -> &'static str {
    match family {
        QuotaWindowFamily::Standard => "standard",
        QuotaWindowFamily::Codex => "codex",
        QuotaWindowFamily::Premium => "premium",
        QuotaWindowFamily::Anthropic => "anthropic",
    }
}

/// Admin-facing per-provider quota view. serde-safe: provider name,
/// recorded windows, cooldown expiry, staleness, provenance and update
/// timestamps — never secrets or raw header values.
#[derive(Debug, Clone, Serialize)]
pub struct ProviderQuotaView {
    /// Provider name exactly as configured.
    pub provider: String,
    /// Last observed windows, each tagged with its parsed kind
    /// (short/weekly/...) and resource (requests/tokens).
    pub windows: Vec<ProviderQuotaWindow>,
    /// Cooldown expiry (Unix seconds) while an upstream cooldown is
    /// active, else `None`. Derived from the metrics cooldown store at
    /// read time — never stored in the quota store.
    pub exhausted_until: Option<u64>,
    /// `true` when the entry is older than the staleness horizon.
    pub stale: bool,
    /// Where this data came from; always `"upstream_headers"`.
    pub source: &'static str,
    /// Store-clock time of the last applied update (Unix seconds).
    pub updated_at_unix: u64,
    /// Caller-clock observation time of the last applied update (Unix seconds).
    pub observed_at_unix: u64,
}

/// Immutable snapshot of every provider's recorded quota windows.
#[derive(Debug, Clone)]
pub struct QuotaSnapshot {
    entries: HashMap<String, ProviderQuotaState>,
    metrics: Arc<Metrics>,
    staleness_secs: u64,
    now_unix: u64,
}

impl QuotaSnapshot {
    /// Headroom for `provider`, or `None` when unknown.
    ///
    /// `None` means: never recorded, older than the staleness horizon, or
    /// every recorded window has reset. An active upstream cooldown (the
    /// metrics cooldown store, consulted right here) short-circuits to
    /// `fraction: 0.0` with the cooldown deadline as `resets_in_secs`.
    pub fn headroom(&self, provider: &str) -> Option<Headroom> {
        // Cooldown is the metrics store's authority; never duplicated in
        // the quota store.
        if let Some(secs) = self.metrics.provider_cooldown_remaining_secs(provider) {
            return Some(Headroom {
                fraction: 0.0,
                resets_in_secs: Some(secs),
            });
        }

        let entry = self.entries.get(provider)?;
        if self.is_stale(entry) {
            return None;
        }

    let mut binding: Option<Headroom> = None;
    for parsed in &entry.windows {
        let window = &parsed.window;
            // A window whose reset time has passed is treated as reset:
            // it contributes no remaining signal and is excluded from the
            // min entirely (never clamps the provider to 0.0).
            if let Some(resets_at) = window.resets_at {
                if resets_at <= self.now_unix {
                    continue;
                }
            }
            // Partially populated windows carry no fraction signal.
            let (limit, remaining) = match (window.limit, window.remaining) {
                (Some(limit), Some(remaining)) if limit > 0 => (limit, remaining),
                _ => continue,
            };
            // Percentage windows (limit ~= 100) normalize identically —
            // remaining/limit, no special case.
            let fraction = remaining.min(limit) as f32 / limit as f32;
            let resets_in_secs = window.resets_at.map(|resets_at| resets_at - self.now_unix);
            let replaces = match binding {
                None => true,
                Some(current) => {
                    fraction < current.fraction
                        || (fraction == current.fraction
                            && match (resets_in_secs, current.resets_in_secs) {
                                (Some(next), Some(current_secs)) => next < current_secs,
                                (Some(_), None) => true,
                                _ => false,
                            })
                }
            };
            if replaces {
                binding = Some(Headroom {
                    fraction,
                    resets_in_secs,
                });
            }
        }
        binding
    }

    /// Admin-facing views for every recorded provider, sorted by name.
    /// Derived from the same read path as [`Self::headroom`].
    pub fn admin_view(&self) -> Vec<ProviderQuotaView> {
        let mut views: Vec<ProviderQuotaView> = self
            .entries
            .iter()
        .map(|(provider, entry)| ProviderQuotaView {
            provider: provider.clone(),
            windows: entry.windows.iter().map(ProviderQuotaWindow::from).collect(),
                exhausted_until: self
                    .metrics
                    .provider_cooldown_remaining_secs(provider)
                    .map(|secs| self.now_unix.saturating_add(secs)),
                stale: self.is_stale(entry),
                source: "upstream_headers",
                updated_at_unix: entry.updated_at,
                observed_at_unix: entry.observed_at,
            })
            .collect();
        views.sort_by(|a, b| a.provider.cmp(&b.provider));
        views
    }

    /// `true` when the entry is older than the staleness horizon.
    fn is_stale(&self, entry: &ProviderQuotaState) -> bool {
        self.now_unix.saturating_sub(entry.observed_at) > self.staleness_secs
    }
}

/// Thread-safe store of per-provider upstream quota windows.
///
/// Keyed by provider name; sharded via `DashMap`. Each entry's
/// `std::sync::RwLock` is taken only for short synchronous writes and
/// copies — never across an `.await` (there are no async paths here), and
/// read paths use no tokio locks.
#[derive(Debug, Clone)]
pub struct QuotaStateStore {
    entries: DashMap<String, Arc<RwLock<ProviderQuotaState>>>,
    metrics: Arc<Metrics>,
}

impl QuotaStateStore {
    /// Create a store that consults `metrics` for upstream cooldowns at
    /// snapshot/query time (no cooldown state is duplicated here).
    pub fn new(metrics: Arc<Metrics>) -> Self {
        Self {
            entries: DashMap::new(),
            metrics,
        }
    }

    /// Record `windows` observed for `provider` at `now_unix`.
    ///
    /// Legacy untagged entry point: call sites that only have bare
    /// [`RateLimitWindow`]s (no parsed kind/resource) wrap each window
    /// into a [`QuotaWindow`] with a best-effort kind derived from the
    /// reset distance (`>= 86400s` => weekly, else short) and
    /// `resource: Requests`. Prefer [`Self::record_parsed_windows`],
    /// which preserves the parser's tags.
    ///
    /// Synchronous and non-fatal by contract: a poisoned per-provider lock
    /// logs at `warn` and increments `quota_state_record_failures_total`
    /// instead of panicking. An observation older than the stored one
    /// (`now_unix < observed_at`) is dropped so a slow response can never
    /// overwrite fresher state.
    pub fn record_windows(&self, provider: &str, windows: Vec<RateLimitWindow>, now_unix: u64) {
        let wrapped = windows
            .into_iter()
            .map(|window| QuotaWindow {
                family: QuotaWindowFamily::Standard,
                kind: best_effort_kind(&window, now_unix),
                resource: QuotaResource::Requests,
                window,
            })
            .collect();
        self.record_parsed_windows(provider, wrapped, now_unix);
    }

    /// Record parser-tagged `windows` observed for `provider` at `now_unix`.
    ///
    /// Preferred entry point: stores the shared parser's [`QuotaWindow`]
    /// (family + kind + resource + window) verbatim so the admin view can
    /// label windows without re-deriving semantics from reset distances.
    ///
    /// Semantics shared with [`Self::record_windows`]:
    /// - An observation older than the stored one (`now_unix <
    ///   observed_at`) is dropped so a slow response can never overwrite
    ///   fresher state.
    /// - Equal timestamps tie-break: a non-empty observation refreshes the
    ///   stored windows (a legitimate same-second update); an EMPTY
    ///   observation never clobbers non-empty stored windows.
    /// - An empty `windows` vec is a no-op against an empty/absent entry
    ///   too — there is nothing to observe, so nothing is stored.
    pub fn record_parsed_windows(&self, provider: &str, windows: Vec<QuotaWindow>, now_unix: u64) {
        if windows.is_empty() {
            tracing::debug!(
                provider = provider,
                "QuotaStateStore: empty quota observation; keeping existing windows"
            );
            return;
        }
        let entry = self.entry_arc(provider);
        let mut guard = match entry.write() {
            Ok(guard) => guard,
            Err(_) => {
                tracing::warn!(
                    provider = provider,
                    "QuotaStateStore: poisoned per-provider lock; dropping rate-limit window observation"
                );
                self.metrics.record_quota_state_record_failure();
                return;
            }
        };
        // Monotonic observed_at: an older observation must never
        // overwrite a newer one. Equal timestamps are an idempotent
        // refresh, not a regression — and because the empty-vec case
        // returned above, an equal-timestamp write can never clobber
        // stored windows with an empty observation either.
        if now_unix < guard.observed_at {
            tracing::debug!(
                provider = provider,
                observed_at = guard.observed_at,
                now_unix,
                "QuotaStateStore: dropping older quota observation"
            );
            return;
        }
        guard.windows = windows;
        guard.observed_at = now_unix;
        guard.updated_at = system_time_unix();
    }

    /// Immutable snapshot for provider selection and admin reads.
    ///
    /// A poisoned entry is excluded from the snapshot (and logged) rather
    /// than fatal; `headroom` then reports `None` for that provider.
    pub fn snapshot(&self, staleness_secs: u64, now_unix: u64) -> QuotaSnapshot {
        let mut entries = HashMap::new();
        for map_entry in self.entries.iter() {
            let state = match map_entry.value().read() {
                Ok(guard) => guard.clone(),
                Err(_) => {
                    tracing::warn!(
                        provider = map_entry.key(),
                        "QuotaStateStore: poisoned per-provider lock; excluding entry from snapshot"
                    );
                    continue;
                }
            };
            entries.insert(map_entry.key().clone(), state);
        }
        QuotaSnapshot {
            entries,
            metrics: self.metrics.clone(),
            staleness_secs,
            now_unix,
        }
    }

    /// Admin view derived from [`Self::snapshot`] (same staleness rules).
    pub fn admin_view(&self, staleness_secs: u64, now_unix: u64) -> Vec<ProviderQuotaView> {
        self.snapshot(staleness_secs, now_unix).admin_view()
    }

    /// Clone the per-entry `Arc` out of the map so no DashMap shard guard
    /// is held while the entry's `RwLock` is taken.
    fn entry_arc(&self, provider: &str) -> Arc<RwLock<ProviderQuotaState>> {
        if let Some(existing) = self.entries.get(provider) {
            return existing.value().clone();
        }
        let fresh = Arc::new(RwLock::new(ProviderQuotaState::default()));
        self.entries
            .entry(provider.to_string())
            .or_insert_with(|| fresh.clone())
            .value()
            .clone()
    }
}

/// Current Unix time in seconds (0 if the clock is before the epoch).
fn system_time_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Best-effort horizon for untagged windows: a reset at least 24h out is
/// treated as weekly, everything else as short. Only used by the legacy
/// [`QuotaStateStore::record_windows`] entry point.
fn best_effort_kind(window: &RateLimitWindow, now_unix: u64) -> QuotaWindowKind {
    match window.resets_at {
        Some(resets_at) if resets_at.saturating_sub(now_unix) >= 86_400 => QuotaWindowKind::Weekly,
        _ => QuotaWindowKind::Short,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 10_000;

    fn window(limit: u64, remaining: u64, resets_at: u64) -> RateLimitWindow {
        RateLimitWindow {
            limit: Some(limit),
            remaining: Some(remaining),
            resets_at: Some(resets_at),
            is_percentage: false,
        }
    }

    fn store() -> QuotaStateStore {
        QuotaStateStore::new(Arc::new(Metrics::new()))
    }

    impl QuotaStateStore {
        /// Deliberately poison one provider's entry lock (test-only).
        fn poison_entry_for_test(&self, provider: &str) {
            let entry = self.entry_arc(provider);
            let previous_hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut guard = entry.write().expect("write lock for poisoning");
                guard.observed_at = 1;
                panic!("deliberate quota-state poison (test)");
            }));
            std::panic::set_hook(previous_hook);
            assert!(poisoned.is_err());
        }
    }

    #[test]
    fn record_then_snapshot_headroom_round_trip() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![window(200, 150, NOW + 3_600)],
            NOW,
        );
        let snapshot = store.snapshot(300, NOW);
        let headroom = snapshot.headroom("provider-a").expect("known provider");
        assert_eq!(headroom.fraction, 0.75);
        assert_eq!(headroom.resets_in_secs, Some(3_600));
    }

    #[test]
    fn unknown_provider_is_unknown_not_zero() {
        let snapshot = store().snapshot(300, NOW);
        assert!(snapshot.headroom("never-recorded").is_none());
    }

    #[test]
    fn stale_entry_returns_none() {
        let store = store();
        store.record_windows("provider-a", vec![window(100, 50, NOW + 3_600)], NOW);
        // Age == horizon is still fresh; older than the horizon is not.
        let fresh = store.snapshot(1_000, NOW + 1_000);
        assert!(fresh.headroom("provider-a").is_some());
        let stale = store.snapshot(1_000, NOW + 1_001);
        assert!(stale.headroom("provider-a").is_none());
    }

    #[test]
    fn reset_in_past_window_contributes_no_signal() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![
                // Reset window: must not drag the fraction to 0.0.
                window(100, 0, NOW - 1),
                window(100, 90, NOW + 600),
            ],
            NOW,
        );
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(headroom.fraction, 0.9);
    }

    #[test]
    fn all_windows_reset_returns_none() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![window(100, 0, NOW - 1), window(100, 10, NOW)],
            NOW,
        );
        assert!(store.snapshot(300, NOW).headroom("provider-a").is_none());
    }

#[test]
fn empty_window_list_is_unknown() {
    let store = store();
    store.record_windows("provider-a", Vec::new(), NOW);
    assert!(store.snapshot(300, NOW).headroom("provider-a").is_none());
}

#[test]
fn empty_observation_never_clobbers_stored_windows() {
    let store = store();
    store.record_windows("provider-a", vec![window(100, 50, NOW + 600)], NOW);
    // Same-timestamp empty write: must not overwrite the good state.
    store.record_windows("provider-a", Vec::new(), NOW);
    let headroom = store
        .snapshot(300, NOW)
        .headroom("provider-a")
        .expect("stored windows survive an empty observation");
    assert_eq!(headroom.fraction, 0.5);
}

#[test]
fn record_parsed_windows_preserves_kind_and_resource() {
    let store = store();
    store.record_parsed_windows(
        "provider-a",
        vec![
            QuotaWindow {
                family: QuotaWindowFamily::Standard,
                kind: QuotaWindowKind::Short,
                resource: QuotaResource::Tokens,
                window: window(1_000, 400, NOW + 3_600),
            },
            QuotaWindow {
                family: QuotaWindowFamily::Anthropic,
                kind: QuotaWindowKind::AnthropicRequests,
                resource: QuotaResource::Requests,
                window: window(50, 10, NOW + 60),
            },
        ],
        NOW,
    );
    let views = store.admin_view(300, NOW);
    assert_eq!(views.len(), 1);
    let windows = &views[0].windows;
    assert_eq!(windows.len(), 2);
    assert_eq!(windows[0].kind, "short");
    assert_eq!(windows[0].resource, "tokens");
    assert_eq!(windows[0].limit, Some(1_000));
    assert_eq!(windows[1].kind, "anthropic_requests");
    assert_eq!(windows[1].resource, "requests");
    // Serialized shape mirrors the struct fields (snake_case tags).
    let json = serde_json::to_value(&views).expect("admin view serializes");
    assert_eq!(json[0]["windows"][0]["kind"], "short");
    assert_eq!(json[0]["windows"][0]["resource"], "tokens");
    assert_eq!(json[0]["windows"][1]["kind"], "anthropic_requests");
    assert_eq!(json[0]["windows"][1]["resource"], "requests");
}

#[test]
fn record_windows_backfills_kind_from_reset_distance() {
    let store = store();
    store.record_windows(
        "provider-a",
        vec![window(100, 50, NOW + 600), window(7_000, 3_000, NOW + 90_000)],
        NOW,
    );
    let views = store.admin_view(300, NOW);
    assert_eq!(views[0].windows[0].kind, "short");
    // >= 86400s to reset => weekly.
    assert_eq!(views[0].windows[1].kind, "weekly");
    // Legacy calls carry no resource tag; default is requests.
    assert_eq!(views[0].windows[0].resource, "requests");
}

    #[test]
    fn fraction_is_min_across_windows() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![
                window(100, 90, NOW + 600),
                window(500, 100, NOW + 7_200), // 0.2 binds
                window(100, 80, NOW + 300),
            ],
            NOW,
        );
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(headroom.fraction, 0.2);
        assert_eq!(headroom.resets_in_secs, Some(7_200));
    }

    #[test]
    fn exhausted_window_zeroes_fraction() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![window(100, 0, NOW + 300), window(100, 100, NOW + 600)],
            NOW,
        );
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(headroom.fraction, 0.0);
        assert_eq!(headroom.resets_in_secs, Some(300));
    }

    #[test]
    fn percentage_windows_normalize_like_counts() {
        let store = store();
        store.record_windows(
            "provider-a",
            vec![RateLimitWindow {
                limit: Some(100),
                remaining: Some(37),
                resets_at: Some(NOW + 300),
                is_percentage: true,
            }],
            NOW,
        );
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(headroom.fraction, 0.37);
    }

    #[test]
    fn active_cooldown_forces_zero_fraction() {
        let metrics = Arc::new(Metrics::new());
        let store = QuotaStateStore::new(metrics.clone());
        store.record_windows("provider-a", vec![window(100, 100, NOW + 600)], NOW);

        metrics.set_provider_cooldown(
            "provider-a",
            "rate_limited".to_string(),
            system_time_unix() + 600,
        );
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("cooldown is known-exhausted");
        assert_eq!(headroom.fraction, 0.0);
        let resets = headroom.resets_in_secs.expect("cooldown deadline");
        assert!(resets > 0 && resets <= 600);

        metrics.clear_provider_cooldown("provider-a");
        let recovered = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(recovered.fraction, 1.0);
    }

    #[test]
    fn older_observation_never_overwrites_newer() {
        let store = store();
        store.record_windows("provider-a", vec![window(100, 10, NOW + 600)], NOW);
        // Older observation arrives late (out-of-order response).
        store.record_windows("provider-a", vec![window(100, 99, NOW + 600)], NOW - 500);
        let headroom = store
            .snapshot(300, NOW)
            .headroom("provider-a")
            .expect("fresh entry");
        assert_eq!(headroom.fraction, 0.1);
 // Equal timestamp is a refresh, not a regression: a non-empty
 // observation updates the stored windows...
 store.record_windows("provider-a", vec![window(100, 40, NOW + 600)], NOW);
 assert_eq!(
 store
 .snapshot(300, NOW)
 .headroom("provider-a")
 .expect("fresh entry")
 .fraction,
 0.4
 );
}

    #[test]
    fn record_failure_on_poisoned_lock_counts_and_does_not_panic() {
        let metrics = Arc::new(Metrics::new());
        let store = QuotaStateStore::new(metrics.clone());
        store.record_windows("provider-a", vec![window(100, 50, NOW + 600)], NOW);
        assert_eq!(
            metrics.snapshot().quota_state_record_failures_total,
            0
        );

        store.poison_entry_for_test("provider-a");
        store.record_windows("provider-a", vec![window(100, 75, NOW + 600)], NOW + 1);

        assert_eq!(
            metrics.snapshot().quota_state_record_failures_total,
            1
        );
        // The poisoned entry is excluded from snapshots (read poison),
        // so the provider reads as unknown instead of stale-but-wrong.
        assert!(store.snapshot(300, NOW + 1).headroom("provider-a").is_none());
    }

    #[test]
    fn admin_view_serializes_expected_shape() {
        let metrics = Arc::new(Metrics::new());
        let store = QuotaStateStore::new(metrics.clone());
        store.record_windows("provider-b", vec![window(100, 25, NOW + 600)], NOW);
        store.record_windows("provider-a", vec![window(100, 25, NOW + 600)], NOW);
        metrics.set_provider_cooldown(
            "provider-b",
            "rate_limited".to_string(),
            system_time_unix() + 300,
        );

        let views = store.admin_view(300, NOW);
        assert_eq!(views.len(), 2);
        // Sorted by provider name.
        assert_eq!(views[0].provider, "provider-a");
        assert!(views[0].exhausted_until.is_none());
        assert!(views[1].exhausted_until.is_some());
        assert!(!views[0].stale);

        let json = serde_json::to_value(&views).expect("admin view serializes");
        let first = &json[0];
 assert_eq!(first["provider"], "provider-a");
 assert_eq!(first["source"], "upstream_headers");
 assert_eq!(first["stale"], false);
 assert_eq!(first["windows"][0]["limit"], 100);
 assert_eq!(first["windows"][0]["remaining"], 25);
 assert_eq!(first["windows"][0]["is_percentage"], false);
 // Every window carries its server-provided semantics.
 assert_eq!(first["windows"][0]["kind"], "short");
 assert_eq!(first["windows"][0]["resource"], "requests");
        assert!(first.get("updated_at_unix").is_some());
        assert!(first.get("observed_at_unix").is_some());
        assert!(first.get("exhausted_until").is_some());
        // No secrets or raw header values are exposed.
        assert!(first.get("headers").is_none());
    }

    #[test]
    fn admin_view_marks_stale_entries() {
        let store = store();
        store.record_windows("provider-a", vec![window(100, 50, NOW + 600)], NOW);
        let views = store.admin_view(60, NOW + 120);
        assert_eq!(views.len(), 1);
        assert!(views[0].stale);
        assert_eq!(views[0].observed_at_unix, NOW);
    }
}
