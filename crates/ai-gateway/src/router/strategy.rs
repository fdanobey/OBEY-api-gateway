//! Routing-strategy ordering (strategy-picker-breadth).
//!
//! Pure ordering functions for the per-model-group `strategy` selector.
//! Every strategy starts from the baseline Priority -> Cost -> Latency
//! ordering (the comparator extracted from `select_provider_order` in
//! `router.rs`), then applies its own refinement. No shared state, locks,
//! I/O, or async: the caller supplies a latency snapshot, per-provider
//! request counts, and (for the `weighted` strategy) an RNG.
//!
//! The caller owns candidate filtering (circuit breakers, cooldowns,
//! model-slot admission) and any post-processing such as round-robin
//! rotation; this module only orders the candidates it is given.

use std::collections::HashMap;

use rand::Rng;

use crate::config::{ProviderModel, RoutingStrategy};
use crate::router::latency_tracker::LatencySnapshot;

/// Inputs shared by every strategy refinement.
pub struct StrategyInput<'a> {
    /// Immutable latency snapshot used by the baseline comparator and by
    /// the `least_latency` refinement.
    pub latency: &'a LatencySnapshot,
    /// Per-provider completed+failed request count; a missing key counts
    /// as 0 (no history).
    pub request_counts: &'a HashMap<String, u64>,
    /// Cache-aware routing hit rate blended into the cost sort key.
    /// `None` keeps the uncached `total_cost()` behavior.
    pub assumed_hit_rate: Option<f64>,
}

/// Baseline ordering shared by every strategy: priority ascending, then
/// cost ascending with a +-10% cost band falling back to a latency
/// comparison via the snapshot. Stable sort; in-place on the given slice.
///
/// This is the exact comparator from `select_provider_order`
/// (`router.rs`), stages 3-5.
pub fn baseline_order(
    candidates: &mut [ProviderModel],
    latency: &LatencySnapshot,
    assumed_hit_rate: Option<f64>,
) {
    candidates.sort_by(|a, b| {
        // First: sort by priority (ascending)
        match a.priority.cmp(&b.priority) {
            std::cmp::Ordering::Equal => {
                // Second: sort by total cost (ascending). With an assumed
                // cache hit rate this blends cache-read and uncached
                // input pricing; without one it falls back to the
                // uncached `total_cost()`.
                let cost_a = match assumed_hit_rate {
                    Some(hit_rate) => a.total_cost_with_hit_rate(Some(hit_rate)),
                    None => a.total_cost(),
                };
                let cost_b = match assumed_hit_rate {
                    Some(hit_rate) => b.total_cost_with_hit_rate(Some(hit_rate)),
                    None => b.total_cost(),
                };

                // Check if costs are within 10% of each other
                let cost_diff = (cost_a - cost_b).abs();
                let cost_threshold = cost_a.min(cost_b) * 0.1;

                if cost_diff <= cost_threshold {
                    // Costs are similar, sort by latency
                    let latency_a = latency.get_latency(&a.provider);
                    let latency_b = latency.get_latency(&b.provider);
                    latency_a
                        .partial_cmp(&latency_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                } else {
                    // Costs are different, sort by cost
                    cost_a
                        .partial_cmp(&cost_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }
            }
            other => other,
        }
    });
}

/// Order `candidates` for the given routing strategy.
///
/// Semantics:
/// - `Priority`: baseline order, returned as-is.
/// - `RoundRobin`: baseline order only. This function performs NO
///   rotation; the caller applies the round-robin rotation (the strategy
///   only fixes the underlying sequence).
/// - `LeastUsed`: baseline order, then a stable sort ascending by
///   completed+failed request count (ties keep baseline order; a
///   provider with zero history counts as 0 and is most preferred).
/// - `Weighted`: baseline order, then a weighted draw WITHOUT replacement:
///   repeatedly pick a random candidate proportional to `weight`
///   (`total` = sum of weights as `u64`, `pick = rng.next_u64() % total`),
///   remove it, and append it to the result. The draw order is FINAL;
///   there is no secondary reorder.
/// - `LeastLatency`: baseline order, then a stable sort ascending by
///   snapshot latency (ties keep baseline order; unknown providers get
///   the snapshot fallback median).
pub fn order_candidates(
    candidates: Vec<ProviderModel>,
    input: &StrategyInput<'_>,
    strategy: RoutingStrategy,
    rng: &mut impl Rng,
) -> Vec<ProviderModel> {
    let mut ordered = candidates;
    baseline_order(&mut ordered, input.latency, input.assumed_hit_rate);

    match strategy {
        RoutingStrategy::Priority | RoutingStrategy::RoundRobin => ordered,
        RoutingStrategy::LeastUsed => {
            ordered.sort_by_key(|candidate| {
                input
                    .request_counts
                    .get(&candidate.provider)
                    .copied()
                    .unwrap_or(0)
            });
            ordered
        }
        RoutingStrategy::Weighted => weighted_draw(ordered, rng),
        RoutingStrategy::LeastLatency => {
            let latencies: Vec<f64> = ordered
                .iter()
                .map(|candidate| input.latency.get_latency(&candidate.provider))
                .collect();
            let mut indexed: Vec<(ProviderModel, f64)> =
                ordered.into_iter().zip(latencies).collect();
            indexed.sort_by(|a, b| {
                a.1.partial_cmp(&b.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            indexed.into_iter().map(|(candidate, _)| candidate).collect()
        }
    }
}

/// Weighted draw without replacement. The baseline-ordered pool is
/// drained one pick at a time: each pick draws `rng.next_u64() % total`
/// over the remaining candidates' summed weights, removes that candidate,
/// and appends it to the result. The resulting order is final.
///
/// If every remaining weight is zero (not producible through config
/// validation, which requires 1..=1000), the remaining baseline order is
/// kept instead of dividing by zero.
fn weighted_draw(mut pool: Vec<ProviderModel>, rng: &mut impl Rng) -> Vec<ProviderModel> {
    let mut result = Vec::with_capacity(pool.len());
    while !pool.is_empty() {
        let total: u64 = pool.iter().map(|c| u64::from(c.weight)).sum();
        if total == 0 {
            result.extend(pool);
            break;
        }
        let mut pick = rng.next_u64() % total;
        let index = pool
            .iter()
            .position(|c| {
                if pick < u64::from(c.weight) {
                    true
                } else {
                    pick -= u64::from(c.weight);
                    false
                }
            })
            .unwrap_or(0);
        result.push(pool.remove(index));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::router::latency_tracker::LatencyTracker;
    use rand::{rngs::StdRng, SeedableRng};
    use std::time::Duration;

    fn pm(provider: &str, priority: u32, cost: f64) -> ProviderModel {
        ProviderModel {
            provider: provider.to_string(),
            model: format!("{provider}-model"),
            cost_per_million_input_tokens: cost,
            cost_per_million_output_tokens: 0.0,
            priority,
            weight: 1,
            structured_output_passthrough: None,
            tier: None,
            context_window: 0,
            specializations: vec![],
            cost_per_million_cache_read_input_tokens: None,
            cost_per_million_cache_creation_input_tokens: None,
            cache_min_tokens: None,
            cache_support: None,
            cost_per_million_reasoning_tokens: None,
            reasoning_family: None,
            reasoning_parameter: None,
            accepted_efforts: None,
            deprecation_date: None,
            replacement_model: None,
        }
    }

    fn pm_weighted(provider: &str, priority: u32, cost: f64, weight: u32) -> ProviderModel {
        let mut model = pm(provider, priority, cost);
        model.weight = weight;
        model
    }

    fn snapshot(entries: &[(&str, u64)]) -> LatencySnapshot {
        let tracker = LatencyTracker::new();
        for (provider, ms) in entries {
            tracker.update_latency(provider, Duration::from_millis(*ms));
        }
        tracker.snapshot()
    }

    fn input<'a>(
        latency: &'a LatencySnapshot,
        request_counts: &'a HashMap<String, u64>,
    ) -> StrategyInput<'a> {
        StrategyInput {
            latency,
            request_counts,
            assumed_hit_rate: None,
        }
    }

    fn providers(candidates: &[ProviderModel]) -> Vec<&str> {
        candidates.iter().map(|c| c.provider.as_str()).collect()
    }

// 1. Priority strategy reproduces the manual baseline order.
#[test]
fn priority_ordering_matches_manual_expected_order() {
        let latency = snapshot(&[]);
        let counts = HashMap::new();
        // Priority wins over cost; cost breaks ties within one priority.
        let candidates = vec![pm("cheap-low", 2, 1.0), pm("expensive", 1, 10.0), pm("moderate", 1, 5.0)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::Priority, &mut StdRng::seed_from_u64(1));
        assert_eq!(providers(&ordered), ["moderate", "expensive", "cheap-low"]);
    }

    /// Baseline comparator inside the +-10% cost band falls back to
    /// latency (priority equal, costs 10.0 vs 10.5).
    #[test]
    fn baseline_cost_band_falls_back_to_latency() {
        let latency = snapshot(&[("x", 200), ("y", 50)]);
        let mut candidates = vec![pm("x", 1, 10.0), pm("y", 1, 10.5)];
        baseline_order(&mut candidates, &latency, None);
        assert_eq!(providers(&candidates), ["y", "x"]);
    }

// 2. Least-used: fewer completed requests first; zero history (0)
// beats a provider with count 5 even when baseline prefers the
// busier provider; equal counts keep baseline order.
#[test]
fn least_used_prefers_fewer_requests() {
        let latency = snapshot(&[]);
        let counts: HashMap<String, u64> =
            [("busy".to_string(), 5_u64)].into_iter().collect();
        // Baseline prefers "busy" (lower cost); least-used must flip it.
        let candidates = vec![pm("busy", 1, 1.0), pm("fresh", 1, 2.0)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::LeastUsed, &mut StdRng::seed_from_u64(2));
        assert_eq!(providers(&ordered), ["fresh", "busy"]);
    }

// 2b. Equal counts keep baseline order.
#[test]
fn least_used_equal_counts_keep_baseline_order() {
        let latency = snapshot(&[]);
        let counts: HashMap<String, u64> = [("a".to_string(), 3_u64), ("b".to_string(), 3_u64)]
            .into_iter()
            .collect();
        let candidates = vec![pm("b", 1, 2.0), pm("a", 1, 1.0)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::LeastUsed, &mut StdRng::seed_from_u64(3));
        assert_eq!(providers(&ordered), ["a", "b"]);
    }

// 3. Weighted: 3:1 weights over 400 incrementing seeds puts the
// heavy candidate first ~65-85% of the time (expected 75%).
#[test]
fn weighted_draw_proportional_to_weight() {
        let latency = snapshot(&[]);
        let counts = HashMap::new();
        let input_ref = input(&latency, &counts);
        let mut heavy_first = 0;
        for seed in 0..400_u64 {
            let candidates = vec![pm_weighted("heavy", 1, 1.0, 3), pm_weighted("light", 1, 1.0, 1)];
            let ordered = order_candidates(
                candidates,
                &input_ref,
                RoutingStrategy::Weighted,
                &mut StdRng::seed_from_u64(seed),
            );
            assert_eq!(ordered.len(), 2);
            if ordered[0].provider == "heavy" {
                heavy_first += 1;
            }
        }
        let ratio = heavy_first as f64 / 400.0;
        assert!(
            (0.65..=0.85).contains(&ratio),
            "3:1 weighted draw put the heavy candidate first in {heavy_first}/400 draws ({ratio:.3})"
        );
    }

// 3b. Draw order is final: no priority reorder after the draw. With
// equal weights the lower-priority candidate still leads sometimes,
// and every draw is a permutation of the inputs.
#[test]
fn weighted_draw_order_is_final_regardless_of_priority() {
        let latency = snapshot(&[]);
        let counts = HashMap::new();
        let input_ref = input(&latency, &counts);
        let mut low_priority_first = 0;
        for seed in 0..200_u64 {
            let candidates = vec![pm_weighted("high-prio", 1, 1.0, 1), pm_weighted("low-prio", 9, 9.0, 1)];
            let ordered = order_candidates(
                candidates,
                &input_ref,
                RoutingStrategy::Weighted,
                &mut StdRng::seed_from_u64(seed),
            );
            let names = providers(&ordered);
            assert!(names.contains(&"high-prio") && names.contains(&"low-prio"));
            if ordered[0].provider == "low-prio" {
                low_priority_first += 1;
            }
        }
        assert!(
            low_priority_first > 0,
            "weighted draw must not reorder by priority; low-priority never led in 200 draws"
        );
    }

// 3c. A single-candidate weighted input returns it unchanged.
#[test]
fn weighted_single_candidate_returned_unchanged() {
        let latency = snapshot(&[]);
        let counts = HashMap::new();
        let candidate = pm_weighted("solo", 7, 3.0, 5);
        let ordered = order_candidates(
            vec![candidate.clone()],
            &input(&latency, &counts),
            RoutingStrategy::Weighted,
            &mut StdRng::seed_from_u64(4),
        );
        assert_eq!(ordered.len(), 1);
        assert_eq!(ordered[0], candidate);
    }

// 4. Least-latency: lower snapshot latency first; unknown providers
// get the snapshot fallback median (275ms here, between 50 and 500).
#[test]
fn least_latency_prefers_faster_providers() {
        let latency = snapshot(&[("slow", 500), ("fast", 50)]);
        let counts = HashMap::new();
        // Baseline (cost) prefers slow+unknown; latency must win.
        let candidates = vec![pm("slow", 1, 1.0), pm("unknown", 1, 2.0), pm("fast", 1, 3.0)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::LeastLatency, &mut StdRng::seed_from_u64(5));
        assert_eq!(providers(&ordered), ["fast", "unknown", "slow"]);
    }

// 4b. Equal latencies keep baseline order.
#[test]
fn least_latency_equal_latencies_keep_baseline_order() {
        let latency = snapshot(&[]);
        let counts = HashMap::new();
        let candidates = vec![pm("b", 1, 2.0), pm("a", 1, 1.0)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::LeastLatency, &mut StdRng::seed_from_u64(6));
        assert_eq!(providers(&ordered), ["a", "b"]);
    }

// 5. Round-robin returns exactly the baseline order; rotation is the
// caller's job.
#[test]
fn round_robin_returns_baseline_order() {
        let latency = snapshot(&[("slow", 500), ("fast", 50)]);
        let counts: HashMap<String, u64> = [("fast".to_string(), 9_u64)].into_iter().collect();
        let candidates = vec![pm("slow", 1, 1.0), pm("fast", 2, 0.5)];
        let ordered = order_candidates(candidates, &input(&latency, &counts), RoutingStrategy::RoundRobin, &mut StdRng::seed_from_u64(7));
        // Baseline: priority ascending despite latency and usage.
        assert_eq!(providers(&ordered), ["slow", "fast"]);
    }

// 6. Single-candidate input is a no-op for every strategy.
#[test]
fn single_candidate_no_op_for_every_strategy() {
        let latency = snapshot(&[("solo", 123)]);
        let counts: HashMap<String, u64> = [("solo".to_string(), 4_u64)].into_iter().collect();
        let input_ref = input(&latency, &counts);
        let candidate = pm_weighted("solo", 5, 2.0, 2);
        for strategy in [
            RoutingStrategy::Priority,
            RoutingStrategy::RoundRobin,
            RoutingStrategy::LeastUsed,
            RoutingStrategy::Weighted,
            RoutingStrategy::LeastLatency,
        ] {
            let ordered = order_candidates(
                vec![candidate.clone()],
                &input_ref,
                strategy,
                &mut StdRng::seed_from_u64(8),
            );
            assert_eq!(ordered.len(), 1, "strategy {strategy:?} must keep the single candidate");
            assert_eq!(ordered[0], candidate, "strategy {strategy:?} must not alter the candidate");
        }
    }

    /// Baseline order is stable: identical comparator keys keep input order.
    #[test]
    fn baseline_order_is_stable_for_equal_keys() {
        let latency = snapshot(&[]);
        let mut candidates = vec![pm("a", 1, 1.0), pm("b", 1, 1.0), pm("c", 1, 1.0)];
        baseline_order(&mut candidates, &latency, None);
        assert_eq!(providers(&candidates), ["a", "b", "c"]);
    }
}
