//! Retrieval ranking and relevance decay helpers.
//!
//! Retrieval keeps separate policies (TASK §3.9):
//! - Eligibility: a lexical candidate needs at least one matched query term
//!   and a [`relative_bm25`] of at least the minimum lexical relevance; a
//!   vector candidate needs a similarity of at least
//!   `qdrant.similarity_threshold`. Age and importance never decide
//!   eligibility.
//! - Ranking ([`rank_score`], [`ranked_score`]): eligible candidates are
//!   ordered by relevance × importance × recency × scope. Importance has a
//!   floor of [`MIN_IMPORTANCE`] and recency a floor of one half, so they
//!   reorder candidates without making a strong match unreachable.
//! - Decay ([`apply_decay`]): lowers `relevance_score` of memories unused for
//!   a whole decay period; it influences ranking order and capacity eviction
//!   only.

use chrono::{DateTime, Utc};

use super::MemoryType;

const DAYS_TO_RECENCY_WEIGHT: f64 = 0.1;
const SECONDS_PER_DAY: f64 = 86_400.0;
pub(crate) const CONTEXT_SCOPE_BOOST: f64 = 1.5;
/// Smallest importance weight: a fully decayed memory keeps 5% weight.
pub(crate) const MIN_IMPORTANCE: f64 = 0.05;
/// Part of the ranking weight recency can never take away.
const RECENCY_FLOOR: f64 = 0.5;

/// bm25 of one candidate relative to the best candidate of the same query.
///
/// FTS5 `bm25()` is negative and lower is better, so the best candidate
/// scores 1.0 and weaker ones scale proportionally into `[0.0, 1.0]`.
/// Non-finite or non-negative ranks carry no lexical evidence and score 0.0.
pub fn relative_bm25(raw_rank: f64, best_rank: f64) -> f64 {
    let strength = lexical_strength(raw_rank);
    let best = lexical_strength(best_rank);
    if best <= 0.0 {
        return 0.0;
    }
    (strength / best).clamp(0.0, 1.0)
}

/// Share of the distinct query terms a candidate matched, in `[0.0, 1.0]`.
pub fn term_coverage(matched_terms: usize, query_terms: usize) -> f64 {
    if query_terms == 0 {
        return 0.0;
    }
    (matched_terms as f64 / query_terms as f64).min(1.0)
}

/// Lexical relevance of one candidate in `[0.0, 1.0]`: relative bm25
/// weighted by term coverage. Matching every query term keeps the full
/// bm25 share; matching few keeps at least half of it.
pub fn lexical_score(relative_bm25: f64, coverage: f64) -> f64 {
    unit_interval(relative_bm25) * (0.5 + 0.5 * unit_interval(coverage))
}

/// Final lexical ranking score:
/// `lexical × (0.5 + 0.5 × coverage) × max(relevance_score, 0.05) ×
/// (0.5 + 0.5 / (1 + 0.1 × days_since_access)) × scope_boost`.
///
/// Every input is clamped, so the result is finite and non-negative.
pub fn rank_score(
    relative_bm25: f64,
    coverage: f64,
    relevance_score: f64,
    last_accessed_at: DateTime<Utc>,
    now: DateTime<Utc>,
    is_context_scoped: bool,
) -> f64 {
    ranked_score(
        lexical_score(relative_bm25, coverage),
        relevance_score,
        last_accessed_at,
        now,
        is_context_scoped,
    )
}

/// Applies the shared importance, recency and scope factors to a relevance
/// value in `[0.0, 1.0]` (lexical, vector or their weighted combination).
pub fn ranked_score(
    relevance: f64,
    relevance_score: f64,
    last_accessed_at: DateTime<Utc>,
    now: DateTime<Utc>,
    is_context_scoped: bool,
) -> f64 {
    let importance = finite_relevance(relevance_score).max(MIN_IMPORTANCE);
    let recency = RECENCY_FLOOR + (1.0 - RECENCY_FLOOR) * recency_boost(last_accessed_at, now);
    let scope_boost = if is_context_scoped {
        CONTEXT_SCOPE_BOOST
    } else {
        1.0
    };
    unit_interval(relevance) * importance * recency * scope_boost
}

/// Return the raw recency curve `1 / (1 + 0.1 × days_since_access)`.
///
/// Sub-day precision is retained. Future timestamps are treated as current,
/// so the multiplier always remains finite and in `(0.0, 1.0]`. Ranking
/// uses it with a floor of one half (see [`ranked_score`]).
pub fn recency_boost(last_accessed_at: DateTime<Utc>, now: DateTime<Utc>) -> f64 {
    let elapsed_seconds = now
        .signed_duration_since(last_accessed_at)
        .num_milliseconds() as f64
        / 1_000.0;
    let days_since_access = (elapsed_seconds / SECONDS_PER_DAY).max(0.0);

    1.0 / (1.0 + days_since_access * DAYS_TO_RECENCY_WEIGHT)
}

/// Apply the type-specific decay multiplier to a relevance score.
///
/// Invalid and negative scores become `0.0`; positive scores are clamped to
/// the relevance range before decay, keeping the result finite in `[0.0, 1.0]`.
pub fn apply_decay(relevance_score: f64, memory_type: MemoryType) -> f64 {
    let multiplier = match memory_type {
        MemoryType::Preference => 0.99,
        MemoryType::Fact => 0.95,
        MemoryType::Context => 0.85,
        MemoryType::Decision => 0.98,
    };

    finite_relevance(relevance_score) * multiplier
}

fn lexical_strength(raw_rank: f64) -> f64 {
    if raw_rank.is_finite() {
        (-raw_rank).max(0.0)
    } else {
        0.0
    }
}

fn unit_interval(value: f64) -> f64 {
    finite_relevance(value)
}

fn finite_relevance(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else if value == f64::INFINITY {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Duration, TimeZone};
    use proptest::prelude::*;

    use super::*;

    fn timestamp() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 7, 31, 12, 0, 0)
            .single()
            .expect("fixed test timestamp must be valid")
    }

    #[test]
    fn recency_uses_fractional_days() {
        let now = timestamp();
        let twelve_hours_ago = now - Duration::hours(12);

        assert!((recency_boost(twelve_hours_ago, now) - (1.0 / 1.05)).abs() < 1e-12);
    }

    #[test]
    fn future_access_never_boosts_above_one() {
        let now = timestamp();

        assert_eq!(recency_boost(now + Duration::days(30), now), 1.0);
        assert_eq!(recency_boost(now, now), 1.0);
    }

    #[test]
    fn context_scope_multiplier_is_exactly_one_point_five() {
        let now = timestamp();
        let user_score = rank_score(0.8, 0.5, 0.75, now, now, false);
        let context_score = rank_score(0.8, 0.5, 0.75, now, now, true);

        assert_eq!(context_score, user_score * 1.5);
    }

    #[test]
    fn relative_bm25_scales_against_the_best_candidate() {
        assert_eq!(relative_bm25(-4.0, -4.0), 1.0);
        assert_eq!(relative_bm25(-1.0, -4.0), 0.25);
        // A rank better than the reported best still caps at 1.0.
        assert_eq!(relative_bm25(-8.0, -4.0), 1.0);
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 2.0] {
            assert_eq!(relative_bm25(invalid, -4.0), 0.0, "{invalid}");
            assert_eq!(relative_bm25(-1.0, invalid), 0.0, "{invalid}");
        }
        assert_eq!(term_coverage(0, 0), 0.0);
        assert_eq!(term_coverage(1, 4), 0.25);
        assert_eq!(term_coverage(5, 4), 1.0);
    }

    #[test]
    fn importance_and_recency_have_floors_so_strong_matches_stay_ranked() {
        let now = timestamp();
        // Fully decayed and a year unused: 1.0 × 0.05 × (0.5 + 0.5 / 37.5).
        let old = rank_score(1.0, 1.0, 0.0, now - Duration::days(365), now, false);
        assert!((old - 0.05 * (0.5 + 0.5 / 37.5)).abs() < 1e-12);
        // 31 days unused at full importance keeps well over half the weight.
        let month = rank_score(1.0, 1.0, 1.0, now - Duration::days(31), now, false);
        assert!((month - (0.5 + 0.5 / 4.1)).abs() < 1e-12);
        // A strong old match still outranks a weak fresh one of equal importance.
        let strong_old = rank_score(1.0, 1.0, 0.5, now - Duration::days(365), now, false);
        let weak_fresh = rank_score(0.2, 0.25, 0.5, now, now, false);
        assert!(strong_old > weak_fresh);
    }

    #[test]
    fn memory_type_decay_multipliers_are_exact() {
        let cases = [
            (MemoryType::Preference, 0.99),
            (MemoryType::Fact, 0.95),
            (MemoryType::Context, 0.85),
            (MemoryType::Decision, 0.98),
        ];

        for (memory_type, expected) in cases {
            assert_eq!(apply_decay(1.0, memory_type), expected);
        }
    }

    #[test]
    fn public_helpers_clamp_invalid_inputs_to_finite_ranges() {
        let now = timestamp();
        let invalid_values = [f64::NAN, f64::NEG_INFINITY, -1.0];

        for value in invalid_values {
            assert_eq!(rank_score(value, 1.0, 1.0, now, now, false), 0.0);
            assert_eq!(apply_decay(value, MemoryType::Preference), 0.0);
        }
        assert_eq!(apply_decay(f64::INFINITY, MemoryType::Fact), 0.95);
        assert!(rank_score(f64::MAX, 1.0, 1.0, now, now, true).is_finite());
        assert!(ranked_score(f64::MAX, f64::MAX, now, now, true).is_finite());
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn score_composes_formula_for_valid_inputs(
            lexical in 0.0f64..=1.0,
            coverage in 0.0f64..=1.0,
            relevance in 0.0f64..=1.0,
            elapsed_millis in 0i64..31_536_000_000i64,
            is_context_scoped in any::<bool>(),
        ) {
            let now = timestamp();
            let last_accessed_at = now - Duration::milliseconds(elapsed_millis);
            let days = elapsed_millis as f64 / 1_000.0 / SECONDS_PER_DAY;
            let expected_recency = 0.5 + 0.5 / (1.0 + days * 0.1);
            let expected_scope = if is_context_scoped { 1.5 } else { 1.0 };
            let expected = lexical
                * (0.5 + 0.5 * coverage)
                * relevance.max(0.05)
                * expected_recency
                * expected_scope;
            let actual = rank_score(
                lexical,
                coverage,
                relevance,
                last_accessed_at,
                now,
                is_context_scoped,
            );

            prop_assert!(actual.is_finite());
            prop_assert!(actual >= 0.0);
            prop_assert!((actual - expected).abs() <= expected.abs().max(1.0) * 1e-12);
        }

        #[test]
        fn decay_matches_each_type_and_stays_clamped(
            relevance in -10.0f64..10.0,
            memory_type_index in 0usize..4,
        ) {
            let (memory_type, multiplier) = [
                (MemoryType::Preference, 0.99),
                (MemoryType::Fact, 0.95),
                (MemoryType::Context, 0.85),
                (MemoryType::Decision, 0.98),
            ][memory_type_index];
            let actual = apply_decay(relevance, memory_type);
            let expected = relevance.clamp(0.0, 1.0) * multiplier;

            prop_assert!(actual.is_finite());
            prop_assert!((0.0..=1.0).contains(&actual));
            prop_assert_eq!(actual, expected);
        }
    }
}
