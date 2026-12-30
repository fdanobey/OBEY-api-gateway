//! Passive served-model attestation.
//!
//! A provider's response `model` field is a claim, not proof: it reflects what
//! the upstream says it served, not necessarily what was actually loaded. The
//! D5 rule tolerates documented alias-to-snapshot resolution (e.g. `gpt-4o`
//! served as `gpt-4o-2024-08-06`) and vendor-prefixed echoes (e.g.
//! `openai/gpt-4o-2024-08-06` for a dispatched `gpt-4o-2024-08-06`), while
//! still catching substitutions such as a cheaper or quantized sibling.

/// True when `served` differs from `dispatched` per the D5 served-model
/// attestation rule.
///
/// * Empty `served` is never a mismatch (the claim was absent, not wrong).
/// * Vendor-prefixed echoes are tolerated by stripping EXACTLY ONE leading
///   vendor segment: when `served` is `<vendor>/<rest>` with a non-empty
///   `rest`, `rest` is compared to `dispatched` (and to the date-suffix
///   resolution of `dispatched`) instead of the full string. A multi-segment
///   path such as `a/b/gpt-4o` is NOT a vendor prefix — its remainder is
///   `b/gpt-4o`, which never equals a dispatched id, so the full string is
///   compared and it stays a mismatch. A dispatched id that itself contains a
///   slash (e.g. `openrouter/foo`) is therefore compared as a whole: the
///   vendor-prefix shortcut only fires when the one-segment remainder equals
///   the full dispatched id.
/// * Date-suffix resolution: `served` starting with `dispatched + "-"` followed
///   by a 4-digit year is treated as the same model (e.g. `gpt-4o` vs.
///   `gpt-4o-2024-08-06`). Siblings like `gpt-4o-mini` do not match because
///   `mini` is not a 4-digit year. The 4-digit rule is intentionally
///   permissive per design D5: anything that follows the four digits is
///   still accepted as a snapshot resolution (`<dispatched>-1234anything`
///   is NOT a mismatch), because real snapshot suffixes vary by vendor and
///   the rule is meant to tolerate documented alias-to-snapshot resolution,
///   not to validate the vendor's suffix grammar.
/// * Otherwise `served != dispatched` is a mismatch.
pub fn is_model_mismatch(dispatched: &str, served: &str) -> bool {
    if served.is_empty() {
        return false;
    }

    if let Some((_, rest)) = served.split_once('/') {
        if !rest.is_empty() && !is_model_mismatch_inner(dispatched, rest) {
            return false;
        }
    }

    is_model_mismatch_inner(dispatched, served)
}

fn is_model_mismatch_inner(dispatched: &str, served: &str) -> bool {
    if served == dispatched {
        return false;
    }

    if let Some(resolved) = served.strip_prefix(dispatched) {
        if let Some(year_part) = resolved.strip_prefix('-') {
            let mut chars = year_part.chars();
            if (0..4).all(|_| chars.next().is_some_and(|c| c.is_ascii_digit())) {
                return false;
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_match_is_not_mismatch() {
        assert!(!is_model_mismatch("gpt-4o", "gpt-4o"));
    }

    #[test]
    fn date_suffix_is_not_mismatch() {
        assert!(!is_model_mismatch("gpt-4o", "gpt-4o-2024-08-06"));
    }

    #[test]
    fn vendor_prefixed_date_suffix_echo_is_not_mismatch() {
        assert!(!is_model_mismatch(
            "gpt-4o",
            "openai/gpt-4o-2024-08-06"
        ));
    }

    #[test]
    fn vendor_prefixed_full_echo_is_not_mismatch() {
        assert!(!is_model_mismatch(
            "gpt-4o-2024-08-06",
            "openai/gpt-4o-2024-08-06"
        ));
    }

    #[test]
    fn cheaper_sibling_is_mismatch() {
        assert!(is_model_mismatch("gpt-4o", "gpt-4o-mini"));
    }

    #[test]
    fn quantized_sibling_is_mismatch() {
        assert!(is_model_mismatch("gpt-4o", "gpt-4o-mini-q4"));
    }

    #[test]
    fn unrelated_model_is_mismatch() {
        assert!(is_model_mismatch("gpt-4o", "claude-3-5-sonnet"));
    }

    #[test]
    fn empty_served_is_never_mismatch() {
        assert!(!is_model_mismatch("gpt-4o", ""));
    }

    #[test]
    fn vendor_prefixed_sibling_is_mismatch() {
        assert!(is_model_mismatch("gpt-4o", "openai/gpt-4o-mini"));
    }

    #[test]
    fn vendor_prefixed_exact_match_is_not_mismatch() {
        assert!(!is_model_mismatch(
            "gpt-4o",
            "openai/gpt-4o"
        ));
    }

    #[test]
    fn multibyte_claim_never_panics() {
        assert!(is_model_mismatch("gpt-4o", "gpt-4o-日é"));
    }

	#[test]
	fn multibyte_date_like_prefix_is_not_resolution() {
		assert!(is_model_mismatch("gpt-4o", "gpt-4o-2é24"));
	}

	#[test]
	fn vendor_prefix_strips_exactly_one_segment() {
		assert!(!is_model_mismatch("gpt-4o", "openai/gpt-4o"));
		// Two segments are not a vendor prefix: the remainder `b/gpt-4o`
		// never equals the dispatched id, and neither does the full path.
		assert!(is_model_mismatch("gpt-4o", "a/b/gpt-4o"));
	}

	#[test]
	fn dispatched_model_with_slash_compares_full_string() {
		assert!(!is_model_mismatch("openrouter/foo", "openrouter/foo"));
		// Vendor prefix `other/` + rest `foo` != dispatched `openrouter/foo`,
		// and the full `other/foo` differs too → mismatch.
		assert!(is_model_mismatch("openrouter/foo", "other/foo"));
		// A one-segment vendor prefix whose remainder equals the FULL
		// dispatched id (slash included) is tolerated.
		assert!(!is_model_mismatch("openrouter/foo", "vendor/openrouter/foo"));
	}

	#[test]
	fn date_suffix_rule_is_permissive_after_four_digits() {
		// Documents the accepted D5 boundary: the rule checks only that
		// four ASCII digits follow the `-`; whatever comes after is treated
		// as part of a snapshot resolution, so `a-1234evil` passes.
		assert!(!is_model_mismatch("a", "a-1234evil"));
	}
}
