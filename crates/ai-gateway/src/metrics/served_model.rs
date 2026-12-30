//! Served-model attestation metrics.
//!
//! Upstream attempts are inspected for a served-model claim and compared
//! against the dispatched provider model (design D3). The claim value is
//! never used as a label — only the outcome — so cardinality stays bounded
//! by the `(provider, model)` pairs already in use elsewhere.
//!
//! Three mutually exclusive counters are exposed, keyed by
//! `(provider, model)` where `model` is the DISPATCHED provider model:
//! `inspected` (claim matched), `mismatch` (non-empty claim failed the
//! comparison rule), and `unknown` (response carried no observable claim).
//!
//! Recording is best-effort: invalid labels and new series beyond the
//! cardinality cap are silently discarded so metrics can never fail or slow
//! a request.

use std::collections::BTreeMap;
use std::fmt::Write;
use std::sync::{Mutex, MutexGuard};

const INSPECTED_METRIC: &str = "obey_api_served_model_inspected_total";
const MISMATCH_METRIC: &str = "obey_api_served_model_mismatch_total";
const UNKNOWN_METRIC: &str = "obey_api_served_model_unknown_total";
const INSPECTED_HELP: &str = "Upstream attempts whose served-model claim matched the dispatched model";
const MISMATCH_HELP: &str = "Upstream attempts whose served-model claim failed the attestation comparison rule (includes attempts masked by a successful failover)";
const UNKNOWN_HELP: &str = "Upstream attempts that produced a response with no observable served-model claim";
const MAX_PROVIDER_LABEL_BYTES: usize = 64;
const MAX_MODEL_LABEL_BYTES: usize = 128;
const MAX_SERIES_PER_METRIC: usize = 4096;

/// `(metric name, HELP text)` for every exposed family, in the fixed
/// exposition order: inspected, mismatch, unknown.
const FAMILIES: [(&str, &str); 3] = [
    (INSPECTED_METRIC, INSPECTED_HELP),
    (MISMATCH_METRIC, MISMATCH_HELP),
    (UNKNOWN_METRIC, UNKNOWN_HELP),
];

/// Bounded label set: (provider, model).
type CounterKey = (String, String);

#[derive(Debug, Default)]
struct ServedModelState {
    inspected: BTreeMap<CounterKey, u64>,
    mismatch: BTreeMap<CounterKey, u64>,
    unknown: BTreeMap<CounterKey, u64>,
}

/// Mutually exclusive outcome of one upstream attempt's served-model
/// inspection (design D3): exactly one counter increments per attempt
/// that produces a response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServedModelOutcome {
    /// The claim matched the dispatched model per the D5 rule.
    Inspected,
    /// A non-empty claim failed the D5 rule.
    Mismatch,
    /// The attempt produced a response with no observable claim.
    Unknown,
}

/// Thread-safe, best-effort recorder for served-model attestation
/// outcomes, keyed by `(provider, model)`.
#[derive(Debug, Default)]
pub struct ServedModelMetrics {
    state: Mutex<ServedModelState>,
}

impl ServedModelMetrics {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record exactly one outcome for an attempt. Invalid labels are discarded.
    pub fn record(&self, provider: &str, model: &str, outcome: ServedModelOutcome) {
        let Some((provider, model)) = validated_labels(provider, model) else {
            return;
        };

        let mut state = self.lock_state();
        let counters = match outcome {
            ServedModelOutcome::Inspected => &mut state.inspected,
            ServedModelOutcome::Mismatch => &mut state.mismatch,
            ServedModelOutcome::Unknown => &mut state.unknown,
        };
        let key = (provider, model);
        if let Some(count) = counters.get_mut(&key) {
            *count = count.saturating_add(1);
        } else if counters.len() < MAX_SERIES_PER_METRIC {
            counters.insert(key, 1);
        }
    }

    /// Append deterministic Prometheus text exposition (sorted by series).
    /// Emits all three families — HELP + TYPE + every non-zero series —
    /// in the fixed order inspected, mismatch, unknown.
    pub fn write_prometheus(&self, out: &mut String) {
        let state = self.lock_state();

        let [inspected, mismatch, unknown] = [&state.inspected, &state.mismatch, &state.unknown];
        for ((name, help), counters) in FAMILIES.iter().zip([inspected, mismatch, unknown]) {
        write_family(out, name, help, counters);
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, ServedModelState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn write_family(
    out: &mut String,
    name: &str,
    help: &str,
    counters: &BTreeMap<CounterKey, u64>,
) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} counter");
    for ((provider, model), count) in counters {
        let _ = writeln!(
            out,
            "{name}{{provider=\"{}\",model=\"{}\"}} {count}",
            escape_prometheus_label(provider),
            escape_prometheus_label(model),
        );
    }
}

fn validated_labels(provider: &str, model: &str) -> Option<(String, String)> {
    if !valid_label(provider, MAX_PROVIDER_LABEL_BYTES)
        || !valid_label(model, MAX_MODEL_LABEL_BYTES)
    {
        return None;
    }

    Some((provider.to_owned(), model.to_owned()))
}

fn valid_label(value: &str, max_bytes: usize) -> bool {
    !value.is_empty() && value.len() <= max_bytes && !value.chars().any(char::is_control)
}

fn escape_prometheus_label(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            _ => escaped.push(character),
        }
    }
    escaped
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counters_increment_exact_matching_series() {
        let metrics = ServedModelMetrics::new();
        metrics.record("electronhub", "glm-5.3:dev", ServedModelOutcome::Inspected);
        metrics.record("electronhub", "glm-5.3:dev", ServedModelOutcome::Inspected);
        metrics.record("electronhub", "glm-5.3:dev", ServedModelOutcome::Mismatch);
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Unknown);

        let mut out = String::new();
        metrics.write_prometheus(&mut out);

        assert!(out.contains(
            "obey_api_served_model_inspected_total{provider=\"electronhub\",model=\"glm-5.3:dev\"} 2\n"
        ));
        assert!(out.contains(
            "obey_api_served_model_mismatch_total{provider=\"electronhub\",model=\"glm-5.3:dev\"} 1\n"
        ));
        assert!(out.contains(
            "obey_api_served_model_unknown_total{provider=\"openai\",model=\"gpt-4o\"} 1\n"
        ));
        assert_eq!(out.matches("model=\"glm-5.3:dev\"} ").count(), 2);
    }

    #[test]
    fn exposition_has_help_and_type_lines_for_all_three_families() {
        let metrics = ServedModelMetrics::new();
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Inspected);

        let mut out = String::new();
        metrics.write_prometheus(&mut out);

        assert!(out.contains(
            "# HELP obey_api_served_model_inspected_total Upstream attempts whose served-model claim matched the dispatched model\n"
        ));
        assert!(out.contains("# TYPE obey_api_served_model_inspected_total counter\n"));
        assert!(out.contains(
            "# HELP obey_api_served_model_mismatch_total Upstream attempts whose served-model claim failed the attestation comparison rule (includes attempts masked by a successful failover)\n"
        ));
        assert!(out.contains("# TYPE obey_api_served_model_mismatch_total counter\n"));
        assert!(out.contains(
            "# HELP obey_api_served_model_unknown_total Upstream attempts that produced a response with no observable served-model claim\n"
        ));
        assert!(out.contains("# TYPE obey_api_served_model_unknown_total counter\n"));
    }

    #[test]
    fn invalid_labels_are_discarded() {
        let metrics = ServedModelMetrics::new();
        metrics.record("", "gpt-4o", ServedModelOutcome::Inspected);
        metrics.record("open\nai", "gpt-4o", ServedModelOutcome::Mismatch);
        metrics.record(
            "openai",
            &"m".repeat(MAX_MODEL_LABEL_BYTES + 1),
            ServedModelOutcome::Unknown,
        );
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Inspected);

        let mut out = String::new();
        metrics.write_prometheus(&mut out);

        assert_eq!(out.matches("obey_api_served_model_inspected_total{").count(), 1);
        assert_eq!(out.matches("obey_api_served_model_mismatch_total{").count(), 0);
        assert_eq!(out.matches("obey_api_served_model_unknown_total{").count(), 0);
        assert!(out.contains("model=\"gpt-4o\"} 1\n"));
    }

    #[test]
    fn exposition_is_escaped_and_sorted() {
        let metrics = ServedModelMetrics::new();
        metrics.record("zeta", "model", ServedModelOutcome::Mismatch);
        metrics.record("acme\"cloud", "path\\model", ServedModelOutcome::Mismatch);

        let mut out = String::new();
        metrics.write_prometheus(&mut out);

        let escaped = "provider=\"acme\\\"cloud\",model=\"path\\\\model\"";
        assert!(out.contains(escaped));
        assert!(out.find(escaped).unwrap() < out.find("provider=\"zeta\"").unwrap());
    }

    #[test]
    fn families_appear_in_fixed_order() {
        let metrics = ServedModelMetrics::new();
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Unknown);
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Inspected);
        metrics.record("openai", "gpt-4o", ServedModelOutcome::Mismatch);

        let mut out = String::new();
        metrics.write_prometheus(&mut out);

        let inspected = out.find("# HELP obey_api_served_model_inspected_total").unwrap();
        let mismatch = out.find("# HELP obey_api_served_model_mismatch_total").unwrap();
        let unknown = out.find("# HELP obey_api_served_model_unknown_total").unwrap();
        assert!(inspected < mismatch && mismatch < unknown);
        assert_eq!(out.matches("# HELP obey_api_served_model_").count(), 3);
        assert_eq!(out.matches("# TYPE obey_api_served_model_").count(), 3);
    }
}
