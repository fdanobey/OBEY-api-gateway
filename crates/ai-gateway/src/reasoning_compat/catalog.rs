//! Runtime reasoning-model catalog (design Component 6).
//!
//! Embeds the generated `scripts/fixtures/reasoning/catalog.json` fixture at
//! compile time and resolves per-model reasoning metadata (family, parameter
//! shape, accepted efforts, aliases) into a [`TargetProfile`].
//!
//! Resolution precedence is config-first so operators can always override
//! generated data:
//!
//! 1. Fields set on [`crate::config::ProviderModel`] (`reasoning_family`,
//!    `reasoning_parameter`, `accepted_efforts`).
//! 2. The catalog entry for the model, when one exists.
//! 3. Name heuristics ([`detect::classify_family`]) and the family's
//!    default parameter shape.
//!
//! Fail-open: malformed or missing fixture data never panics. Invalid
//! entries are skipped with a warning and lookups simply miss, leaving the
//! heuristic fallback in charge.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde::Deserialize;
use serde_json::Value;

use crate::config::ProviderModel;
use crate::reasoning_compat::config::{ReasoningFamily, ReasoningParamShape};
use crate::reasoning_compat::detect;
use crate::reasoning_compat::normalize::{family_default_shape, EffortValue};

/// Raw generated catalog, embedded at compile time.
const RAW: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../scripts/fixtures/reasoning/catalog.json"
));

/// Trailing model-id tags that do not change the underlying model.
const STRIPPED_SUFFIXES: [&str; 4] = [":thinking", "-thinking", ":free", ":extended"];

/// One validated catalog row.
#[derive(Debug, Clone)]
pub struct CatalogEntry {
    /// Normalized lookup key (see [`normalize_key`]).
    pub key: String,
    /// Reasoning family of the model.
    pub family: ReasoningFamily,
    /// Reasoning parameter shape the model accepts.
    pub shape: ReasoningParamShape,
    /// Whether the model rejects requests that omit the reasoning parameter.
    pub mandatory: bool,
    /// Effort the provider applies when the parameter is omitted.
    pub default_effort: Option<EffortValue>,
    /// Effort values the model accepts, in the generator's order.
    pub accepted_efforts: Vec<EffortValue>,
    /// Client efforts the model does not accept, mapped to an accepted one.
    pub effort_aliases: HashMap<EffortValue, EffortValue>,
    /// Upstream model identifier the row was derived from.
    pub source_model_id: String,
}

/// Resolved reasoning metadata for a failover target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetProfile {
    /// Reasoning family of the target.
    pub family: ReasoningFamily,
    /// Reasoning parameter shape the target accepts.
    pub shape: ReasoningParamShape,
    /// Accepted efforts, or `None` when neither config nor catalog constrains them.
    pub accepted_efforts: Option<Vec<EffortValue>>,
    /// Client efforts to remap before emission.
    pub effort_aliases: HashMap<EffortValue, EffortValue>,
    /// Whether the reasoning parameter must be present.
    pub mandatory: bool,
    /// Effort to apply when the client sent none.
    pub default_effort: Option<EffortValue>,
}

/// Unvalidated serde view of one fixture row.
#[derive(Deserialize)]
struct RawEntry {
    #[serde(default, rename = "match")]
    match_key: Option<String>,
    #[serde(default)]
    family: Option<ReasoningFamily>,
    #[serde(default)]
    shape: Option<ReasoningParamShape>,
    #[serde(default)]
    mandatory: bool,
    #[serde(default)]
    default_effort: Option<Value>,
    #[serde(default)]
    accepted_efforts: Vec<Value>,
    #[serde(default)]
    effort_aliases: HashMap<Value, Value>,
    #[serde(default)]
    source_model_id: String,
}

/// Unvalidated serde view of the fixture document.
#[derive(Deserialize)]
struct RawCatalog {
    #[serde(default)]
    models: Vec<Value>,
}

/// Parse the embedded fixture into a key-sorted table. Runs once.
fn build_table() -> Vec<CatalogEntry> {
    let doc: RawCatalog = match serde_json::from_str(RAW) {
        Ok(doc) => doc,
        Err(err) => {
            tracing::warn!(error = %err, "reasoning catalog fixture is unparseable; using an empty table");
            return Vec::new();
        }
    };

    let mut table = Vec::new();
    for raw in doc.models {
        let key_summary = raw
            .get("match")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .unwrap_or_default();
        match parse_entry(raw) {
            Ok(entry) => table.push(entry),
            Err(reason) => tracing::warn!(
                model = %key_summary,
                reason = %reason,
                "skipping invalid reasoning catalog entry"
            ),
        }
    }

 table.sort_by(|a, b| a.key.cmp(&b.key));
 let duplicates: Vec<&str> = table
 .windows(2)
 .filter(|pair| pair[0].key == pair[1].key)
 .map(|pair| pair[0].key.as_str())
 .collect();
 if !duplicates.is_empty() {
 tracing::warn!(
 count = duplicates.len(),
 keys = ?&duplicates[..duplicates.len().min(10)],
 "duplicate reasoning catalog keys; all but the first row are dropped"
 );
 }
 table.dedup_by(|a, b| a.key == b.key);
 table
}

/// Validate and convert one fixture row.
fn parse_entry(raw: Value) -> Result<CatalogEntry, String> {
    let raw: RawEntry =
        serde_json::from_value(raw).map_err(|err| format!("unparseable entry: {err}"))?;

 let key = raw
 .match_key
 .map(|m| normalize_key_with_openrouter_prefix(&m))
 .filter(|k| !k.is_empty())
        .ok_or_else(|| "missing match key".to_string())?;
    let family = raw.family.ok_or_else(|| "missing or unknown family".to_string())?;
    let shape = raw.shape.ok_or_else(|| "missing or unknown shape".to_string())?;

 if raw.accepted_efforts.is_empty() {
 return Err("empty accepted_efforts".to_string());
 }
 let mut accepted_efforts = Vec::with_capacity(raw.accepted_efforts.len());
 for value in &raw.accepted_efforts {
 let Some(effort) = parse_effort(value) else {
 return Err(format!("unparseable accepted effort: {value}"));
 };
 accepted_efforts.push(effort);
 }

 let mut alias_pairs: Vec<(Value, Value)> = raw.effort_aliases.into_iter().collect();
 alias_pairs.sort_by(|a, b| a.0.to_string().cmp(&b.0.to_string()));
 let mut effort_aliases = HashMap::new();
 for (from, to) in alias_pairs {
        let (Some(from), Some(to)) = (parse_effort(&from), parse_effort(&to)) else {
            return Err("unparseable effort alias".to_string());
        };
        if !accepted_efforts.contains(&to) {
            return Err(format!(
                "alias target {} is not in accepted_efforts",
                to.as_str()
            ));
        }
        effort_aliases.insert(from, to);
    }

    let default_effort = raw.default_effort.as_ref().and_then(parse_effort);

    Ok(CatalogEntry {
        key,
        family,
        shape,
        mandatory: raw.mandatory,
        default_effort,
        accepted_efforts,
        effort_aliases,
        source_model_id: raw.source_model_id,
    })
}

/// Parse an effort held as a JSON string; non-strings yield `None`.
fn parse_effort(value: &Value) -> Option<EffortValue> {
    value.as_str().and_then(EffortValue::parse)
}

/// The validated, key-sorted catalog table.
fn table() -> &'static [CatalogEntry] {
    static TABLE: OnceLock<Vec<CatalogEntry>> = OnceLock::new();
    TABLE.get_or_init(build_table)
}

/// Normalize a model id into a catalog lookup key.
///
/// Rule, applied in order:
/// 1. Trim and lowercase.
/// 2. Strip a leading `openrouter/` namespace.
/// 3. Strip any trailing `:thinking`, `-thinking`, `:free` or `:extended`
/// tag (repeatedly, e.g. `m:free:thinking`).
/// 4. Strip from the last `:` onward when the text after it contains no `/`
/// (a provider tag such as `:online`), repeatedly. A segment containing a
/// `/` is a namespaced model and is kept, so `hf:zai-org/glm-5.3` stays
/// intact.
/// 5. Strip the trailing tags from step 3 again.
///
/// Dots are never rewritten: `zai.glm-5.2` stays `zai.glm-5.2` and may miss
/// the catalog, which is acceptable because the caller falls back to name
/// heuristics.
pub fn normalize_key(model_id: &str) -> String {
    single_allocation_normalized(model_id, true)
}

/// Normalize a model id like [`normalize_key`], but keep a leading
/// `openrouter/` namespace so fixture rows that carry the prefix can be
/// matched exactly.
pub fn normalize_key_with_openrouter_prefix(model_id: &str) -> String {
    single_allocation_normalized(model_id, false)
}

/// Lowercase once, then strip tags by moving offsets inside that buffer.
fn single_allocation_normalized(model_id: &str, strip_openrouter: bool) -> String {
    let mut key = model_id.trim().to_lowercase();
    let start = if strip_openrouter && key.starts_with("openrouter/") {
        "openrouter/".len()
    } else {
        0
    };
    let len = normalize_lower(&key[start..]).len();
    if start > 0 {
        key.drain(..start);
    }
    key.truncate(len);
    key
}

fn normalize_lower(key: &str) -> &str {
    strip_provider_tags(strip_tags(key))
}

/// Remove every trailing tag listed in [`STRIPPED_SUFFIXES`].
fn strip_tags(mut key: &str) -> &str {
    loop {
        match STRIPPED_SUFFIXES
            .iter()
            .find_map(|suffix| key.strip_suffix(suffix))
        {
            Some(rest) => key = rest,
            None => return key,
        }
    }
}

/// Remove trailing `:tag` segments whose tail contains no `/`.
fn strip_provider_tags(mut key: &str) -> &str {
    loop {
        match key.rfind(':') {
            Some(pos) if !key[pos + 1..].contains('/') => key = &key[..pos],
            _ => return key,
        }
    }
}

/// Look up a model id in the embedded catalog.
///
/// The id is normalized with [`normalize_key_with_openrouter_prefix`] first
/// so fixture rows that keep the `openrouter/` namespace win, then with
/// [`normalize_key`] (prefix stripped). A miss returns `None` and leaves
/// classification to the caller's heuristics.
pub fn lookup(model_id: &str) -> Option<&'static CatalogEntry> {
    let prefixed = normalize_key_with_openrouter_prefix(model_id);
    if let Ok(idx) = table().binary_search_by(|entry| entry.key.cmp(&prefixed)) {
        return Some(&table()[idx]);
    }
    let key = normalize_key(model_id);
    table()
        .binary_search_by(|entry| entry.key.cmp(&key))
        .ok()
        .map(|idx| &table()[idx])
}

/// Resolve the reasoning [`TargetProfile`] for a provider model.
///
/// Config wins over the catalog, and the catalog wins over name heuristics.
/// When config sets `reasoning_family` without `reasoning_parameter`, the
/// shape is the family's default rather than the catalog's, because the
/// shape derives from the family. A config `accepted_efforts` list
/// replaces the catalog list wholesale, so catalog aliases are dropped
/// for that case; otherwise aliases that would map to an effort the
/// effective accepted list excludes are dropped.
///
/// An `openrouter/…` model id whose catalog row was matched only through the
/// prefix-stripped fallback ignores the catalog entirely: the long-standing
/// `openrouter/*` → OpenRouter heuristic (reasoning `max_tokens` shape) wins
/// so existing OpenRouter-prefixed configs keep their emitted parameters.
pub fn resolve_target_profile(provider_model: &ProviderModel) -> TargetProfile {
    let entry = lookup(&provider_model.model).filter(|entry| {
        !(provider_model.model.to_lowercase().starts_with("openrouter/")
            && !entry.key.starts_with("openrouter/"))
    });
    let configured_family = provider_model.reasoning_family;

    let family = configured_family
        .or_else(|| entry.map(|e| e.family))
        .unwrap_or_else(|| detect::classify_family(&provider_model.model));

    let shape = provider_model.reasoning_parameter.unwrap_or_else(|| {
        if configured_family.is_some() {
            family_default_shape(family)
        } else {
            entry.map_or_else(|| family_default_shape(family), |e| e.shape)
        }
    });

    let configured_efforts = provider_model
        .accepted_efforts
        .as_ref()
        .map(|efforts| {
            efforts
                .iter()
                .filter_map(|effort| EffortValue::parse(effort))
                .collect::<Vec<_>>()
        })
        .filter(|efforts| !efforts.is_empty());
 let accepted_efforts = configured_efforts.or_else(|| entry.map(|e| e.accepted_efforts.clone()));

 let effort_aliases = if provider_model.accepted_efforts.as_ref().is_some_and(|efforts| !efforts.is_empty())
 {
 HashMap::new()
 } else {
 entry
 .map(|e| e.effort_aliases.clone())
 .unwrap_or_default()
 .into_iter()
 .filter(|(_, to)| accepted_efforts.as_ref().is_none_or(|efforts| efforts.contains(to)))
 .collect()
 };

    TargetProfile {
        family,
        shape,
        accepted_efforts,
        effort_aliases,
        mandatory: entry.map_or(false, |e| e.mandatory),
        default_effort: entry.and_then(|e| e.default_effort),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider_model(
        model: &str,
        family: Option<ReasoningFamily>,
        shape: Option<ReasoningParamShape>,
        accepted_efforts: Option<Vec<String>>,
    ) -> ProviderModel {
        ProviderModel {
            weight: 1,
            provider: "test".to_string(),
            model: model.to_string(),
            cost_per_million_input_tokens: 3.0,
            cost_per_million_output_tokens: 5.0,
            priority: 100,
            structured_output_passthrough: None,
            tier: None,
            context_window: 0,
            specializations: Vec::new(),
            cost_per_million_cache_read_input_tokens: None,
            cost_per_million_cache_creation_input_tokens: None,
            cache_min_tokens: None,
            cache_support: None,
            cost_per_million_reasoning_tokens: None,
            reasoning_family: family,
            reasoning_parameter: shape,
            accepted_efforts,
            deprecation_date: None,
            replacement_model: None,
        }
    }

    fn efforts(values: &[EffortValue]) -> Option<Vec<EffortValue>> {
        Some(values.to_vec())
    }

    #[test]
    fn normalize_key_matrix() {
        assert_eq!(normalize_key("z-ai/glm-5.2:thinking"), "z-ai/glm-5.2");
        assert_eq!(normalize_key("zai.glm-5.2"), "zai.glm-5.2");
        assert_eq!(normalize_key("openrouter/z-ai/glm-5.2:free"), "z-ai/glm-5.2");
        assert_eq!(normalize_key("Z-AI/GLM-5.2"), "z-ai/glm-5.2");
        assert_eq!(normalize_key("gpt-5"), "gpt-5");
        assert_eq!(normalize_key("  GPT-5.2  "), "gpt-5.2");
        assert_eq!(normalize_key("hf:zai-org/glm-5.3"), "hf:zai-org/glm-5.3");
        assert_eq!(normalize_key("some-model:online"), "some-model");
        assert_eq!(normalize_key("some-model-thinking"), "some-model");
        assert_eq!(normalize_key("m:free:thinking"), "m");
    }

    #[test]
    fn lookup_hits_normalized_variants() {
        assert_eq!(lookup("z-ai/glm-5.2").map(|e| e.key.as_str()), Some("z-ai/glm-5.2"));
        assert_eq!(
            lookup("z-ai/glm-5.2:thinking").map(|e| e.key.as_str()),
            Some("z-ai/glm-5.2")
        );
        assert_eq!(lookup("Z-AI/GLM-5.2").map(|e| e.key.as_str()), Some("z-ai/glm-5.2"));
        assert_eq!(
            lookup("openrouter/z-ai/glm-5.2:free").map(|e| e.key.as_str()),
            Some("z-ai/glm-5.2")
        );
        assert!(lookup("definitely-not-a-model-xyz").is_none());
    }

    #[test]
    fn table_is_sorted_and_distinct() {
        let table = table();
        assert!(!table.is_empty());
        assert!(table.windows(2).all(|pair| pair[0].key < pair[1].key));
        assert!(table
            .iter()
            .all(|entry| entry.key == normalize_key_with_openrouter_prefix(&entry.key)));
    }

    #[test]
    fn glm_entry_fields() {
        let entry = lookup("z-ai/glm-5.2").expect("GLM catalog entry exists");
        assert_eq!(entry.family, ReasoningFamily::OpenAIReasoning);
        assert_eq!(entry.shape, ReasoningParamShape::ReasoningEffort);
        assert!(entry.mandatory);
        assert_eq!(entry.default_effort, Some(EffortValue::Max));
        for effort in [EffortValue::High, EffortValue::Max, EffortValue::None] {
            assert!(entry.accepted_efforts.contains(&effort));
        }
        assert_eq!(
            entry.effort_aliases.get(&EffortValue::Low),
            Some(&EffortValue::High)
        );
    }

    #[test]
    fn profile_catalog_beats_heuristics() {
        let profile = resolve_target_profile(&provider_model("z-ai/glm-5.2", None, None, None));
        assert_eq!(profile.family, ReasoningFamily::OpenAIReasoning);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningEffort);
        assert_eq!(
            profile.accepted_efforts,
            efforts(&[EffortValue::None, EffortValue::High, EffortValue::Max])
        );
        assert!(profile.mandatory);
        assert_eq!(profile.default_effort, Some(EffortValue::Max));
        assert_eq!(
            profile.effort_aliases.get(&EffortValue::XHigh),
            Some(&EffortValue::Max)
        );
    }

    #[test]
    fn profile_openrouter_prefix_keeps_heuristic_shape() {
        let profile = resolve_target_profile(&provider_model(
            "openrouter/z-ai/glm-5.2:free",
            None,
            None,
            None,
        ));
        assert_eq!(profile.family, ReasoningFamily::OpenRouter);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningMaxTokens);
        assert_eq!(profile.accepted_efforts, None);
        assert!(profile.effort_aliases.is_empty());
        assert!(!profile.mandatory);
        assert_eq!(profile.default_effort, None);

        let profile = resolve_target_profile(&provider_model("z-ai/glm-5.2:thinking", None, None, None));
        assert_eq!(profile.family, ReasoningFamily::OpenAIReasoning);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningEffort);
        assert_eq!(
            profile.accepted_efforts,
            efforts(&[EffortValue::None, EffortValue::High, EffortValue::Max])
        );
    }

    #[test]
    fn profile_config_family_beats_catalog() {
        let profile = resolve_target_profile(&provider_model(
            "z-ai/glm-5.2",
            Some(ReasoningFamily::OpenRouter),
            None,
            None,
        ));
        assert_eq!(profile.family, ReasoningFamily::OpenRouter);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningMaxTokens);
    }

    #[test]
    fn profile_config_shape_beats_catalog() {
        let profile = resolve_target_profile(&provider_model(
            "z-ai/glm-5.2",
            None,
            Some(ReasoningParamShape::ReasoningMaxTokens),
            None,
        ));
        assert_eq!(profile.family, ReasoningFamily::OpenAIReasoning);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningMaxTokens);
    }

#[test]
fn profile_config_accepted_efforts_beats_catalog() {
    let profile = resolve_target_profile(&provider_model(
        "z-ai/glm-5.2",
        None,
        None,
        Some(vec!["low".to_string(), "bogus".to_string()]),
    ));
    assert_eq!(profile.accepted_efforts, efforts(&[EffortValue::Low]));
    assert!(profile.effort_aliases.is_empty());
}

#[test]
fn profile_config_accepted_efforts_clears_catalog_aliases() {
    let profile = resolve_target_profile(&provider_model(
        "z-ai/glm-5.2",
        None,
        None,
        Some(vec!["low".to_string(), "high".to_string()]),
    ));
    assert_eq!(
        profile.accepted_efforts,
        efforts(&[EffortValue::Low, EffortValue::High])
    );
    assert!(
        profile.effort_aliases.is_empty(),
        "config accepted_efforts replaces the catalog list, so catalog aliases must not leak"
    );
}

    #[test]
    fn profile_unparseable_config_efforts_fall_back_to_catalog() {
        let profile = resolve_target_profile(&provider_model(
            "z-ai/glm-5.2",
            None,
            None,
            Some(vec!["bogus".to_string()]),
        ));
        assert_eq!(
            profile.accepted_efforts,
            efforts(&[EffortValue::None, EffortValue::High, EffortValue::Max])
        );
    }

    #[test]
    fn profile_heuristics_for_unknown_model() {
        let profile = resolve_target_profile(&provider_model("definitely-not-a-model-xyz", None, None, None));
        assert_eq!(profile.family, ReasoningFamily::None);
        assert_eq!(profile.shape, ReasoningParamShape::None);
        assert_eq!(profile.accepted_efforts, None);
        assert!(profile.effort_aliases.is_empty());
        assert!(!profile.mandatory);
        assert_eq!(profile.default_effort, None);

        let profile = resolve_target_profile(&provider_model("some-grok-9", None, None, None));
        assert_eq!(profile.family, ReasoningFamily::XAI);
        assert_eq!(profile.shape, ReasoningParamShape::ReasoningEffort);
    }

    #[test]
 fn invalid_entries_are_skipped() {
 let cases = [
 (
 serde_json::json!({"match":"a"}),
 "missing or unknown family",
 ),
 (
 serde_json::json!({"match":"a","family":"nope","shape":"reasoning_effort"}),
 "unparseable entry:",
 ),
 (
 serde_json::json!({"match":"a","family":"xai","shape":"nope"}),
 "unparseable entry:",
 ),
            (
                serde_json::json!({"match":"a","family":"xai","shape":"reasoning_effort","accepted_efforts":[]}),
                "empty accepted_efforts",
            ),
            (
                serde_json::json!({"match":"a","family":"xai","shape":"reasoning_effort","accepted_efforts":["low","bogus"]}),
                "unparseable accepted effort:",
            ),
            (
                serde_json::json!({"match":"a","family":"xai","shape":"reasoning_effort","accepted_efforts":["low"],"effort_aliases":{"high":"max"}}),
                "alias target max is not in accepted_efforts",
            ),
        ];
 for (raw, reason) in cases {
 if reason.ends_with(':') {
 assert!(parse_entry(raw).unwrap_err().starts_with(reason));
 } else {
 assert_eq!(parse_entry(raw).unwrap_err(), reason);
 }
 }
        assert!(lookup("a").is_none());
    }

    #[test]
    fn valid_entry_converts() {
        let entry = parse_entry(serde_json::json!({
            "match":"A-Model:thinking",
            "family":"xai",
            "shape":"reasoning_effort",
            "mandatory":true,
            "default_effort":"high",
            "accepted_efforts":["low","high"],
            "effort_aliases":{"medium":"high"},
            "source_model_id":"src"
        }))
        .expect("entry parses");
        assert_eq!(entry.key, "a-model");
        assert_eq!(entry.source_model_id, "src");
        assert_eq!(entry.accepted_efforts, vec![EffortValue::Low, EffortValue::High]);
        assert_eq!(entry.default_effort, Some(EffortValue::High));
    }
}
