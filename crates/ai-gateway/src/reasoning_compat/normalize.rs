//! Reasoning-parameter normalization between provider families (design
//! Component 3).
//!
//! Converts whatever reasoning parameter the client sent — OpenAI-style
//! `reasoning_effort`, Anthropic manual `thinking: {type:"enabled",
//! budget_tokens}`, Anthropic adaptive `thinking: {type:"adaptive"}` (with
//! `output_config.effort`), or OpenRouter-style `reasoning: {max_tokens}` —
//! into the single parameter shape the resolved target model accepts.
//!
//! Pipeline position: the router reads the client spec from the cloned
//! outgoing request with [`read_client_spec`] once, then calls
//! [`emit_for_target`] per failover attempt so every attempt carries the
//! correct parameter shape for its own target family.
//!
//! Normalization rules (requirements 3.1-3.8):
//!
//! | Target shape            | Emitted parameter                                            |
//! |-------------------------|--------------------------------------------------------------|
//! | Anthropic manual        | `thinking: {type:"enabled", budget_tokens:N}` (N >= 1024 and < `max_tokens`, raising `max_tokens` to N+1 when needed) |
//! | Anthropic adaptive      | `thinking: {type:"adaptive"}` + `output_config.effort` — NEVER `type:"enabled"` (400 on Claude 4.7+) |
//! | OpenRouter              | `reasoning: {max_tokens: N}`                                 |
//! | OpenAI / xAI            | `reasoning_effort: "minimal|low|medium|high|xhigh"`          |
//! | No reasoning support    | all reasoning parameters removed                             |
//!
//! Effort→budget uses the configurable [`EffortBudgetMap`] (defaults
//! 1024/2048/8192/16384/32768). Budget→effort uses the inverse rule: the
//! nearest effort whose mapped budget is <= the value (falling back to
//! `minimal` when the value is below every mapped budget).
//!
//! Sampling parameters (`temperature`, `top_p`, `top_k`) are dropped when
//! Anthropic thinking parameters are emitted; Anthropic rejects them
//! combined with thinking (requirement 3.8).
//!
//! No-injection rule: when the client sent no reasoning parameter, nothing
//! is injected for any target (requirement 3.7) — except when the resolved
//! catalog profile marks the parameter mandatory and names a default
//! effort (requirement 4.5).

use crate::config::ProviderModel;
use crate::models::openai::OpenAIRequest;
use crate::reasoning_compat::catalog::{self, TargetProfile};
use crate::reasoning_compat::config::{
 Effort, EffortBudgetMap, ReasoningCompatConfig, ReasoningFamily, ReasoningParamShape,
 MIN_REASONING_BUDGET_TOKENS,
};
use serde_json::{json, Value};

/// What the client asked for, in family-neutral form.
///
/// Captures any of the three input shapes ([`read_client_spec`]):
/// - `reasoning_effort: "high"` → `effort: Some(High)`
/// - `thinking: {type:"enabled", budget_tokens: N}` → `budget: Some(N)`
/// - `thinking: {type:"adaptive"}` (+ `output_config.effort`) → `adaptive:
///   true` (and `effort` when the effort level was sent)
/// - `reasoning: {max_tokens: N}` → `budget: Some(N)`
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningSpec {
    /// Client effort level (from `reasoning_effort`, `output_config.effort`,
    /// or `reasoning.effort`).
    pub effort: Option<Effort>,
    /// The raw requested effort in the full vocabulary, including `max`
    /// and `none`, which the legacy [`Effort`] enum cannot represent.
    pub effort_value: Option<EffortValue>,
    /// Client token budget (from `thinking.budget_tokens` or
    /// `reasoning.max_tokens`).
    pub budget: Option<u32>,
    /// Client explicitly requested Anthropic adaptive thinking.
    pub adaptive: bool,
    /// Client explicitly sent `reasoning_effort: "none"` (reasoning off).
    pub explicit_none: bool,
}

impl ReasoningSpec {
    /// True when the client sent no reasoning parameter at all.
    pub fn is_empty(&self) -> bool {
        self.effort.is_none()
            && self.effort_value.is_none()
            && self.budget.is_none()
            && !self.adaptive
            && !self.explicit_none
    }
}

/// Reasoning effort vocabulary spanning every documented spelling, from
/// `none` (reasoning off) through `max`.
///
/// Ordinal order: `None < Minimal < Low < Medium < High < XHigh < Max`
/// (see [`EffortValue::ordinal`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EffortValue {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
}

impl EffortValue {
    /// All effort values in ascending ordinal order.
    pub const ALL: [EffortValue; 7] = [
        EffortValue::None,
        EffortValue::Minimal,
        EffortValue::Low,
        EffortValue::Medium,
        EffortValue::High,
        EffortValue::XHigh,
        EffortValue::Max,
    ];

    /// Parse an effort string (case-insensitive, whitespace-trimmed).
    /// Accepts exactly the seven documented spellings; anything else
    /// yields `None`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "none" => Some(EffortValue::None),
            "minimal" => Some(EffortValue::Minimal),
            "low" => Some(EffortValue::Low),
            "medium" => Some(EffortValue::Medium),
            "high" => Some(EffortValue::High),
            "xhigh" => Some(EffortValue::XHigh),
            "max" => Some(EffortValue::Max),
            _ => None,
        }
    }

    /// Canonical lowercase spelling of this effort value.
    pub fn as_str(&self) -> &'static str {
        match self {
            EffortValue::None => "none",
            EffortValue::Minimal => "minimal",
            EffortValue::Low => "low",
            EffortValue::Medium => "medium",
            EffortValue::High => "high",
            EffortValue::XHigh => "xhigh",
            EffortValue::Max => "max",
        }
    }

    /// Ascending position of this value: `0..=6` in the order
    /// `None < Minimal < Low < Medium < High < XHigh < Max`.
    pub fn ordinal(self) -> u8 {
        match self {
            EffortValue::None => 0,
            EffortValue::Minimal => 1,
            EffortValue::Low => 2,
            EffortValue::Medium => 3,
            EffortValue::High => 4,
            EffortValue::XHigh => 5,
            EffortValue::Max => 6,
        }
    }
}

impl std::fmt::Display for EffortValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Map a requested effort onto the set a target model accepts.
///
/// Resolution order:
/// 1. Exact match in `accepted` — returned unchanged.
/// 2. `aliases` entry whose target is itself accepted — returned as-is,
///    unless the request is thinking-on and the alias targets `None`.
/// 3. Nearest ordinal at-or-below the request; when the request is below
/// every accepted value, the nearest above.
/// 4. Thinking-on guard: a request of `minimal..=max` never lands on
/// `None`, neither via an alias nor via ordinal mapping; it is raised to
/// the lowest accepted thinking-on value instead. An accepted set
/// containing only `None` still yields `None` (unavoidable).
///
/// An empty `accepted` set fails open and returns `requested` unchanged.
pub fn map_effort_to_accepted(
    requested: EffortValue,
    accepted: &[EffortValue],
    aliases: &std::collections::HashMap<EffortValue, EffortValue>,
) -> EffortValue {
    if accepted.is_empty() {
        return requested;
    }
    if accepted.contains(&requested) {
        return requested;
    }
    if let Some(target) = aliases.get(&requested) {
        if accepted.contains(target) && !(requested != EffortValue::None && *target == EffortValue::None)
        {
            return *target;
        }
    }

    let mut selected = nearest_by_ordinal(requested, accepted);
    if requested != EffortValue::None && selected == EffortValue::None {
        if let Some(lowest_thinking) = accepted
            .iter()
            .copied()
            .filter(|value| *value != EffortValue::None)
            .min_by_key(|value| value.ordinal())
        {
            selected = lowest_thinking;
        }
    }
    selected
}

/// Nearest accepted value by ordinal: highest at-or-below the request,
/// otherwise lowest above it. Returns `requested` only when `accepted`
/// is empty (callers guard that case first).
fn nearest_by_ordinal(requested: EffortValue, accepted: &[EffortValue]) -> EffortValue {
    accepted
        .iter()
        .copied()
        .filter(|value| value.ordinal() <= requested.ordinal())
        .max_by_key(|value| value.ordinal())
        .or_else(|| {
            accepted
                .iter()
                .copied()
                .filter(|value| value.ordinal() > requested.ordinal())
                .min_by_key(|value| value.ordinal())
        })
        .unwrap_or(requested)
}

/// The effort a legacy [`Effort`] level denotes in the full vocabulary.
pub(crate) fn effort_value(effort: Effort) -> EffortValue {
 match effort {
 Effort::Minimal => EffortValue::Minimal,
 Effort::Low => EffortValue::Low,
 Effort::Medium => EffortValue::Medium,
 Effort::High => EffortValue::High,
 Effort::XHigh => EffortValue::XHigh,
 }
}

/// Outcome of normalizing reasoning parameters for one target attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormalizeReport {
 /// Shape emitted: `"reasoning_effort"`, `"thinking_enabled"`,
 /// `"thinking_adaptive"`, `"reasoning_max_tokens"`, or `"none"`.
 pub emitted_shape: &'static str,
 /// A budget below the Anthropic 1024 floor was clamped up.
 pub clamped: bool,
 /// Conflicting sampling parameters (temperature/top_p/top_k) were
 /// dropped for an Anthropic thinking attempt.
 pub sampling_dropped: bool,
 /// `max_tokens` was raised above the emitted thinking budget.
 pub max_tokens_raised: bool,
 /// The client's requested effort was remapped onto the target's accepted
 /// set: `(requested, emitted)`.
 pub effort_mapped: Option<(EffortValue, EffortValue)>,
 /// The mandatory default effort was injected because the client sent no
 /// reasoning parameter.
 pub effort_defaulted: bool,
}

impl NormalizeReport {
 /// Report for an attempt where no reasoning parameter was emitted.
 fn none() -> Self {
 Self {
 emitted_shape: "none",
 clamped: false,
 sampling_dropped: false,
 max_tokens_raised: false,
 effort_mapped: None,
 effort_defaulted: false,
 }
 }
}

/// Read the client's reasoning parameter from the outgoing request.
///
/// Precedence: the `thinking` object (the most explicit carrier) wins;
/// otherwise `reasoning_effort`; otherwise the OpenRouter `reasoning`
/// object. Unparseable values (unknown effort strings, missing numbers)
/// yield an empty spec, which [`emit_for_target`] treats as no-op
/// passthrough.
pub fn read_client_spec(outgoing: &OpenAIRequest) -> ReasoningSpec {
    let mut spec = ReasoningSpec {
        effort: None,
        effort_value: None,
        budget: None,
        adaptive: false,
        explicit_none: false,
    };

    if let Some(thinking) = outgoing.extra.get("thinking").and_then(Value::as_object) {
        match thinking.get("type").and_then(Value::as_str) {
            Some("enabled") => {
                spec.budget = json_u32(thinking.get("budget_tokens"));
                return spec;
            }
            Some("adaptive") => {
                spec.adaptive = true;
                if let Some(value) = outgoing
                    .extra
                    .get("output_config")
                    .and_then(Value::as_object)
                    .and_then(|config| config.get("effort"))
                    .and_then(Value::as_str)
                    .and_then(EffortValue::parse)
                {
                    spec.effort_value = Some(value);
                    spec.effort = Effort::parse(value.as_str());
                    spec.explicit_none = value == EffortValue::None;
                }
                return spec;
            }
            _ => {}
        }
    }

    if let Some(value) = outgoing
        .extra
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(EffortValue::parse)
    {
        spec.effort_value = Some(value);
        spec.effort = Effort::parse(value.as_str());
        spec.explicit_none = value == EffortValue::None;
        return spec;
    }

    if let Some(reasoning) = outgoing.extra.get("reasoning").and_then(Value::as_object) {
        spec.budget = json_u32(reasoning.get("max_tokens"));
        if let Some(value) = reasoning
            .get("effort")
            .and_then(Value::as_str)
            .and_then(EffortValue::parse)
        {
            spec.effort_value = Some(value);
            spec.effort = Effort::parse(value.as_str());
            spec.explicit_none = value == EffortValue::None;
        }
    }

    spec
}

/// Normalize the client's reasoning spec into the parameter shape the
/// target model accepts.
///
/// Target resolution follows the catalog precedence: configured
/// `reasoning_family` / `reasoning_parameter` / `accepted_efforts` win,
/// then the catalog entry for the model, then name heuristics
/// ([`crate::reasoning_compat::detect::classify_family`]) with the
/// family-derived default shape.
///
/// Empty spec → nothing is emitted and nothing is removed (no-injection
/// rule, requirement 3.7), unless the resolved profile marks the parameter
/// mandatory with a default effort (requirement 4.5). Budget violations
/// are clamped and logged via `tracing::debug!`, never forwarded
/// (requirement 3.6).
pub fn emit_for_target(
 outgoing: &mut OpenAIRequest,
 spec: ReasoningSpec,
 target: &ProviderModel,
 cfg: &ReasoningCompatConfig,
) -> NormalizeReport {
 let profile = catalog::resolve_target_profile(target);

 if spec.is_empty() {
 return inject_mandatory_default(outgoing, &profile);
 }

 match profile.shape {
 ReasoningParamShape::ReasoningEffort => {
 emit_reasoning_effort(outgoing, spec, cfg, &profile)
 }
 ReasoningParamShape::ThinkingBudget => emit_thinking_budget(outgoing, spec, cfg),
 ReasoningParamShape::Adaptive => emit_adaptive(outgoing, spec),
 ReasoningParamShape::ReasoningMaxTokens => emit_reasoning_max_tokens(outgoing, spec, cfg),
 ReasoningParamShape::None => {
 log_dropped_spec(outgoing, target);
 remove_reasoning_params(outgoing, ReasoningParamShape::None);
 NormalizeReport::none()
 }
 }
}

/// Mandatory-default injection (requirement 4.5): when the client sent no
/// reasoning parameter and the resolved profile both requires the
/// parameter and names a default effort, emit that default (mapped onto
/// the accepted set when one is constrained). Anything else leaves the
/// request untouched. ThinkingBudget and ReasoningMaxTokens shapes are
/// skipped: they have no effort vocabulary semantics. A `none` default is
/// skipped when the effective accepted list excludes `none`, because
/// raising it to a thinking-on effort would turn reasoning on against the
/// catalog's stated default.
fn inject_mandatory_default(
    outgoing: &mut OpenAIRequest,
    profile: &TargetProfile,
) -> NormalizeReport {
    if profile.shape != ReasoningParamShape::ReasoningEffort
        && profile.shape != ReasoningParamShape::Adaptive
    {
        return NormalizeReport::none();
    }
    let Some(default_effort) = profile.default_effort else {
        return NormalizeReport::none();
    };
    if !profile.mandatory {
        return NormalizeReport::none();
    }
    if default_effort == EffortValue::None
        && profile
            .accepted_efforts
            .as_ref()
            .is_some_and(|efforts| !efforts.contains(&EffortValue::None))
    {
        tracing::debug!(
            default_effort = %default_effort,
            "mandatory default none is not accepted by the target; skipping injection"
        );
        return NormalizeReport::none();
    }

    let emitted = match &profile.accepted_efforts {
        Some(list) => map_effort_to_accepted(default_effort, list, &profile.effort_aliases),
        None => default_effort,
    };
    match profile.shape {
        ReasoningParamShape::Adaptive => {
            outgoing
                .extra
                .insert("thinking".to_string(), json!({"type": "adaptive"}));
            outgoing.extra.insert(
                "output_config".to_string(),
                json!({"effort": emitted.as_str()}),
            );
            let sampling_dropped = drop_sampling_params(outgoing);
            remove_reasoning_params(outgoing, ReasoningParamShape::Adaptive);
            return NormalizeReport {
                emitted_shape: "thinking_adaptive",
                sampling_dropped,
                effort_defaulted: true,
                ..NormalizeReport::none()
            };
        }
        _ => {
            outgoing
                .extra
                .insert("reasoning_effort".to_string(), json!(emitted.as_str()));
            remove_reasoning_params(outgoing, ReasoningParamShape::ReasoningEffort);
        }
    }

    NormalizeReport {
        emitted_shape: "reasoning_effort",
        effort_defaulted: true,
        ..NormalizeReport::none()
    }
}

/// Log a client reasoning spec that is dropped because the target has no
/// reasoning support (requirement 3.5).
fn log_dropped_spec(outgoing: &OpenAIRequest, target: &ProviderModel) {
 let mut dropped: Vec<&str> = Vec::new();
 for key in ["reasoning_effort", "thinking", "reasoning", "output_config"] {
 if outgoing.extra.contains_key(key) {
 dropped.push(key);
 }
 }
 tracing::info!(
 target_model = %target.model,
 dropped = ?dropped,
 "dropping reasoning parameters for a non-reasoning target"
 );
}

/// Default parameter shape for a reasoning family.
pub(crate) fn family_default_shape(family: ReasoningFamily) -> ReasoningParamShape {
    match family {
        ReasoningFamily::AnthropicManual => ReasoningParamShape::ThinkingBudget,
        ReasoningFamily::AnthropicAdaptive => ReasoningParamShape::Adaptive,
        ReasoningFamily::OpenAIReasoning | ReasoningFamily::XAI => {
            ReasoningParamShape::ReasoningEffort
        }
        ReasoningFamily::OpenRouter => ReasoningParamShape::ReasoningMaxTokens,
        ReasoningFamily::DeepSeek | ReasoningFamily::Gemini | ReasoningFamily::None => {
            ReasoningParamShape::None
        }
    }
}

/// Inverse effort lookup: the nearest effort whose mapped budget is <=
/// `budget`; `Effort::Minimal` when `budget` is below every mapped budget.
fn inverse_effort(budget: u32, map: &EffortBudgetMap) -> Effort {
    let mut best: Option<(u32, Effort)> = None;
    for effort in Effort::ALL {
        let effort_budget = map.budget_for(effort);
        if effort_budget <= budget {
            let better = match best {
                Some((best_budget, _)) => effort_budget > best_budget,
                None => true,
            };
            if better {
                best = Some((effort_budget, effort));
            }
        }
    }
    best.map(|(_, effort)| effort).unwrap_or(Effort::Minimal)
}

/// Emit `reasoning_effort: "..."` (OpenAI / xAI targets).
///
/// With a constrained accepted set (catalog entry or config override) the
/// requested effort is mapped onto it first and the remap is recorded in
/// the report (requirement 3.4). An explicit client `none` is emitted as
/// `none` when the target accepts it; on a non-mandatory target that does
/// not accept it the reasoning parameters are removed entirely (reasoning
/// off is the intent), and on a mandatory target it is downgraded to the
/// lowest accepted thinking-on effort. On the legacy unconstrained path a
/// raw `max`/`none` is forwarded unchanged (pre-spec passthrough), and
/// values the legacy enum already handled keep their legacy behavior.
fn emit_reasoning_effort(
    outgoing: &mut OpenAIRequest,
    spec: ReasoningSpec,
    cfg: &ReasoningCompatConfig,
    profile: &TargetProfile,
) -> NormalizeReport {
    let requested = match spec.effort_value.or_else(|| spec.effort.map(effort_value)) {
        Some(value) => value,
        None => match spec.budget {
            Some(budget) => effort_value(inverse_effort(budget, &cfg.effort_budget_map)),
            None if spec.explicit_none => EffortValue::None,
            None => {
                remove_reasoning_params(outgoing, ReasoningParamShape::None);
                return NormalizeReport::none();
            }
        },
    };

    let emitted = match (&profile.accepted_efforts, spec.explicit_none) {
        (Some(list), false) => map_effort_to_accepted(requested, list, &profile.effort_aliases),
        (Some(list), true) => {
            if !list.contains(&EffortValue::None) && !profile.mandatory {
                tracing::info!(
                    target_model = %outgoing.model,
                    "dropping reasoning parameters: explicit none on a non-mandatory target that does not accept none"
                );
                remove_reasoning_params(outgoing, ReasoningParamShape::None);
                return NormalizeReport::none();
            }
            let mapped = map_explicit_none(requested, list, &profile.effort_aliases);
            if mapped != EffortValue::None {
                tracing::info!(
                    target_model = %outgoing.model,
                    from = %EffortValue::None,
                    to = %mapped,
                    "target does not accept reasoning_effort none; downgrading to the lowest thinking effort"
                );
            }
            mapped
        }
        (None, true) => {
            outgoing
                .extra
                .insert("reasoning_effort".to_string(), json!(requested.as_str()));
            remove_reasoning_params(outgoing, ReasoningParamShape::ReasoningEffort);
            return NormalizeReport {
                emitted_shape: "reasoning_effort",
                ..NormalizeReport::none()
            };
        }
        (None, false) => requested,
    };

 outgoing
 .extra
 .insert("reasoning_effort".to_string(), json!(emitted.as_str()));
 remove_reasoning_params(outgoing, ReasoningParamShape::ReasoningEffort);

 NormalizeReport {
 emitted_shape: "reasoning_effort",
 effort_mapped: (emitted != requested).then_some((requested, emitted)),
 ..NormalizeReport::none()
 }
}

/// Map an explicit client `none` onto the accepted set: `none` when the
/// target accepts it, otherwise the lowest accepted thinking-on effort
/// (a downgrade, logged). [`map_effort_to_accepted`] cannot be reused
/// here because its thinking-on guard only applies to thinking-on
/// requests.
fn map_explicit_none(
 requested: EffortValue,
 accepted: &[EffortValue],
 aliases: &std::collections::HashMap<EffortValue, EffortValue>,
) -> EffortValue {
 if accepted.contains(&requested) {
 return requested;
 }
 if let Some(target) = aliases.get(&requested) {
 if accepted.contains(target) {
 return *target;
 }
 }
 accepted
 .iter()
 .copied()
 .filter(|value| *value != EffortValue::None)
 .min_by_key(|value| value.ordinal())
 .unwrap_or(requested)
}

/// Emit `thinking: {type:"enabled", budget_tokens: N}` (Anthropic manual
/// targets) with the 1024 floor and `budget < max_tokens` constraints
/// enforced (requirements 3.1 / 3.6).
fn emit_thinking_budget(
    outgoing: &mut OpenAIRequest,
    spec: ReasoningSpec,
    cfg: &ReasoningCompatConfig,
) -> NormalizeReport {
    let mut budget = match spec.budget {
        Some(budget) => budget,
        None => match spec.effort {
            Some(effort) => cfg.effort_budget_map.budget_for(effort),
            None => {
                remove_reasoning_params(outgoing, ReasoningParamShape::None);
                return NormalizeReport::none();
            }
        },
    };

    let mut clamped = false;
    if budget < MIN_REASONING_BUDGET_TOKENS {
        tracing::debug!(
            from = budget,
            to = MIN_REASONING_BUDGET_TOKENS,
            "clamping thinking budget_tokens up to the Anthropic minimum"
        );
        budget = MIN_REASONING_BUDGET_TOKENS;
        clamped = true;
    }

    let mut max_tokens_raised = false;
    if let Some(current_max_tokens) = read_max_tokens(outgoing) {
        if current_max_tokens <= budget {
            let raised = budget.saturating_add(1);
            tracing::debug!(
                from = current_max_tokens,
                to = raised,
                budget_tokens = budget,
                "raising max_tokens above the thinking budget"
            );
            write_max_tokens(outgoing, raised);
            max_tokens_raised = true;
        }
    }

    outgoing.extra.insert(
        "thinking".to_string(),
        json!({"type": "enabled", "budget_tokens": budget}),
    );
    let sampling_dropped = drop_sampling_params(outgoing);
    remove_reasoning_params(outgoing, ReasoningParamShape::ThinkingBudget);

 NormalizeReport {
 emitted_shape: "thinking_enabled",
 clamped,
 sampling_dropped,
 max_tokens_raised,
 effort_mapped: None,
 effort_defaulted: false,
 }
}

/// Emit `thinking: {type:"adaptive"}` (+ `output_config.effort` when the
/// client effort level is known) for Anthropic adaptive targets. Never
/// emits `type:"enabled"` — Claude 4.7+ reject it with a 400 (requirement
/// 3.2).
fn emit_adaptive(outgoing: &mut OpenAIRequest, spec: ReasoningSpec) -> NormalizeReport {
    outgoing
        .extra
        .insert("thinking".to_string(), json!({"type": "adaptive"}));
    if let Some(effort) = spec.effort {
        outgoing.extra.insert(
            "output_config".to_string(),
            json!({"effort": effort.to_string()}),
        );
    } else {
        outgoing.extra.remove("output_config");
    }
    let sampling_dropped = drop_sampling_params(outgoing);
    remove_reasoning_params(outgoing, ReasoningParamShape::Adaptive);

    NormalizeReport {
        emitted_shape: "thinking_adaptive",
        sampling_dropped,
        ..NormalizeReport::none()
    }
}

/// Emit `reasoning: {max_tokens: N}` (OpenRouter targets).
fn emit_reasoning_max_tokens(
    outgoing: &mut OpenAIRequest,
    spec: ReasoningSpec,
    cfg: &ReasoningCompatConfig,
) -> NormalizeReport {
    let budget = match spec.budget {
        Some(budget) => budget,
        None => match spec.effort {
            Some(effort) => cfg.effort_budget_map.budget_for(effort),
            None => {
                remove_reasoning_params(outgoing, ReasoningParamShape::None);
                return NormalizeReport::none();
            }
        },
    };

    outgoing
        .extra
        .insert("reasoning".to_string(), json!({"max_tokens": budget}));
    remove_reasoning_params(outgoing, ReasoningParamShape::ReasoningMaxTokens);

    NormalizeReport {
        emitted_shape: "reasoning_max_tokens",
        ..NormalizeReport::none()
    }
}

/// Remove every reasoning parameter except the ones belonging to `keep`'s
/// shape, so a foreign-shape parameter never leaks through to the target
/// (requirement 3.3). Also drops `output_config` (the adaptive-era effort
/// container) for every shape that does not emit it.
fn remove_reasoning_params(outgoing: &mut OpenAIRequest, keep: ReasoningParamShape) {
    for key in ["reasoning_effort", "thinking", "reasoning", "output_config"] {
        let kept = match keep {
            ReasoningParamShape::ReasoningEffort => key == "reasoning_effort",
            ReasoningParamShape::ThinkingBudget => key == "thinking",
            ReasoningParamShape::Adaptive => key == "thinking" || key == "output_config",
            ReasoningParamShape::ReasoningMaxTokens => key == "reasoning",
            ReasoningParamShape::None => false,
        };
        if !kept {
            outgoing.extra.remove(key);
        }
    }
}

/// Drop sampling parameters Anthropic rejects alongside thinking
/// (requirement 3.8). Returns whether anything was actually dropped.
fn drop_sampling_params(outgoing: &mut OpenAIRequest) -> bool {
    let mut dropped = outgoing.temperature.is_some();
    outgoing.temperature = None;
    for key in ["temperature", "top_p", "top_k"] {
        dropped |= outgoing.extra.remove(key).is_some();
    }
    dropped
}

/// Read the request's `max_tokens` — the typed field first, then a
/// `max_tokens` entry in `extra`.
fn read_max_tokens(outgoing: &OpenAIRequest) -> Option<u32> {
    outgoing
        .max_tokens
        .or_else(|| json_u32(outgoing.extra.get("max_tokens")))
}

/// Write `max_tokens` back to wherever it was read from, so serialization
/// never produces a duplicate key.
fn write_max_tokens(outgoing: &mut OpenAIRequest, value: u32) {
    if outgoing.max_tokens.is_some() {
        outgoing.max_tokens = Some(value);
    } else {
        outgoing
            .extra
            .insert("max_tokens".to_string(), json!(value));
    }
}

/// Coerce a JSON number into a `u32` (negative / fractional / overflowing
/// values yield `None`).
fn json_u32(value: Option<&Value>) -> Option<u32> {
    value?.as_u64().and_then(|n| u32::try_from(n).ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Map;
    use std::collections::HashMap;

    fn request() -> OpenAIRequest {
        OpenAIRequest {
            model: "test-model".to_string(),
            messages: Vec::new(),
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Map::new(),
        }
    }

    fn target(
        model: &str,
        family: Option<ReasoningFamily>,
        shape: Option<ReasoningParamShape>,
    ) -> ProviderModel {
        ProviderModel {
            weight: 1,
            provider: "test-provider".to_string(),
            model: model.to_string(),
            cost_per_million_input_tokens: 0.0,
            cost_per_million_output_tokens: 0.0,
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
            accepted_efforts: None,
            deprecation_date: None,
            replacement_model: None,
        }
    }

    fn custom_map(minimal: u32) -> EffortBudgetMap {
        let budgets = [minimal, 2048, 8192, 16384, 32768];
        EffortBudgetMap(
            Effort::ALL
                .iter()
                .copied()
                .zip(budgets)
                .collect::<HashMap<_, _>>(),
        )
    }

    fn effort_spec(level: &str) -> (OpenAIRequest, ReasoningSpec) {
        let mut req = request();
        req.extra
            .insert("reasoning_effort".to_string(), json!(level));
        let spec = read_client_spec(&req);
        (req, spec)
    }

    // ---- read_client_spec ----

    #[test]
    fn reads_reasoning_effort() {
        let (req, spec) = effort_spec("high");
        assert_eq!(
            spec,
 ReasoningSpec {
 effort: Some(Effort::High),
 effort_value: Some(EffortValue::High),
 budget: None,
 adaptive: false,
 explicit_none: false
 }
 );
 assert!(req.extra.contains_key("reasoning_effort"));
    }

    #[test]
    fn reads_thinking_enabled_budget() {
        let mut req = request();
        req.extra.insert(
            "thinking".to_string(),
 json!({"type": "enabled", "budget_tokens": 5000}),
 );
 assert_eq!(
 read_client_spec(&req),
 ReasoningSpec {
 effort: None,
 effort_value: None,
 budget: Some(5000),
 adaptive: false,
 explicit_none: false
 }
 );
}

    #[test]
    fn reads_thinking_adaptive_with_output_config_effort() {
        let mut req = request();
        req.extra
            .insert("thinking".to_string(), json!({"type": "adaptive"}));
        req.extra
            .insert("output_config".to_string(), json!({"effort": "low"}));
        assert_eq!(
            read_client_spec(&req),
 ReasoningSpec {
 effort: Some(Effort::Low),
 effort_value: Some(EffortValue::Low),
 budget: None,
 adaptive: true,
 explicit_none: false
 }
        );
    }

    #[test]
    fn reads_openrouter_reasoning_max_tokens() {
        let mut req = request();
        req.extra
 .insert("reasoning".to_string(), json!({"max_tokens": 4096}));
 assert_eq!(
 read_client_spec(&req),
 ReasoningSpec {
 effort: None,
 effort_value: None,
 budget: Some(4096),
 adaptive: false,
 explicit_none: false
 }
 );
}

    #[test]
    fn reads_openrouter_reasoning_effort_field() {
        let mut req = request();
        req.extra
            .insert("reasoning".to_string(), json!({"effort": "medium"}));
        assert_eq!(
            read_client_spec(&req),
 ReasoningSpec {
 effort: Some(Effort::Medium),
 effort_value: Some(EffortValue::Medium),
 budget: None,
 adaptive: false,
 explicit_none: false
 }
        );
    }

    #[test]
    fn reads_nothing_when_absent() {
        assert_eq!(
            read_client_spec(&request()),
 ReasoningSpec {
 effort: None,
  effort_value: None,
  budget: None,
 adaptive: false,
 explicit_none: false
 }
 );
}

#[test]
fn thinking_takes_precedence_over_reasoning_effort() {
        let mut req = request();
        req.extra
            .insert("reasoning_effort".to_string(), json!("high"));
        req.extra.insert(
            "thinking".to_string(),
 json!({"type": "enabled", "budget_tokens": 2048}),
 );
 assert_eq!(
 read_client_spec(&req),
 ReasoningSpec {
 effort: None,
 effort_value: None,
 budget: Some(2048),
 adaptive: false,
 explicit_none: false
 }
 );
}

#[test]
fn unknown_effort_string_yields_empty_spec() {
    let mut req = request();
    req.extra
        .insert("reasoning_effort".to_string(), json!("bogus"));
    assert!(read_client_spec(&req).is_empty());
}

#[test]
fn reads_max_effort_beyond_legacy_enum() {
    let (req, spec) = effort_spec("max");
    assert_eq!(
        spec,
        ReasoningSpec {
            effort: None,
            effort_value: Some(EffortValue::Max),
            budget: None,
            adaptive: false,
            explicit_none: false
        }
    );
    assert!(!spec.is_empty());
    assert!(req.extra.contains_key("reasoning_effort"));
}

#[test]
fn reads_none_effort_from_every_carrier() {
    let mut req = request();
    req.extra
        .insert("reasoning_effort".to_string(), json!("none"));
    let spec = read_client_spec(&req);
    assert_eq!(spec.effort_value, Some(EffortValue::None));
    assert!(spec.explicit_none);
    assert!(!spec.is_empty());

    let mut req = request();
    req.extra
        .insert("thinking".to_string(), json!({"type": "adaptive"}));
    req.extra
        .insert("output_config".to_string(), json!({"effort": "none"}));
    let spec = read_client_spec(&req);
    assert_eq!(spec.effort_value, Some(EffortValue::None));
    assert!(spec.explicit_none);
    assert!(!spec.is_empty());

    let mut req = request();
    req.extra
        .insert("reasoning".to_string(), json!({"effort": "none"}));
    let spec = read_client_spec(&req);
    assert_eq!(spec.effort_value, Some(EffortValue::None));
    assert!(spec.explicit_none);
    assert!(!spec.is_empty());
}

#[test]
fn reads_max_effort_from_output_config_and_reasoning_carriers() {
    let mut req = request();
    req.extra
        .insert("thinking".to_string(), json!({"type": "adaptive"}));
    req.extra
        .insert("output_config".to_string(), json!({"effort": "max"}));
    let spec = read_client_spec(&req);
    assert_eq!(spec.effort_value, Some(EffortValue::Max));
    assert_eq!(spec.effort, None);
    assert!(!spec.explicit_none);

    let mut req = request();
    req.extra
        .insert("reasoning".to_string(), json!({"effort": "max"}));
    let spec = read_client_spec(&req);
    assert_eq!(spec.effort_value, Some(EffortValue::Max));
    assert_eq!(spec.effort, None);
}

    // ---- family matrix: reasoning_effort:"high" into every family ----

    #[test]
    fn effort_high_to_anthropic_manual_emits_default_high_budget() {
        let (mut req, spec) = effort_spec("high");
        req.temperature = Some(0.7);
        req.extra.insert("top_p".to_string(), json!(0.9));
        req.extra.insert("top_k".to_string(), json!(40));
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_enabled");
        assert!(!report.clamped);
        assert!(report.sampling_dropped);
        assert!(!report.max_tokens_raised);
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "enabled", "budget_tokens": 16384}))
        );
        assert!(req.temperature.is_none());
        assert!(!req.extra.contains_key("top_p"));
        assert!(!req.extra.contains_key("top_k"));
        assert!(!req.extra.contains_key("reasoning_effort"));
        assert!(!req.extra.contains_key("reasoning"));
    }

    #[test]
    fn effort_high_to_anthropic_adaptive_never_emits_enabled() {
        let (mut req, spec) = effort_spec("high");
        req.temperature = Some(0.7);
        let target = target("claude-sonnet-4-7", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_adaptive");
        assert!(report.sampling_dropped);
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "adaptive"}))
        );
        assert_eq!(
            req.extra.get("output_config"),
            Some(&json!({"effort": "high"}))
        );
        assert!(req.temperature.is_none());
        assert!(!req.extra.contains_key("reasoning_effort"));
        assert!(!req.extra.contains_key("reasoning"));
    }

    #[test]
    fn effort_high_to_openai_preserves_reasoning_effort() {
        let (mut req, spec) = effort_spec("high");
        let target = target("gpt-5.1", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "reasoning_effort");
        assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
        assert!(!req.extra.contains_key("thinking"));
        assert!(!req.extra.contains_key("reasoning"));
    }

#[test]
fn effort_high_to_openrouter_emits_reasoning_max_tokens() {
 let (mut req, spec) = effort_spec("high");
 let target = target("openrouter/mystery-model", None, None);
 let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "reasoning_max_tokens");
        assert_eq!(
            req.extra.get("reasoning"),
            Some(&json!({"max_tokens": 16384}))
        );
        assert!(!req.extra.contains_key("reasoning_effort"));
        assert!(!req.extra.contains_key("thinking"));
    }

    // ---- clamps and max_tokens raising ----

    #[test]
    fn budget_below_floor_is_clamped_to_1024() {
        let mut req = request();
        req.extra.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": 500}),
        );
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_enabled");
        assert!(report.clamped);
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "enabled", "budget_tokens": 1024}))
        );
    }

    #[test]
    fn budget_at_or_above_max_tokens_raises_max_tokens() {
        let mut req = request();
        req.max_tokens = Some(4096);
        req.extra.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": 5000}),
        );
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_enabled");
        assert!(report.max_tokens_raised);
        assert_eq!(req.max_tokens, Some(5001));
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "enabled", "budget_tokens": 5000}))
        );
    }

    #[test]
    fn budget_just_below_max_tokens_leaves_max_tokens_alone() {
        let mut req = request();
        req.max_tokens = Some(4097);
        req.extra.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": 4096}),
        );
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert!(!report.max_tokens_raised);
        assert_eq!(req.max_tokens, Some(4097));
    }

    #[test]
    fn extra_max_tokens_is_honored_and_raised_in_place() {
        let mut req = request();
        req.extra.insert("max_tokens".to_string(), json!(2048));
        req.extra.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": 4096}),
        );
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert!(report.max_tokens_raised);
        assert!(req.max_tokens.is_none());
        assert_eq!(req.extra.get("max_tokens"), Some(&json!(4097)));
    }

    // ---- inverse map (budget → effort) ----

    #[test]
    fn openrouter_budget_maps_to_openai_effort_via_inverse_map() {
        let mut req = request();
        req.extra
            .insert("reasoning".to_string(), json!({"max_tokens": 4096}));
        let spec = read_client_spec(&req);
        let target = target("gpt-5.1", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "reasoning_effort");
        // Default budgets: minimal 1024, low 2048, medium 8192 — the
        // nearest effort whose budget is <= 4096 is "low".
        assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("low")));
        assert!(!req.extra.contains_key("reasoning"));
    }

    #[test]
    fn inverse_map_exact_and_boundary_values() {
        let map = EffortBudgetMap::default();
        assert_eq!(inverse_effort(8192, &map), Effort::Medium);
        assert_eq!(inverse_effort(8191, &map), Effort::Low);
        assert_eq!(inverse_effort(1024, &map), Effort::Minimal);
        assert_eq!(inverse_effort(1023, &map), Effort::Minimal);
        assert_eq!(inverse_effort(500, &map), Effort::Minimal);
        assert_eq!(inverse_effort(32768, &map), Effort::XHigh);
        assert_eq!(inverse_effort(u32::MAX, &map), Effort::XHigh);
    }

    #[test]
    fn anthropic_budget_to_openrouter_target_round_trips_through_effort() {
        let mut req = request();
        req.extra.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": 16384}),
        );
 let spec = read_client_spec(&req);
 let target = target("openrouter/mystery-model", None, None);
 let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

 assert_eq!(report.emitted_shape, "reasoning_max_tokens");
        assert_eq!(
            req.extra.get("reasoning"),
            Some(&json!({"max_tokens": 16384}))
        );
        assert!(!req.extra.contains_key("thinking"));
    }

    // ---- no-injection rule ----

    #[test]
    fn no_reasoning_params_emits_nothing_for_any_family() {
        for (model, expected_shape) in [
            ("claude-sonnet-4-5", "none"),
            ("claude-sonnet-4-7", "none"),
            ("gpt-5.1", "none"),
            ("openrouter/gpt-5.1", "none"),
            ("llama-3", "none"),
        ] {
            let mut req = request();
            req.temperature = Some(0.5);
            let spec = read_client_spec(&req);
            assert!(spec.is_empty());
            let target = target(model, None, None);
            let report =
                emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());
            assert_eq!(report, NormalizeReport::none(), "model {model}");
            assert_eq!(req.temperature, Some(0.5), "model {model}");
            assert!(req.extra.is_empty(), "model {model}");
            assert_eq!(report.emitted_shape, expected_shape);
        }
    }

    // ---- no-reasoning-support target ----

    #[test]
    fn none_shape_target_strips_all_reasoning_params() {
        let (mut req, spec) = effort_spec("high");
        req.extra
            .insert("reasoning".to_string(), json!({"max_tokens": 9999}));
        req.extra
            .insert("output_config".to_string(), json!({"effort": "high"}));
        req.temperature = Some(0.7);
        let target = target(
            "some-model",
            Some(ReasoningFamily::None),
            Some(ReasoningParamShape::None),
        );
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report, NormalizeReport::none());
        assert!(!req.extra.contains_key("reasoning_effort"));
        assert!(!req.extra.contains_key("thinking"));
        assert!(!req.extra.contains_key("reasoning"));
        assert!(!req.extra.contains_key("output_config"));
        assert_eq!(req.temperature, Some(0.7));
    }

    // ---- configuration overrides ----

    #[test]
    fn custom_effort_map_is_honored() {
        let (mut req, spec) = effort_spec("minimal");
        let target = target("claude-sonnet-4-5", None, None);
        let mut cfg = ReasoningCompatConfig::default();
        cfg.effort_budget_map = custom_map(2048);
        let report = emit_for_target(&mut req, spec, &target, &cfg);

        assert_eq!(report.emitted_shape, "thinking_enabled");
        assert!(!report.clamped);
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "enabled", "budget_tokens": 2048}))
        );
    }

    #[test]
 fn custom_effort_map_changes_inverse_lookup() {
 let mut req = request();
 req.extra
 .insert("reasoning".to_string(), json!({"max_tokens": 4096}));
 let spec = read_client_spec(&req);
 let target = target("mystery-model", None, Some(ReasoningParamShape::ReasoningEffort));
 let mut cfg = ReasoningCompatConfig::default();
 cfg.effort_budget_map = custom_map(4096);
 let report = emit_for_target(&mut req, spec, &target, &cfg);

        assert_eq!(report.emitted_shape, "reasoning_effort");
        assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("minimal")));
    }

    // ---- target resolution ----

    #[test]
    fn explicit_shape_override_beats_family_default() {
        let (mut req, spec) = effort_spec("high");
        let target = target(
            "custom-gw-model",
            Some(ReasoningFamily::None),
            Some(ReasoningParamShape::ReasoningEffort),
        );
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "reasoning_effort");
        assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
    }

    #[test]
    fn explicit_family_beats_model_id_classification() {
        let (mut req, spec) = effort_spec("high");
        let target = target("gpt-5.1", Some(ReasoningFamily::AnthropicAdaptive), None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_adaptive");
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "adaptive"}))
        );
    }

    #[test]
    fn family_defaults_derive_from_model_id() {
        let (req, spec) = effort_spec("medium");
        for (model, expected) in [
            ("claude-opus-4-1", "thinking_enabled"),
            ("claude-opus-5", "thinking_adaptive"),
 ("o3-mini", "reasoning_effort"),
 ("grok-4", "reasoning_effort"),
 (
 "openrouter/mystery-model",
 "reasoning_max_tokens",
 ),
 ("deepseek-r1", "none"),
 ] {
            let mut cloned = req.clone();
            let target = target(model, None, None);
            let report = emit_for_target(
                &mut cloned,
                spec,
                &target,
                &ReasoningCompatConfig::default(),
            );
            assert_eq!(report.emitted_shape, expected, "model {model}");
        }
    }

    // ---- adaptive-spec edge cases ----

    #[test]
    fn adaptive_only_spec_to_manual_target_emits_nothing() {
        let mut req = request();
        req.extra
            .insert("thinking".to_string(), json!({"type": "adaptive"}));
        let spec = read_client_spec(&req);
        assert!(spec.adaptive);
        assert!(!spec.is_empty());
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "none");
        assert!(!req.extra.contains_key("thinking"));
    }

    #[test]
    fn adaptive_spec_with_effort_to_manual_target_uses_effort_map() {
        let mut req = request();
        req.extra
            .insert("thinking".to_string(), json!({"type": "adaptive"}));
        req.extra
            .insert("output_config".to_string(), json!({"effort": "low"}));
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-5", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_enabled");
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "enabled", "budget_tokens": 2048}))
        );
        assert!(!req.extra.contains_key("output_config"));
    }

    #[test]
    fn adaptive_target_with_budget_only_spec_omits_output_config() {
        let mut req = request();
        req.extra
            .insert("reasoning".to_string(), json!({"max_tokens": 8192}));
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-7", None, None);
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_adaptive");
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "adaptive"}))
        );
        assert!(!req.extra.contains_key("output_config"));
        assert!(!req.extra.contains_key("reasoning"));
    }

    #[test]
    fn enabled_never_reaches_adaptive_target_even_via_override() {
        let (mut req, spec) = effort_spec("xhigh");
        let target = target(
            "claude-sonnet-4-7",
            None,
            Some(ReasoningParamShape::Adaptive),
        );
        let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(report.emitted_shape, "thinking_adaptive");
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({"type": "adaptive"}))
        );
        assert_eq!(
            req.extra.get("output_config"),
            Some(&json!({"effort": "xhigh"}))
        );
    }

    #[test]
    fn stale_output_config_is_replaced_not_merged_on_adaptive() {
        let mut req = request();
        req.extra
            .insert("thinking".to_string(), json!({"type": "adaptive"}));
        req.extra.insert(
            "output_config".to_string(),
            json!({"effort": "low", "extra_key": 1}),
        );
        let spec = read_client_spec(&req);
        let target = target("claude-sonnet-4-7", None, None);
        let _ = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());

        assert_eq!(
            req.extra.get("output_config"),
            Some(&json!({"effort": "low"}))
        );
    }

    // ---- EffortValue vocabulary ----

    #[test]
    fn effort_value_parse_as_str_round_trip() {
        for value in EffortValue::ALL {
            assert_eq!(EffortValue::parse(value.as_str()), Some(value));
            assert_eq!(value.to_string(), value.as_str());
        }
        assert_eq!(
            EffortValue::ALL.iter().map(|value| value.as_str()).collect::<Vec<_>>(),
            vec!["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        );
    }

    #[test]
    fn effort_value_parse_is_case_insensitive_and_trims() {
        assert_eq!(EffortValue::parse("HIGH"), Some(EffortValue::High));
        assert_eq!(EffortValue::parse("  XHigh "), Some(EffortValue::XHigh));
        assert_eq!(EffortValue::parse("\tMax\n"), Some(EffortValue::Max));
        assert_eq!(EffortValue::parse("None"), Some(EffortValue::None));
    }

    #[test]
    fn effort_value_parse_rejects_invalid_strings() {
        for invalid in [
            "", " ", "bogus", "x-high", "ultra", "medium-high", "0", "highest",
        ] {
            assert_eq!(EffortValue::parse(invalid), None, "input {invalid:?}");
        }
    }

    #[test]
    fn effort_value_ordinals_strictly_ascending() {
        let ordinals = EffortValue::ALL.iter().map(|value| value.ordinal()).collect::<Vec<_>>();
        assert_eq!(ordinals, vec![0, 1, 2, 3, 4, 5, 6]);
        assert!(EffortValue::ALL.windows(2).all(|pair| pair[0] < pair[1]));
    }

    // ---- map_effort_to_accepted ----

    fn accepted(values: &[EffortValue]) -> Vec<EffortValue> {
        values.to_vec()
    }

    #[test]
    fn map_full_set_returns_requested_unchanged() {
        for requested in EffortValue::ALL {
            assert_eq!(
                map_effort_to_accepted(requested, &EffortValue::ALL, &HashMap::new()),
                requested
            );
        }
    }

    #[test]
    fn map_high_max_none_set_snaps_to_nearest_ordinal() {
        let accepted = accepted(&[EffortValue::None, EffortValue::High, EffortValue::Max]);
        let cases = [
            (EffortValue::None, EffortValue::None),
            (EffortValue::Minimal, EffortValue::High),
            (EffortValue::Low, EffortValue::High),
            (EffortValue::Medium, EffortValue::High),
            (EffortValue::High, EffortValue::High),
            (EffortValue::XHigh, EffortValue::High),
            (EffortValue::Max, EffortValue::Max),
        ];
        for (requested, expected) in cases {
            assert_eq!(
                map_effort_to_accepted(requested, &accepted, &HashMap::new()),
                expected,
                "requested {requested}"
            );
        }
    }

    #[test]
    fn map_low_medium_high_set_prefers_at_or_below() {
        let accepted = accepted(&[EffortValue::Low, EffortValue::Medium, EffortValue::High]);
        let cases = [
            (EffortValue::None, EffortValue::Low),
            (EffortValue::Minimal, EffortValue::Low),
            (EffortValue::Low, EffortValue::Low),
            (EffortValue::Medium, EffortValue::Medium),
            (EffortValue::High, EffortValue::High),
            (EffortValue::XHigh, EffortValue::High),
            (EffortValue::Max, EffortValue::High),
        ];
        for (requested, expected) in cases {
            assert_eq!(
                map_effort_to_accepted(requested, &accepted, &HashMap::new()),
                expected,
                "requested {requested}"
            );
        }
    }

    #[test]
    fn map_minimal_only_set_snaps_everything_to_minimal() {
        let accepted = accepted(&[EffortValue::Minimal]);
        for requested in EffortValue::ALL {
            assert_eq!(
                map_effort_to_accepted(requested, &accepted, &HashMap::new()),
                EffortValue::Minimal,
                "requested {requested}"
            );
        }
    }

    #[test]
    fn map_none_only_set_yields_none_even_for_thinking_requests() {
        let accepted = accepted(&[EffortValue::None]);
        for requested in EffortValue::ALL {
            assert_eq!(
                map_effort_to_accepted(requested, &accepted, &HashMap::new()),
                EffortValue::None,
                "requested {requested}"
            );
        }
    }

    #[test]
    fn map_empty_accepted_set_fails_open() {
        for requested in EffortValue::ALL {
            assert_eq!(
                map_effort_to_accepted(requested, &[], &HashMap::new()),
                requested
            );
        }
    }

    #[test]
    fn map_alias_hit_returns_accepted_alias_target() {
        let accepted = accepted(&[EffortValue::Low, EffortValue::High]);
        let aliases = HashMap::from([(EffortValue::XHigh, EffortValue::High)]);
        assert_eq!(
            map_effort_to_accepted(EffortValue::XHigh, &accepted, &aliases),
            EffortValue::High
        );
    }

#[test]
fn map_alias_target_not_accepted_falls_through_to_ordinal() {
    let accepted = accepted(&[EffortValue::Low, EffortValue::Medium]);
    let aliases = HashMap::from([(EffortValue::XHigh, EffortValue::Max)]);
    assert_eq!(
        map_effort_to_accepted(EffortValue::XHigh, &accepted, &aliases),
        EffortValue::Medium
    );
}

#[test]
fn map_thinking_request_never_takes_alias_to_none() {
    // A thinking-on request must not land on none via alias either: the
    // alias is ignored and ordinal mapping picks the lowest accepted
    // thinking-on value.
    let accepted = accepted(&[EffortValue::None, EffortValue::High, EffortValue::Max]);
    let aliases = HashMap::from([(EffortValue::Minimal, EffortValue::None)]);
    assert_eq!(
        map_effort_to_accepted(EffortValue::Minimal, &accepted, &aliases),
        EffortValue::High
    );
}

    #[test]
    fn map_explicit_none_request_stays_none_when_accepted() {
        let accepted = accepted(&[EffortValue::None, EffortValue::High]);
        assert_eq!(
            map_effort_to_accepted(EffortValue::None, &accepted, &HashMap::new()),
            EffortValue::None
        );
    }

    #[test]
    fn map_thinking_request_never_lands_on_none() {
        // Requested minimal/low/medium with {none, high, max}: ordinal
        // mapping alone would pick none; the thinking-on guard raises to
        // high instead.
        let accepted = accepted(&[EffortValue::None, EffortValue::High, EffortValue::Max]);
        for requested in [EffortValue::Minimal, EffortValue::Low, EffortValue::Medium] {
            assert_eq!(
                map_effort_to_accepted(requested, &accepted, &HashMap::new()),
                EffortValue::High,
                "requested {requested}"
            );
        }
    }

    #[test]
    fn map_none_request_with_thinking_only_set_snaps_up() {
        let accepted = accepted(&[EffortValue::High, EffortValue::Max]);
        assert_eq!(
 map_effort_to_accepted(EffortValue::None, &accepted, &HashMap::new()),
 EffortValue::High
 );
}

// ---- catalog-aware emission (z-ai/glm-5.2 fixture row) ----

fn glm_target() -> ProviderModel {
 target("z-ai/glm-5.2", None, None)
}

fn emit_glm(level: &str) -> (OpenAIRequest, NormalizeReport) {
 let (mut req, spec) = effort_spec(level);
 let report = emit_for_target(&mut req, spec, &glm_target(), &ReasoningCompatConfig::default());
 (req, report)
}

#[test]
fn catalog_glm_high_arrives_unchanged() {
 let (req, report) = emit_glm("high");
 assert_eq!(report.emitted_shape, "reasoning_effort");
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
 assert_eq!(report.effort_mapped, None);
 assert!(!report.effort_defaulted);
}

#[test]
fn catalog_glm_medium_aliased_to_high() {
 let (req, report) = emit_glm("medium");
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
 assert_eq!(
 report.effort_mapped,
 Some((EffortValue::Medium, EffortValue::High))
 );
}

#[test]
fn catalog_glm_xhigh_aliased_to_max() {
 let (req, report) = emit_glm("xhigh");
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("max")));
 assert_eq!(
 report.effort_mapped,
 Some((EffortValue::XHigh, EffortValue::Max))
 );
}

#[test]
fn catalog_glm_minimal_maps_to_high_not_none() {
    // GLM's documented alias maps minimal → none, but a thinking-on request
    // must never land on none via alias: the alias is skipped and ordinal
    // mapping raises minimal to high (lowest accepted thinking-on).
    let (req, report) = emit_glm("minimal");
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
    assert_eq!(
        report.effort_mapped,
        Some((EffortValue::Minimal, EffortValue::High))
    );
}

#[test]
fn catalog_glm_budget_only_spec_maps_through_inverse_map() {
 let mut req = request();
 req.extra
 .insert("reasoning".to_string(), json!({"max_tokens": 16384}));
 let spec = read_client_spec(&req);
 let report = emit_for_target(&mut req, spec, &glm_target(), &ReasoningCompatConfig::default());
 assert_eq!(report.emitted_shape, "reasoning_effort");
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
 assert_eq!(report.effort_mapped, None);
}

#[test]
fn catalog_glm_empty_spec_injects_mandatory_default() {
 let mut req = request();
 let spec = read_client_spec(&req);
 assert!(spec.is_empty());
 let report = emit_for_target(&mut req, spec, &glm_target(), &ReasoningCompatConfig::default());
 assert_eq!(report.emitted_shape, "reasoning_effort");
 assert!(report.effort_defaulted);
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("max")));
}

#[test]
fn catalog_glm_explicit_none_is_emitted() {
 let (mut req, spec) = effort_spec("none");
 assert!(spec.explicit_none);
 assert!(!spec.is_empty());
 let report = emit_for_target(&mut req, spec, &glm_target(), &ReasoningCompatConfig::default());
 assert_eq!(report.emitted_shape, "reasoning_effort");
 assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("none")));
 assert_eq!(report.effort_mapped, None);
}

#[test]
fn explicit_none_without_none_accepted_drops_params_on_non_mandatory_target() {
    // Catalog row for fireworks/glm-5.2: accepted {low, medium, high}, no
    // none, not mandatory → explicit none means reasoning off, so the
    // reasoning parameters are removed entirely instead of upgrading to
    // a thinking-on effort.
    let (mut req, spec) = effort_spec("none");
    let report = emit_for_target(
        &mut req,
        spec,
        &target("fireworks/glm-5.2", None, None),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(report, NormalizeReport::none());
    assert!(!req.extra.contains_key("reasoning_effort"));
}

#[test]
fn explicit_none_without_none_accepted_stays_thinking_on_for_mandatory_target() {
    // x-ai/grok-4.5 is mandatory with accepted {low, medium, high}: the
    // parameter cannot be dropped, so none downgrades to low.
    let (mut req, spec) = effort_spec("none");
    let report = emit_for_target(
        &mut req,
        spec,
        &target("x-ai/grok-4.5", None, None),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("low")));
    assert_eq!(
        report.effort_mapped,
        Some((EffortValue::None, EffortValue::Low))
    );
}

#[test]
fn explicit_none_on_legacy_path_is_forwarded_unchanged() {
    // No catalog entry, no config override: the pre-spec behavior for a
    // value the legacy enum cannot represent is passthrough, so "none"
    // (and "max") must reach the provider unchanged.
    let (mut req, spec) = effort_spec("none");
    let report = emit_for_target(
        &mut req,
        spec,
        &target("mystery-model", None, Some(ReasoningParamShape::ReasoningEffort)),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(report.emitted_shape, "reasoning_effort");
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("none")));
}

#[test]
fn max_effort_on_legacy_path_is_forwarded_unchanged() {
    let (mut req, spec) = effort_spec("max");
    let report = emit_for_target(
        &mut req,
        spec,
        &target("mystery-model", None, Some(ReasoningParamShape::ReasoningEffort)),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(report.emitted_shape, "reasoning_effort");
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("max")));
    assert_eq!(report.effort_mapped, None);
}

#[test]
fn explicit_none_via_reasoning_object_on_legacy_path_is_forwarded() {
    let mut req = request();
    req.extra
        .insert("reasoning".to_string(), json!({"effort": "none"}));
    let spec = read_client_spec(&req);
    assert!(spec.explicit_none);
    let _ = emit_for_target(
        &mut req,
        spec,
        &target("mystery-model", None, Some(ReasoningParamShape::ReasoningEffort)),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("none")));
    assert!(!req.extra.contains_key("reasoning"));
}

#[test]
fn max_effort_maps_through_catalog_accepted_list() {
    // A raw max on a target that accepts {none, low, medium, high} must
    // not leak through unmapped: ordinal mapping snaps it down to high.
    let (mut req, spec) = effort_spec("max");
    let report = emit_for_target(
        &mut req,
        spec,
        &target("openai/gpt-5", None, None),
        &ReasoningCompatConfig::default(),
    );
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("high")));
    assert_eq!(
        report.effort_mapped,
        Some((EffortValue::Max, EffortValue::High))
    );
}

#[test]
fn non_reasoning_target_drops_all_reasoning_params() {
    let (mut req, spec) = effort_spec("high");
    req.extra
        .insert("output_config".to_string(), json!({"effort": "high"}));
    let target = target("gpt-4o", None, None);
    let report = emit_for_target(&mut req, spec, &target, &ReasoningCompatConfig::default());
    assert_eq!(report, NormalizeReport::none());
    assert!(!req.extra.contains_key("reasoning_effort"));
    assert!(!req.extra.contains_key("output_config"));
}

#[test]
fn config_accepted_efforts_override_catalog_mapping() {
    let (mut req, spec) = effort_spec("medium");
    let mut cfg_target = target(
        "mystery-model",
        None,
        Some(ReasoningParamShape::ReasoningEffort),
    );
    cfg_target.accepted_efforts = Some(vec!["low".to_string(), "high".to_string()]);
    let report =
        emit_for_target(&mut req, spec, &cfg_target, &ReasoningCompatConfig::default());
    // No catalog entry → no aliases; nearest at-or-below medium in
    // {low, high} is low.
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("low")));
    assert_eq!(
        report.effort_mapped,
        Some((EffortValue::Medium, EffortValue::Low))
    );
}

#[test]
fn config_accepted_efforts_override_wins_over_catalog_list_at_emit_layer() {
    // Catalog target, but the config list replaces the catalog list; the
    // catalog's aliases (medium → high) must not leak into the override.
    let (mut req, spec) = effort_spec("medium");
    let mut cfg_target = target("z-ai/glm-5.2", None, None);
    cfg_target.accepted_efforts = Some(vec!["low".to_string(), "high".to_string()]);
    let report =
        emit_for_target(&mut req, spec, &cfg_target, &ReasoningCompatConfig::default());
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("low")));
    assert_eq!(
        report.effort_mapped,
        Some((EffortValue::Medium, EffortValue::Low))
    );
}

#[test]
fn mandatory_adaptive_profile_injects_adaptive_default() {
    let mut req = request();
    let profile = TargetProfile {
        family: ReasoningFamily::AnthropicAdaptive,
        shape: ReasoningParamShape::Adaptive,
        accepted_efforts: Some(vec![EffortValue::Low, EffortValue::High]),
        effort_aliases: HashMap::new(),
        mandatory: true,
        default_effort: Some(EffortValue::High),
    };
    let report = inject_mandatory_default(&mut req, &profile);
    assert_eq!(report.emitted_shape, "thinking_adaptive");
    assert!(report.effort_defaulted);
    assert_eq!(
        req.extra.get("thinking"),
        Some(&json!({"type": "adaptive"}))
    );
    assert_eq!(
        req.extra.get("output_config"),
        Some(&json!({"effort": "high"}))
    );
    assert!(!req.extra.contains_key("reasoning_effort"));
}

#[test]
fn mandatory_none_default_is_injected_as_none() {
    let mut req = request();
    let profile = TargetProfile {
        family: ReasoningFamily::OpenAIReasoning,
        shape: ReasoningParamShape::ReasoningEffort,
        accepted_efforts: Some(vec![EffortValue::None, EffortValue::High]),
        effort_aliases: HashMap::new(),
        mandatory: true,
        default_effort: Some(EffortValue::None),
    };
    let report = inject_mandatory_default(&mut req, &profile);
    assert_eq!(report.emitted_shape, "reasoning_effort");
    assert!(report.effort_defaulted);
    assert_eq!(req.extra.get("reasoning_effort"), Some(&json!("none")));
}

#[test]
fn mandatory_none_default_is_skipped_when_override_excludes_none() {
    let mut req = request();
    let profile = TargetProfile {
        family: ReasoningFamily::OpenAIReasoning,
        shape: ReasoningParamShape::ReasoningEffort,
        accepted_efforts: Some(vec![EffortValue::Low, EffortValue::High]),
        effort_aliases: HashMap::new(),
        mandatory: true,
        default_effort: Some(EffortValue::None),
    };
    let report = inject_mandatory_default(&mut req, &profile);
    assert_eq!(report, NormalizeReport::none());
    assert!(!req.extra.contains_key("reasoning_effort"));
}
}


