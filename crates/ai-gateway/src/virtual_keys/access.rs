//! Model access restriction for virtual keys.
//!
//! This module owns the ONE canonical mapping from a requested model name to
//! its effective model group (spec `virtual-keys-enterprise-readiness`, design
//! "Admission and reservation policy" item 2). Both model discovery (the
//! `/v1/models`, `/v1/models/{id}`, `/v1beta/models`, `/v1beta/models/{id}`
//! visibility filter) and invocation checks resolve through
//! [`resolve_effective_model_group`], so the two can never diverge: a model
//! visible to a key is invocable by it and vice versa.
//!
//! Resolution semantics:
//! - A requested name that equals a group name resolves to that group
//!   (clients may address groups directly).
//! - A name that matches exactly one group's member model resolves to that
//!   group.
//! - A provider-model name listed in MORE than one group is **ambiguous**:
//!   resolution yields [`GroupResolution::Ambiguous`] and access is denied
//!   outright — the gateway never guesses a group. The request must name an
//!   unambiguous group (or member) to proceed.
//! - A name that maps to nothing yields [`GroupResolution::Unknown`].
//!
//! The resolver receives the model **as it will actually be dispatched**
//! (post alias/default/prompt-routing rewrite) plus the raw requested model
//! for context; authorization is defined over the effective model so a
//! rewrite can never widen a key's scope (see [`EffectiveModel`] and
//! [`VirtualKeyManager::check_effective_model_access`]).
//!
//! Fine-tuning routes are denied for any authenticated virtual key (design
//! "Route policy inventory" / route matrix): [`fine_tuning_route_decision`]
//! classifies a method+path pair and, given whether a virtual key is
//! authenticated, returns the allow/deny verdict; [`fine_tuning_denied_response`]
//! renders the door-shaped 403 envelope for denials. Both are pure (no I/O);
//! the middleware wiring is a one-call integration.

use super::contracts::RouteClass;
use super::models::AuthenticatedKey;
use super::VirtualKeyManager;
use crate::anthropic::errors::{
    error_response as anthropic_error_response, http_status as anthropic_http_status,
};
use crate::anthropic::models::error_types as anthropic_error_types;
use crate::config::{Config, ModelGroup};
use crate::gemini::errors::{
    error_response as gemini_error_response, google_status as gemini_google_status,
    http_status as gemini_http_status,
};
use axum::response::{IntoResponse, Response};
use axum::Json;

/// Error returned when a virtual key is not permitted to use a model.
///
/// Maps to HTTP 403 with body
/// `{"error": "Model not permitted", "model": "...", "allowed": [...]}`
/// (design: HTTP Error Mapping table).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AccessError {
    /// The requested `model` is not present in the key's access list.
    /// `allowed` carries the key's permitted scope for the response body.
    #[error("Model {model} not permitted for this key")]
    ModelDenied { model: String, allowed: Vec<String> },
}

/// Denial returned by the config-aware effective-group policy check
/// ([`VirtualKeyManager::check_effective_model_access`]).
///
/// Kept separate from [`AccessError`] so the raw membership check's error
/// shape (and its exhaustive consumers) stay unchanged.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PolicyDenial {
    /// The effective model resolves to one group the key may not use.
    #[error("Model {model} not permitted for this key")]
    ModelDenied { model: String, allowed: Vec<String> },
    /// The effective model is a member of more than one group, so no single
    /// group can be pinned for authorization/accounting. Hard deny — the
    /// gateway never guesses (design item 2).
    #[error("Model {model} is ambiguous across model groups {groups:?}; request an explicit group or an unambiguous model")]
    AmbiguousGroup {
        model: String,
        groups: Vec<String>,
        allowed: Vec<String>,
    },
}

/// Outcome of resolving a requested model name against the configured
/// model groups.
#[derive(Debug, Clone, PartialEq)]
pub enum GroupResolution<'a> {
    /// Resolved to exactly one group — the group named directly, or the
    /// unique group containing the requested member model.
    Resolved(&'a ModelGroup),
    /// The name is a member of more than one group; deny rather than guess.
    Ambiguous(Vec<String>),
    /// The name matches no group or member model.
    Unknown,
}

/// The model a request will actually be dispatched as, split into the raw
/// client-requested name and the effective (post alias/default/prompt-routing
/// rewrite) name. Construction is deliberately explicit so call sites must
/// acknowledge the "authorize after rewrite selection" requirement: the
/// policy decision is made against `effective`, never the raw name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveModel {
    /// The model name exactly as it appeared in the client request.
    pub requested: String,
    /// The model name as it will actually be dispatched upstream, after
    /// alias/default/prompt-routing rewrites.
    pub effective: String,
}

impl EffectiveModel {
    /// Build the pair for a request. `effective` must be the model as it
    /// will be dispatched (the router's post-rewrite selection), not the raw
    /// client value; the access decision is taken on `effective`.
    pub fn new(requested: impl Into<String>, effective: impl Into<String>) -> Self {
        Self {
            requested: requested.into(),
            effective: effective.into(),
        }
    }

    /// Convenience for the common no-rewrite case (raw == effective).
    pub fn unchanged(model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            requested: model.clone(),
            effective: model,
        }
    }
}

/// Resolve a model name to its effective model group — the single canonical
/// mapping shared by discovery (model list/get visibility), invocation
/// checks, and the router's own group lookup.
///
/// Match order:
/// 1. Exact group-name match (clients may use group names directly).
/// 2. Member-model match across all groups. Exactly one containing group
///    resolves; more than one is [`GroupResolution::Ambiguous`] (hard deny
///    upstream — never a guess); none is [`GroupResolution::Unknown`].
pub fn resolve_effective_model_group<'a>(
    config: &'a Config,
    model: &str,
) -> GroupResolution<'a> {
    if let Some(group) = config.model_groups.iter().find(|g| g.name == model) {
        return GroupResolution::Resolved(group);
    }
    let mut matches = config
        .model_groups
        .iter()
        .filter(|g| g.models.iter().any(|pm| pm.model == model));
    let Some(first) = matches.next() else {
        return GroupResolution::Unknown;
    };
    if matches.next().is_some() {
        GroupResolution::Ambiguous(
            config
                .model_groups
                .iter()
                .filter(|g| g.models.iter().any(|pm| pm.model == model))
                .map(|g| g.name.clone())
                .collect(),
        )
    } else {
        GroupResolution::Resolved(first)
    }
}

impl VirtualKeyManager {
    /// Authorize a virtual key against the **effective** (post-rewrite)
    /// model, resolving the effective model group through the one canonical
    /// mapping ([`resolve_effective_model_group`]).
    ///
    /// Policy:
    /// - Ambiguous effective model: hard [`PolicyDenial::AmbiguousGroup`]
    ///   deny, even for an unrestricted key (no group can be pinned for
    ///   accounting).
    /// - Key with no `model_access` list: permit unambiguous models (Req 6.3).
    /// - Effective model resolves to exactly one group: permit iff the key's
    ///   list contains that group's name, the effective model id, or the raw
    ///   requested id. The decision is anchored on the effective model, so a
    ///   rewrite can never widen scope.
    /// - Unknown model (not in any group): only an explicit raw-name grant
    ///   permits it, mirroring discovery — unknown ids are never visible.
    pub fn check_effective_model_access(
        &self,
        config: &Config,
        key: &AuthenticatedKey,
        model: &EffectiveModel,
    ) -> Result<(), PolicyDenial> {
        let allowed = key.model_access.clone();
        match resolve_effective_model_group(config, &model.effective) {
            GroupResolution::Ambiguous(groups) => Err(PolicyDenial::AmbiguousGroup {
                model: model.effective.clone(),
                groups,
                allowed: allowed.unwrap_or_default(),
            }),
            GroupResolution::Resolved(group) => {
                // No list configured → access to all unambiguous models
                // (Req 6.3).
                let Some(allowed) = &allowed else {
                    return Ok(());
                };
                // Decision anchored on the EFFECTIVE model: the group it
                // resolves to or the effective model id must be granted.
                // The raw requested name grants nothing here on purpose —
                // a rewrite from a granted raw name to an ungranted
                // effective model is a widening attempt and is denied.
                let granted = allowed
                    .iter()
                    .any(|entry| entry == &group.name || entry == &model.effective);
                if granted {
                    Ok(())
                } else {
                    Err(PolicyDenial::ModelDenied {
                        model: model.requested.clone(),
                        allowed: allowed.clone(),
                    })
                }
            }
            GroupResolution::Unknown => {
                let Some(allowed) = &allowed else {
                    return Ok(());
                };
                // Unknown to the config: only an explicit raw-name grant can
                // permit it (mirrors discovery — unknown ids are hidden).
                if allowed.iter().any(|entry| entry == &model.requested) {
                    Ok(())
                } else {
                    Err(PolicyDenial::ModelDenied {
                        model: model.requested.clone(),
                        allowed: allowed.clone(),
                    })
                }
            }
        }
    }

    /// Check whether `key` is permitted to use `model`.
    ///
    /// Semantics (Req 6.1, 6.2, 6.3, 6.5):
    /// - If the key has no access list (`model_access` is `None`), all models
    /// are permitted → `Ok(())`.
    /// - Otherwise the requested `model` must appear in the list using a
    /// case-sensitive exact match → `Ok(())`.
    /// - If the model is absent, return [`AccessError::ModelDenied`] carrying
    /// the requested model name and the permitted list.
    ///
    /// This is the raw membership check, retained unchanged for existing
    /// callers; config-aware callers should prefer
    /// [`Self::check_effective_model_access`], which resolves the effective
    /// group through the canonical mapping. An empty access list permits no
    /// models (deny-all is the safe default; create/update validation
    /// forbids empty lists).
    ///
    /// _Requirements: 6.1, 6.2, 6.3, 6.4, 6.5_
    pub fn check_model_access(
        &self,
        key: &AuthenticatedKey,
        model: &str,
    ) -> Result<(), AccessError> {
        match &key.model_access {
            // No list configured → access to all models (Req 6.3).
            None => Ok(()),
            // Case-sensitive exact membership (Req 6.1).
            Some(allowed) => {
                if allowed.iter().any(|entry| entry == model) {
                    Ok(())
                } else {
                    // Req 6.2: reject with the denied model and permitted scope.
                    Err(AccessError::ModelDenied {
                        model: model.to_string(),
                        allowed: allowed.clone(),
                    })
                }
            }
        }
    }
}

/// Whether a fine-tuning route is denied for the given key state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FineTuningDecision {
    /// Not a fine-tuning route, or fine-tuning under non-key traffic:
    /// proceed with the existing mode behavior.
    Allow,
    /// Fine-tuning route with an authenticated virtual key: deny with the
    /// door-shaped 403 before dispatch.
    Deny,
}

/// Classify a fine-tuning route (create/list/get/cancel/events) and decide
/// whether it must be denied for the caller.
///
/// Route matrix (design "Route policy inventory"): all five fine-tuning
/// routes are [`RouteClass::DeniedForKeys`] — denied for ANY authenticated
/// virtual key, including `optional` enforcement with a presented key.
/// Non-key traffic (no `vk_` key authenticated: `disabled` mode, or
/// `optional` without a key) keeps its existing behavior (proxy or
/// 501-unsupported).
///
/// Pure classification helper; the middleware calls it after successful
/// `vk_` authentication and before `next.run`.
pub fn fine_tuning_route_decision(
    method: &str,
    path: &str,
    key_authenticated: bool,
) -> FineTuningDecision {
    if is_fine_tuning_route(method, path) && key_authenticated {
        FineTuningDecision::Deny
    } else {
        FineTuningDecision::Allow
    }
}

/// Whether a method+path pair names one of the denied fine-tuning
/// routes (create/list/get/cancel/events, plus the fine-tuning-owned
/// files/content/checkpoints subpaths), in ANY provider spelling:
/// `fine_tuning` (OpenAI canonical) or `fine-tuning` (alternate
/// provider spelling), with or without the `/v1` prefix.
///
/// Matching is segment-exact and case-SENSITIVE, deliberately matching
/// axum 0.8 route matching (also case-sensitive by default): `/V1/...`
/// is a different path and 404s at the router, so it must not be
/// classified as a denied route (and must not be denied, since it never
/// reaches a handler). The prefix (`/v1`) is optional so alternate
/// provider spellings mounted at the root are denied too; the
/// `fine_tuning`/`fine-tuning` segment matches ONLY on path-segment
/// boundaries — never `fine_tuningx` or other prefix look-alikes
/// (review finding 7, Wave 2 finding 6). The deny is enforced in the
/// middleware before routing, so a variant that is NOT mounted (the
/// hyphen spelling, or a no-prefix path) is denied with 403 instead of
/// falling through to the 404 fallback — and can never reach an
/// upstream. Percent-encoded variants (`%2F` in the path) are NOT
/// decoded here: axum's router matches on the raw path, and any
/// encoded slash yields different (non-matching) segments, so such
/// requests 404 before a handler — they are intentionally not treated
/// as denied fine-tuning routes.
pub fn is_fine_tuning_route(method: &str, path: &str) -> bool {
    let method = method.to_ascii_uppercase();
    let path = path.split('?').next().unwrap_or(path);
    let mut segments = path.split('/').filter(|s| !s.is_empty());
    // Optional `/v1` prefix: strip it so root-mounted alternate
    // spellings (`/fine-tuning/jobs`) classify the same as the
    // canonical `/v1/fine_tuning/jobs`.
    if segments.clone().next() == Some("v1") {
        segments.next();
    }
    let segments: Vec<&str> = segments.collect();
    let fine_tuning_segment =
        segments.first() == Some(&"fine_tuning") || segments.first() == Some(&"fine-tuning");
    if !fine_tuning_segment {
        return false;
    }
    let rest = segments.get(1..).unwrap_or(&[]);
    match (method.as_str(), rest) {
        ("POST" | "GET", ["jobs"]) => true,
        ("GET", ["jobs", _]) => true,
        ("POST", ["jobs", _, "cancel"]) => true,
        ("GET", ["jobs", _, "events"]) => true,
        // Fine-tuning-owned file artifacts: job input/output files and
        // their content live under `/fine_tuning/files/...` on providers
        // exposing the alternate spelling.
        ("GET" | "DELETE", ["files"]) => true,
        ("GET" | "DELETE", ["files", _]) => true,
        ("GET", ["files", _, "content"]) => true,
        // Checkpoint artifacts of a job (list/get content).
        ("GET", ["jobs", _, "checkpoints"]) => true,
        ("GET", ["jobs", _, "checkpoints", _]) => true,
        ("GET", ["checkpoints", _]) => true,
        _ => false,
    }
}

/// Wire shape used to render the fine-tuning denial (mirrors the
/// middleware's rejection shapes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DoorShape {
    /// Legacy `{"error": "..."}` envelope (HTTP 403).
    Legacy,
    /// Anthropic `permission_error` envelope.
    Anthropic,
    /// Gemini `PERMISSION_DENIED` envelope.
    Gemini,
}

impl DoorShape {
    /// Resolve the rejection shape from the request path: Anthropic on the
    /// Messages front-door paths, Gemini under `/v1beta/models`, legacy
    /// elsewhere.
    pub fn for_path(path: &str) -> Self {
        let path = path.split('?').next().unwrap_or(path);
        if path == "/v1/messages" || path == "/v1/messages/count_tokens" {
            DoorShape::Anthropic
        } else if path == "/v1beta/models" || path.starts_with("/v1beta/models/") {
            DoorShape::Gemini
        } else {
            DoorShape::Legacy
        }
    }
}

/// Build the door-shaped 403 denial response for a denied fine-tuning route.
///
/// Mirrors the middleware's existing denial shapes: Anthropic
/// `permission_error` envelope on the Messages front-door paths, Gemini
/// `PERMISSION_DENIED` envelope on the Gemini front-door paths, and the
/// legacy `{"error": "..."}` envelope (HTTP 403) everywhere else.
pub fn fine_tuning_denied_response(path: &str) -> Response {
    match DoorShape::for_path(path) {
        DoorShape::Anthropic => {
            let body = anthropic_error_response(
                anthropic_error_types::PERMISSION_ERROR,
                "Fine-tuning is not available for virtual keys",
            );
            let status = axum::http::StatusCode::from_u16(anthropic_http_status(
                anthropic_error_types::PERMISSION_ERROR,
            ))
            .unwrap_or(axum::http::StatusCode::FORBIDDEN);
            (status, Json(body)).into_response()
        }
        DoorShape::Gemini => {
            let body = gemini_error_response(
                gemini_http_status(gemini_google_status::PERMISSION_DENIED),
                gemini_google_status::PERMISSION_DENIED,
                "Fine-tuning is not available for virtual keys",
            );
            let status = axum::http::StatusCode::from_u16(gemini_http_status(
                gemini_google_status::PERMISSION_DENIED,
            ))
            .unwrap_or(axum::http::StatusCode::FORBIDDEN);
            (status, Json(body)).into_response()
        }
        DoorShape::Legacy => (
            axum::http::StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "Fine-tuning is not available for virtual keys"
            })),
        )
            .into_response(),
    }
}

/// Route-matrix classification of the five fine-tuning routes.
pub const FINE_TUNING_ROUTE_CLASS: RouteClass = RouteClass::DeniedForKeys;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_keys::models::KeyStatus;
    use proptest::prelude::*;
    use std::path::Path;

    /// Build an [`AuthenticatedKey`] with the given `model_access` list; all
    /// other constraints are unset (irrelevant to model access checks).
    fn key_with_access(model_access: Option<Vec<String>>) -> AuthenticatedKey {
        AuthenticatedKey {
            id: "test-key".to_string(),
            name: None,
            status: KeyStatus::Active,
            budget_limit_usd: None,
            token_budget: None,
            budget_window: None,
            current_spend_usd: 0.0,
            current_tokens_used: 0,
            window_start: None,
            requests_per_minute: None,
            tokens_per_minute: None,
            max_output_tokens: None,
            model_access,
            expires_at: None,
            loop_detection: None,
            priority: 0,
            budget_carryover: false,
            carryover_credit: 0.0,
        }
    }

    fn manager() -> (VirtualKeyManager, tempfile::NamedTempFile) {
        let temp = tempfile::NamedTempFile::new().unwrap();
        let mgr = VirtualKeyManager::new(Path::new(temp.path())).unwrap();
        (mgr, temp)
    }

    /// Req 6.1: a model present in the list is permitted (exact match).
    #[test]
    fn model_in_list_permitted() {
        let (mgr, _tmp) = manager();
        let key = key_with_access(Some(vec!["gpt-4".to_string(), "claude-3-opus".to_string()]));
        assert!(mgr.check_model_access(&key, "gpt-4").is_ok());
        assert!(mgr.check_model_access(&key, "claude-3-opus").is_ok());
    }

    /// Req 6.2: a model absent from the list is denied, carrying the requested
    /// model name and the permitted scope.
    #[test]
    fn model_not_in_list_denied() {
        let (mgr, _tmp) = manager();
        let allowed = vec!["gpt-4".to_string()];
        let key = key_with_access(Some(allowed.clone()));

        let err = mgr.check_model_access(&key, "gpt-3.5-turbo").unwrap_err();
        assert_eq!(
            err,
            AccessError::ModelDenied {
                model: "gpt-3.5-turbo".to_string(),
                allowed,
            }
        );
    }

    /// Req 6.1: matching is case-sensitive — a case-mismatched name is denied.
    #[test]
    fn model_match_is_case_sensitive() {
        let (mgr, _tmp) = manager();
        let key = key_with_access(Some(vec!["GPT-4".to_string()]));
        assert!(mgr.check_model_access(&key, "gpt-4").is_err());
        assert!(mgr.check_model_access(&key, "GPT-4").is_ok());
    }

    /// Req 6.3: no access list configured permits every model.
    #[test]
    fn none_list_permits_all() {
        let (mgr, _tmp) = manager();
        let key = key_with_access(None);
        assert!(mgr.check_model_access(&key, "gpt-4").is_ok());
        assert!(mgr.check_model_access(&key, "anything-at-all").is_ok());
    }

    /// Edge case: an empty list matches nothing and therefore denies all
    /// models. Create/update validation forbids empty `model_access`, so this
    /// is a defensive check documenting the deny-all fallback.
    #[test]
    fn empty_list_denies_all() {
        let (mgr, _tmp) = manager();
        let key = key_with_access(Some(vec![]));
        let err = mgr.check_model_access(&key, "gpt-4").unwrap_err();
        assert_eq!(
            err,
            AccessError::ModelDenied {
                model: "gpt-4".to_string(),
                allowed: vec![],
            }
        );
    }

    // --- Canonical effective-group resolution (task 3) --------------------

    fn config_from_yaml(yaml: &str) -> Config {
        let full = format!("server:\n  host: 127.0.0.1\n  port: 0\n{yaml}");
        serde_yaml::from_str(&full).unwrap()
    }

    fn resolve_name(config: &Config, model: &str) -> Result<String, &'static str> {
        match resolve_effective_model_group(config, model) {
            GroupResolution::Resolved(group) => Ok(group.name.clone()),
            GroupResolution::Ambiguous(_) => Err("ambiguous"),
            GroupResolution::Unknown => Err("unknown"),
        }
    }

    #[test]
    fn canonical_resolver_group_name_resolves() {
        let config = config_from_yaml(
            "providers: []\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: m1\n",
        );
        assert_eq!(resolve_name(&config, "g1").unwrap(), "g1");
    }

#[test]
fn canonical_resolver_member_resolves_to_unique_group() {
let config = config_from_yaml(
"providers: []\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: m1\n  - name: g2\n    models:\n      - provider: p\n        model: m2\n",
);
assert_eq!(resolve_name(&config, "m1").unwrap(), "g1");
assert_eq!(resolve_name(&config, "m2").unwrap(), "g2");
assert_eq!(resolve_name(&config, "m3"), Err("unknown"));
}

/// Ambiguous membership is a hard deny — never a guess.
#[test]
fn canonical_resolver_ambiguous_member_is_denied() {
let config = config_from_yaml(
"providers: []\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: shared\n  - name: g2\n    models:\n      - provider: p\n        model: shared\n",
);
assert_eq!(resolve_name(&config, "shared"), Err("ambiguous"));
// Explicit group names stay unambiguous.
assert_eq!(resolve_name(&config, "g1").unwrap(), "g1");
assert_eq!(resolve_name(&config, "g2").unwrap(), "g2");
}

// --- check_effective_model_access ------------------------------------

fn policy_config() -> Config {
config_from_yaml(
"providers:\n  - name: p\n    type: openai\n    base_url: http://localhost\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: m1\n      - provider: p\n        model: m2\n  - name: g2\n    models:\n      - provider: p\n        model: m3\n",
)
}

    /// Group-name grant permits every member of the group.
    #[test]
    fn effective_group_name_grant_permits_members() {
        let (mgr, _tmp) = manager();
        let config = policy_config();
        let key = key_with_access(Some(vec!["g1".to_string()]));
        for m in ["g1", "m1", "m2"] {
            assert!(
                mgr.check_effective_model_access(&config, &key, &EffectiveModel::unchanged(m))
                    .is_ok(),
                "{m} should be permitted via group grant"
            );
        }
        assert!(mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::unchanged("m3"))
            .is_err());
    }

    /// Member-name grant permits that member, but not siblings.
    #[test]
    fn effective_member_name_grant_permits_member_only() {
        let (mgr, _tmp) = manager();
        let config = policy_config();
        let key = key_with_access(Some(vec!["m1".to_string()]));
        assert!(
            mgr.check_effective_model_access(&config, &key, &EffectiveModel::unchanged("m1"))
                .is_ok()
        );
        assert!(
            mgr.check_effective_model_access(&config, &key, &EffectiveModel::unchanged("m2"))
                .is_err()
        );
    }

    /// Ambiguity denies even an unrestricted key: no group can be pinned.
    #[test]
    fn effective_ambiguous_member_denied_even_without_list() {
        let (mgr, _tmp) = manager();
let config = config_from_yaml(
"providers:\n  - name: p\n    type: openai\n    base_url: http://localhost\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: shared\n  - name: g2\n    models:\n      - provider: p\n        model: shared\n",
);
let key = key_with_access(None);
        let err = mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::unchanged("shared"))
            .unwrap_err();
        assert!(matches!(err, PolicyDenial::AmbiguousGroup { .. }));
    }

    /// Authorization uses the post-rewrite effective model: a rewrite from a
    /// denied raw name to a granted effective model is permitted only when
    /// the EFFECTIVE model is granted; a rewrite from an allowed raw name to
    /// a denied effective model is rejected (scope can never widen).
    #[test]
    fn effective_authorization_uses_post_rewrite_model() {
        let (mgr, _tmp) = manager();
        let config = policy_config();
        // Grant covers m2 only.
        let key = key_with_access(Some(vec!["m2".to_string()]));
        // Raw name denied, effective allowed → allowed (decision on effective).
        assert!(mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::new("m1", "m2"))
            .is_ok());
        // Raw name allowed, effective denied → denied (no widening).
        assert!(mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::new("m2", "m1"))
            .is_err());
    }

    /// Discovery/invocation consistency at the policy layer: with both groups
    /// granted, the ambiguous shared member stays denied while every unique
    /// member resolves AND is permitted — the same mapping drives both.
    #[test]
    fn effective_policy_consistent_with_resolver() {
        let (mgr, _tmp) = manager();
let config = config_from_yaml(
"providers:\n  - name: p\n    type: openai\n    base_url: http://localhost\nmodel_groups:\n  - name: g1\n    models:\n      - provider: p\n        model: m1\n      - provider: p\n        model: shared\n  - name: g2\n    models:\n      - provider: p\n        model: m3\n      - provider: p\n        model: shared\n",
);
let key = key_with_access(Some(vec!["g1".to_string(), "g2".to_string()]));
        // Ambiguous member: denied even with both groups granted.
        let err = mgr
            .check_effective_model_access(&config, &key, &EffectiveModel::unchanged("shared"))
            .unwrap_err();
        assert!(matches!(err, PolicyDenial::AmbiguousGroup { .. }));
        // Unique members: resolver and policy agree (resolved ⇒ permitted).
        for model in ["m1", "m3"] {
            assert!(matches!(
                resolve_effective_model_group(&config, model),
                GroupResolution::Resolved(_)
            ));
            assert!(
                mgr.check_effective_model_access(&config, &key, &EffectiveModel::unchanged(model))
                    .is_ok(),
                "{model} should be permitted via its group grant"
            );
        }
    }

    // --- fine-tuning denial helper ----------------------------------------

    /// All five routes deny for an authenticated key, in optional and
    /// required mode alike (key_authenticated=true covers both).
    #[test]
    fn fine_tuning_denied_for_authenticated_keys() {
        for (method, path) in [
            ("POST", "/v1/fine_tuning/jobs"),
            ("GET", "/v1/fine_tuning/jobs"),
            ("GET", "/v1/fine_tuning/jobs/ftch-123"),
            ("POST", "/v1/fine_tuning/jobs/ftch-123/cancel"),
            ("GET", "/v1/fine_tuning/jobs/ftch-123/events"),
        ] {
            assert_eq!(
                fine_tuning_route_decision(method, path, true),
                FineTuningDecision::Deny,
                "{method} {path} must deny for authenticated keys"
            );
            assert_eq!(
                fine_tuning_route_decision(method, path, false),
                FineTuningDecision::Allow,
                "{method} {path} must keep existing behavior without a key"
            );
        }
    }

    /// Non-fine-tuning routes are never touched by the helper.
    #[test]
    fn non_fine_tuning_routes_allowed() {
        for (method, path) in [
            ("POST", "/v1/chat/completions"),
            ("GET", "/v1/models"),
            ("POST", "/v1/embeddings"),
            ("GET", "/v1beta/models"),
        ] {
            assert_eq!(
                fine_tuning_route_decision(method, path, true),
                FineTuningDecision::Allow
            );
        }
    }

/// Query strings and look-alike paths must not slip a denied route past
/// the classifier (nor deny unrelated routes).
#[test]
fn fine_tuning_classifier_is_exact() {
    assert!(is_fine_tuning_route(
        "GET",
        "/v1/fine_tuning/jobs?limit=10"
    ));
    assert!(!is_fine_tuning_route("GET", "/v1/fine_tuning"));
    assert!(!is_fine_tuning_route("POST", "/v1/fine_tuning/jobs/ftch-1"));
    assert!(!is_fine_tuning_route("DELETE", "/v1/fine_tuning/jobs/ftch-1"));
    assert!(!is_fine_tuning_route("GET", "/v1/assistants"));
}

/// Segment-boundary and case robustness (review finding 7): the `jobs`
/// suffix matches exactly on path-segment boundaries — `jobs`, `jobs/`,
/// `jobs/{id}`, `jobs/{id}/cancel`, `jobs/{id}/events` — while
/// `jobsx`, the unmounted hyphen variant, upper-case paths, and
/// percent-encoded look-alikes stay unclassified. Case-sensitivity
/// mirrors axum's default (case-sensitive) route matching; none of
/// these variants reach a fine-tuning handler.
#[test]
fn fine_tuning_classifier_matches_segment_boundaries_only() {
    // Trailing slash still names the list/create route (empty segments
    // are filtered).
    for (method, path) in [
        ("POST", "/v1/fine_tuning/jobs/"),
        ("GET", "/v1/fine_tuning/jobs/"),
        ("GET", "/v1/fine_tuning/jobs/ftch-123/"),
        ("GET", "/v1/fine_tuning/jobs/ftch-123/events/"),
    ] {
        assert!(
            is_fine_tuning_route(method, path),
            "{method} {path} must classify as a denied fine-tuning route"
        );
    }

// Segment-boundary misses: never classified, never denied.
for (method, path) in [
("POST", "/v1/fine_tuning/jobsx"),
("GET", "/v1/fine_tuning/jobsx/ftch-123"),
("GET", "/v1/fine_tuning/jobs/ftch-123/eventsx"),
("GET", "/v1/fine_tuning/jobs/ftch-123/cancel/x"),
// Hyphen variant IS denied (Wave 2 finding 6): the deny must not
// depend on the provider spelling, so it is classified even though
// the current route table mounts only the canonical spelling.
("POST", "/v1/fine-tuning/jobsx"),
// Case-sensitive like axum: upper-case paths 404 at the router.
("POST", "/V1/FINE_TUNING/JOBS"),
("GET", "/V1/FINE_TUNING/JOBS/ftch-123"),
("GET", "/v1/Fine_Tuning/jobs"),
// Percent-encoded look-alikes are not decoded by the matcher
// (raw-path matching): the encoded form is a different path.
("GET", "/v1/fine_tuning/jobs%2Fftch-123"),
("GET", "/v1/fine%5Ftuning/jobs"),
("GET", "/v1/fine_tuning/%6Aobs"),
// Extra prefix/suffix segments around the route never match.
("GET", "/api/v1/fine_tuning/jobs"),
("GET", "/v1/fine_tuning/jobs/ftch-123/extra/events"),
] {
assert!(
!is_fine_tuning_route(method, path),
"{method} {path} must NOT classify as a denied fine-tuning route"
);
}
}

/// Alternate provider spellings and prefix variants are denied for
/// authenticated keys too (Wave 2 finding 6): `fine-tuning` vs
/// `fine_tuning`, with or without the `/v1` prefix, and the
/// fine-tuning-owned files/content/checkpoints subpaths.
#[test]
fn fine_tuning_classifier_covers_provider_spelling_variants() {
for (method, path) in [
// Hyphen spelling, canonical /v1 prefix.
("POST", "/v1/fine-tuning/jobs"),
("GET", "/v1/fine-tuning/jobs"),
("GET", "/v1/fine-tuning/jobs/ftch-123"),
("POST", "/v1/fine-tuning/jobs/ftch-123/cancel"),
("GET", "/v1/fine-tuning/jobs/ftch-123/events"),
// No /v1 prefix (root-mounted alternate provider spelling).
("POST", "/fine-tuning/jobs"),
("GET", "/fine-tuning/jobs/ftch-123"),
("GET", "/fine_tuning/jobs"),
("POST", "/fine_tuning/jobs"),
// Fine-tuning-owned file artifacts and checkpoints.
("GET", "/v1/fine_tuning/files"),
("GET", "/v1/fine_tuning/files/file-123"),
("GET", "/v1/fine_tuning/files/file-123/content"),
("GET", "/v1/fine-tuning/files/file-123/content"),
("GET", "/v1/fine_tuning/jobs/ftch-123/checkpoints"),
("GET", "/v1/fine_tuning/checkpoints/ckpt-1"),
] {
assert!(
is_fine_tuning_route(method, path),
"{method} {path} must classify as a denied fine-tuning route"
);
}
}

/// Method matching is case-insensitive on the HTTP verb (verbs are
/// case-sensitive per RFC 7230 but servers treat them canonically);
/// every other verb on a fine-tuning path stays unclassified.
#[test]
fn fine_tuning_classifier_method_handling() {
    assert!(is_fine_tuning_route("post", "/v1/fine_tuning/jobs"));
    assert!(is_fine_tuning_route("get", "/v1/fine_tuning/jobs/ftch-1"));
    assert!(!is_fine_tuning_route("put", "/v1/fine_tuning/jobs/ftch-1"));
    assert!(!is_fine_tuning_route("patch", "/v1/fine_tuning/jobs"));
}

    #[test]
    fn fine_tuning_route_class_is_denied_for_keys() {
        assert_eq!(FINE_TUNING_ROUTE_CLASS, RouteClass::DeniedForKeys);
        assert!(!FINE_TUNING_ROUTE_CLASS.is_billable());
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

        // Feature: virtual-key-management, Property 12: For a key with a
        // Model_Access_List and any requested model name, check_model_access
        // permits IFF the model appears in the list (case-sensitive exact
        // match). For a key with model_access = None, ALL models are permitted.
        // Validates: Requirements 6.1, 6.2, 6.3
        #[test]
        fn prop_model_access_membership_iff(
            list in prop::collection::vec("[A-Za-z0-9._/-]{1,16}", 1..8),
            requested in "[A-Za-z0-9._/-]{1,16}",
        ) {
            let (mgr, _tmp) = manager();
            let key = key_with_access(Some(list.clone()));
            let result = mgr.check_model_access(&key, &requested);

            if list.iter().any(|entry| entry == &requested) {
                // In the list → permitted.
                prop_assert!(result.is_ok());
            } else {
                // Not in the list → denied with the requested model + full scope.
                prop_assert_eq!(
                    result.unwrap_err(),
                    AccessError::ModelDenied {
                        model: requested.clone(),
                        allowed: list.clone(),
                    }
                );
            }
        }

        // Feature: virtual-key-management, Property 12: a key with
        // model_access = None permits every requested model.
        // Validates: Requirements 6.3
        #[test]
        fn prop_none_list_permits_all(requested in "\\PC{0,32}") {
            let (mgr, _tmp) = manager();
            let key = key_with_access(None);
            prop_assert!(mgr.check_model_access(&key, &requested).is_ok());
        }

        // Feature: virtual-key-management, Property 12: matching is
        // case-sensitive — a differing-case variant absent from the list is
        // denied, while the exact-case entry is permitted.
        // Validates: Requirements 6.1, 6.2
        #[test]
        fn prop_model_access_case_sensitive(model in "[a-z][a-z0-9]{0,15}") {
            let upper = model.to_ascii_uppercase();
            // First char is always an ascii lowercase letter, so the uppercase
            // variant is guaranteed to differ from the original.
            prop_assume!(upper != model);

            let (mgr, _tmp) = manager();
            // List holds only the uppercase variant.
            let key = key_with_access(Some(vec![upper.clone()]));

            // Lower-case request is not an exact match → denied.
            prop_assert_eq!(
                mgr.check_model_access(&key, &model).unwrap_err(),
                AccessError::ModelDenied {
                    model: model.clone(),
                    allowed: vec![upper.clone()],
                }
            );
            // Exact-case request → permitted.
            prop_assert!(mgr.check_model_access(&key, &upper).is_ok());
        }
    }
}
