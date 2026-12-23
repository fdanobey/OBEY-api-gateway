//! Pure RBAC permission matrix for the admin and dashboard surfaces
//! (admin-sso-rbac-mfa, task 3; Reqs 2.2-2.5).
//!
//! This module is the single authorization seam: given a [`Role`], an HTTP
//! method, and a request path, [`permits`] decides allow/deny with a
//! fail-closed default. It is a pure function of its inputs — no I/O, no
//! async, no globals, no router — so the whole matrix is unit-testable
//! without a running server.
//!
//! # Path contract
//!
//! `path` is the request path relative to the mounted surface root. The
//! middleware strips the configured `admin.path` / `dashboard.path` prefix
//! before calling [`permits`]; passing an already-relative path works
//! directly. A leading `/admin` or `/dashboard` segment is tolerated and
//! stripped so default deployments behave identically either way, and a
//! path outside both surfaces is classified by the admin matrix (the
//! fail-closed rules below make that safe).
//!
//! # Fallback rule (fail closed)
//!
//! Every (method, path) pair resolves through exactly one table class. An
//! unclassified pair resolves as follows:
//!
//! * `GET`/`HEAD`/`OPTIONS` on an unclassified path is **denied** for every
//!   role (unknown reads fail closed rather than leaking a new endpoint to
//!   viewers).
//! * Every other method (mutations: `POST`/`PUT`/`PATCH`/`DELETE` and any
//!   non-standard verb) on an unclassified path requires **admin**.
//!
//! Roles are cumulative (`admin ⊇ operator ⊇ viewer`), so "admin" also
//! covers operator and viewer.

use axum::http::Method;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

/// Fixed admin roles (admin-sso-rbac-mfa Req 2.1), cumulative in order:
/// [`Role::Admin`] ⊇ [`Role::Operator`] ⊇ [`Role::Viewer].
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Full control: configuration, users/roles, SSO/MFA administration,
    /// history rollback and audit, plus everything operator allows.
    Admin,
    /// Operational control: virtual keys, guardrails, prompts, webhooks,
    /// circuit-breaker and cache operations, plus everything viewer allows.
    Operator,
    /// Read-only views.
    Viewer,
}

impl Role {
    /// The wire/storage representation (lowercase, matches serde).
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Admin => "admin",
            Role::Operator => "operator",
            Role::Viewer => "viewer",
        }
    }

    /// Cumulative hierarchy: `role.at_least(required)` is true when `role`
    /// holds every permission `required` holds.
    pub fn at_least(self, required: Role) -> bool {
        self <= required
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Role {
    type Err = UnknownRoleError;

    /// Parses the lowercase wire form; anything else (including uppercase
    /// and whitespace) is rejected — role strings never come from config
    /// defaults, only from the admin UI and the user store.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "admin" => Ok(Role::Admin),
            "operator" => Ok(Role::Operator),
            "viewer" => Ok(Role::Viewer),
            _ => Err(UnknownRoleError),
        }
    }
}

/// Error returned by [`Role::from_str`] / [`str::parse`] for a role string
/// outside the fixed `admin`/`operator`/`viewer` vocabulary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct UnknownRoleError;

impl fmt::Display for UnknownRoleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("unknown role: expected one of admin, operator, viewer")
    }
}

impl std::error::Error for UnknownRoleError {}

/// One RBAC class from the design matrix (design.md "RBAC matrix"). Each
/// enumerated route maps to exactly one class; the class decides the
/// minimum role per method family.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RouteClass {
    /// Pre-auth login surface (`/auth/login`, `/auth/callback`,
    /// `/auth/local/login`, `/auth/mfa/verify`, `/auth/logout`): reachable
    /// without a session; the middleware throttles instead of authorizing.
    PreAuth,
/// Self-service MFA and own-session management (`/auth/mfa/enroll`,
/// `/auth/mfa/disable`, `/auth/sessions`, `/auth/sessions/{id}`): any
/// authenticated role. Per-session revoke keeps its ownership check in
/// the handler (the caller may only revoke sessions it owns).
SelfService,
    /// Configuration, users/roles, SSO/MFA administration, history
    /// rollback and audit views: admin only.
    AdminOnly,
    /// Operational reads and mutations (keys, guardrails, prompts,
    /// webhooks, deprecations, updates, log cleanup, breaker/cache ops):
    /// GET/HEAD viewer, mutations operator.
    Operational,
    /// Read-only views (dashboards, stats, cost reports, status): viewer.
    ReadOnly,
}

impl RouteClass {
    /// Resolve the (method, class) pair to the minimum role required.
    /// [`RouteClass::PreAuth`] is allowed before authentication, so it has
    /// no role requirement; callers treat it as "authorization not
    /// applicable" (still true for every role). A mutation verb on a
    /// read-only class fails closed to admin.
    pub fn minimum_role(self, method: &Method) -> Option<Role> {
        match self {
            RouteClass::PreAuth | RouteClass::SelfService => None,
            RouteClass::AdminOnly => Some(Role::Admin),
            RouteClass::Operational => {
                if is_read(method) {
                    Some(Role::Viewer)
                } else {
                    Some(Role::Operator)
                }
            }
            RouteClass::ReadOnly => {
                if is_read(method) {
                    Some(Role::Viewer)
                } else {
                    Some(Role::Admin)
                }
            }
        }
    }
}

/// One row of the classification table: an exact relative path plus the
/// class it belongs to. Method split happens inside the class (see
/// [`RouteClass::minimum_role`]).
struct RouteRow {
    path: &'static str,
    class: RouteClass,
}

/// Pre-auth login surface (design.md component 7). Throttled by
/// `AdminThrottleState`, not authorized.
const PRE_AUTH: &[RouteRow] = &[
    RouteRow {
        path: "/auth/login",
        class: RouteClass::PreAuth,
    },
    RouteRow {
        path: "/auth/callback",
        class: RouteClass::PreAuth,
    },
    RouteRow {
        path: "/auth/local/login",
        class: RouteClass::PreAuth,
    },
    RouteRow {
        path: "/auth/mfa/verify",
        class: RouteClass::PreAuth,
    },
    RouteRow {
        path: "/auth/logout",
        class: RouteClass::PreAuth,
    },
];

/// Self-service MFA/sessions (own resources only). Any authenticated role.
const SELF_SERVICE: &[RouteRow] = &[
    RouteRow {
        path: "/auth/mfa/enroll",
        class: RouteClass::SelfService,
    },
    RouteRow {
        path: "/auth/mfa/disable",
        class: RouteClass::SelfService,
    },
RouteRow {
 path: "/auth/sessions",
 class: RouteClass::SelfService,
},
RouteRow {
 path: "/auth/sessions/{id}",
 class: RouteClass::SelfService,
},
];

/// Admin-only surface: config save/reload/restore, users and roles, SSO
/// and MFA administration, history rollback, audit view.
const ADMIN_ONLY: &[RouteRow] = &[
    // Config API (admin/mod.rs config_api).
    RouteRow {
        path: "/config",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/memory",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/validate",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/reload",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/export",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/import",
        class: RouteClass::AdminOnly,
    },
    // Config history (config_history/admin.rs), nested under /config.
    RouteRow {
        path: "/config/history",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/history/diff",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/history/{id}",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/config/history/{id}/restore",
        class: RouteClass::AdminOnly,
    },
    // User, role, SSO and MFA administration (admin-sso-rbac-mfa).
    RouteRow {
        path: "/auth/users",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/auth/users/{username}",
        class: RouteClass::AdminOnly,
    },
 RouteRow {
 path: "/auth/users/{username}/role",
 class: RouteClass::AdminOnly,
 },
    // Admin session management for a target user (middleware agent
    // coordination): listing and revoking ANOTHER user's sessions is
    // privileged, not self-service — the self-service rows below only
    // cover a caller's own `/auth/sessions*`. Without these rows the
    // stage-3 middleware carried a load-bearing path override.
    RouteRow {
        path: "/auth/users/{username}/sessions",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/auth/users/{username}/sessions/{id}",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/auth/users/{username}/mfa/reset",
        class: RouteClass::AdminOnly,
    },
    RouteRow {
        path: "/auth/settings",
        class: RouteClass::AdminOnly,
    },
RouteRow {
path: "/auth/audit",
class: RouteClass::AdminOnly,
},
// Master-key rotation (master-key-kms-rotation, Req 5.1): rewrites
// every stored ciphertext and the config file, so it is a destructive
// secrets-administration mutation — admin only, like the config save it
// reuses (NOT operator-level breaker/cache ops).
RouteRow {
path: "/secrets/rotate-key",
class: RouteClass::AdminOnly,
},
];

/// Operational class: keys, guardrails, prompts, webhooks, deprecations,
/// updates, log cleanup, breaker/cache/cooldown operations. Reads viewer,
/// mutations operator.
const OPERATIONAL: &[RouteRow] = &[
    // Virtual keys (virtual_keys/admin.rs under /keys).
    RouteRow {
        path: "/keys",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/keys/{id}",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/keys/{id}/revoke",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/keys/{id}/usage",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/keys/{id}/reset",
        class: RouteClass::Operational,
    },
    // Loop detection guardrails (loop_detection/admin.rs under /loop-detection).
    RouteRow {
        path: "/loop-detection/sessions",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/loop-detection/sessions/{id}",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/loop-detection/sessions/{id}/reset",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/loop-detection/stats",
        class: RouteClass::Operational,
    },
    // Memory administration (memory/admin.rs under /memory).
    RouteRow {
        path: "/memory/entries",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/entries/{id}",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/entries/{id}/supersede",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/search",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/export",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/consolidate",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/consolidation/status",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/namespaces/{namespace}",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/namespaces",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/qdrant/collection",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/qdrant/reconcile",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/stats",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/memory/projects",
        class: RouteClass::Operational,
    },
    // Prompt library (prompt_library/admin.rs under /prompt-library).
    RouteRow {
        path: "/prompt-library/prompts",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}/versions",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}/diff",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}/promote",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}/promotions",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/prompts/{id}/labels",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/prompt-library/config",
        class: RouteClass::Operational,
    },
    // Tool compression admin (admin/tool_compression.rs under /tool-compression).
    RouteRow {
        path: "/tool-compression/feedback",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/tool-compression/feedback/reset",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/tool-compression/feedback/lock",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/tool-compression/descriptions/recompute",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/tool-compression/descriptions",
        class: RouteClass::Operational,
    },
    // Webhooks (webhooks/admin.rs under /webhooks).
    RouteRow {
        path: "/webhooks",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/webhooks/test",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/webhooks/deliveries",
        class: RouteClass::Operational,
    },
    // Model deprecations.
    RouteRow {
        path: "/model-deprecations",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/model-deprecations/scan",
        class: RouteClass::Operational,
    },
    // Update system (admin/mod.rs updates_api under /updates).
    RouteRow {
        path: "/updates/status",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/updates/check",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/updates/apply",
        class: RouteClass::Operational,
    },
    // OAuth credential management for upstream providers.
    RouteRow {
        path: "/oauth/openai/login",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/openai/complete",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/openai/status",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/openai/usage",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/openai/logout",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/github-copilot/login",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/github-copilot/cancel",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/github-copilot/logout",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/github-copilot/status",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/oauth/github-copilot/usage",
        class: RouteClass::Operational,
    },
    // Operational mutations: metrics, circuit breaker, provider budgets,
    // connection testing, log cleanup.
    RouteRow {
        path: "/metrics/reset-active",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/circuit-breaker/reset",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/providers/models",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/providers/{name}/budget/reset",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/test-connection",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/logs",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/logs/cleanup",
        class: RouteClass::Operational,
    },
    // Smart routing (admin/mod.rs smart_routing_api under /smart-routing):
    // configuration and training mutations are operator; reads below.
    RouteRow {
        path: "/smart-routing/config",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/smart-routing/simulate",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/smart-routing/model/download",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/smart-routing/model/train",
        class: RouteClass::Operational,
    },
    RouteRow {
        path: "/smart-routing/ab-test",
        class: RouteClass::Operational,
    },
    // ONNX runtime installation.
    RouteRow {
        path: "/onnx/install",
        class: RouteClass::Operational,
    },
];

/// Read-only views: GET/HEAD only in the router; viewer and above.
const READ_ONLY: &[RouteRow] = &[
RouteRow {
path: "/circuit-breaker/states",
class: RouteClass::ReadOnly,
},
// Redacted key-status read (master-key-kms-rotation, Req 5.1): no key
// material, viewer.
RouteRow {
path: "/secrets/key-status",
class: RouteClass::ReadOnly,
},
    RouteRow {
        path: "/web-search/status",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/cost-reports",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/cost-reports/reconcile",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/telemetry/status",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/security-status",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/providers/{name}/budget",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/smart-routing/optimizer-state",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/smart-routing/budget",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/smart-routing/model/status",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/smart-routing/model/train/status",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/smart-routing/ab-test/results",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/onnx/status",
        class: RouteClass::ReadOnly,
    },
    // Admin SPA shell and static assets.
    RouteRow {
        path: "/",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/index.html",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/icon.ico",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/logo.jpg",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/menu_logo.jpg",
        class: RouteClass::ReadOnly,
    },
    // Dashboard routes (dashboard/mod.rs), relative to the dashboard root.
    // `/memory` and `/memory/snapshot` share a handler; both are enumerated
    // so neither falls through to the unclassified-read denial.
    RouteRow {
        path: "/ws",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/metrics",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/memory",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/memory/snapshot",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/errors",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/rate-history",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/tool-compression/config",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/tool-compression/overrides",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/tool-compression/stats",
        class: RouteClass::ReadOnly,
    },
    RouteRow {
        path: "/tool-compression/activity",
        class: RouteClass::ReadOnly,
    },
    // Dashboard tool-compression test endpoint: POST but a pure
    // simulation with no state change; classified read-only-viewer for
    // method parity with its GET siblings.
    RouteRow {
        path: "/tool-compression/test",
        class: RouteClass::ReadOnly,
    },
];

/// All classification tables, order irrelevant (rows are disjoint by the
/// `every_route_resolves_to_exactly_one_class` test).
const TABLES: &[&[RouteRow]] = &[PRE_AUTH, SELF_SERVICE, ADMIN_ONLY, OPERATIONAL, READ_ONLY];

/// True for methods that never mutate server state. `OPTIONS` counts as a
/// read: it is the CORS preflight verb and `csrf_check` treats it as safe.
fn is_read(method: &Method) -> bool {
    matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS)
}

/// True when `candidate` matches a table row path, with `{param}` segments
/// matching exactly one non-empty literal segment.
fn path_matches(pattern: &str, candidate: &str) -> bool {
    let mut pattern_segments = pattern.split('/').filter(|s| !s.is_empty());
    let mut candidate_segments = candidate.split('/').filter(|s| !s.is_empty());
    loop {
        match (pattern_segments.next(), candidate_segments.next()) {
            (None, None) => return true,
            (Some(pattern_segment), Some(candidate_segment)) => {
                let is_parameter = pattern_segment.starts_with('{') && pattern_segment.ends_with('}');
                if !is_parameter && pattern_segment != candidate_segment {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Strip a leading `/admin` or `/dashboard` surface prefix, normalizing the
/// path to its form relative to the mounted root. A bare surface root
/// normalizes to `/`.
fn strip_surface_prefix(path: &str) -> &str {
    let trimmed = path.trim_start_matches('/');
    for surface in ["admin", "dashboard"] {
        if let Some(rest) = trimmed.strip_prefix(surface) {
            if let Some(rest) = rest.strip_prefix('/') {
                if rest.is_empty() {
                    return "/";
                }
                return rest;
            }
            return "/";
        }
    }
    if trimmed.is_empty() {
        "/"
    } else {
        trimmed
    }
}

/// Classify a surface-relative path into exactly one [`RouteClass`], or
/// `None` when the path is not enumerated anywhere (the fail-closed
/// fallback in [`permits`] then applies).
pub fn classify(path: &str) -> Option<RouteClass> {
    let relative = strip_surface_prefix(path);
    let relative = relative.trim_end_matches('/');
    let relative = if relative.is_empty() { "/" } else { relative };
    // Longest-pattern-first so a literal path never loses to a sibling
    // `{param}` pattern (e.g. `/config/history/diff` vs `/{id}`).
    let mut best: Option<(usize, RouteClass)> = None;
    for table in TABLES {
        for row in *table {
            if path_matches(row.path, relative) {
                let specificity = row.path.split('/').filter(|s| !s.is_empty()).count();
                let is_literal = !row.path.contains('{');
                let rank = (specificity + usize::from(is_literal)) * 2 + usize::from(is_literal);
                if best.map_or(true, |(best_rank, _)| rank > best_rank) {
                    best = Some((rank, row.class));
                }
            }
        }
    }
    best.map(|(_, class)| class)
}

/// The pure permission matrix: does `role` holding `method` on `path`
/// succeed? Fail-closed for every unclassified (method, path) pair —
/// unclassified reads are denied for all roles and unclassified mutations
/// require admin.
pub fn permits(role: Role, method: &Method, path: &str) -> bool {
    match classify(path) {
        Some(class) => match class.minimum_role(method) {
            Some(required) => role.at_least(required),
            None => true,
        },
        None => {
            if is_read(method) {
                false
            } else {
                role.at_least(Role::Admin)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
use axum::http::Method;

/// Every role, most-privileged first (test helper).
const ALL_ROLES: [Role; 3] = [Role::Admin, Role::Operator, Role::Viewer];

// ─── Role ─────────────────────────────────────────────────────────────

#[test]
fn role_serde_roundtrip_lowercase() {
    for role in ALL_ROLES {
            let serialized = serde_json::to_string(&role).unwrap();
            assert_eq!(serialized, format!("\"{}\"", role.as_str()));
            let parsed: Role = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, role);
        }
    }

    #[test]
    fn role_display_matches_wire_form() {
        assert_eq!(Role::Admin.to_string(), "admin");
        assert_eq!(Role::Operator.to_string(), "operator");
        assert_eq!(Role::Viewer.to_string(), "viewer");
    }

    #[test]
    fn role_fromstr_accepts_exact_lowercase_only() {
        assert_eq!("admin".parse::<Role>().unwrap(), Role::Admin);
        assert_eq!("operator".parse::<Role>().unwrap(), Role::Operator);
        assert_eq!("viewer".parse::<Role>().unwrap(), Role::Viewer);
        for rejected in ["Admin", "ADMIN", " admin", "admin ", "root", "", "superuser"] {
            assert!(
                rejected.parse::<Role>().is_err(),
                "{rejected:?} must not parse as a role"
            );
        }
    }

    #[test]
    fn role_hierarchy_is_cumulative() {
        assert!(Role::Admin.at_least(Role::Admin));
        assert!(Role::Admin.at_least(Role::Operator));
        assert!(Role::Admin.at_least(Role::Viewer));
        assert!(Role::Operator.at_least(Role::Operator));
        assert!(Role::Operator.at_least(Role::Viewer));
        assert!(!Role::Operator.at_least(Role::Admin));
        assert!(Role::Viewer.at_least(Role::Viewer));
        assert!(!Role::Viewer.at_least(Role::Operator));
        assert!(!Role::Viewer.at_least(Role::Admin));
    }

    // ─── Enumeration integrity ────────────────────────────────────────────

    /// Every enumerated route resolves to exactly one class: no path
    /// appears in two tables, and every table row classifies back to its
    /// own class (guarding against accidental pattern shadowing).
    #[test]
    fn every_route_resolves_to_exactly_one_class() {
        let mut seen: Vec<&str> = Vec::new();
        for table in TABLES {
            for row in *table {
                assert!(
                    !seen.contains(&row.path),
                    "route {} enumerated in more than one class",
                    row.path
                );
                seen.push(row.path);
            }
        }
        for table in TABLES {
            for row in *table {
                assert_eq!(
                    classify(row.path),
                    Some(row.class),
                    "route {} must resolve to its declared class",
                    row.path
                );
        assert_eq!(
            classify(&format!("/admin{}", row.path)),
            Some(row.class),
            "route {} must resolve identically with the /admin prefix",
            row.path
        );
    }
}
}

/// Master-key rotation is admin-only (master-key-kms-rotation, Req 5.1):
/// it rewrites every stored ciphertext, so neither operator nor viewer
/// may trigger it. The redacted key-status read stays viewer-reachable.
#[test]
fn master_key_rotation_is_admin_only_and_key_status_is_viewer_readable() {
    for role in [Role::Operator, Role::Viewer] {
        assert!(
            !permits(role, &Method::POST, "/secrets/rotate-key"),
            "{role} must not rotate the master key"
        );
    }
    assert!(permits(Role::Admin, &Method::POST, "/secrets/rotate-key"));
    assert!(permits(Role::Admin, &Method::POST, "/admin/secrets/rotate-key"));
    for role in ALL_ROLES {
        assert!(
            permits(role, &Method::GET, "/secrets/key-status"),
            "{role} must read the redacted key status"
        );
        assert!(
            permits(role, &Method::GET, "/admin/secrets/key-status"),
            "{role} must read the redacted key status with the /admin prefix"
        );
    }
    // A mutation on the read-only key-status path fails closed to admin.
    assert!(!permits(Role::Operator, &Method::POST, "/secrets/key-status"));
    assert!(permits(Role::Admin, &Method::POST, "/secrets/key-status"));
}

/// The enumeration covers the actual admin router: every route
/// registered in `admin/mod.rs` and its nested routers appears in the
/// table (count guard — 49 registrations in admin/mod.rs itself plus
/// the nested config-history, virtual-keys, loop-detection, memory,
/// prompt-library, tool-compression and webhook routers).
#[test]
fn admin_router_routes_are_all_enumerated() {
    let registered: &[&str] = &[
        // admin/mod.rs Router root (49 .route() registrations in the
        // file, including nested-router leaves).
        "/config",
        "/config/memory",
            "/config/validate",
            "/config/reload",
            "/config/export",
            "/config/import",
            "/onnx/status",
            "/onnx/install",
            "/updates/status",
            "/updates/check",
            "/updates/apply",
            "/smart-routing/config",
            "/smart-routing/simulate",
            "/smart-routing/optimizer-state",
            "/smart-routing/budget",
            "/smart-routing/model/status",
            "/smart-routing/model/download",
            "/smart-routing/model/train",
            "/smart-routing/model/train/status",
            "/smart-routing/ab-test",
            "/smart-routing/ab-test/results",
            "/model-deprecations",
            "/model-deprecations/scan",
            "/keys",
            "/keys/{id}",
            "/keys/{id}/revoke",
            "/keys/{id}/usage",
            "/keys/{id}/reset",
            "/providers/models",
            "/providers/{name}/budget",
            "/providers/{name}/budget/reset",
            "/test-connection",
            "/oauth/openai/login",
            "/oauth/openai/complete",
            "/oauth/openai/status",
            "/oauth/openai/usage",
            "/oauth/openai/logout",
            "/oauth/github-copilot/login",
            "/oauth/github-copilot/cancel",
            "/oauth/github-copilot/logout",
            "/oauth/github-copilot/status",
            "/oauth/github-copilot/usage",
            "/metrics/reset-active",
            "/circuit-breaker/states",
            "/circuit-breaker/reset",
            "/secrets/rotate-key",
            "/secrets/key-status",
            "/web-search/status",
            "/cost-reports",
            "/cost-reports/reconcile",
            "/telemetry/status",
            "/security-status",
            "/logs",
            "/logs/cleanup",
            "/",
            // config_history/admin.rs nested under /config/history.
            "/config/history",
            "/config/history/diff",
            "/config/history/{id}",
            "/config/history/{id}/restore",
            // loop_detection/admin.rs nested under /loop-detection.
            "/loop-detection/sessions",
            "/loop-detection/sessions/{id}",
            "/loop-detection/sessions/{id}/reset",
            "/loop-detection/stats",
            // memory/admin.rs nested under /memory.
            "/memory/entries",
            "/memory/entries/{id}",
            "/memory/entries/{id}/supersede",
            "/memory/search",
            "/memory/export",
            "/memory/consolidate",
            "/memory/consolidation/status",
            "/memory/namespaces/{namespace}",
            "/memory/namespaces",
            "/memory/stats",
            "/memory/projects",
            "/memory/qdrant/collection",
            "/memory/qdrant/reconcile",
            // prompt_library/admin.rs nested under /prompt-library.
            "/prompt-library/prompts",
            "/prompt-library/prompts/{id}",
            "/prompt-library/prompts/{id}/versions",
            "/prompt-library/prompts/{id}/diff",
            "/prompt-library/prompts/{id}/promote",
            "/prompt-library/prompts/{id}/promotions",
            "/prompt-library/prompts/{id}/labels",
            "/prompt-library/config",
            // admin/tool_compression.rs nested under /tool-compression.
            "/tool-compression/feedback",
            "/tool-compression/feedback/reset",
            "/tool-compression/feedback/lock",
            "/tool-compression/descriptions/recompute",
            "/tool-compression/descriptions",
            // webhooks/admin.rs nested under /webhooks.
            "/webhooks",
            "/webhooks/test",
            "/webhooks/deliveries",
        ];
        for route in registered {
            assert!(
                classify(route).is_some(),
                "registered admin route {route} is missing from the RBAC table"
            );
        }
    }

    /// The enumeration covers the actual dashboard router.
    #[test]
    fn dashboard_router_routes_are_all_enumerated() {
        let registered: &[&str] = &[
            "/ws",
            "/metrics",
            "/memory",
            "/memory/snapshot",
            "/errors",
            "/logs",
            "/rate-history",
            "/tool-compression/config",
            "/tool-compression/overrides",
            "/tool-compression/stats",
            "/tool-compression/test",
            "/tool-compression/activity",
            "/",
        ];
        for route in registered {
            assert!(
                classify(route).is_some(),
                "registered dashboard route {route} is missing from the RBAC table"
            );
        }
        for route in registered {
            assert_eq!(
                classify(&format!("/dashboard{route}")),
                classify(route),
                "dashboard route {route} must classify identically with the /dashboard prefix"
            );
        }
    }

    /// The dashboard router registers `/{*path}` and admin registers
    /// `/{*path}` for static assets; unknown extensions must hit the
    /// fail-closed fallback, not an accidental `{param}` match.
    #[test]
    fn wildcard_static_fallback_is_unclassified() {
        for path in [
            "/assets/app.js",
            "/static/style.css",
            "/definitely/not/a/route",
            "/config/history/unknown/sub/path",
        ] {
            assert_eq!(
                classify(path),
                None,
                "{path} must be unclassified (fail-closed fallback)"
            );
        }
    }

    // ─── Matrix behavior ───────────────────────────────────────────────────

    /// Pre-auth login surface: allowed for every role (the throttle, not
    /// RBAC, gates these routes).
    #[test]
    fn pre_auth_login_surface_allowed_for_all_roles() {
        for path in [
            "/auth/login",
            "/auth/callback",
            "/auth/local/login",
            "/auth/mfa/verify",
            "/auth/logout",
        ] {
            for role in ALL_ROLES {
                for method in [Method::GET, Method::POST] {
                    assert!(
                        permits(role, &method, path),
                        "pre-auth {path} must be allowed for {role} ({method})"
                    );
                    assert!(
                        permits(role, &method, &format!("/admin{path}")),
                        "prefixed pre-auth {path} must be allowed for {role} ({method})"
                    );
                }
            }
        }
    }

/// Self-service MFA and own-session routes: any authenticated role.
#[test]
fn self_service_routes_allowed_for_all_roles() {
    for path in [
        "/auth/mfa/enroll",
        "/auth/mfa/disable",
        "/auth/sessions",
        "/auth/sessions/{id}",
    ] {
        for role in ALL_ROLES {
            for method in [Method::GET, Method::POST, Method::DELETE] {
                assert!(
                    permits(role, &method, path),
                    "self-service {path} must be allowed for {role} ({method})"
                );
            }
        }
    }
}

/// Admin session management for a target user is admin-only: viewing or
/// revoking someone else's sessions is privileged, not self-service.
/// (`/auth/users/{username}/sessions` and `/.../sessions/{id}`)
#[test]
fn admin_session_management_routes_are_admin_only() {
    for path in [
        "/auth/users/{username}/sessions",
        "/auth/users/{username}/sessions/{id}",
    ] {
        assert_eq!(
            classify(path),
            Some(RouteClass::AdminOnly),
            "{path} must resolve to exactly one class: AdminOnly"
        );
        for method in [Method::GET, Method::DELETE] {
            assert!(
                permits(Role::Admin, &method, path),
                "{path} must be allowed for admin ({method})"
            );
            for denied in [Role::Operator, Role::Viewer] {
                assert!(
                    !permits(denied, &method, path),
                    "{path} must be denied for {denied} ({method})"
                );
            }
        }
    }
}

    /// Viewer may read but never mutate the operational surface.
    #[test]
    fn viewer_mutations_are_denied() {
        let denied: &[(&Method, &str)] = &[
            (&Method::POST, "/keys"),
            (&Method::PATCH, "/keys/{id}"),
            (&Method::DELETE, "/keys/{id}"),
            (&Method::POST, "/keys/k_123/revoke"),
            (&Method::POST, "/circuit-breaker/reset"),
            (&Method::POST, "/logs/cleanup"),
            (&Method::DELETE, "/logs"),
            (&Method::POST, "/test-connection"),
            (&Method::POST, "/updates/apply"),
            (&Method::PUT, "/smart-routing/config"),
            (&Method::POST, "/webhooks/test"),
            (&Method::POST, "/onnx/install"),
            (&Method::POST, "/providers/models"),
            (&Method::POST, "/memory/entries"),
            (&Method::DELETE, "/memory/entries/42"),
            (&Method::POST, "/tool-compression/feedback/reset"),
            (&Method::PUT, "/prompt-library/config"),
        ];
        for (method, path) in denied {
            assert!(
                !permits(Role::Viewer, method, path),
                "viewer must be denied {method} {path}"
            );
            assert!(
                permits(Role::Operator, method, path),
                "operator must be allowed {method} {path}"
            );
        }
    }

    /// Viewer read access: logs, metrics, status, cost reports, dashboard.
    #[test]
    fn viewer_reads_are_allowed() {
        let allowed: &[(&Method, &str)] = &[
            (&Method::GET, "/logs"),
            (&Method::GET, "/circuit-breaker/states"),
            (&Method::GET, "/web-search/status"),
            (&Method::GET, "/cost-reports"),
            (&Method::GET, "/cost-reports/reconcile"),
            (&Method::GET, "/telemetry/status"),
            (&Method::GET, "/security-status"),
            (&Method::GET, "/updates/status"),
            (&Method::GET, "/smart-routing/optimizer-state"),
            (&Method::GET, "/smart-routing/budget"),
            (&Method::GET, "/smart-routing/ab-test/results"),
            (&Method::GET, "/model-deprecations"),
            (&Method::GET, "/webhooks"),
            (&Method::GET, "/webhooks/deliveries"),
            (&Method::GET, "/keys"),
            (&Method::GET, "/keys/abc/usage"),
            (&Method::GET, "/loop-detection/stats"),
            (&Method::GET, "/memory/stats"),
            (&Method::GET, "/onnx/status"),
            (&Method::GET, "/"),
            (&Method::GET, "/ws"),
            (&Method::GET, "/metrics"),
            (&Method::GET, "/errors"),
            (&Method::GET, "/rate-history"),
            (&Method::GET, "/tool-compression/stats"),
        ];
        for (method, path) in allowed {
            assert!(
                permits(Role::Viewer, method, path),
                "viewer must be allowed {method} {path}"
            );
        }
    }

    /// Operator cannot touch configuration, users/roles, SSO/MFA
    /// administration, history rollback or audit views.
    #[test]
    fn operator_admin_only_surface_is_denied() {
        let denied: &[(&Method, &str)] = &[
            (&Method::PUT, "/config"),
            (&Method::PATCH, "/config/memory"),
            (&Method::POST, "/config/validate"),
            (&Method::POST, "/config/reload"),
            (&Method::POST, "/config/import"),
            (&Method::GET, "/config"),
            (&Method::GET, "/config/export"),
            (&Method::GET, "/config/history"),
            (&Method::POST, "/config/history/17/restore"),
            (&Method::POST, "/auth/users"),
            (&Method::PATCH, "/auth/users/alice/role"),
            (&Method::POST, "/auth/users/alice/mfa/reset"),
            (&Method::PUT, "/auth/settings"),
            (&Method::GET, "/auth/audit"),
        ];
        for (method, path) in denied {
            assert!(
                !permits(Role::Operator, method, path),
                "operator must be denied {method} {path}"
            );
            assert!(
                permits(Role::Admin, method, path),
                "admin must be allowed {method} {path}"
            );
        }
    }

    /// Admin is allowed everywhere classified.
    #[test]
    fn admin_is_allowed_everywhere_classified() {
        for table in TABLES {
            for row in *table {
                for method in [Method::GET, Method::POST, Method::PUT, Method::PATCH, Method::DELETE]
                {
                    assert!(
                        permits(Role::Admin, &method, row.path),
                        "admin must be allowed {method} {}",
                        row.path
                    );
                }
            }
        }
    }

    /// Unclassified routes fail closed: mutations admin-only, unknown GETs
    /// denied for every role (including admin).
    #[test]
    fn unclassified_mutations_fail_closed_to_admin() {
        let mutations: &[(&Method, &str)] = &[
            (&Method::POST, "/brand/new/endpoint"),
            (&Method::DELETE, "/keys/k_1/some/new/action"),
            (&Method::PUT, "/config/mystery"),
            (&Method::POST, "/admin/auth/users/{username}/danger"),
        ];
        for (method, path) in mutations {
            assert!(
                !permits(Role::Viewer, method, path),
                "unclassified {method} {path} must be denied for viewer"
            );
            assert!(
                !permits(Role::Operator, method, path),
                "unclassified {method} {path} must be denied for operator"
            );
            assert!(
                permits(Role::Admin, method, path),
                "unclassified {method} {path} must stay admin-reachable (fail closed to admin)"
            );
        }
    }

    /// Unknown GETs are denied even for admin: a new read endpoint must be
    /// classified before anyone can use it.
    #[test]
    fn unclassified_reads_are_denied_for_all_roles() {
        for path in [
            "/brand/new/endpoint",
            "/config/mystery",
            "/some/new/status",
        ] {
            for role in ALL_ROLES {
                assert!(
                    !permits(role, &Method::GET, path),
                    "unclassified GET {path} must be denied for {role}"
                );
            }
        }
    }

    /// Non-standard verbs on classified routes count as mutations.
    #[test]
    fn non_standard_verbs_are_treated_as_mutations() {
        assert!(!permits(Role::Viewer, &Method::from_bytes(b"PROPFIND").unwrap(), "/keys"));
        assert!(!permits(
            Role::Viewer,
            &Method::from_bytes(b"PROPFIND").unwrap(),
            "/cost-reports"
        ));
        assert!(!permits(
            Role::Operator,
            &Method::from_bytes(b"PROPFIND").unwrap(),
            "/cost-reports"
        ));
        assert!(permits(Role::Operator, &Method::from_bytes(b"PROPFIND").unwrap(), "/keys"));
    }

    /// HEAD and OPTIONS are reads on classified routes; OPTIONS on an
    /// unclassified path stays denied (fail closed).
    #[test]
    fn head_and_options_are_reads() {
        assert!(permits(Role::Viewer, &Method::HEAD, "/cost-reports"));
        assert!(permits(Role::Viewer, &Method::HEAD, "/"));
        assert!(permits(Role::Viewer, &Method::OPTIONS, "/cost-reports"));
        assert!(!permits(Role::Admin, &Method::OPTIONS, "/brand/new/endpoint"));
    }

    /// Trailing slashes normalize to the same classification.
    #[test]
    fn trailing_slash_normalizes() {
        assert_eq!(classify("/config/"), classify("/config"));
        assert_eq!(classify("/keys/"), classify("/keys"));
        assert_eq!(classify("/admin/config/"), classify("/config"));
        assert_eq!(classify("/dashboard/metrics/"), classify("/metrics"));
        assert_eq!(strip_surface_prefix("/admin"), "/");
        assert_eq!(strip_surface_prefix("/dashboard"), "/");
        assert_eq!(strip_surface_prefix("/"), "/");
    }

    /// `{param}` rows never swallow literals that shadow a deeper route.
    #[test]
    fn parameter_rows_do_not_shadow_literal_rows() {
        assert_eq!(classify("/config/history/diff"), Some(RouteClass::AdminOnly));
        assert_eq!(classify("/config/history/42"), Some(RouteClass::AdminOnly));
        assert_eq!(
            classify("/config/history/42/restore"),
            Some(RouteClass::AdminOnly)
        );
        assert_eq!(classify("/keys/k_1/usage"), Some(RouteClass::Operational));
        assert_eq!(classify("/keys/k_1/reset"), Some(RouteClass::Operational));
    }
}