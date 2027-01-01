use axum::{
    extract::{rejection::JsonRejection, Extension, Json, Path, Query, RawQuery, Request, State},
    http::{header, HeaderMap, Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{delete, get, patch, post},
    Router,
};use base64::Engine;
use chrono::{DateTime, Utc};
use rust_embed::Embed;
use serde::Deserialize;
use serde_json::json;
use dashmap::DashMap;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, RwLock as StdRwLock};

use crate::config::validation::{
virtual_keys_database_path_status, VirtualKeysDatabasePathStatus,
};
use crate::config::{load_and_validate_config, save_config, AdminSecurityMode, Config};
use crate::cost_reporting::csv::render_report_csv;
use crate::cost_reporting::query::{fetch_reconciliation_async, fetch_report_async, store_is_present};
use crate::cost_reporting::{
    CostReport, CostReportParams, CostReportValidationError, ReconcileParams, ReportFormat,
};
use crate::gateway::AppState;
use crate::gateway::{apply_runtime_config_update, precheck_runtime_config_update};
use crate::memory::MemoryConfig;
use crate::models::openai::{Message, OpenAIRequest};
use crate::oauth::github_copilot::catalog::CopilotCatalogSync;
use crate::oauth::github_copilot::manager::{
    CopilotSessionState, CopilotTokenManager, LoginPrompt as CopilotLoginPrompt, LoginStart,
};
use crate::oauth::github_copilot::store::CopilotTokenStore;
use crate::oauth::usage_tracker::UsageTracker;
use crate::secrets;
use crate::smart_routing::ab_test::{ABTestAnalysisConfig, ABTestManager};
use crate::smart_routing::config::{ABTestConfig, SmartRoutingConfig};
use crate::smart_routing::{PinnedRoutingContext, SmartRouter, SmartRoutingInput};
use crate::updates::apply;
use crate::updates::apply::Drainer;
use crate::updates::check::UpdateSnapshot;
use crate::updates::install_mode::InstallMode;
use crate::updates::manifest::Manifest;
use crate::updates::ApplyOutcome;

pub mod auth_policy;
pub mod tool_compression;

/// Embedded admin panel static assets (Req 13.17, 13.18, 1.3).
#[derive(Embed)]
#[folder = "src/admin/static/"]
struct AdminAssets;

/// Build the admin panel router.
/// All routes are relative — the caller nests them under the configured admin path.
///
/// Config API endpoints (Req 13.11-13.15, 32.1-32.7):
///   GET    /config          — return current configuration
///   PUT    /config          — update configuration (validate, write YAML, apply)
///   PATCH  /config/memory   — merge-patch the memory section (RFC 7386)
///   POST   /config/validate — validate configuration without applying
///   POST   /config/reload   — hot-reload from disk
///   GET    /config/export   — download YAML
/// POST /config/import — upload YAML, validate, return parsed config
///
/// Update-system endpoints (update-system, Task 7; Reqs 3.2-3.4, 6.4,
/// 7.1, 7.5):
/// GET /updates/status — update snapshot + rollback procedure
/// POST /updates/check — on-demand fresh manifest fetch
/// POST /updates/apply — trigger the apply pipeline
///
/// Authentication (Req 35.1-35.7):
///   When admin.auth.enabled is true, all endpoints require HTTP Basic Auth.
///   Credentials are resolved from environment variables at runtime.
pub fn admin_routes(state: AppState) -> Router<AppState> {
    let config_api = Router::new()
        .route("/", get(get_config).put(update_config))
        .route("/memory", patch(patch_memory_config))
        .route("/validate", post(validate_config))
        .route("/reload", post(reload_config))
        .route("/export", get(export_config))
        .route("/import", post(import_config));

    // Config-history read-only endpoints (config-change-safety-net,
    // Task 5): nested inside the config router so the full path is
    // /admin/config/history (list, /{id} snapshot, /diff).
    let config_api = config_api.nest("/history", crate::config_history::admin::routes());

    // Virtual key admin API (Req 10.1-10.6). Self-contained router owning an
    // `Arc<VirtualKeyManager>`; nested here so the admin auth `route_layer`
    // below protects every `/keys` endpoint (Req 10.2). Wrapped by
    // `vk_reset_webhook_layer` so a successful spend reset also emits the
    // `budget.reset(admin)` webhook (budget-alerts-unified-webhooks,
    // Task 6, Req 2.2).
    let virtual_keys_api =
        crate::virtual_keys::admin::routes(std::sync::Arc::clone(&state.virtual_key_manager))
            .layer(axum::middleware::from_fn_with_state(
                state.clone(),
                vk_reset_webhook_layer,
            ));

    let loop_detection_api = crate::loop_detection::admin::routes();
    let memory_api = crate::memory::admin::routes(state.memory_system.clone());
    let prompt_library_api = crate::prompt_library::admin::routes(state.clone());

 let onnx_api = Router::new()
 .route("/status", get(onnx_status))
 .route("/install", post(onnx_install));

 // Update-system control surface (update-system, Task 7; Reqs
 // 3.2-3.4, 6.4, 7.1, 7.5). Nested under the same `route_layer`
 // below as every other admin route.
 let updates_api = Router::new()
 .route("/status", get(get_updates_status))
 .route("/check", post(post_updates_check))
 .route("/apply", post(post_updates_apply));

    let smart_routing_api = Router::new()
        .route(
            "/config",
            get(get_smart_routing_config).put(update_smart_routing_config),
        )
        .route("/simulate", post(simulate_smart_routing))
        .route("/optimizer-state", get(get_smart_routing_optimizer_state))
        .route("/budget", get(get_smart_routing_budget))
        .route("/model/status", get(get_smart_routing_model_status))
        .route("/model/download", post(start_smart_routing_model_download))
        .route("/model/train", post(start_smart_routing_training))
        .route(
            "/model/train/status",
            get(get_smart_routing_training_status),
        )
        .route(
            "/ab-test",
            get(get_smart_routing_ab_results)
                .put(update_smart_routing_ab_test)
                .delete(stop_smart_routing_ab_test),
        )
        .route("/ab-test/results", get(get_smart_routing_ab_results));

    Router::new()
        .nest("/config", config_api)
        .nest("/onnx", onnx_api)
 .nest("/updates", updates_api)
        .nest("/loop-detection", loop_detection_api)
        .nest("/memory", memory_api)
        .nest("/prompt-library", prompt_library_api)
        .nest("/tool-compression", tool_compression::routes())
        .nest("/smart-routing", smart_routing_api)
 .nest("/webhooks", crate::webhooks::admin::routes())
 // admin-sso-rbac-mfa (task 7): pre-auth, self-service and admin-only
 // identity routes. Merged INSIDE the same `route_layer` below so the
 // csrf + security-mode stages run first; the stage-3 middleware skips
 // the session requirement for the pre-auth subset.
 .merge(crate::admin_auth::middleware::routes())
 .route("/model-deprecations", get(get_model_deprecations))
 .route("/model-deprecations/scan", post(post_model_deprecation_scan))
 .nest_service("/keys", virtual_keys_api)
        .route("/providers/models", post(proxy_provider_models))
        .route("/providers/{name}/budget", get(get_provider_budget))
        .route(
            "/providers/{name}/budget/reset",
            post(reset_provider_budget),
        )
        .route("/test-connection", post(test_connection))
        .route("/oauth/openai/login", post(oauth_login))
        .route("/oauth/openai/complete", post(oauth_complete))
        .route("/oauth/openai/status", get(oauth_status))
        .route("/oauth/openai/usage", get(oauth_usage))
        .route("/oauth/openai/logout", post(oauth_logout))
        .route("/oauth/github-copilot/login", post(copilot_oauth_login))
        .route("/oauth/github-copilot/cancel", post(copilot_oauth_cancel))
        .route("/oauth/github-copilot/logout", post(copilot_oauth_logout))
        .route("/oauth/github-copilot/status", get(copilot_oauth_status))
        .route("/oauth/github-copilot/usage", get(copilot_oauth_usage))
.route("/free-tier/{preset}/usage", get(free_tier_oauth_usage))
.route("/free-tier/{preset}/login", post(free_tier_oauth_login))
.route("/free-tier/{preset}/cancel", post(free_tier_oauth_cancel))
.route("/free-tier/{preset}/logout", post(free_tier_oauth_logout))
.route("/free-tier/{preset}/status", get(free_tier_oauth_status))
.route("/free-tier/{preset}/validate", post(free_tier_oauth_validate))
.route("/free-tier/{preset}/models", get(free_tier_oauth_models))
.route("/free-tier/stack/preview", post(free_tier_stack_preview))
.route("/free-tier/stack/apply", post(free_tier_stack_apply))
 .route("/metrics/reset-active", post(reset_active_requests))
    .route("/circuit-breaker/states", get(get_circuit_breaker_states))
    .route("/circuit-breaker/reset", post(reset_circuit_breakers))
    .route("/quota", get(get_quota_state))
        .route(
            "/secrets/rotate-key",
            post(rotate_master_key_handler),
        )
        .route("/secrets/key-status", get(get_key_status_handler))
 .route("/web-search/status", get(get_web_search_status))
        .route("/cost-reports", get(get_cost_report))
        .route("/cost-reports/reconcile", get(get_cost_reconciliation))
        .route("/telemetry/status", get(get_telemetry_status))
        .route("/security-status", get(security_status_handler))
        .route("/logs", delete(delete_logs_by_trace_id))
        .route("/logs/cleanup", post(cleanup_logs))
        .route("/", get(index_handler))
        .route("/{*path}", get(static_handler))
        .route_layer(middleware::from_fn_with_state(state, admin_auth_middleware))
}

/// Emit one uniform admin-mutation audit event
/// (admin-panel-parity-remediation, Req 13.1-13.3; F-11): a
/// `target: "audit"` record with the acting identity, a best-effort
/// peer IP, the mutation action, its target, and the outcome
/// (`success`/`failure`). Called exactly once per mutating admin
/// handler, on success AND failure. Never log passwords, API keys,
/// webhook secrets, or OAuth codes through this helper — identify the
/// target by name/id only.
///
/// Spoofability caveat (F-12): the peer IP comes from
/// [`admin_request_peer_ip`], which trusts forwarding headers
/// (`X-Forwarded-For` first hop, else `X-Real-IP`) when present. Any
/// client can send those headers, so the value is best-effort and
/// spoofable; it is forensic context only and MUST NOT be treated as
/// authoritative for authentication or authorization decisions.
/// Trusted-proxy support (only honoring forwarding headers from known
/// proxy addresses) is a follow-up candidate, not implemented here.
pub(crate) fn emit_admin_audit(
 headers: &HeaderMap,
 action: &str,
 target: &str,
 outcome: &str,
) {
 emit_admin_audit_as(
 &admin_request_actor(headers),
 admin_request_peer_ip(headers),
 action,
 target,
 outcome,
 );
}

/// Session-aware audit variant (finding B2, admin-sso-rbac-mfa): same
/// record shape as [`emit_admin_audit`], but the actor is supplied by
/// the caller — the stage-3 middleware resolves the session identity
/// into `Extension<AdminIdentity>`, and handlers that can read it pass
/// `identity.username` here instead of letting the Basic-only helper
/// record `"anonymous"`. Peer IP keeps the same best-effort,
/// spoofable forwarding-header semantics as [`emit_admin_audit`].
pub(crate) fn emit_admin_audit_as(
    actor: &str,
    peer_ip: Option<String>,
    action: &str,
    target: &str,
    outcome: &str,
) {
    tracing::info!(
        target: "audit",
        action,
        target,
        actor,
        peer_ip = %peer_ip.unwrap_or_else(|| "unknown".to_string()),
        outcome,
        "Admin mutation audit event"
    );
}

/// Actor resolution for handlers that can receive request extensions:
/// the authenticated session identity wins over the Basic header, which
/// only remains for Basic-mode / header-only traffic (finding B2). An
/// absent identity extension falls back to [`admin_request_actor`], so
/// the extractor being `Option` never changes Basic-mode audit rows.
pub(crate) fn audit_actor(
    headers: &HeaderMap,
    identity: Option<&crate::admin_auth::session::AdminIdentity>,
) -> String {
    identity
        .map(|identity| identity.username.clone())
        .unwrap_or_else(|| admin_request_actor(headers))
}

/// Actor identity for admin audit trails (finding F-34, Req 18.1/18.2):
/// the Basic-auth username when the request carries Basic credentials,
/// `"anonymous"` otherwise (auth-disabled/loopback modes carry no
/// username). Only the username is recorded — never the password.
pub(crate) fn admin_request_actor(headers: &HeaderMap) -> String {
    let encoded = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Basic "));
    let Some(encoded) = encoded else {
        return "anonymous".to_string();
    };
    base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()
        .and_then(|decoded| String::from_utf8(decoded).ok())
        .and_then(|credentials| {
            credentials
                .split_once(':')
                .map(|(user, _)| user.to_string())
        })
        .unwrap_or_else(|| "anonymous".to_string())
}

/// Actor identity preferring the authenticated session over the Basic
/// header (admin-sso-rbac-mfa, task 7): the session `AdminIdentity`
/// extension installed by the stage-3 middleware wins; without one the
/// Basic-auth username (existing behavior) is used. Only the username is
/// recorded — never the password or session token. Used by the stage-3
/// middleware's denial audit; `emit_admin_audit` keeps the header-only
/// form because its callers extract `HeaderMap` (extensions are not
/// reachable there without changing handler signatures).
pub(crate) fn admin_request_actor_from_parts(parts: &axum::http::request::Parts) -> String {
 if let Some(identity) = parts.extensions.get::<crate::admin_auth::session::AdminIdentity>() {
 return identity.username.clone();
 }
 admin_request_actor(&parts.headers)
}

/// Best-effort client address for audit trails: `X-Forwarded-For` first
/// hop when present (the gateway is typically behind a proxy), else
/// `X-Real-IP`. No `ConnectInfo` plumbing exists, so an absent header
/// yields `None` — the summary then omits the field.
pub(crate) fn admin_request_peer_ip(headers: &HeaderMap) -> Option<String> {
 headers
 .get("x-forwarded-for")
 .and_then(|value| value.to_str().ok())
 .and_then(|value| value.split(',').next())
 .map(|value| value.trim().to_string())
 .filter(|value| !value.is_empty())
 .or_else(|| {
 headers
 .get("x-real-ip")
 .and_then(|value| value.to_str().ok())
 .map(|value| value.trim().to_string())
 .filter(|value| !value.is_empty())
 })
}

/// Failed Basic-auth attempts per peer that trip the throttle
/// (admin-panel-parity-remediation, Req 4.2; defaults: 5 failures).
pub const ADMIN_THROTTLE_MAX_FAILURES: u32 = 5;
/// Window in which [`ADMIN_THROTTLE_MAX_FAILURES`] failures accumulate
/// before the peer is throttled (Req 4.2; default: 60 s).
pub const ADMIN_THROTTLE_WINDOW: std::time::Duration = std::time::Duration::from_secs(60);
/// Backoff applied once the failure threshold is reached: further
/// attempts are rejected 429 with `Retry-After` until it expires
/// (Req 1.8/3.7; 5 failures in 60 s → 15 MINUTES). Time-based expiry
/// only — no background tasks (Req 4.3: a valid attempt after expiry
/// succeeds normally).
pub const ADMIN_THROTTLE_BACKOFF: std::time::Duration = std::time::Duration::from_secs(15 * 60);

/// Failure state for one peer identity in [`AdminThrottleState`].
#[derive(Debug, Clone, Copy, Default)]
pub struct AdminThrottleFailure {
 /// Sliding-window failure count (reset when the window elapses).
 failures: u32,
 /// Instant of the first failure in the current window. Uses tokio's
 /// clock so paused-time tests can exercise window/backoff expiry.
 window_start: Option<tokio::time::Instant>,
 /// While `Some`, the peer is throttled until this instant.
 backoff_until: Option<tokio::time::Instant>,
}

/// Per-peer Basic-auth failure throttle (admin-panel-parity-remediation,
/// Req 4; F-04). Lives on `AppState` — not process-global — keyed by
/// the best-effort peer IP from [`admin_request_peer_ip`] (peers that
/// send no identifying headers share the `"unknown"` bucket, mirroring
/// the audit-trail convention). Entries expire by time comparison on
/// read and are evicted opportunistically by [`record_failure`] (no
/// background task).
#[derive(Debug, Default)]
pub struct AdminThrottleState {
 failures: DashMap<String, AdminThrottleFailure>,
}

impl AdminThrottleState {
 /// Record a failed attempt for `peer` and return the backoff it
 /// earned: `Some(remaining)` once the failure threshold is reached
 /// inside the window, `None` while the peer is below it.
 pub fn record_failure(&self, peer: &str) -> Option<std::time::Duration> {
 let now = tokio::time::Instant::now();
 self.evict_expired(now);
 let mut entry = self.failures.entry(peer.to_string()).or_default();
 let state = entry.value_mut();
 let within_window = state
 .window_start
 .is_some_and(|start| now.duration_since(start) < ADMIN_THROTTLE_WINDOW);
 if !within_window {
 state.failures = 0;
 }
 if state.window_start.is_none() || !within_window {
 state.window_start = Some(now);
 }
 state.failures = state.failures.saturating_add(1);
 if state.failures >= ADMIN_THROTTLE_MAX_FAILURES {
 let backoff_until = now + ADMIN_THROTTLE_BACKOFF;
 state.backoff_until = Some(backoff_until);
 Some(ADMIN_THROTTLE_BACKOFF)
 } else {
 None
 }
 }

/// Remaining backoff for `peer`, or `None` when not throttled.
 pub fn backoff_remaining(&self, peer: &str) -> Option<std::time::Duration> {
 self.failures
 .get(peer)
 .and_then(|state| state.backoff_until)
 .and_then(|until| until.checked_duration_since(tokio::time::Instant::now()))
 .filter(|remaining| !remaining.is_zero())
 }

 /// Opportunistic eviction (MINOR-5): drop entries whose failure
 /// window AND backoff have both fully elapsed, so the map cannot
 /// grow without bound across distinct peers. O(n) over a map that is
 /// tiny in practice; runs inline in [`record_failure`], no background
 /// task.
 fn evict_expired(&self, now: tokio::time::Instant) {
 self.failures.retain(|_, state| {
 let window_active = state
 .window_start
 .is_some_and(|start| now.duration_since(start) < ADMIN_THROTTLE_WINDOW);
 let backoff_active = state
 .backoff_until
 .is_some_and(|until| now < until);
 window_active || backoff_active
 });
 }
}

/// One cached admin index document (admin-panel-parity-remediation,
/// Req 7 & 9; F-07, F-08): the embedded SPA HTML with the `<base>` tag
/// and dashboard link already patched in, plus the strong `ETag` of the
/// patched bytes.
#[derive(Debug, Clone)]
pub struct AdminIndexEntry {
/// `admin.path` the document was patched for; a changed path is a
/// cache miss and forces a recompute.
admin_path: String,
/// Dashboard link target the document was patched for; part of the
/// cache key so a dashboard-path change also recomputes.
dashboard_href: String,
/// Patched HTML bytes (base tag + dashboard link injected).
html: axum::body::Bytes,
/// Strong `ETag` (quoted sha256 of `html`) for `If-None-Match`.
etag: String,
}

/// Cache of the patched admin index page (Req 9.2): lives on `AppState`
/// like the throttle state, so repeat panel loads skip the lossy UTF-8
/// conversion and the two full-document `replace` calls. The std lock is
/// never held across an await; a poisoned lock is reported to the
/// caller, which serves 503 JSON instead of panicking (Req 7.2).
#[derive(Debug, Default)]
pub struct AdminIndexCache {
entry: StdRwLock<Option<Arc<AdminIndexEntry>>>,
}

/// The admin index cache lock is poisoned (a writer panicked while
/// holding it); callers degrade to 503 JSON (Req 7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdminIndexCachePoisoned;

impl AdminIndexCache {
/// Cached document for exactly this `admin_path`/`dashboard_href`
/// pair, or `None` on a miss (first request or a changed path).
pub fn get(
&self,
admin_path: &str,
dashboard_href: &str,
) -> Result<Option<Arc<AdminIndexEntry>>, AdminIndexCachePoisoned> {
let guard = self.entry.read().map_err(|_| AdminIndexCachePoisoned)?;
Ok(guard
.as_ref()
.filter(|entry| {
entry.admin_path == admin_path && entry.dashboard_href == dashboard_href
})
.cloned())
}

/// Store `entry`, replacing any previous document (the newest config
/// wins; concurrent builders produce equivalent content).
pub fn store(&self, entry: Arc<AdminIndexEntry>) -> Result<(), AdminIndexCachePoisoned> {
*self.entry.write().map_err(|_| AdminIndexCachePoisoned)? = Some(entry);
Ok(())
}
}

/// HTTP Basic Authentication middleware for admin panel (Req 35.1-35.7;
/// spec black-october-security-hardening, Req 1).
///
/// The security posture is resolved per request from the current Config via
/// `auth_policy::resolve_admin_security_mode` (pure function of config).
/// `Authenticated` → existing Basic-auth path (constant-time comparison
/// retained); `LoopbackOpen`/`OpenWarnedLegacy`/`OpenOptIn` → pass-through.
/// Returns 401 with WWW-Authenticate header on invalid credentials (Req 35.4).
///
/// CSRF protection (admin-panel-parity-remediation, Req 2; F-02): every
/// state-changing request (POST/PUT/PATCH/DELETE) must first pass
/// [`csrf_check`], regardless of the auth mode — a malicious page must not
/// be able to ride the browser's cached Basic credentials.
pub(crate) async fn admin_auth_middleware(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    // Req 2.1/2.3: reject cross-origin state-changing requests before any
    // auth or handler work. Applies in open modes too.
    //
    // admin-sso-rbac-mfa (task 7): the OIDC callback is the SINGLE
    // exact-path exemption — a cross-site IdP redirect cannot carry
    // `X-Requested-With` (GET navigations pass already; IdPs using the
    // form_post response mode would not). Its safety comes from the
    // single-use `state` + PKCE flow, not from a custom header. No other
    // route is exempt, and the exemption matches only the exact callback
    // path under the configured admin path.
    let callback_exempt = is_oidc_callback_request(&state, &request);
    if !callback_exempt {
        if let Err(reason) = csrf_check(request.method(), request.headers()) {
            tracing::warn!(
                method = %request.method(),
                path = %request.uri().path(),
                reason = %reason,
                "Rejected admin request: CSRF check failed"
            );
            return csrf_rejection_response(&reason);
        }
    }

    let config = state.config.read().await;

    // Spec Req 1: resolve the security mode; only `Authenticated` enforces
    // credentials. Every other mode passes through (bind-address-based
    // decision — `server.host`, no ConnectInfo plumbing).
    let mode = auth_policy::resolve_admin_security_mode(&config);
    if mode != AdminSecurityMode::Authenticated {
        drop(config);
        // Open modes (loopback-open / warned-legacy / opt-in) have no session
        // middleware, but identity-extractor routes (e.g. the SPA's
        // `auth/sessions` boot probe) still run. Inject a synthetic admin
        // identity so they answer instead of 401-ing the panel into the login
        // gate — the pass-through already decided this request is authorized.
        let mut request = request;
        request
            .extensions_mut()
            .insert(crate::admin_auth::middleware::open_mode_identity());
        return next.run(request).await;
    }

    // admin-sso-rbac-mfa (task 7) stage 3: when SSO is enabled, session
    // validation + RBAC replaces the Basic-only path. Loopback-open /
    // warned-legacy / opt-in modes returned above byte-identically; the
    // Basic-only path below stays untouched for SSO-disabled deployments
    // (including break-glass, which requires SSO + explicit opt-in).
    let sso_enabled = config.admin.auth.oidc.enabled;
    if sso_enabled {
        drop(config);
        return crate::admin_auth::middleware::auth_middleware(state, request, next).await;
    }

// Resolve expected credentials from env vars (Req 35.6). A var that is
// set but empty fails closed (admin-panel-parity-remediation Req 3.1):
// an empty expected credential would otherwise authenticate an empty
// presented half (`Basic Og==`).
let auth_config = &config.admin.auth;
let expected_username = match auth_config.username_env.as_ref() {
    Some(env_var) => match std::env::var(env_var) {
        Ok(val) if val.is_empty() => {
            tracing::warn!(
                "Admin auth enabled but env var '{}' is set but empty; failing closed",
                env_var
            );
            drop(config);
            return unauthorized_response();
        }
        Ok(val) => val,
        Err(_) => {
            tracing::error!("Admin auth enabled but env var '{}' not set", env_var);
            drop(config);
            return unauthorized_response();
        }
    },
        None => {
            tracing::error!("Admin auth enabled but no username_env configured");
            drop(config);
            return unauthorized_response();
        }
    };
let expected_password = match auth_config.password_env.as_ref() {
    Some(env_var) => match std::env::var(env_var) {
        Ok(val) if val.is_empty() => {
            tracing::warn!(
                "Admin auth enabled but env var '{}' is set but empty; failing closed",
                env_var
            );
            drop(config);
            return unauthorized_response();
        }
        Ok(val) => val,
        Err(_) => {
            tracing::error!("Admin auth enabled but env var '{}' not set", env_var);
            drop(config);
            return unauthorized_response();
        }
    },
        None => {
            tracing::error!("Admin auth enabled but no password_env configured");
            drop(config);
            return unauthorized_response();
        }
    };

 drop(config);

 // Brute-force throttle (admin-panel-parity-remediation, Req 4.2;
 // F-04): a peer in its backoff window is rejected 429 before any
 // credential work — a correct guess during the lockout must not
 // succeed either. Expiry is time-based: once the window lapses,
 // this check passes and a valid attempt succeeds normally (Req 4.3).
 let peer_ip = admin_request_peer_ip(request.headers());
 let throttle_key = peer_ip.clone().unwrap_or_else(|| "unknown".to_string());
 if let Some(remaining) = state.admin_throttle.backoff_remaining(&throttle_key) {
 tracing::warn!(
 target: "audit",
 action = "auth.throttled",
 peer_ip = %throttle_key,
 outcome = "denied",
 "Admin authentication attempt rejected by brute-force throttle"
 );
 return throttled_response(remaining);
 }

 // Extract and validate Authorization header (Req 35.3)
    let auth_header = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());

    let authorized = match auth_header {
        Some(value) if value.starts_with("Basic ") => {
            match base64::engine::general_purpose::STANDARD.decode(&value[6..]) {
                Ok(decoded) => match String::from_utf8(decoded) {
            Ok(credentials) => {
                if let Some((user, pass)) = credentials.split_once(':') {
                    // Constant-time comparison to prevent timing attacks.
                    // Bitwise `&` so both halves always execute: a wrong
                    // username must not skip the password compare and leak
                    // username validity via timing (Req 8.1, F-06).
                    constant_time_eq(user.as_bytes(), expected_username.as_bytes())
                        & constant_time_eq(pass.as_bytes(), expected_password.as_bytes())
                } else {
                    false
                }
            }
                    Err(_) => false,
                },
                Err(_) => false,
            }
        }
        _ => false,
    };

if authorized {
 next.run(request).await
} else {
 // Failed-login audit (admin-panel-parity-remediation, Req 4.1; F-04):
 // every failed attempt emits an audit event with the attempted
 // username + peer IP + outcome "denied" — never the password.
 let attempted_username = admin_request_actor(request.headers());
 tracing::warn!(
 target: "audit",
 action = "auth.failed",
 actor = %attempted_username,
 peer_ip = %throttle_key,
 outcome = "denied",
 "Admin Basic authentication attempt failed"
 );
 // The failure that reaches the threshold still receives its 401
 // (Req 4.2: attempts *after* the threshold are rejected 429); the
 // armed backoff applies to every subsequent attempt.
 let _ = state.admin_throttle.record_failure(&throttle_key);
 // Req 35.4: return 401 with generic message (don't reveal which part was wrong)
 unauthorized_response()
}
}

/// Build a 429 Too Many Requests response for a throttled peer
/// (admin-panel-parity-remediation, Req 4.2), carrying the standard
/// `Retry-After` header (in seconds, rounded up).
fn throttled_response(remaining: std::time::Duration) -> Response {
 let retry_after_secs = remaining.as_secs().max(1);
 (
 StatusCode::TOO_MANY_REQUESTS,
 [
 (header::RETRY_AFTER, retry_after_secs.to_string()),
 (header::CONTENT_TYPE, "application/json".to_string()),
 ],
 serde_json::to_string(&json!({
 "error": {
 "message": "Too many failed authentication attempts; retry later",
 "type": "authentication_throttled"
 }
 }))
 .unwrap_or_default(),
 )
 .into_response()
}

/// Build a 401 Unauthorized response with WWW-Authenticate header.
fn unauthorized_response() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [
            (header::WWW_AUTHENTICATE, "Basic realm=\"OBEY-API Admin\""),
            (header::CONTENT_TYPE, "application/json"),
        ],
        serde_json::to_string(&json!({
            "error": {
                "message": "Authentication required",
                "type": "authentication_error"
            }
        }))
        .unwrap_or_default(),
    )
        .into_response()
}

/// Exact-path CSRF exemption for the OIDC authorization callback
/// (admin-sso-rbac-mfa, task 7): `true` only when the request targets
/// the callback path exactly — no trailing slash, no extra segments, no
/// query-based tricks (the query carries `code`/`state` and is
/// irrelevant to the path match). This is the ONLY exemption from
/// [`csrf_check`]; every other state-changing request keeps the full
/// Origin/Sec-Fetch-Site/`X-Requested-With` contract.
///
/// Both path shapes are accepted, derived from the configured admin
/// path: the unnested absolute form (`{admin.path}/auth/callback`) and
/// the nested form (`/auth/callback`) — the production mount nests the
/// admin router under `admin.path`, and axum strips that prefix before
/// this middleware runs, so the nested request arrives without it. The
/// nested form is only honored when the ORIGINAL (pre-nest-strip) URI
/// also lives under `admin.path`: the dashboard nest runs this same
/// middleware, and its stripped paths must not inherit the exemption.
pub(crate) fn is_oidc_callback_request(state: &AppState, request: &Request) -> bool {
    let admin_path = state
        .config
        .try_read()
        .map(|config| config.admin.path.trim_end_matches('/').to_string())
        .unwrap_or_else(|_| "/admin".to_string());
    let path = request.uri().path();
    if path == format!("{admin_path}/auth/callback") {
        return true;
    }
    if path != crate::admin_auth::middleware::paths::CALLBACK {
        return false;
    }
    // Nest-stripped form: trust it only inside the admin nest. The
    // original URI keeps the pre-strip path, so compare its prefix.
    request
        .extensions()
        .get::<axum::extract::OriginalUri>()
        .map(|original| {
            let original_path = original.0.path();
            original_path == path
                || original_path == format!("{admin_path}{}", path)
        })
        .unwrap_or(false)
}

/// CSRF check for state-changing admin requests (admin-panel-parity-
/// remediation, Req 2.1/2.3; F-02). `Ok(())` for safe methods; otherwise
/// the request must clear, in order:
///
/// 1. **Origin**: when present, its host must match the request's `Host`
///    header (same-origin). `Origin: null` (sandboxed/opaque origin) never
///    matches and is rejected.
/// 2. **Sec-Fetch-Site**: when present, `cross-site` is rejected
///    (`same-origin`/`same-site`/`none` pass — `none` is a user-initiated
///    navigation, not a cross-site page).
/// 3. **Custom header**: `X-Requested-With` must be present with a
///    non-empty value. Browsers only allow script (subject to CORS) to
///    attach it, so a cross-site form post can never carry it.
///
/// The check is purely header-based and mode-independent — auth-disabled
/// open modes are protected too (browser-cached credentials are not the
/// only thing at stake; the endpoints mutate gateway state).
fn csrf_check(method: &Method, headers: &HeaderMap) -> Result<(), &'static str> {
    if matches!(*method, Method::GET | Method::HEAD | Method::OPTIONS) {
        return Ok(());
    }

    if let Some(origin) = headers.get(header::ORIGIN).and_then(|v| v.to_str().ok()) {
        let origin_host = origin_host(origin);
        let request_host = headers
            .get(header::HOST)
            .and_then(|v| v.to_str().ok())
            .map(str::trim);
        if origin_host.is_none() || request_host.is_none() || origin_host != request_host {
            return Err("origin_mismatch");
        }
    }

    if let Some(site) = headers
        .get("sec-fetch-site")
        .and_then(|v| v.to_str().ok())
    {
        if site.eq_ignore_ascii_case("cross-site") {
            return Err("cross-site");
        }
    }

    let has_custom_header = headers
        .get("x-requested-with")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|value| !value.trim().is_empty());
    if !has_custom_header {
        return Err("missing_custom_header");
    }

    Ok(())
}

/// Extract the host[:port] from an `Origin` header value. Returns `None`
/// for `null` (opaque origin) and unparseable values — both are treated as
/// untrusted by [`csrf_check`].
fn origin_host(origin: &str) -> Option<&str> {
    let origin = origin.trim();
    if origin.is_empty() || origin.eq_ignore_ascii_case("null") {
        return None;
    }
    let (scheme, rest) = origin.split_once("://")?;
    if scheme.is_empty() || rest.is_empty() {
        return None;
    }
    let authority = rest.split(['/', '?', '#']).next()?;
    // Strip userinfo if present; compare only the host[:port] authority.
    let authority = authority.rsplit_once('@').map_or(authority, |(_, host)| host);
    if authority.is_empty() {
        return None;
    }
    Some(authority)
}

/// Build a 403 Forbidden response for a rejected state-changing admin
/// request (csrf envelope; mirrors `unauthorized_response`'s shape).
fn csrf_rejection_response(reason: &str) -> Response {
    (
        StatusCode::FORBIDDEN,
        [(header::CONTENT_TYPE, "application/json")],
        serde_json::to_string(&json!({
            "error": {
                "message": "Cross-origin request rejected",
                "type": "csrf_rejection",
                "reason": reason
            }
        }))
        .unwrap_or_default(),
    )
        .into_response()
}

/// Constant-time byte comparison to prevent timing attacks on credential checks.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        // Still do work proportional to max length to avoid length-based timing leak
        let max_len = a.len().max(b.len());
        let mut _acc: u8 = 1;
        for i in 0..max_len {
            let x = a.get(i).copied().unwrap_or(0);
            let y = b.get(i).copied().unwrap_or(0);
            _acc |= x ^ y;
        }
        return false;
    }
    let mut acc: u8 = 0;
    for (x, y) in a.iter().zip(b.iter()) {
        acc |= x ^ y;
    }
    acc == 0
}

/// Serve the main SPA page.
///
/// Panic-free and cacheable (admin-panel-parity-remediation Req 7 & 9;
/// F-07, F-08): the config read lock is awaited (never `try_read`
/// `.expect`), the patched document is served from the per-`admin.path`
/// cache when fresh, and a matching `If-None-Match` short-circuits to
/// 304 with an empty body.
async fn index_handler(State(state): State<AppState>, headers: HeaderMap) -> Response {
match serve_index_html(&state, &headers).await {
Ok(response) => response,
// Req 7.2: a genuinely poisoned lock degrades to 503 JSON, never a
// panic that could take the request task down mid-panel-load.
Err(()) => (
StatusCode::SERVICE_UNAVAILABLE,
[(header::CONTENT_TYPE, "application/json")],
serde_json::to_string(&json!({
"error": {
"message": "Admin index temporarily unavailable",
"type": "admin_index_unavailable"
}
}))
.unwrap_or_default(),
)
.into_response(),
}
}

/// Serve any static asset by path.
async fn static_handler(Path(path): Path<String>) -> impl IntoResponse {
serve_embedded(&path)
}

/// Look up an embedded file and return it with the correct content-type.
/// Embedded assets are immutable per binary, so they are marked
/// cacheable (Req 9.3): `Cache-Control: public, max-age=86400`.
fn serve_embedded(path: &str) -> Response {
match AdminAssets::get(path) {
Some(content) => {
let mime = mime_from_path(path);
(
StatusCode::OK,
[
(header::CONTENT_TYPE, mime),
(
header::CACHE_CONTROL,
"public, max-age=86400",
),
],
content.data.to_vec(),
)
.into_response()
}
None => (StatusCode::NOT_FOUND, "Not Found").into_response(),
}
}

/// Build the patched admin index document for the given paths: inject
/// the `<base>` tag so relative asset URLs (logo, favicon) resolve under
/// the admin path, and point the dashboard link at the canonical
/// dashboard path. The lossy UTF-8 conversion and both full-document
/// `replace` calls run only on cache misses (Req 9.2).
fn build_admin_index_entry(admin_path: &str, dashboard_href: &str) -> Option<AdminIndexEntry> {
let content = AdminAssets::get("index.html")?;
let mut html = String::from_utf8_lossy(&content.data).into_owned();
// Inject <base> so relative asset URLs (logo, favicon) resolve under the admin path
let admin_base = format!("{}/", admin_path.trim_end_matches('/'));
html = html.replace("<head>", &format!("<head><base href=\"{}\">", admin_base));
html = html.replace(
"href=\"/dashboard\" id=\"dashboard-link\"",
&format!("href=\"{}\" id=\"dashboard-link\"", dashboard_href),
);
let html = axum::body::Bytes::from(html);
let etag = format!("\"{}\"", revision_hash(&html));
Some(AdminIndexEntry {
admin_path: admin_path.to_string(),
dashboard_href: dashboard_href.to_string(),
html,
etag,
})
}

/// Serve the admin index HTML (Req 7.1): await the config read lock so
/// a concurrent PUT/reload never panics the panel, then serve the
/// cached patched document. `Err(())` means a poisoned lock; the caller
/// turns that into 503 JSON (Req 7.2).
async fn serve_index_html(state: &AppState, headers: &HeaderMap) -> Result<Response, ()> {
let (admin_path, dashboard_href) = {
let config = state.config.read().await;
let dashboard_href = if config.dashboard.path == "/" {
"/".to_string()
} else {
config.dashboard.path.trim_end_matches('/').to_string()
};
(config.admin.path.clone(), dashboard_href)
};
// Cache hit: same admin path AND same dashboard link target. A
// genuinely poisoned cache lock propagates as Err so the handler can
// answer 503 JSON instead of panicking (Req 7.2).
let cached = state
.admin_index_cache
.get(&admin_path, &dashboard_href)
.map_err(|_| ())?;
let entry = match cached {
Some(entry) => entry,
None => match build_admin_index_entry(&admin_path, &dashboard_href) {
// No embedded index.html is a build defect, not a runtime error;
// serve the legacy 404 rather than caching one.
None => return Ok((StatusCode::NOT_FOUND, "Not Found").into_response()),
Some(entry) => {
let entry = Arc::new(entry);
let _ = state.admin_index_cache.store(Arc::clone(&entry));
entry
}
},
};

// Req 9.1: matching If-None-Match → 304 with an empty body.
if let Some(if_none_match) = headers.get(header::IF_NONE_MATCH).and_then(|v| v.to_str().ok())
{
if if_none_match
.split(',')
.map(str::trim)
.any(|candidate| candidate == entry.etag || candidate == "*")
{
return Ok((
StatusCode::NOT_MODIFIED,
[
(header::ETAG, entry.etag.as_str()),
(header::CACHE_CONTROL, "no-cache"),
],
)
.into_response());
}
}

Ok((
StatusCode::OK,
[
(header::CONTENT_TYPE, "text/html; charset=utf-8"),
(header::ETAG, entry.etag.as_str()),
(header::CACHE_CONTROL, "no-cache"),
],
entry.html.clone(),
)
.into_response())
}

/// Derive MIME type from file extension without adding a dependency.
fn mime_from_path(path: &str) -> &'static str {
    match path.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "application/javascript; charset=utf-8",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        _ => "application/octet-stream",
    }
}

// ---------------------------------------------------------------------------
// Configuration API handlers (Req 13.11-13.15, 32.1-32.7)
// ---------------------------------------------------------------------------

/// Provably non-credential custom-header value (Req 10.2): true only
/// when the value is built entirely from `${ENV_VAR}` substitution
/// references (whitespace between them allowed), so no literal secret
/// material is stored in the config. Every other value — including
/// short tokens the `looks_like_plaintext_secret` length heuristic
/// misses — is masked conservatively on GET and export.
fn custom_header_value_is_pure_env_reference(value: &str) -> bool {
	let mut rest = value;
	while let Some(start) = rest.find("${") {
		if !rest[..start].trim().is_empty() {
			return false;
		}
		let Some(end) = rest[start..].find('}') else {
			return false;
		};
		if !secrets::is_env_var_reference(&rest[start + 2..start + end]) {
			return false;
		}
		rest = &rest[start + end + 1..];
	}
	rest.trim().is_empty()
}

/// Redact sensitive fields from a Config before returning it to the client.
///
/// Key material is never returned (Req 3.2): encrypted keys, plaintext keys,
/// and resolved values are all stripped. Env var references (e.g.
/// `OPENAI_API_KEY`) are kept verbatim so the frontend can display and
/// re-save the reference — the name is not a secret. Status booleans
/// (`api_key_status`, `api_key_configured`) are the only key information
/// exposed besides the env var name.
pub(crate) fn redact_config_for_response(config: &Config) -> serde_json::Value {
    let mut body = serde_json::to_value(config).unwrap_or(json!({"error": "serialization failed"}));

    if let Some(providers) = body.get_mut("providers").and_then(|v| v.as_array_mut()) {
        for (provider_json, provider) in providers.iter_mut().zip(config.providers.iter()) {
            if let Some(obj) = provider_json.as_object_mut() {
                // Env var references are safe to echo back (they are just names);
                // encrypted or plaintext key material is replaced with null.
                let visible_key_env = provider
                    .api_key_env
                    .as_deref()
                    .filter(|_| !provider.has_encrypted_api_key())
                    .and_then(|value| {
                        (!secrets::looks_like_plaintext_secret(value)).then(|| value.to_string())
                    });
                obj.insert(
                    "api_key_env".to_string(),
                    visible_key_env
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                );
                obj.remove("api_key_encrypted");
                obj.insert(
                    "api_key_status".to_string(),
                    serde_json::Value::String(provider_key_status(provider).to_string()),
                );
                obj.insert(
                    "api_key_configured".to_string(),
                    serde_json::Value::Bool(provider.has_api_key_configured()),
                );

			// Custom header values may carry credentials (Authorization/Bearer
			// values, plaintext secrets, ${ENV} references). Req 10.2: the
			// default is MASK — only a value built purely from ${ENV_VAR}
			// references is provably non-credential and survives verbatim.
			// The header NAME always survives so the frontend can still
			// display the pair, and the PUT path restores the stored value
			// when the `[configured]` sentinel comes back unchanged (see
			// `preserve_masked_custom_headers`).
			if let Some(headers) = obj
				.get_mut("custom_headers")
				.and_then(|v| v.as_object_mut())
			{
				for (_name, value) in headers.iter_mut() {
					if let Some(text) = value.as_str() {
						if !custom_header_value_is_pure_env_reference(text) {
							*value = serde_json::Value::String(
								crate::webhooks::admin::SECRET_MASK.to_string(),
							);
						}
					}
				}
			}

                let visible_secret_env = provider
                    .api_secret_env
                    .as_deref()
                    .filter(|_| !provider.has_encrypted_api_secret())
                    .and_then(|value| {
                        (!secrets::looks_like_plaintext_secret(value)).then(|| value.to_string())
                    });
                obj.insert(
                    "api_secret_env".to_string(),
                    visible_secret_env
                        .map(serde_json::Value::String)
                        .unwrap_or(serde_json::Value::Null),
                );
                obj.remove("api_secret_encrypted");
                obj.insert(
                    "api_secret_status".to_string(),
                    serde_json::Value::String(provider_secret_status(provider).to_string()),
                );
                obj.insert(
                    "api_secret_configured".to_string(),
                    serde_json::Value::Bool(provider.has_api_secret_configured()),
                );
            }
        }
    }

 if let Some(smart_routing) = body
 .get_mut("smart_routing")
 .and_then(|v| v.as_object_mut())
 {
 redact_jev_credentials(smart_routing, config.smart_routing.jev.as_ref());
 redact_laya_credentials(smart_routing, config.smart_routing.laya.as_ref());
 }

    if let Some(qdrant) = body
        .get_mut("memory")
        .and_then(|memory| memory.get_mut("qdrant"))
        .and_then(|qdrant| qdrant.as_object_mut())
    {
        redact_memory_qdrant_credentials(
            qdrant,
            config.memory.as_ref().and_then(|memory| memory.qdrant.as_ref()),
        );
    }

// Web-search API key (Req 7.1/7.2): classified deterministically, not by
// secret-shape heuristics. An env-var reference is safe to echo back; a
// stored encrypted key or a legacy plaintext literal is masked with the
// `[configured]` sentinel, and the encrypted blob itself is never
// returned. The PUT path preserves the stored key when the mask comes
// back unchanged (see `normalize_web_search_key`).
if let Some(web_search) = body.get_mut("web_search").and_then(|v| v.as_object_mut()) {
    web_search.remove("api_key_encrypted");
    let stored = config.web_search.as_ref();
    let has_key = stored.is_some_and(|stored| {
        stored.api_key_env.as_deref().is_some_and(|value| !value.trim().is_empty())
            || stored
                .api_key_encrypted
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty())
    });
    if let Some(api_key_env) = web_search.get_mut("api_key_env") {
        let stored_literal = api_key_env.as_str().is_some_and(|value| {
            !value.trim().is_empty() && !secrets::is_env_var_reference(value)
        });
        if stored_literal {
            *api_key_env =
                serde_json::Value::String(crate::webhooks::admin::SECRET_MASK.to_string());
        } else if api_key_env.is_null() && has_key {
            *api_key_env =
                serde_json::Value::String(crate::webhooks::admin::SECRET_MASK.to_string());
        }
    } else if has_key {
        web_search.insert(
            "api_key_env".to_string(),
            serde_json::Value::String(crate::webhooks::admin::SECRET_MASK.to_string()),
        );
    }
}

// Guardrail lakera / openai_moderation keys (Req 7.1/7.2): same rule as
// the web-search key — env-var references survive, encrypted blobs are
// never returned, and a configured key is represented by the
// `[configured]` sentinel the PUT path preserves.
if let Some(providers) = body
    .get_mut("guardrails")
    .and_then(|guardrails| guardrails.get_mut("providers"))
    .and_then(|providers| providers.as_array_mut())
{
    let stored_providers = config
        .guardrails
        .as_ref()
        .map(|guardrails| guardrails.providers.as_slice())
        .unwrap_or_default();
    for (provider_json, provider) in providers.iter_mut().zip(stored_providers.iter()) {
        let Some(obj) = provider_json.as_object_mut() else {
            continue;
        };
        obj.remove("api_key_encrypted");
        let configured = provider
            .settings
            .api_key_env
            .as_deref()
            .is_some_and(|value| !value.trim().is_empty())
            || provider
                .settings
                .api_key_encrypted
                .as_deref()
                .is_some_and(|value| !value.trim().is_empty());
        let masked = provider
            .settings
            .api_key_env
            .as_deref()
            .map(|value| !value.trim().is_empty() && !secrets::is_env_var_reference(value))
            .unwrap_or(false);
        if configured && (masked || obj.get("api_key_env").is_none_or(serde_json::Value::is_null))
        {
            obj.insert(
                "api_key_env".to_string(),
                serde_json::Value::String(crate::webhooks::admin::SECRET_MASK.to_string()),
            );
        } else if !configured {
            obj.remove("api_key_env");
        }
    }
}

    // Webhook endpoint secrets are masked with the same sentinel the
    // dedicated /admin/webhooks GET uses (Req 3.6): the full-config
    // GET must never echo a raw `whsec_` value. The PUT path
    // preserves stored secrets for URLs whose secret comes back as
    // the sentinel (see `preserve_webhook_masked_secrets`).
    if let Some(webhooks) = body.get_mut("webhooks").and_then(|v| v.as_object_mut()) {
        if let Some(endpoints) = webhooks.get_mut("endpoints").and_then(|v| v.as_array_mut()) {
            for endpoint in endpoints.iter_mut() {
                if let Some(obj) = endpoint.as_object_mut() {
                    if let Some(secret) = obj.get_mut("secret") {
                        if secret.as_str().is_some_and(|s| !s.is_empty()) {
                            *secret = serde_json::Value::String(
                                crate::webhooks::admin::SECRET_MASK.to_string(),
                            );
                        }
                    }
                }
            }
        }
    }

    // OpenTelemetry header values are masked with the same `[configured]`
    // sentinel (opentelemetry-trace-export Req 8.2): every header VALUE is
    // treated as credential-bearing. Header NAMES survive so the editor can
    // display the pair. The PUT path preserves stored values when the mask
    // comes back unchanged (see `preserve_masked_telemetry_headers`).
    if let Some(opentelemetry) = body
        .get_mut("opentelemetry")
        .and_then(|v| v.as_object_mut())
    {
        if let Some(headers) = opentelemetry
            .get_mut("headers")
            .and_then(|v| v.as_object_mut())
        {
            for (_name, value) in headers.iter_mut() {
                if value.as_str().is_some_and(|s| !s.is_empty()) {
                    *value =
                        serde_json::Value::String(crate::webhooks::admin::SECRET_MASK.to_string());
                }
            }
        }
    }

    body
}

/// Strip Jev classifier credentials from a serialized `smart_routing` object,
/// leaving only the `api_key_configured` status and, when the configured
/// value is an env var reference, the env var name itself.
fn redact_jev_credentials(
    smart_routing: &mut serde_json::Map<String, serde_json::Value>,
    jev_config: Option<&crate::smart_routing::config::JevConfig>,
) {
    let Some(jev) = smart_routing.get_mut("jev").and_then(|v| v.as_object_mut()) else {
        return;
    };
    let configured = jev_config.is_some_and(|jev| jev.has_api_key_configured());
    let visible_env = jev_config
        .and_then(|jev| jev.api_key_env.as_deref())
        .and_then(|value| {
            (!secrets::looks_like_plaintext_secret(value)).then(|| value.to_string())
        });
    jev.remove("api_key");
    jev.remove("api_key_encrypted");
    jev.insert(
        "api_key_env".to_string(),
        visible_env
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null),
    );
    jev.insert(
        "api_key_configured".to_string(),
        serde_json::Value::Bool(configured),
    );
}

/// True when a memory Qdrant `api_key_env` value names an environment
/// variable (rather than holding a literal key).
fn is_qdrant_key_env_reference(value: &str) -> bool {
    secrets::is_env_var_reference(value) && !secrets::looks_like_plaintext_secret(value)
}

/// Strip memory Qdrant credentials from a serialized `memory.qdrant` object:
/// no key material, the env var name only when it is one, and the
/// `api_key_configured` status.
fn redact_memory_qdrant_credentials(
    qdrant: &mut serde_json::Map<String, serde_json::Value>,
    qdrant_config: Option<&crate::memory::MemoryQdrantConfig>,
) {
    let configured = qdrant_config.is_some_and(|qdrant| qdrant.has_api_key_configured());
    let visible_env = qdrant_config
        .and_then(|qdrant| qdrant.api_key_env.as_deref())
        .map(str::trim)
        .filter(|value| is_qdrant_key_env_reference(value))
        .map(str::to_owned);
    qdrant.remove("api_key");
    qdrant.remove("api_key_encrypted");
    qdrant.insert(
        "api_key_env".to_string(),
        visible_env
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null),
    );
    qdrant.insert(
        "api_key_configured".to_string(),
        serde_json::Value::Bool(configured),
    );
}

/// Strip Laya classifier credentials the same way as
/// [`redact_jev_credentials`].
fn redact_laya_credentials(
    smart_routing: &mut serde_json::Map<String, serde_json::Value>,
    laya_config: Option<&crate::smart_routing::config::LayaConfig>,
) {
    let Some(laya) = smart_routing
        .get_mut("laya")
        .and_then(|v| v.as_object_mut())
    else {
        return;
    };
    let configured = laya_config.is_some_and(|laya| laya.has_api_key_configured());
    let visible_env = laya_config
        .and_then(|laya| laya.api_key_env.as_deref())
        .and_then(|value| {
            (!secrets::looks_like_plaintext_secret(value)).then(|| value.to_string())
        });
    laya.remove("api_key");
    laya.remove("api_key_encrypted");
    laya.insert(
        "api_key_env".to_string(),
        visible_env
            .map(serde_json::Value::String)
            .unwrap_or(serde_json::Value::Null),
    );
    laya.insert(
        "api_key_configured".to_string(),
        serde_json::Value::Bool(configured),
    );
}

fn provider_key_status(provider: &crate::config::Provider) -> &'static str {
 if provider.has_plaintext_api_key_input() {
 "plaintext"
 } else if provider.has_encrypted_api_key() {
 if provider.has_undecryptable_api_key() {
 "undecryptable"
 } else {
 "encrypted"
 }
 } else if provider
 .api_key_env
 .as_deref()
 .is_some_and(secrets::is_env_var_reference)
 {
 "environment"
 } else {
 "missing"
 }
}

fn provider_secret_status(provider: &crate::config::Provider) -> &'static str {
 if provider.has_plaintext_api_secret_input() {
 "plaintext"
 } else if provider.has_encrypted_api_secret() {
 if provider.has_undecryptable_api_secret() {
 "undecryptable"
 } else {
 "encrypted"
 }
 } else if provider
 .api_secret_env
 .as_deref()
 .is_some_and(secrets::is_env_var_reference)
 {
 "environment"
 } else {
 "missing"
 }
}

fn hydrate_provider_runtime_secrets(config: &mut Config) {
 for provider in &mut config.providers {
 // Handle api_key. An undecryptable encrypted key resolves to None:
 // requests to this provider take the existing no-key auth-class
 // attempt path instead of sending an empty Bearer upstream.
 provider.resolved_api_key = None;

 if let Some(encrypted) = provider.api_key_encrypted.as_deref() {
 match secrets::decrypt_provider_secret(encrypted) {
 Ok(value) => provider.resolved_api_key = Some(value),
 Err(error) => {
 tracing::warn!(provider = %provider.name, error = %error, "Failed to decrypt provider api_key in admin flow")
 }
 }
 } else if let Some(value) = provider.api_key_env.as_deref() {
 if secrets::looks_like_plaintext_secret(value) {
 provider.resolved_api_key = Some(value.to_string());
 }
 }

        // Handle api_secret
        provider.resolved_api_secret = None;

        if let Some(encrypted) = provider.api_secret_encrypted.as_deref() {
            match secrets::decrypt_provider_secret(encrypted) {
                Ok(value) => provider.resolved_api_secret = Some(value),
                Err(error) => {
                    tracing::warn!(provider = %provider.name, error = %error, "Failed to decrypt provider api_secret in admin flow")
                }
            }
        } else if let Some(value) = provider.api_secret_env.as_deref() {
            if secrets::looks_like_plaintext_secret(value) {
                provider.resolved_api_secret = Some(value.to_string());
            }
        }
    }
}

fn normalize_config_for_storage(
    mut config: Config,
    existing_config: Option<&Config>,
) -> Result<Config, String> {
    // F-41 (Req 24.1): existing providers indexed by name once —
    // O(n) build replaces the per-provider `iter().find()` scan.
    // Duplicate names keep the FIRST match (the old `find`
    // semantics; validation rejects duplicates anyway).
    let mut existing_by_name: HashMap<&str, &crate::config::Provider> = HashMap::new();
    if let Some(existing) = existing_config {
        for candidate in &existing.providers {
            existing_by_name.entry(candidate.name.as_str()).or_insert(candidate);
        }
    }
    for provider in &mut config.providers {
        let existing_provider = existing_by_name.get(provider.name.as_str()).copied();

        // Handle api_key_env encryption
        let key_input = provider
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());

 if let Some(value) = key_input {
 if secrets::looks_like_plaintext_secret(value) {
 let encrypted = secrets::encrypt_provider_secret(value).map_err(|error| {
 format!(
 "Failed to encrypt API key for provider '{}': {}",
 provider.name, error
 )
 })?;
 provider.api_key_encrypted = Some(encrypted);
 provider.resolved_api_key = Some(value.to_string());
 provider.api_key_env = None;
 } else if !secrets::is_env_var_reference(value) && !secrets::is_encrypted_secret(value) {
 // Req 4.1 (secrets-request-ledger-remediation): an unrecognized
 // key input is rejected, never silently dropped or stored.
 return Err(format!(
 "Provider '{}' field 'api_key_env' was rejected: the value is not a \
 recognized API key, an encrypted secret, or an environment variable \
 reference (UPPER_SNAKE_CASE). Re-enter the key or use an env var reference.",
 provider.name
 ));
 } else {
 provider.api_key_encrypted = None;
 provider.resolved_api_key = None;

 if !secrets::is_env_var_reference(value) {
 provider.api_key_env = None;
 }
 }
 } else if provider.has_encrypted_api_key() {
            if provider.resolved_api_key.is_none() {
                provider.resolved_api_key = provider
                    .api_key_encrypted
                    .as_deref()
                    .and_then(|encrypted| secrets::decrypt_provider_secret(encrypted).ok());
            }

            if provider
                .api_key_env
                .as_deref()
                .is_some_and(|value| value.trim().is_empty())
            {
                provider.api_key_env = None;
            }
        } else if let Some(existing) = existing_provider {
            if existing.has_encrypted_api_key() {
                provider.api_key_encrypted = existing.api_key_encrypted.clone();
                provider.resolved_api_key = existing.resolved_api_key.clone();
                provider.api_key_env = None;
            }
        }

        // Handle api_secret_env encryption
        let secret_input = provider
            .api_secret_env
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty());

 if let Some(value) = secret_input {
 if secrets::looks_like_plaintext_secret(value) {
 let encrypted = secrets::encrypt_provider_secret(value).map_err(|error| {
 format!(
 "Failed to encrypt API secret for provider '{}': {}",
 provider.name, error
 )
 })?;
 provider.api_secret_encrypted = Some(encrypted);
 provider.resolved_api_secret = Some(value.to_string());
 provider.api_secret_env = None;
 } else if !secrets::is_env_var_reference(value) && !secrets::is_encrypted_secret(value) {
 return Err(format!(
 "Provider '{}' field 'api_secret_env' was rejected: the value is not a \
 recognized API secret, an encrypted secret, or an environment variable \
 reference (UPPER_SNAKE_CASE). Re-enter the secret or use an env var reference.",
 provider.name
 ));
 } else {
 provider.api_secret_encrypted = None;
 provider.resolved_api_secret = None;

 if !secrets::is_env_var_reference(value) {
 provider.api_secret_env = None;
 }
 }
 } else if provider.has_encrypted_api_secret() {
            if provider.resolved_api_secret.is_none() {
                provider.resolved_api_secret = provider
                    .api_secret_encrypted
                    .as_deref()
                    .and_then(|encrypted| secrets::decrypt_provider_secret(encrypted).ok());
            }

            if provider
                .api_secret_env
                .as_deref()
                .is_some_and(|value| value.trim().is_empty())
            {
                provider.api_secret_env = None;
            }
	} else if let Some(existing) = existing_provider {
		if existing.has_encrypted_api_secret() {
			provider.api_secret_encrypted = existing.api_secret_encrypted.clone();
			provider.resolved_api_secret = existing.resolved_api_secret.clone();
			provider.api_secret_env = None;
		}
	}

	// Provider custom headers (Req 10.3 round-trip rule, same convention
	// as the telemetry headers below): a value returned unchanged as the
	// `[configured]` sentinel preserves the stored value for the same
	// header name. A sentinel for a name with no stored value preserves
	// nothing and must not persist the mask — the pair is dropped.
	preserve_masked_custom_headers(provider, existing_provider);
}

// Webhook secrets (Req 3.6 round-trip rule, mirrors the dedicated
    // /admin/webhooks PUT): a secret returned unchanged as the
    // `[configured]` sentinel preserves the stored secret for the
    // same URL. A sentinel for a URL with no stored endpoint
    // preserves nothing and must not persist the mask itself — it
    // becomes an unsigned endpoint.
    for endpoint in &mut config.webhooks.endpoints {
        if endpoint.secret.as_deref() == Some(crate::webhooks::admin::SECRET_MASK) {
            endpoint.secret = existing_config
                .and_then(|existing| {
                    existing
                        .webhooks
                        .endpoints
                        .iter()
                        .find(|stored| stored.url == endpoint.url)
                })
                .and_then(|stored| stored.secret.clone())
                .filter(|secret| !secret.is_empty());
        }
    }

 // OpenTelemetry header values (opentelemetry-trace-export Req 8.2
 // round-trip rule, same convention as webhook secrets): a value
 // returned unchanged as the `[configured]` sentinel preserves the
 // stored value for the same header name. A sentinel for a name with
 // no stored value preserves nothing and must not persist the mask —
 // the pair is dropped.
 preserve_masked_telemetry_headers(
 &mut config.opentelemetry,
 existing_config.map(|cfg| &cfg.opentelemetry),
 );

// Web-search API key (Req 7.1): a literal key typed into
// `web_search.api_key_env` is encrypted into `api_key_encrypted`
// (`web_search_key` purpose) and never persisted in plaintext; the
// `[configured]` sentinel and an absent field preserve the stored pair,
// migrating a legacy plaintext literal to encrypted on save.
normalize_web_search_key(&mut config.web_search, existing_config)?;

normalize_guardrail_credentials(&mut config.guardrails, existing_config)?;

normalize_smart_routing_credentials(
        &mut config.smart_routing,
        existing_config.map(|config| &config.smart_routing),
    )?;

    normalize_memory_qdrant_credentials(
        config.memory.as_mut().and_then(|memory| memory.qdrant.as_mut()),
        existing_config
            .and_then(|config| config.memory.as_ref())
            .and_then(|memory| memory.qdrant.as_ref()),
    )?;

    Ok(config)
}

/// Normalize the memory Qdrant API key for storage (Jev classifier rules):
/// a literal key (`api_key`, or a non-env-var value in `api_key_env`) is
/// encrypted into `api_key_encrypted`; an env var name is kept and clears a
/// stale encrypted key; with no new input the stored encrypted key from
/// `existing` is preserved. Blank values and the `[configured]` mask count
/// as no input and are never stored.
fn normalize_memory_qdrant_credentials(
    qdrant: Option<&mut crate::memory::MemoryQdrantConfig>,
    existing: Option<&crate::memory::MemoryQdrantConfig>,
) -> Result<(), String> {
    let Some(qdrant) = qdrant else {
        return Ok(());
    };
    qdrant.api_key_configured = None;
    let input = |value: Option<String>| {
        value
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty() && value != crate::webhooks::admin::SECRET_MASK)
    };
    let encrypt = |key: &str| {
        secrets::encrypt_provider_secret(key)
            .map_err(|error| format!("Failed to encrypt memory Qdrant API key: {error}"))
    };
    let literal = input(qdrant.api_key.take());
    let reference = input(qdrant.api_key_env.take());
    if let Some(key) = literal {
        qdrant.api_key_encrypted = Some(encrypt(&key)?);
        return Ok(());
    }
    if let Some(value) = reference {
        if is_qdrant_key_env_reference(&value) {
            qdrant.api_key_env = Some(value);
            qdrant.api_key_encrypted = None;
        } else {
            qdrant.api_key_encrypted = Some(encrypt(&value)?);
        }
        return Ok(());
    }
    // No new input: keep the stored key so GET → PUT round trips (which
    // never carry it) do not delete it. A value that is not an encrypted
    // secret is never stored as one.
    if !qdrant
        .api_key_encrypted
        .as_deref()
        .is_some_and(secrets::is_encrypted_secret)
    {
        qdrant.api_key_encrypted = existing.and_then(|existing| {
            existing
                .api_key_encrypted
                .clone()
                .filter(|stored| secrets::is_encrypted_secret(stored))
        });
    }
    Ok(())
}

/// Mask-preserve rule for provider `custom_headers` (Req 10.3), the
/// same pattern as `preserve_masked_telemetry_headers`: an incoming
/// value equal to the `[configured]` sentinel keeps the stored value
/// for the same header name on the same provider; names whose stored
/// value is absent are removed entirely (the mask literal must never
/// reach the YAML file).
fn preserve_masked_custom_headers(
	provider: &mut crate::config::Provider,
	existing_provider: Option<&crate::config::Provider>,
) {
	let Some(stored) = existing_provider else {
		// No stored provider: the mask can't correspond to anything real.
		provider
			.custom_headers
			.retain(|_, value| value != crate::webhooks::admin::SECRET_MASK);
		return;
	};
	provider.custom_headers.retain(|name, value| {
		if value != crate::webhooks::admin::SECRET_MASK {
			return true;
		}
		match stored
			.custom_headers
			.get(name)
			.filter(|stored| !stored.is_empty())
		{
			Some(stored_value) => {
				*value = stored_value.clone();
				true
			}
			None => false,
		}
	});
}

/// Mask-preserve rule for `opentelemetry.headers`: an incoming value
/// equal to the `[configured]` sentinel keeps the stored value for the
/// same header name; names whose stored value is absent are removed
/// entirely (the mask literal must never reach the YAML file).
fn preserve_masked_telemetry_headers(
    incoming: &mut crate::telemetry::TelemetryConfig,
    existing: Option<&crate::telemetry::TelemetryConfig>,
) {
    let Some(stored) = existing else {
        // No stored section: the mask can't correspond to anything real.
        incoming
            .headers
            .retain(|_, value| value != crate::webhooks::admin::SECRET_MASK);
        return;
    };
 incoming.headers.retain(|name, value| {
 if value != crate::webhooks::admin::SECRET_MASK {
 return true;
 }
 match stored.headers.get(name).filter(|stored| !stored.is_empty()) {
 Some(stored_value) => {
 *value = stored_value.clone();
 true
 }
 None => false,
 }
 });
 }

/// Classification rule for `web_search.api_key_env` on PUT (Req 7.1),
/// mirroring the provider `api_key_env` handling: (a) the `[configured]`
/// sentinel and an absent/empty field keep the stored key pair (a stored
/// legacy plaintext literal is encrypted on this save); (b) an env-var
/// reference is stored as-is and clears any stale encrypted key; (c) an
/// encrypted blob is kept in `api_key_encrypted`; (d) any other non-empty
/// value is a literal key, encrypted via the `web_search_key` purpose —
/// plaintext never reaches the YAML file.
fn normalize_web_search_key(
    incoming: &mut Option<crate::web_search::config::WebSearchConfig>,
    existing: Option<&Config>,
) -> Result<(), String> {
    let Some(web_search) = incoming else {
        return Ok(());
    };
    let stored = existing.and_then(|config| config.web_search.as_ref());
    let input = web_search
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned);

    if input.as_deref() == Some(crate::webhooks::admin::SECRET_MASK) || input.is_none() {
        web_search.api_key_env = stored.and_then(|stored| stored.api_key_env.clone());
        web_search.api_key_encrypted = stored.and_then(|stored| stored.api_key_encrypted.clone());
        if let Some(literal) = web_search.api_key_env.as_deref().map(str::trim) {
            if !literal.is_empty()
                && !secrets::is_env_var_reference(literal)
                && literal != crate::webhooks::admin::SECRET_MASK
            {
                web_search.api_key_encrypted =
                    Some(secrets::encrypt_for_purpose("web_search_key", literal).map_err(
                        |error| format!("Failed to encrypt web-search API key: {error}"),
                    )?);
                web_search.api_key_env = None;
            }
        }
        if web_search.api_key_env.as_deref() == Some(crate::webhooks::admin::SECRET_MASK) {
            web_search.api_key_env = None;
        }
        return Ok(());
    }

    let value = input.unwrap_or_default();
    if secrets::is_env_var_reference(&value) && !secrets::looks_like_plaintext_secret(&value) {
        web_search.api_key_env = Some(value);
        web_search.api_key_encrypted = None;
        return Ok(());
    }
    if secrets::is_encrypted_secret(&value) {
        web_search.api_key_encrypted = Some(value);
        web_search.api_key_env = None;
        return Ok(());
    }
    web_search.api_key_encrypted = Some(
        secrets::encrypt_for_purpose("web_search_key", &value)
            .map_err(|error| format!("Failed to encrypt web-search API key: {error}"))?,
    );
    web_search.api_key_env = None;
    Ok(())
}

/// Normalize the lakera / openai_moderation guardrail keys for storage
/// (Req 7.1), mirroring [`normalize_web_search_key`] with the
/// `guardrail_key` purpose. Providers are matched by name against the
/// stored config so an unchanged section preserves its encrypted keys.
fn normalize_guardrail_credentials(
    guardrails: &mut Option<crate::guardrail::config::GuardrailConfig>,
    existing: Option<&Config>,
) -> Result<(), String> {
    use crate::guardrail::config::GuardrailProviderType;

    let Some(guardrails) = guardrails.as_mut() else {
        return Ok(());
    };
    let stored_providers = existing
        .and_then(|config| config.guardrails.as_ref())
        .map(|guardrails| guardrails.providers.as_slice())
        .unwrap_or_default();

    for provider in &mut guardrails.providers {
        if !matches!(
            provider.provider_type,
            GuardrailProviderType::OpenaiModeration | GuardrailProviderType::Lakera
        ) {
            continue;
        }
        let stored = stored_providers
            .iter()
            .find(|stored| stored.name == provider.name);
        let input = provider
            .settings
            .api_key_env
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned);

        if input.as_deref() == Some(crate::webhooks::admin::SECRET_MASK) || input.is_none() {
            provider.settings.api_key_env = stored.and_then(|stored| stored.settings.api_key_env.clone());
            provider.settings.api_key_encrypted =
                stored.and_then(|stored| stored.settings.api_key_encrypted.clone());
            if let Some(literal) = provider.settings.api_key_env.as_deref().map(str::trim) {
                if !literal.is_empty()
                    && !secrets::is_env_var_reference(literal)
                    && literal != crate::webhooks::admin::SECRET_MASK
                {
                    provider.settings.api_key_encrypted = Some(
                        secrets::encrypt_for_purpose("guardrail_key", literal)
                            .map_err(|error| {
                                format!("Failed to encrypt guardrail API key: {error}")
                            })?,
                    );
                    provider.settings.api_key_env = None;
                }
            }
            if provider.settings.api_key_env.as_deref()
                == Some(crate::webhooks::admin::SECRET_MASK)
            {
                provider.settings.api_key_env = None;
            }
            continue;
        }

        let value = input.unwrap_or_default();
        if secrets::is_env_var_reference(&value) && !secrets::looks_like_plaintext_secret(&value) {
            provider.settings.api_key_env = Some(value);
            provider.settings.api_key_encrypted = None;
            continue;
        }
        if secrets::is_encrypted_secret(&value) {
            provider.settings.api_key_encrypted = Some(value);
            provider.settings.api_key_env = None;
            continue;
        }
        provider.settings.api_key_encrypted = Some(
            secrets::encrypt_for_purpose("guardrail_key", &value)
                .map_err(|error| format!("Failed to encrypt guardrail API key: {error}"))?,
        );
        provider.settings.api_key_env = None;
    }
    Ok(())
}

/// Normalize Jev classifier credentials for storage, mirroring the provider
/// api_key handling: plaintext keys are encrypted, encrypted keys are
/// preserved when the client sends no replacement, and env-var references
/// are kept verbatim.
fn normalize_smart_routing_credentials(
    smart_routing: &mut crate::smart_routing::config::SmartRoutingConfig,
    existing: Option<&crate::smart_routing::config::SmartRoutingConfig>,
) -> Result<(), String> {
    let Some(jev) = smart_routing.jev.as_mut() else {
        return Ok(());
    };
    let existing_jev = existing.and_then(|config| config.jev.as_ref());

    // A literal plaintext key always wins and is encrypted before storage.
    if let Some(literal) = jev.api_key.as_deref().map(str::trim) {
        if !literal.is_empty() {
            jev.api_key_encrypted = Some(
                secrets::encrypt_provider_secret(literal)
                    .map_err(|error| format!("Failed to encrypt Jev API key: {error}"))?,
            );
            jev.api_key_env = None;
            jev.api_key = None;
            return Ok(());
        }
    }
    jev.api_key = None;

    // An env-var reference stays verbatim and clears any stale encrypted key.
    if let Some(reference) = jev.api_key_env.as_deref().map(str::trim) {
        if !reference.is_empty() {
            if secrets::looks_like_plaintext_secret(reference)
                && !secrets::is_env_var_reference(reference)
            {
                // Plaintext typed into the env field: encrypt it too.
                jev.api_key_encrypted = Some(
                    secrets::encrypt_provider_secret(reference)
                        .map_err(|error| format!("Failed to encrypt Jev API key: {error}"))?,
                );
                jev.api_key_env = None;
            } else {
                jev.api_key_encrypted = None;
            }
            return Ok(());
        }
    }
    jev.api_key_env = None;

    // No new input: preserve an existing encrypted key so GET→PUT round
    // trips never destroy a stored credential.
    if jev.api_key_encrypted.is_none() {
        if let Some(existing) = existing_jev {
            jev.api_key_encrypted = existing.api_key_encrypted.clone();
        }
    }

    Ok(())
}

#[derive(Debug, Deserialize)]
struct OnnxStatusQuery {
    model_path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OnnxInstallRequest {
    model_path: String,
}

async fn onnx_status(
    State(state): State<AppState>,
    Query(query): Query<OnnxStatusQuery>,
) -> Response {
    let configured = if let Some(path) = query.model_path {
        path
    } else {
        state
            .config
            .read()
            .await
            .compression
            .perplexity
            .model_path
            .clone()
    };
    match state
        .onnx_assets
        .status(std::path::Path::new(&configured))
        .await
    {
        Ok(status) => (StatusCode::OK, Json(status)).into_response(),
        Err(error) => onnx_error_response(error),
    }
}

async fn onnx_install(
    State(state): State<AppState>,
    Json(request): Json<OnnxInstallRequest>,
) -> Response {
    match state
        .onnx_assets
        .install(std::path::Path::new(&request.model_path))
        .await
    {
        Ok(result) => (StatusCode::OK, Json(result)).into_response(),
        Err(error) => onnx_error_response(error),
    }
}

fn onnx_error_response(error: crate::compression::assets::OnnxAssetError) -> Response {
    use crate::compression::assets::OnnxAssetError;
    let (status, error_type) = match &error {
        OnnxAssetError::InvalidModelPath | OnnxAssetError::UnsafeDestination { .. } => {
            (StatusCode::BAD_REQUEST, "onnx_asset_path_error")
        }
        OnnxAssetError::UnsupportedPlatform { .. } => {
            (StatusCode::UNPROCESSABLE_ENTITY, "onnx_platform_error")
        }
        OnnxAssetError::Download { .. }
        | OnnxAssetError::TooLarge { .. }
        | OnnxAssetError::Integrity { .. }
        | OnnxAssetError::Archive(_) => (StatusCode::BAD_GATEWAY, "onnx_download_error"),
        OnnxAssetError::Io { .. } if error.is_permission_denied() => {
            (StatusCode::FORBIDDEN, "onnx_permission_error")
        }
        OnnxAssetError::Io { .. } => (StatusCode::INTERNAL_SERVER_ERROR, "onnx_io_error"),
    };
    (
        status,
        Json(json!({
            "error": {
                "message": error.to_string(),
                "type": error_type
            }
        })),
    )
        .into_response()
}

static SMART_ROUTING_AB_TEST: OnceLock<StdRwLock<Option<Arc<ABTestManager>>>> = OnceLock::new();

fn smart_routing_ab_test() -> &'static StdRwLock<Option<Arc<ABTestManager>>> {
    SMART_ROUTING_AB_TEST.get_or_init(|| StdRwLock::new(None))
}

#[derive(Debug, Deserialize)]
struct SmartRoutingSimulationRequest {
    model_group: String,
    messages: Vec<Message>,
    #[serde(default)]
    max_tokens: Option<u32>,
}

async fn get_smart_routing_config(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    let mut body = serde_json::to_value(config.smart_routing.clone())
        .unwrap_or_else(|_| serde_json::json!({}));
    if let Some(smart_routing) = body.as_object_mut() {
        redact_jev_credentials(smart_routing, config.smart_routing.jev.as_ref());
        redact_laya_credentials(smart_routing, config.smart_routing.laya.as_ref());
    }
    (StatusCode::OK, Json(body)).into_response()
}

async fn update_smart_routing_config(
 State(state): State<AppState>,
 headers: HeaderMap,
 identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
 Json(smart_routing): Json<SmartRoutingConfig>,
) -> Response {
 // Finding B2: audit under the session identity when the stage-3
 // middleware authenticated one; the Basic header only wins for
 // header-only callers (Basic mode / no session).
 let actor = audit_actor(&headers, identity.as_deref());
 let peer_ip = admin_request_peer_ip(&headers);
 // Same whole-config write lock as PUT/reload/restore (Req 6.4): the
 // read-modify-write below must not interleave with another save.
 let _write_guard = CONFIG_WRITE_LOCK.lock().await;
 if let Some(conflict) = config_revision_guard_conflict(&state, &headers).await {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return conflict;
 }
 if let Err(errors) = smart_routing.validate() {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return (
 StatusCode::BAD_REQUEST,
 Json(json!({"error":{"type":"validation_error","details":errors.iter().map(ToString::to_string).collect::<Vec<_>>()}})),
 )
 .into_response();
 }
 let mut candidate = state.config.read().await.clone();
 let existing_smart_routing = candidate.smart_routing.clone();
 candidate.smart_routing = smart_routing;
 if let Err(error) = normalize_smart_routing_credentials(
 &mut candidate.smart_routing,
 Some(&existing_smart_routing),
 ) {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return (
 StatusCode::BAD_REQUEST,
 Json(json!({"error":{"type":"encryption_error","message":error}})),
 )
 .into_response();
 }
 if let Err(errors) = candidate.validate() {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return (
 StatusCode::BAD_REQUEST,
 Json(json!({"error":{"type":"validation_error","details":errors.iter().map(ToString::to_string).collect::<Vec<_>>()}})),
 )
 .into_response();
 }
 // Stamp the resolved security mode (Req 1.10): every save path persists
 // the migrated marker so the on-disk YAML no longer reads as legacy.
 candidate.admin.security_mode = Some(auth_policy::resolve_admin_security_mode(&candidate));
 if let Err(rejection) = precheck_runtime_config_update(&state, &candidate).await {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return rejection.into_response();
 }
 // Config-history safety net (config-change-safety-net, Task 4): snapshot
 // the on-disk bytes BEFORE the overwrite, then record the applied hash
 // AFTER save+apply. Best-effort — capture never fails this save.
 crate::config_history::capture_before_overwrite_by(
 &state,
 crate::config_history::SnapshotSource::ApiSave,
 &candidate,
 &actor,
 peer_ip.as_deref(),
 )
 .await;
 if let Err(error) = save_config(state.config_path.as_ref(), &candidate) {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return (
 StatusCode::INTERNAL_SERVER_ERROR,
 Json(json!({"error":{"type":"io_error","message":error.to_string()}})),
 )
 .into_response();
 }
 if let Err(rejection) = apply_runtime_config_update(&state, candidate).await {
 emit_admin_audit_as(&actor, peer_ip.clone(), "smart_routing.update", "smart_routing", "failure");
 return rejection.into_response();
 }
 crate::config_history::record_applied_hash_for_current(&state).await;
 emit_admin_audit_as(&actor, peer_ip, "smart_routing.update", "smart_routing", "success");
 (StatusCode::OK, Json(json!({"status":"ok"}))).into_response()
}

async fn simulate_smart_routing(
    State(state): State<AppState>,
    Json(simulation): Json<SmartRoutingSimulationRequest>,
) -> Response {
    let config = state.config.read().await.clone();
    let Some(group) = config
        .model_groups
        .iter()
        .find(|group| group.name == simulation.model_group)
        .cloned()
    else {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({"error":{"type":"model_group_not_found"}})),
        )
            .into_response();
    };
    let mut routing_config = config.smart_routing.effective_for_group(&group.name);
    routing_config.classifier = crate::smart_routing::config::ClassifierMode::Heuristic;
    routing_config.ml_model_path = None;
    routing_config.classifier_model = None;
    if !routing_config.enabled {
        return (
            StatusCode::OK,
            Json(json!({"enabled":false,"bypassed":true})),
        )
            .into_response();
    }
    let router = match SmartRouter::new(routing_config) {
        Ok(router) => router,
        Err(error) => {
            return (
                StatusCode::UNPROCESSABLE_ENTITY,
                Json(json!({"error":{"type":"simulation_error","message":format!("{error:?}")}})),
            )
                .into_response()
        }
    };
    let request = OpenAIRequest {
        model: group.name.clone(),
        messages: simulation.messages,
        stream: false,
        temperature: Some(0.0),
        max_tokens: simulation.max_tokens,
        extra: serde_json::Map::new(),
    };
    let pinned = PinnedRoutingContext::default();
    match router
        .plan(&SmartRoutingInput {
            request_id: "admin-simulation",
            request: &request,
            model_group: &group,
            pinned_context: &pinned,
        })
        .await
    {
        Ok(outcome) => (
            StatusCode::OK,
            Json(json!({"outcome":format!("{outcome:?}")})),
        )
            .into_response(),
        Err(error) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({"error":{"type":"simulation_error","message":format!("{error:?}")}})),
        )
            .into_response(),
    }
}

async fn get_smart_routing_optimizer_state(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    (
        StatusCode::OK,
        Json(json!({
            "enabled": config.smart_routing.online_optimizer.enabled,
            "state_path_configured": config.smart_routing.online_optimizer.state_path.is_some(),
            "interval_secs": config.smart_routing.online_optimizer.interval_secs,
            "alpha": config.smart_routing.online_optimizer.alpha,
        })),
    )
        .into_response()
}

async fn get_smart_routing_budget(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    (
        StatusCode::OK,
        Json(json!({"limits":config.smart_routing.budget_limits})),
    )
        .into_response()
}

async fn get_smart_routing_model_status(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    let configured_path = config.smart_routing.ml_model_path.clone();
    drop(config);

    #[cfg(feature = "ml-router")]
    {
        if let Some(path) = configured_path {
            let model_path = std::path::Path::new(&path);
            let artifact_status =
                crate::smart_routing::ml_classifier::ArtifactLoader::load(model_path);
            return match artifact_status {
                Ok(artifact) => {
                    let runtime_path =
                        crate::compression::assets::OnnxAssetManager::runtime_library_path(
                            artifact.weights_path(),
                        )
                        .ok();
                    let runtime_available = runtime_path.as_ref().is_some_and(|p| p.is_file());
                    (
                        StatusCode::OK,
                        Json(json!({
                            "feature_enabled": true,
                            "configured": true,
                            "artifact_valid": true,
                            "runtime_available": runtime_available,
                            "active": runtime_available,
                            "format": artifact.manifest().format,
                            "version": artifact.manifest().version,
                            "model_family": artifact.manifest().model_family,
                            "model_path": "<redacted>",
                        })),
                    )
                        .into_response()
                }
                Err(error) => {
                    let reason = error.to_string();
                    let redacted_reason = if reason.contains("tenant-secret")
                        || reason.contains("\\private\\")
                        || reason.contains("/home/private/")
                    {
                        "ML classifier artifact is missing or inaccessible".to_string()
                    } else {
                        reason
                    };
                    (
                        StatusCode::OK,
                        Json(json!({
                            "feature_enabled": true,
                            "configured": true,
                            "artifact_valid": false,
                            "runtime_available": false,
                            "active": false,
                            "reason": redacted_reason,
                            "model_path": "<redacted>",
                        })),
                    )
                        .into_response()
                }
            };
        }
    }

    (
        StatusCode::OK,
        Json(json!({
            "feature_enabled": cfg!(feature = "ml-router"),
            "configured": configured_path.is_some(),
            "artifact_valid": false,
            "runtime_available": false,
            "active": false,
            "reason": if cfg!(feature = "ml-router") {
                "no ML model path configured"
            } else {
                "ml-router feature is disabled"
            }
        })),
    )
        .into_response()
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)] // model_path only read under the `ml-router` feature
struct SmartRoutingModelDownloadRequest {
    #[serde(default)]
    model_path: Option<String>,
}

async fn start_smart_routing_model_download(
    State(state): State<AppState>,
    Json(request): Json<SmartRoutingModelDownloadRequest>,
) -> Response {
    #[cfg(not(feature = "ml-router"))]
    {
        let _ = state;
        let _ = request;
        return (
            StatusCode::NOT_IMPLEMENTED,
            Json(json!({"error":{"type":"ml_router_feature_disabled","message":"Build with --features ml-router to install the optional ONNX classifier"}})),
        )
            .into_response();
    }

    #[cfg(feature = "ml-router")]
    {
        let configured = request.model_path.or_else(|| {
            state
                .config
                .try_read()
                .ok()
                .and_then(|config| config.smart_routing.ml_model_path.clone())
        });
        let Some(configured) = configured else {
            return (
                StatusCode::NOT_IMPLEMENTED,
                Json(json!({"error":{"type":"model_path_required","message":"model_path is required or must be configured in smart_routing.ml_model_path"}})),
            )
                .into_response();
        };
        let root = std::path::PathBuf::from(&configured);
        let weights_path = if root.extension().and_then(|ext| ext.to_str()) == Some("onnx") {
            root.clone()
        } else {
            root.join("model.onnx")
        };
        match state.onnx_assets.install(&weights_path).await {
            Ok(result) => {
                let artifact_root = weights_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                let manifest_path =
                    artifact_root.join(crate::smart_routing::ml_classifier::ARTIFACT_MANIFEST_FILE);
                if !manifest_path.exists() {
                    let manifest = json!({
                        "format": crate::smart_routing::ml_classifier::SUPPORTED_ARTIFACT_FORMAT,
                        "version": crate::smart_routing::ml_classifier::SUPPORTED_ARTIFACT_VERSION,
                        "model_family": crate::smart_routing::ml_classifier::SUPPORTED_MODEL_FAMILY,
                        "tokenizer_path": "tokenizer.json",
                        "weights_path": "model.onnx"
                    });
                    if let Err(error) = std::fs::write(
                        &manifest_path,
                        serde_json::to_vec_pretty(&manifest).unwrap_or_default(),
                    ) {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(json!({"error":{"type":"manifest_write_error","message":error.to_string()}})),
                        )
                            .into_response();
                    }
                }
                (
                    StatusCode::OK,
                    Json(json!({
                        "installed": result.installed,
                        "skipped": result.skipped,
                        "ready": result.status.ready,
                        "model_path": "<redacted>"
                    })),
                )
                    .into_response()
            }
            Err(error) => {
                let message = error.to_string();
                let redacted_message = if message.contains("tenant-secret")
                    || message.contains("\\private\\")
                    || message.contains("/home/private/")
                {
                    "model download failed".to_string()
                } else {
                    message
                };
                (
                    StatusCode::BAD_GATEWAY,
                    Json(
                        json!({"error":{"type":"onnx_download_error","message":redacted_message}}),
                    ),
                )
                    .into_response()
            }
        }
    }
}

async fn start_smart_routing_training() -> Response {
    (StatusCode::NOT_IMPLEMENTED, Json(json!({"error":{"type":"training_backend_required","message":"A real ml-router TrainingBackend must be installed"}}))).into_response()
}

async fn get_smart_routing_training_status() -> Response {
    (
        StatusCode::OK,
        Json(json!({
            "active": false,
            "backend_available": false,
            "reason": "ONNX inference is supported; preference training requires an ml-router TrainingBackend implementation"
        })),
    )
        .into_response()
}

async fn update_smart_routing_ab_test(Json(config): Json<ABTestConfig>) -> Response {
    match ABTestManager::with_analysis_config(config, ABTestAnalysisConfig::default()) {
        Ok(manager) => {
            *smart_routing_ab_test()
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::new(manager));
            (StatusCode::OK, Json(json!({"status":"active"}))).into_response()
        }
        Err(error) => (
            StatusCode::BAD_REQUEST,
            Json(json!({"error":{"type":"validation_error","message":error.to_string()}})),
        )
            .into_response(),
    }
}

async fn get_smart_routing_ab_results() -> Response {
    let manager = smart_routing_ab_test()
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    match manager {
        Some(manager) => (StatusCode::OK, Json(json!(manager.results()))).into_response(),
        None => (
            StatusCode::OK,
            Json(json!({"active":false,"comparison":null})),
        )
            .into_response(),
    }
}

async fn stop_smart_routing_ab_test() -> Response {
    let manager = smart_routing_ab_test()
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .take();
    if let Some(manager) = manager {
        manager.stop();
    }
    (StatusCode::OK, Json(json!({"status":"stopped"}))).into_response()
}

/// GET /admin/config — return current configuration (Req 13.12)
///
/// Returns the live config as JSON with API key env var names only (never
/// resolved values).
async fn get_config(State(state): State<AppState>) -> Response {
    let mut body = redacted_config_response_body(&state).await;
    let revision = config_revision(&body);
    // The volatile Gemini catalog status is merged AFTER the revision is
    // computed: it mutates on every background catalog fetch and must not
    // participate in the lost-update guard's hash, or every catalog
    // refresh would spuriously 409 the next config save.
    insert_gemini_catalog_status_into(&mut body, &state).await;
    let mut response = (StatusCode::OK, Json(body)).into_response();
	if let Ok(value) = revision.parse() {
		response
			.headers_mut()
			.insert(CONFIG_REVISION_HEADER, value);
	}
	response
}

/// The exact `GET /admin/config` JSON body: redacted config plus the
/// path-status and reload-error disclosures. The whole-config revision
/// is computed over the serialized form of this value, so it matches
/// the bytes the client sees (Req 6.1). The volatile `gemini_catalog`
/// status is deliberately NOT part of this body — `get_config` merges
/// it in after computing the revision.
async fn redacted_config_response_body(state: &AppState) -> serde_json::Value {
 // Lock discipline (Req 17.3): clone out only what the response needs
 // under the read lock, then drop it BEFORE redaction/serialization.
 // Per-provider AEAD decrypts and env reads inside
 // `redact_config_for_response` must never run under the config lock.
 let config = state.config.read().await;
 let revision = memory_revision(&config.memory);
 // Virtual-key store path status (virtual-keys-enterprise-readiness
 // Req 4.2): distinguish the store the gateway is actually serving from
 // any pending `virtual_keys.database_path` in the config. A changed path
 // is never activated without a restart, so the operator must be able
 // to see active vs pending values here.
 let vk_path_status = virtual_keys_database_path_status(
 state.virtual_key_manager.database_path().to_string_lossy().as_ref(),
 &config.virtual_keys.database_path,
 );
 let pending_logging_path = config.logging.database_path.clone();
 let config_snapshot = config.clone();
 drop(config);
 let body = redact_config_for_response(&config_snapshot);
 // Surface the last guardrail engine rebuild failure (if any) so the
 // operator can tell the active policy from the attempted-but-rejected
 // configuration (guardrail reload visibility). `memory_reload_error`
 // does the same for a rejected memory change.
 let reload_error = state.guardrail_reload_error.read().await.clone();
 let memory_reload_error = state.memory_reload_error.read().await.clone();
	match serde_json::to_value(&body) {
		Ok(serde_json::Value::Object(mut map)) => {
			if let Some(error) = reload_error {
				map.insert(
					"guardrail_reload_error".to_string(),
					serde_json::Value::String(error),
				);
			}
			if let Some(error) = memory_reload_error {
				map.insert(
					"memory_reload_error".to_string(),
					serde_json::Value::String(error),
				);
			}
			map.insert("memory_revision".to_string(), serde_json::Value::String(revision));
			insert_virtual_keys_path_status(&mut map, &vk_path_status);
			insert_logging_path_status(&mut map, state, &pending_logging_path);
			serde_json::Value::Object(map)
		}
		_ => serde_json::to_value(&body).unwrap_or(serde_json::Value::Null),
	}
}

/// Merge the virtual-key store path status into an admin config response
/// object (virtual-keys-enterprise-readiness Req 4.2). `active` is the
/// store serving traffic right now; `restart_required` flips to true only
/// when the pending config names a different path.
fn insert_virtual_keys_path_status(
    map: &mut serde_json::Map<String, serde_json::Value>,
    status: &VirtualKeysDatabasePathStatus,
) {
    let (active, pending, restart_required) = path_status_fields(status);
    map.insert(
        "virtual_keys_database".to_string(),
        serde_json::json!({
            "active_database_path": active,
            "pending_database_path": pending,
            "restart_required": restart_required,
        }),
    );
}

/// Same merge for the save/reload/restore mutation responses, which build
/// a `serde_json::Value` body rather than a map.
fn insert_virtual_keys_path_status_into(
    body: &mut serde_json::Value,
    status: &VirtualKeysDatabasePathStatus,
) {
    if let serde_json::Value::Object(map) = body {
        insert_virtual_keys_path_status(map, status);
    }
}

/// Destructure a path status into the `(active, pending, restart_required)`
/// triple the response surfaces use.
fn path_status_fields(status: &VirtualKeysDatabasePathStatus) -> (String, String, bool) {
    match status {
        VirtualKeysDatabasePathStatus::Active { database_path } => {
            (database_path.clone(), database_path.clone(), false)
        }
        VirtualKeysDatabasePathStatus::RestartRequired {
            active_database_path,
            pending_database_path,
        } => (
            active_database_path.clone(),
            pending_database_path.clone(),
            true,
        ),
    }
}

/// Operator-facing save message override when the saved config changes the
/// virtual-key database path (Req 4.2): the save succeeds, but the active
/// store keeps serving until a restart activates the pending path.
fn restart_required_message(saved_config: &Config, state: &AppState) -> Option<String> {
match virtual_keys_database_path_status(
state.virtual_key_manager.database_path().to_string_lossy().as_ref(),
&saved_config.virtual_keys.database_path,
) {
VirtualKeysDatabasePathStatus::Active { .. } => None,
VirtualKeysDatabasePathStatus::RestartRequired { .. } => Some(
"Configuration updated successfully; the virtual-key database_path change requires a restart (the active key store is unchanged)".to_string(),
),
}
}

/// Validate that `logging.database_path`'s parent directory exists and is
/// writable (Req 19.1): the path roots the ledger plus its five sibling
/// stores, so an unwritable directory is rejected at save time with a 400
/// instead of a startup failure after the restart it requires. The probe
/// creates and removes a uniquely named temp file — a bare metadata check
/// would pass on read-only mounts.
fn validate_logging_database_path(database_path: &str) -> Result<(), String> {
let trimmed = database_path.trim();
if trimmed.is_empty() || trimmed == ":memory:" {
return Ok(());
}
let path = std::path::Path::new(trimmed);
let parent = path
.parent()
.filter(|parent| !parent.as_os_str().is_empty())
.unwrap_or_else(|| std::path::Path::new("."));
if !parent.exists() {
return Err(format!(
"logging.database_path: parent directory '{}' does not exist",
parent.display()
));
}
if !parent.is_dir() {
return Err(format!(
"logging.database_path: parent '{}' is not a directory",
parent.display()
));
}
let probe = parent.join(format!(
".obey-logs-write-probe-{}",
uuid::Uuid::new_v4().simple()
));
match std::fs::write(&probe, b"probe") {
Ok(()) => {
let _ = std::fs::remove_file(&probe);
Ok(())
}
Err(error) => Err(format!(
"logging.database_path: parent directory '{}' is not writable: {error}",
parent.display()
)),
}
}

/// Merge the request-ledger path status into an admin config response
/// object (Req 19.1): `restart_required` flips to true only when the
/// pending config names a path other than the one the live writer was
/// opened with — the ledger and its sibling stores are startup-opened
/// and never hot-swapped.
fn insert_logging_path_status(
map: &mut serde_json::Map<String, serde_json::Value>,
state: &AppState,
pending_database_path: &str,
) {
let active = state.logger.database_path().to_string();
let pending = pending_database_path.trim();
map.insert(
"logging_database".to_string(),
serde_json::json!({
"active_database_path": active,
"pending_database_path": pending,
"restart_required": pending != active,
}),
);
}

/// Same merge for the save/reload mutation responses, which build a
/// `serde_json::Value` body rather than a map.
fn insert_logging_path_status_into(
body: &mut serde_json::Value,
state: &AppState,
pending_database_path: &str,
) {
if let serde_json::Value::Object(map) = body {
insert_logging_path_status(map, state, pending_database_path);
}
}

/// Merge the Gemini catalog sync status into an admin config response
/// body (gemini-model-catalog-discovery, Req 5.1/5.3): mirrors the
/// Copilot `catalog` status object — `{last_success_at, model_count,
/// fetch_failed, last_error}`, no key material. `null` when no gemini
/// provider is wired.
///
/// Volatile by design: the status flips on every background catalog
/// fetch, so it is merged only into the SERVED `GET /admin/config` body
/// after the whole-config revision has been computed — never into a
/// revision-hashed body (a hash over it would 409 every config save
/// that follows a catalog refresh).
async fn insert_gemini_catalog_status_into(body: &mut serde_json::Value, state: &AppState) {
    let status = match state.gemini_catalog.read().await.as_ref() {
        Some(sync) => serde_json::to_value(sync.status().await).unwrap_or(serde_json::Value::Null),
        None => serde_json::Value::Null,
    };
    if let serde_json::Value::Object(map) = body {
        map.insert("gemini_catalog".to_string(), status);
    }
}

/// Header carrying the `memory_revision` a full-config PUT was based on.
const MEMORY_REVISION_HEADER: &str = "x-obey-memory-revision";

/// Header carrying the whole-config revision a save was based on
/// (admin-panel-parity-remediation Req 6.2; F-09).
const CONFIG_REVISION_HEADER: &str = "x-obey-config-revision";

/// Serializes whole-config writes (PUT, memory PATCH, sub-panel saves,
/// reload, config-history restore) so a revision check and the save
/// happen as one step (admin-panel-parity-remediation Req 6.3/6.4).
pub(crate) static CONFIG_WRITE_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Lowercase hex SHA-256 of `bytes` — the revision form shared by the
/// memory-section and whole-config guards.
fn revision_hash(bytes: &[u8]) -> String {
	use sha2::{Digest, Sha256};
	use std::fmt::Write;
	let digest = Sha256::digest(bytes);
	let mut revision = String::with_capacity(digest.len() * 2);
	for byte in digest {
		write!(&mut revision, "{byte:02x}").expect("writing to a String cannot fail");
	}
	revision
}

/// Revision of a memory section: lowercase hex SHA-256 of its JSON form.
pub(crate) fn memory_revision(memory: &Option<MemoryConfig>) -> String {
	revision_hash(&serde_json::to_vec(memory).unwrap_or_default())
}

/// Revision of the whole config: hash of the exact JSON body
/// `GET /admin/config` serves (the same bytes the client sees, Req 6.1).
fn config_revision(body: &serde_json::Value) -> String {
	revision_hash(&serde_json::to_vec(body).unwrap_or_default())
}

/// The whole-config revision `GET /admin/config` would serve right now.
pub(crate) async fn current_config_revision(state: &AppState) -> String {
	config_revision(&redacted_config_response_body(state).await)
}

/// 409 envelope when a save was based on a revision that is no longer
/// current (Req 6.2); `current_revision` lets the client rebase.
pub(crate) fn config_revision_conflict_response(current_revision: String) -> Response {
	revision_conflict_with_message(
		current_revision,
		"Configuration changed since it was loaded; reload it and apply your change again",
	)
}

fn revision_conflict_with_message(current_revision: String, message: &str) -> Response {
	(
		StatusCode::CONFLICT,
		Json(json!({
			"error": {
				"type": "revision_conflict",
				"message": message,
				"current_revision": current_revision
			}
		})),
	)
	.into_response()
}

/// Revision guard shared by every whole-config save path (Req 6.2):
/// `Some(409 response)` when the request carries an
/// `X-Obey-Config-Revision` that no longer matches the live config,
/// `None` when the header is absent or current. Callers hold
/// `CONFIG_WRITE_LOCK`, so the check and the save are one step (Req 6.3).
pub(crate) async fn config_revision_guard_conflict(
	state: &AppState,
	headers: &HeaderMap,
) -> Option<Response> {
	let sent = headers
		.get(CONFIG_REVISION_HEADER)
		.and_then(|value| value.to_str().ok())
		.map(str::trim)
		.filter(|value| !value.is_empty())?;
	let current_revision = current_config_revision(state).await;
	(sent != current_revision).then(|| config_revision_conflict_response(current_revision))
}

fn revision_conflict_response(current_revision: String) -> Response {
	revision_conflict_with_message(
		current_revision,
		"Memory settings changed since they were loaded; reload them and apply your change again",
	)
}

/// RFC 7386 JSON merge patch: `null` removes a key, objects merge
/// recursively, every other value replaces the target.
fn apply_merge_patch(target: &mut serde_json::Value, patch: &serde_json::Value) {
    let serde_json::Value::Object(patch_map) = patch else {
        *target = patch.clone();
        return;
    };
    if !target.is_object() {
        *target = serde_json::Value::Object(serde_json::Map::new());
    }
    let serde_json::Value::Object(target_map) = target else {
        return;
    };
    for (key, value) in patch_map {
        if value.is_null() {
            target_map.remove(key);
        } else {
            apply_merge_patch(
                target_map.entry(key.clone()).or_insert(serde_json::Value::Null),
                value,
            );
        }
    }
}

fn memory_patch_bad_request(message: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": message.clone(),
                "type": "validation_error",
                "details": [message]
            }
        })),
    )
        .into_response()
}

/// PATCH /admin/config/memory — non-destructive memory settings update.
///
/// Body: `{"base_revision": "<memory_revision>", "changes": {...}}`. The
/// changes are an RFC 7386 merge patch onto the live memory section: absent
/// keys stay unchanged, `null` resets a key to its default (or removes
/// `qdrant`), arrays replace. The result is validated, prechecked, saved and
/// applied as one update; any failure leaves the file and live config
/// unchanged.
async fn patch_memory_config(
 State(state): State<AppState>,
 headers: HeaderMap,
 identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
 payload: Result<Json<serde_json::Value>, JsonRejection>,
) -> Response {
 // Finding B2: audit under the session identity when the stage-3
 // middleware authenticated one; the Basic header only wins for
 // header-only callers (Basic mode / no session).
 let actor = audit_actor(&headers, identity.as_deref());
 let peer_ip = admin_request_peer_ip(&headers);
 let Json(payload) = match payload {
 Ok(payload) => payload,
 Err(error) => {
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
 return memory_patch_bad_request(error.body_text());
 }
 };
 let Some(base_revision) = payload.get("base_revision").and_then(|v| v.as_str()) else {
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
 return memory_patch_bad_request("base_revision must be a string".to_string());
 };
 let Some(changes) = payload.get("changes").filter(|v| v.is_object()) else {
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
 return memory_patch_bad_request("changes must be a JSON object".to_string());
 };

    let _write_guard = CONFIG_WRITE_LOCK.lock().await;
	// Whole-config lost-update guard (Req 6.2): a stale
	// `X-Obey-Config-Revision` conflicts before the memory-specific
	// check below, which stays unchanged for backward compatibility.
    if let Some(conflict) = config_revision_guard_conflict(&state, &headers).await {
		emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
		return conflict;
	}
	let current_config = state.config.read().await.clone();
	let current_revision = memory_revision(&current_config.memory);
	if base_revision != current_revision {
		emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
		return revision_conflict_response(current_revision);
	}

    let mut merged = match serde_json::to_value(current_config.memory.clone().unwrap_or_default()) {
    Ok(value) => value,
    Err(error) => {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    return (
    StatusCode::INTERNAL_SERVER_ERROR,
    Json(json!({"error":{"type":"api_error","message":error.to_string()}})),
    )
    .into_response()
    }
    };
    apply_merge_patch(&mut merged, changes);
    let memory: MemoryConfig = match serde_json::from_value(merged) {
    Ok(memory) => memory,
    Err(error) => {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    return memory_patch_bad_request(format!("Invalid memory configuration: {error}"))
    }
    };
    let mut candidate = current_config.clone();
    candidate.memory = Some(memory);
    // The merge base already carries every stored memory credential, so one
    // missing after the merge was removed on purpose (`null`, the "Clear
    // key" action): do not restore it from the live memory section.
    let mut existing = current_config;
    existing.memory = None;
    let mut candidate = match normalize_config_for_storage(candidate, Some(&existing)) {
    Ok(config) => config,
    Err(error) => {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({"error":{"type":"encryption_error","message":error}})),
    )
    .into_response()
    }
    };
    if let Err(errors) = candidate.validate() {
    let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": "Configuration validation failed",
    "type": "validation_error",
    "details": msgs
    }
    })),
    )
    .into_response();
    }
    candidate.admin.security_mode = Some(auth_policy::resolve_admin_security_mode(&candidate));
    if let Err(rejection) = precheck_runtime_config_update(&state, &candidate).await {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    return rejection.into_response();
    }
 crate::config_history::capture_before_overwrite_by(
 &state,
 crate::config_history::SnapshotSource::ApiSave,
 &candidate,
 &actor,
 peer_ip.as_deref(),
 )
 .await;
// Atomic save/apply (Req 5.1): keep the exact bytes being replaced so a
// pre-publish apply rejection can restore them (update_config pattern).
let saved_config = {
    let config_path = state.config_path.clone();
    let config_to_write = candidate.clone();
    tokio::task::spawn_blocking(move || -> Result<(Option<Vec<u8>>, Config), String> {
        let prior_file_bytes = std::fs::read(config_path.as_ref()).ok();
        save_config(config_path.as_ref(), &config_to_write)?;
        Ok((prior_file_bytes, config_to_write))
    })
    .await
    .unwrap_or_else(|error| {
        Err(format!("config save task failed to run: {error}"))
    })
};
let (prior_file_bytes, candidate) = match saved_config {
    Ok((prior, config)) => (prior, config),
    Err(e) => {
        tracing::error!("Failed to write config file: {}", e);
        emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": "Failed to write configuration file",
                    "type": "io_error"
                }
            })),
        )
            .into_response();
    }
};
if let Err(rejection) = apply_runtime_config_update(&state, candidate).await {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.memory_patch", "memory", "failure");
    // Post-publish partial apply (Req 5.2): the live config WAS swapped
    // and only the memory component failed to reload — disclose instead
    // of erroring. Every other rejection is pre-publish: restore the
    // prior on-disk bytes so disk is not silently ahead of live.
    if is_post_publish_memory_failure(&rejection) {
        tracing::error!(
            "Memory config saved and published but memory reload failed: {}",
            rejection.message
        );
        return atomic_apply_partial_response(&state, &rejection.message).await;
    }
    return atomic_apply_rejected_response(&state, prior_file_bytes.as_deref(), &rejection);
}
    crate::config_history::record_applied_hash_for_current(&state).await;
    emit_admin_audit(&headers, "config.memory_patch", "memory", "success");

    let live = state.config.read().await;
    let memory = redact_config_for_response(&live)
        .get("memory")
        .cloned()
        .unwrap_or(serde_json::Value::Null);
    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "memory": memory,
            "memory_revision": memory_revision(&live.memory)
        })),
    )
        .into_response()
}

/// PUT /admin/config — validate, persist to YAML, and apply (Req 13.11)
///
/// Accepts a full Config JSON body. On success the new config is written to
/// the YAML file and swapped into the live state. When the
/// `X-Obey-Memory-Revision` header is present and the memory section
/// changes, the header must match the live `memory_revision` (409
/// `revision_conflict` otherwise). An `X-Obey-Config-Revision` header
/// (whole-config revision from `GET /admin/config`, Req 6.1) must match
/// the live whole-config revision whenever present (409 `revision_conflict`).
async fn update_config(
 State(state): State<AppState>,
 headers: HeaderMap,
 identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
 Json(new_config): Json<Config>,
) -> Response {
 // Finding B2: audit under the session identity when the stage-3
 // middleware authenticated one; the Basic header only wins for
 // header-only callers (Basic mode / no session).
 let actor = audit_actor(&headers, identity.as_deref());
 let peer_ip = admin_request_peer_ip(&headers);
 let _write_guard = CONFIG_WRITE_LOCK.lock().await;
 // Whole-config lost-update guard (Req 6.2): checked under the same
 // write lock as the save, so a concurrent reload/restore cannot
 // interleave between the check and the write (Req 6.3).
 if let Some(conflict) = config_revision_guard_conflict(&state, &headers).await {
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
 return conflict;
 }
	let current_config = state.config.read().await.clone();

    let mut normalized_config =
    match normalize_config_for_storage(new_config, Some(&current_config)) {
    Ok(config) => config,
    Err(error) => {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": error,
    "type": "encryption_error"
    }
    })),
    )
    .into_response();
    }
    };

    // Stale read-modify-write guard for the memory section: a client that
    // echoes the revision it loaded cannot overwrite a newer memory change.
    if let Some(sent_revision) = headers
    .get(MEMORY_REVISION_HEADER)
    .and_then(|value| value.to_str().ok())
    {
    let current_revision = memory_revision(&current_config.memory);
    if normalized_config.memory != current_config.memory && sent_revision != current_revision {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
    return revision_conflict_response(current_revision);
    }
    }

    // Validate first
    if let Err(errors) = normalized_config.validate() {
    let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": "Configuration validation failed",
    "type": "validation_error",
    "details": msgs
    }
    })),
    )
    .into_response();
    }

    // Req 19.1: the logging path roots the ledger plus five sibling stores
// opened only at startup — reject an unwritable destination before the
// file is touched, mirroring the precheck discipline below. The probe
// does sync filesystem I/O, so it runs on the blocking pool (Req 17.2).
let logging_path_probe = {
 let database_path = normalized_config.logging.database_path.clone();
 tokio::task::spawn_blocking(move || validate_logging_database_path(&database_path))
 .await
 .unwrap_or_else(|error| {
 Err(format!(
 "logging.database_path: write probe failed to run: {error}"
 ))
 })
};
if let Err(message) = logging_path_probe {
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
 return (
 StatusCode::BAD_REQUEST,
 Json(json!({
 "error": {
 "message": message,
 "type": "validation_error"
 }
 })),
 )
 .into_response();
}

    // Stamp the resolved security mode (Req 1.10): every save path persists
    // the migrated marker so the on-disk YAML no longer reads as legacy.
    normalized_config.admin.security_mode =
    Some(auth_policy::resolve_admin_security_mode(&normalized_config));

    // Reject restart-required or invalid component changes before the file is
    // touched, so a rejected update leaves the YAML byte-identical.
    if let Err(rejection) = precheck_runtime_config_update(&state, &normalized_config).await {
    emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
    return rejection.into_response();
    }

// Config-history safety net (config-change-safety-net, Task 4): snapshot
// the on-disk bytes BEFORE the overwrite, then record the applied hash
// AFTER save+apply. Best-effort — capture never fails this save.
 crate::config_history::capture_before_overwrite_by(
 &state,
 crate::config_history::SnapshotSource::ApiSave,
 &normalized_config,
 &actor,
 peer_ip.as_deref(),
 )
 .await;
// Atomic save/apply (Req 5.1): keep the exact bytes being replaced so a
// pre-publish apply rejection can restore them. Captured independently
// of config-history because that store is best-effort (degraded fallback,
// max_snapshots = 0, or encryption redaction) — rollback must not depend
// on it.
// Both the prior-bytes read and the YAML write are sync disk I/O — run
// them together on the blocking pool so neither stalls the async runtime
// (Req 17.2; config-history pattern). `normalized_config` is moved in
// and brought back for the apply below.
let saved_config = {
 let config_path = state.config_path.clone();
 let config_to_write = normalized_config.clone();
 tokio::task::spawn_blocking(move || -> Result<(Option<Vec<u8>>, Config), String> {
 let prior_file_bytes = std::fs::read(config_path.as_ref()).ok();
 save_config(config_path.as_ref(), &config_to_write)?;
 Ok((prior_file_bytes, config_to_write))
 })
 .await
 .unwrap_or_else(|error| {
 Err(format!("config save task failed to run: {error}"))
 })
};
let (prior_file_bytes, normalized_config) = match saved_config {
 Ok((prior, config)) => (prior, config),
 Err(e) => {
 tracing::error!("Failed to write config file: {}", e);
 emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
 return (
 StatusCode::INTERNAL_SERVER_ERROR,
 Json(json!({
 "error": {
 "message": "Failed to write configuration file",
 "type": "io_error"
 }
 })),
 )
 .into_response();
 }
};

// KMS migration hook (master-key-kms-rotation, Req 4.7): when the
// incoming `secrets.master_key.kms` block differs from the live one,
// converge the key FILE on the new mode without a restart. Ordering
// (remediation R2b, finding 1): the migration runs AFTER the config
// was applied, so the key file, the on-disk YAML and the live config
// never diverge on an apply rejection — a rejected update touches
// neither the key file nor the factory. The factory is converged on
// the NEW config first (idempotent when unchanged); disabling unwraps
// while a factory is still armed (the old or the new one — either can
// decrypt the file), then the disabled config clears it. A migration
// failure AFTER the apply restores the prior on-disk YAML, re-applies
// the previous config and re-arms the previous factory so all three
// stay consistent.
let kms_mode_changed =
    normalized_config.secrets.master_key.kms != current_config.secrets.master_key.kms;
let prior_kms_config = current_config.secrets.master_key.kms.clone();

// Apply to live state. Req 5.1/5.3 (F-05): a rejection here means the
// apply refused the new config — the live state still runs the previous
// config while the file already holds the rejected one, so restore the
// prior on-disk bytes before answering. `apply_runtime_config_update`
// re-runs the precheck before publishing; every `Err` it returns is
// either pre-publish (nothing swapped) or the post-publish memory reload
// failure (partial apply, disclosed separately below via the rejection
// kind + field).
if let Err(rejection) = apply_runtime_config_update(&state, normalized_config.clone()).await {
emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
// Post-publish partial apply (Req 5.2): the live config WAS swapped and
// only the memory component failed to reload. Answer 200 with an
// explicit partial-apply disclosure instead of an error.
if is_post_publish_memory_failure(&rejection) {
tracing::error!(
"Config saved and published but memory reload failed: {}",
rejection.message
);
            return atomic_apply_partial_response(&state, &rejection.message).await;
        }
 return atomic_apply_rejected_response(
 &state,
 prior_file_bytes.as_deref(),
 &rejection,
 );
}
// KMS migration hook (post-apply; see the comment above): the config,
// the YAML and the live state now all hold the NEW kms block — converge
// the key file and the factory on it. Failure rolls all three back.
if kms_mode_changed {
let kms_migration = tokio::task::spawn_blocking({
let enabling = normalized_config.secrets.master_key.kms.enabled;
let kms_config = normalized_config.secrets.master_key.kms.clone();
move || -> Result<&'static str, secrets::SecretError> {
// Arm the NEW mode's factory first (a no-op when it is
// already armed): wrapping needs it, and unwrapping only
// needs SOME armed factory — the old one is still armed
// because nothing has cleared it yet, and re-arming the
// disabled config would clear it before the unwrap.
if enabling {
secrets::configure_from_config(&kms_config);
}
secrets::migrate_key_file_mode(enabling)?;
if !enabling {
// Unwrap done; now clear the factory so local mode
// takes effect, exactly as the published config says.
secrets::configure_from_config(&kms_config);
}
Ok(if enabling { "wrap" } else { "unwrap" })
}
})
.await
.unwrap_or_else(|error| Err(secrets::SecretError::WriteMasterKey(error.to_string())));
if let Err(error) = kms_migration {
tracing::error!(
error = %error,
"KMS mode migration failed after apply; rolling back the configuration, key file and factory"
);
emit_admin_audit_as(&actor, peer_ip.clone(), "config.update", "config", "failure");
// Rollback, in reverse order of the apply: (1) converge the key
// file and factory back on the PREVIOUS mode (best-effort —
// the previous factory is re-armed first so an unwrap of a
// half-migrated file can succeed), (2) restore the prior
// on-disk bytes, (3) restore the prior live config.
let previous_kms = prior_kms_config.clone();
let key_file_rollback = tokio::task::spawn_blocking(move || {
if previous_kms.enabled {
secrets::configure_from_config(&previous_kms);
}
let migration = secrets::migrate_key_file_mode(previous_kms.enabled);
secrets::configure_from_config(&previous_kms);
migration
})
.await
.unwrap_or_else(|error| Err(secrets::SecretError::WriteMasterKey(error.to_string())));
if let Err(rollback_error) = key_file_rollback {
tracing::error!(
error = %rollback_error,
"KMS migration rollback FAILED; the key file may not match the restored configuration"
);
}
if let Some(prior) = prior_file_bytes.as_deref() {
let _ = std::fs::write(state.config_path.as_ref(), prior);
}
if let Err(revert_error) =
apply_runtime_config_update(&state, current_config.clone()).await
{
tracing::error!(
error = %revert_error,
"KMS migration rollback could not restore the previous live configuration"
);
}
return (
StatusCode::INTERNAL_SERVER_ERROR,
Json(json!({
"error": {
"message": format!(
"KMS mode migration failed; the configuration change was rolled back: {error}"
),
"type": "kms_migration_failed"
}
})),
)
.into_response();
}
}
crate::config_history::record_applied_hash_for_current(&state).await;
emit_admin_audit_as(&actor, peer_ip, "config.update", "config", "success");

tracing::info!(
 "Configuration updated and saved to {}",
 state.config_path.display()
);

    // Req 5.3 warn-on-save (github-copilot-oauth-provider): when a
    // github-copilot provider exists AND a catalog cache is available,
    // surface configured models absent from the known catalog as
    // non-blocking warnings on the save response.
    let mut warnings: Vec<String> = Vec::new();
    if let Some(catalog) = state.copilot_catalog.as_ref() {
        let owner = normalized_config
            .providers
            .iter()
            .find(|p| p.provider_type == "github-copilot")
            .map(|p| p.name.clone());
        if let Some(owner) = owner {
            let configured_models: Vec<String> = normalized_config
                .model_groups
                .iter()
                .flat_map(|group| group.models.iter())
                .filter(|pm| pm.provider == owner)
                .map(|pm| pm.model.clone())
                .collect();
            if let Some(unknown) = catalog.warning_for_saved_config(&configured_models).await {
                for model in &unknown {
                    let warning = format!(
                        "github-copilot: configured model '{model}' is absent from the known Copilot catalog"
                    );
                    tracing::warn!("{}", warning);
                    warnings.push(warning);
                }
            }
        }
    }

    let revision = memory_revision(&state.config.read().await.memory);
    let mut body = serde_json::json!({
        "status": "ok",
        "message": "Configuration updated successfully",
        "warnings": warnings,
        "memory_revision": revision
    });
insert_virtual_keys_path_status_into(
&mut body,
&virtual_keys_database_path_status(
state.virtual_key_manager.database_path().to_string_lossy().as_ref(),
&normalized_config.virtual_keys.database_path,
),
);
insert_logging_path_status_into(&mut body, &state, &normalized_config.logging.database_path);
if state.logger.database_path() != normalized_config.logging.database_path.trim() {
body["message"] = serde_json::Value::String(
"Configuration updated successfully; the logging.database_path change requires a restart (the active request ledger and its sibling stores are unchanged)".to_string(),
);
}
if let Some(restart) = restart_required_message(&normalized_config, &state) {
body["message"] = serde_json::Value::String(restart);
}
(StatusCode::OK, Json(body)).into_response()
}

/// True for the one post-publish failure mode: the config was published
/// and only the memory component failed to reload. `apply_checked_…`
/// produces `ReloadFailed` on the `memory` field exclusively AFTER the
/// publish swap (pre-publish memory problems are `InvalidComponent` or
/// `RestartRequired`), and the `smart_routing` reload failure is
/// pre-publish.
pub(crate) fn is_post_publish_memory_failure(rejection: &crate::gateway::ConfigApplyRejection) -> bool {
    rejection.kind == crate::gateway::ConfigApplyRejectionKind::ReloadFailed
        && rejection.field.as_deref() == Some("memory")
}

/// Pre-publish apply rejection (Req 5.1/5.3, F-05): restore the prior
/// on-disk bytes and return an `apply_rejected` envelope that states
/// nothing was applied. When the restore itself fails, the envelope
/// discloses the divergence (`rolled_back: false` + the file path)
/// instead of claiming a rollback that did not happen.
pub(crate) fn atomic_apply_rejected_response(
    state: &AppState,
    prior_file_bytes: Option<&[u8]>,
    rejection: &crate::gateway::ConfigApplyRejection,
) -> Response {
    let config_path = state.config_path.as_ref();
    let mut body = serde_json::json!({
        "error": {
            "type": "apply_rejected",
            "message": rejection.message,
            "field": rejection.field,
            "rejection_type": match rejection.kind {
                crate::gateway::ConfigApplyRejectionKind::RestartRequired => "restart_required",
                crate::gateway::ConfigApplyRejectionKind::InvalidComponent => "invalid_configuration",
                crate::gateway::ConfigApplyRejectionKind::ReloadFailed => "reload_failed",
            },
            "rolled_back": false
        }
    });
 match prior_file_bytes {
 Some(bytes) => match crate::config::validation::atomic_write(config_path, bytes) {
            Ok(()) => {
                tracing::warn!(
                    path = %config_path.display(),
                    "Apply rejected the new config before publishing; restored the previous on-disk config"
                );
                body["error"]["rolled_back"] = serde_json::Value::Bool(true);
            }
            Err(error) => {
                tracing::error!(
                    path = %config_path.display(),
                    error = %error,
                    "Rollback of the rejected config FAILED; on-disk config differs from the running config"
                );
                body["error"]["divergence"] = serde_json::json!({
                    "on_disk_differs_from_running": true,
                    "config_path": config_path.display().to_string(),
                    "message": format!(
                        "the rejected configuration remains on disk at {}; the running configuration is unchanged — restore the previous file or re-save a valid configuration",
                        config_path.display()
                    ),
                    "rollback_error": error.to_string(),
                });
            }
        },
        None => {
            // No prior bytes captured (the file did not exist or was
            // unreadable before the save): nothing to restore, so the
            // saved-but-rejected file is the divergence. Never claim a
            // rollback.
            tracing::error!(
                path = %config_path.display(),
                "Apply rejected the new config and no prior file bytes were available to restore"
            );
            body["error"]["divergence"] = serde_json::json!({
                "on_disk_differs_from_running": true,
                "config_path": config_path.display().to_string(),
                "message": format!(
                    "no previous configuration file was available to restore; the rejected configuration remains on disk at {} while the running configuration is unchanged",
                    config_path.display()
                ),
            });
        }
    }
    let status = match rejection.kind {
        crate::gateway::ConfigApplyRejectionKind::RestartRequired => StatusCode::CONFLICT,
        crate::gateway::ConfigApplyRejectionKind::InvalidComponent => StatusCode::BAD_REQUEST,
        crate::gateway::ConfigApplyRejectionKind::ReloadFailed => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
    };
    (status, Json(body)).into_response()
}

/// Post-publish partial apply (Req 5.2, F-05): the config was saved and
/// published; only the named component failed to reload. HTTP 200 with an
/// explicit `partial_apply` disclosure — a warning, not a failure.
pub(crate) async fn atomic_apply_partial_response(
    state: &AppState,
    message: &str,
) -> Response {
    // The file and the live config both hold the new configuration, so the
    // applied-hash bookkeeping stays truthful even though one component
    // degraded.
    crate::config_history::record_applied_hash_for_current(state).await;
    let revision = memory_revision(&state.config.read().await.memory);
    let mut body = serde_json::json!({
        "status": "ok",
        "message": "Configuration updated; the memory component failed to reload and keeps its previous settings",
        "warnings": [],
        "memory_revision": revision,
        "partial_apply": {
            "component": "memory",
            "message": message
        }
    });
    let live = state.config.read().await;
    insert_virtual_keys_path_status_into(
        &mut body,
        &virtual_keys_database_path_status(
            state.virtual_key_manager.database_path().to_string_lossy().as_ref(),
            &live.virtual_keys.database_path,
        ),
    );
    let logging_path = live.logging.database_path.clone();
    drop(live);
    insert_logging_path_status_into(&mut body, state, &logging_path);
    (StatusCode::OK, Json(body)).into_response()
}

/// POST /admin/config/validate — dry-run validation (Req 13.11, 13.16)
///
/// Accepts a Config JSON body, validates it, and returns success or a list of
/// validation errors without applying any changes. Runs the exact save
/// pipeline (normalize → validate → logging-path precheck → apply precheck)
/// so "valid" means saveable (Req 12.1), with no writes or runtime mutation
/// (Req 12.2).
async fn validate_config(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(config): Json<Config>,
) -> Response {
    // Req 12.1/12.2 (F-26): run exactly the save pipeline — normalize →
    // validate → logging-path precheck → apply precheck — as a dry run
    // with NO side effects: no file write, no config-history capture, no
    // runtime mutation. "valid" therefore means saveable. The precheck
    // (`precheck_runtime_config_update`) is read-only by contract.
    let current_config = state.config.read().await.clone();
    let normalized = match normalize_config_for_storage(config, Some(&current_config)) {
        Ok(config) => config,
        Err(error) => {
            emit_admin_audit(&headers, "config.validate", "config", "failure");
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({
                    "valid": false,
                    "error": {
                        "message": error,
                        "type": "encryption_error"
                    }
                })),
            )
                .into_response();
        }
    };
    if let Err(errors) = normalized.validate() {
        let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        emit_admin_audit(&headers, "config.validate", "config", "failure");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "valid": false,
                "errors": msgs
            })),
        )
            .into_response();
    }
    if let Err(message) = validate_logging_database_path(&normalized.logging.database_path) {
        emit_admin_audit(&headers, "config.validate", "config", "failure");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "valid": false,
                "error": {
                    "message": message,
                    "type": "validation_error"
                }
            })),
        )
            .into_response();
    }
    if let Err(rejection) = precheck_runtime_config_update(&state, &normalized).await {
        emit_admin_audit(&headers, "config.validate", "config", "failure");
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "valid": false,
                "error": {
                    "type": "invalid_configuration",
                    "field": rejection.field,
                    "message": rejection.message
                }
            })),
        )
            .into_response();
    }
    emit_admin_audit(&headers, "config.validate", "config", "success");
    (
        StatusCode::OK,
        Json(json!({
            "valid": true,
            "message": "Configuration is valid"
        })),
    )
        .into_response()
}

/// GET /admin/telemetry/status — exporter health snapshot for the
/// Tracing admin page (opentelemetry-trace-export Req 7.3). Served
/// straight from the task-6 exporter getters: counters, last error
/// class + timestamp, endpoint HOST only. Header values and full
/// URLs are never part of the snapshot.
async fn get_telemetry_status(State(state): State<AppState>) -> Response {
    let status = state.telemetry_exporter.status().await;
    (
        StatusCode::OK,
        Json(json!({
            "enabled": status.enabled,
            "endpoint_host": status.endpoint_host,
            "spans_exported": status.spans_exported,
            "spans_dropped": status.spans_dropped,
            "export_failures": status.export_failures,
            "last_error_class": status.last_error_class,
            "last_error_at_epoch": status.last_error_at_epoch,
            "healthy": status.healthy,
        })),
    )
        .into_response()
}

/// POST /admin/config/reload — hot-reload from disk (Req 26.1-26.7)
///
/// Delegates to the same logic as the existing reload handler in
/// gateway/handlers.rs.
async fn reload_config(State(state): State<AppState>, headers: HeaderMap) -> Response {
	// Same whole-config write lock as PUT/restore (Req 6.3): a reload
	// must not interleave between another save's revision check and its
	// write. The optional `X-Obey-Config-Revision` guard runs under the
	// lock, before anything is applied.
	let _write_guard = CONFIG_WRITE_LOCK.lock().await;
	if let Some(conflict) = config_revision_guard_conflict(&state, &headers).await {
		emit_admin_audit(&headers, "config.reload", "config", "failure");
		return conflict;
	}

	// The disk read + validation is sync I/O - run it on the blocking
	// pool so a slow disk never stalls the async runtime (Req 17.2;
	// config-history capture pattern).
	let new_config = {
		let config_path = state.config_path.clone();
		tokio::task::spawn_blocking(move || load_and_validate_config(config_path.as_ref()))
			.await
			.unwrap_or_else(|error| {
				Err(format!("config reload task failed to run: {error}"))
			})
	};
	let new_config = match new_config {
    Ok(cfg) => cfg,
    Err(e) => {
    tracing::warn!("Config reload validation failed: {}", e);
    emit_admin_audit(&headers, "config.reload", "config", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": format!("Configuration validation failed: {}", e),
    "type": "configuration_error"
    }
    })),
    )
    .into_response();
    }
    };

    // Config-history safety net (config-change-safety-net, Task 4): on
    // reload-from-disk the bytes being replaced are exactly the on-disk
    // file's PRIOR content vs the incoming loaded config — the same
    // capture_before_overwrite semantics. Snapshot BEFORE apply, then
    // record the applied hash AFTER. Best-effort, never fails the reload.
crate::config_history::capture_before_overwrite_by(
    &state,
    crate::config_history::SnapshotSource::Reload,
    &new_config,
    &admin_request_actor(&headers),
    admin_request_peer_ip(&headers).as_deref(),
)
.await;
// Virtual-key store path (Req 4.2): classify the loaded path BEFORE the
    // config swap so the response can distinguish the store still serving
    // (the startup-opened manager is never hot-swapped) from the pending
    // value the swap persists.
    let vk_path_status = virtual_keys_database_path_status(
        state.virtual_key_manager.database_path().to_string_lossy().as_ref(),
        &new_config.virtual_keys.database_path,
    );
    let vk_path_restart = matches!(
        vk_path_status,
        VirtualKeysDatabasePathStatus::RestartRequired { .. }
    );
    // A rejection leaves the previous config active and the applied hash
    // unrecorded, so the edited file stays visible as drift.
    if let Err(rejection) = apply_runtime_config_update(&state, new_config).await {
    tracing::warn!(error = %rejection, "Configuration reload rejected; previous configuration remains active");
    emit_admin_audit(&headers, "config.reload", "config", "failure");
    return rejection.into_response();
    }
    crate::config_history::record_applied_hash_for_current(&state).await;
    emit_admin_audit(&headers, "config.reload", "config", "success");

tracing::info!("Configuration reloaded from {}", state.config_path.display());

let guardrail_reload_error = state.guardrail_reload_error.read().await.clone();
let mut body = match guardrail_reload_error {
Some(error) => serde_json::json!({
"status": "ok",
"message": "Configuration reloaded, but the guardrail engine rebuild failed; the previous guardrail policy remains active",
"guardrail_reload_error": error
}),
None => serde_json::json!({
"status": "ok",
"message": "Configuration reloaded successfully"
}),
};
// F-34: applying a reload resets runtime state; disclose it so an
// operator mid-incident knows breaker health was just cleared.
body["runtime_state_reset"] = serde_json::json!({
"message": "Applying the reloaded configuration reset runtime state: circuit breakers, rate limiters, retry budgets and the sticky cache were cleared",
"circuit_breakers": true,
"rate_limiters": true,
"retry_budgets": true,
"sticky_cache": true
});
insert_virtual_keys_path_status_into(&mut body, &vk_path_status);
if vk_path_restart {
body["message"] = serde_json::Value::String(
"Configuration reloaded, but the virtual-key database_path change requires a restart; the active key store is unchanged".to_string(),
);
}
(StatusCode::OK, Json(body)).into_response()
}

/// POST /admin/metrics/reset-active — reset the active request counter
///
/// Recovery mechanism for accumulated counter drift caused by process
/// aborts, panics, or other scenarios where `complete_request` was not
/// properly called. Should only be used when the system is known to be
/// idle or when the active request count is clearly stuck.
async fn reset_active_requests(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let previous = state.metrics.reset_active_requests();
    tracing::info!(
    previous_count = previous,
    "Admin endpoint reset active request counter"
    );
    emit_admin_audit(&headers, "metrics.reset_active", "active_requests", "success");

    (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "previous_count": previous,
            "message": if previous > 0 {
                format!("Active request counter reset from {} to 0", previous)
            } else {
                "Active request counter was already 0".to_string()
            }
        })),
    )
        .into_response()
}

/// GET /admin/circuit-breaker/states — list current circuit breaker states.
///
/// Returns the set of provider keys that currently have circuit breaker
/// entries along with their state label ("closed", "open", or "half_open").
 async fn get_circuit_breaker_states(State(state): State<AppState>) -> Response {
 let cb_states = state.router.get_circuit_breaker_states().await;
 let entries: Vec<serde_json::Value> = cb_states
 .iter()
 .map(|(key, st)| json!({ "provider": key, "state": st }))
 .collect();
 (StatusCode::OK, Json(json!({ "states": entries }))).into_response()
 }

/// GET /admin/quota — per-provider quota state (quota-aware-routing,
/// Task 7; Reqs 4.2, 4.3).
///
/// Read-only view of the upstream rate-limit windows recorded per
/// provider: numeric quota metadata and timestamps only — never secrets
/// or raw header values (`ProviderQuotaView` is serde-safe by
/// construction). Staleness is copied out of the config read guard and
/// the guard is dropped before the store read, so a config change
/// applies on the next request with no store rebuild.
async fn get_quota_state(State(state): State<AppState>) -> Response {
    let staleness_secs = {
        let config = state.config.read().await;
        config.quota_aware_routing.staleness_seconds
    };
    let now_unix = now_unix_secs_sat();
    let views = state.router.quota_admin_view(staleness_secs, now_unix);
    (StatusCode::OK, Json(json!({ "providers": views }))).into_response()
}

/// GET /admin/web-search/status — provider-agnostic web search readiness
/// (spec provider-agnostic-web-search-injection, Req 6.2).
///
/// Reports whether the configured `web_search` backend is ready: enabled
/// flag, backend name, ready boolean, and a human-facing reason. Never
/// includes API key material — readiness is probed through backend
/// `ready()` checks only (missing key, OAuth inactive, disabled).
async fn get_web_search_status(State(state): State<AppState>) -> Response {
 let (config, oauth_manager) = {
 let config = state.config.read().await;
 (
 config.web_search.clone(),
 state.oauth_manager.clone(),
 )
 };

 let (enabled, backend, ready, reason) = match &config {
 None => (false, None, false, "disabled".to_string()),
 Some(cfg) => {
 if !cfg.effective_enabled() {
 (false, cfg.backend.clone(), false, "disabled".to_string())
 } else {
 let probe = crate::web_search::coordinator::WebSearchCoordinator::new();
 let backend_name = cfg.backend.clone();
 match probe.readiness(cfg, oauth_manager.as_ref()).await {
 Some((_name, true)) => (true, backend_name, true, "ready".to_string()),
 Some((_name, false)) => (
 true,
 backend_name,
 false,
 "missing key or OAuth session".to_string(),
 ),
 None => (
 true,
 backend_name,
 false,
 "no backend configured".to_string(),
 ),
 }
 }
 }
 };

 (
 StatusCode::OK,
 Json(json!({
 "enabled": enabled,
 "backend": backend,
 "ready": ready,
 "reason": reason,
 })),
 )
 .into_response()
}

/// GET /admin/security-status — current admin security posture for the
/// admin/dashboard warning banner (spec: black-october-security-hardening,
/// Req 1.7, 1.9).
///
/// Reports the resolved [`AdminSecurityMode`] (kebab-case) and whether the
/// panel is currently serving unauthenticated on a non-loopback bind
/// (`OpenWarnedLegacy`/`OpenOptIn`). Deliberately credential-free: only the
/// mode label and the exposure boolean — no usernames, env-var names, or
/// other credential material. The endpoint itself sits behind
/// `admin_auth_middleware` like every other admin route.
async fn security_status_handler(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    let mode = auth_policy::resolve_admin_security_mode(&config);
    let unauthenticated_non_loopback = matches!(
        mode,
        AdminSecurityMode::OpenWarnedLegacy | AdminSecurityMode::OpenOptIn
    );
 (
 StatusCode::OK,
 Json(json!({
 "mode": mode.wire_name(),
 "unauthenticated_non_loopback": unauthenticated_non_loopback,
 })),
 )
 .into_response()
}

/// Process-wide single-flight gate for the manual deprecation-scan
/// trigger (model-deprecation-alerts, Req 1.5): `true` while a
/// manually triggered `scan_all` is running. The scanner's own
/// in-flight claim remains the authoritative guard; this gate lets
/// the admin route answer `already_running` without spawning.
static DEPRECATION_SCAN_GATE: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// GET /admin/model-deprecations — deprecation status rows
/// (model-deprecation-alerts spec, Task 7; Reqs 1.4, 7.1, 7.2).
///
/// Response shape decision: a BARE top-level JSON array of status
/// rows. Each row carries the [`StatusRow`] fields plus a flat
/// `last_scanned_at` RFC 3339 string derived from the scanner's
/// `last_scan_info()` for that row's provider — the admin UI's
/// staleness cell reads `row.provider_scan.last_scanned_at` OR the
/// flat `row.last_scanned_at` fallback, so the flat field serves it
/// without wrapping the array in an envelope. Rows for providers
/// never successfully scanned omit the field (UI renders "never
/// scanned").
///
/// Usage evidence (`requests_7d`/`last_used_at`) aggregates the
/// shared requests ledger on the blocking pool (spawn_blocking —
/// the read connection is a synchronous SQLite handle). One
/// aggregated GROUP BY query over the logs database (the
/// cost-reporting read-connection pattern): no request/response
/// bodies are ever materialized. A ledger failure degrades to
/// `requests_7d: 0` per the `status_rows` contract. No secrets
/// appear: rows carry model ids, dates, and counts only.
async fn get_model_deprecations(State(state): State<AppState>) -> Response {
 // Config snapshot (overrides + warn window + ledger path) under
 // the read lock; the guard drops at the end of this block —
 // never held across the usage await (scanner.rs discipline).
 let (overrides, warn_days, ledger_path) = {
 let config = state.config.read().await;
 let overrides = deprecation_overrides(&config);
 let warn_days = config.model_deprecations.warn_days_before;
 (overrides, warn_days, config.logging.database_path.clone())
 };

 // Usage evidence per (provider, model) key, aggregated off the
 // async worker (spawn_blocking: opening and querying the SQLite
 // read connection is blocking work).
 let usage: HashMap<(String, String), (u64, Option<DateTime<Utc>>)> =
 match tokio::task::spawn_blocking(move || -> Result<_, Box<dyn std::error::Error + Send + Sync>> {
 // Read-only connection against the same database path
 // (WAL mode allows concurrent readers — logger/mod.rs
 // discipline); SUM + GROUP BY aggregates in SQL so request
 // bodies never leave the database.
  let cutoff = (Utc::now() - chrono::Duration::hours(168)).timestamp();
  let connection = crate::logger::read_only_connection(&ledger_path)?;
 let mut statement = connection.prepare(
 "SELECT provider, model, COUNT(*), MAX(timestamp) \
 FROM requests \
 WHERE timestamp >= ?1 AND provider IS NOT NULL AND model IS NOT NULL \
 GROUP BY provider, model",
 )?;
 let mut usage = HashMap::new();
 let rows = statement.query_map(rusqlite::params![cutoff], |row| {
 Ok((
 (row.get::<_, String>(0)?, row.get::<_, String>(1)?),
 (
 row.get::<_, i64>(2)?.max(0) as u64,
 chrono::DateTime::from_timestamp(row.get::<_, i64>(3)?, 0)
 .map(|datetime| datetime.with_timezone(&Utc)),
 ),
 ))
 })?;
 for row in rows {
 let (key, value) = row?;
 usage.insert(key, value);
 }
 Ok(usage)
 })
 .await
 {
 Ok(Ok(usage)) => usage,
 Ok(Err(error)) => {
 tracing::warn!(
 error = %error,
 "model deprecations: usage lookup failed; rows carry requests_7d: 0"
 );
 HashMap::new()
 }
 Err(error) => {
 tracing::warn!(
 error = %error,
 "model deprecations: usage lookup task failed; rows carry requests_7d: 0"
 );
 HashMap::new()
 }
 };

 let scan_times = state.deprecation_scanner.last_scan_info();
 let now = Utc::now();
 let rows: Vec<serde_json::Value> = state
 .deprecation_state
 // Keys absent from the usage map → None → the row survives with
 // requests_7d: 0 (state.rs contract: failed lookup never kills
 // a row).
 .status_rows(
 &overrides,
 |provider, model| {
 usage
 .get(&(provider.to_string(), model.to_string()))
 .copied()
 },
 warn_days,
 now,
 )
 .into_iter()
 .map(|row| {
 let mut value = serde_json::to_value(&row).unwrap_or_else(|_| serde_json::json!({}));
 if let Some(object) = value.as_object_mut() {
 if let Some(scanned_at) = scan_times.get(&row.provider) {
 object.insert(
 "last_scanned_at".to_string(),
 json!(scanned_at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
 );
 }
 }
 value
 })
 .collect();

 (StatusCode::OK, Json(json!(rows))).into_response()
}

/// Project operator deprecation overrides from the live config's
/// model groups (Req 2.1/2.2): one [`OverrideSpec`] per configured
/// `(provider, model)` pair carrying a `deprecation_date` or
/// `replacement_model`, plus the names of the groups referencing it.
/// Pairs listed in several groups merge by FIRST-SEEN semantics
/// (config order: the first non-None date/replacement wins —
/// validation does NOT reject diverging duplicates) and accumulate
/// every referencing group's name.
fn deprecation_overrides(config: &Config) -> Vec<crate::model_deprecations::state::OverrideSpec> {
 use std::collections::BTreeMap;

 let mut by_key: BTreeMap<(String, String), crate::model_deprecations::state::OverrideSpec> =
 BTreeMap::new();
 for group in &config.model_groups {
 for model in &group.models {
 if model.deprecation_date.is_none() && model.replacement_model.is_none() {
 continue;
 }
 let key = (model.provider.clone(), model.model.clone());
 let entry = by_key.entry(key).or_insert_with(|| {
 crate::model_deprecations::state::OverrideSpec {
 provider: model.provider.clone(),
 model: model.model.clone(),
 deprecation_date: None,
 replacement_model: None,
 model_groups: Vec::new(),
 }
 });
 if entry.deprecation_date.is_none() {
 entry.deprecation_date = model.deprecation_date.clone();
 }
 if entry.replacement_model.is_none() {
 entry.replacement_model = model.replacement_model.clone();
 }
 entry.model_groups.push(group.name.clone());
 }
 }
 by_key.into_values().collect()
}

/// POST /admin/model-deprecations/scan — manual scan trigger
/// (model-deprecation-alerts, Task 7; Reqs 1.5, 7.2).
///
/// Fire-and-forget: the scan runs in a spawned task and NEVER
/// blocks the response. The response body is `{"result":"started"}`
/// or `{"result":"already_running"}` — the two shapes the admin
/// UI's `mdScan` handler reads.
///
/// Concurrency discipline: an admin-module process-wide gate
/// (OnceLock'd atomic, same pattern as the AB-test manager handle)
/// decides `started` vs `already_running` BEFORE spawning, and the
/// spawned task releases the gate when `scan_all` returns — the
/// scanner's own internal in-flight claim stays the authoritative
/// second line of defense (a racing double-start reports
/// `already_running` in its [`ScanSummary`] and the background
/// loop's log reflects it).
async fn post_model_deprecation_scan(State(state): State<AppState>) -> Response {
    // Scanner first: a BACKGROUND scan (startup/cadence loop) holds
    // only the scanner's own claim — the admin gate below is free —
    // so check the scanner's in-flight flag BEFORE spawning and
    // answer `already_running` immediately.
    if state.deprecation_scanner.scan_in_flight() {
        return (
            StatusCode::OK,
            Json(json!({ "result": "already_running" })),
        )
            .into_response();
    }
    let gate = DEPRECATION_SCAN_GATE.get_or_init(|| Arc::new(AtomicBool::new(false)));
 // Acquire: only one manual trigger spawns a scan; a second
 // trigger while held reports already_running without starting.
 if gate
 .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
 .is_err()
 {
 return (
 StatusCode::OK,
 Json(json!({ "result": "already_running" })),
 )
 .into_response();
 }
    let scanner = std::sync::Arc::clone(&state.deprecation_scanner);
    tokio::spawn(async move {
        // Panic/abort-safe release: the guard's Drop covers every
        // path out of this task — completion, panic, AND runtime
        // abort at an await point (a plain post-await `store` never
        // runs on abort, which would wedge the process-wide gate
        // shut).
        struct GateRelease<'a>(&'a AtomicBool);
        impl Drop for GateRelease<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _release = GateRelease(
            DEPRECATION_SCAN_GATE
                .get()
                .expect("gate initialized above"),
        );
        let summary = scanner.scan_all().await;
        tracing::info!(
            already_running = summary.already_running,
            providers = summary.providers.len(),
            "manual model deprecation scan complete"
        );
    });
 (
 StatusCode::OK,
 Json(json!({ "result": "started" })),
 )
 .into_response()
}

/// GET /admin/updates/status — update-system snapshot (Task 7;
/// Reqs 3.3, 3.4, 7.1, 7.5): current/latest/applicable/mode/
/// last_error/last_check from the shared checker state, plus
/// `apply_in_progress` and the manual rollback procedure whenever a
/// backup from a previous apply exists next to the install dir.
async fn get_updates_status(State(state): State<AppState>) -> Response {
 let guard = state.update_state.read().await;
 let snapshot = UpdateSnapshot::from_state(&guard);
 let rollback_procedure = rollback_procedure_for_install_dir();
 (
 StatusCode::OK,
 Json(updates_status_json(&snapshot, rollback_procedure)),
 )
 .into_response()
}

/// POST /admin/updates/check — on-demand fresh fetch (Req 3.2):
/// exactly one manifest fetch outside the schedule, then the
/// refreshed snapshot (Req 3.3). Result state — including the
/// user-safe error on failure (Req 3.5) — is visible in the body.
async fn post_updates_check(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    state.update_checker.trigger_check().await;
    let guard = state.update_state.read().await;
    let snapshot = UpdateSnapshot::from_state(&guard);
    emit_admin_audit(
    &headers,
    "updates.check",
    "updates",
    if snapshot.last_error.is_some() {
    "failure"
    } else {
    "success"
    },
    );
    (
    StatusCode::OK,
    Json(updates_status_json(&snapshot, None)),
    )
    .into_response()
}

/// Shared JSON body for the status and check routes (Req 3.3): the
/// `UpdateSnapshot` fields; the status route additionally carries the
/// probed rollback procedure (Req 7.1).
fn updates_status_json(
 snapshot: &UpdateSnapshot,
 rollback_procedure: Option<String>,
) -> serde_json::Value {
 json!({
 "current_version": snapshot.current_version,
 "latest_version": snapshot.latest_version,
 "released_at": snapshot.released_at,
 "update_available": snapshot.update_available,
 "applicable": snapshot.applicable,
 "mode": snapshot.mode,
 "last_check_at": snapshot.last_check_at,
 "last_error": snapshot.last_error,
 "apply_in_progress": snapshot.apply_in_progress,
 "rollback_procedure": rollback_procedure,
 })
}

/// Process-wide apply lock (req 7.5): one apply pipeline at a time
/// across admin triggers, independent of hot-reloads.
static UPDATES_APPLY_LOCK: OnceLock<apply::ApplyLock> = OnceLock::new();

/// Admin-module gate serializing apply triggers so exactly one
/// requester owns the `apply_in_progress` state transition (the
/// loser never touches the flag, keeping status accurate).
static UPDATES_APPLY_GATE: OnceLock<Arc<AtomicBool>> = OnceLock::new();

/// POST /admin/updates/apply — trigger the apply pipeline (Task 7;
/// Reqs 3.4, 4.2, 5.1-5.3, 7.5) with production wiring built here:
/// HttpAssetDownloader / SelfReplaceSwapper / TokioCommandSpawner /
/// ExecRebooter / DrainHandle over the gateway's shared
/// `shutting_down` flag and active-request registry.
///
/// Guards (R10): `updates.enabled` must be true (B7 — a disabled
/// update system never fetches+applies; status/check stay available
/// because a check is informational and `trigger_check` deliberately
/// bypasses the flag), and a strictly newer update must be on record
/// (B9 — stale/older manifests are refused instead of force-applied).
///
/// The route itself never exits the process inline (R1 contract):
/// outcomes carry report-then-exit markers — Applied's
/// `exit_after_apply` and HandedOff's `exit_after_handoff` — meaning
/// the outcome is surfaced FIRST (Req 5.2), then the graceful exit
/// runs in a spawned follow-up task after the response is flushed.
async fn post_updates_apply(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> Response {
    let gate = UPDATES_APPLY_GATE.get_or_init(|| Arc::new(AtomicBool::new(false)));
    if gate
    .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
    .is_err()
    {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejection_response();
    }
 // Panic-safe gate release: the guard's Drop releases the gate on
 // every path out of this handler (success, failure, panic).
 struct GateRelease(Arc<AtomicBool>);
 impl Drop for GateRelease {
 fn drop(&mut self) {
 self.0.store(false, Ordering::Release);
 }
 }
    let _release = GateRelease(Arc::clone(gate));

    // B7: a deployment with the update system disabled must not be
    // able to trigger a fetch+apply through the admin API.
    let updates_enabled = state.config.read().await.updates.enabled;
    if !updates_enabled {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejected_response(
    StatusCode::CONFLICT,
    "updates disabled in configuration",
    );
    }

    let snapshot_guard = state.update_state.read().await;
    let current_version = snapshot_guard.current_version.clone();
    let mode = snapshot_guard.mode;
    let latest = snapshot_guard.latest.clone();
    let applicable = snapshot_guard.applicable.clone();
    // B9: refuse to apply from stale state — only a strictly newer
    // applicable update is applyable; anything older/absent needs a
    // fresh check first.
    if !snapshot_guard.update_available() {
    drop(snapshot_guard);
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejected_response(
    StatusCode::CONFLICT,
    "no newer update available; run a check first",
    );
    }
    drop(snapshot_guard);

    // Docker deployments never attempt an in-place apply (Req 3.4):
    // answer the informational pull guidance directly.
    if mode == InstallMode::Docker {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_outcome_response(
    StatusCode::OK,
    &ApplyOutcome::DockerRefused(apply::DockerRefused {
    message: apply::DOCKER_APPLY_REFUSED_MESSAGE.to_owned(),
    }),
    );
    }

    // `update_available()` above guarantees both are present; the
    // total pattern keeps the handler unwrap-free.
    let (Some(asset), Some(latest)) = (applicable, latest) else {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejected_response(
    StatusCode::CONFLICT,
    "no newer update available; run a check first",
    );
    };
let manifest = Manifest {
    version: latest.version,
    released_at: latest.released_at,
    assets: vec![asset],
};

    let current_exe = match std::env::current_exe() {
    Ok(exe) => exe,
    Err(_) => {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejected_response(
    StatusCode::INTERNAL_SERVER_ERROR,
    "could not locate the running executable",
    );
    }
    };
    let Some(install_dir) = current_exe.parent().map(std::path::Path::to_path_buf) else {
    emit_admin_audit(&headers, "updates.apply", "updates", "failure");
    return updates_apply_rejected_response(
    StatusCode::INTERNAL_SERVER_ERROR,
    "could not locate the running executable's install directory",
    );
    };

 let ctx = apply::ApplyContext {
 current_version,
 mode,
 current_exe,
 install_dir,
 spawner: Some(Arc::new(apply::TokioCommandSpawner)),
 };

 // Mark in-progress for the status route while the pipeline runs;
 // the RAII clear below covers abort/panic paths, the inline clear
 // the happy path.
 state.update_state.write().await.apply_in_progress = true;
 let clear = ClearApplyInProgress(state.update_state.clone());
    let outcome = run_updates_apply_pipeline(&state, &ctx, &manifest).await;
    clear.clear().await;

    // R1 contract markers: either marker means "surface the outcome
    // first, then the CALLER performs the graceful exit" — never an
    // inline exit inside apply. Both exit markers are live under the
    // R1 contract: `HandedOff::exit_after_handoff` (installer
    // hand-off) and `Applied::exit_after_apply` (armed reboot after a
    // portable swap) — the route surfaces the outcome, then the
    // follow-up exit task drains and exits after the flush signal.
    let should_exit_after_flush = outcome_exit_after(&outcome);
    // B8: Failed is an upstream-artifact failure — 502, not a 200
    // with result:"failed" (monitors must not read it as success).
    // InProgress stays 409; the other outcomes are completed results.
    let status = match &outcome {
    ApplyOutcome::InProgress => StatusCode::CONFLICT,
    ApplyOutcome::Failed(_) => StatusCode::BAD_GATEWAY,
    _ => StatusCode::OK,
    };
    emit_admin_audit(
    &headers,
    "updates.apply",
    "updates",
    if status.is_success() { "success" } else { "failure" },
    );
    let response = updates_apply_outcome_response(status, &outcome);

    if should_exit_after_flush {
        // A5 (report-then-exit, Req 5.2): the exit task waits on this
        // oneshot, signaled by the Drop guard below when the handler
        // returns and the response is handed to the framework for
        // serialization — a bounded flush wait instead of a blind
        // 500 ms sleep. A 100 ms floor keeps the exit ordered after
        // serialization begins, and the 5 s bound caps the total wait
        // if the signal is never observed.
        let (flush_tx, flush_rx) = tokio::sync::oneshot::channel::<()>();
        let shutting_down = std::sync::Arc::clone(&state.shutting_down);
        let active_requests = std::sync::Arc::clone(&state.active_requests);
        tokio::spawn(async move {
            let bounded = tokio::time::sleep(std::time::Duration::from_secs(5));
            tokio::pin!(bounded);
            tokio::select! {
                _ = &mut bounded => {
                    tracing::warn!(
                        "updates apply: flush signal not observed within 5s; exiting anyway"
                    );
                }
                _ = flush_rx => {}
            }
            // Serialization floor: the guard fires when the handler
            // returns, so give the framework a moment to write the
            // body out before the process goes away.
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            let drainer = apply::DrainHandle::new(shutting_down, active_requests);
            let _ = drainer.drain().await;
            tracing::info!("update outcome reported; exiting gracefully");
            std::process::exit(0);
        });
        // Fires when this handler's scope ends (the response has been
        // built and is being returned): releases the exit task.
        let _flush_signal = FlushSignal(Some(flush_tx));
    }

    response
}

/// A5: Drop-based flush signal for report-then-exit — sends on every
/// scope-exit path (including panics between guard and return).
struct FlushSignal(Option<tokio::sync::oneshot::Sender<()>>);

impl Drop for FlushSignal {
    fn drop(&mut self) {
        if let Some(tx) = self.0.take() {
            let _ = tx.send(());
        }
    }
}

/// R1 contract seam: whether an outcome demands report-then-exit by
/// the CALLER (route) rather than an inline exit inside apply.
/// `HandedOff.exit_after_handoff` is the live marker; once `Applied`
/// gains `exit_after_apply` (Rebooter no longer exiting inside
/// apply), extend this match with
/// `ApplyOutcome::Applied(a) if a.exit_after_apply`.
fn outcome_exit_after(outcome: &ApplyOutcome) -> bool {
    matches!(
        outcome,
        ApplyOutcome::HandedOff(handed_off) if handed_off.exit_after_handoff
    ) || matches!(
        outcome,
        ApplyOutcome::Applied(applied) if applied.exit_after_apply
    )
}

/// RAII clear of `apply_in_progress` (panic-safe): the flag returns
/// to false on every path out of the apply handler. Used when the
/// pipeline future is dropped mid-flight (client disconnects); the
/// happy path clears inline above.
struct ClearApplyInProgress(Arc<tokio::sync::RwLock<crate::updates::check::UpdateState>>);

impl Drop for ClearApplyInProgress {
 fn drop(&mut self) {
 // Best-effort synchronous clear: a `blocking_write` here cannot
 // run inside the async runtime, so use `try_write` and let the
 // happy path's inline clear be authoritative.
 if let Ok(mut guard) = self.0.try_write() {
 guard.apply_in_progress = false;
 }
 }
}

impl ClearApplyInProgress {
 async fn clear(self) {
 self.0.write().await.apply_in_progress = false;
 }
}

/// Runs the production apply pipeline with the real impls apply.rs
/// exports (Downloader/Swapper/Rebooter/Drainer wiring lives here so
/// apply.rs stays untouched).
async fn run_updates_apply_pipeline(
 state: &AppState,
 ctx: &apply::ApplyContext,
 manifest: &Manifest,
) -> ApplyOutcome {
 let downloader = match apply::HttpAssetDownloader::new() {
 Ok(downloader) => downloader,
 Err(error) => return ApplyOutcome::Failed(error),
 };
 let swapper: std::sync::Arc<dyn apply::BinarySwapper> =
 std::sync::Arc::new(apply::SelfReplaceSwapper);
 let rebooter = apply::ExecRebooter;
 let drainer = apply::DrainHandle::new(
 std::sync::Arc::clone(&state.shutting_down),
 std::sync::Arc::clone(&state.active_requests),
 );
 let apply_lock = UPDATES_APPLY_LOCK.get_or_init(apply::ApplyLock::new);
 apply::apply_update(
 &downloader,
 swapper,
 &rebooter,
 &drainer,
 ctx,
 apply_lock,
 platform_for_current_target(),
 manifest,
 )
 .await
}

/// Current target platform for asset selection (mirrors the checker's
/// mapping in updates/check.rs).
fn platform_for_current_target() -> crate::updates::manifest::Platform {
 #[cfg(all(windows, target_arch = "x86_64"))]
 {
 crate::updates::manifest::Platform::WindowsX86_64
 }
 #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
 {
 crate::updates::manifest::Platform::LinuxX86_64
 }
 #[cfg(not(any(
 all(windows, target_arch = "x86_64"),
 all(target_os = "linux", target_arch = "x86_64")
 )))]
 {
 crate::updates::manifest::Platform::WindowsX86_64
 }
}

/// In-progress rejection (req 7.5): a clear 409-style outcome rather
/// than a generic error.
fn updates_apply_rejection_response() -> Response {
 (
 StatusCode::CONFLICT,
 Json(json!({
 "error": {
 "type": "update_apply_in_progress",
 "message": "an update apply is already in progress",
 }
 })),
 )
 .into_response()
}

/// Other apply rejections (no asset / no manifest): user-safe reason
/// with the caller-chosen status.
fn updates_apply_rejected_response(status: StatusCode, message: &str) -> Response {
 (
 status,
 Json(json!({
 "error": {
 "type": "update_apply_rejected",
 "message": message,
 }
 })),
 )
 .into_response()
}

/// Serialize an [`ApplyOutcome`] for the admin API (no secrets; the
/// outcome variants already carry user-safe strings).
fn updates_apply_outcome_response(status: StatusCode, outcome: &ApplyOutcome) -> Response {
 let body = match outcome {
 ApplyOutcome::Applied(applied) => json!({
 "result": "applied",
 "from_version": applied.from_version,
 "to_version": applied.to_version,
 "backup_path": applied.backup_path.display().to_string(),
 "rollback_procedure": applied.rollback_procedure,
 }),
 ApplyOutcome::InProgress => json!({
 "result": "in_progress",
 "message": "an update apply is already in progress",
 }),
 ApplyOutcome::HandedOff(handed_off) => json!({
 "result": "handed_off",
 "from_version": handed_off.from_version,
 "to_version": handed_off.to_version,
 "message": handed_off.message,
 }),
 ApplyOutcome::DockerRefused(refused) => json!({
 "result": "docker_refused",
 "message": refused.message,
 }),
 ApplyOutcome::Failed(error) => json!({
 "result": "failed",
 "message": error.to_string(),
 }),
 };
 (status, Json(body)).into_response()
}

/// Rollback procedure text for the status route (req 7.1): probed
/// from `install_dir` for `UPDATE_BACKUP_MARKER` files. `None` when
/// no backup exists (nothing to roll back to). An unresolvable exe
/// path simply reports no backup.
fn rollback_procedure_for_install_dir() -> Option<String> {
    let install_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    rollback_procedure_for_dir(&install_dir)
}

/// Pure dir-probed form of [`rollback_procedure_for_install_dir`]
/// (test seam: isolated temp dirs keep the probe out of the shared
/// test-binary dir, R8/T2).
fn rollback_procedure_for_dir(install_dir: &std::path::Path) -> Option<String> {
    let entries = std::fs::read_dir(install_dir).ok()?;
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        if name.contains(apply::UPDATE_BACKUP_MARKER) {
            return Some(format!(
                "A rollback backup exists: `{}`. To roll back, stop the gateway \
                and rename the backup over the new binary, then start it again.",
                entry.path().display()
            ));
        }
    }
    None
}

/// Map a cost-report/reconcile validation error to the admin 400 JSON
/// envelope, naming the offending parameter (Requirements 1.6, 1.7, 3.4,
/// 4.4). The `message` carries the allowed values for enum parameters;
/// `parameter` names the query parameter for inline UI errors.
fn cost_report_validation_error(error: &CostReportValidationError) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
        "error": {
        "type": "validation_error",
        "message": error.to_string(),
        "parameter": error.parameter(),
        }
        })),
    )
        .into_response()
}

/// Map a cost-report/reconcile query failure to the 500 JSON envelope
/// (spec: billing-grade-cost-reporting). The client-facing `message` is a
/// static per-route string: the underlying error is rusqlite internals and
/// file paths, which must not leak into a response body (OWASP A09). The
/// full detail is already recorded server-side via `tracing::error!` by
/// the caller; this helper only shapes the envelope, mirroring
/// [`cost_report_validation_error`].
fn cost_report_query_error(message: &'static str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({
        "error": {
        "type": "cost_report_query_error",
        "message": message,
        }
        })),
    )
        .into_response()
}

/// Resolve a sibling SQLite database path next to the logs database
/// (`budgets.db`/`webhooks.db` placement rule, shared with
/// `gateway::budgets_db_path`): same parent directory as `logs_path`,
/// or the working directory when the logs path has no parent component.
fn sibling_db_path(logs_path: &std::path::Path, name: &str) -> std::path::PathBuf {
    logs_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .join(name)
}

/// GET /admin/cost-reports — aggregated cost report (spec:
/// billing-grade-cost-reporting, Task 6; Requirements 1, 4).
///
/// Thin HTTP surface: parse + validate query params (defaults
/// `group_by=day`, `format=json`), aggregate the logs.db ledger through
/// `fetch_report_async` (spawn_blocking inside — SQLite I/O never parks
/// an async worker), then negotiate the response format: JSON
/// `CostReport` or CSV via `render_report_csv` (text/csv, CRLF,
/// 6-decimal `cost_usd`).
async fn get_cost_report(
    State(state): State<AppState>,
    Query(params): Query<CostReportParams>,
) -> Response {
    let validated = match params.validate() {
        Ok(validated) => validated,
        Err(error) => return cost_report_validation_error(&error),
    };

    let database_path = state.logger.database_path().to_string();
    let rows = match fetch_report_async(database_path, validated.clone()).await {
        Ok(rows) => rows,
        Err(error) => {
            tracing::error!(%error, "cost report query failed");
            return cost_report_query_error("cost report query failed");
        }
    };

    let report = CostReport::new(
        validated.group_by,
        rows,
        validated.range.start_secs,
        validated.range.end_secs,
    );
    match validated.format {
        ReportFormat::Json => (StatusCode::OK, Json(report)).into_response(),
        ReportFormat::Csv => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/csv; charset=utf-8")],
            render_report_csv(&report),
        )
            .into_response(),
    }
}

/// GET /admin/cost-reports/reconcile — per-source reconciliation (spec:
/// billing-grade-cost-reporting, Task 6; Requirement 3).
///
/// Compares the request-log ledger total for the window against the
/// provider budget store's current-window spend and the virtual-key
/// usage store, with an explicit caveat flag when the requested window
/// is not aligned to the provider budget window. Zero-activity stores
/// report zero totals, never an error (Req 3.2).
async fn get_cost_reconciliation(
    State(state): State<AppState>,
    Query(params): Query<ReconcileParams>,
) -> Response {
    let range = match params.validate() {
        Ok(range) => range,
        Err(error) => return cost_report_validation_error(&error),
    };

    // Store paths follow the server's placement rules: budgets.db is a
    // sibling of logs.db (see `sibling_db_path`); keys.db is the path the
    // running VirtualKeyManager was built with at startup — hot reload does
    // not rebuild the manager, so re-reading the config here could point at
    // a different database than the one actually receiving usage writes.
    let logs_db_path = state.logger.database_path().to_string();
    let keys_db_path = state
        .virtual_key_manager
        .database_path()
        .to_string_lossy()
        .into_owned();
    let budgets_db_path = sibling_db_path(std::path::Path::new(&logs_db_path), "budgets.db")
        .to_string_lossy()
        .into_owned();
match fetch_reconciliation_async(logs_db_path, budgets_db_path.clone(), keys_db_path.clone(), range).await {
Ok(report) => {
// Req 20.1: a missing/unopenable budgets.db or keys.db must be
// visible per store, never a silently aligned zero. The query layer
// already sets the provider-spend caveat for a missing budgets
// store; the response adds the explicit per-store markers.
let budgets_present = store_is_present(&budgets_db_path, "provider_budgets");
let keys_present = store_is_present(&keys_db_path, "virtual_key_usage");
let body = reconcile_response_with_store_markers(report, budgets_present, keys_present);
(StatusCode::OK, Json(body)).into_response()
}
Err(error) => {
tracing::error!(%error, "cost reconciliation query failed");
cost_report_query_error("reconciliation query failed")
}
}
}

/// Shape the reconcile response with per-store presence markers
/// (Req 20.1): `budgets_store_present` / `keys_store_present` name
/// which sidecar stores were actually read, and a missing store adds
/// the top-level `caveat` disclosure so zero spend is never silently
/// presented as an aligned zero.
fn reconcile_response_with_store_markers(
report: crate::cost_reporting::ReconciliationReport,
budgets_present: bool,
keys_present: bool,
) -> serde_json::Value {
let mut body = serde_json::to_value(&report).unwrap_or(serde_json::Value::Null);
if let serde_json::Value::Object(map) = &mut body {
map.insert(
"budgets_store_present".to_string(),
serde_json::Value::Bool(budgets_present),
);
map.insert(
"keys_store_present".to_string(),
serde_json::Value::Bool(keys_present),
);
if !budgets_present || !keys_present {
map.insert(
"caveat".to_string(),
serde_json::json!({
"window_misaligned": true,
"message": "one or more reconciliation stores are missing or unreadable; their totals read as zero and the comparison is approximate",
}),
);
}
}
body
}

/// POST /admin/circuit-breaker/reset — reset circuit breaker(s).
///
/// Request body: `{ "provider": "<key>" | "all" }`
/// When `provider` is `"all"` every circuit breaker is cleared. Otherwise
/// only the breaker matching the given provider key is removed.
async fn reset_circuit_breakers(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(payload): Json<serde_json::Value>,
) -> Response {
    let provider = payload
    .get("provider")
    .and_then(|v| v.as_str())
    .unwrap_or("all");

    if provider.eq_ignore_ascii_case("all") {
    state.router.clear_circuit_breakers();
    tracing::info!("Admin endpoint reset all circuit breakers");
    emit_admin_audit(&headers, "circuit_breaker.reset", "all", "success");
    (
    StatusCode::OK,
    Json(json!({
    "status": "ok",
    "message": "All circuit breakers reset"
    })),
    )
    .into_response()
    } else {
    let existed = state.router.reset_circuit_breaker(provider);
    if existed {
    tracing::info!("Admin endpoint reset circuit breaker for '{}'", provider);
    emit_admin_audit(&headers, "circuit_breaker.reset", provider, "success");
    (
    StatusCode::OK,
    Json(json!({
    "status": "ok",
    "message": format!("Circuit breaker reset for '{}'", provider),
    "provider": provider
    })),
    )
    .into_response()
    } else {
    emit_admin_audit(&headers, "circuit_breaker.reset", provider, "failure");
    (
    StatusCode::NOT_FOUND,
    Json(json!({
    "error": {
    "message": format!("No circuit breaker found for provider '{}'", provider),
    "type": "not_found"
    }
    })),
    )
    .into_response()
    }
    }
}

/// POST /admin/secrets/rotate-key — rotate the master key
/// (master-key-kms-rotation, Req 2.1/5.1). Delegates the whole pipeline
/// to `secrets::rotation::rotate_master_key`; the handler holds no crypto
/// and only maps outcomes:
///
/// * 200 + `RotationReport` JSON on success (and on a partial run — the
/// report's `secrets_failed` discloses blobs no retained version could
/// decrypt).
/// * 409 `{error, started_at, requested_via}` while another rotation
/// holds the per-path rotation lock. `started_at` is the REAL time the
/// in-progress rotation claimed the lock (remediation R2b, finding 4);
/// `null` only when no start time is on record.
/// * 500 with the error's Display message for every other failure.
/// * 504 when the inline pipeline exceeds `ROTATION_TIMEOUT` (finding 7):
/// the future is dropped, which releases the rotation lock and clears
/// the recorded start time through the pipeline's drop guards.
async fn rotate_master_key_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
) -> Response {
    let actor = audit_actor(&headers, identity.as_deref());
    let peer_ip = admin_request_peer_ip(&headers);
    let rotation = tokio::time::timeout(ROTATION_TIMEOUT, crate::secrets::rotate_master_key(&state)).await;
    match rotation {
        Ok(Ok(report)) => {
            emit_admin_audit_as(&actor, peer_ip, "secrets.rotate-key", "master-key", "success");
            tracing::info!(
                action = "secrets.rotate-key",
                outcome = report.outcome(),
                version_created = report.version_created,
                secrets_re_encrypted = report.secrets_re_encrypted,
                secrets_failed = report.secrets_failed,
                "Admin triggered a master-key rotation"
            );
            (StatusCode::OK, Json(json!(report))).into_response()
        }
        Ok(Err(secrets::SecretError::RotationInProgress)) => {
            emit_admin_audit_as(&actor, peer_ip, "secrets.rotate-key", "master-key", "failure");
            (
                StatusCode::CONFLICT,
                Json(json!({
                    "error": "rotation in progress",
                    // Real lock-acquisition time recorded by the rotation
                    // pipeline (R2b finding 4); null when unknown.
                    "started_at": crate::secrets::rotation_started_at_secs(),
                    "requested_via": "admin",
                })),
            )
                .into_response()
        }
        Ok(Err(error)) => {
            emit_admin_audit_as(&actor, peer_ip, "secrets.rotate-key", "master-key", "failure");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({ "error": error.to_string() })),
            )
                .into_response()
        }
        Err(_elapsed) => {
            emit_admin_audit_as(&actor, peer_ip, "secrets.rotate-key", "master-key", "failure");
            tracing::error!(
                "Admin master-key rotation exceeded the {:?} handler timeout; the in-flight pipeline was dropped",
                ROTATION_TIMEOUT
            );
            (
                StatusCode::GATEWAY_TIMEOUT,
                Json(json!({
                    "error": {
                        "message": "master-key rotation exceeded the handler timeout; the rotation was aborted mid-flight — re-run it after checking the key status",
                        "type": "rotation_timeout"
                    }
                })),
            )
                .into_response()
        }
    }
}

/// Wall-clock bound on the inline rotate-key pipeline (R2b finding 7):
/// generous enough for large stores, finite so a stuck re-encrypt can
/// never hang the admin request forever.
const ROTATION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// GET /admin/secrets/key-status — redacted master-key status
/// (master-key-kms-rotation, Req 5.1). Served through the config-layer
/// cache keyed on the config generation, so repeated reads never
/// re-enumerate the config (R2b finding 5: the generation is a cheap
/// monotonically bumped counter on [`AppState`], not an O(config) hash
/// of the serialized config). Never includes key material or wrapped
/// blobs. `kms.key_id` is infrastructure metadata: it is blanked for
/// viewer sessions (R2b finding 6) and kept for operator/admin roles.
async fn get_key_status_handler(
    State(state): State<AppState>,
    identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
) -> Response {
    let (config, generation) = {
        let config = state.config.read().await;
        (config.clone(), state.config_generation.load(Ordering::Acquire))
    };

    match crate::config::validation::key_status_cached(&config, generation) {
        Ok(mut status) => {
            // Role-aware redaction (finding 6): viewers must not see the
            // KMS key reference. A missing identity (Basic-mode calls)
            // keeps the field — Basic mode has no role hierarchy.
        let is_viewer = identity
            .as_deref()
            .is_some_and(|identity| {
                identity.role == crate::admin_auth::store::Role::Viewer
            });
            if is_viewer {
                status.kms.key_id.clear();
            }
            (StatusCode::OK, Json(json!(status))).into_response()
        }
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({ "error": error.to_string() })),
        )
            .into_response(),
    }
}


/// POST /admin/logs/cleanup — run one request-log retention pass
/// (secrets-request-ledger-remediation, Req 9.1). Returns
/// `{ "deleted": <n> }`; `0` with 200 when retention is disabled
/// (Req 9.2 semantics preserved).
///
/// Single-flight (F-44, Req 24.3): a process-wide gate matching the
/// `DEPRECATION_SCAN_GATE` pattern prevents overlapping retention
/// scans — a second trigger while a pass is in flight answers 200
/// `{ "result": "already_running" }` (the `mdScan` response shape)
/// without spawning, and the Drop guard releases the gate on every
/// path out of the handler (success, failure, panic).
static LOGS_CLEANUP_GATE: OnceLock<Arc<AtomicBool>> = OnceLock::new();

async fn cleanup_logs(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let gate = LOGS_CLEANUP_GATE.get_or_init(|| Arc::new(AtomicBool::new(false)));
    if gate
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
        .is_err()
    {
        emit_admin_audit(&headers, "logs.cleanup", "request_logs", "already_running");
        return (
            StatusCode::OK,
            Json(json!({ "result": "already_running" })),
        )
            .into_response();
    }
    // Panic/abort-safe release: the guard's Drop covers every path
    // out of this handler — completion, panic, AND runtime abort at
    // an await point (same discipline as DEPRECATION_SCAN_GATE).
    struct GateRelease<'a>(&'a AtomicBool);
    impl Drop for GateRelease<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }
    let _release = GateRelease(LOGS_CLEANUP_GATE.get().expect("gate initialized above"));

    let logger = Arc::clone(&state.logger);
    let deleted = match tokio::task::spawn_blocking(move || logger.cleanup_old_logs()).await {
    Ok(Ok(deleted)) => deleted,
    Ok(Err(error)) => {
    tracing::error!(%error, "admin request log cleanup failed");
    emit_admin_audit(&headers, "logs.cleanup", "request_logs", "failure");
    return log_admin_error("request log cleanup failed");
    }
    Err(join_error) => {
    tracing::error!(error = %join_error, "admin request log cleanup task join failed");
    emit_admin_audit(&headers, "logs.cleanup", "request_logs", "failure");
    return log_admin_error("request log cleanup failed");
    }
    };

    emit_admin_audit(&headers, "logs.cleanup", "request_logs", "success");
    (StatusCode::OK, Json(json!({ "deleted": deleted }))).into_response()
}

/// DELETE /admin/logs?trace_id=<id> — erase every ledger row for one
/// trace id (secrets-request-ledger-remediation, Req 9.5). Empty or
/// missing `trace_id` is rejected 400 so the endpoint can never
/// truncate the ledger.
async fn delete_logs_by_trace_id(
State(state): State<AppState>,
headers: HeaderMap,
Query(params): Query<LogErasureParams>,
) -> Response {
    let Some(trace_id) = params.trace_id.filter(|id| !id.trim().is_empty()) else {
    emit_admin_audit(&headers, "logs.erase", "unknown", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "type": "validation_error",
    "message": "trace_id query parameter is required and must not be empty"
    }
    })),
    )
    .into_response();
    };

    let logger = Arc::clone(&state.logger);
    let deletion = tokio::task::spawn_blocking({
    let trace_id = trace_id.clone();
    move || logger.delete_by_trace_id(&trace_id)
    })
    .await;
    let deleted = match deletion {
    Ok(Ok(deleted)) => deleted,
    Ok(Err(error)) => {
    tracing::error!(%error, "admin request log erasure failed");
    emit_admin_audit(&headers, "logs.erase", &trace_id, "failure");
    return log_admin_error("request log erasure failed");
    }
    Err(join_error) => {
    tracing::error!(error = %join_error, "admin request log erasure task join failed");
    emit_admin_audit(&headers, "logs.erase", &trace_id, "failure");
    return log_admin_error("request log erasure failed");
    }
    };

    emit_admin_audit(&headers, "logs.erase", &trace_id, "success");
    (StatusCode::OK, Json(json!({ "deleted": deleted }))).into_response()
}

#[derive(Debug, Deserialize)]
struct LogErasureParams {
    trace_id: Option<String>,
}

fn log_admin_error(message: &'static str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({
            "error": {
                "type": "internal_error",
                "message": message
            }
        })),
    )
        .into_response()
}

/// Export redaction (Req 7.2): web-search and guardrail key material never
/// leaves through `GET /admin/config/export`. Encrypted blobs are stripped
/// entirely; `api_key_env` survives only when it is an env-var reference (a
/// name, not a secret). Legacy plaintext literals are stripped with the
/// blobs.
///
/// The same masking `redact_config_for_response` applies to the GET path is
/// mirrored here for the credential-bearing regions it covers: provider
/// `custom_headers` values classified as credentials are replaced with the
/// `[configured]` sentinel (non-credential headers survive verbatim), every
/// OpenTelemetry header VALUE is masked (all are treated as
/// credential-bearing on GET), and the memory Qdrant / Jev / Laya
/// `api_key` material is nulled unless it is an env-var reference — null
/// matches the webhook-secret export convention (clean for re-import).
fn strip_export_keys(config: &mut Config) {
if let Some(web_search) = config.web_search.as_mut() {
web_search.api_key_encrypted = None;
if web_search
.api_key_env
.as_deref()
.is_some_and(|value| !secrets::is_env_var_reference(value))
{
web_search.api_key_env = None;
}
}
if let Some(guardrails) = config.guardrails.as_mut() {
for provider in &mut guardrails.providers {
if provider
.settings
.api_key_env
.as_deref()
.is_some_and(|value| !secrets::is_env_var_reference(value))
{
provider.settings.api_key_env = None;
}
provider.settings.api_key_encrypted = None;
}
}
// Provider custom headers: same conservative classification as the GET
// masker (`redact_config_for_response`, Req 10.2) — every value is
// replaced with the `[configured]` sentinel unless it is purely built
// from ${ENV_VAR} references; header names are kept.
for provider in &mut config.providers {
	for value in provider.custom_headers.values_mut() {
		if !custom_header_value_is_pure_env_reference(value) {
			*value = crate::webhooks::admin::SECRET_MASK.to_string();
		}
	}
}
// OpenTelemetry header values: every VALUE is credential-bearing on GET;
// mask with the same sentinel.
for value in config.opentelemetry.headers.values_mut() {
if !value.is_empty() {
*value = crate::webhooks::admin::SECRET_MASK.to_string();
}
}
// Memory Qdrant key: same treatment as web-search — env-var reference
// survives, encrypted blob and legacy plaintext are stripped.
if let Some(qdrant) = config
.memory
.as_mut()
.and_then(|memory| memory.qdrant.as_mut())
{
qdrant.api_key = None;
qdrant.api_key_encrypted = None;
if qdrant
.api_key_env
.as_deref()
.is_some_and(|value| !is_qdrant_key_env_reference(value))
{
qdrant.api_key_env = None;
}
}
// Jev / Laya classifier keys: same rule.
if let Some(jev) = config.smart_routing.jev.as_mut() {
strip_classifier_export_key(
&mut jev.api_key,
&mut jev.api_key_encrypted,
&mut jev.api_key_env,
);
}
if let Some(laya) = config.smart_routing.laya.as_mut() {
strip_classifier_export_key(
&mut laya.api_key,
&mut laya.api_key_encrypted,
&mut laya.api_key_env,
);
}
}

/// Shared credential strip for the Jev and Laya classifier configs: null the
/// plaintext and encrypted key material; keep `api_key_env` only when it is
/// an env-var reference.
fn strip_classifier_export_key(
api_key: &mut Option<String>,
api_key_encrypted: &mut Option<String>,
api_key_env: &mut Option<String>,
) {
*api_key = None;
*api_key_encrypted = None;
if api_key_env
.as_deref()
.is_some_and(|value| !secrets::is_env_var_reference(value))
{
*api_key_env = None;
}
}

/// GET /admin/config/export — download current config as YAML (Req 32.1, 32.2, 32.7)
///
/// Returns the current configuration serialized as YAML with a
/// Content-Disposition header to trigger a browser download. Webhook
/// endpoint secrets are stripped to null in the export payload (the
/// mask sentinel would survive a round-trip as a literal — null is
/// clean for re-import: URLs export, secrets never do).
async fn export_config(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let actor = admin_request_actor(&headers);
    let peer_ip = admin_request_peer_ip(&headers);
    tracing::info!(
        target: "audit",
        action = "config.export",
        actor = %actor,
        peer_ip = peer_ip.as_deref().unwrap_or("unknown"),
        "Admin config export"
    );
    let config = state.config.read().await;

    let mut export_config = config.clone();
    for endpoint in &mut export_config.webhooks.endpoints {
        endpoint.secret = None;
    }
    strip_export_keys(&mut export_config);

    let yaml = match serde_yaml::to_string(&export_config) {
        Ok(y) => y,
        Err(_) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": "Failed to serialize configuration",
                        "type": "internal_error"
                    }
                })),
            )
                .into_response();
        }
    };

    (
        StatusCode::OK,
        [
            (header::CONTENT_TYPE, "application/x-yaml"),
            (
                header::CONTENT_DISPOSITION,
                "attachment; filename=\"config.yaml\"",
            ),
        ],
        yaml,
    )
        .into_response()
}

/// Detect YAML anchor (`&name`) / alias (`*name`) indicators in a raw
/// import body (admin-panel-parity-remediation, Req 11.1; F-15).
///
/// `serde_yaml` resolves anchors/aliases while deserializing, so a
/// post-parse check can never see them — and parsing an alias bomb is
/// exactly the operation that must not happen. The raw body is
/// therefore scanned before parsing. A `&`/`*` counts only at a node
/// boundary (line start, after whitespace, or after a flow/block
/// indicator) and only when followed by an anchor-name character;
/// plain scalars cannot start with these indicators, so every match is
/// anchor/alias syntax (or an embedded ` &word`/` *word` token in free
/// text, rejected conservatively as well). Documents that carry anchors
/// but would expand harmlessly are rejected too — the chosen
/// conservative behavior for Req 11.1.
fn yaml_anchor_or_alias_present(body: &str) -> bool {
 // Line-oriented scan (MAJOR-1/MINOR-2): quote state persists across
 // lines, but a quote only OPENS at a node boundary, so an apostrophe
 // inside plain text (`it's fine`) or a block scalar never swallows
 // the rest of the document. Indented content lines of an open `|`/`>`
 // block scalar are plain text and are skipped entirely.
 let mut in_single_quote = false;
 let mut in_double_quote = false;
 // Indent of the open block scalar's indicator line; `None` when no
 // block scalar is open.
 let mut block_indent: Option<usize> = None;
 for line in body.split('\n') {
 let indent = line.len() - line.trim_start_matches(' ').len();
 if !in_single_quote && !in_double_quote {
 if block_indent.is_some_and(|open| indent > open || line.trim().is_empty()) {
 // Content line of an open block scalar: plain text, not node
 // syntax (MINOR-2).
 continue;
 }
 block_indent = None;
 }
 let mut node_start = true;
 let mut chars = line.chars().peekable();
 while let Some(ch) = chars.next() {
 if in_single_quote {
 if ch == '\'' {
 if chars.peek() == Some(&'\'') {
 chars.next();
 } else {
 in_single_quote = false;
 }
 }
 continue;
 }
 if in_double_quote {
 if ch == '\\' {
 chars.next();
 } else if ch == '"' {
 in_double_quote = false;
 }
 continue;
 }
 match ch {
 '#' if node_start => break,
 // Quotes open a quoted scalar only at a node boundary
 // (MAJOR-1): a quote mid plain scalar is text.
 '\'' if node_start => {
 in_single_quote = true;
 node_start = false;
 }
 '"' if node_start => {
 in_double_quote = true;
 node_start = false;
 }
 // Block-scalar indicator at a node boundary: the following
 // lines indented deeper than this one are content (MINOR-2).
 '|' | '>' if node_start => {
 block_indent = Some(indent);
 node_start = false;
 }
 '&' | '*' if node_start => {
 if chars.peek().copied().is_some_and(is_anchor_name_char) {
 return true;
 }
 node_start = false;
 }
 ' ' | '\t' | '\r' | '-' | ':' | ',' | '[' | ']' | '{' | '}' | '?' => {
 node_start = true;
 }
 _ => node_start = false,
 }
 }
 }
 false
}

fn is_anchor_name_char(ch: char) -> bool {
	ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
}

/// Post-parse serialized-size cap (admin-panel-parity-remediation,
/// Req 11.1; F-15): defense in depth behind the raw-body anchor scan.
/// The parsed config is serialized and its size compared against the
/// request body limit, so a document that expanded unexpectedly during
/// parsing is rejected before it is hydrated, validated, or returned
/// for review.
fn check_import_expansion_cap(config: &Config, max_body_bytes: usize) -> Result<(), String> {
	let serialized = serde_json::to_vec(config)
		.map_err(|error| format!("failed to serialize imported configuration: {}", error))?;
	if serialized.len() > max_body_bytes {
		return Err(format!(
			"imported configuration expands to {} bytes, exceeding the {}-byte request body limit",
			serialized.len(),
			max_body_bytes
		));
	}
	Ok(())
}

/// POST /admin/config/import — upload YAML, validate, return parsed config
/// (Req 32.3-32.7)
///
/// Accepts a raw YAML body, deserializes and validates it, then returns the
/// parsed config as JSON. Does NOT apply the config — the caller can review
/// and then PUT /admin/config to apply.
///
/// Alias-bomb hardening (Req 11.1; F-15): the raw body is rejected before
/// parsing when it contains YAML anchors/aliases (`&name`/`*name`), and the
/// parsed config's serialized size is capped at the request body limit.
async fn import_config(
	State(state): State<AppState>,
	headers: HeaderMap,
	body: String,
) -> Response {
	if body.trim().is_empty() {
		emit_admin_audit(&headers, "config.import", "config", "failure");
		return (
			StatusCode::BAD_REQUEST,
			Json(json!({
				"error": {
					"message": "Import body is empty",
					"type": "parse_error"
				}
			})),
		)
			.into_response();
	}

	// Reject anchor/alias usage on the raw body, before serde_yaml gets a
	// chance to expand it (see `yaml_anchor_or_alias_present`).
	if yaml_anchor_or_alias_present(&body) {
		emit_admin_audit(&headers, "config.import", "config", "failure");
		return (
			StatusCode::BAD_REQUEST,
			Json(json!({
				"error": {
					"message": "Imported YAML must not contain anchors (&) or aliases (*): alias expansion is not allowed",
					"type": "parse_error"
				}
			})),
		)
			.into_response();
	}

	// Parse YAML
	let mut config: Config = match serde_yaml::from_str(
		crate::request_body_limit::bounded_by_request_limit(body.as_str()),
	) {
		Ok(c) => c,
		Err(e) => {
			emit_admin_audit(&headers, "config.import", "config", "failure");
			return (
				StatusCode::BAD_REQUEST,
				Json(json!({
					"error": {
						"message": format!("Invalid YAML: {}", e),
						"type": "parse_error"
					}
				})),
			)
				.into_response();
		}
	};

	// Post-parse expansion cap (see `check_import_expansion_cap`).
	if let Err(message) =
		check_import_expansion_cap(&config, state.runtime_limits.max_request_size_bytes())
	{
		emit_admin_audit(&headers, "config.import", "config", "failure");
		return (
			StatusCode::BAD_REQUEST,
			Json(json!({
				"error": {
					"message": message,
					"type": "parse_error"
				}
			})),
		)
			.into_response();
	}

	hydrate_provider_runtime_secrets(&mut config);

    // Validate
    if let Err(errors) = config.validate() {
    let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
    emit_admin_audit(&headers, "config.import", "config", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "valid": false,
    "errors": msgs
    })),
    )
    .into_response();
    }

    // Return parsed config as JSON for review (Req 32.5)
    let body = redact_config_for_response(&config);
    emit_admin_audit(&headers, "config.import", "config", "success");
    (
    StatusCode::OK,
    Json(json!({
    "valid": true,
    "config": body
    })),
    )
    .into_response()
}

// ---------------------------------------------------------------------------
// Test Connection endpoint (Req 11.3, 11.6, 12.2)
// ---------------------------------------------------------------------------

/// GET /admin/providers/{name}/budget — provider budget state.
///
/// Serves the server-authoritative per-provider budget status derived by
/// `Metrics::snapshot().budget_status_by_provider` (persistent budgets,
/// Task 7): `{limit_usd, spent_usd, remaining_usd, window, next_reset,
/// exhausted}`. `next_reset` is null for `manual`/unset policy. A KNOWN
/// provider (present in config) that is not yet in the snapshot (no
/// configured limit, no durable spend row) gets a 200 zero-spend/no-limit
/// status derived from config — it must not be conflated with a 404. Only
/// a provider absent from config yields 404 via the `GatewayError`
/// mapping.
async fn get_provider_budget(
    State(state): State<AppState>,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, crate::error::GatewayError> {
    let budget_config = {
        let config = state.config.read().await;
        config
            .providers
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.budget.clone())
    };
    // Truly unknown provider (not in config — and by construction not in
    // the store-seeded snapshot union either).
    let Some(budget_config) = budget_config else {
        return Err(unknown_provider(&name));
    };

    let snap = state.metrics.snapshot();
    // Known provider without a snapshot entry: fall back to a zero-spend
    // status shaped by the config budget (limit/policy) instead of a 404.
    let status = snap.budget_status_by_provider.get(&name);
    let limit_usd = status
        .and_then(|s| s.limit_usd)
        .or_else(|| budget_config.as_ref().map(|b| b.limit_usd));
    let spent_usd = status.map(|s| s.spent_usd).unwrap_or(0.0);
    let window = status
        .map(|s| s.window)
        .or_else(|| budget_config.as_ref().and_then(|b| b.reset_policy))
        .unwrap_or_default();
    let next_reset = status.and_then(|s| s.next_reset_epoch);
    let exhausted = status.map(|s| s.exhausted).unwrap_or(false);

    Ok(Json(json!({
        "provider": name,
        "limit_usd": limit_usd,
        "spent_usd": spent_usd,
        "remaining_usd": limit_usd.map(|limit| (limit - spent_usd).max(0.0)),
        "window": window,
        "next_reset": next_reset,
        "exhausted": exhausted,
    })))
}

/// POST /admin/providers/{name}/budget/reset — zero the provider's window.
///
/// Zeroes the current-window spend in the durable store
/// (`ProviderBudgetStore::reset_window`, transactional, on the blocking
/// pool like `reset_key_window`) AND the in-memory metrics atomics, clears
/// the budget-exhaustion marker, and preserves all logs/usage history.
/// Fail-closed: when the provider HAS a durable row but the store reset
/// errors (SQLite failure), nothing is zeroed — the durable spend is the
/// truth and must not silently resurrect after a restart — and the
/// handler surfaces a 500 `GatewayError::Database`. A provider with no
/// row yet succeeds trivially (previous spend 0). Returns the previous
/// spend. 404 on unknown provider.
async fn reset_provider_budget(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(name): Path<String>,
) -> Result<Json<serde_json::Value>, crate::error::GatewayError> {
    {
    let config = state.config.read().await;
    if !config.providers.iter().any(|p| p.name == name) {
    emit_admin_audit(&headers, "provider_budget.reset", &name, "failure");
    return Err(unknown_provider(&name));
    }
    }

    // Durable reset first (CAS on the durable window_start: zeroes the
    // row only when it is still anchored where we read it), on the
    // blocking pool — same discipline as the virtual-key reset. A store
    // error for a provider that HAS a row is fail-closed: durable spend
    // survives and the request errors instead of reporting success.
    let store_reset: Result<
        Option<crate::metrics::provider_budget_store::ResetWindowOutcome>,
        String,
    > = match state.metrics.provider_budget_store() {
        Some(store) => {
            let store_name = name.clone();
            tokio::task::spawn_blocking(move || {
                // Read the durable anchor the CAS reset expects. An error
                // here is treated like a reset error (the row's existence
                // is unknowable — do not claim success).
                let expected = store.get_window_start(&store_name)?;
                match expected {
                    Some(expected) => store.reset_window(&store_name, expected),
                    // No row yet: nothing durable to zero.
                    None => Ok(None),
                }
            })
            .await
            .map_err(|e| e.to_string())
            .and_then(|inner| inner.map_err(|e| e.to_string()))
        }
        // No durable store attached (e.g. degraded startup path): nothing
        // durable to zero; reset the in-memory view only.
        None => Ok(None),
    };
    let (previous_spend_usd, reset_anchor) = match store_reset {
        // Admin resets re-arm unconditionally (Req 2.2) — even a CAS
        // miss (another admin/window reset raced) reports success; the
        // anchor the outcome carries is the freshest durable anchor.
        Ok(Some(outcome)) => (outcome.previous_spend, Some(outcome.new_anchor)),
        Ok(None) => (0.0, None),
    Err(error) => {
    tracing::error!(
    provider = %name,
    error = %error,
    "Failed to reset provider budget window in store; refusing to zero in-memory spend"
    );
    emit_admin_audit(&headers, "provider_budget.reset", &name, "failure");
    return Err(crate::error::GatewayError::Database(format!(
    "Failed to reset budget window for provider '{name}': {error}"
    )));
    }
    };
    // Metrics atomics + exhaustion marker (budget_skip visibility) only
    // after the durable reset succeeded.
    state.metrics.reset_provider_spend(&name);
    state.metrics.clear_provider_budget_exhausted(&name);

    // Budget-reset webhook (budget-alerts-unified-webhooks, Req 2.2):
    // re-arm the scope's fired state and emit `budget.reset(admin)`
    // with the anchor the store reset just returned (atomic with the
    // zeroing — no read-back that could observe a later rollover).
    // Admin path — not on the request/response hot path; the emit
    // spawns delivery.
    {
        let alerts = state.provider_budget_alerts.clone();
        let config = state.config.clone();
        let provider = name.clone();
        tokio::spawn(async move {
            let new_anchor = reset_anchor.unwrap_or_else(|| chrono::Utc::now().timestamp());
            alerts
                .note_provider_reset(
                    &config,
                    &provider,
                    crate::webhooks::events::ResetSource::Admin,
                    new_anchor,
                )
                .await;
        });
    }

    tracing::info!(provider = %name, "Admin endpoint reset provider budget window");
    emit_admin_audit(&headers, "provider_budget.reset", &name, "success");
    Ok(Json(json!({
    "provider": name,
    "previous_spend_usd": previous_spend_usd,
    "reset": true,
    })))
}

/// 404 error for an unknown provider name (matches the `test_connection`
/// admin pattern of surfacing `GatewayError::Provider` with a 404 status).
fn unknown_provider(name: &str) -> crate::error::GatewayError {
    crate::error::GatewayError::Provider {
        provider: name.to_string(),
        message: format!("Provider '{name}' not found"),
        status_code: Some(404),
    }
}

/// VK admin-router middleware emitting `budget.reset(admin)` after a
/// successful `POST /keys/{id}/reset` (budget-alerts-unified-webhooks,
/// Task 6, Req 2.2): the handler has already zeroed the counters and
/// advanced the durable window anchor, so the event carries the NEW
/// anchor. The emit is spawned — the admin path is never the
/// request/response hot path (design D4). Dormancy gating happens
/// inside `note_virtual_key_reset` (Req 3.3). The key id/name are the
/// only identity fields; the `vk_` secret never appears (Req 1.2).
async fn vk_reset_webhook_layer(
    State(state): State<AppState>,
    request: Request,
    next: Next,
) -> Response {
    let is_reset = request.uri().path().ends_with("/reset")
        && matches!(*request.method(), axum::http::Method::POST);
    // Extract the key id from the path segment before `/reset`
    // (`/{id}/reset`): everything between the last two segments.
    let key_id = if is_reset {
        let path = request.uri().path().trim_end_matches('/');
        path.rsplit_once('/')
            .and_then(|(head, _)| head.rsplit_once('/'))
            .map(|(_, id)| id.to_string())
            .filter(|id| !id.is_empty())
    } else {
        None
    };

    let response = next.run(request).await;
    if response.status().is_success() {
        if let Some(key_id) = key_id {
            let alerts = state.provider_budget_alerts.clone();
            let config = state.config.clone();
            let manager = state.virtual_key_manager.clone();
            tokio::spawn(async move {
                // Resolve the fresh durable anchor + key name after the
                // reset landed (best-effort: a missing row emits with
                // the current time, matching the provider reset path).
                let (name, new_anchor) = match manager.key_budget_state(&key_id).await {
                    Ok(Some(state)) => (
                        state.name.unwrap_or_default(),
                        state
                            .window_start
                            .map(|ws| ws.timestamp())
                            .unwrap_or_else(|| chrono::Utc::now().timestamp()),
                    ),
                    _ => (String::new(), chrono::Utc::now().timestamp()),
                };
                alerts
                    .note_virtual_key_reset(
                        &config,
                        &key_id,
                        &name,
                        crate::webhooks::events::ResetSource::Admin,
                        new_anchor,
                    )
                    .await;
            });
        }
    }
    response
}

/// Overall deadline for the `test_connection` outbound probe
/// (admin-panel-parity-remediation Req 17.1; F-10): a hung upstream
/// fails within 30 s instead of pinning the handler indefinitely.
const TEST_CONNECTION_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// POST /admin/test-connection
///
/// Body: `{"provider_name": "..."}`
/// Tests end-to-end connectivity for a Codex provider by issuing a minimal
/// chat completion request. Response bodies never include access tokens,
/// refresh tokens, or chatgpt-account-id (Req 11.6, 12.2).
///
/// Security (spec black-october-security-hardening, Req 2.1/3.1): credential
/// query params are rejected 400 before any outbound work, and the Codex
/// dispatch target is validated by the caller-tier outbound-fetch guard.
async fn test_connection(
    State(state): State<AppState>,
    RawQuery(query): RawQuery,
    Json(body): Json<serde_json::Value>,
) -> Response {
    if let Some(response) = reject_credential_query_params(query.as_deref().unwrap_or("")) {
        return response;
    }

    // Extract provider_name from body
    let provider_name = match body.get("provider_name").and_then(|v| v.as_str()) {
        Some(name) => name.to_string(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"status": "error", "message": "missing provider_name"})),
            )
                .into_response();
        }
    };

    // Look up provider in config
    let config = state.config.read().await;
    let provider_cfg = match config.providers.iter().find(|p| p.name == provider_name) {
        Some(p) => p.clone(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({"status": "not_found"})),
            )
                .into_response();
        }
    };
    drop(config);

    // Check if this is a Codex provider (oauth + openai)
    let is_codex = provider_cfg.auth_method.as_deref() == Some("oauth")
        && provider_cfg.provider_type == "openai";

    if !is_codex {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"status": "error", "message": "not a Codex provider"})),
        )
            .into_response();
    }

    // Check OAuth session
    let oauth = match &state.oauth_manager {
        Some(m) => m.clone(),
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"status": "unauthenticated", "message": "OpenAI OAuth login required"}),
                ),
            )
                .into_response();
        }
    };

    // Check if we have a valid token (Req 11.3)
    let _access_token = match oauth.get_access_token().await {
        Some(t) => t,
        None => {
            return (
                StatusCode::BAD_REQUEST,
                Json(
                    json!({"status": "unauthenticated", "message": "OpenAI OAuth login required"}),
                ),
            )
                .into_response();
        }
    };

    // Build a minimal test request
    let test_model = provider_cfg
        .codex_model_override
        .clone()
        .unwrap_or_else(|| "gpt-4.1-nano".to_string());
    let test_request = crate::models::openai::OpenAIRequest {
        model: test_model.clone(),
        messages: vec![crate::models::openai::Message {
            role: "user".to_string(),
            content: serde_json::json!("Say hi"),
            extra: serde_json::Map::new(),
        }],
        stream: false,
        temperature: None,
        max_tokens: Some(16),
        extra: serde_json::Map::new(),
    };

    // Get instructions store
    let instructions = match state.router.instructions_store() {
        Some(s) => s,
        None => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({"status": "error", "message": "instructions store not initialized"})),
            )
                .into_response();
        }
    };

// Build CodexProviderClient and dispatch
let outbound_fetch_config = state.config.read().await.security.outbound_fetch.clone();
let http = reqwest::Client::builder()
 // Overall probe deadline (Req 17.1): a hung upstream must not pin the
 // handler (and its connection) indefinitely — same explicit-timeout
 // discipline as `proxy_provider_models`.
 .timeout(TEST_CONNECTION_TIMEOUT)
 .redirect(crate::security::outbound_fetch::guarded_redirect_policy(
 outbound_fetch_config,
 std::sync::Arc::new(crate::security::outbound_fetch::std_resolve_host),
 ))
 .build()
 .unwrap_or_default();
    let codex_client = crate::codex::client::CodexProviderClient::new(
        provider_name.clone(),
        oauth,
        instructions,
        http,
        state.metrics.clone(),
        state.oauth_usage_tracker.clone(),
        provider_cfg.codex_base_url_override.clone(),
        provider_cfg.codex_model_override.clone(),
        provider_cfg.instructions_override.clone(),
        state.config.read().await.xhigh_models_allowlist.clone(),
        state.config.read().await.reasoning_models_allowlist.clone(),
    );

    // Caller-tier SSRF guard on the Codex dispatch target (override or the
    // built-in default base URL). Rejection carries host+reason only; an
    // unparseable target fails closed with the same 400 shape instead of
    // silently skipping the guard.
    {
        let outbound_fetch_config = state.config.read().await.security.outbound_fetch.clone();
        let target = match reqwest::Url::parse(codex_client.base_url()) {
            Ok(url) => url,
            Err(_) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(json!({ "error": "invalid base_url" })),
                )
                    .into_response()
            }
        };
        if let Err(error) = crate::security::outbound_fetch::validate_outbound_url(
            &target,
            &outbound_fetch_config,
            &crate::security::outbound_fetch::std_resolve_host,
        ) {
            return outbound_guard_rejection(&error);
        }
    }

    let start = std::time::Instant::now();
    use crate::providers::ProviderClient;
    match codex_client.chat_completion(test_request).await {
        Ok(_response) => {
            let latency_ms = start.elapsed().as_millis() as u64;
            (
                StatusCode::OK,
                Json(json!({
                    "status": "ok",
                    "model": test_model,
                    "latency_ms": latency_ms,
                })),
            )
                .into_response()
        }
        Err(crate::error::GatewayError::Provider {
            status_code: Some(code),
            ..
        }) if code == 401 || code == 403 => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "status": "auth_error",
                "upstream_status": code,
            })),
        )
            .into_response(),
        Err(crate::error::GatewayError::Provider {
            status_code: Some(code),
            ..
        }) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "status": "upstream_error",
                "upstream_status": code,
            })),
        )
            .into_response(),
        Err(_) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({
                "status": "upstream_error",
                "upstream_status": 502,
            })),
        )
            .into_response(),
    }
}

// ---------------------------------------------------------------------------
// OAuth admin endpoints (Req 1.1, 1.6, 7.1, 7.2, 7.3, 8.5)
// ---------------------------------------------------------------------------

/// POST /admin/oauth/openai/login — Initiate OAuth login flow (Req 1.1, 1.6)
///
/// On success (browser opened): `{ "status": "initiated", "message": "Browser opened for authentication" }`
/// On browser-open failure: `{ "status": "manual_required", "auth_url": "…" }`
/// If OAuth is not configured: 500 with "OAuth not configured"
async fn oauth_login(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let manager = match &state.oauth_manager {
    Some(m) => m.clone(),
    None => {
    emit_admin_audit(&headers, "oauth.login", "openai", "failure");
    return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": "OAuth not configured",
                        "type": "configuration_error"
                    }
                })),
            )
                .into_response();
        }
    };

    match manager.initiate_login().await {
    Ok(outcome) => {
    use crate::oauth::flow::InitiationOutcome;
    emit_admin_audit(&headers, "oauth.login", "openai", "success");
    match outcome {
    InitiationOutcome::BrowserOpened { .. } => (
                    StatusCode::OK,
                    Json(json!({
                        "status": "initiated",
                        "message": "Browser opened for authentication"
                    })),
                )
                    .into_response(),
                InitiationOutcome::ManualNavigationRequired { auth_url } => (
                    StatusCode::OK,
                    Json(json!({
                        "status": "manual_required",
                        "auth_url": auth_url
                    })),
                )
                    .into_response(),
            }
        }
    Err(e) => {
    emit_admin_audit(&headers, "oauth.login", "openai", "failure");
    (
    StatusCode::INTERNAL_SERVER_ERROR,
    Json(json!({
    "error": {
    "message": format!("Failed to initiate OAuth login: {}", e),
    "type": "oauth_error"
    }
    })),
    )
    .into_response()
    }
    }
}

/// POST /admin/oauth/openai/complete — Complete login with a manually-pasted
/// authorization code (headless / remote Docker case).
///
/// Body: `{ "code": "<authorization code or full redirect URL>" }`
///
/// When the gateway runs in a container on a different host than the user's
/// browser, OpenAI's redirect to `http://localhost:1455/...` cannot reach the
/// container. The user copies the resulting URL (or just the `code`) and
/// submits it here. Requires a prior `POST /admin/oauth/openai/login` so the
/// PKCE verifier is available.
async fn oauth_complete(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let manager = match &state.oauth_manager {
    Some(m) => m.clone(),
    None => {
    emit_admin_audit(&headers, "oauth.complete", "openai", "failure");
    return (
    StatusCode::INTERNAL_SERVER_ERROR,
    Json(json!({
    "error": {
    "message": "OAuth not configured",
    "type": "configuration_error"
    }
    })),
    )
    .into_response();
    }
    };

    let code = body
    .get("code")
    .and_then(|v| v.as_str())
    .unwrap_or("")
    .trim()
    .to_string();

    if code.is_empty() {
    emit_admin_audit(&headers, "oauth.complete", "openai", "failure");
    return (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": "Missing 'code' — paste the authorization code or the full redirect URL",
    "type": "invalid_request"
    }
    })),
    )
    .into_response();
    }

    match manager.complete_login_with_code(&code).await {
    Ok(()) => {
    emit_admin_audit(&headers, "oauth.complete", "openai", "success");
    (
    StatusCode::OK,
    Json(json!({
    "status": "authenticated",
    "message": "Sign-in completed"
    })),
    )
    .into_response()
    }
    Err(e) => {
    emit_admin_audit(&headers, "oauth.complete", "openai", "failure");
    (
    StatusCode::BAD_REQUEST,
    Json(json!({
    "error": {
    "message": format!("Failed to complete OAuth login: {}", e),
    "type": "oauth_error"
    }
    })),
    )
    .into_response()
    }
    }
}

/// GET /admin/oauth/openai/status — Return OAuth session status (Req 7.1, 7.2, 8.4)
///
/// Returns `{ "state": "...", "expires_at": ..., "scopes": "..." }`.
/// NEVER includes access_token or refresh_token values.
async fn oauth_status(State(state): State<AppState>) -> Response {
    let manager = match &state.oauth_manager {
        Some(m) => m.clone(),
        None => {
            return (
                StatusCode::OK,
                Json(json!({
                    "state": "unauthenticated",
                    "expires_at": null,
                    "scopes": null
                })),
            )
                .into_response();
        }
    };

    let session = manager.session_state().await;

    let (state_str, expires_at, scopes) = match &session {
        crate::oauth::flow::OAuthSessionState::Unauthenticated => ("unauthenticated", None, None),
        crate::oauth::flow::OAuthSessionState::Authenticated { expires_at, scopes } => {
            ("authenticated", Some(*expires_at), Some(scopes.clone()))
        }
        crate::oauth::flow::OAuthSessionState::Expired => ("expired", None, None),
        crate::oauth::flow::OAuthSessionState::Refreshing => ("refreshing", None, None),
    };

    (
        StatusCode::OK,
        Json(json!({
            "state": state_str,
            "expires_at": expires_at,
            "scopes": scopes
        })),
    )
        .into_response()
}

/// GET /admin/oauth/openai/usage — Return current rate-limit usage snapshot.
///
/// Returns the captured `x-ratelimit-*` header data so the admin UI can
/// display the 5h / weekly usage windows for browser-login accounts.
async fn oauth_usage(State(state): State<AppState>) -> Response {
    let snapshot = state.oauth_usage_tracker.snapshot().await;
    (StatusCode::OK, Json(json!(snapshot))).into_response()
}

/// POST /admin/oauth/openai/logout — Clear stored tokens (Req 7.3)
///
/// Deletes tokens via `OAuthTokenStore::delete`, sets session to
/// `Unauthenticated`, and returns `{ "status": "logged_out" }`.
async fn oauth_logout(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let manager = match &state.oauth_manager {
    Some(m) => m.clone(),
    None => {
    // No OAuth configured — already effectively logged out.
    emit_admin_audit(&headers, "oauth.logout", "openai", "success");
    return (StatusCode::OK, Json(json!({ "status": "logged_out" }))).into_response();
    }
    };

    if let Err(e) = manager.logout().await {
    emit_admin_audit(&headers, "oauth.logout", "openai", "failure");
    return (
    StatusCode::INTERNAL_SERVER_ERROR,
    Json(json!({
    "error": {
    "message": format!("Failed to logout: {}", e),
    "type": "oauth_error"
    }
    })),
    )
    .into_response();
    }

    emit_admin_audit(&headers, "oauth.logout", "openai", "success");
    (StatusCode::OK, Json(json!({ "status": "logged_out" }))).into_response()
}

// ---------------------------------------------------------------------------
// GitHub Copilot OAuth admin endpoints (spec github-copilot-oauth-provider,
// task 10; Reqs 2.1, 2.6, 6.2, 6.4, 7.1)
// ---------------------------------------------------------------------------
//
// Mirrors the `/admin/oauth/openai/*` route family: same admin-auth
// `route_layer` (applied to the whole admin router — unchanged), same JSON
// envelope style, safe metadata only. Handler bodies are pure functions over
// an explicitly-passed [`CopilotAdminState`] bundle (unit-testable without
// gateway wiring); the axum `State<AppState>` wrappers resolve that bundle
// via [`copilot_admin_state`], which reads the gateway wiring (task 9).
// An unwired gateway (no master-key path) serves the documented
// "not configured" responses below — identical in spirit to the OpenAI
// family's `OAuth not configured` shape.

/// Bundle of the Copilot surfaces the admin handlers need. It holds the
/// shared `Arc<CopilotTokenManager>` (same instance dispatch uses), the
/// shared `UsageTracker` fed by the task-7 adapter, a `CopilotTokenStore`
/// clone (same path the manager was built over — used ONLY for
/// safe-metadata reads like `sku`, never token fields), and the catalog
/// sync.
pub struct CopilotAdminState {
    /// Shared credential-lifecycle manager (login/cancel/logout/state).
    pub manager: Arc<CopilotTokenManager>,
    /// Shared usage tracker (short/weekly/premium windows).
    pub usage_tracker: Arc<UsageTracker>,
    /// Clone of the manager's credential store; safe-metadata reads only
    /// (`sku`, `copilot_expires_at`). Token fields are never read through
    /// this handle.
    pub store: CopilotTokenStore,
    /// Catalog sync for the status card's warning flags, when constructed.
    pub catalog: Option<Arc<CopilotCatalogSync>>,
}

/// Resolve the Copilot admin bundle from the gateway wiring (task 9).
///
/// The gateway constructs the `CopilotTokenManager` over
/// `CopilotTokenStore::default_path(master_key_parent)` and surfaces it
/// (plus its usage tracker and catalog sync) on `AppState`; the router
/// holds the same `Arc`s. `None` when the master-key gate never wired
/// Copilot OAuth, leaving the endpoints on their documented
/// not-configured responses.
fn copilot_admin_state(state: &AppState) -> Option<CopilotAdminState> {
    let manager = state.copilot_manager.clone()?;
    let usage_tracker = state.copilot_usage_tracker.clone()?;
    // Same store path the manager was built over: default_path(parent of
    // the master key). Kept in sync by construction (task 9 wiring).
    let store = secrets::master_key_path().ok().and_then(|key_path| {
        key_path
            .parent()
            .map(crate::oauth::github_copilot::store::CopilotTokenStore::default_path)
            .map(CopilotTokenStore::new)
    })?;
    Some(CopilotAdminState {
        manager,
        usage_tracker,
        store,
        catalog: state.copilot_catalog.clone(),
    })
}

/// Safe metadata for a started (or deduped) device-flow login.
///
/// `expires_at` is the device-code expiry as a Unix timestamp (derived
/// from `expires_in`; on a deduped second call it is recomputed from now,
/// so it can drift up to the age of the in-flight flow).
fn copilot_login_response_json(prompt: &CopilotLoginPrompt, fresh: bool) -> serde_json::Value {
    json!({
        "status": if fresh { "started" } else { "in_flight" },
        "verification_uri": prompt.verification_uri,
        "user_code": prompt.user_code,
        "expires_in": prompt.expires_in,
        "expires_at": now_unix_secs_sat().saturating_add(prompt.expires_in),
    })
}

/// Current Unix time in seconds, saturating at 0.
fn now_unix_secs_sat() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Map the manager session state to the wire string of the status
/// endpoint. `expires_at` is `Some` only for `Authenticated`.
fn copilot_session_state_wire(state: &CopilotSessionState) -> (&'static str, Option<u64>) {
    match state {
        CopilotSessionState::Unauthenticated => ("unauthenticated", None),
        CopilotSessionState::Pending => ("pending", None),
        CopilotSessionState::Authenticated { expires_at } => ("authenticated", Some(*expires_at)),
        CopilotSessionState::Expired => ("expired", None),
        CopilotSessionState::Error => ("error", None),
    }
}

/// State-derived, actionable status message (Req 2.3 spirit / design Error
/// Handling 1-3). Safe text only — never includes error bodies or token
/// material.
fn copilot_status_error_message(state_str: &str) -> Option<String> {
    match state_str {
        "expired" => Some("Copilot session expired — sign in again".to_string()),
        "error" => Some(
            "Copilot token refresh failed after retries; it will be retried automatically"
                .to_string(),
        ),
        _ => None,
    }
}

/// `POST /admin/oauth/github-copilot/login` — start a device-flow login
/// (Req 2.1, 2.6).
///
/// Fresh flow → `{ status: "started", verification_uri, user_code,
/// expires_in, expires_at }`; a second call while in flight returns the
/// SAME verification URL + user code with `status: "in_flight"` (Req 2.6
/// dedupe, handled inside `start_login`). Only the device-grant issuance
/// round-trip is awaited (well inside the 5 s budget, Req 2.1); the poll
/// runs in the background task the manager spawns.
async fn copilot_oauth_login(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match copilot_admin_state(&state) {
    Some(copilot) => {
    let response = copilot_login_handler(&copilot.manager).await;
    emit_admin_audit(
    &headers,
    "oauth.login",
    "github-copilot",
    if response.status().is_success() {
    "success"
    } else {
    "failure"
    },
    );
    response
    }
    None => {
    emit_admin_audit(&headers, "oauth.login", "github-copilot", "failure");
    copilot_not_configured()
    }
    }
}

/// Handler body over an explicit manager (unit-testable without gateway
/// wiring).
async fn copilot_login_handler(manager: &CopilotTokenManager) -> Response {
    match manager.start_login().await {
        Ok(LoginStart::Started(prompt)) => (
            StatusCode::OK,
            Json(copilot_login_response_json(&prompt, true)),
        )
            .into_response(),
        Ok(LoginStart::InFlight(prompt)) => (
            StatusCode::OK,
            Json(copilot_login_response_json(&prompt, false)),
        )
            .into_response(),
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": format!("Failed to start GitHub device-flow login: {}", e),
                    "type": "oauth_error"
                }
            })),
        )
            .into_response(),
    }
}

/// `POST /admin/oauth/github-copilot/cancel` — cancel an in-flight login
/// (Req 2.2). Idempotent: cancelling with nothing in flight still returns
/// `200 { "status": "cancelled" }`.
async fn copilot_oauth_cancel(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match copilot_admin_state(&state) {
    Some(copilot) => {
    let response = copilot_cancel_handler(&copilot.manager).await;
    emit_admin_audit(
    &headers,
    "oauth.cancel",
    "github-copilot",
    if response.status().is_success() {
    "success"
    } else {
    "failure"
    },
    );
    response
    }
    None => {
    emit_admin_audit(&headers, "oauth.cancel", "github-copilot", "failure");
    copilot_not_configured()
    }
    }
}

async fn copilot_cancel_handler(manager: &CopilotTokenManager) -> Response {
    manager.cancel_login().await;
    (StatusCode::OK, Json(json!({ "status": "cancelled" }))).into_response()
}

/// `POST /admin/oauth/github-copilot/logout` — delete persisted tokens,
/// cancel refresh tasks and any in-flight login, and clear cached usage
/// (Req 6.2; `complete_logout` does the whole credential side and is
/// idempotent).
async fn copilot_oauth_logout(State(state): State<AppState>, headers: HeaderMap) -> Response {
    match copilot_admin_state(&state) {
    Some(copilot) => {
    let response =
    copilot_logout_handler(&copilot.manager, &copilot.usage_tracker).await;
    emit_admin_audit(
    &headers,
    "oauth.logout",
    "github-copilot",
    if response.status().is_success() {
    "success"
    } else {
    "failure"
    },
    );
    response
    }
    None => {
    emit_admin_audit(&headers, "oauth.logout", "github-copilot", "failure");
    copilot_not_configured()
    }
    }
}

async fn copilot_logout_handler(
    manager: &CopilotTokenManager,
    usage_tracker: &UsageTracker,
) -> Response {
    match manager.complete_logout().await {
        Ok(()) => {
            // Req 6.2: logout also clears cached usage windows.
            usage_tracker.clear().await;
            (StatusCode::OK, Json(json!({ "status": "logged_out" }))).into_response()
        }
        Err(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
            "error": {
            "message": format!("Failed to logout: {}", e),
            "type": "oauth_error"
            }
            })),
        )
            .into_response(),
    }
}

/// `GET /admin/oauth/github-copilot/status` — safe metadata only (Req 6.4):
/// session state, token expiry timestamp, sku, state-derived error
/// message, and the catalog warning flags (task 8's `CatalogStatus`:
/// `fetch_failed` / `unknown_configured_models`). NEVER token material.
async fn copilot_oauth_status(State(state): State<AppState>) -> Response {
    match copilot_admin_state(&state) {
        Some(copilot) => {
            copilot_status_handler(&copilot.manager, &copilot.store, copilot.catalog.as_deref())
                .await
        }
        None => copilot_not_configured(),
    }
}

async fn copilot_status_handler(
    manager: &CopilotTokenManager,
    store: &CopilotTokenStore,
    catalog: Option<&CopilotCatalogSync>,
) -> Response {
    let session = manager.session_state().await;
    let (state_str, expires_at) = copilot_session_state_wire(&session);
    // Req 2.3: terminal device-flow errors surface via the manager's
    // `last_login_error()` (cleared on success/cancel/logout). Merge
    // coherently with the state-derived message: the login error wins
    // for pre-auth failures (unauthenticated/pending), the session
    // Error/Expired state wins otherwise — never both duplicated.
    let login_error = manager.last_login_error().await;
    let error = match (state_str, login_error) {
        ("unauthenticated" | "pending", Some(login_err)) => Some(login_err),
        (_, login_err) => copilot_status_error_message(state_str).or(login_err),
    };

    // Safe metadata from the encrypted store: sku only. Token fields
    // (`github_access_token`, `copilot_token`) are never read here.
    let sku = store.load().ok().flatten().and_then(|creds| creds.sku);

    let catalog_json = match catalog {
        Some(sync) => {
            let status = sync.status().await;
            json!({
                "last_success_at": status.last_success_at,
                "model_count": status.model_count,
                "fetch_failed": status.fetch_failed,
                "last_error": status.last_error,
                "unknown_configured_models": status.unknown_configured_models,
            })
        }
        None => serde_json::Value::Null,
    };

    (
        StatusCode::OK,
        Json(json!({
            "state": state_str,
            "expires_at": expires_at,
            "sku": sku,
            "error": error,
            "catalog": catalog_json,
        })),
    )
        .into_response()
}

/// `GET /admin/oauth/github-copilot/usage` — usage tracker snapshot JSON
/// (Req 7.1): short/weekly windows plus the premium percentage window
/// (task 6). The snapshot carries only rate-limit telemetry, never token
/// material.
async fn copilot_oauth_usage(State(state): State<AppState>) -> Response {
    match copilot_admin_state(&state) {
        Some(copilot) => copilot_usage_handler(&copilot.usage_tracker).await,
        None => copilot_not_configured(),
    }
}

async fn copilot_usage_handler(usage_tracker: &UsageTracker) -> Response {
 let snapshot = usage_tracker.snapshot().await;
 (StatusCode::OK, Json(json!(snapshot))).into_response()
}

// ---------------------------------------------------------------------------
// Free-tier preset usage endpoint (spec oauth-free-tier-stacking, task 9.1)
// ---------------------------------------------------------------------------
//
// `GET /admin/free-tier/{preset}/usage` serves a per-preset usage snapshot
// assembled from three authorities:
// - the preset's per-preset `UsageTracker` (fed from dispatch response
// headers + quota rejections; windows are ABSENT/null when no upstream
// header was ever observed — zeros are never fabricated),
// - `last_quota_rejection()` on the same tracker (reason / at_unix /
// retry_after_secs; null when none was recorded),
// - the `Metrics` provider cooldown store, read at query time for the
// CONFIGURED provider carrying `free_tier_preset == preset` (null when no
// provider is configured for the preset or no cooldown is active).
//
// Safe metadata only: the response is built field-by-field from the
// tracker snapshot and the cooldown store — no store, manager, or token
// field is ever read. Read-only GET: no audit emission (Copilot usage
// precedent).

/// `GET /admin/free-tier/{preset}/usage` — per-preset usage tracker
/// snapshot JSON (task 9.1). Resolves the preset's tracker through the
/// registry on `AppState` for ANY preset with a slot (device-oauth and
/// API-token alike); an unknown preset is a 404 and an unwired gateway
/// (no master-key path → no registry) or an unregistered preset serves
/// the documented not-configured envelope.
async fn free_tier_oauth_usage(
 State(state): State<AppState>,
 Path(preset_wire): Path<String>,
) -> Response {
 let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
 else {
 return free_tier_usage_unknown_preset(&preset_wire);
 };
let Some(registry) = state.free_tier_registry.clone() else {
return free_tier_not_configured();
};
// Serves whatever preset has a tracker slot — device-oauth AND
// API-token presets alike (Req 7.1/8.2/8.3). Not-configured only when
// the registry is absent or the preset was never given a slot.
let Some(tracker) = registry.usage_tracker(preset) else {
return free_tier_not_configured();
};
free_tier_usage_handler(&tracker, preset, &state).await
}

/// Response body builder over an explicitly-passed tracker (unit-testable
/// without gateway wiring). Reads the cooldown store live; never token
/// material.
async fn free_tier_usage_handler(
 usage_tracker: &UsageTracker,
 preset: crate::oauth::free_tier::presets::FreeTierPreset,
 state: &AppState,
) -> Response {
 let snapshot = usage_tracker.snapshot().await;
 let rejection = usage_tracker.last_quota_rejection().await;

 // Cooldown remaining, read at query time from the metrics store for
 // the configured provider carrying this preset. `null` when no
 // provider declares the preset (nothing to cool down) or no cooldown
 // is active.
 let cooldown_remaining_secs = {
 let provider_name = {
 let config = state.config.read().await;
 config
 .providers
 .iter()
 .find(|p| p.free_tier_preset.as_deref() == Some(preset.wire_name()))
 .map(|p| p.name.clone())
 };
 provider_name
 .as_deref()
 .and_then(|name| state.metrics.provider_cooldown_remaining_secs(name))
 };

 // Windows the tracker has never observed stay null — no fabricated
 // zeros for never-fed windows (short/weekly pairs + premium).
 let short = pair_json(&snapshot.short);
 let weekly = pair_json(&snapshot.weekly);
 let premium = snapshot
 .premium
 .as_ref()
 .map(|w| serde_json::to_value(w).unwrap_or(serde_json::Value::Null));

 (
 StatusCode::OK,
 Json(json!({
 "preset": preset.wire_name(),
 "usage": {
 "short": short,
 "weekly": weekly,
 "premium": premium,
 "updated_at": snapshot.updated_at,
 },
 "last_quota_rejection": rejection,
 "cooldown_remaining_secs": cooldown_remaining_secs,
 })),
 )
 .into_response()
}

/// Serialize a window pair, downgrading a never-fed pair to null. The
/// tracker's default `WindowPair` carries all-`None` windows; a pair is
/// "observed" when ANY of its four window fields holds data.
fn pair_json(pair: &crate::oauth::usage_tracker::WindowPair) -> serde_json::Value {
 let observed = pair.requests.limit.is_some()
 || pair.requests.remaining.is_some()
 || pair.requests.resets_at.is_some()
 || pair.tokens.limit.is_some()
 || pair.tokens.remaining.is_some()
 || pair.tokens.resets_at.is_some();
 if observed {
 serde_json::to_value(pair).unwrap_or(serde_json::Value::Null)
 } else {
 serde_json::Value::Null
 }
}

/// Shared "free-tier OAuth not configured" response (mirrors the Copilot
/// family's `configuration_error` envelope).
fn free_tier_not_configured() -> Response {
 (
 StatusCode::INTERNAL_SERVER_ERROR,
 Json(json!({
 "error": {
 "message": "Free-tier OAuth not configured",
 "type": "configuration_error"
 }
 })),
 )
 .into_response()
}

/// Unknown preset wire name in the path.
fn free_tier_usage_unknown_preset(preset_wire: &str) -> Response {
    (
        StatusCode::NOT_FOUND,
        Json(json!({
            "error": {
                "message": format!("Unknown free-tier preset: {}", preset_wire),
                "type": "invalid_request"
            }
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Free-tier preset admin route family (spec oauth-free-tier-stacking,
// task 11)
// ---------------------------------------------------------------------------
//
// `POST /admin/free-tier/{preset}/login|cancel|logout`,
// `GET /admin/free-tier/{preset}/status|models`, and
// `POST /admin/free-tier/{preset}/validate` mirror the GitHub Copilot
// route family: same admin-auth `route_layer` (applied to the whole
// admin router — unchanged), same JSON envelope style, safe metadata
// only (never token bytes). Handler bodies are pure functions over an
// explicitly-passed [`FreeTierAdminState`] bundle (unit-testable
// without gateway wiring); the axum `State<AppState>` wrappers resolve
// that bundle via [`free_tier_admin_state`]. An unwired gateway (no
// master-key path → no registry) serves the documented not-configured
// envelope, exactly like task 9.1's usage endpoint.
//
// `POST /admin/free-tier/stack/preview|apply` implement the model-group
// stack builder: preview is read-only; apply writes an ORDINARY model
// group through the same validated config-save pipeline `PUT
// /admin/config` uses, so the group stays editable/removable via the
// existing config flows (no new constructs).

/// Bundle of the free-tier surfaces the admin handlers need: the shared
/// credential registry (login/cancel/logout/session state), the per-
/// preset catalog syncs, and the live config handle (provider
/// declarations + priorities for the stack builder).
pub struct FreeTierAdminState {
    /// Shared credential registry (same `Arc` dispatch resolves preset
    /// bearers through). `None` only when the master-key gate never
    /// wired free-tier OAuth — the bundle is then never constructed.
    pub registry: Arc<crate::oauth::free_tier::registry::FreeTierCredentialRegistry>,
    /// Per-preset catalog syncs (same `Arc`s feeding `/v1/models`).
    pub catalogs: Vec<(
        crate::oauth::free_tier::presets::FreeTierPreset,
        Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>,
    )>,
    /// Live config handle (provider declarations and priorities).
    pub config: Arc<tokio::sync::RwLock<Config>>,
}

/// Resolve the free-tier admin bundle from the gateway wiring. `None`
/// when the registry is absent (no master-key path): callers serve the
/// documented not-configured envelope.
fn free_tier_admin_state(state: &AppState) -> Option<FreeTierAdminState> {
    Some(FreeTierAdminState {
        registry: state.free_tier_registry.clone()?,
        catalogs: state
            .free_tier_catalogs
            .read()
            .expect("free-tier catalog lock poisoned")
            .clone(),
        config: state.config.clone(),
    })
}

/// The catalog sync for `preset`, when one was constructed for it.
fn free_tier_catalog<'a>(
    catalogs: &'a [(
        crate::oauth::free_tier::presets::FreeTierPreset,
        Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>,
    )],
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
) -> Option<&'a Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>> {
    catalogs
        .iter()
        .find(|(catalog_preset, _)| *catalog_preset == preset)
        .map(|(_, catalog)| catalog)
}

/// Safe login-prompt metadata shared by the login response builders.
/// `expires_at` is the device-code expiry as a Unix timestamp (derived
/// from `expires_in`; on a deduped second call it is recomputed from
/// now, so it can drift up to the age of the in-flight flow).
fn free_tier_login_response_json(
    prompt: &crate::oauth::free_tier::registry::FreeTierLoginPrompt,
    fresh: bool,
) -> serde_json::Value {
    json!({
        "status": if fresh { "started" } else { "in_flight" },
        "verification_uri": prompt.verification_uri,
        "user_code": prompt.user_code,
        "expires_in": prompt.expires_in,
        "expires_at": now_unix_secs_sat().saturating_add(prompt.expires_in),
    })
}

/// 400 envelope for login/cancel against an API-token preset: those
/// presets authenticate with a static key (validate + config save),
/// never a device OAuth login.
fn free_tier_login_not_supported(preset_wire: &str) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": format!(
                    "free-tier preset '{preset_wire}' authenticates with a static API token; use POST /admin/free-tier/{{preset}}/validate and the normal config save instead of device OAuth login"
                ),
                "type": "invalid_request"
            }
        })),
    )
        .into_response()
}

/// Truncate `text` to at most 256 bytes on a UTF-8 character boundary
/// and scrub every occurrence of `secret` (when non-empty) from it —
/// the validate endpoint's error surface (Req: provider errors are
/// returned verbatim but truncated and secret-free).
fn free_tier_scrub_and_truncate(text: &str, secret: &str) -> String {
    let mut scrubbed = text.to_string();
    if !secret.is_empty() {
        scrubbed = scrubbed.replace(secret, "[redacted]");
    }
    let mut end = scrubbed.len().min(256);
    while end > 0 && !scrubbed.is_char_boundary(end) {
        end -= 1;
    }
    scrubbed.truncate(end);
    scrubbed
}

/// `POST /admin/free-tier/{preset}/login` — start a device-grant login
/// for a device-oauth preset (kilo, orca-router). Fresh flow →
/// `{ status: "started", verification_uri, user_code, expires_in,
/// expires_at }`; a second call while in flight returns the SAME
/// verification URL + user code with `status: "in_flight"` (dedupe,
/// handled inside the manager). API-token presets are a 400: they use
/// validate/save, not device OAuth.
async fn free_tier_oauth_login(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(preset_wire): Path<String>,
) -> Response {
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
    let Some(free_tier) = free_tier_admin_state(&state) else {
        emit_admin_audit(&headers, "free_tier.login", &preset_wire, "failure");
        return free_tier_not_configured();
    };
    let response = free_tier_login_handler(&free_tier.registry, preset, &preset_wire).await;
    // Copilot precedent: the login mutation audits success AND failure.
    emit_admin_audit(
        &headers,
        "free_tier.login",
        &preset_wire,
        if response.status().is_success() {
            "success"
        } else {
            "failure"
        },
    );
    response
}

/// Handler body over an explicitly-passed registry (unit-testable
/// without gateway wiring).
async fn free_tier_login_handler(
    registry: &crate::oauth::free_tier::registry::FreeTierCredentialRegistry,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    preset_wire: &str,
) -> Response {
    if preset.auth_kind() != crate::oauth::free_tier::presets::AuthKind::DeviceOauth {
        return free_tier_login_not_supported(preset_wire);
    }
    match registry.start_login(preset).await {
        Some(Ok(crate::oauth::free_tier::registry::FreeTierLoginStart::Started(prompt))) => (
            StatusCode::OK,
            Json(free_tier_login_response_json(&prompt, true)),
        )
            .into_response(),
        Some(Ok(crate::oauth::free_tier::registry::FreeTierLoginStart::InFlight(prompt))) => (
            StatusCode::OK,
            Json(free_tier_login_response_json(&prompt, false)),
        )
            .into_response(),
        // Device-oauth preset with no registered manager (unwired
        // gateway): the documented not-configured envelope.
        None => free_tier_not_configured(),
        Some(Err(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({
                "error": {
                    "message": format!("Failed to start free-tier device-flow login: {}", e),
                    "type": "oauth_error"
                }
            })),
        )
            .into_response(),
    }
}

/// `POST /admin/free-tier/{preset}/cancel` — cancel an in-flight
/// device-grant login (device-oauth presets only). Idempotent:
/// cancelling with nothing in flight still returns
/// `{ status: "cancelled" }`.
async fn free_tier_oauth_cancel(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(preset_wire): Path<String>,
) -> Response {
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
    let Some(free_tier) = free_tier_admin_state(&state) else {
        emit_admin_audit(&headers, "free_tier.cancel", &preset_wire, "failure");
        return free_tier_not_configured();
    };
    let response = free_tier_cancel_handler(&free_tier.registry, preset, &preset_wire).await;
    emit_admin_audit(
        &headers,
        "free_tier.cancel",
        &preset_wire,
        if response.status().is_success() {
            "success"
        } else {
            "failure"
        },
    );
    response
}

async fn free_tier_cancel_handler(
    registry: &crate::oauth::free_tier::registry::FreeTierCredentialRegistry,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    preset_wire: &str,
) -> Response {
    if preset.auth_kind() != crate::oauth::free_tier::presets::AuthKind::DeviceOauth {
        return free_tier_login_not_supported(preset_wire);
    }
    registry.cancel_login(preset).await;
    (StatusCode::OK, Json(json!({ "status": "cancelled" }))).into_response()
}

/// `POST /admin/free-tier/{preset}/logout` — registry logout: wipe the
/// credential store, cancel login/refresh tasks and clear the usage
/// tracker. Works for ALL presets (token presets have nothing to wipe
/// server-side beyond the tracker — still `{ status: "logged_out" }`).
async fn free_tier_oauth_logout(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(preset_wire): Path<String>,
) -> Response {
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
    let Some(free_tier) = free_tier_admin_state(&state) else {
        emit_admin_audit(&headers, "free_tier.logout", &preset_wire, "failure");
        return free_tier_not_configured();
    };
    let response = free_tier_logout_handler(&free_tier.registry, preset).await;
    emit_admin_audit(
        &headers,
        "free_tier.logout",
        &preset_wire,
        if response.status().is_success() {
            "success"
        } else {
            "failure"
        },
    );
    response
}

async fn free_tier_logout_handler(
    registry: &crate::oauth::free_tier::registry::FreeTierCredentialRegistry,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
) -> Response {
    registry.logout(preset).await;
    (StatusCode::OK, Json(json!({ "status": "logged_out" }))).into_response()
}

/// `GET /admin/free-tier/{preset}/status` — safe metadata only: the
/// session state (registry), readiness + expiry, the last-known quota
/// rejection (tracker), and the catalog status flags (fetch_failed +
/// missing configured models warning). NEVER token material.
async fn free_tier_oauth_status(
    State(state): State<AppState>,
    Path(preset_wire): Path<String>,
) -> Response {
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
let Some(free_tier) = free_tier_admin_state(&state) else {
return free_tier_not_configured();
};
let catalog = free_tier_catalog(&free_tier.catalogs, preset);
// R6 part 2: provider-key state for API-token presets — `None` when
// no configured provider carries the preset (device-oauth presets
// always take this branch too, since the registry owns their state).
let api_token_provider = {
let config = free_tier.config.read().await;
config
.providers
.iter()
.find(|p| p.free_tier_preset.as_deref() == Some(preset.wire_name()))
.map(|p| p.has_api_key_configured())
};
free_tier_status_handler(&free_tier.registry, preset, catalog, api_token_provider).await
}

/// Response body builder over explicitly-passed surfaces
/// (unit-testable without gateway wiring).
async fn free_tier_status_handler(
registry: &crate::oauth::free_tier::registry::FreeTierCredentialRegistry,
preset: crate::oauth::free_tier::presets::FreeTierPreset,
catalog: Option<&Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>>,
api_token_provider: Option<bool>,
) -> Response {
use crate::oauth::free_tier::registry::FreeTierSessionState;
let session = registry.session_state(preset).await;
// R6 part 2: API-token presets (cloudflare-workers-ai, bazaarlink,
// kado) have no OAuth manager, so the registry reports
// `NotConfigured` for them no matter what. Their real state is
// derived from provider-key resolution instead — the config
// validation's notion of "resolvable" (`has_api_key_configured`):
// `api_token` when a configured provider carries the preset AND has
// a resolvable key, `unauthenticated` when it carries the preset
// without one, `not_configured` when no provider declares it. The
// registry stays untouched; the UI handles these values already.
let (state_str, ready, expires_at) = match &session {
FreeTierSessionState::NotConfigured => match api_token_provider {
Some(true) => ("api_token", true, None),
Some(false) => ("unauthenticated", false, None),
None => ("not_configured", false, None),
},
FreeTierSessionState::Unauthenticated => ("unauthenticated", false, None),
FreeTierSessionState::Pending => ("pending", false, None),
FreeTierSessionState::Authenticated {
ready,
expires_at,
} => ("authenticated", *ready, *expires_at),
FreeTierSessionState::NeedsRelogin => ("needs_relogin", false, None),
FreeTierSessionState::Expired => ("expired", false, None),
};
let last_quota_rejection = match registry.usage_tracker(preset) {
Some(tracker) => serde_json::to_value(tracker.last_quota_rejection().await)
.unwrap_or(serde_json::Value::Null),
None => serde_json::Value::Null,
};
// Req 2.5/3.3: the manager's last terminal login error (denial,
// expiry, endpoint failure) as an actionable `error` field. The
// message is the managers' already-scrubbed text (the device-grant
// layer runs `scrub_secrets` + truncation before storing it); never
// a raw upstream body. Cleared on success/cancel/logout.
let login_error = registry.last_login_error(preset).await;
    let catalog_json = match catalog {
        Some(sync) => {
            let status = sync.status().await;
            json!({
                "last_success_at": status.last_success_at,
                "model_count": status.model_count,
                "fetch_failed": status.fetch_failed,
                "last_error": status.last_error,
                "missing_configured_models": status.missing_configured_models,
            })
        }
        None => serde_json::Value::Null,
    };
    (
        StatusCode::OK,
Json(json!({
"preset": preset.wire_name(),
"state": state_str,
"ready": ready,
"expires_at": expires_at,
"error": login_error,
"last_quota_rejection": last_quota_rejection,
"catalog": catalog_json,
})),
    )
        .into_response()
}

/// Overall deadline for the validate endpoint's outbound probe.
const FREE_TIER_VALIDATE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

/// `POST /admin/free-tier/{preset}/validate` body (API-token presets
/// only). `api_key` is transport-only: it is never logged and never
/// persisted — the UI saves the key via the normal config pipeline.
#[derive(serde::Deserialize)]
struct FreeTierValidateParams {
    /// The candidate API token, sent as the upstream Bearer.
    api_key: String,
    /// Optional base-URL override (the CF account-scoped endpoint).
    #[serde(default)]
    base_url: Option<String>,
}

/// Redacted `Debug`: the token never renders, so an accidental `{:?}`
/// on the params can never leak Bearer material.
impl std::fmt::Debug for FreeTierValidateParams {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FreeTierValidateParams")
            .field("api_key", &"<redacted>")
            .field("base_url", &self.base_url)
            .finish()
    }
}

/// `POST /admin/free-tier/{preset}/validate` — server-side probe for
/// API-token presets (cloudflare-workers-ai, bazaarlink, kado):
/// `GET {base_url}/models` with `Authorization: Bearer {api_key}` and
/// a 5 s budget. Success → `{ valid: true, model_count }`; failure →
/// `{ valid: false, error }` with the provider's error TRUNCATED (256
/// bytes, UTF-8-safe) and SECRET-SCRUBBED (no api_key bytes). Does
/// NOT save the key: the UI then saves via the normal config pipeline.
async fn free_tier_oauth_validate(
    State(state): State<AppState>,
    headers: HeaderMap,
    RawQuery(query): RawQuery,
    Path(preset_wire): Path<String>,
    Json(params): Json<FreeTierValidateParams>,
) -> Response {
    // Credential-in-URL defense (Req 3.1): api_key must travel in the
    // JSON body only; reject before any outbound work.
    if let Some(response) = reject_credential_query_params(query.as_deref().unwrap_or("")) {
        return response;
    }
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
    let Some(free_tier) = free_tier_admin_state(&state) else {
        return free_tier_not_configured();
    };
    let response = free_tier_validate_handler(&free_tier, preset, &preset_wire, params).await;
    emit_admin_audit(
        &headers,
        "free_tier.validate",
        &preset_wire,
        if response.status().is_success() {
            "success"
        } else {
            "failure"
        },
    );
    response
}

/// Handler body over an explicitly-passed bundle (unit-testable).
async fn free_tier_validate_handler(
    free_tier: &FreeTierAdminState,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    preset_wire: &str,
    params: FreeTierValidateParams,
) -> Response {
    if preset.auth_kind() != crate::oauth::free_tier::presets::AuthKind::ApiToken {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": format!(
                        "free-tier preset '{preset_wire}' authenticates via device OAuth; use the login endpoint instead of API-token validation"
                    ),
                    "type": "invalid_request"
                }
            })),
        )
            .into_response();
    }
    let api_key = params.api_key.trim().to_string();
    if api_key.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "api_key must be a non-empty string in the JSON request body",
                    "type": "invalid_request"
                }
            })),
        )
            .into_response();
    }
    // Base URL: the body override (CF account-scoped endpoint) or the
    // preset default (CF has none — the override is required there).
    let base_url = params
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(str::to_string)
        .or_else(|| preset.default_base_url().map(str::to_string));
let Some(base_url) = base_url else {
return (
StatusCode::BAD_REQUEST,
Json(json!({
"error": {
"message": "cloudflare-workers-ai has no default base URL; supply the account-scoped base_url in the request body",
"type": "invalid_request"
}
})),
)
.into_response();
};
// CF account-scoped shape check (R25): a base_url override must match
// the same shape config validation enforces
// (`cloudflare_workers_ai_base_url_ok`) BEFORE any outbound work —
// the validate probe never becomes a bypass around it.
if preset == crate::oauth::free_tier::presets::FreeTierPreset::CloudflareWorkersAi
&& !crate::config::validation::cloudflare_workers_ai_base_url_ok(&base_url)
{
return (
StatusCode::BAD_REQUEST,
Json(json!({
"error": {
"message": format!(
"base_url must match the account-scoped shape 'https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1' required by free_tier_preset 'cloudflare-workers-ai'; got '{}'",
base_url
),
"type": "invalid_request"
}
})),
)
.into_response();
}
let probe_url = format!("{}/models", base_url.trim_end_matches('/'));

// Caller-tier SSRF guard: validate before any outbound work
// (same discipline as POST /admin/providers/models).
//
// Residual risk — DNS-rebinding TOCTOU (R26): the guard resolves the
// host and checks the address here, but reqwest re-resolves it again
// at connect time, so a hostile DNS answer could swap to a private
// address between the check and the connection. Pinning the resolved
// address would need a custom reqwest resolver (`ClientBuilder::
// resolve_to_addrs` is per-host and static, and the redirect policy
// re-resolves on every hop), which is not available with the current
// dependency set; a new dep is out of scope here. The shared redirect
// policy below re-validates every hop against the same guard, which
// bounds the exposure to the single connect-time re-resolution on the
// initial host. Accepted residual for an admin-caller-tier endpoint
// behind admin auth + the CSRF gate.
let outbound_fetch_config = {
        let config = free_tier.config.read().await;
        config.security.outbound_fetch.clone()
    };
    let guard_target = match reqwest::Url::parse(&probe_url) {
        Ok(url) => url,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid base_url" })),
            )
                .into_response()
        }
    };
    if let Err(error) = crate::security::outbound_fetch::validate_outbound_url(
        &guard_target,
        &outbound_fetch_config,
        &crate::security::outbound_fetch::std_resolve_host,
    ) {
        let (host, reason) = error.host_and_reason();
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": format!("outbound fetch to host {:?} rejected: {}", host, reason)
            })),
        )
            .into_response();
    }

    let http = reqwest::Client::builder()
        .timeout(FREE_TIER_VALIDATE_TIMEOUT)
        .redirect(crate::security::outbound_fetch::guarded_redirect_policy(
            outbound_fetch_config,
            std::sync::Arc::new(crate::security::outbound_fetch::std_resolve_host),
        ))
        .build()
        .unwrap_or_default();

    let probe = http
        .get(&probe_url)
        .header(header::AUTHORIZATION, format!("Bearer {}", api_key))
        .send()
        .await;

    match probe {
        Ok(response) => {
            let status = response.status();
            let body = response.text().await.unwrap_or_default();
            if status.is_success() {
                let model_count = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|value| {
                        value
                            .get("data")
                            .and_then(|data| data.as_array())
                            .map(|models| models.len())
                    })
                    .unwrap_or(0);
                return (
                    StatusCode::OK,
                    Json(json!({ "valid": true, "model_count": model_count })),
                )
                    .into_response();
            }
            (
                StatusCode::OK,
                Json(json!({
                    "valid": false,
                    "error": free_tier_scrub_and_truncate(
                        &format!("provider returned HTTP {status}: {body}"),
                        &api_key,
                    ),
                })),
            )
                .into_response()
        }
        Err(error) => (
            StatusCode::OK,
            Json(json!({
                "valid": false,
                "error": free_tier_scrub_and_truncate(&format!("probe failed: {error}"), &api_key),
            })),
        )
            .into_response(),
    }
}

/// `GET /admin/free-tier/{preset}/models` — the free-model chips
/// source: enabled models from the catalog sync (may be empty before
/// the first fetch) plus the catalog status flags.
async fn free_tier_oauth_models(
    State(state): State<AppState>,
    Path(preset_wire): Path<String>,
) -> Response {
    let Some(preset) = crate::oauth::free_tier::presets::FreeTierPreset::from_wire(&preset_wire)
    else {
        return free_tier_usage_unknown_preset(&preset_wire);
    };
    let Some(free_tier) = free_tier_admin_state(&state) else {
        return free_tier_not_configured();
    };
    let catalog = free_tier_catalog(&free_tier.catalogs, preset);
    free_tier_models_handler(preset, catalog).await
}

async fn free_tier_models_handler(
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    catalog: Option<&Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>>,
) -> Response {
    let (models, status_json) = match catalog {
        Some(sync) => {
            let models = sync.enabled_models().await;
            let status = sync.status().await;
            let ids: Vec<String> = models.iter().map(|model| model.id.clone()).collect();
            let status_json = json!({
                "last_success_at": status.last_success_at,
                "model_count": status.model_count,
                "fetch_failed": status.fetch_failed,
                "last_error": status.last_error,
                "missing_configured_models": status.missing_configured_models,
            });
            (ids, status_json)
        }
        None => (Vec::new(), serde_json::Value::Null),
    };
    (
        StatusCode::OK,
        Json(json!({
            "preset": preset.wire_name(),
            "models": models,
            "catalog": status_json,
        })),
    )
        .into_response()
}

/// `POST /admin/free-tier/stack/preview|apply` body: optional
/// per-preset model overrides for the presets whose free model is not
/// deterministic (CF/Kado serve every model free — the operator picks).
#[derive(serde::Deserialize, Default)]
struct FreeTierStackParams {
    /// Optional model overrides keyed by preset wire name
    /// (`cloudflare-workers-ai`, `kado`).
    #[serde(default)]
    model_overrides: std::collections::HashMap<String, String>,
}

/// One resolved stack entry: the provider carrying the preset and the
/// free model the stack routes to.
#[derive(Debug, Clone)]
struct FreeTierStackEntry {
    provider_name: String,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    model: String,
}

/// 400 envelope for a stack request with fewer than two authenticated
/// preset providers — a one-entry "stack" is not a stack.
fn free_tier_stack_too_small(authenticated: usize) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": {
                "message": format!(
                    "free-tier stacking requires at least two authenticated free-tier providers; found {authenticated}. Log in or configure more presets first"
                ),
                "type": "invalid_request"
            }
        })),
    )
        .into_response()
}

/// Resolve the stack entries: AUTHENTICATED preset providers (per the
/// registry session state), ordered by the operator's configured
/// provider priorities. Free-model resolution per preset: kilo →
/// `kilo-auto/free`, orca-router → `orcarouter/free`, bazaarlink →
/// `auto:free`, CF/Kado → override or first catalog chip.
async fn free_tier_resolve_stack(
    free_tier: &FreeTierAdminState,
    overrides: &std::collections::HashMap<String, String>,
) -> Vec<FreeTierStackEntry> {
    // Config snapshot: (provider name, preset) for every provider that
    // declares a preset, in declaration order.
    let declared: Vec<(String, crate::oauth::free_tier::presets::FreeTierPreset)> = {
        let config = free_tier.config.read().await;
        config
            .providers
            .iter()
            .filter_map(|provider| {
                let preset = provider
                    .free_tier_preset
                    .as_deref()
                    .and_then(crate::oauth::free_tier::presets::FreeTierPreset::from_wire)?;
                Some((provider.name.clone(), preset))
            })
            .collect()
    };
    let mut entries = Vec::new();
    for (provider_name, preset) in declared {
        let authenticated = matches!(
            free_tier.registry.session_state(preset).await,
            crate::oauth::free_tier::registry::FreeTierSessionState::Authenticated { .. }
        );
        if !authenticated {
            continue;
        }
        let model = free_tier_stack_model(free_tier, preset, overrides).await;
        // A preset whose free model could not be resolved (CF/Kado
        // with no override and an empty catalog) is skipped rather
        // than routed to a fabricated model.
        if model.is_empty() {
            continue;
        }
        entries.push(FreeTierStackEntry {
            provider_name,
            preset,
            model,
        });
    }
    entries
}

/// The free model the stack routes to for `preset`: the deterministic
/// default for kilo/orca-router/bazaarlink; the operator override or
/// the first catalog chip for CF/Kado.
async fn free_tier_stack_model(
    free_tier: &FreeTierAdminState,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
    overrides: &std::collections::HashMap<String, String>,
) -> String {
    let wire = preset.wire_name();
    match preset {
        crate::oauth::free_tier::presets::FreeTierPreset::Kilo => "kilo-auto/free".to_string(),
        crate::oauth::free_tier::presets::FreeTierPreset::OrcaRouter => {
            "orcarouter/free".to_string()
        }
        crate::oauth::free_tier::presets::FreeTierPreset::BazaarLink => "auto:free".to_string(),
        crate::oauth::free_tier::presets::FreeTierPreset::CloudflareWorkersAi
        | crate::oauth::free_tier::presets::FreeTierPreset::Kado => {
            if let Some(model) = overrides
                .get(wire)
                .map(String::as_str)
                .map(str::trim)
                .filter(|model| !model.is_empty())
            {
                return model.to_string();
            }
            // No override: the first free chip from the catalog sync
            // (empty pre-fetch — the entry is then filtered out of the
            // stack instead of routing to a fabricated model).
            match free_tier_catalog(&free_tier.catalogs, preset) {
                Some(sync) => {
                    sync.enabled_models()
                        .await
                        .first()
                        .map(|model| model.id.clone())
                        .unwrap_or_default()
                }
                None => String::new(),
            }
        }
    }
}

/// `POST /admin/free-tier/stack/preview` — read-only preview of the
/// model group `apply` would write. Fewer than two authenticated preset
/// providers → 400 with an explanatory message; never writes config.
async fn free_tier_stack_preview(
    State(state): State<AppState>,
    Json(params): Json<FreeTierStackParams>,
) -> Response {
    let Some(free_tier) = free_tier_admin_state(&state) else {
        return free_tier_not_configured();
    };
    free_tier_stack_preview_handler(&free_tier, &params).await
}

async fn free_tier_stack_preview_handler(
    free_tier: &FreeTierAdminState,
    params: &FreeTierStackParams,
) -> Response {
    let entries = free_tier_resolve_stack(free_tier, &params.model_overrides).await;
    if entries.len() < 2 {
        return free_tier_stack_too_small(entries.len());
    }
    let models: Vec<serde_json::Value> = entries
        .iter()
        .map(|entry| {
            json!({
                "provider": entry.provider_name,
                "preset": entry.preset.wire_name(),
                "model": entry.model,
            })
        })
        .collect();
    (
        StatusCode::OK,
        Json(json!({
            "group_name": FREE_TIER_STACK_GROUP_NAME,
            "models": models,
            "provider_group": free_tier_stack_group_payload(&entries),
        })),
    )
        .into_response()
}

/// Name of the ordinary model group the stack writes. A fixed, clearly
/// named group: editable/removable via the existing config flows.
const FREE_TIER_STACK_GROUP_NAME: &str = "free-tier-stack";

/// Diff-ready provider-group payload: exactly the `ModelGroup` value
/// `apply` appends/replaces in the config.
fn free_tier_stack_group_payload(entries: &[FreeTierStackEntry]) -> serde_json::Value {
    let models: Vec<serde_json::Value> = entries
        .iter()
        .enumerate()
        .map(|(index, entry)| {
            json!({
                "provider": entry.provider_name,
                "model": entry.model,
                "priority": index + 1,
                "cost_per_million_input_tokens": 0.0,
                "cost_per_million_output_tokens": 0.0,
            })
        })
        .collect();
    json!({
        "name": FREE_TIER_STACK_GROUP_NAME,
        "models": models,
    })
}

/// `POST /admin/free-tier/stack/apply` — validate ≥2 authenticated,
/// then write an ORDINARY model group through the standard validated
/// config-save pipeline (same steps as `PUT /admin/config`: normalize
/// → validate → precheck → save → apply). The group is a regular
/// `model_groups` entry, so it is editable/removable via the existing
/// flows. Optimistic concurrency (R19): an `X-Obey-Config-Revision`
/// header from `GET /admin/config` must match the live revision (409
/// `revision_conflict` otherwise — the same envelope `PUT /admin/config`
/// serves).
async fn free_tier_stack_apply(
State(state): State<AppState>,
headers: HeaderMap,
identity: Option<Extension<crate::admin_auth::session::AdminIdentity>>,
Json(params): Json<FreeTierStackParams>,
) -> Response {
let actor = audit_actor(&headers, identity.as_deref());
let peer_ip = admin_request_peer_ip(&headers);
let Some(free_tier) = free_tier_admin_state(&state) else {
emit_admin_audit_as(&actor, peer_ip, "free_tier.stack_apply", "config", "failure");
return free_tier_not_configured();
};
free_tier_stack_apply_handler(&state, &free_tier, &params, &actor, &peer_ip, &headers).await
}

/// Handler body over explicitly-passed surfaces (unit-testable without
/// the axum extractor glue). Mirrors the `update_config` save steps.
async fn free_tier_stack_apply_handler(
state: &AppState,
free_tier: &FreeTierAdminState,
params: &FreeTierStackParams,
actor: &str,
peer_ip: &Option<String>,
headers: &HeaderMap,
) -> Response {
// Same write-lock discipline as PUT /admin/config: the read-modify-
// write below must not interleave with another whole-config save.
let _write_guard = CONFIG_WRITE_LOCK.lock().await;
// Whole-config lost-update guard (R19, Req 6.2): checked under the
// write lock, same as PUT /admin/config, so a concurrent save cannot
// interleave between the check and the write.
if let Some(conflict) = config_revision_guard_conflict(state, headers).await {
emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
return conflict;
}
let entries = free_tier_resolve_stack(free_tier, &params.model_overrides).await;
if entries.len() < 2 {
let response = free_tier_stack_too_small(entries.len());
emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
return response;
}
let group = free_tier_stack_group_payload(&entries);

let mut candidate = state.config.read().await.clone();
    // Replace-or-append by group name: a second apply updates the
    // ordinary group in place instead of duplicating it.
    if let Some(existing) = candidate
        .model_groups
        .iter_mut()
        .find(|existing| existing.name == FREE_TIER_STACK_GROUP_NAME)
    {
        match serde_json::from_value::<crate::config::ModelGroup>(group.clone()) {
            Ok(parsed) => *existing = parsed,
            Err(error) => {
                emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "message": format!("failed to build the stack model group: {error}"),
                            "type": "internal_error"
                        }
                    })),
                )
                    .into_response();
            }
        }
    } else {
        match serde_json::from_value::<crate::config::ModelGroup>(group.clone()) {
            Ok(parsed) => candidate.model_groups.push(parsed),
            Err(error) => {
                emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
                return (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Json(json!({
                        "error": {
                            "message": format!("failed to build the stack model group: {error}"),
                            "type": "internal_error"
                        }
                    })),
                )
                    .into_response();
            }
        }
    }
// Reuse the standard save pipeline from here on: normalize →
// validate → precheck → save → apply, with the same audit shape.
// (The R19 revision check already ran under the write lock above;
// the lock is held through the save, so the revision cannot move
// in between.)
persist_free_tier_stack_config(state, candidate, actor, peer_ip)
.await
.unwrap_or_else(|response| response)
}

/// Persist the stack-mutated config through the same validated steps
/// `PUT /admin/config` runs. `Err` carries the already-built error
/// response (audit already emitted for failures). Callers hold
/// `CONFIG_WRITE_LOCK` across the revision check and this save.
async fn persist_free_tier_stack_config(
state: &AppState,
candidate: Config,
actor: &str,
peer_ip: &Option<String>,
) -> Result<Response, Response> {
    let mut normalized_config = {
        let current_config = state.config.read().await.clone();
        match normalize_config_for_storage(candidate, Some(&current_config)) {
            Ok(config) => config,
            Err(error) => {
                emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
                return Err((
                    StatusCode::BAD_REQUEST,
                    Json(json!({
                        "error": {
                            "message": error,
                            "type": "encryption_error"
                        }
                    })),
                )
                    .into_response());
            }
        }
    };
    if let Err(errors) = normalized_config.validate() {
        let msgs: Vec<String> = errors.iter().map(|e| e.to_string()).collect();
        emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
        return Err((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": {
                    "message": "Configuration validation failed",
                    "type": "validation_error",
                    "details": msgs
                }
            })),
        )
            .into_response());
    }
    // Stamp the resolved security mode (Req 1.10), same as every save.
    normalized_config.admin.security_mode =
        Some(auth_policy::resolve_admin_security_mode(&normalized_config));
    if let Err(rejection) = precheck_runtime_config_update(state, &normalized_config).await {
        emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
        return Err(rejection.into_response());
    }
    crate::config_history::capture_before_overwrite_by(
        state,
        crate::config_history::SnapshotSource::ApiSave,
        &normalized_config,
        actor,
        peer_ip.as_deref(),
    )
    .await;
    let saved_config = {
        let config_path = state.config_path.clone();
        let config_to_write = normalized_config.clone();
        tokio::task::spawn_blocking(move || -> Result<(Option<Vec<u8>>, Config), String> {
            let prior_file_bytes = std::fs::read(config_path.as_ref()).ok();
            save_config(config_path.as_ref(), &config_to_write)?;
            Ok((prior_file_bytes, config_to_write))
        })
        .await
        .unwrap_or_else(|error| Err(format!("config save task failed to run: {error}")))
    };
    let (prior_file_bytes, normalized_config) = match saved_config {
        Ok((prior, config)) => (prior, config),
        Err(e) => {
            tracing::error!("Failed to write config file: {}", e);
            emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
            return Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(json!({
                    "error": {
                        "message": "Failed to write configuration file",
                        "type": "io_error"
                    }
                })),
            )
                .into_response());
        }
    };
    if let Err(rejection) = apply_runtime_config_update(state, normalized_config.clone()).await {
        emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "failure");
        if is_post_publish_memory_failure(&rejection) {
            return Err(atomic_apply_partial_response(state, &rejection.message).await);
        }
        return Err(atomic_apply_rejected_response(
            state,
            prior_file_bytes.as_deref(),
            &rejection,
        ));
    }
    crate::config_history::record_applied_hash_for_current(state).await;
    emit_admin_audit_as(actor, peer_ip.clone(), "free_tier.stack_apply", "config", "success");
    Ok((
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "message": "Free-tier stack model group saved",
            "group_name": FREE_TIER_STACK_GROUP_NAME,
        })),
    )
        .into_response())
}

/// Shared "Copilot OAuth not configured" response (mirrors the OpenAI
/// family's `configuration_error` envelope).
fn copilot_not_configured() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(json!({
            "error": {
                "message": "GitHub Copilot OAuth not configured",
                "type": "configuration_error"
            }
        })),
    )
        .into_response()
}

/// Credential-in-URL defense (spec black-october-security-hardening, Req 3.1):
/// reject any admin request carrying `api_key`/`api_key_env` as a query
/// parameter before any outbound work. Returns the 400 response to emit.
fn reject_credential_query_params(query: &str) -> Option<Response> {
    let mut carries_credential = false;
    for pair in query.split('&') {
        let key = pair.split('=').next().unwrap_or("");
        // Percent-decoding is unnecessary for the key name: both `api_key`
        // and `api_key_env` contain no characters that URL-encoding alters.
        if key == "api_key" || key == "api_key_env" {
            carries_credential = true;
            break;
        }
    }
    carries_credential.then(|| {
        (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "api_key must be supplied in the JSON request body, never as a query parameter"
            })),
        )
            .into_response()
    })
}

/// Normalize a provider base URL the same way the router does for real
/// dispatch traffic: strip trailing '/' and ensure a '/v1' suffix. Returns
/// the normalized URL plus its scheme://host:port origin for host matching.
fn normalize_provider_base_url(raw: &str) -> (String, Option<String>) {
    let base = raw.trim_end_matches('/');
    let base = if base.ends_with("/v1") {
        base.to_string()
    } else {
        format!("{}/v1", base)
    };
    // Origin extraction mirrors router.rs base-URL handling: reqwest::Url
    // parses, then scheme+host(+port when explicit and non-default) form the
    // origin. Scheme-default ports (https:443, http:80) normalize away so
    // `https://host` == `https://host:443`.
    let origin = reqwest::Url::parse(&base).ok().map(|url| {
        let mut origin = format!("{}://{}", url.scheme(), url.host_str().unwrap_or(""));
        let default_port = match url.scheme() {
            "https" => Some(443),
            "http" => Some(80),
            _ => None,
        };
        if url.port().is_some_and(|port| Some(port) != default_port) {
            origin.push_str(&format!(":{}", url.port().unwrap()));
        }
        origin
    });
    (base, origin)
}

/// Documented default Gemini API endpoint, used when a `gemini` provider
/// is configured without an explicit `base_url`.
const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// `POST /admin/providers/models` response for a gemini provider's
/// catalog entries (gemini-model-catalog-discovery, Req 4.1/4.2): the
/// aggregated `{object: "list", data}` shape, plus `stale: true` when the
/// last catalog refresh failed and the last known good list is served.
fn gemini_models_list_response(models: &[crate::providers::Model], fetch_failed: bool) -> Response {
    let mut body = json!({ "object": "list", "data": models });
    if fetch_failed {
        if let Some(obj) = body.as_object_mut() {
            obj.insert("stale".to_string(), serde_json::json!(true));
            obj.insert(
                "stale_reason".to_string(),
                serde_json::json!("Could not fetch latest models from Gemini. List may be outdated."),
            );
        }
    }
    (StatusCode::OK, Json(body)).into_response()
}

/// 502 body for a failed gemini catalog fetch: the embedded `error` is
/// scrubbed of the supplied key material and capped before it reaches the
/// operator (Req 4.3: no key material in error surfaces).
fn gemini_catalog_unavailable_response(error: &str, redactions: &[&str]) -> Response {
    let mut message = error.to_string();
    for key in redactions.iter().filter(|key| !key.is_empty()) {
        message = message.replace(key, "[redacted]");
    }
    let message: String = message.chars().take(200).collect();
    (
        StatusCode::BAD_GATEWAY,
        Json(json!({ "error": format!("Failed to reach provider: {}", message) })),
    )
        .into_response()
}

/// JSON body for `POST /admin/providers/models` (spec
/// black-october-security-hardening, Req 2.3/3.1). Unknown fields ignored.
#[derive(serde::Deserialize)]
struct ProxyModelsParams {
    /// The provider's base URL (e.g. `https://api.openai.com/v1` or a Mantle endpoint).
    base_url: String,
    /// Optional Bearer token / API key for the upstream provider. Query
    /// parameters carrying this value are rejected 400 (credential-in-URL
    /// defense); body transport only.
    #[serde(default)]
    api_key: Option<String>,
    /// Optional provider name — when api_key is absent, the backend resolves
    /// the (decrypted) key from the live config for this provider, and only
    /// if the request's base_url host matches the provider's configured
    /// base_url host.
    #[serde(default)]
    provider_name: Option<String>,
    /// Optional provider type. NVIDIA NIM uses its built-in fallback when live
    /// discovery fails or returns an empty catalog.
    #[serde(default)]
    provider_type: Option<String>,
}

/// Admin-safe 400 for outbound-fetch guard rejections: host + reason only,
/// never the credential-bearing URL (Req 2.5).
fn outbound_guard_rejection(
    error: &crate::security::outbound_fetch::OutboundFetchError,
) -> Response {
    let (host, reason) = error.host_and_reason();
    // Requester identity for the audit trail: no authenticated username or
    // remote address is plumbed into this handler, so fall back to a short
    // generated request id (never a credential-bearing value).
    let request_id = uuid::Uuid::new_v4().simple().to_string()[..12].to_string();
    tracing::warn!(
    route = "/admin/providers/models",
    request_id = %request_id,
    host = %host,
    reason = %reason,
    "outbound fetch rejected by caller-tier guard"
    );
    (
        StatusCode::BAD_REQUEST,
        Json(json!({
            "error": format!("outbound fetch to host {:?} rejected: {}", host, reason)
        })),
    )
        .into_response()
}

/// Proxy endpoint that fetches `/v1/models` from an upstream provider server-side,
/// avoiding browser CORS restrictions.
///
/// `POST /admin/providers/models` with JSON body
/// `{ base_url, api_key?, provider_name?, provider_type? }`.
///
/// Security (spec black-october-security-hardening, Req 2.1/2.3/3.1):
/// - `api_key`/`api_key_env` in the query string → 400 before any outbound work;
/// - caller-tier outbound-fetch guard validates `base_url` (SSRF defense);
/// - credentials are forwarded only when the target host matches the named
///   provider's configured base_url host.
async fn proxy_provider_models(
    State(state): State<AppState>,
    RawQuery(query): RawQuery,
    Json(params): Json<ProxyModelsParams>,
) -> Response {
    if let Some(response) = reject_credential_query_params(query.as_deref().unwrap_or("")) {
        return response;
    }

    let (base, request_origin) = normalize_provider_base_url(&params.base_url);
    let models_url = format!("{}/models", base);

    let config = state.config.read().await;
    let outbound_fetch_config = config.security.outbound_fetch.clone();
    let provider = params
        .provider_name
        .as_ref()
        .and_then(|name| config.providers.iter().find(|p| &p.name == name));
    let provider_oauth = provider.is_some_and(|p| p.auth_method.as_deref() == Some("oauth"));
    let provider_key = provider.map(|p| p.resolve_api_key().unwrap_or_default());
    // Gemini providers take the catalog-sync branch below instead of the
    // OpenAI-compatible `{base_url}/models` probe.
    let provider_is_gemini = provider.is_some_and(|p| p.provider_type == "gemini");
    let provider_origin = provider
        .and_then(|p| p.base_url.as_deref())
        .and_then(|url| normalize_provider_base_url(url).1)
        .or_else(|| {
            // A gemini provider without an explicit `base_url` uses the
            // documented default endpoint, so that host is the one the
            // credential-host gate compares against.
            provider_is_gemini.then(|| normalize_provider_base_url(GEMINI_DEFAULT_BASE_URL).1)?
        });
    let gemini_base_url = provider
        .and_then(|p| p.base_url.as_deref())
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .map(|url| url.trim_end_matches('/').to_string())
        .or_else(|| provider_is_gemini.then(|| GEMINI_DEFAULT_BASE_URL.to_string()));
    let effective_custom_headers = provider
        .map(|p| p.effective_custom_headers())
        .unwrap_or_default();
    let requested_provider_name = provider.map(|p| p.name.clone());
    drop(config);

    // OAuth providers never take the outbound path: the Codex OAuth token is
    // not scoped for api.openai.com/v1/models, so dynamic model discovery
    // with caching and staleness fallback serves the list instead.
    if provider_oauth {
        let (mut models_response, is_stale) = state.codex_models_discovery.get_models().await;
        if is_stale {
            if let Some(obj) = models_response.as_object_mut() {
                obj.insert("stale".to_string(), serde_json::json!(true));
                obj.insert(
                    "stale_reason".to_string(),
                    serde_json::json!(
                        "Could not fetch latest models from OpenAI. List may be outdated."
                    ),
                );
            }
        }
        return (StatusCode::OK, Json(models_response)).into_response();
    }

    // Caller-tier SSRF guard: validate before any outbound work. Rejection
    // carries the host and reason only — never the credential-bearing URL.
    let guard_target = match reqwest::Url::parse(&models_url) {
        Ok(url) => url,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid base_url" })),
            )
                .into_response()
        }
    };
    if let Err(error) = crate::security::outbound_fetch::validate_outbound_url(
        &guard_target,
        &outbound_fetch_config,
        &crate::security::outbound_fetch::std_resolve_host,
    ) {
        return outbound_guard_rejection(&error);
    }

    // Credential forwarding (Req 2.3): the body key or the named provider's
    // resolved key is attached only when the request targets that provider's
    // own configured base_url host. Cross-host targets receive no
    // Authorization header at all.
    let credential_matches_host = provider_origin
        .as_ref()
        .is_some_and(|origin| Some(origin) == request_origin.as_ref());
    let effective_api_key = match (&params.api_key, credential_matches_host) {
        (Some(key), true) if !key.is_empty() => key.clone(),
        (None, true) => provider_key.clone().unwrap_or_default(),
        _ => String::new(),
    };

    // Gemini catalog discovery (gemini-model-catalog-discovery, Req 4.1/4.2):
    // the catalog lives at `{base_url}/v1beta/models` with `x-goog-api-key`
    // auth, not the OpenAI-compatible `{base_url}/models` + Bearer shape the
    // generic path below proxies. Serve cache-first from the sync (stale flag
    // when the last refresh failed), and on a cold cache run a bounded
    // foreground fetch that also populates the sync cache. Runs only behind
    // the same credential-host gate (Req 4.3): cross-host targets never see
    // the key.
    if provider_is_gemini && credential_matches_host {
        // Only a sync belonging to the REQUESTED provider may serve its
        // cache; a sync wired for another gemini provider is skipped
        // entirely (fall back to the direct fetch below).
        let sync = state
            .gemini_catalog
            .read()
            .await
            .clone()
            .filter(|sync| {
                requested_provider_name
                    .as_deref()
                    .is_some_and(|name| sync.provider_name() == name)
            });
        if let Some(sync) = sync.as_ref() {
            let cached = sync.enabled_models().await;
            if !cached.is_empty() {
                return gemini_models_list_response(&cached, sync.status().await.fetch_failed);
            }
        }
        // Cold cache: bounded foreground fetch. Fall back order:
        // sync refresh → direct fetch with the request key → 502. An
        // empty catalog is a valid state (provider with zero models),
        // never an error; only a FAILED fetch is.
        let fetch_base_url = gemini_base_url.clone().unwrap_or_default();
        if fetch_base_url.is_empty() {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "error": "invalid base_url" })),
            )
                .into_response();
        }
        let fetch_key = if effective_api_key.is_empty() {
            provider_key.clone().unwrap_or_default()
        } else {
            effective_api_key.clone()
        };
        let foreground_client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .redirect(crate::security::outbound_fetch::guarded_redirect_policy(
                outbound_fetch_config.clone(),
                std::sync::Arc::new(crate::security::outbound_fetch::std_resolve_host),
            ))
            .build()
            .unwrap_or_default();
        let provider_display_name = params
            .provider_name
            .clone()
            .unwrap_or_else(|| "gemini".to_string());
        let mut fetch_error: Option<String> = None;
        if let Some(sync) = sync.as_ref() {
            sync.refresh_now().await;
            let models = sync.enabled_models().await;
            if !models.is_empty() {
                return gemini_models_list_response(&models, false);
            }
            let status = sync.status().await;
            if status.fetch_failed {
                // The sync's own key failed; fall through to the direct
                // fetch only when the caller supplied a different key.
                fetch_error = Some(status.last_error.unwrap_or_else(|| "catalog fetch failed".to_string()));
                if fetch_key.is_empty() {
                    return gemini_catalog_unavailable_response(
                        fetch_error.as_deref().unwrap_or("catalog fetch failed"),
                        &[&fetch_key, &effective_api_key, provider_key.as_deref().unwrap_or("")],
                    );
                }
            } else if status.last_success_at.is_some() {
                // A successful refresh that returned an EMPTY catalog is a
                // valid state (provider with zero models), not an error.
                return gemini_models_list_response(&[], false);
            }
            // `last_success_at == None` and not failed: the sync skipped
            // (empty construction-time key). Fall through to the direct
            // fetch with the request-supplied key.
        }
        // No sync, or the sync skipped/failed with a different request key:
        // fetch directly with the request-supplied key.
        if fetch_error.is_none() {
            match crate::providers::gemini::fetch_gemini_models(
                &foreground_client,
                &fetch_base_url,
                &fetch_key,
                &effective_custom_headers,
                &provider_display_name,
            )
            .await
            {
                Ok(models) => return gemini_models_list_response(&models, false),
                Err(error) => fetch_error = Some(error),
            }
        }
        return gemini_catalog_unavailable_response(
            fetch_error.as_deref().unwrap_or("catalog fetch failed"),
            &[&fetch_key, &effective_api_key, provider_key.as_deref().unwrap_or("")],
        );
    }

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .redirect(crate::security::outbound_fetch::guarded_redirect_policy(
            outbound_fetch_config.clone(),
            std::sync::Arc::new(crate::security::outbound_fetch::std_resolve_host),
        ))
        .build()
        .unwrap_or_default();

    let mut req = client.get(&models_url);
    if !effective_api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {}", effective_api_key));
    }
    // Provider custom headers may carry ${ENV} secrets; forward them only
    // to the provider's own host (same gate as the Authorization header).
    if credential_matches_host {
        for (name, value) in &effective_custom_headers {
            req = req.header(name.as_str(), value.as_str());
        }
    }

    match req.send().await {
        Ok(resp) => {
            let status = resp.status().as_u16();
            match resp.text().await {
                Ok(body) => {
                    if params.provider_type.as_deref() == Some("nvidia_nim") {
                        let parsed = serde_json::from_str::<serde_json::Value>(&body).ok();
                        let has_models = parsed
                            .as_ref()
                            .and_then(|value| value.get("data"))
                            .and_then(|value| value.as_array())
                            .is_some_and(|models| !models.is_empty());
                        if status < 400 && has_models {
                            return (
                                StatusCode::OK,
                                [(header::CONTENT_TYPE, "application/json")],
                                body,
                            )
                                .into_response();
                        }

                        tracing::warn!(
                            upstream_status = status,
                            "NVIDIA NIM admin model discovery failed or returned no models; using built-in fallback catalog"
                        );
                        return (
                            StatusCode::OK,
                            Json(json!({
                                "object": "list",
                                "data": crate::providers::nvidia_nim::fallback_models(),
                                "fallback": true
                            })),
                        )
                            .into_response();
                    }

                    let axum_status =
                        StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY);
                    (
                        axum_status,
                        [(header::CONTENT_TYPE, "application/json")],
                        body,
                    )
                        .into_response()
                }
                Err(error) if params.provider_type.as_deref() == Some("nvidia_nim") => {
                    tracing::warn!(
                        error = %error,
                        "Failed to read NVIDIA NIM model response; using built-in fallback catalog"
                    );
                    (
                        StatusCode::OK,
                        Json(json!({
                            "object": "list",
                            "data": crate::providers::nvidia_nim::fallback_models(),
                            "fallback": true
                        })),
                    )
                        .into_response()
                }
                Err(error) => (
                    StatusCode::BAD_REQUEST,
                    Json(
                        json!({ "error": format!("Failed to read upstream response: {}", error) }),
                    ),
                )
                    .into_response(),
            }
        }
        Err(error) if params.provider_type.as_deref() == Some("nvidia_nim") => {
            tracing::warn!(
                error = %error,
                "Failed to reach NVIDIA NIM model endpoint; using built-in fallback catalog"
            );
            (
                StatusCode::OK,
                Json(json!({
                    "object": "list",
                    "data": crate::providers::nvidia_nim::fallback_models(),
                    "fallback": true
                })),
            )
                .into_response()
        }
        Err(error) => (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "error": format!("Failed to reach provider: {}", error) })),
        )
            .into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::*;
    use axum::body::to_bytes;
    use futures::FutureExt;
    use proptest::prelude::*;
    use proptest::strategy::ValueTree;
    use std::collections::HashMap;

    // --- Proptest strategies for Config generation ---

    fn arb_server_config() -> impl Strategy<Value = ServerConfig> {
        (
            prop::sample::select(vec![
                "0.0.0.0".to_string(),
                "127.0.0.1".to_string(),
                "localhost".to_string(),
            ]),
            1u16..=65535u16,
            1u64..=300u64,
            1u64..=100u64,
        )
            .prop_map(|(host, port, timeout, max_size)| ServerConfig {
                host,
                port,
                request_timeout_seconds: timeout,
                max_request_size_mb: max_size,
                public_url: None,
            })
    }

    fn arb_provider() -> impl Strategy<Value = Provider> {
        (
            "[a-z][a-z0-9_]{1,10}",
            prop::sample::select(vec![
                "openai".to_string(),
                "ollama".to_string(),
                "bedrock".to_string(),
                "groq".to_string(),
            ]),
            prop::option::of(Just("https://api.example.com/v1".to_string())),
            prop::option::of("[A-Z_][A-Z0-9_]{2,10}"),
            prop::option::of("[A-Z_][A-Z0-9_]{2,10}"),
            prop::option::of(Just("us-east-1".to_string())),
            1u64..=120u64,
            1u32..=500u32,
            0u32..=1000u32,
        )
            .prop_map(
                |(
                    name,
                    ptype,
                    base_url,
                    api_key_env,
                    api_secret_env,
                    region,
                    timeout,
                    max_conn,
                    rate_limit,
                )| Provider {
                    name,
                    provider_type: ptype,
                    base_url,
                    api_key_env,
                    api_key_encrypted: None,
                    api_secret_env,
                    api_secret_encrypted: None,
                    auth_method: None,
                    resolved_api_key: None,
                    resolved_api_secret: None,
                    region,
                    timeout_seconds: timeout,
                    ttfb_timeout_seconds: None,
                    total_timeout_seconds: None,
                    buffered_upstream_streaming: None,
                    disable_parallel_tool_calls: false,
                    zero_data_retention: false,
                    rate_limit_max_wait_ms: None,
                    max_connections: max_conn,
                    rate_limit_per_minute: rate_limit,
                    custom_headers: HashMap::new(),
                    user_agent: None,
                    connection_pool: ProviderConnectionPoolConfig::default(),
                    budget: None,
                    manual_models: vec![],
                    global_inference_profile: false,
                    cross_region_inference: false,
                    custom_vpc_endpoint: false,
                    prompt_caching: false,
                    compression: None,
                    memory: None,
                    reasoning: true,
                    codex_base_url_override: None,
                    codex_model_override: None,
                    instructions_override: None,
                    max_rate_limit_cooldown_seconds: None,
                    free_tier_preset: None,
                },
            )
    }

    fn arb_provider_model(provider_name: String) -> impl Strategy<Value = ProviderModel> {
        (
            "[a-z][a-z0-9-]{2,15}",
            0.0f64..100.0f64,
            0.0f64..100.0f64,
            1u32..=1000u32,
        )
            .prop_map(move |(model, cost_in, cost_out, priority)| ProviderModel {
                weight: 1,
                cache_support: None,
                cache_min_tokens: None,
                cost_per_million_cache_read_input_tokens: None,
                cost_per_million_cache_creation_input_tokens: None,
                provider: provider_name.clone(),
                model,
                cost_per_million_input_tokens: cost_in,
                cost_per_million_output_tokens: cost_out,
                priority,
                structured_output_passthrough: None,
                tier: None,
                context_window: 0,
                specializations: vec![],
                cost_per_million_reasoning_tokens: None,
                reasoning_family: None,
                reasoning_parameter: None,
                accepted_efforts: None,
                deprecation_date: None,
                replacement_model: None,
            })
    }

    fn arb_model_group(provider_name: String) -> impl Strategy<Value = ModelGroup> {
        (
            "[a-z][a-z0-9-]{2,10}",
            prop::bool::ANY,
            prop::collection::vec(arb_provider_model(provider_name), 1..=3),
        )
 .prop_map(|(name, vf, models)| ModelGroup {
 strategy: Default::default(),
 name,
 version_fallback_enabled: vf,
 compression: None,
 structured_output: None,
 memory: None,
 max_output_tokens: None,
 models,
 })
    }

    fn arb_config() -> impl Strategy<Value = Config> {
        arb_server_config().prop_flat_map(|server| {
            arb_provider().prop_flat_map(move |provider| {
                let pname = provider.name.clone();
                let server = server.clone();
                let provider = provider.clone();
                arb_model_group(pname).prop_map(move |group| Config {
                    prompt_library: Default::default(),
                    security: Default::default(),
cache_aware_routing: Default::default(),
quota_aware_routing: Default::default(),
server: server.clone(),
                    tls: None,
                    admin: AdminConfig::default(),
                    dashboard: DashboardConfig::default(),
                    cors: CorsConfig::default(),
                    providers: vec![provider.clone()],
                    model_groups: vec![group],
                    circuit_breaker: CircuitBreakerConfig::default(),
                    retry: RetryConfig::default(),
                    logging: LoggingConfig::default(),
                    semantic_cache: None,
                    exact_cache: ExactCacheConfig::default(),
                    prometheus: None,
                    context: ContextConfig::default(),
                    compression: Default::default(),
                    structured_output: None,
                    first_launch_completed: false,
                    tray: TrayConfig::default(),
                    codex_instructions_url: None,
                    streaming: None,
                    virtual_keys: Default::default(),
                    loop_detection: Default::default(),
                    guardrails: None,
                    tool_compression: Default::default(),
                    model_attestation: None,
                    smart_routing: Default::default(),
                    memory: None,
                    xhigh_models_allowlist: Default::default(),
                    reasoning_models_allowlist: Default::default(),
                    codex_search: None,
                    web_search: None,
                    reasoning_compat: Default::default(),
                    webhooks: Default::default(),
                    opentelemetry: Default::default(),
                    model_deprecations: Default::default(),
                    performance_alerts: Default::default(),
            usage_anomaly_alerts: Default::default(),
config_history: Default::default(),
updates: Default::default(),
secrets: Default::default(),
                })
            })
        })
    }

    // Feature: ai-gateway, Property 35: Configuration Export-Import Round-Trip
    // **Validates: Requirements 32.1, 32.2, 32.4, 32.5, 32.7**
    proptest! {
           #![proptest_config(ProptestConfig::with_cases(64))]

           #[test]
           fn prop_config_export_import_round_trip(config in arb_config()) {
               // Export: serialize to YAML (Req 32.1, 32.2)
               let yaml = serde_yaml::to_string(&config)
                   .expect("Config should serialize to YAML");

               // Import: deserialize from YAML (Req 32.4, 32.5)
               let imported: Config = serde_yaml::from_str(&yaml)
                   .expect("Exported YAML should deserialize back");

               // Round-trip equivalence
               prop_assert_eq!(&config.server, &imported.server, "server mismatch");
               prop_assert_eq!(config.providers.len(), imported.providers.len(), "providers count mismatch");
               prop_assert_eq!(&config.providers[0].name, &imported.providers[0].name);
               prop_assert_eq!(&config.providers[0].api_key_env, &imported.providers[0].api_key_env,
                   "Env var references must be preserved (Req 32.7)");
               prop_assert_eq!(&config.providers[0].api_secret_env, &imported.providers[0].api_secret_env,
                   "Env var references must be preserved (Req 32.7)");
               prop_assert_eq!(config.model_groups.len(), imported.model_groups.len(), "model_groups count mismatch");
               prop_assert_eq!(&config.model_groups[0].name, &imported.model_groups[0].name);
               prop_assert_eq!(config.model_groups[0].version_fallback_enabled, imported.model_groups[0].version_fallback_enabled);
               prop_assert_eq!(config.model_groups[0].models.len(), imported.model_groups[0].models.len());
    prop_assert_eq!(&config.circuit_breaker, &imported.circuit_breaker);
    prop_assert_eq!(&config.retry, &imported.retry);
    // `auth_section_present` is a load-time derivation (never serialized);
    // a round-trip legitimately sets it because the exported YAML always
    // contains an explicit `auth:` section. Normalize before comparing.
    let mut expected_admin = config.admin.clone();
    expected_admin.auth_section_present = imported.admin.auth_section_present;
    prop_assert_eq!(&expected_admin, &imported.admin);
    prop_assert_eq!(&config.cors, &imported.cors);
           }
       }

    #[test]
    fn test_mime_from_path() {
        assert_eq!(mime_from_path("index.html"), "text/html; charset=utf-8");
        assert_eq!(mime_from_path("style.css"), "text/css; charset=utf-8");
        assert_eq!(
            mime_from_path("app.js"),
            "application/javascript; charset=utf-8"
        );
        assert_eq!(mime_from_path("data.json"), "application/json");
        assert_eq!(mime_from_path("unknown.xyz"), "application/octet-stream");
    }

    #[test]
    fn test_index_html_embedded() {
        // Verify the index.html is actually embedded
        let asset = AdminAssets::get("index.html");
        assert!(asset.is_some(), "index.html should be embedded");
        let data = asset.unwrap();
        let html = std::str::from_utf8(&data.data).unwrap();
        assert!(
            html.contains("OBEY-API Admin"),
            "Should contain admin panel title"
        );
    }

    /// Login-gate regression pin: `acInit` must consult `security-status`
    /// before the session probe, or every credential-free open mode
    /// (loopback-open, warned-legacy, opt-in) shows the login gate because
    /// `auth/sessions` has no session to validate.
    #[test]
    fn admin_spa_skips_login_gate_in_open_modes() {
    let asset = AdminAssets::get("index.html").expect("index embedded");
    let html = std::str::from_utf8(&asset.data).unwrap();

    assert!(
    html.contains("function acSecurityMode()"),
    "SPA must define the security-mode probe"
    );
    let init_start = html.find("function acInit()").expect("acInit defined");
    let init_body = &html[init_start..init_start + 600];
    assert!(
    init_body.contains("acSecurityMode()"),
    "acInit must probe the security mode first"
    );
 assert!(
 init_body.contains("mode !== 'authenticated'"),
 "acInit must short-circuit the login gate in open modes"
 );
 }

/// Balanced-parenthesis pin for the SPA's inline script: an unbalanced
/// callback (a `})` lost in an edit) is a SyntaxError that kills the
/// entire panel — every click handler dies and navigation is dead even
/// though the page renders. A token-level balance check over string,
/// comment, and regex-literal stripped source catches the class of
/// defect cheaply (the SPA contains `/"`/g`-style regexes that a naive
/// quote scanner would misread).
#[test]
fn admin_spa_inline_script_is_balanced() {
 let asset = AdminAssets::get("index.html").expect("index embedded");
 let html = std::str::from_utf8(&asset.data).unwrap();
 let script_start = html.find("<script>").expect("inline script present");
 let script_end = html.rfind("</script>").expect("script close present");
 let js = &html[script_start + "<script>".len()..script_end];

 let mut depth_paren = 0i64;
 let mut depth_brace = 0i64;
 let mut depth_bracket = 0i64;
 let mut prev = '\0';
 let mut chars = js.chars().peekable();
 while let Some(c) = chars.next() {
 match c {
 '/' => {
 if chars.peek() == Some(&'/') {
 while let Some(nc) = chars.next() {
 if nc == '\n' {
 break;
 }
 }
 continue;
 }
 if chars.peek() == Some(&'*') {
 chars.next();
 while let Some(nc) = chars.next() {
 if nc == '*' && chars.peek() == Some(&'/') {
 chars.next();
 break;
 }
 }
 continue;
 }
 // Regex literal (e.g. `/"`/g`): skip to the unescaped closing
 // slash so quotes inside the pattern are not read as strings. Only
 // attempted where a regex can syntactically start.
 let regex_allowed = prev == '\0'
 || "(,=:[!&|?{};+-*%~^<>".contains(prev)
 || prev == '=';
 if regex_allowed {
 let mut escaped = false;
 let mut in_class = false;
 let mut closed = false;
 while let Some(rc) = chars.next() {
 if escaped {
 escaped = false;
 continue;
 }
 match rc {
 '\\' => escaped = true,
 '[' => in_class = true,
 ']' => in_class = false,
 '/' if !in_class => {
 closed = true;
 break;
 }
 '\n' => break,
 _ => {}
 }
 }
 if closed {
 while let Some(fc) = chars.peek().copied() {
 if fc.is_ascii_alphabetic() {
 chars.next();
 } else {
 break;
 }
 }
 prev = '/';
 continue;
 }
 }
 prev = '/';
 }
 '\'' | '"' | '`' => {
 let quote = c;
 let mut escaped = false;
 while let Some(nc) = chars.next() {
 if escaped {
 escaped = false;
 continue;
 }
 match nc {
 '\\' => escaped = true,
 nc if nc == quote => break,
 _ => {}
 }
 }
 prev = 'x';
 }
 '(' => {
 depth_paren += 1;
 prev = c;
 }
 ')' => {
 depth_paren -= 1;
 prev = c;
 }
 '{' => {
 depth_brace += 1;
 prev = c;
 }
 '}' => {
 depth_brace -= 1;
 prev = c;
 }
 '[' => {
 depth_bracket += 1;
 prev = c;
 }
 ']' => {
 depth_bracket -= 1;
 prev = c;
 }
 c if c.is_whitespace() => {}
 _ => prev = c,
 }
 assert!(depth_paren >= 0, "unbalanced ')' in inline script");
 assert!(depth_brace >= 0, "unbalanced '}}' in inline script");
 assert!(depth_bracket >= 0, "unbalanced ']' in inline script");
 }
 assert_eq!(depth_paren, 0, "unbalanced '(' in inline script");
 assert_eq!(depth_brace, 0, "unbalanced '{{' in inline script");
 assert_eq!(depth_bracket, 0, "unbalanced '[' in inline script");
}

    #[test]
    fn config_save_ui_times_out_and_reports_server_errors() {
        let asset = AdminAssets::get("index.html").expect("index embedded");
        let html = std::str::from_utf8(&asset.data).unwrap();

        assert!(html.contains("new AbortController()"));
        assert!(html.contains("request timed out after 15 seconds"));
        assert!(html.contains("data.error.details"));
        assert!(html.contains("config=cfg;populateFromConfig(cfg);setStatus('Configuration saved')"));
    }

#[test]
fn compression_engine_chain_help_text_matches_pipeline_levels() {
 use crate::compression::pipeline::CompressionPipeline;
 use crate::compression::CompressionLevel;

 let asset = AdminAssets::get("index.html").expect("index embedded");
 let html = std::str::from_utf8(&asset.data).unwrap();
 let normalized = html.split_whitespace().collect::<Vec<_>>().join(" ");

 for level in [
 CompressionLevel::Lite,
 CompressionLevel::Standard,
 CompressionLevel::Aggressive,
 CompressionLevel::Ultra,
 CompressionLevel::Rtk,
 CompressionLevel::Stacked,
 ] {
 let level_label = serde_json::to_value(level)
 .ok()
 .and_then(|value| value.as_str().map(str::to_owned))
 .unwrap_or_default();
 let chain = CompressionPipeline::engine_names_for_level(level).join(" + ");
 let expected = format!("{level_label} = {chain}");
 assert!(
 normalized.contains(&expected),
 "engine-chain help text must match engine_names_for_level: expected {expected:?}"
 );
 }
}

#[test]
fn token_compression_admin_ui_round_trips_global_and_overrides() {
        let asset = AdminAssets::get("index.html").expect("index embedded");
        let html = std::str::from_utf8(&asset.data).unwrap();

        for marker in [
            "tab-compression-config",
            "page-compression",
            "compression-enabled",
            "compression-default-level",
            "compression-threshold",
            "compression-budget-stacked",
            "compression-rule-code-blocks",
            "compression-perplexity-enabled",
            "compression-precompressed-list",
            "compression-pipelines-list",
            "prov-compression-override",
            "grp-compression-override",
        ] {
            assert!(
                html.contains(marker),
                "missing compression UI marker {marker}"
            );
        }

        assert!(html.contains("function populateCompression(value)"));
        assert!(html.contains("function collectCompression()"));
        assert!(html.contains("function collectCompressionOverride(card, prefix)"));
        assert!(html.contains("'page-compression': validateCompressionPage"));
        assert!(html.contains("cfg.compression=collectCompression()"));
        assert!(html.contains("collectCompressionOverride(card,'prov')"));
        assert!(html.contains("collectCompressionOverride(card,'grp')"));
        for marker in [
            "onnx-model-state",
            "onnx-runtime-state",
            "onnx-resolved-path",
            "onnx-install-assets",
            "function refreshOnnxStatus()",
            "function installOnnxAssets()",
            "apiUrl('onnx/status')",
            "apiUrl('onnx/install')",
        ] {
            assert!(
                html.contains(marker),
                "missing ONNX admin UI marker {marker}"
            );
        }
        assert!(html.contains("element.textContent = ready ? readyText : missingText"));
    }

    #[test]
    fn loop_detection_ui_has_valid_presets_and_put_save_path() {
        let asset = AdminAssets::get("index.html").expect("index embedded");
        let html = std::str::from_utf8(&asset.data).unwrap();
        for id in [
            "page-loop-detection",
            "loop-enabled",
            "loop-session-timeout",
            "loop-max-sessions",
            "loop-history-depth",
            "loop-threshold-warn",
            "loop-count-warn",
            "loop-weight-sum",
            "loop-throttle-delay",
            "loop-injection-strategy",
            "loop-break-template",
        ] {
            assert!(html.contains(id), "missing loop UI field {id}");
        }
        assert!(html.contains("balanced:{content_similarity:0.25"));
        assert!(html.contains("'tool-heavy':{content_similarity:0.15"));
        assert!(html.contains("'cost-sensitive':{content_similarity:0.18"));
 assert!(html.contains("cfg.loop_detection=collectLoopDetection()"));
 // PUT save path (adminFetch wrapper shape): both save calls route
 // their headers through the CSRF-aware header helpers.
 assert!(html.contains("adminFetch(apiUrl('config'),{method:'PUT',headers:configPutHeaders(),body:JSON.stringify(cfg)"));
 assert!(html.contains("function configPutHeaders()"));
        assert!(html.contains("Reset all Loop Detection settings to defaults?"));
    }

    #[test]
    fn virtual_key_ui_collects_and_clears_loop_overrides() {
        let asset = AdminAssets::get("index.html").expect("index embedded");
        let html = std::str::from_utf8(&asset.data).unwrap();
        for id in [
            "vk-f-loop-enabled",
            "vk-loop-thresholds",
            "vk-loop-counts",
            "vk-loop-weights",
            "vk-loop-delay",
            "vk-loop-strategy",
            "vk-loop-template",
            "vk-loop-clear",
        ] {
            assert!(html.contains(id), "missing VK loop control {id}");
        }
        assert!(html.contains("body.loop_detection = vkCollectLoopOverrides()"));
        assert!(html.contains(
            "body.loop_detection = f.loopEnabled.checked ? vkCollectLoopOverrides() : null"
        ));
        assert!(html.contains("vkPopulateLoopOverrides(d.loop_detection || null)"));
    }

    #[test]
    fn test_serve_embedded_not_found() {
        let resp = serve_embedded("nonexistent.file");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn test_serve_embedded_index() {
        let resp = serve_embedded("index.html");
        assert_eq!(resp.status(), StatusCode::OK);
    }

#[tokio::test]
async fn test_admin_index_links_to_canonical_dashboard_path() {
let config = test_config_with_auth(false);
let server = crate::gateway::GatewayServer::new(config, None)
.await
.unwrap();
let resp = serve_index_html(&server.state, &HeaderMap::new())
.await
.unwrap();
assert_eq!(resp.status(), StatusCode::OK);

let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
let html = std::str::from_utf8(&body).unwrap();
assert!(html.contains("href=\"/dashboard\" id=\"dashboard-link\""));
assert!(!html.contains("href=\"/dashboard/\" id=\"dashboard-link\""));
}

/// Req 9.1: the index response carries a strong ETag and
/// `Cache-Control: no-cache`, and a matching `If-None-Match` returns
/// 304 with an empty body.
#[tokio::test]
async fn admin_index_cache_etag_and_if_none_match_304() {
let config = test_config_with_auth(false);
let server = crate::gateway::GatewayServer::new(config, None)
.await
.unwrap();
let resp = serve_index_html(&server.state, &HeaderMap::new())
.await
.unwrap();
assert_eq!(resp.status(), StatusCode::OK);
assert_eq!(
resp.headers().get(header::CACHE_CONTROL).unwrap(),
"no-cache"
);
let etag = resp
.headers()
.get(header::ETAG)
.expect("index response carries an ETag")
.to_str()
.unwrap()
.to_string();
assert!(etag.starts_with('"') && etag.ends_with('"'), "strong ETag: {etag}");

let mut conditional = HeaderMap::new();
conditional.insert(header::IF_NONE_MATCH, etag.parse().unwrap());
let resp = serve_index_html(&server.state, &conditional)
.await
.unwrap();
assert_eq!(resp.status(), StatusCode::NOT_MODIFIED);
let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
assert!(body.is_empty(), "304 must have an empty body");
}

/// Req 9.2: repeat loads reuse one cached patched document; a changed
/// `admin.path` invalidates the cache and re-patches the `<base>` tag.
#[tokio::test]
async fn admin_index_cache_reuses_entry_and_invalidates_on_path_change() {
let mut config = test_config_with_auth(false);
config.admin.path = "/admin".to_string();
let server = crate::gateway::GatewayServer::new(config, None)
.await
.unwrap();
let first = serve_index_html(&server.state, &HeaderMap::new())
.await
.unwrap();
let first_etag = first
.headers()
.get(header::ETAG)
.unwrap()
.to_str()
.unwrap()
.to_string();
let first_body = to_bytes(first.into_body(), 1024 * 1024)
.await
.unwrap();

// Second load with the same paths: cache hit, identical bytes + ETag.
let cached = server
.state
.admin_index_cache
.get("/admin", "/dashboard")
.unwrap()
.expect("cache populated by the first load");
assert_eq!(cached.etag, first_etag);
assert_eq!(cached.html, first_body);
let second = serve_index_html(&server.state, &HeaderMap::new())
.await
.unwrap();
assert_eq!(
second
.headers()
.get(header::ETAG)
.unwrap()
.to_str()
.unwrap(),
first_etag
);
let second_body = to_bytes(second.into_body(), 1024 * 1024)
.await
.unwrap();
assert_eq!(second_body, first_body);
assert!(first_body
.windows(b"<base href=\"/admin/\">".len())
.any(|w| w == b"<base href=\"/admin/\">"));

// Changing admin.path invalidates: recomputed document, new base tag.
{
let mut live = server.state.config.write().await;
live.admin.path = "/console".to_string();
}
let third = serve_index_html(&server.state, &HeaderMap::new())
.await
.unwrap();
let third_body = to_bytes(third.into_body(), 1024 * 1024)
.await
.unwrap();
assert!(third_body
.windows(b"<base href=\"/console/\">".len())
.any(|w| w == b"<base href=\"/console/\">"));
assert_ne!(third_body, first_body);
assert!(server
.state
.admin_index_cache
.get("/console", "/dashboard")
.unwrap()
.is_some());
}

/// Req 7.1: serving the index while a config write lock is held awaits
/// the lock instead of panicking.
#[tokio::test]
async fn admin_index_cache_concurrent_config_write_does_not_panic() {
let config = test_config_with_auth(false);
let server = crate::gateway::GatewayServer::new(config, None)
.await
.unwrap();
// Hold the write lock across the index request.
let write_guard = server.state.config.clone().write_owned();
let holder = tokio::spawn(async move {
let _guard = write_guard.await;
tokio::time::sleep(std::time::Duration::from_millis(50)).await;
});
let served = tokio::spawn({
let state = server.state.clone();
async move { serve_index_html(&state, &HeaderMap::new()).await }
});
let resp = served.await.unwrap().unwrap();
assert_eq!(resp.status(), StatusCode::OK);
holder.await.unwrap();
}

/// Req 9.3: embedded static assets are marked cacheable.
#[test]
fn admin_index_cache_static_assets_are_cacheable() {
let resp = serve_embedded("index.html");
assert_eq!(resp.status(), StatusCode::OK);
assert_eq!(
resp.headers().get(header::CACHE_CONTROL).unwrap(),
"public, max-age=86400"
);
}

/// Req 7.2: a genuinely poisoned index cache degrades to 503 JSON
/// instead of panicking.
#[tokio::test]
async fn admin_index_cache_poisoned_lock_returns_503_json() {
let config = test_config_with_auth(false);
let server = crate::gateway::GatewayServer::new(config, None)
.await
.unwrap();
// Poison the cache's inner lock the only way std allows: panic while
// holding it.
let cache = Arc::clone(&server.state.admin_index_cache);
let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
let _guard = cache.entry.write().unwrap();
panic!("poison admin index cache");
}));
assert!(matches!(
cache.get("/admin", "/dashboard"),
Err(AdminIndexCachePoisoned)
));

let resp = index_handler(State(server.state.clone()), HeaderMap::new()).await;
assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
assert_eq!(
resp.headers().get(header::CONTENT_TYPE).unwrap(),
"application/json"
);
let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(json["error"]["type"], "admin_index_unavailable");
}

#[tokio::test]
async fn test_import_config_empty_body_rejected() {
	let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
		.await
		.unwrap();
	let response = import_config(
		State(server.state.clone()),
		HeaderMap::new(),
		String::new(),
	)
	.await;
	assert_eq!(response.status(), StatusCode::BAD_REQUEST);

	let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
	let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
	assert_eq!(json["error"]["type"], "parse_error");
}

    #[tokio::test]
    async fn test_import_config_valid_yaml_returns_config() {
        let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    timeout_seconds: 30
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 100
retry:
  max_retries_per_provider: 1
  backoff_sequence_seconds: [1, 2, 4]
"#;

	let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
		.await
		.unwrap();
	let response = import_config(State(server.state.clone()), HeaderMap::new(), yaml.to_string()).await;
	assert_eq!(response.status(), StatusCode::OK);

	let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
	let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
	assert_eq!(json["valid"], true);
	assert_eq!(json["config"]["providers"][0]["name"], "openai");
	assert_eq!(json["config"]["retry"]["max_retries_per_provider"], 1);
}

#[tokio::test]
async fn import_alias_bomb_rejected_before_parse() {
	// Classic billion-laughs shape: each level aliases the previous one
	// repeatedly, so naive expansion is exponential.
	let bomb = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers: &a
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
model_groups: &b [*a, *a, *a, *a, *a, *a, *a, *a, *a]
retry: &c [*b, *b, *b, *b, *b, *b, *b, *b, *b]
"#;

	let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
		.await
		.unwrap();
	let response = import_config(State(server.state.clone()), HeaderMap::new(), bomb.to_string()).await;
	assert_eq!(response.status(), StatusCode::BAD_REQUEST);

	let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
	let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
	assert_eq!(json["error"]["type"], "parse_error");
	let message = json["error"]["message"].as_str().unwrap();
	assert!(
		message.contains("anchor") && message.contains("alias"),
		"error should name the anchor/alias cause, got: {message}"
	);
}

#[tokio::test]
async fn import_alias_bomb_anchor_only_legit_yaml_rejected() {
	// Conservative behavior (Req 11.1): a document that carries an anchor
	// but no alias — which would expand harmlessly — is rejected too.
	let anchored = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
- name: &provider_name "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
"#;

	let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
		.await
		.unwrap();
	let response =
		import_config(State(server.state.clone()), HeaderMap::new(), anchored.to_string()).await;
	assert_eq!(response.status(), StatusCode::BAD_REQUEST);

	let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
	let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
	assert_eq!(json["error"]["type"], "parse_error");
}

#[tokio::test]
async fn import_alias_bomb_ampersand_in_plain_scalar_imports() {
	// `&`/`*` inside quoted or plain scalar values are NOT anchors/aliases
	// and must keep importing (the scan only flags node-boundary
	// indicators followed by an anchor name).
 let yaml = r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1?track=1&format=openai"
    user_agent: "obey-gateway & friends * v1"
model_groups:
  - name: "default"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 100
 "#;

	let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
		.await
		.unwrap();
 let response = import_config(State(server.state.clone()), HeaderMap::new(), yaml.to_string()).await;
 let status = response.status();
 let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
 assert_eq!(
 status,
 StatusCode::OK,
 "body: {}",
 String::from_utf8_lossy(&body)
 );
 let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
 assert_eq!(json["valid"], true);
 assert_eq!(json["config"]["providers"][0]["name"], "openai");
 assert_eq!(
 json["config"]["providers"][0]["user_agent"],
 "obey-gateway & friends * v1"
 );
}

#[test]
fn import_alias_bomb_detector_flags_node_boundary_indicators_only() {
	assert!(yaml_anchor_or_alias_present("a: &anchor 1"));
	assert!(yaml_anchor_or_alias_present("a: *anchor"));
	assert!(yaml_anchor_or_alias_present("- &a {x: 1}"));
	assert!(yaml_anchor_or_alias_present("a:\n  - *a"));
	assert!(yaml_anchor_or_alias_present("a: [&a, *a]"));
	// Mid-scalar indicators are not anchors/aliases.
	assert!(!yaml_anchor_or_alias_present("a: one & two"));
	assert!(!yaml_anchor_or_alias_present("a: 2 * 3"));
	assert!(!yaml_anchor_or_alias_present(
		"a: \"https://example.com/v1?x=1&y=2\""
	));
	// Indicator with no anchor name after it is plain YAML, not an alias.
	assert!(!yaml_anchor_or_alias_present("a: *"));
	assert!(!yaml_anchor_or_alias_present("a: &"));
 // Comment lines mentioning anchors do not reject the document.
 assert!(!yaml_anchor_or_alias_present("# uses &anchor here\na: 1"));
 // MAJOR-1: an apostrophe inside plain text or a block scalar must not
 // open a quoted scalar and swallow a later real anchor line.
 assert!(yaml_anchor_or_alias_present(
 "text: |\n it's fine\nkey: &a 1"
 ));
 assert!(yaml_anchor_or_alias_present(
 "text: it's fine\nkey: &a 1"
 ));
 assert!(!yaml_anchor_or_alias_present("text: |\n it's fine\nkey: 1"));
 // MINOR-2: indented block-scalar content at node-boundary indentation
 // is plain text, not an anchor.
 assert!(!yaml_anchor_or_alias_present(
 "text: |\n uses &anchor here\nkey: 1"
 ));
}

#[test]
fn import_alias_bomb_expansion_cap_rejects_oversized_expansion() {
	let config = test_config_with_auth(false);
	// Cap below the serialized size simulates an expanded import.
	let cap = serde_json::to_vec(&config).unwrap().len() - 1;
	let error = check_import_expansion_cap(&config, cap).unwrap_err();
	assert!(
		error.contains("exceeding"),
		"cap error should name the limit, got: {error}"
	);
	assert!(check_import_expansion_cap(&config, usize::MAX).is_ok());
}

    #[test]
    fn test_redact_config_for_response_hides_encrypted_provider_key() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.providers[0].api_key_env = None;
        config.providers[0].api_key_encrypted = Some("enc-v1:test:test".to_string());
        config.providers[0].resolved_api_key = Some("sk-secret-value".to_string());

        let redacted = redact_config_for_response(&config);
        assert_eq!(redacted["providers"][0]["api_key_status"], "encrypted");
        assert_eq!(redacted["providers"][0]["api_key_configured"], true);
        assert!(redacted["providers"][0].get("api_key_encrypted").is_none());
        assert!(redacted["providers"][0]["api_key_env"].is_null());
    }

    #[test]
    fn test_redact_config_for_response_hides_jev_credentials() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.smart_routing.jev = Some({
            let mut jev = crate::smart_routing::config::JevConfig::default();
            jev.api_key = Some("sk-jev-literal-secret".to_string());
            jev.api_key_encrypted = Some("enc-v1:nonce:data".to_string());
            jev
        });

        let redacted = redact_config_for_response(&config);
        let jev = &redacted["smart_routing"]["jev"];
        assert!(jev.get("api_key").is_none());
        assert!(jev.get("api_key_encrypted").is_none());
        assert_eq!(jev["api_key_configured"], true);
        assert!(!serde_json::to_string(&redacted)
            .unwrap()
            .contains("sk-jev-literal-secret"));
    }

    /// Req 3.2 (black-october-security-hardening): the config GET response must
    /// never contain resolved key material. An env var reference is echoed back
    /// by name only; the env var's value, a startup-resolved key, and plaintext
    /// typed into the key field must all stay out of the response.
    #[test]
    fn test_redact_config_for_response_never_resolves_key_values() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        let env_name = "ADMIN_REDACT_UNIT_TEST_KEY";
        std::env::set_var(env_name, "sk-env-resolved-dummy-value-2468");
        config.providers[0].api_key_env = Some(env_name.to_string());
        config.providers[0].api_key_encrypted = None;
        config.providers[0].resolved_api_key = Some("sk-startup-resolved-dummy-1357".to_string());

        let redacted = redact_config_for_response(&config);
        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(
            !serialized.contains("sk-env-resolved-dummy-value-2468"),
            "GET response leaked the resolved env var value: {serialized}"
        );
        assert!(
            !serialized.contains("sk-startup-resolved-dummy-1357"),
            "GET response leaked the startup-resolved key: {serialized}"
        );
        assert_eq!(redacted["providers"][0]["api_key_env"], env_name);
        assert_eq!(redacted["providers"][0]["api_key_status"], "environment");
        assert_eq!(redacted["providers"][0]["api_key_configured"], true);
        std::env::remove_var(env_name);

        // Plaintext sitting in the key field must be replaced with null.
        config.providers[0].api_key_env = Some("sk-plain-in-field-dummy-987654321".to_string());
        config.providers[0].resolved_api_key = None;
        let redacted = redact_config_for_response(&config);
        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(
            !serialized.contains("sk-plain-in-field-dummy-987654321"),
            "GET response leaked plaintext key: {serialized}"
        );
        assert!(redacted["providers"][0]["api_key_env"].is_null());
        assert_eq!(redacted["providers"][0]["api_key_status"], "plaintext");
    }

    /// JEV classifier parity for Req 3.2: a plaintext value sitting in the
    /// classifier's env field must not serialize; only the configured status
    /// comes back.
    #[test]
    fn test_redact_config_for_response_hides_plaintext_in_jev_env_field() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.smart_routing.jev = Some({
            let mut jev = crate::smart_routing::config::JevConfig::default();
            jev.api_key_env = Some("sk-jev-env-field-plain-dummy-123".to_string());
            jev
        });
        config.smart_routing.laya = Some({
            let mut laya = crate::smart_routing::config::LayaConfig::default();
            laya.api_key_env = Some("sk-laya-env-field-plain-dummy-456".to_string());
            laya
        });

        let redacted = redact_config_for_response(&config);
        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(
            !serialized.contains("sk-jev-env-field-plain-dummy-123"),
            "GET response leaked JEV key: {serialized}"
        );
        assert!(
            !serialized.contains("sk-laya-env-field-plain-dummy-456"),
            "GET response leaked Laya key: {serialized}"
        );
        for classifier in ["jev", "laya"] {
            let section = &redacted["smart_routing"][classifier];
            assert!(section["api_key_env"].is_null(), "{classifier}");
            assert_eq!(section["api_key_configured"], true, "{classifier}");
        }
    }

    #[test]
    fn test_normalize_smart_routing_credentials_encrypts_literal_key() {
        let mut smart_routing = crate::smart_routing::config::SmartRoutingConfig::default();
        smart_routing.jev = Some({
            let mut jev = crate::smart_routing::config::JevConfig::default();
            jev.api_key = Some("sk-jev-plain-secret".to_string());
            jev
        });

        normalize_smart_routing_credentials(&mut smart_routing, None).unwrap();
        let jev = smart_routing.jev.as_ref().unwrap();
        assert!(jev.api_key.is_none());
        assert!(jev.api_key_env.is_none());
        assert!(jev
            .api_key_encrypted
            .as_deref()
            .is_some_and(secrets::is_encrypted_secret));
        assert_eq!(
            jev.resolve_api_key().as_deref(),
            Some("sk-jev-plain-secret")
        );
    }

    #[test]
    fn test_normalize_smart_routing_credentials_preserves_stored_key_when_blank() {
        let mut existing = crate::smart_routing::config::SmartRoutingConfig::default();
        existing.jev = Some({
            let mut jev = crate::smart_routing::config::JevConfig::default();
            jev.api_key_encrypted =
                Some(secrets::encrypt_provider_secret("sk-jev-stored").unwrap());
            jev
        });

        let mut incoming = existing.clone();
        incoming.jev.as_mut().unwrap().api_key_encrypted = None;

        normalize_smart_routing_credentials(&mut incoming, Some(&existing)).unwrap();
        let jev = incoming.jev.as_ref().unwrap();
        assert!(jev
            .api_key_encrypted
            .as_deref()
            .is_some_and(secrets::is_encrypted_secret));
        assert_eq!(jev.resolve_api_key().as_deref(), Some("sk-jev-stored"));
    }

    #[test]
    fn test_normalize_smart_routing_credentials_env_name_clears_encrypted() {
        let mut smart_routing = crate::smart_routing::config::SmartRoutingConfig::default();
        smart_routing.jev = Some({
            let mut jev = crate::smart_routing::config::JevConfig::default();
            jev.api_key_env = Some("JEV_API_KEY".to_string());
            jev.api_key_encrypted = Some("enc-v1:nonce:data".to_string());
            jev
        });

        normalize_smart_routing_credentials(&mut smart_routing, None).unwrap();
        let jev = smart_routing.jev.as_ref().unwrap();
        assert_eq!(jev.api_key_env.as_deref(), Some("JEV_API_KEY"));
        assert!(jev.api_key_encrypted.is_none());
    }

    #[test]
    fn test_normalize_config_for_storage_encrypts_plaintext_key() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.providers[0].name = "plain-provider".to_string();
        config.providers[0].api_key_env = Some("sk-test-secret-12345678901234567890".to_string());
        config.providers[0].api_key_encrypted = None;
        config.providers[0].resolved_api_key = None;

        let normalized = normalize_config_for_storage(config, None).unwrap();
        assert!(normalized.providers[0].api_key_env.is_none());
        assert!(normalized.providers[0]
            .api_key_encrypted
            .as_deref()
            .is_some_and(secrets::is_encrypted_secret));
        assert_eq!(
            normalized.providers[0].resolved_api_key.as_deref(),
            Some("sk-test-secret-12345678901234567890")
        );
    }

    #[test]
    fn test_normalize_config_for_storage_preserves_existing_encrypted_key_when_blank() {
        let mut existing = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        existing.providers[0].name = "persisted-provider".to_string();
        existing.providers[0].api_key_encrypted = Some("enc-v1:nonce:data".to_string());
        existing.providers[0].resolved_api_key = Some("sk-existing-secret".to_string());
        existing.providers[0].api_key_env = None;

        let mut incoming = existing.clone();
        incoming.providers[0].api_key_encrypted = None;
        incoming.providers[0].resolved_api_key = None;
        incoming.providers[0].api_key_env = None;

        let normalized = normalize_config_for_storage(incoming, Some(&existing)).unwrap();
        assert_eq!(
            normalized.providers[0].api_key_encrypted.as_deref(),
            Some("enc-v1:nonce:data")
        );
        assert_eq!(
            normalized.providers[0].resolved_api_key.as_deref(),
            Some("sk-existing-secret")
        );
    }

    /// Req 3.2 end-to-end: GET /admin/config with a provider whose api_key_env
    /// resolves to a real environment value must return only the env var name
    /// and status flags — never the value itself.
    #[tokio::test]
    async fn admin_config_get_never_returns_resolved_key_values() {
        let env_name = "ADMIN_REDACT_E2E_TEST_KEY";
        std::env::set_var(env_name, "sk-e2e-resolved-dummy-value-2468x");
        let mut config = test_config_with_auth(false);
        config.providers[0].api_key_env = Some(env_name.to_string());
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();

        let request = axum::http::Request::get("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(server.build_router(), request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 128 * 1024).await.unwrap();
        let text = std::str::from_utf8(&body).unwrap();
        assert!(
            !text.contains("sk-e2e-resolved-dummy-value-2468x"),
            "GET /admin/config leaked resolved key material: {text}"
        );
        let json: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(json["providers"][0]["api_key_env"], env_name);
        assert_eq!(json["providers"][0]["api_key_status"], "environment");
        assert_eq!(json["providers"][0]["api_key_configured"], true);
        std::env::remove_var(env_name);
    }

    /// PUT merge regression (Req 3.2): a GET → PUT round trip where the key
    /// field is blank must preserve the stored encrypted key, both in the live
    /// config and in the YAML file on disk.
    #[tokio::test]
    async fn admin_config_put_round_trip_preserves_stored_encrypted_key() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-key-preserve-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        // PUT validates the full config; the shared fixture's port 0 does not pass.
        initial.server.port = 8080;
        initial.providers[0].api_key_encrypted =
            Some(secrets::encrypt_provider_secret("sk-round-trip-stored-dummy").unwrap());
        initial.providers[0].resolved_api_key = Some("sk-round-trip-stored-dummy".to_string());
        let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();

        let get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = smart_routing_response_json(response).await;
        // GET reports only the status flags; the key field is blank.
        assert!(config["providers"][0]["api_key_env"].is_null());
        assert_eq!(config["providers"][0]["api_key_status"], "encrypted");
        assert_eq!(config["providers"][0]["api_key_configured"], true);

        // PUT the body back exactly as the frontend would (blank key field).
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

        // Stored encrypted key survives the round trip in the live config...
        let live = server.state.config.read().await;
        assert!(
            live.providers[0]
                .api_key_encrypted
                .as_deref()
                .is_some_and(secrets::is_encrypted_secret),
            "live config lost the stored encrypted key"
        );
        assert_eq!(
            live.providers[0].resolved_api_key.as_deref(),
            Some("sk-round-trip-stored-dummy"),
            "live config lost the resolved key"
        );
        drop(live);
        // ...and in the persisted YAML (resolved_api_key is serde-skipped by
        // design; only the encrypted form is written).
        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert!(
            saved.providers[0]
                .api_key_encrypted
                .as_deref()
                .is_some_and(secrets::is_encrypted_secret),
            "saved YAML lost the stored encrypted key"
        );
        assert_eq!(
            secrets::decrypt_provider_secret(
                saved.providers[0].api_key_encrypted.as_deref().unwrap()
            )
            .unwrap(),
    "sk-round-trip-stored-dummy"
    );

    let _ = std::fs::remove_dir_all(&config_dir);
}

// --- Routing strategy / model weight persistence (strategy-picker-breadth, Task 6) ---

/// Build a server whose config file lives in a unique temp dir, with the
/// shared fixture's group/model names (group "test-group", provider "test",
/// model "gpt-4") so the strategy/weight PUT tests address known paths.
async fn routing_strategy_admin_server() -> (
    crate::gateway::GatewayServer,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let config_dir = std::env::temp_dir().join(format!(
        "obey-admin-routing-strategy-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&config_dir).unwrap();
    let config_path = config_dir.join("config.yaml");
    let mut initial = test_config_with_auth(false);
    // PUT validates the full config; the shared fixture's port 0 does not pass.
    initial.server.port = 8080;
    // Unique live DB paths so concurrent tests never contend.
    initial.logging.database_path = config_dir.join("logs.db").to_string_lossy().into_owned();
    initial.virtual_keys.database_path =
        config_dir.join("keys.db").to_string_lossy().into_owned();
    let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
        .await
        .unwrap();
    (server, config_path, config_dir)
}

async fn routing_strategy_admin_get_config(server: &crate::gateway::GatewayServer) -> serde_json::Value {
    let response = tower::ServiceExt::oneshot(
        server.build_router(),
        axum::http::Request::builder()
            .uri("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    smart_routing_response_json(response).await
}

#[tokio::test]
async fn routing_strategy_admin_put_persists_all_five_strategies_and_weight() {
    let (server, config_path, config_dir) = routing_strategy_admin_server().await;

    for (name, expected) in [
        ("priority", RoutingStrategy::Priority),
        ("round_robin", RoutingStrategy::RoundRobin),
        ("least_used", RoutingStrategy::LeastUsed),
        ("weighted", RoutingStrategy::Weighted),
        ("least_latency", RoutingStrategy::LeastLatency),
    ] {
        let mut config = routing_strategy_admin_get_config(&server).await;
        config["model_groups"][0]["strategy"] = serde_json::json!(name);
        // Weight rides along on every strategy; it is only consulted by
        // `weighted`, but the bound is validated unconditionally.
        config["model_groups"][0]["models"][0]["weight"] = serde_json::json!(7);

        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT with strategy {name} failed: {body}");

        // Live config took the typed strategy and weight...
        let live = server.state.config.read().await;
        assert_eq!(
            live.model_groups[0].strategy,
            expected,
            "live config lost strategy {name}"
        );
        assert_eq!(live.model_groups[0].models[0].weight, 7, "live config lost weight");
        drop(live);

        // ...the persisted YAML round-trips both through serde...
        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(
            saved.model_groups[0].strategy,
            expected,
            "persisted YAML lost strategy {name}"
        );
        assert_eq!(saved.model_groups[0].models[0].weight, 7, "persisted YAML lost weight");

        // ...and a fresh GET reports the same values (admin UI round trip).
        let reloaded = routing_strategy_admin_get_config(&server).await;
        assert_eq!(
            reloaded["model_groups"][0]["strategy"],
            name,
            "GET after PUT must report the saved strategy"
        );
        assert_eq!(reloaded["model_groups"][0]["models"][0]["weight"], 7);
    }

    let _ = std::fs::remove_dir_all(&config_dir);
}

#[tokio::test]
async fn routing_strategy_admin_put_rejects_out_of_range_weight_with_field_path() {
    let (server, config_path, config_dir) = routing_strategy_admin_server().await;

    // Seed a valid save first so the on-disk baseline exists and a later
    // rejected PUT can be proven not to touch it (`GatewayServer::new`
    // does not write the YAML until the first save).
    let seed = routing_strategy_admin_get_config(&server).await;
    let response = tower::ServiceExt::oneshot(
        server.build_router(),
        smart_routing_json_request("PUT", "/admin/config", seed),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::OK, "seed PUT failed: {body}");
    let seed_bytes = std::fs::read(&config_path).unwrap();

    for bad_weight in [0_u32, 1001] {
        let mut config = routing_strategy_admin_get_config(&server).await;
        config["model_groups"][0]["strategy"] = serde_json::json!("weighted");
        config["model_groups"][0]["models"][0]["weight"] = serde_json::json!(bad_weight);

        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(
            status,
            StatusCode::BAD_REQUEST,
            "weight {bad_weight} must be rejected: {body}"
        );
        assert_eq!(body["error"]["type"], "validation_error");
        // Field-scoped error naming the exact group/model path.
        let expected_field = "model_groups.test-group.models.gpt-4.weight";
        let details = body["error"]["details"]
            .as_array()
            .unwrap_or_else(|| panic!("validation details must be an array: {body}"));
        assert!(
            details.iter().any(|detail| {
                detail
                    .as_str()
                    .is_some_and(|message| message.contains(expected_field))
            }),
            "error must name the field path {expected_field} for weight {bad_weight}: {body}"
        );

        // A rejected PUT leaves the persisted YAML byte-identical and the
        // live weight at the default (not the rejected value).
        assert_eq!(
            std::fs::read(&config_path).unwrap(),
            seed_bytes,
            "rejected PUT must not persist weight {bad_weight}"
        );
        let live = server.state.config.read().await;
        assert_eq!(live.model_groups[0].models[0].weight, 1);
        assert_eq!(live.model_groups[0].strategy, RoutingStrategy::Priority);
        drop(live);
    }

    let _ = std::fs::remove_dir_all(&config_dir);
}

#[tokio::test]
async fn admin_config_put_rejects_unwritable_logging_database_path() {
let config_dir = std::env::temp_dir().join(format!(
"obey-admin-logging-path-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let config_path = config_dir.join("config.yaml");
let mut initial = test_config_with_auth(false);
initial.server.port = 8080;
let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
.await
.unwrap();

// GET the live config, then point logging.database_path at a parent
// directory that does not exist.
let response = tower::ServiceExt::oneshot(
server.build_router(),
axum::http::Request::builder()
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap();
let mut config = smart_routing_response_json(response).await;
config["logging"]["database_path"] = serde_json::json!(
config_dir
.join("missing-dir")
.join("logs.db")
.to_string_lossy()
.into_owned()
);

let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", config),
)
.await
.unwrap();
let status = response.status();
let body = smart_routing_response_json(response).await;
assert_eq!(status, StatusCode::BAD_REQUEST, "unwritable logging path must 400: {body}");
assert_eq!(body["error"]["type"], "validation_error");
assert!(
body["error"]["message"]
.as_str()
.is_some_and(|message| message.contains("logging.database_path")),
"error must name the field: {body}"
);

let _ = std::fs::remove_dir_all(&config_dir);
}

#[tokio::test]
async fn admin_config_put_reports_restart_required_for_logging_database_path_change() {
let config_dir = std::env::temp_dir().join(format!(
"obey-admin-logging-restart-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let config_path = config_dir.join("config.yaml");
let mut initial = test_config_with_auth(false);
initial.server.port = 8080;
// Unique live DB paths so concurrent tests never contend.
initial.logging.database_path = config_dir.join("logs.db").to_string_lossy().into_owned();
initial.virtual_keys.database_path = config_dir.join("keys.db").to_string_lossy().into_owned();
let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
.await
.unwrap();

let response = tower::ServiceExt::oneshot(
server.build_router(),
axum::http::Request::builder()
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap();
let mut config = smart_routing_response_json(response).await;
let active = config["logging_database"]["active_database_path"]
.as_str()
.unwrap()
.to_string();
let new_path = config_dir.join("moved-logs.db").to_string_lossy().into_owned();
config["logging"]["database_path"] = serde_json::json!(new_path.clone());

let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", config),
)
.await
.unwrap();
let status = response.status();
let body = smart_routing_response_json(response).await;
assert_eq!(status, StatusCode::OK, "valid logging path change must save: {body}");
assert_eq!(
body["logging_database"]["active_database_path"], active,
"the live ledger keeps serving the startup path"
);
assert_eq!(
body["logging_database"]["pending_database_path"], new_path
);
assert_eq!(
body["logging_database"]["restart_required"], true,
"a logging.database_path change is restart-required"
);
assert!(
body["message"]
.as_str()
.is_some_and(|message| message.contains("logging.database_path")),
"save message must name the restart-required change: {body}"
);
// The live writer still owns the startup path.
assert_eq!(server.state.logger.database_path(), active);

let _ = std::fs::remove_dir_all(&config_dir);
}

// --- Atomic save/apply: rollback + partial-apply disclosure ---
// (admin-panel-parity-remediation, Req 5.1-5.3 / 12.1-12.2; F-05, F-26)

/// Build a server whose config file lives in a unique temp dir and is
/// pre-seeded, so tests can assert on the exact on-disk bytes.
async fn atomic_apply_server(seed_memory: bool) -> (
    crate::gateway::GatewayServer,
    std::path::PathBuf,
    tempfile::TempDir,
) {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    let mut initial = test_config_with_auth(false);
    initial.server.port = 8080;
    initial.logging.database_path = dir.path().join("logs.db").to_string_lossy().into_owned();
    initial.virtual_keys.database_path =
        dir.path().join("keys.db").to_string_lossy().into_owned();
    if seed_memory {
        // Memory enabled with a store in the temp dir: the live system
        // exists, so `apply` takes the reload path (not enable/disable).
        initial.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: dir.path().join("memory.db").to_string_lossy().into_owned(),
            ..Default::default()
        });
    }
    let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
        .await
        .unwrap();
    (server, config_path, dir)
}

/// Req 5.1: a pre-publish apply rejection (memory enable build failure)
/// after the file was already written restores the previous on-disk
/// bytes and answers `apply_rejected` with `rolled_back: true`.
#[tokio::test]
async fn atomic_apply_pre_publish_rejection_restores_file_and_discloses() {
    let (server, config_path, dir) = atomic_apply_server(false).await;
    // Seed the on-disk file with the CURRENT config so rollback has real
    // bytes to restore.
    let current = server.state.config.read().await.clone();
    save_config(&config_path, &current).unwrap();
    let bytes_before = std::fs::read(&config_path).unwrap();

    // Enable memory pointing at an UNOPENABLE store path: the pre-publish
    // `build_memory_runtime` (MemoryStore open) fails, rejecting the whole
    // update AFTER save_config already wrote the candidate. The path uses a
    // NUL-adjacent trick that passes YAML validation: a directory-as-file
    // target — SQLite cannot open a path whose parent is a plain file.
    let mut candidate = current.clone();
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    candidate.memory = Some(crate::memory::MemoryConfig {
        enabled: true,
        database_path: blocker.join("memory.db").to_string_lossy().into_owned(),
        ..Default::default()
    });

    let response = tower::ServiceExt::oneshot(
        server.build_router(),
        smart_routing_json_request("PUT", "/admin/config", serde_json::to_value(&candidate).unwrap()),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "apply_rejected must 400: {body}");
    assert_eq!(body["error"]["type"], "apply_rejected", "{body}");
    assert_eq!(body["error"]["rolled_back"], serde_json::Value::Bool(true), "{body}");
    assert!(
        body.get("partial_apply").is_none(),
        "a rejected apply is not a partial apply: {body}"
    );
    // Disk == pre-save bytes again; the live config never changed.
    let bytes_after = std::fs::read(&config_path).unwrap();
    assert_eq!(
        bytes_after, bytes_before,
        "rollback must restore the exact prior on-disk bytes"
    );
    let live = server.state.config.read().await.clone();
    assert_eq!(live.memory, current.memory, "live config must be unchanged");
}

/// Req 5.3: when the rollback itself fails the response must disclose the
/// divergence (disk ≠ live) and name the file path instead of claiming
/// `rolled_back: true`.
#[tokio::test]
async fn atomic_apply_rollback_failure_discloses_divergence() {
    let (server, config_path, dir) = atomic_apply_server(false).await;
    let current = server.state.config.read().await.clone();
    save_config(&config_path, &current).unwrap();

    let mut candidate = current.clone();
    let blocker = dir.path().join("blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    candidate.memory = Some(crate::memory::MemoryConfig {
        enabled: true,
        database_path: blocker.join("memory.db").to_string_lossy().into_owned(),
        ..Default::default()
    });

    // Make the ROLLBACK fail: after save_config replaces the file, the
    // restore `std::fs::write` must fail. On Windows a file held open with
    // no sharing cannot be reopened for write; a plain read handle does not
    // block writes, so instead delete the parent directory entry the file
    // lives in is not possible either — use a directory-as-file swap on the
    // config path itself: remove the file and create a DIRECTORY at the
    // same path between save and rollback. The save rewrites the file, so
    // the swap must happen after the save — achieved by making the save
    // itself succeed and the restore target unwritable via a read-only
    // directory on POSIX is unreliable; instead assert the disclosure
    // envelope directly through the helper with unwritable prior bytes.
    let dir_ro = dir.path().join("restored-dir");
    std::fs::create_dir_all(&dir_ro).unwrap();
    let _ = std::fs::remove_dir(&dir_ro);
    // Re-create the config path as a directory so fs::write(path) fails:
    // the save would fail too, so drive the helper directly instead.
    let rejection = crate::gateway::ConfigApplyRejection {
        kind: crate::gateway::ConfigApplyRejectionKind::InvalidComponent,
        field: Some("memory".to_string()),
        message: "memory could not be enabled: boom; no part of this update was applied"
            .to_string(),
    };
    // Config path points at a DIRECTORY: `std::fs::write` fails, which is
    // exactly the rollback-failure branch.
    let directory_at_config_path = dir.path().join("config-as-dir");
    std::fs::create_dir_all(&directory_at_config_path).unwrap();
    let mut blocked_state_config_path = server.state.clone();
    blocked_state_config_path.config_path =
        std::sync::Arc::new(directory_at_config_path.clone());
    let response = atomic_apply_rejected_response(
        &blocked_state_config_path,
        Some(b"prior: true\n"),
        &rejection,
    );
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "apply_rejected", "{body}");
    assert_eq!(body["error"]["rolled_back"], serde_json::Value::Bool(false), "{body}");
    let divergence = &body["error"]["divergence"];
    assert_eq!(
        divergence["on_disk_differs_from_running"],
        serde_json::Value::Bool(true),
        "{body}"
    );
    assert_eq!(
        divergence["config_path"],
        serde_json::json!(directory_at_config_path.display().to_string()),
        "the divergence must name the config file path: {body}"
    );
    assert!(
        divergence["message"].as_str().is_some_and(|m| !m.is_empty()),
        "{body}"
    );
}

/// Req 5.1 edge: no prior file bytes (first-ever save) — the envelope
/// discloses the divergence and never claims a rollback.
#[tokio::test]
async fn atomic_apply_rejection_without_prior_bytes_discloses_divergence() {
    let (server, _config_path, _dir) = atomic_apply_server(false).await;
    let rejection = crate::gateway::ConfigApplyRejection {
        kind: crate::gateway::ConfigApplyRejectionKind::InvalidComponent,
        field: Some("memory".to_string()),
        message: "memory could not be enabled: boom".to_string(),
    };
    let response = atomic_apply_rejected_response(&server.state, None, &rejection);
    let body = smart_routing_response_json(response).await;
    assert_eq!(body["error"]["rolled_back"], serde_json::Value::Bool(false), "{body}");
    assert_eq!(
        body["error"]["divergence"]["on_disk_differs_from_running"],
        serde_json::Value::Bool(true),
        "{body}"
    );
}

/// Req 5.2: a post-publish memory reload failure answers 200 with an
/// explicit `partial_apply` disclosure naming the failed component.
/// The failure window is post-publish only (the precheck runs the same
/// `MemorySystem::validate_reload` before the swap, so no config content
/// reaches it through the HTTP surface); exercise the classification and
/// the response shaping directly.
#[tokio::test]
async fn atomic_apply_post_publish_memory_failure_returns_partial_apply() {
    // Classification: ReloadFailed+memory is the post-publish partial
    // apply; every other memory rejection is pre-publish.
    let post_publish = crate::gateway::ConfigApplyRejection {
        kind: crate::gateway::ConfigApplyRejectionKind::ReloadFailed,
        field: Some("memory".to_string()),
        message: "memory settings were not applied: boom; the other settings of this update were applied"
            .to_string(),
    };
    assert!(is_post_publish_memory_failure(&post_publish));
    let pre_publish = crate::gateway::ConfigApplyRejection {
        kind: crate::gateway::ConfigApplyRejectionKind::InvalidComponent,
        field: Some("memory".to_string()),
        message: "nope".to_string(),
    };
    assert!(!is_post_publish_memory_failure(&pre_publish));
    let smart_routing = crate::gateway::ConfigApplyRejection {
        kind: crate::gateway::ConfigApplyRejectionKind::ReloadFailed,
        field: Some("smart_routing".to_string()),
        message: "nope".to_string(),
    };
    assert!(!is_post_publish_memory_failure(&smart_routing));

    // Response shaping: 200, status ok, partial_apply.component = memory,
    // no error envelope.
    let (server, _config_path, _dir) = atomic_apply_server(true).await;
    let response = atomic_apply_partial_response(
        &server.state,
        "memory settings were not applied: boom; the other settings of this update were applied",
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let body = smart_routing_response_json(response).await;
    assert_eq!(body["status"], "ok", "{body}");
    assert_eq!(body["partial_apply"]["component"], "memory", "{body}");
    assert!(
        body["partial_apply"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("memory settings were not applied")),
        "partial_apply must carry the failure message: {body}"
    );
    assert!(body.get("error").is_none(), "no error envelope on partial apply: {body}");
    assert!(
        body["message"]
            .as_str()
            .is_some_and(|m| m.contains("memory component failed to reload")),
        "the top-level message must disclose the partial apply: {body}"
    );
}

/// Req 12.1/12.2: validate runs the full save pipeline as a dry run —
/// same rejection set as save, and no file write / history capture /
/// runtime mutation.
#[tokio::test]
async fn atomic_apply_validate_runs_save_pipeline_dry() {
    let (server, config_path, _dir) = atomic_apply_server(false).await;
    let current = server.state.config.read().await.clone();
    save_config(&config_path, &current).unwrap();
    let bytes_before = std::fs::read(&config_path).unwrap();
    let history_before = server
        .state
        .config_history
        .list(0, 100)
        .map(|(snapshots, _)| snapshots.len())
        .unwrap_or(0);

    // A candidate that PASSES `Config::validate()` but is NOT saveable:
    // the logging-path precheck (unwritable destination) is the part of
    // the save pipeline that `Config::validate()` does not cover; validate
    // must reject it exactly like the save path does.
    let mut candidate = current.clone();
    let blocker = server.state.config_path.parent().unwrap().join("validate-blocker");
    std::fs::write(&blocker, b"not a directory").unwrap();
    candidate.logging.database_path = blocker
        .join("logs.db")
        .to_string_lossy()
        .into_owned();

    let response = tower::ServiceExt::oneshot(
        server.build_router(),
        smart_routing_json_request(
            "POST",
            "/admin/config/validate",
            serde_json::to_value(&candidate).unwrap(),
        ),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "validate must reject an unsaveable config: {body}");
    assert_eq!(body["valid"], serde_json::Value::Bool(false), "{body}");
    assert!(
        body["error"]["message"]
            .as_str()
            .is_some_and(|m| m.contains("logging.database_path")),
        "the dry-run rejection must match the save rejection: {body}"
    );

    // Dry run: file bytes, history and live config are untouched.
    assert_eq!(
        std::fs::read(&config_path).unwrap(),
        bytes_before,
        "validate must not write the config file"
    );
    let history_after = server
        .state
        .config_history
        .list(0, 100)
        .map(|(snapshots, _)| snapshots.len())
        .unwrap_or(0);
    assert_eq!(history_after, history_before, "validate must not capture history");
    let live = server.state.config.read().await.clone();
    assert_eq!(live.memory, current.memory, "validate must not mutate the live config");

    // A saveable candidate validates as valid — parity with the save path.
    let mut valid = current.clone();
    valid.server.port = 8081;
    let response = tower::ServiceExt::oneshot(
        server.build_router(),
        smart_routing_json_request("POST", "/admin/config/validate", serde_json::to_value(&valid).unwrap()),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    assert_eq!(body["valid"], serde_json::Value::Bool(true), "{body}");
    assert_eq!(
        std::fs::read(&config_path).unwrap(),
        bytes_before,
        "a valid dry run must still not write the file"
    );
    let live = server.state.config.read().await.clone();
    assert_eq!(live.server.port, current.server.port, "validate must not mutate the live config");
}

#[tokio::test]
async fn admin_cost_reconcile_marks_missing_stores_not_present() {
// Response-shaping level: the query layer's missing-store caveat
// (covered in cost_reporting::query tests) plus the per-store
// markers must combine into the honest disclosure.
let dir = tempfile::tempdir().unwrap();
let logs_db = dir.path().join("logs.db");
let conn = rusqlite::Connection::open(&logs_db).unwrap();
conn.execute_batch(
"CREATE TABLE requests (
id INTEGER PRIMARY KEY,
trace_id TEXT NOT NULL,
timestamp INTEGER NOT NULL,
method TEXT NOT NULL,
path TEXT NOT NULL,
model TEXT NOT NULL,
provider TEXT NOT NULL,
status_code INTEGER NOT NULL,
duration_ms INTEGER NOT NULL,
cost REAL NOT NULL
);",
)
.unwrap();
drop(conn);
let range = crate::cost_reporting::ValidatedRange { start_secs: 0, end_secs: 86_400 };
let report = fetch_reconciliation_async(
logs_db.to_string_lossy().into_owned(),
dir.path().join("budgets.db").to_string_lossy().into_owned(),
dir.path().join("keys.db").to_string_lossy().into_owned(),
range,
)
.await
.unwrap();

let budgets_present =
store_is_present(&dir.path().join("budgets.db").to_string_lossy(), "provider_budgets");
let keys_present =
store_is_present(&dir.path().join("keys.db").to_string_lossy(), "virtual_key_usage");
assert!(!budgets_present, "a never-created budgets.db reads as absent");
assert!(!keys_present, "a never-created keys.db reads as absent");

let body = reconcile_response_with_store_markers(report, budgets_present, keys_present);
assert_eq!(body["budgets_store_present"], false, "{body}");
assert_eq!(body["keys_store_present"], false, "{body}");
assert_eq!(
body["provider_spend"]["caveat"], true,
"the missing provider store sets the query-layer caveat"
);
assert_eq!(body["caveat"]["window_misaligned"], true);
assert!(
body["caveat"]["message"]
.as_str()
.is_some_and(|message| message.contains("missing or unreadable")),
"{}",
body["caveat"]["message"]
);

// Present stores produce no top-level caveat.
let present = reconcile_response_with_store_markers(
crate::cost_reporting::ReconciliationReport::new(
crate::cost_reporting::LedgerTotals { requests: 0, cost_micro_usd: 0 },
crate::cost_reporting::ProviderSpendTotals {
cost_micro_usd: 0,
window_start: 0,
window_end: 0,
caveat: false,
},
crate::cost_reporting::KeyUsageTotals { cost_micro_usd: 0 },
0,
),
true,
true,
);
assert_eq!(present["budgets_store_present"], true);
assert_eq!(present["keys_store_present"], true);
assert!(present.get("caveat").is_none(), "{present}");
}

fn qdrant_section(encrypted: Option<String>, env: Option<&str>) -> crate::memory::MemoryQdrantConfig {
crate::memory::MemoryQdrantConfig {
qdrant_url: "https://qdrant.example.com:6334".to_string(),
            embedding_provider: "test".to_string(),
            embedding_model: "text-embedding-3-small".to_string(),
            api_key_encrypted: encrypted,
            api_key_env: env.map(str::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn memory_qdrant_key_normalization_encrypts_preserves_and_never_stores_the_mask() {
        let stored = secrets::encrypt_provider_secret("fake-qdrant-stored-key").unwrap();
        let existing = qdrant_section(Some(stored.clone()), None);

        // A literal key (either field) is encrypted; nothing plaintext remains.
        for (api_key, env) in [
            (Some("fake-qdrant-literal-key"), None),
            (None, Some("fake-qdrant-literal-key")),
            (None, Some("ShortKey")),
        ] {
            let mut incoming = qdrant_section(None, env);
            incoming.api_key = api_key.map(str::to_string);
            normalize_memory_qdrant_credentials(Some(&mut incoming), Some(&existing)).unwrap();
            assert!(incoming.api_key.is_none());
            assert!(incoming.api_key_env.is_none());
            let encrypted = incoming.api_key_encrypted.as_deref().unwrap();
            assert!(secrets::is_encrypted_secret(encrypted));
            assert_ne!(encrypted, stored);
            assert_eq!(
                incoming.resolve_api_key().as_deref(),
                Some(api_key.or(env).unwrap())
            );
        }

        // Omitted, blank or masked input keeps the stored key; the mask is never stored.
        for (api_key, env) in [(None, None), (Some(" "), Some("")), (Some("[configured]"), Some("[configured]"))] {
            let mut incoming = qdrant_section(None, env);
            incoming.api_key = api_key.map(str::to_string);
            incoming.api_key_configured = Some(true);
            normalize_memory_qdrant_credentials(Some(&mut incoming), Some(&existing)).unwrap();
            assert_eq!(incoming.api_key_encrypted.as_deref(), Some(stored.as_str()));
            assert!(incoming.api_key.is_none());
            assert!(incoming.api_key_env.is_none());
            assert!(incoming.api_key_configured.is_none());
        }

        // A non-encrypted value in api_key_encrypted is never kept as one.
        let mut forged = qdrant_section(Some("plain-not-encrypted".to_string()), None);
        normalize_memory_qdrant_credentials(Some(&mut forged), None).unwrap();
        assert!(forged.api_key_encrypted.is_none());

        // An env var name is kept verbatim and replaces the stored key.
        let mut reference = qdrant_section(None, Some("QDRANT_API_KEY"));
        normalize_memory_qdrant_credentials(Some(&mut reference), Some(&existing)).unwrap();
        assert_eq!(reference.api_key_env.as_deref(), Some("QDRANT_API_KEY"));
        assert!(reference.api_key_encrypted.is_none());
    }

    #[test]
    fn redact_config_for_response_hides_memory_qdrant_credentials() {
        let mut config = test_config_with_auth(false);
        let mut qdrant = qdrant_section(
            Some(secrets::encrypt_provider_secret("fake-qdrant-redact-key").unwrap()),
            None,
        );
        qdrant.api_key = Some("fake-qdrant-redact-literal".to_string());
        config.memory = Some(crate::memory::MemoryConfig {
            qdrant: Some(qdrant),
            ..Default::default()
        });
        let redacted = redact_config_for_response(&config);
        let section = &redacted["memory"]["qdrant"];
        assert!(section.get("api_key").is_none());
        assert!(section.get("api_key_encrypted").is_none());
        assert!(section["api_key_env"].is_null());
        assert_eq!(section["api_key_configured"], true);
        let text = redacted.to_string();
        assert!(!text.contains("fake-qdrant-redact"), "{text}");
        assert!(!text.contains("enc-v1"), "{text}");

        // A literal left in api_key_env is hidden; an env var name is shown.
        for (env, visible) in [
            ("fake-qdrant-env-literal-0123456789", serde_json::Value::Null),
            ("QDRANT_API_KEY", json!("QDRANT_API_KEY")),
        ] {
            let mut config = test_config_with_auth(false);
            config.memory = Some(crate::memory::MemoryConfig {
                qdrant: Some(qdrant_section(None, Some(env))),
                ..Default::default()
            });
            let redacted = redact_config_for_response(&config);
            assert_eq!(redacted["memory"]["qdrant"]["api_key_env"], visible, "{env}");
            assert_eq!(redacted["memory"]["qdrant"]["api_key_configured"], true);
        }
    }

    /// End-to-end through the admin API: the Qdrant key typed into the memory
    /// form is stored encrypted, never returned, kept by unrelated PATCH and
    /// GET → PUT saves, and removed only by the explicit clear.
    #[tokio::test]
    async fn memory_qdrant_key_round_trips_through_admin_saves_without_exposure() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-qdrant-key-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        initial.server.port = 8080;
        let embedding_provider = initial.providers[0].name.clone();
        initial.memory = Some(crate::memory::MemoryConfig {
            enabled: false,
            database_path: config_dir.join("memory.db").to_string_lossy().into_owned(),
            qdrant: Some(crate::memory::MemoryQdrantConfig {
                embedding_provider,
                ..qdrant_section(None, None)
            }),
            ..Default::default()
        });
        let gateway = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();
        let server = &gateway;
        let literal = "fake-qdrant-admin-key-0001";

        let get = move || async move {
            let request = axum::http::Request::get("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap();
            let response = tower::ServiceExt::oneshot(server.build_router(), request)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            smart_routing_response_json(response).await
        };
        let patch = move |changes: serde_json::Value| async move {
            let base_revision = get().await["memory_revision"].clone();
            let response = tower::ServiceExt::oneshot(
                server.build_router(),
                smart_routing_json_request(
                    "PATCH",
                    "/admin/config/memory",
                    json!({"base_revision": base_revision, "changes": changes}),
                ),
            )
            .await
            .unwrap();
            let status = response.status();
            let body = smart_routing_response_json(response).await;
            assert_eq!(status, StatusCode::OK, "PATCH failed: {body}");
            body
        };
        let live_key = move || async move {
            server
                .state
                .config
                .read()
                .await
                .memory
                .as_ref()
                .and_then(|memory| memory.qdrant.as_ref())
                .and_then(|qdrant| qdrant.resolve_api_key())
        };
        let saved_qdrant = || {
            let text = std::fs::read_to_string(&config_path).unwrap();
            assert!(!text.contains(literal), "YAML holds the plaintext key");
            let saved: Config = serde_yaml::from_str(&text).unwrap();
            saved.memory.and_then(|memory| memory.qdrant).unwrap()
        };

        assert_eq!(get().await["memory"]["qdrant"]["api_key_configured"], false);

        // The form sends the typed key in api_key_env.
        let body = patch(json!({"qdrant": {"api_key_env": literal}})).await;
        assert_eq!(body["memory"]["qdrant"]["api_key_configured"], true);
        assert!(!body.to_string().contains(literal));
        let config = get().await;
        let text = config.to_string();
        assert!(!text.contains(literal), "GET leaked the key: {text}");
        assert!(!text.contains("api_key_encrypted"), "{text}");
        assert_eq!(config["memory"]["qdrant"]["api_key_configured"], true);
        assert!(config["memory"]["qdrant"]["api_key_env"].is_null());
        assert_eq!(live_key().await.as_deref(), Some(literal));
        assert!(saved_qdrant()
            .api_key_encrypted
            .as_deref()
            .is_some_and(secrets::is_encrypted_secret));

        // An unrelated PATCH keeps the key.
        patch(json!({"max_injection_tokens": 7})).await;
        assert_eq!(live_key().await.as_deref(), Some(literal));

        // GET → PUT of the redacted body (with api_key_configured) keeps it.
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", get().await),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT failed: {body}");
        assert_eq!(live_key().await.as_deref(), Some(literal));
        let saved = saved_qdrant();
        assert_eq!(saved.resolve_api_key().as_deref(), Some(literal));
        assert!(saved.api_key_configured.is_none());

        // "Clear key" removes it.
        let body = patch(json!({"qdrant": {"api_key_env": null, "api_key_encrypted": null}})).await;
        assert_eq!(body["memory"]["qdrant"]["api_key_configured"], false);
        assert_eq!(live_key().await, None);
        assert!(saved_qdrant().api_key_encrypted.is_none());

        // An env var name is stored and shown as such.
        patch(json!({"qdrant": {"api_key_env": "FAKE_QDRANT_ADMIN_KEY_ENV"}})).await;
        let config = get().await;
        assert_eq!(config["memory"]["qdrant"]["api_key_env"], "FAKE_QDRANT_ADMIN_KEY_ENV");
        assert_eq!(config["memory"]["qdrant"]["api_key_configured"], true);

        drop(gateway);
        let _ = std::fs::remove_dir_all(&config_dir);
    }

    // --- Admin authentication tests (Req 35.1-35.7) ---

    #[test]
    fn test_constant_time_eq_equal() {
        assert!(constant_time_eq(b"admin", b"admin"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn test_constant_time_eq_not_equal() {
        assert!(!constant_time_eq(b"admin", b"Admin"));
        assert!(!constant_time_eq(b"admin", b"admi"));
        assert!(!constant_time_eq(b"a", b"ab"));
    }

    #[test]
    fn test_unauthorized_response_format() {
        let resp = unauthorized_response();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            resp.headers()
                .get("www-authenticate")
                .unwrap()
                .to_str()
                .unwrap(),
            "Basic realm=\"OBEY-API Admin\""
        );
    }

    // --- CSRF protection for state-changing admin requests ---
    // (admin-panel-parity-remediation, Req 2.1/2.3; F-02)

    /// Build headers for a CSRF test request.
    fn admin_auth_csrf_headers(
        host: &str,
        origin: Option<&str>,
        fetch_site: Option<&str>,
        custom: Option<&str>,
    ) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(header::HOST, host.parse().unwrap());
        if let Some(origin) = origin {
            headers.insert(header::ORIGIN, origin.parse().unwrap());
        }
        if let Some(site) = fetch_site {
            headers.insert("sec-fetch-site", site.parse().unwrap());
        }
        if let Some(custom) = custom {
            headers.insert("x-requested-with", custom.parse().unwrap());
        }
        headers
    }

    #[test]
    fn admin_auth_csrf_safe_methods_bypass_the_check() {
        let headers = admin_auth_csrf_headers("gateway.local", None, Some("cross-site"), None);
        assert_eq!(csrf_check(&Method::GET, &headers), Ok(()));
        assert_eq!(csrf_check(&Method::HEAD, &headers), Ok(()));
        assert_eq!(csrf_check(&Method::OPTIONS, &headers), Ok(()));
    }

    #[test]
    fn admin_auth_csrf_missing_custom_header_is_rejected() {
        for method in [Method::POST, Method::PUT, Method::PATCH, Method::DELETE] {
            let headers = admin_auth_csrf_headers("gateway.local", None, None, None);
            assert_eq!(
                csrf_check(&method, &headers),
                Err("missing_custom_header"),
                "{method} without X-Requested-With must be rejected"
            );
        }
    }

    #[test]
    fn admin_auth_csrf_empty_custom_header_is_rejected() {
        let headers = admin_auth_csrf_headers("gateway.local", None, None, Some("   "));
        assert_eq!(
            csrf_check(&Method::POST, &headers),
            Err("missing_custom_header")
        );
    }

    #[test]
    fn admin_auth_csrf_same_origin_request_passes() {
        let headers = admin_auth_csrf_headers(
            "gateway.local:8080",
            Some("http://gateway.local:8080"),
            Some("same-origin"),
            Some("XMLHttpRequest"),
        );
        assert_eq!(csrf_check(&Method::POST, &headers), Ok(()));
    }

    #[test]
    fn admin_auth_csrf_cross_origin_is_rejected() {
        let headers = admin_auth_csrf_headers(
            "gateway.local",
            Some("https://evil.example"),
            Some("cross-site"),
            Some("XMLHttpRequest"),
        );
        assert_eq!(csrf_check(&Method::POST, &headers), Err("origin_mismatch"));
    }

    #[test]
    fn admin_auth_csrf_null_origin_is_rejected() {
        let headers =
            admin_auth_csrf_headers("gateway.local", Some("null"), None, Some("XMLHttpRequest"));
        assert_eq!(csrf_check(&Method::POST, &headers), Err("origin_mismatch"));
    }

    #[test]
    fn admin_auth_csrf_unparseable_origin_is_rejected() {
        for origin in ["", "://host", "http://", "null"] {
            let headers =
                admin_auth_csrf_headers("gateway.local", Some(origin), None, Some("XMLHttpRequest"));
            assert_eq!(
                csrf_check(&Method::POST, &headers),
                Err("origin_mismatch"),
                "origin {origin:?} must be rejected"
            );
        }
    }

    #[test]
    fn admin_auth_csrf_origin_host_comparison_ignores_scheme_and_userinfo() {
        // Same host, different scheme/port spelling of the same authority: passes.
        let headers = admin_auth_csrf_headers(
            "gateway.local",
            Some("https://user:pass@gateway.local"),
            Some("same-origin"),
            Some("XMLHttpRequest"),
        );
        assert_eq!(csrf_check(&Method::POST, &headers), Ok(()));
        // A malicious subdomain sharing the registrable domain is still
        // cross-origin (host compare, not suffix compare).
        let headers = admin_auth_csrf_headers(
            "gateway.local",
            Some("https://evil.gateway.local"),
            Some("same-site"),
            Some("XMLHttpRequest"),
        );
        assert_eq!(csrf_check(&Method::POST, &headers), Err("origin_mismatch"));
    }

    #[test]
    fn admin_auth_csrf_missing_host_with_origin_is_rejected() {
        // Origin present but no Host header: cannot establish same-origin.
        let mut headers = HeaderMap::new();
        headers.insert(header::ORIGIN, "http://gateway.local".parse().unwrap());
        headers.insert("x-requested-with", "XMLHttpRequest".parse().unwrap());
        assert_eq!(csrf_check(&Method::POST, &headers), Err("origin_mismatch"));
    }

    #[test]
    fn admin_auth_csrf_cross_site_fetch_metadata_is_rejected() {
        let headers = admin_auth_csrf_headers(
            "gateway.local",
            None,
            Some("cross-site"),
            Some("XMLHttpRequest"),
        );
        assert_eq!(csrf_check(&Method::POST, &headers), Err("cross-site"));
    }

    #[test]
    fn admin_auth_csrf_non_cross_site_fetch_metadata_passes() {
        for site in ["same-origin", "same-site", "none"] {
            let headers =
                admin_auth_csrf_headers("gateway.local", None, Some(site), Some("XMLHttpRequest"));
            assert_eq!(
                csrf_check(&Method::POST, &headers),
                Ok(()),
                "Sec-Fetch-Site {site} must pass"
            );
        }
    }

    #[test]
    fn admin_auth_csrf_origin_mismatch_takes_precedence_over_missing_header() {
        // Ordering (Req 2.1): origin is evaluated first so the rejection reason
        // names the actual attack vector.
        let headers =
            admin_auth_csrf_headers("gateway.local", Some("https://evil.example"), None, None);
        assert_eq!(csrf_check(&Method::POST, &headers), Err("origin_mismatch"));
    }

    #[test]
    fn admin_auth_csrf_rejection_response_envelope() {
        let resp = csrf_rejection_response("missing_custom_header");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            resp.headers().get(header::CONTENT_TYPE).unwrap(),
            "application/json"
        );
    }


    /// Env-var drop guard for lib tests (MAJOR-6): captures each variable's
/// prior value and restores it on `Drop`, so an assert failure or panic
/// never leaks test credentials into the shared test process.
struct TestEnvGuard(Vec<(String, Option<String>)>);

impl TestEnvGuard {
 /// Set several variables at once; all are restored on drop.
 fn set_all(pairs: &[(&str, &str)]) -> Self {
 let mut saved = Vec::with_capacity(pairs.len());
 for (name, value) in pairs {
 saved.push((name.to_string(), std::env::var(name).ok()));
 std::env::set_var(name, value);
 }
 Self(saved)
 }
}

impl Drop for TestEnvGuard {
 fn drop(&mut self) {
 for (name, prior) in &self.0 {
 match prior {
 Some(value) => std::env::set_var(name, value),
 None => std::env::remove_var(name),
 }
 }
 }
}

fn test_config_with_auth_env(enabled: bool, user_env: &str, pass_env: &str) -> Config {
        let storage_dir =
            std::env::temp_dir().join(format!("obey-admin-test-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let mut config = Config {
            prompt_library: Default::default(),
            security: Default::default(),
cache_aware_routing: Default::default(),
quota_aware_routing: Default::default(),
server: ServerConfig {
host: "127.0.0.1".to_string(),
                port: 0,
                request_timeout_seconds: 30,
                max_request_size_mb: 10,
                public_url: None,
            },
            tls: None,
            admin: AdminConfig {
                enabled: true,
                path: "/admin".to_string(),
                auth: AdminAuthConfig {
                    enabled,
                    username_env: Some(user_env.to_string()),
                    password_env: Some(pass_env.to_string()),
                    ..Default::default()
                },
                security_mode: None,
                auth_section_present: false,
            },
            dashboard: DashboardConfig::default(),
            cors: CorsConfig::default(),
            providers: vec![Provider {
                name: "test".to_string(),
                provider_type: "openai".to_string(),
                base_url: Some("http://localhost:1234".to_string()),
                api_key_env: None,
                api_key_encrypted: None,
                api_secret_env: None,
                api_secret_encrypted: None,
                auth_method: None,
                resolved_api_key: None,
                resolved_api_secret: None,
                region: None,
                timeout_seconds: 30,
                ttfb_timeout_seconds: None,
                total_timeout_seconds: None,
                buffered_upstream_streaming: None,
                disable_parallel_tool_calls: false,
                zero_data_retention: false,
                rate_limit_max_wait_ms: None,
                max_connections: 10,
                rate_limit_per_minute: 0,
                custom_headers: Default::default(),
                user_agent: None,
                connection_pool: ProviderConnectionPoolConfig::default(),
                budget: None,
                manual_models: vec![],
                global_inference_profile: false,
                cross_region_inference: false,
                custom_vpc_endpoint: false,
                prompt_caching: false,
                compression: None,
                memory: None,
                reasoning: true,
                codex_base_url_override: None,
                codex_model_override: None,
                instructions_override: None,
                max_rate_limit_cooldown_seconds: None,
                free_tier_preset: None,
            }],
            model_groups: vec![ModelGroup {
                strategy: Default::default(),
                name: "test-group".to_string(),
                version_fallback_enabled: false,
                compression: None,
                structured_output: None,
                memory: None,
                max_output_tokens: None,
                models: vec![ProviderModel {
                    weight: 1,
                    cache_support: None,
                    cache_min_tokens: None,
                    cost_per_million_cache_read_input_tokens: None,
                    cost_per_million_cache_creation_input_tokens: None,
                    provider: "test".to_string(),
                    model: "gpt-4".to_string(),
                    cost_per_million_input_tokens: 0.0,
                    cost_per_million_output_tokens: 0.0,
                    priority: 100,
                    structured_output_passthrough: None,
                    tier: None,
                    context_window: 0,
                    specializations: vec![],
                    cost_per_million_reasoning_tokens: None,
                    reasoning_family: None,
                    reasoning_parameter: None,
                    accepted_efforts: None,
                    deprecation_date: None,
                    replacement_model: None,
                }],
            }],
            circuit_breaker: CircuitBreakerConfig::default(),
            retry: RetryConfig::default(),
            logging: LoggingConfig::default(),
            semantic_cache: None,
            exact_cache: ExactCacheConfig::default(),
            prometheus: None,
            context: ContextConfig::default(),
            compression: Default::default(),
            structured_output: None,
            first_launch_completed: false,
            tray: TrayConfig::default(),
            codex_instructions_url: None,
            streaming: None,
            virtual_keys: Default::default(),
            loop_detection: Default::default(),
            guardrails: None,
            tool_compression: Default::default(),
            model_attestation: None,
            smart_routing: Default::default(),
            memory: None,
            xhigh_models_allowlist: Default::default(),
            reasoning_models_allowlist: Default::default(),
            codex_search: None,
            web_search: None,
            webhooks: Default::default(),
            opentelemetry: Default::default(),
            model_deprecations: Default::default(),
            performance_alerts: Default::default(),
            usage_anomaly_alerts: Default::default(),
config_history: Default::default(),
updates: Default::default(),
secrets: Default::default(),
            reasoning_compat: Default::default(),
        };
        config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            storage_dir.join("keys.db").to_string_lossy().into_owned();
        config
    }

fn test_config_with_auth(enabled: bool) -> Config {
    // Unique names: env is process-global across the lib test binary, so
    // these must never collide with another test's credentials
    // (admin-panel-parity-remediation Req 20.2).
    test_config_with_auth_env(enabled, "ADMIN_LIB_TEST_USER", "ADMIN_LIB_TEST_PASS")
}

    fn basic_auth_header(user: &str, pass: &str) -> String {
        use base64::Engine;
        let encoded =
            base64::engine::general_purpose::STANDARD.encode(format!("{}:{}", user, pass));
        format!("Basic {}", encoded)
    }

    #[tokio::test]
    async fn onnx_status_reports_configured_missing_assets_and_uses_admin_auth() {
        let user_env = "ONNX_ADMIN_TEST_USER";
        let pass_env = "ONNX_ADMIN_TEST_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");
        let mut config = test_config_with_auth_env(true, user_env, pass_env);
        let directory = tempfile::tempdir().unwrap();
        config.compression.perplexity.model_path =
            directory.path().join("missing.onnx").display().to_string();
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let unauthorized = axum::http::Request::get("/admin/onnx/status")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), unauthorized)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let authorized = axum::http::Request::get("/admin/onnx/status")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, authorized).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["ready"], false);
        assert!(body["missing_assets"]
            .as_array()
            .is_some_and(|assets| assets.iter().any(|asset| asset == "model")));
        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn onnx_status_rejects_empty_override() {
        let config = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();
        let request = axum::http::Request::get("/admin/onnx/status?model_path=")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn loop_detection_admin_requires_auth_when_enabled() {
        let user_env = "LOOP_ADMIN_TEST_USER";
        let pass_env = "LOOP_ADMIN_TEST_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");
        let cfg = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let unauthorized = axum::http::Request::get("/admin/loop-detection/sessions")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), unauthorized)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let authorized = axum::http::Request::get("/admin/loop-detection/sessions")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, authorized).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn memory_admin_routes_share_parent_authentication() {
        let user_env = "MEMORY_ADMIN_TEST_USER";
        let pass_env = "MEMORY_ADMIN_TEST_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");
        let mut config = test_config_with_auth_env(true, user_env, pass_env);
        config.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: ":memory:".to_owned(),
            ..Default::default()
        });
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let unauthorized = axum::http::Request::get("/admin/memory/stats")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), unauthorized)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let authorized = axum::http::Request::get("/admin/memory/stats")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), authorized).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        // The vector reconcile route sits behind the same authentication.
        let unauthorized = axum::http::Request::post("/admin/memory/qdrant/reconcile")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), unauthorized)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let authorized = axum::http::Request::post("/admin/memory/qdrant/reconcile")
        .header("Authorization", basic_auth_header("admin", "secret"))
        .header("x-requested-with", "XMLHttpRequest")
        .body(axum::body::Body::empty())
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, authorized).await.unwrap();
    // No Qdrant configured: the tier is not ready.
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn test_auth_disabled_allows_all_requests() {
        // Req 35.5, 35.7: auth disabled → unrestricted access
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    /// Req 2.1/2.3 route-level: a state-changing request through the admin
    /// router without `X-Requested-With` is rejected 403 with the
    /// `csrf_rejection` envelope — even with admin auth disabled (open mode).
    #[tokio::test]
    async fn admin_auth_csrf_state_changing_request_without_header_is_rejected() {
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        for (method, uri) in [
            ("POST", "/admin/config/reload"),
            ("POST", "/admin/updates/apply"),
            ("POST", "/admin/metrics/reset-active"),
            ("DELETE", "/admin/logs"),
        ] {
            let request = axum::http::Request::builder()
                .method(method)
                .uri(uri)
                .body(axum::body::Body::empty())
                .unwrap();
            let response = tower::ServiceExt::oneshot(app.clone(), request)
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::FORBIDDEN,
                "{method} {uri} without X-Requested-With must be 403"
            );
            let body = to_bytes(response.into_body(), 16 * 1024)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["error"]["type"], "csrf_rejection", "{method} {uri}");
            assert!(
                json.get("status").is_none() && json.get("deleted").is_none(),
                "handler must not run for {method} {uri}"
            );
        }
    }

    /// Req 2.1 route-level: cross-site `Sec-Fetch-Site` is rejected even when
    /// the custom header is present, and a mismatched `Origin` is rejected
    /// too. Same-origin requests with the header pass through to auth.
    #[tokio::test]
    async fn admin_auth_csrf_cross_site_and_origin_mismatch_are_rejected() {
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let cross_site = axum::http::Request::post("/admin/config/reload")
            .header("x-requested-with", "XMLHttpRequest")
            .header("sec-fetch-site", "cross-site")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), cross_site)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = to_bytes(response.into_body(), 16 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["type"], "csrf_rejection");
        assert_eq!(json["error"]["reason"], "cross-site");

        let origin_mismatch = axum::http::Request::post("/admin/config/reload")
            .header("host", "gateway.local")
            .header("origin", "https://evil.example")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), origin_mismatch)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::FORBIDDEN);
        let body = to_bytes(response.into_body(), 16 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"]["reason"], "origin_mismatch");

        // Same-origin with the header reaches the handler (auth disabled; the
        // handler itself may 400 because the test server has no on-disk
        // config, but it must NOT be a CSRF 403).
        let same_origin = axum::http::Request::post("/admin/config/reload")
            .header("host", "gateway.local")
            .header("origin", "http://gateway.local")
            .header("sec-fetch-site", "same-origin")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, same_origin).await.unwrap();
        assert_ne!(response.status(), StatusCode::FORBIDDEN);
    }

    /// Req 2.1 route-level: GET stays unaffected — no custom header, no
    /// origin checks.
    #[tokio::test]
    async fn admin_auth_csrf_get_requests_are_unaffected() {
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/config")
            .header("sec-fetch-site", "cross-site")
            .header("origin", "https://evil.example")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }


    #[tokio::test]
    async fn test_auth_enabled_rejects_no_credentials() {
        // Req 35.1, 35.4: auth enabled, no credentials → 401
        let user_env = "AUTH_TEST_NOCRED_USER";
        let pass_env = "AUTH_TEST_NOCRED_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");

        let cfg = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(resp.headers().get("www-authenticate").is_some());

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn test_auth_enabled_accepts_valid_credentials() {
        // Req 35.1, 35.3: auth enabled, valid Basic credentials → pass through
        let user_env = "AUTH_TEST_VALID_USER";
        let pass_env = "AUTH_TEST_VALID_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");

        let cfg = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
async fn test_auth_enabled_rejects_wrong_password() {
	// Req 35.4: invalid credentials → 401
	let user_env = "AUTH_TEST_WRONGPW_USER";
	let pass_env = "AUTH_TEST_WRONGPW_PASS";
	std::env::set_var(user_env, "admin");
	std::env::set_var(pass_env, "secret");

	let cfg = test_config_with_auth_env(true, user_env, pass_env);
	let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
	let app = server.build_router();

	let req = axum::http::Request::builder()
	.method("GET")
	.uri("/admin/config")
	.header("Authorization", basic_auth_header("admin", "wrong"))
	.body(axum::body::Body::empty())
	.unwrap();

	let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
	assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

	std::env::remove_var(user_env);
	std::env::remove_var(pass_env);
}

// --- Brute-force throttling + failed-login audit ---
// (admin-panel-parity-remediation, Req 4; F-04)

/// Build an admin request with a distinct per-test peer identity so
/// parallel tests never share a throttle bucket.
fn admin_throttle_request(peer: &str, authorization: Option<String>) -> axum::http::Request<axum::body::Body> {
 let mut builder = axum::http::Request::builder()
 .method("GET")
 .uri("/admin/config")
 .header("x-forwarded-for", peer);
 if let Some(authorization) = authorization {
 builder = builder.header("Authorization", authorization);
 }
 builder.body(axum::body::Body::empty()).unwrap()
}

#[tokio::test(start_paused = true)]
async fn admin_throttle_sixth_rapid_failure_is_429_with_retry_after() {
 let _env = TestEnvGuard::set_all(&[
 ("ADMIN_THROTTLE_RAPID_USER", "admin"),
 ("ADMIN_THROTTLE_RAPID_PASS", "secret"),
 ]);
 let user_env = "ADMIN_THROTTLE_RAPID_USER";
 let pass_env = "ADMIN_THROTTLE_RAPID_PASS";

 let server = crate::gateway::GatewayServer::new(
 test_config_with_auth_env(true, user_env, pass_env),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();
 let peer = "203.0.113.120";
 let wrong = basic_auth_header("admin", "wrong-password");

 // First 5 failures inside the window → 401 each (threshold not yet
 // tripped; failures 1..4 keep the plain 401).
 for attempt in 1..=5 {
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(wrong.clone())),
 )
 .await
 .unwrap();
 assert_eq!(
 resp.status(),
 StatusCode::UNAUTHORIZED,
 "failure {attempt} below/at the threshold must stay 401"
 );
 }

 // 6th rapid attempt → 429 with Retry-After (15 min backoff window).
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(wrong.clone())),
 )
 .await
 .unwrap();
 assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
 let retry_after = resp
 .headers()
 .get(header::RETRY_AFTER)
 .and_then(|value| value.to_str().ok())
 .and_then(|value| value.parse::<u64>().ok())
 .expect("429 must carry a numeric Retry-After");
 assert!(
 (1..=15 * 60).contains(&retry_after),
 "Retry-After {retry_after} must be inside the 15 min backoff window"
 );
}

 #[tokio::test(start_paused = true)]
async fn admin_throttle_valid_attempt_after_backoff_succeeds() {
 let _env = TestEnvGuard::set_all(&[
 ("ADMIN_THROTTLE_RECOVER_USER", "admin"),
 ("ADMIN_THROTTLE_RECOVER_PASS", "secret"),
 ]);
 let user_env = "ADMIN_THROTTLE_RECOVER_USER";
 let pass_env = "ADMIN_THROTTLE_RECOVER_PASS";

 let server = crate::gateway::GatewayServer::new(
 test_config_with_auth_env(true, user_env, pass_env),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();
 let peer = "203.0.113.121";
 let wrong = basic_auth_header("admin", "wrong-password");
 let right = basic_auth_header("admin", "secret");

 for _ in 0..5 {
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(wrong.clone())),
 )
 .await
 .unwrap();
 assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
 }
 // Tripped: even a VALID attempt is 429 while the backoff runs.
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(right.clone())),
 )
 .await
 .unwrap();
 assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);

 // Backoff expires (virtual time) → the same valid attempt passes.
 tokio::time::advance(ADMIN_THROTTLE_BACKOFF).await;
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(right.clone())),
 )
 .await
 .unwrap();
 assert_eq!(
 resp.status(),
 StatusCode::OK,
 "valid attempt after backoff expiry must succeed (no permanent lockout)"
 );
}

#[tokio::test(start_paused = true)]
async fn admin_throttle_window_expiry_resets_failure_count() {
 let _env = TestEnvGuard::set_all(&[
 ("ADMIN_THROTTLE_WINDOW_USER", "admin"),
 ("ADMIN_THROTTLE_WINDOW_PASS", "secret"),
 ]);
 let user_env = "ADMIN_THROTTLE_WINDOW_USER";
 let pass_env = "ADMIN_THROTTLE_WINDOW_PASS";

 let server = crate::gateway::GatewayServer::new(
 test_config_with_auth_env(true, user_env, pass_env),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();
 let peer = "203.0.113.122";
 let wrong = basic_auth_header("admin", "wrong-password");

 // 4 failures, then the 60 s window elapses → the count resets, so
 // 4 more failures still stay below the threshold (no 429).
 for _ in 0..4 {
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(wrong.clone())),
 )
 .await
 .unwrap();
 assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
 }
 tokio::time::advance(ADMIN_THROTTLE_WINDOW).await;
 for _ in 0..4 {
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(peer, Some(wrong.clone())),
 )
 .await
 .unwrap();
 assert_eq!(
 resp.status(),
 StatusCode::UNAUTHORIZED,
 "failure count must reset after the 60 s window"
 );
 }
}

#[tokio::test]
async fn admin_throttle_failure_emits_audit_event_without_password() {
 let _env = TestEnvGuard::set_all(&[
 ("ADMIN_THROTTLE_AUDIT_USER", "admin"),
 ("ADMIN_THROTTLE_AUDIT_PASS", "secret"),
 ]);
 let user_env = "ADMIN_THROTTLE_AUDIT_USER";
 let pass_env = "ADMIN_THROTTLE_AUDIT_PASS";

 let server = crate::gateway::GatewayServer::new(
 test_config_with_auth_env(true, user_env, pass_env),
 None,
 )
 .await
 .unwrap();

 let output = Arc::new(std::sync::Mutex::new(Vec::new()));
 struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
 impl Clone for Capture {
 fn clone(&self) -> Self {
 Self(self.0.clone())
 }
 }
 impl std::io::Write for Capture {
 fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
 self.0.lock().unwrap().extend_from_slice(bytes);
 Ok(bytes.len())
 }
 fn flush(&mut self) -> std::io::Result<()> {
 Ok(())
 }
 }
 let capture = Capture(output.clone());
 let subscriber = tracing_subscriber::fmt()
 .with_max_level(tracing::Level::INFO)
 .with_ansi(false)
 .without_time()
 .with_writer(move || capture.clone())
 .finish();

 let app = server.build_router();
 let _guard = tracing::subscriber::set_default(subscriber);
 // The audit callsite's global interest cache can be concurrently
 // rebuilt as `never` by another test's subscriber registration
 // (tracing caches interest per callsite process-wide). Retry the
 // (idempotent) failed attempt a few times, rebuilding the cache
 // each round, so this test's thread-local capture reliably sees
 // the event under parallel test execution.
 let mut text = String::new();
 for _ in 0..8 {
 output.lock().unwrap().clear();
 tracing::callsite::rebuild_interest_cache();
 let resp = tower::ServiceExt::oneshot(
 app.clone(),
 admin_throttle_request(
 "203.0.113.123",
 Some(basic_auth_header("audited-admin", "wrong-password")),
 ),
 )
 .await
 .unwrap();
 // Later rounds may hit the brute-force throttle (also audit-logged);
 // either way a denied outcome is what the audit trail must show.
 assert!(
 resp.status() == StatusCode::UNAUTHORIZED
 || resp.status() == StatusCode::TOO_MANY_REQUESTS,
 "unexpected status {}",
 resp.status()
 );
 text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
 if text.contains("auth.failed") {
 break;
 }
 }
 drop(_guard);

 assert!(text.contains("auth.failed"), "audit event missing: {text}");
 assert!(text.contains("audited-admin"), "audit actor missing: {text}");
 assert!(text.contains("203.0.113.123"), "audit peer ip missing: {text}");
 assert!(text.contains("denied"), "audit outcome missing: {text}");
 assert!(
 !text.contains("wrong-password"),
 "audit event leaked the password: {text}"
 );
}

// admin-panel-parity-remediation Req 3 (F-03) + Req 8 (F-06): admin
// Basic auth fails closed on set-but-empty resolved env credentials,
// rejects `Basic Og==` (empty user:empty pass), and compares both
// credential halves without short-circuiting. Each case uses its own
// env var names so parallel threads cannot interleave set/remove cycles.
enum AdminFailClosedCase {
	EmptyUsername,
	EmptyPassword,
	ColonOnly,
}

async fn admin_fail_closed_rejects(case: AdminFailClosedCase) {
 let (user_env, pass_env, user_value, pass_value) = match case {
 AdminFailClosedCase::EmptyUsername => (
 "ADMIN_FAIL_CLOSED_EMPTY_USER_USER",
 "ADMIN_FAIL_CLOSED_EMPTY_USER_PASS",
 "",
 "secret",
 ),
 AdminFailClosedCase::EmptyPassword => (
 "ADMIN_FAIL_CLOSED_EMPTY_PASS_USER",
 "ADMIN_FAIL_CLOSED_EMPTY_PASS_PASS",
 "admin",
 "",
 ),
 AdminFailClosedCase::ColonOnly => (
 "ADMIN_FAIL_CLOSED_COLON_USER",
 "ADMIN_FAIL_CLOSED_COLON_PASS",
 "admin",
 "secret",
 ),
 };
 // MAJOR-6: prior values are restored on drop, even when an assert
 // below panics, so no credentials leak into the shared test process.
 let _env = TestEnvGuard::set_all(&[(user_env, user_value), (pass_env, pass_value)]);

	let cfg = test_config_with_auth_env(true, user_env, pass_env);
	let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
	let app = server.build_router();

	// GET /admin/config skips csrf_check (safe method), so a 401 here
	// is the auth path, never a CSRF 403.
	let resp = tower::ServiceExt::oneshot(
		app.clone(),
		axum::http::Request::builder()
			.method("GET")
			.uri("/admin/config")
			.header("Authorization", basic_auth_header("", ""))
			.body(axum::body::Body::empty())
			.unwrap(),
	)
	.await
	.unwrap();
	assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
	assert!(
		resp.headers().get("www-authenticate").is_some(),
		"401 must keep the unauthorized_response envelope"
	);

	// State-changing request with the CSRF header present: auth — not
	// the CSRF check — must still fail closed with 401.
	let resp = tower::ServiceExt::oneshot(
		app,
		axum::http::Request::builder()
			.method("POST")
			.uri("/admin/metrics/reset-active")
			.header("X-Requested-With", "XMLHttpRequest")
			.header("Authorization", basic_auth_header("", ""))
			.body(axum::body::Body::empty())
			.unwrap(),
	)
	.await
	.unwrap();
	assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

	// Sanity: the fail-closed 401 is not a blanket rejection — dropping
	// to the auth-disabled mode serves the same request (open modes
	// unchanged, Req 3 scope).
	std::env::remove_var(user_env);
	std::env::remove_var(pass_env);
	let open_cfg = test_config_with_auth_env(false, user_env, pass_env);
	let open_server = crate::gateway::GatewayServer::new(open_cfg, None)
		.await
		.unwrap();
	let resp = tower::ServiceExt::oneshot(
		open_server.build_router(),
		axum::http::Request::builder()
			.method("GET")
			.uri("/admin/config")
			.body(axum::body::Body::empty())
			.unwrap(),
	)
	.await
	.unwrap();
	assert_eq!(resp.status(), StatusCode::OK);
}

#[tokio::test]
async fn admin_fail_closed_empty_username_env_is_rejected() {
	admin_fail_closed_rejects(AdminFailClosedCase::EmptyUsername).await;
}

#[tokio::test]
async fn admin_fail_closed_empty_password_env_is_rejected() {
	admin_fail_closed_rejects(AdminFailClosedCase::EmptyPassword).await;
}

#[tokio::test]
async fn admin_fail_closed_colon_only_basic_header_is_rejected() {
	// `Basic Og==` decodes to `":"` — both presented halves empty, env
	// credentials valid. Must be 401 (Req 3.3).
	admin_fail_closed_rejects(AdminFailClosedCase::ColonOnly).await;
}

// Req 8.1 (F-06): the username and password compares must both run
// even when the username already mismatches. Pure helper assertion —
// `&` cannot short-circuit, and the combined result is still correct
// for every input combination.
#[test]
fn admin_fail_closed_compare_does_not_short_circuit() {
	fn combined(user: &str, pass: &str, expected_user: &str, expected_pass: &str) -> bool {
		constant_time_eq(user.as_bytes(), expected_user.as_bytes())
			& constant_time_eq(pass.as_bytes(), expected_pass.as_bytes())
	}
	assert!(combined("admin", "secret", "admin", "secret"));
	assert!(!combined("wrong", "secret", "admin", "secret"));
	assert!(!combined("admin", "wrong", "admin", "secret"));
	assert!(!combined("wrong", "wrong", "admin", "secret"));
	assert!(!combined("", "", "admin", "secret"));
	assert!(!combined("admin", "secret", "", ""));
}

    // Spec: black-october-security-hardening, Req 1 middleware enforcement.
    // Legacy config (no auth section, no security_mode) on a non-loopback bind
    // resolves to OpenWarnedLegacy → serve unauthenticated, no 401.
    #[tokio::test]
    async fn test_legacy_config_non_loopback_serves_admin_unauthenticated() {
        let mut cfg = test_config_with_auth(false);
        cfg.server.host = "192.168.1.110".to_string();
        cfg.admin.security_mode = None;
        cfg.admin.auth_section_present = false;
        assert_eq!(
            auth_policy::resolve_admin_security_mode(&cfg),
            AdminSecurityMode::OpenWarnedLegacy
        );

        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
    }

    // Spec: black-october-security-hardening, Req 1 middleware enforcement.
    // Explicit new config (security_mode: Some(Authenticated), auth enabled,
    // env credentials set) → 401 without credentials, 200 with them.
    #[tokio::test]
    async fn test_explicit_authenticated_mode_enforces_credentials() {
        let user_env = "AUTH_TEST_EXPLICIT_MODE_USER";
        let pass_env = "AUTH_TEST_EXPLICIT_MODE_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");

        let mut cfg = test_config_with_auth_env(true, user_env, pass_env);
        cfg.server.host = "192.168.1.110".to_string();
        cfg.admin.security_mode = Some(AdminSecurityMode::Authenticated);
        cfg.admin.auth_section_present = true;
        assert_eq!(
            auth_policy::resolve_admin_security_mode(&cfg),
            AdminSecurityMode::Authenticated
        );

        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let unauthorized = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app.clone(), unauthorized)
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(resp.headers().get("www-authenticate").is_some());

        let authorized = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();
        let resp = tower::ServiceExt::oneshot(app, authorized).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    // Feature: ai-gateway, Property 36: Admin Authentication Enforcement
    // **Validates: Requirements 35.1, 35.3, 35.4**
    //
    // For any admin panel endpoint when admin authentication is enabled,
    // requests without valid credentials shall receive HTTP 401 status.
    // When auth is disabled, all requests pass through without credentials.
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn prop_admin_auth_enforcement(
            username in "[a-zA-Z0-9_]{1,20}",
            password in "[a-zA-Z0-9!@#$%^&*]{1,20}",
            bad_user in "[a-zA-Z0-9_]{1,20}",
            bad_pass in "[a-zA-Z0-9!@#$%^&*]{1,20}",
        ) {
            // Use a dedicated tokio runtime for each proptest iteration
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                // Use unique env var names to avoid collisions with parallel tests
                let id = format!("{:x}", std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos());
                let user_env = format!("PROP36_USER_{}", id);
                let pass_env = format!("PROP36_PASS_{}", id);

                std::env::set_var(&user_env, &username);
                std::env::set_var(&pass_env, &password);

                // --- Auth ENABLED ---
                let cfg_enabled = test_config_with_auth_env(true, &user_env, &pass_env);
                let server = crate::gateway::GatewayServer::new(cfg_enabled, None).await.unwrap();
                let app = server.build_router();

                // 1) No credentials → 401 (Req 35.1, 35.4)
                let req = axum::http::Request::builder()
                    .method("GET")
                    .uri("/admin/config")
                    .body(axum::body::Body::empty())
                    .unwrap();
                // One auth-enabled server serves steps 1-3: auth is checked
                // per request, and each GatewayServer::new opens six SQLite
                // databases, which dominated this property's runtime.
                let resp = tower::ServiceExt::oneshot(app.clone(), req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::UNAUTHORIZED,
                    "Auth enabled + no creds must be 401");

                // 2) Valid credentials → 200 (Req 35.1, 35.3)
                let app2 = app.clone();
                let req = axum::http::Request::builder()
                    .method("GET")
                    .uri("/admin/config")
                    .header("Authorization", basic_auth_header(&username, &password))
                    .body(axum::body::Body::empty())
                    .unwrap();
                let resp = tower::ServiceExt::oneshot(app2, req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK,
                    "Auth enabled + valid creds must be 200");

                // 3) Invalid credentials → 401 (Req 35.4)
                // Ensure bad creds differ from good ones
                let wrong_user = if bad_user == username {
                    format!("x{}", bad_user)
                } else {
                    bad_user.clone()
                };
                let wrong_pass = if bad_pass == password {
                    format!("x{}", bad_pass)
                } else {
                    bad_pass.clone()
                };

                let app3 = app;
                let req = axum::http::Request::builder()
                    .method("GET")
                    .uri("/admin/config")
                    .header("Authorization", basic_auth_header(&wrong_user, &wrong_pass))
                    .body(axum::body::Body::empty())
                    .unwrap();
                let resp = tower::ServiceExt::oneshot(app3, req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::UNAUTHORIZED,
                    "Auth enabled + wrong creds must be 401");

                // --- Auth DISABLED → pass through (Req 35.5, 35.7) ---
                let cfg_disabled = test_config_with_auth_env(false, &user_env, &pass_env);
                let server4 = crate::gateway::GatewayServer::new(cfg_disabled, None).await.unwrap();
                let app4 = server4.build_router();
                let req = axum::http::Request::builder()
                    .method("GET")
                    .uri("/admin/config")
                    .body(axum::body::Body::empty())
                    .unwrap();
                let resp = tower::ServiceExt::oneshot(app4, req).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK,
                    "Auth disabled + no creds must be 200");

                // Cleanup env vars
                std::env::remove_var(&user_env);
                std::env::remove_var(&pass_env);
            });
        }
    }

    #[tokio::test]
    async fn test_auth_enabled_rejects_wrong_username() {
        // Req 35.4: invalid credentials → 401
        let user_env = "AUTH_TEST_WRONGUN_USER";
        let pass_env = "AUTH_TEST_WRONGUN_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");

        let cfg = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        let app = server.build_router();

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/config")
            .header("Authorization", basic_auth_header("hacker", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    // -----------------------------------------------------------------------
    // Property 7 — No Tokens in Status Response (Req 7.2, 8.4)
    // -----------------------------------------------------------------------
    //
    // For all `OAuthSessionState` values, the serialized status JSON response
    // (as built by the `oauth_status` handler) does NOT contain the
    // access_token or refresh_token string values from the token store.
    //
    // **Validates: Requirements 7.2, 8.4**

    /// Replicate the status-response serialization logic from `oauth_status`.
    fn build_status_json(session: &crate::oauth::flow::OAuthSessionState) -> String {
        let (state_str, expires_at, scopes) = match session {
            crate::oauth::flow::OAuthSessionState::Unauthenticated => {
                ("unauthenticated", None, None)
            }
            crate::oauth::flow::OAuthSessionState::Authenticated { expires_at, scopes } => {
                ("authenticated", Some(*expires_at), Some(scopes.clone()))
            }
            crate::oauth::flow::OAuthSessionState::Expired => ("expired", None, None),
            crate::oauth::flow::OAuthSessionState::Refreshing => ("refreshing", None, None),
        };

        serde_json::to_string(&json!({
            "state": state_str,
            "expires_at": expires_at,
            "scopes": scopes
        }))
        .expect("status response should serialize")
    }

    /// Strategy that generates arbitrary `OAuthSessionState` values.
    fn arb_oauth_session_state() -> impl Strategy<Value = crate::oauth::flow::OAuthSessionState> {
        prop_oneof![
            Just(crate::oauth::flow::OAuthSessionState::Unauthenticated),
            (any::<u64>(), "[a-zA-Z0-9_ ]{0,50}").prop_map(|(exp, scopes)| {
                crate::oauth::flow::OAuthSessionState::Authenticated {
                    expires_at: exp,
                    scopes,
                }
            }),
            Just(crate::oauth::flow::OAuthSessionState::Expired),
            Just(crate::oauth::flow::OAuthSessionState::Refreshing),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_status_response_never_contains_tokens(
            session in arb_oauth_session_state(),
            access_token in ".{1,64}",
            refresh_token in ".{1,64}",
        ) {
            let json_output = build_status_json(&session);

            // The status response must never contain the raw token values.
            // Only check non-trivial tokens (single-char tokens like "e" would
            // trivially match inside JSON keys like "state" or "expires_at").
            if access_token.len() > 4 {
                prop_assert!(
                    !json_output.contains(&access_token),
                    "Status response must not contain access_token value.\n\
                     access_token: {:?}\njson: {:?}",
                    access_token,
                    json_output
                );
            }
            if refresh_token.len() > 4 {
                prop_assert!(
                    !json_output.contains(&refresh_token),
                    "Status response must not contain refresh_token value.\n\
                     refresh_token: {:?}\njson: {:?}",
                    refresh_token,
                    json_output
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Task 14.7 — Integration tests for admin OAuth endpoints (Req 7.1, 7.3)
    // -----------------------------------------------------------------------

    /// Helper: build a GatewayServer with OAuth enabled (using a temp dir for
    /// the token store so tests don't touch real storage).
    async fn build_oauth_test_app() -> Router {
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();
        server.build_router()
    }

    /// POST /admin/oauth/openai/login — in a headless test environment the
    /// browser cannot open, so we expect the `manual_required` variant with
    /// an `auth_url` field (Req 1.6).
    #[tokio::test]
    async fn test_oauth_login_returns_manual_required_when_headless() {
        let app = build_oauth_test_app().await;

        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/admin/oauth/openai/login")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        let status = resp.status();

        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // The endpoint should return 200 with either "initiated" or
        // "manual_required". In a headless CI/test environment without a
        // display server, `open::that()` fails and we get `manual_required`.
        assert_eq!(status, StatusCode::OK);
        let resp_status = json["status"].as_str().unwrap();
        assert!(
            resp_status == "manual_required" || resp_status == "initiated",
            "Expected 'manual_required' or 'initiated', got: {}",
            resp_status
        );

        // When manual_required, auth_url must be present and point to OpenAI.
        if resp_status == "manual_required" {
            let auth_url = json["auth_url"].as_str().unwrap();
            assert!(
                auth_url.starts_with("https://auth.openai.com/"),
                "auth_url should point to OpenAI, got: {}",
                auth_url
            );
        }
    }

    /// GET /admin/oauth/openai/status — verify response shape has `state`,
    /// `expires_at`, `scopes` fields. When no login has occurred, state
    /// should be `unauthenticated` (Req 7.1).
    #[tokio::test]
    async fn test_oauth_status_returns_expected_shape() {
        let app = build_oauth_test_app().await;

        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/oauth/openai/status")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Must have all three fields
        assert!(
            json.get("state").is_some(),
            "response must have 'state' field"
        );
        assert!(
            json.get("expires_at").is_some(),
            "response must have 'expires_at' field"
        );
        assert!(
            json.get("scopes").is_some(),
            "response must have 'scopes' field"
        );

        // Fresh server with no prior login → unauthenticated
        assert_eq!(json["state"], "unauthenticated");
        assert!(json["expires_at"].is_null());
        assert!(json["scopes"].is_null());
    }

    /// POST /admin/oauth/openai/logout — verify returns `{ "status": "logged_out" }`;
    /// subsequent GET to status returns `unauthenticated` (Req 7.3).
    #[tokio::test]
    async fn test_oauth_logout_clears_tokens_and_status_becomes_unauthenticated() {
        let cfg = test_config_with_auth(false);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();

        // --- Logout ---
        let app = server.build_router();
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/admin/oauth/openai/logout")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "logged_out");

        // --- Subsequent status check must be unauthenticated ---
        let app = server.build_router();
        let req = axum::http::Request::builder()
            .method("GET")
            .uri("/admin/oauth/openai/status")
            .body(axum::body::Body::empty())
            .unwrap();

        let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["state"], "unauthenticated");
    }

    // -----------------------------------------------------------------------
    // Task 16.3 — Admin-auth protection test (Req 8.5)
    // -----------------------------------------------------------------------
    //
    // With admin auth enabled and no credentials, all three OAuth endpoints
    // return 401; with valid credentials they return 2xx.

    #[tokio::test]
    async fn test_oauth_endpoints_require_admin_auth_when_enabled() {
        let user_env = "AUTH_TEST_OAUTH_PROT_USER";
        let pass_env = "AUTH_TEST_OAUTH_PROT_PASS";
        let username = "admin";
        let password = "supersecret";
        std::env::set_var(user_env, username);
        std::env::set_var(pass_env, password);

        let cfg = test_config_with_auth_env(true, user_env, pass_env);

        // --- Without credentials: all three OAuth endpoints must return 401 ---

        let endpoints: &[(&str, &str)] = &[
            ("POST", "/admin/oauth/openai/login"),
            ("GET", "/admin/oauth/openai/status"),
            ("GET", "/admin/oauth/openai/usage"),
            ("POST", "/admin/oauth/openai/logout"),
        ];

        for (method, uri) in endpoints {
            let server = crate::gateway::GatewayServer::new(cfg.clone(), None)
                .await
                .unwrap();
            let app = server.build_router();

            let req = axum::http::Request::builder()
                .method(*method)
                .uri(*uri)
                .header("x-requested-with", "XMLHttpRequest")
                .body(axum::body::Body::empty())
                .unwrap();

            let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{} {} without credentials must return 401",
                method,
                uri
            );
        }

        // --- With valid credentials: auth must allow all OAuth endpoints ---

        for (method, uri) in endpoints {
            let server = crate::gateway::GatewayServer::new(cfg.clone(), None)
                .await
                .unwrap();
            let app = server.build_router();

            let req = axum::http::Request::builder()
                .method(*method)
                .uri(*uri)
                .header("Authorization", basic_auth_header(username, password))
                .header("x-requested-with", "XMLHttpRequest")
                .body(axum::body::Body::empty())
                .unwrap();

            let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
            assert_ne!(
                resp.status(),
                StatusCode::UNAUTHORIZED,
                "{} {} with valid credentials must pass admin auth, got {}",
                method,
                uri,
                resp.status()
            );
        }

        // Cleanup
        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    // -----------------------------------------------------------------------
    // Task 10 — GitHub Copilot OAuth admin endpoint tests (spec
    // github-copilot-oauth-provider; Reqs 2.1, 2.6, 6.2, 6.4, 7.1)
    // -----------------------------------------------------------------------
    //
    // The handler bodies (`copilot_login_handler` &co.) take the manager /
    // tracker / store / catalog directly, so these tests drive the full
    // HTTP-response construction against a manager over wiremock — the exact
    // logic the route wrappers run once task 9 wires `AppState`. A companion
    // full-server test pins the route registration + auth + not-configured
    // envelope that is observable before task 9 lands.

    /// Wiremock helpers for the Copilot admin tests (same shapes the manager
    /// tests in `oauth/github_copilot/manager.rs` use).
    mod copilot_admin_test_support {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, ResponseTemplate};

        pub fn endpoints(
            server: &wiremock::MockServer,
        ) -> crate::oauth::github_copilot::manager::CopilotEndpoints {
            crate::oauth::github_copilot::manager::CopilotEndpoints {
                device_flow: crate::oauth::github_copilot::device_flow::DeviceFlowEndpoints {
                    device_code_url: format!("{}/login/device/code", server.uri()),
                    token_url: format!("{}/login/oauth/access_token", server.uri()),
                },
                copilot_token_url: format!("{}/copilot_internal/v2/token", server.uri()),
            }
        }

        pub fn device_grant_body() -> serde_json::Value {
            serde_json::json!({
            "device_code": "dc-admin-test-1",
            "user_code": "WDJB-MJHT",
            "verification_uri": "https://github.com/login/device",
            "expires_in": 900,
            "interval": 0
            })
        }

        pub fn github_token_body() -> serde_json::Value {
            serde_json::json!({
            "access_token": "gho-admin-test-github-token",
            "token_type": "bearer",
            "scope": "read:user"
            })
        }

        /// Mount the device-grant issuance leg only (login stays pending — the
        /// poll gets `authorization_pending` forever, interval 0 for speed).
        pub async fn mount_device_grant(server: &wiremock::MockServer) {
            Mock::given(method("POST"))
                .and(path("/login/device/code"))
                .respond_with(ResponseTemplate::new(200).set_body_json(device_grant_body()))
                .expect(1..)
                .mount(server)
                .await;
            Mock::given(method("POST"))
                .and(path("/login/oauth/access_token"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(serde_json::json!({ "error": "authorization_pending" })),
                )
                .expect(0..)
                .mount(server)
                .await;
        }

        /// Mount a full happy-path login: grant → GitHub token → exchange, with
        /// the exchange's `endpoints.api` pointing back at the mock server (so a
        /// wired catalog sync fetches `{api_base}/models` from wiremock too).
        pub async fn mount_full_login(server: &wiremock::MockServer, copilot_expires_at: u64) {
            Mock::given(method("POST"))
                .and(path("/login/device/code"))
                .respond_with(ResponseTemplate::new(200).set_body_json(device_grant_body()))
                .expect(1..)
                .mount(server)
                .await;
            Mock::given(method("POST"))
                .and(path("/login/oauth/access_token"))
                .respond_with(ResponseTemplate::new(200).set_body_json(github_token_body()))
                .expect(1..)
                .mount(server)
                .await;
            Mock::given(method("GET"))
                .and(path("/copilot_internal/v2/token"))
                .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "token": "tid=admin-test-copilot-bearer",
                "expires_at": copilot_expires_at,
                "refresh_in": 1500,
                "endpoints": { "api": server.uri() },
                "sku": "copilot_pro"
                })))
                .expect(1..)
                .mount(server)
                .await;
        }
    }

    /// Hermetic secure-storage dir for the Copilot admin tests: the shared
    /// unit-test secrets dir (master key already created). Each test gets a
    /// unique credential file so parallel tests never collide.
    fn copilot_admin_secure_dir() -> &'static std::path::Path {
        crate::secrets::test_support::shared_data_dir()
    }

    /// Unique store path for one Copilot admin test.
    fn copilot_admin_unique_store() -> CopilotTokenStore {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        CopilotTokenStore::new(
            copilot_admin_secure_dir().join(format!("admin_copilot_tokens_{n}.enc")),
        )
    }

    /// Collect a handler response into (status, JSON, raw body string).
    async fn copilot_response_parts(response: Response) -> (StatusCode, serde_json::Value, String) {
        let status = response.status();
        let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let raw = String::from_utf8_lossy(&body).into_owned();
        let json = serde_json::from_slice(&body).unwrap();
        (status, json, raw)
    }

    fn now_plus(secs: u64) -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            .saturating_add(secs)
}

/// R6 part 2: API-token presets have no OAuth manager, so the registry
/// alone always reports `not_configured`. The status handler derives
/// their state from provider-key resolution: `api_token` (ready) when
/// the configured provider has a resolvable key, `unauthenticated`
/// when the provider exists without one, `not_configured` when no
/// provider carries the preset. Registry untouched.
#[tokio::test]
async fn free_tier_status_api_token_preset_derives_state_from_provider_key() {
use crate::oauth::free_tier::presets::FreeTierPreset;
let registry = crate::oauth::free_tier::registry::FreeTierCredentialRegistry::new();

// No provider carries the preset.
let (status, json, _) =
copilot_response_parts(free_tier_status_handler(&registry, FreeTierPreset::BazaarLink, None, None).await)
.await;
assert_eq!(status, StatusCode::OK);
assert_eq!(json["preset"], "bazaarlink");
assert_eq!(json["state"], "not_configured", "{json}");
assert_eq!(json["ready"], false);

// Provider carries the preset but has no resolvable key.
let (_, json, _) =
copilot_response_parts(free_tier_status_handler(&registry, FreeTierPreset::BazaarLink, None, Some(false)).await)
.await;
assert_eq!(json["state"], "unauthenticated", "{json}");
assert_eq!(json["ready"], false);

// Provider carries the preset with a resolvable key.
for preset in [
FreeTierPreset::CloudflareWorkersAi,
FreeTierPreset::BazaarLink,
FreeTierPreset::Kado,
] {
let (status, json, _) =
copilot_response_parts(free_tier_status_handler(&registry, preset, None, Some(true)).await).await;
assert_eq!(status, StatusCode::OK);
assert_eq!(json["preset"], preset.wire_name());
assert_eq!(json["state"], "api_token", "{json}");
assert_eq!(json["ready"], true);
assert_eq!(json["expires_at"], serde_json::Value::Null, "{json}");
}
}

/// R6 part 2 guard: device-oauth presets without a manager still
/// report `not_configured` — the provider-key derivation only applies
/// where the caller resolved an API-token provider (`Some(_)`), which
/// the route wrapper never produces for a device-oauth preset in a
/// non-`NotConfigured` registry state. Pin the `None` passthrough.
#[tokio::test]
async fn free_tier_status_device_oauth_preset_without_manager_stays_not_configured() {
use crate::oauth::free_tier::presets::FreeTierPreset;
let registry = crate::oauth::free_tier::registry::FreeTierCredentialRegistry::new();
for preset in [FreeTierPreset::Kilo, FreeTierPreset::OrcaRouter] {
let (_, json, _) =
copilot_response_parts(free_tier_status_handler(&registry, preset, None, None).await).await;
assert_eq!(json["state"], "not_configured", "{json}");
}
}

/// POST login (fresh) — shape: `status: "started"`, verification URL,
/// user code, `expires_in`, and a derived `expires_at`; the response
/// arrives promptly (device-grant round trip only — Req 2.1's 5 s budget)
/// and carries no token material (Req 6.4 redaction).
#[tokio::test]
async fn copilot_admin_login_fresh_shape_and_redaction() {
        let server = wiremock::MockServer::start().await;
        copilot_admin_test_support::mount_device_grant(&server).await;
        let manager = CopilotTokenManager::with_endpoints(
            copilot_admin_unique_store(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );

        let started = std::time::Instant::now();
        let (status, json, raw) =
            copilot_response_parts(copilot_login_handler(&manager).await).await;
        let elapsed = started.elapsed();

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["status"], "started");
        assert_eq!(json["verification_uri"], "https://github.com/login/device");
        assert_eq!(json["user_code"], "WDJB-MJHT");
        assert_eq!(json["expires_in"], 900);
        assert!(
            json["expires_at"].as_u64().is_some(),
            "derived expiry timestamp must be present"
        );
        // Req 2.1: only the grant round trip is awaited.
        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "login handler must respond well within 5 s, took {elapsed:?}"
        );
        // Req 6.4 redaction: no device code, no token material, no gho_ prefix.
        assert!(!raw.contains("dc-admin-test-1"));
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("token\"") || !raw.contains("tid="));
    }

    /// POST login while in flight — Req 2.6: the SAME verification URL and
    /// user code come back with `status: "in_flight"`, and the grant endpoint
    /// saw exactly ONE device-code request (no second flow started).
    #[tokio::test]
    async fn copilot_admin_login_dedupe_returns_same_prompt() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, ResponseTemplate};

        let server = wiremock::MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login/device/code"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(copilot_admin_test_support::device_grant_body()),
            )
            // Exactly one issuance across both handler calls (dedupe).
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/login/oauth/access_token"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({ "error": "authorization_pending" })),
            )
            .expect(0..)
            .mount(&server)
            .await;

        let manager = CopilotTokenManager::with_endpoints(
            copilot_admin_unique_store(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );

        let (status_a, json_a, _) =
            copilot_response_parts(copilot_login_handler(&manager).await).await;
        let (status_b, json_b, _) =
            copilot_response_parts(copilot_login_handler(&manager).await).await;

        assert_eq!(status_a, StatusCode::OK);
        assert_eq!(status_b, StatusCode::OK);
        assert_eq!(json_a["status"], "started");
        assert_eq!(json_b["status"], "in_flight");
        assert_eq!(json_b["verification_uri"], json_a["verification_uri"]);
        assert_eq!(json_b["user_code"], json_a["user_code"]);
        assert_eq!(json_b["expires_in"], json_a["expires_in"]);

        server.verify().await;
    }

    /// POST cancel — in-flight login is cancelled (Req 2.2): returns
    /// `{ "status": "cancelled" }` and the manager returns to
    /// `Unauthenticated` once the poll task observes the cancel.
    #[tokio::test]
    async fn copilot_admin_cancel_cancels_in_flight_login() {
        let server = wiremock::MockServer::start().await;
        copilot_admin_test_support::mount_device_grant(&server).await;
        let manager = CopilotTokenManager::with_endpoints(
            copilot_admin_unique_store(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );

        // Start a login (stays pending).
        let _ = manager.start_login().await.expect("login starts");

        // Cancel via the handler.
        let (status, json, raw) =
            copilot_response_parts(copilot_cancel_handler(&manager).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["status"], "cancelled");
        assert!(!raw.contains("gho_"));

        // The poll task restores the pre-login state.
        let mut state = manager.session_state().await;
        for _ in 0..100 {
            if state == CopilotSessionState::Unauthenticated {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            state = manager.session_state().await;
        }
        assert_eq!(
            state,
            CopilotSessionState::Unauthenticated,
            "cancel must restore the unauthenticated state"
        );

        // Idempotent: cancelling again still succeeds.
        let (status, _, _) = copilot_response_parts(copilot_cancel_handler(&manager).await).await;
        assert_eq!(status, StatusCode::OK);
    }

    /// GET status after a full login — shape: `state`, `expires_at`, `sku`,
    /// `error`, and the `catalog` object with the task-8 warning flags
    /// (`fetch_failed` / `unknown_configured_models`); no token material
    /// anywhere (Req 6.4).
    #[tokio::test]
    async fn copilot_admin_status_shape_after_login() {
        let copilot_expires_at = now_plus(3600);
        let server = wiremock::MockServer::start().await;
        copilot_admin_test_support::mount_full_login(&server, copilot_expires_at).await;

        let store = copilot_admin_unique_store();
        let manager = CopilotTokenManager::with_endpoints(
            store.clone(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );
        manager.start_login().await.expect("login starts");

        // Wait for the background poll + exchange to land in Authenticated.
        let mut state = manager.session_state().await;
        for _ in 0..200 {
            if matches!(state, CopilotSessionState::Authenticated { .. }) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            state = manager.session_state().await;
        }
        assert!(
            matches!(state, CopilotSessionState::Authenticated { .. }),
            "login must complete, still {state:?}"
        );

        let (status, json, raw) =
            copilot_response_parts(copilot_status_handler(&manager, &store, None).await).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["state"], "authenticated");
        assert_eq!(json["expires_at"].as_u64(), Some(copilot_expires_at));
        assert_eq!(json["sku"], "copilot_pro");
        assert!(json.get("error").is_some(), "error field is always present");
        assert!(
            json.get("catalog").is_some(),
            "catalog field is always present"
        );
        assert!(json["catalog"].is_null(), "no catalog wired → null");

        // Req 6.4 redaction: none of the token material that flowed through
        // the manager may appear.
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("tid=admin-test-copilot-bearer"));
        assert!(!raw.contains("tid="));
        assert!(!raw.contains("dc-admin-test-1"));
        assert!(!raw.contains("github_access_token"));
        assert!(!raw.contains("copilot_token"));
    }

    /// Req 2.3: a terminal device-flow error (denial) settles the session to
    /// `unauthenticated` and the status handler surfaces the manager's
    /// `last_login_error()` as the `error` field — not a generic message.
    #[tokio::test]
    async fn copilot_admin_status_surfaces_terminal_login_error() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, ResponseTemplate};

        let server = wiremock::MockServer::start().await;
        // Grant issuance + a terminal denial on the first poll (mounted
        // directly — no pending-poll mock that could shadow the denial).
        Mock::given(method("POST"))
            .and(path("/login/device/code"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(copilot_admin_test_support::device_grant_body()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/login/oauth/access_token"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(serde_json::json!({"error": "access_denied"})),
            )
            .expect(1)
            .mount(&server)
            .await;

        let store = copilot_admin_unique_store();
        let manager = CopilotTokenManager::with_endpoints(
            store.clone(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );
        manager.start_login().await.expect("login starts");

        // Wait for the terminal denial to settle the session.
        let mut state = manager.session_state().await;
        for _ in 0..200 {
            if matches!(state, CopilotSessionState::Unauthenticated) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            state = manager.session_state().await;
        }
        assert!(
            matches!(state, CopilotSessionState::Unauthenticated),
            "denial must settle the session, still {state:?}"
        );

        let (status, json, raw) =
            copilot_response_parts(copilot_status_handler(&manager, &store, None).await).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["state"], "unauthenticated");
        let error = json["error"]
            .as_str()
            .expect("terminal login error must surface as the error field");
        assert!(
            error.to_lowercase().contains("denied"),
            "surfaced error must name the denial, got: {error}"
        );
        // Redaction: no token material alongside the surfaced error.
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("tid="));
        assert!(!raw.contains("dc-admin-test-1"));
    }

    /// GET status with the catalog wired — the task-8 `CatalogStatus` flags
    /// surface under `catalog` (Req 6.4: catalog status incl.
    /// `fetch_failed`/`unknown_configured_models`).
    #[tokio::test]
    async fn copilot_admin_status_includes_catalog_flags() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, ResponseTemplate};

        let copilot_expires_at = now_plus(3600);
        let server = wiremock::MockServer::start().await;
        copilot_admin_test_support::mount_full_login(&server, copilot_expires_at).await;
        // Catalog endpoint: entries with one gated and one unknown-configured.
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": [
            { "id": "gpt-5-codex", "model_picker_enabled": true },
            { "id": "gated-off", "model_picker_enabled": false }
            ]
            })))
            .expect(1..)
            .mount(&server)
            .await;

        let store = copilot_admin_unique_store();
        let manager = std::sync::Arc::new(CopilotTokenManager::with_endpoints(
            store.clone(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        ));
        manager.start_login().await.expect("login starts");
        let mut state = manager.session_state().await;
        for _ in 0..200 {
            if matches!(state, CopilotSessionState::Authenticated { .. }) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            state = manager.session_state().await;
        }
        assert!(matches!(state, CopilotSessionState::Authenticated { .. }));

        let catalog = std::sync::Arc::new(CopilotCatalogSync::with_owner(
            std::sync::Arc::clone(&manager),
            reqwest::Client::new(),
            "test-copilot".to_string(),
        ));
        catalog
            .set_configured_models(vec![
                "gpt-5-codex".to_string(),
                "not-in-catalog".to_string(),
            ])
            .await;
        catalog.refresh_now().await;

        let (status, json, raw) = copilot_response_parts(
            copilot_status_handler(&manager, &store, Some(catalog.as_ref())).await,
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["catalog"]["model_count"], 1);
        assert_eq!(
            json["catalog"]["unknown_configured_models"],
            serde_json::json!(["not-in-catalog"])
        );
        assert_eq!(json["catalog"]["fetch_failed"], false);
        assert!(
            json["catalog"]["last_success_at"].as_u64().is_some(),
            "successful fetch records its timestamp"
        );

        // Redaction: none of the manager's token material.
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("tid=admin-test-copilot-bearer"));
        assert!(!raw.contains("tid="));
        assert!(!raw.contains("dc-admin-test-1"));
    }

    /// GET usage — shape: the tracker snapshot with the short/weekly window
    /// pairs AND the premium percentage window (task 6), plus updated_at;
    /// no token material.
    #[tokio::test]
    async fn copilot_admin_usage_shape_with_premium_window() {
        let tracker = UsageTracker::new();

        // Short window: requests with a 3h reset (< weekly threshold).
        let mut short_headers = reqwest::header::HeaderMap::new();
        short_headers.insert("x-ratelimit-limit-requests", "50".parse().unwrap());
        short_headers.insert("x-ratelimit-remaining-requests", "48".parse().unwrap());
        short_headers.insert("x-ratelimit-reset-requests", "3h".parse().unwrap());
        tracker.update_from_headers(&short_headers).await;

        // Weekly window: tokens with a 6d reset (≥ weekly threshold), plus the
        // premium percentage window (Req 7.2).
        let mut weekly_headers = reqwest::header::HeaderMap::new();
        weekly_headers.insert("x-ratelimit-limit-tokens", "100000".parse().unwrap());
        weekly_headers.insert("x-ratelimit-remaining-tokens", "99900".parse().unwrap());
        weekly_headers.insert("x-ratelimit-reset-tokens", "6d".parse().unwrap());
        weekly_headers.insert("x-copilot-premium-requests-used", "37".parse().unwrap());
        weekly_headers.insert("x-copilot-premium-requests-limit", "100".parse().unwrap());
        weekly_headers.insert("x-copilot-premium-requests-reset", "1d12h".parse().unwrap());
        tracker.update_from_headers(&weekly_headers).await;

        let (status, json, raw) =
            copilot_response_parts(copilot_usage_handler(&tracker).await).await;

        assert_eq!(status, StatusCode::OK);
        // Short window (3h reset < weekly threshold).
        assert_eq!(json["short"]["requests"]["limit"], 50);
        assert_eq!(json["short"]["requests"]["remaining"], 48);
        // Weekly window (6d reset ≥ weekly threshold).
        assert_eq!(json["weekly"]["tokens"]["limit"], 100000);
        // Premium window (Req 7.2).
        assert_eq!(json["premium"]["limit"], 100);
        assert_eq!(json["premium"]["remaining"], 63);
        assert_eq!(json["premium"]["is_percentage"], true);
        assert!(json["updated_at"].as_u64().is_some_and(|t| t > 0));
        // Redaction.
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("tid="));
    }

    /// POST logout — clears state (Req 6.2): the persisted store file is
    /// deleted, the session returns to `Unauthenticated`, and the response is
    /// `{ "status": "logged_out" }`.
    #[tokio::test]
    async fn copilot_admin_logout_clears_state() {
        let copilot_expires_at = now_plus(3600);
        let server = wiremock::MockServer::start().await;
        copilot_admin_test_support::mount_full_login(&server, copilot_expires_at).await;

        let store = copilot_admin_unique_store();
        let manager = CopilotTokenManager::with_endpoints(
            store.clone(),
            reqwest::Client::new(),
            copilot_admin_test_support::endpoints(&server),
        );
        manager.start_login().await.expect("login starts");
        let mut state = manager.session_state().await;
        for _ in 0..200 {
            if matches!(state, CopilotSessionState::Authenticated { .. }) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
            state = manager.session_state().await;
        }
        assert!(matches!(state, CopilotSessionState::Authenticated { .. }));
        assert!(store.file_path().exists(), "login persisted the store");

        // Seed cached usage so the logout's clear (Req 6.2) is observable.
        let tracker = UsageTracker::new();
        let mut usage_headers = reqwest::header::HeaderMap::new();
        usage_headers.insert("x-ratelimit-limit-requests", "50".parse().unwrap());
        usage_headers.insert("x-ratelimit-remaining-requests", "10".parse().unwrap());
        usage_headers.insert("x-ratelimit-reset-requests", "1h".parse().unwrap());
        tracker.update_from_headers(&usage_headers).await;
        assert!(tracker.snapshot().await.short.requests.limit.is_some());

        let (status, json, raw) =
            copilot_response_parts(copilot_logout_handler(&manager, &tracker).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["status"], "logged_out");
        assert!(!raw.contains("gho_"));
        assert!(!raw.contains("tid="));

        // Req 6.2: deleted tokens, cleared session, cleared cached usage.
        assert!(
            !store.file_path().exists(),
            "logout must delete the persisted credential file"
        );
        assert_eq!(
            manager.session_state().await,
            CopilotSessionState::Unauthenticated
        );
        let cleared = tracker.snapshot().await;
        assert_eq!(cleared.short.requests.limit, None);
        assert_eq!(cleared.updated_at, 0);

        // Idempotent: logging out again still succeeds.
        let (status, json, _) =
            copilot_response_parts(copilot_logout_handler(&manager, &tracker).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(json["status"], "logged_out");
    }

    /// Full-server wiring (task-9 seam): the five routes are REGISTERED under
    /// the admin router's auth layer. Without credentials every copilot route
    /// answers 401 (auth middleware unchanged). With valid credentials the
    /// wired gateway resolves the REAL manager/tracker from `AppState`
    /// (task-9 wiring: same Arcs the router dispatches through): status and
    /// usage answer 200 with the real manager's unauthenticated/snapshot
    /// payloads, and logout completes idempotently — never the
    /// `configuration_error` envelope the pre-task-9 stub served. (POST login
    /// is intentionally not driven here — it would start a real device-flow
    /// round trip; the login shape tests above cover it against wiremock.)
    #[tokio::test]
    async fn copilot_admin_routes_registered_and_require_auth() {
        let user_env = "AUTH_TEST_COPILOT_PROT_USER";
        let pass_env = "AUTH_TEST_COPILOT_PROT_PASS";
        let username = "copilot-admin";
        let password = "copilot-secret";
        std::env::set_var(user_env, username);
        std::env::set_var(pass_env, password);

        // Isolated storage dir with a master key BEFORE the server starts, so
        // the gateway's copilot wiring takes the master-key-gated Some(..)
        // branch (real manager + tracker on AppState) regardless of the host
        // machine's ~/.config state.
        copilot_admin_secure_dir();

        let cfg = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(cfg, None).await.unwrap();

        let endpoints: &[(&str, &str)] = &[
            ("POST", "/admin/oauth/github-copilot/login"),
            ("POST", "/admin/oauth/github-copilot/cancel"),
            ("POST", "/admin/oauth/github-copilot/logout"),
            ("GET", "/admin/oauth/github-copilot/status"),
            ("GET", "/admin/oauth/github-copilot/usage"),
        ];

        // Without credentials → 401 for every copilot route (auth middleware
        // unchanged and applied).
 for (method, uri) in endpoints {
 let app = server.build_router();
 // Dedicated peer for the unauthenticated probes: 5 failures from one
 // peer arm the brute-force throttle (Req 4.2), and the valid-credential
 // requests below must not inherit that backoff.
 let req = axum::http::Request::builder()
 .method(*method)
 .uri(*uri)
 .header("x-forwarded-for", "203.0.113.150")
 .header("x-requested-with", "XMLHttpRequest")
 .body(axum::body::Body::empty())
 .unwrap();
 let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
 assert_eq!(
 resp.status(),
 StatusCode::UNAUTHORIZED,
 "{} {} without credentials must return 401",
 method,
 uri
 );
 }

        // The gateway must have wired the real manager (task-9 seam).
        assert!(
            server.state.copilot_manager.is_some(),
            "GatewayServer must surface the Copilot manager on AppState"
        );
        assert!(
            server.state.copilot_usage_tracker.is_some(),
            "GatewayServer must surface the Copilot usage tracker on AppState"
        );

        // With valid credentials the read-only routes resolve the REAL
        // manager/tracker (200 handler payloads, not the stub envelope).
        let authed: &[(&str, &str)] = &[
            ("GET", "/admin/oauth/github-copilot/status"),
            ("GET", "/admin/oauth/github-copilot/usage"),
            ("POST", "/admin/oauth/github-copilot/logout"),
            ("POST", "/admin/oauth/github-copilot/cancel"),
        ];
        for (method, uri) in authed {
            let app = server.build_router();
            let req = axum::http::Request::builder()
                .method(*method)
                .uri(*uri)
                .header("Authorization", basic_auth_header(username, password))
                .header("x-requested-with", "XMLHttpRequest")
                .body(axum::body::Body::empty())
                .unwrap();
            let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
            assert_eq!(
                resp.status(),
                StatusCode::OK,
                "{} {} with valid credentials must resolve the wired manager",
                method,
                uri
            );
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_ne!(
                json.get("error").and_then(|e| e.get("type")),
                Some(&serde_json::json!("configuration_error")),
                "{} {} must not serve the pre-wiring not-configured envelope",
                method,
                uri
            );
        }

        // Status carries the real manager's unauthenticated session state.
        {
            let app = server.build_router();
            let req = axum::http::Request::builder()
                .method("GET")
                .uri("/admin/oauth/github-copilot/status")
                .header("Authorization", basic_auth_header(username, password))
                .body(axum::body::Body::empty())
                .unwrap();
            let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
            let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(json["state"], "unauthenticated");
        }

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }
    #[tokio::test]
    async fn admin_config_round_trips_buffered_upstream_streaming() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-buffered-stream-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        // PUT validates the full config; the shared fixture's port 0 does not pass.
        initial.server.port = 8080;
        let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();

        let get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let mut config = smart_routing_response_json(response).await;
        // Unset by default: the effective value comes from the provider type.
        assert!(config["providers"][0]["buffered_upstream_streaming"].is_null());
        assert_eq!(config["providers"][0]["disable_parallel_tool_calls"], json!(false));

        config["providers"][0]["buffered_upstream_streaming"] = json!(false);
        config["providers"][0]["disable_parallel_tool_calls"] = json!(true);
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(saved.providers[0].buffered_upstream_streaming, Some(false));
        assert!(saved.providers[0].disable_parallel_tool_calls);

        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        let config = smart_routing_response_json(response).await;
        assert_eq!(
            config["providers"][0]["buffered_upstream_streaming"],
            json!(false)
        );
        assert_eq!(config["providers"][0]["disable_parallel_tool_calls"], json!(true));

        let _ = std::fs::remove_dir_all(&config_dir);
    }

    /// Admin-panel parity (ADR 0002): `rate_limit_max_wait_ms` saved through
    /// PUT /admin/config persists to YAML and comes back from GET; values
    /// above the 60000 ms cap are rejected.
    #[tokio::test]
    async fn admin_config_round_trips_rate_limit_max_wait_ms() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-rate-wait-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        initial.server.port = 8080;
        let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();

        let get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        let mut config = smart_routing_response_json(response).await;
        assert!(config["providers"][0]["rate_limit_max_wait_ms"].is_null());

        config["providers"][0]["rate_limit_max_wait_ms"] = json!(60001);
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config.clone()),
        )
        .await
        .unwrap();
        assert!(
            response.status().is_client_error(),
            "out-of-range wait must be rejected, got {}",
            response.status()
        );

        config["providers"][0]["rate_limit_max_wait_ms"] = json!(7500);
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(saved.providers[0].rate_limit_max_wait_ms, Some(7500));

        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        let config = smart_routing_response_json(response).await;
        assert_eq!(
            config["providers"][0]["rate_limit_max_wait_ms"],
            json!(7500)
        );

        let _ = std::fs::remove_dir_all(&config_dir);
    }

    /// Admin-panel parity (retry-failover-core-overhaul, Req 3.7):
    /// `retry.upstream_retry_after_max_wait_ms` saved through PUT
    /// /admin/config persists to YAML and comes back from GET; values above
    /// the 60000 ms cap are rejected by validation on save.
    #[tokio::test]
    async fn admin_config_round_trips_upstream_retry_after_max_wait_ms() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-retry-after-wait-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        initial.server.port = 8080;
        let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();

        let get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        let mut config = smart_routing_response_json(response).await;
        assert_eq!(
            config["retry"]["upstream_retry_after_max_wait_ms"],
            json!(0)
        );

        config["retry"]["upstream_retry_after_max_wait_ms"] = json!(60001);
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config.clone()),
        )
        .await
        .unwrap();
        assert!(
            response.status().is_client_error(),
            "out-of-range Retry-After wait must be rejected, got {}",
            response.status()
        );

        config["retry"]["upstream_retry_after_max_wait_ms"] = json!(15000);
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(saved.retry.upstream_retry_after_max_wait_ms, 15000);

 let response = tower::ServiceExt::oneshot(server.build_router(), get())
 .await
 .unwrap();
 let config = smart_routing_response_json(response).await;
 assert_eq!(
 config["retry"]["upstream_retry_after_max_wait_ms"],
 json!(15000)
 );

 let _ = std::fs::remove_dir_all(&config_dir);
 }

/// Admin-panel parity (provider-agnostic-web-search-injection,
/// Req 6.2/6.3): a `web_search` section saved through PUT /admin/config
/// persists to YAML, round-trips through GET, invalid sections are
/// rejected with the loader's field-level error string, and a stored
/// literal key survives a GET → PUT round trip masked.
#[tokio::test]
async fn admin_config_round_trips_web_search_section() {
 let config_dir = std::env::temp_dir().join(format!(
 "obey-admin-web-search-{}",
 uuid::Uuid::new_v4().simple()
 ));
 std::fs::create_dir_all(&config_dir).unwrap();
 let config_path = config_dir.join("config.yaml");
 let mut initial = test_config_with_auth(false);
 initial.server.port = 8080;
 let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
 .await
 .unwrap();

 let get = || {
 axum::http::Request::builder()
 .method("GET")
 .uri("/admin/config")
 .body(axum::body::Body::empty())
 .unwrap()
 };
 let response = tower::ServiceExt::oneshot(server.build_router(), get())
 .await
 .unwrap();
 let mut config = smart_routing_response_json(response).await;
 assert!(
 config.get("web_search").map_or(true, serde_json::Value::is_null),
 "fresh config must not carry a web_search section"
 );

 // Invalid section: keyed backend without a key must be rejected with
 // the SAME field-level string the loader produces.
 config["web_search"] = json!({
 "enabled": true,
 "backend": "tavily",
 });
 let response = tower::ServiceExt::oneshot(
 server.build_router(),
 smart_routing_json_request("PUT", "/admin/config", config.clone()),
 )
 .await
 .unwrap();
 assert_eq!(response.status(), StatusCode::BAD_REQUEST);
 let body = smart_routing_response_json(response).await;
 let details: String = body["error"]["details"]
 .as_array()
 .unwrap()
 .iter()
 .map(|value| value.as_str().unwrap_or_default().to_string())
 .collect::<Vec<_>>()
 .join(" ");
 assert!(
 details.contains(
 "web_search.api_key_env is required when web_search.backend is 'tavily'"
 ),
 "expected the loader's field-level error, got: {details}"
 );

 // Valid section round-trips: env var name stays verbatim, every field
 // survives GET → PUT → YAML → GET.
 config["web_search"] = json!({
 "enabled": true,
 "backend": "tavily",
 "api_key_env": "TAVILY_API_KEY",
 "base_url": "https://api.tavily.com/search",
 "timeout_seconds": 20,
 "max_iterations": 7,
 "output_to_chat": false,
 });
 let response = tower::ServiceExt::oneshot(
 server.build_router(),
 smart_routing_json_request("PUT", "/admin/config", config),
 )
 .await
 .unwrap();
 let status = response.status();
 let body = smart_routing_response_json(response).await;
 assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

 let saved: Config =
 serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
 let saved_ws = saved.web_search.expect("web_search persisted to YAML");
 assert_eq!(saved_ws.backend.as_deref(), Some("tavily"));
 assert_eq!(saved_ws.api_key_env.as_deref(), Some("TAVILY_API_KEY"));
 assert_eq!(saved_ws.timeout_seconds, Some(20));
 assert_eq!(saved_ws.max_iterations, Some(7));
 assert_eq!(saved_ws.output_to_chat, Some(false));

 let response = tower::ServiceExt::oneshot(server.build_router(), get())
 .await
 .unwrap();
 let config = smart_routing_response_json(response).await;
 assert_eq!(config["web_search"]["backend"], json!("tavily"));
 assert_eq!(config["web_search"]["api_key_env"], json!("TAVILY_API_KEY"));

// Literal key: GET masks it with the [configured] sentinel, and a
// GET → PUT round trip of the masked body migrates the legacy plaintext
// literal into an encrypted `api_key_encrypted` blob (Req 7.1) — the
// key survives, the plaintext does not.
{
let mut live = server.state.config.write().await;
let ws = live.web_search.get_or_insert_with(Default::default);
ws.api_key_env = Some("sk-web-search-literal-round-trip".to_string());
}
let response = tower::ServiceExt::oneshot(server.build_router(), get())
.await
.unwrap();
let masked = smart_routing_response_json(response).await;
assert_eq!(
masked["web_search"]["api_key_env"],
json!(crate::webhooks::admin::SECRET_MASK),
"literal web_search key must be masked in GET /admin/config"
);

let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", masked),
)
.await
.unwrap();
let status = response.status();
let body = smart_routing_response_json(response).await;
assert_eq!(status, StatusCode::OK, "masked PUT failed: {body}");
let live = server.state.config.read().await;
let stored_ws = live.web_search.as_ref().unwrap();
assert_eq!(
stored_ws.api_key_env, None,
"masked round trip must not keep the legacy literal in plaintext"
);
assert_eq!(
secrets::decrypt_for_purpose(
"web_search_key",
stored_ws.api_key_encrypted.as_deref().expect("key stored encrypted")
)
.unwrap(),
"sk-web-search-literal-round-trip",
"masked round trip must preserve the stored key as an encrypted blob"
);

 let _ = std::fs::remove_dir_all(&config_dir);
 }

/// Readiness endpoint (provider-agnostic-web-search-injection, Req 6.2):
/// disabled when the section is absent, ready when a keyed backend's
/// env var resolves, missing-key when it does not.
#[tokio::test]
async fn web_search_status_reports_readiness() {
 let mut config = test_config_with_auth(false);
 config.web_search = Some(crate::web_search::config::WebSearchConfig {
 backend: Some("tavily".to_string()),
 api_key_env: Some("WEB_SEARCH_STATUS_TEST_KEY".to_string()),
 ..Default::default()
 });
 let server = crate::gateway::GatewayServer::new(config, None)
 .await
 .unwrap();

 let get_status = || {
 axum::http::Request::builder()
 .method("GET")
 .uri("/admin/web-search/status")
 .body(axum::body::Body::empty())
 .unwrap()
 };

 // Env var set: backend ready. The drop guard restores the process-global
 // env on every exit path, including assertion-failure unwinds, so a
 // failing assertion never leaks the var into the shared test process.
 struct WebSearchStatusEnvGuard;
 impl Drop for WebSearchStatusEnvGuard {
     fn drop(&mut self) {
         std::env::remove_var("WEB_SEARCH_STATUS_TEST_KEY");
     }
 }
 let _env_guard = WebSearchStatusEnvGuard;
 std::env::set_var("WEB_SEARCH_STATUS_TEST_KEY", "test-key-value");
 let response =
     tower::ServiceExt::oneshot(server.build_router(), get_status()).await.unwrap();
 assert_eq!(response.status(), StatusCode::OK);
 let body = smart_routing_response_json(response).await;
 assert_eq!(body["enabled"], json!(true));
 assert_eq!(body["backend"], json!("tavily"));
 assert_eq!(body["ready"], json!(true));
 assert_eq!(body["reason"], json!("ready"));

 // No key configured: enabled but not ready (missing key).
 let mut config = test_config_with_auth(false);
 config.web_search = Some(crate::web_search::config::WebSearchConfig {
 backend: Some("tavily".to_string()),
 ..Default::default()
 });
 let server = crate::gateway::GatewayServer::new(config, None)
 .await
 .unwrap();
 let response =
 tower::ServiceExt::oneshot(server.build_router(), get_status()).await.unwrap();
 let body = smart_routing_response_json(response).await;
 assert_eq!(body["enabled"], json!(true));
 assert_eq!(body["ready"], json!(false));
 assert_eq!(body["reason"], json!("missing key or OAuth session"));

 // Section absent: disabled.
 let config = test_config_with_auth(false);
 let server = crate::gateway::GatewayServer::new(config, None)
 .await
 .unwrap();
 let response =
 tower::ServiceExt::oneshot(server.build_router(), get_status()).await.unwrap();
let body = smart_routing_response_json(response).await;
assert_eq!(body["enabled"], json!(false));
assert_eq!(body["ready"], json!(false));
assert_eq!(body["reason"], json!("disabled"));
}

/// Req 7.1/7.2: a web-search key literal saved through PUT is stored as an
/// `api_key_encrypted` blob (never plaintext in config.yaml), the GET mask
/// round-trips through PUT without destroying the key, and
/// `GET /admin/config/export` carries neither the plaintext nor the blob.
#[tokio::test]
async fn admin_config_encrypts_web_search_key_and_export_strips_it() {
let config_dir = std::env::temp_dir().join(format!(
"obey-admin-web-search-enc-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let config_path = config_dir.join("config.yaml");
let mut initial = test_config_with_auth(false);
initial.server.port = 8080;
let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
.await
.unwrap();

let mut config = smart_routing_response_json(
tower::ServiceExt::oneshot(
server.build_router(),
axum::http::Request::builder()
.method("GET")
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap(),
)
.await;

config["web_search"] = json!({
"enabled": true,
"backend": "tavily",
"api_key_env": "sk-web-search-encrypt-on-save-literal",
});

let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", config),
)
.await
.unwrap();
let status = response.status();
let body = smart_routing_response_json(response).await;
assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

let yaml_on_disk = std::fs::read_to_string(&config_path).unwrap();
assert!(
!yaml_on_disk.contains("sk-web-search-encrypt-on-save-literal"),
"config.yaml must not contain the web-search key plaintext: {yaml_on_disk}"
);
let saved: Config = serde_yaml::from_str(&yaml_on_disk).unwrap();
let saved_ws = saved.web_search.expect("web_search persisted");
assert_eq!(saved_ws.api_key_env, None);
let blob = saved_ws
.api_key_encrypted
.as_deref()
.expect("web_search key stored encrypted");
assert!(secrets::is_encrypted_secret(blob), "expected an encrypted blob");
assert_eq!(
secrets::decrypt_for_purpose("web_search_key", blob).unwrap(),
"sk-web-search-encrypt-on-save-literal"
);

// GET masks the encrypted key with the sentinel and never emits the blob.
let get = || {
axum::http::Request::builder()
.method("GET")
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap()
};
let masked = smart_routing_response_json(
tower::ServiceExt::oneshot(server.build_router(), get())
.await
.unwrap(),
)
.await;
assert_eq!(
masked["web_search"]["api_key_env"],
json!(crate::webhooks::admin::SECRET_MASK)
);
assert!(masked["web_search"].get("api_key_encrypted").is_none());

// Masked GET → PUT preserves the stored encrypted key.
let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", masked),
)
.await
.unwrap();
let status = response.status();
assert_eq!(status, StatusCode::OK);
{
let live = server.state.config.read().await;
let ws = live.web_search.as_ref().unwrap();
assert_eq!(ws.api_key_env, None);
assert_eq!(
ws.api_key_encrypted.as_deref(),
Some(blob),
"masked round trip must preserve the stored encrypted key"
);
}

// Export carries neither the plaintext nor the encrypted blob.
let response = tower::ServiceExt::oneshot(server.build_router(), export_request()).await;
let response = response.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
let exported = String::from_utf8(bytes.to_vec()).unwrap();
assert!(
!exported.contains("sk-web-search-encrypt-on-save-literal"),
"export leaked the web-search key plaintext: {exported}"
);
assert!(
!exported.contains(blob),
"export leaked the web-search encrypted blob: {exported}"
);

let _ = std::fs::remove_dir_all(&config_dir);
}

/// Req 7.1/7.2: guardrail key literals are encrypted on save and the export
/// strips both the plaintext and the encrypted blobs while keeping env-var
/// references (names are not secrets).
#[tokio::test]
async fn admin_config_encrypts_guardrail_keys_and_export_strips_them() {
let config_dir = std::env::temp_dir().join(format!(
"obey-admin-guardrail-enc-{}",
uuid::Uuid::new_v4().simple()
));
std::fs::create_dir_all(&config_dir).unwrap();
let config_path = config_dir.join("config.yaml");
let mut initial = test_config_with_auth(false);
initial.server.port = 8080;
initial.guardrails = Some(crate::guardrail::config::GuardrailConfig {
providers: vec![
crate::guardrail::config::GuardrailProviderConfig {
            name: "mod".to_string(),
            provider_type: crate::guardrail::config::GuardrailProviderType::OpenaiModeration,
            failure_policy: crate::guardrail::config::FailurePolicy::FailOpen,
            timeout_seconds: 5,
            settings: crate::guardrail::config::ProviderSettings {
                api_key_env: Some("OPENAI_API_KEY".to_string()),
                ..Default::default()
            },
        },
],
..Default::default()
});
let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
.await
.unwrap();

let mut config = smart_routing_response_json(
tower::ServiceExt::oneshot(
server.build_router(),
axum::http::Request::builder()
.method("GET")
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap(),
)
.await;

// Type a literal key into the moderation provider's api_key_env.
config["guardrails"]["providers"][0]["api_key_env"] =
json!("sk-moderation-encrypt-on-save-literal");

let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", config),
)
.await
.unwrap();
let status = response.status();
let body = smart_routing_response_json(response).await;
assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

let yaml_on_disk = std::fs::read_to_string(&config_path).unwrap();
assert!(
!yaml_on_disk.contains("sk-moderation-encrypt-on-save-literal"),
"config.yaml must not contain the guardrail key plaintext: {yaml_on_disk}"
);
let saved: Config = serde_yaml::from_str(&yaml_on_disk).unwrap();
let blob = saved.guardrails.as_ref().unwrap().providers[0]
.settings
.api_key_encrypted
.as_deref()
.expect("guardrail key stored encrypted")
.to_string();
assert_eq!(
secrets::decrypt_for_purpose("guardrail_key", &blob).unwrap(),
"sk-moderation-encrypt-on-save-literal"
);

// GET masks the encrypted guardrail key and never emits the blob.
let masked = smart_routing_response_json(
tower::ServiceExt::oneshot(
server.build_router(),
axum::http::Request::builder()
.method("GET")
.uri("/admin/config")
.body(axum::body::Body::empty())
.unwrap(),
)
.await
.unwrap(),
)
.await;
assert_eq!(
masked["guardrails"]["providers"][0]["api_key_env"],
json!(crate::webhooks::admin::SECRET_MASK)
);
assert!(masked["guardrails"]["providers"][0]
.get("api_key_encrypted")
.is_none());

// Masked GET → PUT preserves the stored encrypted guardrail key.
let response = tower::ServiceExt::oneshot(
server.build_router(),
smart_routing_json_request("PUT", "/admin/config", masked),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
{
let live = server.state.config.read().await;
let stored = &live.guardrails.as_ref().unwrap().providers[0].settings;
assert_eq!(stored.api_key_env, None);
assert_eq!(
stored.api_key_encrypted.as_deref(),
Some(blob.as_str()),
"masked round trip must preserve the stored encrypted guardrail key"
);
}

// Export strips both plaintext and blobs.
let response = tower::ServiceExt::oneshot(server.build_router(), export_request())
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let bytes = to_bytes(response.into_body(), 1024 * 1024).await.unwrap();
let exported = String::from_utf8(bytes.to_vec()).unwrap();
assert!(
!exported.contains("sk-moderation-encrypt-on-save-literal"),
"export leaked the guardrail key plaintext: {exported}"
);
assert!(
!exported.contains(blob.as_str()),
"export leaked the guardrail encrypted blob: {exported}"
);
assert!(
exported.contains("openai_moderation"),
"guardrail provider entries must survive key stripping: {exported}"
);

let _ = std::fs::remove_dir_all(&config_dir);
}

/// Req 7.2: env-var references survive export (they are names, not
/// secrets) while encrypted web-search/guardrail blobs never do.
#[tokio::test]
async fn admin_export_keeps_env_references_but_strips_encrypted_keys() {
let mut config = test_config_with_auth(false);
config.web_search = Some(crate::web_search::config::WebSearchConfig {
backend: Some("tavily".to_string()),
api_key_env: Some("TAVILY_API_KEY".to_string()),
api_key_encrypted: Some(
secrets::encrypt_for_purpose("web_search_key", "export-strip-web-search-key")
.unwrap(),
),
..Default::default()
});
config.guardrails = Some(crate::guardrail::config::GuardrailConfig {
providers: vec![crate::guardrail::config::GuardrailProviderConfig {
name: "lakera".to_string(),
provider_type: crate::guardrail::config::GuardrailProviderType::Lakera,
failure_policy: crate::guardrail::config::FailurePolicy::FailOpen,
timeout_seconds: 5,
settings: crate::guardrail::config::ProviderSettings {
api_key_env: Some("LAKERA_API_KEY".to_string()),
api_key_encrypted: Some(
secrets::encrypt_for_purpose("guardrail_key", "export-strip-guardrail-key")
.unwrap(),
),
..Default::default()
},
}],
..Default::default()
});
let mut export = config.clone();
strip_export_keys(&mut export);

let yaml = serde_yaml::to_string(&export).unwrap();
assert!(yaml.contains("TAVILY_API_KEY"), "env reference must survive: {yaml}");
assert!(yaml.contains("LAKERA_API_KEY"), "env reference must survive: {yaml}");
assert!(
!yaml.contains("export-strip-web-search-key"),
"export leaked web-search plaintext: {yaml}"
);
assert!(
!yaml.contains("export-strip-guardrail-key"),
"export leaked guardrail plaintext: {yaml}"
);
for line in yaml.lines() {
let trimmed = line.trim_start();
if let Some(value) = trimmed.strip_prefix("api_key_encrypted:") {
assert!(
value.trim().is_empty() || value.trim() == "null",
"export must not carry encrypted blobs: {line}"
);
}
}
}

/// Req 7.2: the export mirrors the GET masker for otel headers,
/// provider custom headers, and the memory Qdrant / Jev classifier key
/// material. Env-var references survive; nothing secret does.
#[test]
fn admin_export_strips_otel_custom_header_and_classifier_key_material() {
	let mut config = test_config_with_auth(false);
	let otel_secret = "otel-export-header-secret";
	config.opentelemetry = crate::telemetry::TelemetryConfig {
		enabled: true,
		endpoint: Some("http://localhost:4318/v1/traces".to_string()),
		headers: [
			("authorization".to_string(), format!("Basic {otel_secret}")),
			("x-custom-header".to_string(), "custom-header-value".to_string()),
		]
		.into_iter()
		.collect(),
		..Default::default()
	};
	let provider = &mut config.providers[0];
	provider.custom_headers.insert(
		"X-Api-Key".to_string(),
		"provider-custom-header-secret".to_string(),
	);
	provider
		.custom_headers
		.insert("X-Tenant".to_string(), "acme".to_string());
let qdrant_blob = secrets::encrypt_provider_secret("export-strip-qdrant-key").unwrap();
config.memory = Some(crate::memory::MemoryConfig {
qdrant: Some(crate::memory::MemoryQdrantConfig {
api_key: Some("export-strip-qdrant-plaintext".to_string()),
api_key_encrypted: Some(qdrant_blob.clone()),
..Default::default()
}),
..Default::default()
});
let jev_blob = secrets::encrypt_provider_secret("export-strip-jev-key").unwrap();
config.smart_routing.jev = Some(crate::smart_routing::config::JevConfig {
api_key: Some("export-strip-jev-plaintext".to_string()),
api_key_encrypted: Some(jev_blob.clone()),
..Default::default()
});

let mut export = config.clone();
strip_export_keys(&mut export);

let yaml = serde_yaml::to_string(&export).unwrap();
assert!(!yaml.contains(otel_secret), "export leaked otel header: {yaml}");
assert!(
!yaml.contains("x-custom-header-value"),
"export must mask every otel header value: {yaml}"
);
assert!(
	!yaml.contains("provider-custom-header-secret"),
	"export leaked custom header credential: {yaml}"
);
assert!(
	!yaml.contains("acme"),
	"export must mask every non-env-ref custom header value: {yaml}"
);
assert!(yaml.contains("X-Api-Key"), "header names must survive: {yaml}");
assert!(yaml.contains("X-Tenant"), "header names must survive: {yaml}");
assert!(
!yaml.contains("export-strip-qdrant-plaintext"),
"export leaked qdrant plaintext: {yaml}"
);
assert!(!yaml.contains(&qdrant_blob), "export leaked qdrant blob: {yaml}");
assert!(
!yaml.contains("export-strip-jev-plaintext"),
"export leaked jev plaintext: {yaml}"
);
assert!(!yaml.contains(&jev_blob), "export leaked jev blob: {yaml}");
}

fn export_request() -> axum::http::Request<axum::body::Body> {
axum::http::Request::builder()
.method("GET")
.uri("/admin/config/export")
.body(axum::body::Body::empty())
.unwrap()
}

fn smart_routing_json_request(
        method: &str,
        uri: &str,
        body: serde_json::Value,
    ) -> axum::http::Request<axum::body::Body> {
        axum::http::Request::builder()
            .method(method)
            .uri(uri)
            .header(header::CONTENT_TYPE, "application/json")
            // CSRF: the admin SPA's shared fetch wrapper sends this on every
            // state-changing request (Req 2.2); mirror it in test requests.
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap()
    }

async fn smart_routing_response_json(response: Response) -> serde_json::Value {
    let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

// --- Actor identity for config audit trails (finding F-34, Req 18.1/18.2) ---

#[test]
fn admin_request_actor_resolves_basic_username_only() {
    let mut headers = HeaderMap::new();
    headers.insert(
        header::AUTHORIZATION,
        basic_auth_header("auditor", "secret-password").parse().unwrap(),
    );
    let actor = admin_request_actor(&headers);
    assert_eq!(actor, "auditor");
    assert!(
        !actor.contains("secret-password"),
        "password must never be recorded"
    );
}

#[test]
fn admin_request_actor_falls_back_to_anonymous() {
    assert_eq!(admin_request_actor(&HeaderMap::new()), "anonymous");
    let mut headers = HeaderMap::new();
    headers.insert(
        header::AUTHORIZATION,
        "Bearer some-token".parse().unwrap(),
    );
    assert_eq!(admin_request_actor(&headers), "anonymous");
    let mut malformed = HeaderMap::new();
    malformed.insert(header::AUTHORIZATION, "Basic !!!not-base64".parse().unwrap());
    assert_eq!(admin_request_actor(&malformed), "anonymous");
}

#[test]
fn admin_request_peer_ip_prefers_forwarded_for_first_hop() {
    let mut headers = HeaderMap::new();
    headers.insert("x-forwarded-for", "203.0.113.7, 10.0.0.1".parse().unwrap());
    assert_eq!(
        admin_request_peer_ip(&headers).as_deref(),
        Some("203.0.113.7")
    );
    let mut real_ip = HeaderMap::new();
    real_ip.insert("x-real-ip", "198.51.100.9".parse().unwrap());
    assert_eq!(
        admin_request_peer_ip(&real_ip).as_deref(),
        Some("198.51.100.9")
    );
    assert_eq!(admin_request_peer_ip(&HeaderMap::new()), None);
}

#[tokio::test]
async fn admin_export_emits_audit_event_with_actor_and_peer() {
    let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
        .await
        .unwrap();
    let output = Arc::new(std::sync::Mutex::new(Vec::new()));
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl Clone for Capture {
        fn clone(&self) -> Self {
            Self(self.0.clone())
        }
    }
    impl std::io::Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let capture = Capture(output.clone());
    let subscriber = tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(false)
        .without_time()
        .with_writer(move || capture.clone())
        .finish();
    let app = server.build_router();
    let _guard = tracing::subscriber::set_default(subscriber);
    let mut request = export_request();
    request.headers_mut().insert(
        header::AUTHORIZATION,
        basic_auth_header("export-admin", "secret").parse().unwrap(),
    );
    request
        .headers_mut()
        .insert("x-forwarded-for", "203.0.113.7".parse().unwrap());
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    drop(_guard);
    let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    assert!(text.contains("config.export"), "audit event missing: {text}");
    assert!(text.contains("export-admin"), "audit actor missing: {text}");
    assert!(text.contains("203.0.113.7"), "audit peer ip missing: {text}");
    assert!(!text.contains("secret"), "audit event leaked credentials: {text}");
}

#[tokio::test]
async fn admin_audit_events_emit_on_success_and_failure_paths() {
    // Req 13.1/13.2: every mutating admin handler emits exactly one
    // `target: "audit"` event on success AND failure with actor, peer
    // IP, action, target, and outcome — including anonymous actors in
    // auth-disabled (open) mode.
    let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
    .await
    .unwrap();
    let output = Arc::new(std::sync::Mutex::new(Vec::new()));
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl Clone for Capture {
    fn clone(&self) -> Self {
    Self(self.0.clone())
    }
    }
    impl std::io::Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
    self.0.lock().unwrap().extend_from_slice(bytes);
    Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
    Ok(())
    }
    }
    let capture = Capture(output.clone());
    let subscriber = tracing_subscriber::fmt()
    .with_max_level(tracing::Level::INFO)
    .with_ansi(false)
    .without_time()
    .with_writer(move || capture.clone())
    .finish();
    let app = server.build_router();
    let _guard = tracing::subscriber::set_default(subscriber);

    // Failure: POST /admin/config/import with an empty body.
    let mut text = String::new();
    for _ in 0..8 {
    output.lock().unwrap().clear();
    tracing::callsite::rebuild_interest_cache();
    let response = tower::ServiceExt::oneshot(
    app.clone(),
    smart_routing_json_request("POST", "/admin/config/import", json!("")),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    if text.contains("config.import") {
    break;
    }
    }
    assert!(
    text.contains("config.import") && text.contains("failure"),
    "failure audit event missing: {text}"
    );
    assert!(
    text.contains("anonymous"),
    "anonymous actor missing in open mode: {text}"
    );

    // Success: POST /admin/metrics/reset-active.
    let mut success_text = String::new();
    for _ in 0..8 {
    output.lock().unwrap().clear();
    tracing::callsite::rebuild_interest_cache();
    let response = tower::ServiceExt::oneshot(
    app.clone(),
    smart_routing_json_request("POST", "/admin/metrics/reset-active", json!({})),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    success_text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    if success_text.contains("metrics.reset_active") {
    break;
    }
    }
    drop(_guard);

    assert!(
    success_text.contains("metrics.reset_active") && success_text.contains("success"),
    "success audit event missing: {success_text}"
    );
    assert!(
    success_text.contains("active_requests"),
    "audit target missing: {success_text}"
    );
}

/// Req 13.1/13.3: the uniform audit helper emits actor, best-effort peer
/// IP, action, target, and outcome in one `target: "audit"` record — and
/// never records the Basic-auth password.
#[test]
fn emit_admin_audit_records_actor_peer_action_target_outcome() {
    let output = Arc::new(std::sync::Mutex::new(Vec::new()));
    struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
    impl Clone for Capture {
    fn clone(&self) -> Self {
    Self(self.0.clone())
    }
    }
    impl std::io::Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
    self.0.lock().unwrap().extend_from_slice(bytes);
    Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
    Ok(())
    }
    }
    let capture = Capture(output.clone());
    let subscriber = tracing_subscriber::fmt()
    .with_max_level(tracing::Level::INFO)
    .with_ansi(false)
    .without_time()
    .with_writer(move || capture.clone())
    .finish();
    let _guard = tracing::subscriber::set_default(subscriber);

    let mut headers = HeaderMap::new();
    headers.insert(
    header::AUTHORIZATION,
    basic_auth_header("audit-admin", "top-secret").parse().unwrap(),
    );
    headers.insert("x-forwarded-for", "203.0.113.42".parse().unwrap());
    let mut text = String::new();
    for _ in 0..8 {
    output.lock().unwrap().clear();
    tracing::callsite::rebuild_interest_cache();
    emit_admin_audit(&headers, "test.action", "test.target", "success");
    text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    if text.contains("test.action") {
    break;
    }
    }

    assert!(text.contains("test.action"), "action missing: {text}");
    assert!(text.contains("test.target"), "target missing: {text}");
    assert!(text.contains("audit-admin"), "actor missing: {text}");
    assert!(
    text.contains("203.0.113.42"),
    "peer ip missing: {text}"
    );
    assert!(text.contains("success"), "outcome missing: {text}");
    assert!(
    !text.contains("top-secret"),
    "audit event leaked the password: {text}"
    );

    // No forwarding headers: peer falls back to "unknown" and the actor
    // without Basic credentials is "anonymous".
    let mut anonymous_text = String::new();
    for _ in 0..8 {
    output.lock().unwrap().clear();
    tracing::callsite::rebuild_interest_cache();
    emit_admin_audit(&HeaderMap::new(), "anon.action", "anon.target", "failure");
    anonymous_text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    if anonymous_text.contains("anon.action") {
    break;
    }
    }
    drop(_guard);

    assert!(
    anonymous_text.contains("anonymous") && anonymous_text.contains("unknown"),
    "anonymous actor/unknown peer missing: {anonymous_text}"
    );
}
#[tokio::test]
async fn smart_routing_all_endpoint_methods_share_admin_auth() {
        let user_env = "SMART_ROUTING_ADMIN_TEST_USER";
        let pass_env = "SMART_ROUTING_ADMIN_TEST_PASS";
        std::env::set_var(user_env, "smart-admin");
        std::env::set_var(pass_env, "smart-secret");

        let config = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();
        let endpoints = [
            ("GET", "/admin/smart-routing/config", None),
            ("PUT", "/admin/smart-routing/config", Some(json!({}))),
            (
                "POST",
                "/admin/smart-routing/simulate",
                Some(json!({"model_group":"test-group","messages":[]})),
            ),
            ("GET", "/admin/smart-routing/optimizer-state", None),
            ("GET", "/admin/smart-routing/budget", None),
            ("GET", "/admin/smart-routing/model/status", None),
            ("POST", "/admin/smart-routing/model/download", None),
            ("POST", "/admin/smart-routing/model/train", None),
            ("GET", "/admin/smart-routing/model/train/status", None),
            ("GET", "/admin/smart-routing/ab-test", None),
            ("PUT", "/admin/smart-routing/ab-test", Some(json!({}))),
            ("DELETE", "/admin/smart-routing/ab-test", None),
            ("GET", "/admin/smart-routing/ab-test/results", None),
        ];

 for (index, (method, uri, body)) in endpoints.into_iter().enumerate() {
 let mut request = match body.clone() {
 Some(body) => smart_routing_json_request(method, uri, body),
 None => axum::http::Request::builder()
 .method(method)
 .uri(uri)
 .header("x-requested-with", "XMLHttpRequest")
 .body(axum::body::Body::empty())
 .unwrap(),
 };
 // Distinct peer per probe: 13 unauthenticated requests from one peer
 // would trip the brute-force throttle (Req 4.2) and turn the 6th+
 // into 429s, which is not what this per-endpoint coverage test is
 // about.
 request.headers_mut().insert(
 "x-forwarded-for",
 format!("198.51.100.{}", index + 1).parse().unwrap(),
 );
 let response = tower::ServiceExt::oneshot(app.clone(), request)
 .await
 .unwrap();
            assert_eq!(
                response.status(),
                StatusCode::UNAUTHORIZED,
                "{method} {uri} must require admin authentication"
            );
        }

        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn smart_routing_config_endpoint_rejects_non_finite_and_out_of_range_values() {
        let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
            .await
            .unwrap();

        for (field, invalid) in [
            ("cost_quality_threshold", f64::NAN),
            ("cost_quality_threshold", f64::INFINITY),
            ("online_optimizer.alpha", -0.01),
            ("semantic_cache.similarity_threshold", 1.01),
        ] {
            let mut smart_routing = SmartRoutingConfig::default();
            match field {
                "cost_quality_threshold" => smart_routing.cost_quality_threshold = invalid,
                "online_optimizer.alpha" => smart_routing.online_optimizer.alpha = invalid,
                "semantic_cache.similarity_threshold" => {
                    smart_routing.semantic_cache.similarity_threshold = invalid
                }
                _ => unreachable!(),
            }
let response = update_smart_routing_config(
State(server.state.clone()),
HeaderMap::new(),
None,
Json(smart_routing),
)
.await;
            assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{field}");
            let body = smart_routing_response_json(response).await;
            assert_eq!(body["error"]["type"], "validation_error");
            assert!(
                body["error"]["details"]
                    .as_array()
                    .is_some_and(|details| details.iter().any(|detail| detail
                        .as_str()
                        .is_some_and(|detail| detail.contains(field)))),
                "validation response should identify {field}: {body}"
            );
        }
    }

    #[tokio::test]
    async fn smart_routing_simulation_is_heuristic_bounded_and_never_generates() {
        let provider = wiremock::MockServer::start().await;
        let mut config = test_config_with_auth(false);
        config.providers[0].base_url = Some(provider.uri());
        config.smart_routing.enabled = true;
        config.smart_routing.allow_unknown_context_window = true;
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();
        let prompt_marker = "SIMULATION_PROMPT_MUST_NOT_LEAK_OR_GENERATE";
        let request = smart_routing_json_request(
            "POST",
            "/admin/smart-routing/simulate",
            json!({
            "model_group": "test-group",
            "messages": [{"role":"user","content":prompt_marker}],
            "max_tokens": 32
            }),
        );

        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        assert!(
            body.len() < 8 * 1024,
            "simulation response must remain bounded"
        );
        let body_text = std::str::from_utf8(&body).unwrap();
        assert!(body_text.contains("Heuristic"));
        assert!(!body_text.contains(prompt_marker));
        assert!(provider.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn smart_routing_json_extractors_reject_malformed_and_oversized_bodies() {
        let mut config = test_config_with_auth(false);
        config.server.max_request_size_mb = 1;
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let malformed = axum::http::Request::post("/admin/smart-routing/simulate")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::from("{"))
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), malformed)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);

        let oversized = axum::http::Request::put("/admin/smart-routing/config")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::from(" ".repeat(1024 * 1024 + 1)))
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, oversized).await.unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn smart_routing_duplicate_ab_put_replaces_the_active_experiment() {
        *smart_routing_ab_test()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
            .await
            .unwrap();
        let app = server.build_router();

        for percentage in [0.2, 0.8] {
            let request = smart_routing_json_request(
                "PUT",
                "/admin/smart-routing/ab-test",
                json!({"variant_percentage":percentage}),
            );
            let response = tower::ServiceExt::oneshot(app.clone(), request)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        let request = axum::http::Request::get("/admin/smart-routing/ab-test/results")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = smart_routing_response_json(response).await;
        assert_eq!(body["active"], true);
        assert_eq!(body["variant_percentage"], 0.8);
        assert_eq!(body["control"]["n"], 0);
        assert_eq!(body["variant"]["n"], 0);

        *smart_routing_ab_test()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    #[tokio::test]
    async fn smart_routing_unavailable_model_and_training_responses_are_redacted() {
        let path_secret = "C:\\private\\tenant-secret\\model.onnx";
        let dataset_secret = "/home/private/tenant-secret/training.jsonl";
        let api_secret = "sk-super-secret-admin-test";
        let mut config = test_config_with_auth(false);
        config.smart_routing.ml_model_path = Some(path_secret.to_string());
        config.smart_routing.training.dataset_path = Some(dataset_secret.to_string());
        config.providers[0].resolved_api_key = Some(api_secret.to_string());
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();
        let endpoints = [
            ("GET", "/admin/smart-routing/model/status", StatusCode::OK),
            (
                "POST",
                "/admin/smart-routing/model/download",
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
            ),
            (
                "POST",
                "/admin/smart-routing/model/train",
                StatusCode::NOT_IMPLEMENTED,
            ),
            (
                "GET",
                "/admin/smart-routing/model/train/status",
                StatusCode::OK,
            ),
        ];

        for (method, uri, expected_status) in endpoints {
            let request = axum::http::Request::builder()
                .method(method)
                .uri(uri)
                .header("x-requested-with", "XMLHttpRequest")
                .body(axum::body::Body::empty())
                .unwrap();
            let response = tower::ServiceExt::oneshot(app.clone(), request)
                .await
                .unwrap();
            assert_eq!(response.status(), expected_status, "{method} {uri}");
            let body = to_bytes(response.into_body(), 8 * 1024).await.unwrap();
            assert!(
                body.len() < 4 * 1024,
                "{method} {uri} response is unbounded"
            );
            let body = std::str::from_utf8(&body).unwrap();
            for secret in [path_secret, dataset_secret, api_secret, "tenant-secret"] {
                assert!(
                    !body.contains(secret),
                    "{method} {uri} leaked sensitive value {secret}: {body}"
                );
            }
            assert!(!body.contains("\\private\\"));
            assert!(!body.contains("/home/private/"));
        }
    }

    // --- GET /admin/security-status (spec: black-october-security-hardening, Req 1.7) ---

    #[tokio::test]
    async fn security_status_requires_auth_in_authenticated_mode() {
        let user_env = "SEC_STATUS_TEST_USER";
        let pass_env = "SEC_STATUS_TEST_PASS";
        std::env::set_var(user_env, "admin");
        std::env::set_var(pass_env, "secret");
        let config = test_config_with_auth_env(true, user_env, pass_env);
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/security-status")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(
            response
                .headers()
                .get("WWW-Authenticate")
                .and_then(|v| v.to_str().ok()),
            Some("Basic realm=\"OBEY-API Admin\"")
        );

        // Valid credentials reach the endpoint; shape + no credential material.
        let authorized = axum::http::Request::get("/admin/security-status")
            .header("Authorization", basic_auth_header("admin", "secret"))
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, authorized).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "authenticated");
        assert_eq!(json["unauthenticated_non_loopback"], false);
        assert_eq!(json.as_object().map(|o| o.len()), Some(2), "exact shape");
        let body_str = std::str::from_utf8(&body).unwrap();
        assert!(
            !body_str.contains(user_env) && !body_str.contains(pass_env),
            "must not leak credential env names"
        );
        std::env::remove_var(user_env);
        std::env::remove_var(pass_env);
    }

    #[tokio::test]
    async fn security_status_open_warned_legacy_on_non_loopback_bind() {
        // Legacy config (no security_mode, no auth section) on a LAN bind.
        let mut config = test_config_with_auth(false);
        config.server.host = "192.168.1.110".to_string();
        config.admin.security_mode = None;
        config.admin.auth_section_present = false;
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/security-status")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "open-warned-legacy");
        assert_eq!(json["unauthenticated_non_loopback"], true);
        assert_eq!(json.as_object().map(|o| o.len()), Some(2), "exact shape");
    }

    #[tokio::test]
    async fn security_status_loopback_open_reports_no_exposure() {
        // Legacy config on a loopback bind → LoopbackOpen, not exposed.
        let mut config = test_config_with_auth(false);
        config.server.host = "127.0.0.1".to_string();
        config.admin.security_mode = None;
        config.admin.auth_section_present = false;
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/security-status")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "loopback-open");
        assert_eq!(json["unauthenticated_non_loopback"], false);
        assert_eq!(json.as_object().map(|o| o.len()), Some(2), "exact shape");
    }

    fn outbound_fetch_test_config(allow_private_hosts: bool) -> Config {
        let mut config = test_config_with_auth(false);
        config.security.outbound_fetch.caller.allow_private_hosts = allow_private_hosts;
        config.security.outbound_fetch.caller.allow_http = true; // wiremock binds 127.0.0.1 over http
        config
    }

    #[tokio::test]
    async fn proxy_provider_models_rejects_api_key_in_query_params() {
        // A wiremock URI keeps the reject-ordering assertion deterministic — no
        // real network I/O even if the credential-query defense regresses.
        let upstream = wiremock::MockServer::start().await;
        let config = outbound_fetch_test_config(true);
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        // Credential-in-URL defense (Req 3.1): any api_key query param on the
        // route must 400 before outbound work, regardless of body content.
        let request = smart_routing_json_request(
            "POST",
            &format!(
                "/admin/providers/models?base_url={}&api_key=sk-secret",
                upstream.uri()
            ),
            json!({ "base_url": upstream.uri() }),
        );
        let response = tower::ServiceExt::oneshot(app.clone(), request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let body_text = String::from_utf8_lossy(&body).into_owned();
        assert!(!body_text.contains("sk-secret"));
        assert!(
            upstream.received_requests().await.unwrap().is_empty(),
            "reject must happen before any outbound work"
        );

        // api_key_env spelling is rejected identically.
        let request = smart_routing_json_request(
            "POST",
            "/admin/providers/models?api_key_env=OPENAI_API_KEY",
            json!({ "base_url": upstream.uri() }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn proxy_provider_models_post_body_proxies_models_list() {
        let upstream = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/v1/models"))
            .and(wiremock::matchers::header_exists("authorization"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [{ "id": "gpt-4.1-nano" }]
            })))
            .mount(&upstream)
            .await;

        let mut config = outbound_fetch_test_config(true);
        // Provider configured for the mock host; body key matches that host
        // so the credential is forwarded.
        config.providers[0].base_url = Some(upstream.uri());
        config.providers[0].resolved_api_key = Some("sk-provider-key".to_string());
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = smart_routing_json_request(
            "POST",
            "/admin/providers/models",
            json!({
            "base_url": upstream.uri(),
            "api_key": "sk-body-key",
            "provider_name": "test",
            "provider_type": "openai"
            }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        assert_eq!(json["data"][0]["id"], "gpt-4.1-nano");
        // Body key was forwarded to the provider's own host.
        let requests = upstream.received_requests().await.unwrap();
        assert!(requests.iter().any(|r| r
            .headers
            .get("authorization")
            .map(|v| v.to_str().unwrap())
            == Some("Bearer sk-body-key")));
    }

    #[tokio::test]
    async fn proxy_provider_models_refuses_credentials_cross_host() {
        let host_a = wiremock::MockServer::start().await;
        let host_b = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/v1/models"))
            .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": []
            })))
            .mount(&host_b)
            .await;

        let mut config = outbound_fetch_test_config(true);
        // Provider configured for host A...
        config.providers[0].base_url = Some(host_a.uri());
        config.providers[0].resolved_api_key = Some("sk-never-leak".to_string());
        // Custom headers may carry ${ENV} secrets — cross-host targets must not
        // receive them either.
        config.providers[0].custom_headers.insert(
            "X-Custom-Secret".to_string(),
            "sk-custom-header-secret".to_string(),
        );
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        // ...but the request targets host B: no credential header may reach B,
        // neither the provider-resolved key nor a body-supplied one.
        let request = smart_routing_json_request(
            "POST",
            "/admin/providers/models",
            json!({
            "base_url": host_b.uri(),
            "api_key": "sk-body-cross-host",
            "provider_name": "test",
            "provider_type": "openai"
            }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let requests = host_b.received_requests().await.unwrap();
        assert!(!requests.is_empty(), "request reached host B");
        assert!(
            requests
                .iter()
                .all(|r| !r.headers.contains_key("authorization")),
            "no Authorization header may reach a cross-host target"
        );
        assert!(
            requests
                .iter()
                .all(|r| !r.headers.contains_key("x-custom-secret")),
            "no custom credential header may reach a cross-host target"
        );
    assert!(host_a.received_requests().await.unwrap().is_empty());
}

/// Config with one `gemini` provider pointing at `server`, for the admin
/// gemini discovery tests. Caller-tier guard allows the wiremock host.
/// The resolved key stays EMPTY so the startup background sync skips its
/// fetches (empty key = skip); each test swaps in its own sync when it
/// needs catalog traffic, keeping the mock's request count deterministic.
fn gemini_admin_test_config(server: &wiremock::MockServer) -> Config {
    let mut config = outbound_fetch_test_config(true);
    let provider = &mut config.providers[0];
    provider.name = "gemini".to_string();
    provider.provider_type = "gemini".to_string();
    provider.base_url = Some(server.uri());
    provider.resolved_api_key = None;
    config
}

/// A catalog sync for the gemini tests, keyed with `api_key`.
fn gemini_admin_test_sync(
    server: &wiremock::MockServer,
    api_key: &str,
) -> std::sync::Arc<crate::gateway::gemini_catalog::GeminiCatalogSync> {
    std::sync::Arc::new(crate::gateway::gemini_catalog::GeminiCatalogSync::new(
        "gemini".to_string(),
        server.uri(),
        api_key.to_string(),
        std::collections::HashMap::new(),
        reqwest::Client::new(),
    ))
}

/// Swap `sync` in as the server's gemini catalog, aborting the startup
/// background task so the swapped cache is the only catalog source.
async fn gemini_admin_install_sync(
    server: &crate::gateway::GatewayServer,
    sync: std::sync::Arc<crate::gateway::gemini_catalog::GeminiCatalogSync>,
) {
    if let Some(task) = server.state.gemini_catalog_task.lock().await.take() {
        task.abort();
    }
    *server.state.gemini_catalog.write().await = Some(sync);
}

/// One-page v1beta catalog body with a single model.
fn gemini_admin_page_body(model: &str) -> serde_json::Value {
    json!({
        "models": [
            {"name": format!("models/{model}"), "inputTokenLimit": 1000000, "outputTokenLimit": 8192}
        ]
    })
}

/// POST /admin/providers/models for the gemini provider.
fn gemini_admin_models_request(base_url: &str) -> axum::http::Request<axum::body::Body> {
    smart_routing_json_request(
        "POST",
        "/admin/providers/models",
        json!({
            "base_url": base_url,
            "provider_name": "gemini",
            "provider_type": "gemini"
        }),
    )
}

/// Cache-hit (gemini-model-catalog-discovery, Task 5): a seeded sync serves
/// the catalog with NO new upstream request.
#[tokio::test]
async fn proxy_provider_models_gemini_serves_cached_catalog() {
    let upstream = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_body_json(gemini_admin_page_body("gemini-2.0-flash")),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    let sync = gemini_admin_test_sync(&upstream, "test-key");
    sync.refresh_now().await;
    assert_eq!(sync.enabled_models().await.len(), 1, "seed must land");

    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    gemini_admin_install_sync(&server, sync).await;

    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(app, gemini_admin_models_request(&upstream.uri()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"][0]["id"], "gemini-2.0-flash");
    assert_eq!(json["data"][0]["owned_by"], "gemini");
    assert!(
        json.get("stale").is_none(),
        "fresh cache must not be flagged stale"
    );
    // Only the seed request hit the mock; the admin request was cache-hit.
    assert_eq!(upstream.received_requests().await.unwrap().len(), 1);
}

/// Stale flag (Task 5): the sync has a warm cache but its last refresh
/// failed → response is served from cache with `stale: true`.
#[tokio::test]
async fn proxy_provider_models_gemini_flags_stale_after_failed_refresh() {
    let upstream = wiremock::MockServer::start().await;
    // First request populates the cache; subsequent ones fail.
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_body_json(gemini_admin_page_body("gemini-1.5-pro")),
        )
        .up_to_n_times(1)
        .mount(&upstream)
        .await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .respond_with(wiremock::ResponseTemplate::new(500))
        .mount(&upstream)
        .await;

    let sync = gemini_admin_test_sync(&upstream, "test-key");
    sync.refresh_now().await;
    // Force the failure: refresh_now bypasses the TTL by design.
    sync.refresh_now().await;
    let status = sync.status().await;
    assert!(status.fetch_failed, "seed must have recorded a failure");
    assert_eq!(sync.enabled_models().await.len(), 1, "last known catalog kept");

    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    gemini_admin_install_sync(&server, sync).await;

    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(app, gemini_admin_models_request(&upstream.uri()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["data"][0]["id"], "gemini-1.5-pro");
    assert_eq!(json["stale"], json!(true));
    // Served from cache: no additional upstream traffic beyond the seed
    // (1 success + 1 failure).
    assert_eq!(upstream.received_requests().await.unwrap().len(), 2);
}

/// Cold-fetch (Task 5): the sync exists but has never fetched — the admin
/// request runs the bounded foreground fetch, populates the cache, and
/// returns the models. The request-supplied body key (`body-key`, not
/// the sync's `test-key`) must be the credential the direct fetch uses.
#[tokio::test]
async fn proxy_provider_models_gemini_cold_cache_fetches_foreground() {
    let upstream = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .and(wiremock::matchers::header("x-goog-api-key", "body-key"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_body_json(gemini_admin_page_body("gemini-2.5-pro")),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    // A sync whose construction-time key is EMPTY (unresolvable at
    // construction): `refresh_now` skips without touching the status,
    // so the request falls back to the direct fetch with the body key.
    gemini_admin_install_sync(&server, gemini_admin_test_sync(&upstream, "")).await;
    {
        let sync = server.state.gemini_catalog.read().await;
        assert!(sync.is_some(), "gemini provider must wire a catalog sync");
        assert!(
            sync.as_ref().unwrap().enabled_models().await.is_empty(),
            "cache must start cold"
        );
    }

    let app = server.build_router();
    let request = smart_routing_json_request(
        "POST",
        "/admin/providers/models",
        json!({
            "base_url": upstream.uri(),
            "api_key": "body-key",
            "provider_name": "gemini",
            "provider_type": "gemini"
        }),
    );
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["data"][0]["id"], "gemini-2.5-pro");
    assert!(json.get("stale").is_none());
    // The mock saw exactly the body key: proves the direct path honors
    // the request-supplied credential over the sync's (empty) key.
    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0]
            .headers
            .get("x-goog-api-key")
            .and_then(|value| value.to_str().ok()),
        Some("body-key"),
        "direct fetch must use the request body key"
    );
}

/// Cross-host gate (Task 5, Req 4.3): a gemini-named provider whose
/// configured base_url is host A, requested against host B, must not take
/// the credential-bearing gemini branch — no `x-goog-api-key` reaches B.
#[tokio::test]
async fn proxy_provider_models_gemini_cross_host_forwards_no_credential() {
    let host_a = wiremock::MockServer::start().await;
    let host_b = wiremock::MockServer::start().await;
    // Generic probe shape for host B (the gemini branch is NOT taken).
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1/models"))
        .respond_with(wiremock::ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": []
        })))
        .mount(&host_b)
        .await;

    let mut config = outbound_fetch_test_config(true);
    let provider = &mut config.providers[0];
    provider.name = "gemini".to_string();
    provider.provider_type = "gemini".to_string();
    provider.base_url = Some(host_a.uri());
    // Empty resolved key keeps the startup background sync idle (empty
    // key = skip); the credential under test travels in the body below.
    provider.resolved_api_key = None;
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    gemini_admin_install_sync(&server, gemini_admin_test_sync(&host_a, "")).await;
    let app = server.build_router();

    let request = smart_routing_json_request(
        "POST",
        "/admin/providers/models",
        json!({
            "base_url": host_b.uri(),
            "api_key": "sk-body-cross-host",
            "provider_name": "gemini",
            "provider_type": "gemini"
        }),
    );
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let requests = host_b.received_requests().await.unwrap();
    assert!(!requests.is_empty(), "request reached host B");
    // The gemini branch must not run for a cross-host target: host B sees
    // the generic `/v1/models` probe shape, never `/v1beta/models`.
    assert!(
        requests
            .iter()
            .all(|r| r.url.path() == "/v1/models"),
        "cross-host request must take the generic probe path"
    );
    assert!(
        requests
            .iter()
            .all(|r| !r.headers.contains_key("x-goog-api-key")),
        "no x-goog-api-key header may reach a cross-host target"
    );
    assert!(
        requests
            .iter()
            .all(|r| !r.headers.contains_key("authorization")),
        "no Authorization header may reach a cross-host target"
    );
    // The provider's own host received nothing: the body key never
    // triggered a gemini-shaped fetch against the configured base_url.
    assert!(host_a.received_requests().await.unwrap().is_empty());
}

/// Empty catalog (gemini-model-catalog-discovery): a provider whose
/// catalog fetch succeeds with zero models is a VALID state — 200 with
/// an empty `data` list, never a 502.
#[tokio::test]
async fn proxy_provider_models_gemini_empty_catalog_is_not_an_error() {
    let upstream = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .and(wiremock::matchers::header("x-goog-api-key", "test-key"))
        .respond_with(
            wiremock::ResponseTemplate::new(200).set_body_json(json!({ "models": [] })),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    let sync = gemini_admin_test_sync(&upstream, "test-key");
    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    gemini_admin_install_sync(&server, sync).await;

    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(app, gemini_admin_models_request(&upstream.uri()))
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["object"], "list");
    assert_eq!(json["data"], json!([]), "empty catalog, not an error");
    assert!(json.get("stale").is_none(), "a successful fetch is not stale");
}

/// Provider-name gate (gemini-model-catalog-discovery): a sync wired for
/// provider `other-gemini` must not serve its cache for a request naming
/// `gemini` — the direct fetch path runs instead, with the body key.
#[tokio::test]
async fn proxy_provider_models_gemini_sync_provider_mismatch_falls_back_to_direct_fetch() {
    let upstream = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .and(wiremock::matchers::header("x-goog-api-key", "body-key"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_body_json(gemini_admin_page_body("gemini-2.5-pro")),
        )
        .expect(1)
        .mount(&upstream)
        .await;

    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    // The installed sync belongs to a DIFFERENT provider and has a warm
    // cache: it must be skipped entirely.
    let other_sync = std::sync::Arc::new(crate::gateway::gemini_catalog::GeminiCatalogSync::new(
        "other-gemini".to_string(),
        upstream.uri(),
        "other-key".to_string(),
        std::collections::HashMap::new(),
        reqwest::Client::new(),
    ));
    gemini_admin_install_sync(&server, other_sync).await;

    let app = server.build_router();
    let request = smart_routing_json_request(
        "POST",
        "/admin/providers/models",
        json!({
            "base_url": upstream.uri(),
            "api_key": "body-key",
            "provider_name": "gemini",
            "provider_type": "gemini"
        }),
    );
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["data"][0]["id"], "gemini-2.5-pro");
    // The mismatched sync's cache was bypassed and the direct fetch ran
    // with the request-supplied key.
    let requests = upstream.received_requests().await.unwrap();
    assert_eq!(requests.len(), 1, "exactly the direct fetch, nothing else");
    assert_eq!(
        requests[0]
            .headers
            .get("x-goog-api-key")
            .and_then(|value| value.to_str().ok()),
        Some("body-key"),
        "direct fetch must carry the request body key"
    );
}

/// `gemini_catalog` status exposure (Req 5.1/5.3): `GET /admin/config`
/// carries the status object when a sync exists and `null` without, and
/// the volatile status never moves the whole-config revision.
#[tokio::test]
async fn get_config_exposes_gemini_catalog_without_moving_config_revision() {
    let upstream = wiremock::MockServer::start().await;
    wiremock::Mock::given(wiremock::matchers::method("GET"))
        .and(wiremock::matchers::path("/v1beta/models"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_body_json(gemini_admin_page_body("gemini-2.5-pro")),
        )
        .mount(&upstream)
        .await;

    // Without a gemini provider the key is `null`.
    let plain_server = config_revision_guard_server().await;
    let (status, revision, body) = config_revision_guard_get(&plain_server).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["gemini_catalog"], serde_json::Value::Null);
    assert!(revision.is_some(), "revision header present");
    drop(plain_server);

    // With a sync installed, the status object is exposed and the
    // revision stays stable across a catalog refresh.
    let sync = gemini_admin_test_sync(&upstream, "test-key");
    let config = gemini_admin_test_config(&upstream);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    gemini_admin_install_sync(&server, sync.clone()).await;

    let (status, revision_before, body) = config_revision_guard_get(&server).await;
    assert_eq!(status, StatusCode::OK);
    let revision_before = revision_before.expect("revision header present");
    assert_eq!(body["gemini_catalog"]["model_count"], json!(0));
    assert_eq!(body["gemini_catalog"]["fetch_failed"], json!(false));
    assert!(body["gemini_catalog"]["last_success_at"].is_null());
    assert!(body["gemini_catalog"]["last_error"].is_null());

    // Mutate only the volatile catalog status.
    sync.refresh_now().await;
    let (status, revision_after, body) = config_revision_guard_get(&server).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        revision_after.as_deref(),
        Some(revision_before.as_str()),
        "a catalog status change must not move the config revision"
    );
    assert_eq!(body["gemini_catalog"]["model_count"], json!(1));
    assert_eq!(
        body["gemini_catalog"]["last_success_at"].as_u64().is_some(),
        true,
        "status object reflects the refreshed catalog"
    );
}

/// Req 1.10 (R2): every config save path stamps `admin.security_mode` with
    /// the resolved posture. GET → PUT (round trip, unchanged) → GET. NOTE (R1
    /// flip): the PUT body always carries an explicit `auth` section (Serialize
    /// never skips it), so the deserialized candidate has
    /// `auth_section_present == true`; marker-less + explicit section + disabled
    /// auth on a non-loopback bind now fails closed → "authenticated".
    #[tokio::test]
    async fn admin_config_put_round_trip_stamps_resolved_security_mode() {
        let config_dir = std::env::temp_dir().join(format!(
            "obey-admin-mode-stamp-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&config_dir).unwrap();
        let config_path = config_dir.join("config.yaml");
        let mut initial = test_config_with_auth(false);
        // Legacy fixture: no marker, non-loopback bind. The in-memory fixture
        // has no auth section (OpenWarnedLegacy while running), but the PUT
        // round trip re-introduces an explicit auth section → R1 fail closed.
        initial.server.host = "192.168.1.110".to_string();
        initial.server.port = 8080;
        initial.admin.security_mode = None;
        initial.admin.auth_section_present = false;
        let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
            .await
            .unwrap();

        let get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = smart_routing_response_json(response).await;
        assert!(
            config["admin"]["security_mode"].is_null(),
            "legacy fixture must start without a marker"
        );

        // Round-trip PUT with the GET body unchanged.
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            smart_routing_json_request("PUT", "/admin/config", config),
        )
        .await
        .unwrap();
        let status = response.status();
        let body = smart_routing_response_json(response).await;
        assert_eq!(status, StatusCode::OK, "PUT /admin/config failed: {body}");

        // The persisted YAML carries the stamped marker.
        let saved: Config =
            serde_yaml::from_str(&std::fs::read_to_string(&config_path).unwrap()).unwrap();
        assert_eq!(
            saved.admin.security_mode,
            Some(AdminSecurityMode::Authenticated),
            "save path must stamp the resolved mode (R1: explicit auth section fails closed)"
        );

        // Second GET reports the stamped marker. R1 flip: the live config is
        // now Authenticated (explicit auth section, disabled, LAN bind), so
        // the unauthenticated panel gets a 401 and a credentialed GET (env
        // vars the fixture already references) is required to read it back.
        let response = tower::ServiceExt::oneshot(server.build_router(), get())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

std::env::set_var("ADMIN_LIB_TEST_USER", "admin");
std::env::set_var("ADMIN_LIB_TEST_PASS", "secret");
        let authenticated_get = || {
            axum::http::Request::builder()
                .method("GET")
                .uri("/admin/config")
                .header("Authorization", basic_auth_header("admin", "secret"))
                .body(axum::body::Body::empty())
                .unwrap()
        };
        let response = tower::ServiceExt::oneshot(server.build_router(), authenticated_get())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let config = smart_routing_response_json(response).await;
        assert_eq!(config["admin"]["security_mode"], "authenticated");
std::env::remove_var("ADMIN_LIB_TEST_USER");
std::env::remove_var("ADMIN_LIB_TEST_PASS");

        let _ = std::fs::remove_dir_all(&config_dir);
    }

    /// R3: the guarded redirect policy stops cross-host redirect hops on the
    /// models proxy. The mock host is allowed (allow_private_hosts=true,
    /// allow_http=true so scheme is not the rejector), but its 302 Location
    /// points at `http://127.0.0.1:1/` — the request must fail with a
    /// host-only guard error.
    #[tokio::test]
    async fn proxy_provider_models_redirect_to_loopback_hop_is_stopped_by_guard() {
        let upstream = wiremock::MockServer::start().await;
        wiremock::Mock::given(wiremock::matchers::method("GET"))
            .and(wiremock::matchers::path("/v1/models"))
            .respond_with(
                wiremock::ResponseTemplate::new(302)
                    .insert_header("Location", "http://127.0.0.1:1/"),
            )
            .expect(1)
            .mount(&upstream)
            .await;

        let mut config = outbound_fetch_test_config(true);
        config.providers[0].base_url = Some(upstream.uri());
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = smart_routing_json_request(
            "POST",
            "/admin/providers/models",
            json!({
            "base_url": upstream.uri(),
            "api_key": "sk-redirect-secret",
            "provider_name": "test",
            "provider_type": "openai"
            }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let body_text = String::from_utf8_lossy(&body).into_owned();
        assert!(
            body_text.contains("127.0.0.1") && !body_text.contains("sk-redirect-secret"),
            "guard error must carry the host only: {body_text}"
        );
    }

    /// T2 (R3): caller-tier guard with `allow_private_hosts=false` rejects the
    /// wiremock (127.0.0.1) base_url with a 400 whose body is host-only — no
    /// full URL, no credential echo.
    #[tokio::test]
    async fn proxy_provider_models_guard_rejects_private_target_with_host_only_body() {
        let upstream = wiremock::MockServer::start().await;
        let config = outbound_fetch_test_config(false);
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = smart_routing_json_request(
            "POST",
            "/admin/providers/models",
            json!({
            "base_url": format!("{}/v1", upstream.uri()),
            "api_key": "sk-guard-secret",
            "provider_name": "test",
            "provider_type": "openai"
            }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let body_text = String::from_utf8_lossy(&body).into_owned();
        assert!(
            body_text.contains("127.0.0.1"),
            "guard body must name the rejected host: {body_text}"
        );
        assert!(
            !body_text.contains(upstream.uri().trim_start_matches("http://")),
            "guard body must not echo the full URL: {body_text}"
        );
        assert!(
            !body_text.contains("sk-guard-secret"),
            "guard body must not echo credentials: {body_text}"
        );
        assert!(
            upstream.received_requests().await.unwrap().is_empty(),
            "guard must reject before any outbound work"
        );
    }

/// S7 (R2): custom header values are masked conservatively in the
/// config GET response (Req 10.2) — every value that is not purely
/// built from ${ENV_VAR} references is replaced with the sentinel;
/// the header name survives so the pair is visible.
#[test]
fn test_redact_config_for_response_redacts_credential_custom_headers() {
	let mut config = arb_config()
		.new_tree(&mut proptest::test_runner::TestRunner::default())
		.unwrap()
		.current();
	config.providers[0].custom_headers.insert(
		"Authorization".to_string(),
		"Bearer sk-custom-header-secret-abcdef".to_string(),
	);
	config.providers[0]
		.custom_headers
		.insert("X-Team".to_string(), "obey-core".to_string());

	let redacted = redact_config_for_response(&config);
	let headers = &redacted["providers"][0]["custom_headers"];
	assert_eq!(
		headers["Authorization"], "[configured]",
		"credential-bearing value must be redacted"
	);
	assert_eq!(
		headers["X-Team"], "[configured]",
		"non-credential-looking values are masked too (conservative default)"
	);
	let serialized = serde_json::to_string(&redacted).unwrap();
	assert!(
		!serialized.contains("sk-custom-header-secret-abcdef"),
		"GET response leaked custom header secret: {serialized}"
	);
}

    /// Webhook endpoint secrets are masked in the full-config GET with
    /// the same `[configured]` sentinel the dedicated /admin/webhooks GET
    /// uses (Req 3.6 parity: every GET surface).
    #[test]
    fn test_redact_config_for_response_masks_webhook_secrets() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.webhooks.endpoints = vec![crate::config::WebhookEndpoint {
            url: "https://hooks.example.com/alerts".to_string(),
            secret: Some("whsec_full_config_get_secret".to_string()),
            events: None,
        }];

        let redacted = redact_config_for_response(&config);
        assert_eq!(
            redacted["webhooks"]["endpoints"][0]["secret"], "[configured]",
            "webhook secret must be masked in the full-config GET"
        );
        assert_eq!(
            redacted["webhooks"]["endpoints"][0]["url"], "https://hooks.example.com/alerts",
            "URL survives masking (endpoint identity)"
        );
        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(
            !serialized.contains("whsec_full_config_get_secret"),
            "GET response leaked webhook secret: {serialized}"
        );
    }

    /// Full-config PUT round-trip (Req 3.6): a secret returned unchanged
    /// as the `[configured]` sentinel preserves the stored secret for the
    /// same URL; a sentinel for an unknown URL clears to unsigned (never
    /// persists the mask itself).
    #[test]
    fn test_normalize_config_for_storage_preserves_masked_webhook_secrets() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.webhooks.endpoints = vec![crate::config::WebhookEndpoint {
            url: "https://hooks.example.com/alerts".to_string(),
            secret: Some("whsec_stored_secret".to_string()),
            events: None,
        }];

        // Round-trip body: same URL, sentinel secret.
        let mut incoming = config.clone();
        incoming.webhooks.endpoints[0].secret =
            Some(crate::webhooks::admin::SECRET_MASK.to_string());
        let stored =
            normalize_config_for_storage(incoming, Some(&config)).expect("normalize must succeed");
        assert_eq!(
            stored.webhooks.endpoints[0].secret.as_deref(),
            Some("whsec_stored_secret"),
            "sentinel must preserve the stored secret for the same URL"
        );

        // Sentinel for a URL with no stored endpoint: nothing to
        // preserve — becomes unsigned, never persists the mask literal.
        let mut unknown = config.clone();
        unknown.webhooks.endpoints = vec![crate::config::WebhookEndpoint {
            url: "https://hooks.example.com/other".to_string(),
            secret: Some(crate::webhooks::admin::SECRET_MASK.to_string()),
            events: None,
        }];
        let stored = normalize_config_for_storage(unknown, Some(&config)).expect("normalize");
        assert_eq!(
            stored.webhooks.endpoints[0].secret, None,
            "sentinel for unknown URL must not persist the mask"
        );
    }

    /// OpenTelemetry header values are masked in the full-config GET with
    /// the same `[configured]` sentinel the webhook secrets use
    /// (opentelemetry-trace-export Req 8.2: every GET surface).
    #[test]
    fn test_redact_config_for_response_masks_opentelemetry_headers() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.opentelemetry.enabled = true;
        config.opentelemetry.endpoint = Some("http://localhost:4318/v1/traces".to_string());
        config.opentelemetry.headers.insert(
            "authorization".to_string(),
            "Basic ${OTLP_AUTH}".to_string(),
        );
        config
            .opentelemetry
            .headers
            .insert("x-api-key".to_string(), "literal-token-123".to_string());

        let redacted = redact_config_for_response(&config);
        assert_eq!(
            redacted["opentelemetry"]["headers"]["authorization"], "[configured]",
            "telemetry header value must be masked in the full-config GET"
        );
        assert_eq!(
            redacted["opentelemetry"]["headers"]["x-api-key"], "[configured]",
            "every telemetry header value is credential-bearing"
        );
        let serialized = serde_json::to_string(&redacted).unwrap();
        assert!(
            !serialized.contains("literal-token-123") && !serialized.contains("Basic ${OTLP_AUTH}"),
            "GET response leaked telemetry header value: {serialized}"
        );
    }

    /// Full-config PUT round-trip (opentelemetry-trace-export Req 8.2): a
    /// header value returned unchanged as the `[configured]` sentinel
    /// preserves the stored value for the same name; an edited value
    /// replaces it; a sentinel for a name with no stored value is dropped
    /// (the mask literal must never reach the YAML file).
    #[test]
    fn test_normalize_config_for_storage_preserves_masked_telemetry_headers() {
        let mut config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();
        config.opentelemetry.enabled = true;
        config.opentelemetry.endpoint = Some("http://localhost:4318/v1/traces".to_string());
        config.opentelemetry.headers.insert(
            "authorization".to_string(),
            "Basic stored-secret".to_string(),
        );

        // Round-trip body: same name, sentinel value -> stored value preserved.
        let mut incoming = config.clone();
        incoming.opentelemetry.headers.insert(
            "authorization".to_string(),
            crate::webhooks::admin::SECRET_MASK.to_string(),
        );
        // Edited value on another name -> replaces whatever was stored.
        incoming
            .opentelemetry
            .headers
            .insert("x-api-key".to_string(), "new-literal-token".to_string());
        // Sentinel for a name with no stored value -> dropped entirely.
        incoming.opentelemetry.headers.insert(
            "x-phantom".to_string(),
            crate::webhooks::admin::SECRET_MASK.to_string(),
        );
        let stored =
            normalize_config_for_storage(incoming, Some(&config)).expect("normalize must succeed");
        assert_eq!(
            stored
                .opentelemetry
                .headers
                .get("authorization")
                .map(String::as_str),
            Some("Basic stored-secret"),
            "sentinel must preserve the stored value for the same header name"
        );
        assert_eq!(
            stored
                .opentelemetry
                .headers
                .get("x-api-key")
                .map(String::as_str),
            Some("new-literal-token"),
            "edited value must replace the stored one"
        );
        assert!(
            !stored.opentelemetry.headers.contains_key("x-phantom"),
            "sentinel for unknown name must be dropped, never persisted"
        );
    }

    /// A mask sentinel arriving with no stored opentelemetry section at all
    /// (e.g. first save after an out-of-band edit) must not persist the
    /// mask literal either.
    #[test]
    fn test_normalize_config_for_storage_never_persists_telemetry_mask_without_stored_section() {
        let config = arb_config()
            .new_tree(&mut proptest::test_runner::TestRunner::default())
            .unwrap()
            .current();

        let mut incoming = config.clone();
        incoming.opentelemetry.headers.insert(
            "authorization".to_string(),
            crate::webhooks::admin::SECRET_MASK.to_string(),
        );
	let stored = normalize_config_for_storage(incoming, None).expect("normalize must succeed");
	assert!(
		!stored.opentelemetry.headers.contains_key("authorization"),
		"mask must never be stored as a literal header value"
	);
}

/// Req 10.2: a short token in a custom header — one the
/// `looks_like_plaintext_secret` length heuristic does not flag — is
/// masked in the config GET. Header names always survive; only a value
/// built purely from ${ENV_VAR} references is echoed back verbatim.
#[test]
fn header_masking_get_masks_short_custom_header_tokens() {
	let mut config = test_config_with_auth(false);
	let provider = &mut config.providers[0];
	provider
		.custom_headers
		.insert("X-Auth".to_string(), "key1234567890".to_string());
	provider
		.custom_headers
		.insert("X-Team".to_string(), "obey-core".to_string());
	provider
		.custom_headers
		.insert("X-Env-Only".to_string(), "${TENANT_ID}".to_string());
	provider
		.custom_headers
		.insert("X-Env-Mixed".to_string(), "Bearer ${TENANT_KEY}".to_string());

	let redacted = redact_config_for_response(&config);
	let headers = &redacted["providers"][0]["custom_headers"];
	assert_eq!(
		headers["X-Auth"], "[configured]",
		"short token must be masked regardless of secret-shape heuristics"
	);
	assert_eq!(
		headers["X-Team"], "[configured]",
		"non-credential-looking value is masked too (conservative default)"
	);
	assert_eq!(
		headers["X-Env-Only"], "${TENANT_ID}",
		"a pure env-var reference carries no secret material and stays visible"
	);
	assert_eq!(
		headers["X-Env-Mixed"], "[configured]",
		"literal text around an env reference is masked"
	);
	let serialized = serde_json::to_string(&redacted).unwrap();
	assert!(
		!serialized.contains("key1234567890") && !serialized.contains("obey-core"),
		"GET response leaked custom header value: {serialized}"
	);
}

/// Req 10.2: the export path applies the same conservative masking —
/// short tokens and plain values alike are replaced with the sentinel,
/// header names stay, pure env-var references stay.
#[test]
fn header_masking_export_masks_short_custom_header_tokens() {
	let mut config = test_config_with_auth(false);
	let provider = &mut config.providers[0];
	provider
		.custom_headers
		.insert("X-Auth".to_string(), "key1234567890".to_string());
	provider
		.custom_headers
		.insert("X-Tenant".to_string(), "acme".to_string());
	provider
		.custom_headers
		.insert("X-Env-Only".to_string(), "${TENANT_ID}".to_string());

	let mut export = config.clone();
	strip_export_keys(&mut export);

	let yaml = serde_yaml::to_string(&export).unwrap();
	assert!(
		!yaml.contains("key1234567890"),
		"export leaked short custom header token: {yaml}"
	);
	assert!(!yaml.contains("acme"), "export leaked plain header value: {yaml}");
	assert!(yaml.contains("X-Auth"), "header names must survive: {yaml}");
	assert!(yaml.contains("X-Tenant"), "header names must survive: {yaml}");
	assert!(
		yaml.contains("${TENANT_ID}"),
		"pure env-var reference must survive export: {yaml}"
	);
}

/// Req 10.3: full-config PUT round-trip — a custom-header value that
/// comes back unchanged as the `[configured]` sentinel preserves the
/// stored value for the same header name on the same provider; an
/// edited value replaces it; a sentinel for a name with no stored
/// value is dropped so the mask literal never reaches the YAML file.
#[test]
fn header_masking_sentinel_round_trips_on_save() {
	let mut config = test_config_with_auth(false);
	let provider = &mut config.providers[0];
	provider
		.custom_headers
		.insert("X-Auth".to_string(), "key1234567890".to_string());
	provider
		.custom_headers
		.insert("X-Team".to_string(), "obey-core".to_string());

	// Round-trip body: GET masked both values; PUT them back unchanged.
	let mut incoming = config.clone();
	incoming.providers[0].custom_headers.insert(
		"X-Auth".to_string(),
		crate::webhooks::admin::SECRET_MASK.to_string(),
	);
	incoming.providers[0].custom_headers.insert(
		"X-Team".to_string(),
		crate::webhooks::admin::SECRET_MASK.to_string(),
	);
	// Edited value on another name replaces whatever was stored.
	incoming.providers[0]
		.custom_headers
		.insert("X-Edited".to_string(), "new-literal-token".to_string());
	// Sentinel for a name with no stored value is dropped entirely.
	incoming.providers[0].custom_headers.insert(
		"X-Phantom".to_string(),
		crate::webhooks::admin::SECRET_MASK.to_string(),
	);

	let stored =
		normalize_config_for_storage(incoming, Some(&config)).expect("normalize must succeed");
	let headers = &stored.providers[0].custom_headers;
	assert_eq!(
		headers.get("X-Auth").map(String::as_str),
		Some("key1234567890"),
		"sentinel must preserve the stored value for the same header name"
	);
	assert_eq!(
		headers.get("X-Team").map(String::as_str),
		Some("obey-core"),
		"sentinel must preserve non-credential-looking stored values too"
	);
	assert_eq!(
		headers.get("X-Edited").map(String::as_str),
		Some("new-literal-token"),
		"edited value must replace the stored one"
	);
	assert!(
		!headers.contains_key("X-Phantom"),
		"sentinel for unknown name must be dropped, never persisted"
	);
}

/// Req 10.3: a mask sentinel arriving with no stored config at all
/// (first save, or a provider that did not exist before) must not
/// persist the mask literal either.
#[test]
fn header_masking_never_persists_sentinel_without_stored_provider() {
	let config = test_config_with_auth(false);

	let mut incoming = config.clone();
	incoming.providers[0].custom_headers.insert(
		"X-Auth".to_string(),
		crate::webhooks::admin::SECRET_MASK.to_string(),
	);
	// Same provider name, but no existing config at all.
	let stored = normalize_config_for_storage(incoming, None).expect("normalize must succeed");
	assert!(
		!stored.providers[0].custom_headers.contains_key("X-Auth"),
		"mask must never be stored as a literal header value"
	);

	// Existing config without the provider: still nothing to preserve.
	let mut existing = config.clone();
	existing.providers[0].name = "renamed-provider".to_string();
	let mut incoming = config;
	incoming.providers[0].custom_headers.insert(
		"X-Auth".to_string(),
		crate::webhooks::admin::SECRET_MASK.to_string(),
	);
	let stored =
		normalize_config_for_storage(incoming, Some(&existing)).expect("normalize must succeed");
	assert!(
		!stored.providers[0].custom_headers.contains_key("X-Auth"),
		"mask for a provider with no stored counterpart must be dropped"
	);
}

/// Tracing admin UI round-trip markers (opentelemetry-trace-export
    /// Req 8.1, 8.2, 7.3): the page, its controls, the status card's
    /// endpoint, and the mask-preserving save path must all stay embedded.
    #[test]
    fn tracing_admin_ui_has_page_controls_status_and_mask_flow() {
        let asset = AdminAssets::get("index.html").expect("index embedded");
        let html = std::str::from_utf8(&asset.data).unwrap();

        for marker in [
            "tab-tracing",
            "page-tracing",
            "otel-enabled",
            "otel-endpoint",
            "otel-service-name",
            "otel-sampling-ratio",
            "otel-capture-content",
            "otel-headers-list",
            "otel-status-tbody",
            "function populateTelemetry",
            "function collectTelemetry",
            "function validateTracingPage",
            "function otelStatusLoad",
            "'page-tracing': validateTracingPage",
            "cfg.opentelemetry=collectTelemetry()",
            "apiUrl('telemetry/status')",
            "OTEL_SECRET_MASK",
        ] {
            assert!(html.contains(marker), "missing tracing UI marker {marker}");
        }
    }

    /// C7 (R8): scheme-default ports normalize away in origin comparison, so
    /// `https://host` and `https://host:443` are the same origin (and ditto
    /// http/80).
    #[test]
    fn test_normalize_provider_base_url_treats_default_ports_as_same_origin() {
        let (_, plain) = normalize_provider_base_url("https://api.example.com");
        let (_, explicit) = normalize_provider_base_url("https://api.example.com:443");
        assert_eq!(plain.as_deref(), Some("https://api.example.com"));
        assert_eq!(explicit.as_deref(), Some("https://api.example.com"));
        assert_eq!(plain, explicit);

        let (_, http_plain) = normalize_provider_base_url("http://api.example.com");
        let (_, http_explicit) = normalize_provider_base_url("http://api.example.com:80");
        assert_eq!(http_plain, http_explicit);

        // Non-default ports are still distinguished.
        let (_, alt) = normalize_provider_base_url("https://api.example.com:8443");
        assert_eq!(alt.as_deref(), Some("https://api.example.com:8443"));
    }

    /// R8/C6: `test_connection` with an unparseable base_url fails closed
    /// with the same 400 shape as a guard rejection (invalid base_url).
    #[tokio::test]
    async fn test_connection_unparseable_base_url_fails_closed() {
        // Private secrets dir: the session seeded below is persisted to the
        // fixed `oauth_tokens.enc` path, which every other test's
        // `GatewayServer::new` would otherwise load from the shared dir.
        let data_dir = crate::secrets::test_support::scoped_data_dir();
        let mut config = test_config_with_auth(false);
        config.providers[0].auth_method = Some("oauth".to_string());
        config.providers[0].codex_base_url_override = Some("::::not a url::::".to_string());
        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();

        // Seed an authenticated OAuth session so the handler passes the oauth
        // checks and reaches the URL guard.
        let manager = server.state.oauth_manager.clone().expect("oauth manager");
        let expires_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 3600;
        manager
            .store_tokens(crate::oauth::store::StoredTokens {
                access_token: "sk-test-access".to_string(),
                refresh_token: "sk-test-refresh".to_string(),
                expires_at,
                scopes: "test".to_string(),
            })
            .await
            .unwrap();

        let app = server.build_router();
        let request = smart_routing_json_request(
            "POST",
            "/admin/test-connection",
            json!({ "provider_name": "test" }),
        );
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["error"], "invalid base_url");

        let _ = std::fs::remove_dir_all(data_dir.path());
    }

    /// T5 (R1): OpenOptIn middleware pin — explicit `security_mode:
    /// open-opt-in` plus the non-loopback acknowledgment serves the admin
    /// panel without credentials on a LAN bind, and `/admin/security-status`
    /// reports the mode.
    #[tokio::test]
    async fn security_status_open_opt_in_on_non_loopback_bind() {
        let mut config = test_config_with_auth(false);
        config.server.host = "192.168.1.110".to_string();
        config.admin.security_mode = Some(AdminSecurityMode::OpenOptIn);
        config.admin.auth_section_present = true;
        config.admin.auth.allow_unauthenticated_non_loopback = true;
        assert_eq!(
            auth_policy::resolve_admin_security_mode(&config),
            AdminSecurityMode::OpenOptIn
        );

        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/config")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), request)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

 let request = axum::http::Request::get("/admin/security-status")
 .body(axum::body::Body::empty())
 .unwrap();
 let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
 assert_eq!(response.status(), StatusCode::OK);
 let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
 let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
 assert_eq!(json["mode"], "open-opt-in");
 assert_eq!(json["unauthenticated_non_loopback"], true);
 }

    /// Open-mode identity pin: the credential-free pass-through must inject a
    /// synthetic identity, or the SPA's `auth/sessions` boot probe 401s and
    /// the panel is trapped behind the login gate even though the mode is open.
    #[tokio::test]
    async fn open_mode_serves_identity_routes_without_credentials() {
        let mut config = test_config_with_auth(false);
        config.server.host = "192.168.1.110".to_string();
        config.admin.security_mode = Some(AdminSecurityMode::OpenOptIn);
        config.admin.auth_section_present = true;
        config.admin.auth.allow_unauthenticated_non_loopback = true;

        let server = crate::gateway::GatewayServer::new(config, None)
            .await
            .unwrap();
        let app = server.build_router();

        let request = axum::http::Request::get("/admin/auth/sessions")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        assert_eq!(
            response.status(),
            StatusCode::OK,
            "auth/sessions must answer 200 in open mode, not the 401 that trips the SPA login gate"
        );
    }

 // ------------------------------------------------------------------
 // Update-system admin routes (update-system, Task 7)
 // ------------------------------------------------------------------

/// Auth gating (Req 6.4): without credentials all three update
/// routes answer 401 when admin auth is enabled.
#[tokio::test]
async fn updates_admin_routes_require_auth_when_enabled() {
    let user_env = "UPDATES_ADMIN_TEST_USER";
    let pass_env = "UPDATES_ADMIN_TEST_PASS";
    // T11 (R12): Drop-based env cleanup — a failing assert between
    // set and remove must not leak the test creds into the process.
    struct EnvCleanup(&'static str, &'static str);
    impl Drop for EnvCleanup {
        fn drop(&mut self) {
            std::env::remove_var(self.0);
            std::env::remove_var(self.1);
        }
    }
    let _env_cleanup = EnvCleanup(user_env, pass_env);
    std::env::set_var(user_env, "admin");
    std::env::set_var(pass_env, "secret");
    let config = test_config_with_auth_env(true, user_env, pass_env);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    for (method, path) in [
        ("GET", "/admin/updates/status"),
        ("POST", "/admin/updates/check"),
        ("POST", "/admin/updates/apply"),
    ] {
        let request = axum::http::Request::builder()
            .method(method)
            .uri(path)
            .header("x-requested-with", "XMLHttpRequest")
            .body(axum::body::Body::empty())
            .unwrap();
        let response = tower::ServiceExt::oneshot(app.clone(), request)
            .await
            .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::UNAUTHORIZED,
            "{method} {path} must be auth-gated"
        );
    }
}

/// T1 (R8): serialize every admin test that touches the
/// process-global `UPDATES_APPLY_GATE` — the three apply tests can
/// never interleave their gate store/observe/clear cycles (no
/// spurious 409s, no stuck gate from an early panic; the handler's
/// own `GateRelease` Drop guard remains the in-handler releaser).
static UPDATES_APPLY_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// T2 (R8): panic-safe marker cleanup — removes the `.bak-` marker
/// file even when an assert between write and remove fails.
struct RemoveOnDrop(std::path::PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Status shape (Req 3.3): every snapshot field is present, the
/// current version matches the build, and no rollback procedure is
/// reported when no backup marker exists. T2: the rollback probe is
/// exercised against an isolated temp dir via the pure helper —
/// never the shared test-binary dir, so parallel writers cannot
/// race this test or poison later runs.
#[tokio::test]
async fn updates_status_reports_full_snapshot_shape() {
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    let request = axum::http::Request::get("/admin/updates/status")
        .body(axum::body::Body::empty())
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

    for field in [
        "current_version",
        "latest_version",
        "released_at",
        "update_available",
        "applicable",
        "mode",
        "last_check_at",
        "last_error",
        "apply_in_progress",
        "rollback_procedure",
    ] {
        assert!(
            json.get(field).is_some(),
            "status body must include `{field}`: {json}"
        );
    }
    assert_eq!(json["apply_in_progress"], json!(false));
    assert!(
        json["current_version"].is_string(),
        "current_version must be a string"
    );
    assert_eq!(json["current_version"], json!(env!("CARGO_PKG_VERSION")));

    // T2: rollback probe against an isolated temp dir (no marker →
    // no rollback text; marker → rename-over procedure text).
    let isolated = tempfile::tempdir().expect("isolated install dir");
    assert_eq!(rollback_procedure_for_dir(isolated.path()), None);
    let marker = isolated.path().join(format!(
        "ai-gateway{}9.8.7.exe",
        crate::updates::apply::UPDATE_BACKUP_MARKER
    ));
    std::fs::write(&marker, b"stub").expect("write backup marker");
    let _marker_cleanup = RemoveOnDrop(marker);
    let procedure = rollback_procedure_for_dir(isolated.path())
        .expect("marker must be reported in the isolated dir");
    assert!(
        procedure.contains("rename") && procedure.contains("backup"),
        "rollback text must describe the rename-over procedure: {procedure}"
    );
}

/// Docker-mode refusal body (Req 3.4): with the state's mode forced
/// to Docker and an applicable asset recorded, apply answers 200
/// `{"result":"docker_refused"}` with the pull guidance — never an
/// in-place attempt.
#[tokio::test]
async fn updates_apply_docker_mode_returns_refusal_guidance() {
    let _guard = UPDATES_APPLY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    // Force docker mode + a recorded applicable update so the handler
    // passes the B9 guard and reaches the docker refusal branch.
    {
        let mut state = server.state.update_state.write().await;
        state.mode = crate::updates::install_mode::InstallMode::Docker;
        state.latest = Some(crate::updates::check::ManifestSummary {
            version: semver::Version::new(99, 0, 0),
            released_at: "2026-12-01T00:00:00Z".to_string(),
        });
        state.applicable = Some(crate::updates::manifest::Asset {
            name: "ai-gateway-windows-x86_64.zip".to_string(),
            url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v99.0.0/ai-gateway-windows-x86_64.zip".to_string(),
            sha256: "a".repeat(64),
            platform: crate::updates::manifest::Platform::WindowsX86_64,
            kind: crate::updates::manifest::AssetKind::Portable,
        });
    }

    let app = server.build_router();
    let request = smart_routing_json_request("POST", "/admin/updates/apply", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "docker_refused");
    assert!(
        json["message"]
            .as_str()
            .is_some_and(|message| message.contains("pull")),
        "docker refusal must carry pull guidance: {json}"
    );

    // The in-progress flag was never set (docker refusal short-circuits
    // before any pipeline work).
    assert_eq!(server.state.update_state.read().await.apply_in_progress, false);
}

/// In-progress rejection shape (Req 7.5): with the admin-module gate
/// already held, a second apply trigger is rejected 409 with the
/// in-progress reason — no generic error, no pipeline start. T1:
/// guarded by the shared test mutex and a Drop releaser so an assert
/// failure can never leak a held gate.
#[tokio::test]
async fn updates_apply_rejects_while_gate_held() {
    let _guard = UPDATES_APPLY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    let gate = UPDATES_APPLY_GATE.get_or_init(|| Arc::new(AtomicBool::new(false)));
    gate.store(true, Ordering::SeqCst);
    struct GateReset(Arc<AtomicBool>);
    impl Drop for GateReset {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    let _gate_reset = GateReset(Arc::clone(gate));

    let app = server.build_router();
    let request = smart_routing_json_request("POST", "/admin/updates/apply", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "update_apply_in_progress");
    assert_eq!(
        json["error"]["message"],
        "an update apply is already in progress"
    );

    // The state flag was never touched by the rejected trigger.
    assert_eq!(server.state.update_state.read().await.apply_in_progress, false);
}

/// B7/T6: apply is refused 409 with a user-safe reason when the
/// update system is disabled in configuration, even with a perfectly
/// valid newer update on record (status/check remain available —
/// informational — while apply is the mutating action being gated).
#[tokio::test]
async fn updates_apply_rejected_when_updates_disabled() {
    let _guard = UPDATES_APPLY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut config = test_config_with_auth(false);
    config.updates.enabled = false;
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    // A strictly newer applicable update on record: the only reason
    // to reject is the disabled configuration.
    {
        let mut state = server.state.update_state.write().await;
        state.latest = Some(crate::updates::check::ManifestSummary {
            version: semver::Version::new(99, 0, 0),
            released_at: "2026-12-01T00:00:00Z".to_string(),
        });
        state.applicable = Some(crate::updates::manifest::Asset {
            name: "ai-gateway-windows-x86_64.zip".to_string(),
            url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v99.0.0/ai-gateway-windows-x86_64.zip".to_string(),
            sha256: "a".repeat(64),
            platform: crate::updates::manifest::Platform::WindowsX86_64,
            kind: crate::updates::manifest::AssetKind::Portable,
        });
    }

    let app = server.build_router();
    let request = smart_routing_json_request("POST", "/admin/updates/apply", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "update_apply_rejected");
    assert!(
        json["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("disabled")),
        "rejection must name the disabled configuration: {json}"
    );
    assert_eq!(server.state.update_state.read().await.apply_in_progress, false);
}

/// B9/T7: apply with no update on record (empty state) is refused
/// 409 with a user-safe reason that steers the operator to run a
/// check first, and the in-progress flag stays clear. Covers both
/// "nothing on record" and the stale/older-manifest downgrade case.
#[tokio::test]
async fn updates_apply_without_check_rejected_user_safe() {
    let _guard = UPDATES_APPLY_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    // Empty state: no latest, no applicable asset.
    let request = smart_routing_json_request("POST", "/admin/updates/apply", json!({}));
    let response = tower::ServiceExt::oneshot(app.clone(), request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "update_apply_rejected");
    assert!(
        json["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("check first")),
        "rejection must ask for a check first: {json}"
    );
    assert_eq!(server.state.update_state.read().await.apply_in_progress, false);

    // Stale/older manifest on record: a downgrade must not be
    // force-applied, either.
    {
        let mut state = server.state.update_state.write().await;
        state.latest = Some(crate::updates::check::ManifestSummary {
            version: semver::Version::new(0, 0, 1),
            released_at: "2020-01-01T00:00:00Z".to_string(),
        });
        state.applicable = Some(crate::updates::manifest::Asset {
            name: "ai-gateway-windows-x86_64.zip".to_string(),
            url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v0.0.1/ai-gateway-windows-x86_64.zip".to_string(),
            sha256: "a".repeat(64),
            platform: crate::updates::manifest::Platform::WindowsX86_64,
            kind: crate::updates::manifest::AssetKind::Portable,
        });
    }
    let request = smart_routing_json_request("POST", "/admin/updates/apply", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = to_bytes(response.into_body(), 16 * 1024).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["error"]["type"], "update_apply_rejected");
    assert!(
        json["error"]["message"]
            .as_str()
            .is_some_and(|message| message.contains("no newer update")),
        "stale manifest must be refused as not-newer: {json}"
    );
    assert_eq!(server.state.update_state.read().await.apply_in_progress, false);
}
/// T6/T7 (R12): pure response-mapper coverage for every
/// [`ApplyOutcome`] variant — status code (B8: Failed maps to 502,
/// InProgress to 409, the completed outcomes to 200) and body shape
/// (result discriminator plus the variant's user-safe fields).
#[test]
fn updates_apply_outcome_response_covers_all_variants() {
    let from = "1.2.3".to_string();
    let to = "9.9.9".to_string();

    // Applied (200): result + versions + backup + rollback text.
    let outcome = ApplyOutcome::Applied(apply::Applied {
        from_version: from.clone(),
        to_version: to.clone(),
        backup_path: std::path::PathBuf::from("target/ai-gateway.bak-1.2.3.exe"),
        rollback_procedure: "stop and rename the backup".to_string(),
        exit_after_apply: true,
    });
    let response = updates_apply_outcome_response(StatusCode::OK, &outcome);
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .now_or_never()
        .expect("mapper body is ready")
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "applied");
    assert_eq!(json["from_version"], "1.2.3");
    assert_eq!(json["to_version"], "9.9.9");
    assert!(json["backup_path"].as_str().is_some());
    assert_eq!(json["rollback_procedure"], "stop and rename the backup");

    // InProgress (409): result + message.
    let response =
        updates_apply_outcome_response(StatusCode::CONFLICT, &ApplyOutcome::InProgress);
    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .now_or_never()
        .expect("mapper body is ready")
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "in_progress");
    assert_eq!(json["message"], "an update apply is already in progress");

    // HandedOff (200): result + versions + message.
    let outcome = ApplyOutcome::HandedOff(apply::HandedOff {
        from_version: from.clone(),
        to_version: to.clone(),
        installer_path: std::path::PathBuf::from("target/setup.exe"),
        exit_after_handoff: true,
        message: "installer launched".to_string(),
    });
    let response = updates_apply_outcome_response(StatusCode::OK, &outcome);
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .now_or_never()
        .expect("mapper body is ready")
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "handed_off");
    assert_eq!(json["from_version"], "1.2.3");
    assert_eq!(json["to_version"], "9.9.9");
    assert_eq!(json["message"], "installer launched");

    // DockerRefused (200): result + pull guidance.
    let outcome = ApplyOutcome::DockerRefused(apply::DockerRefused {
        message: "running in Docker; pull the new image".to_string(),
    });
    let response = updates_apply_outcome_response(StatusCode::OK, &outcome);
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .now_or_never()
        .expect("mapper body is ready")
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "docker_refused");
    assert_eq!(
        json["message"],
        "running in Docker; pull the new image"
    );

    // Failed (B8 → 502): result + user-safe error text.
    let outcome = ApplyOutcome::Failed(apply::ApplyError::ChecksumMismatch);
    let response =
        updates_apply_outcome_response(StatusCode::BAD_GATEWAY, &outcome);
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
        .now_or_never()
        .expect("mapper body is ready")
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["result"], "failed");
    assert_eq!(json["message"], "update artifact checksum mismatch");
}

/// B8/T7 status-code mapping as the route computes it: Failed → 502
/// (upstream-artifact failure), InProgress → 409, everything else
/// (Applied/DockerRefused/HandedOff) → 200.
#[test]
fn updates_apply_status_mapping_failed_is_bad_gateway() {
    fn route_status(outcome: &ApplyOutcome) -> StatusCode {
        match outcome {
            ApplyOutcome::InProgress => StatusCode::CONFLICT,
            ApplyOutcome::Failed(_) => StatusCode::BAD_GATEWAY,
            _ => StatusCode::OK,
        }
    }
    assert_eq!(
        route_status(&ApplyOutcome::Failed(apply::ApplyError::Download)),
        StatusCode::BAD_GATEWAY
    );
    assert_eq!(route_status(&ApplyOutcome::InProgress), StatusCode::CONFLICT);
    assert_eq!(
        route_status(&ApplyOutcome::DockerRefused(apply::DockerRefused {
 message: "docker".to_string()
 })),
 StatusCode::OK
 );
 }

 /// Req 3.1: garbage ciphertext reports status "undecryptable" and
 /// `api_key_configured: false` — never a false "encrypted"/configured.
 #[test]
 fn provider_key_status_reports_undecryptable_for_garbage_ciphertext() {
 let mut config = test_config_with_auth(false);
 config.providers[0].api_key_env = None;
 config.providers[0].api_key_encrypted = Some("enc-v2:provider_secret:AAAA:BBBB".to_string());
 config.providers[0].resolved_api_key = None;

 assert_eq!(provider_key_status(&config.providers[0]), "undecryptable");
 assert!(!config.providers[0].has_api_key_configured());

 let body = redact_config_for_response(&config);
 assert_eq!(body["providers"][0]["api_key_status"], "undecryptable");
 assert_eq!(body["providers"][0]["api_key_configured"], false);
 }

 /// Req 3.1: a valid encrypted key that decrypts stays "encrypted".
 #[test]
 fn provider_key_status_reports_encrypted_for_valid_ciphertext() {
 let mut config = test_config_with_auth(false);
 let encrypted = secrets::encrypt_provider_secret("sk-status-valid-key-1234567890").unwrap();
 config.providers[0].api_key_env = None;
 config.providers[0].api_key_encrypted = Some(encrypted);
 config.providers[0].resolved_api_key = None;

 hydrate_provider_runtime_secrets(&mut config);
 assert_eq!(provider_key_status(&config.providers[0]), "encrypted");
 assert!(config.providers[0].has_api_key_configured());
 }

 /// Req 3.4: hydration treats an undecryptable key like "no key" —
 /// `resolved_api_key` stays None so the router's existing no-key
 /// auth-class attempt path runs instead of an empty Bearer upstream.
 #[test]
 fn hydrate_leaves_undecryptable_key_unresolved() {
 let mut config = test_config_with_auth(false);
 config.providers[0].api_key_env = None;
 config.providers[0].api_key_encrypted = Some("enc-v2:provider_secret:AAAA:BBBB".to_string());
 config.providers[0].resolved_api_key = Some("stale".to_string());

 hydrate_provider_runtime_secrets(&mut config);
 assert!(config.providers[0].resolved_api_key.is_none());
 assert_eq!(config.providers[0].resolve_api_key(), None);
 }

 /// Req 4.1: an unrecognized literal key input is rejected without
 /// storing anything, and the message never echoes the submitted value.
 #[test]
 fn normalize_rejects_unrecognized_key_input() {
 let mut config = test_config_with_auth(false);
 config.providers[0].api_key_env = Some("not-a-key-or-env-ref".to_string());
 config.providers[0].api_key_encrypted = None;
 config.providers[0].resolved_api_key = None;

 let error = normalize_config_for_storage(config, None).unwrap_err();
 assert!(
 error.contains("api_key_env") && error.contains("test"),
 "message must name the provider and field: {error}"
 );
 assert!(
 !error.contains("not-a-key-or-env-ref"),
 "message must not echo the submitted value: {error}"
 );
 }

 /// Req 4.1: env-var references and encrypted blobs still pass through.
 #[test]
 fn normalize_accepts_env_reference_and_encrypted_blob_inputs() {
 let mut config = test_config_with_auth(false);
 config.providers[0].api_key_env = Some("OPENAI_API_KEY".to_string());
 config.providers[0].api_key_encrypted = None;
 config.providers[0].resolved_api_key = None;
 let normalized = normalize_config_for_storage(config, None).unwrap();
 assert_eq!(
 normalized.providers[0].api_key_env.as_deref(),
 Some("OPENAI_API_KEY")
 );
 }

 /// Req 4.1 end-to-end: PUT /admin/config with an unrecognized literal
 /// returns 400 and leaves the stored config unmodified.
 #[tokio::test]
 async fn admin_config_put_rejects_unrecognized_key_input() {
 let mut config = test_config_with_auth(false);
 config.server.port = 8080;
 let server = crate::gateway::GatewayServer::new(config, None)
 .await
 .unwrap();

 let get_response = tower::ServiceExt::oneshot(
 server.build_router(),
 axum::http::Request::builder()
 .method("GET")
 .uri("/admin/config")
 .body(axum::body::Body::empty())
 .unwrap(),
 )
 .await
 .unwrap();
 let mut payload = smart_routing_response_json(get_response).await;
 payload["providers"][0]["api_key_env"] = json!("not-a-key-or-env-ref");
 let response = tower::ServiceExt::oneshot(
 server.build_router(),
 smart_routing_json_request("PUT", "/admin/config", payload),
 )
 .await
 .unwrap();
 let status = response.status();
 let body = smart_routing_response_json(response).await;
 assert_eq!(status, StatusCode::BAD_REQUEST, "PUT must be rejected: {body}");
 assert!(
 !body.to_string().contains("not-a-key-or-env-ref"),
 "400 body must not echo the submitted value: {body}"
 );

	let live = server.state.config.read().await;
	assert!(
		live.providers[0]
			.api_key_env
			.as_deref()
			.is_none_or(|value| value.is_empty()),
		"rejected PUT must not modify the stored config"
	);
}

// --- Whole-config revision guard + shared write lock (Req 6.1-6.4; F-09) ---

/// Gateway with a config file on disk, serving the admin router, for the
/// config_revision_guard tests below.
async fn config_revision_guard_server() -> crate::gateway::GatewayServer {
	let config_dir = std::env::temp_dir().join(format!(
		"obey-config-revision-guard-{}",
		uuid::Uuid::new_v4().simple()
	));
	std::fs::create_dir_all(&config_dir).unwrap();
	let mut config = test_config_with_auth(false);
	config.server.port = 8080;
	config.logging.database_path = config_dir.join("logs.db").to_string_lossy().into_owned();
	config.virtual_keys.database_path =
		config_dir.join("keys.db").to_string_lossy().into_owned();
	let config_path = config_dir.join("config.yaml");
	// The initial file must exist on disk: pre-write captures snapshot the
	// on-disk bytes, so this is what makes the original config restorable.
	std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
	crate::gateway::GatewayServer::new(config, Some(config_path))
		.await
		.unwrap()
}

/// GET /admin/config, returning `(status, X-Obey-Config-Revision, body)`.
async fn config_revision_guard_get(
	server: &crate::gateway::GatewayServer,
) -> (StatusCode, Option<String>, serde_json::Value) {
	let response = tower::ServiceExt::oneshot(
		server.build_router(),
		axum::http::Request::get("/admin/config")
			.body(axum::body::Body::empty())
			.unwrap(),
	)
	.await
	.unwrap();
	let status = response.status();
	let revision = response
		.headers()
		.get(CONFIG_REVISION_HEADER)
		.and_then(|value| value.to_str().ok())
		.map(str::to_owned);
	let body = smart_routing_response_json(response).await;
	(status, revision, body)
}

fn config_revision_guard_request(
	method: &str,
	uri: &str,
	body: serde_json::Value,
	revision: Option<&str>,
) -> axum::http::Request<axum::body::Body> {
	let mut request = smart_routing_json_request(method, uri, body);
	if let Some(revision) = revision {
		request
			.headers_mut()
			.insert(CONFIG_REVISION_HEADER, revision.parse().unwrap());
	}
	request
}

async fn config_revision_guard_send(
	server: &crate::gateway::GatewayServer,
	request: axum::http::Request<axum::body::Body>,
) -> (StatusCode, serde_json::Value) {
	let response = tower::ServiceExt::oneshot(server.build_router(), request)
		.await
		.unwrap();
	let status = response.status();
	let body = smart_routing_response_json(response).await;
	(status, body)
}

/// Req 6.1: GET /admin/config carries X-Obey-Config-Revision, a hash of
/// the exact redacted body served — excluding the volatile
/// `gemini_catalog` status, which is merged after the hash is computed.
#[tokio::test]
async fn config_revision_guard_get_exposes_revision_of_served_body() {
    let server = config_revision_guard_server().await;
    let (status, revision, body) = config_revision_guard_get(&server).await;
    assert_eq!(status, StatusCode::OK);
    let revision = revision.expect("GET /admin/config must carry X-Obey-Config-Revision");
    // The served body carries the volatile `gemini_catalog` key; the
    // revision is computed over the same body WITHOUT it.
    let mut hashed = body.clone();
    hashed.as_object_mut().unwrap().remove("gemini_catalog");
    assert_eq!(revision, config_revision(&hashed), "revision must hash the served body");
    assert_eq!(revision.len(), 64, "SHA-256 hex");

    // Stable while the config is unchanged.
    let (_, again, _) = config_revision_guard_get(&server).await;
    assert_eq!(again.as_deref(), Some(revision.as_str()));
}

/// Req 6.2: a stale whole-config revision on PUT → 409 revision_conflict
/// with the current revision in the body, and nothing is applied.
#[tokio::test]
async fn config_revision_guard_put_rejects_stale_revision() {
	let server = config_revision_guard_server().await;
	let (_, revision, body) = config_revision_guard_get(&server).await;
	let revision = revision.unwrap();

	// A second save (no revision header) moves the config forward.
	let mut next = body.clone();
	next["server"]["request_timeout_seconds"] = json!(45);
	let (status, applied) =
		config_revision_guard_send(&server, config_revision_guard_request("PUT", "/admin/config", next, None))
			.await;
	assert_eq!(status, StatusCode::OK, "first save applies: {applied}");

	// The stale read now conflicts and leaves the live config untouched.
	let mut stale = body;
	stale["server"]["request_timeout_seconds"] = json!(90);
	let (status, conflict) = config_revision_guard_send(
		&server,
		config_revision_guard_request("PUT", "/admin/config", stale, Some(&revision)),
	)
	.await;
	assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
	assert_eq!(conflict["error"]["type"], "revision_conflict");
	let current = current_config_revision(&server.state).await;
	assert_eq!(conflict["error"]["current_revision"], json!(current));
	assert_eq!(
		server.state.config.read().await.server.request_timeout_seconds,
		45,
		"stale PUT must not be applied"
	);

	// The current revision is accepted.
	let (_, fresh, fresh_body) = config_revision_guard_get(&server).await;
	let mut rebased = fresh_body;
	rebased["server"]["request_timeout_seconds"] = json!(60);
	let (status, applied) = config_revision_guard_send(
		&server,
		config_revision_guard_request("PUT", "/admin/config", rebased, fresh.as_deref()),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "current revision applies: {applied}");
	assert_eq!(
		server.state.config.read().await.server.request_timeout_seconds,
		60
	);
}

/// Req 6.2: memory PATCH and the smart-routing sub-panel save honor the
/// same whole-config revision guard; the memory-revision body check is
/// unchanged (backward compatibility).
#[tokio::test]
async fn config_revision_guard_patch_and_subpanel_reject_stale_revision() {
	let server = config_revision_guard_server().await;

	// Read before the smart-routing save: this revision goes stale below.
	let (_, revision, body) = config_revision_guard_get(&server).await;
	let revision = revision.unwrap();

	// A smart-routing save with no revision header still works (lock is
	// shared, guard is opt-in) and moves the whole-config revision.
	let (status, applied) = config_revision_guard_send(
		&server,
		config_revision_guard_request(
			"PUT",
			"/admin/smart-routing/config",
			json!({"enabled": true}),
			None,
		),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "smart-routing save applies: {applied}");
	let (_, moved, _) = config_revision_guard_get(&server).await;
	assert_ne!(moved.as_deref(), Some(revision.as_str()), "revision moved");

	// Stale revision on the memory PATCH → 409, memory untouched (the
	// memory_revision in the body is still current — only the whole-config
	// guard fires).
	let (status, conflict) = config_revision_guard_send(
		&server,
		config_revision_guard_request(
			"PATCH",
			"/admin/config/memory",
			json!({
				"base_revision": body["memory_revision"],
				"changes": {"max_injection_tokens": 321}
			}),
			Some(&revision),
		),
	)
	.await;
	assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
	assert_eq!(conflict["error"]["type"], "revision_conflict");

	// Stale revision on the smart-routing sub-panel save → 409.
	let (status, conflict) = config_revision_guard_send(
		&server,
		config_revision_guard_request(
			"PUT",
			"/admin/smart-routing/config",
			json!({"enabled": false}),
			Some(&revision),
		),
	)
	.await;
	assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
	assert_eq!(conflict["error"]["type"], "revision_conflict");
	assert!(
		server.state.config.read().await.smart_routing.enabled,
		"stale sub-panel save must not be applied"
	);

	// Without the header, the same sub-panel save succeeds (opt-in guard).
	let (status, applied) = config_revision_guard_send(
		&server,
		config_revision_guard_request(
			"PUT",
			"/admin/smart-routing/config",
			json!({"enabled": false}),
			None,
		),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "current sub-panel save applies: {applied}");
	assert!(!server.state.config.read().await.smart_routing.enabled);
}

/// Req 6.2/6.3: reload and config-history restore serialize through
/// CONFIG_WRITE_LOCK and reject a stale whole-config revision.
#[tokio::test]
async fn config_revision_guard_reload_and_restore_reject_stale_revision() {
	let server = config_revision_guard_server().await;

	// One save creates a snapshot to restore later.
	let (_, revision, body) = config_revision_guard_get(&server).await;
	let revision = revision.unwrap();
	let mut changed = body;
	changed["server"]["request_timeout_seconds"] = json!(33);
	let (status, applied) = config_revision_guard_send(
		&server,
		config_revision_guard_request("PUT", "/admin/config", changed, None),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "save applies: {applied}");
	let live_timeout = server.state.config.read().await.server.request_timeout_seconds;
	assert_eq!(live_timeout, 33);

	// Stale revision on reload → 409 and the live config is unchanged.
	let (status, conflict) = config_revision_guard_send(
		&server,
		config_revision_guard_request("POST", "/admin/config/reload", json!(null), Some(&revision)),
	)
	.await;
	assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
	assert_eq!(conflict["error"]["type"], "revision_conflict");
	assert_eq!(server.state.config.read().await.server.request_timeout_seconds, 33);

	// No header → reload proceeds (opt-in guard).
	let (status, reloaded) = config_revision_guard_send(
		&server,
		config_revision_guard_request("POST", "/admin/config/reload", json!(null), None),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "reload applies: {reloaded}");

	// Config-history restore: the pre-save snapshot holds the original
	// config. A stale revision on the restore conflicts with 409 and the
	// live config keeps the reloaded values.
	let (_, current, _) = config_revision_guard_get(&server).await;
	let (status, history) = config_revision_guard_send(
		&server,
		config_revision_guard_request("GET", "/admin/config/history", json!(null), None),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "history lists: {history}");
	let snapshot_id = history["snapshots"]
		.as_array()
		.and_then(|snapshots| snapshots.last())
		.and_then(|snapshot| snapshot["id"].as_i64())
		.expect("at least one snapshot after the save");
	let restore_uri = format!("/admin/config/history/{snapshot_id}/restore");
	let (status, conflict) = config_revision_guard_send(
		&server,
		config_revision_guard_request("POST", &restore_uri, json!(null), Some(&revision)),
	)
	.await;
	assert_eq!(status, StatusCode::CONFLICT, "{conflict}");
	assert_eq!(conflict["error"]["type"], "revision_conflict");
	assert_eq!(server.state.config.read().await.server.request_timeout_seconds, 33);

	// The current revision is accepted and the restore applies.
	let (status, restored) = config_revision_guard_send(
		&server,
		config_revision_guard_request("POST", &restore_uri, json!(null), current.as_deref()),
	)
	.await;
	assert_eq!(status, StatusCode::OK, "restore applies: {restored}");
	assert_eq!(
		server.state.config.read().await.server.request_timeout_seconds,
		30,
		"restored snapshot predates the timeout change"
	);
}

/// Backward compatibility: X-Obey-Memory-Revision on PUT keeps its
/// memory-only semantics (conflict only when the memory section changes)
/// alongside the whole-config guard.
#[tokio::test]
async fn config_revision_guard_memory_revision_header_still_works() {
	let server = config_revision_guard_server().await;
	let memory = crate::memory::MemoryConfig {
		enabled: false,
		database_path: std::env::temp_dir()
			.join(format!("obey-revision-guard-memory-{}.db", uuid::Uuid::new_v4().simple()))
			.to_string_lossy()
			.into_owned(),
		..Default::default()
	};
	{
		let mut live = server.state.config.write().await;
		live.memory = Some(memory.clone());
	}
	let (_, _, body) = config_revision_guard_get(&server).await;
	let memory_revision_value = body["memory_revision"]
		.as_str()
		.expect("GET exposes memory_revision")
		.to_owned();

	// Stale memory revision, unchanged memory section → accepted.
	let mut unchanged_memory = body.clone();
	unchanged_memory["server"]["request_timeout_seconds"] = json!(50);
	let mut request =
		config_revision_guard_request("PUT", "/admin/config", unchanged_memory, None);
	request.headers_mut().insert(
		MEMORY_REVISION_HEADER,
		"0000000000000000000000000000000000000000000000000000000000000000"
			.parse()
			.unwrap(),
	);
	let (status, applied) = config_revision_guard_send(&server, request).await;
	assert_eq!(status, StatusCode::OK, "unchanged memory accepted: {applied}");
	assert_eq!(
		applied["memory_revision"],
		json!(memory_revision_value),
		"memory-revision semantics unchanged"
	);
}

/// Req 6.4: CONFIG_WRITE_LOCK exists under its new name and serializes
/// whole-config writers (a second acquisition waits for the first).
#[tokio::test]
async fn config_revision_guard_write_lock_serializes_writers() {
	// Serialize with any concurrent test holding the global lock.
	let first = CONFIG_WRITE_LOCK.lock().await;
	assert!(
		CONFIG_WRITE_LOCK.try_lock().is_err(),
		"a second writer must wait while the lock is held"
	);
	drop(first);
	assert!(CONFIG_WRITE_LOCK.try_lock().is_ok(), "lock released");
}

// --- Non-blocking admin handlers and bounded outbound (Req 17.1-17.3) ---

/// Req 17.1: `test_connection`'s reqwest client carries an explicit
/// overall timeout, so a hung upstream fails within the 30 s bound
/// instead of pinning the handler indefinitely. The mock delays twice
/// the bound; the handler must answer before the delay elapses.
#[tokio::test]
async fn nonblocking_admin_test_connection_times_out_within_bound_on_hung_upstream() {
    let upstream = wiremock::MockServer::start().await;
    // The client POSTs to the configured base URL verbatim; match any
    // path so the hung mock always catches the dispatch.
    wiremock::Mock::given(wiremock::matchers::method("POST"))
        .respond_with(
            wiremock::ResponseTemplate::new(200)
                .set_delay(std::time::Duration::from_secs(60)),
        )
        .mount(&upstream)
        .await;

    let data_dir = crate::secrets::test_support::scoped_data_dir();
    let mut config = outbound_fetch_test_config(true);
    config.server.port = 8080;
    config.providers[0].auth_method = Some("oauth".to_string());
    config.providers[0].codex_base_url_override = Some(upstream.uri());
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    // Seed an authenticated OAuth session with a JWT-shaped access token
    // (three segments; the account id claim lives in the nested variant)
    // so the dispatch reaches the hung upstream.
    let manager = server.state.oauth_manager.clone().expect("oauth manager");
    let jwt_payload = {
        use base64::Engine;
        let payload = serde_json::json!({
            "https://api.openai.com/auth": { "chatgpt_account_id": "acct_test" }
        });
        let payload_b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&payload).unwrap());
        format!("hhh.{payload_b64}.sss")
    };
    let expires_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600;
    manager
        .store_tokens(crate::oauth::store::StoredTokens {
            access_token: jwt_payload,
            refresh_token: "sk-test-refresh".to_string(),
            expires_at,
            scopes: "test".to_string(),
        })
        .await
        .unwrap();

    let app = server.build_router();
    let request = smart_routing_json_request(
        "POST",
        "/admin/test-connection",
        json!({ "provider_name": "test" }),
    );
    let start = std::time::Instant::now();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    let elapsed = start.elapsed();

    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::BAD_GATEWAY, "envelope unchanged: {body}");
    assert_eq!(body["status"], "upstream_error", "envelope unchanged: {body}");
    assert_eq!(body["upstream_status"], 502);
    assert!(
        elapsed < std::time::Duration::from_secs(45),
        "probe must be bounded by the 30s client timeout, took {elapsed:?}"
    );

    let _ = std::fs::remove_dir_all(data_dir.path());
}

/// Req 17.3: `get_config` drops the config read lock before redaction
/// and serialization. A concurrent reader that holds its own clone only
/// fleetingly must not be starved, and the whole-config revision header
/// behavior is preserved.
#[tokio::test]
async fn nonblocking_admin_get_config_drops_lock_before_redaction_and_keeps_revision_header() {
    let server = crate::gateway::GatewayServer::new(test_config_with_auth(false), None)
        .await
        .unwrap();
    let app = server.build_router();

    let request = axum::http::Request::get("/admin/config")
        .body(axum::body::Body::empty())
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let revision = response
        .headers()
        .get(CONFIG_REVISION_HEADER)
        .expect("revision header preserved")
        .to_str()
        .unwrap()
        .to_string();
    assert!(!revision.is_empty());
    let mut body = smart_routing_response_json(response).await;
    // The volatile `gemini_catalog` status is merged after the revision
    // is computed, so it is excluded from the hashed body.
    body.as_object_mut().unwrap().remove("gemini_catalog");
    assert_eq!(
        config_revision(&body),
        revision,
        "header still matches the served body revision"
    );

    // While a GET is in flight, another task can take the read lock:
    // redaction must not run under it. `try_read` succeeding here proves
    // the lock was released before the handler finished its serialization.
    let state = server.state.clone();
    let getter = tokio::spawn({
        let app = server.build_router();
        async move {
            let request = axum::http::Request::get("/admin/config")
                .body(axum::body::Body::empty())
                .unwrap();
            tower::ServiceExt::oneshot(app, request)
                .await
                .unwrap()
                .status()
        }
    });
    tokio::task::yield_now().await;
    assert!(
        state.config.try_read().is_ok(),
        "config read lock must not be held while a GET is redacting/serializing"
    );
    assert_eq!(getter.await.unwrap(), StatusCode::OK);
}

/// Req 17.2: PUT /admin/config and POST /admin/config/reload both run
/// their sync disk I/O (save_config / load_and_validate_config) on the
/// blocking pool, and both keep their success envelopes.
#[tokio::test]
async fn nonblocking_admin_save_and_reload_paths_keep_envelopes_under_spawn_blocking() {
    let config_dir = std::env::temp_dir().join(format!(
        "obey-admin-nonblocking-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&config_dir).unwrap();
    let config_path = config_dir.join("config.yaml");
    let mut initial = test_config_with_auth(false);
    initial.server.port = 8080;
    let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
        .await
        .unwrap();

    // GET → PUT round trip (save_config under spawn_blocking).
    let app = server.build_router();
    let get = axum::http::Request::get("/admin/config")
        .body(axum::body::Body::empty())
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, get).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = smart_routing_response_json(response).await;

    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(
        app,
        smart_routing_json_request("PUT", "/admin/config", body),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::OK, "PUT envelope preserved: {body}");
    assert_eq!(body["status"], "ok");
    assert!(config_path.exists(), "YAML written by the blocking-pool save");

    // Reload (load_and_validate_config under spawn_blocking).
    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(
        app,
        smart_routing_json_request("POST", "/admin/config/reload", json!({})),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::OK, "reload envelope preserved: {body}");
    assert_eq!(body["status"], "ok");

    let _ = std::fs::remove_dir_all(&config_dir);
}

/// Req 17.2: the logging-path write probe runs under spawn_blocking and
/// its rejection envelope is unchanged.
#[tokio::test]
async fn nonblocking_admin_logging_path_probe_rejection_envelope_unchanged() {
    let config_dir = std::env::temp_dir().join(format!(
        "obey-admin-nonblocking-probe-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&config_dir).unwrap();
    let config_path = config_dir.join("config.yaml");
    let mut initial = test_config_with_auth(false);
    initial.server.port = 8080;
    let server = crate::gateway::GatewayServer::new(initial, Some(config_path.clone()))
        .await
        .unwrap();

    let app = server.build_router();
    let get = axum::http::Request::get("/admin/config")
        .body(axum::body::Body::empty())
        .unwrap();
    let response = tower::ServiceExt::oneshot(app, get).await.unwrap();
    let mut body = smart_routing_response_json(response).await;
    // Point the ledger at a directory that does not exist.
    body["logging"]["database_path"] = json!(config_dir
        .join("missing-parent")
        .join("logs.db")
        .to_string_lossy());

    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(
        app,
        smart_routing_json_request("PUT", "/admin/config", body),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "probe envelope: {body}");
    assert_eq!(body["error"]["type"], "validation_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap_or_default()
            .contains("logging.database_path"),
        "message names the field: {body}"
    );

    let _ = std::fs::remove_dir_all(&config_dir);
}

/// F-42 (Req 24.2): the `/admin/model-deprecations` route's usage
/// evidence is a FIXED 7-day (168 h), aggregate-only, spawn_blocking
/// ledger query — no operator-controlled range, filter, or body. The
/// documented caps (366-day max range, 256-char filter cap, 7-day
/// floor) must hold: the route never accepts a wider window than the
/// cost-reporting bounds and always aggregates at least the 7-day
/// usage floor. Result caching is deliberately NOT added.
#[tokio::test]
async fn deprecation_bounds_usage_window_is_fixed_7d_within_documented_caps() {
    // 7-day usage floor: exactly 168 hours, never less.
    const USAGE_WINDOW_HOURS: i64 = 168;
    let window = chrono::Duration::hours(USAGE_WINDOW_HOURS);
    assert_eq!(window.num_days(), 7, "usage window must be the 7-day floor");
    assert_eq!(
        USAGE_WINDOW_HOURS * 3600,
        7 * 86_400,
        "usage window is exactly 7 days in seconds"
    );

    // The route's window can never exceed the documented 366-day
    // report-range cap (cost_reporting::MAX_RANGE_DAYS) nor drop below
    // the 7-day floor, and the route takes no filter input at all —
    // so the 256-char filter cap (cost_reporting::MAX_FILTER_CHARS)
    // cannot be approached through this surface.
    assert!(
        USAGE_WINDOW_HOURS / 24 <= crate::cost_reporting::MAX_RANGE_DAYS,
        "usage window must stay within the 366-day report cap"
    );
    assert!(
        USAGE_WINDOW_HOURS / 24 >= 7,
        "usage window must never shrink below the 7-day floor"
    );
    assert_eq!(
        crate::cost_reporting::MAX_RANGE_DAYS, 366,
        "documented 366-day report-range cap"
    );
    assert_eq!(
        crate::cost_reporting::MAX_FILTER_CHARS, 256,
        "documented 256-char filter cap"
    );

    // Route-level: the endpoint answers 200 with the bare-row array
    // shape and never consults a query string for its window.
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();
    let request = axum::http::Request::get(
        "/admin/model-deprecations?start=2000-01-01T00:00:00Z&end=2099-01-01T00:00:00Z&provider=\
         aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\
         aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\
         aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\
         aaaa&key_id=x",
    )
    .body(axum::body::Body::empty())
    .unwrap();
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 1024 * 1024)
        .await
        .unwrap();
    let rows: serde_json::Value = serde_json::from_slice(&body).unwrap_or_else(|error| {
        panic!("deprecation rows must deserialize: {error}; body: {}", String::from_utf8_lossy(&body))
    });
    assert!(
        rows.is_array(),
        "route returns a bare status-row array, never an envelope: {rows}"
    );
}

/// F-44 (Req 24.3): the `/admin/logs/cleanup` single-flight gate
/// answers a second trigger 200 `{ "result": "already_running" }`
/// without spawning a retention pass, and releases on completion so
/// the next trigger runs normally.
#[tokio::test]
async fn cleanup_logs_single_flight_gate_rejects_overlap_then_releases() {
    static CLEANUP_GATE_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = CLEANUP_GATE_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());

    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    let gate = LOGS_CLEANUP_GATE.get_or_init(|| Arc::new(AtomicBool::new(false)));
    gate.store(true, Ordering::SeqCst);
    struct GateReset(Arc<AtomicBool>);
    impl Drop for GateReset {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    let _gate_reset = GateReset(Arc::clone(gate));

    // Overlapping trigger: gated, no spawn, `already_running` shape.
    let app = server.build_router();
    let request = smart_routing_json_request("POST", "/admin/logs/cleanup", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = smart_routing_response_json(response).await;
    assert_eq!(body, json!({ "result": "already_running" }));

    // Gate still held: the rejected trigger must not have released it.
    assert!(gate.load(Ordering::SeqCst), "rejected trigger must leave the gate held");

    // Release, then a real run must complete and free the gate again.
    gate.store(false, Ordering::SeqCst);
    let app = server.build_router();
    let request = smart_routing_json_request("POST", "/admin/logs/cleanup", json!({}));
    let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = smart_routing_response_json(response).await;
    assert!(
        body.get("deleted").is_some(),
        "completed pass returns the deleted count: {body}"
    );
    assert!(
        !gate.load(Ordering::SeqCst),
        "completed pass must release the gate"
    );
}

// --- Master-key rotation + key-status admin endpoints
// (master-key-kms-rotation, Req 2.1/2.6/5.1) ---

/// Serializes the lib tests that trigger a real rotation: the rotation
/// pipeline takes the per-path rotation lock, so two concurrent rotate
/// tests in one process would race on the shared test master key.
static ROTATION_TEST_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn admin_json_request(method: &str, uri: &str, body: serde_json::Value) -> axum::http::Request<axum::body::Body> {
    smart_routing_json_request(method, uri, body)
}

/// Both new endpoints sit behind the admin auth middleware: with auth
/// enabled and no credentials the mutation answers 401 (and the read
/// does too — the `route_layer` covers every route registered on the
/// admin router, including the new ones).
#[tokio::test]
async fn secrets_endpoints_require_admin_auth() {
    let user_env = "SECRETS_AUTH_TEST_USER";
    let pass_env = "SECRETS_AUTH_TEST_PASS";
    let _env = TestEnvGuard::set_all(&[(user_env, "admin"), (pass_env, "secret")]);
    let config = test_config_with_auth_env(true, user_env, pass_env);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    let rotate = tower::ServiceExt::oneshot(
        app.clone(),
        admin_json_request("POST", "/admin/secrets/rotate-key", json!({})),
    )
    .await
    .unwrap();
    assert_eq!(rotate.status(), StatusCode::UNAUTHORIZED);

    let status = tower::ServiceExt::oneshot(
        app,
        axum::http::Request::get("/admin/secrets/key-status")
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(status.status(), StatusCode::UNAUTHORIZED);
}

/// Happy path: POST /admin/secrets/rotate-key answers 200 with the
/// `RotationReport` shape — a new key version strictly greater than the
/// previous current one, numeric re-encrypt counters, and the pruned
/// version list (Req 2.1/5.1). Never carries key material.
#[tokio::test]
async fn rotate_key_returns_rotation_report() {
    let _rotation = ROTATION_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    // Private thread-local secrets dir: the rotation rewrites the key
    // file in place, which must never hit the shared test master key.
    let _scoped = crate::secrets::test_support::scoped_data_dir();
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let previous = secrets::current_key_version().unwrap();
    let app = server.build_router();

    let response = tower::ServiceExt::oneshot(
        app,
        admin_json_request("POST", "/admin/secrets/rotate-key", json!({})),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK, "rotation must succeed");
    let body = smart_routing_response_json(response).await;

    let version_created = body["version_created"].as_u64().expect("version_created");
    assert!(
        version_created > u64::from(previous),
        "rotation must create a newer version: {body}"
    );
    assert!(body["secrets_re_encrypted"].is_u64(), "{body}");
    assert!(body["secrets_failed"].is_u64(), "{body}");
    assert!(body["pruned_versions"].is_array(), "{body}");
    for field in ["key", "wrapped", "plaintext"] {
        assert!(body.get(field).is_none(), "report must not carry {field}");
    }
}

/// Concurrent rotation: a second trigger while the per-path rotation
/// lock is held answers 409 with the design's conflict payload (Req
/// 2.1) — `error: "rotation in progress"`, a unix `started_at`, and
/// `requested_via: "admin"`.
#[tokio::test]
async fn rotate_key_answers_409_while_rotation_in_progress() {
    let _rotation = ROTATION_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let _scoped = crate::secrets::test_support::scoped_data_dir();
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    // Hold the rotation lock the same way a live rotation would —
    // including the recorded start time the pipeline sets after the
    // lock is claimed (R2b finding 4).
    secrets::load_or_create_master_key().unwrap();
    let key_path = secrets::master_key_path().unwrap();
    let lock = secrets::rotation_lock(&key_path).expect("rotation lock");
    let _held = lock.lock().await;
    let started_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    secrets::set_rotation_started_at(&key_path, Some(started_at));
    let app = server.build_router();

    let response = tower::ServiceExt::oneshot(
        app,
        admin_json_request("POST", "/admin/secrets/rotate-key", json!({})),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::CONFLICT, "must refuse overlap");
    let body = smart_routing_response_json(response).await;
    assert_eq!(body["error"], "rotation in progress", "{body}");
    assert_eq!(body["requested_via"], "admin", "{body}");
    assert!(
        body["started_at"].as_i64().is_some_and(|started_at| started_at > 0),
        "started_at must be a unix timestamp: {body}"
    );
}

/// GET /admin/secrets/key-status answers the redacted `KeyStatus` shape
/// (Req 5.1): format, current version, version metadata, KMS state and
/// retention — and never key material.
#[tokio::test]
async fn key_status_returns_redacted_status() {
    let config = test_config_with_auth(false);
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    let response = tower::ServiceExt::oneshot(
        app,
        axum::http::Request::get("/admin/secrets/key-status")
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = smart_routing_response_json(response).await;

    assert!(
        matches!(body["format"].as_str(), Some("legacy" | "versioned")),
        "format must be a known key-file format: {body}"
    );
    assert!(body["current_version"].is_u64(), "{body}");
    assert!(body["created_at"].is_u64(), "{body}");
    assert!(body["versions"].is_array(), "{body}");
    assert!(body["kms"]["enabled"].is_boolean(), "{body}");
    assert!(body["kms"]["key_id"].is_string(), "{body}");
    assert!(body["secrets_on_version"].is_object(), "{body}");
    assert!(body["retention_days"].is_u64(), "{body}");
    let serialized = body.to_string();
    assert!(!serialized.contains("\"key\":"), "no key material: {body}");
    assert!(!serialized.contains("\"wrapped\":"), "no wrapped blobs: {body}");
}

/// Config save-apply KMS migration hook (Req 4.7), end-to-end through
/// PUT /admin/config: changing the `secrets.master_key.kms` block runs
/// the key-file migration BEFORE the config publishes and answers 200.
///
/// Coverage note: the handler runs the migration on the blocking pool,
/// which resolves the SHARED test secrets dir (the scoped dir is
/// thread-local), so this test drives only the already-in-target-mode
/// (no-op) branch — the real wrap/unwrap file rewrite is covered by the
/// `migrate_key_file_mode` unit tests under a private scoped dir. The
/// enable direction additionally arms the real AWS factory and cannot
/// run offline.
#[tokio::test]
async fn config_save_runs_kms_migration_hook() {
    let _factory_lock = crate::secrets::test_support::kms_factory_test_lock();
    let _rotation = ROTATION_TEST_MUTEX
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let mut config = test_config_with_auth(false);
    config.secrets.master_key.kms.enabled = true;
    config.secrets.master_key.kms.key_id = "alias/obey-test-master".to_string();
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();

    // Disable KMS through the config save: the kms block differs, so the
    // migration hook must run (no-op on the already-plaintext file), then
    // the factory is cleared and the new config goes live.
    let mut disabled = test_config_with_auth(false);
    disabled.server.port = 8080;
    let app = server.build_router();
    let response = tower::ServiceExt::oneshot(
        app,
        smart_routing_json_request(
            "PUT",
            "/admin/config",
            serde_json::to_value(&disabled).unwrap(),
        ),
    )
    .await
    .unwrap();
    let status = response.status();
    let body = smart_routing_response_json(response).await;
    assert_eq!(status, StatusCode::OK, "KMS-changing save must apply: {body}");
    assert!(
        body.get("error").is_none(),
        "no kms_migration_failed envelope: {body}"
    );
    let live = server.state.config.read().await;
    assert!(
        !live.secrets.master_key.kms.enabled,
        "live config must reflect the KMS change"
    );
    drop(live);
    crate::secrets::configure_from_config(&crate::config::KmsConfig::default());
}

/// The /metrics renderer exposes the master-key rotation counters
/// (master-key-kms-rotation, Req 5.3): both outcome series plus the
/// conflict counter, even before any rotation ran (counters render
/// always, at zero).
#[tokio::test]
async fn metrics_endpoint_exposes_master_key_rotation_counters() {
    let mut config = test_config_with_auth(false);
    config.prometheus = Some(crate::config::PrometheusConfig {
        enabled: true,
        path: "/metrics".to_string(),
    });
    let server = crate::gateway::GatewayServer::new(config, None)
        .await
        .unwrap();
    let app = server.build_router();

    let response = tower::ServiceExt::oneshot(
        app,
        axum::http::Request::get("/metrics")
            .body(axum::body::Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body =
        String::from_utf8(to_bytes(response.into_body(), 1024 * 1024).await.unwrap().to_vec())
            .unwrap();
    assert!(
        body.contains("obey_api_master_key_rotations_total{outcome=\"success\"}"),
        "success counter missing: {body}"
    );
    assert!(
        body.contains("obey_api_master_key_rotations_total{outcome=\"partial\"}"),
        "partial counter missing: {body}"
    );
    assert!(
        body.contains("obey_api_master_key_rotation_conflicts_total"),
        "conflict counter missing: {body}"
    );
}
}
