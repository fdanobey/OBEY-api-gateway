pub mod decisions;
pub mod gemini_catalog;
pub mod handlers;
pub mod memory_dispatch;
pub mod models_metadata;
pub mod telemetry_seam;

use crate::telemetry::exporter::TelemetryExporter;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use axum::{
    http::{HeaderValue, Method},
    response::Redirect,
    routing::{get, post},
    Router,
};
use dashmap::DashMap;
use tokio::sync::RwLock;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;

use crate::admin;
use crate::assistants::AssistantsStore;
use crate::cache::{ExactCache, SemanticCache};
use crate::config::{AdminSecurityMode, Config, Provider};
use crate::error::GatewayError;
use crate::guardrail::GuardrailEngine;
use crate::logger::RequestLogger;
use crate::memory::{
    MemoryExtractionProvider, MemorySystem, PiiProviderChoice, PiiProviderSelection,
    ResolvedPiiProvider, SensitiveProtection,
};
use crate::metrics::{Metrics, ProviderBudgetStore, ProviderBudgetStoreError};
use crate::oauth::{OAuthManager, OAuthTokenStore};
use crate::prompt_library::{build_prompt_library, PromptLibrary};
use crate::responses::ResponsesStore;
use crate::router::router::Router as RequestRouter;
use crate::structured_output::StructuredOutputEngine;
use crate::stream_journal::{ResumeBounds, StreamJournal};

/// Map `StreamingConfig::resume` (defaulting when the `streaming` section is
/// absent) into the journal's hot-reloadable bounds.
fn resume_bounds_from_config(streaming: Option<&crate::config::StreamingConfig>) -> ResumeBounds {
    let resume = streaming
        .map(|s| &s.resume)
        .cloned()
        .unwrap_or_default();
    ResumeBounds {
        enabled: resume.enabled,
        ttl: std::time::Duration::from_secs(resume.resume_ttl_seconds),
        max_bytes_per_stream: resume.resume_max_bytes_per_stream,
    }
}

use crate::virtual_keys::VirtualKeyManager;
use crate::webhooks::alerts::ScopeRef;
use crate::webhooks::ledger::WebhookLedgerStore;
use crate::webhooks::{ProviderBudgetAlerts, WebhookNotifier};

/// Interval between reservation-sweeper ticks (spec
/// `virtual-keys-enterprise-readiness`, task 6): leases expire on a
/// 15-minute default, so a 60-second sweep bounds recovery latency well
/// inside one lease.
const VK_RESERVATION_SWEEPER_INTERVAL: std::time::Duration =
    std::time::Duration::from_secs(60);

/// Shared application state accessible by all route handlers.
#[derive(Clone)]
pub struct AppState {
    pub config: Arc<RwLock<Config>>,
    pub config_path: Arc<std::path::PathBuf>,
    /// Monotonic counter bumped on every successful config publish
    /// (startup construction and each hot-reload swap). A cheap config
    /// generation for caches keyed on "the served config changed"
    /// (remediation R2b, finding 5) — replaces O(config) hashing of the
    /// serialized config on the key-status read path.
    pub config_generation: Arc<AtomicU64>,
    pub router: Arc<RequestRouter>,
    pub logger: Arc<RequestLogger>,
    pub assistants_store: Arc<AssistantsStore>,
    pub cache: Option<Arc<SemanticCache>>,
    /// Tier-1 in-memory exact-match response cache (always present;
    /// disabled internally when `config.exact_cache.enabled = false`).
    pub exact_cache: Arc<ExactCache>,
    pub metrics: Arc<Metrics>,
    pub shutting_down: Arc<AtomicBool>,
    pub oauth_manager: Option<Arc<OAuthManager>>,
    pub oauth_usage_tracker: Arc<crate::oauth::UsageTracker>,
    /// Copilot credential-lifecycle manager (github-copilot-oauth-provider,
    /// task 9); the SAME `Arc` the router dispatches through, surfaced here
    /// for the admin `/admin/oauth/github-copilot/*` family. `None` without
    /// a master-key path (the same gate that constructs the router's
    /// manager).
    pub copilot_manager: Option<Arc<crate::oauth::github_copilot::manager::CopilotTokenManager>>,
    /// Copilot usage tracker (short/weekly/premium windows fed by the
    /// task-7 adapter); same `Arc` as the router's. `None` under the same
    /// master-key gate as `copilot_manager`.
    pub copilot_usage_tracker: Option<Arc<crate::oauth::UsageTracker>>,
/// Copilot model catalog sync (task 8); feeds `/v1/models` when a
/// `github-copilot` provider exists. `None` under the same
/// master-key gate as the router's Copilot token manager.
pub copilot_catalog: Option<Arc<crate::oauth::github_copilot::catalog::CopilotCatalogSync>>,
/// Free-tier credential registry (oauth-free-tier-stacking, task 8):
/// the SAME `Arc` the router resolves preset bearers through, surfaced
/// here for the admin free-tier endpoints. `None` without a master-key
/// path (the same gate that constructs the router's registry).
///
/// STARTUP LIFETIME: the registry and its managers are constructed once
/// in `GatewayServer::new`. `apply_runtime_config_update` (config
/// hot-reload) deliberately NEVER rebuilds or clears them — login
/// sessions, refresh loops and per-preset usage trackers survive every
/// reload (same discipline as `copilot_manager` / `oauth_manager`).
pub free_tier_registry: Option<Arc<crate::oauth::free_tier::registry::FreeTierCredentialRegistry>>,
/// Free-tier model catalog syncs (oauth-free-tier-stacking, task 10):
/// one [`FreeTierCatalogSync`](crate::oauth::free_tier::catalog::FreeTierCatalogSync)
/// per preset present in config, keyed by preset. Each sync feeds the
/// FREE subset of its preset's `/models` catalog into the `/v1/models`
/// aggregation, owner-tagged with the provider name (the same
/// association Copilot catalog entries carry). Behind a lock — like
/// `gemini_catalog` — because `apply_runtime_config_update` swaps the
/// set when a preset provider's identity (preset, provider name,
/// effective base URL, auth kind, static-key fingerprint) changes on
/// reload; identity-unchanged presets keep their `Arc` so the
/// last-known-good model list survives.
pub free_tier_catalogs: Arc<
    std::sync::RwLock<
        Vec<(
            crate::oauth::free_tier::presets::FreeTierPreset,
            Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>,
        )>,
    >,
>,
/// Gemini model-catalog sync (gemini-model-catalog-discovery,
    /// task 4): serves the last known good catalog for the FIRST
    /// configured `gemini` provider to `/v1/models` and the Gemini
    /// native models doors; `None` (inner) without a gemini provider.
    /// Behind a lock — unlike `copilot_catalog` — because
    /// `apply_runtime_config_update` rebuilds the sync when the
    /// gemini provider identity changes while the gateway runs.
    pub gemini_catalog: Arc<
        RwLock<Option<Arc<crate::gateway::gemini_catalog::GeminiCatalogSync>>>,
    >,
    /// Handle of the live `gemini_catalog` background sync task, kept
    /// so a provider-identity reload can abort the superseded task
    /// before spawning its replacement (the Copilot catalog discards
    /// its handle; here abort-on-rebuild requires it). `None` while no
    /// gemini provider exists.
    pub gemini_catalog_task: Arc<tokio::sync::Mutex<Option<tokio::task::JoinHandle<()>>>>,
    pub codex_models_discovery: Arc<crate::codex::models_discovery::ModelsDiscovery>,
    /// Virtual key manager: caller authentication and usage governance.
    /// Always present; enforcement is gated by `config.virtual_keys.enforcement`
    /// (default `disabled`), so an unconfigured deployment is unaffected.
    pub virtual_key_manager: Arc<VirtualKeyManager>,
    /// Durable admission seam (spec `virtual-keys-enterprise-readiness`,
    /// task 6): shared [`DurableKeyPolicyAdmission`] over the same `keys.db`
    /// store the manager holds. Handlers call `authorize_and_reserve` before
    /// the first upstream send on billable-bounded routes and
    /// `release_unbilled` when no billable work happened; the router's
    /// billable-usage sink settles per attempt. Always present — policy
    /// rejections are per-request, construction never fails.
    pub virtual_key_admission: std::sync::Arc<
        dyn crate::virtual_keys::KeyPolicyAdmission,
    >,
    /// Active assistant runs keyed by run_id for cancellation support.
    /// The watch sender emits `true` to signal abort.
    pub active_runs: Arc<DashMap<String, tokio::sync::watch::Sender<bool>>>,
    /// Guardrail engine snapshot (Req 1.8, 8.5).
    ///
    /// `None` (inner) when no `guardrails` section is configured. Wrapped in an
    /// `Arc<RwLock<..>>` so hot-reload can swap in a freshly built engine while
    /// in-flight requests keep the `Arc<GuardrailEngine>` they cloned at request
    /// start — mirroring how `config: Arc<RwLock<Config>>` is snapshotted.
    /// Handlers (tasks 13.2/13.3) take a snapshot with
    /// `state.guardrail_engine.read().await.clone()` and run the whole request
    /// against that clone.
    pub guardrail_engine: Arc<RwLock<Option<Arc<GuardrailEngine>>>>,
/// Last guardrail engine rebuild failure message, if any (Req: reload
/// visibility). `Some` when the most recent hot-reload's guardrail build
/// failed and the previous engine was kept; cleared on the next
/// successful build. Exposed through the admin API so operators can tell
/// the active policy from the attempted-but-rejected one.
pub guardrail_reload_error: Arc<RwLock<Option<String>>>,
    /// Last rejected memory-related config update applied through
    /// [`apply_runtime_config_update`] (for example a file edit plus reload
    /// that changes `memory.database_path`). `Some` while the live memory
    /// settings differ from the attempted ones; cleared by the next
    /// successful update. Exposed by `GET /admin/config`.
    pub memory_reload_error: Arc<RwLock<Option<String>>>,
    /// Structured-output engine snapshot.
    ///
    /// `None` (inner) when no top-level `structured_output` section is configured.
    /// The lock-and-`Arc` shape matches the guardrail engine so hot-reload can
    /// atomically replace the engine while in-flight requests retain their
    /// existing snapshot.
    pub structured_output_engine: Arc<RwLock<Option<Arc<StructuredOutputEngine>>>>,
    /// Hot-reloadable persistent-memory snapshot. Initialization failures leave
    /// this empty so the gateway remains available without memory.
    pub memory_system: Arc<RwLock<Option<Arc<MemorySystem>>>>,
    /// Hot-reloadable prompt-library snapshot (prompt-library-versioning,
    /// Task 5). Built from the resolved `prompt_library` config at startup;
    /// store-open failures log an error and leave this empty so the gateway
    /// remains available without the prompt library.
    pub prompt_library: Arc<RwLock<Option<Arc<PromptLibrary>>>>,
    /// Shared agent-loop detection state and middleware configuration.
    pub loop_detector: Arc<crate::loop_detection::middleware::LoopDetectorState>,
    /// Shared replay/live stream for content-free compression statistics.
    pub compression_events: Arc<crate::dashboard::CompressionEventHub>,
    /// Shared bounded replay/live stream for content-free memory activity.
    pub memory_events: Arc<crate::dashboard::MemoryEventHub>,
    /// Live registry of in-flight requests for the dashboard's "In-Flight Requests" view.
    pub active_requests: Arc<crate::active_requests::ActiveRequestRegistry>,
    /// Shared installer/status service for the optional ONNX compression assets.
    pub onnx_assets: Arc<crate::compression::assets::OnnxAssetManager>,
    /// Shared state for the tool definition compression pipeline.
    pub tool_compression_state: Arc<crate::tool_compression::ToolCompressionState>,
    /// Local SQLite store for Responses API (`/v1/responses`) stateful
    /// persistence: `store`, `previous_response_id`, retrieval endpoints.
    pub responses_store: Arc<ResponsesStore>,
    /// Lock-free snapshot of the per-request limits (body size, global
    /// deadline). Read on every request instead of taking `config.read()`, so a
    /// queued config writer cannot stall the whole gateway.
    pub runtime_limits: Arc<crate::runtime_limits::RuntimeLimits>,
    /// Budget-alert webhook subsystem (budget-alerts-unified-webhooks,
    /// Task 5): durable event/delivery ledger at `webhooks.db` (sibling of
    /// `budgets.db`) plus the built-once notifier + provider evaluation
    /// hook. The ledger's idempotent schema init runs at startup even when
    /// dormant; the DORMANCY CONTRACT (Req 3.3) — no evaluation, no ledger
    /// writes with zero endpoints — is enforced inside the hook/notifier,
    /// not by omitting the store.
    pub webhook_ledger: Arc<WebhookLedgerStore>,
    /// `None`-free handle to the provider alert hook; methods internally
    /// no-op while `config.webhooks.endpoints` is empty (Req 3.3).
    pub provider_budget_alerts: Arc<ProviderBudgetAlerts>,
    /// Model-deprecation runtime-detection state
    /// (model-deprecation-alerts spec, Task 5): the SAME `Arc` the
    /// router's error-classification sites and candidate selector use,
    /// surfaced here for later admin/scanner tasks. Wire-only in this
    /// task — no scanner loop, no event emission.
pub deprecation_state: Arc<crate::model_deprecations::state::DeprecationState>,
/// Model-deprecation metadata scanner (model-deprecation-alerts,
/// Task 7): built once in `GatewayServer::new` on the same config
/// and state Arcs the router holds. The admin manual-trigger
/// route and the background cadence loop (spawned in
/// [`GatewayServer::start_with_shutdown`]) share this single
/// instance — one built-once HTTP client, one single-flight
/// guard, one last-scan view.
pub deprecation_scanner: Arc<crate::model_deprecations::scanner::ModelMetadataScanner>,
    /// The shared notifier behind `provider_budget_alerts` (same
    /// construction, same Arc) — held separately so the admin
    /// test-send route reuses the built-once client instead of
    /// constructing a new notifier per request.
    pub webhook_notifier: Arc<WebhookNotifier>,
    /// Performance-alerts emission state (performance-alerts spec,
    /// Task 5): the daily-drift evaluation orchestrator over the
    /// requests ledger, sharing the config / logger / ledger /
    /// notifier Arcs. The hourly background loop is spawned ONLY in
    /// [`GatewayServer::start_with_shutdown`] — never here — so
    /// `GatewayServer::new` stays test-safe (no timers firing in
    /// oneshot tests).
    pub performance_alert_state:
        Arc<crate::performance_alerts::emission::PerformanceAlertState>,
    /// Usage-anomaly-alerts emission state (usage-anomaly-alerts
    /// spec, Task 6): the per-key daily-drift evaluation
    /// orchestrator over the requests ledger, sharing the config /
    /// logger / ledger / notifier Arcs plus the virtual-key name
    /// resolver. The hourly background loop is spawned ONLY in
    /// [`GatewayServer::start_with_shutdown`] — never here — so
    /// `GatewayServer::new` stays test-safe (no timers firing in
    /// oneshot tests).
pub usage_anomaly_alert_state:
Arc<crate::usage_anomaly_alerts::emission::UsageAnomalyAlertState>,
/// Update-system shared state (update-system, task 4): the last
/// check result behind a tokio RwLock plus the daily checker. The
/// loop is spawned ONLY in [`GatewayServer::start_with_shutdown`]
/// (when `updates.enabled`) — never in `new` — so oneshot tests
/// stay network-free; hot-reload start/stops it in
/// [`apply_runtime_config_update`].
pub update_state:
Arc<tokio::sync::RwLock<crate::updates::check::UpdateState>>,
/// Daily manifest checker (see `update_state`).
pub update_checker: Arc<crate::updates::check::UpdateChecker>,
    /// OTLP trace exporter (opentelemetry-trace-export spec, task
    /// 6). Dormant until `apply_config` sees an enabled section;
    /// span emission runs at the request-completion seams in
    /// `handlers.rs` via `telemetry_seam`.
    pub telemetry_exporter: TelemetryExporter,
/// Cheap lock-free telemetry snapshot (enabled flag + sampler
/// + content-capture settings) read per request completion.
pub telemetry_snapshot: Arc<telemetry_seam::TelemetrySnapshot>,
/// Stream-journal registry (streaming-resume spec, Task 1): bounded
/// write-before-send event log backing stream resume. Constructed with
/// default [`ResumeBounds`] until Task 3's `streaming.resume` config lands;
/// a later task wires the real config and hot-reload (`update_bounds`).
    /// The TTL reaper interval task is spawned in
    /// [`GatewayServer::start_with_shutdown`], never in `new`, so construction
    /// stays test-safe.
    pub stream_journal: Arc<StreamJournal>,
 /// Config-change safety net store handle
/// (config-change-safety-net, Task 3): opened at startup via the
/// sibling placement rule; an open failure degrades to an in-memory
/// sentinel (warn logged) instead of blocking the boot. Startup
/// reconcile runs in `new` — captures a startup snapshot when the
/// on-disk hash differs from the last applied one.
pub config_history: Arc<crate::config_history::HistoryStore>,
/// True when the config-history store could NOT be opened on disk and
/// the gateway is running on the in-memory fallback
/// (config-change-safety-net remediation). Immutable after
/// construction — a plain bool read needs no lock. When true the
/// capture seams no-op (no writes to a store that vanishes on
/// restart) and the history admin endpoints report `enabled: false`
/// instead of phantom in-memory rows.
pub config_history_degraded: bool,
/// Per-peer Basic-auth failure throttle state
/// (admin-panel-parity-remediation, Req 4; F-04): peer IP → failure
/// counters + optional backoff deadline. Keyed exactly like the
/// circuit breakers/rate limiters (on `AppState`, never process-global).
/// Expiry is purely time-based — no background eviction task.
pub admin_throttle: Arc<crate::admin::AdminThrottleState>,
/// Admin identity subsystem (admin-sso-rbac-mfa, task 7): the SQLite
/// session/user/TOTP store, the session + user services, and the OIDC
/// client when SSO is enabled. Constructed once at startup from
/// `admin.auth.store_path` (default `./admin-auth.db`). In Basic-only
/// mode (SSO disabled, no store file yet) the manager is built on an
/// ephemeral in-memory store so startup never touches disk or aborts —
/// see the construction site. SSO-enabled configs still fail closed at
/// startup. SSO enable/disable changes apply on the next restart (the
/// OIDC client is bound at construction), mirroring the virtual-key
/// store's restart rule.
pub admin_auth: Arc<crate::admin_auth::middleware::AdminAuthManager>,
/// Patched admin index page cache (admin-panel-parity-remediation
/// Req 7 & 9; F-07, F-08): the SPA HTML with base tag and dashboard
/// link injected, keyed by `admin.path`. On `AppState` like the
/// throttle state; invalidated by key comparison whenever the admin or
/// dashboard path changes.
pub admin_index_cache: Arc<crate::admin::AdminIndexCache>,
}

/// Core HTTP server wrapping Axum with middleware and integrated components.
pub struct GatewayServer {
    pub state: AppState,
}

/// Connect timeout for the Copilot OAuth clients (manager + catalog),
/// mirroring `get_or_create_http_client`'s 10 s connect discipline.
const COPILOT_HTTP_CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
/// Total-request timeout for the Copilot OAuth clients: a stalled
/// api.github.com exchange during the dispatch-path inline refresh must
/// fail over instead of hanging the request indefinitely.
const COPILOT_HTTP_TOTAL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// HTTP client for Copilot OAuth legs (device flow, token exchange,
/// catalog fetch) with explicit connect + total timeouts.
fn copilot_oauth_http_client() -> reqwest::Client {
reqwest::Client::builder()
.connect_timeout(COPILOT_HTTP_CONNECT_TIMEOUT)
.timeout(COPILOT_HTTP_TOTAL_TIMEOUT)
.build()
.unwrap_or_else(|_| reqwest::Client::new())
}

/// HTTP client for the free-tier preset OAuth legs (Kilo / OrcaRouter
/// device flow, token exchange, refresh) — same timeout discipline as
/// the Copilot OAuth client so a stalled exchange on the dispatch-path
/// inline refresh fails over instead of hanging the request.
fn free_tier_oauth_http_client() -> reqwest::Client {
copilot_oauth_http_client()
}

/// Stream-journal reaper cadence (streaming-resume Task 1): half the TTL,
/// clamped to at least 1 s so a tiny TTL cannot spin the loop.
fn reaper_interval(ttl: std::time::Duration) -> std::time::Duration {
    std::time::Duration::max(ttl / 2, std::time::Duration::from_secs(1))
}

/// Rehydrate an [`crate::virtual_keys::AdmissionPermit`] from its durable
/// reservation row (spec `virtual-keys-enterprise-readiness`, task 6 sink).
/// The router's normalized event carries only the permit UUID join key, so
/// settlement re-reads the row to recover the exact policy revision, window,
/// and envelope the admission pinned. `None` when the row is gone (already
/// terminal or never admitted); any read failure surfaces as an error so the
/// caller can warn and leave the liability to the sweeper.
fn load_settlement_permit(
    store: &std::sync::Arc<crate::virtual_keys::KeyStore>,
    permit_id: uuid::Uuid,
) -> Result<Option<crate::virtual_keys::AdmissionPermit>, crate::virtual_keys::KeyStoreError> {
    let Some(record) = store.get_reservation(&permit_id.to_string())? else {
        return Ok(None);
    };
    Ok(Some(crate::virtual_keys::AdmissionPermit {
        id: permit_id,
        key_id: record.key_id,
        logical_request_id: record.logical_request_id,
        policy_revision: record.policy_revision,
        window_id: record.window_id,
        reserved_usd: record.reserved_usd,
        reserved_tokens: record.reserved_tokens,
        lease_expires_at: record.lease_expires_at,
        state: record.state,
    }))
}

impl GatewayServer {
    /// Build a new GatewayServer from a validated Config.
    pub async fn new(
        mut config: Config,
        config_path: Option<std::path::PathBuf>,
    ) -> Result<Self, GatewayError> {
        // Master-key KMS wiring (master-key-kms-rotation, Req 4.4): arm the
        // process-wide KMS factory from config BEFORE the first master-key
        // load so `kms.enabled` actually drives the unwrap path. Fail fast:
        // a wrapped key file that cannot be unwrapped (or a wrapped file
        // with KMS disabled) aborts startup instead of silently falling
        // back to an unprotected key. The load itself is the first unwrap.
        crate::secrets::configure_from_config(&config.secrets.master_key.kms);
        crate::secrets::load_or_create_master_key().map_err(|error| {
            GatewayError::Configuration(format!(
                "master key unavailable: {error}"
            ))
        })?;

        let logger = RequestLogger::new(config.logging.clone())
            .map_err(|e| GatewayError::Database(e.to_string()))?;
        let assistants_path = AssistantsStore::sibling_database_path(&config.logging.database_path);
        let assistants_store = AssistantsStore::new(&assistants_path)
            .map_err(|e| GatewayError::Database(e.to_string()))?;

        let responses_path = ResponsesStore::sibling_database_path(&config.logging.database_path);
        let responses_store = ResponsesStore::new(&responses_path)
            .map_err(|e| GatewayError::Database(e.to_string()))?;

        let config_arc = Arc::new(RwLock::new(config.clone()));
        let metrics = Arc::new(Metrics::new());

        // --- Persistent provider-budget store (persistent budgets, Task 3) ---
        // `budgets.db` is a sibling of the logs database, following the same
        // placement rule as `assistants.db` / `responses.db`. The store is the
        // durable owner of per-provider budget-window spend; the metrics
        // atomics act as a write-through cache of it. Budgets are a safety
        // control, so a store open/migration failure aborts startup with the
        // exact path and SQLite error instead of silently continuing with
        // zeroed spend. (`ProviderBudgetStore::new` runs the idempotent
        // `init()` schema migration.)
        let budgets_path = budgets_db_path(&config.logging.database_path);
        {
            let store = ProviderBudgetStore::new(&budgets_path)
                .map_err(|error| budget_store_startup_error("open", &budgets_path, &error))?;
            let store = Arc::new(store);
            // Seed limits from config (the authority for limits) and restore
            // persisted spend from the store (the durable truth — store value
            // wins over the fresh atomics). Providers without a configured limit
            // still have their persisted spend restored here; their future spend
            // accrual is Task 4.
            metrics.set_provider_budget_store(store.clone());
            metrics.seed_provider_budget_limits(&config);
            restore_provider_budgets(&metrics, store.as_ref(), &budgets_path)?;
        }

        // --- Budget-alert webhooks (budget-alerts-unified-webhooks, Task 5) ---
        // `webhooks.db` follows the sibling placement rule of `budgets.db`
        // (same parent as the logs database). The ledger's idempotent schema
        // init runs here regardless of dormancy (allowed by the contract);
        // a store open failure is non-fatal — the ledger is observability,
        // not a safety control (design, Error Handling 3) — so the gateway
        // starts with alerting degraded instead of refusing to boot.
        let webhooks_path = webhooks_db_path(&config.logging.database_path);
        let (webhook_ledger, webhook_notifier, provider_budget_alerts) =
            match WebhookLedgerStore::new(&webhooks_path) {
                Ok(ledger) => {
                    let ledger = Arc::new(ledger);
                    match WebhookNotifier::new(config_arc.clone(), ledger.clone()).await {
                        Ok(notifier) => {
                            let notifier = Arc::new(notifier);
                            let alerts = Arc::new(ProviderBudgetAlerts::new(notifier.clone()));
                            (ledger, notifier, alerts)
                        }
                        Err(error) => {
                            tracing::warn!(
                                path = %webhooks_path.display(),
                                error = %error,
                                "Failed to build webhook delivery client; budget-alert delivery starts degraded"
                            );
                            degraded_webhooks(config_arc.clone()).await
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        path = %webhooks_path.display(),
                        error = %error,
                        "Failed to open webhooks ledger; budget-alert delivery starts degraded"
                    );
            // Degraded sentinel: an in-memory ledger that never lands on
            // disk. Evaluation still runs (Req 1.1) but event history
            // degrades to the warn log only.
            degraded_webhooks(config_arc.clone()).await
        }
    };
// --- Config history store (config-change-safety-net, Task 3) ---
// `config_history.db` follows the sibling placement rule of
// `budgets.db`. An open failure is non-fatal — the safety net is
// observability, not a safety control — so the gateway starts with
// history degraded (in-memory sentinel, warn logged) instead of
// refusing to boot. Unlike the old silent `open_or_in_memory` swap,
// the degradation is now VISIBLE: `config_history_degraded` is latched
// onto the AppState so the capture seams skip the phantom store and
// the admin endpoints answer with the disabled shapes (no
// captures-then-vanish-on-restart availability lie, no phantom reads).
let config_history_path = config_history_db_path(&config.logging.database_path);
let (config_history, config_history_degraded) =
match crate::config_history::HistoryStore::new(&config_history_path) {
Ok(store) => (Arc::new(store), false),
Err(error) => {
tracing::warn!(
path = %config_history_path.display(),
error = %error,
"config history degraded: store open failed, continuing with an in-memory store"
);
(
Arc::new(crate::config_history::HistoryStore::new_in_memory()),
true,
)
}
};
        let compression_events = Arc::new(crate::dashboard::CompressionEventHub::new());
        let memory_events = Arc::new(crate::dashboard::MemoryEventHub::new());
        // Filled right after AppState exists: the routed consolidation and
        // extraction adapter needs the router, which is built after the
        // memory system.
        let memory_dispatch_cell = Arc::new(std::sync::OnceLock::new());
        let memory_deps = MemoryRuntimeDeps {
            memory_events: memory_events.clone(),
            dispatch: memory_dispatch_cell.clone(),
        };
        let memory_system = Arc::new(RwLock::new(
            match build_memory_runtime(&config, &memory_deps).await {
                Ok(system) => system,
                Err(error) => {
                    tracing::error!(error = %error, "Memory system initialization failed; gateway will continue without memory");
                    None
                }
            },
        ));
        // Prompt-library snapshot (prompt-library-versioning, Req 6.4 / 7.3):
        // open-or-create the store at startup; a failure degrades the feature
        // (error logged, `None` stored) instead of blocking the boot. Schema
        // init only — the library stays dormant until a prompt exists.
        let prompt_library = Arc::new(RwLock::new(
            match build_prompt_library(&config.prompt_library) {
                Ok(library) => Some(library),
                Err(error) => {
                    tracing::error!(error = %error, "Prompt library initialization failed; gateway will continue without the prompt library");
                    None
                }
            },
        ));
    let mut router = RequestRouter::new(config_arc.clone(), metrics.clone());
    router.set_memory_system(memory_system.clone());
    router.set_compression_event_hub(compression_events.clone());
    // Model-deprecation state (model-deprecation-alerts, Task 5):
    // constructed once, shared between the router (runtime-gone
    // recording + candidate skip) and AppState (admin/scanner tasks
    // 6-8). Wire-only here — the scanner loop and event emission are
    // later tasks.
 let deprecation_state = Arc::new(crate::model_deprecations::state::DeprecationState::default());
 router.set_deprecation_state(deprecation_state.clone());
        // Scanner (Task 7 + Task 9 emission wiring): same config +
        // state Arcs as the router, plus the shared logger/notifier
        // Arcs so every completed scan pass fires
        // `spawn_deprecation_emission` (fire-and-forget inside
        // `scan_all`); the background loop is spawned in
        // `start_with_shutdown`, never here — `GatewayServer::new`
        // must stay test-safe (no timers firing 15 s after
        // construction in oneshot tests).
    let logger_arc = Arc::new(logger);
    // Performance-alerts emission state (Task 5): built once on the
    // same config / logger / ledger / notifier Arcs AppState holds.
    // No timers start here — the hourly loop lives in
    // `start_with_shutdown` (the deprecation-scanner discipline).
        let performance_alert_state = Arc::new(
            crate::performance_alerts::emission::PerformanceAlertState::new(
                config_arc.clone(),
                logger_arc.clone(),
                webhook_ledger.clone(),
                webhook_notifier.clone(),
            ),
        );
    let deprecation_scanner =
            Arc::new(crate::model_deprecations::scanner::ModelMetadataScanner::with_emission(
                config_arc.clone(),
                deprecation_state.clone(),
                Some((logger_arc.clone(), webhook_notifier.clone())),
            ));
        // Runtime-gone emission deps (Task 9): the router's two
        // `note_runtime_gone` call sites fire
        // `spawn_deprecation_emission` through this per-instance
        // handle (fire-and-forget; bare routers built without it
        // stay dormant).
        router.set_deprecation_emission(logger_arc.clone(), webhook_notifier.clone());
        let precompressed_manager = build_precompressed_manager(&config, config_path.as_deref());
        router.set_precompressed_manager(precompressed_manager);

        let cache = match &config.semantic_cache {
            Some(sc) if sc.enabled => {
                let embedding_provider = config
                    .providers
                    .iter()
                    .find(|p| p.name == sc.embedding_provider);

                let (base_url, api_key) = match embedding_provider {
                    Some(p) => (
                        p.base_url.clone().unwrap_or_default(),
                        p.resolve_api_key().unwrap_or_default(),
                    ),
                    None => (String::new(), String::new()),
                };

                match SemanticCache::new(sc, base_url, api_key).await {
                    Ok(semantic_cache) => Some(Arc::new(semantic_cache)),
                    Err(e) => {
                        tracing::warn!("Semantic cache unavailable, starting without cache: {}", e);
                        None
                    }
                }
            }
            _ => None,
        };

        // --- OAuth manager construction (Req 4.3, 5.1) ---
        let oauth_manager = match crate::secrets::master_key_path() {
            Ok(key_path) => {
                let storage_dir = key_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                let token_path = OAuthTokenStore::default_path(storage_dir);
                let store = OAuthTokenStore::new(token_path);
                let http_client = reqwest::Client::new();
                let manager = Arc::new(OAuthManager::new(store, http_client));

                // Load any previously persisted session from disk (Req 4.3).
                if let Err(e) = manager.load_existing_session().await {
                    tracing::warn!(error = %e, "Failed to load existing OAuth session; starting unauthenticated");
                }

                // Spawn background refresh task (Req 5.1).
                manager.clone().start_refresh_loop();

                // Wire into the request router so OAuth providers can resolve tokens.
                router.set_oauth_manager(manager.clone());

                Some(manager)
            }
            Err(e) => {
                tracing::warn!(error = %e, "Could not determine OAuth storage path; OAuth disabled");
                None
            }
        };

        // --- Codex InstructionsStore construction (Req 7.1, 7.2, 7.8) ---
        // Only constructed when at least one Codex-capable provider exists.
        let has_codex_provider = config.providers.iter().any(is_codex_oauth_provider);
        if has_codex_provider {
            match crate::codex::InstructionsStore::new(&config).await {
                Ok(store) => {
                    let store = Arc::new(store);
                    router.set_instructions_store(store.clone());
                    // Background refresh (non-blocking) so the first fetch
                    // doesn't delay /healthz readiness (Req 7.8). It repeats
                    // hourly so long-running gateways pick up new prompts;
                    // `maybe_refresh` applies its own 24-hour gate, so most
                    // ticks are no-ops. Ticks are skipped while the live
                    // config has no OAuth OpenAI provider (hot-reload).
                    let refresh_store = store.clone();
                    let refresh_config = config_arc.clone();
                    tokio::spawn(async move {
                        let mut tick = tokio::time::interval(CODEX_REFRESH_TICK);
                        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                        loop {
                            // First tick completes immediately: startup refresh.
                            tick.tick().await;
                            let has_codex_provider = refresh_config
                                .read()
                                .await
                                .providers
                                .iter()
                                .any(is_codex_oauth_provider);
                            if has_codex_provider {
                                refresh_store.maybe_refresh().await;
                            }
                        }
                    });
                }
                Err(e) => {
                    tracing::warn!(error = %e, "Failed to initialize Codex InstructionsStore; Codex providers will use bundled fallback");
                }
            }
        }

        // --- OAuth UsageTracker wiring ---
        let oauth_usage_tracker = Arc::new(crate::oauth::UsageTracker::new());
        router.set_oauth_usage_tracker(oauth_usage_tracker.clone());

        // --- GitHub Copilot manager + catalog wiring
        // (github-copilot-oauth-provider, task 9) ---
        // Mirrors the oauth_manager construction block above: master-key
        // gated, session loaded from disk, background refresh loop started.
        // Without a master-key path the gateway still starts — Copilot
        // device-oauth is simply unavailable (Req 9.2's skip gate keeps
        // requests failing over). The manager/tracker live on the router
        // and (as the same Arcs) on AppState for the admin endpoints;
        // only the catalog (needed by /v1/models via AppState) is also
        // surfaced here.
        let (copilot_manager, copilot_usage_tracker) = match crate::secrets::master_key_path() {
            Ok(key_path) => {
                let storage_dir = key_path
                    .parent()
                    .unwrap_or_else(|| std::path::Path::new("."));
                let store = crate::oauth::github_copilot::store::CopilotTokenStore::new(
                    crate::oauth::github_copilot::store::CopilotTokenStore::default_path(
                        storage_dir,
                    ),
                );
                let manager = Arc::new(
                    crate::oauth::github_copilot::manager::CopilotTokenManager::new(
                        store,
                        copilot_oauth_http_client(),
                    ),
                );

                // Restore any persisted session (enc-v1 store, Req 3.2).
                if let Err(e) = manager.load_existing_session().await {
                    tracing::warn!(error = %e, "Failed to load persisted Copilot session; starting unauthenticated");
                }

                // Background lifecycle (refresh tick + backoff, Req 3.3).
                manager.clone().start_refresh_loop();

                router.set_copilot_manager(manager.clone());
                let copilot_usage_tracker = Arc::new(crate::oauth::UsageTracker::new());
                router.set_copilot_usage_tracker(copilot_usage_tracker.clone());

                (Some(manager), Some(copilot_usage_tracker))
            }
            Err(e) => {
                tracing::warn!(error = %e, "Could not determine Copilot OAuth storage path; Copilot OAuth disabled");
                (None, None)
            }
        };
        let copilot_catalog = match (&copilot_manager, &copilot_usage_tracker) {
            (Some(manager), Some(_)) => {
                // Catalog sync (task 8): owner-tagged with the first
                // configured github-copilot provider's name; background
                // sync fetches post-auth on the shared cadence. Only
                // constructed when a github-copilot provider exists.
                if config
                    .providers
                    .iter()
                    .any(|p| p.provider_type == "github-copilot")
                {
                    let owner = copilot_catalog_owner(&config);
                    let catalog = Arc::new(
                        crate::oauth::github_copilot::catalog::CopilotCatalogSync::with_owner(
                            manager.clone(),
                            copilot_oauth_http_client(),
                            owner.clone(),
                        ),
                    );
                    // Seed the configured explicit models list (Req 5.3
                    // input) from the initial config; the reload path
                    // re-seeds below without touching auth state.
                    // Explicit Copilot models live in model-group entries
                    // pointing at the provider (Provider has no `models`
                    // list in this config schema).
                    let configured_models = copilot_configured_models(&config, &owner);
                    catalog.set_configured_models(configured_models).await;
                    catalog.clone().spawn_background_sync();
                    router.set_copilot_catalog(catalog.clone());
                    Some(catalog)
                } else {
                    None
                }
            }
(None, _) | (_, None) => None,
};

// --- Free-tier credential registry wiring (oauth-free-tier-stacking,
// task 8) ---
// Mirrors the copilot_manager block above: master-key gated, per-preset
// stores defaulted under the secrets storage dir, persisted sessions
// restored, and the Kilo background refresh loop started. Without a
// master-key path the gateway still starts — device-oauth presets are
// simply unavailable and the router's eligibility gate keeps requests
// failing over. The registry lives on the router (bearer resolution +
// eligibility) and as the same Arc on AppState for the admin
// endpoints. STARTUP lifetime: hot-reload never touches it.
let free_tier_registry = match crate::secrets::master_key_path() {
Ok(key_path) => {
let storage_dir = key_path
.parent()
.unwrap_or_else(|| std::path::Path::new("."))
.to_path_buf();
let kilo_store = crate::oauth::free_tier::store::default_path(
&storage_dir,
crate::oauth::free_tier::presets::FreeTierPreset::Kilo,
)
.map(crate::oauth::free_tier::store::FreeTierCredentialStore::new);
let orca_store = crate::oauth::free_tier::store::default_path(
&storage_dir,
crate::oauth::free_tier::presets::FreeTierPreset::OrcaRouter,
)
.map(crate::oauth::free_tier::store::FreeTierCredentialStore::new);
            let registry = Arc::new(crate::oauth::free_tier::registry::FreeTierCredentialRegistry::new());
            // Readiness-probe base URL for the Kilo manager: the FIRST
            // configured `kilo`-preset provider's effective base URL
            // (same one-provider-per-preset rule as the catalog block),
            // so a custom provider base_url is probed instead of the
            // preset default. None = no such provider configured.
            let kilo_base_url = config.providers.iter().find(|provider| {
                provider.free_tier_preset.as_deref()
                    == Some(crate::oauth::free_tier::presets::FreeTierPreset::Kilo.wire_name())
            }).and_then(|provider| provider.effective_base_url().map(str::to_string));
            if let Some(store) = kilo_store {
                let manager = Arc::new(crate::oauth::free_tier::kilo::KiloTokenManager::new(
                    store,
                    kilo_base_url
                        .map(crate::oauth::free_tier::kilo::KiloEndpoints::with_base_url)
                        .unwrap_or_else(crate::oauth::free_tier::kilo::KiloEndpoints::production),
                    free_tier_oauth_http_client(),
                ));
if let Err(e) = manager.load_existing_session().await {
tracing::warn!(error = %e, "Failed to load persisted Kilo free-tier session; starting unauthenticated");
}
manager.clone().start_refresh_loop();
registry.register_kilo(manager);
registry.register_usage_tracker(
crate::oauth::free_tier::presets::FreeTierPreset::Kilo,
Arc::new(crate::oauth::UsageTracker::new()),
);
}
if let Some(store) = orca_store {
let manager = Arc::new(crate::oauth::free_tier::orca_router::OrcaRouterManager::new(
store,
crate::oauth::free_tier::orca_router::production_endpoints(),
free_tier_oauth_http_client(),
));
if let Err(e) = manager.load_existing_session().await {
tracing::warn!(error = %e, "Failed to load persisted OrcaRouter free-tier session; starting unauthenticated");
}
registry.register_orca_router(manager);
registry.register_usage_tracker(
crate::oauth::free_tier::presets::FreeTierPreset::OrcaRouter,
Arc::new(crate::oauth::UsageTracker::new()),
);
}
router.set_free_tier_registry(registry.clone());
// Usage-tracker slots for the API-token presets (Req 7.1/8.2/8.3):
// their providers carry traffic and reject with quota-class 429s like
// the device-oauth presets, so the quota-classification path and the
// `/usage` endpoint need a per-preset tracker to record into. No
// manager exists for them — only the tracker slot.
registry.register_usage_tracker(
crate::oauth::free_tier::presets::FreeTierPreset::CloudflareWorkersAi,
Arc::new(crate::oauth::UsageTracker::new()),
);
registry.register_usage_tracker(
crate::oauth::free_tier::presets::FreeTierPreset::BazaarLink,
Arc::new(crate::oauth::UsageTracker::new()),
);
registry.register_usage_tracker(
crate::oauth::free_tier::presets::FreeTierPreset::Kado,
Arc::new(crate::oauth::UsageTracker::new()),
);
Some(registry)
}
Err(e) => {
tracing::warn!(error = %e, "Could not determine free-tier OAuth storage path; device-oauth free-tier presets disabled");
None
}
};

// --- Free-tier model catalog wiring (oauth-free-tier-stacking, task 10) ---
// One FreeTierCatalogSync per preset PRESENT in config (first
// configured provider per preset wins — the registry's one-provider-
// per-preset invariant). Mirrors the Copilot catalog block: the
// constructor performs no network I/O — the initial fetch runs in the
// spawned background tick — and each sync feeds the FREE subset of its
// preset's `/models` catalog into `/v1/models`, owner-tagged with the
// provider name. Bearer source per auth kind: device-oauth presets
// resolve through the shared registry (None while unauthenticated —
// a skip, never a failure); API-token presets use the provider's
// resolved key. Hot-reload re-seeds each sync's configured-models list
// and rebuilds a preset's sync when its provider identity changes
// (`apply_runtime_config_update`); identity-unchanged presets keep
// their sync so the last-known-good catalog survives.
let free_tier_catalogs = build_free_tier_catalogs(&config, free_tier_registry.clone()).await;
for (_, catalog) in &free_tier_catalogs {
    catalog.clone().spawn_background_sync();
}

// --- Gemini catalog wiring (gemini-model-catalog-discovery, task 4) ---
        // Built from the FIRST configured `gemini` provider; the background
        // sync task is spawned (never awaited) so startup does not block on
        // the first fetch. The task handle is kept on AppState so a
        // provider-identity hot-reload can abort the superseded task.
        let (gemini_catalog, gemini_catalog_task) = {
            let outbound_fetch_config = config.security.outbound_fetch.clone();
            match gemini_catalog_from_config(&config, outbound_fetch_config) {
                Some(sync) => {
                    let handle = sync.clone().spawn_background_sync();
                    (Some(sync), Some(handle))
                }
                None => (None, None),
            }
        };
        let gemini_catalog_task = Arc::new(tokio::sync::Mutex::new(gemini_catalog_task));

        // --- Budget-alert webhooks activation (budget-alerts-unified-webhooks,
        // Task 5) ---
        // Attach the provider hook to the router (reset events come from the
        // rollover/admin paths; evaluation rides the persist spawn via the
        // metrics hook below), park restart-interrupted retry chains, and seed
        // restart re-derivation state. All startup work is skipped when the
        // subsystem is dormant (zero endpoints, Req 3.3) except the ledger
        // schema init above — the dormancy contract's one allowed artifact.
        router.set_provider_budget_alerts(provider_budget_alerts.clone());
        {
            let webhooks_active = !config.webhooks.endpoints.is_empty();
            if webhooks_active {
                // NOTE: restart parking runs after AppState assembly (it reads
                // `state.webhook_ledger`); restart re-derivation seeding and the
                // evaluation funnel are wired here.
                // Restart re-derivation (design "Component 1", D11): seed
                // fired-state from the durable budget store so an
                // already-exhausted/warned budget never re-announces after a
                // restart. Rows without a configured limit are skipped by
                // `seed_from_recovered` itself (Req 1.9).
                if let Some(store) = metrics.provider_budget_store() {
                    let alerts_for_seed = provider_budget_alerts.alert_state().clone();
                    for provider in &config.providers {
                        let Some(budget) = &provider.budget else {
                            continue;
                        };
if let Ok(Some(row)) = store.get_spend_and_window(&provider.name) {
let warn_pct = budget.alert_threshold_percent.unwrap_or(80);
// Spend-pace-forecasting Component 4: seed the
// forecast flag from the same conservatively-derived
// window-pace projection the accrual path computes.
// Manual scopes have no window pace: seed from the
// durable trailing aggregate (spawn_blocking ledger
// read; failure downgrades to None — conservative-
// safe, Req 3.7), keeping the seeding conservative.
let policy = budget.reset_policy.unwrap_or(crate::config::BudgetResetPolicy::Manual);
let forecast = if policy == crate::config::BudgetResetPolicy::Manual {
let db_path = config.logging.database_path.clone();
let provider_name = provider.name.clone();
let limit_usd = budget.limit_usd;
let spent_usd = row.0;
let now_epoch = chrono::Utc::now().timestamp();
tokio::task::spawn_blocking(move || -> Option<crate::metrics::forecast::Forecast> {
let conn = rusqlite::Connection::open_with_flags(
db_path,
rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
| rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
)
.ok()?;
let totals = crate::cost_reporting::query::fetch_trailing_spend(
&conn,
crate::cost_reporting::query::TrailingScope::Provider(&provider_name),
now_epoch,
)
.ok()?;
Some(crate::metrics::forecast::forecast_manual(
limit_usd,
spent_usd,
totals.cost_micro_usd as f64 / 1_000_000.0,
totals.history_days,
chrono::DateTime::from_timestamp(now_epoch, 0)?,
))
})
.await
.ok()
.flatten()
} else {
crate::webhooks::provider_hook::seed_projection(
policy,
budget.limit_usd,
row.0,
row.1,
)
};
alerts_for_seed.seed_from_recovered(
ScopeRef::Provider {
name: provider.name.clone(),
},
row.0,
budget.limit_usd,
warn_pct,
row.1,
forecast.as_ref(),
);
}
                    }
                }
                // Post-persist evaluation funnel: the closure spawns the async
                // evaluation (Req 1.10 — nothing synchronous on the response
                // path; the spawn_blocking tail is already off-path).
                {
                    let alerts = provider_budget_alerts.clone();
                    let hook_config = config_arc.clone();
                    metrics.set_provider_spend_hook(Arc::new(move |provider, spent, anchor| {
                        let alerts = alerts.clone();
                        let config = hook_config.clone();
                        let provider = provider.to_string();
                        match tokio::runtime::Handle::try_current() {
                            Ok(handle) => {
                                handle.spawn(async move {
                                    alerts
                                        .evaluate_provider(&config, &provider, spent, anchor)
                                        .await;
                                });
                            }
                            Err(_) => {
                                tracing::warn!(
                                    provider = %provider,
                                    "no tokio runtime; provider budget alert evaluation skipped"
                                );
                            }
                        }
                    }));
                }
            } else {
                // Dormancy (Req 3.3): evaluation funnel stays unset — no
                // evaluation, no ledger writes, beyond the schema init above.
                tracing::info!("budget-alert webhooks dormant: no endpoints configured");
            }
        }

        // --- Virtual key manager construction (Req 2.1, 11.1-11.5) ---
        // Backed by the SQLite key store at `virtual_keys.database_path`. Built
        // unconditionally; enforcement is gated per-request by the configured
        // mode (default `disabled`). A store-open failure aborts startup.
        let virtual_key_manager = {
            let db_path = config.virtual_keys.database_path.clone();
            let manager = VirtualKeyManager::new(std::path::Path::new(&db_path))
                .map_err(|e| GatewayError::Database(e.to_string()))?;
            Arc::new(manager)
        };
    // Priority-classes Task 4: the admission gate resolves the authenticated
    // key's priority class through the shared manager (read-only).
    router.set_virtual_key_manager(virtual_key_manager.clone());
    // --- Durable admission + settlement wiring (spec
    // virtual-keys-enterprise-readiness, task 6) ---
// One `DurableKeyPolicyAdmission` over the manager's `keys.db` store,
// with a price-aware envelope: the envelope prices the bounded-route
// reservation from the model groups' configured per-million rates
// (highest eligible input+output price in the group), so a budgeted key
// reserves a real worst-case USD envelope instead of the zero-priced
// token-only default. Tokens always reserve at the full envelope
// (`(input + max output) × max billable attempts`); USD reserves only
// when the group exposes finite prices — a price-less group keeps the
// token envelope and documents the limitation (no hard USD claim is
// possible there; the store still enforces the token budget and TPM).
let virtual_key_admission: std::sync::Arc<dyn crate::virtual_keys::KeyPolicyAdmission> = {
let store = Arc::clone(virtual_key_manager.store_for_priority());
let config_for_prices = config_arc.clone();
let envelope = std::sync::Arc::new(
move |bounds: &crate::virtual_keys::AdmissionBounds,
      resolved_group: &str|
      -> Result<(f64, u64), crate::virtual_keys::PolicyError> {
let tokens = bounds
.estimated_input_tokens
.saturating_add(bounds.max_output_tokens)
.saturating_mul(bounds.max_billable_attempts.max(1) as u64);
// Price the envelope from the RESOLVED group's members only
// (review finding 2): the admission already pinned the group the
// request will dispatch into, so a cheaper group must not be
// over-reserved because an unrelated expensive group exists. An
// unknown/unresolvable group name falls back to the worst case
// across every configured group (conservative, never under-reserves).
let config = config_for_prices.clone();
let cfg = config.try_read().map_err(|error| {
crate::virtual_keys::PolicyError::StoreUnavailable(format!(
"price table unavailable: {error}"
))
})?;
let groups_to_price: Vec<&crate::config::ModelGroup> =
match cfg.model_groups.iter().find(|group| group.name == resolved_group) {
Some(group) => vec![group],
None => cfg.model_groups.iter().collect(),
};
            let mut worst_input = 0.0f64;
            let mut worst_output = 0.0f64;
            let mut any_price = false;
            for group in groups_to_price {
                for model in &group.models {
                    if model.cost_per_million_input_tokens > 0.0
                        || model.cost_per_million_output_tokens > 0.0
                    {
                        any_price = true;
                        worst_input = worst_input.max(model.cost_per_million_input_tokens);
                        worst_output = worst_output.max(model.cost_per_million_output_tokens);
                    }
                }
            }
            if !any_price {
                // No usable prices in the priced groups: no defensible USD
                // envelope exists. Tokens still reserve at the full envelope
                // (token budgets and TPM stay enforced) and the store keeps
                // `reserved_usd = 0` so USD budgets fall back to
                // settled-spend-only checks — the admission never dispatches
                // with an under-reserved USD claim it cannot price (Wave 2
                // finding 2 is enforced at settlement: an unresolvable price
                // closes the permit as an explicit unknown liability, never
                // a zero charge).
                return Ok((0.0, tokens));
            }
let per_attempt = crate::virtual_keys::compute_cost(
bounds.estimated_input_tokens,
bounds.max_output_tokens,
worst_input,
worst_output,
);
let attempts = f64::from(bounds.max_billable_attempts.max(1));
Ok((
crate::virtual_keys::budget::round_six(per_attempt * attempts),
tokens,
))
},
);
std::sync::Arc::new(crate::virtual_keys::budget::DurableKeyPolicyAdmission::with_envelope(
store,
crate::virtual_keys::store::DEFAULT_RESERVATION_LEASE_SECS,
envelope,
))
};
    // Settlement sink: every normalized `BillableUsage` the router emits
    // (one per billable upstream attempt / cache outcome, keyed traffic
    // only) joins its stashed permit and settles through the admission
    // handle. Nil permit ids mean the request was never admitted through
    // the handler seam (e.g. accounting-only paths) — ignore them; the
    // emit-once guard upstream guarantees each permit settles once per
    // attempt, and `settle_reservation`'s unique event id is the durable
    // idempotency backstop. The permit is rehydrated from the durable
    // reservation row (the event only carries the join key), keeping the
    // settlement against the exact policy/window the admission pinned.
    // SQLite I/O stays on the blocking pool; without a Tokio runtime
    // (bare router tests) the settlement runs inline synchronously.
{
let admission_for_sink = virtual_key_admission.clone();
let store_for_sink = Arc::clone(virtual_key_manager.store_for_priority());
let manager_for_sink = virtual_key_manager.clone();
let alerts_for_sink = provider_budget_alerts.clone();
let config_for_sink = config_arc.clone();
router.set_billable_usage_sink(std::sync::Arc::new(
move |event: crate::virtual_keys::BillableUsage| {
if event.permit_id.is_nil() {
return;
}
let admission = admission_for_sink.clone();
let store = store_for_sink.clone();
let settle_inline = |event: crate::virtual_keys::BillableUsage| {
let permit = match load_settlement_permit(&store, event.permit_id) {
Ok(Some(permit)) => permit,
Ok(None) => {
tracing::warn!(
permit_id = %event.permit_id,
"billable usage arrived for a missing reservation row; skipping settlement"
);
return;
}
Err(error) => {
tracing::warn!(
permit_id = %event.permit_id,
error = %error,
"billable usage settlement could not read the reservation row; the sweeper retains the liability"
);
return;
}
};
if let Err(error) = store.settle_reservation(&permit, &event) {
tracing::warn!(
permit_id = %event.permit_id,
error = %error,
"billable usage settlement failed; the reservation stays outstanding until the sweeper recovers it"
);
}
};
match tokio::runtime::Handle::try_current() {
Ok(handle) => {
let manager_for_task = manager_for_sink.clone();
let alerts_for_task = alerts_for_sink.clone();
let config_for_task = config_for_sink.clone();
handle.spawn(async move {
let permit_id = event.permit_id;
let store_for_load = store.clone();
let loaded = tokio::task::spawn_blocking(move || {
load_settlement_permit(&store_for_load, permit_id)
})
.await;
let permit = match loaded {
Ok(Ok(Some(permit))) => permit,
Ok(Ok(None)) => {
tracing::warn!(
permit_id = %event.permit_id,
"billable usage arrived for a missing reservation row; skipping settlement"
);
return;
}
Ok(Err(error)) => {
tracing::warn!(
permit_id = %event.permit_id,
error = %error,
"billable usage settlement could not read the reservation row; the sweeper retains the liability"
);
return;
}
Err(join_error) => {
tracing::warn!(
permit_id = %event.permit_id,
error = %join_error,
"billable usage settlement blocking task join failed; the sweeper retains the liability"
);
return;
}
};
let key_id = event.key_id.clone();
if let Err(error) = admission.settle(permit, event).await {
tracing::warn!(
error = %error,
"billable usage settlement failed; the reservation stays outstanding until the sweeper recovers it"
);
return;
}
// Budget-alert evaluation rides the same off-path spawn as the
// pre-task-6 record_usage site: after the durable counters
// commit, resolve the key's budget facts and hand them to the
// alert hook (dormancy gating inside the hook).
manager_for_task
.evaluate_budget_alerts_after_usage(&alerts_for_task, &config_for_task, &key_id)
.await;
});
}
Err(_) => settle_inline(event),
}
},
));
}
// Usage-anomaly-alerts emission state (Task 6): built once on the
// same config / logger / ledger / notifier Arcs AppState holds,
// plus the virtual-key name resolver (key id → display name,
// never the `vk_` secret). No timers start here — the hourly loop
// lives in `start_with_shutdown` (the deprecation-scanner
// discipline).
let key_store = virtual_key_manager.store_for_priority().clone();
let key_name_resolver: crate::usage_anomaly_alerts::emission::KeyNameResolver =
    Arc::new(move |key_id: &str| {
        key_store
            .get_key_by_id(key_id)
            .ok()
            .flatten()
            .and_then(|stored| stored.name)
    });
let usage_anomaly_alert_state = Arc::new(
crate::usage_anomaly_alerts::emission::UsageAnomalyAlertState::new(
config_arc.clone(),
logger_arc.clone(),
key_name_resolver,
webhook_ledger.clone(),
webhook_notifier.clone(),
),
);
// Update-system checker + state (update-system, task 4): built
// once here; the daily loop is spawned in
// start_with_shutdown only when `updates.enabled`.
let update_state = Arc::new(tokio::sync::RwLock::new(
crate::updates::check::UpdateState::new(),
));
let update_checker = Arc::new(crate::updates::check::UpdateChecker::new(
update_state.clone(),
));

        // --- VK alert restart seeding (budget-alerts-unified-webhooks, Task 6) ---
        // Mirrors the provider seeding above (design "Component 1", D11; Reqs
        // 1.2, 4.6): when the webhook subsystem is active, seed each VK
        // scope's fired-state from the keys.db durable spend vs limit under
        // the key's current window anchor, so an already-warned/exhausted key
        // never re-announces after a restart. Fixed warn 80 (design D9).
        // Spawned off the critical startup path; a read failure is logged and
        // skipped (non-fatal — seeding is best-effort re-derivation).
        //
        // The spawn is detached, so a first accrual may evaluate before the
        // seed lands — safe by the seed's MONOTONIC merge (AlertState::
        // seed_from_recovered ORs into a live same-anchor entry and never
        // clears flags, and spend within one window anchor never decreases,
        // so a live entry's flags are always at least as advanced as the
        // seed's). Chosen over blocking-startup seeding per the minimal-fix
        // rule.
        if !config.webhooks.endpoints.is_empty() {
            let alerts_for_seed = provider_budget_alerts.alert_state().clone();
            let manager_for_seed = virtual_key_manager.clone();
let logs_db_path = config.logging.database_path.clone();
            tokio::spawn(async move {
match manager_for_seed.all_key_budget_states().await {
Ok(states) => {
for state in states {
let Some(limit) = state.budget_limit_usd else {
continue;
};
// budget-carryover (Req 4.3): seed fired state against the
// effective limit (base + credit) for carryover keys so a
// restart never re-announces a threshold that already fired
// against the effective budget; flag-off keys keep the base
// limit (pre-feature seeding).
let limit = if state.budget_carryover {
crate::virtual_keys::budget::effective_limit(
limit,
state.carryover_credit,
)
} else {
limit
};
let anchor = state.window_start.map(|ws| ws.timestamp()).unwrap_or(0);
// Spend-pace-forecasting Component 4: same
// conservatively-derived window-pace seed as the
// provider path. Lifetime keys have no window pace:
// seed from the durable trailing aggregate attributed
// to the key (spawn_blocking ledger read; failure
// downgrades to None — conservative-safe, Req 3.7).
let policy = match state.budget_window {
Some(crate::virtual_keys::models::BudgetWindow::Daily) => {
crate::config::BudgetResetPolicy::Daily
}
Some(crate::virtual_keys::models::BudgetWindow::Weekly) => {
crate::config::BudgetResetPolicy::Weekly
}
Some(crate::virtual_keys::models::BudgetWindow::Monthly) => {
crate::config::BudgetResetPolicy::Monthly
}
None => crate::config::BudgetResetPolicy::Manual,
};
let forecast = if policy == crate::config::BudgetResetPolicy::Manual {
let db_path = logs_db_path.clone();
let key_id = state.key_id.clone();
let limit_usd = limit;
let spent_usd = state.current_spend_usd;
let now_epoch = chrono::Utc::now().timestamp();
tokio::task::spawn_blocking(move || -> Option<crate::metrics::forecast::Forecast> {
let conn = rusqlite::Connection::open_with_flags(
db_path,
rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY
| rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
)
.ok()?;
let totals = crate::cost_reporting::query::fetch_trailing_spend(
&conn,
crate::cost_reporting::query::TrailingScope::Key(&key_id),
now_epoch,
)
.ok()?;
Some(crate::metrics::forecast::forecast_manual(
limit_usd,
spent_usd,
totals.cost_micro_usd as f64 / 1_000_000.0,
totals.history_days,
chrono::DateTime::from_timestamp(now_epoch, 0)?,
))
})
.await
.ok()
.flatten()
} else {
crate::webhooks::provider_hook::seed_projection(
policy,
limit,
state.current_spend_usd,
anchor,
)
};
                    alerts_for_seed.seed_from_recovered(
                        ScopeRef::VirtualKey {
                            key_id: state.key_id.clone(),
                            name: state.name.clone().unwrap_or_default(),
                        },
                        state.current_spend_usd,
                        limit,
                        80,
                        anchor,
                        forecast.as_ref(),
                    );
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            "virtual-key alert restart seeding skipped: key store read failed"
                        );
                    }
                }
            });
        }

        // --- Guardrail engine construction (Req 1.8, 8.5) ---
        // Built only when a `guardrails` section is present. Provider
        // instantiation (registry) and pipeline compilation happen here; a
        // build error (e.g. an invalid regex that slipped past validation)
        // fails startup, consistent with other component construction.
        let guardrail_engine = match &config.guardrails {
            Some(guardrails) => {
                let http_client = reqwest::Client::new();
                let engine = crate::guardrail::build_engine(
                    guardrails,
                    &http_client,
                    cache.as_deref(),
                    Some(metrics.clone()),
                    &config.security.outbound_fetch,
                )
                .map_err(|e| {
                    GatewayError::Configuration(format!("Failed to build guardrail engine: {e}"))
                })?;
                Some(Arc::new(engine))
            }
            None => None,
        };

        let structured_output_engine = StructuredOutputEngine::from_config_with_metrics(
            &config,
            metrics.structured_output_metrics(),
        )
        .map(Arc::new);

        let loop_detector = Arc::new(crate::loop_detection::middleware::LoopDetectorState::new(
            config_arc.clone(),
            config.loop_detection.clone(),
        ));
        loop_detector.spawn_eviction(&config.loop_detection);

        // OTLP trace exporter (opentelemetry-trace-export spec): built
        // dormant next to the shared metrics counters; the initial
        // `apply_config` below enables it when the config says so.
        let telemetry_exporter = TelemetryExporter::new(metrics.otlp_telemetry_metrics());
        let telemetry_snapshot = Arc::new(telemetry_seam::TelemetrySnapshot::new());

        // --- Admin identity manager (admin-sso-rbac-mfa, task 7) ---
        // Backed by the admin-auth SQLite store at `admin.auth.store_path`
        // (default `./admin-auth.db`), plus the OIDC client when SSO is enabled.
        // Construction policy (m21):
        // * SSO enabled → the configured store is REQUIRED: an open or
        // invalid-OIDC failure aborts startup (fail closed — the admin surface
        // must never come up without its identity store). A startup warning
        // also fires when SSO is enabled without `allow_basic_fallback`
        // (Req 4.3): no credential fallback exists if the IdP is unavailable.
        // * SSO disabled → the configured store is opened only when the file
        // already exists (local users present). Otherwise the manager runs on
        // an ephemeral in-memory store: Basic-only deployments start clean
        // with no `admin-auth.db` side effect, and the (unreachable-by-default)
        // identity routes still behave instead of crashing. Only the local
        // `config` value is redirected — the live `config_arc` above keeps the
        // configured path, so nothing user-visible changes.
        let sso_enabled = config.admin.auth.oidc.enabled;
        if sso_enabled && !config.admin.auth.oidc.allow_basic_fallback {
        tracing::warn!(
        "SSO is enabled without allow_basic_fallback: no Basic-auth fallback exists — an IdP outage locks out the admin panel until it recovers (Req 4.3)"
        );
        }
        let configured_store_path = config
        .admin
        .auth
        .store_path
        .clone()
        .unwrap_or_else(|| "./admin-auth.db".to_string());
        if !sso_enabled && !std::path::Path::new(&configured_store_path).exists() {
        tracing::info!(
        "SSO disabled and no admin-auth store at {configured_store_path}: using an ephemeral in-memory identity store (Basic-only mode)"
        );
        config.admin.auth.store_path = Some(":memory:".to_string());
        }
        let admin_path = config.admin.path.clone();
        let admin_auth = Arc::new(
        crate::admin_auth::middleware::AdminAuthManager::from_config(&config, &admin_path)
        .map_err(|error| {
        GatewayError::Configuration(format!(
        "Failed to initialize admin auth manager: {error}"
        ))
        })?,
        );

        let state = AppState {
            config: config_arc,
            config_path: Arc::new(
                config_path.unwrap_or_else(|| std::path::PathBuf::from("./config.yaml")),
            ),
            config_generation: Arc::new(AtomicU64::new(1)),
        router: Arc::new(router),
        logger: logger_arc,
            assistants_store: Arc::new(assistants_store),
            cache,
            exact_cache: Arc::new(ExactCache::new(&config.exact_cache)),
            metrics,
            shutting_down: Arc::new(AtomicBool::new(false)),
            oauth_manager,
            oauth_usage_tracker,
 copilot_manager,
 copilot_usage_tracker,
            copilot_catalog,
            free_tier_registry,
            free_tier_catalogs: Arc::new(std::sync::RwLock::new(free_tier_catalogs)),
 gemini_catalog: Arc::new(RwLock::new(gemini_catalog)),
    gemini_catalog_task,
    codex_models_discovery: Arc::new(crate::codex::models_discovery::ModelsDiscovery::new()),
    virtual_key_manager,
    virtual_key_admission,
            active_runs: Arc::new(DashMap::new()),
            guardrail_engine: Arc::new(RwLock::new(guardrail_engine)),
            guardrail_reload_error: Arc::new(RwLock::new(None)),
            memory_reload_error: Arc::new(RwLock::new(None)),
            structured_output_engine: Arc::new(RwLock::new(structured_output_engine)),
            memory_system,
            prompt_library,
            loop_detector,
            compression_events,
            memory_events,
            active_requests: Arc::new(crate::active_requests::ActiveRequestRegistry::new()),
            onnx_assets: Arc::new(
                crate::compression::assets::OnnxAssetManager::with_outbound_config(
                    config.security.outbound_fetch.clone(),
                )
                .map_err(|error| {
                    GatewayError::Configuration(format!(
                        "Failed to initialize ONNX asset manager: {error}"
                    ))
                })?,
            ),
            tool_compression_state: Arc::new(crate::tool_compression::ToolCompressionState::new(
                &config.tool_compression,
            )),
            responses_store: Arc::new(responses_store),
            runtime_limits: Arc::new(crate::runtime_limits::RuntimeLimits::from_config(&config)),
 webhook_ledger,
 provider_budget_alerts,
        deprecation_state,
            deprecation_scanner,
            performance_alert_state,
            usage_anomaly_alert_state,
        update_state,
        update_checker,
            webhook_notifier,
        telemetry_exporter: telemetry_exporter.clone(),
        telemetry_snapshot: telemetry_snapshot.clone(),
        // streaming-resume Task 6 (design Component 5): build the journal
        // from `streaming.resume` so startup honors the configured bounds
        // (enabled flag, TTL, per-stream byte cap). An absent `streaming`
        // section falls back to `ResumeBounds::default()`.
        stream_journal: Arc::new(StreamJournal::new(resume_bounds_from_config(
            config.streaming.as_ref(),
        ))),
        config_history: config_history.clone(),
        config_history_degraded,
 admin_throttle: Arc::new(crate::admin::AdminThrottleState::default()),
 admin_auth,
 admin_index_cache: Arc::new(crate::admin::AdminIndexCache::default()),
};
// streaming-resume Task 11 (Req 9): attach the metrics hook so journal
// open/record/replay/evict/reap advance the stream_resume_* counters
// and the live-entries gauge (default no-op until wired here).
state.stream_journal.set_metrics(state.metrics.clone());
let _ = memory_dispatch_cell.set(memory_dispatch::InternalDispatchContext::from_state(&state));

        // Initial telemetry apply (Req 9 startup state): the config
        // values are cloned out (no lock is held across the await) and
        // the exporter + hot-path snapshot are configured together.
        {
            let (telemetry, logging) = {
                let cfg = state.config.read().await;
                (cfg.opentelemetry.clone(), cfg.logging.clone())
            };
            telemetry_snapshot.apply(&telemetry, &logging);
            telemetry_exporter.apply_config(&telemetry).await;
        }

        tracing::info!(
            configured_request_timeout_seconds = config.server.request_timeout_seconds,
            effective_request_timeout_seconds = state.runtime_limits.request_timeout_seconds(),
            max_request_size_bytes = state.runtime_limits.max_request_size_bytes(),
            "Per-request limits published; the effective deadline is the larger of \
             server.request_timeout_seconds and the longest provider total_timeout_seconds plus grace"
        );

        // Restart parking (budget-alerts-unified-webhooks, design Error
        // Handling 5): mark restart-interrupted retry chains parked so
        // the panel shows them as failed deliveries — never silently
        // resumed, never silently dropped. Runs only when the
        // subsystem is active; non-fatal on error (a warn is logged
        // and the rows stay as they are until the next restart).
    if !state.config.read().await.webhooks.endpoints.is_empty() {
        let ledger = state.webhook_ledger.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(error) = ledger.park_unfinished_chains() {
                tracing::warn!(error = %error, "webhooks ledger: startup park failed");
            }
        })
        .await
        .ok();
    }

 // Startup config-history reconcile (config-change-safety-net,
// Task 3): compare the on-disk config file's sha256 with the last
// applied hash; when they differ (or no snapshot exists yet)
// capture a startup snapshot of the on-disk bytes, then record
// the applied hash — `GatewayServer::new` IS the startup apply
// point. Skipped when history is disabled (max_snapshots = 0), when
// the store is DEGRADED (in-memory fallback — capturing into a
// store that vanishes on restart would be an availability lie), or
// the on-disk file cannot be read; every store error is
// log-and-continue (the safety net never blocks the boot).
{
 let max_snapshots = state.config.read().await.config_history.max_snapshots;
 if max_snapshots > 0 && !state.config_history_degraded {
 let config_history = state.config_history.clone();
 let config_file_path = state.config_path.as_ref().clone();
 let config_file_path_str = config_file_path.display().to_string();
 let live_config = state.config.read().await.clone();
            let reconcile = tokio::task::spawn_blocking(move || {
                let pre_bytes = match std::fs::read(&config_file_path) {
                    Ok(bytes) => bytes,
                    Err(error) => {
                        tracing::warn!(
                            path = %config_file_path.display(),
                            error = %error,
                            "config history: startup reconcile skipped (config file unreadable)"
                        );
                        return;
                    }
                };
                let hash = {
                    use sha2::Digest;
                    let mut hasher = sha2::Sha256::new();
                    hasher.update(&pre_bytes);
                    hasher.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>()
                };
                match config_history.latest_applied_hash() {
                    Ok(Some(applied)) if applied == hash => {}
                    Ok(_) => {
                        if let Ok(parsed) = serde_yaml::from_slice::<crate::config::Config>(&pre_bytes)
                        {
                            let summary = crate::config_history::diff::diff_configs(
                                &crate::config_history::diff::redact_form(&parsed),
                                &crate::config_history::diff::redact_form(&live_config),
                            );
 if let Err(error) = config_history.capture(
 &pre_bytes,
 crate::config_history::SnapshotSource::Startup,
 summary,
 None,
 max_snapshots,
 &config_file_path_str,
 ) {
                                tracing::warn!(
                                    error = %error,
                                    "config history: startup snapshot capture failed"
                                );
                            }
                        }
                    }
                    Err(error) => {
                        tracing::warn!(
                            error = %error,
                            "config history: startup reconcile failed (applied hash unreadable)"
                        );
                    }
                }
                if let Err(error) = config_history.record_applied_hash(&hash) {
                    tracing::warn!(
                        error = %error,
                        "config history: recording applied hash failed"
                    );
                }
            })
            .await;
            if let Err(error) = reconcile {
                tracing::warn!(error = %error, "config history: startup reconcile task failed");
            }
        }
    }

// --- Reservation sweeper (spec virtual-keys-enterprise-readiness,
// task 6): every 60 s recover lease-expired reservations through
// `KeyStore::recover_expired_reservations`. Known usage settles
// exactly once (its event row already committed), unobserved usage
// becomes an explicit Unknown liability so an abandoned reservation
// never permanently blocks the key. The loop itself is spawned in
// `start_with_shutdown` (shutdown-aware, review finding 6) — never
// here — so `GatewayServer::new` stays test-safe (no timers firing in
// oneshot tests), matching the sticky-sweeper / journal-reaper idiom.

    Ok(Self { state })
}

    /// Build the Axum router with all middleware layers.
    pub fn build_router(&self) -> Router {
        let config = self.state.config.try_read().expect("config lock poisoned");

        // --- CORS layer (Req 43.1-43.7) ---
        let cors = self.build_cors_layer(&config);

        // --- Tracing layer (Req 17.5, 20.4) ---
        let trace_layer = TraceLayer::new_for_http();

        drop(config); // release read lock before moving state

        // --- OpenAI API routes (Req 2.1-2.12) ---
        use handlers::*;

 let api_routes = Router::new()
 // Chat completions — streaming & non-streaming (Req 2.1)
 .route("/v1/chat/completions", post(chat_completions))
 // Chat stream resume — reconnect replay (streaming-resume Task 7,
 // design Component 4, Req 5): mounted inside the same virtual-key
 // auth layer as POST /v1/chat/completions (owner scoping, Req 9.4).
 .route(
 "/v1/chat/completions/{id}/events",
 get(resume_chat_events),
 )
            // Legacy completions (Req 2.2)
            .route("/v1/completions", post(completions))
            // Embeddings (Req 2.3)
            .route("/v1/embeddings", post(embeddings))
            // Images (Req 2.4)
            .route("/v1/images/generations", post(image_generations))
            // Audio (Req 2.5)
            .route("/v1/audio/transcriptions", post(audio_transcriptions))
            .route("/v1/audio/translations", post(audio_translations))
            // Decisions front door (decisions-api spec, Req 1.1/1.2): typed
            // System One decision requests; `/v1/systemone` is the alias route
            // served by the same handler.
            .route("/v1/decisions", post(decisions::create_decision))
            .route("/v1/systemone", post(decisions::create_decision))
            // Models (Req 2.6, 2.12). Catch-all `{*model_id}` so
            // slash-containing ids (NVIDIA NIM `meta/llama-3.1-70b-instruct`)
            // retrieve correctly; no other `/v1/models/...` subroutes exist.
            .route("/v1/models", get(list_models))
            .route("/v1/models/{*model_id}", get(get_model))
            // Assistants (Req 2.7)
            .route(
                "/v1/assistants",
                post(create_assistant).get(list_assistants),
            )
            .route(
                "/v1/assistants/{assistant_id}",
                get(get_assistant)
                    .post(modify_assistant)
                    .delete(delete_assistant),
            )
            // Threads (Req 2.8)
            .route("/v1/threads", post(create_thread).get(list_threads))
            .route(
                "/v1/threads/{thread_id}",
                get(get_thread).post(modify_thread).delete(delete_thread),
            )
            // Messages on threads
            .route(
                "/v1/threads/{thread_id}/messages",
                post(create_message).get(list_messages),
            )
            .route(
                "/v1/threads/{thread_id}/messages/{message_id}",
                get(get_message).post(modify_message).delete(delete_message),
            )
            // Runs (Req 2.9)
            .route(
                "/v1/threads/{thread_id}/runs",
                post(create_run).get(list_runs),
            )
            .route("/v1/threads/{thread_id}/runs/{run_id}", get(get_run))
            .route(
                "/v1/threads/{thread_id}/runs/{run_id}/steps",
                get(list_run_steps),
            )
            .route(
                "/v1/threads/{thread_id}/runs/{run_id}/cancel",
                post(cancel_run),
            )
            // Files (Req 2.10)
            .route("/v1/files", post(upload_file).get(list_files))
            .route("/v1/files/{file_id}", get(get_file).delete(delete_file))
            .route("/v1/files/{file_id}/content", get(get_file_content))
            // Fine-tuning (Req 2.11)
            .route(
                "/v1/fine_tuning/jobs",
                post(create_fine_tuning_job).get(list_fine_tuning_jobs),
            )
            .route(
                "/v1/fine_tuning/jobs/{fine_tuning_id}",
                get(get_fine_tuning_job),
            )
            .route(
                "/v1/fine_tuning/jobs/{fine_tuning_id}/cancel",
                post(cancel_fine_tuning_job),
            )
            .route(
                "/v1/fine_tuning/jobs/{fine_tuning_id}/events",
                get(list_fine_tuning_events),
            )
// Responses API (Req: responses-api-front-door)
.route("/v1/responses", post(responses_create).get(responses_list))
.route(
"/v1/responses/{response_id}",
get(responses_get).delete(responses_delete),
)
.route(
"/v1/responses/{response_id}/input_items",
get(responses_input_items),
)
// Anthropic Messages front door (Req: anthropic-messages-front-door).
// Path-only matching: query strings like `?beta=true` still hit
// the route (axum default); `anthropic-version` handling lives in
// the handler. `/v1/messages/count_tokens` must be registered
// BEFORE `/v1/messages` so it is not shadowed.
.route("/v1/messages/count_tokens", post(anthropic_count_tokens))
.route("/v1/messages", post(anthropic_create))
// Anthropic message stream resume — reconnect replay (streaming-resume
// Task 10, design Component 4, Req 6): mounted inside the same
// virtual-key auth layer as POST /v1/messages (owner scoping, Req 9.4).
.route(
"/v1/messages/{msg_id}/events",
get(resume_anthropic_events),
)
// Gemini front door (Req: gemini-native-front-door). One param route:
// matchit normalizes `{model}` and `{model_action}` to the same segment,
// so GET (single model get) and POST (action: `model:generateContent`,
// split on the LAST ':' in the 9b handler) share one registration and
// neither can shadow the other. Path-only matching: `?alt=sse` and
// `?key=...` still hit the route; `alt` is parsed by the handler, `key`
// is structurally never a credential (Req 9.3). The listing route
// (`GET /v1beta/models`) is a distinct static path and unaffected.
.route(
"/v1beta/models/{model_action}",
get(gemini_get_model).post(gemini_generate_content),
)
.route("/v1beta/models", get(gemini_list_models));

        let api_routes =
            api_routes.layer(crate::loop_detection::middleware::LoopDetectorLayer::new(
                self.state.loop_detector.clone(),
            ));

        // --- Tool definition compression (Req 9.1-9.8) ---
        // Positioned after guardrails/loop-detection (outer) but before provider
        // dispatch (inner handler). When disabled, this is a zero-cost passthrough.
        let api_routes = api_routes.layer(crate::tool_compression::ToolCompressionLayer::new(
            self.state.config.clone(),
            self.state.tool_compression_state.clone(),
            self.state.metrics.clone(),
            self.state.compression_events.clone(),
        ));

        // --- Virtual key authentication + enforcement (Req 2.1, 2.4, 5.5, 6.4,
        // 11.1-11.5) --- Layer runs BEFORE the routing handlers above. In
        // `disabled` mode it is a no-op passthrough; in `optional`/`required`
        // it authenticates `vk_` bearer tokens, enforces model access, budget,
        // and rate limits, and records usage after the response.
        let api_routes = api_routes.layer(axum::middleware::from_fn_with_state(
            self.state.clone(),
            crate::virtual_keys::auth::virtual_key_auth_middleware,
        ));

        // --- Admin panel (Req 13.1-13.18) ---
        let (
            admin_enabled,
            admin_path,
            dashboard_enabled,
            dashboard_path,
            prometheus_cfg,
            admin_security_mode,
        ) = {
            let cfg = self.state.config.try_read().expect("config lock");
            // Spec black-october-security-hardening, Req 1.9: resolve the admin
            // security mode once at mount time (inside the existing read) and
            // always log it. The middleware re-resolves per request so
            // hot-reload changes apply without restart; this startup log
            // reflects the mode at mount time.
            (
                cfg.admin.enabled,
                cfg.admin.path.clone(),
                cfg.dashboard.enabled,
                cfg.dashboard.path.clone(),
                cfg.prometheus.clone(),
                crate::admin::auth_policy::resolve_admin_security_mode(&cfg),
            )
        };
        tracing::info!(
            admin_enabled,
            admin_path = %admin_path,
            admin_security_mode = admin_security_mode.wire_name(),
            dashboard_enabled,
            dashboard_path = %dashboard_path,
            prometheus_enabled = prometheus_cfg.as_ref().is_some_and(|cfg| cfg.enabled),
            "Gateway route mount configuration resolved"
        );

        // NOTE: `/health` is deliberately NOT mounted here. It is merged after
        // the global layer stack below so liveness probes bypass the body-limit
        // and request-timeout middleware entirely. See `health_routes`.
        let mut router = Router::new().merge(api_routes);

        if admin_enabled {
            tracing::info!(
                path = %admin_path,
                security_mode = admin_security_mode.wire_name(),
                "Mounting admin routes"
            );
            router = router.nest(&admin_path, admin::admin_routes(self.state.clone()));
            if let Some(message) = admin_auth_warning(admin_security_mode) {
                tracing::warn!("{}", message);
            }
        } else {
            tracing::warn!("Admin routes are disabled by configuration");
        }

        if dashboard_enabled {
            // Dashboard policy parity (Req 1.7, C5): the dashboard nest runs the
            // SAME `admin_auth_middleware` the admin panel uses, so it 401s
            // exactly when admin would in Authenticated mode and passes through
            // in the open modes. The `/dashboard/` trailing-slash redirect is
            // wrapped in the same route_layer (a bare 301 leaked the dashboard's
            // existence and skipped the 401). The middleware re-resolves the mode
            // per request from the shared config, so hot-reload applies without a
            // remount.
            let canonical_dashboard_path = dashboard_path.trim_end_matches('/').to_string();
            if !canonical_dashboard_path.is_empty() && canonical_dashboard_path != "/" {
                let slash_dashboard_path = format!("{}/", canonical_dashboard_path);
                let redirect_target = canonical_dashboard_path.clone();
                tracing::info!(from = %slash_dashboard_path, to = %redirect_target, "Registering dashboard trailing-slash redirect");
                let redirect_router = Router::new()
                    .route(
                        &slash_dashboard_path,
                        get(move || {
                            let redirect_target = redirect_target.clone();
                            async move { Redirect::permanent(&redirect_target) }
                        }),
                    )
                    .route_layer(axum::middleware::from_fn_with_state(
                        self.state.clone(),
                        admin::admin_auth_middleware,
                    ));
                router = router.merge(redirect_router);
            }
            tracing::info!(path = %dashboard_path, "Mounting dashboard routes");
            let dashboard_nest = crate::dashboard::dashboard_routes(self.state.clone())
                .route_layer(axum::middleware::from_fn_with_state(
                    self.state.clone(),
                    admin::admin_auth_middleware,
                ));
            router = router.nest(&dashboard_path, dashboard_nest);
            // Dashboard shares the admin security posture (Req 1.7): mirror the
            // admin mount-time warning here.
            if let Some(message) = admin_auth_warning(admin_security_mode) {
                tracing::warn!("Dashboard shares this posture: {}", message);
            }
        } else {
            tracing::warn!("Dashboard routes are disabled by configuration");
        }

        // Prometheus metrics endpoint (Req 20.7-20.11) — conditional on config
        if let Some(prom) = prometheus_cfg {
            if prom.enabled {
                router = router.route(&prom.path, get(handlers::prometheus_metrics));
            }
        }

        let layered = router
            .fallback(|req: axum::extract::Request| async move {
                tracing::warn!(method = %req.method(), uri = %req.uri(), "No route matched");
                axum::response::Response::builder()
                    .status(404)
                    .header("Content-Type", "application/json")
                    .body(axum::body::Body::from(
                        serde_json::json!({"error":{"message":"Not found","type":"invalid_request_error"}}).to_string()
                    ))
                    .unwrap()
            })
            // --- Request size limit (Req 45.1-45.5) ---
            // Reads the body ceiling from the lock-free `RuntimeLimits` snapshot
            // so hot-reload changes apply without a restart and without taking
            // the write-preferring config lock on every request.
            .layer(axum::middleware::from_fn_with_state(
                self.state.clone(),
                crate::request_body_limit::request_body_limit_middleware,
            ))
            // --- Global request deadline ---
            // Outermost application layer so it also bounds the middleware below
            // it. Guarantees no request occupies gateway resources forever, which
            // previously left `server.request_timeout_seconds` unenforced.
            .layer(axum::middleware::from_fn_with_state(
                self.state.clone(),
                crate::runtime_limits::request_timeout_middleware,
            ))
            .layer(cors.clone())
            .layer(trace_layer.clone())
            .with_state(self.state.clone());

        // --- Liveness endpoints (Req 20.1-20.3) ---
        // Mounted outside the global stack: a liveness probe must stay
        // answerable even when the body-limit / timeout middleware or a config
        // writer is degraded, which is exactly when it is most needed. Only CORS
        // and tracing apply.
 let health_routes = Router::new()
 .route(
 "/health",
 get(|axum::extract::State(state): axum::extract::State<AppState>| async move {
 let credentials_undecryptable = state
 .config
 .read()
 .await
 .providers
 .iter()
 .filter(|provider| provider.has_undecryptable_api_key())
 .count() as u64;
 let response = handlers::health_check(axum::extract::State(state)).await;
 let status = if response.status() == axum::http::StatusCode::SERVICE_UNAVAILABLE {
 "shutting_down"
 } else {
 "ok"
 };
 (
 response.status(),
 [(axum::http::header::CONTENT_TYPE, "application/json")],
 serde_json::to_vec(&serde_json::json!({
 "status": status,
 "credentials": { "undecryptable": credentials_undecryptable }
 }))
 .unwrap_or_default(),
 )
 }),
 )
 .route("/ping", get(handlers::ping))
            // Claude Code liveness probe (anthropic-messages-front-door Req
            // 4.3): liveness-class only — no auth, no policy, no logging
            // side-effects. HEAD with an empty 200 body.
            .route(
                "/api/hello",
                axum::routing::head(|| async { axum::http::StatusCode::OK }),
            )
            .layer(cors)
            .layer(trace_layer)
            .with_state(self.state.clone());

        health_routes.merge(layered)
    }

    /// Validate TLS configuration on startup (Req 36.2-36.5).
    /// Returns the RustlsConfig if TLS is enabled, or None if disabled.
    async fn validate_tls(
        tls: &Option<crate::config::TlsConfig>,
    ) -> Result<Option<axum_server::tls_rustls::RustlsConfig>, GatewayError> {
        let tls_cfg = match tls {
            Some(t) if t.enabled => t,
            _ => return Ok(None), // Req 36.7: TLS disabled by default
        };

        // Req 36.4: cert/key files must exist
        let cert = std::path::Path::new(&tls_cfg.cert_path);
        let key = std::path::Path::new(&tls_cfg.key_path);

        if !cert.exists() {
            return Err(GatewayError::Configuration(format!(
                "TLS certificate file not found: {}",
                tls_cfg.cert_path
            )));
        }
        if !key.exists() {
            return Err(GatewayError::Configuration(format!(
                "TLS private key file not found: {}",
                tls_cfg.key_path
            )));
        }

        // Req 36.5: validate cert/key are parseable
        let rustls_config = axum_server::tls_rustls::RustlsConfig::from_pem_file(
            &tls_cfg.cert_path,
            &tls_cfg.key_path,
        )
        .await
        .map_err(|e| {
            GatewayError::Configuration(format!("Invalid TLS certificate or key: {}", e))
        })?;

        Ok(Some(rustls_config))
    }

    /// Start listening on the configured address.
    /// Returns a future that resolves when the server shuts down.
    ///
    /// Only the non-tray `main` startup path calls this; under the `tray`
    /// feature the tray manager owns the server lifecycle instead.
    #[cfg_attr(feature = "tray", allow(dead_code))]
    pub async fn start(self) -> Result<(), GatewayError> {
        self.start_with_shutdown(shutdown_signal()).await
    }

    pub async fn start_with_shutdown<F>(self, shutdown: F) -> Result<(), GatewayError>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let router = self.build_router();

    let (host, port, tls, cors, updates_enabled) = {
        let cfg = self.state.config.read().await;
        (
            cfg.server.host.clone(),
            cfg.server.port,
            cfg.tls.clone(),
            cfg.cors.clone(),
            cfg.updates.enabled,
        )
    };

        // CORS / LAN-exposure warning (black-october-security-hardening,
        // Req 4.3/4.4): non-loopback bind with CORS disabled, empty-default,
        // or wildcard origins.
        if let Some(message) = cors_lan_warning(&cors, &host) {
            tracing::warn!("{}", message);
        }

        // Validate TLS before binding (Req 36.2-36.5)
        let rustls_config = Self::validate_tls(&tls).await?;

        let addr = format!("{}:{}", host, port);

        let shutting_down = self.state.shutting_down.clone();
        let logger = self.state.logger.clone();
        let metrics = self.state.metrics.clone();

        // Sweep expired prompt-cache sticky entries every 60s (lazy
        // eviction already covers lookups; this bounds memory growth).
        let sticky_router = self.state.router.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(std::time::Duration::from_secs(60));
            loop {
                interval.tick().await;
                sticky_router.evict_expired_sticky_entries();
            }
        });

        // Stream-journal TTL reaper (streaming-resume Task 1): interval
        // of ttl/2 clamped to >= 1 s, re-read per tick so hot-reloaded
        // bounds change the cadence without a restart. Follows the same
        // background-task idiom as the sticky sweeper above.
        let stream_journal = self.state.stream_journal.clone();
        tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(reaper_interval(stream_journal.ttl()));
            loop {
                interval.tick().await;
                interval = tokio::time::interval(reaper_interval(stream_journal.ttl()));
                stream_journal.sweep();
            }
        });

 // Shared shutdown fan-out (model-deprecation-alerts, Task 7): one
 // bridge task owns the user shutdown future and signals every
 // consumer — the serve graceful-shutdown handlers below and the
 // deprecation-scanner background loop — through a watch channel
 // (the memory decay-scheduler pattern). A dropped sender (bridge
 // task aborted with the server) also wakes every receiver, so the
 // loop is shutdown-safe by construction.
 let (shutdown_signal_tx, shutdown_signal_rx) = tokio::sync::watch::channel(false);
 tokio::spawn(async move {
 shutdown.await;
 let _ = shutdown_signal_tx.send(true);
 });
let scanner_shutdown_rx = shutdown_signal_rx.clone();
let https_shutdown_rx = shutdown_signal_rx.clone();
let performance_alert_shutdown_rx = shutdown_signal_rx.clone();
let usage_anomaly_shutdown_rx = shutdown_signal_rx.clone();
let reservation_sweeper_shutdown_rx = shutdown_signal_rx.clone();
let log_retention_shutdown_rx = shutdown_signal_rx.clone();
let http_shutdown_rx = shutdown_signal_rx;
// Reservation sweeper loop (spec virtual-keys-enterprise-readiness,
// task 6 / review finding 6): recover lease-expired reservations
// every `VK_RESERVATION_SWEEPER_INTERVAL`. Shutdown-aware through the
// same fan-out as the loops below (and dropped-sender-safe, since
// `changed()` also resolves when the bridge task is aborted) — no
// detached spawn outliving the server.
{
let sweeper_store = Arc::clone(self.state.virtual_key_manager.store_for_priority());
tokio::spawn(async move {
let mut interval = tokio::time::interval(VK_RESERVATION_SWEEPER_INTERVAL);
interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
let mut shutdown_rx = reservation_sweeper_shutdown_rx;
loop {
tokio::select! {
_ = shutdown_rx.changed() => {
tracing::debug!("reservation sweeper stopped at shutdown");
break;
}
_ = interval.tick() => {
let store = sweeper_store.clone();
let recovered = tokio::task::spawn_blocking(move || {
store.recover_expired_reservations()
})
.await;
match recovered {
Ok(Ok(reservations)) if !reservations.is_empty() => {
for reservation in &reservations {
tracing::info!(
permit_id = %reservation.permit_id,
key_id = %reservation.key_id,
outcome = ?reservation.outcome,
"reservation sweeper recovered lease-expired reservation"
);
}
}
Ok(Ok(_)) => {}
Ok(Err(error)) => {
tracing::warn!(
error = %error,
"reservation sweeper: recovery pass failed; liabilities stay reserved"
);
}
Err(join_error) => {
tracing::warn!(
error = %join_error,
"reservation sweeper: recovery task join failed"
);
}
}
}
}
}
});
}
// Request-log retention loop (secrets-request-ledger-remediation,
// Req 9.1/9.2): first run ~30 s after startup, then every
// `logging.cleanup_schedule_hours` hours (minimum 1). The cadence and
// the retention_days-disabled short-circuit are re-read from the
// config RwLock each iteration, so hot-reloaded schedule changes apply
// without a restart. Shutdown-aware through the same watch fan-out.
{
    let retention_logger = Arc::clone(&self.state.logger);
    let retention_config = Arc::clone(&self.state.config);
    tokio::spawn(async move {
        let mut shutdown_rx = log_retention_shutdown_rx;
        tokio::select! {
            _ = shutdown_rx.changed() => {}
            _ = tokio::time::sleep(std::time::Duration::from_secs(30)) => {
                loop {
                    let (retention_days, cleanup_hours) = {
                        let config = retention_config.read().await;
                        (config.logging.retention_days, config.logging.cleanup_schedule_hours)
                    };
                    if retention_days != 0 {
                        let logger = Arc::clone(&retention_logger);
                        match tokio::task::spawn_blocking(move || logger.cleanup_old_logs()).await {
                            Ok(Ok(_)) => {}
                            Ok(Err(error)) => tracing::warn!(
                                %error,
                                "request log retention cleanup failed"
                            ),
                            Err(join_error) => tracing::warn!(
                                error = %join_error,
                                "request log retention cleanup task join failed"
                            ),
                        }
                    }
                    let interval = tokio::time::sleep(
                        std::time::Duration::from_secs(u64::from(cleanup_hours.max(1)) * 60 * 60),
                    );
                    tokio::select! {
                        _ = shutdown_rx.changed() => break,
                        _ = interval => {}
                    }
                }
            }
        }
        tracing::debug!("request log retention loop stopped at shutdown");
    });
}
// Model-deprecation scanner background loop (Req 1.1/1.1a):
// startup scan after 15 s, then every 24 h, stopping with the
// shutdown signal above.
self.state
    .deprecation_scanner
    .spawn_background(scanner_shutdown_rx);
// Performance-alerts emission loop (performance-alerts Task 5,
// design D7): first tick immediate (restart catch-up after the
// ledger dedup seed), then hourly; the `last_evaluated_day`
// short-circuit keeps repeated ticks of an already-evaluated
// day query-free. Stops with the same shutdown fan-out.
        self.state
            .performance_alert_state
            .spawn_background(performance_alert_shutdown_rx);
        // Usage-anomaly-alerts emission loop (usage-anomaly-alerts
        // Task 6, design D8): first tick immediate (restart
        // catch-up via the per-finding ledger dedup), then hourly;
        // the `last_evaluated_day` short-circuit keeps repeated
        // ticks of an already-evaluated day query-free. Stops with
        // the same shutdown fan-out.
        self.state
            .usage_anomaly_alert_state
            .spawn_background(usage_anomaly_shutdown_rx);

        // Update-system daily checker (update-system, task 4):
        // spawned only when `updates.enabled`; hot-reload start/stop
        // lives in apply_runtime_config_update.
        if updates_enabled {
            self.state.update_checker.ensure_running().await;
        }

        if let Some(rustls_config) = rustls_config {
            // Req 36.1: HTTPS only when TLS enabled
            let addr_parsed: std::net::SocketAddr = addr.parse().map_err(|e| {
                GatewayError::Configuration(format!("Invalid address {}: {}", addr, e))
            })?;

            tracing::info!("OBEY-API listening on {} (HTTPS)", addr);

 let handle = axum_server::Handle::new();
 let handle_clone = handle.clone();
 let mut https_shutdown_rx = https_shutdown_rx;

 tokio::spawn(async move {
 https_shutdown_rx.changed().await.ok();
 shutting_down.store(true, Ordering::Relaxed);
 handle_clone.graceful_shutdown(None);
 });

            axum_server::bind_rustls(addr_parsed, rustls_config)
                .handle(handle)
                .serve(router.into_make_service())
                .await
                .map_err(|e| GatewayError::Http(format!("Server error: {}", e)))?;
        } else {
            // Req 36.6: plain HTTP when TLS disabled
            let listener = tokio::net::TcpListener::bind(&addr).await.map_err(|e| {
                GatewayError::Configuration(format!("Failed to bind {}: {}", addr, e))
            })?;

            tracing::info!("OBEY-API listening on {} (HTTP)", addr);

 axum::serve(listener, router)
 .with_graceful_shutdown(async move {
 let mut http_shutdown_rx = http_shutdown_rx;
 // Resolves on the signal OR on sender drop (server aborted).
 http_shutdown_rx.changed().await.ok();
 shutting_down.store(true, Ordering::Relaxed);
 })
 .await
 .map_err(|e| GatewayError::Http(format!("Server error: {}", e)))?;
        }

        // Server has stopped — all in-flight requests are complete.
        // Flush metrics and close database connections (Req 18.3, 18.4).
        tracing::info!("In-flight requests drained, cleaning up resources…");
        // Final bounded flush of queued OTLP spans (Req 6.4); safe on
        // a dormant exporter.
        self.state.telemetry_exporter.shutdown_flush().await;
        metrics.flush();
        logger.flush();
        tracing::info!("Graceful shutdown complete");

        Ok(())
    }

    /// Reload configuration from disk (Req 26.1-26.7).
    #[allow(dead_code)]
    pub async fn reload_config(&self, new_config: Config) -> Result<(), GatewayError> {
        apply_runtime_config_update(&self.state, new_config)
            .await
            .map_err(|rejection| GatewayError::Configuration(rejection.to_string()))
    }

    // -- private helpers --

    fn build_cors_layer(&self, config: &Config) -> CorsLayer {
        if !config.cors.enabled {
            return CorsLayer::new();
        }

        // SECURITY (black-october-security-hardening, Req 4.1): empty
        // allowed_origins emits no CORS headers (same-origin default).
        if config.cors.allowed_origins.is_empty() {
            tracing::debug!(
                "CORS enabled but cors.allowed_origins is empty; no CORS headers will be emitted"
            );
            return CorsLayer::new();
        }

        let methods: Vec<Method> = config
            .cors
            .allowed_methods
            .iter()
            .filter_map(|m| m.parse().ok())
            .collect();

        let headers: Vec<axum::http::HeaderName> = config
            .cors
            .allowed_headers
            .iter()
            .filter_map(|h| h.parse().ok())
            .collect();

        if config.cors.allowed_origins.iter().any(|o| o == "*") {
            // Wildcard must map to AllowOrigin::any(); AllowOrigin::list
            // panics on `*` (tower-http 0.6).
            tracing::warn!("CORS wildcard origin configured - any website can call this gateway from a browser; review security implications");
            let layer = CorsLayer::new()
                .allow_origin(tower_http::cors::AllowOrigin::any())
                .allow_methods(methods)
                .allow_headers(headers);
            // S12 defense in depth: validation already rejects the
            // wildcard+credentials combo; never honor allow_credentials on a
            // wildcard origin at the layer level either.
            if config.cors.allow_credentials {
                tracing::warn!(
                "CORS wildcard origin with allow_credentials=true: credentials are NOT enabled at the CORS layer (defense in depth)"
            );
            }
            return layer;
        }

        let origins: Vec<HeaderValue> = config
            .cors
            .allowed_origins
            .iter()
            .filter_map(|o| o.parse().ok())
            .collect();

        let mut layer = CorsLayer::new()
            .allow_origin(origins)
            .allow_methods(methods)
            .allow_headers(headers);
        if config.cors.allow_credentials {
            layer = layer.allow_credentials(tower_http::cors::AllowCredentials::yes());
        }
        layer
    }
}

/// Startup admin-security logging (spec: black-october-security-hardening,
/// Req 1.5, 1.9). Always logs the resolved [`AdminSecurityMode`] for the
/// mounted admin panel; returns a STARK WARN message when the panel is
/// unauthenticated on a non-loopback bind (`OpenWarnedLegacy`/`OpenOptIn`),
/// otherwise `None`.
pub(crate) fn admin_auth_warning(mode: AdminSecurityMode) -> Option<&'static str> {
    match mode {
        AdminSecurityMode::Authenticated => None,
        AdminSecurityMode::LoopbackOpen => None,
        AdminSecurityMode::OpenWarnedLegacy => Some(
            "SECURITY WARNING: admin panel mode is OPEN-WARNED-LEGACY — the admin \
             endpoints are UNAUTHENTICATED on a non-loopback address and reachable \
             by anyone who can reach the port. Restrict access NOW: block the port \
             with firewall rules (or rebind server.host to 127.0.0.1/localhost), or \
             set admin.auth.enabled = true with admin.auth.username_env and \
             admin.auth.password_env to require credentials.",
        ),
        AdminSecurityMode::OpenOptIn => Some(
            "SECURITY WARNING: admin panel mode is OPEN-OPT-IN — the admin \
             endpoints are UNAUTHENTICATED on a non-loopback address by explicit \
             operator opt-in (admin.auth.allow_unauthenticated_non_loopback). \
             Restrict access NOW: block the port with firewall rules (or rebind \
             server.host to 127.0.0.1/localhost), or set admin.auth.enabled = true \
             with admin.auth.username_env and admin.auth.password_env to require \
             credentials.",
        ),
    }
}

/// Startup CORS/LAN-exposure warning (spec: black-october-security-hardening,
/// Req 4.3/4.4). Returns a WARN message when the gateway binds a
/// non-loopback interface AND cross-origin browser attacks are not blocked by
/// an explicit origin allowlist — i.e. CORS is disabled, emits no headers due
/// to the empty default (Req 4.1), or is configured with a wildcard origin.
/// The referenced OpenCode localhost-attack class is a browser-based attacker
/// on a LAN client reading gateway responses cross-origin.
pub(crate) fn cors_lan_warning(cors: &crate::config::CorsConfig, host: &str) -> Option<String> {
    if crate::admin::auth_policy::is_loopback_bind(host) {
        return None;
    }
    let detail = if !cors.enabled {
        "CORS is disabled (browser Same-Origin Policy still applies, but any \
         LAN page that can bypass it — e.g. via DNS rebinding — reaches the \
         gateway)"
    } else if cors.allowed_origins.is_empty() {
        "CORS is enabled but cors.allowed_origins is empty (new default), so \
         no cross-origin reads are granted"
    } else if cors.allowed_origins.iter().any(|o| o == "*") {
        "CORS allows ANY origin (wildcard '*'): any website visited by a \
         browser on a LAN client can call this gateway cross-origin"
    } else {
        return None;
    };
    Some(format!(
        "SECURITY WARNING: server.host '{}' is non-loopback and {}: this is \
         the OpenCode localhost-attack class (a browser-based attacker on a \
         LAN client reading gateway responses). Fix: rebind server.host to \
         127.0.0.1/localhost for local-only use, firewall the port, or set \
         cors.allowed_origins to an explicit list of trusted origins.",
        host, detail
    ))
}

/// The Qdrant settings and embedding provider entry the vector tier is
/// built from; a reload reconnects the tier only when these change.
fn memory_vector_inputs<'a>(
    memory: Option<&'a crate::memory::MemoryConfig>,
    config: &'a Config,
) -> (
    Option<&'a crate::memory::MemoryQdrantConfig>,
    Option<&'a crate::config::Provider>,
) {
    let qdrant = memory.and_then(|memory| memory.qdrant.as_ref());
    let provider = qdrant.and_then(|qdrant| {
        config
            .providers
            .iter()
            .find(|provider| provider.name == qdrant.embedding_provider)
    });
    (qdrant, provider)
}

/// Connector for the configured Qdrant tier; `None` without `memory.qdrant`.
/// A missing embedding provider is reported by the supervisor as invalid
/// configuration (`vector_status.state = failed`).
fn memory_vector_connector(
    config: &Config,
) -> Option<Arc<dyn crate::memory::VectorTierConnector>> {
    let (qdrant, provider) = memory_vector_inputs(config.memory.as_ref(), config);
    let qdrant = qdrant?.clone();
    Some(Arc::new(crate::memory::QdrantConnector::new(
        qdrant,
        provider.cloned(),
    )))
}

/// Shared handles every memory runtime is wired to, at startup and on reload.
pub(crate) struct MemoryRuntimeDeps {
    pub(crate) memory_events: Arc<crate::dashboard::MemoryEventHub>,
    pub(crate) dispatch: Arc<std::sync::OnceLock<memory_dispatch::InternalDispatchContext>>,
}

/// The single construction path for the memory runtime, used by
/// `GatewayServer::new` and by hot reload when memory is enabled. Returns
/// `Ok(None)` when memory is absent or disabled. The system always gets the
/// routed extraction adapter (so `auto_extract` can be toggled by reload;
/// consolidation and extraction both go through the router) and the
/// dashboard eviction publisher.
pub(crate) async fn build_memory_runtime(
    config: &Config,
    deps: &MemoryRuntimeDeps,
) -> Result<Option<Arc<MemorySystem>>, crate::memory::MemoryError> {
    let Some(memory_config) = config.memory.as_ref().filter(|memory| memory.enabled).cloned()
    else {
        return Ok(None);
    };
    // Resolved first: a PII provider that cannot be built keeps memory off
    // instead of starting it with weaker protection than configured.
    let protection = resolve_memory_pii_provider(config).map_err(|message| {
        crate::memory::MemoryError::Config(format!("memory.pii_provider: {message}"))
    })?;
    let extraction_provider: Arc<dyn MemoryExtractionProvider> =
        Arc::new(memory_dispatch::RoutedMemoryAdapter::new(deps.dispatch.clone()));
    let system =
        MemorySystem::new_with_vector(memory_config, None, Some(extraction_provider), None)
            .await?;
    install_memory_pii_protection(&system, protection);
    system.set_eviction_publisher(deps.memory_events.clone())?;
    // Connects in the background: an unreachable Qdrant never blocks
    // startup, lexical retrieval works meanwhile and the tier is installed
    // once Qdrant answers.
    system
        .configure_vector_tier(memory_vector_connector(config))
        .await;
    Ok(Some(Arc::new(system)))
}

/// Resolves the guardrail provider persistent memory uses for PII
/// inspection (TASK §3.2): `memory.pii_provider` or the only `presidio`
/// provider, built through the guardrail factory with the configured
/// outbound-fetch rules. The error names the problem without credentials.
fn resolve_memory_pii_provider(config: &Config) -> Result<SensitiveProtection, String> {
    let Some(memory) = config.memory.as_ref() else {
        return Ok(SensitiveProtection::default());
    };
    let guardrails = config.guardrails.as_ref();
    let (name, selection) = match crate::memory::select_pii_provider(memory, guardrails) {
        PiiProviderChoice::None => return Ok(SensitiveProtection::default()),
        PiiProviderChoice::Ambiguous(candidates) => {
            return Ok(SensitiveProtection {
                provider: None,
                ambiguous_candidates: candidates,
            })
        }
        PiiProviderChoice::Invalid(message) => return Err(message),
        PiiProviderChoice::Explicit(name) => (name, PiiProviderSelection::Explicit),
        PiiProviderChoice::Automatic(name) => (name, PiiProviderSelection::Automatic),
    };
    // `select_pii_provider` only names providers declared in `guardrails`.
    let Some((guardrails, provider_config)) = guardrails.and_then(|guardrails| {
        guardrails
            .providers
            .iter()
            .find(|provider| provider.name == name)
            .map(|provider| (guardrails, provider))
    }) else {
        return Err(format!("guardrail provider {name:?} is not declared"));
    };
    let http_client = reqwest::Client::new();
    match crate::guardrail::factory::build_provider_by_name(
        guardrails,
        &name,
        &http_client,
        None,
        &config.security.outbound_fetch,
    ) {
        Ok(Some(provider)) => Ok(SensitiveProtection {
            provider: Some(ResolvedPiiProvider {
                provider_type: provider.provider_type(),
                provider,
                timeout: std::time::Duration::from_secs(provider_config.timeout_seconds),
                failure_policy: memory.pii_provider_failure_policy,
                selection,
                name,
            }),
            ambiguous_candidates: Vec::new(),
        }),
        Ok(None) => Err(format!("guardrail provider {name:?} is not declared")),
        Err(error) => Err(format!(
            "guardrail provider {name:?} could not be built for memory PII inspection: {error}"
        )),
    }
}

/// Hands resolved PII protection to a running memory system.
fn install_memory_pii_protection(system: &MemorySystem, protection: SensitiveProtection) {
    if !protection.ambiguous_candidates.is_empty() {
        tracing::warn!(
            candidates = ?protection.ambiguous_candidates,
            "Several presidio guardrail providers are configured and memory.pii_provider is not set; memory writes use built-in and custom detection only until memory.pii_provider names one"
        );
    }
    system.set_pii_provider(protection);
}

/// Resolve the `budgets.db` path as a sibling of the logs database, the
/// same placement rule `assistants.db` / `responses.db` use.
fn budgets_db_path(logging_database_path: &str) -> std::path::PathBuf {
    let logging_path = std::path::Path::new(logging_database_path);
    logging_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("budgets.db")
}

/// Resolve the `webhooks.db` path as a sibling of the logs database —
/// the same placement rule as `budgets.db` (budget-alerts-unified-
/// webhooks, Task 5).
fn webhooks_db_path(logging_database_path: &str) -> std::path::PathBuf {
    let logging_path = std::path::Path::new(logging_database_path);
    logging_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("webhooks.db")
}

/// Resolve the `config_history.db` path as a sibling of the logs
/// database — the same placement rule as `budgets.db` /
/// `webhooks.db` (config-change-safety-net, Task 3).
fn config_history_db_path(logging_database_path: &str) -> std::path::PathBuf {
    let logging_path = std::path::Path::new(logging_database_path);
    logging_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("config_history.db")
}

/// Degraded webhooks sentinel (budget-alerts-unified-webhooks,
/// design Error Handling 3): an in-memory ledger plus a notifier
/// built over it. Used when the on-disk ledger or the delivery
/// client cannot be constructed — alerting continues with delivery
/// degraded (warn logged by the caller), instead of refusing boot.
/// A notifier construction failure here falls back to an in-memory
/// notifier over the in-memory ledger (construction over a plain
/// in-memory path cannot realistically fail; if it ever does the
/// second failure is logged and swallowed to keep startup alive).
async fn degraded_webhooks(
    config: Arc<RwLock<Config>>,
) -> (
    Arc<WebhookLedgerStore>,
    Arc<WebhookNotifier>,
    Arc<ProviderBudgetAlerts>,
) {
    let ledger = Arc::new(WebhookLedgerStore::new_in_memory());
    match WebhookNotifier::new(Arc::clone(&config), ledger.clone()).await {
        Ok(notifier) => {
            let notifier = Arc::new(notifier);
            let alerts = Arc::new(ProviderBudgetAlerts::new(notifier.clone()));
            (ledger, notifier, alerts)
        }
        Err(error) => {
            tracing::warn!(
                error = %error,
                "webhooks: degraded-mode notifier construction failed; deliveries disabled"
            );
            let notifier = Arc::new(WebhookNotifier::degraded(config));
            let alerts = Arc::new(ProviderBudgetAlerts::new(notifier.clone()));
            (ledger, notifier, alerts)
        }
    }
}

/// Restore persisted per-provider budget-window spend from the store into
/// the in-memory metrics atomics. Startup-only: the store value is the
/// durable truth and wins over the freshly zeroed atomics. Restored spend
/// feeds ONLY the per-provider window atomics (`restore_provider_budget_spend`)
/// — never the process-lifetime `cumulative_cost` counter, which measures
/// spend accrued during this process. A corrupt budgets database is a
/// safety-control failure, so restore errors abort startup naming the
/// exact path and SQLite error.
fn restore_provider_budgets(
    metrics: &Metrics,
    store: &ProviderBudgetStore,
    budgets_path: &std::path::Path,
) -> Result<(), GatewayError> {
    let rows = store
        .get_all()
        .map_err(|error| budget_store_startup_error("restore", budgets_path, &error))?;
    for row in rows {
        metrics.restore_provider_budget_spend(&row.provider, row.current_spend_usd);
    }
    Ok(())
}

/// Map a budget-store failure to an actionable startup error naming the
/// exact database path and the underlying SQLite/IO error. Budgets are a
/// safety control: no silent continue.
fn budget_store_startup_error(
    action: &str,
    budgets_path: &std::path::Path,
    error: &ProviderBudgetStoreError,
) -> GatewayError {
    GatewayError::Database(format!(
        "failed to {action} provider budget store at {}: {error}",
        budgets_path.display()
    ))
}

fn build_precompressed_manager(
    config: &Config,
    config_path: Option<&std::path::Path>,
) -> Option<Arc<crate::compression::precompressed::PrecompressedManager>> {
    let entries = config.compression.precompressed_contexts.clone();
    if entries.is_empty() {
        return None;
    }

    let root = config_path
        .and_then(std::path::Path::parent)
        .filter(|parent| !parent.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    match crate::compression::precompressed::PrecompressedManager::new(&root, entries) {
        Ok(manager) => Some(Arc::new(manager)),
        Err(error) => {
            tracing::warn!(
                error = %error,
                root = %root.display(),
                "Failed to initialize pre-compressed contexts; explicit references will remain literal and runtime compression will continue"
            );
            None
        }
    }
}

/// Explicit Copilot model IDs configured anywhere for the named
/// `github-copilot` provider (any model-group entry whose
/// `pm.provider` names it). Used to seed the catalog's
/// configured-models list (Req 5.3 input) at startup and on reload.
fn copilot_configured_models(config: &Config, provider_name: &str) -> Vec<String> {
    config
        .model_groups
        .iter()
        .flat_map(|group| group.models.iter())
        .filter(|pm| pm.provider == provider_name)
        .map(|pm| pm.model.clone())
        .collect()
}

/// Owner tag for the Copilot catalog: the first configured
/// `github-copilot` provider's REAL name (startup and hot-reload must
/// derive it the same way, or a reload would wipe the configured-models
/// list for differently-named providers).
fn copilot_catalog_owner(config: &Config) -> String {
    config
        .providers
        .iter()
        .find(|p| p.provider_type == "github-copilot")
        .map(|p| p.name.clone())
        .unwrap_or_else(|| "github-copilot".to_string())
}

/// Build one [`FreeTierCatalogSync`] per free-tier preset present in
/// config (oauth-free-tier-stacking, task 10), keyed by preset.
///
/// Mirrors the Copilot catalog construction block: base URL is the
/// provider's effective base URL (explicit `base_url` or the preset
/// default); a preset without a resolvable base URL (Cloudflare Workers
/// AI with no explicit `base_url` — rejected by validation anyway) is
/// skipped. Bearer source follows the preset's auth kind: device-oauth
/// presets resolve through the shared credential registry (`None`
/// while unauthenticated — the sync skips, never fails), API-token
/// presets use the provider's resolved key. The first configured
/// provider per preset wins, matching the registry's one-provider-per-
/// preset invariant. Construction performs NO network I/O; the caller
/// spawns each sync's background tick.
async fn build_free_tier_catalogs(
    config: &Config,
    registry: Option<
        Arc<crate::oauth::free_tier::registry::FreeTierCredentialRegistry>,
    >,
) -> Vec<(
    crate::oauth::free_tier::presets::FreeTierPreset,
    Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>,
)> {
    use crate::oauth::free_tier::presets::FreeTierPreset;

    let mut catalogs = Vec::new();
    for provider in &config.providers {
        let Some(preset) = provider
            .free_tier_preset
            .as_deref()
            .and_then(FreeTierPreset::from_wire)
        else {
            continue;
        };
        // One provider per preset: the first configured one wins.
        if catalogs.iter().any(|(existing, _)| *existing == preset) {
            continue;
        }
        if let Some(catalog) = build_free_tier_catalog_for_preset(config, registry.clone(), preset).await {
            catalogs.push((preset, catalog));
        }
    }
    catalogs
}

/// Build the [`FreeTierCatalogSync`] for one preset from the FIRST
/// provider configured with it (the registry's one-provider-per-preset
/// invariant). `None` when no provider carries the preset or its
/// base URL is unresolvable (Cloudflare Workers AI with no explicit
/// `base_url` — rejected by validation anyway). Bearer source follows
/// the preset's auth kind (see [`build_free_tier_catalogs`]); the
/// constructor performs NO network I/O. Hot-reload uses this to
/// rebuild a preset whose identity changed; startup drives it once
/// per preset via [`build_free_tier_catalogs`].
async fn build_free_tier_catalog_for_preset(
    config: &Config,
    registry: Option<
        Arc<crate::oauth::free_tier::registry::FreeTierCredentialRegistry>,
    >,
    preset: crate::oauth::free_tier::presets::FreeTierPreset,
) -> Option<Arc<crate::oauth::free_tier::catalog::FreeTierCatalogSync>> {
    use crate::oauth::free_tier::catalog::BearerSource;
    use crate::oauth::free_tier::presets::AuthKind;

    let provider = config.providers.iter().find(|p| {
        p.free_tier_preset
            .as_deref()
            .and_then(crate::oauth::free_tier::presets::FreeTierPreset::from_wire)
            == Some(preset)
    })?;
    let base_url = provider
        .effective_base_url()
        .map(str::trim)
        .filter(|url| !url.is_empty())?;
    let bearer = match preset.auth_kind() {
        AuthKind::DeviceOauth => match registry {
            Some(registry) => BearerSource::Registry(registry),
            // No master-key path: the gateway still starts — the
            // catalog simply stays empty (bearer source resolves
            // None, so every refresh skips).
            None => BearerSource::Static(None),
        },
        AuthKind::ApiToken => {
            BearerSource::Static(provider.resolve_api_key().filter(|key| !key.is_empty()))
        }
    };
    let catalog = Arc::new(
        crate::oauth::free_tier::catalog::FreeTierCatalogSync::new(
            preset,
            bearer,
            free_tier_oauth_http_client(),
            base_url.to_string(),
            provider.name.clone(),
        ),
    );
    // Seed the configured-models-absent input from model-group
    // entries pointing at this provider (same derivation as the
    // Copilot catalog's configured list). Lock-only write, no
    // network I/O — startup never blocks on the catalog.
    catalog
        .set_configured_models(copilot_configured_models(config, &provider.name))
        .await;
    Some(catalog)
}

/// Non-reversible fingerprint of a resolved static bearer key for
/// catalog-identity comparison: key rotation between reloads must
/// rebuild the sync (a `BearerSource::Static` captures its key at
/// construction), while the identity value itself never carries key
/// material (mirrors the resolved-key component of
/// `gemini_catalog_identity`, hashed here because it lands in
/// equality comparisons of debug-formatted values).
fn free_tier_bearer_fingerprint(key: &str) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(key.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Per-preset catalog identity for hot-reload rebuild decisions: the
/// preset, its owning provider name, the effective base URL, the auth
/// kind, and — for static (API-token) bearers — a non-reversible
/// fingerprint of the resolved key. Mirrors `gemini_catalog_identity`:
/// a reload that changes any component of a preset's entry rebuilds
/// that preset's sync; an identity-unchanged preset keeps its `Arc`
/// (the last-known-good model list survives). Ordered by config
/// provider order (first provider per preset wins), so a preset added
/// or removed by reload changes the vector shape too.
fn free_tier_catalog_identity(
    config: &Config,
) -> Vec<(
    crate::oauth::free_tier::presets::FreeTierPreset,
    String,
    String,
    crate::oauth::free_tier::presets::AuthKind,
    Option<String>,
)> {
    use crate::oauth::free_tier::presets::FreeTierPreset;

    let mut identity: Vec<(
        crate::oauth::free_tier::presets::FreeTierPreset,
        String,
        String,
        crate::oauth::free_tier::presets::AuthKind,
        Option<String>,
    )> = Vec::new();
    for provider in &config.providers {
        let Some(preset) = provider
            .free_tier_preset
            .as_deref()
            .and_then(FreeTierPreset::from_wire)
        else {
            continue;
        };
        if identity.iter().any(|(existing, ..)| *existing == preset) {
            continue;
        }
        let Some(base_url) = provider
            .effective_base_url()
            .map(str::trim)
            .filter(|url| !url.is_empty())
        else {
            continue;
        };
        let auth_kind = preset.auth_kind();
        // Only static bearers capture a key at construction; registry
        // bearers resolve live per refresh, so the registry — which
        // survives reloads untouched — contributes no identity input.
        let key_fingerprint = match auth_kind {
            crate::oauth::free_tier::presets::AuthKind::DeviceOauth => None,
            crate::oauth::free_tier::presets::AuthKind::ApiToken => provider
                .resolve_api_key()
                .map(|key| free_tier_bearer_fingerprint(&key)),
        };
        identity.push((
            preset,
            provider.name.clone(),
            base_url.to_string(),
            auth_kind,
            key_fingerprint,
        ));
    }
    identity
}

/// Default Gemini API base when the provider leaves `base_url` empty.
const GEMINI_DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Normalized Gemini catalog base URL for `provider`: trimmed, empty
/// falls back to the public API default, trailing `/` stripped (the
/// fetch appends `/v1beta/models`).
fn gemini_provider_base_url(provider: &Provider) -> String {
    provider
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
        .unwrap_or(GEMINI_DEFAULT_BASE_URL)
        .trim_end_matches('/')
        .to_string()
}

/// Gemini provider identity for catalog-rebuild decisions: present,
/// name, normalized base URL, resolved API key, and custom headers (a
/// header-credential rotation must rebuild the sync). A reload that
/// changes any component rebuilds the catalog sync; an unrelated
/// change keeps the existing `Arc` (cache survives).
fn gemini_catalog_identity(
    config: &Config,
) -> Option<(
    String,
    String,
    String,
    std::collections::HashMap<String, String>,
)> {
    let provider = config
        .providers
        .iter()
        .find(|p| p.provider_type == "gemini")?;
    let base_url = gemini_provider_base_url(provider);
    let api_key = provider.resolve_api_key().unwrap_or_default();
    Some((
        provider.name.clone(),
        base_url,
        api_key,
        provider.custom_headers.clone(),
    ))
}

/// Build the Gemini catalog sync for the FIRST configured `gemini`
/// provider; `None` when none exists. The resolved key may be empty
/// (unresolvable env var) — the sync then skips fetches until a later
/// key fix + reload activates it. The outbound client carries the
/// guarded redirect policy (same discipline as the router's clients).
fn gemini_catalog_from_config(
    config: &Config,
    outbound_fetch_config: crate::security::outbound_fetch::OutboundFetchConfig,
) -> Option<Arc<crate::gateway::gemini_catalog::GeminiCatalogSync>> {
    let provider = config
        .providers
        .iter()
        .find(|p| p.provider_type == "gemini")?;
    let base_url = gemini_provider_base_url(provider);
    let api_key = provider.resolve_api_key().unwrap_or_default();
    let http = reqwest::Client::builder()
        .connect_timeout(COPILOT_HTTP_CONNECT_TIMEOUT)
        .timeout(COPILOT_HTTP_TOTAL_TIMEOUT)
        .redirect(crate::security::outbound_fetch::guarded_redirect_policy(
            outbound_fetch_config,
            Arc::new(crate::security::outbound_fetch::std_resolve_host),
        ))
        .build()
        .unwrap_or_else(|_| reqwest::Client::new());
    Some(Arc::new(
        crate::gateway::gemini_catalog::GeminiCatalogSync::new(
            provider.name.clone(),
            base_url,
            api_key,
            provider.custom_headers.clone(),
            http,
        ),
    ))
}

/// Log a prompt-library hot-reload failure with the message the
/// situation deserves: a same-path rebuild failure, a failed open at a
/// new path, or an enable failure from a previously dormant library.
async fn warn_prompt_library_reload_failure(
    state: &AppState,
    requested: &crate::prompt_library::PromptLibraryConfig,
    error: &str,
) {
    if let Some(current) = state.prompt_library.read().await.as_ref() {
        if current.database_path() == requested.database_path {
            tracing::warn!(error = %error, "Failed to reload prompt library; retaining previous snapshot");
        } else {
            tracing::warn!(error = %error, "Failed to open prompt library at the new database_path on hot-reload; retaining previous snapshot");
        }
    } else {
        tracing::warn!(error = %error, "Failed to enable prompt library on hot-reload; prompt library remains disabled");
    }
}

/// Why a configuration update was not applied (hot-reload policy: reject
/// clearly, keep the last valid configuration, name the setting).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigApplyRejectionKind {
    /// The change needs a gateway restart. HTTP 409 `restart_required`.
    RestartRequired,
    /// A component rejected its new settings. HTTP 400 `invalid_configuration`.
    InvalidComponent,
    /// Applying the update failed. HTTP 500 `reload_failed`.
    ReloadFailed,
}

/// A rejected configuration update. Unless `message` says otherwise, no part
/// of the update was applied and the previous configuration stays active.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigApplyRejection {
    pub kind: ConfigApplyRejectionKind,
    /// Dotted config path of the offending setting, e.g. `memory.database_path`.
    pub field: Option<String>,
    pub message: String,
}

impl ConfigApplyRejection {
    fn new(kind: ConfigApplyRejectionKind, field: &str, message: impl Into<String>) -> Self {
        Self {
            kind,
            field: Some(field.to_owned()),
            message: message.into(),
        }
    }

    fn concerns_memory(&self) -> bool {
        self.field
            .as_deref()
            .is_some_and(|field| field == "memory" || field.starts_with("memory."))
    }
}

impl std::fmt::Display for ConfigApplyRejection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.field {
            Some(field) => write!(formatter, "{field}: {}", self.message),
            None => formatter.write_str(&self.message),
        }
    }
}

impl axum::response::IntoResponse for ConfigApplyRejection {
    fn into_response(self) -> axum::response::Response {
        let (status, error_type) = match self.kind {
            ConfigApplyRejectionKind::RestartRequired => {
                (axum::http::StatusCode::CONFLICT, "restart_required")
            }
            ConfigApplyRejectionKind::InvalidComponent => {
                (axum::http::StatusCode::BAD_REQUEST, "invalid_configuration")
            }
            ConfigApplyRejectionKind::ReloadFailed => {
                (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "reload_failed")
            }
        };
        (
            status,
            axum::Json(serde_json::json!({
                "error": {
                    "type": error_type,
                    "field": self.field,
                    "message": self.message,
                }
            })),
        )
            .into_response()
    }
}

/// Checks, without changing any state, whether `new_config` can be applied
/// by hot reload. Save paths call it before writing the YAML file so a
/// rejected update leaves the file untouched; [`apply_runtime_config_update`]
/// repeats it before mutating anything.
pub async fn precheck_runtime_config_update(
    state: &AppState,
    new_config: &Config,
) -> Result<(), ConfigApplyRejection> {
    precheck_resolving_memory_protection(state, new_config)
        .await
        .map(|_| ())
}

/// [`precheck_runtime_config_update`] that also returns the memory PII
/// protection resolved for `new_config` (`None` while memory is absent or
/// disabled), so apply installs exactly what the precheck accepted.
async fn precheck_resolving_memory_protection(
    state: &AppState,
    new_config: &Config,
) -> Result<Option<SensitiveProtection>, ConfigApplyRejection> {
    let Some(requested) = new_config.memory.as_ref().filter(|memory| memory.enabled) else {
        return Ok(None);
    };
    let active = state.memory_system.read().await.clone();
    if let Some(system) = active {
        let current_path = system.config.read().await.database_path.clone();
        if requested.database_path != current_path {
            return Err(ConfigApplyRejection::new(
                ConfigApplyRejectionKind::RestartRequired,
                "memory.database_path",
                "changing memory.database_path requires a gateway restart; no part of this update was applied",
            ));
        }
    }
    MemorySystem::validate_reload(requested).map_err(|error| {
        ConfigApplyRejection::new(
            ConfigApplyRejectionKind::InvalidComponent,
            "memory",
            format!("{error}; no part of this update was applied"),
        )
    })?;
    resolve_memory_pii_provider(new_config)
        .map(Some)
        .map_err(|message| {
            ConfigApplyRejection::new(
                ConfigApplyRejectionKind::InvalidComponent,
                "memory.pii_provider",
                format!("{message}; no part of this update was applied"),
            )
        })
}

/// Applies a validated config to the running gateway.
///
/// Runs [`precheck_runtime_config_update`] first: a rejection changes no
/// state. Memory-related rejections are recorded in
/// `AppState::memory_reload_error`; a successful update clears it.
pub async fn apply_runtime_config_update(
    state: &AppState,
    new_config: Config,
) -> Result<(), ConfigApplyRejection> {
    let result = apply_checked_runtime_config_update(state, new_config).await;
    match &result {
        Ok(()) => *state.memory_reload_error.write().await = None,
        Err(rejection) if rejection.concerns_memory() => {
            *state.memory_reload_error.write().await = Some(rejection.to_string());
        }
        Err(_) => {}
    }
    result
}

async fn apply_checked_runtime_config_update(
    state: &AppState,
    new_config: Config,
) -> Result<(), ConfigApplyRejection> {
    let mut memory_protection = precheck_resolving_memory_protection(state, &new_config).await?;
    let loop_detection = new_config.loop_detection.clone();
    let compression = new_config.compression.clone();
    let smart_routing = new_config.smart_routing.clone();
    let requested_memory = new_config.memory.clone();
    let requested_prompt_library = new_config.prompt_library.clone();
    let updates_enabled_after = new_config.updates.enabled;
 // Config-history safety net (config-change-safety-net, Task 4): read
 // the old retention limit BEFORE the publish swap so a shrink can be
 // pruned after the new config goes live. Cloned out under the read
 // lock — never held across an await.
let previous_max_snapshots = state.config.read().await.config_history.max_snapshots;
let updates_enabled_before = state.config.read().await.updates.enabled;
// Live-logger snapshot of the logging section (secrets-request-ledger-
// remediation Task 2 leftover): the request logger keeps its own copy
// of the sanitizer config, so a logging change must be pushed to it
// explicitly — comparing against the pre-swap value detects the change.
let previous_logging = Some(state.config.read().await.logging.clone());
    // Gemini catalog (gemini-model-catalog-discovery, task 4): read
    // the OLD provider identity before the publish swap so the
    // post-publish comparison can tell a gemini-identity change from
    // an unrelated reload.
    let gemini_identity_before = gemini_catalog_identity(&*state.config.read().await);
// Free-tier catalogs (oauth-free-tier-stacking, task 10): same
// pre-publish snapshot of the per-preset identities, so the
// post-publish diff can tell which presets need a rebuilt sync and
// which keep theirs.
let identity_before = free_tier_catalog_identity(&*state.config.read().await);
    let current_memory_snapshot = state.memory_system.read().await.clone();
    let current_memory_config = match &current_memory_snapshot {
        Some(system) => Some(system.config.read().await.clone()),
        None => None,
    };
    // A running system reconnects its vector tier only when the Qdrant
    // settings or the embedding provider entry changed; enabling memory
    // configures the tier inside `build_memory_runtime`.
    let vector_inputs_changed = {
        let live = state.config.read().await;
        memory_vector_inputs(current_memory_config.as_ref(), &live)
            != memory_vector_inputs(requested_memory.as_ref(), &new_config)
    };
    let replacement_vector_connector =
        (vector_inputs_changed && current_memory_snapshot.is_some())
            .then(|| memory_vector_connector(&new_config));
    let precompressed_manager = build_precompressed_manager(&new_config, Some(&state.config_path));

    // Build the replacement snapshot before publishing the validated config. The
    // constructor is currently infallible, and keeping this ordering ensures a
    // future fallible variant can abort before either live value is replaced.
    let rebuilt_structured_output_engine = StructuredOutputEngine::from_config_with_metrics(
        &new_config,
        state.metrics.structured_output_metrics(),
    )
    .map(Arc::new);
    // Enabling memory: build the system before anything is published so a
    // construction failure rejects the whole update. A later rejection
    // drops it, which cancels its decay scheduler.
    let enabled_memory = match (&current_memory_snapshot, requested_memory.as_ref()) {
        (None, Some(memory)) if memory.enabled => {
            let deps = MemoryRuntimeDeps {
                memory_events: state.memory_events.clone(),
                dispatch: Arc::new(std::sync::OnceLock::from(
                    memory_dispatch::InternalDispatchContext::from_state(state),
                )),
            };
            match build_memory_runtime(&new_config, &deps).await {
                Ok(system) => system,
                Err(error) => {
                    tracing::error!(error = %error, "Failed to enable memory on hot-reload; previous configuration remains active");
                    return Err(ConfigApplyRejection::new(
                        ConfigApplyRejectionKind::InvalidComponent,
                        "memory",
                        format!("memory could not be enabled: {error}; no part of this update was applied"),
                    ));
                }
            }
        }
        _ => None,
    };
    if let Err(error) = state.router.reload_smart_router(smart_routing) {
        tracing::error!(error = %error, "Smart Router hot-reload failed; preserving current configuration and runtime snapshot");
        return Err(ConfigApplyRejection::new(
            ConfigApplyRejectionKind::ReloadFailed,
            "smart_routing",
            format!("Smart Router reload failed: {error}; no part of this update was applied"),
        ));
    }

// Config-history safety net (config-change-safety-net, Task 4):
// post-apply prune-on-shrink — when the NEW max_snapshots is smaller
// (but non-zero) than the old one, trim the store to the new limit
// right away instead of waiting for the next capture to evict. Runs
// on the blocking pool (the store is sync-only) AFTER the write guard
// is dropped — no config lock is ever held across the await; failures
// log and never fail the reload. `0` keeps rows: disabling stops new
// captures but preserves existing rollback points.
    let new_max_snapshots = {
        let mut cfg = state.config.write().await;
        *cfg = new_config;
        // Publish bump (R2b finding 5): the served config changed, so
        // config-generation-keyed caches (key-status) go stale.
        state.config_generation.fetch_add(1, Ordering::AcqRel);
        cfg.config_history.max_snapshots
    };
if new_max_snapshots > 0 && new_max_snapshots < previous_max_snapshots {
 let store = state.config_history.clone();
 let prune = tokio::task::spawn_blocking(move || {
 if let Err(error) = store.prune_to(new_max_snapshots) {
 tracing::warn!(error = %error, "config history: prune-on-shrink failed");
 }
 });
    if prune.await.is_err() {
        tracing::warn!("config history: prune task failed");
    }
    }
    // Update-system task 4: hot-reload start/stop of the daily
    // update-checker loop when `updates.enabled` flips.
    if updates_enabled_before != updates_enabled_after {
        if updates_enabled_after {
            state.update_checker.ensure_running().await;
        } else {
            state.update_checker.stop().await;
        }
    }
    // Gemini catalog (gemini-model-catalog-discovery, task 4): rebuild the
    // sync only when the gemini provider identity (present, name, base
    // URL, resolved key) changed; an unrelated reload keeps the existing
    // Arc so the fetched catalog cache survives. On change: abort the
    // superseded background task, build + spawn the replacement, and
    // swap it in. The NEW config is already published above, so the
    // post-swap identity and outbound rules are read from `state.config`.
    let gemini_identity_after = gemini_catalog_identity(&*state.config.read().await);
    if gemini_identity_before != gemini_identity_after {
        let outbound_fetch_config = state.config.read().await.security.outbound_fetch.clone();
        if let Some(old_task) = state.gemini_catalog_task.lock().await.take() {
            old_task.abort();
        }
        let replacement = gemini_catalog_from_config(
            &*state.config.read().await,
            outbound_fetch_config,
        );
    let handle = replacement
        .as_ref()
        .map(|sync| sync.clone().spawn_background_sync());
    *state.gemini_catalog_task.lock().await = handle;
    *state.gemini_catalog.write().await = replacement;
}
// Free-tier catalogs (oauth-free-tier-stacking, task 10): mirror the
// gemini identity pattern per preset — re-seed configured models for
// identity-unchanged presets (their `Arc` and last-known-good model
// list survive), and rebuild a preset's sync (fresh bearer source +
// background tick) when its identity — preset set, provider name,
// effective base URL, auth kind, static-key fingerprint — changed.
// Static bearers capture their key at construction, so a key
// rotation rebuilds here instead of fetching /models with the
// startup key forever. The NEW config is already published above, so
// identities and the registry are read from `state`; the old syncs'
// background ticks stop on their own — each tick re-resolves its
// bearer, and a replaced sync is no longer read by handlers.
{
    let identity_after = free_tier_catalog_identity(&*state.config.read().await);
    let catalogs_before = state
        .free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")
        .clone();
    let registry = state.free_tier_registry.clone();
    // Owned snapshot for the seed/build below, cloned out under the
    // read lock and dropped before any await (no config lock across
    // awaits).
    let config_snapshot = state.config.read().await.clone();
    let mut rebuilt = Vec::with_capacity(identity_after.len());
    for entry in identity_after {
        let unchanged = identity_before.contains(&entry);
        let (preset, provider_name, _base_url, _auth_kind, _key_fingerprint) = entry;
        let preserved = catalogs_before
            .iter()
            .find(|(existing, _)| *existing == preset)
            .filter(|_| unchanged)
            .map(|(_, catalog)| catalog.clone());
        if let Some(catalog) = preserved {
            // Re-seed the configured-models-absent input from the
            // reloaded config (lock-only write, no network I/O).
            let configured_models = copilot_configured_models(&config_snapshot, &provider_name);
            catalog.set_configured_models(configured_models).await;
            rebuilt.push((preset, catalog));
            continue;
        }
        // Identity changed (or preset newly added): build a fresh sync
        // with a bearer source resolved from the CURRENT config/registry
        // and spawn its background tick, exactly like startup does.
        if let Some(catalog) =
            build_free_tier_catalog_for_preset(&config_snapshot, registry.clone(), preset).await
        {
            catalog.clone().spawn_background_sync();
            rebuilt.push((preset, catalog));
        }
    }
    *state.free_tier_catalogs
        .write()
        .expect("free-tier catalog lock poisoned") = rebuilt;
}
    // Republish the lock-free per-request limits so the body ceiling and the
    // global deadline track the new config without any request needing to take
    // the config lock.
    {
        let cfg = state.config.read().await;
        state.runtime_limits.apply(&cfg);
 // GitHub Copilot (github-copilot-oauth-provider, NFR
 // Reliability): hot-reload re-seeds ONLY the catalog's
 // configured-models list. The token manager, its session
 // state, and the background sync task are startup-attached
 // and deliberately untouched here — reload never
 // reconstructs or drops Copilot auth state (same discipline
 // as oauth_manager, which is also never rebuilt on reload).
 // The free-tier credential registry (oauth-free-tier-stacking,
 // task 8) follows the same startup-lifetime invariant: reload
 // never rebuilds or clears it, its managers, or its per-preset
 // usage trackers.
 if let Some(catalog) = &state.copilot_catalog {
            // Derive the owner from the RELOADED config exactly like
            // startup does, so a differently-named copilot provider
            // keeps its configured-models list across reload.
            let owner = copilot_catalog_owner(&cfg);
            let configured_models = copilot_configured_models(&cfg, &owner);
            catalog.set_configured_models(configured_models).await;
        }
        // Persistent budgets: re-seed configured limits from the reloaded
        // config (config is the authority for limits). The durable store is
        // deliberately untouched — reload re-seeds, it never resets
        // persisted spend.
        state.metrics.seed_provider_budget_limits(&cfg);
        // Budget-alert webhooks (budget-alerts-unified-webhooks, Task 10,
        // design "Config reload"): the endpoint set needs NO explicit
        // re-seed — the notifier snapshots `webhooks.endpoints` under the
        // read lock per emit (delivery.rs `fan_out`), so publishing the
        // config above re-seeds it atomically. The fired-state registry is
        // deliberately KEPT (windows never reset on reload), and in-flight
        // retry chains hold their endpoint by value so they finish
        // unaffected (design, Error Handling 6).
        //
        // One startup-derived piece is NOT live-read: the post-persist
        // provider evaluation funnel, installed at startup only when the
        // initial config had endpoints. A dormant→active reload must
        // install it (idempotently — re-installing over the live hook is
        // safe, same closure over shared Arcs); an active→dormant reload
        // keeps it and the dormancy check inside the hook (Req 3.3) makes
        // evaluation no-op while zero endpoints are configured.
        ensure_provider_spend_hook(&state);
        tracing::info!(
            configured_request_timeout_seconds = cfg.server.request_timeout_seconds,
            effective_request_timeout_seconds = state.runtime_limits.request_timeout_seconds(),
            max_request_size_bytes = state.runtime_limits.max_request_size_bytes(),
            "Per-request limits republished after config reload"
        );
        // streaming-resume Task 6 (design Component 5, hot-reload rule):
        // re-apply the resume bounds WITHOUT clearing live entries —
        // journal entries are in-flight request output (request-scoped
        // runtime state), not config-derived provider health state, so
        // clearing them would break resume mid-reconnect. `update_bounds`
        // only affects future `open`s; live entries finish under the
        // bounds they were opened with.
        state
            .stream_journal
            .update_bounds(resume_bounds_from_config(cfg.streaming.as_ref()));
    }
// OTLP trace export (opentelemetry-trace-export spec, Req 9.1):
// re-apply the exporter and refresh the hot-path snapshot. Config
// values are cloned out so no config lock is held across the
// await (same discipline as the initial apply at construction).
{
let (telemetry, logging, logging_changed) = {
let cfg = state.config.read().await;
(
cfg.opentelemetry.clone(),
cfg.logging.clone(),
previous_logging.as_ref() != Some(&cfg.logging),
)
};
state.telemetry_snapshot.apply(&telemetry, &logging);
state.telemetry_exporter.apply_config(&telemetry).await;
if logging_changed {
if let Err(error) = state.logger.update_config(logging) {
tracing::warn!(%error, "logging config change was not applied to the live request logger");
}
}
}
    *state.structured_output_engine.write().await = rebuilt_structured_output_engine;
    state.loop_detector.apply_config(loop_detection).await;
    state
        .router
        .reload_compression_runtime(compression, precompressed_manager);
state.router.clear_circuit_breakers();
state.router.clear_rate_limiters().await;
state.router.clear_retry_budgets();
state.router.clear_sticky_cache();
state.router.clear_rotation_counters();
state.router.clear_http_clients();
state.router.reset_web_search_coordinator().await;
state.router.clear_model_capabilities();
state.router.clear_model_slot_cooldowns();
// Model-group resolution index (routing-failover-remediation F-15):
// rebuild the name→group / model→group maps from the reloaded config
// so `find_model_group` hits the new groups. The rebuild copies the
// groups out and drops the config read lock before building, so no
// config lock is held across the (potentially large) index build.
state.router.rebuild_model_group_index();
// Model-deprecation reload sweep (model-deprecation-alerts,
// Req 5.2): drop deprecation registry entries for providers
// removed from the config AND clear runtime-gone marks for
// still-configured providers (the candidate skip lasts until
// reload, a re-arming scan, or the 24-hour bound). Scan data
// and open episodes for kept providers persist (see
// `Router::clear_deprecations_for_reload`).
{
let cfg = state.config.read().await;
let provider_names: Vec<String> =
cfg.providers.iter().map(|p| p.name.clone()).collect();
drop(cfg);
state.router.clear_deprecations_for_reload(&provider_names);
}

    // Reset tool compression state on config reload (feedback loops, descriptions, etc.)
    {
        let cfg = state.config.read().await;
        state
            .tool_compression_state
            .reset_on_reload(&cfg.tool_compression);
    }

    // The precheck already rejected path changes and invalid settings, so a
    // reload error here is unexpected; it is reported, never swallowed.
    let mut memory_failure: Option<ConfigApplyRejection> = None;
    let current_memory = current_memory_snapshot;
    let replacement_memory = match (current_memory, requested_memory) {
        (_, None) => Some(None),
        (_, Some(config)) if !config.enabled => Some(None),
        (Some(system), Some(config)) => match system.reload(config).await {
            Ok(()) => {
                // Every reload re-installs the provider, so a change to
                // `guardrails` alone also reaches memory writes.
                if let Some(protection) = memory_protection.take() {
                    install_memory_pii_protection(&system, protection);
                }
                if let Some(connector) = replacement_vector_connector.clone() {
                    system.configure_vector_tier(connector).await;
                }
                Some(Some(system))
            }
            Err(error) => {
                tracing::error!(error = %error, "Failed to reload memory system; retaining previous memory settings");
                memory_failure = Some(ConfigApplyRejection::new(
                    ConfigApplyRejectionKind::ReloadFailed,
                    "memory",
                    format!("memory settings were not applied: {error}; the other settings of this update were applied"),
                ));
                None
            }
        },
        (None, Some(_)) => Some(enabled_memory),
    };
    if let Some(replacement) = replacement_memory {
        *state.memory_system.write().await = replacement;
    }

    // Prompt-library hot-reload (prompt-library-versioning, Req 6.4):
    // rebuild the snapshot from the new config. A changed
    // `database_path` reopens the new file - neither database is
    // dropped; the old snapshot is simply replaced, and in-flight
    // requests holding the previous `Arc` finish on it. A build
    // failure retains the previous snapshot (memory-system
    // degradation discipline). The store open is synchronous SQLite
    // work, so it runs on the blocking pool; a slow or locked
    // database cannot stall the async reload task. An unchanged
    // database_path skips the rebuild entirely (memory-system
    // pattern): reopening the same file would only churn the
    // snapshot the live requests are holding.
    let replacement_prompt_library = {
        let unchanged_path = state
            .prompt_library
            .read()
            .await
            .as_ref()
            .is_some_and(|current| current.database_path() == requested_prompt_library.database_path);
        if unchanged_path {
            None
        } else {
            let requested = requested_prompt_library.clone();
            match tokio::task::spawn_blocking(move || build_prompt_library(&requested)).await {
                Ok(Ok(library)) => Some(library),
                Ok(Err(error)) => {
                    warn_prompt_library_reload_failure(&state, &requested_prompt_library, &error).await;
                    None
                }
                Err(error) => {
                    tracing::warn!(error = %error, "Prompt library reload task failed; retaining previous snapshot");
                    None
                }
            }
        }
    };
    if let Some(replacement) = replacement_prompt_library {
        *state.prompt_library.write().await = Some(replacement);
    }

    // --- Rebuild the guardrail engine snapshot (Req 1.8) ---
    // A freshly built `Arc<GuardrailEngine>` is swapped in; in-flight requests
    // keep the `Arc` they already cloned and finish on the old definitions,
    // while requests starting after the swap see the new one. The outer
    // `Option` distinguishes "swap to this value" from "keep the previous
    // engine": on a build failure we log and retain the existing engine rather
    // than tearing down enforcement. The failure message is also surfaced via
    // `guardrail_reload_error` so the admin API can distinguish the active
    // policy from the attempted-but-rejected one.
    let mut rebuild_error: Option<String> = None;
    let rebuilt: Option<Option<Arc<GuardrailEngine>>> = {
        let cfg = state.config.read().await;
        match &cfg.guardrails {
            Some(guardrails) => {
                let http_client = reqwest::Client::new();
                match crate::guardrail::build_engine(
                    guardrails,
                    &http_client,
                    state.cache.as_deref(),
                    Some(state.metrics.clone()),
                    &cfg.security.outbound_fetch,
                ) {
                    Ok(engine) => Some(Some(Arc::new(engine))),
                    Err(e) => {
                        tracing::error!(
                            error = %e,
                            "Failed to rebuild guardrail engine on hot-reload; keeping previous engine"
                        );
                        rebuild_error = Some(e.to_string());
                        None
                    }
                }
            }
            // No guardrails configured after reload: clear any previous engine.
            None => Some(None),
        }
    };

    if let Some(new_engine) = rebuilt {
        *state.guardrail_engine.write().await = new_engine;
        *state.guardrail_reload_error.write().await = None;
    } else if let Some(error) = rebuild_error {
        *state.guardrail_reload_error.write().await = Some(error);
    }
    memory_failure.map_or(Ok(()), Err)
}

/// Install the post-persist provider evaluation funnel on the metrics
/// sink (budget-alerts-unified-webhooks, Task 10). Startup installs it
/// only when the initial config has endpoints; this helper is the
/// reload-side counterpart that activates provider evaluation on a
/// dormant→active reload. Idempotent: the closure only captures shared
/// `Arc` handles (alerts registry, config), so re-installing over a
/// live hook is safe. Never uninstalls — the hook's internal dormancy
/// check (Req 3.3) no-ops evaluation while zero endpoints are
/// configured, which is cheaper and safer than racing a removal.
fn ensure_provider_spend_hook(state: &AppState) {
    let alerts = state.provider_budget_alerts.clone();
    let hook_config = state.config.clone();
    state
        .metrics
        .set_provider_spend_hook(Arc::new(move |provider, spent, anchor| {
            let alerts = alerts.clone();
            let config = hook_config.clone();
            let provider = provider.to_string();
            match tokio::runtime::Handle::try_current() {
                Ok(handle) => {
                    handle.spawn(async move {
                        alerts
                            .evaluate_provider(&config, &provider, spent, anchor)
                            .await;
                    });
                }
                Err(_) => {
                    tracing::warn!(
                        provider = %provider,
                        "no tokio runtime; provider budget alert evaluation skipped"
                    );
                }
            }
        }));
}

/// How often the Codex prompt refresher wakes. The store's own 24-hour gate
/// decides whether a wake-up actually fetches.
const CODEX_REFRESH_TICK: std::time::Duration = std::time::Duration::from_secs(3600);

/// `true` for providers served through the Codex backend (OAuth OpenAI).
fn is_codex_oauth_provider(p: &crate::config::Provider) -> bool {
    p.auth_method.as_deref() == Some("oauth") && p.provider_type == "openai"
}

/// Wait for SIGTERM / SIGINT (Req 18.1-18.5).
///
/// Consumed only by [`GatewayServer::start`] on the non-tray startup path; the
/// tray feature drives shutdown through the tray manager instead.
#[cfg_attr(feature = "tray", allow(dead_code))]
async fn shutdown_signal() {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .expect("failed to install SIGTERM handler")
            .recv()
            .await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => tracing::info!("Received SIGINT, shutting down…"),
        _ = terminate => tracing::info!("Received SIGTERM, shutting down…"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compression::{
        config::PrecompressedEntry,
        engines::CompressionLevel,
        precompressed::{metadata_path_for, PrecompressedMetadata},
    };
    use crate::config::*;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use proptest::prelude::*;
    use tower::ServiceExt;

    #[test]
    fn admin_auth_warning_present_when_disabled() {
        let msg = admin_auth_warning(AdminSecurityMode::OpenWarnedLegacy);
        assert!(
            msg.is_some(),
            "warning returned when admin resolves to open-warned-legacy"
        );
        let text = msg.unwrap();
        assert!(
            text.contains("UNAUTHENTICATED"),
            "warning names the unauthenticated risk"
        );
        assert!(
            text.contains("firewall"),
            "warning gives explicit firewall guidance"
        );
    }

    #[test]
    fn admin_auth_warning_present_for_open_opt_in() {
        let msg = admin_auth_warning(AdminSecurityMode::OpenOptIn);
        assert!(
            msg.is_some(),
            "warning returned when admin resolves to open-opt-in"
        );
        let text = msg.unwrap();
        assert!(
            text.contains("UNAUTHENTICATED"),
            "warning names the unauthenticated risk"
        );
        assert!(
            text.contains("firewall"),
            "warning gives explicit firewall guidance"
        );
    }

    #[test]
    fn admin_auth_warning_absent_when_enabled() {
        assert!(admin_auth_warning(AdminSecurityMode::Authenticated).is_none());
    }

    #[test]
    fn admin_auth_warning_absent_when_loopback_open() {
        assert!(admin_auth_warning(AdminSecurityMode::LoopbackOpen).is_none());
    }

    // --- Dashboard policy parity + /admin/security-status (spec:
    // black-october-security-hardening, Req 1.7) ---

    fn security_parity_config(host: &str, auth_enabled: bool) -> (Config, std::path::PathBuf) {
        let mut config = minimal_config();
        config.server.host = host.to_string();
        config.admin.auth.enabled = auth_enabled;
        if auth_enabled {
            config.admin.auth.username_env = Some("GW_DASH_PARITY_USER".to_string());
            config.admin.auth.password_env = Some("GW_DASH_PARITY_PASS".to_string());
        }
        let storage_dir = with_parity_storage(&mut config);
        (config, storage_dir)
    }

    /// T10: per-test storage dir for the obey-gw-parity fixtures; call
    /// `cleanup` at test end.
    fn parity_storage_dir() -> std::path::PathBuf {
        let storage_dir =
            std::env::temp_dir().join(format!("obey-gw-parity-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&storage_dir).unwrap();
        storage_dir
    }

    fn with_parity_storage(config: &mut Config) -> std::path::PathBuf {
        // Unique temp DB paths (mirrors admin test isolation) so concurrent
        // GatewayServer instances never contend on ./logs.db.
        let storage_dir = parity_storage_dir();
        config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            storage_dir.join("keys.db").to_string_lossy().into_owned();
        storage_dir
    }

    #[tokio::test]
    async fn dashboard_and_security_status_require_auth_in_authenticated_mode() {
        std::env::set_var("GW_DASH_PARITY_USER", "admin");
        std::env::set_var("GW_DASH_PARITY_PASS", "secret");
        // Auth.enabled wins even on a non-loopback bind (resolver step 1).
        let (config, storage_dir) = security_parity_config("192.168.1.110", true);
        let server = GatewayServer::new(config, None).await.unwrap();
        let app = server.build_router();

        // `/dashboard` (the nest root), the admin status endpoint, and the
        // `/dashboard/` trailing-slash redirect (C5: registered INSIDE the
        // auth-wrapped nest) are all behind the policy.
        for uri in ["/dashboard", "/dashboard/", "/admin/security-status"] {
            let request = Request::get(uri).body(Body::empty()).unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED, "{uri}");
        }

        let _ = std::fs::remove_dir_all(&storage_dir);
        std::env::remove_var("GW_DASH_PARITY_USER");
        std::env::remove_var("GW_DASH_PARITY_PASS");
    }

    #[tokio::test]
    async fn dashboard_trailing_slash_redirect_passes_in_legacy_non_loopback_mode() {
        // C5 counterpart: in the open modes the redirect still works (301 →
        // /dashboard), so moving it inside the nest did not break routing.
        let (config, storage_dir) = security_parity_config("192.168.1.110", false);
        let server = GatewayServer::new(config, None).await.unwrap();
        let app = server.build_router();

        let request = Request::get("/dashboard/").body(Body::empty()).unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::PERMANENT_REDIRECT);
        assert_eq!(
            response
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok()),
            Some("/dashboard")
        );

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    #[tokio::test]
    async fn dashboard_open_and_security_status_warns_in_legacy_non_loopback_mode() {
        // Legacy config (no security_mode, no auth section) on a LAN bind.
        let (config, storage_dir) = security_parity_config("192.168.1.110", false);
        let server = GatewayServer::new(config, None).await.unwrap();
        let app = server.build_router();

        let request = Request::get("/dashboard").body(Body::empty()).unwrap();
        let response = app.clone().oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let request = Request::get("/admin/security-status")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["mode"], "open-warned-legacy");
        assert_eq!(json["unauthenticated_non_loopback"], true);
        assert_eq!(json.as_object().map(|o| o.len()), Some(2), "exact shape");

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    fn minimal_config() -> Config {
        Config {
            prompt_library: Default::default(),
            security: Default::default(),
            cache_aware_routing: Default::default(),
            server: ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 0, // OS-assigned
                request_timeout_seconds: 30,
                max_request_size_mb: 10,
                public_url: None,
            },
            tls: None,
            admin: AdminConfig::default(),
            dashboard: DashboardConfig::default(),
            cors: CorsConfig::default(),
            memory: None,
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
                memory: None,
                budget: None,
                manual_models: vec![],
                global_inference_profile: false,
                cross_region_inference: false,
                custom_vpc_endpoint: false,
                prompt_caching: false,
                compression: None,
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
                memory: None,
                compression: None,
                structured_output: None,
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
            context: crate::config::ContextConfig::default(),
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
        }
    }

    #[tokio::test]
    async fn test_gateway_server_new() {
        let server = GatewayServer::new(minimal_config(), None).await;
        assert!(server.is_ok());
        let server = server.unwrap();
        assert!(server.state.cache.is_none());
        assert!(server.state.memory_system.read().await.is_none());
        assert!(Arc::strong_count(&server.state.compression_events) >= 2);
    }

#[tokio::test]
async fn anthropic_routes_reject_missing_version_header() {
// Route registration + Req 4.1 enforcement: POST /v1/messages (with a
// query string — path-only matching) and /v1/messages/count_tokens
// must exist and return a 400 invalid_request_error Anthropic body
// when anthropic-version is missing.
let server = GatewayServer::new(minimal_config(), None).await.unwrap();
let app = server.build_router();

for uri in ["/v1/messages?beta=true", "/v1/messages/count_tokens"] {
let request = Request::builder()
.method("POST")
.uri(uri)
.header("content-type", "application/json")
.body(Body::from("{}"))
.unwrap();
let response = app.clone().oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::BAD_REQUEST, "{uri}");
let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
.await
.unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(json["type"], "error", "{uri}");
assert_eq!(json["error"]["type"], "invalid_request_error", "{uri}");
}
}

/// Gemini front door route registration (gemini-native-front-door 9a):
/// the listing and single-model GET routes must not be shadowed by the
/// action route, and the action route must capture
/// `model:generateContent` (with query strings still hitting the route —
/// path-only matching). POST actions run the real 9b handler family:
/// an unknown model returns the 404 Gemini envelope (NOT_FOUND).
#[tokio::test]
async fn gemini_front_door_routes_are_registered_and_not_shadowed() {
let server = GatewayServer::new(minimal_config(), None).await.unwrap();
let app = server.build_router();

// Listing: distinct static route, must resolve (not 404/405) — and now
// serves the Gemini listing (task 10).
let request = Request::get("/v1beta/models").body(Body::empty()).unwrap();
let response = app.clone().oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
 .await
 .unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert!(
 json["models"].as_array().is_some_and(|a| !a.is_empty()),
 "listing must carry model entries"
);

// Single-model GET: must resolve on the param route, not 404 (unknown
// model now yields the Gemini 404 envelope, not a routing 404).
let request = Request::get("/v1beta/models/gemini-2.5-pro")
 .body(Body::empty())
 .unwrap();
let response = app.clone().oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::NOT_FOUND);

// POST action route: `model:generateContent` captured (query string
// variants still hit the same route — path-only matching); the 9b
// handler answers with the Gemini 404 envelope for the unknown model.
for uri in [
"/v1beta/models/gemini-2.5-pro:generateContent",
"/v1beta/models/gemini-2.5-pro:streamGenerateContent?alt=sse",
"/v1beta/models/gemini-2.5-pro:countTokens",
// A model containing ':' splits on the LAST ':' in the 9b handler;
// routing must still capture the whole segment.
"/v1beta/models/custom:model:generateContent",
] {
let request = Request::builder()
.method("POST")
.uri(uri)
.body(Body::from("{}"))
.unwrap();
let response = app.clone().oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::NOT_FOUND, "{uri}");
let body = axum::body::to_bytes(response.into_body(), 16 * 1024)
.await
.unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(json["error"]["code"], 404, "{uri}");
assert_eq!(json["error"]["status"], "NOT_FOUND", "{uri}");
}

// Cross-method discipline: GET on the action path goes to the model-get
// handler (same param segment — the model segment before the last ':'
// resolves/404s as a model id), POST on the listing path is a 405 —
// neither 404s, proving both registrations are live.
let request = Request::get("/v1beta/models/gemini-2.5-pro:generateContent")
 .body(Body::empty())
 .unwrap();
let response = app.clone().oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::NOT_FOUND);
let request = Request::post("/v1beta/models").body(Body::from("{}")).unwrap();
let response = app.oneshot(request).await.unwrap();
assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
}

    #[tokio::test]
    async fn api_hello_head_returns_200_empty() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let app = server.build_router();

        let request = Request::builder()
            .method("HEAD")
            .uri("/api/hello")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn models_list_switches_to_anthropic_shape() {
        // Req 4.2/6.6: anthropic-version header or ?beta=true flips the
        // /v1/models response to the Anthropic {type:"model", display_name}
        // shape; without either the OpenAI shape is unchanged.
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let app = server.build_router();

        for uri in ["/v1/models?beta=true"] {
            let request = Request::builder()
                .method("GET")
                .uri(uri)
                .header("anthropic-version", "2023-06-01")
                .body(Body::empty())
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK, "{uri}");
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
            let first = &json["data"][0];
            assert_eq!(first["type"], "model", "{uri}");
            assert!(first.get("display_name").is_some(), "{uri}");
            assert!(first.get("created_at").is_some(), "{uri}");
        }

        let request = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["object"], "list");
        let first = &json["data"][0];
        assert_eq!(first["object"], "model");
        assert!(first.get("display_name").is_none());
    }

    #[tokio::test]
    async fn gateway_memory_reload_preserves_store_and_rejects_path_change() {
        let directory = tempfile::tempdir().unwrap();
        let database_path = directory.path().join("memory.db");
        let mut config = minimal_config();
        config.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: database_path.to_string_lossy().into_owned(),
            ..Default::default()
        });
        let server = GatewayServer::new(config.clone(), None).await.unwrap();
        let memory = server
            .state
            .memory_system
            .read()
            .await
            .clone()
            .expect("memory enabled");
        let entry = memory
            .store
            .store_entry(
                crate::memory::NewMemoryEntry {
                    namespace: "user::reload".to_owned(),
                    content: "Reload persistence fact".to_owned(),
                    memory_type: crate::memory::MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();

        config.memory.as_mut().unwrap().max_injection_tokens = 123;
        config.memory.as_mut().unwrap().auto_extract_timeout_seconds = 90;
        server.reload_config(config.clone()).await.unwrap();
        let reloaded = server.state.memory_system.read().await.clone().unwrap();
        assert!(Arc::ptr_eq(&memory, &reloaded));
        assert!(reloaded.store.get_entry_by_id(entry.id).unwrap().is_some());
        assert_eq!(
            reloaded
                .extractor
                .set_provider_timeout(std::time::Duration::from_secs(90)),
            std::time::Duration::from_secs(90)
        );

        // Out-of-range consolidation concurrency is rejected by the reload
        // precheck before anything is published; the previous snapshot and
        // the live config keep their values (Req 4.4).
        let accepted_config = server.state.config.read().await.clone();
        config
            .memory
            .as_mut()
            .unwrap()
            .consolidation_max_concurrent_batches = 9;
        let rejection = apply_runtime_config_update(&server.state, config.clone())
            .await
            .unwrap_err();
        assert_eq!(rejection.kind, ConfigApplyRejectionKind::InvalidComponent);
        assert_eq!(rejection.field.as_deref(), Some("memory"));
        assert_eq!(*server.state.config.read().await, accepted_config);
        let rejected = server.state.memory_system.read().await.clone().unwrap();
        assert!(Arc::ptr_eq(&memory, &rejected));
        assert_eq!(
            rejected
                .config
                .read()
                .await
                .consolidation_max_concurrent_batches,
            2
        );
        config
            .memory
            .as_mut()
            .unwrap()
            .consolidation_max_concurrent_batches = 1;
        server.reload_config(config.clone()).await.unwrap();
        let accepted = server.state.memory_system.read().await.clone().unwrap();
        assert!(Arc::ptr_eq(&memory, &accepted));
        assert_eq!(
            accepted
                .config
                .read()
                .await
                .consolidation_max_concurrent_batches,
            1
        );

        // A database_path change rejects the whole update, including the
        // other memory settings it carries: nothing is applied.
        let accepted_config = server.state.config.read().await.clone();
        config.memory.as_mut().unwrap().database_path = directory
            .path()
            .join("other.db")
            .to_string_lossy()
            .into_owned();
        config.memory.as_mut().unwrap().max_injection_tokens = 321;
        let rejection = apply_runtime_config_update(&server.state, config)
            .await
            .unwrap_err();
        assert_eq!(rejection.kind, ConfigApplyRejectionKind::RestartRequired);
        assert_eq!(rejection.field.as_deref(), Some("memory.database_path"));
        assert_eq!(*server.state.config.read().await, accepted_config);
        assert!(server.state.memory_reload_error.read().await.is_some());
        let retained = server.state.memory_system.read().await.clone().unwrap();
        assert!(Arc::ptr_eq(&memory, &retained));
        assert!(retained.store.get_entry_by_id(entry.id).unwrap().is_some());
        let retained_config = retained.config.read().await;
        assert_eq!(retained_config.max_injection_tokens, 123);
        assert_eq!(
            retained_config.database_path,
            database_path.to_string_lossy()
        );
    }

#[tokio::test]
async fn smart_router_reload_failure_rejects_the_whole_update() {
let server = GatewayServer::new(minimal_config(), None).await.unwrap();
let before = server.state.config.read().await.clone();
let mut attempted = minimal_config();
attempted.server.request_timeout_seconds += 7;
// A Jev classifier without a key fails SmartRouter construction.
attempted.smart_routing.enabled = true;
attempted.smart_routing.classifier = crate::smart_routing::config::ClassifierMode::Jev;
attempted.smart_routing.jev = None;

let rejection = apply_runtime_config_update(&server.state, attempted)
.await
.unwrap_err();
assert_eq!(rejection.kind, ConfigApplyRejectionKind::ReloadFailed);
assert_eq!(rejection.field.as_deref(), Some("smart_routing"));
assert_eq!(*server.state.config.read().await, before);
assert!(server.state.memory_reload_error.read().await.is_none());
}

#[tokio::test]
async fn reload_pushes_logging_config_to_the_live_request_logger() {
let mut config = minimal_config();
let storage_dir = parity_storage_dir();
config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
config.virtual_keys.database_path = storage_dir.join("keys.db").to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();

let mut reloaded = server.state.config.read().await.clone();
reloaded.logging.request_body_logging = true;
reloaded.logging.excluded_fields = vec!["authorization".to_string(), "api_key".to_string(), "session_token".to_string()];
reloaded.logging.max_body_size_bytes = 4096;
apply_runtime_config_update(&server.state, reloaded)
.await
.expect("logging-only change applies");

// The sanitizer is writer-thread-private; observe it through the
// public write path: a freshly excluded field must be redacted on the
// next persisted entry.
let entry = crate::logger::LogEntry {
trace_id: "trace-logging-reload".to_string(),
timestamp: chrono::Utc::now(),
method: "POST".to_string(),
path: "/v1/chat/completions".to_string(),
model: "gpt-4".to_string(),
provider: "test".to_string(),
status_code: 200,
duration_ms: 1,
cost: 0.0,
request_body: Some(r#"{"session_token":"secret-value","keep":"yes"}"#.to_string()),
response_body: None,
requested_model: None,
responded_model: None,
compression: None,
memories_injected: 0,
memories_stored: 0,
injection_tokens: 0,
detected_project: None,
cache_read_tokens: None,
cache_creation_tokens: None,
cache_savings_cents: None,
prefix_hash: None,
reasoning_tokens: None,
reasoning_compat_actions: None,
error_class: None,
context_reduction: None,
client_protocol: None,
claude_session_id: None,
input_tokens: None,
output_tokens: None,
virtual_key_id: None,
prompt_id: None,
prompt_version: None,
prompt_label: None,
output_cap_metadata: None,
client_tool: None,
guardrail_summary: None,
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
};
server
.state
.logger
.log(entry)
.expect("log entry enqueued");
server.state.logger.flush();
let rows = server
.state
.logger
.query(crate::logger::LogFilter {
trace_id: Some("trace-logging-reload".to_string()),
..Default::default()
})
.unwrap();
assert_eq!(rows.len(), 1);
let body = rows[0].request_body.as_deref().unwrap();
assert!(
!body.contains("secret-value"),
"the reloaded excluded_fields must redact session_token live: {body}"
);
assert!(body.contains("[REDACTED]"), "redaction marker expected: {body}");

let _ = std::fs::remove_dir_all(&storage_dir);
}

    #[tokio::test]
    async fn gateway_qdrant_startup_failure_preserves_fts_memory() {
        let directory = tempfile::tempdir().unwrap();
        let database_path = directory.path().join("memory.db");
        let mut config = minimal_config();
        config.providers[0].base_url = Some("http://127.0.0.1:9".to_owned());
        config.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: database_path.to_string_lossy().into_owned(),
            qdrant: Some(crate::memory::MemoryQdrantConfig {
                qdrant_url: "http://127.0.0.1:9".to_owned(),
                embedding_provider: config.providers[0].name.clone(),
                embedding_model: "text-embedding-3-small".to_owned(),
                ..Default::default()
            }),
            ..Default::default()
        });

        let server = GatewayServer::new(config, None).await.unwrap();
        let memory = server
            .state
            .memory_system
            .read()
            .await
            .clone()
            .expect("FTS memory must remain enabled");
        memory
            .store
            .store_entry(
                crate::memory::NewMemoryEntry {
                    namespace: "user::fallback".to_owned(),
                    content: "FTS remains available when Qdrant is down.".to_owned(),
                    memory_type: crate::memory::MemoryType::Fact,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        assert_eq!(memory.store.namespace_count("user::fallback").unwrap(), 1);
        // The tier keeps connecting in the background instead of staying
        // off until a restart, and the stats endpoint reports it.
        assert_eq!(
            memory.vector_status().state,
            crate::memory::VectorTierState::Connecting
        );
        let response = tower::ServiceExt::oneshot(
            server.build_router(),
            axum::http::Request::get("/admin/memory/stats")
                .body(axum::body::Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let stats: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(stats["vector_status"]["state"], "connecting");
    }

    #[tokio::test]
    async fn gateway_qdrant_reload_reconnects_only_when_vector_inputs_change() {
        let directory = tempfile::tempdir().unwrap();
        let mut config = minimal_config();
        config.providers[0].base_url = Some("http://127.0.0.1:9".to_owned());
        config.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: directory.path().join("memory.db").to_string_lossy().into_owned(),
            ..Default::default()
        });
        let server = GatewayServer::new(config.clone(), None).await.unwrap();
        let memory = server.state.memory_system.read().await.clone().unwrap();
        assert_eq!(
            memory.vector_status().state,
            crate::memory::VectorTierState::Disabled
        );

        // Adding Qdrant on a running system starts the supervisor.
        config.memory.as_mut().unwrap().qdrant = Some(crate::memory::MemoryQdrantConfig {
            qdrant_url: "http://127.0.0.1:9".to_owned(),
            embedding_provider: "missing-embedding-provider".to_owned(),
            embedding_model: "text-embedding-3-small".to_owned(),
            ..Default::default()
        });
        server.reload_config(config.clone()).await.unwrap();
        let reloaded = server.state.memory_system.read().await.clone().unwrap();
        assert!(Arc::ptr_eq(&memory, &reloaded));
        // An unknown embedding provider is a persistent configuration error.
        for _ in 0..200 {
            if reloaded.vector_status().state == crate::memory::VectorTierState::Failed {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let failed = reloaded.vector_status();
        assert_eq!(failed.state, crate::memory::VectorTierState::Failed);
        assert_eq!(failed.attempts, 1);

        // An unrelated memory change keeps the supervisor result as it is.
        config.memory.as_mut().unwrap().max_injection_tokens = 777;
        server.reload_config(config.clone()).await.unwrap();
        assert_eq!(reloaded.vector_status(), failed);

        // Removing Qdrant disables the tier.
        config.memory.as_mut().unwrap().qdrant = None;
        server.reload_config(config).await.unwrap();
        assert_eq!(
            reloaded.vector_status().state,
            crate::memory::VectorTierState::Disabled
        );
    }

    #[tokio::test]
    async fn gateway_initializes_structured_output_engine_only_when_configured() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        assert!(server.state.structured_output_engine.read().await.is_none());

        let mut config = minimal_config();
        config.structured_output = Some(Default::default());
        let server = GatewayServer::new(config, None).await.unwrap();
        assert!(server.state.structured_output_engine.read().await.is_some());
    }

    #[tokio::test]
    async fn reload_structured_output_engine_preserves_old_arc_and_applies_new_policy() {
        let mut config = minimal_config();
        config.structured_output = Some(crate::structured_output::config::StructuredOutputConfig {
            enabled: true,
            max_retries: 1,
            retry_temperature: 0.1,
            passthrough_providers: Vec::new(),
        });
        let server = GatewayServer::new(config, None).await.unwrap();
        let old_snapshot = server
            .state
            .structured_output_engine
            .read()
            .await
            .clone()
            .expect("configured engine");

        let mut new_config = minimal_config();
        new_config.structured_output =
            Some(crate::structured_output::config::StructuredOutputConfig {
                enabled: true,
                max_retries: 4,
                retry_temperature: 0.7,
                passthrough_providers: Vec::new(),
            });
        new_config.model_groups[0].models[0].structured_output_passthrough = Some(true);
        let expected_config = new_config.clone();
        server.reload_config(new_config).await.unwrap();

        assert_eq!(*server.state.config.read().await, expected_config);
        let new_snapshot = server
            .state
            .structured_output_engine
            .read()
            .await
            .clone()
            .expect("reloaded engine");
        assert!(!Arc::ptr_eq(&old_snapshot, &new_snapshot));
        assert_eq!(
            old_snapshot.effective_config("test-group", "test", "gpt-4"),
            crate::structured_output::config::EffectiveConfig {
                enabled: true,
                max_retries: 1,
                retry_temperature: 0.1,
                passthrough: false,
            }
        );
        assert_eq!(
            new_snapshot.effective_config("test-group", "test", "gpt-4"),
            crate::structured_output::config::EffectiveConfig {
                enabled: true,
                max_retries: 4,
                retry_temperature: 0.7,
                passthrough: true,
            }
        );
        assert!(Arc::ptr_eq(
            &old_snapshot.metrics(),
            &new_snapshot.metrics()
        ));
        assert!(Arc::ptr_eq(
            &new_snapshot.metrics(),
            &server.state.metrics.structured_output_metrics()
        ));
    }

    #[tokio::test]
    async fn reload_without_structured_output_clears_engine_but_retains_snapshot() {
        let mut config = minimal_config();
        config.structured_output = Some(Default::default());
        let server = GatewayServer::new(config, None).await.unwrap();
        let old_snapshot = server
            .state
            .structured_output_engine
            .read()
            .await
            .clone()
            .expect("configured engine");

        server.reload_config(minimal_config()).await.unwrap();

        assert!(server.state.structured_output_engine.read().await.is_none());
        assert_eq!(
            old_snapshot.effective_config("test-group", "test", "gpt-4"),
            crate::structured_output::config::EffectiveConfig {
                enabled: true,
                max_retries: 1,
                retry_temperature: 0.0,
                passthrough: false,
            }
        );
    }

    #[tokio::test]
    async fn test_build_router_returns_router() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let _router = server.build_router(); // should not panic
    }

    #[tokio::test]
    async fn test_reload_config() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let mut new_cfg = minimal_config();
        new_cfg.server.port = 9999;
        server.reload_config(new_cfg).await.unwrap();
        let cfg = server.state.config.read().await;
        assert_eq!(cfg.server.port, 9999);
    }

    fn write_precompressed_context(directory: &std::path::Path, source: &str, artifact: &str) {
        use chrono::Utc;

        std::fs::write(directory.join("context.md"), source).unwrap();
        std::fs::write(directory.join("context.compressed.md"), artifact).unwrap();
        let metadata = PrecompressedMetadata::for_source(
            100,
            40,
            CompressionLevel::Standard,
            Utc::now(),
            source.as_bytes(),
        )
        .unwrap();
        std::fs::write(
            metadata_path_for(directory.join("context.compressed.md")),
            serde_json::to_vec(&metadata).unwrap(),
        )
        .unwrap();
    }

    fn configure_precompressed_context(config: &mut Config) {
        config.compression.precompressed_contexts = vec![PrecompressedEntry {
            source_path: "context.md".to_owned(),
            compressed_path: "context.compressed.md".to_owned(),
            content_hash: None,
        }];
    }

    fn explicit_context_request() -> crate::models::openai::OpenAIRequest {
        crate::models::openai::OpenAIRequest {
            model: "test-group".to_owned(),
            messages: vec![crate::models::openai::Message {
                role: "system".to_owned(),
                content: serde_json::json!("file://context.md"),
                extra: Default::default(),
            }],
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        }
    }

    #[tokio::test]
    async fn gateway_uses_config_directory_and_reloads_precompressed_manager() {
        let directory = tempfile::tempdir().unwrap();
        let config_path = directory.path().join("nested-config.yaml");
        std::fs::write(&config_path, "test").unwrap();
        write_precompressed_context(directory.path(), "First source.", "First artifact.");
        let mut config = minimal_config();
        configure_precompressed_context(&mut config);
        let server = GatewayServer::new(config.clone(), Some(config_path))
            .await
            .unwrap();
        let group = config.model_groups[0].clone();
        let provider_model = group.models[0].clone();

        let first = server
            .state
            .router
            .prepare_compressed_request(
                &explicit_context_request(),
                &group,
                &provider_model,
                "gateway-manager-first",
            )
            .await;
        assert_eq!(
            first.messages[0].content,
            serde_json::json!("First artifact.")
        );

        write_precompressed_context(directory.path(), "Second source.", "Second artifact.");
        server.reload_config(config).await.unwrap();
        let second = server
            .state
            .router
            .prepare_compressed_request(
                &explicit_context_request(),
                &group,
                &provider_model,
                "gateway-manager-second",
            )
            .await;
        assert_eq!(
            second.messages[0].content,
            serde_json::json!("Second artifact.")
        );
    }

    #[tokio::test]
    async fn gateway_continues_when_precompressed_manager_build_fails() {
        let directory = tempfile::tempdir().unwrap();
        let config_path = directory.path().join("config.yaml");
        std::fs::write(&config_path, "test").unwrap();
        let mut config = minimal_config();
        configure_precompressed_context(&mut config);

        let server = GatewayServer::new(config.clone(), Some(config_path))
            .await
            .unwrap();
        let group = config.model_groups[0].clone();
        let provider_model = group.models[0].clone();
        let prepared = server
            .state
            .router
            .prepare_compressed_request(
                &explicit_context_request(),
                &group,
                &provider_model,
                "gateway-manager-failed",
            )
            .await;

        assert_eq!(
            prepared.messages[0].content,
            serde_json::json!("file://context.md")
        );
    }

    #[test]
    fn test_cors_disabled_by_default() {
        // CorsConfig::default() has enabled: false
        let cfg = CorsConfig::default();
        assert!(!cfg.enabled);
    }

    #[test]
    fn test_cors_default_origins_are_empty() {
        // black-october-security-hardening Req 4.1: empty default — no CORS
        // headers when unset.
        let cfg = CorsConfig::default();
        assert!(cfg.allowed_origins.is_empty());
    }

    // --- CORS preflight oneshot tests (black-october-security-hardening, Req 4.1) ---

    async fn cors_test_router(cors: CorsConfig) -> Router {
        let mut cfg = minimal_config();
        cfg.cors = cors;
        // T4: unique temp DB paths (security_parity_config pattern) so
        // parallel preflight tests never contend on ./logs.db.
        let storage_dir =
            std::env::temp_dir().join(format!("obey-gw-cors-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&storage_dir).unwrap();
        cfg.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        cfg.virtual_keys.database_path = storage_dir.join("keys.db").to_string_lossy().into_owned();
        let server = GatewayServer::new(cfg, None).await.unwrap();
        let router = server.build_router();
        let _ = std::fs::remove_dir_all(&storage_dir);
        router
    }

    fn options_health_request(origin: &str) -> Request<Body> {
        Request::builder()
            .method("OPTIONS")
            .uri("/health")
            .header("Origin", origin)
            .header("Access-Control-Request-Method", "GET")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn cors_preflight_empty_origins_emits_no_cors_headers() {
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec![], // new default
            allowed_methods: vec!["GET".to_string(), "POST".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        })
        .await;

        let resp = app
            .oneshot(options_health_request("http://evil.example.com"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers().get("access-control-allow-origin").is_none(),
            "empty allowed_origins must not emit ACAO"
        );
        assert!(
            resp.headers().get("access-control-allow-methods").is_none(),
            "empty allowed_origins must not emit ACAM"
        );
    }

    #[tokio::test]
    async fn cors_preflight_explicit_origin_gets_correct_acao() {
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec!["http://localhost:3000".to_string()],
            allowed_methods: vec!["GET".to_string(), "POST".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        })
        .await;

        let resp = app
            .clone()
            .oneshot(options_health_request("http://localhost:3000"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );

        // Non-allowed origin gets no ACAO.
        let resp2 = app
            .oneshot(options_health_request("http://evil.example.com"))
            .await
            .unwrap();
        assert!(resp2.headers().get("access-control-allow-origin").is_none());
    }

    #[tokio::test]
    async fn cors_preflight_wildcard_alone_still_works() {
        // Wildcard without the Authorization/credentials combo passes validation
        // (see validation tests) and must keep functioning at the layer level.
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        })
        .await;

        let resp = app
            .oneshot(options_health_request("http://anything.example.com"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
        // S12/T8: allow_credentials is false here; no credentials header.
        assert!(
            resp.headers()
                .get("access-control-allow-credentials")
                .is_none(),
            "non-credentialed wildcard config must not emit ACAC"
        );
    }

    /// T8: credentialed explicit-origin config emits
    /// `Access-Control-Allow-Credentials: true`; the wildcard arm (S12) never
    /// does, even if allow_credentials somehow stayed true.
    #[tokio::test]
    async fn cors_preflight_credentials_header_present_for_credentialed_explicit_origin() {
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec!["http://localhost:3000".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: true,
        })
        .await;

        let resp = app
            .oneshot(options_health_request("http://localhost:3000"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("access-control-allow-credentials")
                .and_then(|v| v.to_str().ok()),
            Some("true")
        );
        assert_eq!(
            resp.headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("http://localhost:3000")
        );
    }

    /// T8/S12: wildcard origin with allow_credentials=true is rejected by
    /// validation, but the layer must also refuse to emit the credentials
    /// header for it (defense in depth).
    #[tokio::test]
    async fn cors_preflight_credentials_header_absent_for_wildcard_origin() {
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: true,
        })
        .await;

        let resp = app
            .oneshot(options_health_request("http://anything.example.com"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()
                .get("access-control-allow-origin")
                .and_then(|v| v.to_str().ok()),
            Some("*")
        );
        assert!(
            resp.headers()
                .get("access-control-allow-credentials")
                .is_none(),
            "wildcard origin must never emit ACAC at the layer level (S12)"
        );
    }

    /// T8 counterpart: non-credentialed explicit-origin config emits no
    /// credentials header.
    #[tokio::test]
    async fn cors_preflight_credentials_header_absent_without_allow_credentials() {
        let app = cors_test_router(CorsConfig {
            enabled: true,
            allowed_origins: vec!["http://localhost:3000".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        })
        .await;

        let resp = app
            .oneshot(options_health_request("http://localhost:3000"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()
                .get("access-control-allow-credentials")
                .is_none(),
            "allow_credentials=false must not emit ACAC"
        );
    }

    // --- cors_lan_warning unit tests (black-october-security-hardening, Req 4.3/4.4) ---

    #[test]
    fn cors_lan_warning_absent_for_loopback_bind() {
        let cors = CorsConfig::default(); // disabled, empty origins
        assert!(cors_lan_warning(&cors, "127.0.0.1").is_none());
        assert!(cors_lan_warning(&cors, "localhost").is_none());
    }

    #[test]
    fn cors_lan_warning_present_for_non_loopback_empty_default() {
        let cors = CorsConfig::default(); // disabled + empty default origins
        let msg = cors_lan_warning(&cors, "192.168.1.110").unwrap();
        assert!(msg.contains("OpenCode localhost-attack class"));
        assert!(msg.contains("192.168.1.110"));
    }

    #[test]
    fn cors_lan_warning_present_for_non_loopback_wildcard() {
        let cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        };
        let msg = cors_lan_warning(&cors, "0.0.0.0").unwrap();
        assert!(msg.contains("wildcard"));
    }

    #[test]
    fn cors_lan_warning_absent_for_non_loopback_explicit_origins() {
        let cors = CorsConfig {
            enabled: true,
            allowed_origins: vec!["http://localhost:3000".to_string()],
            allowed_methods: vec!["GET".to_string()],
            allowed_headers: vec!["Content-Type".to_string()],
            allow_credentials: false,
        };
        assert!(cors_lan_warning(&cors, "0.0.0.0").is_none());
    }

    #[tokio::test]
    async fn test_default_body_limit() {
        // Validates: Req 45.3 — default 10 MB
        let cfg = minimal_config();
        assert_eq!(cfg.server.max_request_size_mb, 10);
        let server = GatewayServer::new(cfg, None).await.unwrap();
        let _router = server.build_router();
    }

    // --- Health check tests (Req 20.1-20.3) ---

    #[tokio::test]
    async fn test_health_check_returns_200_when_operational() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let app = server.build_router();

        let req = Request::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "ok");
    }

    #[tokio::test]
    async fn test_health_check_returns_503_when_shutting_down() {
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        server.state.shutting_down.store(true, Ordering::Relaxed);
        let app = server.build_router();

        let req = Request::builder()
            .method("GET")
            .uri("/health")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);

        let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["status"], "shutting_down");
    }

    #[tokio::test]
    async fn test_models_endpoint_surfaces_nvidia_nim_fallback_without_manual_models() {
        let mut config = minimal_config();
        config.providers[0].provider_type = "nvidia_nim".to_string();
        config.providers[0].manual_models.clear();
        config.model_groups.clear();

        let server = GatewayServer::new(config, None).await.unwrap();
        let app = server.build_router();
        let req = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let parsed: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let ids: std::collections::HashSet<&str> = parsed["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|model| model["id"].as_str())
            .collect();

        use crate::providers::nvidia_nim::NVIDIA_NIM_FALLBACK_MODELS;

        // Without manual models or a live upstream, the endpoint surfaces exactly
        // the NVIDIA NIM fallback catalog. Assertions are tied to the source const,
        // not to any specific count or model id.
        assert!(!ids.is_empty(), "endpoint must surface fallback models");
        assert_eq!(ids.len(), NVIDIA_NIM_FALLBACK_MODELS.len());
        for model in NVIDIA_NIM_FALLBACK_MODELS {
            assert!(
                ids.contains(model.id),
                "endpoint must surface fallback model {:?}",
                model.id
            );
        }
        for id in &ids {
            let segments: Vec<&str> = id.split('/').collect();
            assert_eq!(segments.len(), 2, "surfaced id {id:?} must be owner/model");
            assert!(
                !segments[0].is_empty() && !segments[1].is_empty(),
                "surfaced id {id:?} has an empty segment"
            );
        }
    }

    fn config_with_size_limit(max_mb: u64) -> Config {
        let mut cfg = minimal_config();
        cfg.server.max_request_size_mb = max_mb;
        cfg
    }

    /// Build a minimal router with a body-consuming endpoint so the dynamic
    /// request body limit middleware is exercised.
    fn build_test_router(server: &GatewayServer) -> Router {
        use axum::body::Bytes;

        let config = server.state.config.try_read().expect("config lock");
        let cors = server.build_cors_layer(&config);
        let trace_layer = TraceLayer::new_for_http();
        drop(config);

        // A trivial handler that consumes the full body — triggers limit check
        async fn echo_handler(body: Bytes) -> String {
            format!("{}", body.len())
        }

        let api_routes =
            axum::Router::new().route("/v1/chat/completions", axum::routing::post(echo_handler));

        Router::new()
            .merge(api_routes)
            .layer(axum::middleware::from_fn_with_state(
                server.state.clone(),
                crate::request_body_limit::request_body_limit_middleware,
            ))
            .layer(cors)
            .layer(trace_layer)
            .with_state(server.state.clone())
    }

    // Feature: ai-gateway, Property 28: Models Endpoint Aggregation
    // For any request to /v1/models, the response shall contain the union of all
    // models from all configured providers, with duplicates removed and provider
    // information included in metadata.
    // **Validates: Requirements 2.12, 24.2, 24.3, 24.4, 24.5**
    proptest! {
               #![proptest_config(ProptestConfig {
                   cases: 64,
                   .. ProptestConfig::default()
               })]

               #[test]
               fn prop_models_endpoint_aggregation(
                   // Generate 1-4 model groups, each with 1-5 models
                   num_groups in 1usize..=4,
                   // Use a seed to deterministically build model/provider combos
                   seed in 0u64..10000,
               ) {
                   let rt = tokio::runtime::Runtime::new().unwrap();
                   rt.block_on(async {
                       // Build providers and model groups with potential duplicates
                       let provider_names: Vec<String> = (0..3)
                           .map(|i| format!("provider-{}", i))
                           .collect();

                       let model_names: Vec<String> = vec![
                           "gpt-4".to_string(),
                           "gpt-3.5-turbo".to_string(),
                           "claude-3".to_string(),
                           "llama-3".to_string(),
                           "mistral-7b".to_string(),
                       ];

                       let providers: Vec<Provider> = provider_names.iter().map(|name| {
                           Provider {
                               name: name.clone(),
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
                               memory: None,
                               budget: None,
                               manual_models: vec![],
                               global_inference_profile: false,
                               cross_region_inference: false,
                               custom_vpc_endpoint: false,
                               prompt_caching: false,
                               compression: None,
                               reasoning: true,
                               codex_base_url_override: None,
                               codex_model_override: None,
                               instructions_override: None,
                               max_rate_limit_cooldown_seconds: None,
                               free_tier_preset: None,
                           }
                       }).collect();

                       // Build model groups using seed for deterministic selection
                       let mut rng_state = seed;
                       let mut model_groups = Vec::new();
                       let mut expected_unique_models = std::collections::HashMap::<String, String>::new();

                       // list_models also returns group names as model entries (owned_by "gateway")
                       for g in 0..num_groups {
                           expected_unique_models
                               .entry(format!("group-{}", g))
                               .or_insert_with(|| "gateway".to_string());

                           let num_models = (rng_state % 5) as usize + 1;
                           rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);

                           let mut models = Vec::new();
                           for _ in 0..num_models {
                               let model_idx = (rng_state % model_names.len() as u64) as usize;
                               rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
                               let prov_idx = (rng_state % provider_names.len() as u64) as usize;
                               rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);

                               let model_name = model_names[model_idx].clone();
                               let prov_name = provider_names[prov_idx].clone();

                               // Track first occurrence for expected owned_by
                               expected_unique_models
                                   .entry(model_name.clone())
                                   .or_insert_with(|| prov_name.clone());

                               models.push(ProviderModel {
                                   weight: 1,
                                   cache_support: None,
                                   cache_min_tokens: None,
                                   cost_per_million_cache_read_input_tokens: None,
                                   cost_per_million_cache_creation_input_tokens: None,
                                   provider: prov_name,
                                   model: model_name,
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
                               });
                           }

 model_groups.push(ModelGroup {
 strategy: Default::default(),
 name: format!("group-{}", g),
 version_fallback_enabled: false,
 memory: None,
 compression: None,
 structured_output: None,
 max_output_tokens: None,
 models,
 });
                       }

                       let cfg = Config {
                           prompt_library: Default::default(),
                           security: Default::default(),
                           cache_aware_routing: Default::default(),
                           server: ServerConfig {
                               host: "127.0.0.1".to_string(),
                               port: 0,
                               request_timeout_seconds: 30,
                               max_request_size_mb: 10,
                               public_url: None,
                           },
                           tls: None,
                           admin: AdminConfig::default(),
                           dashboard: DashboardConfig::default(),
                           cors: CorsConfig::default(),
                           memory: None,
                           providers,
                           model_groups,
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
    };

    let server = GatewayServer::new(cfg, None).await.unwrap();
                       let app = server.build_router();

                       // Hit GET /v1/models
                       let req = Request::builder()
                           .method("GET")
                           .uri("/v1/models")
                           .body(Body::empty())
                           .unwrap();

                       let resp = app.oneshot(req).await.unwrap();
                       prop_assert_eq!(resp.status(), StatusCode::OK);

                       let body_bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
                           .await
                           .unwrap();
                       let parsed: serde_json::Value = serde_json::from_slice(&body_bytes).unwrap();

                       // Req 24.5: response is in OpenAI models format
                       prop_assert_eq!(parsed["object"].as_str(), Some("list"));
                       let data = parsed["data"].as_array().unwrap();

                       // Req 24.3: no duplicate model IDs
                       let mut seen_ids = std::collections::HashSet::new();
                       for model in data {
                           let id = model["id"].as_str().unwrap().to_string();
                           prop_assert!(
                               seen_ids.insert(id.clone()),
                               "Duplicate model ID found: {}",
                               id
                           );
                       }

                       // Req 24.2: union — every unique model from config must appear
                       for model_id in expected_unique_models.keys() {
                           prop_assert!(
                               seen_ids.contains(model_id.as_str()),
                               "Expected model '{}' missing from response",
                               model_id
                           );
                       }

                       // Req 24.4: provider information included in metadata (owned_by)
                       for model in data {
                           let owned_by = model["owned_by"].as_str().unwrap();
                           prop_assert!(
                               !owned_by.is_empty(),
                               "Model '{}' has empty owned_by",
                               model["id"].as_str().unwrap()
                           );
                       }

                       // Count matches: response should have exactly the unique model count
                       prop_assert_eq!(
                           data.len(),
                           expected_unique_models.len(),
                           "Response model count should equal unique model count from config"
                       );

                       Ok(())
                   })?;
               }
           }

    // Feature: ai-gateway, Property 45: Health Check Status
    // For any operational gateway, the /health endpoint shall return HTTP 200;
    // for any gateway in shutdown state, the /health endpoint shall return HTTP 503.
    // **Validates: Requirements 20.2, 20.3**
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_health_check_status(shutting_down in proptest::bool::ANY) {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                let server = GatewayServer::new(minimal_config(), None).await.unwrap();
                server.state.shutting_down.store(shutting_down, Ordering::Relaxed);
                let app = server.build_router();

                let req = Request::builder()
                    .method("GET")
                    .uri("/health")
                    .body(Body::empty())
                    .unwrap();

                let resp = app.oneshot(req).await.unwrap();
                let status = resp.status();
                let body = axum::body::to_bytes(resp.into_body(), 1024).await.unwrap();
                let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

                if shutting_down {
                    prop_assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE,
                        "Expected 503 when shutting_down=true");
                    prop_assert_eq!(json["status"].as_str(), Some("shutting_down"));
                } else {
                    prop_assert_eq!(status, StatusCode::OK,
                        "Expected 200 when shutting_down=false");
                    prop_assert_eq!(json["status"].as_str(), Some("ok"));
                }

                Ok(())
            })?;
        }
    }

    // Feature: ai-gateway, Property 43: CORS Header Inclusion
    // For any request from an allowed origin when CORS is enabled, the response
    // shall include Access-Control-Allow-Origin header matching the request origin.
    // **Validates: Requirements 43.5**
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_cors_header_inclusion(
            // Generate 1-5 allowed origins
            num_origins in 1usize..=5,
            seed in 0u64..10000,
        ) {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                // Build distinct allowed origins from seed
                let allowed_origins: Vec<String> = (0..num_origins)
                    .map(|i| {
                        let id = seed.wrapping_mul(31).wrapping_add(i as u64) % 10000;
                        format!("http://example-{}.com", id)
                    })
                    .collect();

                // Pick one allowed origin to use in the request
                let chosen_idx = (seed as usize) % allowed_origins.len();
                let chosen_origin = allowed_origins[chosen_idx].clone();

                // Build a non-allowed origin that is guaranteed different
                let non_allowed_origin = format!("http://not-allowed-{}.com", seed);

            // Build config with CORS enabled and specific origins
            let mut cfg = minimal_config();
            cfg.cors = CorsConfig {
                enabled: true,
                allowed_origins: allowed_origins.clone(),
                allowed_methods: vec!["GET".to_string(), "POST".to_string()],
                allowed_headers: vec!["Content-Type".to_string()],
                allow_credentials: false,
            };

                let server = GatewayServer::new(cfg, None).await.unwrap();
                let app = server.build_router();

                // --- Request from an allowed origin: must get ACAO header ---
                let req = Request::builder()
                    .method("GET")
                    .uri("/health")
                    .header("Origin", chosen_origin.as_str())
                    .body(Body::empty())
                    .unwrap();

                let resp = app.clone().oneshot(req).await.unwrap();
                prop_assert_eq!(resp.status(), StatusCode::OK);

                let acao = resp
                    .headers()
                    .get("access-control-allow-origin")
                    .map(|v| v.to_str().unwrap().to_string());

                prop_assert_eq!(
                    acao.as_deref(),
                    Some(chosen_origin.as_str()),
                    "Expected ACAO header '{}' for allowed origin, got {:?}",
                    chosen_origin,
                    acao
                );

                // --- Request from a non-allowed origin: must NOT get ACAO header ---
                let req2 = Request::builder()
                    .method("GET")
                    .uri("/health")
                    .header("Origin", non_allowed_origin.as_str())
                    .body(Body::empty())
                    .unwrap();

                let resp2 = app.oneshot(req2).await.unwrap();
                let acao2 = resp2
                    .headers()
                    .get("access-control-allow-origin");

                prop_assert!(
                    acao2.is_none(),
                    "Non-allowed origin '{}' should NOT receive ACAO header, but got {:?}",
                    non_allowed_origin,
                    acao2.map(|v| v.to_str().unwrap().to_string())
                );

                Ok(())
            })?;
        }
    }

    // Feature: ai-gateway, Property 37: TLS Connection Type
    // For any gateway with TLS enabled, all accepted connections shall use HTTPS protocol only.
    // **Validates: Requirements 36.1**
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_tls_connection_type(
            tls_enabled in proptest::bool::ANY,
            has_valid_files in proptest::bool::ANY,
        ) {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                // Install rustls crypto provider for test environment
                let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

                if !tls_enabled {
                    // Case: TLS disabled explicitly → validate_tls returns Ok(None) → HTTP mode
                    let tls_cfg = Some(TlsConfig {
                        enabled: false,
                        cert_path: "/nonexistent/cert.pem".to_string(),
                        key_path: "/nonexistent/key.pem".to_string(),
                    });
                    let result = GatewayServer::validate_tls(&tls_cfg).await;
                    prop_assert!(result.is_ok(), "Disabled TLS should return Ok");
                    prop_assert!(result.unwrap().is_none(), "Disabled TLS should return None (HTTP mode)");

                    // Case: TLS config is None → validate_tls returns Ok(None) → HTTP mode
                    let result_none = GatewayServer::validate_tls(&None).await;
                    prop_assert!(result_none.is_ok(), "None TLS should return Ok");
                    prop_assert!(result_none.unwrap().is_none(), "None TLS should return None (HTTP mode)");
                } else if !has_valid_files {
                    // Case: TLS enabled but cert/key files don't exist → must error
                    let tls_cfg = Some(TlsConfig {
                        enabled: true,
                        cert_path: "/nonexistent/cert.pem".to_string(),
                        key_path: "/nonexistent/key.pem".to_string(),
                    });
                    let result = GatewayServer::validate_tls(&tls_cfg).await;
                    prop_assert!(result.is_err(), "TLS enabled with missing files must return Err");
                } else {
                    // Case: TLS enabled with valid cert/key files → must return Ok(Some(_)) → HTTPS mode
                    let key_pair = rcgen::KeyPair::generate().unwrap();
                    let cert_signed = rcgen::CertificateParams::new(vec!["localhost".to_string()])
                        .unwrap()
                        .self_signed(&key_pair)
                        .unwrap();

                    let tmp_dir = tempfile::tempdir().unwrap();
                    let cert_path = tmp_dir.path().join("cert.pem");
                    let key_path = tmp_dir.path().join("key.pem");
                    std::fs::write(&cert_path, cert_signed.pem()).unwrap();
                    std::fs::write(&key_path, key_pair.serialize_pem()).unwrap();

                    let tls_cfg = Some(TlsConfig {
                        enabled: true,
                        cert_path: cert_path.to_str().unwrap().to_string(),
                        key_path: key_path.to_str().unwrap().to_string(),
                    });
                    let result = GatewayServer::validate_tls(&tls_cfg).await;
                    prop_assert!(
                        result.is_ok(),
                        "TLS enabled with valid cert/key should return Ok, got: {:?}",
                        result.err()
                    );
                    prop_assert!(
                        result.unwrap().is_some(),
                        "TLS enabled with valid cert/key should return Some (HTTPS mode)"
                    );
                }

                Ok(())
            })?;
        }
    }

    // Feature: ai-gateway, Property 29: Configuration Hot Reload Validation
    // For any configuration reload attempt, if validation fails, the existing
    // configuration shall remain active and an error shall be returned.
    // **Validates: Requirements 26.2, 26.3**
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_config_hot_reload_validation(
            // Choose which kind of invalid config to write
            invalid_kind in 0u8..5,
        ) {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                // 1. Build a gateway with a valid config
                let original_cfg = minimal_config();
                let original_port = original_cfg.server.port;
                let original_host = original_cfg.server.host.clone();
                let original_provider_count = original_cfg.providers.len();

                let tmp_dir = tempfile::tempdir().unwrap();
                let config_path = tmp_dir.path().join("config.yaml");

                // Write a valid config first (so GatewayServer can be created)
                let valid_yaml = serde_yaml::to_string(&original_cfg).unwrap();
                std::fs::write(&config_path, &valid_yaml).unwrap();

                let server = GatewayServer::new(original_cfg.clone(), Some(config_path.clone()))
                    .await
                    .unwrap();
                let app = server.build_router();

                // 2. Write an INVALID config to the same path
                let invalid_yaml = match invalid_kind {
                    0 => {
                        // Empty providers list
                        let mut bad = minimal_config();
                        bad.providers.clear();
                        serde_yaml::to_string(&bad).unwrap()
                    }
                    1 => {
                        // Port = 0 (invalid)
                        let mut bad = minimal_config();
                        bad.server.port = 0;
                        serde_yaml::to_string(&bad).unwrap()
                    }
                    2 => {
                        // Empty model group (no models)
                        let mut bad = minimal_config();
                        bad.model_groups[0].models.clear();
                        serde_yaml::to_string(&bad).unwrap()
                    }
                    3 => {
                        // Completely invalid YAML
                        "{{{{not: valid: yaml: [[[".to_string()
                    }
                    _ => {
                        // Zero timeout (invalid)
                        let mut bad = minimal_config();
                        bad.server.request_timeout_seconds = 0;
                        serde_yaml::to_string(&bad).unwrap()
                    }
                };
                std::fs::write(&config_path, &invalid_yaml).unwrap();

// 3. Hit POST /admin/config/reload
    let req = Request::builder()
        .method("POST")
        .uri("/admin/config/reload")
        .header("x-requested-with", "XMLHttpRequest")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();

    // 4. Verify the response is an error
    prop_assert!(
                    status == StatusCode::BAD_REQUEST || status == StatusCode::INTERNAL_SERVER_ERROR,
                    "Expected error status for invalid config reload, got {}",
                    status
                );

                let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                    .await
                    .unwrap();
                let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
                prop_assert!(
                    json.get("error").is_some(),
                    "Response should contain an error field, got: {:?}",
                    json
                );

                // 5. Verify the original config is still active (unchanged)
                let active_cfg = server.state.config.read().await;
                prop_assert_eq!(
                    active_cfg.server.port, original_port,
                    "Original port should be preserved after failed reload"
                );
                prop_assert_eq!(
                    &active_cfg.server.host, &original_host,
                    "Original host should be preserved after failed reload"
                );
                prop_assert_eq!(
                    active_cfg.providers.len(), original_provider_count,
                    "Original provider count should be preserved after failed reload"
                );

                Ok(())
            })?;
        }
    }

    // Feature: ai-gateway, Property 41: Request Size Limit Enforcement
    // For any request with body size exceeding configured max_request_size_mb,
    // the gateway shall return HTTP 413 status without forwarding to any provider.
    // **Validates: Requirements 45.2**
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 20,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_request_size_limit_enforcement(max_mb in 1u64..=4) {
            let rt = tokio::runtime::Runtime::new().unwrap();
            rt.block_on(async {
                let cfg = config_with_size_limit(max_mb);
                let expected_limit_bytes = max_mb as usize * 1024 * 1024;
                let server = GatewayServer::new(cfg, None).await.unwrap();
                let app = build_test_router(&server);

                // --- Oversized request: body exceeds limit by 1 byte → must get 413 ---
                let oversized_body = vec![b'x'; expected_limit_bytes + 1];
                let req = Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(oversized_body))
                    .unwrap();

                let resp = app.clone().oneshot(req).await.unwrap();
                prop_assert_eq!(
                    resp.status(),
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Body of {} + 1 bytes should be rejected with 413 when limit is {} MB",
                    expected_limit_bytes,
                    max_mb
                );

                // --- Within-limit request: body exactly at limit → must NOT get 413 ---
                let ok_body = vec![b'x'; expected_limit_bytes];
                let req = Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(ok_body))
                    .unwrap();

                let resp = app.oneshot(req).await.unwrap();
                prop_assert_ne!(
                    resp.status(),
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "Body of exactly {} bytes should NOT be rejected when limit is {} MB",
                    expected_limit_bytes,
                    max_mb
                );

                Ok(())
            })?;
        }
    }

    // Feature: ai-gateway, Property 30: Configuration Hot Reload Application
    // For any successful configuration reload, new provider settings shall apply
    // to future requests and circuit breaker states shall be reset.
    // **Validates: Requirements 26.4, 26.5, 26.6**
    proptest! {
               #![proptest_config(ProptestConfig {
                   cases: 64,
                   .. ProptestConfig::default()
               })]

               #[test]
               fn prop_config_hot_reload_application(
                   new_port in 1024u16..65535u16,
                   provider_suffix in "[a-z]{3,8}",
                   new_timeout in 1u64..=300u64,
               ) {
                   let rt = tokio::runtime::Runtime::new().unwrap();
                   rt.block_on(async {
                       // 1. Create initial config and write to temp file
                       let initial_cfg = minimal_config();
                       let initial_provider_name = initial_cfg.providers[0].name.clone();

                       let tmp_dir = tempfile::tempdir().unwrap();
                       let config_path = tmp_dir.path().join("config.yaml");
                       let initial_yaml = serde_yaml::to_string(&initial_cfg).unwrap();
                       std::fs::write(&config_path, &initial_yaml).unwrap();

                       let server = GatewayServer::new(initial_cfg, Some(config_path.clone()))
                           .await
                           .unwrap();

                       // 2. Populate circuit breakers by recording failures on the initial provider
                       let cb = server.state.router.get_circuit_breaker(&initial_provider_name).await;
                       cb.record_failure(None).await;
                       cb.record_failure(None).await;
                       cb.record_failure(None).await;
                       // After 3 failures (default threshold), circuit should be open
                       let was_available_before = cb.is_available().await;
                       prop_assert!(
                           !was_available_before,
                           "Circuit breaker should be open after 3 failures"
                       );

                       let app = server.build_router();

                       // 3. Build a NEW valid config with different settings
                       let new_provider_name = format!("prov-{}", provider_suffix);
                       let new_cfg = Config {
                           prompt_library: Default::default(),
                           security: Default::default(),
                           cache_aware_routing: Default::default(),
                           server: ServerConfig {
                               host: "127.0.0.1".to_string(),
                               port: new_port,
                               request_timeout_seconds: new_timeout,
                               max_request_size_mb: 10,
                               public_url: None,
                           },
                           tls: None,
                           admin: AdminConfig::default(),
                           dashboard: DashboardConfig::default(),
                           cors: CorsConfig::default(),
                           memory: None,
                           providers: vec![Provider {
                               name: new_provider_name.clone(),
                               provider_type: "openai".to_string(),
                               base_url: Some("http://localhost:5678".to_string()),
                               api_key_env: None,
                               api_key_encrypted: None,
                               api_secret_env: None,
                               api_secret_encrypted: None,
                               auth_method: None,
                               resolved_api_key: None,
                               resolved_api_secret: None,
                               region: None,
                               timeout_seconds: new_timeout,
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
                               memory: None,
                               budget: None,
                               manual_models: vec![],
                               global_inference_profile: false,
                               cross_region_inference: false,
                               custom_vpc_endpoint: false,
                               prompt_caching: false,
                               compression: None,
                               reasoning: true,
                               codex_base_url_override: None,
                               codex_model_override: None,
                               instructions_override: None,
                               max_rate_limit_cooldown_seconds: None,
                               free_tier_preset: None,
                           }],
 model_groups: vec![ModelGroup {
 strategy: Default::default(),
 name: format!("group-{}", provider_suffix),
 version_fallback_enabled: false,
 memory: None,
 compression: None,
 structured_output: None,
 max_output_tokens: None,
 models: vec![ProviderModel {
                                   weight: 1,
                                   cache_support: None,
                                   cache_min_tokens: None,
                                   cost_per_million_cache_read_input_tokens: None,
                                   cost_per_million_cache_creation_input_tokens: None,
                                   provider: new_provider_name.clone(),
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
    };

    // Write new config to disk
                       let new_yaml = serde_yaml::to_string(&new_cfg).unwrap();
                       std::fs::write(&config_path, &new_yaml).unwrap();

// 4. Hit POST /admin/config/reload
    let req = Request::builder()
        .method("POST")
        .uri("/admin/config/reload")
        .header("x-requested-with", "XMLHttpRequest")
        .body(Body::empty())
        .unwrap();

    let resp = app.oneshot(req).await.unwrap();

    // 5. Verify 200 success
                       let status = resp.status();
                       let body = axum::body::to_bytes(resp.into_body(), 1024 * 64)
                           .await
                           .unwrap();
                       let json: serde_json::Value = serde_json::from_slice(&body).unwrap();

                       prop_assert_eq!(
                           status,
                           StatusCode::OK,
                           "Reload should succeed, got {} with body: {:?}",
                           status,
                           json
                       );
                       prop_assert_eq!(
                           json["status"].as_str(),
                           Some("ok"),
                           "Response should indicate success"
                       );

                       // 6. Verify new config is now active (Req 26.4)
                       let active_cfg = server.state.config.read().await;
                       prop_assert_eq!(
                           active_cfg.server.port, new_port,
                           "New port should be active after reload"
                       );
                       prop_assert_eq!(
                           active_cfg.server.request_timeout_seconds, new_timeout,
                           "New timeout should be active after reload"
                       );
                       prop_assert_eq!(
                           active_cfg.providers.len(), 1,
                           "Should have exactly 1 provider after reload"
                       );
                       prop_assert_eq!(
                           &active_cfg.providers[0].name, &new_provider_name,
                           "New provider name should be active after reload"
                       );
                       prop_assert_eq!(
                           active_cfg.model_groups.len(), 1,
                           "Should have exactly 1 model group after reload"
                       );
                       drop(active_cfg);

                       // 7. Verify circuit breaker states were reset (Req 26.5)
                       // After reload, getting a circuit breaker for the OLD provider should
                       // return a fresh one (the DashMap was cleared), so it must be available.
                       let cb_after = server.state.router.get_circuit_breaker(&initial_provider_name).await;
                       let is_available_after = cb_after.is_available().await;
                       prop_assert!(
                           is_available_after,
                           "Circuit breaker for '{}' should be available (reset) after config reload",
                           initial_provider_name
                       );

                       // Also verify a CB for the NEW provider is fresh/available
                       let cb_new = server.state.router.get_circuit_breaker(&new_provider_name).await;
                       let new_available = cb_new.is_available().await;
                       prop_assert!(
                           new_available,
                           "Circuit breaker for new provider '{}' should be available",
                           new_provider_name
                       );

                       Ok(())
                   })?;
               }
           }

    // --- Prometheus metrics endpoint test (Req 20.7-20.11) ---

    #[tokio::test]
    async fn test_prometheus_metrics_endpoint() {
        // Enable prometheus in config
        let mut cfg = minimal_config();
        cfg.prometheus = Some(crate::config::PrometheusConfig {
            enabled: true,
            path: "/metrics".to_string(),
        });

        let directory = tempfile::tempdir().unwrap();
        let memory_path = directory.path().join("memory.db");
        cfg.memory = Some(crate::memory::MemoryConfig {
            enabled: true,
            database_path: memory_path.to_string_lossy().into_owned(),
            ..Default::default()
        });
        let server = GatewayServer::new(cfg, None).await.unwrap();
        server.state.metrics.start_request();
        server.state.metrics.complete_request(150);
        server.state.metrics.record_provider_success("openai", 100);
        server.state.metrics.record_provider_failure("bedrock");
        server.state.metrics.record_provider_retry("openai", 1200);
        server
            .state
            .metrics
            .set_provider_budget_limit("openai", 5.0);
        server
            .state
            .metrics
            .record_provider_budget_exhausted("openai");
        server.state.metrics.record_provider_unknown_cost("openai");
        server
            .state
            .metrics
            .record_provider_rate_limit_exhausted("bedrock");
        server.state.metrics.record_cache_hit();
        server.state.metrics.record_cache_miss();
        server.state.metrics.add_cost("openai", 0.05);

        let app = server.build_router();

        let req = Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);

        let ct = resp
            .headers()
            .get("content-type")
            .unwrap()
            .to_str()
            .unwrap();
        assert!(
            ct.contains("text/plain"),
            "Content-Type should be text/plain"
        );

        let body = axum::body::to_bytes(resp.into_body(), 64 * 1024)
            .await
            .unwrap();
        let text = String::from_utf8(body.to_vec()).unwrap();

        // Verify key metric lines are present
        assert!(text.contains("# TYPE obey_api_requests_total counter"));
        assert!(text.contains("obey_api_requests_total 1"));
        assert!(text.contains("# TYPE obey_api_active_requests gauge"));
        assert!(text.contains("obey_api_active_requests 0"));
        assert!(text.contains("obey_api_provider_requests_total{provider=\"openai\"} 1"));
        assert!(text.contains("obey_api_provider_retries_total{provider=\"openai\"} 1"));
        assert!(text.contains("obey_api_provider_retry_delay_ms_total{provider=\"openai\"} 1200"));
        assert!(text.contains("obey_api_provider_budget_limit_dollars{provider=\"openai\"} 5"));
        assert!(text.contains("obey_api_provider_budget_exhaustions_total{provider=\"openai\"} 1"));
        assert!(text.contains("obey_api_provider_unknown_cost_total{provider=\"openai\"} 1"));
        assert!(
            text.contains("obey_api_provider_rate_limit_exhaustions_total{provider=\"bedrock\"} 1")
        );
        assert!(text.contains("obey_api_cache_hit_rate"));
        assert!(text.contains("obey_api_cost_by_provider_dollars{provider=\"openai\"} 0.05"));
        assert!(text.contains("obey_memory_retrievals_total{namespace_type=\"project\"} 0"));
        assert!(text.contains("obey_memory_stores_total{extraction_method=\"explicit\"} 0"));
assert!(text.contains("obey_memory_injection_tokens_total 0"));
assert!(text.contains("obey_memory_project_detections_total{context_type=\"user\"} 0"));
assert!(text.contains("obey_memory_decay_evictions_total 0"));
// secrets-request-ledger-remediation Task 2 leftover: logger counters.
assert!(text.contains("# TYPE logger_writer_restarts_total counter"));
assert!(text.contains("# TYPE request_log_dropped_entries_total counter"));
assert!(text.contains("# TYPE request_log_cleanup_runs_total counter"));
}

    #[tokio::test]
    async fn test_prometheus_disabled_returns_404() {
        // Prometheus disabled (default)
        let server = GatewayServer::new(minimal_config(), None).await.unwrap();
        let app = server.build_router();

        let req = Request::builder()
            .method("GET")
            .uri("/metrics")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    // ---- github-copilot-oauth-provider, task 9 gateway wiring ---------

    // Storage (master key + copilot store) is the shared unit-test secrets
    // dir (`secrets::test_support`), so these tests need no env setup.

    /// Copilot catalog construction: attached when a github-copilot
    /// provider exists + master key available; absent otherwise.
    #[tokio::test]
    async fn copilot_catalog_attached_when_provider_configured() {
        let mut config = minimal_config();
        config.providers.push(Provider {
            name: "copilot-test".to_string(),
            provider_type: "github-copilot".to_string(),
            base_url: None,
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
            memory: None,
            budget: None,
            manual_models: vec![],
            global_inference_profile: false,
            cross_region_inference: false,
            custom_vpc_endpoint: false,
            prompt_caching: false,
            compression: None,
            reasoning: true,
            codex_base_url_override: None,
            codex_model_override: None,
            instructions_override: None,
            max_rate_limit_cooldown_seconds: None,
            free_tier_preset: None,
        });
        let storage_dir =
            std::env::temp_dir().join(format!("obey-gw-copilot-{}", uuid::Uuid::new_v4().simple()));
        std::fs::create_dir_all(&storage_dir).unwrap();
        config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            storage_dir.join("keys.db").to_string_lossy().into_owned();

        let server = GatewayServer::new(config, None).await.unwrap();
        assert!(
            server.state.copilot_catalog.is_some(),
            "catalog attached when a github-copilot provider exists"
        );

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// No github-copilot provider → no catalog (nothing to sync).
    #[tokio::test]
    async fn copilot_catalog_absent_without_copilot_provider() {
        let mut config = minimal_config();
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-copilot-none-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            storage_dir.join("keys.db").to_string_lossy().into_owned();

        let server = GatewayServer::new(config, None).await.unwrap();
        assert!(server.state.copilot_catalog.is_none());

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// /v1/models includes enabled Copilot catalog models when a
    /// github-copilot provider exists (Req 5.2 / task 9 wiring).
    /// Drives a real catalog sync over wiremock, then asserts the
    /// aggregated response carries the enabled (entitlement-filtered)
    /// models with the provider as `owned_by`.
    #[tokio::test]
    async fn models_list_includes_enabled_copilot_catalog_models() {
        use wiremock::matchers::{method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};

        let dir = crate::secrets::test_support::shared_data_dir();

        // Catalog upstream: one enabled + one disabled entry.
        let upstream = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    {
                        "id": "gpt-5-copilot",
                        "model_picker_enabled": true,
                        "policy": {
                            "state": "enabled",
                            "soles": ["copilot_pro"],
                        },
                    },
                    {
                        "id": "gpt-4o-copilot-disabled",
                        "model_picker_enabled": false,
                        "policy": { "state": "enabled" },
                    },
                ],
            })))
            .expect(1)
            .mount(&upstream)
            .await;

        let mut config = minimal_config();
        config.providers.push(Provider {
            name: "copilot-models".to_string(),
            provider_type: "github-copilot".to_string(),
            base_url: None,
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
            memory: None,
            budget: None,
            manual_models: vec![],
            global_inference_profile: false,
            cross_region_inference: false,
            custom_vpc_endpoint: false,
            prompt_caching: false,
            compression: None,
            reasoning: true,
            codex_base_url_override: None,
            codex_model_override: None,
            instructions_override: None,
            max_rate_limit_cooldown_seconds: None,
            free_tier_preset: None,
        });
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-copilot-models-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            storage_dir.join("keys.db").to_string_lossy().into_owned();

        let server = GatewayServer::new(config, None).await.unwrap();

        // Replace the production catalog with a wiremock-backed one:
        // authenticated manager pointing at the mock exchange + api.
        let manager = Arc::new(
            crate::oauth::github_copilot::manager::CopilotTokenManager::with_endpoints(
                crate::oauth::github_copilot::store::CopilotTokenStore::new(
                    dir.join("models_tokens.enc"),
                ),
                reqwest::Client::new(),
                crate::oauth::github_copilot::manager::CopilotEndpoints {
                    device_flow: crate::oauth::github_copilot::device_flow::DeviceFlowEndpoints {
                        device_code_url: format!("{}/login/device/code", upstream.uri()),
                        token_url: format!("{}/login/oauth/access_token", upstream.uri()),
                    },
                    copilot_token_url: format!("{}/copilot_internal/v2/token", upstream.uri()),
                },
            ),
        );
        // Authenticated session with the mock as api base so the
        // catalog fetch hits wiremock (public API: save + load).
        let store = crate::oauth::github_copilot::store::CopilotTokenStore::new(
            dir.join("models_tokens.enc"),
        );
        store
            .save(
                &crate::oauth::github_copilot::store::CopilotStoredCredentials {
                    github_access_token: "gho-test".into(),
                    copilot_token: Some("tid=live".into()),
                    copilot_expires_at: Some(
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .unwrap()
                            .as_secs()
                            + 3600,
                    ),
                    api_base: upstream.uri(),
                    machine_id: "6f9619ff".into(),
                    sku: Some("copilot_pro".into()),
                    scopes: "read:user".into(),
                    updated_at: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .unwrap()
                        .as_secs(),
                },
            )
            .unwrap();
        manager.load_existing_session().await.unwrap();
        assert!(matches!(
            manager.session_state().await,
            crate::oauth::github_copilot::manager::CopilotSessionState::Authenticated { .. }
        ));
        let catalog = Arc::new(
            crate::oauth::github_copilot::catalog::CopilotCatalogSync::with_owner(
                manager.clone(),
                reqwest::Client::new(),
                "copilot-models".to_string(),
            ),
        );
        catalog.refresh_now().await;
        assert_eq!(catalog.enabled_models().await.len(), 1);
        let mut server = server;
        server.state.copilot_catalog = Some(catalog);

        let app = server.build_router();
        let request = Request::builder()
            .method("GET")
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let ids: Vec<&str> = json["data"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|m| m["id"].as_str())
            .collect();
        assert!(
            ids.contains(&"gpt-5-copilot"),
            "enabled copilot model present: {ids:?}"
        );
        assert!(
            !ids.contains(&"gpt-4o-copilot-disabled"),
            "disabled copilot model filtered: {ids:?}"
        );

let _ = std::fs::remove_dir_all(&storage_dir);
}

// ---- oauth-free-tier-stacking, task 10 gateway wiring ----------------

/// Free-tier test provider fixture: `openai` provider stacked from a
/// preset with an explicit base URL and a resolved API token.
fn free_tier_catalog_test_provider(name: &str, preset: &str, base_url: &str) -> Provider {
    Provider {
        name: name.to_string(),
        provider_type: "openai".to_string(),
        base_url: Some(base_url.to_string()),
        api_key_env: None,
        api_key_encrypted: None,
        api_secret_env: None,
        api_secret_encrypted: None,
        auth_method: None,
        resolved_api_key: Some("test-free-tier-token".to_string()),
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
        memory: None,
        budget: None,
        manual_models: vec![],
        global_inference_profile: false,
        cross_region_inference: false,
        custom_vpc_endpoint: false,
        prompt_caching: false,
        compression: None,
        reasoning: true,
        codex_base_url_override: None,
        codex_model_override: None,
        instructions_override: None,
        max_rate_limit_cooldown_seconds: None,
        free_tier_preset: Some(preset.to_string()),
    }
}

/// One catalog sync is attached per preset present in config, and none
/// without a preset provider.
#[tokio::test]
async fn free_tier_catalog_attached_per_configured_preset() {
    let mut config = minimal_config();
    config.providers.push(free_tier_catalog_test_provider(
        "kado-free",
        "kado",
        "http://127.0.0.1:9",
    ));
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-catalog-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
    config.virtual_keys.database_path =
        storage_dir.join("keys.db").to_string_lossy().into_owned();

	let server = GatewayServer::new(config, None).await.unwrap();
	let catalogs = server
	.state
	.free_tier_catalogs
	.read()
	.expect("free-tier catalog lock poisoned")
	.clone();
	assert_eq!(
		catalogs.len(),
		1,
		"one catalog per preset present in config"
	);
	let (preset, catalog) = &catalogs[0];
    assert_eq!(
        preset.wire_name(),
        "kado",
        "catalog keyed by the configured preset"
    );
    assert_eq!(catalog.preset().wire_name(), "kado");

    let _ = std::fs::remove_dir_all(&storage_dir);
}

#[tokio::test]
async fn free_tier_catalog_absent_without_preset_provider() {
    let mut config = minimal_config();
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-none-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
    config.virtual_keys.database_path =
        storage_dir.join("keys.db").to_string_lossy().into_owned();

	let server = GatewayServer::new(config, None).await.unwrap();
	assert!(server
		.state
		.free_tier_catalogs
		.read()
		.expect("free-tier catalog lock poisoned")
		.is_empty());

	let _ = std::fs::remove_dir_all(&storage_dir);
}

/// /v1/models includes the FREE subset of a preset's catalog, tagged
/// with the provider name as `owned_by` (task 10 wiring). Drives a real
/// sync over wiremock through the API-token bearer source, then asserts
/// the aggregated response carries the free model and filters the paid
/// one.
#[tokio::test]
async fn models_list_includes_free_tier_catalog_models() {
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let upstream = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "data": [
                { "id": "qwen/qwen3-32b:free" },
                { "id": "anthropic/claude-sonnet-4" }
            ]
        })))
        .mount(&upstream)
        .await;

    let mut config = minimal_config();
    config.providers.push(free_tier_catalog_test_provider(
        "kilo-free",
        "kilo",
        &upstream.uri(),
    ));
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-models-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
    config.virtual_keys.database_path =
        storage_dir.join("keys.db").to_string_lossy().into_owned();

let server = GatewayServer::new(config, None).await.unwrap();

// The kilo preset is device-oauth: its production bearer source is
	// the registry, which is unauthenticated here. Swap in an
	// API-token-shaped bearer source pointing at the wiremock upstream
	// so the fetch is drivable (public constructor).
	let production_catalog = {
		let mut catalogs = server
			.state
			.free_tier_catalogs
			.write()
			.expect("free-tier catalog lock poisoned");
		catalogs.remove(0).1
	};
	assert_eq!(production_catalog.preset().wire_name(), "kilo");
    let catalog = Arc::new(
        crate::oauth::free_tier::catalog::FreeTierCatalogSync::new(
            crate::oauth::free_tier::presets::FreeTierPreset::Kilo,
            crate::oauth::free_tier::catalog::BearerSource::Static(Some(
                "test-kilo-token".to_string(),
            )),
            reqwest::Client::new(),
            upstream.uri(),
            "kilo-free".to_string(),
        ),
    );
	catalog.refresh_now().await;
	assert_eq!(catalog.enabled_models().await.len(), 1);
	server
		.state
		.free_tier_catalogs
		.write()
		.expect("free-tier catalog lock poisoned")
		.push((crate::oauth::free_tier::presets::FreeTierPreset::Kilo, catalog));

    let app = server.build_router();
    let request = Request::builder()
        .method("GET")
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
        .await
        .unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    let entries: Vec<(String, String)> = json["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| {
            Some((
                m["id"].as_str()?.to_string(),
                m["owned_by"].as_str()?.to_string(),
            ))
        })
        .collect();
    assert!(
        entries.contains(&("qwen/qwen3-32b:free".to_string(), "kilo-free".to_string())),
        "free model present tagged with its provider: {entries:?}"
    );
    assert!(
        !entries.iter().any(|(id, _)| id == "anthropic/claude-sonnet-4"),
        "paid model filtered out of the aggregation: {entries:?}"
    );

    let _ = std::fs::remove_dir_all(&storage_dir);
}

/// Isolated per-test SQLite paths (temp dir) for the free-tier
/// catalog reload tests, mirroring the gemini catalog reload tests.
fn free_tier_reload_test_config(storage_dir: &std::path::Path) -> Config {
    let mut config = minimal_config();
    config.logging.database_path = storage_dir.join("logs.db").to_string_lossy().into_owned();
    config.virtual_keys.database_path =
        storage_dir.join("keys.db").to_string_lossy().into_owned();
    config
}

/// Reload that ADDS a preset provider (previously none) attaches the
/// catalog sync for it.
#[tokio::test]
async fn free_tier_catalog_added_by_reload() {
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-added-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    let config = free_tier_reload_test_config(&storage_dir);

    let server = GatewayServer::new(config, None).await.unwrap();
    assert!(server
        .state
        .free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")
        .is_empty());

    let mut reloaded = server.state.config.read().await.clone();
    reloaded.providers.push(free_tier_catalog_test_provider(
        "kado-free",
        "kado",
        "http://127.0.0.1:9",
    ));
    apply_runtime_config_update(&server.state, reloaded)
        .await
        .expect("adding a preset provider applies");

    let catalogs = server
        .state
        .free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")
        .clone();
    assert_eq!(catalogs.len(), 1, "added preset gets a catalog sync");
    assert_eq!(catalogs[0].0.wire_name(), "kado");
    assert_eq!(catalogs[0].1.preset().wire_name(), "kado");

    let _ = std::fs::remove_dir_all(&storage_dir);
}

/// Reload that changes a preset provider's base URL rebuilds its
/// catalog sync (a different `Arc`); an unrelated reload keeps the
/// SAME `Arc` so the last-known-good model list survives.
#[tokio::test]
async fn free_tier_catalog_rebuilt_on_base_url_change_and_kept_otherwise() {
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-reload-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    let mut config = free_tier_reload_test_config(&storage_dir);
    config.providers.push(free_tier_catalog_test_provider(
        "kado-free",
        "kado",
        "http://127.0.0.1:9",
    ));

    let server = GatewayServer::new(config, None).await.unwrap();
    let startup_catalog = server.state.free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")[0]
        .1
        .clone();

    // Unrelated reload: same identity → same Arc.
    let mut reloaded = server.state.config.read().await.clone();
    reloaded.server.request_timeout_seconds += 5;
    apply_runtime_config_update(&server.state, reloaded)
        .await
        .expect("unrelated change applies");
    let after_unrelated = server.state.free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")[0]
        .1
        .clone();
    assert!(
        Arc::ptr_eq(&startup_catalog, &after_unrelated),
        "unrelated reload must keep the existing catalog sync"
    );

    // base_url change: identity changed → rebuilt Arc.
    let mut reloaded = server.state.config.read().await.clone();
    reloaded.providers[1].base_url = Some("http://127.0.0.1:10".to_string());
    apply_runtime_config_update(&server.state, reloaded)
        .await
        .expect("base_url change applies");
    let after_rebuild = server.state.free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")[0]
        .1
        .clone();
    assert!(
        !Arc::ptr_eq(&startup_catalog, &after_rebuild),
        "base_url change must rebuild the catalog sync"
    );
    let status = after_rebuild.status().await;
    assert_eq!(status.model_count, 0, "fresh sync starts with an empty cache");

    let _ = std::fs::remove_dir_all(&storage_dir);
}

/// Reload that REMOVES the preset provider drops its catalog sync,
/// and a static-key rotation rebuilds the sync (the bearer source
/// captured the old key at construction).
#[tokio::test]
async fn free_tier_catalog_removed_and_key_rotation_rebuilds() {
    let storage_dir = std::env::temp_dir().join(format!(
        "obey-gw-free-tier-remove-{}",
        uuid::Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&storage_dir).unwrap();
    let mut config = free_tier_reload_test_config(&storage_dir);
    config.providers.push(free_tier_catalog_test_provider(
        "kado-free",
        "kado",
        "http://127.0.0.1:9",
    ));

    let server = GatewayServer::new(config, None).await.unwrap();
    let startup_catalog = server.state.free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")[0]
        .1
        .clone();

    // Key rotation: static bearer fingerprint changed → rebuilt Arc.
    let mut reloaded = server.state.config.read().await.clone();
    reloaded.providers[1].resolved_api_key = Some("rotated-free-tier-token".to_string());
    apply_runtime_config_update(&server.state, reloaded)
        .await
        .expect("key rotation applies");
    let after_rotation = server.state.free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")[0]
        .1
        .clone();
    assert!(
        !Arc::ptr_eq(&startup_catalog, &after_rotation),
        "static-key rotation must rebuild the catalog sync"
    );

    // Provider removal: the catalog sync goes away with it.
    let mut reloaded = server.state.config.read().await.clone();
    reloaded.providers.remove(1);
    apply_runtime_config_update(&server.state, reloaded)
        .await
        .expect("provider removal applies");
    assert!(
        server
            .state
            .free_tier_catalogs
            .read()
            .expect("free-tier catalog lock poisoned")
            .is_empty(),
        "removed preset provider drops its catalog sync"
    );

    let _ = std::fs::remove_dir_all(&storage_dir);
}

// ---- gemini-model-catalog-discovery, task 4 gateway wiring ----------

    /// Gemini test provider fixture: config-only key, explicit base URL.
    fn gemini_catalog_test_provider(name: &str, base_url: &str) -> Provider {
        Provider {
            name: name.to_string(),
            provider_type: "gemini".to_string(),
            base_url: Some(base_url.to_string()),
            api_key_env: None,
            api_key_encrypted: None,
            api_secret_env: None,
            api_secret_encrypted: None,
            auth_method: None,
            resolved_api_key: Some("test-gemini-key".to_string()),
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
            memory: None,
            budget: None,
            manual_models: vec![],
            global_inference_profile: false,
            cross_region_inference: false,
            custom_vpc_endpoint: false,
            prompt_caching: false,
            compression: None,
            reasoning: true,
            codex_base_url_override: None,
            codex_model_override: None,
            instructions_override: None,
            max_rate_limit_cooldown_seconds: None,
            free_tier_preset: None,
        }
    }

    /// Isolated per-test SQLite paths (temp dir), mirroring the Copilot
    /// catalog wiring tests.
    fn gemini_catalog_test_config(base_dir: &std::path::Path) -> Config {
        let mut config = minimal_config();
        config.logging.database_path = base_dir.join("logs.db").to_string_lossy().into_owned();
        config.virtual_keys.database_path =
            base_dir.join("keys.db").to_string_lossy().into_owned();
        config
    }

    /// Catalog sync attached when a `gemini` provider is configured.
    #[tokio::test]
    async fn gemini_catalog_attached_when_provider_configured() {
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-gemini-catalog-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let mut config = gemini_catalog_test_config(&storage_dir);
        config.providers.push(gemini_catalog_test_provider(
            "gemini-test",
            "http://127.0.0.1:9",
        ));

        let server = GatewayServer::new(config, None).await.unwrap();
        let catalog = server.state.gemini_catalog.read().await;
        assert!(
            catalog.is_some(),
            "catalog attached when a gemini provider exists"
        );
        assert!(
            server.state.gemini_catalog_task.lock().await.is_some(),
            "background sync task handle retained for abort-on-rebuild"
        );

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// No `gemini` provider → no catalog (nothing to sync).
    #[tokio::test]
    async fn gemini_catalog_absent_without_gemini_provider() {
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-gemini-none-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let config = gemini_catalog_test_config(&storage_dir);

        let server = GatewayServer::new(config, None).await.unwrap();
        assert!(server.state.gemini_catalog.read().await.is_none());
        assert!(server.state.gemini_catalog_task.lock().await.is_none());

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// Reload that changes the gemini provider's base URL rebuilds the
    /// sync (a different `Arc`) with the new base URL.
    #[tokio::test]
    async fn gemini_catalog_rebuilds_when_provider_identity_changes() {
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-gemini-reload-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let mut config = gemini_catalog_test_config(&storage_dir);
        config.providers.push(gemini_catalog_test_provider(
            "gemini-test",
            "http://127.0.0.1:9",
        ));

        let server = GatewayServer::new(config, None).await.unwrap();
        let before = server.state.gemini_catalog.read().await.clone().unwrap();

        let mut reloaded = server.state.config.read().await.clone();
        let gemini = reloaded
            .providers
            .iter_mut()
            .find(|p| p.provider_type == "gemini")
            .unwrap();
        gemini.base_url = Some("http://127.0.0.1:10".to_string());
        apply_runtime_config_update(&server.state, reloaded)
            .await
            .expect("gemini base_url change applies");

        let after = server.state.gemini_catalog.read().await.clone().unwrap();
        assert!(
            !Arc::ptr_eq(&before, &after),
            "provider identity change must rebuild the catalog sync"
        );
        let status = after.status().await;
        assert_eq!(status.model_count, 0, "fresh sync starts with an empty cache");
        let task = server.state.gemini_catalog_task.lock().await;
        assert!(task.is_some(), "replacement background task spawned");

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// Unrelated reload (server timeout) keeps the SAME sync `Arc` so the
    /// fetched catalog cache survives.
    #[tokio::test]
    async fn gemini_catalog_kept_on_unrelated_reload() {
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-gemini-keep-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let mut config = gemini_catalog_test_config(&storage_dir);
        config.providers.push(gemini_catalog_test_provider(
            "gemini-test",
            "http://127.0.0.1:9",
        ));

        let server = GatewayServer::new(config, None).await.unwrap();
        let before = server.state.gemini_catalog.read().await.clone().unwrap();

        let mut reloaded = server.state.config.read().await.clone();
        reloaded.server.request_timeout_seconds += 5;
        apply_runtime_config_update(&server.state, reloaded)
            .await
            .expect("unrelated change applies");

        let after = server.state.gemini_catalog.read().await.clone().unwrap();
        assert!(
            Arc::ptr_eq(&before, &after),
            "unrelated reload must keep the existing catalog sync"
        );

        let _ = std::fs::remove_dir_all(&storage_dir);
    }

    /// Req 3.3: a reload that ADDS a `gemini` provider (previously
    /// none) attaches the catalog sync and spawns its background task.
    #[tokio::test]
    async fn gemini_catalog_added_by_reload() {
        let storage_dir = std::env::temp_dir().join(format!(
            "obey-gw-gemini-added-{}",
            uuid::Uuid::new_v4().simple()
        ));
        std::fs::create_dir_all(&storage_dir).unwrap();
        let config = gemini_catalog_test_config(&storage_dir);

        let server = GatewayServer::new(config, None).await.unwrap();
        assert!(
            server.state.gemini_catalog.read().await.is_none(),
            "no catalog before the provider exists"
        );
        assert!(server.state.gemini_catalog_task.lock().await.is_none());

        let mut reloaded = server.state.config.read().await.clone();
        reloaded
            .providers
            .push(gemini_catalog_test_provider("gemini-test", "http://127.0.0.1:9"));
        apply_runtime_config_update(&server.state, reloaded)
            .await
            .expect("adding a gemini provider applies");

        let catalog = server.state.gemini_catalog.read().await;
        assert!(
            catalog.is_some(),
            "adding a gemini provider attaches the catalog sync"
        );
        assert!(
            server.state.gemini_catalog_task.lock().await.is_some(),
            "background sync task spawned for the added provider"
        );

        let _ = std::fs::remove_dir_all(&storage_dir);
    }
}
