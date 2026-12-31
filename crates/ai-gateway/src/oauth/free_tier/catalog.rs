//! Model-catalog sync for the free-tier presets (task 10 of the
//! `oauth-free-tier-stacking` spec).
//!
//! [`FreeTierCatalogSync`] mirrors the Copilot blueprint
//! ([`crate::oauth::github_copilot::catalog`]): one sync per preset,
//! fetching `GET {base_url}/models` on the existing provider-catalog
//! cadence (24 h [`CATALOG_TTL_SECS`] cache checked on the shared
//! [`crate::oauth::lifecycle::REFRESH_TICK_INTERVAL`] tick) and caching
//! the FREE subset of the response. Entries are filtered with the
//! preset's own [`FreeTierPreset::is_free_model`] predicate — paid
//! entries never enter the `/v1/models` aggregation.
//!
//! # Bearer source
//!
//! The blueprint resolves its bearer from the Copilot token manager on
//! every refresh; here the source is injected as [`BearerSource`]:
//! device-oauth presets resolve through the shared
//! [`FreeTierCredentialRegistry`] (which returns `None` while the
//! preset is unauthenticated — a SKIP, not a fetch failure; the
//! background tick simply retries after login), and API-token presets
//! carry the provider's resolved key. The sync itself handles auth
//! state via the bearer source returning `None`.
//!
//! # Never blocks startup or dispatch
//!
//! The constructor performs no network I/O; the initial fetch runs in
//! the spawned background tick ([`FreeTierCatalogSync::spawn_background_sync`]).
//! [`FreeTierCatalogSync::enabled_models`] / [`FreeTierCatalogSync::status`]
//! are lock-only snapshot reads.
//!
//! # No hard-coded fallback
//!
//! Empty until the first successful fetch — there is no bundled
//! fallback model list. A failed fetch keeps serving the last known
//! catalog and sets a `fetch_failed` flag; success clears it.

use std::sync::Arc;
use std::time::SystemTime;

use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use tokio::task::JoinHandle;

use super::presets::FreeTierPreset;
use super::registry::FreeTierCredentialRegistry;
use crate::oauth::lifecycle::REFRESH_TICK_INTERVAL;
use crate::providers::Model;

/// Catalog refresh TTL — the existing provider-catalog cadence,
/// matching `github_copilot::catalog::CATALOG_TTL_SECS` (24 h; that
/// constant is `pub(crate)` but its module is private to the Copilot
/// family, so the same value is pinned here). A cached catalog
/// younger than this is served without a refetch; the background tick
/// retries after expiry (and after failures, since a failed fetch does
/// not bump the cached timestamp).
pub const CATALOG_TTL_SECS: u64 = 86_400;

/// Where a preset's upstream Bearer comes from, resolved per refresh
/// (the blueprint's bearer-source pattern, generalized over the two
/// free-tier auth kinds).
#[derive(Clone)]
pub enum BearerSource {
    /// Device-oauth presets: the shared credential registry. Resolves
    /// `None` while the preset is unauthenticated/expired, which makes
    /// the refresh a skip — the sync handles auth state here.
    Registry(Arc<FreeTierCredentialRegistry>),
    /// API-token presets (Cloudflare Workers AI, Bazaar Link, Kado):
    /// the provider's resolved key. `None` when unresolvable — the
    /// refresh skips until a key is configured.
    Static(Option<String>),
}

impl BearerSource {
    /// Resolve the current Bearer for `preset`, or `None` to skip the
    /// refresh.
    async fn resolve(&self, preset: FreeTierPreset) -> Option<String> {
        match self {
            Self::Registry(registry) => registry.resolve_bearer(preset).await,
            Self::Static(key) => key.clone(),
        }
    }
}

impl std::fmt::Debug for BearerSource {
    /// Redacts the static key so accidental `{:?}` logging can never
    /// leak Bearer material.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Registry(_) => f.write_str("BearerSource::Registry(..)"),
            Self::Static(key) => f
                .debug_struct("BearerSource::Static")
                .field("key", &key.as_ref().map(|_| "<redacted>"))
                .finish(),
        }
    }
}

/// One entry of the `GET {base_url}/models` response (OpenAI-compatible
/// `data` array). Only `id` is modeled; unknown fields are ignored by
/// serde.
#[derive(Debug, Clone, Deserialize)]
pub struct FreeTierCatalogEntry {
    /// Model identifier as routed through the preset upstream.
    pub id: String,
    /// Optional creation timestamp (Unix seconds).
    #[serde(default)]
    pub created: Option<i64>,
}

impl FreeTierCatalogEntry {
    /// Map to the gateway's aggregated [`Model`] shape behind
    /// `/v1/models`, tagged with the provider name that carries the
    /// preset (the same `owned_by` association Copilot entries use).
    pub fn to_model(&self, owner: &str) -> Model {
        Model {
            id: self.id.clone(),
            object: "model".to_string(),
            owned_by: owner.to_string(),
            created: self.created,
            context_window: None,
            max_completion_tokens: None,
            supports_vision: false,
        }
    }
}

/// Wire shape of `GET {base_url}/models` (OpenAI-compatible `data`
/// array).
#[derive(Debug, Deserialize)]
struct FreeTierModelsResponse {
    #[serde(default)]
    data: Vec<FreeTierCatalogEntry>,
}

/// Cached catalog state (last known good fetch).
#[derive(Debug, Clone)]
struct CachedCatalog {
    /// All fetched entry ids (the `configured-models-absent`
    /// comparison domain: the fetched catalog, not only the free
    /// subset).
    all_ids: Vec<String>,
    /// Free-only entries mapped to the aggregation [`Model`] shape.
    enabled_models: Vec<Model>,
    /// Unix seconds of the successful fetch.
    fetched_at: u64,
}

/// Non-secret snapshot of the catalog state for the admin status card.
/// Carries no token material.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FreeTierCatalogStatus {
    /// Unix seconds of the last successful fetch; `None` when the
    /// catalog has never been fetched successfully.
    pub last_success_at: Option<u64>,
    /// Number of free models currently served.
    pub model_count: usize,
    /// Warning flag: the most recent refresh attempt failed and the
    /// last known catalog is being served.
    pub fetch_failed: bool,
    /// Truncated, non-secret description of the last failure, when
    /// [`Self::fetch_failed`] is set.
    pub last_error: Option<String>,
    /// `configured-models-absent` result: configured models absent
    /// from the fetched catalog (empty when all configured models are
    /// known or no explicit list is configured).
    pub missing_configured_models: Vec<String>,
}

impl Default for FreeTierCatalogStatus {
    fn default() -> Self {
        Self {
            last_success_at: None,
            model_count: 0,
            fetch_failed: false,
            last_error: None,
            missing_configured_models: Vec::new(),
        }
    }
}

/// Configured models absent from `catalog_ids` (exact id match), in
/// configured order — the `configured-models-absent` comparison shared
/// by the refresh path and the public accessor.
fn absent_configured(configured: &[String], catalog_ids: &[String]) -> Vec<String> {
    configured
        .iter()
        .filter(|model| !catalog_ids.iter().any(|id| id == *model))
        .cloned()
        .collect()
}

/// Fetch `GET {base_url}/models` with the preset Bearer.
///
/// Pure fetch — no caching, no state. Error strings carry only the
/// HTTP status / transport description, never the bearer token.
async fn fetch_catalog_entries(
    http: &reqwest::Client,
    bearer: &str,
    base_url: &str,
) -> Result<Vec<FreeTierCatalogEntry>, String> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let response = http
        .get(&url)
        .bearer_auth(bearer)
        .send()
        .await
        .map_err(|e| format!("catalog request failed: {e}"))?;
    let status = response.status();
    if !status.is_success() {
        return Err(format!("catalog endpoint returned HTTP {status}"));
    }
    let body: FreeTierModelsResponse = response
        .json()
        .await
        .map_err(|e| format!("catalog body parse failed: {e}"))?;
    Ok(body.data)
}

/// Model-catalog sync component for one free-tier preset.
///
/// Holds the last-known catalog and a non-secret status snapshot; all
/// mutable state sits behind `RwLock`s so snapshot reads never block on
/// network I/O (never blocks startup or dispatch).
pub struct FreeTierCatalogSync {
    preset: FreeTierPreset,
    /// Bearer source, resolved per refresh (see [`BearerSource`]).
    bearer: BearerSource,
    http: reqwest::Client,
    /// `base_url` the `/models` probe is issued against (preset default
    /// or the configured provider's effective base URL).
    base_url: String,
    /// `owned_by` tag for aggregated models (the provider's name).
    owner: String,
    cache: RwLock<Option<CachedCatalog>>,
    status: RwLock<FreeTierCatalogStatus>,
    /// Explicit models configured for the preset provider
    /// (`configured-models-absent` input), kept current by the gateway
    /// wiring.
    configured_models: RwLock<Vec<String>>,
}

impl FreeTierCatalogSync {
    /// Construct the catalog sync for `preset` with an explicit bearer
    /// source. Nothing is fetched until the background task (or an
    /// explicit refresh call) runs.
    pub fn new(
        preset: FreeTierPreset,
        bearer: BearerSource,
        http: reqwest::Client,
        base_url: String,
        owner: String,
    ) -> Self {
        Self {
            preset,
            bearer,
            http,
            base_url,
            owner,
            cache: RwLock::new(None),
            status: RwLock::new(FreeTierCatalogStatus::default()),
            configured_models: RwLock::new(Vec::new()),
        }
    }

    /// Construct with the credential registry as the bearer source
    /// (device-oauth presets — the Copilot blueprint's pattern).
    pub fn with_registry(
        preset: FreeTierPreset,
        registry: Arc<FreeTierCredentialRegistry>,
        http: reqwest::Client,
        base_url: String,
        owner: String,
    ) -> Self {
        Self::new(preset, BearerSource::Registry(registry), http, base_url, owner)
    }

    /// The preset this sync serves.
    pub fn preset(&self) -> FreeTierPreset {
        self.preset
    }

    /// Update the configured explicit models list (the
    /// `configured-models-absent` input; set by the gateway wiring and
    /// on hot-reload).
    pub async fn set_configured_models(&self, models: Vec<String>) {
        *self.configured_models.write().await = models;
    }

    /// TTL-gated refresh on the existing provider-catalog cadence: a
    /// no-op while the cached catalog is younger than
    /// [`CATALOG_TTL_SECS`]; delegates to [`Self::refresh_now`]
    /// otherwise. Skipped (not a failure) while the bearer source
    /// resolves no credential.
    pub async fn refresh_if_due(&self) {
        let fresh = {
            let cache = self.cache.read().await;
            cache
                .as_ref()
                .is_some_and(|cached| now_unix_secs().saturating_sub(cached.fetched_at) < CATALOG_TTL_SECS)
        };
        if fresh {
            return;
        }
        self.refresh_now().await;
    }

    /// Fetch the catalog now (bypasses the TTL; still a no-op while the
    /// bearer source resolves no credential — an unauthenticated or
    /// unconfigured preset is a skip, not a fetch failure).
    ///
    /// * Success → cache replaced, [`FreeTierCatalogStatus`] updated,
    /// `configured-models-absent` check re-evaluated.
    /// * Failure → last known catalog retained, `fetch_failed` set.
    pub async fn refresh_now(&self) {
        let bearer = match self.bearer.resolve(self.preset).await {
            Some(bearer) => bearer,
            None => return,
        };
        if self.base_url.trim().is_empty() {
            self.record_failure("no base url resolved for preset".to_string())
                .await;
            return;
        }

        match fetch_catalog_entries(&self.http, &bearer, &self.base_url).await {
            Ok(entries) => self.apply_fresh_catalog(entries).await,
            Err(error) => self.record_failure(error).await,
        }
    }

    /// Install a successfully fetched catalog: filter with the preset's
    /// `is_free_model` predicate, cache, and re-run the
    /// `configured-models-absent` check against the full fetched id
    /// set.
    async fn apply_fresh_catalog(&self, entries: Vec<FreeTierCatalogEntry>) {
        let now = now_unix_secs();
        let all_ids: Vec<String> = entries
            .iter()
            .filter(|entry| !entry.id.is_empty())
            .map(|entry| entry.id.clone())
            .collect();
        let enabled_models: Vec<Model> = entries
            .iter()
            .filter(|entry| !entry.id.is_empty() && self.preset.is_free_model(&entry.id))
            .map(|entry| entry.to_model(&self.owner))
            .collect();

        let configured = self.configured_models.read().await;
        let missing = absent_configured(&configured, &all_ids);
        drop(configured);
        if !missing.is_empty() {
            tracing::warn!(
                provider = %self.owner,
                preset = self.preset.wire_name(),
                missing_models = ?missing,
                "free-tier: configured models are absent from the fetched catalog"
            );
        }

        let model_count = enabled_models.len();
        *self.cache.write().await = Some(CachedCatalog {
            all_ids,
            enabled_models,
            fetched_at: now,
        });
        let mut status = self.status.write().await;
        status.last_success_at = Some(now);
        status.model_count = model_count;
        status.fetch_failed = false;
        status.last_error = None;
        status.missing_configured_models = missing;
    }

    /// Record a fetch failure: the last known catalog stays cached and
    /// the warning flag lands in the status snapshot.
    async fn record_failure(&self, error: String) {
        tracing::warn!(
            provider = %self.owner,
            preset = self.preset.wire_name(),
            error = %error,
            "free-tier: catalog fetch failed; serving last known catalog"
        );
        let mut status = self.status.write().await;
        status.fetch_failed = true;
        status.last_error = Some(error);
    }

    /// Free models from the last known catalog (the `/v1/models`
    /// aggregation feed). Empty until a first successful fetch;
    /// lock-only — never performs network I/O.
    pub async fn enabled_models(&self) -> Vec<Model> {
        self.cache
            .read()
            .await
            .as_ref()
            .map(|cached| cached.enabled_models.clone())
            .unwrap_or_default()
    }

    /// Non-secret status snapshot (warning flags for the admin card).
    pub async fn status(&self) -> FreeTierCatalogStatus {
        self.status.read().await.clone()
    }

    /// `configured-models-absent` warning: the subset of `configured`
    /// absent from the last fetched catalog (exact id match). Empty
    /// when no catalog has been fetched yet — never warn on an empty
    /// cache.
    pub async fn missing_configured_models(&self, configured: &[String]) -> Vec<String> {
        let cache = self.cache.read().await;
        match cache.as_ref() {
            Some(cached) => absent_configured(configured, &cached.all_ids),
            None => Vec::new(),
        }
    }

    /// Spawn the background sync task on the existing cadence
    /// machinery: an immediate post-start attempt (cheap because
    /// TTL-gated and skipped while no bearer resolves), then the shared
    /// [`REFRESH_TICK_INTERVAL`] tick calls [`Self::refresh_if_due`],
    /// mirroring the Copilot blueprint's `spawn_background_sync`.
    pub fn spawn_background_sync(self: &Arc<Self>) -> JoinHandle<()> {
        let sync = Arc::clone(self);
        tokio::spawn(async move {
            // Prompt first attempt (no-op while unauthenticated).
            sync.refresh_if_due().await;
            let mut interval = tokio::time::interval(REFRESH_TICK_INTERVAL);
            // Consume the immediate first tick (full cadence before the
            // next check), mirroring the blueprint.
            interval.tick().await;
            loop {
                interval.tick().await;
                sync.refresh_if_due().await;
            }
        })
    }
}

/// Current wall-clock time as seconds since the Unix epoch, clamped
/// at 0 (same helper as the blueprint).
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oauth::free_tier::device_grant::DeviceGrantEndpointSet;
    use crate::oauth::free_tier::kilo::{KiloEndpoints, KiloTokenManager};
    use crate::oauth::free_tier::orca_router::{OrcaRouterManager, ORCA_ROUTER_PUBLIC_CLIENT_ID};
    use crate::oauth::free_tier::registry::FreeTierCredentialRegistry;
    use crate::oauth::free_tier::store::{
        FreeTierCredentialStore, KiloStoredCredentials, OrcaRouterStoredCredentials,
    };
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    // ---- test scaffolding ---------------------------------------------

    fn unique_store_path(label: &str) -> std::path::PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        crate::secrets::test_support::shared_data_dir().join(format!(
            "free_tier_catalog_{label}_{n}.enc"
        ))
    }

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().build().unwrap()
    }

    fn kilo_registry() -> Arc<FreeTierCredentialRegistry> {
        let registry = FreeTierCredentialRegistry::new();
        registry.register_kilo(Arc::new(KiloTokenManager::with_endpoints(
            FreeTierCredentialStore::new(unique_store_path("kilo")),
            test_client(),
            KiloEndpoints::production(),
        )));
        Arc::new(registry)
    }

    /// Registry with a Kilo manager whose store already holds a valid
    /// access token, so `resolve_bearer` succeeds without a login
    /// round-trip.
    async fn authenticated_kilo_registry() -> Arc<FreeTierCredentialRegistry> {
        let store = FreeTierCredentialStore::new(unique_store_path("kilo_auth"));
        let now = now_unix_secs();
        store
            .save(&KiloStoredCredentials {
                client_id: "test-client".to_string(),
                access_token: "kilo-test-bearer".to_string(),
                refresh_token: String::new(),
                access_expires_at: now + 3600,
                refresh_expires_at: now + 7200,
                scope: "models".to_string(),
                updated_at: now,
            })
            .expect("seed kilo credentials");
        let manager = Arc::new(KiloTokenManager::with_endpoints(
            store,
            test_client(),
            KiloEndpoints::production(),
        ));
        // Prime the in-memory cache + session state from the seeded
        // store so `resolve_bearer` succeeds without a login.
        manager.load_existing_session().await.expect("load seeded session");
        let registry = FreeTierCredentialRegistry::new();
        registry.register_kilo(manager);
        Arc::new(registry)
    }

    /// Registry with an OrcaRouter manager holding a stored API key.
    async fn authenticated_orca_registry() -> Arc<FreeTierCredentialRegistry> {
        let store = FreeTierCredentialStore::new(unique_store_path("orca_auth"));
        store
            .save(&OrcaRouterStoredCredentials {
                api_key: "sk-orca-test-bearer".to_string(),
                user_id: None,
                scope: Some("free".to_string()),
                updated_at: now_unix_secs(),
            })
            .expect("seed orca credentials");
        let manager = Arc::new(OrcaRouterManager::new(
            store,
            DeviceGrantEndpointSet {
                device_code_url: "http://127.0.0.1:9/v1/auth/device".to_string(),
                token_url: "http://127.0.0.1:9/v1/auth/token".to_string(),
                client_id: ORCA_ROUTER_PUBLIC_CLIENT_ID.to_string(),
                scope: String::new(),
            },
            test_client(),
        ));
        manager.load_existing_session().await.expect("load seeded session");
        let registry = FreeTierCredentialRegistry::new();
        registry.register_orca_router(manager);
        Arc::new(registry)
    }

    fn models_mock(body: serde_json::Value) -> Mock {
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(body))
    }

    async fn count_models_requests(server: &MockServer) -> usize {
        server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .filter(|r| r.url.path() == "/models")
            .count()
    }

    /// Kilo-shaped catalog: one `:free` model, the `kilo-auto/free`
    /// alias, and paid models that must be filtered out.
    fn kilo_catalog_body() -> serde_json::Value {
        serde_json::json!({
            "data": [
                { "id": "qwen/qwen3-32b:free", "created": 1_700_000_000 },
                { "id": "kilo-auto/free" },
                { "id": "anthropic/claude-sonnet-4", "created": 1_700_000_001 },
                { "id": "openai/gpt-5" }
            ]
        })
    }

    /// Build a sync driven by the registry (device-oauth pattern).
    fn registry_sync(
        preset: FreeTierPreset,
        registry: Arc<FreeTierCredentialRegistry>,
        base_url: String,
        owner: &str,
    ) -> FreeTierCatalogSync {
        FreeTierCatalogSync::with_registry(preset, registry, test_client(), base_url, owner.to_string())
    }

    // ---- fetch + per-preset filtering ---------------------------------

    #[tokio::test]
    async fn kilo_catalog_keeps_only_free_models() {
        let server = MockServer::start().await;
        models_mock(kilo_catalog_body()).expect(1).mount(&server).await;

        let sync = registry_sync(
            FreeTierPreset::Kilo,
            authenticated_kilo_registry().await,
            server.uri(),
            "kilo-free",
        );
        sync.refresh_now().await;

        let models = sync.enabled_models().await;
        assert_eq!(
            models.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            vec!["qwen/qwen3-32b:free", "kilo-auto/free"],
            "paid kilo entries must be filtered out"
        );
        assert_eq!(models[0].owned_by, "kilo-free");
        assert_eq!(models[0].created, Some(1_700_000_000));

        let status = sync.status().await;
        assert!(!status.fetch_failed);
        assert_eq!(status.model_count, 2);
        assert!(status.last_success_at.is_some());

        // The fetch carried the preset Bearer resolved per refresh via
        // the registry.
        let requests: Vec<_> = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .filter(|r| r.url.path() == "/models")
            .collect();
        assert_eq!(requests.len(), 1);
        let auth = requests[0]
            .headers
            .get("authorization")
            .and_then(|v| v.to_str().ok())
            .expect("authorization header present");
        assert_eq!(auth, "Bearer kilo-test-bearer");

        // Existing cadence: a second TTL-gated refresh is a no-op.
        sync.refresh_if_due().await;
        assert_eq!(count_models_requests(&server).await, 1);
    }

    #[tokio::test]
    async fn orca_router_catalog_keeps_only_free_models() {
        let server = MockServer::start().await;
        models_mock(serde_json::json!({
            "data": [
                { "id": "moonshotai/kimi-k2-free" },
                { "id": "orcarouter/free" },
                { "id": "openai/gpt-5" }
            ]
        }))
        .expect(1)
        .mount(&server)
        .await;

        let sync = registry_sync(
            FreeTierPreset::OrcaRouter,
            authenticated_orca_registry().await,
            server.uri(),
            "orca-free",
        );
        sync.refresh_now().await;

        assert_eq!(
            sync.enabled_models()
                .await
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>(),
            vec!["moonshotai/kimi-k2-free", "orcarouter/free"],
            "only -free / orcarouter-free entries survive the orca filter"
        );
        let auth = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/models")
            .and_then(|r| {
                r.headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string)
            })
            .expect("catalog request with bearer");
        assert_eq!(auth, "Bearer sk-orca-test-bearer");
    }

    #[tokio::test]
    async fn api_token_preset_fetches_with_its_static_bearer() {
        let server = MockServer::start().await;
        models_mock(serde_json::json!({
            "data": [ { "id": "kado/model-a" }, { "id": "other/model-b" } ]
        }))
        .expect(1)
        .mount(&server)
        .await;

        // Kado serves every model free; the bearer is the provider's
        // resolved API token.
        let sync = FreeTierCatalogSync::new(
            FreeTierPreset::Kado,
            BearerSource::Static(Some("kado-test-token".to_string())),
            test_client(),
            server.uri(),
            "kado-free".to_string(),
        );
        sync.refresh_now().await;

        assert_eq!(
            sync.enabled_models()
                .await
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>(),
            vec!["kado/model-a", "other/model-b"],
            "kado has no per-model filter beyond the non-empty id"
        );
        let auth = server
            .received_requests()
            .await
            .unwrap()
            .into_iter()
            .find(|r| r.url.path() == "/models")
            .and_then(|r| {
                r.headers
                    .get("authorization")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_string)
            })
            .expect("catalog request with bearer");
        assert_eq!(auth, "Bearer kado-test-token");
    }

    // ---- empty until fetched / unauthenticated skip -------------------

    #[tokio::test]
    async fn empty_until_first_fetch_and_unauthenticated_presets_never_fetch() {
        let server = MockServer::start().await;
        models_mock(kilo_catalog_body()).mount(&server).await;

        // Unauthenticated preset: the registry resolves no bearer.
        let sync = registry_sync(
            FreeTierPreset::Kilo,
            kilo_registry(),
            server.uri(),
            "kilo-free",
        );

        // Empty BEFORE any fetch — no hard-coded fallback list.
        assert!(sync.enabled_models().await.is_empty());
        assert_eq!(sync.status().await.model_count, 0);

        sync.refresh_now().await;
        sync.refresh_if_due().await;

        assert_eq!(
            count_models_requests(&server).await,
            0,
            "unauthenticated preset must not fetch the catalog"
        );
        assert!(sync.enabled_models().await.is_empty());
        let status = sync.status().await;
        assert!(!status.fetch_failed, "skip is not a fetch failure");
        assert!(status.last_success_at.is_none());
    }

    #[tokio::test]
    async fn api_token_presets_resolve_no_bearer_and_skip_catalog_fetches() {
        let server = MockServer::start().await;
        models_mock(kilo_catalog_body()).mount(&server).await;

        // A Kado sync whose registry has no manager for the preset:
        // the bearer source is None and the refresh must skip.
        let sync = registry_sync(
            FreeTierPreset::Kado,
            kilo_registry(),
            server.uri(),
            "kado-free",
        );
        sync.refresh_now().await;
        assert_eq!(count_models_requests(&server).await, 0);
        assert!(sync.enabled_models().await.is_empty());
        assert!(!sync.status().await.fetch_failed);
    }

    // ---- last-known-good + fetch_failed flag --------------------------

    #[tokio::test]
    async fn fetch_failure_retains_last_known_catalog_and_sets_warning() {
        let server = MockServer::start().await;

        // wiremock matches the earliest mounted mock first: the success
        // mock serves exactly one request, then the 500 takes over.
        models_mock(kilo_catalog_body())
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .mount(&server)
            .await;

        let sync = registry_sync(
            FreeTierPreset::Kilo,
            authenticated_kilo_registry().await,
            server.uri(),
            "kilo-free",
        );

        // Phase 1: successful fetch populates the cache.
        sync.refresh_now().await;
        assert_eq!(sync.enabled_models().await.len(), 2);
        assert!(!sync.status().await.fetch_failed);

        // Phase 2: failing fetch keeps the last known catalog and sets
        // the warning flag.
        sync.refresh_now().await;
        assert_eq!(
            sync.enabled_models()
                .await
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>(),
            vec!["qwen/qwen3-32b:free", "kilo-auto/free"],
            "last known catalog must keep being served on failure"
        );
        let status = sync.status().await;
        assert!(status.fetch_failed, "warning flag must be set on failure");
        assert!(status
            .last_error
            .as_deref()
            .is_some_and(|e| e.contains("500")));
        assert_eq!(status.model_count, 2);
        assert!(status.last_success_at.is_some());
    }

    #[tokio::test]
    async fn successful_fetch_after_failure_clears_the_warning_flag() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("boom"))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        models_mock(kilo_catalog_body()).expect(1).mount(&server).await;

        let sync = registry_sync(
            FreeTierPreset::Kilo,
            authenticated_kilo_registry().await,
            server.uri(),
            "kilo-free",
        );
        sync.refresh_now().await;
        assert!(sync.status().await.fetch_failed);

        sync.refresh_now().await;
        let status = sync.status().await;
        assert!(!status.fetch_failed, "success clears the flag");
        assert!(status.last_error.is_none());
        assert_eq!(status.model_count, 2);
    }

    // ---- configured-models-absent warning -----------------------------

    #[tokio::test]
    async fn missing_configured_models_warns_against_the_fetched_catalog() {
        let server = MockServer::start().await;
        models_mock(serde_json::json!({
            "data": [
                { "id": "qwen/qwen3-32b:free" },
                { "id": "anthropic/claude-sonnet-4" }
            ]
        }))
        .expect(1)
        .mount(&server)
        .await;

        let sync = registry_sync(
            FreeTierPreset::Kilo,
            authenticated_kilo_registry().await,
            server.uri(),
            "kilo-free",
        );
        sync.set_configured_models(vec![
            "qwen/qwen3-32b:free".to_string(),
            "ghost-model:free".to_string(),
            // Present in the catalog even though it is NOT free — the
            // comparison domain is the fetched catalog, not the free
            // subset, so this one does not warn.
            "anthropic/claude-sonnet-4".to_string(),
        ])
        .await;
        sync.refresh_now().await;

        let status = sync.status().await;
        assert_eq!(
            status.missing_configured_models,
            vec!["ghost-model:free".to_string()],
            "only configured models absent from the fetched catalog warn"
        );

        // Direct accessor form against the fetched catalog.
        assert_eq!(
            sync.missing_configured_models(&[
                "qwen/qwen3-32b:free".to_string(),
                "ghost-model:free".to_string(),
            ])
            .await,
            vec!["ghost-model:free".to_string()]
        );
    }

    #[tokio::test]
    async fn missing_configured_models_is_empty_before_the_first_fetch() {
        let sync = registry_sync(
            FreeTierPreset::Kilo,
            kilo_registry(),
            "http://127.0.0.1:9".to_string(),
            "kilo-free",
        );
        // Never warn on an empty cache — nothing to compare against.
        assert!(sync
            .missing_configured_models(&["any-model:free".to_string()])
            .await
            .is_empty());
    }

    #[test]
    fn bearer_source_debug_redacts_the_static_key() {
        let rendered = format!(
            "{:?}",
            BearerSource::Static(Some("sk-orca-secret-123".to_string()))
        );
        assert!(!rendered.contains("sk-orca-secret-123"));
        assert!(rendered.contains("<redacted>"));
    }
}
