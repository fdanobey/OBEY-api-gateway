//! Model-catalog sync for `gemini` providers (spec
//! `gemini-model-catalog-discovery`, task 2; modeled on
//! [`crate::oauth::github_copilot::catalog::CopilotCatalogSync`], but
//! keyed on provider config instead of an OAuth session).
//!
//! [`GeminiCatalogSync`] fetches the paged
//! `GET {base_url}/v1beta/models` catalog via
//! [`crate::providers::gemini::fetch_gemini_models`] with the
//! provider's resolved API key, and caches the result on the same 24 h
//! TTL cadence as the Copilot catalog, checked on the shared
//! [`crate::oauth::lifecycle::REFRESH_TICK_INTERVAL`] tick. No new
//! scheduler is introduced.
//!
//! # Behavior
//!
//! * An empty `api_key` (provider without credentials) is a skip, not
//! a failure: no request is made and the status snapshot stays
//! untouched.
//! * On success the cache is replaced and
//! [`GeminiCatalogStatus::last_success_at`] / `model_count` updated.
//! * On failure the LAST known catalog keeps being served
//! ([`GeminiCatalogSync::enabled_models`] is never cleared by a
//! failure); [`GeminiCatalogStatus::fetch_failed`] is set with a
//! truncated, key-free error string for the admin status surface, and
//! the TTL-gated path backs off for [`FAILURE_BACKOFF_SECS`] before
//! retrying (an explicit [`GeminiCatalogSync::refresh_now`] bypasses
//! the backoff).
//!
//! # Never blocks startup or dispatch
//!
//! All network I/O lives in [`GeminiCatalogSync::refresh_now`] /
//! [`GeminiCatalogSync::refresh_if_due`], which only the spawned
//! background task (or an explicit admin-triggered call) awaits.
//! `enabled_models`/`status` are lock-only snapshot reads with no
//! network I/O.
//!
//! # Single-flight refreshes
//!
//! A `refresh_gate` mutex serializes the whole fetch+install sequence,
//! so the background tick and an admin-triggered refresh never run
//! concurrently (a stale failure can no longer land after a success).

use std::collections::HashMap;
use std::sync::Arc;
use std::time::SystemTime;

use tokio::sync::{Mutex, RwLock};
use tokio::task::JoinHandle;

use crate::oauth::lifecycle::REFRESH_TICK_INTERVAL;
use crate::providers::gemini::fetch_gemini_models;
use crate::providers::Model;

/// Catalog refresh TTL — the existing provider-catalog cadence
/// (mirrors the Copilot catalog's `CATALOG_TTL_SECS`, 24 h). A cached
/// catalog younger than this is served without a refetch; the
/// background tick retries after expiry (and after failures, since a
/// failed fetch does not bump the cached timestamp).
const CATALOG_TTL_SECS: u64 = 86_400;

/// Backoff after a failed fetch on the TTL-gated path: a failed
/// attempt younger than this suppresses the next automatic retry.
/// Explicit `refresh_now` calls bypass the backoff.
const FAILURE_BACKOFF_SECS: u64 = 900;

/// Cap on the recorded failure description (chars, not bytes).
const MAX_ERROR_CHARS: usize = 200;

/// Non-secret snapshot of the catalog state for the admin status
/// surface. Carries no API key material.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct GeminiCatalogStatus {
    /// Unix seconds of the last successful fetch; `None` when the
    /// catalog has never been fetched successfully.
    pub last_success_at: Option<u64>,
    /// Number of models currently served.
    pub model_count: usize,
    /// Warning flag: the most recent refresh attempt failed and the
    /// last known catalog is being served.
    pub fetch_failed: bool,
    /// Truncated, non-secret description of the last failure, when
    /// [`Self::fetch_failed`] is set.
    pub last_error: Option<String>,
}

impl Default for GeminiCatalogStatus {
    fn default() -> Self {
        Self {
            last_success_at: None,
            model_count: 0,
            fetch_failed: false,
            last_error: None,
        }
    }
}

/// Cached catalog state (last known good fetch).
#[derive(Debug, Clone)]
struct CachedCatalog {
    /// Fetched models mapped to the aggregation [`Model`] shape
    /// (`owned_by` = the provider's configured name).
    enabled_models: Vec<Model>,
    /// Unix seconds of the successful fetch.
    fetched_at: u64,
}

/// Model-catalog sync component for a config-keyed `gemini`
/// provider.
///
/// Holds the last-known catalog and a non-secret status snapshot; all
/// mutable state sits behind locks so snapshot reads never block on
/// network I/O (never blocks startup or dispatch).
pub struct GeminiCatalogSync {
    /// Provider name as configured (also the `owned_by` tag).
    provider_name: String,
    /// Provider base URL (the fetch appends `/v1beta/models`).
    base_url: String,
    /// Resolved provider API key; empty = sync disabled (skip, no
    /// request, no status change).
    api_key: String,
    /// Custom provider headers forwarded on catalog requests.
    custom_headers: HashMap<String, String>,
    http: reqwest::Client,
    cache: RwLock<Option<CachedCatalog>>,
    status: RwLock<GeminiCatalogStatus>,
    /// Unix seconds of the last FAILED attempt; gates the automatic
    /// (TTL-due) retry path for [`FAILURE_BACKOFF_SECS`]. Private —
    /// never serialized into the admin status surface.
    failed_attempt: RwLock<Option<u64>>,
    /// Single-flight gate: serializes refresh fetch+install so the
    /// background tick and an admin-triggered refresh never overlap.
    refresh_gate: Mutex<()>,
}

impl GeminiCatalogSync {
    /// Construct the catalog sync for one `gemini` provider. Nothing is
    /// fetched until the background task (or an explicit refresh call)
    /// runs.
    pub fn new(
        provider_name: String,
        base_url: String,
        api_key: String,
        custom_headers: HashMap<String, String>,
        http: reqwest::Client,
    ) -> Self {
        Self {
            provider_name,
            base_url,
            api_key,
            custom_headers,
            http,
            cache: RwLock::new(None),
            status: RwLock::new(GeminiCatalogStatus::default()),
            failed_attempt: RwLock::new(None),
            refresh_gate: Mutex::new(()),
        }
    }

    /// Provider name as configured; lets admin code verify the sync
    /// belongs to the requested provider.
    pub fn provider_name(&self) -> &str {
        &self.provider_name
    }

    /// Models from the last known catalog (feed for the `/v1/models`
    /// aggregation). Empty until a first successful fetch; lock-only —
    /// never performs network I/O and never blocks dispatch.
    pub async fn enabled_models(&self) -> Vec<Model> {
        self.cache
            .read()
            .await
            .as_ref()
            .map(|cached| cached.enabled_models.clone())
            .unwrap_or_default()
    }

    /// Non-secret status snapshot (lock-only clone).
    pub async fn status(&self) -> GeminiCatalogStatus {
        self.status.read().await.clone()
    }

    /// TTL-gated refresh on the existing provider-catalog cadence:
    /// a no-op while the cached catalog is younger than
    /// [`CATALOG_TTL_SECS`] or a failed attempt is still inside the
    /// [`FAILURE_BACKOFF_SECS`] backoff window; delegates to
    /// [`Self::refresh_now`] otherwise.
    pub async fn refresh_if_due(&self) {
        let fresh = {
            let cache = self.cache.read().await;
            cache.as_ref().is_some_and(|cached| {
                now_unix_secs().saturating_sub(cached.fetched_at) < CATALOG_TTL_SECS
            })
        };
        if fresh {
            return;
        }
        if self.in_failure_backoff().await {
            return;
        }
        self.refresh_now().await;
    }

    /// Fetch the catalog now (bypasses the TTL and the failure
    /// backoff). An empty API key is a skip, not a failure: no request
    /// is made and the status snapshot is left untouched.
    ///
    /// * Success → cache replaced, [`GeminiCatalogStatus`] updated.
    /// * Failure → last known catalog retained, `fetch_failed` set with
    /// a truncated error string (never containing the API key).
    ///
    /// Serialized by `refresh_gate` for the whole fetch+install, so a
    /// concurrent tick-triggered refresh cannot interleave.
    pub async fn refresh_now(&self) {
        if self.api_key.is_empty() {
            return;
        }

        let _gate = self.refresh_gate.lock().await;
        match fetch_gemini_models(
            &self.http,
            &self.base_url,
            &self.api_key,
            &self.custom_headers,
            &self.provider_name,
        )
        .await
        {
            Ok(models) => self.apply_fresh_catalog(models).await,
            Err(error) => self.record_failure(error).await,
        }
    }

    /// Is the last failed attempt still inside the backoff window?
    async fn in_failure_backoff(&self) -> bool {
        self.failed_attempt.read().await.is_some_and(|failed_at| {
            now_unix_secs().saturating_sub(failed_at) < FAILURE_BACKOFF_SECS
        })
    }

    /// Install a successfully fetched catalog: cache it, reset the
    /// failure flags in the status snapshot and clear the backoff.
    async fn apply_fresh_catalog(&self, enabled_models: Vec<Model>) {
        let now = now_unix_secs();
        let model_count = enabled_models.len();
        *self.cache.write().await = Some(CachedCatalog {
            enabled_models,
            fetched_at: now,
        });
        *self.failed_attempt.write().await = None;
        let mut status = self.status.write().await;
        status.last_success_at = Some(now);
        status.model_count = model_count;
        status.fetch_failed = false;
        status.last_error = None;
    }

    /// Record a fetch failure: the last known catalog stays cached,
    /// the warning flag lands in the status snapshot and the backoff
    /// window starts.
    async fn record_failure(&self, error: String) {
        let error = sanitize_error(&error, &self.api_key);
        tracing::warn!(
            provider = %self.provider_name,
            error = %error,
            "gemini: catalog fetch failed; serving last known catalog"
        );
        *self.failed_attempt.write().await = Some(now_unix_secs());
        let mut status = self.status.write().await;
        status.fetch_failed = true;
        status.last_error = Some(error);
    }

    /// Spawn the background sync task on the existing cadence
    /// machinery: an immediate post-start attempt (cheap because
    /// TTL-gated and skipped without an API key), then the shared
    /// [`REFRESH_TICK_INTERVAL`] tick calls [`Self::refresh_if_due`],
    /// mirroring the Copilot catalog's `spawn_background_sync` pattern.
    /// The returned handle lets the caller abort the task (shutdown
    /// wiring).
    pub fn spawn_background_sync(self: &Arc<Self>) -> JoinHandle<()> {
        let sync = Arc::clone(self);
        tokio::spawn(async move {
            // Prompt first attempt (no-op while unfetched/TTL-fresh).
            sync.refresh_if_due().await;
            let mut interval = tokio::time::interval(REFRESH_TICK_INTERVAL);
            // Consume the immediate first tick, mirroring the manager
            // refresh loops (full cadence before the next check).
            interval.tick().await;
            loop {
                interval.tick().await;
                sync.refresh_if_due().await;
            }
        })
    }
}

/// Cap the recorded failure description at [`MAX_ERROR_CHARS`] chars
/// (char-boundary safe) and scrub the raw API key if a transport
/// message ever echoes it back.
fn sanitize_error(error: &str, api_key: &str) -> String {
    let redacted = if api_key.is_empty() {
        error.to_string()
    } else {
        error.replace(api_key, "[redacted]")
    };
    redacted.chars().take(MAX_ERROR_CHARS).collect()
}

/// Current wall-clock time as seconds since the Unix epoch, clamped
/// at 0 (same helper as the Copilot catalog).
fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{header, method, path, query_param, query_param_is_missing};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().build().unwrap()
    }

    fn page_body(model: &str, next_token: Option<&str>) -> serde_json::Value {
        let mut body = serde_json::json!({
            "models": [
                {"name": format!("models/{model}"), "inputTokenLimit": 1000000, "outputTokenLimit": 8192}
            ]
        });
        if let Some(token) = next_token {
            body["nextPageToken"] = serde_json::json!(token);
        }
        body
    }

    /// Mount a two-page catalog: page 1 carries `nextPageToken = token`,
    /// page 2 answers requests carrying `pageToken = token`.
    async fn mount_paged_catalog(server: &MockServer, token: &str) {
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", "test-key"))
            .and(query_param("pageSize", "50"))
            .and(query_param_is_missing("pageToken"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(page_body("gemini-1.5-pro", Some(token))),
            )
            .expect(1)
            .mount(server)
            .await;

        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", "test-key"))
            .and(query_param("pageSize", "50"))
            .and(query_param("pageToken", token))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(page_body("gemini-2.0-flash", None)),
            )
            .expect(1)
            .mount(server)
            .await;
    }

    fn new_sync(server: &MockServer, api_key: &str) -> GeminiCatalogSync {
        GeminiCatalogSync::new(
            "gemini".to_string(),
            server.uri(),
            api_key.to_string(),
            HashMap::new(),
            test_client(),
        )
    }

    #[tokio::test]
    async fn first_refresh_populates_cache() {
        let server = MockServer::start().await;
        mount_paged_catalog(&server, "tok_2").await;

        let sync = new_sync(&server, "test-key");
        assert!(sync.enabled_models().await.is_empty());
        assert_eq!(
            sync.status().await,
            GeminiCatalogStatus::default(),
            "status starts at the all-empty default"
        );

        sync.refresh_now().await;

        let models = sync.enabled_models().await;
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["gemini-1.5-pro", "gemini-2.0-flash"]);
        assert!(
            models.iter().all(|m| m.owned_by == "gemini"),
            "owned_by must be the provider name"
        );

        let status = sync.status().await;
        assert!(status.last_success_at.is_some());
        assert!(!status.fetch_failed);
        assert_eq!(status.model_count, 2);
        assert_eq!(status.last_error, None);
    }

    #[tokio::test]
    async fn refresh_if_due_is_noop_within_ttl() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(page_body("gemini-1.5-pro", None)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let sync = new_sync(&server, "test-key");
        sync.refresh_now().await;
        let before = server.received_requests().await.unwrap().len();

        sync.refresh_if_due().await;

        let after = server.received_requests().await.unwrap().len();
        assert_eq!(before, after, "TTL-fresh catalog must not refetch");
    }

    #[tokio::test]
    async fn fetch_failure_keeps_last_known_catalog() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(page_body("gemini-1.5-pro", None)),
            )
            .expect(1)
            .mount(&server)
            .await;

        let sync = new_sync(&server, "test-key");
        sync.refresh_now().await;
        let before = sync.enabled_models().await;
        assert_eq!(before.len(), 1);

        // Swap the catalog endpoint to a 500; the success mock is spent
        // (expect(1) already satisfied), so the failure mock takes over.
        server.reset().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("upstream exploded test-key"))
            .expect(1)
            .mount(&server)
            .await;

        sync.refresh_now().await;

        let after = sync.enabled_models().await;
        assert_eq!(
            after.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            before.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
            "failure must retain the last known catalog"
        );

        let status = sync.status().await;
        assert!(status.fetch_failed);
        let error = status.last_error.expect("failure sets last_error");
        assert!(
            !error.contains("test-key"),
            "last_error must never contain the api key, got: {error}"
        );
        assert!(
            status.last_success_at.is_some(),
            "failure keeps the previous success timestamp"
        );
    }

    #[tokio::test]
    async fn empty_api_key_skips_fetch_entirely() {
        let server = MockServer::start().await;

        let sync = new_sync(&server, "");
        sync.refresh_now().await;
        sync.refresh_if_due().await;

        assert_eq!(
            server.received_requests().await.unwrap().len(),
            0,
            "empty api key must not produce any request"
        );
        assert_eq!(
            sync.status().await,
            GeminiCatalogStatus::default(),
            "skip leaves the status snapshot untouched (no fetch_failed)"
        );
        assert!(sync.enabled_models().await.is_empty());
    }

    #[tokio::test]
    async fn paged_fetch_requests_both_pages_with_page_token() {
        let server = MockServer::start().await;
        mount_paged_catalog(&server, "tok_2").await;

        let sync = new_sync(&server, "test-key");
        sync.refresh_now().await;

        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2, "both catalog pages must be requested");

        let first_query = received[0].url.query().expect("page 1 query");
        assert!(first_query.contains("pageSize=50"));
        assert!(
            !first_query.contains("pageToken"),
            "page 1 must not carry a pageToken"
        );

        let second_query = received[1].url.query().expect("page 2 query");
        assert!(
            second_query.contains("pageToken=tok_2"),
            "page 2 must carry the nextPageToken, got: {second_query}"
        );
    }

    /// A failed fetch starts the backoff window: the TTL-gated path
    /// performs NO new request while the failure is younger than
    /// `FAILURE_BACKOFF_SECS` (the immediate `refresh_if_due` here is
    /// well inside the 15-minute window).
    #[tokio::test]
    async fn failed_fetch_backs_off_before_retrying() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .respond_with(ResponseTemplate::new(500).set_body_string("upstream exploded"))
            .expect(1)
            .mount(&server)
            .await;

        let sync = new_sync(&server, "test-key");
        sync.refresh_now().await;

        let status = sync.status().await;
        assert!(status.fetch_failed, "failed refresh sets fetch_failed");
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "the failed refresh is the only request so far"
        );

        sync.refresh_if_due().await;

        assert_eq!(
            server.received_requests().await.unwrap().len(),
            1,
            "refresh_if_due inside the backoff window must not retry"
        );
        let status = sync.status().await;
        assert!(status.fetch_failed, "backoff skip keeps the failure flag");
    }
}
