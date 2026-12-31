//! Credential registry for the OAuth-capable free-tier presets (task 7
//! of the `oauth-free-tier-stacking` spec).
//!
//! [`FreeTierCredentialRegistry`] is a thin, Arc-shared lookup over the
//! per-preset credential managers ([`KiloTokenManager`],
//! [`OrcaRouterManager`]) and their per-preset [`UsageTracker`] slots.
//! The registry is keyed by [`FreeTierPreset`], which makes the
//! "one provider per preset" invariant structural: a preset maps to at
//! most one manager slot and one usage-tracker slot, and a
//! re-registration of the same preset replaces the previous manager
//! (last-wins) instead of adding a second provider.
//!
//! The registry owns no lifecycle logic: managers are constructed at
//! startup (with their injected stores/endpoints) and handed in via
//! [`FreeTierCredentialRegistry::register_kilo`] /
//! [`FreeTierCredentialRegistry::register_orca_router`]. API-token
//! presets (Cloudflare Workers AI, Bazaar Link, Kado) authenticate with
//! regular provider secrets and have no manager slot; they DO have a
//! usage-tracker slot (Req 7.1/8.2/8.3) so their quota rejections and
//! rate-limit windows are recorded and served by `/usage` like any
//! other preset.
//!
//! Lock discipline: the single interior lock is a `std::sync::RwLock`
//! (registry mutation is rare — startup wiring and config reload). No
//! guard is ever held across an `.await`: every async method clones
//! the `Arc` it needs out of the guard and drops the guard before the
//! first await point.

use std::sync::{Arc, RwLock as StdRwLock};

use super::kilo::{KiloSessionState, KiloTokenManager};
use super::orca_router::{OrcaRouterManager, OrcaSessionState};
use super::presets::FreeTierPreset;
use crate::oauth::error::OAuthError;
use crate::oauth::usage_tracker::UsageTracker;

/// Unified, non-secret session state for a free-tier preset, consumed
/// by the admin status endpoint and router eligibility checks.
///
/// Maps the Kilo and OrcaRouter managers' state machines into one
/// shape: [`FreeTierSessionState::NotConfigured`] reports a missing
/// manager (preset wired into config but no OAuth login plumbing),
/// `Authenticated` carries the readiness flag (Kilo's model-list
/// probe) and, when known, the access-token expiry as a Unix timestamp
/// in seconds. Serialized with a `state` tag like the manager-native
/// enums; never carries token material.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase", tag = "state")]
pub enum FreeTierSessionState {
    /// No manager registered for this preset.
    NotConfigured,
    /// No stored credentials; the user has not logged in.
    Unauthenticated,
    /// A device-grant login is in flight (user code issued).
    Pending,
    /// Credential held and used as the upstream Bearer. `ready` is the
    /// Kilo readiness-probe outcome (`true` for OrcaRouter, whose key
    /// has no separate probe); `expires_at` is the access-token expiry
    /// as a Unix timestamp in seconds, when the manager tracks one.
    Authenticated {
        /// Whether the credential passed its readiness probe.
        ready: bool,
        /// Access-token expiry (Unix seconds), when tracked.
        expires_at: Option<u64>,
    },
    /// The upstream rejected the credential (401/403); re-login is
    /// required. The encrypted store may still be retained by the
    /// manager for a refresh/re-login retry.
    NeedsRelogin,
    /// The credential chain is dead (Kilo: `invalid_grant` on refresh
    /// or expired token with no usable refresh token); re-login
    /// required.
    Expired,
}

/// Per-preset manager and usage-tracker slots. Tracker slots exist
/// for ALL five presets (Req 7.1/8.2/8.3): API-token presets carry
/// traffic too, so their quota rejections and rate-limit windows must
/// land somewhere the `/usage` endpoint can serve.
#[derive(Default)]
struct RegistrySlots {
kilo: Option<Arc<KiloTokenManager>>,
orca_router: Option<Arc<OrcaRouterManager>>,
kilo_usage: Option<Arc<UsageTracker>>,
orca_usage: Option<Arc<UsageTracker>>,
cloudflare_usage: Option<Arc<UsageTracker>>,
bazaarlink_usage: Option<Arc<UsageTracker>>,
kado_usage: Option<Arc<UsageTracker>>,
}

/// Unified, non-secret view of a device-grant login start (or dedupe)
/// for the admin login endpoint. Both device-oauth managers return
/// manager-native `LoginStart` values with identical shapes; this type
/// unifies them per preset so the admin layer never matches on the
/// concrete manager. Never carries token material.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FreeTierLoginStart {
    /// A fresh device flow was started; the poll task is in flight.
    Started(FreeTierLoginPrompt),
    /// A login was already in flight; the SAME verification URL and
    /// user code are returned without starting a second flow.
    InFlight(FreeTierLoginPrompt),
}

/// Non-secret prompt fields the human user must see.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FreeTierLoginPrompt {
    /// URL the user visits to approve the request.
    pub verification_uri: String,
    /// Short code the user types at the verification URL.
    pub user_code: String,
    /// Device-code lifetime in seconds (for UI countdowns).
    pub expires_in: u64,
}

/// Thin lookup registry over the OAuth-capable free-tier credential
/// managers and their per-preset usage trackers. See the module docs.
#[derive(Default)]
pub struct FreeTierCredentialRegistry {
    slots: StdRwLock<RegistrySlots>,
}

impl FreeTierCredentialRegistry {
    /// An empty registry; managers are handed in via the `register_*`
    /// methods during startup wiring.
    pub fn new() -> Self {
        Self {
            slots: StdRwLock::new(RegistrySlots::default()),
        }
    }

    /// Register (or replace) the Kilo credential manager.
    pub fn register_kilo(&self, manager: Arc<KiloTokenManager>) {
        self.slots.write().expect("registry lock poisoned").kilo = Some(manager);
    }

    /// Register (or replace) the OrcaRouter credential manager.
    pub fn register_orca_router(&self, manager: Arc<OrcaRouterManager>) {
        self.slots
            .write()
            .expect("registry lock poisoned")
            .orca_router = Some(manager);
    }

/// Register the usage tracker for a preset — any of the five (Req
/// 7.1/8.2/8.3). Returns `true` when a slot exists for `preset` (always
/// `true` for a known [`FreeTierPreset`]; the bool is kept for the
/// wiring call sites' existing shape).
pub fn register_usage_tracker(
&self,
preset: FreeTierPreset,
tracker: Arc<UsageTracker>,
) -> bool {
let mut slots = self.slots.write().expect("registry lock poisoned");
match preset {
FreeTierPreset::Kilo => {
slots.kilo_usage = Some(tracker);
true
}
FreeTierPreset::OrcaRouter => {
slots.orca_usage = Some(tracker);
true
}
FreeTierPreset::CloudflareWorkersAi => {
slots.cloudflare_usage = Some(tracker);
true
}
FreeTierPreset::BazaarLink => {
slots.bazaarlink_usage = Some(tracker);
true
}
FreeTierPreset::Kado => {
slots.kado_usage = Some(tracker);
true
}
}
}

/// The usage tracker registered for `preset`, when one was registered
/// at wiring time. `None` when the preset has no tracker slot yet
/// (never registered).
pub fn usage_tracker(&self, preset: FreeTierPreset) -> Option<Arc<UsageTracker>> {
let slots = self.slots.read().expect("registry lock poisoned");
match preset {
FreeTierPreset::Kilo => slots.kilo_usage.clone(),
FreeTierPreset::OrcaRouter => slots.orca_usage.clone(),
FreeTierPreset::CloudflareWorkersAi => slots.cloudflare_usage.clone(),
FreeTierPreset::BazaarLink => slots.bazaarlink_usage.clone(),
FreeTierPreset::Kado => slots.kado_usage.clone(),
}
}

    /// Resolve the upstream Bearer credential for a preset.
    ///
    /// Kilo delegates to the manager's `get_access_token` (its inline
    /// refresh-once is inside the manager); OrcaRouter to its
    /// `get_api_key`. `None` when the manager is missing or the
    /// session is unauthenticated/pending/expired/needs-relogin.
    pub async fn resolve_bearer(&self, preset: FreeTierPreset) -> Option<String> {
        match preset {
            FreeTierPreset::Kilo => {
                let manager = self.kilo_manager()?;
                manager.get_access_token().await
            }
            FreeTierPreset::OrcaRouter => {
                let manager = self.orca_router_manager()?;
                manager.get_api_key().await
            }
            FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
                None
            }
        }
    }

    /// Unified session state for a preset (see
    /// [`FreeTierSessionState`]).
    pub async fn session_state(&self, preset: FreeTierPreset) -> FreeTierSessionState {
        match preset {
            FreeTierPreset::Kilo => match self.kilo_manager() {
                None => FreeTierSessionState::NotConfigured,
                Some(manager) => match manager.session_state().await {
                    KiloSessionState::Unauthenticated => FreeTierSessionState::Unauthenticated,
                    KiloSessionState::Pending => FreeTierSessionState::Pending,
                    KiloSessionState::Authenticated {
                        expires_at,
                        ready,
                    } => FreeTierSessionState::Authenticated {
                        ready,
                        expires_at: Some(expires_at),
                    },
                    KiloSessionState::Expired => FreeTierSessionState::Expired,
                    KiloSessionState::NeedsRelogin => FreeTierSessionState::NeedsRelogin,
                },
            },
            FreeTierPreset::OrcaRouter => match self.orca_router_manager() {
                None => FreeTierSessionState::NotConfigured,
                Some(manager) => match manager.session_state().await {
                    OrcaSessionState::Unauthenticated => FreeTierSessionState::Unauthenticated,
                    OrcaSessionState::Pending => FreeTierSessionState::Pending,
                    OrcaSessionState::Authenticated => FreeTierSessionState::Authenticated {
                        ready: true,
                        expires_at: None,
                    },
                    OrcaSessionState::NeedsRelogin => FreeTierSessionState::NeedsRelogin,
                },
            },
            // API-token presets have no OAuth session to report.
            FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
                FreeTierSessionState::NotConfigured
            }
        }
    }

/// The last terminal login error for a device-oauth preset, surfaced by
/// the admin status endpoint (Req 2.5/3.3). Mirrors the managers'
/// `last_login_error()`: already scrubbed by the device-grant layer
/// (`scrub_secrets` + truncation) and never carries token material.
/// `None` for API-token presets, a missing manager, or no failed login.
pub async fn last_login_error(&self, preset: FreeTierPreset) -> Option<String> {
match preset {
FreeTierPreset::Kilo => {
let manager = self.kilo_manager()?;
manager.last_login_error().await
}
FreeTierPreset::OrcaRouter => {
let manager = self.orca_router_manager()?;
manager.last_login_error().await
}
FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
None
}
}
}

/// Force an immediate Kilo token refresh (router 401-rescue hook).
///
/// `false` for OrcaRouter (no refresh machinery — its key does not
/// expire) and for a missing manager.
pub async fn force_refresh(&self, preset: FreeTierPreset) -> bool {
        match preset {
            FreeTierPreset::Kilo => match self.kilo_manager() {
                Some(manager) => manager.force_refresh().await.is_some(),
                None => false,
            },
            FreeTierPreset::OrcaRouter => false,
            FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
                false
            }
        }
    }

    /// Flag the preset's session for re-login after an upstream 401/403
/// (router rescue hook, task 8). Kilo keeps its store and lands in
/// `NeedsRelogin` (the refresh chain may still recover);
/// OrcaRouter's encrypted key is retained on disk while dispatch
/// stays gated off. No-op for API-token presets or a missing manager.
pub async fn mark_relogin_required(&self, preset: FreeTierPreset) {
match preset {
FreeTierPreset::Kilo => {
if let Some(manager) = self.kilo_manager() {
manager.mark_needs_relogin().await;
}
}
FreeTierPreset::OrcaRouter => {
if let Some(manager) = self.orca_router_manager() {
manager.mark_relogin_required().await;
}
}
FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {}
}
}

/// Log a preset out: cancel any in-flight login, wipe the
    /// manager's credentials (the managers' `complete_logout` includes
    /// the login cancellation and, for Kilo, the refresh-loop stop),
    /// and clear the preset's usage tracker so a stale pre-logout
    /// snapshot never lingers for the next session.
    pub async fn logout(&self, preset: FreeTierPreset) {
        let logout_error = match preset {
            FreeTierPreset::Kilo => match self.kilo_manager() {
                Some(manager) => manager.complete_logout().await.err(),
                None => None,
            },
            FreeTierPreset::OrcaRouter => match self.orca_router_manager() {
                Some(manager) => manager.complete_logout().await.err(),
                None => None,
            },
            FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
                None
            }
        };
        if let Some(e) = logout_error {
            tracing::warn!(
                error = %e,
                preset = preset.wire_name(),
                "free-tier: logout could not wipe the credential store"
            );
        }
        if let Some(tracker) = self.usage_tracker(preset) {
            tracker.clear().await;
        }
    }

/// Start a device-grant login for a device-oauth preset (admin login
/// endpoint). Thin passthrough to the preset's manager; API-token
/// presets and presets without a registered manager return `None`
/// (nothing is ever started for them). Only the device-grant issuance
/// round-trip is awaited (bounded by the manager's 5 s timeouts).
pub async fn start_login(&self, preset: FreeTierPreset) -> Option<Result<FreeTierLoginStart, OAuthError>> {
    match preset {
        FreeTierPreset::Kilo => {
            let manager = self.kilo_manager()?;
            Some(
                manager
                    .start_login()
                    .await
                    .map(map_kilo_login_start),
            )
        }
        FreeTierPreset::OrcaRouter => {
            let manager = self.orca_router_manager()?;
            Some(
                manager
                    .start_login()
                    .await
                    .map(map_orca_login_start),
            )
        }
        FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
            None
        }
    }
}

/// Cancel an in-flight device-grant login (admin cancel endpoint).
/// Idempotent; no-op for API-token presets or a missing manager.
pub async fn cancel_login(&self, preset: FreeTierPreset) {
    match preset {
        FreeTierPreset::Kilo => {
            if let Some(manager) = self.kilo_manager() {
                manager.cancel_login().await;
            }
        }
        FreeTierPreset::OrcaRouter => {
            if let Some(manager) = self.orca_router_manager() {
                manager.cancel_login().await;
            }
        }
        FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {}
    }
}

/// Clone the Kilo manager out of the lock; the guard is dropped
/// before any await in the callers.
fn kilo_manager(&self) -> Option<Arc<KiloTokenManager>> {
    self.slots.read().expect("registry lock poisoned").kilo.clone()
}

/// Clone the OrcaRouter manager out of the lock; the guard is
/// dropped before any await in the callers.
fn orca_router_manager(&self) -> Option<Arc<OrcaRouterManager>> {
self.slots
.read()
.expect("registry lock poisoned")
.orca_router
.clone()
}
}

/// Map the Kilo manager's native login-start shape onto the unified
/// registry view.
fn map_kilo_login_start(start: super::kilo::LoginStart) -> FreeTierLoginStart {
    match start {
        super::kilo::LoginStart::Started(prompt) => FreeTierLoginStart::Started(FreeTierLoginPrompt {
            verification_uri: prompt.verification_uri,
            user_code: prompt.user_code,
            expires_in: prompt.expires_in,
        }),
        super::kilo::LoginStart::InFlight(prompt) => {
            FreeTierLoginStart::InFlight(FreeTierLoginPrompt {
                verification_uri: prompt.verification_uri,
                user_code: prompt.user_code,
                expires_in: prompt.expires_in,
            })
        }
    }
}

/// Map the OrcaRouter manager's native login-start shape onto the
/// unified registry view.
fn map_orca_login_start(start: super::orca_router::LoginStart) -> FreeTierLoginStart {
    match start {
        super::orca_router::LoginStart::Started(prompt) => {
            FreeTierLoginStart::Started(FreeTierLoginPrompt {
                verification_uri: prompt.verification_uri,
                user_code: prompt.user_code,
                expires_in: prompt.expires_in,
            })
        }
        super::orca_router::LoginStart::InFlight(prompt) => {
            FreeTierLoginStart::InFlight(FreeTierLoginPrompt {
                verification_uri: prompt.verification_uri,
                user_code: prompt.user_code,
                expires_in: prompt.expires_in,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::kilo::KiloEndpoints;
    use super::super::store::{
        FreeTierCredentialStore, KiloStoredCredentials, OrcaRouterStoredCredentials,
    };
    use super::super::orca_router::production_endpoints;
    use crate::secrets::test_support::shared_data_dir;
    use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

    static STORE_COUNTER: AtomicU64 = AtomicU64::new(0);

    /// Unique store file per test inside the shared per-process
    /// secrets directory (master key pre-created), matching the
    /// sibling managers' hermetic-store pattern.
    fn unique_store_path(label: &str) -> std::path::PathBuf {
        let n = STORE_COUNTER.fetch_add(1, AtomicOrdering::SeqCst);
        shared_data_dir().join(format!("free_tier_registry_{label}_{n}.enc"))
    }

    fn kilo_manager() -> Arc<KiloTokenManager> {
        let store = FreeTierCredentialStore::<KiloStoredCredentials>::new(unique_store_path("kilo"));
        Arc::new(KiloTokenManager::with_endpoints(
            store,
            reqwest::Client::new(),
            KiloEndpoints::production(),
        ))
    }

    fn orca_manager() -> Arc<OrcaRouterManager> {
        let store =
            FreeTierCredentialStore::<OrcaRouterStoredCredentials>::new(unique_store_path("orca"));
        Arc::new(OrcaRouterManager::new(
            store,
            production_endpoints(),
            reqwest::Client::new(),
        ))
    }

    #[tokio::test]
    async fn missing_managers_report_not_configured_and_no_bearer() {
        let registry = FreeTierCredentialRegistry::new();
        assert_eq!(registry.resolve_bearer(FreeTierPreset::Kilo).await, None);
        assert_eq!(registry.resolve_bearer(FreeTierPreset::OrcaRouter).await, None);
        assert_eq!(registry.resolve_bearer(FreeTierPreset::Kado).await, None);
        assert_eq!(
            registry.session_state(FreeTierPreset::Kilo).await,
            FreeTierSessionState::NotConfigured
        );
        assert_eq!(
            registry.session_state(FreeTierPreset::OrcaRouter).await,
            FreeTierSessionState::NotConfigured
        );
        assert_eq!(
            registry.session_state(FreeTierPreset::CloudflareWorkersAi).await,
            FreeTierSessionState::NotConfigured
        );
        assert!(!registry.force_refresh(FreeTierPreset::Kilo).await);
        assert!(!registry.force_refresh(FreeTierPreset::OrcaRouter).await);
    }

    #[tokio::test]
    async fn unauthenticated_sessions_resolve_no_bearer() {
        let registry = FreeTierCredentialRegistry::new();
        registry.register_kilo(kilo_manager());
        registry.register_orca_router(orca_manager());

        assert_eq!(registry.resolve_bearer(FreeTierPreset::Kilo).await, None);
        assert_eq!(registry.resolve_bearer(FreeTierPreset::OrcaRouter).await, None);
        assert_eq!(
            registry.session_state(FreeTierPreset::Kilo).await,
            FreeTierSessionState::Unauthenticated
        );
        assert_eq!(
            registry.session_state(FreeTierPreset::OrcaRouter).await,
            FreeTierSessionState::Unauthenticated
        );
        // Nothing to refresh while unauthenticated.
        assert!(!registry.force_refresh(FreeTierPreset::Kilo).await);
        assert!(!registry.force_refresh(FreeTierPreset::OrcaRouter).await);
    }

    #[tokio::test]
    async fn logout_clears_the_preset_usage_tracker() {
        let registry = FreeTierCredentialRegistry::new();
        registry.register_orca_router(orca_manager());
        let tracker = Arc::new(UsageTracker::new());
        assert!(registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker.clone()));

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-ratelimit-limit-requests", "100".parse().unwrap());
        headers.insert("x-ratelimit-remaining-requests", "40".parse().unwrap());
        headers.insert("x-ratelimit-reset-requests", "3h0m0s".parse().unwrap());
        tracker.update_from_headers(&headers).await;
        assert!(tracker.snapshot().await.short.requests.limit.is_some());

        registry.logout(FreeTierPreset::OrcaRouter).await;

        let cleared = tracker.snapshot().await;
        assert_eq!(cleared.short.requests.limit, None);
        assert_eq!(cleared.short.requests.remaining, None);
        assert_eq!(cleared.updated_at, 0);
        assert_eq!(
            registry.session_state(FreeTierPreset::OrcaRouter).await,
            FreeTierSessionState::Unauthenticated
        );
    }

    #[tokio::test]
    async fn logout_is_a_noop_without_manager_or_tracker() {
        let registry = FreeTierCredentialRegistry::new();
        // Must not panic for any preset.
        registry.logout(FreeTierPreset::Kilo).await;
        registry.logout(FreeTierPreset::OrcaRouter).await;
        registry.logout(FreeTierPreset::Kado).await;
    }

    #[test]
    fn duplicate_registration_is_last_wins() {
        let registry = FreeTierCredentialRegistry::new();
        let first = kilo_manager();
        let second = kilo_manager();
        registry.register_kilo(first.clone());
        registry.register_kilo(second.clone());

        let slots = registry.slots.read().expect("registry lock poisoned");
        let held = slots.kilo.as_ref().expect("kilo slot filled");
        assert!(Arc::ptr_eq(held, &second));
        assert!(!Arc::ptr_eq(held, &first));
    }

#[test]
fn usage_tracker_slots_exist_for_every_preset() {
let registry = FreeTierCredentialRegistry::new();
let tracker = Arc::new(UsageTracker::new());

// Token presets carry traffic too (Req 7.1/8.2/8.3): their quota
// rejections must have a slot to land in.
assert!(registry.register_usage_tracker(FreeTierPreset::CloudflareWorkersAi, tracker.clone()));
assert!(registry.register_usage_tracker(FreeTierPreset::BazaarLink, tracker.clone()));
assert!(registry.register_usage_tracker(FreeTierPreset::Kado, tracker.clone()));
assert!(Arc::ptr_eq(
registry
.usage_tracker(FreeTierPreset::CloudflareWorkersAi)
.as_ref()
.unwrap(),
&tracker
));
assert!(Arc::ptr_eq(
registry
.usage_tracker(FreeTierPreset::BazaarLink)
.as_ref()
.unwrap(),
&tracker
));
assert!(Arc::ptr_eq(
registry
.usage_tracker(FreeTierPreset::Kado)
.as_ref()
.unwrap(),
&tracker
));

// An unregistered preset still answers None (never-configured).
assert!(registry.usage_tracker(FreeTierPreset::Kilo).is_none());

assert!(registry.register_usage_tracker(FreeTierPreset::Kilo, tracker.clone()));
assert!(registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker.clone()));
assert!(Arc::ptr_eq(
registry.usage_tracker(FreeTierPreset::Kilo).as_ref().unwrap(),
&tracker
));
assert!(Arc::ptr_eq(
registry
.usage_tracker(FreeTierPreset::OrcaRouter)
.as_ref()
.unwrap(),
&tracker
));
}

/// R3: the registry's login-error passthrough answers None for token
/// presets (no login flow) and for presets without a registered
/// manager. The seeded-error path is covered end-to-end by the
/// `free_tier_admin` suite's wiremock `access_denied` flow.
#[tokio::test]
async fn last_login_error_is_none_for_token_presets_and_missing_managers() {
let registry = FreeTierCredentialRegistry::new();
assert_eq!(registry.last_login_error(FreeTierPreset::Kilo).await, None);
assert_eq!(
registry.last_login_error(FreeTierPreset::OrcaRouter).await,
None
);
assert_eq!(
registry
.last_login_error(FreeTierPreset::CloudflareWorkersAi)
.await,
None,
"token presets have no login flow and no error to report"
);
assert_eq!(registry.last_login_error(FreeTierPreset::BazaarLink).await, None);
assert_eq!(registry.last_login_error(FreeTierPreset::Kado).await, None);

// Registered managers with no failed login also answer None.
registry.register_kilo(kilo_manager());
registry.register_orca_router(orca_manager());
assert_eq!(registry.last_login_error(FreeTierPreset::Kilo).await, None);
assert_eq!(
registry.last_login_error(FreeTierPreset::OrcaRouter).await,
None
);
}
}
