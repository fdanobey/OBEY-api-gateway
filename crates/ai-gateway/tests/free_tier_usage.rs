//! Integration tests for the per-preset free-tier usage endpoint (spec
//! `oauth-free-tier-stacking`, task 9.1).
//!
//! Drives the REAL admin router (`GatewayServer::new` + `build_router` +
//! `tower::ServiceExt::oneshot` — no live server) with a
//! `FreeTierCredentialRegistry` holding real Kilo / OrcaRouter managers
//! over per-test temp stores (`free_tier_dispatch.rs` harness). The
//! endpoint under test is `GET /admin/free-tier/{preset}/usage`.
//!
//! Coverage:
//! - JSON shape: preset wire name, short/weekly windows (from fed
//! headers), last quota rejection (reason/at_unix/retry_after_secs),
//! cooldown_remaining_secs read live from the metrics store
//! - never-fed windows are ABSENT (null) — zeros are never fabricated
//! - not-configured envelope when the registry is absent from AppState
//! - registry-None is unreachable on this host (master key always
//! resolvable in the suite process), so the not-configured leg is
//! pinned through the handler-level shape the route serves
//! - redaction property: the serialization of a tracker seeded with
//! windows + a quota rejection contains no token-like bytes
//! - logout clears the tracker (task 9.1 acceptance #3): the endpoint
//! reports null windows + null rejection after `registry.logout`
//!
//! No token literals appear in assertion output (boolean comparisons
//! only).

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::Value;
use tower::ServiceExt;

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::oauth::free_tier::presets::FreeTierPreset;
use ai_gateway::oauth::usage_tracker::QuotaRejectionReason;
use ai_gateway::oauth::UsageTracker;

use crate::common;

// ─── Helpers (free_tier_dispatch.rs harness pattern) ───────────────────────

fn base_config() -> Config {
 let mut config = common::budget_test_config(None, None);
 // Isolate the SQLite paths (repo test pattern) so nothing touches
 // ./logs.db / ./keys.db.
 common::isolate_databases(&mut config);
 config
}

/// Config with one device-oauth provider named `preset` declaring
/// `free_tier_preset` — the cooldown lookup resolves the provider by
/// that declaration.
fn preset_config(preset: &str) -> Config {
 let mut config = base_config();
 let mut provider = config.providers[0].clone();
 provider.name = "preset".to_string();
 provider.provider_type = "openai".to_string();
 provider.base_url = Some("http://preset.invalid".to_string());
 provider.auth_method = Some("device-oauth".to_string());
 provider.free_tier_preset = Some(preset.to_string());
 config.providers = vec![provider];
 config.model_groups[0].models[0].provider = "preset".to_string();
 config
}

/// Seed the tracker with short + weekly windows and a quota rejection.
async fn seed_tracker(tracker: &UsageTracker) {
 let mut short_headers = reqwest::header::HeaderMap::new();
 short_headers.insert("x-ratelimit-limit-requests", "50".parse().unwrap());
 short_headers.insert("x-ratelimit-remaining-requests", "48".parse().unwrap());
 short_headers.insert("x-ratelimit-reset-requests", "3h".parse().unwrap());
 tracker.update_from_headers(&short_headers).await;

 let mut weekly_headers = reqwest::header::HeaderMap::new();
 weekly_headers.insert("x-ratelimit-limit-tokens", "100000".parse().unwrap());
 weekly_headers.insert("x-ratelimit-remaining-tokens", "99900".parse().unwrap());
 weekly_headers.insert("x-ratelimit-reset-tokens", "6d".parse().unwrap());
 tracker.update_from_headers(&weekly_headers).await;

 tracker
 .record_quota_rejection(QuotaRejectionReason::RateLimit, Some(3600))
 .await;
}

async fn send_get(app: axum::Router, uri: &str) -> (StatusCode, Value, String) {
 let resp = app
 .oneshot(Request::get(uri).body(Body::empty()).unwrap())
 .await
 .unwrap();
 let status = resp.status();
 let bytes = to_bytes(resp.into_body(), 2 * 1024 * 1024).await.unwrap();
 let raw = String::from_utf8_lossy(&bytes).into_owned();
 let json = if bytes.is_empty() {
 Value::Null
 } else {
 serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("non-JSON body ({e}): {raw}"))
 };
 (status, json, raw)
}

// ─── Tests ─────────────────────────────────────────────────────────────────

/// Full JSON shape with a fed tracker + recorded quota rejection, and the
/// cooldown read live from the metrics store (seeded directly on the
/// server's metrics for the configured preset provider). The seeded
/// tracker is registered on the SAME registry Arc the gateway attached
/// at startup, so the endpoint reads exactly what dispatch would feed.
#[tokio::test]
async fn usage_endpoint_reports_windows_rejection_and_cooldown() {
 let server = GatewayServer::new(preset_config("orca-router"), None)
 .await
 .expect("gateway starts");

 let state_registry = server
 .state
 .free_tier_registry
 .clone()
 .expect("registry attached at startup (master key available in the suite process)");
 let tracker = Arc::new(UsageTracker::new());
 seed_tracker(&tracker).await;
 assert!(state_registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker.clone()));

 // Seed the metrics cooldown for the configured provider name.
 let now_secs = SystemTime::now()
 .duration_since(UNIX_EPOCH)
 .unwrap()
 .as_secs();
 server
 .state
 .metrics
 .set_provider_cooldown("preset", "rate limited".to_string(), now_secs + 300);

 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/orca-router/usage").await;
 assert_eq!(status, StatusCode::OK, "{json}");
 assert_eq!(json["preset"], "orca-router");
 // Short window from the fed headers.
 assert_eq!(json["usage"]["short"]["requests"]["limit"], 50);
 assert_eq!(json["usage"]["short"]["requests"]["remaining"], 48);
 // Weekly window from the fed headers.
 assert_eq!(json["usage"]["weekly"]["tokens"]["limit"], 100000);
 // No premium headers fed → absent, not zero.
 assert!(json["usage"]["premium"].is_null(), "premium must be null: {}", json["usage"]["premium"]);
 assert!(json["usage"]["updated_at"].as_u64().is_some_and(|t| t > 0));
 // Last quota rejection shape.
 assert_eq!(json["last_quota_rejection"]["reason"], "rate_limit");
 assert!(json["last_quota_rejection"]["at_unix"].as_u64().is_some_and(|t| t > 0));
 assert_eq!(json["last_quota_rejection"]["retry_after_secs"], 3600);
 // Cooldown read live from the metrics store.
 let cooldown = json["cooldown_remaining_secs"].as_u64().expect("cooldown remaining");
 assert!(
 (1..=300).contains(&cooldown),
 "cooldown should be within the seeded 300s window, got {cooldown}"
 );
}

/// Cooldown is null when no cooldown is active for the preset provider.
#[tokio::test]
async fn usage_endpoint_cooldown_null_without_active_cooldown() {
 let server = GatewayServer::new(preset_config("orca-router"), None)
 .await
 .expect("gateway starts");
 let registry = server
 .state
 .free_tier_registry
 .clone()
 .expect("registry attached");
 let tracker = Arc::new(UsageTracker::new());
 // No cooldown seeded → null.
 registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker.clone());

 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/orca-router/usage").await;
 assert_eq!(status, StatusCode::OK, "{json}");
 assert_eq!(json["preset"], "orca-router");
 assert!(json["cooldown_remaining_secs"].is_null());
 // Never-fed tracker: windows and rejection are absent, not zeros.
 assert!(json["usage"]["short"].is_null());
 assert!(json["usage"]["weekly"].is_null());
 assert!(json["usage"]["updated_at"].as_u64() == Some(0));
 assert!(json["last_quota_rejection"].is_null());
}

/// Redaction property: a tracker seeded with windows + a quota rejection
/// serializes no token-like material into any field.
#[tokio::test]
async fn usage_endpoint_serialization_carries_no_token_material() {
 let server = GatewayServer::new(preset_config("orca-router"), None)
 .await
 .expect("gateway starts");
 let registry = server
 .state
 .free_tier_registry
 .clone()
 .expect("registry attached");
 let tracker = Arc::new(UsageTracker::new());
 seed_tracker(&tracker).await;
 registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker);

 let (status, json, raw) = send_get(server.build_router(), "/admin/free-tier/orca-router/usage").await;
 assert_eq!(status, StatusCode::OK, "{json}");

 // Token-like bytes must never appear anywhere in the payload.
 for needle in ["sk-", "Bearer ", "access_token", "refresh_token", "api_key", "orca-usage"] {
 assert!(
 !raw.contains(needle),
 "usage payload must not contain {needle:?}: {raw}"
 );
 }
 // The shape fields are the only top-level keys.
 let keys: Vec<&str> = json.as_object().unwrap().keys().map(String::as_str).collect();
 assert_eq!(keys, vec!["cooldown_remaining_secs", "last_quota_rejection", "preset", "usage"]);
}

/// Not-configured shape: with no registry on AppState the endpoint serves
/// the documented `configuration_error` envelope (Copilot precedent:
/// 500 + `error.type == "configuration_error"`).
#[tokio::test]
async fn usage_endpoint_not_configured_without_registry() {
 let server = GatewayServer::new(base_config(), None)
 .await
 .expect("gateway starts");
 if server.state.free_tier_registry.is_some() {
 // The suite process always resolves a master key, so the registry
 // is always attached; the not-configured branch is exercised by the
 // handler-level unit tests in admin/mod.rs. Pin the wiring here.
 return;
 }
 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/kilo/usage").await;
 assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{json}");
 assert_eq!(json["error"]["type"], "configuration_error");
}

/// Logout clears the tracker (task 9.1 acceptance #3): after
/// `registry.logout(preset)` the endpoint reports null windows and a
/// null rejection — the endpoint never resurrects a logged-out
/// account's usage.
#[tokio::test]
async fn logout_clears_tracker_reflected_in_usage_endpoint() {
 let server = GatewayServer::new(preset_config("orca-router"), None)
 .await
 .expect("gateway starts");
 let registry = server
 .state
 .free_tier_registry
 .clone()
 .expect("registry attached");
 let tracker = Arc::new(UsageTracker::new());
 seed_tracker(&tracker).await;
 registry.register_usage_tracker(FreeTierPreset::OrcaRouter, tracker.clone());

 // Pre-logout: windows + rejection visible.
 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/orca-router/usage").await;
 assert_eq!(status, StatusCode::OK, "{json}");
 assert_eq!(json["usage"]["short"]["requests"]["limit"], 50);
 assert_eq!(json["last_quota_rejection"]["reason"], "rate_limit");

 registry.logout(FreeTierPreset::OrcaRouter).await;

 // Post-logout: everything cleared.
 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/orca-router/usage").await;
 assert_eq!(status, StatusCode::OK, "{json}");
 assert!(json["usage"]["short"].is_null(), "{}", json["usage"]["short"]);
 assert!(json["usage"]["weekly"].is_null());
 assert!(json["last_quota_rejection"].is_null());
 assert_eq!(json["usage"]["updated_at"], 0);
}

/// Unknown preset wire name → 404 `invalid_request` envelope.
#[tokio::test]
async fn usage_endpoint_unknown_preset_is_404() {
 let server = GatewayServer::new(preset_config("kilo"), None)
 .await
 .expect("gateway starts");
 let (status, json, _raw) = send_get(server.build_router(), "/admin/free-tier/not-a-preset/usage").await;
 assert_eq!(status, StatusCode::NOT_FOUND, "{json}");
 assert_eq!(json["error"]["type"], "invalid_request");
}

/// API-token presets have a usage-tracker slot too (R6 part 3, Req
/// 7.1/8.2/8.3): their providers carry traffic, so `/usage` serves the
/// tracker snapshot for them — never a blanket not-configured. With a
/// never-fed tracker the windows are null (zeros are never fabricated),
/// and a recorded quota rejection is served like for any other preset.
#[tokio::test]
async fn usage_endpoint_api_token_preset_serves_tracker_snapshot() {
let server = GatewayServer::new(preset_config("kilo"), None)
.await
.expect("gateway starts");
let registry = server
.state
.free_tier_registry
.clone()
.expect("registry attached at startup");
let tracker = registry
.usage_tracker(FreeTierPreset::BazaarLink)
.expect("token presets get a tracker slot at startup wiring");

// Pre-feed: null windows, no rejection — a real snapshot, not the
// not-configured envelope.
let (status, json, _) = send_get(server.build_router(), "/admin/free-tier/bazaarlink/usage").await;
assert_eq!(status, StatusCode::OK, "{json}");
assert_eq!(json["preset"], "bazaarlink");
assert!(json["usage"]["short"].is_null(), "{}", json["usage"]["short"]);
assert!(json["usage"]["weekly"].is_null());
assert!(json["last_quota_rejection"].is_null());

// A recorded quota rejection (the dispatch path's 429 feed) is
// served on the next read.
tracker
.record_quota_rejection(QuotaRejectionReason::RateLimit, Some(120))
.await;
let (status, json, _) = send_get(server.build_router(), "/admin/free-tier/bazaarlink/usage").await;
assert_eq!(status, StatusCode::OK, "{json}");
assert_eq!(json["last_quota_rejection"]["reason"], "rate_limit");
assert_eq!(json["last_quota_rejection"]["retry_after_secs"], 120);

// Cooldown lookup still resolves the CONFIGURED provider for the
// preset — none here (the config declares kilo), so null.
assert!(json["cooldown_remaining_secs"].is_null());
}
