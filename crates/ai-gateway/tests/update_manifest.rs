//! Update-manifest integration tests (update-system spec, task 12):
//! the manifest check flow's state transitions (success and failure)
//! and the `updates` config round-trip.
//!
//! `fetch_manifest`/`ManifestClient` hardcode the `https://github.com`
//! repo host with an HTTPS-only client, so the fetch path cannot be
//! pointed at wiremock; the oversize and single-attempt contracts
//! live in the manifest.rs unit tests (`fetch_reports_failed_status_
//! after_one_attempt` plus the `retry(never())` client construction)
//! — the wiremock oversize test was removed as tautological (it
//! exercised no production code; R12/T4).

use std::sync::Arc;

use ai_gateway::config::Config;
use ai_gateway::updates::check::{perform_check, UpdateState};
use ai_gateway::updates::manifest::{Manifest, ManifestError};
use semver::Version;

fn manifest_body(version: &str) -> String {
    format!(
        r#"{{"version":"{version}","released_at":"2026-12-01T00:00:00Z","assets":[{{"name":"ai-gateway-windows-x86_64.zip","url":"https://example.com/ai-gateway-windows-x86_64.zip","sha256":"{}","platform":"windows-x86_64","kind":"portable"}}]}}"#,
        "a".repeat(64)
    )
}

#[tokio::test]
async fn manifest_check_success_updates_state() {
    let state = Arc::new(tokio::sync::RwLock::new(UpdateState::new()));
    let manifest: Manifest =
        serde_json::from_str(&manifest_body("99.0.0")).expect("valid manifest fixture");
    perform_check(&state, Ok(manifest)).await;
    let guard = state.read().await;
    assert_eq!(
        guard.latest.as_ref().unwrap().version,
        Version::parse("99.0.0").unwrap()
    );
    assert!(guard.last_error.is_none());
    assert!(guard.last_check_at.is_some());
}

#[tokio::test]
async fn manifest_check_failure_only_sets_error() {
    let state = Arc::new(tokio::sync::RwLock::new(UpdateState::new()));
    perform_check(&state, Err(ManifestError::Fetch)).await;
    let guard = state.read().await;
    assert!(guard.last_error.is_some());
    assert!(guard.latest.is_none());
    assert!(guard.applicable.is_none());
}

#[test]
fn updates_config_round_trip() {
    let yaml_base = "server:\n  host: 127.0.0.1\n  port: 8080\nproviders:\n  - name: p\n    type: openai\n    base_url: http://localhost\n    timeout_seconds: 30\nmodel_groups:\n  - name: g\n    models:\n      - provider: p\n        model: gpt-4\n";
    let config: Config = serde_yaml::from_str(yaml_base).expect("absent updates section parses");
    assert!(config.updates.enabled);
    let yaml_disabled = format!("{yaml_base}updates:\n  enabled: false\n");
    let config: Config = serde_yaml::from_str(&yaml_disabled).expect("disabled parses");
    assert!(!config.updates.enabled);
    let round: Config = serde_yaml::from_str(
        &serde_yaml::to_string(&config).expect("serializes"),
    )
    .expect("round-trips");
    assert!(!round.updates.enabled);
}

#[test]
fn https_only_manifest_urls() {
    let manifest: Result<Manifest, _> = serde_json::from_str(&format!(
        r#"{{"version":"1.0.0","released_at":"2026-12-01T00:00:00Z","assets":[{{"name":"a.zip","url":"http://example.com/a.zip","sha256":"{}","platform":"windows-x86_64","kind":"portable"}}]}}"#,
        "a".repeat(64)
    ));
    assert!(manifest.is_err());
}
