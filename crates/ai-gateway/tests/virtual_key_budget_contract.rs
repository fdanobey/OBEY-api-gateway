//! Budget and lifecycle contract tests for spec virtual-keys-enterprise-readiness.
//! Implements task 8.
//!
//! Exercises the VK enforcement funnel via `tower::ServiceExt::oneshot()`
//! against `GatewayServer` with temp databases (`common::isolate_databases`).
//! Tests are deterministic: no arbitrary sleeps, explicit barriers or
//! controllable state only.
//!
//! Requirements covered: 1.1-1.4, 2.4, 3.4, 4.1-4.2, 5.1.

use axum::body::Body;
use axum::http::{Request, StatusCode};
use chrono::{Duration as ChronoDuration, Utc};
use std::sync::Arc;
use tower::ServiceExt;
use uuid::Uuid;
use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::contracts::{
    AdmissionBounds, AdmissionPermit, BillableUsage, BudgetWindowId, KeyIdentity, KeyPolicyAdmission,
    PermitState, PolicyError, RouteClass, UsageOutcome, UsageSource,
};
use ai_gateway::virtual_keys::models::{BudgetWindow, CreateKeyParams, KeyStatus, UsageRecord};
use ai_gateway::virtual_keys::store::{KeyStore, StoredVirtualKey, DEFAULT_RESERVATION_LEASE_SECS};
use ai_gateway::virtual_keys::budget::DurableKeyPolicyAdmission;
use ai_gateway::virtual_keys::VirtualKeyManager;

use crate::common;

const PROVIDER_NAME: &str = "vk-contract-provider";
const TEST_MODEL: &str = "gpt-test";

fn base_config() -> Config {
    let mut config = common::vk_test_config("https://api.example.invalid", TEST_MODEL);
    config.providers.clear();
    config.model_groups.clear();
    config.virtual_keys = Default::default();
    config
}

fn provider(uri: &str) -> Provider {
    Provider {
        name: PROVIDER_NAME.to_string(),
        provider_type: "openai".to_string(),
        base_url: Some(uri.to_string()),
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
        reasoning: true,
        codex_base_url_override: None,
        codex_model_override: None,
        instructions_override: None,
        max_rate_limit_cooldown_seconds: None,
        free_tier_preset: None,
        memory: None,
    }
}

fn expensive_model() -> ProviderModel {
    ProviderModel {
        weight: 1,
        provider: PROVIDER_NAME.to_string(),
        model: TEST_MODEL.to_string(),
        cost_per_million_input_tokens: 1.0,
        cost_per_million_output_tokens: 2.0,
        cost_per_million_cache_read_input_tokens: None,
        cost_per_million_cache_creation_input_tokens: None,
        cache_min_tokens: None,
        cache_support: None,
        structured_output_passthrough: None,
        priority: 100,
        tier: None,
        context_window: 0,
        specializations: vec![],
        cost_per_million_reasoning_tokens: None,
        reasoning_family: None,
 reasoning_parameter: None,
 accepted_efforts: None,
 deprecation_date: None,
        replacement_model: None,
    }
}

fn plain_config(upstream_uri: &str) -> Config {
    let mut config = base_config();
    config.providers = vec![provider(upstream_uri)];
    config.model_groups = vec![ModelGroup {
        strategy: Default::default(),
        name: "test-group".to_string(),
        version_fallback_enabled: false,
        compression: None,
        structured_output: None,
        memory: None,
        max_output_tokens: None,
        models: vec![expensive_model()],
    }];
    config.virtual_keys.enforcement = ai_gateway::config::EnforcementMode::Required;
    common::isolate_databases(&mut config);
    config
}

async fn mount_ok_mock(upstream: &MockServer, expect: u64) {
    // 1000 prompt + 1000 completion tokens at $1/M + $2/M = $0.003 per call.
    let body = serde_json::json!({
        "id": "chatcmpl-ok",
        "object": "chat.completion",
        "created": 1_700_000_000_i64,
        "model": TEST_MODEL,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "ok" },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 1000, "completion_tokens": 1000, "total_tokens": 2000 }
    });
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(expect)
        .mount(upstream)
        .await;
}

async fn post_chat(app: axum::Router, bearer: &str, turn: &str) -> StatusCode {
    // A small explicit `max_tokens` keeps the pre-dispatch reservation
    // envelope tiny so admission is decided by durable spend, not by the
    // default 4096-token output ceiling.
    let body = serde_json::json!({
        "model": TEST_MODEL,
        "messages": [{"role": "user", "content": turn}],
        "max_tokens": 16
    });
    let req = Request::post("/v1/chat/completions")
        .header("authorization", format!("Bearer {}", bearer))
        .header("content-type", "application/json")
        .body(Body::from(serde_json::to_string(&body).unwrap()))
        .unwrap();
    let res = app.oneshot(req).await.unwrap();
    res.status()
}

fn create_defaults() -> CreateKeyParams {
    common::default_create_params()
}

struct TestHarness {
    server: GatewayServer,
    // Keys DB directory: `common::isolate_databases` redirects keys.db into
    // a leaked temp dir; we retain the path here so tests can address
    // keys.db directly (window backdating, reservation-lease expiry).
    keys_db: std::path::PathBuf,
    // The mock server must outlive the GatewayServer (drop order).
    _upstream: MockServer,
}

impl TestHarness {
    async fn new(upstream_expect: u64) -> Self {
        let upstream = MockServer::start().await;
        let config = plain_config(&upstream.uri());
        let keys_db = std::path::PathBuf::from(&config.virtual_keys.database_path);
        let server = GatewayServer::new(config, None).await.expect("build server");
        mount_ok_mock(&upstream, upstream_expect).await;
        Self {
            server,
            keys_db,
            _upstream: upstream,
        }
    }

    fn manager(&self) -> &VirtualKeyManager {
        &self.server.state.virtual_key_manager
    }

    fn router(&self) -> axum::Router {
        self.server.build_router()
    }

    fn keystore(&self) -> Arc<KeyStore> {
        self.manager().store_for_priority().clone()
    }
}

fn invalidate_auth_cache(harness: &TestHarness, raw_key: &str) {
    harness.manager().invalidate_cache(&VirtualKeyManager::hash_key(raw_key));
}

async fn wait_for_budget_state(
    harness: &TestHarness,
    key_id: &str,
    spend_usd: f64,
    credit_usd: f64,
) {
    let target_spend_milli = (spend_usd * 1_000_000.0).round() as i64;
    let target_credit_milli = (credit_usd * 1_000_000.0).round() as i64;
    for _ in 0..50 {
        let state = harness
            .manager()
            .key_budget_state(key_id)
            .await
            .expect("key_budget_state")
            .expect("budget state present");
        let spend_milli = (state.current_spend_usd * 1_000_000.0).round() as i64;
        let credit_milli = (state.carryover_credit * 1_000_000.0).round() as i64;
        if spend_milli == target_spend_milli && credit_milli == target_credit_milli {
            return;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    panic!("timeout waiting for budget state spend={} credit={}", spend_usd, credit_usd);
}

fn backdate_window_start(keys_db: &std::path::Path, key_id: &str, days: i64) {
    let conn = rusqlite::Connection::open(keys_db).expect("open keys.db");
    let old_ts = Utc::now()
        .checked_sub_signed(ChronoDuration::days(days))
        .expect("backdate")
        .timestamp();
    conn.execute(
        "UPDATE virtual_keys SET window_start_timestamp = ?1 WHERE id = ?2",
        rusqlite::params![old_ts, key_id],
    )
    .expect("backdate window_start");
}

fn make_identity(key_id: &str, rev: u64) -> KeyIdentity {
    KeyIdentity {
        key_id: key_id.to_string(),
        observed_policy_revision: rev,
    }
}

fn make_permit(
    id: Uuid,
    key_id: &str,
    request_id: &str,
    rev: u64,
    window_id: BudgetWindowId,
    reserved_usd: f64,
    reserved_tokens: u64,
) -> AdmissionPermit {
    AdmissionPermit {
        id,
        key_id: key_id.to_string(),
        logical_request_id: request_id.to_string(),
        policy_revision: rev,
        window_id,
        reserved_usd,
        reserved_tokens,
        lease_expires_at: Utc::now() + ChronoDuration::seconds(DEFAULT_RESERVATION_LEASE_SECS),
        state: PermitState::Reserved,
    }
}

fn make_usage(
    permit: &AdmissionPermit,
    input_tokens: u64,
    output_tokens: u64,
    cost_usd: f64,
    known: bool,
) -> BillableUsage {
    BillableUsage {
        request_id: permit.logical_request_id.clone(),
        attempt_id: format!("{}#1", permit.logical_request_id),
        key_id: permit.key_id.clone(),
        group: "test-group".to_string(),
        responded_model: TEST_MODEL.to_string(),
        input_tokens,
        output_tokens,
        cost_usd,
        known_usage: known,
        window_id: permit.window_id.clone(),
        source: UsageSource::Upstream,
        outcome: UsageOutcome::Completed,
        permit_id: permit.id,
    }
}

fn make_stored_key(
    id: &str,
    budget_limit_usd: Option<f64>,
    budget_window: Option<BudgetWindow>,
    budget_carryover: bool,
) -> StoredVirtualKey {
    StoredVirtualKey {
        id: id.to_string(),
        key_hash: format!("hash-{}", id),
        key_prefix: "vk_test".to_string(),
        encrypted_key: format!("enc-{}", id),
        name: None,
        status: KeyStatus::Active,
        budget_limit_usd,
        token_budget: None,
        budget_window,
        current_spend_usd: 0.0,
        current_tokens_used: 0,
        window_start: Some(Utc::now()),
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access_list: None,
        loop_detection: None,
        expires_at: None,
        created_at: Utc::now(),
        last_used_at: None,
        request_count: 0,
        priority: 0,
        budget_carryover,
        carryover_credit: 0.0,
    }
}

#[tokio::test]
async fn warm_cache_exhaustion_consults_durable_counters() {
    let h = TestHarness::new(4).await;
    let key = h
        .manager()
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(0.01),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .expect("create key");
    let app = h.router();

    // Each call settles $0.003 (1000+1000 tokens at $1/M + $2/M). The auth
    // cache stays warm the whole time — no invalidation is forced — so the
    // admission path must consult durable counters, not cached snapshots.
    let s1 = post_chat(app.clone(), &key.key, "one").await;
    assert_eq!(s1, StatusCode::OK, "call 1 must pass");
    wait_for_budget_state(&h, &key.id, 0.003, 0.0).await;

    let s2 = post_chat(app.clone(), &key.key, "two").await;
    assert_eq!(s2, StatusCode::OK, "call 2 must pass");
    wait_for_budget_state(&h, &key.id, 0.006, 0.0).await;

    // Durable spend $0.006 against limit $0.01 leaves $0.004; the envelope
    // for call 3 (max_tokens 16, tiny prompt, 4 attempts) is far smaller,
    // so it is admitted and settles at $0.009.
    let s3 = post_chat(app.clone(), &key.key, "three").await;
    assert_eq!(s3, StatusCode::OK, "call 3 must pass");
    wait_for_budget_state(&h, &key.id, 0.009, 0.0).await;

    // Remaining $0.001 still covers call 4's tiny envelope; it settles at
    // $0.012 — over the limit, fully charged (overreported usage is never
    // clipped).
    let s4 = post_chat(app.clone(), &key.key, "four").await;
    assert_eq!(s4, StatusCode::OK, "call 4 envelope fits remaining $0.001");
    wait_for_budget_state(&h, &key.id, 0.012, 0.0).await;

    // Committed spend now exceeds the limit: zero remaining rejects BEFORE
    // dispatch, with the auth cache still warm.
    let s5 = post_chat(app.clone(), &key.key, "five").await;
    assert_eq!(s5, StatusCode::TOO_MANY_REQUESTS, "call 5 must 429");
}

#[tokio::test]
async fn concurrent_reservation_only_one_succeeds_at_remaining_balance() {
    let h = TestHarness::new(0).await;
    let key = h
        .manager()
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(0.01),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .expect("create key");

    // Durable committed spend leaves exactly $0.000004 of remaining budget:
    // two $0.000003 envelopes cannot both fit.
    h.manager()
        .record_usage(UsageRecord {
            key_id: key.id.clone(),
            model_group: "test-group".to_string(),
            model: TEST_MODEL.to_string(),
            input_tokens: 1,
            output_tokens: 1,
            cost_usd: 0.009996,
            timestamp: Utc::now(),
        })
        .await
        .expect("record usage");
    invalidate_auth_cache(&h, &key.key);

    let store = h.keystore();
    // Priced envelope: (1 input + 1 output) tokens at $1/M + $2/M = $0.000003.
    let admission = DurableKeyPolicyAdmission::with_envelope(
        Arc::clone(&store),
        DEFAULT_RESERVATION_LEASE_SECS,
Arc::new(|bounds: &AdmissionBounds, _resolved_group: &str| {
let tokens = bounds
.estimated_input_tokens
.saturating_add(bounds.max_output_tokens)
.saturating_mul(bounds.max_billable_attempts.max(1) as u64);
Ok((0.000_003, tokens))
}),
    );
    let identity = make_identity(&key.id, 0);
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    let res_a = admission.authorize_and_reserve(
        identity.clone(),
        "test-group",
        RouteClass::BillableBounded,
        bounds,
        "req-a",
    );
    let res_b = admission.authorize_and_reserve(
        identity.clone(),
        "test-group",
        RouteClass::BillableBounded,
        bounds,
        "req-b",
    );

    let (r1, r2) = tokio::join!(res_a, res_b);
    let ok_count = [&r1, &r2].iter().filter(|r| r.is_ok()).count();
    let err_count = [&r1, &r2]
        .iter()
        .filter(|r| matches!(r, Err(PolicyError::BudgetExhausted)))
        .count();
    assert_eq!(ok_count, 1, "exactly one reservation should succeed");
    assert_eq!(err_count, 1, "exactly one should get BudgetExhausted");

    if let Ok(permit) = r1 {
        admission.release_unbilled(permit).await.expect("release");
    }
    if let Ok(permit) = r2 {
        admission.release_unbilled(permit).await.expect("release");
    }
}

#[tokio::test]
async fn window_rollover_under_contention_applies_carryover_once() {
    let h = TestHarness::new(1).await;
    let key = h
        .manager()
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(0.01),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .expect("create key");
    let app = h.router();

    let s1 = post_chat(app.clone(), &key.key, "one").await;
    assert_eq!(s1, StatusCode::OK);
    wait_for_budget_state(&h, &key.id, 0.003, 0.0).await;

    invalidate_auth_cache(&h, &key.key);
    backdate_window_start(&h.keys_db, &key.id, 2);

    let store = h.keystore();
    let admission = DurableKeyPolicyAdmission::new(Arc::clone(&store));
    let identity = make_identity(&key.id, 0);
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    let res_a = admission.authorize_and_reserve(
        identity.clone(),
        "test-group",
        RouteClass::BillableBounded,
        bounds,
        "req-a",
    );
    let res_b = admission.authorize_and_reserve(
        identity.clone(),
        "test-group",
        RouteClass::BillableBounded,
        bounds,
        "req-b",
    );

    let (r1, r2) = tokio::join!(res_a, res_b);
    let ok_count = [&r1, &r2].iter().filter(|r| r.is_ok()).count();
    assert_eq!(
        ok_count, 2,
        "both should succeed after rollover with carryover"
    );

    let state = h
        .manager()
        .key_budget_state(&key.id)
        .await
        .expect("state")
        .expect("budget state present");
    let credit_milli = (state.carryover_credit * 1_000_000.0).round() as i64;
    assert_eq!(
        credit_milli, 7_000,
        "carryover should be exactly $0.007 (limit 0.01 - spend 0.003), applied once"
    );
    let anchor_age = Utc::now()
        .signed_duration_since(state.window_start.expect("window anchor"))
        .num_seconds();
    assert!(
        anchor_age < 60,
        "window anchor should have advanced to now (age {}s)",
        anchor_age
    );

    if let Ok(permit) = r1 {
        admission.release_unbilled(permit).await.expect("release");
    }
    if let Ok(permit) = r2 {
        admission.release_unbilled(permit).await.expect("release");
    }
}

#[tokio::test]
async fn manual_reset_preserves_outstanding_reservations() {
    let h = TestHarness::new(0).await;
    let key = h
        .manager()
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(0.01),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .expect("create key");

    let store = h.keystore();
    // Priced envelope: each admission reserves $0.004 of the $0.01 limit.
    let admission = DurableKeyPolicyAdmission::with_envelope(
        Arc::clone(&store),
        DEFAULT_RESERVATION_LEASE_SECS,
Arc::new(|bounds: &AdmissionBounds, _resolved_group: &str| {
let tokens = bounds
.estimated_input_tokens
.saturating_add(bounds.max_output_tokens)
.saturating_mul(bounds.max_billable_attempts.max(1) as u64);
Ok((0.004, tokens))
}),
    );
    let identity = make_identity(&key.id, 0);
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    // Outstanding in-flight reservation: $0.004 held.
    let permit = admission
        .authorize_and_reserve(
            identity.clone(),
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-pending",
        )
        .await
        .expect("reserve");

    // Manual reset with the reservation still outstanding.
    store.hard_reset_window_counters(&key.id).expect("reset");

    let state = store.get_key_by_id(&key.id).expect("read key").expect("key exists");
    assert_eq!(state.current_spend_usd, 0.0, "spend should be zero after reset");
    assert_eq!(state.carryover_credit, 0.0, "credit should be zero after reset");

    // Post-reset the counters are zero but the outstanding $0.004
    // reservation still counts against the key: only $0.006 remains, so a
    // $0.004 envelope admits once and the next identical one must 429.
    let admission_after = DurableKeyPolicyAdmission::with_envelope(
        Arc::clone(&store),
        DEFAULT_RESERVATION_LEASE_SECS,
Arc::new(|bounds: &AdmissionBounds, _resolved_group: &str| {
let tokens = bounds
.estimated_input_tokens
.saturating_add(bounds.max_output_tokens)
.saturating_mul(bounds.max_billable_attempts.max(1) as u64);
Ok((0.004, tokens))
}),
    );
    let p2 = admission_after
        .authorize_and_reserve(
            KeyIdentity {
                key_id: key.id.clone(),
                observed_policy_revision: 1,
            },
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-after-1",
        )
        .await
        .expect("first post-reset admission fits: 0.004 + 0.004 <= 0.01");

    let third = admission_after
        .authorize_and_reserve(
            KeyIdentity {
                key_id: key.id.clone(),
                observed_policy_revision: 1,
            },
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-after-2",
        )
        .await;
    match third {
        Err(PolicyError::BudgetExhausted) => {}
        Ok(unexpected) => {
            admission_after.release_unbilled(unexpected).await.expect("release");
            panic!("third admission must 429: outstanding reservations survived the reset");
        }
        Err(e) => panic!("unexpected error: {:?}", e),
    }

    admission.release_unbilled(permit).await.expect("release");
    admission_after.release_unbilled(p2).await.expect("release");

    // With every reservation released the full limit is available again —
    // the surviving liability was tracked, not a permanent block.
    let p3 = admission_after
        .authorize_and_reserve(
            KeyIdentity {
                key_id: key.id.clone(),
                observed_policy_revision: 1,
            },
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-after-3",
        )
        .await
        .expect("released liabilities free the full limit again");
    admission_after.release_unbilled(p3).await.expect("release");
}

#[tokio::test]
async fn crash_restart_recovery_produces_unknown_liability() {
    let db_dir = tempfile::tempdir().expect("temp dir");
    let db_path = db_dir.path().join("keys.db");

    let store = Arc::new(KeyStore::new(&db_path).expect("keystore"));
    let admission = DurableKeyPolicyAdmission::new(Arc::clone(&store));

    let key_id = "test-key-id".to_string();
    store
        .create_key(&make_stored_key(&key_id, Some(1.0), Some(BudgetWindow::Daily), false))
        .expect("create key");

    let identity = make_identity(&key_id, 0);
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    let permit = admission
        .authorize_and_reserve(
            identity.clone(),
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-crash",
        )
        .await
        .expect("reserve");

    // Simulate a crash mid-flight: the reservation lease is expired but the
    // request never settled. Backdate the durable lease directly (no sleep).
    let conn = rusqlite::Connection::open(&db_path).expect("open keys.db");
    conn.execute(
        "UPDATE virtual_key_reservations SET lease_expires_at = ?1 WHERE permit_id = ?2",
        rusqlite::params![
            (Utc::now() - ChronoDuration::seconds(1)).timestamp(),
            permit.id.to_string()
        ],
    )
    .expect("expire lease");

    drop(store);
    drop(admission);

    let store2 = Arc::new(KeyStore::new(&db_path).expect("keystore reopened"));
    let recovered = store2.recover_expired_reservations().expect("recover");
    assert_eq!(recovered.len(), 1, "one reservation should be recovered");
    assert_eq!(recovered[0].key_id, key_id);
    assert_eq!(recovered[0].outcome, PermitState::Unknown);

let unknowns = store2.list_unknown_liabilities().expect("list");
assert_eq!(unknowns.len(), 1);
assert_eq!(unknowns[0].key_id, key_id);

// "Not permanently blocking": the Unknown liability stops counting as
// outstanding, so a fresh admission on the restarted store still succeeds
// and never silently charges zero for the abandoned permit.
let admission2 = DurableKeyPolicyAdmission::new(Arc::clone(&store2));
let fresh = admission2
    .authorize_and_reserve(
        make_identity(&key_id, 0),
        "test-group",
        RouteClass::BillableBounded,
        bounds,
        "req-post-restart",
    )
    .await
    .expect("recovered unknown liability must not block new admissions");
admission2.release_unbilled(fresh).await.expect("release");

let store_state = store2.get_key_by_id(&key_id).expect("read").expect("key");
assert_eq!(
    store_state.current_spend_usd, 0.0,
    "unknown liability must not be presented as a confirmed charge"
);
}

#[tokio::test]
async fn duplicate_settlement_is_idempotent_no_double_charge() {
    let db_dir = tempfile::tempdir().expect("temp dir");
    let db_path = db_dir.path().join("keys.db");

    let store = Arc::new(KeyStore::new(&db_path).expect("keystore"));
    let admission = DurableKeyPolicyAdmission::new(Arc::clone(&store));

    let key_id = "dup-key-id".to_string();
    store
        .create_key(&make_stored_key(&key_id, Some(1.0), Some(BudgetWindow::Daily), false))
        .expect("create key");

    let identity = make_identity(&key_id, 0);
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    let permit = admission
        .authorize_and_reserve(
            identity,
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-dup",
        )
        .await
        .expect("reserve");

    let event = make_usage(&permit, 10, 10, 0.05, true);

    admission
        .settle(permit.clone(), event.clone())
        .await
        .expect("settle 1");

    let state1 = store.get_key_by_id(&key_id).expect("read").expect("key");
    let spend1 = state1.current_spend_usd;

    let settled_twice = store.settle_reservation(&permit, &event).expect("settle 2");
    assert!(!settled_twice, "second settlement should be a no-op");

    let state2 = store.get_key_by_id(&key_id).expect("read").expect("key");
    assert_eq!(
        state2.current_spend_usd, spend1,
        "spend should not increase"
    );
}

#[tokio::test]
async fn failure_injection_rollback_preserves_state() {
    let db_dir = tempfile::tempdir().expect("temp dir");
    let db_path = db_dir.path().join("keys.db");

    let store = Arc::new(KeyStore::new(&db_path).expect("keystore"));

    let key_id = "fail-key-id".to_string();
    let mut key = make_stored_key(&key_id, Some(1.0), Some(BudgetWindow::Daily), false);
    key.current_spend_usd = 0.1;
    key.current_tokens_used = 100;
    key.request_count = 5;
    store.create_key(&key).expect("create key");

    let before = store.get_key_by_id(&key_id).expect("read").expect("key");
    let spend_before = before.current_spend_usd;
    let tokens_before = before.current_tokens_used;
    let requests_before = before.request_count;

    let permit = make_permit(
        Uuid::new_v4(),
        &key_id,
        "req-fail",
        0,
        BudgetWindowId {
            anchor: Utc::now(),
            generation: 0,
        },
        0.05,
        10,
    );
let usage = make_usage(&permit, 10, 10, 0.05, true);

let result = store.settle_reservation(&permit, &usage);
assert!(
    result.is_err(),
    "settlement for a missing reservation row must fail closed"
);

let after = store.get_key_by_id(&key_id).expect("read after").expect("key");
assert_eq!(after.current_spend_usd, spend_before, "spend unchanged");
assert_eq!(after.current_tokens_used, tokens_before, "tokens unchanged");
assert_eq!(after.request_count, requests_before, "requests unchanged");

let events = store.list_unknown_liabilities().expect("liabilities");
assert!(events.is_empty(), "failed settle must not create liabilities");

let ledger_count: i64 = {
    let conn = rusqlite::Connection::open(&db_path).expect("open keys.db");
    conn.query_row(
        "SELECT COUNT(*) FROM virtual_key_usage_events WHERE permit_id = ?1",
        rusqlite::params![permit.id.to_string()],
        |row| row.get(0),
    )
    .expect("count events")
};
assert_eq!(ledger_count, 0, "failed settle must not write a history row");
}

#[tokio::test]
async fn policy_mutation_race_rejects_stale_revision() {
    let h = TestHarness::new(0).await;
    let key = h
        .manager()
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(1.0),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .expect("create key");

    let store = h.keystore();
    let stale_identity = make_identity(&key.id, 0);

    h.manager()
        .update_key(
            &key.id,
            ai_gateway::virtual_keys::models::UpdateKeyParams {
                budget_limit_usd: Some(Some(2.0)),
                ..Default::default()
            },
        )
        .await
        .expect("update key bumps revision");

    let keys_db = &h.keys_db;
    let conn = rusqlite::Connection::open(&keys_db).expect("open keys.db");
    let policy_rev: i64 = conn
        .query_row(
            "SELECT policy_revision FROM virtual_keys WHERE id = ?1",
            rusqlite::params![key.id],
            |row| row.get(0),
        )
        .expect("read policy_revision");
    assert!(policy_rev > 0, "revision should have increased: got {}", policy_rev);

    let admission = DurableKeyPolicyAdmission::new(Arc::clone(&store));
    let bounds = AdmissionBounds {
        estimated_input_tokens: 1,
        max_output_tokens: 1,
        max_billable_attempts: 1,
    };

    let result = admission
        .authorize_and_reserve(
            stale_identity,
            "test-group",
            RouteClass::BillableBounded,
            bounds,
            "req-stale",
        )
        .await;

    match result {
        Err(PolicyError::Denied { reason }) => {
            assert!(
                reason.contains("revision") || reason.contains("policy"),
                "denial should mention revision: {}",
                reason
            );
        }
        Ok(permit) => {
            admission.release_unbilled(permit).await.expect("release");
            panic!("stale revision should have been rejected");
        }
        Err(e) => panic!("unexpected error: {:?}", e),
    }
}

#[tokio::test]
async fn database_path_change_does_not_switch_active_store() {
// Drive the change through the admin API only — never by mutating the
// live config struct or calling internal functions:
// 1. POST /admin/config/validate accepts the candidate (valid: true);
// 2. PUT /admin/config persists it and reports restart_required with
//active vs pending paths;
// 3. POST /admin/config/reload re-reads the persisted file and reports
//the same restart requirement — the active key store never switches
//live (Req 4.2).
let db_dir = tempfile::tempdir().expect("temp dir");
let db_path = db_dir.path().join("keys.db");
let other_dir = tempfile::tempdir().expect("other dir");
let other_path = other_dir.path().join("keys-other.db");

let mock = MockServer::start().await;
let mut config = plain_config(&mock.uri());
// isolate first, then pin the key-store path: isolate_databases also
// redirects virtual_keys.database_path, and this test needs a known
// original path to compare the pending change against.
common::isolate_databases(&mut config);
config.virtual_keys.database_path = db_path.to_string_lossy().into_owned();
// Point the save target at a real temp file: PUT /admin/config
// persists the new config to YAML before applying it, and the reload
// endpoint re-reads that same file.
let config_path = db_dir.path().join("config.yaml");
let server = GatewayServer::new(config, Some(config_path.clone()))
.await
.expect("gateway with explicit config path");
let app = server.build_router();

// Seed the ACTIVE store with a key.
let manager = &server.state.virtual_key_manager;
let created = manager
.create_key(CreateKeyParams {
name: Some("original-store".to_string()),
..common::default_create_params()
})
.await
.expect("create key in the active store");

// Sanity: the active store's path is the original one.
assert_eq!(
manager.database_path(),
db_path,
"active store must be the original database"
);

// The pending path exists as an independent store with a different key.
let other_store = KeyStore::new(&other_path).expect("other keystore");
let mut other_key = make_stored_key("other-key", Some(5.0), Some(BudgetWindow::Daily), false);
other_key.name = Some("other-store".to_string());
other_store.create_key(&other_key).expect("create key in other");
drop(other_store);

// The candidate config: identical except for the database_path. The
// in-memory test config binds port 0 (ephemeral); the admin save
// validates the persisted form, so stamp a valid port first.
let mut candidate = server.state.config.read().await.clone();
candidate.server.port = 8080;
candidate.virtual_keys.database_path = other_path.to_string_lossy().into_owned();

// Step 1: dry-run validation of the candidate through the admin API.
    let req = Request::post("/admin/config/validate")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_vec(&candidate).expect("serialize candidate")))
.unwrap();
let resp = app.clone().oneshot(req).await.expect("POST /admin/config/validate");
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
.await
.expect("read validate response");
let body: serde_json::Value =
serde_json::from_slice(&bytes).unwrap_or_else(|_| panic!("non-JSON validate response: {status}"));
assert_eq!(
status,
StatusCode::OK,
"validate must accept the changed-path candidate: {body}"
);
assert_eq!(body["valid"], serde_json::Value::Bool(true), "validate body: {body}");

// Step 2: persist + apply through PUT /admin/config.
    let req = Request::put("/admin/config")
    .header("content-type", "application/json")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::from(serde_json::to_vec(&candidate).expect("serialize config")))
.unwrap();
let resp = app.clone().oneshot(req).await.expect("PUT /admin/config");
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
.await
.expect("read save response");
let body: serde_json::Value =
serde_json::from_slice(&bytes).unwrap_or_else(|_| panic!("non-JSON save response: {status}"));
assert_eq!(
status,
StatusCode::OK,
"save with a changed database_path must succeed: {body}"
);

// The save response reports the restart requirement with active vs pending.
let vk_db = &body["virtual_keys_database"];
assert_eq!(
vk_db["restart_required"], serde_json::Value::Bool(true),
"changed database_path must report restart_required: {body}"
);
let active = vk_db["active_database_path"].as_str().expect("active path");
let pending = vk_db["pending_database_path"].as_str().expect("pending path");
assert_eq!(
std::path::Path::new(active),
db_path,
"active path must still be the original store"
);
assert_eq!(
std::path::Path::new(pending),
other_path,
"pending path must be the newly saved path"
);

// Step 3: hot-reload from disk through POST /admin/config/reload. The
// reload re-reads the persisted file (which names the pending path) and
// must report the SAME restart requirement — never a live store switch.
    let req = Request::post("/admin/config/reload")
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::empty())
.unwrap();
let resp = app.clone().oneshot(req).await.expect("POST /admin/config/reload");
let status = resp.status();
let bytes = axum::body::to_bytes(resp.into_body(), 2 * 1024 * 1024)
.await
.expect("read reload response");
let body: serde_json::Value =
serde_json::from_slice(&bytes).unwrap_or_else(|_| panic!("non-JSON reload response: {status}"));
assert_eq!(
status,
StatusCode::OK,
"reload of the changed-path config must succeed: {body}"
);
let vk_db = &body["virtual_keys_database"];
assert_eq!(
vk_db["restart_required"], serde_json::Value::Bool(true),
"reload must report restart_required for the changed path: {body}"
);
assert_eq!(
std::path::Path::new(vk_db["active_database_path"].as_str().expect("active path")),
db_path,
"reload must report the ORIGINAL store as still active"
);
assert_eq!(
std::path::Path::new(vk_db["pending_database_path"].as_str().expect("pending path")),
other_path,
"reload must report the persisted path as pending"
);
assert_eq!(
body["status"], "ok",
"reload itself succeeds; only the store switch is deferred: {body}"
);

// The active store keeps serving: the original key still resolves and
// the other store's key is still invisible — the switch is pending a
// restart, never applied live.
assert_eq!(manager.database_path(), db_path);
let still_there = manager
.store_for_priority()
.get_key_by_id(&created.id)
.expect("read original key");
assert!(still_there.is_some(), "active store must still hold the original key");
let still_missing = manager
.store_for_priority()
.get_key_by_id("other-key")
.expect("read other key");
assert!(
still_missing.is_none(),
"active store must NOT see the pending store's keys before restart"
);

// And the persisted YAML records the pending path for the restart.
let persisted: Config = serde_yaml::from_str(
&std::fs::read_to_string(&config_path).expect("read persisted config"),
)
.expect("parse persisted config");
assert_eq!(
std::path::Path::new(&persisted.virtual_keys.database_path),
other_path,
"on-disk config must carry the pending path"
);
}
