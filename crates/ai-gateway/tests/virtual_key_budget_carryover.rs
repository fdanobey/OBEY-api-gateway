//! Virtual-key budget carryover (budget-carryover spec) — full-router
//! integration tests.
//!
//! Exercises the VK enforcement funnel via `tower::ServiceExt::oneshot()`
//! with a wiremock provider (and, for the webhook test, a signed wiremock
//! receiver): request → pre-call budget check whose lazy window reset runs
//! the carryover-aware store transaction (`reset_window_counters_with_carryover`,
//! one transaction, anchor CAS) → off-path `record_usage` accrual → durable
//! credit in `keys.db`.
//!
//! Window expiry is simulated deterministically by backdating the durable
//! `window_start_timestamp` anchor through a second short-lived SQLite
//! connection to the isolated `keys.db` (WAL mode allows it) — the same
//! technique `budget_rollover.rs` uses for provider budgets. The auth cache
//! snapshots counters at lookup time and usage writes are off-path, so every
//! enforcement turn invalidates the cached entry before posting (the same
//! discipline `virtual_keys_integration.rs`'s budget-exhaustion test uses to
//! make 429s deterministic).
//!
//! Covers (Reqs 2.1, 2.2, 2.5, 3.1, 3.2, 3.3, 3.5, 3.6, 4.1, 4.3):
//! - lazy window reset accrues credit exactly once (Reqs 2.1, 3.1, 3.5, 3.6)
//! - enforcement admits against the EFFECTIVE budget (limit + credit) and
//! rejects with 429 once spend meets it (Req 2.2)
//! - token budgets stay independent of USD credit (Req 2.5)
//! - restart persists credit without recompute (Req 3.3)
//! - admin hard reset zeroes credit and can never mint (Req 3.2)
//! - flag-off keys keep the pre-feature response shape: no carryover
//! fields anywhere in the detail payload (Req 4.1, flag-off half)
//! - budget alert webhooks evaluate thresholds against the effective limit
//! and carry the carryover facts in the event payload (Req 4.3)

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tower::ServiceExt;
use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::BudgetEventType;
use ai_gateway::config::*;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::models::{BudgetWindow, CreateKeyParams};
use ai_gateway::virtual_keys::VirtualKeyManager;
use ai_gateway::webhooks::events::Scope;

const PROVIDER_NAME: &str = "vk-carryover-provider";
const TEST_MODEL: &str = "gpt-test";

// ---------------------------------------------------------------------------
// Config / plumbing helpers
// ---------------------------------------------------------------------------

fn base_config() -> Config {
    Config {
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
        admin: AdminConfig::default(),
        dashboard: DashboardConfig::default(),
        cors: CorsConfig::default(),
        providers: vec![],
        model_groups: vec![],
        circuit_breaker: CircuitBreakerConfig::default(),
        retry: RetryConfig::default(),
        logging: LoggingConfig::default(),
        semantic_cache: None,
        exact_cache: ExactCacheConfig::default(),
        prometheus: None,
        context: ContextConfig::default(),
        compression: Default::default(),
        memory: None,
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
        structured_output: None,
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

/// Isolate databases into `db_dir` (mirrors `common::isolate_databases`
/// but keeps the directory handle so tests can address `keys.db` directly
/// for anchor backdating).
fn isolated_config(db_dir: &std::path::Path) -> Config {
    let mut config = base_config();
    config.logging.database_path = db_dir.join("logs.db").to_string_lossy().into_owned();
    config.virtual_keys.database_path = db_dir.join("keys.db").to_string_lossy().into_owned();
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

/// $1/M input, $2/M output → 1M prompt + 1M completion = $3.00 per call.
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

/// Enforcement-only rig config (no webhook endpoints, mirroring
/// `budget_rollover.rs`): isolated DBs, one expensive model group,
/// required VK enforcement. Kept as a standalone builder so the restart
/// test can rebuild a second `GatewayServer` from the same recipe.
fn plain_config(upstream_uri: &str, db_dir: &std::path::Path) -> Config {
    let mut config = isolated_config(db_dir);
    config.providers = vec![provider(upstream_uri)];
    config.model_groups = vec![ModelGroup {
        strategy: Default::default(),
        name: "budget-group".to_string(),
        version_fallback_enabled: false,
        compression: None,
        structured_output: None,
        memory: None,
        max_output_tokens: None,
        models: vec![expensive_model()],
    }];
    config.virtual_keys.enforcement = EnforcementMode::Required;
    config
}

/// Mount a mock chat-completions endpoint returning $3.00 of usage
/// (1M prompt + 1M completion at $1/M + $2/M). `expect` counts expected
/// upstream hits (wiremock asserts on drop).
async fn mount_ok_mock(upstream: &MockServer, expect: u64) {
    let body = serde_json::json!({
        "id": "chatcmpl-vk-carryover-test",
        "object": "chat.completion",
        "created": 1700000000_i64,
        "model": TEST_MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 1_000_000,
            "completion_tokens": 1_000_000,
            "total_tokens": 2_000_000
        }
    });
    Mock::given(wm_method("POST"))
        .and(wm_path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(expect)
        .mount(upstream)
        .await;
}

/// Send a chat request authenticated with the created key. The request
/// `model` is the model GROUP name (same convention as the VK alert
/// tests): the middleware resolves rates for the responded model within
/// that group, attributing $3.00 per request.
async fn post_chat(app: axum::Router, bearer: &str, turn: &str) -> StatusCode {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("authorization", format!("Bearer {bearer}"))
        .body(Body::from(
            serde_json::to_string(&serde_json::json!({
                "model": "budget-group",
                "messages": [{"role": "user", "content": format!("hello {turn}")}]
            }))
            .unwrap(),
        ))
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    resp.status()
}

/// Invalidate the key's cached auth entry so the next request's budget
/// check re-reads the durable counters (the auth cache snapshots spend,
/// tokens, credit, and the window anchor at lookup time; usage writes are
/// off-path and never refresh it). Without this, sequential requests keep
/// deciding against the first snapshot and enforcement sequences are
/// nondeterministic — the same discipline `virtual_keys_integration.rs`
/// applies before asserting a 429.
fn invalidate_auth_cache(server: &GatewayServer, raw_key: &str) {
    server
        .state
        .virtual_key_manager
        .invalidate_cache(&VirtualKeyManager::hash_key(raw_key));
}

/// `post_chat` with a prior auth-cache invalidation: each turn's budget
/// check observes the durable store (spend, credit, window anchor).
async fn post_chat_fresh(
    server: &GatewayServer,
    app: axum::Router,
    bearer: &str,
    turn: &str,
) -> StatusCode {
    invalidate_auth_cache(server, bearer);
    post_chat(app, bearer, turn).await
}

/// Backdate the key's durable `window_start_timestamp` anchor by `days`
/// days — simulates an expired (Daily) budget window without waiting on
/// wall-clock time. Opens its own short-lived SQLite connection to the
/// isolated `keys.db` (WAL mode allows the second writer), the same
/// technique `budget_rollover.rs`'s `backdate_window_start` uses.
fn expire_key_window(db_dir: &std::path::Path, key_id: &str, days: i64) {
    let keys_db = db_dir.join("keys.db");
    let conn = rusqlite::Connection::open(&keys_db).expect("open isolated keys.db");
    let epoch = chrono::Utc::now().timestamp() - days * 86_400;
    conn.execute(
        "UPDATE virtual_keys SET window_start_timestamp = ?2 WHERE id = ?1",
        rusqlite::params![key_id, epoch],
    )
    .expect("backdate window_start_timestamp");
}

/// Poll until the key's durable spend AND credit both match the expected
/// values (tolerance 1e-6): the lazy reset's credit commit and the
/// off-path usage write land at different instants.
async fn wait_for_budget_state(
    server: &GatewayServer,
    key_id: &str,
    spend_usd: f64,
    credit_usd: f64,
) -> ai_gateway::virtual_keys::store::KeyBudgetState {
    for _ in 0..200 {
        if let Ok(Some(state)) = server
            .state
            .virtual_key_manager
            .key_budget_state(key_id)
            .await
        {
            if (state.current_spend_usd - spend_usd).abs() < 1e-6
                && (state.carryover_credit - credit_usd).abs() < 1e-6
            {
                return state;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    panic!(
        "budget state for key {key_id} never reached spend {spend_usd} / credit {credit_usd}"
    );
}

/// Fetch the admin key-detail payload (masked `VirtualKeyInfo` view) and
/// parse it as JSON. Also returns the RAW body string so flag-shape tests
/// can assert exact field omission.
async fn get_key_detail_raw(app: axum::Router, key_id: &str) -> (serde_json::Value, String) {
    let req = Request::get(format!("/admin/keys/{key_id}"))
        .body(Body::empty())
        .unwrap();
    let resp = app.oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let raw = String::from_utf8_lossy(&bytes).into_owned();
    let value = serde_json::from_str(&raw).expect("detail body parses as JSON");
    (value, raw)
}

/// Fetch the admin key-detail payload as parsed JSON.
async fn get_key_detail(app: axum::Router, key_id: &str) -> serde_json::Value {
    get_key_detail_raw(app, key_id).await.0
}

fn create_defaults() -> CreateKeyParams {
    CreateKeyParams {
        name: None,
        budget_limit_usd: None,
        token_budget: None,
        budget_window: None,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_in: None,
        loop_detection: None,
        priority: None,
        budget_carryover: None,
    }
}

/// Enforcement-only rig: upstream mock, isolated DBs, required VK
/// enforcement, budget-group model group, NO webhook endpoints (mirror of
/// `budget_rollover.rs` — exhaustion ledger events fire but nothing is
/// delivered, keeping enforcement tests free of webhook bookkeeping).
async fn rig_plain(
    upstream_expect: u64,
) -> (GatewayServer, axum::Router, MockServer, tempfile::TempDir) {
    let upstream = MockServer::start().await;
    let db_dir = tempfile::tempdir().expect("temp dir");
    let config = plain_config(&upstream.uri(), db_dir.path());
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();
    mount_ok_mock(&upstream, upstream_expect).await;
    (server, app, upstream, db_dir)
}

// ---------------------------------------------------------------------------
// Accrual at a rolled window + effective-budget enforcement (Reqs 2.1, 2.2)
// ---------------------------------------------------------------------------

/// Validates: Requirements 2.1, 2.2
///
/// Limit $10, Daily window, carryover on. Two calls spend $6; the anchor
/// is backdated to yesterday. The next call's budget check lazily rolls
/// the window: spend resets to $0, credit accrues to $4
/// (`clamp(0 + 10 − 6, 0, cap)`), and the call is admitted against the
/// EFFECTIVE budget of $14. Enforcement then admits while spend is below
/// 14 and rejects with 429 once spend meets it: spend sequence 3, 6, 9,
/// 12, 15 — the call landing at 15 is allowed (pre-call check 12 < 14),
/// the next call 429s (15 ≥ 14), and the final durable state is spend $15
/// with credit $4 intact (the accrual is never rewritten by later spend).
#[tokio::test]
async fn accrual_at_rolled_window_enforces_effective_budget() {
    let (server, app, _upstream, db_dir) = rig_plain(7).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-accrual-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Creation window: two $3.00 calls → $6.00 durable spend.
    for turn in ["one", "two"] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
    }
    wait_for_budget_state(&server, &created.id, 6.0, 0.0).await;

    // Expire the window (backdate the anchor one day).
    expire_key_window(db_dir.path(), &created.id, 1);

    // The lazy reset runs before the skip decision: the key is re-admitted
    // (spend $0 + $3 = $3 < effective $14) and credit $4.0 accrues.
    let status = post_chat_fresh(&server, app.clone(), &created.key, "three").await;
    assert_eq!(
        status,
        StatusCode::OK,
        "expired carryover window must roll over before the budget check"
    );
    let state = wait_for_budget_state(&server, &created.id, 3.0, 4.0).await;
    assert_eq!(state.budget_limit_usd, Some(10.0));
    assert!(state.budget_carryover, "flag stays on after the accrual");
    // Effective budget 10 + 4 = 14 (Req 2.2), derivable from the state.

    // Enforcement against the effective budget: spends 6, 9, 12 stay under
    // 14; the call landing at 15 is admitted (pre-call spend 12 < 14).
    for (turn, spend) in [("four", 6.0), ("five", 9.0), ("six", 12.0), ("seven", 15.0)] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
        wait_for_budget_state(&server, &created.id, spend, 4.0).await;
    }

    // Spend 15 ≥ effective 14 → the next call is rejected with 429 before
    // forwarding (never reaches the upstream mock).
    let status = post_chat_fresh(&server, app.clone(), &created.key, "eight").await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "spend meeting the effective budget must reject with 429"
    );

    // Final durable truth: spend $15, credit $4, anchor current.
    let state = wait_for_budget_state(&server, &created.id, 15.0, 4.0).await;
    let anchor_age = chrono::Utc::now()
        .signed_duration_since(state.window_start.expect("anchor present"))
        .num_seconds();
    assert!(anchor_age < 60, "anchor must be the post-reset instant");
}

// ---------------------------------------------------------------------------
// Token budgets stay independent of USD credit (Req 2.5)
// ---------------------------------------------------------------------------

/// Validates: Requirement 2.5
///
/// A carryover key with a small token budget rejects with 429
/// (TokenBudgetExhausted) as soon as durable tokens meet the budget —
/// regardless of a healthy USD position and (per Req 2.5) regardless of
/// any accrued credit, which never applies to the token counter. Each
/// call consumes 2M tokens; a 2M budget admits exactly one call, and the
/// second rejects with 429 even though USD spend ($3 of a $10 effective
/// allowance) is nowhere near exhausted.
#[tokio::test]
async fn token_budget_unaffected_by_usd_credit() {
    let (server, app, _upstream, _db_dir) = rig_plain(1).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-token-budget-key".to_string()),
            budget_limit_usd: Some(10.0),
            token_budget: Some(2_000_000),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Call one: 2M tokens exactly meets the 2M budget AFTER the response,
    // so the call itself succeeds (the check is pre-call).
    let status = post_chat_fresh(&server, app.clone(), &created.key, "one").await;
    assert_eq!(status, StatusCode::OK);

 // Wait for the off-path usage write: 2M tokens, $3.00 spend.
 wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;
    // Cross the token line durably (2M ≥ 2M): record a zero-cost usage row
    // whose token delta pushes the counter past the budget without
    // touching USD spend, keeping the USD position unambiguously healthy.
    server
        .state
        .virtual_key_manager
        .record_usage(ai_gateway::virtual_keys::models::UsageRecord {
            key_id: created.id.clone(),
            model_group: "budget-group".to_string(),
            model: TEST_MODEL.to_string(),
            input_tokens: 0,
            output_tokens: 1,
            cost_usd: 0.0,
            timestamp: chrono::Utc::now(),
        })
        .await
        .unwrap();

    // Call two: durable tokens (2_000_001) meet the 2M budget → 429 with
    // the TokenBudgetExhausted semantics (asserted via the status code,
    // which both budget variants share). USD spend of $3.00 against a $10
    // limit with zero credit is irrelevant — and credit never rescues a
    // token rejection.
    let status = post_chat_fresh(&server, app.clone(), &created.key, "two").await;
    assert_eq!(
        status,
        StatusCode::TOO_MANY_REQUESTS,
        "token budget exhaustion must reject with 429 independently of USD credit"
    );

    // Token counter semantics preserved: durable tokens 2_000_001 (via the
    // admin detail payload, which exposes `current_tokens_used`), USD spend
    // exactly $3.00, credit still zero (no window rolled).
    let state = wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;
 assert_eq!(state.budget_limit_usd, Some(10.0));
 assert!((state.carryover_credit - 0.0).abs() < 1e-6);
 let detail = get_key_detail(app.clone(), &created.id).await;
 assert_eq!(detail["current_tokens_used"], serde_json::json!(2_000_001));
}

// ---------------------------------------------------------------------------
// Multi-window idle gap accrues once (Req 3.6)
// ---------------------------------------------------------------------------

/// Validates: Requirement 3.6
///
/// Limit $10, spend $6, then the anchor is backdated TWO days (a
/// multi-window idle gap). The next call's lazy reset computes the credit
/// ONCE from the durable anchor window's facts: credit $4.0 (not 2×$4),
/// spend resets and the one call lands at $3.00.
#[tokio::test]
async fn multi_window_idle_gap_accrues_once() {
    let (server, app, _upstream, db_dir) = rig_plain(3).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-idle-gap-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Creation window: $6.00 of durable spend.
    for turn in ["one", "two"] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
    }
    wait_for_budget_state(&server, &created.id, 6.0, 0.0).await;

    // TWO windows of idle gap.
    expire_key_window(db_dir.path(), &created.id, 2);

    // One call: the lazy reset accrues the credit exactly once.
    let status = post_chat_fresh(&server, app.clone(), &created.key, "three").await;
    assert_eq!(status, StatusCode::OK);
    let state = wait_for_budget_state(&server, &created.id, 3.0, 4.0).await;
    assert_eq!(
        state.budget_limit_usd,
        Some(10.0),
        "limit never rewritten by carryover"
    );
    assert!(
        (state.carryover_credit - 4.0).abs() < 1e-6,
        "idle gap must accrue once: credit {} (expected 4.0), not per-window",
        state.carryover_credit
    );
}

// ---------------------------------------------------------------------------
// Restart persistence without recompute (Req 3.3)
// ---------------------------------------------------------------------------

/// Validates: Requirement 3.3
///
/// Build credit (spend $6, backdate, one call → credit $4, spend $3),
/// drop the server, then build a SECOND `GatewayServer` over the same
/// isolated db_dir: the durable credit survives verbatim (no recompute,
/// the backdated anchor is NOT re-applied — the post-reset anchor is
/// current, so no second accrual runs) and stays applied to the next
/// budget decision.
#[tokio::test]
async fn restart_persists_credit_without_recompute() {
    let upstream = MockServer::start().await;
    let db_dir = tempfile::tempdir().expect("temp dir");
    // Two warmup calls + the rolled-window call + the post-restart call.
    mount_ok_mock(&upstream, 4).await;

    let config = plain_config(&upstream.uri(), db_dir.path());
    let server = GatewayServer::new(config, None).await.unwrap();
    let app = server.build_router();

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-restart-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // First life: $6 spend, expire, one call → credit $4, spend $3.
    for turn in ["one", "two"] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
    }
    wait_for_budget_state(&server, &created.id, 6.0, 0.0).await;
    expire_key_window(db_dir.path(), &created.id, 1);
    let status = post_chat_fresh(&server, app.clone(), &created.key, "three").await;
    assert_eq!(status, StatusCode::OK);
    let before = wait_for_budget_state(&server, &created.id, 3.0, 4.0).await;
    let anchor_before = before.window_start.expect("post-reset anchor");

    // Drop the first server (and its app) — the only handle to the
    // runtime state; keys.db is the durable truth.
    drop(app);
    drop(server);

    // Restart on the same db_dir: rebuild the server over the same recipe.
    let config_two = plain_config(&upstream.uri(), db_dir.path());
    let server_two = GatewayServer::new(config_two, None).await.unwrap();
    let app_two = server_two.build_router();

    // Credit survives verbatim; the anchor is the SAME post-reset instant
    // (restart never recomputes: window_expired is false against the
    // current anchor, so no second accrual runs).
    let after = wait_for_budget_state(&server_two, &created.id, 3.0, 4.0).await;
    assert_eq!(after.window_start, Some(anchor_before));
    assert!(
        (after.carryover_credit - before.carryover_credit).abs() < 1e-6,
        "credit must survive restart without recompute"
    );

    // The rebuilt enforcement applies the credit: spend $3 < effective $14
    // admits one more call (landing at $6); a fresh-window 429-vs-OK is
    // not asserted here — restart applicability is the point.
    let status = post_chat_fresh(&server_two, app_two, &created.key, "four").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server_two, &created.id, 6.0, 4.0).await;
}

// ---------------------------------------------------------------------------
// Concurrent lazy resets accrue once (Req 3.5)
// ---------------------------------------------------------------------------

/// Validates: Requirement 3.5
///
/// Limit $10, spend $6, backdate one day, then TWO calls race
/// (tokio::join!). Both budget checks observe the expired anchor; the
/// store's transactional compare-and-set lets exactly ONE accrual commit:
/// credit $4.0 (never 8.0), both calls land their usage (spend $6 for
/// the pair), and the anchor is current.
#[tokio::test]
async fn concurrent_lazy_reset_accrues_once() {
    let (server, app, upstream, db_dir) = rig_plain(4).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-concurrent-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Creation window: $6.00 durable spend.
    for turn in ["one", "two"] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
    }
    wait_for_budget_state(&server, &created.id, 6.0, 0.0).await;

    // Expire, then fire two requests CONCURRENTLY against the same
    // backdated anchor.
    expire_key_window(db_dir.path(), &created.id, 1);
    let (status_a, status_b) = tokio::join!(
        post_chat_fresh(&server, app.clone(), &created.key, "three-a"),
        post_chat_fresh(&server, app.clone(), &created.key, "three-b"),
    );
    assert_eq!(status_a, StatusCode::OK);
    assert_eq!(status_b, StatusCode::OK);

    // Exactly one accrual: credit 4.0 (tolerance 1e-6), both calls'
    // usage landed (spend $6.00 for the fresh window), anchor current.
    let state = wait_for_budget_state(&server, &created.id, 6.0, 4.0).await;
    assert!(
        (state.carryover_credit - 4.0).abs() < 1e-6,
        "concurrent lazy resets must accrue exactly once: credit {}",
        state.carryover_credit
    );
    let anchor_age = chrono::Utc::now()
        .signed_duration_since(state.window_start.expect("anchor present"))
        .num_seconds();
    assert!(anchor_age < 60, "anchor must be the post-reset instant");

    // The upstream mock saw exactly the two warmup + two concurrent calls.
    let hits = upstream.received_requests().await.unwrap().len();
    assert_eq!(hits, 4, "two warmup + two concurrent upstream calls");
}

// ---------------------------------------------------------------------------
// Webhook receiver rig (only the alert-parity test needs deliveries)
// ---------------------------------------------------------------------------

/// Rig WITH the signed webhook receiver (template rig shape): upstream
/// mock, receiver, isolated DBs, required VK enforcement.
async fn rig_with_receiver(
 upstream_expect: u64,
) -> (GatewayServer, axum::Router, MockServer, MockServer, tempfile::TempDir) {
 let upstream = MockServer::start().await;
 let receiver = MockServer::start().await;
 let db_dir = tempfile::tempdir().expect("temp dir");

 let mut config = plain_config(&upstream.uri(), db_dir.path());
 crate::common::configure_webhook_receiver(&mut config, &receiver);

 let server = GatewayServer::new(config, None).await.unwrap();
 let app = server.build_router();
 mount_ok_mock(&upstream, upstream_expect).await;
 crate::common::mount_webhook_ok(&receiver).await;
 (server, app, upstream, receiver, db_dir)
}

// ---------------------------------------------------------------------------
// Alert parity: thresholds and payloads use the effective limit (Req 4.3)
// ---------------------------------------------------------------------------

/// Validates: Requirement 4.3 (and 4.4 payload fields)
///
/// Limit $10, carryover on, Daily. One call spends $3; backdating the
/// anchor makes the next call's lazy reset accrue credit $7 (10 − 3) →
/// effective budget $17. Calls then accumulate against 17: warn at
/// ≥ 13.6 (spend $15, the 6th accrual), exhausted at ≥ 17 (spend $18,
/// the 7th accrual, which itself returns OK — the check is pre-call).
/// Exactly two deliveries, both signed, both carrying
/// `carryover_credit_usd: 7` / `carryover_effective_limit_usd: 17` and
/// the effective `limit_usd: 17`. An 8th call 429s (spend 18 ≥ 17).
#[tokio::test]
async fn budget_exhausted_webhook_uses_effective_limit() {
    let (server, app, _upstream, receiver, db_dir) = rig_with_receiver(7).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-webhook-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Accrual #1: $3.00 in the creation window (below the 80% warn line
    // of the base limit — nothing fires).
    let status = post_chat_fresh(&server, app.clone(), &created.key, "one").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;

    // Expire: the next check accrues credit $7 → effective $17.
    expire_key_window(db_dir.path(), &created.id, 1);

    // Calls 2..7: the fresh window's spends land at 3, 6, 9, 12, 15, 18
    // (the lazy reset zeroed the counters before call two) against the
    // effective 17. Warn fires at 15 (≥ 80% of 17 = 13.6); exhausted at
    // 18 (≥ 17). The call landing at 18 is still admitted (pre-call
    // spend 15 < 17).
    let mut spend = 0.0;
    for turn in [
        "two", "three", "four", "five", "six", "seven",
    ] {
        let status = post_chat_fresh(&server, app.clone(), &created.key, turn).await;
        assert_eq!(status, StatusCode::OK);
        spend += 3.0;
        wait_for_budget_state(&server, &created.id, spend, 7.0).await;
    }

    // Exactly warn + exhausted, nothing else (the creation-window accrual
    // stayed under every line; forecast projections are gated by elapsed
    // window time and cannot fire on a seconds-old anchor).
    let deliveries = crate::common::wait_for_deliveries(&receiver, 2).await;
    assert_eq!(deliveries.len(), 2, "warning + exhausted, exactly");
    for delivery in &deliveries {
        assert!(
            !String::from_utf8_lossy(&delivery.body).contains("vk_"),
            "event payload must never contain the vk_ key secret"
        );
    }
    let first = crate::common::verify_signature_and_parse(&deliveries[0]);
    let second = crate::common::verify_signature_and_parse(&deliveries[1]);
    let types = [first.event_type, second.event_type];
    assert!(
        types.contains(&BudgetEventType::BudgetWarning)
            && types.contains(&BudgetEventType::BudgetExhausted),
        "expected warning + exhausted, got {types:?}"
    );
    let (warn, exhausted) = if first.event_type == BudgetEventType::BudgetWarning {
        (&first, &second)
    } else {
        (&second, &first)
    };
    for event in [warn, exhausted] {
        assert_eq!(event.data.scope, Scope::VirtualKey);
        assert_eq!(event.data.key_id.as_deref(), Some(created.id.as_str()));
        // Evaluation limit is the EFFECTIVE budget (Req 4.3), and the
        // carryover facts ride the payload (Req 4.4).
        assert_eq!(event.data.limit_usd, Some(17.0));
        assert_eq!(event.data.carryover_credit_usd, Some(7.0));
        assert_eq!(event.data.carryover_effective_limit_usd, Some(17.0));
    }
    assert_eq!(warn.data.spent_usd, Some(15.0));
    assert_eq!(exhausted.data.spent_usd, Some(18.0));
    assert_eq!(warn.data.percent, Some(80));

    // The 8th call 429s: spend 18 meets the effective 17 (never
    // forwarded — the upstream mock's expect count stays 7).
    let status = post_chat_fresh(&server, app.clone(), &created.key, "eight").await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
}

// ---------------------------------------------------------------------------
// Admin hard reset zeroes credit and can never mint (Req 3.2)
// ---------------------------------------------------------------------------

/// Send one admin request through the router and return the status plus
/// the RAW body string (so flag-shape tests can assert exact field
/// omission on the wire bytes).
async fn admin_request(app: axum::Router, method: &str, uri: String) -> (StatusCode, String) {
    let request = Request::builder()
    .method(method)
    .uri(uri)
    .header("x-requested-with", "XMLHttpRequest")
    .body(Body::empty())
    .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("admin response body");
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

/// Validates: Requirement 3.2
///
/// Carryover key with accrued credit (limit 10, spend 3, credit 7 after
/// the backdate+call pattern): `POST /admin/keys/{id}/reset` → 200 with
/// `previous.carryover_credit_usd == 7.0` and `previous.spend_usd == 3.0`;
/// the detail shows credit 0.0 with the flag still on and the carryover
/// fields present (effective limit back to the base 10). A SECOND reset
/// echoes zeros — repeated resets can never mint allowance.
#[tokio::test]
async fn admin_hard_reset_zeroes_credit_and_cannot_mint() {
    let (server, app, _upstream, db_dir) = rig_plain(2).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("carryover-admin-reset-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Build the credit: $3 spend, expire, one call → credit 7, spend 3.
    let status = post_chat_fresh(&server, app.clone(), &created.key, "one").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;
    expire_key_window(db_dir.path(), &created.id, 1);
    let status = post_chat_fresh(&server, app.clone(), &created.key, "two").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server, &created.id, 3.0, 7.0).await;

    // Hard reset: echoes the cleared spend AND credit.
    let (status, body) = admin_request(
        app.clone(),
        "POST",
        format!("/admin/keys/{}/reset", created.id),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body: serde_json::Value = serde_json::from_str(&body).expect("reset body is JSON");
    assert_eq!(body["previous"]["spend_usd"], serde_json::json!(3.0));
    assert_eq!(body["previous"]["carryover_credit_usd"], serde_json::json!(7.0));

    // Detail: credit zeroed, flag untouched, carryover fields present
    // (effective limit back to the base limit).
    let (status, detail_raw) =
        admin_request(app.clone(), "GET", format!("/admin/keys/{}", created.id)).await;
    assert_eq!(status, StatusCode::OK);
    let detail: serde_json::Value =
        serde_json::from_str(&detail_raw).expect("detail body is JSON");
    assert_eq!(detail["budget_carryover"], serde_json::json!(true));
    assert_eq!(detail["carryover_credit_usd"], serde_json::json!(0.0));
    assert_eq!(detail["carryover_effective_limit_usd"], serde_json::json!(10.0));
    assert_eq!(detail["current_spend_usd"], serde_json::json!(0.0));

    // Second reset: echoes zeros — no minting.
    let (status, body) = admin_request(
        app.clone(),
        "POST",
        format!("/admin/keys/{}/reset", created.id),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body: serde_json::Value = serde_json::from_str(&body).expect("reset body is JSON");
    assert_eq!(body["previous"]["spend_usd"], serde_json::json!(0.0));
    assert_eq!(body["previous"]["carryover_credit_usd"], serde_json::json!(0.0));

    // Credit stays zero after the repeat reset.
    let (_, detail_raw) = admin_request(app, "GET", format!("/admin/keys/{}", created.id)).await;
    let detail: serde_json::Value =
        serde_json::from_str(&detail_raw).expect("detail body is JSON");
    assert_eq!(detail["carryover_credit_usd"], serde_json::json!(0.0));
}

// ---------------------------------------------------------------------------
// Flag-off keys keep the pre-feature shape (Req 4.1, flag-off half)
// ---------------------------------------------------------------------------

/// Validates: Requirement 4.1 (flag-off half)
///
/// Identical setup to the accrual test but `budget_carryover: None`:
/// the backdated window still lazily resets (spend $3 after one call,
/// credit stays 0), and the detail response body contains NO carryover
/// keys at all — the raw body string never contains "carryover", so the
/// pre-feature response shape is byte-identical.
#[tokio::test]
async fn flag_off_key_keeps_pre_feature_shape() {
    let (server, app, _upstream, db_dir) = rig_plain(2).await;

    let created = server
        .state
        .virtual_key_manager
        .create_key(CreateKeyParams {
            name: Some("plain-window-key".to_string()),
            budget_limit_usd: Some(10.0),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Spend $3, expire, one call: the window resets (spend 3) but no
    // credit accrues (flag off).
    let status = post_chat_fresh(&server, app.clone(), &created.key, "one").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;
    expire_key_window(db_dir.path(), &created.id, 1);
    let status = post_chat_fresh(&server, app.clone(), &created.key, "two").await;
    assert_eq!(status, StatusCode::OK);
    wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;

    // Flag-off durable state: carryover flag false, credit zero.
    let state = wait_for_budget_state(&server, &created.id, 3.0, 0.0).await;
    assert!(!state.budget_carryover);

    // The detail payload omits EVERY carryover field (including the
    // flag itself): the raw wire bytes never contain "carryover".
    let (status, detail_raw) = admin_request(app, "GET", format!("/admin/keys/{}", created.id)).await;
    assert_eq!(status, StatusCode::OK);
    assert!(
        !detail_raw.contains("carryover"),
        "flag-off detail must omit every carryover field, got: {detail_raw}"
    );
}
