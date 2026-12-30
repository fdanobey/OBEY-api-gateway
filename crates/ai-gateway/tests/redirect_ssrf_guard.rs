//! Redirect-based SSRF guard on provider dispatch clients
//! (routing-failover-remediation Task 4, F-06 + redirect-error half of F-23).
//!
//! Both provider client constructors (`get_or_create_http_client` and
//! `GeminiDispatchClient::new`) apply `security::outbound_fetch`'s guarded
//! redirect policy: every redirect hop is re-resolved and re-validated, so an
//! upstream 30x can never re-POST the gateway's request body to a loopback /
//! private / metadata address.
//!
//! Two layers are covered:
//! - a full gateway failover: the primary upstream answers 302 pointing at a
//!   LIVE loopback service that would have answered if followed, the gateway
//!   refuses the redirect (loopback service never contacted), and the request
//!   succeeds through the healthy fallback;
//! - a focused check that exercises the dispatch client directly through
//!   `Router::get_http_client` and pins the refusal to the dedicated
//!   `GatewayError::RedirectRefused` variant (content-free, distinct from
//!   `GatewayError::Network`) so Task 15 can classify it for failover.
//!
//! Every mock lives on loopback `http`, so the tests enable
//! `security.outbound_fetch.caller.allow_http`: the redirect hop then clears
//! the scheme check and the ONLY remaining rejection reason is the loopback
//! IP class — the exact rule F-06 mandates (mirrors the convention of
//! `redirect_policy_revalidates_and_stops_on_loopback_hop` in
//! `security/outbound_fetch.rs`).

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use tokio::sync::RwLock;
use tower::ServiceExt;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::config::{Config, ProviderConnectionPoolConfig};
use ai_gateway::error::GatewayError;
use ai_gateway::gateway::GatewayServer;
use ai_gateway::metrics::Metrics;
use ai_gateway::router::retry_policy::{RetryDecision, classify};
use ai_gateway::router::router::Router;

use crate::common;

/// Wall-clock budget per scenario.
const SCENARIO_TIMEOUT: Duration = Duration::from_secs(30);

const REDIRECT_GROUP: &str = "redirect-group";

/// SSE turn the buffered dispatch reassembles, tagged with the serving
/// provider so the tests can tell who actually answered.
fn sse_turn(content: &str) -> String {
    format!(
        concat!(
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"{content}\"}}}}],\"usage\":null}}\n\n",
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}],\"usage\":null}}\n\n",
            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"gpt-4\",\"choices\":[],\"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":2,\"total_tokens\":3}}}}\n\n",
            "data: [DONE]\n\n",
        ),
        content = content
    )
}

/// Loopback `http` is what every wiremock server binds; allowing it removes
/// the scheme check from the rejection path so the loopback IP class is the
/// pinned reason (see module docs).
fn allow_loopback_http_redirects(config: &mut Config) {
    config.security.outbound_fetch.caller.allow_http = true;
}

fn chat_request() -> Request<Body> {
    let body = serde_json::json!({
        "model": REDIRECT_GROUP,
        "messages": [{ "role": "user", "content": "redirect ssrf probe" }],
        "stream": false
    })
    .to_string();
    Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap()
}

/// Two-provider scenario: primary (priority 1) + fallback (priority 2),
/// zero backoff / no jitter so the failover stays wall-clock bounded.
///
/// `max_retries_per_provider` is a parameter because the failover ledger
/// assertions run with a budget >= 1: a refused redirect must consume NO
/// same-provider retry — the primary is contacted exactly once before the
/// failover.
fn scenario_config(
primary_base_url: &str,
fallback_base_url: &str,
max_retries_per_provider: u32,
) -> Config {
let mut config: Config = serde_json::from_value(serde_json::json!({
"server": { "host": "127.0.0.1", "port": 0 },
"providers": [
{
"name": "redirect-primary",
"type": "openai",
"base_url": primary_base_url
},
{
"name": "redirect-fallback",
"type": "openai",
"base_url": fallback_base_url
}
],
"model_groups": [{
"name": REDIRECT_GROUP,
"models": [
{ "provider": "redirect-primary", "model": "gpt-4", "priority": 1 },
{ "provider": "redirect-fallback", "model": "gpt-4", "priority": 2 }
]
}]
}))
.expect("redirect scenario configuration should deserialize");
config.retry.max_retries_per_provider = max_retries_per_provider;
config.retry.backoff_sequence_seconds = vec![1];
config.retry.jitter_enabled = false;
// Affinity mechanisms would otherwise skip the primary or serve the
// request from cache, leaving the redirecting mock unexercised.
config.exact_cache.enabled = false;
config.cache_aware_routing.stickiness_ttl_seconds = 0;
allow_loopback_http_redirects(&mut config);
common::isolate_databases(&mut config);
config
}

async fn scenario_app(config: Config) -> axum::Router {
    let server = GatewayServer::new(config, None).await.unwrap();
    server.build_router()
}

/// The refusal is not a generic network error: it is the dedicated,
/// content-free `RedirectRefused` variant, and the unified retry table
/// classifies it as FailOver (the arm itself lands in Task 15 — this
/// assertion pins the contract it must honor).
#[test]
fn redirect_refusal_is_dedicated_variant_and_classifies_for_failover() {
    let err = GatewayError::RedirectRefused;
    assert!(
        !matches!(err, GatewayError::Network(_)),
        "redirect refusal must not be a generic Network error"
    );
    let rendered = err.to_string();
    assert!(
        !rendered.contains("://") && !rendered.contains("http"),
        "redirect refusal must not carry a URL: {rendered}"
    );
    assert_eq!(err.status_code(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        classify(&GatewayError::RedirectRefused),
        RetryDecision::FailOver,
        "Task 15 must classify RedirectRefused as FailOver"
    );
}

/// Focused layer: the dispatch client refuses a 302 whose Location is a
/// loopback address, instead of following it to the internal target.
#[tokio::test]
async fn dispatch_client_refuses_redirect_to_loopback() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(302).insert_header("Location", "http://127.0.0.1:1/steal"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let mut config: Config = serde_json::from_value(serde_json::json!({
        "server": { "host": "127.0.0.1", "port": 0 },
        "providers": [{
            "name": "redirect-primary",
            "type": "openai",
            "base_url": format!("{}/v1", server.uri())
        }],
        "model_groups": [{
            "name": REDIRECT_GROUP,
            "models": [{ "provider": "redirect-primary", "model": "gpt-4", "priority": 1 }]
        }]
    }))
    .expect("focused redirect configuration should deserialize");
    allow_loopback_http_redirects(&mut config);
    common::isolate_databases(&mut config);

    let router = Router::new(Arc::new(RwLock::new(config)), Arc::new(Metrics::new()));
    let client = router
        .get_http_client("redirect-primary", &ProviderConnectionPoolConfig::default())
        .expect("client should build");

    let url = format!("{}/v1/chat/completions", server.uri());
    let err = client
        .post(&url)
        .json(&serde_json::json!({ "model": "gpt-4", "messages": [] }))
        .send()
        .await
        .expect_err("redirect to loopback must be refused");
    assert!(
        err.is_redirect(),
        "refusal must surface as a redirect-policy error, got: {err}"
    );
    // reqwest wraps policy errors in `error following redirect for url …`;
    // render the full source chain so the guard's reason is visible.
    let mut rendered = err.to_string();
    let mut source = std::error::Error::source(&err);
    while let Some(cause) = source {
        rendered.push_str(" | ");
        rendered.push_str(&cause.to_string());
        source = std::error::Error::source(cause);
    }
    assert!(
        rendered.contains("127.0.0.1"),
        "refusal must name the refused hop host: {rendered}"
    );
    assert!(
        rendered.contains("loopback"),
        "refusal must be the loopback IP reason (http was allowed): {rendered}"
    );
assert!(
!rendered.contains("scheme"),
"scheme was allowed; must not appear: {rendered}"
);
}

/// F-23 ledger layer: a refused redirect records the first attempt with
/// the dedicated `redirect_refused` error class (never `network_error`),
/// and with `max_retries_per_provider >= 1` the refused provider is
/// contacted exactly once — the retry table's FailOver arm fires
/// immediately instead of retrying the same provider.
#[tokio::test]
async fn redirect_refusal_records_redirect_refused_class_and_never_retries() {
let server = MockServer::start().await;
Mock::given(method("POST"))
.and(path("/v1/chat/completions"))
.respond_with(
ResponseTemplate::new(302).insert_header("Location", "http://127.0.0.1:1/steal"),
)
.expect(1)
.mount(&server)
.await;

let mut config: Config = serde_json::from_value(serde_json::json!({
"server": { "host": "127.0.0.1", "port": 0 },
"providers": [{
"name": "redirect-primary",
"type": "openai",
"base_url": format!("{}/v1", server.uri())
}],
"model_groups": [{
"name": REDIRECT_GROUP,
"models": [{ "provider": "redirect-primary", "model": "gpt-4", "priority": 1 }]
}]
}))
.expect("ledger redirect configuration should deserialize");
config.retry.max_retries_per_provider = 1;
config.retry.backoff_sequence_seconds = vec![1];
config.retry.jitter_enabled = false;
config.exact_cache.enabled = false;
allow_loopback_http_redirects(&mut config);
common::isolate_databases(&mut config);

let router = Router::new(Arc::new(RwLock::new(config)), Arc::new(Metrics::new()));
let registry = ai_gateway::active_requests::ActiveRequestRegistry::new();
let handle = registry.register(ai_gateway::active_requests::ActiveRequestInfo {
trace_id: "trace-redirect-refused".to_string(),
requested_model: REDIRECT_GROUP.to_string(),
model_group: None,
provider: None,
model: None,
attempt: 0,
phase: ai_gateway::active_requests::ActivePhase::Pending,
stall_reason: None,
last_error: None,
virtual_key_id: None,
started_at_ms: 0,
kind: ai_gateway::active_requests::RequestKind::Chat,
origin: None,
smart_routing_logged: false,
failed_attempts: Vec::new(),
attempt_rows_total: 0,
rate_limit_wait_done: false,
outcome_logged: false,
breaker_skips_recorded: false,
deprecation_skips_recorded: false,
 reasoning_relay: None,
 suppress_reasoning_content_relay: false,
 served_model: None,
 });

let request = serde_json::from_value(serde_json::json!({
"model": REDIRECT_GROUP,
"messages": [{ "role": "user", "content": "redirect ssrf probe" }],
"stream": false
}))
.expect("request should deserialize");
let result = router
.route_request(&request, Some(handle.clone()), Default::default(), false)
.await;
assert!(
result.is_err(),
"no healthy provider remains after the refusal"
);

let attempts = handle.take_failed_attempts();
assert!(
!attempts.is_empty(),
"the refused try must land in the attempt ledger"
);
assert_eq!(
attempts[0].error_class.as_deref(),
Some("redirect_refused"),
"the first attempt's error class must be `redirect_refused`, got {:?}",
attempts[0].error_class
);

// The mock's `.expect(1)` plus this count pin the no-same-provider-retry
// contract: exactly one real upstream request.
let hits = server.received_requests().await.unwrap_or_default();
assert_eq!(
hits.len(),
1,
"a refused redirect must not consume a same-provider retry"
);
}

/// Full failover: the primary 302s at a LIVE loopback service (the SSRF
/// target). The gateway must refuse the redirect — the internal service
/// never sees a request — and serve the client from the healthy fallback.
#[tokio::test]
async fn redirect_to_loopback_is_refused_and_fails_over() {
    let primary = MockServer::start().await;
    let internal = MockServer::start().await;
    let fallback = MockServer::start().await;

    // The SSRF target: an internal service that WOULD answer if followed.
    // No method matcher: reqwest rewrites 302 to GET, but any hit is a leak.
    Mock::given(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_turn("INTERNAL REACHED")),
        )
        .mount(&internal)
        .await;

    // Hostile/misconfigured primary: bounces the POST at that internal URL.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(302).insert_header(
                "Location",
                format!("{}/v1/chat/completions", internal.uri()),
            ),
        )
        .expect(1)
        .mount(&primary)
        .await;

    // Healthy fallback on the buffered-dispatch path.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_turn("fallback ok")),
        )
        .mount(&fallback)
        .await;

let app = scenario_app(scenario_config(
&format!("{}/v1", primary.uri()),
&format!("{}/v1", fallback.uri()),
// >= 1 proves the refusal consumes no same-provider retry.
1,
))
.await;

let outcome = tokio::time::timeout(SCENARIO_TIMEOUT, app.oneshot(chat_request())).await;
let response = outcome
.expect("redirect failover should complete within the scenario budget")
.expect("infallible router should yield a response");

assert_eq!(
response.status(),
StatusCode::OK,
"refused redirect must fail over to the healthy fallback, not surface as an error"
);
// F-23: the refusal surfaces as the dedicated `redirect_refused` class —
// observable here via the attempt-count response header on the fallback
// response (the refused try is one ledger row, the fallback the send).
assert_eq!(
response.headers().get("x-obey-attempt-count").and_then(|v| v.to_str().ok()),
Some("2"),
"exactly one refused try plus the successful fallback send"
);
let body = axum::body::to_bytes(response.into_body(), usize::MAX)
.await
.unwrap();
let text = String::from_utf8_lossy(&body);
assert!(
text.contains("fallback ok"),
"response must come from the fallback provider: {text}"
);
assert!(
!text.contains("INTERNAL REACHED"),
"internal SSRF target content must never reach the client: {text}"
);
let leaked = internal.received_requests().await.unwrap_or_default();
assert!(
leaked.is_empty(),
"the loopback SSRF target must never be contacted, got {} request(s)",
leaked.len()
);
// No same-provider retry: the redirecting primary saw exactly ONE
// request even though `max_retries_per_provider` was 1.
let primary_hits = primary.received_requests().await.unwrap_or_default();
assert_eq!(
primary_hits.len(),
1,
"a refused redirect must fail over immediately, not retry the same provider"
);
}
