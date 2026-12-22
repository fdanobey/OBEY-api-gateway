//! Route-level integration tests pinning the admin auth hardening from the
//! `admin-panel-parity-remediation` spec (F-02, F-03, F-04 legs):
//!
//! - CSRF rejection of state-changing admin requests without a trusted-origin
//!   indicator (Req 2) — enforced in auth-disabled open modes too;
//! - fail-closed 401 on set-but-empty resolved admin credentials and on
//!   `Basic Og==` (Req 3);
//! - the per-peer failed-login throttle tripping to 429 with `Retry-After`
//!   after the in-window failure threshold (Req 4).
//!
//! Every request runs through `tower::ServiceExt::oneshot()` against the full
//! router — no live server is ever started. The time-based legs (valid
//! attempt after backoff expiry, 60 s window reset) are covered by the lib
//! tests in `src/admin/mod.rs`
//! (`admin_throttle_valid_attempt_after_backoff_succeeds`,
//! `admin_throttle_window_expiry_resets_failure_count`) under paused tokio
//! time; this file pins only the wire-visible trip.

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use base64::Engine as _;
use tower::ServiceExt;

use ai_gateway::config::AdminAuthConfig;
use ai_gateway::gateway::GatewayServer;

use crate::common;
use crate::common::EnvVarGuard;

/// Shared single-provider config; `build_app` redirects the SQLite
/// databases into a unique temp dir so parallel tests never share
/// `./logs.db`.
fn admin_test_config() -> ai_gateway::config::Config {
common::budget_test_config(None, None)
}

/// Config with Basic auth enabled, credentials resolved from `user_env` /
/// `pass_env` at request time.
fn auth_enabled_config(user_env: &str, pass_env: &str) -> ai_gateway::config::Config {
let mut config = admin_test_config();
config.admin.auth = AdminAuthConfig {
enabled: true,
username_env: Some(user_env.to_string()),
password_env: Some(pass_env.to_string()),
..Default::default()
};
config
}

async fn build_app(mut config: ai_gateway::config::Config) -> axum::Router {
common::isolate_databases(&mut config);
GatewayServer::new(config, None).await.unwrap().build_router()
}

/// Send one request through the router and return `(status, headers, body)`;
/// every response asserted here carries a JSON body.
async fn send(
app: axum::Router,
req: Request<Body>,
) -> (StatusCode, axum::http::HeaderMap, serde_json::Value) {
let resp = app.oneshot(req).await.unwrap();
let status = resp.status();
let headers = resp.headers().clone();
let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
let json = serde_json::from_slice(&body).unwrap_or_else(|error| {
panic!(
"admin response body is not JSON ({error}): {}",
String::from_utf8_lossy(&body)
)
});
(status, headers, json)
}

fn basic_auth(user: &str, pass: &str) -> String {
format!(
"Basic {}",
base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
)
}

// ---------------------------------------------------------------------------
// Req 2 (F-02): CSRF rejection of state-changing requests
// ---------------------------------------------------------------------------

/// Missing `X-Requested-With` on a body-less state-changing POST â†’ 403
/// `csrf_rejection` envelope and the handler never runs — even with admin
/// auth disabled (loopback open mode).
#[tokio::test]
async fn csrf_post_without_x_requested_with_is_rejected() {
let app = build_app(admin_test_config()).await;

for uri in ["/admin/config/reload", "/admin/metrics/reset-active"] {
let req = Request::post(uri).body(Body::empty()).unwrap();
let (status, _, json) = send(app.clone(), req).await;
assert_eq!(status, StatusCode::FORBIDDEN, "POST {uri} without the header must be 403");
assert_eq!(json["error"]["type"], "csrf_rejection", "POST {uri}");
assert_eq!(json["error"]["reason"], "missing_custom_header", "POST {uri}");
assert!(
json.get("status").is_none(),
"handler must not run for POST {uri}: {json}"
);
}
}

/// Wrong (cross-site) `Origin` on a POST that does carry the custom header
/// â†’ 403 `origin_mismatch`; `Sec-Fetch-Site: cross-site` is rejected too,
/// even with the header present.
#[tokio::test]
async fn csrf_cross_site_post_with_header_is_rejected() {
let app = build_app(admin_test_config()).await;

let origin_mismatch = Request::post("/admin/metrics/reset-active")
.header("host", "gateway.local")
.header("origin", "https://evil.example")
.header("x-requested-with", "XMLHttpRequest")
.body(Body::empty())
.unwrap();
let (status, _, json) = send(app.clone(), origin_mismatch).await;
assert_eq!(status, StatusCode::FORBIDDEN);
assert_eq!(json["error"]["type"], "csrf_rejection");
assert_eq!(json["error"]["reason"], "origin_mismatch");

let cross_site = Request::post("/admin/metrics/reset-active")
.header("sec-fetch-site", "cross-site")
.header("x-requested-with", "XMLHttpRequest")
.body(Body::empty())
.unwrap();
let (status, _, json) = send(app, cross_site).await;
assert_eq!(status, StatusCode::FORBIDDEN);
assert_eq!(json["error"]["type"], "csrf_rejection");
assert_eq!(json["error"]["reason"], "cross-site");
}

/// SPA-shaped POST (custom header + same-origin `Origin`, or no `Origin`
/// at all) clears the CSRF check and stops at auth: with auth enabled and
/// no credentials the result is 401 with `WWW-Authenticate`, never a 403.
#[tokio::test]
async fn csrf_spa_shaped_post_passes_and_reaches_auth() {
let user_env = "ADMIN_CSRF_IT_SPA_USER";
let pass_env = "ADMIN_CSRF_IT_SPA_PASS";
// Unique env-var names per test: env is process-global and the suite
// binary runs its modules in parallel.
let _user = EnvVarGuard::new(user_env, "admin");
let _pass = EnvVarGuard::new(pass_env, "secret");
let app = build_app(auth_enabled_config(user_env, pass_env)).await;

let same_origin = Request::post("/admin/metrics/reset-active")
.header("host", "gateway.local")
.header("origin", "http://gateway.local")
.header("sec-fetch-site", "same-origin")
.header("x-requested-with", "XMLHttpRequest")
.body(Body::empty())
.unwrap();
let (status, headers, json) = send(app.clone(), same_origin).await;
assert_eq!(
status,
StatusCode::UNAUTHORIZED,
"SPA-shaped request must clear CSRF and stop at auth: {json}"
);
assert!(headers.get(header::WWW_AUTHENTICATE).is_some());
assert_ne!(json["error"]["type"], "csrf_rejection");

let no_origin = Request::post("/admin/metrics/reset-active")
.header("x-requested-with", "XMLHttpRequest")
.body(Body::empty())
.unwrap();
let (status, _, json) = send(app, no_origin).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
assert_ne!(json["error"]["type"], "csrf_rejection");
}

// ---------------------------------------------------------------------------
// Req 3 (F-03): fail closed on empty resolved credentials
// ---------------------------------------------------------------------------

/// A set-but-empty resolved username or password env var fails closed:
/// every admin request gets 401 (with the `WWW-Authenticate` envelope),
/// even when the presented credentials are empty too.
#[tokio::test]
async fn set_but_empty_admin_env_fails_closed_with_401() {
for (user_env, pass_env, user_value, pass_value) in [
("ADMIN_CSRF_IT_EMPTY_USER_USER", "ADMIN_CSRF_IT_EMPTY_USER_PASS", "", "secret"),
("ADMIN_CSRF_IT_EMPTY_PASS_USER", "ADMIN_CSRF_IT_EMPTY_PASS_PASS", "admin", ""),
] {
let _user = EnvVarGuard::new(user_env, user_value);
let _pass = EnvVarGuard::new(pass_env, pass_value);
let app = build_app(auth_enabled_config(user_env, pass_env)).await;

let req = Request::get("/admin/config")
.header("Authorization", basic_auth("", ""))
.body(Body::empty())
.unwrap();
let (status, headers, _) = send(app, req).await;
assert_eq!(
status,
StatusCode::UNAUTHORIZED,
"set-but-empty env ({user_env}={user_value:?}) must fail closed"
);
assert!(headers.get(header::WWW_AUTHENTICATE).is_some());
}
}

/// `Authorization: Basic Og==` decodes to `":"` (empty user and password);
/// under valid env credentials it must be rejected 401 — on a GET (no CSRF
/// interplay) and on a state-changing POST that carries the CSRF header
/// (the 401 then comes from auth, not from the CSRF check).
#[tokio::test]
async fn basic_og_empty_credentials_are_rejected_with_401() {
let user_env = "ADMIN_CSRF_IT_OG_USER";
let pass_env = "ADMIN_CSRF_IT_OG_PASS";
let _user = EnvVarGuard::new(user_env, "admin");
let _pass = EnvVarGuard::new(pass_env, "secret");
let app = build_app(auth_enabled_config(user_env, pass_env)).await;

let get = Request::get("/admin/config")
.header("Authorization", "Basic Og==")
.body(Body::empty())
.unwrap();
let (status, _, _) = send(app.clone(), get).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "Basic Og== on GET must be 401");

let post = Request::post("/admin/metrics/reset-active")
.header("x-requested-with", "XMLHttpRequest")
.header("Authorization", "Basic Og==")
.body(Body::empty())
.unwrap();
let (status, _, json) = send(app, post).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "Basic Og== on POST must be 401: {json}");
assert_ne!(json["error"]["type"], "csrf_rejection");
}

// ---------------------------------------------------------------------------
// Req 4 (F-04): brute-force throttling
// ---------------------------------------------------------------------------

/// Five failed Basic-auth attempts inside the window stay 401; the next
/// attempt from the same peer is rejected 429 with a numeric `Retry-After`
/// inside the 15 min backoff. Recovery after backoff expiry is covered by the
/// lib tests (`admin_throttle_valid_attempt_after_backoff_succeeds`) under
/// paused time and is deliberately not wall-clocked here.
#[tokio::test]
async fn failed_auth_attempts_throttle_to_429_with_retry_after() {
 let user_env = "ADMIN_CSRF_IT_THROTTLE_USER";
 let pass_env = "ADMIN_CSRF_IT_THROTTLE_PASS";
 let _user = EnvVarGuard::new(user_env, "admin");
 let _pass = EnvVarGuard::new(pass_env, "secret");
 let app = build_app(auth_enabled_config(user_env, pass_env)).await;

 // Distinct peer identity per test: the throttle bucket is keyed by the
 // `X-Forwarded-For` first hop, and env/throttle state is process-global.
 let peer = "203.0.113.130";
 let wrong = basic_auth("admin", "wrong-password");

 let attempt = |authorization: String| {
 Request::get("/admin/config")
 .header("x-forwarded-for", peer)
 .header("Authorization", authorization)
 .body(Body::empty())
 .unwrap()
 };

 for failure in 1..=5 {
 let (status, _, _) = send(app.clone(), attempt(wrong.clone())).await;
 assert_eq!(
 status,
 StatusCode::UNAUTHORIZED,
 "failure {failure} at/below the threshold must stay 401"
 );
 }

 let (status, headers, json) = send(app, attempt(wrong)).await;
 assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
 assert_eq!(json["error"]["type"], "authentication_throttled");
 let retry_after = headers
 .get(header::RETRY_AFTER)
 .and_then(|value| value.to_str().ok())
 .and_then(|value| value.parse::<u64>().ok())
 .expect("429 must carry a numeric Retry-After");
 // Bounded by the crate constant, so the assertion tracks the Req
 // 1.8/3.7 backoff (15 min) instead of hardcoding a duration.
 let backoff_secs = ai_gateway::admin::ADMIN_THROTTLE_BACKOFF.as_secs();
 assert!(
 (1..=backoff_secs).contains(&retry_after),
 "Retry-After {retry_after} must be inside the {backoff_secs} s backoff window"
 );
}
