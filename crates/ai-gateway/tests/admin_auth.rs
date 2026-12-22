//! Route-level integration suite for the admin identity subsystem
//! (`admin-sso-rbac-mfa`, task 9): SSO, RBAC, sessions, MFA, throttle
//! reuse, the callback CSRF exemption, revision-guard conflicts,
//! fail-closed behaviour, the audit trail and legacy-mode preservation.
//!
//! Every request runs through `tower::ServiceExt::oneshot()` against the
//! full router - no live gateway is ever started. The IdP is a wiremock
//! server whose ES256 key is generated in-test with `ring`, so every ID
//! token is minted (and can be mis-minted: wrong `aud`, replayed
//! `state`) right here. The token endpoint binds the nonce and identity
//! carried in the authorization `code`, so one mock server serves any
//! number of sequential logins.
//!
//! Databases: `common::isolate_databases` redirects the logs/keys stores
//! into a unique temp dir per server; the admin-auth store and the
//! config file live in the same dir, so restart-survival tests reopen
//! identical state.
//!
//! CSRF: state-changing requests carry `X-Requested-With: XMLHttpRequest`
//! (the `tests/admin_auth_csrf.rs` convention); the OIDC callback is the
//! single exempt path and is deliberately sent without it.
//!
//! Env-var discipline: the suite binary runs modules in parallel, so
//! every test owns unique env-var names derived from its `tag`
//! (`EnvVarGuard` restores on drop; a shared name would be unset by a
//! finishing sibling mid-test).
//!
//! Time-based legs that need a manipulated clock (idle/absolute expiry)
//! are exercised by backdating the session row in the isolated store -
//! the same durable state a real deployment would age.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode, header};
use axum::response::Response;
use base64::Engine as _;
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use ring::rand::SystemRandom;
use ring::signature::{
    ECDSA_P256_SHA256_FIXED_SIGNING, EcdsaKeyPair, KeyPair,
};
use tower::ServiceExt;
use wiremock::matchers::{method as wm_method, path as wm_path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use ai_gateway::admin_auth::store::{
    AdminAuthStore, LoginMethod, Role, StoredSession,
};
use ai_gateway::config::{AdminAuthConfig, AdminOidcConfig, Config};
use ai_gateway::gateway::GatewayServer;

use crate::common;
use crate::common::EnvVarGuard;

// ---------------------------------------------------------------------------
// Fixture: isolated data dir + SSO-enabled config
// ---------------------------------------------------------------------------

/// One isolated test environment: a temp dir holding every database
/// (logs/keys via `isolate_databases`, admin-auth via `store_path`) plus
/// the config file, so a rebuilt `GatewayServer` survives a restart with
/// the same identity state.
struct Fixture {
    dir: PathBuf,
    store_path: PathBuf,
    config_path: PathBuf,
    config: Config,
}

impl Fixture {
    /// Base single-provider config with SSO enabled and every database in a
    /// unique temp dir. `issuer_uri` points the OIDC client at the wiremock
    /// IdP (static endpoint overrides skip discovery). `tag` derives the
    /// per-test env-var names (process-global environment, parallel tests).
    fn sso(issuer_uri: &str, tag: &'static str) -> Self {
        let mut config = common::budget_test_config(None, None);
        common::isolate_databases(&mut config);
        let dir = PathBuf::from(
            std::path::Path::new(&config.logging.database_path)
                .parent()
                .expect("isolated logs.db parent")
                .to_path_buf(),
        );
        let store_path = dir.join("admin-auth.db");
        let config_path = dir.join("config.yaml");
        // A real port: PUT /admin/auth/settings re-validates the whole
        // config (the shared test fixture's port 0 would be rejected).
        config.server.port = 18080;
        config.server.public_url = Some("https://gateway.test".to_string());
        config.admin.auth = AdminAuthConfig {
            enabled: true,
            username_env: Some(env_name(tag, "USER")),
            password_env: Some(env_name(tag, "PASS")),
            oidc: AdminOidcConfig {
                enabled: true,
                issuer: Some("https://idp.test".to_string()),
                client_id: Some("client-1".to_string()),
                client_secret_env: Some(env_name(tag, "SECRET")),
                authorization_endpoint: Some(format!("{issuer_uri}/authorize")),
                token_endpoint: Some(format!("{issuer_uri}/token")),
                jwks_endpoint: Some(format!("{issuer_uri}/jwks")),
                allowed_domains: Vec::new(),
                allow_basic_fallback: false,
            },
            store_path: Some(store_path.to_string_lossy().into_owned()),
            require_mfa: false,
            ..Default::default()
        };
        Self {
            dir,
            store_path,
            config_path,
            config,
        }
    }

    /// Open the isolated admin-auth store directly (backdating sessions,
    /// inspecting audit rows).
    fn store(&self) -> AdminAuthStore {
        AdminAuthStore::open(&self.store_path).expect("open isolated admin-auth store")
    }

    /// Build a gateway whose config file lives in the isolated dir (the
    /// SSO-settings save persists there, never into the repo).
    async fn app(&self) -> axum::Router {
        GatewayServer::new(self.config.clone(), Some(self.config_path.clone()))
            .await
            .expect("build gateway server")
            .build_router()
    }

    /// Set this test's OIDC client secret env var.
    fn secret(&self) -> EnvVarGuard {
        let name = self
            .config
            .admin
            .auth
            .oidc
            .client_secret_env
            .as_deref()
            .expect("client_secret_env configured");
        EnvVarGuard::new(leak_env_name(name), "test-secret")
    }

    /// Enable break-glass on this fixture; returns the env guards (keep
    /// them alive for the whole test) and the Basic `Authorization` value.
    fn enable_break_glass(&mut self) -> (EnvVarGuard, EnvVarGuard, String) {
        self.config.admin.auth.oidc.allow_basic_fallback = true;
        let user = EnvVarGuard::new(leak_env_name(&self.config.admin.auth.username_env.clone().expect("username_env")), "root");
        let pass = EnvVarGuard::new(leak_env_name(&self.config.admin.auth.password_env.clone().expect("password_env")), "root-secret");
        let authorization = basic_auth("root", "root-secret");
        (user, pass, authorization)
    }
}

/// Unique env-var name for `tag` + `suffix` (`ADMIN_SSO_IT_<TAG>_<SUFFIX>`).
fn env_name(tag: &str, suffix: &str) -> String {
    format!("ADMIN_SSO_IT_{tag}_{suffix}")
}

/// `EnvVarGuard` takes a `&'static str` key; the derived per-test names are
/// `String`s, so leak them (a handful of short strings per test run).
fn leak_env_name(name: &str) -> &'static str {
    Box::leak(name.to_string().into_boxed_str())
}

async fn legacy_app(config: Config) -> axum::Router {
    GatewayServer::new(config, None).await.unwrap().build_router()
}

type Sent = (StatusCode, axum::http::HeaderMap, serde_json::Value);

/// Send one request through the router and return `(status, headers,
/// body-as-JSON)`; non-JSON bodies (the callback's HTML error page, the
/// local login page) come back as `Value::Null`.
async fn send(app: axum::Router, req: Request<Body>) -> Sent {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    let json = serde_json::from_slice(&body).unwrap_or(serde_json::Value::Null);
    (status, headers, json)
}

/// Send a request and return the raw response (redirect targets, cookies).
async fn send_raw(app: axum::Router, req: Request<Body>) -> Response {
    app.oneshot(req).await.unwrap()
}

/// Send a request and return `(status, body-as-text)` - for assertions
/// that must not depend on the body being JSON (an HTML or empty body
/// would silently degrade a JSON-shaped assertion to `Null`).
async fn send_text(app: axum::Router, req: Request<Body>) -> (StatusCode, String) {
    let resp = app.oneshot(req).await.unwrap();
    let status = resp.status();
    let body = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
    (status, String::from_utf8_lossy(&body).into_owned())
}

const CSRF: &str = "x-requested-with";
const CSRF_VALUE: &str = "XMLHttpRequest";

fn basic_auth(user: &str, pass: &str) -> String {
    format!(
        "Basic {}",
        base64::engine::general_purpose::STANDARD.encode(format!("{user}:{pass}"))
    )
}

/// The `obey_admin_session` cookie value from a `Set-Cookie` header.
fn session_cookie(headers: &axum::http::HeaderMap) -> String {
    headers
        .get(header::SET_COOKIE)
        .and_then(|value| value.to_str().ok())
        .and_then(|cookie| cookie.split(';').next())
        .expect("Set-Cookie header on login response")
        .to_string()
}

/// Decode one query-string component: `%XX` hex escapes and `+` (the
/// form-encoding of a space) are resolved here once, so callers always
/// see decoded values and never patch them ad hoc.
fn percent_decode(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' if index + 2 < bytes.len() => {
                let decoded = std::str::from_utf8(&bytes[index + 1..index + 3])
                    .ok()
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                match decoded {
                    Some(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    None => {
                        out.push(bytes[index]);
                        index += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8(out).unwrap_or_else(|error| {
        String::from_utf8_lossy(error.as_bytes()).into_owned()
    })
}

/// Query parameters of a URL, percent-decoded (`+` counts as a space).
fn query_params(url: &str) -> HashMap<String, String> {
    url.split_once('?')
        .map(|(_, query)| query)
        .unwrap_or_default()
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (percent_decode(key), percent_decode(value)))
        .collect()
}

/// Assert an RBAC denial envelope (403 `forbidden`) with a label.
async fn assert_forbidden(label: &str, sent: Sent) {
    let (status, _, json) = sent;
    assert_eq!(status, StatusCode::FORBIDDEN, "{label}: {json}");
    assert_eq!(json["error"]["type"], "forbidden", "{label}");
}

fn rfc3339(at: DateTime<Utc>) -> String {
    at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

// ---------------------------------------------------------------------------
// In-test ES256 ID-token minting (deterministic, fresh key per IdP)
// ---------------------------------------------------------------------------

/// A P-256 signing key plus its public point in JWK form.
struct IdpKey {
    pkcs8: ring::pkcs8::Document,
    kid: String,
    x: String,
    y: String,
}

impl IdpKey {
 /// Generate a fresh ES256 key shared behind an `Arc` (the dynamic
 /// token endpoint keeps a copy for the lifetime of the mock server).
 fn generate_arc() -> Arc<Self> {
 let rng = SystemRandom::new();
 let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_FIXED_SIGNING, &rng)
 .expect("generate ES256 key");
 let pair = EcdsaKeyPair::from_pkcs8(
 &ECDSA_P256_SHA256_FIXED_SIGNING,
 pkcs8.as_ref(),
 &rng,
 )
 .expect("parse ES256 key");
 // Uncompressed SEC-1 point: 0x04 || X || Y.
 let point = pair.public_key().as_ref();
 let x = &point[1..1 + 32];
 let y = &point[1 + 32..];
 Arc::new(IdpKey {
 pkcs8,
 kid: "it-key-1".to_string(),
 x: b64u(x),
 y: b64u(y),
 })
 }

    /// JWK for this key, shaped like an IdP JWKS entry.
    fn jwks(&self) -> serde_json::Value {
        serde_json::json!({ "keys": [{
            "kty": "EC", "kid": self.kid, "alg": "ES256", "crv": "P-256",
            "x": self.x, "y": self.y
        }]})
    }

    /// Sign a JWT header/payload pair as an ES256 compact JWT.
    fn sign(&self, claims: &serde_json::Value) -> String {
        let header = serde_json::json!({ "alg": "ES256", "typ": "JWT", "kid": self.kid });
        let signing_input = format!("{}.{}", b64u_json(&header), b64u_json(claims));
        let rng = SystemRandom::new();
        let pair = EcdsaKeyPair::from_pkcs8(
            &ECDSA_P256_SHA256_FIXED_SIGNING,
            self.pkcs8.as_ref(),
            &rng,
        )
        .expect("parse ES256 key");
        let signature = pair.sign(&rng, signing_input.as_bytes()).expect("sign JWT");
        format!("{signing_input}.{}", b64u(signature.as_ref()))
    }

    /// Valid-ID-token claims for `nonce` (correct issuer/audience,
    /// unexpired, `iat` in the present).
    fn claims(&self, nonce: &str, email: &str) -> serde_json::Value {
        let now = Utc::now().timestamp();
        serde_json::json!({
            "iss": "https://idp.test",
            "aud": "client-1",
            "sub": format!("user-{email}"),
            "exp": now + 3600,
            "iat": now,
            "nonce": nonce,
            "email": email,
            "name": "SSO User",
        })
    }
}

fn b64u(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

fn b64u_json(value: &serde_json::Value) -> String {
    b64u(value.to_string().as_bytes())
}

/// Start the SSO flow and return the pending `state` + `nonce` parsed
/// from the IdP redirect URL (the only place the nonce is published).
async fn begin_sso(app: axum::Router) -> (String, String) {
    let resp = send_raw(app, Request::get("/admin/auth/login").body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::SEE_OTHER, "SSO login must redirect to the IdP");
    let location = resp
        .headers()
        .get(header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .expect("Location header")
        .to_string();
    let params = query_params(&location);
    (
        params.get("state").expect("state param").clone(),
        params.get("nonce").expect("nonce param").clone(),
    )
}

/// Encode the authorization `code` the test drives the callback with:
/// base64url of `nonce|email`, read back by [`TokenEndpoint`].
fn callback_code(nonce: &str, email: &str) -> String {
    b64u(format!("{nonce}|{email}").as_bytes())
}

/// Mount the IdP on `idp` for every login of this test: the JWKS once,
/// plus a token endpoint that mints a fresh correctly-signed ID token
/// per request (see [`callback_code`]).
async fn mount_idp(idp: &MockServer, key: &Arc<IdpKey>) {
 mount_jwks(idp, key).await;
 Mock::given(wm_method("POST"))
 .and(wm_path("/token"))
 .respond_with(TokenEndpoint { key: Arc::clone(key) })
 .mount(idp)
 .await;
}

/// Mount the IdP with a token endpoint that always returns one fixed ID
/// token (negative tests: wrong `aud`, wrong `nonce`, ...).
async fn mount_idp_fixed_token(idp: &MockServer, key: &IdpKey, id_token: String) {
    mount_jwks(idp, key).await;
    Mock::given(wm_method("POST"))
        .and(wm_path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            serde_json::json!({ "id_token": id_token, "token_type": "Bearer" }),
        ))
        .mount(idp)
        .await;
}

async fn mount_jwks(idp: &MockServer, key: &IdpKey) {
    Mock::given(wm_method("GET"))
        .and(wm_path("/jwks"))
        .respond_with(ResponseTemplate::new(200).set_body_json(key.jwks()))
        .mount(idp)
        .await;
}

/// Token endpoint that decodes the `code` form field (see
/// [`callback_code`]) and returns an ID token signed for exactly that
/// nonce and identity.
struct TokenEndpoint {
    key: Arc<IdpKey>,
}

impl wiremock::Respond for TokenEndpoint {
    fn respond(&self, request: &wiremock::Request) -> ResponseTemplate {
        let body = String::from_utf8_lossy(&request.body);
        let (nonce, email) = body
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .find(|(key, _)| *key == "code")
            .and_then(|(_, code)| {
                base64::engine::general_purpose::URL_SAFE_NO_PAD
                    .decode(code)
                    .ok()
                    .and_then(|bytes| String::from_utf8(bytes).ok())
                    .and_then(|decoded| {
                        decoded
                            .split_once('|')
                            .map(|(nonce, email)| (nonce.to_string(), email.to_string()))
                    })
            })
            .unwrap_or_else(|| ("fallback-nonce".to_string(), "fallback@example.com".to_string()));
        let token = self.key.sign(&self.key.claims(&nonce, &email));
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "id_token": token,
            "token_type": "Bearer",
            "expires_in": 3600
        }))
    }
}

/// Log in through SSO and return `(app, cookie)`. The IdP must already be
/// mounted with the dynamic [`TokenEndpoint`] (see [`mount_idp`]).
async fn sso_login(app: axum::Router, _key: &IdpKey, email: &str) -> (axum::Router, String) {
    let (state, nonce) = begin_sso(app.clone()).await;
    let uri = format!(
        "/admin/auth/callback?code={}&state={state}",
        callback_code(&nonce, email)
    );
    let resp = send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::OK, "SSO login must succeed");
    (app, session_cookie(resp.headers()))
}

/// Drive the OIDC callback for `email` and return the raw response
/// (for asserting on failure pages).
async fn sso_callback_response(app: &axum::Router, _key: &IdpKey, email: &str) -> Response {
    let (state, nonce) = begin_sso(app.clone()).await;
    let uri = format!(
        "/admin/auth/callback?code={}&state={state}",
        callback_code(&nonce, email)
    );
    send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await
}

/// Current TOTP code for a base32 secret (RFC 6238, 30 s step).
fn totp_now(secret: &str) -> String {
    let seed = ai_gateway::admin_auth::totp::base32_decode(secret).expect("decode seed");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    ai_gateway::admin_auth::totp::hotp(&seed, now / ai_gateway::admin_auth::totp::PERIOD_SECONDS)
}

/// A six-digit TOTP guaranteed NOT to be the current code for `secret`:
/// start from "000000" and, if that collides with the live code, bump the
/// last digit. A fixed wrong code would be correct one step in a million.
fn totp_wrong(secret: &str) -> String {
    let live = totp_now(secret);
    let mut wrong = "000000".to_string();
    if wrong == live {
        wrong.replace_range(5..6, "1");
    }
    wrong
}

/// Log in as a local user (optionally with a TOTP / recovery code).
async fn local_login(
    app: axum::Router,
    peer: &str,
    username: &str,
    password: &str,
    code: Option<&str>,
) -> Sent {
    let mut payload = serde_json::json!({ "username": username, "password": password });
    if let Some(code) = code {
        payload["totp_code"] = serde_json::json!(code);
    }
    send(
        app,
        Request::post("/admin/auth/local/login")
            .header("x-forwarded-for", peer)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap(),
    )
    .await
}

/// POST /admin/auth/mfa/verify with a pending-MFA ticket and a code (or
/// recovery code), as the second leg of the B1 ticket flow.
async fn mfa_verify(
    app: axum::Router,
    peer: &str,
    ticket: &str,
    code: Option<&str>,
    recovery_code: Option<&str>,
) -> Sent {
    let mut payload = serde_json::json!({ "ticket": ticket });
    if let Some(code) = code {
        payload["code"] = serde_json::json!(code);
    }
    if let Some(recovery_code) = recovery_code {
        payload["recovery_code"] = serde_json::json!(recovery_code);
    }
    send(
        app,
        Request::post("/admin/auth/mfa/verify")
            .header("x-forwarded-for", peer)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap(),
    )
    .await
}

/// Create a local user through the admin-only users API, authenticated
/// with the break-glass `Authorization` header value.
async fn create_user(app: axum::Router, authorization: &str, username: &str, role: &str) -> Sent {
    send(
        app,
        Request::post("/admin/auth/users")
            .header(header::AUTHORIZATION, authorization)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(format!(
                r#"{{"username":"{username}","password":"correct-horse-battery","role":"{role}"}}"#
            )))
            .unwrap(),
    )
    .await
}

// ---------------------------------------------------------------------------
// Scenario group 1-4: SSO redirect, callback success, state replay, aud
// ---------------------------------------------------------------------------

/// **1.** GET /admin/auth/login with SSO enabled -> 303 to the IdP
/// authorization endpoint carrying PKCE (`code_challenge`/`S256`),
/// `state`, `nonce`, the client id and the `public_url`-derived
/// redirect URI.
#[tokio::test]
async fn sso_login_redirects_to_idp_with_pkce_params() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "REDIR");
    let _secret = fixture.secret();
    let app = fixture.app().await;

    let resp = send_raw(app, Request::get("/admin/auth/login").body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::SEE_OTHER);
    let location = resp
        .headers()
        .get(header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .expect("Location header")
        .to_string();
    assert!(
        location.starts_with(&format!("{}/authorize?", idp.uri())),
        "must target the configured authorization endpoint: {location}"
    );
    let params = query_params(&location);
    assert_eq!(params["response_type"], "code");
    assert_eq!(params["client_id"], "client-1");
    // `query_params` percent-decodes, so the scope arrives with real
    // spaces and the redirect URI with its literal `:` / `/`.
    assert_eq!(params["scope"], "openid profile email");
    assert_eq!(params["code_challenge_method"], "S256");
    assert_eq!(params["redirect_uri"], "https://gateway.test/admin/auth/callback");
    let challenge = &params["code_challenge"];
    assert!(
        challenge.len() >= 43 && !challenge.contains('='),
        "PKCE code_challenge must be an unpadded base64url value: {challenge}"
    );
    // 16 random bytes (128-bit) base64url-encoded = 22 chars.
    assert!(params["state"].len() >= 22, "state must be a 128-bit random value");
    assert!(params["nonce"].len() >= 22, "nonce must be a 128-bit random value");
    assert_ne!(params["state"], params["nonce"]);
}

/// **2.** Callback success: a valid ES256 ID token (signed in-test) for the
/// pending flow's nonce provisions the user and issues a session cookie.
#[tokio::test]
async fn sso_callback_with_valid_id_token_issues_session() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "OK");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (state, nonce) = begin_sso(app.clone()).await;
    let uri = format!(
        "/admin/auth/callback?code={}&state={state}",
        callback_code(&nonce, "alice@example.com")
    );
    let resp = send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::OK, "valid callback must log in");
    let cookie = session_cookie(resp.headers());
    assert!(cookie.contains("obey_admin_session="), "{cookie}");

    // The cookie authenticates a protected read.
    let (status, _, _) = send(
        app,
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "issued cookie must authenticate");

    // The user row exists as a viewer (auto-provisioned), SSO-only.
    let users = fixture.store().list_users().expect("list users");
    let user = users
        .iter()
        .find(|user| user.username == "alice@example.com")
        .expect("auto-provisioned user");
    assert_eq!(user.role, Role::Viewer);
    assert!(user.password_hash.is_none(), "SSO users have no local password");
}

/// **3.** PKCE/state replay: a `state` can be used exactly once. The first
/// callback succeeds; replaying the same `state` is rejected and issues no
/// second session.
#[tokio::test]
async fn sso_state_replay_is_rejected() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "REPLAY");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (state, nonce) = begin_sso(app.clone()).await;
    let uri = format!(
        "/admin/auth/callback?code={}&state={state}",
        callback_code(&nonce, "replay@example.com")
    );
    let resp = send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::OK, "first use must succeed");
    let cookie = session_cookie(resp.headers());

    // Replay the identical state: rejected, and no session cookie issued.
    let resp = send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "replayed state must be rejected");
    assert!(
        resp.headers().get(header::SET_COOKIE).is_none(),
        "a replayed state must never issue a session"
    );

    // Only the first login produced a session row.
    let store = fixture.store();
    let user = store
        .get_user_by_username("replay@example.com")
        .expect("lookup user")
        .expect("provisioned user");
    let sessions = store.list_sessions_for_user(&user.id).expect("list sessions");
    assert_eq!(sessions.len(), 1, "exactly one session for the one valid login");

    // The legitimately issued cookie still works.
    let (status, _, _) = send(
        app,
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

/// **4.** Invalid-`aud` rejection: a token whose audience does not include
/// the client id fails the callback (error page, no session) even though
/// it is correctly signed.
#[tokio::test]
async fn sso_invalid_audience_is_rejected_without_session() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "AUD");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();

    let (state, nonce) = begin_sso(app.clone()).await;
    let mut claims = key.claims(&nonce, "mallory@example.com");
    claims["aud"] = serde_json::json!("some-other-client");
    mount_idp_fixed_token(&idp, &key, key.sign(&claims)).await;

    let uri = format!("/admin/auth/callback?code=abc&state={state}");
    let resp = send_raw(app, Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "wrong aud must fail");
    assert!(resp.headers().get(header::SET_COOKIE).is_none());
    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    assert!(
        String::from_utf8_lossy(&body).contains("Sign-in error"),
        "browser-facing failure page expected"
    );

    // No user and no provisioning audit event were created.
    let store = fixture.store();
    assert!(
        store
            .list_users()
            .expect("list users")
            .iter()
            .all(|user| user.username != "mallory@example.com")
    );
    assert!(
        store
            .list_audit_events("user.created", 10)
            .expect("audit")
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// Scenario group 5-6: viewer auto-provisioning, admin promotion, RBAC
// ---------------------------------------------------------------------------

/// **5.** First SSO login lands as `viewer`; an admin promotes the account
/// to `admin` via the admin-only role route (which revokes the target's
/// sessions), and the user's next SSO session acts with admin rights.
#[tokio::test]
async fn sso_viewer_auto_provisions_then_admin_promotes_to_admin() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "PROMO");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (app, viewer_cookie) = sso_login(app, &key, "promote@example.com").await;

    // As a viewer the user cannot list users (admin-only).
    assert_forbidden(
        "viewer GET /auth/users",
        send(
            app.clone(),
            Request::get("/admin/auth/users")
                .header(header::COOKIE, &viewer_cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await,
    )
    .await;

    // An admin promotes the account.
    let (status, _, json) = send(
        app.clone(),
        Request::put("/admin/auth/users/promote@example.com")
            .header(header::AUTHORIZATION, &root)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(r#"{"role":"admin"}"#))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "promotion must succeed: {json}");

    // The viewer session was revoked by the role change.
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &viewer_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SEE_OTHER, "old session must be revoked");

    // The next SSO login comes back as admin and may use admin routes.
    let (app, admin_cookie) = sso_login(app, &key, "promote@example.com").await;
    let (status, _, json) = send(
        app,
        Request::get("/admin/auth/users")
            .header(header::COOKIE, &admin_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "promoted admin must read users: {json}");
    let promoted = json["users"]
        .as_array()
        .expect("users array")
        .iter()
        .find(|user| user["username"] == "promote@example.com")
        .expect("promoted user listed");
    assert_eq!(promoted["role"], "admin");
}

/// **6.** RBAC matrix enforcement on real routes: viewer is denied on
/// admin-only routes and on operational mutations with the 403
/// `forbidden` envelope, operator is allowed on an operational mutation
/// but denied on config save, admin is allowed on both, and an
/// unauthenticated mutation gets 401 JSON (never a redirect).
#[tokio::test]
async fn rbac_matrix_enforces_viewer_operator_admin_boundaries() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "RBAC");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    // Seed one user per role through the admin API.
    for (name, role) in [
        ("rbac-viewer", "viewer"),
        ("rbac-operator", "operator"),
        ("rbac-admin", "admin"),
    ] {
        let (status, _, json) = create_user(app.clone(), &root, name, role).await;
        assert_eq!(status, StatusCode::CREATED, "create {name}: {json}");
    }

 // Log each one in from a distinct peer (independent throttle buckets)
 // on the SAME server: the users live in this fixture's store.
 let login = |name: &'static str, peer: &'static str| {
 let app = app.clone();
 async move {
 let (status, headers, json) =
 local_login(app, peer, name, "correct-horse-battery", None).await;
 assert_eq!(status, StatusCode::OK, "login {name}: {json}");
 assert_eq!(json["role"], name.trim_start_matches("rbac-"));
 session_cookie(&headers)
 }
 };
 let viewer_cookie = login("rbac-viewer", "198.51.100.11").await;
 let operator_cookie = login("rbac-operator", "198.51.100.12").await;
 let admin_cookie = login("rbac-admin", "198.51.100.13").await;
 let viewer_app = app.clone();
 let operator_app = app.clone();
 let admin_app = app.clone();

    // Viewer: denied on admin-only (users list, settings save) AND on an
    // operational mutation (breaker reset needs operator).
    assert_forbidden(
        "viewer GET /auth/users",
        send(
            viewer_app.clone(),
            Request::get("/admin/auth/users")
                .header(header::COOKIE, &viewer_cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await,
    )
    .await;
    assert_forbidden(
        "viewer PUT /auth/settings",
        send(
            viewer_app.clone(),
            Request::put("/admin/auth/settings")
                .header(header::COOKIE, &viewer_cookie)
                .header(CSRF, CSRF_VALUE)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await,
    )
    .await;
    assert_forbidden(
        "viewer POST /circuit-breaker/reset",
        send(
            viewer_app.clone(),
            Request::post("/admin/circuit-breaker/reset")
                .header(header::COOKIE, &viewer_cookie)
                .header(CSRF, CSRF_VALUE)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await,
    )
    .await;

    // Viewer may read read-only views and manage its own MFA/sessions.
    for path in ["/admin/circuit-breaker/states", "/admin/auth/sessions"] {
        let (status, _, json) = send(
            viewer_app.clone(),
            Request::get(path)
                .header(header::COOKIE, &viewer_cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "viewer GET {path}: {json}");
    }

    // Operator: allowed on the operational mutation, denied on admin-only.
    let (status, _, json) = send(
        operator_app.clone(),
        Request::post("/admin/circuit-breaker/reset")
            .header(header::COOKIE, &operator_cookie)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "operator may reset breakers: {json}");
    assert_forbidden(
        "operator GET /auth/audit",
        send(
            operator_app.clone(),
            Request::get("/admin/auth/audit")
                .header(header::COOKIE, &operator_cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await,
    )
    .await;

    // Admin: allowed on the admin-only read and the operational mutation.
    let (status, _, json) = send(
        admin_app.clone(),
        Request::get("/admin/auth/users")
            .header(header::COOKIE, &admin_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "admin GET /auth/users: {json}");
    // Three seeded users plus the namespaced break-glass operator row.
    let listed_users = json["users"].as_array().expect("users");
    assert_eq!(listed_users.len(), 4, "{listed_users:?}");
    assert!(
        listed_users
            .iter()
            .any(|user| user["username"] == "break-glass:root" && user["role"] == "admin")
    );
    let (status, _, json) = send(
        admin_app.clone(),
        Request::post("/admin/circuit-breaker/reset")
            .header(header::COOKIE, &admin_cookie)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "admin POST /circuit-breaker/reset: {json}");

// Unauthenticated: GET redirects to login, POST is 401 JSON.
let (status, headers, _) = send(
    admin_app.clone(),
    Request::get("/admin/auth/users").body(Body::empty()).unwrap(),
)
.await;
assert_eq!(status, StatusCode::SEE_OTHER);
assert_eq!(
    headers.get(header::LOCATION).and_then(|v| v.to_str().ok()),
    Some("/admin/auth/login")
);
let (status, _, json) = send(
    admin_app,
    Request::post("/admin/circuit-breaker/reset")
        .header(CSRF, CSRF_VALUE)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from("{}"))
        .unwrap(),
)
.await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
// M8: machine-readable envelope with the login redirect (Req 1.1).
assert_eq!(json["error"]["type"], "authentication_required");
assert_eq!(json["error"]["redirect"], "/admin/auth/login");
}

// ---------------------------------------------------------------------------
// Scenario group 7: callback CSRF exemption
// ---------------------------------------------------------------------------

/// **7.** `/admin/auth/callback` is the single CSRF exemption: a GET
/// callback (the standard IdP redirect, which cannot carry
/// `X-Requested-With`) is NOT rejected by the CSRF stage and reaches the
/// OIDC handler - and a fully valid one completes the login. Every other
/// state-changing auth route without the header is 403 `csrf_rejection`,
/// and the exemption is exact-path only (trailing slash is not exempt).
#[tokio::test]
async fn callback_is_csrf_exempt_other_auth_routes_are_not() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "CSRF");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

// GET callback with no state (no header): reaches the handler, which
// answers 400 for the missing state - not a CSRF rejection. Asserted on
// the status plus the decoded body text (NOT `json["error"]["type"]`):
// `send()` maps a non-JSON body to `Null`, which would make a
// `!= "csrf_rejection"` check pass vacuously.
let (status, body) = send_text(
    app.clone(),
    Request::get("/admin/auth/callback").body(Body::empty()).unwrap(),
)
.await;
assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
assert!(
    !body.contains("csrf_rejection"),
    "the exempt callback must not be CSRF-rejected: {body}"
);
assert!(
    body.contains("missing state"),
    "the handler (not the CSRF stage) answered: {body}"
);

    // A fully valid GET callback (no header at all, like a browser
    // redirect from the IdP) completes the login.
    let (state, nonce) = begin_sso(app.clone()).await;
    let uri = format!(
        "/admin/auth/callback?code={}&state={state}",
        callback_code(&nonce, "csrf@example.com")
    );
    let resp = send_raw(app.clone(), Request::get(&uri).body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::OK, "header-less callback must log in");

    // The exemption is exact-path: a trailing slash is NOT exempt.
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/auth/callback/").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "trailing slash: {json}");
    assert_eq!(json["error"]["type"], "csrf_rejection");

    // Every other state-changing auth route without the header -> 403 csrf.
    for (method, uri) in [
        (axum::http::Method::POST, "/admin/auth/local/login"),
        (axum::http::Method::POST, "/admin/auth/mfa/verify"),
        (axum::http::Method::POST, "/admin/auth/logout"),
        (axum::http::Method::POST, "/admin/auth/mfa/enroll"),
        (axum::http::Method::POST, "/admin/auth/mfa/disable"),
        (axum::http::Method::POST, "/admin/auth/users"),
        (axum::http::Method::PUT, "/admin/auth/settings"),
    ] {
        let (status, _, json) = send(
            app.clone(),
            Request::builder()
                .method(method.clone())
                .uri(uri)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::FORBIDDEN, "{method} {uri} must need the header");
        assert_eq!(json["error"]["type"], "csrf_rejection", "{method} {uri}");
        assert_eq!(json["error"]["reason"], "missing_custom_header", "{method} {uri}");
    }
}

/// A non-GET callback (`response_mode=form_post`) clears CSRF on the
/// exact callback path and reaches the (GET-only) route, which answers
/// 405 — the exemption matches both the unnested absolute path and the
/// nested (prefix-stripped) path the middleware actually sees.
#[tokio::test]
async fn non_get_callback_clears_csrf_on_the_exact_path() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "CSRFPOST");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let (status, body) = send_text(
        app,
        Request::post("/admin/auth/callback").body(Body::empty()).unwrap(),
    )
    .await;
    assert!(
        !body.contains("csrf_rejection"),
        "a non-GET callback clears CSRF on the exact path: {body}"
    );
    assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{body}");
}

// ---------------------------------------------------------------------------
// Scenario group 8: break-glass
// ---------------------------------------------------------------------------

/// **8.** Break-glass is off by default: with SSO enabled and correct Basic
/// credentials, the fallback is NOT honored (no break-glass session; GET
/// redirects to login, mutation is 401). With
/// `allow_basic_fallback: true` the same credentials yield an admin
/// session whose `login_method` is `break-glass` on a namespaced user
/// row; wrong credentials stay rejected; and without SSO the flag is
/// inert (no break-glass row at all).
#[tokio::test]
async fn break_glass_is_off_by_default_and_on_when_enabled() {
    let idp = MockServer::start().await;

    // Off by default.
    let off = Fixture::sso(&idp.uri(), "BGOFF");
    let _secret = off.secret();
    let _user = EnvVarGuard::new(leak_env_name(&off.config.admin.auth.username_env.clone().unwrap()), "ops");
    let _pass = EnvVarGuard::new(leak_env_name(&off.config.admin.auth.password_env.clone().unwrap()), "ops-secret");
    let credentials = basic_auth("ops", "ops-secret");
    let app = off.app().await;
    let (status, headers, _) = send(
        app.clone(),
        Request::get("/admin/auth/users")
            .header(header::AUTHORIZATION, &credentials)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::SEE_OTHER,
        "Basic credentials must not bypass SSO by default"
    );
    assert_eq!(
        headers.get(header::LOCATION).and_then(|v| v.to_str().ok()),
        Some("/admin/auth/login")
    );
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/circuit-breaker/reset")
            .header(header::AUTHORIZATION, &credentials)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
    assert!(
        off.store()
            .list_audit_events("auth.", 50)
            .expect("audit")
            .iter()
            .all(|event| event.method.as_deref() != Some("break-glass")),
        "no break-glass session or audit event may exist while the fallback is off"
    );

    // On when explicitly enabled.
    let mut on = Fixture::sso(&idp.uri(), "BGON");
    let _secret = on.secret();
    let (_bg_user, _bg_pass, root) = on.enable_break_glass();
    let on_app = on.app().await;
    let (status, _, _) = send(
        on_app.clone(),
        Request::get("/admin/auth/users")
            .header(header::AUTHORIZATION, &root)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "break-glass credential must be honored");

    // The break-glass identity is an admin on a namespaced row and every
    // issued session carries login_method=break-glass.
    let store = on.store();
    let row = store
        .get_user_by_username("break-glass:root")
        .expect("lookup break-glass user")
        .expect("break-glass user row");
    assert_eq!(row.role, Role::Admin);
    let sessions = store.list_sessions_for_user(&row.id).expect("sessions");
    assert!(!sessions.is_empty(), "break-glass issues a persisted session");
    let methods: Vec<_> = sessions
        .iter()
        .filter_map(|session| session.login_method.map(LoginMethod::as_str))
        .collect();
    assert!(
        methods.iter().all(|method| *method == "break-glass"),
        "every break-glass session carries login_method=break-glass: {methods:?}"
    );

    // Wrong credentials under the enabled fallback are still rejected.
    let (status, _, _) = send(
        on_app.clone(),
        Request::get("/admin/auth/users")
            .header(header::AUTHORIZATION, basic_auth("root", "wrong"))
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SEE_OTHER, "wrong break-glass password must not authenticate");

    // The fallback requires SSO: with SSO disabled the flag is inert and
    // the classic Basic path applies - no break-glass row is created.
    let mut no_sso = Fixture::sso(&idp.uri(), "BGNOSSO");
    let _secret = no_sso.secret();
    no_sso.config.admin.auth.oidc.enabled = false;
    no_sso.config.admin.auth.oidc.allow_basic_fallback = true;
    let _user = EnvVarGuard::new(leak_env_name(&no_sso.config.admin.auth.username_env.clone().unwrap()), "ops");
    let _pass = EnvVarGuard::new(leak_env_name(&no_sso.config.admin.auth.password_env.clone().unwrap()), "ops-secret");
    let basic_app = no_sso.app().await;
    let (status, _, _) = send(
        basic_app.clone(),
        Request::get("/admin/auth/users")
            .header(header::AUTHORIZATION, &credentials)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_ne!(
        status,
        StatusCode::SEE_OTHER,
        "classic Basic path applies when SSO is off"
    );
    assert!(
        no_sso
            .store()
            .get_user_by_username("break-glass:ops")
            .expect("lookup")
            .is_none(),
        "no break-glass row without SSO"
    );
}

// ---------------------------------------------------------------------------
// Scenario group 9: throttle reuse
// ---------------------------------------------------------------------------

/// **9.** Throttle reuse: repeated local-login failures (and TOTP
/// failures) feed the shared `AdminThrottleState`; once the threshold is
/// reached the peer gets 429 `authentication_throttled` with a numeric
/// `Retry-After` (bounded by `ADMIN_THROTTLE_BACKOFF`), and even a
/// *correct* password is refused until the backoff expires. A different
/// peer is unaffected (per-peer buckets).
#[tokio::test]
async fn local_login_and_totp_failures_share_the_admin_throttle() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "THROTTLE");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (status, _, json) = create_user(app.clone(), &root, "throttled", "viewer").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    let peer = "203.0.113.240";
    let other = "203.0.113.241";

    // Threshold failures (5) stay 401; the 6th is 429 with Retry-After.
    for failure in 1..=5 {
        let (status, _, json) =
            local_login(app.clone(), peer, "throttled", "wrong-password", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "failure {failure}: {json}");
        assert_eq!(json["error"]["type"], "authentication_error", "failure {failure}");
    }
    let (status, headers, json) =
        local_login(app.clone(), peer, "throttled", "wrong-password", None).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
    assert_eq!(json["error"]["type"], "authentication_throttled");
let retry_after = headers
.get(header::RETRY_AFTER)
.and_then(|value| value.to_str().ok())
.and_then(|value| value.parse::<u64>().ok())
.expect("numeric Retry-After");
// Bounded by the configured backoff (read from the crate, so the test
// tracks the constant rather than pinning a stale number).
let backoff_secs = ai_gateway::admin::ADMIN_THROTTLE_BACKOFF.as_secs();
assert!(
    (1..=backoff_secs).contains(&retry_after),
    "Retry-After {retry_after} must be within the {backoff_secs} s backoff"
);

    // A throttled peer is refused even with the CORRECT password.
    let (status, _, json) = local_login(app.clone(), peer, "throttled", "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
    assert_eq!(json["error"]["type"], "authentication_throttled");

    // Another peer is untouched by the first peer's failures: on the SAME
    // app (shared throttle state, same user row) the second peer logs in
    // with the correct password and succeeds - so the 429 above really
    // was per-peer, not a global lockout.
    let (status, headers, json) = local_login(app.clone(), other, "throttled", "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::OK, "a different peer must not inherit the throttle: {json}");
    assert_eq!(json["username"], "throttled");
    assert!(session_cookie(&headers).contains("obey_admin_session="));

    // The throttled peer is STILL locked out after the other peer's
    // success (the success must not have reset the first peer's bucket).
    let (status, _, json) = local_login(app, peer, "throttled", "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
    assert_eq!(json["error"]["type"], "authentication_throttled");
}

/// **9b.** TOTP failures feed the same throttle: a user enrolled in MFA
/// who submits bad codes trips 429 on `/auth/local/login`, and the
/// throttle then also blocks `/auth/mfa/verify` for that peer.
#[tokio::test]
async fn totp_failures_trip_the_shared_throttle() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "THRMFA");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;

    let (status, _, json) = create_user(app.clone(), &root, "mfa-throttled", "viewer").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    // Log in from a clean peer and enroll TOTP.
    let (status, headers, json) =
        local_login(app.clone(), "198.51.100.21", "mfa-throttled", "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let cookie = session_cookie(&headers);
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/auth/mfa/enroll")
            .header(header::COOKIE, &cookie)
            .header(CSRF, CSRF_VALUE)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
assert_eq!(status, StatusCode::OK, "enroll: {json}");
let enroll_secret = json["secret"].as_str().expect("secret").to_string();

// Password correct, TOTP wrong, five times: each is the generic 401
// (M1: no factor oracle) and records a failure on the shared throttle
// for the attacker's peer.
let attacker = "203.0.113.242";
let wrong = totp_wrong(&enroll_secret);
for failure in 1..=5 {
    let (status, _, json) = local_login(
        app.clone(),
        attacker,
        "mfa-throttled",
        "correct-horse-battery",
        Some(&wrong),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "failure {failure}: {json}");
    assert_eq!(
        json["error"]["type"], "authentication_error",
        "failure {failure} must use the generic credential envelope"
    );
}

// The same peer now hits 429 on BOTH TOTP-bearing surfaces.
let (status, headers, json) = local_login(
    app.clone(),
    attacker,
    "mfa-throttled",
    "correct-horse-battery",
    Some(&wrong),
)
.await;
assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
assert_eq!(json["error"]["type"], "authentication_throttled");
assert!(headers.get(header::RETRY_AFTER).is_some());
let (status, _, json) = send(
    app,
    Request::post("/admin/auth/mfa/verify")
    .header("x-forwarded-for", attacker)
    .header(CSRF, CSRF_VALUE)
    .header(header::CONTENT_TYPE, "application/json")
    .body(Body::from(format!(r#"{{"ticket":"any","code":"{wrong}"}}"#)))
    .unwrap(),
)
.await;
assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "shared throttle on mfa/verify: {json}");
assert_eq!(json["error"]["type"], "authentication_throttled");
}

// ---------------------------------------------------------------------------
// Scenario group 10: revision-guard 409 on stale SSO-settings save
// ---------------------------------------------------------------------------

/// **10.** PUT /admin/auth/settings with a stale `X-Obey-Config-Revision`
/// answers 409 `revision_conflict` carrying the current revision, and the
/// SSO settings are unchanged. A save with the current revision succeeds
/// and the new settings are live in the running config.
#[tokio::test]
async fn sso_settings_save_with_stale_revision_is_409() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "REVISION");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;

    // Fetch the current revision the way the SPA does.
    let (status, headers, _) = send(
        app.clone(),
        Request::get("/admin/config")
            .header(header::AUTHORIZATION, &root)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let current = headers
        .get("x-obey-config-revision")
        .and_then(|value| value.to_str().ok())
        .expect("current revision")
        .to_string();
    assert!(!current.is_empty());

    let settings = serde_json::json!({
        "oidc": {
            "enabled": true,
            "issuer": "https://idp.test",
            "client_id": "client-2",
            "client_secret_env": "ADMIN_SSO_IT_REVISION_SECRET",
            "authorization_endpoint": null,
            "token_endpoint": null,
            "jwks_endpoint": null,
            "allowed_domains": ["example.com"],
            "allow_basic_fallback": true
        }
    });

    // Stale revision -> 409 with the current revision for rebasing.
    let (status, _, json) = send(
        app.clone(),
        Request::put("/admin/auth/settings")
            .header(header::AUTHORIZATION, &root)
            .header(CSRF, CSRF_VALUE)
            .header("x-obey-config-revision", "0000000000000000000000000000000000000000000000000000000000000000")
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(settings.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT, "{json}");
    assert_eq!(json["error"]["type"], "revision_conflict");
    assert_eq!(json["error"]["current_revision"], current);
    // Nothing changed.
    {
        let live = fixture
            .store()
            .list_audit_events("sso.settings", 10)
            .expect("audit");
        assert!(live.is_empty(), "a rejected save must not audit a change: {live:?}");
    }

    // Current revision -> 200 and the new settings are live.
    let (status, _, json) = send(
        app.clone(),
        Request::put("/admin/auth/settings")
            .header(header::AUTHORIZATION, &root)
            .header(CSRF, CSRF_VALUE)
            .header("x-obey-config-revision", &current)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(settings.to_string()))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "current revision must save: {json}");
    let (status, _, json) = send(
        app,
        Request::get("/admin/config")
            .header(header::AUTHORIZATION, &root)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        json["admin"]["auth"]["oidc"]["client_id"], "client-2",
        "saved SSO settings must be live in the running config"
    );
}

// ---------------------------------------------------------------------------
// Scenario group 11: session lifecycle
// ---------------------------------------------------------------------------

/// Log in through SSO on `app` and hand back the cookie plus the user's
/// session rows from the isolated store.
async fn sso_login_and_sessions(
    app: axum::Router,
    key: &IdpKey,
    email: &str,
    store: &AdminAuthStore,
) -> (String, Vec<StoredSession>) {
    let (_, cookie) = sso_login(app, key, email).await;
    let user = store
        .get_user_by_username(email)
        .expect("lookup user")
        .expect("provisioned user");
    let sessions = store.list_sessions_for_user(&user.id).expect("sessions");
    (cookie, sessions)
}

/// **11a.** Idle expiry: a session idle for longer than 60 minutes no
/// longer validates (the row is removed on sight) - proved by backdating
/// `last_used_at` in the isolated store, well past the 60-min window but
/// inside the 12-h absolute lifetime.
#[tokio::test]
async fn session_idle_expiry_rejects_an_old_session() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "IDLE");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let store = fixture.store();
    let (cookie, sessions) = sso_login_and_sessions(app.clone(), &key, "idle@example.com", &store).await;
    assert_eq!(sessions.len(), 1);

    // Backdate last_used_at by 61 minutes (still inside the 12 h cap).
    let mut aged = sessions[0].clone();
    aged.last_used_at = Some(rfc3339(Utc::now() - ChronoDuration::minutes(61)));
    store.upsert_session(&aged).expect("backdate session");

    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SEE_OTHER, "idle-expired session must not authenticate");

    // Expired rows are deleted on sight.
    let user = store.get_user_by_username("idle@example.com").unwrap().unwrap();
    assert!(
        store.list_sessions_for_user(&user.id).unwrap().is_empty(),
        "validation deletes the expired row"
    );
}

/// **11b.** Absolute expiry: a session older than 12 hours is rejected
/// even with a fresh `last_used_at` (activity cannot extend the cap).
#[tokio::test]
async fn session_absolute_expiry_caps_activity() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "ABS");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let store = fixture.store();
    let (cookie, sessions) =
        sso_login_and_sessions(app.clone(), &key, "absolute@example.com", &store).await;

    // Backdate created_at past 12 h; keep last_used_at now; expires_at
    // (the row's own cap) also moved past, as a real aged row would be.
    let mut aged = sessions[0].clone();
    let created = Utc::now() - ChronoDuration::hours(13);
    aged.created_at = Some(rfc3339(created));
    aged.last_used_at = Some(rfc3339(Utc::now()));
    aged.expires_at = Some(rfc3339(created + ChronoDuration::seconds(12 * 3600)));
    store.upsert_session(&aged).expect("backdate session");

    let (status, _, _) = send(
        app,
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SEE_OTHER, "absolute cap must reject the session");
}

/// **11c.** Logout revokes the session server-side and clears the cookie;
/// the old cookie value is dead afterwards; logout without a cookie is
/// idempotent 200.
#[tokio::test]
async fn logout_revokes_session_and_clears_cookie() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "LOGOUT");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let store = fixture.store();
    let (cookie, _) = sso_login_and_sessions(app.clone(), &key, "logout@example.com", &store).await;

    let (status, headers, json) = send(
        app.clone(),
        Request::post("/admin/auth/logout")
            .header(header::COOKIE, &cookie)
            .header(CSRF, CSRF_VALUE)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let cleared = headers
        .get(header::SET_COOKIE)
        .and_then(|value| value.to_str().ok())
        .expect("clear cookie");
    assert!(cleared.contains("obey_admin_session=;"), "{cleared}");
    assert!(cleared.contains("Max-Age=0"), "{cleared}");

    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SEE_OTHER, "revoked cookie must be dead");

// Logging out with no cookie is still 200 (idempotent).
let (status, _, _) = send(
    app,
    Request::post("/admin/auth/logout")
    .header(CSRF, CSRF_VALUE)
    .body(Body::empty())
    .unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK);
}

/// **11d.** Cookie `Secure` attribute over HTTP: a login that arrived
/// through an HTTPS reverse proxy (`X-Forwarded-Proto: https`) sets
/// `Secure` on the session cookie; a plain-HTTP login does not. (Unit
/// tests pin `CookieSecurity::detect_from`; this is the route-level
/// proof that the login handler threads the header through.)
#[tokio::test]
async fn session_cookie_is_secure_behind_an_https_proxy() {
let idp = MockServer::start().await;
let mut fixture = Fixture::sso(&idp.uri(), "SECURE");
let _secret = fixture.secret();
let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
let app = fixture.app().await;
let key = IdpKey::generate_arc();
mount_idp(&idp, &key).await;

// Proxy leg: SSO callback with X-Forwarded-Proto: https.
let (state, nonce) = begin_sso(app.clone()).await;
let uri = format!(
"/admin/auth/callback?code={}&state={state}",
callback_code(&nonce, "secure@example.com")
);
let resp = send_raw(
app.clone(),
Request::get(&uri)
.header("x-forwarded-proto", "https")
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(resp.status(), StatusCode::OK);
let cookie = resp
.headers()
.get(header::SET_COOKIE)
.and_then(|value| value.to_str().ok())
.expect("Set-Cookie on the proxied login");
assert!(cookie.contains("; Secure"), "https proxy must set Secure: {cookie}");
assert!(cookie.contains("HttpOnly"), "{cookie}");
assert!(cookie.contains("SameSite=Lax"), "{cookie}");

// Proxy leg, local login surface: same header, same attribute.
let (status, _, json) = create_user(app.clone(), &root, "secure-local", "viewer").await;
assert_eq!(status, StatusCode::CREATED, "{json}");
let (status, headers, json) = send(
app.clone(),
Request::post("/admin/auth/local/login")
.header("x-forwarded-proto", "https")
.header(CSRF, CSRF_VALUE)
.header(header::CONTENT_TYPE, "application/json")
.body(Body::from(
r#"{"username":"secure-local","password":"correct-horse-battery"}"#,
))
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "{json}");
let cookie = headers
.get(header::SET_COOKIE)
.and_then(|value| value.to_str().ok())
.expect("Set-Cookie on the proxied local login");
assert!(cookie.contains("; Secure"), "https proxy must set Secure: {cookie}");

// Direct HTTP (no header): no Secure attribute.
let resp = send_raw(
app.clone(),
Request::get("/admin/auth/login").body(Body::empty()).unwrap(),
)
.await;
assert_eq!(resp.status(), StatusCode::SEE_OTHER);
let params = query_params(
resp.headers()
.get(header::LOCATION)
.and_then(|value| value.to_str().ok())
.expect("Location"),
);
let uri = format!(
"/admin/auth/callback?code={}&state={}",
callback_code(&params["nonce"], "plain@example.com"),
params["state"]
);
let resp = send_raw(
app,
Request::get(&uri).body(Body::empty()).unwrap(),
)
.await;
assert_eq!(resp.status(), StatusCode::OK);
let cookie = resp
.headers()
.get(header::SET_COOKIE)
.and_then(|value| value.to_str().ok())
.expect("Set-Cookie on the direct login");
assert!(
!cookie.contains("Secure"),
"plain HTTP must not set Secure: {cookie}"
);
}

/// **11d.** Restart survival: sessions live in the SQLite store, so a
/// rebuilt `GatewayServer` on the same data dir still honors the cookie.
#[tokio::test]
async fn session_survives_a_gateway_restart() {
    let idp = MockServer::start().await;
    let fixture = Fixture::sso(&idp.uri(), "RESTART");
    let _secret = fixture.secret();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let store = fixture.store();
    let (cookie, _) =
        sso_login_and_sessions(app, &key, "restart@example.com", &store).await;

    // Rebuild the whole server (new process simulation) on the same dir.
    let restarted = fixture.app().await;
    let (status, _, json) = send(
        restarted,
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "cookie must survive a restart: {json}");
    assert_eq!(json["sessions"].as_array().expect("sessions").len(), 1);
}

/// **11e.** Per-session revoke: listing shows every session with its
/// metadata, and DELETE `/auth/sessions/{id}` revokes exactly that one
/// (the other stays valid; a foreign hash is 404).
///
/// The revoke legs run as an admin-promoted user; the self-service
/// (viewer) path is covered by `any_role_may_revoke_its_own_session`.
#[tokio::test]
async fn per_session_revoke_kills_exactly_one_session() {
 let idp = MockServer::start().await;
 let mut fixture = Fixture::sso(&idp.uri(), "REVOKE");
 let _secret = fixture.secret();
 let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
 let app = fixture.app().await;
 let key = IdpKey::generate_arc();
 mount_idp(&idp, &key).await;

 // Two independent sessions for one user.
 let (app, first) = sso_login(app.clone(), &key, "revoke@example.com").await;
 let (app, _second) = sso_login(app, &key, "revoke@example.com").await;

 let (status, _, json) = send(
 app.clone(),
 Request::get("/admin/auth/sessions")
 .header(header::COOKIE, &first)
 .body(Body::empty())
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "{json}");
 let listed = json["sessions"].as_array().expect("sessions array").clone();
 assert_eq!(listed.len(), 2, "both sessions listed: {listed:?}");
 for session in &listed {
 assert!(session["id"].is_string() && session["id"].as_str().unwrap().len() == 64);
 assert_eq!(session["login_method"], "sso");
 }

// Also exercise the revoke through the admin-promoted path: promoting
// revokes both sessions, so log back in twice.
 let (status, _, json) = send(
 app.clone(),
 Request::put("/admin/auth/users/revoke@example.com")
 .header(header::AUTHORIZATION, &root)
 .header(CSRF, CSRF_VALUE)
 .header(header::CONTENT_TYPE, "application/json")
 .body(Body::from(r#"{"role":"admin"}"#))
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "promote for revoke: {json}");
 let (app, first) = sso_login(app.clone(), &key, "revoke@example.com").await;
 let (app, second) = sso_login(app, &key, "revoke@example.com").await;

// List again and revoke the OTHER session by hash, as the owner. The
// listing has no guaranteed order (the two rows can tie on their
// timestamps), so pick by identity - the hash that is not the caller's
// own - instead of trusting `listed[1]`.
let own_hash = {
    use sha2::Digest as _;
    let token = first.split_once('=').map(|(_, token)| token).unwrap_or(&first);
    let digest = sha2::Sha256::digest(token.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
};
let (status, _, json) = send(
    app.clone(),
    Request::get("/admin/auth/sessions")
    .header(header::COOKIE, &first)
    .body(Body::empty())
    .unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "{json}");
let listed = json["sessions"].as_array().expect("sessions array").clone();
assert_eq!(listed.len(), 2, "both sessions listed after re-login: {listed:?}");
let second_hash = listed
    .iter()
    .map(|session| session["id"].as_str().expect("hash").to_string())
    .find(|hash| hash != &own_hash)
    .expect("the other session's hash")
    .to_string();
 let (status, _, json) = send(
 app.clone(),
 Request::delete(format!("/admin/auth/sessions/{second_hash}"))
 .header(header::COOKIE, &first)
 .header(CSRF, CSRF_VALUE)
 .body(Body::empty())
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "revoke: {json}");

 // The revoked cookie is dead; the first one still works.
 let (status, _, _) = send(
 app.clone(),
 Request::get("/admin/auth/sessions")
 .header(header::COOKIE, &second)
 .body(Body::empty())
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::SEE_OTHER, "revoked session must be dead");
 let (status, _, json) = send(
 app.clone(),
 Request::get("/admin/auth/sessions")
 .header(header::COOKIE, &first)
 .body(Body::empty())
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::OK, "{json}");
 assert_eq!(json["sessions"].as_array().unwrap().len(), 1);

 // A hash the user does not own is 404, not a revoke.
 let (status, _, _) = send(
 app,
 Request::delete("/admin/auth/sessions/0000000000000000000000000000000000000000000000000000000000000000")
 .header(header::COOKIE, &first)
 .header(CSRF, CSRF_VALUE)
 .body(Body::empty())
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::NOT_FOUND);
}

/// Self-service revoke: any role may revoke its OWN session by hash
/// (`/auth/sessions/{id}` is SelfService in the RBAC table and the
/// handler enforces ownership), and a hash the caller does not own is
/// 404 — a viewer can never revoke another user's session.
#[tokio::test]
async fn any_role_may_revoke_its_own_session() {
 let idp = MockServer::start().await;
 let fixture = Fixture::sso(&idp.uri(), "REVOKEOWN");
 let _secret = fixture.secret();
 let app = fixture.app().await;
 let key = IdpKey::generate_arc();
 mount_idp(&idp, &key).await;

let (app, _first) = sso_login(app.clone(), &key, "own@example.com").await;
let (app, second) = sso_login(app.clone(), &key, "own@example.com").await;
// A second, different user (viewer by default) with its own session.
let (app, other) = sso_login(app.clone(), &key, "other@example.com").await;
let (status, _, json) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &second)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "{json}");
let hash = json["sessions"][0]["id"].as_str().unwrap().to_string();
let (status, _, json) = send(
app.clone(),
Request::delete(format!("/admin/auth/sessions/{hash}"))
.header(header::COOKIE, &second)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "viewer self-service revoke: {json}");

// Another user's session hash is NOT revocable: 404, and the target
// session still works.
let (status, _, json) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &other)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "{json}");
let foreign_hash = json["sessions"][0]["id"].as_str().unwrap().to_string();
let (status, _, _) = send(
app.clone(),
Request::delete(format!("/admin/auth/sessions/{foreign_hash}"))
.header(header::COOKIE, &second)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::NOT_FOUND, "foreign session must not be revocable");
let (status, _, _) = send(
app,
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &other)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "the foreign session must survive the attempt");
}

// ---------------------------------------------------------------------------
// Scenario group 12: MFA
// ---------------------------------------------------------------------------

/// **12.** The whole MFA lifecycle on real routes: enroll -> login with a
/// TOTP code -> the same code replayed is rejected -> a recovery code
/// completes the login and is single-use -> an admin MFA reset clears
/// the enrollment and revokes every session.
#[tokio::test]
async fn mfa_enroll_login_replay_recovery_and_admin_reset() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "MFA");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let peer = "198.51.100.31";

    let (status, _, json) = create_user(app.clone(), &root, "mfa-user", "viewer").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    // Password-only login works before enrollment.
    let (status, headers, json) =
        local_login(app.clone(), peer, "mfa-user", "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let cookie = session_cookie(&headers);

    // Enroll: secret + recovery codes returned exactly once.
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/auth/mfa/enroll")
            .header(header::COOKIE, &cookie)
            .header(CSRF, CSRF_VALUE)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "enroll: {json}");
    let secret = json["secret"].as_str().expect("secret").to_string();
    let recovery: Vec<String> = json["recovery_codes"]
        .as_array()
        .expect("recovery codes")
        .iter()
        .map(|code| code.as_str().unwrap().to_string())
        .collect();
    assert_eq!(recovery.len(), 10, "ten recovery codes");
    assert!(json["uri"].as_str().unwrap().contains("otpauth://totp/"));
    assert!(json["qr_svg"].as_str().unwrap().contains("<svg"));

// Now a password-only login demands the TOTP factor and carries a
// single-use pending-MFA ticket (B1).
let (status, _, json) =
    local_login(app.clone(), peer, "mfa-user", "correct-horse-battery", None).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
assert_eq!(json["error"]["type"], "mfa_required");
let ticket = json["error"]["ticket"]
    .as_str()
    .expect("pending-MFA ticket")
    .to_string();
assert!(!ticket.is_empty());

// B1: the ticket completes the second factor with a valid code.
// (This must run BEFORE any other TOTP use for this user in the same
// 30-second step: TOTP replay protection would reject a second code.)
let fresh = totp_now(&secret);
let (status, headers2, json) = mfa_verify(app.clone(), peer, &ticket, Some(&fresh), None).await;
assert_eq!(status, StatusCode::OK, "ticket + code: {json}");
assert_eq!(json["username"], "mfa-user", "{json}");
let ticket_cookie = session_cookie(&headers2);
// B1: replaying the consumed ticket fails (it was removed on take,
// regardless of the outcome), with the generic envelope.
let replay_code = totp_now(&secret);
let (status, _, json) = mfa_verify(app.clone(), peer, &ticket, Some(&replay_code), None).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "a consumed ticket must not verify twice: {json}");
assert_eq!(json["error"]["type"], "authentication_error");
// B1: username-only verification no longer exists.
let (status, _, json) = send(
    app.clone(),
    Request::post("/admin/auth/mfa/verify")
        .header("x-forwarded-for", peer)
        .header(CSRF, CSRF_VALUE)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(format!(
            r#"{{"username":"mfa-user","code":"{fresh}"}}"#
        )))
        .unwrap(),
)
.await;
assert_eq!(status, StatusCode::BAD_REQUEST, "username-only verify is gone (ticket is required): {json}");
assert_eq!(json["error"]["type"], "validation_error");

// Password + valid TOTP -> session issued. Uses a FRESH peer and a
// recovery code? No — recovery is a different test. Instead sleep past
// the TOTP step boundary so the same code is not replayed.
std::thread::sleep(std::time::Duration::from_secs(31));
let code_later = totp_now(&secret);
let (status, headers, json) =
    local_login(app.clone(), peer, "mfa-user", "correct-horse-battery", Some(&code_later)).await;
assert_eq!(status, StatusCode::OK, "TOTP login: {json}");
let totp_cookie = session_cookie(&headers);
assert_eq!(json["username"], "mfa-user", "{json}");

// A wrong code is rejected with the generic envelope (M1).
let (status, _, json) = local_login(
    app.clone(),
    "198.51.100.32",
    "mfa-user",
    "correct-horse-battery",
    Some(&totp_wrong(&secret)),
)
.await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
assert_eq!(json["error"]["type"], "authentication_error");

// Recovery codes: the enrollment response carries them and the store
// consumes each exactly once (the task-3 single-use guarantee); the
// HTTP login path is covered by `recovery_code_completes_login`. Pin
// the store-level semantics here so the guarantee is not lost.
 let store = fixture.store();
 let row = store.get_user_by_username("mfa-user").unwrap().unwrap();
 let stored_codes = store.list_recovery_codes(&row.id).unwrap();
 assert_eq!(stored_codes.len(), 10, "ten hashed codes persisted");
 assert!(stored_codes.iter().all(|code| !code.used));
 let code_hash = ai_gateway::admin_auth::totp::hash_recovery_code(&recovery[0]);
 let consumed = store
 .consume_recovery_code(&code_hash)
 .expect("consume once");
 assert_eq!(consumed.as_deref(), Some(row.id.as_str()), "first use succeeds for the owner");
 let reused = store
 .consume_recovery_code(&code_hash)
 .expect("second use");
 assert!(reused.is_none(), "recovery codes are single-use");
 let unknown = ai_gateway::admin_auth::totp::hash_recovery_code("not-a-real-recovery-code");
 assert!(
 store.consume_recovery_code(&unknown).expect("unknown code").is_none(),
 "an unknown code is rejected"
 );

 // Admin MFA reset clears the enrollment and revokes every session.
 let (status, _, json) = send(
 app.clone(),
 Request::post("/admin/auth/users/mfa-user/mfa/reset")
 .header(header::AUTHORIZATION, &root)
 .header(CSRF, CSRF_VALUE)
 .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "reset: {json}");
    let store = fixture.store();
    let row = store.get_user_by_username("mfa-user").unwrap().unwrap();
    assert!(!row.totp_enabled, "reset clears totp_enabled");
    assert!(row.totp_enc.is_none(), "reset clears the sealed seed");
    assert!(row.last_totp_step.is_none(), "reset clears the replay counter");
    assert!(store.list_recovery_codes(&row.id).unwrap().is_empty(), "reset purges recovery codes");
    assert!(store.list_sessions_for_user(&row.id).unwrap().is_empty(), "reset revokes sessions");
    for dead in [&cookie, &totp_cookie, &ticket_cookie] {
        let (status, _, _) = send(
            app.clone(),
            Request::get("/admin/auth/sessions")
                .header(header::COOKIE, dead)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::SEE_OTHER, "every session must be revoked after reset");
    }

 // After the reset, password-only login works again.
 let (status, _, json) =
 local_login(app, "198.51.100.35", "mfa-user", "correct-horse-battery", None).await;
 assert_eq!(status, StatusCode::OK, "{json}");
}

/// **12a.** Recovery-code login (spec task 3, Req 3.8): a recovery code
/// submitted in place of the TOTP completes the login and is consumed
/// exactly once — on both TOTP-bearing surfaces (`/auth/local/login` and
/// `/auth/mfa/verify`). A wrong or already-used code is rejected without
/// revealing whether it existed, and each failure feeds the shared
/// throttle like a TOTP failure.
#[tokio::test]
async fn recovery_code_completes_login() {
let idp = MockServer::start().await;
let mut fixture = Fixture::sso(&idp.uri(), "RECOVER");
let _secret = fixture.secret();
let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
let app = fixture.app().await;
let password = "correct-horse-battery";

let (status, _, json) = create_user(app.clone(), &root, "recover-user", "viewer").await;
assert_eq!(status, StatusCode::CREATED, "{json}");
let (status, headers, _) =
local_login(app.clone(), "198.51.100.61", "recover-user", password, None).await;
assert_eq!(status, StatusCode::OK);
let cookie = session_cookie(&headers);
let (status, _, json) = send(
app.clone(),
Request::post("/admin/auth/mfa/enroll")
.header(header::COOKIE, &cookie)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK);
let enroll_secret = json["secret"].as_str().expect("secret").to_string();
let codes: Vec<String> = json["recovery_codes"]
    .as_array()
.expect("recovery codes")
.iter()
.map(|code| code.as_str().unwrap().to_string())
.collect();
let (code, code2, code3) = (codes[0].clone(), codes[1].clone(), codes[2].clone());

// 1) local/login accepts the recovery code in place of the TOTP factor.
let (status, _, json) = local_login(
app.clone(),
"198.51.100.62",
"recover-user",
password,
Some(&code),
)
.await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "totp_code must not consume a recovery code: {json}");
let (status, headers, json) = send(
app.clone(),
Request::post("/admin/auth/local/login")
.header("x-forwarded-for", "198.51.100.62")
.header(CSRF, CSRF_VALUE)
.header(header::CONTENT_TYPE, "application/json")
.body(Body::from(format!(
r#"{{"username":"recover-user","password":"{password}","recovery_code":"{code}"}}"#
)))
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "recovery-code login: {json}");
let recovered_cookie = session_cookie(&headers);
let (status, _, _) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &recovered_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "recovery login issues a working session");

// 2) The same code is single-use: rejected on retry.
let (status, _, json) = send(
app.clone(),
Request::post("/admin/auth/local/login")
.header("x-forwarded-for", "198.51.100.63")
.header(CSRF, CSRF_VALUE)
.header(header::CONTENT_TYPE, "application/json")
.body(Body::from(format!(
r#"{{"username":"recover-user","password":"{password}","recovery_code":"{code}"}}"#
)))
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "single-use: {json}");
assert_eq!(json["error"]["type"], "authentication_error", "same generic shape as a wrong TOTP (M1): {json}");

// 3) mfa/verify accepts a recovery code too (second unused code), but
// only with a pending-MFA ticket (B1).
let (status, _, json) =
    local_login(app.clone(), "198.51.100.64", "recover-user", password, None).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
let ticket = json["error"]["ticket"].as_str().expect("ticket").to_string();
let (status, _, json) =
    mfa_verify(app.clone(), "198.51.100.64", &ticket, None, Some(&code2)).await;
assert_eq!(status, StatusCode::OK, "recovery code on mfa/verify: {json}");
// m7: the login response tells the UI how many codes remain.
let (status, _, json) =
    local_login(app.clone(), "198.51.100.65", "recover-user", password, None).await;
let ticket3 = json["error"]["ticket"].as_str().expect("ticket").to_string();
let _ = status;
let (status, _, json) = mfa_verify(app.clone(), "198.51.100.65", &ticket3, None, Some(&code3)).await;
assert_eq!(status, StatusCode::OK, "third recovery code: {json}");
assert!(
    json["recovery_codes_remaining"].is_u64(),
    "recovery-code login reports remaining codes (m7): {json}"
);

// 4) A wrong recovery code feeds the shared throttle: five failures
// trip 429 on that peer, indistinguishable from TOTP failures.
let attacker = "203.0.113.243";
for failure in 1..=5 {
    let (status, _, json) = mfa_verify(
        app.clone(),
        attacker,
        "not-a-real-ticket",
        None,
        Some("aaaaa-bbbb-cccc"),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "failure {failure}: {json}");
    assert_eq!(json["error"]["type"], "authentication_error", "failure {failure}");
}
let (status, headers, json) = mfa_verify(
    app.clone(),
    attacker,
    "not-a-real-ticket",
    None,
    Some("aaaaa-bbbb-cccc"),
)
.await;
assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "throttle fed: {json}");
assert_eq!(json["error"]["type"], "authentication_throttled");
assert!(headers.get(header::RETRY_AFTER).is_some());

// 5) A different peer with a valid unused code is unaffected by the
// attacker's throttle bucket (fresh password check mints a fresh ticket).
let (status, _, json) =
    local_login(app.clone(), "198.51.100.66", "recover-user", password, None).await;
let ticket = json["error"]["ticket"].as_str().expect("ticket").to_string();
let _ = status;
let (status, _, json) = mfa_verify(app, "198.51.100.66", &ticket, Some(&totp_now(&enroll_secret)), None).await;
assert_eq!(status, StatusCode::OK, "other peer, valid code: {json}");
}

/// **12c.** POST /admin/auth/mfa/disable over HTTP: an enrolled user can
/// turn TOTP off for their own account with their session, and a
/// password-only login works again straight after (no TOTP, no ticket).
/// The session that disabled survives; every OTHER session is revoked
/// (M3).
#[tokio::test]
async fn mfa_disable_restores_password_only_login() {
let idp = MockServer::start().await;
let mut fixture = Fixture::sso(&idp.uri(), "DISABLE");
let _secret = fixture.secret();
let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
let app = fixture.app().await;
let password = "correct-horse-battery";

let (status, _, json) = create_user(app.clone(), &root, "disable-user", "viewer").await;
assert_eq!(status, StatusCode::CREATED, "{json}");

// Enroll, then prove the gate is on (password-only is refused).
let (status, headers, json) =
local_login(app.clone(), "198.51.100.91", "disable-user", password, None).await;
assert_eq!(status, StatusCode::OK, "{json}");
let cookie = session_cookie(&headers);
let (status, _, json) = send(
app.clone(),
Request::post("/admin/auth/mfa/enroll")
.header(header::COOKIE, &cookie)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "enroll: {json}");
let secret = json["secret"].as_str().expect("secret").to_string();
// A second session of the same user, to prove M3 below.
let (status, headers, json) =
local_login(app.clone(), "198.51.100.92", "disable-user", password, Some(&totp_now(&secret))).await;
assert_eq!(status, StatusCode::OK, "second session: {json}");
let other_cookie = session_cookie(&headers);
let (status, _, json) =
local_login(app.clone(), "198.51.100.93", "disable-user", password, None).await;
assert_eq!(status, StatusCode::UNAUTHORIZED, "{json}");
assert_eq!(json["error"]["type"], "mfa_required");

// Disable with the first session: 200 and the store is cleared.
let (status, _, json) = send(
app.clone(),
Request::post("/admin/auth/mfa/disable")
.header(header::COOKIE, &cookie)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "disable: {json}");
let store = fixture.store();
let row = store.get_user_by_username("disable-user").unwrap().unwrap();
assert!(!row.totp_enabled, "disable clears totp_enabled");
assert!(row.totp_enc.is_none(), "disable clears the sealed seed");

// Password-only login works again.
let (status, headers, json) =
local_login(app.clone(), "198.51.100.94", "disable-user", password, None).await;
assert_eq!(status, StatusCode::OK, "password-only login after disable: {json}");
assert_eq!(json["username"], "disable-user");
let fresh_cookie = session_cookie(&headers);

// M3: the OTHER session was revoked; the disabling session survived.
let (status, _, _) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &other_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::SEE_OTHER, "other session revoked by the enrollment change");
let (status, _, _) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &cookie)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "the disabling session survives");
let (status, _, _) = send(
app,
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &fresh_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "the post-disable session works");
}

/// **12b.** `require_mfa` gating: with `admin.auth.require_mfa` on, an
/// admin or operator WITHOUT TOTP enrollment gets
/// `mfa_enrollment_required` and no session; a viewer (exempt) logs in
/// normally; once the stored user is enrolled, the admin gets a session.
#[tokio::test]
async fn require_mfa_gates_admin_and_operator_until_enrolled() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "REQMFA");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    fixture.config.admin.auth.require_mfa = true;
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    for (name, role) in [
        ("req-admin", "admin"),
        ("req-operator", "operator"),
        ("req-viewer", "viewer"),
    ] {
        let (status, _, json) = create_user(app.clone(), &root, name, role).await;
        assert_eq!(status, StatusCode::CREATED, "create {name}: {json}");
    }

// M4: admin and operator without enrollment get a pre-enrollment
// session (401 mfa_enrollment_required + cookie) that can reach ONLY
// the enrollment surface; everything else is 403.
for (name, peer) in [("req-admin", "198.51.100.41"), ("req-operator", "198.51.100.42")] {
    let (status, headers, json) =
        local_login(app.clone(), peer, name, "correct-horse-battery", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED, "{name}: {json}");
    assert_eq!(json["error"]["type"], "mfa_enrollment_required", "{name}");
    let pre_cookie = headers
        .get(header::SET_COOKIE)
        .expect("M4: pre-enrollment session cookie")
        .to_str()
        .expect("cookie value")
        .split(';')
        .next()
        .expect("cookie pair")
        .to_string();
    // Allowed: own sessions (SPA boot probe).
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &pre_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{name}: sessions probe must pass the enrollment gate");
    // Allowed: enroll + logout (exercised below for req-admin).
    // Denied: everything outside the enrollment surface.
    for (method, path) in [
        (axum::http::Method::GET, "/admin/auth/users"),
        (axum::http::Method::GET, "/admin/config"),
        (axum::http::Method::POST, "/admin/auth/mfa/disable"),
    ] {
        let (status, _, json) = send(
            app.clone(),
            Request::builder()
                .method(method.clone())
                .uri(path)
                .header(header::COOKIE, &pre_cookie)
                .header(CSRF, CSRF_VALUE)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "{name} {method} {path} must be gated: {json}"
        );
        assert_eq!(
            json["error"]["type"],
            "mfa_enrollment_required",
            "{name} {method} {path}"
        );
    }
}

// The pre-enrollment session can reach the enroll route, and once
// enrolled the gate lifts for the SAME cookie (the user row is
// authoritative — no re-login needed).
{
    let (status, headers, _) = local_login(
        app.clone(),
        "198.51.100.45",
        "req-admin",
        "correct-horse-battery",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    let pre_cookie = session_cookie(&headers);
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/auth/mfa/enroll")
            .header(header::COOKIE, &pre_cookie)
            .header(CSRF, CSRF_VALUE)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "pre-enrollment session can enroll: {json}");
    // The fresh enrollment seals the seed; the same session may now
    // verify the factor and reach the admin surface. The pre-enrollment
    // cookie still only carries the enrollment marker, so a full login
    // is required to obtain an unrestricted session — which is exactly
    // the designed flow (enroll -> login with TOTP).
    let store = fixture.store();
    let admin_row = store.get_user_by_username("req-admin").unwrap().unwrap();
    assert!(admin_row.totp_enabled, "enrollment persisted for req-admin");
}

// t8: the SAME gate applies to the SSO callback for a stored admin. An
// SSO identity that already has an admin row (promoted earlier) but no
// TOTP seed gets the enrollment-required shape - 401
// `mfa_enrollment_required` + a pre-enrollment cookie - instead of a
// full session, and that cookie can enroll.
{
// Seed a stored admin row behind an SSO identity: provision via SSO
// (lands as viewer), promote with break-glass, then let SSO log in
// again as the now-admin user.
let (_app, _sso_admin_cookie) = sso_login(app.clone(), &key, "sso-admin@example.com").await;
let (status, _, json) = send(
app.clone(),
Request::put("/admin/auth/users/sso-admin@example.com")
.header(header::AUTHORIZATION, &root)
.header(CSRF, CSRF_VALUE)
.header(header::CONTENT_TYPE, "application/json")
.body(Body::from(r#"{"role":"admin"}"#))
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "promote sso-admin: {json}");

let (state, nonce) = begin_sso(app.clone()).await;
let uri = format!(
"/admin/auth/callback?code={}&state={state}",
callback_code(&nonce, "sso-admin@example.com")
);
let resp = send_raw(
app.clone(),
Request::get(&uri).body(Body::empty()).unwrap(),
)
.await;
assert_eq!(
resp.status(),
StatusCode::UNAUTHORIZED,
"an unenrolled stored admin must be gated on the SSO path too"
);
let pre_cookie = session_cookie(resp.headers());
let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
let json: serde_json::Value =
serde_json::from_slice(&body).expect("the enrollment gate answers JSON");
assert_eq!(json["error"]["type"], "mfa_enrollment_required", "{json}");
// The viewer's own earlier cookie is unrelated; this one is the
// pre-enrollment session and may reach the enroll route.
let (status, _, json) = send(
app.clone(),
Request::post("/admin/auth/mfa/enroll")
.header(header::COOKIE, &pre_cookie)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "SSO pre-enrollment session can enroll: {json}");
let row = fixture
.store()
.get_user_by_username("sso-admin@example.com")
.unwrap()
.unwrap();
assert!(row.totp_enabled, "enrollment persisted for the SSO admin");
}

// Viewer is exempt.
let (status, headers, json) =
    local_login(app.clone(), "198.51.100.43", "req-viewer", "correct-horse-battery", None).await;
assert_eq!(status, StatusCode::OK, "viewer exempt: {json}");
assert!(headers.get(header::SET_COOKIE).is_some());
let _viewer_cookie = session_cookie(&headers);

    // An SSO login as a fresh viewer also issues a session (viewer exempt)
    // and can enroll through the self-service route.
    let (app, sso_viewer_cookie) = sso_login(app.clone(), &key, "sso-viewer@example.com").await;
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/auth/mfa/enroll")
            .header(header::COOKIE, &sso_viewer_cookie)
            .header(CSRF, CSRF_VALUE)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "self-service enroll: {json}");

    // The gate lifts once the stored user is enrolled: seed the store the
    // way /mfa/enroll does, then the admin logs in with the TOTP factor.
    let store = fixture.store();
    let admin_row = store.get_user_by_username("req-admin").unwrap().unwrap();
    let secret = ai_gateway::admin_auth::totp::generate_secret().expect("secret");
    let sealed =
        ai_gateway::admin_auth::totp::encrypt_seed(&store, &secret).expect("seal seed");
    store
        .set_totp(&admin_row.id, Some(&sealed), true)
        .expect("enable totp");

    let (status, headers, json) = local_login(
        app.clone(),
        "198.51.100.44",
        "req-admin",
        "correct-horse-battery",
        Some(&totp_now(&secret)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "enrolled admin may log in: {json}");
    assert!(headers.get(header::SET_COOKIE).is_some());
    let admin_cookie = session_cookie(&headers);
    let (status, _, json) = send(
        app,
        Request::get("/admin/auth/users")
            .header(header::COOKIE, &admin_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "admin session works: {json}");
}

// ---------------------------------------------------------------------------
// Scenario group 13: store failure -> 503 fail-closed
// ---------------------------------------------------------------------------

/// **13.** Store failure fails closed: when `store_path` points into an
/// unusable location the gateway refuses to start (never up without its
/// identity store), and when the store fails at runtime every protected
/// route answers 503 `authentication_unavailable` with `Retry-After` -
/// never a pass-through, never a 401 that would look like a credential
/// problem.
#[tokio::test]
async fn store_failure_fails_closed_with_503() {
    let idp = MockServer::start().await;

    // Unopenable store: a directory where the database file should be.
    // The server must refuse to come up rather than run without identity
    // state.
    let mut fixture = Fixture::sso(&idp.uri(), "FC");
    let _secret = fixture.secret();
    let dir_as_db = fixture.dir.join("not-a-file.db");
    std::fs::create_dir_all(&dir_as_db).expect("create decoy directory");
    fixture.config.admin.auth.store_path = Some(dir_as_db.to_string_lossy().into_owned());
    let outcome = GatewayServer::new(fixture.config.clone(), Some(fixture.config_path.clone())).await;
    assert!(
        outcome.is_err(),
        "an unopenable admin-auth store must abort startup (fail closed)"
    );

    // Runtime failure: a healthy, logged-in server whose session store
    // breaks underneath it. Dropping the `sessions` table through a
    // second connection makes every subsequent `validate` lookup a store
    // error; the middleware must fail closed with 503 for the previously
    // valid cookie.
    let runtime = Fixture::sso(&idp.uri(), "FCRT");
    let _secret = runtime.secret();
    let app = runtime.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let (app, cookie) = sso_login(app.clone(), &key, "failclosed@example.com").await;
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "sanity: the cookie works before the break");

    // Break the store: remove the sessions table under the live server.
    rusqlite::Connection::open(runtime.store_path.clone())
        .expect("open store file")
        .execute_batch("DROP TABLE IF EXISTS sessions;")
        .expect("drop sessions table");

    // The same cookie is now 503 - not 401/303, and never a pass-through.
    let (status, headers, json) = send(
        app.clone(),
        Request::get("/admin/auth/sessions")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "store failure must 503: {json}");
    assert_eq!(json["error"]["type"], "authentication_unavailable");
    assert_eq!(
        headers.get(header::RETRY_AFTER).and_then(|value| value.to_str().ok()),
        Some("5")
    );

    // A protected read elsewhere fails closed too (not a redirect).
    let (status, _, json) = send(
        app.clone(),
        Request::get("/admin/config")
            .header(header::COOKIE, &cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{json}");
    assert_eq!(json["error"]["type"], "authentication_unavailable");

 // An unauthenticated mutation is still refused (401: there is no
 // identity to look up, so the store break does not apply) - never a
 // pass-through.
 let (status, _, _) = send(
 app,
 Request::post("/admin/circuit-breaker/reset")
 .header(CSRF, CSRF_VALUE)
 .header(header::CONTENT_TYPE, "application/json")
 .body(Body::from("{}"))
 .unwrap(),
 )
 .await;
 assert_eq!(status, StatusCode::UNAUTHORIZED);
}

// ---------------------------------------------------------------------------
// Scenario group 14: failed-login audit events
// ---------------------------------------------------------------------------

/// **14.** Failed logins are audited: `auth.failed` events exist with the
/// attempted actor and the peer IP, and the admin-only audit view
/// surfaces them (class filter honoured); RBAC denials and the SSO
/// auto-provisioning are audited too.
#[tokio::test]
async fn failed_logins_write_audit_events_with_actor_and_action() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "AUDIT");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (status, _, json) = create_user(app.clone(), &root, "audited", "viewer").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    let peer = "203.0.113.250";
    let (status, _, _) = local_login(app.clone(), peer, "audited", "wrong-password", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    // Unknown usernames are audited the same way (no user-enumeration oracle).
    let (status, _, _) = local_login(app.clone(), peer, "ghost", "whatever", None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Direct store inspection: actor + action + source_ip present.
    let store = fixture.store();
    let failures = store
        .list_audit_events("auth.failed", 20)
        .expect("audit events");
    assert_eq!(failures.len(), 2, "one event per failed login: {failures:?}");
    let actors: Vec<_> = failures.iter().filter_map(|event| event.actor.as_deref()).collect();
    assert!(actors.contains(&"audited"), "actor recorded: {actors:?}");
    assert!(actors.contains(&"ghost"), "unknown-user attempt audited: {actors:?}");
    assert!(
        failures
            .iter()
            .all(|event| event.action.as_deref() == Some("auth.failed"))
    );
    assert!(
        failures
            .iter()
            .all(|event| event.source_ip.as_deref() == Some(peer))
    );
    assert!(
        failures
            .iter()
            .all(|event| event.method.as_deref() == Some("local"))
    );

    // The admin-only audit view exposes the same events; a viewer is denied.
    let (app, viewer_cookie) = sso_login(app.clone(), &key, "audit-viewer@example.com").await;
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/audit")
            .header(header::COOKIE, &viewer_cookie)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::FORBIDDEN, "audit view is admin-only");

    let (status, _, json) = send(
        app.clone(),
        Request::get("/admin/auth/audit?class=auth.&limit=50")
            .header(header::AUTHORIZATION, &root)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let events = json["events"].as_array().expect("events");
    assert!(
        events
            .iter()
            .filter(|event| event["action"] == "auth.failed")
            .count()
            >= 2,
        "audit view lists failed logins: {events:?}"
    );
    assert!(
        events
            .iter()
            .any(|event| event["actor"] == "audited" && event["source_ip"] == peer)
    );

    // A successful SSO login leaves its own trace (user created once).
    let created = store
        .list_audit_events("user.created", 20)
        .unwrap()
        .into_iter()
        .filter(|event| event.actor.as_deref() == Some("audit-viewer@example.com"))
        .count();
    assert_eq!(created, 1, "auto-provisioning is audited exactly once");

    // RBAC denials are audited too (task 7 criterion 8).
    let denials = store
        .list_audit_events("auth.denied", 20)
        .unwrap()
        .into_iter()
        .filter(|event| event.actor.as_deref() == Some("audit-viewer@example.com"))
        .count();
    assert!(denials >= 1, "the viewer's audit-view denial must be recorded");
}

// ---------------------------------------------------------------------------
// Scenario group 15: legacy-mode preservation
// ---------------------------------------------------------------------------

/// **15a.** Loopback-open: with no auth configured and a loopback bind,
/// admin routes require nothing and the auth routes never interfere -
/// `/admin/auth/login` serves the local login page (not a redirect), and
/// the callback is a 404 (SSO not enabled), never a CSRF rejection.
#[tokio::test]
async fn legacy_loopback_open_mode_is_unchanged() {
    let mut config = common::budget_test_config(None, None);
    common::isolate_databases(&mut config);
    assert_eq!(config.server.host, "127.0.0.1");
    let app = legacy_app(config).await;

    // Admin reads and mutations need no credentials (CSRF still applies).
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/config").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/circuit-breaker/reset")
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "open mode keeps mutations open: {json}");

    // SSO disabled -> /auth/login serves the local login page, not a redirect.
    let resp = send_raw(app.clone(), Request::get("/admin/auth/login").body(Body::empty()).unwrap()).await;
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(resp.headers().get(header::LOCATION).is_none());
    let body = to_bytes(resp.into_body(), 64 * 1024).await.unwrap();
    assert!(String::from_utf8_lossy(&body).contains("OBEY Admin Login"));

    // The callback is a 404 (SSO not enabled) and never a CSRF rejection
    // (asserted on the decoded body, not a JSON field).
    let (status, body) = send_text(
        app.clone(),
        Request::get("/admin/auth/callback?code=x&state=y").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    assert!(!body.contains("csrf_rejection"), "{body}");
}

/// **15b.** Warned-legacy: a non-loopback bind with no `admin.auth`
/// section keeps the legacy open behaviour (and only warns).
#[tokio::test]
async fn legacy_warned_legacy_mode_is_unchanged() {
    let mut config = common::budget_test_config(None, None);
    common::isolate_databases(&mut config);
    config.server.host = "192.168.1.110".to_string();
    // No admin.auth section: auth_section_present stays false.
    assert!(!config.admin.auth.enabled);
    let app = legacy_app(config).await;

    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/config").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "warned-legacy stays open");

    // The security-status view reports the legacy posture.
    let (status, _, json) = send(
        app,
        Request::get("/admin/security-status").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");
    let mode = json["security_mode"]
        .as_str()
        .or_else(|| json["mode"].as_str())
        .unwrap_or_default();
    assert!(
        mode.contains("legacy") || mode.contains("open"),
        "legacy posture reported: {mode} / {json}"
    );
}

/// **15c.** Basic-auth only (SSO disabled entirely): the pre-SSO behaviour
/// is preserved - valid Basic credentials admit, wrong ones 401 with
/// `WWW-Authenticate`, the Basic failure throttle trips to 429, and no
/// session/role machinery engages (no user rows, no admin-auth
/// sessions, no break-glass rows).
#[tokio::test]
async fn legacy_basic_auth_only_mode_is_unchanged() {
    let user_env = "ADMIN_SSO_IT_LEGACY_USER";
    let pass_env = "ADMIN_SSO_IT_LEGACY_PASS";
    let _user = EnvVarGuard::new(user_env, "legacy-admin");
    let _pass = EnvVarGuard::new(pass_env, "legacy-secret");
    let mut config = common::budget_test_config(None, None);
    common::isolate_databases(&mut config);
    let dir = PathBuf::from(
        std::path::Path::new(&config.logging.database_path)
            .parent()
            .unwrap()
            .to_path_buf(),
    );
    let store_path = dir.join("admin-auth.db");
    config.admin.auth = AdminAuthConfig {
        enabled: true,
        username_env: Some(user_env.to_string()),
        password_env: Some(pass_env.to_string()),
        store_path: Some(store_path.to_string_lossy().into_owned()),
        ..Default::default()
    };
    assert!(!config.admin.auth.oidc.enabled, "SSO fully disabled");
    let app = legacy_app(config).await;

    // Valid Basic credentials: admitted on reads and CSRF-shaped mutations.
    let good = basic_auth("legacy-admin", "legacy-secret");
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/config")
            .header(header::AUTHORIZATION, &good)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, json) = send(
        app.clone(),
        Request::post("/admin/circuit-breaker/reset")
            .header(header::AUTHORIZATION, &good)
            .header(CSRF, CSRF_VALUE)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from("{}"))
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{json}");

    // Wrong credentials: 401 with WWW-Authenticate (the classic envelope).
    let peer = "203.0.113.251";
    let wrong = basic_auth("legacy-admin", "nope");
    let (status, headers, _) = send(
        app.clone(),
        Request::get("/admin/config")
            .header("x-forwarded-for", peer)
            .header(header::AUTHORIZATION, &wrong)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert!(headers.get(header::WWW_AUTHENTICATE).is_some());

    // The classic Basic-auth throttle still trips to 429 with Retry-After.
    for _ in 0..4 {
        let (status, _, _) = send(
            app.clone(),
            Request::get("/admin/config")
                .header("x-forwarded-for", peer)
                .header(header::AUTHORIZATION, &wrong)
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
    let (status, headers, json) = send(
        app.clone(),
        Request::get("/admin/config")
            .header("x-forwarded-for", peer)
            .header(header::AUTHORIZATION, &wrong)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");
    assert_eq!(json["error"]["type"], "authentication_throttled");
    assert!(headers.get(header::RETRY_AFTER).is_some());

    // No session machinery engaged: the admin-auth store has no users and
    // no sessions even after a successful Basic request.
    let store = AdminAuthStore::open(&store_path).expect("open store");
    assert!(store.list_users().unwrap().is_empty(), "no users in Basic-only mode");
    let (status, _, _) = send(
        app.clone(),
        Request::get("/admin/auth/users")
            .header(header::AUTHORIZATION, &good)
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    // The route exists but is not session-backed in Basic-only mode: the
    // classic middleware admits the request and the handler's identity
    // extractor rejects it (401) - never a pass-through, never a redirect.
    assert_eq!(status, StatusCode::UNAUTHORIZED);

// SSO disabled -> no break-glass row either.
assert!(
    store
        .get_user_by_username("break-glass:legacy-admin")
        .unwrap()
        .is_none()
);
}

/// **M7.** Admin session management: an admin can list another user's
/// sessions and revoke one of them; a non-admin is refused (403) and
/// cannot reach another user's sessions; self-service revocation is
/// unchanged.
#[tokio::test]
async fn admin_can_list_and_revoke_foreign_sessions() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "FOREIGN");
    let _secret = fixture.secret();
    let (_user_env, _pass_env, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;
    let store = fixture.store();

    // Seed: the admin actor and a viewer (SSO fixture has no local users).
    let (status, _, json) = create_user(app.clone(), &root, "sess-admin", "admin").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");
    let (status, _, json) = create_user(app.clone(), &root, "sess-viewer", "viewer").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    // The target: an SSO login plus a second session.
    let (_app, target_cookie) = sso_login(app.clone(), &key, "target@example.com").await;
    let (_app, target_cookie2) = sso_login(app.clone(), &key, "target@example.com").await;
    let target = store
        .get_user_by_username("target@example.com")
        .unwrap()
        .expect("target provisioned");
    let target_sessions = store.list_sessions_for_user(&target.id).unwrap();
    assert_eq!(target_sessions.len(), 2);

    // An admin session (local login; require_mfa is off in this fixture).
    let (status, headers, json) = local_login(
        app.clone(),
        "198.51.100.71",
        "sess-admin",
        "correct-horse-battery",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "admin login: {json}");
    let admin_cookie = session_cookie(&headers);

// Admin lists the target's sessions.
let (status, _, json) = send(
app.clone(),
Request::get("/admin/auth/users/target@example.com/sessions")
.header(header::COOKIE, &admin_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "admin list foreign sessions: {json}");
assert_eq!(json["username"], "target@example.com");
assert_eq!(json["sessions"].as_array().unwrap().len(), 2);

// Admin revokes the target's first session; that cookie stops working.
// Sessions are keyed by sha256(token), so hash the cookie to target it.
let victim_hash = {
    use sha2::Digest as _;
    // The cookie pair is `obey_admin_session=<token>`; sessions are
    // keyed by sha256 of the bare token.
    let token = target_cookie
        .split_once('=')
        .map(|(_, token)| token)
        .unwrap_or(&target_cookie);
    let digest = sha2::Sha256::digest(token.as_bytes());
    digest.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
};
assert!(
    target_sessions.iter().any(|s| s.token_hash == victim_hash),
    "hashed cookie must match a stored session"
);
let (status, _, json) = send(
app.clone(),
Request::delete(format!(
"/admin/auth/users/target@example.com/sessions/{victim_hash}"
))
.header(header::COOKIE, &admin_cookie)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "admin revoke foreign session: {json}");
let (status, _, _) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &target_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
// M8: a dead cookie on a browser-style GET redirects to login (no
// Accept header = navigation); the API shape is covered by the
// unauthenticated-POST assertions in the RBAC test.
assert_eq!(
    status,
    StatusCode::SEE_OTHER,
    "revoked foreign cookie is dead (redirect to login)"
);

// Self-service is unchanged: the target's SECOND session still works
// but cannot touch the admin's sessions.
let (status, _, _) = send(
app.clone(),
Request::get("/admin/auth/sessions")
.header(header::COOKIE, &target_cookie2)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(status, StatusCode::OK, "surviving target session still works");
let admin_row = store.get_user_by_username("sess-admin").unwrap().unwrap();
let admin_session = store.list_sessions_for_user(&admin_row.id).unwrap();
let (status, _, json) = send(
app.clone(),
Request::delete(format!(
"/admin/auth/users/sess-admin/sessions/{}",
admin_session[0].token_hash
))
.header(header::COOKIE, &target_cookie2)
.header(CSRF, CSRF_VALUE)
.body(Body::empty())
.unwrap(),
)
.await;
assert_eq!(
status,
StatusCode::FORBIDDEN,
"a non-admin must not revoke a foreign session: {json}"
);

// A viewer is refused on both shapes.
let (status, headers, json) = local_login(
app.clone(),
"198.51.100.72",
"sess-viewer",
"correct-horse-battery",
None,
)
.await;
assert_eq!(status, StatusCode::OK, "viewer login: {json}");
let viewer_cookie = session_cookie(&headers);
let (status, _, json) = send(
app.clone(),
Request::get("/admin/auth/users/target@example.com/sessions")
.header(header::COOKIE, &viewer_cookie)
.body(Body::empty())
.unwrap(),
)
.await;
    assert_eq!(
        status,
        StatusCode::FORBIDDEN,
        "viewer must not list foreign sessions: {json}"
    );
    assert_eq!(json["error"]["type"], "forbidden");
}

/// **M2 + M5.** A throttled peer leaves a persisted `auth.throttled`
/// audit event (not just a log line), and successful local + SSO logins
/// persist `auth.success` with the actor and source IP.
#[tokio::test]
async fn throttled_and_successful_logins_persist_audit_events() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "THROTTLE-AUDIT");
    let _secret = fixture.secret();
    let (_bg_user, _bg_pass, root) = fixture.enable_break_glass();
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let (status, _, json) = create_user(app.clone(), &root, "audited-admin", "admin").await;
    assert_eq!(status, StatusCode::CREATED, "{json}");

    // Trip the throttle with five failures from one peer.
    let peer = "203.0.113.244";
    for _ in 0..5 {
        let (status, _, _) = local_login(app.clone(), peer, "audited-admin", "nope", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }
    let (status, _, json) = local_login(app.clone(), peer, "audited-admin", "nope", None).await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS, "{json}");

    // M2: the 429 was audited.
    let store = fixture.store();
    let throttled = store
        .list_audit_events("auth.throttled", 10)
        .unwrap()
        .into_iter()
        .filter(|event| event.source_ip.as_deref() == Some(peer))
        .count();
    assert_eq!(throttled, 1, "exactly one auth.throttled event for the peer");

    // M5: a successful local login persists auth.success with actor + IP.
    let (status, _, json) = local_login(
        app.clone(),
        "198.51.100.81",
        "audited-admin",
        "correct-horse-battery",
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "login: {json}");
    let success = store
        .list_audit_events("auth.success", 20)
        .unwrap()
        .into_iter()
        .find(|event| {
            event.actor.as_deref() == Some("audited-admin")
                && event.source_ip.as_deref() == Some("198.51.100.81")
        })
        .expect("auth.success for the local login");
    assert_eq!(success.method.as_deref(), Some("local"));

    // M5: an SSO login persists auth.success too.
    let (_app, _cookie) = sso_login(app, &key, "sso-audit@example.com").await;
    let sso_success = store
        .list_audit_events("auth.success", 20)
        .unwrap()
        .into_iter()
        .find(|event| event.actor.as_deref() == Some("sso-audit@example.com"))
        .expect("auth.success for the SSO login");
    assert_eq!(sso_success.method.as_deref(), Some("sso"));
}

/// **M9.** An identity outside `allowed_domains` gets a 403 identity
/// page that names the domain restriction (without echoing the email).
#[tokio::test]
async fn domain_rejection_returns_403_naming_the_restriction() {
    let idp = MockServer::start().await;
    let mut fixture = Fixture::sso(&idp.uri(), "DOMAIN-403");
    let _secret = fixture.secret();
    fixture.config.admin.auth.oidc.allowed_domains = vec!["corp.example".to_string()];
    let app = fixture.app().await;
    let key = IdpKey::generate_arc();
    mount_idp(&idp, &key).await;

    let response = sso_callback_response(&app, &key, "outsider@evil.example").await;
    assert_eq!(
        response.status(),
        StatusCode::FORBIDDEN,
        "domain rejection is a 403, not a 400"
    );
    let body = String::from_utf8_lossy(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
        .into_owned();
    assert!(
        body.contains("domains allowed for single sign-on"),
        "the page names the restriction: {body}"
    );
    assert!(
        !body.contains("outsider@evil.example"),
        "the page must not echo the rejected identity: {body}"
    );
}

