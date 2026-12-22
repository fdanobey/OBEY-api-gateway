//! OIDC Authorization Code + PKCE client for admin single sign-on
//! (admin-sso-rbac-mfa, task 5; design.md §"OIDC login flow").
//!
//! This module is self-contained: it talks to the IdP with `reqwest`,
//! verifies ID tokens locally with `ring`, and never persists anything.
//! The client secret is read from the environment variable named by
//! [`crate::config::AdminOidcConfig::client_secret_env`] at exchange time
//! and is neither cached nor logged. Tokens, codes and secrets never reach
//! the tracing layer — instrumented calls skip every sensitive field.
//!
//! # Protocol steps
//!
//! 1. [`OidcClient::begin_login`] creates a pending flow: a PKCE
//! verifier/challenge pair plus a random `state` and `nonce`, stored in a
//! bounded in-memory map keyed by the SHA-256 of `state`. It returns the
//! authorization redirect URL (scopes fixed to `openid profile email`).
//! 2. [`OidcClient::callback`] consumes the pending flow single-use
//! (replayed `state` is rejected), exchanges the code at the token endpoint
//! (`client_secret_basic`, falling back to `client_secret_post`), then
//! verifies the ID token signature against the JWKS and validates the
//! `iss`, `aud`, `exp`, `iat`, `nonce` and `azp` claims.
//!
//! Discovery metadata (`{issuer}/.well-known/openid-configuration`) and the
//! JWKS are cached for 15 minutes to keep logins fast without going stale.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
use ring::digest::{digest, SHA256};
use ring::signature::{
    ECDSA_P256_SHA256_FIXED, RSA_PKCS1_2048_8192_SHA256, UnparsedPublicKey,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::AdminOidcConfig;
use crate::oauth::pkce::{generate_pkce, generate_state};

/// Fixed OIDC scopes requested on every login (design R3: fixed, not
/// configurable).
pub const OIDC_SCOPES: &str = "openid profile email";

/// Lifetime of cached discovery metadata and JWKS documents.
const METADATA_TTL: Duration = Duration::from_secs(15 * 60);

/// Lifetime of a pending login flow; the user must complete the redirect
/// within this window or the `state` is treated as expired.
const PENDING_FLOW_TTL: Duration = Duration::from_secs(10 * 60);

/// Upper bound on simultaneously pending flows; the oldest is evicted
/// beyond this to cap memory under a login-flood.
const PENDING_FLOW_CAP: usize = 1024;

/// Allowed clock skew for the `iat` claim (design: 60 s).
const IAT_SKEW_SECS: i64 = 60;

/// HTTP timeouts for the outbound OIDC legs (discovery, token exchange,
/// JWKS fetch). Bound each call so a hanging IdP cannot stall logins.
const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HTTP_TOTAL_TIMEOUT: Duration = Duration::from_secs(20);

/// Typed error naming the failed OIDC step. Variants never carry tokens,
/// codes or secrets — only endpoint-free descriptions and status codes.
#[derive(Debug, thiserror::Error)]
pub enum OidcError {
    #[error("OIDC is not enabled")]
    Disabled,
    #[error("OIDC misconfigured: {0}")]
    Config(String),
    #[error("pending login not found, expired or already used (state replay)")]
    StateReplay,
    #[error("authorization callback missing required parameter: {0}")]
    CallbackMissingParam(&'static str),
    #[error("authorization callback returned an error from the IdP")]
    CallbackError,
    #[error("discovery request to the issuer failed")]
    Discovery(#[source] reqwest::Error),
    #[error("discovery document could not be parsed")]
    DiscoveryParse(#[source] serde_json::Error),
    #[error("discovery document missing the {0} endpoint")]
    DiscoveryMissingEndpoint(&'static str),
    #[error("token exchange failed (HTTP {status})")]
    TokenExchange { status: u16 },
    #[error("token exchange request failed")]
    TokenExchangeNetwork(#[source] reqwest::Error),
    #[error("token exchange response could not be parsed")]
    TokenExchangeParse(#[source] serde_json::Error),
    #[error("token exchange response missing the id_token")]
    TokenExchangeMissingIdToken,
    #[error("token endpoint rejected the client credentials")]
    ClientAuthRejected,
    #[error("JWKS fetch failed")]
    JwksFetch(#[source] reqwest::Error),
    #[error("JWKS could not be parsed")]
    JwksParse(#[source] serde_json::Error),
    #[error("JWKS has no key matching the ID token header")]
    JwksKeyNotFound,
    #[error("JWKS key has a malformed {0} field")]
    JwksParseMalformedKey(&'static str),
    #[error("ID token is not a well-formed JWT")]
    MalformedToken,
    #[error("ID token signature verification failed")]
    SignatureVerification,
    #[error("ID token algorithm is not supported (RS256 and ES256 only)")]
    UnsupportedAlgorithm,
    #[error("ID token issuer does not match the configured issuer")]
    IssuerMismatch,
    #[error("ID token audience does not include the client ID")]
    AudienceMismatch,
    #[error("ID token authorized party does not match the client ID")]
    AuthorizedPartyMismatch,
    #[error("ID token is expired")]
    Expired,
    #[error("ID token issued-at claim is too far in the future")]
    IssuedInTheFuture,
    #[error("ID token nonce does not match the pending flow")]
    NonceMismatch,
    #[error("client secret environment variable is not set: {0}")]
    ClientSecretMissing(String),
}

/// Identity extracted from a verified ID token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OidcIdentity {
    /// `sub` claim: stable subject identifier at the IdP.
    pub sub: String,
    /// `email` claim, when present.
    pub email: Option<String>,
    /// `name` claim, when present.
    pub name: Option<String>,
}

/// A freshly started login: the URL to redirect the browser to and the
/// CSRF `state` that identifies the pending flow on callback.
#[derive(Debug, Clone)]
pub struct LoginAttempt {
    /// Authorization endpoint URL with PKCE challenge, state and nonce.
    pub authorization_url: String,
    /// Opaque CSRF token echoed back by the IdP; identifies the pending flow.
    pub state: String,
}

struct PendingFlow {
    code_verifier: String,
    nonce: String,
    created_at: Instant,
}

#[derive(Clone)]
struct CachedDocument<T> {
    document: Arc<T>,
    fetched_at: Instant,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
struct DiscoveryDocument {
    #[serde(default)]
    authorization_endpoint: Option<String>,
    #[serde(default)]
    token_endpoint: Option<String>,
    #[serde(default)]
    jwks_uri: Option<String>,
    /// IdPs that publish their supported client-authentication methods
    /// let us skip the probe on the token endpoint.
    #[serde(default, rename = "token_endpoint_auth_methods_supported")]
    token_endpoint_auth_methods_supported: Option<Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct JwksDocument {
    #[serde(default)]
    keys: Vec<Jwk>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Jwk {
    #[serde(default)]
    kty: String,
    #[serde(default)]
    kid: Option<String>,
    #[serde(default)]
    alg: Option<String>,
    #[serde(default)]
    crv: Option<String>,
    #[serde(default)]
    x: Option<String>,
    #[serde(default)]
    y: Option<String>,
    #[serde(default)]
    n: Option<String>,
    #[serde(default)]
    e: Option<String>,
}

#[derive(Debug, Deserialize)]
struct TokenResponse {
    #[serde(default)]
    id_token: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct TokenErrorResponse {
    #[serde(default)]
    error: Option<String>,
}

/// Bounded in-memory map of pending login flows keyed by the SHA-256 of
/// the `state` value (the raw state never sits in a map key).
#[derive(Default)]
struct PendingFlows {
    flows: Mutex<HashMap<[u8; 32], PendingFlow>>,
}

impl PendingFlows {
    fn hash_state(state: &str) -> [u8; 32] {
        let mut key = [0u8; 32];
        key.copy_from_slice(digest(&SHA256, state.as_bytes()).as_ref());
        key
    }

    fn insert(&self, state: &str, flow: PendingFlow) {
        let mut flows = self.flows.lock().expect("pending-flow map poisoned");
        flows.insert(Self::hash_state(state), flow);
        if flows.len() > PENDING_FLOW_CAP {
            if let Some(oldest_key) = flows
                .iter()
                .min_by_key(|(_, f)| f.created_at)
                .map(|(k, _)| *k)
            {
                flows.remove(&oldest_key);
            }
        }
    }

    /// Remove and return the flow for `state`. Expired entries are
    /// dropped, not returned: a single call consumes the entry either way,
    /// which is what makes state replay fail.
    fn take(&self, state: &str) -> Option<PendingFlow> {
        let key = Self::hash_state(state);
        let mut flows = self.flows.lock().expect("pending-flow map poisoned");
        let flow = flows.remove(&key)?;
        if flow.created_at.elapsed() > PENDING_FLOW_TTL {
            return None;
        }
        Some(flow)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.flows.lock().expect("pending-flow map poisoned").len()
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[cfg(test)]
    fn expire_all(&self) {
        let mut flows = self.flows.lock().expect("pending-flow map poisoned");
        let long_ago = Instant::now() - PENDING_FLOW_TTL - Duration::from_secs(1);
        for flow in flows.values_mut() {
            flow.created_at = long_ago;
        }
    }
}

/// Result of a successful callback: the verified identity plus the raw
/// ID token claims for downstream session provisioning.
#[derive(Debug, Clone)]
pub struct OidcLoginResult {
    pub identity: OidcIdentity,
    pub claims: serde_json::Value,
}

/// Client-authentication mode for the token endpoint (RFC 6749 §2.3.1).
enum TokenAuth<'a> {
    Basic { secret: &'a str },
    Post { secret: &'a str },
}

/// OIDC client bound to one issuer configuration. Cheap to clone: the
/// HTTP client, caches and pending-flow map are shared behind `Arc`.
#[derive(Clone)]
pub struct OidcClient {
    issuer: String,
    client_id: String,
    client_secret_env: String,
    authorization_endpoint: Option<String>,
    token_endpoint: Option<String>,
    jwks_endpoint: Option<String>,
    redirect_url: String,
    http: reqwest::Client,
    discovery: Arc<Mutex<Option<CachedDocument<DiscoveryDocument>>>>,
    jwks: Arc<Mutex<Option<CachedDocument<JwksDocument>>>>,
    pending: Arc<PendingFlows>,
    /// Test-only seam: fetch discovery from this URL instead of
    /// `{issuer}/.well-known/openid-configuration`. Always `None` outside
    /// of tests.
    discovery_url: Option<String>,
}

impl OidcClient {
    /// Build a client from the admin OIDC configuration.
    ///
    /// The secret is NOT read here: it is looked up from the environment
    /// variable named by `client_secret_env` at token-exchange time, so a
    /// missing variable surfaces as a login-time error rather than a
    /// startup failure, and the value never lives in this struct.
    pub fn from_config(
        config: &AdminOidcConfig,
        redirect_url: String,
    ) -> Result<Self, OidcError> {
        if !config.enabled {
            return Err(OidcError::Disabled);
        }
        let issuer = config.issuer.clone().ok_or_else(|| {
            OidcError::Config("issuer is required when OIDC is enabled".to_string())
        })?;
        let client_id = config.client_id.clone().ok_or_else(|| {
            OidcError::Config("client_id is required when OIDC is enabled".to_string())
        })?;
        let client_secret_env = config.client_secret_env.clone().ok_or_else(|| {
            OidcError::Config(
                "client_secret_env is required when OIDC is enabled".to_string(),
            )
        })?;
        if redirect_url.trim().is_empty() {
            return Err(OidcError::Config(
                "redirect URL must not be empty".to_string(),
            ));
        }
        let http = reqwest::Client::builder()
            .connect_timeout(HTTP_CONNECT_TIMEOUT)
            .timeout(HTTP_TOTAL_TIMEOUT)
            .build()
            .map_err(|e| OidcError::Config(format!("failed to build HTTP client: {e}")))?;
        Ok(Self {
            issuer: issuer.trim_end_matches('/').to_string(),
            client_id,
            client_secret_env,
            authorization_endpoint: config.authorization_endpoint.clone(),
            token_endpoint: config.token_endpoint.clone(),
            jwks_endpoint: config.jwks_endpoint.clone(),
            redirect_url,
            http,
            discovery: Arc::new(Mutex::new(None)),
            jwks: Arc::new(Mutex::new(None)),
            pending: Arc::new(PendingFlows::default()),
            discovery_url: None,
        })
    }

    /// Start an authorization-code + PKCE login.
    ///
    /// Stores the pending flow (verifier, nonce, creation time) under the
    /// SHA-256 of a fresh random `state` and returns the browser redirect.
    pub fn begin_login(&self) -> LoginAttempt {
        let pkce = generate_pkce();
        let state = generate_state();
        let nonce = generate_state();
        self.pending.insert(
            &state,
            PendingFlow {
                code_verifier: pkce.code_verifier,
                nonce: nonce.clone(),
                created_at: Instant::now(),
            },
        );
        LoginAttempt {
            authorization_url: self.authorization_url(&state, &pkce.code_challenge, &nonce),
            state,
        }
    }

    fn authorization_url(&self, state: &str, code_challenge: &str, nonce: &str) -> String {
        let endpoint = self
            .authorization_endpoint
            .clone()
            .unwrap_or_else(|| format!("{}/authorize", self.issuer));
        let mut url = reqwest::Url::parse(&endpoint).unwrap_or_else(|_| {
            reqwest::Url::parse(&format!("{}/authorize", self.issuer))
                .expect("issuer must produce a parseable authorization URL")
        });
        url.query_pairs_mut()
            .append_pair("response_type", "code")
            .append_pair("client_id", &self.client_id)
            .append_pair("redirect_uri", &self.redirect_url)
            .append_pair("scope", OIDC_SCOPES)
            .append_pair("state", state)
            .append_pair("nonce", nonce)
            .append_pair("code_challenge", code_challenge)
            .append_pair("code_challenge_method", "S256");
        url.to_string()
    }

    /// Complete the login: validate `state`, exchange the code, verify the
    /// ID token and return the identity.
    ///
    /// The pending flow is consumed on the first call regardless of the
    /// outcome, so a `state` can never be replayed.
    pub async fn callback(
        &self,
        state: &str,
        code: Option<&str>,
        error: Option<&str>,
    ) -> Result<OidcLoginResult, OidcError> {
        if let Some(err) = error {
            if !err.is_empty() {
                return Err(OidcError::CallbackError);
            }
        }
        let code = code.ok_or(OidcError::CallbackMissingParam("code"))?;
        if code.is_empty() {
            return Err(OidcError::CallbackMissingParam("code"));
        }

        let flow = self
            .pending
            .take(state)
            .ok_or(OidcError::StateReplay)?;

        // Static endpoint overrides skip discovery entirely (YAML-only
        // escape hatch for IdPs without a discovery document).
        let discovery = if self.token_endpoint.is_some() && self.jwks_endpoint.is_some() {
            Arc::new(DiscoveryDocument::default())
        } else {
            self.discovery().await?
        };
        let token_endpoint = self
            .token_endpoint
            .clone()
            .or_else(|| discovery.token_endpoint.clone())
            .ok_or(OidcError::DiscoveryMissingEndpoint("token_endpoint"))?;
        let id_token = self.exchange_code(&token_endpoint, code, &flow).await?;
        let claims = self.verify_id_token(&id_token, &flow.nonce, &discovery).await?;
        let identity = identity_from_claims(&claims).ok_or(OidcError::MalformedToken)?;
        Ok(OidcLoginResult { identity, claims })
    }

    /// Client secret for the token exchange, read from the environment at
    /// the moment of use. The value is never stored on the client.
    fn client_secret(&self) -> Result<String, OidcError> {
        std::env::var(&self.client_secret_env)
            .ok()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| OidcError::ClientSecretMissing(self.client_secret_env.clone()))
    }

    /// Fetch (or reuse the cached) discovery document.
    async fn discovery(&self) -> Result<Arc<DiscoveryDocument>, OidcError> {
        if let Some(cached) = self.discovery.lock().expect("discovery cache poisoned").as_ref() {
            if cached.fetched_at.elapsed() < METADATA_TTL {
                return Ok(Arc::clone(&cached.document));
            }
        }
        let url = match self.discovery_url.as_deref() {
            Some(url) => url.to_string(),
            None => format!("{}/.well-known/openid-configuration", self.issuer),
        };
        let response = self
            .http
            .get(&url)
            .send()
            .await
            .map_err(OidcError::Discovery)?;
        let body = response
            .error_for_status()
            .map_err(OidcError::Discovery)?
            .text()
            .await
            .map_err(OidcError::Discovery)?;
        let document: DiscoveryDocument =
            serde_json::from_str(&body).map_err(OidcError::DiscoveryParse)?;
        let document = Arc::new(document);
        *self.discovery.lock().expect("discovery cache poisoned") = Some(CachedDocument {
            document: Arc::clone(&document),
            fetched_at: Instant::now(),
        });
        Ok(document)
    }

    /// Fetch (or reuse the cached) JWKS document.
    async fn jwks(&self, discovery: &DiscoveryDocument) -> Result<Arc<JwksDocument>, OidcError> {
        if let Some(cached) = self.jwks.lock().expect("jwks cache poisoned").as_ref() {
            if cached.fetched_at.elapsed() < METADATA_TTL {
                return Ok(Arc::clone(&cached.document));
            }
        }
        let url = self
            .jwks_endpoint
            .clone()
            .or_else(|| discovery.jwks_uri.clone())
            .ok_or(OidcError::DiscoveryMissingEndpoint("jwks_uri"))?;
        let response = self
            .http
            .get(&url)
            .send()
            .await
            .map_err(OidcError::JwksFetch)?;
        let body = response
            .error_for_status()
            .map_err(OidcError::JwksFetch)?
            .text()
            .await
            .map_err(OidcError::JwksFetch)?;
        let document: JwksDocument = serde_json::from_str(&body).map_err(OidcError::JwksParse)?;
        let document = Arc::new(document);
        *self.jwks.lock().expect("jwks cache poisoned") = Some(CachedDocument {
            document: Arc::clone(&document),
            fetched_at: Instant::now(),
        });
        Ok(document)
    }

    /// Exchange the authorization code for tokens.
    ///
    /// Tries `client_secret_basic` first (HTTP Basic auth header) and
    /// falls back to `client_secret_post` (secret in the form body) when
    /// the IdP rejects Basic with 400/401 — unless discovery advertised
    /// `token_endpoint_auth_methods_supported`, which is honored instead.
    async fn exchange_code(
        &self,
        token_endpoint: &str,
        code: &str,
        flow: &PendingFlow,
    ) -> Result<String, OidcError> {
        let secret = self.client_secret()?;
        let methods = self
            .discovery
            .lock()
            .expect("discovery cache poisoned")
            .as_ref()
            .and_then(|c| c.document.token_endpoint_auth_methods_supported.clone());
        let (use_basic, use_post) = match methods {
            Some(list) if !list.is_empty() => (
                list.iter().any(|m| m == "client_secret_basic"),
                list.iter().any(|m| m == "client_secret_post"),
            ),
            _ => (true, true),
        };

        let mut last_err: Option<OidcError> = None;
        if use_basic {
            match self
                .token_request(token_endpoint, code, flow, TokenAuth::Basic { secret: &secret })
                .await
            {
                Ok(token) => return Ok(token),
                Err(OidcError::ClientAuthRejected) => last_err = Some(OidcError::ClientAuthRejected),
                Err(e) => return Err(e),
            }
        }
        if use_post {
            match self
                .token_request(token_endpoint, code, flow, TokenAuth::Post { secret: &secret })
                .await
            {
                Ok(token) => return Ok(token),
                Err(OidcError::ClientAuthRejected) => last_err = Some(OidcError::ClientAuthRejected),
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or(OidcError::ClientAuthRejected))
    }

    async fn token_request(
        &self,
        token_endpoint: &str,
        code: &str,
        flow: &PendingFlow,
        auth: TokenAuth<'_>,
    ) -> Result<String, OidcError> {
        let mut params: Vec<(&str, &str)> = vec![
            ("grant_type", "authorization_code"),
            ("client_id", &self.client_id),
            ("code", code),
            ("redirect_uri", &self.redirect_url),
            ("code_verifier", &flow.code_verifier),
        ];
        let mut request = self.http.post(token_endpoint);
        match auth {
            TokenAuth::Basic { secret } => {
                request = request.basic_auth(self.client_id.clone(), Some(secret));
            }
            TokenAuth::Post { secret } => {
                params.push(("client_secret", secret));
            }
        }
        let response = request
            .form(&params)
            .send()
            .await
            .map_err(OidcError::TokenExchangeNetwork)?;
        let status = response.status();
        let body = response.text().await.map_err(OidcError::TokenExchangeNetwork)?;
        if !status.is_success() {
            let err_body: TokenErrorResponse = serde_json::from_str(&body).unwrap_or_default();
            let is_auth_rejection = matches!(status.as_u16(), 400 | 401)
                && matches!(
                    err_body.error.as_deref(),
                    Some("invalid_client") | Some("unauthorized_client") | None
                );
            if is_auth_rejection {
                return Err(OidcError::ClientAuthRejected);
            }
            return Err(OidcError::TokenExchange {
                status: status.as_u16(),
            });
        }
        let token: TokenResponse =
            serde_json::from_str(&body).map_err(OidcError::TokenExchangeParse)?;
        token
            .id_token
            .ok_or(OidcError::TokenExchangeMissingIdToken)
    }

    /// Verify the ID token: split, resolve the signing key from the JWKS,
    /// check the signature with `ring`, then validate claims.
    async fn verify_id_token(
        &self,
        id_token: &str,
        expected_nonce: &str,
        discovery: &DiscoveryDocument,
    ) -> Result<Value, OidcError> {
        let (header, payload, signature) = split_jwt(id_token)?;
        let header: Value =
            serde_json::from_str(&header).map_err(|_| OidcError::MalformedToken)?;
        let alg = header
            .get("alg")
            .and_then(Value::as_str)
            .ok_or(OidcError::MalformedToken)?;
        if alg != "RS256" && alg != "ES256" {
            return Err(OidcError::UnsupportedAlgorithm);
        }
        let kid = header.get("kid").and_then(Value::as_str);

        let jwks = self.jwks(discovery).await?;
        let key = jwks
            .keys
            .iter()
            .find(|k| {
                kid
                    .map(|id| k.kid.as_deref() == Some(id))
                    .unwrap_or(true)
            })
            .ok_or(OidcError::JwksKeyNotFound)?;

        let signing_input = id_token
            .rsplit_once('.')
            .map(|(input, _)| input)
            .ok_or(OidcError::MalformedToken)?;
        verify_signature(alg, key, signing_input.as_bytes(), &signature)?;

        let claims: Value =
            serde_json::from_str(&payload).map_err(|_| OidcError::MalformedToken)?;
        validate_claims(&claims, &self.issuer, &self.client_id, expected_nonce)?;
        Ok(claims)
    }

    /// Number of pending flows (test/diagnostic helper).
    #[cfg(test)]
    fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Age out every pending flow (test helper for TTL eviction).
    #[cfg(test)]
    fn expire_pending_flows(&self) {
        self.pending.expire_all();
    }

    /// Point discovery at a mock server (test seam).
    #[cfg(test)]
    fn set_discovery_url(&mut self, url: String) {
        self.discovery_url = Some(url);
    }
}

fn split_jwt(token: &str) -> Result<(String, String, Vec<u8>), OidcError> {
    let mut parts = token.split('.');
    let header = parts.next().ok_or(OidcError::MalformedToken)?;
    let payload = parts.next().ok_or(OidcError::MalformedToken)?;
    let signature = parts.next().ok_or(OidcError::MalformedToken)?;
    if parts.next().is_some() {
        return Err(OidcError::MalformedToken);
    }
    let signature = URL_SAFE_NO_PAD
        .decode(signature)
        .map_err(|_| OidcError::MalformedToken)?;
    let header = URL_SAFE_NO_PAD
        .decode(header)
        .map_err(|_| OidcError::MalformedToken)?;
    let payload = URL_SAFE_NO_PAD
        .decode(payload)
        .map_err(|_| OidcError::MalformedToken)?;
    let header = String::from_utf8(header).map_err(|_| OidcError::MalformedToken)?;
    let payload = String::from_utf8(payload).map_err(|_| OidcError::MalformedToken)?;
    Ok((header, payload, signature))
}

fn verify_signature(
    alg: &str,
    key: &Jwk,
    signing_input: &[u8],
    signature: &[u8],
) -> Result<(), OidcError> {
    match alg {
        "RS256" => {
            if key.kty != "RSA" {
                return Err(OidcError::SignatureVerification);
            }
            let n = decode_b64u_attr(key.n.as_deref(), "n")?;
            let e = decode_b64u_attr(key.e.as_deref(), "e")?;
            let components = ring::signature::RsaPublicKeyComponents { n: &n, e: &e };
            components
                .verify(
                    &RSA_PKCS1_2048_8192_SHA256,
                    signing_input,
                    signature,
                )
                .map_err(|_| OidcError::SignatureVerification)
        }
        "ES256" => {
            if key.kty != "EC" || key.crv.as_deref() != Some("P-256") {
                return Err(OidcError::SignatureVerification);
            }
            let x = decode_b64u_attr(key.x.as_deref(), "x")?;
            let y = decode_b64u_attr(key.y.as_deref(), "y")?;
            if x.len() != 32 || y.len() != 32 {
                return Err(OidcError::SignatureVerification);
            }
            let mut public_key = Vec::with_capacity(65);
            public_key.push(0x04);
            public_key.extend_from_slice(&x);
            public_key.extend_from_slice(&y);
            UnparsedPublicKey::new(&ECDSA_P256_SHA256_FIXED, public_key)
                .verify(signing_input, signature)
                .map_err(|_| OidcError::SignatureVerification)
        }
        _ => Err(OidcError::UnsupportedAlgorithm),
    }
}

fn decode_b64u_attr(value: Option<&str>, name: &'static str) -> Result<Vec<u8>, OidcError> {
    let value = value.ok_or(OidcError::JwksKeyNotFound)?;
    URL_SAFE_NO_PAD
        .decode(value)
        .map_err(|_| OidcError::JwksParseMalformedKey(name))
}

fn identity_from_claims(claims: &Value) -> Option<OidcIdentity> {
    let sub = claims.get("sub")?.as_str()?.to_string();
    Some(OidcIdentity {
        sub,
        email: claims.get("email").and_then(Value::as_str).map(str::to_string),
        name: claims.get("name").and_then(Value::as_str).map(str::to_string),
    })
}

/// Validate the registered ID-token claims (OIDC Core §3.1.3.7).
fn validate_claims(
    claims: &Value,
    expected_issuer: &str,
    expected_audience: &str,
    expected_nonce: &str,
) -> Result<(), OidcError> {
    let iss = claims
        .get("iss")
        .and_then(Value::as_str)
        .ok_or(OidcError::IssuerMismatch)?;
    if iss != expected_issuer {
        return Err(OidcError::IssuerMismatch);
    }

    let aud = claims.get("aud").ok_or(OidcError::AudienceMismatch)?;
    let audiences: Vec<&str> = match aud {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => items
            .iter()
            .filter_map(Value::as_str)
            .collect(),
        _ => return Err(OidcError::AudienceMismatch),
    };
    if !audiences.iter().any(|a| *a == expected_audience) {
        return Err(OidcError::AudienceMismatch);
    }
    if audiences.len() > 1 {
        let azp = claims
            .get("azp")
            .and_then(Value::as_str)
            .ok_or(OidcError::AuthorizedPartyMismatch)?;
        if azp != expected_audience {
            return Err(OidcError::AuthorizedPartyMismatch);
        }
    }

    let exp = claims
        .get("exp")
        .and_then(Value::as_i64)
        .ok_or(OidcError::Expired)?;
    let now = chrono::Utc::now().timestamp();
    if exp <= now {
        return Err(OidcError::Expired);
    }

    let iat = claims
        .get("iat")
        .and_then(Value::as_i64)
        .ok_or(OidcError::IssuedInTheFuture)?;
    if iat > now + IAT_SKEW_SECS {
        return Err(OidcError::IssuedInTheFuture);
    }

    let nonce = claims
        .get("nonce")
        .and_then(Value::as_str)
        .ok_or(OidcError::NonceMismatch)?;
    if nonce != expected_nonce {
        return Err(OidcError::NonceMismatch);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method as wm_method, path as wm_path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    const ISSUER_PATH: &str = "https://idp.test";

    // Deterministic ES256 test key (private scalar 0x1234...), matching the
    // pre-signed JWT vectors below. Public point exported uncompressed.
    const EC_KID: &str = "3036979a";
    const EC_POINT_B64U: &str = "BEccPnWMSQQoW7p-UxGO0PUkresHV9Jb0vjnsNdt-nFM3VIPesqKi5F6zDf1HejwybvjrYWDgucC3CWhLQn3qFg";
    const EC_X_B64U: &str = "Rxw-dYxJBChbun5TEY7Q9SSt6wdX0lvS-Oew1236cUw";
    const EC_Y_B64U: &str = "3VIPesqKi5F6zDf1HejwybvjrYWDgucC3CWhLQn3qFg";

    // RS256 test key components for the signed RSA vector below.
    const RSA_N_B64U: &str = "qsF14sf5WZqE79ej0-stOuKm9kcqpwX6EEU8X1lO7UmwfbL-p1H1xuzVnPg3zM4sPpLwXq2Mm34tr2r8RDiWo8qpMyNnW-xEVqQxSjWhX-hfh8rwpKi065BpnuOuaeRAndrBS5awmsbZF4NrKrjDfwgtMMsVOR3fBzQqDXnqsgfyQrEs5wbdO7NYii7_d6ysgn_R328aAejZ-Ff8QQ54fxLH-Hxrmk2f_pjS55tdPMDZ5YlO75znDwOecgb_LBMNC-V0fTTGjUpQtRLyOGrqxpNuwCNgT-UWePNBIiCOR7qlLN6c-4j7GyPSJ0yhSZh7EQviDRjqTTzfRdQJ-CWJoQ";
    const RSA_E_B64U: &str = "AQAB";
    const RSA_KID: &str = "183ace53";

    // Pre-signed ES256 JWT vectors (kid = EC_KID).
    const ES_TOKEN_VALID: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1IiwiZXhwIjo5OTk5OTk5OTk5LCJpYXQiOjE3MDAwMDAwMDAsIm5vbmNlIjoibiIsImVtYWlsIjoiYUBiLmNvIiwibmFtZSI6IkEgQiJ9.U9IhjPTp4SfV0KDSsTsVJIoMmASOgS4ImPvBvcKDQhiUNmLxxoVd74WY56F4c6lkwAsn7JbWqft9ciDPeZrSXw";
    const ES_TOKEN_WRONG_ISS: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2V2aWwudGVzdCIsImF1ZCI6ImNsaWVudC0xIiwic3ViIjoidSIsImV4cCI6OTk5OTk5OTk5OSwiaWF0IjoxNzAwMDAwMDAwLCJub25jZSI6Im4ifQ.L0Rh2gSQlQRJrUQV3EzQpmH-rsucA3ODvbuyLEdRmCaWpkr7NzRU3NNGrKQWTxpmkm89X4A6MsqpRGrMaBOQkQ";
    const ES_TOKEN_WRONG_AUD: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTIiLCJzdWIiOiJ1IiwiZXhwIjo5OTk5OTk5OTk5LCJpYXQiOjE3MDAwMDAwMDAsIm5vbmNlIjoibiJ9.W-ANv2MP4j8oJU86nz0bCUMdvN0YMDGDoo-R17oDKFPoYo75DSPLHVHjVv7lwv2hQxVWqwSuMtwBHc98qMJNAQ";
    const ES_TOKEN_WRONG_NONCE: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1IiwiZXhwIjo5OTk5OTk5OTk5LCJpYXQiOjE3MDAwMDAwMDAsIm5vbmNlIjoiZXZpbCJ9.FZ0mlrpsQrvqbtfEFrqMce28gnY62UVuX5DWs-quAZPa30eEsavfx291ArH2VY32BehyGGq57tGmDBD_StSZ_w";
    const ES_TOKEN_EXPIRED: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1IiwiZXhwIjoxMDAwMDAwMDAwLCJpYXQiOjk5OTk5OTk5OSwibm9uY2UiOiJuIn0.KiwgBamgx2gnR0MOUyi6dCJQwUk1CzgHUj2NI16Vmhi5U6Ue3D3Kc7bHjKmTTjCpEgIze7CVQr297VPvVeKBvQ";
    const ES_TOKEN_MISSING_NONCE: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1IiwiZXhwIjo5OTk5OTk5OTk5LCJpYXQiOjE3MDAwMDAwMDB9.DQs0QdB3G8tdylHYaEBFpOcrDRCQE4lfOJ6kUASICxXvgZQOOpiiS1dzK3VBik4Xhx25jxvE2QYpkWC-IjWMOw";
    const ES_TOKEN_FUTURE_IAT: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1IiwiZXhwIjo5OTk5OTk5OTk5LCJpYXQiOjQxMDI0NDQ4MDAsIm5vbmNlIjoibiJ9.IC67X8i9Y5EhNU7r2h3PlDubHmGObGoz1eSLRYo52EFxKrPRbNF5rwpUFPTVo-XkhapE-gPyCHmbtyw03cIoJw";
    const ES_TOKEN_AUD_ARRAY: &str = "eyJhbGciOiJFUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjMwMzY5NzlhIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjpbImNsaWVudC0xIiwib3RoZXItYXVkIl0sInN1YiI6InVzZXItMiIsImV4cCI6OTk5OTk5OTk5OSwiaWF0IjoxNzAwMDAwMDAwLCJub25jZSI6Im4tNDU2IiwiYXpwIjoiY2xpZW50LTEiLCJlbWFpbCI6ImNAZC5jbyJ9.fJEm40Z3weVfK5hgJjf5yUQOabXUR0e0TCUCAyCHv9FrrRbApzM3W19BIMF7NC8kTBixxxjz_dD8qryD9oyrpA";

// Pre-signed RS256 JWT vector (kid = RSA_KID).
const RS_TOKEN_VALID: &str = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6IjE4M2FjZTUzIn0.eyJpc3MiOiJodHRwczovL2lkcC50ZXN0IiwiYXVkIjoiY2xpZW50LTEiLCJzdWIiOiJ1c2VyLTEiLCJleHAiOjk5OTk5OTk5OTksImlhdCI6MTcwMDAwMDAwMCwibm9uY2UiOiJuLTEyMyIsImVtYWlsIjoiYUBiLmNvIn0.bnRMK4T0ThX0h6Sl9Uec83oSSDWIIkQAjOGHMnHDXEiFM5jKRmLdQkwm1x-Q5yrHf1eBQFhJSZTMwPPYBAJ3aBrC0gq9x0sxoKWd1OJao43OInUz_nvZ3ibemSVf86sCkjKFQB38SRbU15uS_mUhR-DS8rsBaWskeQX3c0OncCbsIeFp2lX87B6n_WZTnULfBXnREQDKwWexNzL05Zi3J_l5dSLoqdicRIy0e8UxNRAA9BMlKybWEKgD7mH6Ov_jrjLjHmpJp9ZbIit7HH3VXNZ7GomZYAJCwAViay4awqhIEyAnSgB3OEhCGu9IylDC82kBMjryuwYzNUUhrUmNpA";

/// Per-test client-secret environment variable with restore-on-drop.
///
/// Each guard uses a UNIQUE variable name, so parallel tests never race
/// a shared `set_var`, and the prior value (or absence) is restored on
/// every exit path — no `unsafe set_var` without a guard.
struct SecretEnvGuard {
 key: String,
 prior: Option<String>,
}

impl SecretEnvGuard {
 fn new(suffix: &str) -> Self {
 let key = format!("OIDC_TEST_SECRET_{suffix}");
 let prior = std::env::var(&key).ok();
 unsafe { std::env::set_var(&key, "test-secret") };
 Self { key, prior }
 }

 fn key(&self) -> &str {
 &self.key
 }
}

impl Drop for SecretEnvGuard {
 fn drop(&mut self) {
 unsafe {
 match self.prior.take() {
 Some(value) => std::env::set_var(&self.key, value),
 None => std::env::remove_var(&self.key),
 }
 }
 }
}

fn test_config(issuer: &str, secret_env: &str) -> AdminOidcConfig {
 AdminOidcConfig {
 enabled: true,
 issuer: Some(issuer.to_string()),
 client_id: Some("client-1".to_string()),
 client_secret_env: Some(secret_env.to_string()),
 authorization_endpoint: None,
 token_endpoint: None,
 jwks_endpoint: None,
 allowed_domains: Vec::new(),
 allow_basic_fallback: false,
 }
}

/// Config whose issuer matches the pre-signed vectors
/// (`https://idp.test`) but whose endpoints point at the mock server.
fn vector_config(server_uri: &str, secret_env: &str) -> AdminOidcConfig {
 let mut cfg = test_config(ISSUER_PATH, secret_env);
 cfg.token_endpoint = Some(format!("{server_uri}/token"));
 cfg.jwks_endpoint = Some(format!("{server_uri}/jwks"));
 cfg
}

fn es_jwks_json() -> serde_json::Value {
    serde_json::json!({
        "keys": [{
            "kty": "EC",
            "kid": EC_KID,
            "alg": "ES256",
            "crv": "P-256",
            "x": EC_X_B64U,
            "y": EC_Y_B64U
        }]
    })
}

/// JWKS shape serving the RSA key matching the pre-signed RS256 vector.
fn rs_jwks_json() -> serde_json::Value {
    serde_json::json!({
        "keys": [{
            "kty": "RSA",
            "kid": RSA_KID,
            "alg": "RS256",
            "n": RSA_N_B64U,
            "e": RSA_E_B64U
        }]
    })
}

async fn mount_idp(
        server: &MockServer,
        jwks: serde_json::Value,
        token_body: serde_json::Value,
        token_status: u16,
    ) {
        Mock::given(wm_method("GET"))
            .and(wm_path("/jwks"))
            .respond_with(ResponseTemplate::new(200).set_body_json(jwks))
            .mount(server)
            .await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/token"))
            .respond_with(ResponseTemplate::new(token_status).set_body_json(token_body))
            .mount(server)
            .await;
    }

    /// Mount a full IdP: discovery + JWKS + token endpoint, and pin the
    /// discovery hit count for cache assertions.
    async fn mount_discovery_idp(server: &MockServer, token_body: serde_json::Value, discovery_hits: u64) {
        Mock::given(wm_method("GET"))
            .and(wm_path("/.well-known/openid-configuration"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "issuer": ISSUER_PATH,
                "authorization_endpoint": format!("{}/authorize", ISSUER_PATH),
                "token_endpoint": format!("{}/token", server.uri()),
                "jwks_uri": format!("{}/jwks", server.uri()),
            })))
            .expect(discovery_hits)
            .mount(server)
            .await;
        Mock::given(wm_method("GET"))
            .and(wm_path("/jwks"))
            .respond_with(ResponseTemplate::new(200).set_body_json(es_jwks_json()))
            .mount(server)
            .await;
        Mock::given(wm_method("POST"))
            .and(wm_path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(token_body))
            .mount(server)
            .await;
    }

    fn parse_authorization_url(url: &str) -> Vec<(String, String)> {
        reqwest::Url::parse(url)
            .expect("authorization URL must parse")
            .query_pairs()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

#[test]
fn begin_login_builds_pkce_authorization_url() {
 let secret = SecretEnvGuard::new("begin_login");
 let client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/admin/auth/callback".to_string())
 .expect("client should build");
    assert!(client.pending.is_empty(), "fresh client must have no pending flows");
    let attempt = client.begin_login();
    assert!(!client.pending.is_empty(), "begin_login must register a pending flow");
        let pairs = parse_authorization_url(&attempt.authorization_url);
        let get = |k: &str| pairs.iter().find(|(key, _)| key == k).map(|(_, v)| v.clone());
        assert_eq!(get("response_type").as_deref(), Some("code"));
        assert_eq!(get("client_id").as_deref(), Some("client-1"));
        assert_eq!(get("scope").as_deref(), Some("openid profile email"));
        assert_eq!(get("code_challenge_method").as_deref(), Some("S256"));
        assert_eq!(get("state").as_deref(), Some(attempt.state.as_str()));
        let challenge = get("code_challenge").expect("code_challenge present");
        assert_eq!(challenge.len(), 43, "S256 challenge is 43 chars");
        assert!(get("nonce").is_some(), "nonce is sent");
        let redirect = get("redirect_uri").expect("redirect_uri present");
        assert_eq!(redirect, "https://gw.test/admin/auth/callback");
    }

#[tokio::test]
async fn callback_rejects_state_replay() {
 let secret = SecretEnvGuard::new("state_replay");
 let server = MockServer::start().await;
 mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_VALID }), 200).await;
        // The pre-signed vector carries nonce "n", so pin the pending flow's
        // nonce by inserting it directly.
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("known-state", PendingFlow {
            code_verifier: "v".to_string(),
            nonce: "n".to_string(),
            created_at: Instant::now(),
        });
        let first = client.callback("known-state", Some("code-1"), None).await;
        assert!(first.is_ok(), "first use must succeed: {:?}", first.err());
        let second = client.callback("known-state", Some("code-1"), None).await;
        assert!(matches!(second, Err(OidcError::StateReplay)), "replay must fail: {:?}", second.err());
    }

#[tokio::test]
async fn callback_rejects_forged_signature() {
 let secret = SecretEnvGuard::new("forged_signature");
 let server = MockServer::start().await;
        // Tamper the payload but keep the original signature: the signature
        // no longer matches the signing input, so verification must fail.
        let parts: Vec<&str> = ES_TOKEN_VALID.split('.').collect();
        let evil_payload = URL_SAFE_NO_PAD.encode(br#"{"iss":"https://idp.test","aud":"client-1","sub":"u","exp":9999999999,"iat":1700000000,"nonce":"n"}"#);
        let tampered = format!("{}.{}.{}", parts[0], evil_payload, parts[2]);
        mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": tampered }), 200).await;
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("state-1", PendingFlow {
            code_verifier: "v".to_string(),
            nonce: "n".to_string(),
            created_at: Instant::now(),
        });
 let result = client.callback("state-1", Some("code-1"), None).await;
 assert!(matches!(result, Err(OidcError::SignatureVerification)), "forged signature must fail: {:?}", result.err());
}

#[tokio::test]
async fn callback_accepts_valid_rs256_token() {
 let secret = SecretEnvGuard::new("valid_rs256");
 let server = MockServer::start().await;
 mount_idp(&server, rs_jwks_json(), serde_json::json!({ "id_token": RS_TOKEN_VALID }), 200).await;
 let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
 client.pending.insert("state-rs", PendingFlow {
 code_verifier: "v".to_string(),
 nonce: "n-123".to_string(),
 created_at: Instant::now(),
 });
 let result = client.callback("state-rs", Some("code-1"), None).await;
 let login = result.expect("valid RS256 token must verify");
 assert_eq!(login.identity.sub, "user-1");
 assert_eq!(login.claims.get("nonce").and_then(serde_json::Value::as_str), Some("n-123"));
 assert!(client.pending.is_empty(), "flow must be consumed by the callback");
}

#[tokio::test]
async fn callback_rejects_tampered_rs256_signature() {
 let secret = SecretEnvGuard::new("tampered_rs256");
 let server = MockServer::start().await;
 // Flip one character in the signature segment: RSA verification must fail.
 let mut sig: Vec<u8> = RS_TOKEN_VALID.rsplit_once('.').expect("token has a signature").1.as_bytes().to_vec();
 sig[0] = if sig[0] == b'A' { b'B' } else { b'A' };
 let tampered = format!(
 "{}.{}",
 RS_TOKEN_VALID.rsplit_once('.').expect("token has a signature").0,
 String::from_utf8(sig).expect("signature is ASCII")
 );
 assert_ne!(tampered, RS_TOKEN_VALID, "signature must actually change");
 mount_idp(&server, rs_jwks_json(), serde_json::json!({ "id_token": tampered }), 200).await;
 let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
 client.pending.insert("state-rs", PendingFlow {
 code_verifier: "v".to_string(),
 nonce: "n-123".to_string(),
 created_at: Instant::now(),
 });
 let result = client.callback("state-rs", Some("code-1"), None).await;
 assert!(matches!(result, Err(OidcError::SignatureVerification)), "tampered RS256 signature must fail: {:?}", result.err());
}

#[tokio::test]
async fn es256_jwks_point_matches_published_coordinates() {
 // The uncompressed EC point constant must agree with the x/y pair the
 // JWKS serves: 0x04 || x || y.
 let point = URL_SAFE_NO_PAD.decode(EC_POINT_B64U).expect("point decodes");
 let x = URL_SAFE_NO_PAD.decode(EC_X_B64U).expect("x decodes");
 let y = URL_SAFE_NO_PAD.decode(EC_Y_B64U).expect("y decodes");
 assert_eq!(point.len(), 65);
 assert_eq!(point[0], 0x04);
 assert_eq!(&point[1..33], &x[..], "point x must match EC_X_B64U");
 assert_eq!(&point[33..], &y[..], "point y must match EC_Y_B64U");
}

#[tokio::test]
async fn callback_rejects_wrong_issuer_audience_nonce_and_expiry() {
 let secret = SecretEnvGuard::new("wrong_claims");
 let cases: Vec<(&str, OidcError)> = vec![
            (ES_TOKEN_WRONG_ISS, OidcError::IssuerMismatch),
            (ES_TOKEN_WRONG_AUD, OidcError::AudienceMismatch),
            (ES_TOKEN_WRONG_NONCE, OidcError::NonceMismatch),
            (ES_TOKEN_EXPIRED, OidcError::Expired),
        ];
        for (token, expected) in cases {
            let server = MockServer::start().await;
            mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": token }), 200).await;
            let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
            client.pending.insert("state-x", PendingFlow {
                code_verifier: "v".to_string(),
                nonce: "n".to_string(),
                created_at: Instant::now(),
            });
            let result = client.callback("state-x", Some("code-1"), None).await;
            let err = result.expect_err("must fail");
            assert_eq!(std::mem::discriminant(&err), std::mem::discriminant(&expected), "token {token} produced {err:?}");
        }
    }

#[tokio::test]
async fn callback_accepts_aud_string_and_array() {
 let secret = SecretEnvGuard::new("aud_shapes");
 // aud as plain string.
        let server = MockServer::start().await;
        mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_VALID }), 200).await;
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
        let result = client.callback("s1", Some("code-1"), None).await;
        assert!(result.is_ok(), "aud string must pass: {:?}", result.err());

        // aud as array with matching azp.
        let server = MockServer::start().await;
        mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_AUD_ARRAY }), 200).await;
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("s2", PendingFlow { code_verifier: "v".into(), nonce: "n-456".into(), created_at: Instant::now() });
        let result = client.callback("s2", Some("code-1"), None).await;
        assert!(result.is_ok(), "aud array with azp must pass: {:?}", result.err());
    }

#[tokio::test]
async fn callback_rejects_missing_nonce_and_future_iat() {
 let secret = SecretEnvGuard::new("nonce_iat");
 let server = MockServer::start().await;
        mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_MISSING_NONCE }), 200).await;
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
        let result = client.callback("s1", Some("code-1"), None).await;
        assert!(matches!(result, Err(OidcError::NonceMismatch)), "{:?}", result.err());

        let server = MockServer::start().await;
        mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_FUTURE_IAT }), 200).await;
        let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
        client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
        let result = client.callback("s1", Some("code-1"), None).await;
        assert!(matches!(result, Err(OidcError::IssuedInTheFuture)), "{:?}", result.err());
    }

#[tokio::test]
async fn pending_flow_ttl_eviction() {
 let secret = SecretEnvGuard::new("ttl_eviction");
 let client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/cb".to_string()).unwrap();
 let attempt = client.begin_login();
 assert_eq!(client.pending_len(), 1);
 client.expire_pending_flows();
 // Expired flows are dropped by take() even though the map still
 // holds the entry; the callback must treat it as a replay/unknown
 // (no IdP is ever contacted: the flow is refused before discovery).
 let result = client.callback(&attempt.state, Some("code"), None).await;
 assert!(matches!(result, Err(OidcError::StateReplay)), "{:?}", result.err());
}

#[tokio::test]
async fn pending_flow_size_cap_evicts_oldest() {
 let secret = SecretEnvGuard::new("size_cap");
 let client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/cb".to_string()).unwrap();
        let first = client.begin_login();
        for _ in 0..PENDING_FLOW_CAP {
            let _ = client.begin_login();
        }
        assert!(client.pending_len() <= PENDING_FLOW_CAP, "map must stay bounded");
        // The oldest flow (first) was evicted; its state is now unknown.
        let result = client.callback(&first.state, Some("code"), None).await;
        assert!(matches!(result, Err(OidcError::StateReplay)), "{:?}", result.err());
    }

#[tokio::test]
async fn discovery_cached_across_logins() {
 let secret = SecretEnvGuard::new("discovery_cache");
 let server = MockServer::start().await;
    // Two logins within the cache TTL must fetch discovery exactly once
    // (pinned by the wiremock expectation below).
    mount_discovery_idp(&server, serde_json::json!({ "id_token": ES_TOKEN_VALID }), 1).await;
    // Endpoints come from DISCOVERY here: no static overrides. Discovery
    // itself is pointed at the mock server through the test seam so the
    // configured issuer keeps matching the pre-signed vector.
    let mut client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/cb".to_string()).unwrap();
    client.set_discovery_url(format!("{}/.well-known/openid-configuration", server.uri()));

    for state in ["s1", "s2"] {
        client.pending.insert(state, PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
        let result = client.callback(state, Some("code-1"), None).await;
        assert!(result.is_ok(), "login {state} must succeed: {:?}", result.err());
    }
    server.verify().await;
}

#[tokio::test]
async fn token_exchange_falls_back_to_post_on_basic_rejection() {
 let secret = SecretEnvGuard::new("post_fallback");
 let server = MockServer::start().await;
    mount_discovery_idp(&server, serde_json::json!({ "id_token": ES_TOKEN_VALID }), 1).await;
    // The first POST (client_secret_basic) is rejected with 401
    // invalid_client; the fallback POST (client_secret_post) succeeds.
    // wiremock matches newest-mounted first, so the 401 mock (mounted
    // last, up_to_n_times(1)) consumes the first request and the 200
    // mock serves the retry.
    Mock::given(wm_method("POST"))
            .and(wm_path("/token"))
            .respond_with(ResponseTemplate::new(401).set_body_json(serde_json::json!({ "error": "invalid_client" })))
            .up_to_n_times(1)
            .mount(&server)
            .await;

    let mut client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/cb".to_string()).unwrap();
    client.set_discovery_url(format!("{}/.well-known/openid-configuration", server.uri()));
    client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
    let result = client.callback("s1", Some("code-1"), None).await;
    assert!(result.is_ok(), "post fallback must succeed: {:?}", result.err());
    server.verify().await;
}

#[tokio::test]
async fn client_secret_missing_is_a_typed_error() {
 let server = MockServer::start().await;
 mount_idp(&server, es_jwks_json(), serde_json::json!({ "id_token": ES_TOKEN_VALID }), 200).await;
 // A unique, never-set env var name: no other test (parallel or not)
 // ever defines it, and nothing is written to the environment at all.
 let mut cfg = vector_config(&server.uri(), "OIDC_TEST_SECRET_NEVER_SET_7f3a");
 cfg.client_secret_env = Some("OIDC_TEST_SECRET_NEVER_SET_7f3a".to_string());
 let client = OidcClient::from_config(&cfg, "https://gw.test/cb".to_string()).unwrap();
 client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
 let result = client.callback("s1", Some("code-1"), None).await;
 assert!(matches!(result, Err(OidcError::ClientSecretMissing(_))), "{:?}", result.err());
}

#[tokio::test]
async fn from_config_requires_issuer_client_id_and_secret_env() {
 let secret = SecretEnvGuard::new("from_config");
 let mut cfg = test_config(ISSUER_PATH, secret.key());
 cfg.issuer = None;
 assert!(matches!(OidcClient::from_config(&cfg, "https://gw/cb".into()), Err(OidcError::Config(_))));
 let mut cfg = test_config(ISSUER_PATH, secret.key());
 cfg.client_id = None;
 assert!(matches!(OidcClient::from_config(&cfg, "https://gw/cb".into()), Err(OidcError::Config(_))));
 let mut cfg = test_config(ISSUER_PATH, secret.key());
 cfg.client_secret_env = None;
 assert!(matches!(OidcClient::from_config(&cfg, "https://gw/cb".into()), Err(OidcError::Config(_))));
 let mut cfg = test_config(ISSUER_PATH, secret.key());
 cfg.enabled = false;
 assert!(matches!(OidcClient::from_config(&cfg, "https://gw/cb".into()), Err(OidcError::Disabled)));
}

#[tokio::test]
async fn callback_rejects_idp_error_param() {
 let secret = SecretEnvGuard::new("idp_error_param");
 let client = OidcClient::from_config(&test_config(ISSUER_PATH, secret.key()), "https://gw.test/cb".to_string()).unwrap();
 let result = client.callback("unknown", None, Some("access_denied")).await;
 assert!(matches!(result, Err(OidcError::CallbackError)), "{:?}", result.err());
 let result = client.callback("unknown", None, None).await;
 assert!(matches!(result, Err(OidcError::CallbackMissingParam("code"))), "{:?}", result.err());
}

#[test]
fn validate_claims_rejects_azp_mismatch_on_multi_audience_tokens() {
 // Multi-audience tokens MUST carry an `azp` equal to our client id.
 let now = chrono::Utc::now().timestamp();
 let mut claims = serde_json::json!({
 "iss": ISSUER_PATH,
 "aud": ["client-1", "other-aud"],
 "azp": "other-aud",
 "sub": "u",
 "exp": now + 3600,
 "iat": now,
 "nonce": "n",
 });
 assert!(
 matches!(
 validate_claims(&claims, ISSUER_PATH, "client-1", "n"),
 Err(OidcError::AuthorizedPartyMismatch)
 ),
 "a foreign azp must be rejected"
 );
 // A missing azp on a multi-audience token is rejected the same way.
 claims.as_object_mut().expect("object").remove("azp");
 assert!(
 matches!(
 validate_claims(&claims, ISSUER_PATH, "client-1", "n"),
 Err(OidcError::AuthorizedPartyMismatch)
 ),
 "a missing azp must be rejected on multi-audience tokens"
 );
 // The matching azp passes.
 claims["azp"] = serde_json::json!("client-1");
 assert!(validate_claims(&claims, ISSUER_PATH, "client-1", "n").is_ok());
 // A single-audience token needs no azp.
 let single = serde_json::json!({
 "iss": ISSUER_PATH,
 "aud": "client-1",
 "sub": "u",
 "exp": now + 3600,
 "iat": now,
 "nonce": "n",
 });
 assert!(validate_claims(&single, ISSUER_PATH, "client-1", "n").is_ok());
}

#[tokio::test]
async fn callback_rejects_jwks_kid_mismatch() {
 let secret = SecretEnvGuard::new("kid_mismatch");
 let server = MockServer::start().await;
 // The JWKS serves a valid EC key under a DIFFERENT kid than the
 // token header announces: no key matches, so verification must fail
 // closed instead of trying the wrong key.
 let mut jwks = es_jwks_json();
 jwks["keys"][0]["kid"] = serde_json::json!("some-other-kid");
 mount_idp(&server, jwks, serde_json::json!({ "id_token": ES_TOKEN_VALID }), 200).await;
 let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
 client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
 let result = client.callback("s1", Some("code-1"), None).await;
 assert!(matches!(result, Err(OidcError::JwksKeyNotFound)), "kid mismatch must fail: {:?}", result.err());
}

#[tokio::test]
async fn callback_rejects_token_endpoint_non_401_failure() {
 let secret = SecretEnvGuard::new("token_500");
 let server = MockServer::start().await;
 // A 500 from the token endpoint is NOT a client-auth rejection: it
 // must surface as TokenExchange { status: 500 } without any
 // basic->post fallback probe.
 mount_idp(&server, es_jwks_json(), serde_json::json!({ "error": "server_error" }), 500).await;
 let client = OidcClient::from_config(&vector_config(&server.uri(), secret.key()), "https://gw.test/cb".to_string()).unwrap();
 client.pending.insert("s1", PendingFlow { code_verifier: "v".into(), nonce: "n".into(), created_at: Instant::now() });
 let result = client.callback("s1", Some("code-1"), None).await;
 assert!(
 matches!(result, Err(OidcError::TokenExchange { status: 500 })),
 "a 5xx token endpoint must surface TokenExchange, got {:?}",
 result.err()
 );
 // The failed exchange consumed the pending flow (single-use state).
 let replay = client.callback("s1", Some("code-1"), None).await;
 assert!(matches!(replay, Err(OidcError::StateReplay)), "{:?}", replay.err());
}
}

