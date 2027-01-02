//! Provider-neutral OAuth 2.0 device authorization grant wire client
//! (RFC 8628) for the free-tier provider family.
//!
//! Task 4 of the `oauth-free-tier-stacking` spec. Generalized from the
//! GitHub Copilot device flow (`oauth/github_copilot/device_flow.rs`):
//! every provider-specific input — endpoints, public client id, scope — is
//! injected through [`DeviceGrantEndpointSet`], and the terminal token
//! response is handed back as raw JSON ([`DeviceGrantOutcome`]) so
//! grant-shape parsing stays with the caller.
//!
//! # Wire behavior
//!
//! - [`request_device_code`] POSTs to the device authorization endpoint
//! in the provider's shape ([`DeviceGrantIssuanceStyle`]): the RFC 8628
//! form default (`client_id`, plus `scope` when non-empty) or
//! OrcaRouter's anonymous JSON body (`{ "app_name": … }`). Issuance is
//! capped at [`DEVICE_CODE_REQUEST_TIMEOUT`] so a hanging provider
//! cannot stall the admin login endpoint.
//! - [`poll_for_token`] polls the token endpoint at the grant's mandated
//! interval (RFC 8628 §3.5 default 5 s), adds 5 s after every
//! `slow_down`, keeps polling on `authorization_pending`, stops at the
//! grant's `expires_at` horizon, and returns promptly on cancellation.
//! A 2xx body counts as success when it carries any of
//! [`TOKEN_SUCCESS_FIELDS`] (`access_token`, `key`, or `api_key`).
//!
//! # Security invariants
//!
//! - `device_code` and the token payload are never logged: the
//!   `#[tracing::instrument]` annotations skip every secret-bearing
//!   argument, and both [`DeviceCodeGrant`] and [`DeviceGrantOutcome`]
//!   carry manual redacted `Debug` impls.
//! - Error bodies are scrubbed of bearer material and truncated (256
//!   bytes, UTF-8-boundary-safe) before they reach an
//!   [`OAuthError::DeviceGrantHttp`] variant.

use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use tokio::sync::watch;

use crate::oauth::error::{scrub_secrets, truncate_error_body, OAuthError};

/// `grant_type` for OAuth 2.0 device authorization grants (RFC 8628 §3.4).
const DEVICE_CODE_GRANT_TYPE: &str = "urn:ietf:params:oauth:grant-type:device_code";

/// Poll interval assumed when the device authorization response omits
/// `interval` (RFC 8628 §3.5 default is 5 seconds).
const DEFAULT_POLL_INTERVAL: Duration = Duration::from_secs(5);

/// Floor for a provider-supplied `interval`: a 0 (or sub-second)
/// interval would make the poll loop busy-spin the token endpoint.
/// RFC 8628 §3.5 lets the client "use a longer interval than the
/// one the server specifies"; the floor here is 1 second.
const MIN_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Device-code lifetime assumed when the device authorization
/// response omits `expires_in` (RFC 8628 §3.2 marks it REQUIRED, so
/// this only guards a non-conformant provider). Without a default an
/// omitted lifetime would resolve to `expires_at = now` and the
/// grant would expire before its first poll. 300 s is chosen as a
/// conservative, bounded lifetime (well under the typical 900 s and
/// long enough for a human to approve); it is documented here as a
/// deliberate implementation choice rather than an RFC-mandated
/// value.
const DEFAULT_DEVICE_CODE_LIFETIME: u64 = 300;

/// Poll-interval increment mandated by RFC 8628 §3.5 when the token
/// endpoint answers `slow_down`.
const SLOW_DOWN_INTERVAL_INCREMENT: Duration = Duration::from_secs(5);

/// Total-request timeout for device-code issuance: keeps the admin login
/// endpoint inside its 5 s budget even when the provider hangs.
const DEVICE_CODE_REQUEST_TIMEOUT: Duration = Duration::from_secs(5);

/// Total-request timeout for a single token poll: interval-bound upper
/// bound (default interval 5 s + slow_down increments) with headroom for a
/// slow response body, so a hung poll fails the round instead of stalling
/// cancellation-observed polling.
const POLL_REQUEST_TIMEOUT: Duration = Duration::from_secs(10);

/// Injectable per-provider endpoint set: the two device-grant endpoints
/// plus the public client id and scope. `client_id` is public by design
/// (RFC 8628 device grants target public clients), so a derived `Debug`
/// is safe here.
#[derive(Debug, Clone)]
pub struct DeviceGrantEndpointSet {
/// Device authorization endpoint (device code issuance).
pub device_code_url: String,
/// Token endpoint (device grant polling).
pub token_url: String,
/// Public OAuth client id presented to both endpoints. Empty for
/// anonymous device grants (OrcaRouter): omitted from the token poll.
pub client_id: String,
/// Scope requested at issuance; sent only when non-empty.
pub scope: String,
/// App name labeling the consent screen for anonymous JSON issuance
/// ([`DeviceGrantIssuanceStyle::JsonAppName`]); ignored otherwise.
pub app_name: String,
}

/// How the device authorization request is encoded on the wire.
///
/// RFC 8628 §3.1 mandates `application/x-www-form-urlencoded`, but
/// OrcaRouter's device authorization takes a JSON body instead (the
/// body is optional there; `app_name` labels the consent screen).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceGrantIssuanceStyle {
/// Form-encoded `client_id` (+ non-empty `scope`) — the RFC 8628
/// default used by standards-conformant providers (Kilo's UTS).
#[default]
Form,
/// JSON body `{ "app_name": <client_id> }` with no `client_id`/
/// `scope` fields — OrcaRouter's anonymous device authorization.
JsonAppName,
}

/// Field names (in priority order) whose presence in a 2xx token
/// response marks a successful device grant. Providers differ:
/// standards-conformant issuers return `access_token`; OrcaRouter
/// returns the minted key as `key`.
const TOKEN_SUCCESS_FIELDS: [&str; 3] = ["access_token", "key", "api_key"];

/// Device authorization grant returned by the provider (RFC 8628 §3.2).
///
/// `device_code` is secret-shaped (it can be exchanged for a token) and is
/// redacted by the manual `Debug` impl; `user_code` and the verification
/// URIs are the values the human user must see and are safe to surface.
#[derive(Clone, Deserialize)]
struct DeviceCodeGrantWire {
    /// Secret per-device code exchanged at the token endpoint. Never
    /// logged.
    device_code: String,
    /// Short code the user types at the verification URL.
    user_code: String,
    /// URL the user visits to approve the request.
    verification_uri: String,
    /// Prefilled verification URL (RFC 8628 §3.3.1); optional.
    #[serde(default)]
    verification_uri_complete: Option<String>,
    /// Lifetime of the device code in seconds.
    #[serde(default)]
    expires_in: Option<u64>,
    /// Mandated polling interval in seconds; defaults to 5 s per
    /// RFC 8628 §3.5 when omitted.
    #[serde(default)]
    interval: Option<u64>,
}

/// Parsed device authorization grant (RFC 8628 §3.2) with the expiry
/// horizon resolved to absolute unix seconds.
///
/// `device_code` is secret-shaped (it can be exchanged for a token) and is
/// redacted by the manual `Debug` impl; `user_code` and the verification
/// URIs are the values the human user must see and are safe to surface.
#[derive(Clone)]
pub struct DeviceCodeGrant {
    /// Secret per-device code exchanged at the token endpoint. Never
    /// logged.
    pub device_code: String,
    /// Short code the user types at the verification URL.
    pub user_code: String,
    /// URL the user visits to approve the request.
    pub verification_uri: String,
    /// Prefilled verification URL when the provider sent one.
    pub verification_uri_complete: Option<String>,
    /// Absolute expiry as unix seconds (`now + expires_in`).
    pub expires_at: u64,
    /// Mandated polling interval (default 5 s per RFC 8628 §3.5).
    pub interval: Duration,
}

impl fmt::Debug for DeviceCodeGrant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceCodeGrant")
            .field("device_code", &"<redacted>")
            .field("user_code", &self.user_code)
            .field("verification_uri", &self.verification_uri)
            .field("verification_uri_complete", &self.verification_uri_complete)
            .field("expires_at", &self.expires_at)
            .field("interval", &self.interval)
            .finish()
    }
}

/// Successful terminal token response from the device grant polling,
/// kept provider-neutral: the raw JSON payload of the token endpoint.
/// Grant-shape parsing (access/refresh token fields, id tokens, custom
/// claims) is the caller's job.
///
/// The payload may contain token material, so `Debug` is a manual
/// redacted impl that never renders the JSON body.
#[derive(Clone)]
pub struct DeviceGrantOutcome {
    /// Raw token-endpoint JSON payload. Never logged.
    pub token_payload: serde_json::Value,
}

impl fmt::Debug for DeviceGrantOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceGrantOutcome")
            .field("token_payload", &"<redacted>")
        .finish()
    }
}

/// Request a device code from the provider's device authorization
/// endpoint (RFC 8628 §3.1 / §3.2).
///
/// Posts `client_id` (and `scope` when non-empty) as a form body with
/// `Accept: application/json`; the whole request is capped at
/// [`DEVICE_CODE_REQUEST_TIMEOUT`].
///
/// # Errors
///
/// - Transport failure (including the issuance timeout) →
///   [`OAuthError::DeviceGrantNetwork`]
/// - Non-success HTTP → [`OAuthError::DeviceGrantHttp`] (truncated body)
/// - Malformed JSON → [`OAuthError::DeviceGrantHttp`] with status 200 and
///   a parse description
#[tracing::instrument(skip(http, endpoints))]
pub async fn request_device_code(
    http: &reqwest::Client,
    endpoints: &DeviceGrantEndpointSet,
    style: DeviceGrantIssuanceStyle,
) -> Result<DeviceCodeGrant, OAuthError> {
    let request = http
        .post(&endpoints.device_code_url)
        .header("accept", "application/json")
        .timeout(DEVICE_CODE_REQUEST_TIMEOUT);
    let request = match style {
        DeviceGrantIssuanceStyle::Form => {
            let mut params = vec![("client_id", endpoints.client_id.as_str())];
            if !endpoints.scope.is_empty() {
                params.push(("scope", endpoints.scope.as_str()));
            }
            request.form(&params)
        }
        // OrcaRouter's anonymous device authorization: optional JSON
        // body, `app_name` labels the consent screen. An empty
        // app_name omits the body entirely.
        DeviceGrantIssuanceStyle::JsonAppName => {
            if endpoints.app_name.is_empty() {
                request
            } else {
                request.json(&serde_json::json!({ "app_name": endpoints.app_name }))
            }
        }
    };

    let response = request.send().await.map_err(OAuthError::DeviceGrantNetwork)?;

    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(OAuthError::DeviceGrantHttp {
            status: status.as_u16(),
            body: truncate_error_body(scrub_secrets(&body)),
        });
    }

    response
        .json::<DeviceCodeGrantWire>()
        .await
        .map_err(|e| OAuthError::DeviceGrantHttp {
            status: status.as_u16(),
            body: truncate_error_body(scrub_secrets(&e.to_string())),
        })
        .map(DeviceCodeGrant::from_wire)
}

impl DeviceCodeGrant {
    fn from_wire(wire: DeviceCodeGrantWire) -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            device_code: wire.device_code,
            user_code: wire.user_code,
            verification_uri: wire.verification_uri,
            verification_uri_complete: wire.verification_uri_complete,
            expires_at: now.saturating_add(wire.expires_in.unwrap_or(DEFAULT_DEVICE_CODE_LIFETIME)),
            // Never spin faster than MIN_POLL_INTERVAL even when the
            // provider mandates 0 (RFC 8628 §3.5 permits a longer
            // client interval).
            interval: Duration::from_secs(wire.interval.unwrap_or(DEFAULT_POLL_INTERVAL.as_secs()))
                .max(MIN_POLL_INTERVAL),
        }
    }
}

/// One decoded token-endpoint poll outcome (RFC 8628 §3.5).
enum PollOutcome {
    /// `access_token` present — terminal success carrying the raw payload.
    Success(serde_json::Value),
    /// `authorization_pending` — keep polling at the current interval.
    Pending,
    /// `slow_down` — keep polling with an increased interval.
    SlowDown,
    /// Any other `error` code — terminal failure.
    Error(String),
}

fn decode_poll_body(status: u16, body: &str) -> PollOutcome {
    match serde_json::from_str::<serde_json::Value>(body) {
        Ok(value) => {
            // Success fields only count on a 2xx: a 4xx body that
            // merely mentions a token-ish field is still an error.
            let success = (200..300).contains(&status)
                && TOKEN_SUCCESS_FIELDS.iter().any(|field| {
                    value
                        .get(*field)
                        .and_then(|token| token.as_str())
                        .is_some_and(|token| !token.is_empty())
                });
            if success {
                return PollOutcome::Success(value);
            }
            // RFC 8628 §3.5 error codes arrive on HTTP 400 (OrcaRouter
            // and other standards-conformant issuers do exactly that),
            // so they MUST be decoded from the body regardless of the
            // HTTP status — treating 400 as terminal would kill the
            // poll on the very first `authorization_pending`.
            match value.get("error").and_then(|error| error.as_str()) {
                Some("authorization_pending") => PollOutcome::Pending,
                Some("slow_down") => PollOutcome::SlowDown,
                Some(other) => PollOutcome::Error(other.to_string()),
                None if (200..300).contains(&status) => PollOutcome::Error(
                    "response carried neither access_token nor error".to_string(),
                ),
                None => PollOutcome::Error(format!("HTTP {status}")),
            }
        }
        Err(_) => PollOutcome::Error(format!("HTTP {status}: response was not valid JSON")),
    }
}

/// Pure cadence step (RFC 8628 §3.5): the interval for the next poll
/// given the current interval and the latest poll outcome. `pending`
/// keeps the interval; `slow_down` adds [`SLOW_DOWN_INTERVAL_INCREMENT`].
/// Extracted so the arithmetic is unit-testable without wall-clock
/// polling.
fn next_poll_interval(interval: Duration, outcome: PollOutcome) -> Duration {
    match outcome {
        PollOutcome::SlowDown => interval + SLOW_DOWN_INTERVAL_INCREMENT,
        _ => interval,
    }
}

/// Poll the provider's token endpoint with a device grant until a terminal
/// state is reached (RFC 8628 §3.4 / §3.5).
///
/// Behavior:
/// - First poll fires immediately, then sleeps the mandated interval
///   (`interval` from the grant, default 5 s) between polls.
/// - `authorization_pending` keeps polling; `slow_down` increases the
///   interval by 5 s per occurrence (RFC 8628 §3.5).
/// - `access_denied` → [`OAuthError::DeviceGrantDenied`] (terminal),
///   `expired_token` and `invalid_grant` → [`OAuthError::DeviceGrantExpired`]
///   (terminal).
/// - Polling stops once the grant's `expires_at` horizon has passed;
///   [`OAuthError::DeviceGrantExpired`] is returned without another
///   request (no retry beyond the device code lifetime).
/// - Cancellation-safe: every await is raced against `cancel.changed()`
///   via `tokio::select!` on the caller-supplied watch receiver; a
///   cancelled poll returns [`OAuthError::DeviceGrantCancelled`] promptly
///   with no spawned task outliving the poll future.
///
/// # Security
///
/// `grant.device_code` and the returned token payload are never logged;
/// the `#[tracing::instrument]` annotation skips the client, the
/// endpoints, the grant, and the cancel receiver.
#[tracing::instrument(skip(http, endpoints, grant, cancel))]
pub async fn poll_for_token(
    http: &reqwest::Client,
    endpoints: &DeviceGrantEndpointSet,
    grant: &DeviceCodeGrant,
    mut cancel: watch::Receiver<bool>,
) -> Result<DeviceGrantOutcome, OAuthError> {
    let mut interval = grant.interval;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let remaining = grant.expires_at.saturating_sub(now);
    let lifetime = Duration::from_secs(remaining);
    let start = tokio::time::Instant::now();

    loop {
        // No retry past the device-code lifetime: check both before
        // sending and before sleeping past the horizon.
        if start.elapsed() >= lifetime {
            return Err(OAuthError::DeviceGrantExpired);
        }

        let response = tokio::select! {
            biased;
            _ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
sent = {
    let mut params = vec![
        ("grant_type", DEVICE_CODE_GRANT_TYPE),
        ("device_code", grant.device_code.as_str()),
    ];
    // OrcaRouter's anonymous device grant has no client_id; sending
    // an empty one would be rejected as malformed.
    if !endpoints.client_id.is_empty() {
        params.insert(1, ("client_id", endpoints.client_id.as_str()));
    }
    http.post(&endpoints.token_url)
        .header("accept", "application/json")
        .form(&params)
        .timeout(POLL_REQUEST_TIMEOUT)
        .send()
} => sent,
}
.map_err(OAuthError::DeviceGrantNetwork)?;

    let status = response.status();
    let body = tokio::select! {
        biased;
        _ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
        body = response.text() => body.map_err(OAuthError::DeviceGrantNetwork)?,
    };

// The RFC 8628 error codes (`authorization_pending`, `slow_down`,
// `access_denied`, ...) arrive on HTTP 400, so the body is decoded
// first and the status only shapes the failure of unrecognized
// responses. A non-2xx status by itself is NOT terminal.
match decode_poll_body(status.as_u16(), &body) {
PollOutcome::Success(payload) => {
return Ok(DeviceGrantOutcome {
token_payload: payload,
})
}
outcome @ (PollOutcome::Pending | PollOutcome::SlowDown) => {
interval = next_poll_interval(interval, outcome);
}
PollOutcome::Error(code) => match code.as_str() {
"access_denied" => return Err(OAuthError::DeviceGrantDenied),
"expired_token" | "invalid_grant" => {
return Err(OAuthError::DeviceGrantExpired);
}
// Unrecognized or absent error code: terminal HTTP error
// carrying the raw (scrubbed, truncated) upstream body.
_ => {
return Err(OAuthError::DeviceGrantHttp {
status: status.as_u16(),
body: truncate_error_body(scrub_secrets(&body)),
})
}
},
}

        let remaining = lifetime.saturating_sub(start.elapsed());
        let sleep = interval.min(remaining);
        tokio::select! {
            biased;
            _ = cancel.changed() => return Err(OAuthError::DeviceGrantCancelled),
            _ = tokio::time::sleep(sleep) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_client() -> reqwest::Client {
        reqwest::Client::builder().build().unwrap()
    }

fn endpoints(server: &MockServer) -> DeviceGrantEndpointSet {
    DeviceGrantEndpointSet {
        device_code_url: format!("{}/device/code", server.uri()),
        token_url: format!("{}/token", server.uri()),
        client_id: "test-client-id".to_string(),
        scope: "read:user".to_string(),
        app_name: String::new(),
    }
}

    /// A cancel pair whose sender stays alive for the duration of the
    /// test body (a dropped sender makes `watch::Receiver::changed`
    /// resolve immediately, which would read as instant cancellation).
    fn cancel_pair() -> (watch::Sender<bool>, watch::Receiver<bool>) {
        watch::channel(false)
    }

    fn grant(device_code: &str, expires_in_secs: u64, interval: Option<u64>) -> DeviceCodeGrant {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("wall clock must be past the unix epoch")
            .as_secs();
        DeviceCodeGrant {
            device_code: device_code.to_string(),
            user_code: "ABCD-1234".to_string(),
            verification_uri: "https://example.test/device".to_string(),
            verification_uri_complete: None,
            expires_at: now + expires_in_secs,
            interval: Duration::from_secs(interval.unwrap_or(DEFAULT_POLL_INTERVAL.as_secs())),
        }
    }

    fn pending_body() -> serde_json::Value {
        serde_json::json!({"error": "authorization_pending"})
    }

fn token_body() -> serde_json::Value {
    serde_json::json!({
    "access_token": "tok-secret-token",
    "token_type": "bearer",
    "scope": "read:user",
    "refresh_token": "rt-secret",
    })
}

/// OrcaRouter-shaped endpoints: JSON `app_name` issuance, no client_id
/// on the wire, `key`-shaped success.
fn orca_endpoints(server: &MockServer) -> DeviceGrantEndpointSet {
    DeviceGrantEndpointSet {
        device_code_url: format!("{}/api/v1/auth/device/code", server.uri()),
        token_url: format!("{}/api/v1/auth/device/token", server.uri()),
        client_id: String::new(),
        scope: String::new(),
        app_name: "OBEY API Router".to_string(),
    }
}

    /// Wall-clock slack for a loopback round-trip plus scheduling jitter.
    const ROUND_TRIP_SLACK_MS: u64 = 900;

    /// Issuance success: the request carries the injected client id and
    /// scope, and the response parses into every grant field; a missing
    /// `interval` falls back to the RFC 8628 default of 5 s.
    #[tokio::test]
    async fn issuance_success_parses_all_fields_and_defaults_interval() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/device/code"))
            .and(wiremock::matchers::body_string_contains("client_id=test-client-id"))
            .and(wiremock::matchers::body_string_contains("scope=read%3Auser"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "device_code": "dc-secret-1",
                "user_code": "ABCD-1234",
                "verification_uri": "https://example.test/device",
                "verification_uri_complete": "https://example.test/device?user_code=ABCD-1234",
                "expires_in": 900,
            })))
            .expect(1)
            .mount(&server)
            .await;

        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let parsed = request_device_code(&test_client(), &endpoints(&server), DeviceGrantIssuanceStyle::Form)
            .await
            .expect("device grant issuance should succeed");

        assert_eq!(parsed.device_code, "dc-secret-1");
        assert_eq!(parsed.user_code, "ABCD-1234");
        assert_eq!(parsed.verification_uri, "https://example.test/device");
        assert_eq!(
            parsed.verification_uri_complete.as_deref(),
            Some("https://example.test/device?user_code=ABCD-1234")
        );
        assert!(parsed.expires_at >= before + 900 && parsed.expires_at <= before + 905);
        assert_eq!(parsed.interval, DEFAULT_POLL_INTERVAL);

        // Debug output must never contain the device code.
        assert!(!format!("{parsed:?}").contains("dc-secret-1"));

        server.verify().await;
    }

/// Issuance timeout: a provider hanging past the 5 s issuance budget
/// fails with a network-class error instead of stalling the caller.
///
/// Wall-clock budget test (real 7 s mock delay + 5 s timeout): ignored
/// by default so the default suite stays fast; run with `--ignored`.
#[tokio::test]
#[ignore = "wall-clock issuance timeout budget: run with --ignored"]
async fn issuance_times_out_after_five_seconds() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/device/code"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_delay(Duration::from_secs(7))
                    .set_body_json(serde_json::json!({"device_code": "never-delivered"})),
            )
            .expect(1)
            .mount(&server)
            .await;

        let started = std::time::Instant::now();
        let result = request_device_code(&test_client(), &endpoints(&server), DeviceGrantIssuanceStyle::Form).await;

        assert!(
            matches!(result, Err(OAuthError::DeviceGrantNetwork(_))),
            "expected DeviceGrantNetwork, got {result:?}"
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= DEVICE_CODE_REQUEST_TIMEOUT && elapsed < Duration::from_secs(6),
            "issuance must fail at the 5 s budget, took {elapsed:?}"
        );
        server.verify().await;
    }

    /// Issuance HTTP error: the body is truncated to 256 bytes and
    /// scrubbed of bearer/secret-shaped material before it reaches the
    /// error variant.
    #[tokio::test]
    async fn issuance_http_error_truncates_and_scrubs_body() {
        let server = MockServer::start().await;
        let body = format!(
            "access_token=sekrit1 device_code=sekrit2 Bearer sekrit3 {}",
            "y".repeat(300)
        );
        Mock::given(method("POST"))
            .and(path("/device/code"))
            .respond_with(ResponseTemplate::new(503).set_body_string(body))
            .expect(1)
            .mount(&server)
            .await;

        let result = request_device_code(&test_client(), &endpoints(&server), DeviceGrantIssuanceStyle::Form).await;
        match result {
            Err(OAuthError::DeviceGrantHttp { status: 503, body }) => {
                assert!(body.len() <= crate::oauth::error::ERROR_BODY_MAX_BYTES);
                assert!(!body.contains("sekrit1"));
                assert!(!body.contains("sekrit2"));
                assert!(!body.contains("sekrit3"));
                assert!(body.contains(crate::oauth::error::REDACTED));
            }
            other => panic!("expected DeviceGrantHttp, got {other:?}"),
        }
    server.verify().await;
}

/// OrcaRouter issuance: a JSON `{ "app_name": … }` body with NO
/// `client_id`/`scope` form fields, and a `key`-shaped terminal poll
/// response counts as success.
#[tokio::test]
async fn issuance_json_app_name_style_posts_json_without_client_id() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
    .and(path("/api/v1/auth/device/code"))
    .and(wiremock::matchers::body_string_contains("\"app_name\":\"OBEY API Router\""))
    .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
    "device_code": "dc-orca-1",
    "user_code": "BCDF-GHJK",
    "verification_uri": "https://www.orcarouter.ai/device",
    "verification_uri_complete": "https://www.orcarouter.ai/device?code=BCDF-GHJK",
    "expires_in": 600,
    "interval": 5,
    })))
    .expect(1)
    .mount(&server)
    .await;

    let parsed = request_device_code(
        &test_client(),
        &orca_endpoints(&server),
        DeviceGrantIssuanceStyle::JsonAppName,
    )
    .await
    .expect("json issuance should succeed");

    assert_eq!(parsed.device_code, "dc-orca-1");
    assert_eq!(parsed.user_code, "BCDF-GHJK");
    assert_eq!(
        parsed.verification_uri_complete.as_deref(),
        Some("https://www.orcarouter.ai/device?code=BCDF-GHJK")
    );
    server.verify().await;

    // The token poll sends only grant_type + device_code (no empty
    // client_id) and treats a `key`-carrying 200 as terminal success.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
    .and(path("/api/v1/auth/device/token"))
    .and(wiremock::matchers::body_string_contains("grant_type=urn%3Aietf%3Aparams%3Aoauth%3Agrant-type%3Adevice_code"))
    .and(wiremock::matchers::body_string_contains("device_code=dc-orca-1"))
    .respond_with(
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
        "key": "sk-orca-test-key-1",
        "user_id": "123",
        "scope": "api",
        })),
    )
    .expect(1)
    .mount(&server)
    .await;
    let endpoints = orca_endpoints(&server);
    let cancel = cancel_pair();
    let outcome = poll_for_token(&test_client(), &endpoints, &grant("dc-orca-1", 600, Some(1)), cancel.1)
    .await
    .expect("key-shaped token payload is a success");
    assert_eq!(
        outcome.token_payload.get("key").and_then(|v| v.as_str()),
        Some("sk-orca-test-key-1")
    );
    server.verify().await;
    let received = server.received_requests().await.unwrap();
    let poll_body = String::from_utf8(received[0].body.clone()).unwrap();
    assert!(!poll_body.contains("client_id="), "anonymous grant must omit client_id: {poll_body}");
}

/// Polling cadence: `authorization_pending` keeps polling and the
/// second poll waits the mandated 1 s interval before succeeding; the
/// token payload comes back as raw JSON with a redacted Debug.
///
/// Wall-clock budget test (asserts a real ≥1 s sleep): ignored by
/// default so the default suite stays fast; run with `--ignored`. The
/// cadence arithmetic itself is covered deterministically by
/// `next_poll_interval_steps`.
#[tokio::test]
#[ignore = "wall-clock poll cadence budget: run with --ignored"]
async fn poll_pending_then_success_follows_interval() {
    let server = MockServer::start().await;
    // RFC 8628 §3.5: `authorization_pending` arrives on HTTP 400.
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(pending_body()))
        .up_to_n_times(1)
        .mount(&server)
        .await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(token_body()))
            .expect(1)
            .mount(&server)
            .await;

        let started = std::time::Instant::now();
        let (_cancel_tx, cancel) = cancel_pair();
        let outcome = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 900, Some(1)),
            cancel,
        )
        .await
        .expect("second poll should succeed");

        assert_eq!(
            outcome.token_payload["access_token"],
            "tok-secret-token"
        );
        assert!(!format!("{outcome:?}").contains("tok-secret-token"));
        assert!(!format!("{outcome:?}").contains("rt-secret"));

        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(1),
            "second poll must wait the 1 s interval, took {elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(1) + Duration::from_millis(ROUND_TRIP_SLACK_MS),
            "second poll must not wait longer than the interval, took {elapsed:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
        server.verify().await;
    }

/// Deterministic coverage of the poll-cadence arithmetic (the
/// wall-clock variants above are `#[ignore]`d): `pending` keeps the
/// interval, each `slow_down` adds the RFC 8628 §3.5 increment, and
/// the increment accumulates across consecutive `slow_down` responses.
#[test]
fn next_poll_interval_steps() {
    let base = Duration::from_secs(5);
    assert_eq!(
        next_poll_interval(base, PollOutcome::Pending),
        base,
        "pending keeps the interval"
    );
    assert_eq!(
        next_poll_interval(base, PollOutcome::SlowDown),
        base + SLOW_DOWN_INTERVAL_INCREMENT,
        "slow_down adds the 5 s increment"
    );
    assert_eq!(
        next_poll_interval(
            next_poll_interval(Duration::ZERO, PollOutcome::SlowDown),
            PollOutcome::SlowDown
        ),
        SLOW_DOWN_INTERVAL_INCREMENT * 2,
        "consecutive slow_down responses accumulate"
    );
}

/// Regression (production OrcaRouter failure, 2027-01): RFC 8628 §3.5
/// sends `authorization_pending` on HTTP **400**, so a poll loop that
/// treats non-2xx as terminal kills the login on the very first
/// pending response — the UI then shows "waiting for authorization"
/// forever because the poll task is already dead. The pending body
/// MUST be decoded regardless of status and polling MUST continue.
#[tokio::test]
async fn http_400_authorization_pending_keeps_polling() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(pending_body()))
        .up_to_n_times(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(token_body()))
        .expect(1)
        .mount(&server)
        .await;

    let (_cancel_tx, cancel) = cancel_pair();
    let outcome = poll_for_token(
        &test_client(),
        &endpoints(&server),
        &grant("dc-pending-400", 900, Some(0)),
        cancel,
    )
    .await
    .expect("400 authorization_pending must not end the poll");
    assert_eq!(outcome.token_payload["access_token"], "tok-secret-token");
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
    server.verify().await;
}

/// A 4xx body without a recognized RFC 8628 error code is a terminal
/// HTTP error carrying the upstream status (e.g. OrcaRouter's
/// `invalid_request_error` envelopes).
#[tokio::test]
async fn http_400_without_known_error_code_is_terminal() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(
            ResponseTemplate::new(400).set_body_json(serde_json::json!({
                "error": {"message": "Invalid URL (POST /v1/auth/token)", "type": "invalid_request_error"}
            })),
        )
        .expect(1)
        .mount(&server)
        .await;

    let (_cancel_tx, cancel) = cancel_pair();
    let result = poll_for_token(
        &test_client(),
        &endpoints(&server),
        &grant("dc-bad", 900, Some(0)),
        cancel,
    )
    .await;
    match result {
        Err(OAuthError::DeviceGrantHttp { status: 400, body }) => {
            assert!(body.contains("invalid_request_error"), "body: {body}");
        }
        other => panic!("expected DeviceGrantHttp 400, got {other:?}"),
    }
    server.verify().await;
}

/// A 2xx body with a non-pending error code (some issuers answer 200
/// with an error envelope) still decodes by its error code.
#[tokio::test]
async fn http_200_with_access_denied_is_terminal_denial() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(serde_json::json!({"error": "access_denied"})),
        )
        .expect(1)
        .mount(&server)
        .await;

    let (_cancel_tx, cancel) = cancel_pair();
    let result = poll_for_token(
        &test_client(),
        &endpoints(&server),
        &grant("dc-denied", 900, Some(0)),
        cancel,
    )
    .await;
    assert!(
        matches!(result, Err(OAuthError::DeviceGrantDenied)),
        "expected DeviceGrantDenied, got {result:?}"
    );
    server.verify().await;
}

/// `slow_down` adds 5 s to the poll interval (RFC 8628 §3.5): with a
/// 0 s base interval, the poll after the `slow_down` response must
/// wait ~5 s, proving the increment is honored.
///
/// Wall-clock budget test (asserts real ≥5 s waits): ignored by
/// default so the default suite stays fast; run with `--ignored`. The
/// increment arithmetic itself is covered deterministically by
/// `next_poll_interval_steps`.
#[tokio::test]
#[ignore = "wall-clock slow_down interval budget: run with --ignored"]
async fn slow_down_adds_five_seconds_to_interval() {
        struct PendingSlowThenToken(std::sync::atomic::AtomicUsize);
        impl wiremock::Respond for PendingSlowThenToken {
            fn respond(&self, _request: &wiremock::Request) -> wiremock::ResponseTemplate {
        match self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst) {
            0 => ResponseTemplate::new(400).set_body_json(pending_body()),
            1 => ResponseTemplate::new(400)
                .set_body_json(serde_json::json!({"error": "slow_down"})),
            _ => ResponseTemplate::new(200).set_body_json(token_body()),
        }
            }
        }

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(PendingSlowThenToken(std::sync::atomic::AtomicUsize::new(0)))
            .expect(3)
            .mount(&server)
            .await;

        let started = std::time::Instant::now();
        let (_cancel_tx, cancel) = cancel_pair();
        let client = test_client();
        let eps = endpoints(&server);
        let g = grant("dc-secret-1", 900, Some(0));
        let task = tokio::spawn(async move { poll_for_token(&client, &eps, &g, cancel).await });

        // Polls #1 (pending) and #2 (slow_down) fire immediately on the
        // 0 s base interval; wait until both have landed.
        loop {
            if server.received_requests().await.unwrap().len() >= 2 {
                break;
            }
            assert!(
                started.elapsed() < Duration::from_secs(3),
                "base-cadence polls never arrived"
            );
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        // At t≈4.5 s an un-incremented interval would have completed the
        // flow long before; the third poll must still be waiting.
        while started.elapsed() < Duration::from_millis(4500) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            server.received_requests().await.unwrap().len(),
            2,
            "third poll must wait for the slow_down-increased 5 s interval"
        );

        let outcome = tokio::time::timeout(Duration::from_secs(4), task)
            .await
            .expect("success poll must arrive within the increased interval")
            .expect("task must join")
            .expect("third poll returns the token");
        assert_eq!(outcome.token_payload["access_token"], "tok-secret-token");
        assert!(
            started.elapsed() >= Duration::from_millis(4500),
            "third poll must be at least base+increment (≈5 s) after the slow_down"
        );
        server.verify().await;
    }

    /// Cancellation: signalling the watch channel during the interval
    /// sleep stops the poll promptly with `DeviceGrantCancelled`.
    #[tokio::test]
    async fn cancellation_stops_polling_promptly() {
        let (cancel_tx, cancel) = cancel_pair();

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(pending_body()))
        .expect(1)
        .mount(&server)
        .await;

    let client = test_client();
    let eps = endpoints(&server);
    let g = grant("dc-secret-1", 900, Some(30));
        let task = tokio::spawn(async move { poll_for_token(&client, &eps, &g, cancel).await });

        // Let the first poll complete and the task settle into the 30 s
        // sleep.
        for _ in 0..100 {
            if !server
                .received_requests()
                .await
                .unwrap_or_default()
                .is_empty()
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }

        let cancel_at = std::time::Instant::now();
        cancel_tx.send(true).unwrap();
        let result = task
            .await
            .expect("task must join promptly after cancel")
            .expect_err("cancelled poll returns DeviceGrantCancelled");

        let join_latency = cancel_at.elapsed();
        assert!(matches!(result, OAuthError::DeviceGrantCancelled));
        assert!(
            join_latency < Duration::from_secs(2),
            "cancel must abort promptly, took {join_latency:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        server.verify().await;
    }

    /// `access_denied` is terminal.
    #[tokio::test]
    async fn access_denied_is_terminal() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"error": "access_denied"}),
            ))
            .expect(1)
            .mount(&server)
            .await;

        let (_cancel_tx, cancel) = cancel_pair();
        let result = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 900, Some(5)),
            cancel,
        )
        .await;

        assert!(
            matches!(result, Err(OAuthError::DeviceGrantDenied)),
            "expected DeviceGrantDenied, got {result:?}"
        );
        server.verify().await;
    }

    /// `expired_token` is terminal.
    #[tokio::test]
    async fn expired_token_is_terminal() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"error": "expired_token"}),
            ))
            .expect(1)
            .mount(&server)
            .await;

        let (_cancel_tx, cancel) = cancel_pair();
        let result = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 900, Some(5)),
            cancel,
        )
        .await;

        assert!(
            matches!(result, Err(OAuthError::DeviceGrantExpired)),
            "expected DeviceGrantExpired, got {result:?}"
        );
        server.verify().await;
    }

    /// `invalid_grant` is terminal.
    #[tokio::test]
    async fn invalid_grant_is_terminal() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                serde_json::json!({"error": "invalid_grant"}),
            ))
            .expect(1)
            .mount(&server)
            .await;

        let (_cancel_tx, cancel) = cancel_pair();
        let result = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 900, Some(5)),
            cancel,
        )
        .await;

        assert!(
            matches!(result, Err(OAuthError::DeviceGrantExpired)),
            "expected DeviceGrantExpired, got {result:?}"
        );
        server.verify().await;
    }

    /// Code expiry: no poll fires after the grant's expiry horizon — a
    /// 2 s lifetime with a 5 s interval allows exactly one request (the
    /// interval sleep is clamped to the remaining lifetime).
    #[tokio::test]
    async fn code_expiry_stops_polling() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(pending_body()))
            .expect(1)
            .mount(&server)
            .await;

        let started = std::time::Instant::now();
        let (_cancel_tx, cancel) = cancel_pair();
        let result = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 2, Some(5)),
            cancel,
        )
        .await;

        assert!(
            matches!(result, Err(OAuthError::DeviceGrantExpired)),
            "expected DeviceGrantExpired, got {result:?}"
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_secs(2)
                && elapsed < Duration::from_secs(2) + Duration::from_millis(ROUND_TRIP_SLACK_MS),
            "loop must end at the 2 s lifetime, took {elapsed:?}"
        );
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
        server.verify().await;
    }

    /// Non-success HTTP during polling maps to `DeviceGrantHttp` with a
    /// truncated, scrubbed body.
    #[tokio::test]
    async fn poll_http_error_truncates_and_scrubs_body() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/token"))
            .respond_with(
                ResponseTemplate::new(500)
                    .set_body_string(format!("Bearer sekrit-poll {}", "x".repeat(300))),
            )
            .expect(1)
            .mount(&server)
            .await;

        let (_cancel_tx, cancel) = cancel_pair();
        let result = poll_for_token(
            &test_client(),
            &endpoints(&server),
            &grant("dc-secret-1", 900, Some(5)),
            cancel,
        )
        .await;

        match result {
            Err(OAuthError::DeviceGrantHttp { status: 500, body }) => {
                assert!(body.len() <= crate::oauth::error::ERROR_BODY_MAX_BYTES);
                assert!(!body.contains("sekrit-poll"));
                assert!(body.contains(crate::oauth::error::REDACTED));
            }
            other => panic!("expected DeviceGrantHttp, got {other:?}"),
        }
        server.verify().await;
    }
}
