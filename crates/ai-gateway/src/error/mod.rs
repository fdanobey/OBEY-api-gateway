use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Main gateway error type
#[derive(Debug, Error)]
#[allow(dead_code)]
pub enum GatewayError {
    #[error("Configuration error: {0}")]
    Configuration(String),

    #[error("Provider error: {provider} - {message}")]
    Provider {
        provider: String,
        message: String,
        status_code: Option<u16>,
    },

    #[error("All providers failed")]
    AllProvidersFailed(AggregatedError),

    #[error("Circuit breaker open for provider: {0}")]
    CircuitBreakerOpen(String),

    #[error("Rate limit exceeded for provider: {0}")]
    RateLimitExceeded(String),

    #[error("Request timeout after {0}s waiting for first byte from provider")]
    TtfbTimeout(u64),

    #[error("Request timeout after {0}s total round-trip time")]
    TotalTimeout(u64),

    /// The provider started a response body and then went silent for longer
    /// than the inter-chunk idle window (`streaming.chunk_timeout_seconds`).
    #[error("Provider stopped sending data for {0}s")]
    ChunkTimeout(u64),

    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Request context requires {estimated_requirement} tokens, but the largest declared model context is {largest_supported_context:?}")]
    ContextCapacityExceeded {
        estimated_requirement: u64,
        largest_supported_context: Option<u32>,
    },

    #[error("Smart-routing budget exceeded for period: {period}")]
    SmartRoutingBudgetExceeded { period: String },

    #[error("Authentication failed: {0}")]
    Authentication(String),

    #[error("Database error: {0}")]
    Database(String),

    #[error("Cache error: {0}")]
    Cache(String),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("HTTP error: {0}")]
    Http(String),

    #[error("Network error: {0}")]
    Network(String),

    /// A guardrail `block` action fired (pre- or post-call). Maps to HTTP 403.
    /// Carries only the triggering entity/category label, never raw content
    /// (Req 2.2, 3.1).
    #[error("Request blocked by guardrail policy: {category}")]
    GuardrailPolicyViolation { category: String },

    /// A guardrail stage declared an action invalid for its phase. Maps to
    /// HTTP 400 (Req 2.7).
    #[error("Invalid guardrail stage action")]
    GuardrailInvalidAction,

 /// A `fail_close` guardrail provider timed out or errored. Maps to HTTP 503
 /// (Req 2.9, 9.7).
 #[error("Guardrail unavailable: {0}")]
 GuardrailUnavailable(String),

    /// A provider HTTP client refused to follow an upstream redirect because
    /// the redirect target failed the outbound-fetch (SSRF) guard. Maps to
    /// HTTP 502. Deliberately carries no destination URL: the refused host
    /// and reason go to the operator log only (F-06, F-23).
    #[error("Provider redirect refused by outbound-fetch policy")]
    RedirectRefused,

    /// No candidate could satisfy the zero-data-retention (ZDR) requirement
    /// for a model. Maps to HTTP 422 when the shortfall is permanent, or to
    /// the attestation gate's status (503 by default) when transient. The
    /// Display names only the model and the attested count — never provider
    /// names.
#[error("Zero-data-retention requirement unsatisfiable for model {model}: {attested_count} provider(s) attested")]
ZdrUnsatisfiable {
    model: String,
    attested_count: usize,
    transient: bool,
    gate_status: Option<u16>,
},

/// The upstream's served-model claim fails the D5 attestation rule and
/// the `block` policy is active. Maps to HTTP 502. Names only the
/// dispatched and served model identifiers — never response content.
#[error("Served model mismatch: dispatched {dispatched}, upstream served {served}")]
ModelAttestationMismatch {
    dispatched: String,
    served: String,
},
}

/// Aggregated error containing all provider attempts
#[derive(Debug, Clone, Serialize)]
pub struct AggregatedError {
    pub attempts: Vec<ProviderAttempt>,
}

impl AggregatedError {
    pub fn new(attempts: Vec<ProviderAttempt>) -> Self {
        Self { attempts }
    }
}

impl std::fmt::Display for AggregatedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "All {} provider(s) failed: {}",
            self.attempts.len(),
            self.attempts
                .iter()
                .map(|a| format!("{}: {}", a.provider, a.error))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

impl std::error::Error for AggregatedError {}

impl GatewayError {
    /// Return the HTTP status code that this error maps to.
    pub fn status_code(&self) -> axum::http::StatusCode {
        use axum::http::StatusCode;
        match self {
            GatewayError::InvalidRequest(_) => StatusCode::BAD_REQUEST,
            GatewayError::ContextCapacityExceeded { .. } => StatusCode::PAYLOAD_TOO_LARGE,
            GatewayError::SmartRoutingBudgetExceeded { .. } => StatusCode::TOO_MANY_REQUESTS,
            GatewayError::Authentication(_) => StatusCode::UNAUTHORIZED,
            GatewayError::AllProvidersFailed(_) => StatusCode::BAD_GATEWAY,
            GatewayError::RateLimitExceeded(_) => StatusCode::TOO_MANY_REQUESTS,
            GatewayError::TtfbTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            GatewayError::TotalTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            GatewayError::ChunkTimeout(_) => StatusCode::GATEWAY_TIMEOUT,
            GatewayError::CircuitBreakerOpen(_) => StatusCode::SERVICE_UNAVAILABLE,
            GatewayError::GuardrailPolicyViolation { .. } => StatusCode::FORBIDDEN,
            GatewayError::GuardrailInvalidAction => StatusCode::BAD_REQUEST,
            GatewayError::GuardrailUnavailable(_) => StatusCode::SERVICE_UNAVAILABLE,
        GatewayError::RedirectRefused => StatusCode::BAD_GATEWAY,
        GatewayError::ModelAttestationMismatch { .. } => StatusCode::BAD_GATEWAY,
            GatewayError::ZdrUnsatisfiable {
                transient,
                gate_status,
                ..
            } => {
                if !transient {
                    StatusCode::UNPROCESSABLE_ENTITY
                } else {
                    gate_status
                        .and_then(|c| StatusCode::from_u16(c).ok())
                        .unwrap_or(StatusCode::SERVICE_UNAVAILABLE)
                }
            }
            GatewayError::Provider { status_code, .. } => status_code
                .and_then(|c| StatusCode::from_u16(c).ok())
                .unwrap_or(StatusCode::BAD_GATEWAY),
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    }
}

/// Single provider attempt information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderAttempt {
    pub provider: String,
    pub model: String,
    pub error: String,
    pub status_code: Option<u16>,
    pub timestamp: DateTime<Utc>,
    /// Wall-clock time spent on this try. Internal only: written to the request
    /// log, never serialized into the client-visible error body.
    #[serde(default, skip_serializing)]
    pub duration_ms: Option<u64>,
    /// Content-free failure class (see [`error_class_for`]). Internal only.
    #[serde(default, skip_serializing)]
    pub error_class: Option<String>,
}

/// Client-facing projection of a failed provider try (Req 4.1).
///
/// Content-free by construction: only the snake_case failure class, the
/// upstream status code when one was received, and a generic message.
/// Never carries the provider, model, raw upstream body, excerpt, URL,
/// timestamp, duration, or any request id. The full [`ProviderAttempt`]
/// stays on the operator surface (request log / admin Errors tab).
#[derive(Debug, Clone, Serialize)]
pub struct ProviderAttemptClientView {
    pub error_class: String,
    pub status_code: Option<u16>,
    pub message: &'static str,
}

/// Generic message for every client-visible failed try. Deliberately
/// carries no detail: the class and status code are the whole signal.
pub const CLIENT_ATTEMPT_MESSAGE: &str = "upstream request failed";

impl ProviderAttempt {
    /// Content-free projection for client-visible error bodies.
    ///
    /// Uses the attempt's recorded class when present, else `other`.
    pub fn client_view(&self) -> ProviderAttemptClientView {
        ProviderAttemptClientView {
            error_class: self
                .error_class
                .clone()
                .unwrap_or_else(|| "other".to_string()),
            status_code: self.status_code,
            message: CLIENT_ATTEMPT_MESSAGE,
        }
    }

    pub fn new(provider: String, model: String, error: String, status_code: Option<u16>) -> Self {
        Self {
            provider,
            model,
            error,
            status_code,
            timestamp: Utc::now(),
            duration_ms: None,
            error_class: None,
        }
    }

    /// Attach the elapsed time of this try.
    pub fn with_duration(mut self, elapsed: std::time::Duration) -> Self {
        self.duration_ms = Some(u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX));
        self
    }

    /// Attach a content-free failure class.
    pub fn with_error_class(mut self, class: &str) -> Self {
        self.error_class = Some(class.to_string());
        self
    }
}

/// Stable, content-free snake_case class for a failed try (≤ 32 chars).
///
/// Values: `upstream_http_<code>`, `ttfb_timeout`, `total_timeout`,
/// `chunk_timeout`, `network_error`, `body_read_error`, `stream_truncated`,
/// `error_in_200`, `rate_limit_skip`, `cooldown_skip`, `circuit_open_skip`,
/// `budget_skip`, `slot_saturated`, `empty_response`, `reasoning_only`,
/// `truncated_response`, `context_window_exceeded`, `client_disconnect`,
/// `gateway_deadline`, `redirect_refused`, `model_attestation_mismatch`,
/// `body_too_large`, `other`.
/// Only the timeout/network/HTTP families can be derived from an error value;
/// the rest are assigned at the call site that knows the reason.
pub fn error_class_for(err: &GatewayError) -> String {
    match err {
        GatewayError::TtfbTimeout(_) => "ttfb_timeout".to_string(),
        GatewayError::TotalTimeout(_) => "total_timeout".to_string(),
        GatewayError::ChunkTimeout(_) => "chunk_timeout".to_string(),
        GatewayError::Network(_) | GatewayError::Http(_) => "network_error".to_string(),
        GatewayError::RedirectRefused => "redirect_refused".to_string(),
        GatewayError::ModelAttestationMismatch { .. } => {
            "model_attestation_mismatch".to_string()
        }
        GatewayError::ZdrUnsatisfiable { .. } => "zdr_unsatisfiable".to_string(),
        GatewayError::RateLimitExceeded(_) => "rate_limit_skip".to_string(),
        GatewayError::CircuitBreakerOpen(_) => "circuit_open_skip".to_string(),
        GatewayError::SmartRoutingBudgetExceeded { .. } => "budget_skip".to_string(),
        // Cloudflare-style normalized overflow class (US-5): proactive
        // pre-dispatch rejects, smart-routing capacity planning, and reactive
        // context-length detections all aggregate under this one class.
        GatewayError::ContextCapacityExceeded { .. } => "context_window_exceeded".to_string(),
        // The outcome of an exhausted failover is the last attempt's failure.
        GatewayError::AllProvidersFailed(agg) => agg
            .attempts
            .last()
            .and_then(|attempt| attempt.error_class.clone())
            .unwrap_or_else(|| "other".to_string()),
        GatewayError::Provider {
            message,
            status_code,
            ..
            } => {
            if message.starts_with("Upstream response body exceeded") {
                "body_too_large".to_string()
            } else if message.starts_with("Failed to read response body") {
                "body_read_error".to_string()
            } else if message.starts_with("Error in 200 response") {
                "error_in_200".to_string()
            } else if message.starts_with("Upstream stream ended before completion") {
                "stream_truncated".to_string()
            } else if let Some(code) = status_code {
                format!("upstream_http_{code}")
            } else {
                "other".to_string()
            }
        }
        _ => "other".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_aggregated_error_json_format() {
        // Validates: Requirements 25.6
        let attempts = vec![
            ProviderAttempt::new(
                "openai-primary".to_string(),
                "gpt-4".to_string(),
                "Rate limit exceeded".to_string(),
                Some(429),
            ),
            ProviderAttempt::new(
                "bedrock-us-east".to_string(),
                "claude-3".to_string(),
                "Service unavailable".to_string(),
                Some(503),
            ),
        ];

        let error = AggregatedError::new(attempts);
        let json = serde_json::to_value(&error).expect("Should serialize to JSON");

        assert!(json.is_object());
        assert!(json.get("attempts").is_some());
        assert!(json["attempts"].is_array());
        assert_eq!(json["attempts"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn test_error_response_includes_all_provider_attempts() {
        // Validates: Requirements 25.2, 25.3, 25.4, 25.5
        let attempts = vec![
            ProviderAttempt::new(
                "provider1".to_string(),
                "model1".to_string(),
                "Error message 1".to_string(),
                Some(500),
            ),
            ProviderAttempt::new(
                "provider2".to_string(),
                "model2".to_string(),
                "Error message 2".to_string(),
                Some(502),
            ),
            ProviderAttempt::new(
                "provider3".to_string(),
                "model3".to_string(),
                "Error message 3".to_string(),
                None,
            ),
        ];

        let error = AggregatedError::new(attempts);
        let json = serde_json::to_value(&error).expect("Should serialize to JSON");

        let attempts_array = json["attempts"].as_array().unwrap();
        assert_eq!(attempts_array.len(), 3);

        // Verify first attempt includes all required fields
        let attempt1 = &attempts_array[0];
        assert_eq!(attempt1["provider"], "provider1");
        assert_eq!(attempt1["model"], "model1");
        assert_eq!(attempt1["error"], "Error message 1");
        assert_eq!(attempt1["status_code"], 500);
        assert!(attempt1.get("timestamp").is_some());

        // Verify second attempt
        let attempt2 = &attempts_array[1];
        assert_eq!(attempt2["provider"], "provider2");
        assert_eq!(attempt2["model"], "model2");
        assert_eq!(attempt2["error"], "Error message 2");
        assert_eq!(attempt2["status_code"], 502);
        assert!(attempt2.get("timestamp").is_some());

        // Verify third attempt with no status code
        let attempt3 = &attempts_array[2];
        assert_eq!(attempt3["provider"], "provider3");
        assert_eq!(attempt3["model"], "model3");
        assert_eq!(attempt3["error"], "Error message 3");
        assert!(attempt3["status_code"].is_null());
        assert!(attempt3.get("timestamp").is_some());
    }

    #[test]
    fn test_provider_attempt_includes_timestamp() {
        // Validates: Requirement 25.5
        let attempt = ProviderAttempt::new(
            "test-provider".to_string(),
            "test-model".to_string(),
            "test error".to_string(),
            Some(500),
        );

        let json = serde_json::to_value(&attempt).expect("Should serialize to JSON");

        assert!(json.get("timestamp").is_some());
        let timestamp_str = json["timestamp"].as_str().unwrap();
        assert!(!timestamp_str.is_empty());
    }

    #[test]
    fn test_aggregated_error_display_format() {
        // Validates: Requirement 25.7 - top-level error message
        let attempts = vec![
            ProviderAttempt::new(
                "provider1".to_string(),
                "model1".to_string(),
                "Connection timeout".to_string(),
                Some(504),
            ),
            ProviderAttempt::new(
                "provider2".to_string(),
                "model2".to_string(),
                "Internal error".to_string(),
                Some(500),
            ),
        ];

        let error = AggregatedError::new(attempts);
        let display_msg = format!("{}", error);

        assert!(display_msg.contains("All 2 provider(s) failed"));
        assert!(display_msg.contains("provider1: Connection timeout"));
        assert!(display_msg.contains("provider2: Internal error"));
    }

    #[test]
    fn test_empty_aggregated_error() {
        let error = AggregatedError::new(vec![]);
        let json = serde_json::to_value(&error).expect("Should serialize to JSON");

        assert!(json["attempts"].is_array());
        assert_eq!(json["attempts"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn test_provider_attempt_with_optional_status_code() {
        // Test with status code
        let attempt_with_code = ProviderAttempt::new(
            "provider".to_string(),
            "model".to_string(),
            "error".to_string(),
            Some(429),
        );
        let json_with = serde_json::to_value(&attempt_with_code).unwrap();
        assert_eq!(json_with["status_code"], 429);

        // Test without status code
        let attempt_without_code = ProviderAttempt::new(
            "provider".to_string(),
            "model".to_string(),
            "error".to_string(),
            None,
        );
        let json_without = serde_json::to_value(&attempt_without_code).unwrap();
        assert!(json_without["status_code"].is_null());
    }

    #[test]
    fn aggregated_error_json_has_no_internal_attempt_fields() {
        let attempt = ProviderAttempt::new(
            "provider".to_string(),
            "model".to_string(),
            "Request timeout after 120s waiting for first byte from provider".to_string(),
            Some(504),
        )
        .with_duration(std::time::Duration::from_millis(120_004))
        .with_error_class("ttfb_timeout");
        assert_eq!(attempt.duration_ms, Some(120_004));

        let json = serde_json::to_value(AggregatedError::new(vec![attempt])).unwrap();
        let keys: Vec<&String> = json["attempts"][0].as_object().unwrap().keys().collect();
        let mut keys: Vec<&str> = keys.into_iter().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            vec!["error", "model", "provider", "status_code", "timestamp"]
        );
    }

    #[test]
    fn client_view_is_content_free() {
        let attempt = ProviderAttempt::new(
        "secret-provider-name".to_string(),
        "secret-model-name".to_string(),
        "HTTP 500: {\"error\":\"secret upstream body\"}".to_string(),
        Some(500),
        )
        .with_duration(std::time::Duration::from_millis(42))
        .with_error_class("upstream_http_500");
        let view = attempt.client_view();
        assert_eq!(view.error_class, "upstream_http_500");
        assert_eq!(view.status_code, Some(500));
        assert_eq!(view.message, "upstream request failed");

        let json = serde_json::to_string(&view).unwrap();
        assert!(
        !json.contains("secret-provider-name")
        && !json.contains("secret-model-name")
        && !json.contains("secret upstream body"),
        "client view leaked internal detail: {json}"
        );
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        let mut keys: Vec<&str> = parsed.as_object().unwrap().keys().map(String::as_str).collect();
        keys.sort_unstable();
        assert_eq!(keys, vec!["error_class", "message", "status_code"]);

        // Missing class/status degrade to content-free defaults.
        let bare = ProviderAttempt::new(
        "secret-provider-name".to_string(),
        "secret-model-name".to_string(),
        "secret upstream body".to_string(),
        None,
        )
        .client_view();
        assert_eq!(bare.error_class, "other");
        assert_eq!(bare.status_code, None);
    }

 #[test]
 fn error_class_for_maps_router_errors() {
        let provider = |message: &str, status_code: Option<u16>| GatewayError::Provider {
            provider: "p".to_string(),
            message: message.to_string(),
            status_code,
        };
        assert_eq!(error_class_for(&GatewayError::TtfbTimeout(120)), "ttfb_timeout");
        assert_eq!(error_class_for(&GatewayError::TotalTimeout(300)), "total_timeout");
        assert_eq!(error_class_for(&GatewayError::ChunkTimeout(60)), "chunk_timeout");
        assert_eq!(
            error_class_for(&GatewayError::Network("reset".to_string())),
            "network_error"
        );
        assert_eq!(error_class_for(&provider("boom", Some(504))), "upstream_http_504");
        assert_eq!(
            error_class_for(&provider("Failed to read response body: eof", Some(200))),
            "body_read_error"
        );
        assert_eq!(
            error_class_for(&provider("Error in 200 response: x", Some(200))),
            "error_in_200"
        );
        assert_eq!(
            error_class_for(&provider("Upstream stream ended before completion", Some(200))),
            "stream_truncated"
        );
        assert_eq!(error_class_for(&provider("odd", None)), "other");
        assert_eq!(
        error_class_for(&GatewayError::InvalidRequest("x".to_string())),
        "other"
        );
        assert_eq!(
    error_class_for(&GatewayError::RedirectRefused),
    "redirect_refused"
        );
        let zdr = |transient: bool, gate_status: Option<u16>| GatewayError::ZdrUnsatisfiable {
            model: "m".to_string(),
            attested_count: 0,
            transient,
            gate_status,
        };
        assert_eq!(error_class_for(&zdr(false, None)), "zdr_unsatisfiable");
        assert_eq!(error_class_for(&zdr(true, Some(503))), "zdr_unsatisfiable");
        }

    #[test]
    fn status_code_maps_zdr_unsatisfiable() {
        let zdr = |transient: bool, gate_status: Option<u16>| GatewayError::ZdrUnsatisfiable {
            model: "secret-model".to_string(),
            attested_count: 2,
            transient,
            gate_status,
        };
        assert_eq!(
            zdr(false, None).status_code(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            zdr(false, Some(503)).status_code(),
            axum::http::StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            zdr(true, Some(503)).status_code(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            zdr(true, Some(429)).status_code(),
            axum::http::StatusCode::TOO_MANY_REQUESTS
        );
        assert_eq!(
            zdr(true, None).status_code(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(
            zdr(true, Some(1000)).status_code(),
            axum::http::StatusCode::SERVICE_UNAVAILABLE
        );
        let rendered = zdr(true, Some(503)).to_string();
        assert!(
            rendered.contains("secret-model") && rendered.contains("2"),
            "display must name model and attested count: {rendered}"
        );
    }

    #[test]
    fn status_code_maps_model_attestation_mismatch_to_502() {
        let err = GatewayError::ModelAttestationMismatch {
            dispatched: "gpt-4o".to_string(),
            served: "gpt-4o-mini".to_string(),
        };
        assert_eq!(err.status_code(), axum::http::StatusCode::BAD_GATEWAY);
    }

    #[test]
    fn error_class_is_model_attestation_mismatch() {
        let err = GatewayError::ModelAttestationMismatch {
            dispatched: "gpt-4o".to_string(),
            served: "gpt-4o-mini".to_string(),
        };
        assert_eq!(error_class_for(&err), "model_attestation_mismatch");
    }

    #[test]
    fn redirect_refused_is_content_free_and_distinguishable() {
    // F-06/F-23: the refusal must be a dedicated variant (Task 15 fails
    // over on it), not a generic Network error, and its Display must
    // never carry a URL — the refused host/reason are operator-log only.
    let err = GatewayError::RedirectRefused;
    let rendered = err.to_string();
    assert!(
    !rendered.contains("http") && !rendered.contains("://"),
        "redirect refusal must not carry a URL: {rendered}"
    );
    assert_eq!(err.status_code(), axum::http::StatusCode::BAD_GATEWAY);
    assert!(!matches!(err, GatewayError::Network(_)));
   }
}
