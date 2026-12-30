//! Gemini-shaped error mapping for the `/v1beta` front door
//! (spec Requirement 5).
//!
//! Every gateway failure leaving the Gemini surface is converted into a
//! [`GeminiErrorResponse`] (`{"error":{"code","message","status"}}`) with the
//! documented Google-RPC status ↔ HTTP status pairing, and every embedded
//! message is passed through [`redact`] first so no key material, bearer
//! tokens, or credential-bearing URLs can leak to the client.

use crate::error::GatewayError;
use crate::security::redact::redact_secrets;
use serde::{Deserialize, Serialize};

type Extra = serde_json::Map<String, Value>;
use serde_json::Value;

/// Google-RPC canonical status strings (spec Req 5.1 mapping table).
pub mod google_status {
pub const INVALID_ARGUMENT: &str = "INVALID_ARGUMENT";
pub const UNAUTHENTICATED: &str = "UNAUTHENTICATED";
pub const PERMISSION_DENIED: &str = "PERMISSION_DENIED";
pub const NOT_FOUND: &str = "NOT_FOUND";
pub const RESOURCE_EXHAUSTED: &str = "RESOURCE_EXHAUSTED";
pub const INTERNAL: &str = "INTERNAL";
pub const UNAVAILABLE: &str = "UNAVAILABLE";
pub const DEADLINE_EXCEEDED: &str = "DEADLINE_EXCEEDED";
}

/// HTTP status for a Google-RPC status string (spec Req 5.1 mapping table).
///
/// Unknown statuses fall back to 500 (`INTERNAL` semantics).
pub fn http_status(google_status: &str) -> u16 {
match google_status {
google_status::INVALID_ARGUMENT => 400,
google_status::UNAUTHENTICATED => 401,
google_status::PERMISSION_DENIED => 403,
google_status::NOT_FOUND => 404,
google_status::RESOURCE_EXHAUSTED => 429,
google_status::INTERNAL => 500,
google_status::UNAVAILABLE | google_status::DEADLINE_EXCEEDED => 503,
_ => 500,
}
}

/// The `error` payload: `{"code": ..., "message": "...", "status": "..."}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiErrorBody {
pub code: u16,
pub message: String,
pub status: String,
/// Catch-all.
#[serde(flatten)]
pub extra: Extra,
}

/// Top-level error response: `{"error": {"code", "message", "status"}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiErrorResponse {
pub error: GeminiErrorBody,
/// Catch-all.
#[serde(flatten)]
pub extra: Extra,
}

/// Build a full `{"error": {"code", "message", "status"}}` response with the
/// message redacted by [`redact`].
pub fn error_response(status: u16, google_status: &str, message: impl Into<String>) -> GeminiErrorResponse {
GeminiErrorResponse {
error: GeminiErrorBody {
code: status,
message: redact(&message.into()),
status: google_status.to_string(),
extra: Extra::new(),
},
extra: Extra::new(),
}
}

/// Convert a translator rejection string (from
/// [`crate::gemini::translate_request::translate`]) into a 400
/// `INVALID_ARGUMENT` (spec Req 4 / 5.1).
pub fn from_translator_rejection(reason: &str) -> GeminiErrorResponse {
error_response(400, google_status::INVALID_ARGUMENT, reason)
}

/// Map a [`GatewayError`] onto the closest Gemini Google-RPC status (spec
/// Req 5.1).
///
/// Timeout/circuit-breaker/unavailability classes become `UNAVAILABLE`
/// (503); everything else follows the status pairing in [`http_status`].
/// Client messages are generic per-kind summaries — full error detail
/// stays in the handler's tracing log and never reaches the client body.
pub fn from_gateway_error(err: &GatewayError) -> GeminiErrorResponse {
	let status = match err {
	GatewayError::InvalidRequest(_) | GatewayError::GuardrailInvalidAction => {
	google_status::INVALID_ARGUMENT
	}
	// Fail-closed ZDR (spec fail-closed-zdr-enforcement, Req 3.3): HTTP
	// status matches the OpenAI door (422 permanent / 503-429 transient)
	// while the envelope's `status` field carries the Google-RPC
	// equivalent; the code rides the message. The variant Display names
	// only the model and attested count — never provider names.
	GatewayError::ZdrUnsatisfiable { .. } => {
	let http = err.status_code().as_u16();
	let google_status = match http {
	429 => google_status::RESOURCE_EXHAUSTED,
	503 => google_status::UNAVAILABLE,
	_ => google_status::INVALID_ARGUMENT,
	};
	return error_response(
	http,
	google_status,
	format!("{} (code: zdr_unsatisfiable)", err),
	);
	}
GatewayError::Authentication(_) => google_status::UNAUTHENTICATED,
GatewayError::GuardrailPolicyViolation { .. } => google_status::PERMISSION_DENIED,
GatewayError::ContextCapacityExceeded { .. } => google_status::INVALID_ARGUMENT,
GatewayError::RateLimitExceeded(_) | GatewayError::SmartRoutingBudgetExceeded { .. } => {
google_status::RESOURCE_EXHAUSTED
}
GatewayError::TtfbTimeout(_)
| GatewayError::TotalTimeout(_)
| GatewayError::ChunkTimeout(_)
| GatewayError::CircuitBreakerOpen(_)
| GatewayError::GuardrailUnavailable(_) => google_status::UNAVAILABLE,
GatewayError::Provider { status_code, .. } => provider_google_status(*status_code),
GatewayError::AllProvidersFailed(_) => google_status::INTERNAL,
_ => google_status::INTERNAL,
};
error_response(http_status(status), status, client_message(status))
}

/// Generic, per-kind client-visible message: never embeds upstream error
/// detail (provider names, messages, URLs) which could leak topology or key
/// material; the full detail remains in the handler's tracing log.
fn client_message(google_status: &str) -> &'static str {
match google_status {
google_status::INVALID_ARGUMENT => "Invalid request.",
google_status::UNAUTHENTICATED => "Authentication failed.",
google_status::PERMISSION_DENIED => "Request blocked by policy.",
google_status::NOT_FOUND => "Requested resource was not found.",
google_status::RESOURCE_EXHAUSTED => "Rate limit exceeded.",
google_status::UNAVAILABLE | google_status::DEADLINE_EXCEEDED => "The service is temporarily unavailable.",
_ => "An internal server error occurred.",
}
}

/// Closest Google-RPC status for an upstream provider status code.
fn provider_google_status(status_code: Option<u16>) -> &'static str {
match status_code {
Some(401) => google_status::UNAUTHENTICATED,
Some(403) => google_status::PERMISSION_DENIED,
Some(404) => google_status::NOT_FOUND,
Some(429) => google_status::RESOURCE_EXHAUSTED,
Some(400..=499) => google_status::INVALID_ARGUMENT,
Some(502 | 503 | 504 | 529) => google_status::UNAVAILABLE,
Some(500..=599) => google_status::INTERNAL,
_ => google_status::INTERNAL,
}
}

/// Redact secret shapes from an error message before it reaches a client.
///
/// Delegates to the shared [`crate::security::redact::redact_secrets`]
/// helper so the Gemini surface and the log sinks can never drift apart.
fn redact(message: &str) -> String {
redact_secrets(message)
}

#[cfg(test)]
mod tests {
use super::*;
use crate::error::AggregatedError;

#[test]
fn every_google_status_maps_to_its_documented_http_status() {
assert_eq!(http_status(google_status::INVALID_ARGUMENT), 400);
assert_eq!(http_status(google_status::UNAUTHENTICATED), 401);
assert_eq!(http_status(google_status::PERMISSION_DENIED), 403);
assert_eq!(http_status(google_status::NOT_FOUND), 404);
assert_eq!(http_status(google_status::RESOURCE_EXHAUSTED), 429);
assert_eq!(http_status(google_status::INTERNAL), 500);
assert_eq!(http_status(google_status::UNAVAILABLE), 503);
assert_eq!(http_status(google_status::DEADLINE_EXCEEDED), 503);
}

#[test]
fn unknown_google_status_falls_back_to_500() {
assert_eq!(http_status("UNKNOWN"), 500);
assert_eq!(http_status("totally_unknown"), 500);
}

#[test]
fn error_response_serializes_to_documented_shape() {
let body = error_response(
http_status(google_status::RESOURCE_EXHAUSTED),
google_status::RESOURCE_EXHAUSTED,
"Slow down.",
);
let value = serde_json::to_value(&body).expect("serializable");
assert_eq!(value["error"]["code"], 429);
assert_eq!(value["error"]["status"], "RESOURCE_EXHAUSTED");
assert_eq!(value["error"]["message"], "Slow down.");
}

#[test]
fn gateway_error_authentication_maps_to_401_unauthenticated() {
let body = from_gateway_error(&GatewayError::Authentication("bad key".into()));
assert_eq!(body.error.status, google_status::UNAUTHENTICATED);
assert_eq!(body.error.code, 401);
}

#[test]
fn gateway_error_rate_limit_maps_to_429_resource_exhausted() {
let body = from_gateway_error(&GatewayError::RateLimitExceeded("provider-a".into()));
assert_eq!(body.error.status, google_status::RESOURCE_EXHAUSTED);
assert_eq!(body.error.code, 429);
}

#[test]
fn gateway_error_provider_500_maps_to_500_internal() {
let body = from_gateway_error(&GatewayError::Provider {
provider: "provider-a".into(),
message: "boom".into(),
status_code: Some(500),
});
assert_eq!(body.error.status, google_status::INTERNAL);
assert_eq!(body.error.code, 500);
}

#[test]
fn gateway_error_provider_404_maps_to_404_not_found() {
let body = from_gateway_error(&GatewayError::Provider {
provider: "provider-a".into(),
message: "no such model".into(),
status_code: Some(404),
});
assert_eq!(body.error.status, google_status::NOT_FOUND);
assert_eq!(body.error.code, 404);
}

#[test]
fn gateway_error_invalid_request_maps_to_400_invalid_argument() {
let body = from_gateway_error(&GatewayError::InvalidRequest("bad shape".into()));
assert_eq!(body.error.status, google_status::INVALID_ARGUMENT);
assert_eq!(body.error.code, 400);
}

#[test]
fn gateway_error_guardrail_policy_violation_maps_to_403_permission_denied() {
let body = from_gateway_error(&GatewayError::GuardrailPolicyViolation {
category: "test".into(),
});
assert_eq!(body.error.status, google_status::PERMISSION_DENIED);
assert_eq!(body.error.code, 403);
}

#[test]
fn gateway_error_context_capacity_maps_to_400_invalid_argument() {
let body = from_gateway_error(&GatewayError::ContextCapacityExceeded {
estimated_requirement: 500_000,
largest_supported_context: Some(128_000),
});
assert_eq!(body.error.status, google_status::INVALID_ARGUMENT);
assert_eq!(body.error.code, 400);
}

#[test]
fn gateway_error_timeout_and_circuit_breaker_map_to_503_unavailable() {
for err in [
GatewayError::TtfbTimeout(30),
GatewayError::TotalTimeout(60),
GatewayError::ChunkTimeout(10),
GatewayError::CircuitBreakerOpen("provider-a".into()),
GatewayError::GuardrailUnavailable("timeout".into()),
] {
let body = from_gateway_error(&err);
assert_eq!(body.error.status, google_status::UNAVAILABLE, "err: {err:?}");
assert_eq!(body.error.code, 503, "err: {err:?}");
}
}

#[test]
fn gateway_error_all_providers_failed_keeps_generic_message() {
let err = GatewayError::AllProvidersFailed(AggregatedError::new(vec![
crate::error::ProviderAttempt::new(
"provider-a".into(),
"model-x".into(),
"upstream exploded".into(),
Some(500),
),
]));
let body = from_gateway_error(&err);
assert_eq!(body.error.status, google_status::INTERNAL);
assert_eq!(body.error.code, 500);
assert_eq!(body.error.message, "An internal server error occurred.");
assert!(!body.error.message.contains("provider-a"));
}

#[test]
fn gateway_error_provider_status_matrix() {
let cases = [
(401u16, google_status::UNAUTHENTICATED),
(403, google_status::PERMISSION_DENIED),
(404, google_status::NOT_FOUND),
(429, google_status::RESOURCE_EXHAUSTED),
(422, google_status::INVALID_ARGUMENT),
(502, google_status::UNAVAILABLE),
(503, google_status::UNAVAILABLE),
(504, google_status::UNAVAILABLE),
(500, google_status::INTERNAL),
];
for (status, expected) in cases {
let body = from_gateway_error(&GatewayError::Provider {
provider: "p".into(),
message: "m".into(),
status_code: Some(status),
});
assert_eq!(body.error.status, expected, "status {status}");
assert_eq!(body.error.code, http_status(expected), "status {status}");
}
}

#[test]
fn translator_rejection_maps_to_400_invalid_argument() {
let body = from_translator_rejection("unsupported built-in tool: googleSearch");
assert_eq!(body.error.status, google_status::INVALID_ARGUMENT);
assert_eq!(body.error.code, 400);
assert_eq!(
body.error.message,
"unsupported built-in tool: googleSearch"
);
}

#[test]
fn key_material_is_redacted_from_messages() {
let err = GatewayError::Provider {
provider: "provider-a".into(),
message: "upstream https://alice:hunter2@provider.example/v1 rejected Bearer eyJabc.def sk-proj-KEY123_ AKIAIOSFODNN7EXAMPLE vk_SuperSecret9".into(),
status_code: Some(500),
};
let body = from_gateway_error(&err);
let message = &body.error.message;
assert_eq!(message, "An internal server error occurred.");
assert!(!message.contains("hunter2"));
assert!(!message.contains("eyJabc.def"));
assert!(!message.contains("sk-proj-KEY123_"));
assert!(!message.contains("AKIAIOSFODNN7EXAMPLE"));
assert!(!message.contains("vk_SuperSecret9"));
assert!(!message.contains("provider-a"));
}

#[test]
fn redact_covers_every_supported_shape() {
let redacted = redact(
"https://alice:super-secret@example.test/a Bearer tok123 secret-key-1234567890 \
sk-abcdef1234567890 AKIAIOSFODNN7EXAMPLE ghp_abcdefghijklmnop123 \
plain text stays",
);
assert!(!redacted.contains("super-secret"));
assert!(!redacted.contains("tok123"));
assert!(!redacted.contains("sk-abcdef1234567890"));
assert!(!redacted.contains("AKIAIOSFODNN7EXAMPLE"));
assert!(!redacted.contains("ghp_abcdefghijklmnop123"));
assert!(redacted.contains("plain text stays"));
}

#[test]
fn translator_rejection_redacts_secrets() {
let body =
from_translator_rejection("bad key sk-proj-SECRET1234567890ABCD AKIAIOSFODNN7EXAMPLE in field");
let message = &body.error.message;
assert!(!message.contains("sk-proj-SECRET1234567890ABCD"));
assert!(!message.contains("AKIAIOSFODNN7EXAMPLE"));
}
}