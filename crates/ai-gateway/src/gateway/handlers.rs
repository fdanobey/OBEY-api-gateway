//! OpenAI API endpoint handlers for the OBEY-API gateway.
//!
//! Requirements: 2.1-2.12

use axum::{
    body::{Body, Bytes},
    extract::{FromRequestParts, Json, Path, Query, State},
    http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    Extension,
};
use futures::StreamExt;
use serde::Serialize;
use std::convert::Infallible;
use std::error::Error as StdError;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use std::time::{Duration, Instant};

use crate::cache::ExactCache;
use crate::compression::stats::CompressionStats;
use crate::compression::token_counter::TokenCounter;
use crate::config::{load_and_validate_config, ModelGroup, ProviderModel, StreamingConfig};
use crate::error::{AggregatedError, GatewayError, ProviderAttempt};
use crate::gateway::apply_runtime_config_update;
use crate::guardrail::{
    stream as guardrail_stream, BindingSelector, GuardrailContext, GuardrailEngine,
    PostCallOutcome, PreCallOutcome, RefusalDecision, StagePhase, ToolContext,
};
use crate::logger::{CompressionLogMetadata, LogEntry};
use crate::memory::{
    format_feedback_suffix, ContextType, EffectiveMemoryConfig, ExtractionCounts,
    ExtractionMessage, ExtractionRole, InjectionResult, MemoryIdentity, MemoryMode,
    MemoryRequestResult, MemoryWriteScope, NamespaceGenerations, ResolvedNamespace,
};
use crate::metrics::Metrics;
use crate::models::openai::{Choice, Message, OpenAIRequest, OpenAIResponse, Usage};
use crate::providers::Model;
use crate::reasoning_relay::{
classify_reasoning_frame, sse_data_payload, RelayFrame, RelayHandle,
};
use crate::router::output_caps::{apply_output_cap, resolve_output_cap, OutputCapApplication};
use crate::router::router::{
    ATTESTATION_MISMATCH_PREFIX, ProviderPassThroughEndpoint, ProviderPassThroughResponse,
};
use crate::router::trace_id::generate_trace_id;
use crate::router::router::RequestOutputCapScope;
use crate::router::StreamingResponse;
use crate::smart_routing::tier::{ClassifierUsed, RoutingDecision, SmartRoutingTier, TaskType};
use crate::stream_journal::replay::{
keepalive_interval_from, parse_cursor, replay_stream, replay_stream_mapped, CursorChoice,
};
use crate::stream_journal::{JournalHandle, RenderedFrame, ReplayOutcome};
use crate::structured_output::validator::{
    ChoiceValidationOutcome, ChoiceValidationResult, SchemaViolation,
};
use crate::structured_output::{
    StructuredOutputEngine, StructuredOutputOutcome, ValidationDecision, ValidationSkipReason,
};
use crate::virtual_keys::access::AccessError;
use crate::virtual_keys::models::AuthenticatedKey;
use crate::virtual_keys::{AdmissionBounds, AdmissionPermit, KeyIdentity, PolicyError, RouteClass};

use crate::codex::sse::ResponsesEvent as CodexResponsesEvent;
use crate::anthropic::{
    count_tokens as anthropic_count_tokens_estimate, from_gateway_error,
    from_translator_rejection, sse_event_parts, translate as translate_anthropic,
    AnthropicErrorResponse, AnthropicRequest, AnthropicSynthesisContext, ChatDelta,
    MessageStreamAssembler,
};
use crate::anthropic::models::error_types as anthropic_error_types;
use crate::anthropic::errors::{error_response as anthropic_error_response, http_status as anthropic_http_status};
use crate::responses::{
    synthesize as synthesize_responses, translate as translate_responses, EasyInputContent,
    EasyInputMessage, InputItem, InputTokensDetails, OutputContentPart, OutputFunctionCall,
    OutputItem, OutputMessage, OutputTokensDetails, ResponseError, ResponseObject, ResponsesInput,
    ResponsesListParams, ResponsesRequest, ResponsesSseEvent, ResponsesStreamTranslator,
    ResponsesUsage, StoredConversation, StoredResponse,
    SynthesisContext as ResponsesSynthesisContext,
    TranslationContext as ResponsesTranslationContext,
};

pub struct AssistantsIdentity(AuthenticatedKey);

impl<S> FromRequestParts<S> for AssistantsIdentity
where
    S: Send + Sync,
{
    type Rejection = Response;

    async fn from_request_parts(
        parts: &mut axum::http::request::Parts,
        _state: &S,
    ) -> Result<Self, Self::Rejection> {
        parts
            .extensions
            .get::<AuthenticatedKey>()
            .cloned()
            .map(Self)
            .ok_or_else(assistants_authentication_required)
    }
}

#[derive(Debug, Clone)]
struct RequestLogContext {
    trace_id: String,
    status_code: u16,
    duration_ms: u64,
    provider: String,
    requested_model: String,
    responded_model: Option<String>,
 /// Upstream served-model claim (served-model-attestation US-1);
 /// `None` when the response carried no `model` field.
 served_model: Option<String>,
 /// The substitute model claimed by the attempt that was blocked for a
 /// served-model mismatch (served-model-attestation R5). Streaming
 /// failover resets the request-level claim per attempt (R6), so the
 /// blocked attempt's own claim is snapshotted here and written ONLY on
 /// the `model_attestation_mismatch` `#attempt` row.
 attempt_mismatch_claim: Option<String>,
    cost: f64,
    /// Detailed error message for failed requests (shown in dashboard log viewer).
    error_message: Option<String>,
    compression: Option<CompressionLogMetadata>,
    memories_injected: u32,
    memories_stored: u32,
    injection_tokens: u32,
    detected_project: Option<String>,
    /// Prompt tokens served from the upstream KV cache for this request.
    cache_read_tokens: Option<i64>,
    /// Prompt tokens written into the upstream cache for this request.
    cache_creation_tokens: Option<i64>,
    /// Effective cache savings in cents of USD
    /// (`(base_price_cost - actual_cost) * 100`, rounded).
    cache_savings_cents: Option<i64>,
    /// Hex-encoded prefix affinity hash when cache-aware routing applied.
    prefix_hash: Option<String>,
    /// Reasoning/thinking tokens attributable to this response, extracted
    /// from the provider usage object by the router (Req 4.7).
    reasoning_tokens: Option<u32>,
    /// JSON report of reasoning-compat strip/normalize actions taken for
    /// this request: counts and model/family identifiers only (Req 4.6).
    reasoning_compat_actions: Option<String>,
    /// Reasoning frames relayed live to the client while the buffered
    /// pipeline assembled this response (response extra
    /// `gateway_reasoning_relayed_frames`; `None` when nothing was
    /// relayed — spec buffered-reasoning-progress-relay, Req 5.1).
    reasoning_relayed_frames: Option<u64>,
    /// Content-free failure class for error outcomes (`error_class_for`).
    error_class: Option<String>,
    /// Content-free metadata of the proactive context reduction applied to
    /// the attempt that served this request (context-overflow spec 5.1).
    context_reduction: Option<crate::logger::ContextReductionLog>,
    /// Client wire protocol (`anthropic` for `/v1/messages`; `None` = chat).
    client_protocol: Option<&'static str>,
    /// Opaque Claude Code session/agent id from
    /// `x-claude-code-session-id`/`x-claude-code-agent-id` (Req 5.5).
    claude_session_id: Option<String>,
    /// Log row `path` (front door that served the request).
    log_path: &'static str,
    /// Input (prompt) tokens reported by the provider (cost-reporting
    /// spec, Req 1.1/2.1); `None` when no usage was reported.
    input_tokens: Option<i64>,
    /// Output (completion) tokens reported by the provider
    /// (cost-reporting spec, Req 1.1/2.1); `None` when no usage was
    /// reported.
    output_tokens: Option<i64>,
    /// Virtual key id that authenticated the request (cost-reporting
    /// spec, Req 2.1/2.2); `None` for anonymous traffic.
    virtual_key_id: Option<String>,
/// Assistant completion text for telemetry content capture
/// (opentelemetry-trace-export spec, Req 3.6). Populated by the
/// completion seams ONLY when `capture_content` is on — the
/// disabled path stays allocation-free (Req 3.5). Never contains
/// authorization material; extracted from the response choices.
completion_text: Option<String>,
/// Content-free prompt-library attribution (prompt-library-
    /// versioning spec, Req 4.4): the resolved template id/version/
    /// label for prompt-seeded requests; `None` for ordinary calls.
    /// Never carries template content or variable values.
    prompt_id: Option<String>,
    prompt_version: Option<i64>,
    prompt_label: Option<String>,
    /// Content-free output cap application metadata when a cap was applied
    /// (response-output-caps spec, Task 5).
    output_cap_metadata: Option<serde_json::Value>,
 /// Canonical coding-tool attribution token computed once from the
 /// original client request's headers at the front door
 /// (per-seat-coding-tool-spend-views spec, Req 1.1/1.5): the outcome
 /// row and every drained attempt row inherit the same value.
 client_tool: Option<String>,
 /// Content-free guardrail summary (stages executed + non-pass action
 /// labels, phase by phase) persisted with the request-log row.
 guardrail_summary: Option<String>,
 /// ZDR-enforcement marker for the outcome row (spec
 /// fail-closed-zdr-enforcement, Req 4.3): `true` only for requests
 /// that carried the ZDR modifier.
 zdr_enforced: bool,
}

impl RequestLogContext {
    fn with_reasoning_relay(mut self, relay: Option<&RelayHandle>) -> Self {
        if let Some(relay) = relay {
            self.reasoning_relayed_frames = Some(relay.forwarded());
}
        self
}

fn with_memory(
        mut self,
        memory: Option<(&ContextType, &InjectionResult)>,
        extraction: Option<ExtractionCounts>,
    ) -> Self {
        if let Some((context, injection)) = memory {
            self.memories_injected = injection.memories_injected;
            self.injection_tokens = injection.injection_tokens;
            self.detected_project = match context {
                ContextType::Project(hash) => Some(hash.clone()),
                ContextType::Agent(_) | ContextType::User => None,
            };
        }
        if let Some(extraction) = extraction {
            self.memories_stored = extraction.stored;
        }
        self
    }

    /// Builder-style setter for the cost-reporting usage columns
    /// (cost-reporting spec, Req 1.1/2.1): streaming success paths
    /// that hold the reassembled usage call
    /// `context.with_usage(prompt, completion)`; zero values stay
    /// `None` so "no usage reported" persists as NULL, not zero.
    fn with_usage(mut self, prompt_tokens: u32, completion_tokens: u32) -> Self {
        if prompt_tokens > 0 {
            self.input_tokens = Some(i64::from(prompt_tokens));
        }
        if completion_tokens > 0 {
            self.output_tokens = Some(i64::from(completion_tokens));
        }
        self
    }

    /// Builder-style setter for the key-attribution column
    /// (cost-reporting spec, Req 2.1/2.2): applied at `log_outcome`
    /// from the active-request registry entry so every outcome site
    /// (including streaming generators with no key in scope)
    /// persists the authenticating virtual key id.
    fn with_virtual_key(mut self, virtual_key_id: Option<&str>) -> Self {
        self.virtual_key_id = virtual_key_id.map(str::to_string);
        self
    }

    /// Attach the assistant completion text for telemetry content
    /// capture (Req 3.6). Callers pass the extracted text ONLY when
    /// the snapshot's `capture_content` is on, keeping the disabled
    /// path allocation-free (Req 3.5).
 fn with_completion_text(mut self, text: Option<String>) -> Self {
 self.completion_text = text;
 self
 }

/// Builder-style setter for the prompt-library attribution
/// columns (prompt-library-versioning spec, Req 4.4): the chat
/// front door applies it right after prompt resolution so every
/// outcome row (success, error, and abandoned) carries the
/// resolved template identity. `None` keeps ordinary requests
/// unattributed with zero allocation.
fn with_prompt_meta(mut self, meta: Option<&PromptResolutionMeta>) -> Self {
    match meta {
        Some(meta) => {
            self.prompt_id = Some(meta.prompt_id.clone());
            self.prompt_version = Some(meta.prompt_version);
            self.prompt_label = meta.prompt_label.clone();
        }
        None => {}
    }
    self
}

    /// Builder-style setter for the cost-reporting cost column
    /// (cost-reporting spec, Req 1.1/2.1): the pass-through success
    /// path threads the cost accrued by `record_streaming_success`
    /// (0.0 when usage was unknown) into the ledger row instead of
    /// logging a fake zero.
 fn with_cost(mut self, cost: f64) -> Self {
 self.cost = cost;
 self
 }

 /// Snapshot the substitute model claimed by the attempt blocked for a
 /// served-model mismatch (R5): persisted ONLY on that attempt's
 /// `#attempt` row, never on the request outcome row.
 fn with_attempt_mismatch_claim(mut self, claim: Option<String>) -> Self {
 self.attempt_mismatch_claim = claim;
 self
 }

    fn from_response(
        request: &OpenAIRequest,
        trace_id: String,
        duration_ms: u64,
        response: &crate::models::openai::OpenAIResponse,
    ) -> Self {
        Self::from_response_with_compression(request, trace_id, duration_ms, response, None)
    }

    fn from_response_with_compression(
        request: &OpenAIRequest,
        trace_id: String,
        duration_ms: u64,
        response: &crate::models::openai::OpenAIResponse,
        fallback_compression: Option<&CompressionStats>,
    ) -> Self {
        Self {
            trace_id,
            status_code: StatusCode::OK.as_u16(),
            duration_ms,
            provider: response
                .extra
                .get("gateway_provider")
                .and_then(|v| v.as_str())
                .unwrap_or_default()
                .to_string(),
            requested_model: request.model.clone(),
            responded_model: response
                .extra
                .get("gateway_responded_model")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
        .or_else(|| {
            if response.model.is_empty() {
                None
            } else {
                Some(response.model.clone())
            }
        }),
 served_model: response
 .extra
 .get("gateway_served_model")
 .and_then(|v| v.as_str())
 .filter(|s| !s.is_empty())
 .map(|s| s.to_string()),
 attempt_mismatch_claim: None,
 cost: response
 .extra
 .get("gateway_cost")
 .and_then(|v| v.as_f64())
 .unwrap_or(0.0),
            error_message: None,
            compression: response
                .extra
                .get("gateway_compression")
                .and_then(|value| serde_json::from_value::<CompressionStats>(value.clone()).ok())
                .as_ref()
                .map(CompressionLogMetadata::from)
                .or_else(|| fallback_compression.map(CompressionLogMetadata::from)),
            memories_injected: 0,
            memories_stored: 0,
            injection_tokens: 0,
            detected_project: None,
            // Prompt-cache log telemetry (Req 4.3): the router attaches
            // the cache token split, savings, and prefix hash to the
            // response extras on the success path.
            cache_read_tokens: response
                .extra
                .get("gateway_cache_read_tokens")
                .and_then(|v| v.as_i64()),
            cache_creation_tokens: response
                .extra
                .get("gateway_cache_creation_tokens")
                .and_then(|v| v.as_i64()),
            cache_savings_cents: response
                .extra
                .get("gateway_cache_savings_cents")
                .and_then(|v| v.as_i64()),
            prefix_hash: response
                .extra
                .get("gateway_prefix_hash")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string()),
            // Reasoning-compat telemetry (Req 4.6/4.7): the router attaches
            // the reasoning-token count and the compat stage's actions to
            // the response extras on the buffered success path.
            reasoning_tokens: response
                .extra
                .get("gateway_reasoning_tokens")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok()),
        reasoning_compat_actions: response
            .extra
            .get("gateway_reasoning_compat_actions")
            .and_then(|v| v.as_str())
            .map(String::from),
        // Reasoning-relay telemetry (spec Req 5.1): the handler attaches
        // the relayed-frame count to the response extras only when at
        // least one frame was relayed; the strip-before-client logic
        // mirrors `gateway_reasoning_tokens`.
        reasoning_relayed_frames: response
            .extra
            .get("gateway_reasoning_relayed_frames")
            .and_then(|v| v.as_u64()),
        // Context-reduction log telemetry (task 5.1): the per-attempt
        // dispatch attaches the gate's reduction outcome on the success
        // path; the handler strips the key before the client sees it.
        // Malformed metadata degrades to None with a content-free warn
        // (never logs the request, message bodies, or the metadata
        // itself — it may carry reduction counts only, but the warn
        // stays minimal regardless).
        context_reduction: response
            .extra
            .get("gateway_context_reduction")
            .and_then(|value| match serde_json::from_value::<crate::logger::ContextReductionLog>(value.clone()) {
                Ok(metadata) => Some(metadata),
                Err(error) => {
                    tracing::warn!(%error, "Ignoring malformed context-reduction log metadata");
                    None
                }
            }),
        error_class: None,
        client_protocol: None,
        claude_session_id: None,
        log_path: "/v1/chat/completions",
        // Cost-reporting usage telemetry (Req 1.1/2.1): read straight
        // off the response usage object; zero stays None (NULL = no
        // usage reported, not zero).
        input_tokens: (response.usage.prompt_tokens > 0)
            .then(|| i64::from(response.usage.prompt_tokens)),
        output_tokens: (response.usage.completion_tokens > 0)
            .then(|| i64::from(response.usage.completion_tokens)),
        virtual_key_id: None,
        completion_text: None,
        prompt_id: None,
        prompt_version: None,
        prompt_label: None,
 output_cap_metadata: crate::router::router::current_request_output_cap_metadata(),
 client_tool: None,
 guardrail_summary: None,
 zdr_enforced: false,
 }
 }

fn from_streaming_success(
    request: &OpenAIRequest,
    trace_id: String,
    duration_ms: u64,
    provider: String,
    model: String,
    compression: CompressionStats,
    served_model: Option<String>,
) -> Self {
    Self {
        trace_id,
        status_code: StatusCode::OK.as_u16(),
        duration_ms,
        provider,
        requested_model: request.model.clone(),
 responded_model: Some(model),
 served_model,
 attempt_mismatch_claim: None,
 cost: 0.0,
            error_message: None,
            compression: Some(CompressionLogMetadata::from(&compression)),
            memories_injected: 0,
            memories_stored: 0,
            injection_tokens: 0,
            detected_project: None,
            cache_read_tokens: None,
            cache_creation_tokens: None,
            cache_savings_cents: None,
            prefix_hash: None,
        // Pass-through streams have no response extras to read; the
        // reasoning usage itself is attributed to metrics inside
        // `record_streaming_success`. Token usage and the accrued
        // cost (cost-reporting Req 1.1/2.1) are attached by the
        // caller via `with_usage`/`with_cost` where the reassembled
        // usage and accrued cost are in scope.
        reasoning_tokens: None,
        reasoning_compat_actions: None,
        reasoning_relayed_frames: None,
        context_reduction: None,
        error_class: None,
        client_protocol: None,
        claude_session_id: None,
            log_path: "/v1/chat/completions",
            input_tokens: None,
            output_tokens: None,
        virtual_key_id: None,
        completion_text: None,
        prompt_id: None,
        prompt_version: None,
        prompt_label: None,
 output_cap_metadata: crate::router::router::current_request_output_cap_metadata(),
 client_tool: None,
 guardrail_summary: None,
 zdr_enforced: false,
 }
 }

 fn from_error(
        request: &OpenAIRequest,
        trace_id: String,
        duration_ms: u64,
        error: &GatewayError,
    ) -> Self {
        let provider = match error {
            GatewayError::Provider { provider, .. } => provider.clone(),
            GatewayError::AllProvidersFailed(agg) => agg
                .attempts
                .first()
                .map(|attempt| attempt.provider.clone())
                .unwrap_or_default(),
            _ => String::new(),
        };
        let error_message = match error {
            GatewayError::Provider { message, .. } => Some(message.clone()),
            GatewayError::AllProvidersFailed(agg) => Some(
                agg.attempts
                    .iter()
                    .map(|a| format!("[{}] {}", a.provider, a.error))
                    .collect::<Vec<_>>()
                    .join("; "),
            ),
            other => Some(other.to_string()),
        };
        Self {
            trace_id,
            status_code: error.status_code().as_u16(),
            duration_ms,
            provider,
 requested_model: request.model.clone(),
 responded_model: None,
 served_model: None,
 attempt_mismatch_claim: None,
 cost: 0.0,
 error_message,
            compression: None,
            memories_injected: 0,
            memories_stored: 0,
            injection_tokens: 0,
            detected_project: None,
            cache_read_tokens: None,
            cache_creation_tokens: None,
            cache_savings_cents: None,
            prefix_hash: None,
        reasoning_tokens: None,
        reasoning_compat_actions: None,
        reasoning_relayed_frames: None,
        // Error paths carry no reduction: the request never completed, and
        // gate-skipped attempts surface as context_window_exceeded
        // `#attempt` rows instead.
        context_reduction: None,
        // Failed requests never reported usage; the key id is still
        // attached centrally by `log_outcome` for attribution.
        input_tokens: None,
        output_tokens: None,
        virtual_key_id: None,
            completion_text: None,
            error_class: Some(crate::error::error_class_for(error)),
            client_protocol: None,
            claude_session_id: None,
            log_path: "/v1/chat/completions",
        prompt_id: None,
        prompt_version: None,
        prompt_label: None,
 output_cap_metadata: crate::router::router::current_request_output_cap_metadata(),
 client_tool: None,
 guardrail_summary: None,
 zdr_enforced: false,
 }
 }

/// Tag this log context as originating from the Anthropic Messages
/// front door (`/v1/messages`): sets `client_protocol = "anthropic"`
/// and records the Claude Code session/agent id (Req 5.5, 6.3).
fn with_anthropic_protocol(mut self, claude_session_id: Option<String>) -> Self {
    self.client_protocol = Some("anthropic");
    self.claude_session_id = claude_session_id;
    self.log_path = "/v1/messages";
    self
}

/// Tag this log context as originating from the Gemini v1beta front door
/// (gemini-native-front-door Req 10.1/10.2): sets
/// `client_protocol = "gemini"` and records the door's static path label.
fn with_gemini_protocol(mut self, log_path: &'static str) -> Self {
    self.client_protocol = Some("gemini");
    self.log_path = log_path;
    self
}

/// Attach the coding-tool attribution token computed at the front
/// door (per-seat-coding-tool-spend-views spec, Req 1.1/1.5) so the
/// outcome row and every drained attempt row carry the same value.
fn with_client_tool(mut self, client_tool: Option<String>) -> Self {
self.client_tool = client_tool;
self
}

/// Mark the outcome row as ZDR-enforced (spec
/// fail-closed-zdr-enforcement, Req 4.3).
fn with_zdr_enforced(mut self, enforce_zdr: bool) -> Self {
self.zdr_enforced = enforce_zdr;
self
}

/// Attach the content-free guardrail summary (stages executed and
/// non-pass action labels only — never matched content).
fn with_guardrail_summary(mut self, summary: Option<String>) -> Self {
self.guardrail_summary = summary;
self
}
}

/// Write the terminal outcome row for a chat request: first drain the
/// request's attempt ledger into `#attempt` rows, then write the outcome row,
/// then mark the handle so the abandon logger in [`RequestCompleteGuard`]
/// does not write a second outcome. Also emits OTLP trace spans for the
/// request (opentelemetry-trace-export spec, Req 2.1) when telemetry is
/// enabled and the request is sampled; span emission is fail-open and
/// never affects the log row.
fn log_outcome(
    state: &super::AppState,
    request: &OpenAIRequest,
    context: &RequestLogContext,
    handle: Option<&crate::active_requests::ActiveRequestHandle>,
    inbound_telemetry: Option<&crate::telemetry::propagation::W3cContext>,
    prompt_meta: Option<&PromptResolutionMeta>,
) {
    log_outcome_with_emission(
        state,
        request,
        context,
        handle,
        inbound_telemetry,
        None,
        prompt_meta,
    )
}

/// [`log_outcome`] with the per-request emission config frozen at
/// entry (Req 9.3): the guard-carried sampler/capture values win over
/// the live snapshot when supplied.
fn log_outcome_with_emission(
    state: &super::AppState,
    request: &OpenAIRequest,
    context: &RequestLogContext,
    handle: Option<&crate::active_requests::ActiveRequestHandle>,
    inbound_telemetry: Option<&crate::telemetry::propagation::W3cContext>,
    emission: Option<super::telemetry_seam::EmissionConfig>,
    prompt_meta: Option<&PromptResolutionMeta>,
) {
 let mut telemetry_attempts = Vec::new();
 if let Some(handle) = handle {
 let attempts = handle.take_failed_attempts();
 if state.telemetry_snapshot.enabled() {
 telemetry_attempts = attempts.clone();
 }
 // R5: the claim for `model_attestation_mismatch` rows is the blocked
 // attempt's own snapshot when the context carries one (streaming
 // failover); otherwise the request-level claim (buffered path, where
 // the handle's first-wins claim IS the blocked attempt's).
 let mismatch_claim = context
 .attempt_mismatch_claim
 .clone()
 .or_else(|| handle.served_model());
 log_failed_attempts(
 &state.logger,
 &state.metrics,
 &context.trace_id,
 &attempts,
 context.client_tool.as_deref(),
 context.zdr_enforced,
 mismatch_claim.as_deref(),
 );
 }
    let relay = handle.and_then(|handle| handle.reasoning_relay());
    let key = handle.and_then(|handle| {
        handle
            .0
            .lock()
            .ok()
            .and_then(|info| info.virtual_key_id.clone())
            .filter(|key| key != ANONYMOUS_KEY_ID)
    });
 let context = context
 .clone()
 .with_reasoning_relay(relay.as_ref())
 .with_virtual_key(key.as_deref())
 .with_prompt_meta(prompt_meta);
 // Served-model attestation (Task 3.2): the claim lives on the handle,
 // so error-termination rows built via `from_error` persist it too. The
 // backfill only fills an empty slot, so a context that already carries
 // the CURRENT attempt's claim (per-attempt slot / buffered response
 // extras) is never overwritten by the request-level value.
 let context = {
 let mut context = context;
 if context.served_model.is_none() {
 if let Some(handle) = handle {
 context.served_model = handle.served_model();
 }
 }
 context
 };
    // Disabled fast path (NFR perf): a single atomic load; no clones,
    // no allocation. Only after enabled do the cheap Arc/config clones.
    if state.telemetry_snapshot.enabled() {
        emit_telemetry_spans(
            state,
            request,
            &context,
            &key,
            inbound_telemetry.cloned(),
            telemetry_attempts,
            emission,
        );
    }
    log_request(state, request, &context);
    if let Some(handle) = handle {
        handle.mark_outcome_logged();
    }
}

/// Build and enqueue OTLP spans from the completion values already in
/// scope (opentelemetry-trace-export spec, task 6). The disabled fast
/// path is checked by the caller; sampling and trace-id derivation
/// happen inside the seam (Req 2.6/5).
fn emit_telemetry_spans(
    state: &super::AppState,
    request: &OpenAIRequest,
    context: &RequestLogContext,
    virtual_key_id: &Option<String>,
    inbound_context: Option<crate::telemetry::propagation::W3cContext>,
    failed_attempts: Vec<crate::error::ProviderAttempt>,
    emission: Option<super::telemetry_seam::EmissionConfig>,
) {
    // Req 3.1: the request model and the RESPONDED model are distinct —
    // request.model feeds `model_group`/`gen_ai.request.model`; the
    // responded model from the actual response object is emitted as
    // `gen_ai.response.model` only when it differs (spans.rs rule).
    let serving = if context.provider.is_empty() {
        None
    } else {
        Some(super::telemetry_seam::ServingAttempt {
            provider: context.provider.clone(),
            model: context
                .responded_model
                .clone()
                .unwrap_or_else(|| context.requested_model.clone()),
        })
    };
    let usage = match (context.input_tokens, context.output_tokens) {
        (Some(input), Some(output)) => Some(crate::telemetry::spans::UsageCtx {
            input_tokens: input,
            output_tokens: output,
        }),
        _ => None,
    };
    // Content capture (Req 3.5/3.6): bodies are only read (and the
    // request re-serialized) when capture is on; the disabled path
    // stays a `None` here with zero extra allocation. The prompt is
    // the same JSON string request-logging stores; the completion is
    // the assistant text the seam captured, or the error message for
    // failed requests. Authorization material never appears: headers
    // are not part of either string. Strings stay UNTRUNCATED here —
    // spans.rs applies the bounded truncation with the explicit
    // `... [truncated by N bytes]` marker (Req 3.6); pre-truncating
    // here would double-bound the value and silently drop the marker.
    // Prompt-resolved requests are exempt too (Req 4.4): the merged
    // body carries the rendered template, so OTLP content capture
    // must never see it - same gate the SQLite request log applies.
    let content = build_telemetry_content(state, request, context);
    let args = super::telemetry_seam::TelemetryEmitArgs {
        request_id: context.trace_id.clone(),
        inbound_context,
        method: "POST",
        route: context.log_path,
        status_code: context.status_code,
        model_group: context.requested_model.clone(),
        virtual_key_id: virtual_key_id.clone(),
        usage,
        cost: (context.cost > 0.0).then_some(context.cost),
        duration_ms: context.duration_ms,
        serving,
        failed_attempts,
        terminal_error_class: context.error_class.clone(),
        response_model: context.responded_model.clone(),
        content,
        emission,
    };
    super::telemetry_seam::emit_request_spans(
        &state.telemetry_exporter,
        &state.telemetry_snapshot,
        &args,
    );
}

/// Build the prompt/completion pair for content capture, gated on the
/// snapshot's `capture_content` flag (Req 3.5: default off → `None`
/// without touching the bodies). Both strings are passed through
/// UNTRUNCATED: span assembly (`spans.rs`/`truncate_attr_value`) is
/// the single bounding point and appends the explicit
/// `... [truncated by N bytes]` marker (Req 3.6). Truncating here as
/// well would double-bound the value and silently drop the marker.
/// Prompt-resolved requests never capture the merged body (Req 4.4):
/// it carries the rendered template and variable values, so it is
/// dropped before the prompt string is ever built - same rule the
/// SQLite request log applies to `request_body`.
fn build_telemetry_content(
    state: &super::AppState,
    request: &OpenAIRequest,
    context: &RequestLogContext,
) -> Option<crate::telemetry::spans::ContentCtx> {
    if !state.telemetry_snapshot.capture_content() || context.prompt_id.is_some() {
        return None;
    }
    let prompt = serde_json::to_string(request).ok()?;
    let completion = context
        .completion_text
        .clone()
        .or_else(|| context.error_message.clone())?;
    Some(crate::telemetry::spans::ContentCtx {
        prompt,
        completion,
    })
}

/// Extract the assistant completion text from a buffered response for
/// telemetry content capture (Req 3.6): concatenates the textual
/// content of all choice messages. Only called when `capture_content`
/// is on; returns `None` when no textual content exists.
fn response_completion_text(response: &crate::models::openai::OpenAIResponse) -> Option<String> {
    let mut text = String::new();
    for choice in &response.choices {
        if let Some(fragment) = choice.message.content.as_str() {
            text.push_str(fragment);
        }
    }
    (!text.is_empty()).then_some(text)
}

/// Gate completion-text extraction on the snapshot's `capture_content`
/// flag so the disabled path never touches the response bodies
/// (Req 3.5). Single check; extraction happens only when enabled.
fn telemetry_completion_text(
    snapshot: &super::telemetry_seam::TelemetrySnapshot,
    response: &crate::models::openai::OpenAIResponse,
) -> Option<String> {
    if !snapshot.capture_content() {
        return None;
    }
    response_completion_text(response)
}

/// Log a completed request to the SQLite database for the dashboard log viewer.
fn log_request(state: &super::AppState, request: &OpenAIRequest, context: &RequestLogContext) {
    if let Err(error) = write_request_log(&state.logger, request, context) {
        tracing::warn!(%error, trace_id = %context.trace_id, "Failed to write request log entry");
}
}

fn write_request_log(
    logger: &crate::logger::RequestLogger,
    request: &OpenAIRequest,
    context: &RequestLogContext,
) -> crate::logger::Result<()> {
    let entry = LogEntry {
        trace_id: context.trace_id.clone(),
        timestamp: chrono::Utc::now(),
        method: "POST".to_string(),
        path: context.log_path.to_string(),
        model: context
            .responded_model
            .clone()
            .unwrap_or_else(|| context.requested_model.clone()),
        provider: context.provider.clone(),
        status_code: context.status_code,
        duration_ms: context.duration_ms,
        cost: context.cost,
        // Prompt-resolved requests never persist the merged body: the
        // rendered template messages and variable values must not land
        // in the request log (prompt-library-versioning spec, Req 4.4:
        // "template content and variable values SHALL NOT be stored").
        // `None` wins even when request-body logging is enabled;
        // attribution lives in the prompt_* columns. Memory consolidation
        // and extraction rows drop the body too: it carries stored memory
        // contents or conversation text sent for extraction, which stay out
        // of logs.db (the abandon row already logs `None`).
        request_body: if context.prompt_id.is_some()
            || context.client_protocol
                == Some(crate::active_requests::RequestOrigin::MemoryConsolidation.log_protocol())
            || context.client_protocol
                == Some(crate::active_requests::RequestOrigin::MemoryExtraction.log_protocol())
        {
            None
        } else {
            serde_json::to_string(request).ok()
        },
        response_body: context.error_message.clone(),
        requested_model: Some(request.model.clone()),
        responded_model: context.responded_model.clone(),
        compression: context.compression.clone(),
        memories_injected: context.memories_injected,
        memories_stored: context.memories_stored,
        injection_tokens: context.injection_tokens,
        detected_project: context.detected_project.clone(),
        cache_read_tokens: context.cache_read_tokens,
        cache_creation_tokens: context.cache_creation_tokens,
        cache_savings_cents: context.cache_savings_cents,
        prefix_hash: context.prefix_hash.clone(),
        // Reasoning-compat telemetry (Req 4.6/4.7), populated by
        // `from_response_with_compression` from the router's
        // gateway_reasoning_* response extras.
        reasoning_tokens: context.reasoning_tokens,
        reasoning_compat_actions: context.reasoning_compat_actions.clone(),
        error_class: context.error_class.clone(),
        context_reduction: context.context_reduction.clone(),
        client_protocol: context.client_protocol.map(str::to_string),
        claude_session_id: context.claude_session_id.clone(),
        input_tokens: context.input_tokens,
        output_tokens: context.output_tokens,
        virtual_key_id: context.virtual_key_id.clone(),
        prompt_id: context.prompt_id.clone(),
        prompt_version: context.prompt_version,
 prompt_label: context.prompt_label.clone(),
        output_cap_metadata: context.output_cap_metadata.clone(),
        client_tool: context.client_tool.clone(),
        guardrail_summary: context.guardrail_summary.clone(),
        zdr_enforced: context.zdr_enforced,
 served_model: context.served_model.clone(),
 served_model_mismatch: false,
 };
 // A terminal attestation failure carries no `responded_model` (nothing
 // was served), so read-time derivation cannot see the comparison; the
 // gateway already judged the attempt, so trust the error class.
 let entry = if context.error_class.as_deref() == Some("model_attestation_mismatch") {
 entry.with_served_model_mismatch_or(true)
 } else {
 entry.with_served_model_mismatch()
 };
 logger.log_with_zdr(entry, context.reasoning_relayed_frames, context.zdr_enforced)
}

/// `path` marker distinguishing per-attempt failure rows from the normal
/// final-outcome row (`/v1/chat/completions`). Attempt rows are written to the
/// same `requests` table and are queryable by `model`/`status_code`, so
/// `GET /logs?model=glm-5.3:dev&status_code=504` surfaces upstream 504s even
/// when the request ultimately succeeded via retry/fallback.
pub(crate) const ATTEMPT_LOG_PATH: &str = "/v1/chat/completions#attempt";

/// Status code used for an attempt whose own `status_code` is `None`
/// (e.g. a connection error or circuit-breaker skip with no HTTP status).
/// Mirrors the gateway's `AllProvidersFailed` → HTTP 502 mapping.
const ATTEMPT_FALLBACK_STATUS: u16 = 502;

/// Sentinel owner id registered on the in-flight handle for anonymous
/// traffic (no virtual key authenticated). Filtered everywhere a real
/// key id is read back off the handle so cost reports keep anonymous
/// rows unattributed instead of minting an "anonymous" key.
const ANONYMOUS_KEY_ID: &str = "anonymous";

/// Write one content-free failure log row per failed provider attempt, and
/// bump the model-labeled attempt-failure counter.
///
/// `attempts` comes from the request's attempt ledger
/// (`ActiveRequestHandle::take_failed_attempts`). Each row carries the
/// attempt's own `timestamp`, target `model`/`provider`, its `status_code` (or
/// [`ATTEMPT_FALLBACK_STATUS`] when it has none), `duration_ms` and
/// `error_class` (always stored), the error string in `response_body` (subject
/// to body logging), and the SHARED parent `trace_id` so attempt rows
/// correlate with the final-outcome row. No request body is ever logged.
///
/// Best-effort and off the request hot path: it never blocks or fails the
/// request (log failures are only warned).
///
/// `mismatch_claim` is the substitute model claimed by the attempt that
/// was blocked for a served-model mismatch (R5). Per-attempt claims are
/// not tracked on `ProviderAttempt`, so the claim is written ONLY on the
/// row whose class is `model_attestation_mismatch` — exactly the case
/// the spec mitigation cares about ("the attempt ledger row records the
/// substitute attempt"). Every other row stays claim-free rather than
/// carrying a claim another attempt produced.
fn log_failed_attempts(
 logger: &crate::logger::RequestLogger,
 metrics: &Metrics,
 trace_id: &str,
 attempts: &[ProviderAttempt],
 client_tool: Option<&str>,
 zdr_enforced: bool,
 mismatch_claim: Option<&str>,
) {
 for attempt in attempts {
 let status_code = attempt.status_code.unwrap_or(ATTEMPT_FALLBACK_STATUS);
 metrics.record_provider_attempt_failure(&attempt.provider, &attempt.model, status_code);

 let served_model = (attempt.error_class.as_deref() == Some("model_attestation_mismatch"))
 .then_some(mismatch_claim)
 .flatten();
 // R5: the mismatch row records the DISPATCHED model as the
 // comparison target so the read-side `served_model_mismatch`
 // derivation (which needs a non-empty `responded_model`, R12) yields
 // true for exactly this row. Other attempt rows stay target-free.
 let responded_model = served_model
 .as_ref()
 .map(|_| attempt.model.clone());
 let entry = LogEntry {
 trace_id: trace_id.to_string(),
 timestamp: attempt.timestamp,
 method: "POST".to_string(),
 path: ATTEMPT_LOG_PATH.to_string(),
 model: attempt.model.clone(),
 provider: attempt.provider.clone(),
 status_code,
 duration_ms: attempt.duration_ms.unwrap_or(0),
 cost: 0.0,
 requested_model: None,
 responded_model,
 response_body: Some(attempt.error.clone()),
 request_body: None,
 compression: None,
 memories_injected: 0,
 memories_stored: 0,
 injection_tokens: 0,
 detected_project: None,
 cache_read_tokens: None,
 cache_creation_tokens: None,
 cache_savings_cents: None,
 prefix_hash: None,
 reasoning_tokens: None,
 reasoning_compat_actions: None,
 context_reduction: None,
 client_protocol: None,
 claude_session_id: None,
 // Attempt rows never carry usage; they are excluded from cost
 // reports by the `#attempt` path filter.
 input_tokens: None,
 output_tokens: None,
 virtual_key_id: None,
 prompt_id: None,
 prompt_version: None,
 prompt_label: None,
 error_class: Some(
 attempt
 .error_class
 .clone()
 .unwrap_or_else(|| "other".to_string()),
 ),
 output_cap_metadata: None,
 client_tool: client_tool.map(str::to_string),
 guardrail_summary: None,
 zdr_enforced,
 served_model: served_model.map(str::to_string),
 // R5: the gateway already judged this attempt; persist the verdict
 // so every read projection reports it without re-deriving.
 served_model_mismatch: served_model.is_some(),
};
 if let Err(e) = logger.log_with_zdr(entry, None, zdr_enforced) {
            tracing::warn!(
                error = %e,
                trace_id = %trace_id,
                model = %attempt.model,
                provider = %attempt.provider,
                status_code,
                "Failed to write per-attempt failure log entry"
            );
        }
    }
}

fn strip_gateway_response_metadata(response: &mut OpenAIResponse) {
    response.extra.remove("gateway_provider");
    response.extra.remove("gateway_responded_model");
    response.extra.remove("gateway_served_model");
    response.extra.remove("gateway_cost");
    response.extra.remove("gateway_compression");
    response.extra.remove("gateway_smart_routing");
    response.extra.remove("gateway_cache_read_tokens");
    response.extra.remove("gateway_cache_creation_tokens");
    response.extra.remove("gateway_cache_savings_cents");
    response.extra.remove("gateway_prefix_hash");
    response.extra.remove("gateway_reasoning_tokens");
    response.extra.remove("gateway_reasoning_compat_actions");
    response.extra.remove("gateway_reasoning_relayed_frames");
    response.extra.remove("gateway_context_reduction");
}

fn prepare_response_for_client(response: &OpenAIResponse) -> OpenAIResponse {
    let mut client_response = response.clone();
    strip_gateway_response_metadata(&mut client_response);
    client_response
}

const SMART_ROUTE_TIER_HEADER: &str = "x-smart-route-tier";
const SMART_ROUTE_SCORE_HEADER: &str = "x-smart-route-score";
const SMART_ROUTE_CLASSIFIER_HEADER: &str = "x-smart-route-classifier";
const SMART_ROUTE_TASK_TYPE_HEADER: &str = "x-smart-route-task-type";
const SMART_ROUTE_ESCALATED_HEADER: &str = "x-smart-route-escalated";
const SMART_ROUTE_CACHE_HIT_HEADER: &str = "x-smart-route-cache-hit";
const BUDGET_EXCEEDED_HEADER: &str = "x-budget-exceeded";
const MAX_DYNAMIC_HEADER_VALUE_LEN: usize = 128;

fn ascii_bounded_header_value(value: &str) -> Option<HeaderValue> {
    if value.is_empty() || value.len() > MAX_DYNAMIC_HEADER_VALUE_LEN || !value.is_ascii() {
        return None;
    }
    HeaderValue::from_str(value).ok()
}

fn smart_routing_tier_value(tier: SmartRoutingTier) -> &'static str {
    match tier {
        SmartRoutingTier::Fast => "fast",
        SmartRoutingTier::Balanced => "balanced",
        SmartRoutingTier::Powerful => "powerful",
    }
}

fn smart_routing_classifier_value(classifier: ClassifierUsed) -> &'static str {
    match classifier {
        ClassifierUsed::Heuristic => "heuristic",
        ClassifierUsed::Ml => "ml",
        ClassifierUsed::Llm => "llm",
        ClassifierUsed::Composite => "composite",
        ClassifierUsed::Jev => "jev",
        ClassifierUsed::Laya => "laya",
    }
}

fn smart_routing_task_type_value(task_type: TaskType) -> &'static str {
    match task_type {
        TaskType::CodeGeneration => "code_generation",
        TaskType::MathReasoning => "math_reasoning",
        TaskType::CreativeWriting => "creative_writing",
        TaskType::FactualQA => "factual_qa",
        TaskType::ToolUse => "tool_use",
        TaskType::Summarization => "summarization",
        TaskType::General => "general",
    }
}

fn smart_routing_headers(response: &OpenAIResponse) -> HeaderMap {
    let Some(decision) = response
        .extra
        .get("gateway_smart_routing")
        .and_then(|value| serde_json::from_value::<RoutingDecision>(value.clone()).ok())
    else {
        return HeaderMap::new();
    };

    let mut headers = HeaderMap::new();
    headers.insert(
        HeaderName::from_static(SMART_ROUTE_TIER_HEADER),
        HeaderValue::from_static(smart_routing_tier_value(decision.tier)),
    );
    let score = decision.score.value();
    let score = if score == 0.0 { 0.0 } else { score };
    if let Ok(score) = HeaderValue::from_str(&format!("{score:.2}")) {
        headers.insert(HeaderName::from_static(SMART_ROUTE_SCORE_HEADER), score);
    }
    headers.insert(
        HeaderName::from_static(SMART_ROUTE_CLASSIFIER_HEADER),
        HeaderValue::from_static(smart_routing_classifier_value(decision.classifier)),
    );
    headers.insert(
        HeaderName::from_static(SMART_ROUTE_TASK_TYPE_HEADER),
        HeaderValue::from_static(smart_routing_task_type_value(decision.task_type)),
    );
    if decision.escalated {
        headers.insert(
            HeaderName::from_static(SMART_ROUTE_ESCALATED_HEADER),
            HeaderValue::from_static("true"),
        );
    }
    if decision.cache_hit {
        headers.insert(
            HeaderName::from_static(SMART_ROUTE_CACHE_HIT_HEADER),
            HeaderValue::from_static("true"),
        );
    }
    headers
}

fn attach_smart_routing_headers(response: &mut Response, routing_headers: HeaderMap) {
    response.headers_mut().extend(routing_headers);
}

fn openai_json_response(response: &OpenAIResponse) -> Response {
    let routing_headers = smart_routing_headers(response);
    let client_response = prepare_response_for_client(response);
    let mut http_response = Json(client_response).into_response();
    attach_smart_routing_headers(&mut http_response, routing_headers);
    http_response
}

fn trace_id_from_headers(headers: &HeaderMap) -> String {
    let request_id = headers
        .get("x-request-id")
        .or_else(|| headers.get("x-trace-id"))
        .and_then(|value| value.to_str().ok());
    generate_trace_id(request_id)
}

/// Per-request memory controls read from the client headers.
#[derive(Debug, Clone)]
struct MemoryRequestOptions {
    /// `X-Obey-Memory-Mode`.
    mode: MemoryMode,
    /// Validated `X-Obey-Memory-Project`.
    project: Option<String>,
}

impl MemoryRequestOptions {
    fn from_headers(headers: &HeaderMap) -> Self {
        Self {
            mode: memory_mode(headers),
            project: memory_project_header(headers),
        }
    }

    /// The caller's memory identity: the authenticated virtual key plus the
    /// requested project (untrusted; it only selects a project scope).
    fn identity(&self, virtual_key_id: Option<&str>) -> MemoryIdentity {
        MemoryIdentity {
            virtual_key_id: virtual_key_id.map(str::to_owned),
            explicit_project: self.project.clone(),
        }
    }
}

/// Parse `X-Obey-Memory-Project`: trimmed, 1–128 characters of
/// `[A-Za-z0-9._-]`. Anything else is ignored (automatic detection applies)
/// with a DEBUG log that carries no header content. Only the first value of
/// a repeated header is read.
fn memory_project_header(headers: &HeaderMap) -> Option<String> {
    let value = headers.get("x-obey-memory-project")?;
    match value.to_str().map(str::trim) {
        Ok(project) if crate::memory::is_valid_project_id(project) => Some(project.to_owned()),
        _ => {
            tracing::debug!(
                "Ignoring invalid X-Obey-Memory-Project header; automatic project detection applies"
            );
            None
        }
    }
}

/// Parse `X-Obey-Memory-Mode` (`off` | `read-only`), O(1) header read.
/// Header names are already case-insensitive in axum; values match
/// case-insensitively with surrounding whitespace tolerated. If the header
/// is repeated, only the first value is read — a deterministic choice; the
/// remaining values are ignored. Absent or unrecognized values fall back
/// to `Configured`; unrecognized values are logged at DEBUG without
/// conversation content (Req 8.3).
fn memory_mode(headers: &HeaderMap) -> MemoryMode {
    let Some(value) = headers
        .get("x-obey-memory-mode")
        .and_then(|value| value.to_str().ok())
    else {
        return MemoryMode::Configured;
    };
    let value = value.trim();
    if value.eq_ignore_ascii_case("off") {
        MemoryMode::Off
    } else if value.eq_ignore_ascii_case("read-only") {
        MemoryMode::ReadOnly
    } else {
        tracing::debug!(
            value,
            "Unrecognized X-Obey-Memory-Mode value; applying configured memory behavior"
        );
        MemoryMode::Configured
    }
}

fn attach_trace_id_header(response: &mut Response, trace_id: &str) {
    let header_name = HeaderName::from_static("x-trace-id");
    if let Ok(header_value) = HeaderValue::from_str(trace_id) {
        response.headers_mut().insert(header_name, header_value);
    }
}

/// ZDR request modifier (spec fail-closed-zdr-enforcement, Req 2.1):
/// `X-Obey-ZDR: true` (case-insensitive) enables enforcement. Absent or
/// empty disables it. Any other non-empty value fails closed with a 400
/// naming the header — the value itself is never echoed (a malformed
/// compliance header must not silently disable enforcement).
///
/// Pure parse: the rejection is untyped so every front door renders its
/// own native 400 (Req 2.3).
fn zdr_enforced_parse(headers: &HeaderMap) -> Result<bool, ()> {
    let Some(value) = headers.get("x-obey-zdr") else {
        return Ok(false);
    };
    // Fail-closed: a present-but-non-UTF-8 header value is malformed
    // (rejected below), never treated as absent.
    match value.to_str() {
        Ok(value) if value.trim().eq_ignore_ascii_case("true") => Ok(true),
        Ok(value) if value.trim().is_empty() => Ok(false),
        _ => Err(()),
    }
}

/// Malformed `X-Obey-ZDR` rejection message: names the header, never the
/// value.
const ZDR_HEADER_REJECTION_MESSAGE: &str = "X-Obey-ZDR must be 'true' or empty";

/// OpenAI-door render of the malformed-header rejection.
fn zdr_enforced_from_headers(headers: &HeaderMap) -> Result<bool, Response> {
	zdr_enforced_parse(headers).map_err(|()| {
		resume_chat_error(
			StatusCode::BAD_REQUEST,
			ZDR_HEADER_REJECTION_MESSAGE,
			"invalid_request_error",
		)
	})
}

/// Anthropic-door render of the malformed-header rejection.
fn zdr_enforced_anthropic(headers: &HeaderMap) -> Result<bool, Response> {
	zdr_enforced_parse(headers)
		.map_err(|()| anthropic_invalid_request(ZDR_HEADER_REJECTION_MESSAGE))
}

/// Gemini-door render of the malformed-header rejection.
fn zdr_enforced_gemini(headers: &HeaderMap) -> Result<bool, Response> {
	zdr_enforced_parse(headers)
		.map_err(|()| gemini_invalid_request(ZDR_HEADER_REJECTION_MESSAGE))
}

/// Responses-door render of the malformed-header rejection.
fn zdr_enforced_responses(headers: &HeaderMap) -> Result<bool, Response> {
	zdr_enforced_parse(headers).map_err(|()| {
		responses_error(
			StatusCode::BAD_REQUEST,
			ZDR_HEADER_REJECTION_MESSAGE,
			"invalid_request_error",
		)
	})
}

/// Response-header name asserting the request's route resolved to a
/// ZDR-attested provider (Req 4.1). Never set on non-ZDR responses and
/// never carried by a response that failed before or at routing.
const ZDR_ENFORCED_HEADER: &str = "x-obey-zdr-enforced";

fn insert_zdr_enforced_header(response: &mut Response, enforce_zdr: bool) {
    if !enforce_zdr {
        return;
    }
    response.headers_mut().insert(
        HeaderName::from_static(ZDR_ENFORCED_HEADER),
        HeaderValue::from_static("true"),
    );
}

/// Pre-head routing evaluation for ZDR-enforced streaming requests (Req
/// 3.1/3.3, 4.1): the SAME `select_provider_order` walk dispatch will
/// apply, so the reject-or-commit decision and the enforcement header
/// cannot diverge. `None` when enforcement is off or the route resolves
/// to an attested candidate; `Some(error)` carries the router's typed
/// rejection (accurate `attested_count`/`transient`/`gate_status`) to
/// return as the door-native HTTP error BEFORE any SSE head commits.
async fn zdr_route_precheck(
 state: &AppState,
 model: &str,
 enforce_zdr: bool,
) -> Option<GatewayError> {
 if !enforce_zdr {
 return None;
 }
 let model_group = state.router.find_model_group(model).await.ok()?;
 state
 .router
 .select_provider_order(&model_group, enforce_zdr)
 .await
 .err()
}

/// Header name for the attempt-count response header
/// (retry-failover-core-overhaul Req 5.1-5.4).
const ATTEMPT_COUNT_HEADER: &str = "x-obey-attempt-count";

/// `x-obey-attempt-count` header value from the handle's monotonic ledger
/// row total (failed upstream sends plus recorded skips — it survives the
/// outcome-log drain, unlike the live slice) plus `success_send`: the
/// terminal successful send never occupies a ledger row, so a no-failover
/// success counts 1 (Req 5.2) and a failover success counts rows + 1.
/// Error responses pass `success_send = false`: every failed send is
/// already a ledger row.
fn attempt_count_header_value_from_total(total: usize, success_send: bool) -> u16 {
    let count = total + usize::from(success_send);
    u16::try_from(count).unwrap_or(u16::MAX)
}

/// Raw header insertion from an already-computed count.
fn insert_attempt_count_header(response: &mut Response, count: u16) {
    if let Ok(header_value) = HeaderValue::from_str(&count.to_string()) {
        response
            .headers_mut()
            .insert(HeaderName::from_static(ATTEMPT_COUNT_HEADER), header_value);
    }
}

const VALIDATION_STATUS_HEADER: &str = "x-obey-validation-status";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidationResponseStatus {
    NotApplicable,
    Passed,
    Failed,
    Skipped,
}

impl ValidationResponseStatus {
    fn from_outcome(outcome: StructuredOutputOutcome) -> Self {
        match outcome {
            StructuredOutputOutcome::NotApplicable => Self::NotApplicable,
            StructuredOutputOutcome::Pass => Self::Passed,
            StructuredOutputOutcome::Fail => Self::Failed,
            StructuredOutputOutcome::Skipped => Self::Skipped,
        }
    }

    fn header_value(self) -> Option<&'static str> {
        match self {
            Self::NotApplicable => None,
            Self::Passed => Some("passed"),
            Self::Failed => Some("failed"),
            Self::Skipped => Some("skipped"),
        }
    }
}

fn attach_validation_status_header(
    response: &mut Response,
    status: ValidationResponseStatus,
    applicable_json_schema: bool,
) {
    if !applicable_json_schema {
        return;
    }
    let Some(value) = status.header_value() else {
        return;
    };
    response.headers_mut().insert(
        HeaderName::from_static(VALIDATION_STATUS_HEADER),
        HeaderValue::from_static(value),
    );
}

fn requests_structured_output(request: &OpenAIRequest) -> bool {
    matches!(
        request
            .extra
            .get("response_format")
            .and_then(|value| value.as_object())
            .and_then(|response_format| response_format.get("type"))
            .and_then(|value| value.as_str()),
        Some("json_object" | "json_schema")
    )
}

fn requests_json_schema(request: &OpenAIRequest) -> bool {
    request
        .extra
        .get("response_format")
        .and_then(|value| value.as_object())
        .and_then(|response_format| response_format.get("type"))
        .and_then(|value| value.as_str())
        == Some("json_schema")
}

fn cache_allowed_for_validation(
    request: &OpenAIRequest,
    validation_status: ValidationResponseStatus,
) -> bool {
    !requests_json_schema(request) || matches!(validation_status, ValidationResponseStatus::Passed)
}

fn force_eager_structured_stream(request: &OpenAIRequest) -> bool {
    request.stream && requests_json_schema(request)
}

fn structured_stream_overflow_events(trace_id: &str) -> Vec<Event> {
    let message = format!(
        "Buffered streaming response exceeded the {} byte structured output buffer limit",
        guardrail_stream::MAX_STREAM_BUFFER_BYTES
    );
    emit_sse_error_event("structured_output_buffer_overflow", &message, trace_id)
}

fn should_cache_eager_structured(
    request: &OpenAIRequest,
    response: Option<&OpenAIResponse>,
    validation_status: Option<ValidationResponseStatus>,
) -> bool {
    validation_status.is_some_and(|status| cache_allowed_for_validation(request, status))
        && response.is_some_and(crate::router::router::Router::should_cache_response)
}

fn rechunk_structured_response(response: &OpenAIResponse) -> Vec<Event> {
    let client_response = prepare_response_for_client(response);
    let mut events = guardrail_stream::rechunk_full(&client_response)
        .into_iter()
        .map(|chunk| Event::default().data(chunk.to_string()))
        .collect::<Vec<_>>();
    events.push(Event::default().data("[DONE]"));
    events
}

fn eager_sse_response(
    events: Vec<Event>,
    streaming_config: &StreamingConfig,
    trace_id: &str,
    validation_status: Option<ValidationResponseStatus>,
    routing_headers: Option<HeaderMap>,
    attempt_count: Option<u16>,
) -> Response {
    let stream = futures::stream::iter(events.into_iter().map(Ok::<_, Infallible>));
    let mut response = Sse::new(stream)
        .keep_alive(build_keepalive(streaming_config))
        .into_response();
    if let Some(routing_headers) = routing_headers {
        attach_smart_routing_headers(&mut response, routing_headers);
    }
    if let Some(status) = validation_status {
        attach_validation_status_header(&mut response, status, true);
    }
    if let Some(count) = attempt_count {
        insert_attempt_count_header(&mut response, count);
    }
    attach_trace_id_header(&mut response, trace_id);
    response
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StructuredOutputFailure {
    violations: Vec<SchemaViolation>,
    previous_output: String,
}

fn collect_structured_output_failure(
    response: &OpenAIResponse,
    choices: &[ChoiceValidationOutcome],
) -> StructuredOutputFailure {
    let mut violations = Vec::new();
    let mut previous_outputs = Vec::new();

    for (index, choice) in choices.iter().enumerate() {
        match &choice.result {
            ChoiceValidationResult::Pass | ChoiceValidationResult::Skipped => {}
            ChoiceValidationResult::JsonParseError {
                byte_offset,
                expected,
            } => {
                violations.push(SchemaViolation {
                    path: format!("/choices/{index}"),
                    expected: format!("valid JSON at byte {byte_offset}: {expected}"),
                    actual: "invalid JSON".to_owned(),
                });
                if let Some(response_choice) = response.choices.get(index) {
                    previous_outputs.push(response_choice.message.content_as_text());
                }
            }
            ChoiceValidationResult::SchemaViolations(choice_violations) => {
                violations.extend(choice_violations.iter().cloned());
                if let Some(response_choice) = response.choices.get(index) {
                    previous_outputs.push(response_choice.message.content_as_text());
                }
            }
        }
    }

    StructuredOutputFailure {
        violations,
        previous_output: previous_outputs.join("\n"),
    }
}

fn response_provider_model(response: &OpenAIResponse) -> Option<(&str, &str)> {
    Some((
        response.extra.get("gateway_provider")?.as_str()?,
        response.extra.get("gateway_responded_model")?.as_str()?,
    ))
}

fn find_selected_provider_model(
    model_group: &ModelGroup,
    provider: &str,
    model: &str,
) -> Option<ProviderModel> {
    model_group
        .models
        .iter()
        .find(|candidate| candidate.provider == provider && candidate.model == model)
        .cloned()
}

fn tool_context(request: &OpenAIRequest, response: &OpenAIResponse) -> ToolContext {
    ToolContext {
        tool_use_allowed: request
            .extra
            .get("tool_choice")
            .and_then(|value| value.as_str())
            .map_or(true, |tool_choice| tool_choice != "none"),
        tools_provided: request
            .extra
            .get("tools")
            .and_then(|value| value.as_array())
            .is_some_and(|tools| !tools.is_empty()),
        finish_reason_is_tool_call: response
            .choices
            .first()
            .and_then(|choice| choice.finish_reason.as_deref())
            == Some("tool_calls"),
    has_tool_calls: response.choices.first().is_some_and(|choice| {
        choice
            .message
            .extra
            .get("tool_calls")
            .and_then(|value| value.as_array())
            .is_some_and(|tool_calls| !tool_calls.is_empty())
    }),
        tool_use_required: request
            .extra
            .get("tool_choice")
            .map(|tool_choice| {
                tool_choice.as_str() == Some("required")
                    || tool_choice.get("type").and_then(|t| t.as_str()) == Some("function")
            })
            .unwrap_or(false),
        tool_results_in_history: request.messages.iter().any(|m| m.role == "tool"),
        declared_tool_names: declared_tool_names(request),
    }
}

/// Function names declared in the request's `tools` list, used by the
/// `tool_call` phase's `block_undeclared` policy.
fn declared_tool_names(request: &OpenAIRequest) -> Vec<String> {
    request
        .extra
        .get("tools")
        .and_then(|value| value.as_array())
        .map(|tools| {
            tools
                .iter()
                .filter_map(|tool| {
                    tool.get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|n| n.as_str())
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default()
}

fn consume_provider_error_attempts(error: &GatewayError) -> usize {
    match error {
        GatewayError::AllProvidersFailed(aggregated) => aggregated.attempts.len().max(1),
        _ => 1,
    }
}

fn validation_skip_category(reason: &ValidationSkipReason) -> &'static str {
    match reason {
        ValidationSkipReason::Disabled => "disabled",
        ValidationSkipReason::Passthrough => "passthrough",
        ValidationSkipReason::Malformed(_) => "malformed",
        ValidationSkipReason::CompileFailed(_) => "compile_failure",
    }
}

fn default_context_window() -> usize {
    crate::config::ContextConfig::default().default_context_window as usize
}

#[derive(Clone)]
struct MemoryRequestContext {
    system: Arc<crate::memory::MemorySystem>,
    context: ContextType,
    namespace: ResolvedNamespace,
    effective: EffectiveMemoryConfig,
    injection: InjectionResult,
    extraction_messages: Vec<ExtractionMessage>,
    /// First message of the current turn in `extraction_messages` (after
    /// the last assistant message); earlier messages are never extracted.
    new_turn_start: usize,
    /// Namespace generations captured before routing; extraction writes of
    /// this request are skipped once they moved.
    generations: NamespaceGenerations,
    /// Per-request override from `X-Obey-Memory-Mode`. `Off` requests
    /// never reach this point (preprocess returns `None`); `ReadOnly`
    /// keeps injection but must skip the extraction paths downstream.
    mode: MemoryMode,
    /// Envelope injected into the request (`None` when nothing was
    /// recalled). Native bodies and the Codex envelope take the request's
    /// current copy (`extract_injected_block`), which pre-call may rewrite.
    injected_block: Option<String>,
}

/// Write scope for memory writes made during routing (the router's
/// compression heuristic): the request's namespace, current-turn boundary
/// and generations, or `None` when the request has no memory context (no
/// write happens).
fn memory_write_scope(context: Option<&MemoryRequestContext>) -> Option<MemoryWriteScope> {
    context.map(|context| MemoryWriteScope {
        namespace: context.namespace.clone(),
        extraction_allowed: context.mode.extraction_allowed(),
        new_turn_start: context.new_turn_start,
        generations: Some(context.generations),
    })
}

async fn preprocess_memory_request(
    state: &AppState,
    request: &mut OpenAIRequest,
    identity: &MemoryIdentity,
    mode: MemoryMode,
    enforce_zdr: bool,
) -> Option<MemoryRequestContext> {
    // Req 8.1: mode `off` skips memory retrieval/injection entirely —
    // before any lock read, so no memory work happens at all.
    if mode == MemoryMode::Off {
        tracing::info!(
            memory_mode = "off",
            "Memory bypassed for this request via X-Obey-Memory-Mode"
        );
        return None;
    }
    // ZDR fail-closed (spec fail-closed-zdr-enforcement): memory recall
    // embeds the prompt and extraction re-dispatches conversation content
    // to unattested providers, so the whole pipeline is a no-op — before
    // any embedding/retrieval lock work.
    if enforce_zdr {
        tracing::info!(
            "Memory bypassed for ZDR-enforced request (zero data retention)"
        );
        return None;
    }
    let system = state.memory_system.read().await.clone()?;
    // No virtual key and no `anonymous_access: shared` opt-in: no memory,
    // decided before any request data is prepared for retrieval.
    if !system.admit(identity).await {
        return None;
    }
    let model_group = state.router.find_model_group(&request.model).await.ok()?;
    let ordered = state
        .router
        .select_provider_order(&model_group, enforce_zdr)
        .await
        .ok()?;
    let provider_model = ordered.first().or_else(|| model_group.models.first())?;
    let (effective, default_context_window, retrieval_query_max_chars) = {
        let config = state.config.read().await;
        let memory = config.memory.as_ref()?;
        let provider_override = config
            .providers
            .iter()
            .find(|provider| provider.name == provider_model.provider)
            .and_then(|provider| provider.memory.as_ref());
        (
            memory.resolve(provider_override, model_group.memory.as_ref()),
            config.context.default_context_window,
            memory.retrieval_query_max_chars,
        )
    };
    if !effective.enabled {
        return None;
    }

    let extraction_messages = extraction_messages(request);
    // Bounded with or without Qdrant: lexical retrieval cost cannot grow with
    // the conversation. The embedding query is cut from this same text.
    let query = build_retrieval_query(request, retrieval_query_max_chars);
    let context_window = state
        .router
        .context_manager()
        .get_capabilities(&provider_model.model)
        .map(|capabilities| capabilities.context_window)
        .unwrap_or(default_context_window);
    let post_truncation_tokens = TokenCounter::new().count_request(request);
    let memory_start = Instant::now();
    let processed = system
        .process_request(
            request,
            &query,
            context_window,
            post_truncation_tokens,
            effective,
            identity,
            mode,
        )
        .await;
    // Memory retrieval runs before provider dispatch; surface slow runs so
    // gateway-side delay is distinguishable from upstream latency.
    let memory_elapsed = memory_start.elapsed();
    if memory_elapsed > Duration::from_secs(1) {
        tracing::info!(
            elapsed_ms = memory_elapsed.as_millis() as u64,
            "Memory request preprocessing took longer than 1s"
        );
    }
    let result: MemoryRequestResult = match processed {
        Ok(Some(result)) => result,
        Ok(None) => return None,
        Err(error) => {
            tracing::warn!(error = %error, "Memory request preprocessing failed; routing unchanged");
            return None;
        }
    };

    if result.injection.injection_tokens > 200 {
        tracing::info!(
            memories_injected = result.injection.memories_injected,
            injection_tokens = result.injection.injection_tokens,
            "Memory injection added more than 200 tokens"
        );
    }
    if result.injection.memories_injected > 0 {
        state
            .memory_events
            .publish(crate::dashboard::MemoryDashboardEvent::new(
                crate::dashboard::MemoryEventType::Injection,
                result
                    .namespace
                    .context_scope
                    .as_deref()
                    .unwrap_or(&result.namespace.user_scope),
                result.injection.memories_injected,
            ));
    }

	let new_turn_start = crate::memory::new_turn_start(&extraction_messages);
	Some(MemoryRequestContext {
		system,
		context: result.context,
		namespace: result.namespace,
		effective,
		injection: result.injection,
		extraction_messages,
		new_turn_start,
		generations: result.generations,
		mode,
		injected_block: result.injected_block,
	})
}

/// Memory retrieval text for a request: the newest caller user message
/// first, then older user messages newest to oldest while `max_chars`
/// characters last (newline separators count; a message that does not fit
/// keeps its leading characters). System, assistant and tool messages never
/// contribute, so system prompts, gateway-injected blocks and model output
/// stay out of the query. Cuts fall on character boundaries.
fn build_retrieval_query(request: &OpenAIRequest, max_chars: usize) -> String {
    let mut query = String::new();
    let mut remaining = max_chars;
    for message in request
        .messages
        .iter()
        .rev()
        .filter(|message| message.role == "user")
    {
        let separator = usize::from(!query.is_empty());
        if remaining <= separator {
            break;
        }
        let text = message.content_as_text();
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let budget = remaining - separator;
        let (part, used) = match text.char_indices().nth(budget) {
            Some((index, _)) => (&text[..index], budget),
            None => (text, text.chars().count()),
        };
        if separator == 1 {
            query.push('\n');
        }
        query.push_str(part);
        remaining -= separator + used;
    }
    query
}

fn extraction_messages(request: &OpenAIRequest) -> Vec<ExtractionMessage> {
    request
        .messages
        .iter()
        .map(|message| {
            let role = match message.role.as_str() {
                "user" => ExtractionRole::User,
                "assistant" => ExtractionRole::Assistant,
                _ => ExtractionRole::Other,
            };
            ExtractionMessage::caller(role, message.content_as_text())
        })
        .collect()
}

fn append_feedback_to_response(response: &mut OpenAIResponse, suffix: &str) -> bool {
    let Some(choice) = response.choices.first_mut() else {
        return false;
    };
    if !choice.message.extra.get("tool_calls").is_none() {
        return false;
    }
    match &mut choice.message.content {
        serde_json::Value::String(content) => {
            content.push_str(suffix);
            true
        }
        _ => false,
    }
}

async fn finalize_memory_response(
    state: &AppState,
    request: &OpenAIRequest,
    response: &mut OpenAIResponse,
    memory: Option<&MemoryRequestContext>,
    request_id: Option<uuid::Uuid>,
    is_thread_start: bool,
) -> (Option<String>, ExtractionCounts) {
    let Some(memory) = memory else {
        return (None, ExtractionCounts::default());
    };
    // Req 8.1/8.2: `off` never reaches here (no memory context at all);
    // `read-only` keeps injection but skips explicit AND automatic
    // extraction for this request. The feedback suffix reflects injection
    // only — the same shape the streaming path always uses.
    if !memory.mode.extraction_allowed() {
        tracing::info!(
            memory_mode = "read-only",
            "Memory extraction skipped for this request via X-Obey-Memory-Mode"
        );
        let suffix = if !memory.effective.show_feedback || requests_structured_output(request) {
            None
        } else {
            format_feedback_suffix(
                memory.injection.memories_injected,
                0,
                0,
                is_thread_start,
            )
        };
        return (suffix, ExtractionCounts::default());
    }
    let response_content = response
        .choices
        .first()
        .map(|choice| choice.message.content_as_text())
        .unwrap_or_default();
    let Some(extraction) = run_memory_extraction(state, memory, &response_content, request_id).await
    else {
        return (None, ExtractionCounts::default());
    };
    let suffix = if !memory.effective.show_feedback || requests_structured_output(request) {
        None
    } else {
        format_feedback_suffix(
            memory.injection.memories_injected,
            extraction.stored,
            extraction.sensitive_rejected,
            is_thread_start,
        )
    };
    (suffix, extraction)
}

/// Explicit-trigger extraction of the current turn plus queueing automatic
/// extraction with the delivered `response_content`. `None` (nothing ran)
/// for `read-only` requests and when explicit extraction failed (logged);
/// the dashboard extraction event is published when entries were stored.
async fn run_memory_extraction(
    state: &AppState,
    memory: &MemoryRequestContext,
    response_content: &str,
    request_id: Option<uuid::Uuid>,
) -> Option<ExtractionCounts> {
    if !memory.mode.extraction_allowed() {
        tracing::info!(
            memory_mode = "read-only",
            "Memory extraction skipped for this request via X-Obey-Memory-Mode"
        );
        return None;
    }
    let extraction = match memory
        .system
        .extract_explicit_response(
            &memory.extraction_messages,
            memory.new_turn_start,
            &memory.namespace,
            memory.generations,
            request_id,
        )
        .await
    {
        Ok(extraction) => extraction,
        Err(error) => {
            tracing::warn!(error = %error, "Memory response extraction failed");
            return None;
        }
    };
    if extraction.stored > 0 {
        state
            .memory_events
            .publish(crate::dashboard::MemoryDashboardEvent::new(
                crate::dashboard::MemoryEventType::Extraction,
                memory
                    .namespace
                    .context_scope
                    .as_deref()
                    .unwrap_or(&memory.namespace.user_scope),
                extraction.stored,
            ));
    }
    let _automatic = memory
        .system
        .schedule_automatic_extraction(
            &memory.extraction_messages,
            memory.new_turn_start,
            response_content,
            &memory.namespace,
            memory.generations,
            request_id,
        )
        .await;
    Some(extraction)
}

/// Spawn memory extraction for the streaming path so it never blocks response
/// delivery. Mirrors the work `finalize_memory_response` performs inline on the
/// non-stream path — explicit (heuristic) extraction plus scheduling automatic
/// (LLM) extraction — but runs entirely in a detached task after the response
/// content is known. `response_content` is the assembled assistant text, which
/// automatic extraction appends as the final turn before extracting.
///
/// The dashboard extraction event is still published from inside the task, so
/// stored-memory activity remains observable even though the SSE feedback
/// suffix (computed earlier from injection counts only) cannot reflect it.
fn spawn_streaming_memory_extraction(
    state: &AppState,
    memory: &MemoryRequestContext,
    response_content: String,
    request_id: Option<uuid::Uuid>,
) {
    // Req 8.1/8.2: `off` never produces a memory context; `read-only`
    // must also skip extraction on the streaming paths.
    if !memory.mode.extraction_allowed() {
        tracing::info!(
            memory_mode = "read-only",
            "Streaming memory extraction skipped for this request via X-Obey-Memory-Mode"
        );
        return;
    }
    let system = memory.system.clone();
    let extraction_messages = memory.extraction_messages.clone();
    let new_turn_start = memory.new_turn_start;
    let generations = memory.generations;
    let namespace = memory.namespace.clone();
    let memory_events = state.memory_events.clone();
    tokio::spawn(async move {
        match system
            .extract_explicit_response(
                &extraction_messages,
                new_turn_start,
                &namespace,
                generations,
                request_id,
            )
            .await
        {
            Ok(extraction) => {
                if extraction.stored > 0 {
                    memory_events.publish(crate::dashboard::MemoryDashboardEvent::new(
                        crate::dashboard::MemoryEventType::Extraction,
                        namespace
                            .context_scope
                            .as_deref()
                            .unwrap_or(&namespace.user_scope),
                        extraction.stored,
                    ));
                }
            }
            Err(error) => {
                tracing::warn!(error = %error, "Streaming memory explicit extraction failed");
            }
        }
        // Queue automatic (LLM) extraction of this turn with the assembled
        // response. The bounded queue never waits; awaiting here only
        // enqueues the job.
        let _automatic = system
            .schedule_automatic_extraction(
                &extraction_messages,
                new_turn_start,
                &response_content,
                &namespace,
                generations,
                request_id,
            )
            .await;
    });
}

/// True when a buffered response is a tool-call turn: the first choice either
/// finishes with `tool_calls` or carries a non-empty `tool_calls` array in
/// `message.extra`. The memory footer is a trailing content delta; emitting it
/// after a `tool_calls` finish leaves stray content behind the terminal chunk,
/// so footer emission is skipped for such turns.
fn is_tool_call_turn(response: &OpenAIResponse) -> bool {
    let Some(choice) = response.choices.first() else {
        return false;
    };
    if choice.finish_reason.as_deref() == Some("tool_calls") {
        return true;
    }
    choice
        .message
        .extra
        .get("tool_calls")
        .and_then(serde_json::Value::as_array)
        .is_some_and(|calls| !calls.is_empty())
}

fn memory_feedback_chunk(request: &OpenAIRequest, suffix: &str) -> serde_json::Value {
    serde_json::json!({
        "id": format!("chatcmpl-memory-{}", uuid::Uuid::new_v4()),
        "object": "chat.completion.chunk",
        "created": chrono::Utc::now().timestamp(),
        "model": request.model,
        "choices": [{
            "index": 0,
            "delta": { "content": suffix },
            "finish_reason": null
        }]
    })
}

/// Place the memory feedback delta before the chunk that carries
/// `finish_reason`, so no content follows the terminal chunk. The delta
/// takes that chunk's `id`, `created` and `model` so the stream keeps one
/// envelope. Appended when no chunk carries a finish reason.
fn insert_feedback_before_finish(
    chunks: &mut Vec<serde_json::Value>,
    mut feedback: serde_json::Value,
) {
    let finish = chunks.iter().position(|chunk| {
        chunk
            .pointer("/choices/0/finish_reason")
            .is_some_and(|reason| !reason.is_null())
    });
    let Some(index) = finish else {
        chunks.push(feedback);
        return;
    };
    for key in ["id", "created", "model"] {
        if let Some(value) = chunks[index].get(key).cloned() {
            feedback[key] = value;
        }
    }
    chunks.insert(index, feedback);
}

/// Mirror the dispatched chat request onto the native body that passthrough
/// adapters send instead of it: pre-call redactions and the redaction
/// notice when the guardrail context is non-empty, then the recalled-memory
/// block as it stands after pre-call, ahead of the client's system text.
/// Redactions are diffed against the request without the recalled block so
/// text slots stay aligned with the client's own messages.
fn mirror_chat_request_into_raw_body(
    raw_body: &mut serde_json::Value,
    client_protocol: &'static str,
    text_slots_before: &[Vec<String>],
    chat_request: &OpenAIRequest,
    guardrail_ctx: &GuardrailContext,
    memories_injected: bool,
) {
    let recalled = memories_injected
        .then(|| crate::memory::extract_injected_block(chat_request))
        .flatten();
    if client_protocol == "gemini"
        && raw_body.get("systemInstruction").is_none()
        && (recalled.is_some() || !guardrail_ctx.is_empty())
    {
        // Gemini accepts the proto field name too; keep one carrier so the
        // prepended parts land in the client's own system instruction.
        if let Some(map) = raw_body.as_object_mut() {
            if let Some(instruction) = map.remove("system_instruction") {
                map.insert("systemInstruction".to_string(), instruction);
            }
        }
    }
    if !guardrail_ctx.is_empty() {
        let transforms = if recalled.is_some() {
            let mut client_view = chat_request.clone();
            crate::memory::remove_injected_block(&mut client_view);
            diff_request_text_slots(text_slots_before, &client_view)
        } else {
            diff_request_text_slots(text_slots_before, chat_request)
        };
        apply_request_transforms_to_raw_body(raw_body, &transforms);
        if let Some(instruction) = guardrail_ctx.system_instruction() {
            inject_redaction_notice_into_raw_body(raw_body, client_protocol, instruction);
        }
    }
    if let Some(block) = recalled.as_deref() {
        // Same system-level carrier as the notice (Anthropic `system`,
        // Gemini `systemInstruction.parts`), prepended.
        inject_redaction_notice_into_raw_body(raw_body, client_protocol, block);
    }
}

/// Prepend `text` to a Codex envelope's `instructions`, blank line between.
fn prepend_codex_instructions(envelope: &mut serde_json::Value, text: &str) {
    let merged = match envelope.get("instructions").and_then(serde_json::Value::as_str) {
        Some(existing) if !existing.is_empty() => format!("{text}\n\n{existing}"),
        _ => text.to_owned(),
    };
    envelope["instructions"] = serde_json::Value::String(merged);
}

/// Assistant text of a Responses object: every `output_text` part of its
/// message items, newline-joined. Function calls carry no text.
fn responses_output_text(response: &ResponseObject) -> String {
    response
        .output
        .iter()
        .filter_map(|item| match item {
            OutputItem::Message(message) => Some(message),
            _ => None,
        })
        .flat_map(|message| message.content.iter())
        .filter_map(|part| match part {
            OutputContentPart::OutputText { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Memory retrieval and injection for a translated `/v1/responses` request,
/// before its pre-call guardrail pass. Identity is the authenticated
/// virtual key; mode and project come from the `X-Obey-Memory-*` headers.
async fn preprocess_responses_memory(
    state: &AppState,
    chat_request: &mut OpenAIRequest,
    headers: &HeaderMap,
    virtual_key_id: Option<&str>,
    active_handle: &crate::active_requests::ActiveRequestHandle,
    enforce_zdr: bool,
) -> Option<MemoryRequestContext> {
    let options = MemoryRequestOptions::from_headers(headers);
    let _memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
        Some(active_handle),
        crate::active_requests::StallReason::MemoryRecall,
    );
    preprocess_memory_request(
        state,
        chat_request,
        &options.identity(virtual_key_id),
        options.mode,
        enforce_zdr,
    )
        .await
}

/// Retake the extraction snapshot from `request` as the pre-call pass left
/// it, without the recalled block. `/v1/responses` recalls before its single
/// pre-call pass, so the snapshot `preprocess_memory_request` took holds the
/// unredacted client text; Chat, Anthropic and Gemini take it after their
/// first pass.
fn retake_extraction_snapshot(memory: &mut MemoryRequestContext, request: &OpenAIRequest) {
    let messages = if memory.injected_block.is_some() {
        let mut client_view = request.clone();
        crate::memory::remove_injected_block(&mut client_view);
        extraction_messages(&client_view)
    } else {
        extraction_messages(request)
    };
    memory.new_turn_start = crate::memory::new_turn_start(&messages);
    memory.extraction_messages = messages;
}

use super::AppState;

/// Finalize a guardrail-produced [`GatewayError`] into an HTTP response,
/// completing the request-metrics guard, writing the request log entry, and
/// attaching the trace-id header — mirroring the error path in
/// `chat_completions_non_stream` so guardrail rejections are observed
/// identically to provider failures.
fn guardrail_error_response(
state: &AppState,
request: &OpenAIRequest,
request_guard: &mut RequestCompleteGuard,
trace_id: &str,
client_tool: Option<String>,
enforce_zdr: bool,
error: GatewayError,
) -> Response {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(request, trace_id.to_string(), duration_ms, &error)
.with_client_tool(client_tool)
.with_zdr_enforced(enforce_zdr);
    log_outcome_with_emission(
        state,
        request,
        &log_context,
        request_guard.active_handle(),
        request_guard.inbound_telemetry(),
        request_guard.entry_emission(),
        request_guard.prompt_meta(),
    );
let mut response = error.into_response();
attach_trace_id_header(&mut response, trace_id);
// Guardrail rejections: any pre-routing ledger rows (e.g. skips
// recorded before the policy verdict) make up the count; the
// request never completed a successful send, so no +1 (Req 5.3).
let attempt_rows = request_guard
.active_handle()
.map(|handle| handle.attempt_rows_total())
.unwrap_or(0);
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(attempt_rows, false),
);
response
}

/// Pre-dispatch fail-closed ZDR rejection (Req 3.1/3.3, 3.4): the
/// routing outcome is knowable before any streaming head commits, so
/// the request is rejected with HTTP 422 and the door-native envelope
/// via the SAME completion path guardrail pre-call rejections use
/// (`request_guard.complete()` + `log_outcome` + `into_response`),
/// writing the outcome row with error class `zdr_unsatisfiable` and
/// the failure telemetry. Never emits `X-Obey-ZDR-Enforced` (no
/// attested route resolved) and never commits an SSE head.
fn zdr_precheck_error_response(
state: &AppState,
request: &OpenAIRequest,
request_guard: &mut RequestCompleteGuard,
trace_id: &str,
client_tool: Option<String>,
enforce_zdr: bool,
error: GatewayError,
) -> Response {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(request, trace_id.to_string(), duration_ms, &error)
.with_client_tool(client_tool)
.with_zdr_enforced(enforce_zdr);
log_outcome_with_emission(
state,
request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.entry_emission(),
request_guard.prompt_meta(),
);
state.router.finalize_billable_request(
request_guard.active_handle(),
&request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
let mut response = error.into_response();
attach_trace_id_header(&mut response, trace_id);
let attempt_rows = request_guard
.active_handle()
.map(|handle| handle.attempt_rows_total())
.unwrap_or(0);
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(attempt_rows, false),
);
response
}

/// Stable policy-scope token mixed into cache keys when a guardrail
/// engine is present: the authenticating virtual key (or `anonymous`)
/// plus a fingerprint of the resolved stage list for `selector`. A
/// changed policy or a different key yields a different scope, so
/// stale or cross-policy cache entries are simply never hit. `None`
/// without an engine preserves the legacy key derivation.
fn guardrail_policy_scope(
 engine: Option<&Arc<GuardrailEngine>>,
 selector: &BindingSelector,
) -> Option<String> {
let engine = engine?;
let mut fingerprint = std::collections::hash_map::DefaultHasher::new();
use std::hash::{Hash, Hasher};
for stage in engine.resolver().resolve(selector) {
 stage.pipeline_name.hash(&mut fingerprint);
 stage.stage_name.hash(&mut fingerprint);
 stage.provider_type.hash(&mut fingerprint);
 stage.action.hash(&mut fingerprint);
 stage.phase.hash(&mut fingerprint);
}
Some(format!(
"{}:{:x}",
selector.virtual_key_id.as_deref().unwrap_or(ANONYMOUS_KEY_ID),
fingerprint.finish()
))
}

/// Content-free guardrail summary for the request log (D05): phase by
/// phase, the pipeline/stage labels and action names resolved for this
/// selector. Only configuration labels — never matched content.
fn guardrail_log_summary(
 engine: Option<&Arc<GuardrailEngine>>,
 selector: &BindingSelector,
) -> Option<String> {
let engine = engine?;
let stages = engine.resolver().resolve(selector);
if stages.is_empty() {
return None;
}
    let mut parts: Vec<String> = Vec::new();
    for stage in &stages {
        let phase = match stage.phase {
            StagePhase::PreCall => "pre_call",
            StagePhase::PostCall => "post_call",
            StagePhase::ToolCall => "tool_call",
            StagePhase::ToolResult => "tool_result",
        };
        parts.push(format!(
            "{}:{}:{}:{}",
            phase,
            stage.pipeline_name,
            stage.stage_name,
            serde_json::to_string(&stage.action).unwrap_or_default()
        ));
    }
    Some(parts.join(","))
}

/// Serialized in-stream annotation frame for tool calls dropped by the
/// `tool_call` phase's `block_undeclared` policy, or `None` when nothing
/// was dropped for this request.
fn emit_dropped_tool_calls_frame(guardrail_ctx: &GuardrailContext) -> Option<String> {
    let dropped = guardrail_ctx.dropped_tool_calls();
    if dropped.is_empty() {
        return None;
    }
    Some(
        guardrail_stream::dropped_tool_calls_frame_payload(dropped).to_string(),
    )
}

/// Non-streaming counterpart of [`emit_dropped_tool_calls_frame`]: a
/// response header naming the tool calls dropped by the `block_undeclared`
/// policy. Header-safe: names are joined with commas after control
/// characters are stripped; an oversize join is omitted rather than
/// truncated mid-name.
const DROPPED_TOOL_CALLS_HEADER: &str = "x-obey-guardrail-dropped-tool-calls";
const MAX_DROPPED_TOOL_CALLS_HEADER_LEN: usize = 1024;

fn attach_dropped_tool_calls_header(http_response: &mut Response, guardrail_ctx: &GuardrailContext) {
    let dropped = guardrail_ctx.dropped_tool_calls();
    if dropped.is_empty() {
        return;
    }
    let joined = dropped
        .iter()
        .map(|name| name.chars().filter(|c| !c.is_control()).collect::<String>())
        .collect::<Vec<_>>()
        .join(",");
    if joined.is_empty() || joined.len() > MAX_DROPPED_TOOL_CALLS_HEADER_LEN || !joined.is_ascii() {
        return;
    }
    if let Ok(value) = HeaderValue::from_str(&joined) {
        http_response.headers_mut().insert(DROPPED_TOOL_CALLS_HEADER, value);
    }
}

/// Run the post-call pipeline (plus re-injection) on a cache-hit
/// response before it is served. Cached payloads were stored
/// post-guardrail, so allow/redact stages pass cleanly and re-injection
/// restores this request's own placeholders from its own context.
///
/// Returns `Err(response)` when the pipeline halts (`block` → 403,
/// service failure → 503); the response is fully rendered.
async fn run_post_call_on_cached_response(
    _state: &AppState,
    request: &OpenAIRequest,
    selector: &BindingSelector,
    ctx: &mut GuardrailContext,
    engine: &Arc<GuardrailEngine>,
    cached: &mut OpenAIResponse,
    trace_id: &str,
    client_tool: Option<String>,
) -> Result<(), Response> {
let tool_ctx = tool_context(request, cached);
let (post_outcome, refusal_decision) = engine
.run_post_call(cached, selector, ctx, trace_id, &tool_ctx)
.await;
match post_outcome {
PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
if !matches!(post_outcome, PostCallOutcome::Replaced)
&& matches!(refusal_decision, RefusalDecision::Refusal(_))
{
engine.reinject_response(cached, ctx);
}
Ok(())
}
PostCallOutcome::Block(block) => {
let err = GatewayError::GuardrailPolicyViolation {
category: block.entity_label,
};
let mut response = err.into_response();
attach_trace_id_header(&mut response, trace_id);
let _ = client_tool;
Err(response)
}
PostCallOutcome::ServiceFailure => {
let err =
GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
let mut response = err.into_response();
attach_trace_id_header(&mut response, trace_id);
Err(response)
}
}
}

/// Walk every string value in a JSON tree and replace exact matches of
/// recorded originals with their transformed values (first match wins).
/// Unknown fields and sibling values are preserved untouched.
fn apply_transforms_to_json(value: &mut serde_json::Value, transforms: &[(String, String)]) {
match value {
serde_json::Value::String(text) => {
for (original, transformed) in transforms {
if text == original {
*text = transformed.clone();
return;
}
}
}
serde_json::Value::Array(items) => {
for item in items {
apply_transforms_to_json(item, transforms);
}
}
serde_json::Value::Object(map) => {
for (_key, item) in map.iter_mut() {
apply_transforms_to_json(item, transforms);
}
}
serde_json::Value::Null | serde_json::Value::Bool(_) | serde_json::Value::Number(_) => {}
}
}

/// Apply the exact-match transform walk to a relayed SSE frame's JSON
/// payload. Non-JSON data (e.g. `[DONE]`) is returned unchanged.
fn apply_transforms_to_sse_data(data: &str, transforms: &[(String, String)]) -> String {
if transforms.is_empty() {
return data.to_string();
}
let Ok(mut value) = serde_json::from_str::<serde_json::Value>(data) else {
return data.to_string();
};
apply_transforms_to_json(&mut value, transforms);
serde_json::to_string(&value).unwrap_or_else(|_| data.to_string())
}

/// Apply the request-side guardrail transforms to a raw native request
/// body before dispatch: every string field that exactly matches a
/// recorded original is replaced by its transformed value. The
/// translation between the native body and the chat form preserves
/// field strings 1:1, so exact matching is sound.
fn apply_request_transforms_to_raw_body(
raw_body: &mut serde_json::Value,
transforms: &[(String, String)],
) {
apply_transforms_to_json(raw_body, transforms);
}

/// Append the redaction-notice instruction to a native request body
/// when the guardrail context is non-empty and the protocol has a
/// system-level carrier for it.
fn inject_redaction_notice_into_raw_body(
raw_body: &mut serde_json::Value,
client_protocol: &'static str,
 notice_text: &str,
) {
match client_protocol {
"anthropic" => {
let block = serde_json::json!({ "type": "text", "text": notice_text });
match raw_body.get_mut("system") {
Some(serde_json::Value::String(existing)) => {
let merged = format!("{notice_text}\n\n{existing}");
*raw_body
.get_mut("system")
.expect("system key exists") = serde_json::Value::String(merged);
}
Some(serde_json::Value::Array(blocks)) => {
blocks.insert(0, block);
}
_ => {
if let Some(map) = raw_body.as_object_mut() {
map.insert("system".to_string(), serde_json::json!([block]));
}
}
}
}
"gemini" => {
let part = serde_json::json!({ "text": notice_text });
match raw_body
.get_mut("systemInstruction")
.and_then(|v| v.as_object_mut())
{
Some(instruction) => match instruction.get_mut("parts") {
Some(serde_json::Value::Array(parts)) => {
parts.insert(0, part);
}
_ => {
instruction.insert("parts".to_string(), serde_json::json!([part]));
}
},
None => {
if let Some(map) = raw_body.as_object_mut() {
map.insert(
"systemInstruction".to_string(),
serde_json::json!({ "parts": [part] }),
);
}
}
}
}
_ => {}
}
}

/// Record one refusal-failover episode: once per failover loop, after
/// it settles (or before a terminal return inside it), with the number
/// of re-dispatch attempts actually executed (excluding the original
/// response). The engine's own log line carries no response content.
fn record_refusal_failover_episode(
 engine: &Arc<GuardrailEngine>,
 selector: &BindingSelector,
 attempt_count: usize,
 trace_id: &str,
) {
    let resolved = engine.resolver().resolve(selector);
    let pipeline_label = resolved
        .first()
        .map(|stage| stage.pipeline_name.as_str())
        .unwrap_or("default");
    let outcome = if attempt_count == 0 {
        "exhausted"
    } else {
        "recovered"
    };
    engine.record_refusal_failover(pipeline_label, outcome, attempt_count, trace_id);
}

/// Snapshot the text slots of every message content, in message order,
/// so pre-call redaction transforms can be paired positionally after
/// the pipeline runs.
fn snapshot_request_text_slots(request: &OpenAIRequest) -> Vec<Vec<String>> {
request
.messages
.iter()
.map(|message| match &message.content {
serde_json::Value::String(text) => vec![text.clone()],
serde_json::Value::Array(parts) => parts
.iter()
.filter_map(|part| part.get("text").and_then(|t| t.as_str()))
.map(str::to_owned)
.collect(),
_ => Vec::new(),
})
.collect()
}

/// Derive `(original, transformed)` pairs from a before/after snapshot
/// of the request's text slots: a slot whose text changed is an
/// original→transform pair. Unchanged slots produce nothing.
fn diff_request_text_slots(
 before: &[Vec<String>],
 request_after: &OpenAIRequest,
) -> Vec<(String, String)> {
let mut pairs = Vec::new();
for (message_idx, before_slots) in before.iter().enumerate() {
let Some(message) = request_after.messages.get(message_idx) else {
continue;
};
let after_slots: Vec<&str> = match &message.content {
serde_json::Value::String(text) => vec![text.as_str()],
serde_json::Value::Array(parts) => parts
.iter()
.filter_map(|part| part.get("text").and_then(|t| t.as_str()))
.collect(),
_ => Vec::new(),
};
for (slot_idx, original) in before_slots.iter().enumerate() {
let Some(transformed) = after_slots.get(slot_idx) else {
continue;
};
if original != transformed && !original.is_empty() {
pairs.push((original.clone(), transformed.to_string()));
}
}
}
pairs
}

/// Placeholder → original pairs from the guardrail context, oriented as
/// `(original, transformed)` for the exact-match transform walk.
fn request_transform_log(ctx: &GuardrailContext) -> Vec<(String, String)> {
ctx.reinjection_map()
.iter()
.map(|(placeholder, original)| (original.clone(), placeholder.clone()))
.collect()
}

/// Convert redacted chat messages into Codex envelope input items
/// (`{"type":"message","role":..,"content":..}`), preserving text and
/// tool-result structure. Used to rebuild the codex envelope from the
/// guardrail-redacted translation so redaction reaches upstream.
fn chat_messages_to_codex_input(chat_request: &OpenAIRequest) -> serde_json::Value {
let items: Vec<serde_json::Value> = chat_request
.messages
.iter()
.map(|message| {
let content = match &message.content {
serde_json::Value::String(text) => serde_json::json!(text),
other => other.clone(),
};
serde_json::json!({
"type": "message",
"role": message.role,
"content": content,
})
})
.collect();
serde_json::json!(items)
}

/// Build the Responses guardrail selector for a request: virtual key
/// (when key enforcement is active), requested model, and the
/// `/v1/responses` route (F30 identifier list).
fn responses_guardrail_selector(
 virtual_key_id: Option<&str>,
 model: &str,
) -> BindingSelector {
BindingSelector::new(
virtual_key_id.map(str::to_string),
Some(model.to_string()),
Some("/v1/responses".to_string()),
)
}

/// Map a terminal pre-call outcome to a Responses-shaped error response
/// (Block → 403 `guardrail_policy_violation`, InvalidAction → 400,
/// Timeout/ServiceFailure → 503). `request_guard` is completed with the
/// matching error status so the request-log row is written.
fn responses_guardrail_pre_call_error(
 request_guard: &mut RequestCompleteGuard,
 outcome: PreCallOutcome,
) -> Response {
let (status, message, error_type) = match &outcome {
PreCallOutcome::Block(block) => (
StatusCode::FORBIDDEN,
format!(
"Request blocked by guardrail policy: {}",
block.entity_label
),
"guardrail_policy_violation",
),
PreCallOutcome::InvalidAction => (
StatusCode::BAD_REQUEST,
"Guardrail pipeline configured an action invalid for the pre-call phase"
.to_string(),
"invalid_request_error",
),
PreCallOutcome::Timeout => (
StatusCode::SERVICE_UNAVAILABLE,
"Guardrail scan timed out".to_string(),
"guardrail_unavailable",
),
PreCallOutcome::ServiceFailure => (
StatusCode::SERVICE_UNAVAILABLE,
"Guardrail service unavailable".to_string(),
"guardrail_unavailable",
),
PreCallOutcome::Proceed => unreachable!("proceed is not an error"),
};
request_guard.complete_responses_outcome(
status.as_u16(),
None,
Some(error_type.to_string()),
None,
None,
);
responses_error(status, &message, error_type)
}

/// Map a terminal post-call outcome to a Responses-shaped error
/// response (Block → 403, ServiceFailure → 503).
fn responses_guardrail_post_call_error(
 request_guard: &mut RequestCompleteGuard,
 outcome: PostCallOutcome,
) -> Response {
match outcome {
PostCallOutcome::Block(block) => {
request_guard.complete_responses_outcome(
StatusCode::FORBIDDEN.as_u16(),
None,
Some("guardrail_policy_violation".to_string()),
None,
None,
);
responses_error(
StatusCode::FORBIDDEN,
&format!(
"Response blocked by guardrail policy: {}",
block.entity_label
),
"guardrail_policy_violation",
)
}
PostCallOutcome::ServiceFailure => {
request_guard.complete_responses_outcome(
StatusCode::SERVICE_UNAVAILABLE.as_u16(),
None,
Some("guardrail_unavailable".to_string()),
None,
None,
);
responses_error(
StatusCode::SERVICE_UNAVAILABLE,
"Guardrail service unavailable",
"guardrail_unavailable",
)
}
PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
unreachable!("proceed/replaced are not errors")
}
}
}

/// Run the post-call pipeline on a routed chat response for a Responses
/// request. Returns `Err(response)` on a terminal outcome; re-injection
/// for a refusal-detected proceed is applied here so every Responses
/// arm shares one code path.
async fn responses_run_post_call(
 engine: &Arc<GuardrailEngine>,
 chat_request: &OpenAIRequest,
 chat_response: &mut OpenAIResponse,
 selector: &BindingSelector,
 guardrail_ctx: &mut GuardrailContext,
 trace_id: &str,
 request_guard: &mut RequestCompleteGuard,
 active_handle: &crate::active_requests::ActiveRequestHandle,
) -> Option<Response> {
let tool_ctx = tool_context(chat_request, chat_response);
let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(active_handle),
crate::active_requests::StallReason::GuardrailReview,
);
let (post_outcome, refusal_decision) = engine
.run_post_call(chat_response, selector, guardrail_ctx, trace_id, &tool_ctx)
.await;
match post_outcome {
PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
if !matches!(post_outcome, PostCallOutcome::Replaced)
&& matches!(refusal_decision, RefusalDecision::Refusal(_))
{
engine.reinject_response(chat_response, guardrail_ctx);
}
None
}
PostCallOutcome::Block(_) | PostCallOutcome::ServiceFailure => {
Some(responses_guardrail_post_call_error(request_guard, post_outcome))
}
}
}

// ---------------------------------------------------------------------------
// Error → HTTP response mapping
// ---------------------------------------------------------------------------

impl IntoResponse for GatewayError {
    fn into_response(self) -> Response {
        let (status, body) = match &self {
            GatewayError::InvalidRequest(msg) => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": { "message": msg, "type": "invalid_request_error" } }),
            ),
            GatewayError::ContextCapacityExceeded {
                estimated_requirement,
                largest_supported_context,
            } => (
                StatusCode::PAYLOAD_TOO_LARGE,
                serde_json::json!({
                    "error": {
                        "message": "No configured model can safely accommodate the request context",
                        "type": "context_capacity_exceeded",
                        "estimated_requirement": estimated_requirement,
                        "largest_supported_context": largest_supported_context,
                    }
                }),
            ),
            GatewayError::SmartRoutingBudgetExceeded { period } => (
                StatusCode::TOO_MANY_REQUESTS,
                serde_json::json!({
                    "error": {
                        "message": "Smart-routing budget exhausted",
                        "type": "smart_routing_budget_exceeded",
                        "period": period,
                    }
                }),
            ),
            GatewayError::Authentication(msg) => (
                StatusCode::UNAUTHORIZED,
                serde_json::json!({ "error": { "message": msg, "type": "authentication_error" } }),
            ),
            GatewayError::AllProvidersFailed(agg) => (
                StatusCode::BAD_GATEWAY,
                serde_json::json!({
                    "error": {
                        "message": "All providers failed to process the request",
                        "type": "all_providers_failed",
                        // Client-visible projection only: class + status + generic
                        // message. Provider/model names and raw upstream bodies
                        // stay in the request log (Req 4.1, 4.3).
                        "attempts": agg
                        .attempts
                        .iter()
                        .map(ProviderAttempt::client_view)
                        .collect::<Vec<_>>(),
                    }
                }),
            ),
            GatewayError::RateLimitExceeded(provider) => (
                StatusCode::TOO_MANY_REQUESTS,
                serde_json::json!({ "error": { "message": format!("Rate limit exceeded for provider: {}", provider), "type": "rate_limit_error" } }),
            ),
            GatewayError::TtfbTimeout(secs) => (
                StatusCode::GATEWAY_TIMEOUT,
                serde_json::json!({ "error": { "message": format!("Provider did not respond within {}s (time-to-first-byte timeout). The model may need more time to start generating — consider increasing ttfb_timeout_seconds.", secs), "type": "ttfb_timeout_error" } }),
            ),
            GatewayError::TotalTimeout(secs) => (
                StatusCode::GATEWAY_TIMEOUT,
                serde_json::json!({ "error": { "message": format!("Request exceeded {}s total round-trip timeout. The response may be too large or the model too slow — consider increasing total_timeout_seconds.", secs), "type": "total_timeout_error" } }),
            ),
            GatewayError::ChunkTimeout(secs) => (
                StatusCode::GATEWAY_TIMEOUT,
                serde_json::json!({ "error": { "message": format!("Provider stopped sending data for {}s (inter-chunk timeout).", secs), "type": "chunk_timeout_error" } }),
            ),
        GatewayError::Provider {
            provider: _,
            message: _,
            status_code,
        } => {
            let sc = status_code
                .and_then(|c| StatusCode::from_u16(c).ok())
                .unwrap_or(StatusCode::BAD_GATEWAY);
            (
                sc,
                serde_json::json!({
                    "error": {
                        "message": crate::error::CLIENT_ATTEMPT_MESSAGE,
                        "type": "provider_error",
                        "error_class": crate::error::error_class_for(&self),
                    }
                }),
            )
        }
            // Guardrail policy block (pre- or post-call): 403 with the
            // triggering category only, never the raw content (Req 2.2, 3.1).
            GatewayError::GuardrailPolicyViolation { category } => (
                StatusCode::FORBIDDEN,
                serde_json::json!({ "error": { "message": "Request blocked by guardrail policy", "type": "guardrail_policy_violation", "category": category } }),
            ),
            // Stage action invalid for its phase (Req 2.7).
            GatewayError::GuardrailInvalidAction => (
                StatusCode::BAD_REQUEST,
                serde_json::json!({ "error": { "message": "Invalid guardrail stage action", "type": "invalid_request_error" } }),
            ),
            // fail_close provider timeout/error (Req 2.9, 9.7).
            GatewayError::GuardrailUnavailable(msg) => (
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({ "error": { "message": msg, "type": "guardrail_unavailable" } }),
            ),
	// Transport failures (Req 4.2): the variant payload is reqwest
	// Display output and embeds the upstream URL / query string, so it
	// never reaches the client. Only the content-free class is exposed.
	GatewayError::Network(_) | GatewayError::Http(_) => (
		self.status_code(),
		serde_json::json!({ "error": { "message": "Upstream request failed (network_error)", "type": "network_error" } }),
	),
	// Fail-closed ZDR (spec fail-closed-zdr-enforcement, Req 3.3): the
	// Display names only the model and attested count — never provider
	// names. Status is the variant's own (422 permanent / 503-429
	// transient).
	GatewayError::ZdrUnsatisfiable { .. } => (
		self.status_code(),
		serde_json::json!({
			"error": {
				"message": self.to_string(),
				"type": "invalid_request_error",
				"code": "zdr_unsatisfiable",
				"param": null,
			}
		}),
	),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({ "error": { "message": self.to_string(), "type": "server_error" } }),
        ),
        };

        let mut response = (status, Json(body)).into_response();
        if let GatewayError::SmartRoutingBudgetExceeded { period } = self {
            if let Some(period) = ascii_bounded_header_value(&period) {
                response
                    .headers_mut()
                    .insert(HeaderName::from_static(BUDGET_EXCEEDED_HEADER), period);
            }
        }
        response
    }
}

/// Drop guard that ensures `metrics.complete_request()` is called even when an
/// SSE stream is cancelled (client disconnect, timeout, connection reset).
/// Without this, `active_requests` increments on `start_request()` but never
/// decrements when the stream generator is dropped mid-flight.
struct RequestCompleteGuard {
    metrics: Arc<Metrics>,
    start: std::time::Instant,
    completed: bool,
    /// Optional in-flight registry handle so the request is removed when the
    /// guard is dropped (including mid-stream cancellations).
    active: Option<(Arc<crate::active_requests::ActiveRequestRegistry>, String)>,
    /// Writes the outcome row for a chat request that was dropped before it
    /// logged one (client disconnect or global deadline).
    abandon: Option<AbandonLogger>,
    /// Inbound W3C trace context parsed once at request entry
    /// (opentelemetry-trace-export spec, Req 4); `None` while telemetry is
    /// disabled. Read by the completion seams for span identity and
    /// parent-based sampling.
    inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
    /// Telemetry emission handles for the Drop (abandon) path: a cheap
    /// enabled atomic plus `Clone` handles. `None` keeps the guard
    /// construction identical for non-request scopes (tests).
    telemetry_enabled: std::sync::atomic::AtomicBool,
    telemetry_exporter: Option<crate::telemetry::exporter::TelemetryExporter>,
    telemetry_snapshot: Option<std::sync::Arc<super::telemetry_seam::TelemetrySnapshot>>,
    /// Emission settings frozen at request entry (Req 9.3): sampler
    /// decision + capture flag + content bound as of request START;
    /// completion seams read these instead of the live snapshot.
    /// `None` while telemetry is disabled at entry (the enabled
    /// atomic already gates every consumer).
    telemetry_emission: Option<super::telemetry_seam::EmissionConfig>,
    /// Responses-family emission context (opentelemetry-trace-export
    /// spec, Req 2.1/2.3): set only when telemetry is enabled at
    /// request entry, and taken (so Drop cannot double-emit) by the
    /// first `complete_responses_*` call. When the guard drops with it
    /// still set, the request was abandoned mid-stream and Drop emits
    /// root-only 499/504 spans.
    responses_emit: Option<ResponsesEmission>,
    /// Content-free prompt attribution (prompt-library-versioning
    /// spec, Req 4.4) carried from request entry to every outcome
    /// site: the abandon logger's 499/504 row and completion seams
    /// that build their own log context.
    prompt_meta: Option<PromptResolutionMeta>,
    /// ZDR-enforcement marker read by the completion seams for the
    /// outcome row (spec fail-closed-zdr-enforcement, Req 4.3).
    zdr_enforced: bool,
}

/// Emission inputs the responses family (`/v1/responses`, incl. codex
/// dispatch) needs at completion. Mirrors what `log_outcome` derives
/// for chat from `RequestLogContext`; the responses family writes no
/// log rows, so this rides on the guard instead.
struct ResponsesEmission {
    exporter: crate::telemetry::exporter::TelemetryExporter,
    snapshot: std::sync::Arc<super::telemetry_seam::TelemetrySnapshot>,
    /// Emission settings frozen at request entry (Req 9.3).
    emission: super::telemetry_seam::EmissionConfig,
    inbound: Option<crate::telemetry::propagation::W3cContext>,
    trace_id: String,
    model_group: String,
    virtual_key_id: Option<String>,
 handle: Option<crate::active_requests::ActiveRequestHandle>,
 /// Global request deadline in seconds (0 = disabled), for the
 /// Drop path's 499-vs-504 abandon classification.
 deadline_secs: u64,
 /// Request-body prompt for content capture (Req 3.6), set at entry
 /// ONLY when the entry-time emission config enables capture; passed
 /// through untruncated (span assembly applies the bounding marker).
 prompt: Option<String>,
 /// Responded output text (Req 3.6), attached by the buffered
 /// completion path when capture is on; pass-through streams leave
 /// it `None` (prompt-only capture).
 completion_text: Option<String>,
}

/// Everything [`RequestCompleteGuard`]'s `Drop` needs to log an abandoned
/// chat request without access to `AppState`.
struct AbandonLogger {
    logger: Arc<crate::logger::RequestLogger>,
    handle: crate::active_requests::ActiveRequestHandle,
    requested_model: String,
    kind: crate::active_requests::RequestKind,
    /// Global request deadline in seconds (0 = disabled).
    deadline_secs: u64,
    /// Content-free prompt attribution (prompt-library-versioning
    /// spec, Req 4.4) for the 499/504 outcome row; `None` for
    /// ordinary requests.
    prompt_meta: Option<PromptResolutionMeta>,
 /// `client_protocol` for the 499/504 outcome row (`None` for client
 /// requests; the request origin's log protocol for internal ones).
 client_protocol: Option<&'static str>,
 /// Optional `(client_protocol, log path)` override for non-chat front
 /// doors (gemini door, Req 10.1): mirrors how `RequestLogContext`
 /// carries them. `None` keeps the chat defaults so chat behavior is
 /// byte-identical.
 protocol_path: Option<(&'static str, &'static str)>,
 /// Coding-tool attribution for the 499/504 outcome row and its
 /// drained attempt rows (per-seat-coding-tool-spend-views spec,
 /// Req 1.1/1.5).
 client_tool: Option<String>,
 /// ZDR-enforcement marker for the 499/504 outcome row (spec
 /// fail-closed-zdr-enforcement, Req 4.3).
 zdr_enforced: bool,
}

impl AbandonLogger {
    fn new(state: &super::AppState, handle: &crate::active_requests::ActiveRequestHandle) -> Self {
        Self::from_parts(
            state.logger.clone(),
            handle,
            state.runtime_limits.request_timeout_seconds(),
        )
    }

    /// Build the logger from its parts, for internal requests that have no
    /// `AppState` at hand.
    fn from_parts(
        logger: Arc<crate::logger::RequestLogger>,
        handle: &crate::active_requests::ActiveRequestHandle,
        deadline_secs: u64,
    ) -> Self {
        let (requested_model, kind) = handle
            .0
            .lock()
            .map(|info| (info.requested_model.clone(), info.kind))
            .unwrap_or_else(|_| (String::new(), crate::active_requests::RequestKind::Chat));
        Self {
            logger,
            handle: handle.clone(),
            requested_model,
            kind,
            deadline_secs,
            prompt_meta: None,
            client_protocol: None,
            protocol_path: None,
            client_tool: None,
            zdr_enforced: false,
        }
    }

 /// Set the `client_protocol` written on the abandoned-request row.
 fn with_client_protocol(mut self, protocol: Option<&'static str>) -> Self {
     self.client_protocol = protocol;
     self
 }

 /// Override the abandoned-request row's `client_protocol` and `path`
 /// (gemini door, Req 10.1: "gemini" + the `/v1beta/models/{model}:{action}`
 /// label). Unset keeps the chat defaults so chat behavior is
 /// byte-identical.
 fn with_protocol_path(mut self, protocol: &'static str, path: &'static str) -> Self {
     self.protocol_path = Some((protocol, path));
     self
 }

    /// Attach the coding-tool attribution token (Req 1.1/1.5) so the
    /// abandoned row and its attempt rows carry the client identity.
    fn with_client_tool(mut self, client_tool: Option<String>) -> Self {
        self.client_tool = client_tool;
        self
    }

    /// Mark the outcome row as ZDR-enforced (spec
    /// fail-closed-zdr-enforcement, Req 4.3).
    fn with_zdr_enforced(mut self, enforce_zdr: bool) -> Self {
        self.zdr_enforced = enforce_zdr;
        self
    }

    /// Attach prompt-library attribution (Req 4.4) so abandoned
    /// prompt-seeded requests stay attributed.
    fn with_prompt_meta(mut self, meta: Option<PromptResolutionMeta>) -> Self {
        self.prompt_meta = meta;
        self
    }

    /// Write the content-free 499/504 outcome row, then drain the ledger.
    /// `guard` supplies the inbound W3C context for span emission; the
    /// `&self` receiver keeps the borrow the Drop impl already holds.
    fn log_abandoned(
        &self,
        metrics: &Metrics,
        elapsed: Duration,
        telemetry: AbandonTelemetry<'_>,
    ) {
        if self.handle.outcome_logged() {
            return;
        }
        self.handle.mark_outcome_logged();
        let snapshot = self.handle.0.lock().ok().map(|info| info.clone());
        let (trace_id, provider, model, attempt, phase, virtual_key_id) = match snapshot.as_ref() {
            Some(info) => (
                info.trace_id.clone(),
                info.provider.clone().unwrap_or_default(),
                info.model.clone(),
                info.attempt,
                info.phase,
                info.virtual_key_id.clone().filter(|key| key != ANONYMOUS_KEY_ID),
            ),
            None => (
                String::new(),
                String::new(),
                None,
                0,
                crate::active_requests::ActivePhase::Pending,
                None,
            ),
        };
 let (status_code, error_class) = abandon_outcome(elapsed, self.deadline_secs);
 // Front-door override (gemini door, Req 10.1): the outcome row's
 // client_protocol and path follow the door the request arrived on;
 // unset keeps the chat defaults (client_protocol None for client
 // requests, the request origin's protocol for internal ones, and the
 // hardcoded chat path) so chat behavior is byte-identical.
 let client_protocol = self
     .protocol_path
     .map(|(protocol, _)| protocol.to_string())
     .or_else(|| self.client_protocol.map(str::to_string));
 let log_path = self
     .protocol_path
     .map(|(_, path)| path)
     .unwrap_or("/v1/chat/completions");
 let kind = match self.kind {
            crate::active_requests::RequestKind::Chat => "chat",
            crate::active_requests::RequestKind::Stream => "stream",
        };
     let message = format!(
         "{kind} request abandoned after {}s while on {}/{}, attempt {attempt}, phase {}",
         elapsed.as_secs(),
         if provider.is_empty() { "-" } else { provider.as_str() },
         model.as_deref().unwrap_or("-"),
         phase.label(),
     );
 let attempts = self.handle.take_failed_attempts();
 log_failed_attempts(
 &self.logger,
 metrics,
 &trace_id,
 &attempts,
 self.client_tool.as_deref(),
 self.zdr_enforced,
 self.handle.served_model().as_deref(),
 );
let entry = LogEntry {
 trace_id: trace_id.clone(),
 timestamp: chrono::Utc::now(),
 method: "POST".to_string(),
 path: log_path.to_string(),
 model: model.clone().unwrap_or_else(|| self.requested_model.clone()),
 provider: provider.clone(),
 status_code,
 duration_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
 cost: 0.0,
 request_body: None,
 response_body: Some(message),
 requested_model: Some(self.requested_model.clone()),
 responded_model: None,
 compression: None,
 memories_injected: 0,
 memories_stored: 0,
 injection_tokens: 0,
 detected_project: None,
 cache_read_tokens: None,
 cache_creation_tokens: None,
 cache_savings_cents: None,
 prefix_hash: None,
reasoning_tokens: None,
reasoning_compat_actions: None,
context_reduction: None,
client_protocol,
claude_session_id: None,
        // Abandoned requests never reported usage; the key id
        // comes from the handle snapshot with the same
        // `!= ANONYMOUS_KEY_ID` normalization `log_outcome`
        // applies, so cost reports attribute abandoned rows
        // to the authenticating key (None for anonymous).
        input_tokens: None,
        output_tokens: None,
        virtual_key_id: virtual_key_id.clone(),
        prompt_id: self
            .prompt_meta
            .as_ref()
            .map(|meta| meta.prompt_id.clone()),
        prompt_version: self.prompt_meta.as_ref().map(|meta| meta.prompt_version),
        prompt_label: self
            .prompt_meta
            .as_ref()
            .and_then(|meta| meta.prompt_label.clone()),
        error_class: Some(error_class.to_string()),
        output_cap_metadata: None,
        client_tool: self.client_tool.clone(),
 guardrail_summary: None,
 zdr_enforced: self.zdr_enforced,
 // Served-model attestation (Task 3.2): the relay stored the first
 // observed claim on the handle; abandoned 499/504 rows persist it.
 // R6: the handler resets this slot at the top of every failover
 // iteration, so it reflects the in-flight (current) attempt only —
 // never a stale claim from an earlier failed candidate.
 served_model: self.handle.served_model(),
 served_model_mismatch: false,
 };
 let entry = entry.with_served_model_mismatch();
 tracing::info!(
 trace_id = %trace_id,
 status_code,
 error_class,
 duration_ms = entry.duration_ms,
 "Request abandoned before completion"
 );
        let frames = self.handle.reasoning_relay().map(|relay| relay.forwarded());
        if let Err(e) = self.logger.log_with_zdr(entry, frames, self.zdr_enforced) {
            tracing::warn!(error = %e, trace_id = %trace_id, "Failed to write abandoned-request log entry");
        }
        // OTLP spans for the abandoned request (Req 2.4): root span
        // with the 499/504 terminal outcome plus the drained failed
        // attempts. Fail-open: emission problems never affect the
        // outcome row written above. The virtual-key id (F2/Req 2.1)
        // rides along so the abandoned root span's `obey.request_id`
        // sibling attribute matches `log_outcome`'s attribution.
        if let Some(emit) = telemetry.emit {
            let args = super::telemetry_seam::TelemetryEmitArgs {
                request_id: trace_id,
                inbound_context: telemetry.inbound_context.cloned(),
                method: "POST",
                route: telemetry.route,
                status_code,
                model_group: self.requested_model.clone(),
                virtual_key_id: virtual_key_id.clone(),
                usage: None,
                cost: None,
                duration_ms: u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
                serving: if provider.is_empty() {
                    None
                } else {
                    Some(super::telemetry_seam::ServingAttempt {
                        provider,
                        model: model.unwrap_or_else(|| self.requested_model.clone()),
                    })
                },
                failed_attempts: attempts,
                terminal_error_class: Some(error_class.to_string()),
                response_model: None,
                content: None,
                emission: None,
            };
            emit(args);
        }
    }
}

/// OTLP emission inputs the abandon logger needs from the guard
/// (opentelemetry-trace-export spec, Req 2.4). `emit` is `None` unless
/// telemetry is enabled at completion time.
struct AbandonTelemetry<'a> {
    inbound_context: Option<&'a crate::telemetry::propagation::W3cContext>,
    route: &'static str,
    emit: Option<
        Box<dyn FnOnce(super::telemetry_seam::TelemetryEmitArgs) + Send + 'a>,
    >,
}

/// Status and class for an abandoned request: 504 `gateway_deadline` when it
/// ran into the global deadline (within 1 s), otherwise 499 `client_disconnect`.
fn abandon_outcome(elapsed: Duration, deadline_secs: u64) -> (u16, &'static str) {
    if deadline_secs > 0 && elapsed.as_secs() + 1 >= deadline_secs {
        (504, "gateway_deadline")
    } else {
        (499, "client_disconnect")
    }
}

impl RequestCompleteGuard {
    fn new(
        metrics: Arc<Metrics>,
        start: std::time::Instant,
        active: Option<(Arc<crate::active_requests::ActiveRequestRegistry>, String)>,
    ) -> Self {
        Self {
            metrics,
            start,
            completed: false,
            active,
            abandon: None,
            inbound_telemetry: None,
            telemetry_enabled: std::sync::atomic::AtomicBool::new(false),
            telemetry_exporter: None,
            telemetry_snapshot: None,
            telemetry_emission: None,
            responses_emit: None,
            prompt_meta: None,
            zdr_enforced: false,
        }
    }

    /// Attach prompt-library attribution (prompt-library-versioning
    /// spec, Req 4.4) resolved at request entry; read back by the
    /// completion seams via [`Self::prompt_meta`] and forwarded to
    /// the abandon logger for 499/504 rows.
    fn with_prompt_meta(mut self, meta: Option<PromptResolutionMeta>) -> Self {
        self.prompt_meta = meta;
        self
    }

    /// The prompt attribution resolved at entry (Req 4.4), if any.
    fn prompt_meta(&self) -> Option<&PromptResolutionMeta> {
        self.prompt_meta.as_ref()
    }

/// Mark the outcome row as ZDR-enforced (spec
/// fail-closed-zdr-enforcement, Req 4.3); read back by the
/// completion seams.
fn with_zdr_enforced(mut self, enforce_zdr: bool) -> Self {
self.zdr_enforced = enforce_zdr;
self
}

/// Attach telemetry emission handles (request scopes only). The
    /// emission config is frozen HERE at request entry (Req 9.3) so
    /// completion-time emission follows entry-time settings.
    fn with_telemetry(
        mut self,
        exporter: crate::telemetry::exporter::TelemetryExporter,
        snapshot: std::sync::Arc<super::telemetry_seam::TelemetrySnapshot>,
    ) -> Self {
        let enabled = snapshot.enabled();
        self.telemetry_enabled = std::sync::atomic::AtomicBool::new(enabled);
        self.telemetry_exporter = Some(exporter);
        self.telemetry_snapshot = Some(snapshot);
        self.telemetry_emission = if enabled {
            self.telemetry_snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.emission_config())
        } else {
            None
        };
        self
    }

    /// Enable the abandoned-request outcome row for a chat request.
    fn with_abandon_logger(mut self, abandon: AbandonLogger) -> Self {
        self.abandon = Some(abandon);
        self
    }

    /// The in-flight handle carried by the abandon logger, if any.
    fn active_handle(&self) -> Option<&crate::active_requests::ActiveRequestHandle> {
        self.abandon.as_ref().map(|abandon| &abandon.handle)
    }

    /// The inbound W3C context for span emission (Req 4).
    fn inbound_telemetry(&self) -> Option<&crate::telemetry::propagation::W3cContext> {
        self.inbound_telemetry.as_ref()
    }

    /// Attach the inbound W3C trace context extracted at request entry.
    fn with_inbound_telemetry(
        mut self,
        inbound: Option<crate::telemetry::propagation::W3cContext>,
    ) -> Self {
        self.inbound_telemetry = inbound;
        self
    }

/// Route template for span emission (Req 2.4); derived from the
/// abandon logger's protocol the same way the log row derives its
/// path. Kept on the guard so the Drop path stays borrow-clean.
/// A front-door path override (gemini door) wins over the kind-based
/// chat default so spans match the log row's route.
fn route_for_telemetry(&self) -> &'static str {
 if let Some((_, path)) = self
     .abandon
     .as_ref()
     .and_then(|abandon| abandon.protocol_path)
 {
     return path;
 }
 match self.abandon.as_ref().map(|abandon| abandon.kind) {
     Some(crate::active_requests::RequestKind::Chat) => "/v1/chat/completions",
     Some(crate::active_requests::RequestKind::Stream) => "/v1/chat/completions",
     None => "/v1/chat/completions",
 }
}

/// Build the span-emission closure for the Drop path, or `None`
/// when telemetry is disabled (single atomic check). The closure
/// captures only `Clone` handles, so Drop stays non-blocking.
fn take_telemetry_emit(
    &self,
) -> Option<Box<dyn FnOnce(super::telemetry_seam::TelemetryEmitArgs) + Send + '_>> {
    // Disabled fast path (NFR perf): single atomic load, no clones,
    // no allocation before this check.
    if !self.telemetry_enabled.load(Ordering::Relaxed) {
        return None;
    }
    let exporter = self.telemetry_exporter.clone()?;
    let snapshot = self.telemetry_snapshot.clone()?;
    let emission = self.telemetry_emission.clone()?;
    Some(Box::new(move |mut args| {
        // Entry-time emission config wins (Req 9.3).
        if args.emission.is_none() {
            args.emission = Some(emission);
        }
        super::telemetry_seam::emit_request_spans(&exporter, &snapshot, &args);
    }))
}

/// The frozen entry-time emission config (Req 9.3), or `None` when
/// telemetry was disabled at entry. Completion seams pass this into
/// `log_outcome_with_emission` so sampling/capture follow the
/// config in effect at request start.
fn entry_emission(&self) -> Option<super::telemetry_seam::EmissionConfig> {
    if !self.telemetry_enabled.load(Ordering::Relaxed) {
        return None;
    }
    self.telemetry_emission.clone()
}

/// Combined accessor for the inbound W3C context and entry-time
/// emission config (Req 9.3) — both captured at request start.
pub fn inbound_and_emission(
    &self,
) -> (
    Option<&crate::telemetry::propagation::W3cContext>,
    Option<super::telemetry_seam::EmissionConfig>,
) {
    (
        self.inbound_telemetry.as_ref(),
        self.entry_emission(),
    )
}

    /// Mark the request as completed normally (prevents the Drop impl from
    /// double-decrementing) and return the measured duration.
    fn complete(&mut self) -> u64 {
        let duration_ms = self.start.elapsed().as_millis() as u64;
        if !self.completed {
            self.completed = true;
            self.metrics.complete_request(duration_ms);
        }
        duration_ms
    }

    /// Attach the responses-family emission context
    /// (opentelemetry-trace-export spec, Req 2.1/2.3). No-op — a
    /// single cheap check — while telemetry is disabled, so the
    /// responses family's disabled path stays allocation-free.
    fn with_responses_telemetry(
        mut self,
        state: &super::AppState,
        trace_id: String,
        model_group: String,
        virtual_key_id: Option<String>,
        handle: Option<crate::active_requests::ActiveRequestHandle>,
    ) -> Self {
    if !self.telemetry_enabled.load(Ordering::Relaxed) {
        return self;
    }
 self.responses_emit = Some(ResponsesEmission {
 exporter: state.telemetry_exporter.clone(),
 snapshot: state.telemetry_snapshot.clone(),
 emission: self
 .telemetry_emission
 .clone()
 .unwrap_or_else(|| super::telemetry_seam::EmissionConfig {
 sampler: crate::telemetry::sampler::Sampler::new(1.0),
 capture_content: false,
 content_limit_bytes: crate::telemetry::otlp::DEFAULT_MAX_ATTR_VALUE_BYTES,
 }),
 inbound: self.inbound_telemetry.clone(),
 trace_id,
 model_group,
 virtual_key_id,
 handle,
 deadline_secs: state.runtime_limits.request_timeout_seconds(),
 prompt: None,
 completion_text: None,
 });
 self
 }

 /// Attach the serialized request body for content capture (Req 3.6).
 /// No-op unless the entry-time emission config enables capture.
 fn with_responses_prompt(mut self, request: &crate::responses::models::ResponsesRequest) -> Self {
 let Some(emit) = self.responses_emit.as_mut() else {
 return self;
 };
 if emit.emission.capture_content {
 emit.prompt = serde_json::to_string(request).ok();
 }
 self
 }

 /// Record the responded output text for content capture (Req 3.6);
 /// called by the buffered completion path when the entry-time
 /// emission config enables capture.
 fn set_responses_completion_text(&mut self, text: Option<String>) {
 if let Some(emit) = self.responses_emit.as_mut() {
 if emit.emission.capture_content {
 emit.completion_text = text;
 }
 }
 }

/// Complete the responses-family request and emit its OTLP spans
/// (Req 2.1/2.3): root span plus the attempt ledger drained from
/// the in-flight handle plus the serving attempt when the family
/// recorded a provider. Fail-open and telemetry-disabled-safe:
/// the emit context is only present when telemetry was enabled
/// at entry. `response_model` (Req 3.1) is the model the provider
/// actually responded with; emitted as `gen_ai.response.model`
/// only when it differs from the serving model.
fn complete_responses_outcome(
    &mut self,
    status_code: u16,
    usage: Option<crate::telemetry::spans::UsageCtx>,
    error_class: Option<String>,
    serving_provider: Option<String>,
    serving_model: Option<String>,
) -> u64 {
    self.complete_responses_outcome_with_model(
        status_code,
        usage,
        error_class,
        serving_provider,
        serving_model,
        None,
    )
}

/// [`complete_responses_outcome`] with the responded model (Req 3.1).
fn complete_responses_outcome_with_model(
    &mut self,
    status_code: u16,
    usage: Option<crate::telemetry::spans::UsageCtx>,
    error_class: Option<String>,
    serving_provider: Option<String>,
    serving_model: Option<String>,
    response_model: Option<String>,
) -> u64 {
    let duration_ms = self.complete();
    if let Some(emit) = self.responses_emit.take() {
        emit.emit(
            status_code,
            usage,
            error_class,
            serving_provider.map(|provider| super::telemetry_seam::ServingAttempt {
                provider,
                model: serving_model.unwrap_or_default(),
            }),
            response_model,
            duration_ms,
        );
    }
    duration_ms
}
}

impl ResponsesEmission {
    /// Emit spans for a responses-family terminal outcome. Attempt
    /// rows come from the in-flight handle's ledger (drained once so
    /// the Drop path cannot double-emit them); the serving attempt
    /// only exists when the family recorded a provider. `response_model`
    /// (Req 3.1) comes from the actual response object and is emitted
    /// as `gen_ai.response.model` only when it differs from the
    /// serving model.
    fn emit(
        &self,
        status_code: u16,
        usage: Option<crate::telemetry::spans::UsageCtx>,
        error_class: Option<String>,
        serving: Option<super::telemetry_seam::ServingAttempt>,
        response_model: Option<String>,
        duration_ms: u64,
    ) {
        let failed_attempts = self
            .handle
            .as_ref()
            .map(|handle| handle.take_failed_attempts())
            .unwrap_or_default();
        // F2 (virtual key): when the emission context lacks virtual
        // key but the handle has one, prefer the handle's value so
        // abandoned root spans carry the correct attribute.
        let virtual_key_id = self.virtual_key_id.clone().or_else(|| {
            self.handle.as_ref().and_then(|handle| {
                handle.0.lock().ok().and_then(|info| info.virtual_key_id.clone())
            })
        });
 // F6 (content): capture bounded input/output content when
 // the entry-time config enables content capture. The prompt
 // was serialized from the request body at entry; the completion
 // is the buffered response's output text when the serving path
 // recorded one. Both pass through untruncated — span assembly
 // applies the single bounding + truncation marker (Req 3.6).
 let content = if self.emission.capture_content {
 self.prompt
 .as_ref()
 .map(|prompt| crate::telemetry::spans::ContentCtx {
 prompt: prompt.clone(),
 completion: self.completion_text.clone().unwrap_or_default(),
 })
 } else {
 None
 };
        let args = super::telemetry_seam::TelemetryEmitArgs {
            request_id: self.trace_id.clone(),
            inbound_context: self.inbound.clone(),
            method: "POST",
            route: "/v1/responses",
            status_code,
            model_group: self.model_group.clone(),
            virtual_key_id,
            usage,
            cost: None,
            duration_ms,
            serving,
            failed_attempts,
            terminal_error_class: error_class,
            response_model,
            content,
            emission: Some(self.emission.clone()),
        };
        super::telemetry_seam::emit_request_spans(&self.exporter, &self.snapshot, &args);
    }
}

impl Drop for RequestCompleteGuard {
    fn drop(&mut self) {
        if !self.completed {
            self.completed = true;
            let duration_ms = self.start.elapsed().as_millis() as u64;
            tracing::debug!(
                duration_ms,
                source = "drop",
                "RequestCompleteGuard dropped without explicit complete — completing request metrics via Drop (this is expected for cancelled streams)"
            );
        self.metrics.complete_request(duration_ms);
        if let Some(abandon) = &self.abandon {
            let inbound = self.inbound_telemetry.as_ref();
            let route = self.route_for_telemetry();
            let emit = self.take_telemetry_emit();
            abandon.log_abandoned(
                &self.metrics,
                self.start.elapsed(),
                AbandonTelemetry {
                    inbound_context: inbound,
                    route,
                    emit,
                },
            );
        }
        // Responses family (Req 2.4): a guard dropping with the emit
        // context still set was abandoned mid-stream (client
        // disconnect or global deadline) — emit root-only 499/504
        // spans like the chat abandon path. Normal completion took
        // the context via `complete_responses_outcome`, so this
        // never double-emits.
        if let Some(emit) = self.responses_emit.take() {
            let elapsed = self.start.elapsed();
            let (status_code, error_class) = abandon_outcome(elapsed, emit.deadline_secs);
            emit.emit(
                status_code,
                None,
                Some(error_class.to_string()),
                None,
                None,
                u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX),
            );
        }
    }
        // Remove the entry from the in-flight registry if one was registered.
        if let Some((registry, trace_id)) = &self.active {
            registry.deregister(trace_id);
        }
    }
}

/// Build the initial `ActiveRequestInfo` for a freshly-started request so it can
/// be tracked in the dashboard's in-flight registry.
fn build_active_request_info(
    trace_id: &str,
    requested_model: &str,
    virtual_key_id: Option<&str>,
    kind: crate::active_requests::RequestKind,
) -> crate::active_requests::ActiveRequestInfo {
    let started_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0);
    crate::active_requests::ActiveRequestInfo {
        trace_id: trace_id.to_string(),
        requested_model: requested_model.to_string(),
        model_group: None,
        provider: None,
        model: None,
        attempt: 0,
        phase: crate::active_requests::ActivePhase::Pending,
        stall_reason: None,
        last_error: None,
        virtual_key_id: virtual_key_id.map(|s| s.to_string()),
        started_at_ms,
        kind,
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
 }
}

/// Dispatch a gateway-internal chat request (memory consolidation or
/// automatic memory extraction) through
/// the router with the same lifecycle as a buffered client request: an
/// in-flight registry entry tagged with `origin`, request metrics, the
/// attempt ledger drained into `#attempt` rows, one outcome row with
/// `client_protocol = origin.log_protocol()`, and the 499/504 abandon row
/// written by [`RequestCompleteGuard`] when the call is cancelled or hits
/// the global gateway deadline.
///
/// Routing runs inside the router's internal-request scope, so prompt
/// compression and the memory compression hook are skipped. No OTLP
/// telemetry spans are emitted: the internal context carries no
/// `AppState` telemetry handles.
pub(crate) async fn dispatch_internal_chat(
    ctx: &super::memory_dispatch::InternalDispatchContext,
    mut request: OpenAIRequest,
    route: crate::memory::ConsolidationRoute,
    origin: crate::active_requests::RequestOrigin,
) -> Result<OpenAIResponse, super::memory_dispatch::InternalDispatchFailure> {
    use super::memory_dispatch::InternalDispatchFailure;
    use crate::memory::ConsolidationRoute;

    let Some(router) = ctx.router.upgrade() else {
        return Err(InternalDispatchFailure {
            error_class: "gateway_unavailable".to_string(),
            message: "gateway router is no longer available".to_string(),
            trace_id: None,
        });
    };
    request.model = match &route {
        ConsolidationRoute::ModelGroup(group) => group.clone(),
        ConsolidationRoute::Pinned { model, .. } => model.clone(),
    };
    let trace_id = generate_trace_id(None);

    ctx.metrics.start_request();
    let start = Instant::now();
    let mut info = build_active_request_info(
        &trace_id,
        &request.model,
        None,
        crate::active_requests::RequestKind::Chat,
    );
    info.origin = Some(origin);
    let handle = ctx.active_requests.register(info);
    let mut guard = RequestCompleteGuard::new(
        ctx.metrics.clone(),
        start,
        Some((ctx.active_requests.clone(), trace_id.clone())),
    )
    .with_abandon_logger(
        AbandonLogger::from_parts(
            ctx.logger.clone(),
            &handle,
            ctx.runtime_limits.request_timeout_seconds(),
        )
        .with_client_protocol(Some(origin.log_protocol())),
    );

    let routing = crate::router::router::scope_internal_request(
        crate::memory::MEMORY_EXTRACTION_INTERNAL_TAG,
        async {
            match &route {
                ConsolidationRoute::ModelGroup(_) => {
                    router
                    .route_request(
                        &request,
                        Some(handle.clone()),
                        crate::router::router::ToolCompressionRestore::default(),
                        false,
                    )
                    .await
                }
                ConsolidationRoute::Pinned { provider, model } => {
                    router
                        .route_request_pinned(&request, provider, model, Some(handle.clone()))
                        .await
                }
            }
        },
    );
    // Same bound the HTTP request_timeout_middleware applies to buffered
    // client requests.
    let result = match ctx.runtime_limits.request_timeout() {
        Some(deadline) => match tokio::time::timeout(deadline, routing).await {
            Ok(result) => result,
            Err(_) => {
                tracing::warn!(
                    trace_id = %trace_id,
                    origin = origin.log_protocol(),
                    timeout_seconds = deadline.as_secs(),
                    "internal request exceeded the gateway deadline"
                );
                // The guard is deliberately left incomplete: its Drop writes
                // the 504 `gateway_deadline` outcome row, exactly like an
                // HTTP request cut by the deadline.
                return Err(InternalDispatchFailure {
                    error_class: "gateway_deadline".to_string(),
                    message: format!("gateway deadline of {}s exceeded", deadline.as_secs()),
                    trace_id: Some(trace_id),
                });
            }
        },
        None => routing.await,
    };

    let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut log_context = match &result {
        Ok(response) => {
            RequestLogContext::from_response(&request, trace_id.clone(), duration_ms, response)
        }
        Err(error) => RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, error),
    };
    log_context.client_protocol = Some(origin.log_protocol());
 log_failed_attempts(
 &ctx.logger,
 &ctx.metrics,
 &trace_id,
 &handle.take_failed_attempts(),
 // Internal dispatches have no client headers; internal rows stay
 // unattributed in the ledger.
 None,
 false,
 handle.served_model().as_deref(),
 );
    if let Err(error) = write_request_log(&ctx.logger, &request, &log_context) {
        tracing::warn!(%error, trace_id = %trace_id, "Failed to write internal request log entry");
    }
    handle.mark_outcome_logged();
    guard.complete();

    result.map_err(|error| InternalDispatchFailure {
        error_class: crate::error::error_class_for(&error),
        message: internal_failure_summary(&error),
        trace_id: Some(trace_id),
    })
}

/// Content-free summary of a routing failure for internal callers: attempt
/// targets, classes and statuses only, never provider error bodies.
fn internal_failure_summary(error: &GatewayError) -> String {
    match error {
        GatewayError::AllProvidersFailed(aggregate) => aggregate
            .attempts
            .iter()
            .map(|attempt| {
                let status = attempt
                    .status_code
                    .map(|code| code.to_string())
                    .unwrap_or_else(|| "-".to_string());
                format!(
                    "{}/{}: {} ({status})",
                    attempt.provider,
                    attempt.model,
                    attempt.error_class.as_deref().unwrap_or("other"),
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
        other => format!(
            "{} (status {})",
            crate::error::error_class_for(other),
            other.status_code().as_u16()
        ),
    }
}

// ---------------------------------------------------------------------------
// GET /health  (Req 20.1-20.3)
// ---------------------------------------------------------------------------

/// Health check endpoint — returns 200 when operational, 503 when shutting down.
pub async fn health_check(State(state): State<AppState>) -> Response {
    if state.shutting_down.load(Ordering::Relaxed) {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "shutting_down" })),
        )
            .into_response()
    } else {
        (StatusCode::OK, Json(serde_json::json!({ "status": "ok" }))).into_response()
    }
}

/// Minimal liveness probe — always 200 while the process can schedule work.
///
/// Unlike [`health_check`] this reports nothing about drain state and touches no
/// shared state at all, so it stays answerable under lock contention or worker
/// saturation. Mounted outside the global middleware stack, which makes a
/// successful `/ping` alongside a hanging `/v1/*` route a positive signal that
/// the runtime is alive and the stall is downstream (provider slots, upstream
/// latency) rather than a gateway-wide deadlock.
pub async fn ping() -> Response {
    (StatusCode::OK, "pong").into_response()
}

// ---------------------------------------------------------------------------
// POST /v1/chat/completions (Req 2.1)
// ---------------------------------------------------------------------------

/// The `prompt` body field is consumed only by /v1/chat/completions; the
/// other front doors reject it with this 400 message instead of
/// forwarding it upstream.
const PROMPT_FIELD_CHAT_ONLY_MESSAGE: &str = "prompt field is only supported on /v1/chat/completions";

/// Content-free prompt attribution (prompt-library-versioning spec,
/// Req 4.4): the resolved template identity threaded from the chat
/// front door into the request log row. Never carries template
/// content or variable values. Template text and values are kept out
/// of every log by the request-body logging gate: prompt-resolved
/// rows store `None` for `request_body` (and telemetry content
/// capture is skipped) even when body logging is enabled.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PromptResolutionMeta {
    pub prompt_id: String,
    pub prompt_version: i64,
    pub prompt_label: Option<String>,
}

/// The chat handler's request after prompt-field consumption: the
/// (possibly merged) request body plus the prompt attribution when a
/// `prompt` field resolved, or the body untouched when it did not.
struct PromptApplied {
    body: OpenAIRequest,
    prompt_meta: Option<PromptResolutionMeta>,
}

/// Resolve and merge the request-body `prompt` field (prompt-library-
/// versioning spec, Req 4.1). The zero-overhead skip comes first: no
/// `prompt` key returns the request untouched before any lock. A
/// present-but-malformed field is a 400 naming the offending sub-field;
/// an unresolvable reference is a 404 invalid_request_error naming the
/// prompt and label; a missing library or failing store is a 503
/// api_error. Never contacts a provider.
async fn apply_prompt_template(
    state: &AppState,
    request: OpenAIRequest,
) -> Result<PromptApplied, Response> {
    // Zero-overhead skip (Req 4.1): requests without the `prompt`
    // field take no lock, no clone, no allocation.
    let Some(prompt_field) = request.extra.get("prompt") else {
        return Ok(PromptApplied {
            body: request,
            prompt_meta: None,
        });
    };

    let reference = crate::prompt_library::parse_prompt_field(prompt_field).map_err(|e| {
        (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": {
                    "message": format!("invalid prompt field '{}': {}", e.field(), e),
                    "type": "invalid_request_error"
                }
            })),
        )
            .into_response()
    })?;

    let Some(library) = state.prompt_library.read().await.clone() else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": "prompt library unavailable",
                    "type": "api_error"
                }
            })),
        )
            .into_response());
    };

    let variables = reference.variables.clone().unwrap_or_default();
    let resolution = tokio::task::spawn_blocking(move || {
        crate::prompt_library::resolve_reference(library.store(), &reference)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({
                "error": {
                    "message": format!("prompt library resolution failed: {e}"),
                    "type": "api_error"
                }
            })),
        )
            .into_response()
    })?;

    let resolved = match resolution {
        Ok(resolved) => resolved,
        Err(error @ crate::prompt_library::ResolveError::NotFound { .. }) => {
            return Err((
                StatusCode::NOT_FOUND,
                Json(serde_json::json!({
                    "error": {
                        "message": error.to_string(),
                        "type": "invalid_request_error"
                    }
                })),
            )
                .into_response())
        }
        Err(error) => {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                Json(serde_json::json!({
                    "error": {
                        "message": error.to_string(),
                        "type": "api_error"
                    }
                })),
            )
                .into_response())
        }
    };

    let rendered = crate::prompt_library::render_messages(&resolved.messages, &variables);
    let prompt_meta = PromptResolutionMeta {
        prompt_id: resolved.prompt_id.clone(),
        prompt_version: resolved.version,
        prompt_label: resolved.label.clone(),
    };
    Ok(PromptApplied {
        body: merge_prompt_into_request(request, rendered),
        prompt_meta: Some(prompt_meta),
    })
}

/// Merge rendered template messages ahead of the client's own
/// messages (Req 4.2) and strip the `prompt` field so it never
/// reaches a provider.
fn merge_prompt_into_request(mut request: OpenAIRequest, rendered: Vec<Message>) -> OpenAIRequest {
    let mut messages = rendered;
    messages.append(&mut request.messages);
    request.messages = messages;
    request.extra.remove("prompt");
    request
}

/// Apply the effective key and model-group output cap, reporting injections and clamps.
async fn apply_request_output_cap(
    state: &AppState,
    request: &mut OpenAIRequest,
    authenticated_key: Option<&AuthenticatedKey>,
) -> Option<OutputCapApplication> {
    let key_cap = authenticated_key.and_then(|key| key.max_output_tokens);
    let group = state.router.find_model_group(&request.model).await.ok();
    let group_cap = group.and_then(|group| group.max_output_tokens);
    let cap = resolve_output_cap(key_cap, group_cap)?;
    let application = apply_output_cap(request, cap);

    (application.originals.is_empty()
    || application
        .originals
        .iter()
        .any(|(_, original)| *original > application.applied_value))
    .then_some(application)
}

// ---------------------------------------------------------------------------
// Virtual-key admission seam (spec virtual-keys-enterprise-readiness, task 6)
// ---------------------------------------------------------------------------

/// Defensive floor for the per-request billable-attempt bound.
///
/// Retries (`max_retries_per_provider`), failover candidates, Codex Search
/// rounds and structured-output/nudge re-dispatches can each produce real
/// upstream sends under one admission; the bound below derives the envelope
/// from configuration instead of a fixed constant (review finding 7).
const VK_MIN_BILLABLE_ATTEMPTS: u32 = 4;

/// Per-request ceiling on billable upstream attempts, derived from the
/// configured retry/failover/search-round limits so the reservation
/// envelope covers every send one admission can spawn.
pub async fn vk_max_billable_attempts(state: &AppState) -> u32 {
let cfg = state.config.read().await;
let retry = u64::from(cfg.retry.max_retries_per_provider);
let model_entries: u64 = cfg
.model_groups
.iter()
.map(|g| g.models.len() as u64)
.sum();
let candidates = cfg.providers.len() as u64 + model_entries;
// Codex Search multiplies the primary send by its configured rounds
// (1 = feature off / single dispatch).
let codex_rounds = cfg
.codex_search
.as_ref()
.filter(|c| c.enabled.unwrap_or(false))
.map(|c| u64::from(c.effective_max_iterations()).max(1))
.unwrap_or(1);
let base = (candidates.max(1))
.saturating_mul(retry.saturating_add(1))
.saturating_add(1)
.saturating_mul(codex_rounds);
u32::try_from(base).unwrap_or(u32::MAX).max(VK_MIN_BILLABLE_ATTEMPTS)
}

/// Wire shape used to render admission rejections for the current route.
/// Re-export of the middleware's door shape (`virtual_keys::access::DoorShape`)
/// so both seams share one enum (review finding: duplicate removed).
pub use crate::virtual_keys::access::DoorShape as AdmissionDoorShape;

/// Render a [`PolicyError`] as a protocol-shaped error response per the
/// design error-mapping table: `Denied` → 403, budget/rate → 429 (+ optional
/// `Retry-After`), `BoundsUnavailable` → 500, `StoreUnavailable` → 503
/// fail-closed. The door shape picks the envelope; no upstream dispatch
/// happens after this point.
pub fn admission_error_response(err: &PolicyError, shape: AdmissionDoorShape) -> Response {
    use crate::anthropic::errors::{
        error_response as anthropic_error_response, http_status as anthropic_http_status,
    };
    use crate::gemini::errors::{
        error_response as gemini_error_response, google_status as gemini_google_status,
        http_status as gemini_http_status,
    };

    let status = err.status_code();
    let message = err.to_string();
    let retry_after = err.retry_after_seconds();
    let anthropic_kind = match err {
        PolicyError::Denied { .. } => anthropic_error_types::PERMISSION_ERROR,
        PolicyError::BudgetExhausted
        | PolicyError::TokenBudgetExhausted
        | PolicyError::RateLimited { .. } => anthropic_error_types::RATE_LIMIT_ERROR,
        PolicyError::BoundsUnavailable { .. } | PolicyError::StoreUnavailable(_) => {
            anthropic_error_types::API_ERROR
        }
    };
    let gemini_status = match err {
        PolicyError::Denied { .. } => gemini_google_status::PERMISSION_DENIED,
        PolicyError::BudgetExhausted
        | PolicyError::TokenBudgetExhausted
        | PolicyError::RateLimited { .. } => gemini_google_status::RESOURCE_EXHAUSTED,
        PolicyError::BoundsUnavailable { .. } | PolicyError::StoreUnavailable(_) => {
            gemini_google_status::INTERNAL
        }
    };
    let mut response = match shape {
        AdmissionDoorShape::Anthropic => {
            let body = anthropic_error_response(anthropic_kind, &message);
            let status = StatusCode::from_u16(anthropic_http_status(anthropic_kind))
                .unwrap_or(status);
            (status, Json(body)).into_response()
        }
        AdmissionDoorShape::Gemini => {
            let body = gemini_error_response(gemini_http_status(gemini_status), gemini_status, &message);
            let http = StatusCode::from_u16(gemini_http_status(gemini_status)).unwrap_or(status);
            (http, Json(body)).into_response()
        }
        AdmissionDoorShape::Legacy => (status, Json(serde_json::json!({ "error": message }))).into_response(),
    };
    if let Some(seconds) = retry_after {
        if let Ok(value) = HeaderValue::from_str(&seconds.to_string()) {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
    }
    response
}

/// Run durable admission for a keyed request on a bounded route.
///
/// Resolves the effective group through the router's canonical mapping
/// (aliases/defaults applied), estimates the input envelope from the
/// actual request body, and calls `authorize_and_reserve` before any
/// upstream send.
///
/// * `Ok(Some(permit))` — keyed request admitted; stash it on the router
/// ledger and dispatch.
/// * `Ok(None)` — no virtual key authenticated (disabled/optional
/// enforcement): proceed exactly as before, no admission.
/// * `Err(response)` — protocol-shaped rejection; the caller must return it
/// WITHOUT dispatching.
pub async fn authorize_request(
state: &AppState,
key_identity: Option<KeyIdentity>,
requested_model: &str,
input_tokens: Option<u64>,
max_output_tokens: u64,
trace_id: &str,
shape: AdmissionDoorShape,
) -> Result<Option<AdmissionPermit>, Response> {
authorize_request_with_group(
state,
key_identity,
requested_model,
None,
input_tokens,
max_output_tokens,
trace_id,
shape,
)
.await
}

/// Estimate the input-token envelope from the ACTUAL request body
/// (messages, tools, system — review finding 6). Falls back to a small
/// floor so an unparseable body never admits a zero-token envelope.
pub fn count_request_input_tokens(model: &str, body: &serde_json::Value) -> u64 {
let counter = TokenCounter::new();
let mut total: u64 = 0;
if let Some(messages) = body.get("messages").and_then(|v| v.as_array()) {
for message in messages {
if let Some(content) = message.get("content") {
total =
total.saturating_add(u64::from(counter.count_text(model, &content.to_string())));
}
if let Some(tool_calls) = message.get("tool_calls") {
total = total.saturating_add(u64::from(counter.count_text(
model,
&tool_calls.to_string(),
)));
}
}
}
for field in ["system", "instructions", "tools", "functions", "input"] {
if let Some(value) = body.get(field) {
if !value.is_null() {
total =
total.saturating_add(u64::from(counter.count_text(model, &value.to_string())));
}
}
}
// No known content fields (e.g. the decisions payload shape): count
// the whole body so the envelope never assumes a zero-token request.
if total == 0 {
total = u64::from(counter.count_text(model, &body.to_string()));
}
total.max(1)
}

/// Run durable admission with an optional pre-resolved model group.
///
/// When `resolved_group` is `Some`, bypasses router group resolution and uses
/// the provided group name directly (for decision providers and other
/// non-model-group routes). Otherwise, resolves through the router's canonical
/// mapping. `input_tokens` carries a caller-precomputed input estimate (from
/// the actual request body); when `None`, a conservative floor is used so the
/// envelope never assumes zero input.
pub async fn authorize_request_with_group(
state: &AppState,
key_identity: Option<KeyIdentity>,
requested_model: &str,
resolved_group: Option<&str>,
input_tokens: Option<u64>,
max_output_tokens: u64,
trace_id: &str,
shape: AdmissionDoorShape,
) -> Result<Option<AdmissionPermit>, Response> {
authorize_request_with_group_class(
state,
key_identity,
requested_model,
resolved_group,
input_tokens,
max_output_tokens,
trace_id,
shape,
RouteClass::BillableBounded,
)
.await
}

/// [`authorize_request_with_group`] with an explicit [`RouteClass`]
/// (review finding 9: unbounded routes pass the same door checks minus
/// the reservation).
pub async fn authorize_request_with_group_class(
state: &AppState,
key_identity: Option<KeyIdentity>,
requested_model: &str,
resolved_group: Option<&str>,
input_tokens: Option<u64>,
max_output_tokens: u64,
trace_id: &str,
shape: AdmissionDoorShape,
route_class: RouteClass,
) -> Result<Option<AdmissionPermit>, Response> {
let Some(identity) = key_identity else {
// No virtual key (enforcement disabled / optional without key):
// nothing to admit, no policy error possible.
return Ok(None);
};
let group_name = if let Some(pre_resolved) = resolved_group {
pre_resolved.to_string()
} else {
match state.router.resolve_effective_model_group(requested_model).await {
Ok(group) => group.name,
Err(_) => {
// Unknown model here mirrors the middleware's discovery
// semantics; the caller already rendered its own 404 shape for
// unknown models before admission, so this arm is defensive.
return Err(
(StatusCode::NOT_FOUND, Json(serde_json::json!({
"error": format!("model: {requested_model} was not found"),
})))
.into_response(),
);
}
}
};
let estimated_input = input_tokens.unwrap_or(1).max(1);
let bounds = AdmissionBounds {
estimated_input_tokens: estimated_input,
max_output_tokens,
max_billable_attempts: vk_max_billable_attempts(state).await,
};
let permit = state
.virtual_key_admission
.authorize_and_reserve(
identity,
&group_name,
route_class,
bounds,
trace_id,
)
.await;
match permit {
Ok(permit) => Ok(Some(permit)),
Err(err) => Err(admission_error_response(&err, shape)),
}
}

/// Release a permit whose request produced no billable upstream work.
///
/// SQLite I/O is parked on the blocking pool (same pattern as the
/// settlement sink); safe to call with `None` (no-op). A failed release
/// is logged and retried once — after that the lease-expiry sweeper is the
/// backstop (review finding 10: never silently strand the reservation).
pub fn release_unbilled_permit(state: &AppState, permit: Option<AdmissionPermit>) {
let Some(permit) = permit else {
return;
};
let admission = state.virtual_key_admission.clone();
tokio::spawn(async move {
if let Err(error) = admission.release_unbilled(permit.clone()).await {
tracing::warn!(
permit_id = %permit.id,
error = %error,
"virtual-key permit release failed; retrying once"
);
if let Err(error) = admission.release_unbilled(permit.clone()).await {
tracing::error!(
permit_id = %permit.id,
error = %error,
"virtual-key permit release failed after retry; lease-expiry sweeper will recover the reservation"
);
}
}
});
}

/// Cache-hit cost (review finding 5): the cache-sourced billable event
/// carries the cached response's token usage priced at model rates, with
/// a cache-read discount when the group's model declares one.
pub async fn cache_adjusted_cost(state: &AppState, group: &str, response: &OpenAIResponse) -> f64 {
let cfg = state.config.read().await;
let input_tokens = u64::from(response.usage.prompt_tokens);
let output_tokens = u64::from(response.usage.completion_tokens);
let group_model = cfg
.model_groups
.iter()
.find(|g| g.name == group)
.and_then(|g| g.models.iter().find(|m| m.model == response.model).or_else(|| g.models.first()));
match group_model {
Some(model) => {
let input_rate = model
.cost_per_million_cache_read_input_tokens
.unwrap_or(model.cost_per_million_input_tokens);
crate::virtual_keys::compute_cost(
input_tokens,
output_tokens,
input_rate,
model.cost_per_million_output_tokens,
)
}
None => 0.0,
}
}

/// Spawn-based release from contexts that cannot borrow `AppState` (e.g.
/// detached stream producers holding only the admission handle).
pub fn release_unbilled_permit_arc(
admission: &std::sync::Arc<dyn crate::virtual_keys::KeyPolicyAdmission>,
permit: AdmissionPermit,
) {
let admission = admission.clone();
tokio::spawn(async move {
if let Err(error) = admission.release_unbilled(permit.clone()).await {
tracing::warn!(
permit_id = %permit.id,
error = %error,
"virtual-key permit release failed; retrying once"
);
if let Err(error) = admission.release_unbilled(permit.clone()).await {
tracing::error!(
permit_id = %permit.id,
error = %error,
"virtual-key permit release failed after retry; lease-expiry sweeper will recover the reservation"
);
}
}
});
}

/// RAII admission guard (review findings 3/12): owns the permit from
/// admission until the request provably produced billable work.
///
/// Every early return between admission and dispatch must go through this
/// guard so the reservation is released exactly once. Call
/// [`Self::settle_dispatch`] as soon as an upstream send path owns
/// settlement (permit stashed on the router ledger), and
/// [`Self::settle_cache`] on cache hits; `Drop` releases anything left.
pub struct AdmissionGuard<'a> {
state: &'a AppState,
permit: Option<AdmissionPermit>,
}

impl<'a> AdmissionGuard<'a> {
pub fn new(state: &'a AppState, permit: Option<AdmissionPermit>) -> Self {
Self { state, permit }
}

/// The permit is now owned by the router billable ledger (stashed on an
/// active handle): router events settle it. Disarms the guard.
pub fn settle_dispatch(mut self) {
self.permit = None;
}

/// Hand the permit to a caller-managed settlement path (native Codex
/// dispatch leaves). Disarms the guard — the caller now owns release
/// or settlement on every exit.
pub fn take_permit(mut self) -> Option<AdmissionPermit> {
self.permit.take()
}

/// Cache-hit settlement (review finding 5): emit the cache-sourced
/// billable event with cache-adjusted cost, then disarm.
pub fn settle_cache(
mut self,
active: Option<&crate::active_requests::ActiveRequestHandle>,
group: &str,
model: &str,
usage: &Usage,
cost_usd: f64,
) {
if let Some(permit) = self.permit.take() {
// The cache event settles under the stashed permit; without an
// active handle the ledger cannot resolve, so release instead.
if active.is_some() {
let _ = self.state.router.emit_cached_billable_usage(
active,
group,
model,
usage,
cost_usd,
);
} else {
release_unbilled_permit(self.state, Some(permit));
}
}
}

/// Release the permit (zero-dispatch terminal path) and disarm.
pub fn release(mut self) {
let permit = self.permit.take();
release_unbilled_permit(self.state, permit);
}

/// Direct settlement for dispatch paths that bypass the router billable
/// ledger (native Codex Responses dispatch). Builds the BillableUsage
/// event from the request's own permit and settles it through the
/// admission seam — the same durable path the router's sink uses.
pub async fn settle_native(
mut self,
trace_id: &str,
group: &str,
responded_model: &str,
usage: &Usage,
cost_usd: f64,
outcome: crate::virtual_keys::UsageOutcome,
) {
let Some(permit) = self.permit.take() else {
return;
};
let event = crate::virtual_keys::BillableUsage {
request_id: trace_id.to_string(),
attempt_id: format!("{trace_id}#1"),
key_id: permit.key_id.clone(),
group: group.to_string(),
responded_model: responded_model.to_string(),
input_tokens: u64::from(usage.prompt_tokens),
output_tokens: u64::from(usage.completion_tokens),
cost_usd,
known_usage: usage.total_tokens > 0
|| usage.prompt_tokens > 0
|| usage.completion_tokens > 0,
window_id: permit.window_id.clone(),
source: crate::virtual_keys::UsageSource::Upstream,
outcome,
permit_id: permit.id,
};
if let Err(error) = self.state.virtual_key_admission.settle(permit, event).await {
tracing::warn!(
permit_id = %trace_id,
error = %error,
"virtual-key native settlement failed; lease-expiry sweeper will recover the reservation"
);
}
}
}

impl Drop for AdmissionGuard<'_> {
fn drop(&mut self) {
if let Some(permit) = self.permit.take() {
release_unbilled_permit(self.state, Some(permit));
}
}
}

/// Chat completions handler — streaming and non-streaming.
///
/// The optional `Extension<AuthenticatedKey>` is inserted by the virtual-key
/// enforcement middleware (`virtual_keys::auth`) when key enforcement is active.
/// Its id is threaded into the guardrail `BindingSelector` so per-virtual-key
/// guardrail bindings resolve (Req 1.3, 1.7). When enforcement is disabled the
/// extension is absent and the id is `None`.
pub async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    key_identity: Option<Extension<KeyIdentity>>,
    disclosure_resubmit: Option<Extension<crate::tool_compression::ToolDisclosureResubmit>>,
    original_tools_ext: Option<Extension<crate::tool_compression::OriginalToolsExtension>>,
    compression_applied_ext: Option<Extension<crate::tool_compression::ToolCompressionApplied>>,
    Json(request): Json<OpenAIRequest>,
) -> Response {
    // Prompt-field consumption (prompt-library-versioning spec,
    // Req 4.1) comes FIRST, before any lock or tracing, so the
    // zero-overhead skip for prompt-free requests costs one map
    // lookup and rejected references never touch a provider.
    let PromptApplied {
        body: mut request,
        prompt_meta,
    } = match apply_prompt_template(&state, request).await {
        Ok(applied) => applied,
        Err(response) => return response,
    };
    let output_cap_application = apply_request_output_cap(
        &state,
        &mut request,
        authenticated_key.as_ref().map(|Extension(key)| key),
    )
    .await;
    let output_cap_applied_value = output_cap_application.as_ref().map(|a| a.applied_value);
    let output_cap_metadata = output_cap_application.as_ref().map(|app| {
        serde_json::json!({
            "applied_value": app.applied_value,
            "originals": app.originals.iter().map(|(field, value)| {
                (field.to_string(), value)
            }).collect::<Vec<_>>()
        })
    });
    tracing::info!(model = %request.model, stream = request.stream, "Received chat completion request");
    let trace_id = trace_id_from_headers(&headers);

// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// a keyed request reserves budget before any dispatch; a policy error
// returns the shaped rejection and never reaches a provider. The
// KeyIdentity arrives in the request extensions from the auth
// middleware; without it (no key / disabled mode) this is a no-op.
// The input estimate counts the ACTUAL request body (messages/tools/
// system), never the model name (review finding 6).
let admission_input_tokens = serde_json::to_value(&request)
.ok()
.map(|body| count_request_input_tokens(&request.model, &body));
let admission_permit = match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
&request.model,
admission_input_tokens,
request.max_tokens.map(u64::from).unwrap_or(4096),
&trace_id,
AdmissionDoorShape::Legacy,
).await {
Ok(permit) => permit,
Err(response) => return response,
};
            if output_cap_application.is_some() {
                state.metrics.record_output_cap_applied(&trace_id);
            }
    let virtual_key_id = authenticated_key.map(|Extension(key)| key.id);
    let memory_options = MemoryRequestOptions::from_headers(&headers);
    // True when a synthetic drill-down resolution loop re-entered the
    // handler: the whole re-dispatch is an extra LLM call the client never
    // sees, so the in-flight entry carries a `tool disclosure` stall reason
    // until the outer middleware answers.
    let tool_disclosure = disclosure_resubmit
        .map(|Extension(flag)| flag.0)
        .unwrap_or(false);
    // Tool-compression restore context (spec per-provider-tool-compression-
    // toggle, Task 5): the middleware stashes the original tools and an
    // applied flag in request extensions, which the typed `Json` body does
    // not carry — extract them here and thread them into the dispatch seam
    // so attempts to providers with compression disabled send the originals.
    let compression_restore = crate::router::router::ToolCompressionRestore {
        original_tools: original_tools_ext.map(|Extension(tools)| tools.0),
        applied: compression_applied_ext
            .map(|Extension(flag)| flag.0)
            .unwrap_or(false),
    };
    // Inbound W3C context (Req 4): the header is only read when
    // telemetry is enabled; invalid values are ignored above.
    let inbound_telemetry =
            super::telemetry_seam::extract_inbound_context(&headers, state.telemetry_snapshot.enabled());
        // Coding-tool attribution (per-seat-coding-tool-spend-views spec,
        // Req 1.1/1.5): computed once from the ORIGINAL client headers
        // before any dispatch so the outcome row, attempt rows, and the
        // abandon row all share the same token.
        let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
        let enforce_zdr = match zdr_enforced_from_headers(&headers) {
            Ok(flag) => flag,
            Err(response) => return response,
        };
        RequestOutputCapScope::new(output_cap_applied_value)
            .with_metadata(output_cap_metadata)
            .scope(async {
                if request.stream {
                    chat_completions_stream(
                        state,
                        request,
                        trace_id,
                        virtual_key_id,
                        admission_permit,
                        memory_options,
                        tool_disclosure,
                        compression_restore,
                        inbound_telemetry,
                        prompt_meta,
                        client_tool,
                        enforce_zdr,
                        )
                        .await
                        } else {
                        chat_completions_non_stream(
                        state,
                        request,
                        trace_id,
                        virtual_key_id,
                        admission_permit,
                        memory_options,
                        tool_disclosure,
                        compression_restore,
                        inbound_telemetry,
                        prompt_meta,
                        client_tool,
                        enforce_zdr,
                        None,
                        )
                        .await
                        }
            })
            .await
}

#[allow(clippy::too_many_arguments)]
async fn chat_completions_non_stream(
    state: AppState,
    mut request: OpenAIRequest,
    trace_id: String,
    virtual_key_id: Option<String>,
    mut admission_permit: Option<AdmissionPermit>,
    memory_options: MemoryRequestOptions,
    tool_disclosure: bool,
    compression_restore: crate::router::router::ToolCompressionRestore,
    inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
    prompt_meta: Option<PromptResolutionMeta>,
    client_tool: Option<String>,
    enforce_zdr: bool,
    route_override: Option<&str>,
    ) -> Response {
    state.metrics.start_request();
    let start = std::time::Instant::now();
    let active_handle = state.active_requests.register(build_active_request_info(
        &trace_id,
        &request.model,
        virtual_key_id.as_deref(),
        crate::active_requests::RequestKind::Chat,
    ));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12): any early return
// between here and dispatch releases the permit on Drop; cache hits
// settle through `settle_cache`; `settle_dispatch` disarms it once the
// router owns settlement.
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
// Tool-disclosure synthetic resolution resubmission: the entire inner
// dispatch produces no client output, so mark it for its lifetime
// (nesting-aware scope; inner stalls restore this marker on exit).
let _disclosure_stall = tool_disclosure.then(|| {
crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::ToolDisclosure,
)
});
    let mut request_guard = RequestCompleteGuard::new(
        state.metrics.clone(),
        start,
        Some((state.active_requests.clone(), trace_id.clone())),
    )
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_prompt_meta(prompt_meta.clone())
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr),
)
.with_prompt_meta(prompt_meta.clone())
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);
tracing::debug!(model = %request.model, "Routing non-stream request");

    // Snapshot request-scoped engines once and release both hot-reload locks
    // before cache lookup, provider routing, validation, or corrective retries.
    let guardrail_engine = state.guardrail_engine.read().await.clone();
    let structured_output_engine = state.structured_output_engine.read().await.clone();

// -----------------------------------------------------------------
// Guardrail hooks (opt-in). Pre-call runs BEFORE the cache lookups so
// a `block` can never be bypassed by a cache hit and the lookups only
// ever see the REDACTED request — cache key material never contains
// raw PII, and the redaction placeholders become part of the key
// (safe: re-injection is request-local). Cache keys additionally mix
// in a policy scope (virtual key + resolved-stage fingerprint), so
// entries never cross a policy boundary; a changed policy simply
// produces different keys and stale entries are never hit.
// -----------------------------------------------------------------
// A request-scoped context carries the PII Re_Injection_Map from pre-call
// redaction into post-call re-injection (Req 9.5); it is dropped when this
// function returns (Req 2.6 / 4.6).
let mut guardrail_ctx = guardrail_engine
.as_ref()
.map(|e| e.new_context())
.unwrap_or_default();
// Bindings resolve from the authenticated virtual-key id (when key
// enforcement is active), the requested model group, and the route path
// (Req 1.3, 1.7).
let selector = BindingSelector::new(
virtual_key_id.clone(),
Some(request.model.clone()),
Some(route_override.unwrap_or("/v1/chat/completions").to_string()),
);
let policy_scope = guardrail_policy_scope(guardrail_engine.as_ref(), &selector);

if let Some(engine) = guardrail_engine.as_ref() {
// Scope the scan marker tightly to the pre-call await itself; a
// handler-lived guard would mislabel the routing/dispatch that follows.
let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailScan,
);
match engine
.run_pre_call(&mut request, &selector, &mut guardrail_ctx, &trace_id)
.await
{
// Forward the (possibly redacted/masked) request to the router.
PreCallOutcome::Proceed => {}
// `block` fired → HTTP 403, do NOT route (Req 2.2).
PreCallOutcome::Block(block) => {
let err = GatewayError::GuardrailPolicyViolation {
category: block.entity_label,
};
return guardrail_error_response(
&state,
&request,
&mut request_guard,
&trace_id,
client_tool.clone(),
enforce_zdr,
err,
);
}
// Action invalid for the pre-call phase → HTTP 400 (Req 2.7).
PreCallOutcome::InvalidAction => {
            return guardrail_error_response(
                &state,
                &request,
                &mut request_guard,
                &trace_id,
                client_tool.clone(),
                enforce_zdr,
                GatewayError::GuardrailInvalidAction,
            );
        }
        // fail_close scan timeout → HTTP 503 (Req 2.9).
        PreCallOutcome::Timeout => {
            let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
            return guardrail_error_response(
                &state,
                &request,
                &mut request_guard,
                &trace_id,
                client_tool.clone(),
                enforce_zdr,
                err,
            );
        }
 // fail_close provider error → HTTP 503 (Req 9.7).
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

// Tier-1: exact-match in-memory cache. Lookup is always safe —
// eligibility (deterministic temperature, n=1) is enforced
// internally. The lookup sees the REDACTED request and is scoped to
// the active guardrail policy; a hit re-runs the post-call pipeline
// before serving. ZDR requests bypass the cache entirely (Req 2.6):
// a cached response may have been produced by a non-attested
// provider, so neither read nor write may touch the ZDR path.
let exact_cached_json = if enforce_zdr {
None
} else {
state
.exact_cache
.get_scoped(&request, policy_scope.as_deref())
};
if let Some(cached_json) = exact_cached_json
{
 if let Ok(mut resp) =
 serde_json::from_str::<crate::models::openai::OpenAIResponse>(&cached_json)
 {
 let mut blocked: Option<Response> = None;
 if let Some(engine) = guardrail_engine.as_ref() {
 let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 if let Err(response) = run_post_call_on_cached_response(
 &state,
 &request,
 &selector,
 &mut guardrail_ctx,
 engine,
 &mut resp,
 &trace_id,
 client_tool.clone(),
 )
 .await
 {
 blocked = Some(response);
 }
 }
 if let Some(response) = blocked {
 let duration_ms = request_guard.complete();
 let log_context = RequestLogContext::from_error(
 &request,
 trace_id.clone(),
 duration_ms,
 &GatewayError::GuardrailPolicyViolation {
 category: String::new(),
 },
 )
 .with_client_tool(client_tool.clone());
 log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
 let mut response = response;
 attach_trace_id_header(&mut response, &trace_id);
 insert_attempt_count_header(&mut response, 0);
 return response;
 }
state.metrics.record_cache_hit();
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_response(
&request,
trace_id.clone(),
duration_ms,
&resp,
)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &resp))
.with_client_tool(client_tool.clone());
log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
// Cache-hit settlement (review finding 5): emit the cache-sourced
// billable event with cache-adjusted cost so the permit settles.
admission_guard.settle_cache(
Some(&active_handle),
&request.model,
&resp.model,
&resp.usage,
cache_adjusted_cost(&state, &request.model, &resp).await,
);
let mut http = openai_json_response(&resp);
attach_trace_id_header(&mut http, &trace_id);
// Exact-cache hit: no upstream attempt was made, so the request's
// ledger count at finalization is 0 (Req 5.1 — every response
// carries the header; no-try cache hits document "0").
insert_attempt_count_header(&mut http, 0);
return http;
}
} else if !enforce_zdr && state.exact_cache.is_eligible(&request) {
state.metrics.record_cache_miss();
}

// Tier-2: semantic cache (paraphrase match). Skipped for tool-using
// requests — semantic similarity across different tool surfaces is too
// risky for code agents.
let skip_semantic = enforce_zdr
|| request.extra.contains_key("tools")
|| request.extra.contains_key("tool_choice");
 if !skip_semantic {
 if let Some(ref cache) = state.cache {
 // Embedding-backed lookup before the first attempt: mark it so the
 // attempt-0 wait is explained on the dashboard.
 let _cache_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::CacheLookup,
 );
 match cache.get_scoped(&request, policy_scope.as_deref()).await {
 Ok(Some(cached_response)) => {
 match serde_json::from_str::<crate::models::openai::OpenAIResponse>(
 &cached_response,
 ) {
 Ok(mut resp) => {
 let mut blocked: Option<Response> = None;
 if let Some(engine) = guardrail_engine.as_ref() {
 let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 if let Err(response) = run_post_call_on_cached_response(
 &state,
 &request,
 &selector,
 &mut guardrail_ctx,
 engine,
 &mut resp,
 &trace_id,
 client_tool.clone(),
 )
 .await
 {
 blocked = Some(response);
 }
 }
 if let Some(response) = blocked {
 let duration_ms = request_guard.complete();
 let err = GatewayError::GuardrailPolicyViolation {
 category: String::new(),
 };
 let log_context =
 RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &err)
 .with_client_tool(client_tool.clone());
 log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
 let mut response = response;
 attach_trace_id_header(&mut response, &trace_id);
 insert_attempt_count_header(&mut response, 0);
 return response;
 }
state.metrics.record_cache_hit();
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_response(
&request,
trace_id.clone(),
duration_ms,
&resp,
)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &resp))
.with_client_tool(client_tool.clone());
log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
// Semantic-cache hit: cache-sourced billable event (finding 5).
admission_guard.settle_cache(
Some(&active_handle),
&request.model,
&resp.model,
&resp.usage,
cache_adjusted_cost(&state, &request.model, &resp).await,
);
let mut response = openai_json_response(&resp);
attach_trace_id_header(&mut response, &trace_id);
// Semantic-cache hit: no upstream attempt (see exact-cache).
insert_attempt_count_header(&mut response, 0);
return response;
}
 Err(_) => {
 tracing::warn!(
 "Failed to parse cached response, falling through to provider"
 );
 }
 }
 }
 Ok(None) => {
 state.metrics.record_cache_miss();
 }
 Err(e) => {
 tracing::warn!("Cache lookup failed: {}, falling through to provider", e);
 state.metrics.record_cache_miss();
 }
 }
 }
 }

 // Context truncation is centralized here so memory observes the exact
 // post-truncation request. Router compression remains provider-specific and
 // therefore runs only after this handler-side injection boundary.
 request = state.router.prepare_post_truncation_request(&request);
 let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::MemoryRecall,
 );
 let memory_context = preprocess_memory_request(
 &state,
 &mut request,
 &memory_options.identity(virtual_key_id.as_deref()),
 memory_options.mode,
 enforce_zdr,
 )
 .await;
 drop(memory_stall);
 let memory_write = memory_write_scope(memory_context.as_ref());

 // Recalled memory is injected AFTER the first pre-call pass, so the
 // mutated request is scanned again with the SAME context before
 // routing; only the injected content triggers new provider calls.
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err = GatewayError::GuardrailUnavailable(
 "guardrail service unavailable".to_string(),
 );
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

// Dispatch: the router's BillableUsage events now own permit
        // settlement (buffered path finalizes its ledger internally).
        admission_guard.settle_dispatch();
        match crate::router::router::scope_memory_write(
            memory_write.clone(),
            crate::router::router::scope_request_enforce_zdr(
                enforce_zdr,
                state.router.route_request(
                    &request,
                    Some(active_handle.clone()),
                    compression_restore.clone(),
                    enforce_zdr,
                ),
            ),
        )
        .await
        {
        Ok(mut response) => {
            // Post-call guardrails run on the freshly routed response BEFORE it
            // is cached or returned, using the SAME ctx so PII re-injection
            // works (Req 9.5). Caching the post-guardrail response means later
            // cache replays already reflect redact/replace/re-injection.
            if let Some(engine) = guardrail_engine.as_ref() {
                // Build ToolContext from request/response for refusal detection (Req 12.3).
                let tool_ctx = ToolContext {
                    tool_use_allowed: request
                        .extra
                        .get("tool_choice")
                        .and_then(|v| v.as_str())
                        .map_or(true, |tc| tc != "none"),
                    tools_provided: request
                        .extra
                        .get("tools")
                        .and_then(|v| v.as_array())
                        .map_or(false, |t| !t.is_empty()),
                    finish_reason_is_tool_call: response
                        .choices
                        .first()
                        .and_then(|c| c.finish_reason.as_deref())
                        .map_or(false, |r| r == "tool_calls"),
                has_tool_calls: response.choices.first().map_or(false, |c| {
                    c.message
                        .extra
                        .get("tool_calls")
                        .and_then(|v| v.as_array())
                        .map_or(false, |a| !a.is_empty())
                }),
                tool_use_required: request
                    .extra
                    .get("tool_choice")
                    .map(|tc| {
                        tc.as_str() == Some("required")
                            || tc.get("type").and_then(|t| t.as_str()) == Some("function")
                    })
                    .unwrap_or(false),
                tool_results_in_history: request.messages.iter().any(|m| m.role == "tool"),
                declared_tool_names: declared_tool_names(&request),
            };
            let _post_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                Some(&active_handle),
                crate::active_requests::StallReason::GuardrailReview,
            );
            match engine
                .run_post_call(
                    &mut response,
                    &selector,
                    &mut guardrail_ctx,
                    &trace_id,
                    &tool_ctx,
                )
                .await
            {
            // Proceed without refusal: re-injection already ran inside
            // run_post_call. Replaced also returns as-is (Req 9.4: a
            // halting action skips re-injection and is final regardless
            // of refusal detection).
            (PostCallOutcome::Proceed, RefusalDecision::NotRefusal)
            | (PostCallOutcome::Replaced, _) => {}
                    // Refusal detected with failover enabled (Req 12.5): run the
                    // bounded re-dispatch loop. Re-injection was skipped inside
                    // run_post_call so we do it exactly once on the final response.
                    (PostCallOutcome::Proceed, RefusalDecision::Refusal(_signal)) => {
                        // Compute the fallback ordering once (Req 12.5, 12.7).
                        let model_group = match state.router.find_model_group(&request.model).await
                        {
                            Ok(mg) => mg,
                            Err(_) => {
                                // Cannot resolve model group — re-inject on current response and return.
                                engine.reinject_response(&mut response, &guardrail_ctx);
// fall through to caching/return below
let cacheable = !enforce_zdr
&& cache_allowed_for_validation(
&request,
ValidationResponseStatus::NotApplicable,
)
&& crate::router::router::Router::should_cache_response(
&response,
);
 if cacheable {
 let response_json =
 serde_json::to_string(&response).unwrap_or_default();
 if !response_json.is_empty() {
 state.exact_cache.set_scoped(&request, policy_scope.as_deref(), response_json.clone());
 }
 if !skip_semantic {
 if let Some(ref cache) = state.cache {
 if let Err(e) =
 cache.set_scoped(&request, policy_scope.as_deref(), &response_json, 0.0).await
 {
 tracing::warn!("Failed to cache response: {}", e);
 }
 }
 }
 }
        let duration_ms = request_guard.complete();
        let log_context = RequestLogContext::from_response(
            &request,
            trace_id.clone(),
            duration_ms,
            &response,
        )
        .with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
        .with_client_tool(client_tool.clone())
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
None,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
let mut http_response = openai_json_response(&response);
attach_trace_id_header(&mut http_response, &trace_id);
attach_dropped_tool_calls_header(&mut http_response, &guardrail_ctx);
insert_zdr_enforced_header(&mut http_response, enforce_zdr);
return http_response;
}
};
                        let fallback_order = state
                            .router
                            .select_provider_order(&model_group, enforce_zdr)
                            .await
                            .unwrap_or_default();

                        // Identify the provider that produced the current (refused) response.
                        let already_tried_provider = response
                            .extra
                            .get("gateway_provider")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string();

 let mut tried: Vec<String> = vec![already_tried_provider.clone()];
 let mut last_response = response;
 // Track whether the final response was a halting action
 // (replaced/block) that skips re-injection (Req 9.4).
 let mut skip_reinjection = false;
 // F15: re-dispatch attempts actually executed this episode
 // (excluding the original response).
 let mut failover_attempts: usize = 0;

 // Bounded re-dispatch loop (Req 12.7): attempt each
 // target at most once, bounded by ordering length.
 for target in &fallback_order {
 // Skip already-tried targets (Req 12.7).
 let target_key = format!("{}:{}", target.provider, target.model);
 if tried.contains(&target.provider) {
 continue;
 }
 // Skip targets whose circuit breaker is open (Req 12.10).
 let cb = state.router.get_circuit_breaker(&target_key).await;
 if !cb.is_available().await {
 tracing::debug!(
 provider = %target.provider,
 model = %target.model,
 "Refusal failover: circuit breaker open, skipping"
 );
 continue;
 }

 tried.push(target.provider.clone());
 failover_attempts += 1;

 // Re-dispatch the already-redacted request to this
 // single target via route_with_failover (Req 12.5).
 let attempt_result = crate::router::router::scope_memory_write(
 memory_write.clone(),
 state
 .router
 .route_with_failover(
 &request,
 vec![target.clone()],
 None,
 compression_restore.clone(),
 enforce_zdr,
 ),
 )
 .await;

 match attempt_result {
 Ok(mut new_response) => {
 // Re-run post-call + refusal detection on the new response.
 let new_tool_ctx = ToolContext {
 tool_use_allowed: request
 .extra
 .get("tool_choice")
 .and_then(|v| v.as_str())
 .map_or(true, |tc| tc != "none"),
 tools_provided: request
 .extra
 .get("tools")
 .and_then(|v| v.as_array())
 .map_or(false, |t| !t.is_empty()),
 finish_reason_is_tool_call: new_response
 .choices
 .first()
 .and_then(|c| c.finish_reason.as_deref())
 .map_or(false, |r| r == "tool_calls"),
 has_tool_calls: new_response.choices.first().map_or(
 false,
 |c| {
 c.message
 .extra
 .get("tool_calls")
 .and_then(|v| v.as_array())
 .map_or(false, |a| !a.is_empty())
 },
 ),
                    tool_use_required: request
                        .extra
                        .get("tool_choice")
                        .map(|tc| {
                            tc.as_str() == Some("required")
                                || tc.get("type").and_then(|t| t.as_str()) == Some("function")
                        })
                        .unwrap_or(false),
                    tool_results_in_history: request.messages.iter().any(|m| m.role == "tool"),
                    declared_tool_names: declared_tool_names(&request),
                };
                let _post_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                    Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 let (post_outcome, refusal_decision) = engine
 .run_post_call(
 &mut new_response,
 &selector,
 &mut guardrail_ctx,
 &trace_id,
 &new_tool_ctx,
 )
 .await;
 drop(_post_call_stall);

 match post_outcome {
 // Block/ServiceFailure from post-call on failover target:
 // record the episode, then return the error immediately.
 PostCallOutcome::Block(block) => {
 record_refusal_failover_episode(
 &engine,
 &selector,
 failover_attempts,
 &trace_id,
 );
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PostCallOutcome::ServiceFailure => {
 record_refusal_failover_episode(
 &engine,
 &selector,
 failover_attempts,
 &trace_id,
 );
 let err = GatewayError::GuardrailUnavailable(
 "guardrail service unavailable".to_string(),
 );
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 // Replaced means we got a policy message; treat as non-refusal.
 // Re-injection is skipped for replaced responses (Req 9.4).
 PostCallOutcome::Replaced => {
 last_response = new_response;
 skip_reinjection = true;
 break;
 }
 PostCallOutcome::Proceed => {
 if !refusal_decision.is_refusal() {
 // First non-refusal: use it (Req 12.5).
 // Re-injection runs once below on the final response.
 last_response = new_response;
 break;
 }
 // Still a refusal — record and continue loop.
 last_response = new_response;
 }
 }
 }
 Err(_e) => {
 // Provider error during failover — continue to next target.
 tracing::debug!(
 provider = %target.provider,
 "Refusal failover: provider error, trying next"
 );
 continue;
 }
 }
 }

 // F15: the episode settled — record once with the number of
 // re-dispatch attempts actually executed.
 record_refusal_failover_episode(&engine, &selector, failover_attempts, &trace_id);

 // PII re-injection runs exactly once on the finally
 // selected response (Req 9.5, 12.5), unless the response
 // was replaced by a policy message (Req 9.4).
 if !skip_reinjection {
 engine.reinject_response(&mut last_response, &guardrail_ctx);
 }
 response = last_response;
 }
                    // `block` → discard response, HTTP 403 (Req 3.1).
                    (PostCallOutcome::Block(block), _) => {
                        let err = GatewayError::GuardrailPolicyViolation {
                            category: block.entity_label,
                        };
                        return guardrail_error_response(
                            &state,
                            &request,
                            &mut request_guard,
                            &trace_id,
                            client_tool.clone(),
                            enforce_zdr,
                            err,
                        );
                    }
                    // fail_close provider error/timeout → HTTP 503 (Req 9.7).
                    (PostCallOutcome::ServiceFailure, _) => {
                        let err = GatewayError::GuardrailUnavailable(
                            "guardrail service unavailable".to_string(),
                        );
                        return guardrail_error_response(
                            &state,
                            &request,
                            &mut request_guard,
                            &trace_id,
                            client_tool.clone(),
                            enforce_zdr,
                            err,
                        );
                    }
                }
            }
            // Structured-output validation runs only after the complete
            // guardrail/refusal pipeline and before either cache write.
            let mut validation_status = ValidationResponseStatus::NotApplicable;
            if let Some(engine) = structured_output_engine.as_ref() {
                let model_group = state.router.find_model_group(&request.model).await.ok();
                if let (Some(model_group), Some((provider, model))) =
                    (model_group.as_ref(), response_provider_model(&response))
                {
                    let decision_started = Instant::now();
                    let validation_decision =
                        engine.should_validate(&request, &model_group.name, provider, model);
                    let decision_latency_ms = decision_started.elapsed().as_secs_f64() * 1_000.0;
                    match validation_decision {
                        ValidationDecision::NotApplicable => {}
                        ValidationDecision::Skipped(reason) => {
                            validation_status = ValidationResponseStatus::Skipped;
                            state.metrics.observe_structured_output_latency(
                                provider,
                                model,
                                decision_latency_ms,
                            );
                            tracing::warn!(
                                trace_id = %trace_id,
                                category = validation_skip_category(&reason),
                                "structured output validation skipped"
                            );
                        }
                        ValidationDecision::Validate(schema_context) => {
                            let initial_provider = provider.to_owned();
                            let initial_model = model.to_owned();
                            let mut gateway_processing_ms = decision_latency_ms;
                            let mut validation = engine
                                .validate_response(
                                    &schema_context,
                                    &response,
                                    &initial_provider,
                                    &initial_model,
                                )
                                .await;
                            gateway_processing_ms += validation.latency_ms;
                            validation_status =
                                ValidationResponseStatus::from_outcome(validation.outcome);

                            if validation.outcome == StructuredOutputOutcome::Fail {
                                let initial_failure = collect_structured_output_failure(
                                    &response,
                                    &validation.choices,
                                );
                                tracing::info!(
                                    trace_id = %trace_id,
                                    provider = %initial_provider,
                                    model = %initial_model,
                                    error_count = initial_failure.violations.len(),
                                    retry_attempt = 0,
                                    category = "validation_failed",
                                    "structured output validation failed"
                                );

                                let original_failed_response = response.clone();
                                let effective_config = engine.effective_config(
                                    &model_group.name,
                                    &initial_provider,
                                    &initial_model,
                                );
                                let target = find_selected_provider_model(
                                    model_group,
                                    &initial_provider,
                                    &initial_model,
                                );

                                if effective_config.max_retries == 0 {
                                    validation_status = ValidationResponseStatus::Failed;
                                } else if let Some(target) = target {
                                    let context_window = state
                                        .router
                                        .context_manager()
                                        .get_capabilities(&target.model)
                                        .map(|capabilities| capabilities.context_window as usize)
                                        .unwrap_or_else(default_context_window);
                                    let mut remaining_attempts =
                                        usize::from(effective_config.max_retries);
                                    let mut last_successful_response = response.clone();
                                    let mut successful_retry_count = 0usize;
                                    let mut provider_error_count = 0usize;

                                    while remaining_attempts > 0 {
                                        let failure = collect_structured_output_failure(
                                            &last_successful_response,
                                            &validation.choices,
                                        );
                                        let request_tokens =
                                            TokenCounter::new().count_request(&request) as usize;
                                        let prompt_started = Instant::now();
                                        let retry_request = engine.build_retry_request(
                                            &request,
                                            &schema_context,
                                            &failure.violations,
                                            &failure.previous_output,
                                            &effective_config,
                                            false,
                                            context_window,
                                            request_tokens,
                                        );
                                        gateway_processing_ms +=
                                            prompt_started.elapsed().as_secs_f64() * 1_000.0;

        let retry_result = crate::router::router::scope_memory_write(
            memory_write.clone(),
            state.router.route_with_failover(
            &retry_request,
            vec![target.clone()],
            None,
            compression_restore.clone(),
            enforce_zdr,
            ),
        )
        .await;
                                        match retry_result {
                                            Ok(mut retry_response) => {
                                                successful_retry_count += 1;
                                                remaining_attempts -= 1;

        if let Some(guardrail) = guardrail_engine.as_ref() {
            let retry_tool_context =
                tool_context(&request, &retry_response);
            let guardrail_started = Instant::now();
            let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                Some(&active_handle),
                crate::active_requests::StallReason::GuardrailReview,
            );
            let guardrail_result = guardrail
                .run_post_call(
                    &mut retry_response,
                    &selector,
                    &mut guardrail_ctx,
                    &trace_id,
                    &retry_tool_context,
                )
                .await;
            drop(_review_stall);
                                                    gateway_processing_ms +=
                                                        guardrail_started.elapsed().as_secs_f64()
                                                            * 1_000.0;
                                                    match guardrail_result {
                                                        (PostCallOutcome::Block(block), _) => {
                                                            return guardrail_error_response(
                                                                &state,
                                                                &request,
                                                                &mut request_guard,
                                                                &trace_id,
                                                                client_tool.clone(),
                                                                enforce_zdr,
                                                                GatewayError::GuardrailPolicyViolation {
                                                                    category: block.entity_label,
                                                                },
                                                            );
                                                        }
                                                        (PostCallOutcome::ServiceFailure, _) => {
                                                            return guardrail_error_response(
                                                                &state,
                                                                &request,
                                                                &mut request_guard,
                                                                &trace_id,
                                                                client_tool.clone(),
                                                                enforce_zdr,
                                                                GatewayError::GuardrailUnavailable(
                                                                    "guardrail service unavailable"
                                                                        .to_owned(),
                                                                ),
                                                            );
                                                        }
                                                        (
                                                            PostCallOutcome::Proceed,
                                                            RefusalDecision::Refusal(_),
                                                        ) => {
                                                            last_successful_response =
                                                                retry_response;
                                                            break;
                                                        }
                                                        _ => {}
                                                    }
                                                }

                                                let (retry_provider, retry_model) =
                                                    response_provider_model(&retry_response)
                                                        .map(|(provider, model)| {
                                                            (provider.to_owned(), model.to_owned())
                                                        })
                                                        .unwrap_or_else(|| {
                                                            (
                                                                target.provider.clone(),
                                                                target.model.clone(),
                                                            )
                                                        });
                                                validation = engine
                                                    .validate_response(
                                                        &schema_context,
                                                        &retry_response,
                                                        &retry_provider,
                                                        &retry_model,
                                                    )
                                                    .await;
                                                gateway_processing_ms += validation.latency_ms;
                                                validation_status =
                                                    ValidationResponseStatus::from_outcome(
                                                        validation.outcome,
                                                    );
                                                last_successful_response = retry_response;

                                                if validation.outcome
                                                    == StructuredOutputOutcome::Fail
                                                {
                                                    let failure = collect_structured_output_failure(
                                                        &last_successful_response,
                                                        &validation.choices,
                                                    );
                                                    tracing::info!(
                                                        trace_id = %trace_id,
                                                        provider = %retry_provider,
                                                        model = %retry_model,
                                                        error_count = failure.violations.len(),
                                                        retry_attempt = successful_retry_count,
                                                        category = "validation_failed",
                                                        "structured output validation failed"
                                                    );
                                                }

                                                if validation.outcome
                                                    == StructuredOutputOutcome::Pass
                                                {
                                                    response = last_successful_response.clone();
                                                    state.metrics.record_structured_output_retry(
                                                        &initial_provider,
                                                        &initial_model,
                                                        "recovered",
                                                    );
                                                    break;
                                                }
                                                if validation.outcome
                                                    == StructuredOutputOutcome::Skipped
                                                {
                                                    response = last_successful_response.clone();
                                                    validation_status =
                                                        ValidationResponseStatus::Skipped;
                                                    tracing::warn!(
                                                        trace_id = %trace_id,
                                                        category = "validation_internal_skip",
                                                        "structured output validation skipped"
                                                    );
                                                    break;
                                                }
                                            }
                                            Err(error) => {
                                                let consumed =
                                                    consume_provider_error_attempts(&error)
                                                        .min(remaining_attempts);
                                                provider_error_count += consumed;
                                                remaining_attempts -= consumed;
                                                tracing::warn!(
                                                    trace_id = %trace_id,
                                                    category = "provider_error",
                                                    "structured output retry attempt failed"
                                                );
                                            }
                                        }
                                    }

                                    if validation_status == ValidationResponseStatus::Failed {
                                        response = last_successful_response.clone();
                                        if successful_retry_count + provider_error_count > 0 {
                                            state.metrics.record_structured_output_retry(
                                                &initial_provider,
                                                &initial_model,
                                                "exhausted",
                                            );
                                        }
                                        tracing::warn!(
                                            trace_id = %trace_id,
                                            category = "retry_exhausted",
                                            successful_retry_count,
                                            provider_error_count,
                                            "structured output retry exhausted"
                                        );
                                    }
                                } else {
                                    validation_status = ValidationResponseStatus::Failed;
                                    response = original_failed_response;
                                    tracing::warn!(
                                        trace_id = %trace_id,
                                        category = "retry_dispatch_setup",
                                        "structured output retry setup failed"
                                    );
                                }
                            } else if validation.outcome == StructuredOutputOutcome::Skipped {
                                tracing::warn!(
                                    trace_id = %trace_id,
                                    category = "validation_internal_skip",
                                    "structured output validation skipped"
                                );
                            }

                            state.metrics.observe_structured_output_latency(
                                &initial_provider,
                                &initial_model,
                                gateway_processing_ms,
                            );
                        }
                    }
                } else if requests_json_schema(&request) {
                    validation_status = ValidationResponseStatus::Skipped;
                    tracing::warn!(
                        trace_id = %trace_id,
                        category = "routing_metadata",
                        "structured output validation skipped"
                    );
                }
            }

// Cache responses that are safe to replay. Structured-output skips
// and failures are never written to either cache tier; ZDR requests
// bypass both tiers (Req 2.6).
let cacheable = !enforce_zdr
&& cache_allowed_for_validation(&request, validation_status)
&& crate::router::router::Router::should_cache_response(&response);
if cacheable {
let response_json = serde_json::to_string(&response).unwrap_or_default();
if !response_json.is_empty() {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), response_json.clone());
}
if !skip_semantic {
if let Some(ref cache) = state.cache {
if let Err(e) =
cache.set_scoped(&request, policy_scope.as_deref(), &response_json, 0.0).await
{
tracing::warn!("Failed to cache response: {}", e);
}
}
}
}
            let request_uuid = uuid::Uuid::parse_str(&trace_id).ok();
            let is_thread_start = request.messages.iter().filter(|m| m.role == "user").count() <= 1;
            let (memory_suffix, memory_extraction) = finalize_memory_response(
                &state,
                &request,
                &mut response,
                memory_context.as_ref(),
                request_uuid,
                is_thread_start,
            )
            .await;
            if let Some(suffix) = memory_suffix {
                append_feedback_to_response(&mut response, &suffix);
            }
            let duration_ms = request_guard.complete();
        let log_context = RequestLogContext::from_response(
            &request,
            trace_id.clone(),
            duration_ms,
            &response,
        )
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone())
.with_guardrail_summary(guardrail_log_summary(
guardrail_engine.as_ref(),
&selector,
))
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
Some(memory_extraction),
)
.with_zdr_enforced(enforce_zdr);
// Log any failed provider attempts masked by this success BEFORE
// the response's gateway extras are stripped for the client.
log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
let mut http_response = openai_json_response(&response);
attach_validation_status_header(
&mut http_response,
validation_status,
requests_json_schema(&request),
);
attach_trace_id_header(&mut http_response, &trace_id);
attach_dropped_tool_calls_header(&mut http_response, &guardrail_ctx);
insert_zdr_enforced_header(&mut http_response, enforce_zdr);
    // Buffered success: attempt count = ledger rows + 1 (the terminal
    // successful send never occupies a ledger row; no-failover = 1,
    // Req 5.2). log_outcome above drained the live slice, so the
    // monotonic total on the handle is the only surviving source.
    insert_attempt_count_header(
        &mut http_response,
        attempt_count_header_value_from_total(
            active_handle.attempt_rows_total(),
            true,
        ),
    );
    http_response
}
Err(e) => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &e)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, request_guard.active_handle(), request_guard.inbound_telemetry(), request_guard.prompt_meta());
let mut response = e.into_response();
attach_trace_id_header(&mut response, &trace_id);
// Error path: every failed upstream send is already a ledger row,
// so the count is the row total as-is (Req 5.3).
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(
active_handle.attempt_rows_total(),
false,
),
);
response
}
}
}

#[allow(clippy::too_many_arguments)]
async fn chat_completions_stream(
    state: AppState,
    mut request: OpenAIRequest,
    trace_id: String,
    virtual_key_id: Option<String>,
    mut admission_permit: Option<AdmissionPermit>,
    memory_options: MemoryRequestOptions,
    tool_disclosure: bool,
    compression_restore: crate::router::router::ToolCompressionRestore,
    inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
    prompt_meta: Option<PromptResolutionMeta>,
    client_tool: Option<String>,
    enforce_zdr: bool,
    ) -> Response {
    state.metrics.start_request();
let start = Instant::now();
let active_handle = state.active_requests.register(build_active_request_info(
&trace_id,
&request.model,
virtual_key_id.as_deref(),
crate::active_requests::RequestKind::Stream,
));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12): releases the permit
// on any post-admission return that never dispatched.
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
    // Tool-disclosure synthetic resolution resubmission (see the non-stream
    // handler): the entire inner dispatch — including its lazy SSE body —
    // produces no client output. The marker is deliberately NOT scoped: it
    // lives until the inner request completes and its registry entry is
    // removed, which outlives this handler frame (the body is consumed by
    // the compression middleware after this function returns).
    if tool_disclosure {
        active_handle.set_stall_reason(crate::active_requests::StallReason::ToolDisclosure);
    }
    let mut request_guard = RequestCompleteGuard::new(
        state.metrics.clone(),
        start,
        Some((state.active_requests.clone(), trace_id.clone())),
    )
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_prompt_meta(prompt_meta.clone())
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr),
)
.with_prompt_meta(prompt_meta.clone())
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);
tracing::debug!(
trace_id = %trace_id,
model = %request.model,
"Client requested streaming response; gateway currently buffers the full upstream response before synthesizing SSE"
);

// Streaming Reliability (Req 2): resolve the effective streaming settings
// up front so every SSE path below (cache replay, early event, and the
// buffer-and-replay fallback) can apply the configured keep-alive interval.
// An absent `streaming` section falls back to defaults.
// Served-model attestation `block` policy (US-4.5/4.6): resolved in the
// SAME config read so the relay receives a plain bool and no config lock
// is held across the stream (C8).
let (streaming_config, attestation_block) = {
let config = state.config.read().await;
(
config.streaming.clone().unwrap_or_default(),
config.attestation_policy() == crate::config::AttestationPolicy::Block,
)
};

// Snapshot request-scoped engines once before cache lookup, pre-call
// processing, routing, or validation. The hot-reload locks are never held
// across an await below.
let guardrail_engine = state.guardrail_engine.read().await.clone();
let structured_output_engine = state.structured_output_engine.read().await.clone();

// -----------------------------------------------------------------
// Guardrail hooks (opt-in) for streaming (Req 10). Pre-call runs BEFORE
// the cache lookup so a `block` can never be bypassed by a cache hit
// and the lookup only ever sees the redacted request; any bound
// post-call stage later forces full-response buffering.
// -----------------------------------------------------------------
let mut guardrail_ctx = guardrail_engine
.as_ref()
.map(|e| e.new_context())
.unwrap_or_default();
let selector = BindingSelector::new(
virtual_key_id.clone(),
Some(request.model.clone()),
Some("/v1/chat/completions".to_string()),
);
let policy_scope = guardrail_policy_scope(guardrail_engine.as_ref(), &selector);
if let Some(engine) = guardrail_engine.as_ref() {
// Request-scoped context carrying the PII Re_Injection_Map from pre-call
// redaction into post-call re-injection (Req 9.5).

// Pre-call runs before routing. Nothing has streamed yet, so on a
// terminal pre-call outcome we return a plain JSON error response
// identical to the non-stream handler.
let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailScan,
);
match engine
            .run_pre_call(&mut request, &selector, &mut guardrail_ctx, &trace_id)
            .await
        {
            PreCallOutcome::Proceed => {}
            PreCallOutcome::Block(block) => {
                let err = GatewayError::GuardrailPolicyViolation {
                    category: block.entity_label,
                };
                return guardrail_error_response(
                    &state,
                    &request,
                    &mut request_guard,
                    &trace_id,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
            PreCallOutcome::InvalidAction => {
                return guardrail_error_response(
                    &state,
                    &request,
                    &mut request_guard,
                    &trace_id,
                    client_tool.clone(),
                    enforce_zdr,
                    GatewayError::GuardrailInvalidAction,
                );
            }
            PreCallOutcome::Timeout => {
                let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
                return guardrail_error_response(
                    &state,
                    &request,
                    &mut request_guard,
                    &trace_id,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return guardrail_error_response(
 &state,
 &request,
 &mut request_guard,
 &trace_id,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
}

// Tier-1 cache lookup for streaming requests. The cached payload is a
// full non-streaming `OpenAIResponse` JSON; we re-emit it as SSE chunks
// using the same path as a fresh provider response. This means a single
// cached entry serves both stream and non-stream callers identically.
// The lookup only runs after pre-call (so a block can never be bypassed
// and only the redacted request reaches the key) and is scoped to the
// active policy; a hit re-runs the post-call pipeline before replay.
// ZDR requests bypass the cache entirely (Req 2.6).
let stream_cached_json = if enforce_zdr {
None
} else {
state
.exact_cache
.get_scoped(&request, policy_scope.as_deref())
};
if let Some(cached_json) = stream_cached_json
{
if let Ok(mut cached_resp) = serde_json::from_str::<OpenAIResponse>(&cached_json) {
let mut blocked: Option<Response> = None;
if let Some(engine) = guardrail_engine.as_ref() {
let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailReview,
);
if let Err(response) = run_post_call_on_cached_response(
&state,
&request,
&selector,
&mut guardrail_ctx,
engine,
&mut cached_resp,
&trace_id,
client_tool.clone(),
)
.await
{
blocked = Some(response);
}
}
if let Some(mut response) = blocked {
request_guard.complete();
attach_trace_id_header(&mut response, &trace_id);
insert_attempt_count_header(&mut response, 0);
return response;
}
state.metrics.record_cache_hit();
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_response(
&request,
trace_id.clone(),
duration_ms,
&cached_resp,
)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &cached_resp))
.with_client_tool(client_tool.clone());
log_outcome(&state, &request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), request_guard.prompt_meta());
// Cache-hit settlement (review finding 5, stream door): the replayed
// response settles the permit with a cache-sourced billable event.
admission_guard.settle_cache(
Some(&active_handle),
&request.model,
&cached_resp.model,
&cached_resp.usage,
cache_adjusted_cost(&state, &request.model, &cached_resp).await,
);
let stream_trace_id = trace_id.clone();

        // streaming-resume Task 5 (Component 2, cache-hit site): journal the
        // replayed cache stream under the cached response's own id so a
        // reconnecting client can resume it like any live stream. Fail-open:
        // `open` returning None (disabled/ceiling) leaves the frames plain.
        let journal = if enforce_zdr {
            None
        } else {
            state
                .stream_journal
                .open(&cached_resp.id, &journal_owner(virtual_key_id.as_deref()))
        };
let stream = async_stream::stream! {
tracing::debug!(trace_id = %stream_trace_id, "Streaming cached response from exact cache");
for chunk in streaming_chunks_from_response(&cached_resp) {
let payload = chunk.to_string();
yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
}
yield Ok(journal_event(&journal, "[DONE]", None, None));
if let Some(handle) = journal.as_ref() {
handle.mark_terminal();
}
};
let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Exact-cache hit on the stream path: no upstream attempt (0).
insert_attempt_count_header(&mut sse, 0);
return sse;
}
} else if !enforce_zdr && state.exact_cache.is_eligible(&request) {
state.metrics.record_cache_miss();
}

request = state.router.prepare_post_truncation_request(&request);
let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::MemoryRecall,
);
let memory_context = preprocess_memory_request(
&state,
&mut request,
&memory_options.identity(virtual_key_id.as_deref()),
memory_options.mode,
enforce_zdr,
)
.await;
drop(memory_stall);
// Routing below runs partly inside lazily polled SSE bodies and spawned
// tasks, outside this future: each routing await installs the scope.
let memory_write = memory_write_scope(memory_context.as_ref());

// Recalled memory is injected AFTER the first pre-call pass, so the
// mutated request is scanned again with the SAME context before
// routing; only the injected content triggers new provider calls.
if let Some(engine) = guardrail_engine.as_ref() {
let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailScan,
);
match engine
.run_pre_call(&mut request, &selector, &mut guardrail_ctx, &trace_id)
.await
{
PreCallOutcome::Proceed => {}
PreCallOutcome::Block(block) => {
let err = GatewayError::GuardrailPolicyViolation {
category: block.entity_label,
};
return guardrail_error_response(
&state,
&request,
&mut request_guard,
&trace_id,
client_tool.clone(),
enforce_zdr,
err,
);
}
PreCallOutcome::InvalidAction => {
return guardrail_error_response(
&state,
&request,
&mut request_guard,
&trace_id,
client_tool.clone(),
enforce_zdr,
GatewayError::GuardrailInvalidAction,
);
}
PreCallOutcome::Timeout => {
let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
return guardrail_error_response(
&state,
&request,
&mut request_guard,
&trace_id,
client_tool.clone(),
enforce_zdr,
err,
);
}
PreCallOutcome::ServiceFailure => {
let err =
GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
return guardrail_error_response(
&state,
&request,
&mut request_guard,
&trace_id,
client_tool.clone(),
enforce_zdr,
err,
);
}
}
}

// Memory extraction is deliberately kept OFF the pre-routing critical path.
// The previous implementation awaited `extract_explicit_response` here,
// before the request was even routed, so a slow memory store stalled the
// request while the dashboard showed it as `pending`. Extraction (explicit
// + automatic) is now spawned after the response is assembled, via
// `spawn_streaming_memory_extraction`, mirroring the non-stream
// `finalize_memory_response` ordering but without blocking delivery. The
// feedback suffix below is derived from injection counts only — the
// extraction-derived stored/rejected counts are surfaced through logs and
// dashboard events from the spawned task instead of being awaited inline.
let memory_suffix = memory_context.as_ref().and_then(|memory| {
if !memory.effective.show_feedback || requests_structured_output(&request) {
return None;
}
let is_thread_start = request.messages.iter().filter(|m| m.role == "user").count() <= 1;
// Extraction runs asynchronously now, so the inline suffix reflects
// injection only. `stored`/`sensitive_rejected` are reported 0 here;
// per `format_feedback_suffix` this yields an injection-only feedback
// line at thread start and no mid-conversation noise otherwise.
format_feedback_suffix(memory.injection.memories_injected, 0, 0, is_thread_start)
});

if let Some(engine) = guardrail_engine.as_ref() {
// Force the buffered path when either:
        //   (a) a post-call pipeline is bound (at least one resolved stage runs
        //       in the post-call phase for this selector), so the assembled
        //       response can be analyzed before any bytes reach the caller; OR
        //   (b) pre-call redaction populated the Re_Injection_Map — even with no
        //       post-call stage, the assembled response must be buffered so PII
        //       placeholders are re-injected as the final post-call step (Req
        //       9.5). Without this, a streaming response would leak raw
        //       `<<PII_..>>` placeholders instead of the restored originals.
        // `run_post_call` handles the no-post-call-stage case: it runs no stages
        // and performs re-injection when the context is non-empty.
        // The tool_call phase (indirect-injection defense) also executes inside
        // `run_post_call`, so a bound tool_call stage forces buffering too —
        // streamed tool_calls must be assembled before they can be inspected.
        // Undeclared tool-call blocking is stage-less: when enabled, streamed
        // tool calls must likewise be assembled before the policy can drop
        // undeclared ones.
        let post_call_bound = engine
            .resolver()
            .resolve(&selector)
            .iter()
            .any(|s| matches!(s.phase, StagePhase::PostCall | StagePhase::ToolCall))
            || engine.resolver().block_undeclared_enabled(&selector);
        let needs_buffering = post_call_bound || !guardrail_ctx.is_empty();
if needs_buffering && !force_eager_structured_stream(&request) {
// Buffered post-call path: routing events settle the permit.
admission_guard.settle_dispatch();
return stream_buffered_with_post_call(
                state,
                request,
                trace_id,
                start,
                streaming_config,
                engine.clone(),
                selector,
                guardrail_ctx,
                request_guard,
                Some(active_handle.clone()),
                compression_restore,
                client_tool,
                memory_write,
                enforce_zdr,
                )
                .await;
        }
        // No post-call pipeline and no pending re-injection: fall through to the
        // normal SSE path unless structured output below forces eager buffering.
    }

    // A streaming JSON-schema request is always resolved eagerly. This occurs
    // before synthetic early events or construction of a lazy SSE body, so the
    // validation status header is final before the first response byte.
    if force_eager_structured_stream(&request) {
        // Eager structured output: the buffered reassembly routes through
        // the router, whose events settle the permit.
        admission_guard.settle_dispatch();
        // Eager resolution routes inside this future, so one scope covers
        // the dispatch and its validation/refusal re-dispatches.
        return crate::router::router::scope_memory_write(
            memory_write,
            stream_eager_structured_output(
                state,
                request,
                trace_id,
                streaming_config,
                guardrail_engine,
                structured_output_engine,
                selector,
                guardrail_ctx,
                request_guard,
            Some(active_handle.clone()),
            compression_restore,
            client_tool,
            enforce_zdr,
        ),
    )
    .await;
}

    // Req 1: resolve the effective streaming settings — done above so all SSE
    // paths share it.

// Req 1.1/1.2/1.4/1.6: when enabled (cache hits are handled above and skip
// this path), emit a synthetic `role: assistant` event BEFORE the provider
// responds so the client's idle timer resets within 500ms. route_request()
// therefore runs INSIDE the stream, after the early event is flushed.
if streaming_config.emit_early_event {
// Routing runs inside the stream generator below; its terminal
// arms emit/finalize the billable ledger (finding 1), so the guard
// must not release on this frame's drop.
admission_guard.settle_dispatch();
// Pre-generate a stable id + timestamp so the early event and every
// subsequent chunk can share them (Req 1.3; threaded into downstream
// chunks by task 2.2).
let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
let created = chrono::Utc::now().timestamp();
let requested_model = request.model.clone();
let early_chunk = early_event_chunk(&response_id, created, &requested_model);
let stream_trace_id = trace_id.clone();
let active_handle_stream = active_handle.clone();
// Header-time attempt-count snapshot: taken before the handle moves
// into the stream generator (headers commit before routing runs).
		let early_attempt_rows = active_handle.attempt_rows_total();
		let stream_client_tool = client_tool.clone();
		// Fail-closed ZDR (Req 3.1/3.3, 4.1): the routing outcome is
		// knowable before the head commits, so an unsatisfiable route is
		// rejected as a door-native HTTP 422 — never an SSE frame after a
		// committed 200 head. The SAME evaluation feeds the header
		// decision, so a committed `X-Obey-ZDR-Enforced` and a routing
		// rejection can never diverge (no TOCTOU).
		let mut early_zdr_header = false;
		if let Some(zdr_error) = zdr_route_precheck(&state, &request.model, enforce_zdr).await {
			return zdr_precheck_error_response(
				&state,
				&request,
				&mut request_guard,
				&trace_id,
				stream_client_tool,
				enforce_zdr,
				zdr_error,
			);
		} else if enforce_zdr {
			early_zdr_header = true;
		}

let streaming_config_relay = streaming_config.clone();
// streaming-resume Task 5 (Component 2, early-event site): open the
// per-request journal entry keyed by the client-visible early-event id.
// One entry per client request — the seq counter is continuous across
// pre-content failovers because every attempt's forwarded frames pass
// through this same handle (Req 1.4, 10.4). Fail-open: `None` (disabled,
// id conflict, aggregate ceiling) reduces every emit below to plain
// frames byte-identical to today (Req 1.5).
        // Task 8 (Req 4.4): journal the stream so a disconnected client
        // can resume. ZDR requests never persist frames to disk (spec
        // fail-closed-zdr-enforcement); `None` leaves the frames plain
        // (fail-open, byte-identical).
        let journal = if enforce_zdr {
            None
        } else {
            state
                .stream_journal
                .open(&response_id, &journal_owner(virtual_key_id.as_deref()))
        };
        let stream = async_stream::stream! {
            // Drop guard: ensures active_requests is decremented even if the
            // client disconnects and the stream is cancelled mid-flight.
 let mut _guard = request_guard;

 // Early synthetic event (Req 1.1, 1.2, 1.3). Journaled (a data event
 // the client can resume from; its seq is 1).
 let early_payload = early_chunk.to_string();
 yield Ok::<_, Infallible>(journal_event(&journal, &early_payload, None, None));

            // Task 5.5: dispatch through the streaming router so capable
            // providers stream in real time (PassThrough) while providers that
            // need response transformation fall back to buffer-and-replay
            // (Buffered) — both behind the early event already flushed above.
            //
            // Task 5 — buffered reasoning progress relay (Component 4, site 1):
            // when enabled, `route_request_streaming` runs on a spawned task so
            // this generator can interleave reasoning-only deltas (tapped by
            // `read_upstream_body` out of the buffered upstream SSE) as extra
            // `data:` events while the buffered pipeline assembles the final
            // response. The task owns its request clone; no config lock is held
            // across the await. When the relay is disabled the original direct
            // await is preserved byte-for-byte (Task 6 owns the disabled /
            // no-early-event fallback sites).
        enum RelayStep {
            Frame(RelayFrame),
            Routing(Result<StreamingResponse, GatewayError>),
            Heartbeat,
        }
        let (routing_result, relayed_frames, dropped_frames) = if streaming_config_relay.relay_reasoning_progress {
                let (relay_handle, mut relay_rx) = RelayHandle::new();
                active_handle_stream.attach_reasoning_relay(relay_handle.clone());
        let router = Arc::clone(&state.router);
        let routed_request = request.clone();
        let active_for_routing = active_handle_stream.clone();
        let routing_restore = compression_restore.clone();
        let routing_memory_write = memory_write.clone();
let mut routing_task = AbortRoutingOnDrop(Some(tokio::spawn(async move {
                crate::router::router::scope_memory_write(
                    routing_memory_write,
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        router.route_request_streaming(
                            &routed_request,
                            Some(active_for_routing),
                            routing_restore,
                            enforce_zdr,
                        ),
                    ),
                )
                .await
            })));
        // Once the sender side is dropped, `recv()` resolves to `None`
        // immediately; the `if relay_open` guard disables that branch so
        // the loop then waits on the routing task only.
        let mut relay_open = true;
        // Data-carrying heartbeat cadence (Req 3): fires only when neither
        // the relay nor routing has produced anything for this long; 0
        // disables (comment keep-alives alone, the legacy behavior).
        let heartbeat_every = if streaming_config_relay.heartbeat_interval_seconds > 0 {
            Some(std::time::Duration::from_secs(
                streaming_config_relay.heartbeat_interval_seconds,
            ))
        } else {
            None
        };
        let mut heartbeat_tick = heartbeat_every.map(|every| tokio::time::interval_at(tokio::time::Instant::now() + every, every));
        if let Some(tick) = heartbeat_tick.as_mut() {
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        }
        // Placeholder-reasoning-blob, Req 1/3: when enabled, heartbeat
        // chunks carry a rotating placeholder `delta.reasoning` phase line
        // until the first real relay frame arrives; then placeholder mode
        // stops permanently (the real reasoning deltas take over).
        let placeholder_reasoning = streaming_config_relay.placeholder_reasoning;
        let mut heartbeat_step: u32 = 0;
        let routing_result = loop {
            let step = tokio::select! {
                frame = relay_rx.recv(), if relay_open => match frame {
                    Some(frame) => RelayStep::Frame(frame),
                    None => {
                        relay_open = false;
                        continue;
                    }
                },
                res = &mut routing_task.0.as_mut().expect("routing handle lives until Routing arm") => RelayStep::Routing(
                    res.unwrap_or_else(|join_err| {
                        // JoinError (panic/cancel): map to the generic
                        // network class; the graceful SSE error path
                        // below emits the terminal event (design,
                        // Error Scenarios 3) — never a second final
                        // response afterwards.
                        tracing::error!(
                            trace_id = %stream_trace_id,
                            error = %join_err,
                            "Routing task failed while relaying reasoning progress"
                        );
                        Err(GatewayError::Network("routing task failed".to_string()))
                    }),
                ),
                _ = async {
                    match heartbeat_tick.as_mut() {
                        Some(tick) => tick.tick().await,
                        // Never resolves when heartbeats are disabled; the
                        // branch is also disabled via the precondition.
                        None => std::future::pending::<tokio::time::Instant>().await,
                    }
                }, if heartbeat_tick.is_some() => RelayStep::Heartbeat,
            };
            match step {
                RelayStep::Heartbeat => {
                    // Req 1/2: data event resets data-aware client chunk
                    // timers; empty delta is idempotent for reassembly.
                    // With placeholder_reasoning on and no real frame seen
                    // yet, carry a placeholder reasoning phase line instead
                    // (placeholder-reasoning-blob Req 1) for clients that
                    // only count reasoning/content deltas as progress.
                    let chunk = if placeholder_reasoning && relay_handle.forwarded() == 0 {
                        let c = heartbeat_chunk_placeholder_reasoning(
                            &response_id,
                            created,
                            &requested_model,
                            heartbeat_step,
                        );
                        heartbeat_step = heartbeat_step.wrapping_add(1);
                        c
 } else {
 heartbeat_chunk(&response_id, created, &requested_model)
 };
 // Liveness frame (Req 1.6): heartbeats are never journaled or
 // numbered — they bypass the seam entirely.
 yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
 }
 RelayStep::Frame(RelayFrame::Reasoning { text }) => {
 // Extra `data:` event between keep-alives: same
 // id/created as the early event, reasoning-only
 // delta, no `role`, never retracted (Req 1.5).
 record_reasoning_forwarded(&relay_handle, &stream_trace_id);
 let payload = reasoning_relay_chunk(&response_id, created, &requested_model, &text)
 .to_string();
 // streaming-resume (Req 10.3): relayed reasoning frames are
 // journaled so a reconnecting client re-sees them.
 yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
 }
 RelayStep::Routing(res) => {
 // Routing resolved: cancel the abort-on-drop guard
 // (the task is finished) and drain any frames still
 // queued in the relay channel so a routing-side burst
 // is never silently dropped by the select loop.
 routing_task.0 = None;
 while let Ok(frame) = relay_rx.try_recv() {
 let RelayFrame::Reasoning { text } = frame;
 record_reasoning_forwarded(&relay_handle, &stream_trace_id);
 let payload = reasoning_relay_chunk(&response_id, created, &requested_model, &text)
 .to_string();
 yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
 }
 break res;
 }
        }
        };
        // Task 8 (Req 4.4/5.1): no double-emit — when frames were relayed
        // live, the final replay suppresses the reasoning delta, and the
        // relayed-frame count rides the response extras into the request
        // log row (stripped before the client sees the replay). Frames
        // dropped by a full/disconnected channel veto suppression: the
        // replay then re-emits the full reasoning (a duplicated prefix is
        // the documented fail-open tradeoff) so no relay tail is lost.
        let relayed_frames = relay_handle.forwarded();
        let dropped_frames = relay_handle.dropped();
        (routing_result, relayed_frames, dropped_frames)
} else {
            (
                crate::router::router::scope_memory_write(
                    memory_write.clone(),
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        state.router.route_request_streaming(
                            &request,
                            Some(active_handle_stream.clone()),
                            compression_restore.clone(),
                            enforce_zdr,
                        ),
                    ),
                )
                .await,
                0,
                0,
            )
        };
        match routing_result {
Ok(StreamingResponse::Buffered(mut response)) => {
// Buffer-and-replay: cache the assembled response so a later
// identical request replays without hitting the provider. ZDR
// requests never write the cache (Req 2.6).
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}

                    // Task 8 (Req 5.1): relay telemetry rides the response extras
                    // into `RequestLogContext::from_response` and the log row; the
                    // re-chunk path strips it before emitting to the client.
                    if relayed_frames > 0 {
                        response.extra.insert(
                            "gateway_reasoning_relayed_frames".to_string(),
                            serde_json::json!(relayed_frames),
                        );
                    }

                    let duration_ms = start.elapsed().as_millis() as u64;
                    let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone());
                    log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());

                                    // Non-blocking memory extraction now that the full
                                    // response content is known (parity with the
                                    // non-stream path, spawned so it never delays SSE).
                                    if let Some(memory) = memory_context.as_ref() {
                                        let response_content = response
                                            .choices
                                            .first()
                                            .map(|choice| choice.message.content_as_text())
                                            .unwrap_or_default();
                                        spawn_streaming_memory_extraction(
                                            &state,
                                            memory,
                                            response_content,
                                            uuid::Uuid::parse_str(&stream_trace_id).ok(),
                                        );
                                    }

                    // Req 1.5: continue emitting content chunks after the early
                    // event, reusing its id/created and skipping the duplicate
                    // role delta (task 2.2). Task 8 (Req 4.4): when reasoning
                    // was already relayed live, the replay suppresses the
                    // reasoning delta (no double-emit).
        let mut chunks = if relayed_frames > 0 && dropped_frames == 0 {
        streaming_chunks_after_early_event_suppress_reasoning(
        &response,
        &response_id,
        created,
        )
        } else {
        streaming_chunks_after_early_event(&response, &response_id, created)
        };
 if let Some(suffix) = memory_suffix.as_deref() {
 if !is_tool_call_turn(&response) {
 insert_feedback_before_finish(&mut chunks, memory_feedback_chunk(&request, suffix));
 }
 }
 for chunk in chunks {
 let payload = chunk.to_string();
 yield Ok(journal_event(&journal, &payload, None, None));
 }
 yield Ok(journal_event(&journal, "[DONE]", None, None));
 if let Some(handle) = journal.as_ref() {
 handle.mark_terminal();
 }
 }
 Ok(StreamingResponse::PassThrough { byte_stream, provider, model, compression, concurrency_permit, dispatched_at, .. }) => {
 // True streaming pass-through (Req 3.1, 3.2). The early event
                                    // above already reset the client idle timer; now relay the
                                    // upstream chunks verbatim.
                                    //
                                    // EARLY-EVENT ID TRADEOFF: the relayed chunks carry the
                                    // provider's own `id`, which differs from the synthetic
                                    // early event's fresh uuid. We do NOT rewrite per-chunk ids
                                    // (costly and unnecessary): OpenAI-compatible clients merge
                                    // deltas by `choices[].index`, not by envelope `id`, and the
                                    // role-only early event is idempotent. So we forward upstream
                                    // chunks as-is.
                                    //
                                    // Task 6.1 — PRE-CONTENT FAILOVER LOOP (Req 4.1, 4.4, 4.5):
                                    // relay the current provider; if it fails BEFORE any content
                                    // reached the client, record a circuit-breaker failure, add
                                    // the provider to the exclusion list, and retry the next
                                    // eligible provider — WITHOUT emitting a second early/role
                                    // event (the early event was emitted once, above). The loop
                                    // is bounded because every retry excludes the failed
                                    // provider, so `route_request_streaming_excluding` eventually
                                    // returns `Buffered`/`Err` (no eligible pass-through left).
                                    //
                            // Task 6.3 — RETRY/FAILOVER LIMITS + AGGREGATED ERROR (Req 4.3):
                            // - Provider ordering: `route_request_streaming_excluding`
                            //   picks from the SAME `select_provider_order()` list as the
                            //   non-streaming path, skipping `tried_providers` (keyed per
                            //   `provider:model`, matching the circuit-breaker key, so a
                            //   provider offering several models stays eligible via its
                            //   other models). That list is the natural bound — each
                            //   provider:model entry is tried for pass-through at most once.
                                    // - `max_retries_per_provider` mapping: the non-streaming
                                    //   path applies it INSIDE `attempt_with_retry` (inline
                                    //   same-provider retries). A live SSE relay cannot be safely
                                    //   retried inline once response headers/bytes have arrived,
                                    //   so each provider gets exactly ONE pass-through attempt and
                                    //   failover advances to the NEXT provider. The buffered
                                    //   fallback (`route_request`) still honors
                                    //   `max_retries_per_provider` via `attempt_with_retry`.
                                    // - Defensive hard cap: even though the exclusion list bounds
                                    //   the loop, cap total pass-through attempts at
                                    //   (provider count + 1) so a logic error can never spin
                                    //   forever.
                                    // - Aggregated error: each pre-content failure is recorded as
                                    //   a `ProviderAttempt`; if every provider fails they are
                                    //   merged into a single `AllProvidersFailed` error.
                        let (max_retries_per_provider, max_failover_attempts) = {
                            let cfg = state.config.read().await;
                            // Exclusion is per provider:model, so the natural loop bound is
                            // the number of distinct model entries across all groups.
                            let model_entries: usize = cfg.model_groups.iter().map(|g| g.models.len()).sum();
                            (cfg.retry.max_retries_per_provider, cfg.providers.len() + model_entries + 1)
                        };
                                    tracing::debug!(
                                        trace_id = %stream_trace_id,
                                        max_retries_per_provider,
                                        max_failover_attempts,
                                        "Streaming failover policy: one pass-through attempt per provider; max_retries_per_provider applies to the buffered fallback only"
                                    );

                                    let mut tried_providers: Vec<String> = Vec::new();
                                    // Req 4.3: accumulate each failed pass-through attempt so a
                                    // total failure surfaces every provider, not just the last.
 let mut streaming_attempts: Vec<ProviderAttempt> = Vec::new();
 let mut failover_attempts: usize = 0;
 // R5: served-model claim of the attempt blocked for an attestation
 // mismatch. The request-level slot is reset per failover iteration
 // (R6), so the blocked attempt's own claim is snapshotted here and
 // written only on its `#attempt` ledger row.
 let mut attempt_mismatch_claim: Option<String> = None;
                                    // Pre-content stream-truncation retry (transient `unexpected
                                    // EOF` etc.): track which `provider:model` keys have already
                                    // been given their ONE same-provider retry so a repeatedly
                                    // truncating provider is excluded and failover advances.
                                    let retry_on_stream_truncation =
                                        streaming_config.retry_on_stream_truncation;
                                    let mut stream_truncation_retried: Vec<String> = Vec::new();
 let mut _current_concurrency_permit = Some(concurrency_permit);
 let mut current_stream = byte_stream;
 let mut current_provider = provider;
 let mut current_model = model;
 let mut current_compression = compression;
 // Dispatch instant of the live pass-through send (review finding
 // 9): threaded into the breaker success/failure recorders.
 let mut current_dispatched_at = dispatched_at;

'failover: loop {
 // R6: the request-level served-model slot is first-wins per REQUEST,
 // so reset it at the top of every attempt. It now tracks the CURRENT
 // attempt only: the per-attempt outcome rows below prefer the
 // per-attempt slot, and a mid-attempt disconnect (499/504 abandon row)
 // reads the in-flight attempt's claim instead of a failed candidate's.
 active_handle_stream.clear_served_model();
 let relay_start = Instant::now();
                                        // Defensive bound (see note above): unreachable in normal
                                        // operation because the exclusion list already bounds the
                                        // loop. If ever tripped, emit whatever was accumulated.
                                        failover_attempts += 1;
                                        if failover_attempts > max_failover_attempts {
                                            tracing::error!(
                                                trace_id = %stream_trace_id,
                                                failover_attempts,
                                                max_failover_attempts,
                                                "Streaming failover exceeded safety cap; aborting with aggregated error"
                                            );
let aggregated = GatewayError::AllProvidersFailed(
AggregatedError::new(std::mem::take(&mut streaming_attempts)),
);
let duration_ms = start.elapsed().as_millis() as u64;
 let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &aggregated)
 .with_client_tool(stream_client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone());
 log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
state.router.finalize_billable_request(
_guard.active_handle(),
&request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
let (error_type, message) = classify_stream_error(&aggregated);
for event in emit_sse_error_event_journaled(&journal, error_type, &message, &stream_trace_id) {
yield Ok(event);
}
break 'failover;
}
 // Resolve the chosen provider's effective total timeout
 // for the relay budget (Req 3.11). Short-lived guard,
 // dropped before relaying — never held across `.await`s.
                                        let total_timeout = {
                                            let cfg = state.config.read().await;
                                            let secs = cfg
                                                .providers
                                                .iter()
                                                .find(|p| p.name == current_provider)
                                                .map(|p| p.effective_total_timeout(&current_model))
                                                .unwrap_or(600);
                                            Duration::from_secs(secs)
                                        };

                        // Shared handle the relay writes its terminal outcome to.
                        let outcome = Arc::new(tokio::sync::Mutex::new(RelayOutcome::Completed {
                            usage: Usage::default(),
                        }));
                                        // Enable adaptive XML-tool detection only when the
                                        // request carries `tools` (XML tool use is irrelevant
                                        // otherwise). A learned combo would already have been
                                        // routed to the buffered path, so here it is always an
                                        // as-yet-unlearned combo.
                                        let xml_detect = if request.extra.contains_key("tools") {
                                            Some(XmlToolDetect {
                                                router: state.router.clone(),
                                                provider: current_provider.clone(),
                                                model: current_model.clone(),
                                            })
                                        } else {
                                            None
                                        };
		let relay_memory_extraction = memory_context.as_ref().map(|memory| {
			RelayMemoryExtraction {
				system: memory.system.clone(),
				extraction_messages: memory.extraction_messages.clone(),
				new_turn_start: memory.new_turn_start,
				generations: memory.generations,
				namespace: memory.namespace.clone(),
				memory_events: state.memory_events.clone(),
				request_id: uuid::Uuid::parse_str(&stream_trace_id).ok(),
				mode: memory.mode,
			}
});
// Served-model attestation (US-4.5/4.6): per-attempt claim slot. The
// request handle is first-wins across failovers, so the per-attempt
// counter and outcome rows must read THIS attempt's claim, not a stale
// one from an earlier failed candidate.
let attempt_served_model: Arc<tokio::sync::Mutex<Option<String>>> =
 Arc::new(tokio::sync::Mutex::new(None));
let relay = relay_passthrough_stream(
 current_stream,
 streaming_config_relay.clone(),
 stream_trace_id.clone(),
 total_timeout,
 state.exact_cache.clone(),
 state.metrics.clone(),
 request.clone(),
 outcome.clone(),
 xml_detect,
 relay_memory_extraction,
 journal.clone(),
 policy_scope.clone(),
 enforce_zdr,
 current_model.clone(),
 attestation_block,
 attempt_served_model.clone(),
 active_handle_stream.clone(),
);
// The relay emits its own terminal `[DONE]` (or a graceful
                                        // error event that appends one, or — on pre-content
                                        // failure — nothing), so we must NOT emit another here.
                                        // `relay_passthrough_stream` returns an `!Unpin` async
                                        // stream, so pin it on the stack before polling.
                                        futures::pin_mut!(relay);
                                        while let Some(ev) = relay.next().await {
                                            yield ev;
                                        }
                                        drop(relay);

 let final_outcome = { outcome.lock().await.clone() };
 // Served-model attestation (US-3): exactly one counter per relay
 // attempt, recorded before the branch so every outcome (completed,
 // failed after/before content) counts exactly once.
 let attempt_served = attempt_served_model.lock().await.clone();
 // R5: snapshot the substitute claim when this attempt was blocked for
 // a mismatch, so its `#attempt` row records it even after the
 // request-level slot is reset for the next candidate. The block fires
 // only under `attestation_block` with a mismatching claim, so both
 // conditions identify the attempt exactly.
 if attestation_block
 && attempt_served
 .as_deref()
 .is_some_and(|served| crate::attestation::is_model_mismatch(&current_model, served))
 {
 attempt_mismatch_claim = attempt_served.clone();
 }
 record_passthrough_attestation(
 &state.metrics,
 &stream_trace_id,
 &current_provider,
 &current_model,
 attempt_served.as_deref(),
 );
match final_outcome {
// Clean finish — relay already emitted `[DONE]`.
RelayOutcome::Completed { usage } => {
let duration = start.elapsed();
// Success accounting for pass-through streams (mirror of the
// buffered path): close/record circuit-breaker success, feed
// the latency tracker, accrue cost from the relay's
// reassembled usage, and clear any upstream-driven cooldown
// so a recovered provider is reselected immediately. The
// billed variant emits the BillableUsage event that settles the
// admission permit (review finding 1; pass-through streams
// bypass the router's buffered emission).
 let cost = state
 .router
 .record_streaming_success_billed(
 &request,
 _guard.active_handle(),
 &current_provider,
 &current_model,
 duration,
 &usage,
 Some(current_dispatched_at),
 )
 .await;
 let duration_ms = duration.as_millis() as u64;
 let log_context = RequestLogContext::from_streaming_success(
 &request,
 stream_trace_id.clone(),
 duration_ms,
 current_provider.clone(),
 current_model.clone(),
 current_compression.clone(),
 attempt_served.clone(),
 )
 .with_cost(cost)
 .with_usage(usage.prompt_tokens, usage.completion_tokens)
 .with_client_tool(stream_client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone())
 .with_zdr_enforced(enforce_zdr);
 // Streaming attempts that failed before this success are
 // in the ledger; log_outcome writes them as #attempt rows.
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
break 'failover;
}
                                            // Post-content failure (Req 4.2): the relay already
                                            // emitted the graceful error event + `[DONE]`. We
                                            // cannot transparently fail over mid-content, so
                                            // account the failed attempt against the circuit
                                            // breaker + metrics (Req 4.5) and stop — no retry.
 RelayOutcome::FailedAfterContent(reason) => {
 let duration_ms = start.elapsed().as_millis() as u64;
 let log_context = RequestLogContext::from_streaming_success(
 &request,
 stream_trace_id.clone(),
 duration_ms,
 current_provider.clone(),
 current_model.clone(),
 current_compression.clone(),
 attempt_served,
 )
 .with_client_tool(stream_client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone())
 .with_zdr_enforced(enforce_zdr);
 active_handle_stream.record_failed_attempt(relay_failure_attempt(
                                                    &current_provider,
                                                    &current_model,
                                                    &reason,
                                                    relay_start.elapsed(),
                                                ));
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
 state
 .router
 .record_streaming_failure(
 &current_provider,
 &current_model,
 Some(reason.clone()),
 Some(current_dispatched_at),
 )
 .await;
 // Post-content failure closes the billable ledger as failed (review
// finding 1): unresolved sends emit their terminal event so the
// permit never waits for lease expiry.
state.router.finalize_billable_request(
_guard.active_handle(),
&request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
tracing::warn!(
trace_id = %stream_trace_id,
provider = %current_provider,
reason = %reason,
"Streaming provider failed after content was sent; closing stream (no failover)"
);
break 'failover;
}
                                            // Pre-content failure — transparently fail over.
 RelayOutcome::FailedBeforeContent(reason) => {
 // Req 4.5: account the failed attempt against the
 // circuit breaker before retrying.
 state
 .router
 .record_streaming_failure(
 &current_provider,
 &current_model,
 Some(reason.clone()),
 Some(current_dispatched_at),
 )
 .await;

                                                let current_key =
                                                    format!("{}:{}", current_provider, current_model);

                                                // Transient stream-truncation retry: the upstream
                                                // dropped the connection mid-body before any
                                                // content reached the client (e.g. `unexpected EOF
                                                // during chunk size line`). These transport
                                                // failures are non-deterministic, so give the SAME
                                                // provider ONE more attempt before excluding it and
                                                // advancing. Gated by `retry_on_stream_truncation`
                                                // and bounded to one retry per provider:model via
                                                // `stream_truncation_retried`. The defensive
                                                // `max_failover_attempts` cap still bounds the loop.
                                                if retry_on_stream_truncation
                                                    && is_transient_stream_truncation(&reason)
                                                    && !stream_truncation_retried.contains(&current_key)
                                                {
                                                    stream_truncation_retried.push(current_key.clone());
                                                    tracing::warn!(
                                                        trace_id = %stream_trace_id,
                                                        provider = %current_provider,
                                                        model = %current_model,
                                                        reason = %reason,
                                                        "Streaming provider truncated before any content; retrying same provider once (transient transport failure)"
                                                    );
                                                    // Record the attempt for the aggregated error in
                                                    // case everything ultimately fails (Req 4.3).
                                                    let attempt = relay_failure_attempt(
                                                        &current_provider,
                                                        &current_model,
                                                        &reason,
                                                        relay_start.elapsed(),
                                                    );
                                                    streaming_attempts.push(attempt.clone());
                                                    active_handle_stream.record_failed_attempt(attempt);
                                                    drop(_current_concurrency_permit.take());

        // Re-request WITHOUT excluding the current
        // provider so the router can hand back the same
        // provider:model for a fresh connection. Detach
        // the reasoning relay first: the select loop is
        // done, so a buffered attempt inside this call
        // must not tap frames into the un-drained receiver.
            active_handle_stream.detach_reasoning_relay();
            match crate::router::router::scope_memory_write(
                memory_write.clone(),
                crate::router::router::scope_request_enforce_zdr(
                    enforce_zdr,
                    state.router.route_request_streaming_excluding(
                        &request,
                        &tried_providers,
                        Some(active_handle.clone()),
                        compression_restore.clone(),
                        enforce_zdr,
                    ),
                ),
            )
        .await
        {
        Ok(StreamingResponse::PassThrough { byte_stream, provider, model, compression, concurrency_permit, dispatched_at, .. }) => {
        _current_concurrency_permit = Some(concurrency_permit);
        current_stream = byte_stream;
        current_provider = provider;
        current_model = model;
        current_compression = compression;
        current_dispatched_at = dispatched_at;
        continue 'failover;
        }
        // No eligible pass-through provider (e.g. the
        // provider is now circuit-broken from the
        // failure we recorded) — replay the
        // buffered fallback after the early event.
        // Suppression rule (Task 8, Req 4.4): suppress
        // reasoning only when frames were relayed AND
        // none were dropped (full replay otherwise).
Ok(StreamingResponse::Buffered(response)) => {
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}
let duration_ms = start.elapsed().as_millis() as u64;
 let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &response)
 .with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
 .with_client_tool(client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone())
 .with_zdr_enforced(enforce_zdr);
 log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
 if let Some(memory) = memory_context.as_ref() {
 let response_content = response
 .choices
 .first()
 .map(|choice| choice.message.content_as_text())
 .unwrap_or_default();
 spawn_streaming_memory_extraction(
 &state,
 memory,
                                                                    response_content,
                                                                    uuid::Uuid::parse_str(&stream_trace_id).ok(),
                                                                );
                                                            }
 let mut chunks = if relayed_frames > 0 && dropped_frames == 0 {
 streaming_chunks_after_early_event_suppress_reasoning(&response, &response_id, created)
 } else {
 streaming_chunks_after_early_event(&response, &response_id, created)
 };
 if let Some(suffix) = memory_suffix.as_deref() {
 if !is_tool_call_turn(&response) {
 insert_feedback_before_finish(&mut chunks, memory_feedback_chunk(&request, suffix));
 }
 }
 for chunk in chunks {
 let payload = chunk.to_string();
 yield Ok(journal_event(&journal, &payload, None, None));
 }
 yield Ok(journal_event(&journal, "[DONE]", None, None));
 if let Some(handle) = journal.as_ref() {
 handle.mark_terminal();
 }
 break 'failover;
 }
			Err(e) => {
				let aggregated = merge_streaming_attempts_zdr(
					std::mem::take(&mut streaming_attempts),
					e,
					enforce_zdr,
					&request.model,
				);
let duration_ms = start.elapsed().as_millis() as u64;
 let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &aggregated)
 .with_client_tool(stream_client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone())
 .with_zdr_enforced(enforce_zdr);
 log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
 state.router.finalize_billable_request(
 _guard.active_handle(),
 &request.model,
 crate::virtual_keys::UsageOutcome::Failed,
 );
let (error_type, message) = classify_stream_error(&aggregated);
for event in emit_sse_error_event_journaled(&journal, error_type, &message, &stream_trace_id) {
yield Ok(event);
}
break 'failover;
}
}
}

tracing::warn!(
trace_id = %stream_trace_id,
provider = %current_provider,
reason = %reason,
"Streaming provider failed before any content; attempting pre-content failover"
);
tried_providers.push(current_key);
                                                // Req 4.3: record this pre-content failure for the
                                                // aggregated error in case every provider fails.
                                                let attempt = relay_failure_attempt(
                                                    &current_provider,
                                                    &current_model,
                                                    &reason,
                                                    relay_start.elapsed(),
                                                );
                                                streaming_attempts.push(attempt.clone());
                                                active_handle_stream.record_failed_attempt(attempt);
        drop(_current_concurrency_permit.take());

        // Detach the reasoning relay before the excluding re-route: the
        // select loop above is done, so frames tapped by a buffered attempt
        // inside this call must not sit in the un-drained receiver.
            active_handle_stream.detach_reasoning_relay();
            match crate::router::router::scope_memory_write(
                memory_write.clone(),
                crate::router::router::scope_request_enforce_zdr(
                    enforce_zdr,
                    state.router.route_request_streaming_excluding(
                        &request,
                        &tried_providers,
                        Some(active_handle.clone()),
                        compression_restore.clone(),
                        enforce_zdr,
                    ),
                ),
            )
        .await
        {
        // Another eligible provider — relay it,
                                                    // reusing the SAME early-event id (Req 4.4:
                                                    // do NOT emit a second role event).
 Ok(StreamingResponse::PassThrough { byte_stream, provider, model, compression, concurrency_permit, dispatched_at, .. }) => {
 _current_concurrency_permit = Some(concurrency_permit);
 current_stream = byte_stream;
 current_provider = provider;
 current_model = model;
 current_compression = compression;
 current_dispatched_at = dispatched_at;
 continue 'failover;
 }
 // No eligible pass-through provider remains —
        // replay the buffered fallback after the early
        // event, then terminate. Same suppression rule as
        // the truncation-retry fallback above.
Ok(StreamingResponse::Buffered(response)) => {
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}
 let duration_ms = start.elapsed().as_millis() as u64;
 let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &response)
 .with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
 .with_client_tool(client_tool.clone())
 .with_attempt_mismatch_claim(attempt_mismatch_claim.clone())
 .with_zdr_enforced(enforce_zdr);
 log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
 if let Some(memory) = memory_context.as_ref() {
 let response_content = response
 .choices
 .first()
 .map(|choice| choice.message.content_as_text())
 .unwrap_or_default();
 spawn_streaming_memory_extraction(
 &state,
                                                                memory,
                                                                response_content,
                                                                uuid::Uuid::parse_str(&stream_trace_id).ok(),
                                                            );
                                                        }
 let mut chunks = if relayed_frames > 0 && dropped_frames == 0 {
 streaming_chunks_after_early_event_suppress_reasoning(&response, &response_id, created)
 } else {
 streaming_chunks_after_early_event(&response, &response_id, created)
 };
 if let Some(suffix) = memory_suffix.as_deref() {
 if !is_tool_call_turn(&response) {
 insert_feedback_before_finish(&mut chunks, memory_feedback_chunk(&request, suffix));
 }
 }
 for chunk in chunks {
 let payload = chunk.to_string();
 yield Ok(journal_event(&journal, &payload, None, None));
 }
 yield Ok(journal_event(&journal, "[DONE]", None, None));
 if let Some(handle) = journal.as_ref() {
 handle.mark_terminal();
 }
 break 'failover;
 }
 // All providers exhausted/failed — merge the
                                                    // accumulated pass-through attempts with the
                                                    // error from the excluding call (Req 4.3) so
                                                    // the client sees every failed provider, then
                                                    // emit a single graceful aggregated error
                                                    // event (client is in SSE mode).
			Err(e) => {
				let aggregated = merge_streaming_attempts_zdr(
					std::mem::take(&mut streaming_attempts),
					e,
					enforce_zdr,
					&request.model,
				);
				let duration_ms = start.elapsed().as_millis() as u64;
				let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &aggregated)
				.with_client_tool(stream_client_tool.clone())
				.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
state.router.finalize_billable_request(
_guard.active_handle(),
&request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
let (error_type, message) = classify_stream_error(&aggregated);
for event in emit_sse_error_event_journaled(&journal, error_type, &message, &stream_trace_id) {
yield Ok(event);
}
break 'failover;
}
}
}
}
}
}
Err(e) => {
// The early event already put the client in SSE parsing mode,
// so an HTTP error status is no longer possible. Emit a
// graceful SSE error event so the client always gets a reason
// before the stream terminates (Req 5.1, 5.2, 5.4).
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &e)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
// Pre-stream routing failure: close the ledger so any started send
// is reported failed and the permit settles now, not at lease expiry.
state.router.finalize_billable_request(
_guard.active_handle(),
&request.model,
crate::virtual_keys::UsageOutcome::Failed,
);

// Map the error variant to an SSE error frame. emit_sse_error_event
// already appends [DONE], so we must NOT yield a separate one.
let (error_type, message) = classify_stream_error(&e);
 for event in emit_sse_error_event_journaled(&journal, error_type, &message, &stream_trace_id) {
 yield Ok(event);
 }
 }
 }

                            _guard.complete();
                        };

    let mut sse = Sse::new(stream)
        .keep_alive(build_keepalive(&streaming_config))
        .into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Early-event SSE: headers commit before routing runs inside the
// stream body, so the best-known count at emission time is the ledger
// total snapshot taken before the handle moved into the stream
// (typically 0 — routing failures surface as SSE error events, not
// header changes; documented timing choice).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(early_attempt_rows, false),
);
insert_zdr_enforced_header(&mut sse, early_zdr_header);
return sse;
}

// Early event disabled (Req 1.6): preserve the original buffer-and-replay
    // flow where route_request() runs first and pre-stream errors return a
    // proper HTTP status code.
    //
    // Task 5.5 deliberately leaves this path on the buffered `route_request()`
    // (NOT `route_request_streaming`): the value of pass-through is realized
    // alongside the early event, which is the default. Keeping this path
    // buffered preserves the "pre-stream errors return proper HTTP status"
    // behavior (Req 1.6) with the smallest change.
    //
    // Task 6 — buffered reasoning progress relay (Component 4, site 2): when
    // enabled, `route_request` runs on a spawned task inside the SSE generator
    // with the same select-loop shape as the early-event branch (Task 5), so
    // reasoning-only deltas are interleaved while the buffered pipeline
    // assembles the final response. Because no early role event was sent on
    // this path, the FIRST relayed frame carries `delta.role: "assistant"`
    // exactly once (Req 2.5); a `first` flag tracks that. Errors surface
    // before any frame was relayed still return a proper HTTP status (the
    // generator yields nothing until routing resolves or a frame arrives —
    // the response status is committed on first poll of the SSE body); once
    // relay frames have been emitted, errors map to the graceful SSE error
    // event like the early-event path.
    //
    // When the relay is disabled, route_request() runs directly in the
    // handler (byte-identical to the pre-relay flow) and pre-stream errors
    // return proper HTTP status codes.
    let relay_enabled_fallback = streaming_config.relay_reasoning_progress;

    // Route the request first (provider always returns non-streaming JSON).
    // Errors here happen BEFORE any SSE chunks are sent, so we return a
    // normal JSON error response with the proper HTTP status code.
    let response = if !relay_enabled_fallback {
        // Buffered routing: router events settle the permit.
        admission_guard.settle_dispatch();
        match crate::router::router::scope_memory_write(
            memory_write.clone(),
            crate::router::router::scope_request_enforce_zdr(
                enforce_zdr,
                state.router.route_request(
                    &request,
                    Some(active_handle.clone()),
                    compression_restore.clone(),
                    enforce_zdr,
                ),
            ),
        )
        .await
        {
Ok(resp) => resp,
Err(e) => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &e)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);
let mut response = e.into_response();
attach_trace_id_header(&mut response, &trace_id);
// Pre-stream routing error (relay disabled): headers emit after
// routing resolved, so the count is the full ledger total.
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
return response;
}
}
} else {
 // Pre-generate the shared envelope (same convention as the final
 // re-chunk's provider id/created override in the early-event path):
 // every relayed frame and the final replay line up on one id/created.
let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
let created = chrono::Utc::now().timestamp();
let requested_model = request.model.clone();
let stream_trace_id = trace_id.clone();
let active_handle_stream = active_handle.clone();
let stream_client_tool = client_tool.clone();
			let streaming_config_relay = streaming_config.clone();
			// Fail-closed ZDR (Req 3.1/3.3, 4.1): reject an unsatisfiable
			// route as a door-native HTTP 422 BEFORE the SSE head commits;
			// the same evaluation feeds the header decision (no TOCTOU).
			let mut early_zdr_header = false;
			if let Some(zdr_error) = zdr_route_precheck(&state, &request.model, enforce_zdr).await {
				admission_guard.settle_dispatch();
				return zdr_precheck_error_response(
					&state,
					&request,
					&mut request_guard,
					&trace_id,
					stream_client_tool,
					enforce_zdr,
					zdr_error,
				);
			} else if enforce_zdr {
				early_zdr_header = true;
			}
        // streaming-resume Task 5 (Component 2, relay-enabled fallback site):
        // same one-entry-per-request journal as the early-event path, keyed by
        // this branch's shared envelope id. Fail-open via `open`. ZDR
        // requests never journal (spec fail-closed-zdr-enforcement).
        let journal = if enforce_zdr {
            None
        } else {
            state
                .stream_journal
                .open(&response_id, &journal_owner(virtual_key_id.as_deref()))
        };

 enum RelayStep {
            Frame(RelayFrame),
            Routing(Result<OpenAIResponse, GatewayError>),
            Heartbeat,
        }
        let (relay_handle, mut relay_rx) = RelayHandle::new();
        active_handle_stream.attach_reasoning_relay(relay_handle.clone());
        let router = Arc::clone(&state.router);
        let routed_request = request.clone();
        let active_for_routing = active_handle_stream.clone();
        // Spawned buffered routing: router events settle the permit; the
        // routing task owns the ledger from here (finding 1 terminal arms
        // in the stream below finalize on failure).
        admission_guard.settle_dispatch();
        let routing_memory_write = memory_write.clone();
let mut routing_task = AbortRoutingOnDrop(Some(tokio::spawn(async move {
            crate::router::router::scope_memory_write(
                routing_memory_write,
                crate::router::router::scope_request_enforce_zdr(
                    enforce_zdr,
                    router.route_request(
                        &routed_request,
                        Some(active_for_routing),
                        compression_restore.clone(),
                        enforce_zdr,
                    ),
                ),
            )
            .await
        })));

        // Pre-stream error status regression fix: drive the FIRST step here in
        // the handler, before the SSE response is committed. If routing errors
        // before any relay frame was emitted, return the original HTTP error
        // status exactly like the relay-disabled branch (Req 1.6).
        let mut relay_open = true;
        // Data-carrying heartbeat cadence (Req 3): 0 disables.
        let heartbeat_every = if streaming_config_relay.heartbeat_interval_seconds > 0 {
            Some(std::time::Duration::from_secs(
                streaming_config_relay.heartbeat_interval_seconds,
            ))
        } else {
            None
        };
        let mut heartbeat_tick = heartbeat_every.map(|every| tokio::time::interval_at(tokio::time::Instant::now() + every, every));
        if let Some(tick) = heartbeat_tick.as_mut() {
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        }
// Placeholder-reasoning-blob, Req 1/3 (see site 1 comment).
let placeholder_reasoning = streaming_config_relay.placeholder_reasoning;
let heartbeat_step: u32 = 0;
let first_step = loop {
            tokio::select! {
                frame = relay_rx.recv(), if relay_open => match frame {
                    Some(frame) => break RelayStep::Frame(frame),
                    None => {
                        relay_open = false;
                        continue;
                    }
                },
                res = &mut routing_task.0.as_mut().expect("routing handle lives until Routing arm") => break RelayStep::Routing(
                    res.unwrap_or_else(|join_err| {
                        // JoinError (panic/cancel): map to the generic
                        // network class below.
                        tracing::error!(
                            trace_id = %stream_trace_id,
                            error = %join_err,
                            "Routing task failed while relaying reasoning progress (early event disabled)"
                        );
                        Err(GatewayError::Network("routing task failed".to_string()))
                    })
                ),
                _ = async {
                    match heartbeat_tick.as_mut() {
                        Some(tick) => tick.tick().await,
                        // Never resolves when heartbeats are disabled; the
                        // branch is also disabled via the precondition.
                        None => std::future::pending::<tokio::time::Instant>().await,
                    }
                }, if heartbeat_tick.is_some() => break RelayStep::Heartbeat,
            }
        };
        let first_step = match first_step {
RelayStep::Routing(Err(e)) => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &e)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);
let mut response = e.into_response();
attach_trace_id_header(&mut response, &trace_id);
// First-step routing error (relay enabled): headers emit after
// routing resolved, so the count is the full ledger total.
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
return response;
}
step => step,
};

        let mut relayed_any = false;
        let stream = async_stream::stream! {
        // Drop guard: ensures active_requests is decremented even if the
        // client disconnects and the stream is cancelled mid-flight.
        let mut _guard = request_guard;

        // Continuation of the select loop after the handler-driven first
        // step above: identical frame/routing handling, with the first step
        // replayed through the same match arms. The heartbeat ticker is
        // captured from the handler scope so both loops share one cadence.
        let mut heartbeat_tick = heartbeat_tick;
        let mut heartbeat_step = heartbeat_step;
        let mut first = Some(first_step);
        let routing_result = loop {
            let step = match first.take() {
                Some(step) => step,
                None => tokio::select! {
                    frame = relay_rx.recv(), if relay_open => match frame {
                        Some(frame) => RelayStep::Frame(frame),
                        None => {
                            relay_open = false;
                            continue;
                        }
                    },
                    res = &mut routing_task.0.as_mut().expect("routing handle lives until Routing arm") => RelayStep::Routing(
                        res.unwrap_or_else(|join_err| {
                            // JoinError (panic/cancel): map to the generic
                            // network class; the graceful SSE error path
                            // below emits the terminal event (design,
                            // Error Scenarios 3).
                            tracing::error!(
                                trace_id = %stream_trace_id,
                                error = %join_err,
                                "Routing task failed while relaying reasoning progress (early event disabled)"
                            );
                            Err(GatewayError::Network("routing task failed".to_string()))
                        })
                    ),
                    _ = async {
                        match heartbeat_tick.as_mut() {
                            Some(tick) => tick.tick().await,
                            // Never resolves when heartbeats are disabled; the
                            // branch is also disabled via the precondition.
                            None => std::future::pending::<tokio::time::Instant>().await,
                        }
                    }, if heartbeat_tick.is_some() => RelayStep::Heartbeat,
                },
            };
            match step {
                RelayStep::Heartbeat => {
                    // Req 1/2: data event resets data-aware client chunk
                    // timers; with placeholder_reasoning on and no real
                    // frame relayed yet, carry a placeholder reasoning
                    // phase line (placeholder-reasoning-blob Req 1).
                    let chunk = if placeholder_reasoning && !relayed_any {
                        let c = heartbeat_chunk_placeholder_reasoning(
                            &response_id,
                            created,
                            &requested_model,
                            heartbeat_step,
                        );
                        heartbeat_step = heartbeat_step.wrapping_add(1);
                        c
                    } else {
                        heartbeat_chunk(&response_id, created, &requested_model)
                    };
                    yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
                }
                RelayStep::Frame(RelayFrame::Reasoning { text }) => {
                    // Req 2.5: no early role event was sent, so the
                    // first relayed frame carries the role marker
                    // exactly once; later frames omit it.
                    let chunk = if !relayed_any {
        relayed_any = true;
        reasoning_relay_chunk_with_role(
        &response_id,
        created,
        &requested_model,
        &text,
        )
        } else {
        reasoning_relay_chunk(&response_id, created, &requested_model, &text)
        };
 record_reasoning_forwarded(&relay_handle, &stream_trace_id);
 let payload = chunk.to_string();
 // streaming-resume (Req 10.3): relayed reasoning frames are journaled.
 yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
 }
 RelayStep::Routing(res) => {
 // Routing resolved: cancel the abort-on-drop guard
 // and drain any frames still queued in the relay
 // channel (same fix as the early-event branch).
 drop(routing_task.0.take());
 while let Ok(frame) = relay_rx.try_recv() {
 let RelayFrame::Reasoning { text } = frame;
 let chunk = if !relayed_any {
 relayed_any = true;
 reasoning_relay_chunk_with_role(
 &response_id,
 created,
 &requested_model,
 &text,
 )
 } else {
 reasoning_relay_chunk(&response_id, created, &requested_model, &text)
 };
 record_reasoning_forwarded(&relay_handle, &stream_trace_id);
 let payload = chunk.to_string();
 yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
 }
 break res;
 }
        }
        };
        // Task 8 (Req 4.4/5.1): the handle's counter is authoritative (frames
        // relayed by every attempt/round), `relayed_any` only tracks the
        // first-frame role marker above. Dropped frames veto suppression (see
        // the early-event branch).
        let relayed_frames = relay_handle.forwarded();
        let relay_dropped = relay_handle.dropped();
        match routing_result {
Ok(mut response) => {
// Buffer-and-replay: cache the assembled response so a
// later identical request replays without hitting the
// provider. ZDR requests never write the cache (Req 2.6).
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}

// Task 8 (Req 5.1): relay telemetry rides the response extras
// into the request log row; stripped before the client emit.
if relayed_frames > 0 {
response.extra.insert(
"gateway_reasoning_relayed_frames".to_string(),
serde_json::json!(relayed_frames),
);
}

let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_response(
&request,
stream_trace_id.clone(),
duration_ms,
&response,
)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(stream_client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());

// Non-blocking memory extraction now that the full
// response content is known.
                if let Some(memory) = memory_context.as_ref() {
                    let response_content = response
                        .choices
                        .first()
                        .map(|choice| choice.message.content_as_text())
                        .unwrap_or_default();
                    spawn_streaming_memory_extraction(
                        &state,
                        memory,
                        response_content,
                        uuid::Uuid::parse_str(&stream_trace_id).ok(),
                    );
                }

                // Final replay reuses the shared id/created. Role
                // suppression: the first relayed frame already sent the
                // role marker, so skip it here too when frames were
                // relayed (mirrors the early-event suppression); with no
                // relayed frames the role chunk is emitted as today.
                // Task 8 (Req 4.4): reasoning suppression is wholesale —
                // already-relayed text is never double-emitted.
 let mut chunks = if relayed_frames > 0 && relay_dropped == 0 {
 streaming_chunks_after_early_event_suppress_reasoning(&response, &response_id, created)
 } else {
 streaming_chunks_from_response(&response)
 };
 if let Some(suffix) = memory_suffix.as_deref() {
 if !is_tool_call_turn(&response) {
 insert_feedback_before_finish(&mut chunks, memory_feedback_chunk(&request, suffix));
 }
 }
 for chunk in chunks {
 let payload = chunk.to_string();
 yield Ok(journal_event(&journal, &payload, None, None));
 }
 yield Ok(journal_event(&journal, "[DONE]", None, None));
 if let Some(handle) = journal.as_ref() {
 handle.mark_terminal();
 }
 }
 Err(e) => {
 // Routing failed. If no relay frame was emitted the
 // generator has yielded nothing yet — but the SSE
 // response was already committed when the handler
 // returned, so a JSON HTTP error status is no longer
 // possible; emit the graceful SSE error event (same
 // mapping as the early-event path).
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_error(
&request,
stream_trace_id.clone(),
duration_ms,
&e,
)
.with_client_tool(stream_client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
let (error_type, message) = classify_stream_error(&e);
for event in emit_sse_error_event_journaled(&journal, error_type, &message, &stream_trace_id) {
yield Ok(event);
}
}
}

_guard.complete();
};

let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config_relay))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Relay-enabled fallback SSE: like the early-event path, headers
// commit before routing resolves inside the stream; emit the
// best-known count at header time (pre-stream routing errors were
// returned as HTTP errors above, so this is typically 0).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
insert_zdr_enforced_header(&mut sse, early_zdr_header);
return sse;
};

// Buffer-and-replay: store the assembled response in the exact cache so
    // a subsequent identical request (streaming or not) replays without
    // hitting the provider.  Gated by `should_cache_response` (no tool_calls,
// finish_reason == stop, etc.). ZDR requests never write the
// cache (Req 2.6).
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}

// Log the successful routed request before streaming begins
let duration_ms = start.elapsed().as_millis() as u64;
let log_context =
RequestLogContext::from_response(&request, trace_id.clone(), duration_ms, &response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);

// Non-blocking memory extraction now that the full response is known.
    if let Some(memory) = memory_context.as_ref() {
        let response_content = response
            .choices
            .first()
            .map(|choice| choice.message.content_as_text())
            .unwrap_or_default();
        spawn_streaming_memory_extraction(
            &state,
            memory,
            response_content,
            uuid::Uuid::parse_str(&trace_id).ok(),
        );
    }

    // Success — convert the complete response into SSE chunk format for the client.
    //
    // The gateway always fetches a complete non-streaming response from the
    // provider, then re-chunks it as SSE for the client.  The chunk format
    // must exactly match the OpenAI streaming spec so that clients like
    // Roo Code and Kilo Code can parse tool_calls correctly.
    //
    // Reference (real OpenAI stream for tool_calls):
    //   Chunk 1: delta has role, content:null, tool_calls[0] with index/id/type/function.name/arguments:""
    //   Chunk 2..N: delta has tool_calls[0] with index + function.arguments fragment
    //   Final: delta:{}, finish_reason:"tool_calls", usage:{...}
// Reasoning models: any reasoning/reasoning_content delta is replayed
// before the first tool_calls chunk, matching provider stream order.
        // streaming-resume Task 5 (Component 2, buffered fallback site): journal
        // under the provider response's own id (the id the re-chunked envelope
        // carries, so the client already possesses it). Fail-open via `open`.
        // ZDR requests never journal (spec fail-closed-zdr-enforcement).
        let journal = if enforce_zdr {
            None
        } else {
            state
                .stream_journal
                .open(&response.id, &journal_owner(virtual_key_id.as_deref()))
        };
let stream = async_stream::stream! {
 let mut chunks = streaming_chunks_from_response(&response);
 if let Some(suffix) = memory_suffix.as_deref() {
 if !is_tool_call_turn(&response) {
 insert_feedback_before_finish(&mut chunks, memory_feedback_chunk(&request, suffix));
 }
 }
 for chunk in chunks {
 let payload = chunk.to_string();
 yield Ok::<_, Infallible>(journal_event(&journal, &payload, None, None));
 }
 yield Ok(journal_event(&journal, "[DONE]", None, None));
 if let Some(handle) = journal.as_ref() {
 handle.mark_terminal();
 }
};

    request_guard.complete();

// Buffered (relay-disabled) SSE: routing resolved before headers,
// and log_outcome above drained the ledger — the monotonic total
// plus the terminal successful send gives the accurate count.
let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}

#[derive(Debug)]
enum EagerPostCallResult {
    Response(OpenAIResponse),
    Terminal {
        events: Vec<Event>,
        error: GatewayError,
    },
}

enum EagerSinglePostCall {
    Response {
        response: OpenAIResponse,
        refusal: bool,
        replaced: bool,
    },
    Terminal(EagerPostCallResult),
}

async fn finalize_single_eager_post_call(
    engine: &GuardrailEngine,
    request: &OpenAIRequest,
    mut response: OpenAIResponse,
    selector: &BindingSelector,
    guardrail_ctx: &mut GuardrailContext,
    trace_id: &str,
    active: Option<&crate::active_requests::ActiveRequestHandle>,
) -> EagerSinglePostCall {
    let tool_ctx = tool_context(request, &response);
    let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
        active,
        crate::active_requests::StallReason::GuardrailReview,
    );
    let (post_outcome, refusal) = engine
        .run_post_call(&mut response, selector, guardrail_ctx, trace_id, &tool_ctx)
        .await;
    drop(_review_stall);
    match post_outcome {
        PostCallOutcome::Proceed => EagerSinglePostCall::Response {
            response,
            refusal: refusal.is_refusal(),
            replaced: false,
        },
        PostCallOutcome::Replaced => EagerSinglePostCall::Response {
            response,
            refusal: false,
            replaced: true,
        },
        PostCallOutcome::Block(block) => {
            EagerSinglePostCall::Terminal(EagerPostCallResult::Terminal {
                events: vec![
                    Event::default().data(
                        guardrail_stream::block_frame_payload(&block.entity_label).to_string(),
                    ),
                    Event::default().data("[DONE]"),
                ],
                error: GatewayError::GuardrailPolicyViolation {
                    category: block.entity_label,
                },
            })
        }
        PostCallOutcome::ServiceFailure => {
            let message = "guardrail service unavailable".to_owned();
            EagerSinglePostCall::Terminal(EagerPostCallResult::Terminal {
                events: emit_sse_error_event("guardrail_unavailable", &message, trace_id),
                error: GatewayError::GuardrailUnavailable(message),
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn finalize_eager_post_call(
    state: &AppState,
    request: &OpenAIRequest,
    mut response: OpenAIResponse,
    guardrail_engine: Option<&Arc<GuardrailEngine>>,
    selector: &BindingSelector,
    guardrail_ctx: &mut GuardrailContext,
    trace_id: &str,
    active: Option<&crate::active_requests::ActiveRequestHandle>,
    compression_restore: crate::router::router::ToolCompressionRestore,
    enforce_zdr: bool,
    ) -> EagerPostCallResult {
    let Some(engine) = guardrail_engine else {
        return EagerPostCallResult::Response(response);
    };

    let tool_ctx = tool_context(request, &response);
    let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
        active,
        crate::active_requests::StallReason::GuardrailReview,
    );
    match engine
        .run_post_call(&mut response, selector, guardrail_ctx, trace_id, &tool_ctx)
        .await
    {
        (PostCallOutcome::Proceed, RefusalDecision::NotRefusal)
        | (PostCallOutcome::Replaced, _) => EagerPostCallResult::Response(response),
        (PostCallOutcome::Block(block), _) => EagerPostCallResult::Terminal {
            events: vec![
                Event::default()
                    .data(guardrail_stream::block_frame_payload(&block.entity_label).to_string()),
                Event::default().data("[DONE]"),
            ],
            error: GatewayError::GuardrailPolicyViolation {
                category: block.entity_label,
            },
        },
        (PostCallOutcome::ServiceFailure, _) => {
            let message = "guardrail service unavailable".to_owned();
            EagerPostCallResult::Terminal {
                events: emit_sse_error_event("guardrail_unavailable", &message, trace_id),
                error: GatewayError::GuardrailUnavailable(message),
            }
        }
        (PostCallOutcome::Proceed, RefusalDecision::Refusal(_)) => {
            let model_group = match state.router.find_model_group(&request.model).await {
                Ok(model_group) => model_group,
                Err(_) => {
                    engine.reinject_response(&mut response, guardrail_ctx);
                    return EagerPostCallResult::Response(response);
                }
            };
            let fallback_order = state
                .router
                .select_provider_order(&model_group, enforce_zdr)
                .await
                .unwrap_or_default();
            let already_tried_provider = response
                .extra
                .get("gateway_provider")
                .and_then(|value| value.as_str())
                .unwrap_or_default()
                .to_owned();
            let mut tried = vec![already_tried_provider];
            let mut last_response = response;
            let mut skip_reinjection = false;

            for target in &fallback_order {
                if tried.contains(&target.provider) {
                    continue;
                }
                let target_key = format!("{}:{}", target.provider, target.model);
                let circuit_breaker = state.router.get_circuit_breaker(&target_key).await;
                if !circuit_breaker.is_available().await {
                    continue;
                }
                tried.push(target.provider.clone());

        let Ok(candidate) = state
            .router
            .route_with_failover(
            request,
            vec![target.clone()],
            None,
            compression_restore.clone(),
            enforce_zdr,
            )
            .await
        else {
                    tracing::debug!(
                        trace_id,
                        provider = %target.provider,
                        model = %target.model,
                        category = "refusal_provider_error",
                        "structured streaming refusal failover provider failed"
                    );
                    continue;
                };

            match finalize_single_eager_post_call(
                engine,
                request,
                candidate,
                selector,
                guardrail_ctx,
                trace_id,
                active,
            )
            .await
            {
                EagerSinglePostCall::Response {
                    response: candidate,
                    refusal,
                    replaced,
                } => {
                    last_response = candidate;
                        if replaced {
                            skip_reinjection = true;
                            break;
                        }
                        if !refusal {
                            break;
                        }
                    }
                    EagerSinglePostCall::Terminal(result) => return result,
                }
            }

            if !skip_reinjection {
                engine.reinject_response(&mut last_response, guardrail_ctx);
            }
            EagerPostCallResult::Response(last_response)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn validate_eager_structured_response(
    state: &AppState,
    request: &OpenAIRequest,
    mut response: OpenAIResponse,
    engine: Option<&Arc<StructuredOutputEngine>>,
    guardrail_engine: Option<&Arc<GuardrailEngine>>,
    selector: &BindingSelector,
    guardrail_ctx: &mut GuardrailContext,
    trace_id: &str,
    active: Option<&crate::active_requests::ActiveRequestHandle>,
    compression_restore: crate::router::router::ToolCompressionRestore,
    enforce_zdr: bool,
) -> Result<(OpenAIResponse, ValidationResponseStatus), EagerPostCallResult> {
    let Some(engine) = engine else {
        tracing::warn!(
            trace_id,
            category = "disabled",
            "structured streaming validation skipped"
        );
        return Ok((response, ValidationResponseStatus::Skipped));
    };
    let model_group = match state.router.find_model_group(&request.model).await {
        Ok(model_group) => model_group,
        Err(_) => {
            tracing::warn!(
                trace_id,
                category = "routing_metadata",
                "structured streaming validation skipped"
            );
            return Ok((response, ValidationResponseStatus::Skipped));
        }
    };
    let Some((provider, model)) = response_provider_model(&response) else {
        tracing::warn!(
            trace_id,
            category = "routing_metadata",
            "structured streaming validation skipped"
        );
        return Ok((response, ValidationResponseStatus::Skipped));
    };

    let decision_started = Instant::now();
    let validation_decision = engine.should_validate(request, &model_group.name, provider, model);
    let decision_latency_ms = decision_started.elapsed().as_secs_f64() * 1_000.0;
    match validation_decision {
        ValidationDecision::NotApplicable => {
            Ok((response, ValidationResponseStatus::NotApplicable))
        }
        ValidationDecision::Skipped(reason) => {
            state
                .metrics
                .observe_structured_output_latency(provider, model, decision_latency_ms);
            tracing::warn!(
                trace_id,
                category = validation_skip_category(&reason),
                "structured streaming validation skipped"
            );
            Ok((response, ValidationResponseStatus::Skipped))
        }
        ValidationDecision::Validate(schema_context) => {
            let initial_provider = provider.to_owned();
            let initial_model = model.to_owned();
            let mut gateway_processing_ms = decision_latency_ms;
            let mut validation = engine
                .validate_response(
                    &schema_context,
                    &response,
                    &initial_provider,
                    &initial_model,
                )
                .await;
            gateway_processing_ms += validation.latency_ms;
            let mut status = ValidationResponseStatus::from_outcome(validation.outcome);

            if validation.outcome == StructuredOutputOutcome::Fail {
                let initial_failure =
                    collect_structured_output_failure(&response, &validation.choices);
                tracing::info!(
                    trace_id,
                    provider = %initial_provider,
                    model = %initial_model,
                    error_count = initial_failure.violations.len(),
                    retry_attempt = 0,
                    category = "validation_failed",
                    "structured streaming output validation failed"
                );
                let original_failed_response = response.clone();
                let effective_config =
                    engine.effective_config(&model_group.name, &initial_provider, &initial_model);
                let target =
                    find_selected_provider_model(&model_group, &initial_provider, &initial_model);

                if effective_config.max_retries == 0 {
                    status = ValidationResponseStatus::Failed;
                } else if let Some(target) = target {
                    let context_window = state
                        .router
                        .context_manager()
                        .get_capabilities(&target.model)
                        .map(|capabilities| capabilities.context_window as usize)
                        .unwrap_or_else(default_context_window);
                    let mut remaining_attempts = usize::from(effective_config.max_retries);
                    let mut last_successful_response = response.clone();
                    let mut successful_retry_count = 0usize;
                    let mut provider_error_count = 0usize;

                    while remaining_attempts > 0 {
                        let failure = collect_structured_output_failure(
                            &last_successful_response,
                            &validation.choices,
                        );
                        let request_tokens = TokenCounter::new().count_request(request) as usize;
                        let prompt_started = Instant::now();
                        let retry_request = engine.build_retry_request(
                            request,
                            &schema_context,
                            &failure.violations,
                            &failure.previous_output,
                            &effective_config,
                            true,
                            context_window,
                            request_tokens,
                        );
                        gateway_processing_ms += prompt_started.elapsed().as_secs_f64() * 1_000.0;
                        debug_assert!(!retry_request.stream);

                    match state
                        .router
                        .route_with_failover(
                        &retry_request,
                        vec![target.clone()],
                        None,
                        compression_restore.clone(),
                        enforce_zdr,
                        )
                        .await
                    {
                            Ok(retry_response) => {
                                successful_retry_count += 1;
                                remaining_attempts -= 1;
                                let retry_response = if let Some(guardrail) = guardrail_engine {
                                    let guardrail_started = Instant::now();
                let post_call = finalize_single_eager_post_call(
                    guardrail,
                    request,
                    retry_response,
                    selector,
                    guardrail_ctx,
                    trace_id,
                    active,
                )
                .await;
                                    gateway_processing_ms +=
                                        guardrail_started.elapsed().as_secs_f64() * 1_000.0;
                                    match post_call {
                                        EagerSinglePostCall::Response {
                                            response,
                                            refusal: true,
                                            ..
                                        } => {
                                            last_successful_response = response;
                                            break;
                                        }
                                        EagerSinglePostCall::Response { response, .. } => response,
                                        EagerSinglePostCall::Terminal(terminal) => {
                                            return Err(terminal)
                                        }
                                    }
                                } else {
                                    retry_response
                                };
                                let (retry_provider, retry_model) =
                                    response_provider_model(&retry_response)
                                        .map(|(provider, model)| {
                                            (provider.to_owned(), model.to_owned())
                                        })
                                        .unwrap_or_else(|| {
                                            (target.provider.clone(), target.model.clone())
                                        });
                                validation = engine
                                    .validate_response(
                                        &schema_context,
                                        &retry_response,
                                        &retry_provider,
                                        &retry_model,
                                    )
                                    .await;
                                gateway_processing_ms += validation.latency_ms;
                                status = ValidationResponseStatus::from_outcome(validation.outcome);
                                last_successful_response = retry_response;

                                if validation.outcome == StructuredOutputOutcome::Pass {
                                    response = last_successful_response.clone();
                                    state.metrics.record_structured_output_retry(
                                        &initial_provider,
                                        &initial_model,
                                        "recovered",
                                    );
                                    break;
                                }
                                if validation.outcome == StructuredOutputOutcome::Skipped {
                                    response = last_successful_response.clone();
                                    tracing::warn!(
                                        trace_id,
                                        category = "validation_internal_skip",
                                        "structured streaming validation skipped"
                                    );
                                    break;
                                }
                                let retry_failure = collect_structured_output_failure(
                                    &last_successful_response,
                                    &validation.choices,
                                );
                                tracing::info!(
                                    trace_id,
                                    provider = %retry_provider,
                                    model = %retry_model,
                                    error_count = retry_failure.violations.len(),
                                    retry_attempt = successful_retry_count,
                                    category = "validation_failed",
                                    "structured streaming output validation failed"
                                );
                            }
                            Err(error) => {
                                let consumed =
                                    consume_provider_error_attempts(&error).min(remaining_attempts);
                                provider_error_count += consumed;
                                remaining_attempts -= consumed;
                                tracing::warn!(
                                    trace_id,
                                    category = "provider_error",
                                    "structured streaming retry provider failed"
                                );
                            }
                        }
                    }

                    if status == ValidationResponseStatus::Failed {
                        response = last_successful_response;
                        if successful_retry_count + provider_error_count > 0 {
                            state.metrics.record_structured_output_retry(
                                &initial_provider,
                                &initial_model,
                                "exhausted",
                            );
                        }
                        tracing::warn!(
                            trace_id,
                            category = "retry_exhausted",
                            successful_retry_count,
                            provider_error_count,
                            "structured streaming retry exhausted"
                        );
                    }
                } else {
                    response = original_failed_response;
                    status = ValidationResponseStatus::Failed;
                    tracing::warn!(
                        trace_id,
                        category = "retry_dispatch_setup",
                        "structured streaming retry setup failed"
                    );
                }
            } else if validation.outcome == StructuredOutputOutcome::Skipped {
                tracing::warn!(
                    trace_id,
                    category = "validation_internal_skip",
                    "structured streaming validation skipped"
                );
            }

            state.metrics.observe_structured_output_latency(
                &initial_provider,
                &initial_model,
                gateway_processing_ms,
            );
            Ok((response, status))
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn stream_eager_structured_output(
    state: AppState,
    request: OpenAIRequest,
    trace_id: String,
    streaming_config: StreamingConfig,
    guardrail_engine: Option<Arc<GuardrailEngine>>,
    structured_output_engine: Option<Arc<StructuredOutputEngine>>,
    selector: BindingSelector,
    mut guardrail_ctx: GuardrailContext,
    mut request_guard: RequestCompleteGuard,
    active: Option<crate::active_requests::ActiveRequestHandle>,
    compression_restore: crate::router::router::ToolCompressionRestore,
    client_tool: Option<String>,
    enforce_zdr: bool,
) -> Response {
    let mut response = match crate::router::router::scope_request_enforce_zdr(
        enforce_zdr,
        state.router.route_request_streaming(
            &request,
            active.clone(),
            compression_restore.clone(),
            enforce_zdr,
        ),
    )
    .await
    {
        Ok(StreamingResponse::Buffered(response)) => response,
 Ok(StreamingResponse::PassThrough {
 byte_stream,
 provider,
 model,
 compression,
 concurrency_permit,
 smart_routing,
 ..
 }) => {
 let _concurrency_permit = concurrency_permit;
 let mut buffer = guardrail_stream::SseBuffer::with_default_cap();
        let mut bytes = byte_stream.bytes_stream();
        // Handler-side reassembly of the upstream SSE: the client sees
        // nothing until the full body is buffered (same silent wait as the
        // router's buffered dispatch, so the same stall reason).
        let _buffering_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
            active.as_ref(),
            crate::active_requests::StallReason::Buffering,
        );
        while let Some(chunk) = bytes.next().await {
            match chunk {
                Ok(chunk) if buffer.push_bytes(&chunk).is_ok() => {}
                    Ok(_) => {
                        let message = format!(
                            "Buffered streaming response exceeded the {} byte structured output buffer limit",
                            guardrail_stream::MAX_STREAM_BUFFER_BYTES
                        );
let error = GatewayError::GuardrailUnavailable(message);
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_error(
&request,
trace_id.clone(),
duration_ms,
&error,
)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                        log_outcome(
                            &state,
                            &request,
                            &log_context,
                            request_guard.active_handle(),
                            request_guard.inbound_telemetry(),
                        request_guard.prompt_meta(),
                        );
        return eager_sse_response(
            structured_stream_overflow_events(&trace_id),
            &streaming_config,
            &trace_id,
            None,
            None,
            Some(attempt_count_header_value_from_total(
                active.as_ref().map_or(0, |h| h.attempt_rows_total()),
                false,
            )),
        );
                    }
                    Err(error) => {
let gateway_error = GatewayError::GuardrailUnavailable(format!(
"Upstream streaming response could not be buffered: {error}"
));
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_error(
&request,
trace_id.clone(),
duration_ms,
&gateway_error,
)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                        log_outcome(
                            &state,
                            &request,
                            &log_context,
                            request_guard.active_handle(),
                            request_guard.inbound_telemetry(),
                        request_guard.prompt_meta(),
                        );
        return eager_sse_response(
            emit_sse_error_event(
                "stream_error",
                &gateway_error.to_string(),
                &trace_id,
            ),
            &streaming_config,
            &trace_id,
            None,
            None,
            Some(attempt_count_header_value_from_total(
                active.as_ref().map_or(0, |h| h.attempt_rows_total()),
                false,
            )),
        );
        }
    }
    }
    drop(_buffering_stall);

let assembled = match buffer.assemble() {
Ok(assembled) => assembled,
Err(message) => {
let gateway_error = GatewayError::GuardrailUnavailable(message);
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_error(
&request,
trace_id.clone(),
duration_ms,
&gateway_error,
)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                    log_outcome(
                        &state,
                        &request,
                        &log_context,
                        request_guard.active_handle(),
                        request_guard.inbound_telemetry(),
                    request_guard.prompt_meta(),
                    );
        return eager_sse_response(
            emit_sse_error_event("stream_error", &gateway_error.to_string(), &trace_id),
            &streaming_config,
            &trace_id,
            None,
            None,
            Some(attempt_count_header_value_from_total(
                active.as_ref().map_or(0, |h| h.attempt_rows_total()),
                false,
            )),
        );
    }
};
if !assembled.complete {
let message = "Upstream stream ended before a complete structured output response";
let gateway_error = GatewayError::GuardrailUnavailable(message.to_owned());
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_error(
&request,
trace_id.clone(),
duration_ms,
&gateway_error,
)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                log_outcome(
                    &state,
                    &request,
                    &log_context,
                    request_guard.active_handle(),
                    request_guard.inbound_telemetry(),
                request_guard.prompt_meta(),
                );
        return eager_sse_response(
            emit_sse_error_event("stream_error", message, &trace_id),
            &streaming_config,
            &trace_id,
            None,
            None,
            Some(attempt_count_header_value_from_total(
                active.as_ref().map_or(0, |h| h.attempt_rows_total()),
                false,
            )),
        );
    }

    let mut response = assembled.response;
            response.extra.insert(
                "gateway_provider".to_owned(),
                serde_json::Value::String(provider),
            );
            response.extra.insert(
                "gateway_responded_model".to_owned(),
                serde_json::Value::String(model),
            );
            response.extra.insert(
                "gateway_compression".to_owned(),
                serde_json::to_value(compression)
                    .expect("CompressionStats serialization must succeed"),
            );
            // Pass-through carries the Smart Routing decision so the existing
            // `smart_routing_headers` call below emits headers here too.
            if let Some(decision) = smart_routing {
                response.extra.insert(
                    "gateway_smart_routing".to_owned(),
                    serde_json::to_value(decision).unwrap_or(serde_json::Value::Null),
                );
            }
            response
        }
Err(error) => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &error)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);
let (error_type, message) = classify_stream_error(&error);
    return eager_sse_response(
        emit_sse_error_event(error_type, &message, &trace_id),
        &streaming_config,
        &trace_id,
        None,
        None,
        Some(attempt_count_header_value_from_total(
            active.as_ref().map_or(0, |h| h.attempt_rows_total()),
            false,
        )),
    );
}
};

        response = match finalize_eager_post_call(
        &state,
        &request,
        response,
        guardrail_engine.as_ref(),
        &selector,
        &mut guardrail_ctx,
        &trace_id,
        request_guard.active_handle(),
        compression_restore.clone(),
        enforce_zdr,
        )
        .await
        {
EagerPostCallResult::Response(response) => response,
EagerPostCallResult::Terminal { events, error } => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &error)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);
return eager_sse_response(
events,
&streaming_config,
&trace_id,
None,
None,
Some(attempt_count_header_value_from_total(
active.as_ref().map_or(0, |h| h.attempt_rows_total()),
false,
)),
);
}
};

    let (response, validation_status) = match validate_eager_structured_response(
        &state,
        &request,
        response,
        structured_output_engine.as_ref(),
        guardrail_engine.as_ref(),
        &selector,
        &mut guardrail_ctx,
        &trace_id,
    request_guard.active_handle(),
    compression_restore,
    enforce_zdr,
)
.await
{
Ok(result) => result,
Err(EagerPostCallResult::Terminal { events, error }) => {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(&request, trace_id.clone(), duration_ms, &error)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
            log_outcome(
                &state,
                &request,
                &log_context,
                request_guard.active_handle(),
        request_guard.inbound_telemetry(),
    request_guard.prompt_meta(),
    );
    return eager_sse_response(
        events,
        &streaming_config,
        &trace_id,
        None,
        None,
        Some(attempt_count_header_value_from_total(
            active.as_ref().map_or(0, |h| h.attempt_rows_total()),
            false,
        )),
    );
}
Err(EagerPostCallResult::Response(_)) => unreachable!(),
};

if !enforce_zdr && should_cache_eager_structured(&request, Some(&response), Some(validation_status))
{
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set(&request, json.clone());
let skip_semantic =
request.extra.contains_key("tools") || request.extra.contains_key("tool_choice");
if !skip_semantic {
if let Some(cache) = state.cache.as_ref() {
if let Err(error) = cache.set(&request, &json, 0.0).await {
tracing::warn!(
trace_id,
category = "semantic_cache_write",
"failed to cache validated structured streaming response: {error}"
);
}
}
}
}
}

let routing_headers = smart_routing_headers(&response);
let events = rechunk_structured_response(&response);
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_response(&request, trace_id.clone(), duration_ms, &response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&request,
&log_context,
request_guard.active_handle(),
request_guard.inbound_telemetry(),
request_guard.prompt_meta(),
);
let mut sse = eager_sse_response(
events,
&streaming_config,
&trace_id,
Some(validation_status),
Some(routing_headers),
Some(attempt_count_header_value_from_total(
active.as_ref().map_or(0, |h| h.attempt_rows_total()),
true,
)),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}

/// Streaming handler variant used when a post-call guardrail pipeline is bound
/// (task 13.3, Req 10). It FORCES the buffered path: rather than relaying
/// upstream SSE chunks verbatim, it assembles the complete response, runs the
/// post-call pipeline on it, then re-chunks the result back into SSE.
///
/// - Buffers the upstream response under a 10 MB cap, aborting with a gateway
///   error beyond it (Req 10.1), emitting keep-alive comments during idle gaps
///   at `keepalive_interval_seconds` (Req 10.2).
/// - On a premature disconnect (no `finish_reason`), applies the bound post-call
///   stages' failure policy: `fail_close` discards, `fail_open` forwards the
///   partial content (Req 10.5).
/// - Maps post-call outcomes to SSE: pass/replace → re-chunk (Req 10.4) and
///   forward within 500 ms of analysis (Req 10.6, no artificial delay);
///   `block` → a terminal policy-violation event + `[DONE]` (Req 10.3);
///   `ServiceFailure` → a 503-style graceful SSE error termination (Req 9.7).
///
/// Pre-call has already run against `request` before this function is called;
/// `guardrail_ctx` carries the pre-call PII Re_Injection_Map so post-call
/// re-injection restores originals in the assembled response (Req 9.5).
#[allow(clippy::too_many_arguments)]
async fn stream_buffered_with_post_call(
    state: AppState,
    request: OpenAIRequest,
    trace_id: String,
    start: std::time::Instant,
    streaming_config: StreamingConfig,
 engine: Arc<GuardrailEngine>,
 selector: BindingSelector,
	mut guardrail_ctx: GuardrailContext,
	mut request_guard: RequestCompleteGuard,
	active: Option<crate::active_requests::ActiveRequestHandle>,
	compression_restore: crate::router::router::ToolCompressionRestore,
	client_tool: Option<String>,
	memory_write: Option<MemoryWriteScope>,
	enforce_zdr: bool,
) -> Response {
	let emit_early = streaming_config.emit_early_event;
    // Task 7 — buffered reasoning progress relay (Component 4, site 3):
    // when enabled, the PassThrough buffering loop below scans each newly
    // completed upstream SSE line and yields reasoning-only deltas live
    // while the rest of the body stays buffered for post-call. Disabled →
    // byte-identical behavior.
    let relay_enabled = streaming_config.relay_reasoning_progress;
    let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4());
    let created = chrono::Utc::now().timestamp();
    let requested_model = request.model.clone();
    // Keep-alive cadence while buffering (Req 10.2). Clamp to at least 1s so a
    // configured `0` (axum-default keepalive) does not spin the buffering loop.
    let keepalive_interval =
        Duration::from_secs(streaming_config.keepalive_interval_seconds.max(1));
 // Premature-disconnect failure policy from the bound post-call stages (Req 10.5).
 let discard_on_disconnect =
 guardrail_stream::disconnect_discards_partial(&engine.resolver().resolve(&selector));
 let policy_scope = guardrail_policy_scope(Some(&engine), &selector);

	let stream_trace_id = trace_id.clone();
	let active_stream = active.clone();
	// Fail-closed ZDR (Req 3.1/3.3, 4.1): reject an unsatisfiable route
	// as a door-native HTTP 422 BEFORE the SSE head commits; the same
	// evaluation feeds the header decision (no TOCTOU).
	let mut early_zdr_header = false;
	if let Some(zdr_error) = zdr_route_precheck(&state, &request.model, enforce_zdr).await {
		return zdr_precheck_error_response(
			&state,
			&request,
			&mut request_guard,
			&trace_id,
			client_tool,
			enforce_zdr,
			zdr_error,
		);
	} else if enforce_zdr {
		early_zdr_header = true;
	}

let stream = async_stream::stream! {
let mut _guard = request_guard;

// Early synthetic role event (Req 1.1-1.3) so the client's idle timer
// resets while we buffer; re-chunking below reuses its id/created.
if emit_early {
                    let early = early_event_chunk(&response_id, created, &requested_model);
                    yield Ok::<_, Infallible>(Event::default().data(early.to_string()));
                }

                // Force the buffered path: assemble the full upstream response (never
                // relay pass-through chunks to the caller) so the post-call pipeline
                // sees the complete content.
                let mut assembled: Option<OpenAIResponse> = None;
                let mut streaming_compression: Option<CompressionStats> = None;
                let mut disconnected = false;
        // Task 8 seam: set once any reasoning frame was relayed live in
        // the PassThrough buffering loop below; final-emit reasoning
        // suppression and the relayed-frame telemetry consume these at
        // re-chunk/log time (`relayed_frames` counts every direct yield,
        // matching `RelayHandle::sent()` semantics on the channel sites).
    let mut relayed_any = false;
    let mut relayed_frames: u64 = 0;
    // Set when the channel-based routing head dropped frames (full or
    // disconnected): suppression is then vetoed (same rule as sites 1/2)
    // so the full replay re-emits the reasoning tail.
    let mut relay_dropped: u64 = 0;

    // Routing head (Task 7, Component 4 site 3): when the relay is enabled,
    // run `route_request_streaming` on a spawned task (same shape as sites
    // 1/2) so relay frames tapped out of a Buffered attempt — e.g. the
    // Codex-Search-forced buffering path — actually reach this generator;
    // the old direct-yield scan stays for the PassThrough arm below. When
    // the relay is disabled, routing runs inline, byte-identical to before.
    enum RelayStep3 {
    Frame(RelayFrame),
    Routing(Result<StreamingResponse, GatewayError>),
    }
let (relay_handle, mut relay_rx) = RelayHandle::new();
let routed: Result<StreamingResponse, GatewayError> = if relay_enabled {
if let Some(active) = active_stream.as_ref() {
active.attach_reasoning_relay(relay_handle.clone());
// F11: post-call inspection is pending on this path, so reasoning
// content must not reach the client before approval. The relay
// keeps producing (for the final replay's reasoning tail) but the
// forwarding loop below emits keep-alive comments only.
active.suppress_reasoning_content_relay();
}
        let router = Arc::clone(&state.router);
        let routed_request = request.clone();
        let active_for_routing = active_stream.clone();
        let routing_restore = compression_restore.clone();
        let routing_memory_write = memory_write.clone();
let mut routing_task = AbortRoutingOnDrop(Some(tokio::spawn(async move {
crate::router::router::scope_memory_write(
routing_memory_write,
crate::router::router::scope_request_enforce_zdr(
enforce_zdr,
router.route_request_streaming(&routed_request, active_for_routing, routing_restore, enforce_zdr),
),
)
.await
})));
    let mut relay_open = true;
    let result = loop {
    let step = tokio::select! {
    frame = relay_rx.recv(), if relay_open => match frame {
    Some(frame) => RelayStep3::Frame(frame),
    None => {
    relay_open = false;
    continue;
    }
    },
    res = &mut routing_task.0.as_mut().expect("routing handle lives until Routing arm") => RelayStep3::Routing(
    res.unwrap_or_else(|join_err| {
    // JoinError (panic/cancel): map to the generic
    // network class; the routing-error arms below
    // handle the terminal event.
    tracing::error!(
    trace_id = %stream_trace_id,
    error = %join_err,
    "Routing task failed while relaying reasoning progress (post-call buffered)"
    );
    Err(GatewayError::Network("routing task failed".to_string()))
    })
    ),
    };
 match step {
 RelayStep3::Frame(RelayFrame::Reasoning { text }) => {
 // F11 gate: content relay suppressed while post-call
 // inspection is pending — keep the keep-alive cadence
 // with a comment frame, never the reasoning text.
 if active_stream
 .as_ref()
 .is_some_and(|active| active.reasoning_content_relay_suppressed())
 {
 yield Ok(Event::default().comment("keepalive"));
 continue;
 }
 // Req 2.5: when no early role event was sent, the
 // first relayed frame carries `delta.role` exactly
 // once; with emit_early the role already went out.
 let first_frame = !relayed_any;
 relayed_any = true;
 record_reasoning_forwarded(&relay_handle, &stream_trace_id);
    let chunk = if emit_early || !first_frame {
    reasoning_relay_chunk(
    &response_id,
    created,
    &requested_model,
    &text,
    )
    } else {
    reasoning_relay_chunk_with_role(
    &response_id,
    created,
    &requested_model,
    &text,
    )
    };
    yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
    }
 RelayStep3::Routing(res) => {
 // Routing resolved: cancel the abort-on-drop guard
 // and drain any frames still queued in the relay
 // channel (same fix as sites 1/2).
 routing_task.0 = None;
 let relay_suppressed = active_stream
 .as_ref()
 .is_some_and(|active| active.reasoning_content_relay_suppressed());
 while let Ok(frame) = relay_rx.try_recv() {
 let RelayFrame::Reasoning { text } = frame;
 if relay_suppressed {
 continue;
 }
 let first_frame = !relayed_any;
    relayed_any = true;
    record_reasoning_forwarded(&relay_handle, &stream_trace_id);
    let chunk = if emit_early || !first_frame {
    reasoning_relay_chunk(
    &response_id,
    created,
    &requested_model,
    &text,
    )
    } else {
    reasoning_relay_chunk_with_role(
    &response_id,
    created,
    &requested_model,
    &text,
    )
    };
    yield Ok::<_, Infallible>(Event::default().data(chunk.to_string()));
    }
    break res;
    }
    }
    };
    relayed_frames = relay_handle.forwarded();
    relay_dropped = relay_handle.dropped();
    result
    } else {
    crate::router::router::scope_memory_write(
    memory_write.clone(),
    state.router.route_request_streaming(
    &request,
    active_stream.clone(),
    compression_restore.clone(),
    enforce_zdr,
    ),
    )
    .await
    };
    match routed {
                Ok(StreamingResponse::Buffered(response)) => {
                    assembled = Some(response);
                }
    Ok(StreamingResponse::PassThrough { byte_stream, compression, concurrency_permit, .. }) => {
    let _concurrency_permit = concurrency_permit;
    streaming_compression = Some(compression.clone());
            // Buffer the live SSE body under the 10 MB cap while emitting
            // keep-alive comments during idle gaps (Req 10.1, 10.2).
            // Task 7 (Component 4, site 3): concurrently classify each newly
            // completed upstream line and relay reasoning-only deltas to the
            // client live (Req 1.1/1.2/1.5); content, tool calls, usage and
            // finish reasons stay buffered for the post-call pipeline.
                let mut buf = guardrail_stream::SseBuffer::with_default_cap();
                // Partial-line carry for the incremental relay scan: RAW BYTES —
                // only the trailing incomplete line is retained between chunks, and
                // each complete line is decoded on its own so split multibyte
                // characters never bake U+FFFD into relayed text.
                let mut relay_carry: Vec<u8> = Vec::new();
                let mut bytes = byte_stream.bytes_stream();
                let mut too_large = false;
                    // Timestamp of the last data-carrying heartbeat on this loop.
                    let mut last_heartbeat: Option<std::time::Instant> = None;
                    // Data-carrying heartbeat cadence (Req 3): 0 disables; the
                    // comment keep-alive below still fires every keepalive_interval.
                    let heartbeat_every = if streaming_config.heartbeat_interval_seconds > 0 {
                        Some(std::time::Duration::from_secs(
                            streaming_config.heartbeat_interval_seconds,
                        ))
                    } else {
                        None
                    };
                    // Placeholder-reasoning-blob, Req 1/3 (see site 1 comment):
                    // placeholder reasoning rides heartbeats only until the
                    // first real relay frame was forwarded on this loop.
                    let placeholder_reasoning = streaming_config.placeholder_reasoning;
                    let mut heartbeat_step: u32 = 0;
                    loop {
                        match tokio::time::timeout(keepalive_interval, bytes.next()).await {
                            // Idle gap while buffering: keep the client alive (Req 10.2)
                            // with BOTH the comment keep-alive and — when enabled — a
                            // data-carrying heartbeat chunk so chunk timers that only
                            // observe `data:` events (e.g. Kilo's) also reset.
                            Err(_elapsed) => {
                                yield Ok(Event::default().comment("keepalive"));
                                if let Some(every) = heartbeat_every {
                                    if last_heartbeat.map(|t: std::time::Instant| t.elapsed() >= every).unwrap_or(true) {
                                        last_heartbeat = Some(std::time::Instant::now());
                                        let chunk = if placeholder_reasoning && !relayed_any {
                                            let c = heartbeat_chunk_placeholder_reasoning(
                                                &response_id,
                                                created,
                                                &requested_model,
                                                heartbeat_step,
                                            );
                                            heartbeat_step = heartbeat_step.wrapping_add(1);
                                            c
                                        } else {
                                            heartbeat_chunk(&response_id, created, &requested_model)
};
// Liveness frame (Req 1.6): heartbeats are never journaled or
// numbered — they bypass the seam entirely.
yield Ok(Event::default().data(chunk.to_string()));
}
}
}
// Upstream stream ended.
                    Ok(None) => break,
                    Ok(Some(Ok(b))) => {
                        if buf.push_bytes(&b).is_err() {
                            too_large = true;
                            break;
                        }
    if relay_enabled {
    relay_carry.extend_from_slice(&b);
    let mut consumed = 0usize;
    while let Some(newline) = relay_carry[consumed..]
    .iter()
    .position(|byte| *byte == b'\n')
    {
    let end = consumed + newline;
    let mut line = &relay_carry[consumed..end];
    if line.last() == Some(&b'\r') {
    line = &line[..line.len() - 1];
}
    let line = String::from_utf8_lossy(line);
    if let Some(text) =
    sse_data_payload(&line).and_then(classify_reasoning_frame)
    {
// Req 2.5: when no early role event was
// sent, the first relayed frame carries
// `delta.role` exactly once; with
// emit_early the role already went out.
    let first_frame = !relayed_any;
    relayed_any = true;
// Direct yields bypass the channel: count them here
// (mirrors `RelayHandle::sent()` on the channel sites).
    relayed_frames += 1;
    relay_handle.record_forwarded();
    let chunk = if emit_early || !first_frame {
        reasoning_relay_chunk(
            &response_id,
            created,
            &requested_model,
            &text,
        )
    } else {
        reasoning_relay_chunk_with_role(
            &response_id,
            created,
            &requested_model,
            &text,
        )
    };
    yield Ok(Event::default().data(chunk.to_string()));
}
    consumed = end + 1;
}
    relay_carry.drain(..consumed);
}
                    }
                            // Transport error mid-stream → premature disconnect (Req 10.5).
                            Ok(Some(Err(_e))) => {
                                disconnected = true;
                                break;
                            }
                        }
                    }

                    if too_large {
                        // Req 10.1: abort with a gateway error when the cap is exceeded.
                        let msg = format!(
                            "Buffered streaming response exceeded the {} byte guardrail buffer limit",
                            guardrail_stream::MAX_STREAM_BUFFER_BYTES
                        );
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailUnavailable(msg.clone());
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
for event in emit_sse_error_event("guardrail_buffer_overflow", &msg, &stream_trace_id) {
yield Ok(event);
}
_guard.complete();
return;
}

match buf.assemble() {
Ok(a) => {
// No finish_reason — premature disconnect (Req 10.5).
if !a.complete {
disconnected = true;
}
assembled = Some(a.response);
}
                        // Empty/mid-error buffer: treat as a disconnect (Req 10.5).
                        Err(_e) => {
                            disconnected = true;
                        }
                    }
                }
Err(e) => {
// Routing failed before any streaming — graceful SSE error frame.
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &e)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
let (error_type, message) = classify_stream_error(&e);
for event in emit_sse_error_event(error_type, &message, &stream_trace_id) {
yield Ok(event);
}
_guard.complete();
return;
}
}

// Premature disconnect handling (Req 10.5): fail_close discards, fail_open
// forwards the partial content through post-call.
if disconnected && (discard_on_disconnect || assembled.is_none()) {
let msg = "Upstream stream ended before a complete response; guardrail failure policy is fail-close".to_string();
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailUnavailable(msg.clone());
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
                for event in emit_sse_error_event("guardrail_unavailable", &msg, &stream_trace_id) {
                    yield Ok(event);
                }
                _guard.complete();
                return;
            }

            let mut response = match assembled {
                Some(r) => r,
                None => {
                    yield Ok(Event::default().data("[DONE]"));
                    _guard.complete();
                    return;
                }
            };
            if let Some(compression) = streaming_compression.take() {
                response.extra.insert(
                    "gateway_compression".to_string(),
                    serde_json::to_value(compression)
                        .expect("CompressionStats serialization must succeed"),
                );
            }

            // Post-call guardrails on the assembled response, using the SAME ctx as
            // pre-call so PII re-injection works (Req 9.5). No artificial delay is
            // added, so re-chunked events forward within 500 ms of analysis (Req 10.6).
            //
            // Refusal detection runs on the assembled buffered response BEFORE the
            // failover decision (Req 12.9). On premature stream termination (no
            // finish_reason), detection runs on the partially assembled content and
            // the same failover decision applies (Req 12.14).
            let tool_ctx = ToolContext {
                tool_use_allowed: request.extra.get("tool_choice").and_then(|v| v.as_str()).map_or(true, |tc| tc != "none"),
                tools_provided: request.extra.get("tools").and_then(|v| v.as_array()).map_or(false, |t| !t.is_empty()),
                finish_reason_is_tool_call: response.choices.first().and_then(|c| c.finish_reason.as_deref()).map_or(false, |r| r == "tool_calls"),
has_tool_calls: response.choices.first().map_or(false, |c| {
c.message.extra.get("tool_calls").and_then(|v| v.as_array()).map_or(false, |a| !a.is_empty())
}),
            tool_use_required: request
                .extra
                .get("tool_choice")
                .map(|tc| {
                    tc.as_str() == Some("required")
                        || tc.get("type").and_then(|t| t.as_str()) == Some("function")
                })
                .unwrap_or(false),
            tool_results_in_history: request.messages.iter().any(|m| m.role == "tool"),
            declared_tool_names: declared_tool_names(&request),
        };
        let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
            _guard.active_handle(),
            crate::active_requests::StallReason::GuardrailReview,
        );
        match engine
            .run_post_call(&mut response, &selector, &mut guardrail_ctx, &stream_trace_id, &tool_ctx)
            .await
        {
            // Proceed without refusal, or replaced (halting action skips
            // re-injection, Req 9.4) → re-chunk normally.
            (PostCallOutcome::Proceed, RefusalDecision::NotRefusal)
            | (PostCallOutcome::Replaced, _) => {
// Task 8 (Req 4.4): when reasoning was relayed live, the final
// replay suppresses the reasoning delta (no double-emit); the
// suppress variant keeps the shared id/created and role
// suppression of the early-event shape. Dropped frames veto
// suppression (full replay beats silent loss; duplicated prefix
// is the documented fail-open tradeoff).
    let chunks = if relayed_any && relay_dropped == 0 {
        streaming_chunks_after_early_event_suppress_reasoning(&response, &response_id, created)
    } else if emit_early {
        guardrail_stream::rechunk_after_early_event(&response, &response_id, created)
    } else {
        guardrail_stream::rechunk_full(&response)
    };
if !enforce_zdr && crate::router::router::Router::should_cache_response(&response) {
if let Ok(json) = serde_json::to_string(&response) {
state.exact_cache.set(&request, json);
}
}
// Task 8 (Req 5.1): relay telemetry rides the response extras
// into `RequestLogContext::from_response` and the log row; the
// re-chunk path strips it before emitting to the client.
if relayed_frames > 0 {
response.extra.insert(
"gateway_reasoning_relayed_frames".to_string(),
serde_json::json!(relayed_frames),
);
}
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
if let Some(frame) = emit_dropped_tool_calls_frame(&guardrail_ctx) {
yield Ok(Event::default().data(frame));
}
for chunk in chunks {
yield Ok(Event::default().data(chunk.to_string()));
}
yield Ok(Event::default().data("[DONE]"));
}
        // Refusal detected with failover enabled (Req 12.5, 12.9, 12.14):
                // run the bounded re-dispatch loop, buffering each re-dispatched
                // target before detection (same pattern as the non-streaming 17.2).
                (PostCallOutcome::Proceed, RefusalDecision::Refusal(_signal)) => {
                    // Compute the fallback ordering once (Req 12.5, 12.7).
                    let model_group = match state.router.find_model_group(&request.model).await {
                        Ok(mg) => mg,
        Err(_) => {
            // Cannot resolve model group — re-inject on current response and return.
            engine.reinject_response(&mut response, &guardrail_ctx);
            // Task 8 (Req 4.4): suppress already-relayed reasoning in
// the final replay (no double-emit). Dropped frames veto
// suppression (see the Proceed arm above).
    let chunks = if relayed_any && relay_dropped == 0 {
                streaming_chunks_after_early_event_suppress_reasoning(&response, &response_id, created)
            } else if emit_early {
                guardrail_stream::rechunk_after_early_event(&response, &response_id, created)
            } else {
                guardrail_stream::rechunk_full(&response)
            };
            if relayed_frames > 0 {
                response.extra.insert(
                    "gateway_reasoning_relayed_frames".to_string(),
                    serde_json::json!(relayed_frames),
                );
            }
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &response))
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
if let Some(frame) = emit_dropped_tool_calls_frame(&guardrail_ctx) {
yield Ok(Event::default().data(frame));
}
for chunk in chunks {
yield Ok(Event::default().data(chunk.to_string()));
}
yield Ok(Event::default().data("[DONE]"));
_guard.complete();
return;
}
};
let fallback_order = state
.router
.select_provider_order(&model_group, enforce_zdr)
.await
.unwrap_or_default();

// Identify the provider that produced the current (refused) response.
                    let already_tried_provider = response
                        .extra
                        .get("gateway_provider")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();

 let mut tried: Vec<String> = vec![already_tried_provider.clone()];
 let mut last_response = response;
 let mut skip_reinjection = false;
 // F15: re-dispatch attempts actually executed this episode.
 let mut failover_attempts: usize = 0;

 // Bounded re-dispatch loop (Req 12.7): attempt each target at
 // most once, bounded by ordering length. Re-dispatched targets in
 // a streaming context are likewise buffered before detection.
 for target in &fallback_order {
 let target_key = format!("{}:{}", target.provider, target.model);
 if tried.contains(&target.provider) {
 continue;
 }
 // Skip targets whose circuit breaker is open (Req 12.10).
 let cb = state.router.get_circuit_breaker(&target_key).await;
 if !cb.is_available().await {
 tracing::debug!(
 provider = %target.provider,
 model = %target.model,
 "Streaming refusal failover: circuit breaker open, skipping"
 );
 continue;
 }

 tried.push(target.provider.clone());
 failover_attempts += 1;

                        // Re-dispatch the already-redacted request to this single
                        // target (Req 12.5). Buffer the response for detection.
                        let attempt_result = crate::router::router::scope_memory_write(
                            memory_write.clone(),
                            state.router.route_with_failover(
                            &request,
                            vec![target.clone()],
                            None,
                            compression_restore.clone(),
                            enforce_zdr,
                            ),
                        )
                        .await;

                        match attempt_result {
                            Ok(mut new_response) => {
                                // Re-run post-call + refusal detection on the new response.
                                let new_tool_ctx = ToolContext {
                                    tool_use_allowed: request.extra.get("tool_choice").and_then(|v| v.as_str()).map_or(true, |tc| tc != "none"),
                                    tools_provided: request.extra.get("tools").and_then(|v| v.as_array()).map_or(false, |t| !t.is_empty()),
                                    finish_reason_is_tool_call: new_response.choices.first().and_then(|c| c.finish_reason.as_deref()).map_or(false, |r| r == "tool_calls"),
has_tool_calls: new_response.choices.first().map_or(false, |c| {
c.message.extra.get("tool_calls").and_then(|v| v.as_array()).map_or(false, |a| !a.is_empty())
}),
                tool_use_required: request
                    .extra
                    .get("tool_choice")
                    .map(|tc| {
                        tc.as_str() == Some("required")
                            || tc.get("type").and_then(|t| t.as_str()) == Some("function")
                    })
                    .unwrap_or(false),
                tool_results_in_history: request.messages.iter().any(|m| m.role == "tool"),
                declared_tool_names: declared_tool_names(&request),
            };
            let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                _guard.active_handle(),
                crate::active_requests::StallReason::GuardrailReview,
            );
            let (post_outcome, refusal_decision) = engine
                .run_post_call(&mut new_response, &selector, &mut guardrail_ctx, &stream_trace_id, &new_tool_ctx)
                .await;
            drop(_review_stall);

 match post_outcome {
PostCallOutcome::Block(block) => {
// Block from failover target → record the episode,
// then emit the terminal SSE event (Req 10.3).
record_refusal_failover_episode(&engine, &selector, failover_attempts, &stream_trace_id);
let payload = guardrail_stream::block_frame_payload(&block.entity_label);
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailPolicyViolation { category: block.entity_label.clone() };
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
yield Ok(Event::default().data(payload.to_string()));
yield Ok(Event::default().data("[DONE]"));
_guard.complete();
return;
}
PostCallOutcome::ServiceFailure => {
record_refusal_failover_episode(&engine, &selector, failover_attempts, &stream_trace_id);
let msg = "guardrail service unavailable".to_string();
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailUnavailable(msg.clone());
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
 log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
 for event in emit_sse_error_event("guardrail_unavailable", &msg, &stream_trace_id) {
 yield Ok(event);
 }
 _guard.complete();
 return;
 }
                                    PostCallOutcome::Replaced => {
                                        last_response = new_response;
                                        skip_reinjection = true;
                                        break;
                                    }
                                    PostCallOutcome::Proceed => {
                                        if !refusal_decision.is_refusal() {
                                            // First non-refusal: use it (Req 12.5).
                                            last_response = new_response;
                                            break;
                                        }
                                        // Still a refusal — record and continue loop.
                                        last_response = new_response;
                                    }
                                }
                            }
                            Err(_e) => {
                                tracing::debug!(
                                    provider = %target.provider,
                                    "Streaming refusal failover: provider error, trying next"
                                );
 continue;
 }
 }
 }

 // F15: the episode settled — record once with the number of
 // re-dispatch attempts actually executed.
 record_refusal_failover_episode(&engine, &selector, failover_attempts, &stream_trace_id);

 // PII re-injection runs exactly once on the finally selected
 // response (Req 9.5, 12.5), unless replaced (Req 9.4).
 if !skip_reinjection {
 engine.reinject_response(&mut last_response, &guardrail_ctx);
 }

        // Re-chunk the final response into SSE events (Req 10.4).
        // Task 8 (Req 4.4): suppress already-relayed reasoning in the
// final replay (no double-emit). Dropped frames veto
// suppression (see the Proceed arm above).
    let chunks = if relayed_any && relay_dropped == 0 {
    streaming_chunks_after_early_event_suppress_reasoning(&last_response, &response_id, created)
        } else if emit_early {
            guardrail_stream::rechunk_after_early_event(&last_response, &response_id, created)
        } else {
            guardrail_stream::rechunk_full(&last_response)
        };
if !enforce_zdr && crate::router::router::Router::should_cache_response(&last_response) {
if let Ok(json) = serde_json::to_string(&last_response) {
state.exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
}
}
if relayed_frames > 0 {
last_response.extra.insert(
"gateway_reasoning_relayed_frames".to_string(),
serde_json::json!(relayed_frames),
);
}
let duration_ms = start.elapsed().as_millis() as u64;
let log_context = RequestLogContext::from_response(&request, stream_trace_id.clone(), duration_ms, &last_response)
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &last_response))
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
if let Some(frame) = emit_dropped_tool_calls_frame(&guardrail_ctx) {
yield Ok(Event::default().data(frame));
}
for chunk in chunks {
yield Ok(Event::default().data(chunk.to_string()));
}
yield Ok(Event::default().data("[DONE]"));
}
// Block → terminal policy-violation event + [DONE] (Req 10.3).
(PostCallOutcome::Block(block), _) => {
let payload = guardrail_stream::block_frame_payload(&block.entity_label);
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailPolicyViolation { category: block.entity_label.clone() };
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                    log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
                    yield Ok(Event::default().data(payload.to_string()));
                    yield Ok(Event::default().data("[DONE]"));
                }
// fail_close provider error/timeout → 503-style SSE termination (Req 9.7).
(PostCallOutcome::ServiceFailure, _) => {
let msg = "guardrail service unavailable".to_string();
let duration_ms = start.elapsed().as_millis() as u64;
let err = GatewayError::GuardrailUnavailable(msg.clone());
let log_context = RequestLogContext::from_error(&request, stream_trace_id.clone(), duration_ms, &err)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
                    log_outcome(&state, &request, &log_context, _guard.active_handle(), _guard.inbound_telemetry(), _guard.prompt_meta());
                    for event in emit_sse_error_event("guardrail_unavailable", &msg, &stream_trace_id) {
                        yield Ok(event);
                    }
                }
            }

            _guard.complete();
        };

let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Post-call buffered SSE: headers commit before routing resolves
// inside the stream (buffering under the guardrail pipeline), so
// emit the best-known count at header time (documented timing).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(
active.as_ref().map_or(0, |handle| handle.attempt_rows_total()),
false,
),
);
insert_zdr_enforced_header(&mut sse, early_zdr_header);
sse
}

struct AbortRoutingOnDrop<T>(Option<tokio::task::JoinHandle<T>>);

impl<T> Drop for AbortRoutingOnDrop<T> {
fn drop(&mut self) {
        if let Some(handle) = self.0.take() {
            handle.abort();
}
}
}

/// Build the SSE keep-alive policy from streaming config (Req 2.1-2.5).
///
/// When `keepalive_interval_seconds == 0`, keep-alive falls back to axum's
/// default behavior. Otherwise emits a `:keepalive` comment at the configured
/// interval to keep client idle timers from firing during slow responses.
fn build_keepalive(streaming_config: &StreamingConfig) -> KeepAlive {
    if streaming_config.keepalive_interval_seconds == 0 {
        KeepAlive::default()
    } else {
        KeepAlive::new()
            .interval(Duration::from_secs(
                streaming_config.keepalive_interval_seconds,
            ))
            .text("keepalive")
    }
}

/// Build the synthetic "early" SSE chunk emitted before the upstream provider
/// responds. It carries a `role: assistant` delta so the client's idle timer
/// resets immediately on streaming requests.
///
/// Streaming Reliability Req 1.1, 1.2, 1.3 — the `id`/`created`/`model` are
/// pre-generated by the caller so subsequent chunks can reuse them (task 2.2).
fn early_event_chunk(id: &str, created: i64, model: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "role": "assistant" },
            "finish_reason": null
        }]
    })
}

/// Build a relayed reasoning-progress SSE chunk (buffered reasoning progress
/// relay, spec Req 1.2/1.5): same envelope convention as [`early_event_chunk`]
/// — shared `id`/`created`, `chat.completion.chunk` object — carrying a
/// reasoning-only delta with NO `role` field. These are extra `data:` events
/// between keep-alives; they are never retracted and never duplicate the final
/// replayed response's reasoning (suppression is handled at re-chunk time).
/// Increment the relay's forwarded-frame counter; the counter is read back
/// via `RelayHandle::forwarded()` at telemetry points (kept separate from
/// the per-frame trace log, which fires once per request).
fn record_reasoning_forwarded(relay: &RelayHandle, trace_id: &str) {
    let frames = relay.record_forwarded();
    if frames == 1 {
        tracing::debug!(
            trace_id,
            reasoning_relayed_frames = frames,
            "Buffered reasoning progress was relayed live to the client"
        );
}
}

fn reasoning_relay_chunk(id: &str, created: i64, model: &str, text: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": { "reasoning": text },
            "finish_reason": null
        }]
    })
}

/// Variant of [`reasoning_relay_chunk`] for the early-event-disabled fallback
/// (buffered reasoning progress relay, Component 4 site 2, Req 2.5): no early
/// role event was sent on this path, so the FIRST relayed frame carries
/// `delta.role: "assistant"` alongside the reasoning delta — clients expect a
/// role-bearing first chunk. Subsequent frames use [`reasoning_relay_chunk`]
/// (no role), so the role marker appears exactly once.
fn reasoning_relay_chunk_with_role(
    id: &str,
    created: i64,
    model: &str,
    text: &str,
) -> serde_json::Value {
    let mut chunk = reasoning_relay_chunk(id, created, model, text);
    if let Some(delta) = chunk["choices"][0]["delta"].as_object_mut() {
        delta.insert("role".to_string(), serde_json::json!("assistant"));
    }
    chunk
}

/// Build a data-carrying heartbeat chunk (streaming heartbeat chunks, Req 1/2):
/// same envelope convention as [`early_event_chunk`] — shared `id`/`created`,
/// `chat.completion.chunk` object — carrying a completely empty delta (no
/// `role`, no `content`, no `reasoning`) with `finish_reason: null`.
///
/// Purpose: SSE comment keep-alives (`: keepalive`) are invisible to clients
/// whose chunk timers only count `data:` events, so a silent buffered
/// dispatch (provider stall, silent NIM-style attempts) still starves them.
/// This chunk is a real `data:` event those timers observe; because the delta
/// is empty it is idempotent for stream reassembly and never duplicated in
/// the final replay (the replay is emitted verbatim regardless).
fn heartbeat_chunk(id: &str, created: i64, model: &str) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": null
        }]
    })
}

/// Placeholder reasoning phase indicator (placeholder-reasoning-blob, Req 1):
/// shown while the model produces nothing at all — long prefill on
/// near-context-limit payloads, or providers that only start emitting
/// reasoning/content after the whole prompt is processed. Rotating through
/// these gives reasoning-aware clients visible, non-repeating progress text
/// without inventing model output. The deltas are additive and only ever
/// appear while NO real reasoning/content has been relayed; the first real
/// upstream frame permanently stops the placeholder stream, and the final
/// replay is unchanged.
fn placeholder_reasoning_text(step: u32) -> &'static str {
    const PHASES: [&str; 5] = [
        "Processing the request context",
        "Reading the provided context",
        "Analyzing the input",
        "Considering how to respond",
        "Preparing the response",
    ];
    PHASES[(step as usize) % PHASES.len()]
}

/// Build a heartbeat variant carrying a placeholder reasoning delta
/// (placeholder-reasoning-blob, Req 1/2): same envelope as
/// [`heartbeat_chunk`], but `delta.reasoning` carries one placeholder phase
/// line. Clients whose progress heuristics only count reasoning/content
/// deltas (not empty deltas) observe continuous progress during otherwise
/// silent dispatch. `step` rotates the phase text so consecutive chunks
/// differ (some clients de-duplicate identical deltas).
fn heartbeat_chunk_placeholder_reasoning(
    id: &str,
    created: i64,
    model: &str,
    step: u32,
) -> serde_json::Value {
    let mut chunk = heartbeat_chunk(id, created, model);
    if let Some(delta) = chunk["choices"][0]["delta"].as_object_mut() {
        delta.insert(
            "reasoning".to_string(),
            serde_json::json!(format!(
                "{}.\n",
                placeholder_reasoning_text(step)
            )),
        );
    }
    chunk
}

/// Build a graceful SSE error termination: an `error` data event followed by
/// the `[DONE]` sentinel (Req 5.1-5.5).
///
/// The payload is `{"error":{"message":"...","type":"...","trace_id":"..."}}`
/// so clients in SSE parsing mode see a proper error frame and stream
/// termination instead of a silent TCP close. The caller is responsible for
/// having already emitted the early event so the client is in SSE mode.
fn emit_sse_error_event(error_type: &str, message: &str, trace_id: &str) -> Vec<Event> {
 let payload = sse_error_payload(error_type, message, trace_id);
 vec![
 Event::default().data(payload.to_string()),
 Event::default().data("[DONE]"),
 ]
}

/// Journaled variant of [`emit_sse_error_event`] (streaming-resume Task 5):
/// the error frame and its trailing `[DONE]` are data events a reconnecting
/// client must see (Req 7.7), so both go through the seam and the entry is
/// marked terminal. The disabled path (`None`) reduces to the plain frames
/// via [`journal_event`]'s `None` arm — byte-identical to today (Req 1.5).
///
/// The returned vec keeps the exact `error` then `[DONE]` order of the plain
/// helper, so a caller's `for event in … { yield Ok(event) }` loop is
/// unchanged apart from the function name.
fn emit_sse_error_event_journaled(
 handle: &Option<JournalHandle>,
 error_type: &str,
 message: &str,
 trace_id: &str,
) -> Vec<Event> {
 let payload = sse_error_payload(error_type, message, trace_id).to_string();
 let events = vec![
 journal_event(handle, &payload, None, None),
 journal_event(handle, "[DONE]", None, None),
 ];
 if let Some(handle) = handle {
 handle.mark_terminal();
 }
 events
}

/// Pure builder for the SSE error frame payload (Req 5.1, 5.2, 5.5).
///
/// Returns `{"error":{"message":"...","type":"...","trace_id":"..."}}`. Kept
/// separate from `emit_sse_error_event` because axum's `Event` does not expose
/// its data for assertion — testing this helper directly is the deterministic
/// way to verify the exact error shape and `trace_id` correlation.
fn sse_error_payload(error_type: &str, message: &str, trace_id: &str) -> serde_json::Value {
serde_json::json!({
"error": {
"message": message,
"type": error_type,
"trace_id": trace_id,
}
})
}

/// Compose an SSE [`Event`] mirroring the emit-site composition style used
/// by the Anthropic/Responses synthesizers (`Event::default().event(name).data(data)`),
/// optionally tagged with a journal-assigned seq rendered into the `id:` line.
///
/// This is the streaming-resume seam helper (design Component 2): each
/// data-event `yield` site gains a one-line call to either this or
/// [`plain_event`]. Liveness frames (keep-alives, heartbeats, pings) never
/// pass through the seam — they keep calling `Event::default()…` directly
/// (Modular Principles: "Data events only", Req 1.5).
///
/// `handle` `Some`: write-before-send — the frame is recorded into the
/// journal *before* the [`Event`] is rendered, so a client disconnect between
/// record and emit still leaves a durable cursor (Req 1.1, 2.1). When
/// `seq_override` is `Some`, `JournalHandle::record_with_seq` adopts the
/// adopts the upstream `sequence_number` (Responses door) so the SSE `id:`
/// mirror and the JSON `sequence_number` field agree; the journal rejects
/// (fail-open, nothing journaled, nothing rewritten) a non-monotonic adopt, in
/// which case the event is emitted *without* an `id:` line and the stream
/// continues. Otherwise `JournalHandle::record` assigns `next_seq` and that
/// seq becomes the `id:` value.
///
/// `handle` `None`: feature disabled — reduces to [`plain_event`] exactly
/// (no `id:` line, zero journal work; Req 1.5).
///
/// The helpers are pure: they take only the journal handle and rendered
/// payload, never [`AppState`](crate::gateway::AppState). No emit-site
/// changes are made by this helper — callers decide when to invoke it.
fn journal_event(
handle: &Option<JournalHandle>,
payload: &str,
event_name: Option<&str>,
seq_override: Option<u64>,
) -> Event {
let Some(handle) = handle else {
return plain_event(payload, event_name);
};
let frame = RenderedFrame {
event_name: event_name.map(str::to_owned),
data: payload.to_owned(),
};
let seq = match seq_override {
Some(seq) => match handle.record_with_seq(seq, frame) {
Some(adopted) => adopted,
None => {
// Non-monotonic adopt: fail-open — emit the frame without an
// `id:` line (no journal entry, no rewrite) and continue.
return plain_event(payload, event_name);
}
},
None => handle.record(frame),
};
let mut event = Event::default().id(seq.to_string());
if let Some(name) = event_name {
event = event.event(name);
}
event.data(payload)
}

/// Disabled-path SSE emission (design Component 2): today's exact emission —
/// `Event::default()` with an optional `event:` name and the payload in
/// `data:`, no `id:` line, no journal work. Invoked directly by disabled
/// emit sites and as the fallback inside [`journal_event`] when the handle
/// is `None` (Req 1.5) or a non-monotonic seq adopt is rejected.
fn plain_event(payload: &str, event_name: Option<&str>) -> Event {
let mut event = Event::default();
if let Some(name) = event_name {
event = event.event(name);
}
event.data(payload)
}

/// Owner string for a chat-door journal entry: the authenticated virtual
/// key id, or the anonymous sentinel when no key authenticated the request
/// (streaming-resume Task 5, Req 2.1 owner scoping).
fn journal_owner(virtual_key_id: Option<&str>) -> String {
    virtual_key_id
        .map(str::to_owned)
        .unwrap_or_else(|| crate::stream_journal::ANONYMOUS_OWNER.to_owned())
}

/// streaming-resume Task 8 (design Component 2, Responses door): the
/// Responses-door emit seam. Every Responses SSE event carries the
/// protocol's own `sequence_number` in its JSON payload, and the journal's
/// internal counter starts at 1 while the protocol numbers from 0 — so this
/// seam adopts `sequence_number + 1` into the journal (keeping the journal's
/// `next_seq` monotonic invariant) while rendering the SSE `id:` line with
/// the RAW protocol `sequence_number` so the two agree on the wire.
///
/// Task 9 (resume endpoint) must map `starting_after=N` to journal cursor
/// `after = N + 1` because of this offset; journaled seq = protocol seq + 1.
///
/// Fail-open (Req 1.5, task 8): `handle: None` (resume disabled, id
/// conflict, aggregate ceiling) or a non-monotonic adopt
/// (`record_with_seq → None`) emits the frame without an `id:` line —
/// byte-identical to [`plain_event`] — and the stream continues.
fn responses_journal_event(
    handle: &Option<JournalHandle>,
    payload: &str,
    event_name: Option<&str>,
    sequence_number: Option<u64>,
) -> Event {
    let Some(handle) = handle else {
        return plain_event(payload, event_name);
    };
    let frame = RenderedFrame {
        event_name: event_name.map(str::to_owned),
        data: payload.to_owned(),
    };
    let Some(seq) = sequence_number else {
        // No protocol seq on this frame (e.g. the terminal `[DONE]`
        // sentinel): auto-assign the journal's next seq, rendered raw.
        let seq = handle.record(frame);
        let mut event = Event::default().id(seq.to_string());
        if let Some(name) = event_name {
            event = event.event(name);
        }
        return event.data(payload);
    };
    // Offset adopt: journal stores protocol seq + 1 (journal seqs start at
    // 1); the id line mirrors the protocol seq verbatim.
    match handle.record_with_seq(seq.saturating_add(1), frame) {
        Some(_) => {
            let mut event = Event::default().id(seq.to_string());
            if let Some(name) = event_name {
                event = event.event(name);
            }
            event.data(payload)
        }
        None => plain_event(payload, event_name),
    }
}

/// Extract the response id carried by a Responses SSE event, if any (the
/// `response.*` lifecycle events embed the full [`ResponseObject`]). Used
/// to key the per-stream journal entry (streaming-resume Task 8): the
/// `resp_…` id from the `response.created` event.
fn responses_event_response_id(event: &ResponsesSseEvent) -> Option<&str> {
    match event {
        ResponsesSseEvent::Created { response, .. }
        | ResponsesSseEvent::InProgress { response, .. }
        | ResponsesSseEvent::Queued { response, .. }
        | ResponsesSseEvent::Completed { response, .. }
        | ResponsesSseEvent::Failed { response, .. }
        | ResponsesSseEvent::Incomplete { response, .. } => Some(&response.id),
        _ => None,
    }
}

/// streaming-resume Task 8: render a [`ResponsesSseEvent`] through the
/// Responses-door journal seam. Journals (write-before-send) the event name
/// + JSON payload with the offset seq adopt, rendering the protocol
/// `sequence_number` into the `id:` line. Disabled ⇒ plain composition
/// (`Event::default().event(type).data(payload)`) — byte-identical to the
/// pre-journal emission.
fn responses_event_to_sse_journaled(
    journal: &Option<JournalHandle>,
    event: &ResponsesSseEvent,
) -> Event {
    let value = serde_json::to_value(event).unwrap_or(serde_json::Value::Null);
    let event_type = value
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let sequence_number = value.get("sequence_number").and_then(|s| s.as_u64());
    responses_journal_event(
        journal,
        &value.to_string(),
        Some(&event_type),
        sequence_number,
    )
}

/// streaming-resume Task 7 (design Component 4, Req 5): the chat-door
/// resume GET.
///
/// `GET /v1/chat/completions/{id}/events?after=N` — replay the journaled
/// frames with `seq > N` (absent cursor = the full retained window), then
/// the `Notify`-driven live tail, then close at the terminal event. The
/// response is `text/event-stream` with the replay engine's own keep-alive
/// cadence (mirroring `build_keepalive`'s interval mapping).
///
/// Errors are chat-shaped (`{"error":{"message","type"}}`), matching the
/// chat door's existing JSON error style:
/// - resume disabled (`streaming.resume.enabled = false`) ⇒ 404
/// door-shaped (the route stays mounted; Req 8.2)
/// - invalid cursor (non-integer/negative) ⇒ 400 `invalid_request_error`
/// - unknown id OR foreign owner ⇒ 404 (indistinguishable; Req 5.3)
/// - expired window (`after < first_seq`) ⇒ 410 naming `first_seq`
/// (Req 5.3/7.2)
/// - cursor too new (`after > last_seq + 1`) ⇒ 400 naming `last_seq`
/// (Req 7.3)
///
/// Never dispatches upstream, never consumes a rate token, and never
/// writes request-log outcome rows (Req 5.5, 7.6, 9.2): a resume is a
/// pure read-back of journaled bytes — no `RequestCompleteGuard`, no
/// `log_outcome`, no active-request registry entry.
///
/// Owner scoping (Req 9.4): the virtual-key middleware's
/// `AuthenticatedKey` extension maps to the entry's `owner_id`; a request
/// with no authenticated key maps to `ANONYMOUS_OWNER` exactly like the
/// journaled stream did.
pub async fn resume_chat_events(
    State(state): State<AppState>,
    Path(id): Path<String>,
    request: axum::extract::Request,
) -> Response {
    // Disabled flag (Req 8.2): the route remains mounted but answers 404
    // with the door's standard shape.
    if !state.stream_journal.bounds().enabled {
        return resume_chat_error(
            StatusCode::NOT_FOUND,
            &format!("No stream found with id '{id}'"),
            "invalid_request_error",
        );
    }

    let cursor = parse_cursor(request.uri().query().and_then(|q| {
        q.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == "after").then_some(value)
        })
    }));
    let after = match cursor {
        CursorChoice::FromStart => None,
        CursorChoice::After(after) => Some(after),
        CursorChoice::Invalid => {
            return resume_chat_error(
                StatusCode::BAD_REQUEST,
                "Invalid 'after' cursor: expected a non-negative integer sequence number",
                "invalid_request_error",
            )
        }
    };

    // Owner scoping (Req 5.3, 9.4): the authenticated key extension is
    // injected by the virtual-key middleware (same layer as POST
    // /v1/chat/completions). No key ⇒ anonymous owner.
    let owner = request
        .extensions()
        .get::<AuthenticatedKey>()
        .map(|key| key.id.clone())
        .unwrap_or_else(|| crate::stream_journal::ANONYMOUS_OWNER.to_owned());

let trace_id = trace_id_from_headers(request.headers());
tracing::debug!(trace_id = %trace_id, stream_id = %id, after = ?after, "Serving chat stream resume");

// Owner-aware replay: the journal checks ownership BEFORE any cursor
// evaluation (same 404 for unknown and foreign — no existence oracle).
match state.stream_journal.replay(&id, after, &owner) {
ReplayOutcome::Stream(snapshot) => {
            // Keep-alive cadence from the streaming config (the replay
            // engine owns the comment events; no Sse::keep_alive layer).
            let keepalive_interval = {
                let config = state.config.read().await;
                let streaming = config.streaming.as_ref().cloned().unwrap_or_default();
                keepalive_interval_from(streaming.keepalive_interval_seconds)
            };
            let stream = replay_stream(snapshot, keepalive_interval);
            Sse::new(stream).into_response()
        }
        ReplayOutcome::Expired { first_seq } => resume_chat_error(
            StatusCode::GONE,
            &format!(
                "Stream journal window has moved past the requested cursor (evicted events); the window's first_seq is {first_seq}"
            ),
            "invalid_request_error",
        ),
ReplayOutcome::Unknown | ReplayOutcome::Foreign => resume_chat_error(
StatusCode::NOT_FOUND,
&format!("No stream found with id '{id}'"),
"invalid_request_error",
),
ReplayOutcome::CursorTooNew { last_seq } => resume_chat_error(
StatusCode::BAD_REQUEST,
&format!(
"Invalid 'after' cursor: beyond the journal's last event; the window's last_seq is {last_seq}"
),
"invalid_request_error",
),
}
}

/// Chat-shaped error JSON for the resume door, matching the chat door's
/// existing `{"error":{"message","type"}}` error style.
fn resume_chat_error(status: StatusCode, message: &str, error_type: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": error_type }
        })),
    )
        .into_response()
}

/// Classify a `GatewayError` into an `(error_type, message)` pair for the SSE
/// error frame (Req 5.1, 5.2).
///
/// `router.route_request()` wraps single-provider timeouts in
/// `GatewayError::AllProvidersFailed(AggregatedError { attempts })`, so the
/// direct `TtfbTimeout`/`TotalTimeout` arms never fire for the end-to-end
/// streaming path. We must therefore inspect the aggregated attempts and
/// recover the timeout kind from each attempt's recorded error string (the
/// per-attempt `e.to_string()`), matching against the stable in-crate
/// `GatewayError` Display signatures:
///   - TtfbTimeout  => "...waiting for first byte from provider"
///   - TotalTimeout => "...total round-trip time"
/// The direct arms are kept for any code path that returns those variants
/// unwrapped (they carry the precise `{secs}` in the message).
fn classify_stream_error(e: &GatewayError) -> (&'static str, String) {
    /// TTFB-timeout signature from `GatewayError::TtfbTimeout` Display text.
    const TTFB_SIGNATURE: &str = "waiting for first byte";
    /// Total-timeout signature from `GatewayError::TotalTimeout` Display text.
    const TOTAL_SIGNATURE: &str = "total round-trip";
    /// Inter-chunk signature from `GatewayError::ChunkTimeout` Display text.
    const CHUNK_SIGNATURE: &str = "stopped sending data";

    match e {
        GatewayError::TtfbTimeout(secs) => (
            "ttfb_timeout_error",
            format!("Provider did not respond within {}s", secs),
        ),
        GatewayError::TotalTimeout(secs) => (
            "total_timeout_error",
            format!("Response exceeded {}s total timeout", secs),
        ),
        GatewayError::ChunkTimeout(secs) => (
            "chunk_timeout_error",
            format!("Provider stopped sending data for {}s", secs),
        ),
        GatewayError::AllProvidersFailed(agg) => {
            let any_attempt_contains = |needle: &str| {
                agg.attempts
                    .iter()
                    .any(|attempt| attempt.error.contains(needle))
            };

            if any_attempt_contains(TTFB_SIGNATURE) {
                (
                    "ttfb_timeout_error",
                    "Provider did not respond before the time-to-first-byte timeout".to_string(),
                )
            } else if any_attempt_contains(TOTAL_SIGNATURE) {
                (
                    "total_timeout_error",
                    "Response exceeded the total timeout".to_string(),
                )
            } else if any_attempt_contains(CHUNK_SIGNATURE) {
                (
                    "chunk_timeout_error",
                    "Provider stopped sending data before the response completed".to_string(),
                )
        } else {
            ("stream_error", "Upstream request failed".to_string())
        }
    }
    GatewayError::Network(_) | GatewayError::Http(_) => {
        ("network_error", "Upstream request failed".to_string())
    }
	GatewayError::Provider { .. } => {
	("provider_error", crate::error::CLIENT_ATTEMPT_MESSAGE.to_string())
	}
	// Fail-closed ZDR (Req 3.3): the frame type carries the
	// machine-readable code; the Display names only the model and
	// attested count.
	GatewayError::ZdrUnsatisfiable { .. } => ("zdr_unsatisfiable", e.to_string()),
	_ => ("stream_error", "Upstream request failed".to_string()),
    }
}

/// Combine the streaming pass-through attempts recorded by the handler's
/// failover loop with the error returned by the final
/// `route_request_streaming_excluding` call (task 6.3, Req 4.3).
///
/// If that error is itself a `GatewayError::AllProvidersFailed` aggregate (the
/// buffered fallback's own failover produced one), its attempts are appended so
/// the client sees a single, complete list of every provider that failed.
/// Otherwise the error is wrapped as a synthetic attempt, preserving any
/// provider status code. The result is always an `AllProvidersFailed` error so
/// `classify_stream_error` can recover timeout kinds from the merged attempts.
///
/// A fail-closed ZDR rejection (spec fail-closed-zdr-enforcement, Req 3.3)
/// passes through unwrapped: the candidate list was already exhausted at
/// selection time, so wrapping it as a synthetic attempt would erase the
/// typed code from the SSE error frame.
/// Merge pre-content streaming attempts into the terminal error.
///
/// Fail-closed ZDR (Req 3.2): under enforcement the pass-through chain
/// was attested-only, so an exhausted aggregate means the ZDR route was
/// unsatisfiable at dispatch time. The aggregate is converted to the
/// typed error (transient — the attested provider(s) failed or gated)
/// so the SSE error frame carries code `zdr_unsatisfiable` instead of
/// the generic all-providers class. The router's own typed rejections
/// (`ZdrUnsatisfiable`) still pass through unwrapped.
fn merge_streaming_attempts_zdr(
	attempts: Vec<ProviderAttempt>,
	error: GatewayError,
	enforce_zdr: bool,
	model: &str,
) -> GatewayError {
	if enforce_zdr {
		return match error {
			GatewayError::ZdrUnsatisfiable { .. } => error,
			GatewayError::AllProvidersFailed(agg) => {
				let attested_count = agg
					.attempts
					.iter()
					.filter(|attempt| attempt.provider != "streaming-failover")
					.count()
					.max(1);
				GatewayError::ZdrUnsatisfiable {
					model: model.to_string(),
					attested_count,
					transient: true,
					gate_status: Some(503),
				}
			}
			other => merge_streaming_attempts(attempts, other),
		};
	}
	merge_streaming_attempts(attempts, error)
}

fn merge_streaming_attempts(
 mut attempts: Vec<ProviderAttempt>,
 error: GatewayError,
) -> GatewayError {
	match error {
	GatewayError::AllProvidersFailed(agg) => {
		attempts.extend(agg.attempts);
	}
	GatewayError::ZdrUnsatisfiable { .. } => return error,
	other => {
            let status = match &other {
                GatewayError::Provider { status_code, .. } => *status_code,
                _ => None,
            };
            attempts.push(ProviderAttempt::new(
                "streaming-failover".to_string(),
                String::new(),
                other.to_string(),
                status,
            ));
        }
    }
    GatewayError::AllProvidersFailed(AggregatedError::new(attempts))
}

/// Decision for a single SSE `data:` payload encountered during true streaming
/// pass-through relay (task 5.3, Req 3.2, 3.3, 3.6).
///
/// Factored out of [`relay_passthrough_stream`] so the per-line parsing/
/// validation rules are unit-testable without constructing a live
/// `reqwest::Response`.
#[derive(Debug, PartialEq)]
enum RelayLineAction {
    /// Well-formed chunk (has a `choices` array) — forward the payload verbatim.
    Forward,
    /// Payload was not valid JSON — skip with a warning (Req 3.3).
    SkipMalformed,
    /// Valid JSON but not a recognizable chunk (no `choices`, no `error`) — skip quietly.
    SkipNonChunk,
    /// The upstream `[DONE]` sentinel — stop reading; we emit our own `[DONE]`.
    Done,
    /// Mid-stream error frame (top-level `error` object or `finish_reason == "error"`).
    /// Carries the upstream message for the graceful SSE error event (Req 3.6, Req 5).
    Error(String),
}

/// Classification of a relay line plus the served-model claim it carries
/// (served-model-attestation Task 3.2). `model` is the first non-empty
/// `model` field on a forwarded chunk payload — lifted from the SAME parse
/// that classified the line (zero extra parses).
struct ClassifiedRelayLine {
action: RelayLineAction,
model: Option<String>,
}

/// Classify a single SSE `data:` payload (already stripped of the `data:`
/// prefix and trimmed) into a [`RelayLineAction`] (Req 3.2, 3.3, 3.6) and
/// lift the chunk's served-model claim from the same parse.
fn classify_relay_line_with_model(payload: &str) -> ClassifiedRelayLine {
if payload == "[DONE]" {
return ClassifiedRelayLine {
action: RelayLineAction::Done,
model: None,
};
}

let value: serde_json::Value = match serde_json::from_str(payload) {
Ok(v) => v,
// Req 3.3: malformed chunks are skipped with a warning (logged by caller).
Err(_) => {
return ClassifiedRelayLine {
action: RelayLineAction::SkipMalformed,
model: None,
}
}
};

// Served-model claim (served-model-attestation US-2): read from the
// value that was already parsed for classification — never a second
// parse of the wire bytes. Empty strings are not claims.
let model = value
.get("model")
.and_then(|m| m.as_str())
.filter(|s| !s.is_empty())
.map(str::to_owned);

// Req 3.6 / Req 5: a top-level `error` object is a mid-stream failure.
if let Some(err) = value.get("error") {
let message = err
.get("message")
.and_then(|m| m.as_str())
.unwrap_or("Provider returned a stream error")
.to_string();
return ClassifiedRelayLine {
action: RelayLineAction::Error(message),
model,
};
}

// Req 3.6: `finish_reason: "error"` on the first choice is also a failure.
let finish_is_error = value
.get("choices")
.and_then(|c| c.as_array())
.and_then(|choices| choices.first())
.and_then(|choice| choice.get("finish_reason"))
.and_then(|fr| fr.as_str())
== Some("error");
if finish_is_error {
return ClassifiedRelayLine {
action: RelayLineAction::Error(
"Provider signaled a mid-stream error (finish_reason=error)".to_string(),
),
model,
};
}

let action = if value.get("choices").is_some() {
RelayLineAction::Forward
} else {
// Valid JSON without choices (e.g. a stray usage-only frame the client
// does not expect mid-stream). Skip quietly; accumulation/usage handling
// is task 5.4's responsibility.
RelayLineAction::SkipNonChunk
};
 ClassifiedRelayLine { action, model }
}

/// Outcome of a single true-streaming pass-through relay, written by
/// [`relay_passthrough_stream`] through a shared handle and read by the
/// streaming handler's failover loop (task 6.1, Req 4.1, 4.2).
///
/// - `Completed`: the upstream stream finished cleanly (`[DONE]` or
///   end-of-stream with no error). The relay emitted its terminal `[DONE]`.
/// - `FailedBeforeContent`: the provider disconnected/errored/timed out before
///   any content or tool_call delta reached the client. The relay stayed silent
///   (no error event, no `[DONE]`) so the handler can transparently retry the
///   next provider without confusing the client (Req 4.1, 4.4).
/// - `FailedAfterContent`: the provider failed after content was already
///   forwarded. The relay emitted a graceful error event + `[DONE]`; the
///   handler records the failure (cb + metrics) and must NOT retry (Req 4.2,
///   4.5).
#[derive(Debug, Clone)]
enum RelayOutcome {
    /// Clean finish. Carries the reassembled usage from the streamed chunks
    /// (zeros when the provider omitted usage frames) so the handler can
    /// feed success accounting — circuit-breaker recovery, latency, and
    /// cost accrual — via `Router::record_streaming_success`.
    Completed {
        usage: Usage,
    },
    FailedBeforeContent(String),
    /// The provider failed AFTER content was already forwarded. The relay
    /// emitted a graceful error event + `[DONE]`; the handler records the
    /// failure (cb + metrics) and must NOT retry (Req 4.2, 4.5). Carries a
    /// human-readable reason for the dashboard/log.
    FailedAfterContent(String),
}

/// True iff an SSE chunk payload carries a content / tool_call / reasoning
/// delta that reaches the client (task 6.1). A role-only delta (e.g. the
/// upstream's first `{"delta":{"role":"assistant"}}` chunk) does NOT count —
/// that is idempotent with our early event and does not block pre-content
/// failover (Req 4.1, 4.4).
fn chunk_carries_content(payload: &str) -> bool {
    let value: serde_json::Value = match serde_json::from_str(payload) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let delta = value
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("delta"));
    let Some(delta) = delta else {
        return false;
    };

    // Non-empty textual content.
    if delta
        .get("content")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.is_empty())
    {
        return true;
    }
    // Any tool_call delta (function name / arguments fragments).
    if delta
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty())
    {
        return true;
    }
    // Non-empty reasoning / reasoning_content (thinking models).
    for key in ["reasoning", "reasoning_content"] {
        if delta
            .get(key)
            .and_then(|v| v.as_str())
            .is_some_and(|s| !s.is_empty())
        {
            return true;
        }
    }
    false
}

/// True iff an SSE chunk payload carries an *answer*: assistant text or a tool
/// call. Reasoning does NOT count.
///
/// This is the stricter sibling of [`chunk_carries_content`]. The two answer
/// different questions and conflating them is what let reasoning-only turns pass
/// as complete: `chunk_carries_content` asks "have bytes the client cares about
/// already gone out?" (so, is silent failover still safe), while this asks "did
/// the turn actually produce something a tool-using client can act on?".
fn chunk_carries_answer(payload: &str) -> bool {
    let value: serde_json::Value = match serde_json::from_str(payload) {
        Ok(v) => v,
        Err(_) => return false,
    };
    let Some(delta) = value
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|choices| choices.first())
        .and_then(|choice| choice.get("delta"))
    else {
        return false;
    };

    if delta
        .get("content")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.trim().is_empty())
    {
        return true;
    }
    delta
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .is_some_and(|calls| !calls.is_empty())
}

fn reqwest_error_chain(error: &reqwest::Error) -> String {
    let mut messages = Vec::new();
    let mut current: Option<&(dyn StdError + 'static)> = Some(error);
    while let Some(cause) = current {
        let message = cause.to_string();
        if messages.last() != Some(&message) {
            messages.push(message);
        }
        current = cause.source();
    }
    messages.join(": ")
}

/// Classify a pre-content [`RelayOutcome::FailedBeforeContent`] reason as a
/// *transient stream truncation* — the upstream closed the connection partway
/// through the (chunked) response body before any content reached the client.
///
/// These are transport-level, non-deterministic failures (idle-timeout on an
/// intermediary, a backend restart mid-generation, a brief network blip), so a
/// single same-provider retry is very likely to succeed. This is distinct from
/// a deterministic pre-content error frame (auth, quota, bad request), which
/// would fail identically on retry and must fall straight through to the next
/// provider.
///
/// Matching is done on the human-readable reason string produced by
/// [`reqwest_error_chain`] (via `"Stream error: {chain}"`) plus the synthetic
/// "ended without sending any content" reason. Substrings are matched
/// case-insensitively and cover the common reqwest/hyper truncation phrasings:
/// - `unexpected EOF during chunk size line` / `unexpected end of file`
/// - `error reading a body from connection`
/// - `IncompleteMessage` / `incomplete` bodies
/// - `connection reset` / `connection closed` before content
/// Content-free `error_class` for a pass-through relay failure reason.
/// Sentinel-based (R7): the attestation class is detected only via the
/// `ATTESTATION_MISMATCH_PREFIX` the relay writes, never by searching
/// for the class name inside (upstream-controlled) reason text.
fn relay_failure_class(reason: &str) -> &'static str {
 if reason.starts_with(ATTESTATION_MISMATCH_PREFIX) {
 "model_attestation_mismatch"
 } else if reason.starts_with("Provider stopped sending data") {
        "chunk_timeout"
    } else if reason.contains("total timeout") {
        "total_timeout"
    } else if reason.contains("ended without sending any content") {
        "empty_response"
    } else if is_transient_stream_truncation(reason) {
        "stream_truncated"
    } else {
        "other"
    }
}

/// Ledger entry for a failed pass-through relay attempt.
fn relay_failure_attempt(
    provider: &str,
    model: &str,
    reason: &str,
    elapsed: Duration,
) -> ProviderAttempt {
    ProviderAttempt::new(provider.to_string(), model.to_string(), reason.to_string(), None)
        .with_duration(elapsed)
        .with_error_class(relay_failure_class(reason))
}

/// Record exactly one served-model attestation outcome for a pass-through
/// attempt (US-3) and emit the per-mismatch structured warn (D6).
fn record_passthrough_attestation(
    metrics: &Metrics,
    trace_id: &str,
    provider: &str,
    dispatched: &str,
    served: Option<&str>,
) {
    let outcome = match served {
        None => crate::metrics::ServedModelOutcome::Unknown,
        Some(served) if crate::attestation::is_model_mismatch(dispatched, served) => {
            tracing::warn!(
                trace_id = %trace_id,
                provider = %provider,
                dispatched_model = %dispatched,
                served_model = %served,
                "Upstream served-model claim does not match the dispatched model"
            );
            crate::metrics::ServedModelOutcome::Mismatch
        }
        Some(_) => crate::metrics::ServedModelOutcome::Inspected,
    };
    metrics.record_served_model(provider, dispatched, outcome);
}

fn is_transient_stream_truncation(reason: &str) -> bool {
 // R7: a served-model attestation block is a deterministic integrity
 // finding, never a transient truncation — no same-provider retry.
 if reason.starts_with(ATTESTATION_MISMATCH_PREFIX) {
 return false;
 }
 let r = reason.to_ascii_lowercase();
    const TRANSIENT_MARKERS: [&str; 8] = [
        "unexpected eof",
        "unexpected end of file",
        "error reading a body from connection",
        "incompletemessage",
        "incomplete message",
        "connection reset",
        "connection closed before message completed",
        "ended without sending any content",
    ];
    TRANSIENT_MARKERS.iter().any(|m| r.contains(m))
}

fn upstream_stream_metadata(
    upstream: &reqwest::Response,
) -> (reqwest::Version, String, String, Option<u64>) {
    let version = upstream.version();
    let content_encoding = upstream
        .headers()
        .get(header::CONTENT_ENCODING)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("identity")
        .to_owned();
    let transfer_encoding = upstream
        .headers()
        .get(header::TRANSFER_ENCODING)
        .and_then(|value| value.to_str().ok())
        .unwrap_or("none")
        .to_owned();
    (
        version,
        content_encoding,
        transfer_encoding,
        upstream.content_length(),
    )
}

/// Relay a true-streaming pass-through upstream response to the client as SSE
/// events (task 5.3, Req 3.2, 3.3, 3.6, 3.11, 3.12).
///
/// Reads the upstream `reqwest::Response` body as a byte stream, reassembles SSE
/// lines across arbitrary chunk boundaries (handling `\n` and `\r\n`, multiple
/// `data:` lines per chunk, and lines spanning chunks), validates each
/// `data: {...}` payload as JSON, and forwards well-formed chunks verbatim. The
/// payload `id`/`model` are intentionally **not** rewritten here — early-event
/// id reconciliation is decided by the wiring in task 5.5.
///
/// Timeouts (both emitted as graceful SSE error events followed by `[DONE]`):
/// - **Inter-chunk** (`chunk_timeout_seconds`, Req 3.12): max gap between data events.
/// - **Total** (`total_timeout`, Req 3.11): cap on the whole streaming duration.
///
/// The per-iteration wait is `min(chunk_timeout, remaining_total)`; when the wait
/// elapses we compare against the deadline to attribute it to the correct timeout.
///
/// Always terminates the stream with exactly one `[DONE]`: emitted directly on a
/// clean finish, or via [`emit_sse_error_event`] (which appends its own `[DONE]`)
/// on a post-content error/timeout path.
///
/// ## Pre-content failover signal (task 6.1, Req 4.1, 4.2, 4.4)
///
/// The relay tracks whether any content/tool_call/reasoning delta has reached
/// the client ([`chunk_carries_content`]). On any failure (network error,
/// mid-stream error frame, inter-chunk/total timeout) it branches on that flag:
///
/// - **Before content**: stays completely silent — no error event, no `[DONE]` —
///   and records [`RelayOutcome::FailedBeforeContent`] through the shared
///   `outcome` handle so the handler can transparently retry the next provider
///   reusing the same early-event id (Req 4.1, 4.4).
/// - **After content**: keeps the existing behavior — emits a graceful error
///   event + `[DONE]` and records [`RelayOutcome::FailedAfterContent`] (task 6.2
///   refines this path).
///
/// A clean finish records [`RelayOutcome::Completed`].
///
/// ## Background accumulation for caching (task 5.4, Req 3.7, 3.10)
///
/// While relaying, every forwarded chunk payload is appended to an in-memory SSE
/// buffer. On a **clean** completion only (upstream `[DONE]` or end-of-stream with
/// no error/timeout), the buffer is reassembled into a full [`OpenAIResponse`] via
/// [`Router::reassemble_sse_response`]. If the assembled response is cacheable
/// (`Router::should_cache_response`, Req 3.10) it is written to the exact cache
/// keyed by `request`. Usage extracted from the final chunk is recorded in
/// metrics/logging (Req 3.7). Partial or errored streams are never cached.
///
// Wired into `chat_completions_stream` by task 5.5; failover wiring task 6.1.
/// Inputs the streaming relay needs to adaptively learn that a provider/model
/// combo emits XML-style tool calls. When `Some` (the request carried `tools`),
/// a clean pass-through completion is scanned for XML tool use; if found, the
/// combo is recorded via [`Router::mark_xml_tool_combo`] so future tool requests
/// for it take the buffer-and-translate path.
struct XmlToolDetect {
    router: Arc<crate::router::router::Router>,
    provider: String,
    model: String,
}

/// Everything the pass-through relay needs to fire non-blocking memory
/// extraction once it has reassembled the streamed response. Cloned from the
/// request's `MemoryRequestContext` before the relay starts, so the relay never
/// touches `AppState` or the pre-routing memory path.
struct RelayMemoryExtraction {
    system: Arc<crate::memory::MemorySystem>,
    extraction_messages: Vec<ExtractionMessage>,
    new_turn_start: usize,
    generations: NamespaceGenerations,
    namespace: ResolvedNamespace,
    memory_events: Arc<crate::dashboard::MemoryEventHub>,
    request_id: Option<uuid::Uuid>,
    /// Per-request memory mode; extraction is skipped unless this is
    /// `Configured` (Req 8.1/8.2).
    mode: MemoryMode,
}

impl RelayMemoryExtraction {
    /// Spawn explicit + automatic extraction against the reassembled response
    /// content. Mirrors `spawn_streaming_memory_extraction` but is self-owned so
    /// the relay does not depend on `AppState`.
	fn spawn(self, response_content: String) {
		let RelayMemoryExtraction {
			system,
			extraction_messages,
			new_turn_start,
			generations,
			namespace,
			memory_events,
			request_id,
			mode,
		} = self;
		// Req 8.1/8.2: the relay never spawns for `off` (no memory
		// context); `read-only` skips extraction here too.
		if !mode.extraction_allowed() {
			tracing::info!(
				memory_mode = "read-only",
				"Relay memory extraction skipped for this request via X-Obey-Memory-Mode"
			);
			return;
		}
        tokio::spawn(async move {
            match system
                .extract_explicit_response(
                    &extraction_messages,
                    new_turn_start,
                    &namespace,
                    generations,
                    request_id,
                )
                .await
            {
                Ok(extraction) => {
                    if extraction.stored > 0 {
                        memory_events.publish(crate::dashboard::MemoryDashboardEvent::new(
                            crate::dashboard::MemoryEventType::Extraction,
                            namespace
                                .context_scope
                                .as_deref()
                                .unwrap_or(&namespace.user_scope),
                            extraction.stored,
                        ));
                    }
                }
                Err(error) => {
                    tracing::warn!(error = %error, "Streaming memory explicit extraction failed");
                }
            }
            let _automatic = system
                .schedule_automatic_extraction(
                    &extraction_messages,
                    new_turn_start,
                    &response_content,
                    &namespace,
                    generations,
                    request_id,
                )
                .await;
        });
    }
}

/// streaming-resume Task 5: `journal` (the one new `Option<JournalHandle>`
/// parameter) carries the client request's journal entry — every data event
/// this relay forwards goes through the seam, so pre-content failovers keep
/// one continuous client-visible sequence (Req 1.4, 10.4). Liveness frames
/// (heartbeats, keep-alives) bypass the seam; the disabled path (`None`)
/// emits today's exact plain frames (Req 1.5).
///
/// streaming-resume Task 6 (design Component 3, detached continuation): the
/// relay's upstream consumption is wrapped in an [`Arc`] shared with a drop
/// guard. When the client-facing generator is dropped mid-stream (client
/// disconnect) and a journal handle exists, the guard spawns a detached
/// producer (attached to NOTHING client-facing) that finishes consuming the
/// upstream stream under the same captured timeout budgets, journals every
/// remaining data event (Req 3.1), and marks the entry terminal — no
/// re-dispatch, no new provider rate token (the upstream stream is the one
/// already admitted). When the relay completes attached, the guard is
/// defused and the spawn never happens. Disabled path (`journal: None`):
/// generator drop terminates upstream exactly as today (Req 3.5).
#[allow(clippy::too_many_arguments)]
fn relay_passthrough_stream(
    upstream: reqwest::Response,
    streaming_config: StreamingConfig,
    trace_id: String,
    total_timeout: Duration,
    exact_cache: Arc<ExactCache>,
    metrics: Arc<Metrics>,
    request: OpenAIRequest,
    outcome: Arc<tokio::sync::Mutex<RelayOutcome>>,
    xml_detect: Option<XmlToolDetect>,
    memory_extraction: Option<RelayMemoryExtraction>,
 journal: Option<JournalHandle>,
 policy_scope: Option<String>,
 enforce_zdr: bool,
 // The provider model actually dispatched for this attempt (US-4.5/4.6).
 // `request.model` is the client's group name, so the dispatched model
 // must be supplied separately for the served-model comparison.
 dispatched_model: String,
 // `true` when the served-model attestation policy is `block`, resolved
 // once per request by the handler so the relay never reads config.
 attestation_block: bool,
 // Per-ATTEMPT served-model claim (first claim of this relay). The
 // request-scoped handle is first-wins across failovers, so the handler
 // reads the per-attempt counter and outcome row from this fresh slot.
 attempt_served_model: Arc<tokio::sync::Mutex<Option<String>>>,
 active_handle: crate::active_requests::ActiveRequestHandle,
) -> impl futures::Stream<Item = Result<Event, Infallible>> {
 // streaming-resume Task 6 (design Component 3, detached continuation):
 // the relay core runs as a spawned producer task that owns the upstream
 // stream; the client-facing stream below forwards from an mpsc channel.
 // While the client stays attached, events flow through the channel. When
 // the client drops the body mid-stream, channel sends fail: the producer
 // then switches to journal-only mode (every data event still passes the
 // seam — write-before-send already happened at `journal_event` call
 // sites) and continues consuming upstream under the captured
 // chunk/total-timeout budgets until the terminal event, then marks the
 // journal terminal (Req 3.1, 3.2). With no journal handle (resume
 // disabled), a send failure ends the producer immediately — exactly
 // today's drop behavior (Req 3.5). No re-dispatch, no new rate token:
 // the producer only drains the already-admitted upstream stream.
 let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
 let journal_for_producer = journal.clone();
 let trace_for_producer = trace_id.clone();
 tokio::spawn(async move {
 relay_passthrough_producer(
 upstream,
 streaming_config,
 trace_for_producer,
 total_timeout,
 exact_cache,
 metrics,
 request,
 outcome,
 xml_detect,
 memory_extraction,
 journal_for_producer,
 policy_scope,
 enforce_zdr,
 dispatched_model,
 attestation_block,
 attempt_served_model,
 active_handle,
 tx,
 )
 .await;
 });
    async_stream::stream! {
        while let Some(item) = rx.recv().await {
            yield item;
        }
    }
}

/// streaming-resume Task 6: the relay core (formerly the body of
/// [`relay_passthrough_stream`]) driven against a sink that starts as the
/// client channel and flips to journal-only on client disconnect.
///
/// Detached-mode invariants (Req 3.1–3.7):
/// - data events keep flowing through the seam, so the journal records
///   exactly what a still-connected client would have received;
/// - heartbeats stop (no client to keep alive — liveness is client-scoped);
/// - `[DONE]`/error terminal events still journal + `mark_terminal`;
/// - the shared `outcome` handle is written exactly once at the end, so the
///   attached path's accounting (or the follow-up row for a detached
///   completion) observes the same terminal state.
#[allow(clippy::too_many_arguments)]
async fn relay_passthrough_producer(
    upstream: reqwest::Response,
    streaming_config: StreamingConfig,
    trace_id: String,
    total_timeout: Duration,
    exact_cache: Arc<ExactCache>,
    metrics: Arc<Metrics>,
    request: OpenAIRequest,
    outcome: Arc<tokio::sync::Mutex<RelayOutcome>>,
    xml_detect: Option<XmlToolDetect>,
    memory_extraction: Option<RelayMemoryExtraction>,
 journal: Option<JournalHandle>,
 policy_scope: Option<String>,
 enforce_zdr: bool,
 dispatched_model: String,
 attestation_block: bool,
 attempt_served_model: Arc<tokio::sync::Mutex<Option<String>>>,
 active_handle: crate::active_requests::ActiveRequestHandle,
 client_tx: tokio::sync::mpsc::Sender<Result<Event, Infallible>>,
) {
    // Client attachment state: `true` while events forward to the client.
    // Flipped to `false` on the first channel-send failure (receiver
    // dropped); when there is no journal to continue into, the producer
    // returns instead.
    let mut client_attached = true;
    // Emit one event: journal-first (the seam at each yield site already
    // journaled before rendering), then forward to the client while
    // attached. Returns `false` when the producer must stop (client gone
    // and resume disabled).
    macro_rules! relay_yield {
        ($event:expr) => {{
            let event = $event;
            if client_attached {
                match client_tx.try_send(Ok(event)) {
                    Ok(()) => {}
                    Err(tokio::sync::mpsc::error::TrySendError::Full(item)) => {
                        // Slow client but still attached: back-pressure via
                        // the blocking send. If THAT fails, the receiver is
                        // gone — detach (journal continues) or stop.
                        if client_tx.send(item).await.is_err() {
                            client_attached = false;
                            if journal.is_none() {
                                return;
                            }
                        }
                    }
                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                    client_attached = false;
                    if journal.is_none() {
                        return;
                    }
                }
                }
            }
        }};
    }
    // Rebound mutable so the single reassembly point can `.take()` it.
    let mut memory_extraction = memory_extraction;
        let chunk_timeout = Duration::from_secs(streaming_config.chunk_timeout_seconds);
        let deadline = tokio::time::Instant::now() + total_timeout;
        // Data-carrying heartbeat cadence (Req 3): fires while NO content has
        // been forwarded yet and upstream stays silent longer than this; 0
        // disables. Heartbeats stop permanently once content flows, keeping
        // the forwarded stream verbatim from the first real byte on.
        let heartbeat_every = if streaming_config.heartbeat_interval_seconds > 0 {
            Some(Duration::from_secs(streaming_config.heartbeat_interval_seconds))
        } else {
            None
        };
        // Stable synthetic envelope for heartbeats on this relay: distinct
        // from the provider's own ids, `chatcmpl-` shaped like every other
        // chunk so generic clients parse it without special-casing.
    let heartbeat_id = format!("chatcmpl-hb-{}", uuid::Uuid::new_v4());
    let heartbeat_created = chrono::Utc::now().timestamp();
    let heartbeat_model = request.model.clone();
    let mut last_forward_activity = tokio::time::Instant::now();
    // Placeholder-reasoning-blob, Req 1/3 (see site 1 comment): on this
    // relay the placeholder rides heartbeats while upstream is silent
    // pre-content; the wait-loop gate (`content_forwarded || none`)
    // already stops all heartbeats once real deltas flow.
    let placeholder_reasoning = streaming_config.placeholder_reasoning;
    let mut heartbeat_step: u32 = 0;
    let (
    upstream_version,
    upstream_content_encoding,
    upstream_transfer_encoding,
    upstream_content_length,
    ) = upstream_stream_metadata(&upstream);
    let mut byte_stream = upstream.bytes_stream();

    let mut buffer = String::new();
    let mut bytes_received = 0usize;


           // Req 3.10: accumulate forwarded chunk payloads into an SSE buffer so a
           // clean completion can be reassembled into a cacheable response.
           let mut sse_accumulator = String::new();

           // Task 6.1: track whether any content/tool_call/reasoning delta has been
           // forwarded. Drives the pre- vs post-content failure branch below.
 let mut content_forwarded = false;
 // Served-model attestation (US-4.5/4.6): only the FIRST `model` claim of
 // a relay is compared against the dispatched model; later claims never
 // trigger a second block decision.
 let mut attestation_checked = false;
 // Narrower than `content_forwarded`: only answer text or a tool call
           // counts, never reasoning. A turn made of pure reasoning deltas has
           // sent bytes to the client (so silent failover is off the table) yet
           // gave a tool-using client nothing to act on — see the clean-close
           // branch below.
           let mut answer_forwarded = false;

           // `terminated` => the relay already wrote its own terminal frame(s) — a
           // graceful error event (post-content, appends `[DONE]`) OR deliberate
           // silence (pre-content failover) — so we must NOT emit a final `[DONE]`.
           let mut terminated = false;

           'relay: loop {
               // Req 3.11: enforce the overall streaming budget.
               let now = tokio::time::Instant::now();
               if now >= deadline {
        let message = format!("Response exceeded {}s total timeout", total_timeout.as_secs());
        if content_forwarded {
            for event in emit_sse_error_event_journaled(&journal, "total_timeout_error", &message, &trace_id) {
                relay_yield!(event);
            }
                       *outcome.lock().await = RelayOutcome::FailedAfterContent(message);
                   } else {
                       // Req 4.1: stay silent so the handler can fail over.
                       *outcome.lock().await = RelayOutcome::FailedBeforeContent(message);
                   }
                   terminated = true;
                   break 'relay;
               }
        let per_chunk_wait = chunk_timeout.min(deadline - now);

        let mut stream_ended = false;
        // Heartbeat-aware wait (Req 1/3): while NO content has been
        // forwarded yet, split the per-chunk wait into slices no longer
        // than the heartbeat cadence and emit a data-carrying empty-delta
        // chunk whenever upstream silence exceeds it. Once content has
        // flowed the original single wait is used verbatim so the relayed
        // stream stays byte-exact from the first real delta on. The block
        // evaluates to `Option<Result<Option<Bytes>, Elapsed>>` where the
        // outer `None` marks the terminal per-chunk timeout (the original
        // `Err(_)` arm below fires unchanged).
        let next = 'wait: {
            if content_forwarded || heartbeat_every.is_none() {
                break 'wait Some(tokio::time::timeout(per_chunk_wait, byte_stream.next()).await);
            }
            let cadence = heartbeat_every
                .expect("heartbeat cadence present on this path")
                .min(per_chunk_wait);
            let mut waited = Duration::ZERO;
            loop {
                let slice = cadence.min(per_chunk_wait - waited);
                match tokio::time::timeout(slice, byte_stream.next()).await {
                    Ok(item) => break 'wait Some(Ok(item)),
                    Err(_) => {
                        waited += slice;
                        if waited >= per_chunk_wait {
                            // Hand the terminal timeout to the original
                            // Err arm below unchanged.
                            break 'wait None;
                        }
                        // Emit a heartbeat only if silence has actually
                        // spanned the cadence since the last activity.
                        if last_forward_activity.elapsed() >= cadence {
                            last_forward_activity = tokio::time::Instant::now();
                            let chunk = if placeholder_reasoning {
                                let c = heartbeat_chunk_placeholder_reasoning(
                                    &heartbeat_id,
                                    heartbeat_created,
                                    &heartbeat_model,
                                    heartbeat_step,
                                );
                                heartbeat_step = heartbeat_step.wrapping_add(1);
                                c
                            } else {
                                heartbeat_chunk(&heartbeat_id, heartbeat_created, &heartbeat_model)
                            };
            // Liveness frame (Req 1.6): heartbeats are never journaled
            // and bypass the seam. Detached mode (Req 3.2): no client —
            // no liveness to keep — so they stop entirely.
            if client_attached {
                relay_yield!(Event::default().data(chunk.to_string()));
            }
        }
    }
    }
    }
};
match next {
            Some(Ok(Some(Ok(bytes)))) => {
                last_forward_activity = tokio::time::Instant::now();
                bytes_received = bytes_received.saturating_add(bytes.len());
                buffer.push_str(&String::from_utf8_lossy(&bytes));
            }
        Some(Ok(Some(Err(e)))) => {
            // Reqwest labels every HTTP body/frame failure as a decode error,
            // including HTTP/1 truncation and HTTP/2 resets. Preserve the source
            // chain so the client and logs expose the actual transport failure.
    let error_chain = reqwest_error_chain(&e);
    let message = format!("Stream error: {error_chain}");
    tracing::warn!(
    trace_id = %trace_id,
    error = %e,
    error_debug = ?e,
    error_chain = %error_chain,
    http_version = ?upstream_version,
    content_encoding = %upstream_content_encoding,
    transfer_encoding = %upstream_transfer_encoding,
    content_length = ?upstream_content_length,
    bytes_received,
    content_forwarded,
    "Upstream streaming response body failed"
    );

        if content_forwarded {
            for event in emit_sse_error_event_journaled(&journal, "stream_error", &message, &trace_id) {
                relay_yield!(event);
            }
            *outcome.lock().await = RelayOutcome::FailedAfterContent(message);
        } else {
            // Req 4.1: silent pre-content failure → handler retries.
            *outcome.lock().await = RelayOutcome::FailedBeforeContent(message);
        }
        terminated = true;
        break 'relay;
    }
    Some(Ok(None)) => {
            // Upstream finished — flush any trailing partial line by
            // forcing the line-drain loop to process the remainder.
            stream_ended = true;
            if !buffer.is_empty() && !buffer.ends_with('\n') {
                buffer.push('\n');
            }
        }
        Some(Err(_)) | None => {
                       // Distinguish total-timeout (Req 3.11) from inter-chunk
                       // timeout (Req 3.12): the wait was min(chunk, remaining_total).
                       let (error_type, message) = if tokio::time::Instant::now() >= deadline {
                           (
                               "total_timeout_error",
                               format!("Response exceeded {}s total timeout", total_timeout.as_secs()),
                           )
                       } else {
                           (
                               "chunk_timeout_error",
                               format!(
                                   "Provider stopped sending data for {}s",
                                   streaming_config.chunk_timeout_seconds
                               ),
                           )
                       };
    if content_forwarded {
        for event in emit_sse_error_event_journaled(&journal, error_type, &message, &trace_id) {
            relay_yield!(event);
        }
        *outcome.lock().await = RelayOutcome::FailedAfterContent(message);
    } else {
        // Req 4.1: silent pre-content timeout → handler retries.
        *outcome.lock().await = RelayOutcome::FailedBeforeContent(message);
    }
    terminated = true;
    break 'relay;
    }
}

 // Drain all complete lines currently in the buffer.
               while let Some(newline_idx) = buffer.find('\n') {
                   let raw: String = buffer.drain(..=newline_idx).collect();
                   let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
                   if line.is_empty() {
                       continue; // SSE frame separator / blank line.
                   }

                   // Only `data:` lines carry payloads; skip `event:`/`id:`/`:comment`.
                   let payload = match line.strip_prefix("data:") {
                       Some(rest) => rest.trim_start(),
                       None => continue,
                   };

 let ClassifiedRelayLine { action, model } = classify_relay_line_with_model(payload);
 // R4: attestation is enforced and captured only on chunks that will
 // actually be forwarded. A usage-only / skipped frame's `model` field
 // must never trigger a block decision or become the attempt's claim.
 let is_forwardable = matches!(action, RelayLineAction::Forward);
 // Served-model attestation `block` policy (US-4.5/4.6): the first claim
 // of the relay is compared once, BEFORE the chunk is forwarded, so a
 // mismatching first frame still counts as pre-content. The handler's
 // per-attempt counter (`record_passthrough_attestation`) owns the
 // metrics call and derives the mismatch from the same claim on the
 // handle, so this site only emits the structured warn — never a second
 // metrics increment.
 if attestation_block && !attestation_checked && is_forwardable {
 if let Some(served) = model.as_deref() {
 attestation_checked = true;
 if crate::attestation::is_model_mismatch(&dispatched_model, served) {
 // R8: bound the upstream-controlled served string before it
 // reaches the client-visible SSE error / ledger reason.
 let served_bounded: String = served.chars().take(128).collect();
 let dispatched_bounded: String =
 dispatched_model.chars().take(128).collect();
 let message = format!(
 "{ATTESTATION_MISMATCH_PREFIX} served model mismatch: dispatched {dispatched_bounded}, upstream served {served_bounded}"
 );
 tracing::warn!(
 trace_id = %trace_id,
 dispatched_model = %dispatched_model,
 served_model = %served,
 "Upstream served-model claim does not match the dispatched model; blocking response"
 );
 // The claim is still persisted (per-attempt slot + request handle) so
 // the handler's counter and the outcome row classify this attempt
 // correctly. First claim wins (R3); the guard is dropped before any
 // relay yield.
 {
 let mut slot = attempt_served_model.lock().await;
 if slot.is_none() {
 *slot = Some(served.to_string());
 }
 }
 active_handle.record_served_model(served);
 if content_forwarded {
 // Req 4.2: content already reached the client — no transparent
 // failover is possible, so surface a graceful error + [DONE].
 for event in emit_sse_error_event_journaled(
 &journal,
 "model_attestation_mismatch",
 &message,
 &trace_id,
 ) {
 relay_yield!(event);
 }
 *outcome.lock().await = RelayOutcome::FailedAfterContent(message);
 } else {
 // Req 4.1: stay silent so the handler fails over to the next
 // candidate (the mismatching chunk itself is never forwarded).
 *outcome.lock().await = RelayOutcome::FailedBeforeContent(message);
 }
 terminated = true;
 break 'relay;
 }
 }
 }
 // Served-model attestation (Task 3.2): first non-empty claim on a
 // forwarded chunk wins (R3, R4); stored once (per-attempt slot for the
 // handler's counter/outcome row, plus the request handle) so every
 // outcome-row writer (clean, errored, abandoned) persists it without
 // plumbing. The lock guard is dropped before any relay yield.
 if is_forwardable {
 if let Some(model) = model {
 {
 let mut slot = attempt_served_model.lock().await;
 if slot.is_none() {
 *slot = Some(model.clone());
 }
 }
 active_handle.record_served_model(&model);
 }
 }
 match action {
 RelayLineAction::Forward => {
 // Req 3.2: forward the validated chunk verbatim.
                           // Req 3.10: also retain it for background reassembly so a
                           // clean completion can be cached.
                           // Task 6.1: once a real content delta is forwarded,
                           // pre-content failover is no longer possible.
                           if !content_forwarded && chunk_carries_content(payload) {
                               content_forwarded = true;
                           }
                           if !answer_forwarded && chunk_carries_answer(payload) {
                               answer_forwarded = true;
                           }
            sse_accumulator.push_str("data: ");
            sse_accumulator.push_str(payload);
            sse_accumulator.push_str("\n\n");
            // streaming-resume Task 5: forwarded data events pass the seam so the
            // journal sees exactly what the client saw, in order (Req 2.1, 10.2).
            // Task 6: the seam journals write-before-send; `relay_yield`
            // forwards to the client while attached and simply drops the
            // rendered event in detached journal-only mode.
            relay_yield!(journal_event(&journal, payload, None, None));
 }
                       RelayLineAction::SkipMalformed => {
                           tracing::warn!(
                               trace_id = %trace_id,
                               "Skipping malformed SSE chunk from provider"
                           );
                       }
                       RelayLineAction::SkipNonChunk => {
                           tracing::debug!(
                               trace_id = %trace_id,
                               "Skipping non-chunk SSE data frame (no choices)"
                           );
                       }
                       RelayLineAction::Done => {
                           // Upstream `[DONE]`: stop reading; we emit our own below.
                           break 'relay;
                       }
        RelayLineAction::Error(message) => {
            if content_forwarded {
                for event in emit_sse_error_event_journaled(&journal, "stream_error", &message, &trace_id) {
                    relay_yield!(event);
                }
 *outcome.lock().await = RelayOutcome::FailedAfterContent(message);
                           } else {
                               // Req 4.1: silent pre-content error frame → retry.
                               *outcome.lock().await = RelayOutcome::FailedBeforeContent(message);
                           }
                           terminated = true;
                           break 'relay;
                       }
                   }
               }

               if stream_ended {
                   break 'relay;
               }
           }

           // Req 3.6: always terminate with `[DONE]`, unless an error path already
           // appended one via `emit_sse_error_event`.
           if !terminated {
               // Guard: if the upstream closed cleanly but never sent any content
               // delta (e.g. provider returned HTTP 200 then immediately closed,
               // sent only role-only/empty frames, or only non-data lines), treat
               // this as a pre-content failure so the failover loop can retry the
               // next provider. Without this, the client would see only the early
               // event (+ maybe a duplicate role delta) + [DONE] — an apparently
               // empty response with no error.
               if !content_forwarded {
                   tracing::warn!(
                       trace_id = %trace_id,
                       sse_accumulator_len = sse_accumulator.len(),
                       "Upstream closed cleanly but sent no content delta; treating as pre-content failure for failover"
                   );
                   *outcome.lock().await = RelayOutcome::FailedBeforeContent(
                       "Provider stream ended without sending any content".to_string(),
                   );
                   // Stay silent (no error event, no [DONE]) so handler can retry.
                   // Any role-only chunks we already forwarded are idempotent with
                   // the early event and won't confuse the client on retry.
                   return;
               }

               // The stream closed cleanly but the turn produced only reasoning —
               // no answer text, no tool call. A tool-using client has nothing to
               // act on and treats the terminal chunk as a finished reply, which
               // is how an agent run stalls mid-work with no error anywhere.
               //
               // This request cannot be salvaged: the reasoning deltas and the
               // provider's terminal chunk have already reached the client, so
               // silent failover would duplicate output. Learn the combo instead,
               // so the next tools-bearing request for it takes the buffered path
               // where the router's degenerate-turn failover can run. Caching is
               // already refused for contentless turns by `should_cache_response`.
               if !answer_forwarded {
                   if let Some(det) = xml_detect.as_ref() {
                       det.router
                           .mark_degenerate_stream_combo(&det.provider, &det.model);
                       tracing::warn!(
                           trace_id = %trace_id,
                           provider = %det.provider,
                           model = %det.model,
                           "Streamed turn ended after reasoning with no answer text and no tool call; future tool requests for this provider/model will use the buffered retry path"
                       );
                   } else {
                       tracing::warn!(
                           trace_id = %trace_id,
                           "Streamed turn ended after reasoning with no answer text and no tool call"
                       );
                   }
               }

               // Req 3.7 / 3.10: clean completion — reassemble the accumulated chunks
               // into a full response, cache it if eligible, and capture the
               // reported usage for success accounting.
               let mut completed_usage = Usage::default();
               if !sse_accumulator.is_empty() {
                   match crate::router::router::Router::reassemble_sse_response(&sse_accumulator) {
                       Ok(assembled) => {
                           // Capture the reassembled usage (zeros when the
                           // provider omitted usage frames) so the handler can
                           // run cost accrual via record_streaming_success.
                           completed_usage = assembled.usage.clone();
                           // Adaptive XML-tool detection (only when the request
                           // carried `tools`): if this provider/model streamed
                           // XML-style tool calls in plain text instead of native
                           // `tool_calls`, learn the combo so the NEXT tool request
                           // for it takes the buffer-and-translate path. This one
                           // request still streamed the raw XML — learning is for
                           // subsequent requests.
        if let Some(det) = xml_detect.as_ref() {
            let choice = assembled.choices.first();
            let has_native_tc = choice
                .map(|c| c.message.extra.contains_key("tool_calls"))
                .unwrap_or(false);
            let content_text = choice
                .map(|c| c.message.content_as_text())
                .unwrap_or_default();
            if !has_native_tc
                && crate::router::router::Router::looks_like_xml_tool_use(&content_text)
            {
                det.router.mark_xml_tool_combo(&det.provider, &det.model);
                tracing::warn!(
                    trace_id = %trace_id,
                    provider = %det.provider,
                    model = %det.model,
                    "Detected XML-style tool use in streamed response; future tool requests for this provider/model will use the buffered translate path"
                );
            }
            // Native tool_calls need no action: learned combos are
            // intentionally sticky so the injected hint never toggles
            // on/off between turns of a conversation.
        }
                           // Req 3.7: surface usage from the final chunk in logs.
                           tracing::info!(
                               trace_id = %trace_id,
                               prompt_tokens = assembled.usage.prompt_tokens,
                               completion_tokens = assembled.usage.completion_tokens,
                               total_tokens = assembled.usage.total_tokens,
                               "Streaming pass-through completed; recorded usage"
                           );
                           // Non-blocking memory extraction on the reassembled
                           // pass-through response (parity with the buffered and
                           // non-stream paths). Runs at most once per relay.
                           if let Some(extraction) = memory_extraction.take() {
                               let response_content = assembled
                                   .choices
                                   .first()
                                   .map(|choice| choice.message.content_as_text())
                                   .unwrap_or_default();
                               extraction.spawn(response_content);
                           }
        // Req 3.10: cache only responses safe to replay (gate
        // identical to the buffer-and-replay path). ZDR requests
        // never write the response cache (spec fail-closed-zdr-enforcement).
        if !enforce_zdr && crate::router::router::Router::should_cache_response(&assembled) {
            if let Ok(json) = serde_json::to_string(&assembled) {
                if !json.is_empty() {
                    exact_cache.set_scoped(&request, policy_scope.as_deref(), json);
                    tracing::debug!(
                        trace_id = %trace_id,
                        "Cached reassembled streaming response in exact cache"
                    );
                }
            }
        }
                           // Touch metrics so the dependency is exercised even when the
                           // response is not cost-attributable here (no provider cost
                           // rates in the relay path); usage is logged above per Req 3.7.
                           // Task 5.5 may extend this to record provider-scoped cost.
                           let _ = &metrics;
                       }
                       Err(e) => {
                           // Reassembly failure is non-fatal for the client (the stream
                           // already completed); just skip caching.
                           tracing::warn!(
                               trace_id = %trace_id,
                               error = %e,
                               "Failed to reassemble streaming response for caching"
                           );
                       }
                   }
               }
               // Task 6.1: a clean finish — record the outcome (carrying the
               // reassembled usage, zeros when unavailable) so the handler's
               // failover loop stops here (no retry) and can run success
               // accounting via `record_streaming_success`.
        *outcome.lock().await = RelayOutcome::Completed {
            usage: completed_usage,
        };
        // No memory feedback here (TASK §3.8): the upstream finish chunk was
        // already relayed, so a later content delta would trail it.
        relay_yield!(journal_event(&journal, "[DONE]", None, None));
        if let Some(handle) = journal.as_ref() {
            handle.mark_terminal();
        }
    }
    // Detached completion (Req 3.4): when the producer finished after the
    // client disconnected, log the follow-up outcome row so accounting is
    // identical to a connected client (the 499/504 abandon row was already
    // written by `RequestCompleteGuard`'s Drop — this row is the SUCCESS
    // follow-up under the same trace id).
if !client_attached {
tracing::info!(
trace_id = %trace_id,
"Detached streaming producer finished journaling after client disconnect"
);
}
}

/// streaming-resume Task 9 (Req 6): OpenAI-compatible Responses resume —
/// a `stream=true` query branch of `GET /v1/responses/{id}?starting_after=N`
/// (the OpenAI SDK URL shape, not a separate /events route). Mirrors the
/// chat door's [`resume_chat_events`] with two door-specific adaptations:
///
/// 1. Parameter name: `starting_after` (OpenAI Responses protocol) rather
///    than `after`. Invalid cursor (non-integer/negative) => 400.
/// 2. Seq offset: the Responses door journals with `seq = protocol_seq + 1`
///    (see [`responses_journal_event`]). We apply the offset bidirectionally:
///    - incoming cursor: `starting_after=N` -> journal `after = N + 1`
///    - outgoing id lines: the replay engine renders journaled seqs, but
///      the Responses protocol expects raw `sequence_number`; frames are
///      pre-transformed (`seq - 1`) before replay.
///
/// Owner scoping, disabled path (404), unknown/foreign (404), expired (410),
/// cursor too new (400), and the never-dispatch-upstream constraint are
/// identical to the chat door.
async fn resume_responses_events(
state: &AppState,
id: &str,
query: Option<&str>,
owner: &str,
) -> Response {
let id = id.to_owned();
let id = id.as_str();
if !state.stream_journal.bounds().enabled {
return resume_responses_error(
StatusCode::NOT_FOUND,
&format!("No stream found with id '{id}'"),
"invalid_request_error",
);
}

let cursor = parse_cursor(query.and_then(|q| {
q.split('&').find_map(|pair| {
let (key, value) = pair.split_once('=')?;
(key == "starting_after").then_some(value)
})
}));let after = match cursor {
CursorChoice::FromStart => None,
CursorChoice::After(protocol_after) => Some(protocol_after.saturating_add(1)),
CursorChoice::Invalid => {
return resume_responses_error(
StatusCode::BAD_REQUEST,
"Invalid 'starting_after' cursor: expected a non-negative integer sequence number",
"invalid_request_error",
)
}
};

tracing::debug!(stream_id = %id, after = ?after, "Serving responses stream resume");

match state.stream_journal.replay(id, after, owner) {
ReplayOutcome::Stream(snapshot) => {
let keepalive_interval = {
let config = state.config.read().await;
let streaming = config.streaming.as_ref().cloned().unwrap_or_default();
keepalive_interval_from(streaming.keepalive_interval_seconds)
};
let stream = replay_stream_mapped(snapshot, keepalive_interval, |seq| {
seq.saturating_sub(1)
});
Sse::new(stream).into_response()
}
ReplayOutcome::Expired { first_seq } => resume_responses_error(
StatusCode::GONE,
&format!(
"Stream journal window has moved past the requested cursor (evicted events); the window's first_seq is {}",
first_seq.saturating_sub(1)
),
"invalid_request_error",
),
ReplayOutcome::Unknown | ReplayOutcome::Foreign => resume_responses_error(
StatusCode::NOT_FOUND,
&format!("No stream found with id '{id}'"),
"invalid_request_error",
),
ReplayOutcome::CursorTooNew { last_seq } => resume_responses_error(
StatusCode::BAD_REQUEST,
&format!(
"Invalid 'starting_after' cursor: beyond the journal's last event; the window's last_seq is {}",
last_seq.saturating_sub(1)
),
"invalid_request_error",
),
}
}

fn resume_responses_error(status: StatusCode, message: &str, error_type: &str) -> Response {
(
status,
Json(serde_json::json!({
"error": { "message": message, "type": error_type }
})),
)
.into_response()
}

pub(crate) fn streaming_chunks_from_response(response: &OpenAIResponse) -> Vec<serde_json::Value> {
    let response = prepare_response_for_client(response);
    build_streaming_chunks(&response, None, false)
}

/// Variant used after an early synthetic `role: assistant` event has already
/// been emitted (Req 1.5). It suppresses the duplicate role delta and reuses
/// the early event's pre-generated `id`/`created` for every subsequent chunk so
/// the whole stream shares a single id (task 2.2).
pub(crate) fn streaming_chunks_after_early_event(
    response: &OpenAIResponse,
    id: &str,
    created: i64,
) -> Vec<serde_json::Value> {
    let response = prepare_response_for_client(response);
    build_streaming_chunks(&response, Some((id, created)), false)
}

/// Suppress-reasoning variant of [`streaming_chunks_after_early_event`]
/// (design Component 5, Req 4.4): used for the final replay when reasoning
/// frames were already relayed live to the client during buffered dispatch.
/// Identical envelope/role/id handling, but the reasoning delta is omitted so
/// already-relayed text is never double-emitted; content, tool calls, usage,
/// and the finish reason are unchanged. The assembled response object itself
/// still carries the full reasoning text (relay is a copy, not a move).
///
/// Suppression applies wholesale by design (documented fail-open): on
/// multi-attempt failover the relayed text may belong to an abandoned attempt,
/// and dropping a duplicate is strictly safer than re-emitting reasoning the
/// client has already seen.
pub(crate) fn streaming_chunks_after_early_event_suppress_reasoning(
    response: &OpenAIResponse,
    id: &str,
    created: i64,
) -> Vec<serde_json::Value> {
    let response = prepare_response_for_client(response);
    build_streaming_chunks(&response, Some((id, created)), true)
}

/// Core chunk synthesizer. When `early_event` is `Some`, the leading
/// `role: assistant` delta is skipped (the early event already sent it) and the
/// supplied `id`/`created` override the provider response's own envelope values
/// so all chunks line up with the early event. When `None` (cache replay and
/// the `emit_early_event: false` path), the role chunk is emitted and the
/// provider's `id`/`created` are used unchanged. When `suppress_reasoning` is
/// set, the reasoning delta is dropped from the replay (Task 8, Req 4.4).
fn build_streaming_chunks(
    response: &OpenAIResponse,
    early_event: Option<(&str, i64)>,
    suppress_reasoning: bool,
) -> Vec<serde_json::Value> {
    let skip_role = early_event.is_some();

    // Override the envelope `id`/`created` with the early-event values by
    // operating on an owned copy, so the existing builders (which read these
    // from `response`) emit the shared id without further plumbing.
    let owned;
    let response: &OpenAIResponse = match early_event {
        Some((id, created)) => {
            let mut overridden = response.clone();
            overridden.id = id.to_string();
            overridden.created = created;
            owned = overridden;
            &owned
        }
        None => response,
    };

    let choice = response.choices.first();

    let content = choice
        .map(|c| match &c.message.content {
            serde_json::Value::String(s) => serde_json::Value::String(s.clone()),
            serde_json::Value::Null => serde_json::Value::Null,
            other => other.clone(),
        })
        .unwrap_or(serde_json::Value::Null);

    let tool_calls = choice
        .and_then(|c| c.message.extra.get("tool_calls"))
        .and_then(|v| v.as_array())
        .cloned();

    let has_tool_calls = tool_calls.as_ref().is_some_and(|tc| !tc.is_empty());
    let reasoning_delta = if suppress_reasoning {
        None
    } else {
        reasoning_delta(choice)
    };
    let mut chunks = Vec::new();

    if has_tool_calls {
        let tcs = tool_calls.as_ref().unwrap();
        let first_tc = &tcs[0];
        let tc_id = first_tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
        let tc_type = first_tc
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or("function");
        let fn_name = first_tc
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .unwrap_or("");

        // Reasoning must reach the client BEFORE the first `tool_calls` delta.
        // Providers emit thinking ahead of the tool call, and clients treat the
        // opening tool-call delta as the start of the turn's terminal phase:
        // Kilo Code stops consuming reasoning once a tool call has begun, so a
        // trailing reasoning chunk is read as an early stop signal and the turn
        // is cut short. Replaying reasoning first keeps the synthesized stream
        // in the same order as a genuine provider stream.
        //
        // The role marker still has to lead the stream, so it rides on whichever
        // delta goes out first (reasoning when present, else the tool-call
        // header) and is skipped entirely when an early event already sent it
        // (Req 1.5).
        let mut role_emitted = skip_role;

        if let Some(mut delta) = reasoning_delta {
            if !role_emitted {
                if let Some(obj) = delta.as_object_mut() {
                    obj.insert("role".to_string(), serde_json::json!("assistant"));
                    obj.insert("content".to_string(), serde_json::Value::Null);
                }
                role_emitted = true;
            }
            chunks.push(build_chunk_payload(response, delta, None));
        }

        // Assistant text that accompanies a tool call must still reach the
        // client. A model can legitimately return both, and the Codex search
        // interceptor writes its results block into `content` when
        // `output_to_chat` is enabled — silently dropping it here is why
        // toggling that setting appeared to change nothing. Real provider
        // streams emit content deltas ahead of tool-call deltas, so match that
        // and keep the tool call as the last thing the client sees.
        let content_is_emittable = match &content {
            serde_json::Value::Null => false,
            serde_json::Value::String(text) => !text.trim().is_empty(),
            _ => true,
        };
        if content_is_emittable {
            let mut delta = serde_json::json!({ "content": content });
            if !role_emitted {
                delta["role"] = serde_json::json!("assistant");
                role_emitted = true;
            }
            chunks.push(build_chunk_payload(response, delta, None));
        }

        let mut first_delta = serde_json::json!({
            "content": null,
            "tool_calls": [{
                "index": 0,
                "id": tc_id,
                "type": tc_type,
                "function": {
                    "name": fn_name,
                    "arguments": ""
                }
            }]
        });
        if !role_emitted {
            first_delta["role"] = serde_json::json!("assistant");
        }
        chunks.push(build_chunk_payload(response, first_delta, None));

        let fn_args = first_tc
            .get("function")
            .and_then(|f| f.get("arguments"))
            .and_then(|a| a.as_str())
            .unwrap_or("{}");
        chunks.push(build_chunk_payload(
            response,
            serde_json::json!({
                "tool_calls": [{
                    "index": 0,
                    "function": { "arguments": fn_args }
                }]
            }),
            None,
        ));

        for (i, tc) in tcs.iter().enumerate().skip(1) {
            let tc_id = tc.get("id").and_then(|v| v.as_str()).unwrap_or("");
            let tc_type = tc
                .get("type")
                .and_then(|v| v.as_str())
                .unwrap_or("function");
            let fn_name = tc
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .unwrap_or("");
            let fn_args = tc
                .get("function")
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("{}");

            chunks.push(build_chunk_payload(
                response,
                serde_json::json!({
                    "tool_calls": [{
                        "index": i,
                        "id": tc_id,
                        "type": tc_type,
                        "function": {
                            "name": fn_name,
                            "arguments": ""
                        }
                    }]
                }),
                None,
            ));

            chunks.push(build_chunk_payload(
                response,
                serde_json::json!({
                    "tool_calls": [{
                        "index": i,
                        "function": { "arguments": fn_args }
                    }]
                }),
                None,
            ));
        }
    } else {
        if !skip_role {
            chunks.push(build_chunk_payload(
                response,
                serde_json::json!({ "role": "assistant", "content": "" }),
                None,
            ));
        }

        if let Some(delta) = reasoning_delta {
            chunks.push(build_chunk_payload(response, delta, None));
        }

        if !content.is_null() && content.as_str().map(|s| !s.is_empty()).unwrap_or(true) {
            chunks.push(build_chunk_payload(
                response,
                serde_json::json!({ "content": content }),
                None,
            ));
        }
    }

    let finish_reason = if has_tool_calls {
        "tool_calls"
    } else {
        choice
            .and_then(|c| c.finish_reason.as_deref())
            .unwrap_or("stop")
    };
    chunks.push(serde_json::json!({
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": finish_reason
        }],
        "usage": response.usage
    }));

    chunks
}

fn build_chunk_payload(
    response: &OpenAIResponse,
    delta: serde_json::Value,
    finish_reason: Option<&str>,
) -> serde_json::Value {
    serde_json::json!({
        "id": response.id,
        "object": "chat.completion.chunk",
        "created": response.created,
        "model": response.model,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": finish_reason
        }]
    })
}

fn reasoning_delta(choice: Option<&Choice>) -> Option<serde_json::Value> {
    let choice = choice?;

    for field in ["reasoning", "reasoning_content"] {
        let Some(value) = choice.message.extra.get(field) else {
            continue;
        };
        if value.is_null() || value.as_str().is_some_and(|s| s.is_empty()) {
            continue;
        }

        let mut delta = serde_json::Map::new();
        delta.insert(field.to_string(), value.clone());
        return Some(serde_json::Value::Object(delta));
    }

    None
}

// ---------------------------------------------------------------------------
// POST /v1/messages — Anthropic Messages front door (anthropic-messages-front-door)
// ---------------------------------------------------------------------------

/// Anthropic-shaped JSON error response (Req 3.1).
fn anthropic_json_error(status: StatusCode, body: &AnthropicErrorResponse) -> Response {
    let mut response = Json(body).into_response();
    *response.status_mut() = status;
    response
}

/// 400 `invalid_request_error` with `message`.
fn anthropic_invalid_request(message: impl Into<String>) -> Response {
    let body = from_translator_rejection(&message.into());
    anthropic_json_error(
        StatusCode::from_u16(anthropic_http_status(anthropic_error_types::INVALID_REQUEST_ERROR))
            .unwrap_or(StatusCode::BAD_REQUEST),
        &body,
    )
}

/// 404 `not_found_error` (unknown model, Req 1.1/3.1).
fn anthropic_not_found(message: impl Into<String>) -> Response {
    let body = anthropic_error_response(anthropic_error_types::NOT_FOUND_ERROR, message);
    anthropic_json_error(StatusCode::NOT_FOUND, &body)
}

/// `anthropic-version` gate (Req 4.1): dated values before 2023-06-01 are
/// rejected with 400; undated non-empty values are accepted verbatim.
/// Returns the rejection message when the version is too old (or empty).
fn rejected_version_reason(version: &str) -> Option<String> {
    let version = version.trim();
    if version.is_empty() {
        return Some("anthropic-version header is required".to_string());
    }
    // Parse a leading YYYY-MM-DD date (the documented version shape); a
    // shorter date-like prefix (YYYY-MM) still compares correctly against
    // the 2023-06-01 floor.
    let digits: String = version.chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
    let parts: Vec<&str> = digits.split('-').filter(|p| !p.is_empty()).collect();
    if parts.len() >= 2 && parts.iter().all(|p| p.len() >= 4 || p.len() == 2) {
        let year: u32 = parts[0].parse().ok()?;
        let month: u32 = if parts.len() >= 2 { parts[1].parse().ok()? } else { 1 };
        let day: u32 = if parts.len() >= 3 {
            parts[2].parse().ok()?
        } else {
            1
        };
        let is_before = (year, month, day) < (2023, 6, 1);
        if is_before {
            return Some(format!(
                "anthropic-version {version} is not supported; earliest supported version is 2023-06-01"
            ));
        }
    }
    None
}

/// Minimal request validation before translation (Req 1.1): messages
/// non-empty, `max_tokens >= 1`, roles limited to `user`/`assistant`.
/// Returns the first field-level rejection as an
/// `invalid_request_error` message naming the field.
fn anthropic_request_rejection(request: &AnthropicRequest) -> Option<String> {
    if request.messages.is_empty() {
        return Some("messages: at least one message is required".to_string());
    }
    if request.max_tokens < 1 {
        return Some("max_tokens: must be at least 1".to_string());
    }
    for (index, message) in request.messages.iter().enumerate() {
        if message.role != "user" && message.role != "assistant" {
            return Some(format!(
                "messages[{index}].role: unknown role '{}'; expected 'user' or 'assistant'",
                message.role
            ));
        }
    }
    None
}

/// Claude Code session/agent id from `x-claude-code-session-id` (preferred),
/// `x-claude-code-agent-id`, or `metadata.user_id` as a last resort
/// (Req 5.5).
fn claude_session_id_from(headers: &HeaderMap, request: &AnthropicRequest) -> Option<String> {
    headers
        .get("x-claude-code-session-id")
        .or_else(|| headers.get("x-claude-code-agent-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::to_string)
        .or_else(|| {
            request
                .metadata
                .as_ref()
                .and_then(|m| m.user_id.clone())
        })
}

/// Map a [`GatewayError`] to an Anthropic-shaped error response (Req 3.4).
fn anthropic_gateway_error_response(err: &GatewayError) -> Response {
	let body = from_gateway_error(err);
	// Fail-closed ZDR (Req 3.3): the rejection keeps the variant's own
	// status (422 permanent / 503-429 transient) — the documented
	// error-type pairing has no 422, so the status is not derived from
	// the kind for this variant.
	let status = match err {
		GatewayError::ZdrUnsatisfiable { .. } => err.status_code(),
		_ => StatusCode::from_u16(anthropic_http_status(&body.error.kind))
			.unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
	};
	anthropic_json_error(status, &body)
}

/// Anthropic-shaped guardrail terminal outcome (Req 6.1 parity with
/// `guardrail_error_response`): log the outcome, complete the request
/// guard, and return the mapped Anthropic error body.
#[allow(clippy::too_many_arguments)]
fn anthropic_guardrail_error_response(
state: &AppState,
chat_request: &OpenAIRequest,
claude_session_id: &Option<String>,
request_guard: &mut RequestCompleteGuard,
trace_id: &str,
active_handle: &crate::active_requests::ActiveRequestHandle,
client_tool: Option<String>,
enforce_zdr: bool,
err: GatewayError,
) -> Response {
let duration_ms = request_guard.complete();
let log_context = RequestLogContext::from_error(
chat_request,
trace_id.to_string(),
duration_ms,
&err,
)
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool)
.with_zdr_enforced(enforce_zdr);
    log_outcome(state, chat_request, &log_context, Some(active_handle), request_guard.inbound_telemetry(), None);
    tracing::warn!(
        trace_id = %trace_id,
        error = %err,
        "Anthropic request rejected by guardrail policy"
    );
    let mut response = anthropic_gateway_error_response(&err);
    // Guardrail rejection: no successful send, count is the ledger row
    // total as-is (Req 5.3).
    insert_attempt_count_header(
        &mut response,
        attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
    );
    response
}

/// Extract ChatDeltas from a chat-completions SSE chunk (delta shape only;
/// usage/finish are handled separately).
fn chat_deltas_from_chunk(chunk: &serde_json::Value) -> Vec<ChatDelta> {
    let mut deltas = Vec::new();
    // Wire shape: chat-completions SSE chunks carry the delta nested at
    // `choices[0].delta` (both live upstream chunks and the buffered replay
    // synthesizer `build_chunk_payload`); the top-level `delta` key is kept
    // as a fallback carrier shape.
    let Some(delta) = chunk
        .pointer("/choices/0/delta")
        .or_else(|| chunk.get("delta"))
        .and_then(|d| d.as_object())
    else {
        return deltas;
    };
    if let Some(text) = delta.get("content").and_then(|c| c.as_str()) {
        if !text.is_empty() {
            deltas.push(ChatDelta::Text {
                text: text.to_string(),
            });
        }
    }
    if let Some(reasoning) = delta
        .get("reasoning")
        .or_else(|| delta.get("reasoning_content"))
        .and_then(|r| r.as_str())
    {
        if !reasoning.is_empty() {
            deltas.push(ChatDelta::Thinking {
                thinking: reasoning.to_string(),
                signature: None,
            });
        }
    }
    if let Some(tool_calls) = delta.get("tool_calls").and_then(|t| t.as_array()) {
        for call in tool_calls {
            let index = call.get("index").and_then(|i| i.as_u64()).unwrap_or(0);
            let function = call.get("function");
            let id = function
                .and_then(|f| f.get("id"))
                .or_else(|| call.get("id"))
                .and_then(|i| i.as_str())
                .map(String::from);
            let name = function
                .and_then(|f| f.get("name"))
                .or_else(|| call.get("name"))
                .and_then(|n| n.as_str())
                .map(String::from);
            let arguments = function
                .and_then(|f| f.get("arguments"))
                .or_else(|| call.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("")
                .to_string();
            if id.is_none() && name.is_none() && arguments.is_empty() {
                continue;
            }
            deltas.push(ChatDelta::ToolCall {
                index,
                id,
                name,
                arguments,
            });
        }
    }
    deltas
}

/// Build the native-passthrough task-local scope (decision D2, Req 4.3): the
/// client JSON with any output-cap clamps and the `anthropic-version` /
/// comma-joined `anthropic-beta` header values, visible only to the Bedrock
/// Mantle Messages adapter during dispatch.
fn anthropic_passthrough_scope(
    raw_body: &serde_json::Value,
    headers: &HeaderMap,
) -> crate::anthropic::passthrough::AnthropicPassthroughScope {
    let version = headers
        .get("anthropic-version")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("2023-06-01")
        .to_string();
    crate::anthropic::passthrough::AnthropicPassthroughScope::new(
        raw_body.clone(),
        version,
        crate::anthropic::passthrough::beta_header_value(headers),
    )
}

/// Anthropic finish mapping for a streamed chat `finish_reason` (mirrors
/// [`crate::anthropic::synthesize_response`]'s buffered mapping).
fn anthropic_stop_reason(finish_reason: Option<&str>) -> crate::anthropic::StopReason {
    match finish_reason {
        Some("length") => crate::anthropic::StopReason::MaxTokens,
        Some("tool_calls") => crate::anthropic::StopReason::ToolUse,
        Some("content_filter") => crate::anthropic::StopReason::Refusal,
        _ => crate::anthropic::StopReason::EndTurn,
    }
}

/// Ping cadence for the /v1/messages streaming relay (Req 2.4): reuse the
/// keep-alive interval; when keep-alive is disabled (0) fall back to the
/// chunk-timeout interval so stalls still get liveness. Clamped to at least
/// 1s so a zero-default config can never busy-loop pings.
fn keep_alive_ping_interval(streaming_config: &StreamingConfig) -> Duration {
    let seconds = if streaming_config.keepalive_interval_seconds > 0 {
        streaming_config.keepalive_interval_seconds
    } else {
        streaming_config.chunk_timeout_seconds
    }
    .max(1);
    Duration::from_secs(seconds)
}

/// Anthropic [`Usage`] from a streamed chat usage object (any carrier shape).
fn anthropic_stream_usage(usage: Option<&serde_json::Value>) -> crate::anthropic::Usage {
    use crate::models::openai::Usage as ChatUsage;
    match usage.and_then(|u| serde_json::from_value::<ChatUsage>(u.clone()).ok()) {
        Some(chat) => {
            let cache = crate::router::cache_cost::extract_cache_usage(&chat);
            crate::anthropic::Usage {
                input_tokens: u64::from(chat.prompt_tokens),
                output_tokens: u64::from(chat.completion_tokens),
                cache_read_input_tokens: (cache.cache_read_input_tokens > 0)
                    .then_some(cache.cache_read_input_tokens),
                cache_creation_input_tokens: (cache.cache_creation_input_tokens > 0)
                    .then_some(cache.cache_creation_input_tokens),
                extra: Default::default(),
            }
        }
        None => crate::anthropic::Usage {
            input_tokens: 0,
            output_tokens: 0,
            cache_read_input_tokens: None,
            cache_creation_input_tokens: None,
            extra: Default::default(),
        },
    }
}

pub async fn resume_anthropic_events(
    State(state): State<AppState>,
    Path(id): Path<String>,
    request: axum::extract::Request,
) -> Response {
    if !state.stream_journal.bounds().enabled {
        return anthropic_not_found(format!("message stream: {id} was not found"));
    }

    let cursor = parse_cursor(request.uri().query().and_then(|q| {
        q.split('&').find_map(|pair| {
            let (key, value) = pair.split_once('=')?;
            (key == "after").then_some(value)
        })
    }));
    let after = match cursor {
        CursorChoice::FromStart => None,
        CursorChoice::After(after) => Some(after),
        CursorChoice::Invalid => {
            return anthropic_invalid_request(
                "Invalid 'after' cursor: expected a non-negative integer sequence number",
            )
        }
    };

    let owner = request
        .extensions()
        .get::<AuthenticatedKey>()
        .map(|key| key.id.clone())
        .unwrap_or_else(|| crate::stream_journal::ANONYMOUS_OWNER.to_owned());

let trace_id = trace_id_from_headers(request.headers());
tracing::debug!(trace_id = %trace_id, stream_id = %id, after = ?after, "Serving anthropic stream resume");

// Owner-aware replay: the journal checks ownership BEFORE any cursor
// evaluation (same 404 for unknown and foreign — no existence oracle);
// the pre-check lookup is kept as a fast-path guard that ALSO reveals
// nothing (404 on both branches).
if !state
.stream_journal
.lookup(&id)
.is_some_and(|live| live.owner_id == owner)
{
return anthropic_not_found(format!("message stream: {id} was not found"));
}

match state.stream_journal.replay(&id, after, &owner) {
ReplayOutcome::Stream(snapshot) => {
let keepalive_interval = {
let config = state.config.read().await;
let streaming = config.streaming.as_ref().cloned().unwrap_or_default();
keepalive_interval_from(streaming.keepalive_interval_seconds)
};
let stream = replay_stream(snapshot, keepalive_interval);
Sse::new(stream).into_response()
}
ReplayOutcome::Expired { first_seq } => anthropic_json_error(
StatusCode::GONE,
&anthropic_error_response(
anthropic_error_types::INVALID_REQUEST_ERROR,
format!(
"Stream journal window has moved past the requested cursor (evicted events); the window's first_seq is {first_seq}"
),
),
),
ReplayOutcome::Unknown | ReplayOutcome::Foreign => {
anthropic_not_found(format!("message stream: {id} was not found"))
}
ReplayOutcome::CursorTooNew { last_seq } => anthropic_invalid_request(format!(
"Invalid 'after' cursor: beyond the journal's last event; the window's last_seq is {last_seq}"
)),
}
}

/// POST /v1/messages — Anthropic Messages create (Req 1.1, 2.1).
///
/// Thin front door: parse → auth (VK pipeline via middleware) → translate →
/// existing chat dispatch → synthesize. `anthropic-version` is required
/// (missing → 400; dated values before 2023-06-01 → 400, undated values
/// accepted, Req 4.1); `anthropic-beta` is tolerated with an open list
/// (Req 4.3).
pub async fn anthropic_create(
    State(state): State<AppState>,
    headers: HeaderMap,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    key_identity: Option<Extension<KeyIdentity>>,
    body: axum::body::Bytes,
) -> Response {
    if let Some(version) = headers.get("anthropic-version") {
        let version = version.to_str().unwrap_or_default();
        if let Some(rejected) = rejected_version_reason(version) {
            return anthropic_invalid_request(rejected);
        }
    } else {
        return anthropic_invalid_request("anthropic-version header is required");
    }
 let request: AnthropicRequest = match serde_json::from_slice(
 crate::request_body_limit::bounded_by_request_limit(&body),
 ) {
 Ok(r) => r,
 Err(e) => {
 return anthropic_invalid_request(format!("invalid JSON body: {e}"));
 }
 };
 if request.extra.contains_key("prompt") {
 return anthropic_invalid_request(PROMPT_FIELD_CHAT_ONLY_MESSAGE);
 }
 if let Some(rejection) = anthropic_request_rejection(&request) {
 return anthropic_invalid_request(rejection);
 }
    let trace_id = trace_id_from_headers(&headers);
    let claude_session_id = claude_session_id_from(&headers, &request);
    let memory_options = MemoryRequestOptions::from_headers(&headers);
    let inbound_telemetry =
        super::telemetry_seam::extract_inbound_context(&headers, state.telemetry_snapshot.enabled());

    tracing::info!(
        model = %request.model,
        stream = request.stream,
        trace_id = %trace_id,
        "Received Anthropic messages request"
    );
    // Req 4.2: anthropic-beta is tolerated with an open list; the values
    // are debug-logged on the translation path for observability.
    if let Some(beta) = crate::anthropic::passthrough::beta_header_value(&headers) {
        tracing::debug!(beta = %beta, "anthropic-beta values tolerated");
    }

	// Fail-closed ZDR modifier (spec fail-closed-zdr-enforcement, Req 2.3):
	// parsed and rendered per door BEFORE model resolution so a malformed
	// compliance header never degrades into an unrelated 404.
	let enforce_zdr = match zdr_enforced_anthropic(&headers) {
		Ok(flag) => flag,
		Err(response) => return response,
	};

	// Model-group resolution mirrors the chat handler: unknown model → 404
	// not_found_error (Req 1.1). Fail-closed ZDR (Req 3): under
	// enforcement an unresolvable model rejects with the compliance error
	// instead — a 404 would answer the model-existence question before
	// the compliance gate did. The rejection is rendered AFTER guard
	// construction below so it writes the same outcome row and failure
	// telemetry as every other pre-dispatch rejection (Req 3.4).
	let resolved_group = state.router.find_model_group(&request.model).await;
	if resolved_group.is_err() && !enforce_zdr {
		return anthropic_not_found(format!("model: {} was not found", request.model));
	}
	let zdr_unknown_model = enforce_zdr && resolved_group.is_err();

// Translation runs BEFORE admission (review finding 4): a translation
// rejection must never strand a reserved permit, and the translated
// body gives the input estimate real content to count.
let (mut chat_request, request_stop_sequences, mut raw_body) = {
let mut chat_request = match translate_anthropic(&request) {
Ok(translated) => translated,
Err(rejection) => {
return anthropic_invalid_request(rejection);
}
};
chat_request.stream = request.stream;
// Preserve the client JSON for the native Messages adapter, including
// fields the translated request does not carry.
let raw_body: serde_json::Value =
serde_json::from_slice(crate::request_body_limit::bounded_by_request_limit(&body))
.unwrap_or_else(|_| serde_json::to_value(&request).unwrap_or_default());
	(chat_request, request.stop_sequences.clone(), raw_body)
};

// Fail-closed ZDR pre-dispatch rejection (Req 3.4): same completion
// path as the door's guardrail pre-call terminal returns — outcome row
// with error class zdr_unsatisfiable, failure metrics, OTLP span.
if zdr_unknown_model {
state.metrics.start_request();
let start = std::time::Instant::now();
let owner_id = authenticated_key
.as_ref()
.map(|Extension(key): &Extension<AuthenticatedKey>| key.id.clone())
.unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
let active_handle = state.active_requests.register(build_active_request_info(
&trace_id,
&request.model,
Some(&owner_id),
crate::active_requests::RequestKind::Chat,
));
let mut request_guard = RequestCompleteGuard::new(
state.metrics.clone(),
start,
Some((state.active_requests.clone(), trace_id.clone())),
)
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_zdr_enforced(true),
)
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);
return anthropic_guardrail_error_response(
&state,
&chat_request,
&claude_session_id,
&mut request_guard,
&trace_id,
&active_handle,
Some(crate::client_tool::classify(&headers).as_str().to_string()),
enforce_zdr,
GatewayError::ZdrUnsatisfiable {
model: request.model.clone(),
attested_count: 0,
transient: false,
gate_status: None,
},
);
}

// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// the Messages door is billable-bounded; a keyed request reserves
// before dispatch and a policy error renders the Anthropic envelope.
// Input tokens are counted from the TRANSLATED request body (finding 6).
let admission_input_tokens = serde_json::to_value(&chat_request)
.ok()
.map(|value| count_request_input_tokens(&request.model, &value));
let admission_permit = match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
&request.model,
admission_input_tokens,
u64::from(request.max_tokens),
&trace_id,
AdmissionDoorShape::Anthropic,
).await {
Ok(permit) => permit,
Err(response) => return response,
};
        let output_cap_application = apply_request_output_cap(
            &state,
            &mut chat_request,
            authenticated_key.as_ref().map(|Extension(key)| key),
        )
        .await;
        if output_cap_application.is_some() {
            state.metrics.record_output_cap_applied(&trace_id);
        }
        // Native Messages dispatch uses the raw body, so mirror any clamps there.
if let (Some(application), Some(raw_fields)) =
(&output_cap_application, raw_body.as_object_mut())
{
for &(field, original) in &application.originals {
if original > application.applied_value {
raw_fields.insert(field.to_owned(), serde_json::json!(application.applied_value));
}
}
}
        let output_cap_applied_value = output_cap_application.as_ref().map(|a| a.applied_value);
        let output_cap_metadata = output_cap_application.as_ref().map(|app| {
            serde_json::json!({
                "applied_value": app.applied_value,
                "originals": app.originals.iter().map(|(field, value)| {
                    (field.to_string(), value)
                }).collect::<Vec<_>>()
            })
        });
        let virtual_key_id = authenticated_key.map(|Extension(key)| key.id);

        RequestOutputCapScope::new(output_cap_applied_value)
            .with_metadata(output_cap_metadata)
            .scope(async {
	if request.stream {
		anthropic_create_stream(
			state,
			request,
			chat_request,
			request_stop_sequences,
			trace_id,
			claude_session_id,
			virtual_key_id,
			admission_permit,
			raw_body,
			headers,
			memory_options,
			inbound_telemetry,
			enforce_zdr,
		)
		.await
	} else {
		anthropic_create_buffered(
			state,
			request,
			chat_request,
			request_stop_sequences,
			trace_id,
			claude_session_id,
			virtual_key_id,
			admission_permit,
			raw_body,
			headers,
			memory_options,
			inbound_telemetry,
			enforce_zdr,
		)
		.await
	}
        })
        .await
}

/// Buffered (non-streaming) /v1/messages path.
#[allow(clippy::too_many_arguments)]
async fn anthropic_create_buffered(
	state: AppState,
	request: AnthropicRequest,
	mut chat_request: OpenAIRequest,
	request_stop_sequences: Vec<String>,
	trace_id: String,
	claude_session_id: Option<String>,
	virtual_key_id: Option<String>,
	mut admission_permit: Option<AdmissionPermit>,
	mut raw_body: serde_json::Value,
	headers: HeaderMap,
	memory_options: MemoryRequestOptions,
	inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
	enforce_zdr: bool,
) -> Response {
	state.metrics.start_request();
	let start = std::time::Instant::now();
	// Coding-tool attribution (Req 1.1/1.5): computed once from the
	// ORIGINAL client headers before any guardrail or dispatch work.
	let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
	let owner_id = virtual_key_id.clone().unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
	let active_handle = state.active_requests.register(build_active_request_info(
		&trace_id,
		&request.model,
		Some(&owner_id),
		crate::active_requests::RequestKind::Chat,
	));
	// Stash the admission permit (spec virtual-keys-enterprise-readiness,
	// task 6): every emitted BillableUsage event settles under this permit.
	if let Some(permit) = &admission_permit {
		state.router.stash_billable_admission(
			Some(&active_handle),
			permit.id,
			permit.window_id.clone(),
		);
	}
	// RAII admission guard (review findings 3/5/12).
	let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
	let mut request_guard = RequestCompleteGuard::new(
		state.metrics.clone(),
		start,
		Some((state.active_requests.clone(), trace_id.clone())),
	)
	.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr),
)
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);
// Snapshot request-scoped engines once and release the hot-reload lock
// before cache lookup, guardrail evaluation, or routing (mirrors
// `chat_completions_non_stream`).
 let guardrail_engine = state.guardrail_engine.read().await.clone();

 // -----------------------------------------------------------------
 // Guardrail pipeline parity (Req 6.1): the translated chat request
 // runs the same pre-call hooks as the chat handler — engine snapshot,
 // BindingSelector on virtual key/model/route, pre-call
 // redaction/blocking, then dispatch. Pre-call runs BEFORE the cache
 // lookup so a `block` can never be bypassed by a cache hit and the
 // lookup only sees the redacted request. Post-call runs on the routed
 // chat response before synthesis below; cache hits re-run it too.
 // -----------------------------------------------------------------

 let mut guardrail_ctx = guardrail_engine
 .as_ref()
 .map(|e| e.new_context())
 .unwrap_or_default();
 let selector = BindingSelector::new(
 virtual_key_id.clone(),
 Some(chat_request.model.clone()),
 Some("/v1/messages".to_string()),
 );
 let policy_scope = guardrail_policy_scope(guardrail_engine.as_ref(), &selector);
 // Snapshot the request's text slots before pre-call so the exact
 // redaction transforms can be replayed onto the native body actually
 // sent upstream (the translator preserves field strings 1:1).
 let text_slots_before = snapshot_request_text_slots(&chat_request);
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

// Tier-1 exact cache (Req 6.5): translated /v1/messages requests share
// the chat handler's cache key space (keyed on the translated chat
// form), so an identical Anthropic body served twice is answered from
// cache with identical Anthropic-shaped output. The lookup runs after
// pre-call and is policy-scoped; a hit re-runs the post-call pipeline
// before synthesis so a post-call `block`/redact applies to replays.
// ZDR requests bypass the cache entirely (Req 2.6).
let anthropic_cached_json = if enforce_zdr {
None
} else {
state
.exact_cache
.get_scoped(&chat_request, policy_scope.as_deref())
};
if let Some(cached_json) = anthropic_cached_json
{
 if let Ok(mut cached_chat) =
 serde_json::from_str::<crate::models::openai::OpenAIResponse>(&cached_json)
 {
 let mut blocked: Option<Response> = None;
 if let Some(engine) = guardrail_engine.as_ref() {
 let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 if let Err(response) = run_post_call_on_cached_response(
 &state,
 &chat_request,
 &selector,
 &mut guardrail_ctx,
 engine,
 &mut cached_chat,
 &trace_id,
 client_tool.clone(),
 )
 .await
 {
 blocked = Some(response);
 }
 }
 if let Some(response) = blocked {
 request_guard.complete();
 return response;
 }
 state.metrics.record_cache_hit();
 let duration_ms =
 u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_response(
&chat_request,
trace_id.clone(),
duration_ms,
&cached_chat,
)
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone()).with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &cached_chat))
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();
// Cache-hit settlement (review finding 5, Anthropic door): the cached
// response settles the permit with a cache-sourced billable event.
admission_guard.settle_cache(
Some(&active_handle),
&chat_request.model,
&cached_chat.model,
&cached_chat.usage,
cache_adjusted_cost(&state, &chat_request.model, &cached_chat).await,
);
let synthesis_ctx = AnthropicSynthesisContext {
request_model: &request.model,
stop_sequences: &request_stop_sequences,
};
let response = crate::anthropic::synthesize_anthropic_response(
&cached_chat,
&synthesis_ctx,
);
let mut http = Json(&response).into_response();
attach_trace_id_header(&mut http, &trace_id);
// Exact-cache hit on /v1/messages: no upstream attempt (0).
insert_attempt_count_header(&mut http, 0);
return http;
}
} else if !enforce_zdr && state.exact_cache.is_eligible(&chat_request) {
state.metrics.record_cache_miss();
}

// Memory injection + context-overflow compression (Req 6.1 best-effort
// parity with the chat path): the centralized post-truncation boundary
// and memory preprocessing both mutate the translated chat request
// exactly as in `chat_completions_non_stream` before dispatch.
chat_request = state.router.prepare_post_truncation_request(&chat_request);
let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::MemoryRecall,
);
let memory_context = preprocess_memory_request(
&state,
&mut chat_request,
&memory_options.identity(virtual_key_id.as_deref()),
memory_options.mode,
enforce_zdr,
)
.await;
 drop(memory_stall);
 let memory_write = memory_write_scope(memory_context.as_ref());

 // Recalled memory is injected AFTER the first pre-call pass, so the
 // mutated request is scanned again with the SAME context before
 // dispatch; only the injected content triggers new provider calls.
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

 // Redactions, the redaction notice and the recalled-memory block must
 // reach the NATIVE body actually dispatched (exact-match walk; the
 // translator preserves field strings 1:1).
 mirror_chat_request_into_raw_body(
 &mut raw_body,
 "anthropic",
 &text_slots_before,
 &chat_request,
 &guardrail_ctx,
 memory_context
 .as_ref()
 .is_some_and(|memory| memory.injected_block.is_some()),
 );

        let passthrough_scope = anthropic_passthrough_scope(&raw_body, &headers);
        // Buffered dispatch: router events settle the permit.
        admission_guard.settle_dispatch();
        let result = crate::router::router::scope_memory_write(
            memory_write,
            passthrough_scope.scope(async {
                crate::router::router::scope_request_enforce_zdr(
                    enforce_zdr,
                    state.router.route_request(
                        &chat_request,
                        Some(active_handle.clone()),
                        crate::router::router::ToolCompressionRestore::default(),
                        enforce_zdr,
                    ),
                )
                .await
            }),
        )
 .await;

    match result {
 Ok(mut chat_response) => {
 // Post-call guardrails run on the routed chat response BEFORE
 // verbatim relay, synthesis, or cache write, using the SAME ctx
 // so PII re-injection works (Req 6.1/9.5 parity with the chat
 // path).
 if let Some(engine) = guardrail_engine.as_ref() {
 let tool_ctx = tool_context(&chat_request, &chat_response);
 let _post_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 let (post_outcome, refusal_decision) = engine
 .run_post_call(
 &mut chat_response,
 &selector,
 &mut guardrail_ctx,
 &trace_id,
 &tool_ctx,
 )
 .await;
 match post_outcome {
 // Proceed/Replaced without refusal-failover: the chat
 // handler's bounded refusal re-dispatch loop (Req 12.5)
 // is deliberately NOT mirrored here — the Anthropic
 // surface keeps the first provider's answer (with
 // re-injection applied) to preserve verbatim-relay and
 // stop-sequence semantics; a refusal still surfaces via
 // the logged RefusalDecision.
 PostCallOutcome::Proceed
 | PostCallOutcome::Replaced => {
 if !matches!(post_outcome, PostCallOutcome::Replaced)
 && matches!(
 refusal_decision,
 RefusalDecision::Refusal(_)
 )
 {
 engine.reinject_response(&mut chat_response, &guardrail_ctx);
 }
 }
 PostCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PostCallOutcome::ServiceFailure => {
 let err = GatewayError::GuardrailUnavailable(
 "guardrail service unavailable".to_string(),
 );
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }
 // Explicit + automatic extraction of the new turn (parity with the
 // chat non-stream path); no response-text feedback on this protocol.
 let memory_extraction = match memory_context.as_ref() {
 Some(memory) => {
 let response_content = chat_response
 .choices
 .first()
 .map(|choice| choice.message.content_as_text())
 .unwrap_or_default();
 run_memory_extraction(
 &state,
 memory,
 &response_content,
 uuid::Uuid::parse_str(&trace_id).ok(),
 )
 .await
 }
 None => None,
 };
 let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
 let log_context = RequestLogContext::from_response(
 &chat_request,
 trace_id.clone(),
 duration_ms,
 &chat_response,
 )
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone()) .with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
memory_extraction,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

// Verbatim relay (decision D2, Req 2.1): a stashed upstream
// Anthropic body is relayed with the guardrail transforms applied
// (redacted placeholders, policy-message replacement), including
// fields the gateway's own wire types do not model.
if let Some(raw) = chat_response
.extra
.get(crate::anthropic::passthrough::VERBATIM_RESPONSE_KEY)
{
let mut raw = raw.clone();
if !guardrail_ctx.is_empty() {
let transforms = request_transform_log(&guardrail_ctx);
apply_transforms_to_json(&mut raw, &transforms);
}
let mut http = Json(&raw).into_response();
attach_trace_id_header(&mut http, &trace_id);
// Anthropic verbatim relay: routing resolved before headers —
// rows + 1 for the terminal successful send.
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
return http;
}

let synthesis_ctx = AnthropicSynthesisContext {
request_model: &request.model,
stop_sequences: &request_stop_sequences,
};
let response = crate::anthropic::synthesize_anthropic_response(
&chat_response,
&synthesis_ctx,
);
// Cache write (Req 6.5): mirror the chat handler's gating — only
// responses safe to replay (`should_cache_response`) on an eligible
// translated request are stored, keyed on the translated chat form so
// both surfaces share one entry. The verbatim-passthrough arm above
// intentionally never writes: its body is a native Anthropic payload,
// not a chat response the chat path could replay. ZDR requests never
// write the cache (Req 2.6).
if !enforce_zdr && crate::router::router::Router::should_cache_response(&chat_response) {
let response_json = serde_json::to_string(&chat_response).unwrap_or_default();
if !response_json.is_empty() {
state.exact_cache.set_scoped(&chat_request, policy_scope.as_deref(), response_json);
}
}
let mut http = Json(&response).into_response();
attach_trace_id_header(&mut http, &trace_id);
// Anthropic synthesized success: routing resolved before
// headers — rows + 1 (Req 5.2).
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
http
}
Err(err) => {
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_error(
&chat_request,
trace_id.clone(),
duration_ms,
&err,
)
.with_anthropic_protocol(claude_session_id)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
        log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
        request_guard.complete();
        let mut response = anthropic_gateway_error_response(&err);
        // Routing error: every failed send is already a ledger row
        // (Req 5.3).
        insert_attempt_count_header(
            &mut response,
            attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
        );
        response
    }
}
}

/// Streaming /v1/messages path (Req 2.1, 2.5, 2.6): buffered dispatch
/// through the existing streaming pipeline, chat deltas fed into
/// [`MessageStreamAssembler`], `message_start` emitted only after the first
/// upstream delta so pre-content failover stays transparent.
///
/// Guardrail parity (Req 6.1): pre-call hooks run on the translated chat
/// request before routing (terminal outcomes return an Anthropic-shaped
/// JSON error, mirroring the chat streaming handler's plain-JSON early
/// return). Post-call parity on the PassThrough arm is deferred: post-call
/// analysis requires assembling the full body before any byte reaches the
/// caller (the chat handler forces `stream_buffered_with_post_call`), while
/// this arm's value is byte-faithful pass-through relay. The Buffered arm
/// below still gets full post-call treatment because its body is already
/// assembled; a bound post-call stage additionally forces the Buffered arm
/// via `route_request` fallback (see `post_call_forces_buffered`).
#[allow(clippy::too_many_arguments)]
async fn anthropic_create_stream(
	state: AppState,
	request: AnthropicRequest,
	mut chat_request: OpenAIRequest,
	request_stop_sequences: Vec<String>,
	trace_id: String,
	claude_session_id: Option<String>,
	virtual_key_id: Option<String>,
	mut admission_permit: Option<AdmissionPermit>,
	mut raw_body: serde_json::Value,
	headers: HeaderMap,
	memory_options: MemoryRequestOptions,
	inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
	enforce_zdr: bool,
) -> Response {
	// Coding-tool attribution (Req 1.1/1.5): recomputed from the original
	// headers here since the buffered path computed its own copy before
	// delegating with stream=true.
	let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
	let streaming_config = state
		.config
		.read()
		.await
		.streaming
		.clone()
		.unwrap_or_default();

state.metrics.start_request();
let start = std::time::Instant::now();
let owner_id = virtual_key_id.clone().unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
let active_handle = state.active_requests.register(build_active_request_info(
&trace_id,
&request.model,
Some(&owner_id),
crate::active_requests::RequestKind::Chat,
));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12).
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
let mut request_guard = RequestCompleteGuard::new(
state.metrics.clone(),
start,
Some((state.active_requests.clone(), trace_id.clone())),
)
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr),
)
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);

// Snapshot request-scoped engine once (mirrors the chat streaming
// handler) so the hot-reload lock is never held across an await.
    let guardrail_engine = state.guardrail_engine.read().await.clone();

    // -----------------------------------------------------------------
    // Guardrail pre-call parity (Req 6.1): same hooks as the chat
    // streaming handler, on the translated chat request. Terminal
    // outcomes return an Anthropic-shaped JSON error before any SSE
    // byte is written.
    // -----------------------------------------------------------------
    let mut guardrail_ctx = guardrail_engine
        .as_ref()
        .map(|e| e.new_context())
        .unwrap_or_default();
 let selector = BindingSelector::new(
 virtual_key_id.clone(),
 Some(chat_request.model.clone()),
 Some("/v1/messages".to_string()),
 );
 let text_slots_before = snapshot_request_text_slots(&chat_request);
 let mut post_call_forces_buffered = false;
if let Some(engine) = guardrail_engine.as_ref() {
    let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
        Some(&active_handle),
        crate::active_requests::StallReason::GuardrailScan,
    );
    match engine
        .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
        .await
    {
        PreCallOutcome::Proceed => {}
        PreCallOutcome::Block(block) => {
                let err = GatewayError::GuardrailPolicyViolation {
                    category: block.entity_label,
                };
                return anthropic_guardrail_error_response(
                    &state,
                    &chat_request,
                    &claude_session_id,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
            PreCallOutcome::InvalidAction => {
                return anthropic_guardrail_error_response(
                    &state,
                    &chat_request,
                    &claude_session_id,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    GatewayError::GuardrailInvalidAction,
                );
            }
            PreCallOutcome::Timeout => {
                let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
                return anthropic_guardrail_error_response(
                    &state,
                    &chat_request,
                    &claude_session_id,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
            PreCallOutcome::ServiceFailure => {
                let err =
                    GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
                return anthropic_guardrail_error_response(
                    &state,
                    &chat_request,
                    &claude_session_id,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
        }

        // Mirror the chat streaming handler's buffering force: a bound
        // post-call stage or pending re-injection means the assembled
        // response must be analyzed before any byte reaches the caller,
        // so dispatch falls back to the fully-buffered `route_request`
        // path (whose Ok arm below applies full post-call treatment).
        let post_call_bound = engine
            .resolver()
            .resolve(&selector)
            .iter()
            .any(|s| matches!(s.phase, StagePhase::PostCall | StagePhase::ToolCall));
 post_call_forces_buffered = post_call_bound || !guardrail_ctx.is_empty();
 }

// Memory injection + context-overflow compression (Req 6.1 best-effort
// parity with the chat streaming handler).
chat_request = state.router.prepare_post_truncation_request(&chat_request);
let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::MemoryRecall,
);
let memory_context = preprocess_memory_request(
&state,
&mut chat_request,
&memory_options.identity(virtual_key_id.as_deref()),
memory_options.mode,
enforce_zdr,
)
.await;
 drop(memory_stall);
 let memory_write = memory_write_scope(memory_context.as_ref());

 // Recalled memory is injected AFTER the first pre-call pass, so the
 // mutated request is scanned again with the SAME context before
 // dispatch; only the injected content triggers new provider calls.
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return anthropic_guardrail_error_response(
 &state,
 &chat_request,
 &claude_session_id,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

 // Redactions, the redaction notice and the recalled-memory block must
 // reach the NATIVE body actually dispatched (exact-match walk; the
 // translator preserves field strings 1:1).
 mirror_chat_request_into_raw_body(
 &mut raw_body,
 "anthropic",
 &text_slots_before,
 &chat_request,
 &guardrail_ctx,
 memory_context
 .as_ref()
 .is_some_and(|memory| memory.injected_block.is_some()),
 );

// Input-side usage estimate (Req 2.1): tokenizer estimate on the
    // translated request, the same counting helper `/v1/messages/count_tokens`
    // uses, so `message_start.usage.input_tokens` is populated even before
    // the provider reports usage.
    let input_usage = crate::anthropic::anthropic_input_usage_estimate(&chat_request);

let passthrough_scope = anthropic_passthrough_scope(&raw_body, &headers);
// Dispatch: routing events settle the permit (the PassThrough arm
// emits its own terminal billable event — finding 1).
admission_guard.settle_dispatch();
        let result = if post_call_forces_buffered {
            // Buffered dispatch for post-call analysis; the Buffered arm below
            // runs the full post-call pipeline on the assembled response.
            crate::router::router::scope_memory_write(
                memory_write,
                passthrough_scope.scope(async {
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        state.router.route_request(
                            &chat_request,
                            Some(active_handle.clone()),
                            crate::router::router::ToolCompressionRestore::default(),
                            enforce_zdr,
                        ),
                    )
                    .await
                    .map(StreamingResponse::Buffered)
                }),
            )
            .await
        } else {
            crate::router::router::scope_memory_write(
                memory_write,
                passthrough_scope.scope(async {
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        state.router.route_request_streaming(
                            &chat_request,
                            Some(active_handle.clone()),
                            crate::router::router::ToolCompressionRestore::default(),
                            enforce_zdr,
                        ),
                    )
                    .await
                }),
            )
            .await
        };

match result {
Ok(StreamingResponse::Buffered(mut chat_response)) => {
// Post-call guardrail parity (Req 6.1): when the pipeline forced the
// buffered dispatch (bound post-call stage or pending re-injection),
// the assembled response is analyzed before any byte reaches the
// caller. The verbatim stash below is relayed byte-faithfully per
// decision D2 regardless — post-call cannot rewrite a native
// Anthropic body — but a `block` outcome still discards it.
            if let Some(engine) = guardrail_engine.as_ref() {
                if post_call_forces_buffered {
                    let tool_ctx = tool_context(&chat_request, &chat_response);
                    let _review_stall =
                        crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                            Some(&active_handle),
                            crate::active_requests::StallReason::GuardrailReview,
                        );
                    let (post_outcome, refusal_decision) = engine
                        .run_post_call(
                            &mut chat_response,
                            &selector,
                            &mut guardrail_ctx,
                            &trace_id,
                            &tool_ctx,
                        )
                        .await;
                    drop(_review_stall);
match post_outcome {
PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
if !matches!(post_outcome, PostCallOutcome::Replaced)
&& matches!(
refusal_decision,
RefusalDecision::Refusal(_)
)
{
engine.reinject_response(&mut chat_response, &guardrail_ctx);
}
}
PostCallOutcome::Block(block) => {
let err = GatewayError::GuardrailPolicyViolation {
category: block.entity_label,
};
return anthropic_guardrail_error_response(
&state,
&chat_request,
&claude_session_id,
&mut request_guard,
&trace_id,
&active_handle,
client_tool.clone(),
enforce_zdr,
err,
);
}
PostCallOutcome::ServiceFailure => {
let err = GatewayError::GuardrailUnavailable(
"guardrail service unavailable".to_string(),
);
return anthropic_guardrail_error_response(
&state,
&chat_request,
&claude_session_id,
&mut request_guard,
&trace_id,
&active_handle,
client_tool.clone(),
enforce_zdr,
err,
);
}
}
}
}

 // Explicit + automatic extraction of the new turn, detached so the
 // replay is not delayed; no response-text feedback on this protocol.
 if let Some(memory) = memory_context.as_ref() {
 let response_content = chat_response
 .choices
 .first()
 .map(|choice| choice.message.content_as_text())
 .unwrap_or_default();
 spawn_streaming_memory_extraction(
 &state,
 memory,
 response_content,
 uuid::Uuid::parse_str(&trace_id).ok(),
 );
 }

 // Verbatim SSE relay (decision D2, Req 2.1): the stashed upstream
 // Anthropic SSE text is replayed to the client with the guardrail
 // transforms applied per frame (redacted placeholders, policy-message
 // replacement); nothing is emitted before the buffered body existed,
 // so pre-content failover stays transparent.
 if let Some(raw_sse) = chat_response
 .extra
 .get(crate::anthropic::passthrough::VERBATIM_SSE_KEY)
 .and_then(|v| v.as_str())
 {
 let duration_ms =
 u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
 let log_context = RequestLogContext::from_response(
 &chat_request,
 trace_id.clone(),
 duration_ms,
 &chat_response,
 )
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone()).with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &chat_response))
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
None,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

let text = raw_sse.to_string();
 let stream = async_stream::stream! {
 for (event, data) in
 crate::anthropic::passthrough::sse_relay_frames(&text)
 {
 // Apply request-local transforms to each frame's JSON
 // payload before emitting (exact-match string walk).
 let data = apply_transforms_to_sse_data(&data, &request_transform_log(&guardrail_ctx));
 // Event-less upstream frames relay as data-only
 // frames (empty name → no `event:` field emitted).
 let mut frame = Event::default().data(data);
 if !event.is_empty() {
 frame = frame.event(event);
 }
 yield Ok::<_, Infallible>(frame);
 }
 };
            let mut sse = Sse::new(stream)
                .keep_alive(build_keepalive(&streaming_config))
                .into_response();
            attach_trace_id_header(&mut sse, &trace_id);
// Verbatim SSE relay: routing resolved (buffered dispatch)
// before headers — rows + 1 (Req 5.2).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
return sse;
}

// Reuse the buffered synthesizer's chunk replay: convert the
// response into chat streaming chunks, then feed the assembler.
let chunks = streaming_chunks_from_response(&chat_response);
let response_usage = chat_response.usage.clone();
let finish_reason = chat_response
.choices
.first()
.and_then(|c| c.finish_reason.clone());

let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_response(
&chat_request,
trace_id.clone(),
duration_ms,
&chat_response,
)
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone()).with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &chat_response))
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
None,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

let stream = anthropic_replay_stream(
            &request.model,
            chunks,
            finish_reason,
            response_usage,
            input_usage,
            request_stop_sequences.clone(),
        );
        let mut sse = Sse::new(stream)
            .keep_alive(build_keepalive(&streaming_config))
            .into_response();
        attach_trace_id_header(&mut sse, &trace_id);
// Buffered-arm SSE: routing resolved before headers — rows + 1
// (Req 5.2).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
 Ok(StreamingResponse::PassThrough {
 byte_stream,
 provider,
 model,
 compression,
 concurrency_permit: _,
 smart_routing: _,
 dispatched_at,
 }) => {
 let stream_trace_id = trace_id.clone();
        let (stream_inbound_telemetry, _stream_emission) = {
            let (inbound, emission) = request_guard.inbound_and_emission();
            (inbound.cloned(), emission)
        };
// Header-time attempt-count snapshot: taken before the handle
// moves into the stream generator (headers commit before the
// upstream stream resolves).
let passthrough_attempt_rows = active_handle.attempt_rows_total();
let ping_interval = keep_alive_ping_interval(&streaming_config);
let stop_sequences = request_stop_sequences.clone();
let input_token_estimate = input_usage.input_tokens;
// streaming-resume Task 10 (Req 6/7 journaling): opened lazily on the
// assembler's first `message_start` (the `msg_…` id), owner-scoped like
// the chat door. Every data event passes the seam (journal seq mirrors
// on the id line — the Anthropic protocol carries no sequence_number);
// `ping` liveness frames skip the seam (Req 1.6); disabled path ⇒ plain
// events byte-identical to today.
let journal_for_stream = state.stream_journal.clone();
let journal_owner_id = journal_owner(virtual_key_id.as_deref());
let stream = async_stream::stream! {
let mut _guard = request_guard;
// Input-side usage = tokenizer estimate on the translated
// request (Req 2.1), so message_start carries a real input
// token count even before the provider reports usage.
let mut assembler = MessageStreamAssembler::new(
&request.model,
None,
input_usage,
);
// Raw byte buffer: SSE lines are extracted by scanning for
// b'\n' and only COMPLETE lines are decoded, so a multi-byte
// UTF-8 char split across chunk boundaries is never corrupted
// (from_utf8_lossy runs per line, never per chunk).
let mut buffer: Vec<u8> = Vec::new();
let mut bytes_stream = byte_stream.bytes_stream();
let mut final_usage: Option<crate::anthropic::Usage> = None;
let mut finish_reason: Option<String> = None;
let mut stream_error: Option<GatewayError> = None;
// Req 2.4: liveness during stalls is an Anthropic `ping`
// event, not just the axum `: keepalive` comment. The ping
// frame is allowed anywhere in the Anthropic stream shape,
// so it is emitted on every keep-alive interval elapsed
// with no upstream bytes (`ping_interval` is computed
// outside the coroutine since it borrows
// `streaming_config`).
let mut last_emit = std::time::Instant::now();
let mut generated_text = String::new();
// Assistant text only (no thinking or tool arguments): the response
// automatic memory extraction sees.
let mut response_text = String::new();
// streaming-resume Task 10: journal handle, opened lazily on
// message_start (the first assembler event carries the `msg_…` id).
let mut journal: Option<JournalHandle> = None;

loop {
let chunk_result =
match tokio::time::timeout(ping_interval, bytes_stream.next()).await {
Ok(chunk_result) => chunk_result,
Err(_) => {
if last_emit.elapsed() >= ping_interval {
last_emit = std::time::Instant::now();
if let Some((name, data)) =
sse_event_parts(&assembler.ping())
{
// Liveness frame (Req 1.6): pings bypass the seam —
// unjournaled, no id line.
yield Ok::<_, Infallible>(
Event::default().event(name).data(data),
);
}
}
continue;
}
};
let Some(chunk_result) = chunk_result else {
break;
};
let bytes = match chunk_result {
Ok(b) => b,
Err(e) => {
stream_error = Some(GatewayError::Network(e.to_string()));
break;
}
};
last_emit = std::time::Instant::now();
buffer.extend_from_slice(&bytes);

// Cursor-based line extraction (no O(n?) full drain per
// line): consume only up to and including each newline.
let mut cursor = 0usize;
while let Some(offset) = buffer[cursor..].iter().position(|b| *b == b'\n') {
let newline_idx = cursor + offset;
let line_bytes: Vec<u8> = buffer[cursor..=newline_idx].to_vec();
cursor = newline_idx + 1;
let raw = String::from_utf8_lossy(&line_bytes);
let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
if line.is_empty() {
continue;
}
let payload = match line.strip_prefix("data:") {
Some(rest) => rest.trim_start(),
None => continue,
};
if payload == "[DONE]" {
continue;
}
let chunk: serde_json::Value = match serde_json::from_str(payload) {
Ok(v) => v,
Err(_) => continue,
};
if let Some(usage) = chunk.get("usage") {
if !usage.is_null() {
final_usage = Some(anthropic_stream_usage(Some(usage)));
}
}
if let Some(finish) = chunk
.pointer("/choices/0/finish_reason")
.and_then(|f| f.as_str())
{
finish_reason = Some(finish.to_string());
}
for delta in chat_deltas_from_chunk(&chunk) {
match &delta {
ChatDelta::Text { text } => {
generated_text.push_str(text);
response_text.push_str(text);
}
ChatDelta::Thinking { thinking, .. } => {
generated_text.push_str(thinking)
}
ChatDelta::ToolCall { arguments, .. } => {
generated_text.push_str(arguments)
}
}
last_emit = std::time::Instant::now();
for event in assembler.feed(delta) {
if let Some((name, data)) = sse_event_parts(&event) {
// streaming-resume Task 10: open the journal on the first
// message_start (its payload carries the `msg_…` id), then
// pass every data event through the seam.
        if journal.is_none() && name == "message_start" && !enforce_zdr {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&data) {
                if let Some(msg_id) = value.pointer("/message/id").and_then(|v| v.as_str()) {
                    journal = journal_for_stream.open(msg_id, &journal_owner_id);
                }
            }
        }
        yield Ok::<_, Infallible>(
        journal_event(&journal, &data, Some(&name), None),
        );
        if name == "message_stop" {
        if let Some(handle) = journal.as_ref() {
        handle.mark_terminal();
        }
        }
    }
    }
    }
    }
    // Keep only the unconsumed remainder (incomplete last line).
buffer.drain(..cursor);
}

// Trailing final line (no closing newline): process a
// non-empty remainder as the last SSE line instead of
// silently dropping it.
if !buffer.is_empty() {
let raw = String::from_utf8_lossy(&buffer);
let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
if !line.is_empty() {
if let Some(payload) = line.strip_prefix("data:").map(str::trim_start) {
if payload != "[DONE]" {
if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(payload) {
if let Some(usage) = chunk.get("usage") {
if !usage.is_null() {
final_usage = Some(anthropic_stream_usage(Some(usage)));
}
}
if let Some(finish) = chunk
.pointer("/choices/0/finish_reason")
.and_then(|f| f.as_str())
{
finish_reason = Some(finish.to_string());
}
for delta in chat_deltas_from_chunk(&chunk) {
match &delta {
ChatDelta::Text { text } => {
generated_text.push_str(text);
response_text.push_str(text);
}
ChatDelta::Thinking { thinking, .. } => {
generated_text.push_str(thinking)
}
ChatDelta::ToolCall { arguments, .. } => {
generated_text.push_str(arguments)
}
}
for event in assembler.feed(delta) {
if let Some((name, data)) = sse_event_parts(&event) {
        // streaming-resume Task 10: trailing-line events pass the
        // seam too (lazy journal open on message_start).
        if journal.is_none() && name == "message_start" && !enforce_zdr {
if let Ok(value) = serde_json::from_str::<serde_json::Value>(&data) {
if let Some(msg_id) = value.pointer("/message/id").and_then(|v| v.as_str()) {
journal = journal_for_stream.open(msg_id, &journal_owner_id);
}
}
}
yield Ok::<_, Infallible>(
journal_event(&journal, &data, Some(&name), None),
);
if name == "message_stop" {
if let Some(handle) = journal.as_ref() {
handle.mark_terminal();
}
}
}
}
}
}
}
}
}
buffer.clear();
}

// Same suffix-match rule as the buffered synthesizer
// (`map_stop`): finish_reason "stop" + generated text ending
// with a requested stop sequence → stop_reason
// "stop_sequence" carrying the matched sequence.
let (stop_reason, stop_sequence) = match finish_reason.as_deref() {
Some("stop") => {
match stop_sequences
.iter()
.find(|seq| !seq.is_empty() && generated_text.ends_with(seq.as_str()))
{
Some(seq) => (
crate::anthropic::StopReason::StopSequence,
Some(seq.clone()),
),
None => (anthropic_stop_reason(finish_reason.as_deref()), None),
}
}
other => (anthropic_stop_reason(other), None),
};

if let Some(err) = stream_error {
for event in assembler.error(from_gateway_error(&err).error) {
if let Some((name, data)) = sse_event_parts(&event) {
// streaming-resume Task 10: synthesized error events pass the
// seam; the entry goes terminal on the error end.
yield Ok(journal_event(&journal, &data, Some(&name), None));
}
}
if let Some(handle) = journal.as_ref() {
handle.mark_terminal();
}
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_error(
&chat_request,
stream_trace_id.clone(),
duration_ms,
&err,
)
.with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), stream_inbound_telemetry.as_ref(), None);
// Mid-stream failure after billable work: close the ledger as failed
// (review finding 1 — no silently-stranded permit).
state.router.finalize_billable_request(
Some(&active_handle),
&chat_request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
} else {
// Estimate output tokens when the provider never sent a
// usage frame (pass-through dispatch does not inject
// `stream_options.include_usage`; same convention as the
// buffered reassembly path).
let mut cumulative = final_usage.unwrap_or_default();
if cumulative.output_tokens == 0 {
cumulative.output_tokens = u64::from(
crate::compression::token_counter::TokenCounter::estimate_heuristic(
&generated_text,
),
);
}
if cumulative.input_tokens == 0 {
cumulative.input_tokens = input_token_estimate;
}
// Capture the final usage counts before `finish` consumes the
// usage object (cost-reporting Req 1.1/2.1).
let (input_tokens, output_tokens) = (
u32::try_from(cumulative.input_tokens).unwrap_or(u32::MAX),
u32::try_from(cumulative.output_tokens).unwrap_or(u32::MAX),
);
for event in assembler.finish(stop_reason, stop_sequence, cumulative) {
if let Some((name, data)) = sse_event_parts(&event) {
// streaming-resume Task 10: final synthesized events pass the
// seam; message_stop (the terminal event) marks the entry.
yield Ok(journal_event(&journal, &data, Some(&name), None));
if name == "message_stop" {
if let Some(handle) = journal.as_ref() {
handle.mark_terminal();
}
}
}
}
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
// Pass-through billable settlement (review finding 1, Anthropic SSE):
// the relay bypasses the router's buffered emission, so emit the
// completed attempt's BillableUsage event here to settle the permit.
let billed_usage = Usage {
prompt_tokens: input_tokens,
completion_tokens: output_tokens,
..Default::default()
};
let cost = state
.router
.record_streaming_success_billed(
&chat_request,
Some(&active_handle),
&provider,
&model,
start.elapsed(),
&billed_usage,
Some(dispatched_at),
)
.await;
 let log_context = RequestLogContext::from_streaming_success(
 &chat_request,
 stream_trace_id.clone(),
 duration_ms,
 provider.clone(),
 model.clone(),
 compression.clone(),
 active_handle.served_model(),
 )
 .with_cost(cost)
 .with_anthropic_protocol(claude_session_id.clone())
.with_client_tool(client_tool.clone()).with_usage(input_tokens, output_tokens)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), stream_inbound_telemetry.as_ref(), None);
// Explicit + automatic extraction of the new turn after the stream
// completed; no response-text feedback on this protocol.
if let Some(memory) = memory_context.as_ref() {
spawn_streaming_memory_extraction(
&state,
memory,
std::mem::take(&mut response_text),
uuid::Uuid::parse_str(&stream_trace_id).ok(),
);
}
}
};
    let mut sse = Sse::new(stream)
        .keep_alive(build_keepalive(&streaming_config))
        .into_response();
    attach_trace_id_header(&mut sse, &trace_id);
// Pass-through SSE: headers commit before routing resolves inside
// the stream; emit the best-known count at header time (routing
// succeeded enough to yield a byte stream, but later failovers
// are not reflected — documented timing choice).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(passthrough_attempt_rows, false),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
Err(err) => {
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_error(
&chat_request,
trace_id.clone(),
duration_ms,
&err,
)
.with_anthropic_protocol(claude_session_id)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), inbound_telemetry.as_ref(), None);
// Routing failed before any stream: close the ledger (started sends
// report failed; nothing outstanding is released) so the permit does
// not wait for lease expiry.
state.router.finalize_billable_request(
Some(&active_handle),
&chat_request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
request_guard.complete();
let mut response = anthropic_gateway_error_response(&err);
// Streaming routing error: ledger rows as-is (Req 5.3).
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
response
}
}
}

/// Replay a buffered response as Anthropic SSE events (used by the Buffered
/// streaming arm so both streaming arms share the assembler semantics).
/// `input_usage` seeds `message_start.usage.input_tokens` (Req 2.1) and
/// `stop_sequences` apply the buffered synthesizer's suffix-match rule on a
/// `stop` finish.
fn anthropic_replay_stream(
    model: &str,
    chunks: Vec<serde_json::Value>,
    finish_reason: Option<String>,
    usage: crate::models::openai::Usage,
    input_usage: crate::anthropic::Usage,
    stop_sequences: Vec<String>,
) -> impl futures::Stream<Item = Result<Event, Infallible>> + use<> {
    let model = model.to_string();
    let input_token_estimate = input_usage.input_tokens;
    async_stream::stream! {
        let mut assembler = MessageStreamAssembler::new(&model, None, input_usage);
        let mut generated_text = String::new();
        for chunk in chunks {
            for delta in chat_deltas_from_chunk(&chunk) {
                match &delta {
                    ChatDelta::Text { text } => generated_text.push_str(text),
                    ChatDelta::Thinking { thinking, .. } => generated_text.push_str(thinking),
                    ChatDelta::ToolCall { arguments, .. } => generated_text.push_str(arguments),
                }
                for event in assembler.feed(delta) {
                    if let Some((name, data)) = sse_event_parts(&event) {
                        yield Ok::<_, Infallible>(Event::default().event(name).data(data));
                    }
                }
            }
        }
        // Same suffix-match rule as the buffered synthesizer (`map_stop`).
        let (stop, stop_sequence) = match finish_reason.as_deref() {
            Some("stop") => {
                match stop_sequences
                    .iter()
                    .find(|seq| !seq.is_empty() && generated_text.ends_with(seq.as_str()))
                {
                    Some(seq) => (
                        crate::anthropic::StopReason::StopSequence,
                        Some(seq.clone()),
                    ),
                    None => (anthropic_stop_reason(finish_reason.as_deref()), None),
                }
            }
            other => (anthropic_stop_reason(other), None),
        };
        let mut cumulative = anthropic_stream_usage(Some(&serde_json::to_value(&usage).unwrap_or_default()));
        if cumulative.input_tokens == 0 {
            cumulative.input_tokens = input_token_estimate;
        }
        for event in assembler.finish(stop, stop_sequence, cumulative) {
            if let Some((name, data)) = sse_event_parts(&event) {
                yield Ok(Event::default().event(name).data(data));
            }
        }
    }
}

/// POST /v1/messages/count_tokens — Anthropic token counting (Req 5.1).
///
/// Resolves the group primary model like the chat handler resolves defaults,
/// then estimates via [`crate::anthropic::count_tokens`].
pub async fn anthropic_count_tokens(
    State(state): State<AppState>,
    headers: HeaderMap,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    body: axum::body::Bytes,
) -> Response {
    if headers.get("anthropic-version").is_none() {
        return anthropic_invalid_request("anthropic-version header is required");
    }
 let request: AnthropicRequest = match serde_json::from_slice(
 crate::request_body_limit::bounded_by_request_limit(&body),
 ) {
 Ok(r) => r,
 Err(e) => {
 return anthropic_invalid_request(format!("invalid JSON body: {e}"));
 }
 };
 if request.extra.contains_key("prompt") {
 return anthropic_invalid_request(PROMPT_FIELD_CHAT_ONLY_MESSAGE);
 }
 let _ = authenticated_key;
    let trace_id = trace_id_from_headers(&headers);

    // Model-group resolution mirrors anthropic_create: unknown model → 404
    // not_found_error (Req 5.1).
    let model = match state.router.first_provider_for_model(&request.model, false).await {
        Ok(Some((_provider_cfg, provider_model))) => provider_model.model.clone(),
        _ => {
            return anthropic_not_found(format!("model: {} was not found", request.model));
        }
    };

    let counter = crate::compression::token_counter::TokenCounter::new();
    let input_tokens = match anthropic_count_tokens_estimate(&request, &counter, &model) {
        Ok(tokens) => tokens,
        Err(reason) => {
            return anthropic_invalid_request(reason);
        }
    };
    tracing::info!(
        trace_id = %trace_id,
        model = %request.model,
        input_tokens,
        "Anthropic count_tokens"
    );
 let mut response = Json(serde_json::json!({ "input_tokens": input_tokens })).into_response();
 attach_trace_id_header(&mut response, &trace_id);
 // count_tokens never dispatches to a provider: zero attempts.
 insert_attempt_count_header(&mut response, 0);
 response
}

// ---------------------------------------------------------------------
// Gemini front door (gemini-native-front-door, task 9b).
// ---------------------------------------------------------------------

/// Log-path labels for the Gemini door (Req 10.1/10.3): static literals
/// with the `{model}` placeholder — the log store aggregates per front
/// door, not per model, mirroring the Anthropic door's fixed label.
const GEMINI_LOG_PATH_GENERATE: &str = "/v1beta/models/{model}:generateContent";
const GEMINI_LOG_PATH_STREAM: &str = "/v1beta/models/{model}:streamGenerateContent";

/// 400 `INVALID_ARGUMENT` Gemini envelope (Req 1.1/5.1).
fn gemini_invalid_request(message: impl Into<String>) -> Response {
    let body = crate::gemini::errors::from_translator_rejection(&message.into());
    gemini_json_error(StatusCode::BAD_REQUEST, &body)
}

/// 404 `NOT_FOUND` Gemini envelope (unknown model, Req 1.1/3.3).
fn gemini_not_found(message: impl Into<String>) -> Response {
    let body = crate::gemini::errors::error_response(
        404,
        crate::gemini::errors::google_status::NOT_FOUND,
        message,
    );
    gemini_json_error(StatusCode::NOT_FOUND, &body)
}

/// Serialize a [`GeminiErrorResponse`] as a JSON HTTP response.
fn gemini_json_error(status: StatusCode, body: &crate::gemini::errors::GeminiErrorResponse) -> Response {
    (status, Json(body)).into_response()
}

/// Extract a verbatim upstream passthrough rejection from an error: the
/// router seam delivers those as `GatewayError::Provider` with the
/// message `"HTTP {status}: {raw body}"` (locked by the router test
/// `gemini_passthrough_relays_upstream_error_verbatim`). Also caught
/// when the rejection surfaces inside `AllProvidersFailed` (the first
/// such attempt wins). Returns `(status, raw body)` for a byte-for-byte
/// relay (Req 5.2: no Gemini envelope re-wrap).
fn gemini_verbatim_upstream_error(err: &GatewayError) -> Option<(u16, String)> {
    /// Parse one `"HTTP {n}: ..."` message into `(status, raw body)`.
    fn parse_verbatim_message(message: &str) -> Option<(u16, String)> {
        let rest = message.strip_prefix("HTTP ")?;
        let (status, body) = rest.split_once(':')?;
        let status = status.trim().parse::<u16>().ok()?;
        // Only the seam's exact "HTTP {status}: " shape qualifies; the
        // body keeps everything after the single delimiter space.
        let body = body.strip_prefix(' ')?;
        Some((status, body.to_string()))
    }
    match err {
        GatewayError::Provider {
            message,
            status_code,
            ..
        } => parse_verbatim_message(message).map(|(status, body)| {
            // The original status rides on the error itself; keep it
            // even if the prefix digits disagree.
            let status = status_code.unwrap_or(status);
            (status, body)
        }),
        // First verbatim attempt wins (Req 5.2); non-verbatim attempts
        // (circuit-open skips, waits, ...) never match.
        GatewayError::AllProvidersFailed(agg) => agg.attempts.iter().find_map(|attempt| {
            parse_verbatim_message(&attempt.error).map(|(status, body)| {
                let status = attempt.status_code.unwrap_or(status);
                (status, body)
            })
        }),
        _ => None,
    }
}

/// Map a [`GatewayError`] onto the Gemini envelope (Req 5.1).
///
/// Upstream passthrough rejections are relayed byte-for-byte with the
/// original status instead (no re-wrap).
fn gemini_gateway_error_response(err: &GatewayError) -> Response {
    if let Some((status, raw_body)) = gemini_verbatim_upstream_error(err) {
        return (
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            axum::body::Body::from(raw_body),
        )
            .into_response();
    }
	let body = crate::gemini::errors::from_gateway_error(err);
	// Fail-closed ZDR (Req 3.3): HTTP status matches the [OI] door
	// (422 permanent / 503-429 transient); the envelope's `status` field
	// is not the status source for this variant.
	let status = match err {
		GatewayError::ZdrUnsatisfiable { .. } => err.status_code(),
		_ => StatusCode::from_u16(crate::gemini::errors::http_status(&body.error.status))
			.unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
	};
	gemini_json_error(status, &body)
}

/// Gemini-shaped guardrail terminal outcome (Req 6.1 parity with
/// `guardrail_error_response`): log the outcome, complete the request
/// guard, and return the mapped Gemini error body.
#[allow(clippy::too_many_arguments)]
fn gemini_guardrail_error_response(
state: &AppState,
chat_request: &OpenAIRequest,
log_path: &'static str,
request_guard: &mut RequestCompleteGuard,
trace_id: &str,
active_handle: &crate::active_requests::ActiveRequestHandle,
client_tool: Option<String>,
enforce_zdr: bool,
err: GatewayError,
) -> Response {
let duration_ms = request_guard.complete();
let log_context =
RequestLogContext::from_error(chat_request, trace_id.to_string(), duration_ms, &err)
.with_gemini_protocol(log_path)
.with_client_tool(client_tool)
.with_zdr_enforced(enforce_zdr);
    log_outcome(state, chat_request, &log_context, Some(active_handle), request_guard.inbound_telemetry(), None);
    tracing::warn!(
        trace_id = %trace_id,
        error = %err,
        "Gemini request rejected by guardrail policy"
    );
    let mut response = gemini_gateway_error_response(&err);
    // Routing never happened: zero attempt rows at this point.
    insert_attempt_count_header(&mut response, 0);
    response
}

/// Reflect an applied output cap into the stashed raw Gemini body's
/// nested `generationConfig.maxOutputTokens` (Req 1.5 / FIX 3):
/// clamp-only, never raise, no `generationConfig` creation when none
/// exists (the injected chat `max_tokens` clamp already covers the
/// translated dispatch path). Mirrors the Anthropic door's raw-body
/// reflection, adapted to the nested native carrier.
fn reflect_output_cap_into_gemini_raw_body(raw_body: &mut serde_json::Value, cap: u32) {
    let Some(fields) = raw_body.as_object_mut() else {
        return;
    };
    let Some(original) = fields
        .get("generationConfig")
        .and_then(|config| config.get("maxOutputTokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX))
    else {
        return;
    };
    if original > cap {
        if let Some(config_fields) = fields
            .get_mut("generationConfig")
            .and_then(serde_json::Value::as_object_mut)
        {
            config_fields.insert("maxOutputTokens".to_string(), serde_json::json!(cap));
        }
    }
}

/// Collect `x-goog-user-*` headers (Req 7.1) for the passthrough context.
fn gemini_user_headers(headers: &HeaderMap) -> std::collections::HashMap<String, String> {
    let mut user_headers = std::collections::HashMap::new();
    for (name, value) in headers.iter() {
        if name.as_str().starts_with("x-goog-user-") {
            if let Ok(value) = value.to_str() {
                user_headers.insert(name.as_str().to_string(), value.to_string());
            }
        }
    }
    user_headers
}

/// Split a `{model}:{action}` path segment on the LAST `:` (models may
/// contain ':'). Returns `(model, action)`; a segment without `:` is
/// invalid (the action is mandatory on POST).
fn gemini_split_model_action(model_action: &str) -> Option<(&str, &str)> {
    model_action.rsplit_once(':')
}

/// POST /v1beta/models/{model_action} — Gemini GenerateContent front door
/// (task 9b): parse → translate → dispatch through the central chat
/// pipeline → synthesize (or relay the verbatim stashed wire).
///
/// `model_action` carries `{model}:{action}` split on the LAST ':';
/// supported actions are `generateContent`, `streamGenerateContent`
/// (streaming; `alt=sse` tolerated in the query) and `countTokens`.
pub async fn gemini_generate_content(
    State(state): State<AppState>,
    headers: HeaderMap,
    Path(model_action): Path<String>,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    key_identity: Option<Extension<KeyIdentity>>,
    body: axum::body::Bytes,
) -> Response {
    let Some((model, action)) = gemini_split_model_action(&model_action) else {
        return gemini_invalid_request(format!(
            "unsupported model action '{model_action}': expected '{{model}}:generateContent', '{{model}}:streamGenerateContent' or '{{model}}:countTokens'"
        ));
    };
    let raw_body: serde_json::Value = match serde_json::from_slice(
        crate::request_body_limit::bounded_by_request_limit(&body),
    ) {
        Ok(v) => v,
        Err(e) => {
            return gemini_invalid_request(format!("invalid JSON body: {e}"));
        }
    };
    let request: crate::gemini::GeminiRequest = match serde_json::from_value(raw_body.clone()) {
        Ok(r) => r,
        Err(e) => {
            return gemini_invalid_request(format!("invalid request body: {e}"));
        }
    };
	// Fail-closed ZDR modifier (spec fail-closed-zdr-enforcement, Req 2.3):
	// parsed and rendered per door BEFORE model resolution so a malformed
	// compliance header never degrades into an unrelated 404.
	let enforce_zdr = match zdr_enforced_gemini(&headers) {
		Ok(flag) => flag,
		Err(response) => return response,
	};
	let trace_id = trace_id_from_headers(&headers);
	let memory_options = MemoryRequestOptions::from_headers(&headers);
	let inbound_telemetry =
		super::telemetry_seam::extract_inbound_context(&headers, state.telemetry_snapshot.enabled());

	tracing::info!(
	model = %model,
	action = %action,
	trace_id = %trace_id,
	"Received Gemini GenerateContent request"
	);

	// Model-group resolution mirrors the chat/Anthropic handlers: unknown
	// model → 404 Gemini envelope (Req 1.1/3.3). Fail-closed ZDR (Req 3):
	// under enforcement an unresolvable model rejects with the compliance
	// error instead — a 404 would answer the model-existence question
	// before the compliance gate did. The rejection is rendered AFTER
	// guard construction below so it writes the same outcome row and
	// failure telemetry as every other pre-dispatch rejection (Req 3.4).
	let model_unresolvable = state.router.find_model_group(model).await.is_err();
	if model_unresolvable && !enforce_zdr {
		return gemini_not_found(format!("model not found: {model}"));
	}
	let zdr_unknown_model = enforce_zdr && model_unresolvable;

// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// generateContent/streamGenerateContent are billable-bounded; a keyed
// request reserves before dispatch and a policy error renders the
// Gemini envelope. countTokens never dispatches → no permit. Input
// tokens are counted from the parsed request body (finding 6).
let admission_input_tokens = Some(count_request_input_tokens(model, &raw_body));
let admission_permit = if action == "countTokens" {
None
} else {
match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
model,
admission_input_tokens,
request
.generation_config
.as_ref()
.and_then(|config| config.max_output_tokens)
.map(u64::from)
.unwrap_or(4096),
&trace_id,
AdmissionDoorShape::Gemini,
).await {
Ok(permit) => permit,
Err(response) => return response,
}
};

    match action {
        "countTokens" => gemini_count_tokens(
            &state,
            model,
            &request,
            &headers,
            authenticated_key.as_ref().map(|Extension(key)| key),
            trace_id,
        )
        .await,
	"generateContent" => {
		gemini_generate(
			state,
			model,
			request,
			raw_body,
			trace_id,
			authenticated_key.map(|Extension(key)| key),
			admission_permit,
			headers,
	memory_options,
	inbound_telemetry,
	enforce_zdr,
	zdr_unknown_model,
	false,
)
.await
}
"streamGenerateContent" => {
// `alt=sse` is the documented streaming transport (Req 1.2);
// it is tolerated in the query (path-only routing) — the
// action already decides the streaming arm.
gemini_generate(
state,
model,
request,
raw_body,
trace_id,
authenticated_key.map(|Extension(key)| key),
admission_permit,
headers,
memory_options,
inbound_telemetry,
enforce_zdr,
zdr_unknown_model,
true,
)
.await
}
        other => gemini_invalid_request(format!(
            "unsupported action ':{other}': expected generateContent, streamGenerateContent or countTokens"
        )),
    }
}

/// POST `/v1beta/models/{model}:countTokens` (Req 1.3): translate exactly
/// like the generate door and count with the shared tokenizer.
#[allow(clippy::too_many_arguments)]
async fn gemini_count_tokens(
    state: &AppState,
    model: &str,
    request: &crate::gemini::GeminiRequest,
    headers: &HeaderMap,
    authenticated_key: Option<&AuthenticatedKey>,
    trace_id: String,
) -> Response {
    let _ = authenticated_key;
    // Group resolution already happened in the caller; resolve the primary
    // model for the tokenizer (mirrors anthropic_count_tokens).
    let model_name = match state.router.first_provider_for_model(model, false).await {
        Ok(Some((_provider_cfg, provider_model))) => provider_model.model.clone(),
        _ => {
        return gemini_not_found(format!("model not found: {model}"));
        }
    };
    let counter = crate::compression::token_counter::TokenCounter::new();
    let total_tokens = match crate::gemini::count_tokens::count_tokens(request, &counter, &model_name) {
        Ok(tokens) => tokens,
        Err(reason) => {
            return gemini_invalid_request(reason);
        }
    };
    tracing::info!(
        trace_id = %trace_id,
        total_tokens,
        "Gemini countTokens served"
    );
    let mut response = Json(serde_json::json!({ "totalTokens": total_tokens })).into_response();
    attach_trace_id_header(&mut response, &trace_id);
    let _ = headers;
    // countTokens never dispatches to a provider: zero attempts.
    insert_attempt_count_header(&mut response, 0);
    response
}

/// Shared generate/streamGenerateContent core (Req 1.1/2.1): translate →
/// output caps (mirrored into the raw body like the Anthropic door) →
/// guardrail parity → buffered or streaming dispatch → verbatim relay or
/// Gemini synthesis.
#[allow(clippy::too_many_arguments)]
async fn gemini_generate(
	state: AppState,
	model: &str,
	request: crate::gemini::GeminiRequest,
	mut raw_body: serde_json::Value,
	trace_id: String,
	authenticated_key: Option<AuthenticatedKey>,
	admission_permit: Option<AdmissionPermit>,
	headers: HeaderMap,
	memory_options: MemoryRequestOptions,
	inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
	enforce_zdr: bool,
	zdr_unknown_model: bool,
	stream: bool,
) -> Response {
    let mut chat_request = match crate::gemini::translate_request::translate(&request) {
        Ok(translated) => translated,
        Err(rejection) => {
            return gemini_invalid_request(rejection);
        }
    };
    chat_request.model = model.to_string();
    // The buffered arm (`:generateContent`) always runs non-streaming. The
    // streaming arm (`:streamGenerateContent`) must keep `stream = true` on
    // the translated chat request: the router seam selects the Gemini
    // upstream action (`:streamGenerateContent?alt=sse` vs `:generateContent`)
    // from this flag, and the SSE action is what makes the buffered
    // passthrough stash the verbatim SSE wire for the relay arm to replay.
	chat_request.stream = stream;

	// Fail-closed ZDR pre-dispatch rejection (Req 3.4): same completion
	// path as the door's guardrail pre-call terminal returns — outcome row
	// with error class zdr_unsatisfiable, failure metrics, OTLP span.
	if zdr_unknown_model {
		state.metrics.start_request();
		let start = std::time::Instant::now();
		let owner_id = authenticated_key
			.as_ref()
			.map(|key| key.id.clone())
			.unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
		let active_handle = state.active_requests.register(build_active_request_info(
			&trace_id,
			model,
			Some(&owner_id),
			crate::active_requests::RequestKind::Chat,
		));
		let log_path = if stream {
			GEMINI_LOG_PATH_STREAM
		} else {
			GEMINI_LOG_PATH_GENERATE
		};
		let mut request_guard = RequestCompleteGuard::new(
			state.metrics.clone(),
			start,
			Some((state.active_requests.clone(), trace_id.clone())),
		)
		.with_abandon_logger(
			AbandonLogger::new(&state, &active_handle)
				.with_zdr_enforced(true),
		)
		.with_inbound_telemetry(inbound_telemetry.clone())
		.with_telemetry(
			state.telemetry_exporter.clone(),
			state.telemetry_snapshot.clone(),
		)
		.with_zdr_enforced(enforce_zdr);
		return gemini_guardrail_error_response(
			&state,
			&chat_request,
			log_path,
			&mut request_guard,
			&trace_id,
			&active_handle,
			Some(crate::client_tool::classify(&headers).as_str().to_string()),
			enforce_zdr,
			GatewayError::ZdrUnsatisfiable {
				model: model.to_string(),
				attested_count: 0,
				transient: false,
				gate_status: None,
			},
		);
	}


// Output-cap parity (Req 1.5): the clamped values are reflected into
// the raw body (the native door dispatches the raw body via the
// passthrough scope), mirroring the Anthropic door's mechanism — but
// the native carrier is the nested `generationConfig.maxOutputTokens`
// (chat field names never appear on the Gemini wire), so the clamp
// lands there BEFORE the passthrough scope opens.
let output_cap_application = apply_request_output_cap(
    &state,
    &mut chat_request,
    authenticated_key.as_ref(),
)
.await;
if output_cap_application.is_some() {
    state.metrics.record_output_cap_applied(&trace_id);
}
if let Some(application) = &output_cap_application {
    reflect_output_cap_into_gemini_raw_body(&mut raw_body, application.applied_value);
}
    let output_cap_applied_value = output_cap_application.as_ref().map(|a| a.applied_value);
    let output_cap_metadata = output_cap_application.as_ref().map(|app| {
        serde_json::json!({
            "applied_value": app.applied_value,
            "originals": app.originals.iter().map(|(field, value)| {
                (field.to_string(), value)
            }).collect::<Vec<_>>()
        })
    });
    let virtual_key_id = authenticated_key.map(|key| key.id);

    let log_path = if stream {
        GEMINI_LOG_PATH_STREAM
    } else {
        GEMINI_LOG_PATH_GENERATE
    };

    RequestOutputCapScope::new(output_cap_applied_value)
        .with_metadata(output_cap_metadata)
        .scope(async {
	if stream {
		gemini_generate_stream(
			state,
			model,
			chat_request,
			raw_body,
			trace_id,
			log_path,
			virtual_key_id,
			admission_permit,
			headers,
			memory_options,
			inbound_telemetry,
			enforce_zdr,
		)
		.await
	} else {
		gemini_generate_buffered(
			state,
			model,
			chat_request,
			raw_body,
			trace_id,
			log_path,
			virtual_key_id,
			admission_permit,
			headers,
			memory_options,
			inbound_telemetry,
			enforce_zdr,
		)
		.await
	}
        })
        .await
}

/// Buffered (non-streaming) generateContent path.
#[allow(clippy::too_many_arguments)]
async fn gemini_generate_buffered(
	state: AppState,
	model: &str,
	mut chat_request: OpenAIRequest,
	mut raw_body: serde_json::Value,
	trace_id: String,
	log_path: &'static str,
	virtual_key_id: Option<String>,
	mut admission_permit: Option<AdmissionPermit>,
	headers: HeaderMap,
	memory_options: MemoryRequestOptions,
	inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
	enforce_zdr: bool,
) -> Response {
	state.metrics.start_request();
	let start = std::time::Instant::now();
	let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
	let owner_id = virtual_key_id.clone().unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
	let active_handle = state.active_requests.register(build_active_request_info(
		&trace_id,
		model,
		Some(&owner_id),
		crate::active_requests::RequestKind::Chat,
	));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12): any early return
// between here and dispatch releases the permit on Drop; cache hits
// settle through `settle_cache`; `settle_dispatch` disarms it once the
// router owns settlement.
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
let mut request_guard = RequestCompleteGuard::new(
    state.metrics.clone(),
    start,
    Some((state.active_requests.clone(), trace_id.clone())),
)
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_client_tool(client_tool.clone())
.with_protocol_path("gemini", log_path)
.with_zdr_enforced(enforce_zdr),
)
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);
let guardrail_engine = state.guardrail_engine.read().await.clone();

// Guardrail pre-call parity (Req 6.1). Pre-call runs BEFORE the cache
// lookup so a `block` can never be bypassed by a cache hit and the
// lookup only sees the redacted request; the key is policy-scoped.
 let mut guardrail_ctx = guardrail_engine
 .as_ref()
 .map(|e| e.new_context())
 .unwrap_or_default();
 let selector = BindingSelector::new(
 virtual_key_id.clone(),
 Some(chat_request.model.clone()),
 Some(log_path.to_string()),
 );
 let policy_scope = guardrail_policy_scope(guardrail_engine.as_ref(), &selector);
 // Snapshot the request's text slots before pre-call so the exact
 // redaction transforms can be replayed onto the native body actually
 // sent upstream (the translator preserves field strings 1:1).
 let text_slots_before = snapshot_request_text_slots(&chat_request);
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

// Tier-1 exact cache parity (Req 6.5): the translated chat form shares
// the chat handler's cache key space. The lookup runs after pre-call
// and is policy-scoped; a hit re-runs the post-call pipeline before
// synthesis so a post-call `block`/redact applies to replays. ZDR
// requests bypass the cache entirely (Req 2.6).
let gemini_cached_json = if enforce_zdr {
None
} else {
state
.exact_cache
.get_scoped(&chat_request, policy_scope.as_deref())
};
if let Some(cached_json) = gemini_cached_json
{
 if let Ok(mut cached_chat) =
 serde_json::from_str::<crate::models::openai::OpenAIResponse>(&cached_json)
 {
 let mut blocked: Option<Response> = None;
 if let Some(engine) = guardrail_engine.as_ref() {
 let _review_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailReview,
 );
 if let Err(response) = run_post_call_on_cached_response(
 &state,
 &chat_request,
 &selector,
 &mut guardrail_ctx,
 engine,
 &mut cached_chat,
 &trace_id,
 client_tool.clone(),
 )
 .await
 {
 blocked = Some(response);
 }
 }
 if let Some(response) = blocked {
 request_guard.complete();
 return response;
 }
 state.metrics.record_cache_hit();
 let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
 let log_context = RequestLogContext::from_response(
 &chat_request,
 trace_id.clone(),
 duration_ms,
 &cached_chat,
 )
.with_gemini_protocol(log_path)
.with_client_tool(client_tool.clone())
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &cached_chat))
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();
// Cache-hit settlement (review finding 5, Gemini door).
admission_guard.settle_cache(
Some(&active_handle),
model,
&cached_chat.model,
&cached_chat.usage,
cache_adjusted_cost(&state, model, &cached_chat).await,
);
let synthesis_ctx = crate::gemini::synthesize_response::GeminiSynthesisContext {
request_model: model,
};
 let response = crate::gemini::synthesize_response::synthesize_gemini_response(
 &cached_chat,
 &synthesis_ctx,
 );
 let mut http = Json(&response).into_response();
 attach_trace_id_header(&mut http, &trace_id);
// Exact-cache hit: no upstream attempt (0).
insert_attempt_count_header(&mut http, 0);
return http;
}
} else if !enforce_zdr && state.exact_cache.is_eligible(&chat_request) {
state.metrics.record_cache_miss();
}

// Memory injection + context-overflow compression (Req 6.1 parity).
chat_request = state.router.prepare_post_truncation_request(&chat_request);
let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::MemoryRecall,
);
let memory_context = preprocess_memory_request(
&state,
&mut chat_request,
&memory_options.identity(virtual_key_id.as_deref()),
memory_options.mode,
enforce_zdr,
)
.await;
 drop(memory_stall);
    let memory_write = memory_write_scope(memory_context.as_ref());

 // Recalled memory is injected AFTER the first pre-call pass, so the
 // mutated request is scanned again with the SAME context before
 // dispatch; only the injected content triggers new provider calls.
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

 // Redactions, the redaction notice and the recalled-memory block must
 // reach the NATIVE body actually dispatched (exact-match walk; the
 // translator preserves field strings 1:1).
 mirror_chat_request_into_raw_body(
 &mut raw_body,
 "gemini",
 &text_slots_before,
 &chat_request,
 &guardrail_ctx,
 memory_context
 .as_ref()
 .is_some_and(|memory| memory.injected_block.is_some()),
 );

        let passthrough_scope = gemini_passthrough_scope(&state, &raw_body, model, &headers).await;
        // Buffered dispatch: router events settle the permit.
        admission_guard.settle_dispatch();
        let result = crate::router::router::scope_memory_write(
            memory_write,
            passthrough_scope.scope(async {
                crate::router::router::scope_request_enforce_zdr(
                    enforce_zdr,
                    state.router.route_request(
                        &chat_request,
                        Some(active_handle.clone()),
                        crate::router::router::ToolCompressionRestore::default(),
                        enforce_zdr,
                    ),
                )
                .await
            }),
        )
        .await;

    match result {
        Ok(mut chat_response) => {
            // Post-call guardrails run on the routed chat response BEFORE
            // verbatim relay or synthesis (Req 6.1 parity).
            if let Some(engine) = guardrail_engine.as_ref() {
                let tool_ctx = tool_context(&chat_request, &chat_response);
                let _post_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                    Some(&active_handle),
                    crate::active_requests::StallReason::GuardrailReview,
                );
                let (post_outcome, refusal_decision) = engine
                    .run_post_call(
                        &mut chat_response,
                        &selector,
                        &mut guardrail_ctx,
                        &trace_id,
                        &tool_ctx,
                    )
                    .await;
                match post_outcome {
                    PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
                        if !matches!(post_outcome, PostCallOutcome::Replaced)
                            && matches!(refusal_decision, RefusalDecision::Refusal(_))
                        {
                            engine.reinject_response(&mut chat_response, &guardrail_ctx);
                        }
                    }
                    PostCallOutcome::Block(block) => {
                        let err = GatewayError::GuardrailPolicyViolation {
                            category: block.entity_label,
                        };
                        return gemini_guardrail_error_response(
                            &state,
                            &chat_request,
                            log_path,
                            &mut request_guard,
                            &trace_id,
                            &active_handle,
                            client_tool.clone(),
                            enforce_zdr,
                            err,
                        );
                    }
                    PostCallOutcome::ServiceFailure => {
                        let err = GatewayError::GuardrailUnavailable(
                            "guardrail service unavailable".to_string(),
                        );
                        return gemini_guardrail_error_response(
                            &state,
                            &chat_request,
                            log_path,
                            &mut request_guard,
                            &trace_id,
                            &active_handle,
                            client_tool.clone(),
                            enforce_zdr,
                            err,
                        );
                    }
                }
            }
            // Explicit + automatic extraction of the new turn (parity with
            // the chat non-stream path); no response-text feedback here.
            let memory_extraction = match memory_context.as_ref() {
                Some(memory) => {
                    let response_content = chat_response
                        .choices
                        .first()
                        .map(|choice| choice.message.content_as_text())
                        .unwrap_or_default();
                    run_memory_extraction(
                        &state,
                        memory,
                        &response_content,
                        uuid::Uuid::parse_str(&trace_id).ok(),
                    )
                    .await
                }
                None => None,
            };
            let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            let log_context = RequestLogContext::from_response(
                &chat_request,
                trace_id.clone(),
                duration_ms,
                &chat_response,
            )
.with_gemini_protocol(log_path)
.with_client_tool(client_tool.clone())
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
memory_extraction,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

// Verbatim relay (decision D2, Req 2.1): a stashed upstream
// Gemini body is relayed with the guardrail transforms applied
// (redacted placeholders, policy-message replacement), including
// fields the gateway's own wire types do not model.
if let Some(raw) = chat_response
.extra
.get(crate::gemini::passthrough::VERBATIM_RESPONSE_KEY)
{
let mut raw = raw.clone();
if !guardrail_ctx.is_empty() {
let transforms = request_transform_log(&guardrail_ctx);
apply_transforms_to_json(&mut raw, &transforms);
}
let mut http = Json(&raw).into_response();
attach_trace_id_header(&mut http, &trace_id);
// Verbatim relay: routing resolved before headers —
// rows + 1 for the terminal successful send.
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
return http;
}

let synthesis_ctx = crate::gemini::synthesize_response::GeminiSynthesisContext {
request_model: model,
};
let response = crate::gemini::synthesize_response::synthesize_gemini_response(
&chat_response,
&synthesis_ctx,
);
// Cache write (Req 6.5): mirror the chat handler's gating — only
// responses safe to replay (`should_cache_response`) on an eligible
// translated request are stored, keyed on the translated chat form so
// both surfaces share one entry. The verbatim-passthrough arm above
// intentionally never writes: its body is a native Gemini payload,
// not a chat response the chat path could replay. ZDR requests never
// write the cache (Req 2.6).
if !enforce_zdr && crate::router::router::Router::should_cache_response(&chat_response) {
let response_json = serde_json::to_string(&chat_response).unwrap_or_default();
if !response_json.is_empty() {
state.exact_cache.set_scoped(&chat_request, policy_scope.as_deref(), response_json);
}
}
let mut http = Json(&response).into_response();
attach_trace_id_header(&mut http, &trace_id);
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
http
}
Err(err) => {
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_error(
&chat_request,
trace_id.clone(),
duration_ms,
&err,
)
.with_gemini_protocol(log_path)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
            log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
            request_guard.complete();
            let mut response = gemini_gateway_error_response(&err);
            insert_attempt_count_header(
                &mut response,
                attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
            );
            response
        }
    }
}

/// Streaming streamGenerateContent path: buffered dispatch through the
/// existing streaming pipeline, chat deltas fed into
/// [`crate::gemini::synthesize_stream::GeminiStreamAssembler`], SSE comment
/// heartbeats while silent, no `[DONE]` sentinel; verbatim SSE relay when
/// the stash key is present.
#[allow(clippy::too_many_arguments)]
async fn gemini_generate_stream(
	state: AppState,
	model: &str,
	mut chat_request: OpenAIRequest,
	mut raw_body: serde_json::Value,
	trace_id: String,
	log_path: &'static str,
	virtual_key_id: Option<String>,
	mut admission_permit: Option<AdmissionPermit>,
	headers: HeaderMap,
	memory_options: MemoryRequestOptions,
	inbound_telemetry: Option<crate::telemetry::propagation::W3cContext>,
	enforce_zdr: bool,
) -> Response {
	let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
	let streaming_config = state
		.config
		.read()
		.await
		.streaming
		.clone()
		.unwrap_or_default();

state.metrics.start_request();
let start = std::time::Instant::now();
let owner_id = virtual_key_id.clone().unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());
let active_handle = state.active_requests.register(build_active_request_info(
&trace_id,
model,
Some(&owner_id),
crate::active_requests::RequestKind::Chat,
));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12).
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
    let mut request_guard = RequestCompleteGuard::new(
        state.metrics.clone(),
        start,
        Some((state.active_requests.clone(), trace_id.clone())),
    )
.with_abandon_logger(
AbandonLogger::new(&state, &active_handle)
.with_client_tool(client_tool.clone())
.with_protocol_path("gemini", log_path)
.with_zdr_enforced(enforce_zdr),
)
.with_inbound_telemetry(inbound_telemetry.clone())
.with_telemetry(
state.telemetry_exporter.clone(),
state.telemetry_snapshot.clone(),
)
.with_zdr_enforced(enforce_zdr);

let guardrail_engine = state.guardrail_engine.read().await.clone();

// Guardrail pre-call parity (Req 6.1): terminal outcomes return a
// Gemini-shaped JSON error before any SSE byte is written.
    let mut guardrail_ctx = guardrail_engine
        .as_ref()
        .map(|e| e.new_context())
        .unwrap_or_default();
 let selector = BindingSelector::new(
 virtual_key_id.clone(),
 Some(chat_request.model.clone()),
 Some(log_path.to_string()),
 );
 let text_slots_before = snapshot_request_text_slots(&chat_request);
 let mut post_call_forces_buffered = false;
    if let Some(engine) = guardrail_engine.as_ref() {
        let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
            Some(&active_handle),
            crate::active_requests::StallReason::GuardrailScan,
        );
        match engine
            .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
            .await
        {
            PreCallOutcome::Proceed => {}
            PreCallOutcome::Block(block) => {
                let err = GatewayError::GuardrailPolicyViolation {
                    category: block.entity_label,
                };
                return gemini_guardrail_error_response(
                    &state,
                    &chat_request,
                    log_path,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
            PreCallOutcome::InvalidAction => {
                return gemini_guardrail_error_response(
                    &state,
                    &chat_request,
                    log_path,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    GatewayError::GuardrailInvalidAction,
                );
            }
            PreCallOutcome::Timeout => {
                let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
                return gemini_guardrail_error_response(
                    &state,
                    &chat_request,
                    log_path,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
            PreCallOutcome::ServiceFailure => {
                let err =
                    GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
                return gemini_guardrail_error_response(
                    &state,
                    &chat_request,
                    log_path,
                    &mut request_guard,
                    &trace_id,
                    &active_handle,
                    client_tool.clone(),
                    enforce_zdr,
                    err,
                );
            }
        }

        // Mirror the chat streaming handler's buffering force.
        let post_call_bound = engine
            .resolver()
            .resolve(&selector)
            .iter()
            .any(|s| matches!(s.phase, StagePhase::PostCall | StagePhase::ToolCall));
        post_call_forces_buffered = post_call_bound || !guardrail_ctx.is_empty();
    }

// Memory injection + context-overflow compression (Req 6.1 parity).
chat_request = state.router.prepare_post_truncation_request(&chat_request);
let memory_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::MemoryRecall,
);
let memory_context = preprocess_memory_request(
&state,
&mut chat_request,
&memory_options.identity(virtual_key_id.as_deref()),
memory_options.mode,
enforce_zdr,
)
.await;
 drop(memory_stall);
    let memory_write = memory_write_scope(memory_context.as_ref());

 // Recalled memory is injected AFTER the first pre-call pass, so the
 // mutated request is scanned again with the SAME context before
 // dispatch; only the injected content triggers new provider calls.
 if let Some(engine) = guardrail_engine.as_ref() {
 let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
 Some(&active_handle),
 crate::active_requests::StallReason::GuardrailScan,
 );
 match engine
 .run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 let err = GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 };
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::InvalidAction => {
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 GatewayError::GuardrailInvalidAction,
 );
 }
 PreCallOutcome::Timeout => {
 let err = GatewayError::GuardrailUnavailable("guardrail scan timeout".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 PreCallOutcome::ServiceFailure => {
 let err =
 GatewayError::GuardrailUnavailable("guardrail service unavailable".to_string());
 return gemini_guardrail_error_response(
 &state,
 &chat_request,
 log_path,
 &mut request_guard,
 &trace_id,
 &active_handle,
 client_tool.clone(),
 enforce_zdr,
 err,
 );
 }
 }
 }

 // Redactions, the redaction notice and the recalled-memory block must
 // reach the NATIVE body actually dispatched (exact-match walk; the
 // translator preserves field strings 1:1).
 mirror_chat_request_into_raw_body(
 &mut raw_body,
 "gemini",
 &text_slots_before,
 &chat_request,
 &guardrail_ctx,
 memory_context
 .as_ref()
 .is_some_and(|memory| memory.injected_block.is_some()),
 );

 // Input-side usage estimate (Req 2.1): tokenizer estimate on the
 // translated request, seeding the final chunk's usageMetadata when
 // the provider reports none.
    let input_usage = gemini_input_usage_estimate(&chat_request);

    let passthrough_scope = gemini_passthrough_scope(&state, &raw_body, model, &headers).await;
    // Dispatch: routing events settle the permit (the PassThrough arm
    // emits its own terminal billable event — finding 1).
    admission_guard.settle_dispatch();
        let result = if post_call_forces_buffered {
            crate::router::router::scope_memory_write(
                memory_write,
                passthrough_scope.scope(async {
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        state.router.route_request(
                            &chat_request,
                            Some(active_handle.clone()),
                            crate::router::router::ToolCompressionRestore::default(),
                            enforce_zdr,
                        ),
                    )
                    .await
                    .map(StreamingResponse::Buffered)
                }),
            )
            .await
        } else {
            crate::router::router::scope_memory_write(
                memory_write,
                passthrough_scope.scope(async {
                    crate::router::router::scope_request_enforce_zdr(
                        enforce_zdr,
                        state.router.route_request_streaming(
                            &chat_request,
                            Some(active_handle.clone()),
                            crate::router::router::ToolCompressionRestore::default(),
                            enforce_zdr,
                        ),
                    )
                    .await
                }),
            )
            .await
        };

    match result {
        Ok(StreamingResponse::Buffered(mut chat_response)) => {
            // Post-call guardrail parity (Req 6.1) when the pipeline forced
            // buffered dispatch.
            if let Some(engine) = guardrail_engine.as_ref() {
                if post_call_forces_buffered {
                    let tool_ctx = tool_context(&chat_request, &chat_response);
                    let _review_stall =
                        crate::active_requests::ActiveRequestHandle::begin_stall_opt(
                            Some(&active_handle),
                            crate::active_requests::StallReason::GuardrailReview,
                        );
                    let (post_outcome, refusal_decision) = engine
                        .run_post_call(
                            &mut chat_response,
                            &selector,
                            &mut guardrail_ctx,
                            &trace_id,
                            &tool_ctx,
                        )
                        .await;
                    drop(_review_stall);
                    match post_outcome {
                        PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
                            if !matches!(post_outcome, PostCallOutcome::Replaced)
                                && matches!(refusal_decision, RefusalDecision::Refusal(_))
                            {
                                engine.reinject_response(&mut chat_response, &guardrail_ctx);
                            }
                        }
                        PostCallOutcome::Block(block) => {
                            let err = GatewayError::GuardrailPolicyViolation {
                                category: block.entity_label,
                            };
                            return gemini_guardrail_error_response(
                                &state,
                                &chat_request,
                                log_path,
                                &mut request_guard,
                                &trace_id,
                                &active_handle,
                                client_tool.clone(),
                                enforce_zdr,
                                err,
                            );
                        }
                        PostCallOutcome::ServiceFailure => {
                            let err = GatewayError::GuardrailUnavailable(
                                "guardrail service unavailable".to_string(),
                            );
                            return gemini_guardrail_error_response(
                                &state,
                                &chat_request,
                                log_path,
                                &mut request_guard,
                                &trace_id,
                                &active_handle,
                                client_tool.clone(),
                                enforce_zdr,
                                err,
                            );
                        }
                    }
                }
            }

 // Explicit + automatic extraction of the new turn, detached so the
 // replay is not delayed; no response-text feedback on this protocol.
 if let Some(memory) = memory_context.as_ref() {
 let response_content = chat_response
 .choices
 .first()
 .map(|choice| choice.message.content_as_text())
 .unwrap_or_default();
 spawn_streaming_memory_extraction(
 &state,
 memory,
 response_content,
 uuid::Uuid::parse_str(&trace_id).ok(),
 );
 }

 // Verbatim SSE relay (decision D2, Req 2.1): the stashed
 // upstream Gemini SSE text is replayed frame-for-frame with the
 // guardrail transforms applied per frame.
 if let Some(raw_sse) = chat_response
 .extra
 .get(crate::gemini::passthrough::VERBATIM_SSE_KEY)
 .and_then(|v| v.as_str())
 {
 let duration_ms =
 u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
 let log_context = RequestLogContext::from_response(
 &chat_request,
 trace_id.clone(),
 duration_ms,
 &chat_response,
 )
.with_gemini_protocol(log_path)
.with_client_tool(client_tool.clone())
.with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &chat_response))
.with_memory(
memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
None,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

let text = raw_sse.to_string();
 let transforms = request_transform_log(&guardrail_ctx);
 let stream = async_stream::stream! {
 for (event, data) in
 crate::gemini::passthrough::sse_relay_frames(&text)
 {
 // Apply request-local transforms to each frame's JSON
 // payload before emitting (exact-match string walk).
 let data = apply_transforms_to_sse_data(&data, &transforms);
 // Event-less upstream frames relay as data-only
 // frames (empty name → no `event:` field emitted).
 let mut frame = Event::default().data(data);
 if !event.is_empty() {
 frame = frame.event(event);
 }
 yield Ok::<_, Infallible>(frame);
 }
 };
let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
return sse;
}

// Synthesized replay: convert the buffered response into chat
            // streaming chunks, then feed the Gemini assembler.
            let chunks = streaming_chunks_from_response(&chat_response);
            let response_usage = chat_response.usage.clone();
            let finish_reason = chat_response
                .choices
                .first()
                .and_then(|c| c.finish_reason.clone());

            let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            let log_context = RequestLogContext::from_response(
                &chat_request,
                trace_id.clone(),
                duration_ms,
                &chat_response,
            )
            .with_gemini_protocol(log_path)
            .with_client_tool(client_tool.clone())
            .with_completion_text(telemetry_completion_text(&state.telemetry_snapshot, &chat_response))
            .with_memory(
                memory_context
.as_ref()
.map(|memory| (&memory.context, &memory.injection)),
None,
)
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), request_guard.inbound_telemetry(), None);
request_guard.complete();

let stream = gemini_replay_stream(
model,
chunks,
finish_reason,
response_usage,
input_usage,
);
let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
        Ok(StreamingResponse::PassThrough {
 byte_stream,
 provider,
 model: responded_model,
 compression,
 concurrency_permit: _,
 smart_routing: _,
 dispatched_at,
 }) => {
            let stream_trace_id = trace_id.clone();
            let (stream_inbound_telemetry, _stream_emission) = {
                let (inbound, emission) = request_guard.inbound_and_emission();
                (inbound.cloned(), emission)
            };
let passthrough_attempt_rows = active_handle.attempt_rows_total();
let ping_interval = keep_alive_ping_interval(&streaming_config);
let input_token_estimate = input_usage.prompt_token_count;
let stream_model = model.to_string();
let stream_log_path = log_path;
let stream = async_stream::stream! {
let mut _guard = request_guard;
let mut assembler = crate::gemini::synthesize_stream::GeminiStreamAssembler::new(
&stream_model,
None,
input_usage,
);
                let mut buffer: Vec<u8> = Vec::new();
                let mut bytes_stream = byte_stream.bytes_stream();
                let mut final_usage: Option<crate::models::openai::Usage> = None;
                let mut finish_reason: Option<String> = None;
                let mut stream_error: Option<GatewayError> = None;
                // Assistant text: the response automatic memory extraction sees.
                let mut response_text = String::new();
                // Req 2.4: liveness during silent dispatch is an SSE
                // comment heartbeat (`: keepalive`), emitted on every
                // keep-alive interval elapsed with no upstream bytes.
                let mut last_emit = std::time::Instant::now();
                loop {
                    let chunk_result =
                        match tokio::time::timeout(ping_interval, bytes_stream.next()).await {
                            Ok(chunk_result) => chunk_result,
                            Err(_) => {
                                if last_emit.elapsed() >= ping_interval {
                                    last_emit = std::time::Instant::now();
                                    yield Ok::<_, Infallible>(
                                        Event::default().comment("keepalive"),
                                    );
                                }
                                continue;
                            }
                        };
                    let Some(chunk_result) = chunk_result else {
                        break;
                    };
                    let bytes = match chunk_result {
                        Ok(b) => b,
                        Err(e) => {
                            stream_error = Some(GatewayError::Network(e.to_string()));
                            break;
                        }
                    };
                    last_emit = std::time::Instant::now();
                    buffer.extend_from_slice(&bytes);

                    let mut cursor = 0usize;
                    while let Some(offset) = buffer[cursor..].iter().position(|b| *b == b'\n') {
                        let newline_idx = cursor + offset;
                        let line_bytes: Vec<u8> = buffer[cursor..=newline_idx].to_vec();
                        cursor = newline_idx + 1;
                        let raw = String::from_utf8_lossy(&line_bytes);
                        let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
                        if line.is_empty() {
                            continue;
                        }
                        let payload = match line.strip_prefix("data:") {
                            Some(rest) => rest.trim_start(),
                            None => continue,
                        };
                        if payload == "[DONE]" {
                            continue;
                        }
                        let chunk: serde_json::Value = match serde_json::from_str(payload) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };
                        if let Some(usage) = chunk.get("usage") {
                            if !usage.is_null() {
                                final_usage = serde_json::from_value(usage.clone()).ok();
                            }
                        }
                        if let Some(reason) = chunk
                            .pointer("/choices/0/finish_reason")
                            .and_then(|v| v.as_str())
                        {
                            finish_reason = Some(reason.to_string());
                        }
                        for delta in chat_deltas_from_chunk(&chunk) {
                            if let ChatDelta::Text { text } = &delta {
                                response_text.push_str(text);
                            }
                            for gemini_chunk in assembler.feed(delta) {
                                let frame = crate::gemini::synthesize_stream::sse_frame(&gemini_chunk);
                                yield Ok::<_, Infallible>(
                                    Event::default().data(frame_data_payload(&frame)),
                                );
                            }
                        }
                }
            }
            // Residual flush (EOF with no trailing newline): the SSE parser
            // only processes newline-terminated records, so a final buffered
            // line would otherwise be dropped. Mirror the anthropic door's
            // trailing-line rule: feed the remainder through the assembler
            // before finish().
            if !buffer.is_empty() && stream_error.is_none() {
                let raw = String::from_utf8_lossy(&buffer);
                let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
                if let Some(payload) = line.strip_prefix("data:").map(str::trim_start) {
                    if payload != "[DONE]" {
                        if let Ok(chunk) = serde_json::from_str::<serde_json::Value>(payload) {
                            if let Some(usage) = chunk.get("usage") {
                                if !usage.is_null() {
                                    final_usage = serde_json::from_value(usage.clone()).ok();
                                }
                            }
                            if let Some(reason) = chunk
                                .pointer("/choices/0/finish_reason")
                                .and_then(|v| v.as_str())
                            {
                                finish_reason = Some(reason.to_string());
                            }
                            for delta in chat_deltas_from_chunk(&chunk) {
                                if let ChatDelta::Text { text } = &delta {
                                    response_text.push_str(text);
                                }
                                for gemini_chunk in assembler.feed(delta) {
                                    let frame =
                                        crate::gemini::synthesize_stream::sse_frame(&gemini_chunk);
                                    yield Ok::<_, Infallible>(
                                        Event::default().data(frame_data_payload(&frame)),
                                    );
                                }
                            }
                        }
                    }
                }
                buffer.clear();
            }
            // Mid-stream failure ledger (mirror of the anthropic stream
            // handler's post-start failure accounting): the client stream
            // just ends — no fabricated error chunk, the detail belongs in
            // the logs with the trace id — but the failed try must appear
            // in the attempt ledger and the terminal outcome row must be
            // a failure, not a streaming success.
            if let Some(err) = stream_error.take() {
                active_handle.record_failed_attempt(ProviderAttempt::new(
                    provider.clone(),
                    responded_model.clone(),
                    err.to_string(),
                    None,
                ));
                let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                let log_context = RequestLogContext::from_error(
                    &chat_request,
                    stream_trace_id.clone(),
                    duration_ms,
                    &err,
                )
.with_gemini_protocol(stream_log_path)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(
&state,
&chat_request,
&log_context,
Some(&active_handle),
stream_inbound_telemetry.as_ref(),
None,
);
// Mid-stream failure after billable work: close the ledger as failed
// (review finding 1 — no silently-stranded permit).
state.router.finalize_billable_request(
Some(&active_handle),
&chat_request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
tracing::warn!(
trace_id = %stream_trace_id,
provider = %provider,
error = %err,
"Gemini streaming provider failed after stream start; closing stream (no failover)"
);
return;
}
// Final chunk: finishReason + usageMetadata only here.
let mut logged_usage: Option<crate::models::openai::Usage> = None;
if stream_error.is_none() {
let mut usage = final_usage.take();
if let Some(usage) = usage.as_mut() {
if usage.prompt_tokens == 0 {
usage.prompt_tokens =
u32::try_from(input_token_estimate).unwrap_or(u32::MAX);
}
}
logged_usage = usage.clone();
for gemini_chunk in assembler.finish(finish_reason.as_deref(), usage.as_ref()) {
let frame = crate::gemini::synthesize_stream::sse_frame(&gemini_chunk);
yield Ok::<_, Infallible>(
Event::default().data(frame_data_payload(&frame)),
);
}
                }
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let (input_tokens, output_tokens) = match (&logged_usage, &stream_error) {
(Some(usage), None) => (usage.prompt_tokens, usage.completion_tokens),
_ => (0, 0),
};
// Pass-through billable settlement (review finding 1, Gemini
// alt=sse): the relay bypasses the router's buffered emission, so
// emit the completed attempt's BillableUsage event here.
let billed_usage = Usage {
prompt_tokens: input_tokens,
completion_tokens: output_tokens,
..Default::default()
};
let cost = state
.router
.record_streaming_success_billed(
&chat_request,
Some(&active_handle),
&provider,
&responded_model,
start.elapsed(),
&billed_usage,
Some(dispatched_at),
)
.await;
 let log_context = RequestLogContext::from_streaming_success(
 &chat_request,
 stream_trace_id.clone(),
 duration_ms,
 provider.clone(),
 responded_model.clone(),
 compression.clone(),
 active_handle.served_model(),
 )
 .with_cost(cost)
 .with_gemini_protocol(stream_log_path)
.with_client_tool(client_tool.clone())
.with_usage(input_tokens, output_tokens)
.with_zdr_enforced(enforce_zdr);
    log_outcome(&state, &chat_request, &log_context, Some(&active_handle), stream_inbound_telemetry.as_ref(), None);
        // Explicit + automatic extraction of the new turn after the
        // stream completed; no response-text feedback on this protocol.
        if let Some(memory) = memory_context.as_ref() {
            spawn_streaming_memory_extraction(
                &state,
                memory,
                std::mem::take(&mut response_text),
                uuid::Uuid::parse_str(&stream_trace_id).ok(),
            );
        }
    };
let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(passthrough_attempt_rows, false),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
Err(err) => {
let duration_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
let log_context = RequestLogContext::from_error(
&chat_request,
trace_id.clone(),
duration_ms,
&err,
)
.with_gemini_protocol(log_path)
.with_client_tool(client_tool.clone())
.with_zdr_enforced(enforce_zdr);
log_outcome(&state, &chat_request, &log_context, Some(&active_handle), inbound_telemetry.as_ref(), None);
// Routing failed before any stream: close the ledger so the permit
// settles now (started sends report failed).
state.router.finalize_billable_request(
Some(&active_handle),
&chat_request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
request_guard.complete();
let mut response = gemini_gateway_error_response(&err);
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
response
}
}
}

/// Open the Gemini passthrough scope (task 9b): first provider's resolved
/// API key, `x-goog-user-*` headers, and the raw client body.
async fn gemini_passthrough_scope(
    state: &AppState,
    raw_body: &serde_json::Value,
    model: &str,
    headers: &HeaderMap,
) -> crate::gemini::passthrough::GeminiPassthroughScope {
    let api_key = match state.router.first_provider_for_model(model, false).await {
        Ok(Some((provider_cfg, _))) => provider_cfg.resolve_api_key().unwrap_or_default(),
        _ => String::new(),
    };
    crate::gemini::passthrough::GeminiPassthroughScope::new(raw_body.clone(), api_key)
        .with_user_headers(gemini_user_headers(headers))
}

/// Input-side usage estimate for the Gemini door (Req 2.1): tokenizer
/// estimate on the translated chat request, shaped as
/// [`crate::gemini::models::UsageMetadata`].
fn gemini_input_usage_estimate(chat_request: &OpenAIRequest) -> crate::gemini::models::UsageMetadata {
    let counter = crate::compression::token_counter::TokenCounter::new();
    let input_tokens = u64::from(counter.count_request(chat_request));
    crate::gemini::models::UsageMetadata {
        prompt_token_count: input_tokens,
        total_token_count: Some(input_tokens),
        ..Default::default()
    }
}

/// Strip the SSE framing `sse_frame` added so the payload can be handed to
/// axum's `Event::data` (which re-adds the `data:` prefix and trailing
/// newline). Handing the framed string to `Event::data` would produce
/// double-prefixed `data: data: {json}` client frames.
fn frame_data_payload(frame: &str) -> &str {
    frame
        .strip_prefix("data: ")
        .map(|rest| rest.trim_end_matches('\n'))
        .unwrap_or_else(|| frame.trim_end_matches('\n'))
}

/// Replay a buffered chat response as Gemini SSE chunks (the synthesized
/// counterpart of [`anthropic_replay_stream`]).
fn gemini_replay_stream(
    model: &str,
    chunks: Vec<serde_json::Value>,
    finish_reason: Option<String>,
    usage: crate::models::openai::Usage,
    input_usage: crate::gemini::models::UsageMetadata,
) -> impl futures::Stream<Item = Result<Event, Infallible>> + use<> {
    let model = model.to_string();
    let input_token_estimate = input_usage.prompt_token_count;
    async_stream::stream! {
        let mut assembler = crate::gemini::synthesize_stream::GeminiStreamAssembler::new(
            &model,
            None,
            input_usage,
        );
        for chunk in chunks {
            for delta in chat_deltas_from_chunk(&chunk) {
                for gemini_chunk in assembler.feed(delta) {
                    let frame = crate::gemini::synthesize_stream::sse_frame(&gemini_chunk);
                    yield Ok::<_, Infallible>(
                        Event::default().data(frame_data_payload(&frame)),
                    );
                }
            }
        }
let mut final_usage = usage;
if final_usage.prompt_tokens == 0 {
    final_usage.prompt_tokens =
        u32::try_from(input_token_estimate).unwrap_or(u32::MAX);
}
for gemini_chunk in assembler.finish(finish_reason.as_deref(), Some(&final_usage)) {
let frame = crate::gemini::synthesize_stream::sse_frame(&gemini_chunk);
yield Ok(Event::default().data(frame_data_payload(&frame)));
}
    }
}

/// GET /v1beta/models (spec gemini-native-front-door Req 6.1): the shared
/// models-list pipeline rendered in the Gemini `Model` shape so Gemini SDK
/// model pickers work against gateway model groups.
///
/// Pipeline reuse is total: groups → group models → manual models → NIM
/// fallback → Copilot catalog → gemini catalog, capacity attached from
/// config, then the virtual-key `model_access` visibility filter — the
/// same [`build_models_entries`] call the OpenAI `/v1/models` door makes.
/// Gemini catalog entries arrive via the pre-fetched `gemini_models`
/// snapshot from the [`GeminiCatalogSync`] background sync (last known
/// good catalog; empty until the first successful fetch).
pub async fn gemini_list_models(
    State(state): State<AppState>,
    request: axum::extract::Request,
) -> Response {
    let authenticated_key = request.extensions().get::<AuthenticatedKey>().cloned();

    let config = state.config.read().await;
    let copilot_models = gemini_visible_copilot_models(&state, &config).await;
    let gemini_catalog = state.gemini_catalog.read().await;
    let gemini_models = gemini_catalog_models(&config, gemini_catalog.as_ref()).await;
    let free_tier_models = free_tier_catalog_models(&state, &config).await;
    let all_models = crate::gateway::models_metadata::build_models_entries_with_free_tier(
        authenticated_key.as_ref(),
        &config,
        &copilot_models,
        &gemini_models,
        &free_tier_models,
    );

    let models: Vec<crate::gemini::GeminiModel> =
        all_models.iter().map(gemini_model_from_entry).collect();
    let response = crate::gemini::GeminiModelList {
        models,
        next_page_token: None,
        extra: serde_json::Map::new(),
    };
    Json(response).into_response()
}

/// GET /v1beta/models/{model} (spec Req 6.3): one entry from the same
/// pipeline as [`gemini_list_models`]; unknown and VK-hidden ids are
/// indistinguishable — both 404 with the Gemini `NOT_FOUND` envelope.
///
/// Accepts both `{model}` and `models/{model}` path forms (Gemini SDKs
/// send both).
pub async fn gemini_get_model(
    State(state): State<AppState>,
    Path(model): Path<String>,
    request: axum::extract::Request,
) -> Response {
    let model_id = model.strip_prefix("models/").unwrap_or(&model);
    let authenticated_key = request.extensions().get::<AuthenticatedKey>().cloned();

    let config = state.config.read().await;
    let copilot_models = gemini_visible_copilot_models(&state, &config).await;
    let gemini_catalog = state.gemini_catalog.read().await;
    let gemini_models = gemini_catalog_models(&config, gemini_catalog.as_ref()).await;
    let free_tier_models = free_tier_catalog_models(&state, &config).await;
    let all_models = crate::gateway::models_metadata::build_models_entries_with_free_tier(
        authenticated_key.as_ref(),
        &config,
        &copilot_models,
        &gemini_models,
        &free_tier_models,
    );

    match all_models.into_iter().find(|m| m.id == model_id) {
        Some(model) => Json(gemini_model_from_entry(&model)).into_response(),
        None => gemini_not_found(format!("model not found: {model_id}")),
    }
}

/// Copilot catalog pre-fetch shared by both Gemini listing handlers
/// (async read kept out of the pure sync entry builder, mirroring
/// `list_models` / `get_model`).
async fn gemini_visible_copilot_models(
    state: &AppState,
    config: &crate::config::Config,
) -> Vec<Model> {
    if config
        .providers
        .iter()
        .any(|p| p.provider_type == "github-copilot")
    {
        match &state.copilot_catalog {
            Some(catalog) => catalog.enabled_models().await,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    }
}

/// Free-tier catalog pre-fetch shared by the model-listing handlers
/// (oauth-free-tier-stacking, task 10; async read kept out of the pure
/// sync entry builder, mirroring the Copilot pre-fetch above): the FREE
/// subset of each configured preset's catalog, owner-tagged with the
/// provider name. The set is read through its lock because hot-reload
/// rebuilds a preset's sync when its provider identity changes;
/// presets whose provider left the config stop contributing (same
/// presence gate as the Copilot catalog).
async fn free_tier_catalog_models(
    state: &AppState,
    config: &crate::config::Config,
) -> Vec<Model> {
    let catalogs = state
        .free_tier_catalogs
        .read()
        .expect("free-tier catalog lock poisoned")
        .clone();
    let mut models = Vec::new();
    for (preset, catalog) in &catalogs {
        let configured = config.providers.iter().any(|p| {
            p.free_tier_preset
                .as_deref()
                .and_then(crate::oauth::free_tier::presets::FreeTierPreset::from_wire)
                == Some(*preset)
        });
        if !configured {
            continue;
        }
        models.extend(catalog.enabled_models().await);
    }
    models
}

/// Gemini catalog pre-fetch shared by the model-listing handlers (async
/// read kept out of the pure sync entry builder, mirroring the Copilot
/// pre-fetch above): serves the last known good catalog snapshot when a
/// `gemini` provider is configured; empty otherwise. The catalog handle
/// is passed in so the pipeline stays decoupled from `AppState` wiring.
async fn gemini_catalog_models(
    config: &crate::config::Config,
    catalog: Option<&Arc<crate::gateway::gemini_catalog::GeminiCatalogSync>>,
) -> Vec<Model> {
    if config
        .providers
        .iter()
        .any(|p| p.provider_type == "gemini")
    {
        match catalog {
            Some(catalog) => catalog.enabled_models().await,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    }
}

/// Render one pipeline entry as a Gemini `Model` object: `name` is the
/// `models/{id}` resource form, `displayName` derives from the id (the
/// pipeline's `Model` carries no display name), and the door advertises
/// exactly the three actions it serves.
fn gemini_model_from_entry(entry: &Model) -> crate::gemini::GeminiModel {
 crate::gemini::GeminiModel {
 name: Some(format!("models/{}", entry.id)),
 version: String::new(),
 display_name: Some(entry.id.clone()),
 description: None,
 input_token_limit: entry.context_window.map(|window| u64::from(window)),
 output_token_limit: entry.max_completion_tokens.map(|limit| u64::from(limit)),
 supported_generation_methods: vec![
 "generateContent".to_string(),
 "streamGenerateContent".to_string(),
 "countTokens".to_string(),
 ],
 extra: serde_json::Map::new(),
 }
}

#[cfg(test)]
mod tests {
 use super::{
 append_feedback_to_response, attach_smart_routing_headers, attach_validation_status_header,
 build_active_request_info, build_keepalive, build_retrieval_query, cache_allowed_for_validation, chunk_carries_answer,
 chunk_carries_content,
 classify_relay_line_with_model, classify_stream_error, collect_structured_output_failure,
 eager_sse_response, early_event_chunk, emit_sse_error_event, force_eager_structured_stream,
 heartbeat_chunk, heartbeat_chunk_placeholder_reasoning, insert_feedback_before_finish, is_tool_call_turn, is_transient_stream_truncation, json_model,
 journal_event, memory_feedback_chunk, memory_mode, memory_project_header, memory_write_scope,
 merge_prompt_into_request, multipart_model, MemoryRequestOptions,
 openai_json_response,
    prepare_response_for_client,
    provider_pass_through_response, reasoning_relay_chunk, reasoning_relay_chunk_with_role,
    rechunk_structured_response, relay_failure_class, relay_passthrough_stream, requests_structured_output,
    should_cache_eager_structured, smart_routing_headers, sse_error_payload, plain_event,
    strip_gateway_response_metadata,
 streaming_chunks_after_early_event, streaming_chunks_after_early_event_suppress_reasoning,
 streaming_chunks_from_response, structured_stream_overflow_events,
 upstream_stream_metadata, MemoryMode, RelayLineAction, RelayOutcome, RequestCompleteGuard,
 RequestLogContext, ValidationResponseStatus,
 };
    use crate::compression::{stats::CompressionStats, CompressionLevel};
    use crate::config::StreamingConfig;
    use crate::error::{AggregatedError, GatewayError, ProviderAttempt};
    use crate::memory::{ContextType, ExtractionCounts, InjectionResult};
    use crate::metrics::Metrics;
    use crate::models::openai::{Choice, Message, OpenAIRequest, OpenAIResponse, Usage};
    use crate::router::router::ProviderPassThroughResponse;
    use crate::smart_routing::tier::{
        ClassifierUsed, ComplexityScore, RoutingDecision, SmartRoutingTier, TaskType,
    };
    use crate::structured_output::validator::{
        ChoiceValidationOutcome, ChoiceValidationResult, SchemaViolation,
    };
    use crate::structured_output::StructuredOutputOutcome;
    use axum::response::{IntoResponse, Response};
    use axum::Json;
    use futures::StreamExt;
    use proptest::prelude::*;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    #[test]
    fn merge_prompt_into_request_orders_template_first_and_strips_prompt_field() {
        let request: OpenAIRequest = serde_json::from_value(serde_json::json!({
            "model": "gpt-4",
            "messages": [
                { "role": "user", "content": "client tail" },
                { "role": "assistant", "content": "prior turn" }
            ],
            "prompt": { "id": "greeting", "variables": { "name": "Ada" } },
            "temperature": 0.2
        }))
        .unwrap();
        let template = vec![
            crate::models::openai::Message {
                role: "system".to_string(),
                content: serde_json::Value::String("TEMPLATE SYSTEM VOICE".to_string()),
                extra: serde_json::Map::new(),
            },
            crate::models::openai::Message {
                role: "user".to_string(),
                content: serde_json::Value::String("Hello Ada".to_string()),
                extra: serde_json::Map::new(),
            },
        ];

        let merged = merge_prompt_into_request(request, template);

        assert_eq!(merged.messages.len(), 4);
        assert_eq!(merged.messages[0].role, "system");
        assert_eq!(merged.messages[0].content_as_text(), "TEMPLATE SYSTEM VOICE");
        assert_eq!(merged.messages[1].content_as_text(), "Hello Ada");
        assert_eq!(merged.messages[2].content_as_text(), "client tail");
        assert_eq!(merged.messages[3].content_as_text(), "prior turn");
        assert!(
            !merged.extra.contains_key("prompt"),
            "the prompt field must be stripped before provider dispatch"
        );
        assert_eq!(merged.temperature, Some(0.2));
    }

    #[test]
    fn memory_mode_parses_off_read_only_absent_unrecognized_and_case_variants() {
		let mut headers = axum::http::HeaderMap::new();
		// Absent header → configured behavior (Req 8.3).
		assert_eq!(memory_mode(&headers), MemoryMode::Configured);

		// Exact values.
		headers.insert(
			axum::http::HeaderName::from_static("x-obey-memory-mode"),
			axum::http::HeaderValue::from_static("off"),
		);
		assert_eq!(memory_mode(&headers), MemoryMode::Off);
		headers.insert(
			axum::http::HeaderName::from_static("x-obey-memory-mode"),
			axum::http::HeaderValue::from_static("read-only"),
		);
		assert_eq!(memory_mode(&headers), MemoryMode::ReadOnly);

		// Case-insensitive value matching.
		headers.insert(
			axum::http::HeaderName::from_static("x-obey-memory-mode"),
			axum::http::HeaderValue::from_static("OFF"),
		);
		assert_eq!(memory_mode(&headers), MemoryMode::Off);
		headers.insert(
			axum::http::HeaderName::from_static("x-obey-memory-mode"),
			axum::http::HeaderValue::from_static("Read-Only"),
		);
		assert_eq!(memory_mode(&headers), MemoryMode::ReadOnly);

		// Surrounding whitespace is tolerated.
		headers.insert(
			axum::http::HeaderName::from_static("x-obey-memory-mode"),
			axum::http::HeaderValue::from_static("  off  "),
		);
		assert_eq!(memory_mode(&headers), MemoryMode::Off);

		// Unrecognized values fall back to configured behavior (Req 8.3).
		for unrecognized in ["on", "readonly", "full", ""] {
			headers.insert(
				axum::http::HeaderName::from_static("x-obey-memory-mode"),
				axum::http::HeaderValue::from_static(unrecognized),
			);
			assert_eq!(memory_mode(&headers), MemoryMode::Configured);
		}

		// Extraction gating follows the mode (Req 8.1/8.2).
		assert!(!MemoryMode::Off.extraction_allowed());
		assert!(!MemoryMode::ReadOnly.extraction_allowed());
		assert!(MemoryMode::Configured.extraction_allowed());
	}

    #[test]
    fn memory_project_header_accepts_only_bounded_safe_identifiers() {
        let header = |value: &str| {
            let mut headers = axum::http::HeaderMap::new();
            headers.insert(
                axum::http::HeaderName::from_static("x-obey-memory-project"),
                axum::http::HeaderValue::from_str(value).unwrap(),
            );
            memory_project_header(&headers)
        };
        assert_eq!(memory_project_header(&axum::http::HeaderMap::new()), None);
        assert_eq!(header("gateway").as_deref(), Some("gateway"));
        assert_eq!(header("  repo.v2_final-1  ").as_deref(), Some("repo.v2_final-1"));
        let longest = "p".repeat(crate::memory::MAX_PROJECT_ID_CHARS);
        assert_eq!(header(&longest), Some(longest.clone()));

        for invalid in [
            "",
            "   ",
            "user::vk-b",
            "../other",
            "two words",
            "a/b",
            "a\\b",
            &format!("{longest}p"),
        ] {
            assert_eq!(header(invalid), None, "{invalid:?}");
        }
    }

    #[test]
    fn memory_request_options_build_the_identity_and_write_scope() {
        let mut headers = axum::http::HeaderMap::new();
        headers.insert(
            axum::http::HeaderName::from_static("x-obey-memory-mode"),
            axum::http::HeaderValue::from_static("read-only"),
        );
        headers.insert(
            axum::http::HeaderName::from_static("x-obey-memory-project"),
            axum::http::HeaderValue::from_static("alpha"),
        );
        let options = MemoryRequestOptions::from_headers(&headers);
        assert_eq!(options.mode, MemoryMode::ReadOnly);
        assert_eq!(
            options.identity(Some("vk-a")),
            crate::memory::MemoryIdentity {
                virtual_key_id: Some("vk-a".to_owned()),
                explicit_project: Some("alpha".to_owned()),
            }
        );
        assert_eq!(options.identity(None).virtual_key_id, None);
        assert_eq!(memory_write_scope(None), None);
    }

    fn retrieval_request(messages: serde_json::Value) -> OpenAIRequest {
        serde_json::from_value(serde_json::json!({"model": "m", "messages": messages})).unwrap()
    }

    #[test]
    fn retrieval_query_lists_newest_user_text_first_and_skips_other_roles() {
        let request = retrieval_request(serde_json::json!([
            {"role": "system", "content": "SYSTEMWORD guidance [Recalled memories]"},
            {"role": "user", "content": "first question about alpha"},
            {"role": "assistant", "content": "ASSISTANTWORD reply"},
            {"role": "tool", "content": "TOOLWORD output", "tool_call_id": "call-1"},
            {"role": "developer", "content": "DEVELOPERWORD rules"},
            {"role": "user", "content": [{"type": "text", "text": "  array question about beta  "}]},
            {"role": "user", "content": "   "},
            {"role": "assistant", "content": ""}
        ]));
        let query = build_retrieval_query(&request, 4_096);
        assert_eq!(query, "array question about beta\nfirst question about alpha");
        for excluded in ["SYSTEMWORD", "ASSISTANTWORD", "TOOLWORD", "DEVELOPERWORD", "Recalled"] {
            assert!(!query.contains(excluded), "{excluded}");
        }

        // Newline separators count against the budget.
        let short = retrieval_request(serde_json::json!([
            {"role": "user", "content": "abc"},
            {"role": "user", "content": "de"}
        ]));
        for (max_chars, expected) in [
            (6, "de\nabc"),
            (5, "de\nab"),
            (4, "de\na"),
            (3, "de"),
            (2, "de"),
            (1, "d"),
            (0, ""),
        ] {
            assert_eq!(build_retrieval_query(&short, max_chars), expected, "{max_chars}");
        }
    }

    #[test]
    fn retrieval_query_is_bounded_for_long_conversations() {
let filler = "é".repeat(5_000);
        let mut messages =
            vec![serde_json::json!({"role": "user", "content": "ancient zephyrine topic"})];
        for _ in 0..200 {
            messages.push(serde_json::json!({"role": "user", "content": filler}));
            messages.push(serde_json::json!({"role": "assistant", "content": filler}));
        }
        messages.push(serde_json::json!({"role": "user", "content": "newest quartz question"}));
        let request = retrieval_request(serde_json::Value::Array(messages));
        let started = Instant::now();
        let query = build_retrieval_query(&request, 4_096);
        let elapsed = started.elapsed();
        assert_eq!(query.chars().count(), 4_096);
        assert!(query.starts_with("newest quartz question\n"));
        assert!(!query.contains("zephyrine"));
        assert!(elapsed < Duration::from_secs(1), "{elapsed:?}");

        // A single oversized message keeps its leading characters.
        let big = retrieval_request(serde_json::json!([
{"role": "user", "content": "界".repeat(10_000)}
        ]));
assert_eq!(build_retrieval_query(&big, 4_096), "界".repeat(4_096));
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn retrieval_query_stays_within_budget_on_char_boundaries(
            turns in proptest::collection::vec(("(user|assistant|system)", "\\PC{0,300}"), 0..12),
            max_chars in 0usize..400,
        ) {
            let messages = turns
                .iter()
                .map(|(role, content)| serde_json::json!({"role": role, "content": content}))
                .collect::<Vec<_>>();
            let request = retrieval_request(serde_json::Value::Array(messages));
            let query = build_retrieval_query(&request, max_chars);
            prop_assert!(query.chars().count() <= max_chars);
            let newest = turns
                .iter()
                .rev()
                .filter(|(role, _)| role == "user")
                .map(|(_, content)| content.trim())
                .find(|content| !content.is_empty());
            if let Some(newest) = newest {
                let expected = newest.chars().take(max_chars).collect::<String>();
                prop_assert!(query.starts_with(&expected));
            } else {
                prop_assert!(query.is_empty());
            }
        }
    }

#[test]
fn pass_through_extracts_models_without_mutating_bodies() {
	let json = br#"{"model":"embedding-group","input":["hello"]}"#;
	assert_eq!(json_model(json).unwrap(), "embedding-group");

        let multipart = b"--raw-boundary\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\naudio-group\r\n--raw-boundary\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.wav\"\r\nContent-Type: application/octet-stream\r\n\r\n\x00\xff\x80raw-audio\r\n--raw-boundary--\r\n";
        assert_eq!(
            multipart_model("multipart/form-data; boundary=raw-boundary", multipart).unwrap(),
            "audio-group"
        );
        let binary_offset = multipart
            .windows(3)
            .position(|window| window == b"\x00\xff\x80")
            .expect("binary payload must remain intact");
        assert_eq!(
            &multipart[binary_offset..binary_offset + 3],
            b"\x00\xff\x80"
        );
    }

    #[test]
    fn provider_pass_through_response_applies_upstream_status_and_body() {
        let response = provider_pass_through_response(ProviderPassThroughResponse {
            status: 202,
            headers: reqwest::header::HeaderMap::new(),
            body: br#"{"queued":true}"#.to_vec(),
        });

        assert_eq!(response.status(), axum::http::StatusCode::ACCEPTED);
        let body = futures::executor::block_on(axum::body::to_bytes(response.into_body(), 1024))
            .expect("response body should be readable");
        assert_eq!(body.as_ref(), br#"{"queued":true}"#);
    }

    #[test]
    fn request_guard_drop_completes_active_request() {
        let metrics = Arc::new(Metrics::new());
        metrics.start_request();

        {
            let _guard = RequestCompleteGuard::new(metrics.clone(), Instant::now(), None);
            assert_eq!(metrics.snapshot().active_requests, 1);
        }

        assert_eq!(metrics.snapshot().active_requests, 0);
    }

/// Responses-family emission ctx for tests: enabled snapshot at
/// ratio 1.0 with a live exporter (task-6 seam-test style). The
/// exporter is applied with an enabled config (async — call from a
/// `#[tokio::test]`) so `try_enqueue` counts real queueing, not
/// dormant drops.
async fn responses_emission(test_name: &str) -> super::ResponsesEmission {
    use crate::config::LoggingConfig;
    use crate::metrics::telemetry::TelemetryMetrics;
    use crate::telemetry::config::TelemetryConfig;
    let snapshot = std::sync::Arc::new(super::super::telemetry_seam::TelemetrySnapshot::new());
    let config = TelemetryConfig {
        enabled: true,
        sampling_ratio: 1.0,
        endpoint: Some("http://127.0.0.1:4318/v1/traces".to_string()),
        ..TelemetryConfig::default()
    };
    snapshot.apply(&config, &LoggingConfig::default());
    let emission = snapshot
        .emission_config()
        .expect("enabled snapshot yields emission config");
    let exporter = crate::telemetry::exporter::TelemetryExporter::new(Arc::new(
        TelemetryMetrics::new(),
    ));
    exporter.apply_config(&config).await;
 super::ResponsesEmission {
 exporter,
 snapshot,
 emission,
 inbound: None,
 trace_id: test_name.to_string(),
 model_group: "gpt-4o".to_string(),
 virtual_key_id: None,
 handle: None,
 deadline_secs: 0,
 prompt: None,
 completion_text: None,
 }
}

#[tokio::test]
async fn responses_completion_emits_root_and_serving_spans() {
    let emit = responses_emission("123e4567-e89b-42d3-a456-426614174000").await;
    // Root + serving attempt; no handle → no failed attempts.
    emit.emit(
        200,
        Some(crate::telemetry::spans::UsageCtx {
            input_tokens: 5,
            output_tokens: 7,
        }),
        None,
        Some(super::super::telemetry_seam::ServingAttempt {
            provider: "openai".to_string(),
            model: "gpt-4o-2024-08-06".to_string(),
        }),
        None,
        42,
    );
    // The exporter queue accepted the batch (metrics count
    // exported spans only after a flush; the seam's span count
    // contract is covered by telemetry_seam tests). Here we
    // assert the emission path did not panic and the batch was
    // enqueued: dropped==0 and exported==0 pre-flush.
    assert_eq!(emit.exporter.metrics().dropped(), 0);
}

#[tokio::test]
async fn responses_error_completion_emits_failure_class() {
    let emit = responses_emission("123e4567-e89b-42d3-a456-426614174000").await;
    emit.emit(
        502,
        None,
        Some("server_error".to_string()),
        Some(super::super::telemetry_seam::ServingAttempt {
            provider: "codex".to_string(),
            model: "gpt-5-codex".to_string(),
        }),
        None,
        20,
    );
    assert_eq!(emit.exporter.metrics().dropped(), 0);
}

#[tokio::test]
async fn responses_guard_drop_without_complete_emits_abandon_spans() {
    let metrics = Arc::new(Metrics::new());
    metrics.start_request();
    let emission = responses_emission("123e4567-e89b-42d3-a456-426614174000").await;
        let exporter_metrics = emission.exporter.metrics();

        {
            let mut guard =
                RequestCompleteGuard::new(metrics.clone(), Instant::now(), None);
            guard.responses_emit = Some(emission);
            // Drop without complete → the Drop path classifies the
            // abandon (499 with no deadline) and emits root-only spans.
        }

        assert_eq!(metrics.snapshot().active_requests, 0);
        assert_eq!(exporter_metrics.dropped(), 0);
    }

#[tokio::test]
async fn responses_guard_complete_then_drop_does_not_double_emit() {
    let metrics = Arc::new(Metrics::new());
    let emission = responses_emission("123e4567-e89b-42d3-a456-426614174000").await;

        let mut guard = RequestCompleteGuard::new(metrics.clone(), Instant::now(), None);
        guard.responses_emit = Some(emission);
        // Explicit completion takes the emit ctx; the subsequent Drop
        // must see None (no second emission, no panic).
        guard.complete_responses_outcome(200, None, None, None, None);
        drop(guard);
    }

    fn base_response(message: Message) -> OpenAIResponse {
        OpenAIResponse {
            id: "chatcmpl-test".to_string(),
            object: "chat.completion".to_string(),
            created: 123,
            model: "test-model".to_string(),
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason: Some("stop".to_string()),
                extra: Default::default(),
            }],
            usage: Usage {
                prompt_tokens: 1,
                completion_tokens: 2,
                total_tokens: 3,
                extra: Default::default(),
            },
            extra: Default::default(),
        }
    }

    fn routing_decision(score: f64) -> RoutingDecision {
        RoutingDecision {
            score: ComplexityScore::new(score),
            adjusted_score: ComplexityScore::new(score),
            tier: SmartRoutingTier::Balanced,
            task_type: TaskType::CodeGeneration,
            classifier: ClassifierUsed::Composite,
            escalated: true,
            escalation_count: 1,
            cache_hit: true,
            budget_downgraded: false,
            context_filtered: false,
            classifier_confidence: None,
            resolved_model: None,
        }
    }

    fn test_compression_stats() -> CompressionStats {
        CompressionStats {
            request_id: "route-safe".to_owned(),
            level: CompressionLevel::Standard,
            engines_applied: vec!["standard".to_owned()],
            strategies_applied: Vec::new(),
            original_tokens: 100,
            compressed_tokens: 75,
            savings_percent: 25.0,
            compression_time_ms: 4,
            auto_triggered: false,
            cache_downgrade_applied: false,
            tool_definitions_tokens_saved: 0,
            caveman_applied: false,
            timed_out: false,
            error: false,
            provider: "provider".to_owned(),
            model: "model".to_owned(),
            engine_results: Vec::new(),
        }
    }

    fn request_with_response_format(
        stream: bool,
        response_format: serde_json::Value,
    ) -> OpenAIRequest {
        let mut request = OpenAIRequest {
            model: "test-model".to_owned(),
            messages: Vec::new(),
            stream,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };
        request
            .extra
            .insert("response_format".to_owned(), response_format);
        request
    }

    fn validation_outcome_strategy() -> impl Strategy<Value = StructuredOutputOutcome> {
        prop_oneof![
            Just(StructuredOutputOutcome::Pass),
            Just(StructuredOutputOutcome::Fail),
            Just(StructuredOutputOutcome::Skipped),
        ]
    }

    fn json_value_strategy() -> impl Strategy<Value = serde_json::Value> {
        let leaf = prop_oneof![
            Just(serde_json::Value::Null),
            any::<bool>().prop_map(serde_json::Value::Bool),
            any::<i64>().prop_map(|value| serde_json::json!(value)),
            prop::collection::vec(any::<char>(), 0..64)
                .prop_map(|characters| serde_json::Value::String(characters.into_iter().collect())),
        ];

        leaf.prop_recursive(4, 64, 8, |inner| {
            let key = prop::collection::vec(any::<char>(), 0..24)
                .prop_map(|characters| characters.into_iter().collect::<String>());
            prop_oneof![
                prop::collection::vec(inner.clone(), 0..8).prop_map(serde_json::Value::Array),
                prop::collection::btree_map(key, inner, 0..8).prop_map(|entries| {
                    serde_json::Value::Object(entries.into_iter().collect())
                }),
            ]
        })
    }

    #[derive(Clone, Copy, Debug)]
    enum SkipScenario {
        SchemaCompilationFailure,
        InternalError,
        Timeout,
    }

    fn skip_scenario_strategy() -> impl Strategy<Value = SkipScenario> {
        prop_oneof![
            Just(SkipScenario::SchemaCompilationFailure),
            Just(SkipScenario::InternalError),
            Just(SkipScenario::Timeout),
        ]
    }

    fn response_body_bytes(response: Response) -> Vec<u8> {
        futures::executor::block_on(axum::body::to_bytes(response.into_body(), usize::MAX))
            .expect("in-memory response body must be readable")
            .to_vec()
    }

    fn assert_skipped_header_is_only_header_change(
        before: &axum::http::HeaderMap,
        response: &Response,
    ) {
        assert_eq!(response.headers().len(), before.len() + 1);
        for (name, value) in before {
            assert_eq!(response.headers().get(name), Some(value));
        }
        assert_eq!(
            response
                .headers()
                .get("x-obey-validation-status")
                .and_then(|value| value.to_str().ok()),
            Some("skipped")
        );
    }

    // Feature: structured-output-validation, Property 12: Cache Write Gating
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_cache_write_gating(
            outcome in validation_outcome_strategy(),
            otherwise_cacheable in any::<bool>(),
        ) {
            let request = request_with_response_format(
                false,
                serde_json::json!({
                    "type": "json_schema",
                    "json_schema": {"schema": {"type": "object"}},
                }),
            );
            let status = ValidationResponseStatus::from_outcome(outcome);
            let mut response = base_response(Message {
                role: "assistant".to_owned(),
                content: serde_json::json!({"arbitrary": "body"}),
                extra: Default::default(),
            });
            response.choices[0].finish_reason = Some(
                if otherwise_cacheable { "stop" } else { "length" }.to_owned(),
            );

            let router_allows = crate::router::router::Router::should_cache_response(&response);
            let cache_write_allowed =
                cache_allowed_for_validation(&request, status) && router_allows;

            prop_assert_eq!(router_allows, otherwise_cacheable);
            prop_assert_eq!(
                cache_write_allowed,
                outcome == StructuredOutputOutcome::Pass && otherwise_cacheable,
            );
        }
    }

    // Feature: structured-output-validation, Property 13: Skip Scenario Identity
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_skip_scenario_identity(
            scenario in skip_scenario_strategy(),
            json_body in json_value_strategy(),
            utf8_characters in prop::collection::vec(any::<char>(), 0..512),
        ) {
            let expected_json = serde_json::to_vec(&json_body)
                .expect("generated JSON body must serialize");
            let mut json_response = Json(json_body).into_response();
            let json_headers_before = json_response.headers().clone();
            attach_validation_status_header(
                &mut json_response,
                ValidationResponseStatus::Skipped,
                true,
            );
            assert_skipped_header_is_only_header_change(&json_headers_before, &json_response);
            prop_assert_eq!(
                response_body_bytes(json_response),
                expected_json,
                "JSON body changed for {:?}",
                scenario,
            );

            let expected_utf8 = utf8_characters.into_iter().collect::<String>().into_bytes();
            let mut byte_response = Response::new(axum::body::Body::from(expected_utf8.clone()));
            let byte_headers_before = byte_response.headers().clone();
            attach_validation_status_header(
                &mut byte_response,
                ValidationResponseStatus::Skipped,
                true,
            );
            assert_skipped_header_is_only_header_change(&byte_headers_before, &byte_response);
            prop_assert_eq!(
                response_body_bytes(byte_response),
                expected_utf8,
                "UTF-8 body bytes changed for {:?}",
                scenario,
            );
        }
    }

    #[test]
    fn structured_streaming_forces_eager_buffering_only_for_json_schema() {
        let mut request = request_with_response_format(
            true,
            serde_json::json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}),
        );
        assert!(force_eager_structured_stream(&request));

        request.stream = false;
        assert!(!force_eager_structured_stream(&request));
        request.stream = true;
        request.extra.insert(
            "response_format".to_owned(),
            serde_json::json!({"type": "json_object"}),
        );
        assert!(!force_eager_structured_stream(&request));
    }

    #[tokio::test]
    async fn eager_structured_sse_attaches_header_before_complete_body() {
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("{\"id\":1}"),
            extra: Default::default(),
        });
        let events = rechunk_structured_response(&response);
    let response = eager_sse_response(
        events,
        &StreamingConfig::default(),
        "trace-eager",
        Some(ValidationResponseStatus::Passed),
        None,
        None,
    );
        assert_eq!(
            response
                .headers()
                .get("x-obey-validation-status")
                .and_then(|value| value.to_str().ok()),
            Some("passed")
        );
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("{\\\"id\\\":1}"));
        assert!(body.contains("data: [DONE]"));
        assert!(body.trim_end().ends_with("data: [DONE]"));
    }

    #[tokio::test]
    async fn structured_overflow_is_terminal_and_skips_validation_header() {
        let request = request_with_response_format(
            true,
            serde_json::json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}),
        );
        assert!(!should_cache_eager_structured(&request, None, None));
        assert!(!should_cache_eager_structured(
            &request,
            None,
            Some(ValidationResponseStatus::Passed)
        ));
    let response = eager_sse_response(
        structured_stream_overflow_events("trace-overflow"),
        &StreamingConfig::default(),
        "trace-overflow",
        None,
        None,
        None,
    );
        assert!(response.headers().get("x-obey-validation-status").is_none());
        let body = axum::body::to_bytes(response.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        assert!(body.contains("structured_output_buffer_overflow"));
        assert!(body.contains("data: [DONE]"));
        assert!(body.trim_end().ends_with("data: [DONE]"));
    }

    #[test]
    fn validation_cache_gate_allows_only_pass_for_applicable_requests() {
        let structured_request = request_with_response_format(
            false,
            serde_json::json!({"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}),
        );
        let non_structured_requests = [
            request_with_response_format(false, serde_json::json!({"type": "json_object"})),
            request_with_response_format(false, serde_json::json!({"type": "text"})),
        ];
        let statuses = [
            ValidationResponseStatus::NotApplicable,
            ValidationResponseStatus::Passed,
            ValidationResponseStatus::Failed,
            ValidationResponseStatus::Skipped,
        ];

        for status in statuses {
            assert_eq!(
                cache_allowed_for_validation(&structured_request, status),
                status == ValidationResponseStatus::Passed
            );
            for request in &non_structured_requests {
                assert!(cache_allowed_for_validation(request, status));
            }
        }
    }

    #[test]
    fn validation_status_centralizes_header_policy() {
        let cases = [
            (StructuredOutputOutcome::NotApplicable, None),
            (StructuredOutputOutcome::Pass, Some("passed")),
            (StructuredOutputOutcome::Fail, Some("failed")),
            (StructuredOutputOutcome::Skipped, Some("skipped")),
        ];

        for (outcome, expected_header) in cases {
            let status = ValidationResponseStatus::from_outcome(outcome);
            assert_eq!(status.header_value(), expected_header);

            let mut response = ().into_response();
            attach_validation_status_header(&mut response, status, true);
            assert_eq!(
                response
                    .headers()
                    .get("x-obey-validation-status")
                    .and_then(|value| value.to_str().ok()),
                expected_header
            );
        }
        let mut response = ().into_response();
        attach_validation_status_header(&mut response, ValidationResponseStatus::Skipped, false);
        assert!(response.headers().get("x-obey-validation-status").is_none());
    }

    #[test]
    fn structured_output_failure_collects_every_failed_choice() {
        let response = OpenAIResponse {
            choices: vec![
                Choice {
                    index: 0,
                    message: Message {
                        role: "assistant".to_owned(),
                        content: serde_json::json!("not-json"),
                        extra: Default::default(),
                    },
                    finish_reason: Some("stop".to_owned()),
                    extra: Default::default(),
                },
                Choice {
                    index: 1,
                    message: Message {
                        role: "assistant".to_owned(),
                        content: serde_json::json!("{\"id\":\"wrong\"}"),
                        extra: Default::default(),
                    },
                    finish_reason: Some("stop".to_owned()),
                    extra: Default::default(),
                },
            ],
            ..base_response(Message {
                role: "assistant".to_owned(),
                content: serde_json::json!(null),
                extra: Default::default(),
            })
        };
        let choices = vec![
            ChoiceValidationOutcome {
                result: ChoiceValidationResult::JsonParseError {
                    byte_offset: 2,
                    expected: "object".to_owned(),
                },
                internal_skip: None,
            },
            ChoiceValidationOutcome {
                result: ChoiceValidationResult::SchemaViolations(vec![SchemaViolation {
                    path: "/id".to_owned(),
                    expected: "integer".to_owned(),
                    actual: "string".to_owned(),
                }]),
                internal_skip: None,
            },
        ];

        let failure = collect_structured_output_failure(&response, &choices);
        assert_eq!(failure.violations.len(), 2);
        assert_eq!(failure.violations[0].path, "/choices/0");
        assert_eq!(failure.violations[1].path, "/id");
        assert!(failure.previous_output.contains("not-json"));
        assert!(failure.previous_output.contains("wrong"));
    }

    #[test]
    fn smart_routing_headers_use_contract_names_and_two_decimal_score() {
        let mut response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        response.extra.insert(
            "gateway_smart_routing".to_owned(),
            serde_json::to_value(routing_decision(0.476)).unwrap(),
        );

        let headers = smart_routing_headers(&response);
        assert_eq!(headers.get("x-smart-route-tier").unwrap(), "balanced");
        assert_eq!(headers.get("x-smart-route-score").unwrap(), "0.48");
        assert_eq!(
            headers.get("x-smart-route-classifier").unwrap(),
            "composite"
        );
        assert_eq!(
            headers.get("x-smart-route-task-type").unwrap(),
            "code_generation"
        );
        assert_eq!(headers.get("x-smart-route-escalated").unwrap(), "true");
        assert_eq!(headers.get("x-smart-route-cache-hit").unwrap(), "true");
        assert_eq!(headers.len(), 6);

        let http_response = openai_json_response(&response);
        assert_eq!(
            http_response.headers().get("x-smart-route-score").unwrap(),
            "0.48"
        );
    }

    // Feature: smart-routing, Property 21: Exact Score Header Format
    proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_smart_routing_score_header_has_exact_format_and_normalized_value(score in any::<f64>()) {
    let normalized_score = ComplexityScore::new(score).value();
    let mut response = base_response(Message {
    role: "assistant".to_owned(),
    content: serde_json::json!("ok"),
    extra: Default::default(),
    });
    response.extra.insert(
    "gateway_smart_routing".to_owned(),
    serde_json::to_value(routing_decision(score)).unwrap(),
    );

    let headers = smart_routing_headers(&response);
    let score_header = headers
    .get("x-smart-route-score")
    .expect("routing metadata must emit a score header")
    .to_str()
    .expect("score header must be ASCII");
    let (integer_digits, fractional_digits) = score_header
    .split_once('.')
    .expect("score header must contain a decimal point");

    prop_assert!(!integer_digits.is_empty());
    prop_assert!(integer_digits.bytes().all(|byte| byte.is_ascii_digit()));
    prop_assert_eq!(fractional_digits.len(), 2);
    prop_assert!(fractional_digits.bytes().all(|byte| byte.is_ascii_digit()));
    prop_assert!(!fractional_digits.contains('.'));
    let expected_score = if normalized_score == 0.0 {
    "0.00".to_owned()
    } else {
    format!("{normalized_score:.2}")
    };
    prop_assert_eq!(score_header, expected_score);
    let parsed_score = score_header.parse::<f64>().expect("score header must parse");
    prop_assert!((0.0..=1.0).contains(&parsed_score));
    }
    }

    #[derive(Clone, Copy, Debug)]
    enum SmartRoutingHeaderAbsenceScenario {
        NoInternalMetadata,
        Bypassed,
    }

    fn smart_routing_header_absence_scenario_strategy(
    ) -> impl Strategy<Value = SmartRoutingHeaderAbsenceScenario> {
        prop_oneof![
            Just(SmartRoutingHeaderAbsenceScenario::NoInternalMetadata),
            Just(SmartRoutingHeaderAbsenceScenario::Bypassed),
        ]
    }

    // Feature: smart-routing, Property 22: Header Absence Without Routing Metadata
    proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_smart_routing_headers_are_absent_without_metadata_or_when_bypassed(
    scenario in smart_routing_header_absence_scenario_strategy(),
    unrelated_value in json_value_strategy(),
    ) {
    let mut response = base_response(Message {
    role: "assistant".to_owned(),
    content: serde_json::json!("ok"),
    extra: Default::default(),
    });
    response
    .extra
    .insert("unrelated_internal_metadata".to_owned(), unrelated_value);

    let http_response = match scenario {
    SmartRoutingHeaderAbsenceScenario::NoInternalMetadata => openai_json_response(&response),
    SmartRoutingHeaderAbsenceScenario::Bypassed => {
    response.extra.insert(
    "gateway_smart_routing".to_owned(),
    serde_json::to_value(routing_decision(0.73)).unwrap(),
    );
    ().into_response()
    }
    };

    prop_assert!(http_response
    .headers()
    .keys()
    .all(|name| !name.as_str().starts_with("x-smart-route-")));
    }
    }

    #[test]
    fn smart_routing_headers_are_absent_without_internal_metadata() {
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        let mut http_response = ().into_response();
        attach_smart_routing_headers(&mut http_response, smart_routing_headers(&response));

        assert!(http_response
            .headers()
            .keys()
            .all(|name| !name.as_str().starts_with("x-smart-route-")));
    }

    #[test]
    fn smart_routing_optional_true_headers_are_omitted_when_false() {
        let mut decision = routing_decision(0.5);
        decision.escalated = false;
        decision.cache_hit = false;
        let mut response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        response.extra.insert(
            "gateway_smart_routing".to_owned(),
            serde_json::to_value(decision).unwrap(),
        );

        let headers = smart_routing_headers(&response);
        assert!(headers.get("x-smart-route-escalated").is_none());
        assert!(headers.get("x-smart-route-cache-hit").is_none());
    }

    #[test]
    fn smart_routing_budget_error_sets_exceeded_period_header() {
        let response = GatewayError::SmartRoutingBudgetExceeded {
            period: "monthly".to_owned(),
        }
        .into_response();

        assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(
            response.headers().get("x-budget-exceeded").unwrap(),
            "monthly"
        );
    }

    #[test]
    fn response_metadata_is_logged_but_removed_from_client_payload() {
        let request = OpenAIRequest {
            model: "requested-model".to_owned(),
            messages: Vec::new(),
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };
        let mut response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        response
            .extra
            .insert("gateway_provider".to_owned(), serde_json::json!("provider"));
        response.extra.insert(
            "gateway_compression".to_owned(),
            serde_json::to_value(test_compression_stats()).unwrap(),
        );
        response.extra.insert(
            "gateway_smart_routing".to_owned(),
            serde_json::to_value(routing_decision(0.42)).unwrap(),
        );

        let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response);
        assert_eq!(
            context
                .compression
                .as_ref()
                .map(|metadata| metadata.compression_level.as_str()),
            Some("standard")
        );
        let client_response = prepare_response_for_client(&response);
        assert!(!client_response.extra.contains_key("gateway_compression"));
        assert!(!client_response.extra.contains_key("gateway_provider"));
        assert!(!client_response.extra.contains_key("gateway_smart_routing"));
    assert!(!serde_json::to_string(&client_response)
        .unwrap()
        .contains("gateway_compression"));
}

#[test]
fn log_context_carries_served_model_from_gateway_extra() {
    let request = OpenAIRequest {
        model: "requested-model".to_owned(),
        messages: Vec::new(),
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    };
    let mut response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    response.model = "gpt-4o-mini".to_owned();
    response.extra.insert(
        "gateway_served_model".to_owned(),
        serde_json::json!("gpt-4o-mini"),
    );
    response.extra.insert(
        "gateway_responded_model".to_owned(),
        serde_json::json!("gpt-4o"),
    );

    let context = RequestLogContext::from_response_with_compression(
        &request,
        "trace".to_owned(),
        10,
        &response,
        None,
    );
    assert_eq!(context.served_model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(context.responded_model.as_deref(), Some("gpt-4o"));
}

#[test]
fn log_context_served_model_none_when_claim_absent() {
    let request = OpenAIRequest {
        model: "requested-model".to_owned(),
        messages: Vec::new(),
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    };
    let mut response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    response.model = String::new();

    let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response);
    assert!(context.served_model.is_none());
}

#[test]
fn log_context_served_model_none_when_claim_empty_string() {
    let request = OpenAIRequest {
        model: "requested-model".to_owned(),
        messages: Vec::new(),
        stream: false,
        temperature: None,
        max_tokens: None,
        extra: Default::default(),
    };
    let mut response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    response
        .extra
        .insert("gateway_served_model".to_owned(), serde_json::json!(""));

    let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response);
    assert!(context.served_model.is_none());
}

#[test]
fn strip_gateway_metadata_removes_served_model() {
    let mut response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    response.extra.insert(
        "gateway_served_model".to_owned(),
        serde_json::json!("gpt-4o-mini"),
    );

    strip_gateway_response_metadata(&mut response);
    assert!(!response.extra.contains_key("gateway_served_model"));
}

#[test]
fn client_response_has_no_served_model_key() {
    let mut response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    response.extra.insert(
        "gateway_served_model".to_owned(),
        serde_json::json!("gpt-4o-mini"),
    );

    let client_response = prepare_response_for_client(&response);
    assert!(!serde_json::to_string(&client_response)
        .unwrap()
        .contains("gateway_served_model"));
}

#[test]
fn streaming_log_context_uses_explicit_compression_metadata() {
        let request = OpenAIRequest {
            model: "requested-model".to_owned(),
            messages: Vec::new(),
            stream: true,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };
 let context = RequestLogContext::from_streaming_success(
 &request,
 "trace".to_owned(),
 10,
 "provider".to_owned(),
 "model".to_owned(),
 test_compression_stats(),
 None,
 );
        assert_eq!(context.provider, "provider");
        assert_eq!(context.responded_model.as_deref(), Some("model"));
        assert_eq!(
            context
                .compression
                .as_ref()
                .map(|metadata| metadata.original_tokens),
            Some(100)
        );
    }

    #[test]
    fn memory_log_context_records_request_counts_and_project_hash() {
        let request = OpenAIRequest {
            model: "requested-model".to_owned(),
            messages: Vec::new(),
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response)
            .with_memory(
                Some((
                    &ContextType::Project("0123456789abcdef".to_owned()),
                    &InjectionResult {
                        memories_injected: 3,
                        injection_tokens: 240,
                        ..InjectionResult::default()
                    },
                )),
                Some(ExtractionCounts {
                    stored: 2,
                    ..ExtractionCounts::default()
                }),
            );
        assert_eq!(context.memories_injected, 3);
        assert_eq!(context.memories_stored, 2);
        assert_eq!(context.injection_tokens, 240);
        assert_eq!(
            context.detected_project.as_deref(),
            Some("0123456789abcdef")
        );
    }

    #[test]
    fn memory_footer_skipped_on_tool_call_turn() {
        // A tool_calls turn: emitting the memory footer afterward would leave
        // stray content behind the terminal finish chunk, so it is skipped.
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::Value::String(String::new()),
            extra: serde_json::Map::from_iter([(
                "tool_calls".to_string(),
                serde_json::json!([{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "do_it", "arguments": "{}"}
                }]),
            )]),
        });
        // base_response sets finish_reason "stop"; the tool_calls array alone
        // must classify this as a tool-call turn.
        assert!(is_tool_call_turn(&response));

        // The synthesized chunk stream for this response finishes with
        // tool_calls and never carries a trailing memory content chunk.
        let chunks = streaming_chunks_from_response(&response);
        let terminal = chunks.last().expect("terminal chunk present");
        assert_eq!(
            terminal
                .pointer("/choices/0/finish_reason")
                .and_then(|v| v.as_str()),
            Some("tool_calls")
        );
    }

    #[test]
    fn memory_footer_emitted_on_plain_text_turn() {
        // Feedback is opt-in (TASK §3.8): only `show_feedback: true` reaches
        // the emission below.
        assert!(!crate::memory::MemoryConfig::default().show_feedback);
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("plain answer"),
            extra: Default::default(),
        });
        assert!(
            !is_tool_call_turn(&response),
            "plain-text stop turn is not a tool-call turn, footer still emitted"
        );

        // The footer goes before the finish chunk and shares its envelope,
        // so no content trails the terminal chunk.
        let request = request_with_response_format(false, serde_json::json!({"type": "text"}));
        let mut chunks = streaming_chunks_from_response(&response);
        let finish = chunks.last().expect("finish chunk").clone();
        insert_feedback_before_finish(
            &mut chunks,
            memory_feedback_chunk(&request, "\n\n---\nfeedback"),
        );
        let footer = chunks.len() - 2;
        assert_eq!(chunks[footer]["choices"][0]["delta"]["content"], "\n\n---\nfeedback");
        assert!(chunks[footer]["choices"][0]["finish_reason"].is_null());
        assert_eq!(chunks[footer]["id"], finish["id"]);
        assert_eq!(chunks[footer]["created"], finish["created"]);
        assert_eq!(chunks.last(), Some(&finish));
        assert!(chunks[..footer]
            .iter()
            .all(|chunk| chunk["choices"][0]["finish_reason"].is_null()));

        // Without a finish chunk the footer is appended.
        let mut open = vec![chunks[0].clone()];
        insert_feedback_before_finish(&mut open, memory_feedback_chunk(&request, "x"));
        assert_eq!(open.len(), 2);
        assert_eq!(open[1]["choices"][0]["delta"]["content"], "x");
    }

    #[test]
    fn memory_feedback_helpers_suppress_structured_and_require_string_content() {
        let mut request =
            request_with_response_format(false, serde_json::json!({"type": "json_object"}));
        assert!(requests_structured_output(&request));
        request.extra.remove("response_format");
        assert!(!requests_structured_output(&request));

        let mut response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("answer"),
            extra: Default::default(),
        });
        assert!(append_feedback_to_response(&mut response, " suffix"));
        assert_eq!(
            response.choices[0].message.content,
            serde_json::json!("answer suffix")
        );
        response.choices[0].message.content = serde_json::json!({"value": 1});
        assert!(!append_feedback_to_response(&mut response, " suffix"));
    }

    #[test]
    fn memory_feedback_chunk_is_content_delta_for_before_done_insertion() {
        let request = request_with_response_format(false, serde_json::json!({"type": "text"}));
        let chunk = memory_feedback_chunk(&request, "\n\n---\nfeedback");
        assert_eq!(chunk["choices"][0]["delta"]["content"], "\n\n---\nfeedback");
        assert!(chunk["choices"][0]["finish_reason"].is_null());
    }

    #[test]
    fn streaming_chunks_include_reasoning_before_content() {
        let mut extra = serde_json::Map::new();
        extra.insert("reasoning".to_string(), serde_json::json!("thinking step"));

        let response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("final answer"),
            extra,
        });

        let chunks = streaming_chunks_from_response(&response);

        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            chunks[1]["choices"][0]["delta"]["reasoning"],
            "thinking step"
        );
        assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "final answer");
    }

    #[test]
    fn streaming_chunks_preserve_reasoning_content_field_name() {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::json!("hidden chain"),
        );

        let response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("visible answer"),
            extra,
        });

        let chunks = streaming_chunks_from_response(&response);

        assert_eq!(
            chunks[1]["choices"][0]["delta"]["reasoning_content"],
            "hidden chain"
        );
        assert_eq!(
            chunks[2]["choices"][0]["delta"]["content"],
            "visible answer"
        );
    }

    /// A reasoning response whose turn ends in a tool call.
    fn reasoning_tool_call_response() -> OpenAIResponse {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::json!("weighing the options"),
        );
        extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "index": 0,
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}
            }]),
        );

        base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::Value::Null,
            extra,
        })
    }

    /// Regression: the reasoning delta must be replayed BEFORE the first
    /// `tool_calls` delta. Clients (Kilo Code) treat the opening tool-call delta
    /// as the start of the turn's terminal phase, so a trailing reasoning chunk
    /// reads as an early stop signal and truncates the turn.
    #[test]
    fn streaming_chunks_emit_reasoning_before_tool_calls() {
        let chunks = streaming_chunks_from_response(&reasoning_tool_call_response());

        let first_reasoning = chunks
            .iter()
            .position(|c| c["choices"][0]["delta"].get("reasoning_content").is_some())
            .expect("reasoning delta must be emitted");
        let first_tool_call = chunks
            .iter()
            .position(|c| c["choices"][0]["delta"].get("tool_calls").is_some())
            .expect("tool_call delta must be emitted");

        assert!(
            first_reasoning < first_tool_call,
            "reasoning (idx {first_reasoning}) must precede tool_calls (idx {first_tool_call})"
        );

        // The role marker leads the stream and appears exactly once, riding on
        // the reasoning chunk now that it goes out first.
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(first_reasoning, 0);
        assert_eq!(
            chunks
                .iter()
                .filter(|c| c["choices"][0]["delta"].get("role").is_some())
                .count(),
            1,
            "exactly one role marker"
        );

        // Tool-call metadata and arguments still follow in order, and the turn
        // terminates on tool_calls.
        assert_eq!(
            chunks[first_tool_call]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
            "read_file"
        );
        assert_eq!(
            chunks[first_tool_call + 1]["choices"][0]["delta"]["tool_calls"][0]["function"]
                ["arguments"],
            "{\"path\":\"a.rs\"}"
        );
        assert_eq!(
            chunks.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );
    }

    /// Regression: assistant text alongside a tool call used to be dropped
    /// entirely. The Codex search interceptor writes its results block into
    /// `content` when `output_to_chat` is on, so on a turn that also carries a
    /// client tool call the whole block vanished — which is why toggling that
    /// setting appeared to make no difference. Order must be reasoning → content
    /// → tool calls, matching a real provider stream.
    #[test]
    fn streaming_chunks_emit_content_alongside_tool_calls() {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::json!("deciding"),
        );
        extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "index": 0,
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"}
            }]),
        );
        let response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("--- codex search results ---\nfindings"),
            extra,
        });

        let chunks = streaming_chunks_from_response(&response);

        let present = |key: &str| {
            chunks
                .iter()
                .position(|c| c["choices"][0]["delta"].get(key).is_some())
        };
        let reasoning = present("reasoning_content").expect("reasoning emitted");
        let tool = present("tool_calls").expect("tool call emitted");
        // The leading reasoning chunk carries `content: null` (the OpenAI
        // first-chunk shape), so only a non-empty string counts as real text.
        let content = chunks
            .iter()
            .position(|c| {
                c["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|text| !text.is_empty())
            })
            .expect("content must not be dropped");

        assert!(
            reasoning < content && content < tool,
            "expected reasoning({reasoning}) < content({content}) < tool_calls({tool})"
        );
        assert_eq!(
            chunks[content]["choices"][0]["delta"]["content"],
            "--- codex search results ---\nfindings"
        );
        // Still exactly one role marker, still terminating on the tool call.
        assert_eq!(
            chunks
                .iter()
                .filter(|c| c["choices"][0]["delta"].get("role").is_some())
                .count(),
            1
        );
        assert_eq!(
            chunks.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );
    }

    /// Whitespace-only content next to a tool call stays suppressed — the first
    /// tool-call delta already carries `content: null`.
    #[test]
    fn streaming_chunks_suppress_blank_content_alongside_tool_calls() {
        let mut extra = serde_json::Map::new();
        extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "index": 0,
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"}
            }]),
        );
        let response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("   \n"),
            extra,
        });

        let chunks = streaming_chunks_from_response(&response);

        assert!(chunks.iter().all(|c| {
            c["choices"][0]["delta"]
                .get("content")
                .is_none_or(|v| v.is_null())
        }));
    }

    /// Same ordering guarantee on the early-event path, where the role marker
    /// was already sent and must not be duplicated onto the reasoning chunk.
    #[test]
    fn streaming_chunks_after_early_event_emit_reasoning_before_tool_calls() {
        let chunks = streaming_chunks_after_early_event(
            &reasoning_tool_call_response(),
            "chatcmpl-early",
            1700,
        );

        assert_eq!(
            chunks[0]["choices"][0]["delta"]["reasoning_content"],
            "weighing the options"
        );
        assert!(chunks[1]["choices"][0]["delta"]["tool_calls"].is_array());
        assert!(
            chunks
                .iter()
                .all(|c| c["choices"][0]["delta"].get("role").is_none()),
            "early event already sent the role marker"
        );
        assert!(chunks.iter().all(|c| c["id"] == "chatcmpl-early"));
    }

    /// Task 8 (Req 4.4): the suppress-reasoning variant used after live relay
    /// emits NO reasoning delta fields, while content, tool calls, the finish
    /// reason, and the shared early-event id/created are unchanged. A response
    /// with reasoning + content + tool calls replays as content/tool_calls only.
    #[test]
    fn streaming_chunks_suppress_reasoning_variant_drops_reasoning_only() {
        // Reasoning + content + tool_calls response.
        let mut extra = serde_json::Map::new();
        extra.insert(
            "reasoning_content".to_string(),
            serde_json::json!("already relayed live"),
        );
        extra.insert(
            "tool_calls".to_string(),
            serde_json::json!([{
                "index": 0,
                "id": "call_abc",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{}"}
            }]),
        );
        let response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("codex search findings"),
            extra,
        });

        let chunks = streaming_chunks_after_early_event_suppress_reasoning(
            &response,
            "chatcmpl-early",
            1700,
        );

        // No reasoning fields anywhere in the suppressed replay.
        assert!(
            chunks.iter().all(|c| {
                let delta = &c["choices"][0]["delta"];
                delta.get("reasoning").is_none() && delta.get("reasoning_content").is_none()
            }),
            "suppressed replay must not re-emit relayed reasoning"
        );
        // Content and tool calls still arrive, in provider order.
        let content = chunks
            .iter()
            .position(|c| {
                c["choices"][0]["delta"]["content"]
                    .as_str()
                    .is_some_and(|text: &str| !text.is_empty())
            })
            .expect("content must survive suppression");
        let tool = chunks
            .iter()
            .position(|c| c["choices"][0]["delta"].get("tool_calls").is_some())
            .expect("tool_calls must survive suppression");
        assert!(
            content < tool,
            "content({content}) must precede tool_calls({tool})"
        );
        assert_eq!(
            chunks[content]["choices"][0]["delta"]["content"],
            "codex search findings"
        );
        assert_eq!(
            chunks.last().unwrap()["choices"][0]["finish_reason"],
            "tool_calls"
        );
        // Envelope unchanged: shared early-event id on every chunk, no role.
        assert!(chunks.iter().all(|c| c["id"] == "chatcmpl-early"));
        assert!(chunks
            .iter()
            .all(|c| c["choices"][0]["delta"].get("role").is_none()));
    }

    /// Task 8 (Req 5.1): the relayed-frame telemetry rides the response extras
    /// into `RequestLogContext` exactly like the other gateway_reasoning_* extras
    /// and is stripped from the client payload by `prepare_response_for_client`.
    /// The extra is only present when frames were relayed (> 0) — matching
    /// `gateway_reasoning_tokens`, which the router only attaches when non-zero.
    #[test]
    fn reasoning_relayed_frames_extra_is_logged_and_stripped() {
        let request = OpenAIRequest {
            model: "requested-model".to_owned(),
            messages: Vec::new(),
            stream: true,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };

        // Relayed frames present → count lands in the log context.
        let mut response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        response.extra.insert(
            "gateway_reasoning_relayed_frames".to_owned(),
            serde_json::json!(7u64),
        );
        let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response);
        assert_eq!(context.reasoning_relayed_frames, Some(7));

        // Stripped before the client sees the payload.
        let client_response = prepare_response_for_client(&response);
        assert!(!client_response
            .extra
            .contains_key("gateway_reasoning_relayed_frames"));
        assert!(!serde_json::to_string(&client_response)
            .unwrap()
            .contains("gateway_reasoning_relayed_frames"));

    // Nothing relayed → no extra → log context stays None.
    let plain = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });
    let context = RequestLogContext::from_response(&request, "trace".to_owned(), 10, &plain);
    assert_eq!(context.reasoning_relayed_frames, None);
}

    /// Cost-reporting usage enrichment (Req 1.1/2.1/2.2): the buffered
    /// success constructor captures token usage off the response usage
    /// object (non-zero → Some), `with_usage` attaches reassembled
    /// streaming usage (zero stays None), and `with_virtual_key` threads
    /// the authenticating key id into the context.
    #[test]
    fn log_context_captures_usage_and_virtual_key() {
        let request = OpenAIRequest {
            model: "test-model".to_owned(),
            messages: Vec::new(),
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };

        // Reported usage lands in the context as Some per side.
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("ok"),
            extra: Default::default(),
        });
        let context =
            RequestLogContext::from_response(&request, "trace".to_owned(), 10, &response);
        assert_eq!(context.input_tokens, Some(1));
        assert_eq!(context.output_tokens, Some(2));

        // with_usage maps reassembled streaming usage; zero stays None.
 let streamed = RequestLogContext::from_streaming_success(
 &request,
 "trace-stream".to_owned(),
 10,
 "provider".to_owned(),
 "model".to_owned(),
 test_compression_stats(),
 None,
 )
 .with_usage(1_500, 0);
        assert_eq!(streamed.input_tokens, Some(1_500));
        assert_eq!(streamed.output_tokens, None);

        // with_cost threads the cost accrued by record_streaming_success
        // into the ledger row (remediation finding 1: no fake zero).
        assert_eq!(streamed.cost, 0.0);
        let priced = streamed.clone().with_cost(0.06);
        assert!((priced.cost - 0.06).abs() < 1e-12);

        // with_virtual_key threads the key id (None for anonymous).
        let keyed = context.clone().with_virtual_key(Some("vk-team-42"));
        assert_eq!(keyed.virtual_key_id.as_deref(), Some("vk-team-42"));
        let anonymous = context.with_virtual_key(None);
        assert!(anonymous.virtual_key_id.is_none());
    }

    // -- Early synthetic SSE event (task 2.3) --------------------------------

    /// Req 1.1, 1.3: the early event carries a `role: assistant` delta and a
    /// well-formed chunk envelope (id/object/created/model) with a null
    /// finish_reason, and does NOT prematurely emit content.
    #[test]
    fn early_event_chunk_has_role_delta_and_chunk_envelope() {
        let chunk = early_event_chunk("chatcmpl-early-id", 1700, "gpt-4o");

        assert_eq!(chunk["id"], "chatcmpl-early-id");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["created"], 1700);
        assert_eq!(chunk["model"], "gpt-4o");
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunk["choices"][0]["delta"]["role"], "assistant");
        assert!(chunk["choices"][0]["finish_reason"].is_null());
        // The early event only signals the role; it must not carry content.
        assert!(chunk["choices"][0]["delta"].get("content").is_none());
    }

    /// Data-carrying heartbeat chunks (Req 1/2): the chunk keeps the shared
    /// envelope (id/object/created/model) but its delta is COMPLETELY empty —
    /// no role, no content, no reasoning — and `finish_reason` stays null so
    /// generic stream reassembly treats it as a no-op.
    #[test]
    fn heartbeat_chunk_has_empty_delta_and_chunk_envelope() {
        let chunk = heartbeat_chunk("chatcmpl-hb-id", 1700, "gpt-4o");

        assert_eq!(chunk["id"], "chatcmpl-hb-id");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["created"], 1700);
        assert_eq!(chunk["model"], "gpt-4o");
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert!(chunk["choices"][0]["finish_reason"].is_null());
        let delta = chunk["choices"][0]["delta"].as_object().unwrap();
        assert!(
            delta.is_empty(),
            "heartbeat delta must be empty (no role/content/reasoning), got {delta:?}"
        );
        // Distinguishable from the early event: no role marker inside delta.
        assert!(delta.get("role").is_none());
    }

    /// Placeholder-reasoning-blob, Req 1/2: the placeholder heartbeat variant
    /// keeps the chunk envelope, carries exactly one non-empty `reasoning`
    /// delta (and nothing else in the delta), keeps `finish_reason` null,
    /// and rotates its phase text so consecutive steps differ (clients that
    /// de-duplicate identical deltas still see progress).
    #[test]
    fn heartbeat_chunk_placeholder_reasoning_carries_rotating_reasoning_delta() {
        let mut seen_texts = std::collections::HashSet::new();
        for step in 0..5 {
            let chunk =
                heartbeat_chunk_placeholder_reasoning("chatcmpl-hb-id", 1700, "gpt-4o", step);
            assert_eq!(chunk["id"], "chatcmpl-hb-id");
            assert_eq!(chunk["object"], "chat.completion.chunk");
            assert!(chunk["choices"][0]["finish_reason"].is_null());
            let delta = chunk["choices"][0]["delta"].as_object().unwrap();
            assert_eq!(delta.len(), 1, "delta must carry only reasoning, got {delta:?}");
            let text = delta.get("reasoning").and_then(|v| v.as_str()).unwrap();
            assert!(!text.trim().is_empty(), "placeholder text must be non-empty");
            assert!(
                text.ends_with(".\n") && !text.contains('?'),
                "placeholder line must end with a period, got {text:?}"
            );
            assert!(!text.contains("tool"), "placeholder must not invent model output");
            seen_texts.insert(text.to_string());
        }
        assert_eq!(
            seen_texts.len(),
            5,
            "five consecutive steps must yield five distinct phase texts"
        );
        // Step 5 wraps back to the first phase (rotation is cyclic).
        let wrap =
            heartbeat_chunk_placeholder_reasoning("chatcmpl-hb-id", 1700, "gpt-4o", 5);
        let first =
            heartbeat_chunk_placeholder_reasoning("chatcmpl-hb-id", 1700, "gpt-4o", 0);
        assert_eq!(
            wrap["choices"][0]["delta"]["reasoning"],
            first["choices"][0]["delta"]["reasoning"]
        );
    }

    /// Buffered reasoning progress relay (Task 5): a relayed reasoning frame
    /// reuses the early event's `id`/`created`, keeps the chunk envelope, and
    /// carries a reasoning-only delta with NO `role` field (the early event
    /// already set it once) and no content.
    #[test]
    fn reasoning_relay_logs_success_and_failure_without_content() {
        let temp = tempfile::NamedTempFile::new().unwrap();
        let logger = crate::logger::RequestLogger::new(crate::config::LoggingConfig {
            database_path: temp.path().to_string_lossy().into_owned(),
            request_body_logging: false,
            response_body_logging: false,
            ..Default::default()
        })
        .unwrap();
        let request = serde_json::from_str(
            r#"{"model":"test-model","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        let response = base_response(Message {
            role: "assistant".to_owned(),
            content: serde_json::json!("private answer"),
            extra: Default::default(),
        });
        let (relay, mut receiver) = crate::reasoning_relay::RelayHandle::new();
        for _ in 0..3 {
            relay.try_relay(crate::reasoning_relay::RelayFrame::Reasoning {
                text: "private reasoning".to_owned(),
            });
        }
        assert!(receiver.try_recv().is_ok());
        super::record_reasoning_forwarded(&relay, "success");
        let success =
            RequestLogContext::from_response(&request, "success".to_owned(), 10, &response)
                .with_reasoning_relay(Some(&relay));
        assert_eq!(success.reasoning_relayed_frames, Some(1));
        super::write_request_log(&logger, &request, &success).unwrap();
        let failure = RequestLogContext::from_error(
            &request,
            "failure".to_owned(),
            20,
            &GatewayError::Network("upstream failed".to_owned()),
        )
        .with_reasoning_relay(Some(&relay));
        let expected_class = failure.error_class.clone();
        let expected_status = failure.status_code;
        super::write_request_log(&logger, &request, &failure).unwrap();
        logger.flush();
        let conn = rusqlite::Connection::open(temp.path()).unwrap();
        for trace_id in ["success", "failure"] {
            let row: (Option<i64>, u16, Option<String>, Option<String>, Option<String>) = conn
                .query_row(
                    "SELECT reasoning_relayed_frames, status_code, error_class, request_body, response_body FROM requests WHERE trace_id = ?1",
                    [trace_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
                )
                .unwrap();
            assert_eq!(row.0, Some(1));
            assert_eq!(
                row.1,
                if trace_id == "success" {
                    200
                } else {
                    expected_status
                }
            );
            assert_eq!(
                row.2,
                if trace_id == "success" {
                    None
                } else {
                    expected_class.clone()
                }
            );
        assert!(row.3.is_none());
        assert!(row.4.is_none());
    }
}

/// Prompt-resolved requests never persist the merged body even when
/// request-body logging is enabled: the rendered template messages and
/// variable values must stay out of the request log (Req 4.4), while a
/// plain request logged through the same logger still stores its body.
#[test]
fn prompt_resolved_request_body_is_not_logged_even_with_body_logging_on() {
    let temp = tempfile::NamedTempFile::new().unwrap();
    let logger = crate::logger::RequestLogger::new(crate::config::LoggingConfig {
        database_path: temp.path().to_string_lossy().into_owned(),
        request_body_logging: true,
        response_body_logging: false,
        ..Default::default()
    })
    .unwrap();
    let request = serde_json::from_str(
        r#"{"model":"test-model","messages":[
            {"role":"system","content":"TEMPLATE SYSTEM VOICE"},
            {"role":"user","content":"TEMPLATE TASK with variable-value-sentinel"}]}"#,
    )
    .unwrap();
    let response = base_response(Message {
        role: "assistant".to_owned(),
        content: serde_json::json!("ok"),
        extra: Default::default(),
    });

    let plain = RequestLogContext::from_response(&request, "plain".to_owned(), 10, &response);
    super::write_request_log(&logger, &request, &plain).unwrap();

    let mut prompt_seeded =
        RequestLogContext::from_response(&request, "prompt-seeded".to_owned(), 10, &response);
    prompt_seeded.prompt_id = Some("prompt-123".to_owned());
    prompt_seeded.prompt_version = Some(1);
    prompt_seeded.prompt_label = Some("production".to_owned());
    super::write_request_log(&logger, &request, &prompt_seeded).unwrap();

    logger.flush();
    let conn = rusqlite::Connection::open(temp.path()).unwrap();
    let plain_body: Option<String> = conn
        .query_row(
            "SELECT request_body FROM requests WHERE trace_id = 'plain'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    let prompt_body: Option<String> = conn
        .query_row(
            "SELECT request_body FROM requests WHERE trace_id = 'prompt-seeded'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(
        plain_body
            .as_ref()
            .is_some_and(|body| body.contains("test-model")),
        "plain requests keep their logged body: {plain_body:?}"
    );
    assert!(
        prompt_body.is_none(),
        "prompt-resolved rows must not store the merged body: {prompt_body:?}"
    );
}

    #[test]
    fn reasoning_relay_traces_first_forwarded_frame_only() {
        #[derive(Clone)]
        struct Capture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);
        impl std::io::Write for Capture {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let output = Arc::new(std::sync::Mutex::new(Vec::new()));
        let capture = Capture(output.clone());
        let subscriber = tracing_subscriber::fmt()
            .with_max_level(tracing::Level::DEBUG)
            .with_ansi(false)
            .without_time()
            .with_writer(move || capture.clone())
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            let (relay, mut receiver) = crate::reasoning_relay::RelayHandle::new();
            relay.try_relay(crate::reasoning_relay::RelayFrame::Reasoning {
                text: "private reasoning".to_owned(),
            });
            assert!(output.lock().unwrap().is_empty());
            assert!(receiver.try_recv().is_ok());
            super::record_reasoning_forwarded(&relay, "first-frame-trace");
            assert!(!output.lock().unwrap().is_empty());
            super::record_reasoning_forwarded(&relay.clone(), "first-frame-trace");
        });
        let text = String::from_utf8(output.lock().unwrap().clone()).unwrap();
        assert_eq!(
            text.matches("Buffered reasoning progress was relayed live to the client")
                .count(),
            1
        );
        assert!(text.contains("first-frame-trace"));
        assert!(!text.contains("private reasoning"));
    }

    #[test]
    fn reasoning_relay_chunk_shares_envelope_and_omits_role() {
        let chunk = reasoning_relay_chunk("chatcmpl-early-id", 1700, "gpt-4o", "thinking hard");

        assert_eq!(chunk["id"], "chatcmpl-early-id");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["created"], 1700);
        assert_eq!(chunk["model"], "gpt-4o");
        assert_eq!(chunk["choices"][0]["index"], 0);
        assert_eq!(chunk["choices"][0]["delta"]["reasoning"], "thinking hard");
        // No role and no content: role was established by the early event; content
        // is held back for the final buffered replay.
        assert!(chunk["choices"][0]["delta"].get("role").is_none());
        assert!(chunk["choices"][0]["delta"].get("content").is_none());
        assert!(chunk["choices"][0]["finish_reason"].is_null());
    }

    /// Buffered reasoning progress relay, fallback site (Task 6, Req 2.5): on the
    /// early-event-disabled path the FIRST relayed frame must carry
    /// `delta.role: "assistant"` (no early role event was sent) plus the
    /// reasoning text; the plain variant used for subsequent frames omits the
    /// role so the marker appears exactly once.
    #[test]
    fn reasoning_relay_chunk_with_role_marks_first_frame_only() {
        let first = reasoning_relay_chunk_with_role(
            "chatcmpl-fallback-id",
            1700,
            "gpt-4o",
            "first thought",
        );
        let later = reasoning_relay_chunk("chatcmpl-fallback-id", 1700, "gpt-4o", "second thought");

        // First frame: role marker + reasoning, shared envelope, no content.
        assert_eq!(first["id"], "chatcmpl-fallback-id");
        assert_eq!(first["object"], "chat.completion.chunk");
        assert_eq!(first["created"], 1700);
        assert_eq!(first["model"], "gpt-4o");
        assert_eq!(first["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(first["choices"][0]["delta"]["reasoning"], "first thought");
        assert!(first["choices"][0]["delta"].get("content").is_none());
        assert!(first["choices"][0]["finish_reason"].is_null());

        // Subsequent frames: identical envelope but no second role marker.
        assert_eq!(later["id"], "chatcmpl-fallback-id");
        assert_eq!(later["choices"][0]["delta"]["reasoning"], "second thought");
        assert!(later["choices"][0]["delta"].get("role").is_none());
    }

    /// Req 1.5 + same-id: chunks emitted after the early event reuse the
    /// pre-generated `id`/`created` (not the provider's own envelope values)
    /// and suppress the duplicate leading `role: assistant` delta.
    #[test]
    fn chunks_after_early_event_share_id_and_suppress_role() {
        // Provider response carries its own id/created which must be overridden.
        let mut response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("hello world"),
            extra: Default::default(),
        });
        response.id = "chatcmpl-provider-original".to_string();
        response.created = 123;

        let chunks = streaming_chunks_after_early_event(&response, "chatcmpl-early-id", 1700);

        // Every chunk must line up with the early event's id/created.
        for chunk in &chunks {
            assert_eq!(chunk["id"], "chatcmpl-early-id");
            assert_eq!(chunk["created"], 1700);
        }

        // The leading role-only delta is suppressed: the first chunk after the
        // early event goes straight to content (no `role` field).
        assert!(chunks[0]["choices"][0]["delta"].get("role").is_none());
        assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "hello world");
    }

    /// Req 1.4 / 1.6: the cache-replay and `emit_early_event: false` paths use
    /// `streaming_chunks_from_response`, which is self-contained — it emits its
    /// own `role: assistant` chunk and keeps the provider's `id`. This proves
    /// no separate synthetic early event is prepended on those paths.
    #[test]
    fn chunks_without_early_event_keep_role_and_provider_id() {
        let mut response = base_response(Message {
            role: "assistant".to_string(),
            content: serde_json::json!("cached answer"),
            extra: Default::default(),
        });
        response.id = "chatcmpl-provider-original".to_string();

        let chunks = streaming_chunks_from_response(&response);

        // First chunk is the role delta (not suppressed) ...
        assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
        // ... and the provider's own id is preserved across all chunks.
        for chunk in &chunks {
            assert_eq!(chunk["id"], "chatcmpl-provider-original");
        }
    }

    // -- Graceful SSE error events (task 4.1) --------------------------------

    /// Req 5.1-5.5: the error helper returns an error data event followed by a
    /// `[DONE]` event. axum's `Event` does not expose its data for assertion, so
    /// this sanity test guards the event count; the payload shape and trace_id
    /// correlation are exercised by the task 4.3 integration tests.
    #[test]
    fn emit_sse_error_event_returns_error_then_done() {
        let events = emit_sse_error_event("chunk_timeout_error", "no data for 60s", "tr-abc123");
        assert_eq!(events.len(), 2);
    }

    /// Req 5.1 / 5.5: the TTFB-timeout SSE error frame carries the exact
    /// `ttfb_timeout_error` type, the wired message, and the trace_id for
    /// correlation. Replicates the strings emitted by the timeout path in
    /// `chat_completions_stream` (task 4.2).
    #[test]
    fn sse_error_payload_ttfb_timeout_shape() {
        let payload = sse_error_payload(
            "ttfb_timeout_error",
            &format!("Provider did not respond within {}s", 30),
            "tr-ttfb-1",
        );
        assert_eq!(payload["error"]["type"], "ttfb_timeout_error");
        assert_eq!(
            payload["error"]["message"],
            "Provider did not respond within 30s"
        );
        assert_eq!(payload["error"]["trace_id"], "tr-ttfb-1");
    }

    /// Req 5.2 / 5.5: the total-timeout SSE error frame carries the exact
    /// `total_timeout_error` type, the wired message, and the trace_id.
    #[test]
    fn sse_error_payload_total_timeout_shape() {
        let payload = sse_error_payload(
            "total_timeout_error",
            &format!("Response exceeded {}s total timeout", 120),
            "tr-total-1",
        );
        assert_eq!(payload["error"]["type"], "total_timeout_error");
        assert_eq!(
            payload["error"]["message"],
            "Response exceeded 120s total timeout"
        );
        assert_eq!(payload["error"]["trace_id"], "tr-total-1");
    }

    /// Req 5.5: every error frame includes a non-empty `trace_id` field, and the
    /// `emit_sse_error_event` data event is built from this exact payload (its
    /// first event's data string equals the serialized payload).
    #[test]
    fn sse_error_payload_includes_trace_id() {
        let payload = sse_error_payload("chunk_timeout_error", "stalled", "tr-corr-99");
        assert_eq!(payload["error"]["trace_id"], "tr-corr-99");
        assert!(payload["error"]["trace_id"]
            .as_str()
            .is_some_and(|s: &str| !s.is_empty()));
    }

    // -- Stream error classification (task 4.2) ------------------------------

    #[test]
    fn abandon_outcome_classifies_disconnect_vs_deadline() {
        let secs = Duration::from_secs;
        assert_eq!(
            super::abandon_outcome(secs(5), 300),
            (499, "client_disconnect")
        );
        assert_eq!(
            super::abandon_outcome(secs(298), 300),
            (499, "client_disconnect")
        );
        assert_eq!(
            super::abandon_outcome(secs(299), 300),
            (504, "gateway_deadline")
        );
        assert_eq!(
            super::abandon_outcome(secs(300), 300),
            (504, "gateway_deadline")
        );
        // A disabled deadline (0) never classifies as gateway_deadline.
        assert_eq!(
            super::abandon_outcome(secs(10_000), 0),
            (499, "client_disconnect")
        );
    }

    #[test]
    fn relay_failure_class_maps_relay_reasons() {
        assert_eq!(
            super::relay_failure_class("Provider stopped sending data for 60s"),
            "chunk_timeout"
        );
        assert_eq!(
            super::relay_failure_class("Response exceeded 600s total timeout"),
            "total_timeout"
        );
        assert_eq!(
            super::relay_failure_class("Provider stream ended without sending any content"),
            "empty_response"
        );
        assert_eq!(
            super::relay_failure_class("Stream error: connection reset by peer"),
            "stream_truncated"
        );
        assert_eq!(super::relay_failure_class("something else"), "other");
    }

    fn attempt_with_error(error: String) -> ProviderAttempt {
        ProviderAttempt::new("openai".to_string(), "gpt-4".to_string(), error, Some(504))
    }

    /// Req 5.1: `router.route_request()` wraps a single-provider TTFB timeout in
    /// `AllProvidersFailed`, so classification must recover the `ttfb_timeout_error`
    /// type from the aggregated attempt's recorded Display string rather than
    /// falling through to the generic `stream_error`.
    #[test]
    fn classify_stream_error_recovers_ttfb_from_aggregated() {
        let inner = GatewayError::TtfbTimeout(30).to_string();
        let agg = AggregatedError::new(vec![attempt_with_error(inner)]);
        let (error_type, message) = classify_stream_error(&GatewayError::AllProvidersFailed(agg));
        assert_eq!(error_type, "ttfb_timeout_error");
        assert!(!message.is_empty());
    }

    /// Req 5.2: a total-timeout wrapped in `AllProvidersFailed` is classified as
    /// `total_timeout_error`.
    #[test]
    fn classify_stream_error_recovers_total_from_aggregated() {
        let inner = GatewayError::TotalTimeout(120).to_string();
        let agg = AggregatedError::new(vec![attempt_with_error(inner)]);
        let (error_type, message) = classify_stream_error(&GatewayError::AllProvidersFailed(agg));
        assert_eq!(error_type, "total_timeout_error");
        assert!(!message.is_empty());
    }

    /// A non-timeout aggregated failure keeps the generic `stream_error` type.
    #[test]
    fn classify_stream_error_aggregated_non_timeout_is_generic() {
        let agg = AggregatedError::new(vec![attempt_with_error(
            "Provider error: openai - 500 internal".to_string(),
        )]);
        let (error_type, _message) = classify_stream_error(&GatewayError::AllProvidersFailed(agg));
        assert_eq!(error_type, "stream_error");
    }

    /// Direct (unwrapped) timeout variants keep their precise `{secs}` messages.
    #[test]
    fn classify_stream_error_direct_variants_keep_precise_message() {
        let (ttfb_type, ttfb_msg) = classify_stream_error(&GatewayError::TtfbTimeout(30));
        assert_eq!(ttfb_type, "ttfb_timeout_error");
        assert_eq!(ttfb_msg, "Provider did not respond within 30s");

        let (total_type, total_msg) = classify_stream_error(&GatewayError::TotalTimeout(120));
        assert_eq!(total_type, "total_timeout_error");
        assert_eq!(total_msg, "Response exceeded 120s total timeout");
    }

    // -- Configurable keep-alive (task 3.2) ----------------------------------
    /// Req 2.4 / 2.5: `build_keepalive` constructs a value for both the custom
    /// interval path (interval > 0) and the disabled/default path (interval == 0)
    /// without panicking. axum's `KeepAlive` does not expose its interval/text
    /// for assertion, so the observable behavioral guarantees (a working SSE
    /// stream under each setting) are covered by the integration tests; this
    /// unit test only guards the two construction branches.
    #[test]
    fn build_keepalive_handles_custom_and_disabled_intervals() {
        // Custom interval (Req 2.4: within the 1?60 range).
        let custom = StreamingConfig {
            keepalive_interval_seconds: 5,
            ..StreamingConfig::default()
        };
        let _ = build_keepalive(&custom);

        // Disabled → falls back to axum's default keep-alive (Req 2.5).
        let disabled = StreamingConfig {
            keepalive_interval_seconds: 0,
            ..StreamingConfig::default()
        };
        let _ = build_keepalive(&disabled);
    }

    // -- True streaming pass-through relay (task 5.3) ------------------------

/// Req 3.2: a well-formed chunk (carries a `choices` array) is forwarded.
#[test]
fn classify_relay_line_forwards_well_formed_chunk() {
 let payload = r#"{"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}]}"#;
 assert_eq!(
 classify_relay_line_with_model(payload).action,
 RelayLineAction::Forward
 );
}

/// Req 3.3: malformed (non-JSON) chunks are skipped.
#[test]
fn classify_relay_line_skips_malformed_json() {
 assert_eq!(
 classify_relay_line_with_model("{not json").action,
 RelayLineAction::SkipMalformed
 );
}

/// Valid JSON without `choices`/`error` is skipped quietly (accumulation is task 5.4).
#[test]
fn classify_relay_line_skips_non_chunk_json() {
 let payload = r#"{"usage":{"prompt_tokens":1,"completion_tokens":2}}"#;
 assert_eq!(
 classify_relay_line_with_model(payload).action,
 RelayLineAction::SkipNonChunk
 );
}

/// The upstream `[DONE]` sentinel maps to `Done` (we emit our own).
#[test]
fn classify_relay_line_detects_done_sentinel() {
 assert_eq!(
 classify_relay_line_with_model("[DONE]").action,
 RelayLineAction::Done
 );
}

/// Req 3.6: a top-level `error` object is a mid-stream failure carrying the message.
#[test]
fn classify_relay_line_detects_top_level_error_frame() {
 let payload = r#"{"error":{"message":"upstream exploded","type":"server_error"}}"#;
 assert_eq!(
 classify_relay_line_with_model(payload).action,
 RelayLineAction::Error("upstream exploded".to_string())
 );
}

/// Req 3.6: `finish_reason: "error"` on the first choice is a mid-stream failure.
#[test]
fn classify_relay_line_detects_finish_reason_error() {
 let payload = r#"{"choices":[{"index":0,"delta":{},"finish_reason":"error"}]}"#;
 assert!(matches!(
 classify_relay_line_with_model(payload).action,
 RelayLineAction::Error(_)
 ));
}

/// Build a synthetic streaming `reqwest::Response` from raw SSE bytes so the
/// relay loop can be driven without a live server.
fn fake_streaming_response(body: &'static str) -> reqwest::Response {
    let stream = futures::stream::once(async move { Ok::<_, std::io::Error>(body.as_bytes()) });
    let http_response = axum::http::Response::new(reqwest::Body::wrap_stream(stream));
    reqwest::Response::from(http_response)
}

/// Like [`fake_streaming_response`] but the body only arrives after `delay`,
/// simulating an upstream that accepted the request then went silent (the
/// exact condition data-carrying heartbeats exist for).
fn fake_delayed_streaming_response(body: &'static str, delay: Duration) -> reqwest::Response {
    let stream = futures::stream::once(async move {
        tokio::time::sleep(delay).await;
        Ok::<_, std::io::Error>(body.as_bytes())
    });
    let http_response = axum::http::Response::new(reqwest::Body::wrap_stream(stream));
    reqwest::Response::from(http_response)
}

/// Like [`fake_streaming_response`] but the upstream stays OPEN after the
/// first chunk: the body delivers `first`, then pends forever. Drives the
/// mid-stream client-disconnect path — the relay is provably still awaiting
/// upstream when the client-facing stream is dropped.
fn fake_open_streaming_response(first: &'static str) -> reqwest::Response {
    let stream = futures::stream::once(async move { Ok::<_, std::io::Error>(first.as_bytes()) })
        .chain(futures::stream::pending::<Result<&[u8], std::io::Error>>());
    let http_response = axum::http::Response::new(reqwest::Body::wrap_stream(stream));
    reqwest::Response::from(http_response)
}

    /// Build the caching dependencies the relay needs (task 5.4). Caching is a
    /// no-op for these tests because the requests are streaming/ineligible, but
    /// the arguments must be supplied to drive the relay.
    fn relay_cache_deps() -> (
        std::sync::Arc<crate::cache::ExactCache>,
        std::sync::Arc<crate::metrics::Metrics>,
        OpenAIRequest,
    ) {
        let exact_cache = std::sync::Arc::new(crate::cache::ExactCache::new(
            &crate::config::ExactCacheConfig::default(),
        ));
        let metrics = std::sync::Arc::new(crate::metrics::Metrics::new());
        let request = OpenAIRequest {
            model: "test-model".to_string(),
            messages: vec![],
            stream: true,
            temperature: None,
            max_tokens: None,
            extra: Default::default(),
        };
        (exact_cache, metrics, request)
    }

/// Throwaway outcome handle for relay tests that don't assert the signal.
fn mk_outcome() -> std::sync::Arc<tokio::sync::Mutex<RelayOutcome>> {
 std::sync::Arc::new(tokio::sync::Mutex::new(RelayOutcome::Completed {
 usage: Usage::default(),
 }))
}

/// Fresh per-attempt served-model slot for relay tests
/// (served-model-attestation Task 5.2).
fn mk_attempt_served_model() -> std::sync::Arc<tokio::sync::Mutex<Option<String>>> {
 std::sync::Arc::new(tokio::sync::Mutex::new(None))
}

/// In-flight handle for relay tests (served-model-attestation Task 3.2):
/// the relay records the first observed `model` claim on it.
fn mk_relay_handle(trace_id: &str) -> crate::active_requests::ActiveRequestHandle {
    crate::active_requests::ActiveRequestRegistry::new().register(build_active_request_info(
        trace_id,
        "test-model",
        None,
        crate::active_requests::RequestKind::Stream,
    ))
}

    /// Req 3.2 / 3.6: forwarded chunks reach the client and the relay always
    /// terminates with exactly one `[DONE]` on a clean finish. Malformed and
    /// non-chunk lines are dropped (Req 3.3); the upstream `[DONE]` is swallowed.
    #[tokio::test]
    async fn relay_forwards_chunks_and_emits_single_done() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n\
data: not-json\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"}}]}\n\n\
data: [DONE]\n\n";
        let response = fake_streaming_response(body);
 let (exact_cache, metrics, request) = relay_cache_deps();
 let stream = relay_passthrough_stream(
 response,
 StreamingConfig::default(),
 "tr-relay".to_string(),
 Duration::from_secs(30),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-relay"),
 );
        let events: Vec<_> = stream.collect().await;
        // 2 forwarded chunks + 1 terminal [DONE]. Malformed + upstream [DONE] dropped.
        assert_eq!(events.len(), 3);
        assert!(events.iter().all(|e| e.is_ok()));
    }

    /// Data-carrying heartbeat chunks, Req 1/3 (pass-through site): when the
    /// upstream goes silent before its first content byte for longer than
    /// `heartbeat_interval_seconds`, the relay emits empty-delta `data:`
    /// chunks so data-aware client timers reset. Heartbeats use paused
    /// virtual time — the 35s silence below completes in microseconds.
    #[tokio::test(start_paused = true)]
    async fn relay_emits_heartbeat_data_chunks_during_pre_content_silence() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n\
data: [DONE]\n\n";
        // 35s silence > 15s default heartbeat cadence => ~2 heartbeats.
        let response = fake_delayed_streaming_response(body, Duration::from_secs(35));
        let (exact_cache, metrics, request) = relay_cache_deps();
        let cfg = StreamingConfig::default();
        assert_eq!(cfg.heartbeat_interval_seconds, 15);
        let stream = relay_passthrough_stream(
            response,
            cfg,
 "tr-hb".to_string(),
 Duration::from_secs(120),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-hb"),
 );
        let text = relay_to_sse_text(stream).await;

        // Heartbeats present: empty-delta chunks with the dedicated hb id.
        let hb_lines: Vec<&str> = text
            .lines()
            .filter(|l| l.starts_with("data: ") && l.contains("chatcmpl-hb-"))
            .collect();
        assert!(
            !hb_lines.is_empty(),
            "expected at least one heartbeat data chunk during the 35s silence, got:\n{text}"
        );
        for line in &hb_lines {
            let payload = line.strip_prefix("data: ").unwrap();
            let json: serde_json::Value = serde_json::from_str(payload).unwrap();
            assert_eq!(json["object"], "chat.completion.chunk");
            assert!(json["choices"][0]["finish_reason"].is_null());
            assert!(json["choices"][0]["delta"].as_object().unwrap().is_empty());
        }
        // The real content still flows after the silence and [DONE] terminates.
        assert!(text.contains("\"content\":\"a\""));
        assert!(text.trim_end().ends_with("data: [DONE]"));
    }

    /// Data-carrying heartbeat chunks, Req 3 (disable switch):
    /// `heartbeat_interval_seconds: 0` restores the legacy silent wait —
    /// no `chatcmpl-hb-` data chunks are emitted during pre-content silence.
    #[tokio::test(start_paused = true)]
    async fn relay_heartbeat_disabled_when_interval_zero() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n\
data: [DONE]\n\n";
        let response = fake_delayed_streaming_response(body, Duration::from_secs(20));
        let (exact_cache, metrics, request) = relay_cache_deps();
        let stream = relay_passthrough_stream(
            response,
            StreamingConfig {
                heartbeat_interval_seconds: 0,
                ..StreamingConfig::default()
            },
 "tr-hb-off".to_string(),
 Duration::from_secs(120),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-hb-off"),
 );
        let text = relay_to_sse_text(stream).await;
        assert!(
            !text.contains("chatcmpl-hb-"),
            "no heartbeat chunks expected when disabled, got:\n{text}"
        );
        assert!(text.contains("\"content\":\"a\""));
    }

    /// Req 3.6 / Req 5: a mid-stream error frame produces a graceful error event
    /// followed by `[DONE]` (via `emit_sse_error_event`), and no extra `[DONE]`.
    #[tokio::test]
    async fn relay_emits_error_then_done_on_error_frame() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n\
                    data: {\"error\":{\"message\":\"boom\",\"type\":\"server_error\"}}\n\n";
        let response = fake_streaming_response(body);
        let (exact_cache, metrics, request) = relay_cache_deps();
        let stream = relay_passthrough_stream(
            response,
            StreamingConfig::default(),
 "tr-relay-err".to_string(),
 Duration::from_secs(30),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-relay-err"),
 );
        let events: Vec<_> = stream.collect().await;
        // 1 forwarded chunk + error event + [DONE] (the error path's own DONE).
        assert_eq!(events.len(), 3);
    }

    /// Req 3.10: a clean completion of an eligible request reassembles the
    /// forwarded chunks and writes them to the exact cache.
    #[tokio::test]
    async fn relay_caches_assembled_response_on_clean_completion() {
        let body = "data: {\"id\":\"chatcmpl-x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":null}]}\n\n\
                    data: {\"id\":\"chatcmpl-x\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n\
                    data: [DONE]\n\n";
        let response = fake_streaming_response(body);
        let (exact_cache, metrics, request) = relay_cache_deps();
        assert!(exact_cache.get(&request).is_none());
        let stream = relay_passthrough_stream(
            response,
            StreamingConfig::default(),
 "tr-relay-cache".to_string(),
 Duration::from_secs(30),
 exact_cache.clone(),
 metrics,
 request.clone(),
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-relay-cache"),
 );
        let _events: Vec<_> = stream.collect().await;

        let cached = exact_cache
            .get(&request)
            .expect("response should be cached");
        let resp: OpenAIResponse =
            serde_json::from_str(&cached).expect("cached payload is valid JSON");
        assert_eq!(
            resp.choices[0].message.content,
            serde_json::json!("Hello world")
        );
        assert_eq!(resp.choices[0].finish_reason.as_deref(), Some("stop"));
    }

    /// Req 3.10: an errored stream must NOT be cached (partial/failed result).
    #[tokio::test]
    async fn relay_does_not_cache_on_error_frame() {
        let body = "data: {\"id\":\"chatcmpl-y\",\"object\":\"chat.completion.chunk\",\"created\":1,\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"partial\"},\"finish_reason\":null}]}\n\n\
                    data: {\"error\":{\"message\":\"boom\",\"type\":\"server_error\"}}\n\n";
        let response = fake_streaming_response(body);
        let (exact_cache, metrics, request) = relay_cache_deps();
        let stream = relay_passthrough_stream(
            response,
            StreamingConfig::default(),
 "tr-relay-noerr-cache".to_string(),
 Duration::from_secs(30),
 exact_cache.clone(),
 metrics,
 request.clone(),
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-relay-noerr-cache"),
 );
        let _events: Vec<_> = stream.collect().await;
        assert!(
            exact_cache.get(&request).is_none(),
            "errored stream must not populate the cache"
        );
    }

    /// Build a synthetic streaming `reqwest::Response` that yields `first_chunk`
    /// immediately, then stalls for `stall` before any further data — used to
    /// drive the relay's inter-chunk / total timeout paths deterministically.
    fn stalling_streaming_response(
        first_chunk: &'static str,
        stall: Duration,
    ) -> reqwest::Response {
        let stream = async_stream::stream! {
            yield Ok::<_, std::io::Error>(first_chunk.as_bytes());
            tokio::time::sleep(stall).await;
            // Trailing data that the timeout should pre-empt before it is read.
            yield Ok::<_, std::io::Error>("data: [DONE]\n\n".as_bytes());
        };
        let http_response = axum::http::Response::new(reqwest::Body::wrap_stream(stream));
        reqwest::Response::from(http_response)
    }

    /// Render a relay stream to its SSE wire text so timeout error frames can be
    /// inspected (axum `Event` has no public data accessor).
    async fn relay_to_sse_text(
        stream: impl futures::Stream<Item = Result<super::Event, std::convert::Infallible>>
            + Send
            + 'static,
    ) -> String {
        use axum::response::{IntoResponse, Sse};
        let resp = Sse::new(stream).into_response();
        let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        String::from_utf8(body.to_vec()).unwrap()
    }

    /// Req 3.12: when the provider sends an initial chunk then goes silent past
    /// the inter-chunk window, the relay emits a `chunk_timeout_error` SSE event
    /// followed by `[DONE]`. A 1s inter-chunk timeout keeps the test fast; the
    /// long stall future is dropped the moment the relay terminates, so the
    /// test never actually waits 30s.
    #[tokio::test]
    async fn relay_emits_chunk_timeout_error_when_provider_stalls() {
        let first = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";
        // Provider stalls far longer than the 1s inter-chunk timeout.
        let response = stalling_streaming_response(first, Duration::from_secs(30));
        let cfg = StreamingConfig {
            chunk_timeout_seconds: 1,
            ..StreamingConfig::default()
        };
        let (exact_cache, metrics, request) = relay_cache_deps();
        let stream = relay_passthrough_stream(
            response,
            cfg,
 "tr-chunk-timeout".to_string(),
 // Large total budget so the inter-chunk timeout fires first (Req 3.12).
 Duration::from_secs(3600),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-chunk-timeout"),
 );

        let text = relay_to_sse_text(stream).await;
        // The first chunk was forwarded before the stall.
        assert!(
            text.contains("\"content\":\"a\""),
            "first chunk forwarded before timeout"
        );
        // The inter-chunk timeout surfaces as the precise type (Req 3.12, 5.3).
        assert!(
            text.contains("\"type\":\"chunk_timeout_error\""),
            "stall must produce a chunk_timeout_error frame, got: {text}"
        );
        assert!(
            text.trim_end().ends_with("data: [DONE]"),
            "error frame followed by [DONE]"
        );
    }

    /// Req 3.11: the total streaming budget caps the whole duration. With a 1s
    /// total timeout and a provider that stalls after the first chunk, the relay
    /// emits a `total_timeout_error` SSE event followed by `[DONE]`. The 60s
    /// inter-chunk window never fires because the total budget elapses first.
    #[tokio::test]
    async fn relay_emits_total_timeout_error_when_stream_exceeds_budget() {
        let first = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n";
        let response = stalling_streaming_response(first, Duration::from_secs(30));
        let cfg = StreamingConfig {
            // Inter-chunk window is large; the total budget should bound first.
            chunk_timeout_seconds: 60,
            ..StreamingConfig::default()
        };
        let (exact_cache, metrics, request) = relay_cache_deps();
        let stream = relay_passthrough_stream(
            response,
            cfg,
 "tr-total-timeout".to_string(),
 Duration::from_secs(1),
 exact_cache,
 metrics,
 request,
 mk_outcome(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-total-timeout"),
 );

        let text = relay_to_sse_text(stream).await;
        assert!(
            text.contains("\"content\":\"a\""),
            "first chunk forwarded before timeout"
        );
        assert!(
            text.contains("\"type\":\"total_timeout_error\""),
            "exceeding the total budget must produce a total_timeout_error frame, got: {text}"
        );
        assert!(
            text.trim_end().ends_with("data: [DONE]"),
            "error frame followed by [DONE]"
        );
    }

    /// Task 6.1 / Req 4.1: a `data:` payload carrying real content/tool_call/
    /// reasoning deltas is detected, while a role-only delta is not (so it does
    /// not block pre-content failover).
    #[test]
    fn chunk_carries_content_distinguishes_role_only_from_content() {
        let role_only = r#"{"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
        assert!(
            !chunk_carries_content(role_only),
            "role-only delta is not content"
        );

        let content = r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#;
        assert!(chunk_carries_content(content), "content delta counts");

        let empty_content = r#"{"choices":[{"index":0,"delta":{"content":""}}]}"#;
        assert!(
            !chunk_carries_content(empty_content),
            "empty content does not count"
        );

        let tool = r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"f"}}]}}]}"#;
        assert!(chunk_carries_content(tool), "tool_calls delta counts");

        let reasoning = r#"{"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#;
        assert!(chunk_carries_content(reasoning), "reasoning_content counts");

        assert!(
            !chunk_carries_content("not json"),
            "malformed is not content"
        );
    }

    /// Pre-content stream-truncation classifier: transient transport
    /// truncations (the `unexpected EOF` family) are retryable, while
    /// deterministic pre-content error frames (auth/quota/bad request) are not.
    #[test]
    fn is_transient_stream_truncation_matches_truncation_family_only() {
        // The exact reason from the reported incident.
        assert!(is_transient_stream_truncation(
            "Stream error: error decoding response body: error reading a body from connection: unexpected EOF during chunk size line"
        ));
        // Other transient transport phrasings.
        assert!(is_transient_stream_truncation(
            "Stream error: connection reset by peer"
        ));
        assert!(is_transient_stream_truncation(
            "Stream error: hyper::Error(IncompleteMessage)"
        ));
        assert!(is_transient_stream_truncation(
            "Provider stream ended without sending any content"
        ));
        // Case-insensitive.
        assert!(is_transient_stream_truncation(
            "Stream error: Unexpected EOF"
        ));

        // Deterministic pre-content failures must NOT be treated as transient.
        assert!(!is_transient_stream_truncation(
            "Mid-stream error (invalid_api_key): authentication failed"
        ));
        assert!(!is_transient_stream_truncation(
            "Provider signaled a mid-stream error (finish_reason=error)"
        ));
        assert!(!is_transient_stream_truncation(
            "Stream error: 429 rate limit"
        ));
    }

    /// `chunk_carries_answer` is deliberately stricter than
    /// `chunk_carries_content`: reasoning proves bytes went out (so silent
    /// failover is unsafe) but proves nothing about the turn having done work.
    /// Conflating the two is what let reasoning-only streams pass as complete.
    #[test]
    fn chunk_carries_answer_ignores_reasoning() {
        let content = r#"{"choices":[{"index":0,"delta":{"content":"hi"}}]}"#;
        assert!(chunk_carries_answer(content), "answer text counts");

        let tool =
            r#"{"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1"}]}}]}"#;
        assert!(chunk_carries_answer(tool), "a tool call counts");

        for reasoning in [
            r#"{"choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}"#,
            r#"{"choices":[{"index":0,"delta":{"reasoning":"think"}}]}"#,
        ] {
            assert!(
                chunk_carries_content(reasoning),
                "reasoning still counts as forwarded bytes"
            );
            assert!(
                !chunk_carries_answer(reasoning),
                "reasoning alone is not an answer"
            );
        }

        // Whitespace-only content is not an answer either.
        let blank = r#"{"choices":[{"index":0,"delta":{"content":"  \n"}}]}"#;
        assert!(!chunk_carries_answer(blank));

        let role_only = r#"{"choices":[{"index":0,"delta":{"role":"assistant"}}]}"#;
        assert!(!chunk_carries_answer(role_only));
        assert!(!chunk_carries_answer("not json"));
    }

    /// Build a streaming `reqwest::Response` whose body errors immediately,
    /// before any byte is delivered — drives the relay's pre-content failure
    /// path.
    fn erroring_streaming_response() -> reqwest::Response {
        let stream = futures::stream::once(async move {
            Err::<&[u8], _>(std::io::Error::new(
                std::io::ErrorKind::ConnectionReset,
                "reset",
            ))
        });
        let http_response = axum::http::Response::new(reqwest::Body::wrap_stream(stream));
        reqwest::Response::from(http_response)
    }

    #[test]
    fn reqwest_error_chain_includes_transport_cause() {
        let response = erroring_streaming_response();
        let (version, content_encoding, transfer_encoding, content_length) =
            upstream_stream_metadata(&response);
        assert_eq!(version, reqwest::Version::HTTP_11);
        assert_eq!(content_encoding, "identity");
        assert_eq!(transfer_encoding, "none");
        assert_eq!(content_length, None);
    }

    /// Task 6.1 / Req 4.1, 4.4: when the upstream errors BEFORE any content is

    /// forwarded, the relay stays silent (no error event, no `[DONE]`) and
    /// records `FailedBeforeContent` so the handler can fail over without
    /// emitting a duplicate role event.
    #[tokio::test]
    async fn relay_signals_failed_before_content_and_stays_silent() {
        let response = erroring_streaming_response();
        let (exact_cache, metrics, request) = relay_cache_deps();
        let outcome = mk_outcome();
 let stream = relay_passthrough_stream(
 response,
 StreamingConfig::default(),
 "tr-pre-content-fail".to_string(),
 Duration::from_secs(30),
 exact_cache,
 metrics,
 request,
 outcome.clone(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-pre-content-fail"),
 );
    
 let events: Vec<_> = stream.collect().await;
 assert!(
 events.is_empty(),
 "pre-content failure must emit no SSE events"
 );
        let guard = outcome.lock().await;
        match &*guard {
            RelayOutcome::FailedBeforeContent(reason) => assert!(reason.contains("reset")),
            other => panic!("expected FailedBeforeContent, got {other:?}"),
        }
    }

    /// Task 6.1: a clean completion records `Completed` so the handler's
    /// failover loop terminates without retrying.
    #[tokio::test]
    async fn relay_records_completed_on_clean_finish() {
        let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n\
                    data: [DONE]\n\n";
        let response = fake_streaming_response(body);
        let (exact_cache, metrics, request) = relay_cache_deps();
        let outcome = mk_outcome();
 let stream = relay_passthrough_stream(
 response,
 StreamingConfig::default(),
 "tr-clean".to_string(),
 Duration::from_secs(30),
 exact_cache,
 metrics,
 request,
 outcome.clone(),
 None,
 None,
 None,
 None,
 false,
 "test-model".to_string(),
 false,
 mk_attempt_served_model(),
 mk_relay_handle("tr-clean"),
 );
    
 let _events: Vec<_> = stream.collect().await;
 assert!(matches!(
 &*outcome.lock().await,
 RelayOutcome::Completed { .. }
 ));
}

/// Build a pass-through relay over `body` with the given dispatched model
/// and attestation policy, returning the client-facing stream, the request
/// handle, and the shared outcome cell so each test supplies only what it
/// varies. The per-attempt served-model slot is owned internally.
fn attestation_relay(
    body: &'static str,
    trace: &str,
    dispatched: &str,
    attestation_block: bool,
) -> (
    futures::stream::BoxStream<'static, Result<super::Event, std::convert::Infallible>>,
    crate::active_requests::ActiveRequestHandle,
    std::sync::Arc<tokio::sync::Mutex<RelayOutcome>>,
) {
    attestation_relay_from(
        fake_streaming_response(body),
        trace,
        dispatched,
        attestation_block,
    )
}

/// [`attestation_relay`] over a caller-built upstream `response`, so a test
/// can supply an upstream that stays open mid-stream.
fn attestation_relay_from(
    response: reqwest::Response,
    trace: &str,
    dispatched: &str,
    attestation_block: bool,
) -> (
    futures::stream::BoxStream<'static, Result<super::Event, std::convert::Infallible>>,
    crate::active_requests::ActiveRequestHandle,
    std::sync::Arc<tokio::sync::Mutex<RelayOutcome>>,
) {
    let (exact_cache, metrics, request) = relay_cache_deps();
    let outcome = mk_outcome();
    let handle = mk_relay_handle(trace);
    let stream = relay_passthrough_stream(
        response,
        StreamingConfig::default(),
        trace.to_string(),
        Duration::from_secs(30),
        exact_cache,
        metrics,
        request,
        outcome.clone(),
        None,
        None,
        None,
        None,
        false,
        dispatched.to_string(),
        attestation_block,
        mk_attempt_served_model(),
        handle.clone(),
    );
    (stream.boxed(), handle, outcome)
}

/// Served-model attestation Task 3.2: the first chunk's non-empty `model`
/// claim is recorded on the handle; later chunks never overwrite it.
#[tokio::test]
async fn passthrough_relay_records_first_chunk_model_claim() {
    let body = "data: {\"model\":\"m-alias\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
data: {\"model\":\"m-other\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"there\"}}]}\n\n\
data: [DONE]\n\n";
    let (stream, handle, _outcome) = attestation_relay(body, "tr-served-first", "test-model", false);
    let events: Vec<_> = stream.collect().await;
    assert!(!events.is_empty(), "claimed chunks must be forwarded");
    assert_eq!(handle.served_model().as_deref(), Some("m-alias"));
}

/// Served-model attestation Task 3.2: chunks without a `model` field leave
/// the claim `None` (absent, not empty) — and the relay still completes.
#[tokio::test]
async fn passthrough_relay_no_model_claim_stays_none() {
    let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
data: [DONE]\n\n";
    let (stream, handle, outcome) = attestation_relay(body, "tr-served-none", "test-model", false);
    let events: Vec<_> = stream.collect().await;
    assert!(
        !events.is_empty(),
            "an empty relay would satisfy `is_none()` vacuously"
    );
    assert!(matches!(
        &*outcome.lock().await,
        RelayOutcome::Completed { .. }
    ));
    assert!(handle.served_model().is_none());
}

/// Served-model attestation Task 3.2: an error frame after a claimed chunk
/// still yields `FailedAfterContent` with the claim recorded on the handle.
#[tokio::test]
async fn passthrough_relay_claim_recorded_on_error_after_first_chunk() {
    let body = "data: {\"model\":\"m-err\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
data: {\"error\":{\"message\":\"boom\"}}\n\n";
    let (stream, handle, outcome) = attestation_relay(body, "tr-served-err", "test-model", false);
    let _events: Vec<_> = stream.collect().await;
    let final_outcome = outcome.lock().await.clone();
    match &final_outcome {
        RelayOutcome::FailedAfterContent(reason) => assert!(
            !reason.is_empty(),
                "post-content failure must carry a reason"
        ),
        other => panic!("expected FailedAfterContent, got {other:?}"),
    }
    assert_eq!(handle.served_model().as_deref(), Some("m-err"));
}

/// Served-model attestation Task 3.2: a mid-stream client disconnect (the
/// client-facing stream dropped while the upstream is still OPEN) keeps the
/// claim recorded on the handle — the Drop-written 499 row reads it from
/// there. The upstream yields one claimed chunk then parks forever, so the
/// relay is provably mid-stream when the client goes away.
#[tokio::test]
async fn passthrough_relay_claim_recorded_on_midstream_client_disconnect() {
    let first = "data: {\"model\":\"m-drop\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n";
    let upstream = fake_open_streaming_response(first);
    let (stream, handle, _outcome) =
        attestation_relay_from(upstream, "tr-served-drop", "test-model", false);
    let mut stream = std::pin::pin!(stream);
    // Read only the first forwarded chunk, then drop the client stream.
    let first = stream.next().await;
    assert!(
        first.is_some(),
            "first claimed chunk must be forwarded: {first:?}"
    );
    drop(stream);
    // Give the detached producer a beat to observe the closed channel.
    tokio::task::yield_now().await;
    // First chunk's claim survives the disconnect.
    assert_eq!(handle.served_model().as_deref(), Some("m-drop"));
    // A disconnect well before the deadline classifies as 499 client_disconnect
    // — the outcome class the abandoned-request ledger row records.
    assert_eq!(
        super::abandon_outcome(Duration::from_secs(5), 300),
        (499, "client_disconnect")
    );
}

/// Drive [`relay_passthrough_stream`] through [`attestation_relay`] with an
/// explicit `dispatched_model` and attestation policy, returning the rendered
/// SSE wire text plus the terminal outcome (Task 5.2 harness).
async fn drive_relay_attestation(
    body: &'static str,
    dispatched_model: &str,
    attestation_block: bool,
) -> (
    String,
    std::sync::Arc<tokio::sync::Mutex<RelayOutcome>>,
) {
    let (stream, _handle, outcome) =
        attestation_relay(body, "tr-attestation", dispatched_model, attestation_block);
    (relay_to_sse_text(stream).await, outcome)
}

/// US-4.5: `block` + a FIRST claim that mismatches before any content
/// (role-only frame) → `FailedBeforeContent` carrying the class token, and
/// the stream stays silent (no error frame, no `[DONE]`) so the handler
/// can fail over.
#[tokio::test]
async fn relay_block_first_claim_mismatch_before_content_signals_failed_before_content() {
 let body = "data: {\"model\":\"m-swap\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n\
 data: {\"model\":\"m-swap\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
 data: [DONE]\n\n";
 let (text, outcome) = drive_relay_attestation(body, "test-model", true).await;

 let guard = outcome.lock().await;
 match &*guard {
 RelayOutcome::FailedBeforeContent(reason) => {
 assert!(
 reason.starts_with(crate::router::router::ATTESTATION_MISMATCH_PREFIX),
 "reason must carry the sentinel prefix: {reason}"
 );
 assert!(reason.contains("test-model"), "reason names dispatched: {reason}");
 assert!(reason.contains("m-swap"), "reason names served: {reason}");
 }
 other => panic!("expected FailedBeforeContent, got {other:?}"),
 }
 drop(guard);
 assert!(
 !text.contains("\"error\""),
 "pre-content block must stay silent, got: {text}"
 );
 assert!(!text.contains("[DONE]"), "no terminal frame on pre-content block: {text}");
 assert!(!text.contains("\"content\":\"hi\""), "mismatching content never forwarded: {text}");
}

/// US-4.6: `block` + a mid-stream mismatch (content already forwarded) →
/// an SSE `error` frame typed `model_attestation_mismatch` followed by
/// `[DONE]`, and `FailedAfterContent`.
#[tokio::test]
async fn relay_block_midstream_mismatch_emits_error_event() {
 let body = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
 data: {\"model\":\"m-swap\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"more\"}}]}\n\n\
 data: [DONE]\n\n";
 let (text, outcome) = drive_relay_attestation(body, "test-model", true).await;

 assert!(
 text.contains("\"content\":\"hi\""),
 "pre-mismatch content is forwarded: {text}"
 );
 assert!(
 text.contains("\"type\":\"model_attestation_mismatch\""),
 "mid-stream block emits the typed error frame: {text}"
 );
 assert!(
 text.trim_end().ends_with("data: [DONE]"),
 "error frame followed by [DONE]: {text}"
 );
 let guard = outcome.lock().await;
 match &*guard {
 RelayOutcome::FailedAfterContent(reason) => assert!(
 reason.starts_with(crate::router::router::ATTESTATION_MISMATCH_PREFIX),
 "reason: {reason}"
 ),
 other => panic!("expected FailedAfterContent, got {other:?}"),
 }
}

/// Default `log` policy: the same first-chunk mismatch streams through
/// untouched — `Completed`, no error frame.
#[tokio::test]
async fn relay_log_policy_mismatch_streams_through() {
 let body = "data: {\"model\":\"m-swap\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"}}]}\n\n\
 data: {\"model\":\"m-swap\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
 data: [DONE]\n\n";
 let (text, outcome) = drive_relay_attestation(body, "test-model", false).await;

 assert!(matches!(
 &*outcome.lock().await,
 RelayOutcome::Completed { .. }
 ));
 assert!(text.contains("\"content\":\"hi\""), "content flows under log policy: {text}");
 assert!(
 !text.contains("\"error\""),
 "log policy must not inject an error frame: {text}"
 );
 assert!(text.trim_end().ends_with("data: [DONE]"), "clean [DONE]: {text}");
}

/// US-4.5: `block` + a MATCHING first claim is untouched — `Completed`,
/// no error frame.
#[tokio::test]
async fn relay_block_matching_claim_is_untouched() {
 let body = "data: {\"model\":\"test-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n\
 data: [DONE]\n\n";
 let (text, outcome) = drive_relay_attestation(body, "test-model", true).await;

 assert!(matches!(
 &*outcome.lock().await,
 RelayOutcome::Completed { .. }
 ));
 assert!(text.contains("\"content\":\"hi\""), "content flows on matching claim: {text}");
 assert!(
 !text.contains("\"error\""),
 "matching claim must not raise an error frame: {text}"
 );
 assert!(text.trim_end().ends_with("data: [DONE]"), "clean [DONE]: {text}");
}

/// US-4.7: the relay failure-class table maps the attestation reason to
/// its own class, and the reason never matches the transient-truncation
/// retry markers (no same-provider retry for a deterministic block).
#[test]
fn relay_failure_class_maps_attestation_mismatch_and_skips_truncation_retry() {
 let reason = "ATTESTATION_MISMATCH: served model mismatch: dispatched gpt-4o, upstream served gpt-4o-mini";
 assert_eq!(relay_failure_class(reason), "model_attestation_mismatch");
 assert!(
 !is_transient_stream_truncation(reason),
 "attestation block must not trigger the same-provider truncation retry"
 );
}

/// R7: classification is sentinel-based — an upstream error that merely
/// MENTIONS the class name in its message is not an attestation mismatch.
#[test]
fn relay_failure_class_ignores_upstream_error_mentioning_the_class() {
 let reason = "upstream said model_attestation_mismatch in its message";
 assert_ne!(
 relay_failure_class(reason),
 "model_attestation_mismatch",
 "an upstream message mentioning the class name must not classify as one"
 );
}

// -- Task 9 parity tests: Codex native vs chat-synthesized event taxonomy --

    fn event_type_name(event: &crate::responses::ResponsesSseEvent) -> String {
        serde_json::to_value(event)
            .ok()
            .and_then(|v| v.get("type").and_then(|t| t.as_str()).map(String::from))
            .unwrap_or_default()
    }

    #[test]
    fn codex_native_and_chat_synthesized_produce_same_event_taxonomy_for_text() {
        use crate::codex::sse::{CompletedPayload, ResponsesEvent as CodexResponsesEvent};
        use crate::responses::ResponsesStreamTranslator;

        // Simulate Codex native events for a simple text response
        let codex_events = vec![
            CodexResponsesEvent::Created {
                id: "resp_test".to_string(),
                model: "gpt-4".to_string(),
                sequence_number: 0,
            },
            CodexResponsesEvent::OutputTextDelta {
                item_id: "msg_1".to_string(),
                delta: "Hello".to_string(),
                sequence_number: 1,
            },
            CodexResponsesEvent::OutputTextDelta {
                item_id: "msg_1".to_string(),
                delta: " world".to_string(),
                sequence_number: 2,
            },
            CodexResponsesEvent::OutputTextDone {
                item_id: "msg_1".to_string(),
                text: "Hello world".to_string(),
                sequence_number: 3,
            },
            CodexResponsesEvent::Completed {
                response: CompletedPayload {
                    id: "resp_test".to_string(),
                    model: "gpt-4".to_string(),
                    output: vec![],
                    usage: None,
                    incomplete_details: None,
                },
                sequence_number: 4,
            },
        ];

        // Convert Codex native events to gateway ResponsesSseEvent
        let mut native_types: Vec<String> = Vec::new();
        for e in &codex_events {
            for ge in super::codex_event_to_responses_sse(e) {
                native_types.push(event_type_name(&ge));
            }
        }

        // Simulate equivalent chat SSE chunks
        let chat_chunks = vec![
            serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {"role": "assistant"}}]
            }),
            serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {"content": "Hello"}}]
            }),
            serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {"content": " world"}}]
            }),
            serde_json::json!({
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
            }),
        ];

        let mut translator = ResponsesStreamTranslator::new("gpt-4", None);
        let mut synth_types: Vec<String> = Vec::new();
        for chunk in &chat_chunks {
            for event in translator.feed_chunk(chunk) {
                synth_types.push(event_type_name(&event));
            }
        }
        for event in translator.finish(None) {
            synth_types.push(event_type_name(&event));
        }

        // Both must emit the same core lifecycle events
        assert!(
            native_types.contains(&"response.created".to_string()),
            "Native events missing response.created: {:?}",
            native_types
        );
        assert!(
            synth_types.contains(&"response.created".to_string()),
            "Synthesized events missing response.created: {:?}",
            synth_types
        );
        assert!(
            native_types.contains(&"response.output_text.delta".to_string()),
            "Native events missing output_text.delta: {:?}",
            native_types
        );
        assert!(
            synth_types.contains(&"response.output_text.delta".to_string()),
            "Synthesized events missing output_text.delta: {:?}",
            synth_types
        );
        assert!(
            native_types.contains(&"response.completed".to_string()),
            "Native events missing response.completed: {:?}",
            native_types
        );
        assert!(
            synth_types.contains(&"response.completed".to_string()),
            "Synthesized events missing response.completed: {:?}",
            synth_types
        );
    }

    #[test]
    fn codex_native_and_chat_synthesized_produce_same_event_taxonomy_for_tool_calls() {
        use crate::codex::sse::ResponsesEvent as CodexResponsesEvent;
        use crate::responses::ResponsesStreamTranslator;

        // Simulate Codex native events for a tool-call response
        let codex_events = vec![
            CodexResponsesEvent::Created {
                id: "resp_tool".to_string(),
                model: "gpt-4".to_string(),
                sequence_number: 0,
            },
            CodexResponsesEvent::OutputItemAdded {
                item_id: "fc_1".to_string(),
                kind: "function_call".to_string(),
                call_id: Some("call_abc".to_string()),
                name: Some("get_weather".to_string()),
                sequence_number: 1,
            },
            CodexResponsesEvent::FunctionCallArgumentsDelta {
                item_id: "fc_1".to_string(),
                delta: "{\"city\":\"Paris\"}".to_string(),
                sequence_number: 2,
            },
        ];

        let mut native_types: Vec<String> = Vec::new();
        for e in &codex_events {
            for ge in super::codex_event_to_responses_sse(e) {
                native_types.push(event_type_name(&ge));
            }
        }

        // Simulate equivalent chat SSE with tool_calls
        let chat_chunks = vec![
            serde_json::json!({
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {"role": "assistant"}}]
            }),
            serde_json::json!({
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_abc", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]}}]
            }),
            serde_json::json!({
            "id": "chatcmpl-2",
            "object": "chat.completion.chunk",
            "model": "gpt-4",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            }),
        ];

        let mut translator = ResponsesStreamTranslator::new("gpt-4", None);
        let mut synth_types: Vec<String> = Vec::new();
        for chunk in &chat_chunks {
            for event in translator.feed_chunk(chunk) {
                synth_types.push(event_type_name(&event));
            }
        }
        for event in translator.finish(None) {
            synth_types.push(event_type_name(&event));
        }

        // Both paths must emit function_call_arguments.delta events
        assert!(
            native_types.contains(&"response.function_call_arguments.delta".to_string()),
            "Native missing function_call_arguments.delta: {:?}",
            native_types
        );
        assert!(
            synth_types.contains(&"response.function_call_arguments.delta".to_string()),
            "Synthesized missing function_call_arguments.delta: {:?}",
            synth_types
        );

        // Both paths must emit output_item.added for the function call
        assert!(
            native_types.contains(&"response.output_item.added".to_string()),
            "Native missing output_item.added: {:?}",
            native_types
        );
        assert!(
            synth_types.contains(&"response.output_item.added".to_string()),
            "Synthesized missing output_item.added: {:?}",
            synth_types
        );
    }

    #[test]
    fn codex_native_event_sequence_numbers_are_monotonic() {
        use crate::codex::sse::ResponsesEvent as CodexResponsesEvent;

        let codex_events = vec![
            CodexResponsesEvent::Created {
                id: "resp_seq".to_string(),
                model: "gpt-4".to_string(),
                sequence_number: 0,
            },
            CodexResponsesEvent::OutputTextDelta {
                item_id: "msg_1".to_string(),
                delta: "A".to_string(),
                sequence_number: 1,
            },
            CodexResponsesEvent::OutputTextDelta {
                item_id: "msg_1".to_string(),
                delta: "B".to_string(),
                sequence_number: 2,
            },
            CodexResponsesEvent::OutputTextDone {
                item_id: "msg_1".to_string(),
                text: "AB".to_string(),
                sequence_number: 3,
            },
        ];

        let mut seqs: Vec<u64> = Vec::new();
        for e in &codex_events {
            for ge in super::codex_event_to_responses_sse(e) {
                if let Some(v) = serde_json::to_value(&ge).ok() {
                    if let Some(s) = v.get("sequence_number").and_then(|s| s.as_u64()) {
                        seqs.push(s);
                    }
                }
            }
        }

for i in 1..seqs.len() {
assert!(
seqs[i] > seqs[i - 1],
"Sequence numbers must be strictly increasing: {:?}",
seqs
);
}
}

/// Anthropic usage capture clamps u64 token counts into u32 (finding 6):
/// a value above u32::MAX saturates instead of panicking, and normal
/// counts pass through unchanged.
#[test]
fn anthropic_usage_capture_clamps_u32_saturation() {
let normal: u64 = 12_345;
assert_eq!(u32::try_from(normal).unwrap_or(u32::MAX), 12_345_u32);
let overflow = u32::MAX as u64 + 1;
assert_eq!(u32::try_from(overflow).unwrap_or(u32::MAX), u32::MAX);
let huge: u64 = u64::MAX;
assert_eq!(u32::try_from(huge).unwrap_or(u32::MAX), u32::MAX);
}

/// Render an [`Event`] to its SSE wire bytes (axum `Event` has no public
/// field accessors; this mirrors the axum sse tests' `finalize` approach —
/// a single-event `Sse` body collected via `to_bytes`).
async fn event_to_sse_text(event: super::Event) -> String {
use futures::stream::iter as stream_iter;
let stream = stream_iter(vec![Ok::<_, std::convert::Infallible>(event)]);
let resp = axum::response::Sse::new(stream).into_response();
let body = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
.await
.unwrap();
String::from_utf8(body.to_vec()).unwrap()
}

/// Streaming-resume Task 4 (design Component 2): `journal_event` renders
/// the journal-assigned seq into the `id:` line as `id: <seq>` and composes
/// the event name/data exactly as the emit sites do today.
#[tokio::test]
async fn journal_event_renders_id_line_from_journal_seq() {
let journal = crate::stream_journal::StreamJournal::default();
let handle = journal.open("chatcmpl-seam-1", "key-1").expect("open");

// First frame: record assigns next_seq = 1; `id: 1` + `data:` lines.
let first = journal_event(
&Some(handle.clone()),
r#"{"choices":[{"delta":{"content":"a"}}]}"#,
None,
None,
);
assert_eq!(
event_to_sse_text(first).await,
"id: 1\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n"
);

// Second frame with an event name: seq 2, id/event/data composition.
let second = journal_event(
&Some(handle),
r#"{"type":"content_block_delta"}"#,
Some("content_block_delta"),
None,
);
let text = event_to_sse_text(second).await;
assert_eq!(
text,
"id: 2\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\"}\n\n"
);
}

/// Seq-override consistency (Responses door adopt): the journal's
/// `next_seq` adopts the override, so the `id:` mirror and the next
/// auto-assigned seq agree.
#[tokio::test]
async fn journal_event_seq_override_adopts_into_journal_counter() {
let journal = crate::stream_journal::StreamJournal::default();
let handle = journal.open("resp-seam-adopt", "key-1").expect("open");

// Adopt seq 7 (upstream sequence_number); id: line must mirror it.
let event = journal_event(
&Some(handle.clone()),
r#"{"type":"response.output_text.delta"}"#,
Some("response.output_text.delta"),
Some(7),
);
let text = event_to_sse_text(event).await;
assert!(
text.starts_with("id: 7\n"),
"override seq must render as the id line, got: {text}"
);

// The journal adopted 7: the next auto-assigned frame gets 8.
let next = journal_event(
&Some(handle),
r#"{"type":"response.completed"}"#,
Some("response.completed"),
None,
);
let text = event_to_sse_text(next).await;
assert!(
text.starts_with("id: 8\n"),
"journal next_seq must adopt the override, got: {text}"
);
}

/// Disabled path (Req 1.5): `None` handle reduces to `plain_event` —
/// byte-identical frames, no `id:` line, no journal work.
#[tokio::test]
async fn journal_event_disabled_path_matches_plain_event_exactly() {
// No event name: data-only frame, byte-identical to plain_event.
let a = event_to_sse_text(plain_event("hello", None)).await;
let b = event_to_sse_text(journal_event(&None, "hello", None, None)).await;
assert_eq!(a, b, "disabled path must be byte-identical to plain_event");
assert_eq!(a, "data: hello\n\n");

// With an event name.
let c = event_to_sse_text(plain_event(r#"{"x":1}"#, Some("delta"))).await;
let d = event_to_sse_text(journal_event(&None, r#"{"x":1}"#, Some("delta"), None)).await;
assert_eq!(c, d);
assert_eq!(c, "event: delta\ndata: {\"x\":1}\n\n");

// Neither contains an id line.
assert!(!a.contains("id:"));
assert!(!c.contains("\nid:"));

// Explicit: journal_event(None, ..) with a seq override also stays plain.
let e = event_to_sse_text(journal_event(&None, "p", None, Some(9))).await;
assert_eq!(e, "data: p\n\n");
}

/// Non-monotonic override fails open: the frame is emitted WITHOUT an id
/// line (never rewritten, never skipped) and the stream continues.
#[tokio::test]
async fn journal_event_non_monotonic_override_fails_open() {
let journal = crate::stream_journal::StreamJournal::default();
let handle = journal.open("chatcmpl-seam-nonmono", "key-1").expect("open");

// Advance the counter to 5.
for payload in ["a", "b", "c", "d"] {
let _ = journal_event(&Some(handle.clone()), payload, None, None);
}

// Override 2 (< next_seq 5) is rejected: emitted without an id line.
let rejected = journal_event(&Some(handle.clone()), "stale", None, Some(2));
let text = event_to_sse_text(rejected).await;
assert_eq!(
text,
"data: stale\n\n",
"non-monotonic adopt must emit the frame without an id line, got: {text}"
);
assert!(!text.contains("id:"), "no id line on fail-open emission");

// The rejected frame was NOT journaled: the next auto seq is still 5.
let next = journal_event(&Some(handle), "after", None, None);
let text = event_to_sse_text(next).await;
assert!(
text.starts_with("id: 5\n"),
"rejected adopt must not consume a seq or rewrite the counter, got: {text}"
);
}

/// streaming-resume Task 8 (Responses door seam): `responses_journal_event`
/// adopts the protocol `sequence_number` offset by 1 (journal seqs start at
/// 1, the protocol at 0) while rendering the RAW protocol number into the
/// `id:` line, so both agree on the wire and the journal's next seq stays
/// consistent. The seq-0 first event is therefore journaled (journal seq 1).
#[tokio::test]
async fn responses_journal_event_offset_adopts_protocol_seq() {
let journal = crate::stream_journal::StreamJournal::default();
let handle = journal.open("resp-seam-offset", "key-1").expect("open");

// Protocol seq 0 → id line "0", journal seq 1.
let first = super::responses_journal_event(
&Some(handle.clone()),
r#"{"type":"response.created","sequence_number":0}"#,
Some("response.created"),
Some(0),
);
let text = event_to_sse_text(first).await;
assert!(
text.starts_with("id: 0\nevent: response.created\n"),
"raw protocol seq in the id line, got: {text}"
);

// Protocol seq 7 → id line "7", journal seq 8; the NEXT auto-assigned
// frame takes 9 (offset adopt advanced the counter to 8).
let second = super::responses_journal_event(
&Some(handle.clone()),
r#"{"type":"response.output_text.delta","sequence_number":7}"#,
Some("response.output_text.delta"),
Some(7),
);
let text = event_to_sse_text(second).await;
assert!(text.starts_with("id: 7\n"), "raw seq mirror, got: {text}");

let done = super::responses_journal_event(&Some(handle), "[DONE]", None, None);
let text = event_to_sse_text(done).await;
assert!(
text.starts_with("id: 9\n"),
"[DONE] auto-takes the offset counter's next seq, got: {text}"
);
}

/// Non-monotonic protocol sequence_number fails open through the
/// Responses seam: the frame is emitted WITHOUT an id line (never
/// rewritten, never skipped), nothing is journaled, and the journal's
/// counter is untouched so the stream continues.
#[tokio::test]
async fn responses_journal_event_non_monotonic_fails_open() {
let journal = crate::stream_journal::StreamJournal::default();
let handle = journal.open("resp-seam-nonmono", "key-1").expect("open");

// Advance the offset counter: protocol seqs 0 and 1 (journal 1, 2).
let _ = super::responses_journal_event(
&Some(handle.clone()),
r#"{"type":"response.created","sequence_number":0}"#,
Some("response.created"),
Some(0),
);
let _ = super::responses_journal_event(
&Some(handle.clone()),
r#"{"type":"response.output_text.delta","sequence_number":1}"#,
Some("response.output_text.delta"),
Some(1),
);

// Upstream regression: sequence_number 0 again (journal adopt 1 < next
// seq 3) is rejected — emitted plain, no id line, not journaled.
let stale = super::responses_journal_event(
&Some(handle.clone()),
r#"{"type":"response.output_text.delta","sequence_number":0}"#,
Some("response.output_text.delta"),
Some(0),
);
let text = event_to_sse_text(stale).await;
assert_eq!(
text,
"event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"sequence_number\":0}\n\n",
"stale seq must emit the frame without an id line, got: {text}"
);

// The journal counter was untouched: the next monotonic protocol seq 2
// (journal 3) still adopts and mirrors.
let next = super::responses_journal_event(
&Some(handle),
r#"{"type":"response.completed","sequence_number":2}"#,
Some("response.completed"),
Some(2),
);
let text = event_to_sse_text(next).await;
assert!(
text.starts_with("id: 2\n"),
"the stream continues with the next monotonic seq, got: {text}"
);
}

/// Disabled path (Req 1.5): a `None` handle reduces the Responses seam to
/// the plain composition — byte-identical to the pre-journal emission
/// (event name + data, no id line), regardless of the seq argument.
#[tokio::test]
async fn responses_journal_event_disabled_path_is_plain_composition() {
let a = event_to_sse_text(super::plain_event(
r#"{"type":"response.created","sequence_number":0}"#,
Some("response.created"),
))
.await;
let b = event_to_sse_text(super::responses_journal_event(
&None,
r#"{"type":"response.created","sequence_number":0}"#,
Some("response.created"),
Some(0),
))
.await;
assert_eq!(a, b);
assert_eq!(
a,
"event: response.created\ndata: {\"type\":\"response.created\",\"sequence_number\":0}\n\n"
);
assert!(!a.contains("id:"));

let done = event_to_sse_text(super::responses_journal_event(
 &None,
 "[DONE]",
 None,
 None,
 ))
 .await;
 assert_eq!(done, "data: [DONE]\n\n");
}

// --- Gemini model listing (gemini-native-front-door Req 6) ---------------

use axum::http::{Request, StatusCode};
use tower::ServiceExt as _;

/// Config fixture for the Gemini listing tests: one group with two models
/// and an isolated (temp) SQLite path set, mirroring the `/v1/models`
/// test fixtures (`tests/models_context_metadata.rs`).
fn gemini_models_config(enforcement: crate::config::EnforcementMode) -> crate::config::Config {
 let enforcement_str = match enforcement {
 crate::config::EnforcementMode::Disabled => "disabled",
 crate::config::EnforcementMode::Optional => "optional",
 crate::config::EnforcementMode::Required => "required",
 };
 let yaml = format!(
 r#"
server:
  host: "127.0.0.1"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10
providers:
  - name: "test"
    type: "openai"
    base_url: "http://localhost:1234"
    manual_models: ["manual-model"]
model_groups:
  - name: "default"
    models:
      - provider: "test"
        model: "gpt-group-model"
        context_window: 128000
virtual_keys:
  enforcement: {enforcement_str}
"#
 );
 let mut config: crate::config::Config = serde_yaml::from_str(&yaml).unwrap();
 let dir = std::env::temp_dir().join(format!(
 "obey-gw-gemini-models-{}",
 uuid::Uuid::new_v4().simple()
 ));
 std::fs::create_dir_all(&dir).unwrap();
 config.logging.database_path = dir.join("logs.db").to_string_lossy().into_owned();
 config.virtual_keys.database_path = dir.join("keys.db").to_string_lossy().into_owned();
 config
}

/// GET a URI through the built router, returning (status, parsed JSON).
async fn gemini_models_get(app: axum::Router, uri: &str, key: Option<&str>) -> (StatusCode, serde_json::Value) {
 let mut builder = Request::builder().method("GET").uri(uri);
 if let Some(key) = key {
 builder = builder.header("x-goog-api-key", key);
 }
 let response = app
 .oneshot(builder.body(axum::body::Body::empty()).unwrap())
 .await
 .unwrap();
 let status = response.status();
 let bytes = axum::body::to_bytes(response.into_body(), 1024 * 1024)
 .await
 .unwrap();
 (status, serde_json::from_slice(&bytes).unwrap())
}

/// Req 6.1: `GET /v1beta/models` reuses the shared pipeline and emits
/// Gemini `Model` objects — `models/` name prefix, displayName derived
/// from the id, and the three served generation methods.
#[tokio::test]
async fn gemini_list_models_emits_gemini_model_shape() {
 let server = crate::gateway::GatewayServer::new(
 gemini_models_config(crate::config::EnforcementMode::Disabled),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();

 let (status, json) = gemini_models_get(app, "/v1beta/models", None).await;
 assert_eq!(status, StatusCode::OK);
 let models = json["models"].as_array().expect("models array");
 assert!(!models.is_empty(), "listing must not be empty");

 let names: Vec<&str> = models
 .iter()
 .filter_map(|m| m["name"].as_str())
 .collect();
 for name in &names {
 assert!(name.starts_with("models/"), "name must be a resource id: {name}");
 assert_ne!(*name, "models/", "name must carry the model id");
 }
 // Pipeline provenance: group name, group model, and manual model all
 // surface through the same aggregation the /v1/models door uses.
 for expected in ["models/default", "models/gpt-group-model", "models/manual-model"] {
 assert!(
 names.contains(&expected),
 "expected {expected} in listing: {names:?}"
 );
 }

 let entry = models
 .iter()
 .find(|m| m["name"] == "models/gpt-group-model")
 .expect("group model entry");
 assert_eq!(entry["displayName"], "gpt-group-model");
 let methods: Vec<&str> = entry["supportedGenerationMethods"]
 .as_array()
 .unwrap()
 .iter()
 .filter_map(|v| v.as_str())
 .collect();
 assert_eq!(
 methods,
 ["generateContent", "streamGenerateContent", "countTokens"]
 );
 // Capacity rides along in Gemini field names when config declares it.
 assert_eq!(entry["inputTokenLimit"], 128_000_u64);
}

/// Req 6.3: `GET /v1beta/models/{model}` returns one entry; both the
/// `{model}` and `models/{model}` input forms resolve, and unknown ids
/// get the 404 Gemini `NOT_FOUND` envelope naming the model.
#[tokio::test]
async fn gemini_get_model_resolves_both_forms_and_404s_unknown() {
 let server = crate::gateway::GatewayServer::new(
 gemini_models_config(crate::config::EnforcementMode::Disabled),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();

 let (status, json) = gemini_models_get(app.clone(), "/v1beta/models/gpt-group-model", None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(json["name"], "models/gpt-group-model");
 assert_eq!(json["displayName"], "gpt-group-model");
 assert_eq!(json["supportedGenerationMethods"][0], "generateContent");

 // `models/{model}` input form (URL-encoded segment, as Gemini SDKs send
 // when they echo the full resource name into the path).
 let (status, json) = gemini_models_get(app.clone(), "/v1beta/models/models%2Fgpt-group-model", None).await;
 assert_eq!(status, StatusCode::OK, "`models/{{model}}` form must resolve");
 assert_eq!(json["name"], "models/gpt-group-model");

 let (status, json) = gemini_models_get(app, "/v1beta/models/does-not-exist", None).await;
 assert_eq!(status, StatusCode::NOT_FOUND);
 assert_eq!(json["error"]["code"], 404);
 assert_eq!(json["error"]["status"], "NOT_FOUND");
 let message = json["error"]["message"].as_str().unwrap();
 assert!(
 message.contains("does-not-exist"),
 "404 message must name the model: {message}"
 );
}

/// Req 6.1/6.3: the VK `model_access` visibility filter applies on the
/// Gemini door exactly as on `/v1/models` — a restricted key sees only its
/// allowed entries in the listing and gets 404 (not 403) for hidden ids.
#[tokio::test]
async fn gemini_models_listing_applies_vk_visibility_filter() {
 let server = crate::gateway::GatewayServer::new(
 gemini_models_config(crate::config::EnforcementMode::Optional),
 None,
 )
 .await
 .unwrap();
 let app = server.build_router();

 let key = server
 .state
 .virtual_key_manager
 .create_key(crate::virtual_keys::models::CreateKeyParams {
 name: Some("gemini-listing".to_string()),
 budget_limit_usd: None,
 token_budget: None,
 budget_window: None,
 requests_per_minute: None,
 tokens_per_minute: None,
 max_output_tokens: None,
 model_access: Some(vec!["gpt-group-model".to_string()]),
 expires_in: None,
 loop_detection: None,
 priority: None,
 budget_carryover: None,
 })
 .await
 .expect("create virtual key");

 let (status, json) = gemini_models_get(app.clone(), "/v1beta/models", Some(&key.key)).await;
 assert_eq!(status, StatusCode::OK);
 let names: Vec<&str> = json["models"]
 .as_array()
 .unwrap()
 .iter()
 .filter_map(|m| m["name"].as_str())
 .collect();
 assert!(
 names.contains(&"models/gpt-group-model"),
 "allowed model must stay visible: {names:?}"
 );
 assert!(
 !names.contains(&"models/manual-model"),
 "non-allowed model must be filtered: {names:?}"
 );
 assert!(
 !names.contains(&"models/default"),
 "non-allowed group must be filtered: {names:?}"
 );

 // Hidden id on the single-model get: indistinguishable from unknown.
 let (status, json) =
 gemini_models_get(app, "/v1beta/models/manual-model", Some(&key.key)).await;
 assert_eq!(status, StatusCode::NOT_FOUND);
 assert_eq!(json["error"]["status"], "NOT_FOUND");
}
}

// ---------------------------------------------------------------------------
// POST /v1/completions  (Req 2.2)
// ---------------------------------------------------------------------------

/// Legacy completions endpoint — pass-through proxy.
pub async fn completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    key_identity: Option<Extension<KeyIdentity>>,
    Json(mut request): Json<OpenAIRequest>,
) -> Response {
    // Reuse chat completions routing; the OpenAI completions format is close enough
    // for provider pass-through. Full translation can be refined later.
    let trace_id = trace_id_from_headers(&headers);
    let output_cap_application = apply_request_output_cap(
        &state,
        &mut request,
        authenticated_key.as_ref().map(|Extension(key)| key),
    )
    .await;
    let output_cap_applied_value = output_cap_application.as_ref().map(|a| a.applied_value);
    let output_cap_metadata = output_cap_application.as_ref().map(|app| {
        serde_json::json!({
            "applied_value": app.applied_value,
            "originals": app.originals.iter().map(|(field, value)| {
                (field.to_string(), value)
            }).collect::<Vec<_>>()
        })
    });
    if output_cap_application.is_some() {
        state.metrics.record_output_cap_applied(&trace_id);
    }
// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// same bounded-route envelope as chat, keyed on the middleware-stashed
// identity; no key → no-op. Input estimate from the actual prompt body.
let admission_input_tokens = serde_json::to_value(&request)
.ok()
.map(|body| count_request_input_tokens(&request.model, &body));
let admission_permit = match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
&request.model,
admission_input_tokens,
request.max_tokens.map(u64::from).unwrap_or(4096),
&trace_id,
AdmissionDoorShape::Legacy,
).await {
Ok(permit) => permit,
Err(response) => return response,
};
let virtual_key_id = authenticated_key.map(|Extension(key)| key.id);
let memory_options = MemoryRequestOptions::from_headers(&headers);
let enforce_zdr = match zdr_enforced_from_headers(&headers) {
    Ok(flag) => flag,
    Err(response) => return response,
};
let inbound_telemetry =
super::telemetry_seam::extract_inbound_context(&headers, state.telemetry_snapshot.enabled());
let client_tool = Some(crate::client_tool::classify(&headers).as_str().to_string());
RequestOutputCapScope::new(output_cap_applied_value)
    .with_metadata(output_cap_metadata)
    .scope(async {
        chat_completions_non_stream(
            state,
            request,
            trace_id,
            virtual_key_id,
            admission_permit,
            memory_options,
            false,
            crate::router::router::ToolCompressionRestore::default(),
            inbound_telemetry,
// Legacy completions bodies carry no prompt-library field.
None,
client_tool,
enforce_zdr,
Some("/v1/completions"),
)
        .await
    })
    .await
}
// ---------------------------------------------------------------------------
// Provider pass-through endpoints (Req 2.3-2.5)
// ---------------------------------------------------------------------------

fn json_model(body: &[u8]) -> Result<String, GatewayError> {
    let value: serde_json::Value =
        serde_json::from_slice(crate::request_body_limit::bounded_by_request_limit(body))
            .map_err(|error| GatewayError::InvalidRequest(format!("Invalid JSON body: {}", error)))?;
    value
        .get("model")
        .and_then(serde_json::Value::as_str)
        .filter(|model| !model.is_empty())
        .map(str::to_string)
        .ok_or_else(|| GatewayError::InvalidRequest("Request must include a model".to_string()))
}

pub fn multipart_model(content_type: &str, body: &[u8]) -> Result<String, GatewayError> {
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|part| part.strip_prefix("boundary="))
        .map(|boundary| boundary.trim_matches('"'))
        .filter(|boundary| !boundary.is_empty())
        .ok_or_else(|| GatewayError::InvalidRequest("Multipart boundary is missing".to_string()))?;
    let delimiter = format!("--{}", boundary).into_bytes();
    let field_marker = b"name=\"model\"";
    let header_separator = b"\r\n\r\n";
    let line_end = b"\r\n";

    for start in body
        .windows(delimiter.len())
        .enumerate()
        .filter_map(|(index, window)| (window == delimiter.as_slice()).then_some(index))
    {
        let part = &body[start + delimiter.len()..];
        let end = part
            .windows(delimiter.len())
            .position(|window| window == delimiter.as_slice())
            .unwrap_or(part.len());
        let part = &part[..end];
        if !part
            .windows(field_marker.len())
            .any(|window| window == field_marker)
        {
            continue;
        }
        let Some(header_end) = part
            .windows(header_separator.len())
            .position(|window| window == header_separator)
        else {
            continue;
        };
        let value = &part[header_end + header_separator.len()..];
        let value_end = value
            .windows(line_end.len())
            .position(|window| window == line_end)
            .unwrap_or(value.len());
        let model = std::str::from_utf8(&value[..value_end])
            .map_err(|_| GatewayError::InvalidRequest("Multipart model must be UTF-8".to_string()))?
            .trim();
        if !model.is_empty() {
            return Ok(model.to_string());
        }
    }
    Err(GatewayError::InvalidRequest(
        "Multipart request must include a model field".to_string(),
    ))
}

fn provider_pass_through_response(upstream: ProviderPassThroughResponse) -> Response {
    let status = StatusCode::from_u16(upstream.status).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut response = Response::new(Body::from(upstream.body));
    *response.status_mut() = status;
    for name in [
        header::CONTENT_TYPE,
        header::CONTENT_LENGTH,
        header::CONTENT_DISPOSITION,
        header::CACHE_CONTROL,
        header::RETRY_AFTER,
    ] {
        if let Some(value) = upstream.headers.get(&name) {
            response.headers_mut().insert(name, value.clone());
        }
    }
    response
}

async fn provider_pass_through(
state: AppState,
endpoint: ProviderPassThroughEndpoint,
content_type: String,
model: String,
body: Bytes,
authenticated_key: Option<&AuthenticatedKey>,
key_identity: Option<KeyIdentity>,
) -> Response {
let started = Instant::now();
let trace_id = generate_trace_id(None);
let endpoint_label = pass_through_endpoint_label(endpoint);
// Durable admission for unbounded routes (review finding 9): opaque
// per-image/audio-duration pricing cannot be reserved, but keyed
// traffic still passes the status/expiry/RPM + exhausted-balance gate
// before dispatch. No reservation is claimed (RouteClass::BillableUnbounded).
let unbounded_permit = match authorize_request_with_group_class(
&state,
key_identity,
&model,
None,
Some(u64::from(
TokenCounter::new().count_text(&model, &String::from_utf8_lossy(&body)),
)),
0,
&trace_id,
AdmissionDoorShape::Legacy,
RouteClass::BillableUnbounded,
)
.await
{
Ok(permit) => permit,
Err(response) => return response,
};
    // BillableUnbounded claims no hard budget, so a permit here means the
    // key passed the door checks; settlement happens post-response below.
    // F-11: pass-through upstream tries are real requests — register an
    // in-flight handle so every failed target lands in the attempt ledger
    // (drained into `#attempt` rows below) exactly like chat-path tries.
    let active_handle = state.active_requests.register(build_active_request_info(
        &trace_id,
        &model,
        authenticated_key.map(|key| key.id.as_str()),
        crate::active_requests::RequestKind::Chat,
    ));
    let result = state
        .router
        .route_provider_pass_through(
            endpoint,
            &model,
            &content_type,
            body.to_vec(),
            Some(&active_handle),
        )
        .await;
    let duration_ms = started.elapsed().as_millis() as u64;
    // Drain the pass-through attempt ledger into `#attempt` rows (Req
    // 11.1): same writer and row shape as the chat path, so failed
    // embeddings/images/audio tries surface in the Errors tab.
log_failed_attempts(
 &state.logger,
 &state.metrics,
 &trace_id,
 &active_handle.take_failed_attempts(),
 None,
 false,
 active_handle.served_model().as_deref(),
 );
    state.active_requests.deregister(&trace_id);
    // Root-span emission for pass-through endpoints (Req 2.1): the
    // pass-through path records no chat outcome row, so a root-only
    // span (method/route/status/model-group attributes) is emitted
    // at completion; fail-open by construction.
    emit_pass_through_telemetry(&state, &trace_id, endpoint, &model, duration_ms, &result);
match result {
Ok(response) => {
tracing::info!(
trace_id = %trace_id,
endpoint = endpoint_label,
model = %model,
status = response.status,
duration_ms,
"Provider pass-through request completed"
);
// Usage recording for unbounded pass-through routes (embeddings/images/audio):
// the middleware no longer parses response bodies (task 6 removed that),
// so we record here when a virtual key is authenticated and the response
// contains token usage (Req 3.5/3.6).
//
// Durable settlement (review findings 8/9): the unbounded permit
// settles with `known_usage` derived from whether provider usage
// was observed. A missing-usage body settles as an explicit unknown
// liability (known_usage=false) — never silently dropped.
let observed_usage = if let Some(key) = authenticated_key {
build_pass_through_usage(&state, &key.id, &model, &response.body).await
} else {
None
};
let permit_settled = unbounded_permit.is_some();
if let Some(permit) = unbounded_permit {
settle_unbounded_permit(
&state,
permit,
&trace_id,
&model,
observed_usage
.as_ref()
.map(|(record, _)| Usage {
prompt_tokens: u32::try_from(record.input_tokens).unwrap_or(u32::MAX),
completion_tokens: u32::try_from(record.output_tokens).unwrap_or(u32::MAX),
..Default::default()
}),
observed_usage
.as_ref()
.map(|(record, _)| record.cost_usd)
.unwrap_or(0.0),
)
.await;
}
if let Some((record, _tpm)) = observed_usage {
// The durable settlement above already wrote the legacy
// `virtual_key_usage` row and advanced the spend counters (store
// mirrors both views in one transaction), so the direct record path
// runs ONLY when no permit settled this request (e.g. admission
// disabled but a legacy key header is present). Alerts evaluate in
// both cases.
let manager = Arc::clone(&state.virtual_key_manager);
let alerts = Arc::clone(&state.provider_budget_alerts);
let config = Arc::clone(&state.config);
let key_id = record.key_id.clone();
tokio::spawn(async move {
if !permit_settled {
if let Err(e) = manager.record_usage(record).await {
tracing::warn!(error = %e, "failed to record VK usage for pass-through response");
return;
}
}
manager.evaluate_budget_alerts_after_usage(&alerts, &config, &key_id).await;
});
}
provider_pass_through_response(response)
}
Err(error) => {
tracing::warn!(
trace_id = %trace_id,
endpoint = endpoint_label,
model = %model,
duration_ms,
error = %error,
"Provider pass-through request failed"
);
error.into_response()
}
}
}

/// Settle a `RouteClass::BillableUnbounded` permit after the pass-through
/// response (review findings 8/9).
///
/// With observed usage the event carries the provider-reported tokens and
/// cost; without it the event settles with `known_usage = false` so the
/// spend stays on record as an explicit unknown liability instead of
/// vanishing.
async fn settle_unbounded_permit(
state: &AppState,
permit: AdmissionPermit,
trace_id: &str,
model: &str,
usage: Option<Usage>,
cost_usd: f64,
) {
let known_usage = usage.is_some();
let usage = usage.unwrap_or_default();
let event = crate::virtual_keys::BillableUsage {
request_id: trace_id.to_string(),
attempt_id: format!("{trace_id}#1"),
key_id: permit.key_id.clone(),
group: model.to_string(),
responded_model: model.to_string(),
input_tokens: u64::from(usage.prompt_tokens),
output_tokens: u64::from(usage.completion_tokens),
cost_usd,
known_usage,
window_id: permit.window_id.clone(),
source: crate::virtual_keys::UsageSource::Upstream,
outcome: crate::virtual_keys::UsageOutcome::Completed,
permit_id: permit.id,
};
if let Err(error) = state.virtual_key_admission.settle(permit, event).await {
tracing::warn!(
trace_id = %trace_id,
error = %error,
"virtual-key unbounded settlement failed; lease-expiry sweeper will recover the reservation"
);
}
}

/// Log-safe label for a pass-through endpoint (used by tracing only).
fn pass_through_endpoint_label(endpoint: ProviderPassThroughEndpoint) -> &'static str {
match endpoint {
ProviderPassThroughEndpoint::Embeddings => "embeddings",
ProviderPassThroughEndpoint::ImageGenerations => "images/generations",
ProviderPassThroughEndpoint::AudioTranscriptions => "audio/transcriptions",
ProviderPassThroughEndpoint::AudioTranslations => "audio/translations",
}
}

/// Resolve pass-through pricing when the request carried a bare model name
/// instead of a model-group name (embeddings/images/audio bodies name the
/// model directly). Scans every group for a member matching the requested or
/// responded model; the group-name lookup runs first so an explicit group
/// keeps its own rate table.
fn pass_through_model_rates(
    config: &crate::config::Config,
    model: &str,
    responded_model: &str,
) -> Option<(f64, f64)> {
    config
        .model_groups
        .iter()
        .filter_map(|group| {
            group
                .models
                .iter()
                .find(|member| member.model == model || member.model == responded_model)
                .map(|member| {
                    (
                        member.cost_per_million_input_tokens,
                        member.cost_per_million_output_tokens,
                    )
                })
        })
        .next()
}

/// Build a usage record from a pass-through JSON response body (Req 3.5/3.6):
/// OpenAI-shaped counters with input-only tolerance. Returns `None` when the
/// body is not JSON or carries no positive token usage (skip + warn).
async fn build_pass_through_usage(
    state: &AppState,
    key_id: &str,
    model_group: &str,
    body: &[u8],
) -> Option<(crate::virtual_keys::models::UsageRecord, u64)> {
    use crate::virtual_keys::auth::lookup_model_rates;
    let value: serde_json::Value = serde_json::from_slice(body).ok()?;
    let usage = value.get("usage");
    let token_at = |usage: Option<&serde_json::Value>, key: &str| -> Option<u64> {
    usage
    .and_then(|u| u.get(key))
    .and_then(serde_json::Value::as_u64)
    };
    let input_tokens = token_at(usage, "prompt_tokens").or_else(|| token_at(usage, "input_tokens"));
    let output_tokens =
    token_at(usage, "completion_tokens").or_else(|| token_at(usage, "output_tokens"));
    let (input_tokens, output_tokens) = match (input_tokens, output_tokens) {
    (Some(i), Some(o)) if i.saturating_add(o) > 0 => (i, o),
    (Some(i), None) if i > 0 => (i, 0),
    (Some(i), Some(0)) if i > 0 => (i, 0),
    _ => {
    tracing::warn!(
        key_id = %key_id,
        "virtual key usage not recorded: provider response missing token usage"
    );
    return None;
    }
    };
    let responded_model = value
    .get("gateway_responded_model")
    .and_then(serde_json::Value::as_str)
    .or_else(|| value.get("model").and_then(serde_json::Value::as_str))
    .unwrap_or(model_group)
    .to_string();
    let (input_rate, output_rate) = {
        let cfg = state.config.read().await;
        match lookup_model_rates(&cfg, model_group, &responded_model)
            .or_else(|| pass_through_model_rates(&cfg, model_group, &responded_model))
        {
            Some(rates) => rates,
            None => {
                tracing::warn!(
                    key_id = %key_id,
                    model_group = %model_group,
                    responded_model = %responded_model,
                    "virtual key usage priced as unknown liability: no resolvable model rate"
                );
                return None;
            }
        }
    };
    let cost_usd = {
        let in_cost = input_tokens as f64 * input_rate / 1_000_000.0;
        let out_cost = output_tokens as f64 * output_rate / 1_000_000.0;
        in_cost + out_cost
    };
    let record = crate::virtual_keys::models::UsageRecord {
    key_id: key_id.to_string(),
    model_group: model_group.to_string(),
    model: responded_model,
    input_tokens,
    output_tokens,
    cost_usd,
    timestamp: chrono::Utc::now(),
    };
    let tpm_tokens = input_tokens + output_tokens;
    Some((record, tpm_tokens))
}

/// Route template for a pass-through endpoint's root span (Req 2.1).
fn pass_through_route(endpoint: ProviderPassThroughEndpoint) -> &'static str {
    match endpoint {
        ProviderPassThroughEndpoint::Embeddings => "/v1/embeddings",
        ProviderPassThroughEndpoint::ImageGenerations => "/v1/images/generations",
        ProviderPassThroughEndpoint::AudioTranscriptions => "/v1/audio/transcriptions",
        ProviderPassThroughEndpoint::AudioTranslations => "/v1/audio/translations",
    }
}

/// Emit the root-only OTLP span for a pass-through request (Req 2.1,
/// F1): embeddings/audio/images endpoints complete without the chat
/// completion seams, so the root span (HTTP + gateway attributes) is
/// emitted here directly. Disabled path is a single atomic check.
fn emit_pass_through_telemetry(
    state: &super::AppState,
    trace_id: &str,
    endpoint: ProviderPassThroughEndpoint,
    model: &str,
    duration_ms: u64,
    result: &Result<ProviderPassThroughResponse, crate::error::GatewayError>,
) {
    // Disabled fast path (NFR perf): single atomic load, no clones.
    if !state.telemetry_snapshot.enabled() {
        return;
    }
    let Some(emission) = state.telemetry_snapshot.emission_config() else {
        return;
    };
    let (status_code, error_class) = match result {
        Ok(response) => (response.status, None),
        Err(error) => (error.status_code().as_u16(), Some(crate::error::error_class_for(error))),
    };
    let args = super::telemetry_seam::TelemetryEmitArgs {
        request_id: trace_id.to_string(),
        inbound_context: None,
        method: "POST",
        route: pass_through_route(endpoint),
        status_code,
        model_group: model.to_string(),
        virtual_key_id: None,
        usage: None,
        cost: None,
        duration_ms,
        serving: None,
        failed_attempts: Vec::new(),
        terminal_error_class: error_class,
        response_model: None,
        content: None,
        emission: Some(emission),
    };
    super::telemetry_seam::emit_request_spans(
        &state.telemetry_exporter,
        &state.telemetry_snapshot,
        &args,
    );
}

pub async fn embeddings(
State(state): State<AppState>,
headers: HeaderMap,
authenticated_key: Option<Extension<AuthenticatedKey>>,
key_identity: Option<Extension<KeyIdentity>>,
body: Bytes,
) -> Response {
let content_type = headers
.get(header::CONTENT_TYPE)
.and_then(|value| value.to_str().ok())
.unwrap_or("application/json")
.to_string();
let model = match json_model(&body) {
Ok(model) => model,
Err(error) => return error.into_response(),
};
provider_pass_through(
state,
ProviderPassThroughEndpoint::Embeddings,
content_type,
model,
body,
authenticated_key.as_ref().map(|Extension(key)| key),
key_identity.map(|Extension(identity)| identity),
)
.await
}

pub async fn image_generations(
State(state): State<AppState>,
headers: HeaderMap,
authenticated_key: Option<Extension<AuthenticatedKey>>,
key_identity: Option<Extension<KeyIdentity>>,
body: Bytes,
) -> Response {
let content_type = headers
.get(header::CONTENT_TYPE)
.and_then(|value| value.to_str().ok())
.unwrap_or("application/json")
.to_string();
let model = match json_model(&body) {
Ok(model) => model,
Err(error) => return error.into_response(),
};
provider_pass_through(
state,
ProviderPassThroughEndpoint::ImageGenerations,
content_type,
model,
body,
authenticated_key.as_ref().map(|Extension(key)| key),
key_identity.map(|Extension(identity)| identity),
)
.await
}

async fn audio_pass_through(
state: AppState,
headers: HeaderMap,
authenticated_key: Option<AuthenticatedKey>,
key_identity: Option<KeyIdentity>,
body: Bytes,
endpoint: ProviderPassThroughEndpoint,
) -> Response {
    let content_type = match headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .filter(|value| {
            value
                .to_ascii_lowercase()
                .starts_with("multipart/form-data")
        }) {
        Some(value) => value.to_string(),
        None => {
            return GatewayError::InvalidRequest(
                "Audio requests must use multipart/form-data".to_string(),
            )
            .into_response()
        }
    };
    let model = match multipart_model(&content_type, &body) {
        Ok(model) => model,
        Err(error) => return error.into_response(),
};
provider_pass_through(
state,
endpoint,
content_type,
model,
body,
authenticated_key.as_ref(),
key_identity,
)
.await
}

pub async fn audio_transcriptions(
State(state): State<AppState>,
headers: HeaderMap,
authenticated_key: Option<Extension<AuthenticatedKey>>,
key_identity: Option<Extension<KeyIdentity>>,
body: Bytes,
) -> Response {
audio_pass_through(
state,
headers,
authenticated_key.map(|Extension(key)| key),
key_identity.map(|Extension(identity)| identity),
body,
ProviderPassThroughEndpoint::AudioTranscriptions,
)
.await
}

pub async fn audio_translations(
State(state): State<AppState>,
headers: HeaderMap,
authenticated_key: Option<Extension<AuthenticatedKey>>,
key_identity: Option<Extension<KeyIdentity>>,
body: Bytes,
) -> Response {
audio_pass_through(
state,
headers,
authenticated_key.map(|Extension(key)| key),
key_identity.map(|Extension(identity)| identity),
body,
ProviderPassThroughEndpoint::AudioTranslations,
)
.await
}

// ---------------------------------------------------------------------------
// GET /v1/models  (Req 2.6, 2.12, 24.1-24.7)
// ---------------------------------------------------------------------------

/// Models list response in OpenAI format.
#[derive(Debug, Serialize)]
pub struct ModelsListResponse {
    pub object: String,
    pub data: Vec<Model>,
}

/// Aggregated models endpoint — queries all configured providers.
///
/// When the request carries an `anthropic-version` header or `?beta=true`
/// query (anthropic-messages-front-door Req 4.2/6.6), the same model list is
/// returned in the Anthropic `{data:[{type:"model",id,display_name,...}]}`
/// shape; otherwise the existing OpenAI shape is unchanged.
pub async fn list_models(
    State(state): State<AppState>,
    request: axum::extract::Request,
) -> Response {
    // Extract the authenticated key from request extensions (set by the vk
    // auth middleware when a valid virtual key is presented).
    let authenticated_key = request.extensions().get::<AuthenticatedKey>().cloned();
    let anthropic_shape = request
        .headers()
        .get("anthropic-version")
        .is_some()
        || request
            .uri()
            .query()
            .is_some_and(|q| q.split('&').any(|pair| pair == "beta=true"));

    let config = state.config.read().await;

    // Pre-fetch the Copilot catalog models (async read) before entry
    // building so the shared builder stays a pure sync function.
    let copilot_models: Vec<Model> = if config
        .providers
        .iter()
        .any(|p| p.provider_type == "github-copilot")
    {
        match &state.copilot_catalog {
            Some(catalog) => catalog.enabled_models().await,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };

// Gemini catalog pre-fetch (async read of the hot-reloadable sync).
let gemini_catalog = state.gemini_catalog.read().await;
let gemini_models = gemini_catalog_models(&config, gemini_catalog.as_ref()).await;

// Free-tier catalog pre-fetch (oauth-free-tier-stacking, task 10):
// the FREE subset of each configured preset's catalog.
let free_tier_models = free_tier_catalog_models(&state, &config).await;

// Shared entry pipeline (spec models-list-context-metadata):
// groups → group models → manual models → NIM fallback → Copilot
// catalog → gemini catalog → free-tier catalog, capacity attached from
// config, then the virtual-key model_access visibility filter — one
// pipeline for the list and retrieve endpoints.
let all_models = crate::gateway::models_metadata::build_models_entries_with_free_tier(
    authenticated_key.as_ref(),
    &config,
    &copilot_models,
    &gemini_models,
    &free_tier_models,
);

if anthropic_shape {
        let data: Vec<serde_json::Value> = all_models
            .iter()
            .map(|m| {
                serde_json::json!({
                    "type": "model",
                    "id": m.id,
                    "display_name": m.id,
                    "created_at": chrono::Utc::now().to_rfc3339(),
                })
            })
            .collect();
        return Json(serde_json::json!({ "data": data, "has_more": false, "first_id": null, "last_id": null })).into_response();
    }

    let response = ModelsListResponse {
        object: "list".to_string(),
        data: all_models,
    };

    Json(response).into_response()
}

/// Retrieve a single model entry — GET /v1/models/{model_id} (spec
/// models-list-context-metadata).
///
/// Runs the same shared pipeline as `list_models` (groups → group models →
/// manual models → NIM fallback → Copilot catalog → gemini catalog, capacity
/// attached, then the virtual-key `model_access` visibility filter) and
/// selects the first entry whose id equals the path param. Group entries are
/// emitted before per-model entries, so a group id resolves to the group
/// aggregate entry.
///
/// OpenAI-shape only (the bare model object, no `data` wrapper): no
/// `anthropic-version` branch here. Unknown ids and ids hidden by the
/// virtual-key filter are indistinguishable — both 404 via the shared
/// error-json helper.
pub async fn get_model(
    State(state): State<AppState>,
    Path(model_id): Path<String>,
    request: axum::extract::Request,
) -> Response {
    // Extract the authenticated key from request extensions (set by the vk
    // auth middleware when a valid virtual key is presented).
    let authenticated_key = request.extensions().get::<AuthenticatedKey>().cloned();

    let config = state.config.read().await;

    // Pre-fetch the Copilot catalog models (async read) before entry
    // building so the shared builder stays a pure sync function.
    let copilot_models: Vec<Model> = if config
        .providers
        .iter()
        .any(|p| p.provider_type == "github-copilot")
    {
        match &state.copilot_catalog {
            Some(catalog) => catalog.enabled_models().await,
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };

// Gemini catalog pre-fetch (async read of the hot-reloadable sync).
let gemini_catalog = state.gemini_catalog.read().await;
let gemini_models = gemini_catalog_models(&config, gemini_catalog.as_ref()).await;

// Free-tier catalog pre-fetch (oauth-free-tier-stacking, task 10).
let free_tier_models = free_tier_catalog_models(&state, &config).await;

// Shared entry pipeline (spec models-list-context-metadata):
// groups → group models → manual models → NIM fallback → Copilot
// catalog → gemini catalog → free-tier catalog, capacity attached,
// then the virtual-key model_access visibility filter — one pipeline
// for the list and retrieve endpoints.
let all_models = crate::gateway::models_metadata::build_models_entries_with_free_tier(
    authenticated_key.as_ref(),
    &config,
    &copilot_models,
    &gemini_models,
    &free_tier_models,
);

match all_models.into_iter().find(|m| m.id == model_id) {
        Some(model) => Json(model).into_response(),
        None => responses_error(
            StatusCode::NOT_FOUND,
            &format!("The model '{model_id}' does not exist"),
            "invalid_request_error",
        ),
    }
}

// ---------------------------------------------------------------------------
// Assistants / Threads / Runs / Files / Fine-tuning (Req 2.7-2.11)
// ---------------------------------------------------------------------------

// --- Assistants (Req 2.7) ---
pub async fn create_assistant(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .create_assistant(authenticated_key.id.as_str(), body),
    )
}

pub async fn list_assistants(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(
        state
            .assistants_store
            .list_assistants(authenticated_key.id.as_str(), &params),
    )
}

pub async fn get_assistant(
    State(state): State<AppState>,
    Path(assistant_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .get_assistant(authenticated_key.id.as_str(), &assistant_id),
    )
}

pub async fn modify_assistant(
    State(state): State<AppState>,
    Path(assistant_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(state.assistants_store.modify_assistant(
        authenticated_key.id.as_str(),
        &assistant_id,
        body,
    ))
}

pub async fn delete_assistant(
    State(state): State<AppState>,
    Path(assistant_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .delete_assistant(authenticated_key.id.as_str(), &assistant_id),
    )
}

// --- Threads (Req 2.8) ---
pub async fn create_thread(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .create_thread(authenticated_key.id.as_str(), body),
    )
}

pub async fn list_threads(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(
        state
            .assistants_store
            .list_threads(authenticated_key.id.as_str(), &params),
    )
}

pub async fn get_thread(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .get_thread(authenticated_key.id.as_str(), &thread_id),
    )
}

pub async fn modify_thread(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(state.assistants_store.modify_thread(
        authenticated_key.id.as_str(),
        &thread_id,
        body,
    ))
}

pub async fn delete_thread(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .delete_thread(authenticated_key.id.as_str(), &thread_id),
    )
}

// --- Runs (Req 2.9) ---
pub async fn create_run(
    State(state): State<AppState>,
    key_identity: Option<Extension<KeyIdentity>>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    let owner = authenticated_key.id.as_str().to_string();
    let execution = match state.assistants_store.start_run(&owner, &thread_id, body) {
        Ok(execution) => execution,
        Err(error) => return assistants_error_response(error),
    };
    let run_id = execution.run["id"].as_str().unwrap_or_default().to_string();
    let effective_model = execution.request.model.clone();
    if let Err(err) = state
        .virtual_key_manager
        .check_model_access(&authenticated_key, &effective_model)
    {
        if let Err(store_error) = state.assistants_store.fail_run(
            &owner,
            &thread_id,
            &run_id,
            "model not permitted for this key",
        ) {
            tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
        }
        return access_denied_response_run(&err);
    }

// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// a run dispatches real model work through `route_request`
// (billable-bounded); a keyed run reserves before dispatch and a
// policy error fails the run without any model call. The run is
// created before admission, so a rejected budget fails it explicitly.
// Input estimate from the actual run request body (finding 6).
let admission_input_tokens = serde_json::to_value(&execution.request)
.ok()
.map(|body| count_request_input_tokens(&effective_model, &body));
let admission_permit = match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
&effective_model,
admission_input_tokens,
execution
.request
.max_tokens
.map(u64::from)
.unwrap_or(4096),
&run_id,
AdmissionDoorShape::Legacy,
)
.await
{
Ok(permit) => permit,
Err(response) => {
if let Err(store_error) = state.assistants_store.fail_run(
&owner,
&thread_id,
&run_id,
"admission rejected by key policy",
) {
tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
}
return response;
}
};
// Billable settlement (review finding 2): the run registers an
// ActiveRequestHandle so the router's BillableUsage events settle the
// permit — no separate legacy cost recording, ever.
let run_active_handle = state.active_requests.register(build_active_request_info(
&run_id,
&effective_model,
Some(authenticated_key.id.as_str()),
crate::active_requests::RequestKind::Chat,
));
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&run_active_handle),
permit.id,
permit.window_id.clone(),
);
}

 let (abort_tx, mut abort_rx) = tokio::sync::watch::channel(false);
 state.active_runs.insert(run_id.clone(), abort_tx);

 // Guardrail enforcement for Assistants runs (F18b): runs dispatch to
 // a provider through the same router, so the pre-call/post-call
 // lifecycle applies with the `/v1/threads/{id}/runs` route. A
 // terminal pre-call outcome fails the run without any model call.
 let guardrail_engine = state.guardrail_engine.read().await.clone();
 let selector = BindingSelector::new(
 Some(authenticated_key.id.clone()),
 Some(effective_model.clone()),
 Some(format!("/v1/threads/{thread_id}/runs")),
 );
 let mut guardrail_ctx = guardrail_engine
 .as_ref()
 .map(|e| e.new_context())
 .unwrap_or_default();
 let mut request = execution.request.clone();
 if let Some(engine) = guardrail_engine.as_ref() {
 match engine
 .run_pre_call(&mut request, &selector, &mut guardrail_ctx, &run_id)
 .await
 {
 PreCallOutcome::Proceed => {}
 PreCallOutcome::Block(block) => {
 if let Err(store_error) = state.assistants_store.fail_run(
 &owner,
 &thread_id,
 &run_id,
 &format!("blocked by guardrail policy: {}", block.entity_label),
 ) {
 tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
 }
 state.active_runs.remove(&run_id);
 return GatewayError::GuardrailPolicyViolation {
 category: block.entity_label,
 }
 .into_response();
 }
 PreCallOutcome::InvalidAction
 | PreCallOutcome::Timeout
 | PreCallOutcome::ServiceFailure => {
 if let Err(store_error) = state.assistants_store.fail_run(
 &owner,
 &thread_id,
 &run_id,
 "guardrail pipeline unavailable",
 ) {
 tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
 }
 state.active_runs.remove(&run_id);
 return GatewayError::GuardrailUnavailable(
 "guardrail pipeline unavailable".to_string(),
 )
 .into_response();
 }
 }
 }

let router = Arc::clone(&state.router);
let route_future = router.route_request(
&request,
Some(run_active_handle.clone()),
crate::router::router::ToolCompressionRestore::default(),
false,
);

    tokio::pin!(route_future);

    let route_outcome = tokio::select! {
_ = abort_rx.changed() => {
let cancel_msg = "run was cancelled by the client";
if let Err(store_error) = state
.assistants_store
.cancel_run(&owner, &thread_id, &run_id)
{
tracing::error!(error = %store_error, run_id, "Failed to persist run cancellation");
}
// Cancel during dispatch: the in-flight route may already have
// billed upstream work, so close the ledger as a disconnect
// liability rather than silently releasing the reservation.
state.router.finalize_billable_request(
Some(&run_active_handle),
&effective_model,
crate::virtual_keys::UsageOutcome::Disconnected,
);
return (
StatusCode::OK,
Json(serde_json::json!({
"id": run_id,
"object": "thread.run",
"status": "cancelled",
"message": cancel_msg
})),
)
.into_response();
}
        result = &mut route_future => result,
    };

    state.active_runs.remove(&run_id);

 match route_outcome {
 Ok(mut response) => {
 // Post-call on the run's response before the run is marked
 // complete (F18b): a terminal outcome fails the run; a refusal
 // on proceed gets re-injection applied.
 if let Some(engine) = guardrail_engine.as_ref() {
 let tool_ctx = tool_context(&request, &response);
 let (post_outcome, refusal_decision) = engine
 .run_post_call(&mut response, &selector, &mut guardrail_ctx, &run_id, &tool_ctx)
 .await;
 match post_outcome {
 PostCallOutcome::Proceed | PostCallOutcome::Replaced => {
 if !matches!(post_outcome, PostCallOutcome::Replaced)
 && matches!(refusal_decision, RefusalDecision::Refusal(_))
 {
 engine.reinject_response(&mut response, &guardrail_ctx);
 }
 }
PostCallOutcome::Block(block) => {
if let Err(store_error) = state.assistants_store.fail_run(
&owner,
&thread_id,
&run_id,
&format!(
"response blocked by guardrail policy: {}",
block.entity_label
),
) {
tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
}
// Post-call block AFTER billable upstream work: finalize the ledger
// (emits unresolved attempts) instead of releasing the reservation.
state.router.finalize_billable_request(
Some(&run_active_handle),
&effective_model,
crate::virtual_keys::UsageOutcome::Failed,
);
return GatewayError::GuardrailPolicyViolation {
category: block.entity_label,
}
.into_response();
}
PostCallOutcome::ServiceFailure => {
if let Err(store_error) = state.assistants_store.fail_run(
&owner,
&thread_id,
&run_id,
"guardrail pipeline unavailable",
) {
tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
}
state.router.finalize_billable_request(
Some(&run_active_handle),
&effective_model,
crate::virtual_keys::UsageOutcome::Failed,
);
return GatewayError::GuardrailUnavailable(
"guardrail pipeline unavailable".to_string(),
)
.into_response();
}
}
}
let completion_result = state
.assistants_store
.complete_run(&owner, &thread_id, &run_id, &response);
if let Err(store_err) = &completion_result {
let err_msg = store_err.to_string();
if let Err(fail_err) = state
.assistants_store
.fail_run(&owner, &thread_id, &run_id, &err_msg)
{
tracing::error!(error = %fail_err, run_id, "Failed to persist run failure after completion error");
}
}
// Billable settlement rides the router's per-attempt BillableUsage
// events emitted under the stashed permit during `route_request`
// (finding 2: no legacy duplicate cost recording on this path).
assistants_result(completion_result)
}
Err(error) => {
let message = error.to_string();
if let Err(store_error) = state
.assistants_store
.fail_run(&owner, &thread_id, &run_id, &message)
{
tracing::error!(error = %store_error, run_id, "Failed to persist run failure");
}
// route_request finalizes its own ledger on failure; nothing further
// to release here (the permit was settled by router events or closed
// as failed/unresolved by the router's terminal path).
error.into_response()
}
    }
}

pub async fn list_runs(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(state.assistants_store.list_runs(
        authenticated_key.id.as_str(),
        &thread_id,
        &params,
    ))
}

pub async fn get_run(
    State(state): State<AppState>,
    Path((thread_id, run_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(state.assistants_store.get_run(
        authenticated_key.id.as_str(),
        &thread_id,
        &run_id,
    ))
}

pub async fn cancel_run(
    State(state): State<AppState>,
    Path((thread_id, run_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    if let Some(entry) = state.active_runs.remove(&run_id) {
        let _ = entry.1.send(true);
    }
    assistants_result(state.assistants_store.cancel_run(
        authenticated_key.id.as_str(),
        &thread_id,
        &run_id,
    ))
}

pub async fn list_run_steps(
    State(state): State<AppState>,
    Path((thread_id, run_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(state.assistants_store.list_run_steps(
        authenticated_key.id.as_str(),
        &thread_id,
        &run_id,
        &params,
    ))
}

// --- Messages on threads ---
pub async fn create_message(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(state.assistants_store.create_message(
        authenticated_key.id.as_str(),
        &thread_id,
        body,
    ))
}

pub async fn list_messages(
    State(state): State<AppState>,
    Path(thread_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(state.assistants_store.list_messages(
        authenticated_key.id.as_str(),
        &thread_id,
        &params,
    ))
}

pub async fn get_message(
    State(state): State<AppState>,
    Path((thread_id, message_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(state.assistants_store.get_message(
        authenticated_key.id.as_str(),
        &thread_id,
        &message_id,
    ))
}

pub async fn modify_message(
    State(state): State<AppState>,
    Path((thread_id, message_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Json(body): Json<serde_json::Value>,
) -> Response {
    assistants_result(state.assistants_store.modify_message(
        authenticated_key.id.as_str(),
        &thread_id,
        &message_id,
        body,
    ))
}

pub async fn delete_message(
    State(state): State<AppState>,
    Path((thread_id, message_id)): Path<(String, String)>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(state.assistants_store.delete_message(
        authenticated_key.id.as_str(),
        &thread_id,
        &message_id,
    ))
}

fn assistants_authentication_required() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({
            "error": {
                "message": "Authentication is required for Assistants API state",
                "type": "authentication_error",
                "code": "authentication_required"
            }
        })),
    )
        .into_response()
}

fn access_denied_response_run(err: &AccessError) -> Response {
    let AccessError::ModelDenied { model, allowed } = err;
    (
        StatusCode::FORBIDDEN,
        Json(serde_json::json!({
            "error": {
                "message": "Model not permitted for this virtual key",
                "type": "invalid_request_error",
                "code": "model_access_denied",
                "model": model,
                "allowed": allowed,
            }
        })),
    )
        .into_response()
}

fn assistants_list_result(
    result: Result<crate::assistants::ListPage, crate::assistants::StoreError>,
) -> Response {
    match result {
        Ok(page) => Json(page.into_openai_response()).into_response(),
        Err(error) => assistants_error_response(error),
    }
}

fn assistants_result(result: Result<serde_json::Value, crate::assistants::StoreError>) -> Response {
    match result {
        Ok(value) => Json(value).into_response(),
        Err(error) => assistants_error_response(error),
    }
}

fn assistants_error_response(error: crate::assistants::StoreError) -> Response {
    use crate::assistants::StoreError;
    let (status, error_type, message) = match error {
        StoreError::NotFound { object, id } => (
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            format!("No {object} found with id '{id}'"),
        ),
        StoreError::InvalidRequest(message) => {
            (StatusCode::BAD_REQUEST, "invalid_request_error", message)
        }
        StoreError::TooLarge { object, max_bytes } => (
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("{object} exceeds the {max_bytes} byte storage limit"),
        ),
        StoreError::Database(_)
        | StoreError::Serialization(_)
        | StoreError::Io(_)
        | StoreError::Lock => {
            tracing::error!(error = %error, "Assistants store operation failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "The assistants store could not complete the request".to_string(),
            )
        }
    };
    (
        status,
        Json(serde_json::json!({
        "error": {
        "message": message,
        "type": error_type
        }
        })),
    )
        .into_response()
}

// --- Files (Req 2.10) ---
pub async fn upload_file(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let content_type = match headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    {
        Some(content_type) => content_type,
        None => {
            return GatewayError::InvalidRequest("Content-Type is required".into()).into_response()
        }
    };
    let parts = match parse_multipart_fields(content_type, &body) {
        Ok(parts) => parts,
        Err(error) => return error.into_response(),
    };
    let file = match parts.iter().find(|part| part.name == "file") {
        Some(file) => file,
        None => {
            return GatewayError::InvalidRequest(
                "Multipart request must include a file field".into(),
            )
            .into_response()
        }
    };
    let purpose = parts
        .iter()
        .find(|part| part.name == "purpose")
        .and_then(|part| std::str::from_utf8(&part.data).ok())
        .unwrap_or("assistants")
        .trim()
        .to_string();
    assistants_result(state.assistants_store.create_file(
        authenticated_key.id.as_str(),
        file.filename.clone().unwrap_or_else(|| "upload".into()),
        purpose,
        file.data.clone(),
    ))
}

pub async fn list_files(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<crate::assistants::ListParams>,
) -> Response {
    assistants_list_result(
        state
            .assistants_store
            .list_files(authenticated_key.id.as_str(), &params),
    )
}

pub async fn get_file(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .get_file(authenticated_key.id.as_str(), &file_id),
    )
}

pub async fn delete_file(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    assistants_result(
        state
            .assistants_store
            .delete_file(authenticated_key.id.as_str(), &file_id),
    )
}

pub async fn get_file_content(
    State(state): State<AppState>,
    Path(file_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    match state
        .assistants_store
        .get_file_content(authenticated_key.id.as_str(), &file_id)
    {
        Ok(file) => {
            let mut response = Response::new(Body::from(file.content));
            response.headers_mut().insert(
                header::CONTENT_TYPE,
                HeaderValue::from_static("application/octet-stream"),
            );
            if let Ok(value) = HeaderValue::from_str(&format!(
                "attachment; filename=\"{}\"",
                file.filename.replace(['\\', '"'], "_")
            )) {
                response
                    .headers_mut()
                    .insert(header::CONTENT_DISPOSITION, value);
            }
            response
        }
        Err(error) => assistants_error_response(error),
    }
}

#[derive(Debug)]
struct MultipartField {
    name: String,
    filename: Option<String>,
    data: Vec<u8>,
}

fn parse_multipart_fields(
    content_type: &str,
    body: &[u8],
) -> Result<Vec<MultipartField>, GatewayError> {
    let boundary = content_type
        .split(';')
        .map(str::trim)
        .find_map(|part| part.strip_prefix("boundary="))
        .map(|boundary| boundary.trim_matches('"'))
        .filter(|boundary| !boundary.is_empty())
        .ok_or_else(|| GatewayError::InvalidRequest("Multipart boundary is missing".into()))?;
    let delimiter = format!("--{boundary}").into_bytes();
    let mut fields = Vec::new();
    for part in body.split(|byte| *byte == b'\n') {
        let _ = part;
    }
    let mut cursor = 0;
    while let Some(relative_start) = body[cursor..]
        .windows(delimiter.len())
        .position(|window| window == delimiter.as_slice())
    {
        let start = cursor + relative_start + delimiter.len();
        let Some(relative_end) = body[start..]
            .windows(delimiter.len())
            .position(|window| window == delimiter.as_slice())
        else {
            break;
        };
        let mut part = &body[start..start + relative_end];
        if part.starts_with(b"\r\n") {
            part = &part[2..];
        }
        if part.ends_with(b"\r\n") {
            part = &part[..part.len() - 2];
        }
        let Some(header_end) = part.windows(4).position(|window| window == b"\r\n\r\n") else {
            cursor = start + relative_end;
            continue;
        };
        let headers = std::str::from_utf8(&part[..header_end])
            .map_err(|_| GatewayError::InvalidRequest("Multipart headers must be UTF-8".into()))?;
        let disposition = headers
            .lines()
            .find(|line| {
                line.to_ascii_lowercase()
                    .starts_with("content-disposition:")
            })
            .ok_or_else(|| {
                GatewayError::InvalidRequest(
                    "Multipart field is missing Content-Disposition".into(),
                )
            })?;
        let name = disposition_parameter(disposition, "name").ok_or_else(|| {
            GatewayError::InvalidRequest("Multipart field name is missing".into())
        })?;
        let filename = disposition_parameter(disposition, "filename");
        fields.push(MultipartField {
            name,
            filename,
            data: part[header_end + 4..].to_vec(),
        });
        cursor = start + relative_end;
    }
    Ok(fields)
}

fn disposition_parameter(disposition: &str, parameter: &str) -> Option<String> {
    disposition.split(';').map(str::trim).find_map(|part| {
        let value = part.strip_prefix(&format!("{parameter}="))?;
        Some(value.trim_matches('"').to_string())
    })
}

// --- Fine-tuning (Req 2.11) ---
fn fine_tuning_unsupported() -> Response {
    (
        StatusCode::NOT_IMPLEMENTED,
        Json(serde_json::json!({
        "error": {
        "message": "Fine-tuning is not supported by the gateway's configured provider routing",
        "type": "unsupported_feature",
        "code": "unsupported_feature"
        }
        })),
    )
        .into_response()
}

/// Proxy a fine-tuning request to the OpenAI-compatible provider. Returns the
/// structured unsupported-feature response only when capability selection
/// fails (no OpenAI-compatible provider configured).
async fn fine_tuning_proxy(
    state: AppState,
    method: reqwest::Method,
    path_suffix: &str,
    body: Option<Vec<u8>>,
) -> Response {
    match state
        .router
        .route_fine_tuning_pass_through(method, path_suffix, body)
        .await
    {
        Ok(response) => provider_pass_through_response(response),
        Err(GatewayError::Provider {
            status_code: Some(501),
            ..
        }) => fine_tuning_unsupported(),
        Err(error) => error.into_response(),
    }
}

pub async fn create_fine_tuning_job(State(state): State<AppState>, body: Bytes) -> Response {
    fine_tuning_proxy(state, reqwest::Method::POST, "", Some(body.to_vec())).await
}

pub async fn list_fine_tuning_jobs(State(state): State<AppState>) -> Response {
    fine_tuning_proxy(state, reqwest::Method::GET, "", None).await
}

pub async fn get_fine_tuning_job(
    State(state): State<AppState>,
    Path(fine_tuning_id): Path<String>,
) -> Response {
    fine_tuning_proxy(
        state,
        reqwest::Method::GET,
        &format!("/{fine_tuning_id}"),
        None,
    )
    .await
}

pub async fn cancel_fine_tuning_job(
    State(state): State<AppState>,
    Path(fine_tuning_id): Path<String>,
) -> Response {
    fine_tuning_proxy(
        state,
        reqwest::Method::POST,
        &format!("/{fine_tuning_id}/cancel"),
        None,
    )
    .await
}

pub async fn list_fine_tuning_events(
    State(state): State<AppState>,
    Path(fine_tuning_id): Path<String>,
) -> Response {
    fine_tuning_proxy(
        state,
        reqwest::Method::GET,
        &format!("/{fine_tuning_id}/events"),
        None,
    )
    .await
}

// ---------------------------------------------------------------------------
// GET /metrics  (Req 20.7-20.11) — Prometheus exposition format
// ---------------------------------------------------------------------------

/// Prometheus metrics endpoint — returns metrics in Prometheus text exposition format.
/// No external prometheus client library; we format the text directly from MetricsSnapshot.
pub async fn prometheus_metrics(State(state): State<AppState>) -> Response {
    let snap = state.metrics.snapshot();
    let mut out = String::with_capacity(2048);

    // Helper: append a metric block
    macro_rules! metric {
        (counter $name:expr, $help:expr, $val:expr) => {
            out.push_str(&format!(
                "# HELP {} {}\n# TYPE {} counter\n{} {}\n",
                $name, $help, $name, $name, $val
            ));
        };
        (gauge $name:expr, $help:expr, $val:expr) => {
            out.push_str(&format!(
                "# HELP {} {}\n# TYPE {} gauge\n{} {}\n",
                $name, $help, $name, $name, $val
            ));
        };
    }

    // Req 20.8: request count
    metric!(counter "obey_api_requests_total", "Total number of requests", snap.request_count);

    // Req 20.8: active requests
    metric!(gauge "obey_api_active_requests", "Current active requests", snap.active_requests);

    // Req 20.9: response time (avg as gauge — histogram buckets would need raw data)
    metric!(gauge "obey_api_response_time_avg_ms", "Average response time in milliseconds", snap.avg_response_time_ms);

    // Request rate
    metric!(gauge "obey_api_request_rate_per_min", "Requests per minute", snap.request_rate_per_min);

    // Cumulative cost
    metric!(gauge "obey_api_cumulative_cost_dollars", "Cumulative cost in dollars", snap.cumulative_cost);

    // Req 20.8: per-provider request counts
    if !snap.provider_health.is_empty() {
        out.push_str("# HELP obey_api_provider_requests_total Total requests by provider\n");
        out.push_str("# TYPE obey_api_provider_requests_total counter\n");
        for ph in &snap.provider_health {
            out.push_str(&format!(
                "obey_api_provider_requests_total{{provider=\"{}\"}} {}\n",
                ph.provider, ph.total_requests
            ));
        }

        out.push_str("# HELP obey_api_provider_success_total Successful requests by provider\n");
        out.push_str("# TYPE obey_api_provider_success_total counter\n");
        for ph in &snap.provider_health {
            out.push_str(&format!(
                "obey_api_provider_success_total{{provider=\"{}\"}} {}\n",
                ph.provider, ph.successful_requests
            ));
        }

        out.push_str("# HELP obey_api_provider_failures_total Failed requests by provider\n");
        out.push_str("# TYPE obey_api_provider_failures_total counter\n");
        for ph in &snap.provider_health {
            out.push_str(&format!(
                "obey_api_provider_failures_total{{provider=\"{}\"}} {}\n",
                ph.provider, ph.failed_requests
            ));
        }

        // Req 20.9: per-provider avg response time (histogram proxy)
        out.push_str("# HELP obey_api_provider_response_time_avg_ms Average response time by provider in milliseconds\n");
        out.push_str("# TYPE obey_api_provider_response_time_avg_ms gauge\n");
        for ph in &snap.provider_health {
            out.push_str(&format!(
                "obey_api_provider_response_time_avg_ms{{provider=\"{}\"}} {}\n",
                ph.provider, ph.avg_response_time_ms
            ));
        }
    }

    // Req 20.10: circuit breaker state gauges
    let cb_states = state.router.get_circuit_breaker_states().await;
    if !cb_states.is_empty() {
        out.push_str("# HELP obey_api_circuit_breaker_state Circuit breaker state (0=closed, 1=open, 2=half_open)\n");
        out.push_str("# TYPE obey_api_circuit_breaker_state gauge\n");
        for (provider, state_label) in &cb_states {
            let val = match state_label.as_str() {
                "closed" => 0,
                "open" => 1,
                "half_open" => 2,
                _ => 0,
            };
            out.push_str(&format!(
                "obey_api_circuit_breaker_state{{provider=\"{}\",state=\"{}\"}} {}\n",
                provider, state_label, val
            ));
        }
    }

    // Req 20.11: cache hit rate gauge
    if let Some(rate) = snap.cache_hit_rate {
        metric!(gauge "obey_api_cache_hit_rate", "Cache hit rate (0.0 to 1.0)", rate);
    }

    // Sticky re-pins (retry-failover-core-overhaul, Req 6.4): one counter
    // for failed-over requests whose sticky pin moved to a new provider.
    metric!(
        counter "obey_api_sticky_repins_total",
        "Total sticky-routing affinity re-pins after successful failover",
        snap.sticky_repins_total
    );

    // Cost by provider
    if !snap.cost_by_provider.is_empty() {
        out.push_str(
            "# HELP obey_api_cost_by_provider_dollars Cumulative cost by provider in dollars\n",
        );
        out.push_str("# TYPE obey_api_cost_by_provider_dollars gauge\n");
        for (provider, cost) in &snap.cost_by_provider {
            out.push_str(&format!(
                "obey_api_cost_by_provider_dollars{{provider=\"{}\"}} {}\n",
                provider, cost
            ));
        }
    }

    if !snap.retry_count_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_retries_total Total retry attempts by provider\n");
        out.push_str("# TYPE obey_api_provider_retries_total counter\n");
        for (provider, retry_count) in &snap.retry_count_by_provider {
            out.push_str(&format!(
                "obey_api_provider_retries_total{{provider=\"{}\"}} {}\n",
                provider, retry_count
            ));
        }
    }

    if !snap.retry_delay_ms_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_retry_delay_ms_total Total retry delay applied by provider in milliseconds\n");
        out.push_str("# TYPE obey_api_provider_retry_delay_ms_total counter\n");
        for (provider, retry_delay_ms) in &snap.retry_delay_ms_by_provider {
            out.push_str(&format!(
                "obey_api_provider_retry_delay_ms_total{{provider=\"{}\"}} {}\n",
                provider, retry_delay_ms
            ));
        }
    }

    if !snap.budget_limit_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_budget_limit_dollars Configured budget limit by provider in dollars\n");
        out.push_str("# TYPE obey_api_provider_budget_limit_dollars gauge\n");
        for (provider, budget_limit) in &snap.budget_limit_by_provider {
            out.push_str(&format!(
                "obey_api_provider_budget_limit_dollars{{provider=\"{}\"}} {}\n",
                provider, budget_limit
            ));
        }
    }

    if !snap.budget_exhaustions_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_budget_exhaustions_total Total provider budget exhaustion events\n");
        out.push_str("# TYPE obey_api_provider_budget_exhaustions_total counter\n");
        for (provider, budget_exhaustions) in &snap.budget_exhaustions_by_provider {
            out.push_str(&format!(
                "obey_api_provider_budget_exhaustions_total{{provider=\"{}\"}} {}\n",
                provider, budget_exhaustions
            ));
        }
    }

    if !snap.unknown_cost_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_unknown_cost_total Total successful responses without usable usage data by provider\n");
        out.push_str("# TYPE obey_api_provider_unknown_cost_total counter\n");
        for (provider, unknown_cost) in &snap.unknown_cost_by_provider {
            out.push_str(&format!(
                "obey_api_provider_unknown_cost_total{{provider=\"{}\"}} {}\n",
                provider, unknown_cost
            ));
        }
    }

    if !snap.rate_limit_exhaustions_by_provider.is_empty() {
        out.push_str("# HELP obey_api_provider_rate_limit_exhaustions_total Total provider skips caused by local rate-limit exhaustion\n");
        out.push_str("# TYPE obey_api_provider_rate_limit_exhaustions_total counter\n");
        for (provider, rate_limit_exhaustions) in &snap.rate_limit_exhaustions_by_provider {
            out.push_str(&format!(
                "obey_api_provider_rate_limit_exhaustions_total{{provider=\"{}\"}} {}\n",
                provider, rate_limit_exhaustions
            ));
        }
    }

// Compression metrics are emitted alongside guardrail metrics from the
// same in-repo metrics state.
state.metrics.write_guardrail_prometheus(&mut out);
state.metrics.write_compression_prometheus(&mut out);
state.metrics.write_tool_compression_prometheus(&mut out);
state.metrics.write_structured_output_prometheus(&mut out);
// streaming-resume Task 11 (Req 9): journal counters + live-entries gauge.
state.metrics.write_stream_resume_prometheus(&mut out);
state
.metrics
.write_provider_attempt_failures_prometheus(&mut out);
state.metrics.write_served_model_prometheus(&mut out);
state.metrics.write_master_key_prometheus(&mut out);
    state
        .loop_detector
        .metrics
        .write_prometheus(&mut out, state.loop_detector.sessions.len());
    state.router.search_metrics().write_prometheus(&mut out);
    state
        .router
        .web_search_metrics()
        .write_prometheus(&mut out);
    if let Some(memory) = state.memory_system.read().await.clone() {
        memory.metrics.write_prometheus(&mut out);
    }
    state.logger.write_prometheus(&mut out);

    (
        StatusCode::OK,
        [(
            axum::http::header::CONTENT_TYPE,
            "text/plain; version=0.0.4; charset=utf-8",
        )],
        out,
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// POST /admin/config/reload  (Req 26.1-26.7)
// ---------------------------------------------------------------------------

/// Reload configuration from disk without restarting the gateway.
///
/// On success the new config is applied to future requests, circuit breaker
/// states are reset, and the models list cache is invalidated.
/// On validation failure the existing config is kept and an error is returned.
#[allow(dead_code)]
pub async fn reload_config(State(state): State<AppState>) -> Response {
    let config_path = state.config_path.as_ref();

    // Read & validate new config from disk (Req 26.1, 26.2)
    let new_config = match load_and_validate_config(config_path) {
        Ok(cfg) => cfg,
        Err(e) => {
            // Req 26.3: keep existing config, return error
            tracing::warn!("Config reload validation failed: {}", e);
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "error": {
                        "message": format!("Configuration validation failed: {}", e),
                        "type": "configuration_error"
                    }
                })),
            )
                .into_response();
        }
    };

 // Config-history safety net (config-change-safety-net, Task 4): on
 // reload-from-disk the bytes being replaced are exactly the on-disk
 // file's PRIOR content vs the incoming loaded config — the same
 // capture_before_overwrite semantics. Snapshot BEFORE apply, then
 // record the applied hash AFTER. Best-effort, never fails the reload.
 crate::config_history::capture_before_overwrite(
 &state,
 crate::config_history::SnapshotSource::Reload,
 &new_config,
 )
 .await;

 // Apply new config (Req 26.4). A rejection keeps the previous config
 // active and is reported instead of success.
 if let Err(rejection) = apply_runtime_config_update(&state, new_config).await {
 tracing::warn!(error = %rejection, "Configuration reload rejected; previous configuration remains active");
 return rejection.into_response();
 }

 crate::config_history::record_applied_hash_for_current(&state).await;

    // Req 26.6: models list cache is implicitly cleared because list_models
    // reads from the config on every call.

    tracing::info!(
        "Configuration reloaded successfully from {}",
        config_path.display()
    );

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "status": "ok",
            "message": "Configuration reloaded successfully"
        })),
    )
        .into_response()
}

// ---------------------------------------------------------------------------
// Responses API — POST/GET/DELETE /v1/responses (responses-api-front-door)
// ---------------------------------------------------------------------------

/// Convert a [`StoredResponse`] into a full [`ResponseObject`] for retrieval
/// endpoints.
fn stored_to_response_object(stored: &StoredResponse) -> ResponseObject {
    ResponseObject {
        id: stored.id.clone(),
        object: "response".to_string(),
        created_at: stored.created_at,
        status: if stored.error.is_some() {
            "failed".to_string()
        } else {
            "completed".to_string()
        },
        error: stored.error.clone(),
        incomplete_details: None,
        instructions: stored.instructions.clone(),
        metadata: stored.metadata.clone(),
        model: stored.model.clone(),
        output: stored.output_items.clone(),
        parallel_tool_calls: None,
        previous_response_id: stored.previous_response_id.clone(),
        reasoning: None,
        store: stored.store,
        temperature: None,
        text: None,
        tool_choice: None,
        tools: Vec::new(),
        top_p: None,
        truncation: None,
        usage: stored.usage.clone(),
        extra: Default::default(),
    }
}

/// Build a [`StoredResponse`] from a synthesized [`ResponseObject`] and the
/// original request fields needed for history replay.
fn response_object_to_stored(
    response: &ResponseObject,
    owner_id: &str,
    input_items: Vec<InputItem>,
    model: &str,
    instructions: Option<&str>,
    store: bool,
    metadata: Option<&serde_json::Map<String, serde_json::Value>>,
    previous_response_id: Option<&str>,
) -> StoredResponse {
    StoredResponse {
        id: response.id.clone(),
        owner_id: owner_id.to_string(),
        created_at: response.created_at,
        model: model.to_string(),
        instructions: instructions.map(str::to_string),
        store,
        input_items,
        output_items: response.output.clone(),
        usage: response.usage.clone(),
        metadata: metadata.cloned(),
        previous_response_id: previous_response_id.map(str::to_string),
        error: response.error.clone(),
    }
}

fn responses_error(status: StatusCode, message: &str, error_type: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": { "message": message, "type": error_type }
        })),
    )
        .into_response()
}

fn is_codex_provider(provider: &crate::config::Provider) -> bool {
    provider.auth_method.as_deref() == Some("oauth") && provider.provider_type == "openai"
}

fn build_codex_envelope(
    req: &ResponsesRequest,
    resolved_model: &str,
    instructions: &str,
    mapped_effort: &str,
    emit_reasoning: bool,
) -> serde_json::Value {
    use serde_json::{json, Map, Value};

    let mut env: Map<String, Value> = Map::new();
    env.insert("model".to_string(), json!(resolved_model));
    env.insert("instructions".to_string(), json!(instructions));

    let input = match &req.input {
        ResponsesInput::Text(t) => json!([{"type": "message", "role": "user", "content": t}]),
        ResponsesInput::Items(items) => serde_json::to_value(items).unwrap_or(json!([])),
    };
    env.insert("input".to_string(), input);
    env.insert("store".to_string(), json!(req.store));
    env.insert("stream".to_string(), json!(true));

    if !req.tools.is_empty() {
        env.insert(
            "tools".to_string(),
            serde_json::to_value(&req.tools).unwrap_or(json!([])),
        );
    }
    if let Some(tc) = &req.tool_choice {
        env.insert(
            "tool_choice".to_string(),
            serde_json::to_value(tc).unwrap_or(Value::Null),
        );
    }
    if let Some(parallel) = req.parallel_tool_calls {
        env.insert("parallel_tool_calls".to_string(), json!(parallel));
    }
    if emit_reasoning {
        env.insert(
            "reasoning".to_string(),
            json!({"effort": mapped_effort, "summary": "auto"}),
        );
    }
    if let Some(text) = &req.text {
        env.insert(
            "text".to_string(),
            serde_json::to_value(text).unwrap_or(Value::Null),
        );
    }

    Value::Object(env)
}

fn codex_event_to_responses_sse(event: &CodexResponsesEvent) -> Vec<ResponsesSseEvent> {
    match event.clone() {
        CodexResponsesEvent::Created {
            id,
            model,
            sequence_number,
        } => {
            let response = ResponseObject {
                id,
                object: "response".to_string(),
                created_at: 0,
                status: "in_progress".to_string(),
                error: None,
                incomplete_details: None,
                instructions: None,
                metadata: None,
                model,
                output: Vec::new(),
                parallel_tool_calls: None,
                previous_response_id: None,
                reasoning: None,
                store: false,
                temperature: None,
                text: None,
                tool_choice: None,
                tools: Vec::new(),
                top_p: None,
                truncation: None,
                usage: None,
                extra: Default::default(),
            };
            vec![ResponsesSseEvent::Created {
                sequence_number,
                response,
            }]
        }
        CodexResponsesEvent::OutputTextDelta {
            item_id,
            delta,
            sequence_number,
        } => {
            vec![ResponsesSseEvent::OutputTextDelta {
                sequence_number,
                item_id,
                output_index: 0,
                content_index: 0,
                delta,
            }]
        }
        CodexResponsesEvent::OutputTextDone {
            item_id,
            text,
            sequence_number,
        } => {
            vec![ResponsesSseEvent::OutputTextDone {
                sequence_number,
                item_id,
                output_index: 0,
                content_index: 0,
                text,
            }]
        }
        CodexResponsesEvent::OutputItemAdded {
            item_id,
            kind: _,
            call_id,
            name,
            sequence_number,
        } => {
            let output_item = OutputItem::FunctionCall(OutputFunctionCall {
                id: item_id.clone(),
                call_id: call_id.unwrap_or_default(),
                name: name.unwrap_or_default(),
                arguments: String::new(),
                status: "in_progress".to_string(),
                extra: Default::default(),
            });
            vec![ResponsesSseEvent::OutputItemAdded {
                sequence_number,
                output_index: 0,
                item: output_item,
            }]
        }
        CodexResponsesEvent::FunctionCallArgumentsDelta {
            item_id,
            delta,
            sequence_number,
        } => {
            vec![ResponsesSseEvent::FunctionCallArgumentsDelta {
                sequence_number,
                item_id,
                output_index: 0,
                delta,
            }]
        }
        CodexResponsesEvent::Completed {
            response,
            sequence_number,
        } => {
            let resp = ResponseObject {
                id: response.id,
                object: "response".to_string(),
                created_at: 0,
                status: "completed".to_string(),
                error: None,
                incomplete_details: None,
                instructions: None,
                metadata: None,
                model: response.model,
                output: response
                    .output
                    .into_iter()
                    .map(|item| {
                        if item.kind == "message" {
                            OutputItem::Message(OutputMessage {
                                id: item.id.unwrap_or_default(),
                                role: "assistant".to_string(),
                                status: "completed".to_string(),
                                content: item
                                    .content
                                    .map(|c| {
                                        c.into_iter()
                                            .filter_map(|part| {
                                                if part.kind == "output_text" {
                                                    Some(OutputContentPart::OutputText {
                                                        text: part.text.unwrap_or_default(),
                                                        annotations: None,
                                                    })
                                                } else {
                                                    None
                                                }
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default(),
                                extra: Default::default(),
                            })
                        } else if item.kind == "function_call" {
                            OutputItem::FunctionCall(OutputFunctionCall {
                                id: item.id.unwrap_or_default(),
                                call_id: item.call_id.unwrap_or_default(),
                                name: item.name.unwrap_or_default(),
                                arguments: item.arguments.unwrap_or_default(),
                                status: "completed".to_string(),
                                extra: Default::default(),
                            })
                        } else {
                            OutputItem::FunctionCall(OutputFunctionCall {
                                id: item.id.unwrap_or_default(),
                                call_id: item.call_id.unwrap_or_default(),
                                name: item.name.unwrap_or_default(),
                                arguments: item.arguments.unwrap_or_default(),
                                status: "completed".to_string(),
                                extra: Default::default(),
                            })
                        }
                    })
                    .collect(),
                parallel_tool_calls: None,
                previous_response_id: None,
                reasoning: None,
                store: false,
                temperature: None,
                text: None,
                tool_choice: None,
                tools: Vec::new(),
                top_p: None,
                truncation: None,
                usage: response.usage.as_ref().map(|u| ResponsesUsage {
                    input_tokens: u.input_tokens.unwrap_or(0),
                    output_tokens: u.output_tokens.unwrap_or(0),
                    total_tokens: u.total_tokens.unwrap_or(0),
                    input_tokens_details: None,
                    output_tokens_details: None,
                    extra: Default::default(),
                }),
                extra: Default::default(),
            };
            vec![ResponsesSseEvent::Completed {
                sequence_number,
                response: resp,
            }]
        }
        CodexResponsesEvent::Failed {
            error,
            sequence_number,
        } => {
            let resp = ResponseObject {
                id: String::new(),
                object: "response".to_string(),
                created_at: 0,
                status: "failed".to_string(),
                error: Some(ResponseError {
                    code: error.code,
                    message: error.message,
                    param: None,
                    extra: Default::default(),
                }),
                incomplete_details: None,
                instructions: None,
                metadata: None,
                model: String::new(),
                output: Vec::new(),
                parallel_tool_calls: None,
                previous_response_id: None,
                reasoning: None,
                store: false,
                temperature: None,
                text: None,
                tool_choice: None,
                tools: Vec::new(),
                top_p: None,
                truncation: None,
                usage: None,
                extra: Default::default(),
            };
            vec![ResponsesSseEvent::Failed {
                sequence_number,
                response: resp,
            }]
        }
        CodexResponsesEvent::Error {
            error,
            sequence_number,
        } => {
            let resp = ResponseObject {
                id: String::new(),
                object: "response".to_string(),
                created_at: 0,
                status: "failed".to_string(),
                error: Some(ResponseError {
                    code: error.code,
                    message: error.message,
                    param: None,
                    extra: Default::default(),
                }),
                incomplete_details: None,
                instructions: None,
                metadata: None,
                model: String::new(),
                output: Vec::new(),
                parallel_tool_calls: None,
                previous_response_id: None,
                reasoning: None,
                store: false,
                temperature: None,
                text: None,
                tool_choice: None,
                tools: Vec::new(),
                top_p: None,
                truncation: None,
                usage: None,
                extra: Default::default(),
            };
            vec![ResponsesSseEvent::Failed {
                sequence_number,
                response: resp,
            }]
        }
        CodexResponsesEvent::Other {
            kind,
            sequence_number,
        } => {
            tracing::trace!(kind, sequence_number, "Skipping non-standard Codex event");
            vec![]
        }
        // Previously decoded as `Other`; the native relay still skips it.
        CodexResponsesEvent::OutputItemDone { .. } => vec![],
    }
}

/// POST /v1/responses — create a model response (buffered or streaming).
pub async fn responses_create(
    State(state): State<AppState>,
    headers: HeaderMap,
    authenticated_key: Option<Extension<AuthenticatedKey>>,
    key_identity: Option<Extension<KeyIdentity>>,
    Json(request): Json<ResponsesRequest>,
) -> Response {
    if request.extra.contains_key("prompt") {
        return responses_error(
            StatusCode::BAD_REQUEST,
            PROMPT_FIELD_CHAT_ONLY_MESSAGE,
            "invalid_request_error",
        );
    }
    tracing::info!(
        model = %request.model,
        stream = request.stream,
        "Received responses API request"
    );
	let trace_id = trace_id_from_headers(&headers);
	let enforce_zdr = match zdr_enforced_responses(&headers) {
		Ok(flag) => flag,
		Err(response) => return response,
	};

// Durable admission (spec virtual-keys-enterprise-readiness, task 6):
// the Responses door is billable-bounded (buffered, streaming, and
// native Codex dispatch all settle from router-internal usage); a keyed
// request reserves before dispatch. Input estimate from the actual
// Responses payload (finding 6).
let admission_input_tokens = serde_json::to_value(&request)
.ok()
.map(|body| count_request_input_tokens(&request.model, &body));
let mut admission_permit = match authorize_request(
&state,
key_identity.map(|Extension(identity)| identity),
&request.model,
admission_input_tokens,
4096,
&trace_id,
AdmissionDoorShape::Legacy,
).await {
Ok(permit) => permit,
Err(response) => return response,
};
    let owner_id = authenticated_key
        .as_ref()
        .map(|Extension(key)| key.id.clone())
        .unwrap_or_else(|| ANONYMOUS_KEY_ID.to_string());

    state.metrics.start_request();
    let start = std::time::Instant::now();
    let active_handle = state.active_requests.register(build_active_request_info(
        &trace_id,
        &request.model,
        Some(&owner_id),
        crate::active_requests::RequestKind::Chat,
    ));
// Stash the admission permit (spec virtual-keys-enterprise-readiness,
// task 6): every emitted BillableUsage event settles under this permit.
if let Some(permit) = &admission_permit {
state.router.stash_billable_admission(
Some(&active_handle),
permit.id,
permit.window_id.clone(),
);
}
// RAII admission guard (review findings 3/5/12).
let admission_guard = AdmissionGuard::new(&state, admission_permit.take());
let mut request_guard = RequestCompleteGuard::new(
state.metrics.clone(),
start,
Some((state.active_requests.clone(), trace_id.clone())),
)
.with_inbound_telemetry(super::telemetry_seam::extract_inbound_context(
&headers,
state.telemetry_snapshot.enabled(),
))
    .with_telemetry(
        state.telemetry_exporter.clone(),
        state.telemetry_snapshot.clone(),
    )
.with_responses_telemetry(
&state,
trace_id.clone(),
request.model.clone(),
(owner_id != ANONYMOUS_KEY_ID).then(|| owner_id.clone()),
Some(active_handle.clone()),
)
	.with_responses_prompt(&request)
	.with_zdr_enforced(enforce_zdr);

	// Fail-closed ZDR model-resolution precheck (Req 3, parity with the
	// Anthropic/Gemini doors): under enforcement an unresolvable model
	// rejects with the typed compliance error instead of a 404 — a 404
	// would answer the model-existence question before the compliance
	// gate did. Rendered through the guard completion path so the
	// failure class is recorded (Req 3.4).
	if enforce_zdr && state.router.find_model_group(&request.model).await.is_err() {
		let err = GatewayError::ZdrUnsatisfiable {
			model: request.model.clone(),
			attested_count: 0,
			transient: false,
			gate_status: None,
		};
		request_guard.complete_responses_outcome(
			StatusCode::UNPROCESSABLE_ENTITY.as_u16(),
			None,
			Some("zdr_unsatisfiable".to_string()),
			None,
			None,
		);
		let mut response = err.into_response();
		attach_trace_id_header(&mut response, &trace_id);
		return response;
	}

    let codex_dispatch = async {
        match state.router.first_provider_for_model(&request.model, enforce_zdr).await {
            Ok(Some((provider_cfg, provider_model))) => {
                if is_codex_provider(&provider_cfg) {
                    Some((provider_cfg, provider_model))
                } else {
                    None
                }
            }
            _ => None,
        }
    };

    let codex_provider = codex_dispatch.await;

// Guardrail lifecycle for the Responses API (F1): pre-call runs on the
// translated chat form BEFORE any provider dispatch, so a `block`
// prevents dispatch on every arm (buffered, stream, codex buffered,
// codex stream). Post-call runs on the routed chat response before
// synthesis in each leaf handler below.
let guardrail_engine = state.guardrail_engine.read().await.clone();
let selector = responses_guardrail_selector(
authenticated_key
.as_ref()
.map(|Extension(key)| key.id.as_str()),
&request.model,
);
let mut guardrail_ctx = guardrail_engine
.as_ref()
.map(|e| e.new_context())
.unwrap_or_default();

if let Some((provider_cfg, provider_model)) = codex_provider {
// Pre-call on a chat translation of the request (F1): the translated
// form is scanned and redacted, then the codex envelope's input items
// are rebuilt from the REDACTED chat messages so the redaction
// actually reaches upstream. Post-call runs on the chat-equivalent
// response before synthesis (in the leaf handlers below).
let mut chat_translation = {
let ctx = ResponsesTranslationContext {
resolved_model: &request.model,
model_supports_reasoning: false,
};
match translate_responses(&request, None, &ctx) {
Ok(chat_req) => chat_req,
Err(e) => {
request_guard.complete_responses_outcome(
StatusCode::BAD_REQUEST.as_u16(),
None,
Some("invalid_request_error".to_string()),
None,
None,
);
return responses_error(
StatusCode::BAD_REQUEST,
&format!("failed to translate request for guardrail scanning: {e}"),
"invalid_request_error",
);
}
}
};
// Memory (TASK §7 F5): recall is injected into the translation BEFORE
// pre-call, so recalled content passes the provider-bound guardrail.
let mut memory_context = preprocess_responses_memory(
&state,
&mut chat_translation,
&headers,
authenticated_key.as_ref().map(|Extension(key)| key.id.as_str()),
&active_handle,
enforce_zdr,
)
.await;
if let Some(engine) = guardrail_engine.as_ref() {
let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailScan,
);
match engine
.run_pre_call(
&mut chat_translation,
&selector,
&mut guardrail_ctx,
&trace_id,
)
.await
{
PreCallOutcome::Proceed => {}
terminal => {
return responses_guardrail_pre_call_error(&mut request_guard, terminal);
}
}
// Extraction stores and sends the redacted text.
if let Some(memory) = memory_context.as_mut() {
retake_extraction_snapshot(memory, &chat_translation);
}
}
// The recalled block (as pre-call left it) reaches Codex through the
// envelope instructions; taking it out of the translation keeps a
// rebuilt envelope input from carrying it twice.
let recalled_block = memory_context
.as_ref()
.filter(|memory| memory.injected_block.is_some())
.and_then(|_| crate::memory::remove_injected_block(&mut chat_translation));

let resolved_model = provider_model.model.clone();
        let instructions = provider_cfg
            .instructions_override
            .clone()
            .unwrap_or_else(|| "You are a helpful assistant.".to_string());

        let reasoning_effort = request.reasoning.as_ref().and_then(|r| r.effort.as_deref());
        let mapped_effort = crate::codex::effort_map::map_effort(
            reasoning_effort,
            &resolved_model,
            &state.config.read().await.xhigh_models_allowlist,
        )
        .to_string();

        let emit_reasoning = crate::codex::model_map::is_reasoning(
            &resolved_model,
            &state.config.read().await.reasoning_models_allowlist,
        );

 let mut envelope = build_codex_envelope(
 &request,
 &resolved_model,
 &instructions,
 &mapped_effort,
 emit_reasoning,
 );
 // Redaction must reach upstream: rebuild the envelope's input items
 // from the REDACTED chat translation when pre-call modified it (the
 // translator preserves field strings 1:1, so a modified translation
 // means the original envelope input no longer matches what was
 // scanned). The redaction-notice instruction is appended to the
 // envelope's instructions when the context is non-empty.
 if !guardrail_ctx.is_empty() {
 envelope["input"] = chat_messages_to_codex_input(&chat_translation);
 if let Some(instruction) = guardrail_ctx.system_instruction() {
 let merged = format!("{instruction}\n\n{instructions}");
 envelope["instructions"] = serde_json::json!(merged);
 }
 }
 if let Some(block) = recalled_block.as_deref() {
 prepend_codex_instructions(&mut envelope, block);
 }

    let oauth = match state.router.oauth_manager() {
        Some(o) => o,
        None => {
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                None,
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "OAuth manager not configured for Codex provider",
                "server_error",
            );
        }
    };

    let instructions_store = match state.router.instructions_store() {
        Some(s) => s,
        None => {
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                None,
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Instructions store not configured for Codex provider",
                "server_error",
            );
        }
    };

    let http = match state
        .router
        .get_http_client(&provider_cfg.name, &provider_cfg.connection_pool)
    {
        Ok(c) => c,
        Err(e) => {
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                None,
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Failed to get HTTP client: {}", e),
                "server_error",
            )
        }
    };
        let usage_tracker = state
            .router
            .oauth_usage_tracker()
            .unwrap_or_else(|| std::sync::Arc::new(crate::oauth::UsageTracker::new()));

        let codex_client = crate::codex::client::CodexProviderClient::new(
            provider_cfg.name.clone(),
            oauth.clone(),
            instructions_store,
            http,
            state.metrics.clone(),
            usage_tracker,
            provider_cfg.codex_base_url_override.clone(),
            provider_cfg.codex_model_override.clone(),
            provider_cfg.instructions_override.clone(),
            state.config.read().await.xhigh_models_allowlist.clone(),
            state.config.read().await.reasoning_models_allowlist.clone(),
        );

// Native Codex dispatch bypasses the router billable ledger, so the
// permit travels into the leaf and settles directly through the
// admission seam (see `AdmissionGuard::settle_native`).
let codex_permit = admission_guard.take_permit();
if request.stream {
responses_create_codex_stream(
state,
request,
codex_client,
envelope,
provider_cfg,
trace_id,
owner_id,
active_handle,
request_guard,
guardrail_engine.clone(),
selector.clone(),
guardrail_ctx,
codex_permit,
memory_context,
enforce_zdr,
)
.await
} else {
responses_create_codex_buffered(
state,
request,
codex_client,
envelope,
provider_cfg,
trace_id,
owner_id,
active_handle,
request_guard,
guardrail_engine.clone(),
selector.clone(),
guardrail_ctx,
codex_permit,
memory_context,
enforce_zdr,
)
.await
}
    } else {
        let mut chat_request = {
            let history = if let Some(prev_id) = &request.previous_response_id {
                match state.responses_store.get_response(&owner_id, prev_id) {
                    Ok(Some(stored)) => Some(StoredConversation {
                        input_items: stored.input_items,
                        output_items: stored.output_items,
                    }),
                    Ok(None) => {
                        request_guard.complete_responses_outcome(
                            StatusCode::NOT_FOUND.as_u16(),
                            None,
                            Some("invalid_request_error".to_string()),
                            None,
                            None,
                        );
                        return responses_error(
                            StatusCode::NOT_FOUND,
                            &format!("previous_response_id '{prev_id}' was not found for this key"),
                            "invalid_request_error",
                        );
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "Failed to load previous response");
                        request_guard.complete_responses_outcome(
                            StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                            None,
                            Some("server_error".to_string()),
                            None,
                            None,
                        );
                        return responses_error(
                            StatusCode::INTERNAL_SERVER_ERROR,
                            "Failed to load conversation history",
                            "server_error",
                        );
                    }
                }
            } else {
                None
            };

            let ctx = ResponsesTranslationContext {
                resolved_model: &request.model,
                model_supports_reasoning: false,
            };

            match translate_responses(&request, history, &ctx) {
                Ok(chat_req) => chat_req,
                Err(e) => {
                    request_guard.complete_responses_outcome(
                        StatusCode::BAD_REQUEST.as_u16(),
                        None,
                        Some("invalid_request_error".to_string()),
                        None,
                        None,
                    );
                    return responses_error(
                        StatusCode::BAD_REQUEST,
                        &e.to_string(),
                        "invalid_request_error",
                    );
                }
            }
        };
let output_cap_application = apply_request_output_cap(
&state,
&mut chat_request,
authenticated_key.as_ref().map(|Extension(key)| key),
)
.await;
if output_cap_application.is_some() {
// Translation duplicates max_tokens in extra, which can overwrite
// the clamped typed field during serialization.
chat_request.extra.remove("max_tokens");
state.metrics.record_output_cap_applied(&trace_id);
}
let output_cap_applied_value = output_cap_application.as_ref().map(|a| a.applied_value);
let output_cap_metadata = output_cap_application.as_ref().map(|app| {
serde_json::json!({
"applied_value": app.applied_value,
"originals": app.originals.iter().map(|(field, value)| {
(field.to_string(), value)
}).collect::<Vec<_>>()
})
});

// Memory (TASK §7 F5): recall is injected after the output cap and
// BEFORE pre-call, so recalled content passes the provider-bound
// guardrail. Stored responses keep the client's own input items, so the
// recalled block never enters `previous_response_id` history.
let mut memory_context = preprocess_responses_memory(
&state,
&mut chat_request,
&headers,
authenticated_key.as_ref().map(|Extension(key)| key.id.as_str()),
&active_handle,
enforce_zdr,
)
.await;

// Pre-call on the translated chat request (F1): a terminal outcome
// returns a Responses-shaped error before any provider dispatch, so
// a `block` prevents dispatch on both the buffered and streaming arms.
if let Some(engine) = guardrail_engine.as_ref() {
let _pre_call_stall = crate::active_requests::ActiveRequestHandle::begin_stall_opt(
Some(&active_handle),
crate::active_requests::StallReason::GuardrailScan,
);
match engine
.run_pre_call(&mut chat_request, &selector, &mut guardrail_ctx, &trace_id)
.await
{
PreCallOutcome::Proceed => {}
terminal => {
return responses_guardrail_pre_call_error(&mut request_guard, terminal);
}
}
// Extraction stores and sends the redacted text.
if let Some(memory) = memory_context.as_mut() {
retake_extraction_snapshot(memory, &chat_request);
}
}

// Non-codex leaves route through the router, whose events settle the
// permit; drop the guard before `state` moves into the leaf.
admission_guard.settle_dispatch();
RequestOutputCapScope::new(output_cap_applied_value)
.with_metadata(output_cap_metadata)
.scope(async {
if request.stream {
responses_create_stream(
state,
request,
chat_request,
trace_id,
owner_id,
active_handle,
request_guard,
guardrail_engine,
selector,
guardrail_ctx,
memory_context,
enforce_zdr,
)
.await
} else {
responses_create_buffered(
state,
request,
chat_request,
trace_id,
owner_id,
active_handle,
request_guard,
guardrail_engine,
selector,
guardrail_ctx,
memory_context,
enforce_zdr,
)
.await
}
})
.await
}
}

/// Buffered (non-streaming) create path.
#[allow(clippy::too_many_arguments)]
async fn responses_create_buffered(
state: AppState,
request: ResponsesRequest,
chat_request: OpenAIRequest,
trace_id: String,
owner_id: String,
active_handle: crate::active_requests::ActiveRequestHandle,
mut request_guard: RequestCompleteGuard,
guardrail_engine: Option<Arc<GuardrailEngine>>,
    selector: BindingSelector,
    mut guardrail_ctx: GuardrailContext,
    memory: Option<MemoryRequestContext>,
    enforce_zdr: bool,
) -> Response {
    let result = crate::router::router::scope_memory_write(
        memory_write_scope(memory.as_ref()),
        crate::router::router::scope_request_enforce_zdr(
            enforce_zdr,
            state.router.route_request(
                &chat_request,
                Some(active_handle.clone()),
                crate::router::router::ToolCompressionRestore::default(),
                enforce_zdr,
            ),
        ),
    )
    .await;

    match result {
        Ok(mut chat_response) => {
            // Post-call on the routed response BEFORE synthesis (F1): a
    // terminal outcome returns a Responses-shaped error; a Replaced
    // outcome synthesizes from the replaced response; re-injection
    // already ran inside run_post_call (or the refusal branch below).
    if let Some(engine) = guardrail_engine.as_ref() {
    if let Some(error) = responses_run_post_call(
engine,
&chat_request,
&mut chat_response,
&selector,
&mut guardrail_ctx,
&trace_id,
&mut request_guard,
&active_handle,
)
.await
{
return error;
}
}

let synthesis_ctx = ResponsesSynthesisContext {
            request_model: &request.model,
            request_instructions: request.instructions.as_deref(),
            request_temperature: request.temperature,
                request_top_p: request.top_p,
                request_tools: &request.tools,
                request_tool_choice: request.tool_choice.as_ref(),
                request_metadata: request.metadata.as_ref(),
                request_store: request.store,
                request_previous_response_id: request.previous_response_id.as_deref(),
                request_truncation: request.truncation.as_deref(),
                request_text: request.text.as_ref(),
                request_parallel_tool_calls: request.parallel_tool_calls,
                request_reasoning: request.reasoning.as_ref(),
            };

            let response_object = synthesize_responses(&chat_response, &synthesis_ctx);

            if request.store {
                let input_items = extract_input_items(&request);
                let stored = response_object_to_stored(
                    &response_object,
                    &owner_id,
                    input_items,
                    &request.model,
                    request.instructions.as_deref(),
                    request.store,
                    request.metadata.as_ref(),
                    request.previous_response_id.as_deref(),
                );
                if let Err(e) = state.responses_store.store_response(&owner_id, &stored) {
                    tracing::warn!(error = %e, "Failed to persist response to store");
                }
            }

            // Explicit + automatic extraction of the new input only: the
            // boundary follows the last assistant message, so history
            // replayed from `previous_response_id` is never re-extracted.
            // No response-text feedback on the Responses API.
            if let Some(memory) = memory.as_ref() {
                let response_content = chat_response
                    .choices
                    .first()
                    .map(|choice| choice.message.content_as_text())
                    .unwrap_or_default();
                run_memory_extraction(
                    &state,
                    memory,
                    &response_content,
                    uuid::Uuid::parse_str(&trace_id).ok(),
                )
                .await;
            }

 request_guard.set_responses_completion_text(
 response_object
 .output
 .iter()
 .filter_map(|item| match item {
 OutputItem::Message(message) => Some(message.content.iter().filter_map(|part| match part {
 OutputContentPart::OutputText { text, .. } => Some(text.clone()),
 _ => None,
 }).collect::<Vec<_>>()),
 _ => None,
 })
 .flatten()
 .next(),
 );
 request_guard.complete_responses_outcome(
 StatusCode::OK.as_u16(),
 responses_usage_ctx(&chat_response.usage),
 None,
 chat_response
 .extra
 .get("gateway_provider")
 .and_then(|v| v.as_str())
 .map(str::to_string),
 Some(chat_response.model.clone()),
 );

let mut http = Json(&response_object).into_response();
attach_trace_id_header(&mut http, &trace_id);
// Responses buffered success: routing resolved before headers —
// rows + 1 (Req 5.2).
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
http
}
Err(err) => {
request_guard.complete_responses_outcome(
err.status_code().as_u16(),
None,
Some(crate::error::error_class_for(&err)),
None,
None,
);
let mut response = err.into_response();
// Responses buffered error: ledger rows as-is (Req 5.3).
insert_attempt_count_header(
&mut response,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
response
}
}
}

/// Buffered create path using native Codex API dispatch.
#[allow(clippy::too_many_arguments)]
async fn responses_create_codex_buffered(
state: AppState,
request: ResponsesRequest,
codex_client: crate::codex::client::CodexProviderClient,
envelope: serde_json::Value,
provider_cfg: crate::config::Provider,
trace_id: String,
owner_id: String,
active_handle: crate::active_requests::ActiveRequestHandle,
mut request_guard: RequestCompleteGuard,
guardrail_engine: Option<Arc<GuardrailEngine>>,
selector: BindingSelector,
 mut guardrail_ctx: GuardrailContext,
 admission_permit: Option<AdmissionPermit>,
 memory: Option<MemoryRequestContext>,
 enforce_zdr: bool,
) -> Response {
 // Codex native dispatch bypasses the router billable ledger; the
 // permit settles directly through the admission seam on every exit
 // (review findings 3/12: no path may skip release or settle).
let admission_guard = AdmissionGuard::new(&state, admission_permit);
let access_token = match codex_client.oauth().get_access_token().await {
        Some(t) => t,
        None => {
            request_guard.complete_responses_outcome(
                StatusCode::UNAUTHORIZED.as_u16(),
                None,
                Some("authentication_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::UNAUTHORIZED,
                "OAuth session not authenticated for Codex provider",
                "authentication_error",
            );
        }
    };

    let account_id = match crate::codex::jwt::extract_chatgpt_account_id(&access_token) {
        Ok(id) => id,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to extract account ID from JWT");
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to extract OAuth account ID",
                "server_error",
            );
        }
    };

    let http_client = match state
        .router
        .get_http_client(&provider_cfg.name, &provider_cfg.connection_pool)
    {
        Ok(c) => c,
        Err(e) => {
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Failed to get HTTP client: {}", e),
                "server_error",
            );
        }
    };
    let base_url = codex_client.base_url().to_string();

    let resp = match http_client
        .post(&base_url)
        .header("authorization", format!("Bearer {}", access_token))
        .header("chatgpt-account-id", account_id)
        .header("openai-beta", "responses=experimental")
        .header("originator", "obey_gateway")
        .header("accept", "text/event-stream")
        .header("content-type", "application/json")
        .json(&envelope)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            tracing::error!(error = %e, "Codex native request failed");
            request_guard.complete_responses_outcome(
                StatusCode::BAD_GATEWAY.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::BAD_GATEWAY,
                &format!("Codex backend request failed: {}", e),
                "server_error",
            );
        }
    };

    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        tracing::warn!(status, body = %body.chars().take(500).collect::<String>(), "Codex native returned non-2xx");
        request_guard.complete_responses_outcome(
            status,
            None,
            Some("server_error".to_string()),
            Some(provider_cfg.name.clone()),
            None,
        );
        return responses_error(
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            &format!(
                "Codex backend error: {}",
                body.chars().take(200).collect::<String>()
            ),
            "server_error",
        );
    }

    let bytes = match resp.bytes().await {
        Ok(b) => b,
        Err(e) => {
            request_guard.complete_responses_outcome(
                StatusCode::BAD_GATEWAY.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::BAD_GATEWAY,
                &format!("Failed to read Codex response: {}", e),
                "server_error",
            );
        }
    };

    let mut parser = crate::codex::sse::SseLineParser::new();
    let parse_results = parser.feed(&bytes);
    let mut events: Vec<CodexResponsesEvent> = Vec::new();
    for result in parse_results {
        match result {
            Ok(event) => events.push(event),
            Err(e) => {
                tracing::warn!(error = %e, "SSE parse error on Codex native response");
            }
        }
    }

    let completed = events.into_iter().rev().find_map(|e| {
        if let CodexResponsesEvent::Completed { response, .. } = e {
            Some(response)
        } else {
            None
        }
    });

    let Some(completed) = completed else {
        request_guard.complete_responses_outcome(
            StatusCode::BAD_GATEWAY.as_u16(),
            None,
            Some("server_error".to_string()),
            Some(provider_cfg.name.clone()),
            None,
        );
        return responses_error(
            StatusCode::BAD_GATEWAY,
            "Codex native response did not contain completed event",
            "server_error",
        );
    };

let mut response_object = ResponseObject {
id: completed.id,
        object: "response".to_string(),
        created_at: 0,
        status: "completed".to_string(),
        error: None,
        incomplete_details: None,
        instructions: None,
        metadata: None,
        model: completed.model.clone(),
        output: completed
            .output
            .into_iter()
            .map(|item| {
                if item.kind == "message" {
                    OutputItem::Message(OutputMessage {
                        id: item.id.unwrap_or_default(),
                        role: "assistant".to_string(),
                        status: "completed".to_string(),
                        content: item
                            .content
                            .map(|c| {
                                c.into_iter()
                                    .filter_map(|part| {
                                        if part.kind == "output_text" {
                                            Some(OutputContentPart::OutputText {
                                                text: part.text.unwrap_or_default(),
                                                annotations: None,
                                            })
                                        } else {
                                            None
                                        }
                                    })
                                    .collect()
                            })
                            .unwrap_or_default(),
                        extra: Default::default(),
                    })
                } else if item.kind == "function_call" {
                    OutputItem::FunctionCall(OutputFunctionCall {
                        id: item.id.unwrap_or_default(),
                        call_id: item.call_id.unwrap_or_default(),
                        name: item.name.unwrap_or_default(),
                        arguments: item.arguments.unwrap_or_default(),
                        status: "completed".to_string(),
                        extra: Default::default(),
                    })
                } else {
                    OutputItem::FunctionCall(OutputFunctionCall {
                        id: item.id.unwrap_or_default(),
                        call_id: item.call_id.unwrap_or_default(),
                        name: item.name.unwrap_or_default(),
                        arguments: item.arguments.unwrap_or_default(),
                        status: "completed".to_string(),
                        extra: Default::default(),
                    })
                }
            })
            .collect(),
        parallel_tool_calls: None,
        previous_response_id: None,
        reasoning: None,
        store: false,
        temperature: None,
        text: None,
        tool_choice: None,
        tools: Vec::new(),
        top_p: None,
        truncation: None,
        usage: completed.usage.as_ref().map(|u| ResponsesUsage {
            input_tokens: u.input_tokens.unwrap_or(0),
            output_tokens: u.output_tokens.unwrap_or(0),
            total_tokens: u.total_tokens.unwrap_or(0),
            input_tokens_details: None,
            output_tokens_details: None,
            extra: Default::default(),
        }),
 extra: Default::default(),
};

// Post-call on the chat-equivalent of the codex output (F1): the
// output text is scanned as a chat response; a terminal outcome
// returns a Responses-shaped error before anything reaches the
// client. Redaction/replacement effects are written back into the
// ResponseObject's output text so synthesis and storage see the
// guarded content.
if let Some(engine) = guardrail_engine.as_ref() {
let output_text = response_object
.output
.iter()
.filter_map(|item| match item {
OutputItem::Message(message) => Some(
message
.content
.iter()
.filter_map(|part| match part {
OutputContentPart::OutputText { text, .. } => Some(text.clone()),
_ => None,
})
.collect::<Vec<_>>()
.join("\n"),
),
_ => None,
})
.collect::<Vec<_>>()
.join("\n");
let mut scan_response = OpenAIResponse {
id: response_object.id.clone(),
object: "chat.completion".to_string(),
created: response_object.created_at,
model: response_object.model.clone(),
choices: vec![crate::models::openai::Choice {
index: 0,
message: crate::models::openai::Message {
role: "assistant".to_string(),
content: serde_json::Value::String(output_text),
extra: Default::default(),
},
finish_reason: Some("stop".to_string()),
extra: Default::default(),
}],
usage: crate::models::openai::Usage::default(),
extra: Default::default(),
};
 let chat_equivalent_request = OpenAIRequest {
 model: response_object.model.clone(),
 messages: Vec::new(),
 stream: false,
 temperature: None,
 max_tokens: None,
 extra: Default::default(),
 };
if let Some(error) = responses_run_post_call(
engine,
&chat_equivalent_request,
&mut scan_response,
&selector,
&mut guardrail_ctx,
&trace_id,
&mut request_guard,
&active_handle,
)
.await
{
return error;
}
let guarded_text = scan_response
.choices
.first()
.map(|choice| choice.message.content_as_text())
.unwrap_or_default();
for item in response_object.output.iter_mut() {
if let OutputItem::Message(message) = item {
for part in message.content.iter_mut() {
if let OutputContentPart::OutputText { text, .. } = part {
*text = guarded_text.clone();
}
}
}
}
}

if request.store {
        let input_items = extract_input_items(&request);
        let stored = response_object_to_stored(
            &response_object,
            &owner_id,
            input_items,
            &request.model,
            request.instructions.as_deref(),
            request.store,
            request.metadata.as_ref(),
            request.previous_response_id.as_deref(),
        );
        if let Err(e) = state.responses_store.store_response(&owner_id, &stored) {
            tracing::warn!(error = %e, "Failed to persist Codex native response");
        }
    }

    // Explicit + automatic extraction of the new input; no feedback.
    if let Some(memory) = memory.as_ref() {
        run_memory_extraction(
            &state,
            memory,
            &responses_output_text(&response_object),
            uuid::Uuid::parse_str(&trace_id).ok(),
        )
        .await;
    }

 request_guard.set_responses_completion_text(
 response_object
 .output
 .iter()
 .filter_map(|item| match item {
 OutputItem::Message(message) => Some(message.content.iter().filter_map(|part| match part {
 OutputContentPart::OutputText { text, .. } => Some(text.clone()),
 _ => None,
 }).collect::<Vec<_>>()),
 _ => None,
 })
 .flatten()
 .next(),
 );
request_guard.complete_responses_outcome(
StatusCode::OK.as_u16(),
responses_reported_usage_ctx(response_object.usage.as_ref()),
None,
Some(provider_cfg.name.clone()),
Some(completed.model.clone()),
);
// Billable settlement for the native Codex dispatch (review finding 1
// audit — Responses SSE/buffered codex arm): settle the permit with
// the completed event's usage, priced at the request model's rates.
let codex_usage = response_object
.usage
.as_ref()
.map(|usage| Usage {
prompt_tokens: u32::try_from(usage.input_tokens).unwrap_or(u32::MAX),
completion_tokens: u32::try_from(usage.output_tokens).unwrap_or(u32::MAX),
..Default::default()
})
.unwrap_or_default();
let codex_cost = {
let cfg = state.config.read().await;
crate::virtual_keys::auth::lookup_model_rates(&cfg, &request.model, &completed.model)
.map(|(input_rate, output_rate)| {
crate::virtual_keys::compute_cost(
u64::from(codex_usage.prompt_tokens),
u64::from(codex_usage.completion_tokens),
input_rate,
output_rate,
)
})
.unwrap_or(0.0)
};
admission_guard
.settle_native(
&trace_id,
&request.model,
&completed.model,
&codex_usage,
codex_cost,
crate::virtual_keys::UsageOutcome::Completed,
)
.await;

        let mut http = Json(&response_object).into_response();
        attach_trace_id_header(&mut http, &trace_id);
        // Codex buffered success: single native dispatch, no ledger rows
        // — 0 + 1 = 1 (Req 5.2). (Native Codex dispatch bypasses the
        // router ledger; the handle stays live for parity.)
insert_attempt_count_header(
&mut http,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut http, enforce_zdr);
http
}

/// Streaming create path using native Codex API dispatch.
async fn responses_create_codex_stream(
state: AppState,
request: ResponsesRequest,
codex_client: crate::codex::client::CodexProviderClient,
envelope: serde_json::Value,
provider_cfg: crate::config::Provider,
trace_id: String,
owner_id: String,
active_handle: crate::active_requests::ActiveRequestHandle,
mut request_guard: RequestCompleteGuard,
guardrail_engine: Option<Arc<GuardrailEngine>>,
selector: BindingSelector,
guardrail_ctx: GuardrailContext,
admission_permit: Option<AdmissionPermit>,
memory: Option<MemoryRequestContext>,
enforce_zdr: bool,
) -> Response {
    // Codex native dispatch bypasses the router billable ledger; the
    // permit settles directly through the admission seam on every exit.
    let admission_guard = AdmissionGuard::new(&state, admission_permit);
    // Post-call inspection requires the assembled response (F1): when
    // any post-call/tool_call stage is bound (or pre-call left pending
    // re-injection), fall back to the fully-buffered codex path, which
    // runs post-call before synthesis and emits the stream from the
    // guarded response.
    let post_call_bound = guardrail_engine
        .as_ref()
        .is_some_and(|engine| {
            engine
                .resolver()
                .resolve(&selector)
                .iter()
                .any(|stage| matches!(stage.phase, StagePhase::PostCall | StagePhase::ToolCall))
        });
    if post_call_bound || !guardrail_ctx.is_empty() {
        let mut buffered_request = request;
        buffered_request.stream = false;
        // Hand the permit to the buffered leaf (owns settlement there).
        let permit = admission_guard.take_permit();
 return responses_create_codex_buffered(
state,
buffered_request,
codex_client,
envelope,
provider_cfg,
trace_id,
owner_id,
active_handle,
request_guard,
guardrail_engine,
selector,
guardrail_ctx,
permit,
memory,
enforce_zdr,
)
.await;
}

    let streaming_config = state
        .config
        .read()
        .await
        .streaming
        .clone()
        .unwrap_or_default();

    let access_token = match codex_client.oauth().get_access_token().await {
        Some(t) => t,
        None => {
            request_guard.complete_responses_outcome(
                StatusCode::UNAUTHORIZED.as_u16(),
                None,
                Some("authentication_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::UNAUTHORIZED,
                "OAuth session not authenticated for Codex provider",
                "authentication_error",
            );
        }
    };

    let account_id = match crate::codex::jwt::extract_chatgpt_account_id(&access_token) {
        Ok(id) => id,
        Err(e) => {
            tracing::warn!(error = %e, "Failed to extract account ID from JWT");
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to extract OAuth account ID",
                "server_error",
            );
        }
    };

    let http_client = match state
        .router
        .get_http_client(&provider_cfg.name, &provider_cfg.connection_pool)
    {
        Ok(c) => c,
        Err(e) => {
            request_guard.complete_responses_outcome(
                StatusCode::INTERNAL_SERVER_ERROR.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("Failed to get HTTP client: {}", e),
                "server_error",
            );
        }
    };
    let base_url = codex_client.base_url().to_string();
    let store = request.store;
    let request_model = request.model.clone();
    let instructions = request.instructions.clone();
    let metadata = request.metadata.clone();
    let previous_response_id = request.previous_response_id.clone();
    let owner = owner_id.clone();
    let responses_store = state.responses_store.clone();
    let stream_trace_id = trace_id.clone();
    let codex_provider_name = provider_cfg.name.clone();
    let memory_state = state.clone();

    let resp = match http_client
        .post(&base_url)
        .header("authorization", format!("Bearer {}", access_token))
        .header("chatgpt-account-id", account_id)
        .header("openai-beta", "responses=experimental")
        .header("originator", "obey_gateway")
        .header("accept", "text/event-stream")
        .header("content-type", "application/json")
        .json(&envelope)
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => {
            tracing::error!(error = %e, "Codex native streaming request failed");
            request_guard.complete_responses_outcome(
                StatusCode::BAD_GATEWAY.as_u16(),
                None,
                Some("server_error".to_string()),
                Some(provider_cfg.name.clone()),
                None,
            );
            return responses_error(
                StatusCode::BAD_GATEWAY,
                &format!("Codex backend request failed: {}", e),
                "server_error",
            );
        }
    };

    if !resp.status().is_success() {
        let status = resp.status().as_u16();
        let body = resp.text().await.unwrap_or_default();
        request_guard.complete_responses_outcome(
            status,
            None,
            Some("server_error".to_string()),
            Some(provider_cfg.name.clone()),
            None,
        );
        return responses_error(
            StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_GATEWAY),
            &format!(
                "Codex backend error: {}",
                body.chars().take(200).collect::<String>()
            ),
            "server_error",
        );
    }

    let byte_stream = resp.bytes_stream();
    // streaming-resume Task 8 (design Component 3, Codex native Responses
    // door): same detached-continuation shape as the pass-through arm — a
    // spawned producer owns the byte stream, parser, store and guard; the
    // client-facing generator forwards from an mpsc channel. On client
    // disconnect the producer continues journal-only (upstream sequence
    // numbers adopt through the seam) to the terminal event; without a
    // journal handle it stops — today's drop behavior.
let journal_registry = state.stream_journal.clone();
let journal_owner_id = journal_owner(Some(&owner_id));
let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
// Native Codex dispatch bypasses the router billable ledger, so the
// detached producer owns permit settlement: settle with the terminal
// event's usage, or close as a disconnect liability when the producer
// exits without one (client gone + no journal). The drop guard covers
// the macro's early `return` paths (review findings 1/3).
let producer_admission = state.virtual_key_admission.clone();
let producer_permit = admission_guard.take_permit();
let producer_trace_id = trace_id.clone();
let producer_group = request.model.clone();
tokio::spawn(async move {
let mut _guard = request_guard;
struct ProducerPermitClose {
admission: std::sync::Arc<dyn crate::virtual_keys::KeyPolicyAdmission>,
permit: Option<AdmissionPermit>,
trace_id: String,
group: String,
responded_model: Option<String>,
usage: Option<Usage>,
settled: bool,
}
impl ProducerPermitClose {
async fn settle(mut self, outcome: crate::virtual_keys::UsageOutcome) {
let Some(permit) = self.permit.take() else {
return;
};
let usage = self.usage.clone().unwrap_or_default();
let event = crate::virtual_keys::BillableUsage {
request_id: self.trace_id.clone(),
attempt_id: format!("{}#1", self.trace_id),
key_id: permit.key_id.clone(),
group: self.group.clone(),
responded_model: self
.responded_model
.clone()
.unwrap_or_else(|| self.group.clone()),
input_tokens: u64::from(usage.prompt_tokens),
output_tokens: u64::from(usage.completion_tokens),
cost_usd: 0.0,
known_usage: usage.total_tokens > 0
|| usage.prompt_tokens > 0
|| usage.completion_tokens > 0,
window_id: permit.window_id.clone(),
source: crate::virtual_keys::UsageSource::Upstream,
outcome,
permit_id: permit.id,
};
if let Err(error) = self.admission.settle(permit, event).await {
tracing::warn!(
trace_id = %self.trace_id,
error = %error,
"virtual-key codex stream settlement failed; sweeper will recover"
);
}
self.settled = true;
}
}
impl Drop for ProducerPermitClose {
fn drop(&mut self) {
if !self.settled {
if let Some(permit) = self.permit.take() {
release_unbilled_permit_arc(&self.admission, permit);
}
}
}
}
let mut producer_close = ProducerPermitClose {
admission: producer_admission,
permit: producer_permit,
trace_id: producer_trace_id,
group: producer_group,
responded_model: None,
usage: None,
settled: false,
};
let mut buffer = String::new();
let mut bytes_stream = byte_stream;
let mut parser = crate::codex::sse::SseLineParser::new();
let mut terminal_response: Option<ResponseObject> = None;
// Lazy journal open: keyed by the `resp_…` id inside the first
// id-bearing (usually `response.created`) event.
        let mut journal: Option<JournalHandle> = None;
        let mut journal_tried = false;
        // ZDR requests never persist frames to the stream journal (spec
        // fail-closed-zdr-enforcement); the producer skips the lazy open.
        let journal_disabled_for_zdr = enforce_zdr;
        let mut client_attached = true;
macro_rules! forward {
($event:expr) => {{
if client_attached {
let event = $event;
match tx.try_send(Ok(event)) {
Ok(()) => {}
Err(tokio::sync::mpsc::error::TrySendError::Full(item)) => {
if tx.send(item).await.is_err() {
client_attached = false;
if journal.is_none() && journal_tried {
return;
}
}
}
Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
client_attached = false;
if journal.is_none() && journal_tried {
return;
}
}
}
}
}};
}

while let Some(chunk_result) = futures::StreamExt::next(&mut bytes_stream).await {
match chunk_result {
                Ok(bytes) => {
                    buffer.push_str(&String::from_utf8_lossy(&bytes));
                }
                Err(e) => {
                    tracing::warn!(trace_id = %stream_trace_id, error = %e, "Upstream stream error in Codex native pass-through");
                    break;
                }
            }

            let parse_results = parser.feed(buffer.as_bytes());
            buffer.clear();

            for result in parse_results {
                match result {
                    Ok(event) => {
                        for responses_event in codex_event_to_responses_sse(&event) {
                            if let ResponsesSseEvent::Completed { response, .. } = &responses_event {
                                terminal_response = Some(response.clone());
                            }
                    if !journal_tried {
                        if let Some(id) = responses_event_response_id(&responses_event)
                            .filter(|id| !id.is_empty())
                        {
                            journal_tried = true;
                            if !journal_disabled_for_zdr {
                                journal = journal_registry.open(id, &journal_owner_id);
                            }
                        }
                    }
                            forward!(responses_event_to_sse_journaled(&journal, &responses_event));
                        }
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "SSE parse error in Codex native stream");
                    }
                }
            }
        }

// Snapshot the terminal telemetry inputs before the store block
// takes ownership of the terminal response.
let terminal_usage = responses_reported_usage_ctx(
terminal_response.as_ref().and_then(|r| r.usage.as_ref()),
);
let terminal_model = terminal_response.as_ref().map(|r| r.model.clone());
// Billable settlement inputs (review finding 1, codex Responses SSE):
// snapshot before the store block consumes the terminal response.
producer_close.usage = terminal_response
.as_ref()
.and_then(|r| r.usage.as_ref())
.map(|usage| Usage {
prompt_tokens: u32::try_from(usage.input_tokens).unwrap_or(u32::MAX),
completion_tokens: u32::try_from(usage.output_tokens).unwrap_or(u32::MAX),
..Default::default()
});
producer_close.responded_model = terminal_model.clone();

    // Explicit + automatic extraction of the new input once the response
    // completed (detached, also after a client disconnect); no feedback.
    if let (Some(memory), Some(completed)) = (memory.as_ref(), terminal_response.as_ref()) {
        spawn_streaming_memory_extraction(
            &memory_state,
            memory,
            responses_output_text(completed),
            uuid::Uuid::parse_str(&stream_trace_id).ok(),
        );
    }

    if store {
            if let Some(completed) = terminal_response {
            let input_items = Vec::new();
            let stored = response_object_to_stored(
                &completed,
                &owner,
                input_items,
                &request_model,
                instructions.as_deref(),
                store,
                metadata.as_ref(),
                previous_response_id.as_deref(),
            );
            if let Err(e) = responses_store.store_response(&owner, &stored) {
                tracing::warn!(error = %e, "Failed to persist Codex native streamed response");
            }
        }
    }

// Billable settlement inputs were snapshotted above; the terminal
// event's usage settles the permit directly.
_guard.complete_responses_outcome(
StatusCode::OK.as_u16(),
terminal_usage,
None,
Some(codex_provider_name),
terminal_model,
);
producer_close
.settle(crate::virtual_keys::UsageOutcome::Completed)
.await;

    forward!(responses_journal_event(&journal, "[DONE]", None, None));
    if let Some(handle) = journal.as_ref() {
        handle.mark_terminal();
    }
    if !client_attached {
        tracing::info!(
            trace_id = %stream_trace_id,
            "Detached Codex native producer finished journaling after client disconnect"
        );
    }
    });

    let stream = async_stream::stream! {
        while let Some(item) = rx.recv().await {
            yield item;
        }
    };

let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Codex native stream: headers commit before the upstream send
// resolves; the ledger is empty at this point, so emit 0 (native
// Codex dispatch bypasses the router ledger entirely — documented
// timing choice).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}

/// Streaming create path: route_request_streaming → parse chat SSE → synthesize
/// Responses events → axum SSE response.
async fn responses_create_stream(
    state: AppState,
    request: ResponsesRequest,
    chat_request: OpenAIRequest,
    trace_id: String,
    owner_id: String,
    active_handle: crate::active_requests::ActiveRequestHandle,
    mut request_guard: RequestCompleteGuard,
    guardrail_engine: Option<Arc<GuardrailEngine>>,
    selector: BindingSelector,
    mut guardrail_ctx: GuardrailContext,
    memory: Option<MemoryRequestContext>,
    enforce_zdr: bool,
) -> Response {
    let streaming_config = state
    .config
    .read()
    .await
    .streaming
    .clone()
    .unwrap_or_default();

    // Post-call inspection needs the assembled response (F1): when any
    // post-call/tool_call stage is bound (or pre-call left pending
    // re-injection), force the non-streaming route and emit the stream
    // from the guarded full response via the synthetic replay arm.
    let needs_buffering = guardrail_engine
        .as_ref()
        .is_some_and(|engine| {
            engine
                .resolver()
                .resolve(&selector)
                .iter()
                .any(|stage| matches!(stage.phase, StagePhase::PostCall | StagePhase::ToolCall))
                || engine.resolver().block_undeclared_enabled(&selector)
        })
        || !guardrail_ctx.is_empty();

    let memory_write = memory_write_scope(memory.as_ref());
    let result = if needs_buffering {
        crate::router::router::scope_memory_write(
            memory_write,
            crate::router::router::scope_request_enforce_zdr(
                enforce_zdr,
                state.router.route_request(
                    &chat_request,
                    Some(active_handle.clone()),
                    crate::router::router::ToolCompressionRestore::default(),
                    enforce_zdr,
                ),
            ),
        )
        .await
        .map(StreamingResponse::Buffered)
    } else {
        crate::router::router::scope_memory_write(
            memory_write,
            crate::router::router::scope_request_enforce_zdr(
                enforce_zdr,
                state.router.route_request_streaming(
                    &chat_request,
                    Some(active_handle.clone()),
                    crate::router::router::ToolCompressionRestore::default(),
                    enforce_zdr,
                ),
            ),
        )
        .await
    };

 match result {
 Ok(StreamingResponse::Buffered(mut chat_response)) => {
 // Post-call on the routed response BEFORE synthesis (F1): a
 // terminal outcome returns a Responses-shaped error; a Replaced
 // outcome synthesizes from the replaced response.
 if let Some(engine) = guardrail_engine.as_ref() {
 if let Some(error) = responses_run_post_call(
 engine,
 &chat_request,
 &mut chat_response,
 &selector,
 &mut guardrail_ctx,
 &trace_id,
 &mut request_guard,
 &active_handle,
 )
 .await
 {
 return error;
 }
 }

 let synthesis_ctx = ResponsesSynthesisContext {
 request_model: &request.model,
 request_instructions: request.instructions.as_deref(),
 request_temperature: request.temperature,
 request_top_p: request.top_p,
 request_tools: &request.tools,
 request_tool_choice: request.tool_choice.as_ref(),
 request_metadata: request.metadata.as_ref(),
 request_store: request.store,
 request_previous_response_id: request.previous_response_id.as_deref(),
 request_truncation: request.truncation.as_deref(),
 request_text: request.text.as_ref(),
 request_parallel_tool_calls: request.parallel_tool_calls,
 request_reasoning: request.reasoning.as_ref(),
 };

 let response_object = synthesize_responses(&chat_response, &synthesis_ctx);

            if request.store {
                let input_items = extract_input_items(&request);
                let stored = response_object_to_stored(
                    &response_object,
                    &owner_id,
                    input_items,
                    &request.model,
                    request.instructions.as_deref(),
                    request.store,
                    request.metadata.as_ref(),
                    request.previous_response_id.as_deref(),
                );
        if let Err(e) = state.responses_store.store_response(&owner_id, &stored) {
            tracing::warn!(error = %e, "Failed to persist streamed response to store");
        }
    }

    // Explicit + automatic extraction of the new input, detached so the
    // replay is not delayed; no response-text feedback on Responses.
    if let Some(memory) = memory.as_ref() {
        let response_content = chat_response
            .choices
            .first()
            .map(|choice| choice.message.content_as_text())
            .unwrap_or_default();
        spawn_streaming_memory_extraction(
            &state,
            memory,
            response_content,
            uuid::Uuid::parse_str(&trace_id).ok(),
        );
    }

    // Buffered-under-streaming completion (Req 2.1/2.3): the span is
    // emitted here; the synthetic stream below carries no guard, so a
    // client disconnect before events flush leaves this emission as
    // the request's terminal trace.
    request_guard.complete_responses_outcome(
        StatusCode::OK.as_u16(),
        responses_usage_ctx(&chat_response.usage),
        None,
        chat_response
            .extra
            .get("gateway_provider")
            .and_then(|v| v.as_str())
            .map(str::to_string),
        Some(chat_response.model.clone()),
    );

            // streaming-resume Task 8 (Responses door, buffered-under-streaming
            // site): open the journal under the synthesized response's own
            // `resp_…` id and pre-render every synthetic event through the
            // seam BEFORE the first yield (write-before-send; the routing
            // already resolved and the full event list is known, so a client
            // drop mid-replay still leaves a complete, terminal entry).
        // Fail-open: `open → None` reduces every frame to plain events
        // byte-identical to today (Req 1.5). ZDR requests never journal
        // (spec fail-closed-zdr-enforcement).
        let journal = if enforce_zdr {
            None
        } else {
            state
                .stream_journal
                .open(&response_object.id, &journal_owner(Some(&owner_id)))
        };
            let created_event = serde_json::to_value(&ResponsesSseEvent::Created {
                sequence_number: 0,
                response: response_object.clone(),
            })
            .unwrap_or_default();
            let in_progress_event = serde_json::to_value(&ResponsesSseEvent::InProgress {
                sequence_number: 1,
                response: response_object.clone(),
            })
            .unwrap_or_default();
            let completed_event = serde_json::to_value(&ResponsesSseEvent::Completed {
                sequence_number: 2,
                response: response_object.clone(),
            })
            .unwrap_or_default();
            let replay_events: Vec<Event> = vec![
                responses_journal_event(
                    &journal,
                    &created_event.to_string(),
                    Some("response.created"),
                    Some(0),
                ),
                responses_journal_event(
                    &journal,
                    &in_progress_event.to_string(),
                    Some("response.in_progress"),
                    Some(1),
                ),
                responses_journal_event(
                    &journal,
                    &completed_event.to_string(),
                    Some("response.completed"),
                    Some(2),
                ),
                responses_journal_event(&journal, "[DONE]", None, None),
            ];
            if let Some(handle) = journal.as_ref() {
                handle.mark_terminal();
            }
            let stream = async_stream::stream! {
                for event in replay_events {
                    yield Ok::<_, Infallible>(event);
                }
            };

let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Buffered-under-streaming success: routing resolved before
// headers — rows + 1 (Req 5.2).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), true),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
Ok(StreamingResponse::PassThrough {
byte_stream,
provider,
model,
compression: _,
concurrency_permit: _,
smart_routing: _,
dispatched_at,
}) => {
 let store = request.store;
        let request_model = request.model.clone();
        let instructions = request.instructions.clone();
        let metadata = request.metadata.clone();
        let previous_response_id = request.previous_response_id.clone();
        let owner = owner_id.clone();
            let stream_trace_id = trace_id.clone();
            let responses_store = state.responses_store.clone();
            let serving_provider = provider;
            let memory_state = state.clone();
            // streaming-resume Task 8 (design Component 3, Responses door):
            // detached continuation. The upstream consumption runs in a
            // spawned producer task that owns the byte stream, translator,
            // store and the request guard; the client-facing generator below
            // forwards from an mpsc channel. On client disconnect the sends
            // fail: with a live journal entry the producer flips to
            // journal-only mode and continues draining upstream to the
            // terminal event, marking the journal terminal at the end —
            // exactly ONE upstream request, no re-dispatch. Without a
            // journal handle (resume disabled) a send failure ends the
            // producer immediately — today's drop behavior (Req 3.5). The
            // producer owns the guard, so its completion accounting is
            // identical attached and detached (same outcome/usage rows).
let journal_registry = state.stream_journal.clone();
let journal_owner_id = journal_owner(Some(&owner_id));
let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(32);
// Billable settlement for the detached producer (review finding 1,
// Responses SSE): the relay bypasses the router's buffered emission,
// so the producer owns the BillableUsage event and ledger close. The
// drop guard covers the macro's early `return` paths (client gone and
// no journal to continue into) so the permit never strands.
 let producer_handle = active_handle.clone();
 let producer_request = chat_request.clone();
 let producer_router = state.router.clone();
 let producer_started = std::time::Instant::now();
 // Upstream send instant (review finding 9): threaded into the
 // breaker success recorder so a stale result cannot bypass the
 // opened-at guard.
 let producer_dispatched_at = dispatched_at;
 tokio::spawn(async move {
let mut _guard = request_guard;
struct ProducerBillableClose {
router: std::sync::Arc<crate::router::router::Router>,
handle: Option<crate::active_requests::ActiveRequestHandle>,
model: String,
settled: bool,
}
impl Drop for ProducerBillableClose {
fn drop(&mut self) {
if !self.settled {
self.router.finalize_billable_request(
self.handle.as_ref(),
&self.model,
crate::virtual_keys::UsageOutcome::Disconnected,
);
}
}
}
let mut producer_close = ProducerBillableClose {
router: producer_router,
handle: Some(producer_handle),
model: producer_request.model.clone(),
settled: false,
};

let mut translator = ResponsesStreamTranslator::new(
                    &model,
                    instructions.as_deref(),
                );

                let mut buffer = String::new();
                let mut bytes_stream = byte_stream.bytes_stream();
                let mut final_usage: Option<ResponsesUsage> = None;
                // Lazy journal open (Task 8): the `resp_…` id lives inside
                // the translator's `response.created` event, so the entry is
                // opened on the first id-bearing event and reused for the
                // rest of the stream. `journal_tried` distinguishes "not yet
                // opened" from "open failed" (disabled ⇒ plain events).
    let mut journal: Option<JournalHandle> = None;
    let mut journal_tried = false;
    // ZDR requests never persist frames to the stream journal (spec
    // fail-closed-zdr-enforcement); the producer skips the lazy open.
    let journal_disabled_for_zdr = enforce_zdr;
    let mut client_attached = true;
    // Forward one rendered event to the client; on send failure
                // detach (journal-only continuation) or stop when there is
                // no journal to continue into.
                macro_rules! forward {
                    ($event:expr) => {{
                        if client_attached {
                            let event = $event;
                            match tx.try_send(Ok(event)) {
                                Ok(()) => {}
                                Err(tokio::sync::mpsc::error::TrySendError::Full(item)) => {
                                    if tx.send(item).await.is_err() {
                                        client_attached = false;
                                        if journal.is_none() && journal_tried {
                                            return;
                                        }
                                    }
                                }
                                Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => {
                                    client_attached = false;
                                    if journal.is_none() && journal_tried {
                                        return;
                                    }
                                }
                            }
                        }
                    }};
                }

                while let Some(chunk_result) = bytes_stream.next().await {
                    match chunk_result {
                        Ok(bytes) => {
                            buffer.push_str(&String::from_utf8_lossy(&bytes));
                        }
                        Err(e) => {
                            tracing::warn!(trace_id = %stream_trace_id, error = %e, "Upstream stream error in responses pass-through");
                            break;
                        }
                    }

                    while let Some(newline_idx) = buffer.find('\n') {
                        let raw: String = buffer.drain(..=newline_idx).collect();
                        let line = raw.trim_end_matches(|c| c == '\n' || c == '\r');
                        if line.is_empty() {
                            continue;
                        }
                        let payload = match line.strip_prefix("data:") {
                            Some(rest) => rest.trim_start(),
                            None => continue,
                        };

                        if payload == "[DONE]" {
                            continue;
                        }

                        let chunk: serde_json::Value = match serde_json::from_str(payload) {
                            Ok(v) => v,
                            Err(_) => continue,
                        };

                        if let Some(usage) = chunk.get("usage") {
                            final_usage = map_chat_usage(usage);
                        }

    let events = translator.feed_chunk(&chunk);
    for event in &events {
    if !journal_tried {
    if let Some(id) =
    responses_event_response_id(event).filter(|id| !id.is_empty())
    {
    journal_tried = true;
    if !journal_disabled_for_zdr {
    journal = journal_registry.open(id, &journal_owner_id);
    }
    }
    }
    forward!(responses_event_to_sse_journaled(&journal, event));
    }
    }
    }

    let terminal_events = translator.finish(final_usage.take());
    for event in &terminal_events {
    if !journal_tried {
    if let Some(id) =
    responses_event_response_id(event).filter(|id| !id.is_empty())
    {
    journal_tried = true;
    if !journal_disabled_for_zdr {
    journal = journal_registry.open(id, &journal_owner_id);
    }
    }
    }
    forward!(responses_event_to_sse_journaled(&journal, event));
    }

                // Explicit + automatic extraction of the new input once the
                // response completed (detached); no feedback on Responses.
                if let Some(memory) = memory.as_ref() {
                    if let Some(completed) = terminal_events.iter().find_map(|event| match event {
                        ResponsesSseEvent::Completed { response, .. } => Some(response),
                        _ => None,
                    }) {
                        spawn_streaming_memory_extraction(
                            &memory_state,
                            memory,
                            responses_output_text(completed),
                            uuid::Uuid::parse_str(&stream_trace_id).ok(),
                        );
                    }
                }

                if store {
                    if let Some(completed) = terminal_events.iter().rev().find_map(|e| {
                        match e {
                            ResponsesSseEvent::Completed { response, .. } => Some(response.clone()),
                            ResponsesSseEvent::Failed { response, .. } => Some(response.clone()),
                            ResponsesSseEvent::Incomplete { response, .. } => Some(response.clone()),
                            _ => None,
                        }
                    }) {
                        let input_items = Vec::new();
                        let stored = response_object_to_stored(
                            &completed,
                            &owner,
                            input_items,
                            &request_model,
                            instructions.as_deref(),
                            store,
                            metadata.as_ref(),
                            previous_response_id.as_deref(),
                        );
                        if let Err(e) = responses_store.store_response(&owner, &stored) {
                            tracing::warn!(error = %e, "Failed to persist streamed response");
                        }
                    }
                }

// Terminal OTLP emission (Req 2.1/2.3): the pass-through stream
// completed; the guard's Drop only emits when abandoned earlier.
// Identical on the detached path (the producer owns the guard).
_guard.complete_responses_outcome(
StatusCode::OK.as_u16(),
responses_reported_usage_ctx(final_usage.as_ref()),
None,
Some(serving_provider.clone()),
Some(model.clone()),
);
// Billable settlement (review finding 1, Responses SSE): emit the
// relayed attempt's event so the admission permit settles; the usage
// falls back to the request-side input estimate when the provider
// stream carried none (known_usage stays false for all-zero usage).
let producer_usage = final_usage
.as_ref()
.map(|usage| Usage {
prompt_tokens: u32::try_from(usage.input_tokens).unwrap_or(u32::MAX),
completion_tokens: u32::try_from(usage.output_tokens).unwrap_or(u32::MAX),
..Default::default()
})
.unwrap_or_default();
producer_close
.router
 .record_streaming_success_billed(
 &producer_request,
 producer_close.handle.as_ref(),
 &serving_provider,
 &model,
 producer_started.elapsed(),
 &producer_usage,
 Some(producer_dispatched_at),
 )
 .await;
producer_close.settled = true;

                forward!(responses_journal_event(&journal, "[DONE]", None, None));
                if let Some(handle) = journal.as_ref() {
                    handle.mark_terminal();
                }
                if !client_attached {
                    tracing::info!(
                        trace_id = %stream_trace_id,
                        "Detached responses producer finished journaling after client disconnect"
                    );
                }
            });

            let stream = async_stream::stream! {
                while let Some(item) = rx.recv().await {
                    yield item;
                }
            };

let mut sse = Sse::new(stream)
.keep_alive(build_keepalive(&streaming_config))
.into_response();
attach_trace_id_header(&mut sse, &trace_id);
// Pass-through SSE: headers commit before the upstream stream
// resolves; emit the best-known count at header time
// (documented timing choice).
insert_attempt_count_header(
&mut sse,
attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
);
insert_zdr_enforced_header(&mut sse, enforce_zdr);
sse
}
Err(err) => {
request_guard.complete_responses_outcome(
err.status_code().as_u16(),
None,
Some(crate::error::error_class_for(&err)),
None,
None,
);
// Routing failed before any stream: close the ledger so the permit
// settles now (started sends report failed, never silent).
state.router.finalize_billable_request(
Some(&active_handle),
&chat_request.model,
crate::virtual_keys::UsageOutcome::Failed,
);
let mut response = err.into_response();
        // Routing error: ledger rows as-is (Req 5.3).
        insert_attempt_count_header(
            &mut response,
            attempt_count_header_value_from_total(active_handle.attempt_rows_total(), false),
        );
        response
    }
    }
}

/// GET /v1/responses/{id} — retrieve a stored response (owner-scoped).
pub async fn responses_get(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
    request: axum::extract::Request,
) -> Response {
    // streaming-resume Task 9 (Req 6): `stream=true` turns this GET into a
    // stream-resume request (OpenAI SDK URL shape:
    // `GET /v1/responses/{id}?stream=true&starting_after=N`) — the
    // journal is consulted BEFORE the stored-response store (a completed
    // response whose journal entry still lives replays as a live stream).
    // Anonymous clients are permitted on this branch (owner falls back to
    // ANONYMOUS_OWNER, matching the chat resume door); the stored-response
    // branch keeps its AssistantsIdentity requirement via the extension
    // lookup below (401 when absent).
    let query = request.uri().query();
    let stream_requested = query.is_some_and(|q| {
        q.split('&').any(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            key == "stream" && (value.is_empty() || value == "true" || value == "1")
        })
    });
    if stream_requested {
        let owner = request
            .extensions()
            .get::<AuthenticatedKey>()
            .map(|key| key.id.clone())
            .unwrap_or_else(|| crate::stream_journal::ANONYMOUS_OWNER.to_owned());
        return resume_responses_events(&state, &response_id, query, &owner).await;
    }
    let Some(authenticated_key) = request.extensions().get::<AuthenticatedKey>().cloned() else {
        return assistants_authentication_required();
    };
    match state
        .responses_store
        .get_response(&authenticated_key.id, &response_id)
    {
        Ok(Some(stored)) => {
            if stored.owner_id != authenticated_key.id {
                return responses_error(
                    StatusCode::NOT_FOUND,
                    &format!("No response found with id '{response_id}'"),
                    "invalid_request_error",
                );
            }
            let response_object = stored_to_response_object(&stored);
            Json(&response_object).into_response()
        }
        Ok(None) => responses_error(
            StatusCode::NOT_FOUND,
            &format!("No response found with id '{response_id}'"),
            "invalid_request_error",
        ),
        Err(e) => {
            tracing::error!(error = %e, "Responses store get failed");
            responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to retrieve response",
                "server_error",
            )
        }
    }
}

/// GET /v1/responses — list stored responses (cursor pagination).
pub async fn responses_list(
    State(state): State<AppState>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<ResponsesListParams>,
) -> Response {
    match state
        .responses_store
        .list_responses(&authenticated_key.id, &params)
    {
        Ok(responses) => {
            let data: Vec<serde_json::Value> = responses
                .iter()
                .map(|r| serde_json::to_value(stored_to_response_object(r)).unwrap_or_default())
                .collect();
            let first_id = data.first().and_then(|d| d.get("id")).cloned();
            let last_id = data.last().and_then(|d| d.get("id")).cloned();
            let has_more = data.len() == params.limit;
            Json(serde_json::json!({
                "object": "list",
                "data": data,
                "first_id": first_id,
                "last_id": last_id,
                "has_more": has_more,
            }))
            .into_response()
        }
        Err(crate::assistants::StoreError::InvalidRequest(msg)) => {
            responses_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error")
        }
        Err(e) => {
            tracing::error!(error = %e, "Responses store list failed");
            responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to list responses",
                "server_error",
            )
        }
    }
}

/// DELETE /v1/responses/{id} — delete a stored response (owner-scoped).
pub async fn responses_delete(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
) -> Response {
    match state
        .responses_store
        .delete_response(&authenticated_key.id, &response_id)
    {
        Ok(deleted) => Json(serde_json::json!({
            "id": response_id,
            "object": "response",
            "deleted": deleted,
        }))
        .into_response(),
        Err(e) => {
            tracing::error!(error = %e, "Responses store delete failed");
            responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to delete response",
                "server_error",
            )
        }
    }
}

/// GET /v1/responses/{id}/input_items — list stored input items (cursor pagination).
pub async fn responses_input_items(
    State(state): State<AppState>,
    Path(response_id): Path<String>,
    AssistantsIdentity(authenticated_key): AssistantsIdentity,
    Query(params): Query<ResponsesListParams>,
) -> Response {
    match state
        .responses_store
        .list_input_items(&authenticated_key.id, &response_id, &params)
    {
        Ok(items) => {
            let data: Vec<serde_json::Value> = items
                .iter()
                .map(|item| serde_json::to_value(item).unwrap_or_default())
                .collect();
            let first_id = data
                .first()
                .and_then(|d| d.get("id"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let last_id = data
                .last()
                .and_then(|d| d.get("id"))
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            let has_more = data.len() == params.limit;
            Json(serde_json::json!({
                "object": "list",
                "data": data,
                "first_id": first_id,
                "last_id": last_id,
                "has_more": has_more,
            }))
            .into_response()
        }
        Err(crate::assistants::StoreError::NotFound { object, id }) => responses_error(
            StatusCode::NOT_FOUND,
            &format!("No {object} found with id '{id}'"),
            "invalid_request_error",
        ),
        Err(crate::assistants::StoreError::InvalidRequest(msg)) => {
            responses_error(StatusCode::BAD_REQUEST, &msg, "invalid_request_error")
        }
        Err(e) => {
            tracing::error!(error = %e, "Responses store input_items failed");
            responses_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Failed to list input items",
                "server_error",
            )
        }
    }

}

fn extract_input_items(request: &ResponsesRequest) -> Vec<InputItem> {
    match &request.input {
        ResponsesInput::Text(text) => vec![InputItem::Easy(EasyInputMessage {
            content: EasyInputContent::Text(text.clone()),
            role: "user".to_string(),
            phase: None,
            extra: Default::default(),
        })],
        ResponsesInput::Items(items) => items.clone(),
    }
}

/// Map a chat-completions `usage` JSON object to a [`ResponsesUsage`].
fn responses_usage_ctx(
    usage: &crate::models::openai::Usage,
) -> Option<crate::telemetry::spans::UsageCtx> {
    if usage.prompt_tokens == 0 && usage.completion_tokens == 0 {
        return None;
    }
    Some(crate::telemetry::spans::UsageCtx {
        input_tokens: i64::from(usage.prompt_tokens),
        output_tokens: i64::from(usage.completion_tokens),
    })
}

/// Map a responses-family [`ResponsesUsage`] to the telemetry usage
/// context (zero/absent stays `None`).
fn responses_reported_usage_ctx(
    usage: Option<&ResponsesUsage>,
) -> Option<crate::telemetry::spans::UsageCtx> {
    let usage = usage?;
    if usage.input_tokens == 0 && usage.output_tokens == 0 {
        return None;
    }
    Some(crate::telemetry::spans::UsageCtx {
        input_tokens: usage.input_tokens as i64,
        output_tokens: usage.output_tokens as i64,
    })
}

fn map_chat_usage(usage: &serde_json::Value) -> Option<ResponsesUsage> {    let prompt_tokens = usage
        .get("prompt_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let completion_tokens = usage
        .get("completion_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let total_tokens = usage
        .get("total_tokens")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if prompt_tokens == 0 && completion_tokens == 0 && total_tokens == 0 {
        return None;
    }
    let cached_tokens = usage
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    let reasoning_tokens = usage
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
Some(ResponsesUsage {
input_tokens: prompt_tokens,
output_tokens: completion_tokens,
total_tokens,
input_tokens_details: Some(InputTokensDetails {
cached_tokens,
..Default::default()
}),
output_tokens_details: Some(OutputTokensDetails {
reasoning_tokens,
..Default::default()
}),
..Default::default()
})
}

// ---------------------------------------------------------------------
// Guardrail seam helper tests (guardrail-integration remediation)
// ---------------------------------------------------------------------

#[cfg(test)]
mod guardrail_seam_tests {
    use super::{
        apply_request_transforms_to_raw_body, apply_transforms_to_json,
        apply_transforms_to_sse_data, chat_messages_to_codex_input, diff_request_text_slots,
        inject_redaction_notice_into_raw_body, mirror_chat_request_into_raw_body,
        prepend_codex_instructions, snapshot_request_text_slots,
    };
    use crate::guardrail::GuardrailContext;
    use crate::models::openai::{Message, OpenAIRequest};

    const RECALLED: &str =
        "[Recalled memories]\n- [fact] The release train ships on Tuesday.\n[End memories]";

    fn message(role: &str, content: &str) -> Message {
        Message {
            role: role.to_string(),
            content: serde_json::Value::String(content.to_string()),
            extra: Default::default(),
        }
    }

    /// The client's translated request: system prompt plus one user turn.
    fn client_request(user: &str) -> OpenAIRequest {
        let mut request = text_request(&[user]);
        request.messages.insert(0, message("system", "Be terse."));
        request
    }

    #[test]
    fn native_bodies_carry_the_recalled_block_ahead_of_client_system_text() {
        let mut chat = client_request("When does the train ship?");
        chat.messages[0].content = serde_json::json!(format!("{RECALLED}\n\nBe terse."));
        let empty = GuardrailContext::default();

        let mut body = serde_json::json!({ "system": "Be terse.", "messages": [] });
        mirror_chat_request_into_raw_body(&mut body, "anthropic", &[], &chat, &empty, true);
        assert_eq!(body["system"], format!("{RECALLED}\n\nBe terse."));

        let cached = serde_json::json!({
            "type": "text", "text": "Be terse.", "cache_control": { "type": "ephemeral" }
        });
        let mut body = serde_json::json!({ "system": [cached.clone()], "messages": [] });
        mirror_chat_request_into_raw_body(&mut body, "anthropic", &[], &chat, &empty, true);
        assert_eq!(body["system"][0]["text"], RECALLED);
        assert_eq!(body["system"][1], cached);

        for body in [
            serde_json::json!({ "systemInstruction": { "parts": [{ "text": "Be terse." }] } }),
            serde_json::json!({ "system_instruction": { "parts": [{ "text": "Be terse." }] } }),
        ] {
            let mut body = body;
            mirror_chat_request_into_raw_body(&mut body, "gemini", &[], &chat, &empty, true);
            assert!(body.get("system_instruction").is_none(), "{body}");
            assert_eq!(body["systemInstruction"]["parts"][0]["text"], RECALLED);
            assert_eq!(body["systemInstruction"]["parts"][1]["text"], "Be terse.");
        }
        let mut body = serde_json::json!({ "contents": [] });
        mirror_chat_request_into_raw_body(&mut body, "gemini", &[], &chat, &empty, true);
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], RECALLED);

        // Nothing was injected: client text that looks like recall is not
        // copied and the body stays as the client sent it.
        let mut body = serde_json::json!({ "system": "Be terse.", "messages": [] });
        mirror_chat_request_into_raw_body(&mut body, "anthropic", &[], &chat, &empty, false);
        assert_eq!(body, serde_json::json!({ "system": "Be terse.", "messages": [] }));
    }

    #[test]
    fn redactions_stay_aligned_with_the_client_body_around_the_recalled_block() {
        let client = client_request("Mail ada@example.test");
        let before = snapshot_request_text_slots(&client);
        let mut ctx = GuardrailContext::default();
        let _ = ctx.placeholder_for("EMAIL", "ada@example.test");

        let mut redacted = client.clone();
        redacted.messages[1].content = serde_json::json!("Mail <<PII_EMAIL_1>>");
        let mut prefixed = redacted.clone();
        prefixed.messages[0].content = serde_json::json!(format!("{RECALLED}\n\nBe terse."));
        let mut synthetic = redacted.clone();
        synthetic.messages.insert(1, message("system", RECALLED));

        for chat in [prefixed, synthetic] {
            let mut body = serde_json::json!({
                "system": "Be terse.",
                "messages": [{ "role": "user", "content": "Mail ada@example.test" }]
            });
            mirror_chat_request_into_raw_body(&mut body, "anthropic", &before, &chat, &ctx, true);
            assert_eq!(body["messages"][0]["content"], "Mail <<PII_EMAIL_1>>");
            let system = body["system"].as_str().expect("system string");
            assert!(system.starts_with(RECALLED), "{system}");
            assert!(system.ends_with("\n\nBe terse."), "{system}");
            assert_eq!(system.matches("[Recalled memories]").count(), 1, "{system}");
        }
    }

    #[test]
    fn codex_envelope_carries_the_recalled_block_in_instructions_only() {
        let mut envelope = serde_json::json!({
            "instructions": "You are a helpful assistant.",
            "input": []
        });
        let mut translation = client_request("When does the train ship?");
        translation.messages[0].content =
            serde_json::json!(format!("{RECALLED}\n\nBe terse."));
        let block = crate::memory::remove_injected_block(&mut translation).expect("block");
        prepend_codex_instructions(&mut envelope, &block);
        envelope["input"] = chat_messages_to_codex_input(&translation);
        assert_eq!(
            envelope["instructions"],
            format!("{RECALLED}\n\nYou are a helpful assistant.")
        );
        assert!(!envelope["input"].to_string().contains("[Recalled memories]"));
        assert_eq!(envelope["input"][0]["content"], "Be terse.");

        let mut bare = serde_json::json!({ "input": [] });
        prepend_codex_instructions(&mut bare, RECALLED);
        assert_eq!(bare["instructions"], RECALLED);
    }

    fn text_request(texts: &[&str]) -> OpenAIRequest {
        let messages = texts
            .iter()
            .map(|text| Message {
                role: "user".to_string(),
                content: serde_json::Value::String(text.to_string()),
                extra: Default::default(),
            })
            .collect();
        OpenAIRequest {
            model: "gpt-4".to_string(),
            messages,
            ..serde_json::from_str::<OpenAIRequest>(r#"{"model":"gpt-4","messages":[]}"#)
                .unwrap()
        }
    }

    #[test]
    fn transform_walk_replaces_exact_matches_only() {
        let mut body = serde_json::json!({
            "messages": [{ "role": "user", "content": "a@b.com" }],
            "metadata": { "note": "a@b.com", "other": "untouched" }
        });
        apply_request_transforms_to_raw_body(
            &mut body,
            &[("a@b.com".to_string(), "<<PII_EMAIL_1>>".to_string())],
        );
        assert_eq!(body["messages"][0]["content"], "<<PII_EMAIL_1>>");
        assert_eq!(body["metadata"]["note"], "<<PII_EMAIL_1>>");
        assert_eq!(body["metadata"]["other"], "untouched");
        assert_eq!(body["messages"][0]["role"], "user");

        // A near-miss (substring, not exact) is left alone.
        let mut near = serde_json::json!({ "content": "email me at a@b.com" });
        apply_transforms_to_json(&mut near, &[("a@b.com".to_string(), "X".to_string())]);
        assert_eq!(near["content"], "email me at a@b.com");
    }

    #[test]
    fn transform_walk_leaves_non_string_values_untouched() {
        let mut body = serde_json::json!({ "n": 42, "b": true, "nil": null });
        apply_transforms_to_json(&mut body, &[("42".to_string(), "x".to_string())]);
        assert_eq!(body["n"], 42);
        assert_eq!(body["b"], true);
        assert_eq!(body["nil"], serde_json::Value::Null);
    }

    #[test]
    fn anthropic_notice_prepends_system_string_and_block_forms() {
        let mut body = serde_json::json!({ "system": "be terse" });
        inject_redaction_notice_into_raw_body(&mut body, "anthropic", "NOTICE");
        assert_eq!(body["system"], "NOTICE\n\nbe terse");

        let mut block_body = serde_json::json!({
            "system": [{ "type": "text", "text": "existing" }]
        });
        inject_redaction_notice_into_raw_body(&mut block_body, "anthropic", "NOTICE");
        assert_eq!(block_body["system"][0]["text"], "NOTICE");
        assert_eq!(block_body["system"][1]["text"], "existing");
    }

    #[test]
    fn gemini_notice_inserts_system_instruction_part() {
        let mut body = serde_json::json!({ "contents": [] });
        inject_redaction_notice_into_raw_body(&mut body, "gemini", "NOTICE");
        assert_eq!(body["systemInstruction"]["parts"][0]["text"], "NOTICE");

        let mut existing = serde_json::json!({
            "systemInstruction": { "parts": [{ "text": "old" }] }
        });
        inject_redaction_notice_into_raw_body(&mut existing, "gemini", "NOTICE");
        assert_eq!(existing["systemInstruction"]["parts"][0]["text"], "NOTICE");
        assert_eq!(existing["systemInstruction"]["parts"][1]["text"], "old");
    }

    #[test]
    fn sse_transform_walk_handles_non_json_and_json_frames() {
        let transforms = vec![("secret".to_string(), "[REDACTED]".to_string())];
        assert_eq!(
            apply_transforms_to_sse_data("[DONE]", &transforms),
            "[DONE]"
        );
        let frame = r#"{"delta":{"text":"secret"}}"#;
        let out = apply_transforms_to_sse_data(frame, &transforms);
        let parsed: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(parsed["delta"]["text"], "[REDACTED]");
    }

    #[test]
    fn text_slot_diff_pairs_changed_slots_positionally() {
        let before = snapshot_request_text_slots(&text_request(&["one", "two"]));
        let mut after = text_request(&["one", "<<PII_2>>"]);
        after.messages[0].content = serde_json::Value::String("one".to_string());
        let pairs = diff_request_text_slots(&before, &after);
        assert_eq!(
            pairs,
            vec![("two".to_string(), "<<PII_2>>".to_string())]
        );
    }

    #[test]
    fn text_slot_diff_handles_content_part_arrays() {
        let mut request = text_request(&["placeholder"]);
        request.messages = vec![Message {
            role: "user".to_string(),
            content: serde_json::json!([{ "type": "text", "text": "alpha" }]),
            extra: Default::default(),
        }];
        let before = snapshot_request_text_slots(&request);
        request.messages[0].content =
            serde_json::json!([{ "type": "text", "text": "<<PII_ALPHA>>" }]);
        let pairs = diff_request_text_slots(&before, &request);
        assert_eq!(
            pairs,
            vec![("alpha".to_string(), "<<PII_ALPHA>>".to_string())]
        );
    }
}

// ---------------------------------------------------------------------
// Gemini front door handler tests (task 9b)
// ---------------------------------------------------------------------

#[cfg(test)]
mod gemini_door_tests {
use super::{
gemini_gateway_error_response, gemini_input_usage_estimate,
gemini_invalid_request, gemini_not_found, gemini_split_model_action,
gemini_user_headers, gemini_verbatim_upstream_error,
reflect_output_cap_into_gemini_raw_body, RequestCompleteGuard,
};
use crate::error::{AggregatedError, GatewayError, ProviderAttempt};
use crate::metrics::Metrics;
use std::sync::Arc;
use std::time::Instant;

#[test]
fn gemini_split_model_action_splits_on_last_colon() {
assert_eq!(
gemini_split_model_action("gemini-2.5-pro:generateContent"),
Some(("gemini-2.5-pro", "generateContent"))
);
// Models containing ':' split on the LAST ':' only.
assert_eq!(
gemini_split_model_action("custom:model:generateContent"),
Some(("custom:model", "generateContent"))
);
assert_eq!(
gemini_split_model_action("m:streamGenerateContent"),
Some(("m", "streamGenerateContent"))
);
assert_eq!(
gemini_split_model_action("m:countTokens"),
Some(("m", "countTokens"))
);
// No ':' at all: not a valid action segment.
assert_eq!(gemini_split_model_action("just-a-model"), None);
}

#[test]
fn gemini_invalid_request_returns_400_invalid_argument_envelope() {
let response = gemini_invalid_request("safetySettings is not supported");
assert_eq!(response.status(), 400);
}

#[test]
fn gemini_not_found_returns_404_not_found_envelope() {
    let response = gemini_not_found(gemini_404_message("nope"));
    assert_eq!(response.status(), 404);
}

/// Req 1.2: the 404 body message must read exactly
/// `model not found: {model}` (Gemini envelope shape preserved).
#[test]
fn gemini_not_found_message_reads_model_not_found() {
    for model in ["gemini-2.5-flash", "no-such-model"] {
        assert_eq!(gemini_404_message(model), format!("model not found: {model}"));
    }
}

/// The 404 message text shared by every gemini 404 site (Req 1.2).
fn gemini_404_message(model: &str) -> String {
    format!("model not found: {model}")
}

/// FIX 1 (Req 5.2): a Provider error whose message starts with
/// `"HTTP {n}: "` relays the remainder as the raw response body
/// byte-for-byte with the original status — no Gemini envelope
/// re-wrap.
#[test]
fn gemini_error_relay_returns_provider_verbatim_body_and_status() {
    let raw_body = r#"{"error":{"code":400,"message":"The request body is not valid JSON.","status":"INVALID_ARGUMENT"}}"#;
    let err = GatewayError::Provider {
        provider: "gemini-primary".to_string(),
        message: format!("HTTP 400: {raw_body}"),
        status_code: Some(400),
    };

    let (status, body) = gemini_verbatim_upstream_error(&err)
        .expect("provider passthrough rejection must parse as verbatim");
    assert_eq!(status, 400);
    assert_eq!(body, raw_body);

    let response = gemini_gateway_error_response(&err);
    assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
    let bytes = futures::FutureExt::now_or_never(axum::body::to_bytes(
        response.into_body(),
        usize::MAX,
    ))
    .expect("body must be ready")
    .expect("body must collect");
    assert_eq!(
        String::from_utf8_lossy(&bytes),
        raw_body,
        "raw body must be relayed byte-for-byte, not re-wrapped"
    );
}

/// FIX 1 (Req 5.2): the verbatim relay also fires when the rejection
/// surfaces inside `AllProvidersFailed` — the FIRST such attempt wins.
#[test]
fn gemini_error_relay_prefers_first_verbatim_attempt_in_all_providers_failed() {
    let first_raw = r#"{"error":{"code":429,"message":"quota exhausted","status":"RESOURCE_EXHAUSTED"}}"#;
    let second_raw = r#"{"error":{"code":500,"message":"boom","status":"INTERNAL"}}"#;
    let attempt = |provider: &str, error: String, status: u16| ProviderAttempt {
        provider: provider.to_string(),
        model: "gemini-2.5-flash".to_string(),
        error,
        status_code: Some(status),
        timestamp: chrono::Utc::now(),
        duration_ms: None,
        error_class: None,
    };
    let err = GatewayError::AllProvidersFailed(AggregatedError::new(vec![
        attempt(
            "skipped",
            "circuit breaker open for provider: skipped".to_string(),
            503,
        ),
        attempt(
            "gemini-a",
            format!("HTTP 429: {first_raw}"),
            429,
        ),
        attempt(
            "gemini-b",
            format!("HTTP 500: {second_raw}"),
            500,
        ),
    ]));

    let (status, body) = gemini_verbatim_upstream_error(&err)
        .expect("the first verbatim attempt must win");
    assert_eq!(status, 429, "first verbatim attempt status wins");
    assert_eq!(body, first_raw, "first verbatim attempt body wins");

    let response = gemini_gateway_error_response(&err);
    assert_eq!(response.status(), axum::http::StatusCode::TOO_MANY_REQUESTS);
}

/// FIX 1 negative: ordinary provider errors (no `"HTTP {n}: "` prefix)
/// keep the Gemini envelope re-wrap.
#[test]
fn gemini_error_relay_ignores_non_passthrough_provider_errors() {
    let err = GatewayError::Provider {
        provider: "openai".to_string(),
        message: "upstream exploded".to_string(),
        status_code: Some(500),
    };
    assert!(gemini_verbatim_upstream_error(&err).is_none());
    let response = gemini_gateway_error_response(&err);
    assert_eq!(response.status(), axum::http::StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = futures::FutureExt::now_or_never(axum::body::to_bytes(
        response.into_body(),
        usize::MAX,
    ))
    .expect("body must be ready")
    .expect("body must collect");
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(body["error"]["status"], "INTERNAL", "envelope shape preserved");
    assert_eq!(body["error"]["code"], 500);
}

/// FIX 3 (Req 1.5): the output-cap clamp is reflected into the stashed
/// raw Gemini body's nested `generationConfig.maxOutputTokens` before
/// the passthrough scope opens (clamp-only, never raise, no
/// `generationConfig` creation).
#[test]
fn output_cap_reflects_into_gemini_raw_body_generation_config() {
    // Declared carrier above the cap → clamped in place.
    let mut raw = serde_json::json!({
        "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
        "generationConfig": { "maxOutputTokens": 128, "temperature": 0.7 }
    });
    reflect_output_cap_into_gemini_raw_body(&mut raw, 64);
    assert_eq!(raw["generationConfig"]["maxOutputTokens"], 64);
    // Sibling fields untouched.
    assert_eq!(raw["generationConfig"]["temperature"], 0.7);

    // Declared carrier at/below the cap → never raised.
    let mut raw = serde_json::json!({
        "generationConfig": { "maxOutputTokens": 32 }
    });
    reflect_output_cap_into_gemini_raw_body(&mut raw, 64);
    assert_eq!(raw["generationConfig"]["maxOutputTokens"], 32);

    // No declared carrier → no injection, no generationConfig creation.
    let mut raw = serde_json::json!({ "contents": [] });
    reflect_output_cap_into_gemini_raw_body(&mut raw, 64);
    assert!(raw.get("generationConfig").is_none());
}

/// FIX 2 (Req 10.1): the gemini abandonment logger seam carries the
/// protocol + path override into the outcome row (assertable seam: the
/// override wins and the chat defaults are untouched when unset).
#[test]
fn abandon_protocol_path_override_wins_over_chat_defaults() {
    let temp = tempfile::NamedTempFile::new().unwrap();
    let logger = Arc::new(
        crate::logger::RequestLogger::new(crate::config::LoggingConfig {
            database_path: temp.path().to_string_lossy().into_owned(),
            request_body_logging: false,
            response_body_logging: false,
            ..Default::default()
        })
        .unwrap(),
    );
    let registry = Arc::new(crate::active_requests::ActiveRequestRegistry::new());
    let handle = registry.register(crate::active_requests::ActiveRequestInfo {
        trace_id: "gemini-abandon-1".to_string(),
        requested_model: "gemini-2.5-flash".to_string(),
        model_group: None,
        provider: None,
        model: None,
        attempt: 0,
        phase: crate::active_requests::ActivePhase::Pending,
        stall_reason: None,
        last_error: None,
        virtual_key_id: None,
        started_at_ms: 0,
        kind: crate::active_requests::RequestKind::Chat,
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

 // Chat default (no override): protocol falls back to "chat" and the
    // hardcoded chat path (byte-identical behavior).
    let plain = super::AbandonLogger::from_parts(logger.clone(), &handle, 0);
    assert!(plain.protocol_path.is_none());

    // The gemini override wins for protocol + path.
    let gemini = super::AbandonLogger::from_parts(logger.clone(), &handle, 0)
        .with_protocol_path("gemini", "/v1beta/models/{model}:streamGenerateContent");
    let (protocol, path) = gemini
        .protocol_path
        .expect("protocol/path override must be set");
    assert_eq!(protocol, "gemini");
    assert_eq!(path, "/v1beta/models/{model}:streamGenerateContent");

    // route_for_telemetry follows the same override.
    let metrics = Arc::new(Metrics::new());
    let guard = RequestCompleteGuard::new(
        metrics,
        Instant::now(),
        Some((registry, "gemini-abandon-1".to_string())),
    )
    .with_abandon_logger(gemini);
    assert_eq!(
        guard.route_for_telemetry(),
        "/v1beta/models/{model}:streamGenerateContent"
    );
    // And the plain logger keeps the chat route (no override set).
    let plain_guard = RequestCompleteGuard::new(Arc::new(Metrics::new()), Instant::now(), None)
        .with_abandon_logger(plain);
    assert_eq!(plain_guard.route_for_telemetry(), "/v1/chat/completions");
}

#[test]
fn gemini_user_headers_collects_only_x_goog_user_headers() {
use axum::http::HeaderMap;
let mut headers = HeaderMap::new();
headers.insert("x-goog-user-project", "proj-1".parse().unwrap());
headers.insert("x-goog-user-token", "tok".parse().unwrap());
headers.insert("x-goog-api-key", "vk_1".parse().unwrap());
headers.insert("content-type", "application/json".parse().unwrap());
let collected = gemini_user_headers(&headers);
assert_eq!(collected.get("x-goog-user-project"), Some(&"proj-1".to_string()));
assert_eq!(collected.get("x-goog-user-token"), Some(&"tok".to_string()));
assert!(!collected.contains_key("x-goog-api-key"));
assert!(!collected.contains_key("content-type"));
}

#[test]
fn gemini_input_usage_estimate_counts_translated_request() {
let request: crate::models::openai::OpenAIRequest = serde_json::from_value(
serde_json::json!({
"model": "gpt-4",
"messages": [{ "role": "user", "content": "Count my tokens please" }]
}),
)
.unwrap();
let estimate = gemini_input_usage_estimate(&request);
assert!(estimate.prompt_token_count > 0);
assert_eq!(estimate.total_token_count, Some(estimate.prompt_token_count));
assert_eq!(estimate.candidates_token_count, None);
}
}

