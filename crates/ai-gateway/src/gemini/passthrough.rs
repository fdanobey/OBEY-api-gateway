//! Native Gemini passthrough side-channel for the Gemini v1beta front door
//! (spec `gemini-native-front-door` Requirement 7, mirroring the Anthropic
//! `anthropic-messages-front-door` decision D2 contract).
//!
//! The raw Gemini request body (including `thoughtSignature` parts and
//! unknown future fields) must reach Gemini-family upstreams verbatim, but
//! it must NEVER appear in any other provider's upstream request body.
//! Markers stashed in `OpenAIRequest.extra` cannot guarantee that: the
//! generic buffered/pass-through dispatch serializes the whole request
//! (including flattened `extra`) inside the router, outside this module's
//! control. So the stash travels out-of-band in a task-local that only the
//! Gemini dispatch seam consults, and the only in-band artifact is the
//! relayed raw response parked under a reserved `OpenAIResponse.extra` key
//! that the `/v1beta` handlers short-circuit on before serialization.

use std::collections::HashMap;

use crate::error::GatewayError;
use crate::models::openai::{Choice, Message, OpenAIResponse, Usage};
use crate::router::cache_cost::token_field_from;

/// Reserved response-extras key carrying the verbatim upstream Gemini JSON
/// (non-streaming wire). Never placed in any request body.
pub const VERBATIM_RESPONSE_KEY: &str = "x-obey-gemini-verbatim-response";

/// Reserved response-extras key carrying the verbatim upstream Gemini SSE
/// text (streaming wire). Never placed in any request body.
pub const VERBATIM_SSE_KEY: &str = "x-obey-gemini-verbatim-sse";

/// Upper bound on the buffered upstream wire this module will process
/// before aborting (Req 7.4), reusing the gateway-wide guardrail
/// stream-buffer cap: a runaway upstream body must fail, not grow the
/// buffer without bound. The provider's streaming read loop enforces the
/// same cap incrementally while accumulating; this is the extraction-side
/// backstop.
pub const GEMINI_PASSTHROUGH_WIRE_CAP_BYTES: usize =
    crate::guardrail::stream::MAX_STREAM_BUFFER_BYTES;

/// Request-side passthrough context: the exact client JSON body (parsed
/// once as a `serde_json::Value`, never round-tripped through typed
/// structs so unknown fields survive) plus the resolved provider API key
/// the dispatch seam forwards as `x-goog-api-key` (Req 7.1) and the
/// `x-goog-user-*` client headers forwarded verbatim (Req 7.1).
#[derive(Clone)]
pub struct GeminiPassthroughContext {
    pub body: serde_json::Value,
    pub api_key: String,
    pub user_headers: HashMap<String, String>,
}

impl std::fmt::Debug for GeminiPassthroughContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The api_key is a resolved provider credential: Debug renders a
        // redaction marker only, so no log sink can ever capture the key.
        f.debug_struct("GeminiPassthroughContext")
            .field("body", &self.body)
            .field("api_key", &"[redacted]")
            .finish()
    }
}

tokio::task_local! {
    /// Set by the `/v1beta` front-door handlers for the duration of one
    /// dispatch. `None` (or an unset task-local, e.g. the plain chat path)
    /// means the dispatch runs the ordinary translated arm unchanged.
    pub static GEMINI_PASSTHROUGH: Option<GeminiPassthroughContext>;
}

/// Runs a future under the passthrough task-local. Constructed through
/// [`Self::new`] by the `/v1beta` handlers.
pub struct GeminiPassthroughScope {
    context: Option<GeminiPassthroughContext>,
}

impl GeminiPassthroughScope {
    pub fn new(body: serde_json::Value, api_key: String) -> Self {
        Self {
            context: Some(GeminiPassthroughContext {
                body,
                api_key,
                user_headers: HashMap::new(),
            }),
        }
    }

    /// Attach `x-goog-user-*` client headers for the dispatch seam to
    /// forward verbatim (Req 7.1).
    pub fn with_user_headers(mut self, user_headers: HashMap<String, String>) -> Self {
        if let Some(context) = self.context.as_mut() {
            context.user_headers = user_headers;
        }
        self
    }

    /// Run `fut` with the passthrough context installed.
    pub async fn scope<F>(self, fut: F) -> F::Output
    where
        F: std::future::Future,
    {
        GEMINI_PASSTHROUGH
            .scope(self.context, fut)
            .await
    }
}

/// Current passthrough context, if the request arrived through the
/// `/v1beta` front door on this task.
pub fn current() -> Option<GeminiPassthroughContext> {
    GEMINI_PASSTHROUGH
        .try_with(|value| value.clone())
        .ok()
        .flatten()
}

/// Gemini `usageMetadata` object → chat `Usage`, preserving the
/// cache-token split in `extra` so the router's cache-aware cost math
/// (`extract_cache_usage`) and the existing logging pipeline work
/// unchanged, and carrying `thoughtsTokenCount` through the OpenAI-style
/// `completion_tokens_details.reasoning_tokens` slot
/// (`extract_reasoning_usage`) so reasoning cost math sees the same shape
/// as on the translated path (Req 7.2).
pub fn usage_to_chat(usage: &serde_json::Value) -> Usage {
    let field = |name: &str| {
        token_field_from(usage.get(name)).unwrap_or(0)
    };
    let input = field("promptTokenCount");
    let output = field("candidatesTokenCount");
    let cache_read = field("cachedContentTokenCount");
    let thoughts = field("thoughtsTokenCount");
    let mut extra = serde_json::Map::new();
    if cache_read > 0 {
        extra.insert(
            "cache_read_input_tokens".to_string(),
            serde_json::json!(cache_read),
        );
    }
    if thoughts > 0 {
        extra.insert(
            "completion_tokens_details".to_string(),
            serde_json::json!({ "reasoning_tokens": thoughts }),
        );
    }
    let prompt_tokens = u32::try_from(input).unwrap_or(u32::MAX);
    let completion_tokens = u32::try_from(output).unwrap_or(u32::MAX);
    Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        extra,
    }
}

/// Map a Gemini `finishReason` onto the chat `finish_reason` vocabulary so
/// the router's existing gates (truncation detection, tool-call repair)
/// see a familiar shape.
fn finish_from_finish_reason(reason: &str) -> String {
    match reason {
        "MAX_TOKENS" => "length".to_string(),
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => "tool_calls".to_string(),
        "SAFETY" | "IMAGE_SAFETY" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "RECITATION"
        | "SPII" | "LANGUAGE" => "content_filter".to_string(),
        _ => "stop".to_string(),
    }
}

/// One parsed SSE frame (`event:` name plus `data:` payload).
struct SseFrame {
    event: Option<String>,
    data: String,
}

/// Split raw upstream SSE text into frames. Multi-line `data:` payloads are
/// joined with `\n` per the SSE spec; comment lines (`:`-prefixed) and
/// unknown fields are dropped.
fn parse_sse_frames(text: &str) -> Vec<SseFrame> {
    let mut frames = Vec::new();
    let mut event: Option<String> = None;
    let mut data: Vec<String> = Vec::new();
    let flush = |event: &mut Option<String>, data: &mut Vec<String>, frames: &mut Vec<SseFrame>| {
        if event.is_some() || !data.is_empty() {
            frames.push(SseFrame {
                event: event.take(),
                data: data.join("\n"),
            });
        }
        data.clear();
    };
    for line in text.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            flush(&mut event, &mut data, &mut frames);
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            event = Some(rest.trim_start().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.trim_start().to_string());
        }
    }
    flush(&mut event, &mut data, &mut frames);
    frames
}

/// A function call whose serialized `args` fragments are still arriving.
struct PendingFunctionCall {
    id: String,
    name: String,
    arguments: String,
}

/// Accumulated chat-shaped view of an upstream Gemini SSE stream. Only the
/// fields the router gates and the cost pipeline need are extracted; the raw
/// text is relayed to the client untouched.
struct StreamAccumulator {
    id: Option<String>,
    model: Option<String>,
    content: String,
    reasoning: String,
    tool_calls: Vec<serde_json::Value>,
    pending_tool: Option<PendingFunctionCall>,
    next_call_seq: u64,
    finish_reason: Option<String>,
    usage: Option<serde_json::Value>,
}

impl StreamAccumulator {
    fn new() -> Self {
        Self {
            id: None,
            model: None,
            content: String::new(),
            reasoning: String::new(),
            tool_calls: Vec::new(),
            pending_tool: None,
            next_call_seq: 0,
            finish_reason: None,
            usage: None,
        }
    }

    fn feed(&mut self, value: &serde_json::Value) {
        // Every chunk repeats the same responseId / modelVersion scaffold —
        // first sighting wins, exactly like message_start.
        if self.id.is_none() {
            if let Some(id) = value.get("responseId").and_then(|v| v.as_str()) {
                self.id = Some(id.to_string());
            }
        }
        if self.model.is_none() {
            if let Some(model) = value.get("modelVersion").and_then(|v| v.as_str()) {
                self.model = Some(model.to_string());
            }
        }
        // Gemini sends cumulative usageMetadata on each chunk — merge
        // fields, later values win.
        if let Some(usage) = value.get("usageMetadata").filter(|u| !u.is_null()) {
            let merged = self
                .usage
                .take()
                .unwrap_or_else(|| serde_json::Value::Object(Default::default()));
            if let (Some(target), Some(source)) = (merged.as_object(), usage.as_object()) {
                let mut map = target.clone();
                for (key, value) in source {
                    map.insert(key.clone(), value.clone());
                }
                self.usage = Some(serde_json::Value::Object(map));
            } else {
                self.usage = Some(usage.clone());
            }
        }
        // Streaming chunks populate candidates[0] (one streamed candidate);
        // the last finishReason seen is the terminal one.
        let candidate = value
            .get("candidates")
            .and_then(|v| v.as_array())
            .and_then(|candidates| candidates.first());
        if let Some(reason) = candidate
            .and_then(|c| c.get("finishReason"))
            .and_then(|v| v.as_str())
        {
            self.finish_reason = Some(finish_from_finish_reason(reason));
        }
        for part in candidate
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
            .into_iter()
            .flatten()
        {
            let thought = part
                .get("thought")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                if thought {
                    self.reasoning.push_str(text);
                } else {
                    self.content.push_str(text);
                }
            }
            if let Some(call) = part.get("functionCall") {
                let name = call
                    .get("name")
                    .and_then(|v| v.as_str())
                    .unwrap_or_default()
                    .to_string();
                match call.get("args") {
                    // String args are argument fragments: some
                    // Gemini-compatible relays stream the serialized args
                    // object across chunks — concatenate by call name.
                    Some(serde_json::Value::String(fragment)) => {
                        let continues = matches!(
                            self.pending_tool.as_ref(),
                            Some(pending) if pending.name == name
                        );
                        if continues {
                            if let Some(pending) = self.pending_tool.as_mut() {
                                pending.arguments.push_str(fragment);
                            }
                        } else {
                            if let Some(done) = self.pending_tool.take() {
                                self.push_pending(done);
                            }
                            self.pending_tool = Some(PendingFunctionCall {
                                id: format!("call_{}", self.next_call_seq),
                                name,
                                arguments: fragment.clone(),
                            });
                            self.next_call_seq += 1;
                        }
                    }
                    // Object args (or none) are one complete call: the
                    // documented v1beta streaming shape delivers function
                    // calls whole (args missing → `{}`).
                    _ => {
                        if let Some(done) = self.pending_tool.take() {
                            self.push_pending(done);
                        }
                        let arguments = call
                            .get("args")
                            .cloned()
                            .filter(|v| !v.is_null())
                            .unwrap_or_else(|| serde_json::json!({}));
                        self.tool_calls.push(function_call_to_chat_call(
                            &format!("call_{}", self.next_call_seq),
                            &name,
                            arguments,
                        ));
                        self.next_call_seq += 1;
                    }
                }
            }
        }
    }

    /// Park a finalized fragment-accumulated call into `tool_calls`.
    fn push_pending(&mut self, done: PendingFunctionCall) {
        self.tool_calls.push(function_call_to_chat_call(
            &done.id,
            &done.name,
            serde_json::Value::String(done.arguments),
        ));
    }
}

/// Chat-shaped `tool_calls` entry from a Gemini `functionCall` part. Gemini
/// function calls carry no id, so the extraction assigns the same
/// `call_{n}` convention the door's translator uses; the `args` object is
/// serialized back to a JSON string (chat wire shape).
fn function_call_to_chat_call(
    id: &str,
    name: &str,
    arguments: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "id": id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": match arguments {
                serde_json::Value::String(s) => s,
                other => other.to_string(),
            },
        },
    })
}

/// Assemble the chat-shaped `OpenAIResponse` the router expects, with the
/// verbatim payload parked under `stash_key`.
fn build_chat_response(
    model_fallback: &str,
    id: Option<String>,
    model: Option<String>,
    content: String,
    reasoning: String,
    tool_calls: Vec<serde_json::Value>,
    finish_reason: Option<String>,
    usage: Option<&serde_json::Value>,
    stash_key: &str,
    stash: serde_json::Value,
) -> OpenAIResponse {
    let mut message_extra = serde_json::Map::new();
    if !tool_calls.is_empty() {
        message_extra.insert(
            "tool_calls".to_string(),
            serde_json::Value::Array(tool_calls),
        );
    }
    if !reasoning.is_empty() {
        message_extra.insert(
            "reasoning_content".to_string(),
            serde_json::Value::String(reasoning),
        );
    }
    let finish_reason = finish_reason
        .unwrap_or_else(|| "stop".to_string());
    let mut response = OpenAIResponse {
        id: id.unwrap_or_default(),
        object: "chat.completion".to_string(),
        created: 0,
        model: model.unwrap_or_else(|| model_fallback.to_string()),
        choices: vec![Choice {
            index: 0,
            message: Message {
                role: "assistant".to_string(),
                content: serde_json::Value::String(content),
                extra: message_extra,
            },
            finish_reason: Some(finish_reason),
            extra: Default::default(),
        }],
        usage: usage.map(usage_to_chat).unwrap_or_default(),
        extra: Default::default(),
    };
    response.extra.insert(stash_key.to_string(), stash);
    response
}

/// Reject a wire body that already exceeds the buffered-wire cap (Req 7.4),
/// mirroring the Anthropic passthrough's abort semantics: bounded memory,
/// deterministic failure class, buffer left unprocessed.
fn ensure_wire_within_cap(body: &str) -> Result<(), GatewayError> {
    if body.len() > GEMINI_PASSTHROUGH_WIRE_CAP_BYTES {
        return Err(GatewayError::GuardrailUnavailable(format!(
            "Gemini passthrough buffered wire exceeded the {} byte limit",
            GEMINI_PASSTHROUGH_WIRE_CAP_BYTES
        )));
    }
    Ok(())
}

/// Build the passthrough response from an upstream Gemini wire body
/// (JSON or SSE text, decided by shape). The raw payload is preserved under
/// its reserved extras key for the handler to relay verbatim; the visible
/// chat shape exists only so the router's success gates, cost math, and
/// logging run exactly as on the translated path.
pub fn verbatim_response_from_wire(
    body: &str,
    model_fallback: &str,
    provider_name: &str,
) -> Result<OpenAIResponse, GatewayError> {
    ensure_wire_within_cap(body)?;
    if body.trim_start().starts_with('{') {
        let value: serde_json::Value = serde_json::from_str(body).map_err(|error| {
            GatewayError::Network(format!("Failed to parse Gemini response: {}", error))
        })?;
        // One streamed/evaluated candidate: the chat view exposes
        // candidates[0] (candidateCount > 1 is not a chat-completions
        // shape; the verbatim stash still preserves every candidate).
        let candidate = value
            .get("candidates")
            .and_then(|v| v.as_array())
            .and_then(|candidates| candidates.first());
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut call_seq: u64 = 0;
        for part in candidate
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.as_array())
            .into_iter()
            .flatten()
        {
            let thought = part
                .get("thought")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            if let Some(text) = part.get("text").and_then(|v| v.as_str()) {
                if thought {
                    reasoning.push_str(text);
                } else {
                    content.push_str(text);
                }
            }
            if let Some(call) = part.get("functionCall") {
                let arguments = call
                    .get("args")
                    .cloned()
                    .filter(|v| !v.is_null())
                    .unwrap_or_else(|| serde_json::json!({}));
                tool_calls.push(function_call_to_chat_call(
                    &format!("call_{}", call_seq),
                    call.get("name").and_then(|v| v.as_str()).unwrap_or_default(),
                    arguments,
                ));
                call_seq += 1;
            }
        }
        let finish_reason = candidate
            .and_then(|c| c.get("finishReason"))
            .and_then(|v| v.as_str())
            .map(finish_from_finish_reason);
        return Ok(build_chat_response(
            model_fallback,
            value
                .get("responseId")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            value
                .get("modelVersion")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            content,
            reasoning,
            tool_calls,
            finish_reason,
            value.get("usageMetadata"),
            VERBATIM_RESPONSE_KEY,
            value.clone(),
        ));
    }

    let mut accumulator = StreamAccumulator::new();
    for frame in parse_sse_frames(body) {
        if frame.data.is_empty() {
            continue;
        }
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&frame.data) else {
            continue;
        };
        // Gemini has no event names, so an error is a data frame whose JSON
        // root carries the `error` envelope (`{"error":{"code","message",
        // "status"}}`).
        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .unwrap_or_else(|| "upstream Gemini stream error".to_string());
            return Err(GatewayError::Provider {
                provider: provider_name.to_string(),
                message: format!("Gemini stream error: {}", message),
                status_code: Some(502),
            });
        }
        accumulator.feed(&value);
    }
    if let Some(done) = accumulator.pending_tool.take() {
        accumulator.push_pending(done);
    }
    Ok(build_chat_response(
        model_fallback,
        accumulator.id,
        accumulator.model,
        accumulator.content,
        accumulator.reasoning,
        accumulator.tool_calls,
        accumulator.finish_reason,
        accumulator.usage.as_ref(),
        VERBATIM_SSE_KEY,
        serde_json::Value::String(body.to_string()),
    ))
}

/// Verbatim relay frames for the streaming handler: `(event, data)` pairs
/// in upstream order. Gemini emits data-only frames (no `event:` names),
/// so re-emitting the pairs through axum's SSE encoder preserves the
/// client-visible stream; axum's `Event::data` newline-splitting would
/// corrupt a whole multi-frame body passed as one string. Event-carrying
/// frames (defensive: some Gemini-compatible relays add them) are relayed
/// with their event name preserved so the client sees exactly the shape the
/// upstream sent.
pub fn sse_relay_frames(text: &str) -> Vec<(String, String)> {
    parse_sse_frames(text)
        .into_iter()
        .filter(|frame| !frame.data.is_empty())
        .map(|frame| (frame.event.unwrap_or_default(), frame.data))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_to_chat_maps_all_gemini_fields() {
        let usage = usage_to_chat(&serde_json::json!({
            "promptTokenCount": 100,
            "candidatesTokenCount": 7,
            "cachedContentTokenCount": 40,
            "thoughtsTokenCount": 3
        }));
        assert_eq!(usage.prompt_tokens, 100);
        assert_eq!(usage.completion_tokens, 7);
        assert_eq!(usage.total_tokens, 107);
        assert_eq!(
            usage.extra.get("cache_read_input_tokens").and_then(|v| v.as_u64()),
            Some(40)
        );
        // Router cost math must see the same split it computes for the chat path.
        let cache = crate::router::cache_cost::extract_cache_usage(&usage);
        assert_eq!(cache.cache_read_input_tokens, 40);
        assert_eq!(cache.cache_creation_input_tokens, 0);
        // Reasoning cost math must see thoughtsTokenCount through the
        // OpenAI-style details slot.
        let reasoning = crate::reasoning_compat::cost::extract_reasoning_usage(&usage);
        assert_eq!(reasoning.reasoning_tokens, 3);
    }

    #[test]
    fn usage_to_chat_omits_zero_fields() {
        let usage = usage_to_chat(&serde_json::json!({
            "promptTokenCount": 10,
            "candidatesTokenCount": 2
        }));
        assert!(!usage.extra.contains_key("cache_read_input_tokens"));
        assert!(!usage.extra.contains_key("completion_tokens_details"));
    }

    #[test]
    fn finish_reason_matrix() {
        assert_eq!(finish_from_finish_reason("STOP"), "stop");
        assert_eq!(finish_from_finish_reason("MAX_TOKENS"), "length");
        assert_eq!(
            finish_from_finish_reason("MALFORMED_FUNCTION_CALL"),
            "tool_calls"
        );
        assert_eq!(
            finish_from_finish_reason("UNEXPECTED_TOOL_CALL"),
            "tool_calls"
        );
        assert_eq!(finish_from_finish_reason("SAFETY"), "content_filter");
        assert_eq!(finish_from_finish_reason("RECITATION"), "content_filter");
        assert_eq!(finish_from_finish_reason("OTHER"), "stop");
    }

    #[test]
    fn json_wire_preserves_raw_body_and_extracts_usage() {
        let raw = serde_json::json!({
            "responseId": "resp_9",
            "modelVersion": "gemini-2.5-pro",
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        {"text": "pondering", "thought": true},
                        {"text": "hello "},
                        {"text": "world"},
                        {"functionCall": {"name": "get_weather",
                                          "args": {"city": "Berlin"}}}
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 5,
                "thoughtsTokenCount": 2,
                "cachedContentTokenCount": 8
            }
        });
        let response =
            verbatim_response_from_wire(&raw.to_string(), "fallback", "google").expect("parses");
        assert_eq!(response.extra.get(VERBATIM_RESPONSE_KEY), Some(&raw));
        assert_eq!(response.id, "resp_9");
        assert_eq!(response.model, "gemini-2.5-pro");
        let choice = &response.choices[0];
        assert_eq!(choice.message.content, serde_json::json!("hello world"));
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        assert_eq!(
            choice.message.extra.get("reasoning_content").and_then(|v| v.as_str()),
            Some("pondering")
        );
        let tool_calls = choice.message.extra.get("tool_calls").unwrap();
        assert_eq!(tool_calls[0]["id"], "call_0");
        assert_eq!(tool_calls[0]["function"]["name"], "get_weather");
        assert_eq!(tool_calls[0]["function"]["arguments"], "{\"city\":\"Berlin\"}");
        assert_eq!(response.usage.prompt_tokens, 50);
        assert_eq!(response.usage.completion_tokens, 5);
        assert_eq!(
            response.usage.extra.get("cache_read_input_tokens").and_then(|v| v.as_u64()),
            Some(8)
        );
        let reasoning = crate::reasoning_compat::cost::extract_reasoning_usage(&response.usage);
        assert_eq!(reasoning.reasoning_tokens, 2);
    }

    #[test]
    fn json_wire_tool_only_turn_passes_router_content_gate() {
        let raw = serde_json::json!({
            "candidates": [{
                "content": {"parts": [
                    {"functionCall": {"name": "f", "args": {}}}
                ]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1}
        });
        let response =
            verbatim_response_from_wire(&raw.to_string(), "m", "google").expect("parses");
        let text = response.choices[0].message.content.as_str().unwrap_or_default();
        // No text content, but a well-formed tool call: the router's
        // response_has_content must accept this shape (it validates
        // id/type/function.name on each call).
        let calls = response.choices[0]
            .message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .expect("tool calls present");
        assert_eq!(calls.len(), 1);
        assert!(text.is_empty());
    }

    #[test]
    fn json_wire_finish_reason_variants_map_to_chat_vocabulary() {
        for (wire, expected) in [
            ("MAX_TOKENS", "length"),
            ("MALFORMED_FUNCTION_CALL", "tool_calls"),
            ("SAFETY", "content_filter"),
            ("STOP", "stop"),
        ] {
            let raw = serde_json::json!({
                "candidates": [{
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": wire
                }]
            });
            let response = verbatim_response_from_wire(&raw.to_string(), "m", "google")
                .expect("parses");
            assert_eq!(response.choices[0].finish_reason.as_deref(), Some(expected));
        }
    }

    #[test]
    fn sse_wire_accumulates_text_tools_and_usage() {
        let raw = concat!(
            "data: {\"responseId\":\"resp_s\",\"modelVersion\":\"gemini-2.5-flash\",\"usageMetadata\":{\"promptTokenCount\":11,\"candidatesTokenCount\":1,\"totalTokenCount\":12},\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\",\"thought\":true}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"search\",\"args\":{\"q\":\"hi\"}}}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"done\"}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"!\",\"thought\":true}]}},{\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":9,\"cachedContentTokenCount\":4}}\n\n",
        );
        let response = verbatim_response_from_wire(raw, "m", "google").expect("parses");
        assert_eq!(
            response.extra.get(VERBATIM_SSE_KEY).and_then(|v| v.as_str()),
            Some(raw)
        );
        let choice = &response.choices[0];
        assert_eq!(choice.message.content, serde_json::json!("done"));
        assert_eq!(
            choice.message.extra.get("reasoning_content").and_then(|v| v.as_str()),
            Some("Hel!")
        );
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        let calls = choice.message.extra.get("tool_calls").unwrap();
        assert_eq!(calls[0]["function"]["name"], "search");
        assert_eq!(calls[0]["function"]["arguments"], "{\"q\":\"hi\"}");
        assert_eq!(response.usage.prompt_tokens, 12);
        assert_eq!(response.usage.completion_tokens, 9);
        assert_eq!(
            response.usage.extra.get("cache_read_input_tokens").and_then(|v| v.as_u64()),
            Some(4)
        );
    }

    #[test]
    fn sse_wire_accumulates_string_arg_fragments_by_call() {
        let raw = concat!(
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":\"{\\\"q\\\":\"}}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"lookup\",\"args\":\"\\\"hi\\\"}\"}}]}}]}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"next\",\"args\":\"{}\"}}]}}]}\n\n",
            "data: {\"candidates\":[{\"finishReason\":\"STOP\"}]}\n\n",
        );
        let response = verbatim_response_from_wire(raw, "m", "google").expect("parses");
        let calls = response.choices[0]
            .message
            .extra
            .get("tool_calls")
            .and_then(|v| v.as_array())
            .expect("tool calls present");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], "lookup");
        assert_eq!(calls[0]["function"]["arguments"], "{\"q\":\"hi\"}");
        assert_eq!(calls[1]["function"]["name"], "next");
        assert_eq!(calls[1]["function"]["arguments"], "{}");
    }

    #[test]
    fn sse_wire_error_frame_maps_to_provider_error() {
        let raw = "data: {\"error\":{\"code\":500,\"message\":\"internal\",\"status\":\"INTERNAL\"}}\n\n";
        let err = verbatim_response_from_wire(raw, "m", "google").expect_err("error frame fails");
        match err {
            GatewayError::Provider { provider, status_code, message } => {
                assert_eq!(provider, "google");
                assert_eq!(status_code, Some(502));
                assert!(message.contains("internal"));
            }
            other => panic!("expected provider error, got {:?}", other),
        }
    }

    #[test]
    fn sse_relay_frames_splits_data_only_frames() {
        let raw = "data: {\"a\":1}\n\ndata: {\"b\":2}\n\n";
        let frames = sse_relay_frames(raw);
        assert_eq!(
            frames,
            vec![
                ("".to_string(), "{\"a\":1}".to_string()),
                ("".to_string(), "{\"b\":2}".to_string())
            ]
        );
    }

    #[test]
    fn sse_relay_frames_event_carrying_frame_is_relayed_with_name() {
        let raw = "event: ping\ndata: {\"a\":1}\n\n";
        let frames = sse_relay_frames(raw);
        assert_eq!(
            frames,
            vec![("ping".to_string(), "{\"a\":1}".to_string())]
        );
    }

    #[test]
    fn sse_relay_frames_joins_multi_line_data_with_newlines() {
        let raw = "data: {\"a\":1,\ndata: \"b\":2}\n\n";
        let frames = sse_relay_frames(raw);
        assert_eq!(
            frames,
            vec![("".to_string(), "{\"a\":1,\n\"b\":2}".to_string())]
        );
    }

    #[test]
    fn sse_relay_frames_drops_comment_lines() {
        let raw = ": keep-alive\n\ndata: {\"a\":1}\n\n";
        let frames = sse_relay_frames(raw);
        assert_eq!(frames, vec![("".to_string(), "{\"a\":1}".to_string())]);
    }

    #[test]
    fn cap_enforcement_aborts_extraction() {
        let oversize = "x".repeat(GEMINI_PASSTHROUGH_WIRE_CAP_BYTES + 1);
        let err = verbatim_response_from_wire(&oversize, "m", "google")
            .expect_err("oversized wire aborts");
        match err {
            GatewayError::GuardrailUnavailable(message) => {
                assert!(message.contains("byte limit"));
            }
            other => panic!("expected GuardrailUnavailable, got {:?}", other),
        }
        // Exactly at the cap is still processed (the cap is a bound, not an
        // off-by-one): a JSON body padded with trailing whitespace to
        // exactly MAX bytes parses (serde_json tolerates trailing newlines).
        let json = serde_json::json!({"candidates": []}).to_string();
        let padded = format!(
            "{}{}",
            json,
            "\n".repeat(GEMINI_PASSTHROUGH_WIRE_CAP_BYTES - json.len())
        );
        assert_eq!(padded.len(), GEMINI_PASSTHROUGH_WIRE_CAP_BYTES);
        let response = verbatim_response_from_wire(&padded, "m", "google");
        assert!(response.is_ok());
    }

    #[test]
    fn cap_constant_equals_guardrail_stream_cap() {
        assert_eq!(
            GEMINI_PASSTHROUGH_WIRE_CAP_BYTES,
            crate::guardrail::stream::MAX_STREAM_BUFFER_BYTES
        );
    }

    #[test]
    fn task_local_is_none_outside_scope() {
        assert!(current().is_none());
    }

    #[tokio::test]
    async fn task_local_round_trips_inside_scope() {
        let scope = GeminiPassthroughScope::new(
            serde_json::json!({"model": "m"}),
            "resolved-provider-key".to_string(),
        );
        scope
            .scope(async {
                let seen = current().expect("context visible inside scope");
                assert_eq!(seen.body, serde_json::json!({"model": "m"}));
                assert_eq!(seen.api_key, "resolved-provider-key");
            })
            .await;
        // Outside the scope again: unset.
        assert!(current().is_none());
    }

#[test]
fn context_debug_redacts_api_key() {
    let ctx = GeminiPassthroughContext {
        body: serde_json::json!({"model": "m"}),
        api_key: "super-secret-key".to_string(),
        user_headers: HashMap::new(),
    };
    let rendered = format!("{:?}", ctx);
    assert!(rendered.contains("[redacted]"));
    assert!(!rendered.contains("super-secret-key"));
}
}
