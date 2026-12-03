//! Buffered Chat Completions → Gemini `GenerateContentResponse` synthesizer.
//!
//! Converts a fully-buffered [`crate::models::openai::OpenAIResponse`] into a
//! [`GeminiResponse`] for the `/v1beta/models/{model}:generateContent` front
//! door (non-streaming path only; SSE synthesis is handled separately).
//!
//! Part order is fixed: `thought` (if reasoning content is present) → `text`
//! (if non-empty) → one `functionCall` part per chat tool call.

use crate::gemini::models::{
    new_response_id, Candidate, Content, FunctionCall, GeminiResponse, Part, UsageMetadata,
};
use crate::models::openai::{Message as ChatMessage, OpenAIResponse, Usage as ChatUsage};
use crate::reasoning_compat::cost::extract_reasoning_usage;
use crate::router::cache_cost::extract_cache_usage;

/// Request-side fields needed to synthesize the response.
pub struct GeminiSynthesisContext<'a> {
    /// Model name from the original Gemini request (the `{model}` path
    /// segment), used as a fallback for `modelVersion` when the provider
    /// response omits `model`.
    pub request_model: &'a str,
}

/// Synthesize a Gemini `GenerateContentResponse` from a buffered chat
/// completion.
///
/// Uses the first choice; an empty `choices` array yields a candidate with an
/// empty-content message and no `finishReason`.
pub fn synthesize_gemini_response(
    chat: &OpenAIResponse,
    ctx: &GeminiSynthesisContext<'_>,
) -> GeminiResponse {
    let choice = chat.choices.first();
    let finish_reason = choice.and_then(|c| c.finish_reason.as_deref());

    let mut parts: Vec<Part> = Vec::new();
    let finish_reason = match choice {
        None => None,
        Some(choice) => {
            let message = &choice.message;

            if let Some(text) = reasoning_text(message) {
                parts.push(Part {
                    text: Some(text),
                    thought: Some(true),
                    ..text_part(None)
                });
            }

            let text = message.content_as_text();
            if !text.is_empty() {
                parts.push(text_part(Some(text)));
            }

            for function_call in function_call_parts(message) {
                parts.push(function_call);
            }

            Some(map_finish_reason(finish_reason).to_string())
        }
    };

    GeminiResponse {
        candidates: vec![Candidate {
            content: Content {
                role: Some("model".to_string()),
                parts,
                extra: Default::default(),
            },
            finish_reason,
            citation_metadata: Vec::new(),
            token_count: None,
            extra: serde_json::Map::from_iter([("index".to_string(), 0u32.into())]),
        }],
        prompt_feedback: None,
        usage_metadata: Some(map_usage(&chat.usage)),
        model_version: Some(if chat.model.is_empty() {
            ctx.request_model.to_string()
        } else {
            chat.model.clone()
        }),
        response_id: Some(new_response_id()),
        extra: Default::default(),
    }
}

/// Maps a chat `finish_reason` onto the Gemini `finishReason` vocabulary.
///
/// - `stop` → `STOP`
/// - `tool_calls` → `STOP` (the tool call parts carry the continuation signal)
/// - `length` → `MAX_TOKENS`
/// - `content_filter` → `SAFETY`
/// - `refusal` → `BLOCKLIST`
/// - missing/unknown → `STOP`
pub(crate) fn map_finish_reason(finish_reason: Option<&str>) -> &'static str {
    match finish_reason {
        Some("length") => "MAX_TOKENS",
        Some("content_filter") => "SAFETY",
        Some("refusal") => "BLOCKLIST",
        // `stop` and `tool_calls` both terminate normally in Gemini terms.
        _ => "STOP",
    }
}

/// Reasoning text from a chat message, if any.
///
/// DeepSeek-style providers use `reasoning_content`; others use `reasoning`.
/// Mirrors the convention of [`crate::anthropic::synthesize_response`] and
/// [`crate::responses::synthesize_response`].
fn reasoning_text(message: &ChatMessage) -> Option<String> {
    for key in ["reasoning_content", "reasoning"] {
        if let Some(text) = message.extra.get(key).and_then(|v| v.as_str()) {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }
    None
}

/// Converts chat `tool_calls` into Gemini `functionCall` parts.
///
/// The string `arguments` are parsed into a JSON object; malformed or empty
/// arguments become an empty object, matching Gemini's `args` shape.
fn function_call_parts(message: &ChatMessage) -> Vec<Part> {
    let tool_calls = message
        .extra
        .get("tool_calls")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or_default();

    tool_calls
        .iter()
        .map(|tc| {
            let function = tc.get("function").cloned().unwrap_or_default();
            Part {
                function_call: Some(FunctionCall {
                    name: function
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or_default()
                        .to_string(),
                    args: parse_tool_arguments(
                        function.get("arguments").and_then(|v| v.as_str()),
                    ),
                    extra: Default::default(),
                }),
                ..text_part(None)
            }
        })
        .collect()
}

/// A text-bearing part with only `text` (and optionally `thought`) set.
pub(crate) fn text_part(text: Option<String>) -> Part {
    Part {
        text,
        inline_data: None,
        function_call: None,
        function_response: None,
        thought: None,
        thought_signature: None,
        extra: Default::default(),
    }
}

/// Parses tool-call `arguments` (a JSON-encoded string) into a JSON value.
///
/// Empty or malformed arguments become an empty JSON object so `args` is
/// always a usable object for Gemini clients.
pub(crate) fn parse_tool_arguments(arguments: Option<&str>) -> serde_json::Value {
    arguments
        .and_then(|s| serde_json::from_str(s).ok())
        .filter(serde_json::Value::is_object)
        .unwrap_or_else(|| serde_json::Value::Object(Default::default()))
}

/// Maps chat usage onto Gemini `usageMetadata`, reusing
/// [`extract_cache_usage`] for the cache-token breakdown (Anthropic and
/// OpenAI provider shapes alike) and [`extract_reasoning_usage`] for the
/// reasoning-token count.
pub(crate) fn map_usage(usage: &ChatUsage) -> UsageMetadata {
    let cache = extract_cache_usage(usage);
    let cached = cache
        .cache_read_input_tokens
        .saturating_add(cache.cache_creation_input_tokens);
    let reasoning = extract_reasoning_usage(usage);

    UsageMetadata {
        prompt_token_count: u64::from(usage.prompt_tokens),
        candidates_token_count: Some(u64::from(usage.completion_tokens)),
        thoughts_token_count: (reasoning.reasoning_tokens > 0)
            .then_some(u64::from(reasoning.reasoning_tokens)),
        total_token_count: (usage.total_tokens > 0).then_some(u64::from(usage.total_tokens)),
        cached_content_token_count: (cached > 0).then_some(cached),
        extra: Default::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chat_from(value: serde_json::Value) -> OpenAIResponse {
        serde_json::from_value(value).expect("test chat response must parse")
    }

    fn ctx() -> GeminiSynthesisContext<'static> {
        GeminiSynthesisContext {
            request_model: "gemini-test",
        }
    }

    fn text_response(finish_reason: Option<&str>, content: &str) -> OpenAIResponse {
        chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }))
    }

    #[test]
    fn finish_reason_mapping_matrix() {
        let cases = [
            ("stop", "STOP"),
            ("tool_calls", "STOP"),
            ("length", "MAX_TOKENS"),
            ("content_filter", "SAFETY"),
            ("refusal", "BLOCKLIST"),
        ];
        for (reason, expected) in cases {
            let chat = text_response(Some(reason), "x");
            let resp = synthesize_gemini_response(&chat, &ctx());
            assert_eq!(
                resp.candidates[0].finish_reason.as_deref(),
                Some(expected),
                "finish_reason {reason}"
            );
        }
    }

    #[test]
    fn unknown_or_missing_finish_reason_defaults_to_stop() {
        for reason in [Some("weird_provider_reason"), None] {
            let chat = text_response(reason, "x");
            let resp = synthesize_gemini_response(&chat, &ctx());
            assert_eq!(resp.candidates[0].finish_reason.as_deref(), Some("STOP"));
        }
    }

    #[test]
    fn empty_choices_yield_empty_content_message_and_no_finish_reason() {
        let chat = chat_from(json!({"choices": [], "usage": {}}));
        let resp = synthesize_gemini_response(&chat, &ctx());
        assert_eq!(resp.candidates.len(), 1);
        let candidate = &resp.candidates[0];
        assert_eq!(candidate.content.role.as_deref(), Some("model"));
        assert!(candidate.content.parts.is_empty());
        assert!(candidate.finish_reason.is_none());
    }

    #[test]
    fn text_response_shape() {
        let chat = text_response(Some("stop"), "Hello!");
        let resp = synthesize_gemini_response(&chat, &ctx());
        let candidate = &resp.candidates[0];
        assert_eq!(candidate.content.role.as_deref(), Some("model"));
        assert_eq!(candidate.content.parts.len(), 1);
        assert_eq!(candidate.content.parts[0].text.as_deref(), Some("Hello!"));
        assert!(candidate.content.parts[0].thought.is_none());
        assert_eq!(candidate.extra.get("index"), Some(&json!(0)));
    }

    #[test]
    fn part_order_is_thought_then_text_then_function_call() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "answer text",
                    "reasoning_content": "thinking it through",
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}}
                    ]
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let parts = &resp.candidates[0].content.parts;
        assert_eq!(parts.len(), 3);

        assert_eq!(parts[0].text.as_deref(), Some("thinking it through"));
        assert_eq!(parts[0].thought, Some(true));

        assert_eq!(parts[1].text.as_deref(), Some("answer text"));
        assert!(parts[1].thought.is_none());

        let fc = parts[2].function_call.as_ref().unwrap();
        assert_eq!(fc.name, "get_weather");
        assert_eq!(fc.args, json!({"city": "Berlin"}));
        assert!(parts[2].thought.is_none());
        // finish_reason tool_calls maps to STOP.
        assert_eq!(resp.candidates[0].finish_reason.as_deref(), Some("STOP"));
    }

    #[test]
    fn reasoning_key_carrier_also_becomes_thought_part() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x", "reasoning": "alt carrier"},
                "finish_reason": "stop",
            }],
            "usage": {},
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let parts = &resp.candidates[0].content.parts;
        assert_eq!(parts[0].text.as_deref(), Some("alt carrier"));
        assert_eq!(parts[0].thought, Some(true));
    }

    #[test]
    fn single_tool_call_becomes_function_call_part() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "call_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": "{\"city\":\"Berlin\"}"}}
                    ]
                },
                "finish_reason": "tool_calls",
            }],
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        assert_eq!(resp.candidates[0].content.parts.len(), 1);
        let fc = resp.candidates[0].content.parts[0].function_call.as_ref().unwrap();
        assert_eq!(fc.name, "get_weather");
        assert_eq!(fc.args, json!({"city": "Berlin"}));
    }

    #[test]
    fn multiple_tool_calls_preserve_order() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [
                        {"id": "a", "function": {"name": "f1", "arguments": "{}"}},
                        {"id": "b", "function": {"name": "f2", "arguments": "{\"x\":1}"}},
                        {"id": "c", "function": {"name": "f3", "arguments": "not json"}}
                    ]
                },
                "finish_reason": "tool_calls",
            }],
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let parts = &resp.candidates[0].content.parts;
        let names: Vec<&str> = parts
            .iter()
            .map(|p| p.function_call.as_ref().unwrap().name.as_str())
            .collect();
        assert_eq!(names, vec!["f1", "f2", "f3"]);
        assert_eq!(parts[2].function_call.as_ref().unwrap().args, json!({}));
    }

    #[test]
    fn malformed_tool_arguments_become_empty_object() {
        for args in ["not json", "", "[1,2]"] {
            let chat = chat_from(json!({
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [
                            {"id": "call_x",
                             "function": {"name": "f", "arguments": args}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }],
            }));
            let resp = synthesize_gemini_response(&chat, &ctx());
            assert_eq!(
                resp.candidates[0].content.parts[0]
                    .function_call
                    .as_ref()
                    .unwrap()
                    .args,
                json!({})
            );
        }
    }

    #[test]
    fn usage_maps_prompt_completion_thoughts_total() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 34,
                "total_tokens": 51,
                "completion_tokens_details": {"reasoning_tokens": 5}
            },
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.prompt_token_count, 12);
        assert_eq!(usage.candidates_token_count, Some(34));
        assert_eq!(usage.thoughts_token_count, Some(5));
        assert_eq!(usage.total_token_count, Some(51));
        assert!(usage.cached_content_token_count.is_none());
    }

    #[test]
    fn anthropic_thinking_tokens_map_to_thoughts_token_count() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "output_tokens_details": {"thinking_tokens": 7}
            },
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.thoughts_token_count, Some(7));
    }

    #[test]
    fn zero_reasoning_tokens_omit_thoughts_token_count() {
        let chat = text_response(Some("stop"), "x");
        let resp = synthesize_gemini_response(&chat, &ctx());
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert!(usage.thoughts_token_count.is_none());
    }

    #[test]
    fn usage_maps_anthropic_shaped_cache_tokens() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "cache_read_input_tokens": 30,
                "cache_creation_input_tokens": 10
            },
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.cached_content_token_count, Some(40));
    }

    #[test]
    fn usage_maps_openai_shaped_cached_tokens() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "prompt_tokens_details": {"cached_tokens": 40}
            },
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.cached_content_token_count, Some(40));
    }

    #[test]
    fn zero_cache_tokens_omit_cached_content_token_count() {
        let chat = text_response(Some("stop"), "x");
        let resp = synthesize_gemini_response(&chat, &ctx());
        assert!(resp
            .usage_metadata
            .as_ref()
            .unwrap()
            .cached_content_token_count
            .is_none());
    }

    #[test]
    fn model_version_falls_back_to_request_model() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {},
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        assert_eq!(resp.model_version.as_deref(), Some("gemini-test"));

        let chat_with_model = chat_from(json!({
            "model": "provider-model-x",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "x"},
                "finish_reason": "stop",
            }],
            "usage": {},
        }));
        let resp = synthesize_gemini_response(&chat_with_model, &ctx());
        assert_eq!(resp.model_version.as_deref(), Some("provider-model-x"));
    }

    #[test]
    fn response_id_has_resp_prefix() {
        let chat = text_response(Some("stop"), "x");
        let resp = synthesize_gemini_response(&chat, &ctx());
        let id = resp.response_id.as_deref().unwrap();
        assert!(id.starts_with("resp_"));
        assert_ne!(id, "resp_");
        assert!(resp.prompt_feedback.is_none());
    }

    #[test]
    fn empty_array_content_yields_no_text_part() {
        let chat = chat_from(json!({
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": []},
                "finish_reason": "stop",
            }],
            "usage": {},
        }));
        let resp = synthesize_gemini_response(&chat, &ctx());
        assert!(resp.candidates[0].content.parts.is_empty());
    }
}
