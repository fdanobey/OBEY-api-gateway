//! Streaming Chat Completions deltas → Gemini `streamGenerateContent` SSE
//! synthesizer.
//!
//! [`GeminiStreamAssembler`] is a pure state machine (no I/O, no clock, no
//! tokio): the caller feeds parsed chat-completions deltas (the same
//! [`ChatDelta`] values the Anthropic assembler and the reasoning-progress
//! relay consume) and receives complete [`GeminiSseChunk`] values — one
//! `data: {json}` payload per chunk, with no `event:` names and no `[DONE]`
//! sentinel (the stream terminates by closing after the final chunk).
//!
//! Emission semantics (Gemini's accumulate-then-emit wire, adapted from the
//! Anthropic assembler's block-key discipline):
//!
//! - Every non-empty text delta emits one chunk with a single `text` part;
//!   every non-empty reasoning delta emits one chunk with a `thought: true`
//!   text part. Deltas are never reordered or dropped, so the
//!   LiteLLM dropped-first-text-after-thinking bug class is structurally
//!   impossible here.
//! - Tool-call argument fragments are accumulated per chat `tool_calls[].index`
//!   and never parsed mid-flight; each call is emitted as ONE complete
//!   `functionCall` part (arguments parsed once, via the non-streaming
//!   path's [`parse_tool_arguments`]) by [`GeminiStreamAssembler::finish`],
//!   ordered by chat index. Deferring to `finish` keeps the concatenation
//!   invariant (accumulated fragments == final arguments string) testable
//!   and makes parallel interleaved calls impossible to split.
//! - `usageMetadata` and `finishReason` appear ONLY on the final chunk,
//!   emitted by [`GeminiStreamAssembler::finish`]; every chunk carries the
//!   same `responseId`/`modelVersion` scaffold.
//!
//! Finish-reason and usage mapping reuse [`super::synthesize_response`]'s
//! tables ([`map_finish_reason`], [`map_usage`]) so the streaming and
//! buffered surfaces stay byte-compatible.

use std::collections::BTreeMap;

use crate::anthropic::ChatDelta;
use crate::gemini::models::{
    new_response_id, Candidate, Content, FunctionCall, GeminiSseChunk, Part, UsageMetadata,
};
use crate::gemini::synthesize_response::{
    map_finish_reason, map_usage, parse_tool_arguments, text_part,
};
use crate::models::openai::Usage as ChatUsage;

type Extra = serde_json::Map<String, serde_json::Value>;

/// One chat tool call being accumulated: identity captured from the first
/// fragment that carries it (Gemini `functionCall` parts have no id field,
/// so only the name is kept), plus the verbatim argument fragments.
#[derive(Debug, Clone, Default)]
struct PendingToolCall {
    name: String,
    arguments: String,
}

/// Stateful chat-deltas → Gemini SSE chunk assembler.
///
/// Construction captures the per-stream scaffold (model, response id,
/// input-side usage estimate). Chunks are returned as typed values; the
/// caller renders them with [`sse_frame`].
pub struct GeminiStreamAssembler {
    response_id: String,
    model_version: String,
    /// Input-side usage estimate used as the final chunk's `usageMetadata`
    /// when the provider response carries no usage (the buffered path
    /// normally passes the real chat usage to [`Self::finish`]).
    input_usage: UsageMetadata,
    /// Chat tool index → accumulated call. `BTreeMap` so `finish` emits
    /// calls in ascending chat-index order regardless of fragment order.
    tool_calls: BTreeMap<u64, PendingToolCall>,
}

impl GeminiStreamAssembler {
    /// Create an assembler for `model` with the input-side usage estimate.
    /// A unique `resp_...` id is generated unless `id` is provided.
    pub fn new(model: &str, id: Option<String>, input_usage: UsageMetadata) -> Self {
        Self {
            response_id: id.unwrap_or_else(new_response_id),
            model_version: model.to_string(),
            input_usage,
            tool_calls: BTreeMap::new(),
        }
    }

    /// Feed one chat delta; returns the Gemini SSE chunks it produced.
    ///
    /// Text and reasoning deltas each emit exactly one chunk (thought parts
    /// carry `thought: true`); tool-call fragments accumulate silently and
    /// are emitted complete by [`Self::finish`]. Empty fragments are
    /// ignored defensively.
    pub fn feed(&mut self, delta: ChatDelta) -> Vec<GeminiSseChunk> {
        match delta {
            ChatDelta::Text { text } if !text.is_empty() => {
                vec![self.content_chunk(text_part(Some(text)))]
            }
            ChatDelta::Thinking { thinking, .. } if !thinking.is_empty() => {
                let mut part = text_part(Some(thinking));
                part.thought = Some(true);
                vec![self.content_chunk(part)]
            }
            ChatDelta::ToolCall {
                index,
                name,
                arguments,
                ..
            } => {
                let call = self.tool_calls.entry(index).or_default();
                if call.name.is_empty() {
                    if let Some(name) = name {
                        call.name = name;
                    }
                }
                call.arguments.push_str(&arguments);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Finish the stream: emits one chunk per accumulated tool call
    /// (ascending chat index), then the final chunk carrying `finishReason`
    /// and `usageMetadata` — the only chunks those fields appear on.
    ///
    /// `finish_reason` is the raw chat `finish_reason` (mapped via the
    /// non-streaming path's table); `usage` is the provider chat usage, or
    /// `None` to fall back to the construction-time input estimate.
    pub fn finish(
        &mut self,
        finish_reason: Option<&str>,
        usage: Option<&ChatUsage>,
    ) -> Vec<GeminiSseChunk> {
        let mut chunks = Vec::new();

        for call in std::mem::take(&mut self.tool_calls).into_values() {
            let part = Part {
                function_call: Some(FunctionCall {
                    name: call.name,
                    args: parse_tool_arguments(Some(&call.arguments)),
                    extra: Default::default(),
                }),
                ..text_part(None)
            };
            chunks.push(self.content_chunk(part));
        }

        let usage_metadata = match usage {
            Some(usage) => map_usage(usage),
            None => self.input_usage.clone(),
        };

        chunks.push(GeminiSseChunk {
            candidates: vec![Candidate {
                content: Content {
                    role: Some("model".to_string()),
                    parts: Vec::new(),
                    extra: Default::default(),
                },
                finish_reason: Some(map_finish_reason(finish_reason).to_string()),
                citation_metadata: Vec::new(),
                token_count: None,
                extra: candidate_index_extra(),
            }],
            prompt_feedback: None,
            usage_metadata: Some(usage_metadata),
            model_version: Some(self.model_version.clone()),
            response_id: Some(self.response_id.clone()),
            extra: Default::default(),
        });

        chunks
    }

    /// The concatenated argument fragments for one chat tool index (the
    /// concatenation invariant: this string, parsed once, is exactly the
    /// `functionCall.args` the finished part carries).
    pub fn tool_arguments(&self, chat_index: u64) -> Option<&str> {
        self.tool_calls
            .get(&chat_index)
            .map(|call| call.arguments.as_str())
    }

    /// One content-bearing chunk: a single part under candidate 0, with the
    /// per-stream `responseId`/`modelVersion` scaffold and no
    /// usage/finishReason (those live only on the final chunk).
    fn content_chunk(&self, part: Part) -> GeminiSseChunk {
        GeminiSseChunk {
            candidates: vec![Candidate {
                content: Content {
                    role: Some("model".to_string()),
                    parts: vec![part],
                    extra: Default::default(),
                },
                finish_reason: None,
                citation_metadata: Vec::new(),
                token_count: None,
                extra: candidate_index_extra(),
            }],
            prompt_feedback: None,
            usage_metadata: None,
            model_version: Some(self.model_version.clone()),
            response_id: Some(self.response_id.clone()),
            extra: Default::default(),
        }
    }
}

/// Serialize one [`GeminiSseChunk`] as a Gemini SSE frame:
/// `data: {json}\n\n` (no event name, no `[DONE]` sentinel; the stream
/// closes after the final chunk).
///
/// Panics never in practice: the wire types are plain serde structs, and
/// `serde_json::to_string` emits no raw newlines, so the payload always
/// stays on a single `data:` line.
pub fn sse_frame(chunk: &GeminiSseChunk) -> String {
    let data = serde_json::to_string(chunk).expect("plain serde struct serializes");
    format!("data: {data}\n\n")
}

/// Candidate `index: 0` rides in `extra`, matching the buffered synthesizer.
fn candidate_index_extra() -> Extra {
    serde_json::Map::from_iter([("index".to_string(), 0u32.into())])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn asm() -> GeminiStreamAssembler {
        GeminiStreamAssembler::new("gemini-test", None, UsageMetadata::default())
    }

    fn asm_with_estimate() -> GeminiStreamAssembler {
        GeminiStreamAssembler::new(
            "gemini-test",
            None,
            UsageMetadata {
                prompt_token_count: 7,
                total_token_count: Some(7),
                ..UsageMetadata::default()
            },
        )
    }

    fn chat_usage(prompt: u32, completion: u32, total: u32) -> ChatUsage {
        ChatUsage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            total_tokens: total,
            extra: Default::default(),
        }
    }

    fn text(s: &str) -> ChatDelta {
        ChatDelta::Text {
            text: s.to_string(),
        }
    }

    fn thinking(s: &str) -> ChatDelta {
        ChatDelta::Thinking {
            thinking: s.to_string(),
            signature: None,
        }
    }

    fn tool_head(index: u64, id: &str, name: &str) -> ChatDelta {
        ChatDelta::ToolCall {
            index,
            id: Some(id.to_string()),
            name: Some(name.to_string()),
            arguments: String::new(),
        }
    }

    fn tool_args(index: u64, arguments: &str) -> ChatDelta {
        ChatDelta::ToolCall {
            index,
            id: None,
            name: None,
            arguments: arguments.to_string(),
        }
    }

    fn run_feed(mut assembler: GeminiStreamAssembler, deltas: Vec<ChatDelta>) -> Vec<GeminiSseChunk> {
        let mut chunks = Vec::new();
        for delta in deltas {
            chunks.extend(assembler.feed(delta));
        }
        chunks
    }

    #[test]
    fn text_stream_emits_one_chunk_per_delta() {
        let chunks = run_feed(asm(), vec![text("Hel"), text("lo"), text(" world")]);

        assert_eq!(chunks.len(), 3);
        for (i, expected) in ["Hel", "lo", " world"].iter().enumerate() {
            assert_eq!(chunks[i].candidates[0].content.parts[0].text.as_deref(), Some(*expected));
            assert_eq!(chunks[i].candidates[0].content.role.as_deref(), Some("model"));
            assert_eq!(chunks[i].candidates[0].content.parts[0].thought, None);
            assert_eq!(chunks[i].candidates[0].extra.get("index"), Some(&json!(0)));
            // Content chunks never carry usage or a finish reason.
            assert!(chunks[i].usage_metadata.is_none());
            assert!(chunks[i].candidates[0].finish_reason.is_none());
        }
    }

    #[test]
    fn thinking_deltas_become_thought_parts() {
        let chunks = run_feed(asm(), vec![thinking("Let me "), thinking("think.")]);

        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].candidates[0].content.parts[0].text.as_deref(), Some("Let me "));
        assert_eq!(chunks[0].candidates[0].content.parts[0].thought, Some(true));
        assert_eq!(chunks[1].candidates[0].content.parts[0].thought, Some(true));
    }

    #[test]
    fn interleaved_text_thinking_tool_preserves_delta_order() {
        let chunks = run_feed(
            asm(),
            vec![
                thinking("Reasoning"),
                text("Answer"),
                tool_head(0, "call_a", "get_weather"),
                tool_args(0, "{\"city\":"),
                text(" continues"),
            ],
        );

        // Tool fragments emit nothing inline; text/thought order is exact.
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].candidates[0].content.parts[0].thought, Some(true));
        assert_eq!(chunks[1].candidates[0].content.parts[0].text.as_deref(), Some("Answer"));
        assert_eq!(chunks[2].candidates[0].content.parts[0].text.as_deref(), Some(" continues"));
        for chunk in &chunks {
            assert!(chunk.candidates[0].content.parts[0].function_call.is_none());
        }
    }

    #[test]
    fn tool_arguments_accumulate_verbatim_concatenation_invariant() {
        let mut assembler = asm();
        assembler.feed(tool_head(0, "call_a", "get_weather"));
        assembler.feed(tool_args(0, r#"{"city": "Par"#));
        assembler.feed(tool_args(0, r#"is", "unit": "C", "notes": "a,b}c"}"#));

        let final_arguments = r#"{"city": "Paris", "unit": "C", "notes": "a,b}c"}"#;
        assert_eq!(assembler.tool_arguments(0), Some(final_arguments));
        assert_eq!(assembler.tool_arguments(1), None);

        let chunks = assembler.finish(Some("tool_calls"), Some(&chat_usage(10, 5, 15)));

        // One complete functionCall part, then the final chunk.
        assert_eq!(chunks.len(), 2);
        let part = &chunks[0].candidates[0].content.parts[0];
        let function_call = part.function_call.as_ref().expect("call emitted complete");
        assert_eq!(function_call.name, "get_weather");
        assert_eq!(
            function_call.args,
            serde_json::from_str::<serde_json::Value>(final_arguments).unwrap()
        );
    }

    #[test]
    fn tool_call_emitted_as_single_complete_part_at_finish() {
        let mut assembler = asm();
        let mut feed_chunks = assembler.feed(text("Working"));
        feed_chunks.extend(assembler.feed(tool_head(0, "c", "f")));
        feed_chunks.extend(assembler.feed(tool_args(0, r#"{"x":"#)));
        feed_chunks.extend(assembler.feed(tool_args(0, "1}")));

        // No functionCall part ever appears on feed chunks (arguments are
        // never parsed mid-flight).
        for chunk in &feed_chunks {
            for part in &chunk.candidates[0].content.parts {
                assert!(part.function_call.is_none());
            }
        }

        let chunks = assembler.finish(Some("tool_calls"), Some(&chat_usage(1, 1, 2)));
        assert_eq!(chunks.len(), 2);
        let parts = &chunks[0].candidates[0].content.parts;
        assert_eq!(parts.len(), 1);
        assert_eq!(
            parts[0].function_call.as_ref().unwrap().args,
            json!({"x": 1})
        );
    }

    #[test]
    fn multi_call_streams_emit_one_chunk_per_call_in_index_order() {
        let mut assembler = asm();
        // Parallel calls with interleaved fragments.
        assembler.feed(tool_head(1, "call_b", "get_time"));
        assembler.feed(tool_head(0, "call_a", "get_weather"));
        assembler.feed(tool_args(0, r#"{"city":"#));
        assembler.feed(tool_args(1, r#"{"tz":"#));
        assembler.feed(tool_args(0, r#""Berlin"}"#));
        assembler.feed(tool_args(1, r#""UTC"}"#));

        assert_eq!(assembler.tool_arguments(0), Some(r#"{"city":"Berlin"}"#));
        assert_eq!(assembler.tool_arguments(1), Some(r#"{"tz":"UTC"}"#));

        let chunks = assembler.finish(Some("tool_calls"), Some(&chat_usage(3, 2, 5)));
        // One chunk per call (ascending chat index), then the final chunk.
        assert_eq!(chunks.len(), 3);
        let first = &chunks[0].candidates[0].content.parts[0];
        assert_eq!(first.function_call.as_ref().unwrap().name, "get_weather");
        assert_eq!(first.function_call.as_ref().unwrap().args, json!({"city": "Berlin"}));
        let second = &chunks[1].candidates[0].content.parts[0];
        assert_eq!(second.function_call.as_ref().unwrap().name, "get_time");
        assert_eq!(second.function_call.as_ref().unwrap().args, json!({"tz": "UTC"}));
    }

    #[test]
    fn finish_reason_mapping_matrix() {
        let cases = [
            ("stop", "STOP"),
            ("tool_calls", "STOP"),
            ("length", "MAX_TOKENS"),
            ("content_filter", "SAFETY"),
            ("refusal", "BLOCKLIST"),
            ("weird_provider_reason", "STOP"),
        ];
        for (reason, expected) in cases {
            let chunks = asm().finish(Some(reason), None);
            assert_eq!(
                chunks.last().unwrap().candidates[0].finish_reason.as_deref(),
                Some(expected),
                "finish_reason {reason}"
            );
        }
        // Missing finish reason defaults to STOP.
        let chunks = asm().finish(None, None);
        assert_eq!(
            chunks.last().unwrap().candidates[0].finish_reason.as_deref(),
            Some("STOP")
        );
    }

    #[test]
    fn usage_and_finish_reason_only_on_final_chunk() {
        let mut assembler = asm();
        let mut chunks = assembler.feed(text("a"));
        chunks.extend(assembler.feed(thinking("b")));
        chunks.extend(assembler.finish(Some("stop"), Some(&chat_usage(10, 5, 15))));

        let (feed_chunks, final_chunk) = (chunks[..chunks.len() - 1].to_vec(), chunks.last().unwrap());
        assert_eq!(feed_chunks.len(), 2);
        for chunk in &feed_chunks {
            assert!(chunk.usage_metadata.is_none());
            assert!(chunk.candidates[0].finish_reason.is_none());
        }
        let usage = final_chunk.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.prompt_token_count, 10);
        assert_eq!(usage.candidates_token_count, Some(5));
        assert_eq!(usage.total_token_count, Some(15));
        assert_eq!(final_chunk.candidates[0].finish_reason.as_deref(), Some("STOP"));
    }

    #[test]
    fn final_chunk_shape_empty_parts_role_model_index_extra() {
        let chunks = asm().finish(Some("stop"), Some(&chat_usage(1, 1, 2)));
        let final_chunk = chunks.last().unwrap();
        let candidate = &final_chunk.candidates[0];
        assert!(candidate.content.parts.is_empty());
        assert_eq!(candidate.content.role.as_deref(), Some("model"));
        assert_eq!(candidate.extra.get("index"), Some(&json!(0)));
        assert_eq!(candidate.citation_metadata.len(), 0);
        assert!(final_chunk.prompt_feedback.is_none());
    }

    #[test]
    fn finish_on_empty_stream_emits_only_final_chunk() {
        let chunks = asm().finish(Some("stop"), Some(&chat_usage(1, 0, 1)));
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].candidates[0].content.parts.is_empty());
        assert_eq!(chunks[0].candidates[0].finish_reason.as_deref(), Some("STOP"));
    }

    #[test]
    fn usage_falls_back_to_input_estimate_when_provider_omits() {
        let chunks = asm_with_estimate().finish(Some("stop"), None);
        let usage = chunks.last().unwrap().usage_metadata.as_ref().unwrap();
        assert_eq!(usage.prompt_token_count, 7);
        assert_eq!(usage.total_token_count, Some(7));
    }

    #[test]
    fn reasoning_usage_maps_to_thoughts_token_count() {
        let mut usage = chat_usage(10, 5, 15);
        usage.extra.insert(
            "completion_tokens_details".to_string(),
            json!({"reasoning_tokens": 5}),
        );
        let chunks = asm().finish(Some("stop"), Some(&usage));
        let mapped = chunks.last().unwrap().usage_metadata.as_ref().unwrap();
        assert_eq!(mapped.thoughts_token_count, Some(5));
    }

    #[test]
    fn provided_id_and_model_version_on_every_chunk() {
        let mut assembler =
            GeminiStreamAssembler::new("gemini-2.5-pro", Some("resp_fixed".to_string()), UsageMetadata::default());
        let mut chunks = assembler.feed(text("hi"));
        chunks.extend(assembler.finish(Some("stop"), None));
        assert!(chunks.len() >= 2);
        for chunk in &chunks {
            assert_eq!(chunk.response_id.as_deref(), Some("resp_fixed"));
            assert_eq!(chunk.model_version.as_deref(), Some("gemini-2.5-pro"));
        }
    }

    #[test]
    fn sse_frame_is_data_only_with_double_newline_and_no_done_sentinel() {
        let chunks = asm().finish(Some("stop"), Some(&chat_usage(1, 1, 2)));
        let final_chunk = chunks.last().unwrap();

        let frame = sse_frame(final_chunk);
        assert!(frame.starts_with("data: "));
        assert!(frame.ends_with("\n\n"));
        // No event name and no [DONE] sentinel anywhere.
        assert!(!frame.contains("event:"));
        assert!(!frame.contains("[DONE]"));
        // Exactly one data line: the JSON payload plus the trailing blank line.
        assert_eq!(frame.matches('\n').count(), 2);
        // The payload round-trips back to the chunk.
        let payload = &frame["data: ".len()..frame.len() - 2];
        let value: serde_json::Value = serde_json::from_str(payload).unwrap();
        assert_eq!(value, serde_json::to_value(final_chunk).unwrap());

        // Content chunks use the same data-only frame shape.
        let content_frame = sse_frame(&asm().feed(text("Hi")).remove(0));
        assert!(content_frame.starts_with("data: "));
        assert!(content_frame.ends_with("\n\n"));
        assert!(!content_frame.contains("event:"));
    }

    #[test]
    fn empty_fragments_are_ignored() {
        let mut assembler = asm();
        let chunks = assembler.feed(ChatDelta::Text {
            text: String::new(),
        });
        assert!(chunks.is_empty());
        let chunks = assembler.feed(ChatDelta::Thinking {
            thinking: String::new(),
            signature: None,
        });
        assert!(chunks.is_empty());

        let finish_chunks = assembler.finish(Some("stop"), None);
        assert_eq!(finish_chunks.len(), 1);
        assert!(finish_chunks[0].candidates[0].content.parts.is_empty());
    }

    #[test]
    fn malformed_accumulated_arguments_become_empty_object() {
        let mut assembler = asm();
        assembler.feed(tool_head(0, "c", "f"));
        assembler.feed(tool_args(0, "not json"));
        let chunks = assembler.finish(Some("tool_calls"), None);
        assert_eq!(
            chunks[0].candidates[0].content.parts[0]
                .function_call
                .as_ref()
                .unwrap()
                .args,
            json!({})
        );
    }
}
