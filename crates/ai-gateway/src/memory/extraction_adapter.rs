//! Request bodies, prompts and lenient response parsing for memory
//! extraction and consolidation calls.
//!
//! The calls themselves go through the gateway router
//! (`gateway::memory_dispatch::RoutedMemoryAdapter`), so they use the
//! configured provider authentication, failover and rate limits.

use serde::Deserialize;

use crate::memory::extractor::{
    ExtractionMessage, ExtractionMessageOrigin, ExtractionRole, MemoryExtractionProviderError,
    StructuredMemoryCandidate,
};
use crate::memory::MemoryType;

/// System prompt instructing the model to extract structured memories.
///
/// The prompt enforces a strict quality bar: only durable, reusable
/// information that would genuinely save effort in a future conversation
/// should be extracted. Transient state, task progress, and one-off details
/// are explicitly excluded to prevent noise accumulation.
const EXTRACTION_SYSTEM_PROMPT: &str = r#"You are a memory extraction assistant. Extract ONLY durable, high-value information that will be useful in future conversations with this user or on this project.

QUALITY BAR — a memory must satisfy ALL of these:
1. Durable: will remain true or relevant well beyond this conversation
2. Reusable: would save time, prevent re-explanation, or avoid repeating a mistake in a future session
3. Self-contained: fully understandable without the surrounding conversation
4. Non-obvious: not trivially re-derivable from the project's code, docs, or standard tooling

DO NOT EXTRACT:
- Transient state: current task, current bug, what you are doing right now, work in progress
- One-off questions, clarifications, or tentative ideas that were not adopted
- Code snippets, implementation details, or syntax (unless they encode a durable convention)
- Greetings, acknowledgments, status updates, or meta-conversation
- File paths, build commands, or config values that are evident from the project itself
- Anything the user is merely considering but has not committed to
- Trivial facts (e.g., "the user writes code", "the project uses Git")

Prefer extracting FEWER, higher-quality memories. When uncertain whether something is worth persisting, do NOT extract it.

Classify each memory as one of:
- "preference": Stable user preferences, habits, or conventions (e.g., "always use snake_case for Rust variables")
- "fact": Objective, durable facts about the user, project, or environment (e.g., "the project targets Rust 1.78 and uses Tokio")
- "context": Stable project context that is not obvious from the repo (e.g., "deployment runs on AWS via Terraform in the infra/ directory")
- "decision": Concrete decisions that were committed to (e.g., "chose SQLite over Postgres for the memory store to keep deployment single-binary")

Respond as a JSON array of objects with "content" and "memory_type" fields:
[{"content": "...", "memory_type": "preference"}, ...]

If nothing durable and reusable can be extracted, respond with an empty array: []

Extract only from the user's latest message(s) and the assistant's latest reply; text marked as context only is for interpretation."#;

/// System prompt for raw, strictly parsed consolidation decisions.
const CONSOLIDATION_SYSTEM_PROMPT: &str = "You are a memory consolidation assistant. Follow the user's decision schema exactly. Respond ONLY with a JSON array of merge, supersede, or keep decisions; do not extract memories or wrap the array in prose or markdown.";

/// Builds extraction and consolidation chat requests and parses their
/// responses into structured memory candidates.
pub struct GatewayExtractionAdapter;

impl GatewayExtractionAdapter {
    /// Build the outgoing request body as serde_json::Value.
    pub(crate) fn build_request_body(model: &str, messages: &[ExtractionMessage]) -> serde_json::Value {
        let consolidation = Self::is_consolidation_request(messages);
        let system_prompt = if consolidation { CONSOLIDATION_SYSTEM_PROMPT } else { EXTRACTION_SYSTEM_PROMPT };
        let mut chat_messages = Vec::with_capacity(messages.len() + 1);

        chat_messages.push(serde_json::json!({
            "role": "system",
            "content": system_prompt,
        }));

        // Conversation messages
        for msg in messages {
            let role = match msg.role {
                ExtractionRole::User => "user",
                ExtractionRole::Assistant => "assistant",
                ExtractionRole::Other => "system",
            };
            chat_messages.push(serde_json::json!({
            "role": role,
            "content": msg.content,
            }));
        }

        serde_json::json!({
            "model": model,
            "messages": chat_messages,
            "temperature": 0.1,
            "stream": false,
        })
    }

    pub(crate) fn is_consolidation_request(messages: &[ExtractionMessage]) -> bool {
        messages.len() == 1
            && messages[0].origin == ExtractionMessageOrigin::Injected
            && serde_json::from_str::<serde_json::Value>(&messages[0].content)
                .ok()
                .is_some_and(|value| value.get("entries").is_some_and(serde_json::Value::is_array)
                    && value.get("instructions").is_some_and(serde_json::Value::is_string))
    }

    /// Parse the LLM response content into structured memory candidates.
    fn parse_response(
        content: &str,
    ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        let trimmed = content.trim();

        // Strip markdown code fences if present
        let json_str = if trimmed.starts_with("```") {
            let inner = trimmed
                .trim_start_matches("```json")
                .trim_start_matches("```")
                .trim_end_matches("```")
                .trim();
            inner
        } else {
            trimmed
        };

        // Empty array or empty response = no candidates
        if json_str == "[]" || json_str.is_empty() {
            return Ok(Vec::new());
        }

        #[derive(Deserialize)]
        struct RawCandidate {
            content: String,
            memory_type: String,
        }

        // Lenient parse: models sometimes wrap the array in prose, in markdown
        // fences, in a `{"memories": [...]}` wrapper, or return a single bare
        // candidate object. Extract the first balanced JSON value from the
        // (possibly prose-wrapped) string, normalize it to an array, then
        // deserialize. On any failure, degrade to zero candidates — memory
        // extraction is best-effort/out-of-band and must never surface as a
        // provider error that could affect the user's returned completion.
        let raw_candidates: Vec<RawCandidate> = match Self::extract_candidate_array(json_str) {
            Some(array) => serde_json::from_value(array).unwrap_or_default(),
            None => Vec::new(),
        };

        if raw_candidates.is_empty() {
            // Nothing usable parsed out; skip extraction for this turn exactly
            // as the empty-array path does. Diagnostic stays at debug so the
            // scary WARN never fires for a model that returned prose/garbage.
            tracing::debug!(
                "memory extraction yielded no parseable candidates; skipping"
            );
            return Ok(Vec::new());
        }

        Ok(raw_candidates
            .into_iter()
            .filter_map(|c| {
                let memory_type = match c.memory_type.to_lowercase().as_str() {
                    "preference" => MemoryType::Preference,
                    "fact" => MemoryType::Fact,
                    "context" => MemoryType::Context,
                    "decision" => MemoryType::Decision,
                    _ => MemoryType::Fact,
                };
                Some(StructuredMemoryCandidate {
                    content: c.content,
                    memory_type,
                })
            })
            .collect())
    }

    /// Extract the first balanced top-level JSON value (array or object) from a
    /// possibly prose-wrapped string and normalize it to a JSON array suitable
    /// for `Vec<RawCandidate>`. Returns `None` when no usable value is found.
    ///
    /// Normalization: arrays pass through; `{"memories": [...]}` (or an object
    /// with exactly one array-valued member) unwraps to that array; a single
    /// candidate-shaped object (has a `content` field) is wrapped into a
    /// one-element array.
    fn extract_candidate_array(text: &str) -> Option<serde_json::Value> {
        let slice = Self::first_json_value(text)?;
        let value: serde_json::Value = serde_json::from_str(slice).ok()?;
        Self::normalize_to_array(value)
    }

    /// Return the slice of `text` spanning the first balanced JSON value
    /// (starting at the first `[` or `{`), respecting string literals and
    /// escapes so brackets inside strings are not counted.
    fn first_json_value(text: &str) -> Option<&str> {
        let bytes = text.as_bytes();
        let start = bytes.iter().position(|&b| b == b'[' || b == b'{')?;
        let open = bytes[start];
        let close = if open == b'[' { b']' } else { b'}' };

        let mut depth = 0i32;
        let mut in_string = false;
        let mut escaped = false;
        for (i, &b) in bytes.iter().enumerate().skip(start) {
            if in_string {
                if escaped {
                    escaped = false;
                } else if b == b'\\' {
                    escaped = true;
                } else if b == b'"' {
                    in_string = false;
                }
                continue;
            }
            match b {
                b'"' => in_string = true,
                x if x == open => depth += 1,
                x if x == close => {
                    depth -= 1;
                    if depth == 0 {
                        return text.get(start..=i);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Normalize a parsed JSON value into a `Vec<RawCandidate>`-shaped array.
    fn normalize_to_array(value: serde_json::Value) -> Option<serde_json::Value> {
        match value {
            serde_json::Value::Array(_) => Some(value),
            serde_json::Value::Object(map) => {
                // Known wrapper key first.
                if let Some(arr @ serde_json::Value::Array(_)) = map.get("memories") {
                    return Some(arr.clone());
                }
                // Fall back to the sole array-valued member, if exactly one.
                let array_values: Vec<&serde_json::Value> =
                    map.values().filter(|v| v.is_array()).collect();
                if array_values.len() == 1 {
                    return Some(array_values[0].clone());
                }
                // A single candidate-shaped object -> wrap into one-element array.
                if map.contains_key("content") {
                    return Some(serde_json::Value::Array(vec![serde_json::Value::Object(
                        map,
                    )]));
                }
                None
            }
            _ => None,
        }
    }
    pub(crate) fn parse_provider_payload(response_json: &serde_json::Value, consolidation: bool) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
        let content = response_json
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("message"))
            .and_then(|message| message.get("content"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or("");
        if consolidation {
            Ok(vec![StructuredMemoryCandidate {
                content: content.to_owned(),
                memory_type: MemoryType::Fact,
            }])
        } else {
            Self::parse_response(content)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_response_prose_wrapped_array_extracts_candidates() {
        let input = "Here are the memories:\n[{\"content\":\"uses snake_case\",\"memory_type\":\"preference\"}]\nDone.";
        let candidates = GatewayExtractionAdapter::parse_response(input).expect("ok");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, "uses snake_case");
        assert_eq!(candidates[0].memory_type, MemoryType::Preference);
    }

    #[test]
    fn parse_response_single_object_is_wrapped() {
        // Reproduces "invalid type: map, expected a sequence": a bare object.
        let input = "{\"content\":\"targets Rust 1.78\",\"memory_type\":\"fact\"}";
        let candidates = GatewayExtractionAdapter::parse_response(input).expect("ok");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, "targets Rust 1.78");
        assert_eq!(candidates[0].memory_type, MemoryType::Fact);
    }

    #[test]
    fn parse_response_wrapper_key_is_unwrapped() {
        let input =
            "{\"memories\":[{\"content\":\"deploys via Terraform\",\"memory_type\":\"context\"}]}";
        let candidates = GatewayExtractionAdapter::parse_response(input).expect("ok");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, "deploys via Terraform");
        assert_eq!(candidates[0].memory_type, MemoryType::Context);
    }

    #[test]
    fn parse_response_unparseable_prose_returns_empty() {
        // Reproduces "expected value at line 1 column 1": pure prose, no JSON.
        let input = "I could not find anything worth saving.";
        let candidates = GatewayExtractionAdapter::parse_response(input)
            .expect("unparseable output degrades to Ok(empty), not Err");
        assert!(candidates.is_empty());
    }

    fn consolidation_messages() -> Vec<ExtractionMessage> {
        vec![ExtractionMessage::injected(
            ExtractionRole::User,
            serde_json::json!({
                "entries": [{"id": "00000000-0000-0000-0000-000000000001", "content": "a"}],
                "instructions": "decide"
            })
            .to_string(),
        )]
    }

    fn extraction_messages() -> Vec<ExtractionMessage> {
        vec![
            ExtractionMessage::caller(ExtractionRole::User, "hello"),
            ExtractionMessage::caller(ExtractionRole::Assistant, "hi"),
        ]
    }

    fn provider_payload(content: &str) -> serde_json::Value {
        serde_json::json!({ "choices": [{ "message": { "content": content } }] })
    }

    #[test]
    fn consolidation_request_detection_requires_injected_entries_payload() {
        assert!(GatewayExtractionAdapter::is_consolidation_request(
            &consolidation_messages()
        ));
        // Caller-origin conversation is never treated as consolidation even
        // when its text happens to parse as an entries payload.
        let caller_entries = vec![ExtractionMessage::caller(
            ExtractionRole::User,
            consolidation_messages()[0].content.clone(),
        )];
        assert!(!GatewayExtractionAdapter::is_consolidation_request(&caller_entries));
        assert!(!GatewayExtractionAdapter::is_consolidation_request(&extraction_messages()));
    }

    #[test]
    fn consolidation_payload_returns_raw_decision_text() {
        // A canned provider response carrying strict decision JSON must come
        // back verbatim as one candidate so parse_decisions sees the raw text
        // (candidate {content, memory_type} parsing is bypassed).
        let raw = "[{\"action\":\"keep\",\"id\":\"00000000-0000-0000-0000-000000000001\"}]";
        let candidates = GatewayExtractionAdapter::parse_provider_payload(
            &provider_payload(raw),
            true,
        )
        .expect("consolidation payload parses");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, raw);
    }

    #[test]
    fn consolidation_payload_prose_wrapped_decision_text_is_preserved() {
        let raw = "Decisions:\n[{\"action\":\"keep\",\"id\":\"00000000-0000-0000-0000-000000000001\"}]";
        let candidates = GatewayExtractionAdapter::parse_provider_payload(
            &provider_payload(raw),
            true,
        )
        .expect("consolidation payload parses");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, raw);
    }

    #[test]
    fn extraction_payload_keeps_candidate_parsing() {
        let raw = "[{\"content\":\"uses snake_case\",\"memory_type\":\"preference\"}]";
        let candidates = GatewayExtractionAdapter::parse_provider_payload(
            &provider_payload(raw),
            false,
        )
        .expect("extraction payload parses");
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].content, "uses snake_case");
        assert_eq!(candidates[0].memory_type, MemoryType::Preference);
    }

    #[test]
    fn build_request_body_selects_prompt_by_request_kind() {
        let consolidation = GatewayExtractionAdapter::build_request_body(
            "model",
            &consolidation_messages(),
        );
        assert_eq!(
            consolidation["messages"][0]["content"],
            CONSOLIDATION_SYSTEM_PROMPT
        );
        assert_eq!(consolidation["messages"].as_array().unwrap().len(), 2);

        let extraction =
            GatewayExtractionAdapter::build_request_body("model", &extraction_messages());
        assert_eq!(
            extraction["messages"][0]["content"],
            EXTRACTION_SYSTEM_PROMPT
        );
        assert_eq!(extraction["messages"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn extraction_prompt_limits_extraction_to_the_latest_turn() {
        assert!(EXTRACTION_SYSTEM_PROMPT.starts_with("You are a memory extraction assistant."));
        assert!(EXTRACTION_SYSTEM_PROMPT.contains("QUALITY BAR"));
        assert!(EXTRACTION_SYSTEM_PROMPT.ends_with(
            "Extract only from the user's latest message(s) and the assistant's latest reply; text marked as context only is for interpretation."
        ));
        // The context-only prior assistant message keeps its assistant role.
        let body = GatewayExtractionAdapter::build_request_body(
            "model",
            &[
                crate::memory::extractor::ExtractionMessage::injected(
                    ExtractionRole::Assistant,
                    "[Context only — do not extract]\nWhich database?",
                ),
                ExtractionMessage::caller(ExtractionRole::User, "Use SQLite"),
                ExtractionMessage::caller(ExtractionRole::Assistant, "Done"),
            ],
        );
        assert_eq!(body["messages"][1]["role"], "assistant");
        assert_eq!(body["stream"], false);
    }
}
