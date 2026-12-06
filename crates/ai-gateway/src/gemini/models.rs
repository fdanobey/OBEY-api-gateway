//! Typed models for the Gemini REST v1beta wire format
//! (`generateContent` / `streamGenerateContent` front door).
//!
//! Gateway-owned protocol types mirroring the conventions of
//! [`crate::anthropic::models`] and [`crate::models::openai`]: known fields are
//! explicit, unknown fields are captured in `extra` maps via `#[serde(flatten)]`
//! and passed through, and nothing uses `deny_unknown_fields`.
//!
//! These types are wire-only: no translation or policy logic lives here.

use serde::{Deserialize, Serialize};
use serde_json::Value;

type Extra = serde_json::Map<String, Value>;

/// Generate a response id (shared by the non-streaming and streaming
/// synthesizers so both surfaces emit the same id shape).
pub fn new_response_id() -> String {
    format!("resp_{}", uuid::Uuid::new_v4())
}

// ---------------------------------------------------------------------------
// Request
// ---------------------------------------------------------------------------

/// Gemini `GenerateContentRequest` body
/// (`POST /v1beta/models/{model}:generateContent`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiRequest {
    #[serde(default)]
    pub contents: Vec<Content>,
    /// v1beta field name is `systemInstruction` (camelCase on the wire).
    #[serde(
        rename = "systemInstruction",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub system_instruction: Option<Content>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Tool>,
    #[serde(rename = "toolConfig", default, skip_serializing_if = "Option::is_none")]
    pub tool_config: Option<ToolConfig>,
    #[serde(
        rename = "generationConfig",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub generation_config: Option<GenerationConfig>,
    /// Catch-all for anything not modelled above (e.g. `safetySettings`,
    /// `cachedContent`, `labels`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// One entry of `contents[]` (`user` / `model` / `function` role plus parts).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Content {
    /// Omitted on the wire for system instructions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default)]
    pub parts: Vec<Part>,
    /// Catch-all (e.g. future per-content fields).
    #[serde(flatten)]
    pub extra: Extra,
}

/// One part of a message: a "union" object of `text`, `inlineData`,
/// `functionCall`, `functionResponse`, `thought`, `thoughtSignature` or
/// anything else Google ships later.
///
/// Known payloads are typed optional fields and everything else is preserved
/// in `extra` so unknown part kinds survive round-trips.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Part {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(rename = "inlineData", default, skip_serializing_if = "Option::is_none")]
    pub inline_data: Option<InlineData>,
    #[serde(
        rename = "functionCall",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub function_call: Option<FunctionCall>,
    #[serde(
        rename = "functionResponse",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub function_response: Option<FunctionResponse>,
    /// `true` for thought summaries.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thought: Option<bool>,
    #[serde(
        rename = "thoughtSignature",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thought_signature: Option<String>,
    /// Catch-all for unknown part kinds (e.g. `fileData`, `executableCode`,
    /// `codeExecutionResult`, `videoMetadata`) so they pass through verbatim.
    #[serde(flatten)]
    pub extra: Extra,
}

/// `inlineData`: `{"mimeType": "...", "data": "<base64>"}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InlineData {
    #[serde(rename = "mimeType")]
    pub mime_type: String,
    #[serde(default)]
    pub data: String,
    /// Catch-all.
    #[serde(flatten)]
    pub extra: Extra,
}

/// `functionCall`: `{"name": "...", "args": {...}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCall {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub args: Value,
    /// Catch-all.
    #[serde(flatten)]
    pub extra: Extra,
}

/// `functionResponse`: `{"name": "...", "response": {...}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionResponse {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub response: Value,
    /// Catch-all (e.g. `willCall`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// A `tools[]` entry: a flat declaration list under `functionDeclarations`
/// plus anything else in `extra`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "functionDeclarations", default, skip_serializing_if = "Vec::is_empty")]
    pub function_declarations: Vec<FunctionDeclaration>,
    /// Catch-all (e.g. `googleSearch`, `codeExecution`, `urlContext`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// One `functionDeclarations[]` entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionDeclaration {
    #[serde(default)]
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Parameters schema (OpenAPI style subset, v1beta allows `type`-less
    /// objects).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    /// Catch-all (e.g. `behavior`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// `toolConfig`: `{"functionCallingConfig": {"mode": "...", ...}}`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolConfig {
    #[serde(rename = "functionCallingConfig", default, skip_serializing_if = "Option::is_none")]
    pub function_calling_config: Option<FunctionCallingConfig>,
    /// Catch-all.
    #[serde(flatten)]
    pub extra: Extra,
}

/// `functionCallingConfig` mode selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FunctionCallingConfig {
    /// "AUTO" | "ANY" | "NONE" (kept as a raw string; vocabulary is a
    /// translator concern).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mode: Option<String>,
    #[serde(
        rename = "allowedFunctionNames",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub allowed_function_names: Vec<String>,
    /// Catch-all.
    #[serde(flatten)]
    pub extra: Extra,
}

/// `generationConfig` on a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(rename = "topK", default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(rename = "candidateCount", default, skip_serializing_if = "Option::is_none")]
    pub candidate_count: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop_sequences: Vec<String>,
    #[serde(rename = "responseMimeType", default, skip_serializing_if = "Option::is_none")]
    pub response_mime_type: Option<String>,
    #[serde(rename = "responseSchema", default, skip_serializing_if = "Option::is_none")]
    pub response_schema: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    /// Catch-all (e.g. `responseLogprobs`, `presencePenalty`).
    #[serde(flatten)]
    pub extra: Extra,
}

// ---------------------------------------------------------------------------
// Response
// ---------------------------------------------------------------------------

/// Gemini `GenerateContentResponse` body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiResponse {
    #[serde(default)]
    pub candidates: Vec<Candidate>,
    #[serde(
        rename = "promptFeedback",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub prompt_feedback: Option<PromptFeedback>,
    #[serde(rename = "usageMetadata", default, skip_serializing_if = "Option::is_none")]
    pub usage_metadata: Option<UsageMetadata>,
    #[serde(rename = "modelVersion", default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    #[serde(rename = "responseId", default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    /// Catch-all (e.g. `safetyFeedback`, `serverContent`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// One entry of `candidates[]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    #[serde(default)]
    pub content: Content,
    #[serde(rename = "finishReason", default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub citation_metadata: Vec<CitationMetadata>,
    #[serde(rename = "tokenCount", default, skip_serializing_if = "Option::is_none")]
    pub token_count: Option<u32>,
    /// Catch-all (e.g. `avgLogprobs`, `logprobsResult`, `safetyRatings`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// `citationMetadata` on a candidate (citations ride in `extra`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CitationMetadata {
    /// Catch-all (e.g. `citationSources[]`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// `promptFeedback` on a response (e.g. `blockReason`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromptFeedback {
    /// Catch-all (e.g. `blockReason`, `safetyRatings`).
    #[serde(flatten)]
    pub extra: Extra,
}

/// `usageMetadata` on a response or SSE chunk.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct UsageMetadata {
    #[serde(rename = "promptTokenCount", default)]
    pub prompt_token_count: u64,
    #[serde(
        rename = "candidatesTokenCount",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub candidates_token_count: Option<u64>,
    #[serde(
        rename = "thoughtsTokenCount",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub thoughts_token_count: Option<u64>,
    #[serde(
        rename = "totalTokenCount",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub total_token_count: Option<u64>,
    #[serde(
        rename = "cachedContentTokenCount",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub cached_content_token_count: Option<u64>,
    /// Catch-all (e.g. `promptTokensDetails`, `cacheTokensDetails`,
    /// `toolUsePromptTokenCount`).
    #[serde(flatten)]
    pub extra: Extra,
}

// ---------------------------------------------------------------------------
// Models.list
// ---------------------------------------------------------------------------

/// One entry of `models[]` in a `GET /v1beta/models` listing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiModel {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
 #[serde(default = "default_model_version", skip_serializing_if = "String::is_empty")]
 pub version: String,
 #[serde(rename = "displayName", default, skip_serializing_if = "Option::is_none")]
 pub display_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(
        rename = "inputTokenLimit",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub input_token_limit: Option<u64>,
    #[serde(
        rename = "outputTokenLimit",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub output_token_limit: Option<u64>,
    #[serde(
        rename = "supportedGenerationMethods",
        default,
        skip_serializing_if = "Vec::is_empty"
    )]
    pub supported_generation_methods: Vec<String>,
    /// Catch-all (e.g. `tunedModelInfo`, `safetyConfig`).
    #[serde(flatten)]
    pub extra: Extra,
}

fn default_model_version() -> String {
    String::new()
}

/// Response body of `GET /v1beta/models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiModelList {
    #[serde(default)]
    pub models: Vec<GeminiModel>,
    #[serde(rename = "nextPageToken", default, skip_serializing_if = "Option::is_none")]
    pub next_page_token: Option<String>,
    /// Catch-all.
    #[serde(flatten)]
    pub extra: Extra,
}

// ---------------------------------------------------------------------------
// SSE chunks
// ---------------------------------------------------------------------------

/// One `data:` JSON payload of a `streamGenerateContent` SSE stream.
///
/// Structurally identical to [`GeminiResponse`]; each chunk's
/// `usageMetadata` totals are cumulative (the final chunk carries the totals).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeminiSseChunk {
    #[serde(default)]
    pub candidates: Vec<Candidate>,
    #[serde(
        rename = "promptFeedback",
        default,
        skip_serializing_if = "Option::is_none"
    )
    ]
    pub prompt_feedback: Option<PromptFeedback>,
    #[serde(rename = "usageMetadata", default, skip_serializing_if = "Option::is_none")]
    pub usage_metadata: Option<UsageMetadata>,
    #[serde(rename = "modelVersion", default, skip_serializing_if = "Option::is_none")]
    pub model_version: Option<String>,
    #[serde(rename = "responseId", default, skip_serializing_if = "Option::is_none")]
    pub response_id: Option<String>,
    /// Catch-all (e.g. `serverContent`, `safetyFeedback`).
    #[serde(flatten)]
    pub extra: Extra,
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn rt<T: Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug>(
        value: &T,
    ) -> T {
        let wire = serde_json::to_value(value).unwrap();
        serde_json::from_value(wire).unwrap()
    }

    #[test]
    fn request_minimal_round_trip() {
        let req: GeminiRequest = serde_json::from_value(json!({
            "contents": [{"role": "user", "parts": [{"text": "Hello"}]}]
        }))
        .unwrap();

        assert_eq!(req.contents.len(), 1);
        assert_eq!(req.contents[0].role.as_deref(), Some("user"));
        assert_eq!(req.contents[0].parts[0].text.as_deref(), Some("Hello"));
        assert!(req.system_instruction.is_none());
        assert!(req.generation_config.is_none());
        assert_eq!(rt(&req), req);
    }

    #[test]
    fn request_full_round_trip() {
        let req: GeminiRequest = serde_json::from_value(json!({
            "systemInstruction": {"parts": [{"text": "Be terse."}]},
            "contents": [
                {"role": "user", "parts": [
                    {"text": "What is this?"},
                    {"inlineData": {"mimeType": "image/png", "data": "aGk="}}
                ]},
                {"role": "model", "parts": [
                    {"functionCall": {"name": "lookup", "args": {"q": "x"}}},
                    {"text": "Checking.", "thoughtSignature": "sig_1"}
                ]},
                {"role": "user", "parts": [
                    {"functionResponse": {"name": "lookup", "response": {"status": "ok"}}}
                ]},
                {"role": "model", "parts": [
                    {"text": "Hmm.", "thought": true}
                ]}
            ],
            "tools": [
                {"functionDeclarations": [
                    {"name": "lookup", "description": "Look things up",
                     "parameters": {"type": "object", "properties": {}}}
                ]},
                {"googleSearch": {}}
            ],
            "toolConfig": {"functionCallingConfig": {
                "mode": "ANY", "allowedFunctionNames": ["lookup"]
            }},
            "generationConfig": {
                "temperature": 0.5,
                "topP": 0.9,
                "topK": 40,
                "candidateCount": 1,
                "maxOutputTokens": 1024,
                "stopSequences": ["END", "STOP"],
                "responseMimeType": "application/json",
                "responseSchema": {"type": "object"},
                "seed": 42
            },
            "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT"}],
            "futureField": {"nested": true}
        }))
        .unwrap();

        // Spot checks on the parsed structures.
        assert_eq!(
            req.system_instruction.as_ref().and_then(|c| c.parts[0].text.clone()),
            Some("Be terse.".to_string())
        );
        // systemInstruction Content has no role on the wire.
        assert!(req.system_instruction.as_ref().unwrap().role.is_none());
        let function_call_part = &req.contents[1].parts[0];
        assert_eq!(
            function_call_part.function_call.as_ref().unwrap().name,
            "lookup"
        );
        assert_eq!(
            function_call_part.function_call.as_ref().unwrap().args,
            json!({"q": "x"})
        );
        let signature_part = &req.contents[1].parts[1];
        assert_eq!(
            signature_part.thought_signature.as_deref(),
            Some("sig_1")
        );
        let function_response_part = &req.contents[2].parts[0];
        assert_eq!(
            function_response_part
                .function_response
                .as_ref()
                .unwrap()
                .response,
            json!({"status": "ok"})
        );
        let thought_part = &req.contents[3].parts[0];
        assert_eq!(thought_part.thought, Some(true));
        assert_eq!(req.tools[1].extra.get("googleSearch"), Some(&json!({})));
        assert_eq!(
            req.tool_config.as_ref().unwrap().function_calling_config.as_ref().unwrap().mode.as_deref(),
            Some("ANY")
        );

        // Unknown top-level fields survive in extra.
        assert_eq!(req.extra.get("safetySettings").unwrap()[0]["category"], "HARM_CATEGORY_HARASSMENT");
        assert_eq!(req.extra.get("futureField"), Some(&json!({"nested": true})));

        let back = rt(&req);
        assert_eq!(back, req);
        // The unknown field must survive the round trip verbatim.
        assert_eq!(back.extra.get("futureField"), Some(&json!({"nested": true})));
    }

    #[test]
    fn part_unknown_kind_preserved() {
        let part: Part = serde_json::from_value(json!({
            "fileData": {"fileUri": "https://example.com/doc.pdf", "mimeType": "application/pdf"}
        }))
        .unwrap();

        assert!(part.text.is_none());
        assert!(part.inline_data.is_none());
        assert!(part.function_call.is_none());
        assert!(part.function_response.is_none());
        assert!(part.thought.is_none());
        assert!(part.thought_signature.is_none());
        assert!(part.extra.contains_key("fileData"));

        let back = rt(&part);
        assert_eq!(back, part);
        // Unknown part kind survives the round trip verbatim.
        assert_eq!(
            back.extra.get("fileData"),
            Some(&json!({"fileUri": "https://example.com/doc.pdf", "mimeType": "application/pdf"}))
        );
    }

    #[test]
    fn response_round_trip() {
        let resp: GeminiResponse = serde_json::from_value(json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Hello!", "thoughtSignature": "sig_1"}]
                },
                "finishReason": "STOP",
                "index": 0
            }],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 34,
                "thoughtsTokenCount": 5,
                "totalTokenCount": 51,
                "cachedContentTokenCount": 4
            },
            "modelVersion": "gemini-2.5-pro",
            "responseId": "resp_1"
        }))
        .unwrap();

        assert_eq!(resp.candidates.len(), 1);
        assert_eq!(resp.candidates[0].finish_reason.as_deref(), Some("STOP"));
        let usage = resp.usage_metadata.as_ref().unwrap();
        assert_eq!(usage.prompt_token_count, 12);
        assert_eq!(usage.candidates_token_count, Some(34));
        assert_eq!(usage.thoughts_token_count, Some(5));
        assert_eq!(usage.total_token_count, Some(51));
        assert_eq!(usage.cached_content_token_count, Some(4));
        // Candidate `index` rides in extra.
        assert_eq!(resp.candidates[0].extra.get("index"), Some(&json!(0)));

        let back = rt(&resp);
        assert_eq!(back, resp);

        let wire = serde_json::to_value(&resp).unwrap();
        assert_eq!(wire["candidates"][0]["finishReason"], "STOP");
        assert_eq!(wire["usageMetadata"]["promptTokenCount"], 12);
        assert_eq!(wire["usageMetadata"]["cachedContentTokenCount"], 4);
        assert_eq!(wire["modelVersion"], "gemini-2.5-pro");
    }

    #[test]
    fn response_minimal_defaults() {
        let resp: GeminiResponse = serde_json::from_value(json!({
            "candidates": [{
                "content": {"parts": [{"text": "hi"}]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 1, "totalTokenCount": 2}
        }))
        .unwrap();

        assert_eq!(resp.candidates[0].content.role, None);
        assert!(resp.prompt_feedback.is_none());
        assert!(resp.model_version.is_none());
        assert!(resp.response_id.is_none());
        assert_eq!(resp.usage_metadata.as_ref().unwrap().candidates_token_count, None);
    }

    #[test]
    fn usage_metadata_unknown_fields_preserved() {
        let usage: UsageMetadata = serde_json::from_value(json!({
            "promptTokenCount": 10,
            "totalTokenCount": 20,
            "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}],
            "toolUsePromptTokenCount": 3
        }))
        .unwrap();

        assert_eq!(usage.prompt_token_count, 10);
        assert_eq!(usage.total_token_count, Some(20));
        assert!(usage.extra.contains_key("promptTokensDetails"));
        assert_eq!(usage.extra.get("toolUsePromptTokenCount"), Some(&json!(3)));

        let back = rt(&usage);
        assert_eq!(back, usage);
        assert!(back.extra.contains_key("promptTokensDetails"));
    }

    #[test]
    fn sse_chunk_round_trip() {
        let chunk: GeminiSseChunk = serde_json::from_value(json!({
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": "Hel"}]},
                "index": 0
            }],
            "usageMetadata": {"promptTokenCount": 12, "totalTokenCount": 34},
            "modelVersion": "gemini-2.5-pro"
        }))
        .unwrap();

        assert_eq!(chunk.candidates[0].content.parts[0].text.as_deref(), Some("Hel"));
        assert_eq!(chunk.usage_metadata.as_ref().unwrap().total_token_count, Some(34));

        let back = rt(&chunk);
        assert_eq!(back, chunk);

        let wire = serde_json::to_value(&chunk).unwrap();
        assert_eq!(wire["usageMetadata"]["totalTokenCount"], 34);
    }

    #[test]
    fn model_list_round_trip() {
        let list: GeminiModelList = serde_json::from_value(json!({
            "models": [
                {
                    "name": "models/gemini-2.5-pro",
                    "version": "2.5",
                    "displayName": "Gemini 2.5 Pro",
                    "description": "Reasoning model.",
                    "inputTokenLimit": 1048576,
                    "outputTokenLimit": 65536,
                    "supportedGenerationMethods": [
                        "generateContent", "countTokens", "createCachedContent"
                    ]
                },
                {
                    "name": "models/text-embedding-004",
                    "supportedGenerationMethods": ["embedContent", "countContents"]
                }
            ],
            "nextPageToken": "tok_1"
        }))
        .unwrap();

        assert_eq!(list.models.len(), 2);
        assert_eq!(list.models[0].name.as_deref(), Some("models/gemini-2.5-pro"));
        assert_eq!(list.models[0].input_token_limit, Some(1048576));
        assert_eq!(list.models[0].supported_generation_methods.len(), 3);
        // `version` absent on the wire defaults to empty.
        assert_eq!(list.models[1].version, "");
        assert_eq!(list.next_page_token.as_deref(), Some("tok_1"));

        let back = rt(&list);
        assert_eq!(back, list);

        let wire = serde_json::to_value(&list).unwrap();
        assert_eq!(wire["models"][0]["supportedGenerationMethods"][0], "generateContent");
        assert_eq!(wire["nextPageToken"], "tok_1");
    }

    #[test]
    fn new_response_id_shape() {
        let id = new_response_id();
        assert!(id.starts_with("resp_"));
        assert_ne!(id, new_response_id());
    }
}
