//! Gemini GenerateContent → Chat Completions request translation.
//!
//! Converts a [`GeminiRequest`] into an [`OpenAIRequest`] for downstream
//! provider dispatch, mirroring the conventions of
//! [`crate::anthropic::translate_request`] (front door → Chat Completions).
//!
//! Translation rules (spec Requirements 1.1, 1.3, 4.1-4.3):
//!
//! - `systemInstruction` → a single **leading** `system` message (part texts
//! joined with `\n`).
//! - `contents` → messages: `user` → `user`, `model` → `assistant`;
//! `functionResponse` parts become `tool`-role messages, remaining parts
//! accumulate into one same-role message carrying `tool_calls` when
//! `functionCall` parts were present; the assistant message (with
//! `tool_calls`) is emitted *before* the `tool` messages it spawned.
//! - `inlineData` parts → `image_url` content parts
//! (`data:<mime>;base64,<data>` URLs).
//! - `generationConfig` subset: `temperature`, `maxOutputTokens` →
//! `max_tokens`, `topP` → `top_p`, `stopSequences` → `stop`, `seed`,
//! `responseMimeType` + `responseSchema` → `response_format`,
//! `thinkingConfig` → the `extra["thinking"]` shape
//! [`crate::reasoning_compat::normalize::read_client_spec`] parses.
//! `topK` rides `extra["top_k"]` only (no chat-core carrier) and is dropped
//! by per-provider sanitize on non-Gemini upstreams.
//! - `tools[].functionDeclarations` → nested OpenAI
//! `tools[].function{name, description, parameters}`.
//! - `toolConfig.functionCallingConfig` → `tool_choice`: `AUTO` → `auto`,
//! `ANY` → `required`, `NONE` → `none`; a single `allowedFunctionNames`
//! entry becomes a named tool choice; multiple entries degrade to
//! `required` (Chat Completions has no allow-list union) with a
//! `tracing::debug!` note.
//! - `thought` parts and `thoughtSignature`-bearing parts are preserved
//! verbatim as Anthropic-family `thinking` carrier content blocks — the
//! convention [`crate::reasoning_compat::detect`] scans for; strip/preserve
//! policy is applied per attempt downstream by
//! [`crate::reasoning_compat::policy`].
//! - built-in tools (`googleSearch`, `googleSearchRetrieval`,
//! `codeExecution`, `urlContext`, `fileSearch`, `computerUse`, `Maps`),
//! `fileData` parts, `candidateCount > 1`, non-`TEXT` `responseModalities`,
//! unsupported `responseMimeType`, `safetySettings`, `cachedContent`,
//! `responseLogprobs` and `logprobs` are rejected pre-dispatch with a
//! field-naming message (mapped by the handler to 400
//! `INVALID_ARGUMENT`).
//!
//! Pure function module: no HTTP, no async, no state, no clock.

use serde_json::{json, Map, Value};

use crate::gemini::models::{
    FunctionCallingConfig, GeminiRequest, GenerationConfig, InlineData, Part,
};
use crate::models::openai::{Message, OpenAIRequest};

/// Built-in tool keys rejected pre-dispatch (no Chat Completions carrier and
/// no upstream the gateway routes to honors them).
const BUILT_IN_TOOL_KEYS: [&str; 7] = [
    "googleSearch",
    "googleSearchRetrieval",
    "codeExecution",
    "urlContext",
    "fileSearch",
    "computerUse",
    "Maps",
];

/// Translate a Gemini GenerateContent request into a Chat Completions
/// request. The `model` field is left empty: the handler overwrites it with
/// the resolved model group before dispatch (same convention as
/// [`crate::anthropic::translate_request::translate`]). The inverse
/// direction is [`translate_chat_to_gemini`].
///
/// # Errors
///
/// Returns a field-naming message for everything rejected pre-dispatch
/// (pattern `X is not supported`):
/// - built-in tool keys in `tools[]`
/// - `fileData` parts
/// - `candidateCount` > 1
/// - `responseModalities` not exactly `["TEXT"]`
/// - `responseMimeType` other than `text/plain` / `application/json`
/// - `safetySettings`, `cachedContent`, `responseLogprobs`, `logprobs`
pub fn translate(req: &GeminiRequest) -> Result<OpenAIRequest, String> {
    reject_unsupported(req)?;

    let mut messages = Vec::new();

    if let Some(system) = &req.system_instruction {
        let text = system_text(system.parts.as_slice());
        if !text.is_empty() {
            messages.push(Message {
                role: "system".to_string(),
                content: Value::String(text),
                extra: Map::new(),
            });
        }
    }

    for content in &req.contents {
        translate_content(content, &mut messages);
    }

    let mut extra = Map::new();

    if let Some(config) = &req.generation_config {
        translate_generation_config(config, &mut extra);
    }

    if req
        .tools
        .iter()
        .any(|tool| !tool.function_declarations.is_empty())
    {
        extra.insert("tools".to_string(), json!(translate_tools(&req.tools)));
    }

if let Some(choice) = req
.tool_config
.as_ref()
.and_then(|config| config.function_calling_config.as_ref())
{
translate_tool_choice(choice, &mut extra);
}

// Unknown top-level fields are not copied into `extra`: they ride the
// stashed verbatim body on the passthrough path, not the chat request.

Ok(OpenAIRequest {
        model: String::new(),
        messages,
        stream: false,
        temperature: req
            .generation_config
            .as_ref()
            .and_then(|config| config.temperature),
        // models.rs has no serde rename for `maxOutputTokens` (it lands in
        // `extra` as the wire key), so read both spellings.
        max_tokens: req.generation_config.as_ref().and_then(|config| {
            let from_extra = config
                .extra
                .get("maxOutputTokens")
                .and_then(Value::as_u64)
                .map(|tokens| tokens as u32);
            config.max_output_tokens.or(from_extra)
        }),
        extra,
    })
}

/// Reject unsupported capabilities before any translation side effects.
///
/// Order mirrors [`crate::anthropic::translate_request`]: request-level
/// extras first, then tools, then part kinds, then `generationConfig`, so
/// rejections are deterministic regardless of what else the body carries.
fn reject_unsupported(req: &GeminiRequest) -> Result<(), String> {
    for key in ["safetySettings", "cachedContent"] {
        if req.extra.contains_key(key) {
            return Err(format!("{key} is not supported"));
        }
    }

    if let Some(modalities) = req.extra.get("responseModalities").and_then(Value::as_array) {
        let text_only = modalities.len() == 1 && modalities[0].as_str() == Some("TEXT");
        if !modalities.is_empty() && !text_only {
            return Err("responseModalities is not supported".to_string());
        }
    }

    for tool in &req.tools {
        for key in BUILT_IN_TOOL_KEYS {
            if tool.extra.contains_key(key) {
                return Err(format!("tool '{key}' is not supported"));
            }
        }
    }

    for content in &req.contents {
        for part in &content.parts {
            if part.extra.contains_key("fileData") {
                return Err("fileData is not supported".to_string());
            }
        }
    }

    if let Some(config) = &req.generation_config {
        if let Some(candidate_count) = config.candidate_count {
            if candidate_count > 1 {
                return Err("candidateCount is not supported".to_string());
            }
        }

        if let Some(mime) = &config.response_mime_type {
            if mime != "text/plain" && mime != "application/json" {
                return Err(format!("responseMimeType '{mime}' is not supported"));
            }
        }

        for key in ["responseLogprobs", "logprobs"] {
            if config.extra.contains_key(key) {
                return Err(format!("{key} is not supported"));
            }
        }
    }

    Ok(())
}

/// Join `systemInstruction` part texts into one system message text.
fn system_text(parts: &[Part]) -> String {
    parts
        .iter()
        .filter_map(|part| part.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Translate one `contents[]` entry, appending one or more chat messages.
///
/// `functionResponse` parts become `tool`-role messages; remaining parts
/// (`text`, `inlineData`, `thought`, `thoughtSignature`) accumulate into
/// one same-role message carrying `tool_calls` when `functionCall` parts
/// were present. The assistant message (with `tool_calls`) is emitted
/// *before* the `tool` messages it spawned, preserving the chat invariant
/// that `tool` messages directly follow the assistant `tool_calls` message.
fn translate_content(content: &crate::gemini::models::Content, out: &mut Vec<Message>) {
    let role = match content.role.as_deref() {
        Some("model") => "assistant",
        _ => "user",
    };

    let mut parts: Vec<Value> = Vec::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    let mut tool_messages: Vec<Message> = Vec::new();
    let mut call_seq: u64 = 0;

    for part in &content.parts {
        if let Some(call) = &part.function_call {
            tool_calls.push(json!({
                "id": format!("call_{}", call_seq),
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.args.to_string(),
                },
            }));
            call_seq += 1;
        } else if let Some(response) = &part.function_response {
            tool_messages.push(tool_message(&response.name, &response.response));
        } else if part.thought.unwrap_or(false) {
            if let Some(text) = &part.text {
                let mut block = json!({
                    "type": "thinking",
                    "thinking": text,
                });
                if let Some(signature) = &part.thought_signature {
                    block
                        .as_object_mut()
                        .expect("json! object")
                        .insert("signature".to_string(), json!(signature));
                }
                parts.push(block);
            }
        } else {
            if let Some(signature) = &part.thought_signature {
                parts.push(json!({
                    "type": "thinking",
                    "thinking": signature,
                    "signature": signature,
                }));
            }
            if let Some(inline) = &part.inline_data {
                parts.push(image_part(inline));
            } else if let Some(text) = &part.text {
                parts.push(json!({ "type": "text", "text": text }));
            }
        }
    }

    if !parts.is_empty() || !tool_calls.is_empty() {
        let mut extra = Map::new();
        if !tool_calls.is_empty() {
            extra.insert("tool_calls".to_string(), Value::Array(tool_calls));
        }
        let content_value = if parts.is_empty() {
            Value::Null
        } else {
            Value::Array(parts)
        };
        out.push(Message {
            role: role.to_string(),
            content: content_value,
            extra,
        });
    }

    out.append(&mut tool_messages);
}

/// Build the `tool`-role message for one `functionResponse` part.
///
/// The Gemini wire format has no call ids; the response name matches the
/// `functionCall` name on the replayed turn, so it is used as both the tool
/// call id and the message `name`. The `response` object is passed through
/// verbatim as JSON content (string when the caller sent a bare string).
fn tool_message(name: &str, response: &Value) -> Message {
    let content = match response {
        Value::String(text) => Value::String(text.clone()),
        other => other.clone(),
    };
    let mut extra = Map::new();
    extra.insert("tool_call_id".to_string(), json!(name));
    extra.insert("name".to_string(), json!(name));
    Message {
        role: "tool".to_string(),
        content,
        extra,
    }
}

/// Translate an `inlineData` part into a chat `image_url` content part:
/// `data:<mime_type>;base64,<data>`.
fn image_part(inline: &InlineData) -> Value {
    let url = format!(
        "data:{};base64,{}",
        inline.mime_type, inline.data
    );
    json!({ "type": "image_url", "image_url": { "url": url } })
}

/// `generationConfig` subset → chat request parameters.
///
/// `topK` rides `extra["top_k"]` only (no chat-core carrier); per-provider
/// sanitize drops it for non-Gemini upstreams. `thinkingConfig` is emitted
/// into `extra["thinking"]` in exactly the shape
/// [`crate::reasoning_compat::normalize::read_client_spec`] reads.
fn translate_generation_config(config: &GenerationConfig, extra: &mut Map<String, Value>) {
    // models.rs has no serde renames for `topP` / `maxOutputTokens` /
    // `stopSequences` (they land in `extra` as the wire keys), so the raw
    // wire values are preferred and the typed fields act as fallbacks for
    // snake_case spellings.
    let top_p = config
        .extra
        .get("topP")
        .cloned()
        .or_else(|| config.top_p.map(|value| json!(value)));
    if let Some(top_p) = top_p {
        extra.insert("top_p".to_string(), top_p);
    }

    if let Some(top_k) = config.top_k {
        extra.insert("top_k".to_string(), json!(top_k));
    }

    let stop_sequences: Vec<String> = if config.stop_sequences.is_empty() {
        config
            .extra
            .get("stopSequences")
            .and_then(Value::as_array)
            .map(|values| {
                values
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    } else {
        config.stop_sequences.clone()
    };
    if !stop_sequences.is_empty() {
        extra.insert("stop".to_string(), json!(stop_sequences));
    }

    if let Some(seed) = config.seed {
        extra.insert("seed".to_string(), json!(seed));
    }

    if let Some(mime) = &config.response_mime_type {
        if mime == "application/json" {
            let value = match &config.response_schema {
                Some(schema) => json!({ "type": "json_schema", "json_schema": schema }),
                None => json!({ "type": "json_object" }),
            };
            extra.insert("response_format".to_string(), value);
        }
    }

    if let Some(thinking) = config.extra.get("thinkingConfig") {
        if let Some(value) = thinking_param(thinking) {
            extra.insert("thinking".to_string(), value);
        }
    }

    for (key, value) in &config.extra {
        if key == "thinkingConfig" {
            continue;
        }
        extra.insert(key.clone(), value.clone());
    }
}

/// `thinkingConfig` → the `extra["thinking"]` shape
/// [`crate::reasoning_compat::normalize::read_client_spec`] parses.
/// `includeThoughts: false` (or absent) emits nothing (no-injection rule);
/// `include_thoughts` modeless configs emit `adaptive` (an effort-free
/// request that reasoning-capable targets may satisfy).
fn thinking_param(config: &Value) -> Option<Value> {
    let include = match config.get("includeThoughts") {
        Some(Value::Bool(include)) => *include,
        _ => match config.get("thinkingBudget") {
            Some(Value::Number(budget)) => {
                return Some(json!({
                    "type": "enabled",
                    "budget_tokens": budget,
                }));
            }
            _ => false,
        },
    };
    if !include {
        return None;
    }
    match config.get("thinkingBudget") {
        Some(Value::Number(budget)) => Some(json!({
            "type": "enabled",
            "budget_tokens": budget,
        })),
        _ => Some(json!({ "type": "adaptive" })),
    }
}

/// `tools[].functionDeclarations` → nested OpenAI `tools[].function`
/// entries. Tools without declarations (rejected built-ins aside — none
/// reach here) contribute nothing.
fn translate_tools(tools: &[crate::gemini::models::Tool]) -> Vec<Value> {
    tools
        .iter()
        .flat_map(|tool| tool.function_declarations.iter())
        .map(|declaration| {
            json!({
                "type": "function",
                "function": {
                    "name": declaration.name,
                    "description": declaration.description.clone().unwrap_or_default(),
                    "parameters": declaration.parameters.clone().unwrap_or(json!({ "type": "object" })),
                },
            })
        })
        .collect()
}

/// Chat extras consumed by [`translate_chat_to_gemini`] and its helpers
/// (re-emitted under Gemini shapes or rejected), so their chat spellings
/// must not pass through to (or overwrite) the Gemini body.
const CONSUMED_CHAT_KEYS: [&str; 10] = [
    "n",
    "logprobs",
    "tools",
    "tool_choice",
    "top_p",
    "top_k",
    "stop",
    "seed",
    "response_format",
    "thinking",
];

/// Translate a Chat Completions request into a Gemini GenerateContent
/// request (inverse of [`translate`]). The `model` rides the URL, so no
/// model field is set on the result.
///
/// # Errors
///
/// Returns a field-naming message for chat features Gemini cannot
/// represent: `n > 1` and `logprobs`.
pub fn translate_chat_to_gemini(request: &OpenAIRequest) -> Result<GeminiRequest, String> {
    reject_chat_unsupported(request)?;

    let mut body = Map::new();

    let mut system_parts: Vec<Value> = Vec::new();
    let mut contents: Vec<Value> = Vec::new();

    for message in &request.messages {
        match message.role.as_str() {
            "system" => system_parts.append(&mut chat_message_parts(
                message,
                &["text"],
            )),
            _ => contents.append(&mut chat_content(message)),
        }
    }

    if !system_parts.is_empty() {
        body.insert(
            "systemInstruction".to_string(),
            json!({ "parts": system_parts }),
        );
    }
    if !contents.is_empty() {
        body.insert("contents".to_string(), Value::Array(contents));
    }

    translate_chat_tools(request, &mut body);
    translate_chat_tool_choice(request, &mut body);
    translate_chat_sampling(request, &mut body);

    // Pass remaining unknown fields through (minus the consumed keys).
    for (key, value) in &request.extra {
        if CONSUMED_CHAT_KEYS.contains(&key.as_str()) {
            continue;
        }
        body.insert(key.clone(), value.clone());
    }

    serde_json::from_value(Value::Object(body))
        .map_err(|error| format!("gemini translation failed: {error}"))
}

/// Reject chat features Gemini cannot represent before any translation
/// side effects: `n > 1` and `logprobs` (non-`1` `n` and `true`-ish
/// `logprobs` values are read leniently — only presence is required for
/// `logprobs`).
fn reject_chat_unsupported(request: &OpenAIRequest) -> Result<(), String> {
    let n = request
        .extra
        .get("n")
        .and_then(Value::as_u64)
        .or_else(|| request
            .extra
            .get("n")
            .and_then(Value::as_i64)
            .map(|value| value.unsigned_abs() as u64))
        .unwrap_or(1);
    if n > 1 {
        return Err("n is not supported".to_string());
    }

    if request.extra.contains_key("logprobs") {
        return Err("logprobs is not supported".to_string());
    }

    Ok(())
}

/// Flatten one chat message into Gemini `contents` entries: `tool` → a
/// `functionResponse` Content; `assistant` → a model Content (text parts
/// plus `functionCall` parts from `tool_calls`); otherwise a user Content.
fn chat_content(message: &Message) -> Vec<Value> {
    if message.role == "tool" {
        return chat_tool_response(message);
    }
    let role = if message.role == "assistant" { "model" } else { "user" };
    let mut parts = chat_message_parts(message, &[]);
    if role == "model" {
        chat_tool_calls(message, &mut parts);
    }
    if parts.is_empty() {
        return Vec::new();
    }
    vec![json!({ "role": role, "parts": parts })]
}

/// Collect the translatable content parts of one chat message: text
/// (string or text blocks), `image_url` data URLs, thinking carrier
/// blocks, `reasoning_content` strings and (when `extra_keys` includes
/// `"text"`) system text. Empty for `tool` messages (their payload rides
/// `functionResponse` parts built by the caller).
fn chat_message_parts(message: &Message, extra_keys: &[&str]) -> Vec<Value> {
    let mut parts: Vec<Value> = Vec::new();

    if let Some(reasoning) = message
        .extra
        .get("reasoning_content")
        .and_then(Value::as_str)
    {
        parts.push(json!({ "text": reasoning, "thought": true }));
    }

    if extra_keys.contains(&"text") || !matches!(message.role.as_str(), "system") {
        if let Value::String(text) = &message.content {
            if !text.is_empty() {
                parts.push(json!({ "text": text }));
            }
        }
    }

    if let Value::Array(blocks) = &message.content {
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        parts.push(json!({ "text": text }));
                    }
                }
                Some("image_url") => {
                    if let Some(url) = block
                        .get("image_url")
                        .and_then(|image| image.get("url"))
                        .and_then(Value::as_str)
                    {
                        if let Some(inline) = data_url_to_inline_data(url) {
                            parts.push(json!({ "inlineData": inline }));
                        }
                    }
                }
                Some("thinking") => {
                    if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                        let mut part = json!({ "text": text, "thought": true });
                        if let Some(signature) = block.get("signature").and_then(Value::as_str) {
                            part.as_object_mut()
                                .expect("json! object")
                                .insert("thoughtSignature".to_string(), json!(signature));
                        }
                        parts.push(part);
                    }
                }
                _ => {}
            }
        }
    }

    parts
}

/// `tool_calls` extras → `functionCall` parts (appended to `parts`).
fn chat_tool_calls(message: &Message, parts: &mut Vec<Value>) {
    if let Some(calls) = message.extra.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let name = call
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            let args = call
                .pointer("/function/arguments")
                .and_then(Value::as_str)
                .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                .unwrap_or_else(|| json!({}));
            parts.push(json!({ "functionCall": { "name": name, "args": args } }));
        }
    }
}

/// Build the `functionResponse` Content for one `tool`-role message.
fn chat_tool_response(message: &Message) -> Vec<Value> {
    let name = message
        .extra
        .get("name")
        .or_else(|| message.extra.get("tool_call_id"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let response = match &message.content {
        Value::Null => json!({}),
        other => other.clone(),
    };
    if name.is_empty() {
        Vec::new()
    } else {
        vec![json!({
            "role": "user",
            "parts": [{ "functionResponse": { "name": name, "response": response } }],
        })]
    }
}

/// `data:<mime>;base64,<data>` → `inlineData` object.
fn data_url_to_inline_data(url: &str) -> Option<Value> {
    let rest = url.strip_prefix("data:")?;
    let (mime, data) = rest.split_once(";base64,")?;
    if mime.is_empty() || data.is_empty() {
        return None;
    }
    Some(json!({ "mimeType": mime, "data": data }))
}

/// `tools` extra → `tools: [{ "functionDeclarations": [...] }]` (all
/// declarations flatten into one entry, matching how `translate` reads
/// them back).
fn translate_chat_tools(request: &OpenAIRequest, body: &mut Map<String, Value>) {
    let Some(tools) = request.extra.get("tools").and_then(Value::as_array) else {
        return;
    };
    let declarations: Vec<Value> = tools
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name").and_then(Value::as_str)?;
            let mut declaration = Map::new();
            declaration.insert("name".to_string(), json!(name));
            if let Some(description) = function.get("description").and_then(Value::as_str) {
                declaration.insert("description".to_string(), json!(description));
            }
            if let Some(parameters) = function.get("parameters") {
                declaration.insert("parameters".to_string(), parameters.clone());
            }
            Some(Value::Object(declaration))
        })
        .collect();
    if !declarations.is_empty() {
        body.insert(
            "tools".to_string(),
            json!([{ "functionDeclarations": declarations }]),
        );
    }
}

/// `tool_choice` extra → `toolConfig.functionCallingConfig`.
fn translate_chat_tool_choice(request: &OpenAIRequest, body: &mut Map<String, Value>) {
    let Some(choice) = request.extra.get("tool_choice") else {
        return;
    };
    let mut config = Map::new();
    match choice {
        Value::String(mode) => match mode.as_str() {
            "required" => {
                config.insert("mode".to_string(), json!("ANY"));
            }
            "none" => {
                config.insert("mode".to_string(), json!("NONE"));
            }
            _ => {
                config.insert("mode".to_string(), json!("AUTO"));
            }
        },
        Value::Object(_) => {
            let name = choice
                .pointer("/function/name")
                .and_then(Value::as_str)
                .unwrap_or_default();
            if !name.is_empty() {
                config.insert("mode".to_string(), json!("ANY"));
                config.insert("allowedFunctionNames".to_string(), json!([name]));
            }
        }
        _ => {}
    }
    if !config.is_empty() {
        body.insert(
            "toolConfig".to_string(),
            json!({ "functionCallingConfig": Value::Object(config) }),
        );
    }
}

/// Sampling and response-format extras → `generationConfig` (built as a
/// serde_json Map and deserialized into [`GenerationConfig`], mirroring
/// how `translate` reads the typed fields back; the struct's serde
/// renames are camelCase). `thinking` extra → `thinkingConfig`.
fn translate_chat_sampling(request: &OpenAIRequest, body: &mut Map<String, Value>) {
    let mut config = Map::new();

    if let Some(temperature) = request.temperature {
        config.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(max_tokens) = request.max_tokens {
        config.insert("maxOutputTokens".to_string(), json!(max_tokens));
    }
    for (source, target) in [
        ("top_p", "topP"),
        ("top_k", "topK"),
        ("stop", "stopSequences"),
        ("seed", "seed"),
    ] {
        if let Some(value) = request.extra.get(source) {
            config.insert(target.to_string(), value.clone());
        }
    }
    if let Some(thinking) = translate_chat_thinking(request) {
        config.insert("thinkingConfig".to_string(), thinking);
    }

    let Some(format) = request.extra.get("response_format") else {
        insert_generation_config(body, &config);
        return;
    };
    let mime = format.get("type").and_then(Value::as_str);
    match mime {
        Some("json_object") => {
            config.insert("responseMimeType".to_string(), json!("application/json"));
        }
        Some("json_schema") => {
            config.insert("responseMimeType".to_string(), json!("application/json"));
            if let Some(schema) = format.pointer("/json_schema/schema") {
                config.insert("responseSchema".to_string(), schema.clone());
            } else if let Some(schema) = format.get("json_schema") {
                config.insert("responseSchema".to_string(), schema.clone());
            }
        }
        _ => {}
    }

    insert_generation_config(body, &config);
}

/// `response_format` and `thinking` handling shares the generationConfig
/// insertion (single call site keeps the unknown-field pass-through of
/// `translate_chat_to_gemini` last).
fn insert_generation_config(body: &mut Map<String, Value>, config: &Map<String, Value>) {
    if !config.is_empty() {
        body.insert("generationConfig".to_string(), Value::Object(config.clone()));
    }
}

/// `thinking` extra → `thinkingConfig` value.
fn translate_chat_thinking(request: &OpenAIRequest) -> Option<Value> {
    let thinking = request.extra.get("thinking")?;
    let thinking_type = thinking.get("type").and_then(Value::as_str);
    match thinking_type {
        Some("enabled") => {
            let mut config = Map::new();
            config.insert("includeThoughts".to_string(), json!(true));
            if let Some(budget) = thinking.get("budget_tokens").and_then(Value::as_u64) {
                config.insert("thinkingBudget".to_string(), json!(budget));
            }
            Some(Value::Object(config))
        }
        Some("adaptive") => Some(json!({ "includeThoughts": true })),
        _ => None,
    }
}

/// `toolConfig.functionCallingConfig` → `tool_choice`.
///
/// `AUTO` → `auto`, `ANY` → `required`, `NONE` → `none`; a single
/// `allowedFunctionNames` entry becomes a named tool choice; multiple
/// entries degrade to `required` (Chat Completions has no allow-list
/// union — the client's non-deterministic pick among allowed tools widens
/// to "some allowed tool") with a `tracing::debug!` note.
fn translate_tool_choice(config: &FunctionCallingConfig, extra: &mut Map<String, Value>) {
    let mode = config.mode.as_deref().unwrap_or("AUTO");
    let value = match mode {
        "ANY" => json!("required"),
        "NONE" => json!("none"),
        _ => json!("auto"),
    };
    extra.insert("tool_choice".to_string(), value);

    if config.allowed_function_names.is_empty() {
        return;
    }

    if config.allowed_function_names.len() == 1 {
        extra.insert(
            "tool_choice".to_string(),
            json!({
                "type": "function",
                "function": { "name": config.allowed_function_names[0] },
            }),
        );
        return;
    }

    tracing::debug!(
        allowed = ?config.allowed_function_names,
        "tool_config.allowedFunctionNames with multiple entries has no Chat Completions \
         allow-list union; degrading tool_choice to 'required'"
    );
    extra.insert("tool_choice".to_string(), json!("required"));
}

#[cfg(test)]
mod tests {
    use serde_json::{json, Value};

    use super::translate;
    use crate::gemini::models::GeminiRequest;
use crate::models::openai::OpenAIRequest;

    fn parse(body: Value) -> GeminiRequest {
        serde_json::from_value(body).expect("valid GeminiRequest")
    }

    fn ok(body: Value) -> crate::models::openai::OpenAIRequest {
        translate(&parse(body)).expect("translation succeeds")
    }

    fn err(body: Value) -> String {
        translate(&parse(body)).expect_err("translation rejected")
    }

    fn contents(parts: Value) -> Value {
        json!({ "contents": [{ "role": "user", "parts": parts }] })
    }

    #[test]
    fn system_text_becomes_strictly_first_system_message() {
        let req = ok(json!({
            "systemInstruction": { "parts": [{ "text": "Be terse." }] },
            "contents": [{ "role": "user", "parts": [{ "text": "Hello" }] }],
        }));
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, json!("Be terse."));
        assert_eq!(req.messages[1].role, "user");
        assert_eq!(
            req.messages[1].content,
            json!([{ "type": "text", "text": "Hello" }])
        );
    }

    #[test]
    fn system_parts_join_into_single_leading_system_message() {
        let req = ok(json!({
            "systemInstruction": { "parts": [{ "text": "Part one." }, { "text": "Part two." }] },
            "contents": [{ "role": "user", "parts": [{ "text": "Hi" }] }],
        }));
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "system");
        assert_eq!(req.messages[0].content, json!("Part one.\nPart two."));
    }

    #[test]
    fn no_system_yields_no_system_message() {
        let req = ok(json!({ "contents": [{ "role": "user", "parts": [{ "text": "Hello" }] }] }));
        assert!(req.messages.len() == 1);
        assert_eq!(req.messages[0].role, "user");
        assert_eq!(
            req.messages[0].content,
            json!([{ "type": "text", "text": "Hello" }])
        );
    }

    #[test]
    fn text_parts_stay_text_part_array() {
        let req = ok(contents(json!([{ "text": "a" }, { "text": "b" }])));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(
            req.messages[0].content,
            json!([{ "type": "text", "text": "a" }, { "type": "text", "text": "b" }])
        );
    }

    #[test]
    fn inline_data_becomes_image_url_data_url_part() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [
                { "text": "what is this?" },
                { "inlineData": { "mimeType": "image/png", "data": "aGk=" } },
            ]}],
        }));
        assert_eq!(req.messages.len(), 1);
        assert_eq!(
            req.messages[0].content,
            json!([
                { "type": "text", "text": "what is this?" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,aGk=" } },
            ])
        );
    }

    #[test]
    fn model_role_maps_to_assistant() {
        let req = ok(json!({
            "contents": [
                { "role": "user", "parts": [{ "text": "q" }] },
                { "role": "model", "parts": [{ "text": "a" }] },
            ],
        }));
        assert_eq!(req.messages[1].role, "assistant");
        assert_eq!(
            req.messages[1].content,
            json!([{ "type": "text", "text": "a" }])
        );
    }

    #[test]
    fn function_call_becomes_tool_calls_entry() {
        let req = ok(json!({
            "contents": [
                { "role": "model", "parts": [
                    { "text": "Checking." },
                    { "functionCall": { "name": "lookup", "args": { "q": "x" } } },
                ]},
            ],
        }));
        assert_eq!(req.messages[0].role, "assistant");
        assert_eq!(
            req.messages[0].content,
            json!([{ "type": "text", "text": "Checking." }])
        );        let tool_calls = req.messages[0].extra.get("tool_calls").and_then(Value::as_array).unwrap();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0]["function"]["name"], json!("lookup"));
        assert_eq!(tool_calls[0]["function"]["arguments"], json!("{\"q\":\"x\"}"));
        assert!(tool_calls[0]["id"].is_string());
    }

    #[test]
    fn function_call_only_assistant_message_gets_null_content() {
        let req = ok(json!({
            "contents": [
                { "role": "model", "parts": [
                    { "functionCall": { "name": "run", "args": {} } },
                ]},
            ],
        }));
        assert_eq!(req.messages[0].content, Value::Null);
        assert!(req.messages[0].extra.contains_key("tool_calls"));
    }

    #[test]
    fn function_response_becomes_tool_message() {
        let req = ok(json!({
            "contents": [
                { "role": "model", "parts": [
                    { "functionCall": { "name": "lookup", "args": { "q": "x" } } },
                ]},
                { "role": "user", "parts": [
                    { "functionResponse": { "name": "lookup", "response": { "status": "ok" } } },
                ]},
            ],
        }));
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[1].role, "tool");
        assert_eq!(req.messages[1].content, json!({ "status": "ok" }));
        assert_eq!(
            req.messages[1].extra.get("tool_call_id").and_then(Value::as_str),
            Some("lookup")
        );
    }

#[test]
fn multi_turn_function_call_response_round_trips() {
    let req = ok(json!({
        "contents": [
            { "role": "user", "parts": [{ "text": "Weather in Paris?" }] },
            { "role": "model", "parts": [
                { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } },
            ]},
            { "role": "user", "parts": [
                { "functionResponse": { "name": "get_weather", "response": { "temp": 18 } } },
            ]},
            { "role": "model", "parts": [{ "text": "18C sunny" }] },
        ],
    }));
    let roles: Vec<&str> = req.messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, vec!["user", "assistant", "tool", "assistant"]);
    assert_eq!(
        req.messages[1].extra.get("tool_calls").unwrap()[0]["function"]["name"],
        json!("get_weather")
    );
    assert_eq!(
        req.messages[2].extra.get("tool_call_id").and_then(Value::as_str),
        Some("get_weather")
    );
    assert_eq!(
        req.messages[3].content,
        json!([{ "type": "text", "text": "18C sunny" }])
    );
}

#[test]
fn function_response_in_same_content_as_call_still_orders_assistant_first() {
    // A single contents entry mixing a functionCall and a functionResponse
    // must still emit the assistant tool_calls message before the tool
    // response (the old loop pushed tool messages during iteration and the
    // assistant message only after it).
    let req = ok(json!({
        "contents": [
            { "role": "user", "parts": [{ "text": "Weather?" }] },
            { "role": "model", "parts": [
                { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } },
                { "functionResponse": { "name": "get_weather", "response": { "temp": 18 } } },
            ]},
        ],
    }));
    assert_eq!(req.messages.len(), 3);
    assert_eq!(req.messages[0].role, "user");
    assert_eq!(req.messages[1].role, "assistant");
    assert!(
        req.messages[1]
            .extra
            .get("tool_calls")
            .and_then(Value::as_array)
            .expect("tool_calls")
            .len()
            == 1
    );
    assert_eq!(req.messages[2].role, "tool");
    assert_eq!(
        req.messages[2].extra.get("tool_call_id").and_then(Value::as_str),
        Some("get_weather")
    );
}

#[test]
fn assistant_tool_calls_precede_tool_messages_across_contents() {
    let req = ok(json!({
        "contents": [
            { "role": "user", "parts": [{ "text": "Weather in Paris?" }] },
            { "role": "model", "parts": [
                { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } },
            ]},
            { "role": "user", "parts": [
                { "functionResponse": { "name": "get_weather", "response": { "temp": 18 } } },
            ]},
        ],
    }));
    let assistant = req
        .messages
        .iter()
        .position(|message| message.role == "assistant")
        .expect("assistant message");
    let tool = req
        .messages
        .iter()
        .position(|message| message.role == "tool")
        .expect("tool message");
    assert!(assistant < tool, "assistant tool_calls must precede tool messages");
}

    #[test]
    fn consecutive_function_responses_become_one_tool_message_each() {
        let req = ok(json!({
            "contents": [
                { "role": "user", "parts": [
                    { "functionResponse": { "name": "t1", "response": "a" } },
                    { "functionResponse": { "name": "t2", "response": "b" } },
                ]},
            ],
        }));
        assert_eq!(req.messages.len(), 2);
        assert_eq!(req.messages[0].role, "tool");
        assert_eq!(req.messages[0].content, json!("a"));
        assert_eq!(req.messages[1].role, "tool");
        assert_eq!(req.messages[1].content, json!("b"));
    }

    #[test]
    fn function_response_with_string_content() {
        let req = ok(contents(json!([
            { "functionResponse": { "name": "lookup", "response": "42" } },
        ])));
        assert_eq!(req.messages[0].role, "tool");
        assert_eq!(req.messages[0].content, json!("42"));
    }

    #[test]
    fn unknown_role_defaults_to_user() {
        let req = ok(json!({
            "contents": [{ "role": "function", "parts": [{ "text": "note" }] }],
        }));
        assert_eq!(req.messages[0].role, "user");
    }

    #[test]
    fn thought_parts_preserved_as_thinking_carrier_blocks() {
        let req = ok(json!({
            "contents": [{ "role": "model", "parts": [
                { "text": "Hmm.", "thought": true },
                { "text": "answer" },
            ]}],
        }));
        assert_eq!(
            req.messages[0].content,
            json!([
                { "type": "thinking", "thinking": "Hmm." },
                { "type": "text", "text": "answer" },
            ])
        );
    }

#[test]
fn thought_signature_parts_preserved_as_thinking_carrier_blocks() {
    let req = ok(json!({
        "contents": [{ "role": "model", "parts": [
            { "text": "Checking.", "thoughtSignature": "sig_1" },
        ]}],
    }));
    assert_eq!(
        req.messages[0].content,
        json!([
            { "type": "thinking", "thinking": "sig_1", "signature": "sig_1" },
            { "type": "text", "text": "Checking." }
        ])
    );
}

#[test]
fn thought_with_signature_part_preserves_both() {
    let req = ok(json!({
        "contents": [{ "role": "model", "parts": [
            { "text": "Hmm.", "thought": true, "thoughtSignature": "sig_2" },
            { "text": "answer" },
        ]}],
    }));
    assert_eq!(
        req.messages[0].content,
        json!([
            { "type": "thinking", "thinking": "Hmm.", "signature": "sig_2" },
            { "type": "text", "text": "answer" }
        ])
    );
}

    #[test]
    fn thought_carriers_are_recognized_by_reasoning_compat_detect() {
        use crate::reasoning_compat::detect::detect;

        let req = ok(json!({
            "contents": [{ "role": "model", "parts": [
                { "text": "deep", "thought": true },
                { "text": "answer" },
            ]}],
        }));
        let footprint = detect(&req.messages);
        assert!(footprint.has_thinking_blocks);
        assert_eq!(footprint.block_counts, 1);
    }

    #[test]
    fn thought_signature_carriers_are_recognized_by_reasoning_compat_detect() {
        use crate::reasoning_compat::detect::detect;

        let req = ok(json!({
            "contents": [{ "role": "model", "parts": [
                { "text": "Checking.", "thoughtSignature": "sig_1" },
            ]}],
        }));
        let footprint = detect(&req.messages);
        assert!(footprint.has_thinking_blocks);
        assert_eq!(footprint.block_counts, 1);
    }

    #[test]
    fn thinking_config_budget_maps_to_reasoning_compat_thinking_spec() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": {
                "thinkingConfig": { "includeThoughts": true, "thinkingBudget": 2048 },
            },
        }));
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({ "type": "enabled", "budget_tokens": 2048 })),
        );
    }

    #[test]
    fn thinking_config_without_budget_maps_to_adaptive() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": {
                "thinkingConfig": { "includeThoughts": true },
            },
        }));
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({ "type": "adaptive" })),
        );
    }

    #[test]
    fn thinking_config_disabled_emits_nothing() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": {
                "thinkingConfig": { "includeThoughts": false, "thinkingBudget": 0 },
            },
        }));
        assert!(req.extra.get("thinking").is_none());
    }

    #[test]
    fn thinking_budget_without_include_thoughts_maps_to_enabled() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": {
                "thinkingConfig": { "thinkingBudget": 1024 },
            },
        }));
        assert_eq!(
            req.extra.get("thinking"),
            Some(&json!({ "type": "enabled", "budget_tokens": 1024 })),
        );
    }

#[test]
fn sampling_and_token_params_passthrough() {
    let req = ok(json!({
        "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 512,
            "topP": 0.9,
            "topK": 40,
            "seed": 42,
            "stopSequences": ["END", "STOP"],
        },
    }));
    assert_eq!(req.temperature, Some(0.7));
    assert_eq!(req.max_tokens, Some(512));
    assert_eq!(req.extra.get("top_p"), Some(&json!(0.9)));
    assert_eq!(req.extra.get("top_k"), Some(&json!(40)));
    assert_eq!(req.extra.get("seed"), Some(&json!(42)));
    assert_eq!(req.extra.get("stop"), Some(&json!(["END", "STOP"])));
}

#[test]
fn unknown_top_level_fields_are_not_forwarded_via_extra() {
    let req = ok(json!({
        "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
        "generationConfig": { "topK": 40 },
        "futureField": { "nested": true },
        "labels": { "team": "core" },
    }));
    // Unknown top-level fields must not ride the chat request's extra map.
    assert!(req.extra.get("futureField").is_none());
    assert!(req.extra.get("labels").is_none());
    // topK deliberately rides extra (the gemini target consumes it).
    assert_eq!(req.extra.get("top_k"), Some(&json!(40)));
}

    #[test]
    fn json_mime_with_schema_maps_to_response_format_json_schema() {
        let schema = json!({ "type": "object", "properties": {} });
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": schema,
            },
        }));
        assert_eq!(
            req.extra.get("response_format"),
            Some(&json!({ "type": "json_schema", "json_schema": schema })),
        );
    }

    #[test]
    fn json_mime_without_schema_maps_to_response_format_json_object() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "responseMimeType": "application/json" },
        }));
        assert_eq!(
            req.extra.get("response_format"),
            Some(&json!({ "type": "json_object" })),
        );
    }

    #[test]
    fn text_plain_mime_emits_no_response_format() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "responseMimeType": "text/plain" },
        }));
        assert!(req.extra.get("response_format").is_none());
    }

    #[test]
    fn function_declarations_flatten_to_nested_function_tools() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "tools": [
                { "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get weather",
                        "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                    },
                    { "name": "bare" },
                ]},
            ],
        }));
        let tools = req.extra.get("tools").and_then(Value::as_array).unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], json!("function"));
        assert_eq!(tools[0]["function"]["name"], json!("get_weather"));
        assert_eq!(tools[0]["function"]["description"], json!("Get weather"));
        assert_eq!(
            tools[0]["function"]["parameters"],
            json!({ "type": "object", "properties": { "city": { "type": "string" } } }),
        );
        assert_eq!(tools[1]["function"]["name"], json!("bare"));
        assert_eq!(tools[1]["function"]["description"], json!(""));
        assert_eq!(tools[1]["function"]["parameters"], json!({ "type": "object" }));
    }

    #[test]
    fn tool_defaults_when_optional_fields_missing() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "tools": [{ "functionDeclarations": [{ "name": "bare" }] }],
        }));
        let tools = req.extra.get("tools").and_then(Value::as_array).unwrap();
        assert_eq!(tools[0]["function"]["description"], json!(""));
        assert_eq!(tools[0]["function"]["parameters"], json!({ "type": "object" }));
    }

    #[test]
    fn tool_choice_mode_matrix() {
        let base = json!({ "contents": [{ "role": "user", "parts": [{ "text": "q" }] }] });
        let mut with_auto = base.clone();
        with_auto["toolConfig"] = json!({ "functionCallingConfig": { "mode": "AUTO" } });
        assert_eq!(ok(with_auto).extra.get("tool_choice"), Some(&json!("auto")));

        let mut with_any = base.clone();
        with_any["toolConfig"] = json!({ "functionCallingConfig": { "mode": "ANY" } });
        assert_eq!(ok(with_any).extra.get("tool_choice"), Some(&json!("required")));

        let mut with_none = base.clone();
        with_none["toolConfig"] = json!({ "functionCallingConfig": { "mode": "NONE" } });
        assert_eq!(ok(with_none).extra.get("tool_choice"), Some(&json!("none")));
    }

    #[test]
    fn single_allowed_function_name_becomes_named_tool_choice() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "toolConfig": { "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["lookup"],
            }},
        }));
        assert_eq!(
            req.extra.get("tool_choice"),
            Some(&json!({ "type": "function", "function": { "name": "lookup" } })),
        );
    }

    #[test]
    fn multiple_allowed_function_names_degrade_to_required() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "toolConfig": { "functionCallingConfig": {
                "mode": "ANY",
                "allowedFunctionNames": ["a", "b"],
            }},
        }));
        assert_eq!(req.extra.get("tool_choice"), Some(&json!("required")));
    }

    #[test]
    fn model_is_empty_placeholder_for_handler() {
        let req = ok(json!({ "contents": [{ "role": "user", "parts": [{ "text": "q" }] }] }));
        assert_eq!(req.model, "");
    }

    #[test]
    fn stream_is_false() {
        let req = ok(json!({ "contents": [{ "role": "user", "parts": [{ "text": "q" }] }] }));
        assert!(!req.stream);
    }

    #[test]
    fn empty_contents_yields_empty_messages() {
        let req = ok(json!({}));
        assert!(req.messages.is_empty());
    }

    // ---------------- rejections ----------------

    #[test]
    fn built_in_tools_rejected_with_field_naming_message() {
        for key in [
            "googleSearch",
            "googleSearchRetrieval",
            "codeExecution",
            "urlContext",
            "fileSearch",
            "computerUse",
            "Maps",
        ] {
            let mut body = json!({ "contents": [] });
            body["tools"] = json!([{ key: {} }]);
            let message = err(body);
            assert!(
                message.contains(key),
                "rejection for '{key}' must name the tool: got {message}"
            );
            assert!(message.contains("is not supported"));
        }
    }

    #[test]
    fn file_data_part_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [
                { "fileData": { "fileUri": "https://example.com/doc.pdf", "mimeType": "application/pdf" } },
            ]}],
        }));
        assert!(message.contains("fileData"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn candidate_count_above_one_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "candidateCount": 2 },
        }));
        assert!(message.contains("candidateCount"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn candidate_count_one_allowed() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "candidateCount": 1 },
        }));
        assert_eq!(req.messages.len(), 1);
    }

    #[test]
    fn response_modalities_not_text_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "responseModalities": ["TEXT", "IMAGE"],
        }));
        assert!(message.contains("responseModalities"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn response_modalities_text_only_allowed() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "responseModalities": ["TEXT"],
        }));
        assert_eq!(req.messages.len(), 1);
    }

    #[test]
    fn response_modalities_empty_allowed() {
        let req = ok(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "responseModalities": [],
        }));
        assert_eq!(req.messages.len(), 1);
    }

    #[test]
    fn response_mime_type_rejected_when_not_plain_or_json() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "responseMimeType": "audio/pcm" },
        }));
        assert!(message.contains("responseMimeType"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn safety_settings_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "safetySettings": [{ "category": "HARM_CATEGORY_HARASSMENT" }],
        }));
        assert!(message.contains("safetySettings"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn cached_content_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "cachedContent": "cache/123",
        }));
        assert!(message.contains("cachedContent"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn response_logprobs_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "responseLogprobs": true },
        }));
        assert!(message.contains("responseLogprobs"));
        assert!(message.contains("is not supported"));
    }

    #[test]
    fn logprobs_rejected() {
        let message = err(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "q" }] }],
            "generationConfig": { "logprobs": 5 },
        }));
        assert!(message.contains("logprobs"));
        assert!(message.contains("is not supported"));
    }

#[test]
fn rejections_fire_before_any_translation() {
    // A body that would also fail translation validation still reports
    // the rejection field, not a downstream artifact.
    let message = err(json!({
        "cachedContent": "cache/123",
        "tools": [{ "googleSearch": {} }],
    }));
    assert_eq!(message, "cachedContent is not supported");
}

// -------------------------------------------------------------------------
// translate_chat_to_gemini (inverse direction)
// -------------------------------------------------------------------------

fn chat_req(messages: Value) -> OpenAIRequest {
    serde_json::from_value(json!({ "model": "gpt-test", "messages": messages }))
        .expect("valid OpenAIRequest")
}

fn chat_req_full(body: Value) -> OpenAIRequest {
    serde_json::from_value(body).expect("valid OpenAIRequest")
}

fn to_gemini(request: &OpenAIRequest) -> GeminiRequest {
    super::translate_chat_to_gemini(request).expect("translation succeeds")
}

#[test]
fn chat_system_and_user_text_map_to_system_instruction_and_user_content() {
    let req = to_gemini(&chat_req(json!([
        { "role": "system", "content": "Be terse." },
        { "role": "user", "content": "Hello" },
    ])));
    assert_eq!(
        req.system_instruction.as_ref().expect("system").parts[0].text.as_deref(),
        Some("Be terse.")
    );
    assert_eq!(req.contents.len(), 1);
    assert_eq!(req.contents[0].role.as_deref(), Some("user"));
    assert_eq!(req.contents[0].parts[0].text.as_deref(), Some("Hello"));
}

#[test]
fn chat_multiple_system_messages_concatenate_parts() {
    let req = to_gemini(&chat_req(json!([
        { "role": "system", "content": "Rule one." },
        { "role": "system", "content": "Rule two." },
        { "role": "user", "content": "Hi" },
    ])));
    let system = req.system_instruction.as_ref().expect("system");
    assert_eq!(
        system
            .parts
            .iter()
            .filter_map(|part| part.text.as_deref())
            .collect::<Vec<_>>(),
        vec!["Rule one.", "Rule two."]
    );
}

#[test]
fn chat_assistant_tool_calls_map_to_function_call_parts() {
    let req = to_gemini(&chat_req(json!([
        { "role": "user", "content": "Weather?" },
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Paris\"}",
                    },
                },
            ],
        },
    ])));
    assert_eq!(req.contents.len(), 2);
    let assistant = &req.contents[1];
    assert_eq!(assistant.role.as_deref(), Some("model"));
    let call = assistant.parts[0]
        .function_call
        .as_ref()
        .expect("functionCall part");
    assert_eq!(call.name, "get_weather");
    assert_eq!(call.args, json!({ "city": "Paris" }));
}

#[test]
fn chat_assistant_tool_calls_round_trip_through_translate() {
    let request = chat_req(json!([
        { "role": "user", "content": "Weather in Paris?" },
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Paris\"}",
                    },
                },
            ],
        },
    ]));
    let gemini = to_gemini(&request);
    let back = translate(&gemini).expect("round trip");
    assert_eq!(back.messages.len(), 2);
    assert_eq!(back.messages[1].role, "assistant");
    let tool_calls = back.messages[1]
        .extra
        .get("tool_calls")
        .and_then(Value::as_array)
        .expect("tool_calls");
    assert_eq!(tool_calls[0]["function"]["name"], json!("get_weather"));
    assert_eq!(
        tool_calls[0]["function"]["arguments"],
        json!("{\"city\":\"Paris\"}")
    );
}

#[test]
fn chat_unparseable_arguments_become_empty_object() {
    let req = to_gemini(&chat_req(json!([
        {
            "role": "assistant",
            "content": null,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "run", "arguments": "{not json" },
                },
            ],
        },
    ])));
    let call = req.contents[0].parts[0]
        .function_call
        .as_ref()
        .expect("functionCall part");
    assert_eq!(call.name, "run");
    assert_eq!(call.args, json!({}));
}

#[test]
fn chat_tool_message_maps_to_function_response_part() {
    let req = to_gemini(&chat_req(json!([
        { "role": "user", "content": "Weather in Paris?" },
        { "role": "tool", "content": { "temp": 18 }, "name": "get_weather", "tool_call_id": "call_0" },
        { "role": "tool", "content": "42", "tool_call_id": "lookup" },
    ])));
    let responses: Vec<&crate::gemini::models::FunctionResponse> = req
        .contents
        .iter()
        .flat_map(|content| content.parts.iter())
        .filter_map(|part| part.function_response.as_ref())
        .collect();
    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0].name, "get_weather");
    assert_eq!(responses[0].response, json!({ "temp": 18 }));
    assert_eq!(responses[1].name, "lookup");
    assert_eq!(responses[1].response, json!("42"));
}

#[test]
fn chat_image_data_url_maps_to_inline_data_part() {
    let req = to_gemini(&chat_req(json!([
        {
            "role": "user",
            "content": [
                { "type": "text", "text": "what is this?" },
                { "type": "image_url", "image_url": { "url": "data:image/png;base64,aGk=" } },
            ],
        },
    ])));
    let parts = &req.contents[0].parts;
    assert_eq!(parts[0].text.as_deref(), Some("what is this?"));
    let inline = parts[1].inline_data.as_ref().expect("inlineData part");
    assert_eq!(inline.mime_type, "image/png");
    assert_eq!(inline.data, "aGk=");
}

#[test]
fn chat_non_data_image_urls_are_dropped() {
    let req = to_gemini(&chat_req(json!([
        {
            "role": "user",
            "content": [
                { "type": "text", "text": "look" },
                { "type": "image_url", "image_url": { "url": "https://example.com/cat.png" } },
            ],
        },
    ])));
    assert!(req.contents[0].parts.len() == 1);
}

#[test]
fn chat_thinking_blocks_map_to_thought_parts() {
    let req = to_gemini(&chat_req(json!([
        {
            "role": "assistant",
            "content": [
                { "type": "thinking", "thinking": "Hmm.", "signature": "sig_1" },
                { "type": "text", "text": "answer" },
            ],
        },
    ])));
    let parts = &req.contents[0].parts;
    assert_eq!(parts[0].text.as_deref(), Some("Hmm."));
    assert_eq!(parts[0].thought, Some(true));
    assert_eq!(parts[0].thought_signature.as_deref(), Some("sig_1"));
    assert_eq!(parts[1].text.as_deref(), Some("answer"));
    assert_eq!(parts[1].thought, None);
}

#[test]
fn chat_reasoning_content_maps_to_thought_part() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [
            { "role": "assistant", "content": "answer", "reasoning_content": "chain" },
        ],
    })));
    let parts = &req.contents[0].parts;
    assert_eq!(parts[0].text.as_deref(), Some("chain"));
    assert_eq!(parts[0].thought, Some(true));
    assert_eq!(parts[1].text.as_deref(), Some("answer"));
}

#[test]
fn chat_tools_map_to_function_declarations() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": { "type": "object", "properties": { "city": { "type": "string" } } },
                },
            },
        ],
    })));
    assert_eq!(req.tools.len(), 1);
    let declaration = &req.tools[0].function_declarations[0];
    assert_eq!(declaration.name, "get_weather");
    assert_eq!(declaration.description.as_deref(), Some("Get weather"));
    assert_eq!(
        declaration.parameters,
        Some(json!({ "type": "object", "properties": { "city": { "type": "string" } } }))
    );
}

#[test]
fn chat_tool_choice_auto_maps_to_auto_mode() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "tool_choice": "auto",
    })));
    assert_eq!(
        req.tool_config
            .as_ref()
            .and_then(|config| config.function_calling_config.as_ref())
            .map(|config| config.mode.as_deref()),
        Some(Some("AUTO"))
    );
}

#[test]
fn chat_tool_choice_required_maps_to_any_mode() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "tool_choice": "required",
    })));
    assert_eq!(
        req.tool_config
            .as_ref()
            .and_then(|config| config.function_calling_config.as_ref())
            .map(|config| config.mode.as_deref()),
        Some(Some("ANY"))
    );
}

#[test]
fn chat_tool_choice_none_maps_to_none_mode() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "tool_choice": "none",
    })));
    assert_eq!(
        req.tool_config
            .as_ref()
            .and_then(|config| config.function_calling_config.as_ref())
            .map(|config| config.mode.as_deref()),
        Some(Some("NONE"))
    );
}

#[test]
fn chat_tool_choice_named_function_maps_to_any_with_allow_list() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "tool_choice": { "type": "function", "function": { "name": "lookup" } },
    })));
    let config = req
        .tool_config
        .as_ref()
        .and_then(|tool_config| tool_config.function_calling_config.as_ref())
        .expect("functionCallingConfig");
    assert_eq!(config.mode.as_deref(), Some("ANY"));
    assert_eq!(config.allowed_function_names, vec!["lookup"]);
}

#[test]
fn chat_sampling_params_map_to_generation_config() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "temperature": 0.7,
        "max_tokens": 256,
        "top_p": 0.9,
        "top_k": 40,
        "stop": ["END", "STOP"],
        "seed": 42,
    })));
    let config = req.generation_config.as_ref().expect("generationConfig");
    assert_eq!(config.temperature, Some(0.7));
    // models.rs has no serde renames for `maxOutputTokens` / `topP` /
    // `stopSequences` (they land in `extra` as the wire keys), so assert
    // the wire spellings, mirroring the forward direction's read-back.
    assert_eq!(config.extra.get("maxOutputTokens"), Some(&json!(256)));
    assert_eq!(config.extra.get("topP"), Some(&json!(0.9)));
    assert_eq!(config.top_k, Some(40));
    assert_eq!(
        config.extra.get("stopSequences"),
        Some(&json!(["END", "STOP"]))
    );
    assert_eq!(config.seed, Some(42));
}

#[test]
fn chat_response_format_json_object_maps_to_mime_type() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "response_format": { "type": "json_object" },
    })));
    let config = req.generation_config.as_ref().expect("generationConfig");
    assert_eq!(config.response_mime_type.as_deref(), Some("application/json"));
    assert!(config.response_schema.is_none());
}

#[test]
fn chat_response_format_json_schema_maps_to_mime_and_schema() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "response_format": {
            "type": "json_schema",
            "json_schema": { "type": "object", "properties": { "a": { "type": "string" } } },
        },
    })));
    let config = req.generation_config.as_ref().expect("generationConfig");
    assert_eq!(config.response_mime_type.as_deref(), Some("application/json"));
    assert_eq!(
        config.response_schema,
        Some(json!({ "type": "object", "properties": { "a": { "type": "string" } } }))
    );
}

#[test]
fn chat_thinking_enabled_with_budget_maps_to_thinking_config() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "thinking": { "type": "enabled", "budget_tokens": 2048 },
    })));
    let config = req.generation_config.as_ref().expect("generationConfig");
    assert_eq!(
        config.extra.get("thinkingConfig"),
        Some(&json!({ "includeThoughts": true, "thinkingBudget": 2048 }))
    );
}

#[test]
fn chat_thinking_adaptive_maps_to_include_thoughts() {
    let req = to_gemini(&chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "thinking": { "type": "adaptive" },
    })));
    let config = req.generation_config.as_ref().expect("generationConfig");
    assert_eq!(
        config.extra.get("thinkingConfig"),
        Some(&json!({ "includeThoughts": true }))
    );
}

#[test]
fn chat_n_above_one_rejected() {
    let request = chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "n": 2,
    }));
    let message = super::translate_chat_to_gemini(&request).expect_err("n rejected");
    assert_eq!(message, "n is not supported");
}

#[test]
fn chat_logprobs_rejected() {
    let request = chat_req_full(json!({
        "model": "gpt-test",
        "messages": [{ "role": "user", "content": "q" }],
        "logprobs": true,
    }));
    let message = super::translate_chat_to_gemini(&request).expect_err("logprobs rejected");
    assert_eq!(message, "logprobs is not supported");
}
}
