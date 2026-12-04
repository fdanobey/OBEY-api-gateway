//! Property tests for the Gemini translation layer.
//!
//! Run with: `cargo test -p ai-gateway --test suite gemini_translation_property`
//! (respects `PROPTEST_CASES`; the pinned case count matches the sibling
//! property suites).
//!
//! Tests three invariants:
//! a) [`GeminiRequest`] → [`translate`] → [`OpenAIRequest`]: no panic, text
//!    parts preserved in order, `functionCall` parts map 1:1 to `tool_calls`
//!    entries, and unsupported fields (`googleSearch`-family built-ins,
//!    `fileData`, `safetySettings`, `cachedContent`, `candidateCount` > 1,
//!    non-`TEXT` `responseModalities`, unsupported `responseMimeType`,
//!    `responseLogprobs`/`logprobs`) are always rejected deterministically
//!    with an error naming the field.
//! b) Chat response → [`synthesize_gemini_response`] → [`GeminiResponse`]:
//!    text content is preserved and chat `tool_calls` map 1:1 to
//!    `functionCall` parts in order.
//! c) Round-trip [`GeminiRequest`] → translate → [`translate_chat_to_gemini`]:
//!    no text invented or dropped where both directions support the field
//!    (exclusions documented on the round-trip property below).

use proptest::prelude::*;
use serde_json::{json, Map, Value};

use ai_gateway::gemini::synthesize_response::{
    synthesize_gemini_response, GeminiSynthesisContext,
};
use ai_gateway::gemini::translate_request::{translate, translate_chat_to_gemini};
use ai_gateway::gemini::{
    Content, FunctionCall, FunctionCallingConfig, FunctionDeclaration, FunctionResponse,
    GeminiRequest, GenerationConfig, InlineData, Part, Tool, ToolConfig,
};
use ai_gateway::models::openai::{Choice, Message, OpenAIResponse, Usage};

/// Built-in tool keys the translator rejects pre-dispatch.
const BUILT_IN_TOOL_KEYS: [&str; 7] = [
    "googleSearch",
    "googleSearchRetrieval",
    "codeExecution",
    "urlContext",
    "fileSearch",
    "computerUse",
    "Maps",
];

// ---------------------------------------------------------------------------
// Generators
// ---------------------------------------------------------------------------

/// Bounded JSON value generator (depth 0 = leaves only).
fn arb_json_value(depth: u32) -> BoxedStrategy<Value> {
    let leaf = prop_oneof![
        4 => proptest::string::string_regex("[a-zA-Z0-9 ,.!?-]{0,12}")
            .expect("leaf string regex must compile")
            .prop_map(Value::String),
        2 => any::<i64>().prop_map(Value::from),
        1 => any::<bool>().prop_map(Value::Bool),
    ];
    if depth == 0 {
        return leaf.boxed();
    }
    prop_oneof![
        3 => leaf,
        2 => arb_json_object(depth - 1).prop_map(Value::Object),
        1 => prop::collection::vec(arb_json_value(depth - 1), 0..2).prop_map(Value::Array),
    ]
    .boxed()
}

/// Bounded JSON object generator (0..=3 entries, depth-bounded values).
fn arb_json_object(depth: u32) -> BoxedStrategy<Map<String, Value>> {
    prop::collection::hash_map(
        proptest::string::string_regex("[a-z_]{1,8}").expect("key regex must compile"),
        arb_json_value(depth),
        0..3,
    )
    .prop_map(|entries| entries.into_iter().collect())
    .boxed()
}

fn empty_extra() -> Map<String, Value> {
    Map::new()
}

prop_compose! {
    fn arb_text_part()
    (text in proptest::string::string_regex("[a-zA-Z0-9 ]{1,16}").expect("text regex must compile"))
    -> Part {
        Part {
            text: Some(text),
            inline_data: None,
            function_call: None,
            function_response: None,
            thought: None,
            thought_signature: None,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_thought_part()
    (text in proptest::string::string_regex("[a-zA-Z0-9 ]{1,16}").expect("thought regex must compile"))
    -> Part {
        Part {
            text: Some(text),
            inline_data: None,
            function_call: None,
            function_response: None,
            thought: Some(true),
            thought_signature: None,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_thought_signature_part()
    (sig in proptest::string::string_regex("sig[a-zA-Z0-9]{1,8}").expect("sig regex must compile"))
    -> Part {
        Part {
            text: Some(sig.clone()),
            inline_data: None,
            function_call: None,
            function_response: None,
            thought: None,
            thought_signature: Some(sig),
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_inline_data_part()
    (
        mime in prop_oneof![Just("image/png".to_string()), Just("image/jpeg".to_string()), Just("application/pdf".to_string())],
        data in proptest::string::string_regex("[a-zA-Z0-9+/=]{4,12}").expect("base64 regex must compile"),
    )
    -> Part {
        Part {
            text: None,
            inline_data: Some(InlineData {
                mime_type: mime,
                data,
                extra: empty_extra(),
            }),
            function_call: None,
            function_response: None,
            thought: None,
            thought_signature: None,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_function_name()
    (name in proptest::string::string_regex("[a-z_]{2,12}").expect("function name regex must compile"))
    -> String { name }
}

prop_compose! {
    fn arb_function_call_part()
    (name in arb_function_name(), args in arb_json_object(1))
    -> Part {
        Part {
            text: None,
            inline_data: None,
            function_call: Some(FunctionCall {
                name,
                args: Value::Object(args),
                extra: empty_extra(),
            }),
            function_response: None,
            thought: None,
            thought_signature: None,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_function_response_part()
    (name in arb_function_name(), response in arb_json_value(1))
    -> Part {
        Part {
            text: None,
            inline_data: None,
            function_call: None,
            function_response: Some(FunctionResponse {
                name,
                response,
                extra: empty_extra(),
            }),
            thought: None,
            thought_signature: None,
            extra: empty_extra(),
        }
    }
}

/// Any valid part kind: text, thought, thoughtSignature, inlineData,
/// functionCall, functionResponse (bounded weights keep cases fast).
fn arb_part() -> BoxedStrategy<Part> {
    prop_oneof![
        4 => arb_text_part(),
        2 => arb_thought_part(),
        1 => arb_thought_signature_part(),
        1 => arb_inline_data_part(),
        2 => arb_function_call_part(),
        1 => arb_function_response_part(),
    ]
    .boxed()
}

/// Part kinds whose text survives the full round-trip. `thought` and
/// `thoughtSignature` parts are excluded (see the round-trip exclusions
/// comment): their text rides thinking carriers whose reconstruction can
/// re-order or re-shape the text sequence.
fn arb_round_trip_part() -> BoxedStrategy<Part> {
    prop_oneof![
        6 => arb_text_part(),
        1 => arb_inline_data_part(),
        2 => arb_function_call_part(),
        1 => arb_function_response_part(),
    ]
    .boxed()
}

prop_compose! {
    fn arb_content()
    (
        role in prop_oneof![
            Just(Some("user".to_string())),
            Just(Some("model".to_string())),
            Just(None),
        ],
        parts in prop::collection::vec(arb_part(), 1..3),
    )
    -> Content {
        Content {
            role,
            parts,
            extra: empty_extra(),
        }
    }
}

// Text-only system instruction (what `translate` carries; see the
// round-trip exclusions for why non-text system parts are excluded).
prop_compose! {
    fn arb_text_only_system()
    (parts in prop::collection::vec(arb_text_part(), 1..3))
    -> Content {
        Content {
            role: None,
            parts,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_optional_generation_config()
    (
        include in any::<bool>(),
        temperature in prop::option::of(any::<f32>()),
        max_output_tokens in prop::option::of(1u32..1000u32),
        top_p in prop::option::of(any::<f32>()),
        seed in prop::option::of(any::<i64>()),
        stop_sequences in prop::collection::vec(
            proptest::string::string_regex("[A-Z]{2,6}").expect("stop regex must compile"),
            0..2,
        ),
    )
    -> Option<GenerationConfig> {
        if !include {
            return None;
        }
        Some(GenerationConfig {
            temperature,
            top_p,
            top_k: None,
            candidate_count: None,
            max_output_tokens,
            stop_sequences,
            response_mime_type: None,
            response_schema: None,
            seed,
            extra: empty_extra(),
        })
    }
}

prop_compose! {
    fn arb_function_declaration()
    (
        name in arb_function_name(),
        description in prop::option::of(
            proptest::string::string_regex("[a-zA-Z ]{1,24}").expect("desc regex must compile")
        ),
    )
    -> FunctionDeclaration {
        FunctionDeclaration {
            name,
            description,
            parameters: Some(json!({ "type": "object" })),
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_optional_tools()
    (declarations in prop::collection::vec(arb_function_declaration(), 0..2))
    -> Vec<Tool> {
        if declarations.is_empty() {
            Vec::new()
        } else {
            vec![Tool {
                function_declarations: declarations,
                extra: empty_extra(),
            }]
        }
    }
}

prop_compose! {
    fn arb_optional_tool_config()
    (
        include in any::<bool>(),
        mode in prop_oneof![Just("AUTO"), Just("ANY"), Just("NONE")],
        allowed in prop::collection::vec(arb_function_name(), 0..2),
    )
    -> Option<ToolConfig> {
        if !include {
            return None;
        }
        Some(ToolConfig {
            function_calling_config: Some(FunctionCallingConfig {
                mode: Some(mode.to_string()),
                allowed_function_names: allowed,
                extra: empty_extra(),
            }),
            extra: empty_extra(),
        })
    }
}

// Full supported-feature GeminiRequest (nothing that `translate` rejects).
prop_compose! {
    fn arb_gemini_request()
    (
        contents in prop::collection::vec(arb_content(), 1..4),
        system_instruction in prop::option::of(arb_text_only_system()),
        tools in arb_optional_tools(),
        tool_config in arb_optional_tool_config(),
        generation_config in arb_optional_generation_config(),
    )
    -> GeminiRequest {
        GeminiRequest {
            contents,
            system_instruction,
            tools,
            tool_config,
            generation_config,
            extra: empty_extra(),
        }
    }
}

fn base_generation_config() -> GenerationConfig {
    GenerationConfig {
        temperature: None,
        top_p: None,
        top_k: None,
        candidate_count: None,
        max_output_tokens: None,
        stop_sequences: Vec::new(),
        response_mime_type: None,
        response_schema: None,
        seed: None,
        extra: empty_extra(),
    }
}

// ---------------------------------------------------------------------------
// Property suite 1: translate() invariants
// ---------------------------------------------------------------------------

/// Texts of parts that surface as chat text blocks, in part order.
///
/// Only `thought: true` parts are excluded: `translate` converts those to
/// `thinking` blocks (no text block). A `thoughtSignature` part's text, by
/// contrast, is re-emitted as a plain text block alongside the signature
/// thinking carrier, so it counts.
fn plain_texts(parts: &[Part]) -> Vec<String> {
    parts
        .iter()
        .filter(|part| !part.thought.unwrap_or(false))
        .filter_map(|part| part.text.clone())
        .collect()
}

/// Text blocks of one chat message's array content, in order.
fn chat_text_blocks(content: &Value) -> Vec<String> {
    content
        .as_array()
        .map(|blocks| {
            blocks
                .iter()
                .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|block| {
                    block
                        .get("text")
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .collect()
        })
        .unwrap_or_default()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// translate() never panics on strategy-generated supported requests.
    #[test]
    fn prop_translate_never_panics(req in arb_gemini_request()) {
        let _ = translate(&req);
    }

    /// Plain text parts are preserved in order through translation
    /// (tool/thinking/image blocks carry no text and are skipped).
    #[test]
    fn prop_text_parts_preserved_in_order(req in arb_gemini_request()) {
        let chat = translate(&req).expect("strategy requests must translate");

        let original: Vec<String> = req
            .contents
            .iter()
            .flat_map(|content| plain_texts(&content.parts))
            .collect();

        let translated: Vec<String> = chat
            .messages
            .iter()
            .filter(|message| message.role != "system" && message.role != "tool")
            .flat_map(|message| chat_text_blocks(&message.content))
            .collect();

        prop_assert_eq!(original.len(), translated.len(), "text count changed");
        prop_assert_eq!(original, translated, "text order or content changed");
    }

    /// functionCall parts map 1:1 (name and order) onto chat tool_calls.
    #[test]
    fn prop_function_calls_map_one_to_one(req in arb_gemini_request()) {
        let chat = translate(&req).expect("strategy requests must translate");

        let original: Vec<String> = req
            .contents
            .iter()
            .flat_map(|content| content.parts.iter())
            .filter_map(|part| part.function_call.as_ref().map(|call| call.name.clone()))
            .collect();

        let translated: Vec<String> = chat
            .messages
            .iter()
            .filter_map(|message| message.extra.get("tool_calls").and_then(Value::as_array))
            .flatten()
            .filter_map(|call| {
                call.pointer("/function/name")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect();

        prop_assert_eq!(original.len(), translated.len(), "tool call count changed");
        prop_assert_eq!(original, translated, "tool call names or order changed");
    }
}

// ---------------------------------------------------------------------------
// Property suite 2: deterministic rejection of unsupported fields
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    /// Every built-in tool key is rejected with an error naming the key.
    #[test]
    fn prop_reject_built_in_tools(
        key_index in 0usize..BUILT_IN_TOOL_KEYS.len(),
        mut req in arb_gemini_request(),
    ) {
        let key = BUILT_IN_TOOL_KEYS[key_index];
        let mut extra = empty_extra();
        extra.insert(key.to_string(), json!({}));
        req.tools.push(Tool {
            function_declarations: Vec::new(),
            extra,
        });
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains(key), "error must name '{key}': {error}");
    }

    /// `safetySettings` is rejected deterministically.
    #[test]
    fn prop_reject_safety_settings(mut req in arb_gemini_request()) {
        req.extra.insert("safetySettings".to_string(), json!([]));
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("safetySettings"), "error: {error}");
    }

    /// `cachedContent` is rejected deterministically.
    #[test]
    fn prop_reject_cached_content(mut req in arb_gemini_request()) {
        req.extra.insert("cachedContent".to_string(), json!("cached_1"));
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("cachedContent"), "error: {error}");
    }

    /// `fileData` parts are rejected deterministically.
    #[test]
    fn prop_reject_file_data(mut req in arb_gemini_request()) {
        let mut extra = empty_extra();
        extra.insert("fileData".to_string(), json!({ "fileUri": "https://x/y" }));
        req.contents[0].parts[0].extra = extra;
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("fileData"), "error: {error}");
    }

    /// `candidateCount` > 1 is rejected deterministically.
    #[test]
    fn prop_reject_candidate_count_above_one(mut req in arb_gemini_request()) {
        req.generation_config = Some(GenerationConfig {
            candidate_count: Some(2),
            ..base_generation_config()
        });
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("candidateCount"), "error: {error}");
    }

    /// Non-`TEXT` `responseModalities` are rejected deterministically.
    #[test]
    fn prop_reject_response_modalities(mut req in arb_gemini_request()) {
        req.extra
            .insert("responseModalities".to_string(), json!(["TEXT", "IMAGE"]));
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("responseModalities"), "error: {error}");
    }

    /// `responseMimeType` values other than text/plain / application/json
    /// are rejected deterministically.
    #[test]
    fn prop_reject_unsupported_mime_type(mut req in arb_gemini_request()) {
        req.generation_config = Some(GenerationConfig {
            response_mime_type: Some("application/xml".to_string()),
            ..base_generation_config()
        });
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("responseMimeType"), "error: {error}");
    }

    /// `responseLogprobs` is rejected deterministically.
    #[test]
    fn prop_reject_response_logprobs(mut req in arb_gemini_request()) {
        let config = req
            .generation_config
            .get_or_insert_with(base_generation_config);
        config.extra.insert("responseLogprobs".to_string(), json!(true));
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("responseLogprobs"), "error: {error}");
    }

    /// `logprobs` is rejected deterministically.
    #[test]
    fn prop_reject_logprobs(mut req in arb_gemini_request()) {
        let config = req
            .generation_config
            .get_or_insert_with(base_generation_config);
        config.extra.insert("logprobs".to_string(), json!(2u32));
        let error = translate(&req).unwrap_err();
        prop_assert!(error.contains("logprobs"), "error: {error}");
    }
}

// ---------------------------------------------------------------------------
// Property suite 3: synthesis (chat response → Gemini response)
// ---------------------------------------------------------------------------

fn arb_chat_tool_call() -> BoxedStrategy<Value> {
    (
        proptest::string::string_regex("call[a-zA-Z0-9]{4,8}").expect("id regex must compile"),
        arb_function_name(),
        arb_json_object(1),
    )
        .prop_map(|(id, name, args)| {
            json!({
                "id": id,
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": serde_json::to_string(&Value::Object(args))
                        .expect("arguments serialize"),
                }
            })
        })
        .boxed()
}

prop_compose! {
    fn arb_chat_assistant_message()
    (
        content in proptest::string::string_regex("[a-zA-Z0-9 ]{1,32}")
            .expect("content regex must compile"),
    )
    -> Message {
        Message {
            role: "assistant".to_string(),
            content: Value::String(content),
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_chat_tool_calls_message()
    (
        tool_calls in prop::collection::vec(arb_chat_tool_call(), 1..3),
        content in proptest::option::of(
            proptest::string::string_regex("[a-zA-Z0-9 ]{1,16}")
                .expect("content regex must compile"),
        ),
    )
    -> Message {
        let mut extra = empty_extra();
        extra.insert("tool_calls".to_string(), Value::Array(tool_calls));
        Message {
            role: "assistant".to_string(),
            content: content.map(Value::String).unwrap_or(Value::Null),
            extra,
        }
    }
}

fn arb_chat_response() -> BoxedStrategy<OpenAIResponse> {
    (
        prop_oneof![arb_chat_assistant_message(), arb_chat_tool_calls_message()],
        prop_oneof![
            Just(Some("stop".to_string())),
            Just(Some("tool_calls".to_string())),
            Just(Some("length".to_string())),
            Just(None),
        ],
    )
        .prop_map(|(message, finish_reason)| OpenAIResponse {
            id: String::new(),
            object: String::new(),
            created: 0,
            model: "provider-model".to_string(),
            choices: vec![Choice {
                index: 0,
                message,
                finish_reason,
                extra: empty_extra(),
            }],
            usage: Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                total_tokens: 15,
                extra: empty_extra(),
            },
            extra: empty_extra(),
        })
        .boxed()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Non-empty chat text content surfaces as a Gemini text part verbatim.
    #[test]
    fn prop_synthesis_preserves_text(chat in arb_chat_response()) {
        let ctx = GeminiSynthesisContext {
            request_model: "request-model",
        };
        let gemini = synthesize_gemini_response(&chat, &ctx);

        let chat_text = chat
            .choices
            .first()
            .map(|choice| choice.message.content_as_text())
            .unwrap_or_default();

        let gemini_texts: Vec<String> = gemini
            .candidates
            .first()
            .map(|candidate| {
                candidate
                    .content
                    .parts
                    .iter()
                    .filter_map(|part| part.text.clone())
                    .collect()
            })
            .unwrap_or_default();

        if !chat_text.is_empty() {
            prop_assert!(
                gemini_texts.iter().any(|text| text == &chat_text),
                "text '{chat_text}' not preserved; got {gemini_texts:?}"
            );
        }
    }

    /// Chat tool_calls map 1:1 (name and order) onto functionCall parts.
    #[test]
    fn prop_synthesis_preserves_tool_calls(chat in arb_chat_response()) {
        let ctx = GeminiSynthesisContext {
            request_model: "request-model",
        };
        let gemini = synthesize_gemini_response(&chat, &ctx);

        let chat_names: Vec<String> = chat
            .choices
            .first()
            .and_then(|choice| choice.message.extra.get("tool_calls"))
            .and_then(Value::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .filter_map(|call| {
                        call.pointer("/function/name")
                            .and_then(Value::as_str)
                            .map(str::to_string)
                    })
                    .collect()
            })
            .unwrap_or_default();

        let gemini_names: Vec<String> = gemini
            .candidates
            .first()
            .map(|candidate| {
                candidate
                    .content
                    .parts
                    .iter()
                    .filter_map(|part| {
                        part.function_call.as_ref().map(|call| call.name.clone())
                    })
                    .collect()
            })
            .unwrap_or_default();

        prop_assert_eq!(chat_names.len(), gemini_names.len(), "call count changed");
        prop_assert_eq!(chat_names, gemini_names, "call names or order changed");
    }
}

// ---------------------------------------------------------------------------
// Property suite 4: round-trip (translate → translate_chat_to_gemini)
// ---------------------------------------------------------------------------

// Round-trip exclusions — fields the inverse legitimately cannot carry, kept
// out of the generated requests (or out of the assertions) for that reason:
// - `topK` and other generationConfig extras: no chat-core carrier exists for
//   some of them (topK rides `extra["top_k"]` only), so generationConfig is
//   not asserted at all; only texts are.
// - `thought` parts: `translate` maps their text into `thinking` carrier
//   blocks; the inverse re-derives `thought: true` parts, but the flagged
//   text is no longer a plain text part, so the flat text sequence changes.
//   The round-trip strategy omits thought parts.
// - `thoughtSignature` parts: the signature text is re-emitted as a plain
//   text block plus the signature carrier on the way out, and the inverse
//   turns that into a thought-flagged part with a signature — same caveat,
//   so these are omitted too.
// - Non-text `systemInstruction` parts: `translate` reduces the system
//   prompt to its text parts joined with `\n`; the strategy generates
//   text-only system instructions and the joined texts are compared.
// - Empty strings (part text, function names, inline data): the chat
//   string-content path and `chat_tool_response` drop empty payloads, so
//   generators emit non-empty values only.
// - Ordering across message boundaries: `functionResponse` parts are hoisted
//   into `tool` messages ahead of same-content text parts, so only the
//   cross-content text sequence (which is stable) is asserted.
// - Text inside inlineData/functionCall/functionResponse parts: none (their
//   text field is absent by construction in the generators).

/// Joined system-instruction text (mirrors `translate`'s join rule).
fn system_texts_joined(content: &Content) -> String {
    content
        .parts
        .iter()
        .filter_map(|part| part.text.as_deref())
        .collect::<Vec<_>>()
        .join("\n")
}

prop_compose! {
    fn arb_round_trip_content()
    (
        role in prop_oneof![
            Just(Some("user".to_string())),
            Just(Some("model".to_string())),
            Just(None),
        ],
        parts in prop::collection::vec(arb_round_trip_part(), 1..3),
    )
    -> Content {
        Content {
            role,
            parts,
            extra: empty_extra(),
        }
    }
}

prop_compose! {
    fn arb_round_trip_request()
    (
        contents in prop::collection::vec(arb_round_trip_content(), 1..4),
        system_instruction in prop::option::of(arb_text_only_system()),
        tools in arb_optional_tools(),
        tool_config in arb_optional_tool_config(),
        generation_config in arb_optional_generation_config(),
    )
    -> GeminiRequest {
        GeminiRequest {
            contents,
            system_instruction,
            tools,
            tool_config,
            generation_config,
            extra: empty_extra(),
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// No text is invented or dropped through the translate /
    /// translate_chat_to_gemini pair: the flattened, ordered text-part
    /// sequence of `contents` and the joined system text are identical.
    #[test]
    fn prop_round_trip_preserves_texts(req in arb_round_trip_request()) {
        let chat = translate(&req).expect("strategy requests must translate");
        let round = translate_chat_to_gemini(&chat)
            .expect("translated chat must translate back");

        let original: Vec<String> = req
            .contents
            .iter()
            .flat_map(|content| content.parts.iter().filter_map(|part| part.text.clone()))
            .collect();
        let round_trip: Vec<String> = round
            .contents
            .iter()
            .flat_map(|content| content.parts.iter().filter_map(|part| part.text.clone()))
            .collect();

        prop_assert_eq!(original.len(), round_trip.len(), "text count changed");
        prop_assert_eq!(original, round_trip, "text sequence changed");

        let original_system = req
            .system_instruction
            .as_ref()
            .map(system_texts_joined);
        let round_system = round
            .system_instruction
            .as_ref()
            .map(system_texts_joined);
        prop_assert_eq!(original_system, round_system, "system text changed");
    }
}

// ---------------------------------------------------------------------------
// Anchors (cheap deterministic smoke checks alongside the properties)
// ---------------------------------------------------------------------------

#[test]
fn empty_contents_yields_empty_messages() {
    let req = GeminiRequest {
        contents: Vec::new(),
        system_instruction: None,
        tools: Vec::new(),
        tool_config: None,
        generation_config: None,
        extra: empty_extra(),
    };
    let chat = translate(&req).expect("empty request must translate");
    assert!(chat.messages.is_empty());
}

#[test]
fn system_instruction_becomes_leading_system_message() {
    let req: GeminiRequest = serde_json::from_value(json!({
        "systemInstruction": { "parts": [{ "text": "Be terse." }] },
        "contents": [{ "role": "user", "parts": [{ "text": "Hello" }] }]
    }))
    .expect("fixture parses");
    let chat = translate(&req).expect("translates");
    assert_eq!(chat.messages[0].role, "system");
    assert_eq!(chat.messages[0].content, json!("Be terse."));
    assert_eq!(chat.messages[1].role, "user");
}

#[test]
fn response_modalities_text_only_allowed() {
    let req: GeminiRequest = serde_json::from_value(json!({
        "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
        "responseModalities": ["TEXT"]
    }))
    .expect("fixture parses");
    assert!(translate(&req).is_ok());
}

#[test]
fn candidate_count_one_allowed() {
    let req: GeminiRequest = serde_json::from_value(json!({
        "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
        "generationConfig": { "candidateCount": 1 }
    }))
    .expect("fixture parses");
    assert!(translate(&req).is_ok());
}
