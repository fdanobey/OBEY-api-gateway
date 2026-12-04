//! `POST /v1beta/models/{model}:countTokens` logic (spec task 7).
//!
//! Estimates the input token count of a Gemini GenerateContent request by
//! translating it exactly like `POST /v1beta/models/{model}:generateContent`
//! (via [`crate::gemini::translate_request::translate`]) and counting the
//! resulting Chat Completions body with the gateway's existing tokenizer
//! helper ([`crate::compression::token_counter::TokenCounter`], the same
//! counter every `src/context/` module uses).
//!
//! Pure function module: no HTTP, no state, no clock, no model-group lookup —
//! the handler wires the counter and resolved model later.

use crate::compression::token_counter::TokenCounter;
use crate::gemini::models::GeminiRequest;

/// Estimate the input token count of a Gemini GenerateContent request for the
/// group's primary model.
///
/// The request is translated with [`crate::gemini::translate_request`] (the
/// identical translation to the generate front door) and counted with
/// [`TokenCounter::count_request`] using the tokenizer the counter selects
/// for `model`. `stream` is forced off so the flag never perturbs the count
/// (the translator already defaults it to `false`; this keeps parity with the
/// Anthropic count_tokens path in case future translators carry a client
/// `stream` through).
///
/// # Errors
///
/// Returns the translator's rejection message verbatim for unsupported
/// capabilities (built-in tools, `fileData` parts, `candidateCount` > 1,
/// non-`TEXT` `responseModalities`, unsupported `responseMimeType`,
/// `safetySettings`, `cachedContent`, `responseLogprobs`, `logprobs`);
/// the handler maps it to 400 `INVALID_ARGUMENT`.
pub fn count_tokens(
    request: &GeminiRequest,
    counter: &TokenCounter,
    model: &str,
) -> Result<u64, String> {
    let mut openai = crate::gemini::translate_request::translate(request)?;
    openai.model = model.to_string();
    openai.stream = false;
    Ok(u64::from(counter.count_request(&openai)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Pinned fixture: a representative multi-turn request exercising system
    /// instruction, function call + response round trips, and sampling fields.
    fn fixture() -> GeminiRequest {
        serde_json::from_value(json!({
            "systemInstruction": { "parts": [{ "text": "You are a concise assistant." }] },
            "contents": [
                { "role": "user", "parts": [{ "text": "What is the weather in Paris?" }] },
                { "role": "model", "parts": [
                    { "text": "Checking." },
                    { "functionCall": { "name": "get_weather", "args": { "city": "Paris" } } },
                ]},
                { "role": "user", "parts": [
                    { "functionResponse": { "name": "get_weather", "response": "18C sunny" } },
                ]},
                { "role": "model", "parts": [{ "text": "18C sunny" }] },
            ],
            "generationConfig": {
                "temperature": 0.2,
                "topP": 0.9,
                "maxOutputTokens": 1024,
                "stopSequences": ["END"],
                "seed": 42
            },
            "tools": [{
                "functionDeclarations": [{
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": { "type": "object", "properties": { "city": { "type": "string" } } }
                }]
            }],
            "toolConfig": { "functionCallingConfig": { "mode": "AUTO" } }
        }))
        .expect("fixture must deserialize")
    }

    #[test]
    fn count_matches_helper_output_for_translated_fixture() {
        let request = fixture();
        let counter = TokenCounter::new();

        let result = count_tokens(&request, &counter, "gpt-4o");

        let mut translated =
            crate::gemini::translate_request::translate(&request).expect("translates");
        translated.model = "gpt-4o".to_string();
        translated.stream = false;
        let expected = counter.count_request(&translated);
        let count = result.expect("counted");
        assert_eq!(count, u64::from(expected));

        assert!((20..600).contains(&count));
    }

    #[test]
    fn count_uses_model_selected_tokenizer() {
        let request = fixture();
        let counter = TokenCounter::new();

        let o200k = count_tokens(&request, &counter, "gpt-4o").expect("counted");
        let cl100k = count_tokens(&request, &counter, "gpt-4").expect("counted");
        assert!(o200k > 0 && cl100k > 0);
        assert!((o200k as i64 - cl100k as i64).abs() < 100);
    }

    #[test]
    fn empty_request_counts_model_and_priming_only() {
        let request: GeminiRequest = serde_json::from_value(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }]
        }))
        .expect("minimal request parses");
        let counter = TokenCounter::new();

        let count = count_tokens(&request, &counter, "gpt-4o").expect("counted");
        let mut translated =
            crate::gemini::translate_request::translate(&request).expect("translates");
        translated.model = "gpt-4o".to_string();
        translated.stream = false;
        assert_eq!(count, u64::from(counter.count_request(&translated)));
        assert!(count > 0, "model name plus reply priming must count");
    }

    #[test]
    fn translator_rejections_propagate_verbatim() {
        let request: GeminiRequest = serde_json::from_value(json!({
            "contents": [{ "role": "user", "parts": [{ "text": "hi" }] }],
            "cachedContent": "cache/123"
        }))
        .expect("request with rejection parses");
        let counter = TokenCounter::new();

        let err = count_tokens(&request, &counter, "gpt-4o").expect_err("must reject");
        assert_eq!(err, "cachedContent is not supported");
    }
}