use async_trait::async_trait;
use futures::stream::{Stream, StreamExt};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::pin::Pin;
use std::time::Instant;

use crate::error::GatewayError;
use crate::gemini::passthrough::{verbatim_response_from_wire, usage_to_chat, VERBATIM_RESPONSE_KEY};
use crate::gemini::translate_request::translate_chat_to_gemini;
use crate::models::openai::OpenAIRequest;
use crate::providers::{Model, ProviderClient, ProviderResponse, SSEEvent};

/// Default pool idle timeout in seconds
const DEFAULT_POOL_IDLE_TIMEOUT_SECS: u64 = 90;

/// Default base URL for the Gemini Generative Language API.
const DEFAULT_GEMINI_BASE_URL: &str = "https://generativelanguage.googleapis.com";

/// Resolve environment variable references in a header value.
/// If the value matches `${VAR_NAME}`, resolve from env. Otherwise return as-is.
fn resolve_header_value(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.starts_with("${") && trimmed.ends_with('}') {
        let var_name = &trimmed[2..trimmed.len() - 1];
        std::env::var(var_name).unwrap_or_else(|_| value.to_string())
    } else {
        value.to_string()
    }
}

/// Map a Gemini `finishReason` onto the chat `finish_reason` vocabulary.
/// Source of truth: `gemini::passthrough::finish_from_finish_reason`.
/// `passthrough.rs` keeps its own module-private copy; if that crate ever
/// exposes the mapping, this duplicate should be deleted in its favor.
fn finish_from_finish_reason(reason: &str) -> String {
    match reason {
        "MAX_TOKENS" => "length".to_string(),
        "MALFORMED_FUNCTION_CALL" | "UNEXPECTED_TOOL_CALL" => "tool_calls".to_string(),
        "SAFETY" | "IMAGE_SAFETY" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "RECITATION"
        | "SPII" | "LANGUAGE" => "content_filter".to_string(),
        _ => "stop".to_string(),
    }
}

/// Gemini native provider client (Generative Language API v1beta).
pub struct GeminiProvider {
    name: String,
    base_url: String,
    api_key: String,
    http_client: Client,
    custom_headers: HashMap<String, String>,
}

impl GeminiProvider {
    /// Create a new Gemini provider client with connection pool settings.
    ///
    /// * `base_url` – overrides the default Generative Language API root.
    /// * `api_key` – resolved provider API key sent as `x-goog-api-key`.
    /// * `max_connections` – pool max idle per host (default 100).
    /// * `timeout_seconds` – per-request timeout (default 30).
    /// * `custom_headers` – additional headers for every request.
    pub fn new(
        name: String,
        base_url: Option<String>,
        api_key: String,
        max_connections: Option<u32>,
        timeout_seconds: Option<u64>,
        custom_headers: HashMap<String, String>,
    ) -> Result<Self, GatewayError> {
        let pool_size = max_connections.unwrap_or(100) as usize;
        let timeout = std::time::Duration::from_secs(timeout_seconds.unwrap_or(30));

        let http_client = Client::builder()
            .pool_max_idle_per_host(pool_size)
            .pool_idle_timeout(std::time::Duration::from_secs(
                DEFAULT_POOL_IDLE_TIMEOUT_SECS,
            ))
            .timeout(timeout)
            .build()
            .map_err(|e| {
                GatewayError::Configuration(format!("Failed to create HTTP client: {}", e))
            })?;

        let base_url = base_url
            .unwrap_or_else(|| DEFAULT_GEMINI_BASE_URL.to_string())
            .trim_end_matches('/')
            .to_string();

        Ok(Self {
            name,
            base_url,
            api_key,
            http_client,
            custom_headers,
        })
    }

    /// Build a reqwest::RequestBuilder with Gemini auth + custom headers.
    fn apply_headers(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let mut b = builder
            .header("x-goog-api-key", &self.api_key)
            .header("Content-Type", "application/json");

        for (key, value) in &self.custom_headers {
            let resolved = resolve_header_value(value);
            b = b.header(key.as_str(), resolved);
        }

        b
    }
}

#[async_trait]
impl ProviderClient for GeminiProvider {
    async fn chat_completion(
        &self,
        request: OpenAIRequest,
    ) -> Result<ProviderResponse, GatewayError> {
        let gemini_request = translate_chat_to_gemini(&request).map_err(|e| {
            GatewayError::Provider {
                provider: self.name.clone(),
                message: format!("Invalid argument: {}", e),
                status_code: Some(400),
            }
        })?;

        let start = Instant::now();
        let model = request.model.clone();
        let url = format!(
            "{}/v1beta/models/{}:generateContent",
            self.base_url, model
        );

        let response = self
            .apply_headers(self.http_client.post(&url))
            .json(&gemini_request)
            .send()
            .await
            .map_err(|e| GatewayError::Network(format!("Request failed: {}", e)))?;

        let status = response.status();
        let latency_ms = start.elapsed().as_millis() as u64;

        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(GatewayError::Provider {
                provider: self.name.clone(),
                message: format!("HTTP {}: {}", status.as_u16(), error_text),
                status_code: Some(status.as_u16()),
            });
        }

        let body_text = response
            .text()
            .await
            .map_err(|e| GatewayError::Network(format!("Failed to read response body: {}", e)))?;

        let mut openai_response =
            verbatim_response_from_wire(&body_text, &request.model, &self.name)?;

        // The verbatim stash is a passthrough-only channel; internal adapter
        // use should not leak it to downstream consumers.
        openai_response.extra.remove(VERBATIM_RESPONSE_KEY);

        Ok(ProviderResponse {
            response: openai_response,
            provider_name: self.name.clone(),
            latency_ms,
        })
    }

    async fn chat_completion_stream(
        &self,
        request: OpenAIRequest,
    ) -> Result<Pin<Box<dyn Stream<Item = Result<SSEEvent, GatewayError>> + Send>>, GatewayError>
    {
        let gemini_request = translate_chat_to_gemini(&request).map_err(|e| {
            GatewayError::Provider {
                provider: self.name.clone(),
                message: format!("Invalid argument: {}", e),
                status_code: Some(400),
            }
        })?;

        let model = request.model.clone();
        let url = format!(
            "{}/v1beta/models/{}:streamGenerateContent?alt=sse",
            self.base_url, model
        );

        let response = self
            .apply_headers(self.http_client.post(&url))
            .json(&gemini_request)
            .send()
            .await
            .map_err(|e| GatewayError::Network(format!("Request failed: {}", e)))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(GatewayError::Provider {
                provider: self.name.clone(),
                message: format!("HTTP {}: {}", status.as_u16(), error_text),
                status_code: Some(status.as_u16()),
            });
        }

        let stream = response.bytes_stream();
        let provider_name = self.name.clone();
        let model_fallback = request.model.clone();

        // Line-buffered SSE reassembly: upstream chunks may split lines, so
        // bytes accumulate in `buffer` until newlines arrive. After the
        // byte stream ends, a residual unterminated line is flushed so a
        // final `data:` frame without a trailing newline is not dropped.
        let sse_stream = futures::stream::unfold(
            (Box::pin(stream), String::new(), provider_name, model_fallback, false),
            |(mut stream, mut buffer, provider_name, model_fallback, eof)| async move {
                if eof {
                    return None;
                }
                let (events, eof) = match stream.next().await {
                    Some(Ok(chunk)) => {
                        buffer.push_str(&String::from_utf8_lossy(&chunk));
                        (
                            drain_complete_lines(&mut buffer, &provider_name, &model_fallback),
                            false,
                        )
                    }
                    Some(Err(e)) => (
                        vec![Err(GatewayError::Network(format!("Stream error: {}", e)))],
                        false,
                    ),
                    None => {
                        let residual = std::mem::take(&mut buffer);
                        let mut events = Vec::new();
                        if let Some(event) =
                            parse_sse_line(&residual, &provider_name, &model_fallback)
                        {
                            events.push(event);
                        }
                        (events, true)
                    }
                };
                Some((events, (stream, buffer, provider_name, model_fallback, eof)))
            },
        )
        .map(|events| futures::stream::iter(events))
        .flatten();

        Ok(Box::pin(sse_stream))
    }

    async fn list_models(&self) -> Result<Vec<Model>, GatewayError> {
        fetch_gemini_models(
            &self.http_client,
            &self.base_url,
            &self.api_key,
            &self.custom_headers,
            &self.name,
        )
        .await
        .map_err(|message| {
            // HTTP-status failures arrive as `HTTP <code>: <body>`; anything else
            // is a transport or parse failure.
            let status_code = message
                .strip_prefix("HTTP ")
                .and_then(|rest| rest.split_once(':'))
                .and_then(|(code, _)| code.parse::<u16>().ok());
            match status_code {
                Some(status_code) => GatewayError::Provider {
                    provider: self.name.clone(),
                    message,
                    status_code: Some(status_code),
                },
                None => GatewayError::Network(message),
            }
        })
    }

    fn provider_name(&self) -> &str {
        &self.name
    }
}

/// Fetch the Gemini model catalog via paged `GET {base_url}/v1beta/models`.
///
/// Free function so callers without a `GeminiProvider` instance can reuse the
/// same paging and normalization logic. Returned models carry `owned_by = owner`.
/// Error strings carry HTTP status / transport descriptions only, never the
/// API key or a full URL that could embed credentials.
///
/// Display names are not carried: the shared `Model` shape has no
/// display-name field, so the native models door derives `displayName`
/// from the model id.
pub(crate) async fn fetch_gemini_models(
    http: &Client,
    base_url: &str,
    api_key: &str,
    custom_headers: &HashMap<String, String>,
    owner: &str,
) -> Result<Vec<Model>, String> {
    let mut all_models = Vec::new();
    let mut page_token: Option<String> = None;

    for _ in 0..50 {
        let mut request = http.get(format!("{}/v1beta/models", base_url));
        request = request.query(&[("pageSize", "50")]);
        if let Some(ref token) = page_token {
            request = request.query(&[("pageToken", token)]);
        }

        let mut request = request
            .header("x-goog-api-key", api_key)
            .header("Content-Type", "application/json");
        for (key, value) in custom_headers {
            let resolved = resolve_header_value(value);
            request = request.header(key.as_str(), resolved);
        }

        let response = request
            .send()
            .await
            .map_err(|e| format!("Request failed: {}", e.without_url()))?;

        let status = response.status();
        if !status.is_success() {
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Unknown error".to_string());
            return Err(format!("HTTP {}: {}", status.as_u16(), error_text));
        }

            let body_text = response
                .text()
                .await
                .map_err(|e| format!("Failed to read models response: {}", e.without_url()))?;
            let list_response: GeminiModelListResponse = serde_json::from_str(&body_text)
                .map_err(|e| format!("Failed to parse models response: {}", e))?;

        for gemini_model in list_response.models {
            let id = gemini_model
                .name
                .as_deref()
                .map(|n| n.strip_prefix("models/").unwrap_or(n).to_string())
                .unwrap_or_default();

            if id.is_empty() {
                continue;
            }

            all_models.push(Model {
                id,
                object: "model".to_string(),
                owned_by: owner.to_string(),
                created: None,
                context_window: gemini_model
                    .input_token_limit
                    .map(|v| v as u32),
                max_completion_tokens: gemini_model
                    .output_token_limit
                    .map(|v| v as u32),
                supports_vision: false,
            });
        }

            page_token = list_response.next_page_token;
            if page_token.is_none() {
                break;
            }
        }

        if page_token.is_some() {
            tracing::warn!(
                provider = owner,
                "gemini model catalog listing hit the 50-page cap; \
                 returning the pages fetched so far"
            );
        }

        Ok(all_models)
    }

/// Extract the JSON payload from one SSE line, accepting `data:` with or
/// without the optional single space, per the SSE spec.
fn sse_data_payload(line: &str) -> Option<&str> {
    let trimmed = line.trim();
    let after = trimmed.strip_prefix("data:")?;
    // SSE allows one optional space after the colon.
    let after = after.strip_prefix(' ').unwrap_or(after);
    let data = after.trim();
    if data.is_empty() {
        None
    } else {
        Some(data)
    }
}

/// Parse a single SSE line into an event, if it is a data frame.
fn parse_sse_line(
    line: &str,
    provider_name: &str,
    model_fallback: &str,
) -> Option<Result<SSEEvent, GatewayError>> {
    let data = sse_data_payload(line)?;

    let value: serde_json::Value = match serde_json::from_str(data) {
        Ok(v) => v,
        Err(_) => return None,
    };

    // Error envelope: {"error": {"message": ...}}
    if let Some(error) = value.get("error") {
        let message = error
            .get("message")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| "upstream Gemini stream error".to_string());
        return Some(Err(GatewayError::Provider {
            provider: provider_name.to_string(),
            message: format!("Gemini stream error: {}", message),
            status_code: Some(502),
        }));
    }

    let chunk = build_chat_chunk(&value, model_fallback);
    Some(Ok(SSEEvent::new(chunk.to_string())))
}

/// Split `buffer` into complete newline-terminated lines, parsing each.
fn drain_complete_lines(
    buffer: &mut String,
    provider_name: &str,
    model_fallback: &str,
) -> Vec<Result<SSEEvent, GatewayError>> {
    let mut events = Vec::new();
    while let Some(pos) = buffer.find('\n') {
        let line = buffer[..pos].to_string();
        buffer.drain(..pos + 1);
        if let Some(event) = parse_sse_line(&line, provider_name, model_fallback) {
            events.push(event);
        }
    }
    events
}

/// Build a `chat.completion.chunk` JSON object from a parsed Gemini SSE frame.
fn build_chat_chunk(value: &serde_json::Value, model_fallback: &str) -> serde_json::Value {
    let id = value
        .get("responseId")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| {
            format!("chatcmpl-{}", uuid::Uuid::new_v4())
        });

    let model = value
        .get("modelVersion")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
        .unwrap_or_else(|| model_fallback.to_string());

    let mut delta = serde_json::Map::new();

    // Extract text parts (non-thought) → content
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut tool_calls: Vec<serde_json::Value> = Vec::new();
    let mut call_seq: u64 = 0;

    if let Some(parts) = value
        .get("candidates")
        .and_then(|v| v.as_array())
        .and_then(|candidates| candidates.first())
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    {
        for part in parts {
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
                tool_calls.push(serde_json::json!({
                    "index": call_seq,
                    "id": format!("call_{}", call_seq),
                    "type": "function",
                    "function": {
                        "name": call.get("name").and_then(|v| v.as_str()).unwrap_or_default(),
                        "arguments": arguments,
                    },
                }));
                call_seq += 1;
            }
        }
    }

    if !content.is_empty() {
        delta.insert("content".to_string(), serde_json::Value::String(content));
    }
    if !reasoning.is_empty() {
        delta.insert("reasoning_content".to_string(), serde_json::Value::String(reasoning));
    }
    if !tool_calls.is_empty() {
        delta.insert("tool_calls".to_string(), serde_json::Value::Array(tool_calls));
    }

    let finish_reason = value
        .get("candidates")
        .and_then(|v| v.as_array())
        .and_then(|candidates| candidates.first())
        .and_then(|c| c.get("finishReason"))
        .and_then(|v| v.as_str())
        .map(|r| finish_from_finish_reason(r));

    let usage = value
        .get("usageMetadata")
        .filter(|v| !v.is_null())
        .map(|u| {
            let chat_usage = usage_to_chat(u);
            serde_json::json!({
                "prompt_tokens": chat_usage.prompt_tokens,
                "completion_tokens": chat_usage.completion_tokens,
                "total_tokens": chat_usage.total_tokens,
            })
        });

    let mut choice = serde_json::Map::new();
    choice.insert("index".to_string(), serde_json::json!(0));
    choice.insert(
        "delta".to_string(),
        serde_json::Value::Object(delta),
    );
    choice.insert(
        "finish_reason".to_string(),
        match finish_reason {
            Some(r) => serde_json::Value::String(r),
            None => serde_json::Value::Null,
        },
    );

    let mut chunk = serde_json::Map::new();
    chunk.insert("id".to_string(), serde_json::Value::String(id));
    chunk.insert(
        "object".to_string(),
        serde_json::Value::String("chat.completion.chunk".to_string()),
    );
    chunk.insert("created".to_string(), serde_json::json!(0));
    chunk.insert("model".to_string(), serde_json::Value::String(model));
    chunk.insert(
        "choices".to_string(),
        serde_json::Value::Array(vec![serde_json::Value::Object(choice)]),
    );
    if let Some(u) = usage {
        chunk.insert("usage".to_string(), u);
    }

    serde_json::Value::Object(chunk)
}

/// Wire type for `GET /v1beta/models` response.
#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct GeminiModelListResponse {
    #[serde(default)]
    models: Vec<GeminiModelEntry>,
    #[serde(rename = "nextPageToken", default, skip_serializing_if = "Option::is_none")]
    next_page_token: Option<String>,
}

/// Wire type for one entry of `models[]` in a model listing.
#[derive(Debug, Deserialize, Serialize)]
pub(crate) struct GeminiModelEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(
        rename = "inputTokenLimit",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    input_token_limit: Option<u64>,
    #[serde(
        rename = "outputTokenLimit",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    output_token_limit: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::openai::Message;
    use wiremock::matchers::{header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn make_request(model: &str, n: Option<u32>) -> OpenAIRequest {
        let mut extra = serde_json::Map::new();
        if let Some(n_val) = n {
            extra.insert("n".to_string(), serde_json::json!(n_val));
        }
        OpenAIRequest {
            model: model.to_string(),
            messages: vec![Message {
                role: "user".to_string(),
                content: serde_json::Value::String("hello".to_string()),
                extra: Default::default(),
            }],
            stream: false,
            temperature: None,
            max_tokens: None,
            extra,
        }
    }

    #[tokio::test]
    async fn test_chat_completion_happy_path() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:generateContent"))
            .and(header("x-goog-api-key", "test-key"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "candidates": [{
                    "content": {
                        "parts": [{"text": "Hello!"}],
                        "role": "model"
                    },
                    "finishReason": "STOP",
                    "index": 0
                }],
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 7
                },
                "responseId": "resp-123"
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let request = make_request("gemini-test", None);
        let result = provider.chat_completion(request).await;

        assert!(result.is_ok(), "chat_completion should succeed");
        let resp = result.unwrap();
        assert_eq!(resp.provider_name, "gemini-test");
        let choice = &resp.response.choices[0];
        assert_eq!(
            choice.message.content_as_text(),
            "Hello!",
            "content should be parsed from candidates"
        );
        assert_eq!(choice.finish_reason.as_deref(), Some("stop"));
        assert_eq!(resp.response.usage.prompt_tokens, 5);
        assert_eq!(resp.response.usage.completion_tokens, 2);
        // Verbatim stash must not leak
        assert!(
            !resp.response.extra.contains_key(VERBATIM_RESPONSE_KEY),
            "verbatim response key must be removed"
        );
    }

    #[tokio::test]
    async fn test_chat_completion_non_2xx_maps_status_code() {
        let mock_server = MockServer::start().await;

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:generateContent"))
            .respond_with(
                ResponseTemplate::new(429)
                    .set_body_string("rate limited"),
            )
            .expect(1)
            .mount(&mock_server)
            .await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let request = make_request("gemini-test", None);
        let result = provider.chat_completion(request).await;

        assert!(result.is_err(), "non-2xx should error");
        match result.unwrap_err() {
            GatewayError::Provider {
                status_code, ..
            } => {
                assert_eq!(status_code, Some(429));
            }
            other => panic!("expected GatewayError::Provider, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_stream_yields_chunks_with_finish_and_usage() {
        let mock_server = MockServer::start().await;

        let frame1 = r#"data: {"candidates":[{"content":{"parts":[{"text":"Hel"}],"role":"model"},"index":0}],"responseId":"resp-s"}"#;
        let frame2 = r#"data: {"candidates":[{"content":{"parts":[{"text":"lo!"}],"role":"model"},"finishReason":"STOP","index":0}],"usageMetadata":{"promptTokenCount":3,"candidatesTokenCount":2,"totalTokenCount":5},"responseId":"resp-s","modelVersion":"gemini-test"}"#;

        let body = format!("{}\n{}\n", frame1, frame2);

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:streamGenerateContent"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .expect(1)
            .mount(&mock_server)
            .await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let mut request = make_request("gemini-test", None);
        request.stream = true;

        let stream = provider.chat_completion_stream(request).await.unwrap();
        let collected: Vec<_> = stream.collect().await;

        assert_eq!(
            collected.len(),
            2,
            "should yield exactly 2 SSE events"
        );

        // First frame: content delta, no finish_reason, no usage
        let first = collected[0].as_ref().expect("first frame should be Ok");
        let first_json: serde_json::Value =
            serde_json::from_str(&first.data).unwrap();
        assert_eq!(first_json["object"], "chat.completion.chunk");
        assert_eq!(first_json["choices"][0]["delta"]["content"], "Hel");
        assert!(first_json["choices"][0]["finish_reason"].is_null());
        assert!(first_json.get("usage").is_none());

        // Second frame: finish_reason + usage
        let second = collected[1].as_ref().expect("second frame should be Ok");
        let second_json: serde_json::Value =
            serde_json::from_str(&second.data).unwrap();
        assert_eq!(
            second_json["choices"][0]["delta"]["content"], "lo!",
            "second frame should carry content"
        );
        assert_eq!(
            second_json["choices"][0]["finish_reason"],
            "stop",
            "finishReason STOP should map to stop"
        );
        assert_eq!(second_json["usage"]["prompt_tokens"], 3);
        assert_eq!(second_json["usage"]["completion_tokens"], 2);
        assert_eq!(second_json["usage"]["total_tokens"], 5);
    }

    #[tokio::test]
    async fn test_stream_error_frame_yields_provider_error() {
        let mock_server = MockServer::start().await;

        let frame = r#"data: {"error":{"message":"quota exceeded","code":429}}"#;
        let body = format!("{}\n", frame);

        Mock::given(method("POST"))
            .and(path("/v1beta/models/gemini-test:streamGenerateContent"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .expect(1)
            .mount(&mock_server)
            .await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let mut request = make_request("gemini-test", None);
        request.stream = true;

        let stream = provider.chat_completion_stream(request).await.unwrap();
        let collected: Vec<_> = stream.collect().await;

        assert_eq!(collected.len(), 1);
        match &collected[0] {
            Err(GatewayError::Provider { message, .. }) => {
                assert!(
                    message.contains("quota exceeded"),
                    "error message should carry upstream text"
                );
            }
            other => panic!("expected GatewayError::Provider, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn test_list_models_paging_and_normalization() {
        let mock_server = MockServer::start().await;

        // Page 1
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(wiremock::matchers::query_param("pageSize", "50"))
            .and(wiremock::matchers::query_param_is_missing("pageToken"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    {"name": "models/gemini-1.5-pro", "inputTokenLimit": 2000000, "outputTokenLimit": 8192},
                    {"name": "models/gemini-1.5-flash", "inputTokenLimit": 1000000, "outputTokenLimit": 8192}
                ],
                "nextPageToken": "tok_2"
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        // Page 2
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(wiremock::matchers::query_param("pageSize", "50"))
            .and(wiremock::matchers::query_param("pageToken", "tok_2"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "models": [
                    {"name": "models/gemini-2.0-flash", "inputTokenLimit": 1048576, "outputTokenLimit": 8192}
                ]
            })))
            .expect(1)
            .mount(&mock_server)
            .await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let models = provider.list_models().await.unwrap();

        assert_eq!(models.len(), 3);
        // Names normalized from "models/" prefix
        assert_eq!(models[0].id, "gemini-1.5-pro");
        assert_eq!(models[1].id, "gemini-1.5-flash");
        assert_eq!(models[2].id, "gemini-2.0-flash");
        // Fields mapped
        assert_eq!(models[0].context_window, Some(2000000));
        assert_eq!(models[0].max_completion_tokens, Some(8192));
        assert_eq!(models[0].owned_by, "gemini-test");
        assert_eq!(models[0].object, "model");
    }

    #[tokio::test]
    async fn test_translate_rejection_n_greater_than_1() {
        let mock_server = MockServer::start().await;

        let provider = GeminiProvider::new(
            "gemini-test".to_string(),
            Some(mock_server.uri()),
            "test-key".to_string(),
            None,
            None,
            HashMap::new(),
        )
        .unwrap();

        let request = make_request("gemini-test", Some(2));
        let result = provider.chat_completion(request).await;

        assert!(result.is_err(), "n>1 should be rejected before HTTP");
        match result.unwrap_err() {
            GatewayError::Provider { status_code, message, .. } => {
                assert_eq!(status_code, Some(400));
                assert!(
                    message.contains("n"),
                    "message should reference the rejected field"
                );
            }
        other => panic!("expected GatewayError::Provider, got {:?}", other),
    }
}

#[tokio::test]
async fn test_list_models_percent_encodes_page_token() {
    let mock_server = MockServer::start().await;

    // A token containing characters that require percent-encoding.
    let token = "tok&2=+% x";

    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(wiremock::matchers::query_param("pageSize", "50"))
        .and(wiremock::matchers::query_param_is_missing("pageToken"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "models": [
                {"name": "models/gemini-1.5-pro", "inputTokenLimit": 2000000, "outputTokenLimit": 8192}
            ],
            "nextPageToken": token
        })))
        .expect(1)
        .mount(&mock_server)
        .await;

    // query_param matches decoded pairs, so this verifies the token arrives
    // decoded (i.e. it was correctly percent-encoded on the wire).
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(wiremock::matchers::query_param("pageSize", "50"))
        .and(wiremock::matchers::query_param("pageToken", token))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "models": [
                {"name": "models/gemini-2.0-flash", "inputTokenLimit": 1048576, "outputTokenLimit": 8192}
            ]
        })))
        .expect(1)
        .mount(&mock_server)
        .await;

    let provider = GeminiProvider::new(
        "gemini-test".to_string(),
        Some(mock_server.uri()),
        "test-key".to_string(),
        None,
        None,
        HashMap::new(),
    )
    .unwrap();

    let models = provider.list_models().await.unwrap();

    assert_eq!(models.len(), 2);
    assert_eq!(models[0].id, "gemini-1.5-pro");
    assert_eq!(models[1].id, "gemini-2.0-flash");
}

#[tokio::test]
async fn test_stream_flushes_final_unterminated_data_line() {
    let mock_server = MockServer::start().await;

    // Final frame has NO trailing newline: `data: {...}` then EOF.
    let frame = r#"data: {"candidates":[{"content":{"parts":[{"text":"tail"}],"role":"model"},"finishReason":"STOP","index":0}],"responseId":"resp-s","modelVersion":"gemini-test"}"#;

    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-test:streamGenerateContent"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(frame),
        )
        .expect(1)
        .mount(&mock_server)
        .await;

    let provider = GeminiProvider::new(
        "gemini-test".to_string(),
        Some(mock_server.uri()),
        "test-key".to_string(),
        None,
        None,
        HashMap::new(),
    )
    .unwrap();

    let mut request = make_request("gemini-test", None);
    request.stream = true;

    let stream = provider.chat_completion_stream(request).await.unwrap();
    let collected: Vec<_> = stream.collect().await;

    assert_eq!(
        collected.len(),
        1,
        "EOF should flush the unterminated final data line"
    );
    let event = collected[0].as_ref().expect("flushed frame should be Ok");
    let json: serde_json::Value = serde_json::from_str(&event.data).unwrap();
    assert_eq!(json["choices"][0]["delta"]["content"], "tail");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn test_stream_accepts_data_prefix_without_space() {
    let mock_server = MockServer::start().await;

    // `data:` with no space (one optional space per the SSE spec).
    let frame = r#"data:{"candidates":[{"content":{"parts":[{"text":"nospace"}],"role":"model"},"index":0}],"responseId":"resp-ns"}"#;

    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-test:streamGenerateContent"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("{}\n", frame)),
        )
        .expect(1)
        .mount(&mock_server)
        .await;

    let provider = GeminiProvider::new(
        "gemini-test".to_string(),
        Some(mock_server.uri()),
        "test-key".to_string(),
        None,
        None,
        HashMap::new(),
    )
    .unwrap();

    let mut request = make_request("gemini-test", None);
    request.stream = true;

    let stream = provider.chat_completion_stream(request).await.unwrap();
    let collected: Vec<_> = stream.collect().await;

    assert_eq!(collected.len(), 1, "data: without space should parse");
    let event = collected[0].as_ref().expect("frame should be Ok");
    let json: serde_json::Value = serde_json::from_str(&event.data).unwrap();
    assert_eq!(json["choices"][0]["delta"]["content"], "nospace");
}

#[test]
fn test_sse_data_payload_accepts_optional_space() {
    assert_eq!(
        sse_data_payload(r#"data: {"a":1}"#),
        Some(r#"{"a":1}"#)
    );
    assert_eq!(sse_data_payload(r#"data:{"a":1}"#), Some(r#"{"a":1}"#));
    assert_eq!(sse_data_payload("data:"), None);
    assert_eq!(sse_data_payload("data:   "), None);
    assert_eq!(sse_data_payload(": keep-alive"), None);
    assert_eq!(sse_data_payload(""), None);
}
}
