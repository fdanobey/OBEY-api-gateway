//! Search executor — dispatches search commands to the Codex upstream.
//!
//! Tasks 4.1–4.4: struct, constructor, input validation, HTTP dispatch with
//! OAuth authentication, retry logic, timeout handling, and metrics.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;
use uuid::Uuid;

use crate::codex::jwt::extract_chatgpt_account_id;
use crate::codex::search::metrics::SearchMetrics;
use crate::codex::search::models::{
    CodexSearchArgs, CodexSearchRequest, CodexSearchRequestCommands, CodexWebArgs,
    CodexWebCommands, ResponseLength, ToolResult,
};
use crate::oauth::{OAuthManager, UsageTracker};

const SEARCH_MODEL: &str = "gpt-4o";
const MAX_RESULT_CHARS: usize = 4000;
const TRUNCATION_SUFFIX: &str = "[truncated]";
const MAX_LOG_BODY_CHARS: usize = 500;
const SERVER_ERROR_BACKOFF: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(3)];
const MAX_SEARCH_QUERY_ENTRIES: usize = 4;
const MEDIUM_UPGRADE_THRESHOLD: usize = 3;

#[async_trait]
pub trait Sleeper: Send + Sync {
    async fn sleep(&self, duration: Duration);
}

pub struct TokioSleeper;

#[async_trait]
impl Sleeper for TokioSleeper {
    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

/// Executes `codex_search` and `codex_web` tool calls against the Codex
/// upstream search endpoint.
pub struct SearchExecutor {
    http: reqwest::Client,
    oauth: Arc<OAuthManager>,
    usage_tracker: Arc<UsageTracker>,
    metrics: Arc<SearchMetrics>,
    base_url: String,
    timeout: Duration,
    sleeper: Arc<dyn Sleeper>,
}

impl SearchExecutor {
    pub fn new(
        http: reqwest::Client,
        oauth: Arc<OAuthManager>,
        usage_tracker: Arc<UsageTracker>,
        metrics: Arc<SearchMetrics>,
        base_url: String,
        timeout: Duration,
    ) -> Self {
        Self {
            http,
            oauth,
            usage_tracker,
            metrics,
            base_url,
            timeout,
            sleeper: Arc::new(TokioSleeper),
        }
    }

    #[allow(dead_code)]
    pub fn with_sleeper(
        http: reqwest::Client,
        oauth: Arc<OAuthManager>,
        usage_tracker: Arc<UsageTracker>,
        metrics: Arc<SearchMetrics>,
        base_url: String,
        timeout: Duration,
        sleeper: Arc<dyn Sleeper>,
    ) -> Self {
        Self {
            http,
            oauth,
            usage_tracker,
            metrics,
            base_url,
            timeout,
            sleeper,
        }
    }

/// Record an execution metric for a tool that was rejected before
/// dispatch (e.g. argument parse or validation failure in the
/// interceptor). Mirrors the recording performed on the executor's
/// own error paths so rejected calls are not undercounted.
pub fn record_rejected(&self, tool: &str) {
 self.metrics.record_execution(tool);
}

// Reserved keys that `build_web_request` filters out of
// `unknown_commands` before forwarding them as `commands.extra`.
const WEB_RESERVED_COMMAND_KEYS: [&str; 5] = [
 "search_query", "open", "find", "click", "response_length",
];

/// Execute a `codex_search` tool call.
pub async fn execute_search(&self, args: CodexSearchArgs) -> ToolResult {
    if let Err(e) = Self::validate_search_args(&args) {
        self.metrics.record_execution("codex_search");
        return e;
    }

    let request = Self::build_search_request(args);

    let result = self.dispatch_upstream("codex_search", &request).await;
    self.metrics.record_execution("codex_search");
    result
}

/// Execute a `codex_search` tool call with exactly one upstream attempt: no
/// auth-refresh retry and no server-error retry. For callers that own their
/// own retry policy (the web-search backend contract is single-attempt; the
/// model's re-calls are the retry loop).
pub async fn execute_search_once(&self, args: CodexSearchArgs) -> ToolResult {
    if let Err(e) = Self::validate_search_args(&args) {
        self.metrics.record_execution("codex_search");
        return e;
    }

    let request = Self::build_search_request(args);

    let result = self.dispatch_upstream_once("codex_search", &request).await;
    self.metrics.record_execution("codex_search");
    result
}

    /// Execute a `codex_web` tool call.
    pub async fn execute_web(&self, args: CodexWebArgs) -> ToolResult {
        if let Err(e) = Self::validate_web_args(&args) {
            self.metrics.record_execution("codex_web");
            return e;
        }

        let session_id = args
            .session_id
            .clone()
            .unwrap_or_else(|| Uuid::new_v4().to_string());

        let request = Self::build_web_request(&args, &session_id);

        let mut result = self.dispatch_upstream("codex_web", &request).await;
        self.metrics.record_execution("codex_web");
        if result.session_id.is_none() {
            result.session_id = Some(session_id);
        }
        result
    }

    /// Build the upstream request for a `codex_web` call: merges forwarded
    /// unknown commands into `commands.extra` and upgrades
    /// `response_length` to medium when more than 3 `search_query` entries
    /// ride along with a short or absent hint (upstream requirement).
    fn build_web_request(args: &CodexWebArgs, session_id: &str) -> CodexSearchRequest {
        let (search_query, open, find, click) = match &args.commands {
            Some(c) => (c.search_query.clone(), c.open.clone(), c.find.clone(), c.click.clone()),
            None => (None, None, None, None),
        };

        let response_length = match &search_query {
            Some(sq) if sq.len() > MEDIUM_UPGRADE_THRESHOLD => match &args.response_length {
                None => Some(ResponseLength::medium()),
                Some(rl) if rl.as_str() == "short" => Some(ResponseLength::medium()),
                other => other.clone(),
            },
            _ => args
                .response_length
                .clone()
                .or(Some(ResponseLength::medium())),
        };

        let mut extra = args.unknown_commands.clone().unwrap_or_default();
        extra.remove("search_query");
        extra.remove("open");
        extra.remove("find");
        extra.remove("click");
        extra.remove("response_length");

        CodexSearchRequest {
            id: session_id.to_string(),
            model: SEARCH_MODEL.to_string(),
            commands: CodexSearchRequestCommands {
                search_query,
                open,
                find,
                click,
                response_length,
                extra,
            },
            extra: serde_json::Map::new(),
        }
    }

fn build_search_request(args: CodexSearchArgs) -> CodexSearchRequest {
    let commands = CodexSearchRequestCommands {
        search_query: Some(vec![crate::codex::search::models::SearchQueryCommand {
            q: args.q,
            domains: args.domains,
            recency: args.recency,
        }]),
        open: None,
        find: None,
        click: None,
        response_length: Some(args.response_length.unwrap_or_else(ResponseLength::short)),
        extra: serde_json::Map::new(),
    };

    CodexSearchRequest {
        id: Uuid::new_v4().to_string(),
        model: SEARCH_MODEL.to_string(),
        commands,
        extra: serde_json::Map::new(),
    }
}

async fn dispatch_upstream(&self, tool: &str, request: &CodexSearchRequest) -> ToolResult {
    let body = match serde_json::to_value(request) {
        Ok(v) => v,
        Err(_) => return Self::error_tool_result("Search request serialization failed"),
    };

    let access_token = match self.oauth.get_access_token().await {
        Some(t) => t,
        None => return Self::error_tool_result("Search authentication unavailable."),
    };

    let account_id = match extract_chatgpt_account_id(&access_token) {
        Ok(id) => id,
        Err(_) => return Self::error_tool_result("Search authentication configuration error."),
    };

    match self
        .send_with_retry(tool, &access_token, &account_id, &body)
        .await
    {
        Ok(content) => {
            let normalized = normalize_search_response(&content);
            ToolResult {
                content: truncate_content(&normalized),
                is_error: false,
                session_id: None,
            }
        }
        Err(tool_err) => tool_err,
    }
}

/// Single-attempt dispatch: same auth resolution as `dispatch_upstream` but
/// wraps `send_once` directly, bypassing the 401-refresh loop and the
/// server-error retry loop.
async fn dispatch_upstream_once(&self, tool: &str, request: &CodexSearchRequest) -> ToolResult {
    let body = match serde_json::to_value(request) {
        Ok(v) => v,
        Err(_) => return Self::error_tool_result("Search request serialization failed"),
    };

    let access_token = match self.oauth.get_access_token().await {
        Some(t) => t,
        None => return Self::error_tool_result("Search authentication unavailable."),
    };

    let account_id = match extract_chatgpt_account_id(&access_token) {
        Ok(id) => id,
        Err(_) => return Self::error_tool_result("Search authentication configuration error."),
    };

    match self
        .send_once(tool, &access_token, &account_id, &body)
        .await
    {
        SendOutcome::Success(content, latency_ms, headers) => {
            self.metrics.record_latency(tool, latency_ms);
            self.usage_tracker.update_from_headers(&headers).await;
            let normalized = normalize_search_response(&content);
            ToolResult {
                content: truncate_content(&normalized),
                is_error: false,
                session_id: None,
            }
        }
        SendOutcome::AuthError(_status, latency_ms, headers) => {
            self.metrics.record_latency(tool, latency_ms);
            self.usage_tracker.update_from_headers(&headers).await;
            Self::error_tool_result("Search authentication failed.")
        }
        SendOutcome::RateLimited(retry_after, latency_ms, headers) => {
            self.metrics.record_latency(tool, latency_ms);
            self.usage_tracker.update_from_headers(&headers).await;
            let msg = if let Some(ra) = retry_after {
                format!("Search request was rate limited. Retry-After: {ra}.")
            } else {
                "Search request was rate limited.".to_string()
            };
            Self::error_tool_result(&msg)
        }
        SendOutcome::ServerError(status, latency_ms, headers) => {
            self.metrics.record_latency(tool, latency_ms);
            if let Some(h) = headers {
                self.usage_tracker.update_from_headers(&h).await;
            }
            Self::error_tool_result(&format!(
                "Search service is temporarily unavailable (HTTP {status})."
            ))
        }
        SendOutcome::NonRetryableError(msg) => Self::error_tool_result(&msg),
        SendOutcome::Timeout => {
            let secs = self.timeout.as_secs();
            Self::error_tool_result(&format!(
                "Search request timed out after {secs} seconds."
            ))
        }
        SendOutcome::ConnectionError => Self::error_tool_result(
            "Search service is temporarily unavailable.",
        ),
        SendOutcome::InvalidRefId => {
            Self::error_tool_result("Search reference was not found.")
        }
    }
}

    async fn send_with_retry(
        &self,
        tool: &str,
        access_token: &str,
        account_id: &str,
        body: &Value,
    ) -> Result<String, ToolResult> {
        let mut current_token = access_token.to_string();
        let mut current_account_id = account_id.to_string();
        let mut auth_retried = false;
        let mut server_error_attempts = 0u32;

        for server_attempt in 0..3u32 {
            if server_attempt > 0 {
                let backoff = SERVER_ERROR_BACKOFF[(server_attempt - 1) as usize];
                self.sleeper.sleep(backoff).await;
            }

            let result = loop {
                let inner = self
                    .send_once(tool, &current_token, &current_account_id, body)
                    .await;

                match inner {
                    SendOutcome::AuthError(status, latency_ms, headers)
                        if !auth_retried && status == 401 =>
                    {
                        self.metrics.record_latency(tool, latency_ms);
                        self.usage_tracker.update_from_headers(&headers).await;
                        auth_retried = true;
                        match self.oauth.force_refresh().await {
                            Ok(new_token) => match extract_chatgpt_account_id(&new_token) {
                                Ok(new_account_id) => {
                                    current_token = new_token;
                                    current_account_id = new_account_id;
                                    continue;
                                }
                                Err(_) => {
                                    break SendOutcome::AuthError(status, latency_ms, headers);
                                }
                            },
                            Err(_) => {
                                break SendOutcome::AuthError(status, latency_ms, headers);
                            }
                        }
                    }
                    other => break other,
                }
            };

            match result {
                SendOutcome::Success(content, latency_ms, headers) => {
                    self.metrics.record_latency(tool, latency_ms);
                    self.usage_tracker.update_from_headers(&headers).await;
                    return Ok(content);
                }
                SendOutcome::AuthError(_status, latency_ms, headers) => {
                    self.metrics.record_latency(tool, latency_ms);
                    self.usage_tracker.update_from_headers(&headers).await;
                    return Err(Self::error_tool_result("Search authentication failed."));
                }
                SendOutcome::RateLimited(retry_after, latency_ms, headers) => {
                    self.metrics.record_latency(tool, latency_ms);
                    self.usage_tracker.update_from_headers(&headers).await;
                    let msg = if let Some(ra) = retry_after {
                        format!("Search request was rate limited. Retry-After: {ra}.")
                    } else {
                        "Search request was rate limited.".to_string()
                    };
                    return Err(Self::error_tool_result(&msg));
                }
                SendOutcome::ServerError(status, latency_ms, headers) => {
                    self.metrics.record_latency(tool, latency_ms);
                    if let Some(h) = headers {
                        self.usage_tracker.update_from_headers(&h).await;
                    }
                    server_error_attempts += 1;
                    if server_attempt >= 2 {
                        return Err(Self::error_tool_result(&format!(
"Search service is temporarily unavailable after {server_error_attempts} attempts (HTTP {status})."
)));
                    }
                    tracing::warn!(
                        tool,
                        status,
                        attempt = server_attempt + 1,
                        "Upstream server error, will retry"
                    );
                }
                SendOutcome::NonRetryableError(msg) => {
                    return Err(Self::error_tool_result(&msg));
                }
                SendOutcome::Timeout => {
                    let secs = self.timeout.as_secs();
                    return Err(Self::error_tool_result(&format!(
                        "Search request timed out after {secs} seconds."
                    )));
                }
                SendOutcome::ConnectionError => {
                    return Err(Self::error_tool_result(
                        "Search service is temporarily unavailable.",
                    ));
                }
                SendOutcome::InvalidRefId => {
                    return Err(Self::error_tool_result("Search reference was not found."));
                }
            }
        }

        Err(Self::error_tool_result(
            "Search service is temporarily unavailable after 3 attempts.",
        ))
    }

    async fn send_once(
        &self,
        _tool: &str,
        access_token: &str,
        account_id: &str,
        body: &Value,
    ) -> SendOutcome {
        let start = Instant::now();

    let resp = self
        .http
        .post(&self.base_url)
        .header("authorization", format!("Bearer {access_token}"))
        .header("chatgpt-account-id", account_id)
        .header("content-type", "application/json")
        .header("user-agent", "codex-cli/0.147.0-alpha.6.5")
        .timeout(self.timeout)
        .json(body)
        .send()
        .await;

        let resp = match resp {
            Ok(r) => r,
            Err(e) => {
                if e.is_timeout() {
                    return SendOutcome::Timeout;
                }
                tracing::warn!(error = %e, "Search upstream connection error");
                return SendOutcome::ConnectionError;
            }
        };

        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let latency_ms = start.elapsed().as_millis() as u64;

        if status == 401 || status == 403 {
            return SendOutcome::AuthError(status, latency_ms, headers);
        }

        if status == 429 {
            let retry_after = headers
                .get("retry-after")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse::<u64>().ok());
            return SendOutcome::RateLimited(retry_after, latency_ms, headers);
        }

        if status == 502 || status == 503 || status == 504 {
            let body_text = resp.text().await.unwrap_or_default();
            tracing::warn!(
            status,
            body = %body_text.chars().take(MAX_LOG_BODY_CHARS).collect::<String>(),
            "Search upstream server error"
            );
            return SendOutcome::ServerError(status, latency_ms, Some(headers));
        }

        if !resp.status().is_success() {
            self.metrics.record_latency(_tool, latency_ms);
            self.usage_tracker.update_from_headers(&headers).await;
            let body_text = resp.text().await.unwrap_or_default();
            tracing::warn!(
            status,
            body = %body_text.chars().take(MAX_LOG_BODY_CHARS).collect::<String>(),
            "Search upstream non-2xx"
            );
            if body_text.contains("invalid") && body_text.contains("ref_id") {
                return SendOutcome::InvalidRefId;
            }
            return SendOutcome::NonRetryableError(format!(
                "Search request failed with HTTP {status}."
            ));
        }

        let content = resp.text().await.unwrap_or_default();
        SendOutcome::Success(content, latency_ms, headers)
    }

    /// Validate `codex_search` tool arguments.
    pub fn validate_search_args(args: &CodexSearchArgs) -> Result<(), ToolResult> {
        if let Err(msg) = Self::validate_query(&args.q) {
            return Err(Self::error_tool_result(&msg));
        }
        if let Err(msg) = Self::validate_domains(&args.domains) {
            return Err(Self::error_tool_result(&msg));
        }
        if let Err(msg) = Self::validate_recency(&args.recency) {
            return Err(Self::error_tool_result(&msg));
        }
        Ok(())
    }

    /// Validate `codex_web` tool arguments.
    pub fn validate_web_args(args: &CodexWebArgs) -> Result<(), ToolResult> {
        if let Some(session_id) = &args.session_id {
            if session_id.chars().count() > 128 {
                return Err(Self::error_tool_result("Session ID exceeds 128 characters"));
            }
        }
        if let Some(commands) = &args.commands {
            Self::validate_web_commands(commands)?;
        }
 let has_known_commands = args.commands.as_ref().is_some_and(|c| {
 c.search_query.is_some() || c.open.is_some() || c.find.is_some() || c.click.is_some()
 });
 // Effective unknown set: keys in `unknown_commands` that are not
 // reserved command keys. `build_web_request` strips the reserved
 // keys before dispatch, so a nonempty map containing only reserved
 // keys would otherwise pass validation and dispatch an empty
 // command set (finding 2).
 let has_effective_unknown_commands = args
 .unknown_commands
 .as_ref()
 .is_some_and(|m| m.keys().any(|k| !Self::WEB_RESERVED_COMMAND_KEYS.contains(&k.as_str())));
 if !has_known_commands && !has_effective_unknown_commands {
 return Err(Self::error_tool_result(
 "codex_web requires at least one command in commands",
 ));
 }
 Ok(())
    }

    fn validate_web_commands(commands: &CodexWebCommands) -> Result<(), ToolResult> {
        if let Some(sq) = &commands.search_query {
            if sq.len() > MAX_SEARCH_QUERY_ENTRIES {
                return Err(Self::error_tool_result(
                    "search_query supports at most 4 entries per call",
                ));
            }
            for cmd in sq {
                if let Err(msg) = Self::validate_query(&cmd.q) {
                    return Err(Self::error_tool_result(&msg));
                }
                if let Err(msg) = Self::validate_domains(&cmd.domains) {
                    return Err(Self::error_tool_result(&msg));
                }
                if let Err(msg) = Self::validate_recency(&cmd.recency) {
                    return Err(Self::error_tool_result(&msg));
                }
            }
        }
        if let Some(v) = &commands.open {
            if v.len() > 10 {
                return Err(Self::error_tool_result("Command array exceeds 10 entries"));
            }
        }
        if let Some(v) = &commands.find {
            if v.len() > 10 {
                return Err(Self::error_tool_result("Command array exceeds 10 entries"));
            }
        }
        if let Some(v) = &commands.click {
            if v.len() > 10 {
                return Err(Self::error_tool_result("Command array exceeds 10 entries"));
            }
        }
        Ok(())
    }

    fn validate_query(q: &str) -> Result<(), String> {
        let len = q.chars().count();
        if len == 0 {
            return Err("Search query is required".to_string());
        }
        if len > 2000 {
            return Err("Search query exceeds 2000 characters".to_string());
        }
        Ok(())
    }

    fn validate_domains(domains: &Option<Vec<String>>) -> Result<(), String> {
        match domains {
            None => Ok(()),
            Some(d) => {
                if d.len() > 10 {
                    return Err("Domains list exceeds 10 entries".to_string());
                }
                Ok(())
            }
        }
    }

    fn validate_recency(recency: &Option<u32>) -> Result<(), String> {
        match recency {
            None => Ok(()),
            Some(r) => {
                if *r < 1 || *r > 365 {
                    return Err("Recency must be between 1 and 365 days".to_string());
                }
                Ok(())
            }
        }
    }

    fn error_tool_result(msg: &str) -> ToolResult {
        ToolResult {
            content: msg.to_string(),
            is_error: true,
            session_id: None,
        }
    }
}

enum SendOutcome {
    Success(String, u64, reqwest::header::HeaderMap),
    AuthError(u16, u64, reqwest::header::HeaderMap),
    RateLimited(Option<u64>, u64, reqwest::header::HeaderMap),
    ServerError(u16, u64, Option<reqwest::header::HeaderMap>),
    NonRetryableError(String),
    Timeout,
    ConnectionError,
    InvalidRefId,
}

fn truncate_content(content: &str) -> String {
    let char_count = content.chars().count();
    if char_count <= MAX_RESULT_CHARS {
        return content.to_string();
    }
    let truncated: String = content.chars().take(MAX_RESULT_CHARS).collect();
    format!("{truncated}{TRUNCATION_SUFFIX}")
}

/// Normalize the raw upstream search response into a readable text block
/// for the model. The endpoint returns JSON with an `encrypted_output`
/// blob (opaque to the model) alongside structured `results` and an
/// optional plaintext `output` field. We extract the useful parts and
/// discard the encrypted payload so the model gets actionable content.
fn normalize_search_response(raw: &str) -> String {
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(_) => return raw.to_string(),
    };

    let mut parts: Vec<String> = Vec::new();

    if let Some(output) = parsed.get("output").and_then(|v| v.as_str()) {
        if !output.trim().is_empty() {
            parts.push(output.trim().to_string());
        }
    }

    if let Some(results) = parsed.get("results").and_then(|v| v.as_array()) {
        if !results.is_empty() {
            parts.push("\nSearch results:".to_string());
            for (i, item) in results.iter().enumerate() {
                let title = item.get("title").and_then(|v| v.as_str()).unwrap_or("");
                let url = item.get("url").and_then(|v| v.as_str()).unwrap_or("");
                let snippet = item.get("snippet").and_then(|v| v.as_str()).unwrap_or("");
                let ref_id = item.get("ref_id").and_then(|v| v.as_str()).unwrap_or("");
                let mut line = format!("[{}] ", i + 1);
                if !title.is_empty() {
                    line.push_str(title);
                }
                if !url.is_empty() {
                    line.push_str(&format!(" - {url}"));
                }
                if !ref_id.is_empty() {
                    line.push_str(&format!(" (ref_id: {ref_id})"));
                }
                if !snippet.is_empty() {
                    line.push_str(&format!("\n    {snippet}"));
                }
                parts.push(line);
            }
        }
    }

    if parts.is_empty() {
        return raw.to_string();
    }

    parts.join("\n")
}

#[cfg(test)]
mod tests {
 use super::*;
 use crate::codex::search::models::{
 ClickCommand, FindCommand, OpenCommand, SearchQueryCommand,
 };

 fn make_executor_with_metrics(
 metrics: &mut Arc<SearchMetrics>,
 ) -> SearchExecutor {
 let store = crate::oauth::OAuthTokenStore::new(
 std::env::temp_dir().join(format!("oauth-test-{}", uuid::Uuid::new_v4())),
 );
 let oauth = Arc::new(OAuthManager::new(store, reqwest::Client::new()));
 let usage_tracker = Arc::new(UsageTracker::new());
 *metrics = Arc::new(SearchMetrics::new());
 SearchExecutor::new(
 reqwest::Client::new(),
 oauth,
 usage_tracker,
 metrics.clone(),
 "http://localhost/search".to_string(),
 Duration::from_secs(15),
 )
 }

 #[test]
 fn record_rejected_increments_execution_metrics() {
 let mut metrics = Arc::new(SearchMetrics::new());
 let executor = make_executor_with_metrics(&mut metrics);
 executor.record_rejected("codex_search");
 executor.record_rejected("codex_web");
 executor.record_rejected("codex_web");

 let mut out = String::new();
 metrics.write_prometheus(&mut out);
 assert!(out
 .contains("obey_codex_search_tool_executions_total{tool=\"codex_search\"} 1\n"));
 assert!(out
 .contains("obey_codex_search_tool_executions_total{tool=\"codex_web\"} 2\n"));
 }

 fn domains(n: usize) -> Option<Vec<String>> {
        Some((0..n).map(|i| format!("example{i}.com")).collect())
    }

    #[test]
    fn domains_length_10_accepted() {
    let args = CodexSearchArgs {
        q: "hello".to_string(),
        domains: domains(10),
        recency: None,
        response_length: None,
    };
    assert!(SearchExecutor::validate_search_args(&args).is_ok());
}

    #[test]
    fn domains_length_11_rejected() {
    let args = CodexSearchArgs {
        q: "hello".to_string(),
        domains: domains(11),
        recency: None,
        response_length: None,
    };
    let err = SearchExecutor::validate_search_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Domains list exceeds 10 entries");
    }

    #[test]
    fn query_length_exactly_2000_accepted() {
        let q = "a".repeat(2000);
        let args = CodexSearchArgs {
            q,
            domains: None,
            recency: None,
        response_length: None,
        };
        assert!(SearchExecutor::validate_search_args(&args).is_ok());
    }

    #[test]
    fn query_length_2001_rejected() {
        let q = "a".repeat(2001);
        let args = CodexSearchArgs {
            q,
            domains: None,
            recency: None,
        response_length: None,
        };
        let err = SearchExecutor::validate_search_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Search query exceeds 2000 characters");
    }

    #[test]
    fn recency_1_accepted() {
        let args = CodexSearchArgs {
            q: "hello".to_string(),
            domains: None,
            recency: Some(1),
        response_length: None,
        };
        assert!(SearchExecutor::validate_search_args(&args).is_ok());
    }

    #[test]
    fn recency_365_accepted() {
        let args = CodexSearchArgs {
            q: "hello".to_string(),
            domains: None,
            recency: Some(365),
        response_length: None,
        };
        assert!(SearchExecutor::validate_search_args(&args).is_ok());
    }

    #[test]
    fn recency_0_rejected() {
        let args = CodexSearchArgs {
            q: "hello".to_string(),
            domains: None,
            recency: Some(0),
        response_length: None,
        };
        let err = SearchExecutor::validate_search_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Recency must be between 1 and 365 days");
    }

    #[test]
    fn recency_366_rejected() {
        let args = CodexSearchArgs {
            q: "hello".to_string(),
            domains: None,
            recency: Some(366),
        response_length: None,
        };
        let err = SearchExecutor::validate_search_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Recency must be between 1 and 365 days");
    }

    #[test]
    fn empty_query_rejected() {
        let args = CodexSearchArgs {
            q: String::new(),
            domains: None,
            recency: None,
        response_length: None,
        };
        let err = SearchExecutor::validate_search_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Search query is required");
    }

    #[test]
    fn web_args_valid() {
    let args = CodexWebArgs {
        session_id: Some("sess123".to_string()),
        commands: Some(CodexWebCommands {
            search_query: Some(vec![SearchQueryCommand {
                q: "rust async".to_string(),
                domains: Some(vec!["rust-lang.org".to_string()]),
                recency: Some(7),
            }]),
            open: Some(vec![OpenCommand {
                ref_id: "1".to_string(),
                lineno: None,
            }]),
            find: Some(vec![FindCommand {
                ref_id: "1".to_string(),
                pattern: "tokio".to_string(),
            }]),
            click: Some(vec![ClickCommand {
                ref_id: "1".to_string(),
                id: None,
            }]),
        }),
        response_length: None,
        unknown_commands: None,
    };
        assert!(SearchExecutor::validate_web_args(&args).is_ok());
    }

    #[test]
    fn web_command_array_exceeds_10_rejected() {
        let open: Vec<OpenCommand> = std::iter::repeat_with(|| OpenCommand {
            ref_id: "1".to_string(),
            lineno: None,
        })
        .take(11)
        .collect();
        let args = CodexWebArgs {
            session_id: None,
            commands: Some(CodexWebCommands {
                search_query: None,
                open: Some(open),
                find: None,
                click: None,
            }),
            response_length: None,
            unknown_commands: None,
        };
        let err = SearchExecutor::validate_web_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Command array exceeds 10 entries");
    }

    #[test]
    fn web_session_id_too_long_rejected() {
    let sid = "a".repeat(129);
    let args = CodexWebArgs {
        session_id: Some(sid),
        commands: None,
        response_length: None,
        unknown_commands: None,
    };
        let err = SearchExecutor::validate_web_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "Session ID exceeds 128 characters");
    }

    #[test]
    fn web_session_id_128_accepted() {
        let sid = "a".repeat(128);
        let mut unknown = serde_json::Map::new();
        unknown.insert("weather".to_string(), serde_json::json!({"city": "Oslo"}));
        let args = CodexWebArgs {
            session_id: Some(sid),
            commands: None,
            response_length: None,
            unknown_commands: Some(unknown),
        };
        assert!(SearchExecutor::validate_web_args(&args).is_ok());
    }

    fn search_queries(n: usize) -> Vec<SearchQueryCommand> {
        (0..n)
            .map(|i| SearchQueryCommand {
                q: format!("query {i}"),
                domains: None,
                recency: None,
            })
            .collect()
    }

    #[test]
    fn web_search_query_5_entries_rejected() {
        let args = CodexWebArgs {
            session_id: None,
            commands: Some(CodexWebCommands {
                search_query: Some(search_queries(5)),
                open: None,
                find: None,
                click: None,
            }),
            response_length: None,
            unknown_commands: None,
        };
        let err = SearchExecutor::validate_web_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "search_query supports at most 4 entries per call");
    }

    #[test]
    fn web_search_query_4_entries_accepted_and_response_length_upgraded() {
        let args = CodexWebArgs {
            session_id: None,
            commands: Some(CodexWebCommands {
                search_query: Some(search_queries(4)),
                open: None,
                find: None,
                click: None,
            }),
            response_length: None,
            unknown_commands: None,
        };
        assert!(SearchExecutor::validate_web_args(&args).is_ok());
        let request = SearchExecutor::build_web_request(&args, "sess");
        assert_eq!(
            request.commands.response_length,
            Some(ResponseLength::medium())
        );

        let mut short_args = args.clone();
        short_args.response_length = Some(ResponseLength::short());
        let request = SearchExecutor::build_web_request(&short_args, "sess");
        assert_eq!(
            request.commands.response_length,
            Some(ResponseLength::medium())
        );
    }

    #[test]
    fn web_search_query_4_entries_long_response_length_preserved() {
        let args = CodexWebArgs {
            session_id: None,
            commands: Some(CodexWebCommands {
                search_query: Some(search_queries(4)),
                open: None,
                find: None,
                click: None,
            }),
            response_length: Some(ResponseLength::long()),
            unknown_commands: None,
        };
 let request = SearchExecutor::build_web_request(&args, "sess");
 assert_eq!(request.commands.response_length, Some(ResponseLength::long()));
 }

#[test]
 fn web_search_query_4_entries_unknown_response_length_preserved_verbatim() {
 let args = CodexWebArgs {
 session_id: None,
 commands: Some(CodexWebCommands {
 search_query: Some(search_queries(4)),
 open: None,
 find: None,
 click: None,
 }),
 response_length: Some(ResponseLength::from_string("verbose".to_string())),
 unknown_commands: None,
 };
 let request = SearchExecutor::build_web_request(&args, "sess");
 assert_eq!(
 request.commands.response_length,
 Some(ResponseLength::from_string("verbose".to_string()))
 );
 }

#[test]
 fn web_search_query_3_entries_short_response_length_preserved() {
 let args = CodexWebArgs {
 session_id: None,
 commands: Some(CodexWebCommands {
 search_query: Some(search_queries(3)),
 open: None,
 find: None,
 click: None,
 }),
 response_length: Some(ResponseLength::short()),
 unknown_commands: None,
 };
 let request = SearchExecutor::build_web_request(&args, "sess");
 assert_eq!(request.commands.response_length, Some(ResponseLength::short()));
 }

    #[test]
    fn unknown_commands_forwarded_into_request_commands() {
        let mut unknown = serde_json::Map::new();
        unknown.insert("finance".to_string(), serde_json::json!({"ticker": "AAPL"}));
        unknown.insert("weather".to_string(), serde_json::json!({"city": "Oslo"}));
        let args = CodexWebArgs {
            session_id: Some("sess-forward".to_string()),
            commands: Some(CodexWebCommands {
                search_query: Some(search_queries(1)),
                open: None,
                find: None,
                click: None,
            }),
            response_length: None,
            unknown_commands: Some(unknown),
        };
        let request = SearchExecutor::build_web_request(&args, "sess-forward");
        let body = serde_json::to_value(&request).unwrap();
        let commands = body.get("commands").unwrap();
        assert_eq!(
            commands.get("finance"),
            Some(&serde_json::json!({"ticker": "AAPL"}))
        );
        assert_eq!(
            commands.get("weather"),
            Some(&serde_json::json!({"city": "Oslo"}))
        );
        assert!(commands.get("search_query").is_some());
    }

    #[test]
    fn unknown_commands_only_builds_valid_forward_request() {
        let mut unknown = serde_json::Map::new();
        unknown.insert("sports".to_string(), serde_json::json!({"league": "NFL"}));
        let args = CodexWebArgs {
            session_id: None,
            commands: None,
            response_length: None,
            unknown_commands: Some(unknown),
        };
        assert!(SearchExecutor::validate_web_args(&args).is_ok());
        let request = SearchExecutor::build_web_request(&args, "sess-only");
        let body = serde_json::to_value(&request).unwrap();
        let commands = body.get("commands").unwrap();
        assert_eq!(
            commands.get("sports"),
            Some(&serde_json::json!({"league": "NFL"}))
        );
        assert!(commands.get("search_query").is_none());
        assert!(commands.get("open").is_none());
        assert!(commands.get("find").is_none());
        assert!(commands.get("click").is_none());
    }

    #[test]
    fn web_empty_commands_rejected() {
        let args = CodexWebArgs {
            session_id: None,
            commands: None,
            response_length: None,
            unknown_commands: None,
        };
        let err = SearchExecutor::validate_web_args(&args).unwrap_err();
        assert!(err.is_error);
        assert_eq!(err.content, "codex_web requires at least one command in commands");

        let empty_unknown = CodexWebArgs {
            session_id: None,
            commands: None,
            response_length: None,
            unknown_commands: Some(serde_json::Map::new()),
        };
 let err = SearchExecutor::validate_web_args(&empty_unknown).unwrap_err();
 assert!(err.is_error);
 assert_eq!(err.content, "codex_web requires at least one command in commands");

 let reserved_only = CodexWebArgs {
 session_id: None,
 commands: None,
 response_length: None,
 unknown_commands: Some({
 let mut m = serde_json::Map::new();
 m.insert("search_query".to_string(), serde_json::json!({"junk": true}));
 m.insert("open".to_string(), serde_json::json!({"junk": true}));
 m.insert("find".to_string(), serde_json::json!({"junk": true}));
 m.insert("click".to_string(), serde_json::json!({"junk": true}));
 m.insert("response_length".to_string(), serde_json::json!("short"));
 m
 }),
 };
 let err = SearchExecutor::validate_web_args(&reserved_only).unwrap_err();
 assert!(err.is_error);
 assert_eq!(err.content, "codex_web requires at least one command in commands");
 }

    #[test]
    fn web_known_command_key_in_unknown_commands_is_dropped() {
        // Normalization filters known keys, but the executor must not
        // forward a colliding key even if one slips through.
        let mut unknown = serde_json::Map::new();
        unknown.insert("search_query".to_string(), serde_json::json!({"junk": true}));
        let args = CodexWebArgs {
            session_id: None,
            commands: Some(CodexWebCommands {
                search_query: Some(search_queries(1)),
                open: None,
                find: None,
                click: None,
            }),
            response_length: None,
            unknown_commands: Some(unknown),
        };
        let request = SearchExecutor::build_web_request(&args, "sess");
        assert!(!request.commands.extra.contains_key("search_query"));
        let body = serde_json::to_value(&request).unwrap();
        let sq = body
            .get("commands")
            .and_then(|c| c.get("search_query"))
            .and_then(|v| v.as_array())
            .unwrap();
        assert_eq!(sq.len(), 1);
    }

    #[test]
    fn truncation_preserves_utf8_and_adds_suffix() {
        let content = "世".repeat(5000);
        let truncated = truncate_content(&content);
        assert!(truncated.ends_with(TRUNCATION_SUFFIX));
        let without_suffix = truncated.strip_suffix(TRUNCATION_SUFFIX).unwrap();
        assert_eq!(without_suffix.chars().count(), MAX_RESULT_CHARS);
    }

    #[test]
    fn truncation_noop_when_under_limit() {
        let content = "short result";
        let truncated = truncate_content(content);
        assert_eq!(truncated, content);
    }

    mod http_retry_tests {
        use super::*;

        #[test]
        fn send_outcome_server_error_carries_latency_and_headers() {
            let outcome = SendOutcome::ServerError(502, 123, None);
            match outcome {
                SendOutcome::ServerError(status, latency_ms, headers) => {
                    assert_eq!(status, 502);
                    assert_eq!(latency_ms, 123);
                    assert!(headers.is_none());
                }
                _ => panic!("expected ServerError"),
            }
        }

        #[test]
        fn send_outcome_auth_error_carries_latency_and_headers() {
            let outcome = SendOutcome::AuthError(401, 456, reqwest::header::HeaderMap::new());
            match outcome {
                SendOutcome::AuthError(status, latency_ms, _headers) => {
                    assert_eq!(status, 401);
                    assert_eq!(latency_ms, 456);
                }
                _ => panic!("expected AuthError"),
            }
        }

        #[test]
        fn send_outcome_rate_limited_carries_latency_and_headers() {
            let outcome =
                SendOutcome::RateLimited(Some(30), 789, reqwest::header::HeaderMap::new());
            match outcome {
                SendOutcome::RateLimited(retry_after, latency_ms, _headers) => {
                    assert_eq!(retry_after, Some(30));
                    assert_eq!(latency_ms, 789);
                }
                _ => panic!("expected RateLimited"),
            }
        }

        #[test]
        fn send_outcome_non_retryable_error_message_used() {
            let outcome = SendOutcome::NonRetryableError("Custom error".to_string());
            match outcome {
                SendOutcome::NonRetryableError(msg) => {
                    assert_eq!(msg, "Custom error");
                }
                _ => panic!("expected NonRetryableError"),
            }
        }
    }

    mod property_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #![proptest_config(ProptestConfig::with_cases(100))]

            // Feature: codex-search, Property 5: Invalid queries rejected
            #[test]
            fn prop_invalid_queries_rejected(
                q_len in 0u32..=3000u32,
            ) {
                let q = "a".repeat(q_len as usize);
                let args = CodexSearchArgs {
                    q,
                    domains: None,
                    recency: None,
                response_length: None,
                };
                let result = SearchExecutor::validate_search_args(&args);
                let char_len = q_len as usize;
                if char_len == 0 || char_len > 2000 {
                    prop_assert!(result.is_err(), "should reject q_len={}", q_len);
                    let err = result.unwrap_err();
                    prop_assert!(err.is_error);
                } else {
                    prop_assert!(result.is_ok(), "should accept q_len={}", q_len);
                }
            }

            // Feature: codex-search, Property 6: Invalid recency rejected
            #[test]
            fn prop_invalid_recency_rejected(
                recency in 0u32..=500u32,
            ) {
                let args = CodexSearchArgs {
                    q: "test".to_string(),
                    domains: None,
                    recency: Some(recency),
                response_length: None,
                };
                let result = SearchExecutor::validate_search_args(&args);
                if (1..=365).contains(&recency) {
                    prop_assert!(result.is_ok(), "should accept recency={}", recency);
                } else {
                    prop_assert!(result.is_err(), "should reject recency={}", recency);
                    let err = result.unwrap_err();
                    prop_assert!(err.is_error);
                }
            }

            // Feature: codex-search, Property 7: Truncation prefix preservation
            #[test]
            fn prop_truncation_preserves_prefix(
                content in "[a-zA-Z0-9 ]{1,6000}",
            ) {
                let truncated = truncate_content(&content);
                let char_count = content.chars().count();
                if char_count <= MAX_RESULT_CHARS {
                    prop_assert_eq!(truncated, content);
                } else {
                    prop_assert!(truncated.ends_with(TRUNCATION_SUFFIX));
                    let prefix = truncated.strip_suffix(TRUNCATION_SUFFIX).unwrap();
                    prop_assert_eq!(prefix.chars().count(), MAX_RESULT_CHARS);
                    let original_prefix: String = content.chars().take(MAX_RESULT_CHARS).collect();
                    prop_assert_eq!(prefix, original_prefix);
                }
            }
        }
    }
}