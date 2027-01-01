use axum::{
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    extract::{Path, Query, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use chrono::{DateTime, Utc};
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::VecDeque, sync::Mutex};
use tokio::sync::broadcast;

use crate::compression::stats::{
    sanitize_operational_metadata, CompressionStats, MAX_ENGINE_LABEL_LEN, MAX_MODEL_LEN,
    MAX_PROVIDER_LEN, MAX_REQUEST_ID_LEN,
};
use crate::gateway::AppState;
use crate::logger::LogFilter;

const COMPRESSION_EVENT_CAPACITY: usize = 100;
const COMPRESSION_REPLAY_CAPACITY: usize = 100;
const MEMORY_EVENT_CAPACITY: usize = 100;
const MEMORY_REPLAY_CAPACITY: usize = 100;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryEventType {
    Injection,
    Extraction,
    Eviction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryDashboardEvent {
    pub event_type: MemoryEventType,
    pub namespace: String,
    pub count: u32,
    pub timestamp: String,
}

impl MemoryDashboardEvent {
    pub fn new(event_type: MemoryEventType, namespace: &str, count: u32) -> Self {
        Self {
            event_type,
            namespace: hashed_namespace(namespace),
            count,
            timestamp: Utc::now().to_rfc3339(),
        }
    }
}

pub fn hashed_namespace(namespace: &str) -> String {
    let digest = Sha256::digest(namespace.as_bytes());
    digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

#[derive(Debug)]
pub struct MemoryEventHub {
    sender: broadcast::Sender<MemoryDashboardEvent>,
    replay: Mutex<VecDeque<MemoryDashboardEvent>>,
}

impl MemoryEventHub {
    pub fn new() -> Self {
        let (sender, _) = broadcast::channel(MEMORY_EVENT_CAPACITY);
        Self {
            sender,
            replay: Mutex::new(VecDeque::with_capacity(MEMORY_REPLAY_CAPACITY)),
        }
    }

    pub fn publish(&self, event: MemoryDashboardEvent) {
        let mut replay = self
            .replay
            .lock()
            .expect("memory event replay mutex poisoned");
        if replay.len() == MEMORY_REPLAY_CAPACITY {
            replay.pop_front();
        }
        replay.push_back(event.clone());
        let _ = self.sender.send(event);
    }

    pub fn subscribe(&self) -> MemoryEventSubscription {
        let replay = self
            .replay
            .lock()
            .expect("memory event replay mutex poisoned");
        let receiver = self.sender.subscribe();
        MemoryEventSubscription {
            replay: replay.iter().cloned().collect(),
            receiver,
        }
    }
}

impl Default for MemoryEventHub {
    fn default() -> Self {
        Self::new()
    }
}

impl crate::memory::EvictionEventPublisher for MemoryEventHub {
    fn publish_eviction(&self, namespace: &str, count: u64) {
        self.publish(MemoryDashboardEvent::new(
            MemoryEventType::Eviction,
            namespace,
            u32::try_from(count).unwrap_or(u32::MAX),
        ));
    }
}

pub struct MemoryEventSubscription {
    pub replay: Vec<MemoryDashboardEvent>,
    pub receiver: broadcast::Receiver<MemoryDashboardEvent>,
}

/// Bounded live and replay delivery for content-free compression statistics.
#[derive(Debug)]
pub struct CompressionEventHub {
    sender: broadcast::Sender<CompressionStats>,
    replay: Mutex<VecDeque<CompressionStats>>,
}

impl CompressionEventHub {
    pub fn new() -> Self {
        let (sender, _) = broadcast::channel(COMPRESSION_EVENT_CAPACITY);
        Self {
            sender,
            replay: Mutex::new(VecDeque::with_capacity(COMPRESSION_REPLAY_CAPACITY)),
        }
    }

    pub fn publish(&self, stats: CompressionStats) {
        let stats = sanitize_compression_stats(stats);
        let mut replay = self
            .replay
            .lock()
            .expect("compression event replay mutex poisoned");
        if replay.len() == COMPRESSION_REPLAY_CAPACITY {
            replay.pop_front();
        }
        replay.push_back(stats.clone());
        let _ = self.sender.send(stats);
    }

    pub fn subscribe(&self) -> CompressionEventSubscription {
        let replay = self
            .replay
            .lock()
            .expect("compression event replay mutex poisoned");
        let receiver = self.sender.subscribe();
        CompressionEventSubscription {
            replay: replay.iter().cloned().collect(),
            receiver,
        }
    }
}

impl Default for CompressionEventHub {
    fn default() -> Self {
        Self::new()
    }
}

pub struct CompressionEventSubscription {
    pub replay: Vec<CompressionStats>,
    pub receiver: broadcast::Receiver<CompressionStats>,
}

/// Event emitted by the tool compression middleware after each compression.
///
/// Published to the compression events hub for dashboard WebSocket delivery.
/// Contains all fields required for real-time monitoring of compression activity.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCompressionEvent {
    /// Unique request identifier for correlation.
    pub request_id: String,
    /// Model group the request targeted.
    pub model_group: String,
    /// Effective compression level applied.
    pub level: String,
    /// Estimated token count of the original tools array.
    pub original_tokens: u64,
    /// Estimated token count of the compressed tools array.
    pub compressed_tokens: u64,
    /// Names of compression strategies that were applied.
    pub strategies_applied: Vec<String>,
    /// Number of tools pruned by the Tool Pruner stage.
    pub tools_pruned_count: usize,
    /// Whether the semantic retrieval stage was active for this request.
    pub semantic_retrieval_active: bool,
    /// Names of tools deferred by semantic retrieval (below similarity threshold).
    pub tools_deferred: Vec<String>,
    /// Whether the feedback loop adjusted the compression level for this request.
    pub feedback_adjusted: bool,
}

impl CompressionEventHub {
    /// Publish a tool compression event as a synthetic `CompressionStats` entry
    /// so existing dashboard subscribers receive it alongside normal compression
    /// events.
    pub fn publish_tool_compression(&self, event: ToolCompressionEvent) {
        let tokens_saved = event
            .original_tokens
            .saturating_sub(event.compressed_tokens);
        let savings_percent = if event.original_tokens > 0 {
            (tokens_saved as f64 / event.original_tokens as f64) * 100.0
        } else {
            0.0
        };
        let stats = CompressionStats {
            request_id: event.request_id.clone(),
            provider: event.model_group.clone(),
            model: event.level.clone(),
            original_tokens: event.original_tokens as u32,
            compressed_tokens: event.compressed_tokens as u32,
            savings_percent,
            compression_time_ms: 0,
            level: crate::compression::CompressionLevel::None,
            engines_applied: event.strategies_applied,
            strategies_applied: Vec::new(),
            engine_results: Vec::new(),
            timed_out: false,
            auto_triggered: false,
            cache_downgrade_applied: false,
            tool_definitions_tokens_saved: tokens_saved as u32,
            caveman_applied: false,
            error: false,
        };
        self.publish(stats);
    }
}

fn sanitize_compression_stats(mut stats: CompressionStats) -> CompressionStats {
    stats.request_id = sanitize_operational_metadata(&stats.request_id, MAX_REQUEST_ID_LEN);
    stats.provider = sanitize_operational_metadata(&stats.provider, MAX_PROVIDER_LEN);
    stats.model = sanitize_operational_metadata(&stats.model, MAX_MODEL_LEN);
    stats.engines_applied = stats
        .engines_applied
        .into_iter()
        .map(|engine| sanitize_operational_metadata(&engine, MAX_ENGINE_LABEL_LEN))
        .collect();
    for result in &mut stats.engine_results {
        result.engine_name =
            sanitize_operational_metadata(&result.engine_name, MAX_ENGINE_LABEL_LEN);
    }
    stats
}

#[derive(Embed)]
#[folder = "src/dashboard/static/"]
struct DashboardAssets;

/// Query parameters for the GET /logs endpoint (Req 16.13, 33.6).
#[derive(Debug, Deserialize)]
struct LogQueryParams {
from: Option<String>,
to: Option<String>,
provider: Option<String>,
model: Option<String>,
status_code: Option<u16>,
trace_id: Option<String>,
compression_level: Option<String>,
/// Exact-match prompt-library id filter (prompt-library-versioning
/// spec, Req 4.4).
prompt_id: Option<String>,
    /// Exact-match prompt-library version filter (Req 4.4).
    prompt_version: Option<i64>,
    /// Exact-match coding-tool attribution filter
    /// (per-seat-coding-tool-spend-views spec, Req 5.1); `unattributed`
    /// matches NULL/blank rows.
    client_tool: Option<String>,
    /// Exact-match client wire protocol filter (Req 12.1).
    client_protocol: Option<String>,
    /// Exact-match zero-data-retention enforcement filter (spec
    /// fail-closed-zdr-enforcement).
    zdr_enforced: Option<bool>,
    /// Row cap (Req 11.2): absent means 100, and negative or overflowing
    /// values clamp to the cap — never unlimited.
    limit: Option<i64>,
    /// Opt-in body fetch (Req 11.3): body columns stay out of the SELECT
    /// list unless the caller asks for them.
    #[serde(default)]
    include_bodies: bool,
}

/// Default and ceiling for dashboard log reads (Req 11.2): every read is
/// bounded, even when no `limit` param arrives.
const DEFAULT_LOG_LIMIT: usize = 100;
const MAX_LOG_LIMIT: usize = 1000;
/// Fixed page size of the Errors tab / WS errors feed.
const DASHBOARD_ERRORS_LIMIT: usize = 25;

/// Clamp a client-supplied `limit` (Req 11.2): absent = default, and
/// negative or oversized values become the cap — SQLite treats a
/// negative LIMIT as unlimited, so it must never reach the query.
fn clamp_limit_param(limit: Option<i64>) -> usize {
    match limit {
        None => DEFAULT_LOG_LIMIT,
        Some(value) if value < 0 => MAX_LOG_LIMIT,
        Some(value) => usize::try_from(value)
            .unwrap_or(usize::MAX)
            .min(MAX_LOG_LIMIT),
    }
}

/// Row bound enforced in SQL no matter how the filter was built: a
/// filter carrying no limit still reads a bounded page.
fn effective_limit(limit: Option<usize>) -> usize {
    limit.unwrap_or(DEFAULT_LOG_LIMIT).min(MAX_LOG_LIMIT)
}

/// Fresh READ_ONLY + NO_MUTEX connection with a bounded busy wait —
/// the `cost_reporting::query::open_read_only` discipline (Req 11.1).
/// Lives here until a later task moves it into the logger.
fn read_only_connection(path: &str) -> rusqlite::Result<rusqlite::Connection> {
    crate::logger::read_only_connection(path).map_err(|error| match error {
        crate::logger::LoggerError::Database(rusqlite) => rusqlite,
        other => rusqlite::Error::ToSqlConversionFailure(Box::new(other)),
    })
}

/// SELECT list for dashboard reads (Req 11.3): body columns are only
/// fetched when `include_bodies` is set; the flag shifts every later
/// column index by two (see `log_entry_from_row`).
fn log_select_columns(include_bodies: bool) -> &'static str {
if include_bodies {
"trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost, request_body, response_body, requested_model, responded_model, compression_metadata, memories_injected, memories_stored, injection_tokens, detected_project, cache_read_tokens, cache_creation_tokens, cache_savings_cents, prefix_hash, reasoning_tokens, reasoning_compat_actions, error_class, context_reduction, client_protocol, claude_session_id, input_tokens, output_tokens, key_id, prompt_id, prompt_version, prompt_label, output_cap_metadata, client_tool, guardrail_summary, zdr_enforced, served_model, served_model_mismatch"
} else {
"trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost, requested_model, responded_model, compression_metadata, memories_injected, memories_stored, injection_tokens, detected_project, cache_read_tokens, cache_creation_tokens, cache_savings_cents, prefix_hash, reasoning_tokens, reasoning_compat_actions, error_class, context_reduction, client_protocol, claude_session_id, input_tokens, output_tokens, key_id, prompt_id, prompt_version, prompt_label, output_cap_metadata, client_tool, guardrail_summary, zdr_enforced, served_model, served_model_mismatch"
}
}

fn log_entry_from_row(
row: &rusqlite::Row<'_>,
include_bodies: bool,
) -> rusqlite::Result<crate::logger::LogEntry> {
let shift = if include_bodies { 0 } else { 2 };
let request_body: Option<String> = if include_bodies { row.get(9)? } else { None };
let response_body: Option<String> = if include_bodies { row.get(10)? } else { None };
let compression_json: Option<String> = row.get(13 - shift)?;
let context_reduction_json: Option<String> = row.get(25 - shift)?;
 let responded_model: Option<String> = row.get(12 - shift)?;
 let served_model: Option<String> = row.get(38 - shift)?;
 let served_model_mismatch: bool = row.get::<_, Option<i64>>(39 - shift)?.unwrap_or(0) != 0;
 Ok(crate::logger::LogEntry {
trace_id: row.get(0)?,
timestamp: row
.get(1)
.ok()
.and_then(|seconds| DateTime::from_timestamp(seconds, 0))
.unwrap_or_default(),
method: row.get(2)?,
path: row.get(3)?,
model: row.get(4)?,
provider: row.get(5)?,
status_code: row.get(6)?,
duration_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
cost: row.get(8)?,
request_body,
response_body,
requested_model: row.get(11 - shift)?,
responded_model,
        compression: compression_json
            .as_deref()
            .and_then(|json| serde_json::from_str(json).ok()),
        memories_injected: row.get(14 - shift)?,
        memories_stored: row.get(15 - shift)?,
        injection_tokens: row.get(16 - shift)?,
        detected_project: row.get(17 - shift)?,
        cache_read_tokens: row.get(18 - shift)?,
        cache_creation_tokens: row.get(19 - shift)?,
        cache_savings_cents: row.get(20 - shift)?,
        prefix_hash: row.get(21 - shift)?,
        reasoning_tokens: row
            .get::<_, Option<i64>>(22 - shift)?
            .and_then(|tokens| u32::try_from(tokens).ok()),
        reasoning_compat_actions: row.get(23 - shift)?,
        error_class: row.get(24 - shift)?,
        context_reduction: context_reduction_json
            .as_deref()
            .and_then(|json| serde_json::from_str(json).ok()),
        client_protocol: row.get(26 - shift)?,
        claude_session_id: row.get(27 - shift)?,
        input_tokens: row.get(28 - shift)?,
        output_tokens: row.get(29 - shift)?,
        virtual_key_id: row.get(30 - shift)?,
        prompt_id: row.get(31 - shift)?,
        prompt_version: row.get(32 - shift)?,
        prompt_label: row.get(33 - shift)?,
        output_cap_metadata: row
            .get::<_, Option<String>>(34 - shift)?
            .and_then(|json| serde_json::from_str(&json).ok()),
    client_tool: row.get(35 - shift)?,
    guardrail_summary: row.get(36 - shift)?,
 zdr_enforced: row.get::<_, Option<i64>>(37 - shift)?.unwrap_or(0) != 0,
 served_model,
 served_model_mismatch,
 })
}

/// Reader-side log query on a fresh read-only connection (Req 11.1):
/// never a FIFO writer command. Mirrors the writer's filter semantics
/// (including the `client_protocol` filter, Req 12.1) and always ends
/// in a bounded `LIMIT` (Req 11.2).
fn fetch_log_entries(
    conn: &rusqlite::Connection,
    filter: &LogFilter,
    include_bodies: bool,
) -> rusqlite::Result<Vec<crate::logger::LogEntry>> {
    let mut query = format!(
        "SELECT {} FROM requests WHERE 1=1",
        log_select_columns(include_bodies)
    );
    let mut params: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();

    if let Some(ref trace_id) = filter.trace_id {
        query.push_str(" AND trace_id = ?");
        params.push(Box::new(trace_id.clone()));
    }
    if let Some(start_time) = filter.start_time {
        query.push_str(" AND timestamp >= ?");
        params.push(Box::new(start_time.timestamp()));
    }
    if let Some(end_time) = filter.end_time {
        query.push_str(" AND timestamp <= ?");
        params.push(Box::new(end_time.timestamp()));
    }
    if let Some(ref model) = filter.model {
        query.push_str(" AND model = ?");
        params.push(Box::new(model.clone()));
    }
    if let Some(ref provider) = filter.provider {
        query.push_str(" AND provider = ?");
        params.push(Box::new(provider.clone()));
    }
    if let Some(status_code) = filter.status_code {
        query.push_str(" AND status_code = ?");
        params.push(Box::new(status_code));
    }
    if let Some(min_status_code) = filter.min_status_code {
        query.push_str(" AND status_code >= ?");
        params.push(Box::new(min_status_code));
    }
    if let Some(ref compression_level) = filter.compression_level {
        query.push_str(" AND compression_level = ? COLLATE NOCASE");
        params.push(Box::new(compression_level.clone()));
    }
    if let Some(ref client_protocol) = filter.client_protocol {
        query.push_str(" AND client_protocol = ?");
        params.push(Box::new(client_protocol.clone()));
    }
    if let Some(ref claude_session_id) = filter.claude_session_id {
        query.push_str(" AND claude_session_id = ?");
        params.push(Box::new(claude_session_id.clone()));
    }
    if let Some(ref client_tool) = filter.client_tool {
        if client_tool == "unattributed" {
            query.push_str(
                " AND COALESCE(NULLIF(TRIM(CAST(client_tool AS TEXT)), ''), 'unattributed') = 'unattributed'",
            );
        } else {
            query.push_str(" AND client_tool = ?");
            params.push(Box::new(client_tool.clone()));
        }
    }
    if let Some(ref prompt_id) = filter.prompt_id {
        query.push_str(" AND prompt_id = ?");
        params.push(Box::new(prompt_id.clone()));
    }
    if let Some(prompt_version) = filter.prompt_version {
        query.push_str(" AND prompt_version = ?");
        params.push(Box::new(prompt_version));
    }

    query.push_str(" ORDER BY timestamp DESC LIMIT ?");
    params.push(Box::new(effective_limit(filter.limit) as i64));

    let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();
    let mut stmt = conn.prepare(&query)?;
    let entries = stmt
        .query_map(param_refs.as_slice(), |row| {
            log_entry_from_row(row, include_bodies)
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(entries)
}

fn log_query_error_response() -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({
            "error": {
                "message": "Failed to query logs",
                "type": "internal_error"
            }
        })),
    )
        .into_response()
}

pub fn dashboard_routes(state: AppState) -> Router<AppState> {
    let _ = state;
    Router::new()
        .route("/ws", get(ws_handler))
        .route("/metrics", get(metrics_handler))
        .route("/memory", get(memory_snapshot_handler))
        .route("/memory/snapshot", get(memory_snapshot_handler))
        .route("/errors", get(errors_handler))
        .route("/logs", get(logs_handler))
        .route("/rate-history", get(rate_history_handler))
        .route(
            "/tool-compression/config",
            get(tool_compression_config_handler),
        )
        .route(
            "/tool-compression/overrides",
            get(tool_compression_overrides_handler),
        )
        .route(
            "/tool-compression/stats",
            get(tool_compression_stats_handler),
        )
        .route(
            "/tool-compression/test",
            post(tool_compression_test_handler),
        )
        .route(
            "/tool-compression/activity",
            get(tool_compression_activity_handler),
        )
        .route("/", get(index_handler))
        .route("/{*path}", get(static_handler))
}

async fn ws_handler(ws: WebSocketUpgrade, State(state): State<AppState>) -> impl IntoResponse {
    ws.on_upgrade(move |socket| handle_ws(socket, state))
}
async fn handle_ws(mut socket: WebSocket, state: AppState) {
    let mut subscription = state.loop_detector.events.subscribe();
    let mut compression_subscription = state.compression_events.subscribe();
    let mut memory_subscription = state.memory_events.subscribe();
    for event in subscription.replay {
        let message = serde_json::json!({"type": "loop_detection", "data": event});
        if socket
            .send(Message::Text(message.to_string().into()))
            .await
            .is_err()
        {
            return;
        }
    }
    for stats in compression_subscription.replay {
        if send_compression_event(&mut socket, stats).await.is_err() {
            return;
        }
    }
    for event in memory_subscription.replay {
        if send_memory_event(&mut socket, event).await.is_err() {
            return;
        }
    }

    let mut interval = tokio::time::interval(std::time::Duration::from_secs(1));
    loop {
        tokio::select! {
            event = subscription.receiver.recv() => {
                match event {
                    Ok(event) => {
                        let message = serde_json::json!({"type": "loop_detection", "data": event});
                        if socket.send(Message::Text(message.to_string().into())).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            event = compression_subscription.receiver.recv() => {
                match event {
                    Ok(stats) => {
                        if send_compression_event(&mut socket, stats).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            event = memory_subscription.receiver.recv() => {
                match event {
                    Ok(event) => {
                        if send_memory_event(&mut socket, event).await.is_err() {
                            break;
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
            _ = interval.tick() => {
                // Safety net: drop any in-flight entries that outlived their
                // request (e.g. after a panic). Normal completion deregisters
                // via the request guard's Drop.
                let timeout_secs = state
                    .config
                    .try_read()
                    .map(|c| c.server.request_timeout_seconds)
                    .unwrap_or(30);
                state
                    .active_requests
                    .sweep_stale(std::time::Duration::from_secs(timeout_secs.saturating_mul(2)));

			let snapshot = build_dashboard_payload(&state).await;
			let msg = serde_json::json!({"type": "metrics", "data": snapshot});
                if socket.send(Message::Text(msg.to_string().into())).await.is_err() {
                    break;
                }

                let errors = recent_errors(&state, DASHBOARD_ERRORS_LIMIT).await;
                let errors_msg = serde_json::json!({"type": "errors", "data": errors});
                if socket.send(Message::Text(errors_msg.to_string().into())).await.is_err() {
                    break;
                }
            }
        }
    }
}

async fn send_compression_event(
    socket: &mut WebSocket,
    stats: CompressionStats,
) -> Result<(), axum::Error> {
    let message = compression_message(stats);
    socket.send(Message::Text(message.to_string().into())).await
}

fn compression_message(stats: CompressionStats) -> serde_json::Value {
    serde_json::json!({"type": "compression", "data": stats})
}

async fn send_memory_event(
    socket: &mut WebSocket,
    event: MemoryDashboardEvent,
) -> Result<(), axum::Error> {
    let message = memory_message(event);
    socket.send(Message::Text(message.to_string().into())).await
}

fn memory_message(event: MemoryDashboardEvent) -> serde_json::Value {
    serde_json::json!({"type": "memory_event", "data": event})
}

#[derive(Debug, Serialize)]
struct MemoryDashboardSnapshot {
    enabled: bool,
    total_count: u64,
    namespace_counts: std::collections::BTreeMap<String, u64>,
    average_relevance_score: f64,
    storage_size_bytes: Option<u64>,
    last_decay_cycle: Option<DateTime<Utc>>,
    events: MemoryEventAggregates,
}

#[derive(Debug, Default, Serialize)]
struct MemoryEventAggregates {
    injections: u64,
    extractions: u64,
    evictions: u64,
}

async fn memory_snapshot_handler(State(state): State<AppState>) -> impl IntoResponse {
    let events = state.memory_events.subscribe().replay.into_iter().fold(
        MemoryEventAggregates::default(),
        |mut totals, event| {
            match event.event_type {
                MemoryEventType::Injection => totals.injections += u64::from(event.count),
                MemoryEventType::Extraction => totals.extractions += u64::from(event.count),
                MemoryEventType::Eviction => totals.evictions += u64::from(event.count),
            }
            totals
        },
    );
    let Some(system) = state.memory_system.read().await.clone() else {
        return Json(MemoryDashboardSnapshot {
            enabled: false,
            total_count: 0,
            namespace_counts: Default::default(),
            average_relevance_score: 0.0,
            storage_size_bytes: None,
            last_decay_cycle: None,
            events,
        });
    };
    match system.store.stats() {
        Ok(stats) => {
            let mut namespace_counts = std::collections::BTreeMap::new();
            for (namespace, count) in stats.memories_per_namespace {
                let kind = if namespace.contains("::project::") {
                    "project"
                } else if namespace.contains("::agent::") {
                    "agent"
                } else {
                    "user"
                };
                *namespace_counts.entry(kind.to_owned()).or_default() += count;
            }
            Json(MemoryDashboardSnapshot {
                enabled: true,
                total_count: stats.total_count,
                namespace_counts,
                average_relevance_score: stats.average_relevance_score,
                storage_size_bytes: stats.storage_size_bytes,
                last_decay_cycle: stats.last_decay_cycle,
                events,
            })
        }
        Err(error) => {
            tracing::warn!(error = %error, "Failed to build memory dashboard snapshot");
            Json(MemoryDashboardSnapshot {
                enabled: true,
                total_count: 0,
                namespace_counts: Default::default(),
                average_relevance_score: 0.0,
                storage_size_bytes: None,
                last_decay_cycle: None,
                events,
            })
        }
    }
}

async fn metrics_handler(State(state): State<AppState>) -> impl IntoResponse {
	Json(build_dashboard_payload(&state).await)
}

async fn logs_handler(
    State(state): State<AppState>,
    Query(params): Query<LogQueryParams>,
) -> Response {
    let filter = LogFilter {
        trace_id: params.trace_id,
        start_time: params.from.as_deref().and_then(parse_datetime),
        end_time: params.to.as_deref().and_then(parse_datetime),
        model: params.model,
        provider: params.provider,
        status_code: params.status_code,
        min_status_code: None,
        compression_level: params.compression_level,
        client_protocol: params
            .client_protocol
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
    claude_session_id: None,
    prompt_id: params.prompt_id,
    prompt_version: params.prompt_version,
    zdr_enforced: params.zdr_enforced,
    client_tool: params
            .client_tool
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned),
        limit: Some(clamp_limit_param(params.limit)),
    };

    let database_path = state.logger.database_path().to_owned();
    let include_bodies = params.include_bodies;
    let entries = match tokio::task::spawn_blocking(move || {
        read_only_connection(&database_path)
            .and_then(|conn| fetch_log_entries(&conn, &filter, include_bodies))
    })
    .await
    {
        Ok(Ok(entries)) => entries,
        Ok(Err(error)) => {
            tracing::error!("Log query failed: {}", error);
            return log_query_error_response();
        }
        Err(error) => {
            tracing::error!("Log query task failed: {}", error);
            return log_query_error_response();
        }
    };
    Json(entries).into_response()
}

/// Blocking-side read for the Errors tab and the WS errors feed: fresh
/// READ_ONLY connection, bodies never fetched (Req 11.1/11.3).
async fn recent_errors(state: &AppState, limit: usize) -> Vec<crate::logger::LogEntry> {
    let database_path = state.logger.database_path().to_owned();
    let filter = LogFilter {
        min_status_code: Some(400),
        limit: Some(limit),
        ..Default::default()
    };
    match tokio::task::spawn_blocking(move || {
        read_only_connection(&database_path)
            .and_then(|conn| fetch_log_entries(&conn, &filter, false))
    })
    .await
    {
        Ok(Ok(entries)) => entries,
        Ok(Err(error)) => {
            tracing::error!(%error, "Failed to load dashboard error entries");
            Vec::new()
        }
        Err(error) => {
            tracing::error!(%error, "Failed to load dashboard error entries");
            Vec::new()
        }
    }
}

async fn errors_handler(State(state): State<AppState>) -> Response {
    Json(recent_errors(&state, DASHBOARD_ERRORS_LIMIT).await).into_response()
}

/// Number of trailing seconds covered by the rate-history endpoint; must
/// match the dashboard's `MAX_POINTS` chart window.
const RATE_HISTORY_WINDOW_SECONDS: i64 = 60;

/// Per-second request count for one epoch second.
#[derive(Debug, Serialize)]
pub struct RateHistoryPoint {
    pub epoch_second: i64,
    pub count: u64,
}

/// Response body of `GET /dashboard/rate-history`.
#[derive(Debug, Serialize)]
pub struct RateHistoryResponse {
    pub points: Vec<RateHistoryPoint>,
    pub window_seconds: i64,
}

/// Seed data for the dashboard request-rate chart: requests in the trailing
/// [`RATE_HISTORY_WINDOW_SECONDS`] window, bucketed per second from the logs
/// database via a SQL `COUNT(*) GROUP BY` on the writer thread (no bodies
/// materialized). Degrades to empty points when the logs database is
/// unavailable, empty, or logging is disabled — never an error response.
async fn rate_history_handler(State(state): State<AppState>) -> Response {
    let cutoff = Utc::now() - chrono::Duration::seconds(RATE_HISTORY_WINDOW_SECONDS);
    let logger = state.logger.clone();
    let buckets =
        match tokio::task::spawn_blocking(move || logger.count_by_second(cutoff.timestamp())).await
        {
            Ok(inner) => inner,
            Err(join_error) => Err(crate::logger::LoggerError::Enqueue(join_error.to_string())),
        };
    rate_history_response(buckets)
}

/// Maps a (possibly failed) per-second bucket query to the rate-history
/// response body. A failed query degrades to empty points: logs are
/// observability-only and must never break the dashboard.
fn rate_history_response<E: std::fmt::Display>(
    buckets: std::result::Result<Vec<(i64, u64)>, E>,
) -> Response {
    let points = match buckets {
        Ok(rows) => rows
            .into_iter()
            .map(|(epoch_second, count)| RateHistoryPoint {
                epoch_second,
                count,
            })
            .collect(),
        Err(e) => {
            // Logs are observability-only; a missing/unavailable database must
            // not break the dashboard, so degrade to empty points.
            tracing::warn!("Rate-history log query unavailable: {}", e);
            Vec::new()
        }
    };

    Json(RateHistoryResponse {
        points,
        window_seconds: RATE_HISTORY_WINDOW_SECONDS,
    })
    .into_response()
}

fn parse_datetime(s: &str) -> Option<DateTime<chrono::Utc>> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(s) {
        return Some(dt.with_timezone(&chrono::Utc));
    }
    if let Ok(nd) = chrono::NaiveDate::parse_from_str(s, "%Y-%m-%d") {
        let ndt = nd.and_hms_opt(0, 0, 0)?;
        return Some(DateTime::from_naive_utc_and_offset(ndt, chrono::Utc));
    }
    None
}
async fn index_handler(State(state): State<AppState>) -> impl IntoResponse {
    serve_index_html(&state)
}

async fn static_handler(Path(path): Path<String>) -> impl IntoResponse {
    serve_embedded(&path)
}

fn serve_embedded(path: &str) -> Response {
    match DashboardAssets::get(path) {
        Some(content) => {
            let mime = mime_from_path(path);
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, mime)],
                content.data.to_vec(),
            )
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "Not Found").into_response(),
    }
}

async fn build_dashboard_snapshot(state: &AppState) -> crate::metrics::MetricsSnapshot {
    let mut snapshot = state.metrics.snapshot();
    let cb_states = state.router.get_circuit_breaker_states().await;
    snapshot.circuit_breaker_states = cb_states.clone();
    snapshot.enrich_circuit_breaker_states(&cb_states);
    snapshot.active_requests_list = state.active_requests.snapshot();
    enrich_budget_forecasts(&mut snapshot, state).await;
    let ledger = std::sync::Arc::clone(&state.webhook_ledger);
    // Recent budget alerts (budget-alerts-unified-webhooks, Task 9,
    // Req 5.4): served from the ledger's 1-second-TTL-cached read so
    // the snapshot cadence never hits SQLite more than once per
    // second (design D8 — same discipline as the budget rows cache).
    // The cached read is sync SQLite, so it runs on the blocking pool
    // bounded by a 250 ms timeout — a slow ledger write can never
    // stall the snapshot. Empty list while dormant or on a
    // read/timeout failure: the ledger read degrades silently, never
    // logs per-snapshot.
    snapshot.recent_budget_alerts = match tokio::time::timeout(
        std::time::Duration::from_millis(250),
        tokio::task::spawn_blocking(move || {
            ledger.recent_events_cached(crate::metrics::RECENT_BUDGET_ALERTS_LIMIT)
        }),
    )
    .await
    {
        Ok(Ok(rows)) => rows
            .into_iter()
            // Budget event types only (design Component 5): the feed
            // excludes `webhook.test` rows BEFORE the limit so admin
            // test sends can never crowd out real alert history.
            .filter(|row| row.event_type != "webhook.test")
            .map(|row| {
                // Payload parsed once; every optional field is extracted
                // the same tolerant way `threshold_percent` is (missing
                // key ⇒ None; budget/deprecation rows simply carry no
                // performance/usage keys).
                let payload = serde_json::from_str::<serde_json::Value>(
                    &row.payload_json,
                )
                .ok();
                let data = payload.as_ref().and_then(|p| p.get("data"));
                // usage.anomaly rows carry the key's identity in the
                // payload (`data.name` display name, `data.key_id`
                // always present, never the `vk_` secret) while the
                // D9 value-envelope path stores a generic scope_label
                // — the alert-feed extraction arm prefers the display
                // name, then the key id, mirroring how
                // `performance.anomaly` rows surface their scope
                // name.
                let usage_scope_label = (row.event_type == "usage.anomaly")
                    .then(|| {
                        data.and_then(|data| data.get("name"))
                            .and_then(|name| name.as_str())
                            .map(|name| name.to_string())
                            .or_else(|| {
                                data.and_then(|data| data.get("key_id"))
                                    .and_then(|key_id| key_id.as_str())
                                    .map(|key_id| format!("key:{key_id}"))
                            })
                    })
                    .flatten();
                crate::metrics::AlertSummary {
                    threshold_percent: data
                        .and_then(|data| data.get("percent"))
                        .and_then(|percent| percent.as_u64())
                        .and_then(|percent| u8::try_from(percent).ok()),
                    signal: data
                        .and_then(|data| data.get("signal"))
                        .and_then(|signal| signal.as_str())
                        .map(|signal| signal.to_string()),
                    observed_value: data
                        .and_then(|data| data.get("observed_value"))
                        .and_then(|value| value.as_f64()),
                    baseline_value: data
                        .and_then(|data| data.get("baseline_value"))
                        .and_then(|value| value.as_f64()),
                    event_type: row.event_type,
                    scope: row.scope,
                    scope_label: usage_scope_label.unwrap_or(row.scope_label),
                    fired_at: row.created_at,
                }
            })
            .collect(),
        Ok(Err(error)) => {
            tracing::warn!(error = %error, "dashboard: recent-alerts read task failed");
            Vec::new()
        }
        Err(_) => {
            tracing::warn!("dashboard: recent-alerts read timed out; degrading to empty");
            Vec::new()
        }
    };
	snapshot
}

/// strategy-picker-breadth, Task 8: dashboard-facing wrapper around
/// [`crate::metrics::MetricsSnapshot`] that adds config-derived context
/// the metrics layer doesn't own: each model group's active routing
/// strategy (snake_case, keyed by group name). `#[serde(flatten)]`
/// keeps every existing snapshot key in place — the added
/// `group_strategies` key is purely additive for dashboard consumers.
#[derive(Debug, Serialize)]
struct DashboardSnapshotPayload {
	#[serde(flatten)]
	metrics: crate::metrics::MetricsSnapshot,
	group_strategies: std::collections::BTreeMap<String, String>,
}

/// Snake_case label of a routing strategy (strategy-picker-breadth).
/// Delegates to `RoutingStrategy::as_str` — the single source of truth
/// shared with the `routing_strategy` structured log line.
fn strategy_label(strategy: crate::config::RoutingStrategy) -> String {
strategy.as_str().to_string()
}

/// Snapshot plus per-group routing strategies for the Provider Health
/// view (strategy-picker-breadth, Task 8).
async fn build_dashboard_payload(state: &AppState) -> DashboardSnapshotPayload {
let metrics = build_dashboard_snapshot(state).await;
// Copy the strategies out and drop the config read guard before
// returning — nothing is awaited while the guard is alive.
// Duplicate group names resolve FIRST-entry-wins, matching the router's
// `find_model_group` (review G9): a `collect()` into the map would keep
// the last entry and disagree with where requests actually route.
let mut group_strategies = std::collections::BTreeMap::new();
{
let config = state.config.read().await;
for group in &config.model_groups {
group_strategies
.entry(group.name.clone())
.or_insert_with(|| strategy_label(group.strategy));
}
}
DashboardSnapshotPayload {
metrics,
group_strategies,
}
}

/// Forecast enrichment timeout: a slow trailing-ledger read degrades to
/// a missing forecast line for one cycle, never a stalled snapshot
/// (spec: spend-pace-forecasting, Error Handling #1).
const FORECAST_ENRICH_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(250);

/// Manual-scope trailing-read cooldown (finding: timeout pileup): after
/// a timed-out trailing read, manual-scope enrichment pauses for this
/// interval so a persistently slow ledger cannot make every poll spawn
/// another blocking task + read-only connection. Windowed forecasts are
/// pure math and keep enriching while paused.
const MANUAL_TRAILING_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(30);

/// Epoch-millis timestamp until which manual-scope trailing enrichment
/// is paused (0 = not paused). Module-level because the dashboard is a
/// stateless router over `AppState` — the cooldown is process-wide.
static MANUAL_TRAILING_PAUSED_UNTIL_MS: std::sync::atomic::AtomicI64 =
    std::sync::atomic::AtomicI64::new(0);

/// Join spend-pace forecasts into the snapshot's budget-status
/// surfaces (spec: spend-pace-forecasting, Task 6 / Reqs 1.6, 2.1-2.4).
///
/// Windowed scopes (daily/weekly/monthly) are pure math over facts the
/// status derivation already carries — zero SQL. Manual scopes project
/// a trailing 30-day ledger run rate: exactly one indexed
/// [`fetch_trailing_spend`] SELECT per manual scope per read, all
/// inside ONE blocking task bounded by a timeout (design D7's
/// per-read cost bound). Scopes without a configured limit get no
/// forecast (Req 1.6: nothing to project against); a query failure
/// skips that scope's forecast for this cycle, never blocks the
/// snapshot. VK statuses are assembled here too — the durable
/// alert-safe key rows read in the same blocking task (id/name/limit/
/// window/spend/anchor only, never the key value).
///
/// The `now` anchor is captured once so provider and VK projections in
/// one snapshot agree, and so a fixed clock yields deterministic
/// forecasts (the pure module's durability contract).
async fn enrich_budget_forecasts(snapshot: &mut crate::metrics::MetricsSnapshot, state: &AppState) {
use crate::config::BudgetResetPolicy;
use crate::metrics::forecast::forecast_manual;

let now = chrono::Utc::now();

// (scope id, key id or None for provider scopes) of every
// manual-window budget needing the trailing aggregate.
let mut manual_scopes: Vec<(String, Option<String>)> = Vec::new();

 // Provider scopes: windowed policies are pure math over facts the
 // status derivation already carries (zero SQL); manual policies
 // queue exactly one trailing aggregate each. Iterate by reference
 // over the scoped facts, then apply each projection through a
 // targeted get_mut — no whole-map clone.
 let provider_facts: Vec<(String, Option<crate::metrics::forecast::Forecast>)> =
 snapshot
 .budget_status_by_provider
 .iter()
 .filter_map(|(provider, status)| {
 let limit_usd = status.limit_usd?;
 if status.window == BudgetResetPolicy::Manual {
 manual_scopes.push((provider.clone(), None));
 return None;
 }
 // No durable anchor yet (row never spent): fall back to the
 // same current-period boundary math the status derivation
 // uses, so the projection's window agrees with its
 // `next_reset_epoch`.
 let start_epoch = if status.window_start_epoch > 0 {
 status.window_start_epoch
 } else {
 crate::metrics::current_window_start_for_policy(status.window)
 };
 let forecast = project_windowed_status(
 limit_usd,
 status.spent_usd,
 status.window,
 start_epoch,
 status.next_reset_epoch,
 now,
 );
 Some((provider.clone(), forecast))
 })
 .collect();
 for (provider, forecast) in provider_facts {
 if let Some(forecast) = forecast {
 if let Some(target) = snapshot.budget_status_by_provider.get_mut(&provider) {
 target.forecast = Some(forecast);
 }
 }
 }

    // VK statuses from the durable key store: alert-safe columns only
    // (id/name/limit/window/spend/anchor — never the key value), read
    // on the blocking pool via the manager's shared store handle.
    let vk_rows: Vec<crate::virtual_keys::store::KeyBudgetState> = match state
        .virtual_key_manager
        .all_key_budget_states()
        .await
    {
        Ok(rows) => rows,
        Err(error) => {
            tracing::warn!(error = %error, "dashboard: VK budget-status read failed");
            Vec::new()
        }
    };
    let mut vk_statuses: Vec<crate::metrics::VirtualKeyBudgetStatus> =
        Vec::with_capacity(vk_rows.len());
    for row in vk_rows {
        let window = vk_policy(row.budget_window);
        let window_start_epoch = row.window_start.map(|ws| ws.timestamp()).unwrap_or(0);
        let next_reset_epoch = if window_start_epoch > 0 {
            crate::metrics::next_reset_epoch(window, window_start_epoch.max(now.timestamp()))
        } else {
            None
        };
        let mut status = crate::metrics::VirtualKeyBudgetStatus {
            key_id: row.key_id.clone(),
            name: row.name.clone(),
            limit_usd: row.budget_limit_usd,
            spent_usd: row.current_spend_usd,
            remaining_usd: row
                .budget_limit_usd
                .map(|limit| (limit - row.current_spend_usd).max(0.0)),
            window,
            window_start_epoch,
            next_reset_epoch,
            exhausted: row
                .budget_limit_usd
                .is_some_and(|limit| row.current_spend_usd >= limit),
            forecast: None,
        };
        if let Some(limit_usd) = status.limit_usd {
            if window == BudgetResetPolicy::Manual {
                manual_scopes.push((row.key_id.clone(), Some(row.key_id.clone())));
            } else {
                let start_epoch = if window_start_epoch > 0 {
                    window_start_epoch
                } else {
                    crate::metrics::current_window_start_for_policy(window)
                };
                if let Some(forecast) = project_windowed_status(
                    limit_usd,
                    status.spent_usd,
                    window,
                    start_epoch,
                    status.next_reset_epoch,
                    now,
                ) {
                    status.forecast = Some(forecast);
                }
            }
        }
        vk_statuses.push(status);
    }

 // One blocking task runs every trailing aggregate this read needs
 // (one indexed SELECT per manual scope), bounded by the timeout.
 // Cooldown (timeout pileup): while paused after a recent timeout,
 // skip the trailing read entirely — windowed forecasts above still
 // enrich; manual scopes degrade to no forecast for this cycle.
 let manual_paused = {
 let now_ms = now.timestamp_millis();
 now_ms
 < MANUAL_TRAILING_PAUSED_UNTIL_MS.load(std::sync::atomic::Ordering::Relaxed)
 };
 let mut trailing: Vec<Option<crate::cost_reporting::TrailingSpendTotals>> =
 Vec::new();
 if !manual_scopes.is_empty() && !manual_paused {
 let logs_db = state.logger.database_path().to_string();
 let scopes = manual_scopes.clone();
    trailing = match tokio::time::timeout(
        FORECAST_ENRICH_TIMEOUT,
        tokio::task::spawn_blocking(move || {
            let conn = match read_only_connection(&logs_db) {
                Ok(conn) => conn,
                Err(error) => {
                    tracing::warn!(%error, "dashboard: logs.db open failed for trailing forecast");
                    return Vec::new();
                }
            };
 let now_epoch = chrono::Utc::now().timestamp();
 scopes
 .into_iter()
 .map(|(scope, key)| {
 let trailing_scope = match key.as_deref() {
 Some(key_id) => {
 crate::cost_reporting::query::TrailingScope::Key(key_id)
 }
 None => {
 crate::cost_reporting::query::TrailingScope::Provider(&scope)
 }
 };
 crate::cost_reporting::query::fetch_trailing_spend(
 &conn,
 trailing_scope,
 now_epoch,
 )
 .ok()
 })
 .collect::<Vec<Option<crate::cost_reporting::TrailingSpendTotals>>>()
 }),
 )
 .await
 {
 Ok(Ok(totals)) => totals,
 Ok(Err(error)) => {
 tracing::warn!(error = %error, "dashboard: trailing forecast task failed");
 Vec::new()
 }
 Err(_) => {
 tracing::warn!(
 "dashboard: trailing forecast read timed out; pausing manual-scope enrichment for {:?}",
 MANUAL_TRAILING_COOLDOWN
 );
 MANUAL_TRAILING_PAUSED_UNTIL_MS.store(
 now.timestamp_millis()
 + MANUAL_TRAILING_COOLDOWN.as_millis() as i64,
 std::sync::atomic::Ordering::Relaxed,
 );
 Vec::new()
 }
 };
 } else if manual_paused && !manual_scopes.is_empty() {
 tracing::debug!(
 "dashboard: manual-scope trailing enrichment paused by cooldown"
 );
 }
 for (index, (scope, key)) in manual_scopes.iter().enumerate() {
 let Some(totals) = trailing.get(index).and_then(|total| total.as_ref()) else {
 continue;
 };
 let trailing_usd = totals.cost_micro_usd as f64 / 1_000_000.0;
            match key.as_deref() {
                Some(key_id) => {
                    if let Some(status) = vk_statuses
                        .iter_mut()
                        .find(|status| status.key_id == key_id)
                    {
                        status.forecast = Some(forecast_manual(
                            status.limit_usd.unwrap_or_default(),
                            status.spent_usd,
                            trailing_usd,
                            totals.history_days,
                            now,
                        ));
                    }
                }
 None => {
 if let Some(status) = snapshot.budget_status_by_provider.get_mut(scope) {
 status.forecast = Some(forecast_manual(
 status.limit_usd.unwrap_or_default(),
 status.spent_usd,
 trailing_usd,
 totals.history_days,
 now,
 ));
 }
 }
 }
 }

 snapshot.budget_status_by_virtual_key = vk_statuses;
}

/// Windowed projection from carried status facts: reuses the
/// [`crate::metrics::next_reset_epoch`] boundary (falling back to the
/// current-period boundary when the status row carries no anchor) so
/// the projection never extrapolates past the configured reset.
/// `None` when the boundary math fails (degrade to no forecast).
fn project_windowed_status(
    limit_usd: f64,
    spent_usd: f64,
    window: crate::config::BudgetResetPolicy,
    window_start_epoch: i64,
    next_reset_epoch: Option<i64>,
    now: chrono::DateTime<chrono::Utc>,
) -> Option<crate::metrics::forecast::Forecast> {
    use crate::metrics::forecast::forecast_windowed;
    if window == crate::config::BudgetResetPolicy::Manual {
        return None;
    }
    let end_epoch = next_reset_epoch
        .filter(|epoch| *epoch > window_start_epoch)
        .or_else(|| {
            crate::metrics::next_reset_epoch(window, window_start_epoch.max(now.timestamp()))
        })?;
    let start = chrono::DateTime::from_timestamp(window_start_epoch, 0)?;
    let end = chrono::DateTime::from_timestamp(end_epoch, 0)?;
    Some(forecast_windowed(limit_usd, spent_usd, start, end, now))
}

/// Map a VK `budget_window` onto the provider-policy labels (`manual`
/// for keys without a window) — the same labels the JS badge renders.
fn vk_policy(
    window: Option<crate::virtual_keys::models::BudgetWindow>,
) -> crate::config::BudgetResetPolicy {
    match window {
        Some(crate::virtual_keys::models::BudgetWindow::Daily) => {
            crate::config::BudgetResetPolicy::Daily
        }
        Some(crate::virtual_keys::models::BudgetWindow::Weekly) => {
            crate::config::BudgetResetPolicy::Weekly
        }
        Some(crate::virtual_keys::models::BudgetWindow::Monthly) => {
            crate::config::BudgetResetPolicy::Monthly
        }
        None => crate::config::BudgetResetPolicy::Manual,
    }
}

fn serve_index_html(state: &AppState) -> Response {
    match DashboardAssets::get("index.html") {
        Some(content) => {
            let mut html = String::from_utf8_lossy(&content.data).into_owned();
            let config = state.config.try_read().expect("config lock poisoned");
            // Inject <base> so relative asset URLs (logo, favicon) resolve under the dashboard path
            let dashboard_base = format!("{}/", config.dashboard.path.trim_end_matches('/'));
            html = html.replace(
                "<head>",
                &format!("<head><base href=\"{}\">", dashboard_base),
            );
            let bootstrap = format!(
                "<script>window.__dashboardBasePath={:?};window.__adminBasePath={:?};window.__dashboardPollIntervalMs={};</script>",
                config.dashboard.path,
                config.admin.path,
                config.dashboard.metrics_update_interval_seconds.saturating_mul(1000)
            );
            html = html.replace("</head>", &(bootstrap + "</head>"));
            (
                StatusCode::OK,
                [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                html,
            )
                .into_response()
        }
        None => (StatusCode::NOT_FOUND, "Not Found").into_response(),
    }
}

fn mime_from_path(path: &str) -> &'static str {
    match path.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js") => "application/javascript; charset=utf-8",
        Some("json") => "application/json",
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("ico") => "image/x-icon",
        _ => "application/octet-stream",
    }
}

// ─── Tool Compression Dashboard Handlers ─────────────────────────────────

/// GET /dashboard/tool-compression/config — serve current tool compression config as JSON.
async fn tool_compression_config_handler(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    let tc_config = &config.tool_compression;
    (
        StatusCode::OK,
        Json(serde_json::to_value(tc_config).unwrap_or_default()),
    )
        .into_response()
}

/// GET /dashboard/tool-compression/overrides — serve per-model-group overrides.
async fn tool_compression_overrides_handler(State(state): State<AppState>) -> Response {
    let config = state.config.read().await;
    let overrides = &config.tool_compression.model_group_overrides;
    (
        StatusCode::OK,
        Json(serde_json::to_value(overrides).unwrap_or_default()),
    )
        .into_response()
}

/// GET /dashboard/tool-compression/stats — serve real-time compression statistics.
async fn tool_compression_stats_handler(State(state): State<AppState>) -> Response {
    let tc_state = &state.tool_compression_state;

    // Build per-group feedback summary
    let feedback_groups: Vec<serde_json::Value> = tc_state
        .feedback_loop
        .group_names()
        .into_iter()
        .filter_map(|name| {
            tc_state.feedback_loop.get_state(&name).map(|fs| {
                serde_json::json!({
                    "group": name,
                    "level": format!("{:?}", fs.current_level),
                    "error_rate": fs.current_error_rate(),
                    "baseline_rate": fs.baseline_rate,
                    "locked": fs.locked,
                    "recovery_counter": fs.recovery_counter,
                    "window_size": fs.window.len(),
                })
            })
        })
        .collect();

    let stats = serde_json::json!({
        "feedback_groups": feedback_groups,
        "feedback_group_count": tc_state.feedback_loop.group_names().len(),
        "cached_descriptions": tc_state.description_compressor.len(),
        "active_sessions": tc_state.disclosure_state.len(),
        "semantic_embeddings": tc_state.semantic_state.len(),
        "namespaces": tc_state.namespace_state.len(),
    });
    (StatusCode::OK, Json(stats)).into_response()
}

/// POST /dashboard/tool-compression/test — apply compression to sample input.
///
/// Accepts `{"tools": [...]}`, runs the configured compression pipeline stages,
/// and returns a side-by-side comparison of original vs compressed output with
/// token estimates and reduction percentage.
async fn tool_compression_test_handler(
    State(state): State<AppState>,
    Json(body): Json<serde_json::Value>,
) -> Response {
    use crate::tool_compression::config::CompressionLevel as TcLevel;
    use crate::tool_compression::stage::CompressionStage;
    use crate::tool_compression::stages::deduplicator::SchemaDeduplicator;
    use crate::tool_compression::stages::minifier::SchemaMinifier;
    use crate::tool_compression::stages::truncator::DescriptionTruncator;
    use crate::tool_compression::types::{CompressionContext, ProviderCaps, ToolDefinition};
    use std::time::Instant;

    let tools = body.get("tools").and_then(|v| v.as_array());
    let Some(tools_arr) = tools else {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({
                "error": { "message": "Request body must contain a 'tools' array" }
            })),
        )
            .into_response();
    };

    if tools_arr.is_empty() {
        return (
            StatusCode::OK,
            Json(serde_json::json!({
                "original": [],
                "compressed": [],
                "original_tokens": 0,
                "compressed_tokens": 0,
                "reduction_percent": 0.0,
                "strategies_applied": []
            })),
        )
            .into_response();
    }

    // Compute original token estimate (chars / 4).
    let original_json = serde_json::to_string_pretty(tools_arr).unwrap_or_default();
    let original_tokens = original_json.len() as u64 / 4;

    // Read current config for compression settings.
    let config = state.config.read().await;
    let tc_config = &config.tool_compression;
    let level = tc_config.level;

    // Build ToolDefinition vec from the input.
    let mut tools_vec: Vec<ToolDefinition> = tools_arr
        .iter()
        .map(|raw| {
            let name = raw
                .pointer("/function/name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .to_string();
            ToolDefinition {
                raw: raw.clone(),
                name,
                content_hash: 0,
            }
        })
        .collect();

    // Build a compression context with current config level.
    let mut ctx = CompressionContext {
        level,
        provider_caps: ProviderCaps::conservative(),
        ..Default::default()
    };
    // For deduplicator to work, enable $ref support in test context.
    ctx.provider_caps.supports_ref = true;
    ctx.provider_caps.supports_nullable = true;

    // Instantiate pipeline stages that don't require session state.
    let stages: Vec<Box<dyn CompressionStage>> = vec![
        Box::new(SchemaMinifier),
        Box::new(DescriptionTruncator::with_state(std::sync::Arc::clone(
            &state.tool_compression_state,
        ))),
        Box::new(SchemaDeduplicator),
    ];

    let start = Instant::now();

    // Run enabled stages.
    for stage in &stages {
        if stage.is_enabled(tc_config, level) {
            stage.apply(&mut tools_vec, &mut ctx);
        }
    }

    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

    // Build compressed output.
    let compressed_arr: Vec<serde_json::Value> = tools_vec.iter().map(|t| t.raw.clone()).collect();
    let compressed_json = serde_json::to_string_pretty(&compressed_arr).unwrap_or_default();
    let compressed_tokens = compressed_json.len() as u64 / 4;

    let reduction_percent = if original_tokens > 0 {
        ((original_tokens as f64 - compressed_tokens as f64) / original_tokens as f64) * 100.0
    } else {
        0.0
    };

    let level_str = match level {
        TcLevel::Low => "low",
        TcLevel::Medium => "medium",
        TcLevel::High => "high",
        TcLevel::Max => "max",
    };

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "original": tools_arr,
            "compressed": compressed_arr,
            "original_tokens": original_tokens,
            "compressed_tokens": compressed_tokens,
            "reduction_percent": (reduction_percent * 10.0).round() / 10.0,
            "strategies_applied": ctx.strategies_applied,
            "level": level_str,
            "compression_time_ms": (elapsed_ms * 100.0).round() / 100.0,
            "tool_count": tools_arr.len(),
        })),
    )
        .into_response()
}

/// GET /dashboard/tool-compression/activity — pruning and disclosure activity.
async fn tool_compression_activity_handler(State(state): State<AppState>) -> Response {
    let tc_state = &state.tool_compression_state;
    let config = state.config.read().await;

    // Pruning activity: per-key usage frequencies with top tools
    let key_usage: Vec<serde_json::Value> = tc_state
        .key_usage
        .iter()
        .take(50) // Limit response size
        .map(|entry| {
            let mut top_tools: Vec<serde_json::Value> = entry
                .value()
                .entries
                .iter()
                .take(20)
                .map(|(tool_name, (call_count, _tick))| {
                    serde_json::json!({
                        "tool_name": tool_name.clone(),
                        "call_count": *call_count,
                    })
                })
                .collect();
            top_tools.sort_by(|a, b| {
                let ac = a["call_count"].as_u64().unwrap_or(0);
                let bc = b["call_count"].as_u64().unwrap_or(0);
                bc.cmp(&ac)
            });
            serde_json::json!({
                "api_key": entry.key().clone(),
                "tool_count": entry.value().entries.len(),
                "top_tools": top_tools,
            })
        })
        .collect();

    // Currently pruned tools per session (tools with zero calls past threshold)
    let pruned_sessions: Vec<serde_json::Value> = tc_state
        .session_usage
        .iter()
        .take(50)
        .filter_map(|entry| {
            let session_id = entry.key().clone();
            let usage_map = entry.value();
            let request_count = tc_state
                .session_request_count
                .get(&session_id)
                .map(|r| *r)
                .unwrap_or(0);
            let min_requests = config.tool_compression.pruning.min_requests;
            if request_count < min_requests as u64 {
                return None;
            }
            let pruned: Vec<String> = usage_map
                .iter()
                .filter(|(_name, count)| **count == 0)
                .map(|(name, _count)| name.clone())
                .collect();
            if pruned.is_empty() {
                return None;
            }
            Some(serde_json::json!({
                "session_id": session_id,
                "request_count": request_count,
                "pruned_tools": pruned,
            }))
        })
        .collect();

    // always_include allowlist from config
    let always_include = &config.tool_compression.pruning.always_include;

    // Disclosure activity: active sessions with details
    let disclosure_sessions: Vec<serde_json::Value> = tc_state
        .disclosure_state
        .iter()
        .take(50)
        .map(|entry| {
            let tool_names: Vec<String> = entry.value().iter().take(20).cloned().collect();
            serde_json::json!({
                "session_id": entry.key().clone(),
                "disclosed_tools": entry.value().len(),
                "tool_names": tool_names,
            })
        })
        .collect();

    // get_tool_schema call frequency from disclosure state
    let total_disclosed: usize = tc_state
        .disclosure_state
        .iter()
        .map(|entry| entry.value().len())
        .sum();

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "pruning": {
                "key_usage_entries": key_usage,
                "pruned_sessions": pruned_sessions,
                "always_include": always_include,
            },
            "disclosure": {
                "active_sessions": disclosure_sessions,
                "total_active_sessions": tc_state.disclosure_state.len(),
                "total_disclosed_tools": total_disclosed,
            }
        })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compression::{stats::CompressionEngineStats, CompressionLevel};
    use crate::config::{
        AdminConfig, CircuitBreakerConfig, Config, ContextConfig, CorsConfig, DashboardConfig,
        ExactCacheConfig, LoggingConfig, ModelGroup, Provider, ProviderModel, RetryConfig,
        ServerConfig, TrayConfig,
    };
    use crate::gateway::GatewayServer;
    use crate::logger::{CompressionLogMetadata, LogEntry};
    use axum::body::Body;
    use axum::http::Request;
    use chrono::{Datelike, Timelike};
    use tower::ServiceExt;

    fn test_config() -> Config {
        Config {
            prompt_library: Default::default(),
            security: Default::default(),
cache_aware_routing: Default::default(),
quota_aware_routing: Default::default(),
server: ServerConfig {
                host: "127.0.0.1".to_string(),
                port: 8080,
                request_timeout_seconds: 30,
                max_request_size_mb: 10,
                public_url: None,
            },
            tls: None,
            admin: AdminConfig::default(),
            dashboard: DashboardConfig::default(),
            cors: CorsConfig::default(),
            providers: vec![Provider {
                name: "test-provider".to_string(),
                provider_type: "openai".to_string(),
                base_url: Some("http://localhost:1234".to_string()),
                api_key_env: None,
                api_key_encrypted: None,
                api_secret_env: None,
                api_secret_encrypted: None,
                auth_method: None,
                resolved_api_key: None,
                resolved_api_secret: None,
                region: None,
                timeout_seconds: 30,
                ttfb_timeout_seconds: None,
                total_timeout_seconds: None,
                buffered_upstream_streaming: None,
                disable_parallel_tool_calls: false,
                zero_data_retention: false,
                rate_limit_max_wait_ms: None,
                max_connections: 10,
                rate_limit_per_minute: 0,
                custom_headers: Default::default(),
                user_agent: None,
                connection_pool: crate::config::ProviderConnectionPoolConfig::default(),
                budget: None,
                manual_models: vec![],
                global_inference_profile: false,
                cross_region_inference: false,
                custom_vpc_endpoint: false,
                prompt_caching: false,
                compression: None,
                memory: None,
                reasoning: true,
                codex_base_url_override: None,
                codex_model_override: None,
                instructions_override: None,
                max_rate_limit_cooldown_seconds: None,
                free_tier_preset: None,
            }],
            model_groups: vec![ModelGroup {
                strategy: Default::default(),
                name: "default".to_string(),
                version_fallback_enabled: false,
                compression: None,
                structured_output: None,
                memory: None,
                max_output_tokens: None,
                models: vec![ProviderModel {
                    weight: 1,
                    cache_support: None,
                    cache_min_tokens: None,
                    cost_per_million_cache_read_input_tokens: None,
                    cost_per_million_cache_creation_input_tokens: None,
                    provider: "test-provider".to_string(),
                    model: "gpt-4".to_string(),
                    cost_per_million_input_tokens: 0.0,
                    cost_per_million_output_tokens: 0.0,
                    priority: 100,
                    structured_output_passthrough: None,
                    tier: None,
                    context_window: 0,
                    specializations: vec![],
                    cost_per_million_reasoning_tokens: None,
                    reasoning_family: None,
                    reasoning_parameter: None,
                    accepted_efforts: None,
                    deprecation_date: None,
                    replacement_model: None,
                }],
            }],
            circuit_breaker: CircuitBreakerConfig::default(),
            retry: RetryConfig::default(),
            logging: LoggingConfig::default(),
            semantic_cache: None,
            exact_cache: ExactCacheConfig::default(),
            prometheus: None,
            context: ContextConfig::default(),
            compression: Default::default(),
            structured_output: None,
            first_launch_completed: false,
            tray: TrayConfig::default(),
            codex_instructions_url: None,
            streaming: None,
            virtual_keys: Default::default(),
            loop_detection: Default::default(),
            guardrails: None,
        webhooks: Default::default(),
        opentelemetry: Default::default(),
        model_deprecations: Default::default(),
        performance_alerts: Default::default(),
            usage_anomaly_alerts: Default::default(),
config_history: Default::default(),
updates: Default::default(),
secrets: Default::default(),
            tool_compression: Default::default(),
            model_attestation: None,
            smart_routing: Default::default(),
            memory: None,
            xhigh_models_allowlist: Default::default(),
            reasoning_models_allowlist: Default::default(),
            codex_search: None,
            web_search: None,
            reasoning_compat: Default::default(),
        }
    }

    fn compression_stats(request_id: impl Into<String>) -> CompressionStats {
        CompressionStats {
            request_id: request_id.into(),
            level: CompressionLevel::Standard,
            engines_applied: vec!["standard".to_owned()],
            strategies_applied: Vec::new(),
            original_tokens: 1_000,
            compressed_tokens: 600,
            savings_percent: 40.0,
            compression_time_ms: 12,
            auto_triggered: true,
            cache_downgrade_applied: false,
            tool_definitions_tokens_saved: 25,
            caveman_applied: false,
            timed_out: false,
            error: false,
            provider: "test-provider".to_owned(),
            model: "gpt-4".to_owned(),
            engine_results: vec![CompressionEngineStats {
                engine_name: "standard".to_owned(),
                tokens_before: 1_000,
                tokens_after: 600,
                tokens_saved: 400,
                savings_percent: 40.0,
                duration_ms: 12,
                applied: true,
            }],
        }
    }

    #[tokio::test]
    async fn compression_event_hub_replays_bounded_ring_and_live_events() {
        let hub = CompressionEventHub::new();
        for index in 0..(COMPRESSION_REPLAY_CAPACITY + 5) {
            hub.publish(compression_stats(format!("request-{index}")));
        }

        let mut subscription = hub.subscribe();
        assert_eq!(subscription.replay.len(), COMPRESSION_REPLAY_CAPACITY);
        assert_eq!(subscription.replay[0].request_id, "request-5");
        assert_eq!(
            subscription.replay.last().unwrap().request_id,
            format!("request-{}", COMPRESSION_REPLAY_CAPACITY + 4)
        );

        hub.publish(compression_stats("request-live"));
        let live = subscription.receiver.recv().await.unwrap();
        assert_eq!(live.request_id, "request-live");
    }

    #[test]
    fn compression_event_hub_replay_is_reusable_and_sanitized() {
        let hub = CompressionEventHub::default();
        let mut stats = compression_stats("Bearer replay-secret");
        stats.provider = "https://user:provider-secret@example.com".to_owned();
        stats.model = "sk-model-secret".to_owned();
        stats.engines_applied = vec!["Bearer engine-secret".to_owned()];
        stats.engine_results[0].engine_name = "AKIAENGINESECRET".to_owned();
        hub.publish(stats);

        let first = hub.subscribe();
        let second = hub.subscribe();
        assert_eq!(first.replay, second.replay);
        assert_eq!(first.replay.len(), 1);

        let json = serde_json::to_string(&first.replay[0]).unwrap();
        for secret in [
            "replay-secret",
            "provider-secret",
            "model-secret",
            "engine-secret",
            "AKIAENGINESECRET",
        ] {
            assert!(!json.contains(secret));
        }
        for content_field in ["payload", "content", "messages", "prompt", "request_body"] {
            assert!(first.replay[0]
                .to_json_value()
                .unwrap()
                .get(content_field)
                .is_none());
        }
    }

    #[test]
    fn compression_websocket_message_has_expected_safe_shape() {
        let mut stats = compression_stats("request-123");
        stats.model = "sk-websocket-secret".to_owned();

        let message = compression_message(stats);

        assert_eq!(message["type"], "compression");
        assert_eq!(message["data"]["request_id"], "request-123");
        assert_eq!(message["data"]["original_tokens"], 1_000);
        assert_eq!(message["data"]["compressed_tokens"], 600);
        assert!(message.get("payload").is_none());
        assert!(message["data"].get("content").is_none());
        assert!(!message.to_string().contains("websocket-secret"));
    }

    #[test]
    fn memory_event_hashes_namespace_and_contains_no_content() {
        let namespace = "user::vk_secret_value::project::project-hash";
        let event = MemoryDashboardEvent::new(MemoryEventType::Injection, namespace, 4);
        let message = memory_message(event.clone());

        assert_eq!(event.namespace.len(), 16);
        assert_eq!(event.namespace, hashed_namespace(namespace));
        assert_eq!(event.namespace, hashed_namespace(namespace));
        assert!(!message.to_string().contains("vk_secret_value"));
        assert_eq!(message["type"], "memory_event");
        assert_eq!(message["data"]["event_type"], "injection");
        assert_eq!(message["data"]["count"], 4);
        for field in ["content", "messages", "prompt", "request_body", "payload"] {
            assert!(message["data"].get(field).is_none());
        }
    }

    #[tokio::test]
    async fn memory_event_hub_replay_is_bounded() {
        let hub = MemoryEventHub::new();
        for index in 0..(MEMORY_REPLAY_CAPACITY + 5) {
            hub.publish(MemoryDashboardEvent::new(
                MemoryEventType::Extraction,
                &format!("user::vk-{index}"),
                index as u32,
            ));
        }
        let subscription = hub.subscribe();
        assert_eq!(subscription.replay.len(), MEMORY_REPLAY_CAPACITY);
        assert_eq!(subscription.replay[0].count, 5);
    }

    #[test]
    fn test_dashboard_index_embedded() {
        let asset = DashboardAssets::get("index.html");
        assert!(asset.is_some(), "index.html should be embedded");
        let data = asset.unwrap();
        let html = std::str::from_utf8(&data.data).unwrap();
        assert!(html.contains("OBEY-API Dashboard"));
    }

    #[test]
    fn test_dashboard_serve_not_found() {
        let resp = serve_embedded("nonexistent.file");
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }

    #[test]
    fn test_dashboard_serve_index() {
        let resp = serve_embedded("index.html");
        assert_eq!(resp.status(), StatusCode::OK);
    }

    #[test]
    fn test_dashboard_mime_types() {
        assert_eq!(mime_from_path("index.html"), "text/html; charset=utf-8");
        assert_eq!(
            mime_from_path("app.js"),
            "application/javascript; charset=utf-8"
        );
        assert_eq!(mime_from_path("style.css"), "text/css; charset=utf-8");
        assert_eq!(mime_from_path("unknown.xyz"), "application/octet-stream");
    }

    #[test]
    fn test_dashboard_html_has_required_sections() {
        let asset = DashboardAssets::get("index.html").unwrap();
        let html = std::str::from_utf8(&asset.data).unwrap();
        assert!(html.contains("Total Requests"));
        assert!(html.contains("Avg Response Time"));
        assert!(html.contains("Request Rate"));
        assert!(html.contains("Active Requests"));
        assert!(html.contains("Cumulative Cost"));
        assert!(html.contains("Cache Hit Rate"));
        assert!(html.contains("Provider Health"));
        assert!(html.contains("Circuit Breaker"));
        assert!(html.contains("Recent Errors"));
        assert!(html.contains("Log Viewer"));
        assert!(html.contains("WebSocket"));
        assert!(html.contains("conn-dot"));
        assert!(html.contains("Chart"));
    }

    #[test]
    fn test_parse_datetime_rfc3339() {
        let dt = parse_datetime("2024-01-15T10:30:00Z");
        assert!(dt.is_some());
        let dt = dt.unwrap();
        assert_eq!(dt.year(), 2024);
        assert_eq!(dt.month(), 1);
        assert_eq!(dt.day(), 15);
    }

    #[test]
    fn test_parse_datetime_bare_date() {
        let dt = parse_datetime("2024-06-01");
        assert!(dt.is_some());
        let dt = dt.unwrap();
        assert_eq!(dt.year(), 2024);
        assert_eq!(dt.month(), 6);
        assert_eq!(dt.hour(), 0);
    }

    #[test]
    fn test_parse_datetime_invalid() {
        assert!(parse_datetime("not-a-date").is_none());
        assert!(parse_datetime("").is_none());
    }

    /// Finding D3: a failed per-second count query (logger writer gone,
    /// database unavailable) must degrade to 200 with empty points, never a
    /// 5xx — logs are observability-only.
    #[tokio::test]
    async fn rate_history_degrades_to_empty_points_on_query_error() {
        let response = rate_history_response::<crate::logger::LoggerError>(Err(
            crate::logger::LoggerError::Enqueue("request log writer stopped".to_owned()),
        ));
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(json["window_seconds"], 60);
        assert_eq!(
            json["points"].as_array().map(Vec::len),
            Some(0),
            "query failure must yield empty points: {json}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn test_dashboard_metrics_enriches_circuit_breaker_state() {
        let server = GatewayServer::new(test_config(), None).await.unwrap();
        let cb = server
            .state
            .router
            .get_circuit_breaker("test-provider:gpt-4")
            .await;
        cb.record_failure(None).await;
        cb.record_failure(None).await;
        cb.record_failure(None).await;

        let app = server.build_router();
        let response = app
            .oneshot(
                Request::get("/dashboard/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
	let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
	assert!(json["circuit_breaker_states"]
		.as_array()
		.is_some_and(|arr| !arr.is_empty()));
}

/// strategy-picker-breadth, Task 8: the dashboard payload carries each
/// model group's active routing strategy as an additive
/// `group_strategies` map (group name -> snake_case strategy) next to
/// the unchanged metrics keys.
#[tokio::test]
async fn dashboard_metrics_payload_includes_group_strategies() {
let mut config = test_config();
config.model_groups[0].strategy = crate::config::RoutingStrategy::RoundRobin;
// Duplicate group names must resolve first-entry-wins (review G9),
// matching the router's `find_model_group`; the config layer permits
// duplicates, so the payload must not silently report the last one.
let mut duplicate = config.model_groups[0].clone();
duplicate.strategy = crate::config::RoutingStrategy::Weighted;
config.model_groups.push(duplicate);
// Isolated temp directory (review G4): sibling tests derive webhooks.db
// from the logs DB path, so a unique directory per test keeps every
// store isolated instead of touching the shared default SQLite paths.
let directory = tempfile::tempdir().unwrap();
config.logging.database_path = directory
.path()
.join("logs.db")
.to_string_lossy()
.into_owned();
let server = GatewayServer::new(config, None).await.unwrap();

	let response = server
		.build_router()
		.oneshot(
			Request::get("/dashboard/metrics")
				.body(Body::empty())
				.unwrap(),
		)
		.await
		.unwrap();
	assert_eq!(response.status(), StatusCode::OK);

	let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
		.await
		.unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert_eq!(
json["group_strategies"]["default"],
serde_json::json!("round_robin"),
"first entry must win for duplicate group names: {json}"
);
assert!(
json.get("provider_health").is_some(),
"flattened snapshot keys must survive: {json}"
);
}

    #[tokio::test]
    async fn dashboard_logs_filters_by_compression_level_and_provider() {
        let mut config = test_config();
        let database = tempfile::NamedTempFile::new().unwrap();
        config.logging.database_path = database.path().to_string_lossy().into_owned();
        let server = GatewayServer::new(config, None).await.unwrap();
        for (trace_id, provider, level) in [
            ("trace-standard", "test-provider", "standard"),
            ("trace-lite", "test-provider", "lite"),
            ("trace-other", "other-provider", "standard"),
        ] {
            server
                .state
                .logger
                .log(LogEntry {
                    trace_id: trace_id.to_owned(),
                    timestamp: chrono::Utc::now(),
                    method: "POST".to_owned(),
                    path: "/v1/chat/completions".to_owned(),
                    model: "gpt-4".to_owned(),
                    provider: provider.to_owned(),
                    status_code: 200,
                    duration_ms: 12,
                    cost: 0.0,
                    request_body: None,
                    response_body: None,
                    requested_model: Some("gpt-4".to_owned()),
                    responded_model: Some("gpt-4".to_owned()),
                    compression: Some(CompressionLogMetadata {
                        compression_level: level.to_owned(),
                        original_tokens: 100,
                        compressed_tokens: 80,
                        savings_percent: 20.0,
                        engines_applied: vec![level.to_owned()],
                        duration_ms: 3,
                        auto_triggered: false,
                        cache_downgrade_applied: false,
                        tool_definitions_tokens_saved: 0,
                        caveman_applied: false,
                        timed_out: false,
                        error: false,
                    }),
                    memories_injected: 0,
                    memories_stored: 0,
                    injection_tokens: 0,
                    detected_project: None,
                    cache_read_tokens: None,
                    cache_creation_tokens: None,
                    cache_savings_cents: None,
                    prefix_hash: None,
                    reasoning_tokens: None,
                    reasoning_compat_actions: None,
                    error_class: None,
                    context_reduction: None,
                    client_protocol: None,
            claude_session_id: None,
            input_tokens: None,
            output_tokens: None,
            virtual_key_id: None,
            prompt_id: None,
            prompt_version: None,
            prompt_label: None,
            output_cap_metadata: None,
client_tool: None,
guardrail_summary: None,
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
})
.unwrap();
}

let response = server
.build_router()
.oneshot(
Request::get("/dashboard/logs?provider=test-provider&compression_level=standard")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let entries: Vec<LogEntry> = serde_json::from_slice(&body).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].trace_id, "trace-standard");
        assert_eq!(
            entries[0]
                .compression
                .as_ref()
                .map(|metadata| metadata.compression_level.as_str()),
            Some("standard")
        );
    }

    #[tokio::test]
    async fn test_dashboard_errors_endpoint_returns_failed_logs() {
        let server = GatewayServer::new(test_config(), None).await.unwrap();
        server
            .state
            .logger
            .log(LogEntry {
                trace_id: "trace-1".to_string(),
                timestamp: chrono::Utc::now(),
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "gpt-4".to_string(),
                provider: "test-provider".to_string(),
                status_code: 502,
                duration_ms: 120,
                cost: 0.0,
                request_body: None,
                response_body: None,
                requested_model: Some("gpt-4".to_string()),
                responded_model: None,
                compression: None,
                memories_injected: 0,
                memories_stored: 0,
                injection_tokens: 0,
                detected_project: None,
                cache_read_tokens: None,
                cache_creation_tokens: None,
                cache_savings_cents: None,
                prefix_hash: None,
                reasoning_tokens: None,
                reasoning_compat_actions: None,
                error_class: None,
                context_reduction: None,
                client_protocol: None,
            claude_session_id: None,
            input_tokens: None,
            output_tokens: None,
            virtual_key_id: None,
            prompt_id: None,
            prompt_version: None,
            prompt_label: None,
            output_cap_metadata: None,
client_tool: None,
guardrail_summary: None,
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
})
.unwrap();

let app = server.build_router();
let response = app
.oneshot(
Request::get("/dashboard/errors")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
assert!(json.as_array().is_some_and(|arr| !arr.is_empty()));
assert_eq!(json[0]["status_code"], 502);
}

/// `/dashboard/logs` serializes `LogEntry` directly, so the read-side
/// `served_model` projection and the server-computed
/// `served_model_mismatch` flag must both ride the payload (UIs never
/// re-implement the D5 comparison).
#[tokio::test]
async fn logs_payload_carries_served_model_and_mismatch_flag() {
let mut config = test_config();
let database = tempfile::NamedTempFile::new().unwrap();
config.logging.database_path = database.path().to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();

let mut entry = content_free_row(
"trace-served-claim",
"/v1/chat/completions",
200,
None,
chrono::Utc::now(),
);
entry.responded_model = Some("gpt-4o".to_owned());
entry.served_model = Some("gpt-4o-mini".to_owned());
entry.served_model_mismatch = true;
server.state.logger.log(entry).unwrap();

let response = server
.build_router()
.oneshot(
Request::get("/dashboard/logs?trace_id=trace-served-claim")
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
.await
.unwrap();
let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
let first = json
.as_array()
.and_then(|entries| entries.first())
.expect("logs payload is a non-empty array");
assert_eq!(first["served_model"], serde_json::json!("gpt-4o-mini"));
assert_eq!(first["served_model_mismatch"], serde_json::json!(true));
}

    fn content_free_row(
        trace_id: &str,
        path: &str,
        status_code: u16,
        error_class: Option<&str>,
        timestamp: chrono::DateTime<chrono::Utc>,
    ) -> LogEntry {
        LogEntry {
            trace_id: trace_id.to_owned(),
            timestamp,
            method: "POST".to_owned(),
            path: path.to_owned(),
            model: "glm-5.3:dev".to_owned(),
            provider: "Electron Hub".to_owned(),
            status_code,
            duration_ms: 0,
            cost: 0.0,
            request_body: None,
            response_body: None,
            requested_model: None,
            responded_model: None,
            compression: None,
            memories_injected: 0,
            memories_stored: 0,
            injection_tokens: 0,
            detected_project: None,
            cache_read_tokens: None,
            cache_creation_tokens: None,
            cache_savings_cents: None,
            prefix_hash: None,
            reasoning_tokens: None,
            reasoning_compat_actions: None,
            error_class: error_class.map(str::to_owned),
            context_reduction: None,
            client_protocol: None,
    claude_session_id: None,
    input_tokens: None,
    output_tokens: None,
    virtual_key_id: None,
            prompt_id: None,
            prompt_version: None,
            prompt_label: None,
            output_cap_metadata: None,
client_tool: None,
guardrail_summary: None,
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
}
}

/// ADR 0002 guard: failed attempts of a request that later succeeded
    /// (local skips, timeouts, upstream errors) stay on the Errors tab no
    /// matter how many successful requests were logged after them.
    #[tokio::test]
    async fn errors_tab_includes_failed_attempts_on_successful_request() {
        let mut config = test_config();
        let database = tempfile::NamedTempFile::new().unwrap();
        config.logging.database_path = database.path().to_string_lossy().into_owned();
        let server = GatewayServer::new(config, None).await.unwrap();
        let logger = &server.state.logger;
        let earlier = chrono::Utc::now() - chrono::Duration::seconds(30);
        for (class, status) in [
            ("rate_limit_skip", 429),
            ("ttfb_timeout", 504),
            ("upstream_http_404", 404),
        ] {
            logger
                .log(content_free_row(
                    "trace-recovered",
                    "/v1/chat/completions#attempt",
                    status,
                    Some(class),
                    earlier,
                ))
                .unwrap();
        }
        logger
            .log(content_free_row(
                "trace-recovered",
                "/v1/chat/completions",
                200,
                None,
                earlier,
            ))
            .unwrap();
        // More newer successes than the old `limit * 4` scan window held.
        let now = chrono::Utc::now();
        for i in 0..101 {
            logger
                .log(content_free_row(
                    &format!("trace-ok-{i}"),
                    "/v1/chat/completions",
                    200,
                    None,
                    now,
                ))
                .unwrap();
        }

        let response = server
            .build_router()
            .oneshot(
                Request::get("/dashboard/errors")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 256 * 1024)
            .await
            .unwrap();
        let entries: Vec<LogEntry> = serde_json::from_slice(&body).unwrap();
        for class in ["rate_limit_skip", "ttfb_timeout", "upstream_http_404"] {
            let row = entries
                .iter()
                .find(|e| e.error_class.as_deref() == Some(class))
                .unwrap_or_else(|| panic!("{class} attempt missing from Errors tab: {entries:?}"));
            assert_eq!(row.trace_id, "trace-recovered");
            assert_eq!(row.path, "/v1/chat/completions#attempt");
            assert!(row.request_body.is_none() && row.response_body.is_none());
        }
        assert!(entries.iter().all(|e| e.status_code >= 400));
    }

    /// Model-deprecation rows in the recent-alerts feed
    /// (model-deprecation-alerts spec, Task 9): a `model.deprecated`
    /// ledger row must surface in the dashboard snapshot's
    /// `recent_budget_alerts` (the `webhook.test`-only filter does
    /// NOT exclude it) with `threshold_percent: None` (no
    /// `data.percent` key in a deprecation payload — design,
    /// AlertSummary.threshold_percent is None for deprecation rows).
    #[tokio::test]
    async fn dashboard_snapshot_feed_includes_model_deprecated_rows() {
        let mut config = test_config();
        let database = tempfile::NamedTempFile::new().unwrap();
        config.logging.database_path = database.path().to_string_lossy().into_owned();
        let server = GatewayServer::new(config, None).await.unwrap();

        // Seed the alert ledger with one model.deprecated row (the
        // D9 seam shape: payload = the serialized event envelope).
        // Fresh UUID: the sibling webhooks.db derivation can collide
        // across parallel dashboard tests sharing one temp dir.
        let event_id = uuid::Uuid::new_v4().to_string();
        let payload = serde_json::json!({
            "id": event_id,
            "type": "model.deprecated",
            "created_at": "2026-11-14T19:00:00Z",
            "signed": false,
            "data": {
                "provider": "test-provider",
                "model": "gpt-4",
                "evidence_source": "provider_metadata",
                "requests_7d": 3,
                "runtime_gone": false
            }
        });
server
.state
.webhook_ledger
.insert_event(
&event_id,
"model.deprecated",
"model",
"model:test-provider/gpt-4",
&payload.to_string(),
chrono::Utc::now().timestamp(),
)
.unwrap();

let snapshot = build_dashboard_snapshot(&server.state).await;
let row = snapshot
.recent_budget_alerts
.iter()
.find(|alert| alert.event_type == "model.deprecated")
.unwrap_or_else(|| {
panic!(
"model.deprecated missing from recent-alerts feed: {:?}",
snapshot.recent_budget_alerts
)
});
 assert_eq!(row.scope_label, "model:test-provider/gpt-4");
 assert!(
 row.threshold_percent.is_none(),
 "deprecation rows carry no percent — threshold_percent must tolerate None"
 );
 }

 /// Performance-anomaly rows in the recent-alerts feed
 /// (performance-alerts, Task 6): a `performance.anomaly` ledger
 /// row surfaces in `recent_budget_alerts` with signal,
 /// observed_value and baseline_value extracted from the ledger
 /// payload the same way `threshold_percent` is; sibling budget
 /// rows keep the new fields `None` (and serialize without the
 /// new keys via `skip_serializing_if`).
#[tokio::test]
async fn dashboard_snapshot_feed_includes_performance_anomaly_rows() {
let mut config = test_config();
// Unique temp DIRECTORY (not a named file): the sibling webhooks.db
// derivation places webhooks.db next to the logs database, so a
// shared-parent named file can collide across parallel dashboard
// tests — one directory per test keeps the sibling store isolated.
let directory = tempfile::tempdir().unwrap();
config.logging.database_path = directory
.path()
.join("logs.db")
.to_string_lossy()
.into_owned();
let server = GatewayServer::new(config, None).await.unwrap();

 // Fresh UUIDs: the sibling webhooks.db derivation can collide
 // across parallel dashboard tests sharing one temp dir.
 let perf_id = uuid::Uuid::new_v4().to_string();
 let payload = serde_json::json!({
 "id": perf_id,
 "type": "performance.anomaly",
 "created_at": "2026-11-23T06:00:00Z",
 "signed": false,
 "data": {
 "signal": "spend",
 "scope": "provider",
 "name": "openai",
 "observed_value": 84.2,
 "baseline_value": 24.8,
 "unit": "usd",
 "evaluated_day": "2026-11-22",
 "threshold": ">=3x baseline and >=$50 over"
 }
 });
 server
 .state
 .webhook_ledger
 .insert_event(
 &perf_id,
 "performance.anomaly",
 "provider",
 "openai",
 &payload.to_string(),
 chrono::Utc::now().timestamp(),
 )
 .unwrap();
 let budget_id = uuid::Uuid::new_v4().to_string();
 let budget_payload = serde_json::json!({
 "id": budget_id,
 "type": "budget.warning",
 "created_at": "2026-11-23T06:01:00Z",
 "signed": false,
 "data": {
 "scope": "provider",
 "name": "openai",
 "limit_usd": 100.0,
 "spent_usd": 85.0,
 "percent": 80,
 "window": "daily"
 }
 });
 server
 .state
 .webhook_ledger
 .insert_event(
 &budget_id,
 "budget.warning",
 "provider",
 "openai",
 &budget_payload.to_string(),
 chrono::Utc::now().timestamp(),
 )
 .unwrap();

 let snapshot = build_dashboard_snapshot(&server.state).await;
 let perf = snapshot
 .recent_budget_alerts
 .iter()
.find(|alert| alert.event_type == "performance.anomaly" && alert.scope_label == "openai")
.unwrap_or_else(|| {
panic!(
"performance.anomaly for the seeded scope missing from recent-alerts feed: {:?}",
snapshot.recent_budget_alerts
)
});
assert_eq!(perf.scope_label, "openai");
assert_eq!(perf.signal.as_deref(), Some("spend"));
assert_eq!(perf.observed_value, Some(84.2));
assert_eq!(perf.baseline_value, Some(24.8));
assert!(perf.threshold_percent.is_none());

// The serialized performance entry carries all three performance
// fields (signal, observed_value, baseline_value) for the seeded
// scope — the feed contract the dashboard JS renders verbatim.
let perf_serialized = serde_json::to_string(perf).unwrap();
assert!(perf_serialized.contains("\"signal\":\"spend\""));
assert!(perf_serialized.contains("\"observed_value\":84.2"));
assert!(perf_serialized.contains("\"baseline_value\":24.8"));

 let budget = snapshot
 .recent_budget_alerts
 .iter()
.find(|alert| alert.event_type == "budget.warning" && alert.scope_label == "openai")
.unwrap_or_else(|| {
panic!(
"budget.warning for the seeded scope missing from recent-alerts feed: {:?}",
snapshot.recent_budget_alerts
)
});
 assert_eq!(budget.threshold_percent, Some(80));
 assert!(budget.signal.is_none());
 assert!(budget.observed_value.is_none());
 assert!(budget.baseline_value.is_none());

// Budget rows serialize without the new keys (skip_serializing_if).
let serialized = serde_json::to_string(budget).unwrap();
assert!(!serialized.contains("\"signal\""));
assert!(!serialized.contains("\"observed_value\""));
assert!(!serialized.contains("\"baseline_value\""));
}

/// Req 11.2: `limit` defaults to 100, is capped at 1000, and negative
/// or overflowing values clamp to the cap — never unlimited.
#[test]
fn log_limit_clamps_to_default_and_cap() {
assert_eq!(clamp_limit_param(None), DEFAULT_LOG_LIMIT);
assert_eq!(clamp_limit_param(Some(0)), 0);
assert_eq!(clamp_limit_param(Some(7)), 7);
assert_eq!(clamp_limit_param(Some(1_000)), MAX_LOG_LIMIT);
assert_eq!(clamp_limit_param(Some(5_000)), MAX_LOG_LIMIT);
assert_eq!(clamp_limit_param(Some(-1)), MAX_LOG_LIMIT);
assert_eq!(clamp_limit_param(Some(i64::MIN)), MAX_LOG_LIMIT);
assert_eq!(clamp_limit_param(Some(i64::MAX)), MAX_LOG_LIMIT);
assert_eq!(
effective_limit(None),
DEFAULT_LOG_LIMIT,
"filter without a limit still reads a bounded page"
);
assert_eq!(effective_limit(Some(usize::MAX)), MAX_LOG_LIMIT);
}

/// Req 11.2 (SQL side): the LIMIT clause is always finite, so a huge
/// table can never be dumped through the dashboard read path.
#[tokio::test]
async fn dashboard_logs_limit_is_enforced_in_sql() {
let mut config = test_config();
let database = tempfile::NamedTempFile::new().unwrap();
config.logging.database_path = database.path().to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();
let now = chrono::Utc::now();
for index in 0..5 {
let mut row = content_free_row(&format!("trace-limit-{index}"), "/v1/chat/completions", 200, None, now);
row.timestamp = now - chrono::Duration::seconds(index);
server.state.logger.log(row).unwrap();
}
server.state.logger.flush();

let app = server.build_router();
let response = app
.oneshot(
Request::get("/dashboard/logs?limit=-1")
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let entries: Vec<LogEntry> =
serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
.unwrap();
assert_eq!(entries.len(), 5, "negative limit must not error or over-fetch");
}

/// Req 12.1: `client_protocol` reaches the SQL WHERE clause instead of
/// being silently dropped.
#[tokio::test]
async fn dashboard_logs_client_protocol_filter_passthrough() {
let mut config = test_config();
let database = tempfile::NamedTempFile::new().unwrap();
config.logging.database_path = database.path().to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();
let now = chrono::Utc::now();
let mut anthropic = content_free_row("trace-anthropic", "/v1/messages", 200, None, now);
anthropic.client_protocol = Some("anthropic".to_owned());
server.state.logger.log(anthropic).unwrap();
let mut gemini = content_free_row("trace-gemini", "/v1beta/models/g:generateContent", 200, None, now);
gemini.client_protocol = Some("gemini".to_owned());
server.state.logger.log(gemini).unwrap();
server
.state
.logger
.log(content_free_row(
"trace-legacy",
"/v1/chat/completions",
200,
None,
now,
))
.unwrap();
server.state.logger.flush();

let app = server.build_router();
let response = app
.oneshot(
Request::get("/dashboard/logs?client_protocol=anthropic")
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let entries: Vec<LogEntry> =
serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
.unwrap();
assert_eq!(entries.len(), 1, "only the anthropic row matches: {entries:?}");
assert_eq!(entries[0].trace_id, "trace-anthropic");
assert_eq!(entries[0].client_protocol.as_deref(), Some("anthropic"));
}

/// Req 11.3: bodies stay out of the SELECT list unless the caller opts
/// in — and the opt-in still returns them.
#[tokio::test]
async fn dashboard_logs_bodies_only_fetched_when_requested() {
let mut config = test_config();
config.logging.request_body_logging = true;
config.logging.response_body_logging = true;
let database = tempfile::NamedTempFile::new().unwrap();
config.logging.database_path = database.path().to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();
let mut row = content_free_row("trace-body", "/v1/chat/completions", 200, None, chrono::Utc::now());
row.request_body = Some("{\"model\":\"gpt-4\"}".to_owned());
row.response_body = Some("{\"choices\":[]}".to_owned());
server.state.logger.log(row).unwrap();
server.state.logger.flush();

let app = server.build_router();
let response = app
.clone()
.oneshot(
Request::get("/dashboard/logs?trace_id=trace-body&include_bodies=false")
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let entries: Vec<LogEntry> =
serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
.unwrap();
assert_eq!(entries.len(), 1);
assert!(entries[0].request_body.is_none() && entries[0].response_body.is_none());

let response = app
.oneshot(
Request::get("/dashboard/logs?trace_id=trace-body&include_bodies=true")
.body(Body::empty())
.unwrap(),
)
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let entries: Vec<LogEntry> =
serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
.unwrap();
assert_eq!(entries.len(), 1);
assert_eq!(entries[0].request_body.as_deref(), Some("{\"model\":\"gpt-4\"}"));
assert_eq!(entries[0].response_body.as_deref(), Some("{\"choices\":[]}"));
}

/// Req 11.1: the Errors tab read runs off the writer thread on a fresh
/// read-only connection and still surfaces failed attempts.
#[tokio::test]
async fn dashboard_errors_read_only_off_writer() {
let mut config = test_config();
let database = tempfile::NamedTempFile::new().unwrap();
config.logging.database_path = database.path().to_string_lossy().into_owned();
let server = GatewayServer::new(config, None).await.unwrap();
let now = chrono::Utc::now();
server
.state
.logger
.log(content_free_row(
"trace-fail",
"/v1/chat/completions",
500,
Some("upstream_http_500"),
now,
))
.unwrap();
server
.state
.logger
.log(content_free_row(
"trace-ok",
"/v1/chat/completions",
200,
None,
now,
))
.unwrap();
server.state.logger.flush();

let response = server
.build_router()
.oneshot(Request::get("/dashboard/errors").body(Body::empty()).unwrap())
.await
.unwrap();
assert_eq!(response.status(), StatusCode::OK);
let entries: Vec<LogEntry> =
serde_json::from_slice(&axum::body::to_bytes(response.into_body(), 1024 * 1024).await.unwrap())
.unwrap();
assert_eq!(entries.len(), 1, "only the failed row: {entries:?}");
assert_eq!(entries[0].trace_id, "trace-fail");
assert!(entries[0].request_body.is_none() && entries[0].response_body.is_none());
}
}
