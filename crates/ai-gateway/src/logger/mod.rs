#![allow(dead_code)]
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::Mutex;
use thiserror::Error;

use crate::{
    compression::{
        stats::{sanitize_operational_metadata, CompressionStats, MAX_ENGINE_LABEL_LEN},
        CompressionLevel,
    },
    config::{LoggingConfig, ProviderModel},
    context::overflow::{ContextReductionStrategy, ReductionOutcome},
    models::openai::Usage as OpenAIUsage,
    router::cache_cost::{compute_actual_cost, extract_cache_usage},
    router::sticky_cache::CacheUsage,
    security::redact::redact_secrets,
};

#[derive(Debug, Error)]
pub enum LoggerError {
    #[error("Database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Failed to enqueue log command: {0}")]
    Enqueue(String),
}

pub type Result<T> = std::result::Result<T, LoggerError>;

const MAX_COMPRESSION_ENGINES: usize = 32;

/// Content-free compression metadata persisted with a request log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompressionLogMetadata {
    #[serde(alias = "level")]
    pub compression_level: String,
    pub original_tokens: u32,
    pub compressed_tokens: u32,
    pub savings_percent: f64,
    pub engines_applied: Vec<String>,
    pub duration_ms: u64,
    pub auto_triggered: bool,
    #[serde(default)]
    pub cache_downgrade_applied: bool,
    #[serde(default)]
    pub tool_definitions_tokens_saved: u32,
    #[serde(default)]
    pub caveman_applied: bool,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(default)]
    pub error: bool,
}

impl From<&CompressionStats> for CompressionLogMetadata {
    fn from(stats: &CompressionStats) -> Self {
        Self {
            compression_level: compression_level_label(stats.level).to_owned(),
            original_tokens: stats.original_tokens,
            compressed_tokens: stats.compressed_tokens,
            savings_percent: if stats.savings_percent.is_finite() {
                stats.savings_percent.clamp(0.0, 100.0)
            } else {
                0.0
            },
            engines_applied: stats
                .engines_applied
                .iter()
                .take(MAX_COMPRESSION_ENGINES)
                .map(|engine| sanitize_operational_metadata(engine, MAX_ENGINE_LABEL_LEN))
                .collect(),
            duration_ms: stats.compression_time_ms,
            auto_triggered: stats.auto_triggered,
            cache_downgrade_applied: stats.cache_downgrade_applied,
            tool_definitions_tokens_saved: stats.tool_definitions_tokens_saved,
            caveman_applied: stats.caveman_applied,
            timed_out: stats.timed_out,
            error: stats.error,
        }
    }
}

impl CompressionLogMetadata {
    fn sanitized(&self) -> Self {
        let savings_percent = if self.original_tokens == 0 {
            0.0
        } else {
            f64::from(self.original_tokens.saturating_sub(self.compressed_tokens)) * 100.0
                / f64::from(self.original_tokens)
        };

        Self {
            compression_level: sanitize_compression_level(&self.compression_level),
            original_tokens: self.original_tokens,
            compressed_tokens: self.compressed_tokens,
            savings_percent,
            engines_applied: self
                .engines_applied
                .iter()
                .take(MAX_COMPRESSION_ENGINES)
                .map(|engine| sanitize_operational_metadata(engine, MAX_ENGINE_LABEL_LEN))
                .collect(),
            duration_ms: self.duration_ms,
            auto_triggered: self.auto_triggered,
            cache_downgrade_applied: self.cache_downgrade_applied,
            tool_definitions_tokens_saved: self.tool_definitions_tokens_saved,
            caveman_applied: self.caveman_applied,
            timed_out: self.timed_out,
            error: self.error,
        }
    }
}

fn compression_level_label(level: CompressionLevel) -> &'static str {
    match level {
        CompressionLevel::None => "none",
        CompressionLevel::Lite => "lite",
        CompressionLevel::Standard => "standard",
        CompressionLevel::Aggressive => "aggressive",
        CompressionLevel::Ultra => "ultra",
        CompressionLevel::Rtk => "rtk",
        CompressionLevel::Stacked => "stacked",
    }
}

fn sanitize_compression_level(level: &str) -> String {
    let sanitized = sanitize_operational_metadata(level, 32).to_ascii_lowercase();
    if sanitized
        .chars()
        .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
    {
        sanitized
    } else {
        String::new()
    }
}

fn compression_log_metadata_from_json(json: &str) -> Option<CompressionLogMetadata> {
    match serde_json::from_str::<CompressionLogMetadata>(json) {
        Ok(metadata) => Some(metadata.sanitized()),
        Err(error) => {
            tracing::warn!(%error, "Ignoring malformed compression log metadata");
            None
        }
    }
}

/// Content-free context-reduction metadata persisted with a request log
/// (context-overflow spec, task 5.1). Mirrors the reduction outcome the
/// proactive gate produced for the attempt that served the request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextReductionLog {
    pub strategy: String,
    pub original_tokens: u32,
    pub final_tokens: u32,
    pub groups_removed: usize,
    pub tool_results_cleared: usize,
    pub summarized: bool,
    pub fallback_from_summarization: bool,
}

impl From<&ReductionOutcome> for ContextReductionLog {
    fn from(outcome: &ReductionOutcome) -> Self {
        Self {
            strategy: context_reduction_strategy_label(outcome.strategy_applied).to_owned(),
            original_tokens: outcome.original_tokens,
            final_tokens: outcome.final_tokens,
            groups_removed: outcome.groups_removed,
            tool_results_cleared: outcome.tool_results_cleared,
            summarized: outcome.summarized,
            fallback_from_summarization: outcome.fallback_from_summarization,
        }
    }
}

fn context_reduction_strategy_label(strategy: ContextReductionStrategy) -> &'static str {
    match strategy {
        ContextReductionStrategy::RemoveOldest => "remove_oldest",
        ContextReductionStrategy::SlidingWindow => "sliding_window",
        ContextReductionStrategy::ClearToolsThenRemove => "clear_tools_then_remove",
        ContextReductionStrategy::SummarizeThenTrim => "summarize_then_trim",
    }
}

fn context_reduction_log_from_json(json: &str) -> Option<ContextReductionLog> {
    match serde_json::from_str::<ContextReductionLog>(json) {
        Ok(metadata) => Some(metadata),
        Err(error) => {
            tracing::warn!(%error, "Ignoring malformed context reduction log metadata");
            None
        }
    }
}

/// Log entry for a single request
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEntry {
    pub trace_id: String,
    pub timestamp: DateTime<Utc>,
    pub method: String,
    pub path: String,
    pub model: String,
    pub provider: String,
    pub status_code: u16,
    pub duration_ms: u64,
    pub cost: f64,
    pub request_body: Option<String>,
    pub response_body: Option<String>,
    /// The model version originally requested by the client
    pub requested_model: Option<String>,
    /// The model version that actually responded (may differ if version fallback occurred)
    pub responded_model: Option<String>,
    /// Content-free metadata describing request compression, when applied or attempted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compression: Option<CompressionLogMetadata>,
    #[serde(default)]
    pub memories_injected: u32,
    #[serde(default)]
    pub memories_stored: u32,
    #[serde(default)]
    pub injection_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detected_project: Option<String>,
    /// Prompt tokens served from the upstream KV cache for this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<i64>,
    /// Prompt tokens written into the upstream cache for this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_creation_tokens: Option<i64>,
    /// Effective cache savings in cents of USD, rounded:
    /// `(base_price_cost - actual_cost) * 100`. Negative when cache-creation
    /// surcharges exceed cache-read savings.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_savings_cents: Option<i64>,
    /// Hex-encoded prefix affinity hash ([`encode_prefix_hash`]) when
    /// cache-aware routing computed one for this request.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefix_hash: Option<String>,
    /// Reasoning/thinking tokens attributable to this response, extracted
    /// from the provider usage object (any carrier shape, never
    /// double-counted) (Req 4.7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
    /// JSON report of reasoning-compat strip/normalize actions taken for
    /// this request: counts and model/family identifiers only, never
    /// reasoning payloads, signatures, or redacted data (Req 4.6).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_compat_actions: Option<String>,
    /// Content-free failure class (`crate::error::error_class_for` values).
    /// Always stored, independent of body logging.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_class: Option<String>,
    /// Content-free metadata describing a proactive context reduction
    /// applied to the attempt that served this request (context-overflow
    /// spec, task 5.1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_reduction: Option<ContextReductionLog>,
    /// Client wire protocol that produced this request: `chat`,
    /// `responses`, or `anthropic` (anthropic-messages-front-door Req
    /// 6.3). `None` (column NULL) means the classic chat front door and
    /// pre-protocol rows, so legacy traffic stays NULL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_protocol: Option<String>,
    /// Opaque Claude Code session/agent identifier
    /// (`x-claude-code-session-id` / `x-claude-code-agent-id`) recorded
    /// for session/subagent cost attribution (Req 5.5). Stored verbatim;
    /// never parsed out of prompt content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub claude_session_id: Option<String>,
    /// Input (prompt) tokens reported by the provider for this request
    /// (cost-reporting spec, Req 1.1/2.1). NULL when no usage was
    /// reported — unknown, not zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_tokens: Option<i64>,
    /// Output (completion) tokens reported by the provider for this
    /// request (cost-reporting spec, Req 1.1/2.1). NULL when no usage
    /// was reported.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_tokens: Option<i64>,
    /// Virtual key id that authenticated the request (cost-reporting
    /// spec, Req 2.1/2.2); persisted as the `key_id` column so the
    /// cost-reporting PRAGMA probe picks it up. NULL for anonymous
    /// traffic (reported as `unattributed`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub virtual_key_id: Option<String>,
    /// Prompt-library id of the template that seeded this request
    /// (prompt-library-versioning spec, Req 4.4). NULL for ordinary
    /// calls; never carries template content or variable values.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_id: Option<String>,
    /// Prompt-library version resolved for this request (Req 4.4).
    /// NULL whenever `prompt_id` is NULL.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_version: Option<i64>,
/// Content-free prompt label at resolution time (Req 4.4); the
/// label may have drifted since the row was written, so this is a
/// point-in-time snapshot, not a join key.
#[serde(default, skip_serializing_if = "Option::is_none")]
pub prompt_label: Option<String>,
    /// Content-free metadata describing output cap application when a cap
    /// was applied (response-output-caps spec, Task 5). Contains `applied_value`
    /// and `originals` fields without response content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_cap_metadata: Option<serde_json::Value>,
    /// Canonical coding-tool attribution token (`claude-code`, `codex`,
    /// `cursor`, `gemini-cli`, `qwen-code`, `roo-code`, `opencode`,
    /// `unattributed`) computed once from the original client request's
    /// headers (per-seat-coding-tool-spend-views spec, Req 1.1/1.8).
 /// Never the raw User-Agent string. Rows written before the column
 /// existed read back as NULL; report readers normalize NULL to
 /// `unattributed`.
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub client_tool: Option<String>,
 /// Content-free guardrail summary for the request (stages executed and
 /// non-pass action labels per phase; pipeline/stage names only, never
 /// matched content).
 #[serde(default, skip_serializing_if = "Option::is_none")]
 pub guardrail_summary: Option<String>,
}

impl LogEntry {
    /// Builder-style setter for the cache telemetry columns.
    ///
    /// Router-side wiring seam: success paths that already hold a
    /// [`CacheUsage`], the computed savings cents, and the prefix hash call
    /// `entry.with_cache(Some(&usage), savings_cents, Some(hash))` before
    /// `logger.log(entry)`; callers without cache data pass `None` and the
    /// columns stay NULL.
    pub fn with_cache(
        mut self,
        cache_usage: Option<&CacheUsage>,
        cache_savings_cents: Option<i64>,
        prefix_hash: Option<u64>,
    ) -> Self {
        if let Some(usage) = cache_usage {
            let (read, creation) = cache_usage_token_columns(usage);
            self.cache_read_tokens = read;
            self.cache_creation_tokens = creation;
        }
        self.cache_savings_cents = cache_savings_cents;
        self.prefix_hash = prefix_hash.map(encode_prefix_hash);
        self
    }

    /// Builder-style setter for the reasoning telemetry columns.
    ///
    /// Router-side wiring seam: success paths that extracted reasoning
    /// usage (`reasoning_compat::cost::extract_reasoning_usage`) and a
    /// compat strip/normalize report call
    /// `entry.with_reasoning_usage(Some(tokens), Some(report_json))`
    /// before `logger.log(entry)`; callers without reasoning data pass
    /// `None` and the columns stay NULL.
    pub fn with_reasoning_usage(
        mut self,
        reasoning_tokens: Option<u32>,
        actions: Option<String>,
    ) -> Self {
        self.reasoning_tokens = reasoning_tokens;
        self.reasoning_compat_actions = actions;
        self
    }

    /// Builder-style setter for the context-reduction telemetry column.
    ///
    /// Router-side wiring seam (context-overflow spec, task 5.1): the
    /// response-extras reader calls `entry.with_context_reduction(outcome)`
    /// before `logger.log(entry)`; callers without a reduction pass `None`
    /// and the column stays NULL.
    pub fn with_context_reduction(mut self, outcome: Option<&ReductionOutcome>) -> Self {
        self.context_reduction = outcome.map(ContextReductionLog::from);
        self
    }
}

/// Hex-encodes a prefix affinity hash as 16 lowercase hex digits.
pub fn encode_prefix_hash(hash: u64) -> String {
    format!("{hash:016x}")
}

/// Maps a [`CacheUsage`] into the `(cache_read_tokens, cache_creation_tokens)`
/// log columns, widening the `u64` counts through `i64::try_from`.
pub fn cache_usage_token_columns(usage: &CacheUsage) -> (Option<i64>, Option<i64>) {
    (
        i64::try_from(usage.cache_read_input_tokens).ok(),
        i64::try_from(usage.cache_creation_input_tokens).ok(),
    )
}

/// Computes the effective cache savings of a completed response in cents.
///
/// `savings = round((base_price_cost - actual_cost) * 100)` where
/// `base_price_cost` prices every prompt token at the uncached input rate —
/// what the turn would have cost without prompt caching — and `actual_cost`
/// is [`compute_actual_cost`] with the model's cache prices. Returns `None`
/// when the usage object reports no cached tokens, so cache-unaware requests
/// keep NULL columns.
pub fn compute_cache_savings_cents(model: &ProviderModel, usage: &OpenAIUsage) -> Option<i64> {
    let cache = extract_cache_usage(usage);
    if cache.cache_read_input_tokens == 0 && cache.cache_creation_input_tokens == 0 {
        return None;
    }
    let base_cost = (f64::from(usage.prompt_tokens) * model.cost_per_million_input_tokens
        + f64::from(usage.completion_tokens) * model.cost_per_million_output_tokens)
        / 1_000_000.0;
    let actual_cost = compute_actual_cost(model, usage);
    Some(((base_cost - actual_cost) * 100.0).round() as i64)
}

/// Filter for querying log entries
#[derive(Debug, Clone, Default)]
pub struct LogFilter {
    pub trace_id: Option<String>,
    pub start_time: Option<DateTime<Utc>>,
    pub end_time: Option<DateTime<Utc>>,
    pub model: Option<String>,
    pub provider: Option<String>,
    pub status_code: Option<u16>,
    /// Only rows with `status_code >= min_status_code` (applied before
    /// `limit`, so the newest N errors are found however many successes
    /// followed them).
    pub min_status_code: Option<u16>,
    pub compression_level: Option<String>,
/// Exact-match `client_protocol` filter (`chat` | `responses` |
/// `anthropic` | `gemini` | `memory_consolidation` | `memory_extraction`). Rows with a NULL `client_protocol` (legacy chat
    /// traffic) never match, per SQL NULL semantics.
    pub client_protocol: Option<String>,
    /// Exact-match Claude session/agent identifier filter (Req 5.5).
    pub claude_session_id: Option<String>,
    /// Exact-match coding-tool attribution filter
    /// (per-seat-coding-tool-spend-views spec, Req 5.1). Canonical token
    /// (`claude-code`, `codex`, ...) or `unattributed`; the comparison
    /// normalizes NULL/blank to `unattributed` so legacy rows match.
    pub client_tool: Option<String>,
    /// Exact-match prompt-library id filter (prompt-library-versioning
    /// spec, Req 4.4). Rows written before prompt attribution (and all
    /// ordinary calls) have a NULL `prompt_id` and never match, per SQL
    /// NULL semantics.
    pub prompt_id: Option<String>,
    /// Exact-match prompt-library version filter (Req 4.4).
    pub prompt_version: Option<i64>,
    pub limit: Option<usize>,
}

/// Depth of the bounded queue feeding the writer thread. Request handlers
/// never block on log writes: when the queue is full because the disk
/// cannot keep up, commands are dropped with a warning instead of
/// stalling the hot path.
const LOG_QUEUE_CAPACITY: usize = 4096;

/// Maximum number of entries committed per transaction on the writer
/// thread. Batched transactions amortize fsync cost across concurrent
/// requests instead of paying one autocommit fsync per entry.
const MAX_WRITE_BATCH: usize = 64;

/// Command processed by the dedicated writer thread. The command channel
/// is FIFO, so a `Query` or `CountBySecond` always observes every `Write`
/// enqueued before it.
enum LoggerCommand {
    Write(LogEntry, Option<u64>),
    Query {
        filter: Box<LogFilter>,
        responder: mpsc::Sender<Result<Vec<LogEntry>>>,
    },
    CountBySecond {
        start_epoch: i64,
        responder: mpsc::Sender<Result<Vec<(i64, u64)>>>,
    },
    Cleanup {
        responder: mpsc::Sender<Result<usize>>,
    },
    Checkpoint {
        responder: mpsc::Sender<()>,
    },
}

/// Request logger with a SQLite backend driven by a dedicated writer
/// thread.
///
/// `log` enqueues onto a bounded channel and returns immediately, so
/// request handlers never block on disk I/O and never contend on a
/// connection mutex. The writer thread owns the only `Connection`, batches
/// consecutive writes into a single transaction, and services queries and
/// maintenance commands in FIFO order.
pub struct RequestLogger {
    sender: Option<SyncSender<LoggerCommand>>,
    /// `JoinHandle` is `Send` but not `Sync`; the `Mutex` keeps the logger
    /// shareable via `Arc<AppState>` across axum handlers.
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Database path retained for read-side callers (cost-reporting
    /// aggregate queries): the writer thread owns the only write
    /// `Connection`, so read workloads open their own connection against
    /// this path (WAL mode allows concurrent readers without blocking the
    /// writer). Not used by the logger itself after construction.
    database_path: String,
}

impl RequestLogger {
    /// Create a new RequestLogger with the given configuration
    pub fn new(config: LoggingConfig) -> Result<Self> {
        let db_path = Path::new(&config.database_path);

        // Create parent directory if it doesn't exist
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(db_path)?;
        let database_path = db_path.to_string_lossy().into_owned();

        // WAL + NORMAL synchronous keeps batched commits cheap; flush()
        // checkpoints the WAL for durability on graceful shutdown. Applied
        // before the schema migration so its ~30 DDL statements do not each
        // pay a rollback-journal fsync (the connection moves to the writer).
        let _ = conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA busy_timeout=5000;",
        );

        // Create schema
        Self::create_schema(&conn)?;
        // Move the schema out of the WAL into the main file (one fsync), so
        // the on-disk layout after startup matches a rollback-journal
        // migration: readers opening the file see the schema there.
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");

        let (sender, receiver) = mpsc::sync_channel(LOG_QUEUE_CAPACITY);
        let writer = std::thread::Builder::new()
            .name("request-log-writer".to_owned())
            .spawn(move || writer_loop(conn, config, receiver))
            .map_err(LoggerError::from)?;

        Ok(Self {
            sender: Some(sender),
            writer: Mutex::new(Some(writer)),
            database_path,
        })
    }

    /// Database file path for read-side callers (cost-reporting aggregate
    /// queries). The writer thread owns the only write connection; readers
    /// open their own `rusqlite::Connection` against this path (WAL mode
    /// permits concurrent readers). See `cost_reporting::query`.
    pub fn database_path(&self) -> &str {
        &self.database_path
    }

    /// Enqueue a command without ever blocking the caller.
    fn send_command(&self, command: LoggerCommand) -> Result<()> {
        let Some(sender) = self.sender.as_ref() else {
            return Err(LoggerError::Enqueue(
                "request log writer is shut down".to_owned(),
            ));
        };
        match sender.try_send(command) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                tracing::warn!("Request log queue full; dropping command");
                Err(LoggerError::Enqueue("request log queue full".to_owned()))
            }
            Err(TrySendError::Disconnected(_)) => Err(LoggerError::Enqueue(
                "request log writer stopped".to_owned(),
            )),
        }
    }

    /// Log a request entry.
    ///
    /// The entry is persisted asynchronously by the writer thread; this
    /// call only fails when the bounded queue is full or the writer is
    /// gone, so callers can warn without stalling the response path.
    pub fn log(&self, entry: LogEntry) -> Result<()> {
        self.log_with_reasoning_relay(entry, None)
    }

    pub fn log_with_reasoning_relay(&self, entry: LogEntry, frames: Option<u64>) -> Result<()> {
        self.send_command(LoggerCommand::Write(entry, frames))
    }

    /// Create database schema with indexes
    fn create_schema(conn: &Connection) -> Result<()> {
        conn.execute(
            "CREATE TABLE IF NOT EXISTS requests (
                id INTEGER PRIMARY KEY,
                trace_id TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                model TEXT NOT NULL,
                provider TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                cost REAL NOT NULL,
                request_body TEXT,
                response_body TEXT,
                requested_model TEXT,
                responded_model TEXT,
                compression_metadata TEXT,
                compression_level TEXT,
            memories_injected INTEGER NOT NULL DEFAULT 0,
            memories_stored INTEGER NOT NULL DEFAULT 0,
            injection_tokens INTEGER NOT NULL DEFAULT 0,
            detected_project TEXT,
            cache_read_tokens INTEGER,
            cache_creation_tokens INTEGER,
            cache_savings_cents INTEGER,
            prefix_hash TEXT,
            reasoning_tokens INTEGER,
            reasoning_compat_actions TEXT,
            error_class TEXT,
            reasoning_relayed_frames INTEGER,
        context_reduction TEXT,
        client_protocol TEXT,
        claude_session_id TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    key_id TEXT,
 prompt_id TEXT,
 prompt_version INTEGER,
 prompt_label TEXT,
 output_cap_metadata TEXT,
 client_tool TEXT,
 guardrail_summary TEXT
 )",
            [],
        )?;

        Self::ensure_column(conn, "compression_metadata", "TEXT")?;
        Self::ensure_column(conn, "compression_level", "TEXT")?;
        Self::ensure_column(conn, "memories_injected", "INTEGER NOT NULL DEFAULT 0")?;
        Self::ensure_column(conn, "memories_stored", "INTEGER NOT NULL DEFAULT 0")?;
        Self::ensure_column(conn, "injection_tokens", "INTEGER NOT NULL DEFAULT 0")?;
        Self::ensure_column(conn, "detected_project", "TEXT")?;
        Self::ensure_column(conn, "cache_read_tokens", "INTEGER")?;
        Self::ensure_column(conn, "cache_creation_tokens", "INTEGER")?;
        Self::ensure_column(conn, "cache_savings_cents", "INTEGER")?;
        Self::ensure_column(conn, "prefix_hash", "TEXT")?;
        Self::ensure_column(conn, "reasoning_tokens", "INTEGER")?;
        Self::ensure_column(conn, "reasoning_compat_actions", "TEXT")?;
        Self::ensure_column(conn, "error_class", "TEXT")?;
        Self::ensure_column(conn, "reasoning_relayed_frames", "INTEGER")?;
        Self::ensure_column(conn, "context_reduction", "TEXT")?;
        Self::ensure_column(conn, "client_protocol", "TEXT")?;
        Self::ensure_column(conn, "claude_session_id", "TEXT")?;
        Self::ensure_column(conn, "input_tokens", "INTEGER")?;
        Self::ensure_column(conn, "output_tokens", "INTEGER")?;
        Self::ensure_column(conn, "key_id", "TEXT")?;
        Self::ensure_column(conn, "prompt_id", "TEXT")?;
        Self::ensure_column(conn, "prompt_version", "INTEGER")?;
        Self::ensure_column(conn, "prompt_label", "TEXT")?;
 Self::ensure_column(conn, "output_cap_metadata", "TEXT")?;
 Self::ensure_column(conn, "client_tool", "TEXT")?;
 Self::ensure_column(conn, "guardrail_summary", "TEXT")?;

        // Create indexes for common query patterns
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_timestamp ON requests(timestamp)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_model ON requests(model)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_provider ON requests(provider)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_status_code ON requests(status_code)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_trace_id ON requests(trace_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_compression_level ON requests(compression_level)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_timestamp_provider ON requests(timestamp, provider)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_timestamp_model ON requests(timestamp, model)",
            [],
        )?;

        // Key-attribution-first time range: covers the virtual-key-scoped
        // trailing-spend aggregate (spec: spend-pace-forecasting, design D6).
        // EXPLAIN (Task 4): without it the VK sum runs as a plain
        // idx_requests_timestamp range scan filtering key_id per row; with it
        // the seek is constrained by both key_id=? AND the timestamp range.
        // Guarded (IF NOT EXISTS) and additive: re-opening an existing
        // database is a no-op, and per-row cost is confined to writes on a
        // nullable column that is NULL for unauthenticated traffic.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_key_id_timestamp ON requests(key_id, timestamp)",
            [],
        )?;

        Ok(())
    }

    fn ensure_column(conn: &Connection, column_name: &str, column_type: &str) -> Result<()> {
        let mut stmt = conn.prepare("PRAGMA table_info(requests)")?;
        let columns = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        if columns.iter().any(|column| column == column_name) {
            return Ok(());
        }

        // Concurrent openers of the same database may both observe the
        // column missing and both attempt the ALTER; losing that race
        // ("duplicate column name") means the column exists, which is
        // exactly what this function guarantees.
        if let Err(error) = conn.execute(
            &format!("ALTER TABLE requests ADD COLUMN {column_name} {column_type}"),
            [],
        ) {
            let lost_race = matches!(
                &error,
                rusqlite::Error::SqliteFailure(_, Some(message))
                    if message.contains("duplicate column name")
            );
            if !lost_race {
                return Err(error.into());
            }
        }

        Ok(())
    }

    /// Query log entries with optional filtering.
    ///
    /// Blocks on a round-trip to the writer thread; the FIFO command
    /// channel guarantees every entry logged before this call is visible
    /// to the query.
    pub fn query(&self, filter: LogFilter) -> Result<Vec<LogEntry>> {
        let (responder, response) = mpsc::channel();
        self.send_command(LoggerCommand::Query {
            filter: Box::new(filter),
            responder,
        })?;
        response.recv().map_err(|_| {
            LoggerError::Enqueue("request log writer stopped during query".to_owned())
        })?
    }

    /// Per-second request counts for entries with `timestamp >= start_epoch`.
    ///
    /// Aggregates in SQL on the writer thread (same FIFO round-trip as
    /// [`RequestLogger::query`]), so callers count rows without ever
    /// materializing request/response bodies. The dashboard rate-history
    /// endpoint uses this instead of a full-body `LogFilter` query.
    pub fn count_by_second(&self, start_epoch: i64) -> Result<Vec<(i64, u64)>> {
        let (responder, response) = mpsc::channel();
        self.send_command(LoggerCommand::CountBySecond {
            start_epoch,
            responder,
        })?;
        response.recv().map_err(|_| {
            LoggerError::Enqueue("request log writer stopped during count_by_second".to_owned())
        })?
    }

    /// Clean up old log entries based on retention policy
    pub fn cleanup_old_logs(&self) -> Result<usize> {
        let (responder, response) = mpsc::channel();
        self.send_command(LoggerCommand::Cleanup { responder })?;
        response.recv().map_err(|_| {
            LoggerError::Enqueue("request log writer stopped during cleanup".to_owned())
        })?
    }

    /// Usage evidence for one `(provider, model)` pair over a lookback
    /// window (model-deprecation-alerts, Reqs 3.1/3.2): the request
    /// count since `since` plus the most recent request timestamp.
    /// Returns `None` on any query error — a failed lookup suppresses
    /// emission rather than alerting on zero evidence, and never
    /// blocks the caller (the deprecation orchestrator runs this on
    /// the blocking pool).
    ///
/// Reader-side query on a fresh connection against
/// [`RequestLogger::database_path`] (the `cost_reporting::query`
/// discipline: the writer thread owns the only write connection;
/// WAL mode permits concurrent readers). READ_ONLY flags so a
/// bad path can never create a stray database — a missing file
/// fails the open and surfaces as `None`. No new tables or
/// indexes — plain scan over the existing `timestamp`-filtered
/// rows.
pub fn usage_since(
&self,
provider: &str,
model: &str,
since: DateTime<Utc>,
) -> Option<(u64, Option<DateTime<Utc>>)> {
let conn = Connection::open_with_flags(
&self.database_path,
rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
)
.ok()?;
        let (count, last) = conn
            .query_row(
                "SELECT COUNT(*), MAX(timestamp) FROM requests
                WHERE provider = ?1 AND model = ?2 AND timestamp >= ?3",
                params![provider, model, since.timestamp()],
                |row| {
                    Ok((
                        row.get::<_, i64>(0).unwrap_or(0),
                        row.get::<_, Option<i64>>(1).ok().flatten(),
                    ))
                },
            )
            .ok()?;
        let count = u64::try_from(count).unwrap_or(0);
        let last_used = last.and_then(|secs| DateTime::from_timestamp(secs, 0));
        Some((count, last_used))
    }

    /// Flush pending writes and checkpoint the WAL (Req 18.3).
    /// Called during graceful shutdown to ensure all data is persisted.
    pub fn flush(&self) {
        let (responder, response) = mpsc::channel();
        if self
            .send_command(LoggerCommand::Checkpoint { responder })
            .is_ok()
        {
            let _ = response.recv();
            tracing::info!("RequestLogger flushed and WAL checkpointed");
        }
    }
}

impl Drop for RequestLogger {
    fn drop(&mut self) {
        // Close the command channel first so the writer drains every
        // queued entry, then join it so pending writes are durable before
        // the logger goes away (callers may re-open the same database).
        self.sender = None;
        let writer = self
            .writer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(writer) = writer {
            let _ = writer.join();
        }
    }
}

/// Applies the logging config's redaction, exclusion, and size-limit rules
/// to request/response bodies. Owned by the writer thread so regex and
/// JSON processing never runs on request handlers.
struct BodySanitizer {
    config: LoggingConfig,
}

impl BodySanitizer {
    fn new(config: LoggingConfig) -> Self {
        Self { config }
    }

    /// Process body for logging: apply size limits, field exclusion, and API key redaction
    fn process_body(&self, body: &str) -> String {
        // First, redact API keys
        let redacted = self.redact_api_keys(body);

        // Then, exclude fields if configured
        let excluded = self.exclude_fields(&redacted);

        // Finally, apply size limit
        self.apply_size_limit(&excluded)
    }

    /// Redact credential spans (sk- keys, AWS keys, Bearer tokens,
    /// Authorization/api_key values) via the security redaction layer.
    fn redact_api_keys(&self, text: &str) -> String {
        redact_secrets(text)
    }

    /// Exclude configured fields from JSON body
    fn exclude_fields(&self, body: &str) -> String {
        if self.config.excluded_fields.is_empty() {
            return body.to_string();
        }

        // Try to parse as JSON
        if let Ok(mut json) = serde_json::from_str::<serde_json::Value>(body) {
            // Recursively redact excluded fields
            self.redact_json_fields(&mut json);
            serde_json::to_string(&json).unwrap_or_else(|_| body.to_string())
        } else {
            body.to_string()
        }
    }

    /// Recursively redact excluded fields in JSON
    fn redact_json_fields(&self, value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                for (key, val) in map.iter_mut() {
                    // Check if this field should be excluded
                    if self
                        .config
                        .excluded_fields
                        .iter()
                        .any(|f| f.eq_ignore_ascii_case(key))
                    {
                        *val = serde_json::Value::String("[REDACTED]".to_string());
                    } else {
                        // Recursively process nested objects/arrays
                        self.redact_json_fields(val);
                    }
                }
            }
            serde_json::Value::Array(arr) => {
                for item in arr.iter_mut() {
                    self.redact_json_fields(item);
                }
            }
            _ => {}
        }
    }

    /// Apply size limit to body, truncating if necessary
    fn apply_size_limit(&self, body: &str) -> String {
        if body.len() <= self.config.max_body_size_bytes {
            body.to_string()
        } else {
            let truncated = &body[..self.config.max_body_size_bytes];
            format!(
                "{}... [TRUNCATED: body exceeds {} bytes]",
                truncated, self.config.max_body_size_bytes
            )
        }
    }
}

/// Writer thread body: owns the only SQLite connection and processes
/// commands in FIFO order, batching consecutive writes into a single
/// transaction.
fn writer_loop(mut conn: Connection, config: LoggingConfig, receiver: Receiver<LoggerCommand>) {
    let sanitizer = BodySanitizer::new(config.clone());

    while let Ok(command) = receiver.recv() {
        match command {
            LoggerCommand::Write(entry, frames) => {
                let mut batch = Vec::with_capacity(MAX_WRITE_BATCH);
                batch.push((entry, frames));
                loop {
                    match receiver.try_recv() {
                        Ok(LoggerCommand::Write(entry, frames)) => {
                            batch.push((entry, frames));
                            if batch.len() >= MAX_WRITE_BATCH {
                                break;
                            }
                        }
                        Ok(other) => {
                            write_batch(&mut conn, &sanitizer, &config, &batch);
                            handle_command(&mut conn, &sanitizer, &config, other);
                            batch.clear();
                            break;
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            write_batch(&mut conn, &sanitizer, &config, &batch);
                            return;
                        }
                    }
                }
                write_batch(&mut conn, &sanitizer, &config, &batch);
            }
            other => handle_command(&mut conn, &sanitizer, &config, other),
        }
    }
}

fn handle_command(
    conn: &mut Connection,
    sanitizer: &BodySanitizer,
    config: &LoggingConfig,
    command: LoggerCommand,
) {
    match command {
        LoggerCommand::Write(entry, frames) => {
            write_batch(conn, sanitizer, config, &[(entry, frames)])
        }
        LoggerCommand::Query { filter, responder } => {
            let _ = responder.send(run_query(conn, &filter));
        }
        LoggerCommand::CountBySecond {
            start_epoch,
            responder,
        } => {
            let _ = responder.send(run_count_by_second(conn, start_epoch));
        }
        LoggerCommand::Cleanup { responder } => {
            let _ = responder.send(run_cleanup(conn, config));
        }
        LoggerCommand::Checkpoint { responder } => {
            // Checkpoint WAL to ensure all data is written to the main database file
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            let _ = responder.send(());
        }
    }
}

/// Commit a batch of entries in a single transaction. On failure the
/// entries are retried individually so one malformed entry does not
/// discard the rest of the batch.
fn write_batch(
    conn: &mut Connection,
    sanitizer: &BodySanitizer,
    config: &LoggingConfig,
    entries: &[(LogEntry, Option<u64>)],
) {
    if entries.is_empty() {
        return;
    }

    let batch = (|| -> Result<()> {
        let tx = conn.transaction()?;
        for (entry, frames) in entries {
            insert_entry(&tx, sanitizer, config, entry, *frames)?;
        }
        tx.commit()?;
        Ok(())
    })();

    if let Err(error) = batch {
        tracing::error!(%error, count = entries.len(), "Failed to commit request log batch");
        for (entry, frames) in entries {
            if let Err(error) = insert_entry(conn, sanitizer, config, entry, *frames) {
                tracing::error!(%error, trace_id = %entry.trace_id, "Failed to write request log entry");
            }
        }
    }
}

/// Persist a single entry. Runs on the writer thread only.
fn insert_entry(
    conn: &Connection,
    sanitizer: &BodySanitizer,
    config: &LoggingConfig,
    entry: &LogEntry,
    reasoning_relayed_frames: Option<u64>,
) -> Result<()> {
    // Process request body if logging is enabled
    let request_body = if config.request_body_logging {
        entry
            .request_body
            .as_deref()
            .map(|body| sanitizer.process_body(body))
    } else {
        None
    };

    // Process response body if logging is enabled
    let response_body = if config.response_body_logging {
        entry
            .response_body
            .as_deref()
            .map(|body| sanitizer.process_body(body))
    } else {
        None
    };

    let compression = entry
        .compression
        .as_ref()
        .map(CompressionLogMetadata::sanitized);
    let compression_level = compression
        .as_ref()
        .map(|metadata| metadata.compression_level.clone());
    let compression_metadata = compression
        .as_ref()
        .map(serde_json::to_string)
        .transpose()?;
    let context_reduction = entry
        .context_reduction
        .as_ref()
        .map(serde_json::to_string)
        .transpose()?;

    conn.execute(
"INSERT INTO requests (
            trace_id, timestamp, method, path, model, provider,
            status_code, duration_ms, cost, request_body, response_body,
requested_model, responded_model, compression_metadata, compression_level,
memories_injected, memories_stored, injection_tokens, detected_project,
cache_read_tokens, cache_creation_tokens, cache_savings_cents, prefix_hash,
reasoning_tokens, reasoning_compat_actions, error_class, reasoning_relayed_frames,
context_reduction, client_protocol, claude_session_id,
            input_tokens, output_tokens, key_id,
 prompt_id, prompt_version, prompt_label, output_cap_metadata, client_tool,
 guardrail_summary
 ) VALUES (
 ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
 ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28,
 ?29, ?30, ?31, ?32, ?33,
 ?34, ?35, ?36, ?37, ?38, ?39
 )",
        params![
            entry.trace_id,
            entry.timestamp.timestamp(),
            entry.method,
            entry.path,
            entry.model,
            entry.provider,
            entry.status_code,
            i64::try_from(entry.duration_ms).unwrap_or(i64::MAX),
            entry.cost,
            request_body,
            response_body,
            entry.requested_model,
            entry.responded_model,
            compression_metadata,
            compression_level,
            entry.memories_injected,
            entry.memories_stored,
            entry.injection_tokens,
            entry.detected_project,
            entry.cache_read_tokens,
            entry.cache_creation_tokens,
            entry.cache_savings_cents,
            entry.prefix_hash,
            entry.reasoning_tokens.map(i64::from),
            entry.reasoning_compat_actions,
            entry.error_class,
            reasoning_relayed_frames.map(|frames| i64::try_from(frames).unwrap_or(i64::MAX)),
            context_reduction,
            entry.client_protocol,
            entry.claude_session_id,
entry.input_tokens,
        entry.output_tokens,
        entry.virtual_key_id,
            entry.prompt_id,
            entry.prompt_version,
            entry.prompt_label,
 entry.output_cap_metadata.as_ref().map(|v| serde_json::to_string(v).unwrap_or_default()),
 entry.client_tool.clone(),
 entry.guardrail_summary.clone(),
 ],
    )?;

    Ok(())
}

/// Query log entries with optional filtering. Runs on the writer thread.
fn run_query(conn: &Connection, filter: &LogFilter) -> Result<Vec<LogEntry>> {
    let mut query = String::from("SELECT trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost, request_body, response_body, requested_model, responded_model, compression_metadata, memories_injected, memories_stored, injection_tokens, detected_project, cache_read_tokens, cache_creation_tokens, cache_savings_cents, prefix_hash, reasoning_tokens, reasoning_compat_actions, error_class, context_reduction, client_protocol, claude_session_id, input_tokens, output_tokens, key_id, prompt_id, prompt_version, prompt_label, output_cap_metadata, client_tool, guardrail_summary FROM requests WHERE 1=1");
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

    query.push_str(" ORDER BY timestamp DESC");

    if let Some(limit) = filter.limit {
        query.push_str(" LIMIT ?");
        params.push(Box::new(limit as i64));
    }

    let param_refs: Vec<&dyn rusqlite::ToSql> = params.iter().map(|p| p.as_ref()).collect();

    let mut stmt = conn.prepare(&query)?;
    let entries = stmt
        .query_map(param_refs.as_slice(), |row| {
            let compression_json: Option<String> = row.get(13)?;
            let compression = compression_json
                .as_deref()
                .and_then(compression_log_metadata_from_json);
            let context_reduction_json: Option<String> = row.get(25)?;
            let context_reduction = context_reduction_json
                .as_deref()
                .and_then(context_reduction_log_from_json);
            Ok(LogEntry {
                trace_id: row.get(0)?,
                timestamp: DateTime::from_timestamp(row.get(1)?, 0).unwrap(),
                method: row.get(2)?,
                path: row.get(3)?,
                model: row.get(4)?,
                provider: row.get(5)?,
                status_code: row.get(6)?,
                duration_ms: u64::try_from(row.get::<_, i64>(7)?).unwrap_or(0),
                cost: row.get(8)?,
                request_body: row.get(9)?,
                response_body: row.get(10)?,
                requested_model: row.get(11)?,
                responded_model: row.get(12)?,
                compression,
                memories_injected: row.get(14)?,
                memories_stored: row.get(15)?,
                injection_tokens: row.get(16)?,
                detected_project: row.get(17)?,
                cache_read_tokens: row.get(18)?,
                cache_creation_tokens: row.get(19)?,
                cache_savings_cents: row.get(20)?,
                prefix_hash: row.get(21)?,
                reasoning_tokens: row
                    .get::<_, Option<i64>>(22)?
                    .and_then(|tokens| u32::try_from(tokens).ok()),
                reasoning_compat_actions: row.get(23)?,
                error_class: row.get(24)?,
                context_reduction,
        client_protocol: row.get(26)?,
        claude_session_id: row.get(27)?,
            input_tokens: row.get(28)?,
            output_tokens: row.get(29)?,
            virtual_key_id: row.get(30)?,
            prompt_id: row.get(31)?,
            prompt_version: row.get(32)?,
            prompt_label: row.get(33)?,
 output_cap_metadata: row.get::<_, Option<String>>(34)?
 .and_then(|s| serde_json::from_str(&s).ok()),
 client_tool: row.get(35)?,
 guardrail_summary: row.get(36)?,
 })
    })?
    .collect::<std::result::Result<Vec<_>, _>>()?;

    Ok(entries)
}

/// Per-second `COUNT(*)` aggregation for entries newer than `start_epoch`.
/// Runs on the writer thread and never touches body columns.
fn run_count_by_second(conn: &Connection, start_epoch: i64) -> Result<Vec<(i64, u64)>> {
    let mut stmt =
        conn.prepare("SELECT timestamp, COUNT(*) FROM requests WHERE timestamp >= ?1 GROUP BY timestamp ORDER BY timestamp")?;
    let rows = stmt
        .query_map(params![start_epoch], |row| {
            Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    // Sparse non-zero buckets; widening to u64 is lossless for real counts.
    Ok(rows
        .into_iter()
        .map(|(second, count)| (second, u64::try_from(count).unwrap_or(u64::MAX)))
        .collect())
}

/// Clean up old log entries based on retention policy. Runs on the writer
/// thread.
fn run_cleanup(conn: &Connection, config: &LoggingConfig) -> Result<usize> {
    if config.retention_days == 0 {
        // Retention disabled
        return Ok(0);
    }

    let cutoff_timestamp = Utc::now().timestamp() - (config.retention_days as i64 * 24 * 60 * 60);

    let deleted = conn.execute(
        "DELETE FROM requests WHERE timestamp < ?1",
        params![cutoff_timestamp],
    )?;

    Ok(deleted)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn create_test_logger() -> (RequestLogger, NamedTempFile) {
        let temp_file = NamedTempFile::new().unwrap();
        let config = LoggingConfig {
            level: "info".to_string(),
            database_path: temp_file.path().to_str().unwrap().to_string(),
            request_body_logging: true,
            response_body_logging: true,
            max_body_size_bytes: 1000,
            excluded_fields: vec!["api_key".to_string(), "password".to_string()],
            retention_days: 30,
            cleanup_schedule_hours: 24,
        };

        let logger = RequestLogger::new(config).unwrap();
        (logger, temp_file)
    }

    fn test_sanitizer() -> BodySanitizer {
        BodySanitizer::new(LoggingConfig {
            level: "info".to_string(),
            database_path: String::new(),
            request_body_logging: true,
            response_body_logging: true,
            max_body_size_bytes: 1000,
            excluded_fields: vec!["api_key".to_string(), "password".to_string()],
            retention_days: 30,
            cleanup_schedule_hours: 24,
        })
    }

    fn sample_entry(trace_id: &str, compression: Option<CompressionLogMetadata>) -> LogEntry {
        LogEntry {
            trace_id: trace_id.to_owned(),
            timestamp: Utc::now(),
            method: "POST".to_owned(),
            path: "/v1/chat/completions".to_owned(),
            model: "gpt-4".to_owned(),
            provider: "openai".to_owned(),
            status_code: 200,
            duration_ms: 1500,
            cost: 0.05,
            request_body: None,
            response_body: None,
            requested_model: None,
            responded_model: None,
            compression,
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
        }
    }

    fn sample_compression(level: CompressionLevel) -> CompressionLogMetadata {
        CompressionLogMetadata {
            compression_level: compression_level_label(level).to_owned(),
            original_tokens: 1_000,
            compressed_tokens: 600,
            savings_percent: 40.0,
            engines_applied: vec!["semantic_dedup".to_owned(), "tool_schema".to_owned()],
            duration_ms: 42,
            auto_triggered: true,
            cache_downgrade_applied: false,
            tool_definitions_tokens_saved: 120,
            caveman_applied: true,
            timed_out: false,
            error: false,
        }
    }

    /// Per-attempt failure logging: a request that succeeds after one failed
    /// upstream attempt must write BOTH a final-outcome row (200) and a
    /// distinct attempt-failure row (504), sharing one `trace_id`. The attempt
    /// row is distinguished by its `path` marker and is independently
    /// queryable by `model` + `status_code`, which is what powers
    /// `GET /logs?model=glm-5.3:dev&status_code=504`.
    #[test]
    fn attempt_failure_row_is_queryable_and_distinct_from_outcome_row() {
        let (logger, _temp) = create_test_logger();
        let trace_id = "trace-attempt-504";

        // Final-outcome row: the request ultimately succeeded (HTTP 200).
        let mut outcome = sample_entry(trace_id, None);
        outcome.path = "/v1/chat/completions".to_owned();
        outcome.model = "glm-5.3:dev".to_owned();
        outcome.provider = "electronhub".to_owned();
        outcome.status_code = 200;
        logger.log(outcome).unwrap();

        // Attempt-failure row: the first attempt to glm-5.3:dev returned 504
        // but was masked by the successful retry/fallback.
        let mut attempt = sample_entry(trace_id, None);
        attempt.path = "/v1/chat/completions#attempt".to_owned();
        attempt.model = "glm-5.3:dev".to_owned();
        attempt.provider = "electronhub".to_owned();
        attempt.status_code = 504;
        attempt.duration_ms = 0;
        attempt.cost = 0.0;
        attempt.response_body = Some("504 Gateway Timeout".to_owned());
        logger.log(attempt).unwrap();

        // The 504 filter surfaces exactly the attempt row.
        let failures = logger
            .query(LogFilter {
                model: Some("glm-5.3:dev".to_owned()),
                status_code: Some(504),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].path, "/v1/chat/completions#attempt");
        assert_eq!(failures[0].trace_id, trace_id);
        assert_eq!(failures[0].provider, "electronhub");
        assert_eq!(
            failures[0].response_body.as_deref(),
            Some("504 Gateway Timeout")
        );

        // The 200 filter surfaces exactly the final-outcome row, unchanged.
        let outcomes = logger
            .query(LogFilter {
                model: Some("glm-5.3:dev".to_owned()),
                status_code: Some(200),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(outcomes.len(), 1);
        assert_eq!(outcomes[0].path, "/v1/chat/completions");
        assert_eq!(outcomes[0].trace_id, trace_id);

        // Both rows correlate under the shared trace_id.
        let correlated = logger
            .query(LogFilter {
                trace_id: Some(trace_id.to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(correlated.len(), 2);
        assert!(correlated
            .iter()
            .any(|row| row.path == "/v1/chat/completions#attempt" && row.status_code == 504));
        assert!(correlated
            .iter()
            .any(|row| row.path == "/v1/chat/completions" && row.status_code == 200));
    }

    #[test]
    fn migrates_old_schema_and_preserves_old_rows() {
        let temp_file = NamedTempFile::new().unwrap();
        let conn = Connection::open(temp_file.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE requests (
                id INTEGER PRIMARY KEY,
                trace_id TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                model TEXT NOT NULL,
                provider TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                cost REAL NOT NULL,
                request_body TEXT,
                response_body TEXT,
                requested_model TEXT,
                responded_model TEXT
            );
            INSERT INTO requests (
                trace_id, timestamp, method, path, model, provider, status_code,
                duration_ms, cost, request_body, response_body, requested_model, responded_model
            ) VALUES (
                'legacy', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
                'openai', 200, 10, 0.0, NULL, NULL, NULL, NULL
            );",
        )
        .unwrap();
        drop(conn);

        let config = LoggingConfig {
            database_path: temp_file.path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        let logger = RequestLogger::new(config.clone()).unwrap();
        let legacy = logger
            .query(LogFilter {
                trace_id: Some("legacy".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(legacy.len(), 1);
        assert!(legacy[0].compression.is_none());
        drop(logger);

        RequestLogger::new(config).unwrap();
        let conn = Connection::open(temp_file.path()).unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(requests)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.contains(&"compression_metadata".to_owned()));
        assert!(columns.contains(&"compression_level".to_owned()));
        assert!(columns.contains(&"context_reduction".to_owned()));
    }

#[test]
fn fresh_schema_has_cache_columns() {
    let (_logger, temp) = create_test_logger();
    let conn = Connection::open(temp.path()).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert!(columns.contains(&"cache_read_tokens".to_owned()));
    assert!(columns.contains(&"cache_creation_tokens".to_owned()));
    assert!(columns.contains(&"cache_savings_cents".to_owned()));
    assert!(columns.contains(&"prefix_hash".to_owned()));
}

/// Cost-reporting usage enrichment: fresh schemas carry the
/// input/output token columns and the `key_id` attribution column; a
/// seeded entry round-trips its values, an entry without usage keeps
/// NULL defaults across a reopen, and the API payload omits the keys
/// entirely (unknown, not zero).
#[test]
fn usage_and_key_columns_round_trip_and_default_null() {
    let (logger, temp) = create_test_logger();

    let mut enriched = sample_entry("usage-keyed", None);
    enriched.input_tokens = Some(1_200);
    enriched.output_tokens = Some(340);
    enriched.virtual_key_id = Some("vk-team-42".to_owned());
    logger.log(enriched).unwrap();

    let plain = sample_entry("usage-unknown", None);
    logger.log(plain).unwrap();
    logger.flush();
    drop(logger);

    // NULL defaults survive a reopen (fresh connection, same file).
    let logger = RequestLogger::new(LoggingConfig {
        database_path: temp.path().to_string_lossy().into_owned(),
        ..Default::default()
    })
    .unwrap();
    let keyed = logger
        .query(LogFilter {
            trace_id: Some("usage-keyed".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(keyed.len(), 1);
    assert_eq!(keyed[0].input_tokens, Some(1_200));
    assert_eq!(keyed[0].output_tokens, Some(340));
    assert_eq!(keyed[0].virtual_key_id.as_deref(), Some("vk-team-42"));

    let unknown = logger
        .query(LogFilter {
            trace_id: Some("usage-unknown".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(unknown.len(), 1);
    assert!(unknown[0].input_tokens.is_none());
    assert!(unknown[0].output_tokens.is_none());
    assert!(unknown[0].virtual_key_id.is_none());

    let json = serde_json::to_value(&unknown[0]).unwrap();
    assert!(json.get("input_tokens").is_none());
    assert!(json.get("output_tokens").is_none());
    assert!(json.get("virtual_key_id").is_none());

    let conn = Connection::open(temp.path()).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
assert!(columns.contains(&"input_tokens".to_owned()));
assert!(columns.contains(&"output_tokens".to_owned()));
assert!(columns.contains(&"key_id".to_owned()));
}

/// Coding-tool attribution persistence (per-seat-coding-tool-spend-views
/// spec, Req 1.1/1.2): a seeded canonical token round-trips through the
/// requests table. Handlers persist the canonical token including
/// `unattributed` when no signature matches; read paths additionally
/// normalize NULL (legacy rows) to `unattributed`. The API payload omits
/// the field when unset.
#[test]
fn client_tool_round_trips_and_defaults_null() {
let (logger, temp) = create_test_logger();

let mut attributed = sample_entry("tool-attributed", None);
attributed.client_tool = Some("claude-code".to_owned());
logger.log(attributed).unwrap();

let plain = sample_entry("tool-unknown", None);
logger.log(plain).unwrap();
logger.flush();
drop(logger);

let logger = RequestLogger::new(LoggingConfig {
database_path: temp.path().to_string_lossy().into_owned(),
..Default::default()
})
.unwrap();
let attributed = logger
.query(LogFilter {
trace_id: Some("tool-attributed".to_owned()),
..Default::default()
})
.unwrap();
assert_eq!(attributed.len(), 1);
assert_eq!(attributed[0].client_tool.as_deref(), Some("claude-code"));

let unknown = logger
.query(LogFilter {
trace_id: Some("tool-unknown".to_owned()),
..Default::default()
})
.unwrap();
assert_eq!(unknown.len(), 1);
assert!(unknown[0].client_tool.is_none());

    let json = serde_json::to_value(&unknown[0]).unwrap();
    assert!(json.get("client_tool").is_none());
}

/// Coding-tool log filter (per-seat-coding-tool-spend-views spec,
/// Req 5.1): exact canonical-token match; `unattributed` matches NULL
/// (legacy) rows via the normalized comparison, and a token filter
/// never matches NULL rows.
#[test]
fn client_tool_filter_matches_token_and_unattributed() {
    let (logger, _temp) = create_test_logger();

    let mut attributed = sample_entry("tool-filter-attributed", None);
    attributed.client_tool = Some("claude-code".to_owned());
    logger.log(attributed).unwrap();
    logger.log(sample_entry("tool-filter-legacy", None)).unwrap();
    logger.flush();

    let claude_rows = logger
        .query(LogFilter {
            client_tool: Some("claude-code".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(claude_rows.len(), 1);
    assert_eq!(claude_rows[0].trace_id, "tool-filter-attributed");

    let unattributed_rows = logger
        .query(LogFilter {
            client_tool: Some("unattributed".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(unattributed_rows.len(), 1);
    assert_eq!(unattributed_rows[0].trace_id, "tool-filter-legacy");

    let codex_rows = logger
        .query(LogFilter {
            client_tool: Some("codex".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert!(codex_rows.is_empty());
}

/// Cost-reporting usage enrichment: a pre-enrichment database gains the
/// three columns via `ensure_column` on open, and rows written before
/// the migration survive with NULL usage/key attribution.
#[test]
fn migrates_pre_usage_schema_and_preserves_rows() {
    let temp_file = NamedTempFile::new().unwrap();
    let conn = Connection::open(temp_file.path()).unwrap();
    conn.execute_batch(
        "CREATE TABLE requests (
        id INTEGER PRIMARY KEY,
        trace_id TEXT NOT NULL,
        timestamp INTEGER NOT NULL,
        method TEXT NOT NULL,
        path TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        duration_ms INTEGER NOT NULL,
        cost REAL NOT NULL,
        request_body TEXT,
        response_body TEXT,
        requested_model TEXT,
        responded_model TEXT,
        compression_metadata TEXT,
        compression_level TEXT,
        memories_injected INTEGER NOT NULL DEFAULT 0,
        memories_stored INTEGER NOT NULL DEFAULT 0,
        injection_tokens INTEGER NOT NULL DEFAULT 0,
        detected_project TEXT,
        cache_read_tokens INTEGER,
        cache_creation_tokens INTEGER,
        cache_savings_cents INTEGER,
        prefix_hash TEXT,
        reasoning_tokens INTEGER,
        reasoning_compat_actions TEXT,
        error_class TEXT,
        reasoning_relayed_frames INTEGER,
        context_reduction TEXT,
        client_protocol TEXT,
        claude_session_id TEXT
        );
        INSERT INTO requests (
        trace_id, timestamp, method, path, model, provider, status_code,
        duration_ms, cost, request_body, response_body, requested_model, responded_model
        ) VALUES (
        'pre-usage', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
        'openai', 200, 10, 0.0, NULL, NULL, NULL, NULL
        );",
    )
    .unwrap();
    drop(conn);

    let config = LoggingConfig {
        database_path: temp_file.path().to_string_lossy().into_owned(),
        ..Default::default()
    };
    let logger = RequestLogger::new(config).unwrap();
    let legacy = logger
        .query(LogFilter {
            trace_id: Some("pre-usage".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(legacy.len(), 1);
    assert!(legacy[0].input_tokens.is_none());
    assert!(legacy[0].output_tokens.is_none());
    assert!(legacy[0].virtual_key_id.is_none());
    drop(logger);

    let conn = Connection::open(temp_file.path()).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert!(columns.contains(&"input_tokens".to_owned()));
    assert!(columns.contains(&"output_tokens".to_owned()));
    assert!(columns.contains(&"key_id".to_owned()));
    let (input, output, key): (Option<i64>, Option<i64>, Option<String>) = conn
        .query_row(
            "SELECT input_tokens, output_tokens, key_id FROM requests WHERE trace_id = 'pre-usage'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert!(input.is_none());
    assert!(output.is_none());
    assert!(key.is_none());
}

/// Prompt-library attribution columns (prompt-library-versioning spec,
/// Req 4.4): a fresh schema carries `prompt_id`/`prompt_version`/
/// `prompt_label`; a prompt-resolved row round-trips all three, an
/// ordinary row keeps NULLs across a reopen, and the API payload omits
/// the keys entirely for prompt-free requests.
#[test]
fn prompt_columns_round_trip_and_default_null() {
    let (logger, temp) = create_test_logger();

    let mut resolved = sample_entry("prompt-resolved", None);
    resolved.prompt_id = Some("welcome-email".to_owned());
    resolved.prompt_version = Some(3);
    resolved.prompt_label = Some("Welcome email v3".to_owned());
    logger.log(resolved).unwrap();

    let plain = sample_entry("prompt-free", None);
    logger.log(plain).unwrap();
    logger.flush();
    drop(logger);

    // NULL defaults survive a reopen (fresh connection, same file).
    let logger = RequestLogger::new(LoggingConfig {
        database_path: temp.path().to_string_lossy().into_owned(),
        ..Default::default()
    })
    .unwrap();
    let attributed = logger
        .query(LogFilter {
            trace_id: Some("prompt-resolved".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(attributed.len(), 1);
    assert_eq!(attributed[0].prompt_id.as_deref(), Some("welcome-email"));
    assert_eq!(attributed[0].prompt_version, Some(3));
    assert_eq!(attributed[0].prompt_label.as_deref(), Some("Welcome email v3"));

    let ordinary = logger
        .query(LogFilter {
            trace_id: Some("prompt-free".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(ordinary.len(), 1);
    assert!(ordinary[0].prompt_id.is_none());
    assert!(ordinary[0].prompt_version.is_none());
    assert!(ordinary[0].prompt_label.is_none());

    let json = serde_json::to_value(&ordinary[0]).unwrap();
    assert!(json.get("prompt_id").is_none());
    assert!(json.get("prompt_version").is_none());
    assert!(json.get("prompt_label").is_none());

    let conn = Connection::open(temp.path()).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert!(columns.contains(&"prompt_id".to_owned()));
    assert!(columns.contains(&"prompt_version".to_owned()));
    assert!(columns.contains(&"prompt_label".to_owned()));
}

/// Prompt attribution migration (Req 4.4): a pre-prompt-attribution
/// database (schema already carrying the usage/key columns but none of
/// the prompt columns) gains the three columns via `ensure_column` on
/// open, and rows written before the migration survive with NULL
/// prompt attribution — no data loss.
#[test]
fn migrates_pre_prompt_schema_and_preserves_rows() {
    let temp_file = NamedTempFile::new().unwrap();
    let conn = Connection::open(temp_file.path()).unwrap();
    conn.execute_batch(
        "CREATE TABLE requests (
        id INTEGER PRIMARY KEY,
        trace_id TEXT NOT NULL,
        timestamp INTEGER NOT NULL,
        method TEXT NOT NULL,
        path TEXT NOT NULL,
        model TEXT NOT NULL,
        provider TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        duration_ms INTEGER NOT NULL,
        cost REAL NOT NULL,
        request_body TEXT,
        response_body TEXT,
        requested_model TEXT,
        responded_model TEXT,
        compression_metadata TEXT,
        compression_level TEXT,
        memories_injected INTEGER NOT NULL DEFAULT 0,
        memories_stored INTEGER NOT NULL DEFAULT 0,
        injection_tokens INTEGER NOT NULL DEFAULT 0,
        detected_project TEXT,
        cache_read_tokens INTEGER,
        cache_creation_tokens INTEGER,
        cache_savings_cents INTEGER,
        prefix_hash TEXT,
        reasoning_tokens INTEGER,
        reasoning_compat_actions TEXT,
        error_class TEXT,
        reasoning_relayed_frames INTEGER,
        context_reduction TEXT,
        client_protocol TEXT,
        claude_session_id TEXT,
        input_tokens INTEGER,
        output_tokens INTEGER,
        key_id TEXT
    );
    INSERT INTO requests (
        trace_id, timestamp, method, path, model, provider, status_code,
        duration_ms, cost, request_body, response_body, requested_model,
        responded_model, input_tokens, output_tokens, key_id
    ) VALUES (
        'pre-prompt', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
        'openai', 200, 10, 0.0, NULL, NULL, NULL, NULL, 120, 340, 'vk-legacy'
    );",
    )
    .unwrap();
    drop(conn);

    let config = LoggingConfig {
        database_path: temp_file.path().to_string_lossy().into_owned(),
        ..Default::default()
    };
    let logger = RequestLogger::new(config).unwrap();
    let legacy = logger
        .query(LogFilter {
            trace_id: Some("pre-prompt".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(legacy.len(), 1);
    // Pre-migration attribution survives; prompt fields stay NULL.
    assert_eq!(legacy[0].input_tokens, Some(120));
    assert_eq!(legacy[0].output_tokens, Some(340));
    assert_eq!(legacy[0].virtual_key_id.as_deref(), Some("vk-legacy"));
    assert!(legacy[0].prompt_id.is_none());
    assert!(legacy[0].prompt_version.is_none());
    assert!(legacy[0].prompt_label.is_none());
    drop(logger);

    let conn = Connection::open(temp_file.path()).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    assert!(columns.contains(&"prompt_id".to_owned()));
    assert!(columns.contains(&"prompt_version".to_owned()));
    assert!(columns.contains(&"prompt_label".to_owned()));
    let (prompt_id, prompt_version, prompt_label): (Option<String>, Option<i64>, Option<String>) =
        conn.query_row(
            "SELECT prompt_id, prompt_version, prompt_label FROM requests WHERE trace_id = 'pre-prompt'",
            [],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .unwrap();
    assert!(prompt_id.is_none());
    assert!(prompt_version.is_none());
    assert!(prompt_label.is_none());
}

/// The logs query filters by prompt attribution (Req 4.4): `prompt_id`
/// and `prompt_version` narrow to the attributed rows, and ordinary
/// (NULL prompt) rows never match either filter per SQL NULL semantics.
#[test]
fn logs_query_filters_by_prompt_attribution() {
    let (logger, _temp) = create_test_logger();

    let mut resolved = sample_entry("prompt-a", None);
    resolved.prompt_id = Some("code-review".to_owned());
    resolved.prompt_version = Some(2);
    resolved.prompt_label = Some("Code review".to_owned());
    logger.log(resolved).unwrap();

    let mut newer_version = sample_entry("prompt-b", None);
    newer_version.prompt_id = Some("code-review".to_owned());
    newer_version.prompt_version = Some(5);
    logger.log(newer_version).unwrap();

    let mut other_prompt = sample_entry("prompt-c", None);
    other_prompt.prompt_id = Some("summarize".to_owned());
    other_prompt.prompt_version = Some(1);
    logger.log(other_prompt).unwrap();

    logger.log(sample_entry("prompt-none", None)).unwrap();
    logger.flush();

    let by_id = logger
        .query(LogFilter {
            prompt_id: Some("code-review".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(by_id.len(), 2);
    assert!(by_id.iter().all(|row| row.prompt_id.as_deref() == Some("code-review")));

    let by_id_and_version = logger
        .query(LogFilter {
            prompt_id: Some("code-review".to_owned()),
            prompt_version: Some(5),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(by_id_and_version.len(), 1);
    assert_eq!(by_id_and_version[0].trace_id, "prompt-b");
    assert_eq!(by_id_and_version[0].prompt_version, Some(5));
    assert_eq!(by_id_and_version[0].prompt_label, None);

    // A NULL-prompt row never matches a prompt filter.
    let by_version_alone = logger
        .query(LogFilter {
            prompt_version: Some(2),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(by_version_alone.len(), 1);
    assert_eq!(by_version_alone[0].trace_id, "prompt-a");
}

    #[test]
    fn migrates_pre_cache_schema_and_preserves_rows() {
        let temp_file = NamedTempFile::new().unwrap();
        let conn = Connection::open(temp_file.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE requests (
            id INTEGER PRIMARY KEY,
            trace_id TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            method TEXT NOT NULL,
            path TEXT NOT NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            duration_ms INTEGER NOT NULL,
            cost REAL NOT NULL,
            request_body TEXT,
            response_body TEXT,
            requested_model TEXT,
            responded_model TEXT,
            compression_metadata TEXT,
            compression_level TEXT,
            memories_injected INTEGER NOT NULL DEFAULT 0,
            memories_stored INTEGER NOT NULL DEFAULT 0,
            injection_tokens INTEGER NOT NULL DEFAULT 0,
            detected_project TEXT
        );
        INSERT INTO requests (
            trace_id, timestamp, method, path, model, provider, status_code,
            duration_ms, cost, request_body, response_body, requested_model,
            responded_model, memories_injected
        ) VALUES (
            'pre-cache', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
            'openai', 200, 10, 0.0, NULL, NULL, NULL, NULL, 3
        );",
        )
        .unwrap();
        drop(conn);

        let config = LoggingConfig {
            database_path: temp_file.path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        let logger = RequestLogger::new(config).unwrap();
        let rows = logger
            .query(LogFilter {
                trace_id: Some("pre-cache".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].memories_injected, 3);
        assert!(rows[0].cache_read_tokens.is_none());
        assert!(rows[0].cache_creation_tokens.is_none());
        assert!(rows[0].cache_savings_cents.is_none());
        assert!(rows[0].prefix_hash.is_none());
        drop(logger);

        let conn = Connection::open(temp_file.path()).unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(requests)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.contains(&"cache_read_tokens".to_owned()));
        assert!(columns.contains(&"cache_creation_tokens".to_owned()));
        assert!(columns.contains(&"cache_savings_cents".to_owned()));
        assert!(columns.contains(&"prefix_hash".to_owned()));
        let preserved: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM requests WHERE trace_id = 'pre-cache'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(preserved, 1);
    }

    #[test]
    fn cache_fields_round_trip() {
        let (logger, _temp) = create_test_logger();
        let usage = CacheUsage {
            cache_read_input_tokens: 8_000,
            cache_creation_input_tokens: 1_500,
            uncached_input_tokens: 500,
        };
        let entry =
            sample_entry("cache-hit", None).with_cache(Some(&usage), Some(42), Some(0xDEAD_BEEF));
        logger.log(entry).unwrap();

        let results = logger
            .query(LogFilter {
                trace_id: Some("cache-hit".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].cache_read_tokens, Some(8_000));
        assert_eq!(results[0].cache_creation_tokens, Some(1_500));
        assert_eq!(results[0].cache_savings_cents, Some(42));
        assert_eq!(results[0].prefix_hash.as_deref(), Some("00000000deadbeef"));

        logger.log(sample_entry("cache-miss", None)).unwrap();
        let results = logger
            .query(LogFilter {
                trace_id: Some("cache-miss".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].cache_read_tokens.is_none());
        assert!(results[0].cache_creation_tokens.is_none());
        assert!(results[0].cache_savings_cents.is_none());
        assert!(results[0].prefix_hash.is_none());
    }

    #[test]
    fn fresh_schema_has_reasoning_columns() {
        let (_logger, temp) = create_test_logger();
        let conn = Connection::open(temp.path()).unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(requests)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.contains(&"reasoning_tokens".to_owned()));
        assert!(columns.contains(&"reasoning_compat_actions".to_owned()));
    }

    #[test]
    fn migrates_pre_reasoning_schema_and_preserves_rows() {
        let temp_file = NamedTempFile::new().unwrap();
        let conn = Connection::open(temp_file.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE requests (
            id INTEGER PRIMARY KEY,
            trace_id TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            method TEXT NOT NULL,
            path TEXT NOT NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            duration_ms INTEGER NOT NULL,
            cost REAL NOT NULL,
            request_body TEXT,
            response_body TEXT,
            requested_model TEXT,
            responded_model TEXT,
            compression_metadata TEXT,
            compression_level TEXT,
            memories_injected INTEGER NOT NULL DEFAULT 0,
            memories_stored INTEGER NOT NULL DEFAULT 0,
            injection_tokens INTEGER NOT NULL DEFAULT 0,
            detected_project TEXT,
            cache_read_tokens INTEGER,
            cache_creation_tokens INTEGER,
            cache_savings_cents INTEGER,
            prefix_hash TEXT
        );
        INSERT INTO requests (
            trace_id, timestamp, method, path, model, provider, status_code,
            duration_ms, cost, request_body, response_body, requested_model,
            responded_model, cache_read_tokens
        ) VALUES (
            'pre-reasoning', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
            'openai', 200, 10, 0.0, NULL, NULL, NULL, NULL, 512
        );",
        )
        .unwrap();
        drop(conn);

        let config = LoggingConfig {
            database_path: temp_file.path().to_string_lossy().into_owned(),
            ..Default::default()
        };
        let logger = RequestLogger::new(config).unwrap();
        let rows = logger
            .query(LogFilter {
                trace_id: Some("pre-reasoning".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].cache_read_tokens, Some(512));
        assert!(rows[0].reasoning_tokens.is_none());
        assert!(rows[0].reasoning_compat_actions.is_none());
        drop(logger);

        let conn = Connection::open(temp_file.path()).unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(requests)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<std::result::Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.contains(&"reasoning_tokens".to_owned()));
        assert!(columns.contains(&"reasoning_compat_actions".to_owned()));
        let preserved: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM requests WHERE trace_id = 'pre-reasoning'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(preserved, 1);
    }

    #[test]
    fn reasoning_fields_round_trip() {
        let (logger, _temp) = create_test_logger();
        let actions = r#"{"stripped":{"thinking_blocks":2,"redacted_thinking_blocks":1},"families":["anthropic_manual","openai_reasoning"]}"#;
        let entry = sample_entry("reasoning-turn", None)
            .with_reasoning_usage(Some(1_024), Some(actions.to_owned()));
        logger.log(entry).unwrap();

        let results = logger
            .query(LogFilter {
                trace_id: Some("reasoning-turn".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].reasoning_tokens, Some(1_024));
        assert_eq!(
            results[0].reasoning_compat_actions.as_deref(),
            Some(actions)
        );

        logger.log(sample_entry("no-reasoning", None)).unwrap();
        let results = logger
            .query(LogFilter {
                trace_id: Some("no-reasoning".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].reasoning_tokens.is_none());
        assert!(results[0].reasoning_compat_actions.is_none());
    }

    #[test]
    fn error_class_column_migrates_and_round_trips() {
        // A legacy table with every column except error_class.
        let temp_file = NamedTempFile::new().unwrap();
        let conn = Connection::open(temp_file.path()).unwrap();
        conn.execute_batch(
            "CREATE TABLE requests (
            id INTEGER PRIMARY KEY,
            trace_id TEXT NOT NULL,
            timestamp INTEGER NOT NULL,
            method TEXT NOT NULL,
            path TEXT NOT NULL,
            model TEXT NOT NULL,
            provider TEXT NOT NULL,
            status_code INTEGER NOT NULL,
            duration_ms INTEGER NOT NULL,
            cost REAL NOT NULL,
            request_body TEXT,
            response_body TEXT,
            requested_model TEXT,
            responded_model TEXT,
            compression_metadata TEXT,
            compression_level TEXT,
            memories_injected INTEGER NOT NULL DEFAULT 0,
            memories_stored INTEGER NOT NULL DEFAULT 0,
            injection_tokens INTEGER NOT NULL DEFAULT 0,
            detected_project TEXT,
            cache_read_tokens INTEGER,
            cache_creation_tokens INTEGER,
            cache_savings_cents INTEGER,
            prefix_hash TEXT,
            reasoning_tokens INTEGER,
            reasoning_compat_actions TEXT
        );
        INSERT INTO requests (
            trace_id, timestamp, method, path, model, provider, status_code,
            duration_ms, cost
        ) VALUES (
            'legacy-row', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
            'openai', 200, 10, 0.0
        );",
        )
        .unwrap();
        drop(conn);

        // Body logging off: error_class must still be stored.
        let logger = RequestLogger::new(LoggingConfig {
            database_path: temp_file.path().to_string_lossy().into_owned(),
            request_body_logging: false,
            response_body_logging: false,
            ..Default::default()
        })
        .unwrap();
        let legacy = logger
            .query(LogFilter {
                trace_id: Some("legacy-row".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(legacy.len(), 1);
        assert!(legacy[0].error_class.is_none());

        let mut entry = sample_entry("timed-out", None);
        entry.path = "/v1/chat/completions#attempt".to_owned();
        entry.status_code = 504;
        entry.response_body = Some("Request timeout after 120s".to_owned());
        entry.error_class = Some("ttfb_timeout".to_owned());
        logger.log(entry).unwrap();
        let rows = logger
            .query(LogFilter {
                trace_id: Some("timed-out".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].error_class.as_deref(), Some("ttfb_timeout"));
        assert!(rows[0].response_body.is_none(), "body logging is off");
    }

    #[test]
    fn protocol_columns_migrate_round_trip_and_survive_reopen() {
        // Legacy table with every column except client_protocol and
        // claude_session_id, plus one pre-existing row that must survive
        // the in-place migration with NULL protocol columns.
        let temp_file = NamedTempFile::new().unwrap();
        {
            let conn = Connection::open(temp_file.path()).unwrap();
            conn.execute_batch(
                "CREATE TABLE requests (
                id INTEGER PRIMARY KEY,
                trace_id TEXT NOT NULL,
                timestamp INTEGER NOT NULL,
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                model TEXT NOT NULL,
                provider TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                cost REAL NOT NULL,
                request_body TEXT,
                response_body TEXT,
                requested_model TEXT,
                responded_model TEXT,
                compression_metadata TEXT,
                compression_level TEXT,
                memories_injected INTEGER NOT NULL DEFAULT 0,
                memories_stored INTEGER NOT NULL DEFAULT 0,
                injection_tokens INTEGER NOT NULL DEFAULT 0,
                detected_project TEXT,
                cache_read_tokens INTEGER,
                cache_creation_tokens INTEGER,
                cache_savings_cents INTEGER,
                prefix_hash TEXT,
                reasoning_tokens INTEGER,
                reasoning_compat_actions TEXT,
                error_class TEXT,
                reasoning_relayed_frames INTEGER,
                context_reduction TEXT
            );
            INSERT INTO requests (
                trace_id, timestamp, method, path, model, provider,
                status_code, duration_ms, cost
            ) VALUES (
                'legacy-chat', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
                'openai', 200, 10, 0.0
            );",
            )
            .unwrap();
        }

        let database_path = temp_file.path().to_string_lossy().into_owned();
        let config = LoggingConfig {
            database_path: database_path.clone(),
            ..Default::default()
        };

        // First open migrates in place: columns added, old row intact
        // with NULL protocol columns.
        {
            let logger = RequestLogger::new(config.clone()).unwrap();
            let legacy = logger
                .query(LogFilter {
                    trace_id: Some("legacy-chat".to_owned()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(legacy.len(), 1);
            assert_eq!(legacy[0].trace_id, "legacy-chat");
            assert!(legacy[0].client_protocol.is_none());
            assert!(legacy[0].claude_session_id.is_none());

            // New writes populate the protocol columns.
            let mut entry = sample_entry("anthropic-turn", None);
            entry.client_protocol = Some("anthropic".to_owned());
            entry.claude_session_id = Some("session-1234".to_owned());
            logger.log(entry).unwrap();

            let mut chat_entry = sample_entry("chat-turn", None);
            chat_entry.client_protocol = Some("chat".to_owned());
            logger.log(chat_entry).unwrap();

            logger.log(sample_entry("legacy-default", None)).unwrap();

            // Round trip through the query path.
            let anthropic_rows = logger
                .query(LogFilter {
                    client_protocol: Some("anthropic".to_owned()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(anthropic_rows.len(), 1);
            assert_eq!(anthropic_rows[0].trace_id, "anthropic-turn");
            assert_eq!(
                anthropic_rows[0].claude_session_id.as_deref(),
                Some("session-1234")
            );

            // Filters compose with existing filters.
            let session_rows = logger
                .query(LogFilter {
                    claude_session_id: Some("session-1234".to_owned()),
                    status_code: Some(200),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(session_rows.len(), 1);
            assert_eq!(session_rows[0].trace_id, "anthropic-turn");

            // NULL protocol rows never match a protocol filter (SQL
            // NULL semantics); the chat filter must not swallow them.
            let chat_rows = logger
                .query(LogFilter {
                    client_protocol: Some("chat".to_owned()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(chat_rows.len(), 1);
            assert_eq!(chat_rows[0].trace_id, "chat-turn");
        }

        // Re-open on the already-migrated database is a no-op and the
        // migrated data survives.
        {
            let logger = RequestLogger::new(config).unwrap();
            let anthropic_rows = logger
                .query(LogFilter {
                    client_protocol: Some("anthropic".to_owned()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(anthropic_rows.len(), 1);
            assert_eq!(anthropic_rows[0].trace_id, "anthropic-turn");
            assert_eq!(
                anthropic_rows[0].claude_session_id.as_deref(),
                Some("session-1234")
            );

            let conn = Connection::open(&database_path).unwrap();
            let columns = conn
                .prepare("PRAGMA table_info(requests)")
                .unwrap()
                .query_map([], |row| row.get::<_, String>(1))
                .unwrap()
                .collect::<std::result::Result<Vec<_>, _>>()
                .unwrap();
            assert!(columns.contains(&"client_protocol".to_owned()));
            assert!(columns.contains(&"claude_session_id".to_owned()));
            // Exactly one migration ran: no duplicated columns.
            assert_eq!(
                columns
                    .iter()
                    .filter(|column| column.as_str() == "client_protocol")
                    .count(),
                1
            );
            // Old row intact with NULL protocol columns.
            let legacy = logger
                .query(LogFilter {
                    trace_id: Some("legacy-chat".to_owned()),
                    ..Default::default()
                })
                .unwrap();
            assert_eq!(legacy.len(), 1);
            assert!(legacy[0].client_protocol.is_none());
            assert!(legacy[0].claude_session_id.is_none());
        }
    }

    #[test]
    fn context_reduction_round_trips_and_serializes_into_api_payload() {
        let (logger, _temp) = create_test_logger();
        let outcome = ReductionOutcome {
            strategy_applied: ContextReductionStrategy::ClearToolsThenRemove,
            original_tokens: 12_000,
            final_tokens: 7_000,
            budget: 7_168,
            groups_removed: 3,
            tool_results_cleared: 4,
            summarized: true,
            fallback_from_summarization: true,
            fits: true,
        };
        let entry = sample_entry("reduced-turn", None).with_context_reduction(Some(&outcome));
        logger.log(entry).unwrap();

        let rows = logger
            .query(LogFilter {
                trace_id: Some("reduced-turn".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        let reduction = rows[0]
            .context_reduction
            .as_ref()
            .expect("row carries reduction");
        assert_eq!(reduction.strategy, "clear_tools_then_remove");
        assert_eq!(reduction.original_tokens, 12_000);
        assert_eq!(reduction.final_tokens, 7_000);
        assert_eq!(reduction.groups_removed, 3);
        assert_eq!(reduction.tool_results_cleared, 4);
        assert!(reduction.summarized);
        assert!(reduction.fallback_from_summarization);

        // The /dashboard/logs payload serializes the structured object.
        let payload = serde_json::to_value(&rows[0]).unwrap();
        assert_eq!(
            payload["context_reduction"]["strategy"],
            "clear_tools_then_remove"
        );
        assert_eq!(payload["context_reduction"]["original_tokens"], 12_000);
        assert_eq!(payload["context_reduction"]["final_tokens"], 7_000);

        logger.log(sample_entry("unreduced", None)).unwrap();
        let rows = logger
            .query(LogFilter {
                trace_id: Some("unreduced".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].context_reduction.is_none());
        let payload = serde_json::to_value(&rows[0]).unwrap();
        assert!(payload.get("context_reduction").is_none());
    }

    #[test]
    fn encode_prefix_hash_is_sixteen_lowercase_hex_digits() {
        assert_eq!(encode_prefix_hash(0), "0000000000000000");
        assert_eq!(encode_prefix_hash(u64::MAX), "ffffffffffffffff");
        assert_eq!(
            encode_prefix_hash(0x0123_4567_89AB_CDEF),
            "0123456789abcdef"
        );
    }

    #[test]
    fn compute_cache_savings_cents_prices_cached_turns() {
        let model: ProviderModel = serde_json::from_value(serde_json::json!({
            "provider": "anthropic",
            "model": "claude",
            "cost_per_million_input_tokens": 3.0,
            "cost_per_million_output_tokens": 15.0,
            "cost_per_million_cache_read_input_tokens": 0.3,
            "cost_per_million_cache_creation_input_tokens": 3.75
        }))
        .unwrap();

        // No cached tokens -> NULL column.
        let uncached: OpenAIUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1_000,
            "completion_tokens": 200
        }))
        .unwrap();
        assert_eq!(compute_cache_savings_cents(&model, &uncached), None);

        // 800k read + 200k creation of 1M prompt tokens, 200k completion
        // tokens. Expected value is derived from the same per-million formula
        // the cost model uses, so this asserts the seam rather than
        // re-implementing pricing constants twice.
        let cached: OpenAIUsage = serde_json::from_value(serde_json::json!({
            "prompt_tokens": 1_000_000,
            "completion_tokens": 200_000,
            "cache_read_input_tokens": 800_000,
            "cache_creation_input_tokens": 200_000
        }))
        .unwrap();
        let base: f64 = (1_000_000.0 * 3.0 + 200_000.0 * 15.0) / 1_000_000.0;
        // uncached = prompt - read - creation = 0 here, so the actual cost skips
        // the base-rate term and prices read/creation/completion only.
        let actual: f64 = (800_000.0 * 0.3 + 200_000.0 * 3.75 + 200_000.0 * 15.0) / 1_000_000.0;
        let expected = ((base - actual) * 100.0).round() as i64;
        assert_eq!(compute_cache_savings_cents(&model, &cached), Some(expected));
        assert!(expected > 0);
    }

    #[test]
    fn compression_metadata_round_trips() {
        let (logger, _temp) = create_test_logger();
        let metadata = sample_compression(CompressionLevel::Aggressive);
        logger
            .log(sample_entry("compressed", Some(metadata.clone())))
            .unwrap();

        let results = logger
            .query(LogFilter {
                trace_id: Some("compressed".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results[0].compression.as_ref(), Some(&metadata));
    }

    #[test]
    fn filters_compression_level_with_existing_filters() {
        let (logger, _temp) = create_test_logger();
        let mut matching = sample_entry(
            "matching",
            Some(sample_compression(CompressionLevel::Standard)),
        );
        matching.provider = "anthropic".to_owned();
        matching.status_code = 201;
        logger.log(matching).unwrap();

        let mut wrong_level = sample_entry(
            "wrong-level",
            Some(sample_compression(CompressionLevel::Lite)),
        );
        wrong_level.provider = "anthropic".to_owned();
        wrong_level.status_code = 201;
        logger.log(wrong_level).unwrap();
        logger
            .log(sample_entry(
                "wrong-provider",
                Some(sample_compression(CompressionLevel::Standard)),
            ))
            .unwrap();

        let results = logger
            .query(LogFilter {
                model: Some("gpt-4".to_owned()),
                provider: Some("anthropic".to_owned()),
                status_code: Some(201),
                compression_level: Some("standard".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].trace_id, "matching");
    }

    #[test]
    fn malformed_compression_metadata_is_ignored() {
        let (logger, temp) = create_test_logger();
        logger.log(sample_entry("malformed", None)).unwrap();
        // Round-trip the writer thread so the INSERT has committed before the
        // direct SQL corruption below executes.
        logger.flush();
        Connection::open(temp.path())
            .unwrap()
            .execute(
                "UPDATE requests SET compression_metadata = ?1 WHERE trace_id = ?2",
                params!["{not valid json", "malformed"],
            )
            .unwrap();

        let results = logger
            .query(LogFilter {
                trace_id: Some("malformed".to_owned()),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].compression.is_none());
    }

    #[test]
    fn compression_serialization_is_bounded_and_secret_free() {
        let (logger, temp) = create_test_logger();
        let mut metadata = sample_compression(CompressionLevel::Ultra);
        metadata.engines_applied = vec![
            "semantic sk-super-secret-token-1234567890".repeat(10),
            "Bearer another-secret".to_owned(),
        ];
        metadata.savings_percent = f64::NAN;
        logger
            .log(sample_entry("safe-metadata", Some(metadata)))
            .unwrap();
        logger.flush();

        let conn = Connection::open(temp.path()).unwrap();
        let json: String = conn
            .query_row(
                "SELECT compression_metadata FROM requests WHERE trace_id = ?1",
                params!["safe-metadata"],
                |row| row.get(0),
            )
            .unwrap();
        assert!(!json.contains("super-secret-token"));
        assert!(!json.contains("another-secret"));
        let stored: CompressionLogMetadata = serde_json::from_str(&json).unwrap();
        assert!(stored
            .engines_applied
            .iter()
            .all(|engine| engine.len() <= MAX_ENGINE_LABEL_LEN));
        assert_eq!(stored.savings_percent, 40.0);
    }

    #[test]
    fn compression_metadata_from_stats_is_content_free() {
        let stats = CompressionStats {
            request_id: "request sk-request-secret".to_owned(),
            level: CompressionLevel::Standard,
            engines_applied: vec!["engine Bearer engine-secret".to_owned()],
            strategies_applied: Vec::new(),
            original_tokens: 100,
            compressed_tokens: 50,
            savings_percent: 50.0,
            compression_time_ms: 7,
            auto_triggered: true,
            cache_downgrade_applied: true,
            tool_definitions_tokens_saved: 5,
            caveman_applied: false,
            timed_out: false,
            error: false,
            provider: "provider sk-provider-secret".to_owned(),
            model: "model sk-model-secret".to_owned(),
            engine_results: Vec::new(),
        };

        let json = serde_json::to_string(&CompressionLogMetadata::from(&stats)).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&json).unwrap()["compression_level"],
            "standard"
        );
        assert!(!json.contains("request-secret"));
        assert!(!json.contains("provider-secret"));
        assert!(!json.contains("model-secret"));
        assert!(!json.contains("engine-secret"));
    }

    #[test]
    fn test_log_and_query() {
        let (logger, _temp) = create_test_logger();

        let entry = LogEntry {
            trace_id: "test-123".to_string(),
            timestamp: Utc::now(),
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            model: "gpt-4".to_string(),
            provider: "openai".to_string(),
            status_code: 200,
            duration_ms: 1500,
            cost: 0.05,
            request_body: Some(r#"{"model":"gpt-4"}"#.to_string()),
            response_body: Some(r#"{"choices":[]}"#.to_string()),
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
        };

        logger.log(entry.clone()).unwrap();

        let results = logger
            .query(LogFilter {
                trace_id: Some("test-123".to_string()),
                ..Default::default()
            })
            .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].trace_id, "test-123");
        assert_eq!(results[0].model, "gpt-4");
    }

    #[test]
    fn memory_observability_fields_serialize_default_and_round_trip() {
        let (logger, _temp) = create_test_logger();
        let default_json = serde_json::to_value(sample_entry("defaults", None)).unwrap();
        assert_eq!(default_json["memories_injected"], 0);
        assert_eq!(default_json["memories_stored"], 0);
        assert_eq!(default_json["injection_tokens"], 0);
        assert!(default_json.get("detected_project").is_none());

        let mut entry = sample_entry("memory-counts", None);
        entry.memories_injected = 3;
        entry.memories_stored = 2;
        entry.injection_tokens = 240;
        entry.detected_project = Some("0123456789abcdef".to_owned());
        logger.log(entry).unwrap();

        let result = logger
            .query(LogFilter {
                trace_id: Some("memory-counts".to_owned()),
                ..Default::default()
            })
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(result.memories_injected, 3);
        assert_eq!(result.memories_stored, 2);
        assert_eq!(result.injection_tokens, 240);
        assert_eq!(result.detected_project.as_deref(), Some("0123456789abcdef"));
    }

    #[test]
    fn test_api_key_redaction() {
        let sanitizer = test_sanitizer();

        // Standard 48-char key
        let body =
            r#"{"api_key":"sk-1234567890abcdefghijklmnopqrstuvwxyz1234567890ab","message":"test"}"#;
        let redacted = sanitizer.redact_api_keys(body);
        assert!(!redacted.contains("sk-1234567890"));
        assert!(redacted.contains("…REDACTED…"));

        // Longer project-scoped key (sk-proj-...)
        let body2 =
            r#"{"key":"sk-proj-abcdefghijklmnopqrstuvwxyz1234567890abcdefghijklmnopqrstuvwxyz"}"#;
        let redacted2 = sanitizer.redact_api_keys(body2);
        assert!(!redacted2.contains("sk-proj-"));
        assert!(redacted2.contains("…REDACTED…"));

        // AWS access key
        let body3 = r#"{"aws_key":"AKIAIOSFODNN7EXAMPLE"}"#;
        let redacted3 = sanitizer.redact_api_keys(body3);
        assert!(!redacted3.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(redacted3.contains("…REDACTED…"));
    }

    /// Task 9 (black-october-security-hardening): a request log row whose
    /// bodies carry an Authorization header (and other credential families)
    /// must round-trip through the SQLite writer with every credential span
    /// redacted while structured fields (model, token counts) survive intact.
    #[test]
    fn request_log_row_redacts_authorization_header_through_sqlite() {
        let (logger, _temp) = create_test_logger();

        let mut entry = sample_entry("redact-auth-header", None);
        entry.request_body = Some(
            r#"{"model":"gpt-4","Authorization":"Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"}"#
                .to_owned(),
        );
        entry.response_body = Some(
            "upstream echoed Authorization: Bearer abc.def.ghi and AKIAIOSFODNN7EXAMPLE".to_owned(),
        );
        logger.log(entry).unwrap();

        let result = logger
            .query(LogFilter {
                trace_id: Some("redact-auth-header".to_owned()),
                ..Default::default()
            })
            .unwrap()
            .pop()
            .unwrap();

        let request_body = result.request_body.as_deref().unwrap();
        assert!(request_body.contains("Authorization"), "{request_body}");
        assert!(
            !request_body.contains("eyJhbGciOiJIUzI1NiJ9"),
            "{request_body}"
        );
        assert!(request_body.contains("…REDACTED…"), "{request_body}");
        assert!(request_body.contains("gpt-4"), "{request_body}");

        let response_body = result.response_body.as_deref().unwrap();
        assert!(response_body.contains("Authorization:"), "{response_body}");
        assert!(!response_body.contains("abc.def.ghi"), "{response_body}");
        assert!(
            !response_body.contains("AKIAIOSFODNN7EXAMPLE"),
            "{response_body}"
        );

        // Structured non-credential columns survive redaction untouched.
        assert_eq!(result.model, "gpt-4");
        assert_eq!(result.status_code, 200);
    }

    #[test]
    fn test_field_exclusion() {
        let sanitizer = test_sanitizer();

        let body = r#"{"api_key":"secret","password":"pass123","message":"test"}"#;
        let excluded = sanitizer.exclude_fields(body);

        let json: serde_json::Value = serde_json::from_str(&excluded).unwrap();
        assert_eq!(json["api_key"], "[REDACTED]");
        assert_eq!(json["password"], "[REDACTED]");
        assert_eq!(json["message"], "test");
    }

    #[test]
    fn test_size_limit() {
        let sanitizer = test_sanitizer();

        let large_body = "x".repeat(2000);
        let limited = sanitizer.apply_size_limit(&large_body);

        assert!(limited.len() < 2000);
        assert!(limited.contains("[TRUNCATED"));
    }

    #[test]
    fn test_cleanup_old_logs() {
        let (logger, _temp) = create_test_logger();

        // Insert an old entry
        let old_entry = LogEntry {
            trace_id: "old-123".to_string(),
            timestamp: Utc::now() - chrono::Duration::days(60),
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            model: "gpt-4".to_string(),
            provider: "openai".to_string(),
            status_code: 200,
            duration_ms: 1500,
            cost: 0.05,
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
        };

        logger.log(old_entry).unwrap();

        // Insert a recent entry
        let recent_entry = LogEntry {
            trace_id: "recent-123".to_string(),
            timestamp: Utc::now(),
            method: "POST".to_string(),
            path: "/v1/chat/completions".to_string(),
            model: "gpt-4".to_string(),
            provider: "openai".to_string(),
            status_code: 200,
            duration_ms: 1500,
            cost: 0.05,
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
    };

logger.log(recent_entry).unwrap();

        // Cleanup should remove the old entry
        let deleted = logger.cleanup_old_logs().unwrap();
        assert_eq!(deleted, 1);

        // Verify only recent entry remains
        let results = logger.query(LogFilter::default()).unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].trace_id, "recent-123");
    }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;
    use tempfile::NamedTempFile;

    fn arb_log_entry() -> impl Strategy<Value = LogEntry> {
        (
            "[a-z0-9-]{8,36}",
            any::<i64>().prop_map(|ts| {
                DateTime::from_timestamp(ts.abs() % 2_000_000_000, 0).unwrap_or_else(|| Utc::now())
            }),
            prop::sample::select(vec!["GET", "POST", "PUT", "DELETE"]),
            prop::sample::select(vec![
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/embeddings",
            ]),
            "[a-z0-9-]{3,20}",
            "[a-z0-9-]{3,20}",
            100u16..600u16,
            0u64..10000u64,
            0.0f64..10.0f64,
            prop::option::of(prop::string::string_regex("[a-zA-Z0-9 {}\":,]{0,500}").unwrap()),
            prop::option::of(prop::string::string_regex("[a-zA-Z0-9 {}\":,]{0,500}").unwrap()),
        )
            .prop_map(
                |(
                    trace_id,
                    timestamp,
                    method,
                    path,
                    model,
                    provider,
                    status_code,
                    duration_ms,
                    cost,
                    request_body,
                    response_body,
                )| {
                    LogEntry {
                        trace_id,
                        timestamp,
                        method: method.to_string(),
                        path: path.to_string(),
                        model,
                        provider,
                        status_code,
                        duration_ms,
                        cost,
                        request_body,
                        response_body,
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
        }
        },
    )
}

    fn create_test_logger_with_config(config: LoggingConfig) -> (RequestLogger, NamedTempFile) {
        let temp_file = NamedTempFile::new().unwrap();
        let mut config = config;
        config.database_path = temp_file.path().to_str().unwrap().to_string();
        let logger = RequestLogger::new(config).unwrap();
        (logger, temp_file)
    }

    // Property 12: Request Logging Completeness
    // Validates: Requirements 14.1, 14.2, 33.2, 33.5
    // Every case opens a fresh on-disk SQLite database; 64 cases matches the
    // crate-wide proptest budget (the 256 default made these the slowest
    // unit tests in the suite).
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_request_logging_completeness(entry in arb_log_entry()) {
            let config = LoggingConfig::default();
            let (logger, _temp) = create_test_logger_with_config(config);

            // Log the entry
            logger.log(entry.clone()).unwrap();

            // Query by trace_id
            let results = logger.query(LogFilter {
                trace_id: Some(entry.trace_id.clone()),
                ..Default::default()
            }).unwrap();

            // Should find exactly one entry
            prop_assert_eq!(results.len(), 1);

            let logged = &results[0];

            // Verify all required fields are present
            prop_assert_eq!(&logged.trace_id, &entry.trace_id);
            prop_assert_eq!(&logged.method, &entry.method);
            prop_assert_eq!(&logged.path, &entry.path);
            prop_assert_eq!(&logged.model, &entry.model);
            prop_assert_eq!(&logged.provider, &entry.provider);
            prop_assert_eq!(logged.status_code, entry.status_code);
            prop_assert_eq!(logged.duration_ms, entry.duration_ms);
            prop_assert!((logged.cost - entry.cost).abs() < 0.001);
        }
    }

    // Property 14: Log Retention Cleanup
    // Validates: Requirements 14.6, 38.2
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_log_retention_cleanup(
            retention_days in 1u32..90u32,
            days_old in 1i64..180i64,
        ) {
            // Skip the exact boundary (days_old == retention_days) because
            // sub-second clock drift between entry creation and cleanup makes
            // the outcome non-deterministic at that point.
            prop_assume!(days_old != retention_days as i64);

            let config = LoggingConfig {
                retention_days,
                ..Default::default()
            };
            let (logger, _temp) = create_test_logger_with_config(config);

            // Create entry with specific age
            let timestamp = Utc::now() - chrono::Duration::days(days_old);
            let entry = LogEntry {
                trace_id: format!("test-{}", days_old),
                timestamp,
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "gpt-4".to_string(),
                provider: "openai".to_string(),
                status_code: 200,
                duration_ms: 1000,
                cost: 0.01,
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
 };

logger.log(entry.clone()).unwrap();

// Run cleanup
            let deleted = logger.cleanup_old_logs().unwrap();

            // Verify cleanup behavior
            if days_old > retention_days as i64 {
                // Entry should be deleted
                prop_assert_eq!(deleted, 1);

                let results = logger.query(LogFilter {
                    trace_id: Some(entry.trace_id.clone()),
                    ..Default::default()
                }).unwrap();
                prop_assert_eq!(results.len(), 0);
            } else {
                // Entry should remain
                prop_assert_eq!(deleted, 0);

                let results = logger.query(LogFilter {
                    trace_id: Some(entry.trace_id.clone()),
                    ..Default::default()
                }).unwrap();
                prop_assert_eq!(results.len(), 1);
            }
        }
    }

    // Property 31: Body Logging Size Limit
    // Validates: Requirements 27.4
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_body_logging_size_limit(
            body_size in 1usize..5000usize,
            max_size in 100usize..2000usize,
        ) {
            let config = LoggingConfig {
                request_body_logging: true,
                max_body_size_bytes: max_size,
                ..Default::default()
            };
            let (logger, _temp) = create_test_logger_with_config(config);

            // Create body of specific size
            let body = "x".repeat(body_size);

            let entry = LogEntry {
                trace_id: "test-size".to_string(),
                timestamp: Utc::now(),
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "gpt-4".to_string(),
                provider: "openai".to_string(),
                status_code: 200,
                duration_ms: 1000,
                cost: 0.01,
                request_body: Some(body.clone()),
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
 };

logger.log(entry).unwrap();

let results = logger.query(LogFilter {
trace_id: Some("test-size".to_string()),
                ..Default::default()
            }).unwrap();

            prop_assert_eq!(results.len(), 1);

            if let Some(logged_body) = &results[0].request_body {
                if body_size > max_size {
                    // Body should be truncated
                    prop_assert!(logged_body.contains("[TRUNCATED"));
                    prop_assert!(logged_body.len() > max_size); // Includes truncation message
                } else {
                    // Body should be intact
                    prop_assert_eq!(logged_body, &body);
                }
            }
        }
    }

    // Property 32: Body Logging Field Exclusion
    // Validates: Requirements 27.6
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_body_logging_field_exclusion(
            secret_value in "[a-zA-Z0-9]{10,50}",
            public_value in "[a-zA-Z0-9]{10,50}",
        ) {
            let config = LoggingConfig {
                request_body_logging: true,
                excluded_fields: vec!["api_key".to_string(), "password".to_string()],
                ..Default::default()
            };
            let (logger, _temp) = create_test_logger_with_config(config);

            // Create JSON body with excluded fields
            let body = format!(
                r#"{{"api_key":"{}","password":"secret","message":"{}"}}"#,
                secret_value, public_value
            );

            let entry = LogEntry {
                trace_id: "test-exclusion".to_string(),
                timestamp: Utc::now(),
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "gpt-4".to_string(),
                provider: "openai".to_string(),
                status_code: 200,
                duration_ms: 1000,
                cost: 0.01,
                request_body: Some(body),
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
 };

logger.log(entry).unwrap();

let results = logger.query(LogFilter {
trace_id: Some("test-exclusion".to_string()),
                ..Default::default()
            }).unwrap();

            prop_assert_eq!(results.len(), 1);

            if let Some(logged_body) = &results[0].request_body {
                // Excluded fields should be redacted
                prop_assert!(!logged_body.contains(&secret_value));
                prop_assert!(logged_body.contains("[REDACTED]"));

                // Public fields should remain
                prop_assert!(logged_body.contains(&public_value));
            }
        }
    }

    // Property 10: API Key Redaction
    // Validates: Requirements 19.3, 19.4, 19.9, 19.10
    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_api_key_redaction(
            message in "[a-zA-Z0-9 ]{10,50}",
        ) {
            let config = LoggingConfig {
                request_body_logging: true,
                ..Default::default()
            };
            let (logger, _temp) = create_test_logger_with_config(config);

            // Create body with API key patterns
            let api_key = "sk-1234567890abcdefghijklmnopqrstuvwxyz1234567890ab";
            let bearer_token = "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9";
            let body = format!(
                r#"{{"api_key":"{}","authorization":"{}","message":"{}"}}"#,
                api_key, bearer_token, message
            );

            let entry = LogEntry {
                trace_id: "test-redaction".to_string(),
                timestamp: Utc::now(),
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: "gpt-4".to_string(),
                provider: "openai".to_string(),
                status_code: 200,
                duration_ms: 1000,
                cost: 0.01,
                request_body: Some(body),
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
 };

logger.log(entry).unwrap();

let results = logger.query(LogFilter {
trace_id: Some("test-redaction".to_string()),
                ..Default::default()
            }).unwrap();

            prop_assert_eq!(results.len(), 1);

            if let Some(logged_body) = &results[0].request_body {
                // API keys should be redacted
                prop_assert!(!logged_body.contains(api_key));
                prop_assert!(!logged_body.contains(bearer_token));
                prop_assert!(logged_body.contains("[REDACTED]"));

                // Message should remain
                prop_assert!(logged_body.contains(&message));
            }
        }
    }

    // Property 22: Version Fallback Logging
    // **Validates: Requirements 5.9**
    //
    // For any request where version fallback occurs, the log entry shall contain
    // both the requested model version and the version that successfully responded.
    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 50,
            .. ProptestConfig::default()
        })]

        #[test]
        fn prop_version_fallback_logging(
            requested in prop::sample::select(vec![
                "gpt-4-turbo-2024-04-09",
                "gpt-4-turbo-2024-01-25",
                "claude-3-opus-2024-02-29",
                "llama-3-70b-2024-03-15",
            ]),
            responded in prop::sample::select(vec![
                "gpt-4-turbo-2024-01-25",
                "gpt-4-turbo-2023-11-06",
                "claude-3-opus-2024-01-01",
                "llama-3-70b-2024-01-10",
            ]),
            trace_id in "[a-z0-9]{8,20}",
        ) {
            let config = LoggingConfig::default();
            let (logger, _temp) = create_test_logger_with_config(config);

            // Simulate a version fallback: requested != responded
            let entry = LogEntry {
                trace_id: trace_id.clone(),
                timestamp: Utc::now(),
                method: "POST".to_string(),
                path: "/v1/chat/completions".to_string(),
                model: responded.to_string(),
                provider: "openai".to_string(),
                status_code: 200,
                duration_ms: 1500,
                cost: 0.05,
                request_body: None,
                response_body: None,
                requested_model: Some(requested.to_string()),
                responded_model: Some(responded.to_string()),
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
 };

logger.log(entry).unwrap();

let results = logger.query(LogFilter {
trace_id: Some(trace_id.clone()),
                ..Default::default()
            }).unwrap();

            prop_assert_eq!(results.len(), 1);
            let logged = &results[0];

            // Both requested and responded versions must be recorded
            prop_assert!(
                logged.requested_model.is_some(),
                "requested_model must be recorded when version fallback occurs"
            );
            prop_assert!(
                logged.responded_model.is_some(),
                "responded_model must be recorded when version fallback occurs"
            );
            prop_assert_eq!(
                logged.requested_model.as_deref(),
                Some(requested),
                "requested_model must match the originally requested version"
            );
            prop_assert_eq!(
                logged.responded_model.as_deref(),
                Some(responded),
                "responded_model must match the version that actually responded"
            );
        }
    }
}
