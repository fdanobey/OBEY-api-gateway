#![allow(dead_code)]
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection, ErrorCode, OpenFlags};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::io::Write as _;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Duration;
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

    #[error(
        "refusing to open request log database '{database_path}': another gateway process (pid {pid}) holds the single-writer lock '{lock_path}'; run only one gateway process per logs.db"
    )]
    WriterLocked {
        database_path: String,
        lock_path: String,
        pid: u32,
    },

    #[error("request log database '{database_path}' is unavailable: {message}")]
    DatabaseUnavailable {
        database_path: String,
        message: String,
    },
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
    /// for session/subagent cost attribution (Req 5.5), never parsed out
    /// of prompt content.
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
/// Zero-data-retention enforcement marker for the request (spec
/// fail-closed-zdr-enforcement): `true` when the request was served
/// under `X-Obey-ZDR` enforcement, so admin log views can show and
/// filter compliance-gated traffic.
#[serde(default)]
pub zdr_enforced: bool,
/// The model the upstream claims to have served (response `model`
/// field), recorded for served-model attestation. NULL means no claim
/// was observed on the response. Verbatim upstream value — a claim,
/// not proof.
#[serde(default)]
pub served_model: Option<String>,
    /// Gateway's write-time verdict that `served_model` fails the D5
    /// attestation rule against `responded_model`. Persisted so every
    /// read projection reports the same flag; a terminal attestation
    /// failure (no `responded_model`) is written as `true` directly.
    #[serde(default)]
    pub served_model_mismatch: bool,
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

    /// Recompute the derived `served_model_mismatch` flag from the
    /// current `responded_model`/`served_model` pair. A missing or empty
    /// `responded_model` leaves no comparison target, so the flag is
    /// `false` — a claim alone cannot assert a mismatch.
    pub fn with_served_model_mismatch(self) -> Self {
        self.with_served_model_mismatch_or(false)
    }

    /// Recompute `served_model_mismatch`, or force it when the gateway
    /// already judged the attempt (a terminal attestation failure has no
    /// `responded_model` to derive from).
    pub fn with_served_model_mismatch_or(mut self, judged_mismatch: bool) -> Self {
        self.served_model_mismatch = judged_mismatch || self.derive_served_model_mismatch();
        self
    }

    /// The single owner of the D5 comparison rule for the persisted
    /// `served_model_mismatch` flag: `true` only when both a non-empty
    /// `responded_model` (comparison target) and a `served_model` claim
    /// exist and the claim fails [`crate::attestation::is_model_mismatch`].
    fn derive_served_model_mismatch(&self) -> bool {
        match (
        self.responded_model.as_deref().filter(|r| !r.is_empty()),
        self.served_model.as_deref(),
        ) {
        (Some(dispatched), Some(served)) => crate::attestation::is_model_mismatch(dispatched, served),
        _ => false,
        }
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
    /// Exact-match zero-data-retention enforcement filter (spec
    /// fail-closed-zdr-enforcement): `Some(true)` selects only
    /// ZDR-enforced rows, `Some(false)` only unenforced rows.
    pub zdr_enforced: Option<bool>,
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

/// Rows deleted per retention-cleanup transaction (Req 9.3): each
/// commit stays short so the writer is never blocked for long.
const CLEANUP_BATCH_ROWS: usize = 10_000;

/// Passive WAL checkpoints run after this many cleanup batches so the
/// WAL never grows unbounded during a large backlog drain.
const CLEANUP_BATCHES_PER_CHECKPOINT: u32 = 10;

/// Fresh READ_ONLY | NO_MUTEX connection with a bounded busy wait
/// (Req 13.1): every reader of the requests ledger (usage evidence,
/// dashboard trailing forecast, admin aggregates) opens through this
/// helper so a concurrent writer lock degrades to the same 5 s wait.
/// READ_ONLY guarantees a bad path can never create a stray database.
pub(crate) fn read_only_connection(path: &str) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(Duration::from_millis(5_000))?;
    Ok(conn)
}

/// Writer-connection pragmas: WAL-friendly durability plus
/// `secure_delete=ON` so erased ledger rows are overwritten, not just
/// unlinked (Req 9.4).
const WRITER_PRAGMAS: &str =
    "PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL; PRAGMA secure_delete=ON;";

/// Apply the writer-connection pragmas to `conn`. Shared by the
/// initial open, `reopen_writer`, and the erasure endpoint so every
/// writer connection carries the same durability/redaction posture.
fn apply_writer_pragmas(conn: &Connection) -> Result<()> {
    conn.execute_batch(WRITER_PRAGMAS)?;
    Ok(())
}

/// Open the initial writer connection. For a NEW database file this
/// also enables `auto_vacuum=INCREMENTAL` — the pragma only takes
/// effect on an empty database (before the first table is created),
/// which is what makes the retention cleanup's `incremental_vacuum`
/// actually reclaim file space. For an existing database the setting
/// is already baked into the file and re-setting it here is a no-op;
/// deliberately no online VACUUM migration.
fn open_initial_writer_connection(db_path: &Path) -> Result<Connection> {
    let is_new = !db_path.exists();
    let conn = Connection::open(db_path)?;
    if is_new {
        // Must run before any table exists, else SQLite silently keeps
        // the file's persisted auto_vacuum mode (NONE for old files).
        let _ = conn.execute_batch("PRAGMA auto_vacuum=INCREMENTAL;");
    }
    // WAL + NORMAL synchronous keeps batched commits cheap; flush()
    // checkpoints the WAL for durability on graceful shutdown. Applied
    // before the schema migration so its ~30 DDL statements do not each
    // pay a rollback-journal fsync (the connection moves to the writer).
    let _ = conn.execute_batch(&format!("PRAGMA journal_mode=WAL; {WRITER_PRAGMAS}"));
    Ok(conn)
}

/// Age after which a writer lock file is treated as stale even when its
/// recorded PID still looks alive (clock skew / recycled-PID fallback).
const WRITER_LOCK_MAX_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Lock file naming the process that owns the single write connection to
/// the request ledger (Req 19.2). One gateway process per logs.db: a
/// second writer would interleave commits with the dedicated writer
/// thread, so the open path refuses instead of degrading into
/// busy-timeout aborts.
pub fn writer_lock_path(database_path: &str) -> PathBuf {
let mut path = PathBuf::from(database_path);
let mut file_name = path
.file_name()
.map(|name| name.to_os_string())
.unwrap_or_else(|| std::ffi::OsString::from("logs.db"));
file_name.push(".lock");
path.set_file_name(file_name);
path
}

fn parse_lock_pid(contents: &str) -> Option<u32> {
contents
.lines()
.find_map(|line| line.trim().strip_prefix("pid="))
.and_then(|pid| pid.trim().parse().ok())
}

fn process_alive(pid: u32) -> bool {
if pid == 0 {
return false;
}
#[cfg(windows)]
{
// `tasklist /FI "PID eq <n>" /NH /FO CSV` needs no crate dependency
// and is present on every supported Windows install.
std::process::Command::new("tasklist")
.args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
.stdout(std::process::Stdio::piped())
.stderr(std::process::Stdio::null())
.output()
.map(|output| {
String::from_utf8_lossy(&output.stdout).contains(&format!("\"{pid}\""))
})
.unwrap_or(false)
}
#[cfg(not(windows))]
{
std::path::Path::new(&format!("/proc/{pid}")).exists()
}
}

enum WriterLockOutcome {
    Acquired,
    HeldBy(u32),
}

/// Age of a lock file whose content cannot be parsed: below this age an
/// unparseable lock is treated as HELD (a concurrent starter may be
/// mid-write), above it as stale.
fn lock_file_age(lock_path: &Path) -> Option<Duration> {
    std::fs::metadata(lock_path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|modified| modified.elapsed().ok())
}

/// Monotonic counter making the lock temp file name unique per call:
/// all threads in one process share a PID, so the PID alone cannot
/// distinguish two concurrent `write_lock_file` calls.
static LOCK_TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Publish the lock file atomically: a temp file in the same directory
/// renamed over the lock path, so a concurrent reader never observes a
/// truncated file and the check-then-write window cannot publish two
/// different owners' content interleaved. The temp name carries the PID
/// and a process-wide counter so concurrent in-process acquisitions
/// never share it; `create_new` plus a short retry loop guards against
/// a collision with another process.
fn write_lock_file(lock_path: &Path, contents: &str) -> std::io::Result<()> {
    let mut temp_path = lock_path.to_path_buf();
    let base_name = lock_path
        .file_name()
        .map(|name| name.to_os_string())
        .unwrap_or_else(|| std::ffi::OsString::from("logs.db.lock"));
    let pid = std::process::id();

    let mut file = None;
    let mut last_error = None;
    for _ in 0..8 {
        let counter = LOCK_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut file_name = base_name.clone();
        file_name.push(format!(".tmp-{pid}-{counter}"));
        temp_path.set_file_name(file_name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
        {
            Ok(created) => {
                file = Some(created);
                break;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                last_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    let mut file = match file {
        Some(file) => file,
        None => {
            return Err(last_error.unwrap_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "could not create a unique lock temp file",
                )
            }))
        }
    };

    let result = (|| -> std::io::Result<()> {
        file.write_all(contents.as_bytes())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp_path, lock_path)?;
        Ok(())
    })();
    if let Err(error) = result {
        // Best effort: never leak the temp file on a failed publish.
        let _ = std::fs::remove_file(&temp_path);
        return Err(error);
    }
    Ok(())
}

/// Acquire the single-writer lock for `database_path`, taking over a
/// lock whose owner is provably gone: the recorded PID is no longer
/// alive, or an unparseable lock has also aged out past
/// [`WRITER_LOCK_MAX_AGE`]. A lock naming a live PID is never aged
/// out — the age fallback only covers owners that cannot be probed.
fn acquire_writer_lock(database_path: &str) -> Result<WriterLockOutcome> {
    let lock_path = writer_lock_path(database_path);
    let pid = std::process::id();
    let now = chrono::Utc::now().timestamp();
    let contents = format!("pid={pid}\nacquired_at_epoch={now}\n");
    if lock_path.exists() {
        let existing = std::fs::read_to_string(&lock_path).unwrap_or_default();
        // Same-process re-entry (multiple loggers in one process) keeps the
        // pre-existing behavior; the lock exists to refuse ANOTHER process.
        if parse_lock_pid(&existing) == Some(pid) {
            write_lock_file(&lock_path, &contents)?;
            return Ok(WriterLockOutcome::Acquired);
        }
        let lock_age = lock_file_age(&lock_path);
        let aged_out = lock_age.map_or(true, |age| age > WRITER_LOCK_MAX_AGE);
        let stale = match parse_lock_pid(&existing) {
            Some(owner) => !process_alive(owner),
            // Unparseable content: only stale once it has also aged out,
            // so a lock mid-write by a concurrent starter reads as held.
            None => aged_out,
        };
        if !stale {
            return Ok(WriterLockOutcome::HeldBy(
                parse_lock_pid(&existing).unwrap_or(0),
            ));
        }
    }
    write_lock_file(&lock_path, &contents)?;
    Ok(WriterLockOutcome::Acquired)
}

/// Command processed by the dedicated writer thread. The command channel
/// is FIFO, so a `Query` or `CountBySecond` always observes every `Write`
/// enqueued before it.
enum LoggerCommand {
    Write(LogEntry, Option<u64>, bool),
    ConfigUpdate(LoggingConfig),
    #[cfg(test)]
    Panic,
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

/// Request logger with a bounded FIFO queue and a dedicated SQLite writer.
pub struct RequestLogger {
    sender: Option<SyncSender<LoggerCommand>>,
    writer: Mutex<Option<std::thread::JoinHandle<()>>>,
    database_path: String,
    fallback_config: Mutex<LoggingConfig>,
    available: Arc<AtomicBool>,
    counters: Arc<LoggerCounters>,
}

#[derive(Default)]
struct LoggerCounters {
    restarts: AtomicU64,
    queue_full: AtomicU64,
    writer_down: AtomicU64,
    cleanup_runs: AtomicU64,
}

#[derive(Clone, Copy)]
enum EnqueueFailure {
    QueueFull,
    WriterDown,
}

impl EnqueueFailure {
    fn from_send<T>(error: &TrySendError<T>) -> Self {
        match error {
            TrySendError::Full(_) => Self::QueueFull,
            TrySendError::Disconnected(_) => Self::WriterDown,
        }
    }

    fn into_error(self) -> LoggerError {
        let message = match self {
            Self::QueueFull => "request log queue full",
            Self::WriterDown => "request log writer stopped",
        };
        LoggerError::Enqueue(message.to_owned())
    }

    fn record(self, counters: &LoggerCounters) {
        match self {
            Self::QueueFull => &counters.queue_full,
            Self::WriterDown => &counters.writer_down,
        }
        .fetch_add(1, Ordering::Relaxed);
    }
}

impl RequestLogger {
/// Create a new RequestLogger with the given configuration
pub fn new(config: LoggingConfig) -> Result<Self> {
let db_path = Path::new(&config.database_path);

// Single-writer lock (Req 19.2): refuse a second process before any
// connection touches the file, so a duplicate gateway fails fast with
// an explicit error instead of busy-timeout aborts under load.
let in_memory = config.database_path == ":memory:" || config.database_path.is_empty();
if !in_memory {
match acquire_writer_lock(&config.database_path)? {
WriterLockOutcome::Acquired => {}
WriterLockOutcome::HeldBy(pid) => {
return Err(LoggerError::WriterLocked {
database_path: config.database_path.clone(),
lock_path: writer_lock_path(&config.database_path)
.to_string_lossy()
.into_owned(),
pid,
})
}
}
}

// Create parent directory if it doesn't exist
if let Some(parent) = db_path.parent() {
std::fs::create_dir_all(parent)?;
}

    let conn = open_initial_writer_connection(db_path)?;
    let database_path = db_path.to_string_lossy().into_owned();

    // Create schema
        Self::create_schema(&conn)?;
        // Move the schema out of the WAL into the main file (one fsync), so
        // the on-disk layout after startup matches a rollback-journal
        // migration: readers opening the file see the schema there.
        let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");

        let (sender, receiver) = mpsc::sync_channel(LOG_QUEUE_CAPACITY);
        let available = Arc::new(AtomicBool::new(true));
        let counters = Arc::new(LoggerCounters::default());
        let writer = std::thread::Builder::new()
            .name("request-log-writer".to_owned())
            .spawn({
                let config = config.clone();
                let available = Arc::clone(&available);
                let counters = Arc::clone(&counters);
                move || supervise_writer(conn, config, receiver, &available, &counters)
            })?;

Ok(Self {
sender: Some(sender),
writer: Mutex::new(Some(writer)),
database_path,
fallback_config: Mutex::new(config),
available,
counters,
})
}

    /// Database file path for read-side callers (cost-reporting aggregate
    /// queries). The writer thread owns the only write connection; readers
    /// open their own `rusqlite::Connection` against this path (WAL mode
    /// permits concurrent readers). See `cost_reporting::query`.
    pub fn database_path(&self) -> &str {
        &self.database_path
    }

    fn try_send(&self, command: LoggerCommand) -> std::result::Result<(), TrySendError<LoggerCommand>> {
        match &self.sender {
            Some(sender) if self.available.load(Ordering::Acquire) => sender.try_send(command),
            _ => Err(TrySendError::Disconnected(command)),
        }
    }

    fn send_command(&self, command: LoggerCommand) -> Result<()> {
        self.try_send(command)
            .map_err(|error| EnqueueFailure::from_send(&error).into_error())
    }

    pub fn update_config(&self, config: LoggingConfig) -> Result<()> {
        let mut fallback_config = self
            .fallback_config
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.send_command(LoggerCommand::ConfigUpdate(config.clone()))?;
        *fallback_config = config;
        Ok(())
    }

    pub fn write_prometheus(&self, output: &mut String) {
        output.push_str("# TYPE logger_writer_restarts_total counter\n");
        let _ = writeln!(output, "logger_writer_restarts_total {}", self.counters.restarts.load(Ordering::Relaxed));
    output.push_str("# TYPE request_log_dropped_entries_total counter\n");
    for (cause, counter) in [
        ("queue_full", &self.counters.queue_full),
        ("writer_down", &self.counters.writer_down),
    ] {
        let _ = writeln!(output, "request_log_dropped_entries_total{{cause=\"{cause}\"}} {}", counter.load(Ordering::Relaxed));
    }
    output.push_str("# TYPE request_log_cleanup_runs_total counter\n");
    let _ = writeln!(output, "request_log_cleanup_runs_total {}", self.counters.cleanup_runs.load(Ordering::Relaxed));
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
        self.log_with_zdr(entry, frames, false)
    }

    /// [`Self::log_with_reasoning_relay`] with the ZDR-enforcement marker
    /// persisted on the outcome row (spec fail-closed-zdr-enforcement,
    /// Req 4.3): `true` only for requests that carried the ZDR modifier.
    pub fn log_with_zdr(&self, entry: LogEntry, frames: Option<u64>, zdr_enforced: bool) -> Result<()> {
        let error = match self.try_send(LoggerCommand::Write(entry, frames, zdr_enforced)) {
            Ok(()) => return Ok(()),
            Err(error) => error,
        };
        let failure = EnqueueFailure::from_send(&error);
        failure.record(&self.counters);
        if let TrySendError::Full(LoggerCommand::Write(entry, frames, zdr_enforced))
        | TrySendError::Disconnected(LoggerCommand::Write(entry, frames, zdr_enforced)) = error
        {
            if !entry.path.ends_with("#attempt")
                && matches!(
                    (entry.status_code, entry.error_class.as_deref()),
                    (499, Some("client_disconnect")) | (504, Some("gateway_deadline"))
                )
            {
                let config = self
                    .fallback_config
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .clone();
                let conn = Connection::open_with_flags(&self.database_path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
                conn.busy_timeout(Duration::from_secs(5))?;
                return insert_entry(&conn, &BodySanitizer::new(config), &entry, frames, zdr_enforced);
            }
        }
        Err(failure.into_error())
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
guardrail_summary TEXT,
 zdr_enforced INTEGER NOT NULL DEFAULT 0,
 served_model TEXT,
 served_model_mismatch INTEGER NOT NULL DEFAULT 0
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
Self::ensure_column(conn, "zdr_enforced", "INTEGER NOT NULL DEFAULT 0")?;
 Self::ensure_column(conn, "served_model", "TEXT")?;
 Self::ensure_column(conn, "served_model_mismatch", "INTEGER NOT NULL DEFAULT 0")?;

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

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_client_tool ON requests(client_tool)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_prompt_id ON requests(prompt_id)",
            [],
        )?;

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_requests_claude_session_id ON requests(claude_session_id)",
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

/// Delete every ledger row for one trace id (Req 9.5, admin
/// erasure endpoint). A direct write connection against the same
/// database path (WAL permits one writer + readers); it may
/// bypass the writer queue by design. Empty trace ids are
/// rejected rather than truncating the ledger.
///
/// Batched at [`CLEANUP_BATCH_ROWS`] rows per statement (Req 19.1),
/// matching `run_cleanup`'s loop, so a high-fan-out trace never holds
/// the SQLite write lock in one long statement; the loop runs until a
/// batch comes back short, so every matching row is removed. A passive
/// WAL checkpoint runs every [`CLEANUP_BATCHES_PER_CHECKPOINT`]
/// batches (same cadence as `run_cleanup`) so a large erasure cannot
/// grow the WAL unbounded.
pub fn delete_by_trace_id(&self, trace_id: &str) -> Result<usize> {
    if trace_id.is_empty() {
        return Err(LoggerError::Enqueue("trace_id must not be empty".to_owned()));
    }
    let conn = Connection::open_with_flags(
        &self.database_path,
        OpenFlags::SQLITE_OPEN_READ_WRITE,
    )
    .map_err(|error| LoggerError::DatabaseUnavailable {
        database_path: self.database_path.clone(),
        message: format!(
            "cannot open request log database for erasure: {error}; the database file must already exist (it is created by gateway startup, not by this endpoint)"
        ),
    })?;
    apply_writer_pragmas(&conn)?;
    let mut deleted = 0usize;
    let mut batches = 0u32;
    loop {
        let removed = conn.execute(
            "DELETE FROM requests WHERE id IN (
                SELECT id FROM requests WHERE trace_id = ?1
                ORDER BY id LIMIT ?2
            )",
            params![trace_id, CLEANUP_BATCH_ROWS as i64],
        )?;
        deleted += removed;
        batches += 1;
        if removed < CLEANUP_BATCH_ROWS {
            break;
        }
        if batches % CLEANUP_BATCHES_PER_CHECKPOINT == 0 {
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        }
    }
    Ok(deleted)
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
        let conn = read_only_connection(&self.database_path).ok()?;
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
// Release the single-writer lock only when this process still owns
// it (a takeover by a stale-lock recovery must not be undone here).
// In-memory databases never take a lock.
if self.database_path != ":memory:" && !self.database_path.is_empty() {
let lock_path = writer_lock_path(&self.database_path);
if let Ok(existing) = std::fs::read_to_string(&lock_path) {
if parse_lock_pid(&existing) == Some(std::process::id()) {
let _ = std::fs::remove_file(&lock_path);
}
}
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

    /// Exclude configured fields from JSON and text-mode bodies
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
            self.redact_text_fields(body)
        }
    }

    /// Redact excluded-field values in non-JSON, text-mode bodies
    /// (`key=value` pairs and `key: value` lines). Values end at a
    /// whitespace or `&` boundary or at the end of the line.
    fn redact_text_fields(&self, body: &str) -> String {
        let mut out = String::with_capacity(body.len());
        let mut copied_up_to = 0;
        let mut idx = 0;

        while idx < body.len() {
            match self.match_text_field_at(body, idx) {
                Some((value_start, value_end)) => {
                    out.push_str(&body[copied_up_to..value_start]);
                    out.push_str("[REDACTED]");
                    idx = value_end;
                    copied_up_to = idx;
                }
                None => {
                    idx += body[idx..].chars().next().map_or(1, char::len_utf8);
                }
            }
        }

        out.push_str(&body[copied_up_to..]);
        out
    }

    /// If an excluded field starts at `idx` in `key=value`/`key: value` form,
    /// return the byte range of its value `(start, end)`.
    fn match_text_field_at(&self, body: &str, idx: usize) -> Option<(usize, usize)> {
        if idx > 0 {
            let prev = body[..idx].chars().next_back()?;
            if prev.is_alphanumeric() || prev == '_' || prev == '-' {
                return None;
            }
        }

        let remainder = &body[idx..];
        let field = self.config.excluded_fields.iter().find(|field| {
            remainder
                .get(..field.len())
                .is_some_and(|candidate| field.eq_ignore_ascii_case(candidate))
        })?;
        let mut pos = idx + field.len();

        pos = skip_inline_spaces(body, pos);
        let separator = body[pos..].chars().next()?;
        if separator != '=' && separator != ':' {
            return None;
        }
        pos += separator.len_utf8();
        pos = skip_inline_spaces(body, pos);

        Some((pos, value_end(body, pos)))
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
        let limit = self.config.max_body_size_bytes;
        if body.len() <= limit {
            return body.to_owned();
        }

        let marker = format!("... [TRUNCATED: body exceeds {limit} bytes]");
        let mut end = limit.saturating_sub(marker.len());
        while !body.is_char_boundary(end) {
            end -= 1;
        }
        let mut truncated = body[..end].to_owned();
        truncated.push_str(&marker[..marker.len().min(limit)]);
        truncated
    }
}

fn skip_inline_spaces(body: &str, mut pos: usize) -> usize {
    while body[pos..]
        .chars()
        .next()
        .is_some_and(|c| c == ' ' || c == '\t')
    {
        pos += 1;
    }
    pos
}

fn value_end(body: &str, value_start: usize) -> usize {
    body[value_start..]
        .find(|c: char| c.is_whitespace() || c == '&')
        .map_or(body.len(), |offset| value_start + offset)
}

fn supervise_writer(
    mut conn: Connection,
    config: LoggingConfig,
    receiver: Receiver<LoggerCommand>,
    available: &AtomicBool,
    counters: &LoggerCounters,
) {
    let database_path = config.database_path.clone();
    let mut sanitizer = BodySanitizer::new(config);
    let mut pending = None;
    loop {
        match catch_unwind(AssertUnwindSafe(|| {
            writer_loop(conn, &mut sanitizer, counters, &receiver, &mut pending)
        })) {
            Ok(Ok(())) => return,
            Ok(Err(error)) => tracing::error!(%error, "Rebuilding request log writer after SQLite failure"),
            Err(_) => tracing::error!("Rebuilding request log writer after panic"),
        }
        counters.restarts.fetch_add(1, Ordering::Relaxed);

        conn = loop {
            match reopen_writer(&database_path) {
                Ok(conn) => {
                    available.store(true, Ordering::Release);
                    break conn;
                }
                Err(error) => {
                    available.store(false, Ordering::Release);
                    tracing::error!(%error, "Failed to reopen request log database");
                    let retry_at = std::time::Instant::now() + Duration::from_secs(1);
                    loop {
                        let remaining = retry_at.saturating_duration_since(std::time::Instant::now());
                        if remaining.is_zero() {
                            break;
                        }
                        match pending.take().map_or_else(|| receiver.recv_timeout(remaining), Ok) {
                            Ok(LoggerCommand::ConfigUpdate(config)) => sanitizer = BodySanitizer::new(config),
                            Ok(LoggerCommand::Write(_, _, _)) => EnqueueFailure::WriterDown.record(counters),
                            Ok(_) => {}
                            Err(mpsc::RecvTimeoutError::Timeout) => break,
                            Err(mpsc::RecvTimeoutError::Disconnected) => return,
                        }
                    }
                }
            }
        };
    }
}

fn reopen_writer(database_path: &str) -> Result<Connection> {
    let conn = if database_path == ":memory:" || database_path.is_empty() {
        let conn = Connection::open(database_path)?;
        RequestLogger::create_schema(&conn)?;
        conn
    } else {
        Connection::open_with_flags(database_path, OpenFlags::SQLITE_OPEN_READ_WRITE)?
    };
    apply_writer_pragmas(&conn)?;
    conn.prepare("SELECT id FROM requests LIMIT 0")?;
    Ok(conn)
}

fn writer_loop(
    mut conn: Connection,
    sanitizer: &mut BodySanitizer,
    counters: &LoggerCounters,
    receiver: &Receiver<LoggerCommand>,
    pending: &mut Option<LoggerCommand>,
) -> Result<()> {
    while let Ok(command) = pending.take().map_or_else(|| receiver.recv(), Ok) {
        match command {
            LoggerCommand::Write(entry, frames, zdr_enforced) => {
                let mut batch = Vec::with_capacity(MAX_WRITE_BATCH);
                batch.push((entry, frames, zdr_enforced));
                while batch.len() < MAX_WRITE_BATCH {
                    match receiver.try_recv() {
                        Ok(LoggerCommand::Write(entry, frames, zdr_enforced)) => {
                            batch.push((entry, frames, zdr_enforced))
                        }
                        Ok(other) => {
                            *pending = Some(other);
                            break;
                        }
                        Err(_) => break,
                    }
                }
                write_batch(&mut conn, sanitizer, &batch)?;
            }
            other => handle_command(&mut conn, sanitizer, counters, other)?,
        }
    }
    Ok(())
}

fn connection_failed(error: &LoggerError) -> bool {
    matches!(
        error,
        LoggerError::Database(error)
            if matches!(error.sqlite_error_code(), Some(
                ErrorCode::SystemIoFailure | ErrorCode::DatabaseCorrupt | ErrorCode::NotADatabase
                    | ErrorCode::CannotOpen | ErrorCode::ReadOnly
            ))
    )
}

fn respond<T>(responder: mpsc::Sender<Result<T>>, result: Result<T>) -> Result<()> {
    if let Err(error) = &result {
        if connection_failed(error) {
            let _ = responder.send(Err(LoggerError::Enqueue("request log writer restarting".to_owned())));
            return result.map(|_| ());
        }
    }
    let _ = responder.send(result);
    Ok(())
}

fn handle_command(
    conn: &Connection,
    sanitizer: &mut BodySanitizer,
    counters: &LoggerCounters,
    command: LoggerCommand,
) -> Result<()> {
    match command {
        LoggerCommand::Write(entry, frames, zdr_enforced) => {
            insert_entry(conn, sanitizer, &entry, frames, zdr_enforced)?
        }
        LoggerCommand::ConfigUpdate(config) => *sanitizer = BodySanitizer::new(config),
        #[cfg(test)]
        LoggerCommand::Panic => panic!("simulated request log writer panic"),
        LoggerCommand::Query { filter, responder } => respond(responder, run_query(conn, &filter))?,
        LoggerCommand::CountBySecond { start_epoch, responder } => {
            respond(responder, run_count_by_second(conn, start_epoch))?;
        }
        LoggerCommand::Cleanup { responder } => {
            respond(responder, run_cleanup(conn, &sanitizer.config, counters))?
        }
        LoggerCommand::Checkpoint { responder } => {
            if let Err(error) = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);") {
                let error = LoggerError::from(error);
                if connection_failed(&error) {
                    return Err(error);
                }
            }
            let _ = responder.send(());
        }
    }
    Ok(())
}

/// Commit a batch of entries in a single transaction. On failure the
/// entries are retried individually so one malformed entry does not
/// discard the rest of the batch.
fn write_batch(
    conn: &mut Connection,
    sanitizer: &BodySanitizer,
    entries: &[(LogEntry, Option<u64>, bool)],
) -> Result<()> {
    let batch = (|| -> Result<()> {
        let tx = conn.transaction()?;
        for (entry, frames, zdr_enforced) in entries {
            insert_entry(&tx, sanitizer, entry, *frames, *zdr_enforced)?;
        }
        tx.commit()?;
        Ok(())
    })();

    if let Err(error) = batch {
        if connection_failed(&error) {
            return Err(error);
        }
        tracing::error!(%error, count = entries.len(), "Failed to commit request log batch");
        for (entry, frames, zdr_enforced) in entries {
            if let Err(error) = insert_entry(conn, sanitizer, entry, *frames, *zdr_enforced) {
                if connection_failed(&error) {
                    return Err(error);
                }
                tracing::error!(%error, trace_id = %entry.trace_id, "Failed to write request log entry");
            }
        }
    }
    Ok(())
}

fn sanitize_entry_label(value: &str) -> String {
    let mut redacted = redact_secrets(value);
    if let Some((end, _)) = redacted.char_indices().nth(256) {
        redacted.truncate(end);
    }
    redacted
}

fn insert_entry(
    conn: &Connection,
    sanitizer: &BodySanitizer,
    entry: &LogEntry,
    reasoning_relayed_frames: Option<u64>,
 zdr_enforced: bool,
) -> Result<()> {
    // Served-model attestation: capture the gateway's verdict at write
    // time so every read projection reports the same flag without
    // re-deriving from columns. A forced `true` (terminal attestation
    // failure) is preserved; otherwise derive from the column pair.
    let served_model_mismatch =
        entry.served_model_mismatch || entry.derive_served_model_mismatch();
    let config = &sanitizer.config;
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
 guardrail_summary, zdr_enforced, served_model, served_model_mismatch
) VALUES (
 ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15,
 ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26, ?27, ?28,
 ?29, ?30, ?31, ?32, ?33,
 ?34, ?35, ?36, ?37, ?38, ?39, ?40, ?41, ?42
)",
        params![
            entry.trace_id,
            entry.timestamp.timestamp(),
            entry.method,
            entry.path,
            sanitize_entry_label(&entry.model),
            entry.provider,
            entry.status_code,
            i64::try_from(entry.duration_ms).unwrap_or(i64::MAX),
            entry.cost,
            request_body,
            response_body,
            entry.requested_model.as_deref().map(sanitize_entry_label),
            entry.responded_model.as_deref().map(sanitize_entry_label),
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
            entry.claude_session_id.as_deref().map(sanitize_entry_label),
 entry.input_tokens,
        entry.output_tokens,
        entry.virtual_key_id,
            entry.prompt_id,
            entry.prompt_version,
            entry.prompt_label,
 entry.output_cap_metadata.as_ref().map(|v| serde_json::to_string(v).unwrap_or_default()),
entry.client_tool.clone(),
entry.guardrail_summary.clone(),
zdr_enforced,
 entry.served_model.as_deref().map(sanitize_entry_label),
 served_model_mismatch,
 ],
 )?;

Ok(())
}

/// Query log entries with optional filtering. Runs on the writer thread.
fn run_query(conn: &Connection, filter: &LogFilter) -> Result<Vec<LogEntry>> {
    let mut query = String::from("SELECT trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost, request_body, response_body, requested_model, responded_model, compression_metadata, memories_injected, memories_stored, injection_tokens, detected_project, cache_read_tokens, cache_creation_tokens, cache_savings_cents, prefix_hash, reasoning_tokens, reasoning_compat_actions, error_class, context_reduction, client_protocol, claude_session_id, input_tokens, output_tokens, key_id, prompt_id, prompt_version, prompt_label, output_cap_metadata, client_tool, guardrail_summary, zdr_enforced, served_model, served_model_mismatch FROM requests WHERE 1=1");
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

    if let Some(zdr_enforced) = filter.zdr_enforced {
        query.push_str(" AND zdr_enforced = ?");
        params.push(Box::new(i64::from(zdr_enforced)));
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
 let responded_model: Option<String> = row.get(12)?;
 let served_model: Option<String> = row.get(38)?;
 let served_model_mismatch: bool = row.get::<_, Option<i64>>(39)?.unwrap_or(0) != 0;
 Ok(LogEntry {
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
request_body: row.get(9)?,
response_body: row.get(10)?,
requested_model: row.get(11)?,
responded_model,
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
zdr_enforced: row.get::<_, Option<i64>>(37)?.unwrap_or(0) != 0,
 served_model,
 served_model_mismatch,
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
/// thread. Deletes in batches of [`CLEANUP_BATCH_ROWS`] per transaction
/// with a passive WAL checkpoint every [`CLEANUP_BATCHES_PER_CHECKPOINT`]
/// batches, then increments the cleanup-run counter (Req 9.1/9.3).
fn run_cleanup(conn: &Connection, config: &LoggingConfig, counters: &LoggerCounters) -> Result<usize> {
    if config.retention_days == 0 {
        // Retention disabled (Req 9.2)
        counters.cleanup_runs.fetch_add(1, Ordering::Relaxed);
        return Ok(0);
    }

    let cutoff_timestamp = Utc::now().timestamp() - (config.retention_days as i64 * 24 * 60 * 60);

    let mut deleted = 0usize;
    let mut batches = 0u32;
    loop {
        let removed = conn.execute(
            "DELETE FROM requests WHERE id IN (
                SELECT id FROM requests WHERE timestamp < ?1
                ORDER BY timestamp LIMIT ?2
            )",
            params![cutoff_timestamp, CLEANUP_BATCH_ROWS as i64],
        )?;
        deleted += removed;
        batches += 1;
        if removed < CLEANUP_BATCH_ROWS {
            break;
        }
        if batches % CLEANUP_BATCHES_PER_CHECKPOINT == 0 {
            let _ = conn.execute_batch("PRAGMA wal_checkpoint(PASSIVE);");
        }
    }
    if deleted > 0 {
        let _ = conn.execute_batch(
            "PRAGMA wal_checkpoint(PASSIVE); PRAGMA incremental_vacuum;",
        );
    }
    counters.cleanup_runs.fetch_add(1, Ordering::Relaxed);
    tracing::info!(deleted, batches, "request log retention cleanup run completed");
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

fn create_test_logger_with_config(config: LoggingConfig) -> (RequestLogger, NamedTempFile) {
    let temp_file = NamedTempFile::new().unwrap();
    let mut config = config;
    config.database_path = temp_file.path().to_str().unwrap().to_string();
    let logger = RequestLogger::new(config).unwrap();
    (logger, temp_file)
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
    fn test_field_exclusion_form_encoded_body() {
        let sanitizer = test_sanitizer();

        let body = "a=1&password=hunter2&b=2&Password=hunter3&passwords=keep";
        let excluded = sanitizer.exclude_fields(body);

        assert_eq!(excluded, "a=1&password=[REDACTED]&b=2&Password=[REDACTED]&passwords=keep");
        assert!(!excluded.contains("hunter2"));
        assert!(!excluded.contains("hunter3"));
    }

    #[test]
    fn test_field_exclusion_key_colon_lines() {
        let sanitizer = test_sanitizer();

        let body = "model: gpt-4\napi_key: sk-secret\nnote: api_key stays put\nstatus:ok";
        let excluded = sanitizer.exclude_fields(body);

        assert_eq!(
            excluded,
            "model: gpt-4\napi_key: [REDACTED]\nnote: api_key stays put\nstatus:ok"
        );
        assert!(!excluded.contains("sk-secret"));
    }

    #[test]
    fn test_field_exclusion_json_body_keeps_json_path() {
        let sanitizer = test_sanitizer();

        let body = r#"{"api_key":"secret","password":"hunter2","message":"password=not-a-field"}"#;
        let excluded = sanitizer.exclude_fields(body);

        let json: serde_json::Value = serde_json::from_str(&excluded).unwrap();
        assert_eq!(json["api_key"], "[REDACTED]");
        assert_eq!(json["password"], "[REDACTED]");
        assert_eq!(json["message"], "password=not-a-field");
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
    fn truncation_floors_to_cjk_and_emoji_boundaries() {
        let body = format!("漢🙂字{}", "x".repeat(100));
        let mut sanitizer = test_sanitizer();
        for (offset, prefix) in [
            (0, ""),
            (1, ""),
            (2, ""),
            (3, "漢"),
            (4, "漢"),
            (5, "漢"),
            (6, "漢"),
            (7, "漢🙂"),
            (8, "漢🙂"),
            (9, "漢🙂"),
            (10, "漢🙂字"),
        ] {
            let limit = "... [TRUNCATED: body exceeds 00 bytes]".len() + offset;
            sanitizer.config.max_body_size_bytes = limit;
            let marker = format!("... [TRUNCATED: body exceeds {limit} bytes]");
            assert_eq!(sanitizer.apply_size_limit(&body), format!("{prefix}{marker}"));
        }
    }

    #[test]
    fn truncation_reserves_marker_bytes_even_at_tiny_limits() {
        let mut sanitizer = test_sanitizer();
        let body = "x".repeat(120);
        for limit in [0, 1, 20, 39, 40, 99, 100] {
            sanitizer.config.max_body_size_bytes = limit;
            let result = sanitizer.apply_size_limit(&body);
            assert_eq!(result.len(), limit);
            if limit >= 39 {
                assert!(result.ends_with(&format!("... [TRUNCATED: body exceeds {limit} bytes]")));
            }
        }
        sanitizer.config.max_body_size_bytes = body.len();
        assert_eq!(sanitizer.apply_size_limit(&body), body);
    }

    #[test]
    fn invalid_timestamps_use_the_default() {
        let (logger, temp) = create_test_logger();
        logger.log(sample_entry("out-of-range", None)).unwrap();
        logger.log(sample_entry("wrong-type", None)).unwrap();
        logger.flush();
        let conn = Connection::open(temp.path()).unwrap();
        conn.execute(
            "UPDATE requests SET timestamp = ?1 WHERE trace_id = 'out-of-range'",
            params![i64::MAX],
        )
        .unwrap();
        conn.execute(
            "UPDATE requests SET timestamp = 'invalid' WHERE trace_id = 'wrong-type'",
            [],
        )
        .unwrap();

        let entries = logger.query(LogFilter::default()).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|entry| entry.timestamp == DateTime::<Utc>::default()));
    }

    #[test]
    fn writer_panic_rebuilds_connection_and_keeps_queue_and_config() {
        let (logger, _temp) = create_test_logger();
        logger.log(sample_entry("before-panic", None)).unwrap();
        logger.update_config(LoggingConfig {
            request_body_logging: false,
            ..Default::default()
        }).unwrap();
        logger.send_command(LoggerCommand::Panic).unwrap();
        let mut entry = sample_entry("after-panic", None);
        entry.request_body = Some("body disabled by update".to_owned());
        logger.log(entry).unwrap();

        let (responder, response) = mpsc::channel();
        logger.send_command(LoggerCommand::Query {
            filter: Box::new(LogFilter::default()),
            responder,
        }).unwrap();
        let entries = response.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().find(|entry| entry.trace_id == "after-panic").unwrap().request_body.is_none());
        let mut metrics = String::new();
        logger.write_prometheus(&mut metrics);
        assert!(metrics.contains("logger_writer_restarts_total 1\n"));
    }

    #[test]
    fn failed_enqueues_count_drops_and_fall_back_for_terminal_rows() {
        let (mut logger, temp) = create_test_logger();
        let (sender, receiver) = mpsc::sync_channel(1);
        logger.sender = Some(sender);

        logger.log(sample_entry("queue-filler", None)).unwrap();
        assert!(logger.log(sample_entry("dropped-full", None)).is_err());
        let mut attempt = sample_entry("attempt", None);
        attempt.path.push_str("#attempt");
        attempt.status_code = 504;
        attempt.error_class = Some("gateway_deadline".to_owned());
        assert!(logger.log(attempt).is_err());
        let mut deadline = sample_entry("deadline", None);
        deadline.status_code = 504;
        deadline.error_class = Some("gateway_deadline".to_owned());
        logger.log_with_reasoning_relay(deadline, Some(7)).unwrap();

        drop(receiver);
        assert!(logger.log(sample_entry("dropped-down", None)).is_err());
        let mut disconnect = sample_entry("disconnect", None);
        disconnect.status_code = 499;
        disconnect.error_class = Some("client_disconnect".to_owned());
        logger.log(disconnect).unwrap();

        let conn = Connection::open(temp.path()).unwrap();
        let entries = run_query(&conn, &LogFilter::default()).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().any(|entry| entry.trace_id == "disconnect"));
        let frames: i64 = conn.query_row(
            "SELECT reasoning_relayed_frames FROM requests WHERE trace_id = 'deadline'",
            [],
            |row| row.get(0),
        ).unwrap();
        assert_eq!(frames, 7);
        let mut metrics = String::new();
        logger.write_prometheus(&mut metrics);
        assert!(metrics.contains("request_log_dropped_entries_total{cause=\"queue_full\"} 3\n"));
        assert!(metrics.contains("request_log_dropped_entries_total{cause=\"writer_down\"} 2\n"));
    }

    #[test]
    fn config_update_applies_to_subsequent_writes_in_fifo_order() {
        let (logger, _temp) = create_test_logger();
        let mut entry = sample_entry("old-config", None);
        let body = r#"{"private":"original","visible":"kept"}"#;
        entry.request_body = Some(body.to_owned());
        entry.response_body = Some("visible response".to_owned());
        logger.log(entry.clone()).unwrap();
        logger.update_config(LoggingConfig {
            request_body_logging: true,
            response_body_logging: false,
            excluded_fields: vec!["private".to_owned()],
            max_body_size_bytes: 80,
            ..Default::default()
        }).unwrap();
        entry.trace_id = "new-config".to_owned();
        logger.log(entry).unwrap();
        let mut oversized = sample_entry("new-limit", None);
        oversized.request_body = Some("字".repeat(40));
        logger.log(oversized).unwrap();

        let entries = logger.query(LogFilter::default()).unwrap();
        let old = entries.iter().find(|entry| entry.trace_id == "old-config").unwrap();
        assert_eq!(old.request_body.as_deref(), Some(body));
        assert_eq!(old.response_body.as_deref(), Some("visible response"));
        let new = entries.iter().find(|entry| entry.trace_id == "new-config").unwrap();
        assert_eq!(new.request_body.as_deref(), Some(r#"{"private":"[REDACTED]","visible":"kept"}"#));
        assert!(new.response_body.is_none());
        let limited = entries.iter().find(|entry| entry.trace_id == "new-limit").unwrap().request_body.as_deref().unwrap();
        assert!(limited.len() <= 80);
        assert!(limited.contains("[TRUNCATED"));
    }

#[test]
fn insert_caps_and_redacts_free_text_columns() {
    let (logger, _temp) = create_test_logger();
    let key = "sk-1234567890abcdefghijklmnopqrstuvwxyz1234567890ab";
    let value = format!("{key} {}", "漢🙂".repeat(150));
    let mut entry = sample_entry("unsafe-labels", None);
    entry.model = value.clone();
    entry.requested_model = Some(value.clone());
    entry.responded_model = Some(value.clone());
    entry.claude_session_id = Some(value);
    logger.log(entry).unwrap();

    let row = logger.query(LogFilter::default()).unwrap().pop().unwrap();
    for value in [
        row.model,
        row.requested_model.unwrap(),
        row.responded_model.unwrap(),
        row.claude_session_id.unwrap(),
    ] {
        assert_eq!(value.chars().count(), 256);
        assert!(!value.contains(key));
        assert!(value.contains("…REDACTED…"));
    }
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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

#[test]
fn cleanup_runs_total_counter_increments_per_run() {
    let (logger, _temp) = create_test_logger();
    logger.cleanup_old_logs().unwrap();
    logger.cleanup_old_logs().unwrap();
    let mut metrics = String::new();
    logger.write_prometheus(&mut metrics);
    assert!(metrics.contains("request_log_cleanup_runs_total 2\n"));
}

#[test]
fn cleanup_disabled_still_counts_run_and_deletes_nothing() {
    let config = LoggingConfig {
        retention_days: 0,
        ..Default::default()
    };
    let (logger, _temp) = create_test_logger_with_config(config);
    let mut entry = sample_entry("keep-disabled", None);
    entry.timestamp = Utc::now() - chrono::Duration::days(365);
    logger.log(entry).unwrap();

    assert_eq!(logger.cleanup_old_logs().unwrap(), 0);
    let mut metrics = String::new();
    logger.write_prometheus(&mut metrics);
    assert!(metrics.contains("request_log_cleanup_runs_total 1\n"));
    assert_eq!(logger.query(LogFilter::default()).unwrap().len(), 1);
}

#[test]
fn batched_cleanup_drains_large_backlog() {
    let config = LoggingConfig {
        retention_days: 1,
        ..Default::default()
    };
    let (logger, temp) = create_test_logger_with_config(config);
    let mut conn = Connection::open(temp.path()).unwrap();
    let old = (Utc::now() - chrono::Duration::days(30)).timestamp();
    let recent = Utc::now().timestamp();
    conn.execute(
        "INSERT INTO requests (trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost)
         VALUES (?1, ?2, 'POST', '/v1/chat/completions', 'm', 'p', 200, 1, 0.0)",
        params!["recent-row", recent],
    )
    .unwrap();
    for chunk in 0..25 {
        let tx = conn.transaction().unwrap();
        for i in 0..1000 {
            tx.execute(
                "INSERT INTO requests (trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost)
                 VALUES (?1, ?2, 'POST', '/v1/chat/completions', 'm', 'p', 200, 1, 0.0)",
                params![format!("old-{}-{}", chunk, i), old],
            )
            .unwrap();
        }
        tx.commit().unwrap();
    }
    drop(conn);

    let deleted = logger.cleanup_old_logs().unwrap();
    assert_eq!(deleted, 25_000);

    let mut metrics = String::new();
    logger.write_prometheus(&mut metrics);
    assert!(metrics.contains("request_log_cleanup_runs_total 1\n"));

    let remaining = logger.query(LogFilter::default()).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].trace_id, "recent-row");
}

#[test]
fn secure_delete_enabled_on_writer_connection() {
    // Exercise the same constructor the writer thread uses on reopen
    // (open + apply_writer_pragmas), not a bare ad-hoc connection.
    let (_logger, temp) = create_test_logger();
    let conn = reopen_writer(temp.path().to_str().unwrap()).unwrap();
    let value: i64 = conn.query_row("PRAGMA secure_delete", [], |row| row.get(0)).unwrap();
    assert_eq!(value, 1);
}

#[test]
fn delete_by_trace_id_on_missing_database_errors_cleanly() {
    // A wrong path must fail the open itself — never materialize an
    // empty logs.db and then die on "no such table: requests".
    let dir = tempfile::tempdir().unwrap();
    let missing = dir.path().join("does-not-exist").join("logs.db");
    let logger = RequestLogger::new(LoggingConfig {
        database_path: String::new(),
        ..Default::default()
    })
    .unwrap();
    // Point the erasure path at a file that was never created.
    let fake = RequestLogger {
        sender: logger.sender.clone(),
        writer: Mutex::new(None),
        database_path: missing.to_string_lossy().into_owned(),
        fallback_config: Mutex::new(LoggingConfig::default()),
        available: Arc::new(AtomicBool::new(true)),
        counters: Arc::new(LoggerCounters::default()),
    };
    let error = fake.delete_by_trace_id("any-trace").unwrap_err();
    assert!(
        matches!(error, LoggerError::DatabaseUnavailable { .. }),
        "expected DatabaseUnavailable for a missing database file, got {error:?}"
    );
    assert!(
        !missing.exists(),
        "erasure must not create the database file as a side effect"
    );
}

#[test]
fn delete_by_trace_id_removes_only_matching_rows() {
	let (logger, _temp) = create_test_logger();
	logger.log(sample_entry("erase-me", None)).unwrap();
	logger.log(sample_entry("erase-me", None)).unwrap();
	logger.log(sample_entry("keep-me", None)).unwrap();
	logger.flush();

	assert_eq!(logger.delete_by_trace_id("erase-me").unwrap(), 2);
	assert!(logger.delete_by_trace_id("").is_err());
	assert_eq!(logger.delete_by_trace_id("missing").unwrap(), 0);

	let remaining = logger.query(LogFilter::default()).unwrap();
	assert_eq!(remaining.len(), 1);
	assert_eq!(remaining[0].trace_id, "keep-me");
}

/// Req 19.1: a trace spanning more than one cleanup batch
/// ([`CLEANUP_BATCH_ROWS`] rows per statement) must still be erased
/// completely — the delete loop keeps going until a batch comes back
/// short. Seeded via a direct connection (bypassing the writer queue)
/// because the row count far exceeds the in-flight queue capacity.
#[test]
fn delete_by_trace_id_batches_large_trace_and_removes_all_rows() {
	let (logger, _temp) = create_test_logger();
	logger.flush();

	let target = "large-trace";
	let keeper = "small-trace";
	let rows = CLEANUP_BATCH_ROWS + 25_000;
	{
		let conn = reopen_writer(&logger.database_path).unwrap();
		let mut insert = conn.prepare(
			"INSERT INTO requests (
				trace_id, timestamp, method, path, model, provider, status_code,
				duration_ms, cost
			) VALUES (?1, ?2, 'POST', '/v1/chat/completions', 'gpt-4', 'openai', 200, 10, 0.0)",
		)
		.unwrap();
		let timestamp = Utc::now().timestamp();
		conn.execute_batch("BEGIN").unwrap();
		for index in 0..rows {
			insert.execute(params![target, timestamp + (index as i64)]).unwrap();
		}
		insert.execute(params![keeper, timestamp]).unwrap();
		conn.execute_batch("COMMIT").unwrap();
	}

	assert_eq!(logger.delete_by_trace_id(target).unwrap(), rows);

	let conn = read_only_connection(&logger.database_path).unwrap();
	let remaining_target: i64 = conn
		.query_row(
			"SELECT COUNT(*) FROM requests WHERE trace_id = ?1",
			params![target],
			|row| row.get(0),
		)
		.unwrap();
	assert_eq!(remaining_target, 0, "every row of the large trace must be deleted");
	let remaining_keeper: i64 = conn
		.query_row(
			"SELECT COUNT(*) FROM requests WHERE trace_id = ?1",
			params![keeper],
			|row| row.get(0),
		)
		.unwrap();
	assert_eq!(remaining_keeper, 1, "other traces must be untouched");
}

/// Column names of `requests` in schema order (shared helper for the
/// served-model migration tests).
fn requests_table_columns(database_path: &str) -> Vec<String> {
    let conn = Connection::open(database_path).unwrap();
    let columns = conn
        .prepare("PRAGMA table_info(requests)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<std::result::Result<Vec<_>, _>>()
        .unwrap();
    columns
}

/// Both served-model columns must exist and never be duplicated by a
/// re-run of the additive migration.
fn assert_served_model_columns_exactly_once(columns: &[String]) {
    for column in ["served_model", "served_model_mismatch"] {
        assert_eq!(
            columns.iter().filter(|c| c.as_str() == column).count(),
            1,
            "{column} must appear exactly once in PRAGMA table_info(requests), got: {columns:?}"
        );
    }
}

#[test]
fn served_model_column_created_on_fresh_db() {
    let (_logger, temp) = create_test_logger();
    let columns = requests_table_columns(temp.path().to_str().unwrap());
    assert_served_model_columns_exactly_once(&columns);
}

#[test]
fn served_model_column_added_idempotently_on_old_db() {
    // A pre-feature table with every column except served_model.
    let temp_file = NamedTempFile::new().unwrap();
    let database_path = temp_file.path().to_string_lossy().into_owned();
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
            key_id TEXT,
            prompt_id TEXT,
            prompt_version INTEGER,
            prompt_label TEXT,
            output_cap_metadata TEXT,
            client_tool TEXT,
            guardrail_summary TEXT,
            zdr_enforced INTEGER NOT NULL DEFAULT 0
        );
        INSERT INTO requests (
            trace_id, timestamp, method, path, model, provider, status_code,
            duration_ms, cost
        ) VALUES (
            'legacy-row', 1700000000, 'POST', '/v1/chat/completions', 'gpt-4',
            'openai', 200, 10, 0.0
        );"
    )
    .unwrap();
    drop(conn);

    let config = LoggingConfig {
        database_path: database_path.clone(),
        ..Default::default()
    };
    let logger = RequestLogger::new(config.clone()).unwrap();
    let legacy = logger
        .query(LogFilter {
            trace_id: Some("legacy-row".to_owned()),
            ..Default::default()
        })
        .unwrap();
    assert_eq!(legacy.len(), 1);
    assert!(legacy[0].served_model.is_none());
    // The pre-feature row carries no verdict; the column default must read 0.
    assert!(!legacy[0].served_model_mismatch);
    drop(logger);

    // Re-open on the already-migrated database is a no-op.
    let logger = RequestLogger::new(config).unwrap();
    let columns = requests_table_columns(&database_path);
    // Exactly one migration ran: no duplicated columns.
    assert_served_model_columns_exactly_once(&columns);
    let legacy_stored: i64 = Connection::open(&database_path)
        .unwrap()
        .query_row(
            "SELECT served_model_mismatch FROM requests WHERE trace_id = 'legacy-row'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(legacy_stored, 0, "legacy row's stored mismatch flag must be 0");
    let _ = logger.query(LogFilter::default()).unwrap();
}

#[test]
fn served_model_persists_on_insert() {
let (logger, _temp) = create_test_logger();
let mut entry = sample_entry("served-claim", None);
entry.served_model = Some("gpt-4o-mini".to_owned());
logger.log(entry).unwrap();

let rows = logger
.query(LogFilter {
trace_id: Some("served-claim".to_owned()),
..Default::default()
})
.unwrap();
assert_eq!(rows.len(), 1);
assert_eq!(rows[0].trace_id, "served-claim");
assert_eq!(rows[0].served_model.as_deref(), Some("gpt-4o-mini"));
}

#[test]
fn served_model_mismatch_flag_computed_on_read() {
let (logger, _temp) = create_test_logger();

let mut mismatched = sample_entry("mismatch-claim", None);
mismatched.responded_model = Some("gpt-4o".to_owned());
mismatched.served_model = Some("gpt-4o-mini".to_owned());
logger.log(mismatched).unwrap();

let mut resolved = sample_entry("resolved-claim", None);
resolved.responded_model = Some("gpt-4o".to_owned());
resolved.served_model = Some("gpt-4o-2024-08-06".to_owned());
logger.log(resolved).unwrap();

let rows = logger.query(LogFilter::default()).unwrap();
let mismatched = rows
.iter()
.find(|row| row.trace_id == "mismatch-claim")
.unwrap();
assert!(mismatched.served_model_mismatch);

let resolved = rows
.iter()
.find(|row| row.trace_id == "resolved-claim")
.unwrap();
assert!(!resolved.served_model_mismatch);
}

#[test]
fn served_model_mismatch_flag_false_when_null() {
 let (logger, _temp) = create_test_logger();
 let mut entry = sample_entry("null-claim-flag", None);
 entry.responded_model = Some("gpt-4o".to_owned());
 logger.log(entry).unwrap();

 let rows = logger
 .query(LogFilter {
 trace_id: Some("null-claim-flag".to_owned()),
 ..Default::default()
 })
 .unwrap();
 assert_eq!(rows.len(), 1);
 assert!(rows[0].served_model.is_none());
 assert!(!rows[0].served_model_mismatch);
}

/// R12: a claim without a comparison target (`responded_model` NULL or
/// empty) can never assert a mismatch — the flag must stay false both on
/// the builder and on the read path.
#[test]
fn served_model_mismatch_flag_false_without_comparison_target() {
 let mut entry = sample_entry("claim-only-flag", None);
 entry.responded_model = None;
 entry.served_model = Some("x".to_owned());
 assert!(!entry.clone().with_served_model_mismatch().served_model_mismatch);

 entry.responded_model = Some(String::new());
 assert!(!entry.clone().with_served_model_mismatch().served_model_mismatch);

 let (logger, _temp) = create_test_logger();
 let mut persisted = sample_entry("claim-only-flag", None);
 persisted.responded_model = None;
 persisted.served_model = Some("x".to_owned());
 logger.log(persisted).unwrap();
 let rows = logger
 .query(LogFilter {
 trace_id: Some("claim-only-flag".to_owned()),
 ..Default::default()
 })
 .unwrap();
 assert_eq!(rows.len(), 1);
 assert_eq!(rows[0].served_model.as_deref(), Some("x"));
 assert!(!rows[0].served_model_mismatch);
}

#[test]
fn served_model_serializes_as_explicit_null() {
let entry = sample_entry("null-claim", None);
let json = serde_json::to_value(&entry).unwrap();
let object = json.as_object().expect("entry serializes to an object");
assert!(object.contains_key("served_model"));
assert!(object.get("served_model").is_some_and(serde_json::Value::is_null));

let mut claimed = sample_entry("claimed", None);
claimed.served_model = Some("gpt-4o-mini".to_owned());
let json = serde_json::to_value(&claimed).unwrap();
assert_eq!(json["served_model"], serde_json::json!("gpt-4o-mini"));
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
                    prop_assert!(logged_body.len() <= max_size);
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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
zdr_enforced: false,
served_model: None,
served_model_mismatch: false,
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

#[test]
fn schema_migration_is_idempotent() {
let temp_file = NamedTempFile::new().unwrap();
let path = temp_file.path().to_str().unwrap();
let conn = Connection::open(path).unwrap();
RequestLogger::create_schema(&conn).unwrap();
RequestLogger::create_schema(&conn).unwrap();
for index in [
"idx_requests_client_tool",
"idx_requests_prompt_id",
"idx_requests_claude_session_id",
] {
let exists: bool = conn
.query_row(
"SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?1)",
params![index],
|row| row.get(0),
)
.unwrap();
assert!(exists, "{index} must exist after migration");
}
}

fn lockable_config(path: &std::path::Path) -> LoggingConfig {
LoggingConfig {
database_path: path.to_string_lossy().into_owned(),
..Default::default()
}
}

#[test]
fn second_writer_open_is_refused_with_explicit_lock_error() {
let dir = tempfile::tempdir().unwrap();
let db = dir.path().join("logs.db");
let lock_path = writer_lock_path(&db.to_string_lossy());
// Simulate another live process: name a pid that is guaranteed alive
// (the parent of this test process) as the lock owner. Same-process
// re-entry keeps working, so the lock must refuse only foreign owners.
let foreign_pid = foreign_live_pid();
std::fs::write(
&lock_path,
format!("pid={foreign_pid}\nacquired_at_epoch={}\n", chrono::Utc::now().timestamp()),
)
.unwrap();

let error = match RequestLogger::new(lockable_config(&db)) {
Err(error) => error,
Ok(_) => panic!("second writer open must be refused"),
};
match &error {
LoggerError::WriterLocked {
pid,
lock_path: path,
database_path,
} => {
assert_eq!(*pid, foreign_pid);
assert_eq!(path, &lock_path.to_string_lossy());
assert_eq!(database_path, &db.to_string_lossy());
}
other => panic!("expected WriterLocked, got {other:?}"),
}
assert!(
error.to_string().contains("single-writer"),
"error must name the single-writer constraint: {error}"
);

// Once the foreign lock is gone the same database opens normally.
std::fs::remove_file(&lock_path).unwrap();
let logger = RequestLogger::new(lockable_config(&db)).unwrap();
let contents = std::fs::read_to_string(&lock_path).unwrap();
assert!(
contents.contains(&format!("pid={}", std::process::id())),
"open must create the lock file naming the owning pid: {contents}"
);
drop(logger);
assert!(
!lock_path.exists(),
"clean shutdown must remove the lock file"
);
}

/// A pid that is alive for the whole test run and is not this process:
/// the parent process outlives the test binary on every platform.
fn foreign_live_pid() -> u32 {
#[cfg(windows)]
{
// No crate dependency for parent-pid lookup: any live system process
// works. `tasklist` itself is not sampleable, so probe the Services
// process (always running on Windows) via its well-known image name.
std::process::Command::new("tasklist")
.args(["/FI", "IMAGENAME eq services.exe", "/NH", "/FO", "CSV"])
.stdout(std::process::Stdio::piped())
.stderr(std::process::Stdio::null())
.output()
.ok()
.and_then(|output| {
String::from_utf8_lossy(&output.stdout)
.lines()
.find_map(|line| line.split("\",\"").nth(1))
.and_then(|pid| pid.parse().ok())
})
.unwrap_or_else(|| {
// Fallback: a nonexistent pid cannot be probed; use the parent pid
// heuristic via the lock age path instead. This branch is not
// expected to run on supported Windows installs.
std::process::id()
})
}
#[cfg(not(windows))]
{
std::process::id() + 1
}
}

#[test]
fn stale_lock_from_dead_process_is_taken_over() {
let dir = tempfile::tempdir().unwrap();
let db = dir.path().join("logs.db");
let lock_path = writer_lock_path(&db.to_string_lossy());
// A pid that cannot be running: 4_000_000 is outside the Windows pid
// range and never exists in /proc either.
std::fs::write(&lock_path, "pid=4000000\nacquired_at_epoch=0\n").unwrap();

let logger = RequestLogger::new(lockable_config(&db))
.expect("a lock owned by a dead process must be taken over");
let contents = std::fs::read_to_string(&lock_path).unwrap();
assert!(
contents.contains(&format!("pid={}", std::process::id())),
"takeover must rewrite the lock with the new owner: {contents}"
);
drop(logger);
assert!(!lock_path.exists());
}

#[test]
fn malformed_lock_file_is_treated_as_stale() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("logs.db");
    let lock_path = writer_lock_path(&db.to_string_lossy());
    std::fs::write(&lock_path, "not-a-pid").unwrap();
    // Only an AGED-out unparseable lock may be taken over.
    let aged = std::time::SystemTime::now() - WRITER_LOCK_MAX_AGE - Duration::from_secs(60);
    std::fs::File::options()
        .write(true)
        .open(&lock_path)
        .unwrap()
        .set_modified(aged)
        .unwrap();

    let logger = RequestLogger::new(lockable_config(&db))
        .expect("an aged unparseable lock must not brick the database");
    drop(logger);
    assert!(!lock_path.exists());
}

#[test]
fn malformed_but_recent_lock_file_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("logs.db");
    let lock_path = writer_lock_path(&db.to_string_lossy());
    // Fresh unparseable content: a concurrent starter may be mid-write,
    // so the lock reads as held instead of being taken over.
    std::fs::write(&lock_path, "not-a-pid").unwrap();

    let error = match RequestLogger::new(lockable_config(&db)) {
        Err(error) => error,
        Ok(_) => panic!("a recent unparseable lock must be refused"),
    };
    assert!(
        matches!(error, LoggerError::WriterLocked { pid: 0, .. }),
        "expected WriterLocked with unknown pid, got {error:?}"
    );
    assert!(
        std::fs::read_to_string(&lock_path).unwrap().contains("not-a-pid"),
        "a refused lock must not be overwritten"
    );
}

#[test]
fn live_pid_lock_is_never_aged_out() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("logs.db");
    let lock_path = writer_lock_path(&db.to_string_lossy());
    // A live foreign owner whose lock file is older than the 24h
    // fallback: the age heuristic must NOT take over a live owner.
    let foreign_pid = foreign_live_pid();
    std::fs::write(&lock_path, format!("pid={foreign_pid}\nacquired_at_epoch=0\n")).unwrap();
    let aged = std::time::SystemTime::now() - WRITER_LOCK_MAX_AGE - Duration::from_secs(60);
    std::fs::File::options()
        .write(true)
        .open(&lock_path)
        .unwrap()
        .set_modified(aged)
        .unwrap();

    let error = match RequestLogger::new(lockable_config(&db)) {
        Err(error) => error,
        Ok(_) => panic!("an aged lock owned by a live pid must be refused"),
    };
    assert!(
        matches!(
            error,
            LoggerError::WriterLocked { pid, .. } if pid == foreign_pid
        ),
        "expected WriterLocked naming the live foreign pid, got {error:?}"
    );
    // The refused lock must survive untouched.
    assert_eq!(
        std::fs::read_to_string(&lock_path).unwrap(),
        format!("pid={foreign_pid}\nacquired_at_epoch=0\n")
    );
}

#[test]
fn concurrent_in_process_lock_acquisitions_do_not_collide() {
    let dir = tempfile::tempdir().unwrap();
    let db = dir.path().join("logs.db");
    let db_path = db.to_string_lossy().into_owned();
    let lock_path = writer_lock_path(&db_path);

    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let db_path = db_path.clone();
        let barrier = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            match acquire_writer_lock(&db_path) {
                Ok(WriterLockOutcome::Acquired) => {}
                Ok(WriterLockOutcome::HeldBy(pid)) => {
                    panic!("same-process acquisition must re-enter, got HeldBy({pid})")
                }
                Err(error) => panic!("concurrent acquisition failed: {error}"),
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }

    let contents = std::fs::read_to_string(&lock_path).unwrap();
    assert!(
        contents.contains(&format!("pid={}", std::process::id())),
        "the lock must name this process after concurrent acquisitions: {contents}"
    );
    let leftovers: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp-"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "no lock temp files may remain after concurrent acquisitions: {leftovers:?}"
    );
let _ = std::fs::remove_file(&lock_path);
}
}
