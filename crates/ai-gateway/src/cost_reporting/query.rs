//! Ledger aggregate SQL + query layer (spec: billing-grade-cost-reporting,
//! Task 2). All report SQL lives here; no HTTP types.
//!
//! Read-only, parameterized SELECTs over the logs.db `requests` ledger:
//! - groupings: UTC day / provider / model / virtual_key (Requirement 1);
//! - `#attempt` marker rows excluded via `path NOT LIKE '%#attempt'`
//! (design.md Component 2 — attempt rows are failure telemetry, not billable
//! outcomes);
//! - token columns read with zero-default semantics when the ledger predates
//! a column (Requirement 8.3): `cache_read_tokens`, `cache_creation_tokens`,
//! `reasoning_tokens` are nullable in the schema and COALESCE'd to 0;
//! `input_tokens`/`output_tokens`/`key_id`/`virtual_key` columns do not
//! exist in the current schema, so presence is detected per-connection via
//! `PRAGMA table_info` (mirroring the logger's `ensure_column` probe) and
//! missing columns read as 0 / `unattributed`. If additive ledger columns
//! land later, this layer picks them up with no code change.
//! - `cost_micro_usd = SUM(CAST(ROUND(cost*1000000) AS INTEGER))` computed
//! in SQL (integer micro-USD, Requirement 6.2);
//! - `cost_unpriced_requests = COUNT(cost = 0 AND tokens > 0)`
//! (Requirement 1.8) — token presence uses input+output when available and
//! falls back to cache/reasoning tokens so legacy rows with only cache
//! columns still count as usage;
//! - day grouping generates the UTC calendar-day spine in Rust so empty
//! days return zero rows (Requirement 1.3);
//! - NULL/empty key attribution collapses to the literal `unattributed`
//! dimension (Requirement 2.1).
//!
//! Call discipline: run [`fetch_report`] via `tokio::task::spawn_blocking`,
//! matching the logger query call sites (dashboard rate-history handler).
//! The connection handle is whatever the caller owns; tests open
//! `rusqlite::Connection` directly against the isolated logs.db.

use rusqlite::OpenFlags;
use rusqlite::Connection;

use crate::cost_reporting::{
    GroupBy, KeyUsageTotals, LedgerTotals, ProviderSpendTotals, ReconciliationReport,
    ReportRow, TrailingSpendTotals, ValidatedCostReportParams, ValidatedRange,
};

/// Length of the manual-window pace horizon, in days — mirrors
/// [`crate::metrics::forecast::MANUAL_HORIZON_DAYS`] without coupling the
/// SQL layer to the projection module (spec: spend-pace-forecasting D4;
/// the forecast module owns the constant's authoritative meaning).
const TRAILING_HORIZON_DAYS: i64 = 30;

/// Seconds in one day, for horizon arithmetic.
const TRAILING_SECONDS_PER_DAY: i64 = 86_400;

/// Error returned by [`fetch_report_async`]: the SQL failure or the
/// blocking-task join failure. Callers map this to the admin 500 JSON
/// envelope; SQL errors never panic.
#[derive(Debug, thiserror::Error)]
pub enum AsyncQueryError {
    #[error("cost report query failed: {0}")]
    Query(#[from] QueryError),
    #[error("cost report blocking task failed: {0}")]
    Join(#[from] tokio::task::JoinError),
}

/// Async entry point for admin route handlers: opens a read connection
/// against the logger's database path and runs [`fetch_report`] on the
/// blocking thread pool, matching the logger query call-site discipline
/// (dashboard rate-history handler) — SQLite I/O never parks an async
/// worker. WAL mode allows this reader to run concurrently with the
/// logger's writer thread.
pub async fn fetch_report_async(
    database_path: String,
    params: ValidatedCostReportParams,
) -> Result<Vec<ReportRow>, AsyncQueryError> {
    tokio::task::spawn_blocking(move || {
        let conn = open_read_only(&database_path)?;
        fetch_report(&conn, &params).map_err(|error| {
            tracing::warn!(%error, database_path = %database_path, "cost report query failed");
            error
        })
    })
    .await?
    .map_err(AsyncQueryError::Query)
}

/// Literal dimension value for requests that carried no virtual key
/// (Requirement 2.1). A billing report must sum to total spend, so
/// unauthenticated traffic needs a stable bucket, never a dropped row.
pub const UNATTRIBUTED: &str = "unattributed";

/// Async entry point for the reconcile route (Requirement 3): runs the
/// three read-only store queries ([`fetch_reconciliation`]) on the
/// blocking thread pool. Paths are resolved by the caller (server
/// layer) with the same placement rules the stores use:
/// `budgets.db` is a sibling of the logs database, `keys.db` comes
/// from `config.virtual_keys.database_path`.
///
/// Design (Error Handling #5): the provider budget store keeps only
/// *current-window* spend, not history, so reconcile is exact only for
/// windows aligned to that current window; the `caveat` flag reports
/// misalignment instead of pretending history exists.
pub async fn fetch_reconciliation_async(
    logs_db_path: String,
    budgets_db_path: String,
    keys_db_path: String,
    range: ValidatedRange,
) -> Result<ReconciliationReport, AsyncQueryError> {
    tokio::task::spawn_blocking(move || {
        let result = fetch_reconciliation(&logs_db_path, &budgets_db_path, &keys_db_path, range);
        if let Err(error) = &result {
            tracing::warn!(%error, "cost report reconciliation failed");
        }
        result
    })
    .await?
    .map_err(AsyncQueryError::Query)
}

/// Synchronous reconciliation over the three stores (Requirement 3.1):
///
/// - **ledger** (`logs.db` `requests`): total cost + request count,
/// excluding `#attempt` marker rows, plus unpriced count (same
/// expressions as [`fetch_report`]);
/// - **provider store** (`budgets.db` `provider_budgets`): summed
/// `current_spend_usd` with the observed window bounds and a `caveat`
/// flag set when the requested window does not align to the stored
/// budget windows (design Error Handling #5 — the store keeps only
/// current-window spend, not history, so a mismatch means the number
/// is an approximation, never a silent error);
/// - **key usage** (`keys.db` `virtual_key_usage`): summed `cost_usd`
/// over the requested window (the table carries a per-row `timestamp`,
/// so the sum is a true windowed aggregate).
///
/// `difference_usd` is computed by [`ReconciliationReport::new`] in
/// integer micro-USD as ledger minus provider spend (Requirement 3.3);
/// this layer returns raw numbers only. Empty or missing stores yield
/// zero totals, never errors (Requirement 3.2).
pub fn fetch_reconciliation(
logs_db_path: &str,
budgets_db_path: &str,
keys_db_path: &str,
range: ValidatedRange,
) -> Result<ReconciliationReport, QueryError> {
let (ledger, unpriced_requests) = ledger_totals(logs_db_path, range)?;
let provider_spend = provider_spend_totals(budgets_db_path, range)?;
let key_usage = key_usage_totals(keys_db_path, range)?;
Ok(ReconciliationReport::new(
ledger,
provider_spend,
key_usage,
unpriced_requests,
))
}

/// Ledger leg of the reconcile (Requirement 3.1): unfiltered totals over
/// `requests` in the window. `#attempt` rows are excluded (failure
/// telemetry, not billable outcomes) and unpriced rows are counted
/// separately via the same expressions the report aggregate uses.
/// Returns zeros when the ledger has no matching rows (Requirement 3.2).
fn ledger_totals(
    logs_db_path: &str,
    range: ValidatedRange,
) -> Result<(LedgerTotals, i64), QueryError> {
    let zero = || (LedgerTotals {
        requests: 0,
        cost_micro_usd: 0,
    }, 0);
    let Some(conn) = open_existing(logs_db_path)? else {
        return Ok(zero());
    };
    if !table_exists(&conn, "requests")? {
        return Ok(zero());
    }
    let columns = LedgerColumns::probe(&conn)?;
    let sql = format!(
        "SELECT \
COUNT(*) AS requests, \
{cost_micro_usd} AS cost_micro_usd, \
{unpriced_requests} AS cost_unpriced_requests \
FROM requests \
WHERE timestamp >= ?1 AND timestamp < ?2 AND path NOT LIKE '%#attempt'",
        cost_micro_usd = columns.cost_micro_usd_sum(),
        unpriced_requests = columns.unpriced_count_expr(),
    );
    let (requests, cost_micro_usd, unpriced_requests): (i64, i64, i64) = conn.query_row(
        &sql,
        rusqlite::params![range.start_secs, range.end_secs],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
    )?;
    Ok((
        LedgerTotals {
            requests,
            cost_micro_usd,
        },
        unpriced_requests,
    ))
}

/// Provider-store leg of the reconcile (Requirement 3.1): the summed
/// current-window `current_spend_usd` across all provider rows, with the
/// observed window bounds (earliest `window_start`, latest `updated_at`).
///
/// Caveat semantics (design Error Handling #5): the store persists only
/// the CURRENT window's spend — there is no spend history — so the sum
/// is comparable to the ledger only when the requested window is
/// aligned to the stored window. Alignment is decided from what the
/// store actually persists (`window_start` anchor + `updated_at`
/// accrual horizon; the `window` policy text is insert-time metadata
/// that always reads `manual` and is NOT authoritative): the window is
/// aligned only when every summed row shares ONE `window_start` anchor,
/// the requested range starts exactly at that anchor, and the requested
/// range's exclusive end extends strictly past the last accrual
/// instant (`end > horizon`, because the ledger end is exclusive), i.e.
/// the store's numbers were produced entirely inside the requested
/// window and the ledger window excludes nothing the store predates.
/// Any other shape — mixed anchors across rows (a MIN/MAX pair would
/// silently fuse different windows), a start before the anchor (mixes
/// in pre-window ledger spend the store rolled over), a start after it
/// (misses store spend the ledger window excludes), or an end that
/// fails to strictly cover the horizon — sets the caveat. Zero rows
/// (Requirement 3.2) report zero totals; an empty store is treated as
/// aligned (nothing to misalign).
fn provider_spend_totals(
budgets_db_path: &str,
range: ValidatedRange,
) -> Result<ProviderSpendTotals, QueryError> {
let Some(conn) = open_existing(budgets_db_path)? else {
return Ok(missing_provider_spend(range.start_secs, range.end_secs));
};
if !table_exists(&conn, "provider_budgets")? {
return Ok(missing_provider_spend(range.start_secs, range.end_secs));
}
    let (spend_usd, anchor, horizon, distinct_anchors): (
        f64,
        Option<i64>,
        Option<i64>,
        i64,
    ) = conn.query_row(
        "SELECT COALESCE(SUM(current_spend_usd), 0.0), \
MIN(window_start), MAX(updated_at), COUNT(DISTINCT window_start) \
FROM provider_budgets",
        [],
        |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
    )?;
    let Some(anchor) = anchor else {
        return Ok(zero_provider_spend(range.start_secs, range.end_secs));
    };
    let horizon = horizon.unwrap_or(anchor);
    // caveat=false ONLY when every summed row shares one window_start
    // anchor AND the requested window aligns to it with a strictly
    // covering exclusive end (finding: end == horizon is NOT aligned).
let single_anchor = distinct_anchors <= 1;
let caveat = !(single_anchor && range.start_secs == anchor && range.end_secs > horizon);
Ok(ProviderSpendTotals {
cost_micro_usd: usd_to_micro(spend_usd),
window_start: anchor,
window_end: horizon,
caveat,
})
}

/// Key-usage leg of the reconcile (Requirement 3.1): summed accrued
/// `cost_usd` from `virtual_key_usage` windowed by its per-row
/// `timestamp` (inclusive start, exclusive end — the same bounds
/// convention the ledger uses). No rows in the window yields zero
/// totals, never an error (Requirement 3.2).
fn key_usage_totals(
keys_db_path: &str,
range: ValidatedRange,
) -> Result<KeyUsageTotals, QueryError> {
let Some(conn) = open_existing(keys_db_path)? else {
return Ok(KeyUsageTotals { cost_micro_usd: 0 });
};
if !table_exists(&conn, "virtual_key_usage")? {
return Ok(KeyUsageTotals { cost_micro_usd: 0 });
}
let cost_usd: f64 = conn.query_row(
"SELECT COALESCE(SUM(cost_usd), 0.0) FROM virtual_key_usage \
WHERE timestamp >= ?1 AND timestamp < ?2",
rusqlite::params![range.start_secs, range.end_secs],
|row| row.get(0),
)?;
Ok(KeyUsageTotals {
cost_micro_usd: usd_to_micro(cost_usd),
})
}

/// Zero provider-spend totals for an empty store (Requirement 3.2):
/// bounds fall back to the requested window so the response still
/// names what was asked about; an empty store has nothing to
/// misalign, so the caveat stays false.
fn zero_provider_spend(window_start: i64, window_end: i64) -> ProviderSpendTotals {
ProviderSpendTotals {
cost_micro_usd: 0,
window_start,
window_end,
caveat: false,
}
}

/// Provider-spend totals for a MISSING store (Requirement 20.1): zero
/// spend plus the window-misalignment caveat, so a store that could
/// not be read is never silently reported as an aligned zero. The
/// per-store `store_present` marker is shaped by the admin layer via
/// [`store_is_present`].
fn missing_provider_spend(window_start: i64, window_end: i64) -> ProviderSpendTotals {
ProviderSpendTotals {
cost_micro_usd: 0,
window_start,
window_end,
caveat: true,
}
}

/// Does a reconcile sidecar store exist and carry its expected table?
/// `false` covers both a missing file and a file without the table
/// (Requirement 20.1 store-absence marker). Never creates the file:
/// the probe is the same READ_ONLY open the readers use, and any
/// open failure on an existing file (corrupt, locked beyond the busy
/// wait) also reads as absent so the marker is always honest.
pub fn store_is_present(path: &str, table: &str) -> bool {
let Ok(Some(conn)) = open_existing(path) else {
return false;
};
table_exists(&conn, table).unwrap_or(false)
}

/// f64 USD to integer micro-USD with the same rounding the ledger sum
/// uses (`CAST(ROUND(x * 1e6) AS INTEGER)`); non-finite values read as
/// zero so a corrupt row can never poison the total.
fn usd_to_micro(usd: f64) -> i64 {
    if usd.is_finite() {
        (usd * 1_000_000.0).round() as i64
    } else {
        0
    }
}

/// Open a read connection only when the database file exists. `Ok(None)`
/// means the store has never been created: reconcile treats that as
/// "no activity" (zero totals, Requirement 3.2) rather than an error.
/// TOCTOU-safe: the file is opened `READ_ONLY | NO_MUTEX` directly — if a
/// deletion race removes it between the exists check and the open, SQLite
/// fails to open instead of creating an empty database, and that failure
/// maps to the same `None` (no activity) path instead of surfacing an
/// error. Every connection gets `PRAGMA busy_timeout=5000` so a concurrent
/// writer lock degrades to a bounded wait, matching the logger's own
/// connection setup.
fn open_existing(path: &str) -> Result<Option<Connection>, QueryError> {
    if !std::path::Path::new(path).exists() {
        return Ok(None);
    }
    match open_read_only(path) {
        Ok(conn) => Ok(Some(conn)),
        Err(error) => match &error.0 {
            rusqlite::Error::SqliteFailure(ffi, _)
                if ffi.code == rusqlite::ErrorCode::CannotOpen =>
            {
                Ok(None)
            }
            _ => Err(error),
        },
    }
}

/// Open a strictly read-only connection with a bounded busy wait. Used by
/// both the report reader (`fetch_report_async`) and every reconcile
/// reader — none of them may create or mutate a database.
fn open_read_only(path: &str) -> Result<Connection, QueryError> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.busy_timeout(std::time::Duration::from_millis(5_000))?;
    Ok(conn)
}

/// Does `table` exist on this connection? Missing sidecar tables (a
/// store created before a feature, or an empty file) read as no-activity
/// rather than erroring (Requirement 3.2).
fn table_exists(conn: &Connection, table: &str) -> Result<bool, QueryError> {
    let exists: bool = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1)",
        rusqlite::params![table],
        |row| row.get(0),
    )?;
    Ok(exists)
}

/// Query error: rusqlite failures only (caller maps to HTTP 500 JSON).
#[derive(Debug, thiserror::Error)]
#[error("cost report query failed: {0}")]
pub struct QueryError(#[from] rusqlite::Error);

/// Which optional ledger columns exist on this connection's `requests`
/// table. Columns added by future additive migrations are detected once per
/// query and read with their real values; columns the database predates
/// read as zero-default / `unattributed` (Requirement 8.3).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LedgerColumns {
    input_tokens: bool,
    output_tokens: bool,
    cache_read_tokens: bool,
    cache_creation_tokens: bool,
    reasoning_tokens: bool,
    key_id: bool,
    virtual_key: bool,
    client_tool: bool,
}

impl LedgerColumns {
    pub(crate) fn probe(conn: &Connection) -> Result<Self, rusqlite::Error> {
        let mut stmt = conn.prepare("PRAGMA table_info(requests)")?;
        let names = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<Vec<String>, _>>()?;
        let has = |name: &str| names.iter().any(|column| column == name);
        Ok(Self {
            input_tokens: has("input_tokens"),
            output_tokens: has("output_tokens"),
            cache_read_tokens: has("cache_read_tokens"),
            cache_creation_tokens: has("cache_creation_tokens"),
            reasoning_tokens: has("reasoning_tokens"),
            key_id: has("key_id"),
            virtual_key: has("virtual_key"),
            client_tool: has("client_tool"),
        })
    }

    /// Column supplying the virtual-key dimension: `key_id` preferred (the
    /// key's stable id, Requirement 2.2), `virtual_key` as fallback spelling.
    fn key_column(&self) -> Option<&'static str> {
        if self.key_id {
            Some("key_id")
        } else if self.virtual_key {
            Some("virtual_key")
        } else {
            None
        }
    }

    /// SQL expression for the virtual-key dimension value with NULL/empty
    /// collapsing to `unattributed` (Requirement 2.1).
    fn key_dimension_expr(&self) -> String {
        match self.key_column() {
            Some(column) => format!(
                "COALESCE(NULLIF(TRIM(CAST({column} AS TEXT)), ''), '{UNATTRIBUTED}')"
            ),
            None => format!("'{UNATTRIBUTED}'"),
        }
    }

    /// SQL expression for the client-tool dimension value (spec:
    /// per-seat-coding-tool-spend-views, design Component 3): the real
    /// column with NULL/empty collapsing to `unattributed` when present,
    /// the literal `unattributed` when the ledger predates the column —
    /// the same normalization shape as [`Self::key_dimension_expr`].
fn tool_dimension_expr(&self) -> String {
    if self.client_tool {
        format!(
            "COALESCE(NULLIF(TRIM(CAST(client_tool AS TEXT)), ''), '{UNATTRIBUTED}')"
        )
    } else {
        format!("'{UNATTRIBUTED}'")
    }
}

    /// SQL expression for the composite tool × seat dimension
    /// (`tool || ':' || key`, design D11/D6): both parts normalized, so
    /// every composite row reads `tool:key` with the `unattributed`
    /// fallback on either side.
    fn tool_key_dimension_expr(&self) -> String {
        format!("{} || ':' || {}", self.tool_dimension_expr(), self.key_dimension_expr())
    }

    /// Distinct-seat metric for the tool groupings (design Component 3,
    /// D7): counts distinct non-`unattributed` key dimension values;
    /// literal 0 when the ledger has no key column at all.
    fn active_keys_expr(&self) -> String {
        if self.key_column().is_some() {
            format!(
                "COUNT(DISTINCT CASE WHEN {} != '{}' THEN {} END)",
                self.key_dimension_expr(),
                UNATTRIBUTED,
                self.key_dimension_expr()
            )
        } else {
            "0".to_string()
        }
    }

    /// Zero-default SUM input for one optional token column: the real
    /// `COALESCE(col, 0)` when present, literal `0` when the database
    /// predates the column (Requirement 8.3).
    fn token_sum(&self, present: bool, column: &str) -> String {
        if present {
            format!("SUM(COALESCE({column}, 0))")
        } else {
            "0".to_string()
        }
    }

    /// Integer micro-USD cost sum for the ledger (`cost` is REAL): the same
    /// `CAST(ROUND(cost * 1000000) AS INTEGER)` aggregate everywhere, with
    /// zero-default so empty windows read 0 (Requirement 6.2). Shared by
    /// the report aggregate and the reconcile ledger leg — one expression,
    /// one place.
    pub(crate) fn cost_micro_usd_sum(&self) -> &'static str {
        "COALESCE(SUM(CAST(ROUND(cost * 1000000) AS INTEGER)), 0)"
    }

    /// Unpriced-request counter (Requirement 1.8): `cost = 0 AND tokens > 0`,
    /// where token presence uses the column-adaptive [`Self::usage_tokens_expr`].
    /// Zero-default so empty windows read 0.
    fn unpriced_count_expr(&self) -> String {
        format!(
            "COALESCE(SUM(CASE WHEN cost = 0 AND ({}) > 0 THEN 1 ELSE 0 END), 0)",
            self.usage_tokens_expr()
        )
    }

    /// Token-presence predicate for unpriced counting (Requirement 1.8):
    /// `cost = 0 AND tokens > 0`. Uses input+output when present, falling
    /// back to whichever token columns exist so legacy rows with usage in
    /// only some columns are still counted as unpriced usage.
    fn usage_tokens_expr(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.input_tokens {
            parts.push("COALESCE(input_tokens, 0)".to_string());
        }
        if self.output_tokens {
            parts.push("COALESCE(output_tokens, 0)".to_string());
        }
        if self.cache_read_tokens {
            parts.push("COALESCE(cache_read_tokens, 0)".to_string());
        }
        if self.cache_creation_tokens {
            parts.push("COALESCE(cache_creation_tokens, 0)".to_string());
        }
        if self.reasoning_tokens {
            parts.push("COALESCE(reasoning_tokens, 0)".to_string());
        }
        if parts.is_empty() {
            "0".to_string()
        } else {
            parts.join(" + ")
        }
    }
}

/// Trailing-spend aggregate for manual-window run rates (spec:
/// spend-pace-forecasting, Task 4 / design D4): the ledger inputs of
/// [`crate::metrics::forecast::forecast_manual`] — the trailing 30-day
/// micro-USD spend and the UTC-day depth of covered history.
///
/// `history_days` counts DISTINCT UTC days with at least one matching
/// non-attempt row inside the horizon (design D5's "ledger history
/// inside the trailing 30-day horizon"), NOT the span from the earliest
/// covered day: a single request 20 days ago followed by silence is one
/// day of history, not twenty, and must not unlock a run rate.
///
/// `now_epoch` anchors the horizon: the window is
/// `[now - 30 days, now)` (start inclusive, end exclusive, matching the
/// report range semantics) derived from `now_epoch` so the aggregate is
/// deterministic for a fixed clock.
///
/// Call discipline: run via `tokio::task::spawn_blocking` exactly like
/// [`fetch_report_async`]; the connection is whatever the caller owns.
/// Read-only, parameterized throughout.
pub fn fetch_trailing_spend(
    conn: &Connection,
    scope: TrailingScope<'_>,
    now_epoch: i64,
) -> Result<TrailingSpendTotals, QueryError> {
    let columns = LedgerColumns::probe(conn)?;
    let start_secs = now_epoch - TRAILING_HORIZON_DAYS * TRAILING_SECONDS_PER_DAY;

    let mut sql = format!(
        "SELECT \
{cost_micro_usd} AS cost_micro_usd, \
COUNT(DISTINCT strftime('%Y-%m-%d', timestamp, 'unixepoch')) AS history_days \
FROM requests \
WHERE timestamp >= ?1 AND timestamp < ?2 AND path NOT LIKE '%#attempt'",
        cost_micro_usd = columns.cost_micro_usd_sum(),
    );
    let mut bind_values: Vec<Box<dyn rusqlite::ToSql>> =
        vec![Box::new(start_secs), Box::new(now_epoch)];

    match scope {
        TrailingScope::Provider(provider) => {
            sql.push_str(" AND provider = ?");
            bind_values.push(Box::new(provider.to_string()));
        }
        TrailingScope::Key(key_id) => match columns.key_column() {
            Some(column) if column == "key_id" && key_id != UNATTRIBUTED => {
                // Raw column equality (NOT the COALESCE normalization the
                // report grouping uses): a specific key id never matches
                // NULL/blank anyway, and the direct form is sargable by
                // the requests(key_id, timestamp) index the logger adds
                // (design D6) — the normalized expression would force a
                // full range scan of the horizon.
                sql.push_str(&format!(" AND {column} = ?"));
                bind_values.push(Box::new(key_id.to_string()));
            }
            Some(column) => {
                sql.push_str(&format!(
                    " AND COALESCE(NULLIF(TRIM(CAST({column} AS TEXT)), ''), '{UNATTRIBUTED}') = ?"
                ));
                bind_values.push(Box::new(key_id.to_string()));
            }
            None => {
                if key_id == UNATTRIBUTED {
                    // No key column: every row is unattributed by
                    // definition — the filter narrows nothing.
                } else {
                    sql.push_str(" AND 1 = 0");
                }
            }
        },
    }

    let param_refs: Vec<&dyn rusqlite::ToSql> =
        bind_values.iter().map(|value| value.as_ref()).collect();
    let (cost_micro_usd, history_days): (i64, i64) = conn.query_row(&sql, param_refs.as_slice(), |row| {
        Ok((row.get(0)?, row.get(1)?))
    })?;
    let history_days = u32::try_from(history_days).unwrap_or(u32::MAX);
    Ok(TrailingSpendTotals {
        cost_micro_usd,
        history_days,
    })
}

/// Budget scope of a [`fetch_trailing_spend`] aggregate: one provider
/// (the provider budget scopes) or one virtual-key attribution bucket
/// (the VK budget scopes, `unattributed` included).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailingScope<'a> {
    Provider(&'a str),
    Key(&'a str),
}

/// Build the `WHERE` clause shared by every grouping: range bounds on
/// `timestamp` (inclusive start, exclusive end), `#attempt` exclusion, and
/// the conjunctive optional provider/key filters (Requirement 1.5). Returns
/// the clause text and the parameter values in bind order. Parameterized
/// throughout — user input never concatenates into SQL.
fn where_clause(
    columns: &LedgerColumns,
    range: ValidatedRange,
    provider: Option<&str>,
    key_id: Option<&str>,
    client_tool: Option<&str>,
) -> (String, Vec<Box<dyn rusqlite::ToSql>>) {
    let mut clause = String::from(
        " WHERE timestamp >= ?1 AND timestamp < ?2 AND path NOT LIKE '%#attempt'",
    );
    let mut params: Vec<Box<dyn rusqlite::ToSql>> =
        vec![Box::new(range.start_secs), Box::new(range.end_secs)];

    if let Some(provider) = provider {
        clause.push_str(" AND provider = ?");
        params.push(Box::new(provider.to_string()));
    }

// Key filter binds against whichever key column exists, applying the
// SAME NULL/empty → `unattributed` normalization the grouping uses, so
// filtering for `unattributed` also matches NULL/blank rows; with no
// key column every row groups as `unattributed` by definition, so the
// filter matches only when it asks for that literal bucket.
    if let Some(key_id) = key_id {
        match columns.key_column() {
            Some(column) => {
                clause.push_str(&format!(
                    " AND COALESCE(NULLIF(TRIM(CAST({column} AS TEXT)), ''), '{UNATTRIBUTED}') = ?"
                ));
                params.push(Box::new(key_id.to_string()));
            }
            None => {
                if key_id == UNATTRIBUTED {
                    // No key column: all rows are unattributed; the filter
                    // keeps them (narrows nothing).
                } else {
                    clause.push_str(" AND 1 = 0");
                }
            }
        }
    }

    // Tool filter binds through the SAME NULL/empty → `unattributed`
    // normalization the grouping uses (design Component 3); with no
    // client_tool column every row reads `unattributed`, so the filter
    // matches only that literal bucket and nothing else.
    if let Some(client_tool) = client_tool {
        if columns.client_tool {
            clause.push_str(&format!(
                " AND COALESCE(NULLIF(TRIM(CAST(client_tool AS TEXT)), ''), '{UNATTRIBUTED}') = ?"
            ));
            params.push(Box::new(client_tool.to_string()));
        } else if client_tool == UNATTRIBUTED {
            // No tool column: every row reads `unattributed`; the filter
            // keeps them (narrows nothing).
        } else {
            clause.push_str(" AND 1 = 0");
        }
    }

    (clause, params)
}

/// Aggregate one grouping of the cost report from the `requests` ledger.
///
/// SQL responsibilities: GROUP BY the dimension, sum token columns with
/// zero-defaults, sum integer micro-USD (`CAST(ROUND(cost*1000000) AS
/// INTEGER)`), and count unpriced requests in-window. Rust responsibilities:
/// the day-spine with zero rows for empty days (Requirement 1.3) and row
/// construction.
///
/// Ordering is applied by the caller through [`crate::cost_reporting::order_rows`]
/// (cost desc + dimension asc; day rows keep calendar order).
pub fn fetch_report(
    conn: &Connection,
    params: &ValidatedCostReportParams,
) -> Result<Vec<ReportRow>, QueryError> {
    let columns = LedgerColumns::probe(conn)?;
    let (where_sql, bind_values) = where_clause(
        &columns,
        params.range,
        params.provider.as_deref(),
        params.key_id.as_deref(),
        params.client_tool.as_deref(),
    );
    let param_refs: Vec<&dyn rusqlite::ToSql> =
        bind_values.iter().map(|value| value.as_ref()).collect();

    // Day-grouping helpers: compute the spine and its window bounds ONCE
    // (the bounds derive from the spine, so merge_day_spine receives both
    // instead of recomputing them per call).
    let day_spine = day_spine(params.range);
    let day_bounds = day_window_bounds(&day_spine, params.range);

    let dimension_expr = match params.group_by {
        GroupBy::Day => "strftime('%Y-%m-%d', timestamp, 'unixepoch')".to_string(),
        GroupBy::Provider => "provider".to_string(),
        GroupBy::Model => "model".to_string(),
        GroupBy::VirtualKey => columns.key_dimension_expr(),
        GroupBy::ClientTool => columns.tool_dimension_expr(),
        GroupBy::ClientToolKey => columns.tool_key_dimension_expr(),
    };

    // `active_keys` is selected (and surfaced) only for the tool
    // groupings (design D11): every other grouping's SQL shape — and
    // therefore its serialized output — stays exactly as it was.
    let tool_grouping = matches!(params.group_by, GroupBy::ClientTool | GroupBy::ClientToolKey);
    let active_keys_select = if tool_grouping {
        columns.active_keys_expr()
    } else {
        "0".to_string()
    };

    // Cast the day dimension to TEXT so the row mapper's String read works
    // uniformly across groupings.
    let dimension_select = if params.group_by == GroupBy::Day {
        format!("CAST({dimension_expr} AS TEXT)")
    } else {
        dimension_expr
    };

    let sql = format!(
        "SELECT {dimension_select} AS dimension, \
        COUNT(*) AS requests, \
        {input_sum} AS input_tokens, \
        {output_sum} AS output_tokens, \
        {cache_read_sum} AS cache_read_tokens, \
        {cache_creation_sum} AS cache_creation_tokens, \
        {reasoning_sum} AS reasoning_tokens, \
        SUM(CAST(ROUND(cost * 1000000) AS INTEGER)) AS cost_micro_usd, \
        {unpriced_requests} AS cost_unpriced_requests, \
        {active_keys} AS active_keys \
        FROM requests{where_sql} \
        GROUP BY dimension",
        input_sum = columns.token_sum(columns.input_tokens, "input_tokens"),
        output_sum = columns.token_sum(columns.output_tokens, "output_tokens"),
        cache_read_sum = columns.token_sum(columns.cache_read_tokens, "cache_read_tokens"),
        cache_creation_sum = columns.token_sum(columns.cache_creation_tokens, "cache_creation_tokens"),
        reasoning_sum = columns.token_sum(columns.reasoning_tokens, "reasoning_tokens"),
        unpriced_requests = columns.unpriced_count_expr(),
        active_keys = active_keys_select,
    );

    let mut stmt = conn.prepare(&sql)?;
    let aggregated: Vec<(String, i64, i64, i64, i64, i64, i64, i64, i64, i64)> = stmt
        .query_map(param_refs.as_slice(), |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
                row.get(6)?,
                row.get(7)?,
                row.get(8)?,
                row.get(9)?,
            ))
        })?
        .collect::<Result<Vec<_>, _>>()?;

    let mut rows: Vec<ReportRow> = aggregated
        .into_iter()
        .map(|(dimension, requests, input_tokens, output_tokens, cache_read, cache_creation, reasoning, cost_micro_usd, unpriced, active_keys)| {
            let (window_start, window_end) = match params.group_by {
                GroupBy::Day => day_bounds
                    .get(&dimension)
                    .copied()
                    .unwrap_or((params.range.start_secs, params.range.end_secs)),
                _ => (params.range.start_secs, params.range.end_secs),
            };
            ReportRow {
                dimension,
                window_start,
                window_end,
                requests,
                input_tokens,
                output_tokens,
                cache_read_tokens: cache_read,
                cache_creation_tokens: cache_creation,
                reasoning_tokens: reasoning,
                cost_micro_usd,
                cost_unpriced_requests: unpriced,
                active_keys: if tool_grouping { Some(active_keys) } else { None },
            }
        })
        .collect();

    if params.group_by == GroupBy::Day {
        merge_day_spine(&mut rows, day_spine, &day_bounds, params.range);
    }

    Ok(rows)
}

/// UTC calendar days covering the range: floor(start) to the day before the
/// exclusive end bound when end is exactly midnight. The spine is the full
/// calendar day containing each boundary (a range ending mid-day still
/// includes that day's row, matching "one row per UTC day in the range").
fn day_spine(range: ValidatedRange) -> Vec<String> {
    let start_day = floor_to_utc_day(range.start_secs);
    // A range ending exactly on midnight must not produce a trailing empty
    // day: `end < end_day + day` when end is midnight of end_day.
    let end_day = if is_utc_midnight(range.end_secs) {
        floor_to_utc_day(range.end_secs) - 86_400
    } else {
        floor_to_utc_day(range.end_secs)
    };

    let mut days = Vec::with_capacity(((end_day - start_day) / 86_400 + 1) as usize);
    let mut day = start_day;
    while day <= end_day {
        days.push(day_string(day));
        day += 86_400;
    }
    days
}

/// [day "YYYY-MM-DD" -> (window_start, window_end)] bounds: midnight of the
/// day to midnight of the next, clamped to the report range. Derived from
/// the already-computed spine so a day report builds each day's bounds
/// exactly once.
fn day_window_bounds(
    spine: &[String],
    range: ValidatedRange,
) -> std::collections::BTreeMap<String, (i64, i64)> {
    let mut bounds = std::collections::BTreeMap::new();
    for day in spine {
        let start = utc_day_epoch(day).unwrap_or(range.start_secs);
        let end = start + 86_400;
        bounds.insert(
            day.clone(),
            (
                start.max(range.start_secs),
                end.min(range_end_clamped(range)),
            ),
        );
    }
    bounds
}

/// Exclusive end for day windows: a report `end` beyond the day's own end is
/// irrelevant (per-day windows never exceed the day), but an end exactly at
/// midnight rolls into the previous day's window per the spine rule.
fn range_end_clamped(range: ValidatedRange) -> i64 {
    if is_utc_midnight(range.end_secs) {
        range.end_secs
    } else {
        floor_to_utc_day(range.end_secs) + 86_400
    }
}

fn floor_to_utc_day(secs: i64) -> i64 {
    secs.div_euclid(86_400) * 86_400
}

fn is_utc_midnight(secs: i64) -> bool {
    secs.rem_euclid(86_400) == 0
}

fn day_string(day_epoch: i64) -> String {
    chrono::DateTime::from_timestamp(day_epoch, 0)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_else(|| day_epoch.to_string())
}

fn utc_day_epoch(day: &str) -> Option<i64> {
    chrono::NaiveDate::parse_from_str(day, "%Y-%m-%d")
        .ok()
        .and_then(|date| date.and_hms_opt(0, 0, 0))
        .map(|time| time.and_utc().timestamp())
}

/// Fill zero rows for empty days and keep calendar order (Requirement 1.3):
/// every spine day present, aggregated values where they exist, zeros
/// otherwise. The result is sorted by dimension ascending (day strings sort
/// chronologically). Receives the caller's precomputed window bounds — the
/// same map `fetch_report` used for its rows — so a day report computes the
/// bounds once instead of once per aggregation pass.
fn merge_day_spine(
    rows: &mut Vec<ReportRow>,
    spine: Vec<String>,
    bounds: &std::collections::BTreeMap<String, (i64, i64)>,
    range: ValidatedRange,
) {
    let mut by_day: std::collections::BTreeMap<String, ReportRow> =
        rows.drain(..).map(|row| (row.dimension.clone(), row)).collect();

    for day in spine {
        let (window_start, window_end) = bounds
            .get(&day)
            .copied()
            .unwrap_or((range.start_secs, range.end_secs));
        by_day
            .entry(day.clone())
            .or_insert_with(|| ReportRow {
                dimension: day,
                window_start,
                window_end,
                requests: 0,
                input_tokens: 0,
                output_tokens: 0,
                cache_read_tokens: 0,
                cache_creation_tokens: 0,
                reasoning_tokens: 0,
                cost_micro_usd: 0,
                cost_unpriced_requests: 0,
                active_keys: None,
            });
    }

    *rows = by_day.into_values().collect();
}

#[cfg(test)]
mod tests {
use super::*;

fn memory_ledger(client_tool: bool, key_id: bool) -> Connection {
let conn = Connection::open_in_memory().expect("memory ledger");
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
cost REAL NOT NULL
);",
)
.expect("base requests table");
if key_id {
conn.execute("ALTER TABLE requests ADD COLUMN key_id TEXT", []).expect("key_id column");
}
if client_tool {
conn.execute("ALTER TABLE requests ADD COLUMN client_tool TEXT", []).expect("client_tool column");
}
conn
}

    fn seed(
        conn: &Connection,
        timestamp: i64,
        key_id: Option<&str>,
        client_tool: Option<&str>,
        cost: f64,
    ) {
        let columns = LedgerColumns::probe(conn).expect("probe ledger columns");
        let mut column_names = vec![
            "trace_id",
            "timestamp",
            "method",
            "path",
            "model",
            "provider",
            "status_code",
            "duration_ms",
            "cost",
        ];
        let mut placeholders: Vec<String> = vec![
            "?1".to_string(),
            "?2".to_string(),
            "'POST'".to_string(),
            "'/v1/chat/completions'".to_string(),
            "'m'".to_string(),
            "'p'".to_string(),
            "200".to_string(),
            "1".to_string(),
            "?3".to_string(),
        ];
        let mut values: Vec<Box<dyn rusqlite::ToSql>> =
            vec![Box::new(format!("t-{timestamp}")), Box::new(timestamp), Box::new(cost)];
        let mut next = 4;
        if columns.key_id {
            column_names.push("key_id");
            placeholders.push(format!("?{next}"));
            next += 1;
            values.push(Box::new(key_id.map(str::to_string)));
        }
        if columns.client_tool {
            column_names.push("client_tool");
            placeholders.push(format!("?{next}"));
            values.push(Box::new(client_tool.map(str::to_string)));
        }
        let sql = format!(
            "INSERT INTO requests ({}) VALUES ({})",
            column_names.join(", "),
            placeholders.join(", ")
        );
        let param_refs: Vec<&dyn rusqlite::ToSql> =
            values.iter().map(|value| value.as_ref()).collect();
        conn.execute(&sql, param_refs.as_slice()).expect("seed row");
    }

fn params(group_by: GroupBy) -> ValidatedCostReportParams {
ValidatedCostReportParams {
range: ValidatedRange { start_secs: 0, end_secs: 86_400 },
group_by,
provider: None,
key_id: None,
client_tool: None,
format: crate::cost_reporting::ReportFormat::Json,
}
}

fn tool_rows(conn: &Connection, group_by: GroupBy, client_tool: Option<&str>) -> Vec<ReportRow> {
let mut p = params(group_by);
p.client_tool = client_tool.map(str::to_string);
fetch_report(conn, &p).expect("tool report")
}

#[test]
fn tool_groupings_sum_equal_to_day_grouping() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some("claude-code"), 0.001);
seed(&conn, 2, Some("key-b"), Some("codex"), 0.002);
seed(&conn, 3, None, None, 0.003);
seed(&conn, 4, Some("key-a"), None, 0.004);

let day: i64 = tool_rows(&conn, GroupBy::Day, None).iter().map(|r| r.cost_micro_usd).sum();
let tool: i64 = tool_rows(&conn, GroupBy::ClientTool, None).iter().map(|r| r.cost_micro_usd).sum();
let composite: i64 = tool_rows(&conn, GroupBy::ClientToolKey, None).iter().map(|r| r.cost_micro_usd).sum();
assert_eq!(tool, day);
assert_eq!(composite, day);
}

#[test]
fn tool_grouping_dimensions_and_active_keys() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some("claude-code"), 0.001);
seed(&conn, 2, Some("key-a"), Some("claude-code"), 0.001);
seed(&conn, 3, Some("key-b"), Some("claude-code"), 0.001);
seed(&conn, 4, None, None, 0.003);
seed(&conn, 5, Some("key-b"), None, 0.002);

let rows = tool_rows(&conn, GroupBy::ClientTool, None);
let claude = rows.iter().find(|r| r.dimension == "claude-code").expect("claude-code row");
assert_eq!(claude.requests, 3);
assert_eq!(claude.active_keys, Some(2));
let unattr = rows.iter().find(|r| r.dimension == "unattributed").expect("unattributed row");
assert_eq!(unattr.requests, 2);
assert_eq!(unattr.active_keys, Some(1));
}

#[test]
fn composite_dimension_pairs_tool_and_key() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some("claude-code"), 0.001);
seed(&conn, 2, None, Some("codex"), 0.002);
seed(&conn, 3, Some("key-b"), None, 0.003);

let rows = tool_rows(&conn, GroupBy::ClientToolKey, None);
let dims: Vec<&str> = rows.iter().map(|r| r.dimension.as_str()).collect();
assert!(dims.contains(&"claude-code:key-a"), "{dims:?}");
assert!(dims.contains(&"codex:unattributed"), "{dims:?}");
assert!(dims.contains(&"unattributed:key-b"), "{dims:?}");
}

#[test]
fn legacy_connection_reads_unattributed_and_zero_active_keys() {
let conn = memory_ledger(false, true);
seed(&conn, 1, Some("key-a"), None, 0.001);
seed(&conn, 2, None, None, 0.002);

let rows = tool_rows(&conn, GroupBy::ClientTool, None);
assert_eq!(rows.len(), 1);
assert_eq!(rows[0].dimension, "unattributed");
assert_eq!(rows[0].requests, 2);
assert_eq!(rows[0].active_keys, Some(1));

let composite = tool_rows(&conn, GroupBy::ClientToolKey, None);
assert_eq!(composite.len(), 2);
let dims: Vec<&str> = composite.iter().map(|r| r.dimension.as_str()).collect();
assert!(dims.contains(&"unattributed:key-a"), "{dims:?}");
assert!(dims.contains(&"unattributed:unattributed"), "{dims:?}");
}

#[test]
fn legacy_connection_without_key_column_reads_zero_active_keys() {
let conn = memory_ledger(false, false);
seed(&conn, 1, None, None, 0.001);

let rows = tool_rows(&conn, GroupBy::ClientTool, None);
assert_eq!(rows.len(), 1);
assert_eq!(rows[0].dimension, "unattributed");
assert_eq!(rows[0].active_keys, Some(0));
}

#[test]
fn report_tool_filter_matches_token_and_unattributed_bucket() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some("claude-code"), 0.001);
seed(&conn, 2, Some("key-b"), Some("codex"), 0.002);
seed(&conn, 3, None, None, 0.003);

let claude = tool_rows(&conn, GroupBy::ClientTool, Some("claude-code"));
assert_eq!(claude.len(), 1);
assert_eq!(claude[0].dimension, "claude-code");
assert_eq!(claude[0].requests, 1);

let unattr = tool_rows(&conn, GroupBy::ClientTool, Some("unattributed"));
assert_eq!(unattr.len(), 1);
assert_eq!(unattr[0].requests, 1);

assert!(tool_rows(&conn, GroupBy::ClientTool, Some("cursor")).is_empty());
}

#[test]
fn tool_filter_on_legacy_connection_matches_only_unattributed() {
let conn = memory_ledger(false, true);
seed(&conn, 1, Some("key-a"), None, 0.001);
seed(&conn, 2, None, None, 0.002);

let unattr = tool_rows(&conn, GroupBy::ClientTool, Some("unattributed"));
assert_eq!(unattr.len(), 1);
assert_eq!(unattr[0].requests, 2);
assert!(tool_rows(&conn, GroupBy::ClientTool, Some("codex")).is_empty());
}

#[test]
fn non_tool_groupings_do_not_surface_active_keys() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some("claude-code"), 0.001);

for group_by in [GroupBy::Day, GroupBy::Provider, GroupBy::Model, GroupBy::VirtualKey] {
let rows = tool_rows(&conn, group_by, None);
assert!(
rows.iter().all(|r| r.active_keys.is_none()),
"{group_by:?} rows must not carry active_keys"
);
}
}

#[test]
fn blank_tool_values_collapse_into_unattributed() {
let conn = memory_ledger(true, true);
seed(&conn, 1, Some("key-a"), Some(""), 0.001);
seed(&conn, 2, None, Some(" "), 0.002);
conn.execute(
"INSERT INTO requests (trace_id, timestamp, method, path, model, provider, status_code, duration_ms, cost, key_id, client_tool) VALUES ('t-null', 3, 'POST', '/v1/chat/completions', 'm', 'p', 200, 1, 0.003, NULL, NULL)",
[],
)
.expect("seed null row");

let rows = tool_rows(&conn, GroupBy::ClientTool, None);
assert_eq!(rows.len(), 1);
assert_eq!(rows[0].dimension, "unattributed");
assert_eq!(rows[0].requests, 3);
}

#[test]
fn missing_store_probe_reads_absent_without_creating_the_file() {
let dir = tempfile::tempdir().expect("temp dir");
let missing = dir.path().join("budgets.db");
let missing_str = missing.to_string_lossy().into_owned();
assert!(
!store_is_present(&missing_str, "provider_budgets"),
"a missing file reads as absent"
);
assert!(
!missing.exists(),
"the probe must never create the store file"
);

// A present file WITHOUT the expected table also reads as absent.
let empty = dir.path().join("empty.db");
rusqlite::Connection::open(&empty).unwrap();
assert!(!store_is_present(
&empty.to_string_lossy(),
"provider_budgets"
));

// A present file WITH the table reads as present.
let seeded = dir.path().join("seeded.db");
let conn = rusqlite::Connection::open(&seeded).unwrap();
conn.execute_batch(
"CREATE TABLE provider_budgets (
provider TEXT PRIMARY KEY,
limit_usd REAL,
window TEXT,
window_start INTEGER,
current_spend_usd REAL NOT NULL DEFAULT 0.0,
updated_at INTEGER
);",
)
.unwrap();
drop(conn);
assert!(store_is_present(
&seeded.to_string_lossy(),
"provider_budgets"
));
}

#[test]
fn missing_budgets_store_sets_provider_spend_caveat() {
let dir = tempfile::tempdir().expect("temp dir");
let logs_db = dir.path().join("logs.db");
let conn = rusqlite::Connection::open(&logs_db).unwrap();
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
cost REAL NOT NULL
);",
)
.unwrap();
drop(conn);
let range = ValidatedRange { start_secs: 0, end_secs: 86_400 };

let report = fetch_reconciliation(
&logs_db.to_string_lossy(),
&dir.path().join("budgets.db").to_string_lossy(),
&dir.path().join("keys.db").to_string_lossy(),
range,
)
.unwrap();

// Req 20.1: the missing provider store is not an aligned zero.
assert_eq!(report.provider_spend.cost_micro_usd, 0);
assert!(
report.provider_spend.caveat,
"a missing budgets store must set the caveat"
);
assert_eq!(report.provider_spend.window_start, range.start_secs);
assert_eq!(report.provider_spend.window_end, range.end_secs);
assert_eq!(report.key_usage.cost_micro_usd, 0);
}
}
