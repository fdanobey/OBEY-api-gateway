//! SQLite-backed persistence for virtual keys (`keys.db`).
//!
//! This module owns the schema for the `virtual_keys` and `virtual_key_usage`
//! tables, and provides the CRUD operations used by the higher-level
//! [`super::VirtualKeyManager`]. The connection is wrapped in an
//! `Arc<Mutex<Connection>>` to match the pattern used by the request logger.
//!
//! Timestamps are stored as UTC epoch seconds (`INTEGER`) and converted to and
//! from [`chrono::DateTime<Utc>`] at the boundary.

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use rusqlite::types::Type as SqlType;
use rusqlite::{params, Connection, Row};

use super::budget::{accrue_credit, clamp_credit, window_expired};
use super::models::{BudgetWindow, KeyStatus, UsageAggregate, UsageRecord};

/// Errors produced by the [`KeyStore`].
#[derive(Debug, thiserror::Error)]
pub enum KeyStoreError {
    #[error("Database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid stored data: {0}")]
    InvalidData(String),
}

/// A full row of the `virtual_keys` table.
///
/// This is the persistence-layer representation. Higher layers convert this
/// into `AuthenticatedKey` / `VirtualKeyInfo` as needed (later tasks).
#[derive(Debug, Clone, PartialEq)]
pub struct StoredVirtualKey {
    /// UUID v4 primary key.
    pub id: String,
    /// SHA-256 hash of the full key value, used for authentication lookups.
    pub key_hash: String,
    /// First 8 characters of the key value, for masked display.
    pub key_prefix: String,
    /// AES-256-GCM encrypted full key value.
    pub encrypted_key: String,
    pub name: Option<String>,
    pub status: KeyStatus,
    pub budget_limit_usd: Option<f64>,
    pub token_budget: Option<u64>,
    pub budget_window: Option<BudgetWindow>,
    pub current_spend_usd: f64,
    pub current_tokens_used: u64,
    pub window_start: Option<DateTime<Utc>>,
    pub requests_per_minute: Option<u32>,
    pub tokens_per_minute: Option<u64>,
    pub max_output_tokens: Option<u32>,
    pub model_access_list: Option<Vec<String>>,
    pub loop_detection: Option<crate::loop_detection::VkLoopConfig>,
    pub expires_at: Option<DateTime<Utc>>,
    pub created_at: DateTime<Utc>,
    pub last_used_at: Option<DateTime<Utc>>,
pub request_count: u64,
/// Admission priority class (0-1000); 0 is the default class.
pub priority: u16,
/// Budget carryover flag (budget-carryover, design D2): when true, a
/// window expiry accrues the window's remaining allowance as durable
/// credit. `false` (the migration default) keeps pre-feature behavior.
pub budget_carryover: bool,
/// Durable accrued carryover credit, USD (design D2). Always `0.0`
/// while the flag is off; capped at `(CARRYOVER_CAP_MULTIPLIER − 1) ×
/// budget_limit_usd` by the accrual and update paths.
pub carryover_credit: f64,
}

/// Durable budget facts for one key, read without mutation for
/// budget-alert evaluation (budget-alerts-unified-webhooks, Task 6).
/// Carries key id/name ONLY — never the hashed or encrypted key value
/// (Req 1.2: events and logs must never contain the `vk_` secret).
#[derive(Debug, Clone, PartialEq)]
pub struct KeyBudgetState {
pub key_id: String,
pub name: Option<String>,
pub budget_limit_usd: Option<f64>,
pub budget_window: Option<BudgetWindow>,
pub current_spend_usd: f64,
pub window_start: Option<DateTime<Utc>>,
/// Budget carryover flag (budget-carryover, Task 5 / design D5): when
/// true, alert evaluation and forecasts consume the effective limit
/// (base + credit) instead of the base limit alone (Req 4.3). `false`
/// (the migration default) keeps every payload and evaluation on the
/// pre-feature base-limit path.
pub budget_carryover: bool,
/// Durable accrued carryover credit, USD (Req 4.4): surfaced so event
/// payloads for carryover-on scopes can expose the credit. Always
/// `0.0` while the flag is off.
pub carryover_credit: f64,
}

/// Durable post-reset state plus the cleared prior values, returned by
/// [`KeyStore::reset_window_counters_with_carryover`]. Mirrors what
/// [`KeyStore::hard_reset_window_counters`] reports (spend and
/// tokens) plus the carryover facts the budget-check and admin-reset
/// callers need (the new anchor and the pre/post credit).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarryoverResetOutcome {
/// The new window anchor this reset stamped (`window_start`).
pub window_start: DateTime<Utc>,
/// Post-reset durable carryover credit: the accrued credit when the flag
/// is on, `0.0` otherwise.
pub carryover_credit: f64,
/// The expired window's spend before this reset zeroed it.
pub prior_spend_usd: f64,
/// The expired window's token usage before this reset zeroed it.
pub prior_tokens_used: u64,
/// The stored credit before this reset applied accrual or zeroing.
pub prior_credit_usd: f64,
}

/// Partial update descriptor for [`KeyStore::update_key`].
///
/// Each field uses `Option` to indicate "leave unchanged" (`None`). Nullable
/// columns use `Option<Option<T>>` so callers can distinguish "unchanged"
/// (`None`) from "set to NULL" (`Some(None)`) and "set to a value"
/// (`Some(Some(v))`).
#[derive(Debug, Clone, Default)]
pub struct KeyUpdates {
    pub name: Option<Option<String>>,
    pub status: Option<KeyStatus>,
    pub budget_limit_usd: Option<Option<f64>>,
    pub token_budget: Option<Option<u64>>,
    pub budget_window: Option<Option<BudgetWindow>>,
    pub requests_per_minute: Option<Option<u32>>,
    pub tokens_per_minute: Option<Option<u64>>,
    pub max_output_tokens: Option<Option<u32>>,
    pub model_access_list: Option<Option<Vec<String>>>,
    pub loop_detection: Option<Option<crate::loop_detection::VkLoopConfig>>,
    pub expires_at: Option<Option<DateTime<Utc>>>,
    pub window_start: Option<Option<DateTime<Utc>>>,
    pub current_spend_usd: Option<f64>,
    pub current_tokens_used: Option<u64>,
    pub last_used_at: Option<Option<DateTime<Utc>>>,
    pub request_count: Option<u64>,
/// Priority class; `None` leaves it unchanged, `Some(None)` resets to 0,
/// `Some(Some(v))` sets it to `v`.
pub priority: Option<Option<u16>>,
/// Carryover flag; `None` leaves it unchanged, `Some(false)` disables
/// carryover AND zeroes the stored credit in the same transaction
/// (Req 1.4). Single-`Option` like `current_spend_usd`: the column is
/// NOT NULL, so there is no NULL target to distinguish.
pub budget_carryover: Option<bool>,
/// Carryover credit; `None` leaves it unchanged, `Some(v)` sets it.
/// Ordinarily written by the accrual reset; an explicit set is combined
/// with the flag-clear zeroing and limit-change clamp (Req 1.6) inside
/// one transaction by [`KeyStore::update_key`].
pub carryover_credit: Option<f64>,
}

impl KeyUpdates {
    /// Returns `true` when no fields are set (the update would be a no-op).
    fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.status.is_none()
            && self.budget_limit_usd.is_none()
            && self.token_budget.is_none()
            && self.budget_window.is_none()
        && self.requests_per_minute.is_none()
        && self.tokens_per_minute.is_none()
        && self.max_output_tokens.is_none()
        && self.model_access_list.is_none()
            && self.loop_detection.is_none()
            && self.expires_at.is_none()
            && self.window_start.is_none()
            && self.current_spend_usd.is_none()
            && self.current_tokens_used.is_none()
            && self.last_used_at.is_none()
&& self.request_count.is_none()
&& self.priority.is_none()
&& self.budget_carryover.is_none()
&& self.carryover_credit.is_none()
}
}

/// SQLite-backed key store. Cheaply cloneable via the shared connection handle.
pub struct KeyStore {
    conn: Arc<Mutex<Connection>>,
}

impl KeyStore {
    /// Open (or create) the database at `db_path`, run schema migration, and
    /// enable foreign-key enforcement so `ON DELETE CASCADE` works.
    pub fn new(db_path: &Path) -> Result<Self, KeyStoreError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let conn = Connection::open(db_path)?;
        // Every method below serializes on a single `Mutex<Connection>` and is
        // called from async request paths (auth lookups, per-response usage
        // writes). In the default rollback-journal mode with `synchronous=FULL`
        // each commit costs several `fsync`s, so a burst of usage writes can
        // park every Tokio worker thread on this one connection. WAL +
        // `synchronous=NORMAL` removes the per-commit fsync, and `busy_timeout`
        // makes lock contention wait rather than fail immediately. This matches
        // `ResponsesStore::new` and `AssistantsStore::new`.
        conn.busy_timeout(Duration::from_secs(5))?;
        // CASCADE deletes require foreign keys to be enabled per-connection.
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        Self::create_schema(&conn)?;
        Self::migrate_schema(&conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
        })
    }

    /// Create the schema and indexes if they do not already exist.
    fn create_schema(conn: &Connection) -> Result<(), KeyStoreError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS virtual_keys (
 id TEXT PRIMARY KEY,
 key_hash TEXT NOT NULL UNIQUE,
 key_prefix TEXT NOT NULL,
 encrypted_key TEXT NOT NULL,
 name TEXT,
 status TEXT NOT NULL DEFAULT 'active',
 budget_limit_usd REAL,
 token_budget INTEGER,
 budget_window TEXT,
 current_spend_usd REAL NOT NULL DEFAULT 0.0,
 current_tokens_used INTEGER NOT NULL DEFAULT 0,
 window_start_timestamp INTEGER,
 requests_per_minute INTEGER,
 tokens_per_minute INTEGER,
 max_output_tokens INTEGER,
 model_access_list TEXT,
 loop_detection_json TEXT,
                expires_at INTEGER,
                created_at INTEGER NOT NULL,
last_used_at INTEGER,
request_count INTEGER NOT NULL DEFAULT 0,
priority INTEGER NOT NULL DEFAULT 0,
budget_carryover INTEGER NOT NULL DEFAULT 0,
carryover_credit REAL NOT NULL DEFAULT 0.0
);

            CREATE INDEX IF NOT EXISTS idx_virtual_keys_key_hash ON virtual_keys(key_hash);
            CREATE INDEX IF NOT EXISTS idx_virtual_keys_status ON virtual_keys(status);
            CREATE INDEX IF NOT EXISTS idx_virtual_keys_created_at ON virtual_keys(created_at);
            CREATE INDEX IF NOT EXISTS idx_virtual_keys_name ON virtual_keys(name);

            CREATE TABLE IF NOT EXISTS virtual_key_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                key_id TEXT NOT NULL REFERENCES virtual_keys(id) ON DELETE CASCADE,
                model_group TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost_usd REAL NOT NULL,
                timestamp INTEGER NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_usage_key_id ON virtual_key_usage(key_id);
            CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON virtual_key_usage(timestamp);
            CREATE INDEX IF NOT EXISTS idx_usage_key_timestamp ON virtual_key_usage(key_id, timestamp);",
        )?;

        Ok(())
    }

    fn migrate_schema(conn: &Connection) -> Result<(), KeyStoreError> {
        let columns = conn
            .prepare("PRAGMA table_info(virtual_keys)")?
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<Result<Vec<_>, _>>()?;
        if !columns.iter().any(|column| column == "loop_detection_json") {
            conn.execute(
                "ALTER TABLE virtual_keys ADD COLUMN loop_detection_json TEXT",
                [],
            )?;
        }
 if !columns.iter().any(|column| column == "priority") {
 conn.execute(
 "ALTER TABLE virtual_keys ADD COLUMN priority INTEGER NOT NULL DEFAULT 0",
 [],
 )?;
 }
if !columns.iter().any(|column| column == "max_output_tokens") {
conn.execute(
"ALTER TABLE virtual_keys ADD COLUMN max_output_tokens INTEGER",
[],
)?;
}
if !columns.iter().any(|column| column == "budget_carryover") {
conn.execute(
"ALTER TABLE virtual_keys ADD COLUMN budget_carryover INTEGER NOT NULL DEFAULT 0",
[],
)?;
}
if !columns.iter().any(|column| column == "carryover_credit") {
conn.execute(
"ALTER TABLE virtual_keys ADD COLUMN carryover_credit REAL NOT NULL DEFAULT 0.0",
[],
)?;
}
Ok(())
    }

    /// Insert a new key row.
    pub fn create_key(&self, key: &StoredVirtualKey) -> Result<(), KeyStoreError> {
        let model_access_json = serialize_model_access(&key.model_access_list)?;
        let loop_detection_json = serialize_loop_detection(&key.loop_detection)?;
        let conn = self.conn.lock().expect("keys.db mutex poisoned");

        conn.execute(
"INSERT INTO virtual_keys (
id, key_hash, key_prefix, encrypted_key, name, status,
budget_limit_usd, token_budget, budget_window,
current_spend_usd, current_tokens_used, window_start_timestamp,
requests_per_minute, tokens_per_minute, model_access_list,
loop_detection_json, expires_at, created_at, last_used_at, request_count,
priority, max_output_tokens, budget_carryover, carryover_credit
) VALUES (
?1, ?2, ?3, ?4, ?5, ?6,
?7, ?8, ?9,
?10, ?11, ?12,
?13, ?14, ?15,
?16, ?17, ?18, ?19, ?20,
?21, ?22, ?23, ?24
)",
 params![
 key.id,
 key.key_hash,
 key.key_prefix,
 key.encrypted_key,
 key.name,
 key_status_to_str(&key.status),
 key.budget_limit_usd,
 key.token_budget.map(|v| v as i64),
 key.budget_window.as_ref().map(budget_window_to_str),
 key.current_spend_usd,
 key.current_tokens_used as i64,
 key.window_start.map(|t| t.timestamp()),
 key.requests_per_minute.map(|v| v as i64),
 key.tokens_per_minute.map(|v| v as i64),
 model_access_json,
 loop_detection_json,
 key.expires_at.map(|t| t.timestamp()),
 key.created_at.timestamp(),
 key.last_used_at.map(|t| t.timestamp()),
 key.request_count as i64,
key.priority as i64,
key.max_output_tokens.map(|v| v as i64),
key.budget_carryover as i64,
key.carryover_credit,
],
)?;

        Ok(())
    }

    /// Look up a key by its SHA-256 hash (authentication path).
    pub fn get_key_by_hash(
        &self,
        key_hash: &str,
    ) -> Result<Option<StoredVirtualKey>, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        let mut stmt = conn.prepare(&format!(
            "SELECT {SELECT_COLUMNS} FROM virtual_keys WHERE key_hash = ?1"
        ))?;
        let mut rows = stmt.query_map(params![key_hash], row_to_stored_key)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Look up a key by its UUID.
    pub fn get_key_by_id(&self, id: &str) -> Result<Option<StoredVirtualKey>, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        let mut stmt = conn.prepare(&format!(
            "SELECT {SELECT_COLUMNS} FROM virtual_keys WHERE id = ?1"
        ))?;
        let mut rows = stmt.query_map(params![id], row_to_stored_key)?;
        match rows.next() {
            Some(row) => Ok(Some(row?)),
            None => Ok(None),
        }
    }

    /// Apply a partial update to the key identified by `id`. A no-op when
    /// `updates` contains no set fields.
    pub fn update_key(&self, id: &str, updates: &KeyUpdates) -> Result<(), KeyStoreError> {
        if updates.is_empty() {
            return Ok(());
        }

        let mut assignments: Vec<String> = Vec::new();
        let mut values: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();

        if let Some(name) = &updates.name {
            assignments.push(format!("name = ?{}", values.len() + 1));
            values.push(Box::new(name.clone()));
        }
        if let Some(status) = &updates.status {
            assignments.push(format!("status = ?{}", values.len() + 1));
            values.push(Box::new(key_status_to_str(status).to_string()));
        }
        if let Some(budget) = &updates.budget_limit_usd {
            assignments.push(format!("budget_limit_usd = ?{}", values.len() + 1));
            values.push(Box::new(*budget));
        }
        if let Some(token_budget) = &updates.token_budget {
            assignments.push(format!("token_budget = ?{}", values.len() + 1));
            values.push(Box::new(token_budget.map(|v| v as i64)));
        }
        if let Some(window) = &updates.budget_window {
            assignments.push(format!("budget_window = ?{}", values.len() + 1));
            values.push(Box::new(window.as_ref().map(budget_window_to_str)));
        }
        if let Some(rpm) = &updates.requests_per_minute {
            assignments.push(format!("requests_per_minute = ?{}", values.len() + 1));
            values.push(Box::new(rpm.map(|v| v as i64)));
        }
 if let Some(tpm) = &updates.tokens_per_minute {
 assignments.push(format!("tokens_per_minute = ?{}", values.len() + 1));
 values.push(Box::new(tpm.map(|v| v as i64)));
 }
 if let Some(max_output_tokens) = &updates.max_output_tokens {
 assignments.push(format!("max_output_tokens = ?{}", values.len() + 1));
 values.push(Box::new(max_output_tokens.map(|v| v as i64)));
 }
 if let Some(model_access) = &updates.model_access_list {
            assignments.push(format!("model_access_list = ?{}", values.len() + 1));
            values.push(Box::new(serialize_model_access(model_access)?));
        }
        if let Some(loop_detection) = &updates.loop_detection {
            assignments.push(format!("loop_detection_json = ?{}", values.len() + 1));
            values.push(Box::new(serialize_loop_detection(loop_detection)?));
        }
        if let Some(expires_at) = &updates.expires_at {
            assignments.push(format!("expires_at = ?{}", values.len() + 1));
            values.push(Box::new(expires_at.map(|t| t.timestamp())));
        }
        if let Some(window_start) = &updates.window_start {
            assignments.push(format!("window_start_timestamp = ?{}", values.len() + 1));
            values.push(Box::new(window_start.map(|t| t.timestamp())));
        }
        if let Some(spend) = &updates.current_spend_usd {
            assignments.push(format!("current_spend_usd = ?{}", values.len() + 1));
            values.push(Box::new(*spend));
        }
        if let Some(tokens) = &updates.current_tokens_used {
            assignments.push(format!("current_tokens_used = ?{}", values.len() + 1));
            values.push(Box::new(*tokens as i64));
        }
        if let Some(last_used) = &updates.last_used_at {
            assignments.push(format!("last_used_at = ?{}", values.len() + 1));
            values.push(Box::new(last_used.map(|t| t.timestamp())));
        }
        if let Some(count) = &updates.request_count {
            assignments.push(format!("request_count = ?{}", values.len() + 1));
            values.push(Box::new(*count as i64));
        }
if let Some(priority) = &updates.priority {
assignments.push(format!("priority = ?{}", values.len() + 1));
// Some(None) clears the priority back to the default class 0.
values.push(Box::new(priority.unwrap_or(0) as i64));
}
if let Some(carryover) = &updates.budget_carryover {
assignments.push(format!("budget_carryover = ?{}", values.len() + 1));
values.push(Box::new(*carryover as i64));
}

// Carryover-sensitive updates (flag, explicit credit, or a limit change)
// resolve the final credit against the stored row inside ONE transaction,
// so the flag-clear zeroing (Req 1.4) and the limit-change clamp (Req 1.6)
// commit atomically with the rest of the update. All other updates keep
// the existing single-statement path.
let carryover_sensitive = updates.budget_carryover.is_some()
|| updates.carryover_credit.is_some()
|| updates.budget_limit_usd.is_some();

if carryover_sensitive {
let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
let tx = conn.transaction()?;
// Read the stored flag and credit the new value is resolved against.
// An unknown id keeps update_key's silent no-op contract (the UPDATE
// below would match zero rows).
let current = tx.query_row(
"SELECT budget_carryover, carryover_credit FROM virtual_keys WHERE id = ?1",
params![id],
|row| {
Ok((
row.get::<_, i64>(0)? != 0,
row.get::<_, f64>(1)?,
))
},
);
let (stored_carryover, stored_credit) = match current {
Ok(values) => values,
Err(rusqlite::Error::QueryReturnedNoRows) => {
tx.commit()?;
return Ok(());
}
Err(e) => return Err(e.into()),
};

	// The resolved durable credit. Precedence: flag-off zeroing (a
	// flag-off row must never hold credit — a legacy nonzero credit
	// would silently re-activate when the flag is re-enabled), then the
	// limit-change clamp with carryover on, then the explicit value.
	// The stored value is the source when no explicit credit is supplied.
	let source = updates.carryover_credit.unwrap_or(stored_credit);
	let carry_after = updates.budget_carryover.unwrap_or(stored_carryover);
	let final_credit = if !carry_after {
		// Req 1.4: a flag-off row must never hold credit, whether the
		// flag was just cleared or was already off with legacy credit.
		0.0
	} else {
		match updates.budget_limit_usd {
			// Req 1.6: a new limit with carryover on clamps the credit to
			// the new cap. A cleared limit (flag on with no limit) is
			// invalid upstream; defensively carry no credit.
			Some(Some(new_limit)) => clamp_credit(source, new_limit),
			Some(_) => 0.0,
			None => source,
		}
	};

assignments.push(format!("carryover_credit = ?{}", values.len() + 1));
values.push(Box::new(final_credit));

let sql = format!(
"UPDATE virtual_keys SET {} WHERE id = ?{}",
assignments.join(", "),
values.len() + 1
);
values.push(Box::new(id.to_string()));
let param_refs: Vec<&dyn rusqlite::ToSql> = values.iter().map(|v| v.as_ref()).collect();
tx.execute(&sql, param_refs.as_slice())?;
tx.commit()?;
return Ok(());
}

let sql = format!(
"UPDATE virtual_keys SET {} WHERE id = ?{}",
assignments.join(", "),
values.len() + 1
);
values.push(Box::new(id.to_string()));

let conn = self.conn.lock().expect("keys.db mutex poisoned");
let param_refs: Vec<&dyn rusqlite::ToSql> = values.iter().map(|v| v.as_ref()).collect();
conn.execute(&sql, param_refs.as_slice())?;

Ok(())
}

    /// Delete a key. Associated usage rows are removed via `ON DELETE CASCADE`.
    pub fn delete_key(&self, id: &str) -> Result<(), KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        conn.execute("DELETE FROM virtual_keys WHERE id = ?1", params![id])?;
        Ok(())
    }

    /// Return a page of keys ordered by `created_at` descending, along with the
    /// total number of keys in the store.
    pub fn list_keys(
        &self,
        limit: u32,
        offset: u32,
    ) -> Result<(Vec<StoredVirtualKey>, u64), KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");

        let total: i64 =
            conn.query_row("SELECT COUNT(*) FROM virtual_keys", [], |row| row.get(0))?;

        let mut stmt = conn.prepare(&format!(
            "SELECT {SELECT_COLUMNS} FROM virtual_keys \
             ORDER BY created_at DESC, id DESC LIMIT ?1 OFFSET ?2"
        ))?;
        let keys = stmt
            .query_map(params![limit as i64, offset as i64], row_to_stored_key)?
            .collect::<Result<Vec<_>, _>>()?;

        Ok((keys, total as u64))
    }

    /// Atomically add to the cumulative spend and token counters, bump the
    /// request count, and record the last-used timestamp.
    pub fn update_usage_counters(
        &self,
        id: &str,
        spend_delta: f64,
        tokens_delta: i64,
    ) -> Result<(), KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        conn.execute(
            "UPDATE virtual_keys SET
                current_spend_usd = current_spend_usd + ?1,
                current_tokens_used = current_tokens_used + ?2,
                request_count = request_count + 1,
                last_used_at = ?3
             WHERE id = ?4",
            params![spend_delta, tokens_delta, Utc::now().timestamp(), id],
        )?;
        Ok(())
    }

/// Transactional hard reset of the budget-window counters (Req 3.2).
///
/// ONE transaction: re-read the durable row, unconditionally zero
/// `current_spend_usd`, `current_tokens_used`, and `carryover_credit`
/// (a hard reset can never mint allowance), and stamp
/// `window_start = now`. Returns the previous
/// `{spend_usd, tokens_used, credit_usd}` from the same transaction so
/// the admin reset endpoint echoes exactly what was cleared; `Ok(None)`
/// when the id is unknown. Usage rows, `request_count`, and
/// `last_used_at` are never touched.
pub fn hard_reset_window_counters(
	&self,
	id: &str,
) -> Result<Option<(f64, u64, f64)>, KeyStoreError> {
	let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
	let tx = conn.transaction()?;
	let previous = tx.query_row(
		"SELECT current_spend_usd, current_tokens_used, carryover_credit \
		FROM virtual_keys WHERE id = ?1",
		params![id],
		|row| {
			let spend: f64 = row.get(0)?;
			let tokens: i64 = row.get(1)?;
			let credit: f64 = row.get(2)?;
			Ok((spend, tokens as u64, credit))
		},
	);
	let previous = match previous {
		Ok(values) => Some(values),
		Err(rusqlite::Error::QueryReturnedNoRows) => None,
		Err(e) => return Err(e.into()),
	};
	if previous.is_none() {
		tx.commit()?;
		return Ok(None);
	}
	tx.execute(
		"UPDATE virtual_keys SET
			current_spend_usd = 0.0,
			current_tokens_used = 0,
			carryover_credit = 0.0,
			window_start_timestamp = ?1
		WHERE id = ?2",
		params![Utc::now().timestamp(), id],
	)?;
	tx.commit()?;
	Ok(previous)
}

/// Transactional, carryover-aware window reset (budget-carryover, design
/// D4). ONE transaction: re-read the durable row (spend, tokens, credit,
/// flag, limit, window, anchor), zero the spend and token counters exactly
/// like [`KeyStore::hard_reset_window_counters`], write the
/// accrued credit when the carryover flag is on, and stamp
/// `window_start = now`.
///
/// CAS discipline (Req 3.5): the reset applies only when the durable
/// anchor still shows the expired window the caller observed — i.e. the
/// transaction's re-read finds the window expired at `now`. A concurrent
/// reset (or an externally advanced anchor) already moved the anchor into
/// the current window, so this call lost the compare-and-set: commit the
/// no-op and return `Ok(None)`; the loser re-reads the committed state on
/// its next check and never double-accrues. Unknown ids also return
/// `Ok(None)`.
///
/// Accrual (Req 2.1, D3): `accrue_credit(prior_credit, limit, prior_spend)`
/// computed ONCE from the durable anchor window's facts — a multi-window
/// idle gap accrues once, not per elapsed window (Req 3.6). Flag-off rows
/// behave exactly like `hard_reset_window_counters` in spend/tokens
/// legacy flag-off row with nonzero credit is zeroed: flag-off must mean
/// zero credit.
///
/// _Requirements: 1.3, 1.4, 2.4, 3.1, 3.3, 3.5, 3.6_
pub fn reset_window_counters_with_carryover(
&self,
id: &str,
) -> Result<Option<CarryoverResetOutcome>, KeyStoreError> {
let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
let tx = conn.transaction()?;
let row = tx.query_row(
"SELECT budget_window, window_start_timestamp, current_spend_usd, \
current_tokens_used, budget_carryover, carryover_credit, budget_limit_usd \
FROM virtual_keys WHERE id = ?1",
params![id],
|row| {
let window_str: Option<String> = row.get(0)?;
let budget_window = window_str
.as_deref()
.map(budget_window_from_str)
.transpose()
.map_err(|e| {
rusqlite::Error::FromSqlConversionFailure(0, SqlType::Text, Box::new(e))
})?;
Ok((
budget_window,
row.get::<_, Option<i64>>(1)?,
row.get::<_, f64>(2)?,
row.get::<_, i64>(3)?,
row.get::<_, i64>(4)? != 0,
row.get::<_, f64>(5)?,
row.get::<_, Option<f64>>(6)?,
))
},
);
let (budget_window, window_start_ts, prior_spend, prior_tokens, carryover, prior_credit, limit) =
match row {
Ok(values) => values,
Err(rusqlite::Error::QueryReturnedNoRows) => {
tx.commit()?;
return Ok(None);
}
Err(e) => return Err(e.into()),
};

// CAS on the durable anchor: apply only when the re-read anchor still
// shows the expired window the caller observed. The flag on a row
// without a window or anchor never resets here (lifetime budgets never
// reset, Req 1.5).
let now = Utc::now();
let anchor = window_start_ts.and_then(|ts| DateTime::from_timestamp(ts, 0));
let still_expired = match (budget_window.as_ref(), anchor) {
(Some(window), Some(anchor)) => window_expired(window, anchor, now),
_ => false,
};
if !still_expired {
tx.commit()?;
return Ok(None);
}

// Flag on: accrue once from the anchor window's facts. A flag-on row
// without a limit cannot exist (validated upstream); defensively a
// missing limit behaves as zero (accrue_credit returns 0.0). Flag off:
// zero the credit — flag-off must mean zero credit (Req 1.3/1.4).
let new_credit = if carryover {
accrue_credit(prior_credit, limit.unwrap_or(0.0), prior_spend)
} else {
0.0
};

tx.execute(
"UPDATE virtual_keys SET
current_spend_usd = 0.0,
current_tokens_used = 0,
carryover_credit = ?1,
window_start_timestamp = ?2
WHERE id = ?3",
params![new_credit, now.timestamp(), id],
)?;
tx.commit()?;
Ok(Some(CarryoverResetOutcome {
window_start: now,
carryover_credit: new_credit,
prior_spend_usd: prior_spend,
prior_tokens_used: prior_tokens as u64,
prior_credit_usd: prior_credit,
}))
}

/// Pure getter: the durable budget facts for one key, without mutation
/// (budget-alerts-unified-webhooks, Task 6 / Req 1.2). Returns `None`
/// when the id is unknown. Reads only alert-safe columns — never the
/// hashed or encrypted key value.
pub fn get_key_budget_state(
    &self,
    id: &str,
) -> Result<Option<KeyBudgetState>, KeyStoreError> {
let conn = self.conn.lock().expect("keys.db mutex poisoned");
let row = conn.query_row(
"SELECT id, name, budget_limit_usd, budget_window, current_spend_usd, \
window_start_timestamp, budget_carryover, carryover_credit \
FROM virtual_keys WHERE id = ?1",
params![id],
|row| {
let budget_window_str: Option<String> = row.get(3)?;
let budget_window = match budget_window_str {
Some(s) => Some(budget_window_from_str(&s).map_err(|e| {
rusqlite::Error::FromSqlConversionFailure(3, SqlType::Text, Box::new(e))
})?),
None => None,
};
let window_start_ts: Option<i64> = row.get(5)?;
let budget_carryover: i64 = row.get(6)?;
Ok(KeyBudgetState {
key_id: row.get(0)?,
name: row.get(1)?,
budget_limit_usd: row.get(2)?,
budget_window,
current_spend_usd: row.get(4)?,
window_start: window_start_ts.and_then(|ts| DateTime::from_timestamp(ts, 0)),
budget_carryover: budget_carryover != 0,
carryover_credit: row.get(7)?,
})
},
);
    match row {
        Ok(state) => Ok(Some(state)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Pure getter: the durable budget facts for every key, ordered by id
/// (startup VK alert seeding, Task 6 / Reqs 1.2, 4.6). Reads only
/// alert-safe columns — never the hashed or encrypted key value.
pub fn list_key_budget_states(&self) -> Result<Vec<KeyBudgetState>, KeyStoreError> {
let conn = self.conn.lock().expect("keys.db mutex poisoned");
let mut stmt = conn.prepare(
"SELECT id, name, budget_limit_usd, budget_window, current_spend_usd, \
window_start_timestamp, budget_carryover, carryover_credit \
FROM virtual_keys ORDER BY id",
)?;
let states = stmt
.query_map([], |row| {
let budget_window_str: Option<String> = row.get(3)?;
let budget_window = match budget_window_str {
Some(s) => Some(budget_window_from_str(&s).map_err(|e| {
rusqlite::Error::FromSqlConversionFailure(3, SqlType::Text, Box::new(e))
})?),
None => None,
};
let window_start_ts: Option<i64> = row.get(5)?;
let budget_carryover: i64 = row.get(6)?;
Ok(KeyBudgetState {
key_id: row.get(0)?,
name: row.get(1)?,
budget_limit_usd: row.get(2)?,
budget_window,
current_spend_usd: row.get(4)?,
window_start: window_start_ts.and_then(|ts| DateTime::from_timestamp(ts, 0)),
budget_carryover: budget_carryover != 0,
carryover_credit: row.get(7)?,
})
})?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(states)
}

/// Insert a single usage row into `virtual_key_usage`.
    ///
    /// Records the per-request breakdown (model group/model, token counts,
    /// computed cost, UTC timestamp) used for later aggregation. The caller is
    /// responsible for advancing the key's cumulative counters (see
    /// [`KeyStore::update_usage_counters`]).
    ///
    /// _Requirements: 9.1, 9.6_
    pub fn insert_usage_record(&self, record: &UsageRecord) -> Result<(), KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        conn.execute(
            "INSERT INTO virtual_key_usage (
                key_id, model_group, model, input_tokens, output_tokens,
                cost_usd, timestamp
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                record.key_id,
                record.model_group,
                record.model,
                record.input_tokens as i64,
                record.output_tokens as i64,
                record.cost_usd,
                record.timestamp.timestamp(),
            ],
        )?;
        Ok(())
    }

    /// Aggregate usage rows for `key_id` whose timestamp falls within
    /// `[start, end]` inclusive.
    ///
    /// Sums `cost_usd`, `input_tokens`, and `output_tokens`, and counts the
    /// matching rows. Returns zero values when no rows fall in the range.
    ///
    /// _Requirements: 9.2, 9.4_
    pub fn query_aggregate(
        &self,
        key_id: &str,
        start: DateTime<Utc>,
        end: DateTime<Utc>,
    ) -> Result<UsageAggregate, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        // COALESCE guards against NULL SUMs when no rows match; COUNT(*) is
        // already 0 in that case. Bounds are inclusive on both ends.
        let aggregate = conn.query_row(
            "SELECT
                COALESCE(SUM(cost_usd), 0.0),
                COALESCE(SUM(input_tokens), 0),
                COALESCE(SUM(output_tokens), 0),
                COUNT(*)
             FROM virtual_key_usage
             WHERE key_id = ?1 AND timestamp >= ?2 AND timestamp <= ?3",
            params![key_id, start.timestamp(), end.timestamp()],
            |row| {
                let total_spend_usd: f64 = row.get(0)?;
                let total_input_tokens: i64 = row.get(1)?;
                let total_output_tokens: i64 = row.get(2)?;
                let total_requests: i64 = row.get(3)?;
                Ok(UsageAggregate {
                    total_spend_usd,
                    total_input_tokens: total_input_tokens as u64,
                    total_output_tokens: total_output_tokens as u64,
                    total_requests: total_requests as u64,
                })
            },
        )?;
        Ok(aggregate)
    }
}

/// Column list shared by all `SELECT` statements, kept in sync with
/// [`row_to_stored_key`].
const SELECT_COLUMNS: &str = "id, key_hash, key_prefix, encrypted_key, name, status, \
budget_limit_usd, token_budget, budget_window, current_spend_usd, \
current_tokens_used, window_start_timestamp, requests_per_minute, \
tokens_per_minute, max_output_tokens, model_access_list, loop_detection_json, expires_at, created_at, \
last_used_at, request_count, priority, budget_carryover, carryover_credit";

/// Map a row (selected via [`SELECT_COLUMNS`]) into a [`StoredVirtualKey`].
fn row_to_stored_key(row: &Row) -> rusqlite::Result<StoredVirtualKey> {
 let status_str: String = row.get(5)?;
 let status = key_status_from_str(&status_str)
 .map_err(|e| rusqlite::Error::FromSqlConversionFailure(5, SqlType::Text, Box::new(e)))?;

 let budget_window_str: Option<String> = row.get(8)?;
 let budget_window = match budget_window_str {
 Some(s) => Some(budget_window_from_str(&s).map_err(|e| {
 rusqlite::Error::FromSqlConversionFailure(8, SqlType::Text, Box::new(e))
 })?),
 None => None,
 };

 let model_access_json: Option<String> = row.get(15)?;
 let model_access_list = match model_access_json {
 Some(json) => Some(serde_json::from_str::<Vec<String>>(&json).map_err(|e| {
 rusqlite::Error::FromSqlConversionFailure(15, SqlType::Text, Box::new(e))
 })?),
 None => None,
 };

 let loop_detection_json: Option<String> = row.get(16)?;
 let loop_detection = match loop_detection_json {
 Some(json) => Some(serde_json::from_str(&json).map_err(|error| {
 rusqlite::Error::FromSqlConversionFailure(16, SqlType::Text, Box::new(error))
 })?),
 None => None,
 };
 let token_budget: Option<i64> = row.get(7)?;
 let requests_per_minute: Option<i64> = row.get(12)?;
 let tokens_per_minute: Option<i64> = row.get(13)?;
 let max_output_tokens: Option<i64> = row.get(14)?;
 let window_start_ts: Option<i64> = row.get(11)?;
 let expires_at_ts: Option<i64> = row.get(17)?;
 let created_at_ts: i64 = row.get(18)?;
 let last_used_at_ts: Option<i64> = row.get(19)?;
 let current_tokens_used: i64 = row.get(10)?;
 let request_count: i64 = row.get(20)?;
let priority: i64 = row.get(21)?;
// The column is NOT NULL DEFAULT 0; clamp defensively so a corrupted
// row still maps into the validated 0-1000 domain instead of failing
// the read.
let priority = priority.clamp(0, 1000) as u16;
let budget_carryover: i64 = row.get(22)?;
let carryover_credit: f64 = row.get(23)?;

    Ok(StoredVirtualKey {
        id: row.get(0)?,
        key_hash: row.get(1)?,
        key_prefix: row.get(2)?,
        encrypted_key: row.get(3)?,
        name: row.get(4)?,
        status,
        budget_limit_usd: row.get(6)?,
        token_budget: token_budget.map(|v| v as u64),
        budget_window,
        current_spend_usd: row.get(9)?,
        current_tokens_used: current_tokens_used as u64,
 window_start: epoch_to_datetime_opt(window_start_ts, 11)?,
 requests_per_minute: requests_per_minute.map(|v| v as u32),
 tokens_per_minute: tokens_per_minute.map(|v| v as u64),
 max_output_tokens: max_output_tokens.map(|v| v as u32),
 model_access_list,
 loop_detection,
 expires_at: epoch_to_datetime_opt(expires_at_ts, 17)?,
 created_at: epoch_to_datetime(created_at_ts, 18)?,
 last_used_at: epoch_to_datetime_opt(last_used_at_ts, 19)?,
request_count: request_count as u64,
priority,
budget_carryover: budget_carryover != 0,
carryover_credit,
})
}

fn epoch_to_datetime(secs: i64, col: usize) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::from_timestamp(secs, 0).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            col,
            SqlType::Integer,
            Box::new(KeyStoreError::InvalidData(format!(
                "invalid epoch timestamp: {secs}"
            ))),
        )
    })
}

fn epoch_to_datetime_opt(secs: Option<i64>, col: usize) -> rusqlite::Result<Option<DateTime<Utc>>> {
    match secs {
        Some(s) => Ok(Some(epoch_to_datetime(s, col)?)),
        None => Ok(None),
    }
}

fn serialize_model_access(list: &Option<Vec<String>>) -> Result<Option<String>, KeyStoreError> {
    match list {
        Some(items) => Ok(Some(serde_json::to_string(items)?)),
        None => Ok(None),
    }
}

fn serialize_loop_detection(
    config: &Option<crate::loop_detection::VkLoopConfig>,
) -> Result<Option<String>, KeyStoreError> {
    match config {
        Some(config) => Ok(Some(serde_json::to_string(config)?)),
        None => Ok(None),
    }
}

fn key_status_to_str(status: &KeyStatus) -> &'static str {
    match status {
        KeyStatus::Active => "active",
        KeyStatus::Expired => "expired",
        KeyStatus::Revoked => "revoked",
    }
}

fn key_status_from_str(s: &str) -> Result<KeyStatus, KeyStoreError> {
    match s {
        "active" => Ok(KeyStatus::Active),
        "expired" => Ok(KeyStatus::Expired),
        "revoked" => Ok(KeyStatus::Revoked),
        other => Err(KeyStoreError::InvalidData(format!(
            "unknown key status: {other}"
        ))),
    }
}

fn budget_window_to_str(window: &BudgetWindow) -> &'static str {
    match window {
        BudgetWindow::Daily => "daily",
        BudgetWindow::Weekly => "weekly",
        BudgetWindow::Monthly => "monthly",
    }
}

fn budget_window_from_str(s: &str) -> Result<BudgetWindow, KeyStoreError> {
    match s {
        "daily" => Ok(BudgetWindow::Daily),
        "weekly" => Ok(BudgetWindow::Weekly),
        "monthly" => Ok(BudgetWindow::Monthly),
        other => Err(KeyStoreError::InvalidData(format!(
            "unknown budget window: {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;
    use tempfile::NamedTempFile;

    fn temp_store() -> (KeyStore, NamedTempFile) {
        let temp = NamedTempFile::new().unwrap();
        let store = KeyStore::new(temp.path()).unwrap();
        (store, temp)
    }

    fn ts(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn sample_key(id: &str, created_at: i64) -> StoredVirtualKey {
        StoredVirtualKey {
            id: id.to_string(),
            key_hash: format!("hash-{id}"),
            key_prefix: "vk_12345".to_string(),
            encrypted_key: format!("enc-{id}"),
            name: Some(format!("key {id}")),
            status: KeyStatus::Active,
            budget_limit_usd: Some(100.0),
            token_budget: Some(50_000),
            budget_window: Some(BudgetWindow::Daily),
            current_spend_usd: 0.0,
            current_tokens_used: 0,
            window_start: Some(ts(created_at)),
 requests_per_minute: Some(60),
 tokens_per_minute: Some(10_000),
 max_output_tokens: Some(4_096),
 model_access_list: Some(vec!["gpt-4".to_string(), "claude".to_string()]),
            loop_detection: None,
            expires_at: Some(ts(created_at + 86_400)),
            created_at: ts(created_at),
last_used_at: None,
request_count: 0,
priority: 0,
budget_carryover: false,
carryover_credit: 0.0,
}
}

    #[test]
    fn migrates_existing_virtual_keys_table_with_loop_detection_column() {
        let temp = NamedTempFile::new().unwrap();
        {
            let conn = Connection::open(temp.path()).unwrap();
            conn.execute_batch(
                "CREATE TABLE virtual_keys (
                id TEXT PRIMARY KEY,
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                encrypted_key TEXT NOT NULL,
                name TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                budget_limit_usd REAL,
                token_budget INTEGER,
                budget_window TEXT,
                current_spend_usd REAL NOT NULL DEFAULT 0.0,
                current_tokens_used INTEGER NOT NULL DEFAULT 0,
                window_start_timestamp INTEGER,
                requests_per_minute INTEGER,
                tokens_per_minute INTEGER,
                model_access_list TEXT,
                expires_at INTEGER,
                created_at INTEGER NOT NULL,
                last_used_at INTEGER,
                request_count INTEGER NOT NULL DEFAULT 0
            );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO virtual_keys (id, key_hash, key_prefix, encrypted_key, created_at)
                VALUES ('legacy', 'hash-legacy', 'vk_legacy', 'enc-legacy', 1700000000)",
                [],
            )
            .unwrap();
        }

        let store = KeyStore::new(temp.path()).unwrap();
        let conn = store.conn.lock().unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(virtual_keys)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.iter().any(|column| column == "loop_detection_json"));
        assert!(columns.iter().any(|column| column == "priority"));
        // Additive migration: the new column backfills existing rows with 0.
        let default_priority: i64 = conn
            .query_row(
                "SELECT priority FROM virtual_keys WHERE id = 'legacy'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(default_priority, 0);
    }

    /// Output-caps: a database created before the `max_output_tokens` column
    /// existed migrates additively, and the backfilled value reads as unset.
    #[test]
    fn migrates_existing_virtual_keys_table_with_max_output_tokens_column() {
        let temp = NamedTempFile::new().unwrap();
        {
            let conn = Connection::open(temp.path()).unwrap();
            conn.execute_batch(
                "CREATE TABLE virtual_keys (
                id TEXT PRIMARY KEY,
                key_hash TEXT NOT NULL UNIQUE,
                key_prefix TEXT NOT NULL,
                encrypted_key TEXT NOT NULL,
                name TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                budget_limit_usd REAL,
                token_budget INTEGER,
                budget_window TEXT,
                current_spend_usd REAL NOT NULL DEFAULT 0.0,
                current_tokens_used INTEGER NOT NULL DEFAULT 0,
                window_start_timestamp INTEGER,
                requests_per_minute INTEGER,
                tokens_per_minute INTEGER,
                model_access_list TEXT,
                expires_at INTEGER,
                created_at INTEGER NOT NULL,
                last_used_at INTEGER,
                request_count INTEGER NOT NULL DEFAULT 0,
                priority INTEGER NOT NULL DEFAULT 0
            );",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO virtual_keys (id, key_hash, key_prefix, encrypted_key, created_at)
             VALUES ('legacy', 'hash-legacy2', 'vk_legacy', 'enc-legacy', 1700000000)",
                [],
            )
            .unwrap();
        }

        let store = KeyStore::new(temp.path()).unwrap();
        let conn = store.conn.lock().unwrap();
        let columns = conn
            .prepare("PRAGMA table_info(virtual_keys)")
            .unwrap()
            .query_map([], |row| row.get::<_, String>(1))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(columns.iter().any(|column| column == "max_output_tokens"));
        // The pre-existing row reads as unset (NULL).
let backfilled: Option<i64> = conn
.query_row(
"SELECT max_output_tokens FROM virtual_keys WHERE id = 'legacy'",
[],
|row| row.get(0),
)
.unwrap();
assert!(backfilled.is_none());
}

/// Budget-carryover (design D2): a database created before the two
/// carryover columns existed migrates additively; existing values are
/// untouched and the backfilled defaults read as feature-off/zero.
#[test]
fn migrates_existing_virtual_keys_table_with_carryover_columns() {
let temp = NamedTempFile::new().unwrap();
{
let conn = Connection::open(temp.path()).unwrap();
conn.execute_batch(
"CREATE TABLE virtual_keys (
id TEXT PRIMARY KEY,
key_hash TEXT NOT NULL UNIQUE,
key_prefix TEXT NOT NULL,
encrypted_key TEXT NOT NULL,
name TEXT,
status TEXT NOT NULL DEFAULT 'active',
budget_limit_usd REAL,
token_budget INTEGER,
budget_window TEXT,
current_spend_usd REAL NOT NULL DEFAULT 0.0,
current_tokens_used INTEGER NOT NULL DEFAULT 0,
window_start_timestamp INTEGER,
requests_per_minute INTEGER,
tokens_per_minute INTEGER,
max_output_tokens INTEGER,
model_access_list TEXT,
loop_detection_json TEXT,
expires_at INTEGER,
created_at INTEGER NOT NULL,
last_used_at INTEGER,
request_count INTEGER NOT NULL DEFAULT 0,
priority INTEGER NOT NULL DEFAULT 0
);",
)
.unwrap();
conn.execute(
"INSERT INTO virtual_keys (
id, key_hash, key_prefix, encrypted_key, name, status,
budget_limit_usd, budget_window, current_spend_usd, current_tokens_used,
window_start_timestamp, created_at
) VALUES (
'legacy', 'hash-legacy3', 'vk_legacy', 'enc-legacy', 'legacy key', 'active',
75.0, 'daily', 12.5, 300,
1700000000, 1700000000
)",
[],
)
.unwrap();
}

let store = KeyStore::new(temp.path()).unwrap();
let conn = store.conn.lock().unwrap();
let columns = conn
.prepare("PRAGMA table_info(virtual_keys)")
.unwrap()
.query_map([], |row| row.get::<_, String>(1))
.unwrap()
.collect::<Result<Vec<_>, _>>()
.unwrap();
assert!(columns.iter().any(|column| column == "budget_carryover"));
assert!(columns.iter().any(|column| column == "carryover_credit"));
// Additive migration: existing values untouched, defaults backfilled.
let (spend, limit, flag, credit): (f64, Option<f64>, i64, f64) = conn
.query_row(
"SELECT current_spend_usd, budget_limit_usd, budget_carryover, \
carryover_credit FROM virtual_keys WHERE id = 'legacy'",
[],
|row| {
Ok((
row.get(0)?,
row.get(1)?,
row.get(2)?,
row.get(3)?,
))
},
)
.unwrap();
assert_eq!(spend, 12.5);
assert_eq!(limit, Some(75.0));
assert_eq!(flag, 0);
assert_eq!(credit, 0.0);
drop(conn);

// The full read model maps the backfilled row as feature-off/zero.
let loaded = store.get_key_by_id("legacy").unwrap().unwrap();
assert!(!loaded.budget_carryover);
assert_eq!(loaded.carryover_credit, 0.0);
assert_eq!(loaded.current_spend_usd, 12.5);
assert_eq!(loaded.budget_limit_usd, Some(75.0));
}

    /// Req 1.2 / Task 1: a key created without an explicit priority persists
    /// as 0, and an explicit priority round-trips through the store.
    #[test]
    fn priority_round_trips_and_defaults_to_zero() {
        let (store, _tmp) = temp_store();

        let mut key = sample_key("id-prio", 1_700_000_800);
        key.priority = 500;
        store.create_key(&key).unwrap();
        assert_eq!(store.get_key_by_id("id-prio").unwrap().unwrap().priority, 500);
        assert_eq!(
            store.get_key_by_hash("hash-id-prio").unwrap().unwrap().priority,
            500
        );

        // Default 0 (Req 1.2).
        store.create_key(&sample_key("id-prio0", 1_700_000_801)).unwrap();
        assert_eq!(
            store.get_key_by_id("id-prio0").unwrap().unwrap().priority,
            0
        );

        // Boundary values 0 and 1000 round-trip (Req 1.3).
        let mut bounded = sample_key("id-prio-bounds", 1_700_000_802);
        bounded.priority = 1000;
        store.create_key(&bounded).unwrap();
        assert_eq!(
            store.get_key_by_id("id-prio-bounds").unwrap().unwrap().priority,
            1000
        );

        // Every list row carries its priority (Req 1.5).
        let (page, total) = store.list_keys(10, 0).unwrap();
        assert_eq!(total, 3);
        let by_id: Vec<(&str, u16)> = page
            .iter()
            .map(|k| (k.id.as_str(), k.priority))
            .collect();
        assert!(by_id.contains(&("id-prio-bounds", 1000)));
        assert!(by_id.contains(&("id-prio", 500)));
        assert!(by_id.contains(&("id-prio0", 0)));
    }

    /// Req 1.4: update semantics for priority — set, clear-to-0
    /// (`Some(None)`), and unchanged (`None`).
    #[test]
    fn priority_update_set_clear_and_unchanged() {
        let (store, _tmp) = temp_store();
        let mut key = sample_key("id-prio-upd", 1_700_000_900);
        key.priority = 42;
        store.create_key(&key).unwrap();

        // Set a new value.
        store
            .update_key(
                "id-prio-upd",
                &KeyUpdates {
                    priority: Some(Some(1000)),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            store.get_key_by_id("id-prio-upd").unwrap().unwrap().priority,
            1000
        );

        // Clear resets to the default class 0 (Some(None), Req 1.4).
        store
            .update_key(
                "id-prio-upd",
                &KeyUpdates {
                    priority: Some(None),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            store.get_key_by_id("id-prio-upd").unwrap().unwrap().priority,
            0
        );

        // None leaves the priority unchanged: re-set a non-zero value
        // first so a surviving 0 cannot pass vacuously.
        store
            .update_key(
                "id-prio-upd",
                &KeyUpdates {
                    priority: Some(Some(1000)),
                    ..Default::default()
                },
            )
            .unwrap();
        store
            .update_key(
                "id-prio-upd",
                &KeyUpdates {
                    name: Some(Some("touched".to_string())),
                    priority: None,
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            store.get_key_by_id("id-prio-upd").unwrap().unwrap().priority,
            1000
        );
        assert_eq!(
            store
                .get_key_by_id("id-prio-upd")
                .unwrap()
                .unwrap()
                .name
                .as_deref(),
            Some("touched")
        );
    }

    #[test]
    fn create_and_get_round_trip() {
        let (store, _tmp) = temp_store();
        let key = sample_key("id-1", 1_700_000_000);
        store.create_key(&key).unwrap();

        let by_id = store.get_key_by_id("id-1").unwrap().unwrap();
        assert_eq!(by_id, key);

        let by_hash = store.get_key_by_hash("hash-id-1").unwrap().unwrap();
        assert_eq!(by_hash, key);
    }

    #[test]
    fn loop_detection_override_round_trips() {
        let (store, _tmp) = temp_store();
        let mut key = sample_key("id-loop", 1_700_000_050);
        key.loop_detection = Some(crate::loop_detection::VkLoopConfig {
            throttle_delay_seconds: Some(9),
            ..Default::default()
        });
        store.create_key(&key).unwrap();

        let loaded = store.get_key_by_id("id-loop").unwrap().unwrap();
        assert_eq!(loaded.loop_detection, key.loop_detection);
    }

    #[test]
    fn get_missing_returns_none() {
        let (store, _tmp) = temp_store();
        assert!(store.get_key_by_id("nope").unwrap().is_none());
        assert!(store.get_key_by_hash("nope").unwrap().is_none());
    }

    #[test]
    fn null_optionals_round_trip() {
        let (store, _tmp) = temp_store();
        let mut key = sample_key("id-null", 1_700_000_100);
        key.name = None;
        key.budget_limit_usd = None;
        key.token_budget = None;
        key.budget_window = None;
        key.window_start = None;
        key.requests_per_minute = None;
        key.tokens_per_minute = None;
        key.model_access_list = None;
        key.expires_at = None;
        key.last_used_at = None;
        store.create_key(&key).unwrap();

        let loaded = store.get_key_by_id("id-null").unwrap().unwrap();
        assert_eq!(loaded, key);
    }

    #[test]
    fn update_key_partial_preserves_omitted() {
        let (store, _tmp) = temp_store();
        let key = sample_key("id-upd", 1_700_000_200);
        store.create_key(&key).unwrap();

        // Change only the name and clear the budget window.
        let updates = KeyUpdates {
            name: Some(Some("renamed".to_string())),
            budget_window: Some(None),
            ..Default::default()
        };
        store.update_key("id-upd", &updates).unwrap();

        let loaded = store.get_key_by_id("id-upd").unwrap().unwrap();
        assert_eq!(loaded.name.as_deref(), Some("renamed"));
        assert_eq!(loaded.budget_window, None);
        // Untouched fields retain their values.
        assert_eq!(loaded.budget_limit_usd, Some(100.0));
        assert_eq!(loaded.requests_per_minute, Some(60));
        assert_eq!(loaded.model_access_list, key.model_access_list);
    }

    #[test]
    fn update_key_empty_is_noop() {
        let (store, _tmp) = temp_store();
        let key = sample_key("id-noop", 1_700_000_250);
        store.create_key(&key).unwrap();

        store.update_key("id-noop", &KeyUpdates::default()).unwrap();
        assert_eq!(store.get_key_by_id("id-noop").unwrap().unwrap(), key);
    }

    #[test]
    fn delete_key_removes_row() {
        let (store, _tmp) = temp_store();
        let key = sample_key("id-del", 1_700_000_300);
        store.create_key(&key).unwrap();
        store.delete_key("id-del").unwrap();
        assert!(store.get_key_by_id("id-del").unwrap().is_none());
    }

    #[test]
    fn list_keys_orders_by_created_desc_with_total() {
        let (store, _tmp) = temp_store();
        store.create_key(&sample_key("a", 100)).unwrap();
        store.create_key(&sample_key("b", 300)).unwrap();
        store.create_key(&sample_key("c", 200)).unwrap();

        let (page, total) = store.list_keys(10, 0).unwrap();
        assert_eq!(total, 3);
        let ids: Vec<&str> = page.iter().map(|k| k.id.as_str()).collect();
        assert_eq!(ids, vec!["b", "c", "a"]);

        // Pagination: limit 2, offset 1 -> next two by descending created_at.
        let (page2, total2) = store.list_keys(2, 1).unwrap();
        assert_eq!(total2, 3);
        let ids2: Vec<&str> = page2.iter().map(|k| k.id.as_str()).collect();
        assert_eq!(ids2, vec!["c", "a"]);
    }

    #[test]
    fn update_usage_counters_accumulates() {
        let (store, _tmp) = temp_store();
        store
            .create_key(&sample_key("id-usage", 1_700_000_400))
            .unwrap();

        store.update_usage_counters("id-usage", 1.5, 100).unwrap();
        store.update_usage_counters("id-usage", 2.25, 50).unwrap();

        let loaded = store.get_key_by_id("id-usage").unwrap().unwrap();
        assert!((loaded.current_spend_usd - 3.75).abs() < 1e-9);
        assert_eq!(loaded.current_tokens_used, 150);
        assert_eq!(loaded.request_count, 2);
        assert!(loaded.last_used_at.is_some());
    }

#[test]
fn hard_reset_window_counters_zeroes_spend_tokens_and_credit() {
	let (store, _tmp) = temp_store();
	store
		.create_key(&sample_key("id-reset", 1_700_000_500))
		.unwrap();
	store.update_usage_counters("id-reset", 10.0, 500).unwrap();

	let previous = store
		.hard_reset_window_counters("id-reset")
		.unwrap()
		.expect("known id resets");
	assert_eq!(previous, (10.0, 500, 0.0));

	let loaded = store.get_key_by_id("id-reset").unwrap().unwrap();
	assert_eq!(loaded.current_spend_usd, 0.0);
	assert_eq!(loaded.current_tokens_used, 0);
	assert_eq!(loaded.carryover_credit, 0.0);
	assert!(loaded.window_start.is_some());
	// request_count is unaffected by a window reset.
	assert_eq!(loaded.request_count, 1);
}

/// Req 3.2 (store parity): the hard reset's echoed previous values come
/// from the same transaction that zeroes the row, unknown ids return
/// `Ok(None)`, and a repeated reset is idempotent — it clears zeros and
/// can never mint allowance.
#[test]
fn hard_reset_window_counters_idempotent_and_unknown_none() {
	let (store, _tmp) = temp_store();
	let mut key = sample_key("id-hard", 1_700_000_500);
	key.current_spend_usd = 7.5;
	key.current_tokens_used = 120;
	store.create_key(&key).unwrap();

	assert!(store.hard_reset_window_counters("missing").unwrap().is_none());
	assert!(store
		.hard_reset_window_counters("missing")
		.unwrap()
		.is_none());

	let previous = store
		.hard_reset_window_counters("id-hard")
		.unwrap()
		.expect("known id resets");
	assert_eq!(previous, (7.5, 120, 0.0));

	let repeated = store
		.hard_reset_window_counters("id-hard")
		.unwrap()
		.expect("known id resets");
	assert_eq!(repeated, (0.0, 0, 0.0));

	let loaded = store.get_key_by_id("id-hard").unwrap().unwrap();
	assert_eq!(loaded.current_spend_usd, 0.0);
	assert_eq!(loaded.current_tokens_used, 0);
	assert_eq!(loaded.carryover_credit, 0.0);
}

/// Req 2.1 / design D3: an expired carryover window accrues its remaining
/// allowance (limit 100, spend 60, credit 0 → credit 40), zeroes the spend
/// and token counters, and advances the anchor. The anchor is several
/// windows old, so this also covers Req 3.6: the accrual is computed ONCE
/// from the durable anchor window's facts, never per elapsed window.
#[test]
fn carryover_reset_accrues_remaining_allowance() {
let (store, _tmp) = temp_store();
let mut key = sample_key("id-carry-accrue", 1_700_000_000);
key.budget_carryover = true;
key.carryover_credit = 0.0;
key.current_spend_usd = 60.0;
key.current_tokens_used = 1_234;
store.create_key(&key).unwrap();

// Round-trip of the new columns through create/get first.
let stored = store.get_key_by_id("id-carry-accrue").unwrap().unwrap();
assert!(stored.budget_carryover);
assert_eq!(stored.carryover_credit, 0.0);

let prior_anchor = key.window_start.unwrap();
let outcome = store
.reset_window_counters_with_carryover("id-carry-accrue")
.unwrap()
.expect("expired window must reset");
assert!((outcome.carryover_credit - 40.0).abs() < 1e-9);
assert_eq!(outcome.prior_spend_usd, 60.0);
assert_eq!(outcome.prior_credit_usd, 0.0);
assert!(outcome.window_start > prior_anchor);

let loaded = store.get_key_by_id("id-carry-accrue").unwrap().unwrap();
assert_eq!(loaded.current_spend_usd, 0.0);
assert_eq!(loaded.current_tokens_used, 0);
assert!((loaded.carryover_credit - 40.0).abs() < 1e-9);
assert!(loaded.window_start.unwrap() > prior_anchor);
// request_count and last_used_at are untouched, like the existing reset.
assert_eq!(loaded.request_count, 0);
assert!(loaded.last_used_at.is_none());
}

/// Req 2.3: the accrued credit is capped so the effective budget never
/// exceeds 2× the limit (limit 100, spend 0, credit 90 → credit 100).
#[test]
fn carryover_reset_caps_credit_at_multiplier_limit() {
let (store, _tmp) = temp_store();
let mut key = sample_key("id-carry-cap", 1_700_000_000);
key.budget_carryover = true;
key.carryover_credit = 90.0;
key.current_spend_usd = 0.0;
store.create_key(&key).unwrap();

let outcome = store
.reset_window_counters_with_carryover("id-carry-cap")
.unwrap()
.expect("expired window must reset");
assert!((outcome.carryover_credit - 100.0).abs() < 1e-9);
assert!((outcome.prior_credit_usd - 90.0).abs() < 1e-9);

let loaded = store.get_key_by_id("id-carry-cap").unwrap().unwrap();
assert!((loaded.carryover_credit - 100.0).abs() < 1e-9);
}

/// Req 3.5 / design D4: the reset CASes on the durable anchor. A call
/// whose row already carries the current (unexpired) window lost the
/// compare-and-set — it returns `None`, mutates nothing, and never
/// double-accrues. Simulated both by pre-advancing the anchor and by a
/// second call racing after the winning reset plus external usage.
#[test]
fn carryover_reset_cas_loser_returns_none_without_accrual() {
let (store, _tmp) = temp_store();

// Pre-advanced anchor: the window is current, so there is nothing to
// reset — the caller's expired observation is stale.
let mut current = sample_key("id-carry-current", 1_700_000_000);
current.budget_carryover = true;
current.window_start = Some(Utc::now());
current.current_spend_usd = 60.0;
store.create_key(&current).unwrap();
assert!(store
.reset_window_counters_with_carryover("id-carry-current")
.unwrap()
.is_none());
let untouched = store.get_key_by_id("id-carry-current").unwrap().unwrap();
assert_eq!(untouched.current_spend_usd, 60.0);
assert_eq!(untouched.carryover_credit, 0.0);

// Racing second call: the winner accrues (limit 100, spend 60 → 40);
// usage then lands in the fresh window; the loser's CAS fails against
// the advanced anchor and must neither zero the new spend nor accrue.
let mut raced = sample_key("id-carry-race", 1_700_000_000);
raced.budget_carryover = true;
raced.current_spend_usd = 60.0;
store.create_key(&raced).unwrap();
let winner = store
.reset_window_counters_with_carryover("id-carry-race")
.unwrap()
.expect("expired window must reset");
assert!((winner.carryover_credit - 40.0).abs() < 1e-9);
store
.update_usage_counters("id-carry-race", 5.0, 10)
.unwrap();
assert!(store
.reset_window_counters_with_carryover("id-carry-race")
.unwrap()
.is_none());
let loaded = store.get_key_by_id("id-carry-race").unwrap().unwrap();
assert_eq!(loaded.current_spend_usd, 5.0);
assert!((loaded.carryover_credit - 40.0).abs() < 1e-9);

// Unknown keys return None like the other Option-returning lookups.
assert!(store
.reset_window_counters_with_carryover("missing")
.unwrap()
.is_none());
}

/// Req 1.3 / Task 2: flag-off rows behave exactly like the hard reset
/// (`hard_reset_window_counters`) — spend and tokens zeroed, anchor
/// advanced, request_count untouched — and a legacy flag-off row with
/// nonzero credit is zeroed: flag-off must mean zero credit.
#[test]
fn carryover_reset_flag_off_zeroes_counters_and_legacy_credit() {
let (store, _tmp) = temp_store();
let mut key = sample_key("id-carry-off", 1_700_000_000);
key.budget_carryover = false;
key.current_spend_usd = 25.0;
key.current_tokens_used = 400;
key.request_count = 3;
store.create_key(&key).unwrap();
// Legacy state: flag off with nonzero accrued credit.
{
let conn = store.conn.lock().unwrap();
conn.execute(
"UPDATE virtual_keys SET carryover_credit = 30.0 WHERE id = 'id-carry-off'",
[],
)
.unwrap();
}

let outcome = store
.reset_window_counters_with_carryover("id-carry-off")
.unwrap()
.expect("expired window must reset");
assert_eq!(outcome.carryover_credit, 0.0);
assert_eq!(outcome.prior_spend_usd, 25.0);
assert_eq!(outcome.prior_tokens_used, 400);
assert_eq!(outcome.prior_credit_usd, 30.0);

let loaded = store.get_key_by_id("id-carry-off").unwrap().unwrap();
assert_eq!(loaded.current_spend_usd, 0.0);
assert_eq!(loaded.current_tokens_used, 0);
assert_eq!(loaded.carryover_credit, 0.0);
assert!(!loaded.budget_carryover);
assert!(loaded.window_start.unwrap() > key.window_start.unwrap());
assert_eq!(loaded.request_count, 3);
}

/// Req 1.4: updating `budget_carryover` to `false` zeroes the stored
/// credit in the same transaction.
#[test]
fn update_key_clearing_carryover_flag_zeroes_credit() {
let (store, _tmp) = temp_store();
let mut key = sample_key("id-carry-clear", 1_700_000_000);
key.budget_carryover = true;
key.carryover_credit = 40.0;
store.create_key(&key).unwrap();
assert!((store
.get_key_by_id("id-carry-clear")
.unwrap()
.unwrap()
.carryover_credit
- 40.0)
.abs()
< 1e-9);

store
.update_key(
"id-carry-clear",
&KeyUpdates {
budget_carryover: Some(false),
..Default::default()
},
)
.unwrap();
let loaded = store.get_key_by_id("id-carry-clear").unwrap().unwrap();
assert!(!loaded.budget_carryover);
assert_eq!(loaded.carryover_credit, 0.0);
// Other fields keep their values in the same transaction.
assert_eq!(loaded.current_spend_usd, 0.0);
assert_eq!(loaded.budget_limit_usd, Some(100.0));
}

/// Req 1.6: a limit change with carryover on clamps the stored credit to
/// the new cap in the same transaction (credit 80, limit 100→50 → credit
/// 50); raising the limit never grows it; a flag-off row's limit change
/// zeroes its legacy credit — a flag-off row must never hold credit that
/// would silently re-activate if the flag is re-enabled (Req 1.4).
#[test]
fn update_key_limit_change_clamps_credit() {
let (store, _tmp) = temp_store();
let mut key = sample_key("id-carry-clamp", 1_700_000_000);
key.budget_carryover = true;
key.carryover_credit = 80.0;
store.create_key(&key).unwrap();

store
.update_key(
"id-carry-clamp",
&KeyUpdates {
budget_limit_usd: Some(Some(50.0)),
..Default::default()
},
)
.unwrap();
let loaded = store.get_key_by_id("id-carry-clamp").unwrap().unwrap();
assert_eq!(loaded.budget_limit_usd, Some(50.0));
assert!((loaded.carryover_credit - 50.0).abs() < 1e-9);

// Raising the limit never grows the stored credit.
store
.update_key(
"id-carry-clamp",
&KeyUpdates {
budget_limit_usd: Some(Some(200.0)),
..Default::default()
},
)
.unwrap();
let raised = store.get_key_by_id("id-carry-clamp").unwrap().unwrap();
assert_eq!(raised.budget_limit_usd, Some(200.0));
assert!((raised.carryover_credit - 50.0).abs() < 1e-9);

// Flag-off zeroing: a limit change on a flag-off row zeroes its
// legacy credit — flag-off must mean zero credit (Req 1.4).
let mut off = sample_key("id-carry-clamp-off", 1_700_000_100);
off.budget_carryover = false;
store.create_key(&off).unwrap();
{
	let conn = store.conn.lock().unwrap();
	conn.execute(
		"UPDATE virtual_keys SET carryover_credit = 30.0 \
		WHERE id = 'id-carry-clamp-off'",
		[],
	)
	.unwrap();
}
store
	.update_key(
		"id-carry-clamp-off",
		&KeyUpdates {
			budget_limit_usd: Some(Some(120.0)),
			..Default::default()
		},
	)
	.unwrap();
let off_loaded = store.get_key_by_id("id-carry-clamp-off").unwrap().unwrap();
assert_eq!(off_loaded.budget_limit_usd, Some(120.0));
assert_eq!(off_loaded.carryover_credit, 0.0);
}

    #[test]
    fn delete_cascades_usage_rows() {
        let (store, _tmp) = temp_store();
        store
            .create_key(&sample_key("id-cascade", 1_700_000_600))
            .unwrap();
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "INSERT INTO virtual_key_usage
                    (key_id, model_group, model, input_tokens, output_tokens, cost_usd, timestamp)
                 VALUES ('id-cascade', 'grp', 'gpt-4', 10, 20, 0.01, 1700000600)",
                [],
            )
            .unwrap();
        }
        store.delete_key("id-cascade").unwrap();

        let conn = store.conn.lock().unwrap();
        let remaining: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM virtual_key_usage WHERE key_id = 'id-cascade'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(remaining, 0);
    }

#[test]
fn duplicate_hash_rejected() {
let (store, _tmp) = temp_store();
let key = sample_key("id-dup1", 1_700_000_700);
store.create_key(&key).unwrap();
let mut dup = sample_key("id-dup2", 1_700_000_701);
dup.key_hash = key.key_hash.clone();
assert!(store.create_key(&dup).is_err());
}

/// budget-carryover Task 5 (Req 4.3/4.4): the alert-safe budget-state
/// reads surface the flag and credit so evaluation and payloads can use
/// the effective limit. Flag-off keys read the migration defaults.
#[test]
fn budget_state_reads_carryover_flag_and_credit() {
let (store, _tmp) = temp_store();
let mut on = sample_key("id-state-on", 1_700_000_800);
on.budget_carryover = true;
on.carryover_credit = 40.0;
store.create_key(&on).unwrap();
store.create_key(&sample_key("id-state-off", 1_700_000_801)).unwrap();

let state = store
.get_key_budget_state("id-state-on")
.unwrap()
.expect("state present");
assert!(state.budget_carryover);
assert!((state.carryover_credit - 40.0).abs() < 1e-9);
assert_eq!(state.budget_limit_usd, Some(100.0));

let off = store
.get_key_budget_state("id-state-off")
.unwrap()
.expect("state present");
assert!(!off.budget_carryover);
assert_eq!(off.carryover_credit, 0.0);

// The list read (startup seeding / dashboard path) carries the same
// facts, and never the hashed or encrypted key value.
let states = store.list_key_budget_states().unwrap();
assert_eq!(states.len(), 2);
let listed_on = states
.iter()
.find(|state| state.key_id == "id-state-on")
.expect("carryover key listed");
assert!(listed_on.budget_carryover);
assert!((listed_on.carryover_credit - 40.0).abs() < 1e-9);
let listed_off = states
.iter()
.find(|state| state.key_id == "id-state-off")
.expect("flag-off key listed");
assert!(!listed_off.budget_carryover);
assert_eq!(listed_off.carryover_credit, 0.0);
}
}
