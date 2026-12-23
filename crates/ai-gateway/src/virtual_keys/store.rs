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
use rusqlite::{params, Connection, Row, TransactionBehavior};
use uuid::Uuid;

use super::budget::{accrue_credit, clamp_credit, round_six, window_expired, USD_EPSILON};
use super::contracts::{
    AdmissionPermit, BillableUsage, BudgetWindowId, PermitState, PolicyError, UsageOutcome,
    UsageSource,
};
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
 Self::migrate_admission_schema(&conn)?;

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

/// Additive migration for the durable admission and settlement ledger
/// (virtual-keys-enterprise-readiness, design "KeyStore settlement module").
///
/// Two new tables, both purely additive so existing usage rows keep working
/// and historical spend never moves to a new window on upgrade:
///
/// * `virtual_key_reservations` — one row per admission permit. `state` is
///   `reserved` | `settled` | `unknown` | `released` (see [`PermitState`]).
///   Outstanding (`reserved`) rows count against admission availability;
///   resolved rows stop counting but stay auditable. A `settled`/`unknown`
///   row keeps its final `reserved_usd`/`reserved_tokens` for audit only.
/// * `virtual_key_usage_events` — the idempotent settlement ledger. The
///   unique `event_id` (`"{trace_id}#{attempt ordinal}"`, frozen contract)
///   makes duplicate settlement a no-op. Legacy `virtual_key_usage` rows
///   never gain fabricated event ids: the event ledger only holds rows
///   settled through the new path.
///
/// No foreign key joins the two ledgers: usage events outlive key deletion
/// only through the legacy cascade path, while reservations reference the key
/// id without a constraint so restart recovery can still read them for keys
/// removed mid-flight (the rows are inert and ignored by admission).
fn migrate_admission_schema(conn: &Connection) -> Result<(), KeyStoreError> {
conn.execute_batch(
"CREATE TABLE IF NOT EXISTS virtual_key_reservations (
 permit_id TEXT PRIMARY KEY,
 key_id TEXT NOT NULL,
 logical_request_id TEXT NOT NULL,
 policy_revision INTEGER NOT NULL,
 window_id TEXT NOT NULL,
 reserved_usd REAL NOT NULL,
 reserved_tokens INTEGER NOT NULL,
 lease_expires_at INTEGER NOT NULL,
 state TEXT NOT NULL,
 created_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reservations_key_state
ON virtual_key_reservations(key_id, state);
CREATE INDEX IF NOT EXISTS idx_reservations_lease
ON virtual_key_reservations(state, lease_expires_at);

CREATE TABLE IF NOT EXISTS virtual_key_usage_events (
 event_id TEXT PRIMARY KEY,
 permit_id TEXT,
 key_id TEXT NOT NULL,
 logical_request_id TEXT NOT NULL,
 window_id TEXT NOT NULL,
 input_tokens INTEGER NOT NULL,
 output_tokens INTEGER NOT NULL,
 cost_usd REAL NOT NULL,
 source TEXT NOT NULL,
 outcome TEXT NOT NULL,
 model_group TEXT,
 model TEXT,
 recorded_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_usage_events_key_window
ON virtual_key_usage_events(key_id, window_id);
CREATE INDEX IF NOT EXISTS idx_usage_events_permit
ON virtual_key_usage_events(permit_id);

-- Admission needs the authoritative outstanding reservation liability per key
-- and window on every request; the partial index keeps that sum cheap.
CREATE INDEX IF NOT EXISTS idx_reservations_outstanding
ON virtual_key_reservations(key_id, window_id)
WHERE state = 'reserved';",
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
 // Admission policy revision (virtual-keys-enterprise-readiness, design
 // "Admission and reservation policy"): bumped by every key mutation so
 // admission can detect a key edited or revoked between authentication and
 // reservation. Additive; existing keys start at revision 0.
 if !columns.iter().any(|column| column == "policy_revision") {
 conn.execute(
 "ALTER TABLE virtual_keys ADD COLUMN policy_revision INTEGER NOT NULL DEFAULT 0",
 [],
 )?;
 }
 // Durable budget-window generation: increments on every rollover and
 // manual reset so a permit's `BudgetWindowId` can detect that the live
 // window moved (contracts.rs "Window id"). Additive; starts at 0.
 if !columns.iter().any(|column| column == "window_generation") {
 conn.execute(
 "ALTER TABLE virtual_keys ADD COLUMN window_generation INTEGER NOT NULL DEFAULT 0",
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

/// Master-key rotation seam (master-key-kms-rotation, design Component
/// 3): re-encrypt every row's `encrypted_key` under the CURRENT master
/// key version, skipping rows already on it (idempotent re-runs). All
/// updates land in ONE transaction. A row no retained version decrypts
/// is COUNTED as failed and left untouched, never an error (Req 2.4);
/// its still-referenced version is reported so the caller keeps that
/// version alive for pruning. Never logs key material or ciphertext.
pub fn re_encrypt_keys(&self) -> Result<crate::secrets::StoreReEncryptReport, KeyStoreError> {
let current = crate::secrets::current_key_version()
.map_err(|error| KeyStoreError::InvalidData(error.to_string()))?;
let mut report = crate::secrets::StoreReEncryptReport::default();

let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
let tx = conn.transaction()?;
let rows: Vec<(String, String)> = {
let mut stmt = tx.prepare("SELECT id, encrypted_key FROM virtual_keys")?;
let rows = stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
rows.collect::<Result<Vec<_>, _>>()?
};

for (id, ciphertext) in rows {
if crate::secrets::decrypting_version_for("provider_secret", &ciphertext) == Some(current) {
continue;
}
let re_encrypted = crate::secrets::decrypt_provider_secret(&ciphertext)
.and_then(|plaintext| crate::secrets::encrypt_provider_secret(&plaintext));
match re_encrypted {
Ok(new_blob) => {
tx.execute(
"UPDATE virtual_keys SET encrypted_key = ?1 WHERE id = ?2",
params![new_blob, id],
)?;
report.re_encrypted += 1;
}
Err(_) => {
report.failed += 1;
if let Some(version) =
crate::secrets::decrypting_version_for("provider_secret", &ciphertext)
{
*report.stale_versions.entry(version).or_insert(0) += 1;
}
}
}
}
tx.commit()?;
Ok(report)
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
 // Every key mutation is a policy change: bump the admission revision so
 // in-flight authentications against the old policy reject at admission.
 assignments.push("policy_revision = policy_revision + 1".to_string());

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

 // Non-carryover path: same revision bump, single transaction.
 let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
 assignments.push("policy_revision = policy_revision + 1".to_string());
 let sql = format!(
 "UPDATE virtual_keys SET {} WHERE id = ?{}",
 assignments.join(", "),
 values.len() + 1
 );
 values.push(Box::new(id.to_string()));
 let tx = conn.transaction()?;
 let param_refs: Vec<&dyn rusqlite::ToSql> = values.iter().map(|v| v.as_ref()).collect();
 tx.execute(&sql, param_refs.as_slice())?;
 tx.commit()?;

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
    window_start_timestamp = ?1,
    window_generation = window_generation + 1,
    policy_revision = policy_revision + 1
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
    window_start_timestamp = ?2,
    window_generation = window_generation + 1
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
}

// ---------------------------------------------------------------------------
// Durable admission and settlement (virtual-keys-enterprise-readiness, task 2)
// ---------------------------------------------------------------------------

/// A durable reservation row.
#[derive(Debug, Clone, PartialEq)]
pub struct ReservationRecord {
    pub permit_id: String,
    pub key_id: String,
    pub logical_request_id: String,
    pub policy_revision: u64,
    pub window_id: BudgetWindowId,
    pub reserved_usd: f64,
    pub reserved_tokens: u64,
    pub lease_expires_at: DateTime<Utc>,
    pub state: PermitState,
}

/// A durable usage-event row from the idempotent settlement ledger.
#[derive(Debug, Clone, PartialEq)]
pub struct UsageEventRecord {
    pub event_id: String,
    pub permit_id: Option<String>,
    pub key_id: String,
    pub logical_request_id: String,
    pub window_id: BudgetWindowId,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub source: UsageSource,
    pub outcome: UsageOutcome,
    pub model_group: Option<String>,
    pub model: Option<String>,
    pub recorded_at: DateTime<Utc>,
}

/// Durable unknown-liability view: one entry per permit whose upstream usage
/// was never observed. Surfaced separately from confirmed spend so unknown
/// spend is never presented as confirmed zero and never silently discarded.
#[derive(Debug, Clone, PartialEq)]
pub struct UnknownLiability {
    pub permit_id: String,
    pub key_id: String,
    pub logical_request_id: String,
    pub window_id: BudgetWindowId,
    /// Bounded liability retained from the reservation envelope.
    pub reserved_usd: f64,
    pub reserved_tokens: u64,
    pub lease_expires_at: DateTime<Utc>,
}

/// Snapshot of the durable budget facts an admission decision was made
/// against. Returned alongside the permit so callers can answer "what did the
/// checker believe" questions without re-reading the row.
#[derive(Debug, Clone, PartialEq)]
pub struct AdmissionSnapshot {
    pub policy_revision: u64,
    pub window_id: BudgetWindowId,
    pub committed_spend_usd: f64,
    pub committed_tokens: u64,
    pub outstanding_reservations_usd: f64,
    pub outstanding_reservations_tokens: u64,
    pub limit_usd: Option<f64>,
    pub token_budget: Option<u64>,
    pub carryover_credit: f64,
    /// Rolling TPM limit (tokens per minute), when configured.
    pub tokens_per_minute: Option<u64>,
    /// Tokens already recorded in the rolling 60-second TPM window at
    /// admission time.
    pub rolling_tokens_last_minute: u64,
}

/// One recovered reservation, as reported by
/// [`KeyStore::recover_expired_reservations`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecoveredReservation {
    pub permit_id: String,
    pub key_id: String,
    /// `Settled` when a known usage event was replayed; `Unknown` when the
    /// permit's usage was never observed.
    pub outcome: PermitState,
}

/// Outcome of [`KeyStore::admit_reservation`]: either a minted permit or the
/// policy error that rejected admission before any dispatch.
pub type AdmissionResult = Result<(AdmissionPermit, AdmissionSnapshot), PolicyError>;

/// Default reservation lease: how long an unsettled reservation stays
/// outstanding before the sweeper may recover it.
pub const DEFAULT_RESERVATION_LEASE_SECS: i64 = 15 * 60;

fn window_id_string(window_id: &BudgetWindowId) -> String {
    format!("{}#{}", window_id.anchor.timestamp(), window_id.generation)
}

fn window_id_from_str(s: &str, col: usize) -> rusqlite::Result<BudgetWindowId> {
    let (anchor_ts, generation) = s.split_once('#').ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            col,
            SqlType::Text,
            Box::new(KeyStoreError::InvalidData(format!(
                "malformed window id: {s}"
            ))),
        )
    })?;
    let anchor = epoch_to_datetime(
        anchor_ts.parse::<i64>().map_err(|_| {
            rusqlite::Error::FromSqlConversionFailure(
                col,
                SqlType::Text,
                Box::new(KeyStoreError::InvalidData(format!(
                    "malformed window id anchor: {s}"
                ))),
            )
        })?,
        col,
    )?;
    let generation = generation.parse::<u64>().map_err(|_| {
        rusqlite::Error::FromSqlConversionFailure(
            col,
            SqlType::Text,
            Box::new(KeyStoreError::InvalidData(format!(
                "malformed window id generation: {s}"
            ))),
        )
    })?;
    Ok(BudgetWindowId { anchor, generation })
}

fn permit_state_to_str(state: PermitState) -> &'static str {
    match state {
        PermitState::Reserved => "reserved",
        PermitState::Settled => "settled",
        PermitState::Unknown => "unknown",
        PermitState::Released => "released",
    }
}

fn permit_state_from_str(s: &str) -> Result<PermitState, KeyStoreError> {
    match s {
        "reserved" => Ok(PermitState::Reserved),
        "settled" => Ok(PermitState::Settled),
        "unknown" => Ok(PermitState::Unknown),
        "released" => Ok(PermitState::Released),
        other => Err(KeyStoreError::InvalidData(format!(
            "unknown permit state: {other}"
        ))),
    }
}

fn usage_source_to_str(source: UsageSource) -> &'static str {
    match source {
        UsageSource::Upstream => "upstream",
        UsageSource::Cache => "cache",
        UsageSource::Estimate => "estimate",
        UsageSource::Unknown => "unknown",
    }
}

fn usage_source_from_str(s: &str) -> Result<UsageSource, KeyStoreError> {
    match s {
        "upstream" => Ok(UsageSource::Upstream),
        "cache" => Ok(UsageSource::Cache),
        "estimate" => Ok(UsageSource::Estimate),
        "unknown" => Ok(UsageSource::Unknown),
        other => Err(KeyStoreError::InvalidData(format!(
            "unknown usage source: {other}"
        ))),
    }
}

fn usage_outcome_to_str(outcome: UsageOutcome) -> &'static str {
    match outcome {
        UsageOutcome::Completed => "completed",
        UsageOutcome::Disconnected => "disconnected",
        UsageOutcome::Failed => "failed",
        UsageOutcome::Reconciled => "reconciled",
    }
}

fn usage_outcome_from_str(s: &str) -> Result<UsageOutcome, KeyStoreError> {
    match s {
        "completed" => Ok(UsageOutcome::Completed),
        "disconnected" => Ok(UsageOutcome::Disconnected),
        "failed" => Ok(UsageOutcome::Failed),
        "reconciled" => Ok(UsageOutcome::Reconciled),
        other => Err(KeyStoreError::InvalidData(format!(
            "unknown usage outcome: {other}"
        ))),
    }
}

/// Durable per-key admission facts, read inside a transaction.
#[derive(Debug, Clone, PartialEq)]
struct DurableKeyFacts {
    status: KeyStatus,
    expires_at: Option<DateTime<Utc>>,
    policy_revision: u64,
    budget_window: Option<BudgetWindow>,
    window_anchor: Option<DateTime<Utc>>,
    window_generation: u64,
    committed_spend_usd: f64,
    committed_tokens: u64,
    budget_limit_usd: Option<f64>,
    token_budget: Option<u64>,
    requests_per_minute: Option<u32>,
    tokens_per_minute: Option<u64>,
    budget_carryover: bool,
    carryover_credit: f64,
}

fn read_durable_key_facts(
    tx: &rusqlite::Transaction<'_>,
    key_id: &str,
) -> Result<Option<DurableKeyFacts>, KeyStoreError> {
    let row = tx.query_row(
        "SELECT status, expires_at, policy_revision, budget_window, \
         window_start_timestamp, window_generation, current_spend_usd, \
         current_tokens_used, budget_limit_usd, token_budget, \
         requests_per_minute, tokens_per_minute, budget_carryover, carryover_credit \
         FROM virtual_keys WHERE id = ?1",
        params![key_id],
        |row| {
            let status_str: String = row.get(0)?;
            let status = key_status_from_str(&status_str).map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(0, SqlType::Text, Box::new(e))
            })?;
            let budget_window_str: Option<String> = row.get(3)?;
            let budget_window = match budget_window_str {
                Some(s) => Some(budget_window_from_str(&s).map_err(|e| {
                    rusqlite::Error::FromSqlConversionFailure(3, SqlType::Text, Box::new(e))
                })?),
                None => None,
            };
            let expires_at_ts: Option<i64> = row.get(1)?;
            let window_anchor_ts: Option<i64> = row.get(4)?;
            Ok(DurableKeyFacts {
                status,
                expires_at: expires_at_ts.and_then(|ts| DateTime::from_timestamp(ts, 0)),
                policy_revision: row.get::<_, i64>(2)?.max(0) as u64,
                budget_window,
                window_anchor: window_anchor_ts
                    .and_then(|ts| DateTime::from_timestamp(ts, 0)),
                window_generation: row.get::<_, i64>(5)?.max(0) as u64,
                committed_spend_usd: row.get(6)?,
                committed_tokens: row.get::<_, i64>(7)?.max(0) as u64,
                budget_limit_usd: row.get(8)?,
                token_budget: row.get::<_, Option<i64>>(9)?.map(|v| v.max(0) as u64),
                requests_per_minute: row.get::<_, Option<i64>>(10)?.map(|v| v.max(0) as u32),
                tokens_per_minute: row.get::<_, Option<i64>>(11)?.map(|v| v.max(0) as u64),
                budget_carryover: row.get::<_, i64>(12)? != 0,
                carryover_credit: row.get(13)?,
            })
        },
    );
    match row {
        Ok(facts) => Ok(Some(facts)),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

/// Outstanding (`reserved` **or** `unknown`) reservation liability for
/// `key_id` — across every window, not just the current one: a reservation
/// is real money that has not been settled or released, so a manual reset
/// or rollover must not make in-flight liability disappear (design "manual
/// reset must preserve unsettled reservation liabilities").
///
/// `unknown` rows (lease-expired reservations whose upstream usage was
/// never observed — e.g. a >15-minute stream still running) count as
/// outstanding until they are reconciled: the liability must not vanish
/// from admission just because the sweeper lost the race with a live
/// request (review finding 3b). A late settlement with known usage
/// transitions the row to `settled` and frees the liability; operator
/// reconciliation can do the same explicitly. Runs inside the caller's
/// transaction so the admission check and the reservation insert are one
/// atomic step.
fn outstanding_reservations(
    tx: &rusqlite::Transaction<'_>,
    key_id: &str,
) -> Result<(f64, u64), KeyStoreError> {
    let (usd, tokens): (f64, i64) = tx.query_row(
        "SELECT COALESCE(SUM(reserved_usd), 0.0), COALESCE(SUM(reserved_tokens), 0) \
        FROM virtual_key_reservations \
        WHERE key_id = ?1 AND state IN ('reserved', 'unknown')",
        params![key_id],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    Ok((round_six(usd), tokens.max(0) as u64))
}

/// Sum of committed (settled) cost per window from the idempotent event
/// ledger. Used by restart recovery to decide whether an expired reservation
/// already has a known event attached to it.
fn event_for_permit(
    tx: &rusqlite::Transaction<'_>,
    permit_id: &str,
) -> Result<Option<UsageEventRecord>, KeyStoreError> {
    let row = tx.query_row(
        "SELECT event_id, permit_id, key_id, logical_request_id, window_id, \
         input_tokens, output_tokens, cost_usd, source, outcome, \
         model_group, model, recorded_at \
         FROM virtual_key_usage_events WHERE permit_id = ?1 LIMIT 1",
        params![permit_id],
        |row| {
            let window_id_str: String = row.get(4)?;
            let source_str: String = row.get(8)?;
            let outcome_str: String = row.get(9)?;
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                window_id_str,
                row.get::<_, i64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, f64>(7)?,
                source_str,
                outcome_str,
                row.get::<_, Option<String>>(10)?,
                row.get::<_, Option<String>>(11)?,
                row.get::<_, i64>(12)?,
            ))
        },
    );
    match row {
        Ok((
            event_id,
            permit_id,
            key_id,
            logical_request_id,
            window_id_str,
            input_tokens,
            output_tokens,
            cost_usd,
            source_str,
            outcome_str,
            model_group,
            model,
            recorded_at,
        )) => {
            let window_id = window_id_from_str(&window_id_str, 4).map_err(key_store_error_from_rusqlite)?;
            Ok(Some(UsageEventRecord {
                event_id,
                permit_id,
                key_id,
                logical_request_id,
                window_id,
                input_tokens: input_tokens.max(0) as u64,
                output_tokens: output_tokens.max(0) as u64,
                cost_usd,
                source: usage_source_from_str(&source_str)?,
                outcome: usage_outcome_from_str(&outcome_str)?,
                model_group,
                model,
                recorded_at: epoch_to_datetime(recorded_at, 12)
                    .map_err(key_store_error_from_rusqlite)?,
            }))
        }
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn key_store_error_from_rusqlite(e: rusqlite::Error) -> KeyStoreError {
    e.into()
}

/// Tokens recorded in the idempotent event ledger since `since` (rolling
/// TPM window input). Sums `input_tokens + output_tokens` over every event
/// for the key; unknown-usage events carry whatever tokens the caller
/// reported, which is the conservative choice for a rate ceiling.
fn token_usage_since_tx(
    tx: &rusqlite::Transaction<'_>,
    key_id: &str,
    since: DateTime<Utc>,
) -> Result<u64, KeyStoreError> {
    let tokens: i64 = tx.query_row(
        "SELECT COALESCE(SUM(input_tokens + output_tokens), 0) \
         FROM virtual_key_usage_events WHERE key_id = ?1 AND recorded_at >= ?2",
        params![key_id, since.timestamp()],
        |row| row.get(0),
    )?;
    Ok(tokens.max(0) as u64)
}

/// Oldest event age (seconds) inside the rolling TPM window, used to compute
/// the `Retry-After` hint. `None` when the window holds no events.
fn oldest_event_age_secs_tx(
    tx: &rusqlite::Transaction<'_>,
    key_id: &str,
    since: DateTime<Utc>,
) -> Result<Option<i64>, KeyStoreError> {
    let oldest: Option<i64> = tx
        .query_row(
            "SELECT MIN(recorded_at) FROM virtual_key_usage_events \
             WHERE key_id = ?1 AND recorded_at >= ?2",
            params![key_id, since.timestamp()],
            |row| row.get(0),
        )
        .map_err(key_store_error_from_rusqlite)?;
    Ok(oldest.map(|ts| Utc::now().timestamp() - ts).map(|age| age.max(0)))
}



// ---------------------------------------------------------------------------
// Transactional admission / settlement impl
// ---------------------------------------------------------------------------

impl KeyStore {
    /// Authorize a key and reserve bounded capacity in ONE transaction.
    ///
    /// The transaction re-reads authoritative durable state (status, expiry,
    /// policy revision, committed counters, outstanding reservations),
    /// performs the window rollover if the durable anchor is expired (anchor
    /// advance + carryover accrual applied exactly once, CAS-style), checks
    /// the effective remaining budget (`limit + carryover − committed spend −
    /// outstanding reservations`), inserts the reservation row, and commits.
    /// Any failure rolls back completely: no partial counter writes, no
    /// reservation row.
    ///
    /// `reserved_usd`/`reserved_tokens` are the caller-computed worst-case
    /// envelope (design item 3). `_resolved_group` and `_route_class` are part of the frozen trait
    /// signature; group authorization and unbounded-route handling are
    /// enforced by the caller before this store-level check (the store layer
    /// owns only durable budget, status, revision, and reservation math).
    pub fn admit_reservation(
        &self,
        key_identity: &super::contracts::KeyIdentity,
        _resolved_group: &str,
        route_class: super::contracts::RouteClass,
        reserved_usd: f64,
        reserved_tokens: u64,
        request_id: &str,
        lease_secs: i64,
    ) -> AdmissionResult {
        let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(rusqlite_policy_err)?;

        let facts = read_durable_key_facts(&tx, &key_identity.key_id)
            .map_err(PolicyError::from_store)?;
        let facts = match facts {
            Some(facts) => facts,
            None => {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::Denied {
                    reason: "virtual key not found".to_string(),
                });
            }
        };

        // Status and expiry: fail closed before any budget math.
        match facts.status {
            KeyStatus::Active => {}
            KeyStatus::Revoked => {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::Denied {
                    reason: "virtual key revoked".to_string(),
                });
            }
            KeyStatus::Expired => {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::Denied {
                    reason: "virtual key expired".to_string(),
                });
            }
        }
        if let Some(expires_at) = facts.expires_at {
            if Utc::now() >= expires_at {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::Denied {
                    reason: "virtual key expired".to_string(),
                });
            }
        }

        // Policy revision: a key edited or revoked between authentication and
        // admission must reject instead of dispatching on a stale policy.
        if facts.policy_revision != key_identity.observed_policy_revision {
            tx.commit().map_err(rusqlite_policy_err)?;
            return Err(PolicyError::Denied {
                reason: format!(
                    "policy revision mismatch: observed {}, durable {}",
                    key_identity.observed_policy_revision, facts.policy_revision
                ),
            });
        }

 // Window rollover if due. The re-read anchor inside this IMMEDIATE
 // transaction is the CAS guard: exactly one concurrent admission can
 // observe the expired anchor, advance it, and apply carryover; every
 // other caller re-reads the already-advanced row on its next check
 // (the single-writer connection serializes them here).
 //
 // In-flight reservations from the OLD window are NOT re-scoped here:
 // `outstanding_reservations` sums every window, so their token
 // envelopes still count against the NEW window's token budget even
 // though `current_tokens_used` reset to zero. This is a deliberate
 // conservative double-count — the old-window reservations will settle
 // into their stored `window_id` and free the new window's envelope as
 // they complete, and over-reserving briefly is safe where
 // under-reserving would let a rollover admit token spend the budget
 // cannot cover (review finding 5).
 let now = Utc::now();
        let (window_id, committed_spend_usd, committed_tokens, carryover_credit) =
            match (&facts.budget_window, facts.window_anchor) {
                (Some(window), Some(anchor)) if window_expired(window, anchor, now) => {
                    let new_credit = if facts.budget_carryover {
                        accrue_credit(
                            facts.carryover_credit,
                            facts.budget_limit_usd.unwrap_or(0.0),
                            facts.committed_spend_usd,
                        )
                    } else {
                        0.0
                    };
                    let generation = facts.window_generation.saturating_add(1);
                    tx.execute(
                        "UPDATE virtual_keys SET
                         current_spend_usd = 0.0,
                         current_tokens_used = 0,
                         carryover_credit = ?1,
                         window_start_timestamp = ?2,
                         window_generation = ?3
                         WHERE id = ?4",
                        params![new_credit, now.timestamp(), generation as i64, key_identity.key_id],
                    )
                    .map_err(rusqlite_policy_err)?;
                    (
                        BudgetWindowId {
                            anchor: now,
                            generation,
                        },
                        0.0,
                        0,
                        new_credit,
                    )
                }
                (_, anchor) => {
                    let anchor = anchor.unwrap_or(now);
                    (
                        BudgetWindowId {
                            anchor,
                            generation: facts.window_generation,
                        },
                        facts.committed_spend_usd,
                        facts.committed_tokens,
                        facts.carryover_credit,
                    )
                }
            };

        let (outstanding_usd, outstanding_tokens) =
            outstanding_reservations(&tx, &key_identity.key_id)
                .map_err(PolicyError::from_store)?;

        // Rolling TPM input (design item 4): actual usage is recorded once
        // per billable attempt in the event ledger; admission sums the last
        // 60 seconds of durable events. Reserved-but-unsettled token
        // envelopes are counted too, so a burst of in-flight requests
        // cannot collectively exceed TPM. The rejection itself happens once
        // the requested envelope is known (below).
        let rolling_tokens_last_minute = token_usage_since_tx(
            &tx,
            &key_identity.key_id,
            now - chrono::Duration::seconds(60),
        )
        .map_err(PolicyError::from_store)?;

        // Reservation envelope. Bounded routes carry a caller-computed
        // worst-case envelope (estimated input + enforced max output tokens
        // at the highest eligible provider price × max billable attempts,
        // per design "Admission and reservation policy" item 3); the store
        // owns the atomic math against durable limits, not price lookup.
        // Unbounded and non-billable routes reserve nothing.
        let (reserved_usd, reserved_tokens) = match route_class {
            super::contracts::RouteClass::BillableBounded => {
                (round_six(reserved_usd.max(0.0)), reserved_tokens)
            }
            super::contracts::RouteClass::BillableUnbounded
            | super::contracts::RouteClass::NonBillable
            | super::contracts::RouteClass::DeniedForKeys => (0.0, 0),
        };

        // Zero/negative remaining budget — or a requested envelope that does
        // not fit it — rejects BEFORE dispatch with a 429-shaped error
        // (design error mapping). Effective availability is
        // limit + carryover − committed spend − outstanding reservations.
        if let Some(limit) = facts.budget_limit_usd {
            let effective = round_six(limit + carryover_credit);
            let remaining = round_six(effective - committed_spend_usd - outstanding_usd);
            if remaining <= USD_EPSILON || reserved_usd > remaining + USD_EPSILON {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::BudgetExhausted);
            }
        }
        if let Some(token_budget) = facts.token_budget {
            let remaining_tokens =
                token_budget as i64 - committed_tokens as i64 - outstanding_tokens as i64;
            if remaining_tokens <= 0 || reserved_tokens as i64 > remaining_tokens {
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::TokenBudgetExhausted);
            }
        }

        // Rolling TPM admission (design item 4): the rolling 60-second
        // window plus outstanding in-flight envelopes plus this request's
        // envelope must stay under the per-minute ceiling. Rejects with a
        // Retry-After hint derived from the oldest event in the window.
        if let Some(tpm) = facts.tokens_per_minute {
            let projected = rolling_tokens_last_minute
                .saturating_add(outstanding_tokens)
                .saturating_add(reserved_tokens);
            if projected > tpm {
                let retry_after = oldest_event_age_secs_tx(
                    &tx,
                    &key_identity.key_id,
                    now - chrono::Duration::seconds(60),
                )
                .map_err(PolicyError::from_store)?
                .map(|age| (60 - age).max(1) as u64);
                tx.commit().map_err(rusqlite_policy_err)?;
                return Err(PolicyError::RateLimited {
                    retry_after_seconds: retry_after,
                });
            }
        }


        let permit = AdmissionPermit {
            id: Uuid::new_v4(),
            key_id: key_identity.key_id.clone(),
            logical_request_id: request_id.to_string(),
            policy_revision: facts.policy_revision,
            window_id: window_id.clone(),
            reserved_usd,
            reserved_tokens,
            lease_expires_at: now + chrono::Duration::seconds(lease_secs.max(1)),
            state: PermitState::Reserved,
        };
        tx.execute(
            "INSERT INTO virtual_key_reservations (
             permit_id, key_id, logical_request_id, policy_revision, window_id,
             reserved_usd, reserved_tokens, lease_expires_at, state, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, 'reserved', ?9)",
            params![
                permit.id.to_string(),
                permit.key_id,
                permit.logical_request_id,
                permit.policy_revision as i64,
                window_id_string(&permit.window_id),
                permit.reserved_usd,
                permit.reserved_tokens as i64,
                permit.lease_expires_at.timestamp(),
                now.timestamp(),
            ],
        )
        .map_err(rusqlite_policy_err)?;
        tx.commit().map_err(rusqlite_policy_err)?;

        let snapshot = AdmissionSnapshot {
            policy_revision: facts.policy_revision,
            window_id,
            committed_spend_usd,
            committed_tokens,
            outstanding_reservations_usd: outstanding_usd,
            outstanding_reservations_tokens: outstanding_tokens,
            limit_usd: facts.budget_limit_usd,
            token_budget: facts.token_budget,
            carryover_credit,
            tokens_per_minute: facts.tokens_per_minute,
            rolling_tokens_last_minute,
        };
        Ok((permit, snapshot))
    }

/// Settle one billable attempt against its permit in ONE transaction.
///
/// Writes the history row into the idempotent event ledger, advances the
/// key's durable counters, and marks the reservation settled atomically.
/// A duplicate `event_id` is a no-op (the ledger's primary key rejects
/// the second insert and the whole transaction rolls back, leaving
/// counters and history untouched). Unknown usage
/// (`known_usage == false`) settles the reservation into the explicit
/// [`PermitState::Unknown`] liability state instead of charging zero.
///
/// A late settlement for a permit the lease sweeper already moved to
/// `unknown` is ACCEPTED when it carries known usage (unknown → settled,
/// counters charged, history row written) — a >15-minute stream still
/// bills. Unknown usage against an `unknown` permit stays a no-op.
///
/// Returns `Ok(true)` when this call applied the settlement and
/// `Ok(false)` when the event was already settled (idempotent no-op).
    pub fn settle_reservation(
        &self,
        permit: &AdmissionPermit,
        event: &BillableUsage,
    ) -> Result<bool, PolicyError> {
        let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(rusqlite_policy_err)?;

        // Idempotency: an existing ledger row for this event id means the
        // settlement already applied. Commit the no-op; counters and history
        // are unchanged.
        let already_settled: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM virtual_key_usage_events WHERE event_id = ?1)",
                params![event.event_id()],
                |row| row.get(0),
            )
            .map_err(rusqlite_policy_err)?;
        if already_settled {
            tx.commit().map_err(rusqlite_policy_err)?;
            return Ok(false);
        }

 // The reservation row must exist and still be outstanding; a settle
 // for an already-terminal permit is a no-op rather than a second
 // charge. Exception (review finding 3a): an `unknown` permit — a
 // lease-expired reservation the sweeper recovered while the request
 // was still in flight — accepts a late settlement with known usage
 // (unknown → settled, counters charged, history row written). Unknown
 // usage on an unknown permit stays a no-op: there is nothing new to
 // learn from a second unknown observation.
 let stored_state: Option<String> = tx
 .query_row(
 "SELECT state FROM virtual_key_reservations WHERE permit_id = ?1",
 params![permit.id.to_string()],
 |row| row.get(0),
 )
 .map(Some)
 .or_else(|e| match e {
 rusqlite::Error::QueryReturnedNoRows => Ok(None),
 other => Err(other),
 })
 .map_err(rusqlite_policy_err)?;
 match stored_state.as_deref() {
 Some("reserved") => {}
 Some("unknown") if event.known_usage => {}
 Some(_) => {
 tx.commit().map_err(rusqlite_policy_err)?;
 return Ok(false);
 }
 None => {
 tx.commit().map_err(rusqlite_policy_err)?;
 return Err(PolicyError::StoreUnavailable(
 "reservation row missing for settle".to_string(),
 ));
 }
 }

        let cost_usd = round_six(event.cost_usd.max(0.0));
        let total_tokens = event.input_tokens.saturating_add(event.output_tokens);
        let now = Utc::now();

        // History row first: its unique event_id is the idempotency key. A
        // concurrent duplicate fails here and rolls the transaction back.
        tx.execute(
            "INSERT INTO virtual_key_usage_events (
             event_id, permit_id, key_id, logical_request_id, window_id,
             input_tokens, output_tokens, cost_usd, source, outcome,
             model_group, model, recorded_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            params![
                event.event_id(),
                permit.id.to_string(),
                event.key_id,
                event.request_id,
                window_id_string(&event.window_id),
                event.input_tokens as i64,
                event.output_tokens as i64,
                cost_usd,
                usage_source_to_str(event.source),
                usage_outcome_to_str(event.outcome),
                event.group,
                event.responded_model,
                now.timestamp(),
            ],
        )
        .map_err(rusqlite_policy_err)?;

// Counters advance only for known usage. Unknown usage keeps the
// reservation as an explicit liability (no zero charge is written).
if event.known_usage {
    // Legacy usage row (same transaction): `virtual_key_usage` backs
    // `query_usage`/admin aggregates and existing dashboards; the events
    // ledger above is the idempotency and attribution source of truth.
    // Mirroring keeps the two views consistent for every settlement.
    tx.execute(
        "INSERT INTO virtual_key_usage (
        key_id, model_group, model, input_tokens, output_tokens,
        cost_usd, timestamp
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![
        event.key_id,
        event.group,
        event.responded_model,
        event.input_tokens as i64,
        event.output_tokens as i64,
        cost_usd,
        now.timestamp(),
        ],
    )
    .map_err(rusqlite_policy_err)?;
    tx.execute(
        "UPDATE virtual_keys SET
        current_spend_usd = current_spend_usd + ?1,
        current_tokens_used = current_tokens_used + ?2,
        request_count = request_count + 1,
        last_used_at = ?3
        WHERE id = ?4",
        params![
        cost_usd,
        total_tokens as i64,
        now.timestamp(),
        event.key_id
        ],
    )
    .map_err(rusqlite_policy_err)?;
}

        // Reservation terminal transition. Known usage settles; unknown
        // usage becomes the explicit Unknown liability.
        let new_state = if event.known_usage {
            PermitState::Settled
        } else {
            PermitState::Unknown
        };
        tx.execute(
            "UPDATE virtual_key_reservations SET state = ?1 WHERE permit_id = ?2",
            params![permit_state_to_str(new_state), permit.id.to_string()],
        )
        .map_err(rusqlite_policy_err)?;
        tx.commit().map_err(rusqlite_policy_err)?;
        Ok(true)
    }

    /// Release an unbilled permit: marks the reservation released and frees
    /// the outstanding liability. Idempotent; a permit in any terminal state
    /// stays as it is.
    pub fn release_reservation(&self, permit: &AdmissionPermit) -> Result<(), PolicyError> {
        let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(rusqlite_policy_err)?;
        tx.execute(
            "UPDATE virtual_key_reservations SET state = 'released' \
             WHERE permit_id = ?1 AND state = 'reserved'",
            params![permit.id.to_string()],
        )
        .map_err(rusqlite_policy_err)?;
        tx.commit().map_err(rusqlite_policy_err)?;
        Ok(())
    }

/// Restart recovery for lease-expired reservations (sweeper-callable).
///
/// Finds `reserved` rows whose lease expired. When a settled usage event
/// already references the permit (post-restart replay of a settlement
/// that committed its history row), the reservation is marked settled
/// exactly once and never double-charged. When no known event exists,
/// the reservation becomes an explicit Unknown liability.
///
/// An unknown liability KEEPS counting as outstanding for admission
/// (review finding 3b): the sweeper cannot distinguish "crashed and
/// abandoned" from "still streaming past its lease", so the liability
/// stays reserved until a late known-usage settlement
/// (`settle_reservation` accepts unknown → settled) or an explicit
/// operator reconciliation resolves it — it never silently vanishes.
/// It remains visible through [`KeyStore::list_unknown_liabilities`].
    pub fn recover_expired_reservations(&self) -> Result<Vec<RecoveredReservation>, PolicyError> {
        let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(rusqlite_policy_err)?;
        let now = Utc::now();
        let expired: Vec<String> = {
            let mut stmt = tx
                .prepare(
                    "SELECT permit_id FROM virtual_key_reservations \
                     WHERE state = 'reserved' AND lease_expires_at <= ?1",
                )
                .map_err(rusqlite_policy_err)?;
            let ids = stmt
                .query_map(params![now.timestamp()], |row| row.get::<_, String>(0))
                .map_err(rusqlite_policy_err)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(rusqlite_policy_err)?;
            ids
        };

        let mut recovered = Vec::with_capacity(expired.len());
        for permit_id in expired {
            let key_id: String = tx
                .query_row(
                    "SELECT key_id FROM virtual_key_reservations WHERE permit_id = ?1",
                    params![permit_id],
                    |row| row.get(0),
                )
                .map_err(rusqlite_policy_err)?;
            // A known event attached to this permit means the settlement's
            // history row committed before the crash; replay only the
            // reservation transition, never the counter charge.
            let known_event = event_for_permit(&tx, &permit_id).map_err(PolicyError::from_store)?;
            let outcome = match known_event {
                Some(_) => PermitState::Settled,
                None => PermitState::Unknown,
            };
            tx.execute(
                "UPDATE virtual_key_reservations SET state = ?1 WHERE permit_id = ?2",
                params![permit_state_to_str(outcome), permit_id],
            )
            .map_err(rusqlite_policy_err)?;
            recovered.push(RecoveredReservation {
                permit_id,
                key_id,
                outcome,
            });
        }
        tx.commit().map_err(rusqlite_policy_err)?;
        Ok(recovered)
    }

/// List the explicit unknown liabilities: permits whose upstream usage
/// was never observed. Kept separate from confirmed spend; they still
/// count as outstanding for admission until reconciled (see
/// [`KeyStore::outstanding_reservations`] semantics on
/// [`KeyStore::admit_reservation`]).
    pub fn list_unknown_liabilities(&self) -> Result<Vec<UnknownLiability>, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        let mut stmt = conn.prepare(
            "SELECT permit_id, key_id, logical_request_id, window_id, reserved_usd, \
             reserved_tokens, lease_expires_at FROM virtual_key_reservations \
             WHERE state = 'unknown' ORDER BY lease_expires_at",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let window_id_str: String = row.get(3)?;
                let lease_ts: i64 = row.get(6)?;
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    window_id_str,
                    row.get::<_, f64>(4)?,
                    row.get::<_, i64>(5)?,
                    lease_ts,
                ))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        let mut liabilities = Vec::with_capacity(rows.len());
        for (permit_id, key_id, logical_request_id, window_id_str, reserved_usd, reserved_tokens, lease_ts) in rows {
            let window_id = window_id_from_str(&window_id_str, 3)?;
            liabilities.push(UnknownLiability {
                permit_id,
                key_id,
                logical_request_id,
                window_id,
                reserved_usd,
                reserved_tokens: reserved_tokens.max(0) as u64,
                lease_expires_at: epoch_to_datetime(lease_ts, 6)?,
            });
        }
        Ok(liabilities)
    }

    /// Durable reservation lookup (debug/admin and recovery callers).
    pub fn get_reservation(
        &self,
        permit_id: &str,
    ) -> Result<Option<ReservationRecord>, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        let row = conn.query_row(
            "SELECT permit_id, key_id, logical_request_id, policy_revision, window_id, \
             reserved_usd, reserved_tokens, lease_expires_at, state \
             FROM virtual_key_reservations WHERE permit_id = ?1",
            params![permit_id],
            |row| {
                let window_id_str: String = row.get(4)?;
                let state_str: String = row.get(8)?;
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, i64>(3)?,
                    window_id_str,
                    row.get::<_, f64>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, i64>(7)?,
                    state_str,
                ))
            },
        );
        match row {
            Ok((permit_id, key_id, logical_request_id, policy_revision, window_id_str, reserved_usd, reserved_tokens, lease_expires_at, state_str)) => {
                Ok(Some(ReservationRecord {
                    permit_id,
                    key_id,
                    logical_request_id,
                    policy_revision: policy_revision.max(0) as u64,
                    window_id: window_id_from_str(&window_id_str, 4)?,
                    reserved_usd,
                    reserved_tokens: reserved_tokens.max(0) as u64,
                    lease_expires_at: epoch_to_datetime(lease_expires_at, 7)?,
                    state: permit_state_from_str(&state_str)?,
                }))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Durable policy revision for a key (authentication snapshot source).
    pub fn get_policy_revision(&self, key_id: &str) -> Result<Option<u64>, KeyStoreError> {
        let conn = self.conn.lock().expect("keys.db mutex poisoned");
        let revision = conn.query_row(
            "SELECT policy_revision FROM virtual_keys WHERE id = ?1",
            params![key_id],
            |row| row.get::<_, i64>(0),
        );
        match revision {
            Ok(revision) => Ok(Some(revision.max(0) as u64)),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }
}

impl PolicyError {
    /// Map a store failure to the fail-closed admission error.
    pub(crate) fn from_store(error: KeyStoreError) -> Self {
        PolicyError::StoreUnavailable(error.to_string())
    }
}

/// Map a raw rusqlite failure to the fail-closed admission error. Used on
/// every transaction step so admission never dispatches on a failed read or
/// write.
fn rusqlite_policy_err(error: rusqlite::Error) -> PolicyError {
    PolicyError::StoreUnavailable(error.to_string())
}

impl From<PolicyError> for KeyStoreError {
    fn from(error: PolicyError) -> Self {
        KeyStoreError::InvalidData(error.to_string())
    }
}

impl KeyStore {
 /// Insert a single usage row into `virtual_key_usage`.
 ///
 /// Records the per-request breakdown (model group/model, token counts,
 /// computed cost, UTC timestamp) used for later aggregation. The caller is
 /// responsible for advancing the key's cumulative counters (see
 /// [`KeyStore::update_usage_counters`]). Prefer
 /// [`KeyStore::insert_usage_record_with_counters`] when both writes belong to
 /// the same request, so they commit atomically.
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

 /// Insert a usage row AND advance the key's cumulative counters in ONE
 /// transaction (R2.4 atomicity): budget enforcement can never observe the
 /// usage row without its counter update, nor a counter update without its
 /// history row. Any failure rolls both writes back.
 pub fn insert_usage_record_with_counters(
 &self,
 record: &UsageRecord,
 tokens_delta: i64,
 ) -> Result<(), KeyStoreError> {
 let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
 let tx = conn.transaction()?;
 tx.execute(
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
 tx.execute(
 "UPDATE virtual_keys SET
 current_spend_usd = current_spend_usd + ?1,
 current_tokens_used = current_tokens_used + ?2,
 request_count = request_count + 1,
 last_used_at = ?3
 WHERE id = ?4",
 params![record.cost_usd, tokens_delta, Utc::now().timestamp(), record.key_id],
 )?;
 tx.commit()?;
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

// ---------------------------------------------------------------------------
// Lifecycle window transitions (virtual-keys-enterprise-readiness Task 5).
//
// Separate from the admission/settlement section above: these methods serve
// the admin edit path and implement the documented window-transition
// semantics for lifecycle edits. They never touch reservation rows, so
// in-flight liabilities survive every transition (design: "manual reset
// must preserve unsettled reservation liabilities").
// ---------------------------------------------------------------------------

/// Window-transition semantics for a lifecycle edit (Task 5, Req 4.1).
///
/// Every edit is ONE transaction against the durable row and bumps
/// `policy_revision`, so an in-flight admission that authenticated against
/// the pre-edit policy rejects at admission instead of dispatching on the
/// stale window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowTransition {
/// `budget_window` unchanged: the anchor, counters, and credit are left
/// exactly as stored. The edit preserves accrued usage — no reset.
Unchanged,
/// A recurring window was set on a row that had none (lifetime → daily
/// etc.). The anchor is initialized to `now` atomically with the edit and
/// accrued usage is preserved: the lifetime spend becomes the first
/// window's spend and keeps counting against the same limit.
Initialized,
/// The window kind changed (daily → monthly etc.). The anchor restarts
/// at `now`, the new window starts its counters at zero (the old window's
/// kind no longer defines a boundary, so its usage is not re-attributed),
/// and durable carryover credit carries across the kind change (it is
/// allowance, not window usage). Reservations survive.
KindChanged,
/// The window was cleared back to lifetime. The anchor is cleared and the
/// counters keep their accrued usage — a lifetime budget never resets, so
/// nothing is lost. Carryover credit is zeroed: it only has meaning for a
/// recurring window, and a later re-enable must not resurrect stale credit.
Cleared,
}

/// Durable facts needed to decide a window transition, read inside the
/// edit transaction.
struct WindowTransitionFacts {
budget_window: Option<BudgetWindow>,
window_anchor: Option<DateTime<Utc>>,
}

impl KeyStore {
/// Atomic lifecycle edit with window-transition semantics (Task 5).
///
/// Applies the `KeyUpdates` fields — including `budget_window` and an
/// optional explicit `window_start` — plus the policy-revision bump in ONE
/// transaction. Window semantics (documented on [`WindowTransition`]):
///
/// * lifetime → recurring: anchor initialized to `now` (unless the caller
/// supplied an explicit anchor), counters preserved.
/// * recurring → different recurring: anchor restarted at `now`, spend and
/// token counters zeroed, durable carryover credit carried across.
/// * recurring → lifetime: anchor cleared, counters preserved, credit zeroed.
/// * recurring → same recurring: pure edit; anchor and counters untouched.
///
/// An explicit `updates.window_start` always wins over the derived anchor
/// (operator override, e.g. an admin restore); the counter/credit rules
/// above still apply. A NULL-anchor windowed row (legacy data) recovered by
/// a same-kind edit gets `now` as its anchor: no fabricated history.
///
/// Returns the applied [`WindowTransition`] so callers can report it.
/// Unknown ids keep [`KeyStore::update_key`]'s silent no-op contract and
/// report [`WindowTransition::Unchanged`].
pub fn update_key_with_window_transition(
&self,
id: &str,
updates: &KeyUpdates,
) -> Result<WindowTransition, KeyStoreError> {
// No window edit: the plain update path already owns the revision bump.
let Some(requested_window) = &updates.budget_window else {
self.update_key(id, updates)?;
return Ok(WindowTransition::Unchanged);
};

let mut conn = self.conn.lock().expect("keys.db mutex poisoned");
let tx = conn.transaction()?;
let facts = read_window_transition_facts(&tx, id)?;
let Some(facts) = facts else {
tx.commit()?;
return Ok(WindowTransition::Unchanged);
};

let requested_window = requested_window.clone();
let transition = match (&facts.budget_window, &requested_window) {
// Same-kind edit: pure edit; anchor and counters untouched — except a
// NULL-anchor legacy row, which is healed by initializing the anchor to
// `now` (no fabricated history: counters stay as recorded).
(Some(current), Some(requested)) if current == requested => {
if facts.window_anchor.is_none() {
WindowTransition::Initialized
} else {
WindowTransition::Unchanged
}
}
(None, Some(_)) => WindowTransition::Initialized,
(Some(_), Some(_)) => WindowTransition::KindChanged,
(Some(_), None) => WindowTransition::Cleared,
// Unreachable: requested_window is Some only in the Some(_) arms.
(None, None) => WindowTransition::Unchanged,
};

// Counter and credit outcomes by transition.
let now = Utc::now();
let (anchor, zero_counters, zero_credit) = match transition {
WindowTransition::Unchanged => (None, false, false),
WindowTransition::Initialized => (Some(now), false, false),
WindowTransition::KindChanged => (Some(now), true, false),
WindowTransition::Cleared => (None, false, true),
};

let mut assignments: Vec<String> = Vec::new();
let mut values: Vec<Box<dyn rusqlite::ToSql>> = Vec::new();

assignments.push("budget_window = ?1".to_string());
values.push(Box::new(
requested_window
.as_ref()
.map(budget_window_to_str),
));

// Anchor: an explicit caller-supplied anchor overrides the derived one;
// `Some(None)` explicitly clears it (lifetime rows carry no anchor).
let anchor_value = match &updates.window_start {
Some(explicit) => *explicit,
None => anchor,
};
assignments.push(format!(
"window_start_timestamp = ?{}",
values.len() + 1
));
values.push(Box::new(anchor_value.map(|t| t.timestamp())));

if zero_counters {
assignments.push("current_spend_usd = 0.0".to_string());
assignments.push("current_tokens_used = 0".to_string());
// A new window kind starts a new generation: reservations taken against
// the old window keep their stored window_id (liabilities survive), and
// new admissions see the bumped generation.
assignments.push("window_generation = window_generation + 1".to_string());
}
// Credit zeroing: a cleared window zeroes it (window semantics above),
// and an explicit `budget_carryover: Some(false)` zeroes it in the same
// transaction (Req 1.4 — same contract as the plain update path).
if zero_credit || updates.budget_carryover == Some(false) {
assignments.push("carryover_credit = 0.0".to_string());
}

// Every lifecycle edit bumps the policy revision so in-flight admissions
// against the pre-edit policy reject at admission (task-2 contract).
assignments.push("policy_revision = policy_revision + 1".to_string());

// Reuse the generic field binding for every non-window update so the
// edit stays one statement (and one transaction) alongside the window
// transition. budget_window/window_start/policy_revision are already
// bound above.
let remaining = KeyUpdates {
name: updates.name.clone(),
status: updates.status.clone(),
budget_limit_usd: updates.budget_limit_usd,
token_budget: updates.token_budget,
budget_window: None,
requests_per_minute: updates.requests_per_minute,
tokens_per_minute: updates.tokens_per_minute,
max_output_tokens: updates.max_output_tokens,
model_access_list: updates.model_access_list.clone(),
loop_detection: updates.loop_detection.clone(),
expires_at: updates.expires_at,
window_start: None,
current_spend_usd: updates.current_spend_usd,
current_tokens_used: updates.current_tokens_used,
last_used_at: updates.last_used_at,
request_count: updates.request_count,
priority: updates.priority,
budget_carryover: updates.budget_carryover,
carryover_credit: updates.carryover_credit,
};
push_update_assignments(&remaining, &mut assignments, &mut values)?;

let sql = format!(
"UPDATE virtual_keys SET {} WHERE id = ?{}",
assignments.join(", "),
values.len() + 1
);
values.push(Box::new(id.to_string()));
let param_refs: Vec<&dyn rusqlite::ToSql> =
values.iter().map(|v| v.as_ref()).collect();
tx.execute(&sql, param_refs.as_slice())?;
tx.commit()?;
Ok(transition)
}
}

/// Read the window facts a transition decision needs, inside the caller's
/// transaction. `Ok(None)` for an unknown id.
fn read_window_transition_facts(
tx: &rusqlite::Transaction<'_>,
key_id: &str,
) -> Result<Option<WindowTransitionFacts>, KeyStoreError> {
let row = tx.query_row(
"SELECT budget_window, window_start_timestamp FROM virtual_keys WHERE id = ?1",
params![key_id],
|row| {
let window_str: Option<String> = row.get(0)?;
let budget_window = match window_str {
Some(s) => Some(budget_window_from_str(&s).map_err(|e| {
rusqlite::Error::FromSqlConversionFailure(
0,
rusqlite::types::Type::Text,
Box::new(e),
)
})?),
None => None,
};
let anchor_ts: Option<i64> = row.get(1)?;
Ok(WindowTransitionFacts {
budget_window,
window_anchor: anchor_ts.and_then(|ts| DateTime::from_timestamp(ts, 0)),
})
},
);
match row {
Ok(facts) => Ok(Some(facts)),
Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
Err(e) => Err(e.into()),
}
}

/// Bind every non-window `KeyUpdates` field onto `assignments`/`values`.
/// Mirrors the field-by-field binding in [`KeyStore::update_key`] for the
/// fields the lifecycle edit path does not bind itself (window fields and
/// the revision bump are handled by the caller).
fn push_update_assignments(
updates: &KeyUpdates,
assignments: &mut Vec<String>,
values: &mut Vec<Box<dyn rusqlite::ToSql>>,
) -> Result<(), KeyStoreError> {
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
if let Some(credit) = &updates.carryover_credit {
assignments.push(format!("carryover_credit = ?{}", values.len() + 1));
values.push(Box::new(*credit));
}
Ok(())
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

/// Master-key rotation seam: rows sealed under the previous key version
/// are re-encrypted (one transaction, value preserved); rows already on
/// the current version are skipped; an undecryptable row is counted as
/// failed without aborting the pass (master-key-kms-rotation Req 2.4).
#[test]
fn re_encrypt_keys_rewrites_stale_rows_and_skips_current() {
let _scoped = crate::secrets::test_support::scoped_data_dir();
crate::secrets::load_or_create_master_key().unwrap();
let (store, _temp) = temp_store();

let plaintext = "vk_rotation_secret_value";
let mut stale = sample_key("stale", 1_700_000_000);
stale.encrypted_key = crate::secrets::encrypt_provider_secret(plaintext).unwrap();
store.create_key(&stale).unwrap();

let mut garbage = sample_key("garbage", 1_700_000_001);
garbage.encrypted_key = "enc-v2:provider_secret:AAAA:BBBB".to_string();
store.create_key(&garbage).unwrap();

crate::secrets::append_new_version().unwrap();

let report = store.re_encrypt_keys().unwrap();
assert_eq!(report.re_encrypted, 1);
assert_eq!(report.failed, 1);
assert!(report.stale_versions.is_empty(), "garbage references no version");

let rewritten = store.get_key_by_id("stale").unwrap().unwrap();
assert_eq!(
crate::secrets::decrypt_provider_secret(&rewritten.encrypted_key).unwrap(),
plaintext
);
let current = crate::secrets::current_key_version().unwrap();
assert_eq!(
crate::secrets::decrypting_version_for("provider_secret", &rewritten.encrypted_key),
Some(current)
);
// The undecryptable row is left byte-identical.
assert_eq!(
store.get_key_by_id("garbage").unwrap().unwrap().encrypted_key,
"enc-v2:provider_secret:AAAA:BBBB"
);

// Idempotent: the second pass rewrites nothing.
let again = store.re_encrypt_keys().unwrap();
assert_eq!(again.re_encrypted, 0);
assert_eq!(again.failed, 1);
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

 // -----------------------------------------------------------------
 // Durable admission and settlement (task 2)
 // -----------------------------------------------------------------

 /// Key with a plain daily budget and a fresh (non-expired) anchor.
 fn admission_key(id: &str, limit: f64) -> StoredVirtualKey {
 let now = Utc::now();
 let mut key = sample_key(id, now.timestamp());
 key.budget_limit_usd = Some(limit);
 key.token_budget = None;
 key.tokens_per_minute = None;
 key.requests_per_minute = None;
 key.window_start = Some(now);
 key.created_at = now;
 key.expires_at = Some(now + chrono::Duration::days(30));
 key
 }

 fn admit(
 store: &KeyStore,
 key_id: &str,
 revision: u64,
 reserved_usd: f64,
 reserved_tokens: u64,
 request_id: &str,
 ) -> AdmissionResult {
 let identity = super::super::contracts::KeyIdentity {
 key_id: key_id.to_string(),
 observed_policy_revision: revision,
 };
 store.admit_reservation(
 &identity,
 "gpt-4",
 super::super::contracts::RouteClass::BillableBounded,
 reserved_usd,
 reserved_tokens,
 request_id,
 DEFAULT_RESERVATION_LEASE_SECS,
 )
 }

 fn billable_event(
 permit: &AdmissionPermit,
 event_id: &str,
 input_tokens: u64,
 output_tokens: u64,
 cost_usd: f64,
 known_usage: bool,
 ) -> BillableUsage {
 BillableUsage {
 request_id: permit.logical_request_id.clone(),
 attempt_id: event_id.to_string(),
 key_id: permit.key_id.clone(),
 group: "gpt-4".to_string(),
 responded_model: "gpt-4o".to_string(),
 input_tokens,
 output_tokens,
 cost_usd,
 known_usage,
 window_id: permit.window_id.clone(),
 source: if known_usage {
 UsageSource::Upstream
 } else {
 UsageSource::Unknown
 },
 outcome: UsageOutcome::Completed,
 permit_id: permit.id,
 }
 }

 /// Admission mints a durable reservation; a second admission for the same
 /// remaining balance cannot reserve it again.
 #[test]
 fn admission_reserves_once_and_second_admission_sees_outstanding() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-reserve", 10.0)).unwrap();

 let first = admit(&store, "k-reserve", 0, 6.0, 100, "req-a").unwrap();
 assert_eq!(first.0.state, PermitState::Reserved);
 assert_eq!(first.0.reserved_usd, 6.0);
 assert_eq!(first.1.outstanding_reservations_usd, 0.0);

 // The 6.0 reservation is now outstanding: only 4.0 remains, so a second
 // 6.0 reservation must reject BEFORE dispatch with a 429-shaped error.
 let second = admit(&store, "k-reserve", 0, 6.0, 100, "req-b").unwrap_err();
 assert_eq!(second, PolicyError::BudgetExhausted);
 assert_eq!(second.status_code(), axum::http::StatusCode::TOO_MANY_REQUESTS);

 // The rejected admission left no reservation row behind.
 let reservation = store.get_reservation(&first.0.id.to_string()).unwrap();
 assert!(reservation.is_some());
 let rows: i64 = store
 .conn
 .lock()
 .unwrap()
 .query_row("SELECT COUNT(*) FROM virtual_key_reservations", [], |row| {
 row.get(0)
 })
 .unwrap();
 assert_eq!(rows, 1);
 }

 /// Simultaneous admission for the same remaining balance: two separate
 /// connections race on one key with only one unit of budget. Serialized by
 /// SQLite's single-writer lock, exactly one wins and the other rejects —
 /// no timing sleeps, the interleaving is forced by the lock.
 #[test]
 fn simultaneous_admission_cannot_double_reserve() {
 let temp = NamedTempFile::new().unwrap();
 let store_a = KeyStore::new(temp.path()).unwrap();
 store_a.create_key(&admission_key("k-race", 1.0)).unwrap();
 // Second independent connection to the same database file.
 let store_b = KeyStore::new(temp.path()).unwrap();

 let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
 let a = std::thread::spawn({
 let store = store_a;
 let barrier = std::sync::Arc::clone(&barrier);
 move || {
 barrier.wait();
 admit(&store, "k-race", 0, 1.0, 10, "req-race-a")
 }
 });
 let b = std::thread::spawn({
 let store = store_b;
 let barrier = std::sync::Arc::clone(&barrier);
 move || {
 barrier.wait();
 admit(&store, "k-race", 0, 1.0, 10, "req-race-b")
 }
 });
 let (ra, rb) = (a.join().unwrap(), b.join().unwrap());
 let winners = [ra.is_ok(), rb.is_ok()].iter().filter(|w| **w).count();
 assert_eq!(
 winners, 1,
 "exactly one admission must win the last unit of budget"
 );
 let loser_err = if ra.is_err() { ra.unwrap_err() } else { rb.unwrap_err() };
 assert_eq!(loser_err, PolicyError::BudgetExhausted);
 let store = KeyStore::new(temp.path()).unwrap();
 let outstanding: f64 = store
 .conn
 .lock()
 .unwrap()
 .query_row(
 "SELECT COALESCE(SUM(reserved_usd), 0.0) FROM virtual_key_reservations \
 WHERE state = 'reserved'",
 [],
 |row| row.get(0),
 )
 .unwrap();
 assert_eq!(outstanding, 1.0);
 }

 /// A failed write during settlement rolls back completely: history and
 /// counters unchanged, reservation still outstanding.
 #[test]
 fn settlement_failure_rolls_back_completely() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-rollback", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-rollback", 0, 5.0, 100, "req-rb").unwrap();

 // Force the reservation-state UPDATE to fail by installing a trigger that
 // rejects writes to the reservations table once a settlement row exists.
 store
 .conn
 .lock()
 .unwrap()
 .execute_batch(
 "CREATE TRIGGER fail_settle BEFORE UPDATE OF state ON virtual_key_reservations \
 BEGIN SELECT RAISE(ABORT, 'forced settlement failure'); END;",
 )
 .unwrap();

 let event = billable_event(&permit, "req-rb#0", 50, 20, 0.5, true);
 let result = store.settle_reservation(&permit, &event);
 assert!(result.is_err(), "settlement must surface the forced failure");

 // History: no event row committed.
 let events: i64 = store
 .conn
 .lock()
 .unwrap()
 .query_row("SELECT COUNT(*) FROM virtual_key_usage_events", [], |row| {
 row.get(0)
 })
 .unwrap();
 assert_eq!(events, 0);
 // Counters: unchanged.
 let key = store.get_key_by_id("k-rollback").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.0);
 assert_eq!(key.current_tokens_used, 0);
 // Reservation: still outstanding.
 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Reserved);
 }

 /// Duplicate settlement (same event_id) is a no-op: no double charge.
 #[test]
 fn duplicate_settlement_is_noop() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-dup", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-dup", 0, 5.0, 100, "req-dup").unwrap();

 let event = billable_event(&permit, "req-dup#0", 100, 50, 0.123_456, true);
 assert!(store.settle_reservation(&permit, &event).unwrap());
 assert!(!store.settle_reservation(&permit, &event).unwrap(), "duplicate must no-op");

 let key = store.get_key_by_id("k-dup").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.123_456);
 assert_eq!(key.current_tokens_used, 150);
 let events: i64 = store
 .conn
 .lock()
 .unwrap()
 .query_row("SELECT COUNT(*) FROM virtual_key_usage_events", [], |row| {
 row.get(0)
 })
 .unwrap();
 assert_eq!(events, 1);
 }

 /// Unknown usage settles the reservation into the explicit Unknown
 /// liability state — never confirmed zero.
 #[test]
 fn unknown_usage_settles_to_unknown_liability() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-unknown", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-unknown", 0, 5.0, 100, "req-unk").unwrap();

 let event = billable_event(&permit, "req-unk#0", 0, 0, 0.0, false);
 assert!(store.settle_reservation(&permit, &event).unwrap());

 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Unknown);
 // No counters were charged for unknown usage.
 let key = store.get_key_by_id("k-unknown").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.0);
 // The liability is visible in the dedicated view.
 let liabilities = store.list_unknown_liabilities().unwrap();
 assert_eq!(liabilities.len(), 1);
 assert_eq!(liabilities[0].permit_id, permit.id.to_string());
 assert_eq!(liabilities[0].reserved_usd, 5.0);
 // And it KEEPS counting as outstanding for admission until reconciled
 // (review finding 3b): only 5.0 of the 10.0 limit remains, so a 6.0
 // envelope rejects while a 4.0 one admits.
 let err = admit(&store, "k-unknown", 0, 6.0, 10, "req-after-unk-big").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
 let (_, snapshot) = admit(&store, "k-unknown", 0, 4.0, 10, "req-after-unk").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 5.0);
}

 /// Release marks the reservation released and frees the liability.
 #[test]
 fn release_unbilled_frees_reservation() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-release", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-release", 0, 5.0, 100, "req-rel").unwrap();
 store.release_reservation(&permit).unwrap();
 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Released);
 // Second release is idempotent.
 store.release_reservation(&permit).unwrap();
 let (_, snapshot) = admit(&store, "k-release", 0, 9.0, 10, "req-rel-2").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 0.0);
 }

 /// Rollover under contention advances the anchor and applies carryover
 /// exactly once. The CAS is serialized by SQLite's writer lock; the losing
 /// caller must re-read the winner's post-rollover state.
 #[test]
 fn rollover_under_contention_applies_carryover_once() {
 let temp = NamedTempFile::new().unwrap();
 let store = KeyStore::new(temp.path()).unwrap();
 let mut key = admission_key("k-roll", 10.0);
 key.budget_carryover = true;
 key.current_spend_usd = 4.0;
 key.window_start = Some(Utc::now() - chrono::Duration::days(3));
 key.created_at = Utc::now() - chrono::Duration::days(3);
 store.create_key(&key).unwrap();

 let store_b = KeyStore::new(temp.path()).unwrap();
 let barrier = std::sync::Arc::new(std::sync::Barrier::new(2));
 let a = std::thread::spawn({
 let store = store;
 let barrier = std::sync::Arc::clone(&barrier);
 move || {
 barrier.wait();
 admit(&store, "k-roll", 0, 1.0, 10, "req-roll-a")
 }
 });
 let b = std::thread::spawn({
 let store = store_b;
 let barrier = std::sync::Arc::clone(&barrier);
 move || {
 barrier.wait();
 admit(&store, "k-roll", 0, 1.0, 10, "req-roll-b")
 }
 });
 let (ra, rb) = (a.join().unwrap(), b.join().unwrap());
 let results = [ra.unwrap(), rb.unwrap()];
 for (permit, _snapshot) in &results {
 // Both permits are in the same new window generation.
 assert_eq!(permit.window_id.generation, 1);
 }
 let reloaded = KeyStore::new(temp.path())
 .unwrap()
 .get_key_by_id("k-roll")
 .unwrap()
 .unwrap();
 // Carryover accrues ONCE from the anchor window's facts: credit 6.0
 // (10 - 4 spent), not 12.0 (double accrual).
 assert!((reloaded.carryover_credit - 6.0).abs() < 1e-9);
 assert_eq!(reloaded.window_start.unwrap().timestamp(), results[0].0.window_id.anchor.timestamp());
 // Both admissions landed in the same new window.
 let reservation_states: Vec<String> = KeyStore::new(temp.path())
 .unwrap()
 .conn
 .lock()
 .unwrap()
 .prepare("SELECT window_id FROM virtual_key_reservations")
 .unwrap()
 .query_map([], |row| row.get::<_, String>(0))
 .unwrap()
 .collect::<Result<Vec<_>, _>>()
 .unwrap();
 assert_eq!(reservation_states.len(), 2);
 assert_eq!(reservation_states[0], reservation_states[1]);
 }

 /// Manual reset preserves unsettled reservation liabilities: the reset
 /// clears counters but the outstanding reservation keeps counting against
 /// the post-reset balance.
 #[test]
 fn manual_reset_preserves_unsettled_reservations() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-reset", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-reset", 0, 7.0, 100, "req-mr").unwrap();

 store.hard_reset_window_counters("k-reset").unwrap().unwrap();

 // The reservation row survived the reset untouched.
 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Reserved);
 // Counters were cleared, but the liability still counts: only 3.0 of the
 // 10.0 limit is effectively available. Admission uses the post-reset
 // revision (the reset itself is a policy mutation).
 let (permit2, snapshot) =
 admit(&store, "k-reset", 1, 3.0, 10, "req-mr-2").unwrap();
 assert_eq!(snapshot.committed_spend_usd, 0.0);
 assert_eq!(snapshot.outstanding_reservations_usd, 7.0);
 assert_eq!(permit2.reserved_usd, 3.0);
 }

 /// Restart recovery converts lease-expired reservations: known event →
 /// settled once; no event → Unknown liability. Recovered reservations stop
 /// counting as outstanding, so the key is never permanently blocked.
 #[test]
 fn restart_recovery_settles_or_marks_unknown() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-rec", 10.0)).unwrap();

 // Permit A: usage settled (event exists), reservation left `reserved` as
 // if the crash happened between the event insert and the state update.
 let (permit_a, _) = admit(&store, "k-rec", 0, 2.0, 10, "req-rec-a").unwrap();
 let event_a = billable_event(&permit_a, "req-rec-a#0", 10, 5, 0.25, true);
 store.settle_reservation(&permit_a, &event_a).unwrap();
 // Manually reopen the reservation to simulate the crash window.
 store
 .conn
 .lock()
 .unwrap()
 .execute(
 "UPDATE virtual_key_reservations SET state = 'reserved' WHERE permit_id = ?1",
 params![permit_a.id.to_string()],
 )
 .unwrap();

 // Permit B: no event, lease expired -> Unknown liability.
 let (permit_b, _) = admit(&store, "k-rec", 0, 3.0, 10, "req-rec-b").unwrap();

 // Force both leases into the past.
 store
 .conn
 .lock()
 .unwrap()
 .execute(
 "UPDATE virtual_key_reservations SET lease_expires_at = 0",
 [],
 )
 .unwrap();

 let recovered = store.recover_expired_reservations().unwrap();
 assert_eq!(recovered.len(), 2);
 let outcome_a = recovered
 .iter()
 .find(|r| r.permit_id == permit_a.id.to_string())
 .unwrap()
 .outcome;
 let outcome_b = recovered
 .iter()
 .find(|r| r.permit_id == permit_b.id.to_string())
 .unwrap()
 .outcome;
 assert_eq!(outcome_a, PermitState::Settled);
 assert_eq!(outcome_b, PermitState::Unknown);

 // Known charge applied exactly once (not double-charged by recovery).
 let key = store.get_key_by_id("k-rec").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.25);
 // Unknown liability is visible and KEEPS counting as outstanding until
 // reconciled (review finding 3b): 10.0 − 0.25 committed − 3.0 unknown
 // leaves ~6.75, so a 9.0 envelope rejects and a 5.0 one admits.
 let liabilities = store.list_unknown_liabilities().unwrap();
 assert_eq!(liabilities.len(), 1);
 assert_eq!(liabilities[0].permit_id, permit_b.id.to_string());
 let err = admit(&store, "k-rec", 0, 9.0, 10, "req-rec-c").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
 let (_, snapshot) = admit(&store, "k-rec", 0, 5.0, 10, "req-rec-d").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 3.0);
}

 /// Warm-cache exhaustion: admission consults durable counters, never a
 /// cached mutable counter. Mutating the durable row behind the cache's
 /// back must be honored without any cache invalidation.
 #[test]
 fn warm_cache_exhaustion_reads_durable_counters() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-warm", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-warm", 0, 4.0, 10, "req-warm").unwrap();
 // Simulate an out-of-band spend (another gateway instance, a direct SQL
 // write, a stale cache): the durable counter now exceeds the limit minus
 // the outstanding reservation.
 store
 .update_usage_counters("k-warm", 9.0, 1)
 .unwrap();
 let err = admit(&store, "k-warm", 0, 4.0, 10, "req-warm-2").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
 // The first permit is untouched by the rejected admission.
 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Reserved);
 }

 /// Policy revision mismatch (key edited between authentication and
 /// admission) rejects before dispatch.
 #[test]
 fn policy_revision_mismatch_rejects() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-rev", 10.0)).unwrap();
 // The caller authenticated against revision 0; an edit bumped it to 1.
 store
 .update_key(
 "k-rev",
 &KeyUpdates {
 name: Some(Some("edited".to_string())),
 ..Default::default()
 },
 )
 .unwrap();
 let err = admit(&store, "k-rev", 0, 1.0, 10, "req-rev").unwrap_err();
 assert!(matches!(err, PolicyError::Denied { .. }));
 assert_eq!(err.status_code(), axum::http::StatusCode::FORBIDDEN);
 // The current revision admits normally.
 assert!(admit(&store, "k-rev", 1, 1.0, 10, "req-rev-2").is_ok());
 }

 /// Rolling TPM admission rejects when the last 60 seconds of durable
 /// events plus outstanding reservations reach the per-minute ceiling, and
 /// exposes the computed Retry-After hint.
 #[test]
 fn tpm_admission_rejects_on_rolling_window() {
 let (store, _temp) = temp_store();
 let mut key = admission_key("k-tpm", 10.0);
 key.tokens_per_minute = Some(1_000);
 store.create_key(&key).unwrap();

 // Settle one event of 900 tokens inside the current minute.
 let (permit, _) = admit(&store, "k-tpm", 0, 0.0, 0, "req-tpm-1").unwrap();
 let event = billable_event(&permit, "req-tpm-1#0", 600, 300, 0.01, true);
 store.settle_reservation(&permit, &event).unwrap();

 // 900 rolling + a 200-token envelope exceeds the 1000 TPM ceiling.
 let err = admit(&store, "k-tpm", 0, 0.0, 200, "req-tpm-2").unwrap_err();
 assert!(matches!(err, PolicyError::RateLimited { .. }));
 assert_eq!(err.status_code(), axum::http::StatusCode::TOO_MANY_REQUESTS);
 let retry_after = err.retry_after_seconds();
 assert!(retry_after.is_some_and(|s| s >= 1 && s <= 60));

 // A smaller envelope that fits the remaining window admits.
 let (permit3, snapshot) =
 admit(&store, "k-tpm", 0, 0.0, 100, "req-tpm-3").unwrap();
 assert_eq!(permit3.reserved_tokens, 100);
 assert_eq!(snapshot.tokens_per_minute, Some(1_000));
 assert!(snapshot.rolling_tokens_last_minute >= 900);
 }

 /// Six-decimal rounding holds cumulatively near a threshold: many tiny
 /// settlements never overshoot the limit by float noise, and the final
 /// admission decides on the rounded durable sum.
 #[test]
 fn cumulative_rounding_near_threshold() {
 let (store, _temp) = temp_store();
 // Limit engineered so nine 0.000_001 charges plus the last one land
 // exactly on 0.000_010.
 store
 .create_key(&admission_key("k-round", 0.000_010))
 .unwrap();
 for i in 0..10 {
 let (permit, _) = admit(&store, "k-round", 0, 0.0, 0, &format!("req-round-{i}")).unwrap();
 let event = billable_event(&permit, &format!("req-round-{i}#0"), 1, 0, 0.000_001, true);
 store.settle_reservation(&permit, &event).unwrap();
 }
 let key = store.get_key_by_id("k-round").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.000_010);
 // The durable sum meets the limit exactly: admission rejects.
 let err = admit(&store, "k-round", 0, 0.0, 0, "req-round-final").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
}

/// Admission on a NULL-anchor windowed row (legacy data): the stored
/// counters still constrain admission (near-limit spend leaves only the
/// remaining allowance), and the permit is pinned to a concrete `now`
/// anchor so its reservation is window-attributable (review finding 4).
/// The durable NULL anchor itself is only healed by an explicit lifecycle
/// edit (`WindowTransition::Initialized`), not by admission.
#[test]
fn admission_on_null_anchor_row_enforces_budget_with_now_anchor() {
 let (store, _temp) = temp_store();
 let mut key = admission_key("k-null-anchor", 10.0);
 key.window_start = None;
 store.create_key(&key).unwrap();
 // Near-limit committed spend on the legacy row.
 store
 .update_usage_counters("k-null-anchor", 8.0, 0)
 .unwrap();

 // An envelope larger than the remaining 2.0 rejects; a NULL anchor
 // must not be treated as a free window.
 let err = admit(&store, "k-null-anchor", 0, 5.0, 10, "req-null-1").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);

 // A fitting envelope admits, pinned to a `now` anchor.
 let (permit, snapshot) =
 admit(&store, "k-null-anchor", 0, 1.5, 10, "req-null-2").unwrap();
 assert!(permit.window_id.anchor <= Utc::now());
 assert!(permit.window_id.anchor > Utc::now() - chrono::Duration::seconds(5));
 // Stored spend still counts against the limit — no reset on the
 // NULL-anchor path.
 assert_eq!(snapshot.committed_spend_usd, 8.0);
 let reloaded = store.get_key_by_id("k-null-anchor").unwrap().unwrap();
 assert_eq!(reloaded.current_spend_usd, 8.0);
 assert_eq!(reloaded.window_start, None, "admission must not fabricate an anchor");
 // Only 0.5 remains: a further 1.0 envelope rejects.
 let err = admit(&store, "k-null-anchor", 0, 1.0, 10, "req-null-3").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
}

/// Late settlement of a lease-expired `unknown` permit with KNOWN usage is
/// accepted (review finding 3a): unknown → settled, counters charged,
/// history row written — a >15-minute stream still bills.
#[test]
fn late_settlement_of_unknown_permits_charges_known_usage() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-late", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-late", 0, 4.0, 500, "req-late").unwrap();

 // The lease expires while the request is still streaming: the sweeper
 // flips the reservation to `unknown`.
 store
 .conn
 .lock()
 .unwrap()
 .execute(
 "UPDATE virtual_key_reservations SET lease_expires_at = 0",
 [],
 )
 .unwrap();
 let recovered = store.recover_expired_reservations().unwrap();
 assert_eq!(recovered.len(), 1);
 assert_eq!(recovered[0].outcome, PermitState::Unknown);

 // The stream completes and reports real usage: the late settle MUST be
 // accepted, not silently dropped.
 let event = billable_event(&permit, "req-late#0", 300, 200, 0.75, true);
 assert!(
 store.settle_reservation(&permit, &event).unwrap(),
 "late known-usage settlement of an unknown permit must apply"
 );

 let reservation = store.get_reservation(&permit.id.to_string()).unwrap().unwrap();
 assert_eq!(reservation.state, PermitState::Settled);
 let key = store.get_key_by_id("k-late").unwrap().unwrap();
 assert_eq!(key.current_spend_usd, 0.75);
 assert_eq!(key.current_tokens_used, 500);
 let events: i64 = store
 .conn
 .lock()
 .unwrap()
 .query_row("SELECT COUNT(*) FROM virtual_key_usage_events", [], |row| {
 row.get(0)
 })
 .unwrap();
 assert_eq!(events, 1);
 // The liability is resolved: no unknown rows left, nothing outstanding.
 assert!(store.list_unknown_liabilities().unwrap().is_empty());
 let (_, snapshot) = admit(&store, "k-late", 0, 0.5, 10, "req-late-2").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 0.0);
}

/// Unknown liabilities stay outstanding for admission until reconciled
/// (review finding 3b): the sweeper's unknown transition must not make
/// in-flight liability vanish from the budget check.
#[test]
fn unknown_reservations_remain_outstanding_for_admission() {
 let (store, _temp) = temp_store();
 store.create_key(&admission_key("k-unk-out", 10.0)).unwrap();
 let (permit, _) = admit(&store, "k-unk-out", 0, 7.0, 100, "req-unk-out").unwrap();
 let event = billable_event(&permit, "req-unk-out#0", 0, 0, 0.0, false);
 assert!(store.settle_reservation(&permit, &event).unwrap());
 assert_eq!(
 store.get_reservation(&permit.id.to_string()).unwrap().unwrap().state,
 PermitState::Unknown
 );

 // The unknown 7.0 liability still counts: only 3.0 remains, so a 5.0
 // envelope rejects instead of silently re-spending the reserved money.
 let err = admit(&store, "k-unk-out", 0, 5.0, 10, "req-unk-out-2").unwrap_err();
 assert_eq!(err, PolicyError::BudgetExhausted);
 let (probe, snapshot) = admit(&store, "k-unk-out", 0, 2.0, 10, "req-unk-out-3").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 7.0);
 store.release_reservation(&probe).unwrap();

 // An explicit operator reconciliation (settle with known usage) frees it.
 let reconcile = billable_event(&permit, "req-unk-out#1", 10, 5, 1.0, true);
 assert!(store.settle_reservation(&permit, &reconcile).unwrap());
 let (_, snapshot) = admit(&store, "k-unk-out", 0, 0.5, 10, "req-unk-out-4").unwrap();
 assert_eq!(snapshot.outstanding_reservations_usd, 0.0);
 assert_eq!(snapshot.committed_spend_usd, 1.0);
}

/// A settled old-window event does not reduce the NEW window's USD
/// availability beyond the documented carryover semantics (review finding
/// 6): rollover zeroes the committed spend, carryover accrues once from
/// the old window's facts, and the old-window settlement stays attributed
/// to its own window.
#[test]
fn settled_old_window_event_does_not_block_new_window() {
 let (store, _temp) = temp_store();
 let mut key = admission_key("k-window", 10.0);
 key.budget_window = Some(BudgetWindow::Daily);
 key.budget_carryover = false;
 store.create_key(&key).unwrap();

 // Old-window reservation and its known-usage settlement.
 let (permit, _) = admit(&store, "k-window", 0, 4.0, 100, "req-old").unwrap();
 assert_eq!(permit.window_id.generation, 0);
 let event = billable_event(&permit, "req-old#0", 100, 50, 4.0, true);
 assert!(store.settle_reservation(&permit, &event).unwrap());
 assert_eq!(
 store.get_key_by_id("k-window").unwrap().unwrap().current_spend_usd,
 4.0
 );

 // Expire the anchor; the next admission rolls the window over: the
 // rollover zeroes committed spend, so the full limit is available
 // again (flag-off: no carryover credit) — the old-window settlement
 // does not follow the tenant into the new window.
 store
 .conn
 .lock()
 .unwrap()
 .execute(
 "UPDATE virtual_keys SET window_start_timestamp = ?1 WHERE id = 'k-window'",
 params![(Utc::now() - chrono::Duration::days(3)).timestamp()],
 )
 .unwrap();
 let (permit2, snapshot) = admit(&store, "k-window", 0, 9.0, 10, "req-new").unwrap();
 assert_eq!(snapshot.committed_spend_usd, 0.0);
 assert_eq!(snapshot.carryover_credit, 0.0);
 assert_eq!(snapshot.outstanding_reservations_usd, 0.0);
 assert_eq!(permit2.window_id.generation, 1);
 let reloaded = store.get_key_by_id("k-window").unwrap().unwrap();
 assert_eq!(reloaded.current_spend_usd, 0.0);
}

/// Rollover conservatively double-counts old-window in-flight token
/// reservations against the new window's token budget (review finding 5,
/// documented behavior): the token counters reset, but the outstanding
/// envelopes keep counting until they settle.
#[test]
fn rollover_keeps_old_window_token_reservations_outstanding() {
 let (store, _temp) = temp_store();
 let mut key = admission_key("k-token-roll", 10.0);
 key.token_budget = Some(1_000);
 store.create_key(&key).unwrap();

 // Old-window reservation (fresh anchor, generation 0), still in flight
 // when the window rolls over.
 let (permit, _) = admit(&store, "k-token-roll", 0, 1.0, 600, "req-token-old").unwrap();
 assert_eq!(permit.window_id.generation, 0);

 // Expire the anchor: the next admission rolls into generation 1. The
 // token counters reset, but the 600-token old-window envelope still
 // counts — a 500-token envelope exceeds the remaining 400 and rejects.
 store
 .conn
 .lock()
 .unwrap()
 .execute(
 "UPDATE virtual_keys SET window_start_timestamp = ?1 WHERE id = 'k-token-roll'",
 params![(Utc::now() - chrono::Duration::days(3)).timestamp()],
 )
 .unwrap();
 let err = admit(&store, "k-token-roll", 0, 1.0, 500, "req-token-new").unwrap_err();
 assert_eq!(err, PolicyError::TokenBudgetExhausted);
 let (permit2, snapshot) =
 admit(&store, "k-token-roll", 0, 1.0, 300, "req-token-ok").unwrap();
 assert_eq!(permit2.window_id.generation, 1);
 assert_eq!(snapshot.committed_tokens, 0);
 assert_eq!(snapshot.outstanding_reservations_tokens, 600);
 // Free the probe reservation so it does not pollute the settle check.
 store.release_reservation(&permit2).unwrap();

 // Once the old-window reservation settles, its envelope frees; the
 // settled tokens land on the new window's committed counter (the
 // reservation outlived the rollover, so the charge is current-window).
 let event = billable_event(&permit, "req-token-old#0", 400, 100, 0.5, true);
 assert!(store.settle_reservation(&permit, &event).unwrap());
 let (_, snapshot) = admit(&store, "k-token-roll", 0, 0.0, 0, "req-token-after").unwrap();
 assert_eq!(snapshot.outstanding_reservations_tokens, 0);
 assert_eq!(snapshot.committed_tokens, 500);
}}

