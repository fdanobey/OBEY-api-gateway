//! SQLite-backed persistence for admin authentication (`admin-auth.db`).
//!
//! This module owns the schema for the `users`, `sessions`, `recovery_codes`
//! and `audit_events` tables and provides the CRUD operations used by the
//! higher-level `admin_auth` services. The connection is wrapped in an
//! `Arc<Mutex<Connection>>` to match the pattern used by the virtual-key
//! store (`virtual_keys/store.rs`).
//!
//! Login-failure counting is deliberately NOT stored here: the existing
//! `AdminThrottleState` DashMap in `admin/mod.rs` is the single throttle
//! mechanism for every login surface (Basic auth, local login, TOTP verify).
//!
//! Secrets discipline: `password_hash`, `totp_enc`, `token_hash` and
//! `code_hash` columns hold one-way hashes or sealed envelopes only. This
//! module never logs row contents — errors carry column names and row counts,
//! never values — and the raw cookie value never reaches the database (the
//! caller stores only its SHA-256 hex via [`crate::virtual_keys::sha256_hex`]).
//!
//! `open_with_key` mirrors the explicit-key test seam of `oauth/store.rs`:
//! production code opens with [`AdminAuthStore::open`] and encrypts TOTP seeds
//! through the process master key (`secrets::encrypt_for_purpose`), while
//! hermetic tests open with an explicit 256-bit key and use the
//! `secrets::*_with_key` variants via [`AdminAuthStore::encryption_key`].

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::types::Type as SqlType;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};
use uuid::Uuid;

/// Error type for [`AdminAuthStore`] operations.
#[derive(Debug, thiserror::Error)]
pub enum AdminAuthStoreError {
    #[error("Database error: {0}")]
    Database(#[from] rusqlite::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid stored data: {0}")]
    InvalidData(String),

    #[error("User not found: {0}")]
    UserNotFound(String),

    #[error("Session not found: {0}")]
    SessionNotFound(String),

#[error("Blocking task failed: {0}")]
TaskFailed(String),

#[error("admin-auth store lock poisoned")]
LockPoisoned,
}

/// Admin roles, cumulative: `admin` ⊃ `operator` ⊃ `viewer`.
///
/// This is the **persistence type** stored in `users.role`. The
/// authorization type is [`super::rbac::Role`] (the permission-matrix
/// vocabulary); `middleware.rs` owns the converters between the two.
/// The enums are kept distinct deliberately: the store enum must remain
/// stable for the database schema while `rbac::Role` evolves with the
/// permission matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Admin,
    Operator,
    Viewer,
}

impl Role {
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Admin => "admin",
            Role::Operator => "operator",
            Role::Viewer => "viewer",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "admin" => Some(Role::Admin),
            "operator" => Some(Role::Operator),
            "viewer" => Some(Role::Viewer),
            _ => None,
        }
    }
}

/// How a session was established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoginMethod {
 Sso,
 Local,
 BreakGlass,
 /// Synthetic marker for the credential-free open modes
 /// (`LoopbackOpen`/`OpenWarnedLegacy`/`OpenOptIn`): a pass-through
 /// request-extension identity, never a persisted session row.
 OpenMode,
 /// Limited session issued between the primary-credential check and
 /// TOTP enrollment (`require_mfa` gate). Authorizes only the
 /// enrollment routes; never a fully authenticated session.
 PreEnrollment,
}

impl LoginMethod {
 pub fn as_str(self) -> &'static str {
 match self {
 LoginMethod::Sso => "sso",
 LoginMethod::Local => "local",
 LoginMethod::BreakGlass => "break-glass",
 LoginMethod::OpenMode => "open-mode",
 LoginMethod::PreEnrollment => "pre-enrollment",
 }
 }

 pub fn parse(s: &str) -> Option<Self> {
 match s {
 "sso" => Some(LoginMethod::Sso),
 "local" => Some(LoginMethod::Local),
 "break-glass" => Some(LoginMethod::BreakGlass),
 "open-mode" => Some(LoginMethod::OpenMode),
 "pre-enrollment" => Some(LoginMethod::PreEnrollment),
 _ => None,
 }
 }
}

/// A row of the `users` table.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredUser {
    pub id: String,
    pub username: String,
    pub display_name: Option<String>,
    pub role: Role,
    /// Argon2id PHC string; `None` for SSO-only users.
    pub password_hash: Option<String>,
    /// Sealed TOTP seed envelope (`enc-v2:admin-totp:...`); `None` until enrolled.
    pub totp_enc: Option<String>,
    pub totp_enabled: bool,
    /// Last accepted TOTP step, for replay protection (Req 3.10).
    pub last_totp_step: Option<i64>,
    pub created_at: Option<String>,
    pub last_login_at: Option<String>,
}

/// A row of the `sessions` table.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredSession {
    /// SHA-256 hex of the cookie value (never the cookie itself).
    pub token_hash: String,
    pub user_id: String,
    pub created_at: Option<String>,
    pub last_used_at: Option<String>,
    pub source_ip: Option<String>,
    pub user_agent: Option<String>,
    pub login_method: Option<LoginMethod>,
    /// Absolute cap (`created_at` + 12 h), RFC 3339.
    pub expires_at: Option<String>,
}

/// A row of the `recovery_codes` table.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredRecoveryCode {
    pub user_id: String,
    /// SHA-256 hex of the plaintext recovery code.
    pub code_hash: String,
    pub used: bool,
}

/// A row of the `audit_events` table.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditEvent {
    pub id: i64,
    pub ts: Option<String>,
    pub actor: Option<String>,
    pub method: Option<String>,
    pub action: Option<String>,
    pub detail: Option<String>,
    pub source_ip: Option<String>,
}

/// A new audit event to insert.
#[derive(Debug, Clone)]
pub struct NewAuditEvent {
    pub actor: Option<String>,
    pub method: Option<String>,
    pub action: Option<String>,
    pub detail: Option<String>,
    pub source_ip: Option<String>,
}

/// Schema version recorded in `PRAGMA user_version`. Bumped by future
/// migrations; `open_inner` stamps it after `create_schema`/`ensure_columns`.
pub const SCHEMA_VERSION: i32 = 1;

/// SQLite-backed admin-auth store. Cheaply cloneable via the shared
/// connection handle.
#[derive(Clone)]
pub struct AdminAuthStore {
    conn: Arc<Mutex<Connection>>,
    /// Explicit 256-bit key from [`AdminAuthStore::open_with_key`]; `None`
    /// for production opens, which use the process master key instead.
    key: Option<[u8; 32]>,
    db_path: PathBuf,
}

impl AdminAuthStore {
    /// Open (or create) the database at `path` and run the additive schema
    /// migration. TOTP seeds are sealed with the process master key.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, AdminAuthStoreError> {
        Self::open_inner(path, None)
    }

    /// Store bound to an explicit 256-bit key instead of the process master
    /// key. Test-support seam matching `oauth/store.rs::with_key`: tests seed
    /// and read envelopes with `secrets::encrypt_for_purpose_with_key` /
    /// `decrypt_for_purpose_with_key` under the same key, so no test reads or
    /// creates the operator's real master key and no two tests race the
    /// process-global storage directory.
    pub fn open_with_key(
        path: impl Into<PathBuf>,
        key: [u8; 32],
    ) -> Result<Self, AdminAuthStoreError> {
        Self::open_inner(path, Some(key))
    }

    /// The explicit key this store was opened with, if any. Later tasks
    /// (`totp.rs`) use it to select the `secrets::*_with_key` envelope
    /// variants; `None` means the process master key is in charge.
    pub fn encryption_key(&self) -> Option<[u8; 32]> {
        self.key
    }

    fn open_inner(path: impl Into<PathBuf>, key: Option<[u8; 32]>) -> Result<Self, AdminAuthStoreError> {
        let db_path = path.into();
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let conn = Connection::open(&db_path)?;
        // Same durability/concurrency setup as `virtual_keys/store.rs`: WAL
        // + `synchronous=NORMAL` removes the per-commit fsync and
        // `busy_timeout` makes lock contention wait instead of failing, so a
        // burst of session writes cannot park every Tokio worker.
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
 Self::create_schema(&conn)?;
 Self::ensure_columns(&conn)?;
 Self::stamp_schema_version(&conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            key,
            db_path,
        })
    }

    /// Record the schema version in `PRAGMA user_version` so future
/// migrations have an anchor. A database written by a NEWER version is
/// rejected rather than silently downgraded.
fn stamp_schema_version(conn: &Connection) -> Result<(), AdminAuthStoreError> {
 let current: i32 = conn.query_row("PRAGMA user_version", [], |row| row.get(0))?;
 if current > SCHEMA_VERSION {
 return Err(AdminAuthStoreError::InvalidData(format!(
 "admin-auth.db schema version {current} is newer than this build supports ({SCHEMA_VERSION})"
 )));
 }
 if current < SCHEMA_VERSION {
 conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
 }
 Ok(())
}

/// Database file this store was opened against.
    pub fn path(&self) -> &Path {
        &self.db_path
    }

    /// Create the v1 schema (additive, idempotent). No `login_failures`
    /// table: login throttling lives in the existing `AdminThrottleState`.
    fn create_schema(conn: &Connection) -> Result<(), AdminAuthStoreError> {
        conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT,
                role TEXT NOT NULL CHECK(role IN ('admin','operator','viewer')),
                password_hash TEXT,
                totp_enc TEXT,
                totp_enabled INTEGER NOT NULL DEFAULT 0,
                last_totp_step INTEGER,
                created_at TEXT,
                last_login_at TEXT
            );
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT,
                last_used_at TEXT,
                source_ip TEXT,
                user_agent TEXT,
                login_method TEXT,
                expires_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions(user_id);
            CREATE TABLE IF NOT EXISTS recovery_codes (
                user_id TEXT NOT NULL,
                code_hash TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, code_hash)
            );
            CREATE TABLE IF NOT EXISTS audit_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT,
                actor TEXT,
                method TEXT,
                action TEXT,
                detail TEXT,
                source_ip TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_audit_events_ts ON audit_events(ts);",
        )?;
        Ok(())
    }

    /// Additive `ensure_column`-style migration for future schema evolution:
    /// every column the current code reads is guaranteed to exist even on a
    /// database created by an earlier partial schema. No-ops on a fresh
    /// `create_schema` database.
    fn ensure_columns(conn: &Connection) -> Result<(), AdminAuthStoreError> {
        const COLUMNS: [(&str, &str, &str); 4] = [
            ("users", "last_totp_step", "INTEGER"),
            ("sessions", "source_ip", "TEXT"),
            ("sessions", "user_agent", "TEXT"),
            ("audit_events", "source_ip", "TEXT"),
        ];
        for (table, column, decl) in COLUMNS {
            ensure_column(conn, table, column, decl)?;
        }
        Ok(())
    }

/// Acquire the connection lock, mapping a poisoned mutex to a typed
/// error instead of panicking: after one panicked holder every request
/// would otherwise panic. The middleware maps this to a fail-closed 503.
fn lock(&self) -> Result<std::sync::MutexGuard<'_, Connection>, AdminAuthStoreError> {
 self.conn.lock().map_err(|_| AdminAuthStoreError::LockPoisoned)
}

    // ------------------------------------------------------------------
    // Users
    // ------------------------------------------------------------------

    /// Create a user. Fails with a database constraint error on a duplicate
    /// username; no secret column is logged.
    pub fn create_user(&self, user: &StoredUser) -> Result<(), AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO users
                (id, username, display_name, role, password_hash, totp_enc,
                 totp_enabled, last_totp_step, created_at, last_login_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                user.id,
                user.username,
                user.display_name,
                user.role.as_str(),
                user.password_hash,
                user.totp_enc,
                user.totp_enabled as i64,
                user.last_totp_step,
                user.created_at,
                user.last_login_at,
            ],
        )?;
        Ok(())
    }

    /// Create a user with a generated id and current timestamp, or return the
    /// existing row when the username is already taken (SSO auto-provision).
    pub fn create_or_get_user(
        &self,
        username: &str,
        display_name: Option<&str>,
        role: Role,
    ) -> Result<(StoredUser, bool), AdminAuthStoreError> {
        let created = StoredUser {
            id: Uuid::new_v4().to_string(),
            username: username.to_string(),
            display_name: display_name.map(str::to_string),
            role,
            password_hash: None,
            totp_enc: None,
            totp_enabled: false,
            last_totp_step: None,
            created_at: Some(now_rfc3339()),
            last_login_at: None,
        };
        match self.create_user(&created) {
            Ok(()) => Ok((created, true)),
            Err(AdminAuthStoreError::Database(rusqlite::Error::SqliteFailure(err, _)))
                if err.code == rusqlite::ErrorCode::ConstraintViolation =>
            {
                let existing = self
                    .get_user_by_username(username)?
                    .ok_or_else(|| AdminAuthStoreError::InvalidData("username vanished".into()))?;
                Ok((existing, false))
            }
            Err(e) => Err(e),
        }
    }

    pub fn get_user_by_username(&self, username: &str) -> Result<Option<StoredUser>, AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT id, username, display_name, role, password_hash, totp_enc,
                    totp_enabled, last_totp_step, created_at, last_login_at
             FROM users WHERE username = ?1",
            params![username],
            row_to_user,
        )
        .optional()
        .map_err(AdminAuthStoreError::from)
    }

    pub fn get_user_by_id(&self, id: &str) -> Result<Option<StoredUser>, AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT id, username, display_name, role, password_hash, totp_enc,
                    totp_enabled, last_totp_step, created_at, last_login_at
             FROM users WHERE id = ?1",
            params![id],
            row_to_user,
        )
        .optional()
        .map_err(AdminAuthStoreError::from)
    }

    pub fn list_users(&self) -> Result<Vec<StoredUser>, AdminAuthStoreError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, username, display_name, role, password_hash, totp_enc,
                    totp_enabled, last_totp_step, created_at, last_login_at
             FROM users ORDER BY username",
        )?;
        let rows = stmt.query_map([], row_to_user)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(AdminAuthStoreError::from)
    }

    /// Update a user's role. Errors with [`AdminAuthStoreError::UserNotFound`]
    /// when the id does not exist.
    pub fn update_role(&self, user_id: &str, role: Role) -> Result<(), AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE users SET role = ?1 WHERE id = ?2",
            params![role.as_str(), user_id],
        )?;
        if changed == 0 {
            return Err(AdminAuthStoreError::UserNotFound(user_id.to_string()));
        }
        Ok(())
    }

    /// Set (or clear, with `None`) the Argon2id PHC password hash.
    pub fn set_password_hash(
        &self,
        user_id: &str,
        password_hash: Option<&str>,
    ) -> Result<(), AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE users SET password_hash = ?1 WHERE id = ?2",
            params![password_hash, user_id],
        )?;
        if changed == 0 {
            return Err(AdminAuthStoreError::UserNotFound(user_id.to_string()));
        }
        Ok(())
    }

    /// Update `last_login_at` to now.
    pub fn record_login(&self, user_id: &str) -> Result<(), AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE users SET last_login_at = ?1 WHERE id = ?2",
            params![now_rfc3339(), user_id],
        )?;
        if changed == 0 {
            return Err(AdminAuthStoreError::UserNotFound(user_id.to_string()));
        }
        Ok(())
    }

    /// Delete a user and, in the same transaction, every dependent session,
    /// recovery code and TOTP state (ownership is `user_id`-keyed).
    pub fn delete_user(&self, user_id: &str) -> Result<(), AdminAuthStoreError> {
        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let existed = {
            let mut stmt = tx.prepare("SELECT 1 FROM users WHERE id = ?1")?;
            stmt.exists(params![user_id])?
        };
        if !existed {
            return Err(AdminAuthStoreError::UserNotFound(user_id.to_string()));
            // transaction rolls back on drop
        }
        tx.execute("DELETE FROM sessions WHERE user_id = ?1", params![user_id])?;
        tx.execute(
            "DELETE FROM recovery_codes WHERE user_id = ?1",
            params![user_id],
        )?;
        tx.execute("DELETE FROM users WHERE id = ?1", params![user_id])?;
        tx.commit()?;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Sessions
    // ------------------------------------------------------------------

/// Insert or replace a session keyed by the SHA-256 hex of the cookie
/// value. The plaintext cookie value must never be passed here.
///
/// Login traffic also drives the opportunistic expired-session sweep:
/// every issue removes rows whose `expires_at` has passed, so the table
/// self-cleans without a dedicated production scheduler (validation still
/// deletes expired rows on sight).
pub fn upsert_session(&self, session: &StoredSession) -> Result<(), AdminAuthStoreError> {
 let mut conn = self.lock()?;
 let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
 tx.execute(
 "DELETE FROM sessions WHERE expires_at IS NOT NULL AND expires_at <= ?1",
 params![now_rfc3339()],
 )?;
 tx.execute(
 "INSERT INTO sessions
 (token_hash, user_id, created_at, last_used_at, source_ip,
 user_agent, login_method, expires_at)
 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
 ON CONFLICT(token_hash) DO UPDATE SET
 user_id = excluded.user_id,
 created_at = excluded.created_at,
 last_used_at = excluded.last_used_at,
 source_ip = excluded.source_ip,
 user_agent = excluded.user_agent,
 login_method = excluded.login_method,
 expires_at = excluded.expires_at",
 params![
 session.token_hash,
 session.user_id,
 session.created_at,
 session.last_used_at,
 session.source_ip,
 session.user_agent,
 session.login_method.map(LoginMethod::as_str),
 session.expires_at,
 ],
 )?;
 tx.commit()?;
 Ok(())
}

    pub fn get_session_by_hash(
        &self,
        token_hash: &str,
    ) -> Result<Option<StoredSession>, AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT token_hash, user_id, created_at, last_used_at, source_ip,
                    user_agent, login_method, expires_at
             FROM sessions WHERE token_hash = ?1",
            params![token_hash],
            row_to_session,
        )
        .optional()
        .map_err(AdminAuthStoreError::from)
    }

    pub fn list_sessions_for_user(
        &self,
        user_id: &str,
    ) -> Result<Vec<StoredSession>, AdminAuthStoreError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT token_hash, user_id, created_at, last_used_at, source_ip,
                    user_agent, login_method, expires_at
             FROM sessions WHERE user_id = ?1 ORDER BY created_at",
        )?;
        let rows = stmt.query_map(params![user_id], row_to_session)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(AdminAuthStoreError::from)
    }

    /// Delete one session by token hash; returns whether a row was removed.
    pub fn delete_session(&self, token_hash: &str) -> Result<bool, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "DELETE FROM sessions WHERE token_hash = ?1",
            params![token_hash],
        )?;
        Ok(changed > 0)
    }

    /// Revoke every session of a user; returns the number of rows removed.
    pub fn delete_sessions_for_user(&self, user_id: &str) -> Result<usize, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "DELETE FROM sessions WHERE user_id = ?1",
            params![user_id],
        )?;
        Ok(changed)
    }

    /// Bump `last_used_at` (idle-TTL sliding window) without touching the
    /// absolute `expires_at` cap.
    pub fn touch_session(&self, token_hash: &str) -> Result<bool, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE sessions SET last_used_at = ?1 WHERE token_hash = ?2",
            params![now_rfc3339(), token_hash],
        )?;
        Ok(changed > 0)
    }

/// Delete every expired session; returns the number of rows removed.
/// Production sweeps happen opportunistically inside [`Self::upsert_session`];
/// this remains the explicit variant (validate-on-sight and tests).
pub fn delete_expired_sessions(&self, now: &DateTime<Utc>) -> Result<usize, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "DELETE FROM sessions WHERE expires_at IS NOT NULL AND expires_at <= ?1",
            params![format_rfc3339(now)],
        )?;
        Ok(changed)
    }

    // ------------------------------------------------------------------
    // TOTP
    // ------------------------------------------------------------------

    /// Store the sealed TOTP seed envelope (encryption happens in the caller
    /// — `totp.rs` — via `secrets::encrypt_for_purpose`). Passing `None`
    /// clears the enrollment (MFA reset).
    pub fn set_totp(
        &self,
        user_id: &str,
        totp_enc: Option<&str>,
        enabled: bool,
    ) -> Result<(), AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "UPDATE users SET totp_enc = ?1, totp_enabled = ?2, last_totp_step = NULL WHERE id = ?3",
            params![totp_enc, enabled as i64, user_id],
        )?;
        if changed == 0 {
            return Err(AdminAuthStoreError::UserNotFound(user_id.to_string()));
        }
        Ok(())
    }

    /// Read the sealed TOTP envelope and enabled flag.
    pub fn get_totp(&self, user_id: &str) -> Result<Option<(Option<String>, bool)>, AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.query_row(
            "SELECT totp_enc, totp_enabled FROM users WHERE id = ?1",
            params![user_id],
            |row| {
                Ok((
                    row.get::<_, Option<String>>(0)?,
                    row.get::<_, i64>(1)? != 0,
                ))
            },
        )
        .optional()
        .map_err(AdminAuthStoreError::from)
    }

/// Persist the last accepted TOTP step for replay protection (Req 3.10).
/// Monotonic: a step at or below the stored one is not recorded, so a
/// delayed older write cannot reopen a consumed step.
pub fn record_totp_step(&self, user_id: &str, step: i64) -> Result<bool, AdminAuthStoreError> {
 let conn = self.lock()?;
 let changed = conn.execute(
 "UPDATE users
 SET last_totp_step = ?1
 WHERE id = ?2 AND (last_totp_step IS NULL OR last_totp_step < ?1)",
 params![step, user_id],
 )?;
 Ok(changed > 0)
}

/// Atomic compare-and-record for TOTP replay protection: sets
/// `last_totp_step` to `step` only when the stored value is `NULL` or
/// strictly older, inside one `Immediate` transaction, and returns
/// whether a row was updated.
///
/// This is the concurrency-safe form of [`Self::record_totp_step`]: two
/// requests presenting the same code race a single conditional
/// `UPDATE`, so exactly one wins the step and the loser observes
/// `Ok(false)` and must reject the code as a replay.
pub fn record_totp_step_if_greater(&self, user_id: &str, step: i64) -> Result<bool, AdminAuthStoreError> {
let mut conn = self.lock()?;
let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
let changed = tx.execute(
"UPDATE users
SET last_totp_step = ?1
WHERE id = ?2 AND (last_totp_step IS NULL OR last_totp_step < ?1)",
params![step, user_id],
)?;
tx.commit()?;
Ok(changed > 0)
}

/// Master-key rotation seam (master-key-kms-rotation, design Component
/// 3): re-encrypt every enrolled user's sealed TOTP seed (`totp_enc`,
/// `admin-totp` purpose) under the CURRENT master-key version, skipping
/// rows already on it (idempotent re-runs). All updates land in ONE
/// transaction. An envelope no retained version decrypts is COUNTED as
/// failed and left untouched, never an error (Req 2.4); its
/// still-referenced version is reported for prune protection. Never
/// logs seed material or ciphertext.
pub fn re_encrypt_totp_seeds(
&self,
) -> Result<crate::secrets::StoreReEncryptReport, AdminAuthStoreError> {
let current = crate::secrets::current_key_version()
.map_err(|error| AdminAuthStoreError::InvalidData(error.to_string()))?;
let mut report = crate::secrets::StoreReEncryptReport::default();

let mut conn = self.lock()?;
let tx = conn.transaction()?;
let rows: Vec<(String, String)> = {
let mut stmt = tx.prepare("SELECT id, totp_enc FROM users WHERE totp_enc IS NOT NULL")?;
let rows = stmt.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
rows.collect::<Result<Vec<_>, _>>()?
};

for (id, ciphertext) in rows {
if self.key.is_none()
&& crate::secrets::decrypting_version_for(super::totp::TOTP_PURPOSE, &ciphertext)
== Some(current)
{
continue;
}
let re_encrypted = match self.key {
Some(key) => crate::secrets::decrypt_for_purpose_with_key(
&key,
super::totp::TOTP_PURPOSE,
&ciphertext,
)
.and_then(|plaintext| {
crate::secrets::encrypt_for_purpose_with_key(
&key,
super::totp::TOTP_PURPOSE,
&plaintext,
)
}),
None => crate::secrets::decrypt_for_purpose(super::totp::TOTP_PURPOSE, &ciphertext)
.and_then(|plaintext| {
crate::secrets::encrypt_for_purpose(super::totp::TOTP_PURPOSE, &plaintext)
}),
};
match re_encrypted {
Ok(new_blob) => {
tx.execute(
"UPDATE users SET totp_enc = ?1 WHERE id = ?2",
params![new_blob, id],
)?;
report.re_encrypted += 1;
}
Err(_) => {
report.failed += 1;
if let Some(version) = crate::secrets::decrypting_version_for(
super::totp::TOTP_PURPOSE,
&ciphertext,
) {
*report.stale_versions.entry(version).or_insert(0) += 1;
}
}
}
}
tx.commit()?;
Ok(report)
}

    // ------------------------------------------------------------------
    // Recovery codes
    // ------------------------------------------------------------------

    /// Replace all recovery codes of a user with the given SHA-256 hashes.
    pub fn replace_recovery_codes(
        &self,
        user_id: &str,
        code_hashes: &[String],
    ) -> Result<(), AdminAuthStoreError> {
        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        tx.execute("DELETE FROM recovery_codes WHERE user_id = ?1", params![user_id])?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO recovery_codes (user_id, code_hash, used) VALUES (?1, ?2, 0)",
            )?;
            for hash in code_hashes {
                stmt.execute(params![user_id, hash])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// List all recovery-code rows of a user (hashes only; never plaintext).
    pub fn list_recovery_codes(&self, user_id: &str) -> Result<Vec<StoredRecoveryCode>, AdminAuthStoreError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT user_id, code_hash, used FROM recovery_codes WHERE user_id = ?1 ORDER BY code_hash",
        )?;
        let rows = stmt.query_map(params![user_id], |row| {
            Ok(StoredRecoveryCode {
                user_id: row.get(0)?,
                code_hash: row.get(1)?,
                used: row.get::<_, i64>(2)? != 0,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(AdminAuthStoreError::from)
    }

    /// Consume one recovery code: flips `used` to 1 and returns the user id.
    ///
    /// Transactional single-use: the `Immediate` transaction plus the
    /// `AND used = 0` predicate in the `UPDATE` make exactly one of N
    /// concurrent consumes succeed; the others observe zero changed rows and
    /// return `Ok(None)`. The predicate lives in the `UPDATE` itself (not a
    /// separate read), so there is no check-then-act window.
    pub fn consume_recovery_code(
        &self,
        code_hash: &str,
    ) -> Result<Option<String>, AdminAuthStoreError> {
        let mut conn = self.lock()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let user_id: Option<String> = {
            let changed = tx.execute(
                "UPDATE recovery_codes SET used = 1 WHERE code_hash = ?1 AND used = 0",
                params![code_hash],
            )?;
            if changed == 0 {
                None
            } else {
                tx.query_row(
                    "SELECT user_id FROM recovery_codes WHERE code_hash = ?1",
                    params![code_hash],
                    |row| row.get(0),
                )?
            }
        };
        tx.commit()?;
        Ok(user_id)
    }

    /// Delete every recovery code of a user.
    pub fn delete_recovery_codes(&self, user_id: &str) -> Result<usize, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "DELETE FROM recovery_codes WHERE user_id = ?1",
            params![user_id],
        )?;
        Ok(changed)
    }

    // ------------------------------------------------------------------
    // Audit
    // ------------------------------------------------------------------

    /// Append an audit event; returns the new row id. The action string
    /// doubles as the event class (e.g. `auth.failed`, `sso.login.rejected`).
    pub fn insert_audit_event(&self, event: &NewAuditEvent) -> Result<i64, AdminAuthStoreError> {
        let conn = self.lock()?;
        conn.execute(
            "INSERT INTO audit_events (ts, actor, method, action, detail, source_ip)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                now_rfc3339(),
                event.actor,
                event.method,
                event.action,
                event.detail,
                event.source_ip,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// List the newest `limit` audit events whose `action` starts with
    /// `class_prefix` (e.g. `"auth."` or `"sso."`). Empty prefix matches all
    /// classes.
    pub fn list_audit_events(
        &self,
        class_prefix: &str,
        limit: usize,
    ) -> Result<Vec<AuditEvent>, AdminAuthStoreError> {
        let conn = self.lock()?;
        let mut stmt = conn.prepare(
            "SELECT id, ts, actor, method, action, detail, source_ip
             FROM audit_events
             WHERE action LIKE ?1 ESCAPE '~'
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let pattern = format!("{}%", escape_like(class_prefix));
        let rows = stmt.query_map(params![pattern, limit as i64], row_to_audit_event)?;
        rows.collect::<std::result::Result<Vec<_>, _>>()
            .map_err(AdminAuthStoreError::from)
    }

/// Delete audit events older than `before`; returns the number removed.
/// Test-only: production has no retention caller yet, so the method is
/// gated to keep the build free of dead code (a later retention task can
/// un-gate it).
#[cfg(test)]
pub fn delete_audit_events_before(
        &self,
        before: &DateTime<Utc>,
    ) -> Result<usize, AdminAuthStoreError> {
        let conn = self.lock()?;
        let changed = conn.execute(
            "DELETE FROM audit_events WHERE ts IS NOT NULL AND ts < ?1",
            params![format_rfc3339(before)],
        )?;
        Ok(changed)
    }
}

/// Run a blocking `admin-auth.db` operation on the blocking thread pool.
///
/// Every [`AdminAuthStore`] method takes a `std::sync::Mutex<Connection>` and
/// performs synchronous SQLite I/O. Calling those directly from an async
/// context parks a Tokio worker for the lock wait plus the query; the
/// blocking pool keeps async workers free, matching the `spawn_store_task`
/// discipline in `virtual_keys/mod.rs`.
pub async fn spawn_store_task<T, F>(task: F) -> Result<T, AdminAuthStoreError>
where
    F: FnOnce() -> Result<T, AdminAuthStoreError> + Send + 'static,
    T: Send + 'static,
{
    match tokio::task::spawn_blocking(task).await {
        Ok(result) => result,
        Err(error) => Err(AdminAuthStoreError::TaskFailed(error.to_string())),
    }
}

/// Add `column` (with SQL declaration `decl`) to `table` unless it already
/// exists (additive migration, same pattern as `webhooks/ledger.rs`).
fn ensure_column(
    conn: &Connection,
    table: &str,
    column: &str,
    decl: &str,
) -> Result<(), AdminAuthStoreError> {
    let exists = conn
        .prepare(&format!("PRAGMA table_info({table})"))?
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<std::result::Result<Vec<_>, _>>()?
        .iter()
        .any(|name| name == column);
    if !exists {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {decl}"),
            [],
        )?;
    }
    Ok(())
}

/// Current time as RFC 3339 (second precision, `Z` suffix). The single
/// shared helper for the `admin_auth` module (`users.rs`, `session.rs`
/// call this) so every persisted timestamp stays string-comparable.
pub(crate) fn now_rfc3339() -> String {
 format_rfc3339(&Utc::now())
}

pub(crate) fn format_rfc3339(at: &DateTime<Utc>) -> String {
 at.to_rfc3339_opts(SecondsFormat::Secs, true)
}

/// Escape `%`, `_` and the escape character for a SQL `LIKE` pattern.
fn escape_like(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        if ch == '%' || ch == '_' || ch == '~' {
            out.push('~');
        }
        out.push(ch);
    }
    out
}

fn row_to_user(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredUser> {
    let role_str: String = row.get(3)?;
    let role = Role::parse(&role_str).ok_or_else(|| {
        rusqlite::Error::FromSqlConversionFailure(
            3,
            SqlType::Text,
            format!("unknown role value in users.role").into(),
        )
    })?;
    Ok(StoredUser {
        id: row.get(0)?,
        username: row.get(1)?,
        display_name: row.get(2)?,
        role,
        password_hash: row.get(4)?,
        totp_enc: row.get(5)?,
        totp_enabled: row.get::<_, i64>(6)? != 0,
        last_totp_step: row.get(7)?,
        created_at: row.get(8)?,
        last_login_at: row.get(9)?,
    })
}

fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<StoredSession> {
    let method_str: Option<String> = row.get(6)?;
    let login_method = match method_str {
        Some(value) => Some(LoginMethod::parse(&value).ok_or_else(|| {
            rusqlite::Error::FromSqlConversionFailure(
                6,
                SqlType::Text,
                format!("unknown login_method value in sessions.login_method").into(),
            )
        })?),
        None => None,
    };
    Ok(StoredSession {
        token_hash: row.get(0)?,
        user_id: row.get(1)?,
        created_at: row.get(2)?,
        last_used_at: row.get(3)?,
        source_ip: row.get(4)?,
        user_agent: row.get(5)?,
        login_method,
        expires_at: row.get(7)?,
    })
}

fn row_to_audit_event(row: &rusqlite::Row<'_>) -> rusqlite::Result<AuditEvent> {
    Ok(AuditEvent {
        id: row.get(0)?,
        ts: row.get(1)?,
        actor: row.get(2)?,
        method: row.get(3)?,
        action: row.get(4)?,
        detail: row.get(5)?,
        source_ip: row.get(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::{decrypt_for_purpose_with_key, encrypt_for_purpose_with_key};

    /// The purpose bound used by `totp.rs` when sealing TOTP seeds. Not yet in
    /// the closed `secrets::PURPOSES` list (later task), so the round-trip
    /// test below pins the fallback purpose the store test uses.
    const TOTP_PURPOSE_FOR_TEST: &str = "provider_secret";

    fn temp_db_path(name: &str) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join(name);
        (dir, path)
    }

    fn sample_user(username: &str, role: Role) -> StoredUser {
        StoredUser {
            id: Uuid::new_v4().to_string(),
            username: username.to_string(),
            display_name: Some(format!("display {username}")),
            role,
            password_hash: None,
            totp_enc: None,
            totp_enabled: false,
            last_totp_step: None,
            created_at: Some(now_rfc3339()),
            last_login_at: None,
        }
    }

fn sample_session(user_id: &str, seed: &str, method: LoginMethod) -> StoredSession {
 StoredSession {
 token_hash: crate::virtual_keys::sha256_hex(&format!("cookie-{seed}")),
 user_id: user_id.to_string(),
 created_at: Some(now_rfc3339()),
 last_used_at: Some(now_rfc3339()),
 source_ip: Some("127.0.0.1".into()),
 user_agent: Some("test-agent".into()),
 login_method: Some(method),
 // A live session: the 12h absolute cap, so the opportunistic sweep
 // in `upsert_session` leaves it alone (tests override for expiry).
 expires_at: Some(format_rfc3339(&(Utc::now() + chrono::Duration::hours(12)))),
 }
}

    #[test]
    fn open_is_idempotent_and_has_no_login_failures_table() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = AdminAuthStore::open(&path).expect("first open");
        store
            .create_user(&sample_user("alice", Role::Admin))
            .expect("create user");
        // Re-open against the same file: migration is a no-op and data survives.
        let reopened = AdminAuthStore::open(&path).expect("second open");
        let users = reopened.list_users().expect("list users");
        assert_eq!(users.len(), 1);
        assert_eq!(users[0].username, "alice");
        drop(reopened);
        drop(store);
        // Schema v1 shape: the four tables exist, login_failures does not.
        let conn = Connection::open(&path).expect("raw open");
        for table in ["users", "sessions", "recovery_codes", "audit_events"] {
            let count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
                    params![table],
                    |row| row.get(0),
                )
                .expect("table count");
            assert_eq!(count, 1, "table {table} must exist");
        }
        let count: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'login_failures'",
                [],
                |row| row.get(0),
            )
            .expect("table count");
        assert_eq!(count, 0, "login_failures must not exist");
        drop(conn);
        drop(dir);
    }

#[test]
fn wal_mode_is_enabled() {
 let (dir, path) = temp_db_path("admin-auth.db");
 let store = AdminAuthStore::open(&path).expect("open");
 let mode: String = store
 .lock()
 .expect("lock")
 .pragma_query_value(None, "journal_mode", |row| row.get(0))
 .expect("journal_mode");
 assert_eq!(mode.to_lowercase(), "wal");
 drop(store);
 drop(dir);
}

#[test]
fn schema_version_is_stamped_and_newer_schema_is_rejected() {
 let (dir, path) = temp_db_path("admin-auth.db");
 {
 let store = AdminAuthStore::open(&path).expect("open");
 let version: i32 = store
 .lock()
 .expect("lock")
 .pragma_query_value(None, "user_version", |row| row.get(0))
 .expect("user_version");
 assert_eq!(version, SCHEMA_VERSION, "open stamps the schema version");
 }
 // Re-open is a no-op that keeps the stamped version (idempotent).
 let store = AdminAuthStore::open(&path).expect("reopen");
 let version: i32 = store
 .lock()
 .expect("lock")
 .pragma_query_value(None, "user_version", |row| row.get(0))
 .expect("user_version");
 assert_eq!(version, SCHEMA_VERSION);
 drop(store);
 // A database from a newer build fails closed instead of being used
 // with an unknown schema.
 let conn = Connection::open(&path).expect("raw open");
 conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1)
 .expect("bump user_version");
 drop(conn);
 match AdminAuthStore::open(&path) {
 Err(AdminAuthStoreError::InvalidData(message)) => {
 assert!(message.contains("newer"), "message: {message}")
 }
 Err(other) => panic!("expected InvalidData for a newer schema, got {other:?}"),
 Ok(_) => panic!("a newer schema must not open"),
 }
 drop(dir);
}

    #[test]
    fn explicit_key_round_trip() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let key = [7u8; 32];
        let store = AdminAuthStore::open_with_key(&path, key).expect("open with key");
        assert_eq!(store.encryption_key(), Some(key));
        // Hermetic envelope round-trip exactly like `oauth/store.rs` tests:
        // encrypt under the explicit key, persist, read back, decrypt.
        let user = sample_user("keyed", Role::Operator);
        store.create_user(&user).expect("create user");
        let secret = "JBSWY3DPEHPK3PXP";
        let sealed = encrypt_for_purpose_with_key(&key, TOTP_PURPOSE_FOR_TEST, secret)
            .expect("encrypt with key");
        store
            .set_totp(&user.id, Some(&sealed), true)
            .expect("set totp");
        let (stored_enc, enabled) = store.get_totp(&user.id).expect("get totp").expect("row");
        assert!(enabled);
        let opened = decrypt_for_purpose_with_key(&key, TOTP_PURPOSE_FOR_TEST, &stored_enc.expect("envelope"))
            .expect("decrypt with key");
        assert_eq!(opened, secret);
        // A wrong key must not decrypt the envelope.
        let wrong = decrypt_for_purpose_with_key(&[9u8; 32], TOTP_PURPOSE_FOR_TEST, &sealed);
        assert!(wrong.is_err());
        // Production opens never carry an explicit key.
        let plain = AdminAuthStore::open(&path).expect("plain open");
        assert_eq!(plain.encryption_key(), None);
        drop(plain);
        drop(store);
        drop(dir);
    }

    #[test]
    fn user_crud_and_role_update() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = AdminAuthStore::open(&path).expect("open");
        let alice = sample_user("alice", Role::Admin);
        store.create_user(&alice).expect("create alice");
        let bob = sample_user("bob", Role::Viewer);
        store.create_user(&bob).expect("create bob");

        // Duplicate username is rejected by the UNIQUE constraint.
        let dup = sample_user("alice", Role::Viewer);
        assert!(store.create_user(&dup).is_err());

        // create_or_get: first creates, second returns the existing row.
        let (carol, created) = store
            .create_or_get_user("carol", Some("Carol"), Role::Viewer)
            .expect("create carol");
        assert!(created);
        let (carol_again, created_again) = store
            .create_or_get_user("carol", Some("Other"), Role::Viewer)
            .expect("get carol");
        assert!(!created_again);
        assert_eq!(carol.id, carol_again.id);
        assert_eq!(carol_again.display_name.as_deref(), Some("Carol"));

        let fetched = store
            .get_user_by_username("alice")
            .expect("get alice")
            .expect("alice exists");
        assert_eq!(fetched, alice);
        assert_eq!(store.get_user_by_id(&alice.id).expect("by id"), Some(alice.clone()));
        assert!(store.get_user_by_username("nobody").expect("missing").is_none());

        let users = store.list_users().expect("list");
        assert_eq!(users.len(), 3);

        // Role update + password hash + login timestamp.
        store.update_role(&bob.id, Role::Operator).expect("update role");
        store
            .set_password_hash(&bob.id, Some("$argon2id$v=19$m=19456,t=2,p=1$c2FsdA$aGFzaA"))
            .expect("set password");
        store.record_login(&bob.id).expect("record login");
        let bob = store.get_user_by_id(&bob.id).expect("get bob").expect("bob exists");
        assert_eq!(bob.role, Role::Operator);
        assert!(bob.password_hash.as_deref().unwrap().starts_with("$argon2id$"));
        assert!(bob.last_login_at.is_some());

        // Unknown ids surface UserNotFound, not a silent no-op.
        match store.update_role("missing", Role::Admin) {
            Err(AdminAuthStoreError::UserNotFound(_)) => {}
            other => panic!("expected UserNotFound, got {other:?}"),
        }
        assert!(store.set_password_hash("missing", None).is_err());

        // Delete cascades dependent state.
        let mut session = sample_session(&alice.id, "a1", LoginMethod::Sso);
        session.expires_at = Some(now_rfc3339());
        store.upsert_session(&session).expect("session");
        store
            .replace_recovery_codes(&alice.id, &[crate::virtual_keys::sha256_hex("code-1")])
            .expect("recovery codes");
        store.delete_user(&alice.id).expect("delete alice");
        assert!(store.get_user_by_id(&alice.id).expect("gone").is_none());
        assert!(store.list_sessions_for_user(&alice.id).expect("sessions").is_empty());
        assert!(store.list_recovery_codes(&alice.id).expect("codes").is_empty());
        match store.delete_user(&alice.id) {
            Err(AdminAuthStoreError::UserNotFound(_)) => {}
            other => panic!("expected UserNotFound, got {other:?}"),
        }
        drop(store);
        drop(dir);
    }

    #[test]
    fn session_lifecycle() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = AdminAuthStore::open(&path).expect("open");
        let user = sample_user("alice", Role::Admin);
        store.create_user(&user).expect("create user");

        let session = sample_session(&user.id, "s1", LoginMethod::Sso);
        store.upsert_session(&session).expect("upsert");
        let fetched = store
            .get_session_by_hash(&session.token_hash)
            .expect("get")
            .expect("session exists");
        assert_eq!(fetched, session);

        // Upsert replaces the row for the same token hash.
        let mut updated = session.clone();
        updated.source_ip = Some("10.0.0.9".into());
        updated.login_method = Some(LoginMethod::Local);
        store.upsert_session(&updated).expect("upsert again");
        let fetched = store
            .get_session_by_hash(&session.token_hash)
            .expect("get")
            .expect("session exists");
        assert_eq!(fetched.source_ip.as_deref(), Some("10.0.0.9"));
        assert_eq!(fetched.login_method, Some(LoginMethod::Local));
        assert_eq!(store.list_sessions_for_user(&user.id).expect("list").len(), 1);

        // Touch updates last_used_at only.
        store.touch_session(&session.token_hash).expect("touch");
        let touched = store
            .get_session_by_hash(&session.token_hash)
            .expect("get")
            .expect("session exists");
        assert!(touched.last_used_at.is_some());
        assert_eq!(touched.expires_at, updated.expires_at);
        assert!(!store.touch_session("unknown-hash").expect("touch unknown"));

        // A second session for the same user, then revoke one, then all.
        let second = sample_session(&user.id, "s2", LoginMethod::BreakGlass);
        store.upsert_session(&second).expect("second session");
        assert_eq!(store.list_sessions_for_user(&user.id).expect("list").len(), 2);
        assert!(store.delete_session(&session.token_hash).expect("delete"));
        assert!(!store.delete_session(&session.token_hash).expect("delete again"));
        assert!(store.get_session_by_hash(&session.token_hash).expect("gone").is_none());
        assert_eq!(store.delete_sessions_for_user(&user.id).expect("revoke all"), 1);
        assert!(store.list_sessions_for_user(&user.id).expect("list").is_empty());

        // Expired sessions are swept by expires_at.
        let mut live = sample_session(&user.id, "s3", LoginMethod::Local);
        live.expires_at = Some(format_rfc3339(&(Utc::now() + chrono::Duration::hours(12))));
        let mut expired = sample_session(&user.id, "s4", LoginMethod::Local);
        expired.expires_at = Some(format_rfc3339(&(Utc::now() - chrono::Duration::hours(1))));
        store.upsert_session(&live).expect("live session");
        store.upsert_session(&expired).expect("expired session");
 assert_eq!(store.delete_expired_sessions(&Utc::now()).expect("sweep"), 1);
 assert!(store.get_session_by_hash(&live.token_hash).expect("live").is_some());
 assert!(store.get_session_by_hash(&expired.token_hash).expect("swept").is_none());

 // Opportunistic sweep: issuing (upserting) a new session removes
 // expired rows without an explicit sweep call.
 let mut stale = sample_session(&user.id, "s5", LoginMethod::Sso);
 stale.expires_at = Some(format_rfc3339(&(Utc::now() - chrono::Duration::hours(1))));
 store.upsert_session(&stale).expect("stale session");
 assert!(store.get_session_by_hash(&stale.token_hash).expect("stale row").is_some());
 let fresh = sample_session(&user.id, "s6", LoginMethod::Sso);
 store.upsert_session(&fresh).expect("fresh session triggers sweep");
 assert!(
 store.get_session_by_hash(&stale.token_hash).expect("swept on upsert").is_none(),
 "upsert_session must sweep expired rows"
 );
 assert!(store.get_session_by_hash(&fresh.token_hash).expect("fresh row").is_some());
 drop(store);
 drop(dir);
}

    #[test]
    fn totp_set_get_and_step_record() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = AdminAuthStore::open(&path).expect("open");
        let user = sample_user("alice", Role::Admin);
        store.create_user(&user).expect("create user");

        assert_eq!(store.get_totp(&user.id).expect("totp"), Some((None, false)));
        store
            .set_totp(&user.id, Some("enc-v2:admin-totp:nonce:ct"), true)
            .expect("set totp");
        let (enc, enabled) = store.get_totp(&user.id).expect("totp").expect("row");
        assert_eq!(enc.as_deref(), Some("enc-v2:admin-totp:nonce:ct"));
        assert!(enabled);

 // Step records are monotonic: older steps never overwrite newer ones.
 assert!(store.record_totp_step(&user.id, 100).expect("step"));
 assert!(!store.record_totp_step(&user.id, 99).expect("stale step"));
 assert!(!store.record_totp_step(&user.id, 100).expect("same step"));
 assert!(store.record_totp_step(&user.id, 101).expect("newer step"));
 let user_row = store.get_user_by_id(&user.id).expect("user").expect("row");
 assert_eq!(user_row.last_totp_step, Some(101));

 // The transactional compare-and-record form enforces the same
 // monotonicity: the same step loses, a newer step wins.
 assert!(!store
 .record_totp_step_if_greater(&user.id, 101)
 .expect("same step loses"));
 assert!(store
 .record_totp_step_if_greater(&user.id, 102)
 .expect("newer step wins"));
 let user_row = store.get_user_by_id(&user.id).expect("user").expect("row");
 assert_eq!(user_row.last_totp_step, Some(102));

        // MFA reset clears enrollment and the replay counter together.
        store.set_totp(&user.id, None, false).expect("reset totp");
        let user_row = store.get_user_by_id(&user.id).expect("user").expect("row");
        assert!(user_row.totp_enc.is_none());
        assert!(!user_row.totp_enabled);
        assert_eq!(user_row.last_totp_step, None);
        match store.set_totp("missing", None, false) {
            Err(AdminAuthStoreError::UserNotFound(_)) => {}
            other => panic!("expected UserNotFound, got {other:?}"),
        }
        drop(store);
        drop(dir);
    }

#[test]
fn totp_step_compare_and_record_allows_exactly_one_concurrent_winner() {
 let (dir, path) = temp_db_path("admin-auth.db");
 let store = Arc::new(AdminAuthStore::open(&path).expect("open"));
 let user = sample_user("alice", Role::Admin);
 store.create_user(&user).expect("create user");

 // N threads race the SAME step: exactly one compare-and-record wins,
 // which is what makes a concurrently replayed TOTP code fail.
 let threads = 8;
 let barrier = Arc::new(std::sync::Barrier::new(threads));
 let mut handles = Vec::new();
 for _ in 0..threads {
 let store = Arc::clone(&store);
 let user_id = user.id.clone();
 let barrier = Arc::clone(&barrier);
 handles.push(std::thread::spawn(move || {
 barrier.wait();
 store
 .record_totp_step_if_greater(&user_id, 7)
 .expect("compare-and-record")
 }));
 }
 let winners = handles
 .into_iter()
 .map(std::thread::JoinHandle::join)
 .map(|r| r.expect("worker thread must not panic"))
 .filter(|won| *won)
 .count();
 assert_eq!(winners, 1, "exactly one concurrent step record must win");
 let row = store.get_user_by_id(&user.id).expect("user").expect("row");
 assert_eq!(row.last_totp_step, Some(7));
 drop(store);
 drop(dir);
}

#[test]
fn recovery_code_single_use_under_concurrency() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = Arc::new(AdminAuthStore::open(&path).expect("open"));
        let user = sample_user("alice", Role::Admin);
        store.create_user(&user).expect("create user");

        let code = crate::virtual_keys::sha256_hex("recovery-plain-1");
        store
            .replace_recovery_codes(&user.id, &[code.clone(), crate::virtual_keys::sha256_hex("recovery-plain-2")])
            .expect("seed codes");
        let codes = store.list_recovery_codes(&user.id).expect("list codes");
        assert_eq!(codes.len(), 2);
        assert!(codes.iter().all(|c| !c.used));

        // N threads race the same hash; exactly one consume succeeds.
        let threads = 8;
        let barrier = Arc::new(std::sync::Barrier::new(threads));
        let mut handles = Vec::new();
        for _ in 0..threads {
            let store = Arc::clone(&store);
            let code = code.clone();
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                store.consume_recovery_code(&code).expect("consume")
            }));
        }
        let successes = handles
            .into_iter()
            .map(std::thread::JoinHandle::join)
            .map(|r| r.expect("worker thread must not panic"))
            .filter(|r| r.is_some())
            .count();
        assert_eq!(successes, 1, "a recovery code must be consumable exactly once");

        // The consumed code reports used and a second consume returns None.
        let codes = store.list_recovery_codes(&user.id).expect("list codes");
        let consumed = codes.iter().find(|c| c.code_hash == code).expect("row");
        assert!(consumed.used);
        assert_eq!(store.consume_recovery_code(&code).expect("re-consume"), None);
        assert_eq!(store.consume_recovery_code("no-such-hash").expect("unknown"), None);
        assert_eq!(store.delete_recovery_codes(&user.id).expect("delete codes"), 2);
        assert!(store.list_recovery_codes(&user.id).expect("list codes").is_empty());
        drop(store);
        drop(dir);
    }

    #[test]
    fn audit_insert_and_class_filter() {
        let (dir, path) = temp_db_path("admin-auth.db");
        let store = AdminAuthStore::open(&path).expect("open");
        for action in ["auth.failed", "auth.throttled", "sso.login.rejected", "user.role_changed"] {
            store
                .insert_audit_event(&NewAuditEvent {
                    actor: Some("alice".into()),
                    method: Some("POST".into()),
                    action: Some(action.to_string()),
                    detail: Some("test detail".into()),
                    source_ip: Some("127.0.0.1".into()),
                })
                .expect("insert audit");
        }
        let all = store.list_audit_events("", 10).expect("list all");
        assert_eq!(all.len(), 4);
        // Newest first.
        assert_eq!(all[0].action.as_deref(), Some("user.role_changed"));
        assert_eq!(all[0].actor.as_deref(), Some("alice"));
        assert!(all[0].id > all[3].id);

        let auth = store.list_audit_events("auth.", 10).expect("auth class");
        assert_eq!(auth.len(), 2);
        assert!(auth.iter().all(|e| e.action.as_deref().unwrap().starts_with("auth.")));

        let sso = store.list_audit_events("sso.", 10).expect("sso class");
        assert_eq!(sso.len(), 1);
        assert_eq!(sso[0].action.as_deref(), Some("sso.login.rejected"));

        // Limit applies within the class.
        assert_eq!(store.list_audit_events("", 2).expect("limited").len(), 2);
        // LIKE metacharacters in the prefix are escaped, not treated as wildcards.
        assert!(store.list_audit_events("%", 10).expect("escaped").is_empty());

        // Retention sweep by timestamp.
        store
            .delete_audit_events_before(&(Utc::now() + chrono::Duration::seconds(1)))
            .expect("sweep");
        assert!(store.list_audit_events("", 10).expect("empty").is_empty());
        drop(store);
        drop(dir);
    }

#[tokio::test]
async fn spawn_blocking_task_runs_store_work() {
let (dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");
let user = sample_user("alice", Role::Viewer);
store.create_user(&user).expect("create user");
let store = Arc::new(store);
let worker = Arc::clone(&store);
let count = spawn_store_task(move || worker.list_users().map(|users| users.len()))
.await
.expect("spawned task");
assert_eq!(count, 1);
drop(store);
drop(dir);
}

/// Master-key rotation seam: a TOTP seed envelope sealed under the
/// previous key version is re-encrypted under the new current version
/// and still verifies; a second pass rewrites nothing
/// (master-key-kms-rotation Req 2.4).
#[test]
fn re_encrypt_totp_seeds_rewrites_stale_envelope_and_is_idempotent() {
let _scoped = crate::secrets::test_support::scoped_data_dir();
crate::secrets::load_or_create_master_key().unwrap();
let (dir, path) = temp_db_path("admin-auth.db");
let store = AdminAuthStore::open(&path).expect("open");

let mut user = sample_user("alice", Role::Admin);
user.totp_enc = Some(
crate::secrets::encrypt_for_purpose(super::super::totp::TOTP_PURPOSE, "JBSWY3DPEHPK3PXP")
.unwrap(),
);
user.totp_enabled = true;
store.create_user(&user).expect("create user");

crate::secrets::append_new_version().unwrap();
let report = store.re_encrypt_totp_seeds().unwrap();
assert_eq!(report.re_encrypted, 1);
assert_eq!(report.failed, 0);

let (envelope, enabled) = store.get_totp(&user.id).unwrap().unwrap();
assert!(enabled);
let envelope = envelope.expect("envelope still present");
let current = crate::secrets::current_key_version().unwrap();
assert_eq!(
crate::secrets::decrypting_version_for(super::super::totp::TOTP_PURPOSE, &envelope),
Some(current)
);
let seed = super::super::totp::decrypt_seed(&store, &envelope).unwrap();
assert_eq!(
super::super::totp::base32_encode(&seed),
"JBSWY3DPEHPK3PXP"
);

let again = store.re_encrypt_totp_seeds().unwrap();
assert_eq!(again.re_encrypted, 0);
assert_eq!(again.failed, 0);
drop(store);
drop(dir);
}
}
