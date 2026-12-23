use std::path::Path;
use std::sync::Mutex;
use std::time::Duration;

use chrono::Utc;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config_history::diff::ConfigDiffEntry;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SnapshotSource {
    ApiSave,
    Reload,
    Startup,
    Restore,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SnapshotSummary {
    pub id: i64,
    pub created_at: i64,
    pub source: SnapshotSource,
    pub yaml_sha256: String,
    pub size_bytes: i64,
    pub summary: Vec<ConfigDiffEntry>,
    pub redacted_at_rest: bool,
    pub restored_from: Option<i64>,
    pub config_path: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub actor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub peer_ip: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureOutcome {
    Inserted { id: i64 },
    SkippedDuplicate,
}

#[derive(Debug, thiserror::Error)]
pub enum HistoryStoreError {
    #[error("Failed to open config history database: {0}")]
    Open(String),

    #[error("Database error: {0}")]
    Sql(#[from] rusqlite::Error),

    #[error("Failed to encrypt config snapshot: {0}")]
    Encrypt(String),

    #[error("Failed to decrypt config snapshot: {0}")]
    Decrypt(String),

    #[error("Corrupt config history row: {0}")]
    Corrupt(String),

    #[error(
        "Snapshot {id} was stored redacted at rest and cannot be restored: \
         secret values for these keys were masked at capture time: {keys}. \
         Restore an earlier snapshot or re-enter the credentials manually."
    )]
    RedactedAtRest { id: i64, keys: String },
}

const SECRET_PAYLOAD_KEYS: [&str; 10] = [
    "api_key_env",
    "api_key_encrypted",
    "api_secret_env",
    "api_secret_encrypted",
    "api_key",
    "secret",
    "authorization",
    "x-api-key",
    "api_token",
    "password",
];

const SECRET_NAME_SUBSTRINGS: [&str; 2] = ["authorization", "x-api-key"];

const VALUE_RULE_KEY_SUBSTRINGS: [&str; 6] = [
    "header",
    "authorization",
    "token",
    "key",
    "secret",
    "credential",
];

pub struct HistoryStore {
    conn: Mutex<Connection>,
}

impl HistoryStore {
    pub fn new(db_path: &Path) -> Result<Self, HistoryStoreError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| HistoryStoreError::Open(e.to_string()))?;
            }
        }

        let conn =
            Connection::open(db_path).map_err(|e| HistoryStoreError::Open(e.to_string()))?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init()?;
        Ok(store)
    }

    pub fn open_or_in_memory(path: &Path) -> std::sync::Arc<Self> {
        match Self::new(path) {
            Ok(store) => std::sync::Arc::new(store),
            Err(error) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %error,
                    "config history disabled: store open failed, continuing with an in-memory store"
                );
                std::sync::Arc::new(Self::new_in_memory())
            }
        }
    }

    pub fn new_in_memory() -> Self {
        let conn = Connection::open_in_memory().expect("in-memory config history store");
        let _ = conn.busy_timeout(Duration::from_secs(5));
        let _ = conn.pragma_update(None, "synchronous", "NORMAL");
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init().expect("in-memory config history schema");
        store
    }

 pub fn init(&self) -> Result<(), HistoryStoreError> {
 let mut conn = self.conn.lock().expect("config history mutex poisoned");
 let tx = conn.transaction()?;
 tx.execute_batch(
 "CREATE TABLE IF NOT EXISTS config_snapshots (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 created_at INTEGER NOT NULL,
 source TEXT NOT NULL CHECK(source IN ('api-save','reload','startup','restore')),
 payload_encrypted TEXT NOT NULL,
 yaml_sha256 TEXT NOT NULL,
 size_bytes INTEGER NOT NULL,
summary_json TEXT NOT NULL,
redacted_at_rest INTEGER NOT NULL DEFAULT 0,
restored_from INTEGER,
config_path TEXT NOT NULL DEFAULT '',
actor TEXT NOT NULL DEFAULT '',
peer_ip TEXT
);
 CREATE TABLE IF NOT EXISTS applied_state (
 id INTEGER PRIMARY KEY CHECK(id=1),
 yaml_sha256 TEXT,
 updated_at INTEGER
 );
 INSERT OR IGNORE INTO applied_state (id) VALUES(1);",
 )?;
 // Additive, idempotent migration for databases created before
 // config_path existed (remediation R3): probe PRAGMA table_info and
 // ALTER only when the column is missing, inside the same transaction.
 // Losing a concurrent-open "duplicate column name" race means the
 // column exists, which is exactly what this guarantees.
 {
 let mut stmt = tx.prepare("PRAGMA table_info(config_snapshots)")?;
 let columns = stmt
 .query_map([], |row| row.get::<_, String>(1))?
 .collect::<Result<Vec<String>, _>>()?;
if !columns.iter().any(|column| column == "config_path") {
tx.execute(
"ALTER TABLE config_snapshots ADD COLUMN config_path TEXT NOT NULL DEFAULT ''",
[],
)?;
}
if !columns.iter().any(|column| column == "actor") {
tx.execute(
"ALTER TABLE config_snapshots ADD COLUMN actor TEXT NOT NULL DEFAULT ''",
[],
)?;
}
if !columns.iter().any(|column| column == "peer_ip") {
tx.execute("ALTER TABLE config_snapshots ADD COLUMN peer_ip TEXT", [])?;
}
}
tx.commit()?;
Ok(())
}

pub fn capture(
    &self,
    pre_bytes: &[u8],
    source: SnapshotSource,
    summary: Vec<ConfigDiffEntry>,
    restored_from: Option<i64>,
    max: u32,
    config_path: &str,
) -> Result<CaptureOutcome, HistoryStoreError> {
    self.capture_by(
        pre_bytes,
        source,
        summary,
        restored_from,
        max,
        config_path,
        "",
        None,
    )
}

/// `capture` with the actor identity (finding F-34, Req 18.2): `actor`
/// is the admin username or `"system"`, `peer_ip` the best-effort client
/// address. Both are stored on the row and surfaced on the summary.
pub fn capture_by(
    &self,
    pre_bytes: &[u8],
    source: SnapshotSource,
    summary: Vec<ConfigDiffEntry>,
    restored_from: Option<i64>,
    max: u32,
    config_path: &str,
    actor: &str,
    peer_ip: Option<&str>,
) -> Result<CaptureOutcome, HistoryStoreError> {
        let hash = sha256_hex(pre_bytes);
        if max == 0 {
            return Ok(CaptureOutcome::SkippedDuplicate);
        }

        let mut conn = self.conn.lock().expect("config history mutex poisoned");
        let latest = match conn.query_row(
            "SELECT yaml_sha256 FROM config_snapshots ORDER BY id DESC LIMIT 1",
            [],
            |row| row.get::<_, String>(0),
        ) {
            Ok(latest) => Some(latest),
            Err(rusqlite::Error::QueryReturnedNoRows) => None,
            Err(e) => return Err(e.into()),
        };
        if latest.as_deref() == Some(hash.as_str()) {
            return Ok(CaptureOutcome::SkippedDuplicate);
        }

        let text = String::from_utf8_lossy(pre_bytes).into_owned();
        let (payload, redacted_at_rest) = match crate::secrets::encrypt_provider_secret(&text) {
            Ok(encrypted) => (encrypted, false),
            Err(_) => (redacted_payload(&text)?, true),
        };
        let summary_json = serde_json::to_string(&summary).map_err(|e| {
            HistoryStoreError::Corrupt(format!("snapshot summary serialization failed: {e}"))
        })?;
        let source_str = source_to_str(source)?;

let tx = conn.transaction()?;
tx.execute(
"INSERT INTO config_snapshots
(created_at, source, payload_encrypted, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path, actor, peer_ip)
VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)",
params![
Utc::now().timestamp(),
source_str,
payload,
hash,
pre_bytes.len() as i64,
summary_json,
i64::from(redacted_at_rest),
restored_from,
config_path,
actor,
peer_ip
],
)?;
        let id = tx.last_insert_rowid();
        let count: i64 =
            tx.query_row("SELECT COUNT(*) FROM config_snapshots", [], |row| row.get(0))?;
        if count > i64::from(max) {
            tx.execute(
                "DELETE FROM config_snapshots WHERE id NOT IN (
                    SELECT id FROM config_snapshots ORDER BY id DESC LIMIT ?1)",
                params![i64::from(max)],
            )?;
        }
        tx.commit()?;
        Ok(CaptureOutcome::Inserted { id })
    }

    pub fn list(
        &self,
        offset: i64,
        limit: i64,
    ) -> Result<(Vec<SnapshotSummary>, i64), HistoryStoreError> {
        let conn = self.conn.lock().expect("config history mutex poisoned");
        let total: i64 =
            conn.query_row("SELECT COUNT(*) FROM config_snapshots", [], |row| row.get(0))?;
let mut stmt = conn.prepare(
"SELECT id, created_at, source, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path, actor, peer_ip
FROM config_snapshots
ORDER BY id DESC
LIMIT ?1 OFFSET ?2",
)?;
let rows = stmt.query_map(params![limit, offset], |row| {
Ok((
row.get::<_, i64>(0)?,
row.get::<_, i64>(1)?,
row.get::<_, String>(2)?,
row.get::<_, String>(3)?,
row.get::<_, i64>(4)?,
row.get::<_, String>(5)?,
row.get::<_, i64>(6)?,
row.get::<_, Option<i64>>(7)?,
row.get::<_, String>(8)?,
row.get::<_, String>(9)?,
row.get::<_, Option<String>>(10)?,
))
})?;
let mut summaries = Vec::new();
for row in rows {
let (id, created_at, source_str, yaml_sha256, size_bytes, summary_json, redacted, restored_from, config_path, actor, peer_ip) =
row?;
let source = source_from_str(&source_str)
.map_err(|e| HistoryStoreError::Corrupt(format!("snapshot {id}: {e}")))?;
let summary = serde_json::from_str::<Vec<ConfigDiffEntry>>(&summary_json)
.map_err(|e| HistoryStoreError::Corrupt(format!("snapshot {id}: {e}")))?;
summaries.push(SnapshotSummary {
id,
created_at,
source,
yaml_sha256,
size_bytes,
summary,
redacted_at_rest: redacted != 0,
restored_from,
config_path,
actor,
peer_ip,
});
}
 Ok((summaries, total))
 }

    /// Fetch one snapshot's row metadata (config-change-safety-net,
    /// Task 5): used by the history admin read endpoints so a snapshot
    /// detail response can pair its (redacted) payload with the same
    /// metadata `list` returns. `None` when the id does not exist.
 pub fn get_snapshot_meta(&self, id: i64) -> Result<Option<SnapshotSummary>, HistoryStoreError> {
 let conn = self.conn.lock().expect("config history mutex poisoned");
let row = conn.query_row(
"SELECT id, created_at, source, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path, actor, peer_ip
FROM config_snapshots WHERE id = ?1",
params![id],
|row| {
Ok((
row.get::<_, i64>(0)?,
row.get::<_, i64>(1)?,
row.get::<_, String>(2)?,
row.get::<_, String>(3)?,
row.get::<_, i64>(4)?,
row.get::<_, String>(5)?,
row.get::<_, i64>(6)?,
row.get::<_, Option<i64>>(7)?,
row.get::<_, String>(8)?,
row.get::<_, String>(9)?,
row.get::<_, Option<String>>(10)?,
))
},
);
let (id, created_at, source_str, yaml_sha256, size_bytes, summary_json, redacted, restored_from, config_path, actor, peer_ip) =
match row {
Ok(row) => row,
Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
Err(e) => return Err(e.into()),
};
let source = source_from_str(&source_str)
.map_err(|e| HistoryStoreError::Corrupt(format!("snapshot {id}: {e}")))?;
let summary = serde_json::from_str::<Vec<ConfigDiffEntry>>(&summary_json)
.map_err(|e| HistoryStoreError::Corrupt(format!("snapshot {id}: {e}")))?;
Ok(Some(SnapshotSummary {
id,
created_at,
source,
yaml_sha256,
size_bytes,
summary,
redacted_at_rest: redacted != 0,
restored_from,
config_path,
actor,
peer_ip,
}))
 }

pub fn fetch_decrypted(&self, id: i64) -> Result<Option<Vec<u8>>, HistoryStoreError> {
 let conn = self.conn.lock().expect("config history mutex poisoned");
 let row = conn.query_row(
 "SELECT payload_encrypted, redacted_at_rest FROM config_snapshots WHERE id = ?1",
 params![id],
 |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
 );
 let (payload, redacted) = match row {
 Ok(row) => row,
 Err(rusqlite::Error::QueryReturnedNoRows) => return Ok(None),
 Err(e) => return Err(e.into()),
 };
 if redacted != 0 {
 return Err(HistoryStoreError::RedactedAtRest {
 id,
 keys: redacted_key_paths(&payload).join(", "),
 });
 }
 match crate::secrets::decrypt_provider_secret(&payload) {
 Ok(text) => Ok(Some(text.into_bytes())),
 Err(e) => Err(HistoryStoreError::Corrupt(format!("snapshot {id}: {e}"))),
 }
}

/// Raw `payload_encrypted` envelope of one snapshot, WITHOUT decrypting
/// it — the master-key version-reference enumeration
/// (`secrets::rotation::collect_store_version_references`) only needs
/// the envelope's version prefix. `Ok(None)` when the row does not
/// exist or is redacted at rest (those rows carry no ciphertext). Never
/// logs payload material or ciphertext.
pub fn fetch_payload_ciphertext(&self, id: i64) -> Result<Option<String>, HistoryStoreError> {
 let conn = self.conn.lock().expect("config history mutex poisoned");
 let row = conn.query_row(
 "SELECT payload_encrypted, redacted_at_rest FROM config_snapshots WHERE id = ?1",
 params![id],
 |row| Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?)),
 );
 match row {
 Ok((payload, redacted)) if redacted == 0 => Ok(Some(payload)),
 Ok(_) => Ok(None),
 Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
 Err(e) => Err(e.into()),
 }
}

    pub fn record_applied_hash(&self, yaml_sha256: &str) -> Result<(), HistoryStoreError> {
        let conn = self.conn.lock().expect("config history mutex poisoned");
        conn.execute(
            "UPDATE applied_state SET yaml_sha256 = ?1, updated_at = ?2 WHERE id = 1",
            params![yaml_sha256, Utc::now().timestamp()],
        )?;
        Ok(())
    }

    pub fn latest_applied_hash(&self) -> Result<Option<String>, HistoryStoreError> {
        let conn = self.conn.lock().expect("config history mutex poisoned");
        let hash = conn.query_row(
            "SELECT yaml_sha256 FROM applied_state WHERE id = 1",
            [],
            |row| row.get::<_, Option<String>>(0),
        );
        match hash {
            Ok(hash) => Ok(hash),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Prune stored snapshots down to `max` (config-change-safety-net,
    /// Task 4): called when a hot-reload shrinks `max_snapshots` so the
    /// on-disk store immediately honors the new retention limit instead
    /// of waiting for the next capture to evict old rows. `max == 0`
    /// keeps every row — disabling history stops new captures but never
    /// destroys already-snapshotted rollback points. Best-effort
    /// callers log failures; errors never fail the reload.
pub fn prune_to(&self, max: u32) -> Result<(), HistoryStoreError> {
if max == 0 {
return Ok(());
}
let conn = self.conn.lock().expect("config history mutex poisoned");
conn.execute(
"DELETE FROM config_snapshots WHERE id NOT IN (
SELECT id FROM config_snapshots ORDER BY id DESC LIMIT ?1)",
params![i64::from(max)],
)?;
Ok(())
}

/// Master-key rotation seam (master-key-kms-rotation, design Component
/// 3): re-encrypt every non-redacted snapshot payload under the CURRENT
/// master-key version, skipping rows already on it (idempotent re-runs).
/// All updates land in ONE transaction. Redacted-at-rest rows carry no
/// ciphertext and are ignored. A payload no retained version decrypts
/// is COUNTED as failed and left untouched, never an error (Req 2.4);
/// its still-referenced version is reported for prune protection. Never
/// logs payload material or ciphertext.
pub fn re_encrypt_snapshots(
&self,
) -> Result<crate::secrets::StoreReEncryptReport, HistoryStoreError> {
let current = crate::secrets::current_key_version()
.map_err(|error| HistoryStoreError::Decrypt(error.to_string()))?;
let mut report = crate::secrets::StoreReEncryptReport::default();

let mut conn = self.conn.lock().expect("config history mutex poisoned");
let tx = conn.transaction()?;
let rows: Vec<(i64, String)> = {
let mut stmt = tx.prepare(
"SELECT id, payload_encrypted FROM config_snapshots WHERE redacted_at_rest = 0",
)?;
let rows = stmt.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?)))?;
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
"UPDATE config_snapshots SET payload_encrypted = ?1 WHERE id = ?2",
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
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().iter().map(|b| format!("{:02x}", b)).collect()
}

fn source_to_str(source: SnapshotSource) -> Result<String, HistoryStoreError> {
    serde_json::to_value(&source)
        .ok()
        .and_then(|value| value.as_str().map(str::to_string))
        .ok_or_else(|| HistoryStoreError::Corrupt("snapshot source serialization failed".into()))
}

fn source_from_str(s: &str) -> Result<SnapshotSource, HistoryStoreError> {
    serde_json::from_value(serde_json::Value::String(s.to_string()))
        .map_err(|e| HistoryStoreError::Corrupt(format!("invalid snapshot source '{s}': {e}")))
}

fn redacted_payload(text: &str) -> Result<String, HistoryStoreError> {
    if let Ok(config) = serde_yaml::from_str::<crate::config::Config>(text) {
        let redacted = crate::admin::redact_config_for_response(&config);
        if let Ok(yaml) = serde_yaml::to_string(&redacted) {
            return Ok(yaml);
        }
    }
    match serde_yaml::from_str::<serde_yaml::Value>(text) {
        Ok(mut value) => {
            redact_secret_keys(&mut value);
            serde_yaml::to_string(&value).map_err(|e| {
                HistoryStoreError::Encrypt(format!("redacted snapshot serialization failed: {e}"))
            })
        }
        Err(e) => Err(HistoryStoreError::Encrypt(format!(
            "snapshot cannot be encrypted or safely redacted: {e}"
        ))),
    }
}

fn redacted_key_paths(payload: &str) -> Vec<String> {
    let Ok(mut value) = serde_yaml::from_str::<serde_yaml::Value>(payload) else {
        return vec!["[unparseable redacted payload]".to_string()];
    };
    let mut paths = Vec::new();
    collect_redacted_paths(&mut value, "", &mut paths);
    paths
}

fn collect_redacted_paths(value: &mut serde_yaml::Value, path: &str, out: &mut Vec<String>) {
    match value {
        serde_yaml::Value::Mapping(map) => {
            for (key, val) in map.iter_mut() {
                let child_path = match key.as_str() {
                    Some(k) if path.is_empty() => k.to_string(),
                    Some(k) => format!("{path}.{k}"),
                    None => continue,
                };
                if let Some(s) = val.as_str() {
                    let lower = s.to_ascii_lowercase();
                    if s == "[configured]" || lower == "[redacted]" {
                        out.push(child_path);
                        continue;
                    }
                }
                collect_redacted_paths(val, &child_path, out);
            }
        }
        serde_yaml::Value::Sequence(seq) => {
            for (i, val) in seq.iter_mut().enumerate() {
                collect_redacted_paths(val, &format!("{path}[{i}]"), out);
            }
        }
        _ => {}
    }
}

pub(crate) fn redact_secret_keys(value: &mut serde_yaml::Value) {
    match value {
        serde_yaml::Value::Mapping(map) => {
            for (key, val) in map.iter_mut() {
                if let Some(k) = key.as_str() {
                    let lower = k.to_ascii_lowercase();
                    if should_redact_by_key_name(&lower) {
                        if val.as_str().is_some_and(|s| !s.is_empty()) {
                            *val = serde_yaml::Value::String("[redacted]".to_string());
                            continue;
                        }
                    }
                    if let Some(s) = val.as_str() {
                        if should_redact_by_value_rule(&lower, s) {
                            *val = serde_yaml::Value::String("[redacted]".to_string());
                            continue;
                        }
                    }
                }
                redact_secret_keys(val);
            }
        }
        serde_yaml::Value::Sequence(seq) => {
            for val in seq.iter_mut() {
                redact_secret_keys(val);
            }
        }
        _ => {}
    }
}

fn should_redact_by_key_name(lower_key: &str) -> bool {
    SECRET_PAYLOAD_KEYS.contains(&lower_key)
        || SECRET_NAME_SUBSTRINGS.iter().any(|s| lower_key.contains(s))
}

fn should_redact_by_value_rule(lower_key: &str, value: &str) -> bool {
    let lower_value = value.to_ascii_lowercase();
    let value_bears_credential = lower_value.contains("bearer ")
        || lower_value.contains("authorization")
        || lower_value.contains("x-api-key")
        || value.starts_with("sk-")
        || value.contains("${")
        || crate::secrets::looks_like_plaintext_secret(value);
    if !value_bears_credential {
        return false;
    }
    VALUE_RULE_KEY_SUBSTRINGS.iter().any(|s| lower_key.contains(s))
        || lower_value.contains("bearer ")
}


#[cfg(test)]
mod tests {
use super::*;
use crate::config_history::diff::{ChangeKind, RedactedValue};
use serde_json::json;
use tempfile::NamedTempFile;

fn temp_store() -> (HistoryStore, NamedTempFile) {
let temp = NamedTempFile::new().unwrap();
let store = HistoryStore::new(temp.path()).unwrap();
(store, temp)
}

/// Master-key rotation seam: a snapshot payload sealed under the
/// previous key version is re-encrypted under the new current version
/// and stays restorable; a second pass rewrites nothing
/// (master-key-kms-rotation Req 2.4).
#[test]
fn re_encrypt_snapshots_rewrites_stale_payload_and_is_idempotent() {
let _scoped = crate::secrets::test_support::scoped_data_dir();
crate::secrets::load_or_create_master_key().unwrap();
let (store, _tmp) = temp_store();

let bytes = b"server:\n port: 8080\n";
let id = inserted_id(
store
.capture(bytes, SnapshotSource::Reload, vec![], None, 10, "")
.unwrap(),
);
crate::secrets::append_new_version().unwrap();

let report = store.re_encrypt_snapshots().unwrap();
assert_eq!(report.re_encrypted, 1);
assert_eq!(report.failed, 0);

let payload: String = store
.conn
.lock()
.unwrap()
.query_row(
"SELECT payload_encrypted FROM config_snapshots WHERE id = ?1",
params![id],
|row| row.get(0),
)
.unwrap();
let current = crate::secrets::current_key_version().unwrap();
assert_eq!(
crate::secrets::decrypting_version_for("provider_secret", &payload),
Some(current)
);
let restored = store.fetch_decrypted(id).unwrap().expect("still restorable");
assert_eq!(restored, bytes);

let again = store.re_encrypt_snapshots().unwrap();
assert_eq!(again.re_encrypted, 0);
assert_eq!(again.failed, 0);
}

fn inserted_id(out: CaptureOutcome) -> i64 {
        match out {
            CaptureOutcome::Inserted { id } => id,
            CaptureOutcome::SkippedDuplicate => panic!("expected insert, got duplicate skip"),
        }
    }

    fn sample_entry() -> ConfigDiffEntry {
        ConfigDiffEntry {
            path: "server.port".to_string(),
            change: ChangeKind::Changed,
            old: RedactedValue::Value(json!(8080)),
            new: RedactedValue::Value(json!(9090)),
        }
    }

    #[test]
    fn insert_list_newest_first_with_metadata() {
        let (store, _tmp) = temp_store();
        for i in 0..3 {
            let bytes = format!("server:\n  port: {i}\n").into_bytes();
            let out = store
                .capture(&bytes, SnapshotSource::Reload, vec![], None, 10, "")
                .unwrap();
            assert!(matches!(out, CaptureOutcome::Inserted { .. }));
        }
        let restore_bytes = b"server:\n  port: 999\n";
        store
            .capture(restore_bytes, SnapshotSource::Restore, vec![sample_entry()], Some(7), 10, "")
            .unwrap();

        let (rows, total) = store.list(0, 100).unwrap();
        assert_eq!(total, 4);
        assert_eq!(rows.len(), 4);
        assert!(rows[0].id > rows[1].id);
        assert!(rows[1].id > rows[2].id);
        assert!(rows[2].id > rows[3].id);
        assert_eq!(rows[0].source, SnapshotSource::Restore);
        assert_eq!(rows[0].restored_from, Some(7));
        assert_eq!(rows[0].summary, vec![sample_entry()]);
        assert_eq!(rows[0].size_bytes, restore_bytes.len() as i64);
        assert!(!rows[0].redacted_at_rest);
        assert_eq!(rows[3].source, SnapshotSource::Reload);
        assert_eq!(rows[3].summary, Vec::new());

        let (page, page_total) = store.list(1, 2).unwrap();
        assert_eq!(page_total, 4);
        assert_eq!(page.len(), 2);
        assert_eq!(page[0].id, rows[1].id);
        assert_eq!(page[1].id, rows[2].id);
    }

    #[test]
    fn prune_at_limit() {
        let (store, _tmp) = temp_store();
        let mut ids = Vec::new();
        for i in 0..5 {
            let bytes = format!("server:\n  port: {i}\n").into_bytes();
            ids.push(inserted_id(
                store
                    .capture(&bytes, SnapshotSource::ApiSave, vec![], None, 3, "")
                    .unwrap(),
            ));
        }
        let (rows, total) = store.list(0, 100).unwrap();
        assert_eq!(total, 3);
        assert_eq!(rows.len(), 3);
        assert_eq!(store.fetch_decrypted(ids[0]).unwrap(), None);
        assert_eq!(store.fetch_decrypted(ids[1]).unwrap(), None);
        assert!(store.fetch_decrypted(ids[4]).unwrap().is_some());
    }

    #[test]
    fn max_zero_is_disabled_noop() {
        let (store, _tmp) = temp_store();
        let bytes = b"server:\n  port: 1\n";
        let out = store
            .capture(bytes, SnapshotSource::Startup, vec![], None, 0, "")
            .unwrap();
        assert_eq!(out, CaptureOutcome::SkippedDuplicate);
        let (rows, total) = store.list(0, 10).unwrap();
        assert_eq!(total, 0);
        assert!(rows.is_empty());
    }

 #[test]
 fn config_path_round_trips() {
 let (store, tmp) = temp_store();
 let bytes = b"server:\n port: 1\n";
 let config_path = "C:/tmp/x/config.yaml";
 let id = inserted_id(
 store
 .capture(bytes, SnapshotSource::ApiSave, vec![], None, 10, config_path)
 .unwrap(),
 );
 assert_eq!(
 store.get_snapshot_meta(id).unwrap().unwrap().config_path,
 config_path
 );
 let (rows, _) = store.list(0, 10).unwrap();
 assert_eq!(rows[0].config_path, config_path);
 drop(store);
 let reopened = HistoryStore::new(tmp.path()).unwrap();
 assert_eq!(
 reopened.get_snapshot_meta(id).unwrap().unwrap().config_path,
 config_path
 );
 }

 #[test]
 fn upgrades_pre_config_path_schema_additively() {
 // Simulate a database created before the config_path column: the old
 // CREATE TABLE shape, then HistoryStore::new must add the column
 // (NOT NULL DEFAULT '') and capture against it.
 let dir = tempfile::tempdir().unwrap();
 let db_path = dir.path().join("history.db");
 {
 let conn = Connection::open(&db_path).unwrap();
 conn.execute_batch(
 "CREATE TABLE config_snapshots (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 created_at INTEGER NOT NULL,
 source TEXT NOT NULL CHECK(source IN ('api-save','reload','startup','restore')),
 payload_encrypted TEXT NOT NULL,
 yaml_sha256 TEXT NOT NULL,
 size_bytes INTEGER NOT NULL,
 summary_json TEXT NOT NULL,
 redacted_at_rest INTEGER NOT NULL DEFAULT 0,
 restored_from INTEGER
 );
 CREATE TABLE applied_state (
 id INTEGER PRIMARY KEY CHECK(id=1),
 yaml_sha256 TEXT,
 updated_at INTEGER
 );
 INSERT INTO applied_state (id) VALUES (1);",
 )
 .unwrap();
 conn.execute(
 "INSERT INTO config_snapshots
 (created_at, source, payload_encrypted, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from)
 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
 params![
 1700000000i64,
 "api-save",
 "legacy-payload",
 "legacy-hash",
 42i64,
 "[]",
 0i64,
 Option::<i64>::None,
 ],
 )
 .unwrap();
 }
let store = HistoryStore::new(&db_path).unwrap();
let (rows, total) = store.list(0, 10).unwrap();
assert_eq!(total, 1);
assert_eq!(rows[0].config_path, "", "legacy row defaults to empty path");
assert_eq!(rows[0].actor, "", "legacy row defaults to no actor");
assert_eq!(rows[0].peer_ip, None, "legacy row defaults to no peer ip");
let id = inserted_id(
store
.capture(b"server:\n port: 2\n", SnapshotSource::ApiSave, vec![], None, 10, "C:/up/config.yaml")
.unwrap(),
);
assert_eq!(
store.get_snapshot_meta(id).unwrap().unwrap().config_path,
"C:/up/config.yaml"
);
}

 #[test]
 fn reopen_is_idempotent_and_data_survives() {
        let (store, tmp) = temp_store();
        let bytes = b"server:\n  port: 1\n";
        let id = inserted_id(
            store
                .capture(bytes, SnapshotSource::Startup, vec![], None, 10, "")
                .unwrap(),
        );
        drop(store);
        let reopened = HistoryStore::new(tmp.path()).unwrap();
        let (rows, total) = reopened.list(0, 10).unwrap();
        assert_eq!(total, 1);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, id);
        assert_eq!(reopened.fetch_decrypted(id).unwrap(), Some(bytes.to_vec()));
    }

#[test]
fn snapshot_summary_records_actor_and_peer_ip() {
let (store, _tmp) = temp_store();
let id = inserted_id(
store
.capture_by(
b"server:\n port: 1\n",
SnapshotSource::ApiSave,
vec![sample_entry()],
None,
10,
"config.yaml",
"admin",
Some("127.0.0.1"),
)
.unwrap(),
);
let meta = store.get_snapshot_meta(id).unwrap().unwrap();
assert_eq!(meta.actor, "admin");
assert_eq!(meta.peer_ip.as_deref(), Some("127.0.0.1"));

let (rows, _) = store.list(0, 10).unwrap();
assert_eq!(rows[0].actor, "admin");
assert_eq!(rows[0].peer_ip.as_deref(), Some("127.0.0.1"));

let json = serde_json::to_value(&rows[0]).unwrap();
assert_eq!(json["actor"], "admin");
assert_eq!(json["peer_ip"], "127.0.0.1");
}

#[test]
fn snapshot_summary_omits_unknown_actor_fields() {
let (store, _tmp) = temp_store();
let id = inserted_id(
store
.capture(b"server:\n port: 1\n", SnapshotSource::Startup, vec![], None, 10, "")
.unwrap(),
);
let meta = store.get_snapshot_meta(id).unwrap().unwrap();
assert_eq!(meta.actor, "");
assert_eq!(meta.peer_ip, None);
let json = serde_json::to_value(&meta).unwrap();
assert!(
json.get("actor").is_none() && json.get("peer_ip").is_none(),
"unknown identity must be omitted, not null: {json}"
);
}

#[test]
fn identical_content_is_skipped_as_duplicate() {
        let (store, _tmp) = temp_store();
        let bytes = b"server:\n  port: 1\n";
        inserted_id(
            store
                .capture(bytes, SnapshotSource::ApiSave, vec![], None, 10, "")
                .unwrap(),
        );
        let out = store
            .capture(bytes, SnapshotSource::Reload, vec![], None, 10, "")
            .unwrap();
        assert_eq!(out, CaptureOutcome::SkippedDuplicate);
        let (_, total) = store.list(0, 10).unwrap();
        assert_eq!(total, 1);
    }

    #[test]
    fn applied_hash_round_trip() {
        let (store, _tmp) = temp_store();
        assert_eq!(store.latest_applied_hash().unwrap(), None);
        store.record_applied_hash("abc123").unwrap();
        assert_eq!(
            store.latest_applied_hash().unwrap(),
            Some("abc123".to_string())
        );
        store.record_applied_hash("def456").unwrap();
        assert_eq!(
            store.latest_applied_hash().unwrap(),
            Some("def456".to_string())
        );
    }

    #[test]
    fn encrypted_payload_round_trip() {
        let (store, _tmp) = temp_store();
        let bytes = b"server:\n  host: 127.0.0.1\n  port: 8080\nproviders: []\nmodel_groups: []\n";
        let id = inserted_id(
            store
                .capture(bytes, SnapshotSource::ApiSave, vec![], None, 10, "")
                .unwrap(),
        );
        assert_eq!(store.fetch_decrypted(id).unwrap(), Some(bytes.to_vec()));
        assert_eq!(store.fetch_decrypted(id + 999).unwrap(), None);
    }

    #[test]
    fn at_rest_payload_never_contains_plaintext_secret() {
        let (store, _tmp) = temp_store();
        let marker = "sk-plaintext-atrest-marker-1234567890";
        let yaml = format!(
            "server:\n  host: 127.0.0.1\n  port: 8080\nproviders:\n  - name: p\n    type: openai\n    api_key_env: {marker}\nmodel_groups: []\n"
        );
        let id = inserted_id(
            store
                .capture(yaml.as_bytes(), SnapshotSource::ApiSave, vec![], None, 10, "")
                .unwrap(),
        );
        let conn = store.conn.lock().unwrap();
        let (payload, redacted): (String, i64) = conn
            .query_row(
                "SELECT payload_encrypted, redacted_at_rest FROM config_snapshots WHERE id = ?1",
                params![id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        drop(conn);
        assert_eq!(redacted, 0);
        assert!(!payload.contains(marker));
        assert_eq!(store.fetch_decrypted(id).unwrap(), Some(yaml.into_bytes()));
    }

#[test]
fn redacted_at_rest_snapshot_refuses_fetch_and_names_affected_keys() {
    let (store, _tmp) = temp_store();
    let yaml = "not_a_config:\n api_key_env: sk-redacted-at-rest-marker-1234567890\n other: keep-me\n";
    let redacted = redacted_payload(yaml).unwrap();
    assert!(redacted.contains("[redacted]"));
    let conn = store.conn.lock().unwrap();
    conn.execute(
        "INSERT INTO config_snapshots
 (created_at, source, payload_encrypted, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path)
 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, NULL, '')",
        params![
            Utc::now().timestamp(),
            "api-save",
            redacted,
            sha256_hex(yaml.as_bytes()),
            yaml.len() as i64,
            "[]",
        ],
    )
    .unwrap();
    let id = conn.last_insert_rowid();
    drop(conn);

    match store.fetch_decrypted(id) {
        Err(HistoryStoreError::RedactedAtRest { id: error_id, keys }) => {
            assert_eq!(error_id, id);
            assert!(
                keys.contains("not_a_config.api_key_env"),
                "error must name the affected key, got: {keys}"
            );
            assert!(
                !keys.contains("other"),
                "non-secret keys are not affected, got: {keys}"
            );
        }
        other => panic!("expected RedactedAtRest, got {:?}", other.err()),
    }
    assert_eq!(
        store.get_snapshot_meta(id).unwrap().unwrap().redacted_at_rest,
        true,
        "the snapshot stays listed and inspectable; only the payload read is refused"
    );
}

#[test]
fn redacted_at_rest_refusal_precedes_config_file_write() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.yaml");
    let disk_before = b"server:\n port: 8080\n";
    std::fs::write(&config_path, disk_before).unwrap();

    let store = HistoryStore::new(&dir.path().join("history.db")).unwrap();
    let yaml = "server:\n  port: 9999\nproviders:\n  - name: p\n    type: openai\n    api_key_env: sk-gated-marker-1234567890\n";
    let redacted = redacted_payload(yaml).unwrap();
    let conn = store.conn.lock().unwrap();
    conn.execute(
        "INSERT INTO config_snapshots
 (created_at, source, payload_encrypted, yaml_sha256, size_bytes, summary_json, redacted_at_rest, restored_from, config_path)
 VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, NULL, ?7)",
        params![
            Utc::now().timestamp(),
            "api-save",
            redacted,
            sha256_hex(yaml.as_bytes()),
            yaml.len() as i64,
            "[]",
            config_path.display().to_string(),
        ],
    )
    .unwrap();
    let id = conn.last_insert_rowid();
    drop(conn);

    let fetched = store.fetch_decrypted(id);
    assert!(
        matches!(fetched, Err(HistoryStoreError::RedactedAtRest { .. })),
        "the restore read must be refused before any write is attempted"
    );
    assert_eq!(
        std::fs::read(&config_path).unwrap(),
        disk_before.to_vec(),
        "config.yaml must be byte-identical after the refused restore"
    );
    let contents = std::fs::read_to_string(&config_path).unwrap();
    assert!(
        !contents.contains("[redacted]") && !contents.contains("[REDACTED]"),
        "no redaction sentinel may reach config.yaml"
    );
}

#[test]
fn redacted_key_paths_covers_config_form_and_value_walk_markers() {
    let config_form = "providers:\n  - name: p\n    api_key_env: null\n    api_key_status: encrypted\n    custom_headers:\n      Authorization: '[configured]'\nwebhooks:\n  endpoints:\n    - url: https://x.test/h\n      secret: '[configured]'\n";
    let paths = redacted_key_paths(config_form);
    assert_eq!(
        paths,
        vec![
            "providers[0].custom_headers.Authorization".to_string(),
            "webhooks.endpoints[0].secret".to_string(),
        ]
    );

    let value_walk = "smart_routing:\n api_key: '[redacted]'\nplain: untouched\n";
    assert_eq!(
        redacted_key_paths(value_walk),
        vec!["smart_routing.api_key".to_string()]
    );

    assert_eq!(
        redacted_key_paths("a: [unclosed"),
        vec!["[unparseable redacted payload]".to_string()]
    );
}

#[test]
fn redaction_fallback_masks_plaintext_key_via_config_form() {
        let marker = "sk-plaintext-fallback-marker-1234567890";
        let yaml = format!(
            "server:\n  host: 127.0.0.1\n  port: 8080\nproviders:\n  - name: p\n    type: openai\n    api_key_env: {marker}\nmodel_groups: []\n"
        );
        let redacted = redacted_payload(&yaml).unwrap();
        assert!(!redacted.contains(marker));
        assert!(redacted.contains("api_key_status"));
    }

    #[test]
    fn redaction_fallback_walk_masks_secret_keyed_strings() {
        let yaml =
            "not_a_config:\n  api_key_env: sk-walk-marker-1234567890abc\n  other: keep-me\n";
        let redacted = redacted_payload(yaml).unwrap();
        assert!(!redacted.contains("sk-walk-marker-1234567890abc"));
        assert!(redacted.contains("keep-me"));
        assert!(redacted.contains("[redacted]"));
    }

    #[test]
    fn redaction_fallback_errors_on_unparseable_secret_bearing_text() {
        assert!(redacted_payload("a: [unclosed").is_err());
    }

    #[test]
    fn redact_secret_keys_hardened_shapes() {
        let yaml = r#"
unparseable_root:
  Authorization: "Bearer sk-abc123"
  custom_headers:
    X-Custom: "bearer sk-xyz789"
  smart_routing:
    jev:
      api_key: "jev-secret-1"
  web_search:
    api_key_env: "sk-websearch-literal"
  opentelemetry:
    headers:
      trace: "any-value-here"
  endpoints:
    - secret: "whsec_123"
"#;
        let mut value: serde_yaml::Value = serde_yaml::from_str(yaml).unwrap();
        redact_secret_keys(&mut value);
        let redacted = serde_yaml::to_string(&value).unwrap();
        let literals = [
            "Bearer sk-abc123",
            "bearer sk-xyz789",
            "jev-secret-1",
            "sk-websearch-literal",
            "whsec_123",
        ];
        for lit in literals {
            assert!(!redacted.contains(lit), "leaked: {lit}");
        }
        assert!(redacted.contains("any-value-here"));
        assert!(redacted.contains("[redacted]"));
        assert_eq!(redacted.matches("[redacted]").count(), 5);
    }

    #[test]
    fn snapshot_source_serializes_as_kebab() {
        assert_eq!(
            serde_yaml::to_string(&SnapshotSource::ApiSave).unwrap().trim(),
            "api-save"
        );
        assert_eq!(
            serde_yaml::to_string(&SnapshotSource::Reload).unwrap().trim(),
            "reload"
        );
        assert_eq!(
            serde_yaml::to_string(&SnapshotSource::Startup).unwrap().trim(),
            "startup"
        );
        assert_eq!(
            serde_yaml::to_string(&SnapshotSource::Restore).unwrap().trim(),
            "restore"
        );
        assert_eq!(
            serde_json::to_string(&SnapshotSource::ApiSave).unwrap(),
            "\"api-save\""
        );
        assert_eq!(
            serde_yaml::from_str::<SnapshotSource>("startup").unwrap(),
            SnapshotSource::Startup
        );
        assert!(source_from_str("bogus").is_err());
    }

    #[test]
    fn corrupt_payload_row_surfaces_corrupt_error() {
        let (store, _tmp) = temp_store();
        let bytes = b"server:\n  port: 1\n";
        let id = inserted_id(
            store
                .capture(bytes, SnapshotSource::ApiSave, vec![], None, 10, "")
                .unwrap(),
        );
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "UPDATE config_snapshots SET payload_encrypted = 'garbage' WHERE id = ?1",
                params![id],
            )
            .unwrap();
        }
        match store.fetch_decrypted(id) {
            Err(HistoryStoreError::Corrupt(_)) => {}
            other => panic!("expected Corrupt, got {:?}", other.err()),
        }
    }

    #[test]
    fn corrupt_summary_row_surfaces_corrupt_error() {
        let (store, _tmp) = temp_store();
        let bytes = b"server:\n  port: 1\n";
        let id = inserted_id(
            store
                .capture(bytes, SnapshotSource::ApiSave, vec![], None, 10, "")
                .unwrap(),
        );
        {
            let conn = store.conn.lock().unwrap();
            conn.execute(
                "UPDATE config_snapshots SET summary_json = 'garbage' WHERE id = ?1",
                params![id],
            )
            .unwrap();
        }
match store.list(0, 10) {
    Err(HistoryStoreError::Corrupt(_)) => {}
    other => panic!("expected Corrupt, got {:?}", other.err()),
}
}

#[test]
fn open_or_in_memory_falls_back_when_path_unopenable() {
    let file = NamedTempFile::new().unwrap();
    let bad_path = file.path().join("config_history.db");
    let store = HistoryStore::open_or_in_memory(&bad_path);
    let bytes = b"server:\n port: 1\n";
    let out = store
        .capture(bytes, SnapshotSource::Startup, vec![], None, 10, "")
        .unwrap();
    assert!(matches!(out, CaptureOutcome::Inserted { .. }));
    let (rows, total) = store.list(0, 10).unwrap();
    assert_eq!(total, 1);
    assert_eq!(rows.len(), 1);
    assert_eq!(store.fetch_decrypted(inserted_id(out)).unwrap(), Some(bytes.to_vec()));
}
}
