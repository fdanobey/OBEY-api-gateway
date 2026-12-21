//! SQLite-backed persistence for cross-session memories.
//!
//! SQLite is the source of truth. The external-content FTS5 table mirrors the
//! memory content through triggers, while vector indexing state is persisted so
//! a later Qdrant integration can retry failed work without losing entries.
//! Timestamps are stored as UTC epoch seconds (`INTEGER`), matching `KeyStore`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use chrono::{DateTime, Utc};
use rusqlite::types::Value as SqlValue;
use rusqlite::{params, Connection, OptionalExtension, Row, Transaction, TransactionBehavior};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use super::metrics::{MemoryMetrics, NamespaceType};
use super::namespace::validate_namespace as is_valid_namespace;
use super::scoring::{lexical_score, rank_score, relative_bm25, term_coverage};
use super::validation::{MAX_MEMORY_CHARS, MIN_MEMORY_CHARS};
use super::{MemoryEntry, MemoryError, MemoryType, ScoredMemory};

const SCHEMA_VERSION: i64 = 5;
/// Rows hashed per statement batch when backfilling `content_hash`.
const CONTENT_HASH_BACKFILL_BATCH: i64 = 500;
/// Duplicate lookup by content hash; ties resolve to the oldest row.
///
/// Superseded rows are included so merged-away content is not recreated.
const FIND_DUPLICATE_SQL: &str = "SELECT id, namespace, content, memory_type, relevance_score,
    created_at, last_accessed_at, access_count, source_request_id,
    updated_at, superseded_by
    FROM memories WHERE namespace = ?1 AND content_hash = ?2
    ORDER BY created_at ASC, id ASC";
pub const DEFAULT_MAX_MEMORIES_PER_NAMESPACE: usize = 1_000;
/// Maximum rows one public listing page may return; internal callers that
/// need complete listings (consolidation) paginate with this page size.
pub(crate) const MAX_LIST_LIMIT: usize = 200;
const MAX_RETRIEVAL_CANDIDATES: usize = 50;
/// Minimum relative bm25 (best candidate = 1.0) a lexical candidate needs to
/// be retrieved. Recency and importance only reorder eligible candidates.
const DEFAULT_MIN_RELEVANCE_THRESHOLD: f64 = 0.2;
/// Distinct terms one FTS5 query may carry.
const MAX_FTS_QUERY_TERMS: usize = 32;
/// Byte length of one generated FTS5 MATCH expression.
const MAX_FTS_EXPRESSION_BYTES: usize = 2_048;
/// Metadata key recording when decay scheduling started on a database that
/// has not completed a decay cycle yet.
const DECAY_SCHEDULE_ANCHOR_KEY: &str = "decay_schedule_anchor";

#[derive(Debug, Clone, PartialEq)]
pub struct NewMemoryEntry {
    pub namespace: String,
    pub content: String,
    pub memory_type: MemoryType,
    pub source_request_id: Option<Uuid>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum MemoryEntryInput {
    New(NewMemoryEntry),
    Entry(MemoryEntry),
}

impl From<NewMemoryEntry> for MemoryEntryInput {
    fn from(value: NewMemoryEntry) -> Self {
        Self::New(value)
    }
}

impl From<MemoryEntry> for MemoryEntryInput {
    fn from(value: MemoryEntry) -> Self {
        Self::Entry(value)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEntryPage {
    pub entries: Vec<MemoryEntry>,
    pub total_count: u64,
    pub limit: usize,
    pub offset: usize,
}

/// Column an admin listing can be ordered by.
///
/// Each variant maps to a fixed SQL column, so a client-chosen sort never
/// reaches SQL as text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemorySortField {
    Content,
    MemoryType,
    RelevanceScore,
    Namespace,
    CreatedAt,
    UpdatedAt,
    LastAccessedAt,
    AccessCount,
    SourceRequestId,
}

impl MemorySortField {
    /// Every accepted `sort` query value, for actionable 400 messages.
    pub const NAMES: &'static str = "content, memory_type, relevance_score, namespace, \
        created_at, updated_at, last_accessed_at, access_count, source_request_id";

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "content" => Self::Content,
            "memory_type" => Self::MemoryType,
            "relevance_score" => Self::RelevanceScore,
            "namespace" => Self::Namespace,
            "created_at" => Self::CreatedAt,
            "updated_at" => Self::UpdatedAt,
            "last_accessed_at" => Self::LastAccessedAt,
            "access_count" => Self::AccessCount,
            "source_request_id" => Self::SourceRequestId,
            _ => return None,
        })
    }

    fn column(self) -> &'static str {
        match self {
            Self::Content => "m.content COLLATE NOCASE",
            Self::MemoryType => "m.memory_type",
            Self::RelevanceScore => "m.relevance_score",
            Self::Namespace => "m.namespace",
            Self::CreatedAt => "m.created_at",
            Self::UpdatedAt => "m.updated_at",
            Self::LastAccessedAt => "m.last_accessed_at",
            Self::AccessCount => "m.access_count",
            Self::SourceRequestId => "m.source_request_id",
        }
    }
}

/// Requested ordering for admin listings and searches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemorySort {
    pub field: MemorySortField,
    pub descending: bool,
}

impl MemorySort {
    /// `ORDER BY` body; NULLs (never-edited, no source request) sort last in
    /// both directions and `m.id` keeps pages stable across ties.
    fn order_by(self) -> String {
        let direction = if self.descending { "DESC" } else { "ASC" };
        format!("{} {direction} NULLS LAST, m.id ASC", self.field.column())
    }
}

const DEFAULT_LIST_ORDER: &str = "m.created_at DESC, m.id ASC";

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryStats {
    pub total_count: u64,
    pub memories_per_namespace: BTreeMap<String, u64>,
    pub average_relevance_score: f64,
    /// Bytes on disk: the SQLite main file plus its `-wal` and `-shm`
    /// sidecars when present. No checkpoint is forced, so uncheckpointed WAL
    /// frames count. `None` for an in-memory (`:memory:`) database.
    pub storage_size_bytes: Option<u64>,
    pub last_decay_cycle: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryNamespace {
    pub namespace: String,
    pub context_kind: String,
    pub display_name: Option<String>,
    pub client_name: Option<String>,
    pub entry_count: u64,
    pub last_activity: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct NamespaceEviction {
    pub namespace: String,
    pub evicted_count: u64,
    pub lowest_evicted_score: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DecayCycleResult {
    pub completed_at: DateTime<Utc>,
    /// `true` when less than one decay period passed since the last
    /// completed cycle: nothing decayed and `last_decay_cycle` is unchanged
    /// (capacity eviction still ran).
    pub skipped: bool,
    pub decayed_count: u64,
    pub evicted_count: u64,
    pub vector_retry_pending_count: u64,
    pub namespace_evictions: Vec<NamespaceEviction>,
    /// Every row the cycle deleted for capacity, in eviction order.
    pub evicted: Vec<EvictedEntry>,
}

/// A row deleted by capacity eviction, kept so its vector point can be removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictedEntry {
    pub id: Uuid,
    pub namespace: String,
}

/// Checks [`MemoryStore::store_entry_checked`] runs inside its insert transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreOptions {
    /// Capacity of the target namespace; lowest-ranked rows beyond it are evicted.
    pub max_memories_per_namespace: usize,
    /// Store nothing unless the namespace lifecycle generation still equals this.
    pub expected_generation: Option<u64>,
    /// Report [`StoreOutcome::Duplicate`] when the trimmed content already
    /// exists in the namespace, superseded rows included.
    pub skip_duplicates: bool,
}

/// Result of [`MemoryStore::store_entry_checked`].
#[derive(Debug, Clone, PartialEq)]
pub enum StoreOutcome {
    /// The entry was inserted; `evicted` lists rows removed for capacity.
    Stored {
        entry: MemoryEntry,
        evicted: Vec<EvictedEntry>,
    },
    /// Equal trimmed content already exists; nothing was written.
    Duplicate { existing_id: Uuid },
    /// The namespace generation changed since the caller captured it; nothing
    /// was written.
    StaleGeneration,
}

/// An entry with the vector state an index job decides on.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct VectorIndexTarget {
    pub(crate) entry: MemoryEntry,
    /// `not_configured`, `pending`, `indexed` or `retry`.
    pub(crate) status: String,
    pub(crate) retry_count: u64,
    pub(crate) next_retry_at: Option<DateTime<Utc>>,
    pub(crate) content_hash: Option<String>,
}

/// A row of `memory_vector_pending_deletes`: a point delete still owed to
/// the vector tier. `key` is the entry id, or `namespace:<namespace>` for a
/// namespace-wide delete.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PendingVectorDelete {
    pub(crate) key: String,
    pub(crate) namespace: String,
    pub(crate) attempts: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VectorRetryCandidate {
    pub entry: MemoryEntry,
    pub retry_count: u64,
    pub last_attempt_at: Option<DateTime<Utc>>,
    pub next_retry_at: Option<DateTime<Utc>>,
    pub last_error: Option<String>,
}

/// SQLite-backed memory store. Clones share one synchronous connection.
#[derive(Clone)]
pub struct MemoryStore {
    conn: Arc<Mutex<Connection>>,
    db_path: Option<PathBuf>,
    metrics: Arc<MemoryMetrics>,
}

impl MemoryStore {
    /// Open or create a memory database and bring its schema up to date.
    pub fn new(db_path: &Path) -> Result<Self, MemoryError> {
        Self::with_metrics(db_path, Arc::new(MemoryMetrics::new()))
    }

    pub(crate) fn with_metrics(
        db_path: &Path,
        metrics: Arc<MemoryMetrics>,
    ) -> Result<Self, MemoryError> {
        if let Some(parent) = db_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(store_external_error)?;
            }
        }

        let mut conn = Connection::open(db_path)?;
        // Retrieval runs FTS5 + bm25 scoring and `record_access` runs a
        // transaction, both synchronously under a single `Mutex<Connection>` on
        // the request path. Without WAL every commit fsyncs, which serializes
        // request handling behind disk latency; `busy_timeout` keeps lock
        // contention from surfacing as an immediate `SQLITE_BUSY` error.
        // In-memory databases do not support WAL, so that pragma is file-only.
        let file_backed = db_path != Path::new(":memory:");
        conn.busy_timeout(Duration::from_secs(5))?;
        if file_backed {
            conn.pragma_update(None, "journal_mode", "WAL")?;
        }
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        Self::verify_fts5(&conn)?;
        Self::initialize_schema(&mut conn)?;
        let db_path = file_backed.then(|| db_path.to_path_buf());

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path,
            metrics,
        })
    }

    /// Lock the synchronous connection for later storage operations.
    ///
    /// Callers must release the guard before reaching an `.await` point.
    pub(crate) fn connection(&self) -> Result<MutexGuard<'_, Connection>, MemoryError> {
        self.conn.lock().map_err(|_| {
            store_external_error(ConnectionPoisoned(
                "memory SQLite connection mutex was poisoned",
            ))
        })
    }

    /// Insert one entry without duplicate or generation checks.
    ///
    /// Thin wrapper over [`MemoryStore::store_entry_checked`]; capacity
    /// evictions still happen but their ids are not returned.
    pub fn store_entry(
        &self,
        input: impl Into<MemoryEntryInput>,
        max_memories_per_namespace: Option<usize>,
    ) -> Result<MemoryEntry, MemoryError> {
        let options = StoreOptions {
            max_memories_per_namespace: max_memories_per_namespace
                .unwrap_or(DEFAULT_MAX_MEMORIES_PER_NAMESPACE),
            expected_generation: None,
            skip_duplicates: false,
        };
        match self.store_entry_checked(input, options)? {
            StoreOutcome::Stored { entry, .. } => Ok(entry),
            // Unreachable: neither check is enabled above.
            StoreOutcome::Duplicate { .. } | StoreOutcome::StaleGeneration => Err(
                MemoryError::Conflict("memory store rejected an unchecked insert"),
            ),
        }
    }

    /// Insert one entry after the requested checks, all in one
    /// `BEGIN IMMEDIATE` transaction.
    ///
    /// Order: lifecycle generation check, indexed duplicate check (superseded
    /// rows included), insert, then capacity eviction of the lowest-ranked
    /// rows of the namespace. A rejected check writes nothing. Concurrent
    /// callers serialize on the connection, so identical concurrent inserts
    /// with `skip_duplicates` store exactly one row.
    pub fn store_entry_checked(
        &self,
        input: impl Into<MemoryEntryInput>,
        options: StoreOptions,
    ) -> Result<StoreOutcome, MemoryError> {
        let entry = match input.into() {
            MemoryEntryInput::Entry(entry) => entry,
            MemoryEntryInput::New(input) => {
                let now = Utc::now();
                MemoryEntry {
                    id: Uuid::new_v4(),
                    namespace: input.namespace,
                    content: input.content,
                    memory_type: input.memory_type,
                    relevance_score: 1.0,
                    created_at: now,
                    last_accessed_at: now,
                    access_count: 0,
                    source_request_id: input.source_request_id,
                    updated_at: None,
                    superseded_by: None,
                }
            }
        };
        validate_entry(&entry)?;
        if options.max_memories_per_namespace == 0 {
            return Err(MemoryError::Config(
                "max_memories_per_namespace must be at least 1".to_string(),
            ));
        }
        let cap = i64::try_from(options.max_memories_per_namespace).map_err(store_external_error)?;
        let mut conn = self.connection()?;
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        if let Some(expected) = options.expected_generation {
            if namespace_generation_in(&transaction, &entry.namespace)? != expected {
                return Ok(StoreOutcome::StaleGeneration);
            }
        }
        if options.skip_duplicates {
            if let Some(existing) =
                find_duplicate_in(&transaction, &entry.namespace, &entry.content)?
            {
                return Ok(StoreOutcome::Duplicate {
                    existing_id: existing.id,
                });
            }
        }
        insert_entry(&transaction, &entry)?;
        let evicted = evict_over_capacity(&transaction, &entry.namespace, cap)?;
        transaction.commit()?;
        Ok(StoreOutcome::Stored { entry, evicted })
    }

    /// Lifecycle generation of `namespace`; `0` before any lifecycle change.
    ///
    /// Admin delete, edit, supersede, merge and namespace clear increment it
    /// in the same transaction as their write.
    pub fn namespace_generation(&self, namespace: &str) -> Result<u64, MemoryError> {
        validate_namespace(namespace)?;
        let conn = self.connection()?;
        namespace_generation_in(&conn, namespace)
    }

    pub fn get_entry_by_id(&self, id: Uuid) -> Result<Option<MemoryEntry>, MemoryError> {
        let conn = self.connection()?;
        conn.query_row(
            "SELECT id, namespace, content, memory_type, relevance_score,
            created_at, last_accessed_at, access_count, source_request_id,
            updated_at, superseded_by
            FROM memories WHERE id = ?1",
            [id.to_string()],
            memory_entry_from_row,
        )
        .optional()
        .map_err(Into::into)
    }

/// Delete one entry and bump its namespace generation atomically.
pub fn delete_entry(&self, id: Uuid) -> Result<bool, MemoryError> {
    let mut conn = self.connection()?;
    let transaction = conn.transaction()?;
    let namespace = transaction
        .query_row(
            "SELECT namespace FROM memories WHERE id = ?1",
            [id.to_string()],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    let Some(namespace) = namespace else {
        return Ok(false);
    };
    transaction.execute("DELETE FROM memories WHERE id = ?1", [id.to_string()])?;
    bump_generation(&transaction, &namespace)?;
    transaction.commit()?;
    Ok(true)
}

/// Delete `entry` only if the stored row still matches the snapshot's
/// content and type and is still active (not superseded).
///
/// Used by the consolidation prune so a deletion computed from a snapshot
/// read before a provider call can never remove an entry an administrator
/// edited while the pass was running. `Ok(None)`, with nothing written,
/// when the row changed or is gone.
pub fn delete_entry_if_unchanged(&self, entry: &MemoryEntry) -> Result<Option<usize>, MemoryError> {
    let mut conn = self.connection()?;
    let transaction = conn.transaction()?;
    if !entry_unchanged(&transaction, entry, true)? {
        return Ok(None);
    }
    let deleted = transaction.execute("DELETE FROM memories WHERE id = ?1", [entry.id.to_string()])?;
    bump_generation(&transaction, &entry.namespace)?;
    transaction.commit()?;
    Ok(Some(deleted))
}

    /// Delete every entry of `namespace` and bump its generation atomically.
    ///
    /// The generation is bumped even when the namespace was already empty, so
    /// work captured before the clear never writes after it.
    pub fn delete_namespace(&self, namespace: &str) -> Result<u64, MemoryError> {
        validate_namespace(namespace)?;
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        let deleted = transaction.execute("DELETE FROM memories WHERE namespace = ?1", [namespace])?;
        bump_generation(&transaction, namespace)?;
        transaction.commit()?;
        u64::try_from(deleted).map_err(store_external_error)
    }

    /// Update an entry's content and memory type in place, stamping `updated_at`.
    ///
    /// The FTS index is refreshed by the `memories_au` UPDATE trigger. Returns
    /// `Ok(None)` when `id` does not match a stored entry.
    pub fn update_entry(
        &self,
        id: Uuid,
        content: &str,
        memory_type: &str,
    ) -> Result<Option<MemoryEntry>, MemoryError> {
        validate_content(content)?;
        let memory_type = match memory_type {
            "preference" => MemoryType::Preference,
            "fact" => MemoryType::Fact,
            "context" => MemoryType::Context,
            "decision" => MemoryType::Decision,
            _ => {
                return Err(MemoryError::Config(
                    "memory_type must be one of preference, fact, context, decision".to_string(),
                ))
            }
        };
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        // An indexed point now holds stale content: the row goes back to
        // `pending` in the same transaction, so the re-index survives a lost
        // job or a restart. Retry deadlines are kept.
        let updated = transaction.execute(
            "UPDATE memories
             SET content = ?2, memory_type = ?3, updated_at = ?4, content_hash = ?5,
                 vector_index_status = CASE vector_index_status
                     WHEN 'indexed' THEN 'pending' ELSE vector_index_status END
             WHERE id = ?1",
            params![
                id.to_string(),
                content,
                memory_type_as_str(memory_type),
                Utc::now().timestamp(),
                content_hash(content),
            ],
        )?;
        if updated == 0 {
            return Ok(None);
        }
        let entry = transaction.query_row(
            "SELECT id, namespace, content, memory_type, relevance_score,
            created_at, last_accessed_at, access_count, source_request_id,
            updated_at, superseded_by
            FROM memories WHERE id = ?1",
            [id.to_string()],
            memory_entry_from_row,
        )?;
        bump_generation(&transaction, &entry.namespace)?;
        transaction.commit()?;
        Ok(Some(entry))
    }

    /// Mark the given entries as superseded by `superseded_by` in one transaction.
    ///
    /// Rows that are already superseded, ids that do not exist, and the
    /// `superseded_by` id itself (no self-supersede) are skipped; the returned
    /// count covers only rows newly marked, so re-marking is idempotent.
    /// The namespace generation of every newly marked row is bumped in the
    /// same transaction.
    pub fn mark_superseded(&self, ids: &[Uuid], superseded_by: Uuid) -> Result<usize, MemoryError> {
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        let marked = mark_superseded_in(&transaction, ids, superseded_by)?;
        transaction.commit()?;
        Ok(marked)
    }

    /// [`Self::mark_superseded`] for one decision computed from snapshots
    /// read before a provider call. `Ok(None)`, with nothing written, when
    /// `superseded` is no longer active or either entry was edited or
    /// deleted since, so a stale consolidation decision cannot reverse an
    /// administrative change.
    pub fn mark_superseded_if_unchanged(
        &self,
        superseded: &MemoryEntry,
        superseded_by: &MemoryEntry,
    ) -> Result<Option<usize>, MemoryError> {
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        if !entry_unchanged(&transaction, superseded, true)?
            || !entry_unchanged(&transaction, superseded_by, false)?
        {
            return Ok(None);
        }
        let marked = mark_superseded_in(&transaction, &[superseded.id], superseded_by.id)?;
        transaction.commit()?;
        Ok(Some(marked))
    }

    /// Create one merged entry and mark its sources superseded by it atomically.
    ///
    /// Used only by the consolidation engine: the merged entry is inserted and
    /// every `source_ids` row is annotated with `superseded_by` inside a single
    /// transaction, so a crash can never leave a merged entry without its
    /// supersession links or vice versa. Every source must be distinct, present,
    /// active, and in the same namespace or the transaction is rolled back.
    /// The namespace generation is bumped in the same transaction.
    pub fn create_merged_entry_with_supersession(
        &self,
        namespace: &str,
        content: &str,
        memory_type: MemoryType,
        source_ids: &[Uuid],
    ) -> Result<MemoryEntry, MemoryError> {
        self.create_merged_entry(namespace, content, memory_type, source_ids, None)?
            .ok_or_else(|| {
                MemoryError::Config("merge source is missing or already superseded".to_owned())
            })
    }

    /// [`Self::create_merged_entry_with_supersession`] for a merge computed
    /// from `sources` (snapshots read before a provider call). `Ok(None)`,
    /// with nothing written, when any source was edited, deleted or
    /// superseded since, so a stale consolidation decision cannot reverse an
    /// administrative change.
    pub fn create_merged_entry_if_sources_unchanged(
        &self,
        namespace: &str,
        content: &str,
        memory_type: MemoryType,
        sources: &[MemoryEntry],
    ) -> Result<Option<MemoryEntry>, MemoryError> {
        let source_ids = sources.iter().map(|source| source.id).collect::<Vec<_>>();
        self.create_merged_entry(namespace, content, memory_type, &source_ids, Some(sources))
    }

    /// Shared merge transaction; `expected` sources are checked first and
    /// `Ok(None)` is returned when one of them changed.
    fn create_merged_entry(
        &self,
        namespace: &str,
        content: &str,
        memory_type: MemoryType,
        source_ids: &[Uuid],
        expected: Option<&[MemoryEntry]>,
    ) -> Result<Option<MemoryEntry>, MemoryError> {
        validate_namespace(namespace)?;
        validate_content(content)?;
        let now = Utc::now();
        let entry = MemoryEntry {
            id: Uuid::new_v4(),
            namespace: namespace.to_owned(),
            content: content.to_owned(),
            memory_type,
            relevance_score: 1.0,
            created_at: now,
            last_accessed_at: now,
            access_count: 0,
            source_request_id: None,
            updated_at: None,
            superseded_by: None,
        };
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        for source in expected.unwrap_or_default() {
            if !entry_unchanged(&transaction, source, true)? {
                return Ok(None);
            }
        }
        insert_entry(&transaction, &entry)?;
        {
            let mut statement = transaction.prepare(
                "UPDATE memories SET superseded_by = ?2
                 WHERE id = ?1 AND namespace = ?3 AND superseded_by IS NULL AND id <> ?2",
            )?;
            if source_ids.is_empty() {
                return Err(MemoryError::Config("merge requires active source entries".to_owned()));
            }
            let mut seen = std::collections::HashSet::new();
            for id in source_ids {
                if !seen.insert(id) || statement.execute(params![id.to_string(), entry.id.to_string(), namespace])? != 1 {
                    return Err(MemoryError::Config("merge source is missing or already superseded".to_owned()));
                }
            }
        }
        bump_generation(&transaction, namespace)?;
        transaction.commit()?;
        Ok(Some(entry))
    }

    pub fn list_entries(
        &self,
        namespace: &str,
        limit: usize,
        offset: usize,
    ) -> Result<MemoryEntryPage, MemoryError> {
        self.list_entries_internal(namespace, limit, offset, false, None)
    }

    /// List entries in a namespace, optionally including superseded entries.
    ///
    /// Superseded entries are annotated with their `superseded_by` reference,
    /// which `MemoryEntry` already carries.
    pub fn list_entries_with_superseded(
        &self,
        namespace: &str,
        limit: usize,
        offset: usize,
        include_superseded: bool,
    ) -> Result<MemoryEntryPage, MemoryError> {
        self.list_entries_internal(namespace, limit, offset, include_superseded, None)
    }

    /// Admin listing with an optional column sort; `None` keeps newest-first.
    pub fn list_entries_sorted(
        &self,
        namespace: &str,
        limit: usize,
        offset: usize,
        include_superseded: bool,
        sort: Option<MemorySort>,
    ) -> Result<MemoryEntryPage, MemoryError> {
        self.list_entries_internal(namespace, limit, offset, include_superseded, sort)
    }

    fn list_entries_internal(
        &self,
        namespace: &str,
        limit: usize,
        offset: usize,
        include_superseded: bool,
        sort: Option<MemorySort>,
    ) -> Result<MemoryEntryPage, MemoryError> {
        validate_namespace(namespace)?;
        let limit = limit.min(MAX_LIST_LIMIT);
        let sql_limit = i64::try_from(limit).map_err(store_external_error)?;
        let sql_offset = i64::try_from(offset).map_err(store_external_error)?;
        let conn = self.connection()?;
        let total_count = query_u64(
            &conn,
            "SELECT count(*) FROM memories WHERE namespace = ?1
            AND (?2 = 1 OR superseded_by IS NULL)",
            params![namespace, if include_superseded { 1 } else { 0 }],
        )?;
        let order_by = sort.map_or_else(|| DEFAULT_LIST_ORDER.to_owned(), MemorySort::order_by);
        let mut statement = conn.prepare(&format!(
            "SELECT m.id, m.namespace, m.content, m.memory_type, m.relevance_score,
            m.created_at, m.last_accessed_at, m.access_count, m.source_request_id,
            m.updated_at, m.superseded_by
            FROM memories m WHERE m.namespace = ?1
            AND (?2 = 1 OR m.superseded_by IS NULL)
            ORDER BY {order_by} LIMIT ?3 OFFSET ?4"
        ))?;
        let entries = statement
            .query_map(
                params![
                    namespace,
                    if include_superseded { 1 } else { 0 },
                    sql_limit,
                    sql_offset
                ],
                memory_entry_from_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(MemoryEntryPage {
            entries,
            total_count,
            limit,
            offset,
        })
    }

/// Search memory content across namespaces through the FTS5 index.
///
/// The query is escaped exactly like [`MemoryStore::retrieve`]: each
/// whitespace-separated token is stripped of non-alphanumeric edge characters,
/// wrapped in double quotes with internal quotes doubled, and tokens are
    /// joined with `OR`, so ordinary FTS5 operators cannot produce invalid
    /// MATCH syntax. If SQLite nevertheless rejects the sanitized MATCH query,
    /// it becomes [`MemoryError::Config`] (HTTP 400) instead of a silent listing
    /// fallback. This is a defensive branch: quoted tokens normally parse.
    /// Results join back to `memories` for full rows and
    /// are ordered by bm25 relevance ascending (best first), like retrieval.
/// Namespace, memory type, and supersession filters are applied server-side;
/// `include_superseded = false` adds `superseded_by IS NULL`. An empty or
/// whitespace-only query falls back to the default filtered listing
/// (cross-namespace, newest-first) instead of erroring. `limit` is capped at
/// `MAX_LIST_LIMIT`.
pub fn search_entries(
    &self,
    query: &str,
    namespace_filter: Option<&str>,
    memory_type_filter: Option<&str>,
    include_superseded: bool,
    limit: usize,
    offset: usize,
) -> Result<MemoryEntryPage, MemoryError> {
    self.search_entries_sorted(
        query,
        namespace_filter,
        memory_type_filter,
        include_superseded,
        limit,
        offset,
        None,
    )
}

/// [`MemoryStore::search_entries`] with an optional column sort. `None`
/// keeps bm25 relevance order for text queries and newest-first otherwise.
#[allow(clippy::too_many_arguments)]
pub fn search_entries_sorted(
    &self,
    query: &str,
    namespace_filter: Option<&str>,
    memory_type_filter: Option<&str>,
    include_superseded: bool,
    limit: usize,
    offset: usize,
    sort: Option<MemorySort>,
) -> Result<MemoryEntryPage, MemoryError> {
    if let Some(namespace) = namespace_filter {
        validate_namespace(namespace)?;
    }
    if let Some(memory_type) = memory_type_filter {
        if !matches!(memory_type, "preference" | "fact" | "context" | "decision") {
            return Err(MemoryError::Config(
                "memory_type_filter must be one of preference, fact, context, decision"
                    .to_string(),
            ));
        }
    }
    let limit = limit.min(MAX_LIST_LIMIT);
    let sql_limit = i64::try_from(limit).map_err(store_external_error)?;
    let sql_offset = i64::try_from(offset).map_err(store_external_error)?;
    let superseded_flag: i64 = if include_superseded { 1 } else { 0 };
    let conn = self.connection()?;
    let fts_query = fts_query_from_user_text(query, FtsMode::AdminSearch)
        .map(|fts_query| fts_query.expression);
    let (total_count, entries) = if let Some(fts_query) = &fts_query {
        let total_count = query_u64(
            &conn,
            "SELECT count(*) FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE memories_fts MATCH ?1
            AND (?2 IS NULL OR m.namespace = ?2)
            AND (?3 IS NULL OR m.memory_type = ?3)
            AND (?4 = 1 OR m.superseded_by IS NULL)",
        params![
            fts_query,
            namespace_filter,
            memory_type_filter,
            superseded_flag
        ],
        )
        .map_err(map_fts_match_error)?;
        let order_by =
            sort.map_or_else(|| "raw_rank ASC, m.rowid ASC".to_owned(), MemorySort::order_by);
        let mut statement = conn.prepare(&format!(
            "SELECT m.id, m.namespace, m.content, m.memory_type, m.relevance_score,
            m.created_at, m.last_accessed_at, m.access_count, m.source_request_id,
            m.updated_at, m.superseded_by,
            bm25(memories_fts) AS raw_rank
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE memories_fts MATCH ?1
            AND (?2 IS NULL OR m.namespace = ?2)
            AND (?3 IS NULL OR m.memory_type = ?3)
            AND (?4 = 1 OR m.superseded_by IS NULL)
            ORDER BY {order_by}
            LIMIT ?5 OFFSET ?6"
        )).map_err(map_fts_match_error)?;
        let entries = statement
            .query_map(
                params![
                    fts_query,
                    namespace_filter,
                    memory_type_filter,
                    superseded_flag,
                    sql_limit,
                    sql_offset
                ],
                memory_entry_from_row,
            )
            .map_err(map_fts_match_error)?
            .collect::<Result<Vec<_>, _>>()?;
        (total_count, entries)
    } else {
        // Empty or whitespace-only query: fall back to the default filtered
        // listing (cross-namespace, newest-first) rather than erroring.
        let total_count = query_u64(
            &conn,
            "SELECT count(*) FROM memories m
            WHERE (?1 IS NULL OR m.namespace = ?1)
            AND (?2 IS NULL OR m.memory_type = ?2)
            AND (?3 = 1 OR m.superseded_by IS NULL)",
            params![namespace_filter, memory_type_filter, superseded_flag],
        )?;
        let order_by = sort.map_or_else(|| DEFAULT_LIST_ORDER.to_owned(), MemorySort::order_by);
        let mut statement = conn.prepare(&format!(
            "SELECT m.id, m.namespace, m.content, m.memory_type, m.relevance_score,
            m.created_at, m.last_accessed_at, m.access_count, m.source_request_id,
            m.updated_at, m.superseded_by
            FROM memories m
            WHERE (?1 IS NULL OR m.namespace = ?1)
            AND (?2 IS NULL OR m.memory_type = ?2)
            AND (?3 = 1 OR m.superseded_by IS NULL)
            ORDER BY {order_by}
            LIMIT ?4 OFFSET ?5"
        ))?;
        let entries = statement
            .query_map(
                params![
                    namespace_filter,
                    memory_type_filter,
                    superseded_flag,
                    sql_limit,
                    sql_offset
                ],
                memory_entry_from_row,
            )?
            .collect::<Result<Vec<_>, _>>()?;
        (total_count, entries)
    };
    Ok(MemoryEntryPage {
        entries,
        total_count,
        limit,
        offset,
    })
}

/// Export every stored entry, including superseded ones, for data portability.
///
/// Supersession and edit annotations travel on each entry through
/// `MemoryEntry::superseded_by` and `updated_at`. Ordering is deterministic:
/// namespace ascending, then creation time, then id.
pub fn export_all(&self) -> Result<Vec<MemoryEntry>, MemoryError> {
    let conn = self.connection()?;
    let mut statement = conn.prepare(
        "SELECT id, namespace, content, memory_type, relevance_score,
        created_at, last_accessed_at, access_count, source_request_id,
        updated_at, superseded_by
        FROM memories
        ORDER BY namespace ASC, created_at ASC, id ASC",
        )
        .map_err(map_fts_match_error)?;
        let entries = statement
        .query_map([], memory_entry_from_row)?
        .collect::<Result<Vec<_>, _>>()?;
    Ok(entries)
}

pub fn namespace_count(&self, namespace: &str) -> Result<u64, MemoryError> {
    validate_namespace(namespace)?;
    let conn = self.connection()?;
    query_u64(
        &conn,
        "SELECT count(*) FROM memories WHERE namespace = ?1",
        [namespace],
    )
}

    /// Queue every active entry that was never handed to a vector tier.
    pub fn mark_unconfigured_vector_entries_pending(&self) -> Result<u64, MemoryError> {
        let updated = self.connection()?.execute(
            "UPDATE memories SET vector_index_status = 'pending'
WHERE vector_index_status = 'not_configured' AND superseded_by IS NULL",
            [],
        )?;
        u64::try_from(updated).map_err(store_external_error)
    }

    /// Queue every entry for re-indexing now (after the collection was
    /// recreated): retry deadlines and counters are reset.
    pub fn mark_all_vector_entries_pending(&self) -> Result<u64, MemoryError> {
        let updated = self.connection()?.execute(
            "UPDATE memories SET vector_index_status = 'pending', vector_retry_count = 0,
             vector_next_retry_at = NULL, vector_last_error = NULL",
            [],
        )?;
        u64::try_from(updated).map_err(store_external_error)
    }

    /// Mark one entry as needing indexing. Only `not_configured` and
    /// `indexed` rows change: a `pending` or `retry` row keeps its state and
    /// its retry deadline, so repeated enqueues never reset the backoff.
    pub fn mark_vector_pending(&self, id: Uuid) -> Result<bool, MemoryError> {
        Ok(self.connection()?.execute(
            "UPDATE memories SET vector_index_status = 'pending'
             WHERE id = ?1 AND vector_index_status IN ('not_configured', 'indexed')",
            [id.to_string()],
        )? != 0)
    }

    /// Mark the `indexed` rows among `ids` pending (their points need a
    /// rewrite); returns how many changed.
    pub(crate) fn mark_vector_entries_pending(&self, ids: &[Uuid]) -> Result<u64, MemoryError> {
        let conn = self.connection()?;
        let mut statement = conn.prepare(
            "UPDATE memories SET vector_index_status = 'pending'
             WHERE id = ?1 AND superseded_by IS NULL AND vector_index_status = 'indexed'",
        )?;
        let mut updated = 0_u64;
        for id in ids {
            if statement.execute([id.to_string()])? != 0 {
                updated = updated.saturating_add(1);
            }
        }
        Ok(updated)
    }

    /// Mark the `indexed` rows of `namespace` pending; used after a
    /// namespace-wide point delete so entries written since are re-indexed.
    pub(crate) fn mark_namespace_vectors_pending(&self, namespace: &str) -> Result<u64, MemoryError> {
        let updated = self.connection()?.execute(
            "UPDATE memories SET vector_index_status = 'pending'
             WHERE namespace = ?1 AND vector_index_status = 'indexed'",
            [namespace],
        )?;
        u64::try_from(updated).map_err(store_external_error)
    }

    /// The row an index job works from: the entry plus its vector state.
    pub(crate) fn vector_index_target(
        &self,
        id: Uuid,
    ) -> Result<Option<VectorIndexTarget>, MemoryError> {
        self.connection()?
            .query_row(
                "SELECT id, namespace, content, memory_type, relevance_score,
                 created_at, last_accessed_at, access_count, source_request_id,
                 updated_at, superseded_by,
                 vector_index_status, vector_retry_count, vector_next_retry_at, content_hash
                 FROM memories WHERE id = ?1",
                [id.to_string()],
                |row| {
                    Ok(VectorIndexTarget {
                        entry: memory_entry_from_row(row)?,
                        status: row.get(11)?,
                        retry_count: checked_db_u64(row.get(12)?, 12)?,
                        next_retry_at: optional_timestamp_from_db(row.get(13)?, 13)?,
                        content_hash: row.get(14)?,
                    })
                },
            )
            .optional()
            .map_err(Into::into)
    }

    /// Mark an entry indexed only if it is still active and its content
    /// hash still equals `content_hash` (the content that was upserted).
    /// `false` means the row changed, was superseded or deleted meanwhile.
    /// Resets the retry counter, so a later failure starts at the base delay.
    pub(crate) fn mark_vector_indexed_if_current(
        &self,
        id: Uuid,
        content_hash: Option<&str>,
        attempted_at: DateTime<Utc>,
    ) -> Result<bool, MemoryError> {
        Ok(self.connection()?.execute(
            "UPDATE memories
             SET vector_index_status = 'indexed', vector_retry_count = 0,
                 vector_last_attempt_at = ?3, vector_next_retry_at = NULL,
                 vector_last_error = NULL
             WHERE id = ?1 AND superseded_by IS NULL AND content_hash IS ?2",
            params![id.to_string(), content_hash, attempted_at.timestamp()],
        )? != 0)
    }

    /// Namespace of each id in `ids` that is an active (stored, not
    /// superseded) entry.
    pub(crate) fn active_entry_namespaces(
        &self,
        ids: &[Uuid],
    ) -> Result<HashMap<Uuid, String>, MemoryError> {
        let conn = self.connection()?;
        let mut statement = conn.prepare(
            "SELECT namespace FROM memories WHERE id = ?1 AND superseded_by IS NULL",
        )?;
        let mut active = HashMap::new();
        for id in ids {
            if let Some(namespace) = statement
                .query_row([id.to_string()], |row| row.get::<_, String>(0))
                .optional()?
            {
                active.insert(*id, namespace);
            }
        }
        Ok(active)
    }

    /// The namespaces among `namespaces` this store has held: a row in
    /// `memories` (active or superseded), a registered context namespace, or
    /// a lifecycle generation (kept after a clear). Reconciliation deletes
    /// orphan points of these namespaces only.
    pub(crate) fn known_namespaces(
        &self,
        namespaces: &BTreeSet<String>,
    ) -> Result<BTreeSet<String>, MemoryError> {
        let conn = self.connection()?;
        let mut statement = conn.prepare(
            "SELECT EXISTS(SELECT 1 FROM memories WHERE namespace = ?1)
                 OR EXISTS(SELECT 1 FROM memory_namespaces WHERE namespace = ?1)
                 OR EXISTS(SELECT 1 FROM memory_namespace_generations WHERE namespace = ?1)",
        )?;
        let mut known = BTreeSet::new();
        for namespace in namespaces {
            if statement.query_row([namespace], |row| row.get::<_, bool>(0))? {
                known.insert(namespace.clone());
            }
        }
        Ok(known)
    }

    /// Record a vector delete that could not run yet (no tier, full queue);
    /// due immediately. An existing row keeps its attempts and deadline.
    pub(crate) fn queue_vector_delete(
        &self,
        key: &str,
        namespace: &str,
        now: DateTime<Utc>,
    ) -> Result<(), MemoryError> {
        self.connection()?.execute(
            "INSERT INTO memory_vector_pending_deletes (id, namespace, attempts, next_attempt_at)
             VALUES (?1, ?2, 0, ?3) ON CONFLICT(id) DO NOTHING",
            params![key, namespace, now.timestamp()],
        )?;
        Ok(())
    }

    /// Failed attempts recorded for a pending vector delete (0 when none).
    pub(crate) fn vector_delete_attempts(&self, key: &str) -> Result<u64, MemoryError> {
        let attempts = self
            .connection()?
            .query_row(
                "SELECT attempts FROM memory_vector_pending_deletes WHERE id = ?1",
                [key],
                |row| row.get::<_, i64>(0),
            )
            .optional()?;
        attempts
            .map(|attempts| checked_db_u64(attempts, 0).map_err(Into::into))
            .unwrap_or(Ok(0))
    }

    /// Record one failed vector delete and its next attempt time.
    pub(crate) fn record_vector_delete_failure(
        &self,
        key: &str,
        namespace: &str,
        next_attempt_at: DateTime<Utc>,
        error: &str,
    ) -> Result<(), MemoryError> {
        self.connection()?.execute(
            "INSERT INTO memory_vector_pending_deletes
             (id, namespace, attempts, next_attempt_at, last_error) VALUES (?1, ?2, 1, ?3, ?4)
             ON CONFLICT(id) DO UPDATE SET attempts = attempts + 1, namespace = excluded.namespace,
             next_attempt_at = excluded.next_attempt_at, last_error = excluded.last_error",
            params![key, namespace, next_attempt_at.timestamp(), sanitize_vector_error(error)],
        )?;
        Ok(())
    }

    /// Forget a pending vector delete after it was applied.
    pub(crate) fn clear_vector_delete(&self, key: &str) -> Result<(), MemoryError> {
        self.connection()?
            .execute("DELETE FROM memory_vector_pending_deletes WHERE id = ?1", [key])?;
        Ok(())
    }

    /// Pending vector deletes due at `as_of`, oldest deadline first, at most `limit`.
    pub(crate) fn list_due_vector_deletes(
        &self,
        as_of: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<PendingVectorDelete>, MemoryError> {
        let limit = i64::try_from(limit).map_err(store_external_error)?;
        let conn = self.connection()?;
        let mut statement = conn.prepare(
            "SELECT id, namespace, attempts FROM memory_vector_pending_deletes
             WHERE next_attempt_at <= ?1 ORDER BY next_attempt_at ASC, id ASC LIMIT ?2",
        )?;
        let deletes = statement
            .query_map(params![as_of.timestamp(), limit], |row| {
                Ok(PendingVectorDelete {
                    key: row.get(0)?,
                    namespace: row.get(1)?,
                    attempts: checked_db_u64(row.get(2)?, 2)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(deletes)
    }

    pub fn mark_vector_retry(
        &self,
        id: Uuid,
        attempted_at: DateTime<Utc>,
        next_retry_at: DateTime<Utc>,
        error: &str,
    ) -> Result<bool, MemoryError> {
        let sanitized_error = sanitize_vector_error(error);
        Ok(self.connection()?.execute(
            "UPDATE memories
             SET vector_index_status = 'retry',
                 vector_retry_count = vector_retry_count + 1,
                 vector_last_attempt_at = ?2, vector_next_retry_at = ?3,
                 vector_last_error = ?4
             WHERE id = ?1",
            params![
                id.to_string(),
                attempted_at.timestamp(),
                next_retry_at.timestamp(),
                sanitized_error,
            ],
        )? != 0)
    }

    pub fn vector_status(
        &self,
        id: Uuid,
    ) -> Result<Option<(String, u64, Option<String>)>, MemoryError> {
        self.connection()?
            .query_row(
                "SELECT vector_index_status, vector_retry_count, vector_last_error
                 FROM memories WHERE id = ?1",
                [id.to_string()],
                |row| Ok((row.get(0)?, checked_db_u64(row.get(1)?, 1)?, row.get(2)?)),
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn get_entries_by_ids(&self, ids: &[Uuid]) -> Result<Vec<MemoryEntry>, MemoryError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let conn = self.connection()?;
        let id_strings = ids.iter().map(Uuid::to_string).collect::<Vec<_>>();
        let placeholders = std::iter::repeat_n("?", id_strings.len()).collect::<Vec<_>>().join(",");
        let sql = format!(
            "SELECT id, namespace, content, memory_type, relevance_score,
             created_at, last_accessed_at, access_count, source_request_id,
             updated_at, superseded_by FROM memories
             WHERE superseded_by IS NULL AND id IN ({placeholders})"
        );
        let mut statement = conn.prepare(&sql)?;
        let found = statement
            .query_map(rusqlite::params_from_iter(&id_strings), memory_entry_from_row)?
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .map(|entry| (entry.id, entry))
            .collect::<std::collections::HashMap<_, _>>();
        Ok(ids.iter().filter_map(|id| found.get(id).cloned()).collect())
    }

    pub fn retrieve(
        &self,
        user_scope: &str,
        context_scope: Option<&str>,
        query: &str,
        minimum_relevance_threshold: Option<f64>,
    ) -> Result<Vec<ScoredMemory>, MemoryError> {
        validate_namespace(user_scope)?;
        if let Some(context_scope) = context_scope {
            validate_namespace(context_scope)?;
        }
        let Some(fts_query) = fts_query_from_user_text(query, FtsMode::Retrieval) else {
            return Ok(Vec::new());
        };
        let threshold = minimum_relevance_threshold.unwrap_or(DEFAULT_MIN_RELEVANCE_THRESHOLD);
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(MemoryError::Config(
                "minimum relevance threshold must be finite and non-negative".to_string(),
            ));
        }
        let now = Utc::now();
        let conn = self.connection()?;
        let scope_candidate_limit = i64::try_from(MAX_RETRIEVAL_CANDIDATES)
            .map_err(store_external_error)?
            .checked_mul(if context_scope.is_some() { 2 } else { 1 })
            .ok_or_else(|| store_external_error(NumericOverflow))?;
        let mut statement = conn.prepare(
            "SELECT m.id, m.namespace, m.content, m.memory_type, m.relevance_score,
            m.created_at, m.last_accessed_at, m.access_count, m.source_request_id,
            m.updated_at, m.superseded_by,
            bm25(memories_fts) AS raw_rank, m.rowid
            FROM memories_fts
            JOIN memories m ON m.rowid = memories_fts.rowid
            WHERE memories_fts MATCH ?1
            AND (m.namespace = ?2 OR (?3 IS NOT NULL AND m.namespace = ?3))
            AND m.superseded_by IS NULL
            ORDER BY raw_rank ASC, m.rowid ASC
            LIMIT ?4",
        )?;
        let rows = statement
            .query_map(
                params![
                    fts_query.expression,
                    user_scope,
                    context_scope,
                    scope_candidate_limit
                ],
                |row| {
                    Ok((
                        memory_entry_from_row(row)?,
                        row.get::<_, f64>(11)?,
                        row.get::<_, i64>(12)?,
                    ))
                },
            )?
            .collect::<Result<Vec<_>, _>>()?;
        drop(statement);
        // Rows arrive best-first, so the first rank is the query's best bm25.
        let best_rank = rows.first().map_or(0.0, |(_, raw_rank, _)| *raw_rank);
        let rowids = rows.iter().map(|(_, _, rowid)| *rowid).collect::<Vec<_>>();
        let matched_terms = matched_term_counts(&conn, &fts_query.terms, &rowids)?;
        drop(conn);
        let mut candidates = Vec::new();
        for (entry, raw_rank, rowid) in rows {
            let matched = matched_terms.get(&rowid).copied().unwrap_or(0);
            let lexical = relative_bm25(raw_rank, best_rank);
            // Eligibility depends on lexical relevance alone; age and
            // importance only reorder eligible candidates.
            if matched == 0 || lexical < threshold {
                continue;
            }
            let coverage = term_coverage(matched, fts_query.terms.len());
            let final_score = rank_score(
                lexical,
                coverage,
                entry.relevance_score,
                entry.last_accessed_at,
                now,
                context_scope == Some(entry.namespace.as_str()),
            );
            candidates.push(ScoredMemory {
                entry,
                final_score,
                lexical_score: lexical_score(lexical, coverage),
                vector_score: 0.0,
                estimated_tokens: 0,
            });
        }

        candidates.sort_by(|left, right| right.final_score.total_cmp(&left.final_score));
        let mut deduplicated = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            let trimmed = candidate.entry.content.trim();
            if let Some(existing_index) = deduplicated
                .iter()
                .position(|existing: &ScoredMemory| existing.entry.content.trim() == trimmed)
            {
                let candidate_is_context =
                    context_scope == Some(candidate.entry.namespace.as_str());
                let existing_is_context =
                    context_scope == Some(deduplicated[existing_index].entry.namespace.as_str());
                if candidate_is_context && !existing_is_context {
                    deduplicated[existing_index] = candidate;
                }
            } else {
                deduplicated.push(candidate);
            }
        }
        deduplicated.sort_by(|left, right| right.final_score.total_cmp(&left.final_score));
        deduplicated.truncate(MAX_RETRIEVAL_CANDIDATES);
        let namespace_type = context_scope
            .map(NamespaceType::from_namespace)
            .unwrap_or_else(|| NamespaceType::from_namespace(user_scope));
        self.metrics.record_retrievals(
            namespace_type,
            u64::try_from(deduplicated.len()).unwrap_or(u64::MAX),
        );
        Ok(deduplicated)
    }

    /// Oldest entry of `namespace` whose trimmed content equals the trimmed
    /// `content`, superseded entries included.
    ///
    /// Uses the `(namespace, content_hash)` index, then confirms the content
    /// so a hash collision can never report a false duplicate.
    pub fn find_duplicate(
        &self,
        namespace: &str,
        content: &str,
    ) -> Result<Option<MemoryEntry>, MemoryError> {
        validate_namespace(namespace)?;
        let conn = self.connection()?;
        find_duplicate_in(&conn, namespace, content)
    }

    pub fn update_access_metadata(
        &self,
        ids: &[Uuid],
        accessed_at: DateTime<Utc>,
    ) -> Result<u64, MemoryError> {
        let mut conn = self.connection()?;
        let transaction = conn.transaction()?;
        let mut updated = 0_u64;
        {
            let mut statement = transaction.prepare(
                "UPDATE memories
                 SET access_count = access_count + 1,
                     last_accessed_at = ?1,
                     relevance_score = min(1.0, relevance_score + 0.1)
                 WHERE id = ?2",
            )?;
            for id in ids {
                updated = updated
                    .checked_add(
                        u64::try_from(
                            statement.execute(params![accessed_at.timestamp(), id.to_string()])?,
                        )
                        .map_err(store_external_error)?,
                    )
                    .ok_or_else(|| store_external_error(NumericOverflow))?;
            }
        }
        transaction.commit()?;
        Ok(updated)
    }

    pub fn stats(&self) -> Result<MemoryStats, MemoryError> {
        let conn = self.connection()?;
        let (total_count, average_relevance_score): (i64, f64) = conn.query_row(
            "SELECT count(*), coalesce(avg(relevance_score), 0.0) FROM memories",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        let mut statement = conn.prepare(
            "SELECT namespace, count(*) FROM memories GROUP BY namespace ORDER BY namespace ASC",
        )?;
        let rows = statement.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, checked_db_u64(row.get(1)?, 1)?))
        })?;
        let memories_per_namespace = rows.collect::<Result<BTreeMap<_, _>, _>>()?;
        let last_decay_cycle = metadata_timestamp(&conn, "last_decay_cycle")?;
        drop(statement);
        drop(conn);
        let storage_size_bytes = match self.db_path.as_deref() {
            None => None,
            Some(path) => {
                let main = std::fs::metadata(path).map_err(store_external_error)?.len();
                Some(
                    main.saturating_add(sidecar_size_bytes(path, "-wal"))
                        .saturating_add(sidecar_size_bytes(path, "-shm")),
                )
            }
        };
        Ok(MemoryStats {
            total_count: u64::try_from(total_count).map_err(store_external_error)?,
            memories_per_namespace,
            average_relevance_score,
            storage_size_bytes,
            last_decay_cycle,
        })
    }

    pub fn list_namespaces(&self) -> Result<Vec<MemoryNamespace>, MemoryError> {
        let conn = self.connection()?;
        let mut statement = conn.prepare(
            "SELECT m.namespace,
                    CASE WHEN instr(m.namespace, '::project::') > 0 THEN 'project'
                         WHEN instr(m.namespace, '::agent::') > 0 THEN 'agent'
                         ELSE 'user' END,
                    n.display_name, n.client_name, count(*), max(m.last_accessed_at)
             FROM memories m
             LEFT JOIN memory_namespaces n ON n.namespace = m.namespace
             GROUP BY m.namespace, n.display_name, n.client_name
             ORDER BY m.namespace ASC",
        )?;
        let namespaces = statement
            .query_map([], |row| {
                Ok(MemoryNamespace {
                    namespace: row.get(0)?,
                    context_kind: row.get(1)?,
                    display_name: row.get(2)?,
                    client_name: row.get(3)?,
                    entry_count: checked_db_u64(row.get(4)?, 4)?,
                    last_activity: timestamp_from_db(row.get(5)?, 5)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(namespaces)
    }

    pub fn upsert_namespace_labels(
        &self,
        namespace: &str,
        context_kind: &str,
        display_name: Option<&str>,
        client_name: Option<&str>,
    ) -> Result<(), MemoryError> {
        validate_namespace(namespace)?;
        if !matches!(context_kind, "project" | "agent" | "user") {
            return Err(MemoryError::Config("invalid context kind".to_owned()));
        }
        self.connection()?.execute(
            "INSERT INTO memory_namespaces(namespace, context_kind, display_name, client_name)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(namespace) DO UPDATE SET
               context_kind = excluded.context_kind,
               display_name = coalesce(excluded.display_name, memory_namespaces.display_name),
               client_name = coalesce(excluded.client_name, memory_namespaces.client_name)",
            params![namespace, context_kind, display_name, client_name],
        )?;
        Ok(())
    }

    /// One lifecycle cycle: relevance decay, then capacity eviction.
    ///
    /// Decay runs at most once per `period`: when less than `period` passed
    /// since the recorded `last_decay_cycle` (checked inside the write
    /// transaction, so restarts, reloads and concurrent schedulers cannot
    /// repeat it), nothing decays, the timestamp is kept and the result is
    /// `skipped`. Decay lowers only entries not accessed during the last
    /// `period` (`last_accessed_at < completed_at - period`).
    ///
    /// Capacity eviction is a separate policy and runs on every cycle: each
    /// namespace over `max_memories_per_namespace` loses its lowest
    /// `relevance_score` rows (ties: least recently accessed, oldest, id).
    /// Retrieval ranking never deletes or hides entries.
    pub fn run_decay_cycle(
        &self,
        max_memories_per_namespace: usize,
        completed_at: DateTime<Utc>,
        period: Duration,
    ) -> Result<DecayCycleResult, MemoryError> {
        if max_memories_per_namespace == 0 {
            return Err(MemoryError::Config(
                "max_memories_per_namespace must be at least 1".to_string(),
            ));
        }
        let cap = i64::try_from(max_memories_per_namespace).map_err(store_external_error)?;
        let period_seconds = i64::try_from(period.as_secs()).map_err(store_external_error)?;
        let mut conn = self.connection()?;
        let transaction = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let skipped = metadata_timestamp(&transaction, "last_decay_cycle")?.is_some_and(|last| {
            completed_at.timestamp().saturating_sub(last.timestamp()) < period_seconds
        });
        let decayed_count = if skipped {
            0
        } else {
            u64::try_from(transaction.execute(
                "UPDATE memories SET relevance_score = max(0.0, relevance_score * CASE memory_type
WHEN 'preference' THEN 0.99
WHEN 'fact' THEN 0.95
WHEN 'context' THEN 0.85
WHEN 'decision' THEN 0.98
END)
WHERE last_accessed_at < ?1",
                [completed_at.timestamp().saturating_sub(period_seconds)],
            )?)
            .map_err(store_external_error)?
        };
        let mut namespace_evictions = Vec::new();
        let mut evicted = Vec::new();
        {
            let mut statement = transaction.prepare(
                "SELECT namespace, count(*) - ?1 AS excess
FROM memories
GROUP BY namespace
HAVING count(*) > ?1
ORDER BY namespace ASC",
            )?;
            let over_cap = statement
                .query_map([cap], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            drop(statement);
            let mut eviction_statement = transaction.prepare(
                "SELECT id, relevance_score FROM memories
WHERE namespace = ?1
ORDER BY relevance_score ASC, last_accessed_at ASC, created_at ASC, id ASC
LIMIT ?2",
            )?;
            let mut delete_statement =
                transaction.prepare("DELETE FROM memories WHERE id = ?1")?;
            for (namespace, excess) in over_cap {
                let rows = eviction_statement
                    .query_map(params![namespace, excess], |row| {
                        Ok((row.get::<_, String>(0)?, row.get::<_, f64>(1)?))
                    })?
                    .collect::<Result<Vec<_>, _>>()?;
                let Some(&(_, lowest_evicted_score)) = rows.first() else {
                    continue;
                };
                let mut evicted_count = 0_u64;
                for (id, _) in rows {
                    if delete_statement.execute([&id])? != 0 {
                        evicted_count = evicted_count.saturating_add(1);
                        push_evicted(&mut evicted, &id, &namespace);
                    }
                }
                namespace_evictions.push(NamespaceEviction {
                    namespace,
                    evicted_count,
                    lowest_evicted_score,
                });
            }
        }
        let vector_retry_pending_count = query_u64(
            &transaction,
            "SELECT count(*) FROM memories
WHERE vector_index_status IN ('pending', 'retry')
AND (vector_next_retry_at IS NULL OR vector_next_retry_at <= ?1)",
            [completed_at.timestamp()],
        )?;
        if !skipped {
            transaction.execute(
                "INSERT INTO memory_metadata(key, value) VALUES ('last_decay_cycle', ?1)
ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [completed_at.timestamp().to_string()],
            )?;
        }
        transaction.commit()?;
        let evicted_count = namespace_evictions
            .iter()
            .try_fold(0_u64, |total, eviction| {
                total
                    .checked_add(eviction.evicted_count)
                    .ok_or_else(|| store_external_error(NumericOverflow))
            })?;
        Ok(DecayCycleResult {
            completed_at,
            skipped,
            decayed_count,
            evicted_count,
            vector_retry_pending_count,
            namespace_evictions,
            evicted,
        })
    }

    /// Active entries whose indexing is due at `as_of`, earliest deadline
    /// first, at most `limit`. Superseded rows are never retried.
    pub fn list_pending_vector_retries(
        &self,
        as_of: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<VectorRetryCandidate>, MemoryError> {
        let limit = i64::try_from(limit).map_err(store_external_error)?;
        let conn = self.connection()?;
        let mut statement = conn.prepare(
        "SELECT id, namespace, content, memory_type, relevance_score,
        created_at, last_accessed_at, access_count, source_request_id,
        updated_at, superseded_by,
        vector_retry_count, vector_last_attempt_at, vector_next_retry_at, vector_last_error
        FROM memories
        WHERE vector_index_status IN ('pending', 'retry')
        AND (vector_next_retry_at IS NULL OR vector_next_retry_at <= ?1)
        AND superseded_by IS NULL
        ORDER BY coalesce(vector_next_retry_at, 0) ASC, id ASC
        LIMIT ?2",
    )?;
    let candidates = statement
        .query_map(params![as_of.timestamp(), limit], |row| {
            Ok(VectorRetryCandidate {
                entry: memory_entry_from_row(row)?,
                retry_count: checked_db_u64(row.get(11)?, 11)?,
                last_attempt_at: optional_timestamp_from_db(row.get(12)?, 12)?,
                next_retry_at: optional_timestamp_from_db(row.get(13)?, 13)?,
                last_error: row.get(14)?,
            })
        })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(candidates)
    }

    /// Start of the current decay period: the last completed decay cycle,
    /// else the first time a scheduler asked on this database (recorded on
    /// that first call). Decay schedules therefore survive restarts and
    /// reloads instead of starting over on every start.
    pub fn decay_schedule_anchor(&self, now: DateTime<Utc>) -> Result<DateTime<Utc>, MemoryError> {
        let conn = self.connection()?;
        if let Some(last) = metadata_timestamp(&conn, "last_decay_cycle")? {
            return Ok(last);
        }
        conn.execute(
            "INSERT INTO memory_metadata(key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO NOTHING",
            params![DECAY_SCHEDULE_ANCHOR_KEY, now.timestamp().to_string()],
        )?;
        Ok(metadata_timestamp(&conn, DECAY_SCHEDULE_ANCHOR_KEY)?.unwrap_or(now))
    }

    pub fn record_decay_cycle(&self, completed_at: DateTime<Utc>) -> Result<(), MemoryError> {
        self.connection()?.execute(
            "INSERT INTO memory_metadata(key, value) VALUES ('last_decay_cycle', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [completed_at.timestamp().to_string()],
        )?;
        Ok(())
    }

    fn verify_fts5(conn: &Connection) -> Result<(), MemoryError> {
        conn.execute_batch(
            "CREATE VIRTUAL TABLE temp.memory_fts5_startup_probe USING fts5(content);
             DROP TABLE temp.memory_fts5_startup_probe;",
        )?;
        Ok(())
    }

    fn initialize_schema(conn: &mut Connection) -> Result<(), MemoryError> {
        let transaction = conn.transaction()?;
        // Below v5 (a pre-v5 database, or a v5 database an older binary
        // opened and set back to its version) content may have changed
        // without its hash, so every hash is recomputed.
        let opened_version =
            transaction.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))?;
        transaction.execute_batch(
        "CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            namespace TEXT NOT NULL CHECK(length(namespace) BETWEEN 1 AND 256),
            content TEXT NOT NULL CHECK(length(content) BETWEEN 1 AND 4096),
            memory_type TEXT NOT NULL
            CHECK(memory_type IN ('preference', 'fact', 'context', 'decision')),
            relevance_score REAL NOT NULL DEFAULT 1.0
            CHECK(relevance_score >= 0.0 AND relevance_score <= 1.0),
            created_at INTEGER NOT NULL,
            last_accessed_at INTEGER NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0 CHECK(access_count >= 0),
            source_request_id TEXT,
            updated_at INTEGER,
            superseded_by TEXT,
            vector_index_status TEXT NOT NULL DEFAULT 'not_configured'
            CHECK(vector_index_status IN ('not_configured', 'pending', 'indexed', 'retry')),
            vector_retry_count INTEGER NOT NULL DEFAULT 0 CHECK(vector_retry_count >= 0),
            vector_last_attempt_at INTEGER,
            vector_next_retry_at INTEGER,
            vector_last_error TEXT,
            content_hash TEXT
        );
        CREATE TABLE IF NOT EXISTS memory_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory_namespaces (
            namespace TEXT PRIMARY KEY,
            context_kind TEXT NOT NULL CHECK(context_kind IN ('project', 'agent', 'user')),
            display_name TEXT CHECK(display_name IS NULL OR length(display_name) BETWEEN 1 AND 64),
            client_name TEXT CHECK(client_name IS NULL OR length(client_name) BETWEEN 1 AND 64)
        );
        CREATE TABLE IF NOT EXISTS memory_namespace_generations (
            namespace TEXT PRIMARY KEY,
            generation INTEGER NOT NULL DEFAULT 0 CHECK(generation >= 0)
        );
        CREATE TABLE IF NOT EXISTS memory_vector_pending_deletes (
            id TEXT PRIMARY KEY,
            namespace TEXT NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            next_attempt_at INTEGER NOT NULL,
            last_error TEXT
        );",
        )?;
        Self::migrate_schema(&transaction)?;
        Self::backfill_content_hashes(&transaction, opened_version < SCHEMA_VERSION)?;
        transaction.execute_batch(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content, content='memories', content_rowid='rowid'
            );
        DROP TRIGGER IF EXISTS memories_ai;
        DROP TRIGGER IF EXISTS memories_ad;
        DROP TRIGGER IF EXISTS memories_au;
        CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
        CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content)
            VALUES ('delete', old.rowid, old.content);
        END;
        CREATE TRIGGER memories_au AFTER UPDATE OF content ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content)
            VALUES ('delete', old.rowid, old.content);
            INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
            CREATE INDEX IF NOT EXISTS idx_memories_namespace ON memories(namespace);
            CREATE INDEX IF NOT EXISTS idx_memories_namespace_score
                ON memories(namespace, relevance_score DESC, id);
            CREATE INDEX IF NOT EXISTS idx_memories_created_at ON memories(created_at, id);
            CREATE INDEX IF NOT EXISTS idx_memories_last_accessed ON memories(last_accessed_at, id);
            CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(memory_type, id);
            CREATE INDEX IF NOT EXISTS idx_memories_vector_retry
                ON memories(vector_index_status, vector_next_retry_at, id);
            CREATE INDEX IF NOT EXISTS idx_memories_namespace_content_hash
                ON memories(namespace, content_hash);
            CREATE INDEX IF NOT EXISTS idx_memory_vector_pending_deletes_due
                ON memory_vector_pending_deletes(next_attempt_at, id);
            INSERT INTO memories_fts(memories_fts) VALUES ('rebuild');",
        )?;
        transaction.pragma_update(None, "user_version", SCHEMA_VERSION)?;
        transaction.commit()?;
        Ok(())
    }

    fn migrate_schema(conn: &Connection) -> Result<(), MemoryError> {
        for (column_name, alter_sql) in [
            ("vector_index_status", "ALTER TABLE memories ADD COLUMN vector_index_status TEXT NOT NULL DEFAULT 'not_configured' CHECK(vector_index_status IN ('not_configured', 'pending', 'indexed', 'retry'))"),
            ("vector_retry_count", "ALTER TABLE memories ADD COLUMN vector_retry_count INTEGER NOT NULL DEFAULT 0 CHECK(vector_retry_count >= 0)"),
        ("vector_last_attempt_at", "ALTER TABLE memories ADD COLUMN vector_last_attempt_at INTEGER"),
        ("vector_next_retry_at", "ALTER TABLE memories ADD COLUMN vector_next_retry_at INTEGER"),
        ("vector_last_error", "ALTER TABLE memories ADD COLUMN vector_last_error TEXT"),
        ("updated_at", "ALTER TABLE memories ADD COLUMN updated_at INTEGER"),
        ("superseded_by", "ALTER TABLE memories ADD COLUMN superseded_by TEXT"),
        ("content_hash", "ALTER TABLE memories ADD COLUMN content_hash TEXT"),
    ] {
            Self::add_column_if_missing(conn, column_name, alter_sql)?;
        }
        Ok(())
    }

    /// Fill `content_hash` for rows without one (`recompute_all`: for every
    /// row), in rowid-ordered batches so memory use stays bounded on large
    /// stores. A no-op once every row has a hash and `recompute_all` is off.
    fn backfill_content_hashes(conn: &Connection, recompute_all: bool) -> Result<(), MemoryError> {
        let mut select = conn.prepare(
            "SELECT rowid, content FROM memories
             WHERE rowid > ?1 AND (?2 OR content_hash IS NULL)
             ORDER BY rowid LIMIT ?3",
        )?;
        let mut update = conn.prepare("UPDATE memories SET content_hash = ?2 WHERE rowid = ?1")?;
        let mut after = i64::MIN;
        loop {
            let batch = select
                .query_map(params![after, recompute_all, CONTENT_HASH_BACKFILL_BATCH], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?))
                })?
                .collect::<Result<Vec<_>, _>>()?;
            let Some(&(last, _)) = batch.last() else {
                return Ok(());
            };
            for (rowid, content) in batch {
                update.execute(params![rowid, content_hash(&content)])?;
            }
            after = last;
        }
    }

    fn add_column_if_missing(
        conn: &Connection,
        column_name: &str,
        alter_sql: &str,
    ) -> Result<(), MemoryError> {
        let mut statement = conn.prepare("PRAGMA table_info(memories)")?;
        let columns = statement.query_map([], |row| row.get::<_, String>(1))?;
        for column in columns {
            if column? == column_name {
                return Ok(());
            }
        }
        drop(statement);
        conn.execute(alter_sql, [])?;
        Ok(())
    }
}

fn sanitize_vector_error(error: &str) -> String {
    let first_line = error.lines().next().unwrap_or("vector indexing failed");
    first_line.chars().take(512).collect()
}

fn map_fts_match_error(error: impl Into<MemoryError>) -> MemoryError {
    let error = error.into();
    if let MemoryError::Store(rusqlite::Error::SqliteFailure(_, Some(message))) = &error {
        if message.contains("fts5: syntax error") || message.contains("unterminated string") {
            return MemoryError::Config("invalid FTS5 search query; use plain words without operators".to_owned());
        }
    }
    error
}

/// What an FTS5 query is built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FtsMode {
    /// Automatic retrieval: drops one-character tokens and English
    /// stopwords so incidental common words never match.
    Retrieval,
    /// Administrator search: keeps every token the administrator typed.
    AdminSearch,
}

/// A bounded, quoted FTS5 MATCH expression and the distinct terms in it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FtsQuery {
    /// Quoted terms joined with ` OR `; at most [`MAX_FTS_EXPRESSION_BYTES`].
    expression: String,
    /// Distinct terms in input order (first spelling kept), at most
    /// [`MAX_FTS_QUERY_TERMS`].
    terms: Vec<String>,
}

/// Builds a bounded FTS5 query from untrusted text.
///
/// Tokens are split on whitespace, trimmed of non-alphanumeric edges,
/// deduplicated case-insensitively in order and quoted, so operators and
/// punctuation stay literal. Building stops at [`MAX_FTS_QUERY_TERMS`]
/// terms; a term that would push the expression past
/// [`MAX_FTS_EXPRESSION_BYTES`] is skipped. Work is linear in the input.
fn fts_query_from_user_text(query: &str, mode: FtsMode) -> Option<FtsQuery> {
    let mut terms: Vec<String> = Vec::new();
    let mut folded_terms: Vec<String> = Vec::new();
    let mut expression = String::new();
    for token in query.split_whitespace() {
        if terms.len() == MAX_FTS_QUERY_TERMS {
            break;
        }
        let token = token.trim_matches(|character: char| !character.is_alphanumeric());
        if token.is_empty() {
            continue;
        }
        let folded = token.to_lowercase();
        if mode == FtsMode::Retrieval && (token.chars().nth(1).is_none() || is_stopword(&folded)) {
            continue;
        }
        if folded_terms.contains(&folded) {
            continue;
        }
        let quoted = quote_fts_term(token);
        let separator = if expression.is_empty() { "" } else { " OR " };
        if expression.len() + separator.len() + quoted.len() > MAX_FTS_EXPRESSION_BYTES {
            continue;
        }
        expression.push_str(separator);
        expression.push_str(&quoted);
        terms.push(token.to_owned());
        folded_terms.push(folded);
    }
    (!terms.is_empty()).then_some(FtsQuery { expression, terms })
}

fn quote_fts_term(term: &str) -> String {
    format!("\"{}\"", term.replace('"', "\"\""))
}

/// Common English words that carry no topic (lowercase, sorted for binary
/// search). Retrieval queries drop them.
const ENGLISH_STOPWORDS: &[&str] = &[
    "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any",
    "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "can't", "cannot", "could", "couldn't", "did",
    "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during", "each", "else",
    "even", "ever", "every", "few", "for", "from", "further", "get", "gets", "got", "had",
    "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he's", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "however", "i'd", "i'll", "i'm",
    "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "just",
    "let", "let's", "like", "may", "me", "might", "more", "most", "much", "must", "my",
    "myself", "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or", "other",
    "our", "ours", "ourselves", "out", "over", "own", "please", "same", "shall", "she",
    "she's", "should", "shouldn't", "so", "some", "such", "than", "thank", "thanks", "that",
    "that's", "the", "their", "theirs", "them", "themselves", "then", "there", "there's",
    "these", "they", "they're", "this", "those", "through", "to", "too", "under", "until",
    "up", "upon", "us", "very", "was", "wasn't", "we", "we're", "were", "weren't", "what",
    "what's", "when", "where", "which", "while", "who", "whom", "why", "will", "with",
    "won't", "would", "wouldn't", "yes", "yet", "you", "you'd", "you'll", "you're",
    "you've", "your", "yours", "yourself", "yourselves",
];

fn is_stopword(folded: &str) -> bool {
    let normalized = folded.replace('\u{2019}', "'");
    ENGLISH_STOPWORDS.binary_search(&normalized.as_str()).is_ok()
}

/// Number of distinct query terms each candidate row matched.
///
/// One FTS5 MATCH per term, restricted to the candidate rowids, so the
/// count uses exactly the tokenizer that produced the candidates. Bounded
/// by [`MAX_FTS_QUERY_TERMS`] queries over at most one candidate page.
fn matched_term_counts(
    conn: &Connection,
    terms: &[String],
    rowids: &[i64],
) -> Result<HashMap<i64, usize>, MemoryError> {
    let mut counts = HashMap::with_capacity(rowids.len());
    if rowids.is_empty() {
        return Ok(counts);
    }
    let placeholders = (2..rowids.len() + 2)
        .map(|index| format!("?{index}"))
        .collect::<Vec<_>>()
        .join(",");
    let mut statement = conn.prepare(&format!(
        "SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?1 AND rowid IN ({placeholders})"
    ))?;
    for term in terms {
        let values = std::iter::once(SqlValue::Text(quote_fts_term(term)))
            .chain(rowids.iter().map(|rowid| SqlValue::Integer(*rowid)))
            .collect::<Vec<_>>();
        let matched = statement
            .query_map(rusqlite::params_from_iter(values), |row| row.get::<_, i64>(0))
            .map_err(map_fts_match_error)?;
        for rowid in matched {
            *counts.entry(rowid?).or_insert(0) += 1;
        }
    }
    Ok(counts)
}

/// Lowercase hex SHA-256 of the trimmed content, stored as `content_hash`.
pub(crate) fn content_hash(content: &str) -> String {
    use std::fmt::Write;

    let digest = Sha256::digest(content.trim().as_bytes());
    let mut hash = String::with_capacity(digest.len() * 2);
    for byte in digest {
        write!(&mut hash, "{byte:02x}").expect("writing to a String cannot fail");
    }
    hash
}

fn find_duplicate_in(
    conn: &Connection,
    namespace: &str,
    content: &str,
) -> Result<Option<MemoryEntry>, MemoryError> {
    let needle = content.trim();
    let mut statement = conn.prepare_cached(FIND_DUPLICATE_SQL)?;
    let mut rows = statement.query(params![namespace, content_hash(content)])?;
    while let Some(row) = rows.next()? {
        let entry = memory_entry_from_row(row)?;
        if entry.content.trim() == needle {
            return Ok(Some(entry));
        }
    }
    Ok(None)
}

fn namespace_generation_in(conn: &Connection, namespace: &str) -> Result<u64, MemoryError> {
    let generation = conn
        .query_row(
            "SELECT generation FROM memory_namespace_generations WHERE namespace = ?1",
            [namespace],
            |row| row.get::<_, i64>(0),
        )
        .optional()?;
    generation.map_or(Ok(0), |generation| {
        u64::try_from(generation).map_err(store_external_error)
    })
}

/// Body of [`MemoryStore::mark_superseded`] inside `transaction`.
fn mark_superseded_in(
    transaction: &Transaction<'_>,
    ids: &[Uuid],
    superseded_by: Uuid,
) -> Result<usize, MemoryError> {
    let mut marked = 0_usize;
    let mut namespaces = BTreeSet::new();
    {
        let mut statement = transaction.prepare(
            "UPDATE memories SET superseded_by = ?2
            WHERE id = ?1 AND superseded_by IS NULL AND id <> ?2",
        )?;
        let mut namespace_statement =
            transaction.prepare("SELECT namespace FROM memories WHERE id = ?1")?;
        for id in ids {
            let changed = statement.execute(params![id.to_string(), superseded_by.to_string()])?;
            if changed != 0 {
                marked += changed;
                namespaces.insert(
                    namespace_statement.query_row([id.to_string()], |row| row.get::<_, String>(0))?,
                );
            }
        }
    }
    for namespace in &namespaces {
        bump_generation(transaction, namespace)?;
    }
    Ok(marked)
}

/// Whether the stored row of `entry` still has the snapshot's content and
/// type (and, with `require_active`, is not superseded). A missing row is
/// changed.
fn entry_unchanged(
    conn: &Connection,
    entry: &MemoryEntry,
    require_active: bool,
) -> Result<bool, MemoryError> {
    let row = conn
        .query_row(
            "SELECT content, memory_type, superseded_by IS NULL FROM memories WHERE id = ?1",
            [entry.id.to_string()],
            |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, bool>(2)?,
                ))
            },
        )
        .optional()?;
    Ok(row.is_some_and(|(content, memory_type, active)| {
        content == entry.content
            && memory_type == memory_type_as_str(entry.memory_type)
            && (active || !require_active)
    }))
}

fn bump_generation(transaction: &Transaction<'_>, namespace: &str) -> Result<(), MemoryError> {
    transaction.execute(
        "INSERT INTO memory_namespace_generations(namespace, generation) VALUES (?1, 1)
         ON CONFLICT(namespace) DO UPDATE SET generation = generation + 1",
        [namespace],
    )?;
    Ok(())
}

fn insert_entry(transaction: &Transaction<'_>, entry: &MemoryEntry) -> Result<(), MemoryError> {
    transaction.execute(
        "INSERT INTO memories (
            id, namespace, content, memory_type, relevance_score,
            created_at, last_accessed_at, access_count, source_request_id,
            updated_at, superseded_by, content_hash
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
        params![
            entry.id.to_string(),
            entry.namespace,
            entry.content,
            memory_type_as_str(entry.memory_type),
            entry.relevance_score,
            entry.created_at.timestamp(),
            entry.last_accessed_at.timestamp(),
            i64::try_from(entry.access_count).map_err(store_external_error)?,
            entry.source_request_id.map(|id| id.to_string()),
            entry.updated_at.map(|timestamp| timestamp.timestamp()),
            entry.superseded_by.map(|id| id.to_string()),
            content_hash(&entry.content),
        ],
    )?;
    Ok(())
}

/// Delete the lowest-ranked rows of `namespace` beyond `cap` and return them.
fn evict_over_capacity(
    transaction: &Transaction<'_>,
    namespace: &str,
    cap: i64,
) -> Result<Vec<EvictedEntry>, MemoryError> {
    let ids = {
        let mut statement = transaction.prepare(
            "SELECT id FROM memories
             WHERE namespace = ?1
             ORDER BY relevance_score ASC, last_accessed_at ASC,
                      created_at ASC, id ASC
             LIMIT CASE
                WHEN (SELECT count(*) FROM memories WHERE namespace = ?1) > ?2
                THEN (SELECT count(*) FROM memories WHERE namespace = ?1) - ?2
                ELSE 0
             END",
        )?;
        let ids = statement
            .query_map(params![namespace, cap], |row| row.get::<_, String>(0))?
            .collect::<Result<Vec<_>, _>>()?;
        ids
    };
    let mut evicted = Vec::with_capacity(ids.len());
    if ids.is_empty() {
        return Ok(evicted);
    }
    let mut delete = transaction.prepare("DELETE FROM memories WHERE id = ?1")?;
    for id in ids {
        if delete.execute([&id])? != 0 {
            push_evicted(&mut evicted, &id, namespace);
        }
    }
    Ok(evicted)
}

/// Record an evicted row. A stored id that is not a UUID cannot have a
/// vector point, so it is deleted without being reported.
fn push_evicted(evicted: &mut Vec<EvictedEntry>, id: &str, namespace: &str) {
    if let Ok(id) = Uuid::parse_str(id) {
        evicted.push(EvictedEntry {
            id,
            namespace: namespace.to_owned(),
        });
    }
}

/// Size of the `-wal` or `-shm` sidecar of `db_path`; `0` when it is absent
/// or unreadable, so statistics never fail on a sidecar.
fn sidecar_size_bytes(db_path: &Path, suffix: &str) -> u64 {
    let mut sidecar = db_path.as_os_str().to_os_string();
    sidecar.push(suffix);
    match std::fs::metadata(&sidecar) {
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(error) => {
            tracing::debug!(
                sidecar = suffix,
                error_kind = ?error.kind(),
                "memory store sidecar size unavailable; counting 0 bytes"
            );
            0
        }
    }
}

fn validate_content(content: &str) -> Result<(), MemoryError> {
    let length = content.chars().count();
    if length < MIN_MEMORY_CHARS {
        return Err(MemoryError::ContentTooShort {
            length,
            min: MIN_MEMORY_CHARS,
        });
    }
    if length > MAX_MEMORY_CHARS {
        return Err(MemoryError::ContentTooLong {
            length,
            max: MAX_MEMORY_CHARS,
        });
    }
    Ok(())
}

fn validate_entry(entry: &MemoryEntry) -> Result<(), MemoryError> {
    validate_content(&entry.content)?;
    validate_namespace(&entry.namespace)?;
    if !entry.relevance_score.is_finite() || !(0.0..=1.0).contains(&entry.relevance_score) {
        return Err(MemoryError::Config(
            "relevance_score must be finite and between 0.0 and 1.0".to_string(),
        ));
    }
    i64::try_from(entry.access_count).map_err(store_external_error)?;
    Ok(())
}

fn validate_namespace(namespace: &str) -> Result<(), MemoryError> {
    if !is_valid_namespace(namespace) {
        return Err(MemoryError::Config(
            "namespace must use safe non-empty ASCII segments separated by '::' and contain at most 256 characters".to_string(),
        ));
    }
    Ok(())
}

fn memory_entry_from_row(row: &Row<'_>) -> rusqlite::Result<MemoryEntry> {
    let id = uuid_from_db(row.get(0)?, 0)?;
    let memory_type = memory_type_from_db(&row.get::<_, String>(3)?, 3)?;
    let relevance_score: f64 = row.get(4)?;
    if !relevance_score.is_finite() || !(0.0..=1.0).contains(&relevance_score) {
        return Err(invalid_stored_value(4, "invalid relevance_score"));
    }
    let source_request_id = row
        .get::<_, Option<String>>(8)?
        .map(|value| uuid_from_db(value, 8))
        .transpose()?;
    let superseded_by = row
        .get::<_, Option<String>>(10)?
        .map(|value| uuid_from_db(value, 10))
        .transpose()?;
    Ok(MemoryEntry {
        id,
        namespace: row.get(1)?,
        content: row.get(2)?,
        memory_type,
        relevance_score,
        created_at: timestamp_from_db(row.get(5)?, 5)?,
        last_accessed_at: timestamp_from_db(row.get(6)?, 6)?,
        access_count: checked_db_u64(row.get(7)?, 7)?,
        source_request_id,
        updated_at: optional_timestamp_from_db(row.get(9)?, 9)?,
        superseded_by,
    })
}

fn memory_type_as_str(memory_type: MemoryType) -> &'static str {
    match memory_type {
        MemoryType::Preference => "preference",
        MemoryType::Fact => "fact",
        MemoryType::Context => "context",
        MemoryType::Decision => "decision",
    }
}

fn memory_type_from_db(value: &str, column: usize) -> rusqlite::Result<MemoryType> {
    match value {
        "preference" => Ok(MemoryType::Preference),
        "fact" => Ok(MemoryType::Fact),
        "context" => Ok(MemoryType::Context),
        "decision" => Ok(MemoryType::Decision),
        _ => Err(invalid_stored_value(column, "invalid memory_type")),
    }
}

fn uuid_from_db(value: String, column: usize) -> rusqlite::Result<Uuid> {
    Uuid::parse_str(&value).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(
            column,
            rusqlite::types::Type::Text,
            Box::new(error),
        )
    })
}

fn timestamp_from_db(value: i64, column: usize) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::<Utc>::from_timestamp(value, 0)
        .ok_or_else(|| invalid_stored_value(column, "timestamp is outside the supported range"))
}

fn optional_timestamp_from_db(
    value: Option<i64>,
    column: usize,
) -> rusqlite::Result<Option<DateTime<Utc>>> {
    value
        .map(|value| timestamp_from_db(value, column))
        .transpose()
}

fn checked_db_u64(value: i64, column: usize) -> rusqlite::Result<u64> {
    u64::try_from(value).map_err(|_| invalid_stored_value(column, "negative unsigned value"))
}

fn invalid_stored_value(column: usize, message: &'static str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(
        column,
        rusqlite::types::Type::Text,
        Box::new(InvalidStoredValue(message)),
    )
}

fn query_u64<P: rusqlite::Params>(
    conn: &Connection,
    sql: &str,
    params: P,
) -> Result<u64, MemoryError> {
    let value: i64 = conn.query_row(sql, params, |row| row.get(0))?;
    u64::try_from(value).map_err(store_external_error)
}

fn metadata_timestamp(conn: &Connection, key: &str) -> Result<Option<DateTime<Utc>>, MemoryError> {
    let value = conn
        .query_row(
            "SELECT value FROM memory_metadata WHERE key = ?1",
            [key],
            |row| row.get::<_, String>(0),
        )
        .optional()?;
    value
        .map(|value| {
            let seconds = value.parse::<i64>().map_err(store_external_error)?;
            DateTime::<Utc>::from_timestamp(seconds, 0).ok_or_else(|| {
                store_external_error(InvalidStoredValue("invalid metadata timestamp"))
            })
        })
        .transpose()
}

#[derive(Debug)]
struct ConnectionPoisoned(&'static str);

impl fmt::Display for ConnectionPoisoned {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for ConnectionPoisoned {}

#[derive(Debug)]
struct InvalidStoredValue(&'static str);

impl fmt::Display for InvalidStoredValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for InvalidStoredValue {}

#[derive(Debug)]
struct NumericOverflow;

impl fmt::Display for NumericOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("numeric overflow")
    }
}

impl std::error::Error for NumericOverflow {}

fn store_external_error(error: impl std::error::Error + Send + Sync + 'static) -> MemoryError {
    rusqlite::Error::ToSqlConversionFailure(Box::new(error)).into()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use tempfile::tempdir;

    use super::*;

    fn in_memory_store() -> MemoryStore {
        MemoryStore::new(Path::new(":memory:")).expect("in-memory memory store should initialize")
    }

    fn at(seconds: i64) -> DateTime<Utc> {
        DateTime::<Utc>::from_timestamp(seconds, 0).unwrap()
    }

    fn entry(id: u128, namespace: &str, content: &str) -> MemoryEntry {
        MemoryEntry {
            id: Uuid::from_u128(id),
            namespace: namespace.to_string(),
            content: content.to_string(),
            memory_type: MemoryType::Fact,
            relevance_score: 0.5,
            created_at: at(1_700_000_000 + id as i64),
            last_accessed_at: at(1_700_000_100 + id as i64),
            access_count: id as u64,
            source_request_id: Some(Uuid::from_u128(id + 100)),
            updated_at: None,
            superseded_by: None,
        }
    }

    fn schema_objects(store: &MemoryStore, object_type: &str) -> BTreeSet<String> {
        let conn = store.connection().unwrap();
        let mut statement = conn
            .prepare("SELECT name FROM sqlite_master WHERE type = ?1")
            .unwrap();
        statement
            .query_map([object_type], |row| row.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// `(id, content_hash)` of every row, ordered by id.
    fn stored_hashes(store: &MemoryStore) -> Vec<(String, Option<String>)> {
        let conn = store.connection().unwrap();
        let mut statement = conn
            .prepare("SELECT id, content_hash FROM memories ORDER BY id ASC")
            .unwrap();
        statement
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn store_from_connection(conn: Connection) -> MemoryStore {
        MemoryStore {
            conn: Arc::new(Mutex::new(conn)),
            db_path: None,
            metrics: Arc::new(MemoryMetrics::new()),
        }
    }

    fn checked(cap: usize, expected_generation: Option<u64>, skip_duplicates: bool) -> StoreOptions {
        StoreOptions {
            max_memories_per_namespace: cap,
            expected_generation,
            skip_duplicates,
        }
    }

    fn new_entry(namespace: &str, content: &str) -> NewMemoryEntry {
        NewMemoryEntry {
            namespace: namespace.to_owned(),
            content: content.to_owned(),
            memory_type: MemoryType::Fact,
            source_request_id: None,
        }
    }

    /// A v4 database: the tables and columns `initialize_schema` created
    /// before v5, with the FTS table, its insert trigger and two indexes.
    const V4_SCHEMA_FIXTURE: &str = "CREATE TABLE memories (
            id TEXT PRIMARY KEY,
            namespace TEXT NOT NULL CHECK(length(namespace) BETWEEN 1 AND 256),
            content TEXT NOT NULL CHECK(length(content) BETWEEN 1 AND 4096),
            memory_type TEXT NOT NULL
            CHECK(memory_type IN ('preference', 'fact', 'context', 'decision')),
            relevance_score REAL NOT NULL DEFAULT 1.0
            CHECK(relevance_score >= 0.0 AND relevance_score <= 1.0),
            created_at INTEGER NOT NULL,
            last_accessed_at INTEGER NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0 CHECK(access_count >= 0),
            source_request_id TEXT,
            updated_at INTEGER,
            superseded_by TEXT,
            vector_index_status TEXT NOT NULL DEFAULT 'not_configured'
            CHECK(vector_index_status IN ('not_configured', 'pending', 'indexed', 'retry')),
            vector_retry_count INTEGER NOT NULL DEFAULT 0 CHECK(vector_retry_count >= 0),
            vector_last_attempt_at INTEGER,
            vector_next_retry_at INTEGER,
            vector_last_error TEXT
        );
        CREATE TABLE memory_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE memory_namespaces (
            namespace TEXT PRIMARY KEY,
            context_kind TEXT NOT NULL CHECK(context_kind IN ('project', 'agent', 'user')),
            display_name TEXT CHECK(display_name IS NULL OR length(display_name) BETWEEN 1 AND 64),
            client_name TEXT CHECK(client_name IS NULL OR length(client_name) BETWEEN 1 AND 64)
        );
        CREATE VIRTUAL TABLE memories_fts USING fts5(
            content, content='memories', content_rowid='rowid'
        );
        CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
        CREATE INDEX idx_memories_namespace ON memories(namespace);
        CREATE INDEX idx_memories_namespace_score
            ON memories(namespace, relevance_score DESC, id);
        INSERT INTO memories (
            id, namespace, content, memory_type, relevance_score,
            created_at, last_accessed_at, access_count, source_request_id,
            updated_at, superseded_by
        ) VALUES
            ('00000000-0000-0000-0000-000000000001', 'user::v4',
             'active legacy wording', 'fact', 1.0, 1700000000, 1700000000, 0, NULL,
             1700000500, NULL),
            ('00000000-0000-0000-0000-000000000002', 'user::v4',
             '  superseded legacy wording  ', 'fact', 0.5, 1700000001, 1700000001, 2, NULL,
             NULL, '00000000-0000-0000-0000-000000000001'),
            ('00000000-0000-0000-0000-000000000003', 'user::v4::project::abc',
             'project legacy wording', 'decision', 0.7, 1700000002, 1700000002, 0, NULL,
             NULL, NULL);
        PRAGMA user_version = 4;";

    fn fts_count(store: &MemoryStore, query: &str) -> i64 {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH ?1",
                [query],
                |row| row.get(0),
            )
            .unwrap()
    }

    #[test]
    fn creates_schema_and_database_file() {
        let temp = tempdir().unwrap();
        let path = temp.path().join("nested/memory.db");
        let store = MemoryStore::new(&path).unwrap();
        assert!(path.is_file());
        assert!(schema_objects(&store, "table").contains("memories_fts"));
        assert!(schema_objects(&store, "table").contains("memory_metadata"));
        assert_eq!(
            store
                .connection()
                .unwrap()
                .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
                .unwrap(),
            SCHEMA_VERSION
        );
    }

    #[test]
    fn complete_crud_round_trip() {
        let store = in_memory_store();
        let expected = entry(1, "user::one", "remember this exact fact");
        assert_eq!(store.store_entry(expected.clone(), None).unwrap(), expected);
        assert_eq!(
            store.get_entry_by_id(expected.id).unwrap(),
            Some(expected.clone())
        );
        assert_eq!(store.namespace_count("user::one").unwrap(), 1);
        assert!(store.delete_entry(expected.id).unwrap());
        assert!(!store.delete_entry(expected.id).unwrap());
        assert_eq!(store.get_entry_by_id(expected.id).unwrap(), None);

        let created = store
            .store_entry(
                NewMemoryEntry {
                    namespace: "user::one".to_string(),
                    content: "created from input".to_string(),
                    memory_type: MemoryType::Decision,
                    source_request_id: None,
                },
                None,
            )
            .unwrap();
        assert_eq!(created.relevance_score, 1.0);
        assert_eq!(created.access_count, 0);
    }

    #[test]
    fn validates_unicode_boundaries_and_numeric_fields() {
        let store = in_memory_store();
        store
            .store_entry(entry(1, "unicode", "界界界界界"), None)
            .unwrap();
        store
            .store_entry(entry(2, &"a".repeat(256), &"界".repeat(4_096)), None)
            .unwrap();
        assert!(matches!(
            store.store_entry(entry(3, "界", "界界界界"), None),
            Err(MemoryError::ContentTooShort { length: 4, .. })
        ));
        assert!(matches!(
            store.store_entry(entry(4, "界", &"界".repeat(4_097)), None),
            Err(MemoryError::ContentTooLong { length: 4_097, .. })
        ));
        assert!(store
            .store_entry(entry(5, "", "valid content"), None)
            .is_err());
        assert!(store
            .store_entry(entry(6, &"界".repeat(257), "valid content"), None)
            .is_err());
        for relevance in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let mut invalid = entry(7, "user::one", "valid content");
            invalid.relevance_score = relevance;
            assert!(store.store_entry(invalid, None).is_err());
        }
    }

    #[test]
    fn preserves_exact_namespace_isolation_and_delimiters() {
        let store = in_memory_store();
        for (id, namespace) in [
            (1, "user::alpha"),
            (2, "user::alpha-other"),
            (3, "user::alpha::project::x"),
        ] {
            store
                .store_entry(entry(id, namespace, "same valid content"), None)
                .unwrap();
        }
        assert_eq!(store.namespace_count("user::alpha").unwrap(), 1);
        assert_eq!(store.namespace_count("user::alpha-other").unwrap(), 1);
        assert_eq!(store.delete_namespace("user::alpha").unwrap(), 1);
        assert_eq!(store.namespace_count("user::alpha-other").unwrap(), 1);
        assert_eq!(store.namespace_count("user::alpha::project::x").unwrap(), 1);
    }

    #[test]
    fn paginates_with_total_and_caps_limit() {
        let store = in_memory_store();
        for id in 1..=5 {
            store
                .store_entry(entry(id, "paged", &format!("content number {id}")), None)
                .unwrap();
        }
        let page = store.list_entries("paged", 2, 1).unwrap();
        assert_eq!(page.total_count, 5);
        assert_eq!(page.entries.len(), 2);
        assert_eq!(page.limit, 2);
        assert_eq!(page.offset, 1);
        assert_eq!(store.list_entries("paged", 1_000, 0).unwrap().limit, 200);
    }

    #[test]
    fn finds_trimmed_duplicate_only_in_exact_namespace() {
        let store = in_memory_store();
        let expected = entry(1, "exact", "  Unicode duplicate 界  ");
        store.store_entry(expected.clone(), None).unwrap();
        store
            .store_entry(entry(2, "other", "Unicode duplicate 界"), None)
            .unwrap();
        assert_eq!(
            store
                .find_duplicate("exact", "\nUnicode duplicate 界\t")
                .unwrap(),
            Some(expected)
        );
        assert_eq!(
            store
                .find_duplicate("missing", "Unicode duplicate 界")
                .unwrap(),
            None
        );
    }

    #[test]
    fn access_update_is_transactional_and_caps_boost() {
        let store = in_memory_store();
        let mut first = entry(1, "access", "first valid content");
        first.relevance_score = 0.95;
        let second = entry(2, "access", "second valid content");
        store.store_entry(first.clone(), None).unwrap();
        store.store_entry(second.clone(), None).unwrap();
        let accessed_at = at(1_800_000_000);
        assert_eq!(
            store
                .update_access_metadata(&[first.id, second.id, Uuid::from_u128(99)], accessed_at)
                .unwrap(),
            2
        );
        let first = store.get_entry_by_id(first.id).unwrap().unwrap();
        assert_eq!(first.access_count, 2);
        assert_eq!(first.last_accessed_at, accessed_at);
        assert_eq!(first.relevance_score, 1.0);
    }

    #[test]
    fn eviction_uses_all_deterministic_ties() {
        let store = in_memory_store();
        for id in [4, 3, 2, 1] {
            let mut tied = entry(id, "ties", &format!("tie content {id}"));
            tied.relevance_score = 0.5;
            tied.created_at = at(100);
            tied.last_accessed_at = at(100);
            store.store_entry(tied, Some(3)).unwrap();
        }
        assert_eq!(store.namespace_count("ties").unwrap(), 3);
        assert_eq!(store.get_entry_by_id(Uuid::from_u128(1)).unwrap(), None);
        assert!(store.get_entry_by_id(Uuid::from_u128(2)).unwrap().is_some());
    }

    #[test]
    fn decay_cycle_updates_all_types_evicts_deterministically_and_records_metadata() {
        let store = in_memory_store();
        let completed_at = at(1_800_000_000);
        let cases = [
            (1, "user::one", MemoryType::Preference, 0.8, 0.792),
            (2, "user::one", MemoryType::Fact, 0.7, 0.665),
            (3, "user::one", MemoryType::Context, 0.6, 0.51),
            (4, "user::two", MemoryType::Decision, 0.5, 0.49),
        ];
        for (id, namespace, memory_type, score, _) in cases {
            let mut memory = entry(id, namespace, "valid decay content");
            memory.memory_type = memory_type;
            memory.relevance_score = score;
            store.store_entry(memory, Some(10)).unwrap();
        }

        // Every fixture row was last accessed at ~1_700_000_100, far more than
        // one 24-hour period before `completed_at`, so all four are inactive.
        let result = store
            .run_decay_cycle(2, completed_at, Duration::from_secs(86_400))
            .unwrap();
        assert_eq!(result.completed_at, completed_at);
        assert!(!result.skipped);
        assert_eq!(result.decayed_count, 4);
        assert_eq!(result.evicted_count, 1);
        assert_eq!(result.vector_retry_pending_count, 0);
        assert_eq!(
            result.namespace_evictions,
            vec![NamespaceEviction {
                namespace: "user::one".to_string(),
                evicted_count: 1,
                lowest_evicted_score: 0.51,
            }]
        );
        assert_eq!(
            result.evicted,
            vec![EvictedEntry {
                id: Uuid::from_u128(3),
                namespace: "user::one".to_string(),
            }]
        );
        assert_eq!(store.get_entry_by_id(Uuid::from_u128(3)).unwrap(), None);
        for (id, _, _, _, expected) in cases {
            if id != 3 {
                let actual = store
                    .get_entry_by_id(Uuid::from_u128(id))
                    .unwrap()
                    .unwrap()
                    .relevance_score;
                assert!((actual - expected).abs() < 1e-12);
            }
        }
        assert_eq!(store.stats().unwrap().last_decay_cycle, Some(completed_at));
    }

    #[test]
    fn pending_vector_retry_listing_is_due_and_deterministic() {
        let store = in_memory_store();
        for id in [2_u128, 1] {
            store
                .store_entry(entry(id, "user::one", "valid retry content"), None)
                .unwrap();
        }
        let conn = store.connection().unwrap();
        conn.execute(
            "UPDATE memories SET vector_index_status = 'retry', vector_retry_count = 2,
vector_last_attempt_at = 90, vector_next_retry_at = 100, vector_last_error = 'offline'
WHERE id = ?1",
            [Uuid::from_u128(2).to_string()],
        )
        .unwrap();
        conn.execute(
            "UPDATE memories SET vector_index_status = 'pending', vector_next_retry_at = 200
WHERE id = ?1",
            [Uuid::from_u128(1).to_string()],
        )
        .unwrap();
        drop(conn);

        let retries = store.list_pending_vector_retries(at(150), 50).unwrap();
        assert_eq!(retries.len(), 1);
        assert_eq!(retries[0].entry.id, Uuid::from_u128(2));
        assert_eq!(retries[0].retry_count, 2);
        assert_eq!(retries[0].last_attempt_at, Some(at(90)));
        assert_eq!(retries[0].next_retry_at, Some(at(100)));
        assert_eq!(retries[0].last_error.as_deref(), Some("offline"));
    }

    #[test]
    fn pending_vector_retry_listing_is_bounded_and_skips_superseded_rows() {
        let store = in_memory_store();
        for id in 1_u128..=4 {
            store
                .store_entry(entry(id, "user::bounded", &format!("bounded retry content {id}")), None)
                .unwrap();
        }
        store
            .connection()
            .unwrap()
            .execute("UPDATE memories SET vector_index_status = 'pending'", [])
            .unwrap();
        store
            .mark_superseded(&[Uuid::from_u128(1)], Uuid::from_u128(4))
            .unwrap();

        let ids = |retries: Vec<VectorRetryCandidate>| {
            retries.into_iter().map(|retry| retry.entry.id).collect::<Vec<_>>()
        };
        assert_eq!(
            ids(store.list_pending_vector_retries(at(150), 50).unwrap()),
            vec![Uuid::from_u128(2), Uuid::from_u128(3), Uuid::from_u128(4)]
        );
        assert_eq!(
            ids(store.list_pending_vector_retries(at(150), 2).unwrap()),
            vec![Uuid::from_u128(2), Uuid::from_u128(3)]
        );
    }

    #[test]
    fn mark_vector_pending_keeps_an_existing_retry_deadline() {
        let store = in_memory_store();
        for id in [1_u128, 2, 3] {
            store
                .store_entry(entry(id, "user::deadline", &format!("deadline content {id}")), None)
                .unwrap();
        }
        store
            .mark_vector_retry(Uuid::from_u128(1), at(100), at(400), "offline")
            .unwrap();
        store
            .mark_vector_indexed_if_current(
                Uuid::from_u128(2),
                Some(&content_hash("deadline content 2")),
                at(100),
            )
            .unwrap();
        let state = |id: u128| {
            store
                .connection()
                .unwrap()
                .query_row(
                    "SELECT vector_index_status, vector_next_retry_at, vector_retry_count
                     FROM memories WHERE id = ?1",
                    [Uuid::from_u128(id).to_string()],
                    |row| Ok((row.get::<_, String>(0)?, row.get::<_, Option<i64>>(1)?, row.get::<_, i64>(2)?)),
                )
                .unwrap()
        };

        assert!(!store.mark_vector_pending(Uuid::from_u128(1)).unwrap());
        assert_eq!(state(1), ("retry".to_owned(), Some(400), 1));
        assert!(store.mark_vector_pending(Uuid::from_u128(2)).unwrap());
        assert_eq!(state(2).0, "pending");
        assert!(store.mark_vector_pending(Uuid::from_u128(3)).unwrap());
        assert_eq!(state(3).0, "pending");
        // Already pending: unchanged.
        assert!(!store.mark_vector_pending(Uuid::from_u128(3)).unwrap());
    }

    #[test]
    fn edits_requeue_indexed_rows_and_stale_index_marks_are_refused() {
        let store = in_memory_store();
        let id = Uuid::from_u128(7);
        store
            .store_entry(entry(7, "user::edit-vector", "original vector content"), None)
            .unwrap();
        let original_hash = content_hash("original vector content");
        assert!(store
            .mark_vector_indexed_if_current(id, Some(&original_hash), at(100))
            .unwrap());
        assert_eq!(store.vector_status(id).unwrap().unwrap().0, "indexed");

        store
            .update_entry(id, "edited vector content now", "fact")
            .unwrap()
            .unwrap();
        let target = store.vector_index_target(id).unwrap().unwrap();
        assert_eq!(target.status, "pending");
        assert_eq!(target.content_hash, Some(content_hash("edited vector content now")));
        // An index job that upserted the old content cannot mark the row indexed.
        assert!(!store
            .mark_vector_indexed_if_current(id, Some(&original_hash), at(200))
            .unwrap());
        assert_eq!(store.vector_status(id).unwrap().unwrap().0, "pending");
    }

    #[test]
    fn pending_vector_deletes_keep_attempts_and_back_off() {
        let store = in_memory_store();
        let key = Uuid::from_u128(9).to_string();
        store.queue_vector_delete(&key, "user::gone", at(100)).unwrap();
        // Queueing again keeps the row as it is.
        store.queue_vector_delete(&key, "user::gone", at(500)).unwrap();
        assert_eq!(store.vector_delete_attempts(&key).unwrap(), 0);
        assert_eq!(
            store.list_due_vector_deletes(at(100), 50).unwrap(),
            vec![PendingVectorDelete {
                key: key.clone(),
                namespace: "user::gone".to_owned(),
                attempts: 0,
            }]
        );

        store
            .record_vector_delete_failure(&key, "user::gone", at(300), "qdrant offline")
            .unwrap();
        assert_eq!(store.vector_delete_attempts(&key).unwrap(), 1);
        assert!(store.list_due_vector_deletes(at(299), 50).unwrap().is_empty());
        assert_eq!(store.list_due_vector_deletes(at(300), 50).unwrap().len(), 1);

        store.clear_vector_delete(&key).unwrap();
        assert!(store.list_due_vector_deletes(at(10_000), 50).unwrap().is_empty());
        assert_eq!(store.vector_delete_attempts(&key).unwrap(), 0);
    }

    #[test]
    fn stats_and_projects_include_decay_and_file_size() {
        let temp = tempdir().unwrap();
        let store = MemoryStore::new(&temp.path().join("memory.db")).unwrap();
        store
            .store_entry(
                entry(1, "user::a::project::hash", "project valid content"),
                None,
            )
            .unwrap();
        store
            .store_entry(
                entry(2, "user::a::agent::hash", "agent valid content"),
                None,
            )
            .unwrap();
        let decay = at(1_900_000_000);
        store.record_decay_cycle(decay).unwrap();
        let stats = store.stats().unwrap();
        assert_eq!(stats.total_count, 2);
        assert_eq!(stats.memories_per_namespace.len(), 2);
        assert_eq!(stats.average_relevance_score, 0.5);
        assert!(stats.storage_size_bytes.unwrap() > 0);
        assert_eq!(stats.last_decay_cycle, Some(decay));
        let namespaces = store.list_namespaces().unwrap();
        assert_eq!(namespaces.len(), 2);
        assert_eq!(namespaces[0].context_kind, "agent");
        assert_eq!(namespaces[1].context_kind, "project");
        assert_eq!(namespaces[1].entry_count, 1);
        assert_eq!(namespaces[1].last_activity, at(1_700_000_101));
    }

    #[test]
    fn invalid_stored_values_return_memory_errors() {
        let store = in_memory_store();
        let id = Uuid::from_u128(1);
        store
            .connection()
            .unwrap()
            .execute(
                "INSERT INTO memories (
                    id, namespace, content, memory_type, relevance_score,
                    created_at, last_accessed_at, access_count, source_request_id
                 ) VALUES (?1, 'raw', 'valid raw content', 'fact', 0.5, 0, 0, 0, NULL)",
                [id.to_string()],
            )
            .unwrap();
        store
            .connection()
            .unwrap()
            .execute("PRAGMA ignore_check_constraints = ON", [])
            .unwrap();
        store
            .connection()
            .unwrap()
            .execute(
                "UPDATE memories SET memory_type = 'corrupt' WHERE id = ?1",
                [id.to_string()],
            )
            .unwrap();
        assert!(matches!(
            store.get_entry_by_id(id),
            Err(MemoryError::Store(_))
        ));

        store
            .connection()
            .unwrap()
            .execute(
                "UPDATE memories SET memory_type = 'fact', id = 'not-a-uuid'",
                [],
            )
            .unwrap();
        assert!(matches!(
            store.list_entries("raw", 50, 0),
            Err(MemoryError::Store(_))
        ));
    }

    #[test]
    fn retrieval_ranks_normalized_fts_relevance_descending() {
        let store = in_memory_store();
        let now = Utc::now();
        let mut exact = entry(1, "user::rank", "rust sqlite indexing");
        exact.relevance_score = 1.0;
        exact.last_accessed_at = now;
        let mut partial = entry(2, "user::rank", "rust general notes");
        partial.relevance_score = 1.0;
        partial.last_accessed_at = now;
        store.store_entry(exact.clone(), None).unwrap();
        store.store_entry(partial, None).unwrap();
        let results = store
            .retrieve("user::rank", None, "rust sqlite", Some(0.0))
            .unwrap();
        assert_eq!(results[0].entry.id, exact.id);
        assert!(results[0].final_score > results[1].final_score);
        assert!(results.iter().all(|result| result.final_score.is_finite()));
    }

    #[test]
    fn retrieval_uses_exact_dual_scope_isolation() {
        let store = in_memory_store();
        for (id, namespace) in [
            (1, "user::alpha"),
            (2, "user::alpha::project::one"),
            (3, "user::alpha-other"),
            (4, "user::alpha::project::one-extra"),
        ] {
            let mut saved = entry(id, namespace, &format!("isolated retrieval item {id}"));
            saved.relevance_score = 1.0;
            saved.last_accessed_at = Utc::now();
            store.store_entry(saved, None).unwrap();
        }
        let results = store
            .retrieve(
                "user::alpha",
                Some("user::alpha::project::one"),
                "isolated retrieval",
                Some(0.0),
            )
            .unwrap();
        assert_eq!(results.len(), 2);
        assert!(results.iter().all(|result| {
            result.entry.namespace == "user::alpha"
                || result.entry.namespace == "user::alpha::project::one"
        }));
    }

    #[test]
    fn retrieval_deduplicates_trimmed_content_in_favor_of_context() {
        let store = in_memory_store();
        let now = Utc::now();
        let mut user = entry(1, "user::dupe", " shared searchable memory ");
        user.relevance_score = 1.0;
        user.last_accessed_at = now;
        let mut context = entry(2, "user::dupe::project::ctx", "shared searchable memory\n");
        context.relevance_score = 0.5;
        context.last_accessed_at = now;
        store.store_entry(user, None).unwrap();
        store.store_entry(context.clone(), None).unwrap();
        let results = store
            .retrieve(
                "user::dupe",
                Some("user::dupe::project::ctx"),
                "shared searchable",
                Some(0.0),
            )
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].entry.id, context.id);
    }

    #[test]
    fn retrieval_filters_threshold_and_caps_total_candidates() {
        let store = in_memory_store();
        for id in 1..=60 {
            let mut saved = entry(id, "user::cap", &format!("capped searchable memory {id}"));
            saved.relevance_score = 1.0;
            saved.last_accessed_at = Utc::now();
            store.store_entry(saved, None).unwrap();
        }
        // Every row has four tokens and matches both terms once, so all share
        // the best bm25: relative lexical relevance 1.0, coverage 2/2.
        // No candidate can exceed the best match, so a threshold above 1.0
        // admits nothing.
        assert!(store
            .retrieve("user::cap", None, "capped searchable", Some(2.0))
            .unwrap()
            .is_empty());
        for threshold in [None, Some(0.0), Some(1.0)] {
            let results = store
                .retrieve("user::cap", None, "capped searchable", threshold)
                .unwrap();
            assert_eq!(results.len(), MAX_RETRIEVAL_CANDIDATES, "{threshold:?}");
            assert!(results.iter().all(|result| result.lexical_score == 1.0));
            assert!(results.iter().all(|result| result.vector_score == 0.0));
            assert!(results
                .windows(2)
                .all(|pair| pair[0].final_score >= pair[1].final_score));
        }
    }

    #[test]
    fn retrieval_threshold_drops_weak_relative_matches() {
        let store = in_memory_store();
        let now = Utc::now();
        let mut strong = entry(1, "user::weak", "kubernetes ingress controller timeout");
        strong.relevance_score = 1.0;
        strong.last_accessed_at = now;
        // 16 tokens, matching only "ingress".
        let mut weak = entry(
            2,
            "user::weak",
            "notes about ingress plus many unrelated words padding the content considerably for length here today friends",
        );
        weak.relevance_score = 1.0;
        weak.last_accessed_at = now;
        store.store_entry(strong.clone(), None).unwrap();
        store.store_entry(weak.clone(), None).unwrap();
        let query = "kubernetes ingress controller timeout";

        // With two rows every term's FTS5 IDF clamps to 1e-6, so bm25 is the
        // length-normalized term frequency: avgdl = (4 + 16) / 2 = 10.
        // Strong: 4 × 2.2 / (1 + 1.2 × (0.25 + 0.75 × 0.4)) = 4 × 1.3253.
        // Weak:   1 × 2.2 / (1 + 1.2 × (0.25 + 0.75 × 1.6)) = 0.8029.
        // Relative lexical relevance of the weak row: 0.8029 / 5.3012 ≈ 0.151.
        let default = store.retrieve("user::weak", None, query, None).unwrap();
        assert_eq!(
            default.iter().map(|result| result.entry.id).collect::<Vec<_>>(),
            vec![strong.id]
        );
        let permissive = store.retrieve("user::weak", None, query, Some(0.1)).unwrap();
        assert_eq!(
            permissive.iter().map(|result| result.entry.id).collect::<Vec<_>>(),
            vec![strong.id, weak.id]
        );
        let expected_relative = 0.8029 / 5.3012;
        let expected_weak = expected_relative * (0.5 + 0.5 * 0.25);
        assert!(
            (permissive[1].lexical_score - expected_weak).abs() < 0.002,
            "{}",
            permissive[1].lexical_score
        );
        assert_eq!(permissive[0].lexical_score, 1.0);
    }

    #[test]
    fn strong_matches_outrank_incidental_ones_and_stopwords_never_match() {
        let store = in_memory_store();
        let now = Utc::now();
        let fixtures = [
            (1, "The staging deployment uses blue green rollout on kubernetes"),
            (2, "Lunch order for the team: deployment of pizza happens Friday"),
            (3, "The cat sleeps on the sofa all afternoon"),
        ];
        for (id, content) in fixtures {
            let mut saved = entry(id, "user::rank-fixture", content);
            saved.relevance_score = 1.0;
            saved.last_accessed_at = now;
            store.store_entry(saved, None).unwrap();
        }
        let query = "how do we roll out the kubernetes staging deployment";
        // Retrieval terms: roll, kubernetes, staging, deployment ("how", "do",
        // "we", "out", "the" are stopwords). Row 1 matches three terms whose
        // IDF is log((3 - 1 + 0.5) / 1.5) ≈ 0.51 plus "deployment" (in two
        // of three rows, IDF clamped to 1e-6); row 2 matches only
        // "deployment", so its relative bm25 is ~1e-6 and it is ineligible.
        // Row 3 shares only stopwords and never matches.
        let results = store.retrieve("user::rank-fixture", None, query, None).unwrap();
        assert_eq!(
            results.iter().map(|result| result.entry.id).collect::<Vec<_>>(),
            vec![Uuid::from_u128(1)]
        );
        let everything = store
            .retrieve("user::rank-fixture", None, query, Some(0.0))
            .unwrap();
        assert_eq!(
            everything.iter().map(|result| result.entry.id).collect::<Vec<_>>(),
            vec![Uuid::from_u128(1), Uuid::from_u128(2)]
        );
        assert!(everything[0].final_score > everything[1].final_score * 1_000.0);

        // Queries sharing only stopwords (and one-character tokens) with the
        // stored rows retrieve nothing, even with no lexical threshold.
        for stopword_query in ["the on all", "It is THE one, a b c", "what's on? and the"] {
            assert!(
                store
                    .retrieve("user::rank-fixture", None, stopword_query, Some(0.0))
                    .unwrap()
                    .is_empty(),
                "{stopword_query}"
            );
        }
    }

    #[test]
    fn strongly_relevant_memories_stay_retrievable_after_31_and_365_days() {
        let store = in_memory_store();
        let now = Utc::now();
        let cases = [
            (1, 31, "Quarterly invoices export to the finance ledger service"),
            (2, 365, "The finance ledger service rotates invoices nightly"),
            (3, 365, "Garden tomatoes need watering twice every week"),
        ];
        for (id, days, content) in cases {
            let mut saved = entry(id, "user::aging", content);
            saved.relevance_score = 1.0;
            saved.last_accessed_at = now - chrono::Duration::days(days);
            store.store_entry(saved, None).unwrap();
        }
        // Before the fix the score was rank (≈1) × recency 1 / (1 + 0.1 d)
        // against a 0.25 cutoff: 0.244 at 31 days and 0.027 at 365 days, so
        // both strong matches were unreachable.
        let results = store
            .retrieve("user::aging", None, "finance ledger invoices", None)
            .unwrap();
        let ids = results.iter().map(|result| result.entry.id).collect::<Vec<_>>();
        assert_eq!(ids.len(), 2, "{ids:?}");
        assert!(ids.contains(&Uuid::from_u128(1)));
        assert!(ids.contains(&Uuid::from_u128(2)));
        // The unrelated old memory is never a candidate.
        assert!(!ids.contains(&Uuid::from_u128(3)));
        // Recency keeps its floor: a year-old strong match keeps more than
        // half the weight of its 31-day-old peer of equal lexical relevance.
        for result in &results {
            let days = if result.entry.id == Uuid::from_u128(1) { 31.0 } else { 365.0 };
            let recency = 0.5 + 0.5 / (1.0 + 0.1 * days);
            assert!(
                (result.final_score - result.lexical_score * recency).abs() < 1e-6,
                "{result:?}"
            );
        }
    }

    #[test]
    fn context_memory_stays_retrievable_after_seven_daily_decay_cycles() {
        let store = in_memory_store();
        let now = Utc::now();
        let mut context = entry(
            1,
            "user::decayed::project::abc",
            "Sprint goal migrates billing webhooks",
        );
        context.memory_type = MemoryType::Context;
        context.relevance_score = 1.0;
        context.last_accessed_at = now - chrono::Duration::days(9);
        store.store_entry(context.clone(), None).unwrap();
        let day = Duration::from_secs(86_400);
        for cycle in 0..7_i64 {
            let completed_at = now - chrono::Duration::days(7 - cycle);
            let result = store.run_decay_cycle(10, completed_at, day).unwrap();
            assert!(!result.skipped, "cycle {cycle}");
            assert_eq!(result.decayed_count, 1, "cycle {cycle}");
        }
        let decayed = store.get_entry_by_id(context.id).unwrap().unwrap();
        assert!((decayed.relevance_score - 0.85_f64.powi(7)).abs() < 1e-9);

        // Old formula: 0.85^7 × 1 / (1 + 0.9) ≈ 0.169 < 0.25 → unreachable.
        let results = store
            .retrieve(
                "user::decayed",
                Some("user::decayed::project::abc"),
                "billing webhooks sprint",
                None,
            )
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].entry.id, context.id);
        let expected = 0.85_f64.powi(7) * (0.5 + 0.5 / 1.9) * 1.5;
        assert!(
            (results[0].final_score - expected).abs() < 1e-6,
            "{}",
            results[0].final_score
        );
    }

    #[test]
    fn decay_lowers_only_entries_inactive_for_a_whole_period() {
        let store = in_memory_store();
        let completed_at = at(1_800_000_000);
        let day = Duration::from_secs(86_400);
        let cases = [
            (1, completed_at - chrono::Duration::days(3)),
            (2, completed_at - chrono::Duration::hours(2)),
            // Exactly one period ago is still within the active window.
            (3, completed_at - chrono::Duration::days(1)),
        ];
        for (id, last_accessed_at) in cases {
            let mut saved = entry(id, "user::inactive", &format!("inactivity decay fixture {id}"));
            saved.relevance_score = 0.8;
            saved.last_accessed_at = last_accessed_at;
            store.store_entry(saved, None).unwrap();
        }
        let result = store.run_decay_cycle(10, completed_at, day).unwrap();
        assert_eq!(result.decayed_count, 1);
        let score = |id: u128| {
            store
                .get_entry_by_id(Uuid::from_u128(id))
                .unwrap()
                .unwrap()
                .relevance_score
        };
        assert!((score(1) - 0.8 * 0.95).abs() < 1e-12);
        assert_eq!(score(2), 0.8);
        assert_eq!(score(3), 0.8);

        // A memory in active use keeps its score across later cycles.
        store
            .update_access_metadata(
                &[Uuid::from_u128(2)],
                completed_at + chrono::Duration::hours(20),
            )
            .unwrap();
        let next = store
            .run_decay_cycle(10, completed_at + chrono::Duration::days(1), day)
            .unwrap();
        assert!(!next.skipped);
        assert!((score(2) - 0.9).abs() < 1e-12);
        assert!((score(3) - 0.8 * 0.95).abs() < 1e-12);
    }

    #[test]
    fn back_to_back_decay_cycles_decay_once_and_keep_evicting() {
        let store = in_memory_store();
        let completed_at = at(1_800_000_000);
        let day = Duration::from_secs(86_400);
        for id in 1..=3 {
            let mut saved = entry(id, "user::twice", &format!("repeated cycle fixture {id}"));
            saved.relevance_score = 0.5 + id as f64 / 10.0;
            store.store_entry(saved, None).unwrap();
        }
        let first = store.run_decay_cycle(10, completed_at, day).unwrap();
        assert!(!first.skipped);
        assert_eq!(first.decayed_count, 3);
        let after_first = store.list_entries("user::twice", 10, 0).unwrap();

        // An hour later (a restart, a reload or a second scheduler): no decay,
        // the recorded cycle stays, but capacity eviction still applies.
        let second = store
            .run_decay_cycle(2, completed_at + chrono::Duration::hours(1), day)
            .unwrap();
        assert!(second.skipped);
        assert_eq!(second.decayed_count, 0);
        assert_eq!(second.evicted_count, 1);
        assert_eq!(second.evicted[0].id, Uuid::from_u128(1));
        assert_eq!(store.stats().unwrap().last_decay_cycle, Some(completed_at));
        for kept in store.list_entries("user::twice", 10, 0).unwrap().entries {
            let before = after_first
                .entries
                .iter()
                .find(|entry| entry.id == kept.id)
                .unwrap();
            assert_eq!(kept.relevance_score, before.relevance_score);
        }

        // One full period later decay runs again.
        let next_day = completed_at + chrono::Duration::days(1);
        let third = store.run_decay_cycle(2, next_day, day).unwrap();
        assert!(!third.skipped);
        assert_eq!(third.decayed_count, 2);
        assert_eq!(store.stats().unwrap().last_decay_cycle, Some(next_day));
    }

    #[test]
    fn retrieval_quotes_malformed_queries_and_rejects_empty_tokens() {
        let store = in_memory_store();
        let mut saved = entry(1, "user::syntax", "operator syntax searchable");
        saved.relevance_score = 1.0;
        saved.last_accessed_at = Utc::now();
        store.store_entry(saved, None).unwrap();
        assert!(!store
            .retrieve(
                "user::syntax",
                None,
                "operator OR (syntax: searchable*",
                Some(0.0)
            )
            .unwrap()
            .is_empty());
        assert!(store
            .retrieve("user::syntax", None, "  !!! (( ))  ", None)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn retrieval_recency_boost_prefers_recent_access() {
        let store = in_memory_store();
        let now = Utc::now();
        let mut old = entry(1, "user::recent", "identical recency terms old");
        old.relevance_score = 1.0;
        old.last_accessed_at = now - chrono::Duration::days(30);
        let mut recent = entry(2, "user::recent", "identical recency terms recent");
        recent.relevance_score = 1.0;
        recent.last_accessed_at = now;
        store.store_entry(old, None).unwrap();
        store.store_entry(recent.clone(), None).unwrap();
        // Equal length and term frequency: both rows are best matches
        // (relative bm25 1.0, coverage 3/3) with equal importance, so only
        // recency separates them: 0.5 + 0.5 / (1 + 0.1 × 30) = 0.625 of the
        // fresh row's score, still retrieved under the default threshold.
        for threshold in [Some(0.0), None] {
            let results = store
                .retrieve("user::recent", None, "identical recency terms", threshold)
                .unwrap();
            assert_eq!(results.len(), 2, "{threshold:?}");
            assert_eq!(results[0].entry.id, recent.id);
            assert!(results[0].final_score > results[1].final_score);
            assert_eq!(results[0].lexical_score, 1.0);
            assert_eq!(results[1].lexical_score, 1.0);
            let ratio = results[1].final_score / results[0].final_score;
            assert!((ratio - 0.625).abs() < 1e-6, "{ratio}");
        }
    }

#[test]
fn fts_triggers_follow_crud() {
    let store = in_memory_store();
    let saved = store
        .store_entry(entry(1, "fts", "alpha searchable phrase"), None)
        .unwrap();
    let count = |query: &str| {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH ?1",
                [query],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    assert_eq!(count("searchable"), 1);
    store.delete_entry(saved.id).unwrap();
    assert_eq!(count("searchable"), 0);
}

#[test]
fn fts_trigger_reindexes_on_content_edit() {
    let store = in_memory_store();
    let saved = store
        .store_entry(entry(1, "fts-edit", "alpha original wording"), None)
        .unwrap();
    let count = |query: &str| {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH ?1",
                [query],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    store
        .connection()
        .unwrap()
        .execute(
            "UPDATE memories SET content = 'beta revised wording' WHERE id = ?1",
            [saved.id.to_string()],
        )
        .unwrap();
    assert_eq!(count("original"), 0);
    assert_eq!(count("revised"), 1);
}

#[test]
fn fresh_database_is_at_schema_v5() {
    let store = in_memory_store();
    let tables = schema_objects(&store, "table");
    assert!(tables.contains("memory_namespace_generations"));
    assert!(tables.contains("memory_vector_pending_deletes"));
    assert!(schema_objects(&store, "index").contains("idx_memories_namespace_content_hash"));
    let conn = store.connection().unwrap();
    assert_eq!(
        conn.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        5
    );
    let mut columns = conn
        .prepare("PRAGMA table_info(memories)")
        .unwrap()
        .query_map([], |row| row.get::<_, String>(1))
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    columns.sort_unstable();
    assert!(columns.contains(&"updated_at".to_string()));
    assert!(columns.contains(&"superseded_by".to_string()));
    assert!(columns.contains(&"content_hash".to_string()));
    let trigger_sql: String = conn
        .query_row(
            "SELECT sql FROM sqlite_master WHERE type = 'trigger' AND name = 'memories_au'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert!(trigger_sql.contains("AFTER UPDATE OF content"));
}

#[test]
fn migrates_v3_schema_to_v5_preserving_rows() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE memories (
            id TEXT PRIMARY KEY, namespace TEXT NOT NULL, content TEXT NOT NULL,
            memory_type TEXT NOT NULL, relevance_score REAL NOT NULL,
            created_at INTEGER NOT NULL, last_accessed_at INTEGER NOT NULL,
            access_count INTEGER NOT NULL, source_request_id TEXT,
            vector_index_status TEXT NOT NULL DEFAULT 'not_configured'
            CHECK(vector_index_status IN ('not_configured', 'pending', 'indexed', 'retry')),
            vector_retry_count INTEGER NOT NULL DEFAULT 0 CHECK(vector_retry_count >= 0),
            vector_last_attempt_at INTEGER, vector_next_retry_at INTEGER, vector_last_error TEXT
        );
        INSERT INTO memories (
            id, namespace, content, memory_type, relevance_score,
            created_at, last_accessed_at, access_count, source_request_id
        ) VALUES (
            '00000000-0000-0000-0000-000000000001', 'user::v3',
            'legacy searchable content', 'fact', 1.0, 1700000000, 1700000000, 0, NULL
        );
        PRAGMA user_version = 3;",
    )
    .unwrap();
    MemoryStore::verify_fts5(&conn).unwrap();
    MemoryStore::initialize_schema(&mut conn).unwrap();
    let store = MemoryStore {
        conn: Arc::new(Mutex::new(conn)),
        db_path: None,
        metrics: Arc::new(MemoryMetrics::new()),
    };
    assert_eq!(
        store
            .connection()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        SCHEMA_VERSION
    );
    let migrated = store
        .get_entry_by_id(Uuid::parse_str("00000000-0000-0000-0000-000000000001").unwrap())
        .unwrap()
        .expect("v3 row must survive migration");
    assert_eq!(migrated.content, "legacy searchable content");
    assert_eq!(migrated.updated_at, None);
    assert_eq!(migrated.superseded_by, None);
    assert_eq!(
        stored_hashes(&store),
        vec![(
            "00000000-0000-0000-0000-000000000001".to_owned(),
            Some(content_hash("legacy searchable content"))
        )]
    );
    assert_eq!(
        store
            .find_duplicate("user::v3", "legacy searchable content")
            .unwrap()
            .map(|entry| entry.id),
        Some(migrated.id)
    );
    assert_eq!(
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'legacy'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        1
    );
}

#[test]
fn schema_migration_is_idempotent() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("memory.db");
    let store = MemoryStore::new(&path).unwrap();
    let saved = store
        .store_entry(entry(1, "user::idem", "idempotent migration content"), None)
        .unwrap();
    drop(store);
    let reopened = MemoryStore::new(&path).unwrap();
    assert_eq!(
        reopened
            .connection()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        SCHEMA_VERSION
    );
    assert_eq!(
        reopened.get_entry_by_id(saved.id).unwrap(),
        Some(entry(1, "user::idem", "idempotent migration content"))
    );
    let conn = reopened.connection().unwrap();
    let mut statement = conn
        .prepare("SELECT count(*) FROM sqlite_master WHERE type = 'trigger' AND name = 'memories_au'")
        .unwrap();
    assert_eq!(
        statement.query_row([], |row| row.get::<_, i64>(0)).unwrap(),
        1
    );
}

#[test]
fn migrates_legacy_schema_without_losing_fts_content() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(
        "CREATE TABLE memories (
        id TEXT PRIMARY KEY, namespace TEXT NOT NULL, content TEXT NOT NULL,
        memory_type TEXT NOT NULL, relevance_score REAL NOT NULL,
        created_at INTEGER NOT NULL, last_accessed_at INTEGER NOT NULL,
        access_count INTEGER NOT NULL, source_request_id TEXT
    );
    INSERT INTO memories VALUES (
        '00000000-0000-0000-0000-000000000001', 'user::default',
        'legacy searchable content', 'fact', 1.0, 1700000000, 1700000000, 0, NULL
    );",
    )
    .unwrap();
    MemoryStore::verify_fts5(&conn).unwrap();
    MemoryStore::initialize_schema(&mut conn).unwrap();
    let store = MemoryStore {
        conn: Arc::new(Mutex::new(conn)),
        db_path: None,
        metrics: Arc::new(MemoryMetrics::new()),
    };
    assert!(schema_objects(&store, "table").contains("memory_metadata"));
    assert_eq!(
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH 'legacy'",
                [],
                |row| row.get::<_, i64>(0)
            )
            .unwrap(),
        1
    );
}

#[test]
fn superseded_entries_are_excluded_from_retrieval_but_listed_when_included() {
    let store = in_memory_store();
    let now = Utc::now();
    let mut active = entry(1, "user::sup", "active searchable wording");
    active.relevance_score = 1.0;
    active.last_accessed_at = now;
    let mut superseded = entry(2, "user::sup", "superseded searchable wording");
    superseded.relevance_score = 1.0;
    superseded.last_accessed_at = now;
    store.store_entry(active.clone(), None).unwrap();
    store.store_entry(superseded.clone(), None).unwrap();
    store
        .mark_superseded(&[superseded.id], active.id)
        .unwrap();

    let results = store
        .retrieve("user::sup", None, "searchable", Some(0.0))
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].entry.id, active.id);

    let default_page = store.list_entries("user::sup", 50, 0).unwrap();
    assert_eq!(default_page.total_count, 1);
    assert_eq!(default_page.entries.len(), 1);
    assert_eq!(default_page.entries[0].id, active.id);
    assert_eq!(default_page.entries[0].superseded_by, None);

    let including = store
        .list_entries_with_superseded("user::sup", 50, 0, true)
        .unwrap();
    assert_eq!(including.total_count, 2);
    assert_eq!(including.entries.len(), 2);
    let superseded_listed = including
        .entries
        .iter()
        .find(|listed| listed.id == superseded.id)
        .expect("superseded entry must be listed when included");
    assert_eq!(superseded_listed.superseded_by, Some(active.id));
}

#[test]
fn vector_candidate_recheck_excludes_superseded_entries() {
    let store = in_memory_store();
    let active = store
        .store_entry(entry(1, "user::vec", "vector candidate active"), None)
        .unwrap();
    let superseded = store
        .store_entry(entry(2, "user::vec", "vector candidate superseded"), None)
        .unwrap();
    store.mark_superseded(&[superseded.id], active.id).unwrap();
    assert_eq!(
        store.get_entries_by_ids(&[active.id, superseded.id]).unwrap(),
        vec![active]
    );
}

#[test]
fn merged_entry_supersession_is_transactional_and_namespace_guarded() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(1, "user::merge", "alpha one shared"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::merge", "alpha two shared"), None)
        .unwrap();

    let merged = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "alpha merged summary",
            MemoryType::Fact,
            &[first.id, second.id],
        )
        .unwrap();
    assert_eq!(merged.namespace, "user::merge");
    for source in [&first, &second] {
        let row = store.get_entry_by_id(source.id).unwrap().unwrap();
        assert_eq!(row.superseded_by, Some(merged.id));
    }

    // A source id that exists in a DIFFERENT namespace must be rejected inside
    // the transaction (namespace guard), with nothing committed.
    let foreign = store
        .store_entry(entry(3, "user::other", "alpha three shared"), None)
        .unwrap();
    let local = store
        .store_entry(entry(4, "user::merge", "alpha four shared"), None)
        .unwrap();
    let error = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "alpha second summary",
            MemoryType::Fact,
            &[local.id, foreign.id],
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Config(_)), "got {error:?}");
    // Rollback verified: no merged row appeared and no source was marked.
    assert!(store.get_entry_by_id(local.id).unwrap().unwrap().superseded_by.is_none());
    assert!(store.get_entry_by_id(foreign.id).unwrap().unwrap().superseded_by.is_none());
    // Active rows are exactly the first merge plus `local`.
    assert_eq!(store.list_entries("user::merge", 50, 0).unwrap().entries.len(), 2);
}

#[test]
fn merged_entry_rejects_unknown_superseded_or_duplicate_sources() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(1, "user::merge", "beta one shared"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::merge", "beta two shared"), None)
        .unwrap();
    let survivor = store
        .store_entry(entry(3, "user::merge", "beta three shared"), None)
        .unwrap();
    store
        .mark_superseded(&[first.id], second.id)
        .unwrap();

    // Unknown id.
    let error = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "beta merged summary",
            MemoryType::Fact,
            &[Uuid::new_v4()],
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Config(_)));

    // Already-superseded source: transaction must roll back entirely.
    let error = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "beta merged summary",
            MemoryType::Fact,
            &[survivor.id, first.id],
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Config(_)), "got {error:?}");
    assert!(store.get_entry_by_id(survivor.id).unwrap().unwrap().superseded_by.is_none());

    // Duplicate source ids.
    let error = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "beta merged summary",
            MemoryType::Fact,
            &[second.id, second.id],
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Config(_)));

    // Empty source list.
    let error = store
        .create_merged_entry_with_supersession(
            "user::merge",
            "beta merged summary",
            MemoryType::Fact,
            &[],
        )
        .unwrap_err();
    assert!(matches!(error, MemoryError::Config(_)));

    // Nothing above committed any merge; active rows are second + survivor.
    assert_eq!(store.list_entries("user::merge", 50, 0).unwrap().entries.len(), 2);
}

#[test]
fn get_entries_by_ids_returns_input_order_and_skips_missing() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(1, "user::ids", "id lookup one"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::ids", "id lookup two"), None)
        .unwrap();
    let missing = Uuid::new_v4();

    let results = store.get_entries_by_ids(&[first.id, missing, second.id]).unwrap();
    assert_eq!(results, vec![first.clone(), second.clone()]);
    assert!(store.get_entries_by_ids(&[]).unwrap().is_empty());
}

#[test]
fn update_entry_round_trips_and_reindexes_fts() {
    let store = in_memory_store();
    let saved = store
        .store_entry(entry(1, "user::edit", "alpha original wording"), None)
        .unwrap();
    assert_eq!(saved.updated_at, None);

    let updated = store
        .update_entry(saved.id, "beta revised wording", "decision")
        .unwrap()
        .expect("existing entry should update");
    assert_eq!(updated.content, "beta revised wording");
    assert_eq!(updated.memory_type, MemoryType::Decision);
    assert_eq!(updated.namespace, saved.namespace);
    assert_eq!(updated.created_at, saved.created_at);
    let updated_at = updated.updated_at.expect("edit must stamp updated_at");
    assert!(updated_at >= saved.created_at);

    let reloaded = store.get_entry_by_id(saved.id).unwrap().unwrap();
    assert_eq!(reloaded, updated);

    let count = |query: &str| {
        store
            .connection()
            .unwrap()
            .query_row(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH ?1",
                [query],
                |row| row.get::<_, i64>(0),
            )
            .unwrap()
    };
    assert_eq!(count("original"), 0);
    assert_eq!(count("revised"), 1);

    assert_eq!(
        store
            .update_entry(Uuid::from_u128(99), "valid missing content", "fact")
            .unwrap(),
        None
    );
    assert!(matches!(
        store.update_entry(saved.id, "tiny", "fact"),
        Err(MemoryError::ContentTooShort { length: 4, .. })
    ));
    assert!(store
        .update_entry(saved.id, "still valid content", "bogus")
        .is_err());
    let unchanged = store.get_entry_by_id(saved.id).unwrap().unwrap();
    assert_eq!(unchanged.content, "beta revised wording");
}

#[test]
fn mark_superseded_is_transactional_counts_and_idempotent() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(1, "user::mark", "first valid marking content"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::mark", "second valid marking content"), None)
        .unwrap();
    let replacement = store
        .store_entry(entry(3, "user::mark", "replacement valid content"), None)
        .unwrap();

    assert_eq!(
        store
            .mark_superseded(&[first.id, second.id, Uuid::from_u128(98)], replacement.id)
            .unwrap(),
        2
    );
    assert_eq!(
        store.get_entry_by_id(first.id).unwrap().unwrap().superseded_by,
        Some(replacement.id)
    );
    assert_eq!(
        store.get_entry_by_id(second.id).unwrap().unwrap().superseded_by,
        Some(replacement.id)
    );
    assert_eq!(
        store.get_entry_by_id(replacement.id).unwrap().unwrap().superseded_by,
        None
    );

    // Re-marking is a no-op for already-superseded rows and never self-supersedes.
    assert_eq!(store.mark_superseded(&[first.id], replacement.id).unwrap(), 0);
    assert_eq!(
        store.mark_superseded(&[replacement.id], replacement.id).unwrap(),
        0
    );
}

#[test]
fn find_duplicate_includes_superseded_rows() {
    let store = in_memory_store();
    let original = store
        .store_entry(entry(1, "user::dup", "duplicate phrasing target"), None)
        .unwrap();
    let replacement = store
        .store_entry(entry(2, "user::dup", "replacement phrasing target"), None)
        .unwrap();
    assert_eq!(
        store
            .find_duplicate("user::dup", "duplicate phrasing target")
            .unwrap(),
        Some(original.clone())
    );
    store.mark_superseded(&[original.id], replacement.id).unwrap();
    let found = store
        .find_duplicate("user::dup", "duplicate phrasing target")
        .unwrap()
        .expect("superseded content must still count as a duplicate");
    assert_eq!(found.id, original.id);
    assert_eq!(found.superseded_by, Some(replacement.id));
}

#[test]
fn search_returns_relevant_results_across_namespaces() {
    let store = in_memory_store();
    store
        .store_entry(entry(1, "user::one", "kubernetes deployment preference"), None)
        .unwrap();
    store
        .store_entry(entry(2, "user::two", "kubernetes debugging fact"), None)
        .unwrap();
    store
        .store_entry(entry(3, "user::one", "unrelated cooking note"), None)
        .unwrap();

    let page = store
        .search_entries("kubernetes", None, None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(page.total_count, 2);
    assert_eq!(page.entries.len(), 2);
    let namespaces: BTreeSet<&str> = page
        .entries
        .iter()
        .map(|entry| entry.namespace.as_str())
        .collect();
    assert!(namespaces.contains("user::one"));
    assert!(namespaces.contains("user::two"));
    assert!(page
        .entries
        .iter()
        .all(|entry| entry.content.contains("kubernetes")));

    let miss = store
        .search_entries("nonexistent-term", None, None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(miss.total_count, 0);
    assert!(miss.entries.is_empty());
}

#[test]
fn search_applies_namespace_type_and_supersession_filters() {
    let store = in_memory_store();
    let mut preference = entry(1, "user::one", "terraform preference content");
    preference.memory_type = MemoryType::Preference;
    let fact = entry(2, "user::one", "terraform fact content");
    let other = entry(3, "user::two", "terraform other content");
    store.store_entry(preference, None).unwrap();
    store.store_entry(fact.clone(), None).unwrap();
    store.store_entry(other, None).unwrap();

    let by_namespace = store
        .search_entries("terraform", Some("user::one"), None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(by_namespace.total_count, 2);
    assert!(by_namespace
        .entries
        .iter()
        .all(|entry| entry.namespace == "user::one"));

    let by_type = store
        .search_entries("terraform", Some("user::one"), Some("fact"), false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(by_type.total_count, 1);
    assert_eq!(by_type.entries[0].id, fact.id);
    assert_eq!(by_type.entries[0].memory_type, MemoryType::Fact);

    let replacement = store
        .store_entry(entry(4, "user::one", "terraform replacement content"), None)
        .unwrap();
    store.mark_superseded(&[fact.id], replacement.id).unwrap();
    let excluding = store
        .search_entries("terraform", Some("user::one"), None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(excluding.total_count, 2);
    assert!(excluding.entries.iter().all(|entry| entry.superseded_by.is_none()));
    assert!(!excluding.entries.iter().any(|entry| entry.id == fact.id));
    let including = store
        .search_entries("terraform", Some("user::one"), None, true, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(including.total_count, 3);
    let superseded = including
        .entries
        .iter()
        .find(|entry| entry.id == fact.id)
        .expect("superseded entry must be included when requested");
    assert_eq!(superseded.superseded_by, Some(replacement.id));

    assert!(store
        .search_entries("terraform", Some("user::one"), Some("bogus"), false, MAX_LIST_LIMIT, 0)
        .is_err());
}

#[test]
fn search_empty_query_falls_back_to_filtered_listing() {
    let store = in_memory_store();
    for id in 1..=3 {
        store
            .store_entry(entry(id, "user::one", &format!("fallback content {id}")), None)
            .unwrap();
    }
    store
        .store_entry(entry(4, "user::two", "fallback other content"), None)
        .unwrap();

    for empty in ["", "   ", "\t"] {
        let page = store
            .search_entries(empty, None, None, false, MAX_LIST_LIMIT, 0)
            .unwrap();
        assert_eq!(page.total_count, 4, "query {empty:?} must not error");
        assert_eq!(page.entries.len(), 4);
    }

    // Newest-first ordering like the list defaults.
    let page = store
        .search_entries("", None, None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    let created: Vec<i64> = page.entries.iter().map(|entry| entry.created_at.timestamp()).collect();
    let mut sorted = created.clone();
    sorted.sort_by(|left, right| right.cmp(left));
    assert_eq!(created, sorted);

    // Filters still apply on the fallback path.
    let filtered = store
        .search_entries("", Some("user::one"), Some("fact"), false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(filtered.total_count, 3);
}

#[test]
fn search_with_fts5_special_characters_never_panics() {
    let store = in_memory_store();
    store
        .store_entry(entry(1, "user::one", "quoted \"ands\" and asterisks content"), None)
        .unwrap();
    let hostile = [
        "\"", "AND", "OR", "*", "\"unbalanced", "a\"b", "NEAR", "NOT", "^", ":",
        "AND OR", "\"\"\"\"", "**", "(parenthesis)",
    ];
    for query in hostile {
        let result = store.search_entries(query, None, None, false, MAX_LIST_LIMIT, 0);
        assert!(result.is_ok(), "query {query:?} must not error");
    }
    // A token containing embedded quotes still matches its alphanumeric core.
    let page = store
        .search_entries("\"ands\"", None, None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(page.total_count, 1);
}

#[test]
fn fts_syntax_errors_map_to_config_not_silent_fallback() {
    // All public input is sanitized to quoted literals, so a sanitized MATCH
    // query cannot normally produce an FTS5 syntax error; this exercises the
    // defensive branch directly with the raw SQLite failure it guards.
    let fts_failure = MemoryError::Store(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_ERROR),
        Some("fts5: syntax error near \"OR\"".to_owned()),
    ));
    match map_fts_match_error(fts_failure) {
        MemoryError::Config(message) => assert!(message.contains("FTS5")),
        other => panic!("expected Config, got {other:?}"),
    }
    let unterminated = MemoryError::Store(rusqlite::Error::SqliteFailure(
        rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_ERROR),
        Some("unterminated string".to_owned()),
    ));
    assert!(matches!(map_fts_match_error(unterminated), MemoryError::Config(_)));
    // Unrelated SQLite failures pass through unchanged.
    let unrelated = MemoryError::Store(rusqlite::Error::QueryReturnedNoRows);
    assert!(matches!(
        map_fts_match_error(unrelated),
        MemoryError::Store(rusqlite::Error::QueryReturnedNoRows)
    ));
    // The sanitizer itself keeps quoting every token.
    assert_eq!(
        fts_query_from_user_text("a\"b AND *c*", FtsMode::AdminSearch)
            .map(|query| query.expression),
        Some("\"a\"\"b\" OR \"AND\" OR \"c\"".to_owned())
    );
}

#[test]
fn fts_query_builder_caps_terms_and_expression_bytes() {
    // 100,000 distinct words: building stops after 32 terms.
    let distinct = (0..100_000)
        .map(|index| format!("topic{index}"))
        .collect::<Vec<_>>()
        .join(" ");
    let started = std::time::Instant::now();
    let query = fts_query_from_user_text(&distinct, FtsMode::Retrieval).unwrap();
    let distinct_elapsed = started.elapsed();
    assert_eq!(query.terms.len(), MAX_FTS_QUERY_TERMS);
    assert!(query.expression.len() <= MAX_FTS_EXPRESSION_BYTES);
    assert_eq!(query.terms[0], "topic0");
    assert_eq!(query.terms[31], "topic31");

    // 100,000 words of stopwords, duplicates and one-character tokens: the
    // whole input is scanned once and yields only the distinct real terms.
    let noisy = ["the", "Project", "and", "x", "PROJECT", "of", "ledger", "to"]
        .iter()
        .cycle()
        .take(100_000)
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    let started = std::time::Instant::now();
    let query = fts_query_from_user_text(&noisy, FtsMode::Retrieval).unwrap();
    let noisy_elapsed = started.elapsed();
    assert_eq!(query.terms, vec!["Project".to_owned(), "ledger".to_owned()]);
    assert_eq!(query.expression, "\"Project\" OR \"ledger\"");

    // Long tokens: the byte cap binds before the term cap. Each quoted term
    // is 122 bytes; n terms need 126n - 4 bytes, so 16 fit in 2,048.
    let long = (0..40)
        .map(|index| format!("{index:03}{}", "k".repeat(117)))
        .collect::<Vec<_>>()
        .join(" ");
    let query = fts_query_from_user_text(&long, FtsMode::Retrieval).unwrap();
    assert_eq!(query.terms.len(), 16);
    assert_eq!(query.expression.len(), 126 * 16 - 4);

    // One token longer than the whole budget is skipped, not truncated.
    let oversized = format!("{} ledger", "z".repeat(5_000));
    let query = fts_query_from_user_text(&oversized, FtsMode::Retrieval).unwrap();
    assert_eq!(query.terms, vec!["ledger".to_owned()]);

    eprintln!(
        "fts query construction: 100k distinct words {distinct_elapsed:?}, \
         100k noisy words {noisy_elapsed:?}"
    );
    assert!(distinct_elapsed < std::time::Duration::from_secs(2));
    assert!(noisy_elapsed < std::time::Duration::from_secs(2));
}

#[test]
fn retrieval_drops_stopwords_and_short_tokens_but_admin_search_keeps_them() {
    let text = "What is the C API for the ledger? I think it's R2";
    let retrieval = fts_query_from_user_text(text, FtsMode::Retrieval).unwrap();
    assert_eq!(
        retrieval.terms,
        vec!["API".to_owned(), "ledger".to_owned(), "think".to_owned(), "R2".to_owned()]
    );
    let admin = fts_query_from_user_text(text, FtsMode::AdminSearch).unwrap();
    assert_eq!(
        admin.terms,
        ["What", "is", "the", "C", "API", "for", "ledger", "I", "think", "it's", "R2"]
            .map(str::to_owned)
            .to_vec()
    );
    assert_eq!(fts_query_from_user_text("the and of it", FtsMode::Retrieval), None);
    assert!(fts_query_from_user_text("the and of it", FtsMode::AdminSearch).is_some());
    assert!(ENGLISH_STOPWORDS.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn admin_search_applies_the_same_caps_to_huge_queries() {
    let store = in_memory_store();
    store
        .store_entry(entry(1, "user::one", "ledger reconciliation runs nightly"), None)
        .unwrap();
    let huge = format!(
        "ledger {}",
        (0..100_000).map(|index| format!("noise{index}")).collect::<Vec<_>>().join(" ")
    );
    let page = store
        .search_entries(&huge, None, None, false, MAX_LIST_LIMIT, 0)
        .unwrap();
    assert_eq!(page.total_count, 1);
    let retrieved = store.retrieve("user::one", None, &huge, None).unwrap();
    assert_eq!(retrieved.len(), 1);
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

    #[test]
    fn fts_query_builder_is_unicode_safe_and_bounded(
        text in "\\PC{0,600}",
        retrieval in proptest::prelude::any::<bool>(),
    ) {
        let mode = if retrieval { FtsMode::Retrieval } else { FtsMode::AdminSearch };
        if let Some(query) = fts_query_from_user_text(&text, mode) {
            proptest::prop_assert!(query.terms.len() <= MAX_FTS_QUERY_TERMS);
            proptest::prop_assert!(query.expression.len() <= MAX_FTS_EXPRESSION_BYTES);
            let mut folded = Vec::new();
            for term in &query.terms {
                proptest::prop_assert!(term.chars().next().is_some_and(char::is_alphanumeric));
                proptest::prop_assert!(term.chars().last().is_some_and(char::is_alphanumeric));
                proptest::prop_assert!(text.contains(term.as_str()));
                let lower = term.to_lowercase();
                proptest::prop_assert!(!folded.contains(&lower));
                folded.push(lower);
            }
            // The quoted expression is valid FTS5 syntax for any input.
            let store = in_memory_store();
            store
                .store_entry(entry(1, "user::unicode", "unicode fixture content"), None)
                .unwrap();
            proptest::prop_assert!(store.retrieve("user::unicode", None, &text, Some(0.0)).is_ok());
            proptest::prop_assert!(store
                .search_entries(&text, None, None, false, MAX_LIST_LIMIT, 0)
                .is_ok());
        }
    }
}

#[test]
fn search_paginates_and_caps_limit() {
    let store = in_memory_store();
    for id in 1..=5 {
        store
            .store_entry(entry(id, "user::page", &format!("paginated target content {id}")), None)
            .unwrap();
    }

    let first = store
        .search_entries("paginated", None, None, false, 2, 0)
        .unwrap();
    assert_eq!(first.limit, 2);
    assert_eq!(first.offset, 0);
    assert_eq!(first.entries.len(), 2);
    assert_eq!(first.total_count, 5);

    let second = store
        .search_entries("paginated", None, None, false, 2, 2)
        .unwrap();
    assert_eq!(second.entries.len(), 2);
    assert!(second.offset == 2);

    let third = store
        .search_entries("paginated", None, None, false, 2, 4)
        .unwrap();
    assert_eq!(third.entries.len(), 1);

    let ids: BTreeSet<Uuid> = first
        .entries
        .iter()
        .chain(&second.entries)
        .chain(&third.entries)
        .map(|entry| entry.id)
        .collect();
    assert_eq!(ids.len(), 5);

    let capped = store
        .search_entries("paginated", None, None, false, MAX_LIST_LIMIT + 100, 0)
        .unwrap();
    assert_eq!(capped.limit, MAX_LIST_LIMIT);
}

#[test]
fn export_all_returns_every_entry_with_annotations() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(2, "user::beta", "beta export content"), None)
        .unwrap();
    let second = store
        .store_entry(entry(3, "user::alpha", "alpha export content"), None)
        .unwrap();
    store
        .store_entry(entry(1, "user::beta", "beta superseded content"), None)
        .unwrap();
    store.mark_superseded(&[first.id], second.id).unwrap();

    let exported = store.export_all().unwrap();
    assert_eq!(exported.len(), 3);
    // Deterministic: namespace ascending, then created_at ascending.
    assert_eq!(exported[0].namespace, "user::alpha");
    assert_eq!(exported[1].namespace, "user::beta");
    assert_eq!(exported[2].namespace, "user::beta");
    assert!(exported[1].created_at <= exported[2].created_at);
    let superseded = exported
        .iter()
        .find(|entry| entry.id == first.id)
        .expect("superseded entry must be exported");
    assert_eq!(superseded.superseded_by, Some(second.id));
    assert_eq!(superseded.updated_at, None);
    assert!(exported
        .iter()
        .all(|entry| entry.superseded_by.is_none() || entry.id == first.id));
}

#[test]
fn migrates_v4_schema_to_v5_preserving_rows_and_backfilling_hashes() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(V4_SCHEMA_FIXTURE).unwrap();
    MemoryStore::verify_fts5(&conn).unwrap();
    MemoryStore::initialize_schema(&mut conn).unwrap();
    let store = store_from_connection(conn);

    assert_eq!(
        store
            .connection()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        5
    );
    let active_id = Uuid::from_u128(1);
    let active = store.get_entry_by_id(active_id).unwrap().unwrap();
    assert_eq!(active.content, "active legacy wording");
    assert_eq!(active.updated_at, Some(at(1_700_000_500)));
    let superseded = store.get_entry_by_id(Uuid::from_u128(2)).unwrap().unwrap();
    assert_eq!(superseded.content, "  superseded legacy wording  ");
    assert_eq!(superseded.superseded_by, Some(active_id));
    assert_eq!(superseded.access_count, 2);
    let project = store.get_entry_by_id(Uuid::from_u128(3)).unwrap().unwrap();
    assert_eq!(project.memory_type, MemoryType::Decision);

    assert_eq!(
        stored_hashes(&store),
        vec![
            (
                Uuid::from_u128(1).to_string(),
                Some(content_hash("active legacy wording"))
            ),
            (
                Uuid::from_u128(2).to_string(),
                Some(content_hash("superseded legacy wording"))
            ),
            (
                Uuid::from_u128(3).to_string(),
                Some(content_hash("project legacy wording"))
            ),
        ],
        "backfill hashes the trimmed content of every row"
    );
    assert_eq!(fts_count(&store, "legacy"), 3);
    assert_eq!(fts_count(&store, "superseded"), 1);
    assert_eq!(
        store
            .find_duplicate("user::v4", "superseded legacy wording")
            .unwrap()
            .map(|entry| entry.id),
        Some(Uuid::from_u128(2)),
        "migrated superseded rows are found by the indexed lookup"
    );
    assert_eq!(store.namespace_generation("user::v4").unwrap(), 0);
    let tables = schema_objects(&store, "table");
    assert!(tables.contains("memory_namespace_generations"));
    assert!(tables.contains("memory_vector_pending_deletes"));
}

#[test]
fn rerunning_initialize_schema_is_a_no_op() {
    let mut conn = Connection::open_in_memory().unwrap();
    conn.execute_batch(V4_SCHEMA_FIXTURE).unwrap();
    MemoryStore::initialize_schema(&mut conn).unwrap();
    let store = store_from_connection(conn);
    store
        .store_entry(entry(9, "user::v4", "fresh post migration content"), None)
        .unwrap();
    store.delete_entry(Uuid::from_u128(3)).unwrap();
    let snapshot = |store: &MemoryStore| {
        let conn = store.connection().unwrap();
        let mut statement = conn
            .prepare("SELECT type, name, sql FROM sqlite_master ORDER BY type, name")
            .unwrap();
        let objects = statement
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, Option<String>>(2)?,
                ))
            })
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let generations = conn
            .query_row(
                "SELECT group_concat(namespace || '=' || generation, ',')
                 FROM memory_namespace_generations",
                [],
                |row| row.get::<_, Option<String>>(0),
            )
            .unwrap();
        drop(statement);
        drop(conn);
        (objects, stored_hashes(store), generations, fts_count(store, "wording"))
    };
    let before = snapshot(&store);

    MemoryStore::initialize_schema(&mut store.connection().unwrap()).unwrap();

    assert_eq!(snapshot(&store), before);
    assert_eq!(
        store
            .connection()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        SCHEMA_VERSION
    );
}

#[test]
fn reupgrade_after_an_older_binary_recomputes_stale_hashes() {
    let store = in_memory_store();
    let edited = store
        .store_entry(entry(1, "user::downgrade", "wording before the downgrade"), None)
        .unwrap();
    store
        .store_entry(entry(2, "user::downgrade", "wording nobody changed"), None)
        .unwrap();
    // An older binary edits content without touching the hash and sets the
    // schema version back to its own.
    {
        let conn = store.connection().unwrap();
        conn.execute(
            "UPDATE memories SET content = ?2 WHERE id = ?1",
            params![edited.id.to_string(), "wording after the downgrade"],
        )
        .unwrap();
        conn.pragma_update(None, "user_version", 4).unwrap();
    }
    assert_eq!(
        store
            .find_duplicate("user::downgrade", "wording after the downgrade")
            .unwrap(),
        None,
        "the stale hash hides the edited row"
    );

    MemoryStore::initialize_schema(&mut store.connection().unwrap()).unwrap();

    assert_eq!(
        stored_hashes(&store),
        vec![
            (
                Uuid::from_u128(1).to_string(),
                Some(content_hash("wording after the downgrade"))
            ),
            (
                Uuid::from_u128(2).to_string(),
                Some(content_hash("wording nobody changed"))
            ),
        ]
    );
    assert_eq!(
        store
            .find_duplicate("user::downgrade", "wording after the downgrade")
            .unwrap()
            .map(|entry| entry.id),
        Some(edited.id)
    );
    assert_eq!(
        store
            .connection()
            .unwrap()
            .pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0))
            .unwrap(),
        SCHEMA_VERSION
    );
}

#[test]
fn duplicate_lookup_query_plan_uses_content_hash_index() {
    let store = in_memory_store();
    for id in 1..=20 {
        store
            .store_entry(entry(id, "user::plan", &format!("query plan content {id}")), None)
            .unwrap();
    }
    let conn = store.connection().unwrap();
    let mut statement = conn
        .prepare(&format!("EXPLAIN QUERY PLAN {FIND_DUPLICATE_SQL}"))
        .unwrap();
    let details = statement
        .query_map(params!["user::plan", content_hash("query plan content 3")], |row| {
            row.get::<_, String>(3)
        })
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert!(
        details
            .iter()
            .any(|detail| detail.contains("idx_memories_namespace_content_hash")),
        "duplicate lookup must use the content hash index; plan: {details:?}"
    );
}

#[test]
fn hash_lookup_confirms_trimmed_content() {
    let store = in_memory_store();
    let saved = store
        .store_entry(entry(1, "user::hash", "  hashed lookup content \n"), None)
        .unwrap();
    assert_eq!(content_hash("hashed lookup content"), content_hash(" hashed lookup content\t"));
    assert_eq!(content_hash("abc").len(), 64);
    assert!(content_hash("abc").chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    assert_eq!(
        store.find_duplicate("user::hash", "hashed lookup content").unwrap(),
        Some(saved)
    );
    // A row whose stored hash matches but whose content differs is not a duplicate.
    store
        .connection()
        .unwrap()
        .execute(
            "UPDATE memories SET content_hash = ?1 WHERE id = ?2",
            params![content_hash("other content entirely"), Uuid::from_u128(1).to_string()],
        )
        .unwrap();
    assert_eq!(
        store.find_duplicate("user::hash", "other content entirely").unwrap(),
        None
    );
}

#[test]
fn every_write_path_sets_content_hash() {
    let store = in_memory_store();
    let first = store
        .store_entry(entry(1, "user::writes", "first written content"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::writes", "second written content"), None)
        .unwrap();
    store
        .update_entry(first.id, "first edited content here", "fact")
        .unwrap()
        .unwrap();
    let merged = store
        .create_merged_entry_with_supersession(
            "user::writes",
            "merged written content",
            MemoryType::Fact,
            &[second.id],
        )
        .unwrap();
    let hashes = stored_hashes(&store)
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        hashes[&first.id.to_string()],
        Some(content_hash("first edited content here"))
    );
    assert_eq!(
        hashes[&second.id.to_string()],
        Some(content_hash("second written content"))
    );
    assert_eq!(
        hashes[&merged.id.to_string()],
        Some(content_hash("merged written content"))
    );
}

#[test]
fn concurrent_checked_inserts_store_exactly_one_row() {
    let temp = tempdir().unwrap();
    let store = MemoryStore::new(&temp.path().join("memory.db")).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let handles = (0..8)
        .map(|_| {
            let store = store.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                barrier.wait();
                store
                    .store_entry_checked(
                        new_entry("user::race", "racing duplicate content"),
                        checked(100, None, true),
                    )
                    .unwrap()
            })
        })
        .collect::<Vec<_>>();
    let outcomes = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect::<Vec<_>>();
    let stored = outcomes
        .iter()
        .filter_map(|outcome| match outcome {
            StoreOutcome::Stored { entry, .. } => Some(entry.id),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(stored.len(), 1, "exactly one insert wins: {outcomes:?}");
    assert!(outcomes.iter().all(|outcome| match outcome {
        StoreOutcome::Stored { .. } => true,
        StoreOutcome::Duplicate { existing_id } => *existing_id == stored[0],
        StoreOutcome::StaleGeneration => false,
    }));
    assert_eq!(store.namespace_count("user::race").unwrap(), 1);
}

#[test]
fn checked_insert_reports_superseded_content_as_duplicate() {
    let store = in_memory_store();
    let original = store
        .store_entry(entry(1, "user::checked", "merged away wording"), None)
        .unwrap();
    let replacement = store
        .store_entry(entry(2, "user::checked", "replacement wording here"), None)
        .unwrap();
    store.mark_superseded(&[original.id], replacement.id).unwrap();

    assert_eq!(
        store
            .store_entry_checked(
                new_entry("user::checked", "\tmerged away wording "),
                checked(100, None, true)
            )
            .unwrap(),
        StoreOutcome::Duplicate {
            existing_id: original.id
        }
    );
    assert_eq!(store.namespace_count("user::checked").unwrap(), 2);
    // Another namespace is not a duplicate.
    assert!(matches!(
        store
            .store_entry_checked(
                new_entry("user::elsewhere", "merged away wording"),
                checked(100, None, true)
            )
            .unwrap(),
        StoreOutcome::Stored { .. }
    ));
    // Without skip_duplicates the insert proceeds.
    assert!(matches!(
        store
            .store_entry_checked(
                new_entry("user::checked", "merged away wording"),
                checked(100, None, false)
            )
            .unwrap(),
        StoreOutcome::Stored { .. }
    ));
    assert_eq!(store.namespace_count("user::checked").unwrap(), 3);
}

#[test]
fn lifecycle_operations_bump_namespace_generation() {
    let store = in_memory_store();
    let generation = |namespace: &str| store.namespace_generation(namespace).unwrap();
    let first = store
        .store_entry(entry(1, "user::gen", "first generation content"), None)
        .unwrap();
    let second = store
        .store_entry(entry(2, "user::gen", "second generation content"), None)
        .unwrap();
    let third = store
        .store_entry(entry(3, "user::gen", "third generation content"), None)
        .unwrap();
    let fourth = store
        .store_entry(entry(4, "user::gen", "fourth generation content"), None)
        .unwrap();
    store
        .store_entry(entry(5, "user::other", "untouched namespace content"), None)
        .unwrap();
    assert_eq!(generation("user::gen"), 0, "inserts are not lifecycle changes");

    store
        .update_entry(first.id, "first edited generation content", "fact")
        .unwrap()
        .unwrap();
    assert_eq!(generation("user::gen"), 1, "edit");
    assert_eq!(
        store
            .update_entry(Uuid::from_u128(99), "missing entry content", "fact")
            .unwrap(),
        None
    );
    assert_eq!(generation("user::gen"), 1, "edit of a missing id changes nothing");

    assert_eq!(store.mark_superseded(&[second.id], first.id).unwrap(), 1);
    assert_eq!(generation("user::gen"), 2, "supersede");
    assert_eq!(store.mark_superseded(&[second.id], first.id).unwrap(), 0);
    assert_eq!(generation("user::gen"), 2, "re-marking changes nothing");

    store
        .create_merged_entry_with_supersession(
            "user::gen",
            "merged generation content",
            MemoryType::Fact,
            &[third.id],
        )
        .unwrap();
    assert_eq!(generation("user::gen"), 3, "merge");
    assert!(store
        .create_merged_entry_with_supersession(
            "user::gen",
            "rejected merge content",
            MemoryType::Fact,
            &[third.id],
        )
        .is_err());
    assert_eq!(generation("user::gen"), 3, "a rolled-back merge changes nothing");

    assert!(store.delete_entry(fourth.id).unwrap());
    assert_eq!(generation("user::gen"), 4, "delete");
    assert!(!store.delete_entry(fourth.id).unwrap());
    assert_eq!(generation("user::gen"), 4, "deleting a missing id changes nothing");

    store.delete_namespace("user::gen").unwrap();
    assert_eq!(generation("user::gen"), 5, "clear");
    store.delete_namespace("user::gen").unwrap();
    assert_eq!(generation("user::gen"), 6, "clearing an empty namespace still bumps");

    assert_eq!(generation("user::other"), 0);
    assert_eq!(generation("user::never-seen"), 0);
}

#[test]
fn stale_expected_generation_stores_nothing() {
    let store = in_memory_store();
    let existing = store
        .store_entry(entry(1, "user::stale", "about to be deleted"), None)
        .unwrap();
    let captured = store.namespace_generation("user::stale").unwrap();
    store.delete_entry(existing.id).unwrap();

    assert_eq!(
        store
            .store_entry_checked(
                new_entry("user::stale", "candidate from an older request"),
                checked(100, Some(captured), true)
            )
            .unwrap(),
        StoreOutcome::StaleGeneration
    );
    assert_eq!(store.namespace_count("user::stale").unwrap(), 0);

    let current = store.namespace_generation("user::stale").unwrap();
    assert!(matches!(
        store
            .store_entry_checked(
                new_entry("user::stale", "candidate from a newer request"),
                checked(100, Some(current), true)
            )
            .unwrap(),
        StoreOutcome::Stored { .. }
    ));
    assert_eq!(store.namespace_count("user::stale").unwrap(), 1);
}

#[test]
fn checked_insert_returns_capacity_evictions() {
    let store = in_memory_store();
    for (id, score) in [(1_u128, 0.9), (2, 0.2), (3, 0.6)] {
        let mut saved = entry(id, "user::cap", &format!("capacity content {id}"));
        saved.relevance_score = score;
        store.store_entry(saved, Some(10)).unwrap();
    }
    let StoreOutcome::Stored { entry: stored, evicted } = store
        .store_entry_checked(new_entry("user::cap", "newest capacity content"), checked(2, None, false))
        .unwrap()
    else {
        panic!("insert must succeed");
    };
    assert_eq!(
        evicted,
        vec![
            EvictedEntry {
                id: Uuid::from_u128(2),
                namespace: "user::cap".to_owned()
            },
            EvictedEntry {
                id: Uuid::from_u128(3),
                namespace: "user::cap".to_owned()
            },
        ],
        "lowest relevance first"
    );
    assert_eq!(store.namespace_count("user::cap").unwrap(), 2);
    assert!(store.get_entry_by_id(stored.id).unwrap().is_some());
    assert!(store.get_entry_by_id(Uuid::from_u128(1)).unwrap().is_some());

    let StoreOutcome::Stored { evicted, .. } = store
        .store_entry_checked(new_entry("user::roomy", "plenty of room here"), checked(2, None, false))
        .unwrap()
    else {
        panic!("insert must succeed");
    };
    assert!(evicted.is_empty());
    assert!(matches!(
        store.store_entry_checked(new_entry("user::cap", "zero capacity content"), checked(0, None, false)),
        Err(MemoryError::Config(_))
    ));
}

#[test]
fn storage_size_includes_wal_and_shm_sidecars() {
    let temp = tempdir().unwrap();
    let path = temp.path().join("memory.db");
    let store = MemoryStore::new(&path).unwrap();
    for id in 1..=20 {
        store
            .store_entry(entry(id, "user::wal", &format!("write ahead log content {id}")), None)
            .unwrap();
    }
    let sidecar = |suffix: &str| {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        PathBuf::from(sidecar)
    };
    let size_or_zero = |path: &Path| std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let main = std::fs::metadata(&path).unwrap().len();
    let wal = std::fs::metadata(sidecar("-wal")).unwrap().len();
    assert!(wal > 0, "uncheckpointed writes must leave WAL frames");
    let shm = size_or_zero(&sidecar("-shm"));
    let reported = store.stats().unwrap().storage_size_bytes.unwrap();
    assert!(reported >= main + wal);
    assert_eq!(reported, main + wal + shm);

    // Leaving WAL mode checkpoints the log; whatever sidecars remain are
    // counted and missing ones count 0 without an error.
    store
        .connection()
        .unwrap()
        .pragma_update(None, "journal_mode", "DELETE")
        .unwrap();
    let reported = store.stats().unwrap().storage_size_bytes.unwrap();
    assert_eq!(
        reported,
        size_or_zero(&path) + size_or_zero(&sidecar("-wal")) + size_or_zero(&sidecar("-shm"))
    );
    assert_eq!(sidecar_size_bytes(&temp.path().join("absent.db"), "-wal"), 0);
    assert_eq!(sidecar_size_bytes(&temp.path().join("absent.db"), "-shm"), 0);
    assert_eq!(in_memory_store().stats().unwrap().storage_size_bytes, None);
}

/// Wall-clock comparison of the indexed duplicate lookup with the pre-v5
/// namespace scan over 100k rows. Run with
/// `cargo test -p ai-gateway --lib duplicate_lookup_timing_100k -- --ignored --nocapture`.
#[test]
#[ignore = "wall-clock benchmark; run with --ignored --nocapture"]
fn duplicate_lookup_timing_100k() {
    const ROWS: u128 = 100_000;
    const LOOKUPS: u128 = 200;
    let store = in_memory_store();
    {
        let mut conn = store.connection().unwrap();
        let transaction = conn.transaction().unwrap();
        for id in 1..=ROWS {
            insert_entry(
                &transaction,
                &entry(id, "user::bench", &format!("benchmark memory content number {id}")),
            )
            .unwrap();
        }
        transaction.commit().unwrap();
    }
    let hits = (0..LOOKUPS)
        .map(|index| format!("benchmark memory content number {}", 1 + index * (ROWS / LOOKUPS)))
        .collect::<Vec<_>>();
    let misses = (0..LOOKUPS)
        .map(|index| format!("candidate that was never stored {index}"))
        .collect::<Vec<_>>();

    let started = std::time::Instant::now();
    for probe in &hits {
        assert!(store.find_duplicate("user::bench", probe).unwrap().is_some());
    }
    let indexed_hit = started.elapsed() / LOOKUPS as u32;
    let started = std::time::Instant::now();
    for probe in &misses {
        assert!(store.find_duplicate("user::bench", probe).unwrap().is_none());
    }
    let indexed_miss = started.elapsed() / LOOKUPS as u32;

    // The pre-v5 lookup: every active row of the namespace, compared in Rust.
    // A miss (the usual case for a new candidate) reads the whole namespace.
    const SCANS: u32 = 10;
    let started = std::time::Instant::now();
    {
        let conn = store.connection().unwrap();
        let mut statement = conn
            .prepare(
                "SELECT id, namespace, content, memory_type, relevance_score,
                 created_at, last_accessed_at, access_count, source_request_id,
                 updated_at, superseded_by
                 FROM memories WHERE namespace = ?1 AND superseded_by IS NULL
                 ORDER BY created_at ASC, id ASC",
            )
            .unwrap();
        for probe in misses.iter().take(SCANS as usize) {
            let mut rows = statement.query(["user::bench"]).unwrap();
            while let Some(row) = rows.next().unwrap() {
                assert_ne!(memory_entry_from_row(row).unwrap().content.trim(), probe.trim());
            }
        }
    }
    let scan_miss = started.elapsed() / SCANS;
    println!(
        "duplicate lookup over {ROWS} rows in one namespace: indexed hit {indexed_hit:?}, \
         indexed miss {indexed_miss:?} (avg of {LOOKUPS}); namespace scan miss {scan_miss:?} \
         (avg of {SCANS})"
    );
    assert!(indexed_miss < scan_miss);
    assert!(indexed_hit < scan_miss);
}
}
