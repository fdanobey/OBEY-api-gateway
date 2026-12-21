//! Administrative HTTP API for persistent memory.
//!
//! Paths are relative to the parent `/admin/memory` nest point. Authentication
//! is intentionally left to that parent router.

use std::sync::Arc;

use axum::{
    extract::{rejection::JsonRejection, Path, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::RwLock;
use uuid::Uuid;

use super::{
    spawn_store_task, validate_namespace, AdminCreateError, MemoryError, MemorySort,
    MemorySortField, MemorySystem, MemoryType, VectorJob, VectorReconcileError,
    VectorRecreateError,
};

const DEFAULT_LIMIT: usize = 50;
const MAX_LIST_LIMIT: usize = 200;
const MAX_LIST_OFFSET: usize = 1_000_000;

type OptionalMemorySystem = Arc<RwLock<Option<Arc<MemorySystem>>>>;

#[derive(Clone)]
pub enum MemoryAdminState {
    Enabled(Arc<MemorySystem>),
    Optional(OptionalMemorySystem),
}

impl From<Arc<MemorySystem>> for MemoryAdminState {
    fn from(system: Arc<MemorySystem>) -> Self {
        Self::Enabled(system)
    }
}

impl From<OptionalMemorySystem> for MemoryAdminState {
    fn from(system: OptionalMemorySystem) -> Self {
        Self::Optional(system)
    }
}

pub fn routes<S>(state: impl Into<MemoryAdminState>) -> Router<S>
where
    S: Clone + Send + Sync + 'static,
{
    Router::new()
        .route("/entries", get(list_entries).post(create_entry))
        .route(
            "/entries/{id}",
            axum::routing::delete(delete_entry).patch(edit_entry),
        )
        .route(
            "/entries/{id}/supersede",
            axum::routing::post(supersede_entry),
        )
        .route("/search", get(search))
        .route("/export", get(export))
        .route("/consolidate", axum::routing::post(consolidate))
        .route("/consolidation/status", get(consolidation_status))
        .route(
            "/namespaces/{namespace}",
            axum::routing::delete(clear_namespace),
        )
        .route("/stats", get(stats))
        .route("/namespaces", get(namespaces))
        .route("/projects", get(projects))
        .route(
            "/qdrant/collection",
            axum::routing::delete(recreate_qdrant_collection),
        )
        .route(
            "/qdrant/reconcile",
            axum::routing::post(reconcile_qdrant_vectors),
        )
        .with_state(state.into())
}

#[derive(Debug, Deserialize)]
struct ListQuery {
    namespace: Option<String>,
    #[serde(default)]
    include_superseded: bool,
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
    sort: Option<String>,
    order: Option<String>,
}

#[derive(Debug, Deserialize)]
struct SearchQuery {
    q: Option<String>,
    namespace: Option<String>,
    memory_type: Option<String>,
    #[serde(default)]
    include_superseded: bool,
    #[serde(default = "default_limit")]
    limit: usize,
    #[serde(default)]
    offset: usize,
    sort: Option<String>,
    order: Option<String>,
}

fn default_limit() -> usize {
    DEFAULT_LIMIT
}

/// Clamps list/search pagination into handler-enforced bounds.
///
/// `limit` of 0 or anything above [`MAX_LIST_LIMIT`], or an `offset` above
/// [`MAX_LIST_OFFSET`], answers 400 actionable instead of reaching the store,
/// where extreme offsets would overflow the i64 SQL bind and surface as 500.
fn clamp_pagination(limit: usize, offset: usize) -> Result<(usize, usize), Response> {
    if limit == 0 || limit > MAX_LIST_LIMIT {
        return Err(bad_request(&format!(
            "limit must be between 1 and {MAX_LIST_LIMIT}"
        )));
    }
    if offset > MAX_LIST_OFFSET {
        return Err(bad_request(&format!(
            "offset must be between 0 and {MAX_LIST_OFFSET}"
        )));
    }
    Ok((limit, offset))
}

/// Parses the optional `sort` column and `order` (`asc`/`desc`, default
/// `asc`) query pair; unknown values answer 400 instead of being ignored.
fn parse_sort(sort: Option<&str>, order: Option<&str>) -> Result<Option<MemorySort>, Response> {
    let descending = match order.map(str::trim).filter(|value| !value.is_empty()) {
        None => false,
        Some(value) if value.eq_ignore_ascii_case("asc") => false,
        Some(value) if value.eq_ignore_ascii_case("desc") => true,
        Some(_) => return Err(bad_request("order must be asc or desc")),
    };
    let Some(sort) = sort.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let Some(field) = MemorySortField::parse(sort) else {
        return Err(bad_request(&format!(
            "sort must be one of {}",
            MemorySortField::NAMES
        )));
    };
    Ok(Some(MemorySort { field, descending }))
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CreateEntry {
    namespace: String,
    content: String,
    memory_type: MemoryType,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct EditEntry {
    content: String,
    memory_type: MemoryType,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct SupersedeEntry {
    superseded_by: String,
}

async fn resolve_system(state: &MemoryAdminState) -> Result<Arc<MemorySystem>, Response> {
    match state {
        MemoryAdminState::Enabled(system) => Ok(system.clone()),
        MemoryAdminState::Optional(handle) => handle.read().await.clone().ok_or_else(|| {
            error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "memory system is disabled",
                "service_unavailable",
            )
        }),
    }
}

async fn list_entries(
    State(state): State<MemoryAdminState>,
    Query(query): Query<ListQuery>,
) -> Response {
    let Some(namespace) = query.namespace else {
        return bad_request("namespace is required");
    };
    if !validate_namespace(&namespace) {
        return bad_request("namespace is invalid");
    }
    let (limit, offset) = match clamp_pagination(query.limit, query.offset) {
        Ok(bounds) => bounds,
        Err(response) => return response,
    };
    let sort = match parse_sort(query.sort.as_deref(), query.order.as_deref()) {
        Ok(sort) => sort,
        Err(response) => return response,
    };
    let include_superseded = query.include_superseded;
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let page = {
        let store = Arc::clone(&system.store);
        let namespace = namespace.clone();
        match spawn_store_task(move || {
            store.list_entries_sorted(&namespace, limit, offset, include_superseded, sort)
        })
        .await
        {
            Ok(page) => page,
            Err(error) => return memory_error_response(error),
        }
    };
    Json(json!({
        "entries": page.entries,
        "total_count": page.total_count,
        "limit": page.limit,
        "offset": page.offset,
    }))
    .into_response()
}

/// Search memory content across namespaces through the FTS5 index (Req 4.1).
///
/// An empty or whitespace-only `q` falls back to the default filtered listing
/// inside [`MemoryStore::search_entries`], so it always answers 200. Filters
/// are validated here for actionable 400 responses before reaching the store,
/// where they would otherwise surface as configuration errors.
async fn search(
    State(state): State<MemoryAdminState>,
    Query(query): Query<SearchQuery>,
) -> Response {
    if let Some(namespace) = &query.namespace {
        if !validate_namespace(namespace) {
            return bad_request("namespace is invalid");
        }
    }
    if let Some(memory_type) = &query.memory_type {
        if !is_valid_memory_type(memory_type) {
            return bad_request("memory_type must be one of preference, fact, context, decision");
        }
    }
    let (limit, offset) = match clamp_pagination(query.limit, query.offset) {
        Ok(bounds) => bounds,
        Err(response) => return response,
    };
    let sort = match parse_sort(query.sort.as_deref(), query.order.as_deref()) {
        Ok(sort) => sort,
        Err(response) => return response,
    };
    let include_superseded = query.include_superseded;
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let query_text = query.q.as_deref().map(str::trim).unwrap_or("").to_owned();
    let page = {
        let store = Arc::clone(&system.store);
        let namespace = query.namespace.clone();
        let memory_type = query.memory_type.clone();
        match spawn_store_task(move || {
            store.search_entries_sorted(
                &query_text,
                namespace.as_deref(),
                memory_type.as_deref(),
                include_superseded,
                limit,
                offset,
                sort,
            )
        })
        .await
        {
            Ok(page) => page,
            // Sanitized filter failures (unreachable behind the pre-validation
            // above) still answer 400 actionable rather than 500.
            Err(error) => return memory_error_response(error),
        }
    };
    Json(json!({
        "entries": page.entries,
        "total_count": page.total_count,
        "limit": page.limit,
        "offset": page.offset,
    }))
    .into_response()
}

fn is_valid_memory_type(memory_type: &str) -> bool {
    matches!(memory_type, "preference" | "fact" | "context" | "decision")
}

fn memory_type_label(memory_type: MemoryType) -> &'static str {
    match memory_type {
        MemoryType::Preference => "preference",
        MemoryType::Fact => "fact",
        MemoryType::Context => "context",
        MemoryType::Decision => "decision",
    }
}

async fn create_entry(
    State(state): State<MemoryAdminState>,
    payload: Result<Json<CreateEntry>, JsonRejection>,
) -> Response {
    let Json(payload) = match payload {
        Ok(payload) => payload,
        Err(error) => return bad_request(&error.body_text()),
    };
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system
        .admin_create(payload.namespace, payload.content, payload.memory_type)
        .await
    {
        Ok(entry) => (StatusCode::CREATED, Json(entry)).into_response(),
        Err(AdminCreateError::InvalidNamespace) => bad_request("namespace is invalid"),
        Err(AdminCreateError::InvalidContent(message)) => bad_request(&message),
        Err(AdminCreateError::SensitiveContent) => error_response(
            StatusCode::BAD_REQUEST,
            "content contains sensitive information",
            "sensitive_content",
        ),
        Err(AdminCreateError::Scan(message)) => {
            error_response(StatusCode::INTERNAL_SERVER_ERROR, &message, "server_error")
        }
        Err(AdminCreateError::Memory(error)) => memory_error_response(error),
    }
}

/// Edit one stored entry in place (Req 1.1-1.4).
///
/// Validation and sensitive screening run inside [`MemorySystem::admin_edit`];
/// a missing id maps to 404 and actionable rejections to 400, matching the
/// create-entry error mapping.
async fn edit_entry(
    State(state): State<MemoryAdminState>,
    Path(id): Path<String>,
    payload: Result<Json<EditEntry>, JsonRejection>,
) -> Response {
    let id = match Uuid::parse_str(&id) {
        Ok(id) => id,
        Err(_) => return bad_request("entry id must be a UUID"),
    };
    let Json(payload) = match payload {
        Ok(payload) => payload,
        Err(error) => return bad_request(&error.body_text()),
    };
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system
        .admin_edit(id, &payload.content, memory_type_label(payload.memory_type))
        .await
    {
        Ok(Some(entry)) => Json(entry).into_response(),
        Ok(None) => error_response(StatusCode::NOT_FOUND, "memory entry not found", "not_found"),
        Err(AdminCreateError::InvalidNamespace) => bad_request("namespace is invalid"),
        Err(AdminCreateError::InvalidContent(message)) => bad_request(&message),
        Err(AdminCreateError::SensitiveContent) => error_response(
            StatusCode::BAD_REQUEST,
            "content contains sensitive information",
            "sensitive_content",
        ),
        Err(AdminCreateError::Scan(message)) => {
            error_response(StatusCode::INTERNAL_SERVER_ERROR, &message, "server_error")
        }
        Err(AdminCreateError::Memory(error)) => memory_error_response(error),
    }
}

async fn delete_entry(State(state): State<MemoryAdminState>, Path(id): Path<String>) -> Response {
    let id = match Uuid::parse_str(&id) {
        Ok(id) => id,
        Err(_) => return bad_request("entry id must be a UUID"),
    };
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system.admin_delete(id).await {
        Ok(true) => StatusCode::NO_CONTENT.into_response(),
        Ok(false) => error_response(StatusCode::NOT_FOUND, "memory entry not found", "not_found"),
        Err(error) => memory_error_response(error),
    }
}

/// Mark one entry as superseded by another (Req 2.1, 2.3).
///
/// Both ids must exist in the same namespace, the target must not already be
/// superseded, and self-supersede is rejected; missing ids map to 404, an
/// already-superseded target to 409, and a cross-namespace pair to 400,
/// following the conflict-status convention used by the virtual-keys admin API.
///
/// Handler-side validation narrows — but cannot fully close — the check-then-mark
/// race: two concurrent requests can both pass the active check, and the loser
/// returns via the post-mark re-check below (marked 0 with a superseded row →
/// 409). Full atomicity lands with the store-level checked update in
/// `mark_superseded`, owned by a separate change.
async fn supersede_entry(
    State(state): State<MemoryAdminState>,
    Path(id): Path<String>,
    payload: Result<Json<SupersedeEntry>, JsonRejection>,
) -> Response {
    let id = match Uuid::parse_str(&id) {
        Ok(id) => id,
        Err(_) => return bad_request("entry id must be a UUID"),
    };
    let Json(payload) = match payload {
        Ok(payload) => payload,
        Err(error) => return bad_request(&error.body_text()),
    };
    let superseded_by = match Uuid::parse_str(&payload.superseded_by) {
        Ok(id) => id,
        Err(_) => return bad_request("superseded_by must be a UUID"),
    };
    if superseded_by == id {
        return bad_request("an entry cannot supersede itself");
    }
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let (target, replacement) = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || {
            Ok((
                store.get_entry_by_id(id)?,
                store.get_entry_by_id(superseded_by)?,
            ))
        })
        .await
        {
            Ok(pair) => pair,
            Err(error) => return memory_error_response(error),
        }
    };
    let Some(target) = target else {
        return error_response(StatusCode::NOT_FOUND, "memory entry not found", "not_found");
    };
    let Some(replacement) = replacement else {
        return error_response(
            StatusCode::NOT_FOUND,
            "superseded_by entry not found",
            "not_found",
        );
    };
    if target.superseded_by.is_some() {
        return error_response(
            StatusCode::CONFLICT,
            "memory entry is already superseded",
            "already_superseded",
        );
    }
    if target.namespace != replacement.namespace {
        return bad_request("superseded_by entry must belong to the same namespace");
    }
    let marked = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.mark_superseded(&[id], superseded_by)).await {
            Ok(marked) => marked,
            Err(error) => return memory_error_response(error),
        }
    };
    let entry = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.get_entry_by_id(id)).await {
            Ok(entry) => entry,
            Err(error) => return memory_error_response(error),
        }
    };
    if marked == 0 {
        // Lost a race: another writer marked or deleted the row between the
        // active check and the update. Re-check to answer precisely.
        return match entry {
            Some(entry) if entry.superseded_by.is_some() => error_response(
                StatusCode::CONFLICT,
                "memory entry is already superseded",
                "already_superseded",
            ),
            _ => error_response(StatusCode::NOT_FOUND, "memory entry not found", "not_found"),
        };
    }
    // Superseded entries are not vector-eligible: remove the point.
    system.enqueue_vector_job(VectorJob::Delete {
        id,
        namespace: target.namespace.clone(),
    });
    match entry {
        Some(entry) => Json(json!({
            "marked_count": marked,
            "entry": entry,
        }))
        .into_response(),
        None => error_response(StatusCode::NOT_FOUND, "memory entry not found", "not_found"),
    }
}

/// Export every stored entry, superseded ones included, as one JSON document
/// (Req 5.1-5.2). Annotations travel on each entry through `updated_at` and
/// `superseded_by`.
async fn export(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let entries = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.export_all()).await {
            Ok(entries) => entries,
            Err(error) => return memory_error_response(error),
        }
    };
    Json(json!({
        "total": entries.len(),
        "entries": entries,
    }))
    .into_response()
}

/// Start one consolidation pass as a background job (Req 3.1) and return
/// immediately with 202, a job identifier, and the status URL.
///
/// The pass itself is delegated to
/// [`MemorySystem::start_consolidation_job`], which shares the context
/// construction and metric recording of the post-decay background hook
/// (Req 3.5). A manual operator trigger runs even while
/// `consolidation_enabled` is false; the only 503 is the unconfigured
/// case, when the provider/model pair does not resolve through the Req 3.7
/// fallback chain (`consolidation_provider` falling back to
/// `auto_extract_provider`). Failures inside the pass are per-batch and
/// surface through the status endpoint's error summary; only
/// infrastructure errors surface here, sanitized through the shared
/// `MemoryError` mapping.
async fn consolidate(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system.start_consolidation_job().await {
        Ok(job_id) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "job_id": job_id,
                "status_url": "/admin/memory/consolidation/status",
            })),
        )
            .into_response(),
        Err(MemoryError::Config(_)) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "consolidation provider is not configured",
            "consolidation_unavailable",
        ),
        Err(MemoryError::Conflict(_)) => error_response(
            StatusCode::CONFLICT,
            "consolidation already in progress",
            "consolidation_in_progress",
        ),
        Err(error) => memory_error_response(error),
    }
}

/// Content-free status of the most recent consolidation job (Req 3.3):
/// job id, state, timestamps, namespace/batch progress counters, and a
/// stable snake_case error-class summary. Never memory content or
/// secrets (C9). Answers 404-shaped `{"job": null}` before any trigger.
async fn consolidation_status(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system.consolidation_job_status().await {
        Some(status) => Json(status).into_response(),
        None => Json(json!({ "job": null })).into_response(),
    }
}

async fn clear_namespace(
    State(state): State<MemoryAdminState>,
    Path(namespace): Path<String>,
) -> Response {
    if !validate_namespace(&namespace) {
        return bad_request("namespace is invalid");
    }
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system.admin_clear(&namespace).await {
        Ok(deleted_count) => Json(json!({ "deleted_count": deleted_count })).into_response(),
        Err(error) => memory_error_response(error),
    }
}

async fn stats(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let stats = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.stats()).await {
            Ok(stats) => stats,
            Err(error) => return memory_error_response(error),
        }
    };
    {
        // Last-pass consolidation summary (Req 3.6); present only after a
        // pass — manual or post-decay — has completed at least once.
        let consolidation = system.metrics.last_consolidation_pass().map(|pass| {
            json!({
                "merged": pass.counts.merged,
                "superseded": pass.counts.superseded,
                "kept": pass.counts.kept,
                "pruned": pass.counts.pruned,
                "skipped_batches": pass.counts.skipped_batches,
                "provider_errors": pass.counts.provider_errors,
                "last_run": pass.completed_at,
            })
        });
        Json(json!({
            "total_count": stats.total_count,
            "memories_per_namespace": stats.memories_per_namespace,
            "average_relevance_score": stats.average_relevance_score,
            "storage_size_bytes": stats.storage_size_bytes,
            "last_decay_cycle": stats.last_decay_cycle,
            "consolidation": consolidation,
            // Categories, counts and provider identity only: no patterns,
            // credentials or provider endpoints.
            "sensitive_protection": system.sensitive_protection_summary().await,
            // State, error class and attempt counters only.
            "vector_status": system.vector_status(),
        }))
        .into_response()
    }
}

async fn namespaces(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let namespaces = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.list_namespaces()).await {
            Ok(namespaces) => namespaces,
            Err(error) => return memory_error_response(error),
        }
    };
    Json(
        namespaces
            .into_iter()
            .map(|item| {
                json!({
                    "namespace": item.namespace,
                    "context_kind": item.context_kind,
                    "display_name": item.display_name,
                    "client_name": item.client_name,
                    "entry_count": item.entry_count,
                    "last_activity": item.last_activity,
                })
            })
            .collect::<Vec<_>>(),
    )
    .into_response()
}

async fn projects(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let projects = {
        let store = Arc::clone(&system.store);
        match spawn_store_task(move || store.list_namespaces()).await {
            Ok(projects) => projects,
            Err(error) => return memory_error_response(error),
        }
    };
    Json(Value::Array(
        projects
            .into_iter()
            .map(|project| {
                json!({
                    "namespace": project.namespace,
                    "context_kind": project.context_kind,
                    "display_name": project.display_name,
                    "client_name": project.client_name,
                    "entry_count": project.entry_count,
                    "last_activity": project.last_activity,
                })
            })
            .collect(),
    ))
    .into_response()
}

async fn recreate_qdrant_collection(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    let Some(qdrant_config) = system.config.read().await.qdrant.clone() else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "Qdrant is not configured in memory settings",
            "not_configured",
        );
    };
    // Deletes through the same authenticated connector the tier uses, then
    // queues every entry and restarts the connection supervisor.
    match system.recreate_vector_collection().await {
        Ok(()) => (
            StatusCode::OK,
            Json(json!({ "message": recreate_message(&qdrant_config.qdrant_collection) })),
        )
            .into_response(),
        Err(VectorRecreateError::NotConfigured) => error_response(
            StatusCode::BAD_REQUEST,
            "Qdrant is not configured in memory settings",
            "not_configured",
        ),
        Err(VectorRecreateError::Failed(message)) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &format!("Failed to delete Qdrant collection: {message}"),
            "qdrant_delete_error",
        ),
    }
}

/// What the recreate endpoint actually did (F18.3).
fn recreate_message(collection: &str) -> String {
    format!(
        "Qdrant collection '{collection}' deleted; the vector tier is reinitializing and every entry is queued for re-indexing. Lexical retrieval stays available."
    )
}

/// One bounded reconciliation pass (`POST /admin/memory/qdrant/reconcile`):
/// deletes points no active entry owns and queues unindexed entries.
/// 503 while the vector tier is not ready.
async fn reconcile_qdrant_vectors(State(state): State<MemoryAdminState>) -> Response {
    let system = match resolve_system(&state).await {
        Ok(system) => system,
        Err(response) => return response,
    };
    match system.reconcile_vectors().await {
        Ok(report) => Json(report).into_response(),
        Err(VectorReconcileError::NotReady) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "the memory vector tier is not ready; see vector_status in /admin/memory/stats",
            "vector_tier_unavailable",
        ),
        Err(VectorReconcileError::Memory(error)) => memory_error_response(error),
    }
}

fn bad_request(message: &str) -> Response {
    error_response(StatusCode::BAD_REQUEST, message, "invalid_request")
}

/// Centralized `MemoryError` → HTTP mapping for store failures.
///
/// [`MemoryError::Config`] carries actionable filter/validation messages and
/// maps to 400; [`MemoryError::Conflict`] carries sanitized state-conflict
/// messages and maps to 409, matching the supersede endpoint's
/// `already_superseded` convention; everything else is infrastructure failure
/// and maps to 500 sanitized. Route-specific exceptions (consolidate's
/// unconfigured-provider 503) are matched before delegating here.
fn memory_error_response(error: MemoryError) -> Response {
    match error {
        MemoryError::Config(message) => bad_request(&message),
        MemoryError::Conflict(message) => {
            error_response(StatusCode::CONFLICT, message, "already_superseded")
        }
        error => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &error.to_string(),
            "server_error",
        ),
    }
}

fn error_response(status: StatusCode, message: &str, error_type: &str) -> Response {
    (
        status,
        Json(json!({ "error": { "message": message, "type": error_type } })),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::{
        body::{to_bytes, Body},
        http::Request,
    };
    use serde_json::Value;
    use tower::ServiceExt;

    use super::*;
    use crate::memory::{
        MemoryConfig, MemoryExtractionProvider, MemoryExtractionProviderError,
        MemoryExtractionProviderRequest, StructuredMemoryCandidate,
    };

    async fn system() -> Arc<MemorySystem> {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            ..MemoryConfig::default()
        };
        Arc::new(MemorySystem::new(config, None, None).await.unwrap())
    }

    async fn request(
        app: Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut builder = Request::builder().method(method).uri(uri);
        let body = match body {
            Some(body) => {
                builder = builder.header("content-type", "application/json");
                Body::from(serde_json::to_vec(&body).unwrap())
            }
            None => Body::empty(),
        };
        let response = app.oneshot(builder.body(body).unwrap()).await.unwrap();
        let status = response.status();
        let bytes = to_bytes(response.into_body(), 64 * 1024).await.unwrap();
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, value)
    }

    fn entry(namespace: &str, content: &str, memory_type: &str) -> Value {
        json!({
            "namespace": namespace,
            "content": content,
            "memory_type": memory_type,
        })
    }

    #[tokio::test]
    async fn create_list_and_page_entries() {
        let app = routes(system().await);
        let (status, created) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::alpha", "first useful fact", "fact")),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(created["relevance_score"], 1.0);

        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::alpha", "second useful fact", "context")),
        )
        .await;
        let (status, page) = request(
            app,
            "GET",
            "/entries?namespace=user%3A%3Aalpha&limit=1&offset=1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 2);
        assert_eq!(page["limit"], 1);
        assert_eq!(page["offset"], 1);
        assert_eq!(page["entries"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn list_and_search_sort_by_requested_column() {
        let app = routes(system().await);
        for content in ["bravo sortable fact", "alpha sortable fact", "Charlie sortable fact"] {
            let (status, _) = request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry("user::sorted", content, "fact")),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED);
        }
        let contents = |page: &Value| -> Vec<String> {
            page["entries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["content"].as_str().unwrap().to_owned())
                .collect()
        };
        let (status, page) = request(
            app.clone(),
            "GET",
            "/entries?namespace=user%3A%3Asorted&sort=content&order=asc",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            contents(&page),
            ["alpha sortable fact", "bravo sortable fact", "Charlie sortable fact"]
        );
        let (status, page) = request(
            app.clone(),
            "GET",
            "/search?q=sortable&sort=content&order=desc&limit=2&offset=1",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 3);
        assert_eq!(contents(&page), ["bravo sortable fact", "alpha sortable fact"]);
        for uri in [
            "/entries?namespace=user%3A%3Asorted&sort=content%3B%20DROP%20TABLE%20memories",
            "/entries?namespace=user%3A%3Asorted&sort=content&order=sideways",
            "/search?q=sortable&sort=actions",
        ] {
            let (status, body) = request(app.clone(), "GET", uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "uri: {uri}");
            assert_eq!(body["error"]["type"], "invalid_request");
        }
    }

    #[tokio::test]
    async fn delete_is_exact_and_reports_not_found() {
        let app = routes(system().await);
        let (_, created) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::delete", "delete this fact", "fact")),
        )
        .await;
        let uri = format!("/entries/{}", created["id"].as_str().unwrap());
        let (status, body) = request(app.clone(), "DELETE", &uri, None).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_null());
        let (status, body) = request(app, "DELETE", &uri, None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["error"]["type"], "not_found");
    }

    #[tokio::test]
    async fn clear_uses_percent_decoded_exact_namespace_and_rejects_wildcards() {
        let app = routes(system().await);
        for namespace in ["user::one", "user::one-extra"] {
            request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry(namespace, "namespace test fact", "fact")),
            )
            .await;
        }
        let (status, body) =
            request(app.clone(), "DELETE", "/namespaces/user%3A%3Aone", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["deleted_count"], 1);
        let (_, page) = request(
            app.clone(),
            "GET",
            "/entries?namespace=user%3A%3Aone-extra",
            None,
        )
        .await;
        assert_eq!(page["total_count"], 1);
        let (status, _) = request(app, "DELETE", "/namespaces/user%3A%3A%2A", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn stats_and_projects_reflect_stored_entries() {
        let app = routes(system().await);
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry(
                "user::alpha::project::abc123",
                "project decision retained",
                "decision",
            )),
        )
        .await;
        let (status, stats) = request(app.clone(), "GET", "/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stats["total_count"], 1);
        assert_eq!(
            stats["memories_per_namespace"]["user::alpha::project::abc123"],
            1
        );
        let (status, projects) = request(app, "GET", "/projects", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(projects.as_array().unwrap().len(), 1);
        assert_eq!(projects[0]["entry_count"], 1);
    }

    #[tokio::test]
    async fn stats_report_sensitive_protection_without_patterns() {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            custom_sensitive_patterns: vec!["ZETA-[0-9]{4}".to_owned()],
            ..MemoryConfig::default()
        };
        let app = routes(Arc::new(MemorySystem::new(config, None, None).await.unwrap()));
        let (status, stats) = request(app, "GET", "/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        let protection = &stats["sensitive_protection"];
        assert_eq!(protection["custom_pattern_count"], 1);
        assert_eq!(protection["selection_status"], "none");
        assert_eq!(protection["pii_provider"], Value::Null);
        assert_eq!(protection["failure_policy"], "fail_closed");
        assert_eq!(protection["allow_sensitive_storage"], false);
        let categories = protection["builtin_categories"].as_array().unwrap();
        for category in ["email", "phone", "national_id", "payment_card", "api_key"] {
            assert!(categories.iter().any(|value| value == category), "{category}");
        }
        assert!(!stats.to_string().contains("ZETA"), "patterns are never exposed");
    }

    #[tokio::test]
    async fn invalid_requests_are_json_errors() {
        let app = routes(system().await);
        let (status, body) = request(app.clone(), "GET", "/entries", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request");
        for invalid in [
            entry("user::*", "valid content", "fact"),
            entry("user::alpha", "tiny", "fact"),
            entry("user::alpha", "valid content", "unknown"),
        ] {
            let (status, body) = request(app.clone(), "POST", "/entries", Some(invalid)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert!(body["error"]["message"].is_string());
        }
    }

    /// F8.2 / F8.3: the four documented types are accepted; `correction`
    /// (formerly documented) is rejected with a message naming every
    /// accepted value, on create and on edit.
    #[tokio::test]
    async fn supported_memory_types_are_accepted_and_correction_is_rejected() {
        let app = routes(system().await);
        let accepted = ["preference", "fact", "context", "decision"];
        let mut last_id = String::new();
        for memory_type in accepted {
            let (status, created) = request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry(
                    "user::types",
                    &format!("documented {memory_type} type entry"),
                    memory_type,
                )),
            )
            .await;
            assert_eq!(status, StatusCode::CREATED, "{memory_type}");
            assert_eq!(created["memory_type"], memory_type);
            last_id = created["id"].as_str().unwrap().to_owned();
        }
        let edit = json!({"content": "corrected entry text here", "memory_type": "correction"});
        for (method, uri, body) in [
            (
                "POST",
                "/entries".to_owned(),
                entry("user::types", "a correction entry text", "correction"),
            ),
            ("PATCH", format!("/entries/{last_id}"), edit),
        ] {
            let (status, body) = request(app.clone(), method, &uri, Some(body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{method} {uri}");
            assert_eq!(body["error"]["type"], "invalid_request");
            let message = body["error"]["message"].as_str().unwrap();
            assert!(message.contains("correction"), "{message}");
            for memory_type in accepted {
                assert!(message.contains(&format!("`{memory_type}`")), "{message}");
            }
        }
        let (_, page) = request(app, "GET", "/entries?namespace=user%3A%3Atypes", None).await;
        assert_eq!(
            page["total_count"], 4,
            "the rejected requests stored nothing"
        );
    }

    #[tokio::test]
    async fn sensitive_content_is_rejected_before_storage() {
        let app = routes(system().await);
        let (status, body) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry(
                "user::secure",
                "my api secret sk-abcdefghijklmnopqrstuvwxyz123456",
                "fact",
            )),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "sensitive_content");
        let (_, page) = request(app, "GET", "/entries?namespace=user%3A%3Asecure", None).await;
        assert_eq!(page["total_count"], 0);
    }

    #[tokio::test]
    async fn optional_disabled_state_returns_json_503() {
        let handle: OptionalMemorySystem = Arc::new(RwLock::new(None));
        let app = routes(handle);
        for (method, uri) in [
            ("GET", "/entries?namespace=user%3A%3Aalpha"),
            ("GET", "/stats"),
            ("GET", "/projects"),
            ("GET", "/search?q=anything"),
            ("GET", "/export"),
            ("POST", "/consolidate"),
            ("DELETE", &format!("/entries/{}", Uuid::new_v4())),
            ("DELETE", "/namespaces/user%3A%3Aalpha"),
        ] {
            let (status, body) = request(app.clone(), method, uri, None).await;
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(body["error"]["type"], "service_unavailable");
        }
        let (status, body) = request(
            app,
            "POST",
            &format!("/entries/{}/supersede", Uuid::new_v4()),
            Some(json!({"superseded_by": Uuid::new_v4().to_string()})),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["type"], "service_unavailable");
    }

    #[tokio::test]
    async fn edit_updates_entry_and_reports_errors() {
        let app = routes(system().await);
        let (_, created) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::edit", "original useful fact", "fact")),
        )
        .await;
        let uri = format!("/entries/{}", created["id"].as_str().unwrap());
        let (status, updated) = request(
            app.clone(),
            "PATCH",
            &uri,
            Some(json!({"content": "revised useful fact", "memory_type": "decision"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(updated["content"], "revised useful fact");
        assert_eq!(updated["memory_type"], "decision");
        let updated_at = updated["updated_at"]
            .as_str()
            .expect("updated_at must be an RFC 3339 string");
        assert!(chrono::DateTime::parse_from_rfc3339(updated_at).is_ok());

        let (status, body) = request(
            app.clone(),
            "PATCH",
            &uri,
            Some(json!({"content": "tiny", "memory_type": "fact"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]["message"].is_string());

        let missing = format!("/entries/{}", Uuid::new_v4());
        let (status, body) = request(
            app,
            "PATCH",
            &missing,
            Some(json!({"content": "valid realistic content", "memory_type": "fact"})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["error"]["type"], "not_found");
    }

    #[tokio::test]
    async fn search_matches_filters_and_falls_back_on_empty_query() {
        let app = routes(system().await);
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::one", "kubernetes cluster fact", "fact")),
        )
        .await;
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry(
                "user::two",
                "unrelated preference text",
                "preference",
            )),
        )
        .await;
        let (status, page) = request(app.clone(), "GET", "/search?q=kubernetes", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 1);
        assert_eq!(page["entries"].as_array().unwrap().len(), 1);
        assert!(page["entries"][0]["content"]
            .as_str()
            .unwrap()
            .contains("kubernetes"));

        let (status, page) = request(app.clone(), "GET", "/search?q=", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 2);

        let (status, page) = request(
            app.clone(),
            "GET",
            "/search?q=&memory_type=preference",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 1);

        let (status, body) =
            request(app.clone(), "GET", "/search?q=x&memory_type=bogus", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request");

        let (status, _) = request(
            app.clone(),
            "GET",
            "/search?q=x&namespace=user%3A%3A%2A",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn export_returns_single_document_with_total() {
        let app = routes(system().await);
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::beta", "beta export content", "fact")),
        )
        .await;
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::alpha", "alpha export content", "fact")),
        )
        .await;
        let (status, document) = request(app, "GET", "/export", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(document["total"], 2);
        assert_eq!(document["entries"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn supersede_marks_entry_and_validates_ids() {
        let app = routes(system().await);
        let (_, target) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::supersede", "outdated fact content", "fact")),
        )
        .await;
        let (_, replacement) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::supersede", "replacement fact content", "fact")),
        )
        .await;
        let uri = format!("/entries/{}/supersede", target["id"].as_str().unwrap());
        let (status, body) = request(
            app.clone(),
            "POST",
            &uri,
            Some(json!({"superseded_by": replacement["id"].as_str().unwrap()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["marked_count"], 1);
        assert_eq!(body["entry"]["superseded_by"], replacement["id"]);

        let (status, body) = request(
            app.clone(),
            "POST",
            &uri,
            Some(json!({"superseded_by": replacement["id"].as_str().unwrap()})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"]["type"], "already_superseded");

        let missing = format!("/entries/{}/supersede", Uuid::new_v4());
        let (status, body) = request(
            app.clone(),
            "POST",
            &missing,
            Some(json!({"superseded_by": replacement["id"].as_str().unwrap()})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(body["error"]["type"], "not_found");

        let missing_by = format!("/entries/{}/supersede", replacement["id"].as_str().unwrap());
        let (status, _) = request(
            app,
            "POST",
            &missing_by,
            Some(json!({"superseded_by": Uuid::new_v4().to_string()})),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn supersede_rejects_self_and_cross_namespace_pairs() {
        let app = routes(system().await);
        let (_, target) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::same", "same namespace fact", "fact")),
        )
        .await;
        let (_, other_namespace) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::other", "other namespace fact", "fact")),
        )
        .await;
        let uri = format!("/entries/{}/supersede", target["id"].as_str().unwrap());

        let (status, body) = request(
            app.clone(),
            "POST",
            &uri,
            Some(json!({"superseded_by": target["id"].as_str().unwrap()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request");

        let (status, body) = request(
            app,
            "POST",
            &uri,
            Some(json!({"superseded_by": other_namespace["id"].as_str().unwrap()})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("namespace"));
    }

    #[tokio::test]
    async fn pagination_out_of_range_is_actionable_400() {
        let app = routes(system().await);
        for uri in [
            "/entries?namespace=user%3A%3Aalpha&limit=0",
            "/entries?namespace=user%3A%3Aalpha&limit=201",
            "/entries?namespace=user%3A%3Aalpha&offset=1000001",
            "/search?q=x&limit=0",
            "/search?q=x&limit=201",
            "/search?q=x&offset=1000001",
        ] {
            let (status, body) = request(app.clone(), "GET", uri, None).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "uri: {uri}");
            assert_eq!(body["error"]["type"], "invalid_request");
        }
        let (status, _) = request(
            app,
            "GET",
            "/entries?namespace=user%3A%3Aalpha&limit=200&offset=1000000",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn list_includes_superseded_only_when_requested() {
        let app = routes(system().await);
        let (_, target) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::history", "first history fact", "fact")),
        )
        .await;
        let (_, replacement) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::history", "second history fact", "fact")),
        )
        .await;
        request(
            app.clone(),
            "POST",
            &format!("/entries/{}/supersede", target["id"].as_str().unwrap()),
            Some(json!({"superseded_by": replacement["id"].as_str().unwrap()})),
        )
        .await;
        let (status, page) = request(
            app.clone(),
            "GET",
            "/entries?namespace=user%3A%3Ahistory",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 1);

        let (status, page) = request(
            app,
            "GET",
            "/entries?namespace=user%3A%3Ahistory&include_superseded=true",
            None,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 2);
        assert!(page["entries"]
            .as_array()
            .unwrap()
            .iter()
            .any(|entry| { entry["superseded_by"].is_string() }));
    }

    #[tokio::test]
    async fn consolidate_reports_unavailable_without_resolvable_pair() {
        let app = routes(system().await);
        let (status, body) = request(app, "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["type"], "consolidation_unavailable");

        // A provider name without a model does not resolve the Req 3.7 pair.
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            auto_extract_provider: "test-provider".to_owned(),
            ..MemoryConfig::default()
        };
        let configured = Arc::new(MemorySystem::new(config, None, None).await.unwrap());
        let app = routes(configured);
        let (status, body) = request(app, "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["type"], "consolidation_unavailable");
    }

    /// Fake provider that merges every batch it is asked about, mirroring the
    /// consolidation.rs test fakes: decisions travel as candidate contents.
    struct FakeConsolidationProvider;

    #[async_trait::async_trait]
    impl MemoryExtractionProvider for FakeConsolidationProvider {
        async fn extract(
            &self,
            request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            let payload: Value = serde_json::from_str(&request.messages[0].content).unwrap();
            let source_ids: Vec<String> = payload["entries"]
                .as_array()
                .unwrap()
                .iter()
                .map(|entry| entry["id"].as_str().unwrap().to_owned())
                .collect();
            let decision = json!([{
                "action": "merge",
                "source_ids": source_ids,
                "merged_content": "merged consolidation fact",
            }])
            .to_string();
            Ok(vec![StructuredMemoryCandidate {
                content: decision,
                memory_type: MemoryType::Fact,
            }])
        }
    }

    /// Fake provider whose every call fails, used to assert the failed job
    /// state and the content-free error summary.
    struct AlwaysFailingConsolidationProvider;

    #[async_trait::async_trait]
    impl MemoryExtractionProvider for AlwaysFailingConsolidationProvider {
        async fn extract(
            &self,
            _request: MemoryExtractionProviderRequest,
        ) -> Result<Vec<StructuredMemoryCandidate>, MemoryExtractionProviderError> {
            Err(
                MemoryExtractionProviderError::new("provider exploded with secret sk-xyz detail")
                    .with_error_class("upstream_http_502"),
            )
        }
    }

    async fn consolidation_system(config: MemoryConfig) -> Arc<MemorySystem> {
        Arc::new(
            MemorySystem::new(config, None, Some(Arc::new(FakeConsolidationProvider)))
                .await
                .unwrap(),
        )
    }

    /// Poll `/consolidation/status` until the job reaches a terminal state.
    async fn wait_for_terminal_consolidation(app: &Router) -> Value {
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let (status, body) =
                    request(app.clone(), "GET", "/consolidation/status", None).await;
                assert_eq!(status, StatusCode::OK);
                let state = body["state"].as_str().unwrap_or_default();
                if state == "completed" || state == "failed" {
                    return body;
                }
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("consolidation job must reach a terminal state")
    }

    #[tokio::test]
    async fn consolidate_starts_background_job_and_status_reports_completion() {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            consolidation_provider: "fake-provider".to_owned(),
            consolidation_model: "fake-model".to_owned(),
            ..MemoryConfig::default()
        };
        let app = routes(consolidation_system(config).await);
        for content in [
            "the deploy target is fly.io eu-west",
            "the deploy target is fly.io eu-west region",
        ] {
            request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry("user::dup", content, "fact")),
            )
            .await;
        }

        // No job yet: status answers a null job placeholder.
        let (status, body) = request(app.clone(), "GET", "/consolidation/status", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(body["job"].is_null());

        let (status, stats) = request(app.clone(), "GET", "/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        assert!(stats["consolidation"].is_null());

        // 202 + job id immediately; the pass runs in the background.
        let (status, started) = request(app.clone(), "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let job_id = started["job_id"].as_str().unwrap().to_owned();
        assert!(!job_id.is_empty());
        assert_eq!(started["status_url"], "/admin/memory/consolidation/status");

        // The background pass completes; poll the status endpoint until the
        // job reaches a terminal state.
        let body = wait_for_terminal_consolidation(&app).await;
        assert_eq!(body["job_id"], job_id);
        assert_eq!(body["state"], "completed");
        assert!(body["started_at"].is_string());
        assert!(body["finished_at"].is_string());
        assert_eq!(body["namespaces_total"], 1);
        assert_eq!(body["namespaces_done"], 1);
        assert_eq!(body["batches_total"], 1);
        assert_eq!(body["batches_done"], 1);
        assert_eq!(body["counts"]["merged"], 1);
        assert_eq!(body["counts"]["superseded"], 2);
        assert_eq!(body["counts"]["kept"], 0);
        assert_eq!(body["counts"]["skipped_batches"], 0);
        assert_eq!(body["counts"]["provider_errors"], 0);
        assert!(body.get("error_summary").is_none());
        assert!(body.get("provider_error_classes").is_none());
        assert!(body.get("last_error_trace_id").is_none());

        let (status, stats) = request(app, "GET", "/stats", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(stats["consolidation"]["merged"], 1);
        assert_eq!(stats["consolidation"]["superseded"], 2);
        assert_eq!(stats["consolidation"]["kept"], 0);
        assert_eq!(stats["consolidation"]["skipped_batches"], 0);
        assert_eq!(stats["consolidation"]["provider_errors"], 0);
        assert!(stats["consolidation"]["last_run"].is_string());
    }

    #[tokio::test]
    async fn consolidate_resolves_pair_through_auto_extract_fallback() {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            auto_extract_provider: "fake-provider".to_owned(),
            auto_extract_model: "fake-model".to_owned(),
            ..MemoryConfig::default()
        };
        let app = routes(consolidation_system(config).await);
        request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry(
                "user::fallback",
                "rust is the primary language here",
                "fact",
            )),
        )
        .await;
        let (status, started) = request(app.clone(), "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        assert!(started["job_id"].is_string());
        let body = wait_for_terminal_consolidation(&app).await;
        assert_eq!(body["state"], "completed");
        assert_eq!(body["counts"]["merged"], 0);
        assert_eq!(body["counts"]["superseded"], 0);
        assert_eq!(body["counts"]["kept"], 1);
    }

    #[tokio::test]
    async fn consolidate_reports_conflict_while_pass_is_running() {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            consolidation_provider: "fake-provider".to_owned(),
            consolidation_model: "fake-model".to_owned(),
            ..MemoryConfig::default()
        };
        let system = consolidation_system(config).await;
        // Hold the shared pass gate as a background pass would, so the manual
        // trigger must answer 409 instead of racing the running pass.
        let _gate = system.consolidation_pass_gate.try_lock().unwrap();
        let app = routes(Arc::clone(&system));
        let (status, body) = request(app, "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"]["type"], "consolidation_in_progress");
    }

    #[tokio::test]
    async fn consolidation_status_reports_failed_with_content_free_error_summary() {
        let config = MemoryConfig {
            database_path: ":memory:".to_owned(),
            consolidation_provider: "fake-provider".to_owned(),
            consolidation_model: "fake-model".to_owned(),
            ..MemoryConfig::default()
        };
        let system = Arc::new(
            MemorySystem::new(
                config,
                None,
                Some(Arc::new(AlwaysFailingConsolidationProvider)),
            )
            .await
            .unwrap(),
        );
        let app = routes(Arc::clone(&system));
        // Two near-duplicate entries form one batch so the failing provider
        // fails the only batch and the pass reports `failed`.
        for content in [
            "the deploy target is fly.io eu-west",
            "the deploy target is fly.io eu-west region",
        ] {
            request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry("user::failing", content, "fact")),
            )
            .await;
        }
        let (status, _started) = request(app.clone(), "POST", "/consolidate", None).await;
        assert_eq!(status, StatusCode::ACCEPTED);
        let body = wait_for_terminal_consolidation(&app).await;
        assert_eq!(body["state"], "failed");
        assert_eq!(body["counts"]["provider_errors"], 1);
        let summary = body["error_summary"].as_array().expect("error summary");
        assert_eq!(summary.len(), 1);
        assert_eq!(summary[0]["class"], "provider_error");
        assert_eq!(summary[0]["count"], 1);
        let classes = body["provider_error_classes"]
            .as_array()
            .expect("provider error classes");
        assert_eq!(classes.len(), 1);
        assert_eq!(classes[0]["class"], "upstream_http_502");
        assert_eq!(classes[0]["count"], 1);
        assert!(body.get("last_error_trace_id").is_none());
        let serialized = serde_json::to_string(&body).unwrap();
        assert!(
            !serialized.contains("fly.io"),
            "status payload must never leak memory content (C9)"
        );
        assert!(
            !serialized.contains("secret"),
            "status payload must never leak provider error detail (C9)"
        );
        assert!(
            !serialized.contains("sk-"),
            "status payload must never leak secrets (C9)"
        );
    }

    #[tokio::test]
    async fn edit_reports_conflict_for_superseded_entry() {
        let app = routes(system().await);
        let (_, created) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::superseded", "first useful fact", "fact")),
        )
        .await;
        let (_, replacement) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::superseded", "second useful fact", "fact")),
        )
        .await;
        let target_uri = format!("/entries/{}", created["id"].as_str().unwrap());
        request(
            app.clone(),
            "POST",
            &format!("/entries/{}/supersede", created["id"].as_str().unwrap()),
            Some(json!({"superseded_by": replacement["id"].as_str().unwrap()})),
        )
        .await;
        let (status, body) = request(
            app,
            "PATCH",
            &target_uri,
            Some(json!({"content": "revised useful fact", "memory_type": "fact"})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"]["type"], "already_superseded");
    }

    #[tokio::test]
    async fn create_rejects_content_under_three_words() {
        let app = routes(system().await);
        for content in ["Hello", "two words"] {
            let (status, body) = request(
                app.clone(),
                "POST",
                "/entries",
                Some(entry("user::create-words", content, "fact")),
            )
            .await;
            assert_eq!(status, StatusCode::BAD_REQUEST);
            assert_eq!(body["error"]["type"], "invalid_request");
            assert_eq!(body["error"]["message"], "content must be at least 3 words");
        }
        let (_, page) = request(
            app,
            "GET",
            "/entries?namespace=user%3A%3Acreate-words",
            None,
        )
        .await;
        assert_eq!(page["total_count"], 0);
    }

    #[tokio::test]
    async fn legacy_one_word_rows_remain_manageable() {
        let system = system().await;
        let legacy = |id: u128, content: &str| crate::memory::MemoryEntry {
            id: Uuid::from_u128(id),
            namespace: "user::legacy".to_owned(),
            content: content.to_owned(),
            memory_type: MemoryType::Fact,
            relevance_score: 0.5,
            created_at: chrono::Utc::now(),
            last_accessed_at: chrono::Utc::now(),
            access_count: 0,
            source_request_id: None,
            updated_at: None,
            superseded_by: None,
        };
        // Rows written before the word rule still load: the store keeps only
        // the character bounds.
        for (id, content) in [(1, "Hello"), (2, "World"), (3, "Kubernetes")] {
            system
                .store
                .store_entry(crate::memory::MemoryEntryInput::Entry(legacy(id, content)), None)
                .unwrap();
        }
        let app = routes(system.clone());

        let (status, page) =
            request(app.clone(), "GET", "/entries?namespace=user%3A%3Alegacy", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total_count"], 3);

        let (status, edited) = request(
            app.clone(),
            "PATCH",
            &format!("/entries/{}", Uuid::from_u128(1)),
            Some(json!({"content": "Hello means greeting the team", "memory_type": "fact"})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(edited["content"], "Hello means greeting the team");

        let (status, superseded) = request(
            app.clone(),
            "POST",
            &format!("/entries/{}/supersede", Uuid::from_u128(2)),
            Some(json!({"superseded_by": Uuid::from_u128(1).to_string()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(superseded["entry"]["superseded_by"], Uuid::from_u128(1).to_string());

        let (status, _) = request(
            app.clone(),
            "DELETE",
            &format!("/entries/{}", Uuid::from_u128(3)),
            None,
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(system.store.get_entry_by_id(Uuid::from_u128(3)).unwrap().is_none());
        assert_eq!(system.store.namespace_generation("user::legacy").unwrap(), 3);
    }

    #[tokio::test]
    async fn edit_rejects_single_word_content() {
        let app = routes(system().await);
        let (_, created) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::edit-words", "original useful fact", "fact")),
        )
        .await;
        let uri = format!("/entries/{}", created["id"].as_str().unwrap());
        let (status, body) = request(
            app,
            "PATCH",
            &uri,
            Some(json!({"content": "sufficiently-long-word", "memory_type": "fact"})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "invalid_request");
    }

    /// In-memory tier with scroll support for the vector admin routes.
    #[derive(Default)]
    struct PointTier {
        points: std::sync::Mutex<std::collections::BTreeMap<Uuid, String>>,
    }

    #[async_trait::async_trait]
    impl crate::memory::MemoryVectorTier for PointTier {
        async fn index(&self, entry: &crate::memory::MemoryEntry) -> Result<(), MemoryError> {
            self.points
                .lock()
                .unwrap()
                .insert(entry.id, entry.namespace.clone());
            Ok(())
        }

        async fn search(
            &self,
            _query: &str,
            _namespaces: &[String],
            _limit: usize,
        ) -> Result<Vec<crate::memory::VectorMatch>, MemoryError> {
            Ok(Vec::new())
        }

        async fn delete_entry(&self, id: Uuid) -> Result<(), MemoryError> {
            self.points.lock().unwrap().remove(&id);
            Ok(())
        }

        async fn scroll_point_ids(
            &self,
            _offset: Option<Uuid>,
            _limit: usize,
        ) -> Result<crate::memory::VectorPointPage, MemoryError> {
            Ok(crate::memory::VectorPointPage {
                points: self
                    .points
                    .lock()
                    .unwrap()
                    .iter()
                    .map(|(id, namespace)| crate::memory::VectorPoint {
                        id: *id,
                        namespace: Some(namespace.clone()),
                    })
                    .collect(),
                next_offset: None,
            })
        }
    }

    struct PointConnector(Arc<PointTier>);

    #[async_trait::async_trait]
    impl crate::memory::VectorTierConnector for PointConnector {
        async fn connect(
            &self,
        ) -> Result<
            Arc<dyn crate::memory::MemoryVectorTier>,
            (crate::memory::VectorErrorClass, String),
        > {
            Ok(Arc::clone(&self.0) as Arc<dyn crate::memory::MemoryVectorTier>)
        }
    }

    fn qdrant_memory_config() -> MemoryConfig {
        MemoryConfig {
            database_path: ":memory:".to_owned(),
            qdrant: Some(crate::memory::MemoryQdrantConfig {
                qdrant_url: "http://127.0.0.1:6334".to_owned(),
                embedding_provider: "embeddings".to_owned(),
                embedding_model: "text-embedding-3-small".to_owned(),
                ..Default::default()
            }),
            ..MemoryConfig::default()
        }
    }

    async fn wait_for_points(tier: &PointTier, expected: &[Uuid]) {
        let expected = expected.iter().copied().collect::<std::collections::BTreeSet<_>>();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            loop {
                let points = tier.points.lock().unwrap().keys().copied().collect::<std::collections::BTreeSet<_>>();
                if points == expected {
                    return;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("points {:?} != {expected:?}", tier.points.lock().unwrap()));
    }

    #[tokio::test]
    async fn supersede_removes_the_superseded_point() {
        let tier = Arc::new(PointTier::default());
        let system = Arc::new(
            MemorySystem::new_with_vector(
                qdrant_memory_config(),
                None,
                None,
                Some(tier.clone() as Arc<dyn crate::memory::MemoryVectorTier>),
            )
            .await
            .unwrap(),
        );
        let app = routes(Arc::clone(&system));
        let (_, target) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::supersede-vector", "outdated vector fact content", "fact")),
        )
        .await;
        let (_, replacement) = request(
            app.clone(),
            "POST",
            "/entries",
            Some(entry("user::supersede-vector", "replacement vector fact content", "fact")),
        )
        .await;
        let target_id = Uuid::parse_str(target["id"].as_str().unwrap()).unwrap();
        let replacement_id = Uuid::parse_str(replacement["id"].as_str().unwrap()).unwrap();
        wait_for_points(&tier, &[target_id, replacement_id]).await;

        let (status, _) = request(
            app,
            "POST",
            &format!("/entries/{target_id}/supersede"),
            Some(json!({"superseded_by": replacement_id.to_string()})),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        wait_for_points(&tier, &[replacement_id]).await;
    }

    #[tokio::test]
    async fn reconcile_route_reports_counts_and_needs_a_ready_tier() {
        let system = system().await;
        let (status, body) =
            request(routes(Arc::clone(&system)), "POST", "/qdrant/reconcile", None).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["error"]["type"], "vector_tier_unavailable");
        let (_, stats) = request(routes(Arc::clone(&system)), "GET", "/stats", None).await;
        assert_eq!(
            stats["vector_status"],
            json!({"state": "disabled", "error_class": null, "attempts": 0, "next_attempt_at": null})
        );

        let tier = Arc::new(PointTier::default());
        let active = system
            .admin_create(
                "user::reconcile".to_owned(),
                "Active entry keeps its vector point".to_owned(),
                MemoryType::Fact,
            )
            .await
            .unwrap();
        let orphan = Uuid::new_v4();
        tier.points
            .lock()
            .unwrap()
            .insert(orphan, "user::reconcile".to_owned());
        system
            .set_vector_tier(Some(tier.clone() as Arc<dyn crate::memory::MemoryVectorTier>))
            .await;
        let (status, report) =
            request(routes(Arc::clone(&system)), "POST", "/qdrant/reconcile", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(report, json!({"scanned": 1, "deleted": 1, "requeued": 1}));
        // The never-indexed active entry is indexed by the due scan.
        wait_for_points(&tier, &[active.id]).await;
    }

    #[tokio::test]
    async fn recreate_reports_what_it_actually_does() {
        let config = qdrant_memory_config();
        let collection = config.qdrant.as_ref().unwrap().qdrant_collection.clone();
        let system = Arc::new(MemorySystem::new(config, None, None).await.unwrap());
        // No connector (not built by the gateway): nothing to recreate.
        let (status, body) =
            request(routes(Arc::clone(&system)), "DELETE", "/qdrant/collection", None).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"]["type"], "not_configured");

        let tier = Arc::new(PointTier::default());
        system
            .configure_vector_tier(Some(Arc::new(PointConnector(Arc::clone(&tier)))))
            .await;
        let (status, body) =
            request(routes(Arc::clone(&system)), "DELETE", "/qdrant/collection", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["message"],
            format!(
                "Qdrant collection '{collection}' deleted; the vector tier is reinitializing and every entry is queued for re-indexing. Lexical retrieval stays available."
            )
        );
        assert!(!body["message"].as_str().unwrap().contains("Reload config"));
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while system.vector_status().state != crate::memory::VectorTierState::Ready {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the supervisor reconnects after the recreate");
    }
}
