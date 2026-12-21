//! Admin API route handlers for virtual key management (Req 10.1-10.6).
//!
//! This module exposes the RESTful CRUD surface for virtual keys as an Axum
//! [`Router`] built by [`routes`]. Handlers are thin: they extract JSON bodies
//! and query parameters, delegate to [`VirtualKeyManager`], and return the
//! manager's result as JSON. All error mapping is centralized in the
//! `IntoResponse` implementation for [`KeyError`] (see `errors.rs`), which
//! renders the design's "HTTP Error Mapping" table (404/409/400/500).
//!
//! ## Endpoints (paths shown relative to the nest point)
//!
//! | Method | Path            | Handler              | Success |
//! |--------|-----------------|----------------------|---------|
//! | POST   | `/`             | [`create_key`]       | 201     |
//! | GET    | `/`             | [`list_keys`]        | 200     |
//! | GET    | `/{id}`         | [`get_key`]          | 200     |
//! | PATCH  | `/{id}`         | [`update_key`]       | 200     |
//! | DELETE | `/{id}`         | [`delete_key`]       | 204     |
//! | POST | `/{id}/revoke` | [`revoke_key`] | 200 |
//! | GET | `/{id}/usage` | [`query_usage`] | 200 |
//! | POST | `/{id}/reset` | [`reset_key_window`] | 200 |
//!
//! The router is state-complete (`Router` with no outstanding state): it owns an
//! `Arc<VirtualKeyManager>` via [`Router::with_state`]. Task 13.1 nests it under
//! the admin panel, e.g. `.nest("/admin/keys", virtual_keys::admin::routes(mgr))`,
//! which yields the design's public paths (`/admin/keys`, `/admin/keys/{id}`,
//! `/admin/keys/{id}/revoke`, `/admin/keys/{id}/usage`).
//!
//! ## Authentication
//!
//! These handlers do NOT apply admin authentication themselves. The existing
//! admin auth mechanism (HTTP Basic Auth with a `WWW-Authenticate` challenge on
//! 401, per Req 10.2) is applied by the nesting task (13.1) via the existing
//! admin middleware layer, so this module stays decoupled from `AppState`.

use std::sync::Arc;

use axum::{
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;

use super::models::{CreateKeyParams, ListKeysParams, UpdateKeyParams, UsageQueryParams};
use super::{KeyError, VirtualKeyManager};
use crate::admin::emit_admin_audit;

/// Shared handler state: the virtual key manager behind an `Arc`.
type ManagerState = State<Arc<VirtualKeyManager>>;

/// Build the virtual key admin API router with its state pre-applied.
///
/// The returned router is self-contained (no outstanding state parameter) so
/// the wiring task (13.1) can nest it directly under the admin panel without
/// threading `AppState`:
///
/// ```ignore
/// admin_router.nest("/admin/keys", virtual_keys::admin::routes(manager));
/// ```
///
/// Admin authentication (Req 10.2) is layered on by the nesting task via the
/// existing admin middleware, not here.
///
/// _Requirements: 10.1, 10.5, 10.6_
pub fn routes(manager: Arc<VirtualKeyManager>) -> Router {
    Router::new()
        .route("/", post(create_key).get(list_keys))
        .route("/{id}", get(get_key).patch(update_key).delete(delete_key))
        .route("/{id}/revoke", post(revoke_key))
        .route("/{id}/usage", get(query_usage))
        .route("/{id}/reset", post(reset_key_window))
        .with_state(manager)
}

/// Query parameters for `GET /` (list keys).
///
/// `limit` defaults to 50 and is capped at 200 (Req 10.5); `offset` defaults
/// to 0. Values are clamped at the API boundary before delegating to the
/// manager.
#[derive(Debug, Deserialize)]
struct ListQuery {
    #[serde(default = "default_list_limit")]
    limit: u32,
    #[serde(default)]
    offset: u32,
}

/// Default page size for the list endpoint (Req 10.5).
fn default_list_limit() -> u32 {
    50
}

/// Maximum page size accepted by the list endpoint (Req 10.5).
const LIST_MAX_LIMIT: u32 = 200;

/// `POST /` — generate a new virtual key.
///
/// Returns HTTP 201 with the [`CreateKeyResponse`](super::models::CreateKeyResponse),
/// which includes the plaintext key value exactly once (Req 10.1, 10.6).
async fn create_key(
    State(manager): ManagerState,
    headers: HeaderMap,
    Json(params): Json<CreateKeyParams>,
) -> Result<Response, KeyError> {
    let target = params.name.clone().unwrap_or_else(|| "unnamed".to_string());
    match manager.create_key(params).await {
    Ok(created) => {
    emit_admin_audit(&headers, "virtual_key.create", &target, "success");
    Ok((StatusCode::CREATED, Json(created)).into_response())
    }
    Err(error) => {
    emit_admin_audit(&headers, "virtual_key.create", &target, "failure");
    Err(error)
    }
    }
}

/// `GET /` — list keys with pagination.
///
/// Supports `limit` (default 50, max 200) and `offset` (default 0) query
/// parameters and returns HTTP 200 with a
/// [`PaginatedKeys`](super::models::PaginatedKeys) payload including the total
/// count (Req 10.5).
async fn list_keys(
    State(manager): ManagerState,
    Query(query): Query<ListQuery>,
) -> Result<Response, KeyError> {
    let params = ListKeysParams {
        limit: query.limit.min(LIST_MAX_LIMIT),
        offset: query.offset,
    };
    let page = manager.list_keys(params).await?;
    Ok((StatusCode::OK, Json(page)).into_response())
}

/// `GET /{id}` — fetch a single key's masked info (Req 10.1).
async fn get_key(
    State(manager): ManagerState,
    Path(id): Path<String>,
) -> Result<Response, KeyError> {
    let info = manager.get_key(&id).await?;
    Ok((StatusCode::OK, Json(info)).into_response())
}

/// `PATCH /{id}` — apply a partial update and return the updated resource.
///
/// Returns HTTP 200 with the updated key info (Req 10.6). Revoked keys yield
/// 409 and out-of-range fields yield a structured 400 via [`KeyError`].
async fn update_key(
    State(manager): ManagerState,
    headers: HeaderMap,
    Path(id): Path<String>,
    Json(params): Json<UpdateKeyParams>,
) -> Result<Response, KeyError> {
    match manager.update_key(&id, params).await {
    Ok(info) => {
    emit_admin_audit(&headers, "virtual_key.update", &id, "success");
    Ok((StatusCode::OK, Json(info)).into_response())
    }
    Err(error) => {
    emit_admin_audit(&headers, "virtual_key.update", &id, "failure");
    Err(error)
    }
    }
}

/// `DELETE /{id}` — delete a key and its usage history; returns HTTP 204.
async fn delete_key(
    State(manager): ManagerState,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, KeyError> {
    match manager.delete_key(&id).await {
    Ok(()) => {
    emit_admin_audit(&headers, "virtual_key.delete", &id, "success");
    Ok(StatusCode::NO_CONTENT.into_response())
    }
    Err(error) => {
    emit_admin_audit(&headers, "virtual_key.delete", &id, "failure");
    Err(error)
    }
    }
}

/// `POST /{id}/revoke` — revoke a key and return its updated info (Req 10.6).
async fn revoke_key(
    State(manager): ManagerState,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, KeyError> {
    match manager.revoke_key(&id).await {
    Ok(info) => {
    emit_admin_audit(&headers, "virtual_key.revoke", &id, "success");
    Ok((StatusCode::OK, Json(info)).into_response())
    }
    Err(error) => {
    emit_admin_audit(&headers, "virtual_key.revoke", &id, "failure");
    Err(error)
    }
    }
}

/// `GET /{id}/usage` — aggregate a key's usage over an inclusive time range.
///
/// `start` and `end` are RFC 3339 timestamps supplied as query parameters
/// (e.g. `?start=2024-01-01T00:00:00Z&end=2024-01-31T23:59:59Z`) and are parsed
/// into [`DateTime<Utc>`](chrono::DateTime) via the
/// [`UsageQueryParams`](super::models::UsageQueryParams) deserialization.
/// Returns HTTP 200 with a [`UsageAggregate`](super::models::UsageAggregate);
/// an unknown key id yields 404 (Req 9.3).
async fn query_usage(
    State(manager): ManagerState,
    Path(id): Path<String>,
    Query(params): Query<UsageQueryParams>,
) -> Result<Response, KeyError> {
    let aggregate = manager.query_usage(&id, params).await?;
    Ok((StatusCode::OK, Json(aggregate)).into_response())
}

/// `POST /{id}/reset` — hard reset of the key's budget-window counters.
///
/// Delegates to [`KeyStore::hard_reset_window_counters`]: ONE store
/// transaction re-reads the durable row, zeroes `current_spend_usd`,
/// `current_tokens_used`, and `carryover_credit`, and advances
/// `window_start` to now. For keys with budget carryover enabled
/// (budget-carryover, design D4/Req 3.2) this is a HARD reset: the stored
/// carryover credit is zeroed in the same transaction, so a reset can
/// never mint allowance (no accrual runs here — accrual happens only at
/// real window expiry in the budget check). The `budget_carryover` flag
/// itself is untouched. `request_count`, `last_used_at`, and all
/// `virtual_key_usage` rows are preserved (history is never deleted).
/// Returns HTTP 200 echoing the cleared spend/token values plus the
/// cleared credit (the credit field only when carryover was on); an
/// unknown key id yields 404 via [`KeyError`]. Repeated resets are
/// idempotent: with spend, tokens, and credit already zero, a second reset
/// clears zeros and cannot mint anything. The echoed previous values come
/// from the reset transaction itself, so usage recorded between the
/// pre-read and the reset is still reported and cleared atomically.
///
/// _Requirements: 1.4, 3.2_
async fn reset_key_window(
    State(manager): ManagerState,
    headers: HeaderMap,
    Path(id): Path<String>,
) -> Result<Response, KeyError> {
    let response = reset_key_window_inner(&manager, &id).await;
    emit_admin_audit(
    &headers,
    "virtual_key.reset",
    &id,
    if response.is_ok() { "success" } else { "failure" },
    );
    response
}

async fn reset_key_window_inner(
    manager: &Arc<VirtualKeyManager>,
    id: &str,
) -> Result<Response, KeyError> {
	// Store access runs on the blocking pool (same discipline as the other
	// store-touching operations): read the key once for the cache
	// invalidation facts (key_hash, carryover flag), then run the
	// transactional hard reset; the echoed previous values come from the
	// reset outcome, never the pre-read.
    let store = std::sync::Arc::clone(&manager.store);
    let key_id = id.to_string();
    let (key_hash, previous) = tokio::task::spawn_blocking(move || {
		let stored = store
			.get_key_by_id(&key_id)?
			.ok_or_else(|| KeyError::NotFound(key_id.clone()))?;
		let (previous_spend_usd, previous_tokens_used, previous_credit_usd) = store
			.hard_reset_window_counters(&key_id)?
			.expect("row exists; get_key_by_id just returned it");
		Ok::<_, KeyError>((
			stored.key_hash,
			(
				previous_spend_usd,
				previous_tokens_used,
				if stored.budget_carryover {
					Some(previous_credit_usd)
				} else {
					None
				},
			),
		))
	})
	.await
	.map_err(|e| KeyError::TaskFailed(e.to_string()))??;
	// Drop the cached auth entry so the zeroed counters (and credit) are
	// enforced on the next request instead of served from the pre-reset
	// snapshot.
	manager.invalidate_cache(&key_hash);
	let (previous_spend_usd, previous_tokens_used, previous_credit_usd) = previous;
 // The cleared credit is echoed only when carryover was on (Req 3.2);
 // flag-off responses keep the pre-feature shape (no null field).
 let mut previous = serde_json::Map::new();
 previous.insert("spend_usd".into(), serde_json::json!(previous_spend_usd));
 previous.insert("tokens_used".into(), serde_json::json!(previous_tokens_used));
 if let Some(credit) = previous_credit_usd {
 previous.insert("carryover_credit_usd".into(), serde_json::json!(credit));
 }
    Ok((
    StatusCode::OK,
    Json(serde_json::json!({
    "id": id,
    "reset": true,
    "previous": serde_json::Value::Object(previous),
    })),
    )
    .into_response())
}

#[cfg(test)]
mod tests {
    //! Unit tests for the admin API endpoints (Req 10.1-10.5).
    //!
    //! These exercise the router built by [`routes`] end-to-end via
    //! `tower::ServiceExt::oneshot` (no port binding), backed by a real
    //! [`VirtualKeyManager`] over a temporary SQLite database. Response bodies
    //! are read with [`axum::body::to_bytes`] and parsed as JSON.

use super::*;
use crate::virtual_keys::models::BudgetWindow;

use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use serde_json::{json, Value};
    use tempfile::NamedTempFile;
    use tower::ServiceExt;

    /// Build a manager over a fresh temp DB. The `NamedTempFile` is returned so
    /// the caller keeps it alive for the test's duration (dropping it removes
    /// the backing file).
    fn manager() -> (Arc<VirtualKeyManager>, NamedTempFile) {
        let tmp = NamedTempFile::new().unwrap();
        let mgr = Arc::new(VirtualKeyManager::new(tmp.path()).unwrap());
        (mgr, tmp)
    }

    /// Construct a fresh router sharing the given manager. `oneshot` consumes a
    /// router per request, so each call rebuilds one over the same `Arc`.
    fn app(mgr: &Arc<VirtualKeyManager>) -> Router {
        routes(Arc::clone(mgr))
    }

    /// Send one request through the router and return the status plus the JSON
    /// body (or `Value::Null` for empty bodies such as 204 responses).
    async fn send(
        router: Router,
        method: &str,
        uri: &str,
        body: Option<Value>,
    ) -> (StatusCode, Value) {
        let builder = Request::builder().method(method).uri(uri);
        let request = match body {
            Some(b) => builder
                .header("content-type", "application/json")
                .body(Body::from(serde_json::to_vec(&b).unwrap()))
                .unwrap(),
            None => builder.body(Body::empty()).unwrap(),
        };

        let resp = router.oneshot(request).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).unwrap()
        };
        (status, value)
    }

    /// Create a key via the API and return its `(id, key)` pair.
    async fn create_key(mgr: &Arc<VirtualKeyManager>, body: Value) -> (String, String) {
        let (status, resp) = send(app(mgr), "POST", "/", Some(body)).await;
        assert_eq!(status, StatusCode::CREATED);
        (
            resp["id"].as_str().unwrap().to_string(),
            resp["key"].as_str().unwrap().to_string(),
        )
    }

    /// Req 10.1/10.6: POST / returns 201 with a body carrying the plaintext key
    /// (shown once) and the new key's id.
    #[tokio::test]
    async fn post_create_returns_201_with_key_and_id() {
        let (mgr, _tmp) = manager();

        let (status, body) = send(app(&mgr), "POST", "/", Some(json!({ "name": "alpha" }))).await;

        assert_eq!(status, StatusCode::CREATED);
        let key = body["key"].as_str().expect("key present");
        assert!(key.starts_with("vk_"), "expected vk_ prefix, got {key:?}");
        assert!(body["id"].as_str().is_some(), "id present");
        assert_eq!(body["name"], json!("alpha"));
        assert_eq!(body["status"], json!("active"));
    }

    /// Req 10.5: GET / returns 200 with `total` and `keys`, and honours the
    /// `limit`/`offset` query parameters. A `limit=1` page returns a single key
    /// while `total` still reflects the full store count.
    #[tokio::test]
    async fn get_list_returns_200_with_pagination_metadata() {
        let (mgr, _tmp) = manager();
        create_key(&mgr, json!({ "name": "first" })).await;
        create_key(&mgr, json!({ "name": "second" })).await;

        // Full list: total and keys both reflect the two created keys.
        let (status, body) = send(app(&mgr), "GET", "/", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["total"], json!(2));
        assert_eq!(body["keys"].as_array().unwrap().len(), 2);

        // limit=1 returns a single key; total still reports the full count.
        let (status, page) = send(app(&mgr), "GET", "/?limit=1&offset=0", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page["total"], json!(2));
        assert_eq!(page["keys"].as_array().unwrap().len(), 1);

        // offset past the first key returns the remaining key.
        let (status, page2) = send(app(&mgr), "GET", "/?limit=1&offset=1", None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(page2["total"], json!(2));
        assert_eq!(page2["keys"].as_array().unwrap().len(), 1);
    }

    /// Req 10.1: GET /{id} returns 200 with the masked info for an existing key.
    #[tokio::test]
    async fn get_by_id_returns_200_for_existing() {
        let (mgr, _tmp) = manager();
        let (id, key) = create_key(&mgr, json!({ "name": "lookup" })).await;

        let (status, body) = send(app(&mgr), "GET", &format!("/{id}"), None).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["id"], json!(id));
        assert_eq!(body["name"], json!("lookup"));
        // Only the masked prefix is exposed; the full key never appears.
        assert_eq!(body["key_prefix"], json!(&key[..8]));
        assert!(body.get("key").is_none());
    }

    /// Req 10.4: GET /{id} for an unknown id returns 404 with an error message.
    #[tokio::test]
    async fn get_by_id_returns_404_for_unknown() {
        let (mgr, _tmp) = manager();

        let (status, body) = send(app(&mgr), "GET", "/does-not-exist", None).await;

        assert_eq!(status, StatusCode::NOT_FOUND);
        assert!(body["error"].as_str().is_some());
    }

    /// Req 10.1/10.6: PATCH /{id} returns 200 and the response reflects the
    /// updated field while preserving omitted ones.
    #[tokio::test]
    async fn patch_updates_and_reflects_change() {
        let (mgr, _tmp) = manager();
        let (id, _key) =
            create_key(&mgr, json!({ "name": "before", "budget_limit_usd": 100.0 })).await;

        let (status, body) = send(
            app(&mgr),
            "PATCH",
            &format!("/{id}"),
            Some(json!({ "name": "after" })),
        )
        .await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["name"], json!("after"));
        // Omitted budget field is preserved.
        assert_eq!(body["budget_limit_usd"], json!(100.0));
    }

    /// Req 10.3: PATCH /{id} with an out-of-range field returns 400 with a
    /// top-level `errors` array identifying the offending field.
    #[tokio::test]
    async fn patch_invalid_input_returns_400_with_errors() {
        let (mgr, _tmp) = manager();
        let (id, _key) = create_key(&mgr, json!({ "name": "victim" })).await;

        let (status, body) = send(
            app(&mgr),
            "PATCH",
            &format!("/{id}"),
            // budget_limit_usd = 0 is below the 0.01 minimum.
            Some(json!({ "budget_limit_usd": 0.0 })),
        )
        .await;

    assert_eq!(status, StatusCode::BAD_REQUEST);
    let errors = body["errors"].as_array().expect("errors array present");
    assert!(errors
        .iter()
        .any(|e| e["field"] == json!("budget_limit_usd")));
    }

    /// Priority-classes Req 1.1/1.2: POST with `priority` reports it in the
    /// create response; POST without it reports the default 0, and GET/{id}
    /// and the list rows include `priority`.
    #[tokio::test]
    async fn priority_round_trips_through_admin_api() {
        let (mgr, _tmp) = manager();

        let (status, created) = send(
            app(&mgr),
            "POST",
            "/",
            Some(json!({ "name": "prio", "priority": 10 })),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED);
        assert_eq!(created["priority"], json!(10));
        let id = created["id"].as_str().unwrap().to_string();

        // GET /{id} includes the stored priority (Req 1.1).
        let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(info["priority"], json!(10));

        // A key created without priority reports the default 0 (Req 1.2).
        let (_, plain) = send(app(&mgr), "POST", "/", Some(json!({ "name": "plain" }))).await;
        assert_eq!(plain["priority"], json!(0));

        // Every list row includes priority (Req 1.5).
        let (status, list) = send(app(&mgr), "GET", "/", None).await;
        assert_eq!(status, StatusCode::OK);
        let rows = list["keys"].as_array().unwrap();
        assert!(rows
            .iter()
            .any(|row| row["name"] == json!("prio") && row["priority"] == json!(10)));
        assert!(rows
            .iter()
            .any(|row| row["name"] == json!("plain") && row["priority"] == json!(0)));
    }

    /// Priority-classes Req 1.4: PATCH `{"priority": null}` resets the key's
    /// priority to 0; PATCH `{"priority": 25}` sets it (double-option semantics).
    #[tokio::test]
    async fn patch_priority_set_and_null_clear() {
        let (mgr, _tmp) = manager();
        let (id, _) = create_key(&mgr, json!({ "name": "clear-me", "priority": 10 })).await;

        let (status, body) = send(
            app(&mgr),
            "PATCH",
            &format!("/{id}"),
            Some(json!({ "priority": 25 })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["priority"], json!(25));

        // JSON null resets to the default class 0.
        let (status, body) = send(
            app(&mgr),
            "PATCH",
            &format!("/{id}"),
            Some(json!({ "priority": null })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["priority"], json!(0));

        // Persisted reset confirmed by a fresh GET.
        let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(info["priority"], json!(0));
    }

    /// Priority-classes Req 1.3: POST/PATCH with an out-of-range priority return
    /// 400 with a `priority`-field error and no key is created or modified.
    /// 1001 is a valid u16, so it passes JSON deserialization and is rejected
    /// by `validate_priority` in the handler; values outside the u16 domain
    /// (negative, fractional, > 65535) are rejected at deserialization.
    #[tokio::test]
    async fn priority_out_of_range_yields_priority_field_error() {
     let (mgr, _tmp) = manager();

     // POST path: no key is created.
     let (status, body) = send(
     app(&mgr),
     "POST",
     "/",
     Some(json!({ "name": "rejected", "priority": 1001 })),
     )
     .await;
     assert_eq!(status, StatusCode::BAD_REQUEST);
     let errors = body["errors"].as_array().expect("errors array present");
     assert!(
     errors
     .iter()
     .any(|e| e["field"] == json!("priority") && e["message"].is_string()),
     "expected a priority field error: {errors:?}"
     );

     // Nothing was created: the list has no `rejected` key.
     let (_, list) = send(app(&mgr), "GET", "/", None).await;
     let rows = list["keys"].as_array().unwrap();
     assert!(!rows.iter().any(|row| row["name"] == json!("rejected")));

     // PATCH path: existing key keeps its stored priority.
     let (id, _) = create_key(&mgr, json!({ "name": "keep", "priority": 10 })).await;
     let params = crate::virtual_keys::models::UpdateKeyParams {
     priority: Some(Some(1001)),
     ..Default::default()
     };
     let (status, body) = send(
     app(&mgr),
     "PATCH",
     &format!("/{id}"),
     Some(serde_json::to_value(&params).unwrap()),
     )
     .await;
     assert_eq!(status, StatusCode::BAD_REQUEST);
     let errors = body["errors"].as_array().expect("errors array present");
     assert!(errors.iter().any(|e| e["field"] == json!("priority")));

     let (_, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
     assert_eq!(info["priority"], json!(10));
    }

    /// Req 7.8 via Req 10.x: PATCH /{id} on a revoked key returns 409.
    #[tokio::test]
    async fn patch_revoked_key_returns_409() {
        let (mgr, _tmp) = manager();
        let (id, _key) = create_key(&mgr, json!({ "name": "to-revoke" })).await;

        // Revoke via the revoke endpoint first.
        let (status, _) = send(app(&mgr), "POST", &format!("/{id}/revoke"), None).await;
        assert_eq!(status, StatusCode::OK);

        let (status, body) = send(
            app(&mgr),
            "PATCH",
            &format!("/{id}"),
            Some(json!({ "name": "nope" })),
        )
        .await;

        assert_eq!(status, StatusCode::CONFLICT);
        assert!(body["error"].as_str().is_some());
    }

    /// Req 10.1: DELETE /{id} returns 204 and a subsequent GET returns 404.
    #[tokio::test]
    async fn delete_returns_204_then_get_404() {
        let (mgr, _tmp) = manager();
        let (id, _key) = create_key(&mgr, json!({ "name": "temp" })).await;

        let (status, body) = send(app(&mgr), "DELETE", &format!("/{id}"), None).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert_eq!(body, Value::Null);

        let (status, _) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    /// Req 10.6: POST /{id}/revoke returns 200 and the key's status becomes
    /// `revoked`.
    #[tokio::test]
    async fn revoke_returns_200_and_status_revoked() {
        let (mgr, _tmp) = manager();
        let (id, _key) = create_key(&mgr, json!({ "name": "active-key" })).await;

        let (status, body) = send(app(&mgr), "POST", &format!("/{id}/revoke"), None).await;

        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], json!("revoked"));

        // Confirmed via a follow-up info fetch.
        let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(info["status"], json!("revoked"));
    }

    /// Req 10.3: POST / with an empty name returns 400 with an `errors` array.
    #[tokio::test]
    async fn create_empty_name_returns_400_with_errors() {
        let (mgr, _tmp) = manager();

        let (status, body) = send(app(&mgr), "POST", "/", Some(json!({ "name": "" }))).await;

        assert_eq!(status, StatusCode::BAD_REQUEST);
        let errors = body["errors"].as_array().expect("errors array present");
        assert!(errors.iter().any(|e| e["field"] == json!("name")));
    }

    /// Req 10.3: POST / with an out-of-range `tokens_per_minute` returns 400
    /// with an `errors` array identifying the field.
    #[tokio::test]
    async fn create_tpm_too_high_returns_400_with_errors() {
        let (mgr, _tmp) = manager();

        let (status, body) = send(
            app(&mgr),
            "POST",
            "/",
            // 20,000,000 exceeds the 10,000,000 creation ceiling.
            Some(json!({ "tokens_per_minute": 20_000_000 })),
        )
        .await;

 assert_eq!(status, StatusCode::BAD_REQUEST);
 let errors = body["errors"].as_array().expect("errors array present");
 assert!(errors
 .iter()
 .any(|e| e["field"] == json!("tokens_per_minute")));
}

// --- Budget carryover (budget-carryover spec, Task 4) -------------------------

/// Budget-carryover Req 1.1/1.4: POST / with `budget_carryover: true` (and
/// its prerequisites) returns 201, and GET /{id} reports every carryover
/// field: the flag, the credit, and the effective limit.
#[tokio::test]
async fn carryover_create_and_detail_show_carryover_fields() {
 let (mgr, _tmp) = manager();

 let (status, created) = send(
 app(&mgr),
 "POST",
 "/",
 Some(json!({
 "name": "carry",
 "budget_limit_usd": 100.0,
 "budget_window": "monthly",
 "budget_carryover": true,
 })),
 )
 .await;
 assert_eq!(status, StatusCode::CREATED);
 let id = created["id"].as_str().unwrap().to_string();

 // Fresh key: flag on, credit 0, effective limit = base limit.
 let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(info["budget_carryover"], json!(true));
 assert_eq!(info["carryover_credit_usd"], json!(0.0));
 assert_eq!(info["carryover_effective_limit_usd"], json!(100.0));
}

/// Budget-carryover Req 1.1/4.1: GET /{id} and GET / omit EVERY carryover
/// field (including `budget_carryover` itself) for flag-off keys, exactly
/// preserving the pre-feature response shape.
#[tokio::test]
async fn carryover_flag_off_key_omits_all_carryover_fields() {
 let (mgr, _tmp) = manager();
 let (id, _) = create_key(&mgr, json!({
 "name": "plain-budget",
 "budget_limit_usd": 50.0,
 "budget_window": "daily",
 }))
 .await;

 // Detail: no carryover key anywhere in the object.
 let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert!(info.get("budget_carryover").is_none());
 assert!(info.get("carryover_credit_usd").is_none());
 assert!(info.get("carryover_effective_limit_usd").is_none());

 // List rows: same exact omission.
 let (status, list) = send(app(&mgr), "GET", "/", None).await;
 assert_eq!(status, StatusCode::OK);
 let rows = list["keys"].as_array().unwrap();
 let row = rows
 .iter()
 .find(|row| row["name"] == json!("plain-budget"))
 .expect("created key present in list");
 assert!(row.get("budget_carryover").is_none());
 assert!(row.get("carryover_credit_usd").is_none());
 assert!(row.get("carryover_effective_limit_usd").is_none());
}

/// Budget-carryover Req 1.2: POST with the flag but missing the limit, the
/// window, or both returns 400, and each validation error names exactly the
/// missing prerequisite field(s).
#[tokio::test]
async fn carryover_create_missing_prerequisites_names_fields() {
 let (mgr, _tmp) = manager();

 // Missing limit only.
 let (status, body) = send(
 app(&mgr),
 "POST",
 "/",
 Some(json!({ "name": "no-limit", "budget_window": "daily", "budget_carryover": true })),
 )
 .await;
 assert_eq!(status, StatusCode::BAD_REQUEST);
 let errors = body["errors"].as_array().expect("errors array present");
 assert!(errors.iter().any(|e| e["field"] == json!("budget_limit_usd")));
 assert!(!errors.iter().any(|e| e["field"] == json!("budget_window")));

 // Missing window only (lifetime budget cannot carry over).
 let (status, body) = send(
 app(&mgr),
 "POST",
 "/",
 Some(json!({ "name": "no-window", "budget_limit_usd": 100.0, "budget_carryover": true })),
 )
 .await;
 assert_eq!(status, StatusCode::BAD_REQUEST);
 let errors = body["errors"].as_array().expect("errors array present");
 assert!(errors.iter().any(|e| e["field"] == json!("budget_window")));
 assert!(!errors.iter().any(|e| e["field"] == json!("budget_limit_usd")));

 // Missing both: both fields named in one response.
 let (status, body) = send(
 app(&mgr),
 "POST",
 "/",
 Some(json!({ "name": "neither", "budget_carryover": true })),
 )
 .await;
 assert_eq!(status, StatusCode::BAD_REQUEST);
 let errors = body["errors"].as_array().expect("errors array present");
 assert!(errors.iter().any(|e| e["field"] == json!("budget_limit_usd")));
 assert!(errors.iter().any(|e| e["field"] == json!("budget_window")));
}

/// Budget-carryover Req 1.1: PATCH without the `budget_carryover` field
/// leaves the flag (and credit) unchanged.
#[tokio::test]
async fn carryover_omit_on_update_keeps_flag() {
 let (mgr, _tmp) = manager();
 let (id, _) = create_key(&mgr, json!({
 "name": "sticky",
 "budget_limit_usd": 100.0,
 "budget_window": "weekly",
 "budget_carryover": true,
 }))
 .await;

 let (status, body) = send(
 app(&mgr),
 "PATCH",
 &format!("/{id}"),
 Some(json!({ "name": "renamed" })),
 )
 .await;

 assert_eq!(status, StatusCode::OK);
 assert_eq!(body["name"], json!("renamed"));
 assert_eq!(body["budget_carryover"], json!(true));
 assert_eq!(body["carryover_credit_usd"], json!(0.0));
 assert_eq!(body["carryover_effective_limit_usd"], json!(100.0));
}

/// Budget-carryover Req 1.4: PATCH `budget_carryover: false` disables the
/// flag and zeroes stored credit in the same transaction; afterwards every
/// carryover field is omitted from the responses.
#[tokio::test]
async fn carryover_false_on_update_disables_and_zeroes_credit() {
 let (mgr, _tmp) = manager();
 let (id, _) = create_key(&mgr, json!({
 "name": "disabler",
 "budget_limit_usd": 100.0,
 "budget_window": "monthly",
 "budget_carryover": true,
 }))
 .await;

 // Accrue credit directly in the store (the durable value PATCH false
 // must zero), the same write the lazy reset performs.
 {
 let store = &mgr.store;
 let stored = store.get_key_by_id(&id).unwrap().unwrap();
 store
 .update_key(
 &id,
 &crate::virtual_keys::KeyUpdates {
 carryover_credit: Some(40.0),
 ..Default::default()
 },
 )
 .unwrap();
 let reloaded = store.get_key_by_id(&id).unwrap().unwrap();
 assert_eq!(reloaded.carryover_credit, 40.0);
 assert!(stored.budget_carryover);
 }

 // Disable via the API.
 let (status, body) = send(
 app(&mgr),
 "PATCH",
 &format!("/{id}"),
 Some(json!({ "budget_carryover": false })),
 )
 .await;
 assert_eq!(status, StatusCode::OK);
 assert!(body.get("budget_carryover").is_none());
 assert!(body.get("carryover_credit_usd").is_none());
 assert!(body.get("carryover_effective_limit_usd").is_none());

 // Credit is durably zeroed and the flag is off.
 let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
 assert!(!stored.budget_carryover);
 assert_eq!(stored.carryover_credit, 0.0);
}

/// Budget-carryover Req 3.2: POST /{id}/reset is a hard reset for carryover
/// keys — spend, tokens, AND credit zero, anchor advanced, flag untouched,
/// and the response echoes the cleared spend and cleared credit. Repeated
/// resets never mint allowance.
#[tokio::test]
async fn carryover_hard_reset_zeroes_credit_and_cannot_mint() {
 let (mgr, _tmp) = manager();
 let (id, _) = create_key(&mgr, json!({
 "name": "reset-carry",
 "budget_limit_usd": 100.0,
 "budget_window": "daily",
 "budget_carryover": true,
 }))
 .await;

 // Durable pre-state: spend 25, tokens 900, credit 40 (the lazy reset's
 // write), anchor two days ago (an expired daily window).
 {
 let store = &mgr.store;
 store
 .update_key(
 &id,
 &crate::virtual_keys::KeyUpdates {
 current_spend_usd: Some(25.0),
 current_tokens_used: Some(900),
 carryover_credit: Some(40.0),
 window_start: Some(Some(chrono::Utc::now() - chrono::Duration::days(2))),
 ..Default::default()
 },
 )
 .unwrap();
 }

 let (status, body) = send(app(&mgr), "POST", &format!("/{id}/reset"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(body["reset"], json!(true));
 assert_eq!(body["previous"]["spend_usd"], json!(25.0));
 assert_eq!(body["previous"]["tokens_used"], json!(900));
 assert_eq!(body["previous"]["carryover_credit_usd"], json!(40.0));

 // Durable post-state: flag still on, everything else zeroed, anchor in
 // the present (not the expired past).
 let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
 assert!(stored.budget_carryover, "flag untouched by hard reset");
 assert_eq!(stored.current_spend_usd, 0.0);
 assert_eq!(stored.current_tokens_used, 0);
 assert_eq!(stored.carryover_credit, 0.0);
 let anchor_age = chrono::Utc::now() - stored.window_start.unwrap();
 assert!(
 anchor_age < chrono::Duration::minutes(1),
 "anchor advanced to now, age {anchor_age}"
 );

 // Detail reflects the zeroed credit with the flag still on.
 let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(info["budget_carryover"], json!(true));
 assert_eq!(info["carryover_credit_usd"], json!(0.0));
 assert_eq!(info["carryover_effective_limit_usd"], json!(100.0));

 // Repeated resets never mint: a second reset clears zeros and the
 // response still reports zero credit.
 let (status, body) = send(app(&mgr), "POST", &format!("/{id}/reset"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(body["previous"]["spend_usd"], json!(0.0));
 assert_eq!(body["previous"]["tokens_used"], json!(0));
 assert_eq!(body["previous"]["carryover_credit_usd"], json!(0.0));
 let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
 assert_eq!(stored.carryover_credit, 0.0);
}

/// Budget-carryover Req 3.2 (flag-off shape): POST /{id}/reset for a
/// flag-off key keeps the pre-feature response body — no credit field —
/// and still zeroes spend/tokens and advances the anchor.
#[tokio::test]
async fn carryover_flag_off_reset_response_shape_unchanged() {
 let (mgr, _tmp) = manager();
 let (id, _) = create_key(&mgr, json!({
 "name": "reset-plain",
 "budget_limit_usd": 100.0,
 "budget_window": "daily",
 }))
 .await;

 mgr.store
 .update_key(
 &id,
 &crate::virtual_keys::KeyUpdates {
 current_spend_usd: Some(12.5),
 current_tokens_used: Some(70),
 ..Default::default()
 },
 )
 .unwrap();

 let (status, body) = send(app(&mgr), "POST", &format!("/{id}/reset"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(body["reset"], json!(true));
 assert_eq!(body["previous"]["spend_usd"], json!(12.5));
 assert_eq!(body["previous"]["tokens_used"], json!(70));
 assert!(
 body["previous"].get("carryover_credit_usd").is_none(),
 "flag-off reset keeps the pre-feature body: {}",
 body["previous"]
 );

let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
assert!(!stored.budget_carryover);
assert_eq!(stored.current_spend_usd, 0.0);
assert_eq!(stored.current_tokens_used, 0);
assert_eq!(stored.carryover_credit, 0.0);
}

/// Req 3.2 (atomic echo): the previous values in the reset response come
/// from the store's own reset transaction — usage recorded after any
/// pre-read is still echoed and cleared, never a stale snapshot. An
/// unknown id yields 404.
#[tokio::test]
async fn reset_unknown_key_404_and_echo_comes_from_reset_transaction() {
let (mgr, _tmp) = manager();
let (id, _) = create_key(&mgr, json!({
"name": "atomic-echo",
"budget_limit_usd": 100.0,
"budget_window": "daily",
"budget_carryover": true,
}))
.await;

// Durable pre-state: spend 5, tokens 100, credit 10.
mgr.store
.update_key(
&id,
&crate::virtual_keys::KeyUpdates {
current_spend_usd: Some(5.0),
current_tokens_used: Some(100),
carryover_credit: Some(10.0),
..Default::default()
},
)
.unwrap();

// Usage lands between any pre-read and the reset transaction; the
// echoed previous values must include it.
mgr.store
.update_usage_counters(&id, 20.0, 300)
.unwrap();

let (status, body) = send(app(&mgr), "POST", &format!("/{id}/reset"), None).await;
assert_eq!(status, StatusCode::OK);
assert_eq!(body["previous"]["spend_usd"], json!(25.0));
assert_eq!(body["previous"]["tokens_used"], json!(400));
assert_eq!(body["previous"]["carryover_credit_usd"], json!(10.0));
let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
assert_eq!(stored.current_spend_usd, 0.0);
assert_eq!(stored.current_tokens_used, 0);
assert_eq!(stored.carryover_credit, 0.0);

// Unknown id: 404, nothing reset.
let (status, body) = send(app(&mgr), "POST", "/no-such-id/reset", None).await;
assert_eq!(status, StatusCode::NOT_FOUND);
assert!(body["error"].is_string(), "KeyError body shape: {body}");
}

/// Budget-carryover Req 4.1/4.2: after a lazy window reset accrues credit,
/// GET /{id} immediately shows the committed credit and the advanced
/// anchor, with the effective limit reflecting limit + credit.
#[tokio::test]
async fn carryover_detail_shows_committed_credit_after_lazy_reset() {
 let (mgr, _tmp) = manager();
 let (id, key) = create_key(&mgr, json!({
 "name": "lazy-accrual",
 "budget_limit_usd": 100.0,
 "budget_window": "daily",
 "budget_carryover": true,
 }))
 .await;

 // Expired daily window: spend 60 under limit 100, anchor yesterday.
 mgr.store
 .update_key(
 &id,
 &crate::virtual_keys::KeyUpdates {
 current_spend_usd: Some(60.0),
 window_start: Some(Some(chrono::Utc::now() - chrono::Duration::days(1))),
 ..Default::default()
 },
 )
 .unwrap();
 manager_cache_invalidate(&mgr, &key).await;

 // The budget check's lazy reset runs the carryover transaction: spend
 // zeroed, credit accrued (limit − spend = 40), anchor advanced.
 let authenticated = mgr.authenticate(&key).await.unwrap();
 mgr.check_budget(&authenticated).unwrap();

 // The detail API reflects the committed facts immediately (Req 4.2):
 // credit 40, effective limit 140 (limit + credit), zeroed spend.
 let (status, info) = send(app(&mgr), "GET", &format!("/{id}"), None).await;
 assert_eq!(status, StatusCode::OK);
 assert_eq!(info["budget_carryover"], json!(true));
 assert_eq!(info["carryover_credit_usd"], json!(40.0));
 assert_eq!(info["carryover_effective_limit_usd"], json!(140.0));
 assert_eq!(info["current_spend_usd"], json!(0.0));

 let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
 let anchor_age = chrono::Utc::now() - stored.window_start.unwrap();
 assert!(
 anchor_age < chrono::Duration::minutes(1),
 "anchor advanced by the lazy reset, age {anchor_age}"
 );
}

/// Invalidate the auth cache for a raw key value so the next authenticate
/// re-reads the durable row (mirrors the handler-side invalidations).
async fn manager_cache_invalidate(mgr: &Arc<VirtualKeyManager>, raw_key: &str) {
mgr.invalidate_cache(&VirtualKeyManager::hash_key(raw_key));
}

/// Task 5 / Req 4.1: PATCHing a lifetime key to a recurring budget
/// initializes the durable window anchor atomically with the edit, and the
/// detail API reflects the new window immediately.
#[tokio::test]
async fn patch_lifetime_to_daily_initializes_anchor_atomically() {
let (mgr, _tmp) = manager();
let (id, _raw) = create_key(
&mgr,
json!({ "name": "lifetime-edit", "budget_limit_usd": 50.0 }),
)
.await;

// Seed accrued lifetime usage directly; the edit must preserve it.
mgr.store
.update_key(
&id,
&crate::virtual_keys::store::KeyUpdates {
current_spend_usd: Some(20.0),
..Default::default()
},
)
.unwrap();

let before = chrono::Utc::now();
let (status, info) = send(
app(&mgr),
"PATCH",
&format!("/{id}"),
Some(json!({ "budget_window": "daily" })),
)
.await;
let after = chrono::Utc::now();
assert_eq!(status, StatusCode::OK, "{info}");
assert_eq!(info["budget_window"], json!("daily"));

let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
let anchor = stored.window_start.expect("anchor initialized by the edit");
let ts = anchor.timestamp();
assert!(
ts >= before.timestamp() && ts <= after.timestamp() + 1,
"anchor must be ~now"
);
// Accrued lifetime usage is preserved, not reset.
assert_eq!(stored.current_spend_usd, 20.0);
}

/// Task 5 / Req 4.1: switching the window kind restarts the anchor and
/// zeroes the window counters. (Clearing a window back to lifetime via
/// JSON `null` requires a double-option deserializer on
/// `UpdateKeyParams::budget_window` in models.rs — tracked as a follow-up;
/// the in-process transition is covered by the lifecycle tests.)
#[tokio::test]
async fn patch_window_switch_restarts_anchor_and_zeroes_counters() {
let (mgr, _tmp) = manager();
let (id, _raw) = create_key(
&mgr,
json!({ "name": "window-switch", "budget_limit_usd": 50.0, "budget_window": "daily" }),
)
.await;
mgr.store
.update_key(
&id,
&crate::virtual_keys::store::KeyUpdates {
current_spend_usd: Some(30.0),
..Default::default()
},
)
.unwrap();

let before = chrono::Utc::now();
let (status, info) = send(
app(&mgr),
"PATCH",
&format!("/{id}"),
Some(json!({ "budget_window": "monthly" })),
)
.await;
let after = chrono::Utc::now();
assert_eq!(status, StatusCode::OK, "{info}");
assert_eq!(info["budget_window"], json!("monthly"));

let stored = mgr.store.get_key_by_id(&id).unwrap().unwrap();
assert_eq!(stored.budget_window, Some(BudgetWindow::Monthly));
let anchor = stored.window_start.expect("anchor restarted by the edit");
let ts = anchor.timestamp();
assert!(
ts >= before.timestamp() && ts <= after.timestamp() + 1,
"anchor must restart at ~now"
);
// New window kind starts fresh counters.
assert_eq!(stored.current_spend_usd, 0.0);
}
}
