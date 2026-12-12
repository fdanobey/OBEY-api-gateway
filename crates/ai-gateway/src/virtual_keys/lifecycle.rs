//! Key update and lifecycle operations for [`VirtualKeyManager`].
//!
//! Task 10.1 implements partial updates ([`VirtualKeyManager::update_key`])
//! with `Option<Option<T>>` semantics: an omitted field (`None`) is left
//! unchanged, `Some(Some(v))` sets a value, and `Some(None)` clears a nullable
//! limit. Updates are validated per the design "Validation Rules" (with the
//! update-specific `tokens_per_minute` ceiling of 100,000,000 from Req 7.2),
//! rejected for revoked keys (HTTP 409, Req 7.8), and — on success —
//! invalidate the authentication cache and drop the per-key rate limiter so new
//! constraints take effect on the next request (Req 7.5).
//!
//! The [`stored_to_info`] helper converts a persistence-layer
//! [`StoredVirtualKey`] into the masked, non-sensitive [`VirtualKeyInfo`] view
//! returned by update/list/info responses (reused by task 10.2).

use chrono::Utc;

use super::budget::effective_limit;
use super::models::{
    validate_name, validate_priority, ExpiresIn, KeyStatus, ListKeysParams, PaginatedKeys,
    UpdateKeyParams, VirtualKeyInfo,
};
use super::store::{KeyUpdates, StoredVirtualKey};
use super::{KeyError, ValidationErrors, VirtualKeyManager};

// Validation bounds for updates (design "Validation Rules"). Re-declared
// locally to keep the module self-contained and because the `tokens_per_minute`
// ceiling for updates (Req 7.2) differs from key creation.
const BUDGET_USD_MIN: f64 = 0.01;
const BUDGET_USD_MAX: f64 = 999_999_999.99;
const TOKEN_BUDGET_MIN: u64 = 1;
const TOKEN_BUDGET_MAX: u64 = 999_999_999;
const RPM_MIN: u32 = 1;
const RPM_MAX: u32 = 100_000;
const TPM_MIN: u64 = 1;
/// Update-time tokens-per-minute ceiling per Req 7.2 (1 - 100,000,000), which
/// intentionally exceeds the 10,000,000 ceiling applied at key creation.
const TPM_UPDATE_MAX: u64 = 100_000_000;

// List pagination bounds at the manager level (design: default 50, max 100).
/// Page size applied when a caller passes `limit == 0`.
const LIST_DEFAULT_LIMIT: u32 = 50;
/// Hard ceiling on the manager-level page size.
const LIST_MAX_LIMIT: u32 = 100;

impl VirtualKeyManager {
/// Apply a partial update to the key identified by `id`.
///
/// Only fields present in `params` are changed; omitted fields
/// (`None`) retain their current values (Req 7.1). A nullable field set to
/// `Some(None)` clears the corresponding limit. Increasing a budget never
/// resets the current spend/token counters (Req 7.3).
///
/// Window edits (Task 5, Req 4.1) apply the documented transition
/// semantics atomically with the edit (see
/// [`super::store::KeyStore::update_key_with_window_transition`]):
/// lifetime → recurring initializes the durable anchor at `now` and
/// preserves accrued usage; switching the window kind restarts the anchor
/// at `now` and zeroes the window counters while carrying durable
/// carryover credit across; clearing the window back to lifetime keeps
/// the accrued counters and zeroes the credit; re-enabling a window on a
/// lifetime row initializes a fresh anchor. Every edit bumps the policy
/// revision, so an admission that authenticated against the pre-edit
/// policy rejects at the admission transaction.
///
    /// Returns [`KeyError::NotFound`] when `id` is unknown (HTTP 404),
    /// [`KeyError::KeyRevoked`] when the target key is revoked (HTTP 409,
    /// Req 7.8), and [`KeyError::Validation`] when any provided field is out of
    /// range (HTTP 400, Req 7.9).
    ///
    /// _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5, 7.6, 7.7, 7.8, 7.9_
    pub async fn update_key(
        &self,
        id: &str,
        params: UpdateKeyParams,
    ) -> Result<VirtualKeyInfo, KeyError> {
        // 1. Load the existing record (404 when absent).
        let stored = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;

        // 2. Revoked keys are immutable (Req 7.8, HTTP 409).
        if stored.status == KeyStatus::Revoked {
            return Err(KeyError::KeyRevoked);
        }

        // 3. Validate every provided field (Req 7.9, HTTP 400), then the
        // merged carryover state (budget-carryover design D6: the flag
        // requires a limit and a window on the key the update produces).
        validate_update_params(&params)?;
        validate_merged_carryover_state(&stored, &params)?;

        // 4. Translate into a store-layer `KeyUpdates`.
        //
        // Expiration (Req 7.6/7.7): `Never` removes any expiration
        // (`Some(None)`); a duration variant is computed relative to now
        // (`Some(Some(now + d))`); an omitted field leaves it unchanged.
        let now = Utc::now();
        let expires_at = match &params.expires_in {
            None => None,
            Some(ExpiresIn::Never) => Some(None),
            Some(other) => Some(other.to_duration().map(|d| now + d)),
        };

        let updates = KeyUpdates {
            name: params.name.clone(),
            status: None,
            budget_limit_usd: params.budget_limit_usd,
            token_budget: params.token_budget,
            budget_window: params.budget_window.clone(),
 requests_per_minute: params.requests_per_minute,
 tokens_per_minute: params.tokens_per_minute,
 max_output_tokens: params.max_output_tokens,
 model_access_list: params.model_access.clone(),
            loop_detection: params.loop_detection.clone(),
            expires_at,
            // Req 7.3: never touch usage counters or window start on update.
            window_start: None,
            current_spend_usd: None,
            current_tokens_used: None,
            last_used_at: None,
            request_count: None,
            priority: params.priority,
            budget_carryover: params.budget_carryover,
            carryover_credit: None,
        };

// 5. Persist. Window edits (set, switch, clear, re-enable) go through
// the atomic lifecycle transition so the durable anchor, counters, and
// carryover credit follow the documented semantics in ONE transaction
// with the edit (Task 5, Req 4.1). The transition result is not
// surfaced here beyond the re-loaded row; the anchor semantics are
// documented on `KeyStore::update_key_with_window_transition`.
self.store
.update_key_with_window_transition(id, &updates)?;

        // 6. Invalidate the auth cache (keyed by the SHA-256 hash) and drop the
        // per-key rate limiter so updated RPM/TPM constraints take effect on the
        // next request (Req 7.5).
        self.invalidate_cache(&stored.key_hash);
        self.rate_limiters.remove(&stored.id);

        // 7. Re-load and return the masked, non-sensitive view.
        let updated = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;
        Ok(stored_to_info(&updated))
    }

    /// List stored keys as a page of masked [`VirtualKeyInfo`] views plus the
    /// total count in the store.
    ///
    /// The requested `limit` is clamped to the manager-level bounds: a `limit`
    /// of `0` falls back to the default page size ([`LIST_DEFAULT_LIMIT`], 50)
    /// and any larger value is capped at [`LIST_MAX_LIMIT`] (100). Results are
    /// ordered by creation date descending (enforced by the store) and each
    /// entry exposes only the masked key prefix, never the full key value
    /// (Req 8.1, 8.5).
    ///
    /// _Requirements: 8.1, 8.5_
    pub async fn list_keys(&self, params: ListKeysParams) -> Result<PaginatedKeys, KeyError> {
        let limit = if params.limit == 0 {
            LIST_DEFAULT_LIMIT
        } else {
            params.limit.min(LIST_MAX_LIMIT)
        };

        let (stored, total) = self.store.list_keys(limit, params.offset)?;
        let keys = stored.iter().map(stored_to_info).collect();
        Ok(PaginatedKeys { keys, total })
    }

    /// Return the masked [`VirtualKeyInfo`] for a single key.
    ///
    /// Returns [`KeyError::NotFound`] (HTTP 404) when `id` is unknown. The
    /// response exposes only the masked key prefix; the full or encrypted key
    /// value is never included (Req 8.2, 8.5).
    ///
    /// _Requirements: 8.2, 8.5_
    pub async fn get_key(&self, id: &str) -> Result<VirtualKeyInfo, KeyError> {
        let stored = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;
        Ok(stored_to_info(&stored))
    }

    /// Revoke a key, marking its status as [`KeyStatus::Revoked`].
    ///
    /// Idempotent per Req 8.6: if the key is already revoked or expired, the
    /// current info is returned unchanged and without error. Otherwise the
    /// status is set to revoked, the authentication cache entry and per-key rate
    /// limiter are dropped so subsequent requests are rejected (Req 8.3), and
    /// the updated masked info is returned.
    ///
    /// Returns [`KeyError::NotFound`] (HTTP 404) when `id` is unknown.
    ///
    /// _Requirements: 8.3, 8.5, 8.6_
    pub async fn revoke_key(&self, id: &str) -> Result<VirtualKeyInfo, KeyError> {
        let stored = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;

        // Req 8.6: already-revoked or expired keys are returned as-is.
        if matches!(stored.status, KeyStatus::Revoked | KeyStatus::Expired) {
            return Ok(stored_to_info(&stored));
        }

        self.store.update_key(
            id,
            &KeyUpdates {
                status: Some(KeyStatus::Revoked),
                ..Default::default()
            },
        )?;

        // Invalidate the auth cache and drop the rate limiter so the revocation
        // takes effect on the next request (Req 8.3).
        self.invalidate_cache(&stored.key_hash);
        self.rate_limiters.remove(&stored.id);

        let updated = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;
        Ok(stored_to_info(&updated))
    }

    /// Delete a key and its usage history from the store.
    ///
    /// Removes the key record; associated usage rows are removed via the
    /// `ON DELETE CASCADE` foreign key (Req 8.4). The authentication cache entry
    /// and per-key rate limiter are dropped so no stale state remains. Returns
    /// [`KeyError::NotFound`] (HTTP 404) when `id` is unknown, consistent with
    /// the other lifecycle operations.
    ///
    /// _Requirements: 8.4_
    pub async fn delete_key(&self, id: &str) -> Result<(), KeyError> {
        let stored = self
            .store
            .get_key_by_id(id)?
            .ok_or_else(|| KeyError::NotFound(id.to_string()))?;

        self.store.delete_key(id)?;
        self.invalidate_cache(&stored.key_hash);
        self.rate_limiters.remove(&stored.id);
        Ok(())
    }
}

/// Convert a persistence-layer [`StoredVirtualKey`] into the masked
/// [`VirtualKeyInfo`] returned by update/list/info responses.
///
/// Only the stored `key_prefix` (first 8 characters) is exposed; the full or
/// encrypted key value is never included (Req 8.5).
pub(crate) fn stored_to_info(stored: &StoredVirtualKey) -> VirtualKeyInfo {
    VirtualKeyInfo {
        id: stored.id.clone(),
        key_prefix: stored.key_prefix.clone(),
        name: stored.name.clone(),
        status: stored.status.clone(),
        budget_limit_usd: stored.budget_limit_usd,
        token_budget: stored.token_budget,
        budget_window: stored.budget_window.clone(),
        current_spend_usd: stored.current_spend_usd,
        current_tokens_used: stored.current_tokens_used,
 requests_per_minute: stored.requests_per_minute,
 tokens_per_minute: stored.tokens_per_minute,
 max_output_tokens: stored.max_output_tokens,
 model_access: stored.model_access_list.clone(),
        loop_detection: stored.loop_detection.clone(),
        request_count: stored.request_count,
        priority: stored.priority,
        created_at: stored.created_at,
        expires_at: stored.expires_at,
        last_used_at: stored.last_used_at,
        // Carryover fields ride the same stored row read (Req 4.1): present
        // only when the flag is on; every field omitted for flag-off keys.
        // Populated here (not admin.rs) because this is the single
        // construction site shared by list/info/update/revoke views.
        budget_carryover: stored.budget_carryover.then_some(true),
        carryover_credit_usd: stored
            .budget_carryover
            .then_some(stored.carryover_credit),
        carryover_effective_limit_usd: stored
            .budget_carryover
            .then(|| stored.budget_limit_usd)
            .flatten()
            .map(|limit| effective_limit(limit, stored.carryover_credit)),
    }
}

/// Validate all provided [`UpdateKeyParams`] fields per the design "Validation
/// Rules". Only `Some(Some(v))` values are range-checked; clearing a limit
/// (`Some(None)`) and omitting a field (`None`) skip validation. Failures are
/// accumulated so callers receive a complete field-error set.
fn validate_update_params(params: &UpdateKeyParams) -> Result<(), KeyError> {
    let mut errors = ValidationErrors::new();

    if let Some(Some(name)) = &params.name {
        if validate_name(name).is_err() {
            errors.push("name", "name must be between 1 and 128 characters");
        }
    }

    if let Some(Some(budget)) = params.budget_limit_usd {
        if !budget.is_finite() || !(BUDGET_USD_MIN..=BUDGET_USD_MAX).contains(&budget) {
            errors.push(
                "budget_limit_usd",
                "budget must be between 0.01 and 999999999.99",
            );
        }
    }

    if let Some(Some(token_budget)) = params.token_budget {
        if !(TOKEN_BUDGET_MIN..=TOKEN_BUDGET_MAX).contains(&token_budget) {
            errors.push(
                "token_budget",
                "token_budget must be between 1 and 999999999",
            );
        }
    }

    if let Some(Some(rpm)) = params.requests_per_minute {
        if !(RPM_MIN..=RPM_MAX).contains(&rpm) {
            errors.push(
                "requests_per_minute",
                "requests_per_minute must be between 1 and 100000",
            );
        }
    }

 if let Some(Some(tpm)) = params.tokens_per_minute {
 if !(TPM_MIN..=TPM_UPDATE_MAX).contains(&tpm) {
 errors.push(
 "tokens_per_minute",
 "tokens_per_minute must be between 1 and 100000000",
 );
 }
 }

 if let Some(Some(max_output_tokens)) = params.max_output_tokens {
 if max_output_tokens == 0 {
 errors.push(
 "max_output_tokens",
 "max_output_tokens must be a positive integer",
 );
 }
 }

    if let Some(Some(model_access)) = &params.model_access {
        if model_access.is_empty() {
            errors.push("model_access", "model_access must be a non-empty list");
        }
    }

 if let Some(Some(priority)) = params.priority {
 if let Err(error) = validate_priority(priority) {
 errors.push("priority", error.to_string());
 }
 }

    if let Some(Some(loop_detection)) = &params.loop_detection {
        if let Err(loop_errors) =
            loop_detection.merge(&crate::loop_detection::LoopDetectionConfig::default())
        {
            for error in loop_errors {
                errors.push("loop_detection", error.to_string());
            }
        }
    }

        errors.into_result().map_err(KeyError::Validation)
}

/// Validate the merged (stored + patch) carryover state (budget-carryover
/// design D6, Req 1.2/1.5): enabling the flag — or leaving it enabled while
/// removing a prerequisite — must produce a key with a `budget_limit_usd`
/// AND a non-lifetime `budget_window`. Errors name exactly the missing
/// prerequisite(s), matching the existing validation-error shape.
///
/// Mid-window enablement touches no credit (Req 1.7): validation only.
///
/// _Requirements: 1.2, 1.5, 1.7_
fn validate_merged_carryover_state(
    stored: &StoredVirtualKey,
    params: &UpdateKeyParams,
) -> Result<(), KeyError> {
    // Merged state: stored values overlaid with the patch.
    let carryover = params
        .budget_carryover
        .unwrap_or(stored.budget_carryover);
    if !carryover {
        return Ok(());
    }

    let merged_limit = match &params.budget_limit_usd {
        Some(patch) => *patch,
        None => stored.budget_limit_usd,
    };
    let merged_window = match &params.budget_window {
        Some(patch) => patch.clone(),
        None => stored.budget_window.clone(),
    };

    let mut errors = ValidationErrors::new();
    if merged_limit.is_none() {
        errors.push("budget_limit_usd", "budget_carryover requires budget_limit_usd");
    }
    if merged_window.is_none() {
        errors.push(
            "budget_window",
            "budget_carryover requires budget_window (daily/weekly/monthly); lifetime budgets cannot carry over",
        );
    }
    errors.into_result().map_err(KeyError::Validation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_keys::models::{BudgetWindow, CreateKeyParams, ExpiresIn};
    use tempfile::NamedTempFile;

    fn manager() -> (VirtualKeyManager, NamedTempFile) {
        let tmp = NamedTempFile::new().unwrap();
        let mgr = VirtualKeyManager::new(tmp.path()).unwrap();
        (mgr, tmp)
    }

fn create_defaults() -> CreateKeyParams {
    CreateKeyParams {
        name: None,
        budget_limit_usd: None,
        token_budget: None,
        budget_window: None,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access: None,
        expires_in: None,
        loop_detection: None,
        priority: None,
        budget_carryover: None,
    }
}

    /// Req 7.1: a partial update changes only the named field; omitted fields
    /// keep their previous values.
    #[tokio::test]
    async fn update_preserves_omitted_fields() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                name: Some("orig".into()),
                budget_limit_usd: Some(100.0),
                requests_per_minute: Some(60),
                ..create_defaults()
            })
            .await
            .unwrap();

        let params = UpdateKeyParams {
            name: Some(Some("renamed".into())),
            ..Default::default()
        };
        let info = mgr.update_key(&created.id, params).await.unwrap();

        assert_eq!(info.name.as_deref(), Some("renamed"));
        assert_eq!(info.budget_limit_usd, Some(100.0));
        assert_eq!(info.requests_per_minute, Some(60));
    }

    /// Req 7.3: increasing the budget leaves the current spend/token counters
    /// untouched.
    #[tokio::test]
    async fn budget_increase_preserves_spend() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                budget_limit_usd: Some(10.0),
                ..create_defaults()
            })
            .await
            .unwrap();
        mgr.store
            .update_usage_counters(&created.id, 5.0, 100)
            .unwrap();

        let params = UpdateKeyParams {
            budget_limit_usd: Some(Some(50.0)),
            ..Default::default()
        };
        let info = mgr.update_key(&created.id, params).await.unwrap();

        assert_eq!(info.budget_limit_usd, Some(50.0));
        assert!((info.current_spend_usd - 5.0).abs() < 1e-9);
        assert_eq!(info.current_tokens_used, 100);
    }

    /// Req 7.7: setting `expires_in` to `never` removes any existing
    /// expiration.
    #[tokio::test]
    async fn expires_in_never_removes_expiration() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                expires_in: Some(ExpiresIn::OneMonth),
                ..create_defaults()
            })
            .await
            .unwrap();
        assert!(created.expires_at.is_some());

        let params = UpdateKeyParams {
            expires_in: Some(ExpiresIn::Never),
            ..Default::default()
        };
        let info = mgr.update_key(&created.id, params).await.unwrap();

        assert!(info.expires_at.is_none());
    }

    /// Req 7.6: setting `expires_in` to a duration computes a new expiration
    /// relative to now.
    #[tokio::test]
    async fn expires_in_duration_sets_expiration() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();
        assert!(created.expires_at.is_none());

        let before = Utc::now();
        let params = UpdateKeyParams {
            expires_in: Some(ExpiresIn::OneDay),
            ..Default::default()
        };
        let info = mgr.update_key(&created.id, params).await.unwrap();

        let expires_at = info.expires_at.expect("expiration set");
        // Roughly one day out (allowing for test execution time drift).
        let delta = expires_at - before;
        assert!(delta >= chrono::Duration::hours(23));
        assert!(delta <= chrono::Duration::hours(25));
    }

    /// Req 7.8: updating a revoked key is rejected with a conflict (HTTP 409).
    #[tokio::test]
    async fn update_revoked_key_conflicts() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();
        mgr.store
            .update_key(
                &created.id,
                &KeyUpdates {
                    status: Some(KeyStatus::Revoked),
                    ..Default::default()
                },
            )
            .unwrap();

        let err = mgr
            .update_key(&created.id, UpdateKeyParams::default())
            .await
            .unwrap_err();
        assert!(matches!(err, KeyError::KeyRevoked));
    }

    /// Req 7.9: an out-of-range field is rejected with a structured validation
    /// error (HTTP 400).
    #[tokio::test]
    async fn invalid_field_rejected() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();

        let params = UpdateKeyParams {
            budget_limit_usd: Some(Some(0.0)), // below the 0.01 minimum
            ..Default::default()
        };
        let err = mgr.update_key(&created.id, params).await.unwrap_err();

        let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    assert!(errors.errors.iter().any(|e| e.field == "budget_limit_usd"));
}

// --- budget-carryover merged-state validation (design D6) -------------------

/// Helper: assert an update fails validation naming exactly `expected_fields`.
async fn assert_carryover_validation_fields(
    mgr: &VirtualKeyManager,
    id: &str,
    params: UpdateKeyParams,
    expected_fields: &[&str],
) {
    let err = mgr.update_key(id, params).await.unwrap_err();
    let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    let fields: Vec<String> = errors.errors.iter().map(|e| e.field.clone()).collect();
    // Exactly the missing prerequisites are named — no extra, no missing.
    assert_eq!(fields, expected_fields, "fields: {fields:?}");
}

/// Carryover flag true at create with no limit and no window: rejected
/// naming exactly both missing prerequisites (Req 1.2).
#[tokio::test]
async fn carryover_create_missing_limit_and_window_names_both() {
    let (mgr, _tmp) = manager();
    let err = mgr
        .create_key(CreateKeyParams {
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap_err();
    let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    let fields: Vec<String> = errors.errors.iter().map(|e| e.field.clone()).collect();
    assert_eq!(fields, ["budget_limit_usd", "budget_window"], "fields: {fields:?}");
}

/// Flag true at create with a limit but no window (lifetime budget):
/// rejected naming exactly `budget_window` (Req 1.2 / 1.5).
#[tokio::test]
async fn carryover_create_lifetime_window_rejected() {
    let (mgr, _tmp) = manager();
    let err = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap_err();
    let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    let fields: Vec<String> = errors.errors.iter().map(|e| e.field.clone()).collect();
    assert_eq!(fields, ["budget_window"], "fields: {fields:?}");
}

/// Flag true at create with a window but no limit: rejected naming exactly
/// `budget_limit_usd` (Req 1.2).
#[tokio::test]
async fn carryover_create_missing_limit_rejected() {
    let (mgr, _tmp) = manager();
    let err = mgr
        .create_key(CreateKeyParams {
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap_err();
    let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    let fields: Vec<String> = errors.errors.iter().map(|e| e.field.clone()).collect();
    assert_eq!(fields, ["budget_limit_usd"], "fields: {fields:?}");
}

/// Flag true with both prerequisites at create succeeds and starts with
/// zero credit (mid-window enablement accrues nothing, Req 1.7).
#[tokio::test]
async fn carryover_create_with_prerequisites_starts_zero_credit() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();
    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert!(stored.budget_carryover);
    assert_eq!(stored.carryover_credit, 0.0);
}

/// Flag enabled mid-window on a key with limit+window: accepted, credit
/// untouched (stays zero — no accrual at enablement, Req 1.7).
#[tokio::test]
async fn carryover_mid_window_enablement_accrues_nothing() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .unwrap();

    let info = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                budget_carryover: Some(true),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(info.id, created.id);

    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert!(stored.budget_carryover);
    assert_eq!(stored.carryover_credit, 0.0);
}

/// Enabling the flag while clearing the window (merged state loses a
/// prerequisite): rejected naming exactly `budget_window` (Req 1.2/1.5).
#[tokio::test]
async fn carryover_enable_with_cleared_window_rejected() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Patch clears the window while the flag stays on.
    assert_carryover_validation_fields(
        &mgr,
        &created.id,
        UpdateKeyParams {
            budget_window: Some(None),
            ..Default::default()
        },
        &["budget_window"],
    )
    .await;
}

/// Flag-on key patched to remove the limit: rejected naming exactly
/// `budget_limit_usd` on the merged state (Req 1.2).
#[tokio::test]
async fn carryover_enable_with_cleared_limit_rejected() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            ..create_defaults()
        })
        .await
        .unwrap();

    // Enable the flag and clear the limit in one patch.
    assert_carryover_validation_fields(
        &mgr,
        &created.id,
        UpdateKeyParams {
            budget_carryover: Some(true),
            budget_limit_usd: Some(None),
            ..Default::default()
        },
        &["budget_limit_usd"],
    )
    .await;
}

/// Flag stays enabled while both prerequisites are cleared: rejected naming
/// exactly both fields (Req 1.2).
#[tokio::test]
async fn carryover_both_prerequisites_cleared_names_both() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    assert_carryover_validation_fields(
        &mgr,
        &created.id,
        UpdateKeyParams {
            budget_limit_usd: Some(None),
            budget_window: Some(None),
            ..Default::default()
        },
        &["budget_limit_usd", "budget_window"],
    )
    .await;
}

/// Disabling the flag (`Some(false)`) on a key without prerequisites is
/// fine: merged state with the flag off never validates prerequisites.
#[tokio::test]
async fn carryover_disable_never_validates_prerequisites() {
    let (mgr, _tmp) = manager();
    let created = mgr.create_key(create_defaults()).await.unwrap();

    let _ = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                budget_carryover: Some(false),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert!(!stored.budget_carryover);
    assert_eq!(stored.carryover_credit, 0.0);
}

/// Omitted (`None`) update leaves the stored flag untouched (Req 1.1).
#[tokio::test]
async fn carryover_omitted_update_leaves_flag_unchanged() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            budget_limit_usd: Some(100.0),
            budget_window: Some(BudgetWindow::Daily),
            budget_carryover: Some(true),
            ..create_defaults()
        })
        .await
        .unwrap();

    let _ = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                name: Some(Some("touched".into())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert!(stored.budget_carryover);
}

    /// Priority-classes Req 1.1/1.5: PATCH with a priority reports it in the
    /// update response and persists the value; list/get views include it too.
    #[tokio::test]
    async fn update_priority_round_trips_into_info_views() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                priority: Some(10),
                ..create_defaults()
            })
            .await
            .unwrap();

        let info = mgr
            .update_key(
                &created.id,
                UpdateKeyParams {
                    priority: Some(Some(25)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(info.priority, 25);

        let got = mgr.get_key(&created.id).await.unwrap();
        assert_eq!(got.priority, 25);
        let page = mgr
            .list_keys(ListKeysParams { limit: 10, offset: 0 })
            .await
            .unwrap();
        assert!(page.keys.iter().any(|k| k.id == created.id && k.priority == 25));
    }

    /// Priority-classes Req 1.4: PATCH "priority": null (deserialized to
    /// `Some(None)`) resets the priority to the default class 0.
    #[tokio::test]
    async fn update_priority_null_resets_to_zero() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                priority: Some(50),
                ..create_defaults()
            })
            .await
            .unwrap();

        // Simulate the JSON `{"priority": null}` PATCH body exactly: the double
        // option deserializer maps null -> Some(None).
        let params: UpdateKeyParams = serde_json::from_str(r#"{"priority": null}"#).unwrap();
        assert_eq!(params.priority, Some(None));

        let info = mgr.update_key(&created.id, params).await.unwrap();
        assert_eq!(info.priority, 0);

        let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
        assert_eq!(stored.priority, 0);
    }

    /// Priority-classes Req 1.3: an out-of-range PATCH priority is rejected
    /// with a `priority`-field validation error and the stored value is intact.
    #[tokio::test]
    async fn update_priority_out_of_range_reports_field_error() {
        let (mgr, _tmp) = manager();
        let created = mgr
            .create_key(CreateKeyParams {
                priority: Some(10),
                ..create_defaults()
            })
            .await
            .unwrap();

        let err = mgr
            .update_key(
                &created.id,
                UpdateKeyParams {
                    priority: Some(Some(1001)),
                    ..Default::default()
                },
            )
            .await
            .unwrap_err();
        let KeyError::Validation(errors) = err else {
            panic!("expected validation error");
        };
        assert!(errors.errors.iter().any(|e| e.field == "priority"));

        let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
        assert_eq!(stored.priority, 10);
    }

/// Updating an unknown id returns not found (HTTP 404).
#[tokio::test]
async fn update_missing_key_not_found() {
    let (mgr, _tmp) = manager();
    let err = mgr
        .update_key("does-not-exist", UpdateKeyParams::default())
        .await
        .unwrap_err();
    assert!(matches!(err, KeyError::NotFound(_)));
}

/// Output-caps Req 1.6: `max_output_tokens` round-trips through create,
/// update, and info views, and `Some(None)` clears it back to unset.
#[tokio::test]
async fn max_output_tokens_round_trip_set_and_clear() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            max_output_tokens: Some(2_048),
            ..create_defaults()
        })
        .await
        .unwrap();

    let got = mgr.get_key(&created.id).await.unwrap();
    assert_eq!(got.max_output_tokens, Some(2_048));

    let info = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                max_output_tokens: Some(Some(4_096)),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(info.max_output_tokens, Some(4_096));

    // Clear (Some(None)) → unset.
    let info = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                max_output_tokens: Some(None),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(info.max_output_tokens, None);

    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert_eq!(stored.max_output_tokens, None);
}

/// Output-caps Req 1.6: a zero `max_output_tokens` in an update is rejected
/// with a field-annotated validation error and the stored value is intact.
#[tokio::test]
async fn update_max_output_tokens_zero_reports_field_error() {
    let (mgr, _tmp) = manager();
    let created = mgr
        .create_key(CreateKeyParams {
            max_output_tokens: Some(512),
            ..create_defaults()
        })
        .await
        .unwrap();

    let err = mgr
        .update_key(
            &created.id,
            UpdateKeyParams {
                max_output_tokens: Some(Some(0)),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    let KeyError::Validation(errors) = err else {
        panic!("expected validation error");
    };
    assert!(errors.errors.iter().any(|e| e.field == "max_output_tokens"));

    let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
    assert_eq!(stored.max_output_tokens, Some(512));
}


    // --- Task 10.2: list / get / revoke / delete ----------------------------

    /// Req 8.1: `limit == 0` falls back to the default page size and the total
    /// reflects the full store count.
    #[tokio::test]
    async fn list_keys_clamps_zero_to_default_and_reports_total() {
        let (mgr, _tmp) = manager();
        for _ in 0..3 {
            mgr.create_key(create_defaults()).await.unwrap();
        }

        let page = mgr
            .list_keys(ListKeysParams {
                limit: 0,
                offset: 0,
            })
            .await
            .unwrap();

        assert_eq!(page.total, 3);
        assert_eq!(page.keys.len(), 3);
    }

    /// Req 8.1: an oversized `limit` is capped at the manager-level maximum
    /// (100), while the total still reports every stored key.
    #[tokio::test]
    async fn list_keys_caps_limit_at_max() {
        let (mgr, _tmp) = manager();
        for _ in 0..5 {
            mgr.create_key(create_defaults()).await.unwrap();
        }

        // A limit far above the cap still succeeds; with only 5 keys the page
        // returns all of them and the cap does not truncate the result here.
        let page = mgr
            .list_keys(ListKeysParams {
                limit: 10_000,
                offset: 0,
            })
            .await
            .unwrap();

        assert_eq!(page.total, 5);
        assert_eq!(page.keys.len(), 5);
    }

    /// Req 8.2 / 8.5: `get_key` returns the masked prefix and never the full
    /// key value.
    #[tokio::test]
    async fn get_key_returns_masked_prefix() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();

        let info = mgr.get_key(&created.id).await.unwrap();

        // Prefix is exactly the first 8 chars of the full key value.
        assert_eq!(info.key_prefix.len(), 8);
        assert_eq!(info.key_prefix, created.key[..8]);
        assert!(created.key.starts_with(&info.key_prefix));
    }

    /// Req 8.2: `get_key` on an unknown id returns not found (HTTP 404).
    #[tokio::test]
    async fn get_key_missing_not_found() {
        let (mgr, _tmp) = manager();
        let err = mgr.get_key("nope").await.unwrap_err();
        assert!(matches!(err, KeyError::NotFound(_)));
    }

    /// Req 8.3: revoking an active key sets its status to revoked.
    #[tokio::test]
    async fn revoke_sets_status_revoked() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();

        let info = mgr.revoke_key(&created.id).await.unwrap();
        assert_eq!(info.status, KeyStatus::Revoked);

        let stored = mgr.store.get_key_by_id(&created.id).unwrap().unwrap();
        assert_eq!(stored.status, KeyStatus::Revoked);
    }

    /// Req 8.6: revoking an already-revoked key is idempotent — it returns the
    /// current status without error and without modification.
    #[tokio::test]
    async fn revoke_already_revoked_is_idempotent() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();

        let first = mgr.revoke_key(&created.id).await.unwrap();
        assert_eq!(first.status, KeyStatus::Revoked);

        // Second revoke succeeds and remains revoked.
        let second = mgr.revoke_key(&created.id).await.unwrap();
        assert_eq!(second.status, KeyStatus::Revoked);
    }

    /// Req 8.3: revoking an unknown id returns not found (HTTP 404).
    #[tokio::test]
    async fn revoke_missing_not_found() {
        let (mgr, _tmp) = manager();
        let err = mgr.revoke_key("nope").await.unwrap_err();
        assert!(matches!(err, KeyError::NotFound(_)));
    }

    /// Req 8.4: deleting a key removes the record; a subsequent `get_key`
    /// returns not found.
    #[tokio::test]
    async fn delete_removes_key() {
        let (mgr, _tmp) = manager();
        let created = mgr.create_key(create_defaults()).await.unwrap();

        mgr.delete_key(&created.id).await.unwrap();

        let err = mgr.get_key(&created.id).await.unwrap_err();
        assert!(matches!(err, KeyError::NotFound(_)));
        assert!(mgr.store.get_key_by_id(&created.id).unwrap().is_none());
    }

    /// Req 8.4: deleting an unknown id returns not found (HTTP 404).
    #[tokio::test]
    async fn delete_missing_not_found() {
        let (mgr, _tmp) = manager();
        let err = mgr.delete_key("nope").await.unwrap_err();
        assert!(matches!(err, KeyError::NotFound(_)));
    }

    // --- Task 10.3: property-based tests ------------------------------------

    use proptest::prelude::*;

    /// Build a fresh single-threaded runtime for one proptest case. proptest
    /// test bodies are synchronous, so each case drives the async manager API
    /// via `block_on`. A fresh runtime + fresh `manager()` keeps every case
    /// isolated.
    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Runtime::new().unwrap()
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 64,
            .. ProptestConfig::default()
        })]

        // Feature: virtual-key-management, Property 13: Partial Update Preservation
        //
        // For any virtual key and any partial update touching a subset of
        // fields, only the provided fields change; omitted fields retain their
        // previous values.
        //
        // **Validates: Requirements 7.1, 7.3**

        /// A partial update that touches a random subset of {name, budget}
        /// changes only those fields and preserves everything else (here the
        /// fixed requests_per_minute).
        #[test]
        fn prop_partial_update_preserves_omitted_fields(
            name0 in "[a-zA-Z0-9 ]{1,32}",
            budget0 in 0.01f64..=1000.0,
            update_name in any::<bool>(),
            name1 in "[a-zA-Z0-9 ]{1,32}",
            update_budget in any::<bool>(),
            budget1 in 0.01f64..=1000.0,
        ) {
            let (updated, exp_name, exp_budget) = rt().block_on(async {
                let (mgr, _tmp) = manager();
                let created = mgr
                    .create_key(CreateKeyParams {
                        name: Some(name0.clone()),
                        budget_limit_usd: Some(budget0),
                        requests_per_minute: Some(60),
                        ..create_defaults()
                    })
                    .await
                    .unwrap();

                let params = UpdateKeyParams {
                    name: if update_name { Some(Some(name1.clone())) } else { None },
                    budget_limit_usd: if update_budget { Some(Some(budget1)) } else { None },
                    ..Default::default()
                };
                let updated = mgr.update_key(&created.id, params).await.unwrap();

                let exp_name = if update_name { name1.clone() } else { name0.clone() };
                let exp_budget = if update_budget { budget1 } else { budget0 };
                (updated, exp_name, exp_budget)
            });

            // Provided fields changed to the new value; omitted fields kept old.
            prop_assert_eq!(updated.name.as_deref(), Some(exp_name.as_str()));
            prop_assert!(
                (updated.budget_limit_usd.unwrap() - exp_budget).abs() < 1e-9
            );
            // requests_per_minute was never in any update payload.
            prop_assert_eq!(updated.requests_per_minute, Some(60));
        }

        /// Increasing the budget never changes the current spend or token
        /// counters (Req 7.3).
        #[test]
        fn prop_budget_increase_preserves_spend(
            budget0 in 0.01f64..=500.0,
            spend in 0.0f64..=100.0,
            tokens in 0u64..=100_000,
            increase in 0.01f64..=499.0,
        ) {
            let (spend_after, tokens_after, budget_after) = rt().block_on(async {
                let (mgr, _tmp) = manager();
                let created = mgr
                    .create_key(CreateKeyParams {
                        budget_limit_usd: Some(budget0),
                        ..create_defaults()
                    })
                    .await
                    .unwrap();
                mgr.store
                    .update_usage_counters(&created.id, spend, tokens as i64)
                    .unwrap();

                let new_budget = budget0 + increase;
                let info = mgr
                    .update_key(
                        &created.id,
                        UpdateKeyParams {
                            budget_limit_usd: Some(Some(new_budget)),
                            ..Default::default()
                        },
                    )
                    .await
                    .unwrap();
                (info.current_spend_usd, info.current_tokens_used, info.budget_limit_usd)
            });

            prop_assert!((spend_after - spend).abs() < 1e-6);
            prop_assert_eq!(tokens_after, tokens);
            prop_assert!(budget_after.is_some());
        }

        // Feature: virtual-key-management, Property 14: Key Masking
        //
        // For any created key, get_key/list_keys expose a key_prefix equal to
        // exactly the first 8 characters of the full key value, and the full
        // key value never appears in the serialized VirtualKeyInfo.
        //
        // **Validates: Requirements 8.1, 8.5**

        /// The masked prefix is the first 8 chars of the full key, and the full
        /// key value is absent from the JSON view (from both get and list).
        #[test]
        fn prop_key_masking(_seed in 0u64..1_000) {
            let (full_key, get_prefix, list_prefix, json_get, json_list) =
                rt().block_on(async {
                    let (mgr, _tmp) = manager();
                    let created = mgr.create_key(create_defaults()).await.unwrap();

                    let g = mgr.get_key(&created.id).await.unwrap();
                    let page = mgr
                        .list_keys(ListKeysParams { limit: 0, offset: 0 })
                        .await
                        .unwrap();
                    let l = page.keys.into_iter().next().unwrap();

                    let json_get = serde_json::to_string(&g).unwrap();
                    let json_list = serde_json::to_string(&l).unwrap();
                    (created.key, g.key_prefix, l.key_prefix, json_get, json_list)
                });

            prop_assert!(full_key.len() >= 8);
            prop_assert_eq!(&get_prefix, &full_key[..8]);
            prop_assert_eq!(&list_prefix, &full_key[..8]);
            // The full secret must never leak into the masked view.
            prop_assert!(!json_get.contains(&full_key));
            prop_assert!(!json_list.contains(&full_key));
        }

        // Feature: virtual-key-management, Property 16: Pagination Correctness
        //
        // For any collection of N keys and any (limit, offset), the returned
        // page contains exactly min(effective_limit, N - offset) keys and the
        // total equals N. The manager clamps limit to <=100 and treats limit==0
        // as the default 50, so the expectation uses the effective limit.
        //
        // **Validates: Requirements 10.5**

        /// Page length matches the effective-limit arithmetic and total == N.
        #[test]
        fn prop_pagination_correctness(
            n in 0usize..=25,
            limit in 1u32..=200,
            offset in 0u32..=25,
        ) {
            let (page_len, total) = rt().block_on(async {
                let (mgr, _tmp) = manager();
                for _ in 0..n {
                    mgr.create_key(create_defaults()).await.unwrap();
                }
                let page = mgr
                    .list_keys(ListKeysParams { limit, offset })
                    .await
                    .unwrap();
                (page.keys.len(), page.total)
            });

let effective = if limit == 0 { 50 } else { limit.min(100) };
let remaining = (n as u32).saturating_sub(offset);
let expected = effective.min(remaining) as usize;

prop_assert_eq!(page_len, expected);
prop_assert_eq!(total, n as u64);
}
}

// --- Task 5: lifecycle window transitions (Req 4.1) ---------------------

/// Seed spend directly on a key so tests do not depend on usage settlement.
fn seed_spend(mgr: &VirtualKeyManager, key_id: &str, spend: f64, tokens: u64) {
let updates = KeyUpdates {
current_spend_usd: Some(spend),
current_tokens_used: Some(tokens),
..Default::default()
};
mgr.store.update_key(key_id, &updates).unwrap();
}

fn load_stored(mgr: &VirtualKeyManager, key_id: &str) -> StoredVirtualKey {
mgr.store
.get_key_by_id(key_id)
.unwrap()
.expect("key must exist")
}

/// Whole-second bounds for anchor assertions: durable anchors are Unix
/// seconds, so compare on `timestamp()` values with a one-second cushion
/// on the upper bound.
fn anchor_within(
anchor: chrono::DateTime<Utc>,
before: chrono::DateTime<Utc>,
after: chrono::DateTime<Utc>,
) -> bool {
let ts = anchor.timestamp();
ts >= before.timestamp() && ts <= after.timestamp() + 1
}

/// Lifetime → recurring edit initializes the durable window anchor
/// atomically with the edit and preserves accrued usage (Req 4.1).
#[tokio::test]
async fn lifetime_to_recurring_edit_initializes_anchor_and_preserves_usage() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
token_budget: Some(50_000),
..create_defaults()
})
.await
.unwrap();
// A fresh key with no window requested is a lifetime key.
assert!(load_stored(&mgr, &created.id).budget_window.is_none());

seed_spend(&mgr, &created.id, 25.0, 7_000);

let before = Utc::now();
let info = mgr
.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(Some(BudgetWindow::Daily)),
..Default::default()
},
)
.await
.unwrap();
let after = Utc::now();

assert_eq!(info.budget_window, Some(BudgetWindow::Daily));
let stored = load_stored(&mgr, &created.id);
let anchor = stored
.window_start
.expect("anchor must be initialized by the edit");
assert!(anchor_within(anchor, before, after), "anchor must be ~now");
// Accrued usage is preserved, not reset.
assert_eq!(stored.current_spend_usd, 25.0);
assert_eq!(stored.current_tokens_used, 7_000);
// The edit bumped the policy revision so stale admissions reject.
let current_revision = mgr
.store_for_priority()
.get_policy_revision(&created.id)
.unwrap()
.unwrap();
assert!(current_revision > 0, "edit must bump policy_revision");
}

/// Daily → monthly switch: anchor restarts at now, counters zero, and
/// durable carryover credit carries across the kind change (Req 4.1).
#[tokio::test]
async fn window_kind_switch_restarts_anchor_zeroes_counters_keeps_credit() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
token_budget: Some(50_000),
budget_window: Some(BudgetWindow::Daily),
budget_carryover: Some(true),
..create_defaults()
})
.await
.unwrap();

seed_spend(&mgr, &created.id, 40.0, 9_000);
// Seed durable credit like an accrual would.
mgr.store
.update_key(
&created.id,
&KeyUpdates {
carryover_credit: Some(12.5),
..Default::default()
},
)
.unwrap();

let before = Utc::now();
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(Some(BudgetWindow::Monthly)),
..Default::default()
},
)
.await
.unwrap();
let after = Utc::now();

let stored = load_stored(&mgr, &created.id);
assert_eq!(stored.budget_window, Some(BudgetWindow::Monthly));
let anchor = stored.window_start.expect("anchor must be restarted");
assert!(anchor_within(anchor, before, after), "anchor must restart at now");
// New window kind starts fresh counters.
assert_eq!(stored.current_spend_usd, 0.0);
assert_eq!(stored.current_tokens_used, 0);
// Credit is allowance, not window usage: it carries across.
assert_eq!(stored.carryover_credit, 12.5);
}

/// Clearing the window back to lifetime keeps accrued usage and clears the
/// anchor and any carryover credit (Req 4.1).
#[tokio::test]
async fn clear_window_to_lifetime_keeps_usage_and_clears_anchor_and_credit() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
token_budget: Some(50_000),
budget_window: Some(BudgetWindow::Daily),
budget_carryover: Some(true),
..create_defaults()
})
.await
.unwrap();

seed_spend(&mgr, &created.id, 15.0, 2_000);
mgr.store
.update_key(
&created.id,
&KeyUpdates {
carryover_credit: Some(5.0),
..Default::default()
},
)
.unwrap();

mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(None),
// Merged-state validation: carryover requires a window, so clearing
// the window must also disable the flag (validation rejects the
// carryover-on lifetime state).
budget_carryover: Some(false),
..Default::default()
},
)
.await
.unwrap();

let stored = load_stored(&mgr, &created.id);
assert!(stored.budget_window.is_none());
assert!(stored.window_start.is_none(), "lifetime rows carry no anchor");
// A lifetime budget never resets: accrued usage is preserved.
assert_eq!(stored.current_spend_usd, 15.0);
assert_eq!(stored.current_tokens_used, 2_000);
// Credit only has meaning for a recurring window; a later re-enable must
// not resurrect stale credit.
assert_eq!(stored.carryover_credit, 0.0);
}

/// Re-enabling a window on a lifetime row initializes a fresh anchor and
/// preserves the accrued (lifetime) usage (Req 4.1).
#[tokio::test]
async fn reenable_window_initializes_fresh_anchor_preserving_usage() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
budget_window: Some(BudgetWindow::Daily),
..create_defaults()
})
.await
.unwrap();

seed_spend(&mgr, &created.id, 10.0, 1_000);
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(None),
..Default::default()
},
)
.await
.unwrap();

let before = Utc::now();
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(Some(BudgetWindow::Weekly)),
..Default::default()
},
)
.await
.unwrap();
let after = Utc::now();

let stored = load_stored(&mgr, &created.id);
assert_eq!(stored.budget_window, Some(BudgetWindow::Weekly));
let anchor = stored.window_start.expect("re-enable initializes an anchor");
assert!(anchor_within(anchor, before, after), "anchor must be ~now");
// Usage accrued while the key was lifetime is preserved.
assert_eq!(stored.current_spend_usd, 10.0);
assert_eq!(stored.current_tokens_used, 1_000);
}

/// Same-kind edit (or a NULL-anchor legacy row healed by a same-kind edit)
/// leaves counters untouched and initializes the anchor to now without
/// fabricating history (Req 4.1 safe recovery).
#[tokio::test]
async fn null_anchor_same_kind_edit_heals_anchor_without_fabricating_history() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
budget_window: Some(BudgetWindow::Daily),
..create_defaults()
})
.await
.unwrap();
seed_spend(&mgr, &created.id, 30.0, 3_000);

// Simulate a legacy row: windowed but with a NULL anchor.
mgr.store
.update_key(
&created.id,
&KeyUpdates {
window_start: Some(None),
..Default::default()
},
)
.unwrap();
let legacy = load_stored(&mgr, &created.id);
assert!(legacy.window_start.is_none());

let before = Utc::now();
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(Some(BudgetWindow::Daily)),
..Default::default()
},
)
.await
.unwrap();
let after = Utc::now();

let stored = load_stored(&mgr, &created.id);
let anchor = stored
.window_start
.expect("same-kind edit on NULL anchor heals it to now");
assert!(anchor_within(anchor, before, after), "healed anchor must be ~now");
// No fabricated history: counters stay as recorded.
assert_eq!(stored.current_spend_usd, 30.0);
assert_eq!(stored.current_tokens_used, 3_000);
}

/// Edit during in-flight admission: the lifecycle edit bumps the policy
/// revision, so an admission holding the pre-edit revision rejects instead
/// of using the stale policy (Req 3.4). The store-level mismatch contract
/// itself is covered by the store test `policy_revision_mismatch_rejects`;
/// this test pins the lifecycle side of the race.
#[tokio::test]
async fn lifecycle_edit_bumps_policy_revision_so_stale_admission_rejects() {
use crate::virtual_keys::contracts::{KeyIdentity, RouteClass};
use crate::virtual_keys::store::DEFAULT_RESERVATION_LEASE_SECS;
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(10.0),
budget_window: Some(BudgetWindow::Daily),
..create_defaults()
})
.await
.unwrap();

// Authentication observed the pre-edit revision ...
let stale_revision = mgr
.store_for_priority()
.get_policy_revision(&created.id)
.unwrap()
.expect("key must exist");

// ... the operator edits the key mid-flight ...
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_limit_usd: Some(Some(20.0)),
..Default::default()
},
)
.await
.unwrap();

// ... the in-flight admission presents the stale revision and must reject.
let identity = KeyIdentity {
key_id: created.id.clone(),
observed_policy_revision: stale_revision,
};
let err = mgr
.store_for_priority()
.admit_reservation(
&identity,
"gpt-4",
RouteClass::BillableBounded,
1.0,
10,
"req-stale-revision",
DEFAULT_RESERVATION_LEASE_SECS,
)
.unwrap_err();
assert_eq!(err.status_code(), axum::http::StatusCode::FORBIDDEN);
}

/// Every lifecycle edit — window or not — leaves the durable row
/// internally consistent: an anchor whenever a window exists, and none
/// when the row is lifetime.
#[tokio::test]
async fn window_and_anchor_stay_consistent_across_edits() {
let (mgr, _tmp) = manager();
let created = mgr
.create_key(CreateKeyParams {
budget_limit_usd: Some(100.0),
..create_defaults()
})
.await
.unwrap();

for window in [BudgetWindow::Daily, BudgetWindow::Monthly, BudgetWindow::Weekly] {
mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(Some(window.clone())),
..Default::default()
},
)
.await
.unwrap();
let stored = load_stored(&mgr, &created.id);
assert_eq!(stored.budget_window, Some(window.clone()));
assert!(
stored.window_start.is_some(),
"a windowed row must always carry an anchor"
);
}

mgr.update_key(
&created.id,
UpdateKeyParams {
budget_window: Some(None),
..Default::default()
},
)
.await
.unwrap();
let stored = load_stored(&mgr, &created.id);
assert!(stored.budget_window.is_none());
assert!(stored.window_start.is_none());
}
}
