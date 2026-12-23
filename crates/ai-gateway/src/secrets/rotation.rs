//! Master-key rotation pipeline (master-key-kms-rotation, design
//! Component 3).
//!
//! One [`rotate_master_key`] run:
//!
//! 1. Serializes on the per-path rotation lock (`try_lock_owned`; a
//!    concurrent rotation is refused with [`SecretError::RotationInProgress`]
//!    and the `master_key_rotation_conflicts_total` counter).
//! 2. Appends a NEW key version FIRST (crash-safe ordering, Req 2.2):
//!    the new version is persisted with the old one retained, so a crash
//!    before re-encryption leaves every ciphertext decryptable by a
//!    retained version. In KMS mode the new locally-generated version is
//!    wrapped through the configured backend before the file is written
//!    (`encode_key_file` re-wraps a wrapped file; Req 4.4).
//! 3. Re-encrypts every stored secret with the new current key version,
//! enumerating the closed [`PURPOSES`] registry: config values
//! (provider keys/secrets, web-search key, guardrail keys, the memory
//! Qdrant key and the smart-routing Jev key — ONE batched save-apply
//! reusing the admin config persistence pipeline), then the OAuth /
//! Copilot token files, the virtual-key store, the config-history store
//! and the admin TOTP seeds. Individual decrypt failures are counted in
//! `secrets_failed`, never abort (Req 2.4); only infrastructure errors
//! (cannot append the version, cannot save the config) abort the run.
//! A whole-store re-encrypt failure marks the run `partial` and keeps
//! EVERY retired version alive for that store (its blobs were never
//! scanned, so the prune must not remove the versions they sit on).
//! 4. Prunes retired versions past `secrets.master_key.retention_days`
//! using REAL counts: the re-encrypted config enumeration plus every
//! version still referenced by a failed store blob (those versions
//! are skipped by the prune and warned about).
//!
//! Never logs key material or ciphertext — only version numbers, counts
//! and store names (Req 8.3).
//!
//! The offline twin [`rotate_master_key_offline`] (design Component 5,
//! Req 2.5) drives the identical pipeline for the `ai-gateway
//! rotate-key` CLI subcommand without a live [`AppState`]; the CLI
//! refuses to run while a gateway process is live
//! ([`offline_rotation_refusal`]) and prints the
//! [`RotationReport`] as JSON ([`rotation_report_json`]). Both paths
//! converge in [`finish_rotation`], the one shared count-merge + prune
//! + report tail.
//!
//! [`collect_store_version_references`] is the read-only seam the
//! config layer's startup prune uses to gather the same out-of-config
//! store counts (config → secrets dependency direction preserved: the
//! helper lives here and is called from `config::validation`).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use serde::Serialize;

use super::{SecretError, PURPOSES};
use crate::gateway::AppState;

/// Typed result of one master-key rotation run (Req 5.3).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct RotationReport {
/// The key version this rotation created and switched to.
pub version_created: u32,
/// Blobs rewritten under the new current key version.
pub secrets_re_encrypted: u64,
/// Blobs no retained version could decrypt (pre-existing undecryptable)
/// or that failed to re-encrypt; never aborts the rotation (Req 2.4).
pub secrets_failed: u64,
/// Retired versions removed by the post-rotation retention prune.
pub pruned_versions: Vec<u32>,
}

impl RotationReport {
/// Rotation outcome for events and metrics: `"partial"` when any blob
/// failed to re-encrypt, `"success"` otherwise.
pub fn outcome(&self) -> &'static str {
if self.secrets_failed > 0 {
"partial"
} else {
"success"
}
}
}

/// Re-encryption route for every entry of the closed [`PURPOSES`]
/// registry; `None` for anything outside the registry. The rotation
/// pipeline resolves every registry entry through this table before
/// re-encrypting, so a purpose without a route fails loudly here instead
/// of silently keeping its blobs on retired key versions (Req 2.6).
///
/// Note on envelope purposes: the OAuth/Copilot token files, the
/// virtual-key rows, the config-history snapshots AND the memory Qdrant
/// + smart-routing Jev keys are all sealed with `encrypt_provider_secret`
/// (envelope purpose `provider_secret`); `provider_key` is the registry
/// name for the `api_key_encrypted` field specifically.
pub(crate) fn re_encrypt_route(purpose: &str) -> Option<&'static str> {
 match purpose {
 "provider_key" => Some("config:providers[].api_key_encrypted"),
 "provider_secret" => Some(
 "config:providers[].api_secret_encrypted + memory.qdrant.api_key_encrypted + \
 smart_routing.jev.api_key_encrypted + oauth_tokens.enc + copilot_tokens.enc + \
 virtual_keys.encrypted_key + config_snapshots.payload_encrypted",
 ),
 "oauth_token" => Some("store:oauth_tokens.enc"),
 "copilot_credential" => Some("store:copilot_tokens.enc"),
 "virtual_key" => Some("store:virtual_keys.encrypted_key"),
 "config_snapshot" => Some("store:config_snapshots.payload_encrypted"),
 "web_search_key" => Some("config:web_search.api_key_encrypted"),
 "guardrail_key" => Some("config:guardrails.providers[].settings.api_key_encrypted"),
 "admin-totp" => Some("store:users.totp_enc"),
 _ => None,
 }
}

/// Outcome of re-encrypting one config-held ciphertext.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BlobOutcome {
/// The blob was already on the current key version — nothing written.
AlreadyCurrent,
/// Rewritten under the new current key version.
ReEncrypted(String),
/// No retained version decrypts it, or re-encryption failed — counted,
/// never aborting (Req 2.4).
Failed,
}

/// Decrypt `ciphertext` (any retained version) and re-encrypt it with
/// the CURRENT key version under the same `purpose`. Blobs already on
/// the current version are skipped so idempotent re-runs rewrite
/// nothing. Never logs the plaintext or ciphertext.
fn re_encrypt_blob(purpose: &str, ciphertext: &str, current_version: u32) -> BlobOutcome {
if super::decrypting_version_for(purpose, ciphertext) == Some(current_version) {
return BlobOutcome::AlreadyCurrent;
}
match super::decrypt_for_purpose(purpose, ciphertext)
.and_then(|plaintext| super::encrypt_for_purpose(purpose, &plaintext))
{
Ok(new_blob) => BlobOutcome::ReEncrypted(new_blob),
Err(_) => BlobOutcome::Failed,
}
}

/// Re-encrypt every config-held ciphertext (provider keys/secrets, the
/// web-search key, guardrail provider keys, the memory Qdrant key and
/// the smart-routing Jev key) in place. Returns the per-field counts;
/// `failed` blobs are left untouched so the operator can re-enter them
/// (they stay `undecryptable`, never silently dropped).
fn re_encrypt_config_values(
 config: &mut crate::config::Config,
 current_version: u32,
) -> (u64, u64) {
 let mut re_encrypted = 0u64;
 let mut failed = 0u64;

for provider in &mut config.providers {
// Both provider fields are sealed under the `provider_secret`
// envelope purpose (see `encrypt_provider_secret`); the registry's
// `provider_key` names the `api_key_encrypted` field.
if let Some(ciphertext) = provider.api_key_encrypted.clone() {
match re_encrypt_blob("provider_secret", &ciphertext, current_version) {
outcome @ BlobOutcome::ReEncrypted(_) => {
provider.api_key_encrypted = Some(re_encrypted_blob(outcome));
re_encrypted += 1;
}
BlobOutcome::Failed => failed += 1,
BlobOutcome::AlreadyCurrent => {}
}
}
if let Some(ciphertext) = provider.api_secret_encrypted.clone() {
match re_encrypt_blob("provider_secret", &ciphertext, current_version) {
outcome @ BlobOutcome::ReEncrypted(_) => {
provider.api_secret_encrypted = Some(re_encrypted_blob(outcome));
re_encrypted += 1;
}
BlobOutcome::Failed => failed += 1,
BlobOutcome::AlreadyCurrent => {}
}
}
}

if let Some(web_search) = config.web_search.as_mut() {
if let Some(ciphertext) = web_search.api_key_encrypted.clone() {
match re_encrypt_blob("web_search_key", &ciphertext, current_version) {
outcome @ BlobOutcome::ReEncrypted(_) => {
web_search.api_key_encrypted = Some(re_encrypted_blob(outcome));
re_encrypted += 1;
}
BlobOutcome::Failed => failed += 1,
BlobOutcome::AlreadyCurrent => {}
}
}
}

 if let Some(guardrails) = config.guardrails.as_mut() {
 for provider in &mut guardrails.providers {
 if let Some(ciphertext) = provider.settings.api_key_encrypted.clone() {
 match re_encrypt_blob("guardrail_key", &ciphertext, current_version) {
 outcome @ BlobOutcome::ReEncrypted(_) => {
 provider.settings.api_key_encrypted = Some(re_encrypted_blob(outcome));
 re_encrypted += 1;
 }
 BlobOutcome::Failed => failed += 1,
 BlobOutcome::AlreadyCurrent => {}
 }
 }
 }
 }

 // The memory Qdrant key and the smart-routing Jev key are sealed
 // under the `provider_secret` envelope purpose (see
 // `normalize_memory_qdrant_credentials` /
 // `normalize_smart_routing_credentials` in the admin save path and
 // the decrypt calls in `memory::config` / `smart_routing::config`).
 if let Some(ciphertext) = config
 .memory
 .as_mut()
 .and_then(|memory| memory.qdrant.as_mut())
 .and_then(|qdrant| qdrant.api_key_encrypted.clone())
 {
 let qdrant = config
 .memory
 .as_mut()
 .and_then(|memory| memory.qdrant.as_mut())
 .expect("qdrant config present");
 match re_encrypt_blob("provider_secret", &ciphertext, current_version) {
 outcome @ BlobOutcome::ReEncrypted(_) => {
 qdrant.api_key_encrypted = Some(re_encrypted_blob(outcome));
 re_encrypted += 1;
 }
 BlobOutcome::Failed => failed += 1,
 BlobOutcome::AlreadyCurrent => {}
 }
 }

 if let Some(jev) = config.smart_routing.jev.as_mut() {
 if let Some(ciphertext) = jev.api_key_encrypted.clone() {
 match re_encrypt_blob("provider_secret", &ciphertext, current_version) {
 outcome @ BlobOutcome::ReEncrypted(_) => {
 jev.api_key_encrypted = Some(re_encrypted_blob(outcome));
 re_encrypted += 1;
 }
 BlobOutcome::Failed => failed += 1,
 BlobOutcome::AlreadyCurrent => {}
 }
 }
 }

 (re_encrypted, failed)
}

/// Extract the rewritten blob from a [`BlobOutcome::ReEncrypted`].
/// Panics on any other variant — callers only pass match arms that
/// already proved the variant.
fn re_encrypted_blob(outcome: BlobOutcome) -> String {
match outcome {
BlobOutcome::ReEncrypted(blob) => blob,
_ => unreachable!("caller matched BlobOutcome::ReEncrypted"),
}
}

/// Merge the per-version counts from every store that reported blobs a
/// failed re-encrypt left behind. Versions with a nonzero count are
/// skipped by `prune_expired_versions` (stale-ciphertext guard).
fn merge_stale_versions(
base: &mut BTreeMap<u32, u64>,
stale: &BTreeMap<u32, u64>,
) {
for (version, count) in stale {
*base.entry(*version).or_insert(0) += count;
}
}

/// Persist `config` and apply it to the live gateway with ONE batched
/// save-apply — the same pipeline the admin `PUT /admin/config`
/// handler drives (config-history capture, atomic YAML save, runtime
/// apply, applied-hash record) so the hot-reload runtime reset happens
/// exactly once per rotation (design Component 3, Req 2.3).
///
/// The whole read-modify-save-apply runs under the admin
/// `CONFIG_WRITE_LOCK`, the same mutex every whole-config save path
/// serializes on: a concurrent `PUT /admin/config` between the
/// rotation's config clone and its save would otherwise be silently
/// clobbered. The rotation caller acquires the lock BEFORE cloning the
/// live config, so the clone → re-encrypt → save window is exclusive.
///
/// On an apply rejection the prior on-disk bytes are restored (the
/// admin handler's rollback rule), EXCEPT the post-publish memory
/// failure shape: there the config WAS saved and swapped and only the
/// memory component kept its previous settings — that is disclosed and
/// the rotation continues.
async fn save_and_apply_config(
 state: &AppState,
 config: &crate::config::Config,
) -> Result<(), SecretError> {
 crate::config_history::capture_before_overwrite(
 state,
 crate::config_history::SnapshotSource::ApiSave,
 config,
 )
 .await;

let config_path = state.config_path.clone();
let config_to_write = config.clone();
let saved = tokio::task::spawn_blocking(
move || -> Result<Option<Vec<u8>>, String> {
let prior = std::fs::read(config_path.as_ref()).ok();
crate::config::save_config(config_path.as_ref(), &config_to_write)?;
Ok(prior)
},
)
.await
.map_err(|error| SecretError::ConfigPersist(format!("config save task failed to run: {error}")))?
.map_err(SecretError::ConfigPersist)?;
let prior_file_bytes = saved;

match crate::gateway::apply_runtime_config_update(state, config.clone()).await {
Ok(()) => {}
Err(rejection) => {
let post_publish_memory_failure = rejection.field.as_deref() == Some("memory")
&& rejection.kind == crate::gateway::ConfigApplyRejectionKind::ReloadFailed;
if post_publish_memory_failure {
tracing::warn!(
error = %rejection,
"Master-key rotation: config saved and published but memory reload \
failed; the re-encrypted configuration stays applied"
);
} else {
if let Some(prior) = prior_file_bytes.clone() {
let restore_path = state.config_path.clone();
let restore = tokio::task::spawn_blocking(move || {
std::fs::write(restore_path.as_ref(), &prior)
});
match restore.await {
Ok(Ok(())) => {}
Ok(Err(error)) => tracing::warn!(
error = %error,
"Master-key rotation: restoring the prior config file failed"
),
Err(error) => tracing::warn!(
error = %error,
"Master-key rotation: restoring the prior config file task failed"
),
}
}
return Err(SecretError::ConfigPersist(rejection.to_string()));
}
}
}
crate::config_history::record_applied_hash_for_current(state).await;
Ok(())
}

/// Re-encrypt every out-of-config secret store with the new current key
/// version. Each store skips blobs already on the current version
/// (idempotent re-runs) and reports `(re_encrypted, failed,
/// stale_versions)`. A whole-store infrastructure failure contributes a
/// CONSERVATIVE report instead of being dropped: every retired version
/// of the current key file is marked stale with count ≥ 1, so the prune
/// keeps them all alive (the store's blobs were never scanned — they
/// could sit on any of those versions) and the outcome is `partial`.
/// The rotation itself never aborts on store errors (Req 2.4).
fn re_encrypt_stores(
 key_path: &std::path::Path,
 virtual_key_store: Arc<crate::virtual_keys::KeyStore>,
 config_history: Arc<crate::config_history::HistoryStore>,
 admin_auth_store: crate::admin_auth::store::AdminAuthStore,
) -> Vec<(&'static str, super::StoreReEncryptReport)> {
 let mut reports = Vec::new();
 let storage_dir = key_path
 .parent()
 .unwrap_or_else(|| std::path::Path::new("."));

 let oauth = crate::oauth::store::OAuthTokenStore::new(
 crate::oauth::store::OAuthTokenStore::default_path(storage_dir),
 );
 match oauth.re_encrypt() {
 Ok(report) => reports.push(("oauth_tokens.enc", report)),
 Err(error) => {
 tracing::warn!(
 store = "oauth_tokens.enc",
 error = %error,
 "Master-key rotation: store re-encrypt failed; keeping every retired version alive for the unscanned store"
 );
 reports.push((
 "oauth_tokens.enc",
 conservative_stale_report(key_path),
 ));
 }
 }

 let copilot = crate::oauth::github_copilot::store::CopilotTokenStore::new(
 crate::oauth::github_copilot::store::CopilotTokenStore::default_path(storage_dir),
 );
 match copilot.re_encrypt() {
 Ok(report) => reports.push(("copilot_tokens.enc", report)),
 Err(error) => {
 tracing::warn!(
 store = "copilot_tokens.enc",
 error = %error,
 "Master-key rotation: store re-encrypt failed; keeping every retired version alive for the unscanned store"
 );
 reports.push((
 "copilot_tokens.enc",
 conservative_stale_report(key_path),
 ));
 }
 }

 match virtual_key_store.re_encrypt_keys() {
 Ok(report) => reports.push(("virtual_keys", report)),
 Err(error) => {
 tracing::warn!(
 store = "virtual_keys",
 error = %error,
 "Master-key rotation: store re-encrypt failed; keeping every retired version alive for the unscanned store"
 );
 reports.push(("virtual_keys", conservative_stale_report(key_path)));
 }
 }

 match config_history.re_encrypt_snapshots() {
 Ok(report) => reports.push(("config_snapshots", report)),
 Err(error) => {
 tracing::warn!(
 store = "config_snapshots",
 error = %error,
 "Master-key rotation: store re-encrypt failed; keeping every retained version alive for the unscanned store"
 );
 reports.push((
 "config_snapshots",
 conservative_stale_report(key_path),
 ));
 }
 }

 match admin_auth_store.re_encrypt_totp_seeds() {
 Ok(report) => reports.push(("admin_totp", report)),
 Err(error) => {
 tracing::warn!(
 store = "admin_totp",
 error = %error,
 "Master-key rotation: store re-encrypt failed; keeping every retired version alive for the unscanned store"
 );
 reports.push(("admin_totp", conservative_stale_report(key_path)));
 }
 }

 reports
}

/// Conservative report for a store whose blobs could NOT be scanned
/// (whole-store error, failed blocking task, or an offline in-memory
/// fallback standing in for the real store): every retired version of
/// the current key file is marked stale with count 1 so the prune
/// skips ALL of them. A conservative failed count also marks the
/// rotation outcome `partial`.
fn conservative_stale_report(key_path: &std::path::Path) -> super::StoreReEncryptReport {
 let mut report = super::StoreReEncryptReport {
 failed: 1,
 ..super::StoreReEncryptReport::default()
 };
 for version in retired_key_versions(key_path) {
 *report.stale_versions.entry(version).or_insert(0) += 1;
 }
 report
}

/// Every non-current key version of the cached key file at `key_path`
/// (empty when the file is not loaded). Descendant-module access to the
/// secrets cache; never exposes key material — only version numbers.
fn retired_key_versions(key_path: &std::path::Path) -> Vec<u32> {
 super::cached_master_key_file(key_path)
 .map(|key_file| {
 key_file
 .versions
 .keys()
 .copied()
 .filter(|version| *version != key_file.current_version)
 .collect()
 })
 .unwrap_or_default()
}

/// Offline rotation entry point for the `rotate-key` CLI subcommand
/// (master-key-kms-rotation, design Component 5, Req 2.5).
///
/// Runs the SAME pipeline as [`rotate_master_key`] — per-path rotation
/// lock (a concurrent rotation is refused with
/// [`SecretError::RotationInProgress`]), append the new version FIRST
/// (crash-safe ordering, Req 2.2), re-encrypt the config values and
/// every out-of-config store, then prune retired versions past
/// `secrets.master_key.retention_days` — but without a live
/// [`AppState`]: there is no runtime to apply the config to, so the
/// re-encrypted configuration is written to `config_path` directly
/// with ONE [`crate::config::save_config`] (no config-history capture:
/// the gateway is not running and owns that store). The caller is
/// responsible for refusing to run while a gateway process is live.
///
/// Never logs key material or ciphertext (Req 8.3).
pub async fn rotate_master_key_offline(
 config_path: &std::path::Path,
 config: &crate::config::Config,
) -> Result<RotationReport, SecretError> {
 // KMS mode: arm the process-wide backend factory from the loaded
 // config BEFORE any master-key load — the key file is wrapped at rest
 // and the very first load needs the factory to unwrap it, otherwise
 // offline rotation of a KMS-wrapped file fails KmsWrappedButDisabled.
 if config.secrets.master_key.kms.enabled {
 super::configure_from_config(&config.secrets.master_key.kms);
 }

super::load_or_create_master_key()?;
let key_path: PathBuf = super::master_key_path()?;
let rotation_lock = super::rotation_lock(&key_path).ok_or(SecretError::DecryptFailed)?;
let _serialization_guard = rotation_lock.try_lock_owned().map_err(|_| {
tracing::warn!(
event = "master_key_rotation_conflict",
"Master-key rotation refused: another rotation is already in progress"
);
SecretError::RotationInProgress
})?;
// Real rotation start time for the admin 409 payload (remediation R2b,
// finding 4). Cleared on every path out of this function by the guard.
super::set_rotation_started_at(&key_path, Some(super::unix_now()));
let _clear_rotation_started_at = super::RotationTimestampGuard(&key_path);

let retention_days = config.secrets.master_key.retention_days;

 // CRASH-SAFE ORDER (1/2): append the new version first; the old
 // version stays in the file as a retained decrypt fallback.
 let (new_version, _new_key) = super::append_new_version()?;
 let current_version = super::current_key_version()?;

 if let Some(unrouted) = PURPOSES.iter().find(|purpose| re_encrypt_route(purpose).is_none()) {
 return Err(SecretError::ConfigPersist(format!(
 "no master-key re-encrypt route for purpose {unrouted:?}"
 )));
 }

 // (2/2) Re-encrypt. Config values first, then ONE direct save of
 // the re-encrypted configuration file. The offline CLI has no live
 // server, so the config write lock is uncontended — it is still taken
 // for uniformity with the online path (and any future in-process caller).
 let mut re_encrypted_config = config.clone();
 let (config_re_encrypted, config_failed) =
 re_encrypt_config_values(&mut re_encrypted_config, current_version);
 if config_re_encrypted > 0 {
 // One-shot CLI process: the save runs inline — there is no
 // request path to keep responsive, and keeping every step on
 // the calling thread means the master key resolves through ONE
 // storage directory for the whole pipeline.
 let save_result = {
 let _write_guard = crate::admin::CONFIG_WRITE_LOCK.lock().await;
 crate::config::save_config(config_path, &re_encrypted_config)
 };
 if let Err(error) = save_result {
 tracing::error!(
 event = "master_key_rotation_failed",
 version_created = new_version,
 error = %error,
 "Master-key rotation aborted: could not persist the re-encrypted configuration"
 );
 return Err(SecretError::ConfigPersist(error));
 }
 }

 // Out-of-config stores, opened offline at the same paths the
 // gateway uses (`GatewayServer::new` placement rules). Inline for
 // the same single-thread reason as the save above. A store that
 // could not be opened falls back to an in-memory placeholder — the
 // REAL store was never scanned, so its substitute contributes the
 // conservative all-retired-versions stale report.
 let (virtual_key_store, virtual_keys_scanned) = open_offline_virtual_key_store(config);
 let (config_history, history_scanned) = open_offline_config_history_store(config);
 let (admin_auth_store, admin_auth_scanned) = open_offline_admin_auth_store(config);
 let store_reports = re_encrypt_stores(
 &key_path,
 virtual_key_store,
 config_history,
 admin_auth_store,
 );
 let store_reports = substitute_unscanned_store_reports(
 store_reports,
 &key_path,
 [
 ("virtual_keys", virtual_keys_scanned),
 ("config_snapshots", history_scanned),
 ("admin_totp", admin_auth_scanned),
 ],
 );

 let mut secrets_re_encrypted = config_re_encrypted;
 let mut secrets_failed = config_failed;
 let mut stale_versions: BTreeMap<u32, u64> = BTreeMap::new();
 for (store, report) in &store_reports {
 secrets_re_encrypted += report.re_encrypted;
 secrets_failed += report.failed;
 merge_stale_versions(&mut stale_versions, &report.stale_versions);
 if report.re_encrypted > 0 || report.failed > 0 {
 tracing::info!(
 event = "master_key_store_re_encrypted",
 store,
 re_encrypted = report.re_encrypted,
 failed = report.failed,
 "Master-key rotation: store re-encrypted"
 );
 }
 }

 finish_rotation(
 &re_encrypted_config,
 &stale_versions,
 current_version,
 retention_days,
 new_version,
 secrets_re_encrypted,
 secrets_failed,
 )
}

/// Open the virtual-key store offline at
/// `virtual_keys.database_path` — the same path
/// [`crate::gateway::GatewayServer::new`] opens. A store-open failure
/// yields an in-memory store so a broken/unwritable keys database
/// never aborts the rotation; the second tuple item is `false` then,
/// so the caller substitutes the conservative all-retired-versions
/// stale report for the unscanned store (Req 2.4). A fresh on-disk
/// store is only created when the configured path already exists, so
/// a rotation never sprouts an empty `keys.db` beside the config.
fn open_offline_virtual_key_store(
 config: &crate::config::Config,
) -> (Arc<crate::virtual_keys::KeyStore>, bool) {
 let db_path = std::path::Path::new(&config.virtual_keys.database_path);
 if db_path.exists() {
 match crate::virtual_keys::KeyStore::new(db_path) {
 Ok(store) => return (Arc::new(store), true),
 Err(error) => tracing::warn!(
 path = %db_path.display(),
 error = %error,
 "Master-key rotation: virtual-key store open failed; blobs keep their retained versions"
 ),
 }
 } else {
 tracing::info!(
 path = %db_path.display(),
 "Master-key rotation: no virtual-key store at the configured path; nothing to re-encrypt"
 );
 }
 (open_offline_virtual_key_store_in_memory(), false)
}

/// In-memory placeholder for an unavailable virtual-key store: its
/// re-encrypt pass is a no-op over zero rows.
fn open_offline_virtual_key_store_in_memory() -> Arc<crate::virtual_keys::KeyStore> {
    Arc::new(
        crate::virtual_keys::KeyStore::new(std::path::Path::new(":memory:"))
            .expect("in-memory virtual-key store"),
    )
}

/// Open the config-history store offline at the sibling path of the
/// logs database (the gateway's `config_history_db_path` placement
/// rule). Only an EXISTING database is opened: a rotation must not
/// create an empty `config_history.db`. An open failure degrades to an
/// in-memory store (the gateway's own degradation policy); the second
/// tuple item is `false` then, so the caller substitutes the
/// conservative stale report for the unscanned store.
fn open_offline_config_history_store(
 config: &crate::config::Config,
) -> (Arc<crate::config_history::HistoryStore>, bool) {
 let logging_path = std::path::Path::new(&config.logging.database_path);
    let history_path = logging_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("config_history.db");
 if !history_path.exists() {
 tracing::info!(
 path = %history_path.display(),
 "Master-key rotation: no config-history store at the expected path; nothing to re-encrypt"
 );
 return (Arc::new(crate::config_history::HistoryStore::new_in_memory()), true);
 }
 let store = crate::config_history::HistoryStore::open_or_in_memory(&history_path);
 // `open_or_in_memory` degrades silently; the Arc pointer identity
 // cannot tell a real open from the fallback, so probe the database
 // with one row read to know whether the real store was scanned.
 let scanned = store.list(0, 1).is_ok();
 (store, scanned)
}

/// Open the admin-auth store offline at `admin.auth.store_path`
/// (default `./admin-auth.db`). Only an EXISTING database is opened —
/// the gateway likewise never creates one for SSO-off deployments
/// without local users. An open failure yields an in-memory store;
/// the second tuple item is `false` then, so the caller substitutes
/// the conservative stale report for the unscanned store.
fn open_offline_admin_auth_store(
 config: &crate::config::Config,
) -> (crate::admin_auth::store::AdminAuthStore, bool) {
 let store_path = config
 .admin
 .auth
 .store_path
 .clone()
 .unwrap_or_else(|| "./admin-auth.db".to_string());
 let store_path = std::path::Path::new(&store_path);
 if !store_path.exists() {
 tracing::info!(
 path = %store_path.display(),
 "Master-key rotation: no admin-auth store at the configured path; nothing to re-encrypt"
 );
 } else {
 match crate::admin_auth::store::AdminAuthStore::open(store_path) {
 Ok(store) => return (store, true),
 Err(error) => tracing::warn!(
 path = %store_path.display(),
 error = %error,
 "Master-key rotation: admin-auth store open failed; blobs keep their retained versions"
 ),
 }
 }
 (
 crate::admin_auth::store::AdminAuthStore::open(":memory:")
 .expect("in-memory admin-auth store"),
 false,
 )
}

/// Replace the re-encrypt reports of stores that were NOT really scanned
/// (open failure → in-memory fallback) with the conservative
/// all-retired-versions stale report: the real store's blobs were never
/// visited, so the prune must keep every version they might sit on and
/// the run must surface as `partial`.
fn substitute_unscanned_store_reports(
 mut reports: Vec<(&'static str, super::StoreReEncryptReport)>,
 key_path: &std::path::Path,
 scanned: [(&'static str, bool); 3],
) -> Vec<(&'static str, super::StoreReEncryptReport)> {
 for (store, report) in reports.iter_mut() {
 let was_scanned = scanned
 .iter()
 .find(|(name, _)| name == store)
 .map(|(_, scanned)| *scanned)
 .unwrap_or(true);
 if !was_scanned {
 *report = conservative_stale_report(key_path);
 }
 }
 reports
}

/// Gather every master-key version still referenced by the out-of-config
/// secret stores, for the config layer's CONSERVATIVE startup prune
/// (R1b finding 2): versions whose only references are OAuth/Copilot
/// blobs, virtual-key rows, config-history snapshots or TOTP seeds would
/// count 0 in a config-only enumeration and be destroyed at startup.
///
/// Returns `None` when ANY store scan fails or the store cannot be
/// opened — the caller must then skip the whole prune. A store file
/// that simply does not exist is not a failure: there is nothing it
/// could reference. Never logs ciphertext or key material.
pub(crate) fn collect_store_version_references(
 config: &crate::config::Config,
) -> Option<BTreeMap<u32, u64>> {
 let mut counts: BTreeMap<u32, u64> = BTreeMap::new();
 let record = |purpose: &'static str, ciphertext: &str, counts: &mut BTreeMap<u32, u64>| {
 if let Some(version) = super::decrypting_version_for(purpose, ciphertext) {
 *counts.entry(version).or_insert(0) += 1;
 }
 };

 // OAuth / Copilot token files at the same `storage_dir`-relative paths
 // the gateway uses. Only an EXISTING file is read; a read/parse failure
 // makes the whole gather fail-closed.
 let storage_dir = super::storage_dir_path().ok()?;
 let oauth_path = crate::oauth::store::OAuthTokenStore::default_path(&storage_dir);
 if oauth_path.exists() {
 let ciphertext = std::fs::read_to_string(&oauth_path).ok()?;
 record("provider_secret", &ciphertext, &mut counts);
 }
 let copilot_path =
 crate::oauth::github_copilot::store::CopilotTokenStore::default_path(&storage_dir);
 if copilot_path.exists() {
 let ciphertext = std::fs::read_to_string(&copilot_path).ok()?;
 record("provider_secret", &ciphertext, &mut counts);
 }

 // Virtual-key store at `virtual_keys.database_path` (the gateway's
 // placement rule). Missing DB → nothing to reference.
 let db_path = std::path::Path::new(&config.virtual_keys.database_path);
 if db_path.exists() {
 let store = crate::virtual_keys::KeyStore::new(db_path).ok()?;
 let keys = store.list_keys(u32::MAX, 0).ok()?.0;
 for key in keys {
 record("provider_secret", &key.encrypted_key, &mut counts);
 }
 }

 // Config-history store at the logs database's sibling path (the
 // gateway's `config_history_db_path` placement rule).
 let history_path = std::path::Path::new(&config.logging.database_path)
 .parent()
 .filter(|parent| !parent.as_os_str().is_empty())
 .unwrap_or_else(|| std::path::Path::new("."))
 .join("config_history.db");
 if history_path.exists() {
 let history = crate::config_history::HistoryStore::new(&history_path).ok()?;
 let snapshots = history.list(0, i64::MAX).ok()?.0;
 for snapshot in snapshots {
 if snapshot.redacted_at_rest {
 continue;
 }
 if let Some(ciphertext) = history.fetch_payload_ciphertext(snapshot.id).ok()? {
 record("provider_secret", &ciphertext, &mut counts);
 }
 }
 }

 // Admin-auth store at `admin.auth.store_path` (default
 // `./admin-auth.db`): sealed TOTP seeds only.
 let admin_store_path = config
 .admin
 .auth
 .store_path
 .clone()
 .unwrap_or_else(|| "./admin-auth.db".to_string());
 let admin_path = std::path::Path::new(&admin_store_path);
 if admin_path.exists() {
 let store = crate::admin_auth::store::AdminAuthStore::open(admin_path).ok()?;
 let users = store.list_users().ok()?;
 for user in users {
 if let Some(ciphertext) = user.totp_enc.as_deref() {
 record(crate::admin_auth::totp::TOTP_PURPOSE, ciphertext, &mut counts);
 }
 }
 }

 Some(counts)
}

/// Shared tail of BOTH rotation paths (online and offline): merge the
/// config enumeration with the per-store stale counts, warn about
/// retired versions that are past the retention cutoff yet still
/// protect stored ciphertext, prune while HOLDING the per-path rotation
/// lock (the caller serialized the whole rotation), emit one
/// `master_key_version_pruned` event per pruned version, and build the
/// [`RotationReport`]. Behavior is identical for both paths.
fn finish_rotation(
 config: &crate::config::Config,
 stale_versions: &BTreeMap<u32, u64>,
 current_version: u32,
 retention_days: u32,
 new_version: u32,
 secrets_re_encrypted: u64,
 secrets_failed: u64,
) -> Result<RotationReport, SecretError> {
 // Prune with REAL counts: the (just re-encrypted) config enumeration
 // plus every version a failed or unscanned store blob still
 // references. Versions with a nonzero count are skipped by the prune.
 let mut counts = crate::config::validation::compute_version_counts(config);
 merge_stale_versions(&mut counts, stale_versions);
 // The stale-ciphertext skip warning is only actionable for versions
 // past the retention cutoff: younger retired versions would never be
 // pruned this run anyway, so warning about them is noise.
 let cutoff = unix_now().saturating_sub(u64::from(retention_days) * 86_400);
 for (version, count) in &counts {
 if *version != current_version && *count > 0 && version_past_cutoff(*version, cutoff) {
 tracing::warn!(
 event = "master_key_prune_skipped_stale_ciphertext",
 version = *version,
 count = *count,
 "Master-key rotation: expired retired version still protects stored ciphertext; prune will skip it"
 );
 }
 }
 let pruned_versions =
 super::prune_expired_versions_holding_lock(retention_days, &counts)?;
 for version in &pruned_versions {
 tracing::info!(
 event = "master_key_version_pruned",
 version = *version,
 "Master-key rotation: expired retired key version pruned"
 );
 }

 let report = RotationReport {
 version_created: new_version,
 secrets_re_encrypted,
 secrets_failed,
 pruned_versions,
 };
 tracing::info!(
 event = "master_key_rotated",
 outcome = report.outcome(),
 version_created = report.version_created,
 secrets_re_encrypted = report.secrets_re_encrypted,
 secrets_failed = report.secrets_failed,
 pruned_versions = ?report.pruned_versions,
 "Master-key rotation completed"
 );
 Ok(report)
}

/// True when the key file's `retired_at` for `version` is at or before
/// `cutoff` (i.e. the retention window has elapsed for it). Versions
/// without a `retired_at` entry (the current one) never count.
fn version_past_cutoff(version: u32, cutoff: u64) -> bool {
 retired_at_secs(version).is_some_and(|retired| retired <= cutoff)
}

/// `retired_at` unix seconds for `version` from the cached key file at
/// the resolved master-key path. Descendant-module cache access;
/// version metadata only, never key material.
fn retired_at_secs(version: u32) -> Option<u64> {
 let key_path = super::master_key_path().ok()?;
 super::cached_master_key_file(&key_path)?
 .retired_at
 .get(&version)
 .copied()
 .flatten()
}

fn unix_now() -> u64 {
 std::time::SystemTime::now()
 .duration_since(std::time::UNIX_EPOCH)
 .map(|elapsed| elapsed.as_secs())
 .unwrap_or(0)
}

/// Refusal decision for the offline `rotate-key` CLI when a gateway
/// process holds the single-instance mutex (Req 2.5): the CLI must not
/// rewrite config.yaml or the secret stores under a live server.
/// Pure so the refusal path is unit-testable without holding the real
/// named mutex.
pub fn offline_rotation_refusal(is_gateway_running: bool) -> Option<&'static str> {
    if is_gateway_running {
        Some(
            "a gateway is running; stop it or use the admin endpoint \
             (POST /admin/secrets/rotate-key)",
        )
    } else {
        None
    }
}

/// Serialize a [`RotationReport`] as pretty JSON for the `rotate-key`
/// CLI's stdout. Only version numbers and counts are emitted — never
/// key material or ciphertext (Req 8.3).
pub fn rotation_report_json(report: &RotationReport) -> Result<String, SecretError> {
    serde_json::to_string_pretty(report)
        .map_err(|error| SecretError::ConfigPersist(format!("failed to encode rotation report: {error}")))
}

/// Rotate the master key: create a new key version, re-encrypt every
/// stored secret under it, and prune expired retired versions.
///
/// # Crash-safety ordering (Req 2.2)
///
/// The new key version is appended — and the file atomically
/// republished with the old version RETAINED — BEFORE any ciphertext is
/// rewritten. A crash at any later point therefore leaves every blob
/// decryptable by either the new or a retained old version; the next
/// rotation (or startup prune) resumes idempotently because every
/// re-encrypt route skips blobs already on the current version. Only
/// the new version is ever used for new encryption.
///
/// # Serialization
///
/// Rotations serialize per key path through the rotation lock with
/// `try_lock_owned`: a concurrent rotation is refused immediately with
/// [`SecretError::RotationInProgress`] (mapped to HTTP 409 by the admin
/// handler) and bumps `master_key_rotation_conflicts_total`.
///
/// # Failure tolerance (Req 2.4)
///
/// Individual decrypt failures (pre-existing undecryptable blobs) are
/// COUNTED in [`RotationReport::secrets_failed`] and never abort; the
/// versions they still reference are kept alive for pruning. Only
/// infrastructure errors — failing to append the key version or to
/// persist the re-encrypted config — abort with a [`SecretError`].
///
/// Never logs key material or ciphertext (Req 8.3).
pub async fn rotate_master_key(state: &AppState) -> Result<RotationReport, SecretError> {
// Load (or create) the key first so the per-path rotation lock
// exists, then claim it without waiting.
super::load_or_create_master_key()?;
let key_path: PathBuf = super::master_key_path()?;
let rotation_lock = super::rotation_lock(&key_path).ok_or(SecretError::DecryptFailed)?;
let _serialization_guard = rotation_lock.try_lock_owned().map_err(|_| {
state.metrics.record_master_key_rotation_conflict();
tracing::warn!(
event = "master_key_rotation_conflict",
"Master-key rotation refused: another rotation is already in progress"
);
SecretError::RotationInProgress
})?;
// Real rotation start time for the admin 409 payload (remediation R2b,
// finding 4). Cleared on every path out of this function by the guard.
super::set_rotation_started_at(&key_path, Some(unix_now()));
let _clear_rotation_started_at = super::RotationTimestampGuard(&key_path);

let (kms_enabled, retention_days) = {
let config = state.config.read().await;
(
config.secrets.master_key.kms.enabled,
config.secrets.master_key.retention_days,
)
};
if kms_enabled {
// KMS mode: make sure the process-wide backend factory matches the
// live configuration before the append re-wraps the key file.
let kms_config = state.config.read().await.secrets.master_key.kms.clone();
super::configure_from_config(&kms_config);
}

// CRASH-SAFE ORDER (1/2): append the new version first. The old
// version stays in the file as a retained decrypt fallback until the
// retention prune below; `append_new_version` generates the new
// material locally (OS RNG) and the encoder wraps it via the configured
// KMS backend in KMS mode (Req 4.4).
let (new_version, _new_key) = super::append_new_version()?;
let current_version = super::current_key_version()?;

// Registry completeness is a runtime invariant, not just a test: every
// PURPOSES entry must resolve to a route before anything is rewritten.
if let Some(unrouted) = PURPOSES.iter().find(|purpose| re_encrypt_route(purpose).is_none()) {
return Err(SecretError::ConfigPersist(format!(
"no master-key re-encrypt route for purpose {unrouted:?}"
)));
}

 // (2/2) Re-encrypt. Config values first, then ONE batched save-apply.
 // The read-modify-save-apply runs under the admin CONFIG_WRITE_LOCK:
 // it is acquired BEFORE the live config is cloned and held through the
 // save, so a concurrent PUT /admin/config (which serializes on the
 // same lock) can never interleave between the clone and the write.
 let _config_write_guard = crate::admin::CONFIG_WRITE_LOCK.lock().await;
 let mut config = state.config.read().await.clone();
 let (config_re_encrypted, config_failed) =
 re_encrypt_config_values(&mut config, current_version);
 if config_re_encrypted > 0 {
 if let Err(error) = save_and_apply_config(state, &config).await {
 tracing::error!(
 event = "master_key_rotation_failed",
 version_created = new_version,
 error = %error,
 "Master-key rotation aborted: could not persist the re-encrypted configuration"
 );
 return Err(error);
 }
 }
 drop(_config_write_guard);

 // Out-of-config stores. Sync file/SQLite work runs on the blocking
 // pool; the runtime reset above already happened exactly once.
 let virtual_key_store = state.virtual_key_manager.store_for_priority().clone();
 let config_history = state.config_history.clone();
 let admin_auth_store = state.admin_auth.store().clone();
 let store_key_path = key_path.clone();
 let unscanned_key_path = store_key_path.clone();
 let store_reports = tokio::task::spawn_blocking(move || {
 re_encrypt_stores(
 &store_key_path,
 virtual_key_store,
 config_history,
 admin_auth_store,
 )
 })
 .await
 .unwrap_or_else(|error| {
 tracing::warn!(
 error = %error,
 "Master-key rotation: store re-encrypt task failed; keeping every retired version alive for the unscanned stores"
 );
 // The blocking task never ran (or panicked): NO store was scanned.
 // Synthesize the conservative report so the prune keeps every
 // retired version alive instead of removing versions the unscanned
 // blobs may still sit on.
 vec![(
 "stores_unscanned",
 conservative_stale_report(&unscanned_key_path),
 )]
 });

 let mut secrets_re_encrypted = config_re_encrypted;
 let mut secrets_failed = config_failed;
 let mut stale_versions: BTreeMap<u32, u64> = BTreeMap::new();
 for (store, report) in &store_reports {
 secrets_re_encrypted += report.re_encrypted;
 secrets_failed += report.failed;
 merge_stale_versions(&mut stale_versions, &report.stale_versions);
 if report.re_encrypted > 0 || report.failed > 0 {
 tracing::info!(
 event = "master_key_store_re_encrypted",
 store,
 re_encrypted = report.re_encrypted,
 failed = report.failed,
 "Master-key rotation: store re-encrypted"
 );
 }
 }

 let report = finish_rotation(
 &config,
 &stale_versions,
 current_version,
 retention_days,
 new_version,
 secrets_re_encrypted,
 secrets_failed,
 )?;
 state.metrics.record_master_key_rotation(report.outcome());
 Ok(report)
}

#[cfg(test)]
mod tests {
use super::*;
use crate::secrets::test_support;

/// Every entry of the closed PURPOSES registry maps to a re-encrypt
/// route (Req 2.6): a purpose without a route would silently keep its
/// blobs on retired key versions.
#[test]
fn purposes_have_re_encrypt_routes() {
assert_eq!(PURPOSES.len(), 9);
for purpose in PURPOSES {
let route = re_encrypt_route(purpose).unwrap_or_else(|| {
panic!("PURPOSES entry {purpose:?} has no master-key re-encrypt route")
});
assert!(!route.is_empty());
}
assert!(re_encrypt_route("not-a-purpose").is_none());
}

/// Report outcome math: partial iff any secret failed.
#[test]
fn report_outcome_is_partial_only_when_secrets_failed() {
let success = RotationReport {
version_created: 2,
secrets_re_encrypted: 5,
secrets_failed: 0,
pruned_versions: Vec::new(),
};
assert_eq!(success.outcome(), "success");

let partial = RotationReport {
version_created: 2,
secrets_re_encrypted: 5,
secrets_failed: 1,
pruned_versions: Vec::new(),
};
assert_eq!(partial.outcome(), "partial");
}

/// Stale-version maps from multiple stores merge additively into the
/// prune counts.
#[test]
fn stale_versions_merge_additively() {
let mut base: BTreeMap<u32, u64> = BTreeMap::from([(1, 2), (2, 1)]);
let stale = BTreeMap::from([(1, 3), (3, 1)]);
merge_stale_versions(&mut base, &stale);
assert_eq!(base.get(&1), Some(&5));
assert_eq!(base.get(&2), Some(&1));
assert_eq!(base.get(&3), Some(&1));
}

/// A blob already on the current version is skipped (idempotent
/// re-runs), a blob on a retired version is rewritten, and garbage is
/// counted as failed — none of them abort.
#[test]
fn re_encrypt_blob_outcomes() {
let _scoped = test_support::scoped_data_dir();
super::super::load_or_create_master_key().unwrap();
let blob = super::super::encrypt_for_purpose("web_search_key", "tavily-key").unwrap();

let current = super::super::current_key_version().unwrap();
assert_eq!(
re_encrypt_blob("web_search_key", &blob, current),
BlobOutcome::AlreadyCurrent
);

super::super::append_new_version().unwrap();
let current = super::super::current_key_version().unwrap();
let BlobOutcome::ReEncrypted(new_blob) = re_encrypt_blob("web_search_key", &blob, current)
else {
panic!("blob on a retired version must be re-encrypted");
};
assert_eq!(
super::super::decrypt_for_purpose("web_search_key", &new_blob).unwrap(),
"tavily-key"
);
assert_eq!(
super::super::decrypting_version_for("web_search_key", &new_blob),
Some(current)
);

 assert_eq!(
 re_encrypt_blob("web_search_key", "enc-v2:web_search_key:AAAA:BBBB", current),
 BlobOutcome::Failed
 );
 }

/// Req 2.5: the offline CLI refuses while a gateway is running, with
/// the actionable message naming the admin endpoint, and clears the
/// refusal when no gateway holds the mutex.
#[test]
fn offline_rotation_refusal_names_the_admin_endpoint() {
 assert_eq!(
 offline_rotation_refusal(true),
 Some(
 "a gateway is running; stop it or use the admin endpoint \
 (POST /admin/secrets/rotate-key)"
 )
 );
 assert_eq!(offline_rotation_refusal(false), None);
}

/// Req 5.3: the CLI's stdout report is pretty JSON of the typed
/// report — counts and version numbers only.
#[test]
fn rotation_report_json_serializes_counts_and_versions() {
 let report = RotationReport {
 version_created: 3,
 secrets_re_encrypted: 7,
 secrets_failed: 1,
 pruned_versions: vec![1],
 };
 let json = rotation_report_json(&report).unwrap();
 let value: serde_json::Value = serde_json::from_str(&json).unwrap();
 assert_eq!(value["version_created"], 3);
 assert_eq!(value["secrets_re_encrypted"], 7);
 assert_eq!(value["secrets_failed"], 1);
 assert_eq!(value["pruned_versions"], serde_json::json!([1]));
 assert!(json.contains('\n'), "report must be pretty-printed");
 // The outcome is derived, not a serialized field.
 assert!(value.get("outcome").is_none());
}

/// The offline pipeline end-to-end (Req 2.2, 2.5): rotates a config
/// holding an encrypted provider key plus EVERY encrypted store — the
/// virtual-key store, the OAuth and Copilot token files, config-history
/// snapshots and the admin TOTP seed (remediation R3, finding 6: each
/// store must be seeded, or its re-encrypt branch silently falls through
/// to an empty no-op) — persists the re-encrypted config ONCE to the given
/// path, re-encrypts every store blob (each ciphertext CHANGES and still
/// decrypts), and a second rotation moves every blob again without
/// failures.
#[tokio::test(flavor = "current_thread")]
async fn offline_rotation_re_encrypts_config_and_stores() {
    let _scoped = test_support::scoped_data_dir();
    super::super::load_or_create_master_key().unwrap();
    let directory = tempfile::tempdir().unwrap();

    // Base config from the shipped example (validates the round trip);
    // replace the provider list with one provider holding an encrypted key.
    let mut config: crate::config::Config =
        serde_yaml::from_str(include_str!("../../config.example.yaml")).unwrap();
    config.providers = vec![crate::config::Provider {
        name: "openai".to_string(),
        provider_type: "openai".to_string(),
        api_key_encrypted: Some(super::super::encrypt_provider_secret("sk-test").unwrap()),
        ..serde_yaml::from_str::<crate::config::Config>(include_str!("../../config.example.yaml"))
            .unwrap()
            .providers
            .remove(0)
    }];
    config.logging.database_path = directory
        .path()
        .join("logs.db")
        .to_string_lossy()
        .into_owned();
    config.virtual_keys.database_path = directory
        .path()
        .join("keys.db")
        .to_string_lossy()
        .into_owned();
    config.admin.auth.store_path = Some(
        directory
            .path()
            .join("admin-auth.db")
            .to_string_lossy()
            .into_owned(),
    );
    let config_path = directory.path().join("config.yaml");
    crate::config::save_config(&config_path, &config).unwrap();

    // Virtual-key store with one encrypted key value.
    let store = crate::virtual_keys::KeyStore::new(std::path::Path::new(
        &config.virtual_keys.database_path,
    ))
    .unwrap();
    store
    .create_key(&crate::virtual_keys::store::StoredVirtualKey {
        id: "0b8f1e2e-6c9d-4a2a-9f5e-1c2d3e4f5a6b".to_string(),
        key_hash: "hash-rotation-test".to_string(),
        key_prefix: "vk_rotatest".to_string(),
        encrypted_key: super::super::encrypt_provider_secret("vk_rotation_secret").unwrap(),
        name: Some("rotation test".to_string()),
        status: crate::virtual_keys::models::KeyStatus::Active,
        budget_limit_usd: None,
        token_budget: None,
        budget_window: None,
        current_spend_usd: 0.0,
        current_tokens_used: 0,
        window_start: None,
        requests_per_minute: None,
        tokens_per_minute: None,
        max_output_tokens: None,
        model_access_list: None,
        loop_detection: None,
        expires_at: None,
        created_at: chrono::Utc::now(),
        last_used_at: None,
        request_count: 0,
        priority: 0,
        budget_carryover: false,
        carryover_credit: 0.0,
    })
    .expect("seed virtual key");

    // OAuth token file at the default path under the scoped secrets dir.
    let storage_dir = super::super::master_key_path()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let oauth = crate::oauth::store::OAuthTokenStore::new(
        crate::oauth::store::OAuthTokenStore::default_path(&storage_dir),
    );
    oauth
        .save(&crate::oauth::store::StoredTokens {
            access_token: "access-rotation".to_string(),
            refresh_token: "refresh-rotation".to_string(),
            expires_at: 1_800_000_000,
            scopes: "scope".to_string(),
        })
        .unwrap();

    // Copilot token file at the default path under the scoped secrets dir.
    let copilot = crate::oauth::github_copilot::store::CopilotTokenStore::new(
        crate::oauth::github_copilot::store::CopilotTokenStore::default_path(&storage_dir),
    );
    copilot
        .save(&crate::oauth::github_copilot::store::CopilotStoredCredentials {
            github_access_token: "gho_rotation_seed".to_string(),
            copilot_token: None,
            copilot_expires_at: None,
            api_base: "https://api.githubcopilot.com".to_string(),
            machine_id: "6f9619ff-8b86-d011-b42d-00cf4fc964ff".to_string(),
            sku: None,
            scopes: "read:user copilot".to_string(),
            updated_at: 1762262400,
        })
        .unwrap();

    // Config-history store with one encrypted snapshot at the gateway's
    // placement path (sibling of the logs database), so the offline
    // pipeline opens the REAL store instead of the in-memory fallback.
    let history_path = directory.path().join("config_history.db");
    let history = crate::config_history::HistoryStore::new(&history_path).unwrap();
    history
        .capture(
            b"secrets: {}",
            crate::config_history::SnapshotSource::ApiSave,
            Vec::new(),
            None,
            10,
            "config.yaml",
        )
        .expect("seed snapshot");

    // Admin-auth store with one enrolled TOTP seed at the configured path.
    let admin_path = directory.path().join("admin-auth.db");
    let admin_store = crate::admin_auth::store::AdminAuthStore::open(&admin_path).unwrap();
    admin_store
        .create_user(&crate::admin_auth::store::StoredUser {
            id: "user-rotation".to_string(),
            username: "rotation-user".to_string(),
            display_name: None,
            role: crate::admin_auth::store::Role::Admin,
            password_hash: None,
            totp_enc: Some(
                super::super::encrypt_for_purpose(
                    crate::admin_auth::totp::TOTP_PURPOSE,
                    "totp-rotation-seed",
                )
                .unwrap(),
            ),
            totp_enabled: true,
            last_totp_step: None,
            created_at: None,
            last_login_at: None,
        })
        .expect("seed admin user");

    // Ciphertexts BEFORE rotation, per store.
    let vk_before = store
        .get_key_by_hash("hash-rotation-test")
        .unwrap()
        .expect("seeded virtual key")
        .encrypted_key;
    let oauth_before =
        std::fs::read_to_string(oauth.file_path()).expect("oauth blob readable");
    let copilot_before =
        std::fs::read_to_string(copilot.file_path()).expect("copilot blob readable");
    let snapshot_id = history.list(0, 1).unwrap().0[0].id;
    let snapshot_before = history
        .fetch_payload_ciphertext(snapshot_id)
        .unwrap()
        .expect("snapshot ciphertext");
    let totp_before = admin_store
        .get_user_by_username("rotation-user")
        .unwrap()
        .expect("seeded admin user")
        .totp_enc
        .expect("seeded totp envelope");

    let prior_version = super::super::current_key_version().unwrap();
    let report = rotate_master_key_offline(&config_path, &config).await.unwrap();
    assert_eq!(report.version_created, prior_version + 1);
    assert!(report.secrets_failed == 0, "no blob may fail: {report:?}");
    // provider key + vk + oauth + copilot + snapshot + totp seed
    assert_eq!(report.secrets_re_encrypted, 6, "{report:?}");

    // The on-disk config now carries the re-encrypted provider key.
    let saved: crate::config::Config = serde_yaml::from_str(
        &std::fs::read_to_string(&config_path).unwrap(),
    )
    .unwrap();
    let ciphertext = saved.providers[0].api_key_encrypted.clone().unwrap();
    assert_eq!(
        super::super::decrypting_version_for("provider_secret", &ciphertext),
        Some(report.version_created)
    );
    assert_eq!(
        super::super::decrypt_provider_secret(&ciphertext).unwrap(),
        "sk-test"
    );

    // Every store blob CHANGED (re-encrypted, not skipped) and still
    // decrypts to the seeded plaintext under the new current version.
    let current = report.version_created;
    let vk_after = store
        .get_key_by_hash("hash-rotation-test")
        .unwrap()
        .expect("virtual key survives rotation")
        .encrypted_key;
    assert_ne!(vk_after, vk_before, "virtual-key blob was re-encrypted");
    assert_eq!(
        super::super::decrypting_version_for("provider_secret", &vk_after),
        Some(current)
    );
    assert_eq!(
        super::super::decrypt_provider_secret(&vk_after).unwrap(),
        "vk_rotation_secret"
    );

    let oauth_after = std::fs::read_to_string(oauth.file_path()).unwrap();
    assert_ne!(oauth_after, oauth_before, "oauth blob was re-encrypted");
    assert_eq!(
        super::super::decrypting_version_for("provider_secret", &oauth_after),
        Some(current)
    );
    let tokens = oauth.load().unwrap().expect("oauth tokens still load");
    assert_eq!(tokens.access_token, "access-rotation");

    let copilot_after = std::fs::read_to_string(copilot.file_path()).unwrap();
    assert_ne!(copilot_after, copilot_before, "copilot blob was re-encrypted");
    assert_eq!(
        super::super::decrypting_version_for("provider_secret", &copilot_after),
        Some(current)
    );
    let credentials = copilot.load().unwrap().expect("copilot tokens still load");
    assert_eq!(credentials.github_access_token, "gho_rotation_seed");

    let snapshot_after = history
        .fetch_payload_ciphertext(snapshot_id)
        .unwrap()
        .expect("snapshot ciphertext after rotation");
    assert_ne!(snapshot_after, snapshot_before, "snapshot was re-encrypted");
    assert_eq!(
        super::super::decrypting_version_for("provider_secret", &snapshot_after),
        Some(current)
    );
    assert_eq!(
        history.fetch_decrypted(snapshot_id).unwrap().unwrap(),
        b"secrets: {}"
    );

    let totp_after = admin_store
        .get_user_by_username("rotation-user")
        .unwrap()
        .expect("admin user survives rotation")
        .totp_enc
        .expect("totp envelope survives rotation");
    assert_ne!(totp_after, totp_before, "totp seed was re-encrypted");
    assert_eq!(
        super::super::decrypting_version_for(crate::admin_auth::totp::TOTP_PURPOSE, &totp_after),
        Some(current)
    );
    assert_eq!(
        super::super::decrypt_for_purpose(crate::admin_auth::totp::TOTP_PURPOSE, &totp_after)
            .unwrap(),
        "totp-rotation-seed"
    );

    // A second rotation appends ANOTHER version (by design) and moves
    // every blob again; nothing fails and nothing is left behind.
    let rerun = rotate_master_key_offline(&config_path, &saved).await.unwrap();
    assert_eq!(rerun.version_created, report.version_created + 1);
    assert_eq!(rerun.secrets_re_encrypted, 6);
    assert_eq!(rerun.secrets_failed, 0);
}

/// R1b finding 1: the memory Qdrant key and the smart-routing Jev key
/// (both sealed under the `provider_secret` purpose) are re-encrypted
/// onto the new current version by the config pass.
#[test]
fn re_encrypt_config_values_covers_qdrant_and_jev_keys() {
 let _scoped = test_support::scoped_data_dir();
 super::super::load_or_create_master_key().unwrap();

 let mut config: crate::config::Config =
 serde_yaml::from_str(include_str!("../../config.example.yaml")).unwrap();
 let qdrant_blob = super::super::encrypt_provider_secret("qdrant-rotation-key").unwrap();
 let jev_blob = super::super::encrypt_provider_secret("jev-rotation-key").unwrap();
 let memory = config.memory.get_or_insert_with(Default::default);
 memory.qdrant = Some(crate::memory::MemoryQdrantConfig {
 api_key_encrypted: Some(qdrant_blob.clone()),
 ..Default::default()
 });
 config.smart_routing.jev = Some(crate::smart_routing::config::JevConfig {
 api_key_encrypted: Some(jev_blob.clone()),
 ..Default::default()
 });

 super::super::append_new_version().unwrap();
 let current = super::super::current_key_version().unwrap();
 let (re_encrypted, failed) = re_encrypt_config_values(&mut config, current);
 assert_eq!(re_encrypted, 2, "qdrant + jev blobs move to v{current}");
 assert_eq!(failed, 0);

 let qdrant = config.memory.as_ref().unwrap().qdrant.as_ref().unwrap();
 assert_eq!(
 super::super::decrypting_version_for("provider_secret", qdrant.api_key_encrypted.as_deref().unwrap()),
 Some(current)
 );
 assert_eq!(
 super::super::decrypt_provider_secret(qdrant.api_key_encrypted.as_deref().unwrap()).unwrap(),
 "qdrant-rotation-key"
 );
 let jev = config.smart_routing.jev.as_ref().unwrap();
 assert_eq!(
 super::super::decrypting_version_for("provider_secret", jev.api_key_encrypted.as_deref().unwrap()),
 Some(current)
 );
 assert_eq!(
 super::super::decrypt_provider_secret(jev.api_key_encrypted.as_deref().unwrap()).unwrap(),
 "jev-rotation-key"
 );

 // Idempotent: everything is on the current version now.
 let (re_encrypted, failed) = re_encrypt_config_values(&mut config, current);
 assert_eq!((re_encrypted, failed), (0, 0));
}

/// R1b finding 4: a store whose re-encrypt call fails (or whose blocking
/// task never ran) contributes the conservative report — every retired
/// version marked stale so the prune skips ALL of them — and the failed
/// count makes the outcome `partial`.
#[test]
fn conservative_stale_report_marks_every_retired_version() {
 let _scoped = test_support::scoped_data_dir();
 super::super::load_or_create_master_key().unwrap();
 let key_path = super::super::master_key_path().unwrap();

 // No retired versions yet: the report still carries the failed marker.
 let report = conservative_stale_report(&key_path);
 assert_eq!(report.failed, 1);
 assert!(report.stale_versions.is_empty());

 super::super::append_new_version().unwrap();
 let report = conservative_stale_report(&key_path);
 assert_eq!(report.failed, 1);
 assert_eq!(report.stale_versions.get(&1), Some(&1), "v1 is retired: {report:?}");
 let current = super::super::current_key_version().unwrap();
 assert!(
 !report.stale_versions.contains_key(&current),
 "the current version is never marked stale: {report:?}"
 );
}

/// R1b finding 2: the store-reference gather counts every out-of-config
/// ciphertext (virtual keys, config-history snapshots, TOTP seeds) per
/// decrypting key version — the counts the conservative startup prune
/// merges with the config enumeration.
#[test]
fn collect_store_version_references_counts_each_store() {
 let _scoped = test_support::scoped_data_dir();
 super::super::load_or_create_master_key().unwrap();
 let directory = tempfile::tempdir().unwrap();

 let mut config: crate::config::Config =
 serde_yaml::from_str(include_str!("../../config.example.yaml")).unwrap();
 config.logging.database_path = directory
 .path()
 .join("logs.db")
 .to_string_lossy()
 .into_owned();
 config.virtual_keys.database_path = directory
 .path()
 .join("keys.db")
 .to_string_lossy()
 .into_owned();
 config.admin.auth.store_path = Some(
 directory
 .path()
 .join("admin-auth.db")
 .to_string_lossy()
 .into_owned(),
 );

 // Virtual-key store with one encrypted key.
 let store = crate::virtual_keys::KeyStore::new(std::path::Path::new(
 &config.virtual_keys.database_path,
 ))
 .unwrap();
 store
 .create_key(&crate::virtual_keys::store::StoredVirtualKey {
 id: "0b8f1e2e-6c9d-4a2a-9f5e-1c2d3e4f5a6b".to_string(),
 key_hash: "hash-collect-test".to_string(),
 key_prefix: "vk_collect".to_string(),
 encrypted_key: super::super::encrypt_provider_secret("vk_collect_secret").unwrap(),
 name: Some("collect test".to_string()),
 status: crate::virtual_keys::models::KeyStatus::Active,
 budget_limit_usd: None,
 token_budget: None,
 budget_window: None,
 current_spend_usd: 0.0,
 current_tokens_used: 0,
 window_start: None,
 requests_per_minute: None,
 tokens_per_minute: None,
 max_output_tokens: None,
 model_access_list: None,
 loop_detection: None,
 expires_at: None,
 created_at: chrono::Utc::now(),
 last_used_at: None,
 request_count: 0,
 priority: 0,
 budget_carryover: false,
 carryover_credit: 0.0,
 })
 .expect("seed virtual key");

 // Config-history store with one encrypted snapshot.
 let history_path = directory.path().join("config_history.db");
 let history = crate::config_history::HistoryStore::new(&history_path).unwrap();
 history
 .capture(
 b"secrets: {}",
 crate::config_history::SnapshotSource::ApiSave,
 Vec::new(),
 None,
 10,
 "config.yaml",
 )
 .expect("seed snapshot");

 // Admin-auth store with one enrolled TOTP seed.
 let admin_path = directory.path().join("admin-auth.db");
 let admin_store = crate::admin_auth::store::AdminAuthStore::open(&admin_path).unwrap();
 admin_store
 .create_user(&crate::admin_auth::store::StoredUser {
 id: "user-collect".to_string(),
 username: "collect-user".to_string(),
 display_name: None,
 role: crate::admin_auth::store::Role::Admin,
 password_hash: None,
 totp_enc: Some(
 super::super::encrypt_for_purpose(crate::admin_auth::totp::TOTP_PURPOSE, "totp-seed")
 .unwrap(),
 ),
 totp_enabled: true,
 last_totp_step: None,
 created_at: None,
 last_login_at: None,
 })
 .expect("seed admin user");

 let current = super::super::current_key_version().unwrap();
 let counts = collect_store_version_references(&config).expect("every store scan succeeds");
 assert_eq!(counts.get(&current), Some(&3), "vk + snapshot + totp: {counts:?}");
}

/// R1b finding 2: a store that cannot be opened makes the gather fail
/// closed (`None`) so the startup prune is skipped entirely.
#[test]
fn collect_store_version_references_fails_closed_on_broken_store() {
 let _scoped = test_support::scoped_data_dir();
 super::super::load_or_create_master_key().unwrap();
 let directory = tempfile::tempdir().unwrap();

 let mut config: crate::config::Config =
 serde_yaml::from_str(include_str!("../../config.example.yaml")).unwrap();
 config.logging.database_path = directory
 .path()
 .join("logs.db")
 .to_string_lossy()
 .into_owned();
 config.virtual_keys.database_path = directory
 .path()
 .join("keys.db")
 .to_string_lossy()
 .into_owned();
 config.admin.auth.store_path = Some(
 directory
 .path()
 .join("admin-auth.db")
 .to_string_lossy()
 .into_owned(),
 );

 // A keys.db that exists but is NOT a SQLite database: opening it fails.
 std::fs::write(&config.virtual_keys.database_path, b"not a sqlite file").unwrap();

 assert!(
 collect_store_version_references(&config).is_none(),
 "a failed store scan must skip the whole startup prune"
 );
}
}
