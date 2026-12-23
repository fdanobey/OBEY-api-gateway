use base64::{engine::general_purpose::STANDARD, Engine};
use rand::rngs::SysRng;
use rand::TryRng;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{SystemTime, UNIX_EPOCH};

mod kms;
pub use kms::{
configure_from_config, encryption_context_for, factory_from_config, KmsBackend, KmsFactory,
KmsWrapper, WRAP_PURPOSE,
};

mod rotation;
pub use rotation::{
    offline_rotation_refusal, rotate_master_key, rotate_master_key_offline, rotation_report_json,
    RotationReport,
};
pub(crate) use rotation::collect_store_version_references;

/// When the in-progress rotation on the resolved key path started (unix
/// seconds); `None` when no rotation is on record. Public seam for the
/// admin rotate-key 409 payload (remediation R2b, finding 4).
pub fn rotation_started_at_secs() -> Option<u64> {
    rotation_started_at()
}

const APP_DIR_NAME: &str = "ai-gateway";
/// Explicit override for the secrets/master-key directory. Recommended for
/// containers (Docker) where `HOME`/`XDG_CONFIG_HOME`/`APPDATA` are unset;
/// point it at a mounted volume so the master key (and encrypted secrets)
/// persist across restarts. Not consulted by unit tests (see `test_support`).
#[cfg(not(test))]
const DATA_DIR_ENV: &str = "AI_GATEWAY_DATA_DIR";
const MASTER_KEY_FILE: &str = "master.key";
/// Versioned multi-version key file: `obey-key-v1:<json>` on a single
/// line. Legacy installs keep their raw base64 32-byte file until the
/// first versioned write (rotation), which converts it in place.
const KEY_FILE_PREFIX: &str = "obey-key-v1:";
const INSTALL_ID_SIZE: usize = 16;
/// Legacy envelope; still decryptable (empty AAD) but no longer written.
const ENCRYPTED_PREFIX: &str = "enc-v1:";
/// Current envelope: `enc-v2:<purpose>:<nonce_b64>:<ct_b64>` with
/// AAD = `enc-v2:<purpose>` so a blob cannot be replayed under another
/// purpose (or another format version).
const ENCRYPTED_V2_PREFIX: &str = "enc-v2:";
const NONCE_SIZE: usize = NONCE_LEN;
const KEY_SIZE: usize = 32;
/// Upper bound on plaintext and on decoded ciphertext (1 MiB).
const MAX_PAYLOAD_BYTES: usize = 1024 * 1024;
/// Upper bound on a base64 field accepted by the decrypt path, checked
/// before decoding so oversized blobs never allocate past the cap. Sized so
/// a full 1 MiB payload plus the GCM tag still round-trips.
const MAX_ENCODED_PAYLOAD_BYTES: usize = MAX_PAYLOAD_BYTES / 3 * 4 + MAX_PAYLOAD_BYTES / 64 + 64;

/// Closed list of purposes an `enc-v2` envelope may bind to via AAD.
pub const PURPOSES: [&str; 9] = [
"provider_key",
"provider_secret",
"oauth_token",
"copilot_credential",
"virtual_key",
"config_snapshot",
"web_search_key",
"guardrail_key",
"admin-totp",
];

/// Per-store outcome of one master-key rotation re-encrypt pass (design
/// Component 3). `re_encrypted` counts blobs rewritten under the new
/// current key version; `failed` counts blobs no retained version could
/// decrypt (pre-existing undecryptable) or that failed to re-encrypt —
/// those never abort the rotation (Req 2.4). `stale_versions` maps each
/// key version still referenced by a failed blob to its count so the
/// post-rotation prune keeps those versions alive (Req 3.3).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StoreReEncryptReport {
pub re_encrypted: u64,
pub failed: u64,
pub stale_versions: BTreeMap<u32, u64>,
}

/// Whether the master key at the resolved path was created by this call or
/// already existed. `Regenerated` (a fresh key created while encrypted
/// payloads already exist) is not knowable here; the admin/validation layer
/// composes it from `Fresh` plus decrypt failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MasterKeyStatus {
    Fresh,
    Existing,
}

#[derive(Debug, thiserror::Error)]
pub enum SecretError {
    #[error("Secure local storage directory is unavailable")]
    StorageDirectoryUnavailable,
    #[error("Failed to create secure local storage directory: {0}")]
    CreateStorageDirectory(String),
    #[error("Failed to read master key: {0}")]
    ReadMasterKey(String),
    #[error("Failed to write master key: {0}")]
    WriteMasterKey(String),
    #[error("Master key data is invalid")]
    InvalidMasterKey,
    #[error("Encrypted secret format is invalid")]
    InvalidEncryptedFormat,
    #[error("Encrypted payload exceeds the 1 MiB limit")]
    PayloadTooLarge,
    #[error("OS randomness source failed")]
    RngUnavailable,
    #[error("Failed to encrypt provider secret")]
    EncryptFailed,
    #[error("Failed to decrypt provider secret")]
    DecryptFailed,
    #[error("Master key file is corrupt: {0} — restore it from backup; it will not be overwritten")]
    KeyFileCorrupt(String),
#[error("A master-key rotation is already in progress")]
RotationInProgress,
#[error("Failed to persist re-encrypted configuration: {0}")]
ConfigPersist(String),
    #[error("AWS KMS is unavailable: {0} — check network, AWS credentials and AI_GATEWAY_KMS_ENDPOINT_URL")]
    KmsUnavailable(String),
    #[error("AWS KMS access denied for key {0}: ensure the identity has kms:Encrypt and kms:Decrypt on the key")]
    KmsAccessDenied(String),
    #[error("The master key file is KMS-wrapped but AWS KMS protection is disabled — set secrets.master_key.kms.enabled: true (and secrets.master_key.kms.key_id) to load it")]
    KmsWrappedButDisabled,
}

/// On-disk shape of one key version inside a versioned key file. Local
/// mode carries `key`; KMS mode carries `wrapped` (the master-key bytes
/// envelope-encrypted by the configured AWS KMS backend). A file is never
/// mixed: every version is either all `key` or all `wrapped`.
#[derive(Clone, Serialize, Deserialize)]
struct KeyVersionFile {
    version: u32,
    created_at: u64,
    #[serde(default)]
    retired_at: Option<u64>,
    #[serde(default)]
    key: Option<String>,
    #[serde(default)]
    wrapped: Option<String>,
}

impl std::fmt::Debug for KeyVersionFile {
    /// Redacted: reports field presence and blob lengths, never the key or
    /// wrapped bytes (Req 8.3).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyVersionFile")
            .field("version", &self.version)
            .field("created_at", &self.created_at)
            .field("retired_at", &self.retired_at)
            .field("key", &self.key.as_ref().map(String::len))
            .field("wrapped", &self.wrapped.as_ref().map(String::len))
            .finish()
    }
}

/// On-disk shape of the whole versioned key file.
#[derive(Clone, Serialize, Deserialize)]
struct KeyFileBody {
    install_id: String,
    versions: Vec<KeyVersionFile>,
}

impl std::fmt::Debug for KeyFileBody {
    /// Redacted: never prints `install_id` or any key/wrapped material.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KeyFileBody")
            .field("install_id", &self.install_id.len())
            .field("versions", &self.versions)
            .finish()
    }
}

/// Redacted key-status snapshot (master-key-kms-rotation Req 5.1). Never
/// carries key material or wrapped blobs (Req 8.3): only version metadata,
/// per-version ciphertext counts, and the KMS configuration state.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeyStatus {
    /// `legacy` (raw single-key file) or `versioned` (`obey-key-v1:`).
    pub format: KeyFileFormatReport,
    pub current_version: u32,
    /// Unix seconds when the current version was created.
    pub created_at: u64,
    pub versions: Vec<KeyVersionStatus>,
    pub kms: KmsStatus,
    /// Number of stored ciphertexts decryptable by each key version.
    pub secrets_on_version: BTreeMap<u32, u64>,
    pub retention_days: u32,
}

/// Key-file format as reported by the key-status endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KeyFileFormatReport {
    Legacy,
    Versioned,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeyVersionStatus {
    pub version: u32,
    /// Unix seconds; 0 for legacy files where no timestamp is stored.
    pub created_at: u64,
    pub retired_at: Option<u64>,
    pub status: KeyVersionState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum KeyVersionState {
    Current,
    Retained,
}

/// KMS protection state for the key-status payload. `last_error` surfaces
/// the most recent unwrap failure once the KMS module exposes one; `None`
/// means no error is on record.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KmsStatus {
    pub enabled: bool,
    pub key_id: String,
    pub last_error: Option<String>,
}

/// File format of a loaded master key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyFileFormat {
    Legacy,
    Versioned,
}

impl From<KeyFileFormat> for KeyFileFormatReport {
    fn from(format: KeyFileFormat) -> Self {
        match format {
            KeyFileFormat::Legacy => KeyFileFormatReport::Legacy,
            KeyFileFormat::Versioned => KeyFileFormatReport::Versioned,
        }
    }
}

/// One loaded master-key file: every version's material plus which
/// version is current. Kept in the process-wide cache cell.
#[derive(Clone)]
struct LoadedKeyFile {
    format: KeyFileFormat,
    install_id: Option<String>,
    /// Version number -> key material; ordering is derivable from the
    /// version numbers, so a map is enough.
    versions: HashMap<u32, [u8; KEY_SIZE]>,
    /// Created-at metadata per version (versioned format only).
    created_at: HashMap<u32, u64>,
    /// Retired-at metadata per version (versioned format only).
    retired_at: HashMap<u32, Option<u64>>,
    current_version: u32,
    /// True when the file was loaded from all-`wrapped` (KMS mode)
    /// form. Every re-encode (rotation append, prune) must then
    /// re-wrap through the configured KMS backend so the at-rest
    /// protection is never silently downgraded to plaintext keys.
    wrapped: bool,
    /// Retired versions still in wrapped (KMS ciphertext) form, keyed by
    /// version. Only the CURRENT version is unwrapped eagerly at load
    /// (one KMS Decrypt per process start); a retained version is
    /// unwrapped lazily on its first fallback decrypt and then moved
    /// into `versions` (Req 4.1).
    wrapped_retained: BTreeMap<u32, Vec<u8>>,
}

impl std::fmt::Debug for LoadedKeyFile {
    /// Redacted: version numbers, format and blob counts only — never key
    /// bytes or wrapped ciphertext (Req 8.3).
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedKeyFile")
            .field("format", &self.format)
            .field("install_id", &self.install_id.as_ref().map(String::len))
            .field("current_version", &self.current_version)
            .field("versions", &self.versions.keys().copied().collect::<Vec<_>>())
            .field("wrapped", &self.wrapped)
            .field("wrapped_retained", &self.wrapped_retained.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl LoadedKeyFile {
    fn current_key(&self) -> [u8; KEY_SIZE] {
        self.versions
            .get(&self.current_version)
            .copied()
            .unwrap_or([0u8; KEY_SIZE])
    }

    /// Decrypt order: current version first, then retained versions
    /// newest-first (Req 1.3). Includes retained versions still in
    /// wrapped form; the fallback decrypt unwraps them on demand.
    fn decrypt_order(&self) -> Vec<u32> {
        let mut retained: Vec<u32> = self
            .versions
            .keys()
            .chain(self.wrapped_retained.keys())
            .copied()
            .filter(|version| *version != self.current_version)
            .collect();
        retained.sort_unstable_by(|a, b| b.cmp(a));
        retained.dedup();

        let mut order = Vec::with_capacity(self.versions.len() + self.wrapped_retained.len());
        order.push(self.current_version);
        order.extend(retained);
        order
    }
}

/// Per-key-path cache entry: the version map plus the rotation mutex.
type CachedKey = Arc<LoadedKeyFile>;

type MasterKeyCache = RwLock<Option<HashMap<PathBuf, CachedEntry>>>;

/// Cache cell value for one key path. The rotation mutex serializes
/// concurrent rotations per path; it lives inside the existing cache
/// cell so no new global static is introduced. The same cell also holds
/// the cached key-status snapshot (Req 5.1): keyed on the key-file
/// generation plus the config generation, so repeated status reads never
/// re-enumerate the config's ciphertexts.
struct CachedEntry {
    key: CachedKey,
    /// Per-path rotation mutex; handed out by [`rotation_lock`] and
    /// claimed (never waited on) by the rotation pipeline and prune.
    rotation: Arc<tokio::sync::Mutex<()>>,
    /// Monotonic generation bumped whenever the key file is (re)loaded,
    /// rotated, or pruned; part of the key-status cache key.
    generation: u64,
    /// Cached key-status snapshot valid for `generation` (key file) and
    /// the config generation recorded alongside it.
    status: Option<CachedStatus>,
    /// Most recent KMS unwrap failure for this path (error class only,
    /// never key material); cleared on the next successful unwrap.
    last_kms_error: Option<String>,
    /// Unix seconds at which the current rotation claimed the rotation
    /// mutex (remediation R2b, finding 4); `None` while no rotation is
    /// in progress. Timestamp only — never key material.
    rotation_started_at: Option<u64>,
}

struct CachedStatus {
    config_generation: u64,
    status: KeyStatus,
}

static MASTER_KEY_CACHE: OnceLock<MasterKeyCache> = OnceLock::new();

fn master_key_cache() -> &'static MasterKeyCache {
    MASTER_KEY_CACHE.get_or_init(|| RwLock::new(None))
}

fn cached_master_key_file(key_path: &Path) -> Option<CachedKey> {
    let guard = master_key_cache().read().ok()?;
    guard.as_ref()?.get(key_path).map(|entry| entry.key.clone())
}

fn cached_master_key(key_path: &Path) -> Option<[u8; KEY_SIZE]> {
    cached_master_key_file(key_path).map(|key| key.current_key())
}

/// Insert the loaded key file for a path, preserving an existing
/// entry's rotation mutex and generation. A concurrent first load that
/// lost the race must never replace the winner's entry (that would hand
/// out a fresh rotation lock and reset the generation mid-rotation);
/// instead the new key file is merged into the existing entry and the
/// generation is bumped only when the key content actually changed.
fn cache_master_key_file(key_path: PathBuf, key: CachedKey) {
    if let Ok(mut guard) = master_key_cache().write() {
        let map = guard.get_or_insert_with(HashMap::new);
        match map.get_mut(&key_path) {
            Some(entry) => {
                if !same_key_material(&entry.key, &key) {
                    entry.generation += 1;
                    entry.status = None;
                }
                entry.key = key;
            }
            None => {
                map.insert(
                    key_path,
                    CachedEntry {
                        key,
                        rotation: Arc::new(tokio::sync::Mutex::new(())),
                        generation: 1,
                        status: None,
                        last_kms_error: None,
                        rotation_started_at: None,
                    },
                );
            }
        }
    }
}

/// Whether two loaded key files carry identical decryptable material
/// (same version -> key-bytes mapping and current version).
fn same_key_material(a: &LoadedKeyFile, b: &LoadedKeyFile) -> bool {
    a.current_version == b.current_version && a.versions == b.versions
}

/// Replace the loaded key for a path that is already cached (rotation
/// or prune), keeping its rotation mutex intact. A new key file invalidates
/// the cached key-status snapshot by bumping the generation.
fn replace_cached_master_key_file(key_path: &Path, key: CachedKey) {
    if let Ok(mut guard) = master_key_cache().write() {
        if let Some(entry) = guard.as_mut().and_then(|map| map.get_mut(key_path)) {
            entry.key = key;
            entry.generation += 1;
            entry.status = None;
        }
    }
}

/// Record (or clear) the most recent KMS unwrap failure for a path.
fn set_cached_kms_error(key_path: &Path, error: Option<String>) {
    if let Ok(mut guard) = master_key_cache().write() {
        if let Some(entry) = guard.as_mut().and_then(|map| map.get_mut(key_path)) {
            entry.last_kms_error = error;
        }
    }
}

/// Record (or clear, with `None`) the timestamp at which the in-progress
/// rotation claimed the per-path rotation lock (remediation R2b, finding
/// 4). Set by the rotation pipeline right after the lock is taken and
/// cleared when the pipeline finishes (success OR failure), so the admin
/// 409 payload can report the REAL start time instead of fabricating one.
///
/// Public test seam: integration tests hold the rotation lock and record a
/// start time directly to assert the 409 contract deterministically (the
/// same pattern as the admin lib tests).
pub fn set_rotation_started_at(key_path: &Path, started_at: Option<u64>) {
    if let Ok(mut guard) = master_key_cache().write() {
        if let Some(entry) = guard.as_mut().and_then(|map| map.get_mut(key_path)) {
            entry.rotation_started_at = started_at;
        }
    }
}

/// When the in-progress rotation on the resolved key path started (unix
/// seconds); `None` when no rotation is on record for the path.
pub(crate) fn rotation_started_at() -> Option<u64> {
    let key_path = master_key_path().ok()?;
    let guard = master_key_cache().read().ok()?;
    guard
        .as_ref()?
        .get(&key_path)
        .and_then(|entry| entry.rotation_started_at)
}

/// Drop guard the rotation pipeline holds from lock acquisition to
/// completion: clears [`rotation_started_at`] on every path out (success,
/// error, panic) so the admin 409 payload never reports a stale start.
pub(crate) struct RotationTimestampGuard<'a>(pub(crate) &'a Path);

impl Drop for RotationTimestampGuard<'_> {
    fn drop(&mut self) {
        set_rotation_started_at(self.0, None);
    }
}

/// Most recent KMS unwrap failure for the resolved key path (error class
/// only, never key material); `None` when no error is on record. Exposed
/// for the validation layer's `KmsStatus` mirror (follow-up).
#[allow(dead_code)] // wired into config::validation::key_status_cached by the validation owner
pub(crate) fn last_kms_error() -> Option<String> {
    let key_path = master_key_path().ok()?;
    let guard = master_key_cache().read().ok()?;
    guard
        .as_ref()?
        .get(&key_path)
        .and_then(|entry| entry.last_kms_error.clone())
}

/// Clone the per-path rotation mutex out of the cache cell. `None` until
/// the key for that path has been loaded.
pub fn rotation_lock(key_path: &Path) -> Option<Arc<tokio::sync::Mutex<()>>> {
    let guard = master_key_cache().read().ok()?;
    guard.as_ref()?.get(key_path).map(|entry| entry.rotation.clone())
}

/// Read the cached key-status snapshot for a path when it is still valid
/// for the given config generation.
fn cached_key_status(key_path: &Path, config_generation: u64) -> Option<(u64, KeyStatus)> {
    let guard = master_key_cache().read().ok()?;
    let entry = guard.as_ref()?.get(key_path)?;
    let cached = entry.status.as_ref()?;
    (cached.config_generation == config_generation).then(|| {
        (entry.generation, cached.status.clone())
    })
}

/// Store a computed key-status snapshot on the path's cache entry. The
/// snapshot is dropped when the entry's key generation has moved on
/// between computation and store (rotation or prune raced the scan).
fn store_cached_key_status(
    key_path: &Path,
    key_generation: u64,
    config_generation: u64,
    status: KeyStatus,
) {
    if let Ok(mut guard) = master_key_cache().write() {
        if let Some(entry) = guard.as_mut().and_then(|map| map.get_mut(key_path)) {
            if entry.generation == key_generation {
                entry.status = Some(CachedStatus {
                    config_generation,
                    status,
                });
            }
        }
    }
}

/// Load the master key, creating it atomically on first use. The key is
/// cached process-wide per key path, so repeated calls in one process never
/// touch the filesystem after the first load.
pub fn load_or_create_master_key() -> Result<[u8; KEY_SIZE], SecretError> {
    load_or_create_master_key_with_status().map(|(key, _status)| key)
}

/// Load (or create) the master key and report whether this call created it.
pub fn load_or_create_master_key_with_status(
) -> Result<([u8; KEY_SIZE], MasterKeyStatus), SecretError> {
    let key_path = master_key_path()?;
    if let Some(key) = cached_master_key(&key_path) {
        return Ok((key, MasterKeyStatus::Existing));
    }

    let (key_file, status) = load_or_create_master_key_file_at(&key_path)?;
    let key = key_file.current_key();

    cache_master_key_file(key_path, Arc::new(key_file));
    Ok((key, status))
}

/// Master-key status for the resolved key path without creating a key:
/// `Fresh` when no key file exists yet, `Existing` when one is present (or
/// already cached).
pub fn master_key_status() -> Result<MasterKeyStatus, SecretError> {
    let key_path = master_key_path()?;
    if cached_master_key(&key_path).is_some() {
        return Ok(MasterKeyStatus::Existing);
    }
    Ok(if key_path.exists() {
        MasterKeyStatus::Existing
    } else {
        MasterKeyStatus::Fresh
    })
}

#[cfg(test)]
fn load_or_create_master_key_at(
    key_path: &PathBuf,
) -> Result<([u8; KEY_SIZE], MasterKeyStatus), SecretError> {
    load_or_create_master_key_file_at(key_path)
        .map(|(key_file, status)| (key_file.current_key(), status))
}

/// Load a key file (legacy or versioned) or create a fresh versioned one.
/// Legacy files are read as version 1 and never rewritten here.
fn load_or_create_master_key_file_at(
    key_path: &PathBuf,
) -> Result<(LoadedKeyFile, MasterKeyStatus), SecretError> {
    if key_path.exists() {
        // A concurrent first creator may have claimed the name but not
        // finished writing (create_new_publish window); retry the read
        // briefly before surfacing a parse error.
        return match read_master_key_file(key_path) {
            Ok(key_file) => Ok((key_file, MasterKeyStatus::Existing)),
            Err(error @ SecretError::InvalidMasterKey) => {
                match read_claimed_key_file(key_path) {
                    Ok(key_file) => Ok((key_file, MasterKeyStatus::Existing)),
                    Err(_) => Err(error),
                }
            }
            Err(error) => Err(error),
        };
    }

    if let Some(parent) = key_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| SecretError::CreateStorageDirectory(e.to_string()))?;
    }

    let mut key = [0u8; KEY_SIZE];
    SysRng
        .try_fill_bytes(&mut key)
        .map_err(|_| SecretError::RngUnavailable)?;

    let key_file = LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some(generate_install_id()?),
        versions: HashMap::from([(1, key)]),
        created_at: HashMap::from([(1, unix_now())]),
        retired_at: HashMap::from([(1, None)]),
        current_version: 1,
        // Fresh installs adopt the configured KMS mode at creation time
        // so the very first publish is wrapped (never a plaintext key
        // that only a later migration would wrap). Local mode (no
        // factory armed) keeps the plaintext `key` form.
        wrapped: kms_factory_armed(),
        wrapped_retained: BTreeMap::new(),
    };
let encoded = encode_key_file(&key_file)?;

 remove_stale_temp_files(key_path);

 let mut suffix = [0u8; 8];
    SysRng
        .try_fill_bytes(&mut suffix)
        .map_err(|_| SecretError::RngUnavailable)?;
    let base = key_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| MASTER_KEY_FILE.to_string());
    let temp_path = key_path.with_file_name(format!(
        "{base}.{}.{}.tmp",
        std::process::id(),
        u64::from_be_bytes(suffix)
    ));

    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp_path)
    {
        Ok(file) => file,
        Err(err) => {
            // Exclusive creation lost: another creator is publishing (or
            // finished). Converge on the winner's key instead of writing a
            // second one.
            if key_path.exists() {
                return read_master_key_file(key_path)
                    .map(|key_file| (key_file, MasterKeyStatus::Existing));
            }
            return Err(SecretError::WriteMasterKey(err.to_string()));
        }
    };

    let write_result = {
        #[cfg(unix)]
        let permission_result = {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(PermissionsExt::from_mode(0o600))
        };
        // Windows applies the owner-only DACL through the path (icacls has
        // no handle API); do it right after the exclusive create and
        // BEFORE any bytes land so the plaintext is never readable through
        // a default-inherited ACL, even transiently.
        #[cfg(windows)]
        let permission_result: std::io::Result<()> =
            set_owner_only_permissions(&temp_path).map_err(std::io::Error::other);
        #[cfg(not(any(unix, windows)))]
        let permission_result: std::io::Result<()> = Ok(());

        permission_result.and_then(|()| {
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
        })
    };
    drop(file);
    if let Err(e) = write_result {
        let _ = fs::remove_file(&temp_path);
        // A sibling's stale-temp cleanup may have removed this temp file
        // mid-write; converge on the key it published instead of failing.
        if key_path.exists() {
            return read_master_key_file(key_path).map(|key_file| (key_file, MasterKeyStatus::Existing));
        }
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }

    #[cfg(unix)]
    if let Err(e) = set_owner_only_permissions(&temp_path) {
        let _ = fs::remove_file(&temp_path);
        if key_path.exists() {
            return read_master_key_file(key_path).map(|key_file| (key_file, MasterKeyStatus::Existing));
        }
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }

    publish_master_key(&temp_path, key_path, key_file)
}

/// Best-effort removal of temp files a crashed or killed creator left
/// behind (`master.key.<pid>.<rand>.tmp`). Only sibling files following
/// that exact naming pattern are touched; every error is ignored.
fn remove_stale_temp_files(key_path: &Path) {
 let Some(parent) = key_path.parent() else {
 return;
 };
 let base = key_path
 .file_name()
 .map(|name| name.to_string_lossy().into_owned())
 .unwrap_or_else(|| MASTER_KEY_FILE.to_string());
 let prefix = format!("{base}.");
 let Ok(entries) = fs::read_dir(parent) else {
 return;
 };
 for entry in entries.flatten() {
 let is_stale_temp = entry.file_name().to_string_lossy().ends_with(".tmp")
 && entry.file_name().to_string_lossy().starts_with(&prefix);
 if is_stale_temp {
 let _ = fs::remove_file(entry.path());
 }
 }
}

/// Move the fully written temp file into place without ever replacing a key
/// another process already published. `hard_link` is an atomic
/// create-if-absent on both Unix and NTFS; filesystems without hard-link
/// support fall back to an exclusive `create_new` claim (see
/// [`create_new_publish`]) — never `rename`, which replaces its
/// destination and would silently clobber a concurrently published key.
fn publish_master_key(
    temp_path: &PathBuf,
    key_path: &PathBuf,
    key_file: LoadedKeyFile,
) -> Result<(LoadedKeyFile, MasterKeyStatus), SecretError> {
    match fs::hard_link(temp_path, key_path) {
        Ok(()) => {
            let _ = fs::remove_file(temp_path);
            Ok((key_file, MasterKeyStatus::Fresh))
        }
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(temp_path);
            read_master_key_file(key_path).map(|key_file| (key_file, MasterKeyStatus::Existing))
        }
        Err(_) => create_new_publish(temp_path, key_path, key_file),
    }
}

/// Publish for filesystems without hard-link support: claim the key name
/// exclusively with `create_new` (atomic create-if-absent, unlike
/// `rename`, which replaces its destination) and write the encoded key
/// file through the claimed handle. A key another process published first
/// can never be clobbered: late creators see `AlreadyExists` and adopt
/// the on-disk key, so every process converges on the winner's key.
///
/// On Windows the exclusive-claim window between `create_new` and the
/// first `write_all` is observable by concurrent readers (an empty file
/// parses as `InvalidMasterKey`), so the DACL is applied before the
/// bytes land and readers retry through [`read_claimed_key_file`].
fn create_new_publish(
    temp_path: &PathBuf,
    key_path: &PathBuf,
    key_file: LoadedKeyFile,
) -> Result<(LoadedKeyFile, MasterKeyStatus), SecretError> {
    let encoded = encode_key_file(&key_file)?;
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(key_path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
            let _ = fs::remove_file(temp_path);
            return read_claimed_key_file(key_path).map(|key_file| (key_file, MasterKeyStatus::Existing));
        }
        Err(err) => {
            let _ = fs::remove_file(temp_path);
            return Err(SecretError::WriteMasterKey(err.to_string()));
        }
    };

    let write_result = {
        #[cfg(unix)]
        let permission_result = {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(PermissionsExt::from_mode(0o600))
        };
        // Windows applies the owner-only DACL through the path (icacls has
        // no handle API); do it right after the exclusive claim and BEFORE
        // any bytes land.
        #[cfg(windows)]
        let permission_result: std::io::Result<()> =
            set_owner_only_permissions(key_path).map_err(std::io::Error::other);
        #[cfg(not(any(unix, windows)))]
        let permission_result: std::io::Result<()> = Ok(());

        permission_result.and_then(|()| {
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
        })
    };
    drop(file);
    let _ = fs::remove_file(temp_path);

    if let Err(e) = write_result {
        // The claimed name is ours alone; never leave a truncated key behind
        // for another process to adopt.
        let _ = fs::remove_file(key_path);
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }
    #[cfg(unix)]
    if let Err(e) = set_owner_only_permissions(key_path) {
        let _ = fs::remove_file(key_path);
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }
    Ok((key_file, MasterKeyStatus::Fresh))
}

/// Read a key file another process just claimed with
/// [`create_new_publish`]. The claimant writes the bytes through the
/// claimed handle after the file appears, so a reader can observe a
/// truncated file for a moment; retry briefly (up to ~1s) before
/// surfacing the read error.
fn read_claimed_key_file(key_path: &PathBuf) -> Result<LoadedKeyFile, SecretError> {
    let mut last = match read_master_key_file(key_path) {
        Ok(key_file) => return Ok(key_file),
        Err(error) => error,
    };
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        match read_master_key_file(key_path) {
            Ok(key_file) => return Ok(key_file),
            Err(error) => last = error,
        }
    }
    Err(last)
}

pub fn encrypt_provider_secret(plaintext: &str) -> Result<String, SecretError> {
    let key = load_or_create_master_key()?;
    encrypt_provider_secret_with_key(&key, plaintext)
}

pub fn decrypt_provider_secret(ciphertext: &str) -> Result<String, SecretError> {
    decrypt_for_purpose("provider_secret", ciphertext)
}

/// Encrypt with an AAD bound to `purpose` (closed list: [`PURPOSES`]).
/// Encryption always uses the current key version.
pub fn encrypt_for_purpose(purpose: &str, plaintext: &str) -> Result<String, SecretError> {
    let key = load_or_create_master_key()?;
    encrypt_for_purpose_with_key(&key, purpose, plaintext)
}

/// Decrypt an `enc-v2` blob bound to `purpose`; legacy `enc-v1` blobs fall
/// back to empty-AAD decryption. Tries the current key version first, then
/// retained versions newest-first; an exhausted fallback is the existing
/// `DecryptFailed` (no new error class — the `undecryptable` surfacing is
/// unchanged).
pub fn decrypt_for_purpose(purpose: &str, ciphertext: &str) -> Result<String, SecretError> {
    let key_path = master_key_path()?;
    decrypt_for_purpose_at(&key_path, purpose, ciphertext)
}

fn decrypt_for_purpose_at(
    key_path: &Path,
    purpose: &str,
    ciphertext: &str,
) -> Result<String, SecretError> {
    load_or_create_master_key()?;
    let Some(key_file) = cached_master_key_file(key_path) else {
        return Err(SecretError::DecryptFailed);
    };

    let mut last_error = SecretError::DecryptFailed;
    for version in key_file.decrypt_order() {
        let key = match key_file.versions.get(&version).copied() {
            Some(key) => key,
            // Retained version still in wrapped form: lazy KMS unwrap on
            // first fallback decrypt (Req 4.1).
            None => match unwrap_retained_version(key_path, &key_file, version) {
                Some(key) => key,
                None => continue,
            },
        };
        match decrypt_for_purpose_with_key(&key, purpose, ciphertext) {
            Ok(plaintext) => return Ok(plaintext),
            Err(err @ SecretError::InvalidEncryptedFormat)
            | Err(err @ SecretError::PayloadTooLarge) => return Err(err),
            Err(err) => last_error = err,
        }
    }
    Err(last_error)
}

/// Lazily unwrap one retained version of a KMS-wrapped key file and
/// cache the plaintext key in the process-wide entry (so the KMS
/// round-trip happens at most once per version). Returns `None` when
/// there is nothing to unwrap or the unwrap fails; failures emit the
/// `master_key_kms_unwrap_failed` event and record the error class for
/// the key-status endpoint — never key material.
fn unwrap_retained_version(
    key_path: &Path,
    key_file: &LoadedKeyFile,
    version: u32,
) -> Option<[u8; KEY_SIZE]> {
    let wrapped = key_file.wrapped_retained.get(&version)?.clone();

    let unwrap = || -> Result<[u8; KEY_SIZE], SecretError> {
        let factory = kms::configured_factory().ok_or(SecretError::KmsWrappedButDisabled)?;
        let install_id = key_file.install_id.clone().unwrap_or_default();
        let backend = factory(&install_id)?;
        let key_bytes = backend.unwrap(&wrapped)?;
        if key_bytes.len() != KEY_SIZE {
            return Err(SecretError::KeyFileCorrupt(format!(
                "retained version {version} unwrapped to {} bytes",
                key_bytes.len()
            )));
        }
        let mut key = [0u8; KEY_SIZE];
        key.copy_from_slice(&key_bytes);
        Ok(key)
    };

    match unwrap() {
        Ok(key) => {
            set_cached_kms_error(key_path, None);
            // Publish the unwrapped key into the cache entry so the next
            // decrypt finds it in `versions` without another KMS call.
            if let Ok(mut guard) = master_key_cache().write() {
                if let Some(entry) = guard.as_mut().and_then(|map| map.get_mut(key_path)) {
                    let mut updated = (*entry.key).clone();
                    updated.wrapped_retained.remove(&version);
                    updated.versions.insert(version, key);
                    entry.key = Arc::new(updated);
                }
            }
            Some(key)
        }
        Err(error) => {
            tracing::warn!(
                event = "master_key_kms_unwrap_failed",
                version,
                error = %error,
                "Master-key lazy KMS unwrap failed for a retained version"
            );
            set_cached_kms_error(key_path, Some(error.to_string()));
            None
        }
    }
}

/// Which retained key version decrypts `ciphertext` bound to `purpose`:
/// current first, then retained newest-first. `None` when no version
/// decrypts it (corrupt, foreign-key, or malformed blob). Used by the
/// version-count enumeration; never exposes key material.
pub(crate) fn decrypting_version_for(purpose: &str, ciphertext: &str) -> Option<u32> {
    let key_path = master_key_path().ok()?;
    load_or_create_master_key().ok()?;
    let key_file = cached_master_key_file(&key_path)?;

    for version in key_file.decrypt_order() {
        let key = match key_file.versions.get(&version).copied() {
            Some(key) => key,
            // Retained versions still wrapped: resolve lazily (one KMS
            // Decrypt per version, at most).
            None => unwrap_retained_version(&key_path, &key_file, version)?,
        };
        if decrypt_for_purpose_with_key(&key, purpose, ciphertext).is_ok() {
            return Some(version);
        }
    }
    None
}

/// Current master-key version for the resolved key path (loads the key
/// file if it is not cached yet).
pub(crate) fn current_key_version() -> Result<u32, SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;
    cached_master_key_file(&key_path)
        .map(|key_file| key_file.current_version)
        .ok_or(SecretError::DecryptFailed)
}

/// Install identity for the resolved key file. Generated and persisted on
/// the first versioned write; a legacy file has none until then, so this
/// loads (or creates) the key file first. Test-only: production code
/// (rotation, KMS wrapping) reads the install id from the loaded key
/// file directly instead of forcing a load here.
#[cfg(test)]
pub(crate) fn install_id() -> Result<String, SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;

    let cached = cached_master_key_file(&key_path).ok_or(SecretError::DecryptFailed)?;
    if let Some(install_id) = cached.install_id.clone() {
        return Ok(install_id);
    }

    // Legacy file: no install id on disk yet. Convert in place so the
    // identity travels with the file (the legacy key stays version 1).
    drop(cached);
    append_new_version()?;
    cached_master_key_file(&key_path)
        .and_then(|key_file| key_file.install_id.clone())
        .ok_or(SecretError::DecryptFailed)
}

/// Generate a new random key version, mark the previous current version
/// retired, append the new version as current, and atomically republish
/// the key file. The old version stays in the file (crash safety: a crash
/// mid-rotation leaves every ciphertext decryptable by either version).
/// On a legacy install this converts the file in place — the legacy key
/// material becomes version 1 inside the new versioned file, with no
/// sidecar copy. In KMS mode the encoder re-wraps every version through
/// the configured backend before the file is written, so the new
/// locally-generated version never lands as plaintext (Req 4.4). Does
/// NOT take the per-path rotation lock itself — the rotation pipeline
/// owns serialization (`secrets::rotation`).
pub(crate) fn append_new_version() -> Result<(u32, [u8; KEY_SIZE]), SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;

    let mut key_file = cached_master_key_file(&key_path)
        .ok_or(SecretError::DecryptFailed)?
        .as_ref()
        .clone();
    let install_id = match key_file.install_id.clone() {
        Some(existing) => existing,
        None => generate_install_id()?,
    };

    let now = unix_now();
    let previous_current = key_file.current_version;
    let new_version = key_file.versions.keys().copied().max().unwrap_or(1) + 1;

    let mut new_key = [0u8; KEY_SIZE];
    SysRng
        .try_fill_bytes(&mut new_key)
        .map_err(|_| SecretError::RngUnavailable)?;

    if !key_file.retired_at.contains_key(&previous_current) {
        key_file.retired_at.insert(previous_current, None);
    }
    key_file.retired_at.insert(previous_current, Some(now));
    key_file.created_at.insert(new_version, now);
    key_file.retired_at.insert(new_version, None);
    key_file.versions.insert(new_version, new_key);
    key_file.current_version = new_version;
    key_file.format = KeyFileFormat::Versioned;
    key_file.install_id = Some(install_id);
    // Adopt the configured KMS mode: when a factory is armed, the
    // encoder wraps the whole file (the new locally-generated version
    // included), so a rotation on a plaintext key file never republishes
    // plaintext `key` versions while KMS protection is enabled (Req 4.4).
    if kms_factory_armed() {
        key_file.wrapped = true;
    }

    let encoded = encode_key_file(&key_file)?;
    publish_key_file_replace(&key_path, &encoded)?;
    replace_cached_master_key_file(&key_path, Arc::new(key_file));

    Ok((new_version, new_key))
}

/// Replace an existing key file with `encoded` through the same
/// temp-file + publish discipline used for creation. Unlike first-time
/// creation, the destination already exists, so this is an atomic
/// replace-rename of the fully synced temp file. Never a plain
/// `fs::write` over the live key file.
fn publish_key_file_replace(key_path: &Path, encoded: &str) -> Result<(), SecretError> {
    let parent = key_path.parent().ok_or(SecretError::WriteMasterKey(
        key_path.display().to_string(),
    ))?;
    let base = key_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| MASTER_KEY_FILE.to_string());

    let mut suffix = [0u8; 8];
    SysRng
        .try_fill_bytes(&mut suffix)
        .map_err(|_| SecretError::RngUnavailable)?;
    let temp_path = parent.join(format!(
        "{base}.{}.{}.tmp",
        std::process::id(),
        u64::from_be_bytes(suffix)
    ));

    let write_result = {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)
            .map_err(|e| SecretError::WriteMasterKey(e.to_string()))?;
        #[cfg(unix)]
        let permission_result = {
            use std::os::unix::fs::PermissionsExt;
            file.set_permissions(PermissionsExt::from_mode(0o600))
        };
        // Windows applies the owner-only DACL through the path (icacls has
        // no handle API); do it right after the exclusive create and
        // BEFORE any bytes land so the plaintext is never readable through
        // a default-inherited ACL, even transiently.
        #[cfg(windows)]
        let permission_result: std::io::Result<()> =
            set_owner_only_permissions(&temp_path).map_err(std::io::Error::other);
        #[cfg(not(any(unix, windows)))]
        let permission_result: std::io::Result<()> = Ok(());

        permission_result.and_then(|()| {
            file.write_all(encoded.as_bytes())
                .and_then(|()| file.sync_all())
        })
    };
    if let Err(e) = write_result {
        let _ = fs::remove_file(&temp_path);
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }
    #[cfg(unix)]
    if let Err(e) = set_owner_only_permissions(&temp_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }

    // Atomic replace of the destination; the temp file is complete on
    // disk. A crash before this point leaves the previous file intact.
    if let Err(e) = fs::rename(&temp_path, key_path) {
        let _ = fs::remove_file(&temp_path);
        return Err(SecretError::WriteMasterKey(e.to_string()));
    }
    Ok(())
}

/// Remove retired versions older than `retention_days` whose version
/// count is zero. Versions with a nonzero count in `version_counts` are
/// skipped (stale-ciphertext guard, Req 3.3). Returns the pruned version
/// numbers; a no-op returns an empty list and never touches the file.
///
/// Takes the per-path rotation lock without waiting: a concurrent
/// rotation (or mode migration) that holds it wins outright and the
/// prune is skipped (`Ok(vec![])`), never queued behind it — this is the
/// reload/CLI entry point. Callers that already hold the lock use
/// [`prune_expired_versions_holding_lock`].
pub(crate) fn prune_expired_versions(
    retention_days: u32,
    version_counts: &BTreeMap<u32, u64>,
) -> Result<Vec<u32>, SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;

    let Some(lock) = rotation_lock(&key_path) else {
        return Err(SecretError::DecryptFailed);
    };
    let Ok(_serialization_guard) = lock.try_lock_owned() else {
        tracing::debug!(
            event = "master_key_prune_skipped_rotation_in_progress",
            "Master-key prune skipped: a rotation or migration holds the lock"
        );
        return Ok(Vec::new());
    };

    prune_expired_versions_holding_lock(retention_days, version_counts)
}

/// Lock-free prune body for callers that already hold the per-path
/// rotation lock (the rotation pipeline prunes while serializing the
/// whole rotation). Same semantics as [`prune_expired_versions`].
pub(crate) fn prune_expired_versions_holding_lock(
    retention_days: u32,
    version_counts: &BTreeMap<u32, u64>,
) -> Result<Vec<u32>, SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;

    let mut key_file = cached_master_key_file(&key_path)
        .ok_or(SecretError::DecryptFailed)?
        .as_ref()
        .clone();

    let cutoff = unix_now().saturating_sub(u64::from(retention_days) * 86_400);
    let mut pruned = Vec::new();
    let mut removed_any = false;
    for (version, retired_at) in key_file.retired_at.clone() {
        if version == key_file.current_version {
            continue;
        }
        let Some(retired_secs) = retired_at else {
            continue;
        };
        if retired_secs > cutoff {
            continue;
        }
        if version_counts.get(&version).copied().unwrap_or(0) > 0 {
            // Past the cutoff but still protecting stored ciphertext:
            // surfaced here so the skip is visible even when the caller
            // does not run its own warn loop (Req 3.3).
            tracing::warn!(
                event = "master_key_prune_skipped_stale_ciphertext",
                version,
                count = version_counts.get(&version).copied().unwrap_or(0),
                "Master-key prune: expired retired version still protects stored ciphertext; keeping it"
            );
            continue;
        }

        key_file.versions.remove(&version);
        key_file.created_at.remove(&version);
        key_file.retired_at.remove(&version);
        key_file.wrapped_retained.remove(&version);
        pruned.push(version);
        removed_any = true;
    }

    if !removed_any {
        return Ok(Vec::new());
    }

    let encoded = encode_key_file(&key_file)?;
    publish_key_file_replace(&key_path, &encoded)?;
    replace_cached_master_key_file(&key_path, Arc::new(key_file));
    pruned.sort_unstable();
    Ok(pruned)
}

/// In-place key-file mode migration (master-key-kms-rotation, Req 4.7):
/// reload the key file from disk and re-publish it under `kms_enabled` —
/// wrap when the target is KMS mode and the file still holds plaintext
/// keys, unwrap to plaintext keys when the target is local mode and the
/// file is wrapped. A file already in the target mode is left untouched
/// (byte-identical no-op).
///
/// Caller ordering matters: the process-wide KMS factory must be armed
/// for whichever mode the FILE currently contradicts — enabling arms the
/// NEW factory (via `configure_from_config`) before this call, disabling
/// keeps the OLD factory armed until after it (so the wrapped file can be
/// unwrapped) and clears it afterwards.
///
/// Serialized against the rotation pipeline through the same per-path
/// rotation lock (`RotationInProgress` on contention). Publishes through
/// the existing atomic temp-file + rename discipline and never clobbers
/// the file on failure: the on-disk file is only replaced after a full
/// successful encode. Emits `master_key_kms_migrated` with the mode
/// (`wrap`|`unwrap`); never logs key material.
pub fn migrate_key_file_mode(kms_enabled: bool) -> Result<(), SecretError> {
    let key_path = master_key_path()?;
    // Make sure the cache entry (and its rotation lock) exists, then
    // claim the lock without waiting so a concurrent rotation wins.
    load_or_create_master_key()?;
    let rotation_lock = rotation_lock(&key_path).ok_or(SecretError::DecryptFailed)?;
    let _serialization_guard = rotation_lock.try_lock_owned().map_err(|_| {
        SecretError::RotationInProgress
    })?;

    // Always read the file fresh from disk: the point of the migration is
    // to converge the on-disk bytes on the target mode.
    let mut key_file = load_or_create_master_key_file_at(&key_path)?.0;
    if key_file.wrapped == kms_enabled {
        // Already in the target mode. Converge the cache on the freshly
        // read file so later encodes use its `wrapped` flag.
        replace_cached_master_key_file(&key_path, Arc::new(key_file));
        return Ok(());
    }
    // Sanity-check the seam before touching the file: wrapping needs an
    // armed factory; unwrapping needs the factory the file was wrapped
    // with (both surface as an actionable error, never a clobber).
    if kms_enabled && kms::configured_factory().is_none() {
        return Err(SecretError::KmsWrappedButDisabled);
    }
    // A legacy file carries no install identity, but the versioned
    // format rejects an empty `install_id` — generating one here is what
    // keeps the migrated file loadable (an empty id would brick the
    // install on the next start).
    if key_file.install_id.as_deref().is_none_or(str::is_empty) {
        key_file.install_id = Some(generate_install_id()?);
    }

    let mode = if kms_enabled { "wrap" } else { "unwrap" };
    key_file.wrapped = kms_enabled;
    let encoded = encode_key_file(&key_file)?;
    publish_key_file_replace(&key_path, &encoded)?;
    replace_cached_master_key_file(&key_path, Arc::new(key_file));

    tracing::info!(
        event = "master_key_kms_migrated",
        mode,
        "Master-key file re-encoded under the configured KMS mode"
    );
    Ok(())
}

/// Build the redacted key-status snapshot for the resolved key path from
/// caller-supplied inputs: `secrets_on_version` counts come from the
/// config enumeration (`config::validation::compute_version_counts`) so
/// this module never depends on `config`. `kms` mirrors the configured
/// KMS state (enabled flag + key reference, never key material);
/// `kms.last_error` is overridden with the recorded unwrap failure, if
/// any, so the status always reflects what this process actually saw.
pub fn key_status(
    secrets_on_version: BTreeMap<u32, u64>,
    mut kms: KmsStatus,
    retention_days: u32,
) -> Result<KeyStatus, SecretError> {
    let key_path = master_key_path()?;
    load_or_create_master_key()?;
    // ONE snapshot: counts and status derive from the same cached key
    // file, so a rotation racing this read can never yield a mixed view.
    let key_file = cached_master_key_file(&key_path).ok_or(SecretError::DecryptFailed)?;

    let mut versions: Vec<KeyVersionStatus> = key_file
        .versions
        .keys()
        .chain(key_file.wrapped_retained.keys())
        .map(|version| KeyVersionStatus {
            version: *version,
            created_at: key_file.created_at.get(version).copied().unwrap_or(0),
            retired_at: key_file.retired_at.get(version).copied().flatten(),
            status: if *version == key_file.current_version {
                KeyVersionState::Current
            } else {
                KeyVersionState::Retained
            },
        })
        .collect();
    versions.sort_unstable_by_key(|entry| entry.version);
    versions.dedup_by(|a, b| a.version == b.version);

    kms.last_error = recorded_kms_error(&key_path).or(kms.last_error);

    Ok(KeyStatus {
        format: key_file.format.into(),
        current_version: key_file.current_version,
        created_at: key_file
            .created_at
            .get(&key_file.current_version)
            .copied()
            .unwrap_or(0),
        versions,
        kms,
        secrets_on_version,
        retention_days,
    })
}

/// KMS unwrap failure recorded for `key_path` (error class text only).
fn recorded_kms_error(key_path: &Path) -> Option<String> {
    let guard = master_key_cache().read().ok()?;
    guard
        .as_ref()?
        .get(key_path)
        .and_then(|entry| entry.last_kms_error.clone())
}

/// Cached key-status read (Req 5.1: served from a cache keyed on key-file
/// generation and config changes, not recomputed per request). A cache
/// hit requires both the key-file generation and `config_generation` to
/// match the cached snapshot. On a miss the caller-provided
/// `compute_counts` closure performs the (expensive) config enumeration
/// exactly once per key/config generation pair.
pub fn key_status_cached<F>(
    config_generation: u64,
    kms: KmsStatus,
    retention_days: u32,
    compute_counts: F,
) -> Result<KeyStatus, SecretError>
where
    F: FnOnce() -> BTreeMap<u32, u64>,
{
    let key_path = master_key_path()?;

    if let Some((_, status)) = cached_key_status(&key_path, config_generation) {
        return Ok(status);
    }

    // Load the key file so the cache entry (and its generation) exists,
    // then capture the generation the counts are computed against.
    load_or_create_master_key()?;
    let key_generation = master_key_cache()
        .read()
        .ok()
        .and_then(|guard| {
            guard
                .as_ref()?
                .get(&key_path)
                .map(|entry| entry.generation)
        })
        .ok_or(SecretError::DecryptFailed)?;

    let counts = compute_counts();
    let status = key_status(counts, kms, retention_days)?;
    // A rotation/prune that moved the generation while the counts were
    // computed discards the snapshot instead of caching a mixed view.
    store_cached_key_status(&key_path, key_generation, config_generation, status.clone());
    Ok(status)
}

pub fn encrypt_provider_secret_with_key(
    key: &[u8; KEY_SIZE],
    plaintext: &str,
) -> Result<String, SecretError> {
    encrypt_for_purpose_with_key(key, "provider_secret", plaintext)
}

pub fn decrypt_provider_secret_with_key(
    key: &[u8; KEY_SIZE],
    ciphertext: &str,
) -> Result<String, SecretError> {
    decrypt_for_purpose_with_key(key, "provider_secret", ciphertext)
}

pub fn encrypt_for_purpose_with_key(
    key: &[u8; KEY_SIZE],
    purpose: &str,
    plaintext: &str,
) -> Result<String, SecretError> {
    if !PURPOSES.contains(&purpose) {
        return Err(SecretError::InvalidEncryptedFormat);
    }
    if plaintext.len() > MAX_PAYLOAD_BYTES {
        return Err(SecretError::PayloadTooLarge);
    }

    let mut nonce_bytes = [0u8; NONCE_SIZE];
    SysRng
        .try_fill_bytes(&mut nonce_bytes)
        .map_err(|_| SecretError::RngUnavailable)?;
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let unbound = UnboundKey::new(&AES_256_GCM, key).map_err(|_| SecretError::EncryptFailed)?;
    let cipher = LessSafeKey::new(unbound);
    let mut in_out = plaintext.as_bytes().to_vec();

    cipher
        .seal_in_place_append_tag(
            nonce,
            Aad::from(aad_for_purpose(purpose).as_bytes()),
            &mut in_out,
        )
        .map_err(|_| SecretError::EncryptFailed)?;

    Ok(format!(
        "{}{}:{}:{}",
        ENCRYPTED_V2_PREFIX,
        purpose,
        STANDARD.encode(nonce_bytes),
        STANDARD.encode(in_out)
    ))
}

fn aad_for_purpose(purpose: &str) -> String {
    format!("enc-v2:{purpose}")
}

pub fn decrypt_for_purpose_with_key(
    key: &[u8; KEY_SIZE],
    purpose: &str,
    ciphertext: &str,
) -> Result<String, SecretError> {
    if !PURPOSES.contains(&purpose) {
        return Err(SecretError::InvalidEncryptedFormat);
    }

    if let Some(payload) = ciphertext.strip_prefix(ENCRYPTED_V2_PREFIX) {
        let mut parts = payload.split(':');
        let blob_purpose = parts.next().ok_or(SecretError::InvalidEncryptedFormat)?;
        let nonce_b64 = parts.next().ok_or(SecretError::InvalidEncryptedFormat)?;
        let ct_b64 = parts.next().ok_or(SecretError::InvalidEncryptedFormat)?;
        if parts.next().is_some() {
            return Err(SecretError::InvalidEncryptedFormat);
        }
        if blob_purpose != purpose {
            return Err(SecretError::InvalidEncryptedFormat);
        }

        let nonce_vec = decode_bounded(nonce_b64)?;
        if nonce_vec.len() != NONCE_SIZE {
            return Err(SecretError::InvalidEncryptedFormat);
        }
        let encrypted = decode_bounded(ct_b64)?;
        let aad = aad_for_purpose(purpose);
        return open_and_decode(key, &nonce_vec, &encrypted, aad.as_bytes());
    }

    // Legacy `enc-v1` blobs carry no purpose binding; empty AAD.
    let payload = ciphertext
        .strip_prefix(ENCRYPTED_PREFIX)
        .ok_or(SecretError::InvalidEncryptedFormat)?;
    let (nonce_b64, data_b64) = payload
        .split_once(':')
        .ok_or(SecretError::InvalidEncryptedFormat)?;

    let nonce_vec = decode_bounded(nonce_b64)?;
    if nonce_vec.len() != NONCE_SIZE {
        return Err(SecretError::InvalidEncryptedFormat);
    }
    let encrypted = decode_bounded(data_b64)?;
    open_and_decode(key, &nonce_vec, &encrypted, &[])
}

fn decode_bounded(encoded: &str) -> Result<Vec<u8>, SecretError> {
    if encoded.len() > MAX_ENCODED_PAYLOAD_BYTES {
        return Err(SecretError::PayloadTooLarge);
    }
    STANDARD
        .decode(encoded)
        .map_err(|_| SecretError::InvalidEncryptedFormat)
}

fn open_and_decode(
    key: &[u8; KEY_SIZE],
    nonce_vec: &[u8],
    encrypted: &[u8],
    aad: &[u8],
) -> Result<String, SecretError> {
    let mut nonce_bytes = [0u8; NONCE_SIZE];
    nonce_bytes.copy_from_slice(nonce_vec);
    let nonce = Nonce::assume_unique_for_key(nonce_bytes);
    let unbound = UnboundKey::new(&AES_256_GCM, key).map_err(|_| SecretError::DecryptFailed)?;
    let cipher = LessSafeKey::new(unbound);
    let mut in_out = encrypted.to_vec();
    let decrypted = cipher
        .open_in_place(nonce, Aad::from(aad), &mut in_out)
        .map_err(|_| SecretError::DecryptFailed)?;

    String::from_utf8(decrypted.to_vec()).map_err(|_| SecretError::DecryptFailed)
}
pub fn is_encrypted_secret(value: &str) -> bool {
    value.starts_with(ENCRYPTED_PREFIX) || value.starts_with(ENCRYPTED_V2_PREFIX)
}

pub fn looks_like_plaintext_secret(value: &str) -> bool {
    let trimmed = value.trim();
    if trimmed.is_empty() || is_encrypted_secret(trimmed) {
        return false;
    }

    // Check known secret prefixes FIRST (before env var check)
    // This ensures AWS keys like AKIAIOSFODNN7EXAMPLE are recognized as secrets
    // even though they look like env var references (all uppercase + digits)
    let known_prefixes = [
        "sk-", "sk-proj-", "nvapi-", "ghp_", "gho_", "gsk_", "xai-", "AIza", "Bearer ", "AKIA",
        "ASIA", "AIDA",
        "ABSK", // AWS access key IDs (permanent, temporary STS, IAM user, Bedrock)
    ];

    if known_prefixes
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
    {
        return true;
    }

    // After checking known prefixes, reject env var references
    if is_env_var_reference(trimmed) {
        return false;
    }

    let has_lowercase = trimmed.chars().any(|c| c.is_ascii_lowercase());
    let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
    let has_separator = trimmed.contains('-') || trimmed.contains('_');
    let long_enough = trimmed.len() >= 24;

    long_enough && has_lowercase && has_digit && has_separator
}

pub fn is_env_var_reference(value: &str) -> bool {
    let trimmed = value.trim();
    !trimmed.is_empty()
        && trimmed
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
        && trimmed
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase() || c == '_')
}

pub fn master_key_path() -> Result<PathBuf, SecretError> {
    Ok(storage_dir()?.join(MASTER_KEY_FILE))
}

/// Crate-visible shim for resolving the secrets directory path so other
/// modules (e.g. the Codex `InstructionsStore`) can colocate their on-disk
/// caches alongside the master key and OAuth token blob without exposing
/// the private `storage_dir()` helper.
pub(crate) fn storage_dir_path() -> Result<PathBuf, SecretError> {
    storage_dir()
}

/// Resolve the per-user secrets directory (colocated with the master key and
/// OAuth token store). Crate-visible so the Codex `InstructionsStore` can
/// colocate its disk cache with the OAuth blob (design §5).
///
/// Resolution order:
/// 1. `AI_GATEWAY_DATA_DIR` (explicit override; recommended for containers)
/// 2. `%APPDATA%/ai-gateway` (Windows)
/// 3. `$XDG_CONFIG_HOME/ai-gateway`
/// 4. `$HOME/.config/ai-gateway`
/// 5. `./.ai-gateway` relative to the current working directory (fallback so
/// headless/container environments without HOME never hard-fail)
///
/// Unit-test builds skip this resolution entirely and use
/// [`test_support::current_data_dir`].
pub(crate) fn storage_dir() -> Result<PathBuf, SecretError> {
    #[cfg(test)]
    {
        Ok(test_support::current_data_dir())
    }
    #[cfg(not(test))]
    {
        profile_storage_dir()
    }
}

#[cfg(not(test))]
fn profile_storage_dir() -> Result<PathBuf, SecretError> {
    let appdata = if cfg!(target_os = "windows") {
        std::env::var("APPDATA").ok()
    } else {
        None
    };

    let data_dir_override = std::env::var(DATA_DIR_ENV).ok();
    let xdg_config_home = std::env::var("XDG_CONFIG_HOME").ok();
    let home = std::env::var("HOME").ok();
    let current_dir = std::env::current_dir().ok();
    warn_if_cwd_fallback(
        &data_dir_override,
        &appdata,
        &xdg_config_home,
        &home,
        current_dir.as_ref(),
    );

    resolve_storage_dir(data_dir_override, appdata, xdg_config_home, home, current_dir)
}

/// Req 2.3 — when no known location resolves, the master key silently lands
/// in `./.ai-gateway` under the working directory. Acceptable for scratch
/// runs, surprising in production: call it out loudly and name the fix.
#[cfg(not(test))]
fn warn_if_cwd_fallback(
    data_dir_override: &Option<String>,
    appdata: &Option<String>,
    xdg_config_home: &Option<String>,
    home: &Option<String>,
    current_dir: Option<&PathBuf>,
) {
    use std::sync::Once;

    if current_dir.is_none() {
        return;
    }
    let is_set = |value: &Option<String>| value.as_deref().is_some_and(|v| !v.trim().is_empty());
    if !is_set(data_dir_override) && !is_set(appdata) && !is_set(xdg_config_home) && !is_set(home)
    {
        static WARNED: Once = Once::new();
        WARNED.call_once(|| {
            tracing::warn!(
                "No AI_GATEWAY_DATA_DIR, APPDATA, XDG_CONFIG_HOME or HOME is set; the master key and encrypted secrets fall back to ./.ai-gateway in the working directory, which may not persist or stay owner-only. Set AI_GATEWAY_DATA_DIR to a persistent owner-only location."
            );
        });
    }
}

/// Pure resolution of the secrets directory from candidate inputs. Separated
/// from environment lookups so the precedence rules are unit-testable.
fn resolve_storage_dir(
    data_dir_override: Option<String>,
    appdata: Option<String>,
    xdg_config_home: Option<String>,
    home: Option<String>,
    current_dir: Option<PathBuf>,
) -> Result<PathBuf, SecretError> {
    let is_set = |value: &str| !value.trim().is_empty();

    if let Some(dir) = data_dir_override.filter(|v| is_set(v)) {
        return Ok(PathBuf::from(dir));
    }

    if let Some(appdata) = appdata.filter(|v| is_set(v)) {
        return Ok(PathBuf::from(appdata).join(APP_DIR_NAME));
    }

    if let Some(xdg) = xdg_config_home.filter(|v| is_set(v)) {
        return Ok(PathBuf::from(xdg).join(APP_DIR_NAME));
    }

    if let Some(home) = home.filter(|v| is_set(v)) {
        return Ok(PathBuf::from(home).join(".config").join(APP_DIR_NAME));
    }

    // Final fallback: keep secrets next to the working directory so headless
    // and container deployments (no HOME/XDG/APPDATA) still function. Operators
    // should mount AI_GATEWAY_DATA_DIR for durable, owner-scoped storage.
    if let Some(cwd) = current_dir {
        return Ok(cwd.join(".ai-gateway"));
    }

    Err(SecretError::StorageDirectoryUnavailable)
}

fn read_master_key_file(path: &PathBuf) -> Result<LoadedKeyFile, SecretError> {
    let contents =
        fs::read_to_string(path).map_err(|e| SecretError::ReadMasterKey(e.to_string()))?;
    let trimmed = contents.trim();

    if let Some(json) = trimmed.strip_prefix(KEY_FILE_PREFIX) {
        return parse_versioned_key_file(path, json);
    }

    // Legacy single-key file: raw base64 of 32 bytes. Reads as version 1
    // in memory; the file itself is never rewritten on load (Req 7.1).
    let decoded = STANDARD
        .decode(trimmed)
        .map_err(|_| SecretError::InvalidMasterKey)?;

    if decoded.len() != KEY_SIZE {
        return Err(SecretError::InvalidMasterKey);
    }

    let mut key = [0u8; KEY_SIZE];
    key.copy_from_slice(&decoded);
    Ok(LoadedKeyFile {
        format: KeyFileFormat::Legacy,
        install_id: None,
        versions: HashMap::from([(1, key)]),
        created_at: HashMap::new(),
        retired_at: HashMap::new(),
        current_version: 1,
        wrapped: false,
        wrapped_retained: BTreeMap::new(),
    })
}

/// Parse the JSON body of an `obey-key-v1:` file. Any structural problem
/// is `KeyFileCorrupt` naming the path; the caller never overwrites the
/// file on the back of a parse failure.
fn parse_versioned_key_file(path: &PathBuf, json: &str) -> Result<LoadedKeyFile, SecretError> {
    let corrupt = || SecretError::KeyFileCorrupt(path.display().to_string());

    let body: KeyFileBody = serde_json::from_str(json).map_err(|_| corrupt())?;
    if body.versions.is_empty() {
        return Err(corrupt());
    }
    if body.install_id.trim().is_empty() {
        return Err(corrupt());
    }

    // A file is either all-`key` (local mode) or all-`wrapped` (KMS mode);
    // a mixed file is corrupt.
    let key_count = body.versions.iter().filter(|v| v.key.is_some()).count();
    let wrapped_count = body.versions.iter().filter(|v| v.wrapped.is_some()).count();
    if key_count != body.versions.len() && wrapped_count != body.versions.len() {
        return Err(corrupt());
    }
    if wrapped_count == body.versions.len() {
        // KMS mode: every version is a wrapped blob. The plaintext comes
        // from KMS (one bounded Decrypt per version at load — the design's
        // "one unwrap per process" is the common single-version case) and
        // is cached in memory only (Req 4.1). An all-`wrapped` file with
        // KMS disabled fails with an actionable error instead of silently
        // falling back to an unprotected local key (Req 4.4).
        return parse_wrapped_key_file(path, body);
    }

    let mut versions = HashMap::new();
    let mut created_at = HashMap::new();
    let mut retired_at = HashMap::new();
    let mut current_version = 0;
    for entry in body.versions {
        let Some(encoded) = entry.key.as_deref() else {
            return Err(corrupt());
        };
        let decoded = STANDARD.decode(encoded).map_err(|_| corrupt())?;
        if decoded.len() != KEY_SIZE {
            return Err(corrupt());
        }
        let mut key = [0u8; KEY_SIZE];
        key.copy_from_slice(&decoded);
        if versions.insert(entry.version, key).is_some() {
            return Err(corrupt());
        }
        created_at.insert(entry.version, entry.created_at);
        retired_at.insert(entry.version, entry.retired_at);
        if entry.retired_at.is_none() {
            // Exactly one version must be current; a second current
            // version makes the file ambiguous.
            if current_version != 0 {
                return Err(corrupt());
            }
            current_version = entry.version;
        }
    }
if current_version == 0 {
return Err(corrupt());
}

    Ok(LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some(body.install_id),
        versions,
        created_at,
        retired_at,
        current_version,
        wrapped: false,
        wrapped_retained: BTreeMap::new(),
    })
}

/// Load an all-`wrapped` (KMS mode) key file. Only the CURRENT version
/// is unwrapped eagerly (one bounded KMS `Decrypt` per process start —
/// Req 4.1); retired versions stay in wrapped form in
/// `wrapped_retained` and are unwrapped lazily on their first fallback
/// decrypt ([`unwrap_retained_version`]). The install identity inside
/// the file is part of the encryption context, so the backend is built
/// from it. Fails fast (`KmsWrappedButDisabled`) when KMS protection is
/// not enabled — no silent fallback to an unprotected local key
/// (Req 4.4). Plaintext material lives only in the returned (and then
/// cached) in-memory value.
fn parse_wrapped_key_file(path: &PathBuf, body: KeyFileBody) -> Result<LoadedKeyFile, SecretError> {
    let corrupt = || SecretError::KeyFileCorrupt(path.display().to_string());

    let Some(factory) = kms::configured_factory() else {
        return Err(SecretError::KmsWrappedButDisabled);
    };
    let backend = factory(&body.install_id)?;

    let mut versions = HashMap::new();
    let mut wrapped_retained = BTreeMap::new();
    let mut created_at = HashMap::new();
    let mut retired_at = HashMap::new();
    let mut current_version = 0;
    for entry in body.versions {
        let Some(encoded) = entry.wrapped.as_deref() else {
            return Err(corrupt());
        };
        let decoded = STANDARD.decode(encoded).map_err(|_| corrupt())?;
        created_at.insert(entry.version, entry.created_at);
        retired_at.insert(entry.version, entry.retired_at);
        if entry.retired_at.is_none() {
            // Exactly one version must be current; a second current
            // version makes the file ambiguous.
            if current_version != 0 {
                return Err(corrupt());
            }
            current_version = entry.version;
            // Eager unwrap: exactly one KMS Decrypt per process start.
            let key_bytes = backend.unwrap(&decoded)?;
            if key_bytes.len() != KEY_SIZE {
                return Err(corrupt());
            }
            let mut key = [0u8; KEY_SIZE];
            key.copy_from_slice(&key_bytes);
            versions.insert(entry.version, key);
        } else {
            // Retained versions stay wrapped until first use.
            if wrapped_retained.insert(entry.version, decoded).is_some() {
                return Err(corrupt());
            }
        }
    }
    if current_version == 0 {
        return Err(corrupt());
    }

    Ok(LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some(body.install_id),
        versions,
        created_at,
        retired_at,
        current_version,
        wrapped: true,
        wrapped_retained,
    })
}

/// Serialize a key file to its single-line on-disk representation.
/// A file loaded from wrapped (KMS mode) form is re-wrapped through the
/// configured KMS backend so a rotation append or prune never downgrades
/// the at-rest protection to plaintext keys (Req 4.4). Retired versions
/// still in wrapped form (`wrapped_retained`) are republished verbatim —
/// they were never unwrapped in this process, so no extra KMS call is
/// needed to keep them decryptable.
fn encode_key_file(key_file: &LoadedKeyFile) -> Result<String, SecretError> {
    let mut versions: Vec<u32> = key_file
        .versions
        .keys()
        .chain(key_file.wrapped_retained.keys())
        .copied()
        .collect();
    versions.sort_unstable();
    versions.dedup();

    let backend: Option<Arc<dyn KmsBackend>> = if key_file.wrapped {
        let factory = kms::configured_factory().ok_or(SecretError::KmsWrappedButDisabled)?;
        let install_id = key_file.install_id.clone().unwrap_or_default();
        Some(factory(&install_id)?)
    } else {
        None
    };

    let body = KeyFileBody {
        install_id: key_file.install_id.clone().unwrap_or_default(),
        versions: versions
            .into_iter()
            .map(|version| {
                let (encoded_key, encoded_wrapped) = if let Some(key) =
                    key_file.versions.get(&version)
                {
                    match &backend {
                        Some(backend) => (None, Some(STANDARD.encode(backend.wrap(key)?))),
                        None => (Some(STANDARD.encode(key)), None),
                    }
                } else if let Some(wrapped) = key_file.wrapped_retained.get(&version) {
                    // Never-unwrapped retired version: keep the stored
                    // ciphertext blob exactly as loaded.
                    (None, Some(STANDARD.encode(wrapped)))
                } else {
                    return Err(SecretError::KeyFileCorrupt(
                        "missing key version during re-wrap".to_string(),
                    ));
                };
                Ok(KeyVersionFile {
                    version,
                    created_at: key_file.created_at.get(&version).copied().unwrap_or(0),
                    retired_at: key_file.retired_at.get(&version).copied().flatten(),
                    key: encoded_key,
                    wrapped: encoded_wrapped,
                })
            })
            .collect::<Result<Vec<KeyVersionFile>, SecretError>>()?,
    };

    let json = serde_json::to_string(&body)
        .map_err(|e| SecretError::WriteMasterKey(e.to_string()))?;
    Ok(format!("{KEY_FILE_PREFIX}{json}"))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

fn generate_install_id() -> Result<String, SecretError> {
    let mut bytes = [0u8; INSTALL_ID_SIZE];
    SysRng
        .try_fill_bytes(&mut bytes)
        .map_err(|_| SecretError::RngUnavailable)?;
    Ok(STANDARD.encode(bytes))
}

/// Whether a KMS backend factory is armed, gating the wrapped-file
/// adoption on append and fresh-install creation. In unit-test builds a
/// factory armed by a concurrent factory-mutating test (identified by
/// the shared factory test lock) is ignored so it cannot leak into an
/// unrelated test's key file; production reads the factory directly.
fn kms_factory_armed() -> bool {
    if kms::configured_factory().is_none() {
        return false;
    }
    #[cfg(test)]
    {
        test_support::try_kms_factory_test_lock().is_some()
    }
    #[cfg(not(test))]
    {
        true
    }
}

/// Restrict `path` to owner-only read/write (`0600`) on Unix; on Windows an
/// owner-restrictive DACL is applied via `icacls`, or a specific warning
/// naming the path and the exposure is logged when that is not possible.
///
/// Shared across `secrets` (master key) and `oauth::store` (encrypted token
/// blob) so both at-rest artifacts land with the same hardened permissions.
#[cfg(unix)]
pub(crate) fn set_owner_only_permissions(path: &PathBuf) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let permissions = PermissionsExt::from_mode(0o600);
    fs::set_permissions(path, permissions)
}

#[cfg(windows)]
pub(crate) fn set_owner_only_permissions(path: &PathBuf) -> std::io::Result<()> {
    // Owner-restrictive DACL: grant the current user explicit R/W first
    // (never locks the owner out), then drop inherited ACEs so other local
    // users lose access. `icacls` ships with every Windows install; no new
    // dependency is needed for ACL writes.
 let user = std::env::var("USERNAME").unwrap_or_default();
 // Absolute path only: never resolve `icacls` via PATH, where a planted
 // binary could run instead of the Windows tool.
 let icacls = std::env::var("SystemRoot")
 .map(|root| PathBuf::from(root).join("System32").join("icacls.exe"))
 .unwrap_or_else(|_| PathBuf::from(r"C:\Windows\System32\icacls.exe"));
 let apply = |args: &[&str]| -> bool {
 std::process::Command::new(&icacls)
            .arg(path)
            .args(args)
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    };

    let grant = format!("{user}:(R,W)");
    if user.is_empty() || !apply(&["/grant:r", &grant]) || !apply(&["/inheritance:r"]) {
        warn_owner_acl_not_applied(path);
    }
    Ok(())
}

#[cfg(windows)]
fn warn_owner_acl_not_applied(path: &PathBuf) {
    tracing::warn!(
        path = %path.display(),
        "Could not apply an owner-only ACL; the file may be readable by other local users on this machine. Restrict it manually with icacls or point AI_GATEWAY_DATA_DIR at an owner-only directory."
    );
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn set_owner_only_permissions(_path: &PathBuf) -> std::io::Result<()> {
    Ok(())
}

/// Secrets-directory isolation for unit tests.
///
/// In `cfg(test)` builds [`storage_dir`] never reads `AI_GATEWAY_DATA_DIR`
/// or the user profile, so no test touches the operator's real master key
/// or OAuth sessions, and no test mutates the process-global environment
/// (parallel tests used to repoint `AI_GATEWAY_DATA_DIR` under each other,
/// which surfaced as `DecryptFailed` and lost Copilot sessions).
///
/// Every test shares [`shared_data_dir`]; credential files inside it need
/// unique names. A test that persists to a fixed default path (e.g.
/// `oauth_tokens.enc`, which every `GatewayServer::new` loads) takes a
/// private directory with [`scoped_data_dir`] instead.
#[cfg(test)]
pub(crate) mod test_support {
    use super::{
        encode_key_file, generate_install_id, master_key_cache, unix_now, KeyFileFormat,
        LoadedKeyFile, KEY_SIZE, MASTER_KEY_FILE,
    };
    use crate::secrets::SysRng;
    use rand::TryRng;
    use std::collections::{BTreeMap, HashMap};
    use std::cell::RefCell;
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;

    thread_local! {
        static SCOPED_DIR: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
    }

    /// Directory [`super::storage_dir`] resolves to on the calling thread.
    pub(crate) fn current_data_dir() -> PathBuf {
        SCOPED_DIR
            .with(|scoped| scoped.borrow().clone())
            .unwrap_or_else(|| shared_data_dir().to_path_buf())
    }

    /// Process-wide temporary secrets directory used by every unit test.
    pub(crate) fn shared_data_dir() -> &'static Path {
        static DIR: OnceLock<PathBuf> = OnceLock::new();
        DIR.get_or_init(new_data_dir)
    }

/// Clear the process-wide master-key cache so a test that swapped the
/// data directory loads the key for its own directory.
pub(crate) fn reset_master_key_cache() {
if let Ok(mut guard) = master_key_cache().write() {
*guard = None;
}
}

/// Serializes tests that mutate process-wide KMS state (the factory cell
/// installed by `secrets::kms`): the parent loader tests and the kms
/// module's own tests share one lock so a factory installed by one test
/// is never observed by another.
pub(crate) fn kms_factory_test_lock() -> std::sync::MutexGuard<'static, ()> {
    kms_factory_lock_cell()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Non-blocking variant of [`kms_factory_test_lock`]: `None` while a
/// factory-mutating test holds the lock. The KMS-mode adoption reads
/// (append, fresh-install creation) use it so a factory armed by an
/// unrelated concurrent test is never adopted mid-operation.
pub(crate) fn try_kms_factory_test_lock() -> Option<std::sync::MutexGuard<'static, ()>> {
    match kms_factory_lock_cell().try_lock() {
        Ok(guard) => Some(guard),
        Err(std::sync::TryLockError::Poisoned(poisoned)) => Some(poisoned.into_inner()),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The single lock cell behind both factory test-lock entry points.
fn kms_factory_lock_cell() -> &'static std::sync::Mutex<()> {
    static LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
}

    /// Install the in-memory fake KMS factory (tests only) so wrap/unwrap
    /// round-trips without AWS. Callers MUST hold [`kms_factory_test_lock`]
    /// and clear the factory (`configure_from_config(&KmsConfig::default())`)
    /// when done; see the kms module tests for the pattern.
    pub(crate) fn install_fake_kms_factory() {
        let store = std::sync::Arc::new(super::kms::test_support::FakeKmsStore::new());
        super::kms::set_factory(Some(super::kms::test_support::FakeKms::factory(
            "alias/obey-test-master",
            store,
        )));
    }

/// Kept (never deleted) temp dir with its master key already created:
/// `load_or_create_master_key` is check-then-create, so concurrent first
/// users would otherwise race and encrypt under different keys. The
/// fixture key is always written in plaintext (local) form, constructed
/// directly (not through the ambient creation path): a KMS factory armed
/// by an unrelated test must never leak into every fixture directory,
/// and this thread must never mutate the process-wide factory cell.
fn new_data_dir() -> PathBuf {
    let dir = tempfile::Builder::new()
        .prefix("obey-test-secrets-")
        .tempdir()
        .expect("create test secrets dir")
        .keep();

    let mut key = [0u8; KEY_SIZE];
    SysRng
        .try_fill_bytes(&mut key)
        .expect("fixture key entropy");
    let key_file = LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some(generate_install_id().expect("fixture install id")),
        versions: HashMap::from([(1, key)]),
        created_at: HashMap::from([(1, unix_now())]),
        retired_at: HashMap::from([(1, None)]),
        current_version: 1,
        wrapped: false,
        wrapped_retained: BTreeMap::new(),
    };
    let encoded = encode_key_file(&key_file).expect("encode fixture key file");
    std::fs::write(dir.join(MASTER_KEY_FILE), encoded).expect("write fixture key file");
    dir
}

    /// Private secrets directory for the current thread until the guard
    /// drops. Covers a `#[tokio::test]` body, whose default current-thread
    /// runtime also runs every task it spawns on this thread; work moved to
    /// other threads (`spawn_blocking`, multi-thread runtimes) still sees
    /// [`shared_data_dir`].
    pub(crate) fn scoped_data_dir() -> ScopedDataDir {
        reset_master_key_cache();
        let dir = new_data_dir();
        let previous = SCOPED_DIR.with(|scoped| scoped.replace(Some(dir.clone())));
        ScopedDataDir { dir, previous }
    }

    pub(crate) struct ScopedDataDir {
        dir: PathBuf,
        previous: Option<PathBuf>,
    }

    impl ScopedDataDir {
        pub(crate) fn path(&self) -> &Path {
            &self.dir
        }
    }

    impl Drop for ScopedDataDir {
        fn drop(&mut self) {
            let previous = self.previous.take();
            SCOPED_DIR.with(|scoped| *scoped.borrow_mut() = previous);
            reset_master_key_cache();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Test helper: read the current key of a key file (any format).
    fn read_current_key(path: &PathBuf) -> Result<[u8; KEY_SIZE], SecretError> {
        read_master_key_file(path).map(|key_file| key_file.current_key())
    }

/// Test helper: a single-version versioned key file for `key`.
fn test_key_file(key: [u8; KEY_SIZE]) -> LoadedKeyFile {
    LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some("test-install".to_string()),
        versions: HashMap::from([(1, key)]),
        created_at: HashMap::from([(1, unix_now())]),
        retired_at: HashMap::from([(1, None)]),
        current_version: 1,
        wrapped: false,
        wrapped_retained: BTreeMap::new(),
    }
}

    #[test]
    fn test_encrypt_decrypt_round_trip() {
        let key = [7u8; KEY_SIZE];
        let plaintext = "sk-test-secret-1234567890";

        let encrypted = encrypt_provider_secret_with_key(&key, plaintext).unwrap();
        assert!(is_encrypted_secret(&encrypted));

        let decrypted = decrypt_provider_secret_with_key(&key, &encrypted).unwrap();
        assert_eq!(decrypted, plaintext);
    }

    #[test]
    fn test_encrypt_writes_enc_v2_envelope() {
        let key = [7u8; KEY_SIZE];
        let encrypted = encrypt_provider_secret_with_key(&key, "provider-secret").unwrap();
        assert!(encrypted.starts_with("enc-v2:provider_secret:"));
        assert!(is_encrypted_secret(&encrypted));
    }

    #[test]
    fn test_legacy_enc_v1_blob_still_decrypts() {
        let key = [7u8; KEY_SIZE];
        let nonce_bytes = [3u8; NONCE_SIZE];
        let unbound = UnboundKey::new(&AES_256_GCM, &key).unwrap();
        let cipher = LessSafeKey::new(unbound);
        let mut in_out = b"legacy-secret".to_vec();
        cipher
            .seal_in_place_append_tag(Nonce::assume_unique_for_key(nonce_bytes), Aad::empty(), &mut in_out)
            .unwrap();
        let legacy = format!(
            "enc-v1:{}:{}",
            STANDARD.encode(nonce_bytes),
            STANDARD.encode(&in_out)
        );

        assert_eq!(
            decrypt_provider_secret_with_key(&key, &legacy).unwrap(),
            "legacy-secret"
        );
        assert!(decrypt_for_purpose_with_key(&key, "oauth_token", &legacy).is_ok());
    }

    #[test]
    fn test_purpose_mismatch_rejected() {
        let key = [7u8; KEY_SIZE];
        let encrypted = encrypt_for_purpose_with_key(&key, "oauth_token", "token-value").unwrap();
        let err = decrypt_for_purpose_with_key(&key, "virtual_key", &encrypted).unwrap_err();
        assert!(matches!(err, SecretError::InvalidEncryptedFormat));
    }

    #[test]
    fn test_unknown_purpose_rejected() {
        let key = [7u8; KEY_SIZE];
        let err = encrypt_for_purpose_with_key(&key, "not_a_purpose", "value").unwrap_err();
        assert!(matches!(err, SecretError::InvalidEncryptedFormat));
        let err = decrypt_for_purpose_with_key(&key, "not_a_purpose", "enc-v2:x:y:z").unwrap_err();
        assert!(matches!(err, SecretError::InvalidEncryptedFormat));
    }

    #[test]
    fn test_nonce_unique_assert() {
        let key = [7u8; KEY_SIZE];
        let plaintext = "same-plaintext-encrypted-twice";
        let first = encrypt_for_purpose_with_key(&key, "provider_secret", plaintext).unwrap();
        let second = encrypt_for_purpose_with_key(&key, "provider_secret", plaintext).unwrap();
        assert_ne!(first, second);

        let nonce_of = |blob: &str| blob.split(':').nth(2).expect("nonce field").to_string();
        assert_ne!(nonce_of(&first), nonce_of(&second));
        assert_eq!(
            decrypt_for_purpose_with_key(&key, "provider_secret", &first).unwrap(),
            plaintext
        );
    }

    #[test]
    fn test_oversized_ciphertext_rejected_before_decode() {
        let key = [7u8; KEY_SIZE];
        let mut huge = String::from("enc-v2:provider_secret:");
        huge.push_str(&STANDARD.encode([0u8; NONCE_SIZE]));
        huge.push(':');
        huge.push_str(&"B".repeat(MAX_ENCODED_PAYLOAD_BYTES + 1));
        let err = decrypt_provider_secret_with_key(&key, &huge).unwrap_err();
        assert!(matches!(err, SecretError::PayloadTooLarge));
    }

    #[test]
    fn test_oversized_plaintext_rejected_on_encrypt() {
        let key = [7u8; KEY_SIZE];
        let err = encrypt_provider_secret_with_key(&key, &"x".repeat(MAX_PAYLOAD_BYTES + 1))
            .unwrap_err();
        assert!(matches!(err, SecretError::PayloadTooLarge));
    }

    #[test]
    fn test_max_size_payload_round_trips() {
        let key = [7u8; KEY_SIZE];
        let plaintext = "x".repeat(MAX_PAYLOAD_BYTES);
        let encrypted = encrypt_provider_secret_with_key(&key, &plaintext).unwrap();
        assert_eq!(
            decrypt_provider_secret_with_key(&key, &encrypted).unwrap(),
            plaintext
        );
    }

    #[test]
    fn test_concurrent_master_key_creation_converges() {
        let dir = tempfile::tempdir().unwrap();
        let key_path = dir.path().join(MASTER_KEY_FILE);
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let key_path = key_path.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    load_or_create_master_key_at(&key_path).unwrap()
                })
            })
            .collect();

        let results: Vec<_> = handles.into_iter().map(|handle| handle.join().unwrap()).collect();
        let winner = results[0].0;
        assert!(results.iter().all(|(key, _)| *key == winner));
        assert_eq!(
            results
                .iter()
                .filter(|(_, status)| *status == MasterKeyStatus::Fresh)
                .count(),
            1
        );
        assert_eq!(read_current_key(&key_path).unwrap(), winner);

 let entries: Vec<_> = std::fs::read_dir(dir.path())
 .unwrap()
 .map(|entry| entry.unwrap().file_name())
 .collect();
 assert_eq!(entries.len(), 1, "no temp files may be left behind");
 }

 /// No-clobber guarantee of the hard-link-less fallback: a key another
 /// process published before the claim can never be replaced — late
 /// creators see the exclusive claim fail and adopt the winner's key.
 #[test]
 fn test_publish_master_key_never_clobbers_concurrent_winner() {
 let dir = tempfile::tempdir().unwrap();
 let key_path = dir.path().join(MASTER_KEY_FILE);

 // Simulate the race: a "winner" key lands after this process passed
 // its existence check, then this process tries to publish over it.
 let winner_key = [9u8; KEY_SIZE];
 std::fs::write(&key_path, STANDARD.encode(winner_key)).unwrap();

    let local_key = [4u8; KEY_SIZE];
    let temp_path = dir.path().join(format!("{MASTER_KEY_FILE}.race.tmp"));
    std::fs::write(&temp_path, STANDARD.encode(local_key)).unwrap();

    let (adopted, status) =
        create_new_publish(&temp_path, &key_path, test_key_file(local_key)).unwrap();

    assert_eq!(
        adopted.current_key(),
        winner_key,
        "the concurrently published key must always win"
    );
    assert_eq!(status, MasterKeyStatus::Existing);
    assert_eq!(read_current_key(&key_path).unwrap(), winner_key);
    assert!(!temp_path.exists(), "temp file must be cleaned up");
}

/// The same fallback, uncontended: the creator's own key is published
/// and reported Fresh.
#[test]
fn test_publish_master_key_fallback_uncontended_is_fresh() {
    let dir = tempfile::tempdir().unwrap();
    let key_path = dir.path().join(MASTER_KEY_FILE);

    let local_key = [5u8; KEY_SIZE];
    let temp_path = dir.path().join(format!("{MASTER_KEY_FILE}.solo.tmp"));
    std::fs::write(&temp_path, STANDARD.encode(local_key)).unwrap();

    let (published, status) =
        create_new_publish(&temp_path, &key_path, test_key_file(local_key)).unwrap();

    assert_eq!(published.current_key(), local_key);
    assert_eq!(status, MasterKeyStatus::Fresh);
    assert_eq!(read_current_key(&key_path).unwrap(), local_key);
    assert!(!temp_path.exists(), "temp file must be cleaned up");
}

 /// Stale `master.key.<pid>.<rand>.tmp` files left by a crashed creator
 /// are removed at the start of the creation path.
 #[test]
 fn test_stale_temp_files_removed_on_creation() {
 let dir = tempfile::tempdir().unwrap();
 let key_path = dir.path().join(MASTER_KEY_FILE);
 let stale = dir.path().join(format!("{MASTER_KEY_FILE}.4242.1234567890.tmp"));
 let unrelated = dir.path().join("keep.txt");
 std::fs::write(&stale, b"leftover").unwrap();
 std::fs::write(&unrelated, b"keep").unwrap();

 let (key, status) = load_or_create_master_key_at(&key_path).unwrap();

 assert_eq!(status, MasterKeyStatus::Fresh);
 assert_eq!(read_current_key(&key_path).unwrap(), key);
 assert!(!stale.exists(), "stale temp file must be removed");
 assert!(unrelated.exists(), "unrelated files must be untouched");
 }

    #[test]
    fn test_master_key_cached_after_first_load() {
        let scoped = test_support::scoped_data_dir();
        let key = load_or_create_master_key().unwrap();
        assert_eq!(load_or_create_master_key().unwrap(), key);

        let key_path = master_key_path().unwrap();
        std::fs::remove_file(&key_path).unwrap();
        assert_eq!(
            load_or_create_master_key().unwrap(),
            key,
            "hot path must serve the cached key"
        );
        assert!(!key_path.exists(), "hot path must not recreate the key file");
        assert_eq!(master_key_status().unwrap(), MasterKeyStatus::Existing);
        drop(scoped);
    }

    #[test]
    fn test_detect_env_var_reference() {
        assert!(is_env_var_reference("OPENAI_API_KEY"));
        assert!(is_env_var_reference("_LOCAL_SECRET_1"));
        assert!(!is_env_var_reference("sk-test-123"));
        assert!(!is_env_var_reference("OpenAiKey"));
    }

    #[test]
    fn test_detect_plaintext_secret() {
        assert!(looks_like_plaintext_secret("sk-test-12345678901234567890"));
        assert!(looks_like_plaintext_secret(
            "nvapi-1234567890abcdefghijklmnop"
        ));
        assert!(!looks_like_plaintext_secret("OPENAI_API_KEY"));
        assert!(!looks_like_plaintext_secret("enc-v1:abc:def"));
        assert!(!looks_like_plaintext_secret(
            "enc-v2:provider_secret:abc:def"
        ));
    }

    #[test]
    fn test_detect_aws_access_key_as_plaintext() {
        // AWS permanent access key (starts with AKIA)
        assert!(looks_like_plaintext_secret("AKIAIOSFODNN7EXAMPLE"));
        // AWS temporary STS credentials (starts with ASIA)
        assert!(looks_like_plaintext_secret("ASIAIOSFODNN7EXAMPLE"));
        // AWS IAM user key (starts with AIDA)
        assert!(looks_like_plaintext_secret("AIDAIOSFODNN7EXAMPLE"));
        // AWS Bedrock API key (starts with ABSK)
        assert!(looks_like_plaintext_secret("ABSKIOSFODNN7EXAMPLE"));
    }

    #[test]
    fn test_reject_invalid_encrypted_format() {
        let key = [9u8; KEY_SIZE];
        let err = decrypt_provider_secret_with_key(&key, "bad-value").unwrap_err();
        assert!(matches!(err, SecretError::InvalidEncryptedFormat));
    }

    #[test]
    fn test_resolve_storage_dir_prefers_explicit_override() {
        let dir = resolve_storage_dir(
            Some("/data/secrets".to_string()),
            Some("C:/AppData".to_string()),
            Some("/xdg".to_string()),
            Some("/home/user".to_string()),
            Some(PathBuf::from("/cwd")),
        )
        .unwrap();
        assert_eq!(dir, PathBuf::from("/data/secrets"));
    }

    #[test]
    fn test_resolve_storage_dir_falls_back_to_cwd_when_env_unset() {
        // Reproduces the Docker case: no APPDATA/XDG/HOME set.
        let dir = resolve_storage_dir(None, None, None, None, Some(PathBuf::from("/app"))).unwrap();
        assert_eq!(dir, PathBuf::from("/app").join(".ai-gateway"));
    }

    #[test]
    fn test_resolve_storage_dir_ignores_blank_values() {
        let dir = resolve_storage_dir(
            Some(" ".to_string()),
            None,
            Some(String::new()),
            Some("/home/user".to_string()),
            Some(PathBuf::from("/cwd")),
        )
        .unwrap();
        assert_eq!(
            dir,
            PathBuf::from("/home/user")
                .join(".config")
                .join(APP_DIR_NAME)
        );
    }

#[test]
fn test_resolve_storage_dir_unavailable_without_any_source() {
    let err = resolve_storage_dir(None, None, None, None, None).unwrap_err();
    assert!(matches!(err, SecretError::StorageDirectoryUnavailable));
}

/// A legacy raw-base64 key file reads as version 1 and is NOT rewritten on
/// load (Req 7.1): the file bytes stay byte-identical.
#[test]
fn test_legacy_key_file_reads_as_version_1_without_rewrite() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    let legacy_key = [42u8; KEY_SIZE];
    std::fs::write(&key_path, STANDARD.encode(legacy_key)).unwrap();
    let bytes_before = std::fs::read(&key_path).unwrap();

    let (key, status) = load_or_create_master_key_with_status().unwrap();
    assert_eq!(key, legacy_key);
    assert_eq!(status, MasterKeyStatus::Existing);
    assert_eq!(current_key_version().unwrap(), 1);

    let bytes_after = std::fs::read(&key_path).unwrap();
    assert_eq!(
        bytes_before, bytes_after,
        "legacy key file must not be rewritten on startup"
    );
    let _ = key_path;
    drop(scoped);
}

/// New installs write the `obey-key-v1:` multi-version format and
/// round-trip: write → cache reset → reload → decrypt with the reloaded
/// current version.
#[test]
fn test_versioned_key_file_round_trip() {
    let scoped = test_support::scoped_data_dir();
    let key = load_or_create_master_key().unwrap();
    let key_path = master_key_path().unwrap();

    let contents = std::fs::read_to_string(&key_path).unwrap();
    assert!(
        contents.starts_with(KEY_FILE_PREFIX),
        "new installs must write the versioned format"
    );
    assert!(!contents.contains('\n'), "key file must be a single line");

    let encrypted = encrypt_provider_secret("round-trip-secret").unwrap();

    test_support::reset_master_key_cache();
    let reloaded = load_or_create_master_key().unwrap();
    assert_eq!(reloaded, key);
    assert_eq!(decrypt_provider_secret(&encrypted).unwrap(), "round-trip-secret");
    drop(scoped);
}

/// Decrypt fallback order (Req 1.3): with v2 current and v1 retained, a
/// v1 ciphertext still decrypts; a blob no version can open stays the
/// existing `DecryptFailed`.
#[test]
fn test_decrypt_falls_back_to_retained_versions() {
    let scoped = test_support::scoped_data_dir();
    let v1 = load_or_create_master_key().unwrap();
    let v1_ciphertext = encrypt_provider_secret("encrypted-under-v1").unwrap();

    let (v2, new_key) = append_new_version().unwrap();
    assert_eq!(v2, 2);
    assert_eq!(current_key_version().unwrap(), 2);
    assert_ne!(new_key, v1);

    // Retained v1 ciphertext decrypts through the fallback.
    assert_eq!(
        decrypt_provider_secret(&v1_ciphertext).unwrap(),
        "encrypted-under-v1"
    );

    // New encryptions use the current version and also decrypt.
    let v2_ciphertext = encrypt_provider_secret("encrypted-under-v2").unwrap();
    assert_eq!(
        decrypt_provider_secret(&v2_ciphertext).unwrap(),
        "encrypted-under-v2"
    );

    // A blob no retained version can open keeps the existing error class.
    let outsider = encrypt_provider_secret_with_key(&[99u8; KEY_SIZE], "outsider").unwrap();
    assert!(matches!(
        decrypt_provider_secret(&outsider).unwrap_err(),
        SecretError::DecryptFailed
    ));
    drop(scoped);
}

/// A key file mixing `key` and `wrapped` versions is rejected as corrupt
/// and is never overwritten.
#[test]
fn test_mixed_key_and_wrapped_file_rejected() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    let mixed = format!(
        "{KEY_FILE_PREFIX}{}",
        serde_json::json!({
            "install_id": STANDARD.encode([7u8; 16]),
            "versions": [
                {"version": 1, "created_at": 100, "retired_at": 200, "key": STANDARD.encode([1u8; 32])},
                {"version": 2, "created_at": 200, "retired_at": null, "wrapped": STANDARD.encode([2u8; 32])}
            ]
        })
    );
    std::fs::write(&key_path, &mixed).unwrap();
    let bytes_before = std::fs::read(&key_path).unwrap();

    let err = load_or_create_master_key().unwrap_err();
    assert!(matches!(err, SecretError::KeyFileCorrupt(_)));
    assert!(
        err.to_string().contains(&key_path.display().to_string()),
        "corrupt-file error must name the path"
    );

    assert_eq!(
        std::fs::read(&key_path).unwrap(),
        bytes_before,
        "a corrupt key file must never be overwritten"
    );
    drop(scoped);
}

/// An unparseable `obey-key-v1:` file fails with `KeyFileCorrupt` and is
/// left untouched.
#[test]
fn test_corrupt_versioned_file_refused_not_overwritten() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    std::fs::write(&key_path, format!("{KEY_FILE_PREFIX}not-json")).unwrap();
    let bytes_before = std::fs::read(&key_path).unwrap();

    let err = load_or_create_master_key().unwrap_err();
    assert!(matches!(err, SecretError::KeyFileCorrupt(_)));
    assert_eq!(std::fs::read(&key_path).unwrap(), bytes_before);
    drop(scoped);
}

/// First append on a legacy install converts the file in place: legacy
/// material becomes version 1 inside the new versioned file, no sidecar
/// file is written, and old v1 ciphertext still decrypts (Req 3.4).
#[test]
fn test_first_append_on_legacy_converts_in_place() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    let legacy_key = [11u8; KEY_SIZE];
    std::fs::write(&key_path, STANDARD.encode(legacy_key)).unwrap();
    let legacy_ciphertext =
        encrypt_provider_secret_with_key(&legacy_key, "legacy-era-secret").unwrap();

    let (version, new_key) = append_new_version().unwrap();
    assert_eq!(version, 2);
    assert_ne!(new_key, legacy_key);

    // Same single file, now versioned; no sidecar copy anywhere.
    let contents = std::fs::read_to_string(&key_path).unwrap();
    assert!(contents.starts_with(KEY_FILE_PREFIX));
    let key_dir = key_path.parent().unwrap();
    let entries: Vec<_> = std::fs::read_dir(key_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        entries,
        vec![MASTER_KEY_FILE.to_string()],
        "no sidecar files may be written"
    );

    // The legacy material is retained as version 1 and still decrypts.
    let key_file = read_master_key_file(&key_path).unwrap();
    assert_eq!(key_file.format, KeyFileFormat::Versioned);
    assert_eq!(key_file.versions.get(&1), Some(&legacy_key));
    assert_eq!(key_file.current_version, 2);
    assert_eq!(
        decrypt_provider_secret(&legacy_ciphertext).unwrap(),
        "legacy-era-secret"
    );
    drop(scoped);
}

/// Prune removes retired versions older than the retention window unless
/// their version count is nonzero (stale-ciphertext skip, Req 3.3).
#[test]
fn test_prune_expired_versions_skips_counted() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    load_or_create_master_key().unwrap();
    append_new_version().unwrap();
    append_new_version().unwrap();
    assert_eq!(current_key_version().unwrap(), 3);

    // Age out every retired version on disk.
    let mut key_file = read_master_key_file(&key_path).unwrap();
    for retired in key_file.retired_at.values_mut().flatten() {
        *retired = unix_now().saturating_sub(40 * 86_400);
    }
    let encoded = encode_key_file(&key_file).unwrap();
    publish_key_file_replace(&key_path, &encoded).unwrap();
    replace_cached_master_key_file(&key_path, Arc::new(key_file.clone()));

    // v1 still protects a ciphertext, so only v2 is pruned.
    let counts = BTreeMap::from([(1u32, 3u64)]);
    let pruned = prune_expired_versions(30, &counts).unwrap();
    assert_eq!(pruned, vec![2]);

    let after = read_master_key_file(&key_path).unwrap();
    assert!(after.versions.contains_key(&1), "counted version must be kept");
    assert!(!after.versions.contains_key(&2), "stale version must be pruned");
    assert!(after.versions.contains_key(&3), "current version is never pruned");

    // Nothing left to prune: no-op returns an empty list.
    assert!(prune_expired_versions(30, &counts).unwrap().is_empty());
    drop(scoped);
}

/// The public prune never waits behind a rotation: when the per-path
/// lock is held (as a rotation or migration would hold it), the prune is
/// skipped entirely and the key file is left untouched.
#[test]
fn test_prune_skips_when_rotation_lock_held() {
    // Serialized with every other cache-resetting secrets test: the
    // scoped_data_dir cache reset races parallel prune tests otherwise.
    let _factory_lock = test_support::kms_factory_test_lock();
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    load_or_create_master_key().unwrap();
    append_new_version().unwrap();

    let mut key_file = read_master_key_file(&key_path).unwrap();
    for retired in key_file.retired_at.values_mut().flatten() {
        *retired = unix_now().saturating_sub(40 * 86_400);
    }
    let encoded = encode_key_file(&key_file).unwrap();
    publish_key_file_replace(&key_path, &encoded).unwrap();
    replace_cached_master_key_file(&key_path, Arc::new(key_file));
    let bytes_before = std::fs::read(&key_path).unwrap();

    // Hold the rotation lock like a concurrent rotation would.
    let lock = rotation_lock(&key_path).expect("rotation lock after load");
    let held = lock.try_lock_owned().expect("lock is free");

    let pruned = prune_expired_versions(30, &BTreeMap::new()).unwrap();
    assert!(pruned.is_empty(), "prune must be skipped while the lock is held");
    assert_eq!(
        std::fs::read(&key_path).unwrap(),
        bytes_before,
        "skipped prune must not touch the file"
    );

    // The lock-free body prunes normally for a lock-holding caller.
    let pruned = prune_expired_versions_holding_lock(30, &BTreeMap::new()).unwrap();
    assert_eq!(pruned, vec![1]);
    drop(held);
    drop(scoped);
}

/// Req 5.1: `decrypting_version_for` reports the exact version that
/// decrypts a blob — current for new blobs, the retained version that
/// sealed older ones, and `None` for undecryptable ciphertexts.
#[test]
fn test_decrypting_version_for_reports_sealing_version() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();
    let v1_ciphertext = encrypt_provider_secret("sealed-under-v1").unwrap();

    let (v2, _) = append_new_version().unwrap();
    let v2_ciphertext = encrypt_provider_secret("sealed-under-v2").unwrap();

    assert_eq!(decrypting_version_for("provider_secret", &v1_ciphertext), Some(1));
    assert_eq!(
        decrypting_version_for("provider_secret", &v2_ciphertext),
        Some(v2)
    );
    assert_eq!(
        decrypting_version_for("provider_secret", "enc-v2:provider_secret:bad:blob"),
        None,
        "undecryptable ciphertexts must not resolve to a version"
    );
    drop(scoped);
}

/// Req 5.1: key-status reports format, per-version metadata, counts, and
/// never key material.
#[test]
fn test_key_status_reports_versions_without_key_material() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();
    append_new_version().unwrap();
    let key_path = master_key_path().unwrap();
    let key_file = read_master_key_file(&key_path).unwrap();
    let raw_key_b64 = STANDARD.encode(key_file.current_key());

    let status = key_status(
        BTreeMap::from([(1u32, 2u64), (2u32, 1u64)]),
        KmsStatus {
            enabled: false,
            key_id: String::new(),
            last_error: None,
        },
        30,
    )
    .unwrap();

    assert_eq!(status.format, KeyFileFormatReport::Versioned);
    assert_eq!(status.current_version, 2);
    assert_eq!(status.secrets_on_version.get(&1), Some(&2));
    assert_eq!(status.secrets_on_version.get(&2), Some(&1));
    let v1 = status.versions.iter().find(|entry| entry.version == 1).unwrap();
    assert_eq!(v1.status, KeyVersionState::Retained);
    assert!(v1.retired_at.is_some());
    let v2 = status.versions.iter().find(|entry| entry.version == 2).unwrap();
    assert_eq!(v2.status, KeyVersionState::Current);
    assert_eq!(v2.retired_at, None);
    assert_eq!(status.created_at, v2.created_at);

    let json = serde_json::to_string(&status).unwrap();
    assert!(
        !json.contains(&raw_key_b64),
        "serialized status must not contain key material"
    );
    assert!(!json.contains("key\":"), "no key/wrapped fields may serialize");
    drop(scoped);
}

/// Req 5.1: repeated status reads with the same config generation are
/// served from the cache (the enumeration closure never runs twice).
#[test]
fn test_key_status_cached_reuses_snapshot_for_same_config_generation() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();

    let computations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let kms = KmsStatus {
        enabled: false,
        key_id: String::new(),
        last_error: None,
    };
    let run = |computations: &Arc<std::sync::atomic::AtomicUsize>| key_status_cached(7, kms.clone(), 30, || {
        computations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        BTreeMap::new()
    });

    let first = run(&computations).unwrap();
    let second = run(&computations).unwrap();
    assert_eq!(first, second);
    assert_eq!(computations.load(std::sync::atomic::Ordering::SeqCst), 1, "second call must hit the cache");
    drop(scoped);
}

/// Req 5.1: a key-file change (rotation) invalidates the cached status
/// so the next read re-enumerates and reflects the new current version.
#[test]
fn test_key_status_cache_invalidated_by_key_file_change() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();

    let computations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let kms = KmsStatus {
        enabled: false,
        key_id: String::new(),
        last_error: None,
    };
    let run = |computations: &Arc<std::sync::atomic::AtomicUsize>| key_status_cached(1, kms.clone(), 30, || {
        computations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        BTreeMap::new()
    });

    let before = run(&computations).unwrap();
    assert_eq!(before.current_version, 1);

    append_new_version().unwrap();
    let after = run(&computations).unwrap();
    assert_eq!(after.current_version, 2, "rotation must invalidate the cached snapshot");
    assert_eq!(computations.load(std::sync::atomic::Ordering::SeqCst), 2);
    drop(scoped);
}

/// Req 5.1: a config-generation change invalidates the cached status
/// even when the key file is unchanged.
#[test]
fn test_key_status_cache_invalidated_by_config_generation_change() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();

    let computations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let kms = KmsStatus {
        enabled: false,
        key_id: String::new(),
        last_error: None,
    };
    let run = |computations: &Arc<std::sync::atomic::AtomicUsize>, generation: u64| key_status_cached(
        generation,
        kms.clone(),
        30,
        || {
            computations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            BTreeMap::new()
        },
    );

    run(&computations, 1).unwrap();
    run(&computations, 1).unwrap();
    assert_eq!(computations.load(std::sync::atomic::Ordering::SeqCst), 1);

    run(&computations, 2).unwrap();
    assert_eq!(
        computations.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "a new config generation must re-enumerate"
    );
    drop(scoped);
}

/// Legacy key files report the `legacy` format with a single version and
/// no created-at timestamp on record.
#[test]
fn test_key_status_reports_legacy_format() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    std::fs::write(&key_path, STANDARD.encode([42u8; KEY_SIZE])).unwrap();
    test_support::reset_master_key_cache();

    let status = key_status(BTreeMap::new(), KmsStatus { enabled: false, key_id: String::new(), last_error: None }, 30)
        .unwrap();
    assert_eq!(status.format, KeyFileFormatReport::Legacy);
    assert_eq!(status.current_version, 1);
    assert_eq!(status.created_at, 0);
    assert_eq!(status.versions.len(), 1);
    assert_eq!(status.versions[0].status, KeyVersionState::Current);
    drop(scoped);
}

/// `install_id` is generated on the first versioned write and stays
/// stable across subsequent reads.
#[test]
fn test_install_id_stable_across_writes() {
    let scoped = test_support::scoped_data_dir();
    let first = install_id().unwrap();
    assert!(!first.is_empty());
    assert_eq!(install_id().unwrap(), first);
    append_new_version().unwrap();
    assert_eq!(install_id().unwrap(), first);
    drop(scoped);
}

/// The rotation mutex lives in the cache cell, keyed per path.
#[test]
fn test_rotation_lock_per_path() {
    let scoped = test_support::scoped_data_dir();
    load_or_create_master_key().unwrap();
    let key_path = master_key_path().unwrap();
    let lock = rotation_lock(&key_path).expect("rotation lock after load");
    assert!(lock.try_lock().is_ok());
    drop(scoped);
}

/// `master_key_status` Fresh/Existing semantics are unchanged by the
/// versioned format.
#[test]
fn test_master_key_status_semantics_unchanged() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    // The scoped dir pre-creates a key; clear it (and the cache) so the
    // Fresh path is observable.
    std::fs::remove_file(&key_path).unwrap();
    test_support::reset_master_key_cache();
    assert_eq!(master_key_status().unwrap(), MasterKeyStatus::Fresh);
    std::fs::write(&key_path, STANDARD.encode([1u8; KEY_SIZE])).unwrap();
    assert_eq!(master_key_status().unwrap(), MasterKeyStatus::Existing);
    drop(scoped);
}

/// All-`wrapped` files parse as a valid shape. With KMS protection not
/// configured (the default in unit tests), loading fails with the
/// actionable `KmsWrappedButDisabled` error naming the config knob — never
/// a silent fallback — and the file is never overwritten.
#[test]
fn test_all_wrapped_file_rejected_until_kms_lands() {
let _factory_lock = test_support::kms_factory_test_lock();
let scoped = test_support::scoped_data_dir();
let key_path = master_key_path().unwrap();
let wrapped = format!(
"{KEY_FILE_PREFIX}{}",
serde_json::json!({
"install_id": STANDARD.encode([7u8; 16]),
"versions": [
{"version": 1, "created_at": 100, "retired_at": null, "wrapped": STANDARD.encode([2u8; 32])}
]
})
);
std::fs::write(&key_path, &wrapped).unwrap();
let bytes_before = std::fs::read(&key_path).unwrap();

let err = load_or_create_master_key().unwrap_err();
assert!(matches!(err, SecretError::KmsWrappedButDisabled), "{err:?}");
assert_eq!(std::fs::read(&key_path).unwrap(), bytes_before);
drop(scoped);
}

/// A versioned file with two current versions is ambiguous and corrupt.
#[test]
fn test_two_current_versions_rejected() {
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    let body = format!(
        "{KEY_FILE_PREFIX}{}",
        serde_json::json!({
            "install_id": STANDARD.encode([7u8; 16]),
            "versions": [
                {"version": 1, "created_at": 100, "retired_at": null, "key": STANDARD.encode([1u8; 32])},
                {"version": 2, "created_at": 200, "retired_at": null, "key": STANDARD.encode([2u8; 32])}
            ]
        })
    );
    std::fs::write(&key_path, body).unwrap();
    let err = load_or_create_master_key().unwrap_err();
    assert!(matches!(err, SecretError::KeyFileCorrupt(_)));
    drop(scoped);
}

    /// Versioned files keep their metadata (created_at/retired_at) across an
    /// encode → parse round-trip.
    #[test]
    fn test_key_file_metadata_round_trips() {
    let key_file = LoadedKeyFile {
        format: KeyFileFormat::Versioned,
        install_id: Some("install-test".to_string()),
        versions: HashMap::from([(1, [1u8; KEY_SIZE]), (2, [2u8; KEY_SIZE])]),
        created_at: HashMap::from([(1, 100), (2, 200)]),
        retired_at: HashMap::from([(1, Some(150)), (2, None)]),
        current_version: 2,
        wrapped: false,
        wrapped_retained: BTreeMap::new(),
    };
        let encoded = encode_key_file(&key_file).unwrap();
        let json = encoded.strip_prefix(KEY_FILE_PREFIX).unwrap();
        let parsed = parse_versioned_key_file(&PathBuf::from("master.key"), json).unwrap();
        assert_eq!(parsed.current_version, 2);
        assert_eq!(parsed.created_at.get(&1), Some(&100));
        assert_eq!(parsed.retired_at.get(&1), Some(&Some(150)));
        assert_eq!(parsed.retired_at.get(&2), Some(&None));
        assert_eq!(parsed.decrypt_order(), vec![2, 1]);
    }

    /// Helper: read the raw key-file bytes at the resolved test path.
    fn raw_key_file() -> String {
        std::fs::read_to_string(master_key_path().unwrap()).expect("read key file")
    }

    /// Enabling KMS wraps an existing plaintext key file in place: the
    /// material leaves the file, the versions survive, and the plaintext
    /// comes back through the fake KMS on the next load (Req 4.7).
    #[test]
    fn migrate_key_file_mode_wraps_plaintext_file_when_kms_enabled() {
        let _factory_lock = test_support::kms_factory_test_lock();
        let scoped = test_support::scoped_data_dir();
        let before = load_or_create_master_key().unwrap();

        test_support::install_fake_kms_factory();
        migrate_key_file_mode(true).expect("wrap succeeds");

        let raw = raw_key_file();
        assert!(raw.contains("\"wrapped\":\""), "file must hold wrapped blobs");
        assert!(raw.contains("\"key\":null"), "file must not hold plaintext keys");

        // A fresh process would load through the armed factory.
        test_support::reset_master_key_cache();
        let after = load_or_create_master_key().unwrap();
        assert_eq!(before, after, "wrap/unwrap must preserve key material");
        configure_from_config(&crate::config::KmsConfig::default());
        drop(scoped);
    }

    /// Disabling KMS unwraps a wrapped file back to plaintext keys (Req
    /// 4.7). The OLD factory must stay armed while unwrapping — the
    /// save-apply path orders that explicitly.
    #[test]
    fn migrate_key_file_mode_unwraps_wrapped_file_when_kms_disabled() {
        let _factory_lock = test_support::kms_factory_test_lock();
        let scoped = test_support::scoped_data_dir();
        let before = load_or_create_master_key().unwrap();

        test_support::install_fake_kms_factory();
        migrate_key_file_mode(true).expect("wrap succeeds");
        assert!(raw_key_file().contains("\"wrapped\":\""));

        // Factory still armed (the caller clears it only after unwrap).
        migrate_key_file_mode(false).expect("unwrap succeeds");
        let raw = raw_key_file();
        assert!(raw.contains("\"key\":\""), "file must hold plaintext keys again");
        assert!(raw.contains("\"wrapped\":null"), "no wrapped blobs may remain");

        test_support::reset_master_key_cache();
        let after = load_or_create_master_key().unwrap();
        assert_eq!(before, after, "wrap/unwrap must preserve key material");
        configure_from_config(&crate::config::KmsConfig::default());
        drop(scoped);
    }

/// Migrating a LEGACY file (no install id on disk) to KMS mode
/// generates a fresh install id before wrapping — an empty one would be
/// rejected by the parser on the next start and brick the install.
#[test]
fn migrate_legacy_file_to_kms_generates_install_id() {
    let _factory_lock = test_support::kms_factory_test_lock();
    let scoped = test_support::scoped_data_dir();
    let key_path = master_key_path().unwrap();
    std::fs::write(&key_path, STANDARD.encode([42u8; KEY_SIZE])).unwrap();
    test_support::reset_master_key_cache();

    test_support::install_fake_kms_factory();
    migrate_key_file_mode(true).expect("legacy-to-KMS migration succeeds");

    let raw = raw_key_file();
    assert!(raw.contains("\"wrapped\":\""), "file must be wrapped");
    assert!(
        raw.contains("\"install_id\":\"") && !raw.contains("\"install_id\":\"\""),
        "file must carry a non-empty install id"
    );

    // A fresh process must load the migrated file (no KeyFileCorrupt)
    // and recover the same key material through KMS.
    test_support::reset_master_key_cache();
    assert_eq!(load_or_create_master_key().unwrap(), [42u8; KEY_SIZE]);
    configure_from_config(&crate::config::KmsConfig::default());
    drop(scoped);
}

/// A file already in the target mode is a byte-identical no-op, and
/// wrapping without an armed factory fails without touching the file.
    #[test]
    fn migrate_key_file_mode_noop_and_fails_closed() {
        let _factory_lock = test_support::kms_factory_test_lock();
        let scoped = test_support::scoped_data_dir();
        load_or_create_master_key().unwrap();
        let before = std::fs::read(master_key_path().unwrap()).unwrap();

        migrate_key_file_mode(false).expect("already local mode: no-op");
        assert_eq!(std::fs::read(master_key_path().unwrap()).unwrap(), before);

        // KMS requested but no factory armed: refuse, file untouched.
        let error = migrate_key_file_mode(true).unwrap_err();
        assert!(matches!(error, SecretError::KmsWrappedButDisabled), "{error:?}");
        assert_eq!(std::fs::read(master_key_path().unwrap()).unwrap(), before);
        configure_from_config(&crate::config::KmsConfig::default());
        drop(scoped);
    }
}
