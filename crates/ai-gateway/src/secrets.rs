use base64::{engine::general_purpose::STANDARD, Engine};
use rand::rngs::SysRng;
use rand::TryRng;
use ring::aead::{Aad, LessSafeKey, Nonce, UnboundKey, AES_256_GCM, NONCE_LEN};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{OnceLock, RwLock};

const APP_DIR_NAME: &str = "ai-gateway";
/// Explicit override for the secrets/master-key directory. Recommended for
/// containers (Docker) where `HOME`/`XDG_CONFIG_HOME`/`APPDATA` are unset;
/// point it at a mounted volume so the master key (and encrypted secrets)
/// persist across restarts. Not consulted by unit tests (see `test_support`).
#[cfg(not(test))]
const DATA_DIR_ENV: &str = "AI_GATEWAY_DATA_DIR";
const MASTER_KEY_FILE: &str = "master.key";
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
pub const PURPOSES: [&str; 8] = [
    "provider_key",
    "provider_secret",
    "oauth_token",
    "copilot_credential",
    "virtual_key",
    "config_snapshot",
    "web_search_key",
    "guardrail_key",
];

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
}

type MasterKeyCache = RwLock<Option<HashMap<PathBuf, [u8; KEY_SIZE]>>>;

static MASTER_KEY_CACHE: OnceLock<MasterKeyCache> = OnceLock::new();

fn master_key_cache() -> &'static MasterKeyCache {
    MASTER_KEY_CACHE.get_or_init(|| RwLock::new(None))
}

fn cached_master_key(key_path: &Path) -> Option<[u8; KEY_SIZE]> {
    let guard = master_key_cache().read().ok()?;
    guard.as_ref()?.get(key_path).copied()
}

fn cache_master_key(key_path: PathBuf, key: [u8; KEY_SIZE]) {
    if let Ok(mut guard) = master_key_cache().write() {
        guard
            .get_or_insert_with(HashMap::new)
            .insert(key_path, key);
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

    let (key, status) = load_or_create_master_key_at(&key_path)?;

    cache_master_key(key_path, key);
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

fn load_or_create_master_key_at(
    key_path: &PathBuf,
) -> Result<([u8; KEY_SIZE], MasterKeyStatus), SecretError> {
    if key_path.exists() {
        return read_master_key(key_path).map(|key| (key, MasterKeyStatus::Existing));
    }

    if let Some(parent) = key_path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| SecretError::CreateStorageDirectory(e.to_string()))?;
    }

    let mut key = [0u8; KEY_SIZE];
    SysRng
        .try_fill_bytes(&mut key)
        .map_err(|_| SecretError::RngUnavailable)?;

 let encoded = STANDARD.encode(key);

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
                return read_master_key(key_path).map(|k| (k, MasterKeyStatus::Existing));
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
 #[cfg(not(unix))]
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
 return read_master_key(key_path).map(|k| (k, MasterKeyStatus::Existing));
 }
 return Err(SecretError::WriteMasterKey(e.to_string()));
 }

 if let Err(e) = set_owner_only_permissions(&temp_path) {
 let _ = fs::remove_file(&temp_path);
 if key_path.exists() {
 return read_master_key(key_path).map(|k| (k, MasterKeyStatus::Existing));
 }
 return Err(SecretError::WriteMasterKey(e.to_string()));
 }

    publish_master_key(&temp_path, key_path, key)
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
 key: [u8; KEY_SIZE],
) -> Result<([u8; KEY_SIZE], MasterKeyStatus), SecretError> {
 match fs::hard_link(temp_path, key_path) {
 Ok(()) => {
 let _ = fs::remove_file(temp_path);
 Ok((key, MasterKeyStatus::Fresh))
 }
 Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
 let _ = fs::remove_file(temp_path);
 read_master_key(key_path).map(|k| (k, MasterKeyStatus::Existing))
 }
 Err(_) => create_new_publish(temp_path, key_path, key),
 }
}

/// Publish for filesystems without hard-link support: claim the key name
/// exclusively with `create_new` (atomic create-if-absent, unlike
/// `rename`, which replaces its destination) and write the key through
/// the claimed handle. A key another process published first can never be
/// clobbered: late creators see `AlreadyExists` and adopt the on-disk
/// key, so every process converges on the winner's key.
fn create_new_publish(
 temp_path: &PathBuf,
 key_path: &PathBuf,
 key: [u8; KEY_SIZE],
) -> Result<([u8; KEY_SIZE], MasterKeyStatus), SecretError> {
 let mut file = match fs::OpenOptions::new()
 .write(true)
 .create_new(true)
 .open(key_path)
 {
 Ok(file) => file,
 Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
 let _ = fs::remove_file(temp_path);
 return read_claimed_key(key_path).map(|k| (k, MasterKeyStatus::Existing));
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
 #[cfg(not(unix))]
 let permission_result: std::io::Result<()> = Ok(());

 permission_result.and_then(|()| {
 file.write_all(STANDARD.encode(key).as_bytes())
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
 if let Err(e) = set_owner_only_permissions(key_path) {
 let _ = fs::remove_file(key_path);
 return Err(SecretError::WriteMasterKey(e.to_string()));
 }
 Ok((key, MasterKeyStatus::Fresh))
}

/// Read a key another process just claimed with [`create_new_publish`].
/// The claimant writes the bytes through the claimed handle after the
/// file appears, so a reader can observe a truncated file for a moment;
/// retry briefly before surfacing the read error.
fn read_claimed_key(key_path: &PathBuf) -> Result<[u8; KEY_SIZE], SecretError> {
 let mut last = match read_master_key(key_path) {
 Ok(key) => return Ok(key),
 Err(error) => error,
 };
 for _ in 0..5 {
 std::thread::sleep(std::time::Duration::from_millis(20));
 match read_master_key(key_path) {
 Ok(key) => return Ok(key),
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
    let key = load_or_create_master_key()?;
    decrypt_provider_secret_with_key(&key, ciphertext)
}

/// Encrypt with an AAD bound to `purpose` (closed list: [`PURPOSES`]).
pub fn encrypt_for_purpose(purpose: &str, plaintext: &str) -> Result<String, SecretError> {
    let key = load_or_create_master_key()?;
    encrypt_for_purpose_with_key(&key, purpose, plaintext)
}

/// Decrypt an `enc-v2` blob bound to `purpose`; legacy `enc-v1` blobs fall
/// back to empty-AAD decryption.
pub fn decrypt_for_purpose(purpose: &str, ciphertext: &str) -> Result<String, SecretError> {
    let key = load_or_create_master_key()?;
    decrypt_for_purpose_with_key(&key, purpose, ciphertext)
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

fn read_master_key(path: &PathBuf) -> Result<[u8; KEY_SIZE], SecretError> {
    let encoded =
        fs::read_to_string(path).map_err(|e| SecretError::ReadMasterKey(e.to_string()))?;
    let decoded = STANDARD
        .decode(encoded.trim())
        .map_err(|_| SecretError::InvalidMasterKey)?;

    if decoded.len() != KEY_SIZE {
        return Err(SecretError::InvalidMasterKey);
    }

    let mut key = [0u8; KEY_SIZE];
    key.copy_from_slice(&decoded);
    Ok(key)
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
    use super::{load_or_create_master_key_at, master_key_cache, MASTER_KEY_FILE};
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

    /// Kept (never deleted) temp dir with its master key already created:
    /// `load_or_create_master_key` is check-then-create, so concurrent first
    /// users would otherwise race and encrypt under different keys.
    fn new_data_dir() -> PathBuf {
        let dir = tempfile::Builder::new()
            .prefix("obey-test-secrets-")
            .tempdir()
            .expect("create test secrets dir")
            .keep();
        load_or_create_master_key_at(&dir.join(MASTER_KEY_FILE)).expect("create test master key");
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
        assert_eq!(read_master_key(&key_path).unwrap(), winner);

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

 let (adopted, status) = create_new_publish(&temp_path, &key_path, local_key).unwrap();

 assert_eq!(
 adopted, winner_key,
 "the concurrently published key must always win"
 );
 assert_eq!(status, MasterKeyStatus::Existing);
 assert_eq!(read_master_key(&key_path).unwrap(), winner_key);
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

 let (published, status) = create_new_publish(&temp_path, &key_path, local_key).unwrap();

 assert_eq!(published, local_key);
 assert_eq!(status, MasterKeyStatus::Fresh);
 assert_eq!(read_master_key(&key_path).unwrap(), local_key);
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
 assert_eq!(read_master_key(&key_path).unwrap(), key);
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
}
