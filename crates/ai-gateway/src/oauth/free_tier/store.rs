//! Encrypted at-rest persistence for free-tier OAuth credentials
//! (oauth-free-tier-stacking spec).
//!
//! Mirrors [`crate::oauth::github_copilot::store::CopilotTokenStore`]:
//! the payload is serialized to JSON, encrypted with the router's master
//! key via [`crate::secrets::encrypt_provider_secret`] (AES-256-GCM,
//! `enc-v2:provider_secret:<nonce>:<ct>` envelope; legacy `enc-v1:` blobs
//! remain decryptable but are no longer written), and persisted to a
//! preset-specific file (`free_tier_kilo.enc` / `free_tier_orca_router.enc`)
//! colocated with `oauth_tokens.enc` and `master.key` under the router's
//! secure storage directory. On Unix the file is created with `0600`
//! permissions via [`crate::secrets::set_owner_only_permissions`],
//! matching the hardening applied to `master.key`.
//!
//! Only the device-flow presets ([`FreeTierPreset::Kilo`] and
//! [`FreeTierPreset::OrcaRouter`]) use this store; the API-token presets
//! (Cloudflare Workers AI, Bazaar Link, Kado) are static provider keys
//! handled by the regular provider-secret machinery, so
//! [`default_path`] returns `None` for them.
//!
//! # Security invariants
//!
//! - The plaintext JSON never lands on disk; only the `enc-v2:` blob does
//!   (Req 3.5: tokens persisted encrypted, never plaintext). Legacy
//!   `enc-v1:` blobs are read-only.
//! - All token fields are `<redacted>` in `Debug` output (Req 8.4).

use std::fmt;
use std::fs;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::presets::FreeTierPreset;
use crate::oauth::error::OAuthError;
use crate::secrets;

/// File stem for the encrypted Kilo credential blob.
const KILO_FILENAME: &str = "free_tier_kilo.enc";

/// File stem for the encrypted Orca Router credential blob.
const ORCA_ROUTER_FILENAME: &str = "free_tier_orca_router.enc";

/// Credential payload persisted for the `kilo` preset.
///
/// Serialized as JSON before being handed to
/// [`crate::secrets::encrypt_provider_secret`]; the resulting
/// `enc-v2:provider_secret:<nonce>:<ct>` blob is what actually lands on
/// disk (`enc-v1:` is legacy read-only).
///
/// # Debug redaction
///
/// `access_token` and `refresh_token` are formatted as `<redacted>` by the
/// manual [`fmt::Debug`] implementation so accidental `{:?}` logging,
/// `tracing` field capture, or panic messages cannot leak Bearer material
/// (Req 8.4: tokens never appear in any log output). Non-secret fields
/// (`client_id`, `access_expires_at`, `refresh_expires_at`, `scope`,
/// `updated_at`) are emitted verbatim so expiry diagnostics remain useful.
#[derive(Clone, Serialize, Deserialize)]
pub struct KiloStoredCredentials {
    /// OAuth client identifier issued by the Kilo AI Gateway; public, not a
    /// secret.
    pub client_id: String,
    /// Short-lived OAuth access token used as the upstream Bearer.
    /// Never logged; see the `Debug` impl on this struct.
    pub access_token: String,
    /// Refresh token used to mint new access tokens, when one is held.
    /// Never logged; see the `Debug` impl on this struct.
    pub refresh_token: String,
    /// Expiry of [`Self::access_token`] as a Unix timestamp in seconds.
    pub access_expires_at: u64,
    /// Expiry of [`Self::refresh_token`] as a Unix timestamp in seconds.
    pub refresh_expires_at: u64,
    /// Space-separated OAuth scope string granted by the issuer.
    pub scope: String,
    /// Unix timestamp (seconds) of the last successful store write.
    pub updated_at: u64,
}

impl fmt::Debug for KiloStoredCredentials {
    /// Redacts both token fields to preserve the "tokens never logged"
    /// invariant (Req 8.4). Non-secret fields are emitted verbatim so
    /// expiry diagnostics remain useful.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KiloStoredCredentials")
            .field("client_id", &self.client_id)
            .field("access_token", &"<redacted>")
            .field("refresh_token", &"<redacted>")
            .field("access_expires_at", &self.access_expires_at)
            .field("refresh_expires_at", &self.refresh_expires_at)
            .field("scope", &self.scope)
            .field("updated_at", &self.updated_at)
            .finish()
    }
}

/// Credential payload persisted for the `orca-router` preset.
///
/// Serialized as JSON before being handed to
/// [`crate::secrets::encrypt_provider_secret`]; the resulting
/// `enc-v2:provider_secret:<nonce>:<ct>` blob is what actually lands on
/// disk (`enc-v1:` is legacy read-only).
///
/// # Debug redaction
///
/// `api_key` is formatted as `<redacted>` by the manual [`fmt::Debug`]
/// implementation so accidental `{:?}` logging, `tracing` field capture,
/// or panic messages cannot leak Bearer material (Req 8.4: tokens never
/// appear in any log output). Non-secret fields (`user_id`, `scope`,
/// `updated_at`) are emitted verbatim.
#[derive(Clone, Serialize, Deserialize)]
pub struct OrcaRouterStoredCredentials {
    /// API key used as the upstream Bearer. Never logged; see the `Debug`
    /// impl on this struct.
    pub api_key: String,
    /// Issuer-reported user identifier, when known; not a secret.
    pub user_id: Option<String>,
    /// Space-separated scope string granted by the issuer, when reported.
    pub scope: Option<String>,
    /// Unix timestamp (seconds) of the last successful store write.
    pub updated_at: u64,
}

impl fmt::Debug for OrcaRouterStoredCredentials {
    /// Redacts the API key to preserve the "tokens never logged"
    /// invariant (Req 8.4). Non-secret fields are emitted verbatim.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OrcaRouterStoredCredentials")
            .field("api_key", &"<redacted>")
            .field("user_id", &self.user_id)
            .field("scope", &self.scope)
            .field("updated_at", &self.updated_at)
            .finish()
    }
}

/// Default on-disk location for a preset's encrypted credential blob:
/// `{storage_dir}/free_tier_{kilo|orca_router}.enc`.
///
/// Mirrors the Copilot store's path convention: callers typically pass
/// the parent of [`crate::secrets::master_key_path`] so the blob lives
/// next to the master key it is encrypted with and to `oauth_tokens.enc`.
///
/// Returns `None` for presets that authenticate with a static API token
/// (Cloudflare Workers AI, Bazaar Link, Kado); those never use this
/// store — their keys are regular provider secrets.
pub fn default_path(storage_dir: &Path, preset: FreeTierPreset) -> Option<PathBuf> {
    let filename = match preset {
        FreeTierPreset::Kilo => KILO_FILENAME,
        FreeTierPreset::OrcaRouter => ORCA_ROUTER_FILENAME,
        FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
            return None
        }
    };
    Some(storage_dir.join(filename))
}

/// Encrypted free-tier credential store backed by a single file on disk,
/// generic over the serialized payload `T`.
///
/// Holds only the destination path; all cryptographic material is sourced
/// from [`crate::secrets`] on demand so this type is cheap to clone and
/// share across async tasks.
pub struct FreeTierCredentialStore<T> {
    file_path: PathBuf,
    _payload: PhantomData<T>,
}

impl<T> fmt::Debug for FreeTierCredentialStore<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FreeTierCredentialStore")
            .field("file_path", &self.file_path)
            .finish()
    }
}

impl<T> Clone for FreeTierCredentialStore<T> {
    fn clone(&self) -> Self {
        Self {
            file_path: self.file_path.clone(),
            _payload: PhantomData,
        }
    }
}

impl<T> FreeTierCredentialStore<T>
where
    T: Serialize + serde::de::DeserializeOwned,
{
    /// Create a new store that reads and writes credentials at `file_path`.
    ///
    /// The file is not created or touched until the first `save` call.
    /// Use [`default_path`] to derive the conventional location alongside
    /// the master key and `oauth_tokens.enc`.
    pub fn new(file_path: impl Into<PathBuf>) -> Self {
        Self {
            file_path: file_path.into(),
            _payload: PhantomData,
        }
    }

    /// Path the store reads from and writes to.
    pub fn file_path(&self) -> &Path {
        &self.file_path
    }

    /// Encrypt and persist `credentials` to [`Self::file_path`].
    ///
    /// The payload is serialized to JSON, encrypted with the router's
    /// master key via [`crate::secrets::encrypt_provider_secret`]
    /// (AES-256-GCM, `enc-v2:provider_secret:<nonce>:<ct>` envelope), and
    /// written via [`fs::write`]. The parent directory is created on
    /// demand. Only the ciphertext is written — the plaintext JSON never
    /// touches the disk (Req 3.5).
    ///
    /// On Unix the file's mode is tightened to `0600` immediately after
    /// write via [`secrets::set_owner_only_permissions`], matching the
    /// hardening already applied to `master.key` and `oauth_tokens.enc`.
    /// On non-Unix platforms that helper is a no-op.
    ///
    /// # Logging
    ///
    /// Arguments are skipped from the tracing span so neither the plaintext
    /// JSON nor the resulting ciphertext are ever captured — only the
    /// target path is recorded (Req 8.4).
    #[tracing::instrument(skip(self, credentials), fields(path = %self.file_path.display()))]
    pub fn save(&self, credentials: &T) -> Result<(), OAuthError> {
        let plaintext = serde_json::to_string(credentials)?;
        let ciphertext = secrets::encrypt_provider_secret(&plaintext)?;

        if let Some(parent) = self.file_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&self.file_path, ciphertext)?;
        secrets::set_owner_only_permissions(&self.file_path)?;
        Ok(())
    }

    /// Load, decrypt, and deserialize credentials from
    /// [`Self::file_path`].
    ///
    /// A missing file maps to `None` (fresh install or logged-out state).
    /// A present-but-corrupt blob surfaces as the existing
    /// [`OAuthError::Crypto`] / [`OAuthError::Serde`] variants; there is no
    /// plaintext fallback.
    #[tracing::instrument(skip(self), fields(path = %self.file_path.display()))]
    pub fn load(&self) -> Result<Option<T>, OAuthError> {
        let ciphertext = match fs::read_to_string(&self.file_path) {
            Ok(s) => s,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(OAuthError::Io(e)),
        };
        let plaintext = secrets::decrypt_provider_secret(&ciphertext)?;
        Ok(Some(serde_json::from_str(&plaintext)?))
    }

    /// Master-key rotation seam (master-key-kms-rotation, design Component
    /// 3): load the on-disk credential blob, and unless it is already
    /// decryptable by the CURRENT key version, re-save it sealed under the
    /// new current version. A missing file is a no-op; an undecryptable
    /// blob is COUNTED as failed, never an error (Req 2.4). Idempotent: a
    /// second run after a successful one rewrites nothing.
    #[tracing::instrument(skip(self), fields(path = %self.file_path.display()))]
    pub fn re_encrypt(&self) -> Result<secrets::StoreReEncryptReport, OAuthError> {
        let mut report = secrets::StoreReEncryptReport::default();
        let ciphertext = match fs::read_to_string(&self.file_path) {
            Ok(ciphertext) => ciphertext,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(report),
            Err(e) => return Err(OAuthError::Io(e)),
        };

        if secrets::decrypting_version_for("provider_secret", &ciphertext)
            == Some(secrets::current_key_version()?)
        {
            return Ok(report);
        }

        let plaintext = match secrets::decrypt_provider_secret(&ciphertext) {
            Ok(plaintext) => plaintext,
            Err(_) => {
                report.failed += 1;
                if let Some(version) =
                    secrets::decrypting_version_for("provider_secret", &ciphertext)
                {
                    *report.stale_versions.entry(version).or_insert(0) += 1;
                }
                return Ok(report);
            }
        };

        match serde_json::from_str::<T>(&plaintext) {
            Ok(credentials) => match self.save(&credentials) {
                Ok(()) => report.re_encrypted += 1,
                Err(_) => report.failed += 1,
            },
            Err(_) => report.failed += 1,
        }
        Ok(report)
    }
}

impl<T> FreeTierCredentialStore<T> {
    /// Remove the credential file at [`Self::file_path`] (logout).
    ///
    /// A missing file is treated as success so logout is idempotent.
    #[tracing::instrument(skip(self), fields(path = %self.file_path.display()))]
    pub fn delete(&self) -> Result<(), OAuthError> {
        match fs::remove_file(&self.file_path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(OAuthError::Io(e)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secrets::test_support::shared_data_dir;
    use crate::secrets::{
        decrypt_provider_secret_with_key, encrypt_provider_secret_with_key,
    };
    use proptest::prelude::*;

    fn unique_store_path(prefix: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        shared_data_dir().join(format!("free_tier_store_{prefix}_{n}.enc"))
    }

    fn unique_kilo_store() -> FreeTierCredentialStore<KiloStoredCredentials> {
        FreeTierCredentialStore::new(unique_store_path("kilo"))
    }

    fn unique_orca_store() -> FreeTierCredentialStore<OrcaRouterStoredCredentials> {
        FreeTierCredentialStore::new(unique_store_path("orca"))
    }

    fn sample_kilo() -> KiloStoredCredentials {
        KiloStoredCredentials {
            client_id: "kilo-free-tier-client".into(),
            access_token: "kilo_access_16C7e42F292c6912E7710c838347Ae178B4a".into(),
            refresh_token: "kilo_refresh_9b1f4c7d2e5a8b3f6c0d1e4a7b9c2d5e".into(),
            access_expires_at: 1770000000,
            refresh_expires_at: 1893456000,
            scope: "read free_models".into(),
            updated_at: 1762262400,
        }
    }

    fn sample_orca() -> OrcaRouterStoredCredentials {
        OrcaRouterStoredCredentials {
            api_key: "orca_router_secret_5f4e3d2c1b0a9e8d7c6f".into(),
            user_id: Some("user_1234".into()),
            scope: Some("free".into()),
            updated_at: 1762262400,
        }
    }

    #[test]
    fn kilo_round_trip_save_load_delete() {
        let store = unique_kilo_store();
        assert!(
            store.load().expect("load empty").is_none(),
            "fresh store must be empty"
        );

        let creds = sample_kilo();
        store.save(&creds).expect("save");

        assert!(
            store.file_path().exists(),
            "encrypted credential file must exist after save"
        );
        let loaded = store.load().expect("load").expect("credentials");
        assert_eq!(loaded.client_id, creds.client_id);
        assert_eq!(loaded.access_token, creds.access_token);
        assert_eq!(loaded.refresh_token, creds.refresh_token);
        assert_eq!(loaded.access_expires_at, creds.access_expires_at);
        assert_eq!(loaded.refresh_expires_at, creds.refresh_expires_at);
        assert_eq!(loaded.scope, creds.scope);
        assert_eq!(loaded.updated_at, creds.updated_at);

        store.delete().expect("delete");
        assert!(!store.file_path().exists(), "file removed by delete");
        assert!(
            store.load().expect("load after delete").is_none(),
            "credentials must be gone after delete"
        );
        store.delete().expect("delete again is idempotent");
    }

    #[test]
    fn orca_router_round_trip_save_load_delete() {
        let store = unique_orca_store();
        assert!(store.load().expect("load empty").is_none());

        let creds = sample_orca();
        store.save(&creds).expect("save");

        let loaded = store.load().expect("load").expect("credentials");
        assert_eq!(loaded.api_key, creds.api_key);
        assert_eq!(loaded.user_id, creds.user_id);
        assert_eq!(loaded.scope, creds.scope);
        assert_eq!(loaded.updated_at, creds.updated_at);

        store.delete().expect("delete");
        assert!(!store.file_path().exists(), "file removed by delete");
        assert!(
            store.load().expect("load after delete").is_none(),
            "credentials must be gone after delete"
        );
    }

    #[test]
    fn orca_router_round_trip_without_optional_fields() {
        let store = unique_orca_store();
        let creds = OrcaRouterStoredCredentials {
            api_key: "orca_minimal".into(),
            user_id: None,
            scope: None,
            updated_at: 42,
        };
        store.save(&creds).expect("save");

        let loaded = store.load().expect("load").expect("credentials");
        assert_eq!(loaded.api_key, "orca_minimal");
        assert_eq!(loaded.user_id, None);
        assert_eq!(loaded.scope, None);
        assert_eq!(loaded.updated_at, 42);
    }

    #[test]
    fn save_creates_missing_parent_directories() {
        let store: FreeTierCredentialStore<KiloStoredCredentials> =
            FreeTierCredentialStore::new(
                shared_data_dir()
                    .join("free_tier_nested")
                    .join("deep")
                    .join("free_tier_kilo.enc"),
            );
        assert!(store.load().expect("load").is_none());
        store.save(&sample_kilo()).expect("save into nested path");
        assert!(store.load().expect("load").is_some());
        store.delete().expect("cleanup");
    }

    #[test]
    fn saved_file_is_encrypted_not_plaintext_json() {
        let store = unique_kilo_store();
        store.save(&sample_kilo()).expect("save");

        let raw = fs::read_to_string(store.file_path()).expect("read raw file");
        assert!(
            raw.starts_with("enc-v2:provider_secret:") || raw.starts_with("enc-v1:"),
            "file must be an enc-v2 provider_secret blob (enc-v1 legacy fallback)"
        );
        assert!(
            !raw.contains("kilo_access_"),
            "file must not contain the access token in plaintext"
        );
        assert!(
            !raw.contains("kilo_refresh_"),
            "file must not contain the refresh token in plaintext"
        );
        assert!(
            !raw.contains("access_token"),
            "file must not contain field names in plaintext"
        );
        assert!(
            serde_json::from_str::<serde_json::Value>(&raw).is_err(),
            "saved file must not be parseable as the plaintext JSON of tokens"
        );
    }

    #[test]
    fn debug_output_contains_no_token_material() {
        let kilo = sample_kilo();
        let kilo_debug = format!("{:?}", kilo);
        assert!(!kilo_debug.contains("kilo_access_"), "access token redacted");
        assert!(
            !kilo_debug.contains("kilo_refresh_"),
            "refresh token redacted"
        );
        assert!(kilo_debug.contains("<redacted>"));
        assert!(kilo_debug.contains("kilo-free-tier-client"));

        let orca = sample_orca();
        let orca_debug = format!("{:?}", orca);
        assert!(
            !orca_debug.contains("orca_router_secret_"),
            "api key redacted"
        );
        assert!(orca_debug.contains("<redacted>"));
        assert!(orca_debug.contains("user_1234"));
    }

    #[test]
    fn corrupt_blob_fails_without_plaintext_fallback() {
        let store = unique_kilo_store();
        fs::write(store.file_path(), "enc-v1:AAAA:BBBB").expect("write garbage");
        assert!(store.load().is_err(), "tampered blob must not load");
    }

    #[test]
    fn legacy_or_wrong_shape_json_fails_cleanly() {
        let store = unique_orca_store();
        let alien = secrets::encrypt_provider_secret(r#"{"legacy_field":true}"#)
            .expect("encrypt legacy-shaped payload");
        fs::write(store.file_path(), alien).expect("write legacy-shaped blob");
        let result = store.load();
        assert!(
            result.is_err(),
            "decryptable but wrongly shaped payload must fail cleanly"
        );
        assert!(
            store.file_path().exists(),
            "failed load must not delete or rewrite the file"
        );
    }

    #[test]
    fn wrong_key_rejects_blob() {
        let store = unique_kilo_store();
        let mut foreign_key = [0u8; 32];
        rand::TryRng::try_fill_bytes(&mut rand::rngs::SysRng, &mut foreign_key)
            .expect("foreign key entropy");
        let creds = sample_kilo();
        let plaintext = serde_json::to_string(&creds).expect("serialize");
        let foreign_blob = encrypt_provider_secret_with_key(&foreign_key, &plaintext)
            .expect("encrypt under foreign key");
        assert!(
            decrypt_provider_secret_with_key(&[7u8; 32], &foreign_blob).is_err(),
            "decrypting under a different key must fail"
        );
        fs::write(store.file_path(), foreign_blob).expect("write foreign-key blob");
        assert!(
            store.load().is_err(),
            "blob sealed under another key must not load under the master key"
        );
    }

    #[test]
    fn default_path_lives_next_to_master_key_for_oauth_presets() {
        let dir = Path::new("/secure/storage");
        let kilo = default_path(dir, FreeTierPreset::Kilo).expect("kilo path");
        assert_eq!(
            kilo.file_name().and_then(|n| n.to_str()),
            Some("free_tier_kilo.enc")
        );
        assert_eq!(kilo.parent(), Some(dir));

        let orca = default_path(dir, FreeTierPreset::OrcaRouter).expect("orca path");
        assert_eq!(
            orca.file_name().and_then(|n| n.to_str()),
            Some("free_tier_orca_router.enc")
        );
        assert_eq!(orca.parent(), Some(dir));
    }

    #[test]
    fn default_path_is_none_for_api_token_presets() {
        let dir = Path::new("/secure/storage");
        for preset in [
            FreeTierPreset::CloudflareWorkersAi,
            FreeTierPreset::BazaarLink,
            FreeTierPreset::Kado,
        ] {
            assert_eq!(
                default_path(dir, preset),
                None,
                "{} must not use the credential store",
                preset.wire_name()
            );
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(8))]
        /// Pure crypto round trip without touching the shared env.
        #[test]
        fn prop_round_trip_with_key(
            access_token in "[a-zA-Z0-9_]{8,64}",
            refresh_token in "[a-zA-Z0-9_]{8,64}",
            access_expires_at in 0u64..4_102_444_800,
            refresh_expires_at in 0u64..4_102_444_800,
            updated_at in 0u64..4_102_444_800,
            key_bytes in proptest::collection::vec(0u8..=255, 32)
        ) {
            let mut key = [0u8; 32];
            key.copy_from_slice(&key_bytes);
            let creds = KiloStoredCredentials {
                client_id: "kilo-client".into(),
                access_token: access_token.clone(),
                refresh_token: refresh_token.clone(),
                access_expires_at,
                refresh_expires_at,
                scope: "free_models".into(),
                updated_at,
            };
            let plaintext = serde_json::to_string(&creds).unwrap();
            let ciphertext = encrypt_provider_secret_with_key(&key, &plaintext).unwrap();
            let decrypted = decrypt_provider_secret_with_key(&key, &ciphertext).unwrap();
            let parsed: KiloStoredCredentials = serde_json::from_str(&decrypted).unwrap();
            prop_assert_eq!(parsed.access_token, access_token);
            prop_assert_eq!(parsed.refresh_token, refresh_token);
            prop_assert_eq!(parsed.access_expires_at, access_expires_at);
            prop_assert_eq!(parsed.refresh_expires_at, refresh_expires_at);
            prop_assert_eq!(parsed.updated_at, updated_at);
        }
    }
}
