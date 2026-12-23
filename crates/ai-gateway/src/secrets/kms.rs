//! AWS KMS envelope protection for the master key (master-key-kms-rotation,
//! design Component 2).
//!
//! In KMS mode the key file stores every master-key version as a base64
//! KMS ciphertext blob (`wrapped`); the plaintext key material exists only
//! in process memory. Every `wrap`/`unwrap` binds the KMS encryption
//! context `{purpose: "obey-master-key", install_id: <id>}` so a blob can
//! only be unwrapped by the install that wrapped it (a context mismatch is
//! rejected by the service).
//!
//! Test seam: the versioned-key-file loader talks to KMS through the
//! [`KmsBackend`] trait — [`KmsWrapper`] is the real AWS implementation,
//! `test_support::FakeKms` the fake used by unit tests. This is an internal
//! seam only, not a provider plugin surface.

use std::collections::HashMap;
use std::pin::Pin;
use std::sync::{Arc, OnceLock, RwLock};
use std::time::Duration;

use aws_config::BehaviorVersion;
use aws_sdk_kms::error::{DisplayErrorContext, ProvideErrorMetadata};
use aws_sdk_kms::operation::{decrypt::DecryptError, encrypt::EncryptError};

use super::SecretError;

/// Encryption-context purpose value bound into every wrapped master-key
/// version. Part of the KMS additional authenticated data.
pub const WRAP_PURPOSE: &str = "obey-master-key";

/// Test-only endpoint override for the KMS client (localstack). Env-only by
/// design: never exposed in YAML config or the admin UI (Req 4.8).
///
/// Security gate (review finding): a SigV4-signed `Encrypt` carries the
/// plaintext master-key bytes, so an env-driven endpoint redirect must not
/// be possible in a release build. The override is honored ONLY when
/// `cfg!(debug_assertions)` (the test profile compiles as debug, so the
/// wiremock integration test keeps working) OR when the operator opts in
/// explicitly with `AI_GATEWAY_ALLOW_KMS_ENDPOINT_OVERRIDE=1`.
const KMS_ENDPOINT_ENV: &str = "AI_GATEWAY_KMS_ENDPOINT_URL";
const KMS_ENDPOINT_OVERRIDE_ALLOW_ENV: &str = "AI_GATEWAY_ALLOW_KMS_ENDPOINT_OVERRIDE";

/// Outer safety timeout for one whole KMS `Encrypt`/`Decrypt` call
/// INCLUDING the SDK's internal retry/backoff (Req 4.1, R8.4). The SDK is
/// configured with per-attempt timeouts (connect 5s / read 5s / attempt 5s)
/// and up to 3 attempts, so its own retry budget (worst case ~3×5s plus
/// backoff) fits inside this generous outer bound; the outer timeout is a
/// last-resort hang guard, NOT the primary per-attempt limit. Documented
/// behavior: per-attempt limits come from the SDK `TimeoutConfig`; the
/// 30s bound is the total wall-clock ceiling for one call.
const KMS_CALL_TIMEOUT: Duration = Duration::from_secs(30);
const KMS_ATTEMPT_TIMEOUT: Duration = Duration::from_secs(5);
const KMS_MAX_ATTEMPTS: u32 = 3;

/// `AccessDeniedException` is not a modeled variant in this SDK generation;
/// it arrives as `Unhandled` carrying this error code.
const ACCESS_DENIED_CODE: &str = "AccessDeniedException";

/// Seam the versioned-key-file loader uses to unwrap wrapped versions.
/// Abstracts the real [`KmsWrapper`] (AWS) from the in-memory fake in tests.
pub trait KmsBackend: Send + Sync {
    fn wrap(&self, plaintext: &[u8]) -> Result<Vec<u8>, SecretError>;
    fn unwrap(&self, ciphertext: &[u8]) -> Result<Vec<u8>, SecretError>;
}

/// Factory that builds a [`KmsBackend`] bound to a given install identity.
/// The install id travels inside the key file, so the backend can only be
/// constructed once the file's `install_id` is known — hence a factory
/// instead of a pre-built backend in the process-wide cell below.
pub type KmsFactory =
    Arc<dyn Fn(&str) -> Result<Arc<dyn KmsBackend>, SecretError> + Send + Sync>;

/// Process-wide KMS key-lifecycle state (design decision on the review
/// finding "no new global mutable state beyond the extended OnceLock
/// cell"): the backend factory and the sync bridge are the two halves of
/// ONE piece of process-wide key-lifecycle state, so they live together
/// in a single global `OnceLock` cell, mirroring the `MASTER_KEY_CACHE`
/// cell pattern in `secrets.rs`. Only the factory slot is mutable
/// (`RwLock<Option<KmsFactory>>`, swapped by config reload); the bridge
/// handle is write-once infrastructure, created lazily inside the same
/// cell on the first bridged call (local mode never spawns the thread).
/// No other global mutable state is introduced by this module.
struct KmsState {
    factory: RwLock<Option<KmsFactory>>,
    bridge: OnceLock<std::sync::mpsc::Sender<BoxFuture>>,
}

type BoxFuture = Pin<Box<dyn std::future::Future<Output = ()> + Send>>;

static KMS_STATE: OnceLock<KmsState> = OnceLock::new();

fn kms_state() -> &'static KmsState {
    KMS_STATE.get_or_init(|| KmsState {
        factory: RwLock::new(None),
        bridge: OnceLock::new(),
    })
}

/// Install (or clear, with `None`) the process-wide KMS backend factory.
pub fn set_factory(factory: Option<KmsFactory>) {
    if let Ok(mut guard) = kms_state().factory.write() {
        *guard = factory;
    }
}

/// Configure the process-wide KMS backend factory from
/// `secrets.master_key.kms`: enabled → a factory bound to `key_id`;
/// disabled → none. Called by the startup/config layer before the first
/// master-key load; the loader treats a missing factory as "KMS disabled".
pub fn configure_from_config(cfg: &crate::config::KmsConfig) {
    set_factory(cfg.enabled.then(|| factory_from_config(cfg.clone())));
}

pub(crate) fn configured_factory() -> Option<KmsFactory> {
    kms_state()
        .factory
        .read()
        .ok()
        .and_then(|guard| guard.clone())
}

/// The KMS encryption context bound to `install_id` (Req 4.3).
pub fn encryption_context_for(install_id: &str) -> HashMap<String, String> {
    let mut context = HashMap::with_capacity(2);
    context.insert("purpose".to_string(), WRAP_PURPOSE.to_string());
    context.insert("install_id".to_string(), install_id.to_string());
    context
}

/// True when the test-only `AI_GATEWAY_KMS_ENDPOINT_URL` override may be
/// honored: debug builds (test profile) or an explicit operator opt-in via
/// `AI_GATEWAY_ALLOW_KMS_ENDPOINT_OVERRIDE=1`. Release builds without the
/// opt-in ignore the endpoint env entirely.
fn kms_endpoint_override_allowed() -> bool {
    cfg!(debug_assertions)
        || std::env::var(KMS_ENDPOINT_OVERRIDE_ALLOW_ENV)
            .map(|value| value.trim() == "1")
            .unwrap_or(false)
}

/// Build a [`KmsFactory`] from the `secrets.master_key.kms` configuration.
/// Each install identity gets its own backend, built once through
/// [`KmsWrapper::from_config`] and then CACHED: the built AWS client is
/// reused across every subsequent `wrap`/`unwrap` call for that install
/// id, so no call ever pays client construction (or the IMDS credential
/// load) again (review finding: head-of-line blocking). Production wiring
/// for the startup/config layer.
pub fn factory_from_config(cfg: crate::config::KmsConfig) -> KmsFactory {
    let cache: RwLock<Option<(String, Arc<dyn KmsBackend>)>> = RwLock::new(None);
    Arc::new(move |install_id: &str| {
        if let Ok(guard) = cache.read() {
            if let Some((cached_id, backend)) = guard.as_ref() {
                if cached_id == install_id {
                    return Ok(backend.clone());
                }
            }
        }
        let cfg = cfg.clone();
        let install_id_owned = install_id.to_string();
        let wrapper =
            block_on(async move { KmsWrapper::from_config(&cfg, &install_id_owned).await })??;
        let backend: Arc<dyn KmsBackend> = Arc::new(wrapper);
        if let Ok(mut guard) = cache.write() {
            *guard = Some((install_id.to_string(), backend.clone()));
        }
        Ok(backend)
    })
}

/// Real AWS KMS backend: a KMS client plus the configured key reference and
/// the resolved install identity. Plaintext key material is never logged or
/// included in any error.
#[derive(Clone)]
pub struct KmsWrapper {
    client: aws_sdk_kms::Client,
    key_id: String,
    install_id: String,
}

impl KmsWrapper {
    /// Build a KMS client from the AWS default chain
    /// (`aws_config::defaults(BehaviorVersion::latest())`) bound to
    /// `cfg.key_id` and `install_id`.
    ///
    /// Timeouts/retries (review findings): the `aws_config` load itself is
    /// bounded by [`KMS_CALL_TIMEOUT`] — an IMDS credential probe can
    /// otherwise stall for minutes and, because the sync bridge runs calls
    /// FIFO, block every KMS call process-wide. The SDK client gets an
    /// explicit bounded policy instead of relying on the outer timeout:
    /// per-attempt timeouts of [`KMS_ATTEMPT_TIMEOUT`] (connect, read,
    /// attempt) and up to [`KMS_MAX_ATTEMPTS`] attempts following the AWS
    /// SDK default standard retry strategy (R8.4), so transient throttling
    /// is retried INSIDE the call rather than cut off and mapped to a
    /// terminal `KmsUnavailable`. The outer 30s timeout on the call site
    /// is only a hang guard over that whole budget.
    ///
    /// When `AI_GATEWAY_KMS_ENDPOINT_URL` is set it replaces the endpoint —
    /// but only in debug builds or with
    /// `AI_GATEWAY_ALLOW_KMS_ENDPOINT_OVERRIDE=1` ([`kms_endpoint_override_allowed`]).
    pub async fn from_config(
        cfg: &crate::config::KmsConfig,
        install_id: &str,
    ) -> Result<Self, SecretError> {
        let loader = aws_config::defaults(BehaviorVersion::latest())
            .retry_config(
                aws_config::retry::RetryConfig::standard().with_max_attempts(KMS_MAX_ATTEMPTS),
            )
            .timeout_config(
                aws_config::timeout::TimeoutConfig::builder()
                    .connect_timeout(KMS_ATTEMPT_TIMEOUT)
                    .read_timeout(KMS_ATTEMPT_TIMEOUT)
                    .operation_attempt_timeout(KMS_ATTEMPT_TIMEOUT)
                    .build(),
            );
        let loader = match std::env::var(KMS_ENDPOINT_ENV) {
            Ok(endpoint) if !endpoint.trim().is_empty() && kms_endpoint_override_allowed() => {
                loader.endpoint_url(endpoint)
            }
            _ => loader,
        };
        let sdk_config = tokio::time::timeout(KMS_CALL_TIMEOUT, loader.load())
            .await
            .map_err(|_| timeout_error("client construction"))?;

        Ok(Self {
            client: aws_sdk_kms::Client::new(&sdk_config),
            key_id: cfg.key_id.clone(),
            install_id: install_id.to_string(),
        })
    }

    fn encryption_context(&self) -> HashMap<String, String> {
        encryption_context_for(&self.install_id)
    }

    /// KMS `Encrypt` the master-key material under the configured key with
    /// the install-bound encryption context. The outer timeout is a hang
    /// guard over the SDK's own retry/attempt-timeout budget (see
    /// [`KmsWrapper::from_config`]).
    pub async fn wrap(&self, plaintext: &[u8]) -> Result<Vec<u8>, SecretError> {
        let call = async {
            self.client
                .encrypt()
                .key_id(self.key_id.clone())
                .plaintext(aws_sdk_kms::primitives::Blob::new(plaintext.to_vec()))
                .set_encryption_context(Some(self.encryption_context()))
                .send()
                .await
        };
        let output = tokio::time::timeout(KMS_CALL_TIMEOUT, call)
            .await
            .map_err(|_| timeout_error("Encrypt"))?
            .map_err(|e| map_encrypt_error(e, &self.key_id))?;

        output
            .ciphertext_blob
            .map(|blob| blob.as_ref().to_vec())
            .ok_or_else(|| SecretError::KmsUnavailable("Encrypt returned no ciphertext blob".into()))
    }

    /// KMS `Decrypt` a wrapped master-key version with the same encryption
    /// context `wrap` used. The outer timeout is a hang guard over the
    /// SDK's own retry/attempt-timeout budget (see
    /// [`KmsWrapper::from_config`]). Every failure path increments the
    /// process-wide `master_key_kms_unwrap_failures_total` counter.
    pub async fn unwrap(&self, ciphertext: &[u8]) -> Result<Vec<u8>, SecretError> {
        let result = self.unwrap_inner(ciphertext).await;
        if result.is_err() {
            record_kms_unwrap_failure();
        }
        result
    }

    async fn unwrap_inner(&self, ciphertext: &[u8]) -> Result<Vec<u8>, SecretError> {
        let call = async {
            self.client
                .decrypt()
                .ciphertext_blob(aws_sdk_kms::primitives::Blob::new(ciphertext.to_vec()))
                .set_encryption_context(Some(self.encryption_context()))
                .send()
                .await
        };
        let output = tokio::time::timeout(KMS_CALL_TIMEOUT, call)
            .await
            .map_err(|_| timeout_error("Decrypt"))?
            .map_err(|e| map_decrypt_error(e, &self.key_id))?;

        output
            .plaintext
            .map(|blob| blob.as_ref().to_vec())
            .ok_or_else(|| SecretError::KmsUnavailable("Decrypt returned no plaintext".into()))
    }
}

impl KmsBackend for KmsWrapper {
    fn wrap(&self, plaintext: &[u8]) -> Result<Vec<u8>, SecretError> {
        let wrapper = self.clone();
        let plaintext = plaintext.to_vec();
        block_on(async move { wrapper.wrap(&plaintext).await })?
    }

    fn unwrap(&self, ciphertext: &[u8]) -> Result<Vec<u8>, SecretError> {
        let wrapper = self.clone();
        let ciphertext = ciphertext.to_vec();
        block_on(async move { wrapper.unwrap(&ciphertext).await })?
    }
}

/// Sync bridge for the sync file-load path. Runs the future on a dedicated
/// OS thread owning a private current-thread tokio runtime — never the
/// ambient runtime, because `Runtime::block_on` panics inside an async
/// context and the loader is reached from sync code that may itself run
/// inside one (e.g. config normalization in an admin handler). The bridge
/// thread is created lazily with the process-wide [`KMS_STATE`] cell (one
/// global, shared with the factory slot — see [`KmsState`]); calls are
/// executed one at a time in FIFO order. Documented seam per design
/// Component 2.
pub(crate) fn block_on<F>(fut: F) -> Result<F::Output, SecretError>
where
    F: std::future::Future + Send + 'static,
    F::Output: Send + 'static,
{
    let sender = kms_state().bridge.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<BoxFuture>();
        std::thread::Builder::new()
            .name("kms-bridge".into())
            .spawn(move || {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("KMS bridge runtime builds");
                for fut in rx {
                    runtime.block_on(fut);
                }
            })
            .expect("KMS bridge thread spawns");
        tx
    });

    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let payload = async move {
        let _ = result_tx.send(fut.await);
    };
    let payload: BoxFuture = Box::pin(payload);
    sender
        .send(payload)
        .map_err(|_| SecretError::KmsUnavailable("KMS bridge thread is unavailable".into()))?;
    result_rx
        .recv()
        .map_err(|_| SecretError::KmsUnavailable("KMS bridge thread dropped the call".into()))
}

/// Timeout error for a KMS `operation` that exceeded the outer hang-guard
/// budget [`KMS_CALL_TIMEOUT`] (the SDK's per-attempt timeouts and retries
/// already ran inside it).
fn timeout_error(operation: &str) -> SecretError {
    SecretError::KmsUnavailable(format!(
        "{operation} exceeded the {}s hang-guard budget (SDK retries and per-attempt timeouts are inside it)",
        KMS_CALL_TIMEOUT.as_secs()
    ))
}

/// Map a KMS `Encrypt` failure to an actionable [`SecretError`]:
/// `AccessDeniedException` (unmodeled, matched by error code) maps to
/// `KmsAccessDenied`, whose message names the key reference and the
/// missing permission; `NotFoundException` (wrong key reference) maps to
/// `KmsUnavailable` with a message naming the key and the config knob;
/// everything else — timeouts, throttling, internal errors, network
/// failures — is `KmsUnavailable`.
/// Never includes plaintext key material: only the key reference and the
/// service's own error text.
fn map_encrypt_error(
    error: aws_sdk_kms::error::SdkError<EncryptError>,
    key_id: &str,
) -> SecretError {
    use aws_sdk_kms::error::SdkError;

    if let SdkError::ServiceError(service) = &error {
        match service.err() {
            EncryptError::NotFoundException(_) => {
                return SecretError::KmsUnavailable(key_not_found_message(key_id));
            }
            err if err.code() == Some(ACCESS_DENIED_CODE) => {
                return SecretError::KmsAccessDenied(key_id.to_string());
            }
            _ => {}
        }
    }
    SecretError::KmsUnavailable(format!(
        "Encrypt failed for key {key_id}: {}",
        DisplayErrorContext(&error)
    ))
}

/// Map a KMS `Decrypt` failure with the same policy as
/// [`map_encrypt_error`]. An encryption-context mismatch is rejected
/// service-side (as `AccessDeniedException`) and surfaces as
/// `KmsAccessDenied`, which the variant's message makes actionable;
/// a `NotFoundException` means the configured key reference is wrong.
fn map_decrypt_error(
    error: aws_sdk_kms::error::SdkError<DecryptError>,
    key_id: &str,
) -> SecretError {
    use aws_sdk_kms::error::SdkError;

    if let SdkError::ServiceError(service) = &error {
        match service.err() {
            DecryptError::NotFoundException(_) => {
                return SecretError::KmsUnavailable(key_not_found_message(key_id));
            }
            err if err.code() == Some(ACCESS_DENIED_CODE) => {
                return SecretError::KmsAccessDenied(key_id.to_string());
            }
            _ => {}
        }
    }
    SecretError::KmsUnavailable(format!(
        "Decrypt failed for key {key_id}: {}",
        DisplayErrorContext(&error)
    ))
}

/// Message for a wrong key reference (review finding: mapping
/// `NotFoundException` to `KmsAccessDenied` with an "ensure kms:Encrypt/
/// kms:Decrypt" hint is misleading). Names the key reference and points at
/// the config knob, the key's existence and its region.
fn key_not_found_message(key_id: &str) -> String {
    format!(
        "AWS KMS key not found: {key_id}. Verify secrets.master_key.kms.key_id (alias, key ID or ARN), that the key exists, and that it lives in the configured region"
    )
}

/// Increment the process-wide `master_key_kms_unwrap_failures_total`
/// counter on every KMS unwrap failure (master-key-kms-rotation Req 5.3).
///
/// Reachability note: the sync key-load path (and the offline rotation
/// CLI) has NO `AppState`/`Metrics` instance, so this uses the same
/// pattern as other counters reachable from non-request paths: a
/// process-global atomic published by the metrics module
/// (`metrics::kms_unwrap_failures`), which `Metrics::snapshot`/
/// `write_master_key_prometheus` read. The `master_key_kms_unwrap_failed`
/// tracing event in `secrets.rs` remains the structured-log channel; the
/// counter is the aggregate channel.
fn record_kms_unwrap_failure() {
    crate::metrics::record_kms_unwrap_failure();
}

/// In-memory fake KMS for unit tests: round-trips wrap/unwrap with the real
/// context binding and rejects a context mismatch like the service does.
/// No AWS access; not compiled into release builds.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    /// Blob store shared by every fake bound to the same key reference, so
    /// a blob wrapped through one factory-built backend unwraps through
    /// another (as with a real KMS key).
    pub(crate) struct FakeKmsStore {
        blobs: Mutex<HashMap<String, (Vec<u8>, HashMap<String, String>)>>,
        pub(crate) unwrap_calls: AtomicUsize,
    }

    /// Takes the shared lock that serializes every test mutating the
    /// process-wide KMS factory cell (parent loader tests included).
    pub(crate) fn lock_factory_cell(
    ) -> std::sync::MutexGuard<'static, ()> {
        crate::secrets::test_support::kms_factory_test_lock()
    }

    impl FakeKmsStore {
        pub(crate) fn new() -> Self {
            Self {
                blobs: Mutex::new(HashMap::new()),
                unwrap_calls: AtomicUsize::new(0),
            }
        }
    }

    pub(crate) struct FakeKms {
        key_id: String,
        install_id: String,
        pub(crate) store: Arc<FakeKmsStore>,
    }

    impl FakeKms {
        pub(crate) fn new(key_id: &str, install_id: &str) -> Self {
            Self::in_store(Arc::new(FakeKmsStore::new()), key_id, install_id)
        }

        pub(crate) fn in_store(
            store: Arc<FakeKmsStore>,
            key_id: &str,
            install_id: &str,
        ) -> Self {
            Self {
                key_id: key_id.to_string(),
                install_id: install_id.to_string(),
                store,
            }
        }

        /// Build a factory that creates fakes on `store` bound to the
        /// requested install identity — the same shape as
        /// [`factory_from_config`].
        pub(crate) fn factory(key_id: &str, store: Arc<FakeKmsStore>) -> KmsFactory {
            let key_id = key_id.to_string();
            Arc::new(move |install_id: &str| {
                Ok(Arc::new(FakeKms::in_store(
                    store.clone(),
                    &key_id,
                    install_id,
                )) as Arc<dyn KmsBackend>)
            })
        }
    }

    impl KmsBackend for FakeKms {
        fn wrap(&self, plaintext: &[u8]) -> Result<Vec<u8>, SecretError> {
            let mut blobs = self.store.blobs.lock().expect("fake kms lock");
            let token = format!("{}:{}:{}", self.key_id, self.install_id, blobs.len());
            blobs.insert(
                token.clone(),
                (plaintext.to_vec(), encryption_context_for(&self.install_id)),
            );
            Ok(token.into_bytes())
        }

        fn unwrap(&self, ciphertext: &[u8]) -> Result<Vec<u8>, SecretError> {
            self.store
                .unwrap_calls
                .fetch_add(1, Ordering::SeqCst);
            let Ok(token) = std::str::from_utf8(ciphertext) else {
                return Err(SecretError::KmsAccessDenied(self.key_id.clone()));
            };
            let blobs = self.store.blobs.lock().expect("fake kms lock");
            match blobs.get(token) {
                Some((plaintext, context))
                    if context == &encryption_context_for(&self.install_id) =>
                {
                    Ok(plaintext.clone())
                }
                // Unknown blob or context (install_id) mismatch: rejected
                // exactly like the service rejects a wrong encryption
                // context.
                _ => Err(SecretError::KmsAccessDenied(self.key_id.clone())),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{lock_factory_cell, FakeKms, FakeKmsStore};
    use super::*;
    use crate::secrets::{
        decrypt_provider_secret, encrypt_provider_secret, load_or_create_master_key, test_support,
    };
    use base64::{engine::general_purpose::STANDARD, Engine};

    /// Resets the factory cell to local mode when a test finishes (also on
    /// panic, so later tests never inherit a stale factory).
    struct FactoryGuard;

    impl FactoryGuard {
        fn none() -> Self {
            set_factory(None);
            Self
        }

        fn install(factory: KmsFactory) -> Self {
            set_factory(Some(factory));
            Self
        }
    }

    impl Drop for FactoryGuard {
        fn drop(&mut self) {
            set_factory(None);
        }
    }

    fn write_wrapped_key_file(install_id: &str, wrapped_b64: &str) {
        let key_path = crate::secrets::master_key_path().expect("key path");
        let json = serde_json::json!({
            "install_id": install_id,
            "versions": [{
                "version": 1,
                "created_at": 100,
                "retired_at": null,
                "wrapped": wrapped_b64,
            }]
        });
        std::fs::write(key_path, format!("{}{json}", crate::secrets::KEY_FILE_PREFIX))
            .expect("write wrapped key file");
    }

    #[test]
    fn test_kms_wrap_unwrap_round_trip() {
        let kms = FakeKms::new("alias/obey-master", "install-a");
        let key = [7u8; 32];

        let wrapped = kms.wrap(&key).expect("wrap succeeds");
        assert_ne!(wrapped, key.to_vec(), "wrapped blob must not be plaintext");

        let unwrapped = kms.unwrap(&wrapped).expect("unwrap succeeds");
        assert_eq!(unwrapped, key.to_vec());
    }

    #[test]
    fn test_kms_context_mismatch_rejected() {
        let store = Arc::new(FakeKmsStore::new());
        let wrapper = FakeKms::in_store(store.clone(), "alias/obey-master", "install-a");
        let wrapped = wrapper.wrap(&[9u8; 32]).expect("wrap succeeds");

        // A different install identity must not unwrap the blob: the
        // encryption context (install_id) is additional authenticated data.
        let other = FakeKms::in_store(store, "alias/obey-master", "install-b");
        let err = other.unwrap(&wrapped).expect_err("context mismatch rejected");
        assert!(matches!(err, SecretError::KmsAccessDenied(_)));
    }

    #[test]
    fn test_kms_access_denied_names_key_reference() {
        let err = SecretError::KmsAccessDenied("alias/obey-master".to_string());
        let message = err.to_string();
        assert!(
            message.contains("alias/obey-master"),
            "message names the key: {message}"
        );
        assert!(
            message.contains("kms:Encrypt") && message.contains("kms:Decrypt"),
            "message names the missing permissions: {message}"
        );
    }

    #[test]
    fn test_kms_unavailable_message_is_actionable() {
        let err = SecretError::KmsUnavailable("timed out".to_string());
        let message = err.to_string();
        assert!(message.contains("AWS KMS is unavailable"), "{message}");
        assert!(message.contains("AI_GATEWAY_KMS_ENDPOINT_URL"), "{message}");
    }

#[test]
fn test_kms_timeout_maps_to_unavailable() {
// The wrapper's outer-timeout path: a call exceeding the hang-guard
// budget maps to KmsUnavailable — never a hang, panic, or silent fallback.
block_on(async {
let never = std::future::pending::<Result<Vec<u8>, SecretError>>();
let mapped = match tokio::time::timeout(Duration::from_millis(20), never).await {
Ok(inner) => inner,
Err(_) => Err(timeout_error("Decrypt")),
};
assert!(matches!(mapped, Err(SecretError::KmsUnavailable(_))));
})
.expect("bridge survives a timed-out future");
}

#[test]
fn test_kms_not_found_names_key_and_config_knob() {
// A wrong key reference is NOT an access-denied problem: the message
// must name the key, the config knob, and the region check.
let message = key_not_found_message("alias/obey-master");
assert!(message.contains("alias/obey-master"), "{message}");
assert!(message.contains("secrets.master_key.kms.key_id"), "{message}");
assert!(message.contains("region"), "{message}");
assert!(
!message.contains("kms:Encrypt"),
"not-found must not carry the permission hint: {message}"
);
}

    #[test]
    fn test_kms_fake_tracks_unwrap_calls() {
        let kms = FakeKms::new("alias/obey-master", "install-a");
        let wrapped = kms.wrap(&[1u8; 32]).unwrap();
        kms.unwrap(&wrapped).unwrap();
        kms.unwrap(&wrapped).unwrap();
        assert_eq!(kms.store.unwrap_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[test]
    fn test_kms_encryption_context_shape() {
        let context = encryption_context_for("install-a");
        assert_eq!(context.get("purpose").map(String::as_str), Some(WRAP_PURPOSE));
        assert_eq!(
            context.get("install_id").map(String::as_str),
            Some("install-a")
        );
        assert_eq!(context.len(), 2);
    }

    #[test]
    fn test_kms_factory_builds_backend_per_install_id() {
        let store = Arc::new(FakeKmsStore::new());
        let factory = FakeKms::factory("alias/obey-master", store);
        let backend = factory("install-a").expect("factory builds a backend");
        let wrapped = backend.wrap(&[5u8; 32]).expect("wrap through factory backend");
        assert_eq!(backend.unwrap(&wrapped).unwrap(), [5u8; 32].to_vec());

        let other = factory("install-b").expect("factory builds a backend");
        let err = other.unwrap(&wrapped).expect_err("install-bound backend rejects the blob");
        assert!(matches!(err, SecretError::KmsAccessDenied(_)));
    }

    #[test]
    fn test_kms_wrapped_file_load_fails_when_kms_disabled() {
        let _lock = lock_factory_cell();
        let _guard = FactoryGuard::none();
        let _dir = test_support::scoped_data_dir();
        write_wrapped_key_file("install-a", &STANDARD.encode([1u8; 64]));

        let err = load_or_create_master_key().expect_err("wrapped file refused without KMS");
        assert!(matches!(err, SecretError::KmsWrappedButDisabled), "{err:?}");
        let message = err.to_string();
        assert!(
            message.contains("secrets.master_key.kms.enabled"),
            "error names the config knob: {message}"
        );

        // Fail-fast leaves the wrapped file untouched (never overwritten).
        let key_path = crate::secrets::master_key_path().unwrap();
        let on_disk = std::fs::read_to_string(&key_path).unwrap();
        assert!(on_disk.contains("wrapped"), "file still wrapped: {on_disk}");
    }

    #[test]
    fn test_kms_wrapped_file_loads_via_configured_backend() {
        let _lock = lock_factory_cell();
        let store = Arc::new(FakeKmsStore::new());
        let _guard =
            FactoryGuard::install(FakeKms::factory("alias/obey-master", store.clone()));
        let _dir = test_support::scoped_data_dir();

        let key = [7u8; 32];
        let wrapper = FakeKms::in_store(store.clone(), "alias/obey-master", "install-a");
        let wrapped = STANDARD.encode(wrapper.wrap(&key).expect("wrap fixture"));
        write_wrapped_key_file("install-a", &wrapped);

        let loaded = load_or_create_master_key().expect("wrapped file loads through KMS");
        assert_eq!(loaded, key);
        // One unwrap per version at load; the process-wide cache serves
        // every later call without further KMS round-trips.
        assert_eq!(store.unwrap_calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        load_or_create_master_key().unwrap();
        assert_eq!(store.unwrap_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

        // Req 4.1: plaintext never lands on disk — the file keeps only the
        // wrapped blob.
        let key_path = crate::secrets::master_key_path().unwrap();
        let on_disk = std::fs::read_to_string(&key_path).unwrap();
        assert!(!on_disk.contains(&STANDARD.encode(key)));

        // Secrets encrypted with the unwrapped key round-trip.
        let ciphertext = encrypt_provider_secret("kms-protected-secret").unwrap();
        assert_eq!(
            decrypt_provider_secret(&ciphertext).unwrap(),
            "kms-protected-secret"
        );
    }

    #[test]
    fn test_kms_plaintext_file_tolerated_while_enabled() {
        // Migration case (task 6 wraps on apply): an all-plaintext file
        // loads with zero KMS calls even while KMS is enabled.
        let _lock = lock_factory_cell();
        let store = Arc::new(FakeKmsStore::new());
        let _guard =
            FactoryGuard::install(FakeKms::factory("alias/obey-master", store.clone()));
        let _dir = test_support::scoped_data_dir();

        load_or_create_master_key().expect("plaintext file loads with KMS enabled");
        assert_eq!(store.unwrap_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
    }
}
