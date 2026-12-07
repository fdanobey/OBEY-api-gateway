//! Portable apply pipeline for the update subsystem (update-system
//! spec, task 5; requirements 4.1-4.7, 7.1-7.5).
//!
//! The pipeline is all-or-nothing: every pre-swap failure (download,
//! checksum, extraction, staging, drain) leaves the running binary
//! and the process state untouched, so the gateway keeps serving.
//! Only the staging directory is ever writable; protected files
//! (config.yaml, logs.db, secrets, data dirs) are never touched.
//!
//! Steps (req 4.1-4.2, 7.1-7.5):
//! 1. acquire the apply mutex for the whole pipeline (concurrent
//!    triggers are rejected as in-progress, req 7.5),
//! 2. stream the asset to a staging dir next to the install dir
//!    under a hard 512 MB cap (req 7.3),
//! 3. verify sha256 fail-closed (req 4.1, 7.4),
//! 4. extract path-safely: no absolute paths, no `..` components, no
//!    symlink entries (req 7.3; the ONNX `UnsafeDestination`
//!    precedent),
//! 5. set `shutting_down` and await in-flight drain within the
//!    graceful-shutdown window (req 4.2),
//! 6. back up the current binary, swap via `self-replace`, and
//! 7. arm the restart through an injectable `Rebooter` (production
//! spawns the successor with original args and the ORIGINAL process
//! cwd — never exits inline; the caller surfaces the outcome and
//! performs the graceful exit, or logs restart intent under a
//! service manager; tests use a mock — no real spawn).

//! Installer and docker variants (task 6, requirements 5.1-5.3,
//! 3.4): the installer pipeline reuses download+verify staging,
//! verifies sha256 BEFORE any launch (fail-closed abort, no state
//! change), then hands off to the Inno installer with silent flags
//! via an injectable [`CommandSpawner`]; a launch failure keeps the
//! current version serving. Docker refuses apply outright with pull
//! guidance (informational only, never in-place).
//!
//! Startup hygiene (task 11, req 4.6): [`cleanup_stale`] removes
//! stale staging dirs and all but the newest rollback backup; the
//! gateway calls it once at startup before serving. Apply outcomes
//! emit structured `update-applied` / `update-handed-off` /
//! `update-failed` tracing events (req 4.3, 3.6) with user-safe
//! fields only — no secrets, no credential-bearing URLs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use semver::Version;
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::sync::Mutex;

use crate::active_requests::ActiveRequestRegistry;
use crate::updates::install_mode::InstallMode;
use crate::updates::manifest::{Asset, AssetKind, Manifest, Platform};

/// Hard cap on a downloaded update artifact (req 7.3).
pub const MAX_ASSET_BYTES: u64 = 512 * 1024 * 1024;

/// How long the drain step waits for in-flight requests to finish
/// before swapping anyway (bounded, mirroring the gateway's
/// graceful-shutdown window; the swap proceeds after it expires).
pub const DRAIN_TIMEOUT: Duration = Duration::from_secs(10);

/// Prefix for update staging dirs (task 11's startup cleanup finds
/// stale ones by this prefix, req 4.6).
pub const UPDATE_STAGING_PREFIX: &str = ".ai-gateway-update-";

/// Marker infix of rollback backup names: `{exe}.bak-{version}`
/// adjacent to the install dir (req 7.1).
pub const UPDATE_BACKUP_MARKER: &str = ".bak-";

/// Exact Inno Setup silent flags (req 5.1): no user interaction, no
/// restart prompts.
pub const INNO_SILENT_FLAGS: [&str; 3] = ["/SILENT", "/SP-", "/NORESTART"];

/// Docker refusal message (req 3.4): informational-only guidance,
/// never an in-place apply attempt.
pub const DOCKER_APPLY_REFUSED_MESSAGE: &str =
"running in Docker; pull the new image (the gateway never updates itself in place)";

#[derive(Debug, Clone, PartialEq, Error)]
pub enum ApplyError {
    #[error("an update is already in progress")]
    InProgress,
    #[error("update artifact download failed")]
    Download,
    #[error("update artifact exceeds the 512 MB download cap")]
    TooLarge,
    #[error("update artifact checksum mismatch")]
    ChecksumMismatch,
    #[error("update artifact archive is invalid or unsafe: {0}")]
    UnsafeArchive(&'static str),
    #[error("could not stage the update: {0}")]
    Staging(String),
    #[error("could not back up the current binary: {0}")]
    Backup(String),
    #[error("could not replace the binary: {0}")]
    Swap(String),
    #[error("could not restart after the swap: {0}")]
    Restart(String),
    #[error("could not launch the installer hand-off: {0}")]
    InstallerLaunch(String),
}

/// Which archive format an asset uses, derived from platform × kind
/// (design: windows-portable→zip, linux-portable→tar.gz;
/// installer-kind assets are task 6's hand-off, never extracted).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetFormat {
    Zip,
    TarGz,
}

impl AssetFormat {
    pub fn for_asset(asset: &Asset) -> Option<Self> {
        match (asset.platform, asset.kind) {
            (Platform::WindowsX86_64, AssetKind::Portable) => Some(Self::Zip),
            (Platform::LinuxX86_64, AssetKind::Portable) => Some(Self::TarGz),
            (_, AssetKind::Installer) => None,
        }
    }
}

/// Result of a successful portable apply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    pub from_version: String,
    pub to_version: String,
    /// Backup file created adjacent to the install dir (the old
    /// binary, kept for manual rollback, req 7.1).
    pub backup_path: PathBuf,
    /// Manual rollback procedure shown to operators (req 7.1).
    pub rollback_procedure: String,
    /// Report-then-exit marker (R1 contract, mirrors
    /// [`HandedOff::exit_after_handoff`]): true when the restart was
    /// armed (service-manager intent logged or successor spawned) and
    /// the caller must surface this outcome BEFORE performing the
    /// graceful exit — the exit is the caller's job, never done
    /// inline inside `apply_update`. False when the reboot itself
    /// failed (the gateway keeps serving; recovery text is appended).
    pub exit_after_apply: bool,
}

/// Uniform result for apply triggers so the admin routes (task 7)
/// can surface outcomes without restructuring.
///
/// - [`Applied`]: portable swap completed; `exit_after_apply`
/// marks whether the restart was armed and the caller must
/// surface the outcome before performing the graceful exit (R1).
/// - [`HandedOff`]: installer hand-off completed; the gateway is
///   exiting gracefully as part of the hand-off. The outcome is
///   returned BEFORE the exit is performed (req 5.2:
///   report-then-exit), via the `exit_after_handoff` marker.
/// - [`DockerRefused`]: informational-only refusal with pull
///   guidance (req 3.4); no apply was attempted.
/// - [`Failed`] with [`ApplyError::InstallerLaunch`]: the installer
///   failed to launch; the gateway keeps serving (req 5.3).
#[derive(Debug, Clone, PartialEq)]
pub enum ApplyOutcome {
    Applied(Applied),
    InProgress,
    HandedOff(HandedOff),
    DockerRefused(DockerRefused),
    Failed(ApplyError),
}

/// Result of a completed installer hand-off (req 5.1-5.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HandedOff {
    pub from_version: String,
    pub to_version: String,
    /// The verified installer executable that was launched.
    pub installer_path: PathBuf,
    /// Report-then-exit marker (req 5.2): true means the caller
    /// must surface/record this outcome BEFORE the process exits.
    /// Production exits after returning (the admin route, task 7,
    /// records the hand-off first); tests assert the flag without
    /// any exit.
    pub exit_after_handoff: bool,
    /// Human-readable hand-off description surfaced via the admin
    /// API (task 7).
    pub message: String,
}

/// Docker refusal (req 3.4): informational only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerRefused {
    /// Guidance text telling the operator to pull the new image.
    pub message: String,
}

/// Injectable downloader so unit tests never touch the network.
#[async_trait::async_trait]
pub trait AssetDownloader: Send + Sync {
    /// Streams the asset bytes to `destination`, enforcing
    /// `max_bytes` while streaming. Returns a user-safe error
    /// message on failure (no secrets, no credential-bearing URLs).
    async fn download(
        &self,
        url: &str,
        destination: &Path,
        max_bytes: u64,
    ) -> Result<(), String>;
}

/// Production reqwest-backed downloader: HTTPS-only (including
/// redirects), streaming, cap enforced while streaming.
pub struct HttpAssetDownloader {
    client: reqwest::Client,
}

impl HttpAssetDownloader {
 pub fn new() -> Result<Self, ApplyError> {
 reqwest::Client::builder()
 .https_only(true)
 .retry(reqwest::retry::never())
 .referer(false)
 // B10: a total deadline bounds slow-drip servers that would
 // otherwise hold the apply gate for days (read_timeout alone
 // only bounds inter-chunk gaps).
 .timeout(Duration::from_secs(900))
 .read_timeout(Duration::from_secs(120))
 .build()
 .map(|client| Self { client })
 .map_err(|_| ApplyError::Download)
 }
}

impl Default for HttpAssetDownloader {
    fn default() -> Self {
        Self::new().expect("reqwest client builder should not fail")
    }
}

#[async_trait::async_trait]
impl AssetDownloader for HttpAssetDownloader {
    async fn download(
        &self,
        url: &str,
        destination: &Path,
        max_bytes: u64,
    ) -> Result<(), String> {
        let response = self.client.get(url).send().await.map_err(|error| {
            tracing::warn!(timeout = error.is_timeout(), "update artifact request failed");
            "update artifact download failed".to_owned()
        })?;
        if !response.status().is_success() {
            return Err(format!("upstream HTTP {}", response.status()));
        }
        if response.url().scheme() != "https" {
            return Err("asset redirect resolved to a non-HTTPS URL".to_owned());
        }
        if response
            .content_length()
            .is_some_and(|length| length > max_bytes)
        {
            return Err("update artifact exceeds the download cap".to_owned());
        }
        let mut file = tokio::fs::File::create(destination)
            .await
            .map_err(|error| format!("could not create staging file: {error}"))?;
        let mut received = 0u64;
        let mut stream = response.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|_| "update artifact download failed".to_owned())?;
            received = received.saturating_add(chunk.len() as u64);
            if received > max_bytes {
                let _ = tokio::fs::remove_file(destination).await;
                return Err("update artifact exceeds the download cap".to_owned());
            }
            file.write_all(&chunk)
                .await
                .map_err(|error| format!("could not write staging file: {error}"))?;
        }
        file.flush()
            .await
            .map_err(|error| format!("could not flush staging file: {error}"))?;
        Ok(())
    }
}

/// Injectable binary swap so unit tests never replace the running
/// test binary; task 12's integration tests exercise the real
/// `self-replace` against a stand-in binary.
pub trait BinarySwapper: Send + Sync {
    /// Replaces the running executable with `new_binary`.
    fn swap(&self, new_binary: &Path) -> Result<(), String>;
}

/// Production swap via the `self-replace` crate.
pub struct SelfReplaceSwapper;

impl BinarySwapper for SelfReplaceSwapper {
    fn swap(&self, new_binary: &Path) -> Result<(), String> {
        #[cfg(any(windows, unix))]
        {
            self_replace::self_replace(new_binary)
                .map_err(|error| format!("self-replace failed: {error}"))
        }
        // self-replace supports Windows and Unix; other platforms are
        // out of scope for this gateway's builds (minimal gate).
        #[cfg(not(any(windows, unix)))]
        {
            let _ = new_binary;
            Err("self-replace is unsupported on this platform".to_owned())
        }
    }
}

/// Injectable restart strategy (req 4.2). Production arms the
/// restart and RETURNS — it never exits the process itself: under a
/// service manager it logs the restart intent (the manager performs
/// the restart when the caller exits), otherwise it spawns the
/// successor process (current exe, original args, original working
/// directory) and returns. The caller surfaces the outcome first
/// (report-then-exit, req 5.2) and then performs the graceful exit;
/// tests use a mock — no real spawn ever happens in unit tests.
#[async_trait::async_trait]
pub trait Rebooter: Send + Sync {
    /// Arms the restart after a successful swap and RETURNS: the
    /// caller must surface the outcome and then perform the
    /// graceful exit. Only returns `Err` when the restart could not
    /// be armed (no exit, no successor spawned).
    async fn reboot(&self) -> Result<(), String>;
    /// Whether a service manager supervises this process (selects
    /// log-intent-instead-of-spawn in the production impl).
    fn service_managed(&self) -> bool;
}

/// Production re-exec rebooter: arms the restart and returns; the
/// exit is the caller's job (R1 contract).
pub struct ExecRebooter;

#[async_trait::async_trait]
impl Rebooter for ExecRebooter {
    async fn reboot(&self) -> Result<(), String> {
        if self.service_managed() {
            // Service-manager deployments (systemd/supervisord): arm
            // the restart by logging the intent; the manager
            // restarts the updated binary once the caller performs
            // the graceful exit. Returning without spawning — the
            // exit is the caller's job.
            tracing::info!(
                "update applied; restart armed, exit so the service manager restarts the gateway"
            );
            return Ok(());
        }
        let exe = std::env::current_exe()
            .map_err(|error| format!("could not locate the running executable: {error}"))?;
        // The successor must run with the ORIGINAL process working
        // directory (R4): a relative `--config ./x.yaml` resolves
        // against the cwd the operator launched from, not the exe's
        // parent dir. Captured before spawning.
        let cwd = std::env::current_dir()
            .map_err(|error| format!("could not determine the current working directory: {error}"))?;
        let mut command = std::process::Command::new(&exe);
        command.args(std::env::args_os().skip(1)).current_dir(&cwd);
        // New process group so the successor does not receive this
        // console's Ctrl-C (Windows only; a no-op concern on Unix
        // where exec-style restarts are the norm and we spawn+exit).
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            let _ = command.creation_flags(CREATE_NEW_PROCESS_GROUP);
        }
        command
            .spawn()
            .map_err(|error| format!("could not restart the gateway: {error}"))?;
        // Armed, not exited: the caller surfaces the outcome first
        // (report-then-exit, req 5.2) and then performs the graceful
        // exit (R1 contract).
        tracing::info!("update applied; successor started, restart armed for the caller to exit");
        Ok(())
    }

    fn service_managed(&self) -> bool {
        crate::updates::install_mode::service_managed()
    }
}

/// Anything that can drain the gateway before the swap (req 4.2).
#[async_trait::async_trait]
pub trait Drainer: Send + Sync {
    /// Sets the `shutting_down` flag (health endpoint reports 503 per
    /// existing semantics) and awaits in-flight drain within the
    /// graceful-shutdown window. Never blocks forever.
    async fn drain(&self) -> Result<(), String>;
    /// Clears the `shutting_down` flag (R2): called on post-drain
    /// failure paths so a failed apply does not leave /health at 503
    /// forever while the gateway keeps serving (req 4.4/5.3).
    async fn reset(&self);
}

/// Production drain handle wired to the gateway's existing shutdown
/// machinery: the shared `shutting_down` flag and the in-flight
/// request registry from [`crate::gateway`].
pub struct DrainHandle {
    shutting_down: Arc<AtomicBool>,
    active_requests: Arc<ActiveRequestRegistry>,
}

impl DrainHandle {
    pub fn new(
        shutting_down: Arc<AtomicBool>,
        active_requests: Arc<ActiveRequestRegistry>,
    ) -> Self {
        Self {
            shutting_down,
            active_requests,
        }
    }
}

#[async_trait::async_trait]
impl Drainer for DrainHandle {
    async fn drain(&self) -> Result<(), String> {
        self.shutting_down.store(true, Ordering::SeqCst);
        let deadline = tokio::time::Instant::now() + DRAIN_TIMEOUT;
        while !self.active_requests.is_empty() {
            if tokio::time::Instant::now() >= deadline {
                tracing::warn!(
                    "update apply: in-flight requests did not drain within the graceful-shutdown window; swapping anyway"
                );
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(())
    }

    async fn reset(&self) {
        // R2: un-latch the shutdown flag so the health endpoint
        // recovers on a failed apply; in-flight accounting needs no
        // rewinding (drain only observes, it never evicts).
        self.shutting_down.store(false, Ordering::SeqCst);
    }
}

/// Injectable installer launcher (req 5.1) so unit tests never
/// actually spawn processes. Production uses `tokio::process`.
#[async_trait::async_trait]
pub trait CommandSpawner: Send + Sync {
    /// Launches `program` with `args`, detached (no stdin, no waited
    /// child). Returns a user-safe error message on launch failure
    /// (req 5.3: report and keep serving).
    async fn spawn(&self, program: &Path, args: &[&str]) -> Result<(), String>;
}

/// Production spawner: `tokio::process::Command`, headless (stdin
/// piped and immediately dropped so the installer never waits on
/// gateway input), stdio detached from this process.
pub struct TokioCommandSpawner;

#[async_trait::async_trait]
impl CommandSpawner for TokioCommandSpawner {
    async fn spawn(&self, program: &Path, args: &[&str]) -> Result<(), String> {
        let mut command = tokio::process::Command::new(program);
        command.args(args);
        command.stdin(std::process::Stdio::piped());
        command.stdout(std::process::Stdio::piped());
        command.stderr(std::process::Stdio::piped());
        let mut child = command.spawn().map_err(|_error| {
            tracing::warn!(program = %program.display(), "installer launch failed");
            "the installer executable could not be launched".to_owned()
        })?;
        let _ = child.stdin.take();
        let _ = child.stdout.take();
        let _ = child.stderr.take();
        Ok(())
    }
}

/// Silent flag construction (req 5.1): exact Inno flags
/// `/SILENT /SP- /NORESTART`.
pub fn inno_silent_flags() -> &'static [&'static str; 3] {
    &INNO_SILENT_FLAGS
}

/// Everything the pipeline needs; future tasks (6/7) construct this
/// without changing the entry-point surface.
#[derive(Clone)]
pub struct ApplyContext {
    /// Running version (from `CARGO_PKG_VERSION` at the call site).
    pub current_version: Version,
    /// Deployment variant (task 6 layers installer/docker on this).
    pub mode: InstallMode,
    /// Path of the running executable (injectable for tests).
    pub current_exe: PathBuf,
    /// Install directory (the running exe's parent). Staging and the
    /// rollback backup are placed adjacent to it.
    pub install_dir: PathBuf,
    /// Installer launcher (task 6). Portable runs leave it unused;
    /// production wires [`TokioCommandSpawner`].
    pub spawner: Option<Arc<dyn CommandSpawner>>,
}

impl ApplyContext {
    /// The installer launcher, or a fail-closed error for contexts
    /// that were built without one (task 7 always wires one).
    fn spawner(&self) -> Result<&dyn CommandSpawner, ApplyError> {
        self.spawner
            .as_deref()
            .ok_or_else(|| {
                ApplyError::InstallerLaunch("no installer launcher wired".to_owned())
            })
    }
}

/// Applies the applicable asset for the running platform and
/// deployment variant.
///
/// - Docker (req 3.4): refuses with pull guidance; never attempts
///   an in-place apply.
/// - Installer (req 5.1-5.3): downloads and verifies the setup exe,
///   launches it with Inno silent flags, reports the hand-off in the
///   outcome BEFORE any exit (the caller performs the graceful exit
///   after surfacing the result); a launch failure keeps the current
///   version serving.
/// - Portable: all-or-nothing swap pipeline (req 4.1-4.7); any
///   failure before the swap leaves the current binary serving
///   untouched; concurrent triggers are rejected as in-progress
///   (req 7.5) while the mutex is held for the whole pipeline.
pub async fn apply_update(
 downloader: &dyn AssetDownloader,
 swapper: Arc<dyn BinarySwapper>,
 rebooter: &dyn Rebooter,
 drainer: &dyn Drainer,
 ctx: &ApplyContext,
 apply_lock: &ApplyLock,
 platform: Platform,
 manifest: &Manifest,
) -> ApplyOutcome {
 match ctx.mode {
 InstallMode::Docker => {
 // Req 3.4: informational-only refusal with pull
 // guidance; no in-place apply is ever attempted.
 tracing::info!("update apply refused: running in Docker");
 return ApplyOutcome::DockerRefused(DockerRefused {
 message: DOCKER_APPLY_REFUSED_MESSAGE.to_owned(),
 });
 }
 InstallMode::Installer => {
 return apply_installer(downloader, drainer, ctx, apply_lock, platform, manifest).await;
 }
 InstallMode::Portable => {}
 }
 // B15: refuse apply on build targets the release pipeline does not
 // publish artifacts for (windows-x86_64 / linux-x86_64); the check
 // compiles to a constant on supported targets.
 #[cfg(not(any(
 all(windows, target_arch = "x86_64"),
 all(target_os = "linux", target_arch = "x86_64")
 )))]
 {
 return ApplyOutcome::Failed(ApplyError::UnsafeArchive(
 "updates are not supported on this build target",
 ));
 }
 let Some(asset) = manifest.asset_for(platform, AssetKind::Portable) else {
        return ApplyOutcome::Failed(ApplyError::UnsafeArchive(
            "no portable asset for this platform",
        ));
    };

    let Ok(_guard) = apply_lock.inner.try_lock() else {
        tracing::info!("update apply rejected: another apply is in progress");
        return ApplyOutcome::InProgress;
    };
    tracing::info!(version = %manifest.version, "update apply started");

    let staging = match staging_dir(&ctx.install_dir) {
        Ok(dir) => dir,
        Err(error) => return ApplyOutcome::Failed(ApplyError::Staging(error)),
    };
    let result = run_pipeline(downloader, swapper, drainer, ctx, asset, &staging, manifest, platform).await;
    let _ = std::fs::remove_dir_all(&staging);

    match result {
        Ok(mut applied) => {
            // Restart is post-swap: a restart failure does not undo
            // the swap, so the outcome stays Applied with recovery
            // guidance appended (the backup still permits rollback).
            match rebooter.reboot().await {
                Ok(()) => {
                    // Reboot armed (intent logged or successor
                    // spawned) — emit the update-applied event
                    // BEFORE returning so the structured emission
                    // completes before the caller exits (R1), and
                    // mark the outcome for report-then-exit.
                    tracing::info!(
                        event = "update-applied",
                        from = %applied.from_version,
                        to = %applied.to_version,
                        "update applied"
                    );
                    applied.exit_after_apply = true;
                    ApplyOutcome::Applied(applied)
                }
                Err(message) => {
                    // Reboot itself failed: no exit marker (the
                    // gateway keeps serving), recovery text appended.
                    applied.rollback_procedure.push_str(&format!(
                        "\nAutomatic restart failed ({message}); start the gateway manually. \
                        If the new version does not start, rename the backup over the new binary and start it again."
                    ));
                    applied.exit_after_apply = false;
                    tracing::warn!(
                        event = "update-applied",
                        restart = "failed",
                        from = %applied.from_version,
                        to = %applied.to_version,
                        reason = %message,
                        "update applied; restart failed"
                    );
                    ApplyOutcome::Applied(applied)
                }
            }
        }
        Err(error) => {
            // R2: un-latch the drain flag on post-drain failure so
            // /health does not report 503 forever while the gateway
            // keeps serving (req 4.4/5.3). Pre-drain failures never
            // latched it, so reset is safe to call unconditionally.
            drainer.reset().await;
            tracing::warn!(
                event = "update-failed",
                stage = "apply",
                reason = %error,
                "update apply failed"
            );
            ApplyOutcome::Failed(error)
        }
    }
}

/// Installer hand-off (req 5.1-5.3): download the setup exe into
/// staging, VERIFY sha256 BEFORE any launch (fail-closed abort, no
/// state change), drain, then launch with Inno silent flags via the
/// injectable spawner. Report-then-exit: the outcome (with the
/// `exit_after_handoff` marker) is returned before the caller
/// performs the graceful exit.
async fn apply_installer(
    downloader: &dyn AssetDownloader,
    drainer: &dyn Drainer,
    ctx: &ApplyContext,
    apply_lock: &ApplyLock,
    platform: Platform,
    manifest: &Manifest,
) -> ApplyOutcome {
    let Some(asset) = manifest.asset_for(platform, AssetKind::Installer) else {
        return ApplyOutcome::Failed(ApplyError::UnsafeArchive(
            "no installer asset for this platform",
        ));
    };
    let spawner = match ctx.spawner() {
        Ok(spawner) => spawner,
        Err(error) => return ApplyOutcome::Failed(error),
    };

    let Ok(_guard) = apply_lock.inner.try_lock() else {
        tracing::info!("update apply rejected: another apply is in progress");
        return ApplyOutcome::InProgress;
    };
    tracing::info!(version = %manifest.version, "installer update hand-off started");

    let staging = match staging_dir(&ctx.install_dir) {
        Ok(dir) => dir,
        Err(error) => return ApplyOutcome::Failed(ApplyError::Staging(error)),
    };

    let result = run_installer_pipeline(downloader, spawner, drainer, ctx, asset, &staging, manifest).await;
    // Staging cleanup: the installer exe has already been launched
    // (detached) when the pipeline succeeds; on any failure the
    // staged file is removed so nothing partial lingers (no state
    // change).
    let _ = std::fs::remove_dir_all(&staging);

    match result {
        Ok(handed_off) => {
            tracing::info!(
                event = "update-handed-off",
                from = %handed_off.from_version,
                to = %handed_off.to_version,
                "installer hand-off complete; gateway will exit gracefully"
            );
            ApplyOutcome::HandedOff(handed_off)
        }
        Err(error) => {
            // R2: un-latch the drain flag — a launch failure (or any
            // post-drain failure) keeps the gateway serving (req
            // 5.3), so /health must recover. Pre-drain failures
            // never latched it, so reset is safe to call
            // unconditionally.
            drainer.reset().await;
            // Req 5.3: a launch failure is reported and the gateway
            // keeps serving the current version — no exit.
            tracing::warn!(
                event = "update-failed",
                stage = "installer-handoff",
                reason = %error,
                "installer update hand-off failed"
            );
            ApplyOutcome::Failed(error)
        }
    }
}

async fn run_pipeline(
 downloader: &dyn AssetDownloader,
 swapper: Arc<dyn BinarySwapper>,
 drainer: &dyn Drainer,
 ctx: &ApplyContext,
 asset: &Asset,
 staging: &Path,
 manifest: &Manifest,
 platform: Platform,
) -> Result<Applied, ApplyError> {
 let format = AssetFormat::for_asset(asset).ok_or(ApplyError::UnsafeArchive(
 "asset kind has no portable extraction format",
 ))?;

 let archive_path = staging.join("artifact");
 downloader
 .download(&asset.url, &archive_path, MAX_ASSET_BYTES)
 .await
 .map_err(|error| {
 tracing::warn!(reason = %error, "update artifact download failed");
 if error.contains("download cap") {
 ApplyError::TooLarge
 } else {
 ApplyError::Download
 }
 })?;
 verify_sha256(&archive_path, &asset.sha256).await?;

 let extract_dir = staging.join("extracted");
 std::fs::create_dir_all(&extract_dir)
 .map_err(|error| ApplyError::Staging(format!("could not create extraction dir: {error}")))?;
 // R6: extraction (deflate CPU + blocking I/O) runs on the blocking
 // pool so the async workers keep serving concurrent requests.
 let extract_job = {
 let archive_path = archive_path.clone();
 let extract_dir = extract_dir.clone();
 tokio::task::spawn_blocking(move || {
 extract_path_safe(format, &archive_path, &extract_dir)
 })
 };
 extract_job
 .await
 .map_err(|_| ApplyError::Staging("extraction task failed".to_owned()))??;
 let new_binary = {
 let extract_dir = extract_dir.clone();
 tokio::task::spawn_blocking(move || find_new_binary(&extract_dir, platform))
 .await
 .map_err(|_| ApplyError::Staging("binary-locate task failed".to_owned()))??
 };

 // Drain BEFORE the swap (req 4.2): the shutdown flag is set
 // inside drain() so the health endpoint reports 503 while
 // in-flight requests finish.
 drainer.drain().await.map_err(ApplyError::Staging)?;

 // B11: the drain window elapsed since the original verify —
 // re-verify the staged bytes immediately before the swap so a
 // mid-pipeline drift aborts fail-closed (req 7.4).
 verify_sha256(&archive_path, &asset.sha256).await?;

 // R6: backup + swap are blocking filesystem work — run them on
 // the blocking pool, still inside the locked pipeline scope.
 let backup_job = {
 let ctx_exe = ctx.current_exe.clone();
 let install_dir = ctx.install_dir.clone();
 let current_version = ctx.current_version.clone();
 tokio::task::spawn_blocking(move || backup_current_binary_for(&ctx_exe, &install_dir, &current_version))
 };
 let backup_path = backup_job
 .await
 .map_err(|_| ApplyError::Staging("backup task failed".to_owned()))??;
 let swap_job = {
 let swapper = swapper.clone();
 let new_binary = new_binary.clone();
 tokio::task::spawn_blocking(move || {
 swapper
 .swap(&new_binary)
 .map_err(|error| ApplyError::Swap(format!("could not replace the binary: {error}")))
 })
 };
 swap_job
 .await
 .map_err(|_| ApplyError::Staging("swap task failed".to_owned()))??;

    Ok(Applied {
        from_version: ctx.current_version.to_string(),
        to_version: manifest.version.to_string(),
        rollback_procedure: rollback_procedure_text(&backup_path),
        backup_path,
        // Set by apply_update once the reboot is armed (R1).
        exit_after_apply: false,
    })
}

/// Installer hand-off steps (req 5.1-5.2):
/// 1. stream the setup exe into staging under the byte cap,
/// 2. VERIFY sha256 BEFORE any launch — a mismatch aborts with no
///    state change (spawner never called, gateway keeps serving),
/// 3. drain in-flight requests (graceful hand-off, req 5.1),
/// 4. launch with the exact Inno silent flags via the injectable
///    spawner — a launch failure returns Err so the gateway keeps
///    serving (req 5.3),
/// 5. return the hand-off with the report-then-exit marker set.
async fn run_installer_pipeline(
    downloader: &dyn AssetDownloader,
    spawner: &dyn CommandSpawner,
    drainer: &dyn Drainer,
    ctx: &ApplyContext,
    asset: &Asset,
    staging: &Path,
    manifest: &Manifest,
) -> Result<HandedOff, ApplyError> {
    let installer_path = staging.join("setup.exe");
    downloader
        .download(&asset.url, &installer_path, MAX_ASSET_BYTES)
        .await
        .map_err(|error| {
            tracing::warn!(reason = %error, "installer download failed");
            if error.contains("download cap") {
                ApplyError::TooLarge
            } else {
                ApplyError::Download
            }
        })?;
    // Verify BEFORE any launch (req 5.1): fail-closed, no state
 // change — the spawner is never called on mismatch.
 verify_sha256(&installer_path, &asset.sha256).await?;

 // Graceful hand-off: set the shutdown flag and let in-flight
 // requests drain before the installer takes over.
 drainer.drain().await.map_err(ApplyError::Staging)?;

 // B11: the drain window elapsed since the original verify —
 // re-verify the staged installer bytes immediately before the
 // launch so a mid-pipeline drift aborts fail-closed (req 7.4).
 verify_sha256(&installer_path, &asset.sha256).await?;

 spawner
 .spawn(&installer_path, &INNO_SILENT_FLAGS)
 .await
 .map_err(ApplyError::InstallerLaunch)?;

    Ok(HandedOff {
        from_version: ctx.current_version.to_string(),
        to_version: manifest.version.to_string(),
        installer_path,
        // Req 5.2: the outcome is reported (task 7 surfaces it via
        // the admin API) BEFORE the graceful exit is performed.
        exit_after_handoff: true,
        message: handoff_message(&manifest.version),
    })
}

/// Operator-facing hand-off description (surfaced by task 7's admin
/// routes before the gateway exits).
fn handoff_message(new_version: &Version) -> String {
    format!(
        "handed off to the installer for version {new_version}; it is running silently \
        (/SILENT /SP- /NORESTART) and the gateway is exiting gracefully"
    )
}

/// Verifies the staged artifact hash fail-closed (req 4.1, 7.4).
async fn verify_sha256(path: &Path, expected: &str) -> Result<(), ApplyError> {
    let mut file = tokio::fs::File::open(path)
        .await
        .map_err(|error| ApplyError::Staging(format!("could not open staged artifact: {error}")))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .await
            .map_err(|error| ApplyError::Staging(format!("could not read staged artifact: {error}")))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let actual: String = digest.finalize().iter().map(|b| format!("{:02x}", b)).collect();
    if !expected.eq_ignore_ascii_case(&actual) {
        tracing::warn!("update artifact checksum mismatch; aborting with no state change");
        return Err(ApplyError::ChecksumMismatch);
    }
    Ok(())
}

/// Creates the staging dir next to the install dir (req 4.1). The
/// name carries the staging prefix so task 11's startup cleanup can
/// find stale ones. B11: on Unix the dir is private (0700) so the
/// verified artifact is not world-mutable during the drain window.
fn staging_dir(install_dir: &Path) -> Result<PathBuf, String> {
 let dir = install_dir.join(format!(
 "{UPDATE_STAGING_PREFIX}{}",
 uuid::Uuid::new_v4().simple()
 ));
 #[cfg(unix)]
 {
 use std::os::unix::fs::DirBuilderExt;
 std::fs::DirBuilder::new()
 .mode(0o700)
 .recursive(true)
 .create(&dir)
 .map_err(|error| {
 format!("could not create staging directory next to the install dir: {error}")
 })?;
 }
 #[cfg(not(unix))]
 {
 std::fs::create_dir_all(&dir)
 .map_err(|error| {
 format!("could not create staging directory next to the install dir: {error}")
 })?;
 }
 Ok(dir)
}

/// Validates one archive entry path against req 7.3: no absolute
/// paths (Unix or Windows), no `..` traversal components.
fn safe_entry_path(raw: &str) -> Result<PathBuf, ApplyError> {
    let normalized = raw.replace('\\', "/");
    if normalized.starts_with('/') || Path::new(&normalized).is_absolute() {
        return Err(ApplyError::UnsafeArchive("entry has an absolute path"));
    }
    for component in Path::new(&normalized).components() {
        use std::path::Component::*;
        match component {
            Prefix(_) | RootDir | ParentDir => {
                return Err(ApplyError::UnsafeArchive(
                    "entry escapes the staging directory",
                ));
            }
            CurDir | Normal(_) => {}
        }
    }
    Ok(PathBuf::from(normalized))
}

/// Total decompressed-byte ceiling for one extracted archive
/// (extraction review R5): the 512 MB download cap bounds only the
/// compressed stream, so a zip/tar bomb decompressing far past it
/// must abort before filling the disk.
pub const MAX_EXTRACTED_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Entry-count ceiling for one extracted archive (extraction review
/// R5): bounds inode/dir-entry exhaustion from millions of tiny
/// entries.
pub const MAX_ARCHIVE_ENTRIES: usize = 10_000;

/// Extracts the staged archive into `extract_dir` with path-safety
/// validation on every entry (req 7.3): no absolute paths, no `..`
/// components, no symlink entries. Only the staging dir is written;
/// nothing outside it is touched. Total decompressed bytes and entry
/// count are capped ([`MAX_EXTRACTED_BYTES`], [`MAX_ARCHIVE_ENTRIES`]).
fn extract_path_safe(
    format: AssetFormat,
    archive: &Path,
    extract_dir: &Path,
) -> Result<(), ApplyError> {
    extract_with_limits(format, archive, extract_dir, MAX_EXTRACTED_BYTES, MAX_ARCHIVE_ENTRIES)
}

/// Limit-injecting inner form of [`extract_path_safe`] so tests can
/// assert the caps without weakening the production constants.
fn extract_with_limits(
    format: AssetFormat,
    archive: &Path,
    extract_dir: &Path,
    max_bytes: u64,
    max_entries: usize,
) -> Result<(), ApplyError> {
    let mut extracted_bytes = 0u64;
    let mut entries_seen = 0usize;
    match format {
        AssetFormat::Zip => {
            let file = std::fs::File::open(archive)
                .map_err(|error| ApplyError::Staging(format!("could not open staged artifact: {error}")))?;
            let mut archive = zip::ZipArchive::new(file)
                .map_err(|_| ApplyError::UnsafeArchive("archive is not a valid zip"))?;
            for index in 0..archive.len() {
                let mut entry = archive
                    .by_index(index)
                    .map_err(|_| ApplyError::UnsafeArchive("archive entry is unreadable"))?;
                let name = entry
                    .name()
                    .map_err(|_| ApplyError::UnsafeArchive("entry name is not valid UTF-8"))?
                    .replace('\\', "/");
                let path = safe_entry_path(&name)?;
                if entry.is_symlink() {
                    return Err(ApplyError::UnsafeArchive("entry is a symlink"));
                }
                entries_seen += 1;
                if entries_seen > max_entries {
                    return Err(ApplyError::UnsafeArchive(
                        "archive extraction exceeds size or entry limits",
                    ));
                }
                extracted_bytes = write_extracted_file(
                    extract_dir,
                    &path,
                    entry.is_dir(),
                    &mut entry,
                    extracted_bytes,
                    max_bytes,
                )?;
            }
        }
        AssetFormat::TarGz => {
            let file = std::fs::File::open(archive)
                .map_err(|error| ApplyError::Staging(format!("could not open staged artifact: {error}")))?;
            let decoder = flate2::read::GzDecoder::new(file);
            let mut archive = tar::Archive::new(decoder);
            let entries = archive
                .entries()
                .map_err(|_| ApplyError::UnsafeArchive("archive is not a valid tar.gz"))?;
            for entry in entries {
                let mut entry = entry
                    .map_err(|_| ApplyError::UnsafeArchive("archive entry is unreadable"))?;
                let raw = entry
                    .path()
                    .map_err(|_| ApplyError::UnsafeArchive("entry path is invalid"))?
                    .to_string_lossy()
                    .replace('\\', "/");
                let path = safe_entry_path(&raw)?;
                let entry_type = entry.header().entry_type();
                if entry_type.is_symlink()
                    || entry_type.is_hard_link()
                    || entry.link_name().ok().flatten().is_some()
                {
                    return Err(ApplyError::UnsafeArchive("entry is a symlink"));
                }
                entries_seen += 1;
                if entries_seen > max_entries {
                    return Err(ApplyError::UnsafeArchive(
                        "archive extraction exceeds size or entry limits",
                    ));
                }
                extracted_bytes = write_extracted_file(
                    extract_dir,
                    &path,
                    entry_type.is_dir(),
                    &mut entry,
                    extracted_bytes,
                    max_bytes,
                )?;
            }
        }
    }
    Ok(())
}

/// Writes one validated entry into the staging extract dir, returning
/// the running extracted-byte total (capped at `max_bytes` — a
/// decompression bomb aborts mid-entry, review R5).
fn write_extracted_file<R: std::io::Read>(
    extract_dir: &Path,
    safe_path: &Path,
    is_dir: bool,
    reader: &mut R,
    mut extracted_bytes: u64,
    max_bytes: u64,
) -> Result<u64, ApplyError> {
    let destination = extract_dir.join(safe_path);
    if is_dir {
        std::fs::create_dir_all(&destination)
            .map_err(|error| ApplyError::Staging(format!("could not create directory: {error}")))?;
        return Ok(extracted_bytes);
    }
    if let Some(parent) = destination.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|error| ApplyError::Staging(format!("could not create directory: {error}")))?;
    }
    let mut file = std::fs::File::create(&destination)
        .map_err(|error| ApplyError::Staging(format!("could not create file: {error}")))?;
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|_| ApplyError::UnsafeArchive("entry data is corrupt"))?;
        if read == 0 {
            break;
        }
        extracted_bytes += read as u64;
        if extracted_bytes > max_bytes {
            let _ = std::fs::remove_file(&destination);
            return Err(ApplyError::UnsafeArchive(
                "archive extraction exceeds size or entry limits",
            ));
        }
 use std::io::Write as _;
 file.write_all(&buffer[..read])
 .map_err(|_| ApplyError::UnsafeArchive("entry data is corrupt"))?;
    }
    Ok(extracted_bytes)
}

/// Locates the new gateway binary inside the extracted staging tree:
/// the platform's binary file name, at the archive root or nested
/// one level (release layouts put `ai-gateway(.exe)` at the top
/// level next to README/config.example).
///
/// B13: with duplicate matches the SHALLOWEST (fewest path
/// components) wins deterministically; two distinct matches at the
/// same minimal depth are ambiguous and rejected rather than
/// left to read_dir order.
fn find_new_binary(extract_dir: &Path, platform: Platform) -> Result<PathBuf, ApplyError> {
 let binary_name = match platform {
 Platform::WindowsX86_64 => "ai-gateway.exe",
 Platform::LinuxX86_64 => "ai-gateway",
 };
 let mut matches: Vec<PathBuf> = Vec::new();
 let mut stack = vec![extract_dir.to_path_buf()];
 while let Some(dir) = stack.pop() {
 let Ok(read_dir) = std::fs::read_dir(&dir) else {
 continue;
 };
 for entry in read_dir.flatten() {
 let path = entry.path();
 let Ok(file_type) = entry.file_type() else {
 continue;
 };
 if file_type.is_dir() {
 stack.push(path);
 } else if path.file_name().and_then(|name| name.to_str()) == Some(binary_name) {
 matches.push(path);
 }
 }
 }
 match matches.len() {
 0 => Err(ApplyError::UnsafeArchive(
 "no gateway binary found in the archive",
 )),
 _ => {
 let min_depth = matches
 .iter()
 .map(|path| path.components().count())
 .min()
 .expect("matches is non-empty");
 let shallowest: Vec<&PathBuf> = matches
 .iter()
 .filter(|path| path.components().count() == min_depth)
 .collect();
 if shallowest.len() > 1 {
 return Err(ApplyError::UnsafeArchive(
 "ambiguous new binary in archive",
 ));
 }
 let winner = shallowest[0].clone();
 Ok(winner)
 }
 }
}

/// Backup file name: `{exe-name}.bak-{old-version}` adjacent to the
/// install dir (req 7.1).
fn backup_file_name(exe_name: &str, version: &Version) -> String {
    format!("{exe_name}{UPDATE_BACKUP_MARKER}{version}")
}

/// Anchored backup-name match (cleanup R7): a rollback backup is
/// EXACTLY `{exe_name}{UPDATE_BACKUP_MARKER}{valid-semver}` — a file
/// whose name merely contains `.bak-` (an operator's
/// `config.bak-old`, `notes.bak-2026`) is never treated as one.
/// `exe_name` is the full executable file name (e.g.
/// `ai-gateway.exe`), matching how [`backup_file_name`] builds
/// backups.
fn is_backup_name(name: &str, exe_name: &str) -> bool {
 let Some(rest) = name.strip_prefix(exe_name) else {
 return false;
 };
 let Some(version) = rest.strip_prefix(UPDATE_BACKUP_MARKER) else {
 return false;
 };
 Version::parse(version).is_ok()
}

/// Copies the current binary to the clearly-named backup adjacent to
/// the install dir (req 7.1). A same-named older backup is replaced
/// (only the most recent backup is kept, req 4.6). Parameter form of
/// the old `backup_current_binary(ctx)` so the blocking job (R6)
/// moves owned values onto the blocking pool.
fn backup_current_binary_for(
 current_exe: &Path,
 install_dir: &Path,
 current_version: &Version,
) -> Result<PathBuf, ApplyError> {
 let Some(exe_name) = current_exe.file_name().and_then(|name| name.to_str()) else {
 return Err(ApplyError::Backup(
 "running binary has no usable file name".to_owned(),
 ));
 };
 let backup_path = install_dir.join(backup_file_name(exe_name, current_version));
 let _ = std::fs::remove_file(&backup_path);
 std::fs::copy(current_exe, &backup_path).map_err(|error| {
 ApplyError::Backup(format!("could not copy the current binary: {error}"))
 })?;
 Ok(backup_path)
}

/// Manual rollback procedure text (req 7.1) included in apply
/// results.
fn rollback_procedure_text(backup_path: &Path) -> String {
    format!(
        "To roll back, stop the gateway and rename `{}` over the new binary, then start it again.",
        backup_path.display()
    )
}

/// What a [`cleanup_stale`] pass removed (for the startup log event).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CleanupReport {
    /// Stale staging dirs removed (req 4.6).
    pub staging_dirs_removed: usize,
    /// Old rollback backups removed (the newest is kept, req 4.6).
    pub backups_removed: usize,
}

/// Startup cleanup (task 11, req 4.6): removes stale staging dirs
/// (anything prefixed [`UPDATE_STAGING_PREFIX`] next to the install
/// dir) and old rollback backups, keeping ONLY the most recent
/// backup file (newest [`UPDATE_BACKUP_MARKER`] name, which encodes
/// the old version).
///
/// Selection rules (never destructive beyond scope):
/// - files/dirs without the staging prefix or the anchored backup
/// name (see [`is_backup_name`]) are never touched;
/// - the NEWEST backup is never deleted;
/// - cleanup failures are reported, not fatal — startup never
/// aborts because hygiene failed (each failure logs at `warn`
/// at the call site).
pub fn cleanup_stale(install_dir: &Path) -> CleanupReport {
 // Backup pruning anchors on the RUNNING executable's name so an
 // unrelated `*.bak-*` file next to the install dir is never
 // deleted (cleanup review R7). If the running exe can't be
 // resolved, skip backup pruning entirely — staging cleanup still
 // runs.
 let exe_name = std::env::current_exe()
 .ok()
 .and_then(|exe| exe.file_name().and_then(|name| name.to_str()).map(str::to_owned));
 cleanup_stale_for(install_dir, exe_name.as_deref())
}

/// Parameter form of [`cleanup_stale`] so tests can pin the exe name
/// (the test harness binary is not named `ai-gateway(.exe)`).
pub fn cleanup_stale_for(install_dir: &Path, exe_name: Option<&str>) -> CleanupReport {
 let mut report = CleanupReport::default();
 let entries = match std::fs::read_dir(install_dir) {
 Ok(entries) => entries,
 // Missing/unreadable install dir: nothing to clean (no-op).
 Err(_) => return report,
 };

 let mut staging_dirs = Vec::new();
 let mut backups: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
 for entry in entries.flatten() {
 let Ok(file_type) = entry.file_type() else {
 continue;
 };
 let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
 continue;
 };
 if name.starts_with(UPDATE_STAGING_PREFIX) {
 staging_dirs.push(entry.path());
 } else if file_type.is_file()
 && exe_name.is_some_and(|exe| is_backup_name(&name, exe))
 {
 let modified = entry
 .metadata()
 .and_then(|metadata| metadata.modified())
 .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
 backups.push((modified, entry.path()));
 }
 }

 for staging_dir in staging_dirs {
        match std::fs::remove_dir_all(&staging_dir) {
            Ok(()) => report.staging_dirs_removed += 1,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => tracing::warn!(
                path = %staging_dir.display(),
                error = %error,
                "update startup cleanup: could not remove a stale staging directory"
            ),
        }
    }

    // Keep only the newest backup (req 4.6): sort by modified time,
    // newest last, delete everything but the last entry.
    backups.sort_by_key(|(modified, _)| *modified);
    if let Some(newest_index) = backups.len().checked_sub(1) {
        for (index, (_, backup)) in backups.iter().enumerate() {
            if index == newest_index {
                continue;
            }
            match std::fs::remove_file(backup) {
                Ok(()) => report.backups_removed += 1,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => tracing::warn!(
                    path = %backup.display(),
                    error = %error,
                    "update startup cleanup: could not remove an old rollback backup"
                ),
            }
        }
    }
    report
}

/// Apply mutex shared across triggers (req 7.5); a tokio mutex so
/// the guard is held across the pipeline's await points while the
/// future stays `Send` for the admin routes (task 7).
#[derive(Default)]
pub struct ApplyLock {
    inner: Mutex<()>,
}

impl ApplyLock {
    pub fn new() -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use semver::Version;
    use std::sync::atomic::AtomicUsize;

    // ------------------------------------------------------------------
    // Test fixtures
    // ------------------------------------------------------------------

    struct MockDownloader {
        content: Vec<u8>,
        /// First download idles until this flag is set, so a second
        /// apply can be attempted while the first holds the mutex.
        release: Option<Arc<AtomicBool>>,
    }

    impl MockDownloader {
        fn new(content: Vec<u8>) -> Self {
            Self {
                content,
                release: None,
            }
        }

        fn gated(content: Vec<u8>, release: Arc<AtomicBool>) -> Self {
            Self {
                content,
                release: Some(release),
            }
        }
    }

    #[async_trait::async_trait]
    impl AssetDownloader for MockDownloader {
        async fn download(
            &self,
            _url: &str,
            destination: &Path,
            max_bytes: u64,
        ) -> Result<(), String> {
            if let Some(release) = &self.release {
                let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
                while !release.load(Ordering::SeqCst) && tokio::time::Instant::now() < deadline {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            }
            if self.content.len() as u64 > max_bytes {
                return Err("update artifact exceeds the download cap".to_owned());
            }
            std::fs::write(destination, &self.content)
                .map_err(|error| format!("could not write staging file: {error}"))
        }
    }

    /// Records swap calls; optionally fails. Asserts the drain flag
    /// is set when the swap happens (req 4.2: drain before swap).
    struct MockSwapper {
        calls: AtomicUsize,
        fail: bool,
        drain_flag: Arc<AtomicBool>,
    }

    impl BinarySwapper for MockSwapper {
        fn swap(&self, new_binary: &Path) -> Result<(), String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err("mock swap failure".to_owned());
            }
            assert!(new_binary.is_file(), "swap target must exist");
            assert!(
                self.drain_flag.load(Ordering::SeqCst),
                "drain flag must be set before the swap"
            );
            Ok(())
        }
    }

    #[derive(Default)]
    struct MockRebooter {
        reboots: AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Rebooter for MockRebooter {
        async fn reboot(&self) -> Result<(), String> {
            self.reboots.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn service_managed(&self) -> bool {
            false
        }
    }

    struct FlagDrainer {
        flag: Arc<AtomicBool>,
    }

#[async_trait::async_trait]
impl Drainer for FlagDrainer {
    async fn drain(&self) -> Result<(), String> {
        self.flag.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn reset(&self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

    /// Records spawn calls (program + args) without launching any
    /// process; optionally fails (req 5.3 coverage).
    struct MockSpawner {
        calls: AtomicUsize,
        last_program: std::sync::Mutex<Option<PathBuf>>,
        last_args: std::sync::Mutex<Vec<String>>,
        fail: bool,
    }

    impl MockSpawner {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                last_program: std::sync::Mutex::new(None),
                last_args: std::sync::Mutex::new(Vec::new()),
                fail: false,
            }
        }

        fn failing() -> Self {
            Self {
                fail: true,
                ..Self::new()
            }
        }
    }

    #[async_trait::async_trait]
    impl CommandSpawner for MockSpawner {
        async fn spawn(&self, program: &Path, args: &[&str]) -> Result<(), String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            *self.last_program.lock().unwrap() = Some(program.to_path_buf());
            *self.last_args.lock().unwrap() = args.iter().map(|arg| arg.to_string()).collect();
            if self.fail {
                return Err("mock launch failure".to_owned());
            }
            Ok(())
        }
    }

    fn manifest_for(asset: Asset) -> Manifest {
        Manifest {
            version: Version::new(9, 9, 9),
            released_at: "2026-12-01T00:00:00Z".to_owned(),
            assets: vec![asset],
        }
    }

    fn asset_for(platform: Platform, sha256: &str) -> Asset {
        Asset {
            name: format!("ai-gateway-{platform:?}"),
            url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v9.9.9/artifact".to_owned(),
            sha256: sha256.to_owned(),
            platform,
            kind: AssetKind::Portable,
        }
    }

    fn installer_asset_for(platform: Platform, sha256: &str) -> Asset {
        Asset {
            name: format!("ai-gateway-setup-{platform:?}"),
            url: "https://github.com/fdanobey/OBEY-api-gateway/releases/download/v9.9.9/setup.exe".to_owned(),
            sha256: sha256.to_owned(),
            platform,
            kind: AssetKind::Installer,
        }
    }

    fn sha256_of(bytes: &[u8]) -> String {
        let mut digest = Sha256::new();
        digest.update(bytes);
        digest.finalize().iter().map(|b| format!("{:02x}", b)).collect()
    }

    fn context(install_dir: &Path, current_exe: &Path) -> ApplyContext {
        ApplyContext {
            current_version: Version::new(1, 2, 3),
            mode: InstallMode::Portable,
            current_exe: current_exe.to_path_buf(),
            install_dir: install_dir.to_path_buf(),
            spawner: None,
        }
    }

    fn installer_context(
        install_dir: &Path,
        current_exe: &Path,
        spawner: Arc<MockSpawner>,
    ) -> ApplyContext {
        ApplyContext {
            current_version: Version::new(1, 2, 3),
            mode: InstallMode::Installer,
            current_exe: current_exe.to_path_buf(),
            install_dir: install_dir.to_path_buf(),
            spawner: Some(spawner),
        }
    }

    /// A minimal portable-zip fixture containing `entries` (name →
    /// bytes), optionally a symlink entry.
    fn zip_fixture(entries: &[(&str, &[u8])], symlink: Option<(&str, &str)>) -> Vec<u8> {
        use std::io::Write;
        use zip::write::SimpleFileOptions;
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        for (name, bytes) in entries {
            writer
                .start_file(*name, SimpleFileOptions::default())
                .unwrap();
            writer.write_all(bytes).unwrap();
        }
        if let Some((name, target)) = symlink {
            writer
                .add_symlink(name, target, SimpleFileOptions::default())
                .unwrap();
        }
        writer.finish().unwrap().into_inner()
    }

    /// A minimal portable-tar.gz fixture containing `entries`.
    fn targz_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        for (name, bytes) in entries {
            let mut header = tar::Header::new_gnu();
            header.set_size(bytes.len() as u64);
            header.set_mode(0o755);
            header.set_cksum();
            let data: &[u8] = bytes;
            builder.append_data(&mut header, name, data).unwrap();
        }
        builder.into_inner().unwrap().finish().unwrap()
    }

    // ------------------------------------------------------------------
    // Requirement 4.1 / 7.4: checksum mismatch aborts, no state change
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn checksum_mismatch_aborts_with_no_state_change() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let (downloader, swapper, rebooter, drainer, ctx, lock, flag) =
            harness(install.path(), &current_exe, content, "irrelevant");
        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest_for(asset_for(Platform::WindowsX86_64, &"0".repeat(64))),
        )
        .await;

        match outcome {
            ApplyOutcome::Failed(ApplyError::ChecksumMismatch) => {}
            other => panic!("expected checksum mismatch, got {other:?}"),
        }
        // No state change: binary untouched, no swap/reboot/drain.
        assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rebooter.reboots.load(Ordering::SeqCst), 0);
        assert!(!flag.load(Ordering::SeqCst));
        assert_no_staging_or_backups(install.path());
    }

    // ------------------------------------------------------------------
    // Requirement 7.5: concurrent apply rejected as in progress
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn concurrent_apply_rejected_while_mutex_held() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let (release_tx, release) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let release_rx = release.clone();
        let gated_downloader = MockDownloader::gated(content.clone(), release_rx);

        let drain_flag = Arc::new(AtomicBool::new(false));
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: false,
            drain_flag: drain_flag.clone(),
        });
        let rebooter = MockRebooter::default();
        let drainer = FlagDrainer {
            flag: drain_flag.clone(),
        };
        let ctx = context(install.path(), &current_exe);
        let lock = ApplyLock::new();

        let first = apply_update(
            &gated_downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        );
        let second = async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let outcome = apply_update(
                &MockDownloader::new(content),
                swapper.clone(),
                &rebooter,
                &drainer,
                &ctx,
                &lock,
                Platform::WindowsX86_64,
                &manifest,
            )
            .await;
            // Second trigger decided; release the gated first apply.
            release_tx.store(true, Ordering::SeqCst);
            outcome
        };
        let (first, second) = tokio::join!(first, second);

        assert_eq!(second, ApplyOutcome::InProgress);
        assert!(matches!(first, ApplyOutcome::Applied(_)));
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 1);
    }

    // ------------------------------------------------------------------
    // Requirement 7.3: path-safety rejections
    // ------------------------------------------------------------------

    #[test]
    fn zip_extraction_rejects_parent_traversal() {
        let staging = tempfile::tempdir().unwrap();
        let archive = zip_fixture(&[("../evil.txt", b"x")], None);
        let archive_path = staging.path().join("a.zip");
        std::fs::write(&archive_path, archive).unwrap();
        let err = extract_path_safe(
            AssetFormat::Zip,
            &archive_path,
            staging.path().join("out").as_path(),
        )
        .unwrap_err();
        assert!(matches!(err, ApplyError::UnsafeArchive(_)));
        assert!(!staging.path().join("out/evil.txt").exists());
    }

    #[test]
    fn zip_extraction_rejects_absolute_paths() {
        let staging = tempfile::tempdir().unwrap();
        for name in ["/etc/passwd", "C:/evil.txt", "\\\\server\\share\\evil"] {
            let archive = zip_fixture(&[(name, b"x")], None);
            let archive_path = staging.path().join("a.zip");
            std::fs::write(&archive_path, archive).unwrap();
            let err = extract_path_safe(
                AssetFormat::Zip,
                &archive_path,
                staging.path().join("out").as_path(),
            )
            .unwrap_err();
            assert!(
                matches!(err, ApplyError::UnsafeArchive(_)),
                "expected rejection for {name}"
            );
        }
    }

    #[test]
    fn zip_extraction_rejects_symlink_entries() {
        let staging = tempfile::tempdir().unwrap();
        let archive = zip_fixture(&[], Some(("link", "../target")));
        let archive_path = staging.path().join("a.zip");
        std::fs::write(&archive_path, archive).unwrap();
        let err = extract_path_safe(
            AssetFormat::Zip,
            &archive_path,
            staging.path().join("out").as_path(),
        )
        .unwrap_err();
        assert!(matches!(err, ApplyError::UnsafeArchive(_)));
    }

    #[test]
    fn targz_extraction_rejects_symlink_entries() {
        // The tar builder cannot emit `..` paths (it rejects them
        // itself), so traversal coverage lives in the zip tests plus
        // safe_entry_path; symlink entries are constructible.
        let staging = tempfile::tempdir().unwrap();
        let encoder =
            flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        let mut builder = tar::Builder::new(encoder);
        let mut header = tar::Header::new_gnu();
        header.set_size(0);
        header.set_entry_type(tar::EntryType::Symlink);
        header.set_cksum();
        builder
            .append_link(&mut header, "link", "target")
            .unwrap();
        let bytes = builder.into_inner().unwrap().finish().unwrap();
        let archive_path = staging.path().join("a.tar.gz");
        std::fs::write(&archive_path, bytes).unwrap();
        let err = extract_path_safe(
            AssetFormat::TarGz,
            &archive_path,
            staging.path().join("out").as_path(),
        )
        .unwrap_err();
        assert!(matches!(err, ApplyError::UnsafeArchive(_)));
    }

    #[test]
    fn safe_entry_path_rejects_absolute_and_traversal() {
        for raw in [
            "/abs",
            "C:/abs",
            "\\\\host\\share",
            "../up",
            "nested/../../up",
            "..\\up",
        ] {
            assert!(safe_entry_path(raw).is_err(), "expected rejection of {raw:?}");
        }
        assert!(safe_entry_path("ai-gateway.exe").is_ok());
        assert!(safe_entry_path("nested/dir/file.txt").is_ok());
        assert!(safe_entry_path("./leading-dot").is_ok());
    }

// ------------------------------------------------------------------
// Requirement 7.1: backup naming
// ------------------------------------------------------------------

#[test]
fn backup_name_carries_exe_name_and_old_version() {
    assert_eq!(
        backup_file_name("ai-gateway.exe", &Version::new(1, 2, 3)),
        "ai-gateway.exe.bak-1.2.3"
    );
    assert_eq!(
        backup_file_name("ai-gateway", &Version::parse("2.0.0-rc.1").unwrap()),
        "ai-gateway.bak-2.0.0-rc.1"
    );
}

// ------------------------------------------------------------------
// Requirement 4.6: startup cleanup retention rules
// ------------------------------------------------------------------

/// Creates a staging dir and a backup file, backdating the backup's
/// modified time by `age_secs` so ordering is deterministic.
fn create_stale_fixture(
    install: &Path,
    staging_suffixes: &[&str],
    backups: &[(&str, u64)],
) {
    for suffix in staging_suffixes {
        let dir = install.join(format!("{UPDATE_STAGING_PREFIX}{suffix}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("artifact"), b"partial").unwrap();
    }
    for (name, age_secs) in backups {
        let path = install.join(name);
        std::fs::write(&path, b"old-binary").unwrap();
        let stale = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(*age_secs))
            .unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_times(
            std::fs::FileTimes::new().set_modified(stale),
        )
        .unwrap();
    }
}

#[test]
fn cleanup_removes_all_stale_staging_dirs() {
    let install = tempfile::tempdir().unwrap();
    create_stale_fixture(
        install.path(),
        &["abc123", "def456", "789xyz"],
        &[],
    );
    // An unrelated dir must survive.
    std::fs::create_dir_all(install.path().join("data")).unwrap();

    let report = cleanup_stale(install.path());

    assert_eq!(report.staging_dirs_removed, 3);
    assert_eq!(report.backups_removed, 0);
    assert!(!install.path().join(format!("{UPDATE_STAGING_PREFIX}abc123")).exists());
    assert!(!install.path().join(format!("{UPDATE_STAGING_PREFIX}def456")).exists());
    assert!(!install.path().join(format!("{UPDATE_STAGING_PREFIX}789xyz")).exists());
    assert!(install.path().join("data").exists());
}

#[test]
fn cleanup_keeps_only_the_newest_backup() {
 let install = tempfile::tempdir().unwrap();
 create_stale_fixture(
 install.path(),
 &[],
 &[
 ("ai-gateway.exe.bak-1.0.0", 40 * 24 * 3600),
 ("ai-gateway.exe.bak-1.1.0", 5 * 24 * 3600),
 ("ai-gateway.exe.bak-1.2.3", 24 * 3600),
 ],
 );

 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

 assert_eq!(report.staging_dirs_removed, 0);
 assert_eq!(report.backups_removed, 2);
 // Newest (most recently modified) survives; older ones removed.
 assert!(install.path().join("ai-gateway.exe.bak-1.2.3").is_file());
 assert!(!install.path().join("ai-gateway.exe.bak-1.0.0").exists());
 assert!(!install.path().join("ai-gateway.exe.bak-1.1.0").exists());
}

#[test]
fn cleanup_with_single_backup_keeps_it() {
    let install = tempfile::tempdir().unwrap();
    create_stale_fixture(
        install.path(),
        &[],
        &[("ai-gateway.exe.bak-1.2.3", 24 * 3600)],
    );

 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

 assert_eq!(report.backups_removed, 0);
 assert!(install.path().join("ai-gateway.exe.bak-1.2.3").is_file());
}

#[test]
fn cleanup_with_no_stale_artifacts_is_a_no_op() {
 let install = tempfile::tempdir().unwrap();
 // Missing dir entirely: no-op, Ok-equivalent report.
 let report = cleanup_stale_for(&install.path().join("does-not-exist"), Some("ai-gateway.exe"));
 assert_eq!(report, CleanupReport::default());

 // Existing dir with only unrelated files: untouched.
 std::fs::write(install.path().join("config.yaml"), b"safe: true").unwrap();
 std::fs::write(install.path().join("ai-gateway.exe"), b"binary").unwrap();
 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));
 assert_eq!(report, CleanupReport::default());
 assert!(install.path().join("config.yaml").is_file());
 assert!(install.path().join("ai-gateway.exe").is_file());
}

#[test]
fn cleanup_removes_staging_dirs_and_old_backups_together() {
 let install = tempfile::tempdir().unwrap();
 create_stale_fixture(
 install.path(),
 &["leftover"],
 &[
 ("ai-gateway.exe.bak-1.0.0", 40 * 24 * 3600),
 ("ai-gateway.exe.bak-1.2.3", 24 * 3600),
 ],
 );

 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

 assert_eq!(report.staging_dirs_removed, 1);
 assert_eq!(report.backups_removed, 1);
 assert!(!install.path().join(format!("{UPDATE_STAGING_PREFIX}leftover")).exists());
 assert!(install.path().join("ai-gateway.exe.bak-1.2.3").is_file());
 assert!(!install.path().join("ai-gateway.exe.bak-1.0.0").exists());
}

#[test]
fn cleanup_never_touches_unanchored_bak_files() {
 let install = tempfile::tempdir().unwrap();
 create_stale_fixture(
 install.path(),
 &[],
 &[
 ("ai-gateway.exe.bak-1.0.0", 40 * 24 * 3600),
 ("ai-gateway.exe.bak-1.2.3", 24 * 3600),
 ],
 );
 // Operator files whose names merely contain ".bak-" (cleanup
 // review R7) — never backups, never deleted.
 std::fs::write(install.path().join("config.bak-old"), b"operator data").unwrap();
 std::fs::write(install.path().join("notes.bak-2026"), b"operator data").unwrap();
 std::fs::write(install.path().join("ai-gateway.exe.bak-notaversion"), b"junk").unwrap();
 std::fs::write(install.path().join("other-tool.exe.bak-1.0.0"), b"other").unwrap();

 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

 assert_eq!(report.backups_removed, 1);
 assert!(install.path().join("ai-gateway.exe.bak-1.2.3").is_file());
 assert!(install.path().join("config.bak-old").is_file());
 assert!(install.path().join("notes.bak-2026").is_file());
 assert!(install.path().join("ai-gateway.exe.bak-notaversion").is_file());
 assert!(install.path().join("other-tool.exe.bak-1.0.0").is_file());
}

#[test]
fn cleanup_never_treats_directories_as_backups() {
    let install = tempfile::tempdir().unwrap();
    // A DIRECTORY carrying the backup marker must never be deleted
    // as a backup (removal is remove_file, which fails on dirs —
    // this pins that the scan filters to files).
    std::fs::create_dir_all(install.path().join("logs.bak-old")).unwrap();

 let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

 assert_eq!(report.backups_removed, 0);
 assert!(install.path().join("logs.bak-old").is_dir());
}

    // ------------------------------------------------------------------
    // Full portable orchestration (mocks; no real swap, no re-exec)
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn portable_zip_apply_creates_backup_swaps_drains_and_reboots() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();
        // Protected sibling files must survive (req 4.7).
        let config = install.path().join("config.yaml");
        std::fs::write(&config, b"safe: true").unwrap();

        let content = zip_fixture(
            &[
                ("ai-gateway.exe", b"new-binary"),
                ("README.md", b"readme"),
                ("config.example.yaml", b"example"),
            ],
            None,
        );
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let (downloader, swapper, rebooter, drainer, ctx, lock, drain_flag) =
            harness(install.path(), &current_exe, content, "irrelevant-hash");

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

        let ApplyOutcome::Applied(applied) = outcome else {
            panic!("expected applied outcome, got {outcome:?}")
        };
        assert_eq!(applied.from_version, "1.2.3");
        assert_eq!(applied.to_version, "9.9.9");
        // Backup: clearly named, adjacent, holding the old bytes.
        let expected_backup = install.path().join("ai-gateway.exe.bak-1.2.3");
        assert_eq!(applied.backup_path, expected_backup);
        assert_eq!(std::fs::read(&expected_backup).unwrap(), b"current-binary");
        assert!(applied.rollback_procedure.contains("rename"));
        assert!(applied.rollback_procedure.contains(".bak-1.2.3"));
    // Drain before swap; swap and reboot exactly once; staging
    // cleaned; protected file untouched.
    assert!(drain_flag.load(Ordering::SeqCst));
    // R1: the mock rebooter armed the restart — the success path
    // must carry the report-then-exit marker for the caller.
    assert!(applied.exit_after_apply, "armed reboot must set exit_after_apply");
    assert_eq!(swapper.calls.load(Ordering::SeqCst), 1);
        assert_eq!(rebooter.reboots.load(Ordering::SeqCst), 1);
        assert_eq!(std::fs::read(&config).unwrap(), b"safe: true");
        assert_no_staging_or_backups_other_than(
            install.path(),
            Some(expected_backup.as_path()),
        );
    }

    #[tokio::test]
    async fn portable_targz_apply_extracts_and_swaps() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = targz_fixture(&[("ai-gateway", b"new-binary-linux")]);
        let manifest = manifest_for(asset_for(Platform::LinuxX86_64, &sha256_of(&content)));
        let (downloader, swapper, rebooter, drainer, ctx, lock, _flag) =
            harness(install.path(), &current_exe, content, "irrelevant-hash");

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::LinuxX86_64,
            &manifest,
        )
        .await;

        assert!(matches!(outcome, ApplyOutcome::Applied(_)));
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 1);
        let backup = install.path().join("ai-gateway.bak-1.2.3");
        assert_eq!(std::fs::read(&backup).unwrap(), b"current-binary");
    }

    #[tokio::test]
    async fn drain_failure_aborts_before_swap_with_no_state_change() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let (downloader, swapper, rebooter, _drainer, ctx, lock, _flag) =
            harness(install.path(), &current_exe, content, "irrelevant-hash");

    struct FailingDrainer;
    #[async_trait::async_trait]
    impl Drainer for FailingDrainer {
        async fn drain(&self) -> Result<(), String> {
            Err("shutdown machinery unavailable".to_owned())
        }

        async fn reset(&self) {}
    }

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &FailingDrainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

        assert!(matches!(
            outcome,
            ApplyOutcome::Failed(ApplyError::Staging(_))
        ));
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 0);
        assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
        assert_no_staging_or_backups(install.path());
    }

    #[tokio::test]
    async fn swap_failure_keeps_backup_but_reports_failure() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let drain_flag = Arc::new(AtomicBool::new(false));
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: true,
            drain_flag: drain_flag.clone(),
        });
        let (downloader, _s, rebooter, drainer, ctx, lock, _f) =
            harness(install.path(), &current_exe, content, "irrelevant-hash");
        let _ = swapper;
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: true,
            drain_flag: drain_flag.clone(),
        });

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

    assert!(matches!(outcome, ApplyOutcome::Failed(ApplyError::Swap(_))));
    assert_eq!(swapper.calls.load(Ordering::SeqCst), 1);
    assert_eq!(rebooter.reboots.load(Ordering::SeqCst), 0);
    // R2: the swap failed AFTER the drain latched the flag — the
    // pipeline must reset it so /health recovers (gateway keeps
    // serving, req 4.4/5.3).
    assert!(
        !drain_flag.load(Ordering::SeqCst),
        "drain flag must be reset after a post-drain pipeline failure"
    );
    // Running binary untouched (swap was a mock failure), but the
    // backup was already written — harmless and truthful.
    assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
}

    #[tokio::test]
    async fn reboot_failure_still_reports_applied_with_recovery_text() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let (downloader, swapper, _rebooter, drainer, ctx, lock, _flag) =
            harness(install.path(), &current_exe, content, "irrelevant-hash");

        struct FailingRebooter;
        #[async_trait::async_trait]
        impl Rebooter for FailingRebooter {
            async fn reboot(&self) -> Result<(), String> {
                Err("spawn failed".to_owned())
            }
            fn service_managed(&self) -> bool {
                false
            }
        }

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &FailingRebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

    let ApplyOutcome::Applied(applied) = outcome else {
        panic!("expected applied outcome, got {outcome:?}")
    };
    assert!(applied.rollback_procedure.contains("restart failed"));
    assert!(applied.rollback_procedure.contains("rename the backup"));
    // R1: the reboot itself failed — no exit marker; the caller
    // keeps serving instead of exiting.
    assert!(
        !applied.exit_after_apply,
        "a failed reboot must not set exit_after_apply"
    );
}

    // ------------------------------------------------------------------
    // Requirement 3.4: docker refuses apply with pull guidance
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn docker_mode_refuses_apply_with_pull_guidance() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        let content = zip_fixture(&[("ai-gateway.exe", b"new-binary")], None);
        let manifest = manifest_for(asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&content),
        ));
        let (downloader, swapper, rebooter, drainer, _ctx, lock, _flag) = harness(
            install.path(),
            &current_exe,
            content,
            "irrelevant-hash",
        );
        let ctx = ApplyContext {
            current_version: Version::new(1, 2, 3),
            mode: InstallMode::Docker,
            current_exe: current_exe.clone(),
            install_dir: install.path().to_path_buf(),
            spawner: None,
        };
        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;
        let ApplyOutcome::DockerRefused(refused) = outcome else {
            panic!("expected docker refusal, got {outcome:?}")
        };
        assert!(refused.message.contains("pull the new image"));
        // Refusal short-circuits before the mutex and pipeline: no
        // swap, no reboot, no staging leftovers.
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rebooter.reboots.load(Ordering::SeqCst), 0);
        assert_no_staging_or_backups(install.path());
    }

    // ------------------------------------------------------------------
    // Requirement 5.1: exact silent flag construction
    // ------------------------------------------------------------------

    #[test]
    fn inno_silent_flags_are_exact() {
        assert_eq!(inno_silent_flags(), &["/SILENT", "/SP-", "/NORESTART"]);
    }

    // ------------------------------------------------------------------
    // Requirement 5.1/5.2: installer hand-off verifies, launches,
    // reports the hand-off (report-then-exit marker) — no real process
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn installer_handoff_verifies_then_launches_with_silent_flags() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let setup_bytes = b"fake-inno-setup".to_vec();
        let manifest = manifest_for(installer_asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&setup_bytes),
        ));
        let downloader = MockDownloader::new(setup_bytes);
        let drain_flag = Arc::new(AtomicBool::new(false));
        let drainer = FlagDrainer {
            flag: drain_flag.clone(),
        };
        let spawner = Arc::new(MockSpawner::new());
        let ctx = installer_context(install.path(), &current_exe, spawner.clone());
        let lock = ApplyLock::new();
        // Swapper/rebooter must never be touched in installer mode.
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: false,
            drain_flag: drain_flag.clone(),
        });
        let rebooter = MockRebooter::default();

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

        let ApplyOutcome::HandedOff(handed_off) = outcome else {
            panic!("expected handed-off outcome, got {outcome:?}")
        };
        assert_eq!(handed_off.from_version, "1.2.3");
        assert_eq!(handed_off.to_version, "9.9.9");
        assert!(handed_off.exit_after_handoff, "hand-off must be reported before exit");
        assert!(handed_off.message.contains("9.9.9"));
        // Exact silent flags reached the spawner.
        assert_eq!(spawner.calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            *spawner.last_args.lock().unwrap(),
            vec!["/SILENT".to_string(), "/SP-".to_string(), "/NORESTART".to_string()]
        );
        // Drained before launch; portable swap/reboot untouched.
        assert!(drain_flag.load(Ordering::SeqCst));
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 0);
        assert_eq!(rebooter.reboots.load(Ordering::SeqCst), 0);
        // Current binary untouched; no backup (installer owns files).
        assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
        assert_no_staging_or_backups(install.path());
    }

    // ------------------------------------------------------------------
    // Requirement 5.1: verify BEFORE launch; mismatch aborts, spawner
    // NOT called, no state change (gateway keeps serving)
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn installer_checksum_mismatch_aborts_before_launch() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let setup_bytes = b"fake-inno-setup".to_vec();
        // Manifest hash deliberately wrong.
        let manifest = manifest_for(installer_asset_for(
            Platform::WindowsX86_64,
            &"0".repeat(64),
        ));
        let downloader = MockDownloader::new(setup_bytes);
        let drain_flag = Arc::new(AtomicBool::new(false));
        let drainer = FlagDrainer {
            flag: drain_flag.clone(),
        };
        let spawner = Arc::new(MockSpawner::new());
        let ctx = installer_context(install.path(), &current_exe, spawner.clone());
        let lock = ApplyLock::new();
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: false,
            drain_flag: drain_flag.clone(),
        });
        let rebooter = MockRebooter::default();

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

        assert!(matches!(
            outcome,
            ApplyOutcome::Failed(ApplyError::ChecksumMismatch)
        ));
        // Verify-before-launch: spawner never called, no drain,
        // current binary untouched, no staging leftovers.
        assert_eq!(spawner.calls.load(Ordering::SeqCst), 0);
        assert!(!drain_flag.load(Ordering::SeqCst));
        assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
        assert_no_staging_or_backups(install.path());
    }

    // ------------------------------------------------------------------
    // Requirement 5.3: launch failure reports the error and keeps
    // serving (no exit invoked)
    // ------------------------------------------------------------------

    #[tokio::test]
    async fn installer_launch_failure_reports_and_keeps_serving() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let setup_bytes = b"fake-inno-setup".to_vec();
        let manifest = manifest_for(installer_asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&setup_bytes),
        ));
        let downloader = MockDownloader::new(setup_bytes);
        let drain_flag = Arc::new(AtomicBool::new(false));
        let drainer = FlagDrainer {
            flag: drain_flag.clone(),
        };
        let spawner = Arc::new(MockSpawner::failing());
        let ctx = installer_context(install.path(), &current_exe, spawner.clone());
        let lock = ApplyLock::new();
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: false,
            drain_flag: drain_flag.clone(),
        });
        let rebooter = MockRebooter::default();

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;

    // Launch was attempted (once) but failed → error outcome,
    // no HandedOff (so no exit marker), gateway keeps serving.
    assert_eq!(spawner.calls.load(Ordering::SeqCst), 1);
    assert!(matches!(
        outcome,
        ApplyOutcome::Failed(ApplyError::InstallerLaunch(_))
    ));
    // R2: the launch failed AFTER the drain latched the flag — the
    // pipeline must reset it so /health recovers (req 5.3).
    assert!(
        !drain_flag.load(Ordering::SeqCst),
        "drain flag must be reset after a post-drain installer failure"
    );
    assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
    assert_no_staging_or_backups(install.path());
}

    #[tokio::test]
    async fn installer_mode_without_spawner_fails_closed() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();

        let setup_bytes = b"fake-inno-setup".to_vec();
        let manifest = manifest_for(installer_asset_for(
            Platform::WindowsX86_64,
            &sha256_of(&setup_bytes),
        ));
        let downloader = MockDownloader::new(setup_bytes);
        let drainer = FlagDrainer {
            flag: Arc::new(AtomicBool::new(false)),
        };
        let ctx = ApplyContext {
            current_version: Version::new(1, 2, 3),
            mode: InstallMode::Installer,
            current_exe: current_exe.clone(),
            install_dir: install.path().to_path_buf(),
            spawner: None,
        };
        let lock = ApplyLock::new();
        let swapper = Arc::new(MockSwapper {
            calls: AtomicUsize::new(0),
            fail: false,
            drain_flag: Arc::new(AtomicBool::new(false)),
        });
        let rebooter = MockRebooter::default();

        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;
        assert!(matches!(
            outcome,
            ApplyOutcome::Failed(ApplyError::InstallerLaunch(_))
        ));
        assert_eq!(std::fs::read(&current_exe).unwrap(), b"current-binary");
    }

    #[tokio::test]
    async fn missing_portable_asset_for_platform_fails_closed() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        let manifest = manifest_for(asset_for(Platform::LinuxX86_64, &"0".repeat(64)));
        let (downloader, swapper, rebooter, drainer, ctx, lock, _flag) = harness(
            install.path(),
            &current_exe,
            b"irrelevant".to_vec(),
            "irrelevant-hash",
        );
        let outcome = apply_update(
            &downloader,
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;
        assert!(matches!(
            outcome,
            ApplyOutcome::Failed(ApplyError::UnsafeArchive(_))
        ));
        assert_eq!(swapper.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn oversize_download_is_rejected() {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();
        // 512 MB cap is far above a test-sized buffer; exercise the
        // mock's cap logic with a tiny cap through the download trait
        // directly (the streaming cap lives in HttpAssetDownloader's
        // chunk loop and the trait contract).
        let downloader = MockDownloader::new(vec![0u8; 1024]);
        let err = downloader
            .download("https://example.com/a", &install.path().join("f"), 512)
            .await
            .unwrap_err();
        assert!(err.contains("download cap"));
    }

    // ------------------------------------------------------------------
    // Helpers
    // ------------------------------------------------------------------

#[allow(clippy::type_complexity)]
fn harness(
 install_dir: &Path,
 current_exe: &Path,
 content: Vec<u8>,
 _unused: &str,
) -> (
 MockDownloader,
 Arc<MockSwapper>,
 MockRebooter,
 FlagDrainer,
 ApplyContext,
 ApplyLock,
 Arc<AtomicBool>,
) {
 let drain_flag = Arc::new(AtomicBool::new(false));
 (
 MockDownloader::new(content),
 Arc::new(MockSwapper {
 calls: AtomicUsize::new(0),
 fail: false,
 drain_flag: drain_flag.clone(),
 }),
 MockRebooter::default(),
 FlagDrainer {
 flag: drain_flag.clone(),
 },
 context(install_dir, current_exe),
 ApplyLock::new(),
 drain_flag,
 )
}

    fn assert_no_staging_or_backups(dir: &Path) {
        assert_no_staging_or_backups_other_than(dir, None);
    }

    fn assert_no_staging_or_backups_other_than(dir: &Path, keep: Option<&Path>) {
        for entry in std::fs::read_dir(dir).unwrap().flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy().to_string();
            if name.starts_with(UPDATE_STAGING_PREFIX) {
                panic!("staging leftover: {name}");
            }
            if name.contains(UPDATE_BACKUP_MARKER) && keep != Some(&entry.path()) {
                panic!("unexpected backup leftover: {name}");
            }
        }
    }
}
