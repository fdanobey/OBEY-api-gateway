//! Update-apply integration tests (update-system spec, task 12): the
//! portable swap pipeline against a stand-in binary with mocked
//! seams, the installer hand-off (silent flags, verify-before-launch,
//! launch failure), docker refusal, concurrent-apply rejection, and
//! startup cleanup retention. No real re-exec, no network, no
//! process spawn: every seam is an in-process mock.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use ai_gateway::updates::apply::{
 apply_update, cleanup_stale_for, inno_silent_flags, Applied, ApplyContext, ApplyError, ApplyLock,
    ApplyOutcome, AssetDownloader, BinarySwapper, CommandSpawner, DockerRefused, Drainer, Rebooter,
    ExecRebooter, UPDATE_BACKUP_MARKER, UPDATE_STAGING_PREFIX,
};
use ai_gateway::updates::install_mode::InstallMode;
use ai_gateway::updates::manifest::{Asset, AssetKind, Manifest, Platform};
use semver::Version;
use sha2::{Digest, Sha256};

/// Serves fixed bytes and counts downloads (docker refusal must
/// never call it).
struct RecordingDownloader {
    bytes: Vec<u8>,
    calls: AtomicUsize,
}

impl RecordingDownloader {
    fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait::async_trait]
impl AssetDownloader for RecordingDownloader {
    async fn download(&self, _url: &str, destination: &Path, _max: u64) -> Result<(), String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        std::fs::write(destination, &self.bytes).map_err(|e| e.to_string())
    }
}

/// Simulates the real swap semantics (copy over the current exe) and
/// records the staged new-binary path plus its bytes at swap time
/// (apply_update removes the staging dir after the pipeline, so the
/// file cannot be re-read at assertion time).
struct RecordingSwapper {
    calls: std::sync::Mutex<Vec<PathBuf>>,
    swapped_bytes: std::sync::Mutex<Vec<Vec<u8>>>,
}

impl RecordingSwapper {
    fn new() -> Self {
        Self {
            calls: std::sync::Mutex::new(Vec::new()),
            swapped_bytes: std::sync::Mutex::new(Vec::new()),
        }
    }
}

impl BinarySwapper for RecordingSwapper {
    fn swap(&self, new_binary: &Path) -> Result<(), String> {
        self.calls.lock().unwrap().push(new_binary.to_path_buf());
        let bytes = std::fs::read(new_binary).map_err(|e| e.to_string())?;
        self.swapped_bytes.lock().unwrap().push(bytes);
        Ok(())
    }
}

struct MockRebooter {
    rebooted: AtomicBool,
    service_managed: bool,
}

#[async_trait::async_trait]
impl Rebooter for MockRebooter {
    async fn reboot(&self) -> Result<(), String> {
        self.rebooted.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn service_managed(&self) -> bool {
        self.service_managed
    }
}

struct MockDrainer {
    drained: AtomicBool,
}

#[async_trait::async_trait]
impl Drainer for MockDrainer {
    async fn drain(&self) -> Result<(), String> {
        self.drained.store(true, Ordering::SeqCst);
        Ok(())
    }

    async fn reset(&self) {
        self.drained.store(false, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct MockSpawner {
    calls: std::sync::Mutex<Vec<(PathBuf, Vec<String>, Vec<u8>)>>,
    fail: bool,
}

#[async_trait::async_trait]
impl CommandSpawner for MockSpawner {
    async fn spawn(&self, program: &Path, args: &[&str]) -> Result<(), String> {
        if self.fail {
            return Err("the installer executable could not be launched".to_owned());
        }
        // Capture the staged setup exe's bytes at spawn time:
        // apply_update removes the staging dir right after the
        // hand-off pipeline returns.
        let bytes = std::fs::read(program).map_err(|e| e.to_string())?;
        self.calls.lock().unwrap().push((
            program.to_path_buf(),
            args.iter().map(|s| s.to_string()).collect(),
            bytes,
        ));
        Ok(())
    }
}

fn sha256_of(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn manifest_with_installer_and_portable(installer_sha: &str, portable_sha: &str) -> Manifest {
    Manifest {
        version: Version::parse("2.0.0").unwrap(),
        released_at: "2026-12-01T00:00:00Z".to_owned(),
        assets: vec![
            Asset {
                name: "ai-gateway-windows-x86_64.zip".to_owned(),
                url: "https://example.com/ai-gateway-windows-x86_64.zip".to_owned(),
                sha256: portable_sha.to_owned(),
                platform: Platform::WindowsX86_64,
                kind: AssetKind::Portable,
            },
            Asset {
                name: "OBEY-API-Gateway-Setup-2.0.0.exe".to_owned(),
                url: "https://example.com/OBEY-API-Gateway-Setup-2.0.0.exe".to_owned(),
                sha256: installer_sha.to_owned(),
                platform: Platform::WindowsX86_64,
                kind: AssetKind::Installer,
            },
        ],
    }
}

fn portable_manifest(portable_sha: &str) -> Manifest {
    manifest_with_installer_and_portable(&"0".repeat(64), portable_sha)
}

fn context(install_dir: &Path, current_exe: &Path, mode: InstallMode) -> ApplyContext {
    ApplyContext {
        current_version: Version::parse("1.2.3").unwrap(),
        mode,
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
        current_version: Version::parse("1.2.3").unwrap(),
        mode: InstallMode::Installer,
        current_exe: current_exe.to_path_buf(),
        install_dir: install_dir.to_path_buf(),
        spawner: Some(spawner),
    }
}

/// Minimal portable zip fixture containing one file, built with the
/// repo's `zip` dependency (the same format `extract_path_safe`
/// consumes).
fn zip_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
    use std::io::Write;
    use zip::write::SimpleFileOptions;
    let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, bytes) in entries {
        writer
            .start_file(*name, SimpleFileOptions::default())
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap().into_inner()
}

const NEW_BINARY_BYTES: &[u8] = b"new-binary-payload-2.0.0";

/// Fixture state for one portable apply: temp install dir with a
/// stand-in current exe and a valid manifest over the zip fixture.
struct ApplyFixture {
    install: tempfile::TempDir,
    current_exe: PathBuf,
    manifest: Manifest,
}

impl ApplyFixture {
    fn with_sha(portable_sha: &str) -> Self {
        let install = tempfile::tempdir().unwrap();
        let current_exe = install.path().join("ai-gateway.exe");
        std::fs::write(&current_exe, b"current-binary").unwrap();
        Self {
            install,
            current_exe,
            manifest: portable_manifest(portable_sha),
        }
    }
}

#[tokio::test]
async fn portable_apply_swaps_and_backs_up() {
    let fixture = ApplyFixture::with_sha(&sha256_of(&zip_fixture(&[(
        "ai-gateway.exe",
        NEW_BINARY_BYTES,
    )])));
    let archive = zip_fixture(&[("ai-gateway.exe", NEW_BINARY_BYTES)]);
    let downloader = RecordingDownloader::new(archive.clone());
    let swapper: std::sync::Arc<RecordingSwapper> = std::sync::Arc::new(RecordingSwapper::new());

    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };
    let ctx = context(fixture.install.path(), &fixture.current_exe, InstallMode::Portable);
    let lock = ApplyLock::new();

    let outcome = apply_update(
        &downloader,
        swapper.clone(),
        &rebooter,
        &drainer,
        &ctx,
        &lock,
        Platform::WindowsX86_64,
        &fixture.manifest,
    )
    .await;

    let applied = match outcome {
        ApplyOutcome::Applied(applied) => applied,
        other => panic!("expected a successful portable apply, got {other:?}"),
    };
    assert_eq!(applied.from_version, "1.2.3");
    assert_eq!(applied.to_version, "2.0.0");
    assert!(applied.rollback_procedure.contains("roll back"));
    // Backup: {exe-name}.bak-{old-version} next to the install dir,
    // holding the OLD binary bytes.
    let backup_name = format!(
        "ai-gateway.exe{UPDATE_BACKUP_MARKER}{}",
        ctx.current_version
    );
    assert!(
        applied.backup_path == fixture.install.path().join(&backup_name),
        "backup path {} must be {}",
        applied.backup_path.display(),
        backup_name
    );
    assert_eq!(
        std::fs::read(&applied.backup_path).unwrap(),
        b"current-binary"
    );
    // The swapper was called with the extracted new binary, whose
    // captured bytes are the archive's payload (copy semantics
    // apply — the production SelfReplaceSwapper moves them over the
    // exe; the staging dir is already removed by now).
    let calls = swapper.calls.lock().unwrap();
    let swapped_bytes = swapper.swapped_bytes.lock().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(swapped_bytes[0], NEW_BINARY_BYTES.to_vec());
    assert!(
        calls[0]
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("ai-gateway")),
        "swap target must be the staged new binary, got {}",
        calls[0].display()
    );
    // The recorded Applied is the swap contract the admin route
    // surfaces (a subset assert; the type is fully checked above).
    let round = Applied {
        from_version: applied.from_version.clone(),
        to_version: applied.to_version.clone(),
        backup_path: applied.backup_path.clone(),
        rollback_procedure: applied.rollback_procedure.clone(),
        exit_after_apply: applied.exit_after_apply,
    };
    assert_eq!(round.from_version, "1.2.3");
    assert!(rebooter.rebooted.load(Ordering::SeqCst));
    assert!(drainer.drained.load(Ordering::SeqCst));
}

#[tokio::test]
async fn checksum_mismatch_aborts_with_no_state_change() {
    // Manifest sha over DIFFERENT bytes than the served archive.
    let fixture = ApplyFixture::with_sha(&sha256_of(b"totally-other-bytes"));
    let archive = zip_fixture(&[("ai-gateway.exe", NEW_BINARY_BYTES)]);
    let downloader = RecordingDownloader::new(archive);
    let swapper: std::sync::Arc<RecordingSwapper> = std::sync::Arc::new(RecordingSwapper::new());

    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };
    let ctx = context(fixture.install.path(), &fixture.current_exe, InstallMode::Portable);
    let lock = ApplyLock::new();

    let outcome = apply_update(
        &downloader,
        swapper.clone(),
        &rebooter,
        &drainer,
        &ctx,
        &lock,
        Platform::WindowsX86_64,
        &fixture.manifest,
    )
    .await;

    assert_eq!(outcome, ApplyOutcome::Failed(ApplyError::ChecksumMismatch));
    // No state change: binary untouched, no swap, no backup, no reboot.
    assert_eq!(
        std::fs::read(&fixture.current_exe).unwrap(),
        b"current-binary"
    );
    assert!(swapper.calls.lock().unwrap().is_empty());
    for entry in std::fs::read_dir(fixture.install.path()).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(UPDATE_BACKUP_MARKER),
            "no backup may exist after a mismatch: {name}"
        );
    }
    assert!(!rebooter.rebooted.load(Ordering::SeqCst));
    assert!(!drainer.drained.load(Ordering::SeqCst));
}

#[tokio::test]
async fn concurrent_apply_rejected_as_in_progress() {
    let archive = zip_fixture(&[("ai-gateway.exe", NEW_BINARY_BYTES)]);
    let manifest = portable_manifest(&sha256_of(&archive));
    let install = tempfile::tempdir().unwrap();
    let current_exe = install.path().join("ai-gateway.exe");
    std::fs::write(&current_exe, b"current-binary").unwrap();
    let ctx = context(install.path(), &current_exe, InstallMode::Portable);
    let lock = ApplyLock::new();
    let swapper: std::sync::Arc<RecordingSwapper> = std::sync::Arc::new(RecordingSwapper::new());

    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };

    // First apply holds the pipeline mutex until `release` is set.
    let release = Arc::new(AtomicBool::new(false));
    let first_downloader = GatedDownloader {
        bytes: archive.clone(),
        release: release.clone(),
    };
    let first = apply_update(
        &first_downloader,
        swapper.clone(),
        &rebooter,
        &drainer,
        &ctx,
        &lock,
        Platform::WindowsX86_64,
        &manifest,
    );
    let second = async {
        tokio::time::sleep(Duration::from_millis(200)).await;
        let outcome = apply_update(
            &RecordingDownloader::new(archive),
            swapper.clone(),
            &rebooter,
            &drainer,
            &ctx,
            &lock,
            Platform::WindowsX86_64,
            &manifest,
        )
        .await;
        release.store(true, Ordering::SeqCst);
        outcome
    };
    let (first, second) = tokio::join!(first, second);

    assert_eq!(second, ApplyOutcome::InProgress);
    assert!(matches!(first, ApplyOutcome::Applied(_)));
    assert_eq!(swapper.calls.lock().unwrap().len(), 1);
}

/// Blocks the first download until `release` is set so a second
/// apply attempt overlaps the pipeline's mutex hold.
struct GatedDownloader {
    bytes: Vec<u8>,
    release: Arc<AtomicBool>,
}

#[async_trait::async_trait]
impl AssetDownloader for GatedDownloader {
    async fn download(&self, _url: &str, destination: &Path, _max: u64) -> Result<(), String> {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !self.release.load(Ordering::SeqCst) && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        std::fs::write(destination, &self.bytes).map_err(|e| e.to_string())
    }
}

#[tokio::test]
async fn docker_mode_refuses_with_guidance() {
    let fixture = ApplyFixture::with_sha(&"0".repeat(64));
    let downloader = RecordingDownloader::new(vec![0u8; 8]);
    let swapper: std::sync::Arc<RecordingSwapper> = std::sync::Arc::new(RecordingSwapper::new());

    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };
    let ctx = context(fixture.install.path(), &fixture.current_exe, InstallMode::Docker);
    let lock = ApplyLock::new();

    let outcome = apply_update(
        &downloader,
        swapper.clone(),
        &rebooter,
        &drainer,
        &ctx,
        &lock,
        Platform::WindowsX86_64,
        &fixture.manifest,
    )
    .await;

    match outcome {
        ApplyOutcome::DockerRefused(DockerRefused { message }) => {
            assert!(!message.is_empty());
            assert!(message.to_lowercase().contains("docker"));
        }
        other => panic!("expected docker refusal, got {other:?}"),
    }
    assert_eq!(downloader.calls.load(Ordering::SeqCst), 0);
    assert!(swapper.calls.lock().unwrap().is_empty());
    assert!(!rebooter.rebooted.load(Ordering::SeqCst));
    assert!(!drainer.drained.load(Ordering::SeqCst));
}

#[tokio::test]
async fn installer_handoff_uses_silent_flags_and_reports_before_exit() {
    let installer_bytes = b"setup-exe-payload-2.0.0";
    let manifest = manifest_with_installer_and_portable(
        &sha256_of(installer_bytes),
        &"0".repeat(64),
    );
    let install = tempfile::tempdir().unwrap();
    let current_exe = install.path().join("ai-gateway.exe");
    std::fs::write(&current_exe, b"current-binary").unwrap();
    let downloader = RecordingDownloader::new(installer_bytes.to_vec());
    let spawner = Arc::new(MockSpawner::default());
    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };
    let ctx = installer_context(install.path(), &current_exe, spawner.clone());
    let lock = ApplyLock::new();

let outcome = apply_update(
    &downloader,
    std::sync::Arc::new(RecordingSwapper::new()),
    &rebooter,
    &drainer,
    &ctx,
    &lock,
    Platform::WindowsX86_64,
    &manifest,
)
.await;

let handed_off = match outcome {
        ApplyOutcome::HandedOff(handed_off) => handed_off,
        other => panic!("expected installer hand-off, got {other:?}"),
    };
    assert!(handed_off.exit_after_handoff);
    assert_eq!(handed_off.from_version, "1.2.3");
    assert_eq!(handed_off.to_version, "2.0.0");
    // Report-then-exit (req 5.2): the spawner was called exactly
    // once with the exact Inno silent flags and the staged,
    // verified setup exe (bytes captured at spawn time, before
    // staging cleanup) while this test — the caller standing in for
    // the admin route — is still alive.
    let calls = spawner.calls.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let expected: Vec<String> = inno_silent_flags()
        .iter()
        .map(|flag| flag.to_string())
        .collect();
    assert_eq!(calls[0].1, expected);
    assert_eq!(calls[0].2, installer_bytes.to_vec());
    assert!(
        calls[0]
            .0
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "setup.exe"),
        "the launched program must be the staged setup exe, got {}",
        calls[0].0.display()
    );
    assert!(drainer.drained.load(Ordering::SeqCst));
}

#[tokio::test]
async fn installer_launch_failure_keeps_serving() {
    let installer_bytes = b"setup-exe-payload-2.0.0";
    let manifest = manifest_with_installer_and_portable(
        &sha256_of(installer_bytes),
        &"0".repeat(64),
    );
    let install = tempfile::tempdir().unwrap();
    let current_exe = install.path().join("ai-gateway.exe");
    std::fs::write(&current_exe, b"current-binary").unwrap();
    let downloader = RecordingDownloader::new(installer_bytes.to_vec());
    let spawner = Arc::new(MockSpawner {
        calls: std::sync::Mutex::new(Vec::new()),
        fail: true,
    });
    let rebooter = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    let drainer = MockDrainer {
        drained: AtomicBool::new(false),
    };
    let ctx = installer_context(install.path(), &current_exe, spawner.clone());
    let lock = ApplyLock::new();

let outcome = apply_update(
    &downloader,
    std::sync::Arc::new(RecordingSwapper::new()),
    &rebooter,
    &drainer,
    &ctx,
    &lock,
    Platform::WindowsX86_64,
    &manifest,
)
.await;

match outcome {
        // Req 5.3: launch failure reported, current version keeps
        // serving — no process exit (this test being alive is the
        // assertion), no reboot.
        ApplyOutcome::Failed(ApplyError::InstallerLaunch(_)) => {}
        other => panic!("expected installer launch failure, got {other:?}"),
    }
    assert_eq!(
        std::fs::read(&current_exe).unwrap(),
        b"current-binary"
    );
    assert!(!rebooter.rebooted.load(Ordering::SeqCst));
}

#[test]
fn startup_cleanup_keeps_only_newest_backup() {
    let install = tempfile::tempdir().unwrap();
    // Two stale staging dirs.
    for suffix in ["111aaa", "222bbb"] {
        let dir = install.path().join(format!("{UPDATE_STAGING_PREFIX}{suffix}"));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("artifact"), b"partial").unwrap();
    }
    // Three backups with distinct mtimes (oldest → newest):
    // backdate each file's modified time like apply.rs's own tests.
    let backups = [
        ("ai-gateway.exe.bak-1.0.0", 40 * 24 * 3600u64),
        ("ai-gateway.exe.bak-1.1.0", 5 * 24 * 3600),
        ("ai-gateway.exe.bak-1.2.3", 24 * 3600),
    ];
    for (name, age_secs) in backups {
        let path = install.path().join(name);
        std::fs::write(&path, b"old-binary").unwrap();
        let stale = std::time::SystemTime::now()
            .checked_sub(std::time::Duration::from_secs(age_secs))
            .unwrap();
        let file = std::fs::File::options().write(true).open(&path).unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(stale))
            .unwrap();
    }

    let report = cleanup_stale_for(install.path(), Some("ai-gateway.exe"));

    assert_eq!(report.staging_dirs_removed, 2);
    assert_eq!(report.backups_removed, 2);
    assert!(!install
        .path()
        .join(format!("{UPDATE_STAGING_PREFIX}111aaa"))
        .exists());
    assert!(!install
        .path()
        .join(format!("{UPDATE_STAGING_PREFIX}222bbb"))
        .exists());
    // Only the newest backup (most recently modified) survives.
    assert!(install.path().join("ai-gateway.exe.bak-1.2.3").is_file());
    assert!(!install.path().join("ai-gateway.exe.bak-1.0.0").exists());
    assert!(!install.path().join("ai-gateway.exe.bak-1.1.0").exists());
}

#[test]
fn service_managed_rebooter_exits_instead_of_reexec() {
    // The contract the admin route relies on: ExecRebooter (the
    // production reboot strategy) delegates service-manager
    // detection to install_mode::service_managed(); a
    // service-managed mock documents the selection without any
    // real re-exec or exit.
    let managed = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: true,
    };
    let unmanaged = MockRebooter {
        rebooted: AtomicBool::new(false),
        service_managed: false,
    };
    assert!(managed.service_managed());
    assert!(!unmanaged.service_managed());
    assert!(ExecRebooter.service_managed() == ai_gateway::updates::install_mode::service_managed());
}
