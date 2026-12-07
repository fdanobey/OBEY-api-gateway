//! Install-mode detection for the update subsystem.
//!
//! Determines the deployment variant of the single binary via filesystem
//! and environment sentinels only: the Docker `/.dockerenv` marker, the
//! Inno Setup `unins000.exe` uninstaller beside the running executable,
//! and a portable fallback. `service_managed` detects Linux
//! service-manager supervision (systemd, supervisord) so restarts can
//! exit and let the manager restart the process instead of re-exec.
//!
//! _Requirements: 6.2_

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallMode {
    Docker,
    Installer,
    Portable,
}

impl InstallMode {
 pub fn detect() -> Self {
 Self::detect_from(&dockerenv_path(), exe_dir().as_deref())
 }

 fn detect_from(dockerenv: &Path, exe_dir: Option<&Path>) -> Self {
 if dockerenv_probe_enabled() && dockerenv.exists() {
 return InstallMode::Docker;
 }
 if let Some(dir) = exe_dir {
 if dir.join("unins000.exe").exists() {
 return InstallMode::Installer;
 }
 }
 InstallMode::Portable
 }
}

/// B12 (review): the `/.dockerenv` sentinel is only meaningful on
/// Linux. On Windows the path resolves to the current drive's root,
/// where a stray `.dockerenv` file would falsely force Docker mode
/// (updates refused, mode mislabeled) — so non-Linux builds never
/// probe it.
#[cfg(target_os = "linux")]
fn dockerenv_probe_enabled() -> bool {
 true
}

#[cfg(not(target_os = "linux"))]
fn dockerenv_probe_enabled() -> bool {
 false
}

/// True when a service manager supervises the process (systemd or
/// supervisord), selecting exit-instead-of-re-exec restart behavior.
pub fn service_managed() -> bool {
    service_managed_from(env_var)
}

fn service_managed_from(env: impl Fn(&str) -> Option<String>) -> bool {
    env("INVOCATION_ID").is_some() || env("SUPERVISOR_NAME").is_some()
}

fn env_var(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

fn dockerenv_path() -> PathBuf {
    PathBuf::from("/.dockerenv")
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|exe| exe.parent().map(Path::to_path_buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn no_env(_: &str) -> Option<String> {
        None
    }

    fn empty_root() -> TempDir {
        tempfile::tempdir().expect("temp dir")
    }

#[test]
fn detects_docker_via_dockerenv_sentinel() {
 let root = empty_root();
 let dockerenv = root.path().join(".dockerenv");
 std::fs::write(&dockerenv, b"").expect("write sentinel");
 // B12: the dockerenv sentinel is only probed on Linux; on other
 // targets the same path is ignored (a Windows drive-root stray
 // file must not force Docker mode).
 if dockerenv_probe_enabled() {
 assert_eq!(InstallMode::detect_from(&dockerenv, None), InstallMode::Docker);
 } else {
 assert_eq!(InstallMode::detect_from(&dockerenv, None), InstallMode::Portable);
 }
}

    #[test]
    fn detects_installer_via_uninstaller_sentinel() {
        let root = empty_root();
        std::fs::write(root.path().join("unins000.exe"), b"").expect("write sentinel");
        assert_eq!(
            InstallMode::detect_from(root.path().join(".dockerenv").as_path(), Some(root.path())),
            InstallMode::Installer
        );
    }

    #[test]
    fn falls_back_to_portable_without_sentinels() {
        let root = empty_root();
        assert_eq!(
            InstallMode::detect_from(root.path().join(".dockerenv").as_path(), Some(root.path())),
            InstallMode::Portable
        );
    }

    #[test]
    fn missing_exe_dir_falls_back_to_portable() {
        let root = empty_root();
        assert_eq!(InstallMode::detect_from(root.path().join(".dockerenv").as_path(), None), InstallMode::Portable);
    }

#[test]
fn docker_sentinel_takes_precedence_over_installer() {
 let root = empty_root();
 std::fs::write(root.path().join("unins000.exe"), b"").expect("write sentinel");
 let dockerenv = root.path().join(".dockerenv");
 std::fs::write(&dockerenv, b"").expect("write sentinel");
 // B12: precedence holds where the dockerenv probe is live (Linux);
 // on other targets the probe is skipped and Installer wins.
 if dockerenv_probe_enabled() {
 assert_eq!(InstallMode::detect_from(&dockerenv, Some(root.path())), InstallMode::Docker);
 } else {
 assert_eq!(InstallMode::detect_from(&dockerenv, Some(root.path())), InstallMode::Installer);
 }
}

    #[test]
    fn service_managed_accepts_env_lookup() {
        for name in ["INVOCATION_ID", "SUPERVISOR_NAME"] {
            assert!(service_managed_from(|probe| (probe == name).then(|| "1".to_string())), "{name}");
        }
        assert!(!service_managed_from(no_env));
        assert!(!service_managed_from(|probe| (probe == "PATH").then(|| "C:\\bin".to_string())));
    }
}
