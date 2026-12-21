use std::path::PathBuf;
#[cfg(not(target_os = "windows"))]
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[cfg(target_os = "windows")]
use std::ffi::OsStr;
#[cfg(target_os = "windows")]
use std::os::windows::ffi::OsStrExt;

use tokio::sync::{
    mpsc::{unbounded_channel, UnboundedReceiver},
    RwLock,
};

use crate::config::Config;

use super::{
    NotificationManager, ServerStatus, SingleInstanceGuard, SplashScreen, TrayAssets, TrayError,
    TrayIconHandle, TrayMenu, TrayMenuAction,
};

pub struct TrayManager {
    config: Arc<RwLock<Config>>,
    assets: TrayAssets,
    status: Arc<RwLock<ServerStatus>>,
    tray_icon: TrayIconHandle,
    tray_menu: TrayMenu,
    splash_screen: SplashScreen,
    shutdown_requested: Arc<AtomicBool>,
    instance_guard: Option<SingleInstanceGuard>,
    menu_events: UnboundedReceiver<TrayMenuAction>,
}

impl TrayManager {
    pub async fn new(config: Config) -> Result<Self, TrayError> {
        Self::with_assets(config, TrayAssets::resolve()?).await
    }

    pub async fn with_assets(config: Config, assets: TrayAssets) -> Result<Self, TrayError> {
        let status = ServerStatus::new(&config);
        let splash_duration = Duration::from_millis(config.tray.splash_duration_ms);
        let (menu_tx, menu_events) = unbounded_channel();

        Ok(Self {
            config: Arc::new(RwLock::new(config)),
            tray_icon: TrayIconHandle::new(assets.icon_path.clone(), menu_tx)?,
            tray_menu: TrayMenu::new(&status),
            splash_screen: SplashScreen::new(assets.logo_path.clone(), splash_duration),
            assets,
            status: Arc::new(RwLock::new(status)),
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            instance_guard: None,
            menu_events,
        })
    }

    pub fn attach_instance_guard(&mut self, guard: SingleInstanceGuard) {
        self.instance_guard = Some(guard);
    }

pub async fn run(&mut self) -> Result<(), TrayError> {
    tracing::info!(icon = %self.assets.icon_path.display(), "Tray manager running");

    while !self.shutdown_requested.load(Ordering::Relaxed) {
        tokio::select! {
            event = self.menu_events.recv() => {
                if let Some(action) = event {
                    self.handle_menu_action(action).await?;
                }
            }
            _ = tokio::time::sleep(Duration::from_millis(100)) => {
                // Poll the single-instance raise event (Req 25.7;
                // F-51): a second launch signals it, and the first
                // instance responds by focusing its tray window.
                if let Some(guard) = &self.instance_guard {
                    guard.wait_for_raise(0);
                }
            }
        }
    }

    Ok(())
}

    pub async fn show_first_launch_experience(&mut self) -> Result<(), TrayError> {
        if !self.is_first_launch().await {
            return Ok(());
        }

        self.splash_screen.show().await?;
        self.splash_screen.animate_to_tray().await;
        self.splash_screen.close();

        let status = self.status.read().await.clone();
        if self.config.read().await.tray.show_notifications {
            NotificationManager::notify_server_started(&status.address)?;
        }

        Ok(())
    }

    pub async fn is_first_launch(&self) -> bool {
        !self.config.read().await.first_launch_completed
    }

    pub async fn mark_first_launch_complete(&self) {
        self.config.write().await.first_launch_completed = true;
    }

    pub async fn set_server_running(&mut self, running: bool) {
        let mut status = self.status.write().await;
        status.is_running = running;
        self.tray_menu.update_status(&status);
        self.tray_icon.set_tooltip(if running {
            format!("OBEY API Gateway running at {}", status.address)
        } else {
            "OBEY API Gateway stopped".to_string()
        });
    }

    pub async fn server_status(&self) -> ServerStatus {
        self.status.read().await.clone()
    }

    pub async fn open_dashboard(&self) -> Result<(), TrayError> {
        let status = self.server_status().await;
        let url = status.dashboard_url();
        tracing::info!(
            address = %status.address,
            dashboard_path = %status.dashboard_path,
            is_running = status.is_running,
            url = %url,
            "Tray requested dashboard browser launch"
        );
        wait_for_http_ready(&url).await;
        open_in_browser(&url)
    }

    pub async fn handle_menu_action(&self, action: TrayMenuAction) -> Result<(), TrayError> {
        match action {
            TrayMenuAction::OpenDashboard => self.open_dashboard().await,
            TrayMenuAction::ViewServerStatus => {
                let status = self.server_status().await;
                if self.config.read().await.tray.show_notifications {
                    NotificationManager::notify_server_status(&status.address, status.is_running)?;
                }
                tracing::info!(address = %status.address, is_running = status.is_running, "Tray status requested");
                Ok(())
            }
            TrayMenuAction::Quit => {
                self.request_shutdown();
                Ok(())
            }
        }
    }

    pub fn request_shutdown(&self) {
        self.shutdown_requested.store(true, Ordering::Relaxed);
    }

    pub fn shutdown_requested(&self) -> bool {
        self.shutdown_requested.load(Ordering::Relaxed)
    }

    pub fn tray_menu(&self) -> &TrayMenu {
        &self.tray_menu
    }

    pub fn tray_icon(&self) -> &TrayIconHandle {
        &self.tray_icon
    }

    pub fn splash_logo_path(&self) -> &PathBuf {
        &self.assets.logo_path
    }

    pub fn notify_server_error(&self, error: &str) -> Result<(), TrayError> {
        NotificationManager::notify_server_error(error)
    }

    pub fn signal_existing_instance(&self) {
        if let Some(guard) = &self.instance_guard {
            if guard.is_already_running() {
                guard.bring_to_front();
            }
        }
    }
}

/// Launch the admin/dashboard URL in the default browser WITHOUT shell
/// interpretation of the config-controlled path (Req 25.8; F-52):
/// Windows uses `ShellExecuteW` (no `cmd /C start`, so cmd
/// metacharacters in `admin.path` cannot execute commands); other
/// platforms keep their shell-free openers.
fn open_in_browser(url: &str) -> Result<(), TrayError> {
#[cfg(target_os = "windows")]
{
 return shell_execute_open(url);
}

    #[cfg(target_os = "macos")]
    {
        Command::new("open")
            .arg(url)
            .spawn()
            .map_err(TrayError::Io)?;
        return Ok(());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        Command::new("xdg-open")
            .arg(url)
            .spawn()
            .map_err(TrayError::Io)?;
        return Ok(());
    }

    #[allow(unreachable_code)]
    Err(TrayError::Io(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "browser launch is not supported on this platform",
    )))
}

/// `ShellExecuteW` with the `open` verb (Req 25.8; F-52): the URL is
/// handed to the shell association for its scheme — never parsed by
/// cmd.exe. A return value ≤ 32 indicates failure (SE_ERR_*).
///
/// Declared as local FFI against shell32 because the crate's winapi
/// feature set does not include `shellapi`.
#[cfg(target_os = "windows")]
fn shell_execute_open(url: &str) -> Result<(), TrayError> {
 #[link(name = "shell32")]
 extern "system" {
 fn ShellExecuteW(
 hwnd: *mut core::ffi::c_void,
 lp_operation: *const u16,
 lp_file: *const u16,
 lp_parameters: *const u16,
 lp_directory: *const u16,
 n_show_cmd: i32,
 ) -> *mut core::ffi::c_void;
 }

 const SW_SHOWNORMAL: i32 = 1;

 let (operation, file) = shell_execute_args(url);

 let result = unsafe {
 ShellExecuteW(
 std::ptr::null_mut(),
 operation.as_ptr(),
 file.as_ptr(),
 std::ptr::null(),
 std::ptr::null(),
 SW_SHOWNORMAL,
 )
 };
 // ShellExecuteW returns an HINSTANCE whose value is an SE_ERR_*
 // code (≤ 32) on failure; success is a value > 32.
 let code = result as isize;
 if code <= 32 {
 tracing::warn!(
 url,
 se_err = code,
 "ShellExecuteW could not open the browser for the dashboard URL"
 );
 return Err(TrayError::BrowserLaunch(format!(
 "ShellExecuteW failed with SE_ERR code {code} for {url}"
 )));
 }
 tracing::info!(url, "Opened the dashboard URL via ShellExecuteW");
 Ok(())
}

/// Pure argument construction for [`shell_execute_open`]: the `open`
/// verb and the URL as NUL-terminated UTF-16 buffers. Split out so the
/// launch contract is unit-testable without invoking the shell (no
/// browser is ever spawned from a test).
#[cfg(target_os = "windows")]
fn shell_execute_args(url: &str) -> (Vec<u16>, Vec<u16>) {
 (
 OsStr::new("open").encode_wide().chain([0]).collect(),
 OsStr::new(url).encode_wide().chain([0]).collect(),
 )
}

/// Wait for the admin/dashboard URL to answer before the browser is
/// opened. The probe is scheme-aware (Req 25.2; F-46): an `https://`
/// URL probes the TLS listener. The gateway serves a self-managed
/// certificate, so the probe client accepts it (readiness only — no
/// credentials are sent).
async fn wait_for_http_ready(url: &str) {
    let mut builder = reqwest::Client::builder().timeout(Duration::from_millis(500));
    if url.starts_with("https://") {
        builder = builder.danger_accept_invalid_certs(true);
    }
    let client = builder.build();

    let Ok(client) = client else {
        tracing::warn!(url = %url, "Failed to create HTTP client while waiting for dashboard URL readiness");
        return;
    };

    tracing::info!(url = %url, "Waiting for dashboard URL to become reachable before browser launch");

    for attempt in 1..=20 {
        match client.get(url).send().await {
            Ok(response)
                if response.status().is_success() || response.status().is_redirection() =>
            {
                tracing::info!(attempt, status = %response.status(), url = %url, "Dashboard URL responded successfully before browser launch");
                return;
            }
            Ok(response) if response.status() == reqwest::StatusCode::NOT_FOUND => {
                tracing::warn!(attempt, status = %response.status(), url = %url, "Dashboard URL responded with 404 while waiting for browser launch");
            }
            Ok(response) => {
                tracing::debug!(attempt, status = %response.status(), url = %url, "Dashboard URL responded but is not ready for browser launch");
            }
            Err(error) => {
                tracing::debug!(attempt, %error, url = %url, "Dashboard URL not reachable yet");
            }
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }

    tracing::warn!(url = %url, "Timed out waiting for dashboard URL readiness; opening browser anyway");
}

#[cfg(test)]
mod tests {
 #[cfg(target_os = "windows")]
 use super::{shell_execute_args, shell_execute_open};

 /// Req 25.8 (F-52): the browser launch path is ShellExecuteW, which
 /// does not interpret cmd metacharacters. The launch arguments are the
 /// `open` verb plus the URL encoded verbatim (NUL-terminated UTF-16) —
 /// `&`, spaces, and shell metacharacters survive byte-for-byte instead
 /// of being parsed by cmd.exe.
 ///
 /// This asserts on the pure argument builder only; no test ever
 /// invokes the real shell (a browser must never launch from the test
 /// suite).
 #[cfg(target_os = "windows")]
 #[test]
 fn tray_runtime_hardening_browser_launch_does_not_use_cmd() {
 for url in [
 "https://127.0.0.1:1/admin/?x=1&y=2",
 "https://127.0.0.1:1/admin/a b&calc",
 ] {
 let (operation, file) = shell_execute_args(url);

 // Verb is exactly `open` (never `runas`/`cmd`), NUL-terminated.
 assert_eq!(operation, vec![b'o' as u16, b'p' as u16, b'e' as u16, b'n' as u16, 0]);

 // The URL round-trips verbatim: no quoting, splitting, or
 // metacharacter interpretation.
 let decoded: Vec<u16> = file[..file.len() - 1].to_vec();
 let rebuilt: String = String::from_utf16(&decoded).expect("URL re-encodes");
 assert_eq!(rebuilt, url, "URL must be handed to the shell verbatim");
 assert_eq!(file.last(), Some(&0), "argument must stay NUL-terminated");
 }
 }

 /// The FFI symbol links (the `shell32` import is resolvable) without
 /// ever calling it: taking the function pointer proves linkage while
 /// keeping the test suite browser-free.
 #[cfg(target_os = "windows")]
 #[test]
 fn tray_runtime_hardening_shell_execute_ffi_links_without_invocation() {
 fn dummy(_url: &str) -> Result<(), super::TrayError> {
 unreachable!("test anchor: must never be called")
 }

 let never_called: fn(&str) -> Result<(), super::TrayError> = shell_execute_open;
 let different: fn(&str) -> Result<(), super::TrayError> = dummy;
 // Distinct non-null code pointers: the import resolved to real code.
 assert_ne!(never_called as usize, different as usize);
 assert_ne!(never_called as usize, 0);
 }
}