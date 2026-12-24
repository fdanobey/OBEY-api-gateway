#[cfg(target_os = "windows")]
use std::ffi::OsStr;
#[cfg(target_os = "windows")]
use std::os::windows::ffi::OsStrExt;

#[derive(Debug, thiserror::Error)]
pub enum InstanceError {
    // Constructed only on Windows (CreateMutexW failure); the non-Windows
    // acquire path is infallible, so the variant is dead there by design.
    #[cfg_attr(not(target_os = "windows"), allow(dead_code))]
    #[error("failed to create application mutex")]
    MutexCreationFailed,
}

/// Name suffix for the named auto-reset event the FIRST instance waits
/// on and a second instance signals to request a raise/focus (Req 25.7;
/// F-51). Derived from the mutex name so both stay namespaced per app.
#[cfg(target_os = "windows")]
const RAISE_EVENT_SUFFIX: &str = "-raise-event";

/// Explicit `Local\` prefix for the kernel object names: the mutex and
/// raise event are per-login-session (a different session may run its
/// own gateway; the listening port is the cross-session arbiter).
#[cfg(target_os = "windows")]
const SESSION_SCOPE_PREFIX: &str = "Local\\";

/// Window class used by the `tray-item` crate's hidden message window
/// (tray-item 0.10 `init_window`, class "my_window"). The first
/// instance's tray icon is bound to this window; raising it brings the
/// existing instance forward instead of only logging.
#[cfg(target_os = "windows")]
const TRAY_WINDOW_CLASS: &str = "my_window";

// Self-contained Win32 declarations (Req 25.10; F-54): this file is
// compiled into BOTH the tray build (via the `tray` module) and the
// no-tray headless build (included directly by the binary), so it must
// not depend on the `winapi` crate — that dependency only exists under
// the `tray` feature. kernel32/user32 are always present on Windows.
#[cfg(target_os = "windows")]
mod win32 {
    const ERROR_ALREADY_EXISTS: u32 = 183;
    pub const EVENT_MODIFY_STATE: u32 = 0x0002;
    pub const WAIT_OBJECT_0: u32 = 0;
    pub const SW_RESTORE: i32 = 9;

    #[link(name = "kernel32")]
    extern "system" {
        pub fn CreateMutexW(
            lp_mutex_attributes: *mut core::ffi::c_void,
            b_initial_owner: i32,
            lp_name: *const u16,
        ) -> *mut core::ffi::c_void;
        pub fn GetLastError() -> u32;
        pub fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
        pub fn CreateEventW(
            lp_event_attributes: *mut core::ffi::c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> *mut core::ffi::c_void;
        pub fn OpenEventW(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            lp_name: *const u16,
        ) -> *mut core::ffi::c_void;
        pub fn SetEvent(h_event: *mut core::ffi::c_void) -> i32;
        pub fn WaitForSingleObject(h_handle: *mut core::ffi::c_void, dw_milliseconds: u32) -> u32;
    }

 #[link(name = "user32")]
 extern "system" {
 pub fn FindWindowW(lp_class_name: *const u16, lp_window_name: *const u16) -> *mut core::ffi::c_void;
 pub fn ShowWindow(hwnd: *mut core::ffi::c_void, n_cmd_show: i32) -> i32;
 pub fn SetForegroundWindow(hwnd: *mut core::ffi::c_void) -> i32;
 pub fn GetWindowThreadProcessId(
 hwnd: *mut core::ffi::c_void,
 lpdw_process_id: *mut u32,
 ) -> u32;
 }

 #[link(name = "kernel32")]
 extern "system" {
 pub fn GetCurrentProcessId() -> u32;
 }

    pub fn is_invalid_handle(handle: *mut core::ffi::c_void) -> bool {
        // INVALID_HANDLE_VALUE is -1 cast to HANDLE.
        handle.is_null() || handle as isize == -1
    }

    pub fn last_error_is_already_exists() -> bool {
        // SAFETY: GetLastError has no preconditions.
        unsafe { GetLastError() == ERROR_ALREADY_EXISTS }
    }
}

#[derive(Debug)]
pub struct SingleInstanceGuard {
    app_id: String,
    already_running: bool,
    #[cfg(target_os = "windows")]
    handle: *mut core::ffi::c_void,
    /// Named event a second instance signals to request a raise/focus
    /// (Req 25.7; F-51). Present only on the FIRST instance (the event
    /// creator); a second instance exits right after signaling.
    #[cfg(target_os = "windows")]
    raise_event: Option<*mut core::ffi::c_void>,
}

impl SingleInstanceGuard {
pub fn acquire(app_id: &str) -> Result<Self, InstanceError> {
 #[cfg(target_os = "windows")]
 {
 let mut wide: Vec<u16> = OsStr::new(&Self::kernel_object_name(app_id))
 .encode_wide()
 .collect();
 wide.push(0);

            // SAFETY: null attributes are allowed; the name buffer is
            // NUL-terminated and outlives the call.
            let handle = unsafe {
                win32::CreateMutexW(std::ptr::null_mut(), 0, wide.as_ptr())
            };
            if win32::is_invalid_handle(handle) {
                return Err(InstanceError::MutexCreationFailed);
            }

            let already_running = win32::last_error_is_already_exists();

            // Only the first instance owns the raise event; a second
            // instance signals it and exits, so it never needs a handle.
            let raise_event = if already_running {
                None
            } else {
                Self::create_raise_event(app_id)
            };

            return Ok(Self {
                app_id: app_id.to_string(),
                already_running,
                handle,
                raise_event,
            });
        }

        #[cfg(not(target_os = "windows"))]
        {
            Ok(Self {
                app_id: app_id.to_string(),
                already_running: false,
            })
        }
    }

    pub fn is_already_running(&self) -> bool {
        self.already_running
    }

    /// Raise/focus the first instance (Req 25.7; F-51). Two
    /// cooperating channels:
    ///
    /// 1. Named auto-reset event `<app_id>-raise-event`: the first
    ///    instance creates it and (tray mode) periodically waits on
    ///    it; a second instance opens and signals it. Delivery works
    ///    even when the window is on another desktop.
    /// 2. `FindWindowW` on the tray crate's message-window class +
    ///    `SetForegroundWindow`, for a first instance without an event
    ///    pump (headless) or a missed signal.
    ///
    /// Both are best-effort; a failure is logged, never fatal.
    #[cfg(target_os = "windows")]
    pub fn bring_to_front(&self) {
        tracing::info!(app_id = %self.app_id, "Single-instance bring_to_front requested");

        if signal_raise_event(&Self::raise_event_name(&self.app_id)) {
            tracing::info!(
                app_id = %self.app_id,
                "Signaled the first instance's raise event"
            );
        }
        // Also focus directly: covers a first instance that has no
        // event pump (headless) and makes the raise immediate.
        focus_tray_window();
    }

    #[cfg(not(target_os = "windows"))]
    pub fn bring_to_front(&self) {
        tracing::info!(app_id = %self.app_id, "Single-instance bring_to_front requested");
    }

    /// Wait up to `timeout_ms` for a raise/focus request from a second
    /// instance. Returns true when a request was received. The first
    /// instance polls this from its event loop (Req 25.7; F-51).
    #[cfg(target_os = "windows")]
    #[allow(dead_code)] // polled only by the tray manager's event loop
    pub fn wait_for_raise(&self, timeout_ms: u32) -> bool {
        let Some(handle) = self.raise_event else {
            return false;
        };
        // SAFETY: the handle is valid until Drop.
        let result = unsafe { win32::WaitForSingleObject(handle, timeout_ms) };
        if result == win32::WAIT_OBJECT_0 {
            focus_tray_window();
            return true;
        }
        false
    }

    #[cfg(not(target_os = "windows"))]
    #[allow(dead_code)] // polled only by the tray manager's event loop
    pub fn wait_for_raise(&self, _timeout_ms: u32) -> bool {
        false
    }

    #[cfg(target_os = "windows")]
    fn create_raise_event(app_id: &str) -> Option<*mut core::ffi::c_void> {
        let name = Self::raise_event_name(app_id);
        let mut wide: Vec<u16> = OsStr::new(&name).encode_wide().collect();
        wide.push(0);
        // SAFETY: null attributes are allowed; auto-reset (0), initially
        // non-signaled (0); the name buffer is NUL-terminated and outlives
        // the call.
        let handle = unsafe {
            win32::CreateEventW(std::ptr::null_mut(), 0, 0, wide.as_ptr())
        };
        if handle.is_null() {
            tracing::warn!(app_id, "Failed to create the single-instance raise event");
            return None;
        }
        Some(handle)
    }

#[cfg(target_os = "windows")]
pub fn raise_event_name(app_id: &str) -> String {
 format!("{SESSION_SCOPE_PREFIX}{app_id}{RAISE_EVENT_SUFFIX}")
}

/// Mutex name for `app_id`, explicitly session-scoped (`Local\`).
 #[cfg(target_os = "windows")]
 fn kernel_object_name(app_id: &str) -> String {
 format!("{SESSION_SCOPE_PREFIX}{app_id}")
 }
}

/// Signal the first instance's raise event, if it exists.
#[cfg(target_os = "windows")]
fn signal_raise_event(name: &str) -> bool {
    let mut wide: Vec<u16> = OsStr::new(name).encode_wide().collect();
    wide.push(0);
    // SAFETY: EVENT_MODIFY_STATE is the minimal access for SetEvent; the
    // name buffer is NUL-terminated and outlives the call.
    let handle = unsafe { win32::OpenEventW(win32::EVENT_MODIFY_STATE, 0, wide.as_ptr()) };
    if handle.is_null() {
        return false;
    }
    // SAFETY: the handle came from OpenEventW and is valid until closed.
    let signaled = unsafe { win32::SetEvent(handle) } != 0;
    // SAFETY: closing the handle returned by OpenEventW exactly once.
    unsafe { win32::CloseHandle(handle) };
    if !signaled {
        tracing::warn!(name, "SetEvent failed for the single-instance raise request");
    }
    signaled
}

/// Focus/restore the first instance's tray message window.
#[cfg(target_os = "windows")]
fn focus_tray_window() {
    let mut wide_class: Vec<u16> = OsStr::new(TRAY_WINDOW_CLASS).encode_wide().collect();
    wide_class.push(0);
    // SAFETY: class name buffer is NUL-terminated and outlives the call;
    // a null window-name matches any window of the class.
    let hwnd = unsafe { win32::FindWindowW(wide_class.as_ptr(), std::ptr::null()) };
 if hwnd.is_null() {
 tracing::info!("Single-instance raise: no existing tray window found to focus");
 return;
 }
 // The tray crate's window class is shared by every process using
 // tray-item 0.10, so only touch a window owned by THIS process.
 let mut window_pid: u32 = 0;
 // SAFETY: hwnd comes from FindWindowW; a null out-pointer is not
 // passed, and the call has no other preconditions.
 unsafe {
 win32::GetWindowThreadProcessId(hwnd, &mut window_pid);
 }
 // SAFETY: GetCurrentProcessId has no preconditions.
 let current_pid = unsafe { win32::GetCurrentProcessId() };
 if window_pid != current_pid {
 tracing::info!(
 window_pid,
 current_pid,
 "Single-instance raise: matched tray window belongs to another process; not focusing it"
 );
 return;
 }
 // SAFETY: hwnd is owned by this process; both calls tolerate
 // stale handles (they simply fail).
 let (shown, foregrounded) = unsafe {
 (
 win32::ShowWindow(hwnd, win32::SW_RESTORE) != 0,
 win32::SetForegroundWindow(hwnd) != 0,
 )
 };
 if shown && foregrounded {
 tracing::info!("Single-instance raise: focused the existing tray window");
 } else {
 tracing::info!(
 shown,
 foregrounded,
 "Single-instance raise: tray window restore/focus partially failed"
 );
 }
}

impl Drop for SingleInstanceGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "windows")]
        unsafe {
            if !win32::is_invalid_handle(self.handle) {
                win32::CloseHandle(self.handle);
            }
            if let Some(handle) = self.raise_event {
                win32::CloseHandle(handle);
            }
        }
    }
}

/// Headless-mode single-instance acquisition (Req 25.10; F-54): the
/// headless build takes the SAME named mutex as tray mode, so
/// "single instance" holds across modes. Unlike tray mode there is no
/// window to raise — a second headless launch logs and exits 0, and
/// any tray window belonging to the first instance is still focused
/// best-effort.
#[cfg_attr(feature = "tray", allow(dead_code))] // the tray binary acquires via `SingleInstanceGuard::acquire` directly
pub fn acquire_headless(app_id: &str) -> Result<SingleInstanceGuard, InstanceError> {
    SingleInstanceGuard::acquire(app_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Req 25.10 (F-54): headless acquisition goes through the same
    /// named mutex as tray mode, and the raise-event name is derived
    /// from the app id (so both modes agree on the IPC channel).
    #[cfg(target_os = "windows")]
    #[test]
    fn tray_runtime_hardening_headless_shares_mutex_and_raise_event_name() {
        let guard = acquire_headless("obey-api-gateway-test-headless").unwrap();
        assert!(
            !guard.is_already_running(),
            "fresh test app id must not be already-running"
        );

        let second = SingleInstanceGuard::acquire("obey-api-gateway-test-headless").unwrap();
        assert!(
            second.is_already_running(),
            "a second acquire of the same app id must observe the first"
        );

 assert_eq!(
 SingleInstanceGuard::raise_event_name("obey-api-gateway"),
 // Session-scoped (MINOR-1): explicit `Local\` prefix.
 "Local\\obey-api-gateway-raise-event"
 );
        drop(second);
        drop(guard);
    }

    /// Req 25.7 (F-51): the first instance creates the raise event and a
    /// second instance can signal it; the first observes the signal.
    #[cfg(target_os = "windows")]
    #[test]
    fn tray_runtime_hardening_raise_event_is_signaled_to_first_instance() {
        let first = SingleInstanceGuard::acquire("obey-api-gateway-test-raise").unwrap();
        let second = SingleInstanceGuard::acquire("obey-api-gateway-test-raise").unwrap();
        assert!(second.is_already_running());

        second.bring_to_front();
        assert!(
            first.wait_for_raise(2_000),
            "the first instance must observe the raise signal"
        );
    }

    /// Non-Windows builds keep the benign no-op guard behavior.
    #[cfg(not(target_os = "windows"))]
    #[test]
    fn tray_runtime_hardening_non_windows_guard_is_never_already_running() {
        let guard = SingleInstanceGuard::acquire("obey-api-gateway-test").unwrap();
        assert!(!guard.is_already_running());
        assert!(!guard.wait_for_raise(0));
    }
}
