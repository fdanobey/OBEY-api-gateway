//! Update subsystem (update-system spec).
//!
//! Current surface: the release-manifest model ([`manifest`]) with
//! strict parsing, HTTPS-only single-attempt fetching under a 256 KB
//! response cap, asset selection, and semver comparison; install-mode
//! detection ([`install_mode`]); the daily background checker and
//! on-demand check ([`check`]); and the apply pipeline ([`apply`])
//! with path-safe size-capped extraction, an apply mutex, swap via
//! `self-replace` and an injectable `Rebooter` for portable installs,
//! the Inno silent-flag installer hand-off with
//! verify-before-launch and an injectable `CommandSpawner`, and the
//! informational-only Docker refusal. The admin surface (routes +
//! Updates card) consumes these via the gateway's `AppState`.
//!
//! _Requirements: 1.1, 1.2, 1.3, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 4.1-4.7, 5.1-5.3, 7.1-7.5_

pub mod apply;
pub mod check;
pub mod install_mode;
pub mod manifest;

// Root re-exports stay minimal (style review): only the names other
// modules consume through `updates::` directly. Everything else is
// reachable through its submodule path (`updates::apply::...` etc.).
pub use apply::{apply_update, cleanup_stale, ApplyOutcome};
pub use check::{UpdateChecker, UpdateSnapshot, UpdateState};
pub use install_mode::InstallMode;
