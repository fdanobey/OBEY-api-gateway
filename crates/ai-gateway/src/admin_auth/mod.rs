//! Admin authentication (SSO / RBAC / MFA) subsystem.
//!
//! Module folder for the `admin-sso-rbac-mfa` feature: `rbac`, `oidc`,
//! `totp`, `session`, `users`, `store`, and `middleware` (the Axum wiring).

pub mod middleware;
pub mod oidc;
pub mod rbac;
pub mod session;
pub mod store;
pub mod totp;
pub mod users;
