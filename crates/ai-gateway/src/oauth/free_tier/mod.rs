//! Free-tier provider stacking module family (oauth-free-tier-stacking spec).
//!
//! Submodules describe the zero-cost upstreams the gateway can stack behind
//! a provider:
//! - [`presets`]: static per-preset metadata (wire names, default base URLs,
//! auth kind, free-model predicate, data-handling caveats, docs URLs)
//! - [`catalog`]: per-preset free-model catalog sync feeding `/v1/models`
//!
//! Sibling submodules (preset resolution/validation, dispatch integration,
//! admin UI wiring) are added by later tasks of the spec.

pub mod catalog;
pub mod device_grant;
pub mod kilo;
pub mod orca_router;
pub mod presets;
pub mod quota;
pub mod registry;
pub mod store;
