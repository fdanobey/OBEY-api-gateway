//! Preset metadata for free-tier providers (oauth-free-tier-stacking spec).
//!
//! Each [`FreeTierPreset`] describes one zero-cost upstream the gateway can
//! stack: its wire name, default base URL, authentication kind, free-model
//! predicate, data-handling caveat and docs URL. The metadata is pure data —
//! dispatch, validation and token handling live in sibling modules added by
//! later tasks of the spec.
//!
//! Cloudflare Workers AI has no default base URL: its REST endpoint is
//! account-scoped
//! (`https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1`), so
//! the provider config must carry an explicit `base_url`.

use serde::{Deserialize, Serialize};

/// Default API base for the `kilo` preset.
pub const KILO_DEFAULT_BASE_URL: &str = "https://ai-gateway.kilo.ai/api/v1";

/// Default API base for the `orca-router` preset.
pub const ORCA_ROUTER_DEFAULT_BASE_URL: &str = "https://api.orcarouter.ai/v1";

/// Default API base for the `bazaarlink` preset.
pub const BAZAARLINK_DEFAULT_BASE_URL: &str = "https://api.bazaarlink.ai/v1";

/// Default API base for the `kado` preset.
pub const KADO_DEFAULT_BASE_URL: &str = "https://api.kado.so/v1";

/// How a free-tier provider authenticates requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthKind {
    /// Device-flow OAuth login (same pattern as the GitHub Copilot module
    /// family under [`crate::oauth`]).
    DeviceOauth,
    /// Static API token sent as a Bearer credential.
    ApiToken,
}

/// Known free-tier provider presets.
///
/// Wire names are stable kebab-case identifiers stored in
/// `Provider::free_tier_preset`; unknown values are rejected by serde when
/// the enum is deserialized directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FreeTierPreset {
    /// Kilo AI Gateway free models (`:free` suffix / `kilo-auto/free`).
    Kilo,
    /// Orca Router free models (`-free` suffix / `orcarouter/free`).
    OrcaRouter,
    /// Cloudflare Workers AI (account-scoped base URL required).
    CloudflareWorkersAi,
    /// Bazaar Link (`auto:free`).
    BazaarLink,
    /// Kado (all models free of charge).
    Kado,
}

impl FreeTierPreset {
    /// Resolve a wire name to a preset; `None` for unknown values.
    pub fn from_wire(value: &str) -> Option<Self> {
        match value {
            "kilo" => Some(Self::Kilo),
            "orca-router" => Some(Self::OrcaRouter),
            "cloudflare-workers-ai" => Some(Self::CloudflareWorkersAi),
            "bazaarlink" => Some(Self::BazaarLink),
            "kado" => Some(Self::Kado),
            _ => None,
        }
    }

    /// The wire name for this preset (inverse of [`Self::from_wire`]).
    pub fn wire_name(&self) -> &'static str {
        match self {
            Self::Kilo => "kilo",
            Self::OrcaRouter => "orca-router",
            Self::CloudflareWorkersAi => "cloudflare-workers-ai",
            Self::BazaarLink => "bazaarlink",
            Self::Kado => "kado",
        }
    }

    /// Default API base URL, or `None` when the endpoint is account-scoped
    /// and must be supplied explicitly (Cloudflare Workers AI).
    pub fn default_base_url(&self) -> Option<&'static str> {
        match self {
            Self::Kilo => Some(KILO_DEFAULT_BASE_URL),
            Self::OrcaRouter => Some(ORCA_ROUTER_DEFAULT_BASE_URL),
            Self::CloudflareWorkersAi => None,
            Self::BazaarLink => Some(BAZAARLINK_DEFAULT_BASE_URL),
            Self::Kado => Some(KADO_DEFAULT_BASE_URL),
        }
    }

    /// How the preset authenticates upstream requests.
    pub fn auth_kind(&self) -> AuthKind {
        match self {
            Self::Kilo | Self::OrcaRouter => AuthKind::DeviceOauth,
            Self::CloudflareWorkersAi | Self::BazaarLink | Self::Kado => AuthKind::ApiToken,
        }
    }

    /// Whether `model_id` is served free of charge by this preset.
    ///
    /// Cloudflare Workers AI and Kado serve every model free, so any
    /// non-empty id qualifies.
    pub fn is_free_model(&self, model_id: &str) -> bool {
        match self {
            Self::Kilo => model_id.ends_with(":free") || model_id == "kilo-auto/free",
            Self::OrcaRouter => model_id.ends_with("-free") || model_id == "orcarouter/free",
            Self::BazaarLink => model_id == "auto:free",
            Self::CloudflareWorkersAi | Self::Kado => !model_id.is_empty(),
        }
    }

    /// Data-handling caveat shown in the admin UI, or `None` when the preset
    /// has no known caveat.
    pub fn caveat(&self) -> Option<&'static str> {
        match self {
            Self::Kilo => Some("Free models may train on prompts (NVIDIA trial terms)"),
            Self::OrcaRouter => None,
            Self::CloudflareWorkersAi => None,
            Self::BazaarLink => Some("Injects an advertising header into responses"),
            Self::Kado => Some("Injects a non-removable sponsor string server-side"),
        }
    }

    /// Documentation URL for the preset.
    pub fn docs_url(&self) -> &'static str {
        match self {
            Self::Kilo => "https://kilo.ai/docs",
            Self::OrcaRouter => "https://docs.orcarouter.ai",
            Self::CloudflareWorkersAi => "https://developers.cloudflare.com/workers-ai/",
            Self::BazaarLink => "https://bazaarlink.ai",
            Self::Kado => "https://kado.so",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_PRESETS: [FreeTierPreset; 5] = [
        FreeTierPreset::Kilo,
        FreeTierPreset::OrcaRouter,
        FreeTierPreset::CloudflareWorkersAi,
        FreeTierPreset::BazaarLink,
        FreeTierPreset::Kado,
    ];

    #[test]
    fn wire_name_round_trips_for_all_presets() {
        for preset in ALL_PRESETS {
            let wire = serde_json::to_string(&preset).expect("serialize preset");
            assert_eq!(
                serde_json::from_str::<FreeTierPreset>(&wire).expect("deserialize preset"),
                preset
            );
            assert_eq!(FreeTierPreset::from_wire(preset.wire_name()), Some(preset));
        }
    }

    #[test]
    fn from_wire_rejects_unknown_values() {
        for value in [
            "",
            "unknown",
            "KILO",
            "kilo ",
            " cloudflare-workers-ai",
            "orca",
            "cloudflare_workers_ai",
            "bazaar-link",
        ] {
            assert_eq!(FreeTierPreset::from_wire(value), None, "{value:?}");
        }
    }

    #[test]
    fn serde_rejects_unknown_wire_names() {
        assert!(serde_json::from_str::<FreeTierPreset>("\"unknown\"").is_err());
        assert!(serde_json::from_str::<FreeTierPreset>("\"\"").is_err());
    }

    #[test]
    fn default_base_urls_match_preset() {
        assert_eq!(
            FreeTierPreset::Kilo.default_base_url(),
            Some("https://ai-gateway.kilo.ai/api/v1")
        );
        assert_eq!(
            FreeTierPreset::OrcaRouter.default_base_url(),
            Some("https://api.orcarouter.ai/v1")
        );
        assert_eq!(
            FreeTierPreset::BazaarLink.default_base_url(),
            Some("https://api.bazaarlink.ai/v1")
        );
        assert_eq!(
            FreeTierPreset::Kado.default_base_url(),
            Some("https://api.kado.so/v1")
        );
        assert_eq!(FreeTierPreset::CloudflareWorkersAi.default_base_url(), None);
    }

    #[test]
    fn auth_kind_matches_preset() {
        assert_eq!(FreeTierPreset::Kilo.auth_kind(), AuthKind::DeviceOauth);
        assert_eq!(
            FreeTierPreset::OrcaRouter.auth_kind(),
            AuthKind::DeviceOauth
        );
        assert_eq!(
            FreeTierPreset::CloudflareWorkersAi.auth_kind(),
            AuthKind::ApiToken
        );
        assert_eq!(
            FreeTierPreset::BazaarLink.auth_kind(),
            AuthKind::ApiToken
        );
        assert_eq!(FreeTierPreset::Kado.auth_kind(), AuthKind::ApiToken);
    }

    #[test]
    fn kilo_free_model_predicate() {
        let preset = FreeTierPreset::Kilo;
        assert!(preset.is_free_model("qwen/qwen3-235b:free"));
        assert!(preset.is_free_model("kilo-auto/free"));
        assert!(preset.is_free_model(":free"));
        assert!(!preset.is_free_model("gpt-4o"));
        assert!(!preset.is_free_model("kilo-auto"));
        assert!(!preset.is_free_model("free"));
        assert!(!preset.is_free_model(""));
    }

    #[test]
    fn orca_router_free_model_predicate() {
        let preset = FreeTierPreset::OrcaRouter;
        assert!(preset.is_free_model("gpt-4o-mini-free"));
        assert!(preset.is_free_model("orcarouter/free"));
        assert!(preset.is_free_model("-free"));
        assert!(!preset.is_free_model("gpt-4o"));
        assert!(!preset.is_free_model("free"));
        assert!(!preset.is_free_model("orcarouter/free-tier"));
        assert!(!preset.is_free_model(""));
    }

    #[test]
    fn bazaarlink_free_model_predicate() {
        let preset = FreeTierPreset::BazaarLink;
        assert!(preset.is_free_model("auto:free"));
        assert!(!preset.is_free_model("gpt-4o"));
        assert!(!preset.is_free_model("auto"));
        assert!(!preset.is_free_model("auto:free-tier"));
        assert!(!preset.is_free_model(""));
    }

    #[test]
    fn cloudflare_and_kado_free_model_predicate() {
        for preset in [FreeTierPreset::CloudflareWorkersAi, FreeTierPreset::Kado] {
            assert!(preset.is_free_model("@cf/meta/llama-3.1-8b-instruct"));
            assert!(preset.is_free_model("gpt-4o"));
            assert!(preset.is_free_model("kado-auto"));
            assert!(!preset.is_free_model(""));
        }
    }

    #[test]
    fn caveat_matches_preset() {
        assert_eq!(
            FreeTierPreset::Kilo.caveat(),
            Some("Free models may train on prompts (NVIDIA trial terms)")
        );
        assert_eq!(FreeTierPreset::OrcaRouter.caveat(), None);
        assert_eq!(FreeTierPreset::CloudflareWorkersAi.caveat(), None);
        assert_eq!(
            FreeTierPreset::BazaarLink.caveat(),
            Some("Injects an advertising header into responses")
        );
        assert_eq!(
            FreeTierPreset::Kado.caveat(),
            Some("Injects a non-removable sponsor string server-side")
        );
    }

    #[test]
    fn docs_url_is_present_for_every_preset() {
        for preset in ALL_PRESETS {
            assert!(
                preset.docs_url().starts_with("https://"),
                "{} missing docs url",
                preset.wire_name()
            );
        }
        assert_eq!(FreeTierPreset::Kilo.docs_url(), "https://kilo.ai/docs");
        assert_eq!(
            FreeTierPreset::OrcaRouter.docs_url(),
            "https://docs.orcarouter.ai"
        );
        assert_eq!(
            FreeTierPreset::CloudflareWorkersAi.docs_url(),
            "https://developers.cloudflare.com/workers-ai/"
        );
        assert_eq!(FreeTierPreset::BazaarLink.docs_url(), "https://bazaarlink.ai");
        assert_eq!(FreeTierPreset::Kado.docs_url(), "https://kado.so");
    }
}
