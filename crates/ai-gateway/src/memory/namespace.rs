//! Safe namespace construction and validation for persistent memories.

use super::config::AnonymousMemoryAccess;
use super::context_detector::short_hash;
use super::{ContextType, ResolvedNamespace};

/// Maximum number of characters accepted in a virtual-key namespace segment.
pub const MAX_VK_ID_CHARS: usize = 128;

/// Maximum number of characters accepted in a namespace.
pub const MAX_NAMESPACE_CHARS: usize = 256;

/// Maximum number of characters of an explicit project identifier
/// (`X-Obey-Memory-Project`).
pub const MAX_PROJECT_ID_CHARS: usize = 128;

const MAX_CONTEXT_ID_CHARS: usize = 16;
const DEFAULT_SEGMENT: &str = "default";

/// Caller data that selects a memory namespace for one request.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryIdentity {
    /// Authenticated virtual-key id: the only trusted identity.
    pub virtual_key_id: Option<String>,
    /// Client-chosen project id. Untrusted: it only picks a project scope
    /// below the caller's own user scope and never selects the user scope.
    pub explicit_project: Option<String>,
}

impl ResolvedNamespace {
    /// Resolve isolated user and context scopes from caller and detection data.
    ///
    /// Legacy form: `None` maps to the shared `user::default` scope. Request
    /// paths use [`ResolvedNamespace::resolve_for`].
    pub fn resolve(vk_id: Option<&str>, context_type: &ContextType) -> Self {
        let sanitized_vk = vk_id
            .map(sanitize_vk_id)
            .unwrap_or_else(|| DEFAULT_SEGMENT.to_owned());
        Self::with_user_scope(format!("user::{sanitized_vk}"), context_type)
    }

    /// Resolve the namespace a request may read and write.
    ///
    /// A virtual key maps to `user::{sanitized id}`. Without one, `shared`
    /// access maps to the intentionally shared `user::default` and
    /// `disabled` access returns `None` (no memory). An explicit project
    /// replaces the detected context with a hashed project scope under the
    /// same user scope.
    pub fn resolve_for(
        identity: &MemoryIdentity,
        context_type: &ContextType,
        anonymous_access: AnonymousMemoryAccess,
    ) -> Option<Self> {
        let user_segment = match identity.virtual_key_id.as_deref() {
            // A key id with no safe characters (or the literal "default")
            // would land in the shared anonymous scope; refuse it instead.
            Some(vk_id) => {
                let segment = sanitize_vk_id(vk_id);
                if segment == DEFAULT_SEGMENT {
                    return None;
                }
                segment
            }
            None => match anonymous_access {
                AnonymousMemoryAccess::Shared => DEFAULT_SEGMENT.to_owned(),
                AnonymousMemoryAccess::Disabled => return None,
            },
        };
        let explicit = identity
            .explicit_project
            .as_deref()
            .map(explicit_project_context);
        Some(Self::with_user_scope(
            format!("user::{user_segment}"),
            explicit.as_ref().unwrap_or(context_type),
        ))
    }

    fn with_user_scope(user_scope: String, context_type: &ContextType) -> Self {
        let context_scope = match context_type {
            ContextType::Project(context_id) => {
                resolve_context_scope(&user_scope, "project", context_id)
            }
            ContextType::Agent(context_id) => resolve_context_scope(&user_scope, "agent", context_id),
            ContextType::User => None,
        };

        debug_assert!(validate_namespace(&user_scope));
        debug_assert!(context_scope.as_deref().map_or(true, validate_namespace));

        Self {
            user_scope,
            context_scope,
        }
    }
}

/// Project context of an explicit project identifier: the 16-hex hash of
/// `project-id:{id}`, so the raw value never appears in a namespace.
pub fn explicit_project_context(project_id: &str) -> ContextType {
    ContextType::Project(short_hash(&format!("project-id:{project_id}")))
}

/// Accepts 1–128 characters of `[A-Za-z0-9._-]`.
pub fn is_valid_project_id(value: &str) -> bool {
    (1..=MAX_PROJECT_ID_CHARS).contains(&value.len())
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

/// Restrict a virtual-key ID to one safe namespace segment.
pub fn sanitize_vk_id(vk_id: &str) -> String {
    sanitize_segment(vk_id, MAX_VK_ID_CHARS)
}

/// Validate a namespace accepted from storage or administrative boundaries.
///
/// A valid namespace is ASCII, at most 256 characters, and consists of one or
/// more nonempty `[A-Za-z0-9_-]+` segments separated only by `::`.
pub fn validate_namespace(namespace: &str) -> bool {
    if namespace.is_empty() || namespace.len() > MAX_NAMESPACE_CHARS {
        return false;
    }

    namespace.split("::").all(|segment| {
        !segment.is_empty()
            && segment
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    })
}

/// `None` when the composed scope is not a valid namespace: the caller then
/// keeps its own user scope with no context scope, never another scope.
fn resolve_context_scope(user_scope: &str, context_kind: &str, context_id: &str) -> Option<String> {
    let context_id = if validate_context_id(context_id) {
        context_id
    } else {
        DEFAULT_SEGMENT
    };
    let namespace = format!("{user_scope}::{context_kind}::{context_id}");
    validate_namespace(&namespace).then_some(namespace)
}

fn validate_context_id(context_id: &str) -> bool {
    !context_id.is_empty()
        && context_id.len() <= MAX_CONTEXT_ID_CHARS
        && context_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn sanitize_segment(value: &str, max_chars: usize) -> String {
    let sanitized: String = value
        .bytes()
        .filter(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        .take(max_chars)
        .map(char::from)
        .collect();

    if sanitized.is_empty() {
        DEFAULT_SEGMENT.to_owned()
    } else {
        sanitized
    }
}

#[cfg(test)]
mod property_tests {
    use super::*;
    use proptest::prelude::*;

    fn expected_context_id(context_id: &str) -> &str {
        if validate_context_id(context_id) {
            context_id
        } else {
            DEFAULT_SEGMENT
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn prop_sanitized_vk_id_is_safe_ascii_and_bounded(vk_id in any::<String>()) {
        let sanitized = sanitize_vk_id(&vk_id);

        prop_assert!(!sanitized.is_empty());
        prop_assert!(sanitized.len() <= MAX_VK_ID_CHARS);
        prop_assert!(sanitized.is_ascii());
    let safe_ascii = sanitized.bytes().all(|byte| {
    byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
    });
    prop_assert!(safe_ascii);

        if !vk_id.bytes().any(|byte| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-')
        }) {
        prop_assert_eq!(sanitized, DEFAULT_SEGMENT);
        }
        }

        #[test]
        fn prop_resolution_formats_every_context_variant(
        vk_id in proptest::option::of(any::<String>()),
        project_id in any::<String>(),
        agent_id in any::<String>(),
        ) {
        let sanitized_vk = vk_id
        .as_deref()
        .map(sanitize_vk_id)
        .unwrap_or_else(|| DEFAULT_SEGMENT.to_owned());
        let expected_user_scope = format!("user::{sanitized_vk}");

        let user = ResolvedNamespace::resolve(vk_id.as_deref(), &ContextType::User);
        prop_assert_eq!(&user.user_scope, &expected_user_scope);
        prop_assert_eq!(user.context_scope, None);

        let project = ResolvedNamespace::resolve(
        vk_id.as_deref(),
        &ContextType::Project(project_id.clone()),
        );
        prop_assert_eq!(&project.user_scope, &expected_user_scope);
    let expected_project_scope = format!(
    "{expected_user_scope}::project::{}",
    expected_context_id(&project_id)
    );
    prop_assert_eq!(
    project.context_scope.as_deref(),
    Some(expected_project_scope.as_str())
    );

        let agent = ResolvedNamespace::resolve(
        vk_id.as_deref(),
        &ContextType::Agent(agent_id.clone()),
        );
        prop_assert_eq!(&agent.user_scope, &expected_user_scope);
    let expected_agent_scope = format!(
    "{expected_user_scope}::agent::{}",
    expected_context_id(&agent_id)
    );
    prop_assert_eq!(
    agent.context_scope.as_deref(),
    Some(expected_agent_scope.as_str())
    );
        }

        #[test]
        fn prop_resolved_namespaces_are_valid_and_within_limit(
        vk_id in proptest::option::of(any::<String>()),
        context_id in any::<String>(),
        ) {
        let contexts = [
        ContextType::User,
        ContextType::Project(context_id.clone()),
        ContextType::Agent(context_id),
        ];

        for context_type in contexts {
        let resolved = ResolvedNamespace::resolve(vk_id.as_deref(), &context_type);
        prop_assert!(resolved.user_scope.len() <= MAX_NAMESPACE_CHARS);
        prop_assert!(validate_namespace(&resolved.user_scope));

        if let Some(context_scope) = resolved.context_scope {
        prop_assert!(context_scope.len() <= MAX_NAMESPACE_CHARS);
        prop_assert!(validate_namespace(&context_scope));
        }
        }
        }

        /// F12.7 / F4: neither detection nor the project header can leave
        /// the caller's user scope, and only a virtual key or `shared`
        /// anonymous access yields a namespace.
        #[test]
        fn prop_resolve_for_keeps_every_context_under_the_callers_user_scope(
            vk_id in proptest::option::of(any::<String>()),
            explicit_project in proptest::option::of(any::<String>()),
            context_id in any::<String>(),
            shared in any::<bool>(),
        ) {
            let access = if shared {
                AnonymousMemoryAccess::Shared
            } else {
                AnonymousMemoryAccess::Disabled
            };
            let identity = MemoryIdentity {
                virtual_key_id: vk_id.clone(),
                explicit_project: explicit_project.clone(),
            };
            let expected_user_scope = match vk_id.as_deref() {
                Some(vk_id) => {
                    let segment = sanitize_vk_id(vk_id);
                    (segment != DEFAULT_SEGMENT).then(|| format!("user::{segment}"))
                }
                None => shared.then(|| "user::default".to_owned()),
            };
            let contexts = [
                ContextType::User,
                ContextType::Project(context_id.clone()),
                ContextType::Agent(context_id),
            ];

            for context_type in contexts {
                let resolved = ResolvedNamespace::resolve_for(&identity, &context_type, access);
                let Some(expected_user_scope) = expected_user_scope.as_deref() else {
                    prop_assert_eq!(resolved, None);
                    continue;
                };
                let resolved = resolved.expect("trusted identity resolves");
                prop_assert_eq!(resolved.user_scope.as_str(), expected_user_scope);
                prop_assert!(validate_namespace(&resolved.user_scope));
                if let Some(context_scope) = resolved.context_scope.as_deref() {
                    let user_prefix = format!("{expected_user_scope}::");
                    prop_assert!(context_scope.starts_with(&user_prefix));
                    prop_assert!(validate_namespace(context_scope));
                }
                if let Some(project) = explicit_project.as_deref() {
                    let ContextType::Project(hash) = explicit_project_context(project) else {
                        unreachable!("explicit projects are project contexts");
                    };
                    prop_assert_eq!(hash.len(), 16);
                    prop_assert!(hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
                    let expected_scope = format!("{expected_user_scope}::project::{hash}");
                    prop_assert_eq!(
                        resolved.context_scope.as_deref(),
                        Some(expected_scope.as_str())
                    );
                }
            }
        }
        }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_separator_injection_and_unsafe_characters() {
        assert_eq!(sanitize_vk_id("vk::admin/../*?\n-name"), "vkadmin-name");
        assert_eq!(sanitize_vk_id("::::"), "default");
    }

    #[test]
    fn unicode_is_removed_without_transliteration() {
        assert_eq!(sanitize_vk_id("café_東京-user"), "caf_-user");
        assert_eq!(sanitize_vk_id("東京"), "default");
    }

    #[test]
    fn vk_id_is_capped_at_128_safe_characters() {
        let sanitized = sanitize_vk_id(&format!("{}ignored", "a".repeat(128)));
        assert_eq!(sanitized.len(), 128);
        assert_eq!(sanitized, "a".repeat(128));
    }

    #[test]
    fn resolves_exact_user_project_and_agent_formats() {
        let user = ResolvedNamespace::resolve(Some("vk_123-test"), &ContextType::User);
        assert_eq!(user.user_scope, "user::vk_123-test");
        assert_eq!(user.context_scope, None);

        let project = ResolvedNamespace::resolve(
            Some("vk_123-test"),
            &ContextType::Project("0123456789abcdef".to_owned()),
        );
        assert_eq!(project.user_scope, "user::vk_123-test");
        assert_eq!(
            project.context_scope.as_deref(),
            Some("user::vk_123-test::project::0123456789abcdef")
        );

        let agent = ResolvedNamespace::resolve(
            Some("vk_123-test"),
            &ContextType::Agent("fedcba9876543210".to_owned()),
        );
        assert_eq!(agent.user_scope, "user::vk_123-test");
        assert_eq!(
            agent.context_scope.as_deref(),
            Some("user::vk_123-test::agent::fedcba9876543210")
        );
    }

    #[test]
    fn absent_or_empty_vk_id_uses_default_scope() {
        for vk_id in [None, Some(""), Some("::/東京/*")] {
            let resolved = ResolvedNamespace::resolve(
                vk_id,
                &ContextType::Project("0123456789abcdef".to_owned()),
            );
            assert_eq!(resolved.user_scope, "user::default");
            assert_eq!(
                resolved.context_scope.as_deref(),
                Some("user::default::project::0123456789abcdef")
            );
        }
    }

    #[test]
    fn context_identifiers_are_sanitized_capped_and_defaulted() {
        let malicious = ResolvedNamespace::resolve(
            Some("caller"),
            &ContextType::Project("ab::cd/../*EFghijklmnopqrstuvwxyz".to_owned()),
        );
        assert_eq!(
            malicious.context_scope.as_deref(),
            Some("user::caller::project::default")
        );

        let empty =
            ResolvedNamespace::resolve(Some("caller"), &ContextType::Agent("::/*東京".to_owned()));
        assert_eq!(
            empty.context_scope.as_deref(),
            Some("user::caller::agent::default")
        );
    }

    #[test]
    fn resolved_namespaces_stay_within_the_storage_limit() {
        let resolved = ResolvedNamespace::resolve(
            Some(&"v".repeat(1_000)),
            &ContextType::Project("h".repeat(1_000)),
        );

        assert_eq!(resolved.user_scope.len(), 134);
        assert_eq!(resolved.context_scope.as_ref().unwrap().len(), 152);
        assert!(resolved.user_scope.len() <= MAX_NAMESPACE_CHARS);
        assert!(resolved.context_scope.as_ref().unwrap().len() <= MAX_NAMESPACE_CHARS);
    }

    #[test]
    fn validates_strict_safe_namespace_grammar() {
        for namespace in [
            "user",
            "user::default",
            "user::vk_123-test::project::0123456789abcdef",
        ] {
            assert!(
                validate_namespace(namespace),
                "{namespace:?} should be valid"
            );
        }

        for namespace in [
            "",
            "::user",
            "user::",
            "user::::project",
            "user::..::project",
            "user::default/../admin",
            "user::*",
            "user::?",
            "user::default\n",
            "user::défaut",
            "user:default",
            "user:::default",
        ] {
            assert!(
                !validate_namespace(namespace),
                "{namespace:?} should be invalid"
            );
        }
    }

    #[test]
    fn validator_enforces_256_character_boundary() {
        assert!(validate_namespace(&"a".repeat(256)));
        assert!(!validate_namespace(&"a".repeat(257)));
    }

    fn identity(vk_id: Option<&str>, project: Option<&str>) -> MemoryIdentity {
        MemoryIdentity {
            virtual_key_id: vk_id.map(str::to_owned),
            explicit_project: project.map(str::to_owned),
        }
    }

    #[test]
    fn resolve_for_isolates_virtual_keys_and_gates_anonymous_callers() {
        let detected = ContextType::Project("0123456789abcdef".to_owned());
        for access in [AnonymousMemoryAccess::Disabled, AnonymousMemoryAccess::Shared] {
            let resolved =
                ResolvedNamespace::resolve_for(&identity(Some("vk-a"), None), &detected, access)
                    .unwrap();
            assert_eq!(resolved.user_scope, "user::vk-a");
            assert_eq!(
                resolved.context_scope.as_deref(),
                Some("user::vk-a::project::0123456789abcdef")
            );
        }

        assert_eq!(
            ResolvedNamespace::resolve_for(
                &identity(None, None),
                &detected,
                AnonymousMemoryAccess::Disabled
            ),
            None
        );
        assert_eq!(
            ResolvedNamespace::resolve_for(
                &identity(None, Some("gateway")),
                &ContextType::User,
                AnonymousMemoryAccess::Disabled
            ),
            None,
            "a project header is not an identity"
        );
        let shared = ResolvedNamespace::resolve_for(
            &identity(None, None),
            &detected,
            AnonymousMemoryAccess::Shared,
        )
        .unwrap();
        assert_eq!(shared, ResolvedNamespace::resolve(None, &detected));
        assert_eq!(shared.user_scope, "user::default");
    }

    #[test]
    fn key_ids_that_sanitize_to_the_shared_segment_get_no_namespace() {
        for vk_id in ["", "::/*", "default"] {
            assert_eq!(
                ResolvedNamespace::resolve_for(
                    &identity(Some(vk_id), None),
                    &ContextType::User,
                    AnonymousMemoryAccess::Shared
                ),
                None,
                "{vk_id:?}"
            );
        }
    }

    #[test]
    fn explicit_project_overrides_detection_under_the_callers_scope() {
        let ContextType::Project(alpha) = explicit_project_context("alpha") else {
            panic!("explicit project context");
        };
        assert_eq!(alpha, short_hash("project-id:alpha"));
        assert_ne!(
            explicit_project_context("alpha"),
            explicit_project_context("beta")
        );

        for detected in [
            ContextType::User,
            ContextType::Agent("fedcba9876543210".to_owned()),
            ContextType::Project("0123456789abcdef".to_owned()),
        ] {
            let resolved = ResolvedNamespace::resolve_for(
                &identity(Some("vk-a"), Some("alpha")),
                &detected,
                AnonymousMemoryAccess::Disabled,
            )
            .unwrap();
            assert_eq!(resolved.user_scope, "user::vk-a");
            assert_eq!(
                resolved.context_scope,
                Some(format!("user::vk-a::project::{alpha}"))
            );
        }

        let other_key = ResolvedNamespace::resolve_for(
            &identity(Some("vk-b"), Some("alpha")),
            &ContextType::User,
            AnonymousMemoryAccess::Disabled,
        )
        .unwrap();
        assert_eq!(
            other_key.context_scope,
            Some(format!("user::vk-b::project::{alpha}")),
            "the same project name stays inside each key's own scope"
        );
    }

    #[test]
    fn project_id_validation_accepts_only_bounded_safe_characters() {
        for valid in ["a", "my-app", "repo.v2_final", &"x".repeat(MAX_PROJECT_ID_CHARS)] {
            assert!(is_valid_project_id(valid), "{valid:?}");
        }
        for invalid in [
            "",
            "user::vk",
            "../other",
            "my app",
            "café",
            "a/b",
            &"x".repeat(MAX_PROJECT_ID_CHARS + 1),
        ] {
            assert!(!is_valid_project_id(invalid), "{invalid:?}");
        }
    }

    #[test]
    fn invalid_composed_context_scope_keeps_only_the_callers_user_scope() {
        // A valid 250-character user scope whose composed scope exceeds 256.
        let long_user_scope = format!("user::{}", "v".repeat(244));
        assert!(validate_namespace(&long_user_scope));
        assert_eq!(
            resolve_context_scope(&long_user_scope, "project", "0123456789abcdef"),
            None
        );

        let resolved = ResolvedNamespace::with_user_scope(
            long_user_scope.clone(),
            &ContextType::Agent("0123456789abcdef".to_owned()),
        );
        assert_eq!(resolved.user_scope, long_user_scope);
        assert_eq!(resolved.context_scope, None);
    }
}
