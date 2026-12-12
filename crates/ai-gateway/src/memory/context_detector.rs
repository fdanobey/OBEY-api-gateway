//! Automatic project and agent context detection for persistent memory.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use regex::Regex;
use sha2::{Digest, Sha256};

use crate::models::openai::{Message, OpenAIRequest};

use super::ContextType;

const MIN_SYSTEM_PROMPT_CHARS: usize = 200;
const MAX_FINGERPRINT_CHARS: usize = 500;
pub const MAX_CONTEXT_LABEL_CHARS: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetectedContext {
    pub context: ContextType,
    pub display_name: Option<String>,
}

static WINDOWS_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)(?:^|[^A-Za-z0-9_])([A-Z]:\\[^\x00-\x1f<>|?*"]+)"#)
        .expect("Windows path regex must compile")
});

/// Matches drive-letter starts (`C:\`) so greedy Windows matches that span
/// several drive-letter paths listed in one message (e.g. `...main.rs and
/// C:\work\...`) can be sliced into individual paths. Implemented with
/// position collection instead of a lookahead split because the `regex`
/// crate does not support lookaround.
static WINDOWS_DRIVE_START_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)[A-Za-z]:\\").expect("Windows drive start regex must compile")
});

static UNIX_PATH_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:^|[^A-Za-z0-9_])(/[^\s/\x00-\x1f<>|?*"]+/[^\s\x00-\x1f<>|?*"]+)"#)
        .expect("Unix path regex must compile")
});

/// `scheme://…` URLs, removed before path extraction so `https://host/a/b`
/// is never read as the path `/host/a/b`.
static URL_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)\b[a-z][a-z0-9+.\-]*://\S*").expect("URL regex must compile")
});

/// Bounds the per-request detection work (the root vote is quadratic in the
/// number of paths); later paths and deeper paths are not considered.
const MAX_PROJECT_PATHS: usize = 256;
const MAX_PATH_COMPONENTS: usize = 64;

/// Top-level Unix directories that hold the OS, not projects.
const UNIX_SYSTEM_ROOTS: [&str; 15] = [
    "usr", "lib", "lib64", "bin", "sbin", "etc", "opt", "proc", "sys", "dev", "var", "tmp",
    "private", "System", "Library",
];

/// Directory names of installed dependencies and toolchains, anywhere in a path.
const DEPENDENCY_DIRS: [&str; 6] = [
    "node_modules",
    ".cargo",
    ".rustup",
    "site-packages",
    "dist-packages",
    "vendor",
];

/// Second component of Windows OS paths (`C:\Windows`, `C:\Program Files`, …).
const WINDOWS_SYSTEM_DIRS: [&str; 4] =
    ["windows", "program files", "program files (x86)", "programdata"];

/// Directory names that start the inside of a project; the components
/// before the first one form the project root.
const PROJECT_MARKERS: [&str; 12] = [
    "src", "crates", "packages", "apps", "lib", "tests", "test", "docs", "scripts", "cmd",
    "internal", "pkg",
];

/// Detects project, agent, or user context from OpenAI chat messages.
#[derive(Debug, Clone)]
pub struct ContextDetector {
    default_prompts: Vec<String>,
}

impl ContextDetector {
    /// Creates a detector and normalizes configured default prompts once.
    pub fn new(default_prompts: Vec<String>) -> Self {
        Self {
            default_prompts: default_prompts
                .into_iter()
                .map(|prompt| normalize_whitespace(&prompt))
                .collect(),
        }
    }

    /// Detects context from an OpenAI request.
    pub fn detect(&self, request: &OpenAIRequest) -> ContextType {
        self.detect_with_label(request).context
    }

    pub fn detect_with_label(&self, request: &OpenAIRequest) -> DetectedContext {
        self.detect_messages_with_label(&request.messages)
    }

    /// Detects context from a message slice.
    pub fn detect_messages(&self, messages: &[Message]) -> ContextType {
        self.detect_messages_with_label(messages).context
    }

    pub fn detect_messages_with_label(&self, messages: &[Message]) -> DetectedContext {
        // Only the caller's own text names its project: assistant and tool
        // output (logs, stack traces, model guesses) is ignored.
        let message_texts: Vec<String> = messages
            .iter()
            .filter(|message| {
                message.role.eq_ignore_ascii_case("user")
                    || message.role.eq_ignore_ascii_case("system")
            })
            .map(Message::content_as_text)
            .collect();

        if let Some((project_hash, display_name)) = detect_project(&message_texts) {
            return DetectedContext {
                context: ContextType::Project(project_hash),
                display_name,
            };
        }

        DetectedContext {
            context: self.detect_agent(messages).unwrap_or(ContextType::User),
            display_name: None,
        }
    }

    fn detect_agent(&self, messages: &[Message]) -> Option<ContextType> {
        let system_prompt = messages
            .iter()
            .filter(|message| message.role.eq_ignore_ascii_case("system"))
            .map(Message::content_as_text)
            .collect::<Vec<_>>()
            .join("\n");
        let normalized = normalize_whitespace(&system_prompt);

        if normalized.chars().count() <= MIN_SYSTEM_PROMPT_CHARS
            || self
                .default_prompts
                .iter()
                .any(|prompt| prompt == &normalized)
        {
            return None;
        }

        let fingerprint_input: String = normalized.chars().take(MAX_FINGERPRINT_CHARS).collect();
        Some(ContextType::Agent(short_hash(&fingerprint_input)))
    }
}

impl Default for ContextDetector {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

fn detect_project(message_texts: &[String]) -> Option<(String, Option<String>)> {
    let mut windows_paths = Vec::new();
    let mut unix_paths = Vec::new();

    for text in message_texts {
        let text = URL_RE.replace_all(text, " ");
        let windows_room = MAX_PROJECT_PATHS.saturating_sub(windows_paths.len());
        windows_paths.extend(
            extract_paths(&text, &WINDOWS_PATH_RE, PathStyle::Windows)
                .into_iter()
                .take(windows_room),
        );
        let unix_room = MAX_PROJECT_PATHS.saturating_sub(unix_paths.len());
        unix_paths.extend(
            extract_paths(&text, &UNIX_PATH_RE, PathStyle::Unix)
                .into_iter()
                .take(unix_room),
        );
    }

    dominant_project_root(&windows_paths, PathStyle::Windows)
        .or_else(|| dominant_project_root(&unix_paths, PathStyle::Unix))
        .map(|(prefix, display_name)| (short_hash(&prefix), display_name))
}

pub fn sanitize_label(value: &str) -> Option<String> {
    let sanitized: String = value
        .chars()
        .filter(|character| {
            character.is_ascii_alphanumeric() || matches!(character, ' ' | '_' | '-')
        })
        .take(MAX_CONTEXT_LABEL_CHARS)
        .collect();
    let sanitized = sanitized.trim().to_owned();
    (!sanitized.is_empty()).then_some(sanitized)
}

#[derive(Clone, Copy)]
enum PathStyle {
    Windows,
    Unix,
}

/// Slices a greedy Windows match into individual paths at embedded
/// drive-letter starts. Everything between the separator run and the next
/// drive letter (natural-language words like "and compare with") is
/// stripped; interior spaces stay part of directory names like
/// `Safe Project!`.
fn split_windows_match(matched: &str) -> Vec<&str> {
    let mut starts: Vec<usize> = WINDOWS_DRIVE_START_RE
        .find_iter(matched)
        .map(|found| found.start())
        .collect();
    starts.dedup();
    if starts.is_empty() {
        return vec![matched];
    }

    starts
        .iter()
        .enumerate()
        .map(|(index, &start)| {
            let end = starts.get(index + 1).copied().unwrap_or(matched.len());
            matched[start..end].trim_end()
        })
        .filter(|candidate| !candidate.is_empty())
        .collect()
}

fn extract_paths(text: &str, regex: &Regex, style: PathStyle) -> Vec<Vec<String>> {
    regex
        .captures_iter(text)
        .filter_map(|captures| captures.get(1))
        .flat_map(|matched| {
            let matched = matched.as_str();
            if matches!(style, PathStyle::Windows) {
                split_windows_match(matched)
            } else {
                vec![matched]
            }
        })
        .filter_map(|matched| path_directory_components(matched, style))
        .collect()
}

fn path_directory_components(path: &str, style: PathStyle) -> Option<Vec<String>> {
    let trimmed = path.trim_end_matches(|character: char| {
        matches!(character, '.' | ',' | ';' | ':' | '!' | ')' | ']' | '}')
    });
    let separator = match style {
        PathStyle::Windows => '\\',
        PathStyle::Unix => '/',
    };
    let mut components: Vec<String> = trimmed
        .split(separator)
        .filter(|component| !component.is_empty())
        .map(str::to_owned)
        .collect();

    if let Some(last) = components.last_mut() {
        *last = last
            .split_whitespace()
            .next()
            .unwrap_or_default()
            .to_owned();
    }
    components.retain(|component| !component.is_empty());

    match style {
        PathStyle::Windows => {
            let drive = components.first_mut()?;
            if drive.len() != 2 || !drive.ends_with(':') {
                return None;
            }
            drive.make_ascii_uppercase();
        }
        PathStyle::Unix => {}
    }

    if components.len() < 2
        || components.len() > MAX_PATH_COMPONENTS
        || is_system_or_dependency_path(&components, style)
    {
        return None;
    }

    components.pop();
    Some(components)
}

/// OS directories and installed dependencies never identify a project.
fn is_system_or_dependency_path(components: &[String], style: PathStyle) -> bool {
    let is_dependency = |component: &String| {
        DEPENDENCY_DIRS
            .iter()
            .any(|name| components_equal(component, name, style))
    };
    if components.iter().any(is_dependency) {
        return true;
    }
    match style {
        PathStyle::Unix => components
            .first()
            .is_some_and(|root| UNIX_SYSTEM_ROOTS.contains(&root.as_str())),
        PathStyle::Windows => {
            components.get(1).is_some_and(|directory| {
                WINDOWS_SYSTEM_DIRS
                    .iter()
                    .any(|name| directory.eq_ignore_ascii_case(name))
            }) || components
                .iter()
                .any(|component| component.eq_ignore_ascii_case("appdata"))
        }
    }
}

/// Picks the project root most paths agree on and returns its hash input
/// (`/a/b/` for Unix, lowercase `c:/a/b/` for Windows, the historical
/// format) plus a sanitized label from the original-cased last component.
///
/// A path's root is the part before its first [`PROJECT_MARKERS`]
/// directory; without a marker the root is uncertain, so the path supports
/// its own directory and every candidate root above it. The root with the
/// most support (at least two paths) wins; ties go to the
/// lexicographically smallest root, so one incidental path cannot move a
/// conversation's project.
fn dominant_project_root(
    directories: &[Vec<String>],
    style: PathStyle,
) -> Option<(String, Option<String>)> {
    let minimum_components = match style {
        PathStyle::Windows => 2,
        PathStyle::Unix => 1,
    };
    // (root key, directory key, has marker) per path.
    let mut votes = Vec::with_capacity(directories.len());
    let mut candidates: BTreeMap<String, &[String]> = BTreeMap::new();
    for directory in directories {
        let marker = directory.iter().position(|component| {
            PROJECT_MARKERS
                .iter()
                .any(|marker| components_equal(component, marker, style))
        });
        let root = &directory[..marker.unwrap_or(directory.len())];
        if root.len() < minimum_components {
            continue;
        }
        let root_key = prefix_key(root, style);
        candidates.entry(root_key.clone()).or_insert(root);
        votes.push((root_key, prefix_key(directory, style), marker.is_some()));
    }

    let mut best: Option<(usize, &str, &[String])> = None;
    for (candidate, root) in &candidates {
        let support = votes
            .iter()
            .filter(|(root_key, directory_key, has_marker)| {
                root_key == candidate || (!has_marker && directory_key.starts_with(candidate))
            })
            .count();
        // Candidates iterate in key order, so only a strictly larger support
        // replaces the current best (ties keep the smallest key).
        if support >= 2 && best.map_or(true, |(best_support, _, _)| support > best_support) {
            best = Some((support, candidate.as_str(), *root));
        }
    }
    let (_, key, root) = best?;
    Some((key.to_owned(), sanitize_label(root.last()?)))
}

/// Hash input of a root; keys end in `/`, so `starts_with` respects
/// component boundaries.
fn prefix_key(components: &[String], style: PathStyle) -> String {
    match style {
        PathStyle::Windows => {
            let normalized = components
                .iter()
                .map(|component| component.to_lowercase())
                .collect::<Vec<_>>()
                .join("/");
            format!("{normalized}/")
        }
        PathStyle::Unix => format!("/{}/", components.join("/")),
    }
}

fn components_equal(left: &str, right: &str, style: PathStyle) -> bool {
    match style {
        PathStyle::Windows => left.eq_ignore_ascii_case(right),
        PathStyle::Unix => left == right,
    }
}

fn normalize_whitespace(value: &str) -> String {
    value.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// First 8 bytes of SHA-256 as 16 lowercase hex characters.
pub(crate) fn short_hash(value: &str) -> String {
    let digest = Sha256::digest(value.as_bytes());
    let mut hash = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write;
        write!(&mut hash, "{byte:02x}").expect("writing to a String cannot fail");
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map, Value};

    fn message(role: &str, content: impl Into<Value>) -> Message {
        Message {
            role: role.to_owned(),
            content: content.into(),
            extra: Map::new(),
        }
    }

    fn request(messages: Vec<Message>) -> OpenAIRequest {
        OpenAIRequest {
            model: "test-model".to_owned(),
            messages,
            stream: false,
            temperature: None,
            max_tokens: None,
            extra: Map::new(),
        }
    }

    fn project_hash(context: ContextType) -> String {
        match context {
            ContextType::Project(hash) => hash,
            other => panic!("expected project context, got {other:?}"),
        }
    }

    #[test]
    fn labels_use_only_bounded_project_basename() {
        let detector = ContextDetector::default();
        let detected = detector.detect_messages_with_label(&[
            message("user", r"C:\\Users\\secret\\Safe Project!\\src\\main.rs"),
            message("user", r"C:\\Users\\secret\\Safe Project!\\tests\\api.rs"),
        ]);
        assert!(matches!(detected.context, ContextType::Project(_)));
        assert_eq!(detected.display_name.as_deref(), Some("Safe Project"));
        assert!(!detected.display_name.unwrap().contains("secret"));
        assert!(sanitize_label(&"x".repeat(100)).unwrap().len() <= MAX_CONTEXT_LABEL_CHARS);
    }

    #[test]
    fn detects_windows_project_and_normalizes_case() {
        let detector = ContextDetector::default();
        let upper = request(vec![message(
            "user",
            r"Open C:\Work\Gateway\src\main.rs and C:\Work\Gateway\tests\api.rs",
        )]);
        let lower = request(vec![message(
            "user",
            r"Open c:\work\gateway\src\lib.rs and c:\work\gateway\benches\api.rs",
        )]);

        assert_eq!(detector.detect(&upper), detector.detect(&lower));
        assert_eq!(
            project_hash(detector.detect(&upper)),
            short_hash("c:/work/gateway/")
        );
    }

    #[test]
    fn detects_unix_project_across_user_and_system_messages_and_array_parts() {
        let detector = ContextDetector::default();
        let messages = vec![
            message("system", "Inspect /srv/gateway/src/main.rs"),
            message(
                "user",
                json!([
                    {"type": "image_url", "image_url": {"url": "unused"}},
                    {"type": "text", "text": "and /srv/gateway/tests/api.rs"}
                ]),
            ),
        ];

        assert_eq!(
            detector.detect_messages(&messages),
            ContextType::Project(short_hash("/srv/gateway/"))
        );
    }

    #[test]
    fn rejects_root_only_common_prefixes() {
        let detector = ContextDetector::default();
        let unix = vec![message("user", "/alpha/a.rs and /beta/b.rs")];
        let windows = vec![message("user", r"C:\alpha\a.rs and D:\beta\b.rs")];

        assert_eq!(detector.detect_messages(&unix), ContextType::User);
        assert_eq!(detector.detect_messages(&windows), ContextType::User);
    }

    #[test]
    fn keeps_mixed_path_formats_separate() {
        let detector = ContextDetector::default();
        let messages = vec![message(
            "user",
            r"C:\repo\src\a.rs, /unrelated/one/a.rs, and C:\repo\tests\b.rs",
        )];

        assert_eq!(
            detector.detect_messages(&messages),
            ContextType::Project(short_hash("c:/repo/"))
        );
    }

    #[test]
    fn relative_markers_never_count_toward_threshold() {
        let detector = ContextDetector::default();
        let relative_only = vec![message(
            "user",
            "src/main.rs crates/core/lib.rs packages/ui/app.ts",
        )];
        let one_absolute = vec![message("user", "/srv/repo/src/main.rs and src/lib.rs")];

        assert_eq!(detector.detect_messages(&relative_only), ContextType::User);
        assert_eq!(detector.detect_messages(&one_absolute), ContextType::User);
    }

    #[test]
    fn project_detection_has_priority_over_long_system_prompt() {
        let detector = ContextDetector::default();
        let messages = vec![
            message("system", "agent ".repeat(60)),
            message("user", "/srv/project/src/a.rs /srv/project/tests/b.rs"),
        ];

        assert!(matches!(
            detector.detect_messages(&messages),
            ContextType::Project(_)
        ));
    }

    /// Hash inputs keep the pre-remediation format, so namespaces of
    /// conversations whose paths agree are unchanged.
    #[test]
    fn existing_two_path_fixtures_keep_their_project_hash() {
        let detector = ContextDetector::default();
        let unix = vec![message(
            "user",
            "Inspect /srv/gateway/src/main.rs and /srv/gateway/tests/api.rs",
        )];
        let windows = vec![message(
            "user",
            r"Open C:\Work\Gateway\src\main.rs and C:\Work\Gateway\tests\api.rs",
        )];
        let mixed = vec![message(
            "user",
            r"C:\repo\src\a.rs, /unrelated/one/a.rs, and C:\repo\tests\b.rs",
        )];

        assert_eq!(
            detector.detect_messages(&unix),
            ContextType::Project("8c491a291c881605".to_owned())
        );
        assert_eq!(
            detector.detect_messages(&windows),
            ContextType::Project("b3d92d807b71fc96".to_owned())
        );
        assert_eq!(
            detector.detect_messages(&mixed),
            ContextType::Project("130c451dba94b8fb".to_owned())
        );
    }

    #[test]
    fn urls_never_produce_a_project() {
        let detector = ContextDetector::default();
        let url_only = vec![message(
            "user",
            "See https://example.com/docs/guide/intro.html and \
             http://example.com/docs/guide/setup.html or file:///srv/app/src/a.rs",
        )];
        assert_eq!(detector.detect_messages(&url_only), ContextType::User);

        let with_paths = vec![message(
            "user",
            "Per https://example.org/srv/other/src/x.rs fix /srv/gateway/src/main.rs \
             and /srv/gateway/tests/api.rs",
        )];
        assert_eq!(
            detector.detect_messages(&with_paths),
            ContextType::Project(short_hash("/srv/gateway/"))
        );
    }

    #[test]
    fn stray_system_and_dependency_paths_keep_the_project() {
        let detector = ContextDetector::default();
        let expected = ContextType::Project(short_hash("/home/dev/gateway/"));
        for stray in [
            "/usr/lib/x86_64-linux-gnu/libssl.so.3",
            "/etc/ssl/certs/ca.pem",
            "/opt/homebrew/bin/cargo",
            "/home/dev/.cargo/registry/src/index/serde-1.0/src/lib.rs",
            "/home/dev/gateway/node_modules/left-pad/index.js",
            "/home/dev/venv/lib/python3.12/site-packages/requests/api.py",
            "/System/Library/Frameworks/Security.framework/Security",
        ] {
            let messages = vec![
                message("user", "Build /home/dev/gateway/src/main.rs"),
                message("user", format!("It fails in {stray}")),
                message("user", "and /home/dev/gateway/tests/api.rs"),
            ];
            assert_eq!(detector.detect_messages(&messages), expected, "{stray}");
        }

        let only_system = vec![message(
            "user",
            "/usr/lib/libc.so.6 /usr/lib/libm.so.6 /var/log/syslog /var/log/auth.log",
        )];
        assert_eq!(detector.detect_messages(&only_system), ContextType::User);
    }

    #[test]
    fn windows_system_and_profile_paths_are_ignored() {
        let detector = ContextDetector::default();
        let system_only = vec![
            message(
                "user",
                r"C:\Windows\System32\drivers\etc\hosts and C:\Windows\System32\kernel32.dll",
            ),
            message(
                "user",
                r"C:\Program Files\Git\bin\git.exe and C:\Program Files\Git\cmd\git.exe",
            ),
            message(
                "user",
                r"C:\ProgramData\chocolatey\lib\a.nupkg and C:\ProgramData\chocolatey\bin\b.exe",
            ),
            message(
                "user",
                r"C:\Users\dev\AppData\Local\Temp\a.log and C:\Users\dev\AppData\Roaming\b.json",
            ),
        ];
        assert_eq!(detector.detect_messages(&system_only), ContextType::User);

        let project = vec![
            message("user", r"C:\Work\Gateway\src\main.rs fails"),
            message("user", r"see C:\Windows\System32\kernel32.dll"),
            message("user", r"and C:\Work\Gateway\tests\api.rs"),
        ];
        assert_eq!(
            detector.detect_messages(&project),
            ContextType::Project(short_hash("c:/work/gateway/"))
        );
    }

    #[test]
    fn assistant_and_tool_paths_are_ignored() {
        let detector = ContextDetector::default();
        let assistant_only = vec![
            message("user", "Why does the build fail?"),
            message(
                "assistant",
                "Check /srv/other/src/main.rs and /srv/other/tests/api.rs",
            ),
            message("tool", "/srv/tool/src/a.rs /srv/tool/src/b.rs"),
        ];
        assert_eq!(detector.detect_messages(&assistant_only), ContextType::User);

        let mixed = vec![
            message("user", "/srv/gateway/src/main.rs"),
            message("assistant", "/srv/other/src/a.rs /srv/other/src/b.rs /srv/other/c.rs"),
            message("user", "/srv/gateway/tests/api.rs"),
        ];
        assert_eq!(
            detector.detect_messages(&mixed),
            ContextType::Project(short_hash("/srv/gateway/"))
        );
    }

    #[test]
    fn marker_directories_select_the_project_root() {
        let detector = ContextDetector::default();
        let monorepo = vec![message(
            "user",
            "/work/mono/packages/web/src/app.ts /work/mono/apps/api/main.go \
             /work/mono/crates/core/lib.rs /work/mono/docs/guide.md",
        )];
        let detected = detector.detect_messages_with_label(&monorepo);
        assert_eq!(
            detected.context,
            ContextType::Project(short_hash("/work/mono/"))
        );
        assert_eq!(detected.display_name.as_deref(), Some("mono"));

        // Without markers the deepest shared directory of agreeing paths wins.
        let plain = vec![message(
            "user",
            "/srv/site/index.html /srv/site/assets/app.css /srv/site/assets/img/logo.png",
        )];
        assert_eq!(
            detector.detect_messages(&plain),
            ContextType::Project(short_hash("/srv/site/"))
        );
    }

    #[test]
    fn ten_turn_history_with_one_incidental_path_keeps_the_project_hash() {
        let detector = ContextDetector::default();
        let mut messages = Vec::new();
        for turn in 0..10 {
            messages.push(message(
                "user",
                format!("Turn {turn}: update /home/dev/gateway/src/module_{turn}.rs"),
            ));
            messages.push(message("assistant", format!("Updated module {turn}.")));
        }
        let before = detector.detect_messages(&messages);
        assert_eq!(
            before,
            ContextType::Project(short_hash("/home/dev/gateway/"))
        );

        for incidental in [
            "/home/dev/notes/todo.md",
            "/home/dev/todo.md",
            "/srv/backup/archive/old.rs",
            "/home/dev/other-project/src/main.rs",
        ] {
            let mut history = messages.clone();
            history.push(message("user", format!("Also saw {incidental} in the log")));
            assert_eq!(detector.detect_messages(&history), before, "{incidental}");
        }
    }

    #[test]
    fn a_legitimate_project_change_is_detected() {
        let detector = ContextDetector::default();
        let first = vec![message(
            "user",
            "/home/dev/gateway/src/a.rs /home/dev/gateway/tests/b.rs",
        )];
        let second = vec![message(
            "user",
            "/home/dev/dashboard/src/a.ts /home/dev/dashboard/tests/b.ts",
        )];
        assert_eq!(
            detector.detect_messages(&first),
            ContextType::Project(short_hash("/home/dev/gateway/"))
        );
        assert_eq!(
            detector.detect_messages(&second),
            ContextType::Project(short_hash("/home/dev/dashboard/"))
        );
    }

    #[test]
    fn tied_roots_resolve_to_the_lexicographically_smallest() {
        let detector = ContextDetector::default();
        let messages = vec![message(
            "user",
            "/srv/zeta/src/a.rs /srv/zeta/src/b.rs /srv/alpha/src/a.rs /srv/alpha/src/b.rs",
        )];
        assert_eq!(
            detector.detect_messages(&messages),
            ContextType::Project(short_hash("/srv/alpha/"))
        );
    }

    #[test]
    fn path_volume_is_bounded() {
        let detector = ContextDetector::default();
        let text = (0..20_000)
            .map(|index| format!("/srv/data{index}/file.txt"))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            detector.detect_messages(&[message("user", text)]),
            ContextType::User
        );
    }

    #[test]
    fn normalizes_and_combines_system_prompts_for_default_matching() {
        let first = "A".repeat(120);
        let second = "B".repeat(120);
        let configured = format!("  {first}\t\n {second}  ");
        let detector = ContextDetector::new(vec![configured]);
        let messages = vec![message("system", first), message("system", second)];

        assert_eq!(detector.detect_messages(&messages), ContextType::User);
    }

    #[test]
    fn hashes_first_500_unicode_characters_safely() {
        let shared = "🦀".repeat(500);
        let detector = ContextDetector::default();
        let first = vec![message("system", format!("{shared}alpha"))];
        let second = vec![message("system", format!("{shared}beta"))];
        let expected = ContextType::Agent(short_hash(&shared));

        assert_eq!(detector.detect_messages(&first), expected);
        assert_eq!(detector.detect_messages(&second), expected);
    }

    #[test]
    fn hashes_are_deterministic_lowercase_hex() {
        let detector = ContextDetector::default();
        let messages = vec![message("user", "/home/me/repo/a.rs /home/me/repo/b.rs")];
        let first = project_hash(detector.detect_messages(&messages));
        let second = project_hash(detector.detect_messages(&messages));

        assert_eq!(first, second);
        assert_eq!(first.len(), 16);
        assert!(first
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)));
    }

    #[test]
    fn odd_content_values_do_not_panic() {
        let detector = ContextDetector::default();
        let messages = vec![
            message("system", Value::Null),
            message("user", json!({"x": 1})),
        ];

        assert_eq!(detector.detect_messages(&messages), ContextType::User);
    }

    mod property_tests {
        use super::*;
        use proptest::prelude::*;

        #[derive(Debug)]
        enum ProjectPathPair {
            Windows {
                drive: char,
                workspace: String,
                project: String,
                first_file: String,
                second_file: String,
            },
            Unix {
                workspace: String,
                project: String,
                first_file: String,
                second_file: String,
            },
        }

        /// Ordinary directory names: not OS roots, dependency directories or
        /// project markers, which detection treats specially.
        fn path_component() -> impl Strategy<Value = String> {
            "[a-z][a-z0-9_-]{0,15}".prop_filter("reserved directory name", |component| {
                let reserved = |name: &&str| component.eq_ignore_ascii_case(name);
                !UNIX_SYSTEM_ROOTS.iter().any(reserved)
                    && !DEPENDENCY_DIRS.iter().any(reserved)
                    && !WINDOWS_SYSTEM_DIRS.iter().any(reserved)
                    && !PROJECT_MARKERS.iter().any(reserved)
                    && !component.eq_ignore_ascii_case("appdata")
            })
        }

        fn project_path_pair() -> impl Strategy<Value = ProjectPathPair> {
            prop_oneof![
                (
                    proptest::char::range('A', 'Z'),
                    path_component(),
                    path_component(),
                    path_component(),
                    path_component(),
                )
                    .prop_map(
                        |(drive, workspace, project, first_file, second_file)| {
                            ProjectPathPair::Windows {
                                drive,
                                workspace,
                                project,
                                first_file,
                                second_file,
                            }
                        },
                    ),
                (
                    path_component(),
                    path_component(),
                    path_component(),
                    path_component(),
                )
                    .prop_map(|(workspace, project, first_file, second_file)| {
                        ProjectPathPair::Unix {
                            workspace,
                            project,
                            first_file,
                            second_file,
                        }
                    },),
            ]
        }

        impl ProjectPathPair {
            fn paths_and_prefix(&self) -> (String, String, String) {
                match self {
                    Self::Windows {
                        drive,
                        workspace,
                        project,
                        first_file,
                        second_file,
                    } => (
                        format!(r"{drive}:\{workspace}\{project}\src\{first_file}.rs"),
                        format!(r"{drive}:\{workspace}\{project}\tests\{second_file}.rs"),
                        format!("{}:/{workspace}/{project}/", drive.to_ascii_lowercase()),
                    ),
                    Self::Unix {
                        workspace,
                        project,
                        first_file,
                        second_file,
                    } => (
                        format!("/{workspace}/{project}/src/{first_file}.rs"),
                        format!("/{workspace}/{project}/tests/{second_file}.rs"),
                        format!("/{workspace}/{project}/"),
                    ),
                }
            }
        }

        proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        #[test]
        fn project_paths_have_priority_over_long_system_prompts(
        pair in project_path_pair(),
        system_prompt in "[A-Za-z0-9]{201,900}",
        split_paths in any::<bool>(),
        ) {
        let (first_path, second_path, prefix) = pair.paths_and_prefix();
        let mut messages = vec![message("system", system_prompt)];
        if split_paths {
        messages.push(message("user", format!("Inspect {first_path}")));
        messages.push(message("user", format!("Compare with {second_path}")));
        } else {
        messages.push(message(
        "user",
        format!("Inspect {first_path} and compare with {second_path}"),
        ));
        }

        prop_assert_eq!(
        ContextDetector::default().detect_messages(&messages),
        ContextType::Project(short_hash(&prefix)),
        );
        }

        #[test]
        fn long_system_prompts_without_paths_detect_agent(
        system_prompt in "[A-Za-z0-9]{201,900}",
        uppercase_role in any::<bool>(),
        ) {
        let role = if uppercase_role { "SYSTEM" } else { "system" };
        let expected_input: String = system_prompt.chars().take(MAX_FINGERPRINT_CHARS).collect();
        let messages = vec![message(role, system_prompt)];

        prop_assert_eq!(
        ContextDetector::default().detect_messages(&messages),
        ContextType::Agent(short_hash(&expected_input)),
        );
        }
        }
    }
}
