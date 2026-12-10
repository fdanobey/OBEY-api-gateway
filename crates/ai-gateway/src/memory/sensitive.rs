//! Sensitive-content screening for persistent-memory candidates.
//!
//! Defense in depth (TASK §3.1): categorized built-in detectors, configured
//! custom patterns, and an optional guardrail PII provider. The scanner never
//! stores or returns matched content. Detection is best-effort: neither the
//! regular expressions nor an external provider can guarantee that every
//! sensitive value is found.
//!
//! The custom patterns and the provider live in one swappable snapshot so a
//! hot reload replaces them without rebuilding the scanner that the
//! extractor and consolidation share.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, LazyLock, PoisonError, RwLock, RwLockWriteGuard};
use std::time::Duration;

use regex::Regex;
use serde::Serialize;

use super::config::PiiProviderFailureMode;
use super::metrics::MemoryMetrics;
use crate::guardrail::provider::{GuardrailProvider, GuardrailProviderError};

/// Category of a built-in detector. Metadata only; never a matched value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SensitiveCategory {
    ApiKey,
    AccessToken,
    UrlCredential,
    Email,
    Phone,
    NationalId,
    PaymentCard,
}

impl SensitiveCategory {
    /// Every category the built-in detectors cover.
    pub const ALL: [Self; 7] = [
        Self::ApiKey,
        Self::AccessToken,
        Self::UrlCredential,
        Self::Email,
        Self::Phone,
        Self::NationalId,
        Self::PaymentCard,
    ];
}

/// One built-in detector: a linear-time regex plus an optional check on the
/// matched text (checksum, digit count, reserved number ranges).
struct BuiltinDetector {
    category: SensitiveCategory,
    regex: Regex,
    validator: Option<fn(&str) -> bool>,
}

/// Built-in detectors in priority order. A match that overlaps an earlier
/// accepted match is not counted again, so `https://user:pass@host` counts
/// once as a URL credential rather than also as an email address.
static BUILTIN_DETECTORS: LazyLock<Vec<BuiltinDetector>> = LazyLock::new(|| {
    use SensitiveCategory::*;
    let detector = |category, pattern: &str, validator: Option<fn(&str) -> bool>| {
        BuiltinDetector {
            category,
            regex: Regex::new(pattern).expect("built-in sensitive pattern must compile"),
            validator,
        }
    };
    vec![
        // OpenAI project, service-account and admin keys.
        detector(ApiKey, r"\bsk-(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}", None),
        // Anthropic keys.
        detector(ApiKey, r"\bsk-ant-[A-Za-z0-9_-]{20,}", None),
        // Legacy OpenAI keys.
        detector(ApiKey, r"\bsk-[A-Za-z0-9]{20,}\b", None),
        // AWS access key ids (long-term and temporary).
        detector(ApiKey, r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b", None),
        // Google API keys.
        detector(ApiKey, r"\bAIza[0-9A-Za-z_-]{35}", None),
        // GitHub classic and fine-grained tokens.
        detector(AccessToken, r"\bgh[pousr]_[A-Za-z0-9]{36}", None),
        detector(AccessToken, r"\bgithub_pat_[A-Za-z0-9_]{22,}", None),
        // Slack tokens.
        detector(AccessToken, r"\bxox[abpors]-[A-Za-z0-9-]{10,}", None),
        detector(
            AccessToken,
            r"(?i)\bbearer\s+[A-Za-z0-9\-._~+/]{20,}={0,2}",
            None,
        ),
        detector(
            UrlCredential,
            r"(?i)\b[a-z][a-z0-9+.-]*://[^\s/@:]+:[^\s/@]+@[^\s/]+",
            None,
        ),
        detector(
            Email,
            r"(?i)\b[a-z0-9][a-z0-9._%+-]{0,63}@(?:[a-z0-9-]{1,63}\.){1,8}[a-z]{2,24}\b",
            None,
        ),
        // US SSN: dashed or space separated, or nine plain digits within 24
        // characters after "ssn" / "social security".
        detector(
            NationalId,
            r"\b\d{3}-\d{2}-\d{4}\b|\b\d{3} \d{2} \d{4}\b|(?i:\b(?:ssn|social\s+security)\b)[^0-9]{0,24}\d{9}\b",
            Some(valid_ssn),
        ),
        // Payment card: 13-19 digits with optional single space/dash separators.
        detector(PaymentCard, r"\b\d(?:[ -]?\d){12,18}\b", Some(valid_payment_card)),
        // Phone: E.164 (`+` and 10-15 digits) or formatted NANP numbers.
        detector(
            Phone,
            r"\+[1-9](?:[ .()-]{0,2}\d){9,14}\b|(?:\b1[ .-]?)?(?:\([2-9]\d{2}\)[ .-]?|\b[2-9]\d{2}[ .-])[2-9]\d{2}[ .-]\d{4}\b",
            Some(valid_phone),
        ),
    ]
});

fn digits(text: &str) -> Vec<u32> {
    text.chars().filter_map(|character| character.to_digit(10)).collect()
}

/// Area not 000, 666 or 9xx; group not 00; serial not 0000.
fn valid_ssn(text: &str) -> bool {
    let digits = digits(text);
    let Some(ssn) = digits.len().checked_sub(9).map(|start| &digits[start..]) else {
        return false;
    };
    let area = ssn[0] * 100 + ssn[1] * 10 + ssn[2];
    let group = ssn[3] * 10 + ssn[4];
    let serial = ssn[5] * 1000 + ssn[6] * 100 + ssn[7] * 10 + ssn[8];
    area != 0 && area != 666 && area < 900 && group != 0 && serial != 0
}

/// 13-19 digits, not all one digit, Luhn checksum valid.
fn valid_payment_card(text: &str) -> bool {
    let digits = digits(text);
    if !(13..=19).contains(&digits.len()) || digits.iter().all(|digit| *digit == digits[0]) {
        return false;
    }
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(index, &digit)| {
            if index % 2 == 1 {
                let doubled = digit * 2;
                if doubled > 9 {
                    doubled - 9
                } else {
                    doubled
                }
            } else {
                digit
            }
        })
        .sum();
    sum % 10 == 0
}

fn valid_phone(text: &str) -> bool {
    (10..=15).contains(&digits(text).len())
}

/// Count non-overlapping built-in matches and collect their categories.
fn builtin_findings(content: &str) -> (usize, BTreeSet<SensitiveCategory>) {
    let mut accepted: Vec<(usize, usize)> = Vec::new();
    let mut categories = BTreeSet::new();
    for detector in BUILTIN_DETECTORS.iter() {
        for found in detector.regex.find_iter(content) {
            if detector
                .validator
                .is_some_and(|validate| !validate(found.as_str()))
            {
                continue;
            }
            if accepted
                .iter()
                .any(|&(start, end)| found.start() < end && start < found.end())
            {
                continue;
            }
            accepted.push((found.start(), found.end()));
            categories.insert(detector.category);
        }
    }
    (accepted.len(), categories)
}

/// Metadata-only source of a sensitive-content finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SensitiveMatchSource {
    /// A built-in detector (secrets and PII categories).
    SecretPattern,
    CustomPattern,
    PiiGuardrail,
}

/// Metadata-only result of scanning one memory candidate.
///
/// No matched values or byte offsets are retained.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensitiveScanResult {
    pub contains_sensitive: bool,
    pub match_count: usize,
    pub sources: Vec<SensitiveMatchSource>,
    /// Categories of the built-in detectors that matched.
    pub categories: Vec<SensitiveCategory>,
    pub protection_bypassed: bool,
}

impl SensitiveScanResult {
    fn clear() -> Self {
        Self {
            contains_sensitive: false,
            match_count: 0,
            sources: Vec::new(),
            categories: Vec::new(),
            protection_bypassed: false,
        }
    }

    fn bypassed() -> Self {
        Self {
            protection_bypassed: true,
            ..Self::clear()
        }
    }
}

/// Per-call controls for sensitive-content screening. The provider failure
/// policy is part of the installed provider ([`ResolvedPiiProvider`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SensitiveScanOptions {
    pub allow_sensitive_storage: bool,
}

/// Sanitized category for a PII provider failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PiiProviderErrorKind {
    Unreachable,
    UpstreamStatus,
    MalformedResponse,
    Analysis,
    /// The provider did not answer within its `timeout_seconds`.
    Timeout,
}

/// Errors produced while configuring or running a sensitive-content scan.
#[derive(Debug, thiserror::Error)]
pub enum SensitiveScanError {
    #[error("custom sensitive pattern at index {index} is invalid")]
    InvalidCustomPattern { index: usize },

    #[error("PII guardrail provider '{provider_type}' failed ({kind:?})")]
    PiiProvider {
        provider_type: &'static str,
        kind: PiiProviderErrorKind,
    },
}

/// How the active PII provider was chosen (TASK §3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PiiProviderSelection {
    /// Named by `memory.pii_provider`.
    Explicit,
    /// The only `presidio` guardrail provider, with `memory.pii_provider` unset.
    Automatic,
}

/// A guardrail provider bound to memory PII inspection.
#[derive(Clone)]
pub struct ResolvedPiiProvider {
    /// Guardrail provider name from `guardrails.providers`.
    pub name: String,
    pub provider_type: &'static str,
    pub provider: Arc<dyn GuardrailProvider>,
    /// Upper bound for one `analyze` call (the provider's `timeout_seconds`).
    pub timeout: Duration,
    pub failure_policy: PiiProviderFailureMode,
    pub selection: PiiProviderSelection,
}

impl fmt::Debug for ResolvedPiiProvider {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResolvedPiiProvider")
            .field("name", &self.name)
            .field("provider_type", &self.provider_type)
            .field("timeout", &self.timeout)
            .field("failure_policy", &self.failure_policy)
            .field("selection", &self.selection)
            .finish()
    }
}

/// The PII provider part of sensitive-content protection, as resolved from
/// the configuration on startup and on every reload.
#[derive(Debug, Clone, Default)]
pub struct SensitiveProtection {
    pub provider: Option<ResolvedPiiProvider>,
    /// Eligible providers that made automatic selection ambiguous; no
    /// provider is selected while this is non-empty.
    pub ambiguous_candidates: Vec<String>,
}

/// Selection state shown to administrators.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum PiiSelectionStatus {
    Explicit,
    Automatic,
    None,
    Ambiguous,
}

/// Content- and credential-free description of the active PII provider.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PiiProviderSummary {
    pub name: String,
    #[serde(rename = "type")]
    pub provider_type: &'static str,
    pub timeout_seconds: u64,
}

/// Content- and credential-free view of the active protection
/// (`GET /admin/memory/stats` → `sensitive_protection`). Custom patterns are
/// reported as a count only.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SensitiveProtectionSummary {
    pub builtin_categories: Vec<SensitiveCategory>,
    pub custom_pattern_count: usize,
    pub pii_provider: Option<PiiProviderSummary>,
    pub selection_status: PiiSelectionStatus,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ambiguous_candidates: Vec<String>,
    pub failure_policy: PiiProviderFailureMode,
    pub allow_sensitive_storage: bool,
}

/// One immutable scanner configuration. Scans clone the `Arc` and never hold
/// the lock across an `.await`.
struct ScannerState {
    custom_patterns: Vec<Regex>,
    protection: SensitiveProtection,
}

/// Async scanner combining built-in detectors, custom patterns and an
/// optional guardrail PII provider.
pub struct SensitiveContentScanner {
    state: RwLock<Arc<ScannerState>>,
    metrics: Option<Arc<MemoryMetrics>>,
}

fn compile_custom_patterns(patterns: &[String]) -> Result<Vec<Regex>, SensitiveScanError> {
    patterns
        .iter()
        .enumerate()
        .map(|(index, pattern)| {
            Regex::new(pattern).map_err(|_| SensitiveScanError::InvalidCustomPattern { index })
        })
        .collect()
}

impl SensitiveContentScanner {
    /// Compile custom patterns once and retain the active provider instance.
    pub fn new(
        custom_patterns: &[String],
        pii_provider: Option<ResolvedPiiProvider>,
    ) -> Result<Self, SensitiveScanError> {
        Ok(Self {
            state: RwLock::new(Arc::new(ScannerState {
                custom_patterns: compile_custom_patterns(custom_patterns)?,
                protection: SensitiveProtection {
                    provider: pii_provider,
                    ambiguous_candidates: Vec::new(),
                },
            })),
            metrics: None,
        })
    }

    /// Count provider inspection failures in these memory metrics.
    pub(crate) fn with_metrics(mut self, metrics: Arc<MemoryMetrics>) -> Self {
        self.metrics = Some(metrics);
        self
    }

    /// Replace the custom patterns for every later scan. An invalid pattern
    /// leaves the previous patterns active.
    pub fn replace_custom_patterns(
        &self,
        custom_patterns: &[String],
    ) -> Result<(), SensitiveScanError> {
        let custom_patterns = compile_custom_patterns(custom_patterns)?;
        let mut state = self.write_state();
        let next = Arc::new(ScannerState {
            custom_patterns,
            protection: state.protection.clone(),
        });
        *state = next;
        Ok(())
    }

    /// Replace the PII provider (or its absence) for every later scan.
    pub fn set_pii_provider(&self, protection: SensitiveProtection) {
        let mut state = self.write_state();
        let next = Arc::new(ScannerState {
            custom_patterns: state.custom_patterns.clone(),
            protection,
        });
        *state = next;
    }

    /// Describe the active protection. `configured_policy` is reported while
    /// no provider is selected.
    pub fn summary(
        &self,
        allow_sensitive_storage: bool,
        configured_policy: PiiProviderFailureMode,
    ) -> SensitiveProtectionSummary {
        let state = self.snapshot();
        let provider = state.protection.provider.as_ref();
        let selection_status = match provider {
            Some(provider) => match provider.selection {
                PiiProviderSelection::Explicit => PiiSelectionStatus::Explicit,
                PiiProviderSelection::Automatic => PiiSelectionStatus::Automatic,
            },
            None if !state.protection.ambiguous_candidates.is_empty() => {
                PiiSelectionStatus::Ambiguous
            }
            None => PiiSelectionStatus::None,
        };
        SensitiveProtectionSummary {
            builtin_categories: SensitiveCategory::ALL.to_vec(),
            custom_pattern_count: state.custom_patterns.len(),
            pii_provider: provider.map(|provider| PiiProviderSummary {
                name: provider.name.clone(),
                provider_type: provider.provider_type,
                timeout_seconds: provider.timeout.as_secs(),
            }),
            selection_status,
            ambiguous_candidates: state.protection.ambiguous_candidates.clone(),
            failure_policy: provider.map_or(configured_policy, |provider| provider.failure_policy),
            allow_sensitive_storage,
        }
    }

    fn snapshot(&self) -> Arc<ScannerState> {
        self.state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    fn write_state(&self) -> RwLockWriteGuard<'_, Arc<ScannerState>> {
        self.state.write().unwrap_or_else(PoisonError::into_inner)
    }

    /// Scan with protection enabled.
    pub async fn scan(&self, content: &str) -> Result<SensitiveScanResult, SensitiveScanError> {
        self.scan_with_options(content, SensitiveScanOptions::default())
            .await
    }

    /// Scan using explicit bypass behavior.
    ///
    /// Local findings reject without calling the provider. Otherwise the
    /// provider is called once, bounded by its timeout. A provider failure
    /// under `fail_closed` is returned as an error so the write does not
    /// happen; under `fail_open` the scan continues without a provider
    /// finding. Both are counted in `obey_memory_pii_inspection_failures_total`.
    pub async fn scan_with_options(
        &self,
        content: &str,
        options: SensitiveScanOptions,
    ) -> Result<SensitiveScanResult, SensitiveScanError> {
        if options.allow_sensitive_storage {
            return Ok(SensitiveScanResult::bypassed());
        }

        let state = self.snapshot();
        let mut result = SensitiveScanResult::clear();
        let mut sources = BTreeSet::new();

        let (builtin_count, categories) = builtin_findings(content);
        if builtin_count > 0 {
            result.match_count += builtin_count;
            sources.insert(SensitiveMatchSource::SecretPattern);
        }
        result.categories = categories.into_iter().collect();

        for pattern in &state.custom_patterns {
            let count = pattern.find_iter(content).count();
            if count > 0 {
                result.match_count += count;
                sources.insert(SensitiveMatchSource::CustomPattern);
            }
        }

        result.contains_sensitive = result.match_count > 0;
        result.sources = sources.iter().copied().collect();

        if result.contains_sensitive {
            return Ok(result);
        }

        if let Some(provider) = &state.protection.provider {
            match tokio::time::timeout(provider.timeout, provider.provider.analyze(content)).await
            {
                Ok(Ok(findings)) => {
                    if !findings.is_empty() {
                        result.match_count += findings.len();
                        sources.insert(SensitiveMatchSource::PiiGuardrail);
                    }
                }
                Ok(Err(error)) => self.provider_failed(provider, pii_error_kind(&error))?,
                Err(_) => self.provider_failed(provider, PiiProviderErrorKind::Timeout)?,
            }
        }

        result.contains_sensitive = result.match_count > 0;
        result.sources = sources.into_iter().collect();
        Ok(result)
    }

    fn provider_failed(
        &self,
        provider: &ResolvedPiiProvider,
        kind: PiiProviderErrorKind,
    ) -> Result<(), SensitiveScanError> {
        if let Some(metrics) = &self.metrics {
            metrics.record_pii_inspection_failure(provider.failure_policy);
        }
        match provider.failure_policy {
            PiiProviderFailureMode::FailClosed => Err(SensitiveScanError::PiiProvider {
                provider_type: provider.provider_type,
                kind,
            }),
            PiiProviderFailureMode::FailOpen => {
                tracing::warn!(
                    provider = %provider.name,
                    provider_type = provider.provider_type,
                    kind = ?kind,
                    "memory PII provider inspection failed; fail_open continues with built-in and custom detection"
                );
                Ok(())
            }
        }
    }
}

impl fmt::Debug for SensitiveContentScanner {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.snapshot();
        formatter
            .debug_struct("SensitiveContentScanner")
            .field("custom_pattern_count", &state.custom_patterns.len())
            .field(
                "pii_provider_type",
                &state
                    .protection
                    .provider
                    .as_ref()
                    .map(|provider| provider.provider_type),
            )
            .finish()
    }
}

fn pii_error_kind(error: &GuardrailProviderError) -> PiiProviderErrorKind {
    match error {
        GuardrailProviderError::Unreachable(_) => PiiProviderErrorKind::Unreachable,
        GuardrailProviderError::UpstreamStatus { .. } => PiiProviderErrorKind::UpstreamStatus,
        GuardrailProviderError::MalformedResponse(_) => PiiProviderErrorKind::MalformedResponse,
        GuardrailProviderError::Analysis(_) => PiiProviderErrorKind::Analysis,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::guardrail::provider::Finding;

    use super::*;

    struct MockProvider {
        calls: AtomicUsize,
        response: MockResponse,
    }

    enum MockResponse {
        Clear,
        Finding,
        Failure,
        Hang,
    }

    impl MockProvider {
        fn new(response: MockResponse) -> Self {
            Self {
                calls: AtomicUsize::new(0),
                response,
            }
        }
    }

    #[async_trait::async_trait]
    impl GuardrailProvider for MockProvider {
        async fn analyze(&self, content: &str) -> Result<Vec<Finding>, GuardrailProviderError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match self.response {
                MockResponse::Clear => Ok(Vec::new()),
                MockResponse::Finding => Ok(vec![Finding {
                    entity_label: "EMAIL_ADDRESS".to_owned(),
                    start: 0,
                    end: content.len(),
                    matched_text: Some(content.to_owned()),
                    score: Some(1.0),
                }]),
                MockResponse::Failure => {
                    Err(GuardrailProviderError::Unreachable(content.to_owned()))
                }
                MockResponse::Hang => std::future::pending().await,
            }
        }

        fn provider_type(&self) -> &'static str {
            "mock_pii"
        }
    }

    fn resolved(
        provider: Arc<MockProvider>,
        failure_policy: PiiProviderFailureMode,
    ) -> ResolvedPiiProvider {
        ResolvedPiiProvider {
            name: "memory-pii".to_owned(),
            provider_type: "mock_pii",
            provider: provider as Arc<dyn GuardrailProvider>,
            timeout: Duration::from_secs(5),
            failure_policy,
            selection: PiiProviderSelection::Explicit,
        }
    }

    fn with_provider(
        provider: &Arc<MockProvider>,
        failure_policy: PiiProviderFailureMode,
    ) -> SensitiveContentScanner {
        SensitiveContentScanner::new(&[], Some(resolved(provider.clone(), failure_policy)))
            .expect("scanner must build")
    }

    fn scanner() -> SensitiveContentScanner {
        SensitiveContentScanner::new(&[], None).expect("scanner must build")
    }

    /// 24-character synthetic key body.
    const KEY_BODY: &str = "Zx9Qw7Er5Ty3Ui1Op8As6Df4";

    #[tokio::test]
    async fn detects_each_builtin_without_returning_values() {
        let cases = [
            "key sk-1234567890abcdefghij",
            "aws AKIA1234567890ABCDEF",
            "Authorization: Bearer abcdefghijklmnopqrstuvwx",
            "connect https://user:password@example.com/path",
        ];

        for content in cases {
            let result = scanner().scan(content).await.expect("scan succeeds");
            assert!(result.contains_sensitive);
            assert_eq!(result.match_count, 1);
            assert_eq!(result.sources, vec![SensitiveMatchSource::SecretPattern]);
            assert!(!format!("{result:?}").contains(content));
        }
    }

    #[tokio::test]
    async fn each_category_detects_synthetic_values() {
        use SensitiveCategory::*;
        let github_token = format!("ghp_{}", "a1B2".repeat(9));
        let google_key = format!("AIza{}c3D", "a1B2".repeat(8));
        let cases: Vec<(String, SensitiveCategory)> = vec![
            ("Contact jordan.placeholder@example.com for access".to_owned(), Email),
            ("Call (415) 555-0132 tomorrow".to_owned(), Phone),
            ("Desk line 415-555-0132".to_owned(), Phone),
            ("Toll free 1-800-555-0199".to_owned(), Phone),
            ("London office +44 20 7946 0958".to_owned(), Phone),
            ("Mobile +14155550132 after six".to_owned(), Phone),
            ("SSN 512-34-6789 is on file".to_owned(), NationalId),
            ("Spaced 512 34 6789 number".to_owned(), NationalId),
            ("social security number: 512346789".to_owned(), NationalId),
            ("Card 4111 1111 1111 1111 expires soon".to_owned(), PaymentCard),
            ("Card 5555-5555-5555-4444 is corporate".to_owned(), PaymentCard),
            ("Amex 378282246310005 for travel".to_owned(), PaymentCard),
            (format!("key sk-proj-{KEY_BODY}"), ApiKey),
            (format!("key sk-svcacct-{KEY_BODY}"), ApiKey),
            (format!("key sk-admin-{KEY_BODY}"), ApiKey),
            (format!("key sk-ant-api03-{KEY_BODY}"), ApiKey),
            (format!("key sk-{KEY_BODY}"), ApiKey),
            ("aws ASIAABCDEFGHIJKLMNOP".to_owned(), ApiKey),
            (format!("google {google_key}"), ApiKey),
            (format!("token {github_token}"), AccessToken),
            (format!("token gho_{}", "a1B2".repeat(9)), AccessToken),
            (format!("token ghu_{}", "a1B2".repeat(9)), AccessToken),
            (format!("token ghs_{}", "a1B2".repeat(9)), AccessToken),
            (format!("token ghr_{}", "a1B2".repeat(9)), AccessToken),
            (format!("token github_pat_{}", "a1B2_".repeat(5)), AccessToken),
            ("slack xoxb-1234567890-abcdefghij".to_owned(), AccessToken),
            ("Authorization: Bearer abcdefghijklmnopqrstuvwx".to_owned(), AccessToken),
            ("db postgres://svc:hunter2pass@db.internal/app".to_owned(), UrlCredential),
        ];

        for (content, category) in cases {
            let result = scanner().scan(&content).await.expect("scan succeeds");
            assert!(result.contains_sensitive, "not detected: {category:?}");
            assert_eq!(result.categories, vec![category], "{category:?}");
            assert_eq!(result.sources, vec![SensitiveMatchSource::SecretPattern]);
            let rendered = format!("{result:?}");
            assert!(!rendered.contains(&content), "{category:?}");
        }
    }

    #[tokio::test]
    async fn near_miss_values_are_not_flagged() {
        let cases = [
            "Release 2024-01-15 shipped version 1.22.3",
            "Upgrade to v10.15.0 and node 18.17.1",
            "The meeting is at 10:30 on 2025-03-04",
            "Order number 4111111111111112 was refunded",
            "Tracking 1234567890123 is in transit",
            "Order 4155550132 shipped",
            "Room 123456789 is booked",
            "Codes 000-12-3456 and 666-12-3456 and 912-34-5678",
            "Codes 512-00-6789 and 512-34-0000 are placeholders",
            "Filler 0000 0000 0000 0000 for the form",
            "Internal host 192.168.100.200 answers",
            "Request 550e8400-e29b-41d4-a716-446655440000 finished",
            "Reach user@localhost or install @scope/package and lodash@4.17.21",
            "Use sk-short and task-abcdefghijklmnopqrstuvwxyz names",
            "AKIA123 and Bearer short are fragments",
        ];

        for content in cases {
            let result = scanner().scan(content).await.expect("scan succeeds");
            assert!(
                !result.contains_sensitive,
                "false positive {:?} for case {content:?}",
                result.categories
            );
        }
    }

    #[tokio::test]
    async fn compiles_and_detects_custom_patterns() {
        let scanner = SensitiveContentScanner::new(&[r"PRIVATE-[0-9]{4}".to_owned()], None)
            .expect("custom pattern must compile");

        let result = scanner
            .scan("marker PRIVATE-1234")
            .await
            .expect("scan succeeds");

        assert!(result.contains_sensitive);
        assert_eq!(result.match_count, 1);
        assert_eq!(result.sources, vec![SensitiveMatchSource::CustomPattern]);
    }

    #[test]
    fn rejects_invalid_custom_patterns_without_echoing_them() {
        let error = SensitiveContentScanner::new(&["(?<secret".to_owned()], None)
            .expect_err("invalid pattern must fail");

        assert_eq!(
            error.to_string(),
            "custom sensitive pattern at index 0 is invalid"
        );
        assert!(!error.to_string().contains("secret"));
    }

    #[tokio::test]
    async fn replaced_custom_patterns_apply_to_the_next_scan() {
        let scanner = scanner();
        assert!(!scanner.scan("ticket ZETA-4242 rollout").await.unwrap().contains_sensitive);

        scanner
            .replace_custom_patterns(&["ZETA-[0-9]{4}".to_owned()])
            .expect("valid pattern");
        let result = scanner.scan("ticket ZETA-4242 rollout").await.unwrap();
        assert!(result.contains_sensitive);
        assert_eq!(result.sources, vec![SensitiveMatchSource::CustomPattern]);

        let error = scanner
            .replace_custom_patterns(&["ok".to_owned(), "(unclosed".to_owned()])
            .expect_err("invalid pattern rejected");
        assert!(matches!(
            error,
            SensitiveScanError::InvalidCustomPattern { index: 1 }
        ));
        assert!(
            scanner.scan("ticket ZETA-4242 rollout").await.unwrap().contains_sensitive,
            "a rejected replacement keeps the previous patterns"
        );
    }

    #[tokio::test]
    async fn reuses_shared_provider_and_reports_metadata_only() {
        let provider = Arc::new(MockProvider::new(MockResponse::Finding));
        let scanner = with_provider(&provider, PiiProviderFailureMode::FailClosed);
        let content = "person record for the account";

        let result = scanner.scan(content).await.expect("scan succeeds");

        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert_eq!(result.match_count, 1);
        assert_eq!(result.sources, vec![SensitiveMatchSource::PiiGuardrail]);
        assert!(!format!("{result:?}").contains(content));
    }

    #[tokio::test]
    async fn bypass_avoids_local_and_provider_scans() {
        let provider = Arc::new(MockProvider::new(MockResponse::Finding));
        let scanner = with_provider(&provider, PiiProviderFailureMode::FailClosed);

        let result = scanner
            .scan_with_options(
                "sk-1234567890abcdefghij",
                SensitiveScanOptions {
                    allow_sensitive_storage: true,
                },
            )
            .await
            .expect("bypass succeeds");

        assert!(result.protection_bypassed);
        assert!(!result.contains_sensitive);
        assert_eq!(result.match_count, 0);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn provider_failures_are_sanitized_and_fail_closed_by_default() {
        let provider = Arc::new(MockProvider::new(MockResponse::Failure));
        let metrics = Arc::new(MemoryMetrics::new());
        let scanner = with_provider(&provider, PiiProviderFailureMode::default())
            .with_metrics(metrics.clone());
        let content = "private provider payload";

        let error = scanner
            .scan(content)
            .await
            .expect_err("failure must surface");

        assert!(matches!(
            error,
            SensitiveScanError::PiiProvider {
                provider_type: "mock_pii",
                kind: PiiProviderErrorKind::Unreachable,
            }
        ));
        assert!(!error.to_string().contains(content));
        assert!(!format!("{error:?}").contains(content));
        assert!(metrics
            .gather()
            .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_closed\"} 1\n"));
    }

    #[tokio::test]
    async fn fail_open_continues_without_a_provider_finding() {
        let provider = Arc::new(MockProvider::new(MockResponse::Failure));
        let metrics = Arc::new(MemoryMetrics::new());
        let scanner = with_provider(&provider, PiiProviderFailureMode::FailOpen)
            .with_metrics(metrics.clone());

        let result = scanner
            .scan("ordinary preference")
            .await
            .expect("fail_open skips the provider failure");

        assert!(!result.contains_sensitive);
        assert_eq!(result.match_count, 0);
        assert!(result.sources.is_empty());
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        assert!(metrics
            .gather()
            .contains("obey_memory_pii_inspection_failures_total{policy=\"fail_open\"} 1\n"));
    }

    #[tokio::test]
    async fn provider_timeout_is_a_failure_under_the_configured_policy() {
        let provider = Arc::new(MockProvider::new(MockResponse::Hang));
        let mut bound = resolved(provider.clone(), PiiProviderFailureMode::FailClosed);
        bound.timeout = Duration::from_millis(20);
        let scanner = SensitiveContentScanner::new(&[], Some(bound.clone())).unwrap();

        let error = scanner
            .scan("ordinary preference")
            .await
            .expect_err("timeout fails closed");
        assert!(matches!(
            error,
            SensitiveScanError::PiiProvider {
                kind: PiiProviderErrorKind::Timeout,
                ..
            }
        ));

        bound.failure_policy = PiiProviderFailureMode::FailOpen;
        scanner.set_pii_provider(SensitiveProtection {
            provider: Some(bound),
            ambiguous_candidates: Vec::new(),
        });
        let result = scanner
            .scan("ordinary preference")
            .await
            .expect("timeout fails open");
        assert!(!result.contains_sensitive);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn local_findings_reject_without_calling_fallible_provider() {
        let provider = Arc::new(MockProvider::new(MockResponse::Failure));
        let scanner = with_provider(&provider, PiiProviderFailureMode::FailClosed);

        let result = scanner
            .scan("sk-1234567890abcdefghij")
            .await
            .expect("local positive finding rejects conservatively");

        assert!(result.contains_sensitive);
        assert_eq!(result.match_count, 1);
        assert_eq!(result.sources, vec![SensitiveMatchSource::SecretPattern]);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn clear_content_returns_empty_result() {
        let provider = Arc::new(MockProvider::new(MockResponse::Clear));
        let scanner = with_provider(&provider, PiiProviderFailureMode::FailClosed);

        assert_eq!(
            scanner.scan("ordinary preference").await.unwrap(),
            SensitiveScanResult::clear()
        );
    }

    #[tokio::test]
    async fn set_pii_provider_swaps_the_provider_and_summary() {
        let scanner =
            SensitiveContentScanner::new(&["ZETA-[0-9]{4}".to_owned()], None).unwrap();
        let none = scanner.summary(false, PiiProviderFailureMode::FailOpen);
        assert_eq!(none.selection_status, PiiSelectionStatus::None);
        assert_eq!(none.custom_pattern_count, 1);
        assert_eq!(none.failure_policy, PiiProviderFailureMode::FailOpen);
        assert_eq!(none.builtin_categories, SensitiveCategory::ALL.to_vec());
        assert!(none.pii_provider.is_none());

        let provider = Arc::new(MockProvider::new(MockResponse::Finding));
        let mut bound = resolved(provider.clone(), PiiProviderFailureMode::FailClosed);
        bound.selection = PiiProviderSelection::Automatic;
        scanner.set_pii_provider(SensitiveProtection {
            provider: Some(bound),
            ambiguous_candidates: Vec::new(),
        });
        assert!(scanner.scan("plain account note").await.unwrap().contains_sensitive);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        let automatic = scanner.summary(true, PiiProviderFailureMode::FailOpen);
        assert_eq!(automatic.selection_status, PiiSelectionStatus::Automatic);
        assert_eq!(automatic.failure_policy, PiiProviderFailureMode::FailClosed);
        assert!(automatic.allow_sensitive_storage);
        assert_eq!(
            automatic.pii_provider,
            Some(PiiProviderSummary {
                name: "memory-pii".to_owned(),
                provider_type: "mock_pii",
                timeout_seconds: 5,
            })
        );
        assert_eq!(automatic.custom_pattern_count, 1, "patterns survive a provider swap");

        scanner.set_pii_provider(SensitiveProtection {
            provider: None,
            ambiguous_candidates: vec!["presidio-a".to_owned(), "presidio-b".to_owned()],
        });
        assert!(!scanner.scan("plain account note").await.unwrap().contains_sensitive);
        assert_eq!(provider.calls.load(Ordering::SeqCst), 1);
        let ambiguous = scanner.summary(false, PiiProviderFailureMode::FailClosed);
        assert_eq!(ambiguous.selection_status, PiiSelectionStatus::Ambiguous);
        assert_eq!(ambiguous.ambiguous_candidates.len(), 2);
        let json = serde_json::to_value(&ambiguous).unwrap();
        assert_eq!(json["selection_status"], "ambiguous");
        assert_eq!(json["failure_policy"], "fail_closed");
        assert_eq!(json["builtin_categories"][3], "email");
        assert!(!json.to_string().contains("ZETA"), "patterns are never exposed");
    }

    #[test]
    fn scanner_debug_reports_counts_only() {
        let scanner = SensitiveContentScanner::new(&["ZETA-[0-9]{4}".to_owned()], None).unwrap();
        let rendered = format!("{scanner:?}");
        assert!(rendered.contains("custom_pattern_count: 1"));
        assert!(!rendered.contains("ZETA"));
    }
}
