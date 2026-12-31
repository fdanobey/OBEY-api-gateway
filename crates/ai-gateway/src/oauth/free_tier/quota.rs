//! Quota classification and cooldown integration for free-tier presets
//! (oauth-free-tier-stacking spec, task 9).
//!
//! Free-tier upstreams signal exhaustion in provider-specific error
//! envelopes that the generic rate-limit sniffer does not recognize:
//! Kilo reports `error_type: "rate_limit_exceeded"` / `"account_quota"`
//! on a 4xx, and OrcaRouter reports `free_rate_limited` with an
//! optional `error.metadata.reason` that distinguishes the account-wide
//! rate limit from a per-request prompt cap. This module classifies
//! such a failure into a [`QuotaClass`] and derives the cooldown for the
//! rate-limit class; the router's retry/failover region consumes it for
//! preset providers only, reusing the existing cooldown store.
//!
//! Body markers matched (documented contract):
//! - Kilo: JSON body with `error_type` == `"rate_limit_exceeded"` or
//! `"account_quota"` (value compared case-insensitively; accepted at the
//! top level or nested under `error.`).
//! - OrcaRouter: JSON body whose error code/type field carries
//! `"free_rate_limited"`. When `error.metadata.reason` is absent or
//! rate-ish, the class is [`QuotaClass::RateLimit`]; when the reason
//! contains `"prompt"` (e.g. `"prompt_too_long"`, `"prompt_cap"`,
//! `"prompt_length"`), the class is [`QuotaClass::PromptCap`] — a
//! per-request limit that must fail over WITHOUT a provider cooldown.
//! - HTTP 429 is [`QuotaClass::RateLimit`] for every preset, with or
//! without a recognizable body (Kilo's `x-should-retry: false` on a
//! 429 stays quota-class: rate-limit-class errors never retry the same
//! provider anyway).
//!
//! Everything else — including non-quota 4xx — is [`QuotaClass::Other`]
//! and keeps the generic dispatch handling.

use std::time::Duration;

use reqwest::header::HeaderMap;

use super::presets::FreeTierPreset;

/// Default cooldown (seconds) applied to a rate-limited preset when the
/// upstream sent no parseable `Retry-After`. Both documented presets
/// (kilo, orca-router) recover within a minute.
pub const DEFAULT_RATE_LIMIT_COOLDOWN_SECS: u64 = 60;

/// Classification of a preset provider's upstream failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuotaClass {
    /// Account/window exhaustion: apply the upstream cooldown and fail
    /// over without a same-provider retry.
    RateLimit,
    /// Per-request prompt cap: request-specific, so fail over with NO
    /// provider cooldown.
    PromptCap,
    /// Not a quota signal; generic dispatch handling applies.
    Other,
}

/// Classify a preset provider's upstream failure.
///
/// `body` is the raw response body text (JSON expected but not
/// required); `headers` the upstream response headers. See the module
/// docs for the exact body markers matched.
pub fn classify(preset: FreeTierPreset, status: u16, body: &str, _headers: &HeaderMap) -> QuotaClass {
    // HTTP 429 is quota-class for every preset. Kilo's
    // `x-should-retry: false` does not change that: the no-retry
    // semantic is inherent to the rate-limit class.
    if status == 429 {
        return QuotaClass::RateLimit;
    }

    if !(400..500).contains(&status) {
        return QuotaClass::Other;
    }

    match preset {
        FreeTierPreset::Kilo => classify_kilo(body),
        FreeTierPreset::OrcaRouter => classify_orca(body),
        FreeTierPreset::CloudflareWorkersAi | FreeTierPreset::BazaarLink | FreeTierPreset::Kado => {
            QuotaClass::Other
        }
    }
}

/// Kilo markers: `error_type` == "rate_limit_exceeded" or
/// "account_quota" (case-insensitive; top-level or under `error.`).
fn classify_kilo(body: &str) -> QuotaClass {
    let Ok(json) = serde_json::from_str::<serde_json::Value>(body) else {
        return QuotaClass::Other;
    };
    for value in [
        json.get("error_type").and_then(|v| v.as_str()),
        json
            .get("error")
            .and_then(|e| e.get("error_type"))
            .and_then(|v| v.as_str()),
    ]
    .into_iter()
    .flatten()
    {
        let lower = value.to_ascii_lowercase();
        if lower == "rate_limit_exceeded" || lower == "account_quota" {
            return QuotaClass::RateLimit;
        }
    }
    QuotaClass::Other
}

/// OrcaRouter markers: error code/type field `free_rate_limited`, with
/// `error.metadata.reason` steering RateLimit vs PromptCap.
fn classify_orca(body: &str) -> QuotaClass {
    let Ok(json) = serde_json::from_str::<serde_json::Value>(body) else {
        return QuotaClass::Other;
    };
    let err = json.get("error").unwrap_or(&json);
    let is_free_rate_limited = ["code", "type"]
        .iter()
        .filter_map(|field| err.get(*field).and_then(|v| v.as_str()))
        .any(|v| v.eq_ignore_ascii_case("free_rate_limited"));
    if !is_free_rate_limited {
        return QuotaClass::Other;
    }
    // `metadata.reason` may sit on the error envelope or at top level.
    let reason = err
        .get("metadata")
        .and_then(|m| m.get("reason"))
        .and_then(|v| v.as_str())
        .or_else(|| {
            json.get("metadata")
                .and_then(|m| m.get("reason"))
                .and_then(|v| v.as_str())
        });
    match reason {
        // Per-request prompt cap: reason strings containing "prompt"
        // ("prompt_too_long", "prompt_cap", "prompt_length").
        Some(reason) if reason.to_ascii_lowercase().contains("prompt") => QuotaClass::PromptCap,
        // Absent or rate-ish reason: account-wide free-tier limit.
        _ => QuotaClass::RateLimit,
    }
}

/// Cooldown to apply for a quota-class failure on `preset`.
///
/// `PromptCap` and `Other` yield `None` (request-specific / not a
/// quota signal). `RateLimit` prefers the upstream `Retry-After`
/// header — integer seconds or an HTTP-date, mirroring the retry
/// policy's Retry-After parsing — and falls back to the preset default
/// (`DEFAULT_RATE_LIMIT_COOLDOWN_SECS`).
pub fn cooldown_for(
    class: QuotaClass,
    headers: &HeaderMap,
    _preset: FreeTierPreset,
) -> Option<Duration> {
    if class != QuotaClass::RateLimit {
        return None;
    }
    Some(
        retry_after_from_headers(headers)
            .unwrap_or_else(|| Duration::from_secs(DEFAULT_RATE_LIMIT_COOLDOWN_SECS)),
    )
}

/// Parse `Retry-After` (integer seconds or HTTP-date) from upstream
/// response headers; past HTTP-dates clamp to zero.
fn retry_after_from_headers(headers: &HeaderMap) -> Option<Duration> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())?
        .trim();
    if let Ok(secs) = raw.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    let when = chrono::DateTime::parse_from_rfc2822(raw).ok()?;
    let delta = when.with_timezone(&chrono::Utc) - chrono::Utc::now();
    match delta.to_std() {
        Ok(duration) => Some(duration),
        // HTTP-date already in the past: no wait, but still a
        // recognized hint (zero cooldown is not the preset default).
        Err(_) => Some(Duration::from_secs(0)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut map = HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                reqwest::header::HeaderName::from_static(name),
                value.parse().expect("header value"),
            );
        }
        map
    }

    const ALL_PRESETS: [FreeTierPreset; 5] = [
        FreeTierPreset::Kilo,
        FreeTierPreset::OrcaRouter,
        FreeTierPreset::CloudflareWorkersAi,
        FreeTierPreset::BazaarLink,
        FreeTierPreset::Kado,
    ];

    #[test]
    fn http_429_is_rate_limit_for_every_preset() {
        for preset in ALL_PRESETS {
            assert_eq!(
                classify(preset, 429, "anything", &HeaderMap::new()),
                QuotaClass::RateLimit,
                "preset {preset:?}"
            );
        }
    }

    #[test]
    fn kilo_rate_limit_exceeded_marker_is_rate_limit() {
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                400,
                r#"{"error_type": "rate_limit_exceeded"}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
        // Nested under `error.` and case-insensitive value.
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                400,
                r#"{"error": {"error_type": "Rate_Limit_Exceeded"}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
    }

    #[test]
    fn kilo_account_quota_marker_is_rate_limit() {
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                403,
                r#"{"error_type": "account_quota"}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                403,
                r#"{"error": {"error_type": "ACCOUNT_QUOTA"}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
    }

    #[test]
    fn kilo_429_with_should_retry_false_stays_rate_limit() {
        let headers = headers(&[("x-should-retry", "false")]);
        assert_eq!(
            classify(FreeTierPreset::Kilo, 429, "limited", &headers),
            QuotaClass::RateLimit
        );
    }

    #[test]
    fn orca_free_rate_limited_without_reason_is_rate_limit() {
        assert_eq!(
            classify(
                FreeTierPreset::OrcaRouter,
                429,
                r#"{"error": {"code": "free_rate_limited"}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
    }

    #[test]
    fn orca_free_rate_limited_with_rate_reason_is_rate_limit() {
        assert_eq!(
            classify(
                FreeTierPreset::OrcaRouter,
                429,
                r#"{"error": {"code": "free_rate_limited", "metadata": {"reason": "rate_limit"}}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::RateLimit
        );
    }

    #[test]
    fn orca_free_rate_limited_with_prompt_reason_is_prompt_cap() {
        for reason in ["prompt_too_long", "prompt_cap", "prompt_length"] {
            let body = format!(
                r#"{{"error": {{"code": "free_rate_limited", "metadata": {{"reason": "{reason}"}}}}}}"#
            );
            assert_eq!(
                classify(FreeTierPreset::OrcaRouter, 400, &body, &HeaderMap::new()),
                QuotaClass::PromptCap,
                "reason {reason}"
            );
        }
    }

    #[test]
    fn non_quota_4xx_is_other() {
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                400,
                r#"{"error": {"message": "bad request"}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::Other
        );
        assert_eq!(
            classify(
                FreeTierPreset::OrcaRouter,
                401,
                r#"{"error": {"code": "invalid_api_key"}}"#,
                &HeaderMap::new()
            ),
            QuotaClass::Other
        );
        // Non-JSON body.
        assert_eq!(
            classify(FreeTierPreset::Kilo, 400, "plain text", &HeaderMap::new()),
            QuotaClass::Other
        );
        // 5xx is never quota-class.
        assert_eq!(
            classify(
                FreeTierPreset::Kilo,
                500,
                r#"{"error_type": "rate_limit_exceeded"}"#,
                &HeaderMap::new()
            ),
            QuotaClass::Other
        );
        // API-token presets have no quota markers.
        assert_eq!(
            classify(
                FreeTierPreset::Kado,
                400,
                r#"{"error_type": "rate_limit_exceeded"}"#,
                &HeaderMap::new()
            ),
            QuotaClass::Other
        );
    }

    #[test]
    fn retry_after_integer_seconds_is_honored() {
        let headers = headers(&[("retry-after", "7")]);
        assert_eq!(
            cooldown_for(QuotaClass::RateLimit, &headers, FreeTierPreset::Kilo),
            Some(Duration::from_secs(7))
        );
    }

    #[test]
    fn retry_after_http_date_is_honored() {
        let future = chrono::Utc::now() + chrono::Duration::seconds(90);
        let http_date = future.format("%a, %d %b %Y %H:%M:%S GMT").to_string();
        let headers = headers(&[("retry-after", &http_date)]);
        let cooldown = cooldown_for(QuotaClass::RateLimit, &headers, FreeTierPreset::Kilo)
            .expect("HTTP-date hint recognized");
        // Room for the couple of seconds between formatting and parsing.
        assert!(
            (60..=90).contains(&cooldown.as_secs()),
            "parsed {cooldown:?}"
        );
    }

    #[test]
    fn preset_default_applies_without_retry_after() {
        for preset in [FreeTierPreset::Kilo, FreeTierPreset::OrcaRouter] {
            assert_eq!(
                cooldown_for(QuotaClass::RateLimit, &HeaderMap::new(), preset),
                Some(Duration::from_secs(DEFAULT_RATE_LIMIT_COOLDOWN_SECS)),
                "preset {preset:?}"
            );
        }
    }

    #[test]
    fn prompt_cap_and_other_yield_no_cooldown() {
        let headers = headers(&[("retry-after", "7")]);
        assert_eq!(
            cooldown_for(QuotaClass::PromptCap, &headers, FreeTierPreset::OrcaRouter),
            None
        );
        assert_eq!(
            cooldown_for(QuotaClass::Other, &headers, FreeTierPreset::Kilo),
            None
        );
    }
}
