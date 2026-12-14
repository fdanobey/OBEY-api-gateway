//! Integration-style tests for the config-resolved protection scanner and the
//! rule-gated lossy engines (`ultra` code-block thinning, `aggressive`
//! tool-result digests, `lite` system dedup), plus deadline partial results.

use super::config::{
    CompressionConfig, EffectiveCompressionConfig, TimeBudgetConfig, DEFAULT_PROTECTION_RULES,
};
use super::pipeline::{CompressionPipeline, CompressionPipelineResult, CompressionRequestMetadata};
use super::{CompressiblePayload, CompressionContext, CompressionLevel};
use crate::models::openai::OpenAIRequest;
use proptest::prelude::*;
use serde_json::{json, Value};

fn payload(messages: Value) -> CompressiblePayload {
    let request: OpenAIRequest =
        serde_json::from_value(json!({"model": "gpt-4o", "messages": messages}))
            .expect("test payload must deserialize");
    CompressiblePayload::from(request)
}

fn rules_without(excluded: &str) -> Vec<String> {
    DEFAULT_PROTECTION_RULES
        .iter()
        .filter(|rule| **rule != excluded)
        .map(|rule| (*rule).to_owned())
        .collect()
}

fn default_rules() -> Vec<String> {
    DEFAULT_PROTECTION_RULES
        .iter()
        .map(|rule| (*rule).to_owned())
        .collect()
}

fn pipeline_with_rules(rules: &[String]) -> CompressionPipeline {
    let mut config = CompressionConfig {
        enabled: true,
        time_budget_ms: TimeBudgetConfig {
            lite: 60_000,
            standard: 60_000,
            aggressive: 60_000,
            ultra: 60_000,
            rtk: 60_000,
            stacked: 60_000,
        },
        ..CompressionConfig::default()
    };
    config.protection_rules = rules.to_vec();
    CompressionPipeline::from_config(config)
}

fn effective(level: CompressionLevel) -> EffectiveCompressionConfig {
    EffectiveCompressionConfig {
        enabled: true,
        level,
        auto_threshold_tokens: 0,
        caveman_output: false,
    }
}

fn context() -> CompressionContext {
    CompressionContext {
        context_window: 0,
        target_token_budget: None,
        ..CompressionContext::new("gpt-4o", "configured-scanner-test")
    }
}

fn message_text(result: &CompressionPipelineResult, role: &str, position: usize) -> String {
    result
        .payload
        .messages
        .iter()
        .filter(|message| message.role == role)
        .nth(position)
        .and_then(|message| message.content.as_text())
        .unwrap_or_default()
        .to_owned()
}

fn large_code_block() -> String {
    let body = (0..60)
        .map(|line| format!("line {line}: value\n"))
        .collect::<String>();
    format!("before\n```rust\n{body}```\nafter")
}

fn large_tool_output() -> String {
    (0..8)
        .map(|line| format!("line {line}: {}", "output ".repeat(100)))
        .collect::<Vec<_>>()
        .join("\n")
}

fn tool_result_payload(output: &str) -> CompressiblePayload {
    payload(json!([
        {
            "role": "assistant",
            "content": "Please actually call lookup.",
            "tool_calls": [{
                "id": "call-1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}
            }]
        },
        {
            "role": "tool",
            "tool_call_id": "call-1",
            "name": "lookup",
            "content": output
        },
        {"role": "user", "content": "later zero"},
        {"role": "user", "content": "later one"},
        {"role": "user", "content": "later two"},
        {"role": "user", "content": "later three"},
        {"role": "user", "content": "later four"},
        {"role": "user", "content": "later five"}
    ]))
}

async fn compress(
    pipeline: &CompressionPipeline,
    payload: CompressiblePayload,
    level: CompressionLevel,
) -> CompressionPipelineResult {
    pipeline
        .compress_explicit(
            payload,
            context(),
            effective(level),
            CompressionRequestMetadata::default(),
        )
        .await
}

#[tokio::test]
async fn configured_scanner_ultra_with_default_rules_keeps_large_code_block_byte_identical() {
    let pipeline = pipeline_with_rules(&default_rules());
    let code = large_code_block();
    let result = compress(
        &pipeline,
        payload(json!([{"role": "user", "content": code}])),
        CompressionLevel::Ultra,
    )
    .await;

    assert!(!result.timed_out);
    assert!(!result.error);
    assert_eq!(message_text(&result, "user", 0), large_code_block());
    assert!(!result.strategies_applied.contains(&"code_block_thinning"));
}

#[tokio::test]
async fn configured_scanner_ultra_without_code_block_protection_thins_large_block() {
    let pipeline = pipeline_with_rules(&rules_without("code_blocks"));
    let code = large_code_block();
    let result = compress(
        &pipeline,
        payload(json!([{"role": "user", "content": code}])),
        CompressionLevel::Ultra,
    )
    .await;

    assert!(!result.timed_out);
    assert!(!result.error);
    let output = message_text(&result, "user", 0);
    assert_ne!(output, code);
    assert!(output.contains("lines omitted"), "thinned output: {output}");
    assert!(result
        .strategies_applied
        .contains(&"code_block_thinning"));
}

#[tokio::test]
async fn configured_scanner_aggressive_with_default_rules_keeps_tool_result_byte_identical() {
    let pipeline = pipeline_with_rules(&default_rules());
    let output = large_tool_output();
    let result = compress(
        &pipeline,
        tool_result_payload(&output),
        CompressionLevel::Aggressive,
    )
    .await;

    assert!(!result.timed_out);
    assert!(!result.error);
    assert_eq!(message_text(&result, "tool", 0), output);
    assert!(!result.strategies_applied.contains(&"tool_result_digest"));
}

#[tokio::test]
async fn configured_scanner_aggressive_without_structured_output_protection_digests_tool_result() {
    let pipeline = pipeline_with_rules(&rules_without("structured_tool_output"));
    let output = large_tool_output();
    let result = compress(
        &pipeline,
        tool_result_payload(&output),
        CompressionLevel::Aggressive,
    )
    .await;

    assert!(!result.timed_out);
    assert!(!result.error);
    let digest = message_text(&result, "tool", 0);
    assert_ne!(digest, output);
    assert!(
        digest.starts_with("[tool result digest]"),
        "digest output: {digest}"
    );
    assert!(result.strategies_applied.contains(&"tool_result_digest"));
}

#[tokio::test]
async fn configured_scanner_lite_drops_unnamed_duplicate_system_message_and_keeps_named() {
    let pipeline = pipeline_with_rules(&default_rules());
    let result = compress(
        &pipeline,
        payload(json!([
            {"role": "system", "content": "Keep this policy."},
            {"role": "user", "content": "Question"},
            {"role": "system", "content": "Keep this policy."},
            {"role": "system", "content": "Keep this policy.", "name": "named", "vendor": {"kept": true}}
        ])),
        CompressionLevel::Lite,
    )
    .await;

    assert!(!result.timed_out);
    assert!(!result.error);
    assert!(result.strategies_applied.contains(&"system_dedup"));
    let system_messages = &result
        .payload
        .messages
        .iter()
        .filter(|message| message.role == "system")
        .collect::<Vec<_>>();
    assert_eq!(system_messages.len(), 2, "unnamed duplicate must be dropped");
    let named = system_messages
        .iter()
        .find(|message| message.extra.get("name").is_some())
        .expect("named duplicate system message must survive");
    assert_eq!(named.extra.get("name"), Some(&json!("named")));
    assert_eq!(named.extra.get("vendor"), Some(&json!({"kept": true})));
}

#[tokio::test]
async fn hot_reload_rule_visibility_changes_behavior_for_the_same_input() {
    let code = large_code_block();
    let config_a = CompressionConfig {
        enabled: true,
        time_budget_ms: TimeBudgetConfig {
            lite: 60_000,
            standard: 60_000,
            aggressive: 60_000,
            ultra: 60_000,
            rtk: 60_000,
            stacked: 60_000,
        },
        ..CompressionConfig::default()
    };
    let pipeline_a = CompressionPipeline::from_config(config_a);
    let output_a = message_text(
        &compress(
            &pipeline_a,
            payload(json!([{"role": "user", "content": code}])),
            CompressionLevel::Ultra,
        )
        .await,
        "user",
        0,
    );

    let mut config_b = CompressionConfig {
        enabled: true,
        time_budget_ms: TimeBudgetConfig {
            lite: 60_000,
            standard: 60_000,
            aggressive: 60_000,
            ultra: 60_000,
            rtk: 60_000,
            stacked: 60_000,
        },
        ..CompressionConfig::default()
    };
    config_b.protection_rules = rules_without("code_blocks");
    let pipeline_b = CompressionPipeline::from_config(config_b);
    let result_b = compress(
        &pipeline_b,
        payload(json!([{"role": "user", "content": code}])),
        CompressionLevel::Ultra,
    )
    .await;
    let output_b = message_text(&result_b, "user", 0);

    assert_eq!(output_a, code, "default rules must protect the block");
    assert_ne!(output_b, code, "removing code_blocks must enable thinning");
    assert!(result_b
        .strategies_applied
        .contains(&"code_block_thinning"));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn property_ultra_with_default_rules_never_alters_fenced_code_block_interiors(
        prefix in "[a-z ]{0,40}",
        first_line in "[a-z][a-z0-9_]{0,24}",
        middle_lines in prop::collection::vec("[a-z][a-z0-9_]{0,24}", 0..80),
        last_line in "[a-z][a-z0-9_]{0,24}",
        suffix in "[a-z ]{0,40}",
    ) {
        let mut body = format!("{first_line}\n");
        for line in &middle_lines {
            body.push_str(line);
            body.push('\n');
        }
        body.push_str(&last_line);
        let fenced = format!("{prefix}```rust\n{body}```{suffix}");

        let pipeline = pipeline_with_rules(&default_rules());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .expect("property-test runtime must build");
        let result = runtime.block_on(compress(
            &pipeline,
            payload(json!([{"role": "user", "content": fenced.clone()}])),
            CompressionLevel::Ultra,
        ));

        prop_assert!(!result.timed_out);
        prop_assert!(!result.error);
        prop_assert!(!result.strategies_applied.contains(&"code_block_thinning"));
        let output = message_text(&result, "user", 0);
        prop_assert!(
            output.contains(&body),
            "fenced interior changed from {:?} to {:?}",
            body,
            output
        );
    }
}
