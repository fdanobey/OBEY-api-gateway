# Persistent Memory Remediation — Status Ledger

Authoritative tracker for the memory remediation task
(`.agents/tasks/memory-remediation-2026-12-09/TASK.md`). The coordinating
agent owns this file. Every implementing step updates only the entries it is
assigned, in the same commit as the code change.

- Branch: `memory-remediation` (worktree `.worktrees/memory-remediation`), base `development` @ `6aa4bf16b7dd2932b65ab962680812a1f01a236a`.
- Plan: `.agents/tasks/memory-remediation-2026-12-09/plan.md` (task queue T1–T10 = FEAT-001–FEAT-010).
- Baseline (6aa4bf1, `baseline.md`): `cargo check -p ai-gateway --all-targets` with `RUSTFLAGS=-D warnings` clean; `cargo test -p ai-gateway` 5234 passed / 0 failed / 23 ignored; `cargo test -p ai-gateway --lib memory` 267 passed / 0 failed / 1 ignored.
- Guardrail remediation (commit 6aa4bf1) is finished; guardrail code is stable existing code. No external process owns files in this worktree.
- Line numbers below are from 6aa4bf1 and are approximate; symbols are authoritative.

## Status vocabulary (TASK §6)

`Pending` · `In progress` · `Implemented; verification incomplete` · `Fixed and verified` · `Already correct; verified with evidence` · `Disproven or not applicable; supported by evidence` · `Blocked; unresolved`.
Blocked and verification-incomplete items remain outstanding.

## Entry format

Heading: `ID · Severity · title`. Fields: Reported (original reported behavior), Assessment (current-code assessment, Wave 1), Files/symbols, Decision (TASK §3), Depends on, Assigned, Status, Remediation, Acceptance, then Changes · Tests · Verification · Blockers (filled by the implementing step).
Parent entries (F1–F25) roll up their children: a parent closes only when every child is closed.

## Checkpoint

| Date | Step | State |
|---|---|---|
| 2026-12-09 | Wave 1 discovery (planner) | Ledger created; every finding re-verified against 6aa4bf1; all items Pending except where marked Already correct. |
| 2026-12-10 | FEAT-003 (sensitive-content protection) | F1.1–F1.11 Fixed and verified; F1 parent Implemented; verification incomplete until FEAT-010 documents protection and the sensitive-storage choice (D02). |
| 2026-12-10 | FEAT-004 (namespace isolation, project detection) | F4.1–F4.4, F12, F12.1–F12.7 Fixed and verified; F4.7 re-verified (Already correct); F4.5 In progress (admin form done, wiki → FEAT-010); F4 parent In progress (F4.5 wiki, F4.6 → FEAT-007, F4.8 → FEAT-010). |
| 2026-12-10 | FEAT-005 (new-turn extraction, routing, bounded queue) | F3.1–F3.3, F3.5–F3.7, F6.1–F6.8, F13.3, F14.1, F14.8 Fixed and verified; F3 and F6 parents Implemented; verification incomplete until FEAT-010 documents the extraction semantics, routing and queue (D10/D12); F14 parent In progress (F14.2/F14.3/F14.5 → FEAT-008, F14.6 → FEAT-006, F14.7 → FEAT-007). |
| 2026-12-10 | FEAT-006 (retrieval bounds, relevance, aging, decay) | F9.1–F9.5, F10, F10.1–F10.4, F11.1–F11.4, F11.6, F14.6 Fixed and verified; F11.5 In progress (code comments done, wiki → FEAT-010); F9 and F11 parents Implemented; verification incomplete until FEAT-010 documents the query-limit precedence and the ranking/decay/capacity policies (D07/D12); F14 parent In progress (F14.2/F14.3/F14.5 → FEAT-008, F14.7 → FEAT-007). |
| 2026-12-10 | FEAT-007 (namespace-filtered, authenticated Qdrant, URL handling) | F7.1–F7.3, F7.5, F17, F17.1–F17.5, F23.1, F23.3, F2.7, F4.6, F14.7 Fixed and verified; F2 parent Fixed and verified; F7.4 Implemented; verification incomplete (live `#[ignore]` Qdrant test not run: no Qdrant, Docker daemon down); F7 parent Implemented; verification incomplete (F7.4); F23.2 and F23 parent Implemented; verification incomplete until the wiki documents endpoint/port behavior (D07, FEAT-010); F14 parent In progress (F14.2/F14.3/F14.5 → FEAT-008). |
| 2026-12-10 | FEAT-008 (vector lifecycle sync, recovery, bounded retries) | F14.2, F14.3, F14.5, F16.1–F16.5, F16.7, F16.8, F18.1–F18.5, F19.1–F19.6 Fixed and verified; F14 parent Fixed and verified; F16.6 Implemented; verification incomplete (live `#[ignore]` Qdrant scroll not run: no Qdrant, Docker daemon down); F16, F18, F19 parents Implemented; verification incomplete until F16.6 runs live and FEAT-010 documents retry, recovery and reconciliation (D07/D12). |
| 2026-12-10 | FEAT-009 (Responses API and front-door parity, protocol-safe feedback) | F5 and F5.1–F5.8, F22.1, F22.2, F22.4, F22.5, F22.7 Fixed and verified; F22.6 and F22.8 In progress (kept and tested, wiki → FEAT-010 D08); F22 parent In progress (F22.3 → FEAT-010). |
| 2026-12-10 | FEAT-010 (documentation and executable doc checks) | D01–D12, F8 and F8.1–F8.3, F4.5, F4.8, F11.5, F15.4, F22.3, F22.6, F22.8, F23.2, F25.2 Fixed and verified; parents closed by the docs: F1, F3, F4, F6, F9, F11, F15, F18, F19, F20, F22, F23, F25 Fixed and verified. Still outstanding: F7/F7.4 and F16/F16.6 (live `#[ignore]` Qdrant test not run), F13 parent (all children Fixed and verified; parent status left for the convergence step). |
| 2026-12-10 | Integration pass 1 (cross-FEAT verification) | Full suite 5439 passed / 0 failed / 25 ignored (baseline 5234 / 0 / 23) after a test-only fix of the pre-existing flaky guardrail proptest `prop_guardrail_config_validation_iff`; `--ignored` latency gates 22 passed / 0 failed; F13 parent Fixed and verified. Still outstanding: F7/F7.4 and F16/F16.6 (live Qdrant test not run: `QDRANT_TEST_URL` unset, Docker daemon not running). See "Integration verification". |
| 2026-12-10 | Integration pass 2 (review findings R1–R7, `verdict.json` iteration 1) | R1: live Qdrant test run against `qdrant/qdrant` 1.16.1 (Docker) and passed; F7, F7.4, F16, F16.6 Fixed and verified. R2: Responses extraction snapshot retaken after pre-call (F5.3, F5.4, F1.9). R3: reconciliation deletes orphans only in namespaces this store has held (F16.6, F16.7). R4: wiki reconciliation text corrected (F16.6, D07). R5: consolidation checks its batch snapshot in the write transaction (F3.6). R6: hashes recomputed when `user_version` < 5, downgrade documented (F13.2). R7: exact-cache limitation corrected (D12). Full suite 5443 / 0 / 25. No entry remains outstanding. |
| 2026-12-10 | Final validation (review iteration 2 APPROVED, `verdict.json`) | On `002a79d`: `-D warnings` check clean; full suite 5443 / 0 / 25 (baseline 5234 / 0 / 23). Ledger reconciled: 185 IDs closed (183 Fixed and verified, 2 Already correct; verified with evidence). Two minor review observations of iteration 2 stay open without reopening an ID (see "Final validation"). No code change. |

## Integration verification

Integration pass 1 (2026-12-10), run from the worktree on top of `32bf6af` plus this pass's commit, one command at a time:

1. `$env:RUSTFLAGS="-D warnings"; cargo check -p ai-gateway --all-targets; Remove-Item Env:RUSTFLAGS` → 0 warnings, 0 errors (run before and after the fix below).
2. `cargo test -p ai-gateway` (first run) → lib 4578 passed / 1 failed / 5 ignored; cargo stopped after the lib binary. Failure: `config::validation::property_tests::prop_guardrail_config_validation_iff`, minimal input = one valid pipeline plus a `virtual_keys` binding → `GuardrailVirtualKeyBindingIneffective{target: "t0", mode: "disabled"}`.
   - Cause: pre-existing at base 6aa4bf1 and unrelated to memory (neither the guardrail rule nor the test changed since 6aa4bf1; `development` has no fix). The generator emits binding targets (`t0`..`t3`) that the later target rules reject: virtual-key bindings need enforcement other than `disabled`, model-group targets must exist, route targets must be known routes. A random run fails only when a case has no other defect, so the baseline run passed by chance. Proptest saved the case to `proptest-regressions/config/validation.txt`, so it would now fail on every run.
   - Fix (test only, no product change): the generated config sets `virtual_keys.enforcement: optional` and adds model groups `t0`..`t3`; route bindings use `KNOWN_GUARDRAIL_ROUTES`. Assertions unchanged; the saved regression seed is kept and passes. `cargo test -p ai-gateway --lib config::validation::property_tests` → 166 passed.
3. `cargo test -p ai-gateway --no-fail-fast` → **5439 passed / 0 failed / 25 ignored** (baseline 5234 / 0 / 23): lib 4579/0/5 (baseline 4424/0/3), main 3/0/0, github_copilot_admin 6/0/0, github_copilot_dispatch 10/0/0, github_copilot_oauth_login 9/0/0, suite 832/0/19 (baseline 782/0/19), doc-tests 0/0/1. The two new ignored tests are `memory::store::tests::duplicate_lookup_timing_100k` and `memory::vector::tests::live_qdrant_filters_by_namespace_and_indexes_the_payload`.
4. `cargo test -p ai-gateway --no-fail-fast -- --ignored --skip live_qdrant_filters_by_namespace_and_indexes_the_payload --skip semantic_live_qdrant_query_path` → lib 4 passed (`memory::store::tests::duplicate_lookup_timing_100k`, `memory::consolidation::tests::wall_time_reduces_with_bounded_parallelism`, both `device_flow` cadence tests); suite 18 passed (all `performance::` gates, `guardrail_timing::` ×3, `guardrail_indirect_injection::unicode_stego_provider_100k_chars_under_5ms`, `jev_performance::`, `decisions_front_door::mean_gateway_overhead_under_budget`, `failover_effectiveness::failover_effectiveness_overhead_median_under_10ms`); 0 failed. The doc-test binary reports 1 failed: the `ignore` code block in `virtual_keys/admin.rs` `routes` (line 59) is illustrative and does not compile when forced by `--ignored`. It is pre-existing (file unchanged since 6aa4bf1, baseline counts it as the 1 ignored doc-test) and is not a latency gate.
   - Skipped: `memory::vector::tests::live_qdrant_filters_by_namespace_and_indexes_the_payload` (needs `QDRANT_TEST_URL`, unset) and `guardrail_semantic::semantic_live_qdrant_query_path` (live Qdrant plus embedding endpoint). No Qdrant listens on 127.0.0.1:6334 and the Docker daemon is not running, so F7.4 and F16.6 stay "Implemented; verification incomplete".
5. Cross-FEAT handoffs re-checked in code: extraction writes use `store_entry_checked` (FEAT-001 → FEAT-005); `build_retrieval_query` runs inside `preprocess_memory_request`, which every front door including Responses calls (FEAT-006 → FEAT-009); namespace deletes use `namespace_delete_filter` with `MatchValue::Keyword` and reconciliation requeues points lacking the namespace payload (FEAT-007 → FEAT-008).

Integration pass 2 (2026-12-10), fixing review findings R1–R7 of `verdict.json` iteration 1 (review `2026-12-10-075833-review.md`), run from the worktree one command at a time:

- R1 (F7, F7.4, F16, F16.6): Docker Desktop started; `docker run -d --rm --name obey-memory-qdrant-test -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 qdrant/qdrant:latest` (Qdrant 1.16.1). `$env:QDRANT_TEST_URL="http://localhost:6334"; cargo test -p ai-gateway --lib memory::vector::tests::live_qdrant -- --ignored` → 1 passed / 0 failed on `9b544e6`, then 1 passed / 0 failed with the test extended to cover index creation on a collection without the index.
- R2 (F5.3, F5.4, F1.9): `retake_extraction_snapshot` in `gateway/handlers.rs` rebuilds `MemoryRequestContext.extraction_messages` and `new_turn_start` from the post-pre-call request with the recalled block removed, on both `/v1/responses` arms. Test `memory_remediation::responses_extraction_stores_and_sends_the_pre_call_redacted_text`.
- R3 (F16.6, F16.7): `reconcile` deletes an orphan point only when its `namespace` payload is a namespace this store has held (`MemoryStore::known_namespaces`: `memories`, `memory_namespaces`, `memory_namespace_generations`). Test `memory::vector_worker::tests::reconcile_keeps_points_of_namespaces_this_store_never_held`; wiki documents that one memory database owns a collection.
- R4 (F16.6, D07): wiki reconciliation text corrected to what the pass does (no existence check of indexed rows).
- R5 (F3.6): consolidation writes through `create_merged_entry_if_sources_unchanged` / `mark_superseded_if_unchanged`, which compare the batch snapshot (content, type, active) inside the write transaction; stale decisions are skipped and counted in `ConsolidationCounts.stale_decisions`. Test `memory::consolidation::tests::admin_edits_during_the_provider_call_make_its_decisions_stale`.
- R6 (F13.2): `initialize_schema` recomputes every `content_hash` when the opened `user_version` is below 5. Test `memory::store::tests::reupgrade_after_an_older_binary_recomputes_stale_hashes`; wiki Storage documents downgrade and re-upgrade.
- R7 (D12): wiki exact-cache limitation corrected (shared across callers unless a guardrail engine scopes it per virtual key).

Commands and results:

1. `cargo test -p ai-gateway --lib memory` → 416 passed / 0 failed / 3 ignored.
2. `cargo test -p ai-gateway --test suite memory_` → 72 passed / 0 failed.
3. `cargo test -p ai-gateway --no-fail-fast` → **5443 passed / 0 failed / 25 ignored** (baseline 5234 / 0 / 23; pass 1 5439 / 0 / 25): lib 4582/0/5, main 3/0/0, github_copilot_admin 6/0/0, github_copilot_dispatch 10/0/0, github_copilot_oauth_login 9/0/0, suite 833/0/19, doc-tests 0/0/1. The 4 new tests are the ones named under R2, R3, R5 and R6.
4. `$env:RUSTFLAGS="-D warnings"; cargo check -p ai-gateway --all-targets; Remove-Item Env:RUSTFLAGS` → 0 warnings, 0 errors.
5. `$env:QDRANT_TEST_URL="http://localhost:6334"; cargo test -p ai-gateway --no-fail-fast -- --ignored --skip semantic_live_qdrant_query_path` → lib 5 passed (`memory::vector::tests::live_qdrant_filters_by_namespace_and_indexes_the_payload`, `memory::store::tests::duplicate_lookup_timing_100k`, `memory::consolidation::tests::wall_time_reduces_with_bounded_parallelism`, both `device_flow` cadence tests); suite 18 passed (all `performance::` gates incl. `consolidation_wall_time_reduces_at_concurrency_four`, `guardrail_timing::` ×3, `guardrail_indirect_injection::unicode_stego_provider_100k_chars_under_5ms`, `jev_performance::`, `decisions_front_door::mean_gateway_overhead_under_budget`, `failover_effectiveness::failover_effectiveness_overhead_median_under_10ms`); 0 failed. The doc-test binary again reports the pre-existing illustrative `ignore` block in `virtual_keys/admin.rs` (line 59) as failed when forced; it is not a latency gate and is unchanged since 6aa4bf1.
   - Skipped: `guardrail_semantic::semantic_live_qdrant_query_path` (guardrail semantic provider, outside memory scope; needs a seeded live collection and embedding setup).

Final validation (2026-12-10), after review iteration 2 (`verdict.json`: APPROVED, review `2026-12-10-084648-review.md`), run from the worktree on `002a79d` with a clean working tree:

1. `$env:RUSTFLAGS="-D warnings"; cargo check -p ai-gateway --all-targets` → `Finished`, 0 warnings, 0 errors.
2. `Remove-Item Env:RUSTFLAGS; cargo test -p ai-gateway` → **5443 passed / 0 failed / 25 ignored** (baseline 5234 / 0 / 23): lib 4582/0/5, main 3/0/0, github_copilot_admin 6/0/0, github_copilot_dispatch 10/0/0, github_copilot_oauth_login 9/0/0, suite 833/0/19, doc-tests 0/0/1. Same counts as integration pass 2; no new failure.
3. Ledger: every entry carries a closing status. No entry is Pending, In progress, Implemented; verification incomplete, or Blocked.

Open review observations of iteration 2 (minor; the reviewer approved and kept every ID closed):

- Iteration 2 R1 (relates to F5.2, F5.3, F1.9): `retake_extraction_snapshot` (`gateway/handlers.rs`) has no unit test, and its Codex-arm call site has no coverage; only the non-Codex arm is tested (`memory_remediation::responses_extraction_stores_and_sends_the_pre_call_redacted_text`). Minimum action: a unit test on the helper with a redacted recalled block and redacted user text, asserting the block is excluded, the redacted text is kept and `new_turn_start` is correct.
- Iteration 2 R2 (relates to F3.6): `ConsolidationCounts.stale_decisions` is reported only by `GET /admin/memory/consolidation/status` and the pass log. Minimum action: add it to the `/admin/memory/stats` last-pass summary and the admin panel tooltip, add an `obey_memory_consolidation_stale_decisions_total` counter, and list it in the wiki metrics line.

## Summary counts

Wave 1: 185 tracked IDs: 25 findings (F1–F25), 148 subfindings, 12 documentation items (D01–D12). Already correct with evidence: F4.7, F4.9. Everything else: Pending.

Final (`002a79d`): 185 of 185 closed. 183 Fixed and verified; 2 Already correct; verified with evidence (F4.7, F4.9); 0 Disproven; 0 outstanding.

---

## F1 · Critical · Sensitive-content protection misses documented PII

### F1 · Critical · Parent
- Reported: Wiki promises email/phone/SSN/card rejection; gateway passes `pii_provider: None`; only 4 built-in secret patterns plus custom patterns.
- Assessment: Confirmed. Children F1.1–F1.11. Three new defects found in Wave 1 (F1.6 reload, F1.7 validation, F1.8 raw-content log, F1.11 provider timeout).
- Files/symbols: `memory/sensitive.rs` `SECRET_PATTERNS`, `SensitiveContentScanner`; `memory/mod.rs` `MemorySystem::new_with_vector`, `reload`; `gateway/mod.rs` `build_memory_system`, `apply_runtime_config_update`; `memory/extractor.rs` `store_candidates`.
- Decision: §3.1, §3.2, §3.3 · Depends on: F2/F20/F21 lifecycle wiring (FEAT-002) · Assigned: FEAT-003 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F1 criteria; all children closed.
- Changes: F1.1–F1.11 (FEAT-003 commit); FEAT-010 wiki "Sensitive-Content Protection" (D02): categories, custom patterns, provider selection, failure policy, `allow_sensitive_storage`, best-effort caveat and limitations. · Tests: see children; FEAT-010 `memory_docs_examples::every_wiki_memory_yaml_example_parses_and_validates` validates the wiki's `pii_provider` + presidio example as a full `Config`. · Verification: every child Fixed and verified (FEAT-003); wiki text checked against `sensitive.rs` `BUILTIN_DETECTORS`, `config.rs` `select_pii_provider`, `gateway/mod.rs` `resolve_memory_pii_provider` (FEAT-010). · Blockers: —

### F1.1 · Critical · Built-in detection lacks email, phone, SSN, payment card
- Reported: Documented PII categories are persistable under defaults.
- Assessment: Confirmed. `SECRET_PATTERNS` holds only `openai_key`, `aws_access_key`, `bearer_token`, `url_password`.
- Files/symbols: `memory/sensitive.rs` `SECRET_PATTERNS`, `scan_with_options`.
- Decision: §3.1 · Depends on: — · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Add bounded, context-aware built-in detectors: email, phone (E.164 and NANP-style with separators, minimum digit count), US SSN (area/group/serial validity rules), payment card (13–19 digits with separators, Luhn checksum). Return metadata only.
- Acceptance: Synthetic positives detected; near-miss negatives (version strings, dates, order numbers, Luhn-invalid digit runs) not flagged; no matched values in results or logs.
- Changes: `memory/sensitive.rs` `BUILTIN_DETECTORS` with `SensitiveCategory::{Email, Phone, NationalId, PaymentCard}` (plus the secret categories of F1.2): email; phone = E.164 (`+`, 10–15 digits) or formatted NANP `NXX-NXX-XXXX` (validator 10–15 digits); SSN dashed or spaced with area ≠ 000/666/9xx, group ≠ 00, serial ≠ 0000, plain 9 digits only within 24 characters after "ssn"/"social security"; payment card = 13–19 digits with optional single space/dash separators, Luhn-valid, not all one digit. Overlapping matches count once (priority order), so a URL credential is not also counted as an email. `SensitiveScanResult.categories` carries categories only.
- Tests: `memory::sensitive::tests::each_category_detects_synthetic_values`, `near_miss_values_are_not_flagged` (dates, semantic versions, times, Luhn-invalid runs, plain order/room numbers, reserved SSN ranges, all-zero card, IPv4, UUID, `user@localhost`, `lodash@4.17.21`), `detects_each_builtin_without_returning_values` (unchanged).
- Verification: `cargo test -p ai-gateway --lib memory` → 303 passed, 0 failed, 2 ignored. · Blockers: —

### F1.2 · Critical · Modern secret formats missed
- Reported: `sk-proj-`, `sk-ant-`, `ghp_` keys not detected.
- Assessment: Confirmed. `\bsk-[A-Za-z0-9]{20,}\b` fails on the hyphen in `sk-proj-…`/`sk-ant-…`; no GitHub token pattern.
- Files/symbols: `memory/sensitive.rs` `SECRET_PATTERNS`.
- Decision: §3.1 · Depends on: — · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Patterns for OpenAI project/service keys (`sk-proj-`, `sk-svcacct-`, `sk-admin-`), Anthropic (`sk-ant-`), GitHub (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`), keeping legacy patterns.
- Acceptance: Each format detected in synthetic tests; legacy formats still detected.
- Changes: `memory/sensitive.rs` built-in `ApiKey` detectors `sk-(proj|svcacct|admin)-[A-Za-z0-9_-]{20,}`, `sk-ant-[A-Za-z0-9_-]{20,}`, legacy `sk-[A-Za-z0-9]{20,}`, `(AKIA|ASIA)[A-Z0-9]{16}`, `AIza[0-9A-Za-z_-]{35}`; `AccessToken` detectors `gh[pousr]_[A-Za-z0-9]{36}`, `github_pat_[A-Za-z0-9_]{22,}`, `xox[abpors]-[A-Za-z0-9-]{10,}`, bearer; `UrlCredential` URL password (kept).
- Tests: `memory::sensitive::tests::each_category_detects_synthetic_values` (every format above), `memory::property_tests::property_sensitive_builtins_reject` and `detects_each_builtin_without_returning_values` (legacy formats, unchanged).
- Verification: `cargo test -p ai-gateway --lib memory` → 303 passed, 0 failed, 2 ignored. · Blockers: —

### F1.3 · Critical · Gateway never wires a PII provider
- Reported: `pii_provider: None` at memory initialization.
- Assessment: Confirmed in both `build_memory_system` (startup) and the `(None, Some(config))` arm of `apply_runtime_config_update` (reload).
- Files/symbols: `gateway/mod.rs` `build_memory_system`, `apply_runtime_config_update`; `guardrail/factory.rs` `build_registry`.
- Decision: §3.2 · Depends on: F21.2 (central build path) · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Resolve the memory PII provider from `guardrails.providers` through the existing `build_registry` / `GuardrailProvider` abstraction; pass it at startup and on every reload.
- Acceptance: A configured mock PII provider is invoked on memory writes (integration test counts calls).
- Changes: `guardrail/factory.rs` `build_provider_by_name` (wraps the private `build_provider`, same outbound-fetch guard). `gateway/mod.rs` `resolve_memory_pii_provider(&Config) -> Result<SensitiveProtection, String>` and `install_memory_pii_protection`, used by `build_memory_runtime` (startup and reload-enable; failure keeps memory off and is logged) and by the precheck/apply memory arm. `MemorySystem::set_pii_provider(SensitiveProtection)`.
- Tests: `memory_remediation::configured_pii_provider_is_invoked_and_its_findings_reject_admin_writes` (guardrails `custom_http` on wiremock selected via `memory.pii_provider`: 400 `sensitive_content`, exactly 1 provider call; a built-in email match is rejected without a provider call), `guardrail::factory::tests::build_provider_by_name_builds_only_the_named_provider`.
- Verification: `cargo test -p ai-gateway --test suite memory_remediation::` → 28 passed; `cargo test -p ai-gateway --lib guardrail::factory` → 8 passed; `cargo test -p ai-gateway --test suite guardrail_` → 60 passed, 5 ignored (guardrail suites unchanged). · Blockers: —

### F1.4 · Critical · No deterministic provider selection
- Reported: Selection rules undefined.
- Assessment: Confirmed. `MemoryConfig` has no provider reference.
- Files/symbols: `memory/config.rs` `MemoryConfig`; `config/validation.rs` memory block.
- Decision: §3.2 · Depends on: — · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: `memory.pii_provider` (explicit guardrail provider name; eligible types `presidio`, `regex`, `custom_http`; others rejected by validation). When unset: exactly one `presidio` provider → auto-selected; zero → none; more than one → none selected, status `ambiguous`, warning logged. Validation errors for unknown names and ineligible types.
- Acceptance: Tests for none, one eligible, multiple, explicit, invalid name, ineligible type.
- Changes: `memory/config.rs` `MemoryConfig.pii_provider: Option<String>` (blank = unset), `select_pii_provider(&MemoryConfig, Option<&GuardrailConfig>) -> PiiProviderChoice::{None, Explicit, Automatic, Ambiguous, Invalid}`; `config/validation.rs` reports `Invalid` as field `memory.pii_provider`; the reload precheck rejects resolution or build failures with 400 `invalid_configuration` field `memory.pii_provider`; ambiguity logs a warning on install and shows `selection_status: ambiguous`.
- Tests: `memory::config::tests::pii_provider_selection_is_deterministic` (none, regex only, one presidio, two presidio = ambiguous, explicit presidio and custom_http, blank name), `unknown_and_ineligible_pii_providers_are_invalid`, `config::validation::tests::memory_pii_provider_reference_is_validated` (unknown, ineligible, ambiguous = no error, explicit), `memory_remediation::invalid_patterns_and_provider_references_are_rejected_by_field`.
- Verification: `cargo test -p ai-gateway --lib config::validation` → 165 passed; `--lib memory` → 303 passed / 2 ignored; `--test suite memory_remediation::` → 28 passed. · Blockers: —

### F1.5 · Critical · Required-provider failure policy
- Reported: Writes must fail closed when a required provider cannot inspect.
- Assessment: Partially correct. `PiiProviderFailurePolicy::Surface` (default) already returns an error and admin/extraction/consolidation paths abort the write; there is no configuration to mark a provider optional and no distinction in metrics.
- Files/symbols: `memory/sensitive.rs` `PiiProviderFailurePolicy`; `memory/config.rs`.
- Decision: §3.3 · Depends on: F1.4 · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: `memory.pii_provider_failure_policy: fail_closed (default) | fail_open`. Fail-closed rejects the write with a content-safe reason and a metric; primary inference unaffected. Fail-open applies only when explicitly configured; never silently substitutes built-ins for a required provider.
- Acceptance: Outage/timeout/malformed-response tests: write rejected, chat request still 200, no row/FTS/vector record created.
- Changes: `memory/config.rs` `PiiProviderFailureMode::{FailClosed (default), FailOpen}` (`fail_closed`/`fail_open`), carried by `ResolvedPiiProvider.failure_policy`; `SensitiveScanOptions.pii_failure_policy` and `PiiProviderFailurePolicy` removed. fail_closed → `SensitiveScanError::PiiProvider` (provider type + kind only): admin create/edit answer 500 `server_error`, extraction stops the batch and counts `ExtractionCounts.inspection_failures`, a consolidation merge is rejected. fail_open → no provider finding plus a content-free warning. Both count `obey_memory_pii_inspection_failures_total{policy}` (`memory/metrics.rs`). Built-in and custom detection always run; no provider configured is not an outage.
- Tests: `memory::sensitive::tests::provider_failures_are_sanitized_and_fail_closed_by_default`, `fail_open_continues_without_a_provider_finding`, `memory::extractor::tests::fail_closed_inspection_failure_stops_the_batch_without_writing`; integration `memory_remediation::pii_provider_outage_fails_closed_without_storing` (HTTP 500: no row, no FTS hit, metric 1), `pii_provider_malformed_response_fails_closed_without_storing`, `pii_provider_timeout_fails_closed_without_storing`, `chat_succeeds_while_a_provider_outage_skips_explicit_memory` (chat 200, 1 provider call, 0 rows), `fail_open_stores_when_the_provider_is_down` (201, built-ins still reject a card).
- Verification: `--lib memory` → 303 passed / 2 ignored; `--test suite memory_remediation::` → 28 passed. Nothing is stored, so no vector record or retry state exists (write-path tests in F1.9 check the tier). · Blockers: —

### F1.6 · High · Hot reload ignores sensitive-protection changes (new)
- Reported: (Wave 1) not in review.
- Assessment: Confirmed. `MemorySystem::reload` never rebuilds the scanner; `custom_sensitive_patterns` changes apply only after restart.
- Files/symbols: `memory/mod.rs` `MemorySystem::reload`, `sensitive_scanner`; `memory/extractor.rs` `MemoryExtractor.sensitive_scanner`; `memory/mod.rs` `MemoryConsolidationRunner`.
- Decision: §3.2, §3.11 · Depends on: F20 precheck · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Make the scanner hot-swappable (shared `Arc<SensitiveContentScanner>` with an internal swappable snapshot) and replace it atomically on reload.
- Acceptance: Reload adding a custom pattern rejects matching content on the next write without restart.
- Changes: `SensitiveContentScanner { state: std::sync::RwLock<Arc<ScannerState>> }` (compiled custom patterns + `SensitiveProtection`), `replace_custom_patterns` (an invalid list keeps the previous patterns), `set_pii_provider`; scans clone the `Arc` and hold no lock across `.await`. `MemorySystem::reload` replaces the patterns before mutating anything; `apply_checked_runtime_config_update` installs the provider its own precheck resolved on every successful reload, also when only `guardrails` changed.
- Tests: `memory::sensitive::tests::replaced_custom_patterns_apply_to_the_next_scan`, `set_pii_provider_swaps_the_provider_and_summary`; integration `memory_remediation::patch_adding_a_custom_pattern_rejects_the_next_write_without_restart`, `reload_switches_the_pii_provider_without_restart` (PATCH `pii_provider`, then a guardrails-only file reload rebinds to a second wiremock server; same `MemorySystem` Arc throughout).
- Verification: `--lib memory` → 303 passed / 2 ignored; `--test suite memory_remediation::` → 28 passed; `--lib gateway::` → 205 passed. · Blockers: —

### F1.7 · High · Custom patterns not validated by config validation (new)
- Reported: (Wave 1).
- Assessment: Confirmed. `MemoryConfig::validate` does not compile `custom_sensitive_patterns`; an invalid regex makes `MemorySystem::new` fail (memory silently disabled at startup) or reload fail (logged only).
- Files/symbols: `memory/config.rs` `MemoryConfig::validate`.
- Decision: §3.11 · Depends on: — · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Compile each pattern in validation; error names the index, never echoes the pattern.
- Acceptance: PUT /admin/config with an invalid pattern returns 400 naming `memory.custom_sensitive_patterns[i]`.
- Changes: `memory/config.rs` `MemoryConfig::validate` compiles each pattern; error field `custom_sensitive_patterns[i]`, message "is not a valid regular expression" (scoped to `memory.custom_sensitive_patterns[i]` by `config/validation.rs`).
- Tests: `memory::config::tests::invalid_custom_patterns_name_the_index_without_echoing_the_pattern`, `config::validation::tests::invalid_memory_custom_pattern_is_reported_by_index_without_the_pattern`, integration `memory_remediation::invalid_patterns_and_provider_references_are_rejected_by_field` (PUT → 400 naming `memory.custom_sensitive_patterns[0]`, PATCH → `[1]`, pattern text absent, YAML byte-identical).
- Verification: `--lib config::validation` → 165 passed; `--test suite memory_remediation::` → 28 passed. · Blockers: —

### F1.8 · High · Raw memory content written to logs (new)
- Reported: (Wave 1); TASK requires rejected content never reaches logs.
- Assessment: Confirmed. `store_candidates` logs `content_preview` (first 100 chars) for image-like candidates before the sensitive scan.
- Files/symbols: `memory/extractor.rs` `store_candidates` (`looks_like_image_or_binary` branch).
- Decision: §3.1 · Depends on: — · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Log only metadata (character count, reason).
- Acceptance: Captured-log test asserts no candidate text appears.
- Changes: `memory/extractor.rs` `store_candidates` image/binary warning logs `character_count` and `reason="image_or_binary"`; the new inspection-failure warnings carry namespace, provider name/type and error kind only.
- Tests: `memory::extractor::tests::image_candidate_warning_logs_metadata_only`; integration write-path tests (F1.9) capture tracing at DEBUG and assert neither the marker nor the synthetic email appears, and that the content-free rejection line was captured.
- Verification: `--lib memory` → 303 passed / 2 ignored; `--test suite memory_remediation::` → 28 passed. · Blockers: —

### F1.9 · Critical · Every write path inspected
- Reported: Protect auto-extract, explicit triggers, admin create/edit, supersession, consolidation, import.
- Assessment: Scanner is called in `store_candidates` (explicit, automatic, compression heuristic), `admin_create`, `admin_edit`, consolidation `validate_merge`. Supersession writes no content. No import endpoint exists (N/A). Needs retained integration tests proving rejected content creates no SQLite/FTS/vector/retry state.
- Files/symbols: `memory/extractor.rs` `store_candidates`; `memory/mod.rs` `admin_create`, `admin_edit`; `memory/consolidation.rs` `validate_merge`.
- Decision: §3.1 · Depends on: F1.1–F1.5 · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Keep scan-before-write ordering in every path; add path-by-path regression tests.
- Acceptance: For each path, sensitive synthetic content leaves `memories`, `memories_fts`, vector tier and retry columns untouched.
- Changes: Scan-before-write order kept in `store_candidates` (explicit, automatic, compression heuristic), `admin_create`, `admin_edit` and consolidation `validate_merge`; all share the one swappable scanner. A fail_closed scan error in extraction now ends the batch with `Ok(counts)` instead of an error, so the request path is unaffected and nothing uninspected is written. Supersession writes no content; there is no import endpoint (not applicable).
- Tests: `memory_remediation::explicit_trigger_path_rejects_sensitive_content_everywhere`, `automatic_extraction_path_…`, `compression_heuristic_path_…`, `admin_create_path_…`, `admin_edit_path_…` (stored content unchanged), `consolidation_merge_path_…` (no merge, sources stay active): each asserts no `memories` row, no `memories_fts` index hit, an unchanged recording vector tier and no candidate text in captured logs. No row is written, so no vector retry columns exist for the content.
- Integration pass 2 (review R2): on `/v1/responses` the explicit-trigger and automatic-extraction inputs are now taken after the pre-call pass, so text a guardrail redacts is neither stored nor sent to the extraction model (see F5.3); test `memory_remediation::responses_extraction_stores_and_sends_the_pre_call_redacted_text`.
- Verification: `cargo test -p ai-gateway --test suite memory_remediation::` → 28 passed; `cargo test -p ai-gateway --test suite memory_` → 48 passed. Integration pass 2: `--test suite memory_` → 72 passed. · Blockers: —

### F1.10 · Medium · Protection state not exposed; sensitive storage choice not explicit enough
- Reported: Expose active protection without credentials; enabling sensitive storage must be explicit.
- Assessment: Confirmed. `warn_sensitive_storage_once` logs once; no admin view of built-in categories, custom pattern count, selected provider, failure policy. Admin checkbox toggles `allow_sensitive_storage` without confirmation.
- Files/symbols: `memory/mod.rs` `warn_sensitive_storage_once`; `memory/admin.rs` `stats`; `admin/static/index.html` `mem-allow-sensitive`.
- Decision: §3.2, §3.3 · Depends on: F1.4 · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Add `sensitive_protection` block to `GET /admin/memory/stats` (categories, custom pattern count, provider name/type/selection mode, failure policy, bypass flag); UI shows it and confirms before enabling sensitive storage.
- Acceptance: Stats response contains the block and no credentials; UI confirm present.
- Changes: `memory/admin.rs` `stats` adds `sensitive_protection` = `MemorySystem::sensitive_protection_summary()` (`SensitiveProtectionSummary`: `builtin_categories`, `custom_pattern_count`, `pii_provider` {name, type, timeout_seconds} or null, `selection_status` explicit/automatic/none/ambiguous, `ambiguous_candidates`, `failure_policy`, `allow_sensitive_storage`; no patterns, endpoints or credentials). `admin/static/index.html`: "Sensitive-Content Protection" fieldset with `mem-pii-provider` ("(automatic)" plus presidio/regex/custom_http providers from `config.guardrails.providers`), `mem-pii-failure-policy`, a summary panel fed by stats (textContent only), and `confirm()` before enabling `mem-allow-sensitive`.
- Tests: `memory::admin::tests::stats_report_sensitive_protection_without_patterns`, integration `memory_remediation::stats_expose_the_active_protection_without_endpoints`, `cargo test -p ai-gateway --test suite xss_lint::` → 6 passed.
- Verification: chrome-devtools against a local debug build (127.0.0.1:18093, temp config and AI_GATEWAY_DATA_DIR, removed afterwards): selector offered (automatic), memory-pii, presidio-main (openai_moderation excluded); panel read "PII provider memory-pii (custom_http, explicit, fail_closed, 2 s timeout)" and "Custom patterns: 1"; dismissing the confirm left the box unchecked, accepting checked it, unchecking did not prompt; tab Save sent PATCH `{pii_provider: null, pii_provider_failure_policy: "fail_open"}` → 200, the panel switched to "presidio-main (presidio, automatic, fail_open, 5 s timeout)" and the YAML kept `custom_sensitive_patterns`. Only console error: the unrelated 502 from POST /admin/providers/models (dummy provider at 127.0.0.1:9). · Blockers: —

### F1.11 · High · PII provider call has no timeout (new)
- Reported: (Wave 1).
- Assessment: Confirmed. `scan_with_options` awaits `provider.analyze` with no deadline; a hung provider stalls extraction workers and admin writes.
- Files/symbols: `memory/sensitive.rs` `scan_with_options`.
- Decision: §3.3 · Depends on: F1.4 · Assigned: FEAT-003 · Status: Fixed and verified
- Remediation: Bound the call with the guardrail provider's `timeout_seconds`; a timeout is a provider failure under the configured policy.
- Acceptance: Deterministic timeout test (paused clock or short timeout) rejects the write under fail_closed.
- Changes: `memory/sensitive.rs` `scan_with_options` wraps `analyze` in `tokio::time::timeout(ResolvedPiiProvider.timeout)` (= the guardrail provider's `timeout_seconds`); a timeout is `PiiProviderErrorKind::Timeout` under the configured policy.
- Tests: `memory::sensitive::tests::provider_timeout_is_a_failure_under_the_configured_policy` (never-answering provider, 20 ms bound: fail_closed → `Timeout` error, fail_open → clear result), integration `memory_remediation::pii_provider_timeout_fails_closed_without_storing` (1 s bound, 5 s delayed mock → 500, 0 rows).
- Verification: `--lib memory` → 303 passed / 2 ignored; `--test suite memory_remediation::` → 28 passed. · Blockers: —

---

## F2 · High · Administrative memory saves silently delete configuration

### F2 · High · Parent
- Reported: Memory tab rebuilds config from visible fields, dropping `custom_sensitive_patterns`, `default_prompts`, and resetting Qdrant threshold/timeout/query-chars.
- Assessment: Confirmed. Children F2.1–F2.9.
- Files/symbols: `admin/static/index.html` `collectMemory`, `populateMemory`, `mem-save-btn` handler, `collectConfig`; `admin/mod.rs` `update_config`, `get_config`.
- Decision: §3.4 · Depends on: — · Assigned: FEAT-002 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F2 criteria.
- Changes: FEAT-002 closed F2.1–F2.6, F2.8, F2.9; FEAT-007 closed F2.7 (see children). · Tests: see children. · Verification: see children; every child is Fixed and verified. · Blockers: —

### F2.1 · High · Memory tab drops patterns and prompt overrides
- Reported: Saving removes `custom_sensitive_patterns`, `default_prompts`.
- Assessment: Confirmed. `collectMemory` builds a fresh object; the tab handler sets `fullCfg.memory = memCfg`.
- Files/symbols: `index.html` `collectMemory`, `mem-save-btn` listener.
- Decision: §3.4 · Depends on: F2.5 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Tab save sends only changed fields through `PATCH /admin/config/memory`.
- Acceptance: Persisted YAML keeps both lists after an unrelated tab save (regression test on the backend merge + browser check).
- Changes: `index.html`: `populateMemory` stores a deep copy in `memBaseline`; the `mem-save-btn` handler sends `PATCH config/memory` with `base_revision` and only the keys `memChanges(memBaseline, collectMemory())` reports (`null` for cleared keys); `collectMemory` overlays the form onto a deep copy of `config.memory`; an untouched list textarea keeps the stored array (`memCollectList`). · Tests: `memory_remediation::patch_one_field_keeps_hidden_memory_settings_live_and_on_disk`, `memory_remediation::patch_running_memory_applies_to_the_live_system_and_keeps_lists`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed / 0 failed. chrome-devtools (local debug build, temp config): changing Decay Schedule sent `{"changes":{"decay_schedule_hours":48}}`; the saved YAML still had `custom_sensitive_patterns` and `default_prompts`. · Blockers: —

### F2.2 · High · Qdrant hidden fields reset
- Reported: `similarity_threshold`, `retrieval_timeout_seconds`, `retrieval_query_max_chars` reset.
- Assessment: Confirmed. Omitted from `mem.qdrant`; serde defaults apply.
- Files/symbols: `index.html` `collectMemory`; `memory/config.rs` `MemoryQdrantConfig::default`.
- Decision: §3.4 · Depends on: F2.5 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Merge semantics preserve them; add UI controls (F2.9).
- Acceptance: Before/after comparison test keeps explicit values.
- Changes: `collectMemory` overlays the Qdrant form fields onto the existing `qdrant` object (clearing the URL deletes `qdrant`); the PATCH merge recurses into `qdrant`, so absent keys keep their values; controls added for the three fields (F2.9). · Tests: `memory_remediation::patch_one_field_keeps_hidden_memory_settings_live_and_on_disk` (live and saved YAML keep `similarity_threshold` 0.55, `retrieval_timeout_seconds` 9, `retrieval_query_max_chars` 777), `memory_remediation::patch_null_resets_to_defaults_and_absent_keys_stay`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. chrome-devtools: after the tab save and after the global save the YAML kept 0.55 / 9 / 777. · Blockers: —

### F2.3 · High · Global Save has the same loss
- Reported: (Wave 1 extension).
- Assessment: Confirmed. `collectConfig` sets `cfg.memory = collectMemory()`.
- Files/symbols: `index.html` `collectConfig`, `saveConfig`.
- Decision: §3.4 · Depends on: — · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: `collectMemory` overlays form values onto a deep copy of the loaded `config.memory`.
- Acceptance: Global save keeps hidden memory fields.
- Changes: `collectConfig` uses the overlaying `collectMemory`; `saveConfig` sends `X-Obey-Memory-Revision` (the loaded `config.memory_revision`) and stores the `memory_revision` returned by the PUT. · Tests: `memory_remediation::put_with_stale_memory_revision_conflicts_only_when_memory_changes` (backend side of the global save). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. chrome-devtools: the global Save PUT carried the header and a memory section with the patterns, prompts, Qdrant 0.55 / 9 / 777 and the zero values; response 200 with `memory_revision`. · Blockers: —

### F2.4 · Medium · Falsy-zero coercion and default drift in the form
- Reported: (Wave 1).
- Assessment: Confirmed. `parseInt(...)||500` turns `max_injection_tokens: 0` into 500; `parseFloat(...)||0.4` turns weight 0 into 0.4; UI vector weight default 0.5 vs backend 0.6.
- Files/symbols: `index.html` `collectMemory`, `populateMemory`.
- Decision: §3.4 · Depends on: — · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Parse with explicit empty/NaN checks; align displayed defaults with `MemoryConfig::default`/`MemoryQdrantConfig::default`.
- Acceptance: Zero values round-trip; defaults match backend.
- Changes: `memInt`/`memFloat` fall back to the backend default only for empty or non-numeric input (0 is kept); `populateMemory` uses `!= null` checks; vector weight default 0.6 in the input and in `populateMemory`; Qdrant floats are displayed with 6 significant digits and `memSame` compares numbers with a 1e-6 relative tolerance, so f32 display rounding never counts as a change. · Tests: `memory_remediation::patch_one_field_keeps_hidden_memory_settings_live_and_on_disk` (`max_injection_tokens: 0` round-trips live and on disk). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. chrome-devtools: `max_injection_tokens` 0 and `fts_weight` 0 populated as "0", were not sent by the tab save, and were sent back as 0 by the global save. · Blockers: —

### F2.5 · High · No backend partial update
- Reported: Prefer backend field-aware merge.
- Assessment: Confirmed. Only `PUT /admin/config` (full replace).
- Files/symbols: `admin/mod.rs` `admin_routes` config_api, `update_config`.
- Decision: §3.4 · Depends on: — · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: `PATCH /admin/config/memory` applying JSON merge-patch (RFC 7386) onto the live memory section, validated, prechecked, saved, applied.
- Acceptance: Unit/integration tests: absent keys unchanged, nested merge, arrays replace only when present, unknown keys 400, invalid values 400 with no partial apply.
- Changes: `admin/mod.rs` `patch_memory_config` on `PATCH /admin/config/memory` (config_api router, behind the admin auth layer). Body `{"base_revision","changes"}`; 400 unless `changes` is an object and `base_revision` a string; `apply_merge_patch` (RFC 7386) onto `serde_json::to_value(live memory or MemoryConfig::default())`; `MemoryConfig` deserialization (`deny_unknown_fields`) → 400 with the serde message; then `normalize_config_for_storage` → `Config::validate` (400 with details) → security-mode stamp → `precheck_runtime_config_update` → `capture_before_overwrite` → `save_config` → `apply_runtime_config_update` → `record_applied_hash_for_current`; 200 `{status:"ok", memory:<redacted section>, memory_revision}`. · Tests: `memory_remediation::patch_null_resets_to_defaults_and_absent_keys_stay`, `patch_rejects_unknown_keys_and_malformed_bodies` (top-level and nested unknown keys, non-object changes, missing base_revision; YAML unchanged), `patch_invalid_value_changes_neither_file_nor_live_config` (YAML byte-identical, live config and revision unchanged), `patch_memory_config_requires_admin_auth`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. · Blockers: —

### F2.6 · High · Stale read-modify-write overwrites concurrent changes
- Reported: Avoid silent overwrite of concurrent admin changes.
- Assessment: Confirmed. No revision mechanism exists for config.
- Files/symbols: `admin/mod.rs` `get_config`, `update_config`.
- Decision: §3.4 · Depends on: F2.5 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: `memory_revision` (SHA-256 of the canonical stored memory section) in GET responses; PATCH requires `base_revision`; PUT rejects a changed memory section when the echoed `memory_revision` is stale. Conflict → 409 with current revision.
- Acceptance: Two-writer test: second stale write gets 409 and the first change survives.
- Changes: `admin/mod.rs` `memory_revision(&Option<MemoryConfig>)` = lowercase hex SHA-256 of `serde_json::to_vec(&config.memory)`, returned by `GET /admin/config`, the PATCH and the PUT responses; PATCH compares `base_revision`; `update_config` takes `HeaderMap` and, when `X-Obey-Memory-Revision` is present, the memory section changed and the header is stale, returns 409 `{"error":{"type":"revision_conflict","message","current_revision"}}` before any write; a process-wide `MEMORY_CONFIG_WRITE_LOCK` (tokio mutex) makes the check and the save one step for PUT and PATCH. UI: on 409 `revision_conflict` the tab reloads the memory section and shows "Memory settings changed elsewhere; the latest values were loaded". · Tests: `memory_remediation::patch_with_stale_base_revision_conflicts_and_keeps_first_change`, `memory_remediation::put_with_stale_memory_revision_conflicts_only_when_memory_changes`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. chrome-devtools: an out-of-band PATCH, then a tab Save with the old revision → 409 → form reloaded with the other writer's `max_memories_per_namespace` 777 and the message in the status bar. · Blockers: —

### F2.7 · High · Credentials survive saves
- Reported: Masked or omitted credentials must not be replaced with blanks.
- Assessment: Provider keys already preserved by `normalize_config_for_storage`. Memory has no credential today; the new Qdrant API key (F17) must follow the Jev-classifier pattern.
- Files/symbols: `admin/mod.rs` `normalize_config_for_storage`, `redact_config_for_response`.
- Decision: §3.4 · Depends on: F17.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Preserve encrypted Qdrant key when the client omits it; redact in GET; never accept the mask literal.
- Acceptance: PATCH/PUT without key keeps the stored encrypted key.
- Changes: `admin/mod.rs` `normalize_memory_qdrant_credentials` (called by `normalize_config_for_storage` for every PUT/PATCH): a literal `api_key`, or an `api_key_env` value that is not an env var name (`secrets::is_env_var_reference` and not `looks_like_plaintext_secret`), is encrypted into `api_key_encrypted`; an env var name is kept and clears a stale encrypted key; with no input (absent, blank or the `[configured]` mask) the stored encrypted key is preserved; a value in `api_key_encrypted` without the `enc-v1:` prefix is never kept; the read-only `api_key_configured` echo is cleared. `patch_memory_config` normalizes against the live config with `memory` removed: the merge base already carries the stored key, so an explicit `null` ("Clear Key") is not restored. · Tests: `admin::tests::memory_qdrant_key_normalization_encrypts_preserves_and_never_stores_the_mask`, `admin::tests::memory_qdrant_key_round_trips_through_admin_saves_without_exposure` (PATCH of an unrelated field and a GET → PUT of the redacted body keep the key live and on disk; the clear PATCH removes it). · Verification: `cargo test -p ai-gateway --lib admin::` 165 passed / 0 failed. chrome-devtools (debug build, temp config): tab Save with a typed key sent only `{"qdrant":{"api_key_env":"<typed>"}}`; the YAML held `api_key_encrypted: enc-v1:…` and no plaintext; the global Save PUT (key field blank) kept it; "Clear Key" sent `{"qdrant":{"api_key_env":null,"api_key_encrypted":null}}` and removed it. · Blockers: —

### F2.8 · Medium · Explicit reset distinguishable from omission
- Reported: Explicit reset must differ from omitted field.
- Assessment: Not possible with full-replace PUT.
- Files/symbols: new PATCH handler in `admin/mod.rs`.
- Decision: §3.4 · Depends on: F2.5 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Merge-patch `null` resets a field to its default (or removes `qdrant`); absent leaves it unchanged.
- Acceptance: Tests for null reset vs absent.
- Changes: `apply_merge_patch` removes keys patched with `null`, so serde defaults apply (`qdrant: null` removes the section); absent keys are untouched. The UI sends `null` for keys whose form value was cleared. · Tests: `memory_remediation::patch_null_resets_to_defaults_and_absent_keys_stay` (top-level and nested null reset, explicit zero kept when absent from the next patch, `qdrant: null` removes the section live and on disk). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. · Blockers: —

### F2.9 · Medium · YAML-only memory fields lack admin controls (new)
- Reported: (Wave 1, AGENTS.md admin-panel parity).
- Assessment: Confirmed. No UI controls for `default_prompts`, `custom_sensitive_patterns`, `qdrant.similarity_threshold`, `qdrant.retrieval_timeout_seconds`, `qdrant.retrieval_query_max_chars`.
- Files/symbols: `index.html` memory section (`mem-*` controls near line 2588–2730).
- Decision: §3.4 · Depends on: F2.5 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Add the controls; later FEATs add controls for their new fields.
- Acceptance: chrome-devtools check: controls render, populate, and save via PATCH.
- Changes: `index.html` controls `mem-custom-patterns` and `mem-default-prompts` (textareas, one item per line, General fieldset), `mem-qdrant-similarity`, `mem-qdrant-retrieval-timeout`, `mem-qdrant-query-max-chars` (Vector Search fieldset); `mem-reload-error` alert (F20.6). All DOM writes use `value`/`textContent`. · Tests: `cargo test -p ai-gateway --test suite xss_lint::` 6 passed. · Verification: chrome-devtools: the controls rendered and populated from config (`PROJECT-[0-9]{4}`, the prompt, 0.55, 9, 777) and the tab saved through `PATCH /admin/config/memory`. Only console errors: the expected 409 of the conflict check and a pre-existing 400 from `POST /admin/providers/models` (outbound fetch policy rejects the dummy `http://127.0.0.1:9` provider). · Blockers: —

---

## F3 · High · Deleted, edited, and merged memories are recreated

### F3 · High · Parent
- Reported: Historical messages re-extracted each turn; read-only messages extracted later.
- Assessment: Confirmed, plus a compression-heuristic path (F3.7). Children F3.1–F3.7.
- Files/symbols: `memory/extractor.rs` `extract_explicit`, `spawn_after_delivery`, `store_candidates`; `memory/store.rs` `find_duplicate`; `gateway/handlers.rs` `extraction_messages`; `router/router.rs` `run_memory_compression_hook`.
- Decision: §3.5 · Depends on: FEAT-001, FEAT-004 · Assigned: FEAT-001 (store) + FEAT-005 (extraction) · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F3 criteria.
- Changes: FEAT-001 store part (F3.4; F3.5/F3.6 store APIs); FEAT-005 extraction part (F3.1–F3.3, F3.5 wiring, F3.6 capture/check, F3.7); FEAT-010 wiki "Which messages are extracted", "Deletion, Editing and Supersession", "Duplicates", "`auto_extract_min_turns`" (current-turn-only extraction, generation check, no tombstones, first-exchange trade-off). · Tests: see children. · Verification: see children; wiki checked against `extractor.rs` `new_turn_start`/`conversation_turns` and the generation semantics (FEAT-010). · Blockers: —

### F3.1 · High · Explicit triggers scan every historical user message
- Assessment: Confirmed. `extract_explicit` filters all caller user messages.
- Files/symbols: `memory/extractor.rs` `extract_explicit`; `gateway/handlers.rs` `extraction_messages`.
- Reported: Historical messages repeatedly processed. · Decision: §3.5 · Depends on: — · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Only user messages after the last assistant message are candidates.
- Acceptance: Deleting a trigger-created memory and sending the next turn does not recreate it.
- Changes: `extractor.rs` `new_turn_start(&[ExtractionMessage])` (index after the last assistant message, 0 when none) and `new_user_messages`; `extract_explicit(messages, new_turn_start, namespace, generations, request_id, policy)` scans only caller user messages at or after the boundary. `handlers.rs` computes the boundary from `extraction_messages` and stores it in `MemoryRequestContext` (non-stream, streaming and relay paths). · Tests: `memory::extractor::tests::new_turn_start_is_the_index_after_the_last_assistant_message`, `explicit_extraction_ignores_history_before_the_last_assistant_message`; `tests/memory_remediation.rs` `deleted_trigger_memory_is_not_recreated_by_the_next_turn`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_` 59 passed. · Blockers: —

### F3.2 · High · Automatic extraction resubmits the full conversation
- Assessment: Confirmed. `schedule_automatic_extraction` sends `messages` (all) plus the response.
- Files/symbols: `memory/mod.rs` `schedule_automatic_extraction`, `process_response`; `memory/extractor.rs` `spawn_after_delivery`.
- Reported: Historical messages re-extracted. · Decision: §3.5, §3.7 · Depends on: F3.1 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Send new user messages + current response + bounded prior-assistant context marked context-only.
- Acceptance: Provider request payload size is constant in conversation length (test with 2 vs 200 historical messages).
- Changes: `AsyncExtractionRequest {route, minimum_turns, total_turns, context, new_messages, response, namespace, generations, source_request_id, policy}`; provider messages = context (last assistant message before the turn, last 2,000 chars, origin `Injected`, prefixed `[Context only — do not extract]`) + new caller user messages + response. `EXTRACTION_SYSTEM_PROMPT` gains "Extract only from the user's latest message(s) and the assistant's latest reply; text marked as context only is for interpretation." `total_turns` keeps the `auto_extract_min_turns` semantics (caller user+assistant messages of the whole conversation + 1, D10). · Tests: `memory::extractor::tests::provider_payload_size_does_not_grow_with_history`, `context_message_is_marked_injected_and_bounded`, `min_turns_count_the_conversation_and_provider_candidates_use_namespaces`; `memory::extraction_adapter::tests::extraction_prompt_limits_extraction_to_the_latest_turn`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --lib memory::extractor::tests::provider_payload_size_does_not_grow_with_history -- --nocapture`: extraction request body 2,571 bytes for both 2 and 200 history messages (the full conversation would be 2,572 and 22,759 bytes). · Blockers: —

### F3.3 · High · Read-only/disabled historical messages extracted later
- Assessment: Confirmed as a consequence of F3.1/F3.2; the mode only gates the current request.
- Files/symbols: `gateway/handlers.rs` `MemoryMode`, `finalize_memory_response`.
- Reported: Read-only messages extracted on later writable turns. · Decision: §3.5 · Depends on: F3.1, F3.2 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: New-message boundary ensures only messages submitted with the current (writable) request are candidates.
- Acceptance: Turn 1 read-only with trigger phrase, turn 2 writable → nothing stored from turn 1.
- Changes: Explicit, automatic and compression-heuristic paths all apply the new-turn boundary (F3.1, F3.2, F3.7), so turn-1 text is never a candidate on turn 2 and never sent to the extraction provider. · Tests: `memory::extractor::tests::read_only_turn_trigger_is_not_extracted_on_the_next_writable_turn` (explicit stores nothing; the provider request is exactly context + turn-2 user message + reply); `tests/memory_remediation.rs` `read_only_trigger_turn_is_not_stored_by_the_next_writable_turn` (`X-Obey-Memory-Mode: read-only` turn 1, writable turn 2 over HTTP → store empty). · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_` 59 passed. · Blockers: —

### F3.4 · High · Duplicate detection excludes superseded entries
- Assessment: Confirmed. `find_duplicate` filters `superseded_by IS NULL`; existing test `find_duplicate_ignores_superseded_rows` asserts this and must be inverted.
- Files/symbols: `memory/store.rs` `find_duplicate`.
- Reported: Merged entries recreated. · Decision: §3.5 · Depends on: F13.2 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Indexed lookup includes superseded rows.
- Acceptance: Content equal to a superseded entry is skipped as duplicate.
- Changes: `store.rs` `find_duplicate` (and the shared `find_duplicate_in` used by `store_entry_checked`) queries `WHERE namespace = ?1 AND content_hash = ?2` with no `superseded_by` filter, then confirms the trimmed content; the extractor's `store_candidates` duplicate check goes through it. · Tests: `memory::store::tests::find_duplicate_includes_superseded_rows` (inverted from `find_duplicate_ignores_superseded_rows`), `checked_insert_reports_superseded_content_as_duplicate`, `migrates_v4_schema_to_v5_preserving_rows_and_backfilling_hashes` (migrated superseded row found). · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_enhancement_integration::` 21 passed; `$env:RUSTFLAGS="-D warnings"; cargo check -p ai-gateway --all-targets` 0 warnings. · Blockers: —

### F3.5 · High · Duplicate jobs/retries can write duplicates
- Assessment: Confirmed. `find_duplicate` and `store_entry` are separate lock acquisitions.
- Files/symbols: `memory/extractor.rs` `store_candidates`; `memory/store.rs`.
- Reported: Retries cause duplicate writes. · Decision: §3.5 · Depends on: F13.3 · Assigned: FEAT-001 + FEAT-005 · Status: Fixed and verified
- Remediation: Single-transaction check-and-insert store API.
- Acceptance: Concurrent identical inserts produce one row.
- Changes: (FEAT-001) `MemoryStore::store_entry_checked(input, StoreOptions{max_memories_per_namespace, expected_generation, skip_duplicates})` runs generation check, indexed duplicate check, insert and capacity eviction in one `BEGIN IMMEDIATE` transaction under the connection mutex; returns `StoreOutcome::{Stored{entry, evicted}, Duplicate{existing_id}, StaleGeneration}`. (FEAT-005) every extraction write (explicit, automatic, compression heuristic) is one `store_entry_checked{skip_duplicates: true, expected_generation}` in `spawn_store_task`; the separate `find_duplicate` pre-check is gone. Duplicate background jobs are rejected before they run (`EnqueueOutcome::Duplicate`, SHA-256 key of namespace + new messages + response, queued or running). · Tests: `memory::store::tests::concurrent_checked_inserts_store_exactly_one_row` (8 threads → 1 row); `memory::extractor::tests::explicit_extraction_rejects_sensitive_and_skips_exact_duplicates` (repeat run → `duplicates_skipped` 2, one row); `queue_rejects_duplicates_caller_overflow_and_a_full_queue`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored. · Blockers: —

### F3.6 · High · Stale in-flight jobs undo admin lifecycle operations
- Assessment: Confirmed. No generation or version check.
- Files/symbols: `memory/store.rs` (new namespace generation table), `memory/mod.rs` admin ops, `memory/extractor.rs`.
- Reported: Resurrection after delete/edit/merge/supersede. · Decision: §3.5 · Depends on: — · Assigned: FEAT-001 (store API) + FEAT-005 (capture/check) · Status: Fixed and verified
- Remediation: Per-namespace lifecycle generation bumped by delete/edit/supersede/merge/clear; extraction captures it at request preprocessing and the insert transaction skips candidates when it changed. No content tombstones.
- Acceptance: Delete during an in-flight job → candidate skipped, `stale_generation` counted.
- Changes: (FEAT-001, store part) table `memory_namespace_generations`; `MemoryStore::namespace_generation(&str) -> Result<u64>` (0 when absent); private `bump_generation` in the same transaction as `delete_entry` (now transactional, bumps only when a row was deleted), `delete_namespace` (always bumps, also for an empty namespace), `update_entry` (only when a row changed), `mark_superseded` (each distinct namespace of newly marked rows), `create_merged_entry_with_supersession`; `StoreOptions.expected_generation` mismatch → `StoreOutcome::StaleGeneration`, nothing written. Admin delete/edit/supersede/clear and consolidation merge/supersede all reach these store methods. (FEAT-005, capture/check) `MemorySystem::process_request` reads `NamespaceGenerations{user, context}` in the same `spawn_store_task` as the label upsert, before injection, and returns them in `MemoryRequestResult.generations`; handlers keep them in `MemoryRequestContext` and the router `MemoryWriteScope`; every extraction write passes the captured generation of its target namespace as `expected_generation` (context scope → `context`, else `user`); `StoreOutcome::StaleGeneration` increments `ExtractionCounts.stale_skipped`, and a job with a stale write ends as `obey_memory_extraction_jobs_total{outcome="stale"}`. No content tombstones. · Tests: `memory::store::tests::lifecycle_operations_bump_namespace_generation`, `stale_expected_generation_stores_nothing`, `memory::admin::tests::legacy_one_word_rows_remain_manageable`; `memory::tests::request_generations_make_later_writes_stale_after_a_lifecycle_change` (admin delete while the request is in flight → `stale_skipped` 1, next request writes again); `memory::extractor::tests::stale_generation_skips_explicit_and_automatic_writes` (explicit stale, queued job `stale` 1, user scope unaffected); `router::router::tests::memory_hook_skips_without_or_with_stale_generations`; `tests/memory_remediation.rs` `deleted_trigger_memory_is_not_recreated_by_the_next_turn`, `edited_memory_is_not_restored_by_the_next_turn`, `merged_sources_stay_superseded_after_the_next_turn`. Integration pass 2 (review R5): consolidation was not covered: a merge or supersede built from a batch read before the provider call could supersede a row an admin edited meanwhile. New store methods `create_merged_entry_if_sources_unchanged(namespace, content, type, sources: &[MemoryEntry])` and `mark_superseded_if_unchanged(superseded, superseded_by)` compare each snapshot's content and type (and that merge sources and the superseded entry are still active) inside the write transaction and return `Ok(None)` without writing when one changed; `create_merged_entry_with_supersession` and `mark_superseded` share the same transaction bodies unchanged. Consolidation's `apply_merge` / `apply_decision` use them, skip a stale decision, continue with the batch and count it in the new `ConsolidationCounts.stale_decisions` (`#[serde(default)]`; visible in `counts` of `GET /admin/memory/consolidation/status` and the pass log line). · Tests: (pass 2) `memory::consolidation::tests::admin_edits_during_the_provider_call_make_its_decisions_stale` (a gated provider holds the batch while a merge source and the superseding entry are edited: `stale_decisions` 2, nothing merged or superseded, the edit stands, no vector jobs; the same decisions on unchanged entries then merge and supersede). · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --lib router::router` 270 passed; `cargo test -p ai-gateway --test suite memory_` 59 passed. Integration pass 2: `--lib memory` 416 passed / 0 failed / 3 ignored; `--test suite memory_` 72 passed; `--ignored` consolidation timing gates passed. · Blockers: —

### F3.7 · High · Compression heuristic extracts history and ignores memory mode (new)
- Assessment: Confirmed. `run_memory_compression_hook` extracts from every compressed (historical) message on every turn and runs for `read-only`/`off` requests because the router has no mode information.
- Files/symbols: `router/router.rs` `run_memory_compression_hook`.
- Reported: (Wave 1). · Decision: §3.5 · Depends on: F4.3 (request scope) · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Hook reads a request-scoped memory write scope (task-local); skips unless extraction allowed; only candidates whose source message is in the new-turn range persist.
- Acceptance: Read-only request with compression produces no stored memory; historical compressed message never stored.
- Changes: (FEAT-004) scope gate and read-only skip. (FEAT-005) handlers fill `MemoryWriteScope.new_turn_start` and `generations`; `run_memory_compression_hook` returns when `generations` is `None`, uses boundary = max(scope `new_turn_start`, index after the last assistant message of the routed request) because memory injection inserts a system message before the turn, considers only `user` messages at or after it, and persists with the scope generations. · Tests: `router::router::tests::memory_hook_persists_only_current_turn_user_messages` (compressed history not stored, also with an injected system message shifting indices; same text in the current turn stored), `memory_hook_skips_without_or_with_stale_generations`, existing `internal_scope_outside_memory_hook_skips_without_a_writable_scope` (read-only), `internal_scope_skips_memory_hook_with_memory_system_attached`, `internal_scope_outside_memory_hook_writes_to_the_write_scope_namespace` (helper scope now carries generations). · Verification: `cargo test -p ai-gateway --lib router::router` 270 passed. · Blockers: —

---

## F4 · Critical · Namespace isolation and documentation

### F4 · Critical · Parent
- Reported: Wiki namespace examples wrong; callers without virtual keys share `user::default`.
- Assessment: Confirmed, plus a cross-tenant write path (F4.3). Children F4.1–F4.9.
- Files/symbols: `memory/namespace.rs` `ResolvedNamespace::resolve`; `gateway/handlers.rs` `preprocess_memory_request`; `router/router.rs` `run_memory_compression_hook`; wiki.
- Decision: §3.6 · Depends on: FEAT-002 · Assigned: FEAT-004 coder (code), FEAT-010 (docs) · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F4 criteria.
- Changes: F4.1–F4.4 and the admin-form part of F4.5 (FEAT-004 commit); F4.6 vector namespace filter (FEAT-007 commit); F4.5 wiki examples and F4.8 migration guidance (FEAT-010). · Tests: see children. · Verification: F4.1–F4.4 Fixed and verified, F4.7 re-verified (FEAT-004); F4.6 Fixed and verified (FEAT-007); F4.5, F4.8 Fixed and verified (FEAT-010). · Blockers: —

### F4.1 · Critical · Unidentified callers share `user::default` by default
- Assessment: Confirmed. `virtual_keys` enforcement defaults to disabled; `vk_id: None` → `user::default`.
- Files/symbols: `memory/namespace.rs` `resolve`; `gateway/handlers.rs` `preprocess_memory_request`.
- Reported: Cross-user disclosure risk. · Decision: §3.6 · Depends on: F4.2 · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: No trusted identity and no opt-in → no retrieval, injection or extraction.
- Acceptance: Anonymous request with stored `user::default` memories gets no injection and stores nothing.
- Changes: `memory/namespace.rs` `MemoryIdentity {virtual_key_id, explicit_project}` and `ResolvedNamespace::resolve_for(&MemoryIdentity, &ContextType, AnonymousMemoryAccess) -> Option<_>` (virtual key → `user::{sanitized id}`; no key + `disabled` → `None`; a key id that sanitizes to empty or `default` → `None`, never the shared scope); `memory/mod.rs` `MemorySystem::admit(&MemoryIdentity)` and `process_request(…, &MemoryIdentity, MemoryMode) -> Result<Option<MemoryRequestResult>, _>` (`Ok(None)` plus `obey_memory_requests_skipped_total{reason="no_trusted_identity"}` in `memory/metrics.rs`); `gateway/handlers.rs` `preprocess_memory_request(state, request, &MemoryIdentity, MemoryMode)` gates on `admit` before preparing retrieval data, so anonymous requests get no injection, no explicit/automatic extraction and no write scope.
- Tests: `memory::tests::anonymous_requests_get_no_memory_unless_shared_access_is_enabled`, `memory::namespace::tests::resolve_for_isolates_virtual_keys_and_gates_anonymous_callers`, `memory::namespace::tests::key_ids_that_sanitize_to_the_shared_segment_get_no_namespace`, `memory_remediation::anonymous_requests_get_no_memory_by_default` (seeded `user::default` memory; anonymous `Remember this:` turn → no `[Recalled memories]` upstream, row count stays 1, skip metric 1), `memory_remediation::virtual_keys_never_receive_each_others_memories` (keys see only their own memory in upstream bodies, neither sees the `user::default` entry, an explicit write by one key stays in its namespace).
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored; `cargo test -p ai-gateway --test suite memory_` → 53 passed; `cargo test -p ai-gateway --test suite virtual_keys_integration::` → 13 passed. · Blockers: —

### F4.2 · Critical · No explicit shared-memory opt-in
- Assessment: Confirmed.
- Files/symbols: `memory/config.rs` `MemoryConfig`.
- Reported: Shared behavior must be explicit. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: `memory.anonymous_access: disabled (default) | shared`; `shared` keeps the existing `user::default` namespace so current shared deployments keep their data. Admin UI control with warning text.
- Acceptance: `shared` restores old behavior (existing integration tests opt in).
- Changes: `memory/config.rs` `AnonymousMemoryAccess {Disabled (default), Shared}` (serde `disabled`/`shared`) as `MemoryConfig.anonymous_access`; shared mode resolves `user::default` (no data moved); hot reload picks it up through `MemorySystem.config`. `index.html` `mem-anonymous-access` select (Disabled / Shared) with the hint "Warning: shared: every caller without a virtual key reads and writes the same memories."; `populateMemory`/`collectMemory` read and write it, the memory-tab save PATCHes only the changed key. `tests/memory_enhancement_integration.rs` `config_with_memory` sets `anonymous_access: shared` with a comment explaining the explicit opt-in; `tests/memory_remediation.rs` `pii_gateway` opts in for its anonymous chat test.
- Tests: `memory::config::tests::anonymous_access_defaults_to_disabled_and_accepts_shared`, `memory_remediation::shared_anonymous_access_keeps_the_user_default_namespace` (injects the `user::default` memory and stores the trigger there), all 21 `memory_enhancement_integration::` tests (shared opt-in), `memory_remediation::chat_succeeds_while_a_provider_outage_skips_explicit_memory`.
- Verification: `cargo test -p ai-gateway --test suite memory_` → 53 passed; chrome-devtools against a local debug build (127.0.0.1:18094, temp config + `AI_GATEWAY_DATA_DIR`, removed afterwards): select shows Disabled for the default config, label "Requests Without a Virtual Key", hint linked by `aria-describedby`; choosing Shared and Save sent `PATCH /admin/config/memory` `{"changes":{"anonymous_access":"shared"}}` → 200, `GET /admin/config` and the saved YAML show `anonymous_access: shared`; only console error: the pre-existing 400 from `POST /admin/providers/models` (dummy provider). · Blockers: —

### F4.3 · Critical · Compression-heuristic writes ignore the caller identity (new)
- Assessment: Confirmed. `run_memory_compression_hook` uses `ResolvedNamespace::resolve(None, ..)`, so authenticated users' compressed content lands in `user::default…`.
- Files/symbols: `router/router.rs` `run_memory_compression_hook`.
- Reported: (Wave 1). · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Handler installs a task-local memory write scope (resolved namespace, mode) around routing; the hook uses it and skips when absent.
- Acceptance: VK request compression stores under `user::{vk}…` only; anonymous+disabled stores nothing.
- Changes: `memory/mod.rs` `MemoryWriteScope {namespace, extraction_allowed, new_turn_start, generations: Option<NamespaceGenerations>}` and `NamespaceGenerations {user, context}` (FEAT-005 fills the last two; FEAT-004 sets 0 / None); `router/router.rs` task-local `MEMORY_WRITE_SCOPE` with `scope_memory_write(scope, fut)` and `current_memory_write_scope()`; `run_memory_compression_hook` returns before any work without a scope or when `!extraction_allowed` and persists into the scope namespace (`ResolvedNamespace::resolve(None, ..)` and the re-detection removed). `gateway/handlers.rs` `memory_write_scope(Option<&MemoryRequestContext>)` wraps every routing await of the memory paths: chat non-stream (dispatch, refusal re-dispatch, validation retry), chat stream (early-event direct and spawned relay routing, both pre-content failover `route_request_streaming_excluding` calls, relay-disabled and relay-enabled fallback routing), `stream_buffered_with_post_call` (new `memory_write` parameter: spawned/direct routing and refusal re-dispatch inside the SSE body), the `stream_eager_structured_output` call, Anthropic and Gemini buffered and streaming dispatch.
- Tests: `router::router::tests::internal_scope_skips_memory_hook_with_memory_system_attached` (inside and control now run inside a writable scope, so the internal tag stays the only difference), `internal_scope_outside_memory_hook_writes_to_the_write_scope_namespace` (rows land only in `user::vk-a` / `user::vk-a::project::…`), `internal_scope_outside_memory_hook_skips_without_a_writable_scope` (no scope, `None` scope, read-only scope → nothing stored).
- Verification: `cargo test -p ai-gateway --lib router::router::tests::internal_scope` → 5 passed; `cargo test -p ai-gateway --lib gateway::` → 207 passed. · Blockers: —

### F4.4 · High · Invalid context namespace falls back to a shared scope
- Assessment: Confirmed in code (`resolve_context_scope` returns `user::default::{kind}::default`); unreachable with current length bounds (max 161 chars).
- Files/symbols: `memory/namespace.rs` `resolve_context_scope`.
- Reported: Namespace escape. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Fall back to the caller's user scope (no context scope).
- Acceptance: Unit test forcing the fallback keeps the caller's user scope.
- Changes: `memory/namespace.rs` `resolve_context_scope` returns `Option<String>`; an invalid composed scope gives `context_scope: None` under the caller's user scope (the `user::default::{kind}::default` fallback is gone) for both `resolve` and `resolve_for`.
- Tests: `memory::namespace::tests::invalid_composed_context_scope_keeps_only_the_callers_user_scope` (valid 250-char user scope whose composed scope exceeds 256 characters).
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F4.5 · High · Wrong namespace examples (wiki and admin form)
- Assessment: Confirmed. Wiki `user::project::myapp`, `user_abc123::project::my-web-app`; admin create placeholder `user::project::abc123`.
- Files/symbols: `wiki/Persistent-Memory.md`; `index.html` `mem-create-ns`.
- Reported: Misleading examples. · Decision: §3.6 · Depends on: F4.1 · Assigned: FEAT-004 (UI) + FEAT-010 (wiki, D03) · Status: Fixed and verified
- Remediation: Use `user::{vk_uuid}`, `user::{vk_uuid}::project::{16-hex}`, `user::{vk_uuid}::agent::{16-hex}`.
- Acceptance: Examples match `ResolvedNamespace::resolve` output.
- Changes: (UI, FEAT-004) `index.html` `mem-create-ns` placeholder `user::<virtual-key-id>`; the anonymous-access hint names `user::<virtual-key-id>` and `user::default`. Explicit projects (`X-Obey-Memory-Project`) produce `user::{vk}::project::{16-hex of "project-id:" + id}`.
- (Wiki, FEAT-010) "Namespaces and Isolation" table: `user::{virtual_key_id}`, `user::{virtual_key_id}::project::{16 hex}`, `user::{virtual_key_id}::agent::{16 hex}`, `user::default` only with `anonymous_access: shared`; worked example with the pinned hash `/srv/gateway/` → `8c491a291c881605` (`context_detector` test); all old `user::project::myapp` / `user_abc123::…` examples removed (README table too).
- Tests: — (static text); the pinned hash comes from `context_detector::tests` (FEAT-004). · Verification: chrome-devtools: placeholder reads `user::<virtual-key-id>`; wiki formats checked against `namespace.rs` `resolve_for`/`with_user_scope` and `explicit_project_context` (FEAT-010). · Blockers: —

### F4.6 · Critical · Vector retrieval isolation
- Assessment: Confirmed; tracked as F7.
- Files/symbols: `memory/vector.rs` `search`; `memory/injector.rs` `retrieve_with_vector_fallback`.
- Reported: SQLite and vector isolation must agree. · Decision: §3.6, §3.10 · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: See F7.
- Acceptance: Vector query filter equals the SQLite namespace pair.
- Changes: `memory/injector.rs` `retrieve_with_vector_fallback` passes `[user_scope, context_scope]` (the `ResolvedNamespace` that SQLite retrieval uses; context omitted when absent or equal) to `MemoryVectorTier::search`, which turns it into the Qdrant `namespace` filter (F7.1). · Tests: `memory::tests::request_vector_search_uses_the_sqlite_namespace_pair` (a keyed request with an explicit project through `MemorySystem::process_request`: the recording tier receives exactly `[result.namespace.user_scope, context_scope]`), `memory::injector::tests::vector_search_is_scoped_to_the_namespace_pair_and_foreign_hits_cannot_starve_it`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F4.7 · Medium · Namespace sanitization collisions
- Assessment: Already correct. VK ids are `Uuid::new_v4().to_string()` (`virtual_keys/mod.rs` ~157, `auth.rs` `stored_to_authenticated`), whose characters all survive `sanitize_vk_id`; property tests in `memory/namespace.rs` pass in baseline.
- Files/symbols: `memory/namespace.rs` `sanitize_vk_id`.
- Reported: Sanitization must remain effective. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 (re-verify after changes) · Status: Already correct; verified with evidence
- Remediation: None; keep property tests.
- Acceptance: Property tests still pass after FEAT-004.
- Changes: none to `sanitize_vk_id`. Hardening next to it: `resolve_for` refuses a key id that sanitizes to empty or `default` instead of mapping it into the shared `user::default`.
- Tests: unchanged property tests `prop_sanitized_vk_id_is_safe_ascii_and_bounded`, `prop_resolution_formats_every_context_variant`, `prop_resolved_namespaces_are_valid_and_within_limit` pass after FEAT-004; new `prop_resolve_for_keeps_every_context_under_the_callers_user_scope`, `key_ids_that_sanitize_to_the_shared_segment_get_no_namespace`.
- Verification: re-verified after FEAT-004: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F4.8 · High · Migration guidance for `user::default`
- Assessment: Missing.
- Files/symbols: wiki.
- Reported: Provide guidance; no automatic redistribution. · Decision: §3.6 · Depends on: F4.2 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Document `anonymous_access: shared`, exporting/clearing `user::default`, and that no automatic reassignment happens.
- Acceptance: Wiki section present and accurate.
- Changes: Wiki "Migrating existing `user::default` memories": entries stay but are no longer recalled under the `disabled` default; no automatic reassignment; options `anonymous_access: shared` or export → recreate under `user::<virtual-key-id>` → clear `user::default` (curl with `-u "$ADMIN_USER:$ADMIN_PASS"`); clearing removes only the exact namespace. · Tests: the wiki `anonymous_access: shared` block is validated by `memory_docs_examples::every_wiki_memory_yaml_example_parses_and_validates`. · Verification: checked against `admin.rs` `clear_namespace` (exact match, test `clear_uses_percent_decoded_exact_namespace_and_rejects_wildcards`) and `namespace.rs` `resolve_for`. · Blockers: —

### F4.9 · High · Admin memory endpoints keep parent authentication
- Assessment: Already correct. Routes are nested under `/admin` (`admin/mod.rs` `.nest("/memory", memory_api)`); test `memory_admin_routes_share_parent_authentication` passes in baseline.
- Files/symbols: `admin/mod.rs` `admin_routes`; `memory/admin.rs` `routes`.
- Reported: Do not weaken admin auth. · Decision: — · Depends on: — · Assigned: FEAT-002/FEAT-008 must keep it (new routes nest under the same layer) · Status: Already correct; verified with evidence
- Remediation: New routes (`/admin/config/memory`, `/admin/memory/qdrant/reconcile`) get the same test coverage.
- Acceptance: Auth test extended to new routes.
- Changes: — · Tests: baseline suite · Verification: code reading + baseline test · Blockers: —

---

## F5 · High · Responses API receives no memory functionality

### F5 · High · Parent
- Reported: `/v1/responses` outside the memory lifecycle.
- Assessment: Confirmed; Anthropic/Gemini front doors also lack extraction; native passthrough drops injected memory. Children F5.1–F5.8.
- Files/symbols: `gateway/handlers.rs` `responses_create`, `responses_create_buffered`, `responses_create_stream`, `responses_create_codex_buffered`, `responses_create_codex_stream`, `anthropic_create_buffered`, `anthropic_create_stream`, `gemini_generate_buffered`, `gemini_generate_stream`.
- Decision: §3.5, §3.6, §3.8 · Depends on: FEAT-004, FEAT-005, FEAT-006 · Assigned: FEAT-009 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F5 criteria.
- Changes: F5.1–F5.8, all Fixed and verified (FEAT-009, see children). FEAT-010 (D12) documents Responses coverage. · Tests: see children. · Verification: `cargo test -p ai-gateway --lib gateway::handlers` 120 passed; `--lib memory` 411 passed / 3 ignored; `--test suite memory_` 69 passed (memory_enhancement_integration 21, memory_remediation 48); `--test suite responses_` 38 passed / 1 ignored; `--test suite anthropic_front_door` 30 passed; `--test suite gemini_front_door` 28 passed; `--test suite guardrail_` 60 passed / 5 ignored; `RUSTFLAGS=-D warnings cargo check -p ai-gateway --all-targets` 0 warnings, 0 errors. · Blockers: —

### F5.1 · High · Non-Codex Responses paths: no retrieval/injection
- Assessment: Confirmed. No `preprocess_memory_request` call in `responses_create`.
- Files/symbols: `gateway/handlers.rs` `responses_create` (non-codex arm).
- Reported: No memory for Responses. · Decision: §3.6 · Depends on: — · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Inject into the translated chat request after output cap and before the pre-call guardrail pass.
- Acceptance: Upstream body contains the recalled block; stream and buffered.
- Changes: `responses_create` (non-Codex arm) calls the new `preprocess_responses_memory` on the translated `chat_request` after `apply_request_output_cap` and before `run_pre_call`: identity = authenticated virtual key, mode and project from `X-Obey-Memory-Mode` / `X-Obey-Memory-Project` (`MemoryRequestOptions`), retrieval query from `build_retrieval_query` (FEAT-006) inside `preprocess_memory_request`, under the `MemoryRecall` stall marker. The context is passed to `responses_create_buffered` / `responses_create_stream`, whose `route_request` / `route_request_streaming` calls now run under `scope_memory_write`. · Tests: `memory_remediation::responses_requests_carry_recalled_memory_and_store_new_input_triggers` (buffered and streamed upstream bodies carry `[Recalled memories]` and the seeded fact). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed; `--test suite responses_` 38 passed / 1 ignored. · Blockers: —

### F5.2 · High · Codex Responses path: no memory
- Assessment: Confirmed.
- Files/symbols: `gateway/handlers.rs` `responses_create` (codex arm), `build_codex_envelope`.
- Reported: Codex CLI traffic. · Decision: §3.6 · Depends on: F5.1 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Inject into `chat_translation` before pre-call; prepend the recalled block to `envelope["instructions"]`.
- Acceptance: Envelope instructions carry the block; guardrail sees it.
- Changes: The Codex arm runs `preprocess_responses_memory` on `chat_translation` before its pre-call pass. After pre-call, `memory::remove_injected_block(&mut chat_translation)` takes the block out as pre-call left it (so a guardrail-rebuilt envelope `input` does not carry it twice) and `prepend_codex_instructions` puts it ahead of `envelope["instructions"]` (after the redaction-notice merge). `responses_create_codex_buffered` runs `run_memory_extraction` inline on `responses_output_text`; `responses_create_codex_stream` spawns `spawn_streaming_memory_extraction` once `response.completed` arrived and passes the context on when it falls back to the buffered arm. · Tests: `gateway::handlers::guardrail_seam_tests::codex_envelope_carries_the_recalled_block_in_instructions_only` (block removed from the translation, rebuilt input free of it, instructions = block + blank line + provider instructions; empty instructions case). · Verification: `cargo test -p ai-gateway --lib gateway::handlers` 120 passed. · Blockers: — (no end-to-end Codex harness exists: native Codex dispatch needs an OAuth session; plan 9.5 accepts the merge-helper unit test. Ordering before pre-call is the same code path as F5.4.)

### F5.3 · High · Responses: no extraction, memory mode ignored
- Assessment: Confirmed.
- Files/symbols: as F5.1/F5.2 leaf handlers.
- Reported: Triggers/auto-extract/mode. · Decision: §3.5 · Depends on: FEAT-005 boundary API · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Read `X-Obey-Memory-Mode`; after delivery run explicit + automatic extraction on new input items only (history from `previous_response_id` excluded).
- Acceptance: Trigger phrase in Responses input stored; read-only header prevents it.
- Changes: New `run_memory_extraction` (explicit + automatic, dashboard event; `None` for read-only or a failed explicit pass) is shared with `finalize_memory_response`. Responses buffered paths await it after the response is synthesized; the streamed buffered replay and the pass-through producer (after `response.completed`) use `spawn_streaming_memory_extraction`. `read-only` skips both; `off` builds no context. Boundary = FEAT-005 `new_turn_start`. Integration pass 2 (review R2): the extraction snapshot was taken in `preprocess_memory_request`, before the single Responses pre-call pass, so explicit triggers stored and automatic extraction sent unredacted text. Both arms now call `retake_extraction_snapshot` after a `Proceed` pre-call outcome: `extraction_messages` and `new_turn_start` are rebuilt from the redacted `chat_request` / `chat_translation` with the recalled block removed (on a clone) when memories were injected. · Tests: `responses_requests_carry_recalled_memory_and_store_new_input_triggers` (buffered trigger stored before the response returns; streamed structured `input_text` trigger stored after completion), `responses_read_only_turn_and_previous_response_history_are_not_extracted` (read-only turn stores nothing); (pass 2) `memory_remediation::responses_extraction_stores_and_sends_the_pre_call_redacted_text` (regex pre-call stage with `action: redact` on a contact name no memory detector recognizes: the stored trigger and the automatic-extraction payload contain the `<<PII_…>>` placeholder, never the raw name). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed. Integration pass 2: `--test suite memory_` 72 passed; full suite 5443 / 0 / 25. · Blockers: —

### F5.4 · Critical · Recalled content before provider-bound guardrails
- Assessment: Chat paths already re-run pre-call after injection; Responses must inject before its single pre-call.
- Files/symbols: `gateway/handlers.rs` `responses_create`.
- Reported: Recall cannot bypass guardrails. · Decision: §3.6 · Depends on: F5.1, F5.2 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Ordering as above.
- Acceptance: A blocking pre-call stage matching only recalled content blocks the Responses request.
- Changes: Memory injection runs before the single Responses pre-call pass on both arms (F5.1, F5.2). Integration pass 2 (review R2): extraction now reads the post-pre-call request (see F5.3), so a redacting stage protects memory writes and the extraction model as on the Chat, Anthropic and Gemini front doors. · Tests: `memory_remediation::responses_recalled_memory_is_inspected_by_the_pre_call_guardrail` (regex stage `quartz` with `action: block`; only the recalled memory contains the token: buffered and streamed requests get 403 `guardrail_policy_violation` and the upstream is never called; `X-Obey-Memory-Mode: off` control gets 200); (pass 2) `responses_extraction_stores_and_sends_the_pre_call_redacted_text`. · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed; `--test suite guardrail_` 60 passed / 5 ignored. Integration pass 2: `--test suite memory_` 72 passed. · Blockers: —

### F5.5 · High · Anthropic and Gemini front doors never extract (new)
- Assessment: Confirmed. Those handlers call `preprocess_memory_request` but never `finalize_memory_response`/`spawn_streaming_memory_extraction`.
- Files/symbols: `gateway/handlers.rs` `anthropic_create_buffered`, `anthropic_create_stream`, `gemini_generate_buffered`, `gemini_generate_stream`.
- Reported: (Wave 1; "equivalent endpoints"). · Decision: §3.5 · Depends on: FEAT-005 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Post-delivery extraction on those paths (no response-text feedback).
- Acceptance: Trigger phrase via `/v1/messages` and Gemini stored.
- Changes: `anthropic_create_buffered` and `gemini_generate_buffered` await `run_memory_extraction` after post-call (the stored count now reaches the log row through `with_memory`); `anthropic_create_stream` / `gemini_generate_stream` spawn extraction in the buffered arm and after a successful pass-through stream (assistant text accumulated from `ChatDelta::Text` only). No response-text feedback. · Tests: `memory_remediation::anthropic_and_gemini_front_doors_store_explicit_triggers` (`/v1/messages` buffered and stream, `:generateContent`, `:streamGenerateContent?alt=sse` each store their trigger; a read-only `/v1/messages` turn stores nothing). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed; `--test suite anthropic_front_door` 30 passed; `--test suite gemini_front_door` 28 passed. · Blockers: —

### F5.6 · High · Native passthrough drops injected memory (new)
- Assessment: Confirmed by code reading. `anthropic_passthrough_scope(&raw_body, …)` and the Gemini equivalent post the raw client body; guardrail redactions are mirrored by `apply_request_transforms_to_raw_body`, memory injection is not, yet access metadata and dashboard injection counts are recorded.
- Files/symbols: `gateway/handlers.rs` `anthropic_create_buffered/_stream`, `gemini_generate_buffered/_stream`, `inject_redaction_notice_into_raw_body`.
- Reported: (prior notes). · Decision: §3.6 · Depends on: injected block exposure · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Mirror the recalled block into the raw body (`system` / `systemInstruction`) with the same helper pattern.
- Acceptance: Passthrough upstream body contains the block.
- Changes: `MemoryRequestResult.injected_block` / `MemoryRequestContext.injected_block` record the injected envelope; `memory::extract_injected_block` reads the request's current copy (after pre-call). New `mirror_chat_request_into_raw_body` replaces the four inline redaction-mirroring blocks of the Anthropic/Gemini handlers: when memories were injected it prepends the post-pre-call block to the native carrier (Anthropic `system` string or block array via `inject_redaction_notice_into_raw_body`; Gemini `systemInstruction.parts`, renaming a client `system_instruction` alias first so one carrier exists) before the passthrough scope is created. Redaction transforms are now diffed against the request with the block removed (`memory::remove_injected_block`): before, the injected system message or prefix shifted the positional text slots, so the native body could get client text replaced by the recalled block or the block twice. · Tests: `memory_remediation::gemini_native_passthrough_body_carries_the_recalled_block` (wiremock Gemini `generateContent`: `systemInstruction.parts[0]` = recalled block, `[1]` = client text, contents unchanged); `gateway::handlers::guardrail_seam_tests::native_bodies_carry_the_recalled_block_ahead_of_client_system_text` (Anthropic string and array system with `cache_control` kept; Gemini camelCase, snake_case and missing carrier; nothing injected → body unchanged); `redactions_stay_aligned_with_the_client_body_around_the_recalled_block` (prefix and synthetic placement: redaction mirrored onto the user text, block exactly once); `memory::injector::tests::injected_block_is_extracted_and_removed_for_every_placement`, `injected_block_reflects_later_rewrites_and_ignores_other_messages`. · Verification: `cargo test -p ai-gateway --lib gateway::handlers` 120 passed; `--lib memory` 411 passed / 3 ignored; `--test suite memory_` 69 passed; `--test suite gemini_front_door` 28 passed. · Blockers: — (Anthropic Bedrock Mantle passthrough is not reachable end-to-end from tests: the Mantle base URL is hardcoded, see deviation 2 in `tests/anthropic_front_door_streaming.rs`; the handler-side helper is unit-tested.)

### F5.7 · Medium · Continuation and stored responses
- Assessment: Stored input items come from `extract_input_items(&request)` (original input), so injected memory is not persisted; history from `previous_response_id` must not become extraction candidates.
- Files/symbols: `gateway/handlers.rs` `responses_create_buffered` (`extract_input_items`).
- Reported: Continuation workflows. · Decision: §3.5 · Depends on: F5.3 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Extraction boundary = current request's `input` items only.
- Acceptance: Test with `previous_response_id`: history trigger not re-stored; stored response has no recalled block.
- Changes: The boundary follows the last assistant message of the translated request, so history replayed from `previous_response_id` (stored input and output items) is never extracted. Stored responses keep `extract_input_items(&request)` and the client's `instructions`, so the recalled block never enters history. · Tests: `memory_remediation::responses_read_only_turn_and_previous_response_history_are_not_extracted` (turn 2 with `previous_response_id`: the turn-1 trigger is replayed upstream but not stored; exactly one recalled block upstream; both stored responses' input items contain no `[Recalled memories]` and `instructions` is none). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed. · Blockers: —

### F5.8 · High · Protocol validity for structured input/tools
- Assessment: No Responses feedback exists; must stay that way.
- Files/symbols: Responses synthesis.
- Reported: Payloads/events remain protocol-valid. · Decision: §3.8 · Depends on: F5.1–F5.3 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: No text feedback on Responses; function_call items untouched.
- Acceptance: SSE event sequence test unchanged except upstream content.
- Changes: No Responses path emits feedback; synthesized events and `function_call` output items are not modified by memory; recalled text never reaches client events. · Tests: `responses_requests_carry_recalled_memory_and_store_new_input_triggers` (streamed events contain `response.completed`, no `[Recalled memories]`, no feedback text); the existing `responses_` SSE/translation suites pass unchanged. · Verification: `cargo test -p ai-gateway --test suite responses_` 38 passed / 1 ignored; `--test suite memory_` 69 passed. · Blockers: —

---

## F6 · High · Automatic extraction bypasses routing; unbounded workload

### F6 · High · Parent
- Reported: Direct Bearer POST; no failover/limits/logging; serial, uncapped, full conversations.
- Assessment: Confirmed. Children F6.1–F6.8.
- Files/symbols: `memory/extraction_adapter.rs` `GatewayExtractionAdapter`; `gateway/memory_dispatch.rs` `RoutedMemoryAdapter::extract`; `memory/extractor.rs` `spawn_after_delivery`.
- Decision: §3.7 · Depends on: FEAT-001, FEAT-003, FEAT-004 · Assigned: FEAT-005 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F6 criteria.
- Changes: see children (FEAT-005); FEAT-010 wiki "Automatic Extraction" (payload, routing, internal `memory_extraction` requests, queue capacity/concurrency/per-caller limit/duplicates/drops/timeout, `obey_memory_extraction_*` metrics) with a model-group YAML example. · Tests: see children; the wiki routing example is validated as a full `Config` by `memory_docs_examples::every_wiki_memory_yaml_example_parses_and_validates`. · Verification: see children; wiki checked against `extractor.rs` constants and `MemoryConfig` docs (FEAT-010). · Blockers: —

### F6.1 · High · Direct Bearer POST breaks non-static auth
- Assessment: Confirmed. Non-consolidation requests go to `GatewayExtractionAdapter::extract` (reqwest bearer).
- Files/symbols: `gateway/memory_dispatch.rs` `RoutedMemoryAdapter::extract`.
- Reported: OAuth/Copilot/Codex/Bedrock/Azure fail. · Decision: §3.7 · Depends on: — · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Route through `dispatch_internal_chat` (pinned provider/model or model group).
- Acceptance: Test inverts `auto_extract_requests_bypass_the_router`: request appears in logs with `client_protocol = memory_extraction`.
- Changes: `RoutedMemoryAdapter::extract` sends every request through `handlers::dispatch_internal_chat` (consolidation → `RequestOrigin::MemoryConsolidation`, extraction → new `RequestOrigin::MemoryExtraction`); the router applies the provider's own authentication. `RoutedMemoryAdapter::new(dispatch)` no longer takes the config; `MemoryRuntimeDeps.config_arc` removed. The direct reqwest path of `GatewayExtractionAdapter` (fields, `new`, `resolve_provider`, `MemoryExtractionProvider` impl) is deleted; it is now a unit struct holding `build_request_body`, `parse_provider_payload`, `is_consolidation_request` and the prompts. · Tests: `gateway::memory_dispatch::tests::auto_extract_requests_route_through_the_router` (replaces `auto_extract_requests_bypass_the_router`; outcome row `client_protocol = memory_extraction`). · Verification: `cargo test -p ai-gateway --lib gateway::memory_dispatch` 8 passed. · Blockers: —

### F6.2 · High · No routing, failover, limits, logging
- Assessment: Confirmed by existing test asserting zero log rows.
- Files/symbols: `gateway/handlers.rs` `dispatch_internal_chat`; `active_requests.rs` `RequestOrigin`.
- Reported: Bypass. · Decision: §3.7 · Depends on: F6.1 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: `RequestOrigin::MemoryExtraction` ("memory_extraction"); one rate token per upstream call (ADR 0002).
- Acceptance: Failover test (primary 500 → backup) and rate-token test.
- Changes: `active_requests.rs` `RequestOrigin::MemoryExtraction` (label "memory extraction", log protocol `memory_extraction`, serde `memory_extraction`); `write_request_log` drops the request body for `memory_extraction` rows as for `memory_consolidation` (conversation text sent for extraction stays out of logs.db); `dispatch_internal_chat` deadline warning is origin-neutral ("internal request exceeded the gateway deadline", field `origin`). Dashboard: `memory_extraction` protocol filter option, badge and origin label. · Tests: `gateway::memory_dispatch::tests::auto_extract_requests_route_through_the_router` (model-group route, primary 500 → backup, `#attempt` row `upstream_http_500` for primary, outcome row from backup with the same trace id, primary limiter debited exactly 1 token for 1 upstream request, no request body in logs.db); `active_requests::tests::origin_is_omitted_for_client_requests_and_serialized_when_set`; ADR 0002 guards unchanged. · Verification: `cargo test -p ai-gateway --lib gateway::memory_dispatch` 8 passed; `cargo test -p ai-gateway --lib active_requests` 19 passed; `cargo test -p ai-gateway --lib router::router` 270 passed; `cargo test -p ai-gateway --test suite request_outcome_logging::` 7 passed. · Blockers: —

### F6.3 · High · Unbounded background queue
- Assessment: Confirmed. One `tokio::spawn` per response, all waiting on `Semaphore::new(1)`.
- Files/symbols: `memory/extractor.rs` `spawn_after_delivery`, `provider_semaphore`.
- Reported: No queue cap. · Decision: §3.7 · Depends on: — · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Bounded mpsc queue + fixed worker pool; overflow dropped with metric and warning.
- Acceptance: Flood test: queue length never exceeds capacity; drops counted.
- Changes: `extractor.rs` private `ExtractionQueue` owned by `MemoryExtractor`: one tokio `mpsc::channel(auto_extract_queue_capacity)` and `auto_extract_max_concurrent` workers, started on the first job, aborted when the queue drops; `MemoryExtractor::try_enqueue(job) -> EnqueueOutcome {Queued, Duplicate, NamespaceLimit, Full, Disabled, InsufficientTurns}` never waits; a full queue drops the job with a content-free warning and `obey_memory_extraction_jobs_total{outcome="queue_full"}`; per-call timeout `auto_extract_timeout_seconds`; no automatic retry. Config `auto_extract_queue_capacity` (default 64, 1..=1024) and `auto_extract_max_concurrent` (default 1, 1..=8); `MemorySystem::reload` calls `configure_queue` (a change closes the channel: current workers drain and exit, the next job starts the new channel; jobs still draining count against the new capacity). `spawn_after_delivery`, `AsyncExtractionSchedule`, `AsyncExtractionSkipReason`, `AsyncExtractionOutcome` and the provider semaphore are removed. Admin panel: `mem-extract-queue-capacity`, `mem-extract-max-concurrent`. · Tests: `memory::extractor::tests::queue_rejects_duplicates_caller_overflow_and_a_full_queue`, `automatic_extraction_is_background_owned_and_concurrency_bounded`, `async_provider_failure_and_timeout_are_non_fatal`, `provider_timeout_is_retunable_after_construction`; `memory::tests::reload_resizes_the_extraction_queue`, `configured_adapter_is_used_for_background_extraction`; `memory::config::tests::auto_extract_queue_settings_are_range_checked`; `tests/memory_remediation.rs` `request_flood_keeps_the_extraction_queue_bounded_and_counts_drops`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_ -- --nocapture` 59 passed, flood: 500 turns with capacity 3 and a 5 s extraction upstream → queued 4, queue_full 496, maximum queue depth 3, 1 upstream extraction call during the flood. UI: chrome-devtools (see F6.8). · Blockers: —

### F6.4 · High · Complete conversations resent
- Assessment: Confirmed (same root as F3.2).
- Files/symbols: `memory/mod.rs` `schedule_automatic_extraction`.
- Reported: Cost growth. · Decision: §3.7 · Depends on: F3.2 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: See F3.2.
- Acceptance: Payload-size measurement recorded in FEAT findings.
- Changes: See F3.2. · Tests: `memory::extractor::tests::provider_payload_size_does_not_grow_with_history`. · Verification: extraction request body 2,571 bytes for 2 and for 200 history messages; the previous full-conversation payload would be 2,572 and 22,759 bytes (recorded in FEAT-005 findings). Duplicate turns are not re-sent (F6.7) and one provider call per accepted job, no retry. · Blockers: —

### F6.5 · High · Recursion prevention for internal extraction
- Assessment: Partially correct. `dispatch_internal_chat` scopes `INTERNAL_REQUEST_TAG`; the router skips compression and the memory hook. Handler-level memory is not reached by internal calls (they bypass HTTP handlers).
- Files/symbols: `router/router.rs` `scope_internal_request`, `current_internal_request_tag`.
- Reported: Prevent recursion. · Decision: §3.7 · Depends on: F6.1 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Keep the tag on extraction dispatch; test that no memory write/retrieval happens inside it.
- Acceptance: Test with memory enabled: extraction dispatch creates no extraction job.
- Changes: Extraction goes through `dispatch_internal_chat`, which runs routing in `scope_internal_request(MEMORY_EXTRACTION_INTERNAL_TAG)` (router skips compression and the memory hook) and never reaches the HTTP handlers (no retrieval, injection, explicit or automatic extraction); queue workers are spawned tasks, so no `MemoryWriteScope` task-local is inherited either. · Tests: `gateway::memory_dispatch::tests::internal_extraction_dispatch_enqueues_no_extraction_job` (memory + auto-extract enabled; one client turn → `queued` 1, `completed` 1, one upstream extraction call, one stored memory, exactly one `memory_extraction` outcome row next to the chat row); `router::router::tests::internal_scope_skips_memory_hook_with_memory_system_attached`. · Verification: `cargo test -p ai-gateway --lib gateway::memory_dispatch` 8 passed; `cargo test -p ai-gateway --lib router::router` 270 passed. · Blockers: —

### F6.6 · High · Extraction failure must not fail primary inference
- Assessment: Currently correct (spawned after delivery; errors logged). Must stay true with the queue.
- Files/symbols: `gateway/handlers.rs` `finalize_memory_response`.
- Reported: Keep primary inference available. · Decision: §3.7 · Depends on: F6.3 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Enqueue is non-blocking; failures are metrics only.
- Acceptance: Extraction provider 500 → client still 200.
- Changes: `try_enqueue` is synchronous and non-blocking; the job runs on a queue worker after the response; provider failures, timeouts and storage errors end as `provider_failed` / `timed_out` metrics plus a content-free warning (error class only). · Tests: `tests/memory_remediation.rs` `extraction_provider_failure_leaves_the_client_response_unchanged` (extraction upstream 500 → client 200 with the upstream answer, `provider_failed` 1, one extraction call, nothing stored); `memory::extractor::tests::async_provider_failure_and_timeout_are_non_fatal`. · Verification: `cargo test -p ai-gateway --test suite memory_` 59 passed; `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored. · Blockers: —

### F6.7 · Medium · No dedupe, fairness, overload observability
- Assessment: Confirmed.
- Files/symbols: `memory/extractor.rs`; `memory/metrics.rs`.
- Reported: Dedupe/fairness/overload handling. · Decision: §3.7 · Depends on: F6.3 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Job key (namespace + hash of new messages) dedupe; per-namespace queued-job cap; metrics `obey_memory_extraction_jobs_total{outcome}` and queue depth.
- Acceptance: Duplicate enqueue rejected; per-namespace cap enforced; metrics exported.
- Changes: Dedupe key = SHA-256 over the namespace (user + context scope), the new messages and the response (length-prefixed fields), held while the job is queued or running; at most `MAX_QUEUED_JOBS_PER_NAMESPACE` = 4 queued jobs per caller (`ResolvedNamespace::user_scope`); `memory/metrics.rs` `obey_memory_extraction_jobs_total{outcome="queued|duplicate|namespace_limit|queue_full|completed|provider_failed|timed_out|stale"}` and gauge `obey_memory_extraction_queue_depth` (jobs waiting for a worker). · Tests: `memory::extractor::tests::queue_rejects_duplicates_caller_overflow_and_a_full_queue` (running and queued duplicates, 4-job caller cap, other namespace with the same text accepted, full at capacity 5, depth gauge, key released after completion); `memory::metrics::tests::prometheus_names_and_exact_bounded_labels_are_stable` (8 outcome labels, gauge TYPE line). · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored. · Blockers: —

### F6.8 · Medium · No model-group routing option for auto-extract
- Assessment: Confirmed (consolidation has `consolidation_model_group`).
- Files/symbols: `memory/config.rs`.
- Reported: Failover must operate. · Decision: §3.7 · Depends on: F6.1 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: `auto_extract_model_group` (wins over provider/model) with validation and admin control.
- Acceptance: Validation and routing tests.
- Changes: `MemoryConfig.auto_extract_model_group` (default empty) and `resolve_auto_extract_route() -> Option<ConsolidationRoute>` (group wins, else the pinned pair); `validate` / `validate_with_provider_names` require and resolve `auto_extract_provider`/`auto_extract_model` only without a group; `config/validation.rs` rejects an unknown group as `memory.auto_extract_model_group` (mirrors `consolidation_model_group`). Admin panel `mem-extract-model-group` select filled from the model groups like `mem-consolidation-model-group`. · Tests: `memory::config::tests::auto_extract_model_group_replaces_the_pair_and_wins_routing`; `config::validation::tests::memory_auto_extract_model_group_must_name_a_configured_group`; routing via the group in `gateway::memory_dispatch::tests::auto_extract_requests_route_through_the_router` and `internal_extraction_dispatch_enqueues_no_extraction_job`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored (includes the validation test); `cargo test -p ai-gateway --lib gateway::memory_dispatch` 8 passed; `cargo test -p ai-gateway --test suite xss_lint::` 6 passed. UI: chrome-devtools against a local debug build (127.0.0.1:18095, temp config + `AI_GATEWAY_DATA_DIR`, removed afterwards): the three controls show the YAML values (group `extract-group`, capacity 16, concurrency 2); clearing the group sent `PATCH {changes:{auto_extract_model_group:"", ...}}` → 400 (provider/model required without a group); capacity 32 + concurrency 3 sent `PATCH {changes:{auto_extract_max_concurrent:3, auto_extract_queue_capacity:32}}` → 200, live config and saved YAML updated; unknown group → 400 naming `memory.auto_extract_model_group`; dashboard offers the "Memory extraction" protocol filter with no console errors; the only admin console errors were those 400s and the known 400 from `POST /admin/providers/models` (dummy provider). · Blockers: —

---

## F7 · Critical · Qdrant searches do not filter by namespace

### F7 · Critical · Parent
- Reported: Unfiltered vector search; privacy and top-k starvation.
- Assessment: Confirmed. Children F7.1–F7.5.
- Files/symbols: `memory/vector.rs` `MemoryVectorTier::search`, `QdrantMemoryVectorTier::search`; `memory/injector.rs` `retrieve_with_vector_fallback`.
- Decision: §3.10 · Depends on: FEAT-004 · Assigned: FEAT-007 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F7 criteria.
- Changes: FEAT-007 (see children). Lexical fallback on vector failure or timeout keeps the SQLite namespace scope unchanged (`retrieve_with_vector_fallback` returns the lexical candidates). · Tests: see children. · Verification: F7.1–F7.5 Fixed and verified; F7.4 closed by the live Qdrant run in integration pass 2 (review finding R1). · Blockers: —

### F7.1 · Critical · Search API has no namespace parameter
- Assessment: Confirmed. `search(query, limit)`; `SearchPointsBuilder` without filter.
- Files/symbols: `memory/vector.rs`.
- Reported: Unfiltered queries. · Decision: §3.10 · Depends on: — · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: `search(query, namespaces, limit)` with a `Filter` of `namespace` keyword matches; empty namespace list returns no results (no unfiltered fallback).
- Acceptance: Filter-construction unit test inspects the built `Filter`; recording tier test sees namespaces.
- Changes: `memory/vector.rs`: `MemoryVectorTier::search(&self, query, namespaces: &[String], limit)`; `pub(crate) fn namespace_filter(&[String]) -> Option<Filter>` = `Filter::should` of `Condition::matches("namespace", MatchValue::Keyword(ns))` per non-empty namespace (explicit `Keyword`: the `From<String>` conversion would turn a value with whitespace into a full-text match); `QdrantMemoryVectorTier::search` returns `Ok(vec![])` for `None` before embedding or calling Qdrant; `search_request` always sets the filter. `VectorMatch` gains `namespace: Option<String>` from the payload (no longer `Copy`). Every implementer updated (memory/mod.rs fakes and `test_support::RecordingVectorTier`, which now records `searches`; injector, consolidation, tests/memory_enhancement_integration.rs, tests/memory_remediation.rs). · Tests: `memory::vector::tests::namespace_filter_is_a_should_of_keyword_matches`, `search_request_always_carries_the_namespace_filter`, `empty_namespaces_search_nothing_and_call_nothing` (wiremock embedding server receives 0 requests, Qdrant at an unreachable port is never called), `memory::tests::request_vector_search_uses_the_sqlite_namespace_pair`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --test suite memory_` 60 passed / 0 failed. · Blockers: —

### F7.2 · High · Top-k starvation
- Assessment: Confirmed. Limit 50 across all tenants, then post-filter.
- Files/symbols: `memory/injector.rs` `retrieve_with_vector_fallback`.
- Reported: Unrelated namespaces consume top-k. · Decision: §3.10 · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Server-side filter.
- Acceptance: Fake tier with 100 foreign-namespace hits still returns the caller's matches.
- Changes: The limit of 50 now applies inside the caller's namespace pair (server-side filter, F7.1). · Tests: `memory::injector::tests::vector_search_is_scoped_to_the_namespace_pair_and_foreign_hits_cannot_starve_it` (fake tier that filters and truncates like Qdrant; 100 foreign points at score 0.99 outrank the caller's two; both caller entries are returned and the tier saw `["user::vk-alpha", "project::vk-alpha::repo"]`). · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F7.3 · High · Revalidation against SQLite
- Assessment: Partially correct. `get_entries_by_ids` drops superseded and missing rows; namespace post-filter exists.
- Files/symbols: `memory/store.rs` `get_entries_by_ids`; `memory/injector.rs`.
- Reported: Ineligible entries must not be injected. · Decision: §3.10 · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Keep both checks (defense in depth) and add regression tests.
- Acceptance: Deleted/superseded/foreign ids returned by the tier are never injected.
- Changes: `retrieve_with_vector_fallback` keeps the SQLite checks (`get_entries_by_ids` drops missing and superseded rows; the namespace post-filter drops foreign rows) and adds a payload pre-filter: a match whose payload namespace is outside the requested pair is not loaded. · Tests: `memory::injector::tests::deleted_superseded_and_foreign_ids_from_the_tier_are_never_injected` (a tier ignoring the filter returns a deleted id, a superseded id, a foreign id without payload namespace, a foreign id with payload namespace and an unknown id; only the eligible entry is returned). · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F7.4 · High · Payload index and migration
- Assessment: `index()` already writes `namespace` payload, so existing points are filterable; no payload index exists.
- Files/symbols: `memory/vector.rs` `ensure_collection`, `index`.
- Reported: Existing collections must migrate safely. · Decision: §3.10, §11 · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Idempotently create a keyword payload index on `namespace`; points without the payload are excluded by the filter and re-indexed by reconciliation (F16.6). Collections are never dropped.
- Acceptance: Init on an existing collection creates the index without data loss (live Qdrant test `#[ignore]`).
- Changes: `QdrantMemoryVectorTier::ensure_collection` ends with `ensure_namespace_index`: `create_field_index(CreateFieldIndexCollectionBuilder::new(collection, "namespace", FieldType::Keyword).wait(true))` (qdrant-client 1.20 API checked in Context7 `/qdrant/rust-client` and the 1.20.0 source) on new and existing collections; a gRPC `AlreadyExists` or an "already exists" message is success. Nothing is dropped. · Tests: `memory::vector::tests::live_qdrant_filters_by_namespace_and_indexes_the_payload` (`#[ignore]`, reads `QDRANT_TEST_URL` and optional `QDRANT_TEST_API_KEY`: indexes 1 own + 5 foreign points, a filtered search returns only the own point, re-initialising on the existing collection keeps the data and `payload_schema` contains `namespace`; deletes its temporary collection). Integration pass 2 (R1): the test now also drops the `namespace` index right after the first init to emulate a collection from before the index, checks `payload_schema` lacks it, and after the namespace delete re-initialises (index created on the existing collection, the remaining point is still found by the filtered search) and initialises once more (the "already exists" path). · Verification: Integration pass 1: not run (no Qdrant, Docker daemon down). Integration pass 2: Qdrant 1.16.1 in Docker (`docker run -d --rm --name obey-memory-qdrant-test -p 127.0.0.1:6333:6333 -p 127.0.0.1:6334:6334 qdrant/qdrant:latest`); `$env:QDRANT_TEST_URL="http://localhost:6334"; cargo test -p ai-gateway --lib memory::vector::tests::live_qdrant -- --ignored` → 1 passed / 0 failed on `9b544e6` (test as written) and 1 passed / 0 failed with the extended test; it also passed inside the pass 2 `--ignored` run. · Blockers: —

### F7.5 · High · Tests must inspect actual filters
- Assessment: None exist.
- Files/symbols: `memory/vector.rs` tests.
- Reported: Inspect Qdrant request filters. · Decision: §3.10 · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Unit test on the request builder; optional live test against a Qdrant container (`#[ignore]`).
- Acceptance: Test passes; ignored live test documented.
- Changes: `search_request` builds the `SearchPoints` the tier sends, so tests inspect the real request. · Tests: `memory::vector::tests::search_request_always_carries_the_namespace_filter` (`request.filter == Some(namespace_filter(..))`, limit and threshold), `namespace_filter_is_a_should_of_keyword_matches` (only `should`, one `FieldCondition` on key `namespace` with `MatchValue::Keyword` per namespace); ignored live test documented under F7.4. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

---

## F8 · High (documentation) · Wiki documents an unsupported memory type

### F8 · High · Parent
- Reported: Wiki lists Correction; enum is preference/fact/context/decision.
- Assessment: Confirmed. Children F8.1–F8.3.
- Files/symbols: `memory/mod.rs` `MemoryType`; `memory/store.rs` CHECK constraint; `memory/extraction_adapter.rs` `EXTRACTION_SYSTEM_PROMPT`; `index.html` `mem-create-type`; wiki.
- Decision: — · Depends on: — · Assigned: FEAT-010 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F8 criteria.
- Changes: F8.1–F8.3 (FEAT-010). · Tests: see children. · Verification: every child Fixed and verified (FEAT-010). · Blockers: —

### F8.1 · High · Wiki type table wrong
- Assessment: Confirmed (wiki "Correction" row; "Create Memory Entry — … or corrections").
- Files/symbols: `wiki/Persistent-Memory.md`.
- Reported: Correction listed. · Decision: — · Depends on: — · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Document the four types; explain correction via PATCH edit and supersede.
- Acceptance: Wiki matches enum.
- Changes: Wiki "Memory Types" lists `preference`, `fact`, `context`, `decision` (namespace placement, decay multiplier) and states that `correction` is rejected; new "Correcting a memory" (PATCH edit, supersede, delete); the "Create Memory Entry … or corrections" text is gone; README feature bullet and `POST /admin/memory/entries` row name the four types. · Tests: `memory::admin::tests::supported_memory_types_are_accepted_and_correction_is_rejected`. · Verification: wiki checked against `MemoryType` (mod.rs) and `namespace_for_type`/`apply_decay`; `cargo test -p ai-gateway --lib memory::admin` 29 passed. · Blockers: —

### F8.2 · Medium · Type consistency across layers
- Assessment: Enum, CHECK constraint, prompt, admin form options, search filter, `update_entry` agree on four types. `parse_response` maps unknown provider types to `Fact` (lenient parsing, non-regression list).
- Files/symbols: see parent.
- Reported: Verify consistency. · Decision: — · Depends on: — · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Retained test enumerating the four types through admin create.
- Acceptance: Test passes.
- Changes: New retained test (no product change): each of the four types is created through `POST /admin/memory/entries` (201, `memory_type` echoed) and the listing holds exactly those four afterwards. · Tests: `memory::admin::tests::supported_memory_types_are_accepted_and_correction_is_rejected`. · Verification: `cargo test -p ai-gateway --lib memory::admin` 29 passed / 0 failed. · Blockers: —

### F8.3 · Medium · Unsupported type error is actionable
- Assessment: Likely correct (serde `unknown variant` via `JsonRejection::body_text`); needs a retained test.
- Files/symbols: `memory/admin.rs` `create_entry`, `edit_entry`.
- Reported: `correction` → 400. · Decision: — · Depends on: — · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Test asserts 400 and message lists accepted values.
- Acceptance: Test passes.
- Changes: Behavior already correct (serde `unknown variant` through `JsonRejection::body_text`); retained test added. · Tests: `memory::admin::tests::supported_memory_types_are_accepted_and_correction_is_rejected` asserts, for `POST /admin/memory/entries` and `PATCH /admin/memory/entries/{id}` with `memory_type: "correction"`: 400 `invalid_request`, message contains `correction` and each of `` `preference` ``, `` `fact` ``, `` `context` ``, `` `decision` ``, nothing stored. · Verification: `cargo test -p ai-gateway --lib memory::admin` 29 passed / 0 failed. · Blockers: —

---

## F9 · Medium · Lexical retrieval queries are unbounded without Qdrant

### F9 · Medium · Parent
- Reported: `retrieval_query_max_chars` only via Qdrant; whole conversation → FTS MATCH with unbounded OR terms.
- Assessment: Confirmed. Children F9.1–F9.5.
- Files/symbols: `gateway/handlers.rs` `preprocess_memory_request`, `truncate_query_tail`; `memory/store.rs` `fts_query_from_user_text`.
- Decision: §3.9 · Depends on: FEAT-004 · Assigned: FEAT-006 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F9 criteria.
- Changes: F9.1–F9.5 fixed (FEAT-006); FEAT-010 wiki "Lexical retrieval" (newest-user-first query bounded by `memory.retrieval_query_max_chars`, term/stopword/byte caps) and "Vector retrieval" (embedding query = leading `qdrant.retrieval_query_max_chars` of the same text; the smaller limit governs). · Tests: see children. · Verification: children Fixed and verified; wiki checked against `handlers.rs` `build_retrieval_query`, `store.rs` `fts_query_from_user_text`, `injector.rs` `embedding_query` (FEAT-010). · Blockers: —

### F9.1 · Medium · Cap is 0 without Qdrant
- Assessment: Confirmed (`map_or(0, …)`).
- Files/symbols: `gateway/handlers.rs` `preprocess_memory_request`.
- Reported: Qdrant-disabled unbounded. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Top-level `memory.retrieval_query_max_chars` (default 4096) for lexical; `qdrant.retrieval_query_max_chars` keeps governing the embedding query; documented precedence.
- Acceptance: Qdrant-disabled test bounds query length.
- Changes: New `MemoryConfig.retrieval_query_max_chars: usize` (default 4096, validated 1..=65536 as `memory.retrieval_query_max_chars`) bounds the lexical query with or without Qdrant; `preprocess_memory_request` reads it (the `qdrant.map_or(0, …)` cap is gone). Precedence (doc comments on both fields, admin hints): the embedding query is the same text cut to its first `qdrant.retrieval_query_max_chars` characters (`0` = no extra cap), so the smaller limit governs vector retrieval; existing Qdrant configs keep their meaning as an embedding cap. Admin control `mem-retrieval-query-max-chars` (1–65536) next to the namespace cap; the Qdrant control is relabelled "Embedding Query Max Characters". · Tests: `memory::config::tests::lexical_retrieval_query_limit_defaults_and_is_range_checked`; `gateway::handlers::tests::retrieval_query_is_bounded_for_long_conversations` (401 messages of 5,000 chars → exactly 4,096 chars, newest first); `tests/memory_remediation.rs::lexical_retrieval_without_qdrant_uses_bounded_recent_user_text` (Qdrant disabled: a memory matching only a user turn beyond the 4,096-char budget is not injected; the same question inside the budget recalls it). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --lib gateway::handlers::tests` 99 passed; `cargo test -p ai-gateway --test suite memory_` 60 passed; chrome-devtools (local debug build, temp config): control shows the YAML value 1200; Save Memory Config sent `PATCH /admin/config/memory {changes:{retrieval_query_max_chars:2500}}` → 200, live config and saved YAML updated; value 0 → 400 naming `memory.retrieval_query_max_chars`, live value unchanged. · Blockers: —

### F9.2 · Medium · No term or expression cap
- Assessment: Confirmed.
- Files/symbols: `memory/store.rs` `fts_query_from_user_text`.
- Reported: Tens of thousands of OR terms. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Deduplicate, drop stopwords and 1-char tokens, cap terms (32) and expression bytes; keep quoting.
- Acceptance: 100k-word input yields ≤32 terms; construction time bounded.
- Changes: `fts_query_from_user_text(query, FtsMode) -> Option<FtsQuery {expression, terms}>`: whitespace split, non-alphanumeric edges trimmed, case-insensitive dedupe in input order (first spelling kept), `FtsMode::Retrieval` drops one-character tokens and a 180-word English stopword list (sorted, binary search; `’` folded to `'`), at most 32 terms (`MAX_FTS_QUERY_TERMS`) and 2,048 expression bytes (`MAX_FTS_EXPRESSION_BYTES`; a term that does not fit is skipped, not cut), quoting unchanged. One pass over the input, early exit at 32 terms. · Tests: `memory::store::tests::fts_query_builder_caps_terms_and_expression_bytes` (100,000 distinct words → 32 terms, ≤2,048 bytes, built in 43.7 µs; 100,000 stopword/duplicate/1-char words → 2 terms in 13.2 ms; 40 × 120-char tokens → 16 terms, 2,012 bytes; a 5,000-char token is skipped); `retrieval_drops_stopwords_and_short_tokens_but_admin_search_keeps_them`. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed / 0 failed / 2 ignored (timings from `-- --nocapture` on the cap test, debug test profile). · Blockers: —

### F9.3 · Medium · Query uses every message, not current intent
- Assessment: Confirmed (all messages incl. system/assistant joined).
- Files/symbols: `gateway/handlers.rs` `preprocess_memory_request`.
- Reported: Prefer current user intent. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Newest user message first, then bounded recent user context; exclude system and gateway-injected text.
- Acceptance: Test: system prompt words never appear in the FTS expression.
- Changes: `handlers::build_retrieval_query(request, max_chars)` replaces the all-messages join: role `user` messages only (system, developer, assistant and tool never count, so system prompts, recalled-memory blocks and model output stay out), newest first, then older ones newest → oldest while the budget lasts; newline separators count; a message that does not fit keeps its leading characters. The 32-term cap therefore takes the newest intent first. · Tests: `gateway::handlers::tests::retrieval_query_lists_newest_user_text_first_and_skips_other_roles` (system/assistant/tool/developer words and `[Recalled memories]` absent; array content parts included; separator accounting); integration test above (a memory matching only the system prompt is never injected). · Verification: `cargo test -p ai-gateway --lib gateway::handlers::tests` 99 passed; `cargo test -p ai-gateway --test suite memory_` 60 passed. · Blockers: —

### F9.4 · Low · Unicode boundary safety
- Assessment: `truncate_query_tail` is char-safe; new builder must stay char-safe.
- Files/symbols: `gateway/handlers.rs` `truncate_query_tail`.
- Reported: Handle Unicode safely. · Decision: §3.9 · Depends on: F9.2 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Property test on multibyte input.
- Acceptance: Property test passes.
- Changes: `build_retrieval_query` cuts with `char_indices` (never inside a character); the embedding cut `injector::embedding_query` likewise; the builder only slices at `trim_matches` boundaries. · Tests: property tests `memory::store::tests::fts_query_builder_is_unicode_safe_and_bounded` (arbitrary `\PC{0,600}` text in both modes: ≤32 terms, ≤2,048 bytes, terms start/end alphanumeric and are case-insensitively distinct, `retrieve` and `search_entries` accept the expression) and `gateway::handlers::tests::retrieval_query_stays_within_budget_on_char_boundaries` (arbitrary roles/text, budget 0..400: ≤ budget chars, starts with the newest user text's leading chars); `retrieval_query_is_bounded_for_long_conversations` (`é`/`界` input); `injector::tests::embedding_query_keeps_leading_characters_on_char_boundaries`. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed; `--lib gateway::handlers::tests` 99 passed. · Blockers: —

### F9.5 · Low · Admin search uses the same builder
- Assessment: `search_entries_sorted` calls `fts_query_from_user_text`.
- Files/symbols: `memory/store.rs` `search_entries_sorted`.
- Reported: Malformed/hostile input. · Decision: §3.9 · Depends on: F9.2 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Same caps; existing special-character tests keep passing.
- Acceptance: `search_with_fts5_special_characters_never_panics` and new cap test pass.
- Changes: `search_entries_sorted` builds with `FtsMode::AdminSearch`: the same 32-term / 2,048-byte caps and quoting, but stopwords and one-character tokens are kept because an administrator typed them. · Tests: `search_with_fts5_special_characters_never_panics`, `fts_syntax_errors_map_to_config_not_silent_fallback` (expression assertion unchanged: `"a""b" OR "AND" OR "c"`) and the other `search_*` tests pass unchanged; new `admin_search_applies_the_same_caps_to_huge_queries` (100,001-word query → OK, the matching entry found). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

---

## F10 · Medium · Lexical relevance is effectively discarded

### F10 · Medium · Parent
- Reported: One shared common word injects unrelated memories.
- Assessment: Confirmed. Children F10.1–F10.4.
- Files/symbols: `memory/store.rs` `retrieve`, `normalize_fts_rank`; `memory/injector.rs` `merge_retrieval_scores`.
- Decision: §3.9 · Depends on: F9 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F10 criteria.
- Changes: F10.1–F10.4 fixed (FEAT-006). · Tests: see children. · Verification: every F10 criterion is covered by the children's fixtures (incidental matches not injected, strong outranks weak, lexical-only, vector-only and hybrid ranking, token budget). · Blockers: —

### F10.1 · Medium · bm25 normalized to ≈1
- Assessment: Confirmed. For negative bm25 r, `-r/(-r+1e-6)` ≈ 1.
- Files/symbols: `memory/store.rs` `normalize_fts_rank`.
- Reported: Relevance discarded. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Relative normalization within the candidate set (best = 1) plus matched-term coverage; minimum lexical relevance gate.
- Acceptance: Ranking fixtures: strong match outranks incidental.
- Changes: FTS5 `bm25()` (negative, lower is better; FTS5 clamps IDF of terms in more than half the rows to 1e-6) is now used as `relative_bm25 = bm25 / best_bm25` (best candidate = 1.0). Coverage = distinct query terms the row matched / query terms, counted exactly with one per-term `MATCH` restricted to the candidate rowids (`matched_term_counts`, ≤32 queries). Eligibility: ≥1 matched term and `relative_bm25 ≥ minimum_relevance_threshold` (default 0.2, replacing the 0.25 cutoff on the final score). Ranking: `memory/scoring.rs::rank_score = relative_bm25 × (0.5 + 0.5 × coverage) × max(relevance_score, 0.05) × (0.5 + 0.5 / (1 + 0.1 × days_since_access)) × scope_boost(1.5 context)`; store.rs calls it (inline formula and `normalize_fts_rank` removed; `compute_score` replaced by `rank_score`/`ranked_score`; `CONTEXT_SCOPE_BOOST` lives in scoring.rs). `ScoredMemory` gains `lexical_score` (relative bm25 × coverage factor) and `vector_score`. · Tests: `memory::store::tests::retrieval_threshold_drops_weak_relative_matches` (bm25 derived by hand: weak row ≈ 0.151 of the strong one → excluded at 0.2, included at 0.1 with lexical_score ≈ 0.0947); `strong_matches_outrank_incidental_ones_and_stopwords_never_match`; `retrieval_ranks_normalized_fts_relevance_descending` (unchanged); `memory::scoring::tests::relative_bm25_scales_against_the_best_candidate`, `importance_and_recency_have_floors_so_strong_matches_stay_ranked`, property `score_composes_formula_for_valid_inputs`; `memory::property_tests` scoring properties moved to `rank_score` with the new expected formula. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed / 0 failed / 2 ignored. · Blockers: —

### F10.2 · Medium · Stopword matches
- Assessment: Confirmed.
- Files/symbols: `memory/store.rs` `fts_query_from_user_text`.
- Reported: `the` injects memories. · Decision: §3.9 · Depends on: F9.2 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Stopword removal; coverage threshold.
- Acceptance: Query sharing only stopwords injects nothing.
- Changes: Retrieval queries drop the 180-word stopword list and one-character tokens (F9.2), so a stopword-only query builds no FTS query; coverage weights partial matches (F10.1). Coverage is a ranking factor, not an eligibility gate (the eligibility gate is ≥1 matched non-stopword term plus relative bm25 ≥ 0.2, as planned). · Tests: `strong_matches_outrank_incidental_ones_and_stopwords_never_match` (`"the on all"`, `"It is THE one, a b c"`, `"what's on? and the"` retrieve nothing even with threshold 0.0; a row sharing only "deployment" with the query has relative bm25 ≈ 1e-6 and is excluded by default); integration `lexical_retrieval_without_qdrant_uses_bounded_recent_user_text`. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed; `--test suite memory_` 60 passed. · Blockers: —

### F10.3 · Medium · Hybrid merge inflates weak matches
- Assessment: Confirmed. Lexical scores normalized to the set maximum; vector-only additions unconditioned.
- Files/symbols: `memory/injector.rs` `merge_retrieval_scores`.
- Reported: Vector-assisted retrieval meaningful. · Decision: §3.9 · Depends on: F10.1 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Merge absolute normalized lexical relevance and vector similarity; final minimum score.
- Acceptance: Fixtures for lexical-only, vector-only, hybrid.
- Changes: `merge_retrieval_scores(lexical, vector_entries, fts_weight, vector_weight, context_scope, now)`: relevance = `fts_share × lexical_score + vector_share × similarity` (weights normalized to sum 1; no rescaling to the set maximum; similarity already ≥ `similarity_threshold`, clamped to [0, 1]), times the same importance × recency × scope factor (`scoring::ranked_score`); candidates below 0.1 dropped, best 50 kept, ties ordered by id. `retrieve_with_vector_fallback` passes the namespace's context scope and `Utc::now()`. The embedding query is `injector::embedding_query(query, qdrant.retrieval_query_max_chars)` (leading characters of the newest-first lexical query). · Tests: `memory::injector::tests::hybrid_merge_combines_absolute_relevance_and_drops_weak_candidates` (expected 0.94 / 0.48 / 0.231 order derived by hand; weak lexical 0.08 and decayed vector 0.023 dropped; a weak lexical-only set is no longer inflated; context boost 1.5; invalid weights keep lexical); `hybrid_and_vector_only_retrieval_rank_through_a_fake_tier` (fake tier: hybrid 0.777 > 0.492, other-namespace match dropped; vector-only ranks by similarity); `memory::tests::normalized_merge_uses_normalized_weight_sum` (rewritten with the importance factor), `vector_retrieval_failure_returns_fts_unchanged` (unchanged); lexical-only: `memory::tests::lexical_only_injection_ranks_old_strong_matches_within_the_budget`. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

### F10.4 · Medium · Deterministic ranking evidence
- Assessment: None.
- Files/symbols: `memory/store.rs` tests.
- Reported: Fixtures demonstrate quality. · Decision: §3.9 · Depends on: F10.1–F10.3 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Fixture set with expected order; token budget respected.
- Acceptance: Tests pass.
- Changes: Deterministic fixtures with expected orders derived from the FTS5 bm25 formula (k1 1.2, b 0.75, IDF clamp) and the ranking formula, written as comments next to each assertion. · Tests: store fixtures (F10.1/F10.2), merge and fake-tier fixtures (F10.3), and `memory::tests::lexical_only_injection_ranks_old_strong_matches_within_the_budget` (Qdrant disabled, six memories: with a budget of exactly one memory block only the top-ranked year-old strong match is injected and `injection_tokens ≤ budget`; with 500 tokens both matches are injected in rank order; the unrelated memory never is). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

---

## F11 · Medium · Old memories unreachable; decay hits active memories

### F11 · Medium · Parent
- Reported: Recency × fixed 0.25 cutoff blocks old memories; decay lowers all entries.
- Assessment: Confirmed. Children F11.1–F11.6.
- Files/symbols: `memory/store.rs` `retrieve`, `run_decay_cycle`; `memory/decay.rs` `spawn_scheduler`; `memory/scoring.rs`.
- Decision: §3.9 · Depends on: F10 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F11 criteria.
- Changes: F11.1–F11.4 and F11.6 fixed; F11.5 code comments (FEAT-006) and wiki "Aging, Decay and Capacity" (FEAT-010). · Tests: see children. · Verification: every code criterion verified (FEAT-006); capacity behavior documented (F11.5, FEAT-010). · Blockers: —

### F11.1 · Medium · ~31-day cutoff
- Assessment: Confirmed. Rank ≈1, relevance 1.0: `1/(1+0.1d) < 0.25` for d > 30.
- Files/symbols: `memory/store.rs` `retrieve` (`DEFAULT_MIN_RELEVANCE_THRESHOLD`).
- Reported: Unreachable after ~31 days. · Decision: §3.9 · Depends on: F10.1 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Eligibility from lexical/vector relevance; recency/importance only reorder eligible candidates (bounded multiplier floor).
- Acceptance: Strong match 365 days old is retrieved; test covers 31 days.
- Changes: Eligibility is lexical only (≥1 matched term, relative bm25 ≥ 0.2) or vector similarity ≥ `similarity_threshold`; age never gates. Recency has a floor of 0.5 (`0.5 + 0.5 / (1 + 0.1 d)`) and importance a floor of 0.05, so they reorder eligible candidates only. Lexical-only retrieval has no final-score cutoff; the hybrid merge keeps its 0.1 floor on the combined score (a strong old match still clears it: 0.6 × 0.75 × 0.513 ≈ 0.23). · Tests: `memory::store::tests::strongly_relevant_memories_stay_retrievable_after_31_and_365_days` (both strong matches retrieved with exact `lexical_score × recency` scores; the unrelated 365-day memory is not a candidate); `retrieval_recency_boost_prefers_recent_access` rewritten (30-day row now scores exactly 0.625 of the fresh row and is retrieved under the default threshold); `memory::tests::lexical_only_injection_ranks_old_strong_matches_within_the_budget` (a 365-day strong match is injected first). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

### F11.2 · Medium · ~1-week context cutoff with decay
- Assessment: Confirmed. 0.85^6 × 1/1.6 ≈ 0.236 < 0.25.
- Files/symbols: `memory/store.rs` `run_decay_cycle`.
- Reported: Context unreachable in ~a week. · Decision: §3.9 · Depends on: F11.1 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: As F11.1; decay affects ordering and eviction only.
- Acceptance: Test with 7 decay cycles retrieves a strong context match.
- Changes: As F11.1: decayed `relevance_score` enters ranking as importance (floor 0.05) and drives capacity eviction; it never removes a candidate. · Tests: `memory::store::tests::context_memory_stays_retrievable_after_seven_daily_decay_cycles` (seven daily cycles → relevance 0.85^7 ≈ 0.321; retrieved with the exact score 0.85^7 × (0.5 + 0.5/1.9) × 1.5; the old formula gave ≈ 0.169 < 0.25). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

### F11.3 · Medium · Decay applies to all entries
- Assessment: Confirmed (UPDATE without inactivity filter).
- Files/symbols: `memory/store.rs` `run_decay_cycle`.
- Reported: Wiki says unused only. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Decay only rows with `last_accessed_at` older than one decay period.
- Acceptance: Recently accessed row keeps its score.
- Changes: `run_decay_cycle(cap, completed_at, period)` decays only rows with `last_accessed_at < completed_at - period` (period = `decay_schedule_hours`, min 1 h). · Tests: `memory::store::tests::decay_lowers_only_entries_inactive_for_a_whole_period` (3 days unused → decayed; 2 h and exactly one period ago → unchanged); `decay_cycle_updates_all_types_evicts_deterministically_and_records_metadata` rewritten for the new signature (all four fixture rows are inactive, so the per-type multipliers, eviction and metadata assertions are unchanged; asserts `!skipped`). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

### F11.4 · Medium · Scheduler not restart-safe (new detail)
- Assessment: Confirmed. `interval_at(now + period)` restarts on every reload and process start; `last_decay_cycle` metadata unused; frequent restarts mean decay never runs; repeated jobs are not guarded.
- Files/symbols: `memory/decay.rs` `spawn_scheduler`, `restart_decay_scheduler`; `memory/store.rs` `record_decay_cycle`.
- Reported: Deterministic and restart-safe. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: First tick at `last_decay_cycle + period` (or now if overdue); cycle is a no-op when less than one period has elapsed (guard inside the transaction).
- Acceptance: Two back-to-back `run_once` calls decay once; restart honours stored timestamp. Cancellation tests still pass.
- Changes: `run_decay_cycle` reads `last_decay_cycle` inside a `BEGIN IMMEDIATE` transaction; less than one period since it → no decay, timestamp kept, `DecayCycleResult.skipped = true` (capacity eviction still runs). `DecayScheduler` keeps its `period`; the spawned task computes its first deadline from `MemoryStore::decay_schedule_anchor(now)` on the blocking pool (last completed cycle, else a `decay_schedule_anchor` metadata row written on the first start, so frequent restarts cannot postpone the first decay) via `cycle_delay(anchor, now, period)` (overdue → 0; future anchor → one period). Both `with_parts` and `restart_decay_scheduler` (hot reload) use it, so reloads and restarts neither postpone nor repeat decay. A skipped scheduled tick publishes its evictions, skips vector retry and consolidation, and re-arms for the stored due time; `run_once` (manual) still runs consolidation. `interval_at(now + period)` removed. · Tests: `memory::decay::tests::first_cycle_delay_follows_the_stored_anchor`, `schedule_anchor_survives_restarts_until_the_first_cycle_completes`, `restart_runs_an_overdue_cycle_once_and_reload_does_not_repeat_it` (stored cycle 30 h old → the started scheduler decays at once; a reload right after does not repeat it), `back_to_back_run_once_calls_decay_once`; `memory::store::tests::back_to_back_decay_cycles_decay_once_and_keep_evicting`; existing `cancellation_and_restart_replace_the_owned_task`, `direct_cycle_runs_on_blocking_pool`, consolidation-hook tests pass unchanged (two `run_once` calls still run two consolidation passes). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

### F11.5 · Low · Capacity and eviction policy undocumented
- Assessment: Unreachable rows still count toward `max_memories_per_namespace`; eviction orders by relevance/last access.
- Files/symbols: `memory/store.rs` `store_entry`, `run_decay_cycle`.
- Reported: Document capacity. · Decision: §3.9 · Depends on: — · Assigned: FEAT-006 (code comments/tests) + FEAT-010 (docs) · Status: Fixed and verified
- Remediation: Keep eviction policy; document separate ranking/decay/eviction policies.
- Acceptance: Wiki section; eviction tests unchanged.
- Changes: Eviction policy unchanged. Code comments now state the separate policies: `memory/scoring.rs` module docs (eligibility, ranking, decay), `MemoryStore::run_decay_cycle` docs (decay at most once per period on inactive rows; capacity eviction every cycle by lowest `relevance_score`, then least recent access, oldest, id; ranking never deletes or hides entries), `DEFAULT_MIN_RELEVANCE_THRESHOLD` docs. No expiration/retention policy exists; age alone never deletes. · Tests: eviction tests unchanged and passing (`eviction_uses_all_deterministic_ties`, `checked_insert_returns_capacity_evictions`, `property_namespace_eviction_maintains_cap`); `back_to_back_decay_cycles_decay_once_and_keep_evicting` shows eviction on a skipped cycle. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed (FEAT-006). FEAT-010: wiki "Aging, Decay and Capacity" documents decay of inactive rows at most once per period (restart anchor), the per-type multipliers, no age-based deletion, eviction order (lowest `relevance_score`, oldest `last_accessed_at`, oldest `created_at`, id), superseded rows counting toward capacity, eviction on insert and every cycle, and Qdrant point removal; checked against `store.rs` `evict_over_capacity` and `run_decay_cycle` SQL; `cargo test -p ai-gateway --lib memory` 413 passed / 3 ignored. · Blockers: —

### F11.6 · Low · Frequently used memories not penalized
- Assessment: `update_access_metadata` refreshes `last_accessed_at` and +0.1 relevance; with F11.3 they are not decayed.
- Files/symbols: `memory/store.rs` `update_access_metadata`.
- Reported: No unintended inactivity penalty. · Decision: §3.9 · Depends on: F11.3 · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Test.
- Acceptance: Accessed entry unchanged after a decay cycle.
- Changes: With F11.3 an entry accessed within the last period is never decayed; injection refreshes `last_accessed_at` (+0.1 relevance) through `spawn_store_task` (F14.6). · Tests: `memory::store::tests::decay_lowers_only_entries_inactive_for_a_whole_period` (an entry accessed 4 h before the next cycle keeps its boosted 0.9 while an inactive one decays). · Verification: `cargo test -p ai-gateway --lib memory` 365 passed. · Blockers: —

---

## F12 · Medium · Automatic project detection is unstable

### F12 · Medium · Parent
- Reported: URLs read as paths; stray system paths change the project.
- Assessment: Confirmed. Children F12.1–F12.7.
- Files/symbols: `memory/context_detector.rs` `UNIX_PATH_RE`, `detect_project`, `project_prefix`.
- Decision: §3.6 · Depends on: FEAT-002 · Assigned: FEAT-004 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F12 criteria.
- Changes: F12.1–F12.7 (FEAT-004 commit); detection work is bounded (at most 256 paths per path style and 64 components per path are considered). · Tests: see children; `memory::context_detector::tests::path_volume_is_bounded` (20,000 paths in one message). · Verification: every child Fixed and verified (FEAT-004); `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: — (user-facing description of detection and the header is D03, FEAT-010)

### F12.1 · Medium · URLs produce project identities
- Assessment: Confirmed. In `https://host/a/b` the second slash starts a match `/host/a/b`.
- Files/symbols: `context_detector.rs` `UNIX_PATH_RE`.
- Reported: URLs as paths. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Strip URLs (`scheme://…`) before path extraction.
- Acceptance: URL-only messages → no project.
- Changes: `context_detector.rs` `URL_RE` (`(?i)\b[a-z][a-z0-9+.\-]*://\S*`) replaced by a space in every message before path extraction (covers `https://`, `http://`, `file:///`).
- Tests: `memory::context_detector::tests::urls_never_produce_a_project` (URL-only text → `User`; a URL next to two project paths does not change the project).
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F12.2 · Medium · Stray system/dependency path changes the project
- Assessment: Confirmed. Common prefix of all paths collapses to none when `/usr/lib/...` appears.
- Files/symbols: `context_detector.rs` `project_prefix`.
- Reported: `/usr/lib/...`. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Ignore OS/dependency roots (`/usr`, `/lib`, `/etc`, `/opt`, `/proc`, `/var`, `/tmp`, `node_modules`, `.cargo/registry`, `site-packages`, `C:\Windows`, `C:\Program Files`, …); choose the dominant project root by frequency instead of the global common prefix.
- Acceptance: Stray system path does not change detection.
- Changes: `context_detector.rs` `is_system_or_dependency_path`: Unix first component in `/usr /lib /lib64 /bin /sbin /etc /opt /proc /sys /dev /var /tmp /private /System /Library`; any component `node_modules .cargo .rustup site-packages dist-packages vendor` (case-insensitive on Windows); Windows `X:\Windows`, `X:\Program Files`, `X:\Program Files (x86)`, `X:\ProgramData`, any `AppData`. `dominant_project_root` replaces the all-paths common prefix: a path's root is the part before its first marker (`src crates packages apps lib tests test docs scripts cmd internal pkg`); without a marker the path supports its directory and every candidate root above it; the root with most support (≥2) wins, ties → lexicographically smallest.
- Tests: `memory::context_detector::tests::stray_system_and_dependency_paths_keep_the_project` (seven stray OS/dependency paths; OS-only text → `User`), `marker_directories_select_the_project_root` (monorepo markers → `/work/mono/`, label `mono`; markerless paths → deepest shared directory).
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F12.3 · Medium · Paths from model/tool output considered
- Assessment: Confirmed (all messages).
- Files/symbols: `context_detector.rs` `detect_messages_with_label`.
- Reported: Incidental paths in logs/model output. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Use user and system messages only.
- Acceptance: Assistant-only paths ignored.
- Changes: `ContextDetector::detect_messages_with_label` extracts paths from `user` and `system` messages only (role match case-insensitive); assistant and tool messages are skipped.
- Tests: `memory::context_detector::tests::assistant_and_tool_paths_are_ignored`. Adapted to the rule (assertions unchanged): `detects_unix_project_across_all_messages_and_array_parts` → `detects_unix_project_across_user_and_system_messages_and_array_parts` (first path moved from an assistant to a system message); property test `project_paths_have_priority_over_long_system_prompts` puts the split second path in a user message.
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F12.4 · Medium · No explicit project identifier
- Assessment: Confirmed.
- Files/symbols: `gateway/handlers.rs` (headers); `memory/namespace.rs`.
- Reported: Prefer explicit IDs. · Decision: §3.6 · Depends on: F4.1 · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: `X-Obey-Memory-Project` header (1–128 chars, `[A-Za-z0-9._-]`), hashed to a 16-hex project id under the caller's user scope; invalid value → ignored with debug log (no request failure).
- Acceptance: Header wins over heuristics; cannot leave the user scope.
- Changes: `gateway/handlers.rs` `memory_project_header` (trimmed; `memory::is_valid_project_id`; otherwise a content-free DEBUG log and automatic detection) and `MemoryRequestOptions {mode, project}` replacing the `memory_mode: MemoryMode` parameter of `chat_completions_non_stream`, `chat_completions_stream`, `anthropic_create_buffered`, `anthropic_create_stream`, `gemini_generate`, `gemini_generate_buffered`, `gemini_generate_stream` (dispatchers `chat_completions`, `completions`, `anthropic_create`, `gemini_generate_content`); `memory/namespace.rs` `explicit_project_context(id)` = `ContextType::Project(short_hash("project-id:" + id))`, used by `resolve_for` and `process_request` (detection is skipped; the sanitized id is the project label). A header never creates an identity: anonymous + `disabled` stays off.
- Tests: `gateway::handlers::tests::memory_project_header_accepts_only_bounded_safe_identifiers`, `memory_request_options_build_the_identity_and_write_scope`, `memory::namespace::tests::explicit_project_overrides_detection_under_the_callers_scope`, `project_id_validation_accepts_only_bounded_safe_characters`, `memory::tests::explicit_project_and_off_mode_shape_the_request_namespace`, `memory_remediation::project_header_separates_projects_of_one_key` (write under `alpha` lands in `user::{key}::project::{hash}`; `beta` does not recall it, ` alpha ` does; invalid `user::other` is ignored).
- Verification: `cargo test -p ai-gateway --lib gateway::handlers::tests::memory` → 8 passed; `cargo test -p ai-gateway --test suite memory_` → 53 passed. · Blockers: —

### F12.5 · Medium · No conversation-stable selection
- Assessment: Confirmed. No trustworthy conversation identity exists for chat completions.
- Files/symbols: `context_detector.rs`.
- Reported: Stable selection. · Decision: §3.6 · Depends on: F12.2 · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Deterministic dominant-root selection is stable while the history grows; uncertain → user scope.
- Acceptance: Adding one incidental path to a 10-turn conversation keeps the same project hash.
- Changes: `dominant_project_root` (see F12.2); fewer than two agreeing paths → no project (user scope). Hash input format unchanged (`/a/b/` Unix, lowercase `c:/a/b/` Windows), so conversations whose paths agree keep their existing project namespace.
- Tests: `memory::context_detector::tests::ten_turn_history_with_one_incidental_path_keeps_the_project_hash` (four kinds of incidental path), `existing_two_path_fixtures_keep_their_project_hash` (pinned pre-change hashes `8c491a291c881605` for `/srv/gateway/`, `b3d92d807b71fc96` for `c:/work/gateway/`, `130c451dba94b8fb` for `c:/repo/`), `tied_roots_resolve_to_the_lexicographically_smallest`, `a_legitimate_project_change_is_detected`.
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F12.6 · Low · Windows paths
- Assessment: Existing handling (drive-letter split, case-insensitive) works.
- Files/symbols: `context_detector.rs` `split_windows_match`.
- Reported: Windows paths correct. · Decision: §3.6 · Depends on: — · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Keep tests; add `C:\Windows\…` exclusion test.
- Acceptance: Tests pass.
- Changes: Windows OS/profile exclusions (F12.2); drive split and case-insensitive matching kept.
- Tests: new `memory::context_detector::tests::windows_system_and_profile_paths_are_ignored` (`C:\Windows`, `C:\Program Files`, `C:\ProgramData`, `AppData` → `User`; a `C:\Windows` path between two project paths keeps `c:/work/gateway/`); existing `detects_windows_project_and_normalizes_case`, `labels_use_only_bounded_project_basename`, `rejects_root_only_common_prefixes`, `keeps_mixed_path_formats_separate` and the Windows property cases pass.
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored. · Blockers: —

### F12.7 · High · Project cannot override authorization
- Assessment: Project ids are hashes under `user::{vk}`; correct by construction.
- Files/symbols: `memory/namespace.rs` `resolve_context_scope`.
- Reported: Detection cannot override authorization. · Decision: §3.6 · Depends on: F4.4 · Assigned: FEAT-004 · Status: Fixed and verified
- Remediation: Property test over header/detection inputs.
- Acceptance: Every context scope starts with the caller's user scope.
- Changes: the user scope comes only from the virtual key (or shared opt-in); detection and the header only pick the context segment, which is a 16-hex hash or `default` (F4.4 removes the cross-scope fallback).
- Tests: `memory::namespace::property_tests::prop_resolve_for_keeps_every_context_under_the_callers_user_scope` (arbitrary key ids, header values and detected ids, both access modes: `None` exactly when there is no trusted identity; otherwise every context scope starts with `{user_scope}::`, validates, and an explicit project gives `::project::{16-hex}`); `memory_remediation::project_header_separates_projects_of_one_key` (header `user::other` ignored; every stored namespace starts with `user::{key}`).
- Verification: `cargo test -p ai-gateway --lib memory` → 326 passed, 0 failed, 2 ignored; `cargo test -p ai-gateway --test suite memory_` → 53 passed. · Blockers: —

---

## F13 · Medium · Duplicate detection scans the namespace per candidate

### F13 · Medium · Parent
- Reported: `find_duplicate` loads every active row.
- Assessment: Confirmed. Children F13.1–F13.5.
- Files/symbols: `memory/store.rs` `find_duplicate`, `initialize_schema`, `migrate_schema`, `SCHEMA_VERSION`.
- Decision: §3.5, §11 · Depends on: — · Assigned: FEAT-001 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F13 criteria.
- Changes: FEAT-001: F13.1, F13.2, F13.4, F13.5 fixed; F13.3 store API done. FEAT-005: extraction moved onto `store_entry_checked`, closing F13.3. · Tests: see children. · Verification: every child Fixed and verified. Integration pass 1: `cargo test -p ai-gateway --no-fail-fast` 5439 passed / 0 failed / 25 ignored; `--ignored` run includes `memory::store::tests::duplicate_lookup_timing_100k` (passed). · Blockers: —

### F13.1 · Medium · Namespace-wide scan
- Assessment: Confirmed.
- Files/symbols: `store.rs` `find_duplicate`.
- Reported: Full scan. · Decision: §3.5 · Depends on: F13.2 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Lookup by `(namespace, content_hash)` then compare trimmed content.
- Acceptance: Query plan uses the index.
- Changes: `store.rs` `FIND_DUPLICATE_SQL` (`WHERE namespace = ?1 AND content_hash = ?2 ORDER BY created_at ASC, id ASC`) shared by `find_duplicate` and `store_entry_checked`; trimmed content is compared after the hash match, so a collision never reports a false duplicate. · Tests: `memory::store::tests::duplicate_lookup_query_plan_uses_content_hash_index`, `hash_lookup_confirms_trimmed_content`, `finds_trimmed_duplicate_only_in_exact_namespace`. · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored. · Blockers: —

### F13.2 · Medium · Schema v5 with hash column, index, backfill
- Assessment: Schema is v4 with additive `add_column_if_missing` migrations.
- Files/symbols: `store.rs` `migrate_schema`, `initialize_schema`.
- Reported: Migration + backfill. · Decision: §11 · Depends on: — · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Add `content_hash TEXT` (SHA-256 hex of trimmed content), index `idx_memories_namespace_content_hash`, batched backfill, `memory_namespace_generations` table; `user_version` 5; idempotent.
- Acceptance: v3→v5 and v4→v5 migration tests preserve ids, FTS, supersession; rerun is a no-op.
- Changes: `SCHEMA_VERSION = 5`; `content_hash TEXT` in the fresh `CREATE TABLE` and in `migrate_schema`; tables `memory_namespace_generations` and `memory_vector_pending_deletes` (for FEAT-008) in the first batch; `backfill_content_hashes` hashes `content_hash IS NULL` rows in batches of 500 inside `initialize_schema`'s transaction before the index is built; `CREATE INDEX IF NOT EXISTS idx_memories_namespace_content_hash ON memories(namespace, content_hash)`; `pub(crate) fn content_hash` (lowercase hex SHA-256 of `trim()`) set by every insert (`insert_entry`) and by `update_entry`. FTS table, triggers and rebuild unchanged. · Tests: `memory::store::tests::migrates_v4_schema_to_v5_preserving_rows_and_backfilling_hashes`, `migrates_v3_schema_to_v5_preserving_rows` (renamed from `…_to_v4_…`, now also checks the backfilled hash), `rerunning_initialize_schema_is_a_no_op`, `fresh_database_is_at_schema_v5` (renamed from `…_v4`), `every_write_path_sets_content_hash`, `schema_migration_is_idempotent`; integration `memory_enhancement_integration::v3_database_migrates_to_v5_preserving_rows` (renamed, asserts `user_version` 5). Integration pass 2 (review R6): an older binary opens a v5 database, sets `user_version` back to 4 and edits rows without updating `content_hash`, which the NULL-only backfill never repaired. `initialize_schema` now reads the opened `user_version` first and, below 5, `backfill_content_hashes(conn, recompute_all = true)` rehashes every row in rowid-ordered batches of 500 (NULL-only otherwise; a v5 reopen stays a no-op). Wiki "Storage" documents downgrade and re-upgrade (what the older version does not maintain, hashes recomputed on re-upgrade, back up first). · Tests: (pass 2) `memory::store::tests::reupgrade_after_an_older_binary_recomputes_stale_hashes` (old-binary edit without hash + `user_version` 4: the duplicate lookup misses before and finds the row after re-initialisation). · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_enhancement_integration::` 21 passed. Integration pass 2: `--lib memory` 416 passed / 0 failed / 3 ignored (`rerunning_initialize_schema_is_a_no_op` and both migration tests still pass). · Blockers: —

### F13.3 · Medium · Concurrent duplicate inserts
- Assessment: Confirmed (see F3.5).
- Files/symbols: `store.rs` (new checked insert).
- Reported: Transactional safety. · Decision: §3.5 · Depends on: F13.2 · Assigned: FEAT-001 + FEAT-005 · Status: Fixed and verified
- Remediation: Check and insert in one transaction under the connection mutex.
- Acceptance: Parallel inserts test → one row.
- Changes: `store_entry_checked` (see F3.5); `store_entry` is now a thin wrapper over it (no checks). FEAT-005: extraction writes use `store_entry_checked{skip_duplicates: true}` (F14.1), so no extraction path checks and inserts in separate lock acquisitions. · Tests: `memory::store::tests::concurrent_checked_inserts_store_exactly_one_row`; `memory::extractor::tests::explicit_extraction_rejects_sensitive_and_skips_exact_duplicates`. · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored. · Blockers: —

### F13.4 · Medium · Include superseded entries
- Assessment: = F3.4.
- Files/symbols: `store.rs` `find_duplicate`.
- Reported: Superseded included. · Decision: §3.5 · Depends on: F13.1 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: See F3.4.
- Acceptance: See F3.4.
- Changes: See F3.4. · Tests: See F3.4. · Verification: See F3.4. · Blockers: —

### F13.5 · Medium · Scaling evidence
- Assessment: None.
- Files/symbols: `store.rs` tests.
- Reported: Query plan / benchmark. · Decision: §12.5 · Depends on: F13.1 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: `EXPLAIN QUERY PLAN` test (default run) and a 100k-row `#[ignore]` timing test.
- Acceptance: Plan names the index; timings recorded in FEAT findings.
- Changes: tests only. · Tests: `memory::store::tests::duplicate_lookup_query_plan_uses_content_hash_index` (default run); `#[ignore]` `memory::store::tests::duplicate_lookup_timing_100k`. · Verification: `cargo test -p ai-gateway --lib memory::store::tests::duplicate_lookup_timing_100k -- --ignored --nocapture` 1 passed: 100,000 rows in one namespace (in-memory DB, test profile) → indexed hit 26.4 µs, indexed miss 22.3 µs (avg of 200), pre-v5 namespace scan miss 168.3 ms (avg of 10). Numbers also in FEAT-001 findings. · Blockers: —

---

## F14 · Medium · Synchronous SQLite on async workers

### F14 · Medium · Parent
- Reported: Several paths lock `Mutex<Connection>` inline.
- Assessment: Confirmed; more paths than reported. Children F14.1–F14.8.
- Files/symbols: `memory/mod.rs` `spawn_store_task`.
- Decision: §3.10 (SQLite authoritative), TASK F14 · Depends on: — · Assigned: FEAT-001/005/006/007/008 (per child) · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F14 criteria.
- Changes: FEAT-001: F14.4 fixed. FEAT-005: F14.1, F14.8 fixed. FEAT-006: F14.6 fixed. FEAT-007: F14.7 fixed. FEAT-008: F14.2, F14.3, F14.5 fixed (vector retries, indexing and the response-path requeue now run in `memory/vector_worker.rs` through `spawn_store_task`). · Tests: see children. · Verification: see children. · Blockers: —

### F14.1 · Medium · Extractor `store_candidates`
- Assessment: Confirmed (`find_duplicate`, `store_entry` inline).
- Files/symbols: `memory/extractor.rs` `store_candidates`.
- Reported: extractor.rs:805/832. · Decision: — · Depends on: F13.3 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: One `spawn_store_task` per candidate write (checked insert); scans stay async outside the lock.
- Acceptance: Code review + test that extraction completes while another task holds the store mutex briefly.
- Changes: `store_candidates` keeps validation, the image check and the sensitive scan (async, no lock held; inspection failure still breaks the batch) before each write, then runs one `store_entry_checked` per candidate inside `memory::spawn_store_task`; the inline `find_duplicate` + `store_entry` pair is gone (review: no synchronous store call remains in `extractor.rs` outside `spawn_store_task`). The generation capture in `process_request` shares the existing label-upsert blocking task. Concurrency stays bounded: one blocking task per candidate at a time per batch, queue workers capped by `auto_extract_max_concurrent`. · Tests: `memory::extractor::tests::extraction_waits_for_a_held_store_lock_without_blocking_the_runtime` (current-thread runtime; another thread holds the store mutex for 300 ms; a 10 ms ticker keeps running and the write completes after release); unit tests that used the plain `futures` executor now run on a current-thread tokio runtime (blocking pool required). · Verification: `cargo test -p ai-gateway --lib memory` 344 passed / 0 failed / 2 ignored. · Blockers: —

### F14.2 · Medium · `MemoryVectorRetryCallback::retry_pending`
- Assessment: Confirmed.
- Files/symbols: `memory/mod.rs` `MemoryVectorRetryCallback`.
- Reported: mod.rs:616. · Decision: — · Depends on: F19 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Replaced by the vector index worker using `spawn_store_task`.
- Acceptance: No inline store call remains (review) + tests.
- Changes: `MemoryVectorRetryCallback`, the decay `VectorRetryCallback` trait and `DecayScheduler::set_vector_retry_callback` are deleted. Retries belong to the new `VectorIndexWorker` (`memory/vector_worker.rs`), owned by `MemorySystem` and aborted on drop, which scans due rows every 60 s. Every store call the worker makes runs inside `spawn_store_task`: `vector_index_target`, `mark_vector_indexed_if_current`, `mark_vector_retry`, `list_pending_vector_retries`, `list_due_vector_deletes`, the pending-delete bookkeeping and the reconciliation lookups. The queue-full fallback uses `spawn_blocking`. No lock is held across a tier call. Review: no synchronous `MemoryStore` call remains in `vector_worker.rs` outside a blocking task. · Tests: `memory::vector_worker::tests::failed_index_attempts_back_off_and_recover`, `concurrent_enqueues_of_one_id_index_it_once`; `memory::tests::admin_insert_survives_vector_failure_and_retry_transitions_to_indexed` (the worker's due scan now does the retry). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F14.3 · Medium · `schedule_vector_index_task`
- Assessment: Confirmed (`mark_vector_pending/indexed/retry` inline).
- Files/symbols: `memory/mod.rs` `schedule_vector_index_task`, `mark_vector_retry`.
- Reported: mod.rs:1336. · Decision: — · Depends on: F19 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: As F14.2.
- Acceptance: As F14.2.
- Changes: Deleted `schedule_vector_index_task`, the fixed-delay `mark_vector_retry` helper, `schedule_vector_delete_task`, `schedule_vector_delete_namespace_task`, `run_vector_delete`, `vector_index_semaphore`, the `MemorySystem::schedule_vector_index` / `schedule_vector_delete` / `schedule_vector_delete_namespace` / `retry_pending_vector_indexes` methods, and the now-unused `MemoryStore::mark_vector_indexed` (replaced by `mark_vector_indexed_if_current`). Index, delete and namespace-delete jobs run in the worker as in F14.2 (at most 4 concurrent tier calls). · Tests: as F14.2, plus `memory::vector_worker::tests::deleting_during_a_slow_index_leaves_no_point`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F14.4 · Medium · `admin_create` store write inline (new)
- Assessment: Confirmed (`self.store.store_entry` in async fn).
- Files/symbols: `memory/mod.rs` `admin_create`.
- Reported: (Wave 1). · Decision: — · Depends on: — · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: `spawn_store_task`.
- Acceptance: Review + existing admin tests.
- Changes: `MemorySystem::admin_create` delegates to private `admin_create_with_evictions`, which runs `store.store_entry_checked(…, StoreOptions{skip_duplicates: false, expected_generation: None})` inside `spawn_store_task` and returns `(entry, Vec<EvictedEntry>)`; `admin_create` keeps returning the entry (evictions are for FEAT-002 F21.3 / FEAT-008). No store call remains inline in `admin_create` (review). · Tests: existing admin tests in `memory::admin::tests` and `memory::tests` (all pass), new `memory::tests::admin_create_reports_capacity_evictions`. · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_enhancement_integration::` 21 passed. · Blockers: —

### F14.5 · Medium · `schedule_unindexed_entries` on the response path (new)
- Assessment: Confirmed (inline `mark_unconfigured…`, `list_pending_vector_retries`).
- Files/symbols: `memory/mod.rs` `schedule_unindexed_entries`.
- Reported: (Wave 1). · Decision: — · Depends on: F19.1 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Removed from the response path (F19.1).
- Acceptance: Function gone or blocking-pool only.
- Changes: `schedule_unindexed_entries` is deleted. `extract_explicit_response` no longer touches vector state: extracted entries are queued by the extractor's stored-entry callback (`VectorJob::Index`), and `not_configured` rows are marked pending once per successful tier connect (reconciliation). · Tests: `memory::tests::responses_during_an_indexing_outage_add_no_index_attempts`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F14.6 · Medium · Access-metadata update inline in `process_request` (new)
- Assessment: Confirmed (`inject_candidates` → `update_access_metadata`).
- Files/symbols: `memory/injector.rs` `inject_candidates`; `memory/mod.rs` `process_request`.
- Reported: (Wave 1). · Decision: — · Depends on: — · Assigned: FEAT-006 · Status: Fixed and verified
- Remediation: Return selected ids; update via `spawn_store_task`.
- Acceptance: Review + injection tests.
- Changes: `MemoryInjector::inject_candidates` no longer touches SQLite and returns `(InjectionResult, Vec<Uuid>)` (the injected ids); `MemorySystem::process_request` runs `update_access_metadata` for them in one `spawn_store_task` (errors still propagate as before). Review: no synchronous store call remains on `process_request`'s async path (label upsert, generations, retrieval and the access update all run in `spawn_store_task`; the vector-fallback `get_entries_by_ids` is F14.7, FEAT-007). The test-only `MemoryInjector::inject` keeps its inline update by design (sync API, no production caller). · Tests: `memory::tests::lexical_only_injection_ranks_old_strong_matches_within_the_budget` (injected entry: access_count 1 and a new `last_accessed_at`; non-injected entries unchanged); `request_and_response_round_trip_injects_then_extracts` and the injector tests pass. · Verification: `cargo test -p ai-gateway --lib memory` 365 passed / 0 failed / 2 ignored. · Blockers: —

### F14.7 · Medium · Vector fallback loads entries inline (new)
- Assessment: Confirmed (`store.get_entries_by_ids`).
- Files/symbols: `memory/injector.rs` `retrieve_with_vector_fallback`.
- Reported: (Wave 1). · Decision: — · Depends on: F7.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: `spawn_store_task`.
- Acceptance: Review + vector fallback tests.
- Changes: `retrieve_with_vector_fallback(store: Arc<MemoryStore>, …)` loads the matched entries with `spawn_store_task(move || store.get_entries_by_ids(&ids))` (skipped when no match survives); `MemorySystem::process_request` passes `Arc::clone(&self.store)`. A load failure still falls back to the lexical results. · Tests: `memory::injector::tests::hybrid_and_vector_only_retrieval_rank_through_a_fake_tier`, `deleted_superseded_and_foreign_ids_from_the_tier_are_never_injected`, `vector_search_is_scoped_to_the_namespace_pair_and_foreign_hits_cannot_starve_it`, `memory::tests::vector_retrieval_failure_returns_fts_unchanged`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F14.8 · Medium · Router compression hook persistence
- Assessment: Uses `persist_compression_candidates` → `store_candidates` (F14.1).
- Files/symbols: `router/router.rs` `run_memory_compression_hook`.
- Reported: (Wave 1). · Decision: — · Depends on: F14.1 · Assigned: FEAT-005 · Status: Fixed and verified
- Remediation: Covered by F14.1.
- Acceptance: As F14.1.
- Changes: `run_memory_compression_hook` still collects candidates lock-free and spawns `persist_compression_candidates(candidates, namespace, generations, source_request_id, policy)`, which now writes through the same `spawn_store_task` checked inserts (F14.1). · Tests: `router::router::tests::memory_hook_persists_only_current_turn_user_messages`, `internal_scope_outside_memory_hook_writes_to_the_write_scope_namespace`; `tests/memory_remediation.rs` `compression_heuristic_path_rejects_sensitive_content_everywhere`. · Verification: `cargo test -p ai-gateway --lib router::router` 270 passed; `cargo test -p ai-gateway --test suite memory_` 59 passed. · Blockers: —

---

## F15 · Medium · Inconsistent admin content validation

### F15 · Medium · Parent
- Reported: Create accepts `Hello`; edit rejects it.
- Assessment: Confirmed. Children F15.1–F15.4.
- Files/symbols: `memory/mod.rs` `admin_create`, `admin_edit`, `validate_memory_content_words`; `memory/consolidation.rs` `validate_merge`; `memory/extractor.rs` constants.
- Decision: — · Depends on: — · Assigned: FEAT-001 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F15 criteria.
- Changes: FEAT-001: F15.1–F15.3 fixed, F15.4 UI text done; FEAT-010: F15.4 wiki text. · Tests: see children. · Verification: see children. · Blockers: —

### F15.1 · Medium · Create lacks the 3-word rule
- Assessment: Confirmed.
- Files/symbols: `memory/mod.rs` `admin_create`.
- Reported: Create/edit inconsistent. · Decision: — · Depends on: F15.2 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Shared validator on create.
- Acceptance: `Hello` → 400 on create.
- Changes: `admin_create` calls `validation::validate_memory_content` (adds the 3-word rule). · Tests: `memory::admin::tests::create_rejects_content_under_three_words` (`Hello`, `two words` → 400 `invalid_request`, message "content must be at least 3 words", nothing stored), `memory::tests::admin_create_applies_the_shared_content_rules`. `memory::admin::tests::sensitive_content_is_rejected_before_storage` input changed from 2 to 4 words so it still reaches the sensitive scan (assertions unchanged). · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored. · Blockers: —

### F15.2 · Medium · Validation duplicated in four places
- Assessment: Confirmed (`store::validate_content`, `admin_create`, `admin_edit`, `consolidation::validate_merge`, extractor constants).
- Files/symbols: as above.
- Reported: Centralize. · Decision: — · Depends on: — · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: One `validate_memory_content` (5–4096 chars after trim, ≥3 whitespace words) used by create, edit, merge, extraction; store keeps char bounds only so legacy rows load.
- Acceptance: Boundary tests (4/5 chars, 4096/4097, 2/3 words, mixed whitespace).
- Changes: new `memory/validation.rs` (`MIN_MEMORY_CHARS` 5, `MAX_MEMORY_CHARS` 4096, `MIN_MEMORY_WORDS` 3, `MemoryContentError::{TooShort, TooLong, TooFewWords}` with the existing client messages, `validate_memory_content`: `chars()` then `split_whitespace()`, length checked before words). Used by `admin_create`, `admin_edit`, `consolidation::validate_merge` (keeps its two distinct content-free warnings) and `extractor::store_candidates` (keeps the single aggregated per-batch word-count warning); `push_ranked_candidate` and `store::validate_content` use the shared constants. Removed `validate_memory_content_words`, `MIN_MEMORY_WORD_COUNT` (mod.rs) and the extractor's private constants. Trimming is unchanged per caller: admin create/edit validate the submitted text as before (the admin UI trims before sending), extraction and merge validate trimmed text. · Tests: `memory::validation::tests::{character_bounds_are_inclusive, characters_are_counted_as_unicode_scalars, word_count_boundary_and_mixed_whitespace, length_is_checked_before_words, display_strings_are_the_client_messages}`; existing `memory::extractor` word-count tests (incl. `word_count_rejections_emit_one_aggregated_warning_line_per_batch`) and consolidation merge tests pass unchanged. · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored; `-D warnings` check clean. · Blockers: —

### F15.3 · Low · Legacy short entries manageable
- Assessment: Delete/supersede do not validate content; edit requires valid new content (repair path).
- Files/symbols: `memory/admin.rs`.
- Reported: Allow repair. · Decision: — · Depends on: F15.2 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Test that a legacy 1-word row can be listed, edited to valid content, superseded, deleted.
- Acceptance: Test passes.
- Changes: none needed beyond F15.2 (store keeps character bounds only). · Tests: `memory::admin::tests::legacy_one_word_rows_remain_manageable` (three one-word rows inserted via `MemoryEntryInput::Entry`; GET lists 3, PATCH to valid content 200, supersede 200, DELETE 204). · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored. · Blockers: —

### F15.4 · Low · Admin form/doc text disagree
- Assessment: Confirmed (placeholder "5–4096 characters").
- Files/symbols: `index.html` `mem-create-content`.
- Reported: Forms agree with backend. · Decision: — · Depends on: F15.2 · Assigned: FEAT-001 (UI) + FEAT-010 (docs) · Status: Fixed and verified
- Remediation: Text "5–4096 characters, at least 3 words".
- Acceptance: UI text updated.
- Changes: (FEAT-001, UI) `index.html` `mem-create-content` placeholder is "Memory content (5–4096 characters, at least 3 words)". · Tests: — (static text; no DOM-write change). · Verification: chrome-devtools against a local `target\debug\ai-gateway.exe` (loopback, temp config and data dir): placeholder attribute reads "Memory content (5–4096 characters, at least 3 words)"; `POST /admin/memory/entries` with `Hello` → 400 "content must be at least 3 words"; a 4-word create → 201 with `updated_at` absent. Only console error was a 400 from `POST /admin/providers/models` for the unreachable dummy provider in the temp config (unrelated). FEAT-010: wiki "Create an entry"/"Edit an entry" state the same rule ("5-4096 characters and at least 3 words", same validation and scan for edit), matching `validation.rs` `MIN_MEMORY_CHARS`/`MAX_MEMORY_CHARS`/`MIN_MEMORY_WORDS` and the extraction rule. · Blockers: —

---

## F16 · Medium · Evicted entries remain in Qdrant

### F16 · Medium · Parent
- Reported: Eviction does not delete vectors.
- Assessment: Confirmed, plus supersede and stale-task gaps. Children F16.1–F16.8.
- Files/symbols: `memory/store.rs` `store_entry`, `run_decay_cycle`; `memory/admin.rs` `supersede_entry`; `memory/mod.rs` `schedule_vector_index_task`.
- Decision: §3.10 · Depends on: FEAT-001, FEAT-007 · Assigned: FEAT-008 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F16 criteria.
- Changes: All vector lifecycle work goes through the per-system `VectorIndexWorker` (`memory/vector_worker.rs`); see children. FEAT-010 documented lifecycle sync and reconciliation (D07, D12); integration pass 2 limited reconciliation deletes to namespaces this store has held (R3) and corrected the wiki (R4). · Tests: see children. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --test suite memory_` 60 passed. Integration pass 2: every child Fixed and verified; F16.6's Qdrant `scroll` ran against a live Qdrant 1.16.1 (see F16.6); `--lib memory` 416 passed / 0 failed / 3 ignored. · Blockers: —

### F16.1 · Medium · Capacity eviction in `store_entry`
- Assessment: Confirmed (DELETE inside insert transaction, ids not returned).
- Files/symbols: `store.rs` `store_entry`.
- Reported: Eviction leaves vectors. · Decision: §3.10 · Depends on: FEAT-001 evicted-id API · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Enqueue vector deletes for returned evicted ids.
- Acceptance: Recording tier sees delete for evicted id.
- Changes: `MemorySystem::admin_create_with_evictions` and the extractor's evicted-entries callback queue one `VectorJob::Delete{id, namespace}` per evicted row (`enqueue_evicted_deletes` in `memory/mod.rs`), next to the existing dashboard publish. · Tests: `memory::tests::capacity_and_decay_evictions_delete_vector_points` (capacity part). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F16.2 · Medium · Decay-cycle eviction
- Assessment: Confirmed.
- Files/symbols: `store.rs` `run_decay_cycle`; `decay.rs`.
- Reported: As above. · Decision: §3.10 · Depends on: FEAT-001 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Return evicted ids from the cycle; enqueue deletes.
- Acceptance: Test.
- Changes: `DecayScheduler::with_parts` takes an `EvictionSink` (`Arc<dyn Fn(&[EvictedEntry]) + Send + Sync>`, exported from `memory`), set before the first task starts. `run_once` and the scheduled loop pass `DecayCycleResult.evicted` to it; this includes "not due" cycles, which still evict for capacity. `MemorySystem`'s sink queues the point deletes. · Tests: `memory::decay::tests::decay_evictions_reach_the_eviction_sink`; `memory::tests::capacity_and_decay_evictions_delete_vector_points` (decay part). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F16.3 · Medium · Admin supersede keeps the vector (new)
- Assessment: Confirmed (`supersede_entry` only marks).
- Files/symbols: `memory/admin.rs` `supersede_entry`.
- Reported: (Wave 1). · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Superseded entries are not vector-eligible; enqueue delete.
- Acceptance: Test.
- Changes: After a successful mark, `supersede_entry` queues `VectorJob::Delete` for the superseded id. Consolidation supersede decisions do the same (F16.8). Superseded rows are never retried or reconciled as active. · Tests: `memory::admin::tests::supersede_removes_the_superseded_point`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F16.4 · Medium · Deletes lost during outages
- Assessment: Confirmed (best-effort, no retry).
- Files/symbols: `memory/mod.rs` `schedule_vector_delete_task`.
- Reported: Survive outages. · Decision: §3.10 · Depends on: F19 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Pending-delete queue retried by the vector worker; reconciliation catches the rest.
- Acceptance: Delete during outage applied after recovery.
- Changes: Deletes are durable in `memory_vector_pending_deletes` (key = entry id, or `namespace:<namespace>` for a namespace clear). When the tier is configured but not connected (`connecting`/`failed`), the delete is recorded as due now. A tier failure or timeout calls `record_vector_delete_failure`, which sets the next attempt to `min(30 s × 2^attempts, 1 h) × jitter(0.9–1.1)`. A full queue also persists the job. The 60 s due scan re-queues due rows, and a successful delete clears its row. With no Qdrant configured (state `disabled`) nothing is recorded; the reconciliation after the next connect removes points whose rows are gone. New store helpers: `queue_vector_delete`, `record_vector_delete_failure`, `vector_delete_attempts`, `clear_vector_delete`, `list_due_vector_deletes`, and the index `idx_memory_vector_pending_deletes_due`. · Tests: `memory::vector_worker::tests::deletes_issued_during_an_outage_are_applied_after_recovery`, `deletes_without_a_connected_tier_wait_for_it`; `memory::tests::admin_delete_survives_vector_delete_failure_and_keeps_it_pending`; `memory::store::tests::pending_vector_deletes_keep_attempts_and_back_off`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F16.5 · Medium · Stale index job resurrects a deleted point
- Assessment: Confirmed (no re-check after embed/upsert).
- Files/symbols: `memory/mod.rs` `schedule_vector_index_task`.
- Reported: Stale indexing. · Decision: §3.10 · Depends on: F19 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: After upsert, re-read the row; if missing, superseded or content hash changed, delete or re-enqueue.
- Acceptance: Delete during slow index → no point remains.
- Changes: An index job carries only the id. It reads the row with `vector_index_target` and skips rows that are missing, superseded, already `indexed`, or still before their retry deadline. It upserts under `VECTOR_INDEX_TIMEOUT`, then calls `mark_vector_indexed_if_current(id, content_hash)`, which marks the row only if it is still active with the same `content_hash` and resets the retry counter. If the mark is refused, the job reads the row again: a missing or superseded row loses the point the job just wrote, and a changed row is indexed again (at most 3 passes, then the row is left pending for the due scan). `update_entry` sets `indexed` back to `pending` in its own transaction. Admin edits no longer delete the point first: the upsert replaces it (point id = entry id), so an edit never leaves the entry without a point. · Tests: `memory::vector_worker::tests::deleting_during_a_slow_index_leaves_no_point`, `an_edit_during_indexing_is_indexed_with_the_new_content`; `memory::store::tests::edits_requeue_indexed_rows_and_stale_index_marks_are_refused`; `memory::tests::admin_edit_updates_store_and_tier_observes_a_reindex` (renamed from `..._delete_then_reindex`; it now expects index, index). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F16.6 · Medium · No reconciliation for stale vectors
- Assessment: Confirmed.
- Files/symbols: `memory/vector.rs` (new scroll), `memory/admin.rs` (new route).
- Reported: Bounded repair. · Decision: §3.10 · Depends on: F7.4 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Bounded reconciliation pass (paged scroll, max pages per run) after tier init and via `POST /admin/memory/qdrant/reconcile`; deletes points whose id is not an active row; never touches other collections.
- Acceptance: Fake-tier test; admin route auth test.
- Changes: New trait method `MemoryVectorTier::scroll_point_ids(offset, limit) -> VectorPointPage{points: Vec<VectorPoint{id, namespace}>, next_offset}`, with a default empty page. The Qdrant implementation scrolls the configured collection with payload `memory_id` and `namespace` and without vectors. A `reconcile` pass reads at most 20 pages of 256 points; it marks `not_configured` rows pending, deletes points whose id is not an active (not superseded) row of this store, and marks pending the rows whose point has no `namespace` payload or the wrong one (FEAT-007 handoff), so they are re-indexed. The pass runs once after every successful connect and through `POST /admin/memory/qdrant/reconcile`, which answers 200 `{scanned, deleted, requeued}` or 503 `vector_tier_unavailable` and inherits admin auth. It only touches the configured collection. · Tests: `memory::vector_worker::tests::reconcile_deletes_only_orphans_and_requeues_stale_payloads`; `memory::admin::tests::reconcile_route_reports_counts_and_needs_a_ready_tier`; `admin::tests::memory_admin_routes_share_parent_authentication` (reconcile returns 401 without credentials and 503 with them when no Qdrant is configured). `memory::vector::tests::live_qdrant_filters_by_namespace_and_indexes_the_payload` gained paged-scroll and namespace-delete assertions (`#[ignore]`). Integration pass 2 (review R3): several gateways with separate memory databases sharing one collection deleted each other's points on every connect. `reconcile` now deletes a point without an active row only when its `namespace` payload is a namespace this store has held: `MemoryStore::known_namespaces` checks `memories` (active or superseded rows), `memory_namespaces` and `memory_namespace_generations` (kept after a clear), in the same store task as `active_entry_namespaces`. Points of other namespaces, and points without a namespace payload and without a row, are kept. The wiki states that one memory database owns a collection. Review R4: the pass does not check that `indexed` rows still have a point; the wiki now says so (an entry whose point was removed outside the gateway is re-indexed on its next edit or a collection recreate) instead of claiming missing points are queued. · Tests: (pass 2) new `memory::vector_worker::tests::reconcile_keeps_points_of_namespaces_this_store_never_held` (an orphan of a known namespace is deleted; a point of `user::other-gateway` and a point without namespace payload survive); `reconcile_deletes_only_orphans_and_requeues_stale_payloads` now clears `user::gone` first so its orphan belongs to a namespace the store has held (assertions unchanged). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --lib admin::tests::memory_` 3 passed. Integration pass 2: live Qdrant 1.16.1 (Docker), `$env:QDRANT_TEST_URL="http://localhost:6334"; cargo test -p ai-gateway --lib memory::vector::tests::live_qdrant -- --ignored` → 1 passed (paged `scroll` with the payload selector, keyword namespace delete, payload index on an existing collection); `cargo test -p ai-gateway --lib memory` 416 passed / 0 failed / 3 ignored; full suite 5443 / 0 / 25. · Blockers: —

### F16.7 · Low · Namespace clear scope
- Assessment: `delete_namespace` filters by exact `namespace` payload; correct but untested for neighbours.
- Files/symbols: `vector.rs` `delete_namespace`.
- Reported: Never remove unrelated vectors. · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Test that the filter is an exact match.
- Acceptance: Test passes.
- Changes: The new `namespace_delete_filter(namespace)` is a single `must` condition with an explicit `MatchValue::Keyword`. It replaces `Condition::matches("namespace", String)`, which qdrant-client turns into a Text match for values that contain whitespace. After a namespace delete, the worker re-queues rows written to that namespace since the clear. · Tests: `memory::vector::tests::namespace_delete_filter_is_one_exact_keyword_match`; `memory::vector_worker::tests::namespace_deletes_keep_neighbouring_namespaces_and_requeue_new_entries` (`user::team::child` keeps its point and is never re-indexed). Integration pass 2 (review R3): reconciliation orphan deletes are limited to namespaces this store has held, so points of unrelated namespaces in a shared collection are never removed (see F16.6; test `reconcile_keeps_points_of_namespaces_this_store_never_held`). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. Integration pass 2: 416 passed / 0 failed / 3 ignored. · Blockers: —

### F16.8 · Low · Consolidation vector bookkeeping
- Assessment: Merge indexes the merged entry and deletes sources best-effort, without status bookkeeping.
- Files/symbols: `memory/consolidation.rs` `apply_merge`, `schedule_vector_index`.
- Reported: Lifecycle consistency. · Decision: §3.10 · Depends on: F19 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Route through the vector worker (status tracked, retried).
- Acceptance: Consolidation tests still pass; status `indexed`.
- Changes: `ConsolidationContext.vector_tier` is replaced by `vector_jobs: Option<VectorJobSender>`. A merge queues `Index(merged)` plus `Delete` for each source, and a supersede decision queues `Delete`. The direct tier calls (`schedule_vector_index`, `schedule_vector_delete` in consolidation.rs) are deleted. Status bookkeeping and retries come from the worker. · Tests: `memory::consolidation::tests::happy_path_merges_duplicates_and_supersedes_sources` (asserts the exact queued jobs); `memory_enhancement_integration::consolidation_merges_near_duplicates_and_supersedes_sources` (merged entry indexed, both source points deleted); `tests/performance.rs` context literal updated. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --test suite memory_` 60 passed. · Blockers: —

---

## F17 · Medium · Qdrant authentication unsupported

### F17 · Medium · Parent
- Reported: No API key; secured clusters and Qdrant Cloud unusable.
- Assessment: Confirmed. Children F17.1–F17.5.
- Files/symbols: `memory/config.rs` `MemoryQdrantConfig`; `memory/vector.rs` `QdrantMemoryVectorTier::new`; `memory/admin.rs` `recreate_qdrant_collection`; `admin/mod.rs`.
- Decision: §3.10 · Depends on: FEAT-002 · Assigned: FEAT-007 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F17 criteria.
- Changes: FEAT-007 (see children). Without a key the client connects unauthenticated, so existing local configurations keep working. · Tests: see children. · Verification: every child is Fixed and verified (no live authenticated Qdrant run; see F7.4 for the live test, which also accepts `QDRANT_TEST_API_KEY`). · Blockers: —

### F17.1 · Medium · No API key configuration
- Assessment: Confirmed.
- Files/symbols: `MemoryQdrantConfig`; `QdrantMemoryVectorTier::new`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: `api_key` (input only, skip_serializing), `api_key_encrypted`, `api_key_env` mirroring `JevConfig`; client built with `.api_key(..)` (qdrant-client 1.20 builder).
- Acceptance: Unit test resolves key from each source; builder receives it.
- Changes: `memory/config.rs` `MemoryQdrantConfig`: `api_key` (`skip_serializing`), `api_key_encrypted` and `api_key_env` (`skip_serializing_if = "Option::is_none"`, so files without a key serialize unchanged), `api_key_configured` (read-only GET echo, accepted on input so a GET → PUT round trip passes `deny_unknown_fields`, never serialized, cleared on save); `resolve_api_key()` (`api_key` → decrypted `api_key_encrypted` → `api_key_env` read as an env var when it is a name, else a literal; an unset variable yields no key, its name is never sent) and `has_api_key_configured()`. `memory/vector.rs` `qdrant_client_config(&MemoryQdrantConfig) -> Result<QdrantConfig, MemoryError>` (normalized URL, `.api_key(resolved)`; rejects a key that is not a valid header value without echoing it, because qdrant-client's interceptor would put the key into its error text; warns when a key goes over non-loopback `http://` and when a configured key does not resolve) and `qdrant_client(&MemoryQdrantConfig) -> Result<Qdrant, MemoryError>`, used by `QdrantMemoryVectorTier::new`. Admin form control in F17.3. · Tests: `memory::vector::tests::client_config_carries_the_key_from_each_source` (none, `api_key`, `api_key_encrypted`, `api_key_env` → `QdrantConfig.api_key`; unset env var → `None`), `unsendable_key_is_rejected_without_echoing_it`, `memory::config::tests::qdrant_debug_and_serialization_never_show_key_material`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F17.2 · Medium · Recreate endpoint builds an unauthenticated client
- Assessment: Confirmed.
- Files/symbols: `memory/admin.rs` `recreate_qdrant_collection`.
- Reported: — · Decision: §3.10 · Depends on: F17.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Shared client constructor.
- Acceptance: Review + test.
- Changes: `recreate_qdrant_collection` builds its client with `vector::qdrant_client(&qdrant_config)` (same URL normalization and API key as the tier); its check/delete error messages use `describe_qdrant_error` (fixed text for auth failures). The "reload or restart" message is unchanged (F18.3, FEAT-008). · Tests: `memory::vector::tests::client_config_carries_the_key_from_each_source` covers the shared constructor; review: outside tests, `qdrant_client_config` is the only `Qdrant::from_url` call in `memory/`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F17.3 · Medium · Secret handling
- Assessment: N/A until F17.1.
- Files/symbols: `admin/mod.rs` `normalize_config_for_storage`, `redact_config_for_response`.
- Reported: No exposure in responses/forms/logs. · Decision: §3.4 · Depends on: F17.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Encrypt plaintext on save, redact in GET (`api_key_configured`), never log.
- Acceptance: GET never contains the key; log capture test.
- Changes: Storage normalization in F2.7. `admin/mod.rs` `redact_memory_qdrant_credentials` (from `redact_config_for_response`, so GET /admin/config, the PATCH response and config-history redaction): removes `api_key`/`api_key_encrypted`, shows `api_key_env` only when it is an env var name, adds `api_key_configured`. `MemoryQdrantConfig` has a manual `Debug` that prints `[redacted]` for the three key fields. Log lines name no key. `index.html`: `mem-qdrant-api-key` password input (`autocomplete=new-password`, always rendered empty; placeholder "Configured (leave blank to keep)" or "Configured: <ENV_NAME> …" from `api_key_configured`); blank keeps the stored key and is not sent; a typed value goes to `qdrant.api_key_env` and is classified by the backend; "Clear Key" (enabled only when a key is configured, refuses while other memory edits are unsaved, asks for confirmation) sends PATCH `{"qdrant":{"api_key_env":null,"api_key_encrypted":null}}`; `api_key_configured` is stripped from the PATCH baseline and the PUT body; after a global Save the memory section is reloaded from the server (`memRefreshAfterSave`) so the status is correct and no typed key stays in the page. · Tests: `admin::tests::redact_config_for_response_hides_memory_qdrant_credentials`, `admin::tests::memory_qdrant_key_round_trips_through_admin_saves_without_exposure` (GET and PATCH bodies never contain the key or `api_key_encrypted`; the YAML has no plaintext), `memory::config::tests::qdrant_debug_and_serialization_never_show_key_material`, `memory::vector::tests::client_setup_logs_never_contain_the_key` (TRACE-level capture of the TLS, unresolved-key, undecryptable-key and invalid-key paths). · Verification: `cargo test -p ai-gateway --lib admin::` 165 passed / 0 failed; `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --test suite xss_lint::` 6 passed. chrome-devtools (debug build, temp config, flows listed under F2.7): the input is `type=password`, empty after load and save; the placeholder and Clear Key state follow `api_key_configured`; an env var name showed as "Configured: FEAT007_QDRANT_KEY_ENV (leave blank to keep)"; console errors were only the temp config's unreachable provider (`POST providers/models` 400) and disabled-memory endpoints (503). · Blockers: —

### F17.4 · Low · TLS
- Assessment: `https://` URLs use TLS in the gRPC client; untested here.
- Files/symbols: `vector.rs`.
- Reported: Support TLS. · Decision: §3.10 · Depends on: F23 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Document; URL validation keeps `https`.
- Acceptance: Normalization test keeps https.
- Changes: `normalize_qdrant_url` and validation accept `https` unchanged (including Qdrant Cloud hosts); a key sent over non-loopback `http://` logs a warning. Documented in the `memory/vector.rs` module docs and the admin form hint ("Use https:// for TLS"); wiki text is D07 (FEAT-010). · Tests: `memory::vector::tests::qdrant_url_rewrites_only_the_exact_rest_port` (`https://qdrant.example.com`, `https://…:6333` → `:6334`, `https://abc-123.eu-central.aws.cloud.qdrant.io:6334` unchanged), `client_setup_logs_never_contain_the_key` (TLS warning). · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F17.5 · Low · Actionable auth errors
- Assessment: Errors are `Qdrant … failed: {error}`; may include server text but no key.
- Files/symbols: `vector.rs`.
- Reported: Content-safe errors. · Decision: §3.10 · Depends on: F18.4 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Classify Unauthenticated/PermissionDenied as `auth_failed` with a fixed message.
- Acceptance: Classification unit test.
- Changes: `memory/vector.rs` `pub enum VectorErrorClass {Unavailable, AuthFailed, NotFound, DimensionMismatch, InvalidConfig, Other}`; `classify_qdrant_error(&QdrantError)` (gRPC 16/7 → `AuthFailed`, 5 → `NotFound`, 14/4/1, resource exhausted and IO → `Unavailable`, invalid URI → `InvalidConfig`; codes compared as `i32`, so no new `tonic` dependency); `describe_qdrant_error` replaces the server text of auth failures with "Qdrant rejected the credentials (authentication failed); check memory.qdrant.api_key_env or store a new API key"; every Qdrant call in the tier maps errors through it (`Qdrant <operation> failed: …`, same prefix as before). · Tests: `memory::vector::tests::grpc_auth_failures_classify_as_auth_failed_with_a_fixed_message`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

---

## F18 · Medium · Qdrant does not recover after startup failure

### F18 · Medium · Parent
- Reported: Vector search disabled until restart; misleading recreate message.
- Assessment: Confirmed. Children F18.1–F18.5.
- Files/symbols: `gateway/mod.rs` `build_memory_vector_tier`, `apply_runtime_config_update`; `memory/admin.rs` `recreate_qdrant_collection`.
- Decision: §3.10 · Depends on: FEAT-007 · Assigned: FEAT-008 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F18 criteria.
- Changes: A connection supervisor in `memory/vector_worker.rs`; see children (all Fixed and verified). · Tests: see children. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --lib gateway::tests::gateway_qdrant` 2 passed. FEAT-010: wiki "Background indexing, retries and recovery", the `vector_status` table (states and error classes), "Reconciliation and collection management" (recreate message quoted verbatim from `admin.rs` `recreate_message`) and "Degraded Operation". · Blockers: —

### F18.1 · Medium · Startup failure is permanent
- Assessment: Confirmed (tier `None`, never retried).
- Files/symbols: `gateway/mod.rs` `build_memory_vector_tier`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Vector tier supervisor owned by `MemorySystem` retrying with bounded exponential backoff and jitter.
- Acceptance: Fake connector fails twice then succeeds → tier installed without restart.
- Changes: New `VectorTierConnector` trait (`connect() -> Result<Arc<dyn MemoryVectorTier>, (VectorErrorClass, String)>`, plus `delete_collection()`) and the production `QdrantConnector{qdrant config, embedding provider entry}`. `MemorySystem::configure_vector_tier(Option<Arc<dyn VectorTierConnector>>)` stops the previous supervisor, clears the tier and, given a connector, starts one supervisor in the background. The supervisor retries `Unavailable`/`NotFound`/`Other` with `min(5 s × 2^(n-1), 10 min) × jitter(0.9–1.1)`, bounds each attempt to 60 s, installs the tier on success and then runs one reconciliation (F16.6). `build_memory_runtime` builds the system without a tier and calls `configure_vector_tier`, so startup never waits for Qdrant; the client's blocking health check runs on the blocking pool. `build_memory_vector_tier` is deleted; `MemorySystem::set_vector_tier` stays for tests and installs a tier directly. · Tests: `memory::vector_worker::tests::connector_failing_twice_then_succeeding_becomes_ready_without_restart` (paused clock: ready after 3 attempts; the entry written during the outage gets indexed); `gateway::tests::gateway_qdrant_startup_failure_preserves_fts_memory` (still passes, and `GET /admin/memory/stats` now reports `vector_status.state = "connecting"`). Browser check (debug build, Qdrant unreachable): the stats line showed "Connecting ... · N attempts" with N rising from 1 to 5 over about 3 minutes, and lexical memory stayed enabled. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored; `cargo test -p ai-gateway --lib gateway::tests::gateway_qdrant` 2 passed. · Blockers: —

### F18.2 · Medium · Reload only rebuilds on Qdrant config change
- Assessment: Confirmed.
- Files/symbols: `gateway/mod.rs` `apply_runtime_config_update` (`qdrant_config_changed`).
- Reported: — · Decision: §3.10 · Depends on: F18.1 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Supervisor recovers independently; reload restarts it only on config change.
- Acceptance: Test.
- Changes: The supervisor recovers on its own. On reload, `memory_vector_inputs` (the `memory.qdrant` section plus the matching `providers` entry) is compared between the live and the new config, and only a change calls `configure_vector_tier` (after a successful `system.reload`). The `qdrant_config_changed` / `rebuilt_memory_vector` plumbing is deleted, and `MemorySystem::reload` no longer clears the tier. · Tests: `gateway::tests::gateway_qdrant_reload_reconnects_only_when_vector_inputs_change`: adding Qdrant starts the supervisor (an unknown embedding provider ends `failed` after 1 attempt); an unrelated memory change leaves the status untouched; removing Qdrant sets `disabled`; the same `MemorySystem` Arc is kept throughout. · Verification: `cargo test -p ai-gateway --lib gateway::tests::gateway_qdrant` 2 passed. · Blockers: —

### F18.3 · Low · Recreate message is wrong
- Assessment: Confirmed ("Reload config or restart gateway to reinitialize").
- Files/symbols: `memory/admin.rs` `recreate_qdrant_collection`.
- Reported: — · Decision: §3.11 · Depends on: F18.1 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Trigger supervisor reinit; message states actual behavior.
- Acceptance: Response text test.
- Changes: `DELETE /admin/memory/qdrant/collection` calls `MemorySystem::recreate_vector_collection`. That stops the supervisor, deletes the collection through the connector (the same authenticated client as the tier, built on the blocking pool), runs `mark_all_vector_entries_pending` (which now also resets retry counters and deadlines) and restarts the supervisor, which recreates the collection on connect. The response is 200 with "Qdrant collection '<name>' deleted; the vector tier is reinitializing and every entry is queued for re-indexing. Lexical retrieval stays available." Without Qdrant or a connector it answers 400 `not_configured`. A failed delete answers 500 `qdrant_delete_error`, and the supervisor reconnects anyway. The admin UI shows the server message and refreshes the stats. · Tests: `memory::admin::tests::recreate_reports_what_it_actually_does`; `memory::vector_worker::tests::recreate_queues_every_entry_and_restarts_the_supervisor`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F18.4 · Medium · No error classification or status
- Assessment: Confirmed.
- Files/symbols: `vector.rs`.
- Reported: Distinguish connectivity/auth/missing collection/dimension/config. · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Error classes; persistent classes stop retrying; status in `GET /admin/memory/stats` `vector_status`.
- Acceptance: Unit tests per class.
- Changes: `QdrantMemoryVectorTier::connect` returns the class with the content-safe message (`VectorFailure`). The collection dimension check now produces `DimensionMismatch`. Embedding HTTP 401/403 is `AuthFailed`, 408/429/5xx is `Unavailable`, and a transport error is `Unavailable`. qdrant-client reports a refused connect as gRPC `Internal` with the message "Failed to connect to …"; that is now `Unavailable` (the browser check found it reported as `Other` before this fix). OAuth or Bedrock embedding providers, a provider without a base URL, and a missing provider are `InvalidConfig`. `VectorErrorClass::is_persistent` (`AuthFailed`, `DimensionMismatch`, `InvalidConfig`) stops the supervisor in state `failed`. `VectorErrorClass` serializes as snake_case. `VectorTierStatus{state: disabled|connecting|ready|failed, error_class, attempts, next_attempt_at}` is returned as `vector_status` by `GET /admin/memory/stats` and rendered in the admin stats panel (`#mem-vector-status`). · Tests: `memory::vector::tests::connect_failures_are_classified_for_the_supervisor`, `unusable_embedding_providers_fail_as_invalid_config_without_network`; `memory::vector_worker::tests::persistent_connect_failures_stop_retrying` (one attempt each over 2 h of virtual time); `memory::admin::tests::reconcile_route_reports_counts_and_needs_a_ready_tier` (the stats shape). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F18.5 · Low · No duplicate workers
- Assessment: New requirement for the supervisor.
- Files/symbols: new supervisor.
- Reported: — · Decision: §3.10 · Depends on: F18.1 · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: One supervisor task per system; replaced (aborted) on reconfigure and on drop.
- Acceptance: Repeated reload test: one task.
- Changes: Each `MemorySystem` owns one `VectorIndexWorker`: one worker task whose running jobs live in its `JoinSet`, plus at most one supervisor. Configure, install and recreate abort the previous supervisor under a mutex and bump a generation counter, so a supervisor from an older generation can no longer install a tier or report status. Drop aborts the worker, its jobs and the supervisor. · Tests: `memory::vector_worker::tests::repeated_configuration_keeps_exactly_one_supervisor` (4 configures leave exactly 1 live `connect` future each time; `configure(None)` leaves 0 and state `disabled`). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

---

## F19 · Medium · Indexing outages amplify retries

### F19 · Medium · Parent
- Reported: Each response requeues every pending entry; ~5-minute delay reset.
- Assessment: Confirmed. Children F19.1–F19.6.
- Files/symbols: `memory/mod.rs` `schedule_unindexed_entries`, `schedule_vector_index_task`, `mark_vector_retry`; `memory/store.rs` `mark_vector_pending`, `list_pending_vector_retries`.
- Decision: §3.10 · Depends on: FEAT-001 · Assigned: FEAT-008 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F19 criteria.
- Changes: Retries are deduplicated and bounded in the vector worker. Durable state uses the existing `memories.vector_*` columns (status, retry count, last attempt, next retry, last error) plus `memory_vector_pending_deletes`; the in-flight set lives in memory (interpretation 8). See children (all Fixed and verified). · Tests: see children. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. FEAT-010: wiki documents the index retry schedule (30 s doubling to 1 h, ±10 % jitter), connect backoff (5 s doubling to 10 min, 60 s per attempt), the 60 s due scan, persisted pending deletes, the 256-job queue with 4 concurrent calls and the disabled-state behavior, matching `vector_worker.rs` constants. · Blockers: —

### F19.1 · Medium · Response path requeues all pending
- Assessment: Confirmed (`extract_explicit_response` → `schedule_unindexed_entries`).
- Files/symbols: `memory/mod.rs`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Remove; the vector worker owns retries.
- Acceptance: Two responses during an outage → zero extra index attempts.
- Changes: `schedule_unindexed_entries` is gone from `extract_explicit_response` (F14.5). · Tests: `memory::tests::responses_during_an_indexing_outage_add_no_index_attempts`: two `process_response` calls during an outage leave the index call count at 1, and `vector_next_retry_at` and `vector_retry_count` (1) unchanged. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F19.2 · Medium · `mark_vector_pending` resets the deadline
- Assessment: Confirmed (`vector_next_retry_at = NULL`).
- Files/symbols: `store.rs` `mark_vector_pending`.
- Reported: Delay reset. · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: New-entry enqueue only for `not_configured`/new rows; retries keep their deadline.
- Acceptance: Deadline preserved test.
- Changes: `mark_vector_pending` changes only `not_configured` and `indexed` rows; `pending`/`retry` rows keep their state and deadline. `update_entry` keeps retry deadlines too, and index jobs skip rows whose deadline has not passed. · Tests: `memory::store::tests::mark_vector_pending_keeps_an_existing_retry_deadline`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F19.3 · Medium · Fixed 5-minute delay
- Assessment: Confirmed.
- Files/symbols: `memory/mod.rs` `mark_vector_retry`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Exponential backoff (30 s base, ×2, cap 1 h) with ±10 % deterministic-seedable jitter, from `vector_retry_count`.
- Acceptance: Schedule unit test.
- Changes: `index_retry_delay(failures, jitter) = min(30 s × 2^vector_retry_count, 1 h) × clamp(jitter, 0.9, 1.1)` replaces the fixed 5 minutes. `VectorSchedule` injects the clock and the jitter source (production: `Utc::now` and `rand::rng()`). A successful index resets `vector_retry_count`. · Tests: `memory::vector_worker::tests::backoff_schedules_double_and_cap_with_bounded_jitter` (30, 60, 120, 240, 480, 960, 1920, 3600, 3600 s; connect 5, 10, 20, 40, 80, 160, 320, 600 s; jitter bounds); `failed_index_attempts_back_off_and_recover` (fixed clock: deadlines start+30 s, then +60 s; a scan before the deadline makes no call; count reset after success). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F19.4 · Medium · No in-flight dedupe
- Assessment: Confirmed.
- Files/symbols: `memory/mod.rs`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: In-flight id set in the worker; bounded queue.
- Acceptance: Concurrent enqueue of one id → one index call.
- Changes: A claims map (job key → rerun flag) coalesces queued and running jobs per entry id or namespace. An index enqueue for an id that is already running sets one rerun, so the newest content is indexed. The queue is a bounded `mpsc` (256) with at most 4 concurrent jobs; a full queue falls back to durable state (F16.4) instead of waiting. · Tests: `memory::vector_worker::tests::concurrent_enqueues_of_one_id_index_it_once` (24 enqueues, including 8 during the call, give 1 index call). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F19.5 · Medium · Periodic retry only every decay cycle
- Assessment: Confirmed (`VectorRetryCallback` invoked after decay).
- Files/symbols: `memory/decay.rs`.
- Reported: Resume after recovery. · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Worker scans due rows every 60 s in bounded batches.
- Acceptance: Recovery test with paused clock.
- Changes: The worker runs a due scan every 60 s: `list_pending_vector_retries(now, 50)` plus `list_due_vector_deletes(now, 50)`, only while a tier is installed. A full batch triggers another scan once the in-flight set drains (at most 20 scans per interval). Installing a tier and reconciliation also trigger a scan. The decay cycle no longer drives retries. · Tests: `memory::vector_worker::tests::connector_failing_twice_then_succeeding_becomes_ready_without_restart` (paused clock; the entry written during the outage is indexed after recovery); `failed_index_attempts_back_off_and_recover`. · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

### F19.6 · Medium · Retries for superseded entries
- Assessment: Confirmed (`list_pending_vector_retries` has no `superseded_by` filter).
- Files/symbols: `store.rs` `list_pending_vector_retries`.
- Reported: No stale retries. · Decision: §3.10 · Depends on: — · Assigned: FEAT-008 · Status: Fixed and verified
- Remediation: Filter superseded; re-check before upsert (F16.5).
- Acceptance: Test.
- Changes: `list_pending_vector_retries(as_of, limit)` adds `superseded_by IS NULL` and `LIMIT`. `mark_unconfigured_vector_entries_pending` skips superseded rows. Index jobs re-check the row before and after the upsert (F16.5). · Tests: `memory::store::tests::pending_vector_retry_listing_is_bounded_and_skips_superseded_rows`; `pending_vector_retry_listing_is_due_and_deterministic` (updated call). · Verification: `cargo test -p ai-gateway --lib memory` 408 passed / 0 failed / 3 ignored. · Blockers: —

---

## F20 · Medium · database_path change silently discards other reload changes

### F20 · Medium · Parent
- Reported: Path change drops the other memory settings of the save.
- Assessment: Confirmed. Children F20.1–F20.6.
- Files/symbols: `gateway/mod.rs` `apply_runtime_config_update`; `admin/mod.rs` `update_config`, `reload_config`; `gateway/handlers.rs` `reload_config`; `config_history/admin.rs` restore; `prompt_library/admin.rs`; `webhooks/admin.rs`.
- Decision: §3.11 · Depends on: — · Assigned: FEAT-002 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F20 criteria.
- Changes: F20.1–F20.6 closed by FEAT-002 (see children); FEAT-010 wiki "Hot Reload" (all-or-nothing apply, `database_path` → 409 `restart_required` field `memory.database_path`, rejected reload keeps the previous config and sets `memory_reload_error`) and "Memory settings" (`PATCH /admin/config/memory` status codes). · Tests: see children. · Verification: see children; wiki checked against `gateway/mod.rs` `ConfigApplyRejection` and `admin/mod.rs` `patch_memory_config` (FEAT-010). · Blockers: —

### F20.1 · Medium · Memory changes dropped while live config shows them
- Assessment: Confirmed. Old system kept; `state.config` already holds the new config.
- Files/symbols: `gateway/mod.rs` `apply_runtime_config_update` (memory match arm).
- Reported: — · Decision: §3.11 · Depends on: — · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Precheck before any mutation; reject the whole update.
- Acceptance: Reload with path change leaves every live setting unchanged.
- Changes: `gateway/mod.rs`: `ConfigApplyRejectionKind {RestartRequired, InvalidComponent, ReloadFailed}`, `ConfigApplyRejection {kind, field, message}` (`Display`, `IntoResponse`); `pub async fn precheck_runtime_config_update(&AppState, &Config)` (active memory + enabled new memory + different `database_path` → `RestartRequired` field `memory.database_path`; `MemorySystem::validate_reload` failure → `InvalidComponent` field `memory`); `apply_runtime_config_update` now returns `Result<(), ConfigApplyRejection>` and runs the precheck before any state mutation; enabling memory builds the system before the config is published. · Tests: `gateway::tests::gateway_memory_reload_preserves_store_and_rejects_path_change` (Err `RestartRequired`, live config equal to the last accepted one, running system keeps `max_injection_tokens` 123 and its path although the rejected update also changed it to 321), `memory_remediation::reload_with_database_path_change_is_rejected_and_reported`. · Verification: `cargo test -p ai-gateway --lib gateway::` 205 passed; `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. · Blockers: —

### F20.2 · Medium · Success reported
- Assessment: Confirmed (200 "Configuration updated/reloaded successfully").
- Files/symbols: `admin/mod.rs` `update_config`, `reload_config`.
- Reported: — · Decision: §3.11 · Depends on: F20.1 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: 409 `restart_required` naming `memory.database_path`.
- Acceptance: Integration test.
- Changes: `ConfigApplyRejection::into_response` → 409 `{"error":{"type":"restart_required","field","message"}}`, 400 `invalid_configuration`, 500 `reload_failed`. Every caller returns it instead of success: `admin/mod.rs` `update_config`, `patch_memory_config`, `update_smart_routing_config`, `reload_config`; `gateway/handlers.rs` `reload_config`; `config_history/admin.rs` `restore_snapshot`; `prompt_library/admin.rs` `update_config`; `webhooks/admin.rs` `update_webhooks`; `GatewayServer::reload_config` maps it to `GatewayError::Configuration`. Test call sites now `.expect("reload applies")`. · Tests: `memory_remediation::put_database_path_change_is_rejected_before_any_write` (PUT and PATCH), `memory_remediation::reload_with_database_path_change_is_rejected_and_reported`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed; `config_history_safety_net::` 29, `prompt_library_admin::` 11, `webhooks_admin::` 10, `webhooks_reload::` 4 passed; changed call-site modules `decisions_front_door:: guardrail_e2e:: loop_detection_integration:: loop_detection_reload:: output_caps:: streaming_resume:: structured_output_reload:: web_search_injection::` 92 passed / 1 ignored. · Blockers: —

### F20.3 · Medium · `MemorySystem::reload` errors swallowed (new)
- Assessment: Confirmed (warn only).
- Files/symbols: `gateway/mod.rs`.
- Reported: (Wave 1). · Decision: §3.11 · Depends on: F20.1 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Precheck builds the memory components; failures reject with the field.
- Acceptance: Test with invalid memory component config.
- Changes: `memory/mod.rs` `pub fn MemorySystem::validate_reload(&MemoryConfig)` (the settings checks `reload` runs before mutating; `reload` calls it) runs in the precheck; enabling memory on reload builds the system before publishing and a construction error rejects the update (`InvalidComponent`, field `memory`); a `system.reload` error after the precheck (not expected) returns `ReloadFailed` field `memory` instead of a warn-only log. · Tests: `gateway::tests::gateway_memory_reload_preserves_store_and_rejects_path_change` (`consolidation_max_concurrent_batches = 9` → Err `InvalidComponent` field `memory`, live config unchanged, running system keeps 2). · Verification: `cargo test -p ai-gateway --lib gateway::` 205 passed; `cargo test -p ai-gateway --lib memory` 288 passed / 2 ignored. · Blockers: —

### F20.4 · Low · Smart-router reload failure is a silent early return (new)
- Assessment: Confirmed (`reload_smart_router` error → `return`, callers report success).
- Files/symbols: `gateway/mod.rs` `apply_runtime_config_update`.
- Reported: (Wave 1, §3.11 "do not report success"). · Decision: §3.11 · Depends on: F20.1 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Return it as a rejection through the new result type.
- Acceptance: Callers surface the error.
- Changes: the `reload_smart_router` early `return` is now `Err(ReloadFailed, field "smart_routing")`; it happens before the config is published, so nothing is applied; callers answer 500 `reload_failed` (F20.2). · Tests: `gateway::tests::smart_router_reload_failure_rejects_the_whole_update` (Jev classifier without a key; Err `ReloadFailed` field `smart_routing`, live config unchanged, `memory_reload_error` stays empty). · Verification: `cargo test -p ai-gateway --lib gateway::` 205 passed. · Blockers: —

### F20.5 · Medium · YAML saved before rejection
- Assessment: Confirmed (`save_config` precedes apply in `update_config` and config-history restore).
- Files/symbols: `admin/mod.rs` `update_config`; `config_history/admin.rs`.
- Reported: — · Decision: §3.11 · Depends on: F20.1 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Precheck before save.
- Acceptance: Rejected PUT leaves the file byte-identical.
- Changes: `precheck_runtime_config_update` runs before `capture_before_overwrite`/`save_config` in every save path: `update_config`, `patch_memory_config`, `update_smart_routing_config`, config-history `restore_snapshot`, prompt-library `update_config`, `update_webhooks`. Reload-from-disk paths have no save; a rejected reload skips `record_applied_hash_for_current`, so the edited file stays visible as drift. · Tests: `memory_remediation::put_database_path_change_is_rejected_before_any_write` (YAML byte-identical after the rejected PUT and PATCH). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed; `config_history_safety_net::` 29 passed. · Blockers: —

### F20.6 · Low · Active vs attempted not distinguishable
- Assessment: Confirmed.
- Files/symbols: `admin/mod.rs` `get_config`.
- Reported: — · Decision: §3.11 · Depends on: F20.1 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: GET returns active config plus `memory_reload_error` (last rejection) like `guardrail_reload_error`; UI shows rejection text.
- Acceptance: Test.
- Changes: `AppState.memory_reload_error: Arc<RwLock<Option<String>>>` (initialized next to `guardrail_reload_error`); `apply_runtime_config_update` sets it for rejections whose field is `memory` or `memory.*` and clears it on success. `GET /admin/config` returns the active config, `memory_revision` and, when set, `memory_reload_error`. UI: `mem-reload-error` alert (`role="alert"`, `textContent`). Save-path prechecks that reject before writing do not set it (the file and live config still agree). · Tests: `memory_remediation::reload_with_database_path_change_is_rejected_and_reported` (GET shows the error and the active `max_injection_tokens` 500; a later valid reload clears it), `gateway::tests::gateway_memory_reload_preserves_store_and_rejects_path_change`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. chrome-devtools: after a file edit + 409 reload, the memory tab showed the alert naming `memory.database_path` and the active path in the form. · Blockers: —

---

## F21 · Medium · Reload-enabled memory misses dashboard eviction events

### F21 · Medium · Parent
- Reported: Startup and reload wiring differ.
- Assessment: Confirmed. Children F21.1–F21.4.
- Files/symbols: `gateway/mod.rs` `build_memory_system`, `apply_runtime_config_update`; `memory/mod.rs` `set_eviction_publisher`.
- Decision: §3.11 · Depends on: FEAT-001 · Assigned: FEAT-002 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F21 criteria.
- Changes: F21.1–F21.4 closed by FEAT-002 (see children). · Tests: see children. · Verification: see children. · Blockers: — (FEAT-005/FEAT-008 workers must follow the F21.4 pattern).

### F21.1 · Medium · Publisher not set on reload enable
- Assessment: Confirmed.
- Files/symbols: `gateway/mod.rs` `(None, Some(config))` arm.
- Reported: — · Decision: §3.11 · Depends on: F21.2 · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Single build function used by both paths.
- Acceptance: Reload-enable then forced eviction → dashboard event.
- Changes: the reload enable arm now uses `build_memory_runtime` with `MemoryRuntimeDeps { config_arc: state.config, memory_events: state.memory_events, dispatch: OnceLock::from(InternalDispatchContext::from_state(state)) }`, which always calls `set_eviction_publisher`. · Tests: `memory_remediation::reload_enabled_memory_publishes_capacity_evictions` (memory off at startup, enabled by file edit + `POST /admin/config/reload`, three admin creates at capacity 2 → exactly one `Eviction` event, count 1, for the hashed namespace). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. · Blockers: —

### F21.2 · Medium · Duplicated construction drifts
- Assessment: Confirmed (two `MemorySystem::new_with_vector` call sites).
- Files/symbols: `gateway/mod.rs`.
- Reported: — · Decision: §3.11 · Depends on: — · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: `build_memory_runtime` helper.
- Acceptance: One construction site.
- Changes: `build_memory_system` replaced by `pub(crate) async fn build_memory_runtime(&Config, &MemoryRuntimeDeps) -> Result<Option<Arc<MemorySystem>>, MemoryError>` (vector tier, routed extraction adapter, eviction publisher); `GatewayServer::new` (keeps the "continue without memory" error log) and the reload enable arm both call it. `MemorySystem::new_with_vector` now has one gateway call site. The Qdrant tier rebuild for a running system is unchanged except that it is skipped when no system is running (the enable path builds its own tier). · Tests: `memory_remediation::reload_enabled_memory_publishes_capacity_evictions`, `memory_remediation::repeated_enable_disable_reloads_publish_each_eviction_once`; startup path: `gateway::tests::gateway_qdrant_startup_failure_preserves_fts_memory`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed; `cargo test -p ai-gateway --lib gateway::` 205 passed. · Blockers: —

### F21.3 · Medium · Capacity evictions never reach the dashboard (new)
- Assessment: Confirmed (only decay-cycle evictions publish).
- Files/symbols: `store.rs` `store_entry`; `memory/mod.rs`.
- Reported: (Wave 1). · Decision: §3.11 · Depends on: FEAT-001 evicted ids · Assigned: FEAT-002 · Status: Fixed and verified
- Remediation: Publish eviction events for capacity evictions.
- Acceptance: Test.
- Changes: `MemorySystem` keeps `eviction_publisher: std::sync::RwLock<Option<Arc<dyn EvictionEventPublisher>>>`; `set_eviction_publisher` stores it and forwards it to the decay scheduler; `admin_create_with_evictions` calls `publish_capacity_evictions`, one `publish_eviction(namespace, count)` per namespace of `StoreOutcome::Stored{evicted}`. Extraction-path capacity evictions still go through `store_entry` and are not published (FEAT-005 switches extraction to `store_entry_checked`). · Tests: `memory_remediation::reload_enabled_memory_publishes_capacity_evictions`, `memory_remediation::repeated_enable_disable_reloads_publish_each_eviction_once`. · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed; `cargo test -p ai-gateway --lib memory` 288 passed / 2 ignored. · Blockers: —

### F21.4 · Low · Disable stops workers; no duplicates on repeated reloads
- Assessment: Decay scheduler cancels on drop; new workers (extraction queue, vector supervisor) must follow.
- Files/symbols: `memory/decay.rs` `Drop`; new workers.
- Reported: — · Decision: §3.11 · Depends on: F21.2 · Assigned: FEAT-002 (pattern) · Status: Fixed and verified
- Remediation: `MemorySystem` owns worker handles and aborts them on drop; repeated reload does not duplicate subscriptions.
- Acceptance: Test with repeated reloads.
- Changes: the publisher is a single slot on `MemorySystem` and on `DecayScheduler`, so setting it again replaces it; disabling memory drops the system and `DecayScheduler::drop` cancels its task (existing); a rejected enable drops the half-built system before anything is published. Pattern for FEAT-005/FEAT-008: new workers are owned by `MemorySystem` and stopped in `Drop`. · Tests: `memory_remediation::repeated_enable_disable_reloads_publish_each_eviction_once` (enable → disable → enable → enable; a `Weak` to the first system no longer upgrades after disable; two over-capacity creates publish `[1, 1]`). · Verification: `cargo test -p ai-gateway --test suite memory_remediation::` 12 passed. · Blockers: —

---

## F22 · Medium · Memory feedback modifies responses; documented as headers

### F22 · Medium · Parent
- Reported: `show_feedback` appends text; wiki says headers.
- Assessment: Confirmed. Children F22.1–F22.8.
- Files/symbols: `memory/config.rs` `MemoryConfig::default`; `memory/mod.rs` `format_feedback_suffix`; `gateway/handlers.rs` `finalize_memory_response`, `memory_feedback_chunk`, `relay_passthrough_producer`; `index.html`.
- Decision: §3.8 · Depends on: — · Assigned: FEAT-009 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F22 criteria.
- Changes: FEAT-009: F22.1, F22.2, F22.4, F22.5, F22.7; FEAT-010: F22.3, F22.6, F22.8 wiki "Memory Feedback". · Tests: see children. · Verification: every child Fixed and verified. · Blockers: —

### F22.1 · Medium · Default true
- Assessment: Confirmed.
- Files/symbols: `MemoryConfig::default`.
- Reported: — · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Default false; explicit true preserved.
- Acceptance: Default request body unchanged.
- Changes: `MemoryConfig::default().show_feedback = false` (field doc states the default and the exclusions); an explicit `show_feedback: true` is preserved (the serde default applies only when the key is absent). · Tests: `memory::config::tests::show_feedback_defaults_off_and_keeps_an_explicit_opt_in`, `serde_defaults_match_documented_values` (assertion flipped to the new default); `memory_remediation::memory_feedback_is_off_by_default_and_opt_in_marks_plain_text_replies` (default: reply exactly `Noted.` after a recall and a stored trigger; opt-in: `Noted.\n\n---\n📝 1 memories injected | 1 memories stored`). · Verification: `cargo test -p ai-gateway --lib memory` 411 passed / 3 ignored; `--test suite memory_` 69 passed. · Blockers: —

### F22.2 · Medium · UI treats absent as true
- Assessment: Confirmed (`mem.show_feedback !== false`).
- Files/symbols: `index.html` `populateMemory`.
- Reported: — · Decision: §3.8 · Depends on: F22.1 · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: `=== true`.
- Acceptance: Browser check.
- Changes: `populateMemory` uses `mem.show_feedback === true`; the `mem-show-feedback` checkbox is no longer `checked` in the markup; its hint (which said "Include memory metadata in response headers") now states default off, the Chat Completions text placement and the exclusions, linked with `aria-describedby`. · Tests: chrome-devtools against a local debug build (127.0.0.1:18099, temp config + `AI_GATEWAY_DATA_DIR`, process stopped and temp dir removed afterwards): default config → checkbox unchecked, `GET /admin/config` `show_feedback: false`, hint shown; checking it + Save Memory Config → `PATCH /admin/config/memory {changes:{show_feedback:true}}` 200, saved YAML `show_feedback: true`, reload shows it checked; only console error is the known 400 from `POST /admin/providers/models` (dummy provider). · Verification: `cargo test -p ai-gateway --test suite xss_lint::` 6 passed. · Blockers: —

### F22.3 · Medium · Wiki says headers
- Assessment: Confirmed.
- Files/symbols: wiki.
- Reported: — · Decision: §3.8 · Depends on: — · Assigned: FEAT-010 (D08) · Status: Fixed and verified
- Remediation: Document response-text placement.
- Acceptance: Wiki.
- Changes: The fields-table claim "Include memory metadata in response headers" is gone. Wiki "Memory Feedback": default `false`, response text only ("never an HTTP header"), appended to the first choice; buffered streams send it as its own chunk before the `finish_reason` chunk; exact line format from `format_feedback_suffix`; exclusions; migration (`show_feedback: true`). · Tests: wiki opt-in block validated by `memory_docs_examples::every_wiki_memory_yaml_example_parses_and_validates`; behavior covered by FEAT-009 tests (`memory_feedback_is_off_by_default_and_opt_in_marks_plain_text_replies`, `opted_in_streaming_feedback_precedes_the_finish_chunk`). · Verification: wiki checked against `mod.rs` `format_feedback_suffix`, `handlers.rs` `finalize_memory_response`/`insert_feedback_before_finish` (FEAT-010). · Blockers: —

### F22.4 · Medium · Buffered streaming: feedback after the finish chunk
- Assessment: Likely by code reading (`streaming_chunks_after_early_event` chunks then feedback chunk, then `[DONE]`); verify in FEAT-009.
- Files/symbols: `gateway/handlers.rs` `chat_completions_stream` arms using `memory_feedback_chunk`.
- Reported: Streaming sequences valid. · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Emit the feedback delta before the chunk carrying `finish_reason`.
- Acceptance: SSE order test.
- Changes: Confirmed: the feedback chunk followed the finish chunk. New `insert_feedback_before_finish` puts the feedback delta before the first chunk carrying a `finish_reason` (taking its `id`, `created` and `model`) at all five buffered chat-stream replay sites (early-event replay, both pre-content-failover buffered fallbacks, relay-enabled fallback, relay-disabled buffered SSE); the tool-call check is kept. · Tests: `gateway::handlers::tests::memory_footer_emitted_on_plain_text_turn` (order, shared envelope, append fallback without a finish chunk); `memory_remediation::opted_in_streaming_feedback_precedes_the_finish_chunk` (end to end: feedback chunk before the finish chunk, finish chunk last before `[DONE]`, same id). · Verification: `cargo test -p ai-gateway --lib gateway::handlers` 120 passed; `--test suite memory_` 69 passed. · Blockers: —

### F22.5 · Medium · Pass-through relay emits feedback without a tool-call check (new)
- Assessment: Confirmed (`relay_passthrough_producer` appends feedback after upstream finish unconditionally).
- Files/symbols: `gateway/handlers.rs` `relay_passthrough_producer`.
- Reported: (Wave 1). · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: No feedback on pass-through relays (cannot be placed before the upstream finish); documented limitation.
- Acceptance: Relay test with tool calls: no feedback chunk.
- Changes: `relay_passthrough_stream` / `relay_passthrough_producer` lost the `memory_suffix` parameter and the post-finish feedback emission (a comment states why); the 10 relay unit tests drop the argument. With no parameter, no relay (text or tool-call turn) can emit feedback. · Tests: `memory_remediation::pass_through_relay_emits_no_feedback_chunk` (feedback opted in, recall injected upstream, upstream chunks relayed verbatim, no feedback payload, `[DONE]` last); existing `gateway::handlers::tests::relay_*` tests. · Verification: `cargo test -p ai-gateway --lib gateway::handlers` 120 passed; `--test suite memory_` 69 passed. · Blockers: — (limitation for the wiki, FEAT-010 D08).

### F22.6 · Low · Streaming feedback injection-only at thread start
- Assessment: Confirmed; intentional.
- Files/symbols: `gateway/handlers.rs` (stream `memory_suffix`).
- Reported: — · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 (keep) + FEAT-010 (docs) · Status: Fixed and verified
- Remediation: Keep; document.
- Acceptance: Existing tests.
- Changes: Kept: buffered chat streams compute the suffix from the injection count at thread start only (extraction runs after the replay). · Tests: `memory_remediation::opted_in_streaming_feedback_precedes_the_finish_chunk` (single-turn stream gets the injection-only line). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed (FEAT-009). FEAT-010: wiki states that streaming responses report injection only and that injection-only feedback appears at thread start (at most one user message, `is_thread_start` in handlers.rs). · Blockers: —

### F22.7 · Medium · Structured/tool exclusions complete
- Assessment: `requests_structured_output` (json_object/json_schema) and tool-call turn checks exist on chat paths.
- Files/symbols: `gateway/handlers.rs` `requests_structured_output`, `is_tool_call_turn`, `append_feedback_to_response`.
- Reported: — · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 · Status: Fixed and verified
- Remediation: Keep; add tests with feedback enabled.
- Acceptance: Tests.
- Changes: Exclusions kept unchanged (`requests_structured_output`, the `tool_calls` check in `append_feedback_to_response`, `is_tool_call_turn` at every stream site). · Tests: `memory_remediation::opted_in_feedback_leaves_structured_output_and_tool_call_turns_unchanged` (feedback opted in: `json_object` reply byte-identical; plain-text control gets feedback; tool-call turn carries no feedback non-stream and in a buffered stream that ends with `finish_reason: tool_calls`). · Verification: `cargo test -p ai-gateway --test suite memory_` 69 passed. · Blockers: —

### F22.8 · Low · Count semantics
- Assessment: Non-stream counts injection + explicit stores; automatic extraction not counted.
- Files/symbols: `format_feedback_suffix`.
- Reported: Accurate counts. · Decision: §3.8 · Depends on: — · Assigned: FEAT-009 + FEAT-010 · Status: Fixed and verified
- Remediation: Document; unit test.
- Acceptance: Test.
- Changes: Semantics unchanged: non-stream = injected + explicitly stored (+ sensitive rejections); automatic extraction is never counted; buffered streams = injection only at thread start. · Tests: `memory::tests::feedback_suffix_formats_activity_and_sensitive_rejections` (existing unit test); `memory_remediation::memory_feedback_is_off_by_default_and_opt_in_marks_plain_text_replies` (exact end-to-end counts `1 memories injected | 1 memories stored`). · Verification: `cargo test -p ai-gateway --lib memory` 411 passed / 3 ignored; `--test suite memory_` 69 passed (FEAT-009). FEAT-010: wiki "Counts" bullet: injected = memories in the block; stored/rejected = explicit-trigger memories of this request; automatic extraction never counted; streams report injection only. · Blockers: —

---

## F23 · Low · Qdrant URL normalization corrupts ports

### F23 · Low · Parent
- Reported: Substring `:6333` replacement.
- Assessment: Confirmed. Children F23.1–F23.3.
- Files/symbols: `memory/vector.rs` `normalize_qdrant_url`; `memory/config.rs` `validate_http_url`.
- Decision: §3.10 · Depends on: — · Assigned: FEAT-007 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F23 criteria.
- Changes: FEAT-007 (see children); FEAT-010 wiki "Endpoint, TLS and port". · Tests: see children. · Verification: F23.1–F23.3 Fixed and verified. · Blockers: —

### F23.1 · Low · `:63330` → `:63340`
- Assessment: Confirmed.
- Files/symbols: `normalize_qdrant_url`.
- Reported: — · Decision: §3.10 · Depends on: — · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Parse with `reqwest::Url`; rewrite only when the port equals exactly 6333.
- Acceptance: 63330, 16333, 6333 tests.
- Changes: `memory/vector.rs` `normalize_qdrant_url(&str) -> Result<String, MemoryError>` parses with `reqwest::Url` and rewrites only `parsed.port() == Some(6333)` (via `set_port`, keeping the operator's trailing-slash form); any other URL is returned as given (trimmed). · Tests: `memory::vector::tests::qdrant_url_rewrites_only_the_exact_rest_port` (`:6333` → `:6334`; `:63330`, `:16333`, `:9999`, `:6334` unchanged). · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

### F23.2 · Low · Silent 6333→6334
- Assessment: The client is gRPC (6334); conversion is compatibility.
- Files/symbols: `normalize_qdrant_url`.
- Reported: — · Decision: §3.10 · Depends on: F23.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Keep exact-port conversion with an info log; document.
- Acceptance: Test + docs.
- Changes: The exact-port rewrite logs at info ("memory Qdrant URL uses the REST port 6333; connecting to the gRPC port 6334"). Documented in the `normalize_qdrant_url` and `memory/vector.rs` module docs, the `MemoryQdrantConfig` doc comment and an admin form hint under the Qdrant URL. · Tests: `memory::vector::tests::qdrant_url_rewrites_only_the_exact_rest_port`, `client_setup_logs_never_contain_the_key` (runs the rewrite under a log capture). · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored (FEAT-007). FEAT-010: wiki "Endpoint, TLS and port": gRPC endpoint, exact `6333` → `6334` with an info log, every other port and port-less URLs unchanged, `https://` = TLS, Qdrant Cloud `https://<cluster-host>:6334`, URL errors never echo the URL; wiki Qdrant YAML example validated by `memory_docs_examples`. · Blockers: —

### F23.3 · Low · URL variants and errors
- Assessment: No-port, https, IPv6, hosted, malformed untested.
- Files/symbols: `normalize_qdrant_url`, `validate_http_url`.
- Reported: — · Decision: §3.10 · Depends on: F23.1 · Assigned: FEAT-007 · Status: Fixed and verified
- Remediation: Return `Result`; malformed → actionable error.
- Acceptance: Table test.
- Changes: `normalize_qdrant_url` returns `MemoryError::Config` naming `memory.qdrant.qdrant_url`, the reason (not a valid URL with the parser's reason, wrong scheme, no host, credentials in the URL) and the expected form `http(s)://host[:port]` with examples; the URL itself is not echoed. Client construction fails with that error instead of connecting to a corrupted endpoint. `memory/config.rs` `validate_http_url` additionally rejects strings `reqwest::Url` cannot parse (for example port 99999), so config saves catch them first. · Tests: `memory::vector::tests::qdrant_url_rewrites_only_the_exact_rest_port` (no port, https, Qdrant Cloud host, `http://[::1]:6333` → `http://[::1]:6334`, `[::1]:6334`, surrounding spaces), `malformed_qdrant_urls_give_actionable_errors` (empty, no scheme, `grpc://`, no host, port 99999, credentials; the password is not echoed), `memory::config::tests::qdrant_urls_the_client_cannot_parse_are_rejected`. · Verification: `cargo test -p ai-gateway --lib memory` 382 passed / 0 failed / 3 ignored. · Blockers: —

---

## F24 · Low · Inconsistent timestamp JSON

### F24 · Low · Parent
- Reported: `updated_at` epoch integer vs RFC 3339 siblings.
- Assessment: Confirmed. Children F24.1–F24.2.
- Files/symbols: `memory/mod.rs` `MemoryEntry.updated_at`; `memory/store.rs` `memory_entry_from_row`, inserts.
- Decision: — · Depends on: — · Assigned: FEAT-001 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F24 criteria.
- Changes: see F24.1, F24.2. · Tests: see children. · Verification: see children. · Blockers: —

### F24.1 · Low · Field type
- Assessment: Confirmed (`Option<i64>`).
- Files/symbols: `MemoryEntry`.
- Reported: — · Decision: — · Depends on: — · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: `Option<DateTime<Utc>>` serialized RFC 3339; SQLite stays epoch seconds.
- Acceptance: Serialization tests incl. null.
- Changes: `MemoryEntry.updated_at: Option<DateTime<Utc>>` (`skip_serializing_if = "Option::is_none"`); `memory_entry_from_row` reads column 9 with `optional_timestamp_from_db`; inserts bind `updated_at.map(|t| t.timestamp())`, `update_entry` binds `Utc::now().timestamp()`. Test asserts switched from integer to RFC 3339: `memory::store::tests::update_entry_round_trips_and_reindexes_fts`, `memory::admin::tests::edit_updates_entry_and_reports_errors` (`updated_at` parses as RFC 3339), `memory_enhancement_integration::admin_edit_updates_content_type_and_reindexes` (RFC 3339 string). · Tests: `memory::tests::updated_at_serializes_as_rfc3339_and_accepts_integer_input` (`Some` → `"2023-11-14T22:21:40Z"`, same format as `created_at`; `None` omitted). · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored; `cargo test -p ai-gateway --test suite memory_enhancement_integration::` 21 passed; chrome-devtools create response omits `updated_at`. · Blockers: —

### F24.2 · Low · Compatibility
- Assessment: Admin UI `memFmtTs` already accepts both forms; no documented contract for the integer.
- Files/symbols: `index.html` `memFmtTs`; `MemoryEntry` Deserialize.
- Reported: — · Decision: — · Depends on: F24.1 · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Deserializer accepts integer or string; document the change.
- Acceptance: Round-trip tests.
- Changes: `memory/mod.rs` `deserialize_optional_timestamp` accepts `null`, an RFC 3339 string (any offset, normalized to UTC) or integer epoch seconds; out-of-range integers and other types are errors. Documented on the `MemoryEntry.updated_at` doc comment (the wiki does not mention `updated_at`; admin API wording is D05, FEAT-010). `memFmtTs` in the admin UI already handles both forms. · Tests: `memory::tests::updated_at_serializes_as_rfc3339_and_accepts_integer_input` (string, `+02:00` offset, integer, `null`, absent, invalid string/bool/`i64::MAX`), `memory::tests::memory_entry_serde_round_trip_preserves_fields`. · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored. · Blockers: —

---

## F25 · Low · Storage size ignores WAL

### F25 · Low · Parent
- Reported: Only the main file is measured.
- Assessment: Confirmed. Children F25.1–F25.2.
- Files/symbols: `memory/store.rs` `stats`.
- Decision: — · Depends on: — · Assigned: FEAT-001 coder · Status: Fixed and verified
- Remediation: all children.
- Acceptance: TASK §7 F25 criteria.
- Changes: FEAT-001: F25.1 fixed, F25.2 doc comment done; FEAT-010: F25.2 wiki text. · Tests: see children. · Verification: see children. · Blockers: —

### F25.1 · Low · Sidecars excluded
- Assessment: Confirmed.
- Files/symbols: `store.rs` `stats`.
- Reported: — · Decision: — · Depends on: — · Assigned: FEAT-001 · Status: Fixed and verified
- Remediation: Sum main + `-wal` + `-shm`; missing sidecars count 0; metadata errors on sidecars ignored.
- Acceptance: WAL-mode test shows size grows with uncheckpointed writes.
- Changes: `store.rs` `stats()` = main-file length (errors still propagate) + `sidecar_size_bytes(path, "-wal")` + `sidecar_size_bytes(path, "-shm")` (suffix appended to the path's `OsString`; NotFound → 0; any other metadata error → 0 plus a `debug!` carrying only the suffix and error kind). · Tests: `memory::store::tests::storage_size_includes_wal_and_shm_sidecars` (temp dir, 20 uncheckpointed writes: `-wal` > 0 and reported = main + wal + shm; after `journal_mode=DELETE` reported = files present; absent sidecars → 0; `:memory:` → `None`), `stats_and_projects_include_decay_and_file_size`. · Verification: `cargo test -p ai-gateway --lib memory` 288 passed / 0 failed / 2 ignored. · Blockers: —

### F25.2 · Low · Metric scope documented
- Assessment: Undocumented.
- Files/symbols: `store.rs` `MemoryStats`; wiki.
- Reported: — · Decision: — · Depends on: F25.1 · Assigned: FEAT-001 (doc comment) + FEAT-010 · Status: Fixed and verified
- Remediation: Doc comment and wiki: bytes, files included, no checkpoint.
- Acceptance: Docs.
- Changes: (FEAT-001) doc comment on `MemoryStats.storage_size_bytes`: bytes on disk of the SQLite main file plus `-wal`/`-shm` when present, no checkpoint forced, `None` for `:memory:`. (FEAT-010) wiki "Statistics": the same scope, that the value can drop after a WAL checkpoint, and that Qdrant storage is not included. · Tests: — (doc); behavior covered by FEAT-001 store tests. · Verification: wiki text checked against `store.rs` `MemoryStats` and `stats()`. · Blockers: —

---

## Documentation items

All D items: Assigned FEAT-010 coder; Depends on the listed implementation FEATs (docs describe verified behavior only). Severity follows the linked finding.

### D01 · High · Supported memory types
- Reported: Wiki lists Correction. · Assessment: Confirmed (wiki "Memory Types" table). · Files/symbols: `wiki/Persistent-Memory.md`, README. · Decision: — · Depends on: F8 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Four types; correction via PATCH edit / supersede. · Acceptance: Matches `MemoryType`.
- Changes: Wiki "Memory Types" and "Correcting a memory" (see F8.1); README feature bullet and admin table name the four types. · Tests: `memory::admin::tests::supported_memory_types_are_accepted_and_correction_is_rejected`. · Verification: `cargo test -p ai-gateway --lib memory::admin` 29 passed. · Blockers: —

### D02 · Critical · Sensitive-content protection
- Reported: Promises unimplemented PII protection. · Assessment: Confirmed. · Files/symbols: wiki "Sensitive Content Protection". · Decision: §3.1–3.3 · Depends on: FEAT-003 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Categories, custom patterns, provider selection, failure policy, `allow_sensitive_storage`, limits, synthetic examples. · Acceptance: Matches FEAT-003 behavior.
- Changes: Wiki "Sensitive-Content Protection": every write path inspected; best-effort caveat (no claim of complete detection); the seven built-in categories with what each detects; synthetic rejected examples; custom patterns (validation by index, hot apply); PII provider selection (explicit presidio/regex/custom_http, single presidio automatic, several = ambiguous/none, none = built-ins only), call order and timeout, `fail_closed`/`fail_open` with the metric and the admin 500; `allow_sensitive_storage` (disables all checks, confirm dialog, stats block); limitations (formats not covered, `git@host:org/repo` false positive, images never stored); README bullet says "best-effort". · Tests: the wiki custom-pattern and `pii_provider` + presidio examples are validated (`memory_docs_examples`, the latter as a full `Config`). · Verification: checked against `sensitive.rs` `BUILTIN_DETECTORS`/`scan_with_options`, `config.rs` `select_pii_provider`, `gateway/mod.rs` `resolve_memory_pii_provider`; `cargo test -p ai-gateway --test suite memory_docs_examples::` 2 passed. · Blockers: —

### D03 · Critical · Namespaces, isolation, project detection
- Reported: Wrong examples. · Assessment: Confirmed. · Files/symbols: wiki "Namespaces". · Decision: §3.6 · Depends on: FEAT-004, FEAT-007 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Formats, trusted identity, `anonymous_access`, `X-Obey-Memory-Project`, detection rules, migration. · Acceptance: Examples match code.
- Changes: Wiki "Namespaces and Isolation": format table with 16-hex hash explanation; trusted identity (virtual key only, sanitization, keys reducing to empty/`default` get no memory); `anonymous_access` disabled/shared with the skip metric; scope precedence (header → detected project → detected agent → user); `X-Obey-Memory-Project` rules; project detection rules (roles, URLs, ignored OS/dependency paths, marker roots, two-path support, ties, Windows first, 256-path bound); agent detection (>200 chars, `default_prompts`, first 500 chars); worked example with the pinned hash; `user::default` migration (F4.8); README bullet. · Tests: wiki `anonymous_access: shared` block validated (`memory_docs_examples`). · Verification: checked against `namespace.rs`, `context_detector.rs` constants and FEAT-004 tests. · Blockers: —

### D04 · Medium · Injection envelope
- Reported: `[Recalled context …]` vs `[Recalled memories]`. · Assessment: Confirmed (`injector.rs` `RECALLED_MEMORIES_HEADER/FOOTER`, `- [type] content`). · Files/symbols: wiki "Injection Strategies". · Decision: — · Depends on: — · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Document the real envelope and both strategies. · Acceptance: Verified against `format_memories` output in a test fixture.
- Changes: Wiki "Injection": the `[Recalled memories]` / `- [type] content` / `[End memories]` envelope (highest rank first), `system_prompt_prefix` (blank-line separator; new system message when none or array content) and `synthetic_message` (before the first user message), the budget rule, access-metadata updates, guardrail inspection order and native/Codex placement; the old `[Recalled context from previous conversations]` and `[Memory context]` examples are gone. README guardrail note corrected per path. Envelope unchanged. · Tests: new `memory::injector::tests::documented_envelope_matches_a_two_memory_fixture` asserts the exact wiki text for a two-memory fixture (rank order) and both placements. · Verification: `cargo test -p ai-gateway --lib memory::injector` 16 passed. · Blockers: —

### D05 · Medium · Admin API
- Reported: Five endpoints documented. · Assessment: Confirmed; router has 13 routes plus new ones. · Files/symbols: `memory/admin.rs` `routes`; wiki; README table. · Decision: — · Depends on: FEAT-002, FEAT-008 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Every route, method, schema, status codes, auth placeholders in curl. · Acceptance: Each example checked against the router.
- Changes: Wiki "Admin API": authentication (admin panel auth, no per-namespace authorization), error shape and shared statuses, a table of all 15 `/admin/memory` routes plus `PATCH /admin/config/memory`, entry schema, and per-route request/response schemas, pagination (limit 1-200, offset ≤ 1,000,000), sort fields, filters, status codes, edit/supersede semantics, export, consolidation job and status fields, reconcile and recreate, memory-settings merge patch with revision; every curl uses `-u "$ADMIN_USER:$ADMIN_PASS"`. README admin endpoint table lists every route. · Tests: route set and responses are covered by the existing `memory::admin::tests` (29 passed). · Verification: each route, method and status checked against `memory/admin.rs` `routes` and handlers and `admin/mod.rs` `admin_routes`/`patch_memory_config`/`revision_conflict_response`. · Blockers: —

### D06 · Medium · Memory modes and trigger phrases
- Reported: Undocumented. · Assessment: `X-Obey-Memory-Mode` values `off`, `read-only` (case-insensitive; others → configured); triggers `my preference is`, `remember this`, `always use`, `never use`, `save this`, `i prefer` (`extractor.rs` `TRIGGER_RE`). · Files/symbols: wiki. · Decision: §3.5 · Depends on: FEAT-005 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Document modes, precedence, historical-message semantics, exact triggers and their type classification. · Acceptance: Matches code.
- Changes: Wiki "Memory Modes and Trigger Phrases": mode table (absent, `off`, `read-only`), parsing rules, the header only restricts configuration, coverage of all four APIs; current-turn-only extraction and stale-generation skip; the six phrases with their types from `TRIGGER_RE`/`classify_trigger` (`i prefer`, `my preference is`, `always use`, `never use` → preference; `remember this` → fact; `save this` → context), what text is stored, that other phrasings do not trigger, timing (buffered vs streaming); the compression heuristic. · Tests: behavior covered by FEAT-005 tests (`explicit_triggers_are_case_insensitive_and_classified`, `read_only_trigger_turn_is_not_stored_by_the_next_writable_turn`). · Verification: checked against `extractor.rs` `TRIGGER_RE`, `explicit_candidates`, `classify_trigger`, `handlers.rs` `memory_mode`. · Blockers: —

### D07 · Medium · Qdrant configuration
- Reported: Incomplete. · Assessment: Confirmed. · Files/symbols: wiki "Vector Search". · Decision: §3.10 · Depends on: FEAT-006–FEAT-008 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: All fields, auth, TLS, URL/port rules, filtering, retries, recovery, reconciliation, lexical limits and precedence. · Acceptance: Matches config structs.
- Changes: Wiki "Vector Search (Qdrant)": field table for every `MemoryQdrantConfig` field with defaults and ranges (`similarity_threshold`, `retrieval_timeout_seconds`, `retrieval_query_max_chars`, `vector_dimension`, weights, collection, embedding provider/model); endpoint/TLS/port rule; API key (`api_key_env` env-var rule incl. unset → no key, literal encryption on save, redaction, Clear Key, http warning); namespace payload index and filtering; background indexing, retry/connect backoff, failure states, `vector_status`; reconciliation and recreate (embedding-model change guidance). Lexical limits and precedence in "Retrieval and Ranking". · Tests: wiki Qdrant block validated as `MemoryConfig` (`memory_docs_examples`). · Verification: checked against `config.rs` `MemoryQdrantConfig` (+ `Default`, `validate_into`, `resolve_api_key`), `vector.rs` `normalize_qdrant_url`, `vector_worker.rs` constants. Integration pass 2: the live `#[ignore]` test ran against Qdrant 1.16.1 and passed (F7.4/F16.6). Review R4: the reconciliation bullet claimed missing points are queued; it now describes the pass as implemented (never-indexed entries queued, deleted/superseded orphans deleted, wrong or missing `namespace` payloads re-indexed, no existence check of indexed entries). Review R3: added that reconciliation deletes only in namespaces this database has held and that one memory database owns a collection. · Blockers: —

### D08 · Medium · Feedback
- Reported: Header claim. · Assessment: Confirmed. · Files/symbols: wiki fields table. · Decision: §3.8 · Depends on: FEAT-009 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Default false, placement, exclusions, streaming, counts, migration. · Acceptance: Matches code.
- Changes: Wiki "Memory Feedback" (see F22.3, F22.6, F22.8): default `false`, opt-in globally or by override, exact line, placement, when shown, counts, exclusions (structured output, tool calls, pass-through relays, Responses/Anthropic/Gemini), "never an HTTP header", migration snippet. Fields table entry corrected. · Tests: wiki opt-in block validated (`memory_docs_examples`); behavior covered by FEAT-009 tests. · Verification: checked against `format_feedback_suffix`, `finalize_memory_response`, `MemoryConfig::default`. · Blockers: —

### D09 · Medium · Invalid YAML example
- Reported: Three keys not under `memory:`. · Assessment: Confirmed (`auto_extract_min_turns`, `auto_extract_timeout_seconds`, `decay_schedule_hours` at column 0). · Files/symbols: wiki "Configuration". · Decision: — · Depends on: all config FEATs · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Fix; add a test that extracts the wiki's memory YAML blocks, parses them into `Config`, and validates. · Acceptance: Test passes.
- Changes: Every wiki YAML example rewritten with all keys under `memory:` and current field names (8 blocks: full config, overrides, anonymous shared, extraction routing, custom patterns, PII provider, Qdrant, feedback). New `crates/ai-gateway/tests/memory_docs_examples.rs` (declared in `tests/suite.rs`): reads the wiki with `include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../wiki/Persistent-Memory.md"))`, extracts every ```yaml block containing `memory:`, asserts the root holds only `memory`/`providers`/`model_groups`/`guardrails`/`virtual_keys`, deserializes `memory` into `MemoryConfig` (`deny_unknown_fields`) and runs `validate()`; blocks with other sections are parsed as a full `Config` (a `server` stanza, and a fixture provider/model group when absent, are added) and run `Config::validate()`; requires ≥ 6 blocks and ≥ 5 memory sections; a second test proves a column-0 `auto_extract_min_turns` is caught. · Tests: `memory_docs_examples::every_wiki_memory_yaml_example_parses_and_validates`, `memory_docs_examples::block_scanner_rejects_mis_indented_memory_keys`. · Verification: `cargo test -p ai-gateway --test suite memory_docs_examples::` 2 passed; `every_test_file_is_compiled` passed. · Blockers: —

### D10 · Low · `auto_extract_min_turns` semantics
- Reported: Counts messages. · Assessment: Confirmed (`spawn_after_delivery` counts caller user+assistant messages incl. the current response). · Files/symbols: `extractor.rs` `spawn_after_delivery`. · Decision: §3.5 · Depends on: FEAT-005 (keeps semantics) · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Document counting with examples and interaction with new-message-only extraction (threshold over whole conversation; candidates only new messages). · Acceptance: Matches code.
- Changes: Semantics kept (no new field). Wiki "`auto_extract_min_turns`": counts messages (caller user + assistant messages plus one for the response, `conversation_turns(messages) + 1`), whole conversation vs current-turn extraction, example table (2 / 4 / 6), first exchange never extracted with the default and `auto_extract_min_turns: 2` to include it, system/tool messages excluded, explicit triggers unaffected; fields-table row says "messages". · Tests: behavior covered by FEAT-005 `min_turns_count_the_conversation_and_provider_candidates_use_namespaces`. · Verification: checked against `extractor.rs` `conversation_turns`, `try_enqueue` and `mod.rs` `schedule_automatic_extraction`. · Blockers: —

### D11 · Low · `/projects` semantics
- Reported: Returns every namespace. · Assessment: Confirmed (`projects` and `namespaces` both call `list_namespaces`); admin UI `memLoadProjects` consumes it as a namespace list. · Files/symbols: `memory/admin.rs` `projects`. · Decision: — · Depends on: — · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Keep behavior (consumer relies on it); document as alias of `/namespaces`. · Acceptance: Docs.
- Changes: Behavior unchanged. Wiki "Namespaces and projects" and the routes table document `/projects` as an alias of `/namespaces` (same array, all context kinds, kept for the admin panel; filter on `context_kind`); README row says "Alias of `/admin/memory/namespaces` (same response; not limited to projects)". · Tests: existing `memory::admin::tests::stats_and_projects_reflect_stored_entries`. · Verification: checked against `admin.rs` `namespaces`/`projects` (both `list_namespaces`) and `store.rs` `list_namespaces`. · Blockers: —

### D12 · Medium · Retrieval, aging, lifecycle, operations
- Reported: Remaining behavior undocumented. · Assessment: Confirmed. · Files/symbols: wiki, README. · Decision: §3.5–3.11 · Depends on: FEAT-001–FEAT-009 · Assigned: FEAT-010 · Status: Fixed and verified
- Remediation: Every D12 bullet in TASK §8. · Acceptance: Each claim traceable to code/tests.
- Changes: Wiki sections, one per D12 bullet: lexical limits and lexical/vector ranking with the formulas and floors, importance/recency, long-term retrieval and the relative-bm25 limitation ("Retrieval and Ranking"); inactivity decay, capacity and eviction ("Aging, Decay and Capacity"); "Duplicates"; deleted-memory behavior and supersession ("Deletion, Editing and Supersession"); extraction routing, queue limits and overload ("Automatic Extraction", "Consolidation"); Responses coverage and the exact-cache limitation ("API Coverage"); background indexing (Qdrant section); storage size ("Statistics"); RFC 3339 timestamps and the `updated_at` change ("Entry object"); atomic reload and restart-required fields ("Hot Reload"); dashboard events and metrics ("Dashboard"); "Degraded Operation"; schema v5 migration ("Storage"). · Tests: YAML examples validated by `memory_docs_examples`. · Verification: claims checked against `scoring.rs`, `store.rs` (`evict_over_capacity`, `update_access_metadata`, `MemoryStats`, `list_namespaces`), `injector.rs`, `extractor.rs`, `vector_worker.rs`, `consolidation.rs`, `dashboard/mod.rs` `MemoryEventType`/`hashed_namespace`, `metrics.rs` names, `gateway/mod.rs` reload, `handlers.rs` exact-cache order; `cargo test -p ai-gateway --lib memory` 413 passed / 3 ignored, `--test suite memory_` 71 passed. Integration pass 2: review R7: the exact-cache limitation said "from the same caller"; without a guardrail engine `guardrail_policy_scope` is `None` and the cache key has no caller identity, so the text now says the cache is shared across callers unless a guardrail engine scopes it per virtual key, and a hit skips memory for the current caller. Review R5/R6 additions: "Consolidation" documents stale decisions and `stale_decisions`; "Storage" documents downgrade and re-upgrade. Checked against `handlers.rs` `guardrail_policy_scope`, `consolidation.rs`, `store.rs` `initialize_schema`; `--test suite memory_` 72 passed (includes `memory_docs_examples`). · Blockers: —
