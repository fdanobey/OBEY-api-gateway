# Guardrail Remediation Status

Coordinating-agent-owned ledger for the comprehensive guardrail remediation.
Every finding 1–31 (with subfindings) and documentation item D01–D10 is tracked
here. Statuses: Pending / In progress / Implemented; verification incomplete /
Fixed and verified / Already correct; verified with evidence / Disproven or not
applicable / Blocked.

Legend for "Assigned": Coordinator = coordinating agent; A1/A2/A3 = worker
agent slots (max 3 concurrent active agents globally; 1 concurrent test run).

## Findings

### Critical

| ID | Sev | Status | Assessment | Remediation | Acceptance | Deps | Assigned | Changes | Tests | Result | Blockers |
|----|-----|--------|------------|-------------|------------|------|----------|---------|-------|--------|----------|
| 1 | Critical | Fixed and verified | Confirmed: no `responses_create*` path calls the guardrail engine. | Integrate pre/post-call lifecycle into all Responses paths (buffered, codex buffered/stream, stream). | Pre-call block prevents dispatch; redacted body reaches upstream; post-call applies before client output; stream/non-stream parity; docs accurate. | none | A2 | | | | |
| 2 | Critical | Fixed and verified | Confirmed: Anthropic/Bedrock/Gemini passthrough relays stashed verbatim wire; redaction/notice/reinjection ineffective on the relayed body. | Transform stashed verbatim request/response payloads, or synthesize from the guarded chat form; preserve native structures. | All actions affect transmitted payload; blocking terminal; metrics reflect effective action. | none | A1 | | | | |
| 3 | Critical | Fixed and verified | Confirmed: exact+semantic cache lookups precede pre-call; cache key omits virtual-key/policy identity; README silent. | Policy-aware cache eligibility + pre-call-before-cache-hit + post-call on hits + policy-scoped keys + PII-free key material audit. | Unguarded prime cannot bypass guarded request; both caches; stream+non-stream; policy changes invalidate; no cross-request PII. | none | A1 | | | | |
| 4 | Critical | Fixed and verified | Confirmed: bindings resolve on `request.model` string only; direct member names bypass group bindings. | Resolve bindings against the effective model group (members/aliases) deterministically; document ambiguity handling. | Group policy not bypassable by model identifier; deterministic ambiguity handling. | none | A2 | | | | |
| 5 | Critical | Fixed and verified | Confirmed: post-call tool_call stages execute after a post-call Block and can convert it to Replaced. | Make Block terminal across phases; skip later phases; tests for conflicting actions. | Blocked content never reaches client; replacement cannot reverse block; later errors cannot change it. | none | A2 | | | | |

### High

| ID | Sev | Status | Assessment | Remediation | Acceptance | Deps | Assigned | Changes | Tests | Result | Blockers |
|----|-----|--------|------------|-------------|------------|------|----------|---------|-------|--------|----------|
| 6 | High | Fixed and verified | Reported: reinjection skips tool_calls arguments. | Extend reinjection to tool-call argument structures (nested JSON, escapes, repeated placeholders). | Placeholders restored in args; valid JSON; request-local isolation; overflow protections intact. | none | A3 | | | | |
| 7 | High | Fixed and verified | Confirmed: `SseBuffer::push_bytes` decodes each chunk lossily. | Incremental UTF-8 decoding (carry partial sequences). | Japanese/emoji split at arbitrary boundaries intact; no U+FFFD on valid input; defined handling of malformed bytes. | none | A3 | | | | |
| 8 | High | Implemented; verification incomplete | Coordinator fixed provider-side offset conversion (char→byte with validation). | Convert char offsets→byte offsets with validation; safe handling of malformed spans. | Unicode before entity does not shift span; full entity transformed; no panics; deterministic invalid-span policy. | none | A3 | | | | |
| 9 | High | Implemented; verification incomplete | Confirmed: Lakera request/response shape incompatible with `/v2/guard`. | Verify current Lakera contract; fix request serialization (`messages`), response parsing (`flagged`/results), preset, tests. | Positive detections produce findings; negatives correct; malformed/provider errors follow policy; mock tests cover contract. | none | A3 | | | | |
| 10a | High | Pending | Reported: >100k chars/field never scanned. | Complete bounded inspection (chunked scanning with overlap) or explicit enforced size policy; preserve fail_close. | Oversized inputs cannot evade; boundary detections preserved; resource-bounded. | none | A3 | | | | |
| 10b | High | Implemented; verification incomplete | Reported: regex 10ms budget skip silently passes even under fail_close. | Surface budget exhaustion as incomplete inspection (Skip → fail_open only; fail_close → error). | `fail_close` remains effective on budget exhaustion; tests for timeout behavior. | none | A3 | | | | |
| 11 | High | Fixed and verified | Reported: post-call does not scan reasoning; relay may expose pre-approval. | Scan textual reasoning fields/events in post-call; buffer when required; preserve opaque/signed payloads. | Textual reasoning inspected; streaming does not expose pre-approval; block not circumventable. | none | A2 | | | | |
| 12 | High | Implemented; verification incomplete | Confirmed: `timeout_seconds: u64`, zero allowed; Presidio clamps 1–30s separately. | Validate 1..=30 (aligned) at config boundary; unify engine/provider semantics; document bounds. | Zero/invalid rejected with clear errors; consistent startup+reload; valid configs supported. | none | A1 | | | | |
| 13 | High | Fixed and verified | Reported: monitor mode records no detection evidence. | Separate detection telemetry from enforcement; record findings for allow-action stages (content-safe). | Detected-and-allowed distinguishable; metrics/logs/entity labels; no raw content. | none | A2 | | | | |

### Medium

| ID | Sev | Status | Assessment | Remediation | Acceptance | Deps | Assigned | Changes | Tests | Result | Blockers |
|----|-----|--------|------------|-------------|------------|------|----------|---------|-------|--------|----------|
| 14a | Medium | Fixed and verified | Confirmed: engine constructors install default detector; factory ignores `refusal_phrase_list`. | Per-pipeline refusal detection from resolved pipeline config. | Custom phrases affect pipeline; concurrent pipelines isolated. | none | A2 | | | | |
| 14b | Medium | Fixed and verified | Reported: `i'?m (sorry|unable)` false-positives on apologies. | Tighten default phrases; keep genuine refusals. | Apologies not failover; genuine refusals detected. | none | A2 | | | | |
| 14c | Medium | Fixed and verified | Reported: any text-only answer with tools present triggers tool-omission. | Restrict tool-omission to required/forced tool use or completed tool interactions. | Optional tools do not flag legitimate finals; genuine omissions still detected. | none | A2 | | | | |
| 14d | Medium | Fixed and verified | Verify scope: refusal failover wiring exists on chat (stream+non-stream). | Verify documented endpoint scope; implement or document inapplicability. | Consistent behavior across applicable endpoints. | none | A2 | | | | |
| 15 | Medium | Fixed and verified | Confirmed: `record_refusal_failover` has no call sites. | Wire into both failover loops with consistent counting semantics. | Metric+log emitted once per event; no content in logs. | none | A2 | | | | |
| 16 | Medium | Fixed and verified | Reported: tool_result stage executes after pre-call block; provider error can replace 403 with 503. | Terminal pre-call block stops all subsequent phases; preserve original outcome. | No later stage runs; no provider call; 403 preserved. | none | A2 | | | | |
| 17 | Medium | Pending | Reported: vk bindings need enforcement optional/required; docs use `vk_team_a` not UUID. | Validate prerequisites/identifiers; actionable feedback; correct docs. | Valid bindings apply; ineffective bindings flagged; UUID documented. | none | A1 | | | | |
| 18a | Medium | Pending | Reported: `/v1/completions` prompt not scanned. | Route legacy completions through pre-call scanning of all prompt shapes. | Prompt content enforced; provider-bound request demonstrates it. | none | A1 | | | | |
| 18b | Medium | Pending | Reported: Assistants runs bypass guardrails. | Integrate lifecycle into run execution paths (sync/async/stream/tool). | Assistants execution enforced. | none | A1 | | | | |
| 18c | Medium | Pending | Reported: recalled memory injected after pre-call. | Scan assembled provider-bound content including injected memory. | Memory cannot bypass inspection. | none | A1 | | | | |
| 19 | Medium | Fixed and verified | Reported: `scan_json_content` array branch only extracts `{"type":"text"}` parts. | Inspect nested objects/arrays/scalars consistently. | Nested JSON inspected; text blocks preserved; attribution accurate. | none | A3 | | | | |
| 20 | Medium | Fixed and verified | Reported: tool-phase mask deletes spans → invalid JSON args. | Structure-aware JSON masking/redaction; docs alignment. | Tool args remain valid JSON; types preserved; explicit malformed policy; docs match. | none | A3 | | | | |
| 21 | Medium | Implemented; verification incomplete | Confirmed: no range validation; `with_capacity` silently clamps; no admin control. | Validate 1..=10,000; add admin control; consistent validation everywhere. | Boundaries accepted; out-of-range actionable errors; no silent clamp. | none | A1 | | | | |
| 22 | Medium | Implemented; verification incomplete | Reported: missing Qdrant collection → Unreachable error; docs claim default empty match. | Implement intended missing-collection behavior (ensure exists or explicit not-found handling); distinguish error classes; document setup. | Empty/missing behave as documented; allow/deny intact; unrelated failures follow policy. | none | A3 | | | | |
| 23 | Medium | Fixed and verified | Reported: `bindings.failover_on_refusal` shares one HashMap across categories. | Namespace/separate binding categories; validation/migration guidance. | No cross-category collisions; deterministic; legacy guidance. | none | A2 | | | | |
| 24 | Medium | Pending | Reported: binding targets not validated (misspelled vk/model/route silently no-op). | Validate binding targets at config boundary with actionable feedback; observability for unresolved. | Invalid targets produce feedback; valid resolve; dynamic changes validated. | none | A2 | | | | |
| 25 | Medium | Implemented; verification incomplete | Reported: failed hot-reload keeps stale engine with only a log line. | Preserve last-known-good; expose reload failure + active policy state via admin. | Invalid reload keeps valid engine; clear operator feedback; states distinguishable. | none | A1 | | | | |
| 26 | Medium | Fixed and verified | Reported: per-field sequential provider calls; full history rescanned every turn. | Batching/bounded concurrency/dedup of identical slot texts; preserve policy+isolation. | Deterministic call-count reduction; decisions preserved; policy changes invalidate; bounded concurrency. | none | A3 | | | | |

### Low / nits

| ID | Sev | Status | Assessment | Remediation | Acceptance | Deps | Assigned | Changes | Tests | Result | Blockers |
|----|-----|--------|------------|-------------|------------|------|----------|---------|-------|--------|----------|
| 27 | Low | Implemented; verification incomplete | Confirmed: density score is length-based only. | Implement flagged-chars-per-KiB density scoring. | Score reflects flagged count/length; boundaries safe; thresholds meaningful. | none | A3 | | | | |
| 28 | Low | Implemented; verification incomplete | Confirmed: duplicate `('ï½Œ','l')` in CONFUSABLES. | Remove duplicate; audit table; preserve encoding. | Duplicate removed; detection unchanged; valid source encoding. | none | A3 | | | | |
| 29 | Low | Fixed and verified | Reported: stream/non-stream refusal-failover loops near-duplicated. | Extract shared failover decision/instrumentation core. | Shared logic centralized; behavior consistent; both paths tested. | none | A2 | | | | |
| 30 | Low | Pending | Verification: route selectors use `log_path` vs `/v1/messages` exact-match bindings. | Audit emitted selectors vs documented identifiers; fix or document with evidence. | Documented identifiers match resolution; evidence retained. | none | A2 | | | | |
| 31 | Low | Fixed and verified | Reported: reinjection iterates all choices; scanning filters assistant. | Align reinjection role eligibility with scanning. | Ineligible content unmodified; assistant reinjection intact. | none | A3 | | | | |

## Documentation items

| ID | Status | Assessment | Remediation | Deps | Assigned | Result |
|----|--------|------------|-------------|------|----------|--------|
| D01 | Implemented; verification incomplete | Confirmed: README YAML example broken (bad indentation, parse error). | Fix example; add executable doc-example validation. | none | A1 | |
| D02 | Implemented; verification incomplete | Confirmed: stego thresholds at provider top level (ignored; must nest under `unicode_stego:`). | Fix docs; consider config feedback for misplaced keys. | none | A1 | |
| D03 | Pending | Confirmed: README says mask=asterisks + `[REDACTED]`; tool-phase strips + `[REDACTED:<CATEGORY>]`. | Align implementation/docs; coordinate with F20. | F20 | A3 | |
| D04 | Pending | Verify: `replace_with_policy_message` fixed text, not configurable. | Verify promises; implement config if promised else document fixed contract. | none | A1 | |
| D05 | Pending | Reported: request-log guardrail summary only a tracing line. | Implement promised request-log integration (content-safe) or correct docs. | none | A2 | |
| D06 | Implemented; verification incomplete | Reported: custom_http contract undocumented. | Document full contract against implementation. | none | A3 | |
| D07 | Implemented; verification incomplete | Reported: semantic/Qdrant setup undocumented. | Document prerequisites, collections, dimensions, records, examples, empty/missing behavior. | F22 | A3 | |
| D08 | Implemented; verification incomplete | Confirmed: no admin control for `max_reinjection_entries`. | Add admin setting + docs. | F21 | A1 | |
| D09 | Implemented; verification incomplete | Reported: endpoint/caching coverage claims inaccurate. | Correct all coverage claims to verified behavior. | F1,F2,F3,F18 | A1 | |
| D10 | Implemented; verification incomplete | Reported: binding prerequisites/identifiers undocumented/misleading. | Document prerequisites, UUID targets, group/member/alias resolution, route identifiers, precedence, namespaces. | F4,F17,F23,F24,F30 | A2 | |

## Agent / test coordination state

- Max concurrent active agents: 3 (coordinator counts when actively working).
- Global test lock: FREE. One test run at a time; coordinator schedules.
- File ownership registry: maintained inline below while agents are active.

| File/Dir | Owner | Task | Status |
|----------|-------|------|--------|
| (none yet) | | | |

## Integration decisions

- (to be recorded as shared interfaces are established)
