# Persistent Memory

Persistent Memory stores short facts, preferences, context and decisions from conversations and injects the relevant ones into later requests. Models can recall earlier sessions without the client managing memory itself.

Memory is off by default. It is scoped per virtual key: requests without a virtual key get no memory unless you opt in to a shared anonymous namespace.

---

## How It Works

```
 request ──▶ resolve namespace ──▶ retrieve (SQLite FTS5, optional Qdrant)
                                          │
                                          ▼
           provider ◀── pre-call guardrails ◀── inject [Recalled memories]
              │
              ▼
 response ──▶ explicit triggers (this turn) ──▶ sensitive scan ──▶ store
         └──▶ automatic extraction job (bounded queue, routed LLM call)

 background: decay of inactive entries, capacity eviction, consolidation,
             vector indexing / retries / reconciliation
```

1. **Namespace:** the request's virtual key selects the caller's user namespace; a project or agent namespace below it is chosen from a header or detected from the conversation.
2. **Retrieval:** memories matching the newest user text are ranked and the best ones that fit the token budget are selected.
3. **Injection:** the selected memories are added to the request as one `[Recalled memories]` block. Guardrail pre-call stages inspect the request with the block in it.
4. **Extraction:** after the response, the current turn is checked for trigger phrases, and an automatic extraction job may be queued.
5. **Storage:** every candidate passes content validation, the sensitive-content scan and a duplicate check before it is written.
6. **Maintenance:** a scheduler lowers the score of inactive memories, evicts the lowest-ranked entries of full namespaces, and optionally consolidates near-duplicates.

---

## Admin Panel

![Persistent Memory Admin](images/admin-memory.png)

The Persistent Memory tab has controls for every setting in the `memory:` section:

- **General settings:** enable, database path, injection strategy, token budget, retrieval query length, decay schedule, namespace capacity, feedback, default system prompts, requests without a virtual key.
- **Sensitive-Content Protection:** custom patterns, PII provider selection, provider failure policy, "Allow Sensitive Storage" (asks for confirmation), and a live status panel.
- **Automatic Extraction:** provider/model or model group, minimum turns, timeout, queue capacity, concurrency.
- **Background Consolidation:** enable, provider/model or model group, concurrent batches.
- **Vector Search (Qdrant):** URL, API key (write-only, with a Clear Key action), collection, embedding provider/model, weights, threshold, timeouts, vector dimension.
- **Memory Store, Live Stats:** entry count, namespaces, average relevance, storage size, last decay cycle, sensitive-protection status, vector tier status, reconcile and recreate actions.
- **Memory Browser** and **Create Memory Entry:** list, search, edit, supersede and delete entries; clear a namespace; create an entry of one of the four types.
- **Detected Contexts:** namespaces with stored entries (from `/admin/memory/projects`).

"Save Memory Config" sends only the fields you changed (`PATCH /admin/config/memory`). Fields that the form does not show are kept.

---

## Configuration

Every key below belongs under `memory:`. Values shown are the defaults unless the comment says otherwise.

```yaml
memory:
  enabled: true                        # default false
  database_path: ./memory.db
  anonymous_access: disabled           # or shared
  injection_strategy: system_prompt_prefix   # or synthetic_message
  max_injection_tokens: 500
  retrieval_query_max_chars: 4096
  show_feedback: false
  default_prompts: []
  allow_sensitive_storage: false
  custom_sensitive_patterns: []
  pii_provider_failure_policy: fail_closed   # or fail_open
  auto_extract_enabled: true           # default false
  auto_extract_provider: openai        # a providers entry; ignored when a model group is set
  auto_extract_model: gpt-4.1-mini
  auto_extract_model_group: ""
  auto_extract_min_turns: 4
  auto_extract_timeout_seconds: 30
  auto_extract_queue_capacity: 64
  auto_extract_max_concurrent: 1
  decay_schedule_hours: 24
  max_memories_per_namespace: 1000
  consolidation_enabled: false
  consolidation_provider: ""
  consolidation_model: ""
  consolidation_model_group: ""
  consolidation_max_concurrent_batches: 2
```

Unknown keys are rejected (`deny_unknown_fields`), so a misspelled or mis-indented key fails validation instead of silently falling back to a default. The YAML examples on this page are parsed and validated by the `memory_docs_examples` test.

### Fields

| Field | Default | Range / values | Description |
|-------|---------|----------------|-------------|
| `enabled` | `false` | | Enables persistent memory. Provider and model-group overrides can turn it off for their traffic but cannot turn it on while this is `false`. |
| `database_path` | `./memory.db` | 1-4096 chars | SQLite file. Changing it while memory is running needs a restart (see [Hot Reload](#hot-reload)). |
| `anonymous_access` | `disabled` | `disabled`, `shared` | Memory for requests without a virtual key. See [Namespaces](#namespaces-and-isolation). |
| `injection_strategy` | `system_prompt_prefix` | `system_prompt_prefix`, `synthetic_message` | Where the recalled block goes. See [Injection](#injection). |
| `max_injection_tokens` | `500` | 0-10000 | Token budget for the recalled block. `0` disables injection. |
| `retrieval_query_max_chars` | `4096` | 1-65536 | Characters of user text used as the retrieval query, with or without Qdrant. |
| `show_feedback` | `false` | | Appends a memory activity line to Chat Completions text replies. See [Feedback](#memory-feedback). |
| `default_prompts` | `[]` | | System prompts that do not identify a separate agent (for example your client's stock prompt). |
| `allow_sensitive_storage` | `false` | | `true` disables every sensitive-content check for memory writes. |
| `custom_sensitive_patterns` | `[]` | valid regexes | Extra patterns that block a memory write. |
| `pii_provider` | unset | guardrail provider name | Guardrail provider that inspects memory writes. See [Sensitive-Content Protection](#sensitive-content-protection). |
| `pii_provider_failure_policy` | `fail_closed` | `fail_closed`, `fail_open` | What a write does when the PII provider fails or times out. |
| `auto_extract_enabled` | `false` | | Queues an LLM extraction job after eligible responses. |
| `auto_extract_provider` / `auto_extract_model` | `""` | | Pinned extraction target. Required when extraction is enabled and no model group is set. |
| `auto_extract_model_group` | `""` | a `model_groups` name | When set, extraction is routed through this group and the provider/model pair is ignored. |
| `auto_extract_min_turns` | `4` | 1-100 | Minimum conversation messages before automatic extraction runs. See [Automatic Extraction](#automatic-extraction). |
| `auto_extract_timeout_seconds` | `30` | 1-600 | Ceiling for one extraction call. A timed-out job is discarded; the client response is unaffected. |
| `auto_extract_queue_capacity` | `64` | 1-1024 | Jobs that may wait for a worker. |
| `auto_extract_max_concurrent` | `1` | 1-8 | Extraction calls running at once. |
| `decay_schedule_hours` | `24` | 1-8760 | Decay period. |
| `max_memories_per_namespace` | `1000` | 1-100000 | Capacity of each namespace. |
| `consolidation_enabled` | `false` | | Runs a consolidation pass after each decay cycle. |
| `consolidation_provider` / `consolidation_model` | `""` | | Pinned consolidation target; each empty field falls back to the `auto_extract_*` value. |
| `consolidation_model_group` | `""` | a `model_groups` name | Routes consolidation through this group; the pair is ignored. |
| `consolidation_max_concurrent_batches` | `2` | 1-8 | Consolidation batches processed at once. |
| `qdrant` | unset | | Optional vector retrieval. See [Vector Search](#vector-search-qdrant). |

### Per-Provider and Per-Model-Group Overrides

Providers and model groups can override four fields: `enabled`, `injection_strategy`, `max_injection_tokens` and `show_feedback`.

```yaml
providers:
  - name: openai
    type: openai
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
    memory:
      max_injection_tokens: 750

model_groups:
  - name: coding-group
    memory:
      injection_strategy: synthetic_message
      max_injection_tokens: 1000
      show_feedback: false
    models:
      - provider: openai
        model: gpt-4.1
```

Precedence is model group, then provider, then the global `memory:` section, field by field. An explicit `false` or `0` at a higher level wins.

---

## Memory Types

The store accepts exactly four types. Any other value, including `correction`, is rejected with 400 and a message that lists the accepted values.

| Type | Use for | Stored in | Decay multiplier |
|------|---------|-----------|------------------|
| `preference` | How the user wants things done ("prefers functional style") | user namespace | 0.99 |
| `fact` | Objective information ("the service runs PostgreSQL 16") | project/agent namespace if any, else user | 0.95 |
| `context` | Working context such as paths, code snippets, environment | project/agent namespace if any, else user | 0.85 |
| `decision` | Decisions made ("we chose Tailwind over styled-components") | project/agent namespace if any, else user | 0.98 |

"Stored in" applies to extracted memories. Admin-created entries go to the namespace you name.

### Correcting a memory

There is no correction type. To fix a memory that is wrong or outdated:

- **Edit it in place:** `PATCH /admin/memory/entries/{id}` with the new `content` and `memory_type`. The entry keeps its id and gets an `updated_at` timestamp.
- **Replace it:** create the correct entry, then `POST /admin/memory/entries/{id}/supersede` with `{"superseded_by": "<new id>"}`. The old entry stays for audit but is never recalled again.
- **Delete it:** `DELETE /admin/memory/entries/{id}`.

A deleted or edited memory is not recreated by later turns of the same conversation; see [Deletion, Editing and Supersession](#deletion-editing-and-supersession).

---

## Namespaces and Isolation

A namespace is a `::`-separated string of `[A-Za-z0-9_-]` segments, at most 256 characters.

| Scope | Format | Example |
|-------|--------|---------|
| User | `user::{virtual_key_id}` | `user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34` |
| Project | `user::{virtual_key_id}::project::{16 hex}` | `user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34::project::8c491a291c881605` |
| Agent | `user::{virtual_key_id}::agent::{16 hex}` | `user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34::agent::<16 hex>` |
| Shared anonymous | `user::default` (and `user::default::project::…`) | only with `anonymous_access: shared` |

The 16 hex characters are the start of a SHA-256 hash, so project paths, project ids and system prompts never appear in a namespace. Each request reads its user namespace plus at most one project or agent namespace. Memories in the context namespace rank 1.5 times higher than user-namespace memories with the same score.

### Trusted identity

- The only trusted identity is the authenticated [virtual key](Virtual-Keys). Its id is reduced to `[A-Za-z0-9_-]` (at most 128 characters) and becomes the user segment. Keys never read or write each other's namespaces, in SQLite or in Qdrant.
- A key whose id would reduce to an empty string or to `default` gets no memory, so it can never land in the shared anonymous namespace.
- Requests without a virtual key:
  - `anonymous_access: disabled` (default): no retrieval, injection or extraction. The skip is counted in `obey_memory_requests_skipped_total{reason="no_trusted_identity"}`.
  - `anonymous_access: shared`: every such caller reads and writes the one `user::default` namespace. Use this only when all anonymous callers may see each other's memories, for example a single-user local install.

```yaml
memory:
  enabled: true
  anonymous_access: shared   # every request without a virtual key shares user::default
```

### Project and agent scope

The context namespace is chosen in this order:

1. **`X-Obey-Memory-Project` header.** 1-128 characters of `[A-Za-z0-9._-]`, trimmed. The scope is `user::{key}::project::{hash of "project-id:" + id}`. The header only picks a project below the caller's own user namespace; it can never select another caller's namespace. An invalid value is ignored (logged at DEBUG without its content) and detection applies.
2. **Detected project.** File paths in user and system messages (assistant and tool output is ignored). URLs are removed first. Operating-system and dependency paths are ignored: Unix roots such as `/usr`, `/etc`, `/opt`, `/tmp`, `/var`; any `node_modules`, `.cargo`, `.rustup`, `site-packages`, `dist-packages` or `vendor`; Windows `X:\Windows`, `Program Files`, `ProgramData` and any `AppData`. A path's project root is the part before the first marker directory (`src`, `crates`, `packages`, `apps`, `lib`, `tests`, `test`, `docs`, `scripts`, `cmd`, `internal`, `pkg`), otherwise its directory. A root needs support from at least two paths; ties pick the lexicographically smallest root. Windows paths are matched case-insensitively and are checked before Unix paths. At most 256 paths of each style are considered.
3. **Detected agent.** All system messages joined, with whitespace normalized. When the text is longer than 200 characters and is not one of `default_prompts`, its first 500 characters are hashed into an agent namespace.
4. Otherwise only the user namespace is used.

Example: a request from key `6f1c2a9e-…` that mentions `/srv/gateway/src/main.rs` and `/srv/gateway/Cargo.toml` resolves the root `/srv/gateway/` and the namespace `user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34::project::8c491a291c881605`. One stray path such as `/usr/lib/libc.so` or a URL does not change it.

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $OBEY_VIRTUAL_KEY" \
  -H "X-Obey-Memory-Project: billing-service" \
  -H "Content-Type: application/json" \
  -d '{"model": "coding-group", "messages": [{"role": "user", "content": "Remember this: invoices are generated nightly."}]}'
```

### Migrating existing `user::default` memories

Before this change, requests without a virtual key shared `user::default` automatically. With the new default (`anonymous_access: disabled`) those entries stay in the database but are no longer recalled. Nothing is reassigned automatically, because the gateway cannot know which caller wrote them. Choose one:

- Keep sharing: set `anonymous_access: shared`.
- Move them to a key: export them, recreate the ones you want under `user::<virtual-key-id>`, then clear `user::default`.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" http://localhost:8080/admin/memory/export > memory-export.json
curl -u "$ADMIN_USER:$ADMIN_PASS" -X POST http://localhost:8080/admin/memory/entries \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34", "memory_type": "fact", "content": "The billing service uses PostgreSQL 16"}'
curl -u "$ADMIN_USER:$ADMIN_PASS" -X DELETE http://localhost:8080/admin/memory/namespaces/user%3A%3Adefault
```

Clearing `user::default` removes only that exact namespace, not `user::default::project::…` scopes; clear those separately.

---

## Memory Modes and Trigger Phrases

### `X-Obey-Memory-Mode`

| Value | Retrieval and injection | Explicit triggers | Automatic extraction |
|-------|------------------------|-------------------|----------------------|
| absent or unrecognized | as configured | as configured | as configured |
| `off` | no | no | no |
| `read-only` | yes | no | no |

- Values are case-insensitive and trimmed. Only the first header value is read. An unrecognized value is logged at DEBUG and treated as absent.
- The header can only restrict memory. It cannot turn memory on when the configuration (global `enabled` plus provider and model-group overrides) has it off.
- `read-only` also blocks the token-compression heuristic (see below).
- The header applies to Chat Completions, Responses, Anthropic Messages and Gemini requests.

### Which messages are extracted

Extraction only looks at the **current turn**: the user messages after the last assistant message in the request. Earlier messages are never extracted again. This means:

- A message sent under `read-only` or `off` stays unextracted when later turns of the same conversation are writable.
- A memory you deleted, edited or superseded is not recreated when the client resends the conversation history.
- A client that sends several user messages without any assistant message has all of them treated as the current turn.

Writes are also checked against the namespace's state at request time: if an admin deletes, edits, clears or supersedes entries in the namespace while a request is in flight, that request's extraction writes are skipped as stale.

### Explicit trigger phrases

Only these phrases trigger explicit storage. Matching is case-insensitive and on word boundaries:

| Phrase | Stored as |
|--------|-----------|
| `i prefer` | `preference` |
| `my preference is` | `preference` |
| `always use` | `preference` |
| `never use` | `preference` |
| `remember this` | `fact` |
| `save this` | `context` |

If the message starts with a trigger, the whole message is stored. Otherwise each trigger stores the text from the trigger to the end of its sentence (`.`, `!`, `?` or a line break). Other phrasings, such as "please note" or "keep in mind", do not trigger storage; automatic extraction may still pick them up. Explicit triggers do not depend on `auto_extract_enabled` or `auto_extract_min_turns`.

On buffered Chat Completions, Responses, Anthropic and Gemini requests, explicit extraction finishes before the response is returned. On streaming requests it runs after the stream completes (Responses and Codex streams: after `response.completed`).

### Token-compression heuristic

When [token compression](Token-Compression) removes more than half of a current-turn user message, up to 10 items from that message are kept as memories: code blocks and paths (`context`), sentences with "we decided", "the approach is", "going with", "let's use" or "the plan is" (`decision`), and sentences with a preference phrase (`preference`). It follows the same identity, mode, sensitive-content and duplicate rules.

---

## Injection

The recalled block always has this shape: a header line, one `- [type] content` line per memory (highest ranked first), and a footer line.

```
[Recalled memories]
- [preference] User prefers TypeScript over JavaScript.
- [fact] The deployment target is Kubernetes 1.30.
[End memories]
```

### `system_prompt_prefix` (default)

The block is prepended to the first system message, separated by a blank line:

```
[Recalled memories]
- [preference] User prefers TypeScript over JavaScript.
- [fact] The deployment target is Kubernetes 1.30.
[End memories]

You are a helpful coding assistant.
```

If the request has no system message, a new system message holding only the block is inserted first. If the first system message has array content, a separate system message with the block is inserted before it.

### `synthetic_message`

A separate system message containing only the block is inserted before the first user message:

```json
{"role": "system", "content": "[Recalled memories]\n- [preference] User prefers TypeScript over JavaScript.\n- [fact] The deployment target is Kubernetes 1.30.\n[End memories]"}
```

### Budget

The block must fit `max_injection_tokens` and the model's remaining context: context window minus the request's tokens minus an output reserve (the smaller of the request's output limit and 25% of the window; 25% when the request sets none). Memories are added in rank order; one that does not fit is skipped and smaller ones after it may still fit. Each injected memory gets `access_count + 1`, `last_accessed_at = now` and `relevance_score + 0.1` (at most 1.0).

### Guardrails and native passthrough

The block is part of what guardrail pre-call stages inspect. On Chat Completions, Anthropic and Gemini the request is scanned again after injection; on Responses the memory is injected before the single pre-call pass. For Codex Responses the block is placed in the envelope `instructions`. Native Anthropic and Gemini passthrough bodies carry the block (after any redaction) ahead of the client's system text.

---

## Retrieval and Ranking

### Lexical retrieval (always on)

- **Query:** the newest user message, then older user messages newest to oldest, until `retrieval_query_max_chars` characters are used. System, developer, assistant and tool messages never count. A message that does not fit keeps its leading characters.
- **Terms:** split on whitespace, punctuation trimmed, case-insensitive duplicates removed, 180 English stopwords and one-character tokens dropped, at most 32 terms and 2048 bytes of FTS5 expression.
- **Eligibility:** at least one matched term and a bm25 of at least 0.2 relative to the best candidate. Age and score never make a strong match ineligible. Up to 50 candidates are considered.
- **Rank:** `relative_bm25 × (0.5 + 0.5 × term_coverage) × max(relevance_score, 0.05) × (0.5 + 0.5 / (1 + 0.1 × days_since_access)) × scope_boost`, where `scope_boost` is 1.5 for the context namespace. Importance and recency have floors, so a year-old strong match can still be injected.
- Superseded entries are never retrieved.

Known limitation: relative bm25 gives the best candidate 1.0, so a lone candidate that shares one non-stopword term with a long query is eligible (term coverage ranks it lower).

### Vector retrieval (with Qdrant)

The embedding query is the same lexical query text, cut to its first `qdrant.retrieval_query_max_chars` characters (`0` = no extra cut). The smaller of the two limits therefore governs vector retrieval. Qdrant returns at most 50 points with similarity at least `similarity_threshold`, filtered server-side to the request's user and context namespaces. Every match is re-checked against SQLite: deleted, superseded or other-namespace entries are dropped.

Hybrid score: `(fts_share × lexical_score + vector_share × similarity) × importance × recency × scope_boost`, with the weights normalized to sum to 1. Candidates below 0.1 are dropped and the best 50 kept. When the vector call fails or exceeds `retrieval_timeout_seconds`, the lexical results are used.

---

## Aging, Decay and Capacity

- **Decay:** every `decay_schedule_hours`, entries not accessed during the whole last period have their `relevance_score` multiplied by the type's multiplier (see [Memory Types](#memory-types)). Recently used entries are not decayed. Decay runs at most once per period even across restarts: the schedule is anchored to the last completed cycle (or a stored anchor before the first one), and an overdue cycle runs once at startup.
- **Effect:** decay changes ranking order and eviction order only. There is no age-based deletion.
- **Capacity:** when a namespace exceeds `max_memories_per_namespace`, the lowest-ranked rows are deleted: lowest `relevance_score`, then oldest `last_accessed_at`, then oldest `created_at`, then id. Superseded rows count toward capacity. Eviction runs in the same transaction as each insert and on every decay cycle, and evicted entries are removed from Qdrant.
- New entries start at `relevance_score` 1.0.

---

## Duplicates

A new extracted or merged memory is skipped when the namespace already holds an entry with the same trimmed content (SHA-256 hash, indexed), superseded entries included. The check runs inside the insert transaction, after the sensitive scan. Admin-created entries are not deduplicated.

---

## Deletion, Editing and Supersession

- **Delete** removes the row, its full-text index entry and its Qdrant point (queued and retried while Qdrant is unavailable).
- **Edit** validates and scans the new content, sets `updated_at`, and re-indexes the point.
- **Supersede** marks an entry with `superseded_by`; it is excluded from retrieval and its point is deleted. Listings show it with `include_superseded=true`; export always includes it.
- **Clear namespace** deletes every row of that exact namespace and its points.

Each of these bumps the namespace generation, so extraction from requests that started earlier is skipped. Combined with current-turn-only extraction, this keeps removed memories from coming back.

---

## Automatic Extraction

When `auto_extract_enabled` is true and the turn is writable, a job is queued after the response is delivered. The job sends the extraction model:

- the previous assistant message, as context only (last 2000 characters, prefixed `[Context only — do not extract]`),
- the current turn's user messages,
- the response.

Earlier history is not sent. The model returns typed candidates, each of which must be 5-4096 characters and at least 3 words, then passes the sensitive scan, the duplicate check and the generation check.

### `auto_extract_min_turns`

The threshold counts **messages**, not exchanges: the caller's user and assistant messages in the request plus one for the response. The job runs only when that count is at least `auto_extract_min_turns`. The count covers the whole conversation, while only the current turn is extracted.

| Request messages | Count | Runs with default `4`? | Extracted |
|------------------|-------|------------------------|-----------|
| user | 1 + 1 = 2 | no | nothing |
| user, assistant, user | 3 + 1 = 4 | yes | the last user message and the response |
| user, assistant, user, assistant, user | 5 + 1 = 6 | yes | the last user message and the response |

With the default, the first exchange of a conversation is never extracted automatically. Set `auto_extract_min_turns: 2` to include it. System and tool messages do not count. Explicit trigger phrases are not affected by this setting.

### Routing

- `auto_extract_model_group` set: the job is routed through that model group like a normal request (failover, rate limits, smart routing).
- Otherwise it goes to `auto_extract_provider` / `auto_extract_model`.

Extraction calls are internal requests: they appear in the request log with origin `memory_extraction` (request bodies are never logged), do not trigger memory themselves, and never change the client's response. Consolidation uses the same mechanism.

```yaml
memory:
  enabled: true
  auto_extract_enabled: true
  auto_extract_model_group: extraction
  auto_extract_min_turns: 2
  auto_extract_queue_capacity: 32
  auto_extract_max_concurrent: 2
providers:
  - name: openai
    type: openai
    base_url: https://api.openai.com/v1
    api_key_env: OPENAI_API_KEY
model_groups:
  - name: extraction
    models:
      - provider: openai
        model: gpt-4.1-mini
```

### Queue and overload

- The queue holds `auto_extract_queue_capacity` jobs and runs `auto_extract_max_concurrent` workers. Enqueueing never waits.
- A caller (user namespace) may have at most 4 queued jobs. An identical job that is already queued or running is dropped.
- When the queue is full the job is dropped, logged without content and counted. There is no retry.
- Each call is bounded by `auto_extract_timeout_seconds`.
- Metrics: `obey_memory_extraction_jobs_total{outcome="queued|duplicate|namespace_limit|queue_full|completed|provider_failed|timed_out|stale"}` and the gauge `obey_memory_extraction_queue_depth`.

---

## Consolidation

Consolidation groups similar active entries within a namespace (token-set similarity at least 0.6, up to 1000 entries per namespace per pass, up to 40 entries per provider call) and asks the consolidation model to merge, supersede or keep them. A merge creates a new entry and supersedes its sources. A failed or invalid batch is skipped before any write; merged content goes through the same validation and sensitive scan. A merge or supersede decision whose entries were edited, deleted or superseded while the model was answering is not written and is counted in `stale_decisions`, so a pass never undoes an admin change.

- With `consolidation_enabled: true`, a pass runs after each decay cycle.
- `POST /admin/memory/consolidate` starts a pass on demand, even when `consolidation_enabled` is false. Only one pass runs at a time.
- Routing: `consolidation_model_group`, else `consolidation_provider`/`consolidation_model`, each falling back to the `auto_extract_*` value.

---

## Sensitive-Content Protection

Every memory write is inspected: explicit triggers, automatic extraction, the compression heuristic, admin create and edit, and consolidation merges. A write that matches anything is rejected; the request itself continues. The scanner never logs or returns the matched text.

Detection is best-effort. Neither the built-in patterns nor an external provider can find every sensitive value; do not rely on memory filtering as your only control for regulated data.

### Built-in categories

| Category | Detects |
|----------|---------|
| `api_key` | OpenAI (`sk-…`, `sk-proj-…`, `sk-svcacct-…`, `sk-admin-…`), Anthropic (`sk-ant-…`), AWS access key ids (`AKIA…`, `ASIA…`), Google API keys (`AIza…`) |
| `access_token` | GitHub (`ghp_…`, `gho_…`, `ghu_…`, `ghs_…`, `ghr_…`, `github_pat_…`), Slack (`xox?-…`), `Bearer` tokens |
| `url_credential` | `scheme://user:password@host` |
| `email` | email addresses |
| `phone` | E.164 numbers (`+` and 10-15 digits) and formatted North American numbers |
| `national_id` | US SSNs (`123-45-6789`, `123 45 6789`, or 9 digits after "SSN"/"social security"), with invalid ranges excluded |
| `payment_card` | 13-19 digit card numbers that pass the Luhn check |

Synthetic examples that are rejected: `jane.doe@example.com`, `+1 415 555 0134`, `4111 1111 1111 1111`, `sk-proj-` followed by 20 or more letters.

### Custom patterns

`custom_sensitive_patterns` adds regular expressions (Rust `regex` syntax). Each must compile; an invalid one fails validation as `memory.custom_sensitive_patterns[<index>]` without echoing the pattern. Changes apply on save or reload without a restart.

```yaml
memory:
  enabled: true
  custom_sensitive_patterns:
    - "EMP-[0-9]{6}"
    - "(?i)project\\s+bluebird"
```

### PII provider

A [guardrail provider](Guardrail-Pipelines) can inspect memory writes in addition to the built-ins:

- `memory.pii_provider` set: it must name a `guardrails.providers` entry of type `presidio`, `regex` or `custom_http`. Any other name or type fails validation.
- Unset, and exactly one `presidio` provider exists: that provider is used automatically.
- Unset, and several `presidio` providers exist: none is used (a warning is logged and the status shows `ambiguous`); set `pii_provider`.
- No eligible provider: built-in and custom detection only.

The provider is called only when the built-ins and custom patterns found nothing, once per write, bounded by the provider's `timeout_seconds`. On error or timeout:

- `fail_closed` (default): the write is skipped. The request is unaffected.
- `fail_open`: the write proceeds when built-in and custom detection found nothing.

Both cases are counted in `obey_memory_pii_inspection_failures_total{policy="fail_closed|fail_open"}`. On admin create and edit, a provider failure under `fail_closed` answers 500 with a message naming the provider type and failure kind.

```yaml
memory:
  enabled: true
  pii_provider: memory-pii
  pii_provider_failure_policy: fail_closed
guardrails:
  providers:
    - name: memory-pii
      type: presidio
      failure_policy: fail_close
      timeout_seconds: 2
      endpoint: "http://presidio:3000/analyze"
      language: en
      entities: [EMAIL_ADDRESS, PERSON, US_SSN, CREDIT_CARD]
      confidence_threshold: 0.6
```

### `allow_sensitive_storage`

`true` turns off every check above for memory writes. The admin panel asks for confirmation before enabling it. `GET /admin/memory/stats` reports the active protection in `sensitive_protection`: built-in categories, custom pattern count (never the patterns), the selected provider and how it was selected, failure policy and `allow_sensitive_storage`.

### Limitations

- Values in formats the patterns do not cover (non-US national ids, names, street addresses) are found only by a PII provider that detects them.
- SSH-style git remotes such as `git@github.com:org/repo.git` match the email detector and are rejected.
- Image and binary content is never stored as memory.

---

## Vector Search (Qdrant)

Optional Qdrant integration adds semantic retrieval next to the lexical search. SQLite stays the source of truth; Qdrant only finds candidates.

```yaml
memory:
  enabled: true
  qdrant:
    qdrant_url: https://qdrant.example.com:6334
    api_key_env: QDRANT_API_KEY
    qdrant_collection: obey_memories
    embedding_provider: openai
    embedding_model: text-embedding-3-small
    similarity_threshold: 0.7
    fts_weight: 0.4
    vector_weight: 0.6
    retrieval_timeout_seconds: 5
    retrieval_query_max_chars: 4096
```

| Field | Default | Range | Description |
|-------|---------|-------|-------------|
| `qdrant_url` | required | `http://` or `https://` | Qdrant **gRPC** endpoint. |
| `api_key` / `api_key_env` / `api_key_encrypted` | unset | | API key. See below. |
| `qdrant_collection` | `obey_memories` | 1-255 chars | Collection name. |
| `embedding_provider` / `embedding_model` | required | | A `providers` entry and its embedding model. |
| `similarity_threshold` | `0.7` | 0.0-1.0 | Minimum similarity for a vector match. |
| `fts_weight` / `vector_weight` | `0.4` / `0.6` | non-negative, sum > 0 | Hybrid weights, normalized to sum to 1. |
| `retrieval_timeout_seconds` | `5` | 1-120 | Ceiling for embedding plus search on the request path; lexical results are used on timeout. |
| `retrieval_query_max_chars` | `4096` | `0` = no extra cut | Leading characters of the lexical query used as the embedding query. |
| `vector_dimension` | unset | 1-65536 | Overrides the embedding dimension used to create or check the collection. Unset: known models use a lookup table, others are probed on first store. |

### Endpoint, TLS and port

- The URL is the gRPC endpoint. A URL with exactly port `6333` (Qdrant's REST port) is rewritten to `6334` and an info line is logged. Every other port, and a URL without a port, is used unchanged.
- `https://` uses TLS; `http://` does not. Qdrant Cloud: `https://<cluster-host>:6334`.
- Invalid URLs fail validation as `memory.qdrant.qdrant_url` without echoing the URL.

### API key

- `api_key_env: QDRANT_API_KEY` (recommended): an UPPER_SNAKE value is read as an environment variable. If the variable is unset, no key is sent; the name is never sent as a key.
- A literal key in `api_key` or `api_key_env` is encrypted into `api_key_encrypted` on the next admin save; the admin panel's API key field saves this way. Until then it is read as a literal.
- Keys are never returned by the admin API; `GET /admin/config` shows `api_key_configured: true` instead. "Clear Key" in the admin panel removes the stored key.
- A warning is logged when a key is sent over `http://` to a non-loopback host.

### Namespace filtering

Every point carries a `namespace` payload with a keyword index, created at startup on new and existing collections. Every search is filtered to the request's namespaces; there is no unfiltered search. Points without a `namespace` payload never match; reconciliation re-indexes the ones whose entry is still active.

### Background indexing, retries and recovery

- Startup never waits for Qdrant. A supervisor connects in the background; until it is ready, retrieval is lexical only.
- Connection retries back off from 5 s, doubling to at most 10 min (with ±10% jitter), 60 s per attempt. Authentication failures, embedding dimension mismatches and invalid configuration stop the supervisor (state `failed`): fix the configuration and save to retry.
- Index, edit and delete work goes through one queue (256 jobs, 4 concurrent calls). An edit re-upserts the point under the same id.
- Failed index jobs retry from 30 s, doubling to at most 1 h (with jitter). Deletes that cannot reach Qdrant are persisted and retried the same way, so outages do not leave stale points. A due scan runs every 60 s.
- While no Qdrant is configured, no vector work is queued. After the next successful connect, reconciliation queues the unindexed entries.

`GET /admin/memory/stats` reports `vector_status`:

| Field | Values |
|-------|--------|
| `state` | `disabled`, `connecting`, `ready`, `failed` |
| `error_class` | `unavailable`, `auth_failed`, `not_found`, `dimension_mismatch`, `invalid_config`, `other`, or `null` |
| `attempts` | connection attempts by the current supervisor |
| `next_attempt_at` | next attempt while connecting |

### Reconciliation and collection management

- Reconciliation runs after every successful connect and on `POST /admin/memory/qdrant/reconcile`. One pass queues the entries that were never handed to Qdrant, reads up to 20 pages of 256 points, deletes points whose entry was deleted or superseded, and re-indexes active entries whose point has a missing or wrong `namespace` payload.
- Reconciliation deletes points only in namespaces this memory database has held (it has, or had, entries or lifecycle changes there). Points of other namespaces, and points without a `namespace` payload and without an entry, are left alone.
- Reconciliation does not check that every indexed entry still has its point. An entry whose point was removed outside the gateway is indexed again only when it is edited or the collection is recreated.
- One memory database owns a collection. Give every gateway with its own `database_path` its own `qdrant_collection`: gateways that share a collection and a namespace (for example `user::default` with shared anonymous access) delete each other's points.
- `DELETE /admin/memory/qdrant/collection` deletes the collection, queues every entry for re-indexing and restarts the supervisor. Use it after changing the embedding model or dimension.

---

## Memory Feedback

`show_feedback` defaults to `false`: responses are unchanged.

With `show_feedback: true` (globally or through an override), Chat Completions text replies get a line like:

```

---
📝 2 memories injected | 1 memories stored (1 rejected: sensitive content)
```

- **Placement:** appended to the first choice's text. On buffered streaming responses it is sent as its own chunk just before the chunk that carries `finish_reason`.
- **When:** at the start of a thread (the request has at most one user message) when memories were injected, or on any turn where memories were stored or rejected. Nothing is added when all counts are zero.
- **Counts:** "injected" is the number of memories in the recalled block. "stored" and "rejected" count explicit-trigger memories of this request. Automatic extraction runs later and is never counted. Streaming responses report injection only, because extraction runs after the stream.
- **Never added to:** structured output (`response_format` `json_object` or `json_schema`), tool-call turns, pass-through streaming relays, and the Responses, Anthropic and Gemini APIs.
- Feedback is response text, never an HTTP header.

**Migration:** the default used to be `true`. Configurations that omitted `show_feedback` no longer get the line. Add it back explicitly:

```yaml
memory:
  enabled: true
  show_feedback: true
```

---

## API Coverage

| API | Retrieval and injection | Extraction |
|-----|------------------------|------------|
| Chat Completions (`/v1/chat/completions`), buffered and streaming | yes | yes |
| Responses (`/v1/responses`), buffered, streaming and Codex | yes | yes; history loaded through `previous_response_id` is not extracted |
| Anthropic Messages (`/v1/messages`), buffered, streaming and native passthrough | yes | yes |
| Gemini (`:generateContent`, `:streamGenerateContent`), including native passthrough | yes | yes |

Limitation: the exact-match response cache (on by default) is checked before memory. The cache is shared across callers unless a guardrail engine is configured, which scopes it per virtual key. When an identical request was answered earlier without recalled memories, by any caller sharing the cache, the cached answer is served and the current caller's turn skips memory retrieval and extraction. Responses produced with recalled memories are cached under the request that carried them, so recalled content does not reach other callers this way. Disable `exact_cache` if every turn must reach memory.

---

## Admin API

All routes are under `/admin` and use the admin panel's authentication (HTTP Basic when admin authentication is enabled; see [Security](Security)). There is no per-namespace authorization: an admin can read and change every namespace. Examples use `-u "$ADMIN_USER:$ADMIN_PASS"` placeholders.

Errors use `{"error": {"message": "...", "type": "..."}}`. Shared statuses: 400 `invalid_request`, 401 from admin authentication, 404 `not_found`, 500 `server_error`, and 503 `service_unavailable` ("memory system is disabled") while memory is off.

### Routes

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/admin/memory/entries` | List one namespace (paginated) |
| `POST` | `/admin/memory/entries` | Create an entry |
| `PATCH` | `/admin/memory/entries/{id}` | Edit content and type |
| `DELETE` | `/admin/memory/entries/{id}` | Delete an entry |
| `POST` | `/admin/memory/entries/{id}/supersede` | Mark an entry superseded |
| `GET` | `/admin/memory/search` | Full-text search across namespaces |
| `GET` | `/admin/memory/export` | Export every entry |
| `DELETE` | `/admin/memory/namespaces/{namespace}` | Clear one namespace |
| `GET` | `/admin/memory/namespaces` | List namespaces with entries |
| `GET` | `/admin/memory/projects` | Alias of `/namespaces` (same response) |
| `GET` | `/admin/memory/stats` | Store statistics and component status |
| `POST` | `/admin/memory/consolidate` | Start a consolidation pass |
| `GET` | `/admin/memory/consolidation/status` | Latest consolidation job |
| `POST` | `/admin/memory/qdrant/reconcile` | Run one vector reconciliation pass |
| `DELETE` | `/admin/memory/qdrant/collection` | Delete and rebuild the Qdrant collection |
| `PATCH` | `/admin/config/memory` | Change memory settings without touching other fields |

### Entry object

```json
{
  "id": "0b8f2f9e-5a49-4c35-9f36-2d7f8d4a6c11",
  "namespace": "user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34",
  "content": "The billing service uses PostgreSQL 16",
  "memory_type": "fact",
  "relevance_score": 1.0,
  "created_at": "2026-12-10T09:30:00Z",
  "last_accessed_at": "2026-12-10T09:30:00Z",
  "access_count": 0,
  "source_request_id": null,
  "updated_at": "2026-12-11T08:00:00Z",
  "superseded_by": "6a7d3c1e-2f4b-4b8e-8f0a-1c2d3e4f5a6b"
}
```

`updated_at` is present only on edited entries and `superseded_by` only on superseded ones. All timestamps are RFC 3339 strings with second precision (`updated_at` used to be integer epoch seconds; readers of old exports should accept both).

### List entries

`GET /admin/memory/entries?namespace=<ns>&limit=50&offset=0&include_superseded=false&sort=<field>&order=asc|desc`

- `namespace` is required and must be valid. `limit` 1-200 (default 50), `offset` 0-1000000.
- `sort`: `content`, `memory_type`, `relevance_score`, `namespace`, `created_at`, `updated_at`, `last_accessed_at`, `access_count`, `source_request_id`. Default order: newest first. `order` defaults to `asc` when `sort` is given.
- 200 `{"entries": [...], "total_count": N, "limit": L, "offset": O}`.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -G http://localhost:8080/admin/memory/entries \
  --data-urlencode "namespace=user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34" \
  --data-urlencode "limit=20"
```

### Create an entry

`POST /admin/memory/entries` with `{"namespace", "memory_type", "content"}` (no other fields).

- `memory_type`: `preference`, `fact`, `context` or `decision`.
- `content`: 5-4096 characters and at least 3 words.
- 201 with the entry. 400 `invalid_request` for an invalid namespace, type or content; 400 `sensitive_content` when the scan matches; 500 when a required PII provider fails.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X POST http://localhost:8080/admin/memory/entries \
  -H 'Content-Type: application/json' \
  -d '{"namespace": "user::6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34::project::8c491a291c881605", "memory_type": "decision", "content": "We chose Tailwind over styled-components"}'
```

### Edit an entry

`PATCH /admin/memory/entries/{id}` with `{"content", "memory_type"}` (both required). Same validation and scan as create. 200 with the updated entry, 404 when the id does not exist, 400 for a non-UUID id or invalid body.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X PATCH http://localhost:8080/admin/memory/entries/$ENTRY_ID \
  -H 'Content-Type: application/json' \
  -d '{"memory_type": "fact", "content": "The billing service uses PostgreSQL 17"}'
```

### Delete an entry

`DELETE /admin/memory/entries/{id}`: 204, or 404 when the id does not exist.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X DELETE http://localhost:8080/admin/memory/entries/$ENTRY_ID
```

### Supersede an entry

`POST /admin/memory/entries/{id}/supersede` with `{"superseded_by": "<uuid>"}`. Both entries must exist in the same namespace.

- 200 `{"marked_count": 1, "entry": {...}}`.
- 400 for self-supersede, a non-UUID or a different namespace; 404 when either entry is missing; 409 `already_superseded`.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X POST http://localhost:8080/admin/memory/entries/$OLD_ID/supersede \
  -H 'Content-Type: application/json' \
  -d "{\"superseded_by\": \"$NEW_ID\"}"
```

### Search

`GET /admin/memory/search?q=<text>&namespace=<ns>&memory_type=<type>&include_superseded=false&limit&offset&sort&order`

All filters are optional; without `namespace` every namespace is searched. An empty `q` returns the filtered listing. Admin search keeps stopwords and short tokens but applies the same 32-term and 2048-byte caps. Response shape and pagination rules match the list route.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -G http://localhost:8080/admin/memory/search \
  --data-urlencode "q=postgresql" --data-urlencode "memory_type=fact"
```

### Export

`GET /admin/memory/export`: 200 `{"total": N, "entries": [...]}` with every entry, superseded ones included.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" http://localhost:8080/admin/memory/export > memory-export.json
```

### Namespaces and projects

`GET /admin/memory/namespaces` and `GET /admin/memory/projects` return the same array: one item per namespace that holds at least one entry (superseded included), sorted by name. Despite its name, `/projects` lists user and agent namespaces too; it is kept for compatibility with the admin panel. Filter on `context_kind` for projects only.

```json
[{"namespace": "user::6f1c…::project::8c491a291c881605", "context_kind": "project", "display_name": "gateway", "client_name": null, "entry_count": 12, "last_activity": "2026-12-10T09:30:00Z"}]
```

`context_kind` is `user`, `project` or `agent`; `last_activity` is the newest `last_accessed_at`.

`DELETE /admin/memory/namespaces/{namespace}` clears one exact namespace (percent-encode `::` as `%3A%3A`; wildcards are rejected with 400): 200 `{"deleted_count": N}`.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X DELETE \
  "http://localhost:8080/admin/memory/namespaces/user%3A%3A6f1c2a9e-4b7d-4f3a-9c21-8d5e0b7a1f34"
```

### Statistics

`GET /admin/memory/stats` returns `total_count`, `memories_per_namespace`, `average_relevance_score`, `storage_size_bytes`, `last_decay_cycle`, `consolidation` (last pass counts or `null`), `sensitive_protection` and `vector_status`.

`storage_size_bytes` is the SQLite main file plus its `-wal` and `-shm` files on disk, without forcing a checkpoint, so it can drop after SQLite checkpoints the WAL. It is `null` for an in-memory database and does not include Qdrant storage.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" http://localhost:8080/admin/memory/stats
```

### Consolidation

- `POST /admin/memory/consolidate`: 202 `{"job_id": "...", "status_url": "/admin/memory/consolidation/status"}`; 409 `consolidation_in_progress`; 503 `consolidation_unavailable` when no consolidation route resolves.
- `GET /admin/memory/consolidation/status`: `{"job": null}` before the first job, else `job_id`, `state` (`running`, `completed`, `failed`), `started_at`, `finished_at`, `namespaces_total`/`namespaces_done`, `batches_total`/`batches_done`, and when present `counts` (`merged`, `superseded`, `kept`, `skipped_batches`, `provider_errors`, `stale_decisions`), `error_summary`, `provider_error_classes` and `last_error_trace_id`. It never contains memory content.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X POST http://localhost:8080/admin/memory/consolidate
curl -u "$ADMIN_USER:$ADMIN_PASS" http://localhost:8080/admin/memory/consolidation/status
```

### Qdrant

- `POST /admin/memory/qdrant/reconcile`: 200 `{"scanned": N, "deleted": N, "requeued": N}`; 503 `vector_tier_unavailable` while `vector_status.state` is not `ready`.
- `DELETE /admin/memory/qdrant/collection`: 200 `{"message": "Qdrant collection '<name>' deleted; the vector tier is reinitializing and every entry is queued for re-indexing. Lexical retrieval stays available."}`; 400 `not_configured` without Qdrant; 500 `qdrant_delete_error`.

```bash
curl -u "$ADMIN_USER:$ADMIN_PASS" -X POST http://localhost:8080/admin/memory/qdrant/reconcile
curl -u "$ADMIN_USER:$ADMIN_PASS" -X DELETE http://localhost:8080/admin/memory/qdrant/collection
```

### Memory settings

`PATCH /admin/config/memory` with `{"base_revision": "<memory_revision>", "changes": {...}}`. Read `memory_revision` from `GET /admin/config`.

- `changes` is a JSON merge patch onto the live `memory` section: absent keys are kept, `null` resets a key to its default (or removes `qdrant`), arrays replace the old value.
- 200 `{"status": "ok", "memory": {...}, "memory_revision": "..."}` (credentials redacted).
- 400 `validation_error` with `details`; 409 `revision_conflict` with `current_revision` when the settings changed since you read them; 409 `restart_required` for `database_path`; 400 `invalid_configuration` when a component (for example the PII provider) cannot be built.
- `PUT /admin/config` also accepts an `X-Obey-Memory-Revision` header and checks it when the memory section changes.

```bash
REV=$(curl -s -u "$ADMIN_USER:$ADMIN_PASS" http://localhost:8080/admin/config | jq -r .memory_revision)
curl -u "$ADMIN_USER:$ADMIN_PASS" -X PATCH http://localhost:8080/admin/config/memory \
  -H 'Content-Type: application/json' \
  -d "{\"base_revision\": \"$REV\", \"changes\": {\"decay_schedule_hours\": 48}}"
```

---

## Hot Reload

A memory change from the admin panel, `PATCH /admin/config/memory`, `PUT /admin/config` or `POST /admin/config/reload` is validated and applied as one update: either every change takes effect or none does, and a rejected save leaves the file unchanged.

- Applied without restart: every field except `database_path`, including enabling or disabling memory, sensitive patterns and the PII provider, extraction routing and queue size, decay schedule, and Qdrant settings (the vector tier reconnects only when `qdrant` or its embedding provider entry changed).
- Restart required: `database_path` while memory is running. The update is rejected with 409 `restart_required` (field `memory.database_path`).
- When a reload from disk is rejected, the previous configuration stays active and `GET /admin/config` shows the reason in `memory_reload_error`; the admin panel shows it as a banner.

---

## Dashboard

The Memory tab in the dashboard shows memory activity:

![Dashboard Memory](images/dashboard-memory.png)

- **Events:** `injection` (memories injected into a request), `extraction` (explicit-trigger memories stored) and `eviction` (capacity evictions on insert or decay). Each event carries a count and a hashed namespace, never content.
- **Panels:** totals per event type, an events timeline, event-type distribution and per-namespace activity.
- **Request log:** extraction and consolidation calls appear with the origin filter "Memory extraction".

Prometheus metrics include `obey_memory_retrievals_total`, `obey_memory_stores_total`, `obey_memory_injection_tokens_total`, `obey_memory_decay_evictions_total`, `obey_memory_project_detections_total`, `obey_memory_requests_skipped_total`, `obey_memory_pii_inspection_failures_total`, `obey_memory_extraction_jobs_total`, `obey_memory_extraction_queue_depth` and the `obey_memory_consolidation_*_total` counters.

---

## Degraded Operation

| Failure | Effect |
|---------|--------|
| Qdrant unreachable or slow | Lexical retrieval only; the supervisor keeps retrying; vector deletes are persisted and retried. |
| Qdrant auth, dimension or config error | `vector_status.state` is `failed`; lexical retrieval continues; fix the settings and save. |
| Extraction provider fails or times out | The job ends as `provider_failed` or `timed_out`; the client response is unchanged. |
| Extraction queue full | The job is dropped and counted as `queue_full`. |
| PII provider fails | `fail_closed`: the write is skipped. `fail_open`: written if local checks are clean. The request continues either way. |
| Memory store error during retrieval | Logged; the request is routed unchanged, without recalled memories. |
| Invalid memory change on reload | Rejected; the previous memory configuration stays active (`memory_reload_error`). |

---

## Storage

Memories live in a SQLite database with an FTS5 index (schema version 5). Older databases are migrated automatically at startup with their rows preserved.

Downgrade and re-upgrade: an older gateway version opens a version 5 database, sets the schema version back to its own and ignores what it does not know. It does not maintain content hashes, namespace generations or pending vector deletes, so while it runs, removed memories can be recreated and Qdrant deletes are not retried. When a version 5 gateway opens the database again, it recomputes every content hash, so duplicate detection covers rows the older version added or edited. Back up the file before downgrading.

The file at `database_path` must persist across container restarts:

```yaml
# docker-compose.yml
services:
  ai-gateway:
    volumes:
      - ai-gateway-data:/data
volumes:
  ai-gateway-data:
# gateway config: set the memory database_path to /data/memory.db
```

---

## Next Steps

- [Virtual Keys](Virtual-Keys): namespace isolation via virtual keys
- [Guardrail Pipelines](Guardrail-Pipelines): PII providers and pre-call inspection
- [Configuration](Configuration): full config reference
- [Admin Panel & Dashboard](Admin-Panel-and-Dashboard): web UIs
