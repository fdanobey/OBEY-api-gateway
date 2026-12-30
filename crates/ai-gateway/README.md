# AI Gateway

OpenAI-compatible API gateway with intelligent routing, automatic failover, and multi-provider support. Single Rust binary with embedded admin/dashboard assets plus a Chart.js CDN dependency for the dashboard UI.

## Quick Start

```bash
# Build
cargo build --release -p ai-gateway

# Run (looks for ./config.yaml by default)
./target/release/ai-gateway

# Or specify a config file
./target/release/ai-gateway --config /path/to/config.yaml
```

### Desktop / System Tray Mode

When built with the tray feature on Windows, the executable can be launched by double-clicking `ai-gateway.exe` without command-line arguments.

- first launch shows the logo splash flow, starts the gateway in the background, opens the dashboard automatically, and marks the launch as completed in `config.yaml`
- subsequent launches start in the background with tray-mode behavior and do not auto-open the browser
- the tray menu exposes dashboard launch, server status, and quit actions

Build the desktop-enabled binary with:

```bash
cargo build --release -p ai-gateway --features tray
```

## Configuration

Config file resolution order:

1. `--config` CLI flag
2. `CONFIG_PATH` environment variable
3. `./config.yaml` in working directory

### Example `config.yaml`

```yaml
server:
  host: "0.0.0.0"
  port: 8080
  request_timeout_seconds: 30
  max_request_size_mb: 10

# Optional TLS
tls:
  enabled: false
  cert_path: "./cert.pem"
  key_path: "./key.pem"

providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  timeout_seconds: 30
 max_connections: 100
 rate_limit_per_minute: 60
 # Attest this provider for zero-data-retention (ZDR) routing.
 # zero_data_retention: true
# Optional: headers sent with every request to this provider.
  # Values support ${ENV_VAR} substitution.
  custom_headers:
    X-Custom-Header: "static-value"
    X-API-Token: "${MY_PROVIDER_TOKEN}"
  # Optional: User-Agent string for this provider's requests
  # (supports ${ENV_VAR}; ignored if custom_headers defines User-Agent)
  user_agent: "my-app/1.0"

  - name: "ollama"
    type: "ollama"
    base_url: "http://localhost:11434"
    timeout_seconds: 60

  - name: "bedrock-api-key"
    type: "bedrock"
    region: "us-east-1"
    api_key_env: "AWS_BEARER_TOKEN_BEDROCK"
    timeout_seconds: 60

  - name: "bedrock-sdk"
    type: "bedrock"
    region: "us-east-1"
    timeout_seconds: 60

model_groups:
  - name: "gpt-4-group"
    version_fallback_enabled: false
    models:
      - provider: "openai"
        model: "gpt-4"
        cost_per_million_input_tokens: 10.0
        cost_per_million_output_tokens: 30.0
        priority: 100

# Optional sections
cors:
  enabled: true
  allowed_origins: ["*"]
  allowed_methods: ["GET", "POST", "OPTIONS"]
  allowed_headers: ["Content-Type", "Authorization"]

admin:
  enabled: true
  path: "/admin"
  auth:
    enabled: true
    username_env: "ADMIN_USERNAME"
    password_env: "ADMIN_PASSWORD"

dashboard:
  enabled: true
  path: "/dashboard"
  metrics_update_interval_seconds: 1

first_launch_completed: false

tray:
  show_notifications: true
  auto_open_browser: true
  splash_duration_ms: 3000

circuit_breaker:
  failure_threshold: 3
  backoff_sequence_seconds: [5, 10, 20, 40, 300]
  success_threshold: 1

retry:
max_retries_per_provider: 1
backoff_sequence_seconds: [1, 2, 4]
max_rate_limit_cooldown_seconds: 86400 # upper bound for an upstream Retry-After cooldown (default 86400 = 24h)
default_rate_limit_cooldown_seconds: 30 # cooldown when a 429 carries no usable Retry-After (default 30)

logging:
  level: "info" # fallback RUST_LOG filter; RUST_LOG env var wins when set
  database_path: "./logs.db"
  request_body_logging: false
  response_body_logging: false
  retention_days: 30
  cleanup_schedule_hours: 24 # retention pass cadence; 0 retention_days disables cleanup

semantic_cache:
  enabled: false
  qdrant_url: "http://localhost:6334"
  collection_name: "ai_gateway_cache"
  similarity_threshold: 0.95
  embedding_provider: "openai"
  embedding_model: "text-embedding-3-small"
  ttl_seconds: 3600
  max_cache_size: 10000

prometheus:
  enabled: true
  path: "/metrics"

# Context management - automatic context window handling
context:
enabled: true
truncation_strategy: "remove_oldest" # "remove_oldest" or "sliding_window"
sliding_window_size: 10 # Number of messages to keep (for sliding_window strategy)
capabilities_cache_ttl_seconds: 3600 # Cache TTL for model capabilities
max_truncation_retries: 3 # Max retries when context exceeds limits
proactive_enforcement: false # Check context budget before dispatch (see Context Management)
overflow_policy: "reduce" # "reject" | "route_larger_context" | "reduce" | "route_then_reduce"
 reduction_strategy: "remove_oldest" # "remove_oldest" | "sliding_window" | "clear_tools_then_remove" | "summarize_then_trim"
```

### Admin SSO, RBAC & MFA (optional)

The Basic-auth credential above can be replaced with per-person sign-in: OIDC single sign-on, three fixed roles (`viewer`, `operator`, `admin`), and TOTP MFA with recovery codes. Off by default; state lives in a local SQLite store. An enrolled user's password login answers `mfa_required` with a single-use ticket, and the second factor is completed with `{ticket, code}` (or a recovery code) on `/admin/auth/mfa/verify`.

```yaml
server:
  public_url: "https://gateway.example.com" # required for SSO

admin:
  auth:
    store_path: "./admin-auth.db"
    require_mfa: true
    oidc:
      enabled: true
      issuer: "https://idp.example.com"
      client_id: "obey-gateway"
      client_secret_env: "OIDC_CLIENT_SECRET" # env var name, never the secret
      allowed_domains: ["example.com"] # empty = allow all
      allow_basic_fallback: false # opt-in break-glass Basic auth
```

Full config reference, role matrix, session limits, and troubleshooting: [Admin SSO, RBAC & MFA](https://github.com/fdanobey/OBEY-api-gateway/wiki/Admin-SSO-RBAC-MFA).

## Environment Variables

| Variable | Purpose |
|---|---|
| `CONFIG_PATH` | Override config file location |
| `AI_GATEWAY_DATA_DIR` | Override the secrets/master-key directory (recommended for Docker; mount a volume so encrypted keys persist) |
| `AI_GATEWAY_KMS_ENDPOINT_URL` | Test-only KMS endpoint override (localstack); env-only, never in YAML |
| `OPENAI_API_KEY` | OpenAI provider API key (name matches `api_key_env` in config) |
| `ADMIN_USERNAME` | Admin panel username (when `admin.auth.enabled: true`) |
| `ADMIN_PASSWORD` | Admin panel password (when `admin.auth.enabled: true`) |
| `RUST_LOG` | Tracing filter (e.g. `info`, `debug`, `ai_gateway=trace`). Overrides `logging.level` when set |

Provider keys can be configured in four ways:

- environment variable reference in `api_key_env` (the value is the env var name, not the key itself)
- plaintext key entered through the admin UI or YAML as migration/setup input (encrypted on save)
- persisted encrypted value in `api_key_encrypted` (format: `enc-v2:<purpose>:<nonce>:<ciphertext>`, with legacy `enc-v1:<nonce>:<ciphertext>` blobs still decryptable)
- OAuth login for OpenAI providers (browser-based PKCE flow; see root README for details)

### Bedrock authentication modes

Bedrock supports both of the following provider configurations:

- `api_key_env` set: the gateway uses the Bedrock Mantle endpoint at `https://bedrock-mantle.<region>.api.aws/v1` with `Authorization: Bearer <token>`
- no `api_key_env`: the gateway falls back to AWS SDK credential resolution using environment variables, shared credentials, or IAM role credentials

Example Bedrock API key provider:

```yaml
providers:
  - name: "bedrock-api-key"
    type: "bedrock"
    region: "us-east-1"
    api_key_env: "AWS_BEARER_TOKEN_BEDROCK"
    timeout_seconds: 60
```

Example Bedrock AWS SDK provider:

```yaml
providers:
  - name: "bedrock-sdk"
    type: "bedrock"
    region: "us-east-1"
    timeout_seconds: 60
```

When plaintext is submitted through the admin UI or found in YAML during a save flow, the gateway encrypts it automatically and writes only the encrypted payload back to `config.yaml`. The machine-local master key is stored outside YAML in the platform config directory (for example `%APPDATA%\ai-gateway\master.key` on Windows).

Example encrypted provider entry:

```yaml
providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  api_key_encrypted: "enc-v2:provider_key:<nonce>:<ciphertext>"
```

The admin UI shows whether a provider key is missing, environment-backed, encrypted, plaintext pending encryption, or `undecryptable` — an encrypted blob that no longer decrypts because the machine's `master.key` is missing or rotated. `GET /admin/config` exposes the same states as `api_key_status` / `api_secret_status` (values: `missing`, `environment`, `encrypted`, `plaintext`, `undecryptable`), and `/health` reports a `credentials.undecryptable` count. An `undecryptable` provider is skipped for requests (auth-class failure, no empty credential sent upstream); restore the `master.key` backup or re-enter the key to recover. Custom headers also support `${ENV_VAR}` substitution. A non-empty key value that is neither an env var reference, a recognized key, nor an encrypted blob is rejected by `PUT /admin/config` with a 400 naming the provider and field — never silently dropped.

Web-search and guardrail keys get the same treatment:

- `web_search.api_key_env` (Tavily/Brave/Exa) and the `api_key_env` field of `openai_moderation`/`lakera` guardrail providers accept an env var reference or a plaintext key typed through the admin UI/YAML.
- A plaintext key is encrypted on save into `api_key_encrypted` (`web_search_key` / `guardrail_key` purpose) and never persists in plaintext in `config.yaml`. Legacy plaintext literals in existing YAML still load and are encrypted on the next save.
- Resolution order (backward compatible, env-first): env var reference → decrypted `api_key_encrypted` blob → legacy literal fallback.
- `GET /admin/config/export` never includes web-search or guardrail key material: plaintext literals and encrypted blobs are stripped; env var references (names, not secrets) survive.

Example encrypted web-search entry:

```yaml
web_search:
  enabled: true
  backend: "tavily"
  api_key_encrypted: "enc-v2:web_search_key:<nonce>:<ciphertext>"
```

### Master-key rotation & KMS envelope protection

The master key (`master.key` under `AI_GATEWAY_DATA_DIR`) supports versioned retention and one-action rotation:

| Method | Path | Description |
|---|---|---|
| `POST` | `/admin/secrets/rotate-key` | Rotate the master key: appends a new key version, re-encrypts every stored secret (config provider keys/secrets, web-search + guardrail keys, OAuth/Copilot token blobs, virtual keys, config-history snapshots, admin TOTP seeds), prunes retired versions past the retention window |
| `GET` | `/admin/secrets/key-status` | Redacted key status: format, `current_version`, per-version metadata and ciphertext counts, KMS status (never key material) |

Both actions are also in the admin panel (Security view → Master Key card). Offline rotation without a running gateway:

```bash
ai-gateway rotate-key --config ./config.yaml # refuses while a gateway is running; prints the rotation report as JSON
```

```yaml
secrets:
  master_key:
    retention_days: 30 # how long retired key versions stay decryptable before pruning (default 30)
    kms:
      enabled: false # optional AWS KMS envelope protection
      key_id: "" # required when enabled: alias, key ID, key ARN, or alias ARN
```

Retired versions are retained for `retention_days`; a version still referenced by undecryptable ciphertext is never pruned and surfaces in key-status. Legacy single-key `master.key` files keep working (read as version 1, never rewritten on startup; the first rotation converts in place). In KMS mode the key file stores only per-version KMS-wrapped blobs — plaintext lives only in process memory, with one bounded KMS Decrypt per version at startup (fail-fast on error) and zero KMS calls on the request path. The gateway's AWS identity needs `kms:Encrypt` + `kms:Decrypt` on the key; each wrapped blob is bound to the install identity via the encryption context, so it cannot be replayed into another install. AWS backing-key rotation is transparent (old backing versions still decrypt) and is distinct from gateway key-version rotation — the gateway never rotates the KMS key itself. Back up `master.key` before each rotation; it is self-contained (install identity travels inside), and KMS-mode backups contain no plaintext material. `AI_GATEWAY_KMS_ENDPOINT_URL` is a test-only endpoint override (localstack), env-only.

## GitHub Copilot Provider

A `github-copilot` provider routes requests through an existing GitHub Copilot subscription (Free, Pro, Pro+, Business, or Enterprise with a Copilot Chat seat). Models are subscription-included, so usage is recorded at zero cost, and the provider participates in model groups, failover, budgets, and the attempt ledger like any other provider.

These endpoints are unofficial. They are not part of GitHub's documented public API, they may change or break without notice, and they are used by major third-party clients: opencode (with GitHub's announced partnership support), LiteLLM, and copilot-api. If GitHub changes the surface, requests fail over to your other providers rather than erroring out.

### Setup via the admin UI

1. Add a provider with type `github-copilot` (auth method `device-oauth`, the default) and save.
2. On the provider card, click Sign in with GitHub. The gateway displays a verification URL and a device code, and copies the code to the clipboard.
3. Open `https://github.com/login/device`, paste the code, and authorize.
4. The card switches to authenticated, with token expiry and a usage snapshot. Logout deletes the persisted tokens.

### Setup via YAML

Device flow (complete the sign-in from the admin panel afterwards):

```yaml
providers:
- name: "github-copilot"
type: "github-copilot"
auth_method: "device-oauth" # default
timeout_seconds: 60
```

PAT variant for headless deployments, resolved through the standard `api_key_env` field:

```yaml
providers:
- name: "github-copilot-pat"
type: "github-copilot"
auth_method: "api-key"
api_key_env: "GITHUB_COPILOT_PAT" # a PAT from an account with a Copilot Chat seat
timeout_seconds: 60
```

`base_url` is optional and defaults to `https://api.githubcopilot.com`. `auth_method` selects the credential source and is authoritative: if that method's credential is missing or invalid, the gateway fails with an actionable error instead of silently falling back to the other method.

### Admin endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/admin/oauth/github-copilot/login` | Start device-flow login; returns the verification URL and user code |
| `POST` | `/admin/oauth/github-copilot/cancel` | Cancel a pending device-flow login |
| `POST` | `/admin/oauth/github-copilot/logout` | Delete persisted tokens, stop refresh, clear cached usage |
| `GET` | `/admin/oauth/github-copilot/status` | Session state (pending / authenticated / expired / error) and token expiry |
| `GET` | `/admin/oauth/github-copilot/usage` | Usage snapshot parsed from rate-limit response headers |

### Usage display

Copilot responses carry `x-ratelimit-*` headers, which the gateway parses into two count-based windows (short and weekly). When `x-copilot-premium-requests-*` headers are present, the usage card also shows the premium-request percentage and its reset time. Until a Copilot response has been observed, the card reads "no usage data yet" rather than showing zeros.

### Troubleshooting

- Entitlement missing / Copilot Chat seat required: the token exchange failed because the account has no Copilot Chat access. Sign in with an account holding an active Copilot subscription with Chat, or use a PAT from such an account.
- Token expired: the session shows expired when the Copilot token can no longer be refreshed. The GitHub token is kept, so signing in again from the provider card restores the session.
- Model not supported / absent from catalog: the live catalog only lists models enabled for your account. Model IDs are configured per group, not per provider — when a model-group entry pointing at this provider names a model the catalog does not contain, saving produces a warning; pick model IDs that appear in `/v1/models` while the Copilot session is authenticated.

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check (200 OK / 503 shutting down) |
| `GET` | `/metrics` | Prometheus metrics (when enabled) |
| `POST` | `/v1/chat/completions` | Chat completions (streaming + non-streaming) |
| `POST` | `/v1/completions` | Legacy completions |
| `POST` | `/v1/embeddings` | Embeddings |
| `GET` | `/v1/models` | List available models |
| `GET` | `/v1/models/{model_id}` | Retrieve one model entry (404 unknown/hidden) |
| `POST` | `/v1/images/generations` | Image generation |
| `POST` | `/v1/audio/transcriptions` | Audio transcription |
| `POST` | `/v1/audio/translations` | Audio translation |
| `*` | `/v1/assistants/**` | Assistants API passthrough |
| `*` | `/v1/threads/**` | Threads & messages passthrough |
| `*` | `/v1/files/**` | Files API passthrough |
| `*` | `/v1/fine_tuning/**` | Fine-tuning API passthrough |

All `/v1/*` endpoints are OpenAI-compatible. Model discovery normally reflects configured groups and provider entries. NVIDIA NIM additionally ships a small maintained fallback catalog that is used only when its hosted `/v1/models` endpoint fails or returns no models; explicit `manual_models` values are merged first as overrides. Gemini providers contribute their live catalog: the gateway fetches `GET {base_url}/v1beta/models` shortly after startup and refreshes it on a 24 h TTL background sync, so the discovered ids (with `context_window` / `max_completion_tokens` mapped from `inputTokenLimit` / `outputTokenLimit`) appear in both `/v1/models` and `/v1beta/models`. `manual_models` entries win over duplicate catalog ids.

`/v1/models` entries expose optional `context_window` and `max_completion_tokens` capacity fields. Group entries advertise the MAX over enabled candidates' positive declared windows; per-model entries use the model's declared `context_window`, with the first declaration winning when a model appears in multiple groups. Unknown capacity is omitted. During upstream ingestion from OpenAI-compatible `/models` responses, the aliases `context_length` (OpenRouter), `max_model_len` (vLLM) and `max_output_tokens` (LiteLLM, mapped to `max_completion_tokens`) are accepted.

The chat completions endpoint echoes request correlation through the `x-trace-id` response header. If the client provides `x-request-id` or `x-trace-id`, that value is reused; otherwise the gateway generates one.

## Zero Data Retention

Providers can attest that they retain no request data with `zero_data_retention: true` in the provider block (default `false`). The flag is also a checkbox in the admin panel's provider cards, and attested providers get a ZDR badge.

Clients opt in per request with the `X-Obey-ZDR: true` header (case-insensitive; if the header is sent twice, only the first value counts). It is honored on `/v1/chat/completions`, `/v1/messages`, `/v1beta/models/{model}:generateContent`, and `/v1/responses`. Absent or empty means normal routing. Any other non-empty value is rejected with a 400 naming the header — the offending value is never echoed back.

Enforcement is fail-closed. The router drops unattested providers before health gating, so a ZDR request never falls through to a retaining provider:

- No attested provider serves the model: `422` with error code `zdr_unsatisfiable`. Permanent — retrying will not help until the config changes.
- Attested providers exist but are all transiently gated (open circuit breaker or upstream rate-limit cooldown): the gate's own status (`503` or `429`) with the same `zdr_unsatisfiable` code, so existing client retry semantics still apply.

Each front door renders the error in its native envelope: the OpenAI shape with the code in the `code` field, Anthropic `invalid_request_error` with the code in the message, and Gemini `INVALID_ARGUMENT` / `RESOURCE_EXHAUSTED` / `UNAVAILABLE` with the code in the message.

ZDR requests bypass the response cache entirely — no reads, no writes — so cached content never answers a retention-sensitive request and no ZDR exchange is persisted to the cache. Responses that were served under the policy carry `X-Obey-ZDR-Enforced: true`; on streaming responses the header is flushed with the first byte. The header never appears on non-ZDR responses, nor on responses that failed before route resolution. Request-log rows record the enforcement flag, and rejected rows carry the `zdr_unsatisfiable` error class.

## Served-Model Attestation

The gateway records the model each upstream response claims to have served (the response `model` field). This is the provider's claim. It is not proof, and the gateway does not verify it.

Recording works with no configuration. The claim lands in the `served_model` column of the requests ledger and in three Prometheus counters. One optional setting controls enforcement:

```yaml
model_attestation:
  policy: log   # log | block
```

- `log` (default): record only. Client responses are never altered.
- `block`: a mismatched response is failed over to the next candidate provider. Only when every candidate mismatches does the request fail with HTTP 502 and error class `model_attestation_mismatch`. On the buffered path nothing has reached the client yet, so the failover is transparent. On the streaming path, a mismatch detected on the first chunk that carries a `model` claim, before any content was forwarded, also fails over. If content already streamed, the relay ends with an SSE error event carrying the same class and the request is recorded as failed. The already-streamed generation is discarded.

A mismatch never counts as a circuit-breaker failure and never retries the same provider. A substitution is not an availability signal.

Counters (labels `provider` and `model`, where `model` is the dispatched provider model). Exactly one increments per upstream attempt that produces a response:

- `obey_api_served_model_inspected_total`: the claim matched the dispatched model
- `obey_api_served_model_mismatch_total`: a non-empty claim failed the rule, including block-policy attempts that later failed over
- `obey_api_served_model_unknown_total`: the response carried no observable claim

A mismatch also emits a structured `warn` log line.

Comparison rule: a leading `vendor/` prefix is stripped from the served claim when the remainder matches the dispatched model. A non-empty claim is a mismatch when it differs from the dispatched model and is not an alias-to-snapshot resolution, that is, `served` starting with `dispatched + "-"` followed by a 4-digit year.

| Dispatched | Served | Result |
|---|---|---|
| `gpt-4o` | `gpt-4o` | match |
| `gpt-4o` | `gpt-4o-2024-08-06` | match (snapshot resolution) |
| `gpt-4o-2024-08-06` | `openai/gpt-4o-2024-08-06` | match (vendor prefix) |
| `gpt-4o` | `gpt-4o-mini` | mismatch (cheaper sibling) |
| `gpt-4o` | `gpt-4o-mini-q4` | mismatch (quantized sibling) |

The dashboard exposes `served_model` (null when unknown) and a server-computed `served_model_mismatch` boolean on `/dashboard/logs` and `/dashboard/errors`. The admin panel has a "Served-model attestation" policy select that matches the YAML setting. See the wiki page for details: [Served-Model Attestation](../../wiki/Served-Model-Attestation.md).

## Admin Panel & Dashboard

- **Admin panel**: configurable via `admin.path`, disabled when `admin.enabled: false`
- **Dashboard**: configurable via `dashboard.path`, disabled when `dashboard.enabled: false`

Both are embedded SPAs served from the binary. The admin UI now round-trips the live Rust config schema, including retry backoff arrays, circuit-breaker backoff arrays, semantic cache settings, and context controls. YAML imports are loaded into the form for review and are only applied after an explicit save.

Retry cooldown knobs (Routing Settings → Retry Configuration):

- `retry.max_rate_limit_cooldown_seconds` (default `86400` = 24h): upper bound for an upstream-driven rate-limit cooldown. A provider answering 429 with `Retry-After: 86400` is kept out of failover for at most this long. Per-provider overrides live in `providers[].max_rate_limit_cooldown_seconds` (e.g. `604800` for weekly quotas).
- `retry.default_rate_limit_cooldown_seconds` (default `30`): cooldown applied when a 429 arrives without a usable `Retry-After` / `retry_after_ms` value.

Saving or reloading a config applies it live and resets runtime state — circuit breakers, rate limiters, retry budgets and the routing sticky cache are cleared, so a provider that was mid-cooldown is eligible again immediately. The save confirmation and the `POST /admin/config/reload` response both disclose this.

The Compression tab also reports optional ONNX model/runtime readiness and can install the pinned Kompress-Small bundle directly on the gateway host. Source and packaged builds use the same workflow. Docker deployments should mount a writable persistent volume at `/app/models`; the default `./models/perplexity_scorer.onnx` resolves there because the image working directory is `/app`.

The dashboard supports:
- Real-time metrics over WebSocket
- Provider and per-model circuit-breaker visibility
- Per-provider budget columns (spent, remaining, window badge with reset countdown, exhausted state) driven by `budget_status_by_provider` in the metrics snapshot
- Recent Budget Alerts panel (newest warning / exhausted / reset events from the webhook alert subsystem, served with each metrics snapshot)
- Request-rate chart seeded from `GET /dashboard/rate-history` on load and WebSocket reconnect, then advanced live by rolling 60s metrics snapshots
- Recent error retrieval from logged failed requests
- Log viewer filtering by timestamp, provider, model, status code, and trace id

For custom paths, the embedded UIs automatically use the configured admin/dashboard route prefixes for links and API calls.

## Config History & Rollback

A change-safety net around every configuration write. The gateway snapshots the exact on-disk YAML before it is overwritten — on admin saves (full config, smart-routing, webhooks, prompt-library), both reload handlers, restores, and startup persists — into an encrypted-at-rest SQLite store (`config_history.db`, sibling of `logs.db`, master-key AES-256-GCM). One knob bounds retention:

```yaml
config_history:
  max_snapshots: 50 # default; 0 disables the safety net entirely
```

Endpoints (also fully surfaced in the admin panel's Config History card with table, diff modal, and restore flow):

```bash
curl http://localhost:8080/admin/config/history?offset=0&limit=20 # snapshots newest-first, total, drift flag
curl http://localhost:8080/admin/config/history/{id}               # snapshot metadata + redacted YAML
curl "http://localhost:8080/admin/config/history/diff?from=12&to=current" # field-level redacted diff
curl -X POST http://localhost:8080/admin/config/history/{id}/restore # validated one-action rollback
```

Behavioral guarantees: no-op saves dedup by content hash; external disk edits surface as a drift indicator until the next applied write; restore captures the pre-restore state first (so undoing a restore is itself one action) and reuses the standard validate → save → apply pipeline — the response discloses that applying resets runtime state (circuit breakers, rate limiters, retry budgets, sticky cache, HTTP clients) like any reload; snapshots never expose secret material through any read path (structural redaction, presence-only diffs); history failures never block a save, reload, or startup.

## Persistent Memory

Cross-session memory for Chat Completions, Responses, Anthropic and Gemini requests: four memory types (preference, fact, context, decision), per-virtual-key namespaces with project/agent scopes, explicit trigger phrases plus optional routed LLM extraction, sensitive-content screening, lexical retrieval with optional Qdrant vector search, inactivity decay and capacity eviction. The full reference is the [Persistent Memory wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Persistent-Memory).

### Automatic extraction fields

Every key lives under `memory:` and hot-reloads without a restart (only `database_path` requires one). The extraction-related fields:

| Field | Default | Purpose |
|---|---|---|
| `auto_extract_enabled` | `false` | Queue an LLM extraction job after eligible responses |
| `auto_extract_provider` / `auto_extract_model` | `""` | Pinned extraction target; required when no model group is set |
| `auto_extract_model_group` | `""` | Route extraction through this model group instead of the provider/model pair |
| `auto_extract_min_turns` | `4` | Minimum conversation messages before automatic extraction runs (1-100) |
| `auto_extract_timeout_seconds` | `30` | Ceiling for one extraction call (1-600). A timed-out job is discarded; the client response is unaffected |
| `auto_extract_min_interval_seconds` | `0` | Minimum seconds between automatic extractions per caller namespace (0-86400). `0` turns the throttle off. A job arriving inside the interval is dropped before any provider call and counted as `throttled` in `obey_memory_extraction_jobs_total{outcome="throttled"}`. The interval starts when a job is accepted, so a failed, timed-out or stale extraction still counts. Stamps are in-memory only: a restart resets them, so at most one extra extraction per namespace can run after a restart |
| `auto_extract_queue_capacity` | `64` | Jobs that may wait for a worker (1-1024) |
| `auto_extract_max_concurrent` | `1` | Extraction calls running at once (1-8) |

## Update System

Manifest-driven, GitHub-Releases-backed, variant-aware in-place updater. The gateway fetches the published `latest.json`, shows available updates in the admin panel, and applies them with sha256 verification, graceful request draining, an automatic restart, and a one-file rollback — using the right mechanism per deployment (portable binary swap, silent installer hand-off, or Docker check-only). One config knob: `updates.enabled` (default `true`). See the [Update System](https://github.com/fdanobey/OBEY-api-gateway.wiki/blob/main/Update-System.md) wiki page.

## Web Search

Optional server-side web search for chat requests. The gateway injects a single `web_search` tool (the client never sees it), the model may call it iteratively within `max_iterations`, and results are normalized to title/url/snippet and appended to the assistant content (`output_to_chat`, default on) so they survive context compression. Everything happens inside one client request.

```yaml
web_search:
 backend: "tavily" # tavily | brave | exa | searxng | codex
 api_key_env: "TAVILY_API_KEY" # required for tavily/brave/exa (env var name, literal fallback)
 # base_url: ... # optional endpoint override; required for searxng
 # timeout_seconds: 15 # 1..120
 # max_iterations: 5 # 1..20
 # output_to_chat: true
```

Setting a backend enables the feature; `enabled: false` disables it explicitly.

Tool arguments: `q` (required, up to 2000 chars), `domains` (up to 10), `recency` (days, 1-365), `max_results` (1-10, default 5). Backends map what they support and silently drop the rest:

| Backend | domains | recency | max_results | Notes |
|---|---|---|---|---|
| tavily | include_domains | dropped | yes | API key required |
| brave | dropped | freshness buckets (pd/pw/pm/py) | count | API key required |
| exa | includeDomains | startPublishedDate | numResults | API key required |
| searxng | dropped | time_range buckets (day/week/month/year) | sliced | `base_url` required; enable JSON format in the instance's settings.yml; no API key |
| codex | yes | yes | sliced locally | requires an active OpenAI OAuth session |

Precedence: when `web_search` is enabled, the older `codex_search`/`codex_web` injection is suppressed; with only `codex_search` configured, behavior is unchanged.

If the backend errors, the tool returns an honest "no search ran this turn" result and the request still completes. A not-ready backend (missing key, no OAuth session) injects nothing and logs a warning; readiness is visible in the admin panel's Web Search tab and via `GET /admin/web-search/status`. Executions are counted in `obey_web_search_tool_executions_total{backend}` and `obey_web_search_latency_ms{backend}`, and each attempt lands in the request log (`web_search_success` / `web_search_error` / `web_search_validation_error` / `web_search_budget_exhausted`) with a truncated query.

## Provider Budgets

Each provider accepts a persistent USD budget. When cumulative spend meets or exceeds `limit_usd`, the gateway skips that provider (error class `budget_skip`) until the window resets:

```yaml
providers:
  - name: openai
    # ...
    budget:
      limit_usd: 50.0
      reset_policy: manual # daily | weekly | monthly | manual (default)
```

- `reset_policy` controls when spend resets to zero: `daily` at UTC midnight, `weekly` at Monday 00:00 UTC, `monthly` on the 1st at 00:00 UTC — the same boundary math as virtual-key budget windows. `manual` (the default) never resets automatically.
- Window rollover is lazy: it happens on the next dispatch after expiry, with no background timers.
- Spend persists across restarts in `budgets.db` beside `logs.db` and is restored at startup.
- Optional `alert_threshold_percent` (1-100, default 80) sets the warning threshold for webhook alerts; the exhausted line is fixed at 100.

### Budget-Alert Webhooks

With at least one endpoint configured under `webhooks:`, budgets emit threshold events (`budget.warning`, `budget.exhausted`, `budget.reset`) as Standard Webhooks-signed JSON, with bounded retries and a durable delivery ledger (`webhooks.db`). See `config.example.yaml` for the block:

```yaml
webhooks:
  endpoints:
    - url: "https://hooks.example.com/budget-alerts"
      secret: "whsec_<placeholder>" # omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset"] # omit = all
  allowed_private_hosts: [] # exact-match hosts permitting http + private/LAN addresses
```

Administrative endpoints:

```bash
curl http://localhost:8080/admin/providers/openai/budget # limit, spent, remaining, window, next_reset, exhausted
curl -X POST http://localhost:8080/admin/providers/openai/budget/reset # zero spend + clear budget_skip, returns previous spend
curl -X POST http://localhost:8080/admin/keys/{id}/reset # virtual-key spend/token counters; usage history preserved
curl http://localhost:8080/dashboard/rate-history # trailing-60s per-second request buckets (chart seeding)
```

Request-ledger retention and erasure:

```bash
curl -X POST http://localhost:8080/admin/logs/cleanup # run one retention pass; returns {"deleted": <n>} (0 when retention is disabled)
curl -X DELETE "http://localhost:8080/admin/logs?trace_id=<trace-id>" # erase every ledger row for one trace id; empty trace_id is rejected with 400
```

Retention also runs automatically: an initial pass ~30 s after startup, then every `logging.cleanup_schedule_hours` hours, deleting in batches of 10,000 rows per transaction with WAL checkpoints in between (`secure_delete=ON` on the writer connection). Each run increments `request_log_cleanup_runs_total`. The ledger is single-writer: a second gateway process pointed at the same `logs.db` refuses to start with an explicit lock-file error.

These controls are also exposed in the embedded admin panel and the dashboard provider table.

Cost reports are read from the same durable spend data via `GET /admin/cost-reports`: `group_by` accepts `day`, `provider`, `model`, `virtual_key`, `client_tool`, and `client_tool_key`, with `provider`, `key_id`, and `client_tool` as optional conjunctive filters and `format` = `json` or `csv`. The `client_tool` and `client_tool_key` groupings attribute spend by coding tool (Claude Code, Codex, Cursor, ...) from the User-Agent header and add an `active_keys` row field (count of distinct virtual keys), emitted only for those two groupings. Tool attribution is persisted by the chat, completions, and anthropic front doors; the `/v1/responses` family writes no ledger rows, so its traffic does not appear in ledger-based tool views. Full parameter, validation, and CSV details are in the root README's Cost Reports section.

## Observability Exports

### OpenTelemetry Traces (OTLP)

Each client request produces one distributed trace: a root span for the gateway hop plus one child span per provider attempt, following the OpenTelemetry GenAI semantic conventions. Traces export to any OTLP/HTTP backend. The exporter is disabled by default and fail-open: export can never add latency to or fail a client request.

```yaml
opentelemetry:
  enabled: true
  endpoint: "http://localhost:4318/v1/traces" # full OTLP/HTTP traces URL; http/https only, required when enabled
  headers: # optional; added to every export POST; values support ${ENV_VAR} substitution
    Authorization: "Bearer ${OTEL_AUTH_TOKEN}"
  sampling_ratio: 1.0 # deterministic head sampling, 0.0–1.0
  capture_content: false # privacy: when true, bounded prompt/completion content is attached to spans
  service_name: "ai-gateway" # resource service.name
```

Every field is validated at load, hot-reload, and `POST /admin/config/validate` even while disabled, so a broken dormant config is reported. Export health is visible in `otlp_spans_exported_total` / `otlp_spans_dropped_total` / `otlp_export_failures_total` on `/metrics` and at `GET /admin/telemetry/status`. Full semantics (trace structure, sampling, fail-open delivery): the [OpenTelemetry Trace Export](https://github.com/fdanobey/OBEY-api-gateway/wiki/OpenTelemetry-Trace-Export) wiki page.

### Langfuse (OTLP ingestion)

Langfuse ingests OTLP directly, so configuring it means pointing `endpoint` at its `/api/public/otel/v1/traces` path and authenticating through the `headers` map. Create a project in Langfuse, then use its API keys as Basic auth (`base64(public_key:secret_key)`):

```yaml
opentelemetry:
  enabled: true
  endpoint: "https://cloud.langfuse.com/api/public/otel/v1/traces" # EU; us.cloud.langfuse.com for US, hipaa.cloud.langfuse.com for HIPAA
  headers:
    Authorization: "Basic ${LANGFUSE_BASIC_AUTH}" # base64(pk-lf-...:sk-lf-...)
  sampling_ratio: 1.0
  capture_content: false # set true only if you want prompt/completion content in Langfuse
  service_name: "ai-gateway"
```

Generate the header value with `printf 'pk-lf-...:sk-lf-...' | base64` and export it as `LANGFUSE_BASIC_AUTH`. The gateway's GenAI-convention attempt spans (model, token usage, cost, error type per provider attempt) render natively in Langfuse's LLM views without custom parsing. Alternative: keep the gateway pointed at a local OpenTelemetry Collector and add Langfuse as a second `otlphttp` exporter there.

### PostHog (webhooks)

The Standard-Webhooks-signed webhook system delivers to any compatible receiver, including PostHog's incoming-webhook source (Data pipelines → Sources → Incoming webhook, a feature preview). Create the source to get a URL like `https://webhooks.us.posthog.com/public/webhooks/<UUID>`, then add it as an endpoint. The gateway POSTs its JSON event envelope (`{"id","type","created_at","signed","data"}`) with `webhook-id`, `webhook-timestamp`, and `webhook-signature` headers when a secret is configured; map fields to PostHog event properties in the source's Hog template.

```yaml
webhooks:
  endpoints:
    - url: "https://webhooks.us.posthog.com/public/webhooks/<UUID>" # PostHog incoming-webhook source URL
      secret: "whsec_<placeholder>" # paste the same secret into the PostHog source for signature verification; omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset", "budget.forecast.warning"] # omit = all
  allowed_private_hosts: []
```

Verify with the admin-panel test send (`POST /admin/webhooks/test` with `{"url": "<endpoint url>"}`); deliveries and their status codes land in the delivery ledger (`GET /admin/webhooks/deliveries`). PostHog accepts POSTs of up to 500 KB and expects a prompt 2xx; the gateway's retries (4 attempts: immediate, 30 s, 2 m, 10 m) cover transient failures.

## Building for Release

```bash
cargo build --release -p ai-gateway --features tray
# Binary at: target/release/ai-gateway
```

For a packaged Windows desktop release with the splash assets and README copied into `./release`, run:

```powershell
powershell -ExecutionPolicy Bypass -File ./scripts/build-release.ps1
```

The release script builds the tray-enabled executable, copies [`Assets/icon.ico`](../../Assets/icon.ico) and [`Assets/logo.jpg`](../../Assets/logo.jpg) into the release bundle, and produces a zip archive for distribution.

The packaged release also includes a ready-to-edit [`config.yaml`](config.example.yaml) alongside [`config.example.yaml`](config.example.yaml), so a double-click launch does not fail when no configuration file exists yet.

## Context Management

The gateway automatically handles context window limits to prevent `context_length_exceeded` errors from providers. When a request exceeds a model's context window, the gateway can automatically truncate the context using configurable strategies.

### How It Works

1. **Model Capabilities Discovery**: When providers expose context window limits via their `/v1/models` endpoint, the gateway caches this information for intelligent routing decisions.

2. **Automatic Truncation**: When a context length error is detected, the gateway can automatically truncate the request and retry:
   - **`remove_oldest`**: Removes the oldest messages while preserving system messages
   - **`sliding_window`**: Keeps only the most recent N messages

3. **Configuration**: Enable and configure via the `context` section in `config.yaml`:
   ```yaml
   context:
     enabled: true
     truncation_strategy: "remove_oldest"
     sliding_window_size: 10
     capabilities_cache_ttl_seconds: 3600
     max_truncation_retries: 3
   ```

4. **Admin UI**: Configure context management settings from the "Context" tab in the admin panel at `/admin`.

### Supported Error Messages

The gateway detects context length errors from various provider error messages:
- `context_length_exceeded`
- `maximum context length`
- `token limit`
- `context window`
- `too many tokens`
- `input is too long`

### Proactive Overflow Enforcement

Reactive truncation (above) only runs after a provider returns a context-length error. Setting `context.proactive_enforcement: true` (with `context.enabled: true`) additionally checks every outgoing request against the target model's effective input budget **before** dispatch, so oversized requests never waste an upstream call, trip circuit breakers, or get silently excluded by smart routing. The gate defaults to `false` — with it off, the gateway keeps today's reactive behavior and existing deployments are unaffected.

Two settings (also the two dropdowns in the admin panel's Context tab) control what happens when a request cannot fit the selected model:

- **`context.overflow_policy`** — what to do when the request exceeds the model's budget:
  - `reject` — return an explicit 413 context-window-exceeded error without dispatching
  - `route_larger_context` — fail over to a larger-context model that fits, preserving the request unchanged; returns 413 if no candidate fits
  - `reduce` — keep the selected model and reduce the request per the reduction strategy
  - `route_then_reduce` — try larger-context candidates first; only reduce on the first candidate if none fits
- **`context.reduction_strategy`** — how context is reduced when the policy calls for reduction:
  - `remove_oldest` — removes the oldest complete conversation/tool groups (never orphaning tool results), preserving system messages and the most recent exchange
  - `sliding_window` — keeps only the most recent N messages (`sliding_window_size`), then enforces the token budget with `remove_oldest` as a final pass
  - `clear_tools_then_remove` — replaces older tool-result contents with a placeholder (preserving `tool_call_id` linkage and message structure), then falls back to `remove_oldest` if still over budget
  - `summarize_then_trim` — generates a structured summary of older history (goals, decisions, facts, unresolved tasks) via `summarize_model`, inserts it as a `[Conversation summary]` system message, then trims to budget; falls back to `clear_tools_then_remove` on timeout or error

Each provider attempt reduces its own copy of the request — the original client request is never damaged by small-window truncation, so later large-window attempts still see the full context.

#### Configuration Fields

| Field | Default | Purpose |
|---|---|---|
| `proactive_enforcement` | `false` | Check the context budget before every upstream request; all behavior above is off by default |
| `overflow_policy` | `"reduce"` | Overflow behavior: `reject`, `route_larger_context`, `reduce`, or `route_then_reduce` |
| `reduction_strategy` | `"remove_oldest"` | Reduction method: `remove_oldest`, `sliding_window`, `clear_tools_then_remove`, or `summarize_then_trim` |
| `tool_result_keep_recent` | `3` | Number of recent tool results kept when clearing old tool outputs |
| `tool_result_exclude_tools` | `[]` | Tool names whose results are never cleared |
| `tool_result_placeholder` | `"[Earlier tool output omitted to meet the context budget.]"` | Placeholder text substituted for cleared tool results |
| `summarize_trigger_percent` | `80` | Invoke summarization only when the estimate strictly exceeds this percentage of the input budget (including before hard overflow under `reduce`); at or below the trigger, use the synchronous clear-tools/trim stages without a summarizer call |
| `summarize_target_percent` | `65` | Summary target as a percentage of the budget (must be below the trigger; trigger must be ≤ 100) |
| `summarize_model` | none | Summarizer model — **required** when `reduction_strategy` is `summarize_then_trim` (validation rejects the config otherwise) |
| `summarize_timeout_seconds` | `10` | Timeout for the summarizer call |

```yaml
context:
  enabled: true
  proactive_enforcement: true
  overflow_policy: "reduce"
  reduction_strategy: "clear_tools_then_remove"
  tool_result_keep_recent: 3
  tool_result_exclude_tools: ["read_file"]
  tool_result_placeholder: "[Earlier tool output omitted to meet the context budget.]"
  summarize_trigger_percent: 80
  summarize_target_percent: 65
  summarize_model: "gpt-4o-mini"   # required only for summarize_then_trim
  summarize_timeout_seconds: 10
```

**Recommended first enable** for agent-style workloads:

```yaml
context:
  enabled: true
  proactive_enforcement: true
  overflow_policy: "reduce"
  reduction_strategy: "clear_tools_then_remove"
```

This is the least destructive default that protects tool-result freshness: old tool outputs are replaced with a short placeholder while the last 3 tool results stay intact, and oldest messages are removed only if the request is still over budget. `summarize_then_trim` additionally requires `summarize_model` to be set.

Reduction outcomes (strategy applied, original/final token estimates, groups removed, tool results cleared, summarization fallback) are recorded on the attempt ledger and request log with error class `context_window_exceeded`, visible on the dashboard without enabling request-body logging. All of these settings are also available in the admin panel's Context Management tab and round-trip through `GET/PUT /admin/config`.
