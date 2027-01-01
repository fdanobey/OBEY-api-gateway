<p align="center">
  <img src="Assets/logo.jpg" alt="OBEY API Gateway" width="200" />
</p>

<h1 align="center">OBEY API Gateway</h1>

<p align="center">
  OpenAI-compatible AI gateway with intelligent routing, automatic failover, and multi-provider support.<br/>
  Single Rust binary. No runtime dependencies. Just download and run.
</p>

<p align="center">
  <a href="https://github.com/fdanobey/OBEY-api-gateway/releases/latest"><img src="https://img.shields.io/github/v/release/fdanobey/OBEY-api-gateway?style=flat-square" alt="Release" /></a>
  <a href="https://github.com/fdanobey/OBEY-api-gateway/actions"><img src="https://img.shields.io/github/actions/workflow/status/fdanobey/OBEY-api-gateway/release.yml?style=flat-square&label=build" alt="Build" /></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License" /></a>
</p>

<p align="center">
  <strong><a href="https://github.com/fdanobey/OBEY-api-gateway/releases/latest">Download Latest Release</a></strong> · Windows installer and portable zip
</p>

<p align="center">
  <a href="https://github.com/fdanobey/OBEY-api-gateway/wiki">📖 Documentation Wiki</a>
</p>

<p align="center">
  <a href="https://railway.com/deploy?template=https%3A%2F%2Fgithub.com%2Ffdanobey%2FOBEY-api-gateway"><img src="https://railway.com/button.svg" alt="Deploy on Railway" /></a>
</p>

---

## Why?

AI providers go down. Rate limits hit. Models get deprecated. When that happens, you're stuck manually switching providers, changing model names, and hoping the next one works.

OBEY API Gateway sits between your application and your AI providers. Point your existing OpenAI SDK at it instead of `api.openai.com`, and you get automatic failover, circuit breakers, and multi-provider routing without changing your application code.

## Key Features

- **Drop-in OpenAI replacement** — full `/v1/*` API compatibility (chat, completions, embeddings, images, audio, assistants)
- **Multi-provider routing** — OpenAI, Ollama, AWS Bedrock, Groq, Together AI, NVIDIA NIM, vLLM, LM Studio
- **Automatic failover** — circuit breakers + retry with exponential backoff across providers
- **Smart rate-limit failover** — instantly skips providers that return 429 (or rate-limit-shaped 200 envelopes), honors `Retry-After` / `X-RateLimit-Reset` / Anthropic ISO reset headers, and supports weekly-quota providers like Nano-GPT through per-provider cooldown overrides
- **Priority & cost-aware routing** — configure model groups with priority, cost, and latency-based selection
- **Context window management** — automatic truncation when requests exceed model limits
- **Streaming reliability** — true SSE pass-through for capable providers with early synthetic events (sub-500ms TTFB), configurable keep-alive, graceful in-stream error frames, mid-stream failover, and inter-chunk/total timeouts (see [Streaming Reliability](#streaming-reliability))
- **Response caching** — built-in two-tier cache: in-memory exact-match (default-on, no setup) plus optional semantic Qdrant tier; works for both streaming and non-streaming requests, including tool-using clients
- **OpenAI OAuth login** — browser-based sign-in with your ChatGPT Plus/Pro subscription (PKCE flow, automatic token refresh)
- **Responses API front door** — native `/v1/responses` endpoint that accepts the OpenAI Responses wire format (used by Codex CLI and the OpenAI SDK's `responses.create`) and bridges it to Chat-Completions-native providers; translates requests inbound, synthesizes Responses-shaped output (streaming + non-streaming), and offers stateful persistence via `store` / `previous_response_id` with retrieval, list, and delete endpoints (see [Responses API](#responses-api))
- **Anthropic Messages front door** — native `/v1/messages` endpoint that accepts the Anthropic Messages wire format (used by Claude Code and the Anthropic SDKs) and bridges it to Chat-Completions-native providers; translates requests inbound, synthesizes Messages-shaped responses and SSE streams, and adds `/v1/messages/count_tokens`, an Anthropic-shaped `/v1/models` listing, and the Claude Code `HEAD /api/hello` probe — on by default, zero configuration, with native passthrough for Bedrock Mantle Messages-family models (see [Anthropic Messages API](#anthropic-messages-api))
- **Codex backend translation** — transparently routes OAuth-authenticated requests through the ChatGPT Codex backend, translating Chat Completions ↔ Responses API on the fly
- **Codex web search** — automatic web-search tool injection available to every model group while a valid OpenAI OAuth token is active; the routed provider serves the completion while search calls execute server-side against the Codex search API (configurable timeout, max iterations, base URL, and chat output so results survive context compression) (see [Codex Web Search](#codex-web-search))
- **Guardrail pipelines** — configurable pre-call and post-call policy enforcement with PII redaction/re-injection, regex scanning, Presidio NLP, OpenAI Moderation, Lakera, semantic prompt guard, and custom HTTP providers; includes refusal detection with automatic failover (see [Guardrail Pipelines](#guardrail-pipelines))
- **Agent loop detection** — multi-signal confidence scorer detects repetitive agent behavior (tool-call repetition, content similarity, error cycling, response stagnation, token/cost velocity, context growth) and escalates through Warn → Throttle → Inject → Hard-Stop enforcement levels; per-virtual-key overrides, session admin API, and Prometheus histograms (see [Agent Loop Detection](#agent-loop-detection))
- **Virtual key management** — issue per-caller API keys (`vk_…`) with independent USD/token budgets, rate limits, model-access restrictions, and expiry; authenticate callers without sharing real provider keys (see [Virtual Key Management](#virtual-key-management))
- **Budget alerts & webhooks** — warn/exhausted threshold events for provider and virtual-key budgets (defaults 80%/100%, per-provider warn override), `budget.reset` recovery events, and a unified webhook system delivering Standard Webhooks-signed JSON with bounded retries, a delivery ledger, and a test-send control (see [Budget Alerts](#budget-alerts))
- **Cost reports** — billing-grade cost aggregation by day, provider, model, virtual key, or coding tool (`client_tool` / `client_tool_key`), with JSON/CSV export, explicit unpriced-usage counts, and a reconciliation endpoint that compares the request log ledger against provider and virtual-key spend stores; reports read durable SQLite state only, so numbers survive restarts (see [Cost Reports](#cost-reports))
- **Encrypted API key storage** — provider keys encrypted at rest with a machine-local master key
- **Assistants API** — full local OpenAI-compatible Assistants implementation (assistants, threads, messages, runs, run steps, files) backed by SQLite; multi-tenant with per-virtual-key isolation, resource quotas, and run execution through gateway routing (see [Assistants API](#assistants-api))
- **Active request tracking** — live in-flight request registry surfaces per-request phase (primary / retry / failover / cascade), target provider, elapsed time, and virtual key to the dashboard in real time
- **Admin panel & dashboard** — embedded web UIs for configuration, metrics, in-flight request view, and log viewing
- **Prometheus metrics** — `/metrics` endpoint for existing monitoring infrastructure
- **Request logging** — SQLite-based structured logging with configurable retention
- **TLS support** — optional HTTPS with certificate configuration
- **Windows system tray** — double-click desktop app with splash screen and tray menu
- **Structured output validation** — JSON Schema validation of model responses with automatic retry on schema violations, per-model-group policies, and Prometheus metrics (see [Structured Output Validation](#structured-output-validation))
- **Persistent memory store** — cross-session memory for Chat Completions, Responses, Anthropic and Gemini requests: four memory types (preference, fact, context, decision), per-virtual-key namespaces with project/agent scopes (no memory for keyless requests unless `anonymous_access: shared`), explicit trigger phrases plus optional routed LLM extraction with a bounded queue, best-effort sensitive-content screening (built-in categories, custom patterns, optional guardrail PII provider), bounded lexical retrieval with optional namespace-filtered Qdrant search, inactivity decay and capacity eviction. See the [Persistent Memory wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Persistent-Memory)
- **Token compression** — 8 compression engines (lite, standard, aggressive, ultra, RTK, tool_def, language_pack, perplexity) composed into named cumulative levels (lite, standard, aggressive, ultra, rtk, stacked), with hierarchical configuration, enforced protection rules, cache-aware downgrades, and Prometheus observability (see [Token Compression](#token-compression) and the [Token Compression wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Token-Compression))
- **Tool definition compression** — 12-stage pipeline for reducing token waste from large `tools` arrays: schema minification, description truncation, deduplication with `$ref`, frequency-based pruning, progressive disclosure with namespace grouping, semantic retrieval (TF-IDF + embeddings), canonical text rewriting, cache-aware placement, and adaptive feedback loop with auto-tuning; provider-aware, per-model-group overrides, zero overhead when disabled (see [Tool Definition Compression](#tool-definition-compression))
- **Hot config reload** — change settings through the admin UI without restarting
- **Dynamic request body limit** — configurable `max_request_size_mb` (default 10 MB) enforced per-request; adjustable via admin UI or hot-reload without restart, rejects oversized payloads with HTTP 413 before forwarding
- **Smart timeouts** — split TTFB / total timeouts with auto-detection of thinking models (o1, o3, DeepSeek-R1, Claude), plus a gateway-wide request deadline derived from the longest configured provider timeout that catches stalls no provider timeout covers (see [Global request deadline](#global-request-deadline))
- **Smart model routing** — complexity-aware tier selection (Fast / Balanced / Powerful) with heuristic, ML (ONNX), LLM, JEV / Laya (TypeSafe & Convai "System One" typed decision models), or composite classifiers; cascade escalation, online optimization, A/B testing, budget limits, semantic routing cache, and per-model-group overrides (see [Smart Model Routing](#smart-model-routing))
- **Prompt-cache-aware routing** — prefix-hash sticky provider selection, automatic Anthropic-style `cache_control` breakpoint injection and advancement, cached-token-aware cost sorting and billing, and per-provider cache hit-rate telemetry with OpenRouter session affinity (see [Prompt-Cache-Aware Routing](#prompt-cache-aware-routing))
- **Output caps** — optional per-virtual-key and per-model-group `max_output_tokens` ceiling (ceiling-only: clamps or injects, never raises); covers `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses`; changes apply on next request or via hot-reload (see [Output Caps](https://github.com/fdanobey/OBEY-api-gateway/wiki/Output-Caps))

## Quick Start

### Option 1: Download (Windows)

Grab the [latest release](https://github.com/fdanobey/OBEY-api-gateway/releases/latest) — either the installer (`.exe`) or portable zip. Double-click to run. The gateway starts on `http://localhost:8080` and opens the dashboard automatically on first launch.

### Option 2: Deploy to Railway

Click the button above to deploy directly from this repo. Railway picks up the included [`Dockerfile`](Dockerfile) and [`railway.toml`](railway.toml) automatically. Set your provider API keys (`OPENAI_API_KEY`, etc.) as environment variables in the Railway dashboard and you're live in under a minute.

> **Persist your keys on Railway:** attach a Railway Volume mounted at `/data` (the image's `AI_GATEWAY_DATA_DIR`). Railway's container filesystem is ephemeral, so without a volume the encryption master key is regenerated on every redeploy and previously saved `api_key_encrypted` values can no longer be decrypted. Alternatively, supply keys via plain environment variables (`OPENAI_API_KEY`, etc.), which never touch the encrypted store.

### Option 3: Docker

```bash
# Build the image
docker build -t obey-api-gateway .

# Run with config and env vars
docker run -d \
  -p 8080:8080 \
  -e OPENAI_API_KEY=sk-... \
  -v $(pwd)/config.yaml:/app/config.yaml \
  -v ai-gateway-data:/data \
  -v ai-gateway-models:/app/models \
  obey-api-gateway --config /app/config.yaml
```

> **Persist keys and ONNX assets:** `/data` stores the encryption master key; `/app/models` stores the optional Perplexity model/runtime downloaded from Admin → Compression. Mount both named volumes as shown so keys and the roughly 350 MB ONNX bundle survive container replacement. The gateway process must be able to write `/app/models`; a read-only bind mount produces an actionable install error.

#### Updating (Docker)

To update to the latest version:

```bash
# Pull latest source and rebuild
git pull origin master
docker build -t obey-api-gateway .

# Stop and remove the old container (data volume is preserved)
docker stop obey-api-gateway && docker rm obey-api-gateway

# Start with the new image
docker run -d --name obey-api-gateway \
  -p 8080:8080 \
  -e OPENAI_API_KEY=sk-... \
  -v $(pwd)/config.yaml:/app/config.yaml \
  -v ai-gateway-data:/data \
  -v ai-gateway-models:/app/models \
  obey-api-gateway --config /app/config.yaml
```

If you're using Docker Compose:

```yaml
# docker-compose.yml
services:
  obey-api-gateway:
    build: .
    ports:
      - "8080:8080"
    volumes:
      - ./config.yaml:/app/config.yaml
      - ai-gateway-data:/data
      - ai-gateway-models:/app/models
    environment:
      - OPENAI_API_KEY=sk-...

volumes:
  ai-gateway-data:
  ai-gateway-models:
```

```bash
# Update with Compose
git pull origin master
docker compose up -d --build
```

> **Note:** Encrypted keys persist in `ai-gateway-data`; downloaded ONNX assets persist in `ai-gateway-models`. Never remove either volume unless you intend to reset that data.

### Option 4: Build from Source

```bash
# Clone
git clone https://github.com/fdanobey/OBEY-api-gateway.git
cd OBEY-api-gateway

# Build (headless)
cargo build --release -p ai-gateway

# Build with Windows tray support
cargo build --release -p ai-gateway --features tray

# Run
./target/release/ai-gateway --config ./config.yaml
```

### Point Your App at the Gateway

```bash
# Any OpenAI-compatible SDK or tool
export OPENAI_API_BASE=http://localhost:8080/v1
```

```python
# Python example
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused")
response = client.chat.completions.create(
    model="gpt-4-group",  # Use your model group name
    messages=[{"role": "user", "content": "Hello!"}]
)
```

## Configuration

Config file is resolved in this order:

1. `--config` CLI flag
2. `CONFIG_PATH` environment variable
3. `./config.yaml` in working directory

If no config exists on first run, a default is created automatically. See [`config.example.yaml`](crates/ai-gateway/config.example.yaml) for the full reference.

### Minimal Example

```yaml
server:
  host: "0.0.0.0"
  port: 8080
  request_timeout_seconds: 30         # One input to the global deadline, not a literal cap — see Global request deadline
  max_request_size_mb: 10             # Dynamic body limit (hot-reloadable)

providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"       # Env var name, not the key itself
    timeout_seconds: 30                 # Legacy: used as total_timeout if split fields omitted
    # ttfb_timeout_seconds: 30          # Time-to-first-byte (default: 30s, thinking models: 120s)
    # total_timeout_seconds: 300        # Total round-trip  (default: 300s, thinking models: 600s)

  - name: "ollama"
    type: "ollama"
    base_url: "http://localhost:11434"
    timeout_seconds: 120

model_groups:
  - name: "gpt-4-group"
    models:
      - provider: "openai"
        model: "gpt-4"
        priority: 1                     # Lower = higher priority
      - provider: "ollama"
        model: "llama3"
        priority: 2                     # Fallback
```

### Provider Types

| Type | Provider | Notes |
|------|----------|-------|
| `openai` | OpenAI, Nano-GPT, any OpenAI-compatible API | Generic OpenAI protocol |
| `ollama` | Ollama | Local models, no API key needed |
| `bedrock` | AWS Bedrock | API key or AWS SDK auth ([details below](#bedrock-authentication)) |
| `groq` | Groq | |
| `together` | Together AI | |
| `nvidia_nim` | NVIDIA NIM | |
| `vllm` | vLLM | Self-hosted inference |
| `lmstudio` | LM Studio | Local models |

### API Key Management

Provider keys can be configured four ways:

1. **Environment variable reference** — set `api_key_env: "OPENAI_API_KEY"` and export the env var
2. **Admin UI** — enter keys through the web interface; they're encrypted automatically
3. **Encrypted in config** — stored as `api_key_encrypted: "enc-v1:<nonce>:<ciphertext>"`
4. **OAuth login** — for OpenAI providers, authenticate via browser sign-in (see below)

The master encryption key is stored outside the config file in your platform's secure directory (e.g. `%APPDATA%\ai-gateway\master.key` on Windows).

### OpenAI OAuth Login

Instead of manually creating and managing OpenAI API keys, you can authenticate with your ChatGPT Plus/Pro subscription via browser-based OAuth:

```yaml
providers:
  - name: "openai-oauth"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    auth_method: "oauth"              # Use OAuth instead of api_key_env
```

Trigger the login flow via the admin API:

```bash
# Initiate browser-based login
curl -X POST http://localhost:8080/admin/oauth/openai/login

# Check session status
curl http://localhost:8080/admin/oauth/openai/status

# Logout (clear stored tokens)
curl -X POST http://localhost:8080/admin/oauth/openai/logout
```

The gateway handles the full token lifecycle automatically:
- Opens your default browser to OpenAI's authorization page
- Receives the callback on a local loopback server
- Exchanges the authorization code for tokens (PKCE + S256)
- Encrypts and persists tokens to disk (survives restarts)
- Refreshes the access token in the background before expiry
- Falls back to the next provider if the OAuth session expires

**Security:** Tokens are encrypted at rest with AES-256-GCM, the callback server binds exclusively to `127.0.0.1`, and token values are never logged at any level.

Requests routed through an OAuth provider are translated to the ChatGPT Codex backend, which supplies its own system prompt. Set `codex_instructions_url` at the top level of the config to fetch that prompt from somewhere other than the built-in default (also editable in the admin panel).

### Codex Web Search

While a valid OpenAI OAuth token is active, the gateway injects `codex_search` and `codex_web` tool definitions into requests routed to **any** provider. The serving model does not have to be the Codex backend: when the model calls one of those tools, the gateway executes it server-side against the Codex search endpoint using the OAuth token, appends the result to the conversation, and resubmits — so the client only ever sees the model's real answer, never a tool it cannot run.

```yaml
codex_search:
  enabled: true            # Default: on whenever a valid OAuth token is available
  output_to_chat: true     # Append results to assistant content (default: true)
  base_url: "https://chatgpt.com/backend-api/codex/alpha/search"
  timeout_seconds: 15      # Per search HTTP call, 1–120 (default: 15)
  max_iterations: 5        # Max search→resubmit round trips, 1–20 (default: 5)
```

Every field is editable in the admin panel under the Codex settings, and all are optional — omitting the `codex_search` section entirely leaves the feature enabled whenever a token exists.

Behavior worth knowing:

- **Streaming requests are served buffered while search is active.** Tool calls cannot be intercepted mid-relay, and without interception the model never gets the search result. The client still receives a normal SSE stream (keep-alive holds the connection during the loop), it just isn't a true pass-through.
- **`output_to_chat` guards against context compression.** Results live in the assistant message content, not only in tool-call metadata, so downstream compression cannot strip the fact that a search already ran. Set it to `false` if you want results only in the `codex_search_tool_results` response field.
- **Two independent limits bound the loop.** `max_iterations` caps the *number* of model round trips; a wall-clock budget caps their total *duration*. The budget is derived from the same ceiling as the [global request deadline](#global-request-deadline), because from the client's point of view the whole loop is one request. When the budget is spent the gateway returns the current turn rather than starting another round trip. Note that on streaming requests the global deadline middleware does not cover this work, which is exactly why the loop carries its own budget.
- **Gateway tool calls never reach the client.** They are stripped on every exit path, including when the OAuth token expires mid-request. A client that received `codex_search` could not execute it or answer it, and would stall with no error.

### Bedrock Authentication

AWS Bedrock supports two modes:

```yaml
# Mode 1: API key (Bedrock Mantle endpoint)
- name: "bedrock-api-key"
  type: "bedrock"
  region: "us-east-1"
  api_key_env: "AWS_BEARER_TOKEN_BEDROCK"

# Mode 2: AWS SDK credentials (env vars, shared credentials, IAM role)
- name: "bedrock-sdk"
  type: "bedrock"
  region: "us-east-1"
```

Bedrock-specific options:

| Field | Default | Description |
|-------|---------|-------------|
| `cross_region_inference` | `false` | Prefix model IDs with region group (e.g. `us.`) for cross-region routing |
| `global_inference_profile` | `false` | Let AWS auto-select the optimal region |
| `prompt_caching` | `false` | Enable prompt caching (Claude 3.5+ models) |
| `custom_vpc_endpoint` | `false` | Use `base_url` as-is instead of auto-generating the Mantle endpoint |
| `reasoning` | `true` | Enable extended thinking for supported models |

> **Claude Fable 5 prerequisite:** Before you can invoke Claude Fable 5 through Bedrock, you must opt into data sharing via the AWS Data Retention API by enabling `provider_data_share` on your account. There is no console UI for this at launch — it must be done programmatically (e.g. via the AWS CLI or SDK). This is a one-time, account-level setting; once enabled, the model works through the gateway like any other Bedrock model with no router-side changes needed.

### Free Tier Stacking

The gateway can stack zero-cost inference tiers from five providers behind ordinary `openai`-type entries, selected with `free_tier_preset`. Only Kilo (`kilo`) and OrcaRouter (`orca-router`) offer OAuth — an RFC 8628 device login started from the admin panel; Kilo registers the installation via RFC 7591 dynamic client registration and rotates refresh tokens (scope `kilo-gateway:inference`), while OrcaRouter's device flow mints a long-lived `sk-orca-...` API key that does not expire. Cloudflare Workers AI (`cloudflare-workers-ai`), BazaarLink (`bazaarlink`), and Kado (`kado`) have no OAuth: you paste a dashboard-issued API token into the preset card, the gateway validates it server-side (a probe of the provider's `/models` endpoint) before saving, and it is stored through the existing encrypted `api_key_encrypted` mechanism.

```yaml
providers:
- name: "kilo-free"
  type: "openai"
  free_tier_preset: "kilo" # OAuth: sign in from the admin panel

- name: "cf-workers-free"
  type: "openai"
  free_tier_preset: "cloudflare-workers-ai"
  base_url: "https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1" # required: account-scoped, no default
  api_key_env: "CF_API_TOKEN"
```

Default base URLs are applied automatically when `base_url` is unset for `kilo`, `orca-router`, `bazaarlink`, and `kado`; Cloudflare Workers AI requires the account-scoped `base_url` shown above. Free models are discovered automatically (catalog fetch every 24 h, filtered per preset) and appear in `/v1/models` tagged with their provider — there are no hard-coded fallback lists. Quota rejections (HTTP 429, Kilo `rate_limit_exceeded`/`account_quota`, OrcaRouter `free_rate_limited`) cool the preset down — `Retry-After` honored, else 60 s — and fail over without tripping circuit breakers; "Stack free tiers" in the admin panel builds an ordinary `free-tier-stack` model group from your authenticated presets (needs at least two). Quota state on the cards is last-known and reactive only — these providers emit no rate-limit headers, so the gateway shows no numbers it did not observe. Read the data-handling caveats before routing traffic: Kilo free models may train on prompts (NVIDIA trial terms), Kado injects a non-removable sponsor string server-side, and BazaarLink injects an advertising header (shown on the admin cards).

Full setup for each preset, validation rules, admin API reference, and troubleshooting: see the [Free Tier Stacking wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Free-Tier-Stacking).

### Response Caching

The gateway runs a two-tier response cache for chat completions. Both tiers cache the same key space, so a single entry serves streaming and non-streaming callers.

| Tier | Backend | Default | Catches |
|------|---------|---------|---------|
| 1 — Exact | In-memory `DashMap`, SHA-256 keyed | **Enabled** | Byte-identical retries, agent loops, dedup |
| 2 — Semantic | Qdrant + embedding provider | Disabled | Paraphrased / near-identical prompts |

**Eligibility (both tiers):** `temperature ≤ temperature_threshold` (default `0.15`) **and** `n == 1`. Higher temperatures imply non-determinism and are skipped to avoid replaying randomized output.

**Key fields:** `model`, full `messages`, `tools`, `tool_choice`, `response_format`, `top_p`, `frequency_penalty`, `presence_penalty`, `stop`, `seed`, `n`, `max_tokens`. The `stream` flag and per-request transport metadata (`user`, request-id, trace-id) are intentionally excluded.

**Write-side filter:** responses with `tool_calls`, `finish_reason: length`, or `finish_reason: content_filter` are never stored, regardless of eligibility.

```yaml
# Tier 1 — exact-match in-memory cache (defaults shown; section optional)
exact_cache:
  enabled: true
  max_entries: 5000           # oldest-first eviction above this
  ttl_seconds: 3600
  temperature_threshold: 0.15

# Tier 2 — semantic cache (optional, requires Qdrant)
# semantic_cache:
#   enabled: true
#   qdrant_url: "http://localhost:6334"     # gRPC port, not 6333
#   collection_name: "ai_gateway_cache"
#   similarity_threshold: 0.95
#   embedding_provider: "openai"            # must match a provider name above
#   embedding_model: "text-embedding-3-small"
#   ttl_seconds: 3600
#   max_cache_size: 10000
```

The dashboard's **Cache Hit Rate** card stays at `N/A` until the first eligible request is observed, then switches to a percentage. To force traffic through the cache, send the same request twice with `temperature: 0` (or omit it).

### Prompt-Cache-Aware Routing

Beyond the response cache above, the gateway is aware of **upstream provider prompt caching** (Anthropic `cache_control`, OpenAI cached-token discounting, OpenRouter session affinity) and routes to keep that KV-cache state warm. Disabled by default — an absent `cache_aware_routing` section is a no-op and existing behavior is unchanged.

- **Prefix-hash sticky routing** — a deterministic hash of the conversation prefix (model + tools + system + all messages except the newest user turn) maps to the provider that last served it. Subsequent turns with the same prefix are promoted to the head of the candidate list while still respecting circuit-breaker, cooldown, and rate-limit gates. An unhealthy sticky provider falls through to normal priority/cost/latency routing; the affinity entry survives and resumes when the provider recovers. Entries TTL-evict (lazy on lookup, plus a 60s background sweep) and are cleared on config hot-reload.
- **Automatic `cache_control` breakpoint injection** — for provider models declared `cache_support: { type: explicit, max_breakpoints: 1–4 }`, the gateway strips any client-supplied markers, then places `cache_control: {"type":"ephemeral"}` breakpoints on up to `max_breakpoints - 1` blocks (priority: last tool definition → system prompt) and advances the oldest marker onto the newest cacheable turn when the prior turn reported cache creation. Only runs when the feature is enabled and the block exceeds `cache_min_tokens` (model override or `default_cache_min_tokens`) plus a 10% safety margin. `Automatic` and unset providers are never modified.
- **Cached-token-aware cost math** — routing sort and recorded cost use cache-read and cache-creation pricing. With `cost_sort_hit_rate > 0`, the comparator weights input cost as `(read_price × h) + (write_price × (1 − h))`; `h = 0` is bit-identical to the previous base-price ordering. Recorded cost splits `prompt_tokens` into uncached / read / creation, parsing both Anthropic (`cache_read_input_tokens`, `cache_creation_input_tokens`) and OpenAI (`prompt_tokens_details.cached_tokens`) usage shapes.
- **Telemetry** — per-provider cache read/creation tokens, effective savings (cents vs the uncached baseline), and a running hit rate are exposed in the dashboard provider table and the metrics snapshot. The SQLite `requests` log gains `cache_read_tokens`, `cache_creation_tokens`, `cache_savings_cents`, and `prefix_hash` columns (auto-migrated).

```yaml
cache_aware_routing:
  enabled: true
  stickiness_ttl_seconds: 300   # 0 disables stickiness only
  default_cache_min_tokens: 1024
  cost_sort_hit_rate: 0.8        # 0.0 keeps cost sorting identical to uncached

# Per provider model (model_groups[].models[]):
#   cost_per_million_cache_read_input_tokens: 0.30       # None → base input price
#   cost_per_million_cache_creation_input_tokens: 3.75   # None → base input price
#   cache_min_tokens: 1024                              # None → default above
#   cache_support: { type: automatic }                   # OpenAI-style; never inject markers
#   cache_support: { type: explicit, max_breakpoints: 4 }  # Anthropic-style
```

For OpenRouter (or any `provider_type: openrouter` provider), the gateway derives a deterministic `session_id` from the prefix hash (`obey-<hex>`) so intermediary stickiness aligns with gateway stickiness. Every field above is editable in the embedded admin panel's provider-model card and global Routing Settings page.

### Streaming Reliability

When a client requests `stream: true`, the gateway improves perceived reliability for slow/thinking models and flaky upstreams:

- **Early synthetic event** — emits a `role: assistant` SSE chunk within ~500ms so clients don't idle-timeout while the model "thinks" (skipped on cache hits).
- **Configurable keep-alive** — periodic SSE comments keep client connections from timing out during long generations.
- **True streaming pass-through** — for OpenAI-compatible providers, upstream SSE chunks are relayed in real time; providers needing response transformation (Bedrock, XML-tool rewrite, Kimi/Nano-GPT token sanitization) and Codex OAuth providers automatically fall back to buffer-and-replay.
- **Graceful error frames** — TTFB / total / inter-chunk timeouts and mid-stream failures are surfaced as `{"error":{...}}` SSE events followed by `[DONE]`, never a silent disconnect.
- **Mid-stream failover** — if a provider fails *before* any content reaches the client, the gateway transparently retries the next provider (no duplicate role event); after content has been sent it emits an error and closes.
- **Truncation retry** — a `finish_reason: "length"` response that stops well short of the requested `max_tokens` is treated as a truncation and retried on the next provider; if every provider truncates, the longest partial is returned.
- **Reasoning progress relay** — while a buffered dispatch waits for the upstream response, thinking-only deltas are forwarded to the client as SSE chunks so streaming clients with aggressive first-token timeouts (e.g. Kilo Code's 300s hardcoded limit) don't abort. Content, tool calls, and usage are held back until the final response, which omits already-relayed reasoning (no double-emit). See [ADR 0003](docs/adr/0003-buffered-reasoning-progress-relay.md); disable `relay_reasoning_progress` if a client rejects mid-stream reasoning frames.

All fields are optional with safe defaults, so existing configs keep working unchanged:

```yaml
streaming:
  emit_early_event: true            # synthetic role:assistant chunk before upstream responds
  keepalive_interval_seconds: 5     # 0–60; 0 disables (axum default)
  passthrough_enabled: true         # true SSE relay for capable providers
  chunk_timeout_seconds: 60         # max gap between SSE chunks (min 5)
  retry_on_truncation: true         # failover on suspicious finish_reason=length
  relay_reasoning_progress: true    # forward reasoning-only deltas during buffered dispatch (default true)
```

### Timeout Configuration

Timeouts are split into two phases for clarity:

| Field | Default (standard) | Default (thinking models) | Description |
|-------|-------------------|--------------------------|-------------|
| `ttfb_timeout_seconds` | 30s | 120s | Time-to-first-byte — how long to wait for the provider to start responding |
| `total_timeout_seconds` | 300s | 600s | Total round-trip — ceiling for the entire request including body transfer |
| `timeout_seconds` | 30s | 30s | Legacy field — used as `total_timeout_seconds` when split fields are omitted |

Thinking models (o1, o3, DeepSeek-R1, QwQ, Claude 3.5 Sonnet v2+, Claude Opus/4+) are detected automatically and get higher defaults. You can override per-provider:

```yaml
providers:
  - name: "openai"
    type: "openai"
    base_url: "https://api.openai.com/v1"
    api_key_env: "OPENAI_API_KEY"
    ttfb_timeout_seconds: 60        # Wait up to 60s for first byte
    total_timeout_seconds: 600      # Allow up to 10 min total
```

When a timeout fires, the error response tells the user exactly which timeout was hit and which config field to adjust.

#### Global request deadline

Above the per-provider timeouts sits a single gateway-wide ceiling that catches work no provider timeout covers — concurrency-slot queue waits, and guardrail or OAuth HTTP calls made without their own timeout. Those are what turn a stall into a permanent hang.

The ceiling is **derived, not taken literally** from `server.request_timeout_seconds`:

```text
ceiling = max(server.request_timeout_seconds,
              longest provider total_timeout_seconds + 60s grace)
```

The maximum is deliberate. `server.request_timeout_seconds` defaults to 30s while provider `total_timeout_seconds` values routinely run into the hundreds, so enforcing the server value literally would abort requests the provider configuration explicitly permits. Set `server.request_timeout_seconds` higher than that derived value when you want a stricter cap.

Exceeding the ceiling returns HTTP 504 with `"code": "gateway_timeout"` and names both fields in the message. The deadline bounds how long a handler may take to *produce a response*, not the lifetime of a streaming body — SSE relays keep streaming afterwards under their own inter-chunk and total limits, while buffered requests are bounded end to end.

Both this deadline and `max_request_size_mb` are read per request from a lock-free atomic snapshot rather than the config lock, so a queued hot-reload writer can never block liveness endpoints like `/health` and `/ping`. Hot-reload republishes the snapshot.

#### Provider concurrency slots

Each provider allows `max_connections` requests in flight at once (default 100). A slot is held for the whole upstream call, including the full duration of a streaming relay, so a provider with a small `max_connections` and a large `total_timeout_seconds` can stay saturated for a long time.

Waiting for a slot is bounded by that provider's effective `total_timeout_seconds`: if a slot cannot be obtained within the time the provider is allowed to spend on an entire request, waiting longer cannot produce a useful response. Requests that cannot get a slot in that window return **HTTP 503** naming the provider, the wait, and the current `max_connections`, rather than queueing indefinitely with no response.

```yaml
providers:
  - name: "ollama"
    type: "ollama"
    base_url: "http://localhost:11434"
    max_connections: 2              # only 2 concurrent requests; a 3rd waits, then 503s
    total_timeout_seconds: 800      # also the maximum slot wait
```

If you see these 503s, raise `max_connections` for that provider, lower its `total_timeout_seconds`, or reduce concurrent load. Diagnostic tip: when `/ping` answers promptly but `/v1/*` requests stall, the bottleneck is provider slots or upstream latency rather than the gateway itself.

### Retry & Circuit Breaker

Two independent mechanisms. **Retry** re-attempts the *same* provider inline; **failover** moves to the next provider in the group; the **circuit breaker** takes a provider out of rotation after repeated failures so it stops being tried at all.

```yaml
retry:
  max_retries_per_provider: 1        # Inline same-provider retries (default: 1)
  backoff_sequence_seconds: [1, 2, 4] # Waits between those retries
  jitter_enabled: true               # Randomize backoff to avoid thundering herds
  upstream_retry_after_max_wait_ms: 0 # Bounded primary 429 wait; 0 = off, max 60000, 15000 recommended

circuit_breaker:
  failure_threshold: 3               # Consecutive failures before opening (default: 3)
  backoff_sequence_seconds: [5, 10, 20, 40, 300]  # Escalating open durations
  success_threshold: 1               # Successes in half-open before closing (default: 1)
```

Notes:

- The breaker is keyed per `provider:model`, not per provider, so one failing model does not sideline a provider's other models.
- `backoff_sequence_seconds` escalates with each successive open, ending at 300s — a provider that keeps failing is retried every 5 minutes rather than hammered.
- **All breakers reset on config hot-reload** (`POST /admin/config/reload`), which is the fastest way to clear a stuck provider without a restart.
- **Retry classification is unified** across the buffered and streaming pass-through stacks: timeout-class errors (TTFB/total/chunk timeout, upstream 504/524), 429, 503, and other 4xx fail over immediately without a same-provider retry; 500/501/502/5xx, 408, and network/body-read errors retry the same provider up to `max_retries_per_provider` — identically in both stacks.
- **Backoff jitter is uniformly randomized** within ±`jitter_ratio` of each sequence value using a real RNG; with jitter disabled (ratio 0), the exact sequence values apply.
- **Retry budget (zero-config):** concurrent same-provider retries per provider are capped at max(3, 20% of active requests). When exhausted, the gateway fails over immediately and records a `retry_budget_exhausted` attempt row. First attempts are never delayed.
- **Deadline cap:** retries whose backoff would exceed the request's effective deadline are not scheduled — the request fails over (or returns) instead.
- **`x-obey-attempt-count`** appears on every response (buffered and streaming, success or failure): total attempt rows in the request ledger, including recorded skips (`circuit_open_skip`, `rate_limit_skip`, `retry_budget_exhausted`, `rate_limit_wait`). No-failover requests report 1; exact- and semantic-cache hits report 0 (no upstream dispatch occurs); on streaming responses whose headers commit before dispatch completes, it is the best-known count at header time.
- **Sticky cache re-pin:** when failover moves a request to a new provider, a sticky prompt-cache entry re-pins to the successful provider (prefix hash and TTL preserved), with a debug log and the `obey_api_sticky_repins_total` metric in `/metrics`.
- `upstream_retry_after_max_wait_ms` bounds the one-shot primary wait when the primary returns 429 with a parseable Retry-After hint (see [Rate Limit Handling](#rate-limit-handling)); non-primary 429s, over-budget waits, a second 429, or a 0 hint keep the existing cooldown + failover behavior.
- Streaming pass-through gets exactly one attempt per provider: a live SSE relay cannot be safely retried inline once bytes have arrived, so failover advances to the next provider instead. The buffered fallback still honors `max_retries_per_provider`.
- Rate-limit cooldowns are separate from breaker backoff and are documented under [How Routing Works](#how-routing-works).

### CORS

Disabled by default — when enabled with an empty origin list, the gateway emits **no CORS headers at all**. Enable it when browsers call the gateway directly:

```yaml
cors:
  enabled: true
  allowed_origins: ["https://app.example.com"] # Explicit origins required
  allowed_methods: ["GET", "POST", "OPTIONS"]
  allowed_headers: ["Content-Type", "Authorization"]
```

> **Migration note (wildcard CORS):** the default is no CORS headers. Earlier releases defaulted `allowed_origins` to `["*"]`, which meant any website could read gateway responses from a user's browser. If you relied on that, list your explicit origins as shown above. Wildcard origins combined with `Authorization` header exposure or `allow_credentials` are now rejected at config validation with an actionable error.

Since the gateway holds your provider keys, keep an explicit origin allowlist before exposing it beyond localhost, and prefer [virtual keys](#virtual-key-management) over your real provider keys for browser-facing traffic.

### Environment Variables

| Variable | Purpose |
|----------|---------|
| `CONFIG_PATH` | Override config file location |
| `AI_GATEWAY_DATA_DIR` | Override the secrets/master-key directory (recommended for Docker; mount a volume so encrypted keys persist) |
| `OPENAI_API_KEY` | Provider API key (name matches `api_key_env` in config) |
| `ADMIN_USERNAME` | Admin panel username |
| `ADMIN_PASSWORD` | Admin panel password |
| `RUST_LOG` | Tracing filter (`info`, `debug`, `ai_gateway=trace`) |

## Token Compression

Token compression is opt-in and defaults to disabled. When enabled, the gateway can transparently compress request payloads before forwarding to providers, reducing token consumption and costs—especially for applications with large conversation histories or repetitive content.

The system ships with 8 compression engines, each tuned for different content types and use cases. Named levels (lite, standard, aggressive, ultra, rtk, stacked) are not engines themselves: each resolves to a fixed, cumulative engine chain. `tool_def`, `language_pack`, and `perplexity` are standalone engines that can only be composed via custom pipelines.

| Engine | Use Case | Trade-off |
|--------|----------|-----------|
| lite | Minimal compression; drops byte-identical unnamed duplicate system messages, best for single-turn requests | Lowest compression ratio; preserves readability |
| standard | Balanced compression; default for multi-turn conversations | Good compression + retention of meaning |
| aggressive | High compression; removes structure and whitespace | Medium compression ratio; may lose formatting context |
| ultra | Maximum compression; removes all non-essential tokens | High compression; risky for complex logic/code |
| rtk | Round-trip-knowledge; preserves semantic meaning for cached responses | High compression with semantic safety |
| tool_def | Optimized for tool/function definitions | Compresses JSON schemas and callable signatures |
| language_pack | Language-aware compression; detects dominant language | Respects linguistic boundaries |
| perplexity | Perplexity-model optimized; high compression for long-context requests | Tailored for perplexity models |

### Compression Levels

Named levels resolve to fixed engine chains; each level runs every engine in the level below it first (cumulative):

| Level | Engine Chain |
|-------|--------------|
| `none` | No compression |
| `lite` | lite |
| `standard` | lite, standard |
| `aggressive` | lite, standard, aggressive |
| `ultra` | lite, standard, aggressive, ultra |
| `rtk` | rtk |
| `stacked` | rtk, standard |

Savings percentages are workload-dependent and not verified by a benchmark; measure with your own traffic.

Because the chains are cumulative, a higher level inherits every lossy behavior of the levels below it: `standard` and above include `lite`'s tool-result truncation and duplicate-system dropping, and `ultra` additionally includes the `aggressive` tool-result digest. Each lossy transform stays gated by the protection rules described below.

### Lossy transforms and protection rules

Protection rules are enforced. Two engine transforms are lossy and are gated by the active rule set:

- `ultra` may thin large fenced code blocks only when `code_blocks` is absent from `protection_rules`. Blocks with at least `ultra_code_block_line_threshold` content lines (default 50, minimum 20) keep their first and last lines; the interior is replaced with a placeholder.
- `aggressive` may replace a large plain-text tool result with a digest only when `structured_tool_output` is absent from `protection_rules`. Results above `aggressive_tool_result_digest_tokens` tokens (default 500, must be greater than 0) are digested.

Disabling a rule (omit it from YAML or uncheck it in the admin UI) turns the matching protection off for subsequent requests; hot reload applies the change without a restart. An empty `protection_rules` list disables all protection and logs a warning at config load.

### Configuration

```yaml
compression:
  enabled: false # Enable compression globally (default: false)
  default_level: lite # Default compression level (default: lite)
  auto_threshold_tokens: 0 # Auto-trigger threshold; 0 = disabled (default: 0)
  caveman_output: false # Collapse output to extreme brevity (default: false)
  compress_tool_definitions: false # Compress tool/function definitions (default: false)
  language: en # Language for language_pack engine (default: en)
  language_packs_dir: ./language_packs # Directory for language pack files
  time_budget_ms: # Per-level time budgets in milliseconds
    lite: 500
    standard: 500
    aggressive: 2000
    ultra: 2000
    rtk: 2000
    stacked: 2000
  # ultra_code_block_line_threshold: 50 # Min content lines before ultra may thin a code block (min 20; only when code_blocks is not protected)
  # aggressive_tool_result_digest_tokens: 500 # Token count before aggressive may digest a tool result (> 0; only when structured_tool_output is not protected)
  protection_rules: # Content patterns never compressed; rules are enforced, omit a rule to disable its protection
    - code_blocks
    - urls
    - file_paths
    - json_structures
    - identifiers
    - math_expressions
    - tool_definitions
    - structured_tool_output
  precompressed_contexts: [] # Pre-compressed file mappings
  rtk:
    grouping_strategy: balanced # aggressive | balanced | conservative
  perplexity:
    enabled: false # Requires an ONNX perplexity scorer model
    redundancy_threshold: 0.5
    compression_ratio_target: 5
    model_path: ./models/perplexity_scorer.onnx
  custom_pipelines: {} # Named custom engine chains
```

Provider and model-group compression blocks override these defaults field-by-field. Setting level: none on a provider or model group explicitly disables compression for that scope.

When a level's time budget expires, the pipeline stops starting engines and keeps the output of the last completed engine (the partial result), with `timed_out: true` in the compression stats record. If the budget expires before any engine completes, the original payload is forwarded unchanged.

### Custom Pipelines

Administrators can define named custom pipelines that chain any combination of the 8 engines in a specified order:

```yaml
compression:
  custom_pipelines:
    terminal_then_prose:
      engines: [rtk, standard, lite]
```

Callers select a custom pipeline by name via the x-compression-pipeline request header.

### Cache-Aware Downgrade

When a provider supports prompt caching (e.g., Anthropic Claude) and a request contains cache_control markers, the gateway automatically preserves the cached prefix byte-for-byte. Aggressive, ultra, RTK, and stacked levels are downgraded to none for the protected prefix while still compressing the suffix, ensuring cache hits are not invalidated.

### Observability

Compression execution is fully observable via Prometheus metrics:

| Metric | Type | Description |
|--------|------|-------------|
| obey_compression_tokens_saved_total | counter | Total tokens saved by compression operations (by level and provider) |
| obey_compression_ratio | histogram | Compressed token ratio (compressed / original; 1.0 when original is zero) |
| obey_compression_duration_seconds | histogram | Compression operation duration in seconds |

For detailed compression implementation, configuration examples, and performance tuning, see the [Token Compression wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Token-Compression) and the compression source directory.

## Tool Definition Compression

When MCP servers or agentic frameworks provide 50–200+ tool definitions per request, the `tools` array alone can consume 10,000–50,000 tokens. Tool Definition Compression is a dedicated Tower middleware that intercepts the `tools` field and applies a 12-stage pipeline to reduce its token footprint without degrading model tool-calling accuracy.

The middleware is **opt-in** (disabled by default, zero per-request overhead when off) and sits after guardrails but before provider dispatch.

### Compression Stages (fixed order)

| # | Stage | Level | Description |
|---|-------|-------|-------------|
| 1 | Schema Minifier | All | Remove `title`, `additionalProperties: false`, empty descriptions; collapse single-element `anyOf`/`oneOf`; nullable union simplification |
| 2 | Description Truncator | Low+ | Example removal (Low), first-sentence extraction (Medium), full removal (High), large enum replacement (Max) |
| 3 | Schema Deduplicator | Medium+ | Replace duplicate parameter schemas across tools with `$ref` / `$defs` references |
| 4 | Tool Pruner | Max | Remove tools with zero calls after `min_requests` threshold; respects `always_include` globs |
| 5 | Progressive Disclosure | High+ | Replace full schemas with minimal name+description listing; synthetic `get_tool_schema` tool for on-demand retrieval |
| 6 | Namespace Grouper | High+ | Cluster tools by prefix, emit namespace summaries with `get_tools_in_namespace` drill-down |
| 7 | Semantic Retriever | Config | TF-IDF/BM25 (or embedding) hybrid scoring; keep top-K tools relevant to user message; defer the rest |
| 8 | Description Compressor | Config | TF-IDF token-importance scoring; remove parameter-redundant tokens from descriptions |
| 9 | Canonical Rewriter | Max | Convert JSON Schema to compact `tool: / desc: / params:` text format for supported models |
| 10 | Cache Placement | High+ | Reorder stable tools before new/modified tools for prefix cache hits |
| 11 | Feedback Loop | Always | Rolling-window error detection; auto-reduces compression level on quality regression |
| 12 | Auto-Tuner | Always | Model tier detection (glob patterns → Low/Medium/High); prompt cache skip when all hashes match |

### Configuration

```yaml
tool_compression:
  enabled: false                      # Zero overhead when disabled (default)
  level: medium                       # low | medium | high | max
  progressive_disclosure: false       # Enable two-tier listing with get_tool_schema
  cache_placement: true               # Reorder for prefix cache hits
  deduplication: true                 # $ref dedup for identical schemas

  pruning:
    enabled: false
    min_requests: 5                   # Session requests before pruning activates
    always_include: ["github_*"]      # Glob patterns never pruned

  minification:
    remove_titles: true
    collapse_single_unions: true
    remove_additional_properties: true
    remove_empty_descriptions: true

  description_truncation:
    tool_level: first_sentence        # none | first_sentence | remove
    parameter_level: remove           # none | remove
    remove_examples: true
    min_preserve_length: 20

  semantic_retrieval:
    enabled: false
    top_k: 20
    similarity_threshold: 0.3
    frequency_weight: 0.3

  canonical_rewriting:
    enabled: false
    allowed_models: ["gpt-4*", "claude-3*"]

  feedback_loop:
    enabled: true
    error_threshold: 0.10
    recovery_window: 50
    rolling_window: 100

  auto_tuning:
    enabled: true
    model_tiers:
      "gpt-4o*": 1                    # Tier 1 → Low compression
      "gpt-4*": 2                     # Tier 2 → Medium
      "gpt-3.5*": 3                   # Tier 3 → High

  namespace_grouping:
    enabled: false
    min_tools_for_grouping: 10

  precomputed_descriptions:
    enabled: false
    method: tfidf                      # tfidf | manual | model

  # Per-model-group overrides
  model_group_overrides:
    coding-group:
      level: high
      progressive_disclosure: true
```

### Request Headers

| Header | Description |
|--------|-------------|
| `X-Tool-Compression-Disable: true` | Bypass compression for this request |
| `X-Tool-Compression-Level: <level>` | Override compression level (none/low/medium/high/max) |

### Response Headers

| Header | Description |
|--------|-------------|
| `X-Tool-Compression-Level` | Effective compression level applied |
| `X-Tool-Compression-Ratio` | Reduction ratio (e.g., `0.65` = 65% reduction) |
| `X-Tool-Compression-Tokens-Saved` | Estimated tokens saved |

### Admin API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/admin/tool-compression/feedback` | List feedback loop states per model group |
| `POST` | `/admin/tool-compression/feedback/:group/lock` | Lock a group's compression level |
| `POST` | `/admin/tool-compression/feedback/:group/unlock` | Unlock a group |
| `POST` | `/admin/tool-compression/feedback/:group/reset` | Reset feedback state |
| `POST` | `/admin/tool-compression/feedback/reset-all` | Reset all feedback state |
| `GET` | `/admin/tool-compression/descriptions` | List pre-computed compressed descriptions |
| `POST` | `/admin/tool-compression/descriptions/recompute` | Trigger description recomputation |

### Provider Awareness

The pipeline respects per-provider capabilities automatically:

| Provider | `$ref` support | Nullable shorthand | Prompt caching | Canonical format | Max tools |
|----------|:-:|:-:|:-:|:-:|:-:|
| OpenAI | ✓ | ✓ | ✓ | ✓ | 128 |
| Anthropic | ✗ | ✗ | ✓ | ✓ | 200 |
| Google | ✓ | ✓ | ✓ | ✗ | 128 |
| Groq | ✗ | ✓ | ✗ | ✗ | 64 |
| Bedrock | ✗ | ✗ | ✓ | ✗ | 200 |

Stages that require unsupported features (e.g., `$ref` deduplication on Anthropic) are automatically skipped.

## Virtual Key Management

Instead of every caller sharing your real provider keys, administrators can issue **virtual keys** (`vk_…`) that authenticate individual callers to the gateway. Each key carries its own budgets, rate limits, model-access rules, and expiry, all enforced at the proxy layer before requests reach upstream providers. This enables multi-tenant usage tracking, cost control, and access governance without exposing provider credentials.

Virtual keys are stored encrypted in a dedicated SQLite database (`keys.db`), separate from request logs.

### Enforcement Modes

Enforcement is opt-in and defaults to `disabled`, so existing deployments are unaffected:

```yaml
virtual_keys:
  enforcement: disabled       # disabled | optional | required
  database_path: "./keys.db"  # dedicated key/usage store
```

| Mode | Behavior |
|------|----------|
| `disabled` (default) | Virtual keys are ignored; requests route with provider keys directly |
| `optional` | Requests with a `vk_` bearer token are validated and tracked; requests without one pass through |
| `required` | Every proxied request must present a valid virtual key (else `401`) |

The enforcement pipeline runs in order: **authenticate → model access → budget → rate limit → forward**, then usage (spend + tokens) is recorded from the provider response.

### Per-Key Constraints

| Constraint | Description |
|------------|-------------|
| `budget_limit_usd` | Cumulative USD spend cap (`0.01`–`999,999,999.99`) → `429` when reached |
| `token_budget` | Cumulative token cap (input + output) → `429` when reached |
| `budget_window` | `daily` / `weekly` / `monthly` reset window (omit for a lifetime limit) |
| `budget_carryover` | Opt-in: unspent USD rolls into the next window as credit; effective budget capped at 2× the limit. Overspend yields zero credit, never debt. Requires `budget_limit_usd` + non-lifetime `budget_window`. |
| `requests_per_minute` | Per-key RPM token-bucket → `429` + `Retry-After` |
| `tokens_per_minute` | Per-key TPM rolling 60s window → `429` + `Retry-After`. `1`–`10,000,000` on create, `1`–`100,000,000` on update, so editing an existing high-TPM key never fails validation; the admin panel applies the same mode-dependent ceiling. |
| `model_access` | Whitelist of model group names (omit to allow all) → `403` on denial |
| `expires_in` | `never`, `1_year`, `6_months`, `3_months`, `1_month`, `2_weeks`, `1_week`, `3_days`, `1_day` |

### Enterprise Behaviors

**Expired keys.** A request presented with an expired virtual key returns `403 Forbidden` with a protocol-specific error envelope: OpenAI-style `{ "error": { "message": "...", "type": "invalid_request_error", "code": "expired_key" } }`, Anthropic `{ "error": { "type": "error", "error": { "type": "permission_error", "message": "..." } } }`, or Gemini `{ "error": { "code": 403, "message": "...", "status": "PERMISSION_DENIED" } }`.

**Fine-tuning default-deny.** For any virtual-key-authenticated request, fine-tuning routes are blocked with `403` before upstream dispatch. This covers job create/list/get/cancel/events/checkpoints and fine-tuning-owned files/content, under both the `fine_tuning` and `fine-tuning` path spellings, with or without the `/v1` prefix. Non-key traffic follows the enforcement-mode rules.

**Route accounting matrix.** To set budget expectations, virtual-key route handling is classified:

| Category | Routes | Budget behavior |
|----------|--------|-----------------|
| **Billable, bounded** | `/v1/chat/completions`, `/v1/completions`, `/v1/decisions/*`, `/v1/systemone/*`, `/v1/threads/runs`, `/v1/responses`, `/v1/messages` ( Anthropic), `/v1/models/{model}:generateContent`, `/v1/models/{model}:streamGenerateContent` (Gemini) | Spend counts against `budget_limit_usd` / `token_budget` with reservation-based hard-budget enforcement. |
| **Billable, unbounded** | `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/*` (transcriptions/translations) | Charged to the key after the response, but the gateway cannot reliably predict pricing before upstream dispatch, so no hard-budget reservation is claimed. When no model rate resolves for the responded model, the usage records as an explicit unknown liability rather than a zero charge. |
| **Non-billable** | `/v1/models` (list/get), `/v1/assistants/*`, `/v1/threads/*`, `/v1/runs/*` (reads/cancel), `/v1/responses/*` (reads/delete), `/v1/messages/count_tokens`, Gemini `:countTokens`, Anthropic events replay | Zero spend attribution; these operations do not consume budget. |
| **Denied for keys** | All fine-tuning routes (`fine_tuning` and `fine-tuning` spellings, with or without `/v1`) | `403 Forbidden` for any virtual-key request. |

**Budget reservations.** Before forwarding, the gateway reserves an envelope (estimated input + enforced max output × max billable attempts at the highest eligible price). Effective availability = `limit` + `carryover` − `settled spend` − `outstanding reservations`. After upstream usage settles, any cost gap is finalized. The admin API exposes `current_spend_usd` (settled current-window spend); reserved and unknown amounts are tracked internally for enforcement.

**Database path changes require restart.** Updating `virtual_keys.database_path` in the config creates a pending path that activates on the next gateway restart. Until then, the admin config response includes `virtual_keys_database { active_database_path, pending_database_path, restart_required: true }`. The admin panel displays a warning banner while a path change is pending.

### Admin API

Virtual keys are managed through the admin API (protected by the existing admin auth) or the **Virtual Keys** tab in the admin panel:

```bash
# Create a key (returns the full vk_ value exactly once)
curl -X POST http://localhost:8080/admin/keys \
  -H 'Content-Type: application/json' \
  -d '{"name":"team-a","budget_limit_usd":50,"budget_window":"monthly","requests_per_minute":60}'

# List / inspect / update / revoke / delete
curl http://localhost:8080/admin/keys
curl http://localhost:8080/admin/keys/{id}
curl -X PATCH  http://localhost:8080/admin/keys/{id} -H 'Content-Type: application/json' -d '{"budget_limit_usd":100}'
curl -X POST   http://localhost:8080/admin/keys/{id}/revoke
curl -X DELETE http://localhost:8080/admin/keys/{id}

# Per-key usage aggregate over a time range
curl "http://localhost:8080/admin/keys/{id}/usage?start=2024-01-01T00:00:00Z&end=2024-01-31T23:59:59Z"
```

Callers then authenticate with the issued key:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer vk_your_key_here" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4-group","messages":[{"role":"user","content":"Hello!"}]}'
```

The admin panel's **Virtual Keys** section provides a searchable/sortable key table (with budget and expiry warnings), create/edit forms, one-time key reveal, revoke/delete confirmations, and a 30-day per-key usage chart.

## Budget Alerts

Provider budgets and virtual-key budgets can notify you before and when they hit their limits. With at least one webhook endpoint configured, the gateway emits `budget.warning` (default 80% of the limit, per-provider `alert_threshold_percent` override), `budget.exhausted` (fixed 100% — the enforcement line), and `budget.reset` (window rollover or admin reset) events as Standard Webhooks-signed JSON, with bounded retries (4 attempts: immediate, 30 s, 2 m, 10 m), a durable delivery ledger, and an admin-panel test send.

Providers are budget-skipped at 100% (routing fails over); virtual-key callers get a `429`. Full enforcement semantics, event payloads, and the signature verification recipe: see the [Budgets & Alerts](https://github.com/fdanobey/OBEY-api-gateway/wiki/Budgets-and-Alerts) wiki page. The gateway also emits `performance.anomaly` alerts — a daily observed-vs-7-day-baseline comparison of spend, traffic, latency, and error rate per gateway/provider/model.

```yaml
webhooks:
  endpoints:
    - url: "https://hooks.example.com/budget-alerts" # https-only unless allowlisted
      secret: "whsec_<placeholder>" # Standard Webhooks HMAC key; omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset"] # omit = all
  allowed_private_hosts: [] # exact-match hosts permitting http + private/LAN addresses
```

No endpoints configured (the default) means the subsystem is fully dormant.

### Feeding PostHog hooks

The webhook system delivers to any Standard-Webhooks-compatible receiver, including PostHog's incoming-webhook source (Data pipelines → Sources → Incoming webhook, a feature preview). Create the source to get a URL like `https://webhooks.us.posthog.com/public/webhooks/<UUID>`, add it as an endpoint, and paste the same signing secret into the source so PostHog can verify the `webhook-signature` header:

```yaml
webhooks:
  endpoints:
    - url: "https://webhooks.us.posthog.com/public/webhooks/<UUID>" # PostHog incoming-webhook source URL
      secret: "whsec_<placeholder>" # same secret as the PostHog source; omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset", "budget.forecast.warning"] # omit = all
  allowed_private_hosts: []
```

The gateway POSTs its event envelope (`{"id","type","created_at","signed","data"}`); map fields to PostHog event properties in the source's Hog template. Verify with the admin-panel test send (`POST /admin/webhooks/test` with `{"url": "<endpoint url>"}`) and inspect deliveries at `GET /admin/webhooks/deliveries`.

## Observability Exports

### OpenTelemetry Traces (OTLP)

Each client request produces one distributed trace: a root span for the gateway hop plus one child span per provider attempt, following the OpenTelemetry GenAI semantic conventions. Traces export to any OTLP/HTTP backend (OpenTelemetry Collector, Jaeger, Grafana Tempo, SigNoz, Langfuse, Honeycomb, Datadog). The exporter is disabled by default and fail-open: trace export never adds latency to or fails a client request.

```yaml
opentelemetry:
  enabled: true
  endpoint: "http://localhost:4318/v1/traces" # full OTLP/HTTP traces URL; http/https only, required when enabled
  headers: # optional; values support ${ENV_VAR} substitution
    Authorization: "Bearer ${OTEL_AUTH_TOKEN}"
  sampling_ratio: 1.0 # deterministic head sampling, 0.0–1.0
  capture_content: false # privacy: when true, bounded prompt/completion content is captured
  service_name: "ai-gateway" # resource service.name
```

Export health: `otlp_spans_exported_total` / `otlp_spans_dropped_total` / `otlp_export_failures_total` on `/metrics` and `GET /admin/telemetry/status`. Full semantics: the [OpenTelemetry Trace Export](https://github.com/fdanobey/OBEY-api-gateway/wiki/OpenTelemetry-Trace-Export) wiki page.

#### Langfuse (OTLP ingestion)

Langfuse ingests OTLP directly, so configuring it is a matter of pointing `endpoint` at `/api/public/otel/v1/traces` and authenticating through the `headers` map with Basic auth built from your Langfuse project keys (`base64(public_key:secret_key)`):

```yaml
opentelemetry:
  enabled: true
  endpoint: "https://cloud.langfuse.com/api/public/otel/v1/traces" # EU; us.cloud.langfuse.com for US, hipaa.cloud.langfuse.com for HIPAA
  headers:
    Authorization: "Basic ${LANGFUSE_BASIC_AUTH}" # printf 'pk-lf-...:sk-lf-...' | base64
  sampling_ratio: 1.0
  capture_content: false # set true only if you want prompt/completion content in Langfuse
  service_name: "ai-gateway"
```

Attempt spans carry the GenAI attributes (model, token usage, cost, error type), so token and cost data render natively in Langfuse's LLM views without custom parsing.

#### PostHog (webhooks)

Budget and alert events can feed PostHog's incoming-webhook source through the Standard-Webhooks-signed webhook system; see [Feeding PostHog hooks](#feeding-posthog-hooks) above for the config block.

## Cost Reports

The gateway aggregates its durable request log into billing-grade cost reports. Reports are restart-proof: they read SQLite only, never in-memory gauges, so the same closed-window query returns identical rows before and after a restart.

### `GET /admin/cost-reports`

```bash
curl -u admin:admin \
  "http://localhost:8080/admin/cost-reports?start=2026-01-01T00:00:00Z&end=2026-01-08T00:00:00Z&group_by=day&format=json"
```

Parameters: `start` and `end` (RFC 3339, required); `group_by` (`day`, `provider`, `model`, `virtual_key`, `client_tool`, `client_tool_key`, default `day`); `provider`, `key_id`, and `client_tool` (optional conjunctive filters); `format` (`csv` or `json`, default `json`).

Validation returns HTTP 400 naming the offending parameter: missing/invalid `start`, missing/invalid `end` or `end <= start`, range over 366 days, or invalid `group_by`/`format`.

Rows include `dimension`, `requests`, `input_tokens`, `output_tokens`, `cache_read_tokens`, `cache_creation_tokens`, `reasoning_tokens`, `cost_usd` (6 decimal places), `cost_unpriced_requests`, and `window_start`/`window_end`. Day grouping fills empty days with zero rows; other groupings order by cost descending. Virtual-key grouping attributes no-key traffic to `"unattributed"`. `client_tool` and `client_tool_key` groupings attribute by coding tool (Claude Code, Codex, Cursor, ...) from the User-Agent header, and carry an `active_keys` field (distinct virtual-key count) emitted only for those groupings; see [Coding Tool Spend Views](https://github.com/fdanobey/OBEY-api-gateway/wiki/Coding-Tool-Spend-Views) on the wiki.

Unpriced requests (missing model pricing) are counted in `requests` and `cost_unpriced_requests` but excluded from `cost_usd`.

CSV export (`format=csv`) returns UTF-8 with CRLF line endings, a header row, and `cost_usd` exactly 6 decimals. Empty reports return the header only.

### `GET /admin/cost-reports/reconcile`

```bash
curl -u admin:admin \
  "http://localhost:8080/admin/cost-reports/reconcile?start=2026-01-01T00:00:00Z&end=2026-01-08T00:00:00Z"
```

Returns the request-log ledger total, provider-budget-store spend, and virtual-key usage-store spend for the window, plus `difference_usd = ledger - provider_spend` and `unpriced_requests`.

Provider spend carries a caveat: the budget store keeps only the current window's accrued spend, so for windows not aligned to the current budget window the returned provider total reflects that current window and `caveat` is `true`. Empty stores return zero totals.

The admin panel has a **Cost Reports** view with 7/30/90-day presets, custom ranges, group-by, provider/key filters, and CSV/JSON export.

## Guardrail Pipelines

Guardrail Pipelines add a configurable policy-enforcement layer that intercepts requests before provider routing (pre-call), responses before returning to the caller (post-call), tool results before they enter the model context (tool_result), and outbound/inbound tool calls (tool_call). Use them for PII/DLP filtering, content moderation, semantic prompt guarding, sensitive data redaction with transparent re-injection, and indirect prompt-injection defense.

Guardrails are opt-in per virtual key, model group, or route and execute through a pluggable provider interface.

### Guardrail Providers

| Type | Description |
|------|-------------|
| `regex` | Up to 256 named patterns with allow/deny modes; compiled at load time, per-pattern 10ms budget |
| `presidio` | Presidio-compatible NLP PII detection via HTTP; configurable entity types and confidence threshold |
| `openai_moderation` | OpenAI Moderation API integration |
| `lakera` | Lakera Guard prompt injection detection |
| `semantic` | Embedding-based similarity matching against allow/deny example collections in Qdrant |
| `custom_http` | POST content to any HTTP endpoint implementing the documented findings JSON schema |
| `unicode_stego` | Local detection of invisible-character injection channels: zero-width clusters, tag-character ASCII smuggling, bidi overrides, and mixed-script homoglyph confusables |

### Policy Actions

| Action | Pre-Call | Post-Call | Tool Result | Tool Call | Behavior |
|--------|:--------:|:---------:|:-----------:|:---------:|----------|
| `allow` | ✓ | ✓ | ✓ | ✓ | Pass through unmodified |
| `block` | ✓ | ✓ | ✓ | ✓ | Reject with HTTP 403 (pre-call/tool-result stops forwarding; post-call/tool-call discards the response) |
| `mask` | ✓ | ✓ | ✓ | ✓ | Replace each character with `*`, preserving byte length |
| `redact` | ✓ | ✓ | ✓ | ✓ | Replace with placeholder tokens (pre-call) or `[REDACTED]` (post-call/tool phases) |
| `replace_with_policy_message` | | ✓ | | ✓ | Replace assistant content (or the offending tool call's arguments) with a configured message |

### Indirect Prompt-Injection Defense

Two additional scanning phases target indirect prompt-injection attacks that ride in on tool traffic rather than plain user text:

- **`tool_result`** — inspects `role:"tool"` messages (tool outputs, retrieved documents, MCP results) *before* the request is forwarded. A poisoned document ("ignore previous instructions…") can be blocked, masked, or redacted like any pre-call content.
- **`tool_call`** — inspects assistant `tool_call` function names and arguments in two places: (a) outbound, on the model's response before it reaches the caller (or its agent runtime), and (b) inbound, on assistant history entries replayed in later requests. Argument redaction rewrites only the offending call — multi-call precision keeps sibling calls intact — and masked arguments remain valid JSON.

Streaming responses with a bound `tool_call` stage are fully buffered and assembled (streamed tool-call deltas are merged by index), so streamed tool calls receive the same inspection as non-streaming ones. A block on a streamed tool call terminates the SSE stream with a policy-violation error frame instead of forwarding the deltas.

The `unicode_stego` provider detects the invisible-character channels such payloads commonly use. Detection runs locally with no network calls:

| Category | Trigger |
|----------|---------|
| `unicode_tag` | Tag characters (U+E0000–U+E007F) encoding hidden ASCII payloads |
| `zero_width` | Zero-width/format characters (U+200B–U+200D, U+2060–U+2064, U+FEFF, U+180E, U+061C, U+00AD, variation selectors U+FE00–U+FE0F) in runs |
| `bidi_control` | RLO/PDF and other bidi controls that reverse rendered text |
| `mixed_script_confusable` | Mixed-script runs that render as Latin (e.g., Cyrillic 'а' inside "password") |

Settings (each category can be toggled off): `detect_tag_chars`, `detect_zero_width`, `detect_bidi`, `detect_mixed_script` (all default `true`), plus per-category suppression thresholds `zero_width_threshold` (default 4), `tag_chars_threshold` (default 0 — any tag character), and `bidi_threshold` (default 0), each 0–1000 characters.

### PII Redaction & Re-Injection

When a pre-call stage uses the `redact` action, detected PII values are replaced with deterministic placeholder tokens (`<<PII_EMAIL_1>>`, `<<PII_SSN_2>>`, etc.) before the request reaches the LLM. A system instruction is automatically prepended telling the model to preserve placeholders verbatim. After the LLM responds, placeholders are transparently restored to original values before the response reaches the caller.

- Up to 256 distinct values per request receive re-injection entries
- Identical values reuse the same placeholder (deduplication)
- Configurable redaction-notice instruction text and insertion mode (`separate` or `merged`)
- The Re_Injection_Map is held only in memory for the request duration and discarded immediately after

### Refusal Detection & Failover

The gateway can detect model refusals (via phrase matching or tool-call omission) and optionally fail over to the next provider in the fallback ordering:

- **Phrase matching** — case-insensitive regex patterns against assistant-role content (ships with a default list, overridable per-pipeline)
- **Tool-omission signal** — fires when tools were provided but the model didn't call any
- **Bounded failover** — re-dispatches the already-redacted request to the next eligible target (skipping open circuit breakers), attempting each at most once
- **Toggle** — `failover_on_refusal` per-pipeline or per-binding, disabled by default

### Pipeline Ordering

When multiple pipelines apply (global default + virtual-key + model-group + route), stages are concatenated in a fixed order:

1. Global default pipeline stages
2. Virtual-key pipeline stages
3. Model-group pipeline stages
4. Route pipeline stages

Halting actions (`block`, `replace_with_policy_message`) short-circuit immediately; non-halting actions continue to the next stage.

### Bindings

Bindings attach a pipeline to a virtual key, model group, or route. Resolution order when several match: global default pipeline → virtual-key binding → model-group binding → route binding; all matching pipelines' stages run in that order.

- **Virtual keys** (`bindings.virtual_keys`): the key is the virtual key's **UUID** (the `id` returned by the admin API), not its secret or display name. Key-scoped bindings only resolve for requests authenticated with a virtual key, so they require `virtual_keys.enforcement` to be `optional` or `required` — with enforcement `disabled` (the default) the gateway rejects the configuration with an actionable error instead of silently ignoring the binding.
- **Model groups** (`bindings.model_groups`): the key is the model-group name. Requests that target a group member directly (e.g. `gpt-4o` inside `gpt-4-group`) resolve the group's binding, so a group policy cannot be bypassed by naming a member. If a model belongs to several bound groups, all of their pipelines apply in configuration order; if that is not intended, bind at the route or virtual-key level instead.
- **Routes** (`bindings.routes`): exact string match on the route identifier the gateway emits — `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/responses`, `/v1beta/models/{model}:generateContent`, `/v1beta/models/{model}:streamGenerateContent`. Unknown or misspelled targets are rejected at configuration validation.
- **Refusal failover** (`bindings.failover_on_refusal`): per-binding toggle for refusal-triggered failover. The legacy map shares one identifier namespace across the three categories; when the same identifier is bound in more than one category the legacy entry is ambiguous and is rejected at validation — use the category-specific maps (`failover_on_refusal_virtual_keys`, `failover_on_refusal_model_groups`, `failover_on_refusal_routes`) instead.

Invalid or unresolved binding targets produce configuration errors naming the target and category, so a misspelled binding cannot silently disable a policy.
### Endpoint Coverage

Guardrails run on every request path that dispatches to a model provider:

| Endpoint | Route binding identifier | Enforcement |
|----------|--------------------------|-------------|
| Chat Completions (`/v1/chat/completions`) | `/v1/chat/completions` | Pre-call, post-call, tool-result, tool-call; streaming and non-streaming |
| Responses API (`/v1/responses`) | `/v1/responses` | Pre-call, post-call; buffered and streaming executions |
| Anthropic Messages (`/v1/messages`) | `/v1/messages` | Pre-call, post-call; native and Bedrock passthrough |
| Gemini (`/v1beta/models/{model}:generateContent`, `...:streamGenerateContent`) | the same action-specific paths | Pre-call, post-call; generate and streaming arms |
| Legacy completions (`/v1/completions`) | `/v1/completions` | Pre-call over all `prompt` shapes |

Caching: exact and semantic cache lookups run **after** pre-call enforcement, cache keys are scoped to the virtual key and the resolved guardrail policy, and cache hits still pass through post-call enforcement and request-local PII reinjection before being served.

Reasoning output: textual reasoning fields in responses receive post-call inspection, and while a post-call pipeline is bound the reasoning progress relay forwards keep-alive comments only — reasoning content is never streamed to the client before post-call approval.

Recalled memory: on Chat Completions, Anthropic and Gemini the request is scanned by a second pre-call pass after the `[Recalled memories]` block is injected; on Responses (including Codex) the block is injected before the single pre-call pass. Memory content cannot bypass pre-call enforcement on any of these paths.

Refusal failover operates on Chat Completions (streaming and non-streaming). Responses and native Anthropic/Gemini paths do not perform refusal failover; a refusal there is returned as-is.
### Streaming Support

For SSE responses with a post-call pipeline, the gateway buffers the streamed response (up to 10 MB), sends keep-alive comments during buffering, applies guardrail analysis on the assembled content, and re-chunks the result into SSE events matching the original chunk boundaries.

### Configuration Example

```yaml
guardrails:
  providers:
    - name: secret-scanner
      type: regex
      failure_policy: fail_close
      patterns:
        - { name: openai_key, regex: "sk-[A-Za-z0-9]{20,}", entity: API_KEY, mode: deny }

    - name: pii-detector
      type: presidio
      failure_policy: fail_open
      endpoint: "http://presidio:3000/analyze"
      language: en
      entities: [EMAIL_ADDRESS, US_SSN, CREDIT_CARD]
      confidence_threshold: 0.6

    - name: prompt-guard
      type: semantic
      failure_policy: fail_open
      allow_collection: "guardrail_allow"
      deny_collection: "guardrail_deny"
      allow_threshold: 0.90
      deny_threshold: 0.85

    - name: stego-scanner
      type: unicode_stego
      failure_policy: fail_close
      unicode_stego:
        zero_width_threshold: 4
        tag_chars_threshold: 0
        bidi_threshold: 0

  pipelines:
    - name: standard
      failover_on_refusal: true
      stages:
        - { name: pii-redact, provider: pii-detector, phase: pre_call, action: redact }
        - { name: secret-block, provider: secret-scanner, phase: pre_call, action: block }
        - { name: injection-guard, provider: prompt-guard, phase: pre_call, action: block }
        - { name: out-redact, provider: secret-scanner, phase: post_call, action: redact }

    - name: injection-defense
      stages:
        - { name: tool-result-guard, provider: stego-scanner, phase: tool_result, action: block }
        - { name: outbound-tool-calls, provider: stego-scanner, phase: tool_call, action: redact }

  global_default_pipeline: standard

  bindings:
    virtual_keys:
      5f1f8c1e-0b7a-4c3e-9d55-2a9b1c7d8e0f: standard   # virtual key UUID, not its name
    model_groups:
      gpt-4-group: standard
    routes:
      "/v1/chat/completions": standard
```

### Provider Contracts

#### `custom_http`

POSTs `{"content": "<text>"}` to the configured `url` and expects a JSON body:

```json
{
  "findings": [
    { "entity_label": "API_KEY", "start": 0, "end": 5, "score": 0.97 }
  ]
}
```

- `entity_label` — category label for the finding (≤128 chars).
- `start`/`end` — **byte** offsets (exclusive end) within the submitted content.
- `score` — optional 0.0–1.0 confidence.

Authentication: set `headers` on the provider (e.g. `Authorization: Bearer ${CUSTOM_HTTP_TOKEN}`; `${ENV_VAR}` substitution is supported). Timeout: `timeout_seconds` (default 5, must be 1–30). Non-2xx statuses, malformed bodies, and timeouts surface as provider errors and follow the provider's `failure_policy` (`fail_open` skips the stage, `fail_close` returns 503).

Example:

```yaml
guardrails:
  providers:
    - name: corp-scanner
      type: custom_http
      url: "https://scanner.internal/analyze"
      failure_policy: fail_close
      timeout_seconds: 10
      headers:
        Authorization: "Bearer ${CORP_SCANNER_TOKEN}"
  pipelines:
    - name: corp
      stages:
        - { name: corp-scan, provider: corp-scanner, phase: pre_call, action: block }
```

A positive detection is any returned finding; an empty `findings` array is a clean scan.

#### `semantic` (Qdrant)

The semantic provider embeds the text (via the gateway's configured embedding model) and queries two Qdrant collections: entries in `allow_collection` bypass the stage when similarity ≥ `allow_threshold`; entries in `deny_collection` produce a finding when similarity ≥ `deny_threshold`.

Qdrant prerequisites and collection setup:

1. A reachable Qdrant instance (`qdrant_url`).
2. Two collections — named by `allow_collection` / `deny_collection` — whose vector size **must match the embedding model's output dimension** (e.g. 1536 for `text-embedding-3-small`, 768 for `nomic-embed-text`), using **Cosine** distance.
3. Each record: `{ "id": "<uuid>", "vector": [...], "payload": { "text": "<example text>", "label": "<optional label>" } }`.

Create and populate a collection (Qdrant REST):

```bash
curl -X PUT "http://localhost:6333/collections/guardrail_allow" \
  -H "Content-Type: application/json" \
  -d '{ "vectors": { "size": 1536, "distance": "Cosine" } }'

curl -X PUT "http://localhost:6333/collections/guardrail_allow/points" \
  -H "Content-Type: application/json" \
  -d '{ "points": [ { "id": "3f6e1c2a-1111-4a2b-9c3d-000000000001", "vector": [0.01, 0.02], "payload": { "text": "benign example" } } ] }'
```

Behavior: an **empty** collection never matches. A **missing** collection is treated like an empty one (the provider logs a debug line and returns no findings) so a fresh deployment does not fail closed before the collections are populated. Connectivity, authorization, and timeout failures remain errors and follow the provider's `failure_policy`.
### Failure Policies

Each provider must declare a `failure_policy`:

- **`fail_open`** — on timeout or error, skip the stage and continue the pipeline
- **`fail_close`** — on timeout or error, halt the pipeline and return HTTP 503

### Observability

Guardrail execution is fully observable:

- Counter: `obey_api_guardrail_stage_executions_total{pipeline, stage, provider, phase, action}` (`phase` is the execution surface: `pre_call`, `post_call`, `tool_result`, or `tool_call`)
- Histogram: `obey_api_guardrail_stage_latency_ms{pipeline, stage, provider, phase}` (buckets: 5–5000ms)
- Counter: `obey_api_guardrail_stego_detections_total{category, phase}` (invisible-character channels: `unicode_tag`, `zero_width`, `bidi_control`, `mixed_script_confusable`)
- Counter: `obey_api_guardrail_refusal_detected_total{pipeline, signal}`
- Counter: `obey_api_guardrail_refusal_failover_total{pipeline, outcome}`
- INFO logs for non-pass actions (never includes triggering content)
- WARN logs for provider errors
- Per-request guardrail summary in the request log entry

## Agent Loop Detection

AI coding agents and automation pipelines can get stuck in repetitive loops — retrying the same tool call, cycling through identical errors, or regenerating near-identical content without progress. The loop detection system monitors request patterns per-session and applies graduated enforcement to break these loops before they burn tokens and cost.

Loop detection is **opt-in** (disabled by default) and operates as Tower middleware on `/v1/chat/completions`.

### How It Works

Each caller session is tracked independently (resolved by virtual key ID, `x-session-id` header, or IP). On every request, seven signals are computed from the session's recent history and combined into a weighted confidence score (EMA-smoothed). When confidence exceeds thresholds for consecutive requests, the enforcement level escalates.

### Detection Signals

| Signal | What it measures |
|--------|-----------------|
| `content_similarity` | SimHash similarity between the current request and recent requests |
| `tool_call_repetition` | Consecutive identical tool-call fingerprints |
| `response_stagnation` | Responses with matching structure and token count |
| `token_velocity` | Tokens consumed per minute exceeding threshold |
| `error_cycling` | Repeated requests after provider errors with high content similarity |
| `context_growth` | Context token growth disproportionate to new information |
| `cost_velocity` | USD spend rate per minute exceeding threshold |

Weights must sum to 1.0 and are fully configurable.

### Enforcement Levels

| Level | Confidence | Consecutive | Behavior |
|-------|-----------|-------------|----------|
| **None** | — | — | Normal operation |
| **Warn** | ≥ 0.30 | 3 | `x-loop-warning` response header with confidence and dominant signal |
| **Throttle** | ≥ 0.50 | 5 | Artificial delay (default 2s) before forwarding |
| **Inject** | ≥ 0.70 | 7 | System prompt instruction appended telling the model to change strategy |
| **Hard-Stop** | ≥ 0.90 | 10 | Request rejected with HTTP 429 and `Retry-After: 60` |

Enforcement de-escalates automatically after 5 consecutive low-confidence requests.

### Injection Strategies

When the `inject` level is reached, the gateway appends a break instruction to the system prompt:

| Strategy | Behavior |
|----------|----------|
| `system_prompt_append` (default) | Appends a generic "loop detected — change approach" instruction |
| `context_aware` | Tailors the instruction based on the dominant signal (e.g., names the repeated tool, or tells the model to stop retrying a failing operation) |

A custom `break_instruction_template` (up to 2000 chars) can be configured globally or per virtual key.

### Configuration

```yaml
loop_detection:
  enabled: true
  session_timeout_minutes: 30       # Session expires after inactivity
  max_sessions: 10000               # LRU eviction above this
  history_depth: 5                  # Requests retained per session

  thresholds:
    warn_confidence: 0.30
    throttle_confidence: 0.50
    inject_confidence: 0.70
    hardstop_confidence: 0.90

  consecutive_counts:
    warn: 3
    throttle: 5
    inject: 7
    hardstop: 10

  weights:
    content_similarity: 0.25
    tool_call_repetition: 0.20
    response_stagnation: 0.15
    token_velocity: 0.10
    error_cycling: 0.15
    context_growth: 0.10
    cost_velocity: 0.05

  throttle_delay_seconds: 2
  injection_strategy: system_prompt_append   # or context_aware
  ema_alpha: 0.3                             # EMA smoothing factor
  eviction_interval_seconds: 60
  token_velocity_threshold: 10000.0          # tokens/min before signal fires
  cost_velocity_threshold: 0.5               # USD/min before signal fires
  # break_instruction_template: "Custom instruction text..."
```

### Per-Virtual-Key Overrides

Virtual keys can carry their own loop detection settings that merge with (and override) the global config:

```yaml
# In virtual key creation/update via admin API
{
  "name": "aggressive-agent",
  "loop_detection": {
    "thresholds": { "warn_confidence": 0.20, "throttle_confidence": 0.40, "inject_confidence": 0.60, "hardstop_confidence": 0.80 },
    "consecutive_counts": { "warn": 2, "throttle": 3, "inject": 5, "hardstop": 7 },
    "injection_strategy": "context_aware",
    "break_instruction_template": "You are stuck in a loop. Stop and ask the user for guidance."
  }
}
```

### Admin API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/admin/loop-detection/sessions` | List active sessions (paginated, `?limit=50&offset=0`) |
| `GET` | `/admin/loop-detection/sessions/{id}` | Full session detail with signal history and escalation timeline |
| `POST` | `/admin/loop-detection/sessions/{id}/reset` | Reset a session's enforcement state |
| `GET` | `/admin/loop-detection/stats` | Aggregate stats: enforcement counts, signal distribution, top sessions, memory estimate |

### Observability

| Metric | Type | Description |
|--------|------|-------------|
| `obey_loop_confidence_score` | histogram | Per-virtual-key confidence distribution (buckets: 0.1–1.0) |
| `obey_loop_enforcement_total` | counter | Enforcement transitions by level and virtual key |
| `obey_loop_sessions_active` | gauge | Current active session count |
| `obey_loop_sessions_evicted_total` | counter | Total sessions evicted by LRU |

All enforcement actions are logged at INFO level with session ID, virtual key, confidence, dominant signal, and all signal values. Hard-stops log at ERROR with full session state for forensic analysis.

### Hard-Stop Response

When a session reaches the hard-stop level, the gateway returns:

```json
{
  "error": {
    "reason": "loop_detected",
    "session_id": "...",
    "confidence": 0.95,
    "dominant_signal": "tool_call_repetition",
    "enforcement_level": "hard_stop"
  }
}
```

HTTP status: `429 Too Many Requests` with `Retry-After: 60`.

## Structured Output Validation

When the caller specifies `response_format: { type: "json_schema", json_schema: {...} }`, the gateway validates model responses against the provided schema before returning them. Invalid responses are automatically retried (up to a configurable limit) by re-prompting the model with the validation errors.

This is opt-in and defaults to disabled:

```yaml
structured_output:
  enabled: true
  max_retries: 1                      # Corrective retry attempts (0–5)
  retry_temperature: 0                # Temperature for corrective retries (0.0–2.0)
  passthrough_providers: [openai]     # Providers with native constrained decoding (skip validation)
```

Per-model-group overrides are supported via `model_groups[].structured_output`. Prometheus metrics track validation attempts, failures, retry counts, and latency.

## Smart Model Routing

Smart Model Routing automatically selects the best model within a group based on request complexity. Instead of always routing to the highest-priority provider, the system classifies each request and dispatches it to the cheapest tier that can handle it well.

### Model Tiers

Each model in a group can be assigned a capability tier:

```yaml
model_groups:
  - name: "smart-group"
    models:
      - provider: "openai"
        model: "gpt-4.1"
        tier: powerful
        context_window: 128000
        specializations: [code_generation, factual_qa]
      - provider: "openai"
        model: "gpt-4o"
        tier: balanced
        context_window: 128000
      - provider: "groq"
        model: "llama3-8b-8192"
        tier: fast
        context_window: 8192
```

### Classifier Modes

| Mode | Description |
|------|-------------|
| `heuristic` (default) | Weighted signal analysis (message count, tokens, code blocks, tool calls, math, reasoning keywords) |
| `ml` | ONNX model inference (requires `ml-router` build feature) |
| `llm` | Delegates classification to a configured LLM |
| `jev` | TypeSafe AI "System One" decision model — returns typed multi-dimension complexity scores (reasoning depth, tool coupling, synthesis, output precision, specialist load, ambiguity) with confidence in a single call; provider-neutral `base_url` (TypeSafe or OpenRouter-compatible), see [Smart Routing with Jev wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Smart-Routing-Jev-Classifier) |
| `laya` | Convai Innovations "System One" decision model — same typed multi-dimension complexity scoring as `jev` over the shared System One wire protocol; hosted at `https://api.laya-ai.com` (configurable `base_url`), confidence-gated on `answer_confidence` |
| `composite` | Weighted blend of heuristic + ML |

### Configuration

```yaml
smart_routing:
  enabled: true
  classifier: heuristic
  cost_quality_threshold: 0.5       # 0 = favor cost, 1 = favor quality
  tier_boundaries:
    fast_max: 0.33                  # Complexity 0–0.33 → Fast
    balanced_max: 0.66              # Complexity 0.33–0.66 → Balanced
  cascade:
    enabled: true
    max_escalations: 2
  reserved_output_tokens: 1024
  provider_overhead_tokens: 64
  context_safety_margin_tokens: 256
```

### Key Capabilities

- **Context capacity filtering** — excludes models that can't fit the request (returns HTTP 413 when no model can)
- **Cascade escalation** — monitors response quality and re-dispatches to a higher tier if insufficient
- **Online optimizer** — adjusts tier boundaries based on observed quality over time
- **Budget limits** — per-model-group hourly/daily/monthly USD caps that downgrade tiers when reached
- **A/B testing** — compare routing policies with traffic splitting
- **Semantic routing cache** — caches classification decisions for semantically similar requests
- **Safe simulation** — test routing decisions without sending requests (Admin Panel → Smart Routing → Simulate Without Generation)

Per-model-group overrides allow different classifier modes, thresholds, and cascade settings per group. The Admin Panel provides a dedicated **Smart Routing** tab with full configuration, ONNX asset management, and simulation tooling.

For full details, see the [Smart Routing wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Smart-Routing).

## API Endpoints

All `/v1/*` endpoints are OpenAI-compatible. Requests include an `x-trace-id` response header for correlation.

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/admin/oauth/openai/login` | Initiate OpenAI OAuth login |
| `GET` | `/admin/oauth/openai/status` | OAuth session status |
| `POST` | `/admin/oauth/openai/logout` | Clear OAuth tokens |
| `POST` | `/admin/keys` | Create a virtual key (returns full `vk_` value once) |
| `GET` | `/admin/keys` | List virtual keys (paginated) |
| `GET` | `/admin/keys/{id}` | Inspect a virtual key |
| `PATCH` | `/admin/keys/{id}` | Update virtual key constraints |
| `DELETE` | `/admin/keys/{id}` | Delete a virtual key + its usage history |
| `POST` | `/admin/keys/{id}/revoke` | Revoke a virtual key |
| `GET` | `/admin/keys/{id}/usage` | Per-key usage aggregate for a time range |
| `GET` | `/admin/loop-detection/sessions` | List active loop detection sessions |
| `GET` | `/admin/loop-detection/sessions/{id}` | Session detail with signal history |
| `POST` | `/admin/loop-detection/sessions/{id}/reset` | Reset session enforcement state |
| `GET` | `/admin/loop-detection/stats` | Aggregate loop detection stats |
| `PATCH` | `/admin/config/memory` | Change memory settings (merge patch with `base_revision`) |
| `GET` | `/admin/memory/entries?namespace=...` | List memory entries for a namespace (paginated, sortable) |
| `POST` | `/admin/memory/entries` | Create a memory entry (`preference`, `fact`, `context` or `decision`) |
| `PATCH` | `/admin/memory/entries/{id}` | Edit an entry's content and type |
| `DELETE` | `/admin/memory/entries/{id}` | Delete a memory entry |
| `POST` | `/admin/memory/entries/{id}/supersede` | Mark an entry superseded by another entry |
| `GET` | `/admin/memory/search` | Full-text search across namespaces with filters |
| `GET` | `/admin/memory/export` | Export every entry, superseded ones included |
| `DELETE` | `/admin/memory/namespaces/{namespace}` | Clear all entries in one exact namespace |
| `GET` | `/admin/memory/namespaces` | List namespaces that hold entries |
| `GET` | `/admin/memory/projects` | Alias of `/admin/memory/namespaces` (same response; not limited to projects) |
| `GET` | `/admin/memory/stats` | Store statistics, sensitive-protection and vector tier status |
| `POST` | `/admin/memory/consolidate` | Start a consolidation pass |
| `GET` | `/admin/memory/consolidation/status` | Latest consolidation job status |
| `POST` | `/admin/memory/qdrant/reconcile` | Run one Qdrant reconciliation pass |
| `DELETE` | `/admin/memory/qdrant/collection` | Delete the Qdrant collection and re-index every entry |
| `GET` | `/health` | Health check — reports `shutting_down` during drain |
| `GET` | `/ping` | Minimal liveness probe — always `200 pong` while the process can schedule work |
| `GET` | `/metrics` | Prometheus metrics |
| `POST` | `/v1/chat/completions` | Chat completions (streaming + non-streaming) |
| `POST` | `/v1/responses` | Responses API — create (streaming + non-streaming) |
| `GET` | `/v1/responses` | Responses API — list |
| `GET` | `/v1/responses/{response_id}` | Retrieve a stored response |
| `DELETE` | `/v1/responses/{response_id}` | Delete a stored response |
| `GET` | `/v1/responses/{response_id}/input_items` | List a response's input items |
| `POST` | `/v1/completions` | Legacy completions |
| `POST` | `/v1/embeddings` | Embeddings |
| `GET` | `/v1/models` | List available models |
| `POST` | `/v1/images/generations` | Image generation |
| `POST` | `/v1/audio/transcriptions` | Audio transcription |
| `POST` | `/v1/audio/translations` | Audio translation |
| `*` | `/v1/assistants/**` | Assistants API passthrough |
| `*` | `/v1/threads/**` | Threads & messages passthrough |
| `*` | `/v1/files/**` | Files API passthrough |
| `*` | `/v1/fine_tuning/**` | Fine-tuning API passthrough |

## How Routing Works

1. Your app requests model `"gpt-4-group"`
2. The gateway finds the matching model group
3. Providers are sorted by priority → cost → latency
4. Providers with open circuit breakers or exhausted rate limits are skipped
5. The request goes to the highest-priority available provider
6. On failure, the gateway retries with the next provider in the list
7. If a context-length error is detected, the gateway truncates and retries automatically

### Routing Strategies

Each model group accepts a `strategy` field that selects how providers within the group are ordered after health gates (circuit breakers, rate-limit cooldowns, deprecation holds, model-slot admission) have filtered the candidates: `priority` (default, priority → cost → latency), `round_robin`, `least_used`, `weighted` (per-provider `weight`, default 1, range 1–1000), or `least_latency`. Full semantics, config, and admin-UI notes: [Routing & Failover wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Routing-and-Failover).

### Circuit Breaker

Each provider has an independent circuit breaker. After `failure_threshold` consecutive failures, the circuit opens and the provider is temporarily removed from rotation. Backoff follows a configurable sequence (e.g. 5s → 10s → 20s → 40s → 300s). Circuit breakers reset on config hot-reload.

### Rate Limit Handling

When a provider returns a 429 (or a rate-limit-shaped HTTP 200 envelope from providers like Nano-GPT and OpenRouter), the gateway:

1. Fails over to the next provider immediately — no retry against the rate-limited one
2. Parses the upstream's reset signal and applies a per-provider cooldown
3. Skips the cooled-down provider in `select_provider_order` until the window expires

Signals consulted, in order of preference:

| Source | Examples |
|--------|----------|
| `Retry-After` header | seconds (`Retry-After: 60`) or RFC 2822 date |
| `retry-after-ms` header | millisecond precision (Anthropic) |
| `X-RateLimit-Reset` / `X-RateLimit-Reset-After` | epoch seconds or relative seconds (OpenAI, GitHub-style) |
| `anthropic-ratelimit-*-reset` | RFC 3339 ISO timestamps |
| `error.retry_after` / `retry_after_ms` body fields | numeric seconds / ms |
| `error.reset_at` / `reset` body fields | epoch seconds or RFC 3339 |
| Period markers in error message | "weekly limit" → 7d, "daily limit" → 24h, "hourly limit" → 1h |

The chosen cooldown is bounded by, in order: per-provider `max_rate_limit_cooldown_seconds`, the global `retry.max_rate_limit_cooldown_seconds` cap, and a hard 7-day safety backstop in the limiter.

```yaml
retry:
  # Global policy cap for rate-limit cooldowns.
  # 24h covers daily quotas without burning weekly ones.
  max_rate_limit_cooldown_seconds: 86400
  # Cooldown applied when no upstream signal is parseable.
  default_rate_limit_cooldown_seconds: 30

providers:
  - name: "nano-gpt"
    type: "openai"
    base_url: "https://nano-gpt.com/api/v1"
    api_key_env: "NANO_GPT_API_KEY"
    # Opt this provider into a 7-day cooldown for weekly quota windows.
    # Without this, "weekly limit reached" gets clamped to the 24h global cap.
    max_rate_limit_cooldown_seconds: 604800
```

Per-provider rate limiting is also enforced internally via a token bucket (`rate_limit_per_minute`), independent of upstream signals.

### Context Management

When a provider returns a context-length error, the gateway can automatically truncate the conversation and retry:

- **`remove_oldest`** — removes oldest messages, preserving system messages
- **`sliding_window`** — keeps only the N most recent messages

```yaml
context:
  enabled: true
  truncation_strategy: "remove_oldest"
  sliding_window_size: 10
  max_truncation_retries: 3
```

## Admin Panel & Dashboard

Both are embedded SPAs compiled into the binary — no external dependencies.

- **Admin** (`/admin`) — provider configuration, API key management, circuit breaker status, smart model routing (classifier, tiers, cascade, simulation), token compression & tool compression settings, persistent memory configuration & entry browser, config hot-reload
- **Dashboard** (`/dashboard`) — real-time metrics via WebSocket, provider health, in-flight request tracking (per-request phase, target provider, elapsed time), compression statistics (token & tool), persistent memory event visualizations (injection/extraction/eviction timeline, namespace activity), error logs, request log viewer

```yaml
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
```

### Admin SSO, RBAC & MFA

The shared Basic-auth credential can be replaced with per-person sign-in: OIDC single sign-on, three fixed roles (`viewer`, `operator`, `admin`), and TOTP MFA with recovery codes. State lives in a local SQLite store, and everything is off by default. An enrolled user's password login answers `mfa_required` with a single-use ticket, and the second factor is completed with `{ticket, code}` (or a recovery code) on `/admin/auth/mfa/verify`.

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

See the [Admin SSO, RBAC & MFA wiki page](https://github.com/fdanobey/OBEY-api-gateway/wiki/Admin-SSO-RBAC-MFA) for the full config reference, the role matrix, session limits, and troubleshooting.

## Responses API

The gateway exposes a native `/v1/responses` endpoint that speaks the OpenAI Responses wire format — the format used by the Codex CLI and the OpenAI SDK's `responses.create()`. Clients that hardcode the Responses shape work against any Chat-Completions-native provider in your config, because the gateway bridges the two formats in both directions.

### How It Works

1. **Inbound translation** — a Responses request (`input`, `instructions`, `max_output_tokens`, `tools`, `text.format`, `reasoning.effort`, etc.) is translated into an internal Chat Completions request.
2. **Routing** — the translated request flows through the normal model group routing (failover, circuit breakers, caching, guardrails, compression).
3. **Outbound synthesis** — the provider's Chat Completions response is synthesized back into a Responses-shaped object (`output` items, `usage`, reasoning summaries). Streaming responses are re-emitted as Responses SSE events.

### Stateful Conversations

The endpoint supports OpenAI's stateful conversation model backed by a local SQLite store:

| Field / Endpoint | Behavior |
|------------------|----------|
| `store: true` | Persist the response so it can be retrieved or chained later |
| `previous_response_id` | Continue a stored conversation without resending prior turns |
| `GET /v1/responses/{id}` | Retrieve a stored response |
| `GET /v1/responses/{id}/input_items` | List the input items for a stored response |
| `GET /v1/responses` | List stored responses |
| `DELETE /v1/responses/{id}` | Delete a stored response |

Stateful data is stored locally — no dependency on the upstream provider retaining conversation state.

### Responses API Compatibility Matrix

The table below documents exactly which Responses API request fields the gateway translates, how each maps to the Chat Completions wire format, which input item types are supported, and which capabilities are explicitly rejected with a named error. This is the authoritative reference for SDK and CLI interoperability against `/v1/responses`.

#### Supported request fields and their Chat Completions mappings

| Responses field | Chat Completions mapping | Notes |
|-----------------|--------------------------|-------|
| `model` | `model` | Passthrough; resolved through model groups (priority → cost → latency) |
| `input` (string) | single `user` message | The whole string becomes one message with `role: "user"` |
| `input` (array of items) | `messages` (per-item mapping) | Each item is translated by its type — see input item types below |
| `instructions` | leading `system` message | Prepended before any history or input; not carried over across `previous_response_id` turns |
| `previous_response_id` | loads history from `ResponsesStore` | Prior input + output items are replayed as chat messages, then new input is appended |
| `store` | persists response to `ResponsesStore` (owner-scoped) | `true`/absent persists; `store: false` skips persistence entirely |
| `metadata` | echoed in response (passthrough) | Up to 16 keys (≤64-char keys, ≤512-char values) |
| `temperature` | `temperature` | Direct passthrough |
| `top_p` | `top_p` | Direct passthrough |
| `max_output_tokens` | `max_tokens` | Renamed only |
| `truncation` | `truncation` (passthrough) | `"none"` disables gateway context truncation for the request; `"auto"`/absent retains default behavior |
| `parallel_tool_calls` | `parallel_tool_calls` | Direct passthrough |
| `tools` (function type) | `tools` (nested function format) | Flat `{type:"function",name,description,parameters,strict}` → chat `{"type":"function","function":{...}}` preserving `strict` |
| `tool_choice` | `tool_choice` | `"auto"`/`"none"`/`"required"` map to chat strings; named-function maps to `{"type":"function","function":{"name":...}}` |
| `stream` | `stream` (with injected `stream_options.include_usage`) | When `true`, the gateway injects `stream_options: {include_usage: true}` so usage arrives in the terminal event |
| `text.format` (`text`) | `response_format`: none | Plain-text format produces no `response_format` constraint |
| `text.format` (`json_object`) | `response_format`: `{type: "json_object"}` | Structured-output validation runs on the synthesized response |
| `text.format` (`json_schema`) | `response_format`: `{type: "json_schema", json_schema: ...}` | Preserves `name`, `description`, `schema`, and `strict` |
| `reasoning.effort` | `reasoning_effort` | Forwarded only when the selected model supports reasoning; otherwise omitted without error |

#### Supported input item types

| Input item type | Chat Completions mapping | Notes |
|-----------------|--------------------------|-------|
| `EasyInputMessage` (string content) | message with `role` | Content becomes a plain string message body |
| `EasyInputMessage` (parts array with `input_text`) | message with text content | `input_text` parts → `{"type":"text","text":...}` content parts |
| `EasyInputMessage` (parts with `input_image` via `image_url`) | message with `image_url` content | `image_url`/`detail` → `{"type":"image_url","image_url":{url,detail}}`; `file_id`-based images are rejected |
| `Message` (typed) | message with `role` | Same content-part translation as `EasyInputMessage` |
| `FunctionCall` | assistant message with `tool_calls` | `call_id` → chat `tool_calls[].id`; `name`/`arguments` nested under `function` |
| `FunctionCallOutput` | `tool` message | `call_id` → `tool_call_id`; content parts stringified into the message body |
| `Reasoning` items | dropped | Not replayed in subsequent turns (providers have no reasoning input channel) |

#### Rejected fields (HTTP 400 with a field-naming error)

All rejections return before any provider dispatch, with an error naming the unsupported field/tool. Rejected capabilities never degrade silently.

| Rejected field / tool | Error message pattern |
|-----------------------|-----------------------|
| `background: true` | `background mode is not supported` |
| `input_audio` content parts | `input_audio content is not supported` |
| `input_file` content parts | `input_file content is not supported` |
| `input_image` with `file_id` | `input_image.file_id is not supported` (URL-based images are supported) |
| `item_reference` inputs | `item_reference is not supported` |
| Hosted tool: `web_search` (`web_search_2025_08_26`) | `web_search tool is not supported` |
| Hosted tool: `file_search` | `file_search tool is not supported` |
| Hosted tool: `computer` / `computer_use_preview` | `computer tool is not supported` |
| Hosted tool: `code_interpreter` | `code_interpreter tool is not supported` |
| Hosted tool: `image_generation` | `image_generation tool is not supported` |
| Hosted tool: `mcp` | `mcp tool is not supported` |
| Hosted tool: `custom` | `custom tool is not supported` |
| Hosted tool: `apply_patch` | `apply_patch tool is not supported` |
| Hosted tool: `tool_search` | `tool_search tool is not supported` |
| `conversation` param | `conversation is not supported` |
| `context_management` param | `context_management is not supported` |
| `POST /v1/responses/{id}/cancel` | `background response cancellation is not supported` |
| `POST /v1/responses/compact` | `response compaction is not supported` |

#### Codex native pass-through

When the selected provider uses `auth_method: oauth` (Codex / ChatGPT backend), the gateway forwards the Responses request natively — reusing the Codex client transport and SSE line parser — without translating through Chat Completions. Codex envelope adjustments (instructions collapsing, sampling-parameter stripping, `reasoning.effort`/`summary` mapping) apply only on this path. If failover moves a request from a Codex provider to a chat-completions provider, the gateway re-synthesizes Responses events from the chat response. The client-visible event taxonomy is identical regardless of backend (Codex native or chat-synthesized).

#### Accepted-but-local-only fields

Fields such as `service_tier`, `safety_identifier`, `prompt_cache_key`, `user`, and `include[]` are accepted via the request's `#[serde(flatten)] extra` catch-all so that clients sending them do not receive a parse error, but they have no gateway-side effect. The gateway applies `include`/usage flags only where it holds the underlying data (e.g. `cached_tokens`, `reasoning_tokens`); other accepted flags are stored/echoed but not acted upon.

## Anthropic Messages API

The gateway exposes a native `/v1/messages` endpoint that speaks the Anthropic Messages wire format — the format used by Claude Code and the Anthropic SDKs. Clients that hardcode the Messages shape work against any Chat-Completions-native provider in your config, because the gateway bridges the two formats in both directions. The routes are on by default; no YAML configuration is needed.

### Connect Claude Code

Two environment variables point Claude Code at the gateway:

```bash
export ANTHROPIC_BASE_URL=http://<gateway-host>:8080
export ANTHROPIC_AUTH_TOKEN=<virtual key>
```

Set `ANTHROPIC_AUTH_TOKEN` to a virtual key (`vk_…`) created through the admin API or the admin panel's **Virtual Keys** tab (see [Virtual Key Management](#virtual-key-management)); with `virtual_keys.enforcement: required`, Claude Code cannot reach the gateway without one:

```bash
curl -X POST http://localhost:8080/admin/keys \
-H 'Content-Type: application/json' \
-d '{"name":"claude-code"}'
```

Authentication accepts `Authorization: Bearer <vk_…>` on every route; the Anthropic-style `x-api-key: <vk_…>` header is additionally accepted on `/v1/messages` and `/v1/messages/count_tokens` only (Bearer wins when both are present).

Requests routed to a Bedrock Mantle Messages-family provider (`anthropic.claude*` model IDs on the bedrock-mantle endpoint) bypass translation: the exact client JSON is forwarded natively with the client's `anthropic-version` and `anthropic-beta` headers passed through verbatim, and the upstream Anthropic wire (JSON or SSE) is relayed unchanged.

### Anthropic Messages Compatibility Matrix

The table below documents which Messages request capabilities the gateway translates, and which are explicitly rejected with a field-naming error before any provider dispatch. Unsupported capabilities never degrade silently.

| Capability | Status | Notes |
|------------|--------|-------|
| `text` content blocks | Supported | Plain string and typed-block content |
| `image` content blocks | Supported | Base64 sources become `data:` URLs; URL sources pass through |
| `tool_use` / `tool_result` blocks | Supported | Multi-turn tool history maps to chat `tool_calls` / `tool` messages |
| `thinking` + replayed `thinking` / `redacted_thinking` | Supported | `thinking` config feeds reasoning-compat controls; replayed blocks preserved verbatim (strip/preserve on model change follows [Reasoning-State Failover Compatibility](#reasoning-state-failover-compatibility)) |
| `system` (string or text-block array) | Supported | Becomes a single leading system message |
| `stop_sequences` | Supported | Maps to chat `stop`; a hit maps back to `stop_reason: "stop_sequence"` |
| `tool_choice` (incl. `disable_parallel_tool_use`) | Supported | `auto`/`any`/`none`/`tool` map to chat equivalents |
| Hosted tools (`web_search`, `computer`, `code_execution`, `text_editor`, `bash`, `mcp_connector`) | Rejected 400 | `tool type '<name>' is not supported` — error names the tool |
| `document` content blocks | Rejected 400 | `content block type 'document' is not supported` |
| `context_management` | Rejected 400 | `context_management is not supported` |
| `pause_turn` stop reason | Never synthesized | Synthesized stop reasons are `end_turn`, `max_tokens`, `stop_sequence`, `tool_use`, and `refusal` |
| Subscription OAuth (Claude Pro/Max accounts) | Intentionally unsupported | See the security note below |

### Security note: subscription OAuth

Claude/Anthropic subscription OAuth login (Claude Pro/Max accounts) is intentionally unsupported. Anthropic bans accounts that route subscription credentials through third-party gateways; upstream provider authentication uses API keys only, exactly like every other gateway feature. Virtual keys are the supported credential for the Messages front door.

## Assistants API

The gateway includes a full local implementation of the OpenAI Assistants API — no upstream proxy required. All data is stored in a dedicated SQLite database (`assistants.db`, created automatically alongside your logging database).

### Supported Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/v1/assistants` | Create an assistant |
| `GET` | `/v1/assistants` | List assistants |
| `GET` | `/v1/assistants/{id}` | Retrieve an assistant |
| `POST` | `/v1/assistants/{id}` | Modify an assistant |
| `DELETE` | `/v1/assistants/{id}` | Delete an assistant |
| `POST` | `/v1/threads` | Create a thread (optional initial messages) |
| `GET` | `/v1/threads` | List threads |
| `GET` | `/v1/threads/{id}` | Retrieve a thread |
| `POST` | `/v1/threads/{id}` | Modify a thread |
| `DELETE` | `/v1/threads/{id}` | Delete a thread (cascades) |
| `POST` | `/v1/threads/{id}/messages` | Create a message |
| `GET` | `/v1/threads/{id}/messages` | List messages |
| `GET` | `/v1/threads/{id}/messages/{msg_id}` | Retrieve a message |
| `POST` | `/v1/threads/{id}/messages/{msg_id}` | Modify a message |
| `DELETE` | `/v1/threads/{id}/messages/{msg_id}` | Delete a message |
| `POST` | `/v1/threads/{id}/runs` | Start a run |
| `GET` | `/v1/threads/{id}/runs` | List runs |
| `GET` | `/v1/threads/{id}/runs/{run_id}` | Get run status |
| `POST` | `/v1/threads/{id}/runs/{run_id}/cancel` | Cancel a run |
| `GET` | `/v1/threads/{id}/runs/{run_id}/steps` | List run steps |
| `POST` | `/v1/files` | Upload a file |
| `GET` | `/v1/files` | List files |
| `GET` | `/v1/files/{file_id}` | Get file metadata |
| `GET` | `/v1/files/{file_id}/content` | Download file content |
| `DELETE` | `/v1/files/{file_id}` | Delete a file |

### Multi-Tenant Isolation

When virtual keys are enabled, each `vk_` key gets its own isolated namespace. Assistants, threads, messages, and files created by one key are invisible to another. Resource quotas are enforced per-owner:

| Resource | Limit |
|----------|-------|
| Threads per owner | 1,000 |
| Messages per thread | 10,000 |
| Files per owner | 1,000 |
| File storage per owner | 256 MB |
| Single file size | 4 MB |

### Run Execution

When a run is started, the gateway builds a chat completion request from the thread's messages plus the assistant's instructions, then routes it through the normal model group routing (with failover, circuit breakers, etc.). The assistant's `model` field maps to a configured model group name.

> **Note:** Tool action execution (model calling tools mid-run and returning results iteratively) is not yet supported. Runs that require tool outputs will complete with `requires_action` status.

## Desktop / System Tray Mode

When built with `--features tray` on Windows, the binary runs as a desktop application:

- First launch shows a splash screen, starts the gateway, and opens the dashboard
- Subsequent launches start silently in the system tray
- Tray menu provides quick access to Dashboard, Admin, server status, and Quit
- Single-instance guard prevents duplicate processes
- Optional Windows login startup entry

On first run, a fresh tray build writes a default `config.yaml` with `server.host: "127.0.0.1"` — a local-only bind. With a loopback bind and admin auth not explicitly enabled, the admin panel and dashboard resolve to loopback-open mode: they are reachable only from the local machine and require no login. Existing config files are never modified by bootstrap; headless (non-tray) builds still default to `0.0.0.0`.

To expose the gateway on the LAN, deliberately set `server.host: "0.0.0.0"` and either enable admin auth (`ADMIN_USERNAME`/`ADMIN_PASSWORD` env vars) or set the `allow_unauthenticated_non_loopback` acknowledgment in the admin auth section. Non-loopback binds without credentials fail closed to login-required — except legacy configs with no admin auth section at all, which stay open with startup warnings (the `allow_unauthenticated_non_loopback` acknowledgment keeps such binds open deliberately). If the tray detects an existing `0.0.0.0` config that locks the admin panel out, it shows a one-time-per-start toast explaining how to fix it.

## Project Structure

```
.
├── Cargo.toml                        # Workspace manifest
├── Dockerfile                        # Container image (used by Railway)
├── railway.toml                      # Railway build/deploy + healthcheck config
├── crates/
│   └── ai-gateway/
│       ├── Cargo.toml                # Crate manifest & dependencies
│       ├── build.rs                  # Windows resource embedding
│       ├── config.example.yaml       # Reference configuration
│       ├── tests/                    # Integration & property test suites
│       └── src/
│           ├── main.rs               # Entry point, CLI, tray bootstrap
│           ├── lib.rs                # Public module exports
│           ├── config/               # Config structs & validation
│           ├── gateway/              # HTTP server, middleware, route handlers
│           ├── router/               # Provider selection, circuit breaker, rate limiter
│           ├── providers/            # Provider implementations (8 providers)
│           ├── context/              # Context window management & truncation
│           ├── guardrail/            # Guardrail pipelines: PII redaction/re-injection, regex, Presidio, semantic, refusal detection & failover
│           ├── loop_detection/      # Agent loop detection: multi-signal scoring, graduated enforcement, session management, admin API
│           ├── cache/                # Response caching: in-memory exact-match (tier 1) + optional Qdrant semantic (tier 2)
│           ├── admin/                # Admin panel routes & embedded UI
│           ├── dashboard/            # Dashboard routes & WebSocket metrics
│           ├── logger/               # SQLite request logging
│           ├── metrics/              # Prometheus metrics
│           ├── oauth/                # OpenAI OAuth 2.0 login (PKCE flow)
│           ├── reasoning_compat/     # Reasoning-state failover compat: carrier detection, strip policy, param normalization, cost attribution
│           ├── codex/               # Codex backend: Chat Completions → Responses API translation, model discovery, instructions store, web search
│           ├── responses/           # Responses API front door: inbound Responses→Chat translation, response/stream synthesis, SQLite stateful store
│           ├── virtual_keys/         # Virtual key management (auth, budgets, rate limits, usage, admin API)
│           ├── compression/          # Token compression engines & pipelines
│           ├── tool_compression/     # Tool definition compression: 12-stage pipeline, provider-aware middleware
│           ├── structured_output/    # JSON Schema response validation with retry
│           ├── smart_routing/       # Smart model routing: complexity classification (heuristic/ML/LLM/JEV/Laya via shared System One core), tier selection, cascade, A/B testing
│           ├── assistants/          # OpenAI Assistants API: local SQLite-backed CRUD for assistants, threads, messages, runs, files
│           ├── active_requests.rs   # Live in-flight request registry for dashboard phase tracking
│           ├── request_body_limit.rs # Dynamic per-request body size enforcement (hot-reloadable)
│           ├── runtime_limits.rs    # Lock-free atomic snapshot of hot-reloadable per-request limits + global request-deadline middleware
│           ├── memory/               # Persistent memory store: extraction, injection, decay, namespaces, Qdrant
│           ├── secrets.rs            # API key encryption/decryption
│           ├── description_utils.rs  # Shared description/schema text helpers
│           ├── error/                # Error types & HTTP status mapping
│           ├── models/               # OpenAI-compatible data models
│           └── tray/                 # Windows system tray (feature-gated)
├── scripts/
│   ├── build-release.ps1             # Release packaging script
│   ├── build-installer.ps1           # Inno Setup installer build
│   ├── bump-version.ps1              # Version bump helper
│   ├── installer.iss                 # Inno Setup configuration
│   ├── sync-bedrock-fallback.ps1     # Refresh bundled Bedrock model catalog
│   ├── sync-nvidia-nim-fallback.ps1  # Refresh bundled NVIDIA NIM model catalog
│   └── fixtures/                     # Catalog fixtures for the sync scripts
├── Assets/                           # Icons and logos
├── docs/agents/                      # Agent workflow docs (issue tracker, domain model)
├── wiki/                             # Documentation wiki sources
├── AGENTS.md                         # Build/test conventions for contributors & agents
├── LICENSE                           # MIT license
├── NOTICE                            # Third-party attribution
└── .github/workflows/
    ├── release.yml                   # CI/CD: build + GitHub Release on tag
    ├── sync-bedrock-fallback.yml      # Scheduled Bedrock catalog refresh
    └── sync-nvidia-nim-fallback.yml   # Scheduled NVIDIA NIM catalog refresh
```

## Technologies

| Category | Technology |
|----------|-----------|
| Language | Rust (2021 edition) |
| Async runtime | Tokio |
| Web framework | Axum + Tower middleware |
| HTTP client | Reqwest |
| Database | SQLite (rusqlite, bundled) |
| Vector DB | Qdrant (optional, for semantic cache & memory) |
| Concurrency | DashMap (lock-free caches, registries) |
| ML inference | ONNX Runtime (`ort`) + `tokenizers` — ML classifier & perplexity engine |
| Tokenization | tiktoken-rs |
| Schema validation | jsonschema (structured output) |
| Crypto | ring + base64 |
| TLS | rustls via axum-server |
| AWS | aws-sdk-bedrockruntime + aws-sdk-bedrock + aws-config |
| CLI | clap |
| Logging | tracing + tracing-subscriber |
| Asset embedding | rust-embed |
| Windows tray (feature-gated) | tray-item + winit + winrt-notification |
| Testing | proptest, wiremock, tempfile |
| CI/CD | GitHub Actions |
| Installer | Inno Setup 6 |

## Building for Release

```powershell
# Full release package (binary + assets + zip)
powershell -ExecutionPolicy Bypass -File ./scripts/build-release.ps1

# Release package + Windows installer
powershell -ExecutionPolicy Bypass -File ./scripts/build-installer.ps1
```

The release profile is optimized for size and performance:

```toml
[profile.release]
opt-level = 3
lto = true
strip = true
codegen-units = 1
panic = "abort"
```

## Testing

```bash
cargo test -p ai-gateway               # All tests (fast profile)
cargo test -p ai-gateway <test_name>   # Single test
cargo test -p ai-gateway -- --nocapture # With output
cargo test -p ai-gateway -- --ignored  # Wall-clock latency budget tests
PROPTEST_CASES=64 cargo test -p ai-gateway  # Lower property-test case count
```

Tests use `tower::ServiceExt::oneshot()` for integration testing (no port binding) and `proptest` for property-based validation of config parsing and input handling. Every `GatewayServer::new` opens SQLite databases, so tests redirect them into unique temp directories (`common::isolate_databases`) to avoid lock contention when running in parallel.

Wall-clock budget tests are marked `#[ignore]` and only run with `--ignored`: startup under 2s and forwarding overhead under 10ms (`performance.rs`), guardrail pre-call and streaming assembly budgets (`guardrail_timing.rs`).

Builds must be clean — zero errors and zero warnings:

```bash
cargo check -p ai-gateway --all-targets
cargo clippy -p ai-gateway
```

## Security

### Secrets: use the encrypted key store, not environment variables

Environment variables are convenient for initial setup but are the weakest place to keep long-lived provider keys — they leak into `docker inspect`, crash dumps, platform dashboards, and child processes. The gateway's encrypted key store encrypts provider keys at rest with a machine-local master key and is the recommended storage once you move past a first deployment.

The master key lives in the data directory, so mount a persistent volume on `AI_GATEWAY_DATA_DIR` when running in containers — otherwise the master key is regenerated on every redeploy and previously saved `api_key_encrypted` values can no longer be decrypted:

```bash
docker run -d \
  -v ai-gateway-data:/data \
  ... # rest of the docker run command from Quick Start
```

On ephemeral platforms (Railway, Zeabur, and similar), the volume note in [Quick Start](#quick-start) covers the same requirement. Plain env vars (`OPENAI_API_KEY`, etc.) remain supported and never touch the encrypted store — fine for trying things out, not what you want holding your production keys.

### Firewall guidance for non-loopback binds

When the gateway binds a non-loopback address (LAN deployments, `0.0.0.0`, container ports), the admin panel and dashboard become reachable from every machine that can reach the gateway. The gateway warns loudly at startup and in the UI, but a warning is not a boundary — put one up:

- Prefer `admin.security_mode: authenticated` (Basic auth via `admin.auth.username_env`/`password_env`) or explicit `admin.auth` credentials whenever the bind is not loopback-only.
- If the panel must stay open on a trusted LAN, `admin.security_mode: open-opt-in` records that as a deliberate choice; `open-warned-legacy` is what an old config without an `admin.auth` section resolves to.
- Check `GET /admin/security-status` for the currently resolved mode (`{mode, unauthenticated_non_loopback}`).
- At the network layer, restrict the gateway port (default 8080) to the hosts that legitimately need `/v1`, and keep admin/dashboard unreachable from untrusted segments — a firewall rule beats a warning.

### Supply-chain checks

CI runs [cargo-deny](https://github.com/EmbarkStudios/cargo-deny) on every pull request (see [`deny.toml`](deny.toml)) checking RustSec advisories, duplicate/denied crates, license allowlist, and dependency sources against the committed `Cargo.lock`. For the same advisory coverage locally:

```bash
cargo install cargo-audit
cargo audit
```

A test (`tests/supply_chain.rs`) asserts `Cargo.lock` stays committed and non-empty so the gates always check the exact resolved dependency set.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes — match the existing code style and patterns
4. Run `cargo test -p ai-gateway` and ensure all tests pass
5. Run `cargo clippy -p ai-gateway` for lint checks
6. Submit a pull request

### Guidelines

- Keep patches focused and minimal
- Pin dependency versions; justify new dependencies
- Use environment variables for secrets — never hardcode API keys
- Add tests for new routing logic or provider implementations
- Property-based tests (`proptest`) are preferred for input validation

## License

This project is licensed under the [MIT License](LICENSE).

---

## Troubleshooting

| Symptom | Likely Cause | Fix |
|---------|-------------|-----|
| `Connection refused` on startup | Port already in use | Change `server.port` in config or stop the conflicting process |
| Provider returns 401 | API key not resolved | Check that `api_key_env` matches an exported env var, or use the Admin UI to set it |
| All providers circuit-broken | Sustained upstream failures | Use `/admin/config/reload` to reset breakers, or check provider status pages |
| Provider hammered with 429s every few minutes | Weekly-quota provider (Nano-GPT etc.) capped at the 24h global default | Set `max_rate_limit_cooldown_seconds: 604800` on that provider so its cooldown can extend to a full week when the upstream signals "weekly limit reached" |
| Context-length errors loop | Truncation disabled or max retries hit | Enable `context.enabled: true` and increase `max_truncation_retries` |
| Dashboard shows no data | WebSocket blocked by proxy | Ensure your reverse proxy passes `Upgrade: websocket` headers |
| Cache Hit Rate stuck on `N/A` | Zero eligible requests observed yet | `N/A` means the cache has never been consulted. Send two identical requests with `temperature ≤ 0.15` and `n: 1`. Tool-using requests are eligible too. |
| Agent gets 429 with `loop_detected` | Loop detection hard-stop triggered | The agent is stuck in a repetitive loop. Reset the session via `POST /admin/loop-detection/sessions/{id}/reset`, or adjust thresholds/consecutive counts. Check the `dominant_signal` field for the root cause. |
| `x-loop-warning` header appearing | Loop confidence is elevated | Not blocking yet — the agent is showing repetitive patterns. Monitor the dominant signal. If false-positive, raise thresholds or lower the relevant signal weight. |
| Timeout on large prompts | `total_timeout_seconds` too low for model | Increase the provider's `total_timeout_seconds`. For thinking models (o1, o3, DeepSeek-R1), also check `ttfb_timeout_seconds` — these models need longer to start responding |

## Reasoning-State Failover Compatibility

Multi-turn conversations that carry provider reasoning state (Anthropic `thinking`/`redacted_thinking` blocks, DeepSeek `reasoning_content`, OpenRouter `reasoning` fields) fail over safely: signed thinking blocks are preserved verbatim on same-model continuations and stripped on any model transition, so failover never triggers provider 400s. Reasoning parameters are normalized per target family (`reasoning_effort` <-> `thinking.budget_tokens` <-> `thinking:{type:"adaptive"}` <-> `reasoning:{max_tokens}`), replacing the hardcoded Bedrock `budget_tokens:4096`. Reasoning tokens (including invisible ones) are priced, logged (`reasoning_tokens`, `reasoning_compat_actions` columns), and exposed in per-provider metrics.

```yaml
reasoning_compat:
 enabled: true                    # false = exact legacy passthrough
 strip_on_model_change: true
 attribute_reasoning_cost: true
 conversation_model_affinity: true # prefix-hash affinity drives preserve/strip
 effort_budget_map: { minimal: 1024, low: 2048, medium: 8192, high: 16384, xhigh: 32768 }
 per_provider: {}                 # optional per-provider overrides
```

Per-model overrides: `reasoning_family`, `reasoning_parameter`, `accepted_efforts`, `cost_per_million_reasoning_tokens` on each model entry. All controls are also available in the admin panel (Routing page). Tests: `cargo test -p ai-gateway --lib reasoning_compat`, `--test reasoning_failover_compat`, `--test reasoning_compat_property`.

### Reasoning Model Catalog

The gateway ships a reasoning capability catalog, generated from public model metadata and embedded in the binary at compile time. The fixture lives at `scripts/fixtures/reasoning/catalog.json` and is produced by `scripts/sync-reasoning-catalog.ps1`, which merges models.dev and OpenRouter metadata (models.dev wins on accepted effort sets, OpenRouter on mandatory/default effort). A GitHub Actions workflow (`.github/workflows/sync-reasoning-catalog.yml`) re-runs the sync weekly and opens a drift PR against `development` whenever the generated catalog changes; the fixture is also validated offline on every CI run.

Each catalog row records a model's reasoning family, the parameter shape it accepts (`reasoning_effort`, `thinking.budget_tokens`, `thinking:{type:"adaptive"}`, `reasoning:{max_tokens}`), whether the reasoning parameter is mandatory, the provider's default effort, the accepted effort set, and effort aliases.

Resolution precedence, per model:

1. Config override: `reasoning_family`, `reasoning_parameter`, and `accepted_efforts` on the model entry.
2. The catalog entry for the model, when one exists.
3. Name heuristics (`classify_family`) plus the family's default parameter shape.

**Effort mapping policy.** When the selected model constrains its accepted efforts, the client's requested effort is mapped onto that set: an exact match is forwarded unchanged, then catalog aliases (for example GLM's `low → high`), then the nearest value on the ordinal scale `none < minimal < low < medium < high < xhigh < max` (highest at-or-below the request, otherwise the lowest above it). A thinking-on request never silently becomes `none`; if the nearest value would be `none`, it is raised to the lowest accepted thinking-on effort. An explicit client `reasoning_effort: "none"` is forwarded when the model accepts it and otherwise downgraded to the lowest thinking-on effort with a log line. When a model requires the reasoning parameter and the catalog names a default effort, that default is injected if the client sent no reasoning parameter at all.

The new `accepted_efforts` knob (per model, optional) lists the effort values the model accepts, from the vocabulary `none, minimal, low, medium, high, xhigh, max`. It is also editable in the admin panel as **Accepted Reasoning Efforts** in the model editor; blank means the catalog default applies.

**Models the catalog misses.** For a model with no catalog entry, set `reasoning_family`, `reasoning_parameter`, and `accepted_efforts` on its model entry to pin the classification explicitly, or leave them blank and rely on the name-heuristic fallback. The catalog fails open: a malformed or missing fixture entry is skipped with a warning and lookups fall back to heuristics, so catalog defects degrade routing accuracy but never fail a request.
