# Free Tier Stacking

OBEY API Gateway can stack zero-cost inference tiers from several providers behind ordinary `openai`-type provider entries, sign in where the provider supports it, discover each provider's free models automatically, and fail over between them when a free quota runs out. This page covers setup for each preset, what the gateway does and does not know about your quotas, and the data-handling caveats you accept when routing through these providers.

One correction to an earlier premise first: **only Kilo and OrcaRouter offer OAuth** (RFC 8628 device flow). Cloudflare Workers AI, BazaarLink, and Kado have no login flow at all — they authenticate with dashboard-issued API tokens you paste into the admin panel.

---

## Presets

A preset is selected with `free_tier_preset` on a `provider_type: openai` provider entry. Five presets exist:

| Preset | Authentication | Default `base_url` | Free-model rule |
|---|---|---|---|
| `kilo` | Device OAuth (RFC 8628) | `https://ai-gateway.kilo.ai/api/v1` | `:free` suffix or `kilo-auto/free` |
| `orca-router` | Device OAuth (RFC 8628) | `https://api.orcarouter.ai/v1` | `-free` suffix or `orcarouter/free` |
| `cloudflare-workers-ai` | API token | none — account-scoped `base_url` required | every catalog entry |
| `bazaarlink` | API token | `https://api.bazaarlink.ai/v1` | `auto:free` |
| `kado` | API token | `https://api.kado.so/v1` | every catalog entry |

Default base URLs are applied automatically when `base_url` is unset, except for Cloudflare Workers AI (see below).

---

## Configuration

### Kilo (device OAuth)

```yaml
providers:
- name: "kilo-free"
  type: "openai"
  free_tier_preset: "kilo"
```

`base_url` defaults to `https://ai-gateway.kilo.ai/api/v1` and `auth_method` is derived as `device-oauth`. Do not set either by hand, and do not add `api_key_env` or `api_key_encrypted` — validation rejects both on device-oauth presets.

### OrcaRouter (device OAuth)

```yaml
providers:
- name: "orca-free"
  type: "openai"
  free_tier_preset: "orca-router"
```

`base_url` defaults to `https://api.orcarouter.ai/v1`. The same no-API-key rule applies.

### Cloudflare Workers AI (API token)

Cloudflare's Workers AI REST endpoint is account-scoped, so there is no default base URL. Set it explicitly:

```yaml
providers:
- name: "cf-workers-free"
  type: "openai"
  free_tier_preset: "cloudflare-workers-ai"
  base_url: "https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1"
  api_key_env: "CF_API_TOKEN" # or paste the token in the admin panel
```

### BazaarLink and Kado (API tokens)

```yaml
providers:
- name: "bazaarlink-free"
  type: "openai"
  free_tier_preset: "bazaarlink"
  api_key_env: "BAZAARLINK_API_TOKEN"

- name: "kado-free"
  type: "openai"
  free_tier_preset: "kado"
  api_key_env: "KADO_API_TOKEN"
```

### Validation rules

Configuration fails loudly rather than guessing:

- An unknown `free_tier_preset` value is rejected, naming the allowed set.
- `free_tier_preset` is only accepted on `provider_type: openai`.
- `auth_method: device-oauth` on a plain `openai` provider without a preset is rejected. Operators never set `auth_method` on a preset provider; the preset derives it.
- Device-oauth presets (`kilo`, `orca-router`) must not carry `api_key_env` or `api_key_encrypted`.
- Token presets (`cloudflare-workers-ai`, `bazaarlink`, `kado`) must have a resolvable key, must not set `auth_method: device-oauth`, and Cloudflare Workers AI must carry the account-scoped `base_url` shown above.

---

## Authentication

### Kilo: device OAuth with rotating refresh tokens

Kilo is the only preset with a full OAuth token lifecycle:

1. On the first login, the gateway registers itself with Kilo via RFC 7591 dynamic client registration and persists the public `client_id`; registration runs at most once per installation.
2. The login itself is an RFC 8628 device grant with scope `kilo-gateway:inference`, started from the device modal in the admin panel: it shows a verification URL and a user code, you approve in a browser, and the gateway completes the exchange.
3. Refresh tokens rotate. Every login or refresh writes the rotated refresh token to the encrypted store before the new access token is served. A background loop refreshes within a 5-minute pre-expiry window; a dead refresh chain marks the session expired and wipes the store, so you sign in again.
4. After login and after each refresh, the gateway probes the provider's `/models` endpoint with the new token; only a passing probe marks the session ready.

### OrcaRouter: device flow that mints an API key

OrcaRouter's device flow looks like Kilo's from the admin panel (verification URL + user code), but the outcome differs: on approval, OrcaRouter mints a long-lived `sk-orca-...` API key. That key does not expire, so there is no refresh loop. Logout deletes the key from the encrypted store; an upstream 401/403 flips the session to needs-relogin while keeping the stored key until you sign in again or log out.

### Cloudflare Workers AI, BazaarLink, Kado: pasted API tokens

These three have no OAuth. Create a token in the provider's dashboard and paste it into the preset card in the admin panel. Before saving, the gateway validates the token server-side by probing the provider's `/models` endpoint with it (5-second budget). The token is then stored through the existing encrypted `api_key_encrypted` mechanism, like any other provider key; the validation probe itself never persists or logs the key.

---

## Admin Panel

The Providers tab has a Free Tier section with one card per preset. Each card offers device sign-in (Kilo, OrcaRouter) or an add-key form (the token presets), shows a status badge, the quota state, the preset's free-model chips, a docs link, and — where one exists — the data-handling caveat, next to the sign-in control.

"Stack free tiers" at the top of the section builds an ordinary model group named `free-tier-stack` from your authenticated presets. It needs at least two; with fewer, the preview and apply endpoints answer 400. The group is a regular `model_groups` entry written through the normal validated config-save pipeline, so you can edit or remove it like any other group. For Cloudflare Workers AI and Kado, where every catalog model is free, the stack dialog asks you to pick the model to route to.

---

## Admin Endpoints

```text
POST /admin/free-tier/{preset}/login     # start device-flow login (OAuth presets only)
POST /admin/free-tier/{preset}/cancel    # cancel a pending login
POST /admin/free-tier/{preset}/logout    # wipe stored credentials for the preset
GET  /admin/free-tier/{preset}/status    # session state and token expiry
POST /admin/free-tier/{preset}/validate  # server-side token probe (API-token presets only)
GET  /admin/free-tier/{preset}/models    # free-model chips source and catalog status
GET  /admin/free-tier/{preset}/usage     # usage snapshot (see Quota Visibility below)
POST /admin/free-tier/stack/preview      # read-only preview of the stack model group
POST /admin/free-tier/stack/apply        # write the free-tier-stack model group
```

`login` and `validate` are mutually exclusive per preset: OAuth presets answer 400 on `validate`, token presets answer 400 on `login`. The token for `validate` travels in the JSON body only — a token in the query string is rejected before any outbound request.

---

## Free-Model Discovery

Each preset has a catalog sync that fetches the provider's `/models` endpoint every 24 hours and caches only the free subset, filtered with the preset's own rule (see the table above). Free models surface in `/v1/models` tagged with the provider that carries the preset.

There are no hard-coded fallback model lists: the catalog is empty until the first successful fetch, and a failed fetch keeps serving the last known good catalog and raises a `fetch_failed` flag visible on the preset card. While a device-oauth preset is unauthenticated, or a token preset has no key, the fetch skips and retries on the next tick.

---

## Quota-Aware Stacking

Free tiers run out, and each provider signals it in its own error envelope. The gateway recognizes the quota class per preset and reacts without tripping circuit breakers — an exhausted free quota is a pause, not a broken provider:

| Signal | Class | Reaction |
|---|---|---|
| HTTP 429 from any preset | Rate limit | Cool the provider down (upstream `Retry-After` if sent, else 60 s) and fail over; no same-provider retry, no breaker failure |
| Kilo body with `error_type` `rate_limit_exceeded` or `account_quota` | Rate limit | Same as above |
| OrcaRouter `free_rate_limited` without a prompt-ish `metadata.reason` | Rate limit | Same as above |
| OrcaRouter `free_rate_limited` with a prompt-ish reason (e.g. `prompt_too_long`) | Prompt cap | Fail over immediately with NO cooldown — the limit is request-specific, so the provider stays eligible for the next request |

Both quota classes are recorded as last-known state on the preset's usage tracker (timestamp, reason, retry-after). In a stacked model group, a cooled preset is skipped and the request lands on the next free provider.

---

## Quota Visibility

Know what the quota display can and cannot tell you. None of the five providers currently emit rate-limit response headers, so the usage windows the gateway normally parses (short/weekly request and token counts) are **absent rather than fabricated** — a card shows no numbers it did not actually observe.

What you get is reactive state, not a live quota meter:

- the last quota rejection (when it happened, the reason, the retry-after the upstream sent), and
- the provider cooldown currently in effect, with the seconds remaining.

A card that has never seen a rejection shows no usage data at all. It cannot tell you how much quota remains before you hit the limit, because the providers do not expose that.

---

## Data-Handling Caveats

Free tiers come with strings attached. The gateway shows these on the admin cards:

| Preset | Caveat |
|---|---|
| `kilo` | Free models may train on your prompts (NVIDIA trial terms) |
| `bazaarlink` | Injects an advertising header into responses |
| `kado` | Injects a non-removable sponsor string server-side |
| `orca-router`, `cloudflare-workers-ai` | No known caveat |

Route accordingly: do not send confidential traffic through a preset whose caveat your data-handling policy forbids. If you need contractual retention guarantees, use attested providers with [Zero Data Retention](Zero-Data-Retention) enforcement instead.

---

## Credential Storage

Device-oauth tokens (Kilo access/refresh tokens, the OrcaRouter API key) are encrypted at rest with the master key (`enc-v2` AES-256-GCM envelopes) and redacted in all logs and API responses. Logout wipes the preset's encrypted store; Kilo's logout keeps only the public `client_id` so the next login reuses the RFC 7591 registration.

Token presets store their pasted keys through the same encrypted `api_key_encrypted` mechanism as every other provider key.

If no master key is available, the gateway still starts and routes normally — free-tier device OAuth is simply unavailable, and requests to those presets fail over.

---

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Config save rejected: unknown `free_tier_preset` | The preset name is misspelled. Use one of `kilo`, `orca-router`, `cloudflare-workers-ai`, `bazaarlink`, `kado`. |
| Config save rejected: preset requires `provider_type: openai` | `free_tier_preset` sits on a non-openai provider. Presets only apply to openai-type entries. |
| Config save rejected: device-oauth preset with an API key | Remove `api_key_env`/`api_key_encrypted` from `kilo`/`orca-router` providers; they authenticate through the OAuth token store. |
| Cloudflare Workers AI config rejected | Set the account-scoped `base_url` (`https://api.cloudflare.com/client/v4/accounts/<account_id>/ai/v1`). There is no default. |
| Token preset save rejected: no resolvable key | Paste a token in the preset card or set `api_key_env`. Token presets require a static credential. |
| Login returns 400 on a token preset | Cloudflare Workers AI, BazaarLink, and Kado have no OAuth. Use the add-key form / `validate` endpoint instead. |
| Free models missing from `/v1/models` | The catalog is empty until the first fetch succeeds (24 h cadence, retried on failure). For device-oauth presets, sign in first; for token presets, configure a key. The card's catalog status shows `fetch_failed` and the last error. |
| Quota card shows no usage numbers | Expected. These providers send no rate-limit headers; the card only shows last-known rejection state and active cooldowns. |
| Stack builder answers 400 | "Stack free tiers" needs at least two authenticated presets. Sign in or add keys for another preset first. |
| Free-tier OAuth unavailable after start | The gateway started without a master key. Configure the master key and restart; the rest of the gateway is unaffected. |

---

## Next Steps

- [GitHub Copilot Provider](GitHub-Copilot-Provider) — the device-flow provider family the Kilo/OrcaRouter login mirrors
- [OAuth & Codex](OAuth-and-Codex) — the OpenAI OAuth flow and token lifecycle
- [Providers](Providers) — provider configuration reference
- [Routing & Failover](Routing-and-Failover) — how stacked free-tier candidates participate in failover
- [Zero Data Retention](Zero-Data-Retention) — enforcement for retention-sensitive traffic
