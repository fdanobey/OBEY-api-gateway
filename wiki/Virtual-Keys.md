# Virtual Key Management

Virtual keys (`vk_…`) authenticate individual callers to the gateway without sharing real provider credentials. Each key carries its own budgets, rate limits, model-access rules, and expiry — all enforced at the proxy layer before requests reach upstream providers.

---

## Why Virtual Keys?

- **Multi-tenant usage tracking** — see who's spending what
- **Cost control** — per-caller USD and token budgets with automatic enforcement
- **Access governance** — restrict which model groups a caller can use
- **Credential isolation** — callers never see your real provider keys
- **Revocation** — instantly disable a compromised key without rotating provider secrets

---

## Enforcement Modes

Enforcement is opt-in and defaults to `disabled`:

```yaml
virtual_keys:
  enforcement: disabled       # disabled | optional | required
  database_path: "./keys.db"  # Dedicated key/usage store (SQLite)
```

| Mode | Behavior |
|------|----------|
| `disabled` (default) | Virtual keys are ignored; requests route with provider keys directly |
| `optional` | Requests with a `vk_` bearer token are validated and tracked; requests without one pass through |
| `required` | Every proxied request must present a valid virtual key (else `401`) |

---

## Enforcement Pipeline

The pipeline runs in order for each request:

```
Authenticate → Model Access → Budget Check → Rate Limit → Forward → Record Usage
```

1. **Authenticate** — validate the `vk_` token exists and isn't expired/revoked
2. **Model Access** — check the requested model against the key's whitelist
3. **Budget Check** — verify USD/token spend hasn't exceeded limits
4. **Rate Limit** — enforce RPM/TPM token buckets
5. **Forward** — route to provider
6. **Record Usage** — capture spend and tokens from the provider response

---

## Per-Key Constraints

| Constraint | Description | Enforcement |
|------------|-------------|-------------|
| `budget_limit_usd` | Cumulative USD spend cap (`0.01`–`999,999,999.99`) | `429` when reached |
| `token_budget` | Cumulative token cap (input + output) | `429` when reached |
| `budget_window` | `daily` / `weekly` / `monthly` reset window (omit for lifetime) | Auto-resets |
| `requests_per_minute` | Per-key RPM token-bucket | `429` + `Retry-After` |
| `tokens_per_minute` | Per-key TPM rolling 60s window; `1`–`10,000,000` on create, `1`–`100,000,000` on update | `429` + `Retry-After` |
| `model_access` | Whitelist of model group names (omit = allow all) | `403` on denial |
| `expires_in` | `never`, `1_year`, `6_months`, `3_months`, `1_month`, `2_weeks`, `1_week`, `3_days`, `1_day` | `403` after expiry |
| `max_output_tokens` | Hard ceiling on output tokens per request (ceiling-only: lowers or injects, never raises) | Clamps request's output field |

Editing a key keeps its stored `tokens_per_minute` intact: the update ceiling (`100,000,000`) is intentionally higher than the create ceiling (`10,000,000`), so saving an edit to a key that already holds a high TPM value never fails validation. The admin panel applies the same mode-dependent ceiling, so API and UI validation agree.

### Budget Windows and Lifecycle Edits

- Switching a lifetime key to a recurring window (`daily`/`weekly`/`monthly`) sets the window anchor to the edit time in the same transaction; accrued lifetime spend carries over as the first window's spend.
- Switching between window kinds (`daily` → `monthly`) restarts the window: the anchor resets, window counters zero, and durable carryover credit is preserved.
- Clearing a window back to lifetime keeps accrued counters and zeroes the carryover credit (credit only has meaning for recurring windows).
- Every edit bumps the key's policy revision, so in-flight admissions authenticated against the old policy reject rather than dispatching stale limits.

---

## Expired Keys

A request with an expired virtual key gets `403 Forbidden`, shaped for the protocol being called:

- **OpenAI-compatible paths:** `{ "error": { "message": "...", "type": "invalid_request_error", "code": "expired_key" } }`
- **Anthropic `/v1/messages`:** `{ "error": { "type": "error", "error": { "type": "permission_error", "message": "..." } } }`
- **Gemini `/v1beta/models/*`:** `{ "error": { "code": 403, "message": "...", "status": "PERMISSION_DENIED" } }`

---

## Route Accounting

Budget enforcement differs by route, based on how predictable upstream pricing is:

| Category | Routes | Budget behavior |
|----------|--------|-----------------|
| **Billable, bounded** | `/v1/chat/completions`, `/v1/completions`, `/v1/decisions/*`, `/v1/systemone/*`, `/v1/threads/runs`, `/v1/responses`, Anthropic `/v1/messages`, Gemini `:generateContent` / `:streamGenerateContent` | Counts against `budget_limit_usd` / `token_budget` with reservation-based hard-budget enforcement. |
| **Billable, unbounded** | `/v1/embeddings`, `/v1/images/generations`, `/v1/audio/*` | Charged to the key after the response, but pricing can't be predicted before dispatch, so no hard-budget reservation is claimed. If no model rate can be resolved for the responded model, the request records as an explicit unknown liability instead of a zero charge. |
| **Non-billable** | `/v1/models` (list/get), `/v1/assistants/*`, `/v1/threads/*`, run reads/cancel, `/v1/responses` reads/delete, `/v1/messages/count_tokens`, Gemini `:countTokens`, events replay | Zero spend attribution. |
| **Denied for keys** | All fine-tuning routes (`fine_tuning` and `fine-tuning` spellings, with or without `/v1`) | `403 Forbidden` for any virtual-key request. |

### Fine-Tuning Denial

All fine-tuning routes return `403` before upstream dispatch when a virtual key authenticates the request — including `optional` enforcement mode with a presented key. The denial covers job `create`, `list`, `get`, `cancel`, `events`, and `checkpoints`, plus fine-tuning-owned `files` and file `content`, under both the `fine_tuning` and `fine-tuning` path spellings with or without the `/v1` prefix. Non-key traffic follows existing enforcement-mode rules.

### Budget Reservations

For billable-bounded routes, admission reserves an envelope: estimated input + enforced max output × max billable attempts, priced at the highest eligible provider rate. Effective availability is `limit + carryover − settled spend − outstanding reservations`. After a response settles, the reservation reconciles against actual usage; any unknown upstream usage records as an explicit unknown liability rather than a zero. The admin API exposes `current_spend_usd` (settled current-window spend); reserved and unknown amounts are tracked internally for enforcement.

---

## Database Path Changes

Changing `virtual_keys.database_path` in the config doesn't hot-swap the key store — the active store keeps serving until the gateway restarts. While a path change is pending, the admin config response includes:

```json
"virtual_keys_database": {
  "active_database_path": "./keys.db",
  "pending_database_path": "/var/lib/obey/keys.db",
  "restart_required": true
}
```

The admin panel shows a warning banner on the Virtual Keys tab while `restart_required` is true.

---

## Admin API

Virtual keys are managed through the admin API (protected by admin auth):

```bash
# Create a key (returns the full vk_ value exactly once)
curl -X POST http://localhost:8080/admin/keys \
  -H 'Content-Type: application/json' \
  -d '{"name":"team-a","budget_limit_usd":50,"budget_window":"monthly","requests_per_minute":60}'

# List all keys
curl http://localhost:8080/admin/keys

# Inspect a specific key
curl http://localhost:8080/admin/keys/{id}

# Update constraints
curl -X PATCH http://localhost:8080/admin/keys/{id} \
  -H 'Content-Type: application/json' \
  -d '{"budget_limit_usd":100}'

# Revoke (key becomes unusable immediately)
curl -X POST http://localhost:8080/admin/keys/{id}/revoke

# Delete permanently
curl -X DELETE http://localhost:8080/admin/keys/{id}

# Per-key usage over a time range
curl "http://localhost:8080/admin/keys/{id}/usage?start=2024-01-01T00:00:00Z&end=2024-01-31T23:59:59Z"
```

---

## Admin Panel UI

The **Virtual Keys** tab provides a complete management interface:

![Virtual Keys Admin](images/admin-virtual-keys.png)

Features:
- Searchable/sortable key table with budget and expiry warnings
- Create/edit forms with all constraint options
- One-time key reveal on creation
- Revoke/delete confirmations
- 30-day per-key usage chart

---

## Caller Usage

Callers authenticate with the issued key as a Bearer token:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer vk_your_key_here" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4-group","messages":[{"role":"user","content":"Hello!"}]}'
```

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="vk_your_key_here"  # Virtual key as API key
)
```

---

## Storage

Virtual keys are stored encrypted in a dedicated SQLite database (`keys.db`), separate from request logs. The full `vk_` token value is shown exactly once at creation time and cannot be recovered afterward.

---

## Interaction with Guardrails

When both virtual keys and [guardrail pipelines](Guardrail-Pipelines) are active, pipelines can be bound to specific virtual keys:

```yaml
guardrails:
  bindings:
virtual_keys:
  vk_team_a: standard
  vk_external: strict-pii
```

This allows different policy enforcement per caller.

---

## Usage Anomaly Alerts

[Usage anomaly alerts](Usage-Anomaly-Alerts) baseline each key's own usage from the requests ledger and fire a `usage.anomaly` webhook when a completed day deviates far enough — a spend spike, odd-hours activity, a model the key never used, or a burst of validation failures. Detection only: findings never block a key. Disabling the key or its budgets remains the containment path.

---

## Next Steps

- [Guardrail Pipelines](Guardrail-Pipelines) — policy enforcement per key
- [Security](Security) — key encryption details
- [Admin Panel & Dashboard](Admin-Panel-and-Dashboard) — usage monitoring
