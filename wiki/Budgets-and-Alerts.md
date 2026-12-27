# Budgets & Alerts

Provider budgets and virtual-key budgets can notify you before and when they hit their limits. With at least one webhook endpoint configured, the gateway emits threshold events as Standard Webhooks-signed JSON, with bounded retries and a durable delivery ledger.

---

## Budget Enforcement

Each provider accepts a persistent USD budget. When cumulative spend meets or exceeds `limit_usd`, the gateway skips that provider (error class `budget_skip`) until the window resets. Virtual-key callers get a `429` instead.

```yaml
providers:
- name: openai
  # ...
  budget:
    limit_usd: 50.0
    reset_policy: manual # daily | weekly | monthly | manual (default)
    # alert_threshold_percent: 80 # 1-100, default 80; the exhausted line is fixed at 100
```

- `reset_policy` controls when spend resets: `daily` at UTC midnight, `weekly` at Monday 00:00 UTC, `monthly` on the 1st at 00:00 UTC. `manual` (the default) never resets automatically.
- Window rollover is lazy: it happens on the next dispatch after expiry, with no background timers.
- Spend persists across restarts in `budgets.db` beside `logs.db` and is restored at startup.

Administrative endpoints:

```bash
curl http://localhost:8080/admin/providers/openai/budget # limit, spent, remaining, window, next_reset, exhausted
curl -X POST http://localhost:8080/admin/providers/openai/budget/reset # zero spend + clear budget_skip, returns previous spend
curl -X POST http://localhost:8080/admin/keys/{id}/reset # virtual-key spend/token counters; usage history preserved
```

---

## Alert Events

With at least one endpoint configured under `webhooks:`, budgets emit:

| Event | Fires when |
|-------|-----------|
| `budget.warning` | Spend crosses the warning threshold (default 80% of the limit, per-provider `alert_threshold_percent` override) |
| `budget.exhausted` | Spend meets or crosses 100% — the enforcement line |
| `budget.reset` | The window rolled over or an admin reset spend |

Three more event types ride the same webhook system and are default-on when no `events` filter is set:

- `budget.forecast.warning` — spend pace is projected to exhaust the budget inside its window (see [Spend Pace Forecasting](Spend-Pace-Forecasting))
- `model.deprecated` — a model with recent traffic is scheduled for shutdown (see [Model Deprecation Alerts](Model-Deprecation-Alerts))
- `performance.anomaly` / `usage.anomaly` — daily observed-vs-baseline deviations (see [Usage Anomaly Alerts](Usage-Anomaly-Alerts))

Every event is a JSON envelope: `{"id","type","created_at","signed","data"}`. The `data` body identifies the scope (`provider` or `virtual_key` — key id, never the `vk_` secret) and carries spend, limit, window, and percent fields as applicable. `budget.reset` adds `reset_source` (`window_rollover` or `admin`).

---

## Webhook Configuration

```yaml
webhooks:
  endpoints:
    - url: "https://hooks.example.com/budget-alerts"
      secret: "whsec_<placeholder>" # omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset"] # omit = all
  allowed_private_hosts: [] # exact-match hosts permitting http + private/LAN addresses
```

| Field | Notes |
|-------|-------|
| `endpoints[].url` | The endpoint identity. Must be `https`; plain `http` is allowed only for hosts listed in `allowed_private_hosts`. Literal private/loopback IPs are rejected unless the host is allowlisted |
| `endpoints[].secret` | Standard Webhooks HMAC key (`whsec_` prefix optional). Omit for unsigned delivery |
| `endpoints[].events` | Event filter. Omit to receive every event type |
| `allowed_private_hosts` | Exact-match hostname allowlist permitting private addresses and plain `http` for the listed hosts only |

No endpoints configured (the default) means the subsystem is fully dormant — there is no `enabled` flag; an empty `endpoints` list is the off state.

Changes apply via config hot-reload without a restart.

---

## Delivery, Signing & Retries

Each delivery is a `POST` with `Content-Type: application/json` and the exact envelope bytes as the body. When the endpoint has a secret, three headers accompany it:

| Header | Value |
|--------|-------|
| `webhook-id` | The event's UUID (same as the envelope `id`) |
| `webhook-timestamp` | Unix seconds; fresh per attempt |
| `webhook-signature` | `v1,<base64(HMAC-SHA256(key, "{id}.{timestamp}.{body}"))>` |

The HMAC key is the base64-decoded secret (after stripping the optional `whsec_` prefix), per the [Standard Webhooks](https://github.com/standard-webhooks/standard-webhooks) specification. Verify with the exact raw body bytes.

Retries: at most 4 attempts per event (immediate, then 30 s / 2 m / 10 m). A failing receiver ends as a `parked` ledger row — visible, never silently resumed or dropped. The delivery-time SSRF guard re-validates the URL with fresh DNS on every attempt.

Every delivery lands in the ledger (`webhooks.db`): event rows, per-attempt rows with outcome (`success` / `failed` / `parked`), status code, and error class. The ledger also suppresses duplicate findings across restarts for the anomaly-alert detectors.

---

## Admin Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/admin/webhooks` | The `webhooks` section with masked secrets, plus per-endpoint failing state (failing iff the last 3 attempts all failed/parked) |
| `PUT` | `/admin/webhooks` | Saves the section through the same validate → persist → apply pipeline as every other config section |
| `POST` | `/admin/webhooks/test` | Single-attempt test send to a configured endpoint: `{"url": "<endpoint url>"}`; echoes the observed status code or error class |
| `GET` | `/admin/webhooks/deliveries?endpoint=<url>&limit=` | Newest ledger delivery rows for one endpoint, or all endpoints when unfiltered |

Secrets are masked as `[configured]` in every GET response; saving the mask back unchanged preserves the stored secret.

---

## Feeding PostHog

The webhook system delivers to any Standard-Webhooks-compatible receiver, including PostHog's **incoming-webhook source** (Data pipelines → Sources → Incoming webhook, a feature preview). Create the source in PostHog to get a URL like `https://webhooks.us.posthog.com/public/webhooks/<UUID>`, add it as an endpoint, and paste the same signing secret into the source so PostHog can verify the `webhook-signature` header:

```yaml
webhooks:
  endpoints:
    - url: "https://webhooks.us.posthog.com/public/webhooks/<UUID>" # PostHog incoming-webhook source URL
      secret: "whsec_<placeholder>" # same secret as the PostHog source; omit for unsigned
      events: ["budget.warning", "budget.exhausted", "budget.reset", "budget.forecast.warning"] # omit = all
  allowed_private_hosts: []
```

Map envelope fields to PostHog event properties in the source's Hog template (`request.body.type`, `request.body.data.*`). PostHog accepts POSTs of up to 500 KB and expects a prompt 2xx; the gateway's retry schedule covers transient failures.

Verify with the admin-panel test send:

```bash
curl -X POST http://localhost:8080/admin/webhooks/test \
  -H "Content-Type: application/json" \
  -d '{"url": "https://webhooks.us.posthog.com/public/webhooks/<UUID>"}'
```

---

## Related

- [Budget Carryover](Budget-Carryover) — unspent USD rolls into the next window as credit
- [Spend Pace Forecasting](Spend-Pace-Forecasting) — `budget.forecast.warning` before spend crosses anything
- [Model Deprecation Alerts](Model-Deprecation-Alerts) — `model.deprecated` events
- [Usage Anomaly Alerts](Usage-Anomaly-Alerts) — `usage.anomaly` events
- [Cost Reports](Cost-Reports) — read-only spend aggregation from the same durable data
