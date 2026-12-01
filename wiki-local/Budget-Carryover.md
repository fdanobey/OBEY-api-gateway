# Budget Carryover

Budget carryover is an opt-in per-virtual-key feature: when a budget window expires and the key spent less than its limit, the unspent USD rolls into the next window as credit. The effective budget for the new window is `limit + credit`, capped at 2× the configured limit (`CARRYOVER_CAP_MULTIPLIER = 2.0`). Overspend yields zero credit — never debt.

The feature is off by default, adds no new configuration files, and stores state in two additive SQLite columns on the existing `virtual_keys` table. No new tables, background jobs, or dependencies.

---

## How It Works

Each windowed budget already resets lazily: the next request after the window expiry triggers the rollover. With carryover enabled, that same lazy reset also computes the credit for the new window:

```
credit = clamp(prior_credit + limit − prior_spend, 0, limit)
effective_limit = limit + credit          // ≤ 2 × limit
```

- `prior_credit` is the credit the expiring window started with, so credit can compound across consecutive underspent windows up to the cap.
- `prior_spend` is total spend in the expiring window (spend against both the limit and any credit).
- The clamp floors at `0`, so overspending a window never produces negative credit or a debt carried forward.
- The clamp ceilings at `limit`, so the effective budget can never exceed `2 × limit`.

Example with a $100 monthly limit:

| Window | Start credit | Effective limit | Spend | Credit rolled forward |
|--------|-------------|-----------------|-------|----------------------|
| Jan | $0 | $100 | $30 | $70 |
| Feb | $70 | $170 | $170 | $0 |
| Mar | $0 | $100 | $0 | $100 (capped) |
| Apr | $100 | $200 | $50 | $100 (capped) |

Carryover applies to the USD budget only. Token budgets are unaffected.

---

## Requirements

Carryover requires both of the following on the virtual key:

- `budget_limit_usd` set to a positive value
- `budget_window` set to `daily`, `weekly`, or `monthly` (lifetime keys have no window expiry, so there is nothing to roll over)

If either is missing, carryover cannot be enabled — the admin panel checkbox stays disabled and the API rejects the combination.

---

## Enabling in the Admin Panel

In the **Virtual Keys** tab, the create/edit form exposes a **Budget carryover** checkbox (`#vk-f-carryover`) directly under the budget fields:

[[images/admin-budget-carryover.png]]

The checkbox is enabled only when a USD limit and a non-lifetime window are set; otherwise it is greyed out with the hint: *"unspent USD rolls into the next window; effective budget capped at 2× the limit."*

Once enabled, the key list and detail views show three additional fields:

- `budget_carryover` — `true`
- `carryover_credit_usd` — the credit the current window started with
- `carryover_effective_limit_usd` — `limit + credit` for the current window

The budget card on the detail view renders the same numbers inline, e.g. `$70.00 credit / $170.00 effective`. Keys without carryover enabled do not show these fields.

---

## Enabling via the Admin API

Set `budget_carryover: true` on create or update:

```bash
curl -X POST http://localhost:8080/admin/keys \
-H 'Content-Type: application/json' \
-d '{"name":"team-a","budget_limit_usd":100,"budget_window":"monthly","budget_carryover":true}'

curl -X PATCH http://localhost:8080/admin/keys/{id} \
-H 'Content-Type: application/json' \
-d '{"budget_carryover":true}'
```

Disabling carryover (`budget_carryover: false`) leaves the current window's credit in place until the next rollover, at which point it is dropped. The stored `carryover_credit` column is not cleared on disable so re-enabling does not lose accrued state mid-window.

---

## Admin Reset Semantics

The admin **Reset spend** action on a key is a hard reset: it zeroes current-window spend, current-window tokens, **and** `carryover_credit`, and advances the window anchor to now. The next window therefore starts with `effective_limit = limit` — no rolled-forward credit.

Use reset when you want a clean slate; use a window rollover (or wait for one) when you want unspent credit to carry.

---

## Webhook Behavior

Budget webhooks for carryover-enabled keys evaluate thresholds against the **effective limit** (`limit + credit`), not the raw configured limit:

- `budget.warning` fires at `warn_threshold_percent` of the effective limit (default 80%).
- `budget.exhausted` fires when spend reaches the effective limit.
- `budget.reset` fires on rollover and on admin reset, as before.

Events for carryover keys include the carryover fields in `data` alongside the standard envelope:

| `data` field | Meaning |
|--------------|---------|
| `budget_carryover` | `true` |
| `carryover_credit_usd` | Credit the current window started with |
| `carryover_effective_limit_usd` | Effective limit used for threshold evaluation |
| `limit_usd` | Configured limit (unchanged) |
| `spent_usd` | Current-window spend at evaluation time |

Keys without carryover omit these fields, so existing consumers see no payload change.

---

## Storage

Two additive columns on the existing `virtual_keys` table in `keys.db`, both added via the standard `ensure_column` migration path:

- `budget_carryover` — nullable INTEGER (0/1), `NULL` means disabled
- `carryover_credit` — nullable REAL, USD credit the current window started with

Existing databases pick up the columns on first gateway start after upgrade; no manual migration step is required.

---

## Next Steps

- [Virtual Keys](Virtual-Keys) — full key management reference
- [Budgets & Alerts](Budgets-and-Alerts) — threshold configuration and webhook envelope
- [Spend Pace Forecasting](Spend-Pace-Forecasting) — projected end-of-window spend (uses the configured limit, not the effective limit)
