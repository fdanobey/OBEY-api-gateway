# Served-Model Attestation

Served-model attestation records the model each upstream response claims to have served, taken from the response `model` field. The claim is stored in the requests ledger and counted in Prometheus, so an operator can see when a provider answers with a different model than the one the gateway dispatched.

The gateway records the claim on both dispatch paths: the buffered path (JSON responses and reassembled SSE) and the pass-through streaming path, where the first non-empty chunk `model` field wins.

The recorded value is the upstream's claim. It is not proof, and the gateway does not verify it.

---

## Configuration

```yaml
model_attestation:
  policy: log   # log | block
```

The section is optional. With no `model_attestation:` block at all, behavior is the same as `policy: log`.

| Policy | Effect |
|---|---|
| `log` (default) | Observability only: ledger column, counters, warn log. Client responses are never altered. |
| `block` | Enforce on mismatch: fail over to the next candidate first; HTTP 502 `model_attestation_mismatch` only when every candidate mismatches. |

Observability is always on. The `policy` setting controls enforcement only.

In the admin panel, the "Served-model attestation" policy select mirrors the YAML setting.

---

## Comparison Rule

A served claim is compared against the dispatched provider model:

1. A leading `vendor/` prefix is stripped from the served claim when the remainder matches the dispatched model.
2. A non-empty claim is a mismatch when it differs from the dispatched model AND is not an alias-to-snapshot resolution. A snapshot resolution is a served claim that starts with `dispatched + "-"` followed by a 4-digit year.
3. An empty or absent claim is not a mismatch. It is counted as unknown.

| Dispatched | Served | Result |
|---|---|---|
| `gpt-4o` | `gpt-4o` | match |
| `gpt-4o` | `gpt-4o-2024-08-06` | match (snapshot resolution) |
| `gpt-4o-2024-08-06` | `openai/gpt-4o-2024-08-06` | match (vendor prefix stripped) |
| `gpt-4o` | `gpt-4o-mini` | mismatch (cheaper sibling) |
| `gpt-4o` | `gpt-4o-mini-q4` | mismatch (quantized sibling) |
| `gpt-4o` | any unrelated model | mismatch |

---

## Ledger and API Fields

The `requests` table has a nullable `served_model TEXT` column, added by an additive migration. NULL means no claim was observed.

`/dashboard/logs` and `/dashboard/errors` expose two fields on each row:

| Field | Meaning |
|---|---|
| `served_model` | The upstream claim, or `null` when unknown |
| `served_model_mismatch` | Server-computed boolean: the claim failed the comparison rule |

---

## Metrics

Three Prometheus counters, each labeled `provider` and `model`. The `model` label is the dispatched provider model, so label sets stay bounded.

| Counter | Increments when |
|---|---|
| `obey_api_served_model_inspected_total` | The claim matched the dispatched model |
| `obey_api_served_model_mismatch_total` | A non-empty claim failed the comparison rule |
| `obey_api_served_model_unknown_total` | The response carried no observable claim |

Exactly one of the three increments per upstream attempt that produces a response. The mismatch counter includes block-policy attempts that later failed over, so a request that succeeded on a second candidate still counts the first candidate's mismatch.

Each mismatch also emits a structured `warn` log line.

---

## Behavior

### `log` (default)

Observability only. The `served_model` column, the three counters, and the warn line are written. Client responses are never altered. This works with zero configuration.

### `block`

On a mismatch the gateway first fails over to the next candidate provider. Only when every candidate mismatches does the request fail with HTTP 502 and error class `model_attestation_mismatch`.

**Buffered path.** Nothing has been sent to the client yet, so the failover is transparent.

**Streaming path.** If the mismatch is detected on the first chunk that carries a `model` claim, before any content was forwarded, it is treated as a pre-content failure and the request fails over. If content already streamed, the relay terminates with an SSE error event carrying the same `model_attestation_mismatch` class, and the request is recorded as failed. The already-streamed generation is discarded. This is the cost of enforcement on an open stream.

---

## Breaker and Retry Classification

`model_attestation_mismatch` never counts as a circuit-breaker failure. A model substitution is not an availability signal, so it does not trip the breaker. It also never retries the same provider: the next attempt, if any, goes to the next candidate.

---

## Limitations

- The recorded value is the upstream's claim. The gateway does not verify it.
- The Responses API and Anthropic front doors are out of scope for this feature.
