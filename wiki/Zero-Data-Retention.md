# Zero Data Retention

Some workloads cannot allow a provider to retain request content — regulated industries, confidentiality agreements, or internal data-handling policy. Zero data retention (ZDR) routing lets a client demand, per request, that the gateway only use providers the operator has attested as retaining nothing.

The gateway does not verify what a provider actually does with the data. `zero_data_retention` is the operator's assertion; routing enforcement is what the gateway guarantees.

---

## Provider Attestation

Set `zero_data_retention: true` on any provider that contractually retains no request data:

```yaml
providers:
- name: "openai"
  type: "openai"
  base_url: "https://api.openai.com/v1"
  api_key_env: "OPENAI_API_KEY"
  zero_data_retention: true
```

The flag defaults to `false` and is accepted on every provider type. Attestation is per provider, not per model: every model the provider serves is covered.

In the admin panel, each provider card has a "Zero data retention" checkbox, and attested providers show a ZDR badge. The flag round-trips through `GET/PUT /admin/config` like any other provider field.

---

## Per-Request Enforcement

A client enables enforcement with a request header:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H "X-Obey-ZDR: true" \
  -d '{"model": "gpt-4", "messages": [{"role": "user", "content": "Hello"}]}'
```

The header is case-insensitive. If it is sent more than once, only the first value counts.

| Header value | Result |
|---|---|
| Absent or empty | Normal routing |
| `true` (any case) | ZDR routing |
| Any other non-empty value | `400` naming the header |

A malformed value never silently disables enforcement. The rejection message names `X-Obey-ZDR` and never echoes the value the client sent.

Enforcement applies to all four front doors: `/v1/chat/completions`, `/v1/messages`, `/v1beta/models/{model}:generateContent`, and `/v1/responses`.

---

## Fail-Closed Semantics

When enforcement is on, unattested providers are excluded before health gating runs. A ZDR request is never routed to a retaining provider, no matter how unhealthy the attested ones are.

If nothing can serve the request, the gateway answers with the error code `zdr_unsatisfiable`:

| Situation | Status | Retry? |
|---|---|---|
| No attested provider serves the model | `422` | No — permanent until the config changes |
| Attested providers all gated by an open circuit breaker | `503` | Yes |
| Attested providers all in an upstream rate-limit cooldown | `429` | Yes |

The 422/503/429 split preserves client retry semantics: a 422 repeats identically until an operator attests a provider for that model, while 503 and 429 resolve on their own once the breaker closes or the cooldown expires.

Each front door renders the failure in its native error envelope, with the code in every case:

| Door | Envelope |
|---|---|
| OpenAI | `{"error": {"message": ..., "type": ..., "code": "zdr_unsatisfiable"}}` |
| Anthropic | `invalid_request_error` with `(code: zdr_unsatisfiable)` in the message |
| Gemini | `INVALID_ARGUMENT` (422), `UNAVAILABLE` (503), or `RESOURCE_EXHAUSTED` (429), with the code in the message |

The error message names only the model and the number of attested providers — never provider names.

---

## Response Header

A response served under the policy carries:

```
X-Obey-ZDR-Enforced: true
```

The header asserts that route resolution landed on an attested provider. On streaming responses it is flushed with the first byte, so a client can check it before consuming the stream. It never appears on responses to requests that did not carry the ZDR header, nor on responses that failed before route resolution.

---

## Cache Bypass

ZDR requests skip the response cache entirely: no cache reads and no cache writes. A cached answer produced by an earlier non-ZDR request can never satisfy a retention-sensitive one, and no ZDR exchange is written into the cache for later reuse.

---

## Observability

Request-log rows record whether enforcement was active in the `zdr_enforced` field, and the admin panel's request log shows a ZDR badge on those rows. A rejected ZDR request is logged with the error class `zdr_unsatisfiable`, so the Errors tab separates permanent shortfalls (422) from transient gates (503/429).

---

## Troubleshooting

**Every ZDR request returns 422.**
No provider serving that model has `zero_data_retention: true`. Check the model group's providers and attest at least one. The 422 is permanent — retrying will not change the outcome.

**ZDR requests return 503 or 429 but non-ZDR requests succeed.**
The attested providers are gated — either a circuit breaker is open or an upstream rate-limit cooldown is active. The dashboard shows breaker state and cooldown countdowns per provider. These resolve on their own; a manual `POST /admin/circuit-breaker/reset` clears breakers immediately.

**A 400 mentions `X-Obey-ZDR`.**
The header carried something other than `true` or an empty value. Send exactly `X-Obey-ZDR: true` (case-insensitive) or remove the header.

**A response is missing `X-Obey-ZDR-Enforced` even though the request carried the ZDR header.**
The request failed before route resolution (for example, a 422 or a malformed-header 400), so no attested route was selected. Successful responses to valid ZDR requests always carry the header.
