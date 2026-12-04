# Gemini Native Front Door

OBEY API Gateway speaks the Google Generative Language (Gemini) REST wire format natively. Clients that send `POST /v1beta/models/{model}:generateContent`, `POST /v1beta/models/{model}:streamGenerateContent?alt=sse`, `POST /v1beta/models/{model}:countTokens`, and `GET /v1beta/models` can point their base URL at the gateway and be served by any configured model group — with the same virtual-key enforcement, budgets, failover, guardrails, caching, and observability as the OpenAI, Anthropic Messages, and Responses doors.

The door exists to remove translation loss. Gemini-format clients (primarily Gemini CLI, but also the `google-genai` SDKs) otherwise depend on OpenAI-compat shim layers whose lossy conversions drop `thoughtSignature` fields and corrupt finish reasons — documented failure modes that break multi-turn tool calling on Gemini 3+ (`MISSING_THOUGHT_SIGNATURE`). The native door translates the Gemini wire into the gateway's Chat Completions core for non-Gemini backends, and forwards the **verbatim** Gemini wire to `gemini`-type upstreams, so signatures can never be dropped by translation.

---

## Pointing Gemini CLI at the Gateway

Two environment variables:

```bash
export GOOGLE_GEMINI_BASE_URL=http://localhost:8080/v1beta
export GEMINI_API_KEY=vk_your_gateway_virtual_key   # or upstream key when VK enforcement is off
```

Gemini CLI now routes all traffic through the gateway. With virtual keys enabled, the `vk_...` key presented in `GEMINI_API_KEY` (sent as `x-goog-api-key`) is authenticated as a virtual key: budgets, rate limits, and model access apply to Gemini CLI traffic like any other client.

---

## Supported Surface

| Route | Behavior |
|-------|----------|
| `POST /v1beta/models/{model}:generateContent` | Non-streaming. `{model}` resolves as a model-group name; response is a `GenerateContentResponse` with `candidates[0]`, `finishReason`, `usageMetadata`, `modelVersion`, `responseId`. |
| `POST /v1beta/models/{model}:streamGenerateContent?alt=sse` | SSE chunks of `data: <GenerateContentResponse JSON>` — no `event:` names, no `[DONE]` sentinel; stream closes after the final chunk carrying `finishReason`. `alt=sse` is tolerated when omitted. |
| `POST /v1beta/models/{model}:countTokens` | Token counting for the request's `contents`/`systemInstruction`. |
| `GET /v1beta/models` and `GET /v1beta/models/{model}` | Model listing in the Gemini `Model` shape (`name: "models/{id}"`, `displayName`, `supportedGenerationMethods`) with virtual-key visibility filtering. |

Requests support `contents[]` with `role` (`user`/`model`) and `parts[]` of `text`, `inlineData` (base64 image), `functionCall`, and `functionResponse`; `systemInstruction`; `generationConfig` (`temperature`, `maxOutputTokens`, `topP`, `topK`, `stopSequences`, `thinkingConfig`, `responseMimeType`, `responseSchema`, `seed`); `tools[].functionDeclarations`; and `toolConfig.functionCallingConfig`. `thought: true` parts and `thoughtSignature` fields are preserved verbatim as reasoning-carrier content blocks, so the reasoning-compatibility policy governs cross-model transitions the same way it does on the Anthropic door.

Errors use the Google-RPC shape everywhere: `{"error":{"code":<status>,"message":"...","status":"INVALID_ARGUMENT|UNAUTHENTICATED|PERMISSION_DENIED|NOT_FOUND|RESOURCE_EXHAUSTED|INTERNAL|UNAVAILABLE"}}`. Virtual-key rejections, model-not-found (404), and schema violations (400) all render in this shape.

---

## Rejections (400 INVALID_ARGUMENT)

The door supports a documented subset of the Gemini schema and rejects the rest **pre-dispatch** with a 400 naming the field, so no field is ever dropped silently:

- Built-in tools: `googleSearch`, `googleSearchRetrieval`, `codeExecution`, `urlContext`, `fileSearch`, `computerUse`, Maps
- `fileData` parts (Files API uploads)
- `safetySettings`
- `cachedContent`
- `candidateCount` > 1
- `responseModalities` beyond TEXT
- `responseMimeType` other than `text/plain` or `application/json`
- `responseLogprobs` / `logprobs`

Unknown fields that are neither modelled nor rejected pass through to Gemini-family upstreams verbatim and are dropped only on translated (non-Gemini) dispatches, without failing the request.

---

## Authentication

- `x-goog-api-key: vk_...` is accepted as a virtual-key credential on Gemini-door paths (Bearer wins when both are present; non-`vk_` values in `x-goog-api-key` are ignored).
- `?key=` query-parameter authentication is **not supported** — secrets in URLs are rejected by design.
- With enforcement `required` and no valid key, the door answers 401 in the Gemini error shape.

---

## Verbatim Passthrough to Gemini Upstreams

When a Gemini-door request routes to a provider configured `type: gemini`, the gateway forwards the original parsed client JSON **byte-faithfully** (unknown fields intact) to `{base}/v1beta/models/{resolved_model}:generateContent` or `:streamGenerateContent?alt=sse`, with the resolved provider credential in `x-goog-api-key`, and relays the upstream JSON or SSE body verbatim to the client — no resynthesis, no double translation. `x-goog-user-*` client metadata headers are forwarded alongside; other client headers are not.

The full admission/policy/logging pipeline still runs: cost math, attempt ledger rows, guardrails, and usage accounting see a Chat-shaped view extracted from the verbatim wire, identical to the translated path. Failover across providers of mixed families keeps working: a non-Gemini provider in the same group is dispatched with the translated Chat Completions request.

---

## Gemini Provider Configuration

```yaml
providers:
- name: "gemini"
  type: "gemini"
  base_url: "https://generativelanguage.googleapis.com" # optional; default shown
  api_key_env: "GEMINI_API_KEY" # env var name, not the key itself
  timeout_seconds: 60
```

Add providers of this type in the admin panel **Providers** tab (type: Google Gemini).

<!-- TODO: screenshot of the admin Providers tab showing a configured gemini provider belongs here (wiki/images/admin-providers-gemini.png), per the wiki screenshot convention. -->

The provider authenticates upstream with `x-goog-api-key`, participates in retry/failover classification (timeout class, 429 rate-limit class, circuit breakers) like every other provider, and lists its live catalog via paged `GET /v1beta/models` normalized into `/v1/models`.

---

## Observability

Gemini-door requests are logged with `client_protocol = "gemini"`, the v1beta path, usage, cost, virtual-key attribution, and existing per-tool attribution (Gemini CLI is already in the `client_tool` vocabulary). Reasoning tokens reported via `usageMetadata.thoughtsTokenCount` land in the same reasoning-token log field the reasoning-compat reporting uses. Dashboard and cost-report surfaces aggregate Gemini rows under their own path label with no new aggregation code.

---

## Next Steps

- [Providers](Providers) — provider configuration reference
- [Routing & Failover](Routing-and-Failover) — how Gemini candidates participate in failover
- [Virtual Keys](Virtual-Keys) — budgets, rate limits, and model access for `vk_` keys
- [Anthropic Messages Front Door](Anthropic-Messages-Front-Door) — the door this one mirrors