# Security

OBEY API Gateway is designed with security-first principles: encrypted key storage, optional TLS, admin authentication, and careful secrets handling.

---

## Encrypted API Key Storage

Provider API keys are encrypted at rest using AES-256-GCM.

### How It Works

1. A **master key** is generated on first run and stored outside the config file. Creation is atomic (exclusive temp file, then publish), so two processes starting at once converge on one key, and the key file gets owner-only permissions (`0600` on Unix, an owner-restrictive ACL via `icacls` on Windows)
2. Provider keys entered via the Admin UI are encrypted before being written to `config.yaml`
3. Encrypted keys are stored as `api_key_encrypted: "enc-v2:<purpose>:<nonce>:<ciphertext>"`. The purpose (for example `provider_key`, `web_search_key`, `guardrail_key`) is bound into the envelope as AES-GCM associated data, so a blob cannot be replayed under a different purpose. Legacy `enc-v1:` blobs still decrypt. Plaintext and decoded ciphertext are capped at 1 MiB
4. At startup, keys are decrypted eagerly at config load into memory; every provider request reuses the in-memory value. The master key itself is read from disk at most once per process

### Master Key Location

| Platform | Location |
|----------|----------|
| Windows | `%APPDATA%\ai-gateway\master.key` |
| Linux | `~/.config/ai-gateway/master.key` (or `$XDG_CONFIG_HOME/ai-gateway/master.key`) |
| Docker | `/data/master.key` (via `AI_GATEWAY_DATA_DIR`) |

If no `AI_GATEWAY_DATA_DIR`, `APPDATA`, `XDG_CONFIG_HOME`, or `HOME` resolves, the key falls back to `./.ai-gateway` under the working directory and the gateway logs a warning naming that fix. Set `AI_GATEWAY_DATA_DIR` to a persistent, owner-only location in production.

> **Critical:** If the master key is lost, all encrypted API keys become undecryptable. Back up the master key or use environment variable references instead.

#### Recovering from a lost or rotated master key

A lost or rotated `master.key` is a visible condition, not a silent failure:

- The admin UI shows an **undecryptable** badge on the affected provider with master-key-mismatch guidance, and `GET /admin/config` reports `api_key_status: "undecryptable"` (never the stored blob or the key itself)
- `/health` includes a `credentials.undecryptable` count
- At startup, a freshly created master key combined with already-encrypted keys produces an error-level log line naming the data directory and the recovery steps

To recover, either restore the `master.key` backup into the data directory, or re-enter the affected keys through the admin UI (which re-encrypts them under the current master key). Until then, requests to an affected provider fail with an auth-class error and never send an empty credential upstream.

### Master-key rotation

The master key supports versioned retention and one-action rotation. A rotation creates a new key version, re-encrypts every stored secret under it, and retires the previous version — which stays on disk (decryptable) for a retention window instead of being deleted.

**Rotating:**

- Admin panel: Security view → Master Key card → **Rotate Key**
- Admin API: `POST /admin/secrets/rotate-key` (admin role only under RBAC)
- Offline CLI (no running gateway): `ai-gateway rotate-key --config <path>` — refuses to run while a gateway process is live and prints the rotation report as JSON. Use the admin endpoint instead when the gateway is running.

**What one rotation does, in order:**

1. Appends the new key version first and atomically republishes `master.key` with the old version **retained**. A crash at any later point leaves every ciphertext decryptable by either the new or a retained old version
2. Re-encrypts all stored secrets: provider keys/secrets in `config.yaml`, web-search and guardrail keys, OAuth/Copilot token blobs, virtual keys, config-history snapshots, and admin TOTP seeds. Individual decrypt failures are counted in the report (`secrets_failed`) and never abort the run; only infrastructure errors (cannot write the key version, cannot save the config) abort it
3. Prunes retired versions older than `secrets.master_key.retention_days` (default `30`)

**Retention and the stale-ciphertext guard:** a retired version is kept for `retention_days` so decryption fallback keeps working for anything not yet re-encrypted. A version still referenced by ciphertext that no retained version can decrypt is **never pruned**, even past the retention window — that way a temporarily undecryptable blob (for example a store that was offline during rotation) cannot become permanently unreadable. Such versions surface in `GET /admin/secrets/key-status`, which reports the key-file format (`legacy` or `versioned`), the current version, per-version metadata and ciphertext counts, and the KMS status. The payload is redacted: version numbers and counts only, never key material.

**Backup and restore:** backup is file-level. `master.key` is self-contained — the install identity travels inside the file — so back it up before each rotation. To restore, copy the backup back into the data directory (`AI_GATEWAY_DATA_DIR`). In KMS mode the backup contains only KMS-wrapped blobs, no plaintext key material; restoring it requires the same KMS key and the same install identity.

**Legacy files:** a legacy single-key `master.key` keeps working unchanged — it is read as version 1 and never rewritten on startup. The first rotation converts it in place: the legacy material is retained as version 1, no sidecar file is created. Upgrading requires zero action.

### AWS KMS envelope protection

Optional. When enabled, `master.key` stores only per-version KMS-wrapped blobs; plaintext key material exists only in process memory.

```yaml
secrets:
  master_key:
    retention_days: 30
    kms:
      enabled: true
      key_id: "alias/obey-master-key" # alias, key ID, key ARN, or alias ARN
```

- **IAM:** the gateway's AWS identity needs `kms:Encrypt` and `kms:Decrypt` on the key. Anything else fails fast at startup with an access-denied error naming the key
- **Encryption context:** every wrap binds `{purpose: "obey-master-key", install_id: <id>}`, so a wrapped blob cannot be replayed into another install — a context mismatch is rejected by KMS
- **Startup cost:** one bounded `Decrypt` call per key version, then zero KMS calls on the request path. A KMS error (network, credentials, access denied) fails startup fast rather than serving undecryptable config
- **Two different "rotations":** rotating the AWS backing key (AWS-side, automatic or on demand) is transparent — old backing versions still decrypt, and the gateway never rotates the KMS key itself. Gateway key-version rotation (above) is the separate action that re-encrypts stored secrets
- **Test-only override:** `AI_GATEWAY_KMS_ENDPOINT_URL` points the KMS client at a local endpoint (for example localstack). It is env-only by design — never in YAML or the admin UI

### Overriding the Data Directory

```yaml
# Environment variable
AI_GATEWAY_DATA_DIR=/custom/path
```

For Docker, mount a persistent volume at `/data`:
```bash
docker run -v ai-gateway-data:/data obey-api-gateway
```

---

## TLS Configuration

Enable HTTPS for production deployments:

```yaml
tls:
  enabled: true
  cert_path: "./cert.pem"
  key_path: "./key.pem"
```

- Uses `rustls` (pure-Rust TLS implementation, no OpenSSL dependency)
- Supports PEM-encoded certificates and keys
- Certificate chain should include intermediates

### Generating Self-Signed Certificates (Development)

```powershell
# Using OpenSSL (if available)
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes

# Or use mkcert for trusted local certs
mkcert -install
mkcert localhost 127.0.0.1 ::1
```

---

## Admin Authentication

Protect the admin panel and API with HTTP Basic Auth:

```yaml
admin:
  enabled: true
  path: "/admin"
  auth:
    enabled: true
    username_env: "ADMIN_USERNAME"
    password_env: "ADMIN_PASSWORD"
```

Credentials are resolved from environment variables at runtime — never stored in the config file.

```powershell
$env:ADMIN_USERNAME = "admin"
$env:ADMIN_PASSWORD = "your-secure-password"
ai-gateway --config ./config.yaml
```

When auth is enabled:
- All `/admin/*` endpoints require Basic Auth
- The dashboard remains publicly accessible (for monitoring displays)
- Invalid credentials return `401 Unauthorized`

---

## API Key Resolution Safety

The `api_key_env` field is designed to avoid key exposure:

1. Value is treated as an **environment variable name** first
2. The actual key lives in the environment, not in config YAML
3. Config files can be committed to version control without exposing secrets

```yaml
# Safe: references an env var
api_key_env: "OPENAI_API_KEY"

# Also accepted: a recognized plaintext key (sk-..., AKIA..., etc.) typed
# here is encrypted on save (stored as api_key_encrypted; the plaintext
# never persists)
api_key_env: "sk-actual-key-here"
```

The contract is closed, not catch-all: a non-empty value that is neither an env var reference (`UPPER_SNAKE_CASE`), a recognized plaintext key, nor an `enc-v1:`/`enc-v2:` blob is rejected by `PUT /admin/config` with HTTP 400 and an error naming the provider and field (never the value). Nothing is stored on rejection, so a credential can never be silently dropped.

### Post-quantum status

The at-rest scheme is symmetric-only: AES-256-GCM with a local master key. There is no asymmetric key exchange, signature, or KEM anywhere in this feature, so harvest-now-decrypt-later does not apply to data at rest, and AES-256 remains quantum-resistant (Grover's algorithm halves it to an effective 128-bit security level). No post-quantum migration is required. Revisit this only if asymmetric sealing — for example KMS envelope encryption — is introduced.

---

## Virtual Key Security

[Virtual keys](Virtual-Keys) add an additional security layer:

- Callers never see real provider API keys
- Each virtual key has independent budgets and rate limits
- Keys are stored encrypted in a separate SQLite database (`keys.db`)
- Revocation is instant — no provider key rotation needed
- Full `vk_` token shown exactly once at creation; cannot be recovered

[Usage anomaly alerts](Usage-Anomaly-Alerts) complement these controls by watching each key's behavior against its own 7-day baseline — spend spikes, odd-hours activity, never-before-used models, validation bursts — and delivering `usage.anomaly` webhooks. Detection only; containment stays with key disable and budgets.

---

## OAuth Token Security

For [OAuth-based authentication](OAuth-and-Codex):

| Measure | Implementation |
|---------|---------------|
| Token storage | AES-256-GCM encryption at rest |
| Callback server | Binds to `127.0.0.1` only (not exposed to network) |
| PKCE flow | S256 challenge prevents authorization code interception |
| Token logging | Values never logged at any level |
| Background refresh | Tokens refreshed before expiry without user interaction |

---

## Logging Security

The logging system protects sensitive data:

```yaml
logging:
  excluded_fields: ["api_key", "authorization"]
  request_body_logging: false
  response_body_logging: false
  max_body_size_bytes: 10000
```

- **Excluded fields** are stripped from log entries. JSON bodies have matching keys replaced with `[REDACTED]` at any nesting depth; non-JSON bodies (form-encoded `key=value` pairs and `key: value` lines) get the same treatment, with the value replaced up to the next `&`, line break, or whitespace boundary. Key matching is case-insensitive in both cases
- **Credential redaction** runs on every logged body regardless of the exclusion list: `sk-`-family keys, AWS access key IDs, `Bearer` tokens, `Authorization`/`api_key`-style values, the known token prefix families (`ghp_`, `github_pat_`, `gsk_`, `nvapi-`, `xai-`, `AIza…`, `xoxb-`/`xoxp-`), gateway `vk_` virtual keys, and passwords embedded in URL userinfo (`https://user:password@host` — scheme and username kept, password redacted). Redaction keeps key names intact and never breaks JSON, including values containing escaped quotes. The `model`, `requested_model`, and `claude_session_id` columns are length-capped and redacted too, so clients cannot plant credential-shaped strings in the ledger
- Body logging is disabled by default
- When enabled, bodies are truncated to `max_body_size_bytes` (the truncation marker counts toward the limit and never splits a multi-byte UTF-8 character)
- Log retention is configurable with automatic cleanup

### Ledger retention and erasure

Retention runs automatically: an initial pass about 30 seconds after startup, then every `cleanup_schedule_hours` hours (minimum 1, hot-reload aware). Each pass deletes in batches of 10,000 rows per transaction with periodic WAL checkpoints, so a large backlog never blocks the writer for long. `retention_days: 0` disables cleanup. Every run increments the `request_log_cleanup_runs_total` metric, and `POST /admin/logs/cleanup` triggers a manual pass, returning `{ "deleted": <n> }`. The writer connection sets `secure_delete=ON`, so deleted rows are overwritten rather than left in freelist pages.

For subject erasure (GDPR-style requests), delete the subject's rows and checkpoint:

```bash
# Erase every ledger row for one trace id (empty/missing trace_id → 400)
curl -X DELETE "http://localhost:8080/admin/logs?trace_id=<trace-id>"
```

`DELETE /admin/logs?trace_id=` removes all rows for that trace id in one statement (the endpoint rejects an empty `trace_id` so it can never truncate the ledger). To erase by `key_id` instead, delete the rows from the `requests` table in `logs.db` with SQLite directly (`DELETE FROM requests WHERE key_id = ?`) — the virtual-key id is the `key_id` column. In either case, run `PRAGMA wal_checkpoint(TRUNCATE);` against `logs.db` afterward (a graceful gateway shutdown also checkpoints) so erased content does not linger in the write-ahead log, and note that `secure_delete=ON` covers the main database file.

If the request-log queue is full or the writer is down, dropped rows are counted in `request_log_dropped_entries_total{cause="queue_full"|"writer_down"}` instead of stalling requests; terminal client-disconnect (499) and gateway-deadline (504) rows fall back to a synchronous write so they are never lost.

---

## Network Security

### CORS

Restrict which origins can access the gateway:

```yaml
cors:
  enabled: true
  allowed_origins: ["https://your-app.com"]
  allowed_methods: ["GET", "POST", "OPTIONS"]
  allowed_headers: ["Content-Type", "Authorization"]
```

### Rate Limiting

Per-provider rate limits prevent abuse:

```yaml
providers:
  - name: "openai"
    rate_limit_per_minute: 60     # 0 = unlimited
```

Per-key rate limits via [Virtual Keys](Virtual-Keys):
- `requests_per_minute` — RPM token bucket
- `tokens_per_minute` — TPM rolling window

---

## Secrets Handling Summary

| Secret Type | Storage | Access |
|-------------|---------|--------|
| Provider API keys | Encrypted in config (`api_key_encrypted` / `api_secret_encrypted`, or env vars) | Decrypted eagerly at config load into memory |
| Web-search API keys | Encrypted in config (`web_search.api_key_encrypted`, or env vars) | Decrypted in memory at runtime |
| Guardrail API keys (Lakera, OpenAI Moderation) | Encrypted in config (provider `api_key_encrypted`, or env vars) | Decrypted in memory at runtime |
| Master encryption key | Platform-specific secure directory, owner-only permissions (versioned file, optional AWS KMS envelope protection) | Read once per process, then cached; rotated via `POST /admin/secrets/rotate-key` or `ai-gateway rotate-key` |
| Admin credentials | Environment variables | Resolved at request time |
| OAuth tokens | Encrypted on disk (`enc-v2:provider_secret:` envelope) | Decrypted for provider requests |
| Virtual keys | Encrypted in SQLite | Shown once at creation |
| Config-history snapshots | Encrypted in SQLite (`config_history.db`) | Decrypted for restore and redacted read paths |

Web-search and guardrail keys follow the provider-key rule with an env-first, backward-compatible resolution order: env var reference → decrypted `api_key_encrypted` blob → legacy literal fallback (old plaintext literals in YAML still load and are encrypted on the next save). `GET /admin/config/export` strips both the plaintext and the encrypted blobs for these keys, keeping only env var references (names, not secrets).

Config-history snapshots are encrypted with the same master key. A snapshot captured while encryption was unavailable is stored redacted at rest instead; restoring or fetching it is refused with a message naming the affected keys, so a redaction marker can never be written into `config.yaml`. Every snapshot records the acting admin username and best-effort client IP, and `GET /admin/config/export` writes an audit event with the same fields.

### What's Never Logged

- API keys and bearer tokens
- Authorization headers
- OAuth access/refresh tokens
- Master key material
- Request/response bodies (unless explicitly enabled)

---

## Docker Security Considerations

1. **Mount a persistent volume at `/data`** — preserves the master key across container rebuilds
2. **Use environment variables for secrets** — don't bake keys into images
3. **Map port 1455 only if OAuth is needed** — minimizes attack surface
4. **Run as non-root** — the image doesn't require root privileges

```bash
docker run -d \
  -p 8080:8080 \
  -e OPENAI_API_KEY=sk-... \
  -e ADMIN_USERNAME=admin \
  -e ADMIN_PASSWORD=secure-password \
  -v ai-gateway-data:/data \
  obey-api-gateway
```

---

## Next Steps

- [Configuration](Configuration) — full config reference
- [Virtual Keys](Virtual-Keys) — per-caller access control
- [OAuth & Codex](OAuth-and-Codex) — OAuth token details
