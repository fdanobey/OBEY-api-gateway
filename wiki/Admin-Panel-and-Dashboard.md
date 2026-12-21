# Admin Panel & Dashboard

OBEY API Gateway ships with two embedded web UIs — an Admin Panel for configuration management and a real-time Dashboard for monitoring.

---

## Admin Panel

The Admin Panel provides a visual interface for managing all gateway configuration without editing YAML files.

**URL:** `http://localhost:8080/admin` (configurable via `admin.path`)

![Admin Panel](images/admin-panel.png)

### Tabs

The panel nav is grouped by section. Pages within each group:

**General**

| Tab | Purpose |
|-----|---------|
| **Server Settings** | Host, port, timeouts, TLS, admin auth |
| **Virtual Keys** | Key creation, management, usage tracking |

**Providers & Models**

| Tab | Purpose |
|-----|---------|
| **Providers** | Add/edit/remove providers, configure API keys |
| **Model Groups** | Define model groups and priority ordering |
| **Model Deprecations** | Track deprecated models and fallback targets |

**Routing & Reliability**

| Tab | Purpose |
|-----|---------|
| **Routing Settings** | CORS, request handling |
| **Smart Routing** | Cache-aware routing, cost-sort, version-fallback |
| **Circuit Breaker** | Failure thresholds, backoff sequences |
| **Loop Detection** | Detect and break request loops |

**Request Pipeline**

| Tab | Purpose |
|-----|---------|
| **Context** | Context window management settings |
| **Streaming** | SSE reliability configuration |
| **Compression** | Token and tool compression settings |
| **Caching** | Exact cache and semantic cache settings |

**Safety & Validation**

| Tab | Purpose |
|-----|---------|
| **Guardrails** | Pipeline configuration, provider setup |
| **Structured Output** | JSON Schema validation settings, retries, passthrough providers |

**Observability**

| Tab | Purpose |
|-----|---------|
| **Logging** | Log levels, retention, body logging |
| **Tracing** | OpenTelemetry trace export |
| **Cost Reports** | Billing-grade cost reporting and reconciliation |
| **Updates** | Check for and apply gateway updates |

**Integrations**

| Tab | Purpose |
|-----|---------|
| **Persistent Memory** | Memory store config, browser, extraction, vector search, live stats |
| **Webhooks** | Outbound webhook delivery configuration |
| **Prompts** | Prompt template management |

### Configuration Actions

| Button | Action |
|--------|--------|
| **Save** | Validate and apply changes (hot-reload) |
| **Reset** | Revert form to current saved state |
| **Reload Config** | Re-read config.yaml from disk |
| **Export YAML** | Download current config as YAML file |
| **Import YAML** | Upload a YAML file for review — parses and validates it, returns the config for inspection; does not save. After reviewing, apply with Save (PUT /admin/config). YAML anchors and aliases are rejected before parsing |

### Authentication

```yaml
admin:
  enabled: true
  path: "/admin"
  auth:
    enabled: true
    username_env: "ADMIN_USERNAME"    # Env var name
    password_env: "ADMIN_PASSWORD"    # Env var name
```

When auth is enabled, all admin endpoints require HTTP Basic Auth. Credentials are resolved from environment variables at runtime.

---

## Dashboard

The Dashboard provides real-time metrics, provider health, and log viewing via WebSocket updates.

**URL:** `http://localhost:8080/dashboard` (configurable via `dashboard.path`)

![Dashboard Overview](images/dashboard-overview.png)

### Tabs

| Tab | Purpose |
|-----|---------|
| **Metrics Overview** | Total requests, avg response time, request rate, active requests, cost, cache hit rate |
| **Provider Health** | Per-provider circuit breaker status, latency, error rates |
| **Cost Breakdown** | Spending by provider and model |
| **Compression** | Token compression events/timelines and tool compression statistics (reduction ratio, pruning, feedback levels, progressive disclosure) |
| **Recent Errors** | Latest error logs with details |
| **Memory** | Persistent memory events timeline (injections, extractions, evictions), event type distribution, namespace activity |
| **Log Viewer** | Searchable, filterable request log table |

### Real-Time Metrics

The dashboard connects via WebSocket for live updates (configurable interval):

```yaml
dashboard:
  enabled: true
  path: "/dashboard"
  metrics_update_interval_seconds: 1
```

### Metrics Cards

| Metric | Description |
|--------|-------------|
| **Total Requests** | Cumulative request count since startup |
| **Avg Response Time** | Rolling average latency |
| **Request Rate** | Requests per minute |
| **Active Requests** | Currently in-flight requests |
| **Cumulative Cost** | Total USD spend across all providers |
| **Cache Hit Rate** | `N/A` until first eligible request, then percentage |

### Provider Health

![Provider Health](images/dashboard-provider-health.png)

Shows per-provider:
- Circuit breaker state (Closed/Open/Half-Open)
- Average latency
- Error rate
- Request count
- Budget columns (persistent budgets): spent USD, remaining USD, window badge (daily/weekly/monthly/manual) with a reset countdown, and an exhausted marker. All values are server-derived from `budget_status_by_provider` in the metrics snapshot — the JS renders only.

The request-rate chart is seeded from `GET /dashboard/rate-history` (trailing-60s per-second buckets from the logs database) on page load and on WebSocket reconnect, then continues from live rolling-rate metrics snapshots.

### Log Viewer

![Log Viewer](images/dashboard-logs.png)

Features:
- Filter by date range, provider, model, status code, trace ID
- Configurable result limit
- Request/response body viewing (when body logging enabled)

---

## Admin API Endpoints

All admin functionality is also available programmatically:

### Configuration

```bash
# Get current config
curl http://localhost:8080/admin/config

# Update config (validate + write + apply)
curl -X PUT http://localhost:8080/admin/config \
  -H 'Content-Type: application/json' \
  -d '{ ... }'

# Validate without applying
curl -X POST http://localhost:8080/admin/config/validate \
  -H 'Content-Type: application/json' \
  -d '{ ... }'

# Hot-reload from disk
curl -X POST http://localhost:8080/admin/config/reload

# Export YAML
curl http://localhost:8080/admin/config/export

# Import YAML (parses, validates, returns config for review; does NOT save)
curl -X POST http://localhost:8080/admin/config/import \
  -H 'Content-Type: application/yaml' \
  --data-binary @config.yaml
```

### Virtual Keys

```bash
curl http://localhost:8080/admin/keys # List
curl -X POST http://localhost:8080/admin/keys # Create
curl http://localhost:8080/admin/keys/{id} # Get
curl -X PATCH http://localhost:8080/admin/keys/{id} # Update
curl -X POST http://localhost:8080/admin/keys/{id}/revoke # Revoke
curl -X POST http://localhost:8080/admin/keys/{id}/reset # Reset spend/token counters (history preserved)
curl -X DELETE http://localhost:8080/admin/keys/{id} # Delete
```

### Provider Budgets

```bash
curl http://localhost:8080/admin/providers/{name}/budget # Limit, spent, remaining, window, next_reset, exhausted
curl -X POST http://localhost:8080/admin/providers/{name}/budget/reset # Zero current-window spend, clear budget_skip
```

Providers declare budgets in config (`budget.limit_usd` + `budget.reset_policy: daily|weekly|monthly|manual`); spend persists across restarts in `budgets.db` and rolls over lazily at the same UTC boundaries as virtual-key budget windows.

### OAuth

```bash
curl -X POST http://localhost:8080/admin/oauth/openai/login   # Start login
curl http://localhost:8080/admin/oauth/openai/status           # Check status
curl -X POST http://localhost:8080/admin/oauth/openai/logout   # Logout
```

### Dashboard Data

```bash
curl http://localhost:8080/dashboard/metrics # Current metrics snapshot
curl http://localhost:8080/dashboard/errors # Recent errors
curl "http://localhost:8080/dashboard/logs?limit=100&provider=openai" # Filtered logs
curl http://localhost:8080/dashboard/rate-history # Trailing-60s per-second request buckets (seeds the request-rate chart)
```

### Memory

```bash
curl "http://localhost:8080/admin/memory/entries?namespace=user::project::myapp"  # List entries
curl -X POST http://localhost:8080/admin/memory/entries \
  -H 'Content-Type: application/json' \
  -d '{"namespace":"user::project::myapp","memory_type":"fact","content":"Uses React 19"}'
curl -X DELETE http://localhost:8080/admin/memory/entries/{id}            # Delete entry
curl -X DELETE http://localhost:8080/admin/memory/namespaces/{namespace}  # Clear namespace
curl http://localhost:8080/admin/memory/stats                             # Store statistics
curl http://localhost:8080/admin/memory/projects                          # Detected projects
```

### ONNX Assets

```bash
curl http://localhost:8080/admin/onnx/status                # Model/runtime readiness
curl -X POST http://localhost:8080/admin/onnx/install \
  -H 'Content-Type: application/json' \
  -d '{"model_path":"./models/perplexity_scorer.onnx"}'    # Install assets
```

### Metrics

```bash
curl -X POST http://localhost:8080/admin/metrics/reset-active  # Reset active request counter
```

---

## Hot Reload

Configuration can be changed and applied without restarting the gateway:

1. **Via Admin Panel** — edit settings and click Save
2. **Via API** — `POST /admin/config/reload` to re-read from disk
3. **Via PUT** — `PUT /admin/config` to validate, save, and apply in one call

On reload:
- All circuit breakers are reset
- New provider settings take effect immediately
- Active requests complete with old settings

---

## Prometheus Metrics

For integration with existing monitoring infrastructure:

```yaml
prometheus:
  enabled: true
  path: "/metrics"
```

Exposes standard Prometheus text format at `http://localhost:8080/metrics`.

Key metrics include:
- `obey_api_requests_total{provider, model, status}`
- `obey_api_request_duration_seconds{provider, model}`
- `obey_api_cache_hits_total{tier}`
- `obey_api_circuit_breaker_state{provider}`
- `obey_api_guardrail_stage_executions_total{pipeline, stage, provider, action}`
- `obey_api_guardrail_stage_latency_ms{pipeline, stage, provider}`

---

## Next Steps

- [Configuration](Configuration) — full config reference
- [Virtual Keys](Virtual-Keys) — key management details
- [Guardrail Pipelines](Guardrail-Pipelines) — policy enforcement
