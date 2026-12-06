# Config History & Rollback

Every write to `config.yaml` — an admin-panel save, an API `PUT`, a reload from disk, a restore, or a startup rewrite — captures the replaced file as a snapshot first. The result is a bounded, locally stored history of your configuration with a one-click, validated rollback to any point in it. If a change breaks routing, you are two clicks and one confirm away from the config that worked.

The feature is on by default with one knob, adds no new services, and never blocks a save.

---

## What Gets Captured

| Trigger | Snapshot source | Notes |
|---------|----------------|-------|
| Any admin config save (`PUT /admin/config`, smart-routing, webhooks, prompt-library sub-panels) | `api-save` | Captured before the file is overwritten |
| `POST /admin/config/reload` | `reload` | Captured before the on-disk file is applied |
| Gateway restart / port reassignment / first-launch persist | `startup` | A startup reconcile captures when the on-disk file differs from what was last applied |
| Restore itself | `restore` | The pre-restore state is captured before anything changes, so an undo is always possible |

Snapshots hold the **pre-write** bytes of the file — the state that is about to be replaced, which is exactly what you need to recover. Identical consecutive saves are deduplicated by content hash: re-saving the same file does not fill the history. Retention is bounded and evicts oldest-first.

---

## Recovery Flow

Open the admin panel's config area and find the **Config History** card. Each row shows when the snapshot was taken, what triggered it, a summary of what changed, and the payload size.

1. Pick the snapshot you want to go back to and click **Restore**.
2. A confirm dialog shows what will happen. Confirm.
3. The gateway validates the snapshot's configuration, writes it to `config.yaml`, and hot-applies it.

The restore response and the panel toast both carry the same disclosure:

> Applying the restored configuration resets runtime state (circuit breakers, rate limiters, retry budgets, sticky cache, HTTP clients) exactly like any config reload.

That is the same runtime reset any config change performs — circuit breakers re-close, latency history clears — not an extra penalty for restoring.

Because the pre-restore state is itself captured (source `restore`), a restore can be undone with one more restore of that snapshot.

[[images/admin-config-history.png]]

---

## Drift Indicator

The history list reports `drift: true` when the bytes on disk differ from the hash the gateway last applied — the signature of a hand edit (or any out-of-band write) to `config.yaml` while the gateway is running. The admin panel shows a drift banner in that state. `POST /admin/config/reload` applies the on-disk file and the indicator clears.

---

## Storage & Secrets

Snapshots live in a SQLite database (`config_history.db`, a sibling of `logs.db`) and are **encrypted at rest** with the same AES-256-GCM master key that encrypts provider credentials. Restoring a snapshot that carries an encrypted provider key round-trips exactly like a restart — no re-entering credentials.

If the master key is unavailable, the store degrades to redact-and-flag rather than storing plaintext: the snapshot is saved with credential-bearing fields masked and `redacted_at_rest: true` on its row.

Every read surface (list, snapshot fetch, diff) redacts before serializing — a plaintext key literal never reaches a response. Env-var references (e.g. `OPENAI_API_KEY`) are names, not secrets, and stay visible.

---

## Configuration

```yaml
config_history:
  max_snapshots: 50   # default; 0 disables capture and restore
```

- `max_snapshots` bounds retention, evicting the oldest snapshots beyond the limit.
- `0` disables the feature: saves still succeed (capture never blocks a save), history endpoints report `enabled: false`, and restore answers `409`.

---

## Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/admin/config/history?offset=&limit=` | GET | List snapshots (newest first) with total, per-snapshot summaries, and the drift flag |
| `/admin/config/history/{id}` | GET | One snapshot: metadata plus redacted YAML |
| `/admin/config/history/diff?from={id\|current}&to={id\|current}` | GET | Field-level diff between two snapshots or a snapshot and the live config |
| `/admin/config/history/{id}/restore` | POST | Validated rollback: pre-restore capture, then apply |

---

## Why Not…

- **Git-backed history** — SQLite is local, zero-config, and encrypted; git coexists at the file level if you want it.
- **Automatic rollback on failure** — there is no reliable generic "config failed" signal; a false auto-rollback is worse than one-click manual rollback.
- **Approval workflows** — single-operator product; teams needing review get more from git PRs.
- **Unlimited history** — bounded retention is the proven simple model.
- **Canary rollout** — the gateway runs a single live config; gradual rollout would be a different architecture.

---

## Implementation Notes

- One capture seam (`capture_before_overwrite`) serves every write path; the write-path inventory is pinned by tests so a new save path cannot silently skip capture.
- Capture failures are log-and-continue: an unhealthy store never fails or delays a save.
- Restore reuses the exact save pipeline (validate → `save_config` → apply) — there is no second write path, and a snapshot that fails validation leaves disk, live state, and history untouched.
