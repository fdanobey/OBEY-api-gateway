# Admin SSO, RBAC & MFA

OBEY API Gateway can replace the shared admin password with per-person sign-in: OIDC single sign-on, three fixed roles, and TOTP multi-factor authentication with recovery codes. Everything runs inside the gateway binary. State lives in a local SQLite store next to the other gateway databases, and there is no external identity server to operate beyond the IdP you already have.

All of it is off by default. A config without `admin.auth.oidc.enabled` behaves exactly as before: Basic auth, loopback-open, and warned-legacy modes are unchanged.

---

## Quick Start

### 1. Set the public URL

SSO needs to know the address browsers use to reach the gateway, because the redirect URL is derived from it. Without `server.public_url`, enabling SSO is a save-time validation error.

```yaml
server:
  public_url: "https://gateway.example.com"
```

### 2. Configure the IdP

```yaml
admin:
  enabled: true
  path: "/admin"
  auth:
    enabled: false
    store_path: "./admin-auth.db"
    require_mfa: true
    oidc:
      enabled: true
      issuer: "https://idp.example.com"
      client_id: "obey-gateway"
      client_secret_env: "OIDC_CLIENT_SECRET"
      allowed_domains: ["example.com"]
      allow_basic_fallback: false
```

```powershell
$env:OIDC_CLIENT_SECRET = "your-client-secret"
ai-gateway --config ./config.yaml
```

The client secret is read from the environment variable named by `client_secret_env` and is never written to the config file. This matches how `username_env` and `password_env` work for Basic auth. Do not paste the secret itself into the YAML.

### Config reference

| Field | Required | Purpose |
|-------|----------|---------|
| `server.public_url` | when SSO is enabled | Base URL for the OIDC redirect (`{public_url}/admin/auth/callback`). Save-time error when missing. |
| `admin.auth.oidc.enabled` | yes | Master switch. Off by default. |
| `admin.auth.oidc.issuer` | yes | Issuer identifier. Discovery is fetched from `{issuer}/.well-known/openid-configuration` at login time. |
| `admin.auth.oidc.client_id` | yes | Client ID the IdP issued for this gateway. |
| `admin.auth.oidc.client_secret_env` | yes | Name of the env var holding the client secret. |
| `admin.auth.oidc.authorization_endpoint` | no | YAML-only override. Discovery fills it when unset. |
| `admin.auth.oidc.token_endpoint` | no | YAML-only override. |
| `admin.auth.oidc.jwks_endpoint` | no | YAML-only override. |
| `admin.auth.oidc.allowed_domains` | no | Email-domain allow-list. Empty means allow everyone the IdP authenticates. |
| `admin.auth.oidc.allow_basic_fallback` | no | Opt-in break-glass Basic auth while SSO is on. Default `false`. |
| `admin.auth.store_path` | no | Location of the auth store (users, sessions, TOTP seeds, audit events). Default `./admin-auth.db`. |
| `admin.auth.require_mfa` | no | Force TOTP enrollment for `admin` and `operator` users at next login. Default `false`. |

The client secret is sent with `client_secret_post` or `client_secret_basic` depending on what the IdP expects; check your IdP's client settings if the token exchange is rejected.

Issuer reachability is not checked when you save the config. A bad issuer URL saves with a warning and fails at the next login attempt, so a broken IdP never blocks a config save.

---

## Login Flows

### SSO login

1. An unauthenticated API request to `/admin` or `/dashboard` gets `401` with `{"error":{"type":"authentication_required","redirect":"/admin/auth/login"}}`. A browser navigation (a GET or HEAD with an HTML or missing `Accept` header) is sent to the login route with a `302` instead. The Basic-auth prompt is no longer used.
2. The browser is sent to the IdP with an Authorization Code + PKCE request (S256), a single-use `state`, and a `nonce`.
3. The IdP redirects back to `/admin/auth/callback`. The gateway exchanges the code, fetches the JWKS (cached for 15 minutes), and verifies the ID token signature, `iss`, `aud`, `exp`, and `nonce`.
4. If the token's email domain is not in `allowed_domains`, the login is rejected with a `403` page that names the reason. No session is created.
5. On success a session cookie is issued and the audit trail records the login with method `sso`.

A first-time SSO user is created automatically with the `viewer` role. Raising the role to `operator` or `admin` is done by an admin in the Access Control section of the admin panel. There is no role-mapping configuration.

Signing out (`POST /admin/auth/logout`) destroys the gateway session only. The IdP session is left alone, so the next visit may sign you straight back in. RP-initiated logout is a documented limitation.

Every login outcome is written to the audit store, not just the log: successful local, SSO, and break-glass logins as `auth.success` (with the actor, login method, and source address), failed password and second-factor attempts as `auth.failed`, and a throttle trip as `auth.throttled`. The Audit view lists them by class.

### Local login

When SSO is off and local users exist, admin surfaces show a username and password page. Passwords are stored as salted Argon2id hashes, new passwords must be at least 12 characters, and a failed login returns the same generic error whether the username or the password was wrong. Once signed in, local users get the same roles, MFA, and audit behavior as SSO users, with login method `local`.

### MFA step

If the user has TOTP enabled, a local-password login alone answers `401` with `{"error":{"type":"mfa_required","ticket":"..."}}`: a single-use ticket that stands in for the password-checked user. The client sends that ticket plus the current 6-digit code to `POST /admin/auth/mfa/verify` as `{"ticket":"...","code":"123456"}`, and a session is issued on success. The ticket is consumed either way, so a wrong code means going back to the password step; there is no username-plus-code verification. An incorrect code gives the same error as an incorrect password, so the response never reveals which one was wrong. Codes are valid for one time step on either side of the current one, and a code that was already accepted is rejected if replayed inside that window.

SSO logins skip the local TOTP prompt because the IdP has already performed MFA. The one exception is `require_mfa`: an SSO identity that already holds the `admin` or `operator` role but has no TOTP seed gets the enrollment gate below instead of a session.

### Recovery codes

When enrollment finishes, the gateway shows 10 single-use recovery codes exactly once. Only their SHA-256 hashes are stored, and the user must confirm the codes were saved before continuing. A recovery code can take the place of the TOTP code at login, on both the password step (`recovery_code` instead of `totp_code`) and the ticket step (`recovery_code` instead of `code`). It is consumed on use, and the login response reports how many are left as `recovery_codes_remaining`; the admin panel uses that to prompt for regenerating the set before it runs out.

### The `require_mfa` enrollment gate

With `admin.auth.require_mfa` on, an `admin` or `operator` without TOTP enrollment cannot get a full session. The login answers `401` with `{"error":{"type":"mfa_enrollment_required"}}` and sets a pre-enrollment cookie that reaches only the enrollment surface (`POST /admin/auth/mfa/enroll`, `POST /admin/auth/logout`, and the own-sessions list). Any other admin route answers the same `401 mfa_enrollment_required` plus an audit event, so a half-enrolled account cannot do anything else. The admin panel reads the marker, switches to the enrollment view, and lets the user enroll with that same cookie; once the seed is stored, a fresh sign-in with the authenticator code issues a normal session. `viewer` accounts are exempt.

---

## Roles (RBAC)

Roles are cumulative: `admin` can do everything `operator` can, and `operator` everything `viewer` can.

| Capability | viewer | operator | admin |
|------------|:------:|:--------:|:-----:|
| Read-only views (logs, metrics, status, cost reports) | yes | yes | yes |
| Manage virtual keys, guardrails, prompts, webhooks, model deprecations, updates, log cleanup | no | yes | yes |
| Save, reload, or restore config; manage users and roles; SSO and MFA settings; history rollback; audit view | no | no | yes |
| Manage own MFA and own sessions | yes | yes | yes |

Anything the matrix does not classify is open to `viewer` for reads and restricted to `admin` for mutations. This default keeps a newly added admin route locked down until someone classifies it.

A denied mutation returns `403` with `{"error":{"type":"forbidden","message":"role viewer lacks permission for this action"}}`. The handler does not run, and an audit event records who attempted what.

Role changes apply on the user's next request without forcing a new login, because the role is read from the store on every request. Unclassified routes default to admin-only for mutations (fail closed).

When only Basic auth is enabled (no SSO, no local users), the Basic-auth username acts as an implicit `admin` and no user store is needed.

---

## MFA Enrollment and Reset

### Enrolling

Admin and operator users find TOTP enrollment in the Security section of the admin panel. The gateway shows a QR code and a manual entry key, both bound to the signed-in user. The seed is stored encrypted with the gateway's master-key envelope, never in plaintext.

### Admin MFA reset

If a user loses their authenticator, an admin resets the user's MFA from the user-management table. The reset is written to the audit trail, and all of that user's existing sessions are ended. The user then enrolls again at the next login.

### Lockout recovery

Five failed passwords or codes from one source address within 60 seconds lock that address out for 15 minutes. The lockout is keyed on the source address, so an admin MFA reset alone does not clear it; the address has to wait for the backoff to expire. A valid attempt after the wait succeeds normally, with nothing to reset by hand.

---

## Sessions

| Limit | Value |
|-------|-------|
| Idle timeout | 60 minutes without activity |
| Absolute lifetime | 12 hours from login |
| Persistence | survives gateway restarts (durable store) |
| Cookie | `HttpOnly`, `SameSite=Lax`, `Secure` on HTTPS, scoped to the admin mount |

The two timeouts are fixed and not configurable.

The Sessions page lists your own sessions with source IP, user agent, creation time, and last use. You can revoke any of them individually. An admin can list another user's sessions at `GET /admin/auth/users/{username}/sessions` and revoke one of them at `DELETE /admin/auth/users/{username}/sessions/{id}`; the admin panel's user table exposes this as an End sessions action.

Deleting a user, resetting their MFA, or changing their own MFA enrollment (enroll or disable) ends that user's other sessions everywhere. Changing a role does not.

---

## Break-Glass Access

With SSO enabled, `allow_basic_fallback` decides whether the existing Basic-auth credential still works. It is `false` by default, so an IdP outage means nobody gets in, and the startup log warns that no fallback exists.

Set it to `true` to keep the env-var credential as an emergency admin:

```yaml
admin:
  auth:
    oidc:
      enabled: true
      allow_basic_fallback: true
```

Break-glass logins bypass TOTP enrollment and lockout counters, and every one is recorded in the audit trail with the method `break-glass`, shown as its own class in the Audit view. Leave the flag off unless you accept that a shared password can override SSO and MFA.

---

## Troubleshooting

### Login fails with "Could not reach the identity provider"

The gateway could not fetch discovery or one of the configured endpoints at login time. The error page names the failed endpoint. Nothing is wrong with your saved config: issuer reachability is checked when someone logs in, so the save succeeded. Verify the issuer URL and endpoint overrides from the gateway host, then retry. Basic auth is not tried as a fallback for that attempt.

### Login rejected with a 403 identity page

Either the ID token failed a check (signature, issuer, audience, expiry, or nonce) or the email domain is not in `allowed_domains`. The page names which check failed. For a domain rejection, add the domain to the list or ask an IdP administrator to correct the account's email. The audit trail records the rejection as `sso.login.rejected`.

### Locked out with 429

The admin login throttle allows 5 failures per source address in 60 seconds, then backs off for 15 minutes. The `429` response carries a `Retry-After` header with the remaining time. Failed password, TOTP, and recovery-code attempts all count toward it, as they do for Basic auth. An admin MFA reset does not lift the lockout, since the counter belongs to the address.

### Admin panel returns 503 `authentication_unavailable`

The auth store at `store_path` could not be opened or written. Admin surfaces fail closed with `503` and `Retry-After: 5` and serve no content while the session check is down. Check that the path exists and is writable by the gateway process. Once storage recovers, valid cookies work again without operator action.

### Admin panel returns 403 `forbidden`

Your role does not permit the action. The message names the role. Ask an admin to raise it if the access is intended.

### SSO settings save returns 409

Another change to the config landed after this page was loaded. Reload the page so it picks up the current `X-Obey-Config-Revision`, then apply the change again. The SSO settings form takes part in the same revision guard and write lock as every other config mutation.

### Enabling SSO fails validation

The error names the missing field. SSO needs `issuer`, `client_id`, `client_secret_env`, and `server.public_url`. Fix the named field and save again.

### Callback returns a CSRF error from another route

Only `/admin/auth/callback` is exempt from the CSRF custom-header check, because the IdP's redirect cannot carry `X-Requested-With`. Safety there rests on the single-use `state` and the PKCE code. Every other auth route keeps the full check, and admin UI requests go through the `adminFetch` wrapper. A CSRF error on any other auth route means the `X-Requested-With` header is missing from the request.

---

## Routes

| Route | Access |
|-------|--------|
| `GET /admin/auth/login` | pre-auth, throttled |
| `GET /admin/auth/callback` | pre-auth, CSRF-exempt by exact path |
| `POST /admin/auth/local/login` | pre-auth, throttled |
| `POST /admin/auth/mfa/verify` | pre-auth, throttled (takes `{ticket, code}` or `{ticket, recovery_code}`) |
| `POST /admin/auth/logout` | pre-auth |
| `POST /admin/auth/mfa/enroll`, `POST /admin/auth/mfa/disable` | any signed-in user (own MFA) |
| `GET /admin/auth/sessions`, `DELETE /admin/auth/sessions/{id}` | any signed-in user (own sessions) |
| `GET /admin/auth/users/{username}/sessions`, `DELETE /admin/auth/users/{username}/sessions/{id}` | admin (other users' sessions) |
| User management, role changes, MFA reset for others, SSO settings, audit view | admin |

---

## Related

- [Security](Security) — Basic auth, master key, TLS
- [Admin Panel & Dashboard](Admin-Panel-and-Dashboard) — panel overview
