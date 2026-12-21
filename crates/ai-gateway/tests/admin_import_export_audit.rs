use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use ai_gateway::config::Config;
use ai_gateway::gateway::GatewayServer;
use axum::body::{to_bytes, Body};
use axum::http::{header, Method, Request, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};
use tower::ServiceExt;
use tracing::field::{Field, Visit};
use tracing::{Event, Subscriber};
use tracing_subscriber::layer::{Context, SubscriberExt};
use tracing_subscriber::Layer;

use crate::common;

const CONFIG: &str = "/admin/config";
const IMPORT: &str = "/admin/config/import";
const EXPORT: &str = "/admin/config/export";
const YAML: &str = "application/x-yaml";
const RESPONSE_LIMIT: usize = 1024 * 1024;

struct ConfigApp {
    router: axum::Router,
    path: PathBuf,
    peer: &'static str,
    _dir: tempfile::TempDir,
}

impl ConfigApp {
    async fn new(mut config: Config, peer: &'static str) -> Self {
        common::isolate_databases(&mut config);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        fs::write(&path, serde_yaml::to_string(&config).unwrap()).unwrap();
        let server = GatewayServer::new(config, Some(path.clone())).await.unwrap();
        Self {
            router: server.build_router(),
            path,
            peer,
            _dir: dir,
        }
    }

    async fn request(&self, method: Method, uri: &str, content_type: &str, body: Body) -> Response {
        let mut request = Request::builder()
            .method(method.clone())
            .uri(uri)
            .header("x-forwarded-for", self.peer)
            .header(header::CONTENT_TYPE, content_type);
        if method != Method::GET {
            request = request.header("x-requested-with", "XMLHttpRequest");
        }
        self.router
            .clone()
            .oneshot(request.body(body).unwrap())
            .await
            .unwrap()
    }

    async fn import(&self, body: impl Into<Body>) -> Response {
        self.request(Method::POST, IMPORT, YAML, body.into()).await
    }

    async fn get_config(&self) -> Value {
        let response = self.request(Method::GET, CONFIG, "application/json", Body::empty()).await;
        assert_eq!(response.status(), StatusCode::OK);
        response_json(response).await
    }

    async fn put_config(&self, candidate: &Value) -> Response {
        self.request(Method::PUT, CONFIG, "application/json", Body::from(candidate.to_string())).await
    }
}

fn base_config() -> Config {
    let mut config = common::budget_test_config(None, None);
    config.server.port = 8080;
    config
}

async fn response_json(response: Response) -> Value {
    let status = response.status();
    let bytes = to_bytes(response.into_body(), RESPONSE_LIMIT).await.unwrap();
    serde_json::from_slice(&bytes).unwrap_or_else(|error| {
        panic!("admin response with status {status} did not contain valid JSON: {error}")
    })
}

async fn assert_import_parse_error(response: Response, cause: &str) {
    let status = response.status();
    let body = response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["error"]["type"], "parse_error", "{body}");
    assert!(body["error"]["message"].as_str().is_some_and(|message| message.contains(cause)), "{body}");
}

#[tokio::test]
async fn import_rejects_alias_bomb_before_parsing() {
    let app = ConfigApp::new(base_config(), "203.0.113.30").await;
    let body = "seed: &seed [sample]\nlevel_one: &first [*seed, *seed]\nlevel_two: [*first, *first]\n";
    assert_import_parse_error(app.import(body).await, "anchors (&) or aliases (*)").await;
}

#[tokio::test]
async fn import_rejects_malformed_yaml() {
    let app = ConfigApp::new(base_config(), "203.0.113.31").await;
    assert_import_parse_error(app.import("providers: [\n").await, "Invalid YAML:").await;
}

#[tokio::test]
async fn import_returns_validation_errors_for_parseable_config() {
    let app = ConfigApp::new(base_config(), "203.0.113.32").await;
    let mut candidate = base_config();
    candidate.server.port = 0;
    let response = app.import(serde_yaml::to_string(&candidate).unwrap()).await;
    let status = response.status();
    let body = response_json(response).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
    assert_eq!(body["valid"], false, "{body}");
    let errors = body["errors"].as_array().expect("validation errors array");
    assert!(errors.iter().any(|error| error.as_str().is_some_and(|message| message.contains("Port number"))), "{body}");
}

#[tokio::test]
async fn import_rejects_empty_body() {
    let app = ConfigApp::new(base_config(), "203.0.113.33").await;
    assert_import_parse_error(app.import(Body::empty()).await, "Import body is empty").await;
}

#[tokio::test]
async fn export_omits_plaintext_provider_key() {
    // F-37 (Req 20.1h): a provider key entered through the admin API is
    // stored encrypted (`normalize_config_for_storage`); the plaintext must
    // never reach the YAML download.
    const KEY: &str = "sk-export-audit-fixture-not-a-real-key";
    let app = ConfigApp::new(base_config(), "203.0.113.34").await;
    let mut candidate = app.get_config().await;
    candidate["providers"][0]["api_key_env"] = json!(KEY);
    let applied = app.put_config(&candidate).await;
    assert_eq!(applied.status(), StatusCode::OK, "key save must succeed");

    let response = app.request(Method::GET, EXPORT, YAML, Body::empty()).await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CONTENT_TYPE], YAML);
    let bytes = to_bytes(response.into_body(), RESPONSE_LIMIT).await.unwrap();
    let yaml = std::str::from_utf8(&bytes).unwrap();
    assert!(!yaml.contains(KEY), "export contained the plaintext provider key");
    let exported: Config = serde_yaml::from_str(yaml).expect("export is a YAML config");
    assert_eq!(exported.providers[0].name, "budget-provider");
}

#[derive(Default)]
struct AuditFields(BTreeMap<String, String>);

impl Visit for AuditFields {
    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
}

type AuditEvents = Arc<Mutex<Vec<BTreeMap<String, String>>>>;

struct AuditCapture(AuditEvents);

impl<S: Subscriber> Layer<S> for AuditCapture {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if event.metadata().target() == "audit" {
            let mut fields = AuditFields::default();
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }
    }
}

#[tokio::test]
async fn import_review_and_config_put_emit_one_audit_event_each() {
let peer = "203.0.113.35";
let app = ConfigApp::new(base_config(), peer).await;
let saved = fs::read(&app.path).unwrap();
let live = app.get_config().await;
let events = AuditEvents::default();
let subscriber = tracing_subscriber::registry().with(AuditCapture(events.clone()));
let guard = tracing::subscriber::set_default(subscriber);

let mut candidate = live.clone();
candidate["server"]["request_timeout_seconds"] = json!(45);
candidate["providers"][0]["user_agent"] = json!("&literal *literal");
let response = app.import(serde_yaml::to_string(&candidate).unwrap()).await;
assert_eq!(response.status(), StatusCode::OK);
let reviewed = response_json(response).await;
assert_eq!(reviewed["valid"], true);
assert_eq!(reviewed["config"]["server"]["request_timeout_seconds"], 45);
assert_eq!(reviewed["config"]["providers"][0]["user_agent"], "&literal *literal");
assert_eq!(fs::read(&app.path).unwrap(), saved);
assert_eq!(app.get_config().await, live);
assert_eq!(events.lock().unwrap().len(), 1);

let mut candidate = reviewed["config"].clone();
let applied = app.put_config(&candidate).await;
assert_eq!(applied.status(), StatusCode::OK);
assert_eq!(app.get_config().await["server"]["request_timeout_seconds"], 45);
assert_eq!(events.lock().unwrap().len(), 2);

candidate["server"]["port"] = json!(0);
let rejected = app.put_config(&candidate).await;
assert_eq!(rejected.status(), StatusCode::BAD_REQUEST);
assert_eq!(response_json(rejected).await["error"]["type"], "validation_error");
drop(guard);

let events = events.lock().unwrap();
let expected = [("config.import", "success"), ("config.update", "success"), ("config.update", "failure")];
assert_eq!(events.len(), expected.len(), "{events:?}");
for (event, (action, outcome)) in events.iter().zip(expected) {
assert_eq!(event.get("actor").map(String::as_str), Some("anonymous"));
assert_eq!(event.get("peer_ip").map(String::as_str), Some(peer));
assert_eq!(event.get("action").map(String::as_str), Some(action));
assert_eq!(event.get("target").map(String::as_str), Some("config"));
assert_eq!(event.get("outcome").map(String::as_str), Some(outcome));
}
}

/// Install the audit-capture layer for the current thread and return
/// the shared event sink plus the scope guard (drop it before reading
/// the events: the lock must not be held while requests run).
fn audit_sink() -> (
AuditEvents,
tracing::subscriber::DefaultGuard,
) {
let events = AuditEvents::default();
let subscriber = tracing_subscriber::registry().with(AuditCapture(events.clone()));
let guard = tracing::subscriber::set_default(subscriber);
(events, guard)
}

/// Assert one captured audit event in full: actor, peer, action,
/// target, outcome (the uniform shape `emit_admin_audit` promises).
fn assert_audit_event(
event: &BTreeMap<String, String>,
peer: &str,
action: &str,
target: &str,
outcome: &str,
) {
assert_eq!(event.get("actor").map(String::as_str), Some("anonymous"), "{event:?}");
assert_eq!(event.get("peer_ip").map(String::as_str), Some(peer), "{event:?}");
assert_eq!(event.get("action").map(String::as_str), Some(action), "{event:?}");
assert_eq!(event.get("target").map(String::as_str), Some(target), "{event:?}");
assert_eq!(event.get("outcome").map(String::as_str), Some(outcome), "{event:?}");
}

/// `POST /admin/keys` and `POST /admin/keys/{id}/revoke` each emit
/// exactly one `virtual_key.create` / `virtual_key.revoke` audit event
/// naming the key (by name on create, by id on revoke).
#[tokio::test]
async fn virtual_key_create_and_revoke_emit_audit_events() {
let peer = "203.0.113.36";
let app = ConfigApp::new(base_config(), peer).await;
let (events, guard) = audit_sink();

let created = app
.request(
Method::POST,
"/admin/keys",
"application/json",
Body::from(json!({ "name": "audit-key" }).to_string()),
)
.await;
assert_eq!(created.status(), StatusCode::CREATED);
let body = response_json(created).await;
let key_id = body["id"].as_str().expect("key id").to_string();

let revoked = app
.request(
Method::POST,
&format!("/admin/keys/{key_id}/revoke"),
"application/json",
Body::empty(),
)
.await;
assert_eq!(revoked.status(), StatusCode::OK);

drop(guard);
let events = events.lock().unwrap();
assert_eq!(events.len(), 2, "{events:?}");
assert_audit_event(&events[0], peer, "virtual_key.create", "audit-key", "success");
assert_audit_event(&events[1], peer, "virtual_key.revoke", &key_id, "success");
}

/// `PUT /admin/webhooks` emits exactly one `webhooks.update` audit
/// event on the success path.
#[tokio::test]
async fn webhooks_update_emits_audit_event() {
let peer = "203.0.113.37";
let app = ConfigApp::new(base_config(), peer).await;
let (events, guard) = audit_sink();

let webhooks = json!({
"endpoints": [{
"url": "https://hooks.example.com/alerts",
"secret": "whsec_audit_fixture",
}],
"allowed_private_hosts": [],
});
let applied = app
.request(
Method::PUT,
"/admin/webhooks",
"application/json",
Body::from(webhooks.to_string()),
)
.await;
assert_eq!(applied.status(), StatusCode::OK);

drop(guard);
let events = events.lock().unwrap();
assert_eq!(events.len(), 1, "{events:?}");
assert_audit_event(&events[0], peer, "webhooks.update", "webhooks", "success");
}

/// `POST /admin/config/history/{id}/restore` emits exactly one
/// `config_history.restore` audit event naming the restored snapshot
/// id. The snapshot under test is the pre-write state captured by a
/// preceding full-config PUT (the same seam the safety-net tests pin).
#[tokio::test]
async fn config_history_restore_emits_audit_event() {
let peer = "203.0.113.38";
let app = ConfigApp::new(base_config(), peer).await;

// One distinct save: the pre-write state (base config) is captured
// as the snapshot the restore will reinstate.
let mut candidate = app.get_config().await;
candidate["server"]["request_timeout_seconds"] = json!(45);
let applied = app.put_config(&candidate).await;
assert_eq!(applied.status(), StatusCode::OK);

let history = app
.request(Method::GET, "/admin/config/history", "application/json", Body::empty())
.await;
assert_eq!(history.status(), StatusCode::OK);
let history = response_json(history).await;
let id = history["snapshots"][0]["id"]
.as_i64()
.expect("history carries the captured snapshot");

let (events, guard) = audit_sink();
let restored = app
.request(
Method::POST,
&format!("/admin/config/history/{id}/restore"),
"application/json",
Body::empty(),
)
.await;
assert_eq!(restored.status(), StatusCode::OK);

drop(guard);
let events = events.lock().unwrap();
assert_eq!(events.len(), 1, "{events:?}");
assert_audit_event(&events[0], peer, "config_history.restore", &id.to_string(), "success");
}
