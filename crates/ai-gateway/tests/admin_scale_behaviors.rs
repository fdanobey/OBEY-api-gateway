use std::sync::Arc;

use ai_gateway::gateway::GatewayServer;
use axum::body::{to_bytes, Body};
use axum::http::{header, request::Builder, Method, Request, StatusCode};
use axum::response::Response;
use serde_json::{json, Value};
use tokio::sync::Barrier;
use tower::ServiceExt;

use crate::common;

const INDEX: &str = "/admin";
const CONFIG: &str = "/admin/config";
const BODY_LIMIT: usize = 4 * 1024 * 1024;

struct AdminApp {
    router: axum::Router,
    peer: &'static str,
    _dir: tempfile::TempDir,
}

impl AdminApp {
    async fn new(admin_path: &str, dashboard_path: &str, peer: &'static str) -> Self {
        let mut config = common::budget_test_config(None, None);
        config.server.port = 8080;
        config.admin.path = admin_path.to_owned();
        config.dashboard.path = dashboard_path.to_owned();
        common::isolate_databases(&mut config);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.yaml");
        let server = GatewayServer::new(config.clone(), Some(path.clone()))
            .await
            .unwrap();
        std::fs::write(path, serde_yaml::to_string(&config).unwrap()).unwrap();
        Self {
            router: server.build_router(),
            peer,
            _dir: dir,
        }
    }

    fn request(&self, method: Method, uri: &str) -> Builder {
        let mut builder = Request::builder().uri(uri).header("x-forwarded-for", self.peer);
        if method != Method::GET {
            builder = builder.header("x-requested-with", "XMLHttpRequest");
        }
        builder.method(method)
    }

    async fn send(&self, request: Request<Body>) -> Response {
        self.router.clone().oneshot(request).await.unwrap()
    }

    async fn get(&self, uri: &str) -> Response {
        self.send(self.request(Method::GET, uri).body(Body::empty()).unwrap())
            .await
    }

    async fn config(&self) -> Value {
        let response = self.get(CONFIG).await;
        assert_eq!(response.status(), StatusCode::OK);
        let bytes = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }
}

#[tokio::test]
async fn admin_index_revalidates_with_etag() {
    for index_path in [INDEX, "/admin/"] {
        let app = AdminApp::new(index_path, "/dashboard", "203.0.113.50").await;
        let response = app.get(index_path).await;
        assert_eq!(response.status(), StatusCode::OK, "GET {index_path}");
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
        let etag = response.headers()[header::ETAG].to_str().unwrap();
        let digest = etag
            .strip_prefix('"')
            .and_then(|value| value.strip_suffix('"'))
            .expect("ETag must be strong and quoted");
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|byte| byte.is_ascii_hexdigit()));

        for validator in [etag, "*"] {
            let request = app
                .request(Method::GET, index_path)
                .header(header::IF_NONE_MATCH, validator)
                .body(Body::empty())
                .unwrap();
            let response = app.send(request).await;
            assert_eq!(response.status(), StatusCode::NOT_MODIFIED);
            assert_eq!(response.headers()[header::ETAG], etag);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
            let body = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
            assert!(body.is_empty(), "304 must have an empty body");
        }
    }
}

#[tokio::test]
async fn admin_index_uses_custom_mount_paths() {
    let app = AdminApp::new("/ops/console", "/ops/dashboard", "203.0.113.51").await;
    let response = app.get("/ops/console").await;
    assert_eq!(response.status(), StatusCode::OK);
    let bytes = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
    let html = std::str::from_utf8(&bytes).unwrap();
    assert!(html.contains(r#"<base href="/ops/console/">"#));
    assert!(html.contains(r#"href="/ops/dashboard" id="dashboard-link""#));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_index_serves_during_config_put() {
    const READERS: usize = 8;

    let app = Arc::new(AdminApp::new("/admin", "/dashboard", "203.0.113.52").await);
    let mut candidate = app.config().await;
    candidate["server"]["request_timeout_seconds"] = json!(45);
    let put_request = app
        .request(Method::PUT, CONFIG)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(candidate.to_string()))
        .unwrap();
    let start = Arc::new(Barrier::new(READERS + 1));
    let writer = tokio::spawn({
        let app = Arc::clone(&app);
        let start = Arc::clone(&start);
        async move {
            start.wait().await;
            app.send(put_request).await
        }
    });
    let readers: Vec<_> = (0..READERS)
        .map(|_| {
            let app = Arc::clone(&app);
            let start = Arc::clone(&start);
            tokio::spawn(async move {
                start.wait().await;
                app.get(INDEX).await.status()
            })
        })
        .collect();

    let response = writer.await.expect("config PUT task panicked");
    let status = response.status();
    let body = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
    assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
    for reader in readers {
        assert_eq!(reader.await.expect("index GET task panicked"), StatusCode::OK);
    }
    assert_eq!(app.config().await["server"]["request_timeout_seconds"], 45);
}

#[tokio::test]
async fn admin_embedded_asset_is_cacheable() {
    let app = AdminApp::new("/admin", "/dashboard", "203.0.113.53").await;
    let response = app.get("/admin/icon.ico").await;
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[header::CACHE_CONTROL], "public, max-age=86400");
    assert_eq!(response.headers()[header::CONTENT_TYPE], "image/x-icon");
    let body = to_bytes(response.into_body(), BODY_LIMIT).await.unwrap();
    assert!(!body.is_empty());
}
