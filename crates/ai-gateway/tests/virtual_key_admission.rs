//! Streaming-door permit admission regression tests (spec
//! virtual-keys-enterprise-readiness review remediation).
//!
//! A keyed SSE chat request must settle exactly one usage row and leave no
//! residual reserved permit or unknown liability behind. Guards the
//! pass-through SSE settlement gap: the relay's Completed arm emits the
//! BillableUsage event (`record_streaming_success_billed`) that settles
//! the admission permit instead of stranding it for lease expiry.
//!
//! Fixture helpers (config, SSE mount, stream request, usage polling) are
//! shared with the other virtual_key_* files via `tests/common`.

use crate::common;
use crate::common::{vk_mount_openai_chat_sse, vk_stream_chat_request, vk_wait_for_usage};

use ai_gateway::gateway::GatewayServer;
use ai_gateway::virtual_keys::models::CreateKeyParams;
use ai_gateway::virtual_keys::VirtualKeyManager;
use wiremock::MockServer;

const TEST_MODEL: &str = common::VK_TEST_MODEL;

fn default_create_params() -> CreateKeyParams {
CreateKeyParams {
name: Some("admission-stream".to_string()),
..common::default_create_params()
}
}

struct TestHarness {
server: GatewayServer,
mock: MockServer,
}

impl TestHarness {
async fn new() -> Self {
let mock = MockServer::start().await;
let mut config = common::vk_test_config(&mock.uri(), TEST_MODEL);
common::isolate_databases(&mut config);
let server = GatewayServer::new(config, None).await.unwrap();
Self { server, mock }
}

fn manager(&self) -> &VirtualKeyManager {
&self.server.state.virtual_key_manager
}

fn router(&self) -> axum::Router {
self.server.build_router()
}
}

/// SSE body whose final frame carries usage, so the pass-through relay
/// completes with reassembled usage (`RelayOutcome::Completed`).
async fn mount_openai_chat_sse(mock: &MockServer) {
vk_mount_openai_chat_sse(mock, TEST_MODEL).await;
}

async fn stream_chat(app: axum::Router, bearer: &str) -> (axum::http::StatusCode, String) {
vk_stream_chat_request(app, bearer, TEST_MODEL, "hello").await
}

#[tokio::test]
async fn sse_chat_with_virtual_key_settles_one_usage_row_and_no_residual_reservation() {
let h = TestHarness::new().await;
mount_openai_chat_sse(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = stream_chat(h.router(), &created.key).await;
assert_eq!(status, axum::http::StatusCode::OK, "SSE request must succeed: {body}");
assert!(
body.contains("chat.completion.chunk"),
"expected streamed chat chunks, got: {body}"
);

// Settlement is asynchronous (the sink runs off the request path); the
// shared poll helper bounds the wait on the durable aggregate.
let aggregate = vk_wait_for_usage(h.manager(), &created.id, 1).await;
assert_eq!(
aggregate.total_requests, 1,
"exactly one settled usage row expected, saw {aggregate:?}"
);
assert_eq!(aggregate.total_input_tokens, 10);
assert_eq!(aggregate.total_output_tokens, 5);

// No residual reserved permit / unknown liability: settlement must be a
// known-usage event (the SSE frames carried usage), never a lease-expiry
// unknown marker.
let unknown = h
.manager()
.store_for_priority()
.list_unknown_liabilities()
.expect("unknown liability listing succeeds");
assert!(
unknown.is_empty(),
"streamed request left unknown liability behind: {unknown:?}"
);
}

/// The emitted `BillableUsage` must carry the admission context stashed on
/// the request (`stash_billable_admission`): the settled usage event's
/// `permit_id` joins a real reservation row and its `window_id` equals the
/// reservation's window — never a nil permit or an epoch fallback window.
#[tokio::test]
async fn emitted_usage_carries_stashed_permit_and_window() {
let h = TestHarness::new().await;
mount_openai_chat_sse(&h.mock).await;

let created = h.manager().create_key(default_create_params()).await.unwrap();

let (status, body) = stream_chat(h.router(), &created.key).await;
assert_eq!(status, axum::http::StatusCode::OK, "SSE request must succeed: {body}");

vk_wait_for_usage(h.manager(), &created.id, 1).await;

// Read the durable join directly: events.permit_id must reference the
// reservation the admission minted, and both rows must agree on the
// budget window selected at admission.
let db_path = h
.manager()
.database_path()
.to_path_buf();
let conn = rusqlite::Connection::open(&db_path).expect("open keys.db");
let (event_permit, event_window): (Option<String>, String) = conn
.query_row(
"SELECT permit_id, window_id FROM virtual_key_usage_events \
WHERE key_id = ?1 ORDER BY recorded_at LIMIT 1",
rusqlite::params![created.id],
|row| Ok((row.get(0)?, row.get(1)?)),
)
.expect("settled usage event row");

let event_permit = event_permit.expect("usage event must carry a permit_id");
assert!(
!event_permit.is_empty() && event_permit != uuid::Uuid::nil().to_string(),
"usage event must not carry a nil permit_id, got {event_permit}"
);

let (reservation_window, reservation_state): (String, String) = conn
.query_row(
"SELECT window_id, state FROM virtual_key_reservations WHERE permit_id = ?1",
rusqlite::params![event_permit],
|row| Ok((row.get(0)?, row.get(1)?)),
)
.unwrap_or_else(|error| {
panic!("permit {event_permit} must join a durable reservation row: {error}")
});
assert_eq!(
event_window, reservation_window,
"event window must equal the admission-time reservation window"
);
assert_eq!(
reservation_state, "settled",
"the joined reservation must be closed by this settlement"
);
}
