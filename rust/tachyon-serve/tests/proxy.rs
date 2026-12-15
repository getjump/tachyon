//! Proxy fallback, merged model listing, canonical thinking fields, and metrics.
//!
//! The upstream is a real axum server bound to 127.0.0.1:0. It is a local
//! fake; no external network is contacted.

#![allow(dead_code)]

mod common;

use std::sync::{Arc, Mutex};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, Request, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use http_body_util::BodyExt;
use serde_json::Value;
use tachyon_serve::{
    AppState, Backend, CancelToken, GenerateRequest, Metrics, MockBackend, ReasoningEffort, Script,
    ServerConfig, Thinking, UpstreamConfig,
};
use tower::ServiceExt;

#[derive(Debug)]
struct Recorded {
    path: String,
    headers: HeaderMap,
    body: String,
}

struct Upstream {
    base_url: String,
    recorded: Arc<Mutex<Vec<Recorded>>>,
}

async fn spawn_upstream() -> Upstream {
    let recorded = Arc::new(Mutex::new(Vec::new()));
    let app = Router::new()
        .fallback(record)
        .with_state(Arc::clone(&recorded));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fake upstream");
    let addr = listener.local_addr().expect("upstream address");
    tokio::spawn(async move {
        axum::serve(listener, app)
            .await
            .expect("fake upstream serves");
    });
    Upstream {
        base_url: format!("http://{addr}"),
        recorded,
    }
}

async fn record(
    State(log): State<Arc<Mutex<Vec<Recorded>>>>,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Response {
    let body = String::from_utf8(body.to_vec()).expect("utf-8 request body");
    let stream = serde_json::from_str::<Value>(&body)
        .ok()
        .and_then(|v| v.get("stream").and_then(Value::as_bool))
        .unwrap_or(false);
    log.lock().expect("record log").push(Recorded {
        path: uri.to_string(),
        headers,
        body,
    });

    if stream {
        Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .body(Body::from(
                "data: {\"upstream\":true}\n\ndata: [DONE]\n\n".to_string(),
            ))
            .expect("stream response")
    } else {
        (
            StatusCode::OK,
            axum::Json(serde_json::json!({
                "id": "up-1",
                "object": "chat.completion",
                "model": "up-model",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "from upstream"},
                    "finish_reason": "stop"
                }],
                "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}
            })),
        )
            .into_response()
    }
}

fn app_with_upstream(
    upstream: &Upstream,
    local_models: &[&str],
    upstream_models: &[&str],
) -> Router {
    let config = UpstreamConfig::new("fake-upstream", &upstream.base_url)
        .with_api_key("upstream-key")
        .with_models(upstream_models.iter().map(|m| m.to_string()));
    AppState::new(MockBackend::new().with_models(local_models.iter().map(|m| m.to_string())))
        .with_config(ServerConfig {
            created_at: Some(common::FIXED_NOW),
            upstreams: vec![config],
            ..ServerConfig::default()
        })
        .router()
}

async fn post_with(app: &Router, path: &str, body: &str, headers: &[(&str, &str)]) -> common::Sent {
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header("host", "127.0.0.1:9000")
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(builder.body(Body::from(body.to_string())).expect("request"))
        .await
        .expect("router serves");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    common::Sent {
        status,
        headers,
        body: String::from_utf8(bytes.to_vec()).expect("utf-8 response"),
    }
}

fn recorded(upstream: &Upstream) -> Vec<Recorded> {
    let log = upstream.recorded.lock().expect("record log");
    log.iter()
        .map(|r| Recorded {
            path: r.path.clone(),
            headers: r.headers.clone(),
            body: r.body.clone(),
        })
        .collect()
}

#[tokio::test]
async fn models_merge_local_and_upstream_ids() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(
        &upstream,
        &["local-model", "shared-model"],
        &["up-model", "shared-model"],
    );

    let sent = common::get(&app, "/v1/models").await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        sent.body,
        include_str!("fixtures/models.json"),
        "local ids first, upstream duplicates dropped"
    );
}

#[tokio::test]
async fn unknown_model_forwards_tools_and_structured_output_verbatim() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(&upstream, &["local-model"], &["up-model"]);
    let body = r#"{"model":"up-model","messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object"}}}],"tool_choice":"auto","response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}},"reasoning_effort":"high","stream":false}"#;

    let sent = post_with(
        &app,
        "/v1/chat/completions",
        body,
        &[
            ("authorization", "Bearer local-secret"),
            ("anthropic-version", "2023-06-01"),
            ("x-custom", "kept"),
        ],
    )
    .await;

    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.content_type(), "application/json");
    assert_eq!(sent.json()["id"], "up-1");

    let hits = recorded(&upstream);
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].path, "/v1/chat/completions");
    assert_eq!(hits[0].body, body, "request body is not rewritten");
    assert_eq!(
        hits[0].headers.get("authorization").unwrap(),
        "Bearer upstream-key",
        "inbound credentials are replaced"
    );
    assert_eq!(hits[0].headers.get("x-api-key").unwrap(), "upstream-key");
    assert_eq!(
        hits[0].headers.get("anthropic-version").unwrap(),
        "2023-06-01",
        "protocol headers survive"
    );
    assert_eq!(hits[0].headers.get("x-custom").unwrap(), "kept");
}

#[tokio::test]
async fn streaming_upstream_response_is_passed_through_unbuffered() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(&upstream, &["local-model"], &["up-model"]);
    let body = r#"{"model":"up-model","messages":[{"role":"user","content":"Hi"}],"stream":true}"#;

    let sent = post_with(&app, "/v1/chat/completions", body, &[]).await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.content_type(), "text/event-stream; charset=utf-8");
    assert_eq!(sent.body, "data: {\"upstream\":true}\n\ndata: [DONE]\n\n");
    assert_eq!(recorded(&upstream)[0].body, body);
}

#[tokio::test]
async fn every_protocol_surface_routes_upstream_including_query() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(&upstream, &["local-model"], &["up-model"]);

    for (path, body) in [
        (
            "/v1/chat/completions",
            r#"{"model":"up-model","messages":[{"role":"user","content":"Hi"}]}"#,
        ),
        (
            "/v1/responses",
            r#"{"model":"up-model","input":"Hi","text":{"format":{"type":"text"}}}"#,
        ),
        (
            "/v1/messages?beta=true",
            r#"{"model":"up-model","max_tokens":8,"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"adaptive"}}"#,
        ),
    ] {
        let sent = post_with(&app, path, body, &[("anthropic-version", "2023-06-01")]).await;
        assert_eq!(sent.status, StatusCode::OK, "{path}");
        assert_eq!(sent.json()["id"], "up-1", "{path}");
    }

    let hits = recorded(&upstream);
    assert_eq!(hits.len(), 3);
    assert_eq!(hits[0].path, "/v1/chat/completions");
    assert_eq!(hits[1].path, "/v1/responses");
    assert_eq!(hits[2].path, "/v1/messages?beta=true");
}

#[tokio::test]
async fn unadvertised_ids_fall_back_to_the_first_upstream() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(&upstream, &["local-model"], &[]);
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        r#"{"model":"mystery-model","messages":[{"role":"user","content":"Hi"}]}"#,
        &[],
    )
    .await;

    assert_eq!(sent.status, StatusCode::OK);
    let hits = recorded(&upstream);
    assert_eq!(hits.len(), 1);
    assert!(hits[0].body.contains("\"mystery-model\""));
}

#[tokio::test]
async fn local_models_never_reach_the_upstream() {
    let upstream = spawn_upstream().await;
    let app = app_with_upstream(&upstream, &["local-model"], &["up-model"]);
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        r#"{"model":"local-model","messages":[{"role":"user","content":"Hello world"}]}"#,
        &[],
    )
    .await;

    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        sent.json()["choices"][0]["message"]["content"],
        "Hello world"
    );
    assert!(recorded(&upstream).is_empty());
}

#[tokio::test]
async fn metrics_render_backend_trait_values() {
    let backend = MockBackend::new().with_metrics(Metrics {
        ttft_ms: 7.5,
        itl_ms: 3.0,
        queue_depth: 4,
        kv_occupancy: 0.25,
        prefix_hit_rate: 0.75,
        swap_bytes: 1024,
        gpu_timeouts: 5,
        gpu_timeout_retries: 2,
    });
    let app = AppState::new(backend).router();
    let sent = common::get(&app, "/metrics").await;

    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        sent.content_type(),
        "text/plain; version=0.0.4; charset=utf-8"
    );
    assert_eq!(sent.body, include_str!("fixtures/metrics.txt"));
}

/// The queue depth is the number of producers still writing, not a fixed
/// number: a request leaves the gauge on drop, failure and normal completion.
#[tokio::test]
async fn mock_queue_depth_tracks_live_producers() {
    let mut script = Script::new(["one", "two"]);
    script.error_after = Some(2);
    let backend = MockBackend::new().with_capacity(1).with_script(script);
    let app = common::app_with(backend.clone());
    let depth = || async {
        let response = common::get(&app, "/metrics").await;
        gauge_value(&response.body, "tachyon_queue_depth").unwrap()
    };

    assert_eq!(depth().await, 0.0, "an idle backend has no queue");
    let dropped = backend.stream(Default::default()).unwrap();
    let mut failed = backend.stream(Default::default()).unwrap();
    assert_eq!(depth().await, 2.0);

    // Neither producer can finish until its receiver drains the bounded channel.
    drop(dropped);
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while backend.metrics().queue_depth != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropped request left the queue");
    assert_eq!(depth().await, 1.0);

    assert!(failed.next().await.unwrap().is_ok());
    assert!(failed.next().await.unwrap().is_ok());
    assert!(failed.next().await.unwrap().is_err());
    assert!(failed.next().await.is_none());
    assert_eq!(depth().await, 0.0);

    let cancel = CancelToken::new();
    cancel.cancel();
    let mut cancelled = backend
        .stream(GenerateRequest {
            cancel,
            ..Default::default()
        })
        .unwrap();
    assert!(cancelled.next().await.is_none());
    assert_eq!(depth().await, 0.0);
}

/// A mock request is over before any poll of `/metrics` can see it queued, so
/// the finished-request counter is what shows a client's request happened.
#[tokio::test]
async fn mock_requests_show_in_the_finished_counter_not_the_queue() {
    let app = common::default_app();
    let body =
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#;
    let before = common::get(&app, "/metrics").await;
    assert!(!before.body.contains("tachyon_client_requests_total"));

    let sent = common::post_with(
        &app,
        "/v1/chat/completions",
        body,
        &[("x-tachyon-client", "phone")],
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);

    let after = common::get(&app, "/metrics").await;
    assert_eq!(gauge_value(&after.body, "tachyon_queue_depth"), Some(0.0));
    assert!(
        after
            .body
            .contains("tachyon_client_requests_total{client=\"phone\"} 1\n"),
        "{}",
        after.body
    );
}

fn gauge_value(body: &str, name: &str) -> Option<f64> {
    body.lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' '))
        .map(|v| v.parse().unwrap())
}

/// A backend without its own latency numbers: `/metrics` reports the means
/// the server measured, and has none before the first generation ends.
#[tokio::test]
async fn measured_latency_is_absent_until_a_generation_finishes() {
    let delay = std::time::Duration::from_millis(40);
    let backend = MockBackend::new()
        .with_metrics(Metrics::default())
        .with_delay(delay)
        .with_script(tachyon_serve::Script::new(["Paris"]));
    let app = common::app_with(backend);

    let before = common::get(&app, "/metrics").await.body;
    assert_eq!(gauge_value(&before, "tachyon_ttft_ms"), None, "{before}");
    assert_eq!(gauge_value(&before, "tachyon_itl_ms"), None, "{before}");

    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Capital of France?"}],"max_tokens":4}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.json()["usage"]["completion_tokens"], 1);

    let after = common::get(&app, "/metrics").await.body;
    let ttft = gauge_value(&after, "tachyon_ttft_ms").expect("ttft after a generation");
    assert!(ttft >= delay.as_secs_f64() * 1e3, "ttft {ttft} ms");
    // One output token has no gap between tokens.
    assert_eq!(gauge_value(&after, "tachyon_itl_ms"), None, "{after}");
    assert!(
        after.contains("tachyon_client_ttft_ms{client=\"default\"}"),
        "{after}"
    );
}

#[tokio::test]
async fn measured_inter_token_latency_appears_with_two_tokens() {
    let delay = std::time::Duration::from_millis(20);
    let backend = MockBackend::new()
        .with_metrics(Metrics::default())
        .with_delay(delay)
        .with_script(tachyon_serve::Script::new(["Pa", "ris"]));
    let app = common::app_with(backend);
    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Capital of France?"}],"stream":true}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    let after = common::get(&app, "/metrics").await.body;
    let itl = gauge_value(&after, "tachyon_itl_ms").expect("itl after two tokens");
    assert!(itl >= delay.as_secs_f64() * 1e3 * 0.5, "itl {itl} ms");
}

#[tokio::test]
async fn wire_reasoning_fields_map_to_canonical_thinking() {
    let backend = MockBackend::new();
    let app = AppState::new(backend.clone()).router();

    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"high","response_format":{"type":"json_object"}}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    let request = backend.last_request().expect("chat request");
    assert_eq!(
        request.thinking,
        Some(Thinking::with_effort(ReasoningEffort::High))
    );
    assert_eq!(
        request.response_format,
        Some(serde_json::json!({"type": "json_object"}))
    );

    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"enable_thinking":true,"thinking_budget":2048}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        backend.last_request().unwrap().thinking,
        Some(Thinking::with_budget(2048))
    );

    let sent = common::post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":"Hi","reasoning":{"effort":"low"},"text":{"format":{"type":"text"}}}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    let request = backend.last_request().expect("responses request");
    assert_eq!(
        request.thinking,
        Some(Thinking::with_effort(ReasoningEffort::Low))
    );
    assert_eq!(
        request.response_format,
        Some(serde_json::json!({"type": "text"}))
    );

    let sent = common::post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":2048,"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"enabled","budget_tokens":1024}}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        backend.last_request().unwrap().thinking,
        Some(Thinking::with_budget(1024))
    );

    let sent = common::post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":2048,"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"adaptive"}}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        backend.last_request().unwrap().thinking,
        Some(Thinking::adaptive())
    );
}

#[tokio::test]
async fn invalid_thinking_fields_fail_before_the_backend() {
    let app = common::default_app();

    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"turbo"}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["code"], "invalid_reasoning_effort");

    let sent = common::post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":4096,"messages":[{"role":"user","content":"Hi"}],"thinking":{"type":"enabled","budget_tokens":100}}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["type"], "invalid_request_error");
}
