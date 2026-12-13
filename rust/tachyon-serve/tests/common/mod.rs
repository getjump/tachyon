#![allow(dead_code)]
//! Shared integration-test harness.

use axum::Router;
use axum::body::Body;
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use http_body_util::BodyExt;
use tachyon_serve::{AppState, MockBackend, ServerConfig};
use tower::ServiceExt;

pub const FIXED_NOW: u64 = 1_700_000_000;

pub fn app_with(backend: MockBackend) -> Router {
    let state = AppState::new(backend).with_config(ServerConfig {
        created_at: Some(FIXED_NOW),
        ..ServerConfig::default()
    });
    state.router()
}

pub fn default_app() -> Router {
    app_with(MockBackend::new())
}

#[derive(Debug)]
pub struct Sent {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: String,
}

impl Sent {
    pub fn content_type(&self) -> &str {
        self.headers
            .get(header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
    }

    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).expect("response body is JSON")
    }
}

async fn send(app: &Router, mut request: Request<Body>) -> Sent {
    // The guard refuses a request without a `Host`; a loopback authority is
    // what a test client would send.
    request
        .headers_mut()
        .entry(header::HOST)
        .or_insert_with(|| HeaderValue::from_static("127.0.0.1:9000"));
    let response = app.clone().oneshot(request).await.expect("router serves");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    Sent {
        status,
        headers,
        body: String::from_utf8(bytes.to_vec()).expect("utf-8 body"),
    }
}

pub async fn post(app: &Router, path: &str, body: &str) -> Sent {
    let request = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(body.to_string()))
        .expect("valid request");
    send(app, request).await
}

/// `POST` with extra headers (browser-like `Origin` / `Host`).
#[allow(dead_code)]
pub async fn post_with(app: &Router, path: &str, body: &str, headers: &[(&str, &str)]) -> Sent {
    let mut request = Request::builder()
        .method("POST")
        .uri(path)
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    send(
        app,
        request
            .body(Body::from(body.to_string()))
            .expect("valid request"),
    )
    .await
}

pub async fn get(app: &Router, path: &str) -> Sent {
    let request = Request::builder()
        .method("GET")
        .uri(path)
        .body(Body::empty())
        .expect("valid request");
    send(app, request).await
}

/// SSE payloads, with `event:` names when the protocol uses them.
pub fn sse_events(body: &str) -> Vec<(Option<String>, String)> {
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        let block = block.trim_start_matches('\n');
        if block.is_empty() {
            continue;
        }
        let mut event = None;
        let mut data: Vec<&str> = Vec::new();
        for line in block.lines() {
            if let Some(name) = line.strip_prefix("event: ") {
                event = Some(name.to_string());
            } else if let Some(payload) = line.strip_prefix("data: ") {
                data.push(payload);
            }
        }
        out.push((event, data.join("\n")));
    }
    out
}
