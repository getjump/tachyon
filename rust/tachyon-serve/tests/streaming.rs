//! Streaming lifecycle: bounded backpressure, cancellation on disconnect,
//! SSE headers, and mid-stream failure.

#![allow(dead_code)]

mod common;

use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use futures_util::StreamExt;
use http_body_util::BodyExt;
use tachyon_serve::backend::CancelOnDrop;
use tachyon_serve::{Backend, CancelToken, GenerateRequest, Message, MockBackend, Role, Script};
use tower::ServiceExt;

fn request() -> GenerateRequest {
    GenerateRequest {
        model: "tachyon-mock".to_string(),
        messages: vec![Message::new(Role::User, "Hello world")],
        max_tokens: 8,
        cancel: CancelToken::new(),
        ..GenerateRequest::default()
    }
}

fn stream_request() -> Request<Body> {
    Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("host", "127.0.0.1:9000")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"stream":true}"#,
        ))
        .unwrap()
}

#[tokio::test]
async fn sse_response_headers_are_set() {
    let app = common::default_app();
    let response = app.oneshot(stream_request()).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream; charset=utf-8"
    );
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
    assert_eq!(response.headers()["x-accel-buffering"], "no");
}

#[tokio::test]
async fn dropping_the_body_cancels_the_engine() {
    let backend = MockBackend::new()
        .with_capacity(1)
        .with_delay(Duration::from_millis(30))
        .with_script(Script::new(["a", "b", "c", "d", "e"]));
    let stats = backend.stats();
    let app = common::app_with(backend);

    let response = app.oneshot(stream_request()).await.unwrap();
    let mut body = response.into_body();
    let frame = body
        .frame()
        .await
        .expect("first frame")
        .expect("frame data");
    assert!(frame.into_data().unwrap().starts_with(b"data: "));

    drop(body);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while stats.cancelled() == 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(stats.cancelled(), 1, "producer observed the closed channel");
    assert_eq!(stats.completed(), 0, "cancelled stream never completes");
}

#[tokio::test]
async fn cancel_on_drop_sets_the_token() {
    let backend = MockBackend::new().with_capacity(1);
    let req = request();
    let token = req.cancel.clone();
    let stream = backend.stream(req).unwrap();
    let wrapped = CancelOnDrop::new(stream, token.clone());
    assert!(!token.is_cancelled());
    drop(wrapped);
    assert!(token.is_cancelled());
}

#[tokio::test]
async fn http_body_backpressure_bounds_production() {
    let backend = MockBackend::new()
        .with_capacity(2)
        .with_script(Script::new(["a", "b", "c", "d", "e"]));
    let stats = backend.stats();
    let app = common::app_with(backend);

    let response = app.oneshot(stream_request()).await.unwrap();
    let body = response.into_body();

    // No frame has been read, so the backend may only fill the bounded channel.
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(stats.produced(), 2);

    drop(body);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while stats.cancelled() == 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(stats.cancelled(), 1);
}

#[tokio::test]
async fn bounded_channel_applies_backpressure() {
    let backend = MockBackend::new()
        .with_capacity(2)
        .with_script(Script::new(["a", "b", "c", "d", "e"]));
    let stats = backend.stats();
    let mut stream = backend.stream(request()).unwrap();

    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        tachyon_serve::Delta::Text("a".to_string())
    );

    // Capacity 2 plus the chunk the consumer just took: the producer must now
    // be blocked on `d`, not buffering the rest of the script.
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(
        stats.produced(),
        3,
        "producer blocks on the bounded channel"
    );

    drop(stream);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while stats.cancelled() == 0 && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(stats.cancelled(), 1);
}
