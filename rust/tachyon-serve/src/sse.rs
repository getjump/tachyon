//! Server-sent events: exact framing, response headers, stream collection.

use std::convert::Infallible;

use axum::body::{Body, Bytes};
use axum::http::{Response, StatusCode, header};
use futures_util::StreamExt;

use crate::backend::{BackendError, BoxStream, Delta, FinishReason, Usage};

/// Raw SSE terminator sent by OpenAI-compatible streams.
pub const DONE: &str = "data: [DONE]\n\n";

/// Build one SSE frame. A `None` event name yields a bare `data:` frame.
pub fn frame(event: Option<&str>, data: &str) -> Bytes {
    let mut out = String::with_capacity(data.len() + 32);
    if let Some(name) = event {
        out.push_str("event: ");
        out.push_str(name);
        out.push('\n');
    }
    out.push_str("data: ");
    out.push_str(data);
    out.push_str("\n\n");
    Bytes::from(out)
}

pub fn data_frame(data: &str) -> Bytes {
    frame(None, data)
}

pub fn done_frame() -> Bytes {
    Bytes::from_static(DONE.as_bytes())
}

/// Wrap a byte stream in a streaming `text/event-stream` response.
pub fn response<S>(stream: S) -> Response<Body>
where
    S: futures_util::Stream<Item = Result<Bytes, Infallible>> + Send + 'static,
{
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header(header::CONNECTION, "keep-alive")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(stream))
        .expect("static SSE response is valid")
}

/// Result of draining a non-streaming generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Collected {
    pub text: String,
    pub finish_reason: FinishReason,
    pub usage: Usage,
}

/// Drain a backend stream for a non-streaming response.
pub async fn collect(mut stream: BoxStream) -> Result<Collected, BackendError> {
    let mut text = String::new();
    while let Some(item) = stream.next().await {
        match item? {
            Delta::Text(chunk) => text.push_str(&chunk),
            Delta::Logprobs(_) => {}
            Delta::Done {
                finish_reason,
                usage,
            } => {
                return Ok(Collected {
                    text,
                    finish_reason,
                    usage,
                });
            }
        }
    }
    Err(BackendError::Internal(
        "engine stream ended without a terminal event".to_string(),
    ))
}

/// Serialize a JSON value for an SSE payload.
pub fn json_frame<T: serde::Serialize>(value: &T) -> Bytes {
    let data = serde_json::to_string(value).expect("SSE payload is serializable");
    data_frame(&data)
}

/// Serialize a JSON value behind a named SSE event.
pub fn event_json_frame<T: serde::Serialize>(event: &str, value: &T) -> Bytes {
    let data = serde_json::to_string(value).expect("SSE payload is serializable");
    frame(Some(event), &data)
}
