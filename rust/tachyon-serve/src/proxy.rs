//! Upstream forwarding for model ids the local engine does not serve.
//!
//! The request body is forwarded byte-for-byte: tool definitions, structured
//! output schemas, thinking fields and unknown vendor extensions reach the
//! upstream unchanged. Only routing headers are rewritten (`host`, inbound
//! credentials) and hop-by-hop framing is recomputed locally.

use axum::body::{Body, Bytes};
use axum::http::header::{AUTHORIZATION, CONTENT_TYPE, HOST};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Uri};
use axum::response::Response;
use http_body_util::Full;
use hyper::Request as HyperRequest;
use hyper_util::rt::TokioIo;
use tokio::net::TcpStream;

use crate::error::ApiError;
use crate::server::UpstreamConfig;

const UPSTREAM_KEY: HeaderName = HeaderName::from_static("x-api-key");

/// Forward one request to `upstream` and stream its response back unmodified.
///
/// Proxy transport is plain HTTP: the configured origin is expected to be a
/// local or test upstream. TLS termination is deliberately out of scope here.
pub async fn forward(
    upstream: &UpstreamConfig,
    uri: &Uri,
    headers: &HeaderMap,
    body: Bytes,
) -> Result<Response, ApiError> {
    let base: Uri = upstream
        .base_url
        .parse()
        .map_err(|e| ApiError::bad_gateway(format!("invalid upstream base_url: {e}")))?;
    if base.scheme_str() != Some("http") {
        return Err(ApiError::bad_gateway(
            "upstream base_url must use http; TLS termination is not built in",
        ));
    }
    let authority = base
        .authority()
        .ok_or_else(|| ApiError::bad_gateway("upstream base_url lacks a host"))?
        .clone();
    let host = authority.host().to_string();
    let port = authority.port_u16().unwrap_or(80);
    let path_and_query = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");

    let mut request = HyperRequest::builder()
        .method(Method::POST)
        .uri(path_and_query);
    {
        let out = request
            .headers_mut()
            .ok_or_else(|| ApiError::bad_gateway("upstream request builder rejected headers"))?;
        for (name, value) in headers {
            if matches!(
                name.as_str(),
                "host"
                    | "content-length"
                    | "connection"
                    | "transfer-encoding"
                    | "authorization"
                    | "x-api-key"
            ) {
                continue;
            }
            out.append(name.clone(), value.clone());
        }
        if !out.contains_key(CONTENT_TYPE) {
            out.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        }
        out.insert(
            HOST,
            HeaderValue::from_str(&authority.to_string())
                .map_err(|_| ApiError::bad_gateway("upstream authority is not a valid header"))?,
        );
        if let Some(key) = &upstream.api_key {
            let bearer = HeaderValue::from_str(&format!("Bearer {key}"))
                .map_err(|_| ApiError::bad_gateway("upstream api_key is not a valid header"))?;
            let raw = HeaderValue::from_str(key)
                .map_err(|_| ApiError::bad_gateway("upstream api_key is not a valid header"))?;
            out.insert(AUTHORIZATION, bearer);
            out.insert(UPSTREAM_KEY, raw);
        }
    }

    let request = request
        .body(Full::new(body))
        .map_err(|e| ApiError::bad_gateway(format!("invalid upstream request: {e}")))?;

    let stream = TcpStream::connect((host.as_str(), port))
        .await
        .map_err(|e| ApiError::bad_gateway(format!("upstream connect failed: {e}")))?;
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
        .await
        .map_err(|e| ApiError::bad_gateway(format!("upstream handshake failed: {e}")))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let response = sender
        .send_request(request)
        .await
        .map_err(|e| ApiError::bad_gateway(format!("upstream request failed: {e}")))?;
    let (parts, incoming) = response.into_parts();

    let mut builder = Response::builder().status(parts.status);
    for (name, value) in parts.headers.iter() {
        if matches!(
            name.as_str(),
            "connection" | "content-length" | "transfer-encoding"
        ) {
            continue;
        }
        builder = builder.header(name.clone(), value.clone());
    }
    builder
        .body(Body::new(incoming))
        .map_err(|e| ApiError::bad_gateway(format!("invalid upstream response: {e}")))
}
