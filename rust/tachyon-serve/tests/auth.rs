//! API token: which requests need it, which headers carry it, and the error
//! each protocol answers with when it is missing.

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use serde_json::Value;
use tachyon_serve::{AppState, MockBackend, ServerConfig};
use tower::ServiceExt;

const TOKEN: &str = "s3cret-token";

fn app(token: Option<&str>) -> Router {
    AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            api_token: token.map(String::from),
            ..ServerConfig::default()
        })
        .router()
}

struct Reply {
    status: StatusCode,
    challenge: Option<String>,
    body: String,
}

impl Reply {
    fn json(&self) -> Value {
        serde_json::from_str(&self.body).expect("JSON body")
    }
}

async fn send(app: &Router, method: &str, path: &str, auth: &[(&str, &str)], body: &str) -> Reply {
    let mut req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "127.0.0.1:9000")
        .header(header::CONTENT_TYPE, "application/json");
    for (name, value) in auth {
        req = req.header(*name, *value);
    }
    let resp = app
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = resp.status();
    let challenge = resp
        .headers()
        .get(header::WWW_AUTHENTICATE)
        .and_then(|v| v.to_str().ok())
        .map(String::from);
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        challenge,
        body: String::from_utf8_lossy(&bytes).to_string(),
    }
}

#[tokio::test]
async fn without_a_token_configured_the_api_is_open() {
    let app = app(None);
    assert_eq!(
        send(&app, "GET", "/v1/models", &[], "").await.status,
        StatusCode::OK
    );
}

#[tokio::test]
async fn bearer_and_x_api_key_carry_the_token() {
    let app = app(Some(TOKEN));
    let bearer = format!("Bearer {TOKEN}");
    let lower = format!("bearer {TOKEN}");
    for auth in [
        [("authorization", bearer.as_str())],
        [("authorization", lower.as_str())],
        [("x-api-key", TOKEN)],
    ] {
        let reply = send(&app, "GET", "/v1/models", &auth, "").await;
        assert_eq!(reply.status, StatusCode::OK, "{auth:?}");
    }
    let both = [
        ("authorization", "Bearer sk-placeholder"),
        ("x-api-key", TOKEN),
    ];
    assert_eq!(
        send(&app, "GET", "/v1/models", &both, "").await.status,
        StatusCode::OK
    );
}

#[tokio::test]
async fn a_missing_or_wrong_token_is_refused() {
    let app = app(Some(TOKEN));
    let wrong = [("authorization", "Bearer s3cret-tokem")];
    let prefix = [("authorization", "Bearer s3cret")];
    let basic = [("authorization", "Basic czNjcmV0LXRva2Vu")];
    for auth in [&[][..], &wrong, &prefix, &basic] {
        let reply = send(&app, "GET", "/v1/models", auth, "").await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{auth:?}");
        assert_eq!(reply.challenge.as_deref(), Some("Bearer"));
        assert_eq!(reply.json()["error"]["code"], "invalid_api_key");
    }
}

#[tokio::test]
async fn every_api_route_needs_it_but_health_and_ready() {
    let app = app(Some(TOKEN));
    let chat = r#"{"model":"mock","messages":[{"role":"user","content":"hi"}]}"#;
    for (method, path, body) in [
        ("POST", "/v1/chat/completions", chat),
        (
            "POST",
            "/v1/completions",
            r#"{"model":"mock","prompt":"hi"}"#,
        ),
        ("POST", "/v1/responses", r#"{"model":"mock","input":"hi"}"#),
        ("POST", "/v1/embeddings", r#"{"model":"mock","input":"hi"}"#),
        ("GET", "/v1/models/mock", ""),
        ("GET", "/metrics", ""),
        ("GET", "/nice", ""),
        ("GET", "/api/tags", ""),
        ("GET", "/api/version", ""),
        ("GET", "/no/such/path", ""),
    ] {
        let reply = send(&app, method, path, &[], body).await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{method} {path}");
    }
    for path in ["/health", "/ready"] {
        let reply = send(&app, "GET", path, &[], "").await;
        assert_ne!(reply.status, StatusCode::UNAUTHORIZED, "{path}");
    }
}

#[tokio::test]
async fn each_protocol_answers_in_its_own_envelope() {
    let app = app(Some(TOKEN));
    let anthropic = send(
        &app,
        "POST",
        "/v1/messages",
        &[],
        r#"{"model":"mock","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .await
    .json();
    assert_eq!(anthropic["type"], "error");
    assert_eq!(anthropic["error"]["type"], "authentication_error");

    let ollama = send(
        &app,
        "POST",
        "/api/chat",
        &[],
        r#"{"model":"mock","messages":[]}"#,
    )
    .await
    .json();
    assert!(ollama["error"].is_string(), "{ollama}");
}

#[tokio::test]
async fn an_empty_token_admits_nobody() {
    let app = app(Some(""));
    for auth in [
        &[][..],
        &[("authorization", "Bearer ")],
        &[("x-api-key", "")],
    ] {
        let reply = send(&app, "GET", "/v1/models", auth, "").await;
        assert_eq!(reply.status, StatusCode::UNAUTHORIZED, "{auth:?}");
    }
}
