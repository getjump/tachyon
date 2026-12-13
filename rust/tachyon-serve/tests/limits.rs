//! Browser guard, request ceilings and up-front schema checks.

mod common;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use tachyon_serve::{AccessConfig, AppState, MockBackend, ServerConfig};
use tower::ServiceExt;

use common::{default_app, post_with};

const CHAT: &str = r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#;
/// A `Host` a loopback-bound server always accepts.
const LOCAL: &[(&str, &str)] = &[("host", "127.0.0.1:9000")];

/// Send any method, keeping `post_with`'s `Sent` shape for headers/body.
async fn send(
    app: &Router,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &str,
) -> common::Sent {
    let mut request = Request::builder().method(method).uri(path);
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = app
        .clone()
        .oneshot(
            request
                .body(Body::from(body.to_string()))
                .expect("valid request"),
        )
        .await
        .expect("router serves");
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = response
        .into_body()
        .collect()
        .await
        .expect("body collects")
        .to_bytes();
    common::Sent {
        status,
        headers,
        body: String::from_utf8(bytes.to_vec()).expect("utf-8 body"),
    }
}

#[tokio::test]
async fn a_cross_site_page_is_refused() {
    let app = default_app();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[
            ("host", "127.0.0.1:9000"),
            ("origin", "https://evil.example"),
            ("content-type", "text/plain"),
        ],
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "origin_not_allowed");
}

#[tokio::test]
async fn a_rebound_dns_name_is_refused() {
    let app = default_app();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[("host", "rebind.attacker.net:9000")],
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "host_not_allowed");
}

#[tokio::test]
async fn clients_without_origin_and_local_pages_are_served() {
    let app = default_app();
    let plain = post_with(&app, "/v1/chat/completions", CHAT, LOCAL).await;
    assert_eq!(plain.status, StatusCode::OK, "{}", plain.body);
    assert!(
        plain
            .headers
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
    let local = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[
            ("host", "127.0.0.1:9000"),
            ("origin", "http://localhost:3000"),
        ],
    )
    .await;
    assert_eq!(local.status, StatusCode::OK, "{}", local.body);
    assert_eq!(
        local
            .headers
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .and_then(|v| v.to_str().ok()),
        Some("http://localhost:3000")
    );
    let vary = local
        .headers
        .get(header::VARY)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    assert!(
        vary.split(',')
            .any(|p| p.trim().eq_ignore_ascii_case("origin")),
        "{vary:?}"
    );
}

#[tokio::test]
async fn a_request_with_the_api_token_is_served_under_any_name() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            api_token: Some("s3cret".into()),
            ..ServerConfig::default()
        })
        .router();
    let named = |auth: &'static str| {
        let app = app.clone();
        async move {
            let mut headers = vec![("host", "studio.local:9000")];
            if !auth.is_empty() {
                headers.push(("authorization", auth));
            }
            post_with(&app, "/v1/chat/completions", CHAT, &headers).await
        }
    };
    assert_eq!(named("Bearer s3cret").await.status, StatusCode::OK);
    let wrong = named("Bearer guess").await;
    assert_eq!(wrong.status, StatusCode::FORBIDDEN);
    assert_eq!(wrong.json()["error"]["code"], "host_not_allowed");
    assert_eq!(named("").await.status, StatusCode::FORBIDDEN);
}

#[tokio::test]
async fn listed_hosts_and_origins_are_served() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            access: AccessConfig {
                allowed_hosts: vec!["studio.example.net".into()],
                allowed_origins: vec!["https://chat.example".into()],
            },
            ..ServerConfig::default()
        })
        .router();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[
            ("host", "studio.example.net:9000"),
            ("origin", "https://chat.example"),
        ],
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
}

#[tokio::test]
async fn max_tokens_above_the_ceiling_is_a_400() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            max_tokens_limit: 1000,
            ..ServerConfig::default()
        })
        .router();
    let chat = r#"{"model":"tachyon-mock","max_tokens":4294967295,"messages":[{"role":"user","content":"Hi"}]}"#;
    let sent = post_with(&app, "/v1/chat/completions", chat, LOCAL).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["code"], "invalid_max_tokens");
    let messages =
        r#"{"model":"tachyon-mock","max_tokens":1001,"messages":[{"role":"user","content":"Hi"}]}"#;
    assert_eq!(
        post_with(&app, "/v1/messages", messages, LOCAL)
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
    let responses = r#"{"model":"tachyon-mock","max_output_tokens":5000,"input":"Hi"}"#;
    assert_eq!(
        post_with(&app, "/v1/responses", responses, LOCAL)
            .await
            .status,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn a_bad_responses_schema_is_a_400_before_queueing() {
    let app = default_app();
    let body = r#"{"model":"tachyon-mock","input":"Hi","text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object","allOf":[{"type":"object"},{"type":"object"}]}}}}"#;
    let sent = post_with(&app, "/v1/responses", body, LOCAL).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{}", sent.body);
    assert_eq!(sent.json()["error"]["code"], "invalid_response_format");
}

#[tokio::test]
async fn options_preflight_is_answered_for_a_listed_origin() {
    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            access: AccessConfig {
                allowed_origins: vec!["https://chat.example".into()],
                ..AccessConfig::default()
            },
            ..ServerConfig::default()
        })
        .router();
    let sent = send(
        &app,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("host", "127.0.0.1:9000"),
            ("origin", "https://chat.example"),
            ("access-control-request-method", "POST"),
            (
                "access-control-request-headers",
                "authorization, content-type",
            ),
        ],
        "",
    )
    .await;
    assert_eq!(sent.status, StatusCode::NO_CONTENT, "{}", sent.body);
    let cors = |name: header::HeaderName| {
        sent.headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    assert_eq!(
        cors(header::ACCESS_CONTROL_ALLOW_ORIGIN),
        "https://chat.example"
    );
    assert!(
        cors(header::VARY)
            .split(',')
            .any(|p| p.trim().eq_ignore_ascii_case("origin"))
    );
    let allow_headers = cors(header::ACCESS_CONTROL_ALLOW_HEADERS);
    for name in [
        "authorization",
        "x-api-key",
        "content-type",
        "x-tachyon-client",
        "x-tachyon-session",
        "x-tachyon-prefix",
        "mcp-session-id",
    ] {
        assert!(
            allow_headers
                .split(',')
                .any(|p| p.trim().eq_ignore_ascii_case(name)),
            "{name} missing from {allow_headers:?}"
        );
    }
    let methods = cors(header::ACCESS_CONTROL_ALLOW_METHODS);
    for method in ["GET", "POST", "DELETE", "OPTIONS"] {
        assert!(
            methods.split(',').any(|p| p.trim() == method),
            "{method} missing from {methods:?}"
        );
    }
    assert_eq!(cors(header::ACCESS_CONTROL_MAX_AGE), "600");
}

#[tokio::test]
async fn options_preflight_from_an_unlisted_origin_is_refused() {
    let app = default_app();
    let sent = send(
        &app,
        "OPTIONS",
        "/v1/chat/completions",
        &[
            ("host", "127.0.0.1:9000"),
            ("origin", "https://evil.example"),
            ("access-control-request-method", "POST"),
        ],
        "",
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "origin_not_allowed");
    assert!(
        sent.headers
            .get(header::ACCESS_CONTROL_ALLOW_ORIGIN)
            .is_none()
    );
}

#[tokio::test]
async fn a_file_origin_is_refused() {
    let app = default_app();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[
            ("host", "127.0.0.1:9000"),
            ("origin", "file:///tmp/page.html"),
        ],
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "origin_not_allowed");
}

#[tokio::test]
async fn a_host_with_userinfo_is_refused() {
    let app = default_app();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[("host", "127.0.0.1@evil.example:9000")],
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "host_not_allowed");
}

#[tokio::test]
async fn a_missing_host_is_refused_unless_the_token_proves_the_client() {
    let app = default_app();
    let sent = send(
        &app,
        "POST",
        "/v1/chat/completions",
        &[("content-type", "application/json")],
        CHAT,
    )
    .await;
    assert_eq!(sent.status, StatusCode::FORBIDDEN);
    assert_eq!(sent.json()["error"]["code"], "host_not_allowed");

    let app = AppState::new(MockBackend::new())
        .with_config(ServerConfig {
            api_token: Some("s3cret".into()),
            ..ServerConfig::default()
        })
        .router();
    let proven = send(
        &app,
        "POST",
        "/v1/chat/completions",
        &[
            ("content-type", "application/json"),
            ("authorization", "Bearer s3cret"),
        ],
        CHAT,
    )
    .await;
    assert_eq!(proven.status, StatusCode::OK, "{}", proven.body);
}
