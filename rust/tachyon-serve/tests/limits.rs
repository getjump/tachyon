//! Browser guard, request ceilings and up-front schema checks.

mod common;

use axum::http::StatusCode;
use common::{default_app, post, post_with};
use tachyon_serve::{AccessConfig, AppState, MockBackend, ServerConfig};

const CHAT: &str = r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#;

#[tokio::test]
async fn a_cross_site_page_is_refused() {
    let app = default_app();
    let sent = post_with(
        &app,
        "/v1/chat/completions",
        CHAT,
        &[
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
    assert_eq!(
        post(&app, "/v1/chat/completions", CHAT).await.status,
        StatusCode::OK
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
    let sent = post(&app, "/v1/chat/completions", chat).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["code"], "invalid_max_tokens");
    let messages =
        r#"{"model":"tachyon-mock","max_tokens":1001,"messages":[{"role":"user","content":"Hi"}]}"#;
    assert_eq!(
        post(&app, "/v1/messages", messages).await.status,
        StatusCode::BAD_REQUEST
    );
    let responses = r#"{"model":"tachyon-mock","max_output_tokens":5000,"input":"Hi"}"#;
    assert_eq!(
        post(&app, "/v1/responses", responses).await.status,
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn a_bad_responses_schema_is_a_400_before_queueing() {
    let app = default_app();
    let body = r#"{"model":"tachyon-mock","input":"Hi","text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object","allOf":[{"type":"object"},{"type":"object"}]}}}}"#;
    let sent = post(&app, "/v1/responses", body).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{}", sent.body);
    assert_eq!(sent.json()["error"]["code"], "invalid_response_format");
}
