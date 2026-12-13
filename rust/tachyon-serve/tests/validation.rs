//! Request validation and schema mapping.

#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use common::{app_with, default_app, post, sse_events};
use tachyon_serve::{AppState, MockBackend, ServerConfig};

async fn chat_error(body: &str) -> serde_json::Value {
    let app = default_app();
    let sent = post(&app, "/v1/chat/completions", body).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    sent.json()
}

#[tokio::test]
async fn missing_model_is_reported_on_the_model_param() {
    let error = chat_error(r#"{"messages":[{"role":"user","content":"Hi"}]}"#).await;
    assert_eq!(error["error"]["param"], "model");
    assert_eq!(error["error"]["code"], "missing_model");
}

#[tokio::test]
async fn tool_roles_are_accepted_as_text() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"tool","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.json()["choices"][0]["message"]["content"], "Hi");
}

#[tokio::test]
async fn text_parts_are_flattened_in_order() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":[{"type":"text","text":"Hello "},{"type":"text","text":"world"}]}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(
        sent.json()["choices"][0]["message"]["content"],
        "Hello world"
    );
}

#[tokio::test]
async fn non_text_parts_are_rejected_not_dropped() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    let error = sent.json();
    assert_eq!(error["error"]["code"], "unsupported_content_type");
    assert_eq!(error["error"]["param"], "messages[0].content[0].type");
}

#[tokio::test]
async fn sampling_parameters_are_range_checked() {
    for (field, value) in [
        ("temperature", "3"),
        ("top_p", "2"),
        ("n", "9"),
        ("max_tokens", "0"),
    ] {
        let body = format!(
            r#"{{"model":"tachyon-mock","messages":[{{"role":"user","content":"Hi"}}],"{field}":{value}}}"#
        );
        let error = chat_error(&body).await;
        assert_eq!(error["error"]["param"], field, "field {field}");
    }
}

#[tokio::test]
async fn trajectory_search_rejects_invalid_or_incompatible_requests() {
    for extra in [
        r#""trajectory_width":1"#,
        r#""trajectory_width":9"#,
        r#""trajectory_width":4,"temperature":0.8"#,
        r#""trajectory_width":2,"n":2"#,
        r#""trajectory_width":2,"response_format":{"type":"json_object"}"#,
    ] {
        let body = format!(
            r#"{{"model":"tachyon-mock","messages":[{{"role":"user","content":"Hi"}}],{extra}}}"#
        );
        let error = chat_error(&body).await;
        assert_eq!(error["error"]["param"], "trajectory_width", "{extra}");
    }
}

#[tokio::test]
async fn stop_lists_are_limited_and_non_empty() {
    let error = chat_error(
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"stop":["a","b","c","d","e"]}"#,
    )
    .await;
    assert_eq!(error["error"]["code"], "invalid_stop");

    let error = chat_error(
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"stop":[""]}"#,
    )
    .await;
    assert_eq!(error["error"]["code"], "invalid_stop");
}

#[tokio::test]
async fn single_string_stop_truncates() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"stop":"world"}"#,
    )
    .await;
    assert_eq!(sent.json()["choices"][0]["message"]["content"], "Hello ");
    assert_eq!(sent.json()["choices"][0]["finish_reason"], "stop");
}

#[tokio::test]
async fn max_completion_tokens_wins_over_max_tokens() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"max_tokens":1,"max_completion_tokens":2,"stream":true}"#,
    )
    .await;
    let events = sse_events(&sent.body);
    let mut content_chunks = 0;
    for (_, data) in &events {
        if data == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(data).unwrap();
        if let Some(choices) = chunk["choices"].as_array()
            && choices
                .first()
                .and_then(|c| c["delta"]["content"].as_str())
                .is_some_and(|c| !c.is_empty())
        {
            content_chunks += 1;
        }
    }
    assert_eq!(content_chunks, 2);
}

#[tokio::test]
async fn request_body_limit_is_enforced_with_an_envelope() {
    let state = AppState::new(MockBackend::new()).with_config(ServerConfig {
        max_body_bytes: 16,
        ..ServerConfig::default()
    });
    let app = state.router();
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::PAYLOAD_TOO_LARGE);
    assert_eq!(sent.json()["error"]["code"], "request_too_large");
}

#[tokio::test]
async fn responses_input_forms() {
    let app = default_app();
    let missing = post(&app, "/v1/responses", r#"{"model":"tachyon-mock"}"#).await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST);
    assert_eq!(missing.json()["error"]["code"], "missing_input");

    let empty = post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":""}"#,
    )
    .await;
    assert_eq!(empty.status, StatusCode::BAD_REQUEST);
    assert_eq!(empty.json()["error"]["code"], "empty_input");

    let items = post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":[{"role":"user","content":"Hello world"}]}"#,
    )
    .await;
    assert_eq!(items.status, StatusCode::OK);
    assert_eq!(
        items.json()["output"][0]["content"][0]["text"],
        "Hello world"
    );

    let chain = post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":"Hi","previous_response_id":"resp_0"}"#,
    )
    .await;
    assert_eq!(chain.status, StatusCode::BAD_REQUEST);
    assert_eq!(chain.json()["error"]["code"], "unsupported_parameter");
}

#[tokio::test]
async fn anthropic_requires_positive_max_tokens_and_accepts_system() {
    let app = default_app();
    let missing = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(missing.status, StatusCode::BAD_REQUEST);
    assert_eq!(missing.json()["error"]["type"], "invalid_request_error");

    let zero = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":0,"messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(zero.status, StatusCode::BAD_REQUEST);

    let with_system = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":8,"system":"be nice","messages":[{"role":"user","content":"Hello world"}]}"#,
    )
    .await;
    assert_eq!(with_system.status, StatusCode::OK);
    assert_eq!(with_system.json()["usage"]["input_tokens"], 4);
    assert_eq!(
        with_system.json()["content"][0]["text"],
        "Hello world",
        "system prompts are not echoed"
    );
}

#[tokio::test]
async fn anthropic_stop_sequences_and_temperature_range() {
    let app = default_app();
    let stopped = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":8,"messages":[{"role":"user","content":"Hello world"}],"stop_sequences":["world"]}"#,
    )
    .await;
    assert_eq!(stopped.json()["content"][0]["text"], "Hello ");
    assert_eq!(stopped.json()["stop_reason"], "stop_sequence");

    let hot = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":8,"temperature":1.5,"messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(hot.status, StatusCode::BAD_REQUEST);
    assert_eq!(hot.json()["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn unsupported_tooling_is_rejected_on_every_protocol() {
    for (path, body) in [
        (
            "/v1/responses",
            r#"{"model":"tachyon-mock","input":"Hi","tools":[{"type":"function"}]}"#,
        ),
        (
            "/v1/messages",
            r#"{"model":"tachyon-mock","max_tokens":8,"messages":[{"role":"user","content":"Hi"}],"tools":[{"name":"x"}]}"#,
        ),
    ] {
        let app = default_app();
        let sent = post(&app, path, body).await;
        assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{path}");
        let error = sent.json();
        let code = error["error"]["code"]
            .as_str()
            .or_else(|| error["error"]["type"].as_str())
            .unwrap();
        assert!(code.contains("tools_not_supported") || code == "invalid_request_error");
    }
}

#[tokio::test]
async fn unknown_path_returns_a_json_envelope() {
    let app = default_app();
    let sent = post(&app, "/v1/unknown", "{}").await;
    assert_eq!(sent.status, StatusCode::NOT_FOUND);
    assert_eq!(sent.content_type(), "application/json");
    assert_eq!(sent.json()["error"]["code"], "not_found");
}

#[tokio::test]
async fn engine_dead_readiness_is_reported() {
    let app = app_with(MockBackend::new().with_health(tachyon_serve::Health::EngineDead));
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(sent.json()["error"]["code"], "model_unavailable");
}
