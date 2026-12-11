//! Golden fixtures: exact bytes for every protocol surface.
#![allow(dead_code)]

mod common;

use axum::http::StatusCode;
use common::{app_with, default_app, get, post, sse_events};
use tachyon_serve::{FinishReason, Health, MockBackend, Script};

struct Case {
    name: &'static str,
    path: &'static str,
    request: &'static str,
    status: StatusCode,
    fixture: &'static str,
    sse: bool,
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "chat_nonstream",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}]}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_nonstream.json"),
            sse: false,
        },
        Case {
            name: "chat_stream",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"stream":true,"stream_options":{"include_usage":true}}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_stream.sse"),
            sse: true,
        },
        Case {
            name: "chat_stop",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"stop":["world"]}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_stop.json"),
            sse: false,
        },
        Case {
            name: "chat_length",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"max_tokens":1}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_length.json"),
            sse: false,
        },
        Case {
            name: "responses_nonstream",
            path: "/v1/responses",
            request: r#"{"model":"tachyon-mock","input":"Hello world","max_output_tokens":16,"temperature":1.0,"top_p":1.0}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/responses_nonstream.json"),
            sse: false,
        },
        Case {
            name: "responses_stream",
            path: "/v1/responses",
            request: r#"{"model":"tachyon-mock","input":"Hello world","max_output_tokens":16,"temperature":1.0,"top_p":1.0,"stream":true}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/responses_stream.sse"),
            sse: true,
        },
        Case {
            name: "anthropic_nonstream",
            path: "/v1/messages",
            request: r#"{"model":"tachyon-mock","max_tokens":16,"messages":[{"role":"user","content":"Hello world"}]}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/anthropic_nonstream.json"),
            sse: false,
        },
        Case {
            name: "anthropic_stream",
            path: "/v1/messages",
            request: r#"{"model":"tachyon-mock","max_tokens":16,"messages":[{"role":"user","content":"Hello world"}],"stream":true}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/anthropic_stream.sse"),
            sse: true,
        },
        Case {
            name: "error_malformed_json",
            path: "/v1/chat/completions",
            request: r#"{"model":"#,
            status: StatusCode::BAD_REQUEST,
            fixture: include_str!("fixtures/error_malformed_json.json"),
            sse: false,
        },
        Case {
            name: "error_empty_messages",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[]}"#,
            status: StatusCode::BAD_REQUEST,
            fixture: include_str!("fixtures/error_empty_messages.json"),
            sse: false,
        },
        Case {
            name: "error_unknown_model",
            path: "/v1/chat/completions",
            request: r#"{"model":"nope","messages":[{"role":"user","content":"Hi"}]}"#,
            status: StatusCode::NOT_FOUND,
            fixture: include_str!("fixtures/error_unknown_model.json"),
            sse: false,
        },
        Case {
            name: "error_empty_content",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":""}]}"#,
            status: StatusCode::BAD_REQUEST,
            fixture: include_str!("fixtures/error_empty_content.json"),
            sse: false,
        },
        Case {
            // An assistant turn cut inside its reasoning: no answer text.
            name: "chat_assistant_reasoning_without_content",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"},{"role":"assistant","content":"","reasoning_content":"Let me think about"},{"role":"user","content":"Hello world"}]}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_assistant_reasoning.json"),
            sse: false,
        },
        Case {
            name: "error_assistant_empty_content_without_reasoning",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"","reasoning_content":"  "},{"role":"user","content":"Hi"}]}"#,
            status: StatusCode::BAD_REQUEST,
            fixture: include_str!("fixtures/error_assistant_empty_content.json"),
            sse: false,
        },
        Case {
            name: "chat_tools_accepted",
            path: "/v1/chat/completions",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]}"#,
            status: StatusCode::OK,
            fixture: include_str!("fixtures/chat_nonstream.json"),
            sse: false,
        },
        Case {
            name: "error_anthropic_missing_max_tokens",
            path: "/v1/messages",
            request: r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
            status: StatusCode::BAD_REQUEST,
            fixture: include_str!("fixtures/error_anthropic_missing_max_tokens.json"),
            sse: false,
        },
        Case {
            name: "error_anthropic_unknown_model",
            path: "/v1/messages",
            request: r#"{"model":"nope","max_tokens":8,"messages":[{"role":"user","content":"Hi"}]}"#,
            status: StatusCode::NOT_FOUND,
            fixture: include_str!("fixtures/error_anthropic_unknown_model.json"),
            sse: false,
        },
        Case {
            name: "error_responses_unknown_model",
            path: "/v1/responses",
            request: r#"{"model":"nope","input":"Hi"}"#,
            status: StatusCode::NOT_FOUND,
            fixture: include_str!("fixtures/error_responses_unknown_model.json"),
            sse: false,
        },
    ]
}

#[tokio::test]
async fn golden_bodies_match_exactly() {
    for case in cases() {
        let app = default_app();
        let sent = post(&app, case.path, case.request).await;
        assert_eq!(sent.status, case.status, "{}: status", case.name);
        let expected_ct = if case.sse {
            "text/event-stream; charset=utf-8"
        } else {
            "application/json"
        };
        assert_eq!(
            sent.content_type(),
            expected_ct,
            "{}: content type",
            case.name
        );
        assert_eq!(sent.body, case.fixture, "{}: body", case.name);
        if case.sse {
            assert!(
                sent.body.ends_with("\n\n"),
                "{}: SSE body ends with a frame boundary",
                case.name
            );
        }
    }
}

#[tokio::test]
async fn golden_health_and_readiness() {
    let app = default_app();
    let health = get(&app, "/health").await;
    assert_eq!(health.status, StatusCode::OK);
    assert_eq!(health.content_type(), "application/json");
    assert_eq!(health.body, include_str!("fixtures/health.json"));
    let ready = get(&app, "/ready").await;
    assert_eq!(ready.status, StatusCode::OK);
    assert_eq!(ready.body, include_str!("fixtures/ready.json"));

    let app = app_with(MockBackend::new().with_health(Health::ModelUnloaded));
    let ready = get(&app, "/ready").await;
    assert_eq!(ready.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(ready.body, include_str!("fixtures/ready_unloaded.json"));

    let app = app_with(MockBackend::new().with_health(Health::EngineDead));
    let ready = get(&app, "/ready").await;
    assert_eq!(ready.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        ready.json(),
        serde_json::json!({"status": "not_ready", "reason": "engine_dead"})
    );
}

#[tokio::test]
async fn golden_unavailable_backend_rejects_before_streaming() {
    let app = app_with(MockBackend::new().with_health(Health::ModelUnloaded));
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(sent.content_type(), "application/json");
    assert_eq!(sent.body, include_str!("fixtures/error_unloaded.json"));
}

#[tokio::test]
async fn golden_midstream_error() {
    let backend = MockBackend::new().with_script(Script {
        chunks: vec!["partial ".into()],
        finish_reason: FinishReason::Stop,
        usage: None,
        error_after: Some(1),
    });
    let app = app_with(backend);
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.body, include_str!("fixtures/chat_stream_error.sse"));
    let events = sse_events(&sent.body);
    assert_eq!(
        events.last().unwrap().1,
        "{\"error\":{\"message\":\"mock stream failure\",\"type\":\"server_error\",\"param\":null,\"code\":\"server_error\"}}"
    );
    assert!(!sent.body.contains("[DONE]"));
}
