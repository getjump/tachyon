//! Protocol structure tests: ids, model echo, event ordering, usage shape.

#![allow(dead_code)]

mod common;

use common::{default_app, post, sse_events};
use serde_json::Value;

async fn chat_stream(app: &axum::Router, extra: &str) -> String {
    let body = format!(
        r#"{{"model":"tachyon-mock","messages":[{{"role":"user","content":"Hello world"}}],"stream":true{extra}}}"#
    );
    post(app, "/v1/chat/completions", &body).await.body
}

#[tokio::test]
async fn chat_stream_deltas_reassemble_the_completion() {
    let app = default_app();
    let body = chat_stream(&app, r#","stream_options":{"include_usage":true}"#).await;
    let events = sse_events(&body);
    assert_eq!(events.len(), 6);

    let mut text = String::new();
    let mut finish = None;
    let mut usage = None;
    let mut ids = Vec::new();

    for (index, (event, data)) in events.iter().enumerate() {
        assert!(event.is_none(), "OpenAI chat frames carry no event: name");
        if data == "[DONE]" {
            assert_eq!(index, events.len() - 1);
            continue;
        }
        let chunk: Value = serde_json::from_str(data).expect("chunk JSON");
        assert_eq!(chunk["object"], "chat.completion.chunk");
        assert_eq!(chunk["model"], "tachyon-mock");
        ids.push(chunk["id"].as_str().unwrap().to_string());
        let choices = chunk["choices"].as_array().unwrap();
        if choices.is_empty() {
            usage = Some(chunk["usage"].clone());
            continue;
        }
        let delta = &choices[0]["delta"];
        if let Some(content) = delta["content"].as_str() {
            text.push_str(content);
        }
        if let Some(reason) = choices[0]["finish_reason"].as_str() {
            finish = Some(reason.to_string());
        }
    }

    assert_eq!(text, "Hello world");
    assert_eq!(finish.as_deref(), Some("stop"));
    let usage = usage.expect("usage chunk");
    assert_eq!(usage["prompt_tokens"], 2);
    assert_eq!(usage["completion_tokens"], 2);
    assert_eq!(usage["total_tokens"], 4);
    assert!(ids.windows(2).all(|w| w[0] == w[1]), "one id per response");
}

#[tokio::test]
async fn chat_stream_without_include_usage_has_no_usage_chunk() {
    let app = default_app();
    let body = chat_stream(&app, "").await;
    let events = sse_events(&body);
    assert_eq!(events[events.len() - 1].1, "[DONE]");
    for (_, data) in &events[..events.len() - 1] {
        let chunk: Value = serde_json::from_str(data).unwrap();
        assert!(
            chunk.get("usage").is_none(),
            "usage is opt-in for OpenAI streams: {chunk}"
        );
    }
}

#[tokio::test]
async fn responses_stream_events_are_ordered() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":"Hello world","max_output_tokens":16,"stream":true}"#,
    )
    .await;
    let events = sse_events(&sent.body);
    let names: Vec<&str> = events
        .iter()
        .map(|(event, _)| event.as_deref().expect("named event"))
        .collect();
    assert_eq!(
        names,
        vec![
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ]
    );

    let mut text = String::new();
    let mut seqs = Vec::new();
    for (event, data) in &events {
        let value: Value = serde_json::from_str(data).expect("event JSON");
        assert_eq!(value["type"], event.as_deref().unwrap());
        seqs.push(value["sequence_number"].as_u64().unwrap());
        if value["type"] == "response.output_text.delta" {
            text.push_str(value["delta"].as_str().unwrap());
        }
        if value.get("response").is_some() {
            assert_eq!(value["response"]["model"], "tachyon-mock");
        }
    }
    assert_eq!(text, "Hello world");
    assert_eq!(seqs, (0..events.len() as u64).collect::<Vec<_>>());

    let completed: Value = serde_json::from_str(&events.last().unwrap().1).expect("completed JSON");
    let response = &completed["response"];
    assert_eq!(response["status"], "completed");
    assert_eq!(response["output"][0]["content"][0]["text"], "Hello world");
    assert_eq!(response["usage"]["total_tokens"], 4);
    assert_eq!(response["id"], "resp_0");
}

#[tokio::test]
async fn anthropic_stream_events_are_ordered() {
    let app = default_app();
    let sent = post(
        &app,
        "/v1/messages",
        r#"{"model":"tachyon-mock","max_tokens":16,"messages":[{"role":"user","content":"Hello world"}],"stream":true}"#,
    )
    .await;
    let events = sse_events(&sent.body);
    let names: Vec<&str> = events
        .iter()
        .map(|(event, _)| event.as_deref().expect("named event"))
        .collect();
    assert_eq!(
        names,
        vec![
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
    );

    let mut text = String::new();
    for (event, data) in &events {
        let value: Value = serde_json::from_str(data).expect("event JSON");
        assert_eq!(value["type"], event.as_deref().unwrap());
        if value["type"] == "content_block_delta" {
            text.push_str(value["delta"]["text"].as_str().unwrap());
        }
    }
    assert_eq!(text, "Hello world");

    let start: Value = serde_json::from_str(&events[0].1).unwrap();
    assert_eq!(start["message"]["usage"]["input_tokens"], 2);
    let delta: Value = serde_json::from_str(&events[5].1).unwrap();
    assert_eq!(delta["delta"]["stop_reason"], "end_turn");
    assert_eq!(delta["usage"]["output_tokens"], 2);
}

#[tokio::test]
async fn ids_increment_per_response() {
    let app = default_app();
    let first = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    let second = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(first.json()["id"], "chatcmpl-0");
    assert_eq!(second.json()["id"], "chatcmpl-1");

    let responses = post(
        &app,
        "/v1/responses",
        r#"{"model":"tachyon-mock","input":"Hi"}"#,
    )
    .await;
    assert_eq!(responses.json()["id"], "resp_2");
    assert_eq!(responses.json()["output"][0]["id"], "msg_3");
}

#[tokio::test]
async fn model_id_is_echoed_verbatim() {
    let app = common::app_with(tachyon_serve::MockBackend::new().with_models(["alias-model"]));
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"alias-model","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.json()["model"], "alias-model");

    let sent = post(
        &app,
        "/v1/messages",
        r#"{"model":"alias-model","max_tokens":8,"messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.json()["model"], "alias-model");
}
