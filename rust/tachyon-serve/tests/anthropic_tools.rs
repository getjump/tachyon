//! Anthropic Messages with tools: `tool_use` out, `tool_use` / `tool_result`
//! history in, `thinking` blocks, `tool_choice`.

mod common;

use axum::http::StatusCode;
use common::{app_with, post, sse_events};
use serde_json::{Value, json};
use tachyon_serve::{MockBackend, Role, Script};

fn tool_script() -> Script {
    Script::new([
        "\x3cthink\x3eNeed weather.\x3c/think\x3e\n\n",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
        "is\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ])
}

fn tools() -> Value {
    json!([{
        "name": "get_weather",
        "description": "Weather",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]
        }
    }, {
        "type": "web_search_20250305",
        "name": "web_search"
    }])
}

fn request(extra: Value) -> String {
    let mut body = json!({
        "model": "tachyon-mock",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": tools(),
    });
    for (k, v) in extra.as_object().unwrap() {
        body[k] = v.clone();
    }
    body.to_string()
}

#[tokio::test]
async fn a_call_comes_back_as_a_tool_use_block() {
    let app = app_with(MockBackend::new().with_script(tool_script()));
    let sent = post(&app, "/v1/messages", &request(json!({}))).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let body = sent.json();
    assert_eq!(body["stop_reason"], "tool_use");
    let content = body["content"].as_array().unwrap();
    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["thinking"], "Need weather.");
    let call = content.iter().find(|b| b["type"] == "tool_use").unwrap();
    assert!(call["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(call["name"], "get_weather");
    assert_eq!(call["input"], json!({"city": "Paris", "days": 3}));
}

#[tokio::test]
async fn only_custom_tools_reach_the_model() {
    let backend = MockBackend::new().with_script(tool_script());
    let app = app_with(backend.clone());
    let sent = post(&app, "/v1/messages", &request(json!({}))).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let seen = backend.last_request().unwrap();
    let names: Vec<&str> = seen.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["get_weather"]);
}

#[tokio::test]
async fn the_stream_has_thinking_then_tool_use_blocks() {
    let app = app_with(MockBackend::new().with_script(tool_script()));
    let sent = post(&app, "/v1/messages", &request(json!({"stream": true}))).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let events: Vec<(String, Value)> = sse_events(&sent.body)
        .into_iter()
        .map(|(name, data)| {
            (
                name.unwrap_or_default(),
                serde_json::from_str(&data).unwrap(),
            )
        })
        .collect();
    let names: Vec<&str> = events.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names.first(), Some(&"message_start"));
    assert_eq!(names.last(), Some(&"message_stop"));
    let starts: Vec<&Value> = events
        .iter()
        .filter(|(n, _)| n == "content_block_start")
        .map(|(_, v)| &v["content_block"])
        .collect();
    assert_eq!(starts[0]["type"], "thinking");
    let tool = starts.iter().find(|b| b["type"] == "tool_use").unwrap();
    assert_eq!(tool["name"], "get_weather");
    let partial: String = events
        .iter()
        .filter(|(_, v)| v["delta"]["type"] == "input_json_delta")
        .map(|(_, v)| v["delta"]["partial_json"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        serde_json::from_str::<Value>(&partial).unwrap(),
        json!({"city": "Paris", "days": 3})
    );
    let opened = names
        .iter()
        .filter(|n| **n == "content_block_start")
        .count();
    let closed = names.iter().filter(|n| **n == "content_block_stop").count();
    assert_eq!(opened, closed);
    let delta = events.iter().find(|(n, _)| n == "message_delta").unwrap();
    assert_eq!(delta.1["delta"]["stop_reason"], "tool_use");
}

#[tokio::test]
async fn tool_use_and_tool_result_history_reach_the_engine() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let body = json!({
        "model": "tachyon-mock",
        "max_tokens": 64,
        "tools": tools(),
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "Need weather.", "signature": "x"},
                {"type": "tool_use", "id": "toolu_7", "name": "get_weather", "input": {"city": "Paris"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_7", "content": [{"type": "text", "text": "sunny"}]},
                {"type": "text", "text": "And tomorrow?"}
            ]}
        ]
    });
    let sent = post(&app, "/v1/messages", &body.to_string()).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let seen = backend.last_request().unwrap();
    let roles: Vec<Role> = seen.messages.iter().map(|m| m.role).collect();
    assert_eq!(roles, [Role::User, Role::Assistant, Role::Tool, Role::User]);
    let assistant = &seen.messages[1];
    assert_eq!(assistant.reasoning.as_deref(), Some("Need weather."));
    assert_eq!(assistant.tool_calls[0].id, "toolu_7");
    assert_eq!(assistant.tool_calls[0].name, "get_weather");
    let args: Value = serde_json::from_str(&assistant.tool_calls[0].arguments).unwrap();
    assert_eq!(args, json!({"city": "Paris"}));
    assert_eq!(seen.messages[2].tool_call_id.as_deref(), Some("toolu_7"));
    assert_eq!(seen.messages[2].content, "sunny");
    assert_eq!(seen.messages[3].content, "And tomorrow?");
}

#[tokio::test]
async fn tool_choice_maps_onto_forced_calls() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let named = request(json!({"tool_choice": {"type": "tool", "name": "get_weather"}}));
    assert_eq!(
        post(&app, "/v1/messages", &named).await.status,
        StatusCode::OK
    );
    let seen = backend.last_request().unwrap();
    assert_eq!(seen.prefill, "<tool_call>\n<function=get_weather>\n");

    let none = request(json!({"tool_choice": {"type": "none"}}));
    assert_eq!(
        post(&app, "/v1/messages", &none).await.status,
        StatusCode::OK
    );
    assert!(backend.last_request().unwrap().tools.is_empty());

    let unknown = request(json!({"tool_choice": {"type": "tool", "name": "nope"}}));
    let sent = post(&app, "/v1/messages", &unknown).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn images_are_refused_with_a_clear_error() {
    let app = app_with(MockBackend::new());
    let body = json!({
        "model": "tachyon-mock",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}
        ]}]
    });
    let sent = post(&app, "/v1/messages", &body.to_string()).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert!(
        sent.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("image")
    );
}
