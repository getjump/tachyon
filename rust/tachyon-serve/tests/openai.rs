//! OpenAI Chat / Completions feature coverage over the mock backend.

mod common;

use axum::http::StatusCode;
use common::{FIXED_NOW, app_with, default_app, get, post, sse_events};
use serde_json::{Value, json};
use tachyon_serve::{AppState, MockBackend, ReasoningOutput, Script, ServerConfig};

const TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]"#;

fn tool_script() -> Script {
    Script::new([
        "\x3cthink\x3eNeed weather.\x3c/think\x3e\n\n",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nPar",
        "is\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>",
    ])
}

fn chat(extra: &str) -> String {
    format!(
        r#"{{"model":"tachyon-mock","messages":[{{"role":"user","content":"Weather in Paris?"}}],"tools":{TOOLS}{extra}}}"#
    )
}

fn app_reasoning(backend: MockBackend, reasoning: ReasoningOutput) -> axum::Router {
    AppState::new(backend)
        .with_config(ServerConfig {
            created_at: Some(FIXED_NOW),
            reasoning,
            ..ServerConfig::default()
        })
        .router()
}

#[tokio::test]
async fn tool_calls_are_parsed_into_structured_calls() {
    let app = app_reasoning(
        MockBackend::new().with_script(tool_script()),
        ReasoningOutput::Field,
    );
    let sent = post(&app, "/v1/chat/completions", &chat("")).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let body = sent.json();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    let message = &choice["message"];
    assert_eq!(message["content"], Value::Null);
    assert_eq!(message["reasoning_content"], "Need weather.");
    let call = &message["tool_calls"][0];
    assert_eq!(call["type"], "function");
    assert!(call["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(call["function"]["name"], "get_weather");
    let args: Value =
        serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args, json!({"city": "Paris", "days": 3}));
}

#[tokio::test]
async fn inline_reasoning_keeps_think_tags_in_content() {
    let app = app_with(MockBackend::new().with_script(tool_script()));
    let body = post(&app, "/v1/chat/completions", &chat("")).await.json();
    let message = &body["choices"][0]["message"];
    assert_eq!(
        message["content"],
        "\x3cthink\x3eNeed weather.\x3c/think\x3e\n\n"
    );
    assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
}

#[tokio::test]
async fn streamed_tool_calls_arrive_as_argument_deltas() {
    let app = app_reasoning(
        MockBackend::new().with_script(tool_script()),
        ReasoningOutput::Hidden,
    );
    let sent = post(
        &app,
        "/v1/chat/completions",
        &chat(r#","stream":true,"stream_options":{"include_usage":true}"#),
    )
    .await;
    let events = sse_events(&sent.body);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let chunks: Vec<Value> = events[..events.len() - 1]
        .iter()
        .map(|(_, d)| serde_json::from_str(d).unwrap())
        .collect();
    let mut name = None;
    let mut id = None;
    let mut args = String::new();
    let mut finish = None;
    for c in &chunks {
        let Some(choice) = c["choices"].get(0) else {
            continue;
        };
        assert!(
            choice["delta"].get("reasoning_content").is_none(),
            "hidden reasoning leaked"
        );
        if let Some(calls) = choice["delta"]["tool_calls"].as_array() {
            for call in calls {
                assert_eq!(call["index"], 0);
                if let Some(n) = call["function"]["name"].as_str() {
                    name = Some(n.to_string());
                    id = call["id"].as_str().map(String::from);
                }
                args.push_str(call["function"]["arguments"].as_str().unwrap_or(""));
            }
        }
        if let Some(f) = choice["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    assert_eq!(name.as_deref(), Some("get_weather"));
    assert!(id.unwrap().starts_with("call_"));
    assert_eq!(
        serde_json::from_str::<Value>(&args).unwrap(),
        json!({"city": "Paris", "days": 3})
    );
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    let usage = chunks.last().unwrap();
    assert_eq!(usage["choices"], json!([]));
    assert!(usage["usage"]["total_tokens"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn tool_choice_lowers_to_prefill_and_stops() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());

    post(
        &app,
        "/v1/chat/completions",
        &chat(r#","tool_choice":"required""#),
    )
    .await;
    let req = backend.last_request().unwrap();
    assert_eq!(req.prefill, "<tool_call>\n<function=");
    assert!(!req.thinking.unwrap().enabled);

    post(
        &app,
        "/v1/chat/completions",
        &chat(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}},"parallel_tool_calls":false"#),
    )
    .await;
    let req = backend.last_request().unwrap();
    assert_eq!(req.prefill, "<tool_call>\n<function=get_weather>\n");
    assert!(req.stop.contains(&"</tool_call>".to_string()));

    post(
        &app,
        "/v1/chat/completions",
        &chat(r#","tool_choice":"none""#),
    )
    .await;
    assert!(backend.last_request().unwrap().tools.is_empty());

    post(&app, "/v1/chat/completions", &chat("")).await;
    let req = backend.last_request().unwrap();
    assert_eq!(req.tools.len(), 1);
    assert_eq!(req.tools[0].name, "get_weather");
}

#[tokio::test]
async fn named_tool_choice_completes_the_forced_call() {
    let script = Script::new(["<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"]);
    let app = app_with(MockBackend::new().with_script(script));
    let body = post(
        &app,
        "/v1/chat/completions",
        &chat(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#),
    )
    .await
    .json();
    let call = &body["choices"][0]["message"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], "get_weather");
    assert_eq!(call["function"]["arguments"], r#"{"city": "Oslo"}"#);
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn invalid_tools_and_choices_are_rejected() {
    let app = default_app();
    for (body, code) in [
        (chat(r#","tool_choice":{"type":"function","function":{"name":"nope"}}"#), "invalid_tool_choice"),
        (chat(r#","tool_choice":"sometimes""#), "invalid_tool_choice"),
        (
            r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"tool_choice":"required"}"#.to_string(),
            "invalid_tool_choice",
        ),
        (
            r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"tools":[{"type":"function","function":{"name":"bad name"}}]}"#.to_string(),
            "invalid_tools",
        ),
        (
            r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"functions":[{"name":"f"}]}"#.to_string(),
            "unsupported_parameter",
        ),
    ] {
        let sent = post(&app, "/v1/chat/completions", &body).await;
        assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(sent.json()["error"]["code"], code, "{}", sent.body);
    }
}

#[tokio::test]
async fn tool_history_round_trips_to_the_engine() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let body = format!(
        r#"{{"model":"tachyon-mock","tools":{TOOLS},"messages":[
            {{"role":"user","content":"Weather?"}},
            {{"role":"assistant","content":null,"tool_calls":[{{"id":"call_1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Paris\"}}"}}}}]}},
            {{"role":"tool","tool_call_id":"call_1","content":"sunny"}}]}}"#
    );
    let sent = post(&app, "/v1/chat/completions", &body).await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let req = backend.last_request().unwrap();
    assert_eq!(req.messages[1].tool_calls[0].name, "get_weather");
    assert_eq!(req.messages[2].tool_call_id.as_deref(), Some("call_1"));

    let bad = body.replace(r#"{\"city\":\"Paris\"}"#, "not json");
    let sent = post(&app, "/v1/chat/completions", &bad).await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{}", sent.body);
}

#[tokio::test]
async fn response_format_is_validated_and_forwarded() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let base =
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"response_format":"#;
    let ok = format!(
        r#"{base}{{"type":"json_schema","json_schema":{{"name":"x","strict":true,"schema":{{"type":"object","properties":{{"a":{{"type":"integer"}}}},"required":["a"]}}}}}}}}"#
    );
    assert_eq!(
        post(&app, "/v1/chat/completions", &ok).await.status,
        StatusCode::OK
    );
    assert_eq!(
        backend.last_request().unwrap().response_format.unwrap()["type"],
        "json_schema"
    );
    for bad in [
        format!(r#"{base}{{"type":"xml"}}}}"#),
        format!(
            r##"{base}{{"type":"json_schema","json_schema":{{"name":"x","schema":{{"type":"object","properties":{{"a":{{"$ref":"#/$defs/missing"}}}}}}}}}}}}"##
        ),
    ] {
        let sent = post(&app, "/v1/chat/completions", &bad).await;
        assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{bad}: {}", sent.body);
        assert_eq!(sent.json()["error"]["param"], "response_format");
    }
}

#[tokio::test]
async fn n_choices_are_independent_and_summed() {
    let backend = MockBackend::new();
    let app = app_with(backend);
    let body = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"n":3,"seed":11}"#,
    )
    .await
    .json();
    let choices = body["choices"].as_array().unwrap();
    assert_eq!(choices.len(), 3);
    for (i, c) in choices.iter().enumerate() {
        assert_eq!(c["index"], i);
        assert_eq!(c["message"]["content"], "Hello world");
    }
    assert_eq!(body["usage"]["completion_tokens"], 6);
    assert_eq!(body["usage"]["prompt_tokens"], 2);

    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"n":2,"stream":true}"#,
    )
    .await;
    let mut text = [String::new(), String::new()];
    let mut finished = 0;
    for (_, data) in sse_events(&sent.body) {
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(&data).unwrap();
        for c in v["choices"].as_array().unwrap() {
            let i = c["index"].as_u64().unwrap() as usize;
            text[i].push_str(c["delta"]["content"].as_str().unwrap_or(""));
            finished += usize::from(c["finish_reason"].is_string());
        }
    }
    assert_eq!(text, ["Hello world", "Hello world"]);
    assert_eq!(finished, 2);
}

#[tokio::test]
async fn logprobs_follow_the_openai_shape() {
    let app = default_app();
    let body = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"logprobs":true,"top_logprobs":2}"#,
    )
    .await
    .json();
    let content = body["choices"][0]["logprobs"]["content"]
        .as_array()
        .unwrap();
    let tokens: Vec<&str> = content
        .iter()
        .map(|t| t["token"].as_str().unwrap())
        .collect();
    assert_eq!(tokens.concat(), "Hello world");
    for t in content {
        assert_eq!(t["logprob"], -0.25);
        assert!(t["bytes"].is_array());
        assert_eq!(t["top_logprobs"].as_array().unwrap().len(), 2);
    }

    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],"top_logprobs":2}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);

    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hello world"}],"logprobs":true,"stream":true}"#,
    )
    .await;
    let mut streamed = 0;
    for (_, data) in sse_events(&sent.body) {
        if data == "[DONE]" {
            continue;
        }
        let v: Value = serde_json::from_str(&data).unwrap();
        if let Some(items) = v["choices"][0]["logprobs"]["content"].as_array() {
            streamed += items.len();
        }
    }
    assert_eq!(streamed, 2);
}

#[tokio::test]
async fn sampling_fields_reach_the_engine() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let sent = post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"tachyon-mock","messages":[{"role":"user","content":"Hi"}],
            "temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"presence_penalty":0.5,
            "frequency_penalty":0.25,"repetition_penalty":1.1,"seed":42,"logit_bias":{"17":-100},
            "max_completion_tokens":7,"user":"u1","metadata":{"k":"v"},"store":false}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::OK, "{}", sent.body);
    let req = backend.last_request().unwrap();
    let s = &req.sampling;
    assert_eq!(s.temperature, Some(0.7));
    assert_eq!(s.top_p, Some(0.9));
    assert_eq!(s.top_k, Some(40));
    assert_eq!(s.min_p, Some(0.05));
    assert_eq!(
        (s.presence_penalty, s.frequency_penalty),
        (Some(0.5), Some(0.25))
    );
    assert_eq!(s.repetition_penalty, Some(1.1));
    assert_eq!(s.seed, Some(42));
    assert_eq!(s.logit_bias, vec![(17, -100.0)]);
    assert_eq!(req.max_tokens, 7);

    for (field, value) in [
        ("top_k", "-2"),
        ("min_p", "1.5"),
        ("presence_penalty", "3"),
        ("logit_bias", r#"{"x":1}"#),
        ("logit_bias", r#"{"1":101}"#),
    ] {
        let body = format!(
            r#"{{"model":"tachyon-mock","messages":[{{"role":"user","content":"Hi"}}],"{field}":{value}}}"#
        );
        let sent = post(&app, "/v1/chat/completions", &body).await;
        assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{field}={value}");
        assert_eq!(sent.json()["error"]["param"], field);
    }
}

#[tokio::test]
async fn legacy_completions_cover_echo_logprobs_and_batches() {
    let backend = MockBackend::new();
    let app = app_with(backend.clone());
    let body = post(
        &app,
        "/v1/completions",
        r#"{"model":"tachyon-mock","prompt":"Hello world","max_tokens":8}"#,
    )
    .await
    .json();
    assert_eq!(body["object"], "text_completion");
    assert_eq!(body["choices"][0]["text"], "Hello world");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        backend.last_request().unwrap().prompt.as_deref(),
        Some("Hello world")
    );

    let body = post(
        &app,
        "/v1/completions",
        r#"{"model":"tachyon-mock","prompt":"Hello world","echo":true}"#,
    )
    .await
    .json();
    assert_eq!(body["choices"][0]["text"], "Hello worldHello world");

    let body = post(
        &app,
        "/v1/completions",
        r#"{"model":"tachyon-mock","prompt":"Hello world","logprobs":2}"#,
    )
    .await
    .json();
    let lp = &body["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"], json!(["Hello ", "world"]));
    assert_eq!(lp["token_logprobs"][0], -0.25);
    assert_eq!(lp["text_offset"], json!([0, 6]));
    assert_eq!(lp["top_logprobs"][0].as_object().unwrap().len(), 2);

    let body = post(
        &app,
        "/v1/completions",
        r#"{"model":"tachyon-mock","prompt":["a b","c"],"n":2}"#,
    )
    .await
    .json();
    let texts: Vec<&str> = body["choices"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| c["text"].as_str().unwrap())
        .collect();
    assert_eq!(texts, ["a b", "a b", "c", "c"]);
    assert_eq!(body["usage"]["prompt_tokens"], 3);

    let sent = post(
        &app,
        "/v1/completions",
        r#"{"model":"tachyon-mock","prompt":"Hello world","stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;
    let events = sse_events(&sent.body);
    assert_eq!(events.last().unwrap().1, "[DONE]");
    let mut text = String::new();
    for (_, data) in &events[..events.len() - 1] {
        let v: Value = serde_json::from_str(data).unwrap();
        if let Some(c) = v["choices"].get(0) {
            text.push_str(c["text"].as_str().unwrap_or(""));
        }
    }
    assert_eq!(text, "Hello world");

    for (body, code) in [
        (
            r#"{"model":"tachyon-mock","prompt":[1,2,3]}"#,
            "unsupported_prompt",
        ),
        (
            r#"{"model":"tachyon-mock","prompt":"x","suffix":"y"}"#,
            "unsupported_parameter",
        ),
        (r#"{"model":"tachyon-mock"}"#, "missing_prompt"),
    ] {
        let sent = post(&app, "/v1/completions", body).await;
        assert_eq!(sent.status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(sent.json()["error"]["code"], code, "{}", sent.body);
    }
}

#[tokio::test]
async fn model_lookup_and_embeddings_answer_in_openai_envelopes() {
    let app = default_app();
    let sent = get(&app, "/v1/models/tachyon-mock").await;
    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.json()["id"], "tachyon-mock");
    assert_eq!(sent.json()["object"], "model");

    let sent = get(&app, "/v1/models/gpt-9").await;
    assert_eq!(sent.status, StatusCode::NOT_FOUND);
    assert_eq!(sent.json()["error"]["code"], "model_not_found");

    let sent = post(
        &app,
        "/v1/embeddings",
        r#"{"model":"tachyon-mock","input":"hi"}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::BAD_REQUEST);
    assert_eq!(sent.json()["error"]["type"], "invalid_request_error");
    assert_eq!(sent.json()["error"]["code"], "unsupported_endpoint");
    assert!(
        sent.json()["error"]["message"]
            .as_str()
            .unwrap()
            .contains("embedding head")
    );
}
