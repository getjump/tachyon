use super::*;
use std::cell::RefCell;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;

fn plan(url: &str, provider: &str) -> Plan {
    let body = json!({
        "model":"anthropic/claude",
        "messages":[
            {"role":"user","content":"First question"},
            {"role":"assistant","content":"First answer"},
            {"role":"user","content":"Next question?"}
        ],
        "max_tokens":1024
    });
    Plan::new(reqwest::Client::new().post(url), body, provider).unwrap()
}

fn answer(text: &str, cached: u64) -> Value {
    json!({"choices":[{"message":{"content":text,"reasoning_content":"hidden"},"finish_reason":"stop"}],
        "usage":{"prompt_tokens":100,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":cached}}})
}

async fn serve(listener: TcpListener, replies: Vec<Value>) -> Vec<Value> {
    let mut requests = Vec::new();
    for reply in replies {
        let (stream, _) = listener.accept().await.unwrap();
        let mut io = BufReader::new(stream);
        let mut length = 0;
        loop {
            let mut line = String::new();
            assert_ne!(io.read_line(&mut line).await.unwrap(), 0);
            if line == "\r\n" {
                break;
            }
            if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                length = n.trim().parse().unwrap();
            }
        }
        let mut body = vec![0; length];
        io.read_exact(&mut body).await.unwrap();
        requests.push(serde_json::from_slice(&body).unwrap());
        let body = reply.to_string();
        let code = if reply["error"].is_object() {
            "429 Too Many Requests"
        } else {
            "200 OK"
        };
        let header = format!(
            "HTTP/1.1 {code}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        );
        io.write_all(header.as_bytes()).await.unwrap();
        io.write_all(body.as_bytes()).await.unwrap();
    }
    requests
}

async fn run(
    provider: &str,
    width: usize,
    replies: Vec<Value>,
) -> (Vec<Value>, Vec<Value>, Result<(), String>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target = plan(
        &format!("http://{}", listener.local_addr().unwrap()),
        provider,
    );
    let events = RefCell::new(Vec::new());
    let cancel = AtomicBool::new(false);
    let send = |e| events.borrow_mut().push(serde_json::to_value(e).unwrap());
    let (requests, result) = tokio::time::timeout(Duration::from_secs(5), async {
        tokio::join!(serve(listener, replies), target.run(width, &cancel, send))
    })
    .await
    .unwrap();
    (requests, events.into_inner(), result)
}

#[tokio::test]
async fn picked_cloud_models_use_provider_specific_cache_and_request_fields() {
    use crate::cloud::{Ask, Cloud, FileKeys, Pick};
    let dir = std::env::temp_dir().join(format!(
        "tachyon-search-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let cloud = Cloud::new(&dir, Box::new(FileKeys(dir.join("keys.json"))));
    for provider in ["anthropic", "openai"] {
        cloud.set_key(provider, Some("test-only")).unwrap();
        cloud
            .pick(
                provider,
                vec![Pick {
                    id: "demo".into(),
                    name: "Demo".into(),
                    context: None,
                    levels: None,
                    vision: None,
                }],
            )
            .unwrap();
        let plan = cloud
            .search_plan(
                &format!("cloud:{provider}/demo"),
                Ask {
                    messages: vec![json!({"role":"user","content":"Question"})],
                    thinking: "high".into(),
                    max_tokens: Some(256),
                    temperature: Some(0.7),
                },
            )
            .await
            .unwrap();
        let body = plan.body("path");
        let post = plan.post.build().unwrap();
        assert!(body.get("temperature").is_none());
        assert_eq!(body["model"], "demo");
        assert!(!body.to_string().contains("test-only"));
        if provider == "anthropic" {
            assert_eq!(post.url().as_str(), "https://api.anthropic.com/v1/messages");
            assert_eq!(post.headers()["x-api-key"], "test-only");
            assert_eq!(post.headers()["anthropic-version"], "2023-06-01");
            assert_eq!(body["max_tokens"], 256);
            assert_eq!(
                body["messages"][0]["content"][0]["cache_control"]["type"],
                "ephemeral"
            );
        } else {
            assert_eq!(
                post.url().as_str(),
                "https://api.openai.com/v1/chat/completions"
            );
            assert_eq!(post.headers()["authorization"], "Bearer test-only");
            assert_eq!(body["max_completion_tokens"], 256);
            assert_eq!(body["reasoning_effort"], "high");
            assert!(body["prompt_cache_key"].is_string());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_legacy_server_cannot_pass_a_plain_answer_off_as_token_search() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let cancel = AtomicBool::new(false);
    let (_, result) = tokio::join!(
        serve(listener, vec![answer("ignored", 0)]),
        crate::chat::stream(
            &url,
            "",
            "chat",
            json!({"trajectory_width":4}),
            &cancel,
            |_, _| panic!("unexpected answer")
        )
    );
    assert!(result.unwrap_err().contains("trajectory_width"));
}

#[tokio::test]
async fn judge_sees_only_visible_answers_after_the_same_cacheable_prefix() {
    let (sent, events, result) = run(
        "openai",
        2,
        vec![answer("wrong", 0), answer("correct", 80), answer("2", 80)],
    )
    .await;
    result.unwrap();
    let key = sent[0]["prompt_cache_key"].as_str().unwrap();
    assert!(!key.contains("First question"));
    for req in &sent {
        assert_eq!(req["prompt_cache_key"], key);
        assert_eq!(req["messages"][1]["content"], "First answer");
        assert!(
            req["messages"][2]["content"]
                .as_str()
                .unwrap()
                .starts_with("Next question?")
        );
        assert!(!req.to_string().contains("hidden"));
    }
    assert_ne!(sent[0], sent[1]);
    assert!(sent[2].to_string().contains("wrong"));
    let deltas: Vec<_> = events.iter().filter(|e| e["kind"] == "delta").collect();
    assert_eq!(
        deltas,
        [&json!({"kind":"delta","content":"correct","reasoning":""})]
    );
    let usage = &events.iter().find(|e| e["kind"] == "search").unwrap()["report"];
    assert_eq!(usage["selection"], "judge");
    assert_eq!(usage["requests"], 3);
    assert_eq!(usage["cached_tokens"], 160);
    assert_eq!(usage["prompt_tokens"], 300);
    assert_eq!(usage["completion_tokens"], 15);
    assert_eq!(events.last().unwrap()["tokens"], 5);
}

#[tokio::test]
async fn claude_cache_boundary_excludes_branch_hints_and_stops_on_agreement() {
    let response = |read, write| {
        json!({
            "stop_reason":"end_turn","content":[{"type":"text","text":"same"}],
            "usage":{"input_tokens":5,"output_tokens":2,"cache_read_input_tokens":read,"cache_creation_input_tokens":write}
        })
    };
    let (sent, events, result) =
        run("anthropic", 8, vec![response(0, 2000), response(2000, 0)]).await;
    result.unwrap();
    let block = &sent[0]["messages"][2]["content"][0];
    assert_eq!(
        block,
        &json!({"type":"text","text":"Next question?","cache_control":{"type":"ephemeral"}})
    );
    assert_eq!(sent[1]["messages"][2]["content"][0], *block);
    assert!(sent[1]["messages"][2]["content"][1]["cache_control"].is_null());
    let usage = &events.iter().find(|e| e["kind"] == "search").unwrap()["report"];
    assert_eq!(usage["selection"], "consensus");
    assert_eq!(usage["requests"], 2);
    assert_eq!(usage["cached_tokens"], 2000);
    assert_eq!(usage["cache_write_tokens"], 2000);
    assert_eq!(usage["prompt_tokens"], 4010);
    let router = plan("http://localhost", "openrouter");
    assert_eq!(router.body("other")["messages"][2]["content"][0], *block);
}

#[tokio::test]
async fn disagreement_expands_and_missing_usage_is_not_a_reported_cache_miss() {
    let response = json!({"choices":[{"message":{"content":"right"}}]});
    let (sent, events, result) = run(
        "own-1",
        8,
        vec![
            answer("no", 0),
            response.clone(),
            response.clone(),
            response,
        ],
    )
    .await;
    result.unwrap();
    assert_eq!(sent.len(), 4);
    assert!(sent.iter().all(|v| v.get("prompt_cache_key").is_none() && v["messages"][2]["content"].is_string()));
    let usage = &events.iter().find(|e| e["kind"] == "search").unwrap()["report"];
    assert_eq!(usage["selection"], "consensus");
    assert_eq!(usage["requests"], 4);
    assert_eq!(usage["usage_reports"], 1);
    assert_eq!(usage["cache_reports"], 1);
    assert_eq!(events[events.len() - 2]["content"], "right");
    let mut report = Report::default();
    report.record(&json!({"usage":{"prompt_cache_hit_tokens":42}}));
    assert_eq!(report.cached_tokens, Some(42));
}

#[tokio::test]
async fn failed_or_invalid_judge_cannot_inject_an_answer_or_trigger_retries() {
    for bad in [json!({"error":{"message":"quota"}}), answer("3", 0)] {
        let (_, events, result) = run("openai", 2, vec![answer("a", 0), answer("b", 0), bad]).await;
        result.unwrap();
        assert_eq!(events[events.len() - 2]["content"], "a");
        assert_eq!(events[events.len() - 3]["report"]["selection"], "fallback");
    }
    let (sent, events, result) = run("openai", 8, vec![json!({"error":{"message":"quota"}})]).await;
    assert_eq!(sent.len(), 1);
    assert_eq!(result.unwrap_err(), "quota");
    assert!(events.iter().all(|e| e["kind"] == "status"));
}

#[tokio::test]
async fn stop_drops_a_stalled_request_without_waiting_for_the_first_token() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let target = plan(
        &format!("http://{}", listener.local_addr().unwrap()),
        "openai",
    );
    let cancel = AtomicBool::new(false);
    let block = async {
        let (mut socket, _) = listener.accept().await.unwrap();
        cancel.store(true, Ordering::Relaxed);
        socket.read_to_end(&mut Vec::new()).await.unwrap();
    };
    let (_, result) = tokio::time::timeout(Duration::from_secs(2), async {
        tokio::join!(
            block,
            target.run(8, &cancel, |e| assert!(matches!(e, Event::Status { .. })))
        )
    })
    .await
    .unwrap();
    assert_eq!(result.unwrap_err(), "Stopped.");
}
