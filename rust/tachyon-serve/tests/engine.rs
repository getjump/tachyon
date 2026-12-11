//! Engine-backed backend: fake engine trait, streaming, cancellation, load
//! failure, and tokenizer-only construction. No checkpoint is ever loaded.

#![allow(dead_code)]

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use tachyon_serve::{
    AppState, Backend, BackendError, CancelToken, Delta, Engine, EngineBackend, EngineRequest,
    FinishReason, GenerateRequest, Health, Message, Role, ServerConfig, Usage,
};
use tower::ServiceExt;

struct ScriptedEngine {
    chunks: Vec<String>,
    runs: Arc<AtomicU32>,
}

impl Engine for ScriptedEngine {
    fn run(
        &mut self,
        request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        for chunk in &self.chunks {
            if !emit(Delta::Text(chunk.clone())) {
                return Ok(());
            }
        }
        let input_tokens = request
            .messages
            .iter()
            .map(|m| m.content.split_whitespace().count() as u32)
            .sum::<u32>()
            .max(1);
        let _ = emit(Delta::Done {
            finish_reason: FinishReason::Stop,
            usage: Usage::new(input_tokens, self.chunks.len() as u32),
        });
        Ok(())
    }
}

fn scripted(chunks: &[&str]) -> (EngineBackend, Arc<AtomicU32>) {
    let runs = Arc::new(AtomicU32::new(0));
    let engine_runs = Arc::clone(&runs);
    let chunks: Vec<String> = chunks.iter().map(|s| s.to_string()).collect();
    let backend = EngineBackend::spawn(
        move || {
            Ok(ScriptedEngine {
                chunks,
                runs: engine_runs,
            })
        },
        vec!["engine-mock".to_string()],
    );
    (backend, runs)
}

async fn wait_until(mut condition: impl FnMut() -> bool) {
    for _ in 0..1000 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    panic!("condition was not met in time");
}

fn app_with(backend: impl Backend) -> Router {
    AppState::new(backend)
        .with_config(ServerConfig {
            created_at: Some(common::FIXED_NOW),
            ..ServerConfig::default()
        })
        .router()
}

#[tokio::test]
async fn engine_backend_streams_through_the_http_adapter() {
    let (backend, runs) = scripted(&["Hello ", "world"]);
    wait_until(|| backend.health() == Health::Ready).await;

    let app = app_with(backend);
    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"engine-mock","messages":[{"role":"user","content":"Hello world"}],"stream":true,"stream_options":{"include_usage":true}}"#,
    )
    .await;

    assert_eq!(sent.status, StatusCode::OK);
    assert_eq!(sent.content_type(), "text/event-stream; charset=utf-8");

    let events = common::sse_events(&sent.body);
    let mut text = String::new();
    let mut usage = None;
    let mut finish = None;
    for (_, data) in &events {
        if data == "[DONE]" {
            continue;
        }
        let chunk: serde_json::Value = serde_json::from_str(data).unwrap();
        let choices = chunk["choices"].as_array().unwrap();
        if choices.is_empty() {
            usage = Some(chunk["usage"].clone());
            continue;
        }
        if let Some(content) = choices[0]["delta"]["content"].as_str() {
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
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn engine_backend_nonstream_uses_the_same_usage() {
    let (backend, _runs) = scripted(&["Hello ", "world"]);
    wait_until(|| backend.health() == Health::Ready).await;

    let app = app_with(backend);
    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"engine-mock","messages":[{"role":"user","content":"Hello world"}]}"#,
    )
    .await;

    assert_eq!(sent.status, StatusCode::OK);
    let json = sent.json();
    assert_eq!(json["choices"][0]["message"]["content"], "Hello world");
    assert_eq!(json["choices"][0]["finish_reason"], "stop");
    assert_eq!(json["usage"]["total_tokens"], 4);
}

#[tokio::test]
async fn load_failure_marks_the_engine_dead() {
    let backend = EngineBackend::spawn(
        || Err::<ScriptedEngine, _>(BackendError::Internal("checkpoint missing".into())),
        vec!["engine-mock".to_string()],
    );
    wait_until(|| backend.health() == Health::EngineDead).await;

    let request = GenerateRequest {
        model: "engine-mock".to_string(),
        messages: vec![Message::new(Role::User, "Hi")],
        max_tokens: 4,
        cancel: CancelToken::new(),
        ..GenerateRequest::default()
    };
    let err = match backend.stream(request) {
        Err(err) => err,
        Ok(_) => panic!("dead engine must not start a stream"),
    };
    assert!(
        matches!(&err, BackendError::Internal(message) if message.contains("engine_dead")),
        "got {err:?}"
    );
}

#[tokio::test]
async fn requests_queue_while_the_engine_loads() {
    let (release, wait) = std::sync::mpsc::channel::<()>();
    let backend = EngineBackend::spawn(
        move || {
            wait.recv().expect("release signal");
            Ok(ScriptedEngine {
                chunks: vec!["loaded".to_string()],
                runs: Arc::new(AtomicU32::new(0)),
            })
        },
        vec!["engine-mock".to_string()],
    );
    assert_eq!(backend.health(), Health::ModelUnloaded);

    let request = GenerateRequest {
        model: "engine-mock".to_string(),
        messages: vec![Message::new(Role::User, "Hi")],
        max_tokens: 4,
        cancel: CancelToken::new(),
        ..GenerateRequest::default()
    };
    let queued = backend.stream(request).expect("queued while loading");
    drop(queued);

    release.send(()).expect("release loader");
    wait_until(|| backend.health() == Health::Ready).await;
}

struct EndlessEngine {
    stopped: Arc<AtomicBool>,
}

impl Engine for EndlessEngine {
    fn run(
        &mut self,
        _request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        loop {
            if !emit(Delta::Text("x".to_string())) {
                self.stopped.store(true, Ordering::SeqCst);
                return Ok(());
            }
        }
    }
}

#[tokio::test]
async fn client_disconnect_stops_the_engine_thread() {
    let stopped = Arc::new(AtomicBool::new(false));
    let engine_stopped = Arc::clone(&stopped);
    let backend = EngineBackend::spawn(
        move || {
            Ok(EndlessEngine {
                stopped: engine_stopped,
            })
        },
        vec!["engine-mock".to_string()],
    );
    wait_until(|| backend.health() == Health::Ready).await;
    let app = app_with(backend);

    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"engine-mock","messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
        ))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let mut body = response.into_body();
    let frame = body.frame().await.expect("first frame").expect("frame");
    assert!(frame.into_data().unwrap().starts_with(b"data: "));
    drop(body);

    wait_until(|| stopped.load(Ordering::SeqCst)).await;
}

struct CountingEngine {
    emitted: Arc<AtomicU32>,
    stopped: Arc<AtomicBool>,
}

impl Engine for CountingEngine {
    fn run(
        &mut self,
        _request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        loop {
            if !emit(Delta::Text("x".to_string())) {
                self.stopped.store(true, Ordering::SeqCst);
                return Ok(());
            }
            self.emitted.fetch_add(1, Ordering::SeqCst);
        }
    }
}

#[tokio::test]
async fn a_slow_consumer_does_not_stall_the_engine_and_cancel_still_stops_it() {
    let emitted = Arc::new(AtomicU32::new(0));
    let stopped = Arc::new(AtomicBool::new(false));
    let (e, s) = (Arc::clone(&emitted), Arc::clone(&stopped));
    let backend = EngineBackend::spawn(
        move || {
            Ok(CountingEngine {
                emitted: e,
                stopped: s,
            })
        },
        vec!["engine-mock".to_string()],
    );
    wait_until(|| backend.health() == Health::Ready).await;
    let cancel = CancelToken::new();
    let request = GenerateRequest {
        cancel: cancel.clone(),
        ..GenerateRequest::default()
    };
    let stream = backend.stream(request).expect("stream");

    wait_until(|| emitted.load(Ordering::SeqCst) >= 64).await;
    assert!(!stopped.load(Ordering::SeqCst));

    cancel.cancel();
    drop(stream);
    wait_until(|| stopped.load(Ordering::SeqCst)).await;
}

#[cfg(feature = "mlx")]
#[test]
fn tokenizer_prompt_construction_needs_no_checkpoint() {
    let path = std::env::var_os("TACHYON_TOKENIZER")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| tachyon_model::default_checkpoint_dir().join("tokenizer.json"));
    if !path.is_file() {
        eprintln!("qwen4 tokenizer absent, skipped");
        return;
    }

    let tokenizer =
        tachyon_model::tokenizer::Tokenizer::from_file(&path).expect("load tokenizer.json");
    let ids = tachyon_engine::decode::prompt_ids(&tokenizer, "Hello world");
    assert!(!ids.is_empty());
    assert_eq!(
        tokenizer.decode(&ids),
        tachyon_model::tokenizer::render_chat_prompt("Hello world")
    );
}
