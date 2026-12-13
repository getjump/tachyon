//! Engine-backed backend: fake engine trait, streaming, cancellation, load
//! failure, and tokenizer-only construction. No checkpoint is ever loaded.

#![allow(dead_code)]

mod common;

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use http_body_util::BodyExt;
use tachyon_serve::{
    AppState, Backend, BackendError, CancelToken, Delta, Engine, EngineBackend, EngineRequest,
    FinishReason, GenerateRequest, Health, Message, Role, ServerConfig, Usage,
    crash::RestartPolicy,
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
                chunks: chunks.clone(),
                runs: engine_runs.clone(),
            })
        },
        vec!["engine-mock".to_string()],
    );
    (backend, runs)
}

/// Polls until `condition` holds. A wall-clock deadline, not a count of
/// sleeps: on a loaded CI runner the engine thread can be scheduled late, and
/// a condition that never holds still fails, only later.
async fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while tokio::time::Instant::now() < deadline {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    assert!(condition(), "condition was not met within 10 s");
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
    let dir = crash_dir("load-failure");
    let _ = std::fs::remove_dir_all(&dir);
    let loads = Arc::new(AtomicU32::new(0));
    let factory_loads = Arc::clone(&loads);
    let backend = EngineBackend::spawn(
        move || {
            factory_loads.fetch_add(1, Ordering::SeqCst);
            Err::<ScriptedEngine, _>(BackendError::Internal("checkpoint missing".into()))
        },
        vec!["engine-mock".to_string()],
    )
    .with_restart_policy(fast_restarts(3))
    .with_crash_dir(dir.clone());
    wait_until(|| backend.health() == Health::EngineDead).await;
    // A checkpoint that never loaded is a setup error: one attempt, no
    // crash bundle, and /ready points at the log without the error text.
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(!dir.join("latest.json").exists());
    let detail = backend.health_detail().expect("the reason");
    assert!(!detail.contains("checkpoint missing"), "{detail}");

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
        matches!(&err, BackendError::Unavailable(message) if message.contains("engine_dead")),
        "got {err:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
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
                stopped: engine_stopped.clone(),
            })
        },
        vec!["engine-mock".to_string()],
    );
    wait_until(|| backend.health() == Health::Ready).await;
    let app = app_with(backend);

    let request = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("host", "127.0.0.1:9000")
        .header(header::CONTENT_TYPE, "application/json")
        .body(Body::from(
            r#"{"model":"engine-mock","messages":[{"role":"user","content":"Hi"}],"stream":true}"#,
        ))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let mut body = response.into_body();
    // The first frame (the assistant role) is written before the engine
    // thread takes the request. A client gone by then is dropped from the
    // queue without a run (a_request_cancelled_while_queued_never_runs), so
    // `stopped` would never be set: leave only once the engine has emitted.
    let role = body.frame().await.expect("role frame").expect("frame");
    assert!(role.into_data().unwrap().starts_with(b"data: "));
    let emitted = body.frame().await.expect("engine frame").expect("frame");
    let emitted = String::from_utf8(emitted.into_data().unwrap().to_vec()).unwrap();
    assert!(emitted.contains(r#""content":"x"#), "{emitted}");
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
            // Slower than the new 4096-delta sink cap: the test cancels long
            // before backpressure would, so it keeps testing cancel, not the cap.
            std::thread::sleep(std::time::Duration::from_micros(250));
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
                emitted: e.clone(),
                stopped: s.clone(),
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

struct PanickingEngine;

impl Engine for PanickingEngine {
    fn run(
        &mut self,
        _request: EngineRequest,
        _emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        panic!("kernel exploded");
    }
}

fn hi(cancel: CancelToken) -> GenerateRequest {
    GenerateRequest {
        model: "engine-mock".to_string(),
        messages: vec![Message::new(Role::User, "Hi")],
        max_tokens: 4,
        cancel,
        ..GenerateRequest::default()
    }
}

fn crash_dir(tag: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("tachyon-engine-crash-{tag}-{}", std::process::id()))
}

fn fast_restarts(max_failures: u32) -> RestartPolicy {
    RestartPolicy {
        max_failures,
        window: Duration::from_secs(60),
        backoff: Duration::from_millis(2),
        max_backoff: Duration::from_millis(8),
    }
}

/// Panics on the first load's generation, then serves; proves the reload
/// built a new engine rather than reusing the crashed one.
struct PanicOnceEngine {
    load: u32,
}

impl Engine for PanicOnceEngine {
    fn run(
        &mut self,
        _request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        if self.load == 1 {
            panic!("kernel exploded");
        }
        let _ = emit(Delta::Done {
            finish_reason: FinishReason::Stop,
            usage: Usage::new(1, 0),
        });
        Ok(())
    }
}

#[tokio::test]
async fn a_panic_reloads_the_engine_and_writes_a_crash_bundle() {
    use futures_util::StreamExt;
    let dir = crash_dir("reload");
    let _ = std::fs::remove_dir_all(&dir);
    let loads = Arc::new(AtomicU32::new(0));
    let factory_loads = Arc::clone(&loads);
    let backend = EngineBackend::spawn(
        move || {
            let load = factory_loads.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(PanicOnceEngine { load })
        },
        vec!["engine-mock".to_string()],
    )
    .with_restart_policy(fast_restarts(3))
    .with_crash_dir(dir.clone());
    wait_until(|| backend.health() == Health::Ready).await;

    let mut request = hi(CancelToken::new());
    request.messages = vec![Message::new(Role::User, "SECRET_PROMPT_DO_NOT_BUNDLE")];
    let mut crashed = backend.stream(request).expect("stream");
    let error = crashed.next().await.expect("an error item");
    assert!(
        matches!(&error, Err(BackendError::Unavailable(m)) if m.contains("kernel exploded")),
        "got {error:?}"
    );

    wait_until(|| backend.health() == Health::Ready && loads.load(Ordering::SeqCst) >= 2).await;
    let mut reloaded = backend
        .stream(hi(CancelToken::new()))
        .expect("stream after reload");
    assert!(
        matches!(reloaded.next().await, Some(Ok(Delta::Done { .. }))),
        "the reloaded engine must serve"
    );

    let text = std::fs::read_to_string(dir.join("latest.json")).expect("crash bundle");
    assert!(!text.contains("SECRET_PROMPT_DO_NOT_BUNDLE"), "{text}");
    let bundle: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(bundle["model_id"], "engine-mock");
    assert_eq!(bundle["backend"], "engine");
    assert!(
        bundle["panic"]
            .as_str()
            .unwrap()
            .contains("kernel exploded"),
        "{bundle}"
    );
    assert_eq!(bundle["settings"]["restart_max_failures"], "3");
    assert!(
        bundle["log"]
            .as_array()
            .unwrap()
            .iter()
            .any(|l| l.as_str().unwrap().contains("panicked")),
        "{bundle}"
    );
    // The engine's own status lines reach the bundle, not only panic notes.
    tachyon_serve::crash::log(format_args!("tachyon: marker line for the ring"));
    assert!(
        tachyon_serve::crash::EngineLog::default()
            .tail()
            .iter()
            .any(|l| l.contains("marker line for the ring"))
    );
    let files = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .collect::<Vec<_>>();
    assert!(
        files.iter().all(|n| !n.contains(".tmp.")),
        "temp file left behind: {files:?}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_engine_stays_down_after_the_crash_limit_and_ready_says_why() {
    use futures_util::StreamExt;
    let dir = crash_dir("stays-down");
    let _ = std::fs::remove_dir_all(&dir);
    let backend = EngineBackend::spawn(|| Ok(PanickingEngine), vec!["engine-mock".into()])
        .with_restart_policy(fast_restarts(2))
        .with_crash_dir(dir.clone());
    wait_until(|| backend.health() == Health::Ready).await;

    for _ in 0..2 {
        wait_until(|| backend.health() == Health::Ready).await;
        let mut stream = backend.stream(hi(CancelToken::new())).expect("stream");
        let error = stream.next().await.expect("an error item");
        assert!(
            matches!(&error, Err(BackendError::Unavailable(m)) if m.contains("kernel exploded")),
            "got {error:?}"
        );
    }
    wait_until(|| backend.health() == Health::EngineDead).await;
    let detail = backend.health_detail().expect("the reason");
    assert!(detail.contains("gave up"), "{detail}");
    // /ready is open without a key: no panic text, no path.
    assert!(!detail.contains("kernel exploded"), "{detail}");
    assert!(!detail.contains(dir.to_str().unwrap()), "{detail}");
    assert!(detail.contains("crash-"), "{detail}");
    assert!(
        backend
            .stream(hi(CancelToken::new()))
            .is_err_and(|e| matches!(e, BackendError::Unavailable(_)))
    );
    assert!(dir.join("latest.json").is_file());

    let app = app_with(backend);
    let ready = common::get(&app, "/ready").await;
    assert_eq!(ready.status, StatusCode::SERVICE_UNAVAILABLE);
    let body = ready.json();
    assert_eq!(body["reason"], "engine_dead");
    assert!(
        body["detail"].as_str().unwrap().contains("gave up"),
        "{body}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// Blocks each run until released, so tests control what is running.
struct GatedEngine {
    gate: Arc<Mutex<std::sync::mpsc::Receiver<()>>>,
    runs: Arc<AtomicU32>,
}

impl Engine for GatedEngine {
    fn run(
        &mut self,
        _request: EngineRequest,
        emit: &mut dyn FnMut(Delta) -> bool,
    ) -> Result<(), BackendError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        let _ = self.gate.lock().unwrap().recv();
        let _ = emit(Delta::Done {
            finish_reason: FinishReason::Stop,
            usage: Usage::new(1, 0),
        });
        Ok(())
    }
}

fn gated() -> (EngineBackend, std::sync::mpsc::Sender<()>, Arc<AtomicU32>) {
    let (release, gate) = std::sync::mpsc::channel();
    let gate = Arc::new(Mutex::new(gate));
    let runs = Arc::new(AtomicU32::new(0));
    let engine_runs = Arc::clone(&runs);
    let backend = EngineBackend::spawn(
        move || {
            Ok(GatedEngine {
                gate: gate.clone(),
                runs: engine_runs.clone(),
            })
        },
        vec!["engine-mock".into()],
    );
    (backend, release, runs)
}

#[tokio::test]
async fn a_full_queue_refuses_new_requests() {
    let (backend, release, runs) = gated();
    let backend = backend.with_queue_limit(1);
    let running = backend.stream(hi(CancelToken::new())).expect("first runs");
    wait_until(|| runs.load(Ordering::SeqCst) == 1).await;
    let waiting = backend
        .stream(hi(CancelToken::new()))
        .expect("second waits");
    assert_eq!(backend.metrics().queue_depth, 1);
    match backend.stream(hi(CancelToken::new())) {
        Err(BackendError::Overloaded(m)) => assert!(m.contains("queue limit 1"), "{m}"),
        Err(other) => panic!("expected Overloaded, got {other:?}"),
        Ok(_) => panic!("expected Overloaded, got a stream"),
    }
    release.send(()).unwrap();
    wait_until(|| runs.load(Ordering::SeqCst) == 2).await;
    assert_eq!(backend.metrics().queue_depth, 0);
    release.send(()).unwrap();
    drop((running, waiting));
}

#[tokio::test]
async fn a_request_cancelled_while_queued_never_runs() {
    let (backend, release, runs) = gated();
    let running = backend.stream(hi(CancelToken::new())).expect("first runs");
    wait_until(|| runs.load(Ordering::SeqCst) == 1).await;
    let cancel = CancelToken::new();
    let left = backend.stream(hi(cancel.clone())).expect("queued");
    let kept = backend.stream(hi(CancelToken::new())).expect("queued");
    cancel.cancel();
    drop(left);
    release.send(()).unwrap();
    wait_until(|| runs.load(Ordering::SeqCst) == 2).await;
    release.send(()).unwrap();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(runs.load(Ordering::SeqCst), 2, "the cancelled request ran");
    assert_eq!(backend.metrics().queue_depth, 0);
    drop((running, kept));
}

#[tokio::test]
async fn overloaded_is_a_429_with_retry_after() {
    let (backend, release, runs) = gated();
    let backend = backend.with_queue_limit(1);
    let running = backend.stream(hi(CancelToken::new())).expect("first runs");
    wait_until(|| runs.load(Ordering::SeqCst) == 1).await;
    let waiting = backend
        .stream(hi(CancelToken::new()))
        .expect("second waits");

    let app = app_with(backend);
    let sent = common::post(
        &app,
        "/v1/chat/completions",
        r#"{"model":"engine-mock","messages":[{"role":"user","content":"Hi"}]}"#,
    )
    .await;
    assert_eq!(sent.status, StatusCode::TOO_MANY_REQUESTS);
    assert!(sent.headers.contains_key(header::RETRY_AFTER));
    assert_eq!(sent.json()["error"]["code"], "engine_overloaded");
    release.send(()).unwrap();
    release.send(()).unwrap();
    drop((running, waiting));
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
