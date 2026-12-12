//! The Ollama API subset that chat clients and editors use, served over the
//! chat pipeline: `POST /api/chat`, `POST /api/generate`, `GET /api/tags`,
//! `POST /api/show`, `GET /api/ps` and `GET /api/version`.
//!
//! Requests are lowered to an OpenAI chat request and validated by
//! [`crate::chat`]; streams are newline-delimited JSON as Ollama sends them.
//! Reasoning goes to `thinking`, tool calls arrive whole with their
//! arguments as a JSON object. The model is loaded when the server starts,
//! so `keep_alive` is accepted and ignored, and an empty request answers
//! `done_reason: "load"` at once. Images, `raw` and `suffix` are refused.

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::backend::{FinishReason, Health, Usage};
use crate::chat::{ChatCompletionRequest, Out, prefix_use, single_choice};
use crate::error::ApiError;
use crate::server::{AppState, ReasoningOutput, parse_body};

/// The Ollama version reported to clients that check for features.
pub const VERSION: &str = "0.12.0";

pub fn routes() -> Router<AppState> {
    Router::new()
        .route("/", get(|| async { "tachyon is running" }))
        .route(
            "/api/version",
            get(|| async { Json(json!({ "version": VERSION })) }),
        )
        .route("/api/tags", get(tags))
        .route("/api/ps", get(ps))
        .route("/api/show", post(show))
        .route("/api/chat", post(chat))
        .route("/api/generate", post(generate))
}

/// Ollama's error body: `{"error": "..."}`.
pub(crate) fn error(err: ApiError) -> Response {
    (err.status, Json(json!({ "error": err.message }))).into_response()
}

fn bad(message: impl Into<String>) -> ApiError {
    ApiError::invalid_request(message, "")
}

/// RFC 3339 UTC time with nanoseconds, as Ollama writes `created_at`.
fn rfc3339(t: SystemTime) -> String {
    let d = t.duration_since(UNIX_EPOCH).unwrap_or_default();
    let secs = d.as_secs() as i64;
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:09}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60,
        d.subsec_nanos()
    )
}

fn now() -> String {
    rfc3339(SystemTime::now())
}

/// The served id for a client's model name: clients that add Ollama's
/// default `:latest` tag get the id without it.
fn resolve(state: &AppState, name: &str) -> Result<String, ApiError> {
    let models = state.backend.models();
    let name = name.trim();
    if models.iter().any(|m| m == name) {
        return Ok(name.to_string());
    }
    if let Some(base) = name.strip_suffix(":latest")
        && models.iter().any(|m| m == base)
    {
        return Ok(base.to_string());
    }
    Err(ApiError::model_not_found(name))
}

fn details() -> Value {
    json!({
        "parent_model": "",
        "format": "",
        "family": "",
        "families": [],
        "parameter_size": "",
        "quantization_level": ""
    })
}

async fn tags(State(state): State<AppState>) -> Json<Value> {
    let modified = rfc3339(UNIX_EPOCH + std::time::Duration::from_secs(state.created_at()));
    let models: Vec<Value> = state
        .backend
        .models()
        .into_iter()
        .map(|id| {
            json!({ "name": id, "model": id, "modified_at": modified, "size": 0, "digest": "", "details": details() })
        })
        .collect();
    Json(json!({ "models": models }))
}

/// Loaded models: all of them while the engine is ready, none otherwise.
async fn ps(State(state): State<AppState>) -> Json<Value> {
    if state.backend.health() != Health::Ready {
        return Json(json!({ "models": [] }));
    }
    // The model stays loaded for the life of the server.
    let expires = rfc3339(SystemTime::now() + std::time::Duration::from_secs(10 * 365 * 86_400));
    let models: Vec<Value> = state
        .backend
        .models()
        .into_iter()
        .map(|id| {
            json!({ "name": id, "model": id, "size": 0, "digest": "", "details": details(), "expires_at": expires, "size_vram": 0 })
        })
        .collect();
    Json(json!({ "models": models }))
}

#[derive(Deserialize)]
struct ShowIn {
    #[serde(default)]
    model: String,
    #[serde(default)]
    name: String,
}

async fn show(State(state): State<AppState>, body: Bytes) -> Response {
    let req: ShowIn = match parse_body(&body, state.config.max_body_bytes) {
        Ok(r) => r,
        Err(e) => return error(e),
    };
    let name = if req.model.is_empty() {
        req.name
    } else {
        req.model
    };
    match resolve(&state, &name) {
        Ok(_) => Json(json!({
            "license": "",
            "modelfile": "",
            "parameters": "",
            "template": "",
            "details": details(),
            "model_info": {},
            "capabilities": ["completion", "tools", "thinking"],
            "modified_at": now(),
        }))
        .into_response(),
        Err(e) => error(e),
    }
}

#[derive(Deserialize)]
struct MessageIn {
    role: String,
    #[serde(default)]
    content: String,
    #[serde(default)]
    images: Option<Vec<Value>>,
    #[serde(default)]
    tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    thinking: Option<String>,
}

#[derive(Deserialize)]
struct ChatIn {
    #[serde(default)]
    model: String,
    #[serde(default)]
    messages: Vec<MessageIn>,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    options: Option<Map<String, Value>>,
    #[serde(default)]
    think: Option<Value>,
}

#[derive(Deserialize)]
struct GenerateIn {
    #[serde(default)]
    model: String,
    #[serde(default)]
    prompt: String,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    suffix: Option<String>,
    #[serde(default)]
    images: Option<Vec<Value>>,
    #[serde(default)]
    raw: Option<bool>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    format: Option<Value>,
    #[serde(default)]
    options: Option<Map<String, Value>>,
    #[serde(default)]
    think: Option<Value>,
}

/// Sampling options, `format` and `think` as the OpenAI chat fields.
fn lower_common(
    out: &mut Map<String, Value>,
    format: Option<Value>,
    options: Option<Map<String, Value>>,
    think: Option<Value>,
) -> Result<(), ApiError> {
    match format {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) if s.is_empty() => {}
        Some(Value::String(s)) if s == "json" => {
            out.insert("response_format".into(), json!({ "type": "json_object" }));
        }
        Some(schema @ Value::Object(_)) => {
            out.insert(
                "response_format".into(),
                json!({ "type": "json_schema", "json_schema": { "name": "response", "schema": schema } }),
            );
        }
        Some(other) => {
            return Err(bad(format!(
                "format must be \"json\" or a JSON schema, got {other}"
            )));
        }
    }
    let opts = options.unwrap_or_default();
    for (from, to) in [
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("min_p", "min_p"),
        ("seed", "seed"),
        ("presence_penalty", "presence_penalty"),
        ("frequency_penalty", "frequency_penalty"),
        ("repeat_penalty", "repetition_penalty"),
        ("stop", "stop"),
    ] {
        if let Some(v) = opts.get(from).filter(|v| !v.is_null()) {
            out.insert(to.into(), v.clone());
        }
    }
    // Ollama's -1 (until a stop) and -2 (fill the context) leave the server
    // default in place.
    if let Some(n) = opts
        .get("num_predict")
        .and_then(Value::as_i64)
        .filter(|n| *n > 0)
    {
        out.insert("max_tokens".into(), json!(n));
    }
    match think {
        None | Some(Value::Null) => {}
        Some(Value::Bool(on)) => {
            out.insert("enable_thinking".into(), json!(on));
        }
        Some(Value::String(level)) => {
            out.insert("reasoning_effort".into(), json!(level));
        }
        Some(other) => {
            return Err(bad(format!(
                "think must be a boolean or a level, got {other}"
            )));
        }
    }
    Ok(())
}

/// An Ollama chat request as the OpenAI request [`crate::chat`] validates.
fn lower_chat(model: String, req: ChatIn) -> Result<ChatCompletionRequest, ApiError> {
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    let mut messages = Vec::with_capacity(req.messages.len());
    // Ollama carries no call ids: number them, and give each tool result the
    // id of the next unanswered call.
    let mut open_calls: std::collections::VecDeque<String> = Default::default();
    let mut next_id = 0usize;
    for m in req.messages {
        if m.images.as_ref().is_some_and(|i| !i.is_empty()) {
            return Err(bad(
                "images are not supported: the served model reads text only",
            ));
        }
        let mut msg = Map::new();
        msg.insert("role".into(), json!(m.role));
        msg.insert("content".into(), json!(m.content));
        if let Some(t) = m.thinking.filter(|t| !t.is_empty()) {
            msg.insert("reasoning_content".into(), json!(t));
        }
        if let Some(calls) = m.tool_calls.filter(|c| !c.is_empty()) {
            let calls: Vec<Value> = calls
                .into_iter()
                .map(|c| {
                    let id = format!("call_{next_id}");
                    next_id += 1;
                    open_calls.push_back(id.clone());
                    let f = &c["function"];
                    let args = match &f["arguments"] {
                        Value::String(s) => s.clone(),
                        Value::Null => "{}".to_string(),
                        other => other.to_string(),
                    };
                    json!({ "id": id, "type": "function", "function": { "name": f["name"], "arguments": args } })
                })
                .collect();
            msg.insert("tool_calls".into(), Value::Array(calls));
        }
        if m.role == "tool" {
            let id = open_calls.pop_front().unwrap_or_else(|| {
                next_id += 1;
                format!("call_{}", next_id - 1)
            });
            msg.insert("tool_call_id".into(), json!(id));
        }
        messages.push(Value::Object(msg));
    }
    out.insert("messages".into(), Value::Array(messages));
    if let Some(tools) = req.tools.filter(|t| !t.is_empty()) {
        out.insert("tools".into(), Value::Array(tools));
    }
    lower_common(&mut out, req.format, req.options, req.think)?;
    serde_json::from_value(Value::Object(out)).map_err(|e| bad(e.to_string()))
}

fn lower_generate(model: String, req: GenerateIn) -> Result<ChatCompletionRequest, ApiError> {
    if req.images.as_ref().is_some_and(|i| !i.is_empty()) {
        return Err(bad(
            "images are not supported: the served model reads text only",
        ));
    }
    if req.raw == Some(true) {
        return Err(bad("raw prompts are not supported; use /v1/completions"));
    }
    if req.suffix.as_ref().is_some_and(|s| !s.is_empty()) {
        return Err(bad("suffix (fill in the middle) is not supported"));
    }
    let mut messages = Vec::new();
    if let Some(system) = req.system.filter(|s| !s.is_empty()) {
        messages.push(json!({ "role": "system", "content": system }));
    }
    messages.push(json!({ "role": "user", "content": req.prompt }));
    let mut out = Map::new();
    out.insert("model".into(), json!(model));
    out.insert("messages".into(), Value::Array(messages));
    lower_common(&mut out, req.format, req.options, req.think)?;
    serde_json::from_value(Value::Object(out)).map_err(|e| bad(e.to_string()))
}

fn done_reason(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Length => "length",
        _ => "stop",
    }
}

/// Which body field carries the text: `message` for chat, `response` for
/// generate.
#[derive(Clone, Copy, PartialEq)]
enum Wire {
    Chat,
    Generate,
}

/// Turns the chat output into Ollama objects.
struct Shape {
    wire: Wire,
    model: String,
    started: Instant,
    first: Option<Instant>,
}

impl Shape {
    fn base(&self, done: bool) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("model".into(), json!(self.model));
        m.insert("created_at".into(), json!(now()));
        if done {
            return m;
        }
        m.insert("done".into(), json!(false));
        m
    }

    fn text(&self, content: &str, thinking: &str, calls: Vec<Value>) -> Map<String, Value> {
        let mut m = self.base(false);
        match self.wire {
            Wire::Chat => {
                let mut msg = Map::new();
                msg.insert("role".into(), json!("assistant"));
                msg.insert("content".into(), json!(content));
                if !thinking.is_empty() {
                    msg.insert("thinking".into(), json!(thinking));
                }
                if !calls.is_empty() {
                    msg.insert("tool_calls".into(), Value::Array(calls));
                }
                m.insert("message".into(), Value::Object(msg));
            }
            Wire::Generate => {
                m.insert("response".into(), json!(content));
                if !thinking.is_empty() {
                    m.insert("thinking".into(), json!(thinking));
                }
            }
        }
        m
    }

    fn call(name: String, arguments: &str) -> Value {
        let args: Value = serde_json::from_str(arguments).unwrap_or_else(|_| json!(arguments));
        json!({ "function": { "name": name, "arguments": args } })
    }

    /// The closing fields: reason, counts and durations in nanoseconds.
    fn done(&self, mut m: Map<String, Value>, reason: &str, usage: Usage) -> Map<String, Value> {
        let end = Instant::now();
        let first = self.first.unwrap_or(end);
        let ns = |d: std::time::Duration| d.as_nanos() as u64;
        m.insert("done".into(), json!(true));
        m.insert("done_reason".into(), json!(reason));
        m.insert("total_duration".into(), json!(ns(end - self.started)));
        m.insert("load_duration".into(), json!(0));
        m.insert("prompt_eval_count".into(), json!(usage.input_tokens));
        m.insert(
            "prompt_eval_duration".into(),
            json!(ns(first - self.started)),
        );
        m.insert("eval_count".into(), json!(usage.output_tokens));
        m.insert("eval_duration".into(), json!(ns(end - first)));
        m
    }
}

fn line(m: Map<String, Value>) -> Bytes {
    let mut v = serde_json::to_vec(&Value::Object(m)).unwrap_or_default();
    v.push(b'\n');
    Bytes::from(v)
}

/// The answer to a request with nothing to generate: Ollama loads the model
/// and reports it.
fn load_reply(wire: Wire, model: String) -> Response {
    let shape = Shape {
        wire,
        model,
        started: Instant::now(),
        first: None,
    };
    let mut m = shape.text("", "", Vec::new());
    m.insert("done".into(), json!(true));
    m.insert("done_reason".into(), json!("load"));
    Json(Value::Object(m)).into_response()
}

async fn run(
    state: AppState,
    headers: HeaderMap,
    wire: Wire,
    raw: ChatCompletionRequest,
    stream: bool,
) -> Response {
    let started = Instant::now();
    let (model, mut out) =
        match single_choice(&state, raw, prefix_use(&headers), ReasoningOutput::Field) {
            Ok(r) => r,
            Err(e) => return error(e),
        };
    let mut shape = Shape {
        wire,
        model,
        started,
        first: None,
    };
    if stream {
        let body = async_stream(move |tx| async move {
            while let Some(item) = out.next().await {
                let piece = match item {
                    Ok(p) => p,
                    Err(e) => {
                        let mut m = shape.base(true);
                        m.insert("error".into(), json!(e.message));
                        let _ = tx.send(line(m)).await;
                        return;
                    }
                };
                shape.first.get_or_insert_with(Instant::now);
                let m = match piece {
                    Out::Content(t) => shape.text(&t, "", Vec::new()),
                    Out::Reasoning(t) => shape.text("", &t, Vec::new()),
                    Out::Tool { name, arguments } if wire == Wire::Chat => {
                        shape.text("", "", vec![Shape::call(name, &arguments)])
                    }
                    Out::Tool { .. } => continue,
                    Out::Finish(reason, usage) => {
                        let m =
                            shape.done(shape.text("", "", Vec::new()), done_reason(reason), usage);
                        let _ = tx.send(line(m)).await;
                        return;
                    }
                };
                if tx.send(line(m)).await.is_err() {
                    return;
                }
            }
        });
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/x-ndjson")
            .header(header::CACHE_CONTROL, "no-cache")
            .body(body)
            .expect("static NDJSON response is valid");
    }
    let (mut content, mut thinking, mut calls) = (String::new(), String::new(), Vec::new());
    while let Some(item) = out.next().await {
        match item {
            Err(e) => return error(e),
            Ok(piece) => {
                shape.first.get_or_insert_with(Instant::now);
                match piece {
                    Out::Content(t) => content.push_str(&t),
                    Out::Reasoning(t) => thinking.push_str(&t),
                    Out::Tool { name, arguments } => calls.push(Shape::call(name, &arguments)),
                    Out::Finish(reason, usage) => {
                        if wire == Wire::Generate {
                            calls.clear();
                        }
                        let m = shape.done(
                            shape.text(&content, &thinking, calls),
                            done_reason(reason),
                            usage,
                        );
                        return Json(Value::Object(m)).into_response();
                    }
                }
            }
        }
    }
    error(ApiError::server_error(
        "engine stream ended without a terminal event",
    ))
}

/// A body fed by a task through a channel; the task stops when the client
/// goes away and the channel closes.
fn async_stream<F, Fut>(produce: F) -> Body
where
    F: FnOnce(tokio::sync::mpsc::Sender<Bytes>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel::<Bytes>(16);
    tokio::spawn(produce(tx));
    let stream =
        tokio_stream::wrappers::ReceiverStream::new(rx).map(Ok::<_, std::convert::Infallible>);
    Body::from_stream(stream)
}

async fn chat(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let req: ChatIn = match parse_body(&body, state.config.max_body_bytes) {
        Ok(r) => r,
        Err(e) => return error(e),
    };
    let model = match resolve(&state, &req.model) {
        Ok(m) => m,
        Err(e) => return error(e),
    };
    if req.messages.is_empty() {
        return load_reply(Wire::Chat, model);
    }
    let stream = req.stream.unwrap_or(true);
    match lower_chat(model, req) {
        Ok(raw) => run(state, headers, Wire::Chat, raw, stream).await,
        Err(e) => error(e),
    }
}

async fn generate(State(state): State<AppState>, headers: HeaderMap, body: Bytes) -> Response {
    let req: GenerateIn = match parse_body(&body, state.config.max_body_bytes) {
        Ok(r) => r,
        Err(e) => return error(e),
    };
    let model = match resolve(&state, &req.model) {
        Ok(m) => m,
        Err(e) => return error(e),
    };
    if req.prompt.is_empty() && req.system.as_deref().unwrap_or("").is_empty() {
        return load_reply(Wire::Generate, model);
    }
    let stream = req.stream.unwrap_or(true);
    match lower_generate(model, req) {
        Ok(raw) => run(state, headers, Wire::Generate, raw, stream).await,
        Err(e) => error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_rfc3339() {
        // 500 ns: Windows keeps SystemTime in 100 ns ticks.
        let t = UNIX_EPOCH + std::time::Duration::new(1_797_000_000, 500);
        assert_eq!(rfc3339(t), "2026-12-11T14:40:00.000000500Z");
        assert_eq!(rfc3339(UNIX_EPOCH), "1970-01-01T00:00:00.000000000Z");
        let leap = UNIX_EPOCH + std::time::Duration::from_secs(951_782_400);
        assert_eq!(&rfc3339(leap)[..10], "2000-02-29");
    }

    #[test]
    fn lowers_options_think_format_and_tool_ids() {
        let req: ChatIn = serde_json::from_value(json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get", "arguments": {"city": "Oslo"}}}]},
                {"role": "tool", "content": "cold"}
            ],
            "options": {"temperature": 0.2, "num_predict": 64, "repeat_penalty": 1.1, "num_ctx": 8192},
            "format": "json",
            "think": false
        }))
        .unwrap();
        let raw = lower_chat("m".into(), req).unwrap();
        assert_eq!(raw.max_tokens, Some(64));
        assert_eq!(raw.temperature, Some(0.2));
        assert_eq!(raw.repetition_penalty, Some(1.1));
        assert_eq!(raw.enable_thinking, Some(false));
        assert_eq!(raw.response_format, Some(json!({"type": "json_object"})));
        let calls = raw.messages[1].tool_calls.as_ref().unwrap();
        assert_eq!(calls[0]["id"], "call_0");
        assert_eq!(calls[0]["function"]["arguments"], "{\"city\":\"Oslo\"}");
        assert_eq!(raw.messages[2].tool_call_id.as_deref(), Some("call_0"));
    }

    #[test]
    fn refuses_what_it_cannot_serve() {
        let img: ChatIn = serde_json::from_value(json!({"model": "m", "messages": [{"role": "user", "content": "x", "images": ["aGk="]}]})).unwrap();
        assert!(lower_chat("m".into(), img).is_err());
        let raw: GenerateIn =
            serde_json::from_value(json!({"model": "m", "prompt": "x", "raw": true})).unwrap();
        assert!(lower_generate("m".into(), raw).is_err());
        let unlimited: GenerateIn = serde_json::from_value(
            json!({"model": "m", "prompt": "x", "options": {"num_predict": -1}}),
        )
        .unwrap();
        assert_eq!(
            lower_generate("m".into(), unlimited).unwrap().max_tokens,
            None
        );
    }
}
