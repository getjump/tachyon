//! `POST /v1/responses` — OpenAI Responses API, streaming and not.

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use std::collections::VecDeque;

use crate::backend::{
    CancelOnDrop, CancelToken, Delta, FinishReason, GenerateRequest, Message, Role, Sampling,
    Thinking, Usage,
};
use crate::chat::check_context;
use crate::error::ApiError;
use crate::output::{OutEvent, OutputParser};
use crate::proxy;
use crate::server::{
    AppState, check_max_tokens, check_model, default_max_tokens, parse_body, peek_model,
};
use crate::sse;
use crate::types::{ContentIn, RoleIn, thinking_from_effort};

#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub input: Option<InputIn>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Chat's penalty controls, honoured the same way when sent here.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub reasoning: Option<ReasoningIn>,
    #[serde(default)]
    pub text: Option<Value>,
    #[serde(default)]
    pub previous_response_id: Option<String>,
    #[serde(default)]
    pub store: Option<bool>,
    #[serde(default)]
    pub user: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct ReasoningIn {
    #[serde(default)]
    pub effort: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum InputIn {
    Text(String),
    Items(Vec<InputItem>),
}

#[derive(Debug, Deserialize)]
pub struct InputItem {
    pub role: RoleIn,
    #[serde(default)]
    pub content: Option<ContentIn>,
}

#[derive(Debug)]
struct ValidatedResponse {
    model: String,
    messages: Vec<Message>,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    sampling: Sampling,
    thinking: Option<Thinking>,
    response_format: Option<Value>,
    stream: bool,
}

fn validate(mut req: ResponsesRequest, state: &AppState) -> Result<ValidatedResponse, ApiError> {
    let model = req.model.take().filter(|m| !m.is_empty()).ok_or_else(|| {
        ApiError::invalid_request("you must provide a model parameter", "model")
            .with_code("missing_model")
    })?;
    check_model(state, &model)?;

    if !req.tools.is_empty() {
        return Err(
            ApiError::invalid_request("tools are not supported by this backend", "tools")
                .with_code("tools_not_supported"),
        );
    }
    if req.previous_response_id.is_some() {
        return Err(ApiError::invalid_request(
            "previous_response_id is not supported by this backend",
            "previous_response_id",
        )
        .with_code("unsupported_parameter"));
    }

    let mut messages = Vec::new();
    if let Some(instructions) = req.instructions.take()
        && !instructions.trim().is_empty()
    {
        messages.push(Message {
            role: Role::System,
            content: instructions,
            ..Message::default()
        });
    }

    let input = req.input.take().ok_or_else(|| {
        ApiError::invalid_request("you must provide an input", "input").with_code("missing_input")
    })?;

    match input {
        InputIn::Text(text) => {
            if text.trim().is_empty() {
                return Err(
                    ApiError::invalid_request("input must not be empty", "input")
                        .with_code("empty_input"),
                );
            }
            messages.push(Message {
                role: Role::User,
                content: text,
                ..Message::default()
            });
        }
        InputIn::Items(items) => {
            if items.is_empty() {
                return Err(ApiError::invalid_request(
                    "input must contain at least one item",
                    "input",
                )
                .with_code("empty_input"));
            }
            for (i, item) in items.into_iter().enumerate() {
                let role = item.role.to_role(&format!("input[{i}].role"))?;
                let content = item.content.ok_or_else(|| {
                    ApiError::invalid_request(
                        "input item content is required",
                        format!("input[{i}].content"),
                    )
                    .with_code("missing_content")
                })?;
                let text = content.into_text(&format!("input[{i}].content"))?;
                if text.trim().is_empty() {
                    return Err(ApiError::invalid_request(
                        "input content must not be empty",
                        format!("input[{i}].content"),
                    )
                    .with_code("empty_content"));
                }
                messages.push(Message {
                    role,
                    content: text,
                    ..Message::default()
                });
            }
        }
    }

    let max_output_tokens = req
        .max_output_tokens
        .map(|v| v as usize)
        .unwrap_or_else(|| default_max_tokens(state));
    if max_output_tokens == 0 {
        return Err(ApiError::invalid_request(
            "max_output_tokens must be greater than 0",
            "max_output_tokens",
        )
        .with_code("invalid_max_output_tokens"));
    }
    let max_output_tokens = check_max_tokens(state, max_output_tokens, "max_output_tokens")?;

    let temperature = req.temperature.unwrap_or(1.0);
    if !(0.0..=2.0).contains(&temperature) {
        return Err(ApiError::invalid_request(
            "temperature must be between 0 and 2",
            "temperature",
        )
        .with_code("invalid_temperature"));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&top_p) {
        return Err(
            ApiError::invalid_request("top_p must be between 0 and 1", "top_p")
                .with_code("invalid_top_p"),
        );
    }
    for (name, value) in [
        ("presence_penalty", req.presence_penalty),
        ("frequency_penalty", req.frequency_penalty),
    ] {
        if value.is_some_and(|v| v.is_nan() || !(-2.0..=2.0).contains(&v)) {
            return Err(ApiError::invalid_request(
                format!("{name} must be between -2 and 2"),
                name,
            )
            .with_code(format!("invalid_{name}")));
        }
    }
    check_context(
        state,
        state.backend.count_tokens(&messages),
        max_output_tokens,
        "input",
    )?;

    let thinking = req
        .reasoning
        .take()
        .and_then(|r| r.effort)
        .map(|effort| thinking_from_effort(&effort, "reasoning.effort"))
        .transpose()?
        .filter(|thinking| thinking.enabled);
    // `text.format` is the Responses spelling of a structured-output schema.
    let response_format = req.text.take().and_then(|text| text.get("format").cloned());
    if let Some(format) = &response_format {
        crate::constraint::ResponseFormat::check_wire(format).map_err(|e| {
            ApiError::invalid_request(e, "text.format").with_code("invalid_response_format")
        })?;
    }

    Ok(ValidatedResponse {
        model,
        messages,
        max_output_tokens,
        temperature,
        top_p,
        sampling: Sampling {
            temperature: req.temperature,
            top_p: req.top_p,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            ..Sampling::default()
        },
        thinking,
        response_format,
        stream: req.stream.unwrap_or(false),
    })
}

pub async fn create_response(
    State(state): State<AppState>,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Response {
    match inner(state, headers, uri, body).await {
        Ok(response) => response,
        Err(err) => err.into_response(),
    }
}

async fn inner(
    state: AppState,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Result<Response, ApiError> {
    if let Some(model) = peek_model(&body, state.config.max_body_bytes)?
        && let Some(upstream) = state.upstream_for(&model)
    {
        return proxy::forward(upstream, &uri, &headers, body).await;
    }
    let raw: ResponsesRequest = parse_body(&body, state.config.max_body_bytes)?;
    let validated = validate(raw, &state)?;

    let id = state.ids.next("resp_");
    let item_id = state.ids.next("msg_");
    let created = state.created_at();
    let model = validated.model.clone();
    let cancel = CancelToken::new();
    let request = GenerateRequest {
        model: model.clone(),
        messages: validated.messages,
        max_tokens: validated.max_output_tokens,
        sampling: validated.sampling.clone(),
        stop: Vec::new(),
        thinking: validated.thinking,
        response_format: validated.response_format,
        cancel: cancel.clone(),
        ..GenerateRequest::default()
    };

    if validated.stream {
        let stream = state
            .backend
            .stream(request)
            .map_err(|e| ApiError::from_backend(&e))?;
        let stream = CancelOnDrop::new(stream, cancel);
        Ok(response_sse(
            id,
            item_id,
            created,
            model,
            validated.max_output_tokens,
            validated.temperature,
            validated.top_p,
            stream,
        ))
    } else {
        let stream = state
            .backend
            .stream(request)
            .map_err(|e| ApiError::from_backend(&e))?;
        let collected = sse::collect(stream)
            .await
            .map_err(|e| ApiError::from_backend(&e))?;
        let usage = ResponseUsage::from(collected.usage);
        let text = output_text(&collected.text);
        let output = vec![output_item(
            &item_id,
            "completed",
            vec![output_content(&text)],
        )];
        Ok(Json(response_object(
            id,
            created,
            model,
            "completed",
            output,
            Some(usage),
            Some(validated.max_output_tokens as u32),
            validated.temperature,
            validated.top_p,
        ))
        .into_response())
    }
}

#[derive(Serialize, Clone)]
struct ResponseObject {
    id: String,
    object: &'static str,
    created_at: u64,
    status: &'static str,
    error: Option<Value>,
    incomplete_details: Option<Value>,
    model: String,
    output: Vec<OutputItem>,
    usage: Option<ResponseUsage>,
    max_output_tokens: Option<u32>,
    temperature: f32,
    top_p: f32,
}

#[derive(Serialize, Clone)]
struct OutputItem {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    status: &'static str,
    role: &'static str,
    content: Vec<OutputContent>,
}

#[derive(Serialize, Clone)]
struct OutputContent {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
    annotations: Vec<Value>,
}

#[derive(Serialize, Clone, Copy)]
struct ResponseUsage {
    input_tokens: u32,
    output_tokens: u32,
    total_tokens: u32,
}

impl From<Usage> for ResponseUsage {
    fn from(usage: Usage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            total_tokens: usage.total(),
        }
    }
}

fn output_item(id: &str, status: &'static str, content: Vec<OutputContent>) -> OutputItem {
    OutputItem {
        id: id.to_string(),
        kind: "message",
        status,
        role: "assistant",
        content,
    }
}

fn output_content(text: &str) -> OutputContent {
    OutputContent {
        kind: "output_text",
        text: text.to_string(),
        annotations: Vec::new(),
    }
}

/// The model's answer as `output_text`: the output parser splits the
/// reasoning block off the answer, and this adapter carries no reasoning item,
/// so tags never leak into the text. Responses offers no tools, so call markup
/// stays text.
fn output_text(raw: &str) -> String {
    let mut parser = OutputParser::new(Vec::new(), 0);
    let mut text = String::new();
    for event in parser.push(raw).into_iter().chain(parser.finish()) {
        if let OutEvent::Content(chunk) = event {
            text.push_str(&chunk);
        }
    }
    text
}

#[allow(clippy::too_many_arguments)]
fn response_object(
    id: String,
    created_at: u64,
    model: String,
    status: &'static str,
    output: Vec<OutputItem>,
    usage: Option<ResponseUsage>,
    max_output_tokens: Option<u32>,
    temperature: f32,
    top_p: f32,
) -> ResponseObject {
    ResponseObject {
        id,
        object: "response",
        created_at,
        status,
        error: None,
        incomplete_details: None,
        model,
        output,
        usage,
        max_output_tokens,
        temperature,
        top_p,
    }
}

#[derive(Serialize)]
struct ResponseEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    response: ResponseObject,
}

#[derive(Serialize)]
struct OutputItemEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    output_index: u32,
    item: OutputItem,
}

#[derive(Serialize)]
struct ContentPartEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    item_id: String,
    output_index: u32,
    content_index: u32,
    part: OutputContent,
}

#[derive(Serialize)]
struct TextDeltaEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    item_id: String,
    output_index: u32,
    content_index: u32,
    delta: String,
}

#[derive(Serialize)]
struct TextDoneEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    item_id: String,
    output_index: u32,
    content_index: u32,
    text: String,
}

#[derive(Serialize)]
struct ErrorEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    sequence_number: u32,
    code: &'static str,
    message: String,
    param: Option<String>,
}

struct ResponsesStreamState {
    id: String,
    item_id: String,
    created: u64,
    model: String,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    stream: CancelOnDrop,
    /// Splits the reasoning block from the answer text.
    parser: OutputParser,
    /// Answer deltas parsed but not yet emitted.
    pending: VecDeque<String>,
    /// The terminal event, consumed once `pending` is empty.
    done: Option<(FinishReason, Usage)>,
    phase: u8,
    seq: u32,
    text: String,
    finish_reason: Option<FinishReason>,
    usage: Option<Usage>,
}

impl ResponsesStreamState {
    fn next_seq(&mut self) -> u32 {
        let seq = self.seq;
        self.seq += 1;
        seq
    }

    fn snapshot(
        &self,
        status: &'static str,
        output: Vec<OutputItem>,
        usage: Option<ResponseUsage>,
    ) -> ResponseObject {
        response_object(
            self.id.clone(),
            self.created,
            self.model.clone(),
            status,
            output,
            usage,
            Some(self.max_output_tokens as u32),
            self.temperature,
            self.top_p,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn response_sse(
    id: String,
    item_id: String,
    created: u64,
    model: String,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    stream: CancelOnDrop,
) -> Response {
    let state = ResponsesStreamState {
        id,
        item_id,
        created,
        model,
        max_output_tokens,
        temperature,
        top_p,
        stream,
        parser: OutputParser::new(Vec::new(), 0),
        pending: VecDeque::new(),
        done: None,
        phase: 0,
        seq: 0,
        text: String::new(),
        finish_reason: None,
        usage: None,
    };

    let frames = futures_util::stream::unfold(state, |mut st| async move {
        loop {
            match st.phase {
                0 => {
                    st.phase = 1;
                    let seq = st.next_seq();
                    let response = st.snapshot("in_progress", Vec::new(), None);
                    let event = ResponseEvent {
                        kind: "response.created",
                        sequence_number: seq,
                        response,
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                1 => {
                    st.phase = 2;
                    let seq = st.next_seq();
                    let response = st.snapshot("in_progress", Vec::new(), None);
                    let event = ResponseEvent {
                        kind: "response.in_progress",
                        sequence_number: seq,
                        response,
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                2 => {
                    st.phase = 3;
                    let seq = st.next_seq();
                    let event = OutputItemEvent {
                        kind: "response.output_item.added",
                        sequence_number: seq,
                        output_index: 0,
                        item: output_item(&st.item_id, "in_progress", Vec::new()),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                3 => {
                    st.phase = 4;
                    let seq = st.next_seq();
                    let event = ContentPartEvent {
                        kind: "response.content_part.added",
                        sequence_number: seq,
                        item_id: st.item_id.clone(),
                        output_index: 0,
                        content_index: 0,
                        part: output_content(""),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                4 => {
                    if let Some(text) = st.pending.pop_front() {
                        st.text.push_str(&text);
                        let seq = st.next_seq();
                        let event = TextDeltaEvent {
                            kind: "response.output_text.delta",
                            sequence_number: seq,
                            item_id: st.item_id.clone(),
                            output_index: 0,
                            content_index: 0,
                            delta: text,
                        };
                        return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                    }
                    if let Some((finish_reason, usage)) = st.done.take() {
                        st.finish_reason = Some(finish_reason);
                        st.usage = Some(usage);
                        st.phase = 5;
                        continue;
                    }
                    match st.stream.next().await {
                        Some(Ok(Delta::Logprobs(_))) => {}
                        Some(Ok(Delta::Text(text))) => {
                            for event in st.parser.push(&text) {
                                if let OutEvent::Content(chunk) = event {
                                    st.pending.push_back(chunk);
                                }
                            }
                        }
                        Some(Ok(Delta::Done {
                            finish_reason,
                            usage,
                        })) => {
                            for event in st.parser.finish() {
                                if let OutEvent::Content(chunk) = event {
                                    st.pending.push_back(chunk);
                                }
                            }
                            st.done = Some((finish_reason, usage));
                        }
                        Some(Err(err)) => {
                            st.phase = 9;
                            let api = ApiError::from_backend(&err);
                            let event = ErrorEvent {
                                kind: "error",
                                sequence_number: st.next_seq(),
                                code: "server_error",
                                message: api.message,
                                param: api.param,
                            };
                            return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                        }
                        None => {
                            st.phase = 9;
                            let event = ErrorEvent {
                                kind: "error",
                                sequence_number: st.next_seq(),
                                code: "server_error",
                                message: "engine stream ended without a terminal event".to_string(),
                                param: None,
                            };
                            return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                        }
                    }
                }
                5 => {
                    st.phase = 6;
                    let seq = st.next_seq();
                    let event = TextDoneEvent {
                        kind: "response.output_text.done",
                        sequence_number: seq,
                        item_id: st.item_id.clone(),
                        output_index: 0,
                        content_index: 0,
                        text: st.text.clone(),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                6 => {
                    st.phase = 7;
                    let seq = st.next_seq();
                    let event = ContentPartEvent {
                        kind: "response.content_part.done",
                        sequence_number: seq,
                        item_id: st.item_id.clone(),
                        output_index: 0,
                        content_index: 0,
                        part: output_content(&st.text),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                7 => {
                    st.phase = 8;
                    let seq = st.next_seq();
                    let event = OutputItemEvent {
                        kind: "response.output_item.done",
                        sequence_number: seq,
                        output_index: 0,
                        item: output_item(&st.item_id, "completed", vec![output_content(&st.text)]),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                8 => {
                    st.phase = 9;
                    let seq = st.next_seq();
                    let usage = st.usage.map(ResponseUsage::from);
                    let response = st.snapshot(
                        "completed",
                        vec![output_item(
                            &st.item_id,
                            "completed",
                            vec![output_content(&st.text)],
                        )],
                        usage,
                    );
                    let event = ResponseEvent {
                        kind: "response.completed",
                        sequence_number: seq,
                        response,
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                _ => return None,
            }
        }
    });

    sse::response(frames)
}
