//! `POST /v1/messages` — Anthropic Messages API, streaming and not.

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::backend::{
    Sampling,
    CancelOnDrop, CancelToken, Delta, FinishReason, GenerateRequest, Message, Role, Thinking, Usage,
};
use crate::error::ApiError;
use crate::proxy;
use crate::server::{AppState, check_model, parse_body, peek_model};
use crate::sse;
use crate::types::ContentIn;

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub messages: Vec<AnthropicMessageIn>,
    #[serde(default)]
    pub system: Option<ContentIn>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub metadata: Option<Value>,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default)]
    pub thinking: Option<ThinkingIn>,
}

#[derive(Debug, Deserialize)]
pub struct ThinkingIn {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub budget_tokens: Option<u32>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicMessageIn {
    pub role: AnthropicRole,
    pub content: ContentIn,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicRole {
    User,
    Assistant,
}

#[derive(Debug)]
struct ValidatedMessages {
    model: String,
    messages: Vec<Message>,
    max_tokens: usize,
    sampling: Sampling,
    stop: Vec<String>,
    thinking: Option<Thinking>,
    stream: bool,
}

fn validate(mut req: MessagesRequest, state: &AppState) -> Result<ValidatedMessages, ApiError> {
    let model = req.model.take().filter(|m| !m.is_empty()).ok_or_else(|| {
        ApiError::invalid_request("you must provide a model parameter", "model")
            .with_code("missing_model")
    })?;
    check_model(state, &model)?;

    let max_tokens = req.max_tokens.ok_or_else(|| {
        ApiError::invalid_request("max_tokens is required", "max_tokens")
            .with_code("missing_max_tokens")
    })? as usize;
    if max_tokens == 0 {
        return Err(
            ApiError::invalid_request("max_tokens must be greater than 0", "max_tokens")
                .with_code("invalid_max_tokens"),
        );
    }

    if !req.tools.is_empty() {
        return Err(
            ApiError::invalid_request("tools are not supported by this backend", "tools")
                .with_code("tools_not_supported"),
        );
    }

    if req.messages.is_empty() {
        return Err(ApiError::invalid_request(
            "messages must contain at least one message",
            "messages",
        )
        .with_code("missing_messages"));
    }

    let mut messages = Vec::with_capacity(req.messages.len() + 1);
    if let Some(system) = req.system.take() {
        let text = system.into_text("system")?;
        if !text.trim().is_empty() {
            messages.push(Message {
                role: Role::System,
                content: text,
                ..Message::default()
            });
        }
    }

    for (i, message) in req.messages.into_iter().enumerate() {
        let role = match message.role {
            AnthropicRole::User => Role::User,
            AnthropicRole::Assistant => Role::Assistant,
        };
        let text = message
            .content
            .into_text(&format!("messages[{i}].content"))?;
        if text.trim().is_empty() {
            return Err(ApiError::invalid_request(
                "message content must not be empty",
                format!("messages[{i}].content"),
            )
            .with_code("empty_content"));
        }
        messages.push(Message {
            role,
            content: text,
            ..Message::default()
        });
    }

    let temperature = req.temperature.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&temperature) {
        return Err(ApiError::invalid_request(
            "temperature must be between 0 and 1",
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

    let mut stop = req.stop_sequences.take().unwrap_or_default();
    if stop.iter().any(|s| s.is_empty()) {
        return Err(ApiError::invalid_request(
            "stop sequences must not be empty",
            "stop_sequences",
        )
        .with_code("invalid_stop"));
    }
    if stop.len() > 4 {
        return Err(ApiError::invalid_request(
            "at most 4 stop sequences are supported",
            "stop_sequences",
        )
        .with_code("invalid_stop"));
    }
    stop.shrink_to_fit();

    let thinking = match req.thinking.take() {
        None => None,
        Some(thinking) => match thinking.kind.as_str() {
            // Current Anthropic default: the engine picks the budget.
            "adaptive" => Some(Thinking::adaptive()),
            "disabled" => None,
            "enabled" => {
                let budget = thinking.budget_tokens.ok_or_else(|| {
                    ApiError::invalid_request(
                        "thinking.budget_tokens is required when type is 'enabled'",
                        "thinking.budget_tokens",
                    )
                    .with_code("missing_thinking_budget")
                })?;
                if budget < 1024 {
                    return Err(ApiError::invalid_request(
                        "thinking.budget_tokens must be at least 1024",
                        "thinking.budget_tokens",
                    )
                    .with_code("invalid_thinking_budget"));
                }
                if budget as usize >= max_tokens {
                    return Err(ApiError::invalid_request(
                        "thinking.budget_tokens must be less than max_tokens",
                        "thinking.budget_tokens",
                    )
                    .with_code("invalid_thinking_budget"));
                }
                Some(Thinking::with_budget(budget))
            }
            other => {
                return Err(ApiError::invalid_request(
                    format!("thinking type '{other}' is not supported"),
                    "thinking.type",
                )
                .with_code("unsupported_thinking_type"));
            }
        },
    };

    Ok(ValidatedMessages {
        model,
        messages,
        max_tokens,
        sampling: Sampling {
            temperature: req.temperature,
            top_p: req.top_p,
            ..Sampling::default()
        },
        stop,
        thinking,
        stream: req.stream.unwrap_or(false),
    })
}

pub async fn create_message(
    State(state): State<AppState>,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Response {
    match inner(state, headers, uri, body).await {
        Ok(response) => response,
        Err(err) => err.anthropic_response(),
    }
}

async fn inner(
    state: AppState,
    headers: HeaderMap,
    uri: Uri,
    body: Bytes,
) -> Result<Response, ApiError> {
    if let Some(model) = peek_model(&body, state.config.max_body_bytes)? {
        if let Some(upstream) = state.upstream_for(&model) {
            return proxy::forward(upstream, &uri, &headers, body).await;
        }
    }
    let raw: MessagesRequest = parse_body(&body, state.config.max_body_bytes)?;
    let validated = validate(raw, &state)?;

    let id = state.ids.next("msg_");
    let model = validated.model.clone();
    let input_tokens = state.backend.count_tokens(&validated.messages);
    let cancel = CancelToken::new();
    let request = GenerateRequest {
        model: model.clone(),
        messages: validated.messages,
        max_tokens: validated.max_tokens,
        sampling: validated.sampling.clone(),
        stop: validated.stop,
        thinking: validated.thinking,
        cancel: cancel.clone(),
        ..GenerateRequest::default()
    };

    if validated.stream {
        let stream = state
            .backend
            .stream(request)
            .map_err(|e| ApiError::from_backend(&e))?;
        let stream = CancelOnDrop::new(stream, cancel);
        Ok(message_sse(id, model, input_tokens, stream))
    } else {
        let stream = state
            .backend
            .stream(request)
            .map_err(|e| ApiError::from_backend(&e))?;
        let collected = sse::collect(stream)
            .await
            .map_err(|e| ApiError::from_backend(&e))?;
        Ok(Json(AnthropicMessageResponse {
            id,
            kind: "message",
            role: "assistant",
            model,
            content: vec![TextBlock::new(collected.text)],
            stop_reason: collected.finish_reason.anthropic_str(),
            stop_sequence: None,
            usage: AnthropicUsage::from(collected.usage),
        })
        .into_response())
    }
}

#[derive(Serialize)]
struct AnthropicMessageResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<TextBlock>,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Serialize, Clone)]
struct TextBlock {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

impl TextBlock {
    fn new(text: impl Into<String>) -> Self {
        Self {
            kind: "text",
            text: text.into(),
        }
    }
}

#[derive(Serialize, Clone, Copy)]
struct AnthropicUsage {
    input_tokens: u32,
    output_tokens: u32,
}

impl From<Usage> for AnthropicUsage {
    fn from(usage: Usage) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
        }
    }
}

#[derive(Serialize)]
struct MessageStartEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    message: MessageStartMessage,
}

#[derive(Serialize)]
struct MessageStartMessage {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<TextBlock>,
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Serialize)]
struct ContentBlockStartEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    index: u32,
    content_block: TextBlock,
}

#[derive(Serialize)]
struct ContentBlockDeltaEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    index: u32,
    delta: TextDelta,
}

#[derive(Serialize)]
struct TextDelta {
    #[serde(rename = "type")]
    kind: &'static str,
    text: String,
}

#[derive(Serialize)]
struct ContentBlockStopEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    index: u32,
}

#[derive(Serialize)]
struct MessageDeltaEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    delta: MessageDelta,
    usage: MessageDeltaUsage,
}

#[derive(Serialize)]
struct MessageDelta {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

#[derive(Serialize)]
struct MessageDeltaUsage {
    output_tokens: u32,
}

#[derive(Serialize)]
struct MessageStopEvent {
    #[serde(rename = "type")]
    kind: &'static str,
}

struct MessageStreamState {
    id: String,
    model: String,
    input_tokens: u32,
    stream: CancelOnDrop,
    phase: u8,
    finish_reason: Option<FinishReason>,
    usage: Option<Usage>,
}

fn message_sse(id: String, model: String, input_tokens: u32, stream: CancelOnDrop) -> Response {
    let state = MessageStreamState {
        id,
        model,
        input_tokens,
        stream,
        phase: 0,
        finish_reason: None,
        usage: None,
    };

    let frames = futures_util::stream::unfold(state, |mut st| async move {
        loop {
            match st.phase {
                0 => {
                    st.phase = 1;
                    let event = MessageStartEvent {
                        kind: "message_start",
                        message: MessageStartMessage {
                            id: st.id.clone(),
                            kind: "message",
                            role: "assistant",
                            model: st.model.clone(),
                            content: Vec::new(),
                            stop_reason: None,
                            stop_sequence: None,
                            usage: AnthropicUsage {
                                input_tokens: st.input_tokens,
                                output_tokens: 0,
                            },
                        },
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                1 => {
                    st.phase = 2;
                    let event = ContentBlockStartEvent {
                        kind: "content_block_start",
                        index: 0,
                        content_block: TextBlock::new(""),
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                2 => match st.stream.next().await {
                    Some(Ok(Delta::Logprobs(_))) => {}
                    Some(Ok(Delta::Text(text))) => {
                        let event = ContentBlockDeltaEvent {
                            kind: "content_block_delta",
                            index: 0,
                            delta: TextDelta {
                                kind: "text_delta",
                                text,
                            },
                        };
                        return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                    }
                    Some(Ok(Delta::Done {
                        finish_reason,
                        usage,
                    })) => {
                        st.finish_reason = Some(finish_reason);
                        st.usage = Some(usage);
                        st.phase = 3;
                    }
                    Some(Err(err)) => {
                        st.phase = 6;
                        let api = ApiError::from_backend(&err);
                        return Some((
                            Ok(sse::frame(Some("error"), &api.anthropic_envelope_json())),
                            st,
                        ));
                    }
                    None => {
                        st.phase = 6;
                        let api =
                            ApiError::server_error("engine stream ended without a terminal event");
                        return Some((
                            Ok(sse::frame(Some("error"), &api.anthropic_envelope_json())),
                            st,
                        ));
                    }
                },
                3 => {
                    st.phase = 4;
                    let event = ContentBlockStopEvent {
                        kind: "content_block_stop",
                        index: 0,
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                4 => {
                    st.phase = 5;
                    let event = MessageDeltaEvent {
                        kind: "message_delta",
                        delta: MessageDelta {
                            stop_reason: st
                                .finish_reason
                                .unwrap_or(FinishReason::Stop)
                                .anthropic_str(),
                            stop_sequence: None,
                        },
                        usage: MessageDeltaUsage {
                            output_tokens: st.usage.map(|u| u.output_tokens).unwrap_or(0),
                        },
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                5 => {
                    st.phase = 6;
                    let event = MessageStopEvent {
                        kind: "message_stop",
                    };
                    return Some((Ok(sse::event_json_frame(event.kind, &event)), st));
                }
                _ => return None,
            }
        }
    });

    sse::response(frames)
}
