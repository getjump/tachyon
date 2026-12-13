//! `POST /v1/messages` — Anthropic Messages API, streaming and not.
//!
//! Custom tools (`tools` with `input_schema`), `tool_choice`, `tool_use` and
//! `tool_result` blocks in the history, and `thinking` blocks are mapped onto
//! the same output parser the Chat adapter uses ([`crate::chat::run_single_streaming`]):
//! the model's reasoning comes back as `thinking` blocks and its calls as
//! `tool_use` blocks, streamed as they are parsed. Server tools (a `type`
//! other than `custom`) are not offered to the model.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::backend::{
    CancelToken, FinishReason, GenerateRequest, Message, Role, Sampling, Thinking, ToolCall,
    ToolSpec, Usage,
};
use crate::chat::{
    EventStream, StreamEvent, call_seed, chat_tools, check_context, run_single_streaming,
};
use crate::error::ApiError;
use crate::output::{TOOL_CLOSE, ZAYA_TOOL_CLOSE};
use crate::proxy;
use crate::server::{
    AppState, ReasoningOutput, check_max_tokens, check_model, parse_body, peek_model,
};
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
    pub tool_choice: Option<Value>,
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
    pub content: BlocksIn,
}

/// Message content: a string or an array of typed blocks.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum BlocksIn {
    Text(String),
    Blocks(Vec<Value>),
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AnthropicRole {
    User,
    Assistant,
}

#[derive(Debug)]
struct ValidatedMessages {
    request: GenerateRequest,
    parse_tools: Vec<ToolSpec>,
    stream: bool,
}

fn bad(message: impl Into<String>, param: impl Into<String>, code: &str) -> ApiError {
    ApiError::invalid_request(message, param).with_code(code)
}

fn block_kind(block: &Value) -> &str {
    block.get("type").and_then(Value::as_str).unwrap_or("")
}

fn block_text(block: &Value, param: &str) -> Result<String, ApiError> {
    block
        .get("text")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| {
            bad(
                "text block is missing a 'text' field",
                format!("{param}.text"),
                "invalid_content",
            )
        })
}

/// A `tool_result` block's content: a string or text blocks.
fn tool_result_text(block: &Value, param: &str) -> Result<String, ApiError> {
    let text = match block.get("content") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for (k, part) in parts.iter().enumerate() {
                let part_param = format!("{param}.content[{k}]");
                match block_kind(part) {
                    "text" => out.push_str(&block_text(part, &part_param)?),
                    other => {
                        return Err(ApiError::unsupported_content(
                            other,
                            &format!("{part_param}.type"),
                        ));
                    }
                }
            }
            out
        }
        Some(_) => {
            return Err(bad(
                "tool_result content must be a string or an array of text blocks",
                format!("{param}.content"),
                "invalid_content",
            ));
        }
    };
    let is_error = block
        .get("is_error")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    Ok(if is_error {
        format!("Error: {text}")
    } else {
        text
    })
}

/// One wire message as canonical messages: a user turn's `tool_result`
/// blocks become `tool` messages ahead of its text.
fn lower_message(
    i: usize,
    message: AnthropicMessageIn,
    out: &mut Vec<Message>,
) -> Result<(), ApiError> {
    let param = format!("messages[{i}].content");
    let blocks = match message.content {
        BlocksIn::Text(text) => vec![json!({"type": "text", "text": text})],
        BlocksIn::Blocks(blocks) => blocks,
    };
    let mut text = String::new();
    let mut reasoning = String::new();
    let mut calls = Vec::new();
    let mut results = Vec::new();
    for (j, block) in blocks.iter().enumerate() {
        let block_param = format!("{param}[{j}]");
        match (message.role, block_kind(block)) {
            (_, "text") => text.push_str(&block_text(block, &block_param)?),
            (AnthropicRole::User, "tool_result") => {
                let id = block
                    .get("tool_use_id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| {
                        bad(
                            "tool_result is missing tool_use_id",
                            format!("{block_param}.tool_use_id"),
                            "invalid_content",
                        )
                    })?;
                results.push(Message {
                    role: Role::Tool,
                    content: tool_result_text(block, &block_param)?,
                    tool_call_id: Some(id.to_string()),
                    ..Message::default()
                });
            }
            (AnthropicRole::Assistant, "tool_use") => {
                let name = block
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|n| !n.is_empty())
                    .ok_or_else(|| {
                        bad(
                            "tool_use is missing name",
                            format!("{block_param}.name"),
                            "invalid_content",
                        )
                    })?;
                let input = match block.get("input") {
                    None | Some(Value::Null) => json!({}),
                    Some(v @ Value::Object(_)) => v.clone(),
                    Some(_) => {
                        return Err(bad(
                            "tool_use input must be an object",
                            format!("{block_param}.input"),
                            "invalid_content",
                        ));
                    }
                };
                calls.push(ToolCall {
                    id: block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    name: name.to_string(),
                    arguments: input.to_string(),
                });
            }
            (AnthropicRole::Assistant, "thinking") => {
                if let Some(t) = block.get("thinking").and_then(Value::as_str) {
                    reasoning.push_str(t);
                }
            }
            (AnthropicRole::Assistant, "redacted_thinking") => {}
            (_, other) => {
                return Err(ApiError::unsupported_content(
                    other,
                    &format!("{block_param}.type"),
                ));
            }
        }
    }
    let has_results = !results.is_empty();
    out.append(&mut results);
    let empty = text.trim().is_empty() && calls.is_empty() && reasoning.trim().is_empty();
    if empty {
        if has_results {
            return Ok(());
        }
        return Err(bad(
            "message content must not be empty",
            param,
            "empty_content",
        ));
    }
    out.push(Message {
        role: match message.role {
            AnthropicRole::User => Role::User,
            AnthropicRole::Assistant => Role::Assistant,
        },
        content: text,
        reasoning: (!reasoning.trim().is_empty()).then_some(reasoning),
        tool_calls: calls,
        tool_call_id: None,
    });
    Ok(())
}

/// Custom tools in the Chat wire shape, so [`chat_tools`] validates them.
fn lower_tools(raw: Vec<Value>) -> Result<Vec<ToolSpec>, ApiError> {
    let mut chat = Vec::with_capacity(raw.len());
    for (i, tool) in raw.into_iter().enumerate() {
        match tool.get("type").and_then(Value::as_str) {
            None | Some("custom") => {}
            // Server tools run on Anthropic's side; this server has none.
            Some(_) => continue,
        }
        let parameters = match tool.get("input_schema") {
            Some(schema @ Value::Object(_)) => schema.clone(),
            _ => {
                return Err(bad(
                    "input_schema must be a JSON Schema object",
                    format!("tools[{i}].input_schema"),
                    "invalid_tools",
                ));
            }
        };
        chat.push(json!({
            "type": "function",
            "function": {
                "name": tool.get("name").cloned().unwrap_or(Value::Null),
                "description": tool.get("description").cloned().unwrap_or(Value::Null),
                "parameters": parameters,
            }
        }));
    }
    chat_tools(chat)
}

/// What `tool_choice` asks for.
struct ToolChoice {
    /// Offer the tools at all (`none` does not).
    offer: bool,
    /// Text that forces a call (`any`, `tool`).
    prefill: String,
    /// `disable_parallel_tool_use`: stop after the first call.
    single: bool,
}

fn lower_tool_choice(raw: Option<Value>, tools: &[ToolSpec]) -> Result<ToolChoice, ApiError> {
    let Some(choice) = raw else {
        return Ok(ToolChoice {
            offer: true,
            prefill: String::new(),
            single: false,
        });
    };
    let single = choice
        .get("disable_parallel_tool_use")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let needs_tools = || {
        if tools.is_empty() {
            Err(bad(
                "tool_choice needs tools",
                "tool_choice",
                "invalid_tool_choice",
            ))
        } else {
            Ok(())
        }
    };
    let (offer, prefill) = match choice.get("type").and_then(Value::as_str) {
        Some("auto") => (true, String::new()),
        Some("none") => (false, String::new()),
        Some("any") => {
            needs_tools()?;
            (true, "<tool_call>\n<function=".to_string())
        }
        Some("tool") => {
            needs_tools()?;
            let name = choice.get("name").and_then(Value::as_str).unwrap_or("");
            if !tools.iter().any(|t| t.name == name) {
                return Err(bad(
                    format!("tool_choice names '{name}', which is not in tools"),
                    "tool_choice.name",
                    "invalid_tool_choice",
                ));
            }
            (true, format!("<tool_call>\n<function={name}>\n"))
        }
        _ => {
            return Err(bad(
                "tool_choice.type must be auto, any, tool or none",
                "tool_choice.type",
                "invalid_tool_choice",
            ));
        }
    };
    Ok(ToolChoice {
        offer,
        prefill,
        single,
    })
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
    let max_tokens = check_max_tokens(state, max_tokens, "max_tokens")?;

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
    for (i, message) in std::mem::take(&mut req.messages).into_iter().enumerate() {
        lower_message(i, message, &mut messages)?;
    }
    check_context(
        state,
        state.backend.count_tokens(&messages),
        max_tokens,
        "max_tokens",
    )?;

    let tools = lower_tools(std::mem::take(&mut req.tools))?;
    let choice = lower_tool_choice(req.tool_choice.take(), &tools)?;
    let tools = if choice.offer { tools } else { Vec::new() };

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
    if !tools.is_empty() && choice.single {
        stop.push(TOOL_CLOSE.to_string());
        stop.push(ZAYA_TOOL_CLOSE.to_string());
    }
    stop.shrink_to_fit();

    let mut thinking = match req.thinking.take() {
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
    if !choice.prefill.is_empty() {
        // A forced call skips the reasoning block, as on Chat.
        thinking = Some(Thinking::disabled());
    }

    Ok(ValidatedMessages {
        request: GenerateRequest {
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
            tools: tools.clone(),
            prefill: choice.prefill,
            cancel: CancelToken::new(),
            ..GenerateRequest::default()
        },
        parse_tools: tools,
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
    if let Some(model) = peek_model(&body, state.config.max_body_bytes)?
        && let Some(upstream) = state.upstream_for(&model)
    {
        return proxy::forward(upstream, &uri, &headers, body).await;
    }
    let raw: MessagesRequest = parse_body(&body, state.config.max_body_bytes)?;
    let validated = validate(raw, &state)?;

    let id = state.ids.next("msg_");
    let input_tokens = state.backend.count_tokens(&validated.request.messages);
    // Reasoning comes back as `thinking` blocks unless the server hides it.
    let placement = match state.config.reasoning {
        ReasoningOutput::Hidden => ReasoningOutput::Hidden,
        _ => ReasoningOutput::Field,
    };
    let stops = validated.request.stop.clone();
    let matched = Arc::clone(&validated.request.stop_matched);
    let streaming = validated.stream;
    let (model, mut out) = run_single_streaming(
        &state,
        validated.request,
        validated.parse_tools,
        placement,
        call_seed(&id),
    )?;

    if streaming {
        return Ok(message_sse(
            state,
            id,
            model,
            input_tokens,
            out,
            stops,
            matched,
        ));
    }
    let mut blocks: Vec<Block> = Vec::new();
    // Arguments of the tool_use block being filled; the block's `input` is
    // set from them once the call ends.
    let mut open_args: Option<String> = None;
    let mut finish = None;
    while let Some(item) = out.next().await {
        match item? {
            StreamEvent::Content(t) => {
                close_call(&mut blocks, &mut open_args);
                match blocks.last_mut() {
                    Some(Block::Text { text }) => text.push_str(&t),
                    _ => blocks.push(Block::Text { text: t }),
                }
            }
            StreamEvent::Reasoning(t) => {
                close_call(&mut blocks, &mut open_args);
                match blocks.last_mut() {
                    Some(Block::Thinking { thinking, .. }) => thinking.push_str(&t),
                    _ => blocks.push(Block::Thinking {
                        thinking: t,
                        signature: String::new(),
                    }),
                }
            }
            StreamEvent::ToolStart { name, .. } => {
                close_call(&mut blocks, &mut open_args);
                blocks.push(Block::ToolUse {
                    id: state.ids.next("toolu_"),
                    name,
                    input: json!({}),
                });
                open_args = Some(String::new());
            }
            StreamEvent::ToolArgs { delta, .. } => {
                if let Some(args) = open_args.as_mut() {
                    args.push_str(&delta);
                }
            }
            // Complete calls come from the buffered stream this adapter does
            // not use.
            StreamEvent::Tool { .. } => {}
            StreamEvent::Finish {
                reason,
                usage,
                truncated_call,
            } => {
                close_call(&mut blocks, &mut open_args);
                // max_tokens cut the call: its argument JSON never completed,
                // so the message carries no tool_use block for it.
                if matches!(reason, FinishReason::Length)
                    && truncated_call
                    && matches!(blocks.last(), Some(Block::ToolUse { .. }))
                {
                    blocks.pop();
                }
                finish = Some((reason, usage));
            }
        }
    }
    let (reason, usage) = finish
        .ok_or_else(|| ApiError::server_error("engine stream ended without a terminal event"))?;
    if blocks.is_empty() {
        blocks.push(Block::Text {
            text: String::new(),
        });
    }
    Ok(Json(AnthropicMessageResponse {
        id,
        kind: "message",
        role: "assistant",
        model,
        content: blocks,
        stop_reason: reason.anthropic_str(),
        stop_sequence: matched_stop(reason, &stops, &matched),
        usage: AnthropicUsage::from(usage),
    })
    .into_response())
}

/// A parsed call's JSON arguments as the `input` object.
fn tool_input(arguments: &str) -> Value {
    match serde_json::from_str::<Value>(arguments) {
        Ok(v @ Value::Object(_)) => v,
        _ => json!({}),
    }
}

/// Finish a streaming call: its buffered arguments become the block's input.
fn close_call(blocks: &mut [Block], open: &mut Option<String>) {
    let Some(arguments) = open.take() else {
        return;
    };
    if let Some(Block::ToolUse { input, .. }) = blocks.last_mut() {
        *input = tool_input(&arguments);
    }
}

/// The stop sequence that ended the message, for `stop_sequence`. The engine
/// records the match (the output is truncated there); a single declared stop
/// is unambiguous when an older backend reported only the reason.
fn matched_stop(
    reason: FinishReason,
    stops: &[String],
    matched: &Arc<Mutex<Option<String>>>,
) -> Option<String> {
    if reason != FinishReason::StopSequence {
        return None;
    }
    if let Some(stop) = matched.lock().expect("stop slot").clone() {
        return Some(stop);
    }
    (stops.len() == 1).then(|| stops[0].clone())
}

/// A content block, `type` first as on the wire.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Block {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
    },
}

/// Variant names are the wire `type` values.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[allow(clippy::enum_variant_names)]
enum BlockDelta {
    TextDelta { text: String },
    ThinkingDelta { thinking: String },
    InputJsonDelta { partial_json: String },
}

#[derive(Serialize)]
struct StartMessage {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: [Block; 0],
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
}

#[derive(Serialize)]
struct StopReason {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

#[derive(Serialize)]
struct OutputUsage {
    output_tokens: u32,
}

/// One Messages stream event, `type` first.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Event {
    MessageStart {
        message: StartMessage,
    },
    ContentBlockStart {
        index: u32,
        content_block: Block,
    },
    ContentBlockDelta {
        index: u32,
        delta: BlockDelta,
    },
    ContentBlockStop {
        index: u32,
    },
    MessageDelta {
        delta: StopReason,
        usage: OutputUsage,
    },
    MessageStop,
}

impl Event {
    fn name(&self) -> &'static str {
        match self {
            Event::MessageStart { .. } => "message_start",
            Event::ContentBlockStart { .. } => "content_block_start",
            Event::ContentBlockDelta { .. } => "content_block_delta",
            Event::ContentBlockStop { .. } => "content_block_stop",
            Event::MessageDelta { .. } => "message_delta",
            Event::MessageStop => "message_stop",
        }
    }
}

#[derive(Serialize)]
struct AnthropicMessageResponse {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    model: String,
    content: Vec<Block>,
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    usage: AnthropicUsage,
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

/// The block a stream is writing into.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    None,
    Text,
    Thinking,
    Tool(u32),
}

/// Turns the output stream into Messages events: blocks open lazily, a new
/// kind of output closes the previous block, and a tool call opens as soon as
/// its name arrives and streams its arguments as `input_json_delta`s.
struct MessageStream {
    state: AppState,
    out: EventStream,
    frames: VecDeque<Bytes>,
    open: Open,
    /// A call whose name arrived and whose block has not opened yet: a call
    /// cut before its first argument can still be dropped whole.
    pending_tool: Option<(String, String)>,
    /// Index of the next block.
    next: u32,
    /// The request's stop sequences, for `stop_sequence`.
    stops: Vec<String>,
    /// The stop the engine matched (see [`matched_stop`]).
    matched: Arc<Mutex<Option<String>>>,
    done: bool,
}

impl MessageStream {
    fn emit(&mut self, event: Event) {
        self.frames
            .push_back(sse::event_json_frame(event.name(), &event));
    }

    fn close(&mut self) {
        match self.open {
            Open::None => return,
            Open::Tool(index) => self.emit(Event::ContentBlockStop { index }),
            Open::Text | Open::Thinking => {
                let index = self.next - 1;
                self.emit(Event::ContentBlockStop { index });
            }
        }
        self.open = Open::None;
    }

    fn start(&mut self, content_block: Block, open: Open) -> u32 {
        self.close();
        let index = self.next;
        self.next += 1;
        self.emit(Event::ContentBlockStart {
            index,
            content_block,
        });
        self.open = open;
        index
    }

    /// Open the `tool_use` block of a call whose name is known.
    fn start_tool(&mut self, id: String, name: String) -> u32 {
        self.close();
        let index = self.next;
        self.next += 1;
        self.emit(Event::ContentBlockStart {
            index,
            content_block: Block::ToolUse {
                id,
                name,
                input: json!({}),
            },
        });
        self.open = Open::Tool(index);
        index
    }

    /// Finish a call that streamed no argument. `dropped` means max_tokens cut
    /// it before any argument, so the incomplete call is left out entirely.
    fn settle_pending_tool(&mut self, dropped: bool) {
        let Some((id, name)) = self.pending_tool.take() else {
            return;
        };
        if dropped {
            return;
        }
        self.start_tool(id, name);
        self.close();
    }

    fn on(&mut self, item: Result<StreamEvent, ApiError>) {
        match item {
            Ok(StreamEvent::Content(text)) => {
                self.settle_pending_tool(false);
                if self.open != Open::Text {
                    let empty = Block::Text {
                        text: String::new(),
                    };
                    self.start(empty, Open::Text);
                }
                let index = self.next - 1;
                self.emit(Event::ContentBlockDelta {
                    index,
                    delta: BlockDelta::TextDelta { text },
                });
            }
            Ok(StreamEvent::Reasoning(thinking)) => {
                self.settle_pending_tool(false);
                if self.open != Open::Thinking {
                    let empty = Block::Thinking {
                        thinking: String::new(),
                        signature: String::new(),
                    };
                    self.start(empty, Open::Thinking);
                }
                let index = self.next - 1;
                self.emit(Event::ContentBlockDelta {
                    index,
                    delta: BlockDelta::ThinkingDelta { thinking },
                });
            }
            Ok(StreamEvent::ToolStart { name, .. }) => {
                // A new call starts only after the previous one closed.
                self.settle_pending_tool(false);
                self.close();
                self.pending_tool = Some((self.state.ids.next("toolu_"), name));
            }
            Ok(StreamEvent::ToolArgs { delta, .. }) => {
                let index = match self.open {
                    Open::Tool(index) => index,
                    _ => match self.pending_tool.take() {
                        Some((id, name)) => self.start_tool(id, name),
                        None => return,
                    },
                };
                self.emit(Event::ContentBlockDelta {
                    index,
                    delta: BlockDelta::InputJsonDelta {
                        partial_json: delta,
                    },
                });
            }
            // Complete calls come from the buffered stream this adapter does
            // not use.
            Ok(StreamEvent::Tool { .. }) => {}
            Ok(StreamEvent::Finish {
                reason,
                usage,
                truncated_call,
            }) => {
                let dropped = matches!(reason, FinishReason::Length) && truncated_call;
                self.settle_pending_tool(dropped);
                if self.next == 0 {
                    let empty = Block::Text {
                        text: String::new(),
                    };
                    self.start(empty, Open::Text);
                }
                self.close();
                self.emit(Event::MessageDelta {
                    delta: StopReason {
                        stop_reason: reason.anthropic_str(),
                        stop_sequence: matched_stop(reason, &self.stops, &self.matched),
                    },
                    usage: OutputUsage {
                        output_tokens: usage.output_tokens,
                    },
                });
                self.emit(Event::MessageStop);
                self.done = true;
            }
            Err(api) => {
                self.frames
                    .push_back(sse::frame(Some("error"), &api.anthropic_envelope_json()));
                self.done = true;
            }
        }
    }
}

fn message_sse(
    state: AppState,
    id: String,
    model: String,
    input_tokens: u32,
    out: EventStream,
    stops: Vec<String>,
    matched: Arc<Mutex<Option<String>>>,
) -> Response {
    let mut stream = MessageStream {
        state,
        out,
        frames: VecDeque::new(),
        open: Open::None,
        pending_tool: None,
        next: 0,
        stops,
        matched,
        done: false,
    };
    stream.emit(Event::MessageStart {
        message: StartMessage {
            id,
            kind: "message",
            role: "assistant",
            model,
            content: [],
            stop_reason: None,
            stop_sequence: None,
            usage: AnthropicUsage {
                input_tokens,
                output_tokens: 0,
            },
        },
    });
    let frames = futures_util::stream::unfold(stream, |mut st| async move {
        loop {
            if let Some(frame) = st.frames.pop_front() {
                return Some((Ok::<_, std::convert::Infallible>(frame), st));
            }
            if st.done {
                return None;
            }
            match st.out.next().await {
                Some(item) => st.on(item),
                None => st.on(Err(ApiError::server_error(
                    "engine stream ended without a terminal event",
                ))),
            }
        }
    });
    sse::response(frames)
}
