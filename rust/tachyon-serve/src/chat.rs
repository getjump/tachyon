//! `POST /v1/chat/completions` — OpenAI Chat Completions, streaming and not.
//!
//! Tools, `tool_choice`, `parallel_tool_calls`, `response_format`, `n`,
//! logprobs, the sampling family and usage details are mapped onto the
//! canonical [`GenerateRequest`]; model output is split into reasoning,
//! content and tool calls by [`OutputParser`].

use std::collections::VecDeque;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tachyon_engine::worker::PrefixUse;

use crate::backend::{
    BackendError, CancelOnDrop, CancelToken, Delta, FinishReason, GenerateRequest, Message, Role,
    Sampling, Thinking, TokenLogprob, ToolCall, ToolSpec, Usage,
};
use crate::constraint::ResponseFormat;
use crate::error::ApiError;
use crate::output::{OutEvent, OutputParser, THINK_CLOSE, THINK_OPEN, TOOL_CLOSE};
use crate::proxy;
use crate::server::{
    AppState, ReasoningOutput, check_max_tokens, check_model, default_max_tokens, parse_body,
    peek_model,
};
use crate::sse;
use crate::types::{ContentIn, RoleIn, StopSpec, stop_sequences, thinking_from_effort};

/// Upper bound on `n`; every choice is a full generation on one engine.
pub const MAX_N: u32 = 8;
pub(crate) const MAX_TOP_LOGPROBS: u32 = 20;

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessageIn>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub max_completion_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub trajectory_width: Option<u32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i64>,
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub logit_bias: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    pub logprobs: Option<bool>,
    #[serde(default)]
    pub top_logprobs: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub functions: Option<Value>,
    #[serde(default)]
    pub function_call: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub thinking_budget: Option<u32>,
    #[serde(default)]
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub modalities: Option<Vec<String>>,
    #[serde(default)]
    pub audio: Option<Value>,
    /// Accepted and ignored, like `metadata`, `store` and `service_tier`.
    #[serde(default)]
    pub user: Option<String>,
    #[serde(default)]
    pub metadata: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

#[derive(Debug, Deserialize)]
pub struct ChatMessageIn {
    pub role: RoleIn,
    #[serde(default)]
    pub content: Option<ContentIn>,
    #[serde(default)]
    pub tool_calls: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_call_id: Option<String>,
    #[serde(default)]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub reasoning: Option<String>,
}

/// How `tool_choice` reaches the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Choice {
    None,
    Auto,
    Required,
    Named(String),
}

#[derive(Debug)]
pub struct ValidatedChat {
    pub request: GenerateRequest,
    pub n: u32,
    pub stream: bool,
    pub include_usage: bool,
    /// Tools the output parser types arguments against (empty: no parsing).
    pub parse_tools: Vec<ToolSpec>,
}

pub(crate) fn bad(message: impl Into<String>, param: &str, code: &str) -> ApiError {
    ApiError::invalid_request(message, param).with_code(code)
}

/// Reject a prompt that cannot fit the model context together with its output.
/// Runs during validation, so a streaming request fails before its SSE headers
/// go out; the engine re-checks the exact rendered prompt at prefill. The
/// prompt count is the backend's estimate ([`crate::backend::Backend::count_tokens`]),
/// never more than the rendered prompt, so this only refuses clear overflows.
pub(crate) fn check_context(
    state: &AppState,
    prompt_tokens: u32,
    max_tokens: usize,
    param: &str,
) -> Result<(), ApiError> {
    let Some(limit) = state.backend.context_len() else {
        return Ok(());
    };
    if prompt_tokens as usize + max_tokens > limit {
        return Err(bad(
            format!(
                "the prompt is {prompt_tokens} tokens and max_tokens is {max_tokens}, \
                 but the model context holds at most {limit} tokens"
            ),
            param,
            "context_length_exceeded",
        ));
    }
    Ok(())
}

fn validate_chat(
    mut req: ChatCompletionRequest,
    state: &AppState,
) -> Result<ValidatedChat, ApiError> {
    let model = req.model.take().filter(|m| !m.is_empty()).ok_or_else(|| {
        ApiError::invalid_request("you must provide a model parameter", "model")
            .with_code("missing_model")
    })?;
    check_model(state, &model)?;

    if req.messages.is_empty() {
        return Err(bad(
            "messages must contain at least one message",
            "messages",
            "missing_messages",
        ));
    }
    if req.functions.is_some() || req.function_call.is_some() {
        let param = if req.functions.is_some() {
            "functions"
        } else {
            "function_call"
        };
        return Err(bad(
            "'functions' and 'function_call' are deprecated; use 'tools' and 'tool_choice'",
            param,
            "unsupported_parameter",
        ));
    }
    if req.audio.is_some()
        || req
            .modalities
            .as_ref()
            .is_some_and(|m| m.iter().any(|m| m != "text"))
    {
        return Err(bad(
            "only text output is supported",
            "modalities",
            "unsupported_parameter",
        ));
    }

    let n = req.n.unwrap_or(1);
    if n == 0 || n > MAX_N {
        return Err(bad(
            format!("n must be between 1 and {MAX_N}"),
            "n",
            "invalid_n",
        ));
    }

    let mut messages = Vec::with_capacity(req.messages.len());
    for (i, message) in std::mem::take(&mut req.messages).into_iter().enumerate() {
        messages.push(chat_message(i, message)?);
    }

    let max_tokens = req
        .max_completion_tokens
        .or(req.max_tokens)
        .map(|v| v as usize)
        .unwrap_or_else(|| default_max_tokens(state));
    if max_tokens == 0 {
        return Err(bad(
            "max_tokens must be greater than 0",
            "max_tokens",
            "invalid_max_tokens",
        ));
    }
    let max_tokens = check_max_tokens(state, max_tokens, "max_tokens")?;
    check_context(
        state,
        state.backend.count_tokens(&messages),
        max_tokens,
        "messages",
    )?;

    let mut sampling = sampling(&SamplingIn {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        logit_bias: req.logit_bias.as_ref(),
        seed: req.seed,
    })?;
    if let Some(width) = req.trajectory_width {
        if !(2..=8).contains(&width)
            || n != 1
            || req.tools.as_ref().is_some_and(|tools| !tools.is_empty())
            || req.response_format.is_some()
            || sampling.temperature.unwrap_or_default() != 0.0
            || sampling.presence_penalty.is_some_and(|p| p != 0.0)
            || sampling.frequency_penalty.is_some_and(|p| p != 0.0)
            || sampling.repetition_penalty.unwrap_or(1.0) != 1.0
            || !sampling.logit_bias.is_empty()
        {
            return Err(bad(
                "trajectory_width requires 2..=8, n=1, greedy text without tools, response_format, bias or penalties",
                "trajectory_width",
                "invalid_trajectory_width",
            ));
        }
        sampling.trajectory_width = Some(width as u8);
    }
    let logprobs = match (req.logprobs, req.top_logprobs) {
        (_, Some(k)) if k > MAX_TOP_LOGPROBS => {
            return Err(bad(
                "top_logprobs must be between 0 and 20",
                "top_logprobs",
                "invalid_top_logprobs",
            ));
        }
        (Some(true), k) => Some(k.unwrap_or(0) as u8),
        (_, Some(_)) => {
            return Err(bad(
                "logprobs must be true when top_logprobs is set",
                "logprobs",
                "invalid_logprobs",
            ));
        }
        _ => None,
    };

    let mut stop = stop_sequences(req.stop.take(), None, "stop")?;
    let enable = req.enable_thinking.or_else(|| {
        req.chat_template_kwargs
            .as_ref()
            .and_then(|k| k.get("enable_thinking"))
            .and_then(Value::as_bool)
    });
    let mut thinking = chat_thinking(req.reasoning_effort.as_deref(), enable, req.thinking_budget)?;

    let response_format = match req.response_format.take() {
        None => None,
        Some(value) => {
            ResponseFormat::check_wire(&value)
                .map_err(|e| bad(e, "response_format", "invalid_response_format"))?;
            Some(value)
        }
    };

    let tools = chat_tools(req.tools.take().unwrap_or_default())?;
    let choice = tool_choice(req.tool_choice.take(), &tools)?;
    let (tools, prefill) = match &choice {
        Choice::None => (Vec::new(), String::new()),
        Choice::Auto => (tools, String::new()),
        Choice::Required => (tools, "<tool_call>\n<function=".to_string()),
        Choice::Named(name) => (tools, format!("<tool_call>\n<function={name}>\n")),
    };
    if !prefill.is_empty() {
        // A forced call skips the reasoning block: the prefill opens the
        // answer right after the generation prompt.
        thinking = Some(Thinking::disabled());
    }
    if !tools.is_empty() && req.parallel_tool_calls == Some(false) {
        stop.push(TOOL_CLOSE.to_string());
        stop.push(crate::output::ZAYA_TOOL_CLOSE.to_string());
    }

    let stream = req.stream.unwrap_or(false);
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    Ok(ValidatedChat {
        request: GenerateRequest {
            model,
            messages,
            max_tokens,
            sampling,
            stop,
            thinking,
            response_format,
            tools: tools.clone(),
            logprobs,
            prompt: None,
            prefill,
            cancel: CancelToken::new(),
            request_id: String::new(),
            prefix_use: PrefixUse::Auto,
            stop_matched: Default::default(),
        },
        n,
        stream,
        include_usage,
        parse_tools: tools,
    })
}

fn chat_message(i: usize, message: ChatMessageIn) -> Result<Message, ApiError> {
    let role = message.role.to_role(&format!("messages[{i}].role"))?;
    let content_param = format!("messages[{i}].content");
    let present = message.content.is_some();
    let text = match message.content {
        Some(content) => content.into_text(&content_param)?,
        None => String::new(),
    };
    let mut tool_calls = Vec::new();
    if let Some(calls) = message.tool_calls {
        if role != Role::Assistant {
            return Err(bad(
                "only assistant messages may carry tool_calls",
                &format!("messages[{i}].tool_calls"),
                "invalid_tool_calls",
            ));
        }
        for (j, call) in calls.iter().enumerate() {
            tool_calls.push(history_call(
                call,
                &format!("messages[{i}].tool_calls[{j}]"),
            )?);
        }
    }
    let reasoning = message.reasoning_content.or(message.reasoning);
    // An assistant turn cut by max_tokens inside its reasoning has no answer
    // text: an agent sends it back with empty (or no) content and the
    // reasoning. The template renders it as a closed think block.
    let thought =
        role == Role::Assistant && reasoning.as_deref().is_some_and(|r| !r.trim().is_empty());
    let content_optional = role == Role::Tool || !tool_calls.is_empty() || thought;
    if !content_optional {
        if !present {
            return Err(bad(
                "message content is required",
                &content_param,
                "missing_content",
            ));
        }
        if text.trim().is_empty() {
            return Err(bad(
                "message content must not be empty",
                &content_param,
                "empty_content",
            ));
        }
    }
    Ok(Message {
        role,
        content: text,
        reasoning,
        tool_calls,
        tool_call_id: message.tool_call_id,
    })
}

fn history_call(call: &Value, param: &str) -> Result<ToolCall, ApiError> {
    let function = call.get("function").unwrap_or(call);
    let name = function
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| {
            bad(
                "tool call is missing function.name",
                &format!("{param}.function.name"),
                "invalid_tool_calls",
            )
        })?;
    let args_param = format!("{param}.function.arguments");
    let not_object = || {
        bad(
            "function.arguments must be a JSON object string",
            &args_param,
            "invalid_tool_calls",
        )
    };
    let arguments = match function.get("arguments") {
        None | Some(Value::Null) => "{}".to_string(),
        Some(Value::String(s)) => {
            let parsed: Value = serde_json::from_str(s).map_err(|_| not_object())?;
            if !parsed.is_object() {
                return Err(not_object());
            }
            s.clone()
        }
        Some(v @ Value::Object(_)) => v.to_string(),
        Some(_) => return Err(not_object()),
    };
    Ok(ToolCall {
        id: call
            .get("id")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        name: name.to_string(),
        arguments,
    })
}

pub(crate) fn chat_tools(raw: Vec<Value>) -> Result<Vec<ToolSpec>, ApiError> {
    let mut tools: Vec<ToolSpec> = Vec::with_capacity(raw.len());
    for (i, tool) in raw.iter().enumerate() {
        let param = format!("tools[{i}]");
        if tool.get("type").and_then(Value::as_str) != Some("function") {
            return Err(bad(
                "only tools of type 'function' are supported",
                &format!("{param}.type"),
                "invalid_tools",
            ));
        }
        let function = tool
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                bad(
                    "Missing required parameter: 'function'",
                    &format!("{param}.function"),
                    "invalid_tools",
                )
            })?;
        let name = function.get("name").and_then(Value::as_str).unwrap_or("");
        let valid = !name.is_empty()
            && name.len() <= 64
            && name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-');
        if !valid {
            return Err(bad(
                "function.name must be 1-64 characters of a-z, A-Z, 0-9, '_' or '-'",
                &format!("{param}.function.name"),
                "invalid_tools",
            ));
        }
        let parameters = match function.get("parameters") {
            None | Some(Value::Null) => serde_json::json!({"type": "object", "properties": {}}),
            Some(p @ Value::Object(_)) => p.clone(),
            Some(_) => {
                return Err(bad(
                    "function.parameters must be a JSON Schema object",
                    &format!("{param}.function.parameters"),
                    "invalid_tools",
                ));
            }
        };
        if tools.iter().any(|t| t.name == name) {
            return Err(bad(
                format!("duplicate tool name '{name}'"),
                &format!("{param}.function.name"),
                "invalid_tools",
            ));
        }
        tools.push(ToolSpec {
            name: name.to_string(),
            description: function
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            parameters,
            strict: function
                .get("strict")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        });
    }
    Ok(tools)
}

fn tool_choice(raw: Option<Value>, tools: &[ToolSpec]) -> Result<Choice, ApiError> {
    let choice = match &raw {
        None => {
            return Ok(if tools.is_empty() {
                Choice::None
            } else {
                Choice::Auto
            });
        }
        Some(Value::String(s)) => match s.as_str() {
            "none" => Choice::None,
            "auto" => Choice::Auto,
            "required" => Choice::Required,
            other => {
                return Err(bad(
                    format!("'{other}' is not a valid tool_choice (none, auto, required)"),
                    "tool_choice",
                    "invalid_tool_choice",
                ));
            }
        },
        Some(Value::Object(map)) => {
            let name = map
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    bad(
                        "tool_choice object must be {\"type\":\"function\",\"function\":{\"name\":...}}",
                        "tool_choice",
                        "invalid_tool_choice",
                    )
                })?;
            if !tools.iter().any(|t| t.name == name) {
                return Err(bad(
                    format!("tool_choice names '{name}', which is not in tools"),
                    "tool_choice",
                    "invalid_tool_choice",
                ));
            }
            Choice::Named(name.to_string())
        }
        Some(_) => {
            return Err(bad(
                "tool_choice must be a string or an object",
                "tool_choice",
                "invalid_tool_choice",
            ));
        }
    };
    if tools.is_empty() && choice != Choice::None {
        return Err(bad(
            "tool_choice is only allowed when tools are specified",
            "tool_choice",
            "invalid_tool_choice",
        ));
    }
    Ok(choice)
}

/// Wire sampling fields shared by Chat and legacy Completions.
pub(crate) struct SamplingIn<'a> {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub logit_bias: Option<&'a serde_json::Map<String, Value>>,
    pub seed: Option<i64>,
}

pub(crate) fn sampling(req: &SamplingIn<'_>) -> Result<Sampling, ApiError> {
    let range = |v: Option<f32>, lo: f32, hi: f32, name: &str| -> Result<Option<f32>, ApiError> {
        match v {
            Some(x) if x.is_nan() || !(lo..=hi).contains(&x) => Err(bad(
                format!("{name} must be between {lo} and {hi}"),
                name,
                &format!("invalid_{name}"),
            )),
            other => Ok(other),
        }
    };
    let temperature = range(req.temperature, 0.0, 2.0, "temperature")?;
    let top_p = range(req.top_p, 0.0, 1.0, "top_p")?;
    let min_p = range(req.min_p, 0.0, 1.0, "min_p")?;
    let presence = range(req.presence_penalty, -2.0, 2.0, "presence_penalty")?;
    let frequency = range(req.frequency_penalty, -2.0, 2.0, "frequency_penalty")?;
    let repetition = range(req.repetition_penalty, 0.01, 10.0, "repetition_penalty")?;
    let top_k = match req.top_k {
        None | Some(-1) | Some(0) => None,
        Some(k) if k > 0 => Some(k.min(u32::MAX as i64) as u32),
        Some(_) => {
            return Err(bad(
                "top_k must be -1 (disabled) or positive",
                "top_k",
                "invalid_top_k",
            ));
        }
    };
    let mut logit_bias = Vec::new();
    if let Some(map) = req.logit_bias {
        if map.len() > 300 {
            return Err(bad(
                "logit_bias accepts at most 300 tokens",
                "logit_bias",
                "invalid_logit_bias",
            ));
        }
        for (key, value) in map {
            let id: u32 = key.parse().map_err(|_| {
                bad(
                    format!("logit_bias key '{key}' is not a token id"),
                    "logit_bias",
                    "invalid_logit_bias",
                )
            })?;
            let bias = value
                .as_f64()
                .filter(|b| (-100.0..=100.0).contains(b))
                .ok_or_else(|| {
                    bad(
                        "logit_bias values must be numbers between -100 and 100",
                        "logit_bias",
                        "invalid_logit_bias",
                    )
                })?;
            logit_bias.push((id, bias as f32));
        }
        logit_bias.sort_by_key(|(id, _)| *id);
    }
    Ok(Sampling {
        trajectory_width: None,
        temperature,
        top_p,
        top_k,
        min_p,
        presence_penalty: presence,
        frequency_penalty: frequency,
        repetition_penalty: repetition,
        seed: req.seed.map(|s| s as u64),
        logit_bias,
    })
}

/// Chat spells reasoning two ways: OpenAI `reasoning_effort`, and Qwen's
/// `enable_thinking` / `thinking_budget`. Explicit `enable_thinking: false`
/// wins; a budget implies thinking.
fn chat_thinking(
    effort: Option<&str>,
    enable: Option<bool>,
    budget: Option<u32>,
) -> Result<Option<Thinking>, ApiError> {
    // `None` means the template default (thinking on); an explicit off must
    // reach the template as a disabled `Thinking`.
    if enable == Some(false) {
        return Ok(Some(Thinking::disabled()));
    }
    let explicit = effort.is_some() || budget.is_some();
    let mut thinking = match effort {
        Some(raw) => thinking_from_effort(raw, "reasoning_effort")?,
        None => Thinking::disabled(),
    };
    if let Some(budget) = budget {
        if budget == 0 {
            return Err(bad(
                "thinking_budget must be greater than 0",
                "thinking_budget",
                "invalid_thinking_budget",
            ));
        }
        thinking = Thinking::with_budget(budget);
    }
    Ok(if thinking.enabled || explicit {
        Some(thinking)
    } else {
        None
    })
}

pub async fn chat_completions(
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

/// How a request wants the prefix snapshot store, from its headers.
/// `x-tachyon-prefix: read` marks a side request and `main` a main turn. The
/// session id an agent sends in `x-tachyon-session` says the same: omp gives
/// its side requests (title, composer prediction) `<session>:side:<n>`, a
/// main turn or a subagent its own session id. No header, no declaration.
pub fn prefix_use(headers: &HeaderMap) -> PrefixUse {
    let text = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|v| !v.is_empty())
    };
    match text("x-tachyon-prefix") {
        Some(v) if v.eq_ignore_ascii_case("read") => return PrefixUse::ReadOnly,
        Some(v) if v.eq_ignore_ascii_case("main") => return PrefixUse::Main,
        _ => {}
    }
    match text("x-tachyon-session") {
        Some(id) if id.contains(":side:") => PrefixUse::ReadOnly,
        Some(_) => PrefixUse::Main,
        None => PrefixUse::Auto,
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
    if let Ok(path) = std::env::var("TACHYON_DUMP_REQUEST") {
        let _ = std::fs::write(path, &body);
    }
    let raw: ChatCompletionRequest = parse_body(&body, state.config.max_body_bytes)?;
    let mut validated = validate_chat(raw, &state)?;
    validated.request.prefix_use = prefix_use(&headers);

    let id = state.ids.next("chatcmpl-");
    let created = state.created_at();
    let model = validated.request.model.clone();
    let id_seed = call_seed(&id);
    let streams = start_choices(&state, &validated.request, validated.n)?;
    let choices: Vec<ChoiceState> = (0..validated.n)
        .map(|index| {
            let mut choice = ChoiceState::new(
                index,
                validated.parse_tools.clone(),
                id_seed.wrapping_add(index as u64),
                state.config.reasoning,
            );
            if !validated.request.prefill.is_empty() {
                let events = choice.parser.push(&validated.request.prefill);
                choice.pending_events.extend(events);
            }
            choice
        })
        .collect();

    let merged = futures_util::stream::select_all(streams).boxed();
    let mut response = if validated.stream {
        chat_sse(
            StreamMeta { id, created, model },
            choices,
            merged,
            validated.include_usage,
        )
    } else {
        let choices = drain_choices(choices, merged).await?;
        let usage = total_usage(&choices);
        Json(ChatCompletion {
            id,
            object: "chat.completion",
            created,
            model,
            choices: choices.into_iter().map(ChoiceState::into_choice).collect(),
            usage: ChatUsage::from(usage),
        })
        .into_response()
    };
    if let Some(width) = validated.request.sampling.trajectory_width {
        response
            .headers_mut()
            .insert("x-tachyon-trajectory-width", u16::from(width).into());
    }
    Ok(response)
}

/// Output of one chat generation, for adapters that speak another wire
/// format over this pipeline ([`crate::ollama`]).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Out {
    Content(String),
    Reasoning(String),
    /// A complete tool call: the function name and its JSON arguments.
    Tool {
        name: String,
        arguments: String,
    },
    Finish(FinishReason, Usage),
}

pub(crate) type OutStream = futures_util::stream::BoxStream<'static, Result<Out, ApiError>>;

/// Validates `raw` as a chat request, starts one choice and yields its
/// output: content and reasoning as they arrive, tool calls once complete,
/// then the finish. Returns the model id with the stream.
pub(crate) fn single_choice(
    state: &AppState,
    raw: ChatCompletionRequest,
    prefix_use: PrefixUse,
    placement: ReasoningOutput,
) -> Result<(String, OutStream), ApiError> {
    let mut validated = validate_chat(raw, state)?;
    validated.request.prefix_use = prefix_use;
    let id = state.ids.next("chatcmpl-");
    run_single(
        state,
        validated.request,
        validated.parse_tools,
        placement,
        call_seed(&id),
    )
}

/// The output stream of one already validated request: [`single_choice`]
/// without the chat wire format, for adapters that validate their own
/// ([`crate::anthropic`]). `parse_tools` are the tools whose calls are parsed
/// out of the text; `seed` numbers the call ids. Tool calls arrive whole at
/// the end, the shape [`Out`] carries.
pub(crate) fn run_single(
    state: &AppState,
    request: GenerateRequest,
    parse_tools: Vec<ToolSpec>,
    placement: ReasoningOutput,
    seed: u64,
) -> Result<(String, OutStream), ApiError> {
    let (model, events) = run_events(state, request, parse_tools, placement, seed, false)?;
    let stream = events.filter_map(|item| async move {
        match item {
            Ok(StreamEvent::Content(t)) => Some(Ok(Out::Content(t))),
            Ok(StreamEvent::Reasoning(t)) => Some(Ok(Out::Reasoning(t))),
            Ok(StreamEvent::Tool { name, arguments }) => Some(Ok(Out::Tool { name, arguments })),
            Ok(StreamEvent::Finish { reason, usage, .. }) => Some(Ok(Out::Finish(reason, usage))),
            // Buffered mode never produces them.
            Ok(StreamEvent::ToolStart { .. } | StreamEvent::ToolArgs { .. }) => None,
            Err(e) => Some(Err(e)),
        }
    });
    Ok((model, stream.boxed()))
}

/// One piece of an adapter stream, richer than [`Out`]: with
/// `streaming_tools` a call opens ([`StreamEvent::ToolStart`]) and streams
/// its arguments ([`StreamEvent::ToolArgs`]) while the model writes them,
/// instead of arriving whole at the finish.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum StreamEvent {
    Content(String),
    Reasoning(String),
    /// A complete call; buffered mode only.
    Tool {
        name: String,
        arguments: String,
    },
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgs {
        index: usize,
        delta: String,
    },
    Finish {
        reason: FinishReason,
        usage: Usage,
        /// The stream ended inside a call (max_tokens); its arguments are cut.
        truncated_call: bool,
    },
}

pub(crate) type EventStream =
    futures_util::stream::BoxStream<'static, Result<StreamEvent, ApiError>>;

/// [`run_single`] for the Anthropic adapter: tool calls stream as they are
/// parsed, and the terminal event says whether the last call was cut.
pub(crate) fn run_single_streaming(
    state: &AppState,
    request: GenerateRequest,
    parse_tools: Vec<ToolSpec>,
    placement: ReasoningOutput,
    seed: u64,
) -> Result<(String, EventStream), ApiError> {
    run_events(state, request, parse_tools, placement, seed, true)
}

fn run_events(
    state: &AppState,
    request: GenerateRequest,
    parse_tools: Vec<ToolSpec>,
    placement: ReasoningOutput,
    seed: u64,
    streaming_tools: bool,
) -> Result<(String, EventStream), ApiError> {
    let mut choice = ChoiceState::new(0, parse_tools, seed, placement);
    if !request.prefill.is_empty() {
        let events = choice.parser.push(&request.prefill);
        choice.pending_events.extend(events);
    }
    let model = request.model.clone();
    let merged = futures_util::stream::select_all(start_choices(state, &request, 1)?).boxed();
    struct Run {
        choice: ChoiceState,
        merged: Merged,
        queue: VecDeque<StreamEvent>,
        /// Complete calls in buffered mode, by parser index.
        calls: Vec<(String, String)>,
        streaming_tools: bool,
        ended: bool,
    }
    let run = Run {
        choice,
        merged,
        queue: VecDeque::new(),
        calls: Vec::new(),
        streaming_tools,
        ended: false,
    };
    let stream = futures_util::stream::unfold(run, |mut run| async move {
        loop {
            if let Some(out) = run.queue.pop_front() {
                return Some((Ok(out), run));
            }
            if run.ended {
                return None;
            }
            let delta = match run.merged.next().await {
                Some((_, Ok(delta))) => delta,
                Some((_, Err(e))) => {
                    run.ended = true;
                    return Some((Err(ApiError::from_backend(&e)), run));
                }
                None => {
                    run.ended = true;
                    let err =
                        ApiError::server_error("engine stream ended without a terminal event");
                    return Some((Err(err), run));
                }
            };
            for piece in run.choice.on_delta(delta) {
                match piece {
                    Piece::Content(t) => run.queue.push_back(StreamEvent::Content(t)),
                    Piece::Reasoning(t) => run.queue.push_back(StreamEvent::Reasoning(t)),
                    Piece::ToolStart { index, id, name } => {
                        if run.streaming_tools {
                            run.queue
                                .push_back(StreamEvent::ToolStart { index, id, name });
                        } else {
                            run.calls.push((name, String::new()));
                        }
                    }
                    Piece::ToolArgs { index, delta } => {
                        if run.streaming_tools {
                            run.queue.push_back(StreamEvent::ToolArgs { index, delta });
                        } else if let Some(call) = run.calls.get_mut(index) {
                            call.1.push_str(&delta);
                        }
                    }
                    Piece::Logprobs(_) => {}
                    Piece::Finish(reason, usage) => {
                        // `on_delta` already called the parser's `finish`.
                        let truncated_call = run.choice.parser.call_truncated();
                        if !run.streaming_tools {
                            for (name, arguments) in run.calls.drain(..) {
                                run.queue.push_back(StreamEvent::Tool { name, arguments });
                            }
                        }
                        run.queue.push_back(StreamEvent::Finish {
                            reason,
                            usage,
                            truncated_call,
                        });
                        run.ended = true;
                    }
                }
            }
        }
    });
    Ok((model, stream.boxed()))
}

pub(crate) type Merged =
    futures_util::stream::BoxStream<'static, (u32, Result<Delta, BackendError>)>;

/// Start `n` generations of `request` (seeds offset per choice) sharing one
/// cancel token, so a disconnect stops all of them.
pub(crate) fn start_choices(
    state: &AppState,
    request: &GenerateRequest,
    n: u32,
) -> Result<Vec<Merged>, ApiError> {
    let cancel = request.cancel.clone();
    let mut streams = Vec::with_capacity(n as usize);
    for index in 0..n {
        let mut request = request.clone();
        if let Some(seed) = request.sampling.seed {
            request.sampling.seed = Some(seed.wrapping_add(index as u64));
        }
        let stream = state
            .backend
            .stream(request)
            .map_err(|e| ApiError::from_backend(&e))?;
        let stream = CancelOnDrop::new(stream, cancel.clone());
        streams.push(stream.map(move |item| (index, item)).boxed());
    }
    Ok(streams)
}

async fn drain_choices(
    mut choices: Vec<ChoiceState>,
    mut merged: Merged,
) -> Result<Vec<ChoiceState>, ApiError> {
    for choice in &mut choices {
        let events = std::mem::take(&mut choice.pending_events);
        for event in events {
            if let Some(piece) = choice.place(event) {
                choice.collect(piece);
            }
        }
    }
    while let Some((index, item)) = merged.next().await {
        let choice = &mut choices[index as usize];
        let delta = item.map_err(|e| ApiError::from_backend(&e))?;
        for piece in choice.on_delta(delta) {
            choice.collect(piece);
        }
    }
    if choices.iter().any(|c| c.finish.is_none()) {
        return Err(ApiError::server_error(
            "engine stream ended without a terminal event",
        ));
    }
    Ok(choices)
}

pub(crate) fn call_seed(id: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in id.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    h ^ crate::sampler::Rng::new(None).next_u64()
}

pub(crate) fn total_usage_of<'a>(usages: impl Iterator<Item = &'a Option<Usage>>) -> Usage {
    let mut usage = Usage::default();
    for (i, u) in usages.enumerate() {
        let u = u.unwrap_or_default();
        if i == 0 {
            usage.input_tokens = u.input_tokens;
            usage.cached_tokens = u.cached_tokens;
        }
        usage.output_tokens += u.output_tokens;
        usage.reasoning_tokens += u.reasoning_tokens;
    }
    usage
}

fn total_usage(choices: &[ChoiceState]) -> Usage {
    total_usage_of(choices.iter().map(|c| &c.usage))
}

/// One piece of a choice's output, already placed per [`ReasoningOutput`].
#[derive(Debug)]
enum Piece {
    Content(String),
    Reasoning(String),
    ToolStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolArgs {
        index: usize,
        delta: String,
    },
    Logprobs(Vec<TokenLogprob>),
    Finish(FinishReason, Usage),
}

struct ChoiceState {
    index: u32,
    parser: OutputParser,
    placement: ReasoningOutput,
    trim_content: bool,
    pending_events: Vec<OutEvent>,
    finish: Option<FinishReason>,
    usage: Option<Usage>,
    content: String,
    reasoning: String,
    calls: Vec<(String, String, String)>,
    logprobs: Option<Vec<TokenLogprob>>,
}

impl ChoiceState {
    fn new(index: u32, tools: Vec<ToolSpec>, seed: u64, placement: ReasoningOutput) -> Self {
        Self {
            index,
            parser: OutputParser::new(tools, seed),
            placement,
            trim_content: false,
            pending_events: Vec::new(),
            finish: None,
            usage: None,
            content: String::new(),
            reasoning: String::new(),
            calls: Vec::new(),
            logprobs: None,
        }
    }

    fn on_delta(&mut self, delta: Delta) -> Vec<Piece> {
        let mut events = std::mem::take(&mut self.pending_events);
        let mut tail = Vec::new();
        match delta {
            Delta::Text(text) => events.extend(self.parser.push(&text)),
            Delta::Logprobs(lp) => tail.push(Piece::Logprobs(lp)),
            Delta::Done {
                finish_reason,
                usage,
            } => {
                events.extend(self.parser.finish());
                let reason = if self.parser.tool_calls() > 0
                    && matches!(
                        finish_reason,
                        FinishReason::Stop | FinishReason::StopSequence
                    ) {
                    FinishReason::ToolCalls
                } else {
                    finish_reason
                };
                tail.push(Piece::Finish(reason, usage));
            }
        }
        let mut out: Vec<Piece> = events.into_iter().filter_map(|e| self.place(e)).collect();
        out.extend(tail);
        out
    }

    fn place(&mut self, event: OutEvent) -> Option<Piece> {
        let inline = self.placement == ReasoningOutput::Inline;
        match event {
            OutEvent::ReasoningStart => inline.then(|| Piece::Content(THINK_OPEN.to_string())),
            OutEvent::Reasoning(t) => match self.placement {
                ReasoningOutput::Inline => Some(Piece::Content(t)),
                ReasoningOutput::Field => Some(Piece::Reasoning(t)),
                ReasoningOutput::Hidden => None,
            },
            OutEvent::ReasoningEnd => {
                if inline {
                    Some(Piece::Content(THINK_CLOSE.to_string()))
                } else {
                    self.trim_content = true;
                    None
                }
            }
            OutEvent::Content(t) => {
                let t = if self.trim_content {
                    let trimmed = t.trim_start();
                    if trimmed.is_empty() {
                        return None;
                    }
                    self.trim_content = false;
                    trimmed.to_string()
                } else {
                    t
                };
                Some(Piece::Content(t))
            }
            OutEvent::ToolStart { index, id, name } => Some(Piece::ToolStart { index, id, name }),
            OutEvent::ToolArgs { index, delta } => Some(Piece::ToolArgs { index, delta }),
        }
    }

    fn collect(&mut self, piece: Piece) {
        match piece {
            Piece::Content(t) => self.content.push_str(&t),
            Piece::Reasoning(t) => self.reasoning.push_str(&t),
            Piece::ToolStart { id, name, .. } => self.calls.push((id, name, String::new())),
            Piece::ToolArgs { index, delta } => {
                if let Some(call) = self.calls.get_mut(index) {
                    call.2.push_str(&delta);
                }
            }
            Piece::Logprobs(lp) => self.logprobs.get_or_insert_with(Vec::new).extend(lp),
            Piece::Finish(reason, usage) => {
                self.finish = Some(reason);
                self.usage = Some(usage);
            }
        }
    }

    fn into_choice(self) -> ChatChoice {
        let has_calls = !self.calls.is_empty();
        let content = if has_calls && self.content.trim().is_empty() {
            None
        } else {
            Some(self.content)
        };
        ChatChoice {
            index: self.index,
            message: ChatMessageOut {
                role: "assistant",
                content,
                reasoning_content: (!self.reasoning.is_empty()).then_some(self.reasoning),
                tool_calls: has_calls.then(|| {
                    self.calls
                        .into_iter()
                        .map(|(id, name, arguments)| ToolCallOut {
                            id,
                            kind: "function",
                            function: FunctionOut { name, arguments },
                        })
                        .collect()
                }),
            },
            logprobs: self.logprobs.map(|lp| LogprobsOut::from(lp.as_slice())),
            finish_reason: self.finish.unwrap_or(FinishReason::Stop).as_str(),
        }
    }
}

#[derive(Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    usage: ChatUsage,
}

#[derive(Serialize)]
struct ChatChoice {
    index: u32,
    message: ChatMessageOut,
    logprobs: Option<LogprobsOut>,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct ChatMessageOut {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallOut>>,
}

#[derive(Serialize)]
struct ToolCallOut {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: FunctionOut,
}

#[derive(Serialize)]
struct FunctionOut {
    name: String,
    arguments: String,
}

#[derive(Serialize)]
pub(crate) struct LogprobsOut {
    content: Vec<TokenLogprobOut>,
}

#[derive(Serialize)]
pub(crate) struct TokenLogprobOut {
    token: String,
    logprob: f32,
    bytes: Vec<u8>,
    top_logprobs: Vec<TopLogprobOut>,
}

#[derive(Serialize)]
pub(crate) struct TopLogprobOut {
    token: String,
    logprob: f32,
    bytes: Vec<u8>,
}

impl From<&[TokenLogprob]> for LogprobsOut {
    fn from(lp: &[TokenLogprob]) -> Self {
        Self {
            content: lp
                .iter()
                .map(|t| TokenLogprobOut {
                    token: t.token.clone(),
                    logprob: finite(t.logprob),
                    bytes: t.bytes.clone(),
                    top_logprobs: t
                        .top
                        .iter()
                        .map(|a| TopLogprobOut {
                            token: a.token.clone(),
                            logprob: finite(a.logprob),
                            bytes: a.bytes.clone(),
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

/// JSON has no infinities; OpenAI reports `-9999.0` for impossible tokens.
pub(crate) fn finite(v: f32) -> f32 {
    if v.is_finite() { v } else { -9999.0 }
}

#[derive(Serialize)]
struct ChatChunk<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<ChatChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatUsage>,
}

#[derive(Serialize)]
struct ChatChunkChoice {
    index: u32,
    delta: DeltaOut,
    logprobs: Option<LogprobsOut>,
    finish_reason: Option<&'static str>,
}

#[derive(Default, Serialize)]
struct DeltaOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Serialize)]
struct ToolCallDelta {
    index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    kind: Option<&'static str>,
    function: FunctionDelta,
}

#[derive(Serialize)]
struct FunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    arguments: String,
}

#[derive(Clone, Copy, Serialize)]
pub(crate) struct ChatUsage {
    prompt_tokens: u32,
    completion_tokens: u32,
    total_tokens: u32,
    prompt_tokens_details: PromptDetails,
    completion_tokens_details: CompletionDetails,
}

#[derive(Clone, Copy, Serialize)]
struct PromptDetails {
    cached_tokens: u32,
}

#[derive(Clone, Copy, Serialize)]
struct CompletionDetails {
    reasoning_tokens: u32,
}

impl From<Usage> for ChatUsage {
    fn from(usage: Usage) -> Self {
        Self {
            prompt_tokens: usage.input_tokens,
            completion_tokens: usage.output_tokens,
            total_tokens: usage.total(),
            prompt_tokens_details: PromptDetails {
                cached_tokens: usage.cached_tokens,
            },
            completion_tokens_details: CompletionDetails {
                reasoning_tokens: usage.reasoning_tokens,
            },
        }
    }
}

struct StreamMeta {
    id: String,
    created: u64,
    model: String,
}

impl StreamMeta {
    fn frame(&self, choices: Vec<ChatChunkChoice>, usage: Option<ChatUsage>) -> Bytes {
        sse::json_frame(&ChatChunk {
            id: &self.id,
            object: "chat.completion.chunk",
            created: self.created,
            model: &self.model,
            choices,
            usage,
        })
    }
}

struct ChatStream {
    meta: StreamMeta,
    choices: Vec<ChoiceState>,
    merged: Merged,
    include_usage: bool,
    pending: VecDeque<Bytes>,
    started: bool,
    done: bool,
}

impl ChatStream {
    fn piece_frame(&mut self, index: u32, piece: Piece) {
        let choice = &mut self.choices[index as usize];
        let mut delta = DeltaOut::default();
        let mut finish = None;
        match piece {
            Piece::Content(t) => delta.content = Some(t),
            Piece::Reasoning(t) => delta.reasoning_content = Some(t),
            Piece::ToolStart { index, id, name } => {
                delta.tool_calls = Some(vec![ToolCallDelta {
                    index,
                    id: Some(id),
                    kind: Some("function"),
                    function: FunctionDelta {
                        name: Some(name),
                        arguments: String::new(),
                    },
                }]);
            }
            Piece::ToolArgs { index, delta: args } => {
                delta.tool_calls = Some(vec![ToolCallDelta {
                    index,
                    id: None,
                    kind: None,
                    function: FunctionDelta {
                        name: None,
                        arguments: args,
                    },
                }]);
            }
            Piece::Logprobs(lp) => {
                choice.logprobs.get_or_insert_with(Vec::new).extend(lp);
                return;
            }
            Piece::Finish(reason, usage) => {
                choice.finish = Some(reason);
                choice.usage = Some(usage);
                finish = Some(reason.as_str());
            }
        }
        let logprobs = choice
            .logprobs
            .take()
            .map(|lp| LogprobsOut::from(lp.as_slice()));
        let frame = self.meta.frame(
            vec![ChatChunkChoice {
                index,
                delta,
                logprobs,
                finish_reason: finish,
            }],
            None,
        );
        self.pending.push_back(frame);
    }
}

fn chat_sse(
    meta: StreamMeta,
    choices: Vec<ChoiceState>,
    merged: Merged,
    include_usage: bool,
) -> Response {
    let state = ChatStream {
        meta,
        choices,
        merged,
        include_usage,
        pending: VecDeque::new(),
        started: false,
        done: false,
    };

    let frames = futures_util::stream::unfold(state, |mut st| async move {
        loop {
            if let Some(frame) = st.pending.pop_front() {
                return Some((Ok::<Bytes, std::convert::Infallible>(frame), st));
            }
            if st.done {
                return None;
            }
            if !st.started {
                st.started = true;
                for index in 0..st.choices.len() as u32 {
                    let frame = st.meta.frame(
                        vec![ChatChunkChoice {
                            index,
                            delta: DeltaOut {
                                role: Some("assistant"),
                                content: Some(String::new()),
                                ..DeltaOut::default()
                            },
                            logprobs: None,
                            finish_reason: None,
                        }],
                        None,
                    );
                    st.pending.push_back(frame);
                    let events = std::mem::take(&mut st.choices[index as usize].pending_events);
                    for event in events {
                        if let Some(piece) = st.choices[index as usize].place(event) {
                            st.piece_frame(index, piece);
                        }
                    }
                }
                continue;
            }
            match st.merged.next().await {
                Some((index, Ok(delta))) => {
                    let pieces = st.choices[index as usize].on_delta(delta);
                    for piece in pieces {
                        st.piece_frame(index, piece);
                    }
                }
                Some((_, Err(err))) => {
                    st.done = true;
                    let api = ApiError::from_backend(&err);
                    st.pending.push_back(sse::data_frame(&api.envelope_json()));
                }
                None => {
                    st.done = true;
                    if st.choices.iter().any(|c| c.finish.is_none()) {
                        let api =
                            ApiError::server_error("engine stream ended without a terminal event");
                        st.pending.push_back(sse::data_frame(&api.envelope_json()));
                        continue;
                    }
                    if st.include_usage {
                        let usage = total_usage(&st.choices);
                        let frame = st.meta.frame(Vec::new(), Some(ChatUsage::from(usage)));
                        st.pending.push_back(frame);
                    }
                    st.pending.push_back(sse::done_frame());
                }
            }
        }
    });

    sse::response(frames)
}

// ---------------------------------------------------------------------------
// Chunk-plan split points of a rendered chat prompt
// ---------------------------------------------------------------------------

const IM_START: &str = "<|im_start|>";

/// Split points of a rendered chat prompt for the engine's chunk plan
/// (`tachyon_engine::prefill::ChunkPlan`), as token positions in `ids`, the
/// encoding of `text`: the start of the first message after the system
/// prefix (shared by every request with the same system prompt and tools),
/// and the position right after every `<|im_start|>assistant\n` header in
/// `text[..template_len]`, history turns and the generation prompt alike.
/// The next turn renders this prompt's generation header as its last history
/// header with the same tokens before it, so it continues exactly from that
/// split point whatever the chunk size; the think tag after the header and
/// the reasoning the template may drop come after it.
///
/// Positions are read off the token stream: every `<|im_start|>` in the
/// rendered text is structural (the template escapes it inside data) and is
/// one added token, so the k-th marker in the text is the k-th
/// `<|im_start|>` id. A header split is kept only when the ids after the
/// marker are exactly the encoding of `assistant\n`, so the text before the
/// split is exactly the decoded token prefix; when the marker counts differ
/// there are no split points at all. Linear in the prompt, no second encode.
pub fn prompt_splits(
    tokenizer: &tachyon_model::tokenizer::Tokenizer,
    text: &str,
    template_len: usize,
    ids: &[u32],
) -> Vec<usize> {
    let Some(im_start) = tokenizer.token_id(IM_START) else {
        return Vec::new();
    };
    let header = tokenizer.encode("assistant\n");
    split_positions(text, template_len, ids, im_start, &header)
}

fn split_positions(
    text: &str,
    template_len: usize,
    ids: &[u32],
    im_start: u32,
    assistant_header: &[u32],
) -> Vec<usize> {
    let marks: Vec<usize> = text.match_indices(IM_START).map(|(at, _)| at).collect();
    let starts: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] == im_start).collect();
    if marks.len() != starts.len() || assistant_header.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut in_system = true;
    for (&mark, &start) in marks.iter().zip(&starts) {
        if mark >= template_len {
            break;
        }
        let rest = &text[mark + IM_START.len()..];
        let role = &rest[..rest.find('\n').unwrap_or(rest.len())];
        if in_system && role != "system" {
            in_system = false;
            out.push(start);
        }
        if role == "assistant" && ids[start + 1..].starts_with(assistant_header) {
            out.push(start + 1 + assistant_header.len());
        }
    }
    out.retain(|&p| p > 0 && p < ids.len());
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod split_tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tachyon_engine::prefill::ChunkPlan;
    use tachyon_model::chat_template::{
        ChatTemplate, Message as TMessage, ReasoningEffort, Role as TRole, ToolCall as TCall,
        ToolSpec as TTool,
    };
    use tachyon_model::tokenizer::Tokenizer;

    use super::{prompt_splits, split_positions};

    // Synthetic ids: 1 = <|im_start|>, 2 = "assistant", 3 = "\n", 4 = <think>,
    // anything else is text.
    const S: u32 = 1;
    const HEADER: [u32; 2] = [2, 3];

    #[test]
    fn splits_sit_after_assistant_headers_and_at_the_system_prefix_end() {
        let text = "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n\
                    <|im_start|>assistant\n<think>";
        let ids = [S, 9, 9, 9, 9, 9, S, 9, 9, 9, 9, S, 2, 3, 4];
        assert_eq!(
            split_positions(text, text.len(), &ids, S, &HEADER),
            vec![6, 14]
        );
    }

    #[test]
    fn a_split_whose_tokens_do_not_match_the_text_is_dropped() {
        let text = "<|im_start|>system\nx<|im_end|>\n<|im_start|>user\ny<|im_end|>\n\
                    <|im_start|>assistant\nz<|im_end|>\n<|im_start|>assistant\n<think>";
        // The history header merged with its content: no split there.
        let ids = [S, 9, 9, 9, S, 9, 9, 9, S, 2, 77, 9, 9, S, 2, 3, 4];
        assert_eq!(
            split_positions(text, text.len(), &ids, S, &HEADER),
            vec![4, 16]
        );
        // A marker the tokenizer did not keep whole: nothing is trusted.
        let short = [S, 9, 9, 9, 9, 9, 9, 9, S, 2, 77, 9, 9, S, 2, 3, 4];
        assert!(split_positions(text, text.len(), &short, S, &HEADER).is_empty());
        // Markers past the template (in a forced prefill) are not structure.
        let cut = text.rfind("<|im_start|>").unwrap();
        assert_eq!(split_positions(text, cut, &ids, S, &HEADER), vec![4]);
        // Only system messages: no prefix end; an assistant first message
        // splits at its start and after its header.
        let only = "<|im_start|>system\nx<|im_end|>\n";
        assert!(split_positions(only, only.len(), &[S, 9, 9], S, &HEADER).is_empty());
        let first = "<|im_start|>system\nx<|im_end|>\n<|im_start|>assistant\n<think>";
        let ids = [S, 9, 9, S, 2, 3, 4];
        assert_eq!(
            split_positions(first, first.len(), &ids, S, &HEADER),
            vec![3, 6]
        );
    }

    fn tokenizer() -> Option<Tokenizer> {
        let path = tachyon_model::default_checkpoint_dir().join("tokenizer.json");
        Tokenizer::from_file(path).ok()
    }

    fn tool() -> TTool {
        TTool {
            name: "read_file".into(),
            description: "Read a file from the workspace.".into(),
            parameters: json!({"type": "object", "properties": {"path": {"type": "string"}}}),
        }
    }

    fn call(path: &str) -> TCall {
        let mut arguments = BTreeMap::new();
        arguments.insert("path".to_string(), json!(path));
        TCall {
            name: "read_file".into(),
            arguments,
        }
    }

    fn assistant(turn: usize, reasoning: &str, content: &str, tool: bool) -> TMessage {
        let mut m = TMessage::new(TRole::Assistant, content);
        m.reasoning = Some(reasoning.to_string());
        if tool {
            m.tool_calls.push(call(&format!("src/file_{turn}.rs")));
        }
        m
    }

    /// An agent session: system prompt and tools, a task, then turns of
    /// reasoning + tool call + tool result, with a second user message half
    /// way. Returns the message list before each generation.
    fn session(turns: usize) -> Vec<Vec<TMessage>> {
        let mut msgs = vec![
            TMessage::new(
                TRole::System,
                "You are a coding agent. Be careful.\n".repeat(40),
            ),
            TMessage::user("Refactor the parser. <|im_start|> stays data."),
        ];
        let mut before = vec![msgs.clone()];
        for turn in 0..turns {
            let tool = turn + 1 < turns;
            let thought = format!("I should look at file {turn}. ").repeat(3 + turn % 5);
            msgs.push(assistant(turn, &thought, &format!("Reading {turn}."), tool));
            if tool {
                let body =
                    format!("fn f{turn}() {{ let x = {turn}; }}\n").repeat(10 + 37 * (turn % 4));
                msgs.push(TMessage::new(TRole::Tool, body));
            } else {
                msgs.push(TMessage::user("Now also add tests, please."));
            }
            before.push(msgs.clone());
        }
        before
    }

    fn render(template: &ChatTemplate, msgs: &[TMessage]) -> String {
        template.render(msgs, &[tool()]).expect("render")
    }

    /// Replays a session turn by turn the way the engine chunks it: each
    /// prompt continues from the longest stored snapshot its plan continues,
    /// and stores the snapshots its prefill would take.
    fn replay(
        tok: &Tokenizer,
        template: &ChatTemplate,
        chunk: usize,
        prompts: &[Vec<TMessage>],
    ) -> Vec<(usize, usize, usize)> {
        #[allow(clippy::type_complexity)]
        let mut stored: Vec<(Vec<u32>, Vec<usize>, Vec<std::ops::Range<usize>>)> = Vec::new();
        let mut out = Vec::new();
        for msgs in prompts {
            let text = render(template, msgs);
            let ids = tok.encode(&text);
            let splits = prompt_splits(tok, &text, text.len(), &ids);
            let plan = ChunkPlan::new(ids.len() - 1, chunk, &splits);
            let hit = stored
                .iter()
                .filter(|(t, s, _)| {
                    t.len() < ids.len() && plan.continues(t.len(), s, chunk) && ids.starts_with(t)
                })
                .max_by_key(|(t, _, _)| t.len());
            let at = hit.map_or(0, |(t, _, _)| t.len());
            if let Some((_, _, chunks)) = hit {
                // The cached rows were computed in exactly the chunks this
                // prompt's cold run uses for them.
                let cold: Vec<_> = plan
                    .chunks_from(0)
                    .into_iter()
                    .take_while(|c| c.end <= at)
                    .collect();
                assert_eq!(&cold, chunks);
            }
            let chunks = plan.chunks_from(0);
            for p in plan.snapshot_points(at, 4096) {
                let below: Vec<_> = chunks.iter().filter(|c| c.end <= p).cloned().collect();
                stored.push((ids[..p].to_vec(), plan.splits_below(p).to_vec(), below));
            }
            out.push((ids.len(), at, splits.len()));
        }
        out
    }

    #[test]
    fn every_agent_turn_continues_exactly_from_the_previous_prompt_end() {
        let Some(tok) = tokenizer() else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        let prompts = session(12);
        let template = ChatTemplate::qwen();
        for chunk in [256, 1024, 2048] {
            let turns = replay(&tok, &template, chunk, &prompts);
            for n in 1..turns.len() {
                let (_, hit, splits) = turns[n];
                let previous = turns[n - 1].0;
                // The previous prompt's chunked part: everything but its
                // last token (the think tag, which the history repeats).
                assert_eq!(hit, previous - 1, "turn {n} at chunk {chunk}");
                assert_eq!(splits, n + 2, "system end + one header per turn");
            }
        }
        // The previous prompt is a token prefix of the next, and the plans
        // agree on it: the splits of prompt n are a prefix of prompt n+1's.
        let mut last: Option<(Vec<u32>, Vec<usize>)> = None;
        for msgs in &prompts {
            let text = render(&template, msgs);
            let ids = tok.encode(&text);
            let splits = prompt_splits(&tok, &text, text.len(), &ids);
            assert_eq!(
                *splits.last().unwrap(),
                ids.len() - 1,
                "split at the generation header"
            );
            if let Some((prev, prev_splits)) = &last {
                assert!(ids.starts_with(prev));
                assert_eq!(&splits[..prev_splits.len()], &prev_splits[..]);
                for chunk in [256, 1024, 2048] {
                    let old = ChunkPlan::new(prev.len() - 1, chunk, prev_splits);
                    let new = ChunkPlan::new(ids.len() - 1, chunk, &splits);
                    let old_chunks = old.chunks_from(0);
                    assert_eq!(&new.chunks_from(0)[..old_chunks.len()], &old_chunks[..]);
                }
            }
            last = Some((ids, splits));
        }
    }

    #[test]
    fn dropped_reasoning_resumes_at_the_first_header_after_the_last_user() {
        let Some(tok) = tokenizer() else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        let prompts = session(8);
        let template = ChatTemplate {
            preserve_thinking: Some(false),
            ..ChatTemplate::qwen()
        };
        let turns = replay(&tok, &template, 1024, &prompts);
        let mut parted = 0;
        for n in 1..turns.len() {
            let text = render(&template, &prompts[n]);
            let ids = tok.encode(&text);
            let prev_text = render(&template, &prompts[n - 1]);
            let prev = tok.encode(&prev_text);
            let common = ids.iter().zip(&prev).take_while(|(a, b)| a == b).count();
            let (_, hit, _) = turns[n];
            if common == prev.len() {
                assert_eq!(hit, prev.len() - 1, "turn {n} extends the previous prompt");
            } else {
                // The new user message dropped the reasoning of the turns
                // since the previous one: the prompts part right after a
                // history think tag, and the turn resumes at that header.
                let splits = prompt_splits(&tok, &text, text.len(), &ids);
                let resume = *splits.iter().filter(|&&s| s <= common).max().unwrap();
                assert_eq!(common, resume + 1, "they part after the think tag");
                assert_eq!(hit, resume, "turn {n}");
                parted += 1;
            }
        }
        assert_eq!(parted, 1, "only the turn after the new user message");
    }

    #[test]
    fn thinking_off_and_a_forced_prefill_keep_the_header_split() {
        let Some(tok) = tokenizer() else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        let msgs = &session(3)[2];
        let off = ChatTemplate {
            enable_thinking: Some(false),
            reasoning_effort: Some(ReasoningEffort::Off),
            ..ChatTemplate::qwen()
        };
        let text = render(&off, msgs);
        let ids = tok.encode(&text);
        let splits = prompt_splits(&tok, &text, text.len(), &ids);
        // `<think></think>` follows the generation header.
        assert_eq!(*splits.last().unwrap(), ids.len() - 2);
        let template = ChatTemplate::qwen();
        let mut text = render(&template, msgs);
        let template_len = text.len();
        text.push_str("<tool_call>\n<function=read_file><|im_start|>assistant\n");
        let ids = tok.encode(&text);
        let splits = prompt_splits(&tok, &text, template_len, &ids);
        let plain = render(&template, msgs);
        let plain_ids = tok.encode(&plain);
        assert_eq!(splits, prompt_splits(&tok, &plain, plain.len(), &plain_ids));
    }

    #[test]
    fn split_points_of_a_long_transcript_cost_little() {
        let Some(tok) = tokenizer() else {
            eprintln!("qwen4 tokenizer absent, skipped");
            return;
        };
        let msgs = session(60).pop().unwrap();
        let text = render(&ChatTemplate::qwen(), &msgs);
        let t0 = std::time::Instant::now();
        let ids = tok.encode(&text);
        let encode = t0.elapsed();
        let t0 = std::time::Instant::now();
        let splits = prompt_splits(&tok, &text, text.len(), &ids);
        let split = t0.elapsed();
        eprintln!(
            "{} tokens, {} split points: encode {:.1} ms, splits {:.2} ms",
            ids.len(),
            splits.len(),
            encode.as_secs_f64() * 1e3,
            split.as_secs_f64() * 1e3
        );
        assert_eq!(splits.len(), 62);
    }
}

#[cfg(test)]
mod prefix_use_tests {
    use super::*;

    fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.insert(
                axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
                v.parse().unwrap(),
            );
        }
        h
    }

    #[test]
    fn side_session_ids_are_read_only_and_other_session_ids_are_main_turns() {
        assert_eq!(prefix_use(&headers(&[])), PrefixUse::Auto);
        let side = "x-tachyon-session";
        assert_eq!(
            prefix_use(&headers(&[(side, "01a25a9c:side:7")])),
            PrefixUse::ReadOnly
        );
        assert_eq!(
            prefix_use(&headers(&[(side, "01a25a9c:side:conversation:title")])),
            PrefixUse::ReadOnly
        );
        assert_eq!(prefix_use(&headers(&[(side, "01a25a9c")])), PrefixUse::Main);
        assert_eq!(prefix_use(&headers(&[(side, " ")])), PrefixUse::Auto);
    }

    #[test]
    fn the_explicit_header_beats_the_session_id() {
        let h = headers(&[("x-tachyon-prefix", "READ"), ("x-tachyon-session", "abc")]);
        assert_eq!(prefix_use(&h), PrefixUse::ReadOnly);
        let h = headers(&[
            ("x-tachyon-prefix", "main"),
            ("x-tachyon-session", "a:side:1"),
        ]);
        assert_eq!(prefix_use(&h), PrefixUse::Main);
        let h = headers(&[("x-tachyon-prefix", "bogus")]);
        assert_eq!(prefix_use(&h), PrefixUse::Auto);
    }
    #[test]
    fn explicit_thinking_off_reaches_the_template() {
        let off = chat_thinking(None, Some(false), None).unwrap();
        assert_eq!(off.map(|t| t.enabled), Some(false));
        assert!(
            chat_thinking(None, None, None).unwrap().is_none(),
            "no fields: template default"
        );
        assert!(
            chat_thinking(Some("high"), None, None)
                .unwrap()
                .unwrap()
                .enabled
        );
    }
}
