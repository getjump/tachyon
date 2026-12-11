//! `POST /v1/completions` — legacy OpenAI text completions over a raw prompt
//! (no chat template, no reasoning or tool parsing).
//!
//! Supported: string or string-list prompts, `n`, `echo` (text only),
//! `logprobs` (0..=5, legacy shape), `stop`, the sampling family, `seed`,
//! streaming with `stream_options.include_usage`. Rejected with a reason:
//! token-id prompts, `suffix` (no fill-in-the-middle tokens), `best_of`
//! other than `n`, and `echo` together with `logprobs` (prompt logprobs are
//! not computed).

use std::collections::VecDeque;

use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, Uri};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::backend::{CancelToken, Delta, FinishReason, GenerateRequest, TokenLogprob, Usage};
use crate::chat::{ChatUsage, MAX_N, Merged, SamplingIn, bad, finite, sampling, start_choices};
use crate::error::ApiError;
use crate::proxy;
use crate::server::{AppState, check_max_tokens, check_model, parse_body, peek_model};
use crate::sse;
use crate::types::{StopSpec, stop_sequences};

#[derive(Debug, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Option<Value>,
    #[serde(default)]
    pub suffix: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub temperature: Option<f32>,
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
    pub seed: Option<i64>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub best_of: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<crate::chat::StreamOptions>,
    #[serde(default)]
    pub logprobs: Option<u32>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub stop: Option<StopSpec>,
    #[serde(default)]
    pub user: Option<String>,
}

/// OpenAI's legacy default.
const DEFAULT_MAX_TOKENS: usize = 16;

pub async fn create_completion(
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

fn prompts(raw: Option<Value>) -> Result<Vec<String>, ApiError> {
    let token_ids = || {
        bad(
            "token-id prompts are not supported; send the prompt as text",
            "prompt",
            "unsupported_prompt",
        )
    };
    match raw {
        None => Err(bad("you must provide a prompt", "prompt", "missing_prompt")),
        Some(Value::String(s)) => Ok(vec![s]),
        Some(Value::Array(items)) if items.is_empty() => {
            Err(bad("prompt must not be empty", "prompt", "missing_prompt"))
        }
        Some(Value::Array(items)) => items
            .into_iter()
            .map(|item| match item {
                Value::String(s) => Ok(s),
                Value::Number(_) | Value::Array(_) => Err(token_ids()),
                _ => Err(bad(
                    "prompt must be a string or a list of strings",
                    "prompt",
                    "invalid_prompt",
                )),
            })
            .collect(),
        Some(_) => Err(bad(
            "prompt must be a string or a list of strings",
            "prompt",
            "invalid_prompt",
        )),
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
    let mut req: CompletionRequest = parse_body(&body, state.config.max_body_bytes)?;
    let model = req.model.take().filter(|m| !m.is_empty()).ok_or_else(|| {
        bad(
            "you must provide a model parameter",
            "model",
            "missing_model",
        )
    })?;
    check_model(&state, &model)?;
    let prompts = prompts(req.prompt.take())?;
    if req.suffix.as_deref().is_some_and(|s| !s.is_empty()) {
        return Err(bad(
            "suffix is not supported: the model has no fill-in-the-middle tokens",
            "suffix",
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
    if req.best_of.is_some_and(|b| b != n) {
        return Err(bad(
            "best_of other than n is not supported",
            "best_of",
            "unsupported_parameter",
        ));
    }
    let logprobs = match req.logprobs {
        Some(k) if k > 5 => {
            return Err(bad(
                "logprobs must be between 0 and 5",
                "logprobs",
                "invalid_logprobs",
            ));
        }
        other => other.map(|k| k as u8),
    };
    let echo = req.echo.unwrap_or(false);
    if echo && logprobs.is_some() {
        return Err(bad(
            "echo with logprobs needs prompt logprobs, which are not computed",
            "echo",
            "unsupported_parameter",
        ));
    }
    let max_tokens = req.max_tokens.map_or(DEFAULT_MAX_TOKENS, |v| v as usize);
    if max_tokens == 0 && !echo {
        return Err(bad(
            "max_tokens must be greater than 0",
            "max_tokens",
            "invalid_max_tokens",
        ));
    }
    let max_tokens = check_max_tokens(&state, max_tokens, "max_tokens")?;
    let sampling = sampling(&SamplingIn {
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
    let stop = stop_sequences(req.stop.take(), None, "stop")?;
    let include_usage = req
        .stream_options
        .as_ref()
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let cancel = CancelToken::new();
    let mut streams = Vec::new();
    let mut choices = Vec::new();
    for (p, prompt) in prompts.iter().enumerate() {
        let request = GenerateRequest {
            model: model.clone(),
            max_tokens,
            sampling: sampling.clone(),
            stop: stop.clone(),
            logprobs,
            prompt: Some(prompt.clone()),
            cancel: cancel.clone(),
            ..GenerateRequest::default()
        };
        for (i, stream) in start_choices(&state, &request, n)?.into_iter().enumerate() {
            let index = (p as u32) * n + i as u32;
            streams.push(stream.map(move |(_, item)| (index, item)).boxed());
            choices.push(TextChoice {
                text: if echo { prompt.clone() } else { String::new() },
                ..TextChoice::default()
            });
        }
    }
    let merged: Merged = futures_util::stream::select_all(streams).boxed();
    let meta = Meta {
        id: state.ids.next("cmpl-"),
        created: state.created_at(),
        model,
    };
    if req.stream.unwrap_or(false) {
        return Ok(completion_sse(
            meta,
            choices,
            merged,
            include_usage,
            echo,
            n,
        ));
    }

    let mut merged = merged;
    while let Some((index, item)) = merged.next().await {
        let choice = &mut choices[index as usize];
        match item.map_err(|e| ApiError::from_backend(&e))? {
            Delta::Text(t) => choice.text.push_str(&t),
            Delta::Logprobs(lp) => choice.logprobs.get_or_insert_with(Vec::new).extend(lp),
            Delta::Done {
                finish_reason,
                usage,
            } => {
                choice.finish = Some(finish_reason);
                choice.usage = Some(usage);
            }
        }
    }
    if choices.iter().any(|c| c.finish.is_none()) {
        return Err(ApiError::server_error(
            "engine stream ended without a terminal event",
        ));
    }
    let usage = usage_of(&choices, n);
    Ok(Json(Completion {
        id: meta.id,
        object: "text_completion",
        created: meta.created,
        model: meta.model,
        choices: choices
            .into_iter()
            .enumerate()
            .map(|(index, c)| CompletionChoice {
                text: c.text,
                index: index as u32,
                logprobs: c.logprobs.as_deref().map(|lp| legacy_logprobs(lp, 0)),
                finish_reason: Some(c.finish.unwrap_or(FinishReason::Stop).as_str()),
            })
            .collect(),
        usage: Some(ChatUsage::from(usage)),
    })
    .into_response())
}

/// Prompt tokens are counted once per prompt; completion tokens summed.
fn usage_of(choices: &[TextChoice], n: u32) -> Usage {
    let mut usage = Usage::default();
    for (i, c) in choices.iter().enumerate() {
        let u = c.usage.unwrap_or_default();
        if (i as u32).is_multiple_of(n) {
            usage.input_tokens += u.input_tokens;
            usage.cached_tokens += u.cached_tokens;
        }
        usage.output_tokens += u.output_tokens;
    }
    usage
}

#[derive(Default)]
struct TextChoice {
    text: String,
    logprobs: Option<Vec<TokenLogprob>>,
    finish: Option<FinishReason>,
    usage: Option<Usage>,
    offset: usize,
}

#[derive(Serialize)]
struct Completion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<CompletionChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<ChatUsage>,
}

#[derive(Serialize)]
struct CompletionChoice {
    text: String,
    index: u32,
    logprobs: Option<LegacyLogprobs>,
    finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
struct LegacyLogprobs {
    tokens: Vec<String>,
    token_logprobs: Vec<f32>,
    top_logprobs: Vec<serde_json::Map<String, Value>>,
    text_offset: Vec<usize>,
}

fn legacy_logprobs(lp: &[TokenLogprob], start: usize) -> LegacyLogprobs {
    let mut offset = start;
    let mut out = LegacyLogprobs {
        tokens: Vec::with_capacity(lp.len()),
        token_logprobs: Vec::with_capacity(lp.len()),
        top_logprobs: Vec::with_capacity(lp.len()),
        text_offset: Vec::with_capacity(lp.len()),
    };
    for t in lp {
        out.tokens.push(t.token.clone());
        out.token_logprobs.push(finite(t.logprob));
        out.top_logprobs.push(
            t.top
                .iter()
                .map(|a| (a.token.clone(), Value::from(finite(a.logprob) as f64)))
                .collect(),
        );
        out.text_offset.push(offset);
        offset += t.token.len();
    }
    out
}

struct Meta {
    id: String,
    created: u64,
    model: String,
}

impl Meta {
    fn frame(&self, choices: Vec<CompletionChoice>, usage: Option<ChatUsage>) -> Bytes {
        sse::json_frame(&Completion {
            id: self.id.clone(),
            object: "text_completion",
            created: self.created,
            model: self.model.clone(),
            choices,
            usage,
        })
    }
}

struct TextStream {
    meta: Meta,
    choices: Vec<TextChoice>,
    merged: Merged,
    include_usage: bool,
    echo: bool,
    n: usize,
    per_prompt: u32,
    pending: VecDeque<Bytes>,
    started: bool,
    done: bool,
}

fn completion_sse(
    meta: Meta,
    choices: Vec<TextChoice>,
    merged: Merged,
    include_usage: bool,
    echo: bool,
    per_prompt: u32,
) -> Response {
    let n = choices.len();
    let state = TextStream {
        meta,
        choices,
        merged,
        include_usage,
        echo,
        n,
        per_prompt,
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
                if st.echo {
                    for index in 0..st.n {
                        let text = std::mem::take(&mut st.choices[index].text);
                        st.choices[index].offset = text.len();
                        let frame = st.meta.frame(
                            vec![CompletionChoice {
                                text,
                                index: index as u32,
                                logprobs: None,
                                finish_reason: None,
                            }],
                            None,
                        );
                        st.pending.push_back(frame);
                    }
                }
                continue;
            }
            match st.merged.next().await {
                Some((index, Ok(delta))) => {
                    let choice = &mut st.choices[index as usize];
                    let (text, finish) = match delta {
                        Delta::Logprobs(lp) => {
                            choice.logprobs.get_or_insert_with(Vec::new).extend(lp);
                            continue;
                        }
                        Delta::Text(t) => (t, None),
                        Delta::Done {
                            finish_reason,
                            usage,
                        } => {
                            choice.finish = Some(finish_reason);
                            choice.usage = Some(usage);
                            (String::new(), Some(finish_reason.as_str()))
                        }
                    };
                    let logprobs = choice
                        .logprobs
                        .take()
                        .map(|lp| legacy_logprobs(&lp, choice.offset));
                    choice.offset += text.len();
                    let frame = st.meta.frame(
                        vec![CompletionChoice {
                            text,
                            index,
                            logprobs,
                            finish_reason: finish,
                        }],
                        None,
                    );
                    st.pending.push_back(frame);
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
                        let usage = usage_of(&st.choices, st.per_prompt);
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
