//! Streaming Chat Completions for the chat page, the quick prompt and the
//! benchmark. The webview cannot reach the server itself (its CSP allows only
//! IPC, and a remote server needs the share token), so requests go through
//! here and come back as events on a channel.

#[cfg(desktop)]
use crate::app::{self, App};
#[cfg(desktop)]
use crate::server::Phase;
use serde::{Deserialize, Serialize};
#[cfg(desktop)]
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
#[cfg(desktop)]
use tauri::ipc::Channel;
#[cfg(desktop)]
use tauri::{AppHandle, Manager};

#[cfg(desktop)]
pub(crate) mod search;

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Event {
    Status {
        text: String,
    },
    Delta {
        content: String,
        reasoning: String,
    },
    #[cfg(desktop)]
    Search {
        report: search::Report,
    },
    Done {
        tokens: Option<u64>,
        ms: u64,
        ttft_ms: Option<u64>,
        tps: Option<f64>,
    },
    Error {
        message: String,
    },
}

#[cfg(desktop)]
#[derive(Deserialize)]
pub struct Request {
    pub id: u64,
    pub messages: Vec<serde_json::Value>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
    /// `none`, `low`, `medium` or `high`; empty keeps the server default.
    pub reasoning: Option<String>,
    /// A cloud model (`crate::cloud`) instead of the server's.
    #[serde(default)]
    pub model: Option<String>,
    pub search: Option<search::Mode>,
}

/// What one streamed request saw.
#[derive(Debug, Default)]
pub struct Stats {
    pub ttft: Option<Duration>,
    pub last: Option<Duration>,
    pub chunks: u64,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    /// Prompt tokens the prefix cache served.
    pub cached_tokens: Option<u64>,
    /// Why the answer ended (`finish_reason`): `stop`, `length`...
    pub finish: Option<String>,
}

impl Stats {
    pub fn tokens(&self) -> u64 {
        self.completion_tokens.unwrap_or(self.chunks)
    }
    /// Decode speed between the first and the last token.
    pub fn decode_tps(&self) -> Option<f64> {
        let (a, b) = (self.ttft?, self.last?);
        let n = self.tokens();
        let dt = (b - a).as_secs_f64();
        (n > 1 && dt > 0.0).then(|| (n - 1) as f64 / dt)
    }
}

/// One `data:` line of a Chat Completions stream.
#[derive(Debug, PartialEq)]
pub enum Sse {
    Delta {
        content: String,
        reasoning: String,
    },
    Usage {
        prompt: Option<u64>,
        completion: Option<u64>,
        cached: Option<u64>,
    },
    Error(String),
    Done,
    Skip,
}

pub fn parse_line(line: &str) -> Sse {
    let Some(data) = line.strip_prefix("data:") else {
        return Sse::Skip;
    };
    let data = data.trim();
    if data == "[DONE]" {
        return Sse::Done;
    }
    let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
        return Sse::Skip;
    };
    if let Some(e) = v.get("error") {
        return Sse::Error(
            e["message"]
                .as_str()
                .unwrap_or("the server reported an error")
                .to_string(),
        );
    }
    let d = &v["choices"][0]["delta"];
    let content = d["content"].as_str().unwrap_or("").to_string();
    let mut reasoning = d["reasoning_content"]
        .as_str()
        .or(d["reasoning"].as_str())
        .unwrap_or("")
        .to_string();
    // OpenRouter documents its reasoning as these blocks; the plain field
    // above, when it comes too, carries the same text.
    if reasoning.is_empty()
        && let Some(blocks) = d["reasoning_details"].as_array()
    {
        reasoning = blocks.iter().filter_map(|b| b["text"].as_str()).collect();
    }
    if content.is_empty() && reasoning.is_empty() {
        if v["usage"].is_object() {
            let u = &v["usage"];
            return Sse::Usage {
                prompt: u["prompt_tokens"].as_u64(),
                completion: u["completion_tokens"].as_u64(),
                cached: u["prompt_tokens_details"]["cached_tokens"].as_u64(),
            };
        }
        return Sse::Skip;
    }
    Sse::Delta { content, reasoning }
}

/// Why the answer ended, when line `line` says (`finish_reason`); most say
/// nothing, and only those that name it are read again.
fn finish_of(line: &str) -> Option<String> {
    if !line.contains("\"finish_reason\"") || line.contains("\"finish_reason\":null") {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(line.strip_prefix("data:")?.trim()).ok()?;
    v["choices"][0]["finish_reason"].as_str().map(String::from)
}

/// Posts a streaming request and calls `on_delta` for every piece of text.
/// Returns when the stream ends, fails or `cancel` is set; dropping the
/// response closes the connection, which cancels the generation.
pub async fn stream(
    base: &str,
    key: &str,
    client: &str,
    body: serde_json::Value,
    cancel: &AtomicBool,
    on_delta: impl FnMut(&str, &str),
) -> Result<Stats, String> {
    let req = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .bearer_auth(key)
        // The server's per-client metrics keep this app's own traffic apart.
        .header("x-tachyon-client", client);
    stream_request(req, body, cancel, on_delta).await
}

/// [`stream`] for a request already addressed and authorized: a cloud
/// provider's (`crate::cloud`).
pub async fn stream_request(
    req: reqwest::RequestBuilder,
    mut body: serde_json::Value,
    cancel: &AtomicBool,
    mut on_delta: impl FnMut(&str, &str),
) -> Result<Stats, String> {
    use futures_util::StreamExt;
    body["stream"] = true.into();
    body["stream_options"] = serde_json::json!({ "include_usage": true });
    let t0 = Instant::now();
    let resp = req
        .json(&body)
        .timeout(Duration::from_secs(3600))
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    if !resp.status().is_success() {
        let status = resp.status();
        let v: serde_json::Value = resp.json().await.unwrap_or_default();
        return Err(v["error"]["message"]
            .as_str()
            .map(String::from)
            .unwrap_or_else(|| format!("the server answered {status}")));
    }
    if let Some(width) = body["trajectory_width"].as_u64()
        && resp
            .headers()
            .get("x-tachyon-trajectory-width")
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse().ok())
            != Some(width)
    {
        return Err("The server did not confirm trajectory_width. Update the Tachyon server or choose Answers search.".into());
    }
    let mut stats = Stats::default();
    let mut buf: Vec<u8> = Vec::new();
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        buf.extend_from_slice(&chunk.map_err(|e| format!("stream broke: {e}"))?);
        while let Some(i) = buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = buf.drain(..=i).collect();
            let line = String::from_utf8_lossy(&line);
            let line = line.trim_end();
            if let Some(f) = finish_of(line) {
                stats.finish = Some(f);
            }
            match parse_line(line) {
                Sse::Delta { content, reasoning } => {
                    let now = t0.elapsed();
                    stats.ttft.get_or_insert(now);
                    stats.last = Some(now);
                    stats.chunks += 1;
                    on_delta(&content, &reasoning);
                }
                Sse::Usage {
                    prompt,
                    completion,
                    cached,
                } => {
                    stats.prompt_tokens = prompt.or(stats.prompt_tokens);
                    stats.completion_tokens = completion.or(stats.completion_tokens);
                    stats.cached_tokens = cached.or(stats.cached_tokens);
                }
                Sse::Error(e) => return Err(e),
                Sse::Done => return Ok(stats),
                Sse::Skip => {}
            }
        }
    }
    Ok(stats)
}

/// The address and key of a server that answers, starting the local one
/// when it is stopped. `status` hears what is going on meanwhile.
#[cfg(desktop)]
pub async fn ensure_server(
    app: &AppHandle,
    cancel: &AtomicBool,
    status: impl Fn(&str),
) -> Result<(String, String, String), String> {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let remote = !app::remote_base(&cfg.remote_url).is_empty();
    let mut started = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Stopped.".into());
        }
        let v = state.server.view();
        match v.phase {
            Phase::Ready | Phase::External => {
                let base = if v.base_url.is_empty() {
                    state.base_url(&cfg)
                } else {
                    v.base_url
                };
                let model = if v.model_id.is_empty() {
                    crate::settings::model_id(&cfg.profile())
                } else {
                    v.model_id
                };
                return Ok((base, state.api_key(&cfg), model));
            }
            _ if remote => return Err("The remote server does not answer.".into()),
            Phase::Starting => {}
            Phase::Stopping => status("Waiting for the server to stop..."),
            Phase::Stopped | Phase::Failed if started => {
                return Err("The server stopped while loading; see the log.".into());
            }
            Phase::Stopped | Phase::Failed => {
                let out = app::start_server_quiet(&state, false)?;
                if !out.started {
                    return Err(format!(
                        "{} Start the server from the Server page.",
                        out.warnings.join(" ")
                    ));
                }
                started = true;
                status("Loading the model...");
            }
        }
        tokio::time::sleep(Duration::from_millis(300)).await;
    }
}

#[cfg(desktop)]
#[tauri::command]
pub async fn chat_send(
    app: AppHandle,
    req: Request,
    on_event: Channel<Event>,
) -> Result<(), String> {
    let state = app.state::<App>();
    let cancel = Arc::new(AtomicBool::new(false));
    state.chats.lock().unwrap().insert(req.id, cancel.clone());
    let send = |e: Event| {
        if on_event.send(e).is_err() {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let out = async {
        if let Some(id) = req.model.as_deref().filter(|m| crate::cloud::is_cloud(m)) {
            let cloud = app.state::<crate::cloud::Cloud>();
            let t0 = Instant::now();
            send(Event::Status {
                text: "Asking the cloud model...".into(),
            });
            let ask = crate::cloud::Ask {
                messages: req.messages.clone(),
                thinking: req.reasoning.clone().unwrap_or_default(),
                max_tokens: req.max_tokens,
                temperature: req.temperature,
            };
            match req.search {
                Some(search::Mode::Answers(width)) => {
                    let plan = cloud.search_plan(id, ask).await?;
                    return plan.run(width, &cancel, send).await;
                }
                Some(search::Mode::Tokens(_)) => {
                    return Err("Token search needs a Tachyon MLX server.".into());
                }
                None => {}
            }
            let stats = cloud
                .answer(id, ask, &cancel, |c, r| {
                    send(Event::Delta {
                        content: c.into(),
                        reasoning: r.into(),
                    })
                })
                .await?;
            send(Event::Done {
                tokens: Some(stats.tokens()),
                ms: t0.elapsed().as_millis() as u64,
                ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
                tps: stats.decode_tps(),
            });
            return Ok(());
        }
        let (base, key, model) =
            ensure_server(&app, &cancel, |t| send(Event::Status { text: t.into() })).await?;
        let mut body = serde_json::json!({ "model": model, "messages": req.messages });
        if let Some(t) = req.temperature {
            body["temperature"] = t.into();
        }
        if let Some(m) = req.max_tokens.filter(|m| *m > 0) {
            body["max_tokens"] = m.into();
        }
        if let Some(r) = req.reasoning.as_deref().filter(|r| !r.is_empty()) {
            body["reasoning_effort"] = r.into();
        }
        state.touch();
        match req.search {
            Some(search::Mode::Answers(width)) => {
                let post = reqwest::Client::new()
                    .post(format!("{base}/v1/chat/completions"))
                    .bearer_auth(&key)
                    .header("x-tachyon-client", "chat");
                let plan = search::Plan::new(post, body, "tachyon")?;
                let result = plan.run(width, &cancel, send).await;
                state.touch();
                return result;
            }
            Some(search::Mode::Tokens(width)) => {
                body["trajectory_width"] = width.into();
                body["temperature"] = 0.into();
                send(Event::Status {
                    text: format!("Searching up to {width} token paths..."),
                });
            }
            None => {}
        }
        let t0 = Instant::now();
        let stats = stream(&base, &key, "chat", body, &cancel, |c, r| {
            send(Event::Delta {
                content: c.into(),
                reasoning: r.into(),
            })
        })
        .await?;
        state.touch();
        send(Event::Done {
            tokens: Some(stats.tokens()),
            ms: t0.elapsed().as_millis() as u64,
            ttft_ms: stats.ttft.map(|d| d.as_millis() as u64),
            tps: stats.decode_tps(),
        });
        Ok::<(), String>(())
    }
    .await;
    state.chats.lock().unwrap().remove(&req.id);
    if let Err(message) = out {
        send(Event::Error { message });
    }
    Ok(())
}

#[cfg(desktop)]
#[tauri::command]
pub async fn chat_stop(app: AppHandle, id: u64) -> Result<(), String> {
    if let Some(c) = app.state::<App>().chats.lock().unwrap().get(&id) {
        c.store(true, Ordering::Relaxed);
    }
    Ok(())
}

#[cfg(desktop)]
fn chats_file(app: &AppHandle) -> std::path::PathBuf {
    app.state::<App>().data_dir.join("chats.json")
}

#[cfg(desktop)]
#[tauri::command]
pub async fn chats_load(app: AppHandle) -> Result<serde_json::Value, String> {
    if !app.state::<App>().store.get().chat_save {
        return Ok(serde_json::Value::Null);
    }
    Ok(std::fs::read(chats_file(&app))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or(serde_json::Value::Null))
}

/// Keeps the chats on disk while saving is on; turning it off deletes the file.
#[cfg(desktop)]
#[tauri::command]
pub async fn chats_store(app: AppHandle, chats: serde_json::Value) -> Result<(), String> {
    let path = chats_file(&app);
    if !app.state::<App>().store.get().chat_save {
        let _ = std::fs::remove_file(&path);
        return Ok(());
    }
    crate::config::write_private(&path, &serde_json::to_vec(&chats).unwrap())
        .map_err(|e| format!("cannot save chats: {e}"))
}

#[cfg(desktop)]
#[tauri::command]
pub async fn clipboard_set(text: String) -> Result<(), String> {
    crate::sys::copy_to_clipboard(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(desktop)]
    #[test]
    fn invalid_search_budgets_do_not_become_single_answers() {
        for search in ["answers:0", "answers:9", "tokens:16", "other"] {
            let request = serde_json::json!({"id":1, "messages":[], "search":search});
            assert!(
                serde_json::from_value::<Request>(request).is_err(),
                "{search}"
            );
        }
    }

    #[test]
    fn sse_lines_parse() {
        assert_eq!(parse_line("data: [DONE]"), Sse::Done);
        assert_eq!(parse_line(": keepalive"), Sse::Skip);
        assert_eq!(
            parse_line(r#"data: {"choices":[{"delta":{"content":"hi"}}]}"#),
            Sse::Delta {
                content: "hi".into(),
                reasoning: String::new()
            }
        );
        assert_eq!(
            parse_line(r#"data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}"#),
            Sse::Delta {
                content: String::new(),
                reasoning: "hmm".into()
            }
        );
        assert_eq!(
            parse_line(
                r#"data: {"choices":[],"usage":{"prompt_tokens":5,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":3}}}"#
            ),
            Sse::Usage {
                prompt: Some(5),
                completion: Some(7),
                cached: Some(3)
            }
        );
        assert_eq!(
            parse_line(r#"data: {"error":{"message":"boom"}}"#),
            Sse::Error("boom".into())
        );
    }

    #[test]
    fn the_line_that_ends_an_answer_says_why() {
        assert_eq!(
            finish_of(r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}"#),
            Some("length".into())
        );
        assert_eq!(
            finish_of(r#"data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}"#),
            None
        );
        assert_eq!(
            finish_of(r#"data: {"choices":[{"delta":{"content":"a"}}]}"#),
            None
        );
    }

    #[test]
    fn decode_speed_skips_the_first_token() {
        let s = Stats {
            ttft: Some(Duration::from_millis(100)),
            last: Some(Duration::from_millis(1100)),
            chunks: 11,
            ..Default::default()
        };
        assert_eq!(s.decode_tps(), Some(10.0));
    }
}
