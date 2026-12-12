//! A short benchmark against the running server: prefill at about 4k and 16k
//! tokens (time to the first token), 256 tokens of decode, and an agent
//! trace: a coding-agent system prompt with tool definitions and code, then
//! three turns of one conversation, the way an agent sends them. Its first
//! turn is cold; the later ones show what the prefix cache saves. Prompts
//! start with a random tag, so the cache cannot answer from an earlier run.
//! Results are kept per profile in `bench.json` in the app data folder.

use crate::app::App;
use crate::chat;
use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicBool;
use tauri::ipc::Channel;
use tauri::{AppHandle, Manager};

const KEEP: usize = 30;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Result {
    pub at: u64,
    pub profile: String,
    pub model: String,
    pub prefill: Vec<Prefill>,
    pub decode_tps: Option<f64>,
    pub decode_tokens: u64,
    #[serde(default)]
    pub agent: Option<Agent>,
}

/// Time to the first token over the turns of one agent conversation.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Agent {
    /// Prompt tokens of the first turn.
    pub tokens: u64,
    /// First turn: nothing cached.
    pub cold_ttft_ms: u64,
    /// The later turns, in order.
    pub warm_ttft_ms: Vec<u64>,
    /// Cached over prompt tokens of the last turn, when the server reports it.
    pub cached_ratio: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Prefill {
    pub tokens: u64,
    pub ttft_ms: u64,
    pub tps: f64,
}

/// About `tokens` tokens of varied English text behind a tag that differs
/// from run to run.
pub fn filler(tokens: usize, tag: &str) -> String {
    const WORDS: [&str; 24] = [
        "river", "copper", "lantern", "orbit", "maple", "signal", "harbor", "violet", "engine",
        "meadow", "quartz", "thunder", "pocket", "glacier", "ribbon", "falcon", "cobalt", "summit",
        "velvet", "canyon", "ember", "willow", "prism", "tundra",
    ];
    let mut out = format!("[{tag}] Read these notes, then answer the question at the end.\n");
    let mut i = 0usize;
    while out.len() / 4 < tokens {
        let a = WORDS[i % WORDS.len()];
        let b = WORDS[(i * 7 + 3) % WORDS.len()];
        let c = WORDS[(i * 13 + 5) % WORDS.len()];
        out.push_str(&format!(
            "Note {i}: the {a} near the {b} keeps {} {c}s. ",
            i % 97
        ));
        i += 1;
    }
    out.push_str("\nQuestion: how many notes are there? Answer with one number.");
    out
}

/// About `tokens` tokens of a coding agent's system prompt: rules, tool
/// definitions and source files, behind a tag that differs from run to run.
pub fn agent_prompt(tokens: usize, tag: &str) -> String {
    let mut out = format!(
        "[{tag}] You are a coding agent working in a Rust repository. Read files before editing them, \
         keep changes small, run the tests after every change and report what you did.\n\n# Tools\n"
    );
    for (name, what) in [
        ("read_file", "Read a file. Arguments: path, offset, limit."),
        (
            "edit_file",
            "Replace exact text in a file. Arguments: path, old_text, new_text.",
        ),
        (
            "run",
            "Run a shell command in the repository. Arguments: command, timeout_s.",
        ),
        (
            "search",
            "Search the repository with a regular expression. Arguments: pattern, glob.",
        ),
    ] {
        out.push_str(&format!(
            "{{\"type\":\"function\",\"function\":{{\"name\":\"{name}\",\"description\":\"{what}\",\"parameters\":{{\"type\":\"object\"}}}}}}\n"
        ));
    }
    out.push_str("\n# Files\n");
    let mut i = 0usize;
    while out.len() / 4 < tokens {
        if i.is_multiple_of(12) {
            out.push_str(&format!("\n// file: src/module_{}.rs\n", i / 12));
        }
        out.push_str(&format!(
            "/// Returns the {i}th step of the schedule, or None past the end.\npub fn step_{i}(xs: &[u32], k: usize) -> Option<u32> {{\n    let v = xs.get(k.checked_add({})?)?;\n    Some(v.wrapping_mul({}) ^ {})\n}}\n",
            i % 7,
            i % 31 + 3,
            i * 17 % 1000
        ));
        i += 1;
    }
    out
}

/// Three turns of one conversation over the agent prompt, 32 tokens each.
async fn agent_trace(
    base: &str,
    key: &str,
    model: &str,
    tag: &str,
    state: &App,
    never: &AtomicBool,
) -> std::result::Result<Agent, String> {
    let mut messages =
        vec![serde_json::json!({ "role": "system", "content": agent_prompt(6000, tag) })];
    let mut out = Agent::default();
    for (t, q) in [
        "List three functions defined above and what they return, briefly.",
        "Pick one of them and point out a possible edge case.",
        "Summarize that edge case in one sentence.",
    ]
    .into_iter()
    .enumerate()
    {
        messages.push(serde_json::json!({ "role": "user", "content": q }));
        let body = serde_json::json!({
            "model": model,
            "messages": messages,
            "max_tokens": 32,
            "temperature": 0,
            "reasoning_effort": "none",
        });
        state.touch();
        let mut text = String::new();
        let s = chat::stream(base, key, "bench", body, never, |c, _| text.push_str(c)).await?;
        let ttft = s.ttft.ok_or("the server sent no token")?.as_millis() as u64;
        if t == 0 {
            out.tokens = s.prompt_tokens.unwrap_or(0);
            out.cold_ttft_ms = ttft;
        } else {
            out.warm_ttft_ms.push(ttft);
            out.cached_ratio = match (s.cached_tokens, s.prompt_tokens) {
                (Some(c), Some(p)) if p > 0 => Some(c as f64 / p as f64),
                _ => None,
            };
        }
        messages.push(serde_json::json!({ "role": "assistant", "content": text }));
    }
    Ok(out)
}

fn path(app: &AppHandle) -> std::path::PathBuf {
    app.state::<App>().data_dir.join("bench.json")
}

pub fn load(app: &AppHandle) -> Vec<Result> {
    std::fs::read(path(app))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
pub enum Event {
    Step { text: String },
    Done { result: Result },
    Error { message: String },
}

#[tauri::command]
pub async fn bench_history(app: AppHandle) -> std::result::Result<Vec<Result>, String> {
    Ok(load(&app))
}

#[tauri::command]
pub async fn bench_run(
    app: AppHandle,
    on_event: Channel<Event>,
) -> std::result::Result<(), String> {
    let send = |e: Event| {
        let _ = on_event.send(e);
    };
    match run_and_keep(&app, &send).await {
        Ok(result) => send(Event::Done { result }),
        Err(message) => send(Event::Error { message }),
    }
    Ok(())
}

/// Runs the benchmark and keeps the result with the last runs.
pub async fn run_and_keep(
    app: &AppHandle,
    send: &(dyn Fn(Event) + Send + Sync),
) -> std::result::Result<Result, String> {
    let result = run(app, &send).await?;
    let mut all = load(app);
    all.push(result.clone());
    if all.len() > KEEP {
        all.drain(..all.len() - KEEP);
    }
    let _ = crate::config::write_private(&path(app), &serde_json::to_vec_pretty(&all).unwrap());
    Ok(result)
}

async fn run(app: &AppHandle, send: &impl Fn(Event)) -> std::result::Result<Result, String> {
    let state = app.state::<App>();
    let never = AtomicBool::new(false);
    let (base, key, model) =
        chat::ensure_server(app, &never, |t| send(Event::Step { text: t.into() })).await?;
    let cfg = state.store.get();
    let tag = format!(
        "{:x}",
        crate::watch::unix_now() ^ u64::from(std::process::id())
    );
    let mut result = Result {
        at: crate::watch::unix_now(),
        profile: cfg.active_profile.clone(),
        model: model.clone(),
        ..Default::default()
    };
    for (i, size) in [4096usize, 16384].into_iter().enumerate() {
        send(Event::Step {
            text: format!("Prefill, about {}k tokens...", size / 1024),
        });
        let body = serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": filler(size, &format!("{tag}-{i}")) }],
            "max_tokens": 1,
            "temperature": 0,
            "reasoning_effort": "none",
        });
        state.touch();
        let s = chat::stream(&base, &key, "bench", body, &never, |_, _| {}).await?;
        let ttft = s.ttft.ok_or("the server sent no token")?;
        let tokens = s.prompt_tokens.unwrap_or((size as u64) * 9 / 10);
        result.prefill.push(Prefill {
            tokens,
            ttft_ms: ttft.as_millis() as u64,
            tps: tokens as f64 / ttft.as_secs_f64().max(1e-3),
        });
    }
    send(Event::Step {
        text: "Decode, 256 tokens...".into(),
    });
    let body = serde_json::json!({
        "model": model,
        "messages": [{ "role": "user", "content": format!("[{tag}-d] Count from 1 to 400, one number per line, nothing else.") }],
        "max_tokens": 256,
        "temperature": 0,
        "reasoning_effort": "none",
    });
    state.touch();
    let s = chat::stream(&base, &key, "bench", body, &never, |_, _| {}).await?;
    state.touch();
    result.decode_tps = s.decode_tps();
    result.decode_tokens = s.tokens();
    send(Event::Step {
        text: "Agent trace: three turns of one conversation...".into(),
    });
    result.agent =
        Some(agent_trace(&base, &key, &model, &format!("{tag}-a"), &state, &never).await?);
    state.touch();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_prompt_carries_tools_and_code() {
        let p = agent_prompt(6000, "t1");
        assert!(p.starts_with("[t1] You are a coding agent"));
        assert!(p.contains("\"name\":\"edit_file\"") && p.contains("pub fn step_0("));
        assert!((24_000..25_000).contains(&p.len()), "{}", p.len());
    }

    #[test]
    fn filler_is_about_the_size_asked_and_tagged() {
        let f = filler(4096, "abc");
        assert!(f.starts_with("[abc]"));
        assert!((16_000..17_500).contains(&f.len()), "{}", f.len());
    }
}
