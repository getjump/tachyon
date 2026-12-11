//! A short benchmark against the running server: prefill at about 4k and 16k
//! tokens (time to the first token) and 256 tokens of decode. Prompts start
//! with a random tag, so the prefix cache cannot answer them. Results are
//! kept per profile in `bench.json` in the app data folder.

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
        "river", "copper", "lantern", "orbit", "maple", "signal", "harbor", "violet", "engine", "meadow", "quartz", "thunder",
        "pocket", "glacier", "ribbon", "falcon", "cobalt", "summit", "velvet", "canyon", "ember", "willow", "prism", "tundra",
    ];
    let mut out = format!("[{tag}] Read these notes, then answer the question at the end.\n");
    let mut i = 0usize;
    while out.len() / 4 < tokens {
        let a = WORDS[i % WORDS.len()];
        let b = WORDS[(i * 7 + 3) % WORDS.len()];
        let c = WORDS[(i * 13 + 5) % WORDS.len()];
        out.push_str(&format!("Note {i}: the {a} near the {b} keeps {} {c}s. ", i % 97));
        i += 1;
    }
    out.push_str("\nQuestion: how many notes are there? Answer with one number.");
    out
}

fn path(app: &AppHandle) -> std::path::PathBuf {
    app.state::<App>().data_dir.join("bench.json")
}

pub fn load(app: &AppHandle) -> Vec<Result> {
    std::fs::read(path(app)).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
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
pub async fn bench_run(app: AppHandle, on_event: Channel<Event>) -> std::result::Result<(), String> {
    let send = |e: Event| {
        let _ = on_event.send(e);
    };
    let out = run(&app, &send).await;
    match out {
        Ok(result) => {
            let mut all = load(&app);
            all.push(result.clone());
            if all.len() > KEEP {
                all.drain(..all.len() - KEEP);
            }
            let _ = crate::config::write_private(&path(&app), &serde_json::to_vec_pretty(&all).unwrap());
            send(Event::Done { result });
        }
        Err(message) => send(Event::Error { message }),
    }
    Ok(())
}

async fn run(app: &AppHandle, send: &impl Fn(Event)) -> std::result::Result<Result, String> {
    let state = app.state::<App>();
    let never = AtomicBool::new(false);
    let (base, key, model) = chat::ensure_server(app, &never, |t| send(Event::Step { text: t.into() })).await?;
    let cfg = state.store.get();
    let tag = format!("{:x}", crate::watch::unix_now() ^ u64::from(std::process::id()));
    let mut result = Result {
        at: crate::watch::unix_now(),
        profile: cfg.active_profile.clone(),
        model: model.clone(),
        ..Default::default()
    };
    for (i, size) in [4096usize, 16384].into_iter().enumerate() {
        send(Event::Step { text: format!("Prefill, about {}k tokens...", size / 1024) });
        let body = serde_json::json!({
            "model": model,
            "messages": [{ "role": "user", "content": filler(size, &format!("{tag}-{i}")) }],
            "max_tokens": 1,
            "temperature": 0,
            "reasoning_effort": "none",
        });
        state.touch();
        let s = chat::stream(&base, &key, body, &never, |_, _| {}).await?;
        let ttft = s.ttft.ok_or("the server sent no token")?;
        let tokens = s.prompt_tokens.unwrap_or((size as u64) * 9 / 10);
        result.prefill.push(Prefill {
            tokens,
            ttft_ms: ttft.as_millis() as u64,
            tps: tokens as f64 / ttft.as_secs_f64().max(1e-3),
        });
    }
    send(Event::Step { text: "Decode, 256 tokens...".into() });
    let body = serde_json::json!({
        "model": model,
        "messages": [{ "role": "user", "content": format!("[{tag}-d] Count from 1 to 400, one number per line, nothing else.") }],
        "max_tokens": 256,
        "temperature": 0,
        "reasoning_effort": "none",
    });
    state.touch();
    let s = chat::stream(&base, &key, body, &never, |_, _| {}).await?;
    state.touch();
    result.decode_tps = s.decode_tps();
    result.decode_tokens = s.tokens();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filler_is_about_the_size_asked_and_tagged() {
        let f = filler(4096, "abc");
        assert!(f.starts_with("[abc]"));
        assert!((16_000..17_500).contains(&f.len()), "{}", f.len());
    }
}
