//! `tachyon-cli run OWNER/REPO[:REVISION]` (or a local directory): pull the
//! model when it is missing, print the memory plan, start the engine and
//! open an interactive chat. `--serve` runs only the server, like `serve`.
//!
//! The chat talks to the engine backend directly (no HTTP server in the
//! process): one generation per line of input, streamed token by token.
//! Ctrl-C during a generation cancels it and keeps the session; Ctrl-C at
//! the prompt, or a second Ctrl-C while a cancelled generation drains,
//! exits.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures_util::StreamExt;
use tachyon_serve::{Backend, Delta, GenerateRequest, Message, Role};

use crate::pull;

pub const USAGE: &str = "usage: tachyon-cli run OWNER/REPO[:REVISION] | DIR [--serve] [--backend BACKEND] [--model-id ID] [--tokenizer FILE] [--max-tokens N] [--force-load] [--addr HOST:PORT with --serve]";

const DEFAULT_MAX_TOKENS: usize = 1024;

/// Serve flags `run` forwards to `serve` in `--serve` mode, with values.
const VALUE_FLAGS: &[&str] = &[
    "--backend",
    "--model-id",
    "--tokenizer",
    "--addr",
    "--reasoning",
    "--api-token",
    "--ablation",
    "--ablation-default",
    "--max-queue",
    "--max-tokens-limit",
    "--max-body-mb",
    "--mcp-token",
    "--mcp-host",
    "--allow-host",
    "--allow-origin",
    "--mesh",
    "--mesh-split",
    "--mesh-mem-gb",
    "--mesh-balance",
];
/// Serve flags `run` forwards to `serve` in `--serve` mode, without values.
const BOOL_FLAGS: &[&str] = &["--mcp", "--mcp-control", "--nice", "--force-load"];
/// Forwarded flags chat mode understands; anything else shapes the HTTP
/// server, so chat refuses it and points at `--serve`.
const CHAT_ALLOWED: &[&str] = &[
    "--backend",
    "--model-id",
    "--tokenizer",
    "--force-load",
    "--ablation",
    "--ablation-default",
];

#[derive(Clone, Debug, PartialEq)]
enum Spec {
    /// A local checkpoint directory.
    Local(PathBuf),
    /// A Hugging Face repo id and revision to pull into the default
    /// checkpoint directory when missing.
    Hub { repo: String, revision: String },
}

/// Classify the positional argument: an existing directory (or a path
/// spelled like one: `./`, `/`, `~/`) is local; anything else must be a
/// Hugging Face id.
fn classify(spec: &str, is_dir: impl Fn(&Path) -> bool) -> Result<Spec, String> {
    let path_like = spec.starts_with('.') || spec.starts_with('/') || spec.starts_with('~');
    if path_like || is_dir(Path::new(spec)) {
        return Ok(Spec::Local(expand(spec)));
    }
    let (repo, revision) = pull::parse_spec(spec)?;
    Ok(Spec::Hub { repo, revision })
}

fn expand(spec: &str) -> PathBuf {
    if let Some(rest) = spec.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(spec)
}

/// Whether `dest` already holds repo at revision, so `run` need not pull:
/// a complete download manifest naming this repo and revision, or a
/// checkpoint with no manifest (downloaded by hand or with `hf`). A
/// manifest for another repo or revision, or an incomplete one, pulls.
fn hf_present(dest: &Path, repo: &str, revision: &str) -> bool {
    let manifest = dest.join(tachyon_hf::MANIFEST);
    match std::fs::read(&manifest) {
        Ok(bytes) => match serde_json::from_slice::<serde_json::Value>(&bytes) {
            Ok(v) => {
                v.get("complete").and_then(|c| c.as_bool()) == Some(true)
                    && v.get("repo").and_then(|r| r.as_str()) == Some(repo)
                    && v.get("revision").and_then(|r| r.as_str()) == Some(revision)
            }
            Err(_) => dest.join("config.json").is_file(),
        },
        Err(_) => dest.join("config.json").is_file(),
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
struct RunArgs {
    spec: Option<String>,
    serve_only: bool,
    backend: Option<String>,
    model_id: Option<String>,
    tokenizer: Option<PathBuf>,
    ablation: Option<PathBuf>,
    ablation_default: Option<bool>,
    force_load: bool,
    max_tokens: usize,
    max_tokens_set: bool,
    help: bool,
    /// Every serve flag as typed (flag and value), for `--serve` forwarding
    /// and for refusing server-only flags in chat mode.
    forward: Vec<String>,
}

fn parse_args(args: Vec<String>) -> Result<RunArgs, String> {
    let mut out = RunArgs {
        max_tokens: DEFAULT_MAX_TOKENS,
        ..RunArgs::default()
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--help" | "-h" => out.help = true,
            "--serve" => out.serve_only = true,
            "--max-tokens" => {
                let raw = it
                    .next()
                    .ok_or_else(|| "--max-tokens needs a value".to_string())?;
                out.max_tokens_set = true;
                out.max_tokens = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or_else(|| format!("--max-tokens needs a positive integer, got {raw:?}"))?;
            }
            "--force-load" => {
                out.force_load = true;
                out.forward.push(arg);
            }
            "--backend" | "--model-id" | "--tokenizer" | "--ablation" | "--ablation-default" => {
                let v = it.next().ok_or_else(|| format!("{arg} needs a value"))?;
                match arg.as_str() {
                    "--backend" => out.backend = Some(v.clone()),
                    "--model-id" => out.model_id = Some(v.clone()),
                    "--tokenizer" => out.tokenizer = Some(PathBuf::from(&v)),
                    "--ablation" => out.ablation = Some(PathBuf::from(&v)),
                    _ => {
                        out.ablation_default = Some(match v.as_str() {
                            "on" => true,
                            "off" => false,
                            other => {
                                return Err(format!(
                                    "--ablation-default must be on or off, got {other:?}"
                                ));
                            }
                        })
                    }
                }
                out.forward.push(arg);
                out.forward.push(v);
            }
            other if VALUE_FLAGS.contains(&other) => {
                let v = it.next().ok_or_else(|| format!("{other} needs a value"))?;
                out.forward.push(arg);
                out.forward.push(v);
            }
            other if BOOL_FLAGS.contains(&other) => out.forward.push(arg),
            other if other.starts_with("--model") => {
                return Err("--model is the run argument: tachyon-cli run DIR [flags]".to_string());
            }
            other if other.starts_with('-') => return Err(format!("unknown argument {other:?}")),
            other => {
                if out.spec.is_some() {
                    return Err(format!("unexpected argument {other:?}"));
                }
                out.spec = Some(other.to_string());
            }
        }
    }
    Ok(out)
}

const HELP: &str = "/exit or /quit leaves; Ctrl-C stops the current generation, again to leave\n";

/// The interactive chat. `lines` yields one user message per item (`None`
/// result or channel close ends the chat); `interrupts` yields once per
/// Ctrl-C. The first interrupt during a generation cancels it and drops
/// that turn; an interrupt at the prompt or during the drain after a
/// cancel ends the chat. Output goes to `out` as it is generated.
async fn chat_loop(
    backend: Arc<dyn Backend>,
    model_id: &str,
    max_tokens: usize,
    mut lines: tokio::sync::mpsc::UnboundedReceiver<String>,
    mut interrupts: tokio::sync::mpsc::UnboundedReceiver<()>,
    out: &mut impl Write,
) {
    let mut history: Vec<Message> = Vec::new();
    loop {
        let _ = write!(out, "> ");
        let _ = out.flush();
        let line = tokio::select! {
            line = lines.recv() => match line {
                Some(line) => line,
                None => return,
            },
            hit = interrupts.recv() => {
                if hit.is_none() {
                    interrupts = tokio::sync::mpsc::unbounded_channel().1;
                    continue;
                }
                let _ = writeln!(out, "^C");
                return;
            }
        };
        let text = line.trim().to_string();
        if text.is_empty() {
            continue;
        }
        match text.as_str() {
            "/exit" | "/quit" | "exit" | "quit" => return,
            "/help" => {
                let _ = write!(out, "{HELP}");
                continue;
            }
            _ => {}
        }
        history.push(Message::new(Role::User, text));
        match run_turn(
            &backend,
            model_id,
            max_tokens,
            &history,
            &mut interrupts,
            out,
        )
        .await
        {
            Turn::Done(assistant) => history.push(Message::new(Role::Assistant, assistant)),
            Turn::Stopped => {
                history.pop();
            }
            Turn::Failed => {
                history.pop();
            }
            Turn::Exit => return,
        }
    }
}

enum Turn {
    Done(String),
    /// Interrupted: partial output discarded, turn dropped.
    Stopped,
    /// The backend errored; turn dropped, chat continues.
    Failed,
    /// Second interrupt: leave the chat.
    Exit,
}

/// One streamed generation, printed as its deltas arrive. On interrupt:
/// cancel, note it, then drain what the backend still sends (a backend
/// that ignores cancellation drains until a second interrupt exits).
async fn run_turn(
    backend: &Arc<dyn Backend>,
    model_id: &str,
    max_tokens: usize,
    history: &[Message],
    interrupts: &mut tokio::sync::mpsc::UnboundedReceiver<()>,
    out: &mut impl Write,
) -> Turn {
    let cancel = tachyon_serve::CancelToken::new();
    let req = GenerateRequest {
        model: model_id.to_string(),
        messages: history.to_vec(),
        max_tokens,
        cancel: cancel.clone(),
        ..GenerateRequest::default()
    };
    let mut stream = match backend.stream(req) {
        Ok(stream) => stream,
        Err(e) => {
            let _ = writeln!(out, "[{e}]");
            return Turn::Failed;
        }
    };
    let mut assistant = String::new();
    loop {
        tokio::select! {
            delta = stream.next() => match delta {
                Some(Ok(Delta::Text(text))) => {
                    assistant.push_str(&text);
                    let _ = write!(out, "{text}");
                    let _ = out.flush();
                }
                Some(Ok(Delta::Logprobs(_))) => {}
                Some(Ok(Delta::Done { .. })) => {
                    let _ = writeln!(out);
                    return Turn::Done(assistant);
                }
                Some(Err(e)) => {
                    let _ = writeln!(out, "\n[{e}]");
                    return Turn::Failed;
                }
                None => {
                    let _ = writeln!(out);
                    return Turn::Done(assistant);
                }
            },
            hit = interrupts.recv() => {
                if hit.is_none() {
                    // Sender gone (tests): never interrupt again.
                    *interrupts = tokio::sync::mpsc::unbounded_channel().1;
                    continue;
                }
                cancel.cancel();
                let _ = writeln!(out, "\n[stopped]");
                loop {
                    tokio::select! {
                        delta = stream.next() => match delta {
                            None => return Turn::Stopped,
                            Some(Ok(Delta::Done { .. })) => return Turn::Stopped,
                            Some(Ok(_)) => {}
                            Some(Err(_)) => return Turn::Stopped,
                        },
                        hit = interrupts.recv() => {
                            if hit.is_some() {
                                return Turn::Exit;
                            }
                            *interrupts = tokio::sync::mpsc::unbounded_channel().1;
                        }
                    }
                }
            }
        }
    }
}

pub fn run() {
    let args = std::env::args().skip(2).collect();
    let args = parse_args(args).unwrap_or_else(|e| {
        eprintln!("tachyon run: {e}");
        eprintln!("{USAGE}");
        std::process::exit(2);
    });
    if args.help {
        println!("{USAGE}");
        println!(
            "Pulls OWNER/REPO into the default checkpoint directory when missing, \
             prints the memory plan, loads the model and chats; --serve only serves. \
             Ctrl-C stops the current generation first and exits on the second press; \
             /exit leaves. Serve flags forward after --serve."
        );
        return;
    }
    if args.serve_only && args.max_tokens_set {
        eprintln!("tachyon run: --max-tokens is chat-only; drop it or drop --serve");
        std::process::exit(2);
    }
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let dir = resolve_dir(&args, &runtime).unwrap_or_else(|e| {
        eprintln!("tachyon run: {e}");
        std::process::exit(1);
    });
    if args.serve_only {
        let mut forward = vec!["--model".to_string(), dir.display().to_string()];
        forward.extend(args.forward);
        crate::serve_with(forward);
        return;
    }
    for flag in &args.forward {
        let known = VALUE_FLAGS.contains(&flag.as_str()) || BOOL_FLAGS.contains(&flag.as_str());
        if known && !CHAT_ALLOWED.contains(&flag.as_str()) {
            eprintln!("tachyon run: {flag} shapes the server; pass --serve to only serve");
            std::process::exit(2);
        }
    }
    let backend_kind = args.backend.clone().unwrap_or_else(|| {
        std::env::var("TACHYON_BACKEND").unwrap_or_else(|_| crate::backends()[0].to_string())
    });
    let model_id = args
        .model_id
        .clone()
        .unwrap_or_else(|| crate::DEFAULT_MODEL_ID.to_string());
    crate::gate_memory_plan(&dir, &backend_kind, false, args.force_load, "tachyon run");
    let backend = crate::load_backend(&crate::Load {
        kind: backend_kind,
        model_dir: dir,
        tokenizer: args.tokenizer.clone(),
        model_id: model_id.clone(),
        ablation: args.ablation.clone(),
        ablation_default: args.ablation_default,
        max_queue: tachyon_serve::DEFAULT_QUEUE_LIMIT,
    });
    runtime.block_on(async move {
        let (lines_tx, lines) = tokio::sync::mpsc::unbounded_channel::<String>();
        std::thread::spawn(move || {
            use std::io::BufRead;
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                match line {
                    Ok(line) => {
                        if lines_tx.send(line).is_err() {
                            return;
                        }
                    }
                    Err(_) => return,
                }
            }
        });
        let (int_tx, interrupts) = tokio::sync::mpsc::unbounded_channel::<()>();
        tokio::spawn(async move {
            loop {
                if tokio::signal::ctrl_c().await.is_err() || int_tx.send(()).is_err() {
                    return;
                }
            }
        });
        let mut stdout = std::io::stdout().lock();
        chat_loop(
            backend,
            &model_id,
            args.max_tokens,
            lines,
            interrupts,
            &mut stdout,
        )
        .await;
    });
}

/// The checkpoint directory to load: the local dir as given, or the default
/// checkpoint directory for a Hub repo, pulled first when missing.
fn resolve_dir(args: &RunArgs, runtime: &tokio::runtime::Runtime) -> Result<PathBuf, String> {
    let Some(spec_str) = &args.spec else {
        return Ok(crate::model_dir());
    };
    let spec = match classify(spec_str, Path::is_dir) {
        Ok(Spec::Local(path)) => {
            if !path.is_dir() {
                return Err(format!(
                    "no such directory {} (pass a local checkpoint dir, or OWNER/REPO to pull)",
                    path.display()
                ));
            }
            return Ok(path);
        }
        Ok(Spec::Hub { repo, revision }) => (repo, revision),
        Err(e) => {
            return Err(format!(
                "{e}; pass a local directory or OWNER/REPO[:REVISION]"
            ));
        }
    };
    let (repo, revision) = spec;
    let dest = crate::model_dir();
    if hf_present(&dest, &repo, &revision) {
        eprintln!("tachyon run: {repo} already in {}", dest.display());
        return Ok(dest);
    }
    eprintln!("tachyon run: pulling {repo} into {} ...", dest.display());
    let message = runtime.block_on(pull::pull_repo(&repo, &revision, dest.clone()))?;
    eprintln!("tachyon run: {message}");
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn strs(args: &[&str]) -> Vec<String> {
        args.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn classify_local_dir_hub_and_bad() {
        let is_dir = |p: &Path| p == Path::new("models/x");
        assert_eq!(
            classify("models/x", is_dir).unwrap(),
            Spec::Local(PathBuf::from("models/x"))
        );
        for local in ["./missing", "/abs/missing", "~/missing"] {
            assert!(
                matches!(classify(local, is_dir).unwrap(), Spec::Local(_)),
                "{local}"
            );
        }
        assert_eq!(
            classify("mlx-community/Qwen4-35B-A3B-4bit", is_dir).unwrap(),
            Spec::Hub {
                repo: "mlx-community/Qwen4-35B-A3B-4bit".to_string(),
                revision: "main".to_string(),
            }
        );
        assert!(classify("not a spec", is_dir).is_err());
    }

    #[test]
    fn hf_present_reads_the_manifest() {
        let dir = std::env::temp_dir().join(format!("tachyon-run-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // No manifest, no config: missing.
        assert!(!hf_present(&dir, "o/r", "main"));
        // Hand-downloaded checkpoint: present.
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(hf_present(&dir, "o/r", "main"));
        // Complete manifest for this repo: present; another repo: pull.
        let manifest =
            serde_json::json!({"repo": "o/r", "revision": "main", "complete": true, "files": {}});
        std::fs::write(dir.join(tachyon_hf::MANIFEST), manifest.to_string()).unwrap();
        assert!(hf_present(&dir, "o/r", "main"));
        assert!(!hf_present(&dir, "o/other", "main"));
        assert!(!hf_present(&dir, "o/r", "v1"));
        // Incomplete manifest: pull (resume).
        let manifest =
            serde_json::json!({"repo": "o/r", "revision": "main", "complete": false, "files": {}});
        std::fs::write(dir.join(tachyon_hf::MANIFEST), manifest.to_string()).unwrap();
        assert!(!hf_present(&dir, "o/r", "main"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_forwards_serve_flags_and_sets_fields() {
        let args = parse_args(strs(&[
            "owner/repo",
            "--serve",
            "--backend",
            "cpu",
            "--addr",
            "127.0.0.1:9000",
            "--max-tokens",
            "42",
            "--force-load",
        ]))
        .unwrap();
        assert!(args.serve_only);
        assert_eq!(args.backend.as_deref(), Some("cpu"));
        assert_eq!(args.max_tokens, 42);
        assert!(args.max_tokens_set);
        assert_eq!(
            args.forward,
            strs(&[
                "--backend",
                "cpu",
                "--addr",
                "127.0.0.1:9000",
                "--force-load"
            ])
        );
        assert!(parse_args(strs(&["--model", "x"])).is_err());
        assert!(parse_args(strs(&["--nope"])).is_err());
        assert!(parse_args(strs(&["a/b", "c/d"])).is_err());
        assert!(parse_args(strs(&["--max-tokens", "0"])).is_err());
        assert!(parse_args(strs(&["--backend"])).is_err());
    }

    struct SharedOut(Arc<std::sync::Mutex<Vec<u8>>>);
    impl Write for SharedOut {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn chat_two_turns_then_exit() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            use tachyon_serve::MockBackend;
            let backend: Arc<dyn Backend> =
                Arc::new(MockBackend::new().with_models(["test-model"]));
            let (lines_tx, lines) = tokio::sync::mpsc::unbounded_channel();
            let (_int_tx, interrupts) = tokio::sync::mpsc::unbounded_channel();
            let buf = Arc::new(std::sync::Mutex::new(Vec::new()));
            let mut out = SharedOut(buf.clone());
            lines_tx.send("hello there".to_string()).unwrap();
            lines_tx.send("second question".to_string()).unwrap();
            lines_tx.send("/exit".to_string()).unwrap();
            chat_loop(backend, "test-model", 64, lines, interrupts, &mut out).await;
            let text = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
            assert!(text.contains("hello there"), "{text}");
            assert!(text.contains("second question"), "{text}");
        });
    }

    #[test]
    fn chat_interrupt_stops_generation_and_drops_the_turn() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            use tachyon_serve::{MockBackend, Script};
            let mock = MockBackend::new()
                .with_models(["test-model"])
                .with_script(Script::new(vec!["chunk1 ", "chunk2 ", "chunk3 ", "chunk4"]))
                .with_delay(Duration::from_millis(80));
            let seen = mock.clone();
            let backend: Arc<dyn Backend> = Arc::new(mock);
            let (lines_tx, lines) = tokio::sync::mpsc::unbounded_channel();
            let (int_tx, interrupts) = tokio::sync::mpsc::unbounded_channel();
            let buf = Arc::new(std::sync::Mutex::new(Vec::new()));
            let out = SharedOut(buf.clone());
            let task = tokio::spawn(async move {
                let mut out = out;
                chat_loop(backend, "test-model", 64, lines, interrupts, &mut out).await;
            });
            lines_tx.send("first question".to_string()).unwrap();
            tokio::time::sleep(Duration::from_millis(150)).await;
            int_tx.send(()).unwrap();
            tokio::time::sleep(Duration::from_millis(150)).await;
            lines_tx.send("second question".to_string()).unwrap();
            tokio::time::sleep(Duration::from_millis(600)).await;
            lines_tx.send("/exit".to_string()).unwrap();
            tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .expect("chat ends on /exit")
                .expect("chat task");
            let text = String::from_utf8(buf.lock().unwrap().clone()).unwrap();
            assert!(text.contains("[stopped]"), "{text}");
            // The stopped turn is dropped: the second request went out with
            // only its own user message, no first question, no partial reply.
            let last = seen.last_request().expect("a request ran");
            assert_eq!(last.messages.len(), 1, "{text}");
            assert_eq!(last.messages[0].content, "second question");
        });
    }
}
