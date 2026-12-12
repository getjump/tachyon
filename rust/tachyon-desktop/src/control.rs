//! Control from a terminal or over SSH: `tachyon-desktop status`, `start`,
//! `stop`, `restart`, `clients`, `bench`, `agents`, `quit`.
//!
//! The running app listens on a loopback port and writes the port and a
//! random token to `control.json` in its data folder, readable only by its
//! owner. The same binary, given a command, reads that file, sends one line
//! of JSON with the token and prints the answer. Answers are lines of JSON:
//! progress (`{"step": ...}`) and then `{"ok": true, "result": ...}` or
//! `{"ok": false, "error": ...}`.

use crate::app::{self, App};
use crate::server::Phase;
use crate::{bench, front};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use tauri::{AppHandle, Manager};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

pub const IDENTIFIER: &str = "me.getjump.tachyon";
const LEGACY_IDENTIFIER: &str = "dev.tachyon.desktop";
const FILE: &str = "control.json";

pub const COMMANDS: &[&str] = &[
    "status", "start", "stop", "restart", "clients", "bench", "agents", "quit",
];

const USAGE: &str = "usage: tachyon-desktop <command> [--json]

  status                 server phase, model, address, memory and clients
  start [--force]        start the server (--force: past the memory check)
  stop                   stop the server
  restart                restart the server
  clients                clients with their requests, tokens and cache hits
  clients add NAME       make a client token and print it
  clients remove NAME    remove a client and its token
  bench                  run the benchmark and print the result
  agents                 ACP agents that run on this server, for other apps
                         to start (--json: the entries, see docs/API.md;
                         --trust-foreign: for a server Tachyon did not start)
  quit                   stop a server the app started and quit the app

The Tachyon app must be running (macOS: open -a Tachyon --args --hidden).";

/// The data folder the app uses, as Tauri derives it.
pub fn data_dir() -> Option<PathBuf> {
    Some(dirs::data_dir()?.join(IDENTIFIER))
}

pub fn migrate_legacy_dirs() {
    for base in [dirs::data_dir(), dirs::config_dir()].into_iter().flatten() {
        let (old, new) = (base.join(LEGACY_IDENTIFIER), base.join(IDENTIFIER));
        if old.is_dir()
            && !new.exists()
            && let Err(e) = std::fs::rename(&old, &new)
        {
            eprintln!(
                "tachyon: could not move {} to {}: {e}",
                old.display(),
                new.display()
            );
        }
    }
}

/// Listens for commands; called once at startup.
pub fn serve(app: AppHandle) {
    let dir = app.state::<App>().data_dir.clone();
    let listener = match std::net::TcpListener::bind("127.0.0.1:0") {
        Ok(l) => l,
        Err(e) => {
            return app
                .state::<App>()
                .server
                .log_line(format!("no control port: {e}"));
        }
    };
    let port = listener.local_addr().map(|a| a.port()).unwrap_or(0);
    let token = crate::config::random_token();
    let info = json!({ "port": port, "token": token, "pid": std::process::id() });
    if crate::config::write_private(&dir.join(FILE), info.to_string().as_bytes()).is_err() {
        return;
    }
    let _ = listener.set_nonblocking(true);
    tauri::async_runtime::spawn(async move {
        let Ok(listener) = tokio::net::TcpListener::from_std(listener) else {
            return;
        };
        while let Ok((sock, _)) = listener.accept().await {
            let (app, token) = (app.clone(), token.clone());
            tokio::spawn(async move {
                let _ = session(app, sock, &token).await;
            });
        }
    });
}

/// Removes `control.json` when the app quits.
pub fn forget(app: &AppHandle) {
    let _ = std::fs::remove_file(app.state::<App>().data_dir.join(FILE));
}

async fn session(app: AppHandle, sock: tokio::net::TcpStream, token: &str) -> std::io::Result<()> {
    let (r, mut w) = sock.into_split();
    let mut line = String::new();
    let mut r = tokio::io::BufReader::new(r);
    tokio::time::timeout(std::time::Duration::from_secs(10), r.read_line(&mut line))
        .await
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))??;
    let req: Value = serde_json::from_str(&line).unwrap_or_default();
    let given = req["token"].as_str().unwrap_or("");
    let ok_token = given.len() == token.len()
        && given
            .bytes()
            .zip(token.bytes())
            .fold(0u8, |a, (x, y)| a | (x ^ y))
            == 0;
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let reply = if ok_token {
        let cmd = req["cmd"].as_str().unwrap_or("").to_string();
        let args: Vec<String> = req["args"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect()
            })
            .unwrap_or_default();
        let step = tx.clone();
        let run = tokio::spawn(async move {
            dispatch(&app, &cmd, &args, &move |t: &str| {
                let _ = step.send(json!({ "step": t }).to_string());
            })
            .await
        });
        drop(tx);
        while let Some(s) = rx.recv().await {
            w.write_all(format!("{s}\n").as_bytes()).await?;
        }
        run.await.unwrap_or_else(|e| Err(e.to_string()))
    } else {
        Err("wrong control token: is control.json from another run?".into())
    };
    let out = match reply {
        Ok(result) => json!({ "ok": true, "result": result }),
        Err(error) => json!({ "ok": false, "error": error }),
    };
    w.write_all(format!("{out}\n").as_bytes()).await
}

/// A latency from the server's metrics, if it measured one. No latency is
/// zero: older servers report 0 before the first generation finishes.
fn measured(m: &std::collections::BTreeMap<String, f64>, key: &str) -> Option<f64> {
    m.get(key).copied().filter(|v| *v > 0.0)
}

fn status(app: &AppHandle) -> Value {
    let state = app.state::<App>();
    let cfg = state.store.get();
    let v = state.server.view();
    let sys = state.probe.lock().unwrap().view(v.pid);
    let m = &v.metrics;
    json!({
        "phase": v.phase,
        "detail": v.detail,
        "model": if v.model_id.is_empty() { crate::settings::model_id(&cfg.profile()) } else { v.model_id.clone() },
        "profile": cfg.active_profile,
        "url": format!("{}/v1", state.base_url(&cfg)),
        "owned": v.owned,
        "on_demand": front::door_open(&state),
        "uptime_s": v.uptime_s,
        "idle_stop_min": cfg.idle_stop_min,
        "decode_tps": measured(m, "tachyon_itl_ms").map(|i| 1000.0 / i),
        "ttft_ms": measured(m, "tachyon_ttft_ms"),
        "prefix_hit_ratio": m.get("tachyon_prefix_hit_ratio"),
        "nice_level": m.get("tachyon_nice_level"),
        "nice_reasons": v.nice_reasons,
        "server_rss": sys.server_rss,
        "server_mapped": sys.server_mapped,
        "mem_used": sys.mem_total.saturating_sub(sys.mem_available),
        "mem_total": sys.mem_total,
        "swap_used": sys.swap_used,
        "share": state.share.lock().unwrap().as_ref().map(|r| r.port),
    })
}

async fn wait_ready(app: &AppHandle) -> Result<Value, String> {
    let state = app.state::<App>();
    loop {
        match state.server.phase() {
            Phase::Ready => return Ok(status(app)),
            Phase::Failed | Phase::Stopped => {
                return Err(format!(
                    "the server stopped: {}",
                    state.server.view().detail
                ));
            }
            _ => tokio::time::sleep(std::time::Duration::from_millis(250)).await,
        }
    }
}

async fn dispatch(
    app: &AppHandle,
    cmd: &str,
    args: &[String],
    step: &(dyn Fn(&str) + Send + Sync),
) -> Result<Value, String> {
    let state = app.state::<App>();
    match cmd {
        "status" => {
            app::refresh_metrics(&state).await;
            Ok(status(app))
        }
        "start" => {
            let force = args.iter().any(|a| a == "--force");
            let out = app::start_server(&state, force)?;
            if !out.started {
                return Err(format!(
                    "{} Run `start --force` to start anyway.",
                    out.warnings.join(" ")
                ));
            }
            step("loading the model...");
            wait_ready(app).await
        }
        "stop" => {
            if !state.server.owns_process() {
                return Err("No server started by this app is running.".into());
            }
            let server = state.server.clone();
            tauri::async_runtime::spawn_blocking(move || {
                server.stop_and_wait(std::time::Duration::from_secs(20))
            })
            .await
            .map_err(|e| e.to_string())?;
            Ok(status(app))
        }
        "restart" => {
            app::server_restart(app.clone()).await?;
            step("loading the model...");
            wait_ready(app).await
        }
        "clients" => match args.first().map(String::as_str) {
            None => Ok(serde_json::to_value(front::list(&state)).unwrap_or_default()),
            Some("add") => {
                let name = args.get(1).ok_or("clients add NAME")?;
                let c = front::add(&state, name)?;
                front::reconcile(app);
                app::reconcile_share(app);
                Ok(json!({ "name": c.name, "token": c.token }))
            }
            Some("remove") => {
                let name = args.get(1).ok_or("clients remove NAME")?;
                front::remove(&state, name)?;
                front::reconcile(app);
                app::reconcile_share(app);
                Ok(json!({ "removed": name }))
            }
            Some(other) => Err(format!("unknown clients command {other}")),
        },
        "bench" => {
            let r = bench::run_and_keep(app, &|e| {
                if let bench::Event::Step { text } = e {
                    step(&text);
                }
            })
            .await?;
            Ok(serde_json::to_value(r).unwrap_or_default())
        }
        "agents" => app::agent_descriptors(&state, args.iter().any(|a| a == "--trust-foreign")),
        "quit" => {
            crate::request_quit(app);
            Ok(json!({ "quitting": true }))
        }
        _ => Err(format!("unknown command {cmd}\n\n{USAGE}")),
    }
}

fn human(cmd: &str, args: &[String], v: &Value) -> String {
    let gb = |x: &Value| {
        x.as_f64()
            .map(|b| format!("{:.1} GB", b / 1e9))
            .unwrap_or_else(|| "-".into())
    };
    match (cmd, args.first().map(String::as_str)) {
        ("status" | "start" | "stop" | "restart", _) => {
            let mut out = format!(
                "{}  {}  profile {}\n{}{}\n",
                v["phase"].as_str().unwrap_or("?"),
                v["model"].as_str().unwrap_or(""),
                v["profile"].as_str().unwrap_or(""),
                v["url"].as_str().unwrap_or(""),
                if v["on_demand"] == true {
                    "  (starts on the first request)"
                } else {
                    ""
                },
            );
            if let Some(d) = v["detail"].as_str().filter(|d| !d.is_empty()) {
                out.push_str(&format!("{d}\n"));
            }
            if let Some(t) = v["decode_tps"].as_f64() {
                out.push_str(&format!("decode {t:.1} tok/s"));
                if let Some(f) = v["ttft_ms"].as_f64() {
                    out.push_str(&format!(", first token {f:.0} ms"));
                }
                if let Some(h) = v["prefix_hit_ratio"].as_f64() {
                    out.push_str(&format!(", prefix hits {:.0}%", h * 100.0));
                }
                out.push('\n');
            }
            out.push_str(&format!(
                "memory {} of {} used, server {}, swap {}\n",
                gb(&v["mem_used"]),
                gb(&v["mem_total"]),
                gb(&v["server_rss"]),
                gb(&v["swap_used"])
            ));
            if let Some(r) = v["nice_reasons"].as_str().filter(|r| !r.is_empty()) {
                out.push_str(&format!("nice mode backs off: {r}\n"));
            }
            out
        }
        ("clients", None) => {
            let mut out = format!(
                "{:<20} {:>9} {:>12} {:>7} {:>10}  {}\n",
                "client", "requests", "prompt", "cached", "first tok", "token"
            );
            for c in v.as_array().into_iter().flatten() {
                let s = &c["stats"];
                let prompt = s["prompt_tokens"].as_f64().unwrap_or(0.0);
                let cached = if prompt > 0.0 {
                    format!(
                        "{:.0}%",
                        s["cached_tokens"].as_f64().unwrap_or(0.0) * 100.0 / prompt
                    )
                } else {
                    "-".into()
                };
                out.push_str(&format!(
                    "{:<20} {:>9} {:>12} {:>7} {:>10}  {}\n",
                    c["name"].as_str().unwrap_or(""),
                    s["requests"].as_f64().unwrap_or(0.0),
                    prompt,
                    cached,
                    s["ttft_ms"]
                        .as_f64()
                        .map(|t| format!("{t:.0} ms"))
                        .unwrap_or_else(|| "-".into()),
                    if c["token"].is_string() { "yes" } else { "" }
                ));
            }
            out
        }
        ("clients", Some("add")) => format!(
            "{}\n{}\n",
            v["name"].as_str().unwrap_or(""),
            v["token"].as_str().unwrap_or("")
        ),
        ("agents", _) => {
            let mut out = String::new();
            for a in v["agents"].as_array().into_iter().flatten() {
                let launch = crate::agents::Launch {
                    program: a["command"].as_str().unwrap_or("").to_string(),
                    args: a["args"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect(),
                    env: a["env"]
                        .as_object()
                        .into_iter()
                        .flatten()
                        .map(|(k, x)| (k.clone(), x.as_str().unwrap_or("").to_string()))
                        .collect(),
                    unset: vec![],
                };
                out.push_str(&format!(
                    "{}\n  {}\n",
                    a["name"].as_str().unwrap_or(""),
                    crate::agents::command_line(&launch)
                ));
                if let Some(l) = a["launcher"].as_str() {
                    out.push_str(&format!("  launcher: {l}\n"));
                }
            }
            for m in v["missing"].as_array().into_iter().flatten() {
                out.push_str(&format!("not available: {}\n", m.as_str().unwrap_or("")));
            }
            out
        }
        ("bench", _) => {
            let mut out = String::new();
            for p in v["prefill"].as_array().into_iter().flatten() {
                out.push_str(&format!(
                    "prefill {} tokens: {:.0} tok/s, first token {} ms\n",
                    p["tokens"],
                    p["tps"].as_f64().unwrap_or(0.0),
                    p["ttft_ms"]
                ));
            }
            if let Some(t) = v["decode_tps"].as_f64() {
                out.push_str(&format!("decode: {t:.1} tok/s\n"));
            }
            let a = &v["agent"];
            if a.is_object() {
                out.push_str(&format!(
                    "agent trace, {} prompt tokens: first token cold {} ms, warm {}",
                    a["tokens"], a["cold_ttft_ms"], a["warm_ttft_ms"]
                ));
                if let Some(r) = a["cached_ratio"].as_f64() {
                    out.push_str(&format!(" ms, {:.0}% cached", r * 100.0));
                } else {
                    out.push_str(" ms");
                }
                out.push('\n');
            }
            out
        }
        _ => format!("{v}\n"),
    }
}

/// Runs a command against the running app and exits with 0 on success, 1 on
/// an error from the app, 2 when the app cannot be reached.
pub fn client(argv: &[String]) -> i32 {
    let json_out = argv.iter().any(|a| a == "--json");
    let rest: Vec<String> = argv.iter().filter(|a| *a != "--json").cloned().collect();
    let Some(cmd) = rest.first().cloned() else {
        eprintln!("{USAGE}");
        return 2;
    };
    if cmd == "help" || cmd == "--help" {
        println!("{USAGE}");
        return 0;
    }
    let args = rest[1..].to_vec();
    let Some(info) = data_dir()
        .and_then(|d| std::fs::read(d.join(FILE)).ok())
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
    else {
        eprintln!("Tachyon is not running (no control.json).\n\n{USAGE}");
        return 2;
    };
    let port = info["port"].as_u64().unwrap_or(0) as u16;
    let Ok(mut sock) = std::net::TcpStream::connect(("127.0.0.1", port)) else {
        eprintln!("Tachyon is not running (nothing at its control port).\n\n{USAGE}");
        return 2;
    };
    let req = json!({ "token": info["token"], "cmd": cmd, "args": args });
    if sock.write_all(format!("{req}\n").as_bytes()).is_err() {
        eprintln!("cannot reach Tachyon");
        return 2;
    }
    for line in std::io::BufReader::new(sock).lines() {
        let Ok(line) = line else { break };
        let Ok(v) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if let Some(s) = v["step"].as_str() {
            if !json_out {
                eprintln!("{s}");
            }
            continue;
        }
        if v["ok"] == true {
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&v["result"]).unwrap_or_default()
                );
            } else {
                print!("{}", human(&cmd, &args, &v["result"]));
            }
            return 0;
        }
        eprintln!("{}", v["error"].as_str().unwrap_or("failed"));
        return 1;
    }
    eprintln!("Tachyon closed the connection");
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_is_absent_until_measured() {
        let m: std::collections::BTreeMap<String, f64> = [
            ("tachyon_ttft_ms".to_string(), 0.0),
            ("tachyon_itl_ms".to_string(), 400.0),
        ]
        .into();
        assert_eq!(measured(&m, "tachyon_ttft_ms"), None);
        assert_eq!(measured(&m, "tachyon_itl_ms"), Some(400.0));
        assert_eq!(measured(&m, "tachyon_prefix_hit_ratio"), None);
    }

    #[test]
    fn identifier_matches_the_tauri_config() {
        let conf: Value = serde_json::from_str(include_str!("../tauri.conf.json")).unwrap();
        assert_eq!(conf["identifier"], IDENTIFIER);
    }

    #[test]
    fn prints_status_and_clients() {
        let s = json!({ "phase": "ready", "model": "m", "profile": "Default", "url": "http://127.0.0.1:9000/v1", "on_demand": true,
            "decode_tps": 88.04, "ttft_ms": 120.0, "prefix_hit_ratio": 0.5, "mem_used": 3e10, "mem_total": 4.8e10, "server_rss": 2e10, "swap_used": 0 });
        let out = human("status", &[], &s);
        assert!(out.starts_with("ready  m  profile Default\nhttp://127.0.0.1:9000/v1  (starts on the first request)\n"), "{out}");
        assert!(out.contains("decode 88.0 tok/s, first token 120 ms, prefix hits 50%"));
        let c = json!([{ "name": "laptop", "token": "t", "stats": { "requests": 3.0, "prompt_tokens": 1000.0, "cached_tokens": 900.0, "ttft_ms": 40.0 } }]);
        let out = human("clients", &[], &c);
        assert!(out.lines().nth(1).unwrap().contains("90%"), "{out}");
    }

    #[test]
    fn prints_agents_as_command_lines() {
        let v = json!({ "version": 1, "agents": [{ "id": "tachyon-omp", "name": "omp (tachyon)", "protocol": "acp", "command": "/bin/omp",
            "args": ["--mode", "acp", "--model", "tachyon/m"], "env": { "PI_CODING_AGENT_DIR": "/data/my omp" }, "launcher": "/data/acp/tachyon-omp" }],
            "missing": ["node is not on PATH."] });
        let out = human("agents", &[], &v);
        assert_eq!(
            out,
            "omp (tachyon)\n  PI_CODING_AGENT_DIR='/data/my omp' /bin/omp --mode acp --model tachyon/m\n  launcher: /data/acp/tachyon-omp\nnot available: node is not on PATH.\n"
        );
    }
}
