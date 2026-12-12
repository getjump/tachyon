//! Clients of the server: the on-demand front door, named client tokens,
//! per-client usage and pinned prefixes.
//!
//! With "start on the first request" on, this app listens on the profile's
//! address and the server on a free loopback port of its own: a request that
//! needs the model starts the server and waits for it, and the idle stop
//! frees the memory again. The network share goes through the same
//! [`gate`] with a token per client.
//!
//! A pinned prefix is the last generation request a client sent, kept on
//! disk; after every start it is sent again with one output token, so the
//! server's prefix cache holds that client's system prompt and history
//! before the client comes back.

use crate::app::{self, App};
use crate::config::{ClientToken, Config};
use crate::gate::{self, BoxFuture};
use crate::server::Phase;
use crate::{settings, watch};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Manager};

/// Longest wait for a server started by a request.
const WAKE_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Client name the warm-up requests count under.
pub const WARM_CLIENT: &str = "warm-up";
/// Most clients counted; past it the least recently used is forgotten. Any
/// local program can name itself, so the lists must not grow without end.
const MAX_SEEN: usize = 64;
/// Most last requests kept for a pin, and their bytes in all.
const MAX_LAST: usize = 16;
const LAST_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug, Default)]
struct Seen {
    last_used: u64,
    requests: u64,
}

/// What the proxies saw, since this app started.
#[derive(Default)]
pub struct Front {
    /// Set by the first [`reconcile`], for callers that only hold the state.
    pub handle: std::sync::OnceLock<AppHandle>,
    pub door: Mutex<Option<(String, gate::Listener)>>,
    pub door_error: Mutex<Option<String>>,
    seen: Mutex<HashMap<String, Seen>>,
    /// The last generation request of recent clients, oldest first.
    last: Mutex<Vec<Kept>>,
}

/// A client's last generation request.
#[derive(Clone)]
struct Kept {
    client: String,
    path: String,
    body: Vec<u8>,
}

/// Counts a request, forgetting the least recently used client when full.
fn count(seen: &mut HashMap<String, Seen>, client: &str, now: u64) {
    if !seen.contains_key(client)
        && seen.len() >= MAX_SEEN
        && let Some(old) = seen
            .iter()
            .min_by_key(|(_, s)| s.last_used)
            .map(|(k, _)| k.clone())
    {
        seen.remove(&old);
    }
    let s = seen.entry(client.to_string()).or_default();
    s.last_used = now;
    s.requests += 1;
}

/// Keeps a client's last request, dropping the oldest ones past the limits.
fn keep(last: &mut Vec<Kept>, k: Kept) {
    last.retain(|o| o.client != k.client);
    last.push(k);
    while last.len() > MAX_LAST
        || (last.len() > 1 && last.iter().map(|o| o.body.len()).sum::<usize>() > LAST_BYTES)
    {
        last.remove(0);
    }
}

/// The access list both proxies use: the named clients, and the share token
/// of older versions as `shared`.
pub fn access(cfg: &Config, open: bool) -> gate::Access {
    let mut clients: Vec<(String, String)> = cfg
        .clients
        .iter()
        .map(|c| (c.name.clone(), c.token.clone()))
        .collect();
    if !cfg.share_token.is_empty() {
        clients.push(("shared".into(), cfg.share_token.clone()));
    }
    gate::Access {
        clients,
        open,
        page: false,
    }
}

/// `host:port` of the server once it is ready. With `wake`, a stopped server
/// is started first; a start the memory check advises against is refused.
pub async fn ensure(app: &AppHandle, wake: bool) -> Result<String, String> {
    let deadline = Instant::now() + WAKE_TIMEOUT;
    let mut woke = false;
    loop {
        let state = app.state::<App>();
        let v = state.server.view();
        match v.phase {
            // A server this app did not start: passed on as before.
            Phase::Ready | Phase::External => {
                return Ok(v.base_url.trim_start_matches("http://").to_string());
            }
            Phase::Starting | Phase::Stopping => {}
            Phase::Stopped | Phase::Failed if woke => {
                return Err(if v.detail.is_empty() {
                    "the server stopped while starting".into()
                } else {
                    v.detail
                });
            }
            Phase::Stopped | Phase::Failed if !wake => {
                return Err("The tachyon server is not running.".into());
            }
            Phase::Stopped | Phase::Failed => match app::start_server(&state, false) {
                Ok(o) if o.started => {
                    woke = true;
                    state
                        .server
                        .log_line("starting the server for a request".into());
                }
                Ok(o) => {
                    return Err(format!(
                        "The server was not started: {}",
                        o.warnings.join(" ")
                    ));
                }
                // Another request started it a moment earlier.
                Err(_) if matches!(state.server.phase(), Phase::Starting | Phase::Ready) => {
                    woke = true
                }
                Err(e) => return Err(e),
            },
        }
        if Instant::now() > deadline {
            return Err("the server did not get ready in 15 minutes".into());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// The app as the upstream of a proxy.
pub struct Upstream {
    pub app: AppHandle,
}

impl gate::Upstream for Upstream {
    fn backend(&self, wake: bool) -> BoxFuture<Result<String, String>> {
        let app = self.app.clone();
        Box::pin(async move {
            let on_demand = door_open(&app.state::<App>());
            ensure(&app, wake && on_demand).await
        })
    }

    fn model(&self) -> String {
        settings::model_id(&self.app.state::<App>().store.get().profile())
    }

    fn on_demand(&self) -> bool {
        door_open(&self.app.state::<App>())
    }

    fn used(&self, client: &str, path: &str, body: Option<Vec<u8>>) {
        let state = self.app.state::<App>();
        state.touch();
        count(
            &mut state.front.seen.lock().unwrap(),
            client,
            watch::unix_now(),
        );
        if let Some(body) = body {
            keep(
                &mut state.front.last.lock().unwrap(),
                Kept {
                    client: client.into(),
                    path: path.into(),
                    body,
                },
            );
        }
    }
}

/// Starts, moves or stops the front door to match the preferences.
pub fn reconcile(app: &AppHandle) {
    let state = app.state::<App>();
    let _ = state.front.handle.set(app.clone());
    let cfg = state.store.get();
    let addr = settings::addr(&cfg.profile());
    let want =
        (cfg.on_demand && app::remote_base(&cfg.remote_url).is_empty()).then(|| addr.clone());
    let mut door = state.front.door.lock().unwrap();
    if let Some((at, l)) = door.as_ref()
        && Some(at) == want.as_ref()
    {
        *l.access.write().unwrap() = access(&cfg, true);
        return;
    }
    if let Some((_, l)) = door.take() {
        l.stop();
    }
    *state.front.door_error.lock().unwrap() = None;
    let Some(addr) = want else { return };
    let up = std::sync::Arc::new(Upstream { app: app.clone() });
    match gate::Listener::bind(&addr, access(&cfg, true), up) {
        Ok(l) => *door = Some((addr, l)),
        Err(e) => {
            let hint = if state.server.owns_process() {
                " Restart the server to hand the address over."
            } else {
                ""
            };
            *state.front.door_error.lock().unwrap() = Some(format!("{e}.{hint}"));
        }
    }
}

pub fn door_open(state: &App) -> bool {
    state.front.door.lock().unwrap().is_some()
}

/// A free loopback port for the server behind the front door.
pub fn free_port() -> Result<u16, String> {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| format!("no free port for the server: {e}"))
}

fn pins_dir(state: &App) -> PathBuf {
    state.data_dir.join("pins")
}

/// A file name for a client name.
fn pin_file(state: &App, client: &str) -> PathBuf {
    let safe: String = client
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    pins_dir(state).join(format!("{safe}.json"))
}

fn pinned(state: &App, client: &str) -> bool {
    pin_file(state, client).is_file()
}

/// The request a pin sends again: the client's request with one output
/// token, not streamed.
pub fn warm_body(path: &str, body: &[u8]) -> Option<Vec<u8>> {
    let mut v: serde_json::Value = serde_json::from_slice(body).ok()?;
    let o = v.as_object_mut()?;
    o.insert("stream".into(), false.into());
    o.remove("stream_options");
    match path {
        "/v1/chat/completions" => {
            o.remove("max_completion_tokens");
            o.insert("max_tokens".into(), 1.into());
            o.insert("n".into(), 1.into());
        }
        "/v1/messages" => {
            o.insert("max_tokens".into(), 1.into());
        }
        "/v1/responses" => {
            o.insert("max_output_tokens".into(), 1.into());
        }
        "/api/chat" => {
            let opts = o.entry("options").or_insert_with(|| serde_json::json!({}));
            opts.as_object_mut()?.insert("num_predict".into(), 1.into());
        }
        _ => return None,
    }
    serde_json::to_vec(&v).ok()
}

/// Sends every pinned prefix to the server, one at a time.
pub async fn warm(app: AppHandle) {
    let state = app.state::<App>();
    let base = state.server.view().base_url;
    let Ok(rd) = std::fs::read_dir(pins_dir(&state)) else {
        return;
    };
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .expect("http client");
    let mut done = 0;
    for e in rd.flatten() {
        let Ok(bytes) = std::fs::read(e.path()) else {
            continue;
        };
        let Ok(pin) = serde_json::from_slice::<serde_json::Value>(&bytes) else {
            continue;
        };
        let (Some(path), Some(body)) = (pin["path"].as_str(), pin["body"].as_str()) else {
            continue;
        };
        let Some(req) = warm_body(path, body.as_bytes()) else {
            continue;
        };
        let sent = http
            .post(format!("{base}{path}"))
            .header("content-type", "application/json")
            .header("x-tachyon-client", WARM_CLIENT)
            .header("x-tachyon-prefix", "main")
            .body(req)
            .send()
            .await;
        if sent.is_ok_and(|r| r.status().is_success()) {
            done += 1;
        }
    }
    if done > 0 {
        state
            .server
            .log_line(format!("warmed {done} pinned prefix(es)"));
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct ClientView {
    pub name: String,
    /// The token, for clients made here.
    pub token: Option<String>,
    pub created: Option<u64>,
    pub last_used: Option<u64>,
    /// Requests this app's proxies passed on since it started.
    pub proxied: u64,
    /// The server's counters for this name since it started.
    pub stats: Option<crate::server::ClientStats>,
    pub pinned: bool,
    /// A request to pin is at hand.
    pub can_pin: bool,
}

/// Every client this app knows of: the named ones, then the ones the
/// proxies or the server saw, most recently used first.
pub fn list(state: &App) -> Vec<ClientView> {
    let cfg = state.store.get();
    let seen = state.front.seen.lock().unwrap().clone();
    let last = state.front.last.lock().unwrap();
    let stats = state.server.clients();
    let mut out: BTreeMap<String, ClientView> = BTreeMap::new();
    for c in &cfg.clients {
        out.insert(
            c.name.clone(),
            ClientView {
                name: c.name.clone(),
                token: Some(c.token.clone()),
                created: Some(c.created),
                ..Default::default()
            },
        );
    }
    let names: Vec<String> = seen.keys().chain(stats.keys()).cloned().collect();
    for name in names {
        if name == WARM_CLIENT {
            continue;
        }
        out.entry(name.clone()).or_insert_with(|| ClientView {
            name,
            ..Default::default()
        });
    }
    let mut v: Vec<ClientView> = out
        .into_values()
        .map(|mut c| {
            if let Some(s) = seen.get(&c.name) {
                c.last_used = Some(s.last_used);
                c.proxied = s.requests;
            }
            c.stats = stats.get(&c.name).cloned();
            c.pinned = pinned(state, &c.name);
            c.can_pin = last.iter().any(|k| k.client == c.name);
            c
        })
        .collect();
    v.sort_by_key(|c| {
        (
            c.token.is_none(),
            std::cmp::Reverse(c.last_used.unwrap_or(0)),
        )
    });
    v
}

pub fn add(state: &App, name: &str) -> Result<ClientToken, String> {
    let name = name.trim();
    if name.is_empty() || name.len() > 64 || !name.chars().all(|c| c.is_ascii_graphic() || c == ' ')
    {
        return Err("Name a client with up to 64 letters, digits and punctuation.".into());
    }
    let cfg = state.store.get();
    if cfg
        .clients
        .iter()
        .any(|c| c.name.eq_ignore_ascii_case(name))
        || name.eq_ignore_ascii_case("shared")
        || name == WARM_CLIENT
    {
        return Err(format!("There is already a client named {name}."));
    }
    let c = ClientToken {
        name: name.into(),
        token: crate::config::random_token(),
        created: watch::unix_now(),
    };
    state.store.update(|cfg| cfg.clients.push(c.clone()))?;
    Ok(c)
}

pub fn remove(state: &App, name: &str) -> Result<(), String> {
    state
        .store
        .update(|cfg| cfg.clients.retain(|c| c.name != name))?;
    let _ = std::fs::remove_file(pin_file(state, name));
    Ok(())
}

/// Pins the client's last generation request, or unpins it.
pub fn pin(state: &App, name: &str, on: bool) -> Result<(), String> {
    let file = pin_file(state, name);
    if !on {
        return match std::fs::remove_file(&file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        };
    }
    let Kept { path, body, .. } = state
        .front
        .last
        .lock()
        .unwrap()
        .iter()
        .find(|k| k.client == name)
        .cloned()
        .ok_or_else(|| format!("No request from {name} yet: let it send one first."))?;
    let body = String::from_utf8(body).map_err(|_| "The request is not text.".to_string())?;
    std::fs::create_dir_all(pins_dir(state)).map_err(|e| e.to_string())?;
    let json =
        serde_json::json!({ "client": name, "path": path, "body": body, "at": watch::unix_now() });
    crate::config::write_private(&file, json.to_string().as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn client_lists_stay_bounded() {
        let mut seen = HashMap::new();
        for i in 0..200u64 {
            count(&mut seen, &format!("c{i}"), i);
        }
        assert_eq!(seen.len(), MAX_SEEN);
        assert!(seen.contains_key("c199") && !seen.contains_key("c0"));
        count(&mut seen, "c199", 500);
        assert_eq!(seen["c199"].requests, 2);

        let mut last = Vec::new();
        let k = |c: &str, n: usize| Kept {
            client: c.into(),
            path: "/v1/chat/completions".into(),
            body: vec![b'x'; n],
        };
        for i in 0..40 {
            keep(&mut last, k(&format!("c{i}"), 10));
        }
        assert_eq!(last.len(), MAX_LAST);
        assert_eq!(last[0].client, "c24");
        keep(&mut last, k("c30", 20));
        assert_eq!(
            (last.len(), last.last().unwrap().body.len()),
            (MAX_LAST, 20)
        );
        for i in 0..5 {
            keep(&mut last, k(&format!("big{i}"), 8 * 1024 * 1024));
        }
        assert!(last.iter().map(|o| o.body.len()).sum::<usize>() <= LAST_BYTES);
        assert_eq!(last.last().unwrap().client, "big4");
    }

    #[test]
    fn warm_body_asks_for_one_token() {
        let b = br#"{"model":"m","messages":[],"stream":true,"max_completion_tokens":900}"#;
        let v: serde_json::Value =
            serde_json::from_slice(&warm_body("/v1/chat/completions", b).unwrap()).unwrap();
        assert_eq!(v["max_tokens"], 1);
        assert_eq!(v["stream"], false);
        assert!(v.get("max_completion_tokens").is_none());
        let v: serde_json::Value = serde_json::from_slice(
            &warm_body("/api/chat", br#"{"model":"m","messages":[]}"#).unwrap(),
        )
        .unwrap();
        assert_eq!(v["options"]["num_predict"], 1);
        assert!(warm_body("/v1/embeddings", b).is_none());
    }
}
