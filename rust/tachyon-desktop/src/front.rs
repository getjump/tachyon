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
use std::path::{Path, PathBuf};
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
/// Largest request body a pin writes. A pin holds a client's own text, source
/// code and secrets included, so it stays small.
pub const MAX_PIN: usize = 1024 * 1024;
/// Most a pin file may take on disk before it is not even read. A body of
/// [`MAX_PIN`] bytes is stored as a JSON string, where escaping turns a byte
/// into at most six (`\u00XX`), plus a little for the other fields.
pub const MAX_PIN_FILE: u64 = MAX_PIN as u64 * 6 + 4096;
/// Age past which a pin is not sent again: a prompt older than a month is
/// unlikely to still match the client's prefix.
pub const PIN_AGE_S: u64 = 30 * 24 * 60 * 60;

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

/// A client's last generation request. `size` is the body length the client
/// declared; `body` is empty when that is more than a pin may hold.
#[derive(Clone)]
struct Kept {
    client: String,
    path: String,
    body: Vec<u8>,
    size: usize,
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

/// The access list both proxies use: the named clients, the share token as
/// `shared`, and (while coding agents are shared) the agent token as
/// `agents`, which is also the only token allowed on `/agent/...`.
pub fn access(cfg: &Config, open: bool) -> gate::Access {
    let mut clients: Vec<(String, String)> = cfg
        .clients
        .iter()
        .map(|c| (c.name.clone(), c.token.clone()))
        .collect();
    if !cfg.share_token.is_empty() {
        clients.push(("shared".into(), cfg.share_token.clone()));
    }
    // The agent token is a client token too, so a phone can connect with it
    // and use chat and agents together; the QR link stays chat-only.
    if cfg.share_agents && !cfg.agent_token.is_empty() {
        clients.push(("agents".into(), cfg.agent_token.clone()));
    }
    gate::Access {
        clients,
        open,
        page: false,
        // The chat token and the agent token are separate: a QR link that
        // carries the share token must not be able to start agents.
        agents: (cfg.share_agents && !cfg.agent_token.is_empty()).then(|| cfg.agent_token.clone()),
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
            Phase::Stopped | Phase::Failed => match app::start_server_quiet(&state, false) {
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
        note_used(&self.app.state::<App>(), client, path, body);
    }

    fn oversized(&self, client: &str, path: &str, len: usize) {
        note_oversized(&self.app.state::<App>(), client, path, len);
    }

    fn agent(
        &self,
        method: &str,
        path: &str,
        body: Vec<u8>,
    ) -> BoxFuture<(u16, serde_json::Value)> {
        let (app, method, path) = (self.app.clone(), method.to_string(), path.to_string());
        Box::pin(async move { crate::app::agent_http(app, &method, &path, &body).await })
    }
}

fn note_used(state: &App, client: &str, path: &str, body: Option<Vec<u8>>) {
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
                size: body.len(),
                body,
            },
        );
    }
}

/// The client's latest generation request is too large to hold: remember
/// that and its size in place of the older request, so a pin names the size
/// instead of pinning a request the client has since replaced.
fn note_oversized(state: &App, client: &str, path: &str, len: usize) {
    keep(
        &mut state.front.last.lock().unwrap(),
        Kept {
            client: client.into(),
            path: path.into(),
            body: Vec::new(),
            size: len,
        },
    );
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

/// The folder pins live in. [`warm`], the pin commands and the Storage panel
/// read it; nothing that leaves the computer may include it.
pub fn pins_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("pins")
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
    pins_dir(&state.data_dir).join(format!("{safe}.json"))
}

/// Whether a pin written at `at` is still used; a clock that went back does
/// not make every pin stale.
fn fresh(at: u64, now: u64) -> bool {
    now.saturating_sub(at) <= PIN_AGE_S
}

/// When a pin file was written, in seconds since the epoch.
fn written(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs())
}

fn sized(len: u64) -> bool {
    len <= MAX_PIN as u64
}

/// Whether a pin file may still be used: a file, not past the age limit, and
/// its body at most [`MAX_PIN`] bytes. Only a file larger than that can hold
/// a larger body (a pin written by an older version), so only it is read.
fn usable(path: &Path, meta: &std::fs::Metadata, now: u64) -> bool {
    if !meta.is_file() || meta.len() > MAX_PIN_FILE || !fresh(written(meta), now) {
        return false;
    }
    if meta.len() <= MAX_PIN as u64 {
        return true;
    }
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v["body"].as_str().map(|b| sized(b.len() as u64)))
        .unwrap_or(false)
}

/// Deletes the pin files that are no longer used (see [`usable`]), so an
/// expired or oversized request does not stay on disk until the next start.
pub fn prune_pins(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let now = watch::unix_now();
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) == Some("json")
            && e.metadata().is_ok_and(|m| !usable(&path, &m, now))
        {
            let _ = std::fs::remove_file(&path);
        }
    }
}

/// Whether `path` is a pin file the app wrote or still uses.
pub fn pinned_file(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| usable(path, &m, watch::unix_now()))
}

fn pinned(state: &App, client: &str) -> bool {
    pinned_file(&pin_file(state, client))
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
    let dir = pins_dir(&state.data_dir);
    prune_pins(&dir);
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return;
    };
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .expect("http client");
    let mut done = 0;
    for e in rd.flatten() {
        let path = e.path();
        if path.extension().and_then(|x| x.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = std::fs::read(&path) else {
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
    let Kept {
        path, body, size, ..
    } = state
        .front
        .last
        .lock()
        .unwrap()
        .iter()
        .find(|k| k.client == name)
        .cloned()
        .ok_or_else(|| format!("No request from {name} yet: let it send one first."))?;
    if !sized(size as u64) {
        return Err(format!(
            "The request is too large to pin: {size} bytes; a pin holds at most {MAX_PIN} bytes."
        ));
    }
    let body = String::from_utf8(body).map_err(|_| "The request is not text.".to_string())?;
    std::fs::create_dir_all(pins_dir(&state.data_dir)).map_err(|e| e.to_string())?;
    let json =
        serde_json::json!({ "client": name, "path": path, "body": body, "at": watch::unix_now() });
    crate::config::write_private(&file, json.to_string().as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_agent_token_is_not_the_share_token() {
        let cfg = Config {
            share_agents: true,
            share_token: "share".into(),
            agent_token: "agent".into(),
            ..Config::default()
        };
        let a = access(&cfg, true);
        assert_eq!(a.agents.as_deref(), Some("agent"));
        assert!(
            a.clients.iter().any(|(n, t)| n == "shared" && t == "share"),
            "{:?}",
            a.clients
        );
        // The agent token works as a client token, so a phone joined with it
        // can chat as well; the share token never carries agent rights.
        assert!(
            a.clients.iter().any(|(n, t)| n == "agents" && t == "agent"),
            "{:?}",
            a.clients
        );

        let off = access(
            &Config {
                share_agents: false,
                ..cfg.clone()
            },
            true,
        );
        assert_eq!(off.agents, None);
        let empty = access(
            &Config {
                agent_token: String::new(),
                ..cfg
            },
            true,
        );
        assert_eq!(empty.agents, None);
    }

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
            size: n,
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

    /// The proxy's callbacks without a window: the same bookkeeping
    /// [`FrontUp`] does, on a bare [`App`].
    struct Through(std::sync::Arc<App>, String);

    impl crate::gate::Upstream for Through {
        fn backend(&self, _wake: bool) -> crate::gate::BoxFuture<Result<String, String>> {
            let a = self.1.clone();
            Box::pin(async move { Ok(a) })
        }
        fn model(&self) -> String {
            "m".into()
        }
        fn used(&self, client: &str, path: &str, body: Option<Vec<u8>>) {
            note_used(&self.0, client, path, body);
        }
        fn oversized(&self, client: &str, path: &str, len: usize) {
            note_oversized(&self.0, client, path, len);
        }
    }

    /// Sends one generation request through a real proxy listener.
    async fn send(port: u16, client: &str, declared: usize, body: &[u8]) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut c = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let head = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nx-tachyon-client: {client}\r\ncontent-length: {declared}\r\n\r\n"
        );
        c.write_all(head.as_bytes()).await.unwrap();
        // A body past the kept size is not read by the proxy, only passed on;
        // the stub answers at once, so a partial body is enough.
        let _ = c.write_all(body).await;
        let mut out = Vec::new();
        let _ = c.read_to_end(&mut out).await;
    }

    #[tokio::test]
    async fn pin_names_the_size_of_a_request_too_large_to_keep() {
        let stub = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stub_addr = stub.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for mut s in stub.incoming().flatten() {
                let mut b = [0u8; 4096];
                let _ = s.read(&mut b);
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                );
            }
        });
        let dir = std::env::temp_dir().join(format!("tachyon-pin-cap-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = std::sync::Arc::new(App::new(dir.clone(), dir.clone()));
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let access = crate::gate::Access {
            open: true,
            ..Default::default()
        };
        let l = crate::gate::Listener::bind(
            &format!("127.0.0.1:{port}"),
            access,
            std::sync::Arc::new(Through(state.clone(), stub_addr)),
        )
        .unwrap();
        let big = crate::gate::MAX_KEPT + 1;

        // Only large requests: the client has sent one, so Pin says why it
        // cannot pin, not "no request yet".
        send(port, "only-big", big, b"{").await;
        let err = pin(&state, "only-big", true).unwrap_err();
        assert!(
            err.contains("too large") && err.contains(&big.to_string()),
            "{err}"
        );
        assert!(!pin_file(&state, "only-big").exists());

        // A small request, then a large one: the large one is the latest, so
        // the older small request is not pinned in its place.
        send(port, "both", 2, b"{}").await;
        assert!(pin(&state, "both", true).is_ok());
        let _ = pin(&state, "both", false);
        send(port, "both", big, b"{").await;
        let err = pin(&state, "both", true).unwrap_err();
        assert!(err.contains("too large"), "{err}");
        assert!(!pin_file(&state, "both").exists());

        // A small request after that is pinnable again.
        send(port, "both", 2, b"{}").await;
        assert!(pin(&state, "both", true).is_ok());
        l.stop();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_old_pin_is_not_used() {
        let dir = std::env::temp_dir().join(format!("tachyon-pin-age-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let state = App::new(dir.clone(), dir.clone());
        std::fs::create_dir_all(pins_dir(&state.data_dir)).unwrap();
        let file = pin_file(&state, "omp");
        std::fs::write(
            &file,
            br#"{"client":"omp","path":"/v1/chat/completions","body":"x","at":0}"#,
        )
        .unwrap();
        assert!(pinned(&state, "omp"));
        let old = std::time::SystemTime::now() - Duration::from_secs(PIN_AGE_S + 60);
        std::fs::File::options()
            .write(true)
            .open(&file)
            .unwrap()
            .set_modified(old)
            .unwrap();
        assert!(!pinned(&state, "omp"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pin_files_follow_one_rule_and_unusable_ones_are_removed() {
        let dir = std::env::temp_dir().join(format!("tachyon-pin-rule-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let pin_json = |body_len: usize| {
            serde_json::json!({"client": "c", "path": "/v1/chat/completions", "body": "x".repeat(body_len), "at": 0})
                .to_string()
        };
        // A body over the cap, though the file is well under the file bound.
        std::fs::write(dir.join("old-big.json"), pin_json(MAX_PIN + 1)).unwrap();
        // A body at the cap whose escaped form is larger than the cap.
        let escaped = serde_json::json!({"body": "\"".repeat(MAX_PIN)}).to_string();
        assert!(escaped.len() > MAX_PIN);
        std::fs::write(dir.join("quotes.json"), escaped).unwrap();
        std::fs::write(dir.join("small.json"), pin_json(10)).unwrap();
        let expired = dir.join("expired.json");
        std::fs::write(&expired, pin_json(10)).unwrap();
        std::fs::File::options()
            .write(true)
            .open(&expired)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(PIN_AGE_S + 60))
            .unwrap();
        std::fs::write(dir.join("notes.txt"), "keep").unwrap();
        assert!(!pinned_file(&dir.join("old-big.json")));
        assert!(pinned_file(&dir.join("quotes.json")));
        assert!(pinned_file(&dir.join("small.json")));
        assert!(!pinned_file(&expired));
        prune_pins(&dir);
        assert!(!dir.join("old-big.json").exists() && !expired.exists());
        assert!(dir.join("quotes.json").exists() && dir.join("small.json").exists());
        assert!(dir.join("notes.txt").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pins_have_a_size_cap_and_an_age_limit() {
        assert!(sized(MAX_PIN as u64));
        assert!(!sized(MAX_PIN as u64 + 1));
        assert!(fresh(1_000, 1_000 + PIN_AGE_S));
        assert!(!fresh(1_000, 1_000 + PIN_AGE_S + 1));
        // A clock that went back does not expire every pin.
        assert!(fresh(2_000, 1_000));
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
