//! The proxy in front of the server, for the network share and for the
//! on-demand front door.
//!
//! A connection's request head is read and the client named: by the token it
//! carries (`Authorization: Bearer` or `x-api-key`) when that matches a named
//! client, else, where no token is required, by the `x-tachyon-client` it
//! sent or the product in its `User-Agent`. The head is passed on with
//! `x-tachyon-client` set to that name and `connection: close`, so every
//! request comes on a connection of its own and carries its client's name to
//! the server's per-client metrics; the rest, streaming included, is copied
//! both ways as is.
//!
//! The server address comes from an [`Upstream`], which may start the server
//! first. Requests that only look (health, readiness, model lists) never
//! start it: while it is stopped they get an answer from here.
//!
//! Connections that have not yet shown who they are hold a place among at
//! most [`MAX_PENDING`], [`MAX_PENDING_PER_PEER`] from one address, and must
//! send their whole request head within [`HEAD_DEADLINE`].

use std::collections::HashMap;
use std::future::Future;
use std::net::IpAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex, RwLock};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const MAX_HEAD: usize = 64 * 1024;
/// All of a request head must arrive within this time, however slowly.
const HEAD_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);
/// Connections that have not yet shown a token, at most; more are dropped.
const MAX_PENDING: usize = 128;
/// The same, from one address, so that one machine cannot take every slot.
const MAX_PENDING_PER_PEER: usize = 16;
/// The largest body of an `/agent/...` request: a prompt, typed on a phone.
const MAX_AGENT_BODY: usize = 256 * 1024;
/// Request bodies kept per client for pinning, at most: a pin refuses a
/// larger one, so nothing more is held for it; only its size is reported
/// through [`Upstream::oversized`].
pub const MAX_KEPT: usize = 1024 * 1024;

pub type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// Where requests go.
pub trait Upstream: Send + Sync + 'static {
    /// `host:port` of the server. `wake`: start it first when it is stopped.
    fn backend(&self, wake: bool) -> BoxFuture<Result<String, String>>;
    /// The served model id, for the answers given while it is stopped.
    fn model(&self) -> String;
    /// A request that needs the model starts the server: looking requests
    /// then get an answer from here while it is stopped.
    fn on_demand(&self) -> bool {
        false
    }
    /// A request of `client` that needs the model went through; `body` is
    /// the whole JSON body of a generation request when it was small enough
    /// to keep.
    fn used(&self, client: &str, path: &str, body: Option<Vec<u8>>);
    /// A generation request of `client` declared a body of `len` bytes, more
    /// than is kept: it is now the client's latest request, which a pin
    /// must refuse rather than fall back to an older one.
    fn oversized(&self, _client: &str, _path: &str, _len: usize) {}
    /// A request for `/agent/...` from the token in [`Access::agents`]:
    /// the status and JSON body to answer.
    fn agent(
        &self,
        _method: &str,
        _path: &str,
        _body: Vec<u8>,
    ) -> BoxFuture<(u16, serde_json::Value)> {
        Box::pin(async {
            (
                404,
                serde_json::json!({ "error": { "message": "No agents here." } }),
            )
        })
    }
}

/// Who may come in.
#[derive(Clone, Debug, Default)]
pub struct Access {
    /// Named clients and their tokens.
    pub clients: Vec<(String, String)>,
    /// Requests without a known token are let through (loopback).
    pub open: bool,
    /// The phone page's fixed files ([`crate::web`]) are answered without a
    /// token.
    pub page: bool,
    /// The one token that may use `/agent/...`, which runs coding agents
    /// on this computer; `None`: nobody may.
    pub agents: Option<String>,
}

type Peers = Arc<Mutex<HashMap<IpAddr, usize>>>;

/// A place among the connections that have not yet shown a token; freed on drop.
pub struct Pending {
    _slot: OwnedSemaphorePermit,
    peer: IpAddr,
    peers: Peers,
}

impl Drop for Pending {
    fn drop(&mut self) {
        let mut peers = self.peers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = peers.get_mut(&self.peer) {
            *n -= 1;
            if *n == 0 {
                peers.remove(&self.peer);
            }
        }
    }
}

fn admit(slots: &Arc<Semaphore>, peers: &Peers, peer: IpAddr) -> Option<Pending> {
    let mut count = peers.lock().unwrap_or_else(|e| e.into_inner());
    if count.get(&peer).copied().unwrap_or(0) >= MAX_PENDING_PER_PEER {
        return None;
    }
    let slot = slots.clone().try_acquire_owned().ok()?;
    *count.entry(peer).or_insert(0) += 1;
    Some(Pending {
        _slot: slot,
        peer,
        peers: peers.clone(),
    })
}

/// Sends an answer given before the client is known, within the head
/// deadline, so a client that does not read cannot keep its place.
async fn answer(conn: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    let sent = async {
        conn.write_all(bytes).await?;
        conn.shutdown().await
    };
    tokio::time::timeout(HEAD_DEADLINE, sent)
        .await
        .unwrap_or_else(|_| Err(std::io::Error::from(std::io::ErrorKind::TimedOut)))
}

/// Reads up to the end of the request head, whose offset it returns; `None`
/// when the client closes first.
async fn read_head(conn: &mut TcpStream, buf: &mut Vec<u8>) -> std::io::Result<Option<usize>> {
    loop {
        if conn.read_buf(buf).await? == 0 {
            return Ok(None);
        }
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            return Ok(Some(i));
        }
        if buf.len() > MAX_HEAD {
            return Err(std::io::Error::from(std::io::ErrorKind::InvalidData));
        }
    }
}

/// Compares in time that does not depend on where the inputs differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

fn header<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.split("\r\n").skip(1).find_map(|line| {
        let (k, v) = line.split_once(':')?;
        k.trim().eq_ignore_ascii_case(name).then(|| v.trim())
    })
}

/// Headers the gate decides on; a head with two of one is refused, so the
/// gate and the server cannot read different values.
const ONCE: [&str; 5] = [
    "authorization",
    "x-api-key",
    "x-tachyon-client",
    "content-length",
    "transfer-encoding",
];

/// Whether the gate and the server read `head` the same way: lines end in
/// CRLF and nowhere else, no folded lines, field names without spaces, one
/// copy of each header in [`ONCE`], and not both a length and an encoding.
pub fn well_formed(head: &str) -> bool {
    let mut lines = head.split("\r\n");
    if lines
        .next()
        .is_none_or(|l| l.is_empty() || l.contains(['\r', '\n', '\0']))
    {
        return false;
    }
    let mut count = [0u8; ONCE.len()];
    for line in lines {
        if line.contains(['\r', '\n', '\0']) || line.starts_with([' ', '\t']) {
            return false;
        }
        let Some((name, _)) = line.split_once(':') else {
            return false;
        };
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_graphic()) {
            return false;
        }
        if let Some(i) = ONCE.iter().position(|h| name.eq_ignore_ascii_case(h)) {
            count[i] += 1;
            if count[i] > 1 {
                return false;
            }
        }
    }
    !(count[3] > 0 && count[4] > 0)
}

/// A client name as the gate passes it on: printable ASCII, at most 64.
fn clean(name: &str) -> Option<String> {
    let name: String = name
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ')
        .take(64)
        .collect();
    let name = name.trim();
    (!name.is_empty()).then(|| name.to_string())
}

/// The token a request head carries, if any.
pub fn token(head: &str) -> Option<&str> {
    if let Some(v) = header(head, "authorization")
        && v.get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("bearer "))
    {
        return Some(v[7..].trim()).filter(|t| !t.is_empty());
    }
    header(head, "x-api-key").filter(|t| !t.is_empty())
}

/// The client whose token a request carries, if the token is known.
fn known(head: &str, access: &Access) -> Option<String> {
    let t = token(head)?;
    // Every token is compared, so the time does not tell which matched.
    let mut hit = None;
    for (name, known) in &access.clients {
        if same(t, known) && hit.is_none() {
            hit = Some(name.clone());
        }
    }
    hit
}

/// The name of the client a request comes from, or `None` when it may not
/// come in.
pub fn client(head: &str, access: &Access) -> Option<String> {
    if let Some(name) = known(head, access) {
        return Some(name);
    }
    if !access.open {
        return None;
    }
    let named = header(head, "x-tachyon-client").and_then(clean);
    let agent = header(head, "user-agent").and_then(|ua| clean(ua.split([' ', '/']).next()?));
    Some(named.or(agent).unwrap_or_else(|| "local".into()))
}

/// Requests that only look at the server; they never start it.
pub fn looks_only(method: &str, path: &str) -> bool {
    let path = path.split('?').next().unwrap_or(path);
    method.eq_ignore_ascii_case("HEAD")
        || (method.eq_ignore_ascii_case("GET")
            && (matches!(
                path,
                "/" | "/health"
                    | "/ready"
                    | "/metrics"
                    | "/nice"
                    | "/v1/models"
                    | "/api/tags"
                    | "/api/version"
                    | "/api/ps"
            ) || path.starts_with("/v1/models/")))
}

/// Paths whose bodies are generation requests worth keeping for a pin.
pub fn generation_path(path: &str) -> bool {
    matches!(
        path.split('?').next().unwrap_or(path),
        "/v1/chat/completions" | "/v1/messages" | "/v1/responses" | "/api/chat"
    )
}

/// The head with the client's name set and the connection closed after the
/// reply; hop-by-hop and spoofed headers are dropped. With `host`, the
/// `Host` header is replaced by it.
pub fn rewrite(head: &str, client: &str, host: Option<&str>) -> String {
    let mut lines = head.split("\r\n");
    let mut out = String::with_capacity(head.len() + 64);
    out.push_str(lines.next().unwrap_or(""));
    for line in lines {
        let name = line.split(':').next().unwrap_or("").trim();
        if [
            "connection",
            "keep-alive",
            "proxy-connection",
            "x-tachyon-client",
        ]
        .iter()
        .any(|h| name.eq_ignore_ascii_case(h))
            || (host.is_some() && name.eq_ignore_ascii_case("host"))
        {
            continue;
        }
        out.push_str("\r\n");
        out.push_str(line);
    }
    if let Some(host) = host {
        out.push_str(&format!("\r\nhost: {host}"));
    }
    let name = clean(client).unwrap_or_else(|| "local".into());
    out.push_str(&format!(
        "\r\nx-tachyon-client: {name}\r\nconnection: close\r\n\r\n"
    ));
    out
}

fn reply(status: &str, body: &serde_json::Value) -> Vec<u8> {
    let body = body.to_string();
    format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

fn error(status: &str, kind: &str, message: &str) -> Vec<u8> {
    reply(
        status,
        &serde_json::json!({ "error": { "message": message, "type": kind } }),
    )
}

/// What a looking request gets while the server is stopped.
pub fn stopped_reply(path: &str, model: &str, why: &str) -> Vec<u8> {
    let path = path.split('?').next().unwrap_or(path);
    let model_entry =
        serde_json::json!({ "id": model, "object": "model", "created": 0, "owned_by": "tachyon" });
    match path {
        "/health" => reply("200 OK", &serde_json::json!({ "status": "ok" })),
        "/v1/models" => reply(
            "200 OK",
            &serde_json::json!({ "object": "list", "data": [model_entry] }),
        ),
        p if p.strip_prefix("/v1/models/") == Some(model) => reply("200 OK", &model_entry),
        "/api/tags" => reply(
            "200 OK",
            &serde_json::json!({ "models": [{ "name": model, "model": model, "size": 0, "digest": "", "details": {} }] }),
        ),
        "/api/ps" => reply("200 OK", &serde_json::json!({ "models": [] })),
        "/api/version" => reply("200 OK", &serde_json::json!({ "version": "0.12.0" })),
        _ => reply(
            "503 Service Unavailable",
            &serde_json::json!({ "status": "not_ready", "reason": why }),
        ),
    }
}

fn content_length(head: &str) -> Option<usize> {
    header(head, "content-length")?.parse().ok()
}

/// Serves one connection; `pending` is its place until the client is known.
pub async fn handle(
    mut conn: TcpStream,
    access: Arc<RwLock<Access>>,
    up: Arc<dyn Upstream>,
    pending: Pending,
) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let end = match tokio::time::timeout(HEAD_DEADLINE, read_head(&mut conn, &mut buf)).await {
        Err(_) => return Err(std::io::Error::from(std::io::ErrorKind::TimedOut)),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::InvalidData => {
            return answer(
                &mut conn,
                &error(
                    "431 Request Header Fields Too Large",
                    "invalid_request_error",
                    "request head too large",
                ),
            )
            .await;
        }
        Ok(Err(e)) => return Err(e),
        Ok(Ok(None)) => return Ok(()),
        Ok(Ok(Some(i))) => i,
    };
    // The head goes on to the server as it came, so it is refused rather
    // than repaired when the two could read it differently.
    let head = match std::str::from_utf8(&buf[..end]) {
        Ok(h) if well_formed(h) => h.to_string(),
        _ => {
            return answer(
                &mut conn,
                &error(
                    "400 Bad Request",
                    "invalid_request_error",
                    "malformed request head",
                ),
            )
            .await;
        }
    };
    let mut rest = buf.split_off(end + 4);
    let access = access.read().unwrap().clone();
    if access.page
        && let Some(page) = crate::web::respond(&head)
    {
        return answer(&mut conn, &page).await;
    }
    let Some(name) = client(&head, &access) else {
        return answer(
            &mut conn,
            &error(
                "401 Unauthorized",
                "authentication_error",
                "This tachyon server is shared with a token. Send it as a bearer token.",
            ),
        )
        .await;
    };
    drop(pending);
    let mut parts = head.split_whitespace();
    let (method, path) = (
        parts.next().unwrap_or(""),
        parts.next().unwrap_or("/").to_string(),
    );
    if path == "/agent" || path.starts_with("/agent/") {
        return agent(&mut conn, &head, &access, up.as_ref(), method, &path, rest).await;
    }
    let looking = looks_only(method, &path);
    let addr = match up.backend(!looking).await {
        Ok(a) => a,
        Err(why) if looking && up.on_demand() => {
            return conn
                .write_all(&stopped_reply(&path, &up.model(), &why))
                .await;
        }
        Err(why) => {
            return conn
                .write_all(&error("503 Service Unavailable", "server_error", &why))
                .await;
        }
    };
    // A generation body small enough to keep is read whole first, so a pin
    // can replay it. A client that waits for `100 Continue` is left alone.
    let mut kept = None;
    let waits = header(&head, "expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue"));
    let declared = content_length(&head);
    let too_big = declared.filter(|n| generation_path(&path) && *n > MAX_KEPT);
    if generation_path(&path)
        && !waits
        && let Some(len) = declared.filter(|n| *n <= MAX_KEPT)
    {
        let read = async {
            while rest.len() < len {
                if conn.read_buf(&mut rest).await? == 0 {
                    break;
                }
            }
            Ok::<_, std::io::Error>(())
        };
        tokio::time::timeout(std::time::Duration::from_secs(60), read)
            .await
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))??;
        if rest.len() >= len {
            kept = Some(rest[..len].to_vec());
        }
    }
    let mut server = match TcpStream::connect(addr.as_str()).await {
        Ok(s) => s,
        Err(_) => {
            return conn
                .write_all(&error(
                    "502 Bad Gateway",
                    "server_error",
                    "The tachyon server is not running.",
                ))
                .await;
        }
    };
    let _ = server.set_nodelay(true);
    // The server answers only IP and loopback names unless told otherwise
    // (DNS rebinding). A client with a known token is not a rebinding page,
    // so its request goes on under the server's own address, whatever name
    // it used for this computer; any other request keeps its `Host` for the
    // server to check.
    let proven = known(&head, &access).is_some();
    let mut first = rewrite(&head, &name, proven.then_some(addr.as_str())).into_bytes();
    first.extend_from_slice(&rest);
    server.write_all(&first).await?;
    if !looking {
        up.used(&name, &path, kept);
        if let Some(len) = too_big {
            up.oversized(&name, &path, len);
        }
    }
    tokio::io::copy_bidirectional(&mut conn, &mut server)
        .await
        .map(|_| ())
}

/// An `/agent/...` request, answered here: it never reaches the server.
async fn agent(
    conn: &mut TcpStream,
    head: &str,
    access: &Access,
    up: &dyn Upstream,
    method: &str,
    path: &str,
    mut rest: Vec<u8>,
) -> std::io::Result<()> {
    let allowed = access
        .agents
        .as_deref()
        .zip(token(head))
        .is_some_and(|(a, t)| same(t, a));
    if !allowed {
        return answer(
            conn,
            &error(
                "403 Forbidden",
                "permission_error",
                "Coding agents are not shared here. In Tachyon on the computer, turn on Coding agents under Settings, Share on the network, and connect with its agent token (not the share token in the QR code).",
            ),
        )
        .await;
    }
    let len = content_length(head).unwrap_or(0);
    if len > MAX_AGENT_BODY {
        return answer(
            conn,
            &error(
                "413 Payload Too Large",
                "invalid_request_error",
                "request body too large",
            ),
        )
        .await;
    }
    let read = async {
        while rest.len() < len {
            if conn.read_buf(&mut rest).await? == 0 {
                break;
            }
        }
        Ok::<_, std::io::Error>(())
    };
    tokio::time::timeout(std::time::Duration::from_secs(60), read)
        .await
        .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))??;
    rest.truncate(len);
    let (status, body) = up.agent(method, path, rest).await;
    let line = match status {
        200 => "200 OK",
        400 => "400 Bad Request",
        404 => "404 Not Found",
        _ => "500 Internal Server Error",
    };
    answer(conn, &reply(line, &body)).await
}

/// A listener that serves every connection with [`handle`].
pub struct Listener {
    task: tauri::async_runtime::JoinHandle<()>,
    pub access: Arc<RwLock<Access>>,
}

impl Listener {
    pub fn bind(addr: &str, access: Access, up: Arc<dyn Upstream>) -> Result<Self, String> {
        let std_listener = std::net::TcpListener::bind(addr)
            .map_err(|e| format!("cannot listen on {addr}: {e}"))?;
        std_listener
            .set_nonblocking(true)
            .map_err(|e| e.to_string())?;
        let access = Arc::new(RwLock::new(access));
        let shared = access.clone();
        let task = tauri::async_runtime::spawn(async move {
            let Ok(listener) = tokio::net::TcpListener::from_std(std_listener) else {
                return;
            };
            let slots = Arc::new(Semaphore::new(MAX_PENDING));
            let peers: Peers = Arc::default();
            while let Ok((sock, from)) = listener.accept().await {
                let Some(pending) = admit(&slots, &peers, from.ip()) else {
                    continue;
                };
                let _ = sock.set_nodelay(true);
                tokio::spawn(handle(sock, shared.clone(), up.clone(), pending));
            }
        });
        Ok(Self { task, access })
    }

    pub fn stop(self) {
        self.task.abort();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    fn head(h: &str) -> String {
        format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\n{h}")
    }

    #[test]
    fn names_clients_by_token_then_header_then_agent() {
        let shared = Access {
            clients: vec![("laptop".into(), "s3cret".into())],
            open: false,
            page: false,
            agents: None,
        };
        assert_eq!(
            client(&head("Authorization: Bearer s3cret"), &shared).as_deref(),
            Some("laptop")
        );
        assert_eq!(
            client(&head("x-api-key: s3cret"), &shared).as_deref(),
            Some("laptop")
        );
        assert_eq!(client(&head("authorization: bearer s3cre"), &shared), None);
        assert_eq!(client(&head("user-agent: omp/1.2"), &shared), None);
        let local = Access {
            open: true,
            ..shared
        };
        assert_eq!(
            client(&head("user-agent: opencode/0.9 (darwin)"), &local).as_deref(),
            Some("opencode")
        );
        assert_eq!(
            client(&head("x-tachyon-client: ci\r\nuser-agent: curl/8"), &local).as_deref(),
            Some("ci")
        );
        assert_eq!(
            client(&head("Authorization: Bearer other"), &local).as_deref(),
            Some("local")
        );
    }

    #[test]
    fn refuses_heads_the_server_could_read_differently() {
        assert!(well_formed(&head(
            "authorization: Bearer a\r\ncontent-length: 2"
        )));
        assert!(well_formed("GET /health HTTP/1.1"));
        // A bare LF would hide a second header from the gate's rewrite.
        assert!(!well_formed(&head("x-a: 1\nx-tachyon-client: other")));
        assert!(!well_formed(&head("x-a: 1\rx-b: 2")));
        assert!(!well_formed(&head("x-a: 1\r\n authorization: Bearer a")));
        assert!(!well_formed(&head("authorization : Bearer a")));
        assert!(!well_formed(&head("no colon")));
        assert!(!well_formed(&head(
            "authorization: Bearer a\r\nAuthorization: Bearer b"
        )));
        assert!(!well_formed(&head(
            "x-tachyon-client: a\r\nx-tachyon-client: b"
        )));
        assert!(!well_formed(&head(
            "content-length: 2\r\ntransfer-encoding: chunked"
        )));
        assert!(!well_formed("\r\nhost: x"));
    }

    #[test]
    fn client_names_are_short_and_printable() {
        let local = Access {
            clients: vec![],
            open: true,
            page: false,
            agents: None,
        };
        let long = "a".repeat(5000);
        assert_eq!(
            client(&head(&format!("x-tachyon-client: {long}")), &local).map(|n| n.len()),
            Some(64)
        );
        assert_eq!(
            client(
                &head("x-tachyon-client: \u{7f}\u{1}\r\nuser-agent: omp/1"),
                &local
            )
            .as_deref(),
            Some("omp")
        );
    }

    #[test]
    fn rewrites_the_head_for_one_request_per_connection() {
        let h = head("Connection: keep-alive\r\nX-Tachyon-Client: spoof\r\ncontent-length: 2");
        let out = rewrite(&h, "laptop", None);
        assert!(
            out.starts_with(
                "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 2\r\n"
            )
        );
        assert!(out.ends_with("x-tachyon-client: laptop\r\nconnection: close\r\n\r\n"));
        assert!(!out.contains("spoof") && !out.contains("keep-alive"));
        let moved = rewrite(
            &head("Host: studio.local:8080\r\ncontent-length: 2"),
            "laptop",
            Some("127.0.0.1:9100"),
        );
        assert_eq!(
            moved.matches("host:").count() + moved.matches("Host:").count(),
            1,
            "{moved}"
        );
        assert!(
            moved.contains("\r\nhost: 127.0.0.1:9100\r\n") && !moved.contains("studio"),
            "{moved}"
        );
    }

    #[test]
    fn only_generation_requests_wake_the_server() {
        assert!(looks_only("GET", "/v1/models"));
        assert!(looks_only("GET", "/api/tags"));
        assert!(looks_only("GET", "/health?x=1"));
        assert!(!looks_only("POST", "/v1/chat/completions"));
        assert!(!looks_only("POST", "/api/show"));
        assert!(
            String::from_utf8(stopped_reply("/ready", "m", "stopped"))
                .unwrap()
                .starts_with("HTTP/1.1 503")
        );
        assert!(
            String::from_utf8(stopped_reply("/v1/models", "m", ""))
                .unwrap()
                .contains("\"id\":\"m\"")
        );
    }

    struct Fixed {
        addr: Option<String>,
        on_demand: bool,
        seen: Mutex<Vec<(String, Option<Vec<u8>>)>>,
    }

    impl Upstream for Fixed {
        fn backend(&self, _wake: bool) -> BoxFuture<Result<String, String>> {
            let a = self.addr.clone().ok_or_else(|| "stopped".to_string());
            Box::pin(async move { a })
        }
        fn model(&self) -> String {
            "m".into()
        }
        fn on_demand(&self) -> bool {
            self.on_demand
        }
        fn used(&self, client: &str, _path: &str, body: Option<Vec<u8>>) {
            self.seen.lock().unwrap().push((client.into(), body));
        }
    }

    /// Answers `/agent/...` with what it was asked.
    struct Agents;

    impl Upstream for Agents {
        fn backend(&self, _wake: bool) -> BoxFuture<Result<String, String>> {
            Box::pin(async { Err("no server".to_string()) })
        }
        fn model(&self) -> String {
            "m".into()
        }
        fn used(&self, _: &str, _: &str, _: Option<Vec<u8>>) {}
        fn agent(
            &self,
            method: &str,
            path: &str,
            body: Vec<u8>,
        ) -> BoxFuture<(u16, serde_json::Value)> {
            let v = serde_json::json!({ "method": method, "path": path, "body": String::from_utf8_lossy(&body) });
            Box::pin(async move { (200, v) })
        }
    }

    #[tokio::test]
    async fn only_the_agent_token_reaches_the_agents() {
        let port = free();
        let access = Access {
            clients: vec![
                ("shared".into(), "share".into()),
                ("editor".into(), "ed".into()),
            ],
            open: true,
            page: true,
            agents: Some("agent".into()),
        };
        let l = Listener::bind(&format!("127.0.0.1:{port}"), access, Arc::new(Agents)).unwrap();
        let post = |auth: &str| {
            format!(
                "POST /agent/prompt HTTP/1.1\r\nhost: x\r\n{auth}content-length: 13\r\n\r\n{{\"text\":\"hi\"}}"
            )
        };
        let ok = ask_port(port, &post("authorization: Bearer agent\r\n")).await;
        assert!(ok.starts_with("HTTP/1.1 200 OK"), "{ok}");
        assert!(
            ok.contains(r#""body":"{\"text\":\"hi\"}""#)
                && ok.contains(r#""path":"/agent/prompt""#),
            "{ok}"
        );
        // The share token (what the QR link carries) and another client's
        // token may use the model but not the agents; nor may loopback
        // without a token.
        assert!(
            ask_port(port, &post("authorization: Bearer share\r\n"))
                .await
                .starts_with("HTTP/1.1 403")
        );
        assert!(
            ask_port(port, &post("authorization: Bearer ed\r\n"))
                .await
                .starts_with("HTTP/1.1 403")
        );
        assert!(ask_port(port, &post("")).await.starts_with("HTTP/1.1 403"));
        let big = "POST /agent/prompt HTTP/1.1\r\nhost: x\r\nauthorization: Bearer agent\r\ncontent-length: 999999\r\n\r\n";
        assert!(ask_port(port, big).await.starts_with("HTTP/1.1 413"));
        l.stop();
    }

    #[tokio::test]
    async fn forwards_with_the_client_name_and_keeps_the_body() {
        let upstream = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let up_addr = upstream.local_addr().unwrap().to_string();
        let got = Arc::new(Mutex::new(String::new()));
        let got2 = got.clone();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for mut s in upstream.incoming().flatten() {
                // Reads until the two-byte body is in, however it arrives.
                let mut all = Vec::new();
                let mut b = [0u8; 4096];
                s.set_read_timeout(Some(std::time::Duration::from_secs(2)))
                    .unwrap();
                while !all.ends_with(b"{}") {
                    match s.read(&mut b) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => all.extend_from_slice(&b[..n]),
                    }
                }
                *got2.lock().unwrap() = String::from_utf8_lossy(&all).into_owned();
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok",
                );
            }
        });
        let up = Arc::new(Fixed {
            addr: Some(up_addr),
            on_demand: false,
            seen: Mutex::new(Vec::new()),
        });
        let access = Access {
            clients: vec![("laptop".into(), "tok".into())],
            open: false,
            page: false,
            agents: None,
        };
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let l = Listener::bind(&format!("127.0.0.1:{port}"), access, up.clone()).unwrap();
        let ask = |h: &'static str| async move {
            let mut c = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            c.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 2\r\n{h}\r\n{{}}").as_bytes()).await.unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).await.unwrap();
            out
        };
        assert!(ask("").await.starts_with("HTTP/1.1 401"));
        assert!(ask("authorization: Bearer tok\r\n").await.ends_with("ok"));
        let seen = got.lock().unwrap().clone();
        assert!(
            seen.contains("x-tachyon-client: laptop\r\nconnection: close\r\n\r\n{}"),
            "{seen}"
        );
        assert!(
            seen.contains(&format!("\r\nhost: {}\r\n", up.addr.as_deref().unwrap()))
                && !seen.contains("host: x"),
            "{seen}"
        );
        assert_eq!(
            up.seen.lock().unwrap()[0],
            ("laptop".to_string(), Some(b"{}".to_vec()))
        );
        l.stop();
    }

    async fn ask_port(port: u16, req: &str) -> String {
        let mut c = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
        c.write_all(req.as_bytes()).await.unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).await.unwrap();
        out
    }

    fn free() -> u16 {
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        probe.local_addr().unwrap().port()
    }

    #[tokio::test]
    async fn page_is_public_only_where_allowed_and_carries_no_api() {
        let upstream = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let up_addr = upstream.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for mut s in upstream.incoming().flatten() {
                let mut b = [0u8; 1024];
                let _ = s.read(&mut b);
                let _ = s.write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\nconnection: close\r\n\r\nsecret",
                );
            }
        });
        let up = Arc::new(Fixed {
            addr: Some(up_addr),
            on_demand: false,
            seen: Mutex::new(Vec::new()),
        });
        let port = free();
        let access = Access {
            clients: vec![("shared".into(), "tok".into())],
            open: false,
            page: true,
            agents: None,
        };
        let l = Listener::bind(&format!("127.0.0.1:{port}"), access, up.clone()).unwrap();
        let page = ask_port(port, "GET / HTTP/1.1\r\nhost: x\r\n\r\n").await;
        assert!(
            page.starts_with("HTTP/1.1 200 OK") && page.contains("<html"),
            "{page}"
        );
        assert!(!page.contains("secret"));
        assert!(
            ask_port(port, "GET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n")
                .await
                .starts_with("HTTP/1.1 401")
        );
        assert!(
            ask_port(port, "GET /metrics?token=tok HTTP/1.1\r\nhost: x\r\n\r\n")
                .await
                .starts_with("HTTP/1.1 401")
        );
        let piggyback = ask_port(
            port,
            "GET / HTTP/1.1\r\nhost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n",
        )
        .await;
        assert!(!piggyback.contains("secret"));
        assert_eq!(piggyback.matches("HTTP/1.1").count(), 1);
        l.stop();

        let port = free();
        let l = Listener::bind(
            &format!("127.0.0.1:{port}"),
            Access {
                clients: vec![],
                open: false,
                page: false,
                agents: None,
            },
            up,
        )
        .unwrap();
        assert!(
            ask_port(port, "GET / HTTP/1.1\r\nhost: x\r\n\r\n")
                .await
                .starts_with("HTTP/1.1 401")
        );
        l.stop();
    }

    #[test]
    fn one_peer_cannot_take_every_waiting_place() {
        let slots = Arc::new(Semaphore::new(MAX_PENDING));
        let peers: Peers = Arc::default();
        let (a, b): (IpAddr, IpAddr) = ("10.0.0.1".parse().unwrap(), "10.0.0.2".parse().unwrap());
        let held: Vec<_> = (0..MAX_PENDING_PER_PEER)
            .map(|_| admit(&slots, &peers, a).unwrap())
            .collect();
        assert!(admit(&slots, &peers, a).is_none());
        let other = admit(&slots, &peers, b);
        assert!(other.is_some());
        drop(held);
        assert!(admit(&slots, &peers, a).is_some());
        drop(other);
        assert!(peers.lock().unwrap().get(&b).is_none());
    }

    #[tokio::test]
    async fn a_stopped_server_answers_looks_only_when_on_demand() {
        for on_demand in [true, false] {
            let up = Arc::new(Fixed {
                addr: None,
                on_demand,
                seen: Mutex::new(Vec::new()),
            });
            let port = free();
            let l = Listener::bind(
                &format!("127.0.0.1:{port}"),
                Access {
                    open: true,
                    ..Default::default()
                },
                up.clone(),
            )
            .unwrap();
            let models = ask_port(port, "GET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n").await;
            let chat = ask_port(
                port,
                "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\ncontent-length: 2\r\n\r\n{}",
            )
            .await;
            assert_eq!(models.starts_with("HTTP/1.1 200"), on_demand, "{models}");
            assert!(
                chat.starts_with("HTTP/1.1 503") && chat.contains("stopped"),
                "{chat}"
            );
            assert!(up.seen.lock().unwrap().is_empty());
            l.stop();
        }
    }
}
