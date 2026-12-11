//! Sharing a server on the local network. The server keeps listening on
//! loopback; this app listens on all interfaces and lets a connection through
//! once its request carries the share token (`Authorization: Bearer` or
//! `x-api-key`). The request is passed on with `Connection: close`, so a
//! connection carries one request and every request is checked; the response,
//! streaming included, is copied back as is. The one exception is the phone
//! page (`web`): a request for one of its fixed files is answered here
//! without the token. The service is announced over mDNS as `_tachyon._tcp`,
//! so other Tachyon apps find it.

use serde::Serialize;
use std::collections::HashMap;
use std::net::IpAddr;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub const SERVICE: &str = "_tachyon._tcp.local.";
const MAX_HEAD: usize = 64 * 1024;
/// All of a request head must arrive within this time, however slowly.
const HEAD_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);
/// Connections that have not yet shown a token, at most; more are dropped.
const MAX_PENDING: usize = 128;
/// The same, from one address, so that one machine cannot take every slot.
const MAX_PENDING_PER_PEER: usize = 16;

type Peers = Arc<Mutex<HashMap<IpAddr, usize>>>;

/// A place among the connections that have not yet shown a token; freed on drop.
struct Pending {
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
    Some(Pending { _slot: slot, peer, peers: peers.clone() })
}

async fn answer(client: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    let sent = async {
        client.write_all(bytes).await?;
        client.shutdown().await
    };
    tokio::time::timeout(HEAD_DEADLINE, sent).await.unwrap_or_else(|_| Err(std::io::Error::from(std::io::ErrorKind::TimedOut)))
}

/// Compares in time that does not depend on where the inputs differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Whether a request head carries the token.
pub fn authorized(head: &str, token: &str) -> bool {
    !token.is_empty()
        && head.lines().skip(1).any(|line| {
            let Some((k, v)) = line.split_once(':') else { return false };
            let (k, v) = (k.trim(), v.trim());
            if k.eq_ignore_ascii_case("authorization") {
                v.get(..7).is_some_and(|p| p.eq_ignore_ascii_case("bearer ")) && same(v[7..].trim(), token)
            } else {
                k.eq_ignore_ascii_case("x-api-key") && same(v, token)
            }
        })
}

fn reply(status: &str, message: &str) -> Vec<u8> {
    let body = serde_json::json!({ "error": { "message": message, "type": "authentication_error" } }).to_string();
    format!(
        "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// The request with its `Connection` header replaced by `close`, so the server
/// ends the connection after answering and the next request has to show the
/// token again. A request that asks for an upgrade is passed on unchanged.
fn one_request(buf: &[u8], end: usize) -> Vec<u8> {
    let name = |line: &[u8]| line.split(|b| *b == b':').next().unwrap_or(&[]).to_vec();
    let lines: Vec<&[u8]> = buf[..end].split(|b| *b == b'\n').map(|l| l.strip_suffix(b"\r").unwrap_or(l)).collect();
    if lines.iter().skip(1).any(|l| name(l).eq_ignore_ascii_case(b"upgrade")) {
        return buf.to_vec();
    }
    let mut out = Vec::with_capacity(buf.len() + 20);
    for (i, line) in lines.iter().enumerate() {
        if i == 0 || !name(line).eq_ignore_ascii_case(b"connection") {
            out.extend_from_slice(line);
            out.extend_from_slice(b"\r\n");
        }
    }
    out.extend_from_slice(b"connection: close\r\n\r\n");
    out.extend_from_slice(&buf[end + 4..]);
    out
}

/// Reads up to the end of the request head, whose offset it returns; `None`
/// when the client closes first.
async fn read_head(client: &mut TcpStream, buf: &mut Vec<u8>) -> std::io::Result<Option<usize>> {
    loop {
        if client.read_buf(buf).await? == 0 {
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

async fn handle(mut client: TcpStream, token: Arc<String>, backend: Arc<String>, pending: Pending) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let end = match tokio::time::timeout(HEAD_DEADLINE, read_head(&mut client, &mut buf)).await {
        Err(_) => return Err(std::io::Error::from(std::io::ErrorKind::TimedOut)),
        Ok(Err(e)) if e.kind() == std::io::ErrorKind::InvalidData => {
            return answer(&mut client, &reply("431 Request Header Fields Too Large", "request head too large")).await;
        }
        Ok(Err(e)) => return Err(e),
        Ok(Ok(None)) => return Ok(()),
        Ok(Ok(Some(i))) => i,
    };
    let head = String::from_utf8_lossy(&buf[..end]);
    if let Some(page) = crate::web::respond(&head) {
        return answer(&mut client, &page).await;
    }
    if !authorized(&head, &token) {
        return answer(&mut client, &reply("401 Unauthorized", "This tachyon server is shared with a token. Send it as a bearer token.")).await;
    }
    drop(pending);
    let mut server = match TcpStream::connect(backend.as_str()).await {
        Ok(s) => s,
        Err(_) => return client.write_all(&reply("502 Bad Gateway", "The tachyon server is not running.")).await,
    };
    server.write_all(&one_request(&buf, end)).await?;
    let (mut from_client, mut to_client) = client.split();
    let (mut from_server, mut to_server) = server.split();
    // The request body goes on while the response comes back; the exchange is
    // over when the server has said all it will say.
    let upload = async {
        let _ = tokio::io::copy(&mut from_client, &mut to_server).await;
        let _ = to_server.shutdown().await;
        std::future::pending::<()>().await
    };
    tokio::select! {
        done = tokio::io::copy(&mut from_server, &mut to_client) => done.map(|_| ()),
        () = upload => Ok(()),
    }
}

pub struct Running {
    pub key: String,
    pub port: u16,
    task: tauri::async_runtime::JoinHandle<()>,
    mdns: Option<(mdns_sd::ServiceDaemon, String)>,
}

impl Running {
    /// The full mDNS name this computer announces, to tell it apart in
    /// [`discover`].
    pub fn announced(&self) -> Option<&str> {
        self.mdns.as_ref().map(|(_, name)| name.as_str())
    }

    pub fn stop(self) {
        self.task.abort();
        if let Some((d, name)) = self.mdns {
            let _ = d.unregister(&name);
            let _ = d.shutdown();
        }
    }
}

pub fn host_name() -> String {
    sysinfo::System::host_name()
        .map(|h| h.trim_end_matches(".local").to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "tachyon".into())
}

pub fn instance_name() -> String {
    format!("Tachyon on {}", host_name())
}

/// The mDNS host the announcement points at. It differs from the computer's
/// own `<host>.local`: that name belongs to the system responder, and a second
/// responder publishing addresses for it is a name conflict, which macOS
/// settles by renaming the computer.
pub fn mdns_host(host: &str) -> String {
    let label: String = host.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '-' }).collect();
    format!("tachyon-{}.local.", label.trim_matches('-'))
}

/// Binds the port and starts serving; `key` identifies the settings it runs
/// with, so a change restarts it.
pub fn start(key: String, port: u16, token: String, backend: String, model: &str, announce: bool) -> Result<Running, String> {
    let std_listener = std::net::TcpListener::bind(("0.0.0.0", port)).map_err(|e| format!("cannot listen on port {port}: {e}"))?;
    std_listener.set_nonblocking(true).map_err(|e| e.to_string())?;
    let (token, backend) = (Arc::new(token), Arc::new(backend));
    let task = tauri::async_runtime::spawn(async move {
        let Ok(listener) = TcpListener::from_std(std_listener) else { return };
        let slots = Arc::new(Semaphore::new(MAX_PENDING));
        let peers: Peers = Arc::default();
        while let Ok((sock, from)) = listener.accept().await {
            let Some(permit) = admit(&slots, &peers, from.ip()) else { continue };
            let _ = sock.set_nodelay(true);
            tokio::spawn(handle(sock, token.clone(), backend.clone(), permit));
        }
    });
    let mdns = announce.then(mdns_sd::ServiceDaemon::new).and_then(Result::ok).and_then(|d| {
        let host = mdns_host(&host_name());
        let props = [("path", "/v1"), ("model", model), ("auth", "bearer")];
        let info = mdns_sd::ServiceInfo::new(SERVICE, &instance_name(), &host, "", port, &props[..]).ok()?.enable_addr_auto();
        let name = info.get_fullname().to_string();
        d.register(info).ok()?;
        Some((d, name))
    });
    Ok(Running { key, port, task, mdns })
}

#[derive(Clone, Debug, Serialize)]
pub struct Found {
    pub name: String,
    pub url: String,
    pub model: String,
    pub own: bool,
}

/// Tachyon servers announced on the network, gathered for `wait`.
pub fn discover(wait: std::time::Duration, own: Option<&str>) -> Result<Vec<Found>, String> {
    let d = mdns_sd::ServiceDaemon::new().map_err(|e| format!("mDNS is not available: {e}"))?;
    let rx = d.browse(SERVICE).map_err(|e| e.to_string())?;
    let deadline = std::time::Instant::now() + wait;
    let mut out: Vec<Found> = Vec::new();
    while let Ok(ev) = rx.recv_deadline(deadline) {
        if let mdns_sd::ServiceEvent::ServiceResolved(s) = ev {
            let addrs = s.get_addresses_v4();
            // Loopback answers only reach this computer.
            let looped = addrs.iter().any(|a| a.is_loopback());
            let Some(ip) = addrs.iter().find(|a| !a.is_loopback() && !a.is_link_local()).or(addrs.iter().next()).copied() else { continue };
            let path = s.get_property_val_str("path").unwrap_or("/v1");
            let url = format!("http://{ip}:{}{path}", s.port);
            let name = mdns_sd::instance_name_unescaped(&s.fullname);
            let own = looped || own == Some(s.fullname.as_str());
            if let Some(f) = out.iter_mut().find(|f| f.name == name) {
                f.own |= own;
                continue;
            }
            out.push(Found { own, model: s.get_property_val_str("model").unwrap_or("").to_string(), name, url });
        }
    }
    let _ = d.shutdown();
    Ok(out)
}

/// The address other machines reach this one at: the interface of the
/// default route. Connecting a UDP socket sends nothing.
pub fn lan_ip() -> Option<std::net::IpAddr> {
    let s = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    s.connect("192.0.2.1:9").ok()?;
    Some(s.local_addr().ok()?.ip()).filter(|ip| !ip.is_unspecified())
}

/// The address a phone opens to use this server: the phone page, with the
/// token in the fragment, which a browser never sends to any server.
pub fn phone_url(port: u16, token: &str) -> Option<String> {
    lan_ip().map(|ip| format!("http://{ip}:{port}/#token={token}"))
}

pub fn qr_svg(text: &str) -> String {
    use qrcode::render::svg;
    qrcode::QrCode::new(text.as_bytes())
        .map(|c| {
            c.render::<svg::Color>()
                .min_dimensions(168, 168)
                .dark_color(svg::Color("#0b0e13"))
                .light_color(svg::Color("#ffffff"))
                .build()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn announces_its_own_host_name() {
        assert_eq!(mdns_host("Pavels-MacBook-Pro"), "tachyon-pavels-macbook-pro.local.");
        assert_eq!(mdns_host("My Mac (2)"), "tachyon-my-mac--2.local.");
        assert_ne!(mdns_host("box"), "box.local.");
    }

    #[test]
    fn token_in_either_header_lets_the_request_through() {
        let head = |h: &str| format!("POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\n{h}");
        assert!(authorized(&head("Authorization: Bearer s3cret"), "s3cret"));
        assert!(authorized(&head("authorization: bearer s3cret"), "s3cret"));
        assert!(authorized(&head("x-api-key: s3cret"), "s3cret"));
        assert!(!authorized(&head("Authorization: Bearer s3cre"), "s3cret"));
        assert!(!authorized(&head("Authorization: s3cret"), "s3cret"));
        assert!(!authorized(&head(""), "s3cret"));
        assert!(!authorized(&head("x-api-key: "), ""));
    }

    #[tokio::test]
    async fn proxy_refuses_without_the_token_and_forwards_with_it() {
        let upstream = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let up_addr = upstream.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for mut s in upstream.incoming().flatten() {
                let mut b = [0u8; 1024];
                let _ = s.read(&mut b);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok");
            }
        });
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let run = start("k".into(), port, "tok".into(), up_addr, "m", false).unwrap();
        let ask = |h: &'static str| async move {
            let mut c = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            c.write_all(format!("GET /health HTTP/1.1\r\nhost: x\r\n{h}\r\n").as_bytes()).await.unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).await.unwrap();
            out
        };
        assert!(ask("").await.starts_with("HTTP/1.1 401"));
        assert!(ask("authorization: Bearer tok\r\n").await.ends_with("ok"));
        run.stop();
    }

    #[tokio::test]
    async fn page_is_public_and_a_connection_that_asked_for_it_gets_no_api() {
        let upstream = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let up_addr = upstream.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            use std::io::{Read, Write};
            for mut s in upstream.incoming().flatten() {
                let mut b = [0u8; 1024];
                let _ = s.read(&mut b);
                let _ = s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 6\r\nconnection: close\r\n\r\nsecret");
            }
        });
        let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let run = start("k".into(), port, "tok".into(), up_addr, "m", false).unwrap();
        let ask = |raw: &'static str| async move {
            let mut c = TcpStream::connect(("127.0.0.1", port)).await.unwrap();
            c.write_all(raw.as_bytes()).await.unwrap();
            let mut out = String::new();
            c.read_to_string(&mut out).await.unwrap();
            out
        };
        let page = ask("GET / HTTP/1.1\r\nhost: x\r\n\r\n").await;
        assert!(page.starts_with("HTTP/1.1 200 OK") && page.contains("<html"));
        assert!(!page.contains("secret"));
        assert!(ask("GET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n").await.starts_with("HTTP/1.1 401"));
        assert!(ask("GET /metrics?token=tok HTTP/1.1\r\nhost: x\r\n\r\n").await.starts_with("HTTP/1.1 401"));
        let piggyback = ask("GET / HTTP/1.1\r\nhost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nhost: x\r\n\r\n").await;
        assert!(!piggyback.contains("secret"));
        assert_eq!(piggyback.matches("HTTP/1.1").count(), 1);
        run.stop();
    }

    #[test]
    fn one_peer_cannot_take_every_waiting_place() {
        let slots = Arc::new(Semaphore::new(MAX_PENDING));
        let peers: Peers = Arc::default();
        let (a, b): (IpAddr, IpAddr) = ("10.0.0.1".parse().unwrap(), "10.0.0.2".parse().unwrap());
        let held: Vec<_> = (0..MAX_PENDING_PER_PEER).map(|_| admit(&slots, &peers, a).unwrap()).collect();
        assert!(admit(&slots, &peers, a).is_none());
        let other = admit(&slots, &peers, b);
        assert!(other.is_some());
        drop(held);
        assert!(admit(&slots, &peers, a).is_some());
        drop(other);
        assert!(peers.lock().unwrap().get(&b).is_none());
    }

    #[test]
    fn a_request_is_passed_on_for_one_answer() {
        let raw = b"POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nConnection: keep-alive\r\nauthorization: Bearer t\r\ncontent-length: 2\r\n\r\nhi";
        let end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let out = String::from_utf8(one_request(raw, end)).unwrap();
        assert_eq!(
            out,
            "POST /v1/chat/completions HTTP/1.1\r\nhost: x\r\nauthorization: Bearer t\r\ncontent-length: 2\r\nconnection: close\r\n\r\nhi"
        );
        let upgrade = b"GET /x HTTP/1.1\r\nconnection: Upgrade\r\nupgrade: websocket\r\n\r\n";
        let end = upgrade.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        assert_eq!(one_request(upgrade, end), upgrade.to_vec());
    }

    #[test]
    fn the_phone_link_keeps_the_token_out_of_the_query() {
        if let Some(u) = phone_url(9001, "abc") {
            assert!(u.ends_with(":9001/#token=abc"));
            assert!(!u.contains('?'));
        }
    }

    #[test]
    fn qr_renders_svg() {
        assert!(qr_svg("http://192.168.1.2:9001/v1").starts_with("<?xml"));
    }
}
