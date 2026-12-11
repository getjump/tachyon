//! Sharing a server on the local network. The server keeps listening on
//! loopback; this app listens on all interfaces and lets a connection through
//! once its first request carries the share token (`Authorization: Bearer`
//! or `x-api-key`). The rest of that connection, streaming included, is
//! copied both ways as is. The service is announced over mDNS as
//! `_tachyon._tcp`, so other Tachyon apps find it.

use serde::Serialize;
use std::sync::Arc;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub const SERVICE: &str = "_tachyon._tcp.local.";
const MAX_HEAD: usize = 64 * 1024;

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

async fn handle(mut client: TcpStream, token: Arc<String>, backend: Arc<String>) -> std::io::Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let end = loop {
        let n = tokio::time::timeout(std::time::Duration::from_secs(20), client.read_buf(&mut buf))
            .await
            .map_err(|_| std::io::Error::from(std::io::ErrorKind::TimedOut))??;
        if n == 0 {
            return Ok(());
        }
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > MAX_HEAD {
            return client.write_all(&reply("431 Request Header Fields Too Large", "request head too large")).await;
        }
    };
    let head = String::from_utf8_lossy(&buf[..end]);
    if !authorized(&head, &token) {
        return client
            .write_all(&reply("401 Unauthorized", "This tachyon server is shared with a token. Send it as a bearer token."))
            .await;
    }
    let mut server = match TcpStream::connect(backend.as_str()).await {
        Ok(s) => s,
        Err(_) => return client.write_all(&reply("502 Bad Gateway", "The tachyon server is not running.")).await,
    };
    server.write_all(&buf).await?;
    tokio::io::copy_bidirectional(&mut client, &mut server).await.map(|_| ())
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
        while let Ok((sock, _)) = listener.accept().await {
            let _ = sock.set_nodelay(true);
            tokio::spawn(handle(sock, token.clone(), backend.clone()));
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

    #[test]
    fn qr_renders_svg() {
        assert!(qr_svg("http://192.168.1.2:9001/v1").starts_with("<?xml"));
    }
}
