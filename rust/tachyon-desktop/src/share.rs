//! Sharing a server on the local network. The server keeps listening on
//! loopback; this app listens on all interfaces and lets a request through
//! when it carries the token of a named client ([`crate::gate`]). The one
//! exception is the phone page ([`crate::web`]): a request for one of its
//! fixed files is answered without a token. The service is announced over
//! mDNS as `_tachyon._tcp`, so other Tachyon apps find it.

use crate::gate;
use serde::Serialize;
use std::sync::Arc;

pub const SERVICE: &str = "_tachyon._tcp.local.";

pub struct Running {
    pub key: String,
    pub port: u16,
    listener: gate::Listener,
    mdns: Option<(mdns_sd::ServiceDaemon, String)>,
}

impl Running {
    /// The full mDNS name this computer announces, to tell it apart in
    /// [`discover`].
    pub fn announced(&self) -> Option<&str> {
        self.mdns.as_ref().map(|(_, name)| name.as_str())
    }

    /// New client tokens take effect at once, without a restart.
    pub fn set_access(&self, access: gate::Access) {
        *self.listener.access.write().unwrap() = gate::Access {
            page: true,
            ..access
        };
    }

    pub fn stop(self) {
        self.listener.stop();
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
    let label: String = host
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    format!("tachyon-{}.local.", label.trim_matches('-'))
}

/// Binds the port and starts serving; `key` identifies the settings it runs
/// with, so a change restarts it.
pub fn start(
    key: String,
    port: u16,
    access: gate::Access,
    up: Arc<dyn gate::Upstream>,
    model: &str,
    announce: bool,
) -> Result<Running, String> {
    let listener = gate::Listener::bind(
        &format!("0.0.0.0:{port}"),
        gate::Access {
            page: true,
            ..access
        },
        up,
    )?;
    let mdns = announce
        .then(mdns_sd::ServiceDaemon::new)
        .and_then(Result::ok)
        .and_then(|d| {
            let host = mdns_host(&host_name());
            let props = [
                ("v", "1"),
                ("path", "/v1"),
                ("model", model),
                ("auth", "bearer"),
            ];
            let info =
                mdns_sd::ServiceInfo::new(SERVICE, &instance_name(), &host, "", port, &props[..])
                    .ok()?
                    .enable_addr_auto();
            let name = info.get_fullname().to_string();
            d.register(info).ok()?;
            Some((d, name))
        });
    Ok(Running {
        key,
        port,
        listener,
        mdns,
    })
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
            let Some(ip) = addrs
                .iter()
                .find(|a| !a.is_loopback() && !a.is_link_local())
                .or(addrs.iter().next())
                .copied()
            else {
                continue;
            };
            let path = s.get_property_val_str("path").unwrap_or("/v1");
            let url = format!("http://{ip}:{}{path}", s.port);
            let name = mdns_sd::instance_name_unescaped(&s.fullname);
            let own = looped || own == Some(s.fullname.as_str());
            if let Some(f) = out.iter_mut().find(|f| f.name == name) {
                f.own |= own;
                continue;
            }
            out.push(Found {
                own,
                model: s.get_property_val_str("model").unwrap_or("").to_string(),
                name,
                url,
            });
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
        assert_eq!(
            mdns_host("Studio-MacBook-Pro"),
            "tachyon-studio-macbook-pro.local."
        );
        assert_eq!(mdns_host("My Mac (2)"), "tachyon-my-mac--2.local.");
        assert_ne!(mdns_host("box"), "box.local.");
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
