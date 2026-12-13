//! This computer as a mesh worker: the state its worker process reports on
//! stderr, the mDNS announcement heads find it by, and the search a head
//! runs for workers. The announcement is `_tachyon-mesh._tcp`, apart from the
//! shared server's `_tachyon._tcp`, and its TXT carries no secret: the mesh
//! token stays with the head and its workers.

use crate::share;
use serde::Serialize;
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const SERVICE: &str = "_tachyon-mesh._tcp.local.";

/// The worker line that says it takes connections.
pub const READY_LINE: &str = "mesh worker: listening on";

pub const WORKER_NAME: &str = if cfg!(windows) {
    "tachyon-worker.exe"
} else {
    "tachyon-worker"
};

/// Layers a head is sending this worker.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct Receiving {
    pub span: (u32, u32),
    pub done_gb: f64,
    pub total_gb: f64,
}

/// What the worker process said about itself so far.
#[derive(Clone, Debug, Default, Serialize, PartialEq)]
pub struct WorkerStatus {
    /// Checkpoint folder name: the profile's when it starts, then the one
    /// the worker reports (it falls back to its default checkpoint when the
    /// profile's is not here); empty without one.
    pub model: String,
    /// `mlx` or `cpu`, set when it starts.
    pub backend: String,
    /// The address it listens on, once it does.
    pub listening: Option<String>,
    pub n_layers: Option<u32>,
    pub offer_gb: Option<f64>,
    /// Most the cache of received layers holds.
    pub cache_gb: Option<f64>,
    /// The head it serves right now.
    pub head: Option<String>,
    /// Layers held here; they stay loaded between heads.
    pub layers: Option<(u32, u32)>,
    /// Layers being loaded for a head.
    pub loading: Option<(u32, u32)>,
    pub receiving: Option<Receiving>,
    /// The last connection it turned away, with the reason.
    pub refused: Option<String>,
    pub error: Option<String>,
}

fn span(s: &str) -> Option<(u32, u32)> {
    let (a, b) = s.split_once("..")?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

impl WorkerStatus {
    pub fn new(model: String, backend: &str) -> Self {
        Self {
            model,
            backend: backend.into(),
            ..Self::default()
        }
    }

    /// Takes in one line of the worker's output.
    pub fn observe(&mut self, line: &str) {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("mesh worker: ") {
            self.mesh_line(rest);
        } else if let Some(rest) = line
            .strip_prefix("tachyon worker: ")
            .or_else(|| line.strip_prefix("tachyon-worker: "))
            .filter(|r| r.starts_with("checkpoint ") || r.starts_with("no checkpoint"))
        {
            let gb = |g: &str| g.split(' ').next().and_then(|g| g.parse().ok());
            self.model = rest
                .strip_prefix("checkpoint ")
                .and_then(|r| r.split(", ").next()?.rsplit_once(" ("))
                .and_then(|(dir, _)| Path::new(dir).file_name()?.to_str().map(str::to_string))
                .unwrap_or_default();
            for part in rest.split(", ") {
                if let Some(n) = part
                    .strip_suffix(" layers")
                    .and_then(|n| n.trim().parse().ok())
                {
                    self.n_layers = Some(n);
                } else if let Some(g) = part.strip_prefix("offering ").and_then(gb) {
                    self.offer_gb = Some(g);
                } else if let Some((_, g)) = part
                    .strip_prefix("cache ")
                    .and_then(|c| c.rsplit_once(" up to "))
                {
                    self.cache_gb = gb(g);
                }
            }
        } else if let Some(rest) = line
            .strip_prefix("tachyon serve: ")
            .or_else(|| line.strip_prefix("tachyon-worker: "))
        {
            self.error = Some(rest.to_string());
        }
    }

    fn mesh_line(&mut self, rest: &str) {
        if let Some(addr) = rest.strip_prefix("listening on ") {
            self.listening = Some(addr.to_string());
        } else if let Some(r) = rest.strip_prefix("receiving layers ") {
            let total_gb = r
                .rsplit_once(": ")
                .and_then(|(_, g)| g.strip_suffix(" GB")?.parse().ok());
            self.receiving = r.split(' ').next().and_then(span).map(|span| Receiving {
                span,
                done_gb: 0.0,
                total_gb: total_gb.unwrap_or(0.0),
            });
            self.layers = None;
            self.error = None;
        } else if rest.starts_with("received layers ") {
            self.receiving = None;
        } else if let Some((done, total)) = rest
            .strip_prefix("received ")
            .and_then(|r| r.strip_suffix(" GB")?.split_once(" of "))
        {
            if let (Some(rx), Ok(done), Ok(total)) =
                (self.receiving.as_mut(), done.parse(), total.parse())
            {
                rx.done_gb = done;
                rx.total_gb = total;
            }
        } else if let Some(r) = rest.strip_prefix("loading layers ") {
            let mut words = r.split(' ');
            self.loading = words.next().and_then(span);
            if let (Some("of"), Some(n)) = (words.next(), words.next().and_then(|n| n.parse().ok()))
            {
                self.n_layers = Some(n);
            }
            self.receiving = None;
            self.layers = None;
            self.error = None;
        } else if let Some(r) = rest
            .strip_prefix("layers ")
            .filter(|r| r.contains(" loaded in "))
        {
            self.layers = r.split(' ').next().and_then(span);
        } else if let Some(r) = rest.strip_prefix("serving layers ") {
            if let Some((s, peer)) = r.split_once(" to ") {
                self.layers = span(s);
                self.head = Some(peer.to_string());
            }
            self.loading = None;
        } else if let Some(r) = rest.strip_prefix("refused ") {
            self.refused = Some(r.to_string());
        } else if rest.starts_with("load failed") || rest.starts_with("load panicked") {
            self.loading = None;
            self.receiving = None;
            self.error = Some(rest.to_string());
        } else if let Some((peer, _)) = rest.split_once(" left after ")
            && self.head.as_deref() == Some(peer)
        {
            self.head = None;
        }
    }
}

/// `tachyon-worker` next to `tachyon-cli`, else on `PATH`: the worker of a
/// computer without MLX.
pub fn portable_worker(cli: Option<&Path>, path: &str) -> Option<PathBuf> {
    cli.and_then(Path::parent)
        .map(|d| d.join(WORKER_NAME))
        .filter(|p| crate::server::executable(p))
        .or_else(|| crate::sys::which("tachyon-worker", path))
}

/// The address a head lists for a worker listening on `listen`: this
/// computer's network address when it listens on every interface.
pub fn reach_addr(listen: &str, lan: Option<IpAddr>) -> Option<String> {
    let (host, port) = listen.rsplit_once(':')?;
    if matches!(host, "0.0.0.0" | "[::]" | "::") {
        return lan.map(|ip| match ip {
            IpAddr::V4(v4) => format!("{v4}:{port}"),
            IpAddr::V6(v6) => format!("[{v6}]:{port}"),
        });
    }
    Some(format!("{host}:{port}"))
}

pub struct Advert {
    daemon: mdns_sd::ServiceDaemon,
    name: String,
}

impl Advert {
    pub fn fullname(&self) -> &str {
        &self.name
    }

    pub fn stop(self) {
        let _ = self.daemon.unregister(&self.name);
        let _ = self.daemon.shutdown();
    }
}

pub fn instance_name() -> String {
    format!("Tachyon worker on {}", share::host_name())
}

/// Announces the worker listening on `port`. The host name differs from the
/// shared server's, so the two announcements never compete for one name.
/// `offer` is the memory it gives a head's layers, so a head can tell what
/// the mesh holds before it connects.
pub fn advertise(
    port: u16,
    model: &str,
    backend: &str,
    offer: Option<u64>,
) -> Result<Advert, String> {
    let daemon =
        mdns_sd::ServiceDaemon::new().map_err(|e| format!("mDNS is not available: {e}"))?;
    let host = share::mdns_host(&format!("worker-{}", share::host_name()));
    let mem = offer.map(|b| b.to_string());
    let mut props = vec![("v", "1"), ("model", model), ("backend", backend)];
    if let Some(m) = &mem {
        props.push(("mem", m));
    }
    let info = mdns_sd::ServiceInfo::new(SERVICE, &instance_name(), &host, "", port, &props[..])
        .map_err(|e| e.to_string())?
        .enable_addr_auto();
    let name = info.get_fullname().to_string();
    daemon.register(info).map_err(|e| e.to_string())?;
    Ok(Advert { daemon, name })
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Found {
    pub name: String,
    /// `HOST:PORT` for `--mesh`.
    pub addr: String,
    pub model: String,
    pub backend: String,
    /// Memory it offers for layers, in bytes, when its announcement says.
    pub mem_bytes: Option<u64>,
}

/// What the workers found so far offer, by address: the model board reads it
/// to tell whether the profile's mesh holds a model, without a search of its
/// own.
static OFFERS: std::sync::Mutex<BTreeMap<String, u64>> = std::sync::Mutex::new(BTreeMap::new());

/// The memory the worker at `addr` offered when last found.
pub fn offer(addr: &str) -> Option<u64> {
    OFFERS.lock().ok()?.get(addr).copied()
}

/// The address to reach an announcement at, and whether it is this computer:
/// it answered from loopback or from this computer's network address.
fn pick(addrs: &[Ipv4Addr], lan: Option<IpAddr>) -> Option<(Ipv4Addr, bool)> {
    let own = addrs
        .iter()
        .any(|a| a.is_loopback() || lan == Some(IpAddr::V4(*a)));
    let ip = addrs
        .iter()
        .find(|a| !a.is_loopback() && !a.is_link_local())
        .or(addrs.first())?;
    Some((*ip, own))
}

/// Mesh workers announced on the network, gathered for `wait`, without this
/// computer's own.
pub fn discover(wait: Duration, own: Option<&str>) -> Result<Vec<Found>, String> {
    let d = mdns_sd::ServiceDaemon::new().map_err(|e| format!("mDNS is not available: {e}"))?;
    let rx = d.browse(SERVICE).map_err(|e| e.to_string())?;
    let lan = share::lan_ip();
    let deadline = std::time::Instant::now() + wait;
    let mut out: Vec<Found> = Vec::new();
    let mut mine: Vec<String> = Vec::new();
    while let Ok(ev) = rx.recv_deadline(deadline) {
        let mdns_sd::ServiceEvent::ServiceResolved(s) = ev else {
            continue;
        };
        let mut addrs: Vec<Ipv4Addr> = s.get_addresses_v4().into_iter().collect();
        addrs.sort();
        let Some((ip, looped)) = pick(&addrs, lan) else {
            continue;
        };
        let name = mdns_sd::instance_name_unescaped(&s.fullname);
        if looped || own == Some(s.fullname.as_str()) {
            mine.push(name);
            continue;
        }
        if out.iter().any(|f| f.name == name) {
            continue;
        }
        out.push(Found {
            addr: format!("{ip}:{}", s.port),
            model: s.get_property_val_str("model").unwrap_or("").to_string(),
            backend: s.get_property_val_str("backend").unwrap_or("").to_string(),
            mem_bytes: s.get_property_val_str("mem").and_then(|m| m.parse().ok()),
            name,
        });
    }
    let _ = d.shutdown();
    out.retain(|f| !mine.contains(&f.name));
    if let Ok(mut offers) = OFFERS.lock() {
        for f in &out {
            match f.mem_bytes {
                Some(b) => offers.insert(f.addr.clone(), b),
                None => offers.remove(&f.addr),
            };
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(lines: &[&str]) -> WorkerStatus {
        let mut s = WorkerStatus::new("qwen4-35b".into(), "mlx");
        for l in lines {
            s.observe(l);
        }
        s
    }

    #[test]
    fn status_follows_a_head_through_load_serve_and_leave() {
        let mut s = WorkerStatus::new(String::new(), "mlx");
        s.observe(
            "tachyon worker: checkpoint /cache/qwen4-35b-4bit (a1b2), 40 layers, offering 36.0 GB",
        );
        assert_eq!(
            s.model, "qwen4-35b-4bit",
            "the checkpoint the worker found, not the profile's"
        );
        let s = feed(&[
            "tachyon worker: checkpoint /m/qwen4-35b (a1b2), 40 layers, offering 36.0 GB",
            "mesh worker: listening on 0.0.0.0:9101",
        ]);
        assert_eq!(s.listening.as_deref(), Some("0.0.0.0:9101"));
        assert_eq!((s.n_layers, s.offer_gb), (Some(40), Some(36.0)));
        assert_eq!((s.head.as_deref(), s.layers), (None, None));

        let mut s = s;
        s.observe("mesh worker: loading layers 20..40 of 40 for 192.168.1.4:50122");
        assert_eq!(
            (s.loading, s.layers, s.n_layers),
            (Some((20, 40)), None, Some(40))
        );
        s.observe("mesh worker: serving layers 20..40 to 192.168.1.4:50122");
        assert_eq!((s.loading, s.layers), (None, Some((20, 40))));
        assert_eq!(s.head.as_deref(), Some("192.168.1.4:50122"));
        s.observe("mesh worker: refused 192.168.1.9:4000: serving another head");
        assert_eq!(
            s.refused.as_deref(),
            Some("192.168.1.9:4000: serving another head")
        );
        assert_eq!(
            s.head.as_deref(),
            Some("192.168.1.4:50122"),
            "a refusal leaves the head"
        );
        s.observe(
            "mesh worker: 192.168.1.9:4000 left after 0 frames in, 0 out (0.0 MB in, 0.0 MB out)",
        );
        assert!(s.head.is_some(), "another peer leaving leaves the head");
        s.observe("mesh worker: 192.168.1.4:50122 left after 812 frames in, 812 out (19.6 MB in, 19.6 MB out)");
        assert_eq!(
            (s.head.as_deref(), s.layers),
            (None, Some((20, 40))),
            "the layers stay loaded"
        );
    }

    #[test]
    fn status_notes_fixed_spans_failures_and_the_portable_worker() {
        let s = feed(&[
            "mesh worker: layers 36..40 loaded in 2.5 s",
            "mesh worker: link probe from 10.0.0.2:1",
        ]);
        assert_eq!((s.layers, s.head.as_deref()), (Some((36, 40)), None));

        let s = feed(&[
            "mesh worker: loading layers 0..20 for h:1",
            "mesh worker: load failed: out of memory",
        ]);
        assert_eq!((s.loading, s.layers), (None, None));
        assert_eq!(s.error.as_deref(), Some("load failed: out of memory"));

        let s = feed(&["tachyon serve: TACHYON_MESH_TOKEN must be set"]);
        assert_eq!(s.error.as_deref(), Some("TACHYON_MESH_TOKEN must be set"));

        let s = feed(&[
            "tachyon-worker: checkpoint /m (ff), 40 layers, kernels cpu, offering 6.0 GB, on 0.0.0.0:9101",
        ]);
        assert_eq!(
            (s.n_layers, s.offer_gb, s.error.as_deref()),
            (Some(40), Some(6.0), None)
        );
    }

    #[test]
    fn status_follows_layers_a_head_sends() {
        let mut s = feed(&[
            "tachyon worker: no checkpoint, cache /d/mesh-cache up to 24.0 GB, offering 24.0 GB",
            "mesh worker: listening on 0.0.0.0:9101",
            "mesh worker: receiving layers 20..40 from 192.168.1.4:50122: 16.1 GB",
        ]);
        assert_eq!(
            (s.n_layers, s.offer_gb, s.cache_gb, s.error.as_deref()),
            (None, Some(24.0), Some(24.0), None)
        );
        assert_eq!(
            s.model, "",
            "the worker has no checkpoint, whatever the profile names"
        );
        assert_eq!(
            s.receiving,
            Some(Receiving {
                span: (20, 40),
                done_gb: 0.0,
                total_gb: 16.1
            })
        );
        s.observe("mesh worker: received 4.9 of 16.1 GB");
        assert_eq!(s.receiving.as_ref().map(|r| r.done_gb), Some(4.9));
        s.observe("mesh worker: received layers 20..40 from 192.168.1.4:50122 in 160.2 s");
        s.observe("mesh worker: loading layers 20..40 of 48 for 192.168.1.4:50122");
        assert_eq!((s.receiving.as_ref(), s.loading), (None, Some((20, 40))));
        assert_eq!(
            s.n_layers,
            Some(48),
            "the count of the head's model, which this worker had none of"
        );

        let mut s = feed(&[
            "tachyon worker: checkpoint /m/qwen4-35b (a1b2), 40 layers, cache /c up to 8.0 GB, offering 36.0 GB",
        ]);
        s.observe("mesh worker: loading layers 2..4 of 4 for h:1");
        assert_eq!(
            s.n_layers,
            Some(4),
            "a head's other model, not the one this worker has"
        );
        s.observe("mesh worker: loading layers 0..20 for h:2");
        assert_eq!(
            s.n_layers,
            Some(4),
            "an older worker's line leaves the count"
        );

        let s = feed(&[
            "tachyon-worker: checkpoint /m (ff), 40 layers, cache /c up to 8.0 GB, kernels cpu, offering 6.0 GB, on 0.0.0.0:9101",
            "mesh worker: receiving layers 0..4 from h:1: 2.0 GB",
            "mesh worker: load failed: head: part layer.3: gone",
        ]);
        assert_eq!((s.n_layers, s.cache_gb), (Some(40), Some(8.0)));
        assert_eq!(s.model, "m");
        assert_eq!(
            (s.receiving.as_ref(), s.error.as_deref()),
            (None, Some("load failed: head: part layer.3: gone"))
        );
    }

    #[test]
    fn reach_addr_names_this_computer_for_wildcards() {
        let lan = Some("192.168.1.7".parse().unwrap());
        assert_eq!(
            reach_addr("0.0.0.0:9101", lan).as_deref(),
            Some("192.168.1.7:9101")
        );
        assert_eq!(
            reach_addr("[::]:9101", lan).as_deref(),
            Some("192.168.1.7:9101")
        );
        assert_eq!(
            reach_addr("10.0.0.2:9200", lan).as_deref(),
            Some("10.0.0.2:9200")
        );
        assert_eq!(reach_addr("0.0.0.0:9101", None), None);
    }

    #[test]
    fn pick_prefers_a_routable_address_and_spots_this_computer() {
        let a = |s: &str| s.parse::<Ipv4Addr>().unwrap();
        let lan = Some(IpAddr::V4(a("192.168.1.7")));
        assert_eq!(
            pick(&[a("169.254.3.3"), a("192.168.1.9")], lan),
            Some((a("192.168.1.9"), false))
        );
        assert_eq!(
            pick(&[a("169.254.3.3")], lan),
            Some((a("169.254.3.3"), false))
        );
        assert_eq!(
            pick(&[a("192.168.1.7")], lan),
            Some((a("192.168.1.7"), true))
        );
        assert!(pick(&[a("127.0.0.1"), a("10.0.0.5")], None).unwrap().1);
        assert_eq!(pick(&[], lan), None);
    }

    /// Needs multicast on a real network: `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn the_announcement_is_seen_on_the_network_but_not_found_as_another_worker() {
        let ad = advertise(45_678, "qwen4-35b", "mlx", None).expect("announce");
        let d = mdns_sd::ServiceDaemon::new().unwrap();
        let rx = d.browse(SERVICE).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut seen = None;
        while let Ok(ev) = rx.recv_deadline(deadline) {
            if let mdns_sd::ServiceEvent::ServiceResolved(s) = ev
                && s.fullname == ad.fullname()
            {
                seen = Some((
                    s.port,
                    s.get_property_val_str("model").map(String::from),
                    s.get_properties().len(),
                ));
                break;
            }
        }
        let _ = d.shutdown();
        assert_eq!(seen, Some((45_678, Some("qwen4-35b".into()), 3)));
        let found = discover(Duration::from_secs(3), None).unwrap();
        assert!(found.iter().all(|f| f.name != instance_name()), "{found:?}");
        ad.stop();
    }

    #[test]
    fn worker_host_differs_from_the_shared_server() {
        let h = share::host_name();
        assert_ne!(
            share::mdns_host(&format!("worker-{h}")),
            share::mdns_host(&h)
        );
        let label = SERVICE.split('.').next().unwrap().trim_start_matches('_');
        assert!(
            label.len() <= 15,
            "{label} is over the 15 characters of a service name"
        );
    }
}
