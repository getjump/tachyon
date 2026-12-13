//! The worker loop: accept a head, load the layers it assigns (or keep the
//! ones already loaded), run its steps until it leaves, repeat. One head at a
//! time; the stage lives on the calling thread (MLX handles are not `Send`).
//! Handshakes and link probes run on their own threads, so a peer that never
//! finishes its handshake cannot hold the worker. A worker with a cache takes
//! a head with another checkpoint and gets its layers from it
//! ([`crate::deliver`]).

use std::collections::HashMap;
use std::io;
use std::net::{IpAddr, Shutdown, TcpListener, TcpStream};
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use tachyon_core::Error;

use crate::deliver::Cache;
use crate::link::Link;
use crate::stage::{Stage, run_step};
use crate::wire::{Msg, PROBE_SPAN, WorkerInfo};

/// From accept to a verified head, whatever the peer sends meanwhile. It
/// covers the head connecting to its other workers (10 s at most) before it
/// sends the assignment that completes the handshake.
const HANDSHAKE_DEADLINE: Duration = Duration::from_secs(15);
/// Handshakes in flight; connections past this are closed at once.
const MAX_HANDSHAKES: usize = 16;
/// Handshakes in flight from one address, so that one host cannot take
/// every slot from the head.
const MAX_HANDSHAKES_PER_ADDR: usize = 4;
/// How long a new head waits for the previous one's session to wind down
/// before it is told the worker is busy.
const BUSY_GRACE: Duration = Duration::from_secs(3);

pub struct WorkerConfig {
    pub token: Vec<u8>,
    /// Backend, host, checkpoint fingerprint, layer count and memory offer;
    /// `span` and `cache` are filled in by [`serve`]. Without a checkpoint
    /// of its own the fingerprint is empty and the layer count 0.
    pub info: WorkerInfo,
    /// Refuse heads that assign anything else.
    pub fixed_span: Option<Range<usize>>,
    /// Where to keep the layers of a head whose checkpoint this worker does
    /// not hold; `None` refuses such a head.
    pub cache: Option<Cache>,
}

/// A head that proved the token and holds the worker.
struct Accepted {
    link: Link,
    fingerprint: String,
    span: (u32, u32),
    peer: String,
}

struct Shared {
    token: Vec<u8>,
    info: Mutex<WorkerInfo>,
    busy: AtomicBool,
    in_flight: AtomicUsize,
    per_addr: Mutex<HashMap<IpAddr, usize>>,
}

/// A handshake slot, given back on drop.
struct Slot {
    shared: Arc<Shared>,
    addr: Option<IpAddr>,
}

impl Slot {
    fn take(shared: &Arc<Shared>, addr: Option<IpAddr>) -> Option<Self> {
        let mut per = shared.per_addr.lock().ok()?;
        if let Some(a) = addr
            && per.get(&a).copied().unwrap_or(0) >= MAX_HANDSHAKES_PER_ADDR
        {
            return None;
        }
        if shared.in_flight.fetch_add(1, Ordering::SeqCst) >= MAX_HANDSHAKES {
            shared.in_flight.fetch_sub(1, Ordering::SeqCst);
            return None;
        }
        if let Some(a) = addr {
            *per.entry(a).or_insert(0) += 1;
        }
        Some(Self {
            shared: Arc::clone(shared),
            addr,
        })
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.shared.in_flight.fetch_sub(1, Ordering::SeqCst);
        if let (Some(a), Ok(mut per)) = (self.addr, self.shared.per_addr.lock())
            && let Some(n) = per.get_mut(&a)
        {
            *n -= 1;
            if *n == 0 {
                per.remove(&a);
            }
        }
    }
}

/// The stage loaded now and the checkpoint it came from.
struct Held<S> {
    stage: S,
    fingerprint: String,
}

/// Serve heads on `listener` until it fails. `load` builds the stage for a
/// span from the worker's own checkpoint (`None`) or from a folder of parts
/// a head sent (`Some`); it runs again only when a head assigns another
/// span or another checkpoint.
pub fn serve<S, F>(listener: TcpListener, cfg: WorkerConfig, mut load: F) -> io::Result<()>
where
    S: Stage,
    F: FnMut(Option<&Path>, Range<usize>) -> Result<S, Error>,
{
    let mut stage: Option<Held<S>> = None;
    if let Some(span) = cfg
        .fixed_span
        .as_ref()
        .filter(|_| !cfg.info.fingerprint.is_empty())
    {
        let t = Instant::now();
        stage = Some(Held {
            stage: load(None, span.clone()).map_err(|e| io::Error::other(e.to_string()))?,
            fingerprint: cfg.info.fingerprint.clone(),
        });
        eprintln!(
            "mesh worker: layers {}..{} loaded in {:.1} s",
            span.start,
            span.end,
            t.elapsed().as_secs_f64()
        );
    }
    let mut info = cfg.info.clone();
    info.cache = cfg.cache.is_some();
    info.span = stage
        .as_ref()
        .map(|h| (h.stage.span().start as u32, h.stage.span().end as u32));
    let shared = Arc::new(Shared {
        token: cfg.token.clone(),
        info: Mutex::new(info),
        busy: AtomicBool::new(false),
        in_flight: AtomicUsize::new(0),
        per_addr: Mutex::new(HashMap::new()),
    });
    eprintln!("mesh worker: listening on {}", listener.local_addr()?);
    let (tx, rx) = mpsc::channel::<Accepted>();
    {
        let shared = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("mesh-accept".into())
            .spawn(move || accept_loop(listener, shared, tx))?;
    }
    while let Ok(head) = rx.recv() {
        serve_head(head, &cfg, &shared, &mut stage, &mut load);
        shared.busy.store(false, Ordering::SeqCst);
    }
    Err(io::Error::other("the listener stopped"))
}

fn accept_loop(listener: TcpListener, shared: Arc<Shared>, tx: mpsc::Sender<Accepted>) {
    for conn in listener.incoming() {
        let stream = match conn {
            Ok(s) => s,
            Err(e) => {
                eprintln!("mesh worker: accept: {e}");
                continue;
            }
        };
        let addr = stream.peer_addr().ok().map(|a| a.ip());
        let Some(slot) = Slot::take(&shared, addr) else {
            let _ = stream.shutdown(Shutdown::Both);
            continue;
        };
        let worker = Arc::clone(&shared);
        let tx = tx.clone();
        let spawned = std::thread::Builder::new()
            .name("mesh-handshake".into())
            .spawn(move || handshake(stream, &worker, slot, &tx));
        if spawned.is_err() {
            eprintln!("mesh worker: no thread for a handshake");
        }
    }
}

/// Close `stream` at `deadline` unless the returned sender is dropped first.
fn watchdog(stream: &TcpStream, deadline: Duration) -> Option<mpsc::Sender<()>> {
    let guard = stream.try_clone().ok()?;
    let (done, wait) = mpsc::channel::<()>();
    std::thread::Builder::new()
        .name("mesh-deadline".into())
        .spawn(move || {
            if let Err(mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(deadline) {
                let _ = guard.shutdown(Shutdown::Both);
            }
        })
        .ok()?;
    Some(done)
}

fn handshake(stream: TcpStream, shared: &Shared, slot: Slot, tx: &mpsc::Sender<Accepted>) {
    let peer = stream
        .peer_addr()
        .map(|a| a.to_string())
        .unwrap_or_default();
    let done = watchdog(&stream, HANDSHAKE_DEADLINE);
    let info = shared.info.lock().map(|i| i.clone());
    let accepted = match info {
        Ok(info) => Link::accept(stream, &shared.token, &info, HANDSHAKE_DEADLINE),
        Err(_) => Err(io::Error::other("worker state poisoned")),
    };
    drop(done);
    let (mut link, fingerprint, span) = match accepted {
        Ok(x) => x,
        Err(e) => {
            eprintln!("mesh worker: refused {peer}: {e}");
            return;
        }
    };
    if span == PROBE_SPAN {
        // The slot stays taken for the probe's whole life: a probe link has
        // no deadline and a peer can open any number of them, so without it
        // each is a thread and its buffers for as long as the peer keeps it
        // open.
        if link.send(&Msg::Ready { span, load_ms: 0 }).is_ok() && link.set_timeout(None).is_ok() {
            eprintln!("mesh worker: link probe from {peer}");
            probe(&mut link);
        }
        return;
    }
    drop(slot);
    let start = Instant::now();
    while shared
        .busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        if start.elapsed() >= BUSY_GRACE {
            eprintln!("mesh worker: refused {peer}: serving another head");
            let _ = link.send(&Msg::Error("this worker is serving another head".into()));
            return;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let head = Accepted {
        link,
        fingerprint,
        span,
        peer,
    };
    if tx.send(head).is_err() {
        shared.busy.store(false, Ordering::SeqCst);
    }
}

fn serve_head<S, F>(
    head: Accepted,
    cfg: &WorkerConfig,
    shared: &Shared,
    stage: &mut Option<Held<S>>,
    load: &mut F,
) where
    S: Stage,
    F: FnMut(Option<&Path>, Range<usize>) -> Result<S, Error>,
{
    let Accepted {
        mut link,
        fingerprint,
        span,
        peer,
    } = head;
    let want = span.0 as usize..span.1 as usize;
    let own = !cfg.info.fingerprint.is_empty() && fingerprint == cfg.info.fingerprint;
    let refuse = if !own && cfg.cache.is_none() {
        Some(if cfg.info.fingerprint.is_empty() {
            "no checkpoint here and no cache to receive one".to_string()
        } else {
            format!(
                "checkpoint {} here, {fingerprint} on the head",
                cfg.info.fingerprint
            )
        })
    } else if cfg.fixed_span.as_ref().is_some_and(|f| *f != want) {
        let f = cfg.fixed_span.as_ref().unwrap();
        Some(format!(
            "this worker serves layers {}..{} only",
            f.start, f.end
        ))
    } else if want.start >= want.end || (own && want.end > cfg.info.n_layers as usize) {
        Some(format!("layers {}..{} do not exist", want.start, want.end))
    } else {
        None
    };
    if let Some(why) = refuse {
        eprintln!("mesh worker: refused {peer}: {why}");
        let _ = link.send(&Msg::Error(why));
        return;
    }
    let t = Instant::now();
    let held = stage
        .as_ref()
        .is_some_and(|h| h.stage.span() == want && h.fingerprint == fingerprint);
    if !held {
        *stage = None;
        if let Ok(mut info) = shared.info.lock() {
            info.span = None;
        }
        let mut from: Option<PathBuf> = None;
        let mut total = cfg.info.n_layers as usize;
        if let (false, Some(cache)) = (own, &cfg.cache) {
            if link.set_timeout(None).is_err() {
                return;
            }
            match cache.fill(&mut link, &fingerprint, &want, &peer) {
                Ok((dir, n)) => {
                    from = Some(dir);
                    total = n;
                }
                Err(e) => {
                    eprintln!("mesh worker: load failed: {e}");
                    let _ = link.send(&Msg::Error(format!("load failed: {e}")));
                    return;
                }
            }
        }
        eprintln!(
            "mesh worker: loading layers {}..{} of {total} for {peer}",
            want.start, want.end
        );
        match catch_unwind(AssertUnwindSafe(|| load(from.as_deref(), want.clone()))) {
            Ok(Ok(s)) => {
                *stage = Some(Held {
                    stage: s,
                    fingerprint: fingerprint.clone(),
                })
            }
            Ok(Err(e)) => {
                eprintln!("mesh worker: load failed: {e}");
                let _ = link.send(&Msg::Error(format!("load failed: {e}")));
                return;
            }
            Err(_) => {
                eprintln!("mesh worker: load panicked");
                let _ = link.send(&Msg::Error("load panicked".into()));
                return;
            }
        }
        if let Ok(mut info) = shared.info.lock() {
            info.span = Some(span);
        }
    }
    let st = &mut stage.as_mut().expect("stage loaded above").stage;
    if let Err(e) = st.reset() {
        let _ = link.send(&Msg::Error(format!("reset failed: {e}")));
        return;
    }
    let load_ms = t.elapsed().as_millis() as u64;
    if link.send(&Msg::Ready { span, load_ms }).is_err() || link.set_timeout(None).is_err() {
        return;
    }
    eprintln!(
        "mesh worker: serving layers {}..{} to {peer}",
        want.start, want.end
    );
    session(&mut link, st);
    let _ = st.reset();
    eprintln!(
        "mesh worker: {peer} left after {} frames in, {} out ({:.1} MB in, {:.1} MB out)",
        link.stats.frames_in,
        link.stats.frames_out,
        link.stats.bytes_in as f64 / 1e6,
        link.stats.bytes_out as f64 / 1e6
    );
}

fn probe(link: &mut Link) {
    while let Ok(msg) = link.recv() {
        let reply = match msg {
            Msg::Ping(v, pad) => Msg::Pong(v, pad),
            other => Msg::Error(format!(
                "a link probe answers pings only, got {}",
                other.name()
            )),
        };
        if link.send(&reply).is_err() {
            return;
        }
    }
}

fn session<S: Stage>(link: &mut Link, st: &mut S) {
    loop {
        let msg = match link.recv() {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return,
            Err(e) => {
                eprintln!("mesh worker: {}: {e}", link.peer);
                return;
            }
        };
        let reply = match msg {
            Msg::Step(input) => {
                let t = Instant::now();
                let ran = catch_unwind(AssertUnwindSafe(|| run_step(st, input)));
                match ran {
                    Ok(Ok(out)) => Msg::Result {
                        out,
                        compute_us: t.elapsed().as_micros() as u64,
                    },
                    Ok(Err(e)) => {
                        let _ = st.reset();
                        Msg::Error(e.to_string())
                    }
                    Err(_) => {
                        let _ = st.reset();
                        Msg::Error("the stage panicked; its sequence was reset".into())
                    }
                }
            }
            Msg::Reset => match st.reset() {
                Ok(()) => Msg::Ok,
                Err(e) => Msg::Error(e.to_string()),
            },
            Msg::Restore(id) => match st.restore(id) {
                Ok(()) => Msg::Ok,
                Err(e) => {
                    let _ = st.reset();
                    Msg::Error(e.to_string())
                }
            },
            Msg::Ping(v, pad) => Msg::Pong(v, pad),
            other => Msg::Error(format!("unexpected {}", other.name())),
        };
        if let Err(e) = link.send(&reply) {
            eprintln!("mesh worker: {}: {e}", link.peer);
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shared() -> Arc<Shared> {
        Arc::new(Shared {
            token: Vec::new(),
            info: Mutex::new(WorkerInfo {
                backend: String::new(),
                host: String::new(),
                fingerprint: String::new(),
                n_layers: 0,
                span: None,
                mem_bytes: 0,
                cache: false,
            }),
            busy: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
            per_addr: Mutex::new(HashMap::new()),
        })
    }

    #[test]
    fn one_address_cannot_take_every_handshake_slot() {
        let s = shared();
        let a: IpAddr = "10.0.0.2".parse().unwrap();
        let b: IpAddr = "10.0.0.3".parse().unwrap();
        let held: Vec<Slot> = (0..MAX_HANDSHAKES_PER_ADDR)
            .map(|_| Slot::take(&s, Some(a)).unwrap())
            .collect();
        assert!(Slot::take(&s, Some(a)).is_none());
        let other = Slot::take(&s, Some(b)).expect("another address still gets a slot");
        drop(held);
        drop(other);
        assert_eq!(s.in_flight.load(Ordering::SeqCst), 0);
        assert!(s.per_addr.lock().unwrap().is_empty());
        let all: Vec<Slot> = (0..MAX_HANDSHAKES)
            .map(|i| Slot::take(&s, Some(IpAddr::from([10, 1, 0, i as u8]))).unwrap())
            .collect();
        assert!(
            Slot::take(&s, Some(b)).is_none(),
            "the global cap still holds"
        );
        drop(all);
    }
}
