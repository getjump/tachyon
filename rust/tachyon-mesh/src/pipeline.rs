//! The head: the first stage in process, the others behind links, driven
//! step by step as one [`DecodeGraph`]. A step runs the local stage, then
//! sends its activations to each worker in span order; the last worker
//! answers what the step wants (nothing, a greedy token, or logits).

use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tachyon_core::Error;
use tachyon_engine::prefill::ChunkPlan;
use tachyon_engine::worker::DecodeGraph;

use crate::deliver::Source;
use crate::link::{Link, wait_ready};
use crate::plan::{self, Checkpoint, LayerSizes, gb};
use crate::stage::{MAX_SNAPSHOTS, Stage, run_step};
use crate::wire::{Msg, StepIn, StepOut, Want, WorkerInfo};

/// Timing of one stage, split by step kind.
#[derive(Clone, Copy, Debug, Default)]
pub struct StageStats {
    pub steps: u64,
    /// Head-side wall time of the stage's steps (for a worker: send to
    /// answer, so it includes the network and both copies).
    pub wall_us: u64,
    /// Time the stage itself reported for the work.
    pub compute_us: u64,
    pub max_wall_us: u64,
}

impl StageStats {
    fn add(&mut self, wall: Duration, compute_us: u64) {
        let wall = wall.as_micros() as u64;
        self.steps += 1;
        self.wall_us += wall;
        self.compute_us += compute_us;
        self.max_wall_us = self.max_wall_us.max(wall);
    }

    fn json(&self) -> Value {
        let mean = |v: u64| {
            if self.steps == 0 {
                0.0
            } else {
                v as f64 / self.steps as f64 / 1e3
            }
        };
        json!({
            "steps": self.steps,
            "mean_wall_ms": mean(self.wall_us),
            "mean_compute_ms": mean(self.compute_us),
            "mean_overhead_ms": mean(self.wall_us.saturating_sub(self.compute_us)),
            "max_wall_ms": self.max_wall_us as f64 / 1e3,
        })
    }
}

struct Remote {
    addr: String,
    span: Range<usize>,
    info: WorkerInfo,
    link: Option<Link>,
    decode: StageStats,
    prefill: StageStats,
}

/// How the head finds and splits over its workers.
pub struct MeshConfig {
    /// `host:port` of each worker, in layer order.
    pub peers: Vec<String>,
    /// Explicit spans, the head's first; `None` splits by memory.
    pub split: Option<Vec<Range<usize>>>,
    pub token: Vec<u8>,
    /// Bytes the head offers for its own stage.
    pub head_mem: u64,
    /// Without an explicit split: `Some(b)` plans with
    /// [`plan::split_balanced`] (0 speed, 1 economy), `None` splits in
    /// proportion to every device's offer.
    pub balance: Option<f64>,
    pub connect_timeout: Duration,
    /// Prefill chunk in tokens.
    pub chunk: usize,
    /// The head's checkpoint folder. A worker with a cache and without this
    /// checkpoint gets the parts of its span from it ([`crate::deliver`]);
    /// with `None` such a worker is refused.
    pub dir: Option<PathBuf>,
}

pub struct PipelineGraph {
    local: Box<dyn Stage>,
    remotes: Vec<Remote>,
    tokens: Vec<u32>,
    chunk: usize,
    cancel: Option<Arc<AtomicBool>>,
    token: Vec<u8>,
    fingerprint: String,
    source: Option<Source>,
    broken: Option<String>,
    local_decode: StageStats,
    local_prefill: StageStats,
    trace: bool,
    plan: Vec<(Range<usize>, u64)>,
    splits: Option<(usize, Vec<usize>)>,
    snaps: Vec<Snap>,
    next_snap: u64,
    prefix_hit: usize,
}

/// A state every stage keeps a snapshot of, oldest first, evicted as the
/// stages evict theirs.
struct Snap {
    id: u64,
    tokens: Vec<u32>,
    splits: Vec<usize>,
}

fn net(e: std::io::Error) -> Error {
    Error::Io(e.to_string())
}

/// A worker without this checkpoint takes part only if it keeps the layers
/// this head sends and this head has its checkpoint folder to send from.
fn check_receives(
    addr: &str,
    info: &WorkerInfo,
    fingerprint: &str,
    can_send: bool,
) -> Result<(), Error> {
    let has = if info.fingerprint.is_empty() {
        "no checkpoint".to_string()
    } else {
        format!("checkpoint {} ({} layers)", info.fingerprint, info.n_layers)
    };
    let why = match (info.cache, can_send) {
        (true, true) => return Ok(()),
        (false, _) => "and no cache to receive this head's",
        (true, false) => "and this head sends no layers",
    };
    Err(Error::InvalidConfig(format!(
        "worker {addr} has {has} {why}; this head has {fingerprint}"
    )))
}

/// Connect to the workers, split the layers, load the local stage while the
/// workers load theirs, and return the head graph.
pub fn connect<S, F>(
    ckpt: &Checkpoint,
    cfg: MeshConfig,
    load_local: F,
) -> Result<PipelineGraph, Error>
where
    S: Stage + 'static,
    F: FnOnce(Range<usize>) -> Result<S, Error>,
{
    if cfg.peers.is_empty() {
        return Err(Error::InvalidConfig(
            "a mesh needs at least one worker".into(),
        ));
    }
    let n_layers = ckpt.n_layers;
    let fingerprint = ckpt.fingerprint.clone();
    let sizes = &ckpt.sizes;
    let source = match &cfg.dir {
        Some(dir) => Some(Source::open(dir, n_layers)?),
        None => None,
    };
    let mut pending = Vec::with_capacity(cfg.peers.len());
    for (addr, p) in cfg
        .peers
        .iter()
        .zip(connect_all(&cfg.peers, &cfg.token, cfg.connect_timeout))
    {
        let p = p.map_err(|e| Error::Io(format!("worker {addr}: {e}")))?;
        let same = p.info.fingerprint == fingerprint && p.info.n_layers as usize == n_layers;
        if !same {
            check_receives(addr, &p.info, &fingerprint, source.is_some())?;
        }
        eprintln!(
            "mesh: worker {addr} ({}, {}) offers {:.1} GB{}",
            p.info.backend,
            p.info.host,
            gb(p.info.mem_bytes),
            if same {
                ""
            } else {
                "; it gets its layers from this head"
            }
        );
        pending.push((addr.clone(), p));
    }
    let spans = match cfg.split {
        Some(spans) => {
            if spans.len() != cfg.peers.len() + 1 {
                return Err(Error::InvalidConfig(format!(
                    "the split has {} spans for the head and {} workers",
                    spans.len(),
                    cfg.peers.len()
                )));
            }
            spans
        }
        None => match cfg.balance {
            Some(b) => {
                let budgets: Vec<u64> = pending.iter().map(|(_, p)| p.info.mem_bytes).collect();
                plan::split_balanced(sizes, cfg.head_mem, &budgets, b)?
            }
            None => auto_split(sizes, cfg.head_mem, &pending)?,
        },
    };
    let plan: Vec<(Range<usize>, u64)> = spans
        .iter()
        .map(|s| (s.clone(), sizes.stage_bytes(s)))
        .collect();
    eprintln!("mesh: plan {}", describe(&plan, &cfg.peers));
    let mut remotes = Vec::with_capacity(pending.len());
    for ((addr, p), span) in pending.into_iter().zip(&spans[1..]) {
        if span.is_empty() {
            eprintln!("mesh: worker {addr} holds no layers and stays out of the pipeline");
            continue;
        }
        let info = p.info.clone();
        let link = p
            .assign(&fingerprint, (span.start as u32, span.end as u32))
            .map_err(net)?;
        remotes.push(Remote {
            addr,
            span: span.clone(),
            info,
            link: Some(link),
            decode: StageStats::default(),
            prefill: StageStats::default(),
        });
    }
    let t = Instant::now();
    let local = load_local(spans[0].clone())?;
    eprintln!(
        "mesh: local layers {}..{} loaded in {:.1} s",
        spans[0].start,
        spans[0].end,
        t.elapsed().as_secs_f64()
    );
    for r in &mut remotes {
        let link = r.link.as_mut().expect("just connected");
        let ms = wait_ready(
            link,
            (r.span.start as u32, r.span.end as u32),
            source.as_ref(),
        )
        .map_err(|e| Error::Io(format!("worker {}: {e}", r.addr)))?;
        eprintln!(
            "mesh: worker {} ready with layers {}..{} ({:.1} s)",
            r.addr,
            r.span.start,
            r.span.end,
            ms as f64 / 1e3
        );
    }
    Ok(PipelineGraph {
        local: Box::new(local),
        remotes,
        tokens: Vec::new(),
        chunk: cfg.chunk.max(1),
        cancel: None,
        token: cfg.token,
        fingerprint,
        source,
        broken: None,
        local_decode: StageStats::default(),
        local_prefill: StageStats::default(),
        trace: std::env::var("TACHYON_MESH_TRACE").is_ok_and(|v| v == "1"),
        plan,
        splits: None,
        snaps: Vec::new(),
        next_snap: 0,
        prefix_hit: 0,
    })
}

/// Handshake with every worker at once, so a slow one does not let the
/// others' handshake deadline pass.
fn connect_all(
    addrs: &[String],
    token: &[u8],
    timeout: Duration,
) -> Vec<std::io::Result<crate::link::Pending>> {
    std::thread::scope(|scope| {
        let joins: Vec<_> = addrs
            .iter()
            .map(|addr| scope.spawn(move || Link::connect(addr, token, timeout)))
            .collect();
        joins
            .into_iter()
            .map(|j| {
                j.join()
                    .unwrap_or_else(|_| Err(std::io::Error::other("connect panicked")))
            })
            .collect()
    })
}

/// How long a worker may take to answer the ping that opens each request.
const PING_TIMEOUT: Duration = Duration::from_secs(5);

fn auto_split(
    sizes: &LayerSizes,
    head_mem: u64,
    pending: &[(String, crate::link::Pending)],
) -> Result<Vec<Range<usize>>, Error> {
    if sizes.total() <= head_mem {
        return Err(Error::InvalidConfig(format!(
            "the model ({:.1} GB) fits in the {:.1} GB this head offers, and splitting it \
             only adds network time; pass --mesh-split to split anyway",
            gb(sizes.total()),
            gb(head_mem)
        )));
    }
    let mut budgets = vec![head_mem];
    budgets.extend(pending.iter().map(|(_, p)| p.info.mem_bytes));
    plan::split_by_memory(sizes, &budgets)
}

fn describe(plan: &[(Range<usize>, u64)], peers: &[String]) -> String {
    plan.iter()
        .enumerate()
        .map(|(i, (span, bytes))| {
            let who = if i == 0 {
                "head"
            } else {
                peers[i - 1].as_str()
            };
            if span.is_empty() {
                format!("{who} idle")
            } else {
                format!("{who} {}..{} ({:.1} GB)", span.start, span.end, gb(*bytes))
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

impl PipelineGraph {
    /// Positions resident in every stage.
    pub fn cached_tokens(&self) -> usize {
        self.tokens.len()
    }

    /// Drop the sequence in every stage.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.tokens.clear();
        self.snaps.clear();
        self.local.reset()?;
        let mut failed = None;
        for r in &mut self.remotes {
            let Some(link) = r.link.as_mut() else {
                continue;
            };
            let ok = link.send(&Msg::Reset).and_then(|_| link.recv());
            match ok {
                Ok(Msg::Ok) => {}
                Ok(other) => failed = Some(format!("worker {} answered {}", r.addr, other.name())),
                Err(e) => failed = Some(format!("worker {}: {e}", r.addr)),
            }
        }
        match failed {
            Some(why) => Err(self.fail(why)),
            None => Ok(()),
        }
    }

    pub fn stats_json(&self) -> Value {
        let mut stages = vec![json!({
            "where": "head",
            "backend": self.local.backend(),
            "layers": [self.local.span().start, self.local.span().end],
            "decode": self.local_decode.json(),
            "prefill": self.local_prefill.json(),
        })];
        for r in &self.remotes {
            let (out, inn) = r
                .link
                .as_ref()
                .map_or((0, 0), |l| (l.stats.bytes_out, l.stats.bytes_in));
            stages.push(json!({
                "where": r.addr,
                "host": r.info.host,
                "backend": r.info.backend,
                "layers": [r.span.start, r.span.end],
                "connected": r.link.is_some(),
                "bytes_out": out,
                "bytes_in": inn,
                "decode": r.decode.json(),
                "prefill": r.prefill.json(),
            }));
        }
        json!({
            "checkpoint": self.fingerprint,
            "tokens": self.tokens.len(),
            "prefix_hit": self.prefix_hit,
            "snapshots": self.snaps.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(),
            "broken": self.broken,
            "plan_gb": self.plan.iter().map(|(_, b)| gb(*b)).collect::<Vec<_>>(),
            "stages": stages,
        })
    }

    /// Mark the mesh broken: the sequence is gone everywhere; the next
    /// prefill reconnects.
    fn fail(&mut self, why: String) -> Error {
        eprintln!("mesh: {why}");
        self.tokens.clear();
        let _ = self.local.reset();
        for r in &mut self.remotes {
            r.link = None;
        }
        self.broken = Some(why.clone());
        Error::Io(format!("mesh: {why}"))
    }

    fn reconnect(&mut self) -> Result<(), Error> {
        if self.broken.is_none() {
            return Ok(());
        }
        for r in &mut self.remotes {
            r.link = None;
        }
        let attempt = self.try_reconnect();
        if attempt.is_err() {
            for r in &mut self.remotes {
                r.link = None;
            }
        }
        attempt
    }

    /// All workers or none: a worker holding a link while another is down
    /// would refuse the next attempt as busy.
    fn try_reconnect(&mut self) -> Result<(), Error> {
        let addrs: Vec<String> = self.remotes.iter().map(|r| r.addr.clone()).collect();
        let pending = connect_all(&addrs, &self.token, Duration::from_secs(10));
        let mut links = Vec::with_capacity(pending.len());
        for (r, p) in self.remotes.iter().zip(pending) {
            let span = (r.span.start as u32, r.span.end as u32);
            let p =
                p.map_err(|e| Error::Io(format!("mesh: worker {} unreachable: {e}", r.addr)))?;
            if p.info.fingerprint != self.fingerprint {
                check_receives(&r.addr, &p.info, &self.fingerprint, self.source.is_some())
                    .map_err(|e| Error::InvalidConfig(format!("mesh: {e}")))?;
            }
            let info = p.info.clone();
            let link = p.assign(&self.fingerprint, span).map_err(net)?;
            links.push((info, link, span));
        }
        for (r, (info, mut link, span)) in self.remotes.iter_mut().zip(links) {
            wait_ready(&mut link, span, self.source.as_ref())
                .map_err(|e| Error::Io(format!("mesh: worker {}: {e}", r.addr)))?;
            r.info = info;
            r.link = Some(link);
        }
        eprintln!("mesh: reconnected");
        self.broken = None;
        self.tokens.clear();
        self.snaps.clear();
        self.local.reset()
    }

    /// A round trip to every worker before a request: a worker that
    /// restarted or a link that died while idle shows up here, and the
    /// request reconnects instead of failing.
    fn check_alive(&mut self) {
        if self.broken.is_some() {
            return;
        }
        let mut dead = None;
        for r in &mut self.remotes {
            let Some(link) = r.link.as_mut() else {
                dead = Some(format!("worker {} not connected", r.addr));
                break;
            };
            let answered = link
                .set_timeout(Some(PING_TIMEOUT))
                .and_then(|_| link.send(&Msg::Ping(0, Vec::new())))
                .and_then(|_| link.recv());
            let restored = link.set_timeout(Some(crate::link::STEP_TIMEOUT));
            match (answered, restored) {
                (Err(e), _) | (Ok(_), Err(e)) => {
                    dead = Some(format!("worker {}: {e}", r.addr));
                    break;
                }
                (Ok(Msg::Pong(0, _)), Ok(())) => {}
                (Ok(other), Ok(())) => {
                    dead = Some(format!(
                        "worker {} answered {} to a ping",
                        r.addr,
                        other.name()
                    ));
                    break;
                }
            }
        }
        if let Some(why) = dead {
            let _ = self.fail(why);
        }
    }

    /// One step through every stage.
    fn run(
        &mut self,
        ids: &[u32],
        want: Want,
        reserve: u64,
        snapshot: u64,
    ) -> Result<StepOut, Error> {
        if let Some(why) = &self.broken {
            return Err(Error::Io(format!("mesh: {why}")));
        }
        let offset = self.tokens.len() as u64;
        let decode = ids.len() == 1;
        let solo = self.remotes.is_empty();
        let t = Instant::now();
        let out = run_step(
            self.local.as_mut(),
            StepIn {
                offset,
                ids: ids.to_vec(),
                want: if solo { want } else { Want::Nothing },
                act: Vec::new(),
                reserve,
                snapshot,
            },
        );
        let local_wall = t.elapsed();
        let mut out = match out {
            Ok(o) => o,
            Err(e) => return Err(self.fail(format!("local stage: {e}"))),
        };
        let us = local_wall.as_micros() as u64;
        if decode {
            self.local_decode.add(local_wall, us);
        } else {
            self.local_prefill.add(local_wall, us);
        }
        let mut trace = Vec::new();
        let n = self.remotes.len();
        for i in 0..n {
            let act = match out {
                StepOut::Act(a) => a,
                other => {
                    let why = format!(
                        "stage before worker {} returned {}",
                        self.remotes[i].addr,
                        other.name()
                    );
                    return Err(self.fail(why));
                }
            };
            let step = Msg::Step(StepIn {
                offset,
                ids: ids.to_vec(),
                want: if i + 1 == n { want } else { Want::Nothing },
                act,
                reserve,
                snapshot,
            });
            let r = &mut self.remotes[i];
            let Some(link) = r.link.as_mut() else {
                let why = format!("worker {} is not connected", r.addr);
                return Err(self.fail(why));
            };
            let t = Instant::now();
            let answer = link.send(&step).and_then(|_| link.recv());
            let wall = t.elapsed();
            out = match answer {
                Ok(Msg::Result { out, compute_us }) => {
                    if decode {
                        r.decode.add(wall, compute_us);
                    } else {
                        r.prefill.add(wall, compute_us);
                    }
                    trace.push((wall.as_micros() as u64, compute_us));
                    out
                }
                Ok(Msg::Error(e)) => {
                    let why = format!("worker {}: {e}", r.addr);
                    return Err(self.fail(why));
                }
                Ok(other) => {
                    let why = format!("worker {} answered {}", r.addr, other.name());
                    return Err(self.fail(why));
                }
                Err(e) => {
                    let why = format!("worker {}: {e}", r.addr);
                    return Err(self.fail(why));
                }
            };
        }
        if self.trace {
            let hops: Vec<String> = trace
                .iter()
                .map(|(w, c)| format!("{:.2}/{:.2}", *w as f64 / 1e3, *c as f64 / 1e3))
                .collect();
            eprintln!(
                "mesh step s={} local {:.2} ms, workers wall/compute ms [{}], total {:.2} ms",
                ids.len(),
                us as f64 / 1e3,
                hops.join(" "),
                t.elapsed().as_secs_f64() * 1e3
            );
        }
        self.tokens.extend_from_slice(ids);
        Ok(out)
    }

    /// Continue every stage from the snapshot `id` (0: an empty sequence).
    /// A stage that cannot drops all state, and so does the head.
    fn restore(&mut self, id: u64) -> Result<bool, Error> {
        self.tokens.clear();
        let mut ok = self.local.restore(id).is_ok();
        for i in 0..self.remotes.len() {
            let r = &mut self.remotes[i];
            let answer = match r.link.as_mut() {
                Some(link) => link.send(&Msg::Restore(id)).and_then(|_| link.recv()),
                None => {
                    let why = format!("worker {} is not connected", r.addr);
                    return Err(self.fail(why));
                }
            };
            let why = match answer {
                Ok(Msg::Ok) => continue,
                Ok(Msg::Error(e)) => {
                    eprintln!("mesh: worker {} could not restore: {e}", r.addr);
                    ok = false;
                    continue;
                }
                Ok(other) => format!("worker {} answered {}", r.addr, other.name()),
                Err(e) => format!("worker {}: {e}", r.addr),
            };
            return Err(self.fail(why));
        }
        if !ok {
            self.reset()?;
            return Ok(false);
        }
        if let Some(s) = self.snaps.iter().find(|s| s.id == id) {
            self.tokens = s.tokens.clone();
        }
        Ok(true)
    }

    /// The newest snapshot the prompt continues bit-exactly from: a prefix
    /// of it that ends on a chunk boundary of its plan, with the same split
    /// points below.
    fn best_snap(&self, tokens: &[u32], plan: &ChunkPlan) -> Option<u64> {
        self.snaps
            .iter()
            .filter(|s| {
                tokens.starts_with(&s.tokens)
                    && plan.continues(s.tokens.len(), &s.splits, self.chunk)
            })
            .max_by_key(|s| s.tokens.len())
            .map(|s| s.id)
    }

    fn remember(&mut self, id: u64, tokens: &[u32], splits: &[usize]) {
        self.snaps.retain(|s| s.id != id);
        self.snaps.push(Snap {
            id,
            tokens: tokens.to_vec(),
            splits: splits.to_vec(),
        });
        while self.snaps.len() > MAX_SNAPSHOTS {
            self.snaps.remove(0);
        }
    }

    /// Prefill the way one machine does (`tachyon_engine::decode`): the
    /// prompt but its last token in the chunks of its [`ChunkPlan`], then the
    /// last token as a one-row step, continuing from a snapshot only where
    /// the rows below it come out the same. A row's bits depend on the chunk
    /// it was computed in, so any other cut drifts from one machine's tokens.
    fn prefill_want(&mut self, tokens: &[u32], want: Want) -> Result<StepOut, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        self.check_alive();
        self.reconnect()?;
        let head = tokens.len() - 1;
        let splits = match self.splits.take() {
            Some((n, splits)) if n == tokens.len() => splits,
            _ => Vec::new(),
        };
        let plan = ChunkPlan::new(head, self.chunk, &splits);
        let from = self.best_snap(tokens, &plan).unwrap_or(0);
        self.restore(from)?;
        let mut reserve = tokens.len() as u64;
        let mut at = self.tokens.len();
        self.prefix_hit = at;
        if self.trace {
            eprintln!("mesh prefill {} tokens, resumed at {at}", tokens.len());
        }
        while let Some(chunk) = plan.next_chunk(at) {
            if self
                .cancel
                .as_ref()
                .is_some_and(|c| c.load(Ordering::Relaxed))
            {
                return Err(Error::Cancelled);
            }
            let snap = if plan.snapshot_after(&chunk, 0) {
                self.next_snap += 1;
                self.next_snap
            } else {
                0
            };
            self.run(&tokens[chunk.clone()], Want::Nothing, reserve, snap)?;
            reserve = 0;
            if snap != 0 {
                self.remember(snap, &tokens[..chunk.end], plan.splits_below(chunk.end));
            }
            at = chunk.end;
        }
        self.run(&tokens[head..], want, reserve, 0)
    }
}

fn logits(out: StepOut) -> Result<Vec<f32>, Error> {
    match out {
        StepOut::Logits(v) => Ok(v),
        other => Err(Error::Io(format!(
            "mesh: expected logits, got {}",
            other.name()
        ))),
    }
}

fn greedy(out: StepOut) -> Result<u32, Error> {
    match out {
        StepOut::Greedy(id) => Ok(id),
        other => Err(Error::Io(format!(
            "mesh: expected a token, got {}",
            other.name()
        ))),
    }
}

impl DecodeGraph for PipelineGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        logits(self.prefill_want(tokens, Want::Logits)?)
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        greedy(self.prefill_want(tokens, Want::Greedy)?)
    }

    fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        logits(self.run(&[token], Want::Logits, 0, 0)?)
    }

    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        greedy(self.run(&[token], Want::Greedy, 0, 0)?)
    }

    fn set_prefill_splits(&mut self, prompt_len: usize, splits: Vec<usize>) {
        self.splits = Some((prompt_len, splits));
    }
}
