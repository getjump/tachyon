//! `tachyon-cli worker` and the head side of `serve --mesh`.

use std::net::{SocketAddr, TcpListener};
use std::path::{Path, PathBuf};
use std::time::Duration;

use tachyon_mesh::deliver::Cache;
use tachyon_mesh::mlx::MlxStage;
use tachyon_mesh::plan::{Checkpoint, gb, parse_split};
use tachyon_mesh::wire::WorkerInfo;
use tachyon_mesh::worker::{WorkerConfig, serve};
use tachyon_mesh::{MeshConfig, PipelineGraph};
use tachyon_serve::EngineBackend;

use crate::fail;

pub const DEFAULT_WORKER_ADDR: &str = "127.0.0.1:9101";

/// `TACHYON_MESH_TOKEN`, the shared secret of a head and its workers.
/// Required on every link, loopback included: without it any local process
/// could drive a worker or take its port before it starts. Anyone who can
/// reach a worker can test guesses offline against one handshake, so a short
/// token is refused.
pub fn token() -> Vec<u8> {
    let token = std::env::var("TACHYON_MESH_TOKEN")
        .unwrap_or_default()
        .trim()
        .as_bytes()
        .to_vec();
    if token.len() < MIN_TOKEN {
        fail(format!(
            "TACHYON_MESH_TOKEN must be set to the same secret of at least \
             {MIN_TOKEN} characters on the head and every worker \
             (`openssl rand -hex 16` makes 32)"
        ));
    }
    token
}

const MIN_TOKEN: usize = 16;

fn hostname() -> String {
    std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn mem_offer(gb_flag: Option<f64>) -> u64 {
    match gb_flag {
        Some(v) => (v * 1e9) as u64,
        None => tachyon_mesh::default_mem_offer(),
    }
}

fn parse_gb(raw: &str, flag: &str) -> f64 {
    raw.parse::<f64>()
        .ok()
        .filter(|v| *v > 0.0)
        .unwrap_or_else(|| fail(format!("{flag} takes a positive number of GB, got {raw:?}")))
}

fn checkpoint(dir: &Path) -> Checkpoint {
    if !dir.join("model.safetensors.index.json").is_file() {
        fail(format!(
            "checkpoint absent at {} (pass --model)",
            dir.display()
        ));
    }
    Checkpoint::from_dir(dir).unwrap_or_else(|e| fail(format!("checkpoint {}: {e}", dir.display())))
}

/// `--layers A..B`, inside `0..n_layers` when the layer count is known.
fn fixed_span(raw: &str, n_layers: Option<usize>) -> std::ops::Range<usize> {
    raw.split_once("..")
        .and_then(|(a, b)| {
            Some((
                a.trim().parse::<usize>().ok()?,
                b.trim().parse::<usize>().ok()?,
            ))
        })
        .filter(|(a, b)| a < b && n_layers.is_none_or(|n| *b <= n))
        .map(|(a, b)| a..b)
        .unwrap_or_else(|| {
            let inside = n_layers
                .map(|n| format!(" inside 0..{n}"))
                .unwrap_or_default();
            fail(format!("--layers must be A..B{inside}, got {raw:?}"))
        })
}

pub fn worker(default_dir: PathBuf) {
    let mut dir = default_dir;
    let mut named = false;
    let mut addr: SocketAddr = DEFAULT_WORKER_ADDR.parse().expect("default worker address");
    let mut layers = None;
    let mut mem_gb = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_gb = None;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| fail(format!("{name} needs a value")))
        };
        match arg.as_str() {
            "--model" => {
                dir = PathBuf::from(value("--model"));
                named = true;
            }
            "--listen" => {
                let raw = value("--listen");
                addr = raw
                    .parse()
                    .unwrap_or_else(|_| fail(format!("invalid --listen {raw:?}")));
            }
            "--layers" => layers = Some(value("--layers")),
            "--mem-gb" => mem_gb = Some(parse_gb(&value("--mem-gb"), "--mem-gb")),
            "--cache" => cache_dir = Some(PathBuf::from(value("--cache"))),
            "--cache-gb" => cache_gb = Some(parse_gb(&value("--cache-gb"), "--cache-gb")),
            "--help" | "-h" => {
                worker_usage();
                return;
            }
            other => {
                eprintln!("tachyon worker: unknown argument {other:?}");
                worker_usage();
                std::process::exit(2);
            }
        }
    }
    let token = token();
    if cache_gb.is_some() && cache_dir.is_none() {
        fail("--cache-gb needs --cache DIR");
    }
    let own = (named || cache_dir.is_none() || dir.join("model.safetensors.index.json").is_file())
        .then(|| checkpoint(&dir));
    let fixed_span = layers.map(|raw| fixed_span(&raw, own.as_ref().map(|c| c.n_layers)));
    let mem_bytes = mem_offer(mem_gb);
    let cache = cache_dir.map(|root| {
        let cap = cache_gb.map_or(mem_bytes, |g| (g * 1e9) as u64);
        Cache::new(root.clone(), cap)
            .unwrap_or_else(|e| fail(format!("cache {}: {e}", root.display())))
    });
    let listener =
        TcpListener::bind(addr).unwrap_or_else(|e| fail(format!("listen on {addr}: {e}")));
    let held = match &own {
        Some(c) => format!(
            "checkpoint {} ({}), {} layers",
            dir.display(),
            c.fingerprint,
            c.n_layers
        ),
        None => "no checkpoint".to_string(),
    };
    let kept = match &cache {
        Some(c) => format!(", cache {} up to {:.1} GB", c.root().display(), gb(c.cap())),
        None => String::new(),
    };
    eprintln!(
        "tachyon worker: {held}{kept}, offering {:.1} GB",
        gb(mem_bytes)
    );
    let cfg = WorkerConfig {
        token,
        info: WorkerInfo {
            backend: "mlx".into(),
            host: hostname(),
            fingerprint: own
                .as_ref()
                .map(|c| c.fingerprint.clone())
                .unwrap_or_default(),
            n_layers: own.as_ref().map_or(0, |c| c.n_layers as u32),
            span: None,
            mem_bytes,
            cache: false,
        },
        fixed_span,
        cache,
    };
    if let Err(e) = serve(listener, cfg, |from, span| {
        MlxStage::load(from.unwrap_or(&dir), span)
    }) {
        fail(format!("worker: {e}"));
    }
}

fn worker_usage() {
    println!(
        "usage: tachyon-cli worker [--listen HOST:PORT] [--model DIR] [--layers A..B] [--mem-gb N]\n\
         \x20                         [--cache DIR] [--cache-gb N]\n\
         \n\
         Holds a span of the model's layers for a head started with `serve --mesh`.\n\
         Without --layers the head assigns the span (split by what each machine offers);\n\
         the worker keeps it loaded between heads. Without --cache the worker needs its own\n\
         copy of the head's checkpoint. With --cache it takes a head whose checkpoint it\n\
         lacks and keeps the layers that head sends in DIR, at most --cache-gb, dropping\n\
         the least recently used; --model is then optional.\n\
         \n\
         defaults: --listen {DEFAULT_WORKER_ADDR} --mem-gb three quarters of physical memory\n\
         \x20         --cache-gb the memory offered\n\
         env: TACHYON_MESH_TOKEN (shared secret of the head and its workers, at least\n\
         \x20    {MIN_TOKEN} characters; required), TACHYON_QWEN4_DIR (model dir)"
    );
}

pub fn ping() {
    let mut addr = None;
    let mut bytes = tachyon_mesh::probe::DEFAULT_PROBE_BYTES;
    let mut count = 200usize;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| {
            args.next()
                .unwrap_or_else(|| fail(format!("{name} needs a value")))
        };
        let mut number = |name: &str| {
            let raw = value(name);
            raw.parse::<usize>()
                .ok()
                .filter(|n| *n > 0)
                .unwrap_or_else(|| fail(format!("{name} takes a positive integer, got {raw:?}")))
        };
        match arg.as_str() {
            "--bytes" => bytes = number("--bytes"),
            "--count" => count = number("--count"),
            "--help" | "-h" => {
                println!(
                    "usage: tachyon-cli mesh-ping HOST:PORT [--bytes N] [--count N]\n\
                     \n\
                     Round trips to a running `tachyon-cli worker` carrying N bytes each way\n\
                     (default {}, one decode token's boundary), before any model is split over\n\
                     the link. The worker loads nothing for a ping. env: TACHYON_MESH_TOKEN",
                    tachyon_mesh::probe::DEFAULT_PROBE_BYTES
                );
                return;
            }
            other if !other.starts_with('-') && addr.is_none() => addr = Some(other.to_string()),
            other => fail(format!("mesh-ping: unknown argument {other:?}")),
        }
    }
    let addr = addr.unwrap_or_else(|| fail("mesh-ping needs the worker's HOST:PORT"));
    let r = tachyon_mesh::probe::probe(&addr, &token(), bytes, count, Duration::from_secs(10))
        .unwrap_or_else(|e| fail(format!("mesh-ping {addr}: {e}")));
    let p50 = r.quantile_ms(0.5);
    println!(
        "worker {addr} ({}, {}, offers {:.1} GB): {count} round trips of {bytes} bytes each way\n\
         p50 {p50:.3} ms, p90 {:.3} ms, p99 {:.3} ms, max {:.3} ms ({:.0} MB/s at p50)\n\
         each worker on this link adds about {p50:.2} ms to every decode token",
        r.info.host,
        r.info.backend,
        gb(r.info.mem_bytes),
        r.quantile_ms(0.9),
        r.quantile_ms(0.99),
        r.quantile_ms(1.0),
        2.0 * bytes as f64 / (p50 / 1e3) / 1e6
    );
}

/// The head's view of `serve --mesh`.
pub struct HeadArgs {
    pub peers: Vec<String>,
    pub split: Option<String>,
    pub mem_gb: Option<f64>,
    /// `--mesh-balance`: 0 keeps the most layers here (speed), 1 the fewest
    /// (economy of this machine's memory).
    pub balance: Option<f64>,
}

impl HeadArgs {
    pub fn parse_mem(raw: &str) -> f64 {
        parse_gb(raw, "--mesh-mem-gb")
    }

    pub fn parse_balance(raw: &str) -> f64 {
        raw.trim()
            .parse::<f64>()
            .ok()
            .filter(|v| (0.0..=1.0).contains(v))
            .unwrap_or_else(|| {
                fail(format!(
                    "--mesh-balance takes a number from 0 (speed) to 1 (economy), got {raw:?}"
                ))
            })
    }
}

/// Start the head: the engine thread connects, plans and loads, and this
/// waits until it is ready.
pub fn spawn(
    dir: &Path,
    tokenizer: Option<PathBuf>,
    model_id: &str,
    args: HeadArgs,
) -> EngineBackend {
    if args.split.is_some() && args.balance.is_some() {
        fail("--mesh-balance plans the split itself; pass it or --mesh-split, not both");
    }
    let tokenizer = tokenizer.unwrap_or_else(|| dir.join("tokenizer.json"));
    checkpoint(dir);
    if !tokenizer.is_file() {
        fail(format!(
            "tokenizer absent at {} (pass --tokenizer)",
            tokenizer.display()
        ));
    }
    eprintln!(
        "tachyon serve: loading {} as {model_id}, split over this machine and {} ...",
        dir.display(),
        args.peers.join(", ")
    );
    let owned = dir.to_path_buf();
    let backend = EngineBackend::spawn_graph(
        move || head(&owned, &args).inspect_err(|e| eprintln!("tachyon serve: mesh: {e}")),
        tokenizer,
        vec![model_id.to_string()],
    );
    if !backend.wait_ready(crate::LOAD_TIMEOUT) {
        eprintln!("tachyon serve: mesh load failed or timed out");
        std::process::exit(1);
    }
    backend
}

/// Build the head graph: connect, plan, load. Runs on the inference thread.
pub fn head(dir: &Path, args: &HeadArgs) -> Result<PipelineGraph, tachyon_core::Error> {
    let ckpt = Checkpoint::from_dir(dir)?;
    let split = match &args.split {
        Some(s) => Some(parse_split(s, ckpt.n_layers)?),
        None => None,
    };
    let chunk = std::env::var("TACHYON_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(tachyon_engine::decode::DEFAULT_PREFILL_CHUNK)
        .min(tachyon_engine::decode::MAX_PREFILL_CHUNK);
    let token = token();
    let cfg = MeshConfig {
        peers: args.peers.clone(),
        split,
        token,
        head_mem: mem_offer(args.mem_gb),
        balance: args.balance,
        connect_timeout: Duration::from_secs(10),
        chunk,
        dir: Some(dir.to_path_buf()),
    };
    let dir = dir.to_path_buf();
    tachyon_mesh::connect(&ckpt, cfg, move |span| MlxStage::load(&dir, span))
}
