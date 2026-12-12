//! `tachyon-worker`: a mesh worker on the portable backend. It holds a span of
//! Qwen4 layers on the CPU for a `tachyon-cli serve --mesh` head, on any OS
//! the portable backend builds for, Android included (`docs/MESH.md`).

use std::net::{SocketAddr, TcpListener};
use std::ops::Range;
use std::path::PathBuf;

use tachyon_mesh::deliver::Cache;
use tachyon_mesh::plan::{Checkpoint, gb};
use tachyon_mesh::wire::WorkerInfo;
use tachyon_mesh::worker::{WorkerConfig, serve};
use tachyon_portable::stage::PortableStage;

const MIN_TOKEN: usize = 16;

fn fail(msg: impl std::fmt::Display) -> ! {
    eprintln!("tachyon-worker: {msg}");
    std::process::exit(2)
}

fn usage() {
    eprintln!(
        "usage: tachyon-worker [--listen HOST:PORT] [--model DIR] [--layers A..B] \
         [--mem-gb N] [--kernels NAME] [--cache DIR] [--cache-gb N]\n\
         \n\
         --listen    address to accept the head on (default 127.0.0.1:9101)\n\
         --model     checkpoint directory (default: the tachyon default checkpoint;\n\
         \x20           optional with --cache)\n\
         --layers    load this span at start and serve only it\n\
         --mem-gb    memory offered to a head that splits by memory\n\
         --kernels   portable kernel set (default cpu)\n\
         --cache     keep here the layers a head with another checkpoint sends\n\
         --cache-gb  most the cache holds (default: the memory offered)\n\
         \n\
         TACHYON_MESH_TOKEN: shared secret with the head, at least {MIN_TOKEN} characters; \
         required"
    );
}

/// `--layers A..B`, inside `0..n_layers` when the layer count is known.
fn span(raw: &str, n_layers: Option<usize>) -> Range<usize> {
    raw.split_once("..")
        .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))
        .filter(|&(a, b): &(usize, usize)| a < b && n_layers.is_none_or(|n| b <= n))
        .map(|(a, b)| a..b)
        .unwrap_or_else(|| {
            let inside = n_layers
                .map(|n| format!(" inside 0..{n}"))
                .unwrap_or_default();
            fail(format!("--layers must be A..B{inside}, got {raw:?}"))
        })
}

fn positive_gb(raw: &str, flag: &str) -> f64 {
    raw.parse()
        .ok()
        .filter(|v: &f64| *v > 0.0)
        .unwrap_or_else(|| fail(format!("invalid {flag} {raw:?}")))
}

fn main() {
    let mut dir = tachyon_model::default_checkpoint_dir();
    let mut named = false;
    let mut cache_dir: Option<PathBuf> = None;
    let mut cache_gb: Option<f64> = None;
    let mut addr: SocketAddr = "127.0.0.1:9101".parse().expect("default address");
    let mut layers = None;
    let mut mem_gb: Option<f64> = None;
    let mut kernels = "cpu".to_string();
    let mut args = std::env::args().skip(1);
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
            "--mem-gb" => mem_gb = Some(positive_gb(&value("--mem-gb"), "--mem-gb")),
            "--cache" => cache_dir = Some(PathBuf::from(value("--cache"))),
            "--cache-gb" => cache_gb = Some(positive_gb(&value("--cache-gb"), "--cache-gb")),
            "--kernels" => kernels = value("--kernels"),
            "--help" | "-h" => {
                usage();
                return;
            }
            other => {
                usage();
                fail(format!("unknown argument {other:?}"));
            }
        }
    }
    let token = std::env::var("TACHYON_MESH_TOKEN")
        .unwrap_or_default()
        .trim()
        .as_bytes()
        .to_vec();
    if token.len() < MIN_TOKEN {
        fail(format!(
            "TACHYON_MESH_TOKEN must be set to the head's secret of at least {MIN_TOKEN} characters"
        ));
    }
    if cache_gb.is_some() && cache_dir.is_none() {
        fail("--cache-gb needs --cache DIR");
    }
    let own = (named || cache_dir.is_none() || dir.join("model.safetensors.index.json").is_file())
        .then(|| {
            Checkpoint::from_dir(&dir)
                .unwrap_or_else(|e| fail(format!("checkpoint {}: {e}", dir.display())))
        });
    let fixed_span = layers.map(|raw| span(&raw, own.as_ref().map(|c| c.n_layers)));
    let mem_bytes = mem_gb.map_or_else(tachyon_mesh::default_mem_offer, |g| (g * 1e9) as u64);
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
        "tachyon-worker: {held}{kept}, kernels {kernels}, offering {:.1} GB, on {addr}",
        gb(mem_bytes)
    );
    let cfg = WorkerConfig {
        token,
        info: WorkerInfo {
            backend: "cpu".into(),
            host: std::env::var("HOSTNAME").unwrap_or_else(|_| "worker".into()),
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
        PortableStage::load(from.unwrap_or(&dir), span, &kernels)
    }) {
        fail(e);
    }
}
