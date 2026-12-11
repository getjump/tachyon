//! `tachyon-worker`: a mesh worker on the portable backend. It holds a span of
//! Qwen4 layers on the CPU for a `tachyon-cli serve --mesh` head, on any OS
//! the portable backend builds for, Android included (`docs/MESH.md`).

use std::net::{SocketAddr, TcpListener};
use std::ops::Range;
use std::path::PathBuf;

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
         [--mem-gb N] [--kernels NAME]\n\
         \n\
         --listen   address to accept the head on (default 127.0.0.1:9101)\n\
         --model    checkpoint directory (default: the tachyon default checkpoint)\n\
         --layers   load this span at start and serve only it\n\
         --mem-gb   memory offered to a head that splits by memory\n\
         --kernels  portable kernel set (default cpu)\n\
         \n\
         TACHYON_MESH_TOKEN: shared secret with the head, at least {MIN_TOKEN} characters; \
         required"
    );
}

fn span(raw: &str, n_layers: usize) -> Range<usize> {
    raw.split_once("..")
        .and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?)))
        .filter(|&(a, b): &(usize, usize)| a < b && b <= n_layers)
        .map(|(a, b)| a..b)
        .unwrap_or_else(|| {
            fail(format!(
                "--layers must be A..B inside 0..{n_layers}, got {raw:?}"
            ))
        })
}

fn main() {
    let mut dir = tachyon_model::default_checkpoint_dir();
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
            "--model" => dir = PathBuf::from(value("--model")),
            "--listen" => {
                let raw = value("--listen");
                addr = raw
                    .parse()
                    .unwrap_or_else(|_| fail(format!("invalid --listen {raw:?}")));
            }
            "--layers" => layers = Some(value("--layers")),
            "--mem-gb" => {
                let raw = value("--mem-gb");
                mem_gb = Some(
                    raw.parse()
                        .ok()
                        .filter(|v: &f64| *v > 0.0)
                        .unwrap_or_else(|| fail(format!("invalid --mem-gb {raw:?}"))),
                );
            }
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
    let ckpt = Checkpoint::from_dir(&dir)
        .unwrap_or_else(|e| fail(format!("checkpoint {}: {e}", dir.display())));
    let fixed_span = layers.map(|raw| span(&raw, ckpt.n_layers));
    let mem_bytes = mem_gb.map_or_else(tachyon_mesh::default_mem_offer, |g| (g * 1e9) as u64);
    let listener =
        TcpListener::bind(addr).unwrap_or_else(|e| fail(format!("listen on {addr}: {e}")));
    eprintln!(
        "tachyon-worker: checkpoint {} ({}), {} layers, kernels {kernels}, offering {:.1} GB, on {addr}",
        dir.display(),
        ckpt.fingerprint,
        ckpt.n_layers,
        gb(mem_bytes)
    );
    let cfg = WorkerConfig {
        token,
        info: WorkerInfo {
            backend: "cpu".into(),
            host: std::env::var("HOSTNAME").unwrap_or_else(|_| "worker".into()),
            fingerprint: ckpt.fingerprint.clone(),
            n_layers: ckpt.n_layers as u32,
            span: None,
            mem_bytes,
        },
        fixed_span,
    };
    if let Err(e) = serve(listener, cfg, |span| {
        PortableStage::load(&dir, span, &kernels)
    }) {
        fail(e);
    }
}
