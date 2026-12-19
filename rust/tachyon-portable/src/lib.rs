//! Portable backend: the Qwen4 and Qwen3.5 dense forwards in plain Rust over
//! the MLX-format checkpoint, for any OS and CPU, with no native dependencies.
//!
//! It is the floor every platform gets and the numeric reference for the
//! accelerated backends. The forward is written once against [`Device`]:
//! a GPU implements that trait and keeps every activation and state on the
//! device; [`Host`] runs it on the CPU, where a [`Kernels`] set may replace
//! the quantized linear, attention or the delta rule. See `docs/BACKENDS.md`.

pub mod device;
pub mod kernels;
mod model;
mod muse_glimmer;
#[cfg(target_arch = "aarch64")]
pub mod neon;
mod prefetch;
mod qwen3_5;
pub mod reference;
#[cfg(feature = "mesh")]
pub mod stage;
pub mod weights;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tachyon_core::Error;
use tachyon_core::architecture::{self, Architecture};
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::muse_glimmer::weights::GlimmerFile;
use tachyon_model::qwen3_5::Qwen35Config;
use tachyon_model::qwen4::config::Qwen4Config;

pub use device::{Device, Host};
pub use kernels::Kernels;

use model::{Model, State};
use muse_glimmer::MuseGlimmer;
use qwen3_5::Qwen35;
use weights::Checkpoint;

/// Backends compiled into this build, as `--backend` takes them: the host
/// kernel sets, then the devices.
pub fn available() -> Vec<&'static str> {
    kernels::available()
}

/// What a loaded checkpoint is, for logs and the MCP `runtime_stats` tool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shape {
    /// `qwen4`, `qwen3_5` or `muse_glimmer`.
    pub family: &'static str,
    pub layers: usize,
    pub hidden: usize,
    /// Routed experts and experts per token; 0 for a dense model.
    pub experts: usize,
    pub top_k: usize,
    pub vocab: usize,
    /// The config's end-of-sequence ids.
    pub eos: Vec<u32>,
}

/// One model family's forward over a device.
trait Net<D: Device>: Send {
    fn new_state(&self, dev: &D) -> Result<State<D::Buf>, Error>;
    fn forward(
        &self,
        dev: &D,
        st: &mut State<D::Buf>,
        ids: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, Error>;
    fn linears(&self) -> usize;
    fn shape(&self) -> Shape;
}

/// A loaded model and its sequence state on one device.
trait Run: Send {
    fn forward(&mut self, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, Error>;
    fn reset(&mut self);
    fn state_bytes(&self) -> usize;
    fn shape(&self) -> Shape;
    fn linears(&self) -> usize;
    fn backend(&self) -> &str;
    fn device(&self) -> String;
}

struct Runner<D: Device, N> {
    dev: D,
    model: N,
    /// Allocated by the first forward after load or a reset.
    state: Option<State<D::Buf>>,
}

impl<D: Device, N: Net<D>> Run for Runner<D, N> {
    fn forward(&mut self, ids: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>, Error> {
        let state = match &mut self.state {
            Some(s) => s,
            None => self.state.insert(self.model.new_state(&self.dev)?),
        };
        self.model.forward(&self.dev, state, ids, want_logits)
    }

    fn reset(&mut self) {
        self.state = None;
    }

    fn state_bytes(&self) -> usize {
        self.state
            .as_ref()
            .map_or(0, |s| s.bytes(|b| self.dev.len(b)))
    }

    fn shape(&self) -> Shape {
        self.model.shape()
    }

    fn linears(&self) -> usize {
        self.model.linears()
    }

    fn backend(&self) -> &str {
        self.dev.name()
    }

    fn device(&self) -> String {
        self.dev.device()
    }
}

/// Prompt tokens per forward call during prefill (`TACHYON_PORTABLE_CHUNK`).
pub const DEFAULT_PREFILL_CHUNK: usize = 256;

/// One sequence over a loaded checkpoint.
///
/// `prefill` continues the current sequence when the prompt extends it (a
/// chat turn that resends the history), and otherwise starts over.
pub struct PortableGraph {
    run: Box<dyn Run>,
    mapped_bytes: u64,
    seen: Vec<u32>,
    last: Vec<f32>,
    reused: usize,
    poisoned: bool,
    cancel: Option<Arc<AtomicBool>>,
    chunk: usize,
    chunk_configured: usize,
}

impl PortableGraph {
    /// Loads `dir` on the backend `name` (see [`available`]).
    pub fn load(dir: impl AsRef<Path>, name: &str) -> Result<Self, Error> {
        match name {
            // A device backend adds its arm here, behind its cargo feature,
            // and its name to `available`.
            _ if kernels::available().contains(&name) => {
                Self::with_kernels(dir, kernels::create(name)?)
            }
            other => Err(Error::InvalidConfig(format!(
                "portable backend {other:?} is not in this build (built: {})",
                available().join(", ")
            ))),
        }
    }

    /// Loads `dir` on the host with the kernel set `kernels`.
    pub fn with_kernels(dir: impl AsRef<Path>, kernels: Box<dyn Kernels>) -> Result<Self, Error> {
        Self::with_device(dir, Host::new(kernels))
    }

    pub fn with_device<D: Device + 'static>(
        dir: impl AsRef<Path>,
        mut dev: D,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        if muse_glimmer::is_gguf(dir) {
            return Self::glimmer(dir, dev);
        }
        let root = tachyon_core::config::read_checkpoint(dir)?;
        let family = architecture::require(
            &root,
            &architecture::serving(architecture::Backend::Portable),
        )
        .map_err(Error::InvalidConfig)?;
        let checkpoint = Checkpoint::open(dir)?;
        let run: Box<dyn Run> = match family {
            Architecture::Qwen35 => {
                let cfg = Qwen35Config::from_value(&root)?;
                let model = Qwen35::load(&checkpoint, cfg, &mut dev)?;
                Box::new(Runner {
                    dev,
                    model,
                    state: None,
                })
            }
            _ => {
                let cfg = Qwen4Config::from_dir(dir)?;
                let model = Model::load(&checkpoint, cfg, &mut dev)?;
                Box::new(Runner {
                    dev,
                    model,
                    state: None,
                })
            }
        };
        Ok(Self::of_run(run, checkpoint.mapped_bytes()))
    }

    /// A Muse Glimmer GGUF file, or a directory that holds one.
    fn glimmer<D: Device + 'static>(path: &Path, mut dev: D) -> Result<Self, Error> {
        let file = GlimmerFile::open(path)?;
        let model = MuseGlimmer::load(&file, &mut dev)?;
        let run = Box::new(Runner {
            dev,
            model,
            state: None,
        });
        Ok(Self::of_run(run, 0))
    }

    fn of_run(run: Box<dyn Run>, mapped_bytes: u64) -> Self {
        let chunk = std::env::var("TACHYON_PORTABLE_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(DEFAULT_PREFILL_CHUNK);
        Self {
            run,
            mapped_bytes,
            seen: Vec::new(),
            last: Vec::new(),
            reused: 0,
            poisoned: false,
            cancel: None,
            chunk,
            chunk_configured: chunk,
        }
    }

    pub fn shape(&self) -> Shape {
        self.run.shape()
    }

    /// The backend name, as `--backend` takes it.
    pub fn backend(&self) -> &str {
        self.run.backend()
    }

    /// What the backend runs on.
    pub fn device(&self) -> String {
        self.run.device()
    }

    /// Prefill chunk in tokens (`TACHYON_PORTABLE_CHUNK` at load); 0 is 1.
    /// This is the configured chunk a timeout retry shrinks temporarily
    /// and restores after the request.
    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        self.chunk = tokens.max(1);
        self.chunk_configured = self.chunk;
    }

    /// Tokens resident in the sequence state.
    pub fn cached_tokens(&self) -> usize {
        self.seen.len()
    }

    /// Prompt tokens the last prefill continued from instead of recomputing.
    pub fn reused_tokens(&self) -> usize {
        self.reused
    }

    /// Bytes held by the KV cache and the recurrent states; 0 while no
    /// sequence is resident (after load or a reset).
    pub fn state_bytes(&self) -> usize {
        self.run.state_bytes()
    }

    pub fn summary(&self) -> String {
        format!(
            "backend={} device=[{}] layers={} linears={} mapped_mb={}",
            self.run.backend(),
            self.run.device(),
            self.run.shape().layers,
            self.run.linears(),
            self.mapped_bytes >> 20
        )
    }

    pub fn reset(&mut self) {
        self.run.reset();
        self.seen.clear();
        self.last.clear();
        self.reused = 0;
        self.poisoned = false;
    }

    fn extend(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), Error> {
        let vocab = self.run.shape().vocab;
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::InvalidConfig(format!(
                "token {t} is outside the vocabulary of {vocab}"
            )));
        }
        self.poisoned = true;
        let logits = self.run.forward(tokens, want_logits)?;
        self.seen.extend_from_slice(tokens);
        self.last = logits.unwrap_or_default();
        self.poisoned = false;
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }
}

impl DecodeGraph for PortableGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        let resume = !self.poisoned
            && !self.seen.is_empty()
            && !self.last.is_empty()
            && tokens.starts_with(&self.seen);
        if resume && tokens.len() == self.seen.len() {
            self.reused = tokens.len();
            return Ok(self.last.clone());
        }
        let start = if resume {
            self.seen.len()
        } else {
            self.reset();
            0
        };
        self.reused = start;
        let rest = &tokens[start..];
        let chunks = rest.len().div_ceil(self.chunk);
        for (i, part) in rest.chunks(self.chunk).enumerate() {
            if self.cancelled() {
                self.reset();
                return Err(Error::Cancelled);
            }
            self.extend(part, i + 1 == chunks)?;
        }
        Ok(self.last.clone())
    }

    fn set_cancel(&mut self, flag: Option<Arc<AtomicBool>>) {
        self.cancel = flag;
    }

    fn shrink_prefill_chunk(&mut self) -> bool {
        if self.chunk > 1 {
            self.chunk = self.chunk.div_ceil(2);
            true
        } else {
            false
        }
    }

    fn discard_prefill_state(&mut self) {
        self.reset();
    }

    fn prefill_chunk(&self) -> usize {
        self.chunk
    }

    fn restore_prefill_chunk(&mut self) {
        self.chunk = self.chunk_configured;
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        if self.poisoned {
            return Err(Error::InvalidConfig(
                "sequence state was left inconsistent by an earlier error; prefill again".into(),
            ));
        }
        if self.seen.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        self.extend(&[token], true)?;
        Ok(self.last.clone())
    }
}
