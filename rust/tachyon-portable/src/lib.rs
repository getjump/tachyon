//! Portable backend: the Qwen4 forward in plain Rust over the MLX-format
//! checkpoint, for any OS and CPU, with no native dependencies.
//!
//! It is the floor every platform gets and the numeric reference for the
//! accelerated backends. Speed comes from kernel sets behind [`Kernels`]:
//! one may override a single operation (the quantized linear is most of a
//! decode step) and keep the rest of the forward. See `docs/BACKENDS.md`.

pub mod kernels;
mod model;
pub mod reference;
pub mod weights;

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tachyon_core::Error;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::qwen4::config::Qwen4Config;

pub use kernels::{Kernels, available, create};

use model::{Model, State};
use weights::Checkpoint;

/// Prompt tokens per forward call during prefill (`TACHYON_PORTABLE_CHUNK`).
pub const DEFAULT_PREFILL_CHUNK: usize = 256;

/// One sequence over a loaded checkpoint.
///
/// `prefill` continues the current sequence when the prompt extends it (a
/// chat turn that resends the history), and otherwise starts over.
pub struct PortableGraph {
    kernels: Box<dyn Kernels>,
    model: Model,
    state: State,
    checkpoint: Checkpoint,
    seen: Vec<u32>,
    last: Vec<f32>,
    reused: usize,
    poisoned: bool,
    cancel: Option<Arc<AtomicBool>>,
    chunk: usize,
}

impl PortableGraph {
    /// Loads `dir` with the kernel set `kernels` (see [`available`]).
    pub fn load(dir: impl AsRef<Path>, kernels: &str) -> Result<Self, Error> {
        Self::with_kernels(dir, create(kernels)?)
    }

    pub fn with_kernels(
        dir: impl AsRef<Path>,
        mut kernels: Box<dyn Kernels>,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let cfg = Qwen4Config::from_dir(dir)?;
        let checkpoint = Checkpoint::open(dir)?;
        let model = Model::load(&checkpoint, cfg, kernels.as_mut())?;
        let state = model.new_state();
        let chunk = std::env::var("TACHYON_PORTABLE_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n: &usize| n > 0)
            .unwrap_or(DEFAULT_PREFILL_CHUNK);
        Ok(Self {
            kernels,
            model,
            state,
            checkpoint,
            seen: Vec::new(),
            last: Vec::new(),
            reused: 0,
            poisoned: false,
            cancel: None,
            chunk,
        })
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.model.cfg
    }

    pub fn kernels(&self) -> &dyn Kernels {
        self.kernels.as_ref()
    }

    /// Prefill chunk in tokens (`TACHYON_PORTABLE_CHUNK` at load); 0 is 1.
    pub fn set_prefill_chunk(&mut self, tokens: usize) {
        self.chunk = tokens.max(1);
    }

    /// Tokens resident in the sequence state.
    pub fn cached_tokens(&self) -> usize {
        self.seen.len()
    }

    /// Prompt tokens the last prefill continued from instead of recomputing.
    pub fn reused_tokens(&self) -> usize {
        self.reused
    }

    /// Bytes held by the KV cache and the recurrent states.
    pub fn state_bytes(&self) -> usize {
        self.state.kv_bytes()
    }

    pub fn summary(&self) -> String {
        format!(
            "kernels={} device=[{}] layers={} linears={} mapped_mb={}",
            self.kernels.name(),
            self.kernels.device(),
            self.model.cfg.n_layers,
            self.model.linears,
            self.checkpoint.mapped_bytes() >> 20
        )
    }

    pub fn reset(&mut self) {
        self.state = self.model.new_state();
        self.seen.clear();
        self.last.clear();
        self.reused = 0;
        self.poisoned = false;
    }

    fn extend(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), Error> {
        let vocab = self.model.cfg.vocab;
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::InvalidConfig(format!(
                "token {t} is outside the vocabulary of {vocab}"
            )));
        }
        self.poisoned = true;
        let logits =
            self.model
                .forward(self.kernels.as_ref(), &mut self.state, tokens, want_logits)?;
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
