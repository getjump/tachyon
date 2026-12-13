//! ZAYA1.5 (`ZayaForCausalLM`) on libtorch: the bf16 checkpoint as shipped,
//! CCA attention plus a top-1 MoE, on CUDA, ROCm or CPU.
//!
//! The forward pass is `zaya_bridge.cc`, a port of transformers'
//! `modeling_zaya.py` in the same dtypes. [`TorchZayaGraph`] is one sequence
//! over a [`TorchZaya`] and implements the engine's `DecodeGraph`.
//!
//! Without libtorch at build time the module compiles a stub: [`crate::linked`]
//! is false and loading returns an error.

use std::path::Path;

use tachyon_core::Error;
#[cfg(feature = "engine")]
use tachyon_engine::worker::DecodeGraph;

#[cfg(feature = "engine")]
pub use tachyon_model::zaya::config;
#[cfg(not(feature = "engine"))]
#[path = "../../tachyon-model/src/zaya/config.rs"]
pub mod config;

pub use config::ZayaConfig;

use crate::Device;
#[cfg(tachyon_torch)]
use crate::ffi::bridge;
#[cfg(tachyon_torch)]
use crate::{check, weights};
#[cfg(tachyon_torch)]
use cxx::UniquePtr;

/// Rows per forward of a long prompt (`TACHYON_TORCH_PREFILL_CHUNK`
/// overrides it): bounds the attention mask and the per-expert gathers.
pub const DEFAULT_PREFILL_CHUNK: usize = 4096;

#[cfg_attr(not(tachyon_torch), allow(dead_code))]
fn prefill_chunk() -> usize {
    std::env::var("TACHYON_TORCH_PREFILL_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_PREFILL_CHUNK)
}

/// Switches of the forward pass; [`Self::from_env`] reads the documented
/// variables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZayaOptions {
    /// `TACHYON_TORCH_GRAPH=1`: one-row decode as a captured CUDA/HIP graph.
    pub graph: bool,
    /// `TACHYON_TORCH_GRAPH_BODY=1`: the graph's step without a capture, on
    /// any device (a test knob: the device-side expert gather and the masked
    /// attention on the CPU).
    pub graph_body: bool,
    /// `TACHYON_TORCH_FUSED_NORM=1`: fused RMSNorm ops. Opt-in: the weight
    /// follows the rounding as in the reference, but the fused reduction can
    /// order its sum differently on a GPU, so values can differ in the last bit.
    pub fused_norm: bool,
}

impl ZayaOptions {
    pub fn from_env() -> Self {
        let on = |name: &str| std::env::var(name).is_ok_and(|v| v == "1");
        Self {
            graph: on("TACHYON_TORCH_GRAPH"),
            graph_body: on("TACHYON_TORCH_GRAPH_BODY"),
            fused_norm: on("TACHYON_TORCH_FUSED_NORM"),
        }
    }
}

/// A loaded ZAYA checkpoint on one device.
pub struct TorchZaya {
    #[cfg(tachyon_torch)]
    model: UniquePtr<bridge::ZayaModel>,
    config: ZayaConfig,
    device: Device,
}

impl TorchZaya {
    /// Loads `dir` (`config.json` and the bf16 safetensors shards) onto
    /// `device`. The draft heads of the diffusion checkpoint are not read.
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::load_with(dir, device, ZayaOptions::from_env())
    }

    /// [`Self::load`] with explicit switches instead of the environment.
    pub fn load_with(
        dir: impl AsRef<Path>,
        device: Device,
        options: ZayaOptions,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let config = ZayaConfig::from_dir(dir)?;
        if !config.tie_word_embeddings {
            return Err(Error::InvalidConfig(
                "zaya: only tied word embeddings are supported".into(),
            ));
        }
        #[cfg(tachyon_torch)]
        {
            let checkpoint = weights::Checkpoint::open(dir)?;
            let mut model = UniquePtr::null();
            check(bridge::zaya_model_new(
                &dims(&config, options),
                &device.name(),
                &mut model,
            ))?;
            for entry in &checkpoint.tensors {
                // The draft heads (`diffusion_*`) belong to the speculative
                // mode; the text model is every `model.*` tensor.
                if !entry.name.starts_with("model.") {
                    continue;
                }
                // SAFETY: `checkpoint` outlives the call to `zaya_finalize`,
                // which copies every tensor to the device or the heap.
                check(unsafe {
                    bridge::zaya_add_tensor(
                        model.pin_mut(),
                        &entry.name,
                        &entry.dtype,
                        &entry.shape,
                        checkpoint.bytes(entry),
                    )
                })?;
            }
            check(bridge::zaya_finalize(model.pin_mut()))?;
            Ok(Self {
                model,
                config,
                device,
            })
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (config, device, options);
            Err(crate::not_linked())
        }
    }

    pub fn config(&self) -> &ZayaConfig {
        &self.config
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// The torch device string the weights live on (`cuda:0`, `cpu`, ...).
    pub fn device_name(&self) -> String {
        #[cfg(tachyon_torch)]
        {
            bridge::zaya_device(&self.model)
        }
        #[cfg(not(tachyon_torch))]
        {
            self.device.name()
        }
    }

    /// Bytes of device-resident weights.
    pub fn device_bytes(&self) -> u64 {
        #[cfg(tachyon_torch)]
        {
            bridge::zaya_device_bytes(&self.model)
        }
        #[cfg(not(tachyon_torch))]
        {
            0
        }
    }

    /// One line: device, torch version, layers, memory, graph and norm flags.
    pub fn summary(&self) -> String {
        #[cfg(tachyon_torch)]
        {
            bridge::zaya_summary(&self.model)
        }
        #[cfg(not(tachyon_torch))]
        {
            String::new()
        }
    }
}

#[cfg(tachyon_torch)]
fn dims(c: &ZayaConfig, o: ZayaOptions) -> bridge::ZayaDims {
    bridge::ZayaDims {
        hidden: c.hidden,
        n_layers: c.n_layers,
        n_heads: c.n_heads,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        vocab: c.vocab_size,
        eps: c.rms_eps,
        rope_theta: c.rope_theta,
        rope_dim: c.rope_dim,
        n_experts: c.n_experts,
        moe_inter: c.moe_intermediate,
        router_hidden: c.router_hidden,
        max_position: c.max_position_embeddings,
        graph: o.graph,
        graph_body: o.graph_body,
        fused_norm: o.fused_norm,
    }
}

/// One sequence over a [`TorchZaya`]: prefill resets it, decode extends it.
pub struct TorchZayaGraph {
    #[cfg(tachyon_torch)]
    state: UniquePtr<bridge::ZayaState>,
    // Dropped after `state`, which points into the model.
    model: TorchZaya,
}

impl TorchZayaGraph {
    pub fn new(model: TorchZaya) -> Result<Self, Error> {
        #[cfg(tachyon_torch)]
        {
            let mut state = UniquePtr::null();
            check(bridge::zaya_state_new(&model.model, &mut state))?;
            Ok(Self { state, model })
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = model;
            Err(crate::not_linked())
        }
    }

    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::new(TorchZaya::load(dir, device)?)
    }

    /// [`Self::load`] with explicit switches instead of the environment.
    pub fn load_with(
        dir: impl AsRef<Path>,
        device: Device,
        options: ZayaOptions,
    ) -> Result<Self, Error> {
        Self::new(TorchZaya::load_with(dir, device, options)?)
    }

    pub fn model(&self) -> &TorchZaya {
        &self.model
    }

    /// The checkpoint's end-of-turn token ids.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.model.config.eos_token_ids
    }

    /// Tokens consumed since the last reset.
    pub fn len(&self) -> usize {
        #[cfg(tachyon_torch)]
        {
            bridge::zaya_state_len(&self.state) as usize
        }
        #[cfg(not(tachyon_torch))]
        {
            0
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Resets the sequence. A failure leaves the state poisoned, so the next
    /// forward reports it.
    pub fn reset(&mut self) -> Result<(), Error> {
        #[cfg(tachyon_torch)]
        check(bridge::zaya_state_reset(self.state.pin_mut()))?;
        Ok(())
    }

    /// Runs single rows through the captured graph (`true`) or eagerly, from
    /// the next forward on. Only a CUDA or ROCm build with graph support can
    /// say yes; [`ZayaOptions::graph`] sets the start value.
    pub fn set_graph(&mut self, on: bool) -> Result<(), Error> {
        #[cfg(tachyon_torch)]
        {
            check(bridge::zaya_state_set_graph(self.state.pin_mut(), on))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = on;
            Err(crate::not_linked())
        }
    }

    /// Switches between the reference's RMSNorm op chain and `at::rms_norm`
    /// (see [`ZayaOptions::fused_norm`]); a captured graph is rebuilt.
    pub fn set_fused_norm(&mut self, on: bool) {
        #[cfg(tachyon_torch)]
        bridge::zaya_set_fused_norm(self.model.model.pin_mut(), on);
        #[cfg(not(tachyon_torch))]
        let _ = on;
    }

    /// Records, for the next forwards, the expert each layer picks per row
    /// (see [`Self::trace`]). A traced single row runs eagerly, not through
    /// the captured graph.
    pub fn set_trace(&mut self, on: bool) {
        #[cfg(tachyon_torch)]
        bridge::zaya_set_trace(self.state.pin_mut(), on);
        #[cfg(not(tachyon_torch))]
        let _ = on;
    }

    /// The experts of the last traced forward, layer-major `[layers][rows]`
    /// (the skip class counts as expert 0, as in the reference).
    pub fn trace(&self) -> Vec<i32> {
        #[cfg(tachyon_torch)]
        {
            bridge::zaya_trace(&self.state)
        }
        #[cfg(not(tachyon_torch))]
        {
            Vec::new()
        }
    }

    /// Runs `tokens` after the current ones, in chunks. Returns the f32 logits
    /// of the last `tail_rows` rows (all in the last chunk) and the greedy
    /// token after the last row.
    pub fn extend_rows(
        &mut self,
        tokens: &[u32],
        tail_rows: usize,
    ) -> Result<(Vec<f32>, u32), Error> {
        if tokens.is_empty() {
            return Err(Error::InvalidConfig("zaya: no tokens to run".into()));
        }
        #[cfg(tachyon_torch)]
        {
            let chunk = prefill_chunk();
            let mut logits = Vec::new();
            let mut argmax = 0u32;
            let mut start = 0;
            while start < tokens.len() {
                // A short last chunk would drop rows the caller wants.
                let mut end = (start + chunk).min(tokens.len());
                if tokens.len() - end < tail_rows && end < tokens.len() {
                    end = tokens.len();
                }
                let last = end == tokens.len();
                let rows = if last { tail_rows as u32 } else { 0 };
                check(bridge::zaya_forward(
                    &self.model.model,
                    self.state.pin_mut(),
                    &tokens[start..end],
                    rows,
                    &mut logits,
                    &mut argmax,
                ))?;
                start = end;
            }
            Ok((logits, argmax))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = tail_rows;
            Err(crate::not_linked())
        }
    }

    /// Resets, runs the prompt, returns the next-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.reset()?;
        Ok(self.extend_rows(tokens, 1)?.0)
    }

    /// Resets, runs the prompt, returns the greedy next token (no logits copy).
    pub fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        self.reset()?;
        Ok(self.extend_rows(tokens, 0)?.1)
    }

    /// Consumes one token, returns the next-token logits.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        Ok(self.extend_rows(&[token], 1)?.0)
    }

    /// Consumes one token, returns its greedy successor (no logits copy).
    pub fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        Ok(self.extend_rows(&[token], 0)?.1)
    }
}

#[cfg(feature = "engine")]
impl DecodeGraph for TorchZayaGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        TorchZayaGraph::prefill(self, tokens)
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        TorchZayaGraph::prefill_token(self, tokens)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        TorchZayaGraph::decode(self, token)
    }

    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        TorchZayaGraph::decode_token(self, token)
    }
}
