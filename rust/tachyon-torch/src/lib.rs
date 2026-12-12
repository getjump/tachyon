//! PyTorch (libtorch / ATen) backend for the Qwen4 text model.
//!
//! The forward pass is C++ ATen (`torch_bridge.cc`) over the same MLX 4-bit
//! affine checkpoint the MLX backend reads: quantized linears run on torch's
//! int4 pack (`_weight_int4pack_mm[_for_cpu]`), the PLE n-gram tables stay in
//! the checkpoint mapping. [`TorchGraph`] implements the engine's
//! [`DecodeGraph`], so the scheduler drives it like `ModelGraph`.
//!
//! Without libtorch at build time the crate compiles a stub: [`linked`] is
//! false and [`TorchQwen4::load`] returns an error.

pub mod weights;

#[cfg(tachyon_torch)]
mod ffi;

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use tachyon_core::Error;
#[cfg(feature = "engine")]
use tachyon_engine::worker::DecodeGraph;

/// `Qwen4Config` and friends: tachyon-model's type with the `engine` feature;
/// without it (Linux, where tachyon-model's MLX dependency does not build)
/// the same source file compiled into this crate.
#[cfg(feature = "engine")]
pub use tachyon_model::qwen4::config;
#[cfg(not(feature = "engine"))]
#[path = "../../tachyon-model/src/qwen4/config.rs"]
pub mod config;

#[cfg(tachyon_torch)]
use config::OutputGate;
use config::Qwen4Config;

#[cfg(tachyon_torch)]
use cxx::UniquePtr;
#[cfg(tachyon_torch)]
use ffi::bridge;

/// Where the weights and caches live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Cuda(usize),
    Mps,
}

impl Device {
    /// `TACHYON_TORCH_DEVICE` (`cpu`, `cuda`, `cuda:N`, `mps`); unset picks CUDA
    /// when present, else CPU.
    pub fn from_env() -> Result<Self, Error> {
        match std::env::var("TACHYON_TORCH_DEVICE") {
            Ok(v) if !v.is_empty() => v.parse(),
            _ if cuda_available() => Ok(Device::Cuda(0)),
            _ => Ok(Device::Cpu),
        }
    }

    pub fn name(&self) -> String {
        match self {
            Device::Cpu => "cpu".into(),
            Device::Cuda(i) => format!("cuda:{i}"),
            Device::Mps => "mps".into(),
        }
    }
}

impl FromStr for Device {
    type Err = Error;

    fn from_str(s: &str) -> Result<Self, Error> {
        match s {
            "cpu" => Ok(Device::Cpu),
            "mps" => Ok(Device::Mps),
            "cuda" => Ok(Device::Cuda(0)),
            _ => s
                .strip_prefix("cuda:")
                .and_then(|i| i.parse().ok())
                .map(Device::Cuda)
                .ok_or_else(|| Error::InvalidConfig(format!("unknown torch device {s:?}"))),
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Whether this build links libtorch.
pub const fn linked() -> bool {
    cfg!(tachyon_torch)
}

#[cfg(not(tachyon_torch))]
fn not_linked() -> Error {
    Error::Torch(
        "tachyon-torch was built without libtorch; install torch and rebuild with \
         TORCH_ROOT or TACHYON_TORCH_PYTHON set"
            .into(),
    )
}

#[cfg(tachyon_torch)]
fn check(status: bridge::Status) -> Result<(), Error> {
    match status.code {
        0 => Ok(()),
        1 => Err(Error::InvalidConfig(status.message)),
        _ => Err(Error::Torch(status.message)),
    }
}

/// libtorch's version string, when linked.
pub fn torch_version() -> Option<String> {
    #[cfg(tachyon_torch)]
    {
        Some(bridge::torch_version())
    }
    #[cfg(not(tachyon_torch))]
    {
        None
    }
}

pub fn cuda_available() -> bool {
    #[cfg(tachyon_torch)]
    {
        bridge::cuda_available()
    }
    #[cfg(not(tachyon_torch))]
    {
        false
    }
}

pub fn mps_available() -> bool {
    #[cfg(tachyon_torch)]
    {
        bridge::mps_available()
    }
    #[cfg(not(tachyon_torch))]
    {
        false
    }
}

/// Compares the int4 pack with an explicit dequantize on `device`; returns the
/// measured relative errors.
pub fn selftest_int4(device: Device) -> Result<String, Error> {
    #[cfg(tachyon_torch)]
    {
        let status = bridge::selftest_int4(&device.name());
        let message = status.message.clone();
        check(status).map(|()| message)
    }
    #[cfg(not(tachyon_torch))]
    {
        let _ = device;
        Err(not_linked())
    }
}

/// Runs each fused decode kernel (`TACHYON_TORCH_TK`) against the ATen ops
/// it replaces on random weights; returns the measured relative errors. Fails
/// on a build without the kernels.
pub fn selftest_tk(device: Device) -> Result<String, Error> {
    #[cfg(tachyon_torch)]
    {
        let status = bridge::selftest_tk(&device.name());
        let message = status.message.clone();
        check(status).map(|()| message)
    }
    #[cfg(not(tachyon_torch))]
    {
        let _ = device;
        Err(not_linked())
    }
}

/// The machine-wide "one 32 GB checkpoint at a time" lock: a directory at
/// `TACHYON_MODEL_LOCK` (default `/tmp/tachyon-qwen4.lock`), shared with the
/// MLX lanes. `mkdir` is atomic, so whoever creates it holds it; dropping the
/// guard removes it.
pub struct ModelLock {
    path: std::path::PathBuf,
}

impl ModelLock {
    /// `Ok(None)` when another process holds the lock.
    pub fn try_acquire() -> Result<Option<Self>, Error> {
        let path = std::env::var_os("TACHYON_MODEL_LOCK")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/tmp/tachyon-qwen4.lock"));
        match std::fs::create_dir(&path) {
            Ok(()) => Ok(Some(Self { path })),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(None),
            Err(e) => Err(Error::Io(format!("{path:?}: {e}"))),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ModelLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir(&self.path);
    }
}

/// Chunk length of the chunked GatedDeltaNet prefill (`TACHYON_TORCH_GDN_CHUNK`
/// overrides it at load; 0 runs the token-by-token recurrence everywhere).
pub const DEFAULT_GDN_CHUNK: u32 = 64;

/// A loaded checkpoint on one device.
pub struct TorchQwen4 {
    #[cfg(tachyon_torch)]
    model: UniquePtr<bridge::Model>,
    // Dropped after `model`: the PLE tables borrow these mappings.
    #[cfg(tachyon_torch)]
    _checkpoint: weights::Checkpoint,
    #[cfg(tachyon_torch)]
    _mtp: Option<weights::Checkpoint>,
    config: Qwen4Config,
    device: Device,
}

impl TorchQwen4 {
    /// Loads `dir` (config.json + MLX 4-bit safetensors) onto `device`.
    ///
    /// `TACHYON_TORCH_INT4=0` keeps every linear as dequantized bf16 instead
    /// of the int4 pack (4x the weight memory; for debugging).
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        #[cfg(tachyon_torch)]
        let mtp = mtp_dir();
        #[cfg(not(tachyon_torch))]
        let mtp: Option<std::path::PathBuf> = None;
        Self::load_with(dir, device, mtp.as_deref())
    }

    /// [`Self::load`] with an explicit MTP head directory (`None`: no head)
    /// instead of `TACHYON_TORCH_MTP`.
    pub fn load_with(
        dir: impl AsRef<Path>,
        device: Device,
        mtp: Option<&Path>,
    ) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let config = Qwen4Config::from_dir(dir)?;
        if config.tie_word_embeddings {
            return Err(Error::InvalidConfig(
                "tied word embeddings are not supported by the torch backend".into(),
            ));
        }
        if config.quant.bits != 4 || config.quant.mode != "affine" {
            return Err(Error::InvalidConfig(format!(
                "torch backend reads 4-bit affine checkpoints, got {:?}",
                config.quant
            )));
        }
        #[cfg(tachyon_torch)]
        {
            let int4 = std::env::var("TACHYON_TORCH_INT4").map_or(true, |v| v != "0");
            let mut cfg = bridge_config(&config, int4);
            cfg.gdn_chunk = std::env::var("TACHYON_TORCH_GDN_CHUNK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_GDN_CHUNK);
            let checkpoint = weights::Checkpoint::open(dir)?;
            let mut model = UniquePtr::null();
            check(bridge::model_new(&cfg, &device.name(), &mut model))?;
            for entry in &checkpoint.tensors {
                if weights::skipped(&entry.name) {
                    continue;
                }
                // SAFETY: `checkpoint` is stored next to `model` and dropped
                // after it, so the borrowed bytes outlive every use.
                check(unsafe {
                    bridge::model_add_tensor(
                        model.pin_mut(),
                        &entry.name,
                        &entry.dtype,
                        &entry.shape,
                        checkpoint.bytes(entry),
                    )
                })?;
            }
            let mtp = match mtp {
                Some(mtp_dir) => Some(add_mtp(&mut model, mtp_dir)?),
                None => None,
            };
            check(bridge::model_finalize(model.pin_mut()))?;
            Ok(Self {
                model,
                _checkpoint: checkpoint,
                _mtp: mtp,
                config,
                device,
            })
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (config, device, mtp);
            Err(not_linked())
        }
    }

    pub fn config(&self) -> &Qwen4Config {
        &self.config
    }

    pub fn device(&self) -> Device {
        self.device
    }

    /// The torch device string the weights live on (`cuda:0`, `cpu`, ...).
    pub fn device_name(&self) -> String {
        #[cfg(tachyon_torch)]
        {
            bridge::model_device(&self.model)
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
            bridge::model_device_bytes(&self.model)
        }
        #[cfg(not(tachyon_torch))]
        {
            0
        }
    }

    /// One line: device, torch version, int4/dense linear counts, memory.
    pub fn summary(&self) -> String {
        #[cfg(tachyon_torch)]
        {
            bridge::model_summary(&self.model)
        }
        #[cfg(not(tachyon_torch))]
        {
            String::new()
        }
    }
}

/// `TACHYON_TORCH_MTP`: the converted MTP head (`model.safetensors` and
/// `MTP.json` naming the layer slot it is stored under); unset loads none.
#[cfg(tachyon_torch)]
fn mtp_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("TACHYON_TORCH_MTP")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// Registers the head's tensors: `mtp.*` as they are, the stored layer as
/// `mtp.layer.*`.
#[cfg(tachyon_torch)]
fn add_mtp(model: &mut UniquePtr<bridge::Model>, dir: &Path) -> Result<weights::Checkpoint, Error> {
    let meta = std::fs::read_to_string(dir.join("MTP.json"))
        .map_err(|e| Error::Io(format!("{}: {e}", dir.join("MTP.json").display())))?;
    let slot = serde_json::from_str::<serde_json::Value>(&meta)
        .ok()
        .and_then(|v| v["layer"].as_u64())
        .ok_or_else(|| Error::InvalidConfig("MTP.json has no layer index".into()))?;
    let stored = format!("model.layers.{slot}.");
    let checkpoint = weights::Checkpoint::open(dir)?;
    for entry in &checkpoint.tensors {
        if entry.name.contains(".self_attn.indexer.") {
            continue;
        }
        let name = match entry.name.strip_prefix(&stored) {
            Some(rest) => format!("mtp.layer.{rest}"),
            None if entry.name.starts_with("mtp.") => entry.name.clone(),
            None => continue,
        };
        // SAFETY: `checkpoint` is returned to the caller, which keeps it next
        // to `model` and drops it after the model.
        check(unsafe {
            bridge::model_add_tensor(
                model.pin_mut(),
                &name,
                &entry.dtype,
                &entry.shape,
                checkpoint.bytes(entry),
            )
        })?;
    }
    Ok(checkpoint)
}

#[cfg(tachyon_torch)]
fn bridge_config(c: &Qwen4Config, int4: bool) -> bridge::ModelConfig {
    use tachyon_core::config::LayerType;
    bridge::ModelConfig {
        hidden: c.hidden,
        n_layers: c.n_layers,
        n_heads: c.n_heads,
        n_kv_heads: c.n_kv_heads,
        head_dim: c.head_dim,
        vocab: c.vocab,
        eps: c.eps,
        n_experts: c.n_experts,
        top_k: c.top_k,
        moe_hidden: c.moe_hidden,
        shared_hidden: c.shared_hidden,
        hc: c.hc,
        lowrank: c.lowrank,
        ple_dim: c.ple_dim,
        full_attention: c
            .layer_types
            .iter()
            .map(|t| matches!(t, LayerType::FullAttention))
            .collect(),
        rope_theta: c.rope_theta,
        rope_dim: c.rope_dim,
        lin_key_heads: c.linear.num_key_heads,
        lin_value_heads: c.linear.num_value_heads,
        lin_key_dim: c.linear.key_head_dim,
        lin_value_dim: c.linear.value_head_dim,
        lin_conv_kernel: c.linear.conv_kernel_dim,
        gate_silu: c.output_gate == OutputGate::Silu,
        group_size: c.quant.group_size,
        bits: c.quant.bits as usize,
        ple: c
            .ple
            .iter()
            .map(|p| bridge::PleSite {
                layer: p.layer,
                conv_kernel: p.conv_kernel,
                state_len: p.state_len,
                ngram_size: p.ngram.size,
                heads_per_ngram: p.ngram.heads_per_ngram,
                head_dim: p.ngram.head_dim,
                vocab_sizes: p.ngram.vocab_sizes.iter().map(|&v| v as u64).collect(),
                multipliers: p.ngram.multipliers.clone(),
                eos: p.ngram.eos,
            })
            .collect(),
        int4,
        gdn_chunk: DEFAULT_GDN_CHUNK,
    }
}

/// One sequence over a [`TorchQwen4`]: prefill resets it, decode extends it.
pub struct TorchGraph {
    #[cfg(tachyon_torch)]
    state: UniquePtr<bridge::State>,
    // Dropped after `state`, which points into the model.
    model: TorchQwen4,
    /// Drafts per pass of the speculative greedy decode (0: off).
    gamma: u32,
    spec: SpecRun,
}

/// Where a speculative greedy decode stands between `decode_token` calls.
#[derive(Default)]
struct SpecRun {
    /// Set by `prefill_token`: the sequence runs verify passes.
    active: bool,
    /// The head's drafts for the next pass.
    drafts: Vec<u32>,
    /// Tokens already decided by the last pass, not yet handed out.
    pending: std::collections::VecDeque<u32>,
    /// The token handed out last: the next call must pass it back.
    last: Option<u32>,
}

/// `TACHYON_TORCH_SPEC`: drafts per verify pass of the speculative greedy
/// decode (1 to 6; unset or 0 decodes one token per pass). Needs the MTP head
/// (`TACHYON_TORCH_MTP`) and does not change sampled decoding.
#[cfg_attr(not(tachyon_torch), allow(dead_code))]
fn spec_gamma() -> Result<u32, Error> {
    match std::env::var("TACHYON_TORCH_SPEC") {
        Ok(v) if !v.trim().is_empty() => v
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|g| *g <= 6)
            .ok_or_else(|| {
                Error::InvalidConfig(format!("TACHYON_TORCH_SPEC={v:?}: expected 0 to 6"))
            }),
        _ => Ok(0),
    }
}

impl TorchGraph {
    pub fn new(model: TorchQwen4) -> Result<Self, Error> {
        #[cfg(tachyon_torch)]
        {
            let mut state = UniquePtr::null();
            check(bridge::state_new(&model.model, &mut state))?;
            let gamma = spec_gamma()?;
            if gamma > 0 && !model.summary().contains("mtp=1") {
                return Err(Error::InvalidConfig(
                    "TACHYON_TORCH_SPEC needs the MTP head: set TACHYON_TORCH_MTP to its directory"
                        .into(),
                ));
            }
            Ok(Self {
                state,
                model,
                gamma,
                spec: SpecRun::default(),
            })
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = model;
            Err(not_linked())
        }
    }

    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        Self::new(TorchQwen4::load(dir, device)?)
    }

    /// Drafts per verify pass of the greedy decode from the next
    /// `prefill_token` on (what `TACHYON_TORCH_SPEC` sets at load; 0: off).
    pub fn set_spec_drafts(&mut self, gamma: u32) -> Result<(), Error> {
        if gamma > 6 {
            return Err(Error::InvalidConfig(format!(
                "{gamma} drafts per pass: expected 0 to 6"
            )));
        }
        if gamma > 0 && !self.has_mtp() {
            return Err(Error::InvalidConfig(
                "speculative decode needs the MTP head (TACHYON_TORCH_MTP)".into(),
            ));
        }
        self.gamma = gamma;
        self.spec = SpecRun::default();
        Ok(())
    }

    /// [`Self::load`] with an explicit MTP head directory.
    pub fn load_with(
        dir: impl AsRef<Path>,
        device: Device,
        mtp: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::new(TorchQwen4::load_with(dir, device, mtp)?)
    }

    pub fn model(&self) -> &TorchQwen4 {
        &self.model
    }

    /// Chunk length of the chunked GatedDeltaNet prefill for later calls
    /// (0: token-by-token recurrence). Extends of fewer than 8 tokens always
    /// run the recurrence.
    pub fn set_gdn_chunk(&mut self, chunk: u32) {
        #[cfg(tachyon_torch)]
        bridge::model_set_gdn_chunk(self.model.model.pin_mut(), chunk);
        #[cfg(not(tachyon_torch))]
        let _ = chunk;
    }

    /// Tokens consumed since the last reset.
    pub fn len(&self) -> usize {
        #[cfg(tachyon_torch)]
        {
            bridge::state_len(&self.state) as usize
        }
        #[cfg(not(tachyon_torch))]
        {
            0
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn reset(&mut self) {
        self.spec = SpecRun::default();
        #[cfg(tachyon_torch)]
        bridge::state_reset(self.state.pin_mut());
    }

    /// Runs `tokens` after the current ones; returns the last position's
    /// logits when `want_logits`, and its greedy token.
    pub fn extend(&mut self, tokens: &[u32], want_logits: bool) -> Result<(Vec<f32>, u32), Error> {
        #[cfg(tachyon_torch)]
        {
            let mut logits = Vec::new();
            let mut argmax = 0u32;
            check(bridge::forward(
                &self.model.model,
                self.state.pin_mut(),
                tokens,
                want_logits,
                &mut logits,
                &mut argmax,
            ))?;
            Ok((logits, argmax))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (tokens, want_logits);
            Err(not_linked())
        }
    }
}

/// The engine's decode contract; also inherent, so callers without the
/// `engine` feature drive the graph the same way.
impl TorchGraph {
    /// Resets, runs the prompt, returns the next-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        self.reset();
        Ok(self.extend(tokens, true)?.0)
    }

    /// Resets, runs the prompt, returns the greedy next token (no logits copy).
    pub fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        if self.gamma > 0 {
            let (first, drafts) = self.prefill_spec(tokens, self.gamma)?;
            self.spec = SpecRun {
                active: true,
                drafts,
                pending: Default::default(),
                last: Some(first),
            };
            return Ok(first);
        }
        self.reset();
        Ok(self.extend(tokens, false)?.1)
    }

    /// One speculative step: the pending token `cur` and the `drafts` after
    /// it run in a single pass. Returns the tokens committed, the drafts the
    /// model agreed with followed by its own next token (never empty); the
    /// state is left after the last token that was fed, so the last returned
    /// token is the next pending one.
    pub fn verify(&mut self, cur: u32, drafts: &[u32]) -> Result<Vec<u32>, Error> {
        Ok(self.verify_round(cur, drafts)?.0)
    }

    /// [`Self::verify`] plus the MTP head's drafts for the next pass (as many
    /// as `drafts`; empty without a head).
    pub fn verify_round(
        &mut self,
        cur: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("verify before prefill".into()));
        }
        #[cfg(tachyon_torch)]
        {
            let mut out = bridge::SpecOut {
                accepted: 0,
                tokens: Vec::new(),
                drafts: Vec::new(),
            };
            check(bridge::spec_verify(
                &self.model.model,
                self.state.pin_mut(),
                cur,
                drafts,
                &mut out,
            ))?;
            Ok((out.tokens, out.drafts))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (cur, drafts);
            Err(not_linked())
        }
    }

    /// Resets, runs the prompt and returns the first greedy token with
    /// `gamma` drafts after it (empty without an MTP head).
    pub fn prefill_spec(&mut self, tokens: &[u32], gamma: u32) -> Result<(u32, Vec<u32>), Error> {
        #[cfg(tachyon_torch)]
        {
            let mut out = bridge::SpecOut {
                accepted: 0,
                tokens: Vec::new(),
                drafts: Vec::new(),
            };
            check(bridge::spec_prefill(
                &self.model.model,
                self.state.pin_mut(),
                tokens,
                gamma,
                &mut out,
            ))?;
            Ok((out.tokens[0], out.drafts))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (tokens, gamma);
            Err(not_linked())
        }
    }

    /// Whether an MTP head is loaded.
    pub fn has_mtp(&self) -> bool {
        #[cfg(tachyon_torch)]
        {
            self.model.summary().contains("mtp=1")
        }
        #[cfg(not(tachyon_torch))]
        {
            false
        }
    }

    /// Consumes one token, returns the next-token logits.
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        if !self.spec.pending.is_empty() {
            return Err(Error::InvalidConfig(
                "decode with logits while a speculative pass has tokens in flight".into(),
            ));
        }
        self.spec = SpecRun::default();
        Ok(self.extend(&[token], true)?.0)
    }

    /// Consumes one token, returns its greedy successor (no logits copy). With
    /// `TACHYON_TORCH_SPEC` a pass decides several tokens at once: the later
    /// ones are handed out by the next calls without running the model.
    pub fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("decode before prefill".into()));
        }
        if !self.spec.active {
            return Ok(self.extend(&[token], false)?.1);
        }
        if self.spec.last != Some(token) {
            return Err(Error::InvalidConfig(format!(
                "speculative decode: got token {token}, handed out {:?}",
                self.spec.last
            )));
        }
        let next = match self.spec.pending.pop_front() {
            Some(next) => next,
            None => {
                let drafts = std::mem::take(&mut self.spec.drafts);
                let (committed, next) = self.verify_round(token, &drafts)?;
                self.spec.drafts = next;
                self.spec.pending.extend(&committed[1..]);
                committed[0]
            }
        };
        self.spec.last = Some(next);
        Ok(next)
    }
}

#[cfg(feature = "engine")]
impl DecodeGraph for TorchGraph {
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, Error> {
        TorchGraph::prefill(self, tokens)
    }

    fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        TorchGraph::prefill_token(self, tokens)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>, Error> {
        TorchGraph::decode(self, token)
    }

    fn decode_token(&mut self, token: u32) -> Result<u32, Error> {
        TorchGraph::decode_token(self, token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_parses() {
        assert_eq!("cpu".parse::<Device>().unwrap(), Device::Cpu);
        assert_eq!("cuda".parse::<Device>().unwrap(), Device::Cuda(0));
        assert_eq!("cuda:3".parse::<Device>().unwrap(), Device::Cuda(3));
        assert_eq!("mps".parse::<Device>().unwrap(), Device::Mps);
        assert!("tpu".parse::<Device>().is_err());
        assert_eq!(Device::Cuda(1).to_string(), "cuda:1");
    }
}
