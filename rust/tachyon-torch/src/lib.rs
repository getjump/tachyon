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
pub mod zaya;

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

/// The DFlash draft's config, tensor list and selector path (no tensor library
/// in it): the same split as `config`.
#[cfg(feature = "engine")]
pub use tachyon_model::qwen4::dflash_plan;
#[cfg(not(feature = "engine"))]
#[path = "../../tachyon-model/src/qwen4/dflash_plan.rs"]
pub mod dflash_plan;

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
pub(crate) fn not_linked() -> Error {
    Error::Torch(
        "tachyon-torch was built without libtorch; install torch and rebuild with \
         TORCH_ROOT or TACHYON_TORCH_PYTHON set"
            .into(),
    )
}

#[cfg(tachyon_torch)]
pub(crate) fn check(status: bridge::Status) -> Result<(), Error> {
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
    #[cfg(tachyon_torch)]
    _dflash: Option<weights::Checkpoint>,
    config: Qwen4Config,
    /// The DFlash draft's config when one is loaded (`TACHYON_TORCH_DFLASH`).
    dflash: Option<dflash_plan::DflashConfig>,
    device: Device,
}

impl TorchQwen4 {
    /// Loads `dir` (config.json + MLX 4-bit safetensors) onto `device`.
    ///
    /// `TACHYON_TORCH_INT4=0` keeps every linear as dequantized bf16 instead
    /// of the int4 pack (4x the weight memory; for debugging).
    pub fn load(dir: impl AsRef<Path>, device: Device) -> Result<Self, Error> {
        #[cfg(tachyon_torch)]
        let (mtp, dflash) = (mtp_dir(), dflash_dir());
        #[cfg(not(tachyon_torch))]
        let (mtp, dflash): (Option<std::path::PathBuf>, Option<std::path::PathBuf>) = (None, None);
        Self::load_all(dir, device, mtp.as_deref(), dflash.as_deref())
    }

    /// [`Self::load`] with an explicit MTP head directory (`None`: no head)
    /// instead of `TACHYON_TORCH_MTP`, and no DFlash draft.
    pub fn load_with(
        dir: impl AsRef<Path>,
        device: Device,
        mtp: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::load_all(dir, device, mtp, None)
    }

    /// [`Self::load_with`] and a DFlash 2 block draft from `dflash` (a
    /// checkpoint directory with `config.json`). A draft and an MTP head
    /// cannot both be loaded.
    pub fn load_all(
        dir: impl AsRef<Path>,
        device: Device,
        mtp: Option<&Path>,
        dflash: Option<&Path>,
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
        if mtp.is_some() && dflash.is_some() {
            return Err(Error::InvalidConfig(
                "an MTP head and a DFlash draft cannot both be loaded".into(),
            ));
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
            let (dflash_ckpt, dflash_cfg) = match dflash {
                Some(dir) => {
                    let (c, cfg) = add_dflash(&mut model, dir, &config)?;
                    (Some(c), Some(cfg))
                }
                None => (None, None),
            };
            check(bridge::model_finalize(model.pin_mut()))?;
            Ok(Self {
                model,
                _checkpoint: checkpoint,
                _mtp: mtp,
                _dflash: dflash_ckpt,
                config,
                dflash: dflash_cfg,
                device,
            })
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (config, device, mtp, dflash);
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

/// `TACHYON_TORCH_DFLASH`: a DFlash 2 block draft directory (`config.json` and
/// `model.safetensors`); unset loads none. Speculative decode then runs a
/// block of the draft's width per verify pass.
#[cfg(tachyon_torch)]
fn dflash_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("TACHYON_TORCH_DFLASH")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// Checks the draft against its target, registers its tensors as `dflash.*`
/// and hands the shape to the bridge.
#[cfg(tachyon_torch)]
fn add_dflash(
    model: &mut UniquePtr<bridge::Model>,
    dir: &Path,
    target: &Qwen4Config,
) -> Result<(weights::Checkpoint, dflash_plan::DflashConfig), Error> {
    let cfg = dflash_plan::DflashConfig::from_dir(dir, target)?;
    let checkpoint = weights::Checkpoint::open(dir)?;
    let expected = dflash_plan::expected_tensors(&cfg, target.vocab);
    for (name, shape) in &expected {
        let entry = checkpoint
            .tensors
            .iter()
            .find(|e| &e.name == name)
            .ok_or_else(|| Error::InvalidConfig(format!("DFlash draft: missing tensor {name}")))?;
        let want: Vec<i64> = shape.iter().map(|&v| v as i64).collect();
        if entry.shape != want || entry.dtype != "BF16" {
            return Err(Error::InvalidConfig(format!(
                "DFlash draft: {name} is {} {:?}, expected BF16 {want:?}",
                entry.dtype, entry.shape
            )));
        }
    }
    if checkpoint.tensors.len() != expected.len() {
        return Err(Error::InvalidConfig(format!(
            "DFlash draft: {} tensors, expected {}",
            checkpoint.tensors.len(),
            expected.len()
        )));
    }
    if cfg.output_multiplier != 1.0 {
        return Err(Error::InvalidConfig(
            "DFlash draft: output_multiplier other than 1 is not supported".into(),
        ));
    }
    let Some(window) = cfg.window else {
        return Err(Error::InvalidConfig(
            "DFlash draft: the torch backend needs a sliding window".into(),
        ));
    };
    for entry in &checkpoint.tensors {
        let name = format!("dflash.{}", entry.name);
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
    check(bridge::model_set_dflash(
        model.pin_mut(),
        &bridge::DflashCfg {
            layers: cfg.layers,
            heads: cfg.heads,
            kv_heads: cfg.kv_heads,
            head_dim: cfg.head_dim,
            intermediate: cfg.intermediate,
            eps: cfg.eps,
            rope_theta: cfg.rope_theta,
            block: cfg.block,
            window,
            causal: cfg.causal,
            conv_taps: cfg.conv_taps,
            conv_group: cfg.conv_group,
            selector_rank: cfg.selector_rank,
            top_k: cfg.top_k,
            mask_token: cfg.mask_token,
            capture: cfg.capture_layers(),
        },
    ))?;
    Ok((checkpoint, cfg))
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

/// What a pass leaves for the next one: the drafts to verify and, with a
/// DFlash draft, where they come from.
#[derive(Clone, Debug, Default)]
pub struct DflashBlock {
    /// Top-k candidate ids per proposal slot, `[slots][top_k]`.
    pub candidates: Vec<u32>,
    /// Transition scores `[slots][top_k (previous pick)][top_k]`.
    pub scores: Vec<f32>,
    /// The drafts of the next pass (the path through the scores, or the MTP head's).
    pub drafts: Vec<u32>,
}

#[cfg(tachyon_torch)]
fn new_spec_out() -> bridge::SpecOut {
    bridge::SpecOut {
        accepted: 0,
        tokens: Vec::new(),
        drafts: Vec::new(),
        cands: Vec::new(),
        scores: Vec::new(),
    }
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
/// (`TACHYON_TORCH_MTP`) and does not change sampled decoding. With a DFlash
/// draft (`TACHYON_TORCH_DFLASH`) a pass takes up to the draft's block
/// (`block - 1` drafts): unset means the whole block, `n` the first `n` of it
/// (a larger value the whole block), 0 turns it off.
#[cfg_attr(not(tachyon_torch), allow(dead_code))]
fn spec_gamma(dflash_block: Option<usize>) -> Result<u32, Error> {
    let env = std::env::var("TACHYON_TORCH_SPEC").ok();
    let env = env.as_deref().map(str::trim).filter(|v| !v.is_empty());
    if let Some(block) = dflash_block {
        let width = (block - 1) as u32;
        return match env {
            None => Ok(width),
            Some(v) => v.parse::<u32>().map(|g| g.min(width)).map_err(|_| {
                Error::InvalidConfig(format!("TACHYON_TORCH_SPEC={v:?}: expected a number"))
            }),
        };
    }
    match env {
        Some(v) => v.parse::<u32>().ok().filter(|g| *g <= 6).ok_or_else(|| {
            Error::InvalidConfig(format!("TACHYON_TORCH_SPEC={v:?}: expected 0 to 6"))
        }),
        None => Ok(0),
    }
}

impl TorchGraph {
    pub fn new(model: TorchQwen4) -> Result<Self, Error> {
        #[cfg(tachyon_torch)]
        {
            let mut state = UniquePtr::null();
            check(bridge::state_new(&model.model, &mut state))?;
            let gamma = spec_gamma(model.dflash.as_ref().map(|c| c.block))?;
            if gamma > 0 && !model.summary().contains("mtp=1") && model.dflash.is_none() {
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
        if let Some(c) = &self.model.dflash {
            self.gamma = gamma.min((c.block - 1) as u32);
            self.spec = SpecRun::default();
            return Ok(());
        }
        if gamma > 6 {
            return Err(Error::InvalidConfig(format!(
                "{gamma} drafts per pass: expected 0 to 6"
            )));
        }
        if gamma > 0 && !self.has_mtp() {
            return Err(Error::InvalidConfig(
                "speculative decode needs the MTP head (TACHYON_TORCH_MTP) or a DFlash draft"
                    .into(),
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

    /// [`Self::load_with`] and a DFlash 2 block draft (`TACHYON_TORCH_SPEC` then
    /// defaults to a full block per pass).
    pub fn load_all(
        dir: impl AsRef<Path>,
        device: Device,
        mtp: Option<&Path>,
        dflash: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::new(TorchQwen4::load_all(dir, device, mtp, dflash)?)
    }

    pub fn model(&self) -> &TorchQwen4 {
        &self.model
    }

    /// Chunk length of the chunked GatedDeltaNet prefill for later calls
    /// (0: token-by-token recurrence). Extends of fewer than 8 tokens always
    /// run the recurrence.
    pub fn set_gdn_chunk(&mut self, chunk: u32) {
        #[cfg(tachyon_torch)]
        {
            if let Err(e) = check(bridge::model_set_gdn_chunk(
                self.model.model.pin_mut(),
                chunk,
            )) {
                eprintln!("tachyon-torch: set_gdn_chunk: {e}");
            }
        }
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

    /// Resets the sequence. A failure leaves the state poisoned, so the next
    /// forward or verify reports it.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.spec = SpecRun::default();
        #[cfg(tachyon_torch)]
        check(bridge::state_reset(self.state.pin_mut()))?;
        Ok(())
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
        self.reset()?;
        Ok(self.extend(tokens, true)?.0)
    }

    /// Resets, runs the prompt, returns the greedy next token (no logits copy).
    pub fn prefill_token(&mut self, tokens: &[u32]) -> Result<u32, Error> {
        if self.gamma > 0 {
            let (first, mut drafts) = self.prefill_spec(tokens, self.gamma)?;
            drafts.truncate(self.gamma as usize);
            self.spec = SpecRun {
                active: true,
                drafts,
                pending: Default::default(),
                last: Some(first),
            };
            return Ok(first);
        }
        self.reset()?;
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

    /// [`Self::verify`] plus the next pass's drafts: the MTP head's, or the
    /// DFlash draft's block (as many as `drafts`; empty without either).
    pub fn verify_round(
        &mut self,
        cur: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>), Error> {
        let (tokens, block) = self.verify_dflash(cur, drafts)?;
        Ok((tokens, block.drafts))
    }

    /// One verify pass with the DFlash draft: the committed tokens and the
    /// next block (for the MTP head or no draft: its drafts only).
    pub fn verify_dflash(
        &mut self,
        cur: u32,
        drafts: &[u32],
    ) -> Result<(Vec<u32>, DflashBlock), Error> {
        if self.is_empty() {
            return Err(Error::InvalidConfig("verify before prefill".into()));
        }
        #[cfg(tachyon_torch)]
        {
            let mut out = new_spec_out();
            check(bridge::spec_verify(
                &self.model.model,
                self.state.pin_mut(),
                cur,
                drafts,
                &mut out,
            ))?;
            let block = self.block_of(&mut out);
            Ok((out.tokens, block))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (cur, drafts);
            Err(not_linked())
        }
    }

    /// Resets, runs the prompt and returns the first greedy token with
    /// `gamma` drafts after it (empty without an MTP head or a DFlash draft;
    /// the draft always proposes its whole block).
    pub fn prefill_spec(&mut self, tokens: &[u32], gamma: u32) -> Result<(u32, Vec<u32>), Error> {
        let (first, block) = self.prefill_dflash(tokens, gamma)?;
        Ok((first, block.drafts))
    }

    /// [`Self::prefill_spec`] keeping the DFlash block's candidates and scores.
    pub fn prefill_dflash(
        &mut self,
        tokens: &[u32],
        gamma: u32,
    ) -> Result<(u32, DflashBlock), Error> {
        #[cfg(tachyon_torch)]
        {
            let mut out = new_spec_out();
            check(bridge::spec_prefill(
                &self.model.model,
                self.state.pin_mut(),
                tokens,
                gamma,
                &mut out,
            ))?;
            let block = self.block_of(&mut out);
            Ok((out.tokens[0], block))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (tokens, gamma);
            Err(not_linked())
        }
    }

    /// The next pass's drafts and, with a DFlash draft, its candidates and scores.
    #[cfg(tachyon_torch)]
    fn block_of(&self, out: &mut bridge::SpecOut) -> DflashBlock {
        let drafts = self
            .dflash_drafts(out)
            .unwrap_or_else(|| std::mem::take(&mut out.drafts));
        DflashBlock {
            candidates: std::mem::take(&mut out.cands),
            scores: std::mem::take(&mut out.scores),
            drafts,
        }
    }

    /// The block the DFlash draft proposed after the pass `out` ran: the
    /// greedy walk through its transition scores, as on MLX; `None` without a
    /// draft.
    #[cfg(tachyon_torch)]
    fn dflash_drafts(&self, out: &bridge::SpecOut) -> Option<Vec<u32>> {
        let cfg = self.model.dflash.as_ref()?;
        let (slots, k) = (cfg.block - 1, cfg.top_k);
        let picks = dflash_plan::walk_path(&out.scores, slots, k);
        Some(
            picks
                .iter()
                .enumerate()
                .map(|(e, &p)| out.cands[e * k + p])
                .collect(),
        )
    }

    /// Test hook: the draft's block for `anchor` over the context rows `aux`
    /// (`rows` x taps x hidden values), as if they were the target's mixer
    /// inputs of positions `0 .. rows`. Resets the sequence.
    #[doc(hidden)]
    pub fn draft_probe(
        &mut self,
        aux: &[f32],
        rows: u32,
        anchor: u32,
    ) -> Result<DflashBlock, Error> {
        self.spec = SpecRun::default();
        #[cfg(tachyon_torch)]
        {
            let mut out = new_spec_out();
            check(bridge::draft_probe(
                &self.model.model,
                self.state.pin_mut(),
                aux,
                rows,
                anchor,
                &mut out,
            ))?;
            Ok(self.block_of(&mut out))
        }
        #[cfg(not(tachyon_torch))]
        {
            let _ = (aux, rows, anchor);
            Err(not_linked())
        }
    }

    /// Whether a DFlash draft is loaded.
    pub fn has_dflash(&self) -> bool {
        self.model.dflash.is_some()
    }

    /// Drafts per pass of the loaded DFlash draft (its block less the anchor).
    pub fn dflash_width(&self) -> Option<usize> {
        self.model.dflash.as_ref().map(|c| c.block - 1)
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
                // A block draft proposes its whole width; the pass takes `gamma`.
                self.spec.drafts.truncate(self.gamma as usize);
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
