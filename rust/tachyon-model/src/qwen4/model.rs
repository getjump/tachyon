//! The Qwen4 model: embedding, 40 decoder layers, the final hyper-connection
//! mixer (no final norm) and the LM head.
//!
//! [`Model::forward`] is the `cache = None` prefill slice;
//! [`Model::forward_cached`] continues the [`Cache`] that class fills (KV,
//! GDN conv/recurrent state, PLE short-conv state and n-gram history). Past the
//! indexer's key budget the reference switches to sparse (picked-key)
//! attention: the cached paths run it (`super::qsa`) when every full-attention
//! layer has its indexer and `TACHYON_QSA` is not `0`; otherwise, and on the
//! `cache = None` path, they refuse those lengths instead of silently
//! computing dense attention (`TACHYON_DENSE_LONG` lifts that).

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ops::Range;
use std::path::Path;
use std::rc::Rc;

use tachyon_core::Error;
use tachyon_mlx::MlxArray;

use crate::load::{SanitizeOptions, load_dir, sanitize};

use super::budget::{self, BudgetRequest, Plan};
use super::cache::Cache;
use super::cache::LayerCache;
use super::config::Qwen4Config;
use super::fused::mixer_supported;
use super::layers::{DecoderLayer, GatedResidual, HyperState, Mixer, MoeStep, StepToken};
use super::moe::MoeConfig;
use super::moe_cache::{CacheStats, ExpertCache};
use super::ops::{reshape, tile_last};
use super::weights::{Loader, QuantEmbedding, QuantLinear, i32_array};

pub struct Model {
    pub cfg: Qwen4Config,
    pub(crate) embed: QuantEmbedding,
    pub(crate) layers: Vec<DecoderLayer>,
    pub(crate) mixer: GatedResidual,
    pub(crate) lm_head: Option<QuantLinear>,
    /// Decode and prefill run the fused kernels and the short-tile qmm
    /// (`TACHYON_FUSED=0` keeps the op-by-op path).
    pub(crate) fused: bool,
    /// `TACHYON_MEM_BUDGET`: the routed experts live here, not in the layers.
    pub(crate) moe_cache: Option<Rc<RefCell<ExpertCache>>>,
    /// `TACHYON_MEM_BUDGET`: the request and how it was split.
    pub(crate) fat_free: Option<(BudgetRequest, Plan)>,
}

impl Model {
    /// Load `/path/to/checkpoint`: the header-only store, the logical weight
    /// map, then every tensor uploaded once.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self, Error> {
        Self::load_dir_env_cache(
            dir.as_ref(),
            env_ablation().as_deref(),
            env_lora().as_deref(),
        )
    }

    /// [`Self::load_dir`] with the routed-expert hot-set cache forced on or
    /// off (the bench uses this to compare the resident and cached model in
    /// one process).
    /// `TACHYON_MEM_BUDGET` applies only when the cache is on.
    pub fn load_dir_with_moe_cache(dir: impl AsRef<Path>, enabled: bool) -> Result<Self, Error> {
        let budget = if enabled {
            budget::request_from_env()?
        } else {
            None
        };
        Self::load_dir_impl(
            dir.as_ref(),
            enabled,
            budget,
            env_ablation().as_deref(),
            env_lora().as_deref(),
            None,
        )
    }

    /// Load only the decoder layers `span` (global indices) plus the
    /// embedding, the final mixer and the LM head: one stage of a model split
    /// across processes. The expert cache, `TACHYON_MEM_BUDGET`, the ANE
    /// prefill and the ablation sidecar are whole-model features and are
    /// refused for a partial span.
    pub fn load_dir_span(dir: impl AsRef<Path>, span: Range<usize>) -> Result<Self, Error> {
        let dir = dir.as_ref();
        let cfg = Qwen4Config::from_dir(dir)?;
        if span.start >= span.end || span.end > cfg.n_layers {
            return Err(Error::InvalidConfig(format!(
                "layer span {}..{} is not inside 0..{}",
                span.start, span.end, cfg.n_layers
            )));
        }
        if span != (0..cfg.n_layers) {
            let refused = [
                ("TACHYON_MEM_BUDGET", budget::request_from_env()?.is_some()),
                ("TACHYON_ANE_PREFILL", super::ane::flag_from_env()),
                ("TACHYON_ABLATION", env_ablation().is_some()),
                ("TACHYON_LORA", env_lora().is_some()),
            ];
            if let Some((name, _)) = refused.iter().find(|(_, on)| *on) {
                return Err(Error::InvalidConfig(format!(
                    "{name} needs the whole model; unset it to load layers {}..{}",
                    span.start, span.end
                )));
            }
        }
        Self::load_dir_impl(dir, false, None, None, None, Some(span))
    }

    /// [`Self::load_dir`] with an explicit abliteration sidecar; `None` also
    /// ignores `TACHYON_ABLATION`, which is what the trainer wants. The expert
    /// cache and `TACHYON_MEM_BUDGET` still come from the environment.
    pub fn load_dir_with_ablation(
        dir: impl AsRef<Path>,
        ablation: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::load_dir_env_cache(dir.as_ref(), ablation, None)
    }

    /// [`Self::load_dir_with_ablation`] with an explicit LoRA adapter
    /// directory. `None` ignores `TACHYON_LORA`; the engine resolves the
    /// environment itself so `--lora` and the variable share one path.
    pub fn load_dir_with_ablation_and_lora(
        dir: impl AsRef<Path>,
        ablation: Option<&Path>,
        lora: Option<&Path>,
    ) -> Result<Self, Error> {
        Self::load_dir_env_cache(dir.as_ref(), ablation, lora)
    }

    /// `TACHYON_MEM_BUDGET` implies the expert cache.
    fn load_dir_env_cache(
        dir: &Path,
        ablation: Option<&Path>,
        lora: Option<&Path>,
    ) -> Result<Self, Error> {
        let budget = budget::request_from_env()?;
        let cached = budget.is_some();
        Self::load_dir_impl(dir, cached, budget, ablation, lora, None)
    }

    fn load_dir_impl(
        dir: &Path,
        moe_cache: bool,
        budget: Option<BudgetRequest>,
        ablation: Option<&Path>,
        lora: Option<&Path>,
        span: Option<Range<usize>>,
    ) -> Result<Self, Error> {
        let cfg = Qwen4Config::from_dir(dir)?;
        let span = span.unwrap_or(0..cfg.n_layers);
        if lora.is_some() && moe_cache {
            return Err(Error::InvalidConfig(
                "TACHYON_LORA needs the resident routed experts; unset TACHYON_MEM_BUDGET".into(),
            ));
        }
        let lora = match lora {
            Some(path) => {
                let lora = Rc::new(super::lora::Lora::open(path, cfg.n_experts)?);
                eprintln!(
                    "tachyon: lora: merged {} modules from {}",
                    lora.len(),
                    path.display()
                );
                Some(lora)
            }
            None => None,
        };
        // A sidecar measured on another checkpoint fails before the weights load.
        if let Some(path) = ablation {
            super::ablation::Ablation::check_file(path, dir)?;
        }
        let store = load_dir(dir).map_err(|e| Error::Io(format!("checkpoint: {e}")))?;
        let map = sanitize(&store, &SanitizeOptions::default())
            .map_err(|e| Error::Io(format!("sanitize: {e}")))?;
        let moe_cache = if moe_cache {
            Some(Rc::new(RefCell::new(ExpertCache::from_store(
                &store, &map, &cfg,
            )?)))
        } else {
            None
        };
        let l = Loader::new(&store, &map)
            .with_moe_cache(moe_cache.clone())
            .with_lora(lora);

        let embed = l.embedding("model.embed_tokens", &cfg.quant)?;
        let mut layers = Vec::with_capacity(span.len());
        for index in span {
            layers.push(DecoderLayer::load(&l, index, &cfg)?);
        }
        if let Some(cache) = &moe_cache {
            let routers = layers.iter().map(|l| l.mlp.gate_t.clone()).collect();
            cache.borrow_mut().set_lookahead(routers, cfg.top_k);
        }
        let mixer = GatedResidual::load(&l, "model.hyper_connection_mixer", &cfg, false)?;
        let lm_head = if cfg.tie_word_embeddings {
            None
        } else {
            Some(l.linear("lm_head", &cfg.quant)?)
        };
        // Pay the one-time Metal JIT at load, not on the first request.
        super::gdn::with_shared(|_| Ok(()))?;
        let fused = super::fused::enabled()
            && layers.iter().all(DecoderLayer::fused_supported)
            && mixer_supported(&mixer);
        if fused {
            super::fused::with_shared(|_| Ok(()))?;
            super::qmm::warm();
            super::moe_qmm::warm();
        }
        let mut model = Self {
            cfg,
            embed,
            layers,
            mixer,
            lm_head,
            fused,
            moe_cache,
            fat_free: None,
        };
        // `TACHYON_ANE_PREFILL=1`: load and check every Core ML model now; a failure is a failed load, never a GPU fallback.
        if super::ane::flag_from_env() {
            let info = model.attach_ane(dir)?;
            eprintln!(
                "tachyon: ANE prefill on: {} models for S={:?} at {}% GPU share from {} (load {:.1} s, GPU check {:.1} s, worst rel rms {:.2e})",
                info.models,
                info.s,
                info.ratio_pct,
                info.dir.display(),
                info.load_ms / 1e3,
                info.check_ms / 1e3,
                info.check_rel_rms
            );
        }
        // Before the warm-up: the compiled graph must already carry the
        // projection, or the first request pays for it.
        if let Some(path) = ablation {
            model.set_ablation_from_file(path)?;
        }
        // Compile the 34-token prefill graph at load; first-request TTFT should
        // not pay Metal JIT for quantized matmuls, attention or GDN. The cache
        // path skips this: it would pread a large part of the expert cache
        // before the first real request.
        if model.moe_cache.is_none() {
            let mut warm = model.new_cache();
            let logits = model.forward_cached(&mut warm, &[0u32; 34])?;
            tachyon_mlx::eval(&[logits])?;
        }
        if let Some(request) = budget {
            model.fit_budget(request)?;
        }
        // A draft model or MTP head is loaded next and refits the budget,
        // which can shrink every layer's share: the engine warms after that
        // refit, so the load neither reads experts the refit drops nor holds
        // them beside the draft's weights.
        if !drafter_from_env() {
            model.warm_experts()?;
        }
        Ok(model)
    }

    /// Fill the expert cache at load (`TACHYON_MOE_WARM`, on unless `0`):
    /// every expert of each layer whose share holds them all. Those layers
    /// never miss, so a budget that fits the whole expert set decodes at the
    /// resident path's speed from the first request instead of reading
    /// experts from disk while it answers. Returns the layers warmed.
    pub fn warm_experts(&self) -> Result<usize, Error> {
        let Some(cache) = &self.moe_cache else {
            return Ok(0);
        };
        if std::env::var("TACHYON_MOE_WARM").is_ok_and(|v| v == "0") {
            return Ok(0);
        }
        let t = std::time::Instant::now();
        let warmed = cache.borrow_mut().warm()?;
        if warmed > 0 {
            eprintln!(
                "tachyon: expert cache warmed {warmed} of {} layers in {:.1} s (TACHYON_MOE_WARM=0 skips this)",
                self.layers.len(),
                t.elapsed().as_secs_f64()
            );
        }
        Ok(warmed)
    }

    /// Split a memory budget over this model (fat-free mode) and apply it:
    /// expert-cache size and side mode, prefetch cap, MLX cache limit and the
    /// fail-closed guard. Measures the dense weights as MLX's active bytes,
    /// so call it right after the load (and again after loading an MTP head,
    /// see [`Self::refit_budget`]), before any request allocates state.
    pub fn fit_budget(&mut self, request: BudgetRequest) -> Result<Plan, Error> {
        let cache = self
            .moe_cache
            .clone()
            .ok_or_else(|| Error::InvalidConfig("a memory budget needs the expert cache".into()))?;
        tachyon_mlx::memory_clear_cache();
        let held = cache.borrow().used_bytes();
        let mem = tachyon_mlx::memory();
        let dense = mem.active.saturating_sub(held);
        let host =
            budget::process_footprint().map_or(0, |f| f.saturating_sub(mem.active + mem.cache));
        let context_cap =
            budget::context_cap(self.cfg.indexer_budget, dense_long_cap(), self.qsa_active());
        let sizes =
            budget::sizes_from_model(&self.cfg, cache.borrow().layout(), dense, context_cap, host)?;
        let plan = budget::plan(&request, &sizes)?;
        {
            let mut c = cache.borrow_mut();
            c.set_side_mode(plan.side_mode);
            c.set_budget(plan.experts)?;
            c.set_prefetch_cap(plan.prefetch / 2);
            c.set_guard(Some(plan.guard()));
        }
        tachyon_mlx::memory_set_cache_limit(plan.mlx_cache);
        eprintln!("tachyon: fat-free {}", plan.summary());
        for warning in plan.warnings(tachyon_mlx::recommended_working_set()) {
            eprintln!("tachyon: fat-free warning: {warning}");
        }
        self.fat_free = Some((request, plan.clone()));
        Ok(plan)
    }

    /// Re-measure and re-split the budget after more weights were loaded
    /// (an MTP head). `None` outside fat-free mode.
    pub fn refit_budget(&mut self) -> Result<Option<Plan>, Error> {
        match self.fat_free.take() {
            Some((request, _)) => self.fit_budget(request).map(Some),
            None => Ok(None),
        }
    }

    /// The fat-free split, when `TACHYON_MEM_BUDGET` is set.
    pub fn fat_free_plan(&self) -> Option<&Plan> {
        self.fat_free.as_ref().map(|(_, plan)| plan)
    }

    /// Lookups, hit rate, resident/budget bytes and pread bytes of the expert
    /// cache, if this model was loaded with one.
    pub fn moe_cache_stats(&self) -> Option<CacheStats> {
        self.moe_cache.as_ref().map(|c| c.borrow().stats())
    }

    /// Zero the cache counters (the resident records stay).
    pub fn reset_moe_cache_stats(&self) {
        if let Some(cache) = &self.moe_cache {
            cache.borrow_mut().reset_stats();
        }
    }

    /// Drop every resident expert record; the next lookup starts cold.
    pub fn clear_moe_cache(&self) {
        if let Some(cache) = &self.moe_cache {
            cache.borrow_mut().clear();
        }
    }

    pub fn moe_cache_budget(&self) -> Option<usize> {
        self.moe_cache.as_ref().map(|c| c.borrow().budget_bytes())
    }

    /// Apply routing flags to every layer; [`MoeConfig::default`] is the
    /// bit-exact parity path.
    pub fn set_moe_config(&mut self, cfg: MoeConfig) {
        for layer in &mut self.layers {
            layer.mlp.cfg = cfg;
        }
    }

    /// Route to `top_k` experts in every layer. The fused decode kernel has
    /// top-8 baked in, so any other value disables it for the layer and runs
    /// the op-by-op MoE path; `set_top_k(8)` restores the fused path where the
    /// block supports it.
    pub fn set_top_k(&mut self, top_k: usize) -> Result<(), Error> {
        if top_k == 0 {
            return Err(Error::InvalidConfig("top_k must be >= 1".into()));
        }
        for layer in &mut self.layers {
            layer.mlp.top_k = top_k;
            layer.mlp_fused = super::fused::moe_supported(&layer.mlp);
        }
        Ok(())
    }

    /// Requantize every quantized linear in place at `(group_size, bits)`:
    /// dequantize the current packing (the checkpoint's 4-bit), widen to
    /// bf16 and quantize affine again — a double quantization, 4-bit ->
    /// bf16 -> the new packing, not a fresh cut from a bf16 checkpoint.
    ///
    /// One linear is re-packed and evaluated at a time, so the transient is
    /// a single weight matrix, not the whole model. The visited set is every
    /// quantized *linear*: the per-layer and final hyper-connection mixers,
    /// the attention or GDN projections, the PLE `key_proj`/`value_proj`,
    /// the routed experts, the shared expert and `lm_head` when it is not
    /// tied. The quantized embedding (and the tied `lm_head` with it) and
    /// the PLE n-gram tables are not linear layers and keep their
    /// checkpoint packing. Keep this inventory in sync with
    /// [`Self::quant_linear_bytes`].
    ///
    /// The fused kernels are disabled afterwards (`mlp_fused = false`,
    /// `fused = false`): they were built for the 4-bit layout, so the
    /// re-packed model runs the op-by-op path (the short-tile qmm already
    /// falls back to MLX's `qmm` by itself for any non-4-bit packing).
    pub fn requantize(&mut self, group_size: i32, bits: i32) -> Result<(), Error> {
        self.requantize_mixed(group_size, bits, bits, &[])
    }

    /// [`Self::requantize`] with a per-layer bit map: layers in `keep_layers`
    /// are re-packed at `keep_bits`, every other layer at `bits`, and the
    /// final mixer plus `lm_head` always at `keep_bits` (the last layers and
    /// the head move the most logits, so a mixed map keeps them wider).
    /// An empty `keep_layers` is exactly [`Self::requantize`].
    ///
    /// A double quantization from the checkpoint's 4-bit packing, like
    /// [`Self::requantize`]; the fused kernels are disabled afterwards.
    pub fn requantize_mixed(
        &mut self,
        group_size: i32,
        bits: i32,
        keep_bits: i32,
        keep_layers: &[usize],
    ) -> Result<(), Error> {
        if self.moe_cache.is_some() {
            return Err(Error::InvalidConfig(
                "requantize is not supported with the expert cache: the routed experts \
                 are not resident (unset TACHYON_MEM_BUDGET)"
                    .into(),
            ));
        }
        // The ANE models were built from the 4-bit weights.
        self.detach_ane();
        for (index, layer) in self.layers.iter_mut().enumerate() {
            let b = if keep_layers.contains(&index) {
                keep_bits
            } else {
                bits
            };
            requant_linear(&mut layer.attn_hyper.down, group_size, b)?;
            requant_linear(&mut layer.attn_hyper.up, group_size, b)?;
            requant_linear(&mut layer.mlp_hyper.down, group_size, b)?;
            requant_linear(&mut layer.mlp_hyper.up, group_size, b)?;
            match &mut layer.mixer {
                Mixer::Full(attn) => {
                    requant_linear(&mut attn.q_proj, group_size, b)?;
                    requant_linear(&mut attn.k_proj, group_size, b)?;
                    requant_linear(&mut attn.v_proj, group_size, b)?;
                    requant_linear(&mut attn.o_proj, group_size, b)?;
                }
                Mixer::Linear(gdn) => {
                    requant_linear(&mut gdn.in_proj_qkv, group_size, b)?;
                    requant_linear(&mut gdn.in_proj_z, group_size, b)?;
                    requant_linear(&mut gdn.in_proj_b, group_size, b)?;
                    requant_linear(&mut gdn.in_proj_a, group_size, b)?;
                    requant_linear(&mut gdn.out_proj, group_size, b)?;
                }
            }
            if let Some(ple) = &mut layer.ple {
                requant_linear(&mut ple.key_proj, group_size, b)?;
                requant_linear(&mut ple.value_proj, group_size, b)?;
            }
            requant_linear(&mut layer.mlp.switch.gate.w, group_size, b)?;
            requant_linear(&mut layer.mlp.switch.up.w, group_size, b)?;
            requant_linear(&mut layer.mlp.switch.down.w, group_size, b)?;
            // Any lazily fused gate/up copy was built from the old packing.
            layer.mlp.switch.fused.take();
            requant_linear(&mut layer.mlp.shared.gate, group_size, b)?;
            requant_linear(&mut layer.mlp.shared.up, group_size, b)?;
            requant_linear(&mut layer.mlp.shared.down, group_size, b)?;
            requant_linear(&mut layer.mlp.shared_gate, group_size, b)?;
            layer.mlp_fused = false;
        }
        requant_linear(&mut self.mixer.down, group_size, keep_bits)?;
        requant_linear(&mut self.mixer.up, group_size, keep_bits)?;
        if let Some(head) = &mut self.lm_head {
            requant_linear(head, group_size, keep_bits)?;
        }
        self.fused = false;
        Ok(())
    }

    /// Packed bytes of the quantized linears [`Self::requantize`] re-packs —
    /// measured from the resident arrays (`weight` + `scales` + `biases`),
    /// not estimated from `bits`. Keep this inventory in sync with
    /// [`Self::requantize`].
    pub fn quant_linear_bytes(&self) -> Result<u64, Error> {
        let mut total = 0u64;
        for layer in &self.layers {
            total += layer.attn_hyper.down.packed_bytes()?;
            total += layer.attn_hyper.up.packed_bytes()?;
            total += layer.mlp_hyper.down.packed_bytes()?;
            total += layer.mlp_hyper.up.packed_bytes()?;
            match &layer.mixer {
                Mixer::Full(attn) => {
                    total += attn.q_proj.packed_bytes()?;
                    total += attn.k_proj.packed_bytes()?;
                    total += attn.v_proj.packed_bytes()?;
                    total += attn.o_proj.packed_bytes()?;
                }
                Mixer::Linear(gdn) => {
                    total += gdn.in_proj_qkv.packed_bytes()?;
                    total += gdn.in_proj_z.packed_bytes()?;
                    total += gdn.in_proj_b.packed_bytes()?;
                    total += gdn.in_proj_a.packed_bytes()?;
                    total += gdn.out_proj.packed_bytes()?;
                }
            }
            if let Some(ple) = &layer.ple {
                total += ple.key_proj.packed_bytes()?;
                total += ple.value_proj.packed_bytes()?;
            }
            total += layer.mlp.switch.gate.w.packed_bytes()?;
            total += layer.mlp.switch.up.w.packed_bytes()?;
            total += layer.mlp.switch.down.w.packed_bytes()?;
            total += layer.mlp.shared.gate.packed_bytes()?;
            total += layer.mlp.shared.up.packed_bytes()?;
            total += layer.mlp.shared.down.packed_bytes()?;
            total += layer.mlp.shared_gate.packed_bytes()?;
        }
        total += self.mixer.down.packed_bytes()?;
        total += self.mixer.up.packed_bytes()?;
        if let Some(head) = &self.lm_head {
            total += head.packed_bytes()?;
        }
        Ok(total)
    }

    /// Embedding plus the hyper-connection tiling, before layer 0.
    pub fn embed_input(&self, ids: &[u32]) -> Result<MlxArray, Error> {
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let ids_arr = i32_array(&[1, ids.len()], &host)?;
        let h = self.embed.forward(&ids_arr)?;
        tile_last(&h, 1, ids.len(), self.cfg.hidden, self.cfg.hc)
    }
    /// Run only the layer's mixer on a captured input; parity debugging.
    pub fn mixer_output(
        &self,
        index: usize,
        x: &MlxArray,
        b: usize,
        s: usize,
    ) -> Result<MlxArray, Error> {
        let layer = self
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidConfig(format!("no layer {index}")))?;
        layer.mixer_output(x, b, s)
    }

    /// Run only the layer's MoE block on a captured input; parity debugging.
    pub fn mlp_output(
        &self,
        index: usize,
        x: &MlxArray,
        b: usize,
        s: usize,
    ) -> Result<MlxArray, Error> {
        let layer = self
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidConfig(format!("no layer {index}")))?;
        layer.mlp.forward(x, b, s)
    }

    /// Logits `[1, S, vocab]` for one sequence of token ids.
    pub fn forward(&self, ids: &[u32]) -> Result<MlxArray, Error> {
        let (logits, _) = self.forward_with_hidden(ids)?;
        Ok(logits)
    }

    /// An empty decode cache sized for this model's layers.
    pub fn new_cache(&self) -> Cache {
        Cache::new_span(&self.cfg, self.span())
    }

    /// The global indices of the decoder layers this model holds: `0..n`
    /// for a whole model, a sub-range for a stage loaded with
    /// [`Self::load_dir_span`].
    pub fn span(&self) -> Range<usize> {
        match (self.layers.first(), self.layers.last()) {
            (Some(first), Some(last)) => first.index..last.index + 1,
            _ => 0..0,
        }
    }

    /// Whether the cached paths run QSA past the key budget: every
    /// full-attention layer loaded its indexer (`TACHYON_QSA` not `0`).
    pub fn qsa_active(&self) -> bool {
        let mut full = self
            .layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Full(attn) => Some(attn.indexer.is_some()),
                Mixer::Linear(_) => None,
            })
            .peekable();
        full.peek().is_some() && full.all(|has| has)
    }

    /// A cached step reaching `total` tokens: past the indexer budget it needs
    /// QSA or the bounded dense fallback.
    pub fn check_length(&self, total: usize) -> Result<(), Error> {
        if total > self.cfg.indexer_budget && total > dense_long_cap() && !self.qsa_active() {
            return Err(Error::Mlx(format!(
                "prompt length {total} exceeds the indexer budget {}: sparse \
                 (picked-key) attention needs the indexer weights and TACHYON_QSA on; set \
                 TACHYON_DENSE_LONG=<max tokens> for a bounded dense fallback",
                self.cfg.indexer_budget
            )));
        }
        Ok(())
    }

    /// Logits `[1, S, vocab]` for `ids`, continuing `cache`.
    ///
    /// With an empty cache this is the reference's `cache = None` prefill (the
    /// fresh per-layer states are the zeros the prefill slice uses); with a
    /// populated one it is the incremental decode step, appending keys/values,
    /// the GDN conv and recurrent states, and the PLE short-conv and n-gram
    /// history exactly as `mlx_lm.model.make_cache` does.
    pub fn forward_cached(&self, cache: &mut Cache, ids: &[u32]) -> Result<MlxArray, Error> {
        Ok(self.run_cached(cache, ids, 1, false, false)?.0)
    }

    /// Last-position logits only, `[1, 1, vocab]`: the prefill head runs on
    /// one row instead of all `S` rows. Exact when only the final row is read.
    pub fn forward_cached_last(&self, cache: &mut Cache, ids: &[u32]) -> Result<MlxArray, Error> {
        Ok(self.run_cached(cache, ids, 1, false, true)?.0)
    }

    /// Starts reading the PLE n-gram rows of prompt positions `start..end`
    /// into the host row cache on a background thread, so a later
    /// [`Self::forward_cached_last`] of that chunk finds them cached. Prefill
    /// calls it for the next chunk while the GPU runs the current one. No-op
    /// without a host table or with `TACHYON_PLE_CACHE_MB=0`; never changes
    /// any output.
    pub fn prefetch_ple(&self, tokens: &[u32], start: usize, end: usize) -> Result<(), Error> {
        for ple in self.layers.iter().filter_map(|l| l.ple.as_ref()) {
            ple.prefetch_prompt(tokens, start, end)?;
        }
        Ok(())
    }

    /// Logits `[b, 1, vocab]` for one decode position per row, all rows in the
    /// same [`Cache`] (separate KV/GDN/PLE rows, not `b` caches).
    ///
    /// This is the `b > 1` decode path. Each row has its own PLE n-gram
    /// history (`PleState.histories`); KV, GDN and conv state rows are already
    /// per row inside the same [`Cache`]. It runs the op-by-op layer path; the
    /// fused decode kernel is one-position only.
    pub fn forward_cached_batch(&self, cache: &mut Cache, ids: &[u32]) -> Result<MlxArray, Error> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("empty batch".into()));
        }
        Ok(self.run_cached(cache, ids, ids.len(), false, false)?.0)
    }

    /// Logits `[b, s, vocab]` for a `[b, s]` prompt, `ids` row-major (length
    /// `b * s`), continuing `cache`. Each row keeps its own PLE n-gram
    /// history, like [`Self::forward_cached_batch`].
    pub fn forward_cached_batch_prefill(
        &self,
        cache: &mut Cache,
        ids: &[u32],
        b: usize,
        s: usize,
    ) -> Result<MlxArray, Error> {
        if b == 0 || s == 0 {
            return Err(Error::InvalidConfig(format!("empty batch {b} x {s}")));
        }
        if ids.len() != b * s {
            return Err(Error::InvalidConfig(format!(
                "batch prompt has {} ids, expected {b} x {s} = {}",
                ids.len(),
                b * s
            )));
        }
        Ok(self.run_cached(cache, ids, b, false, false)?.0)
    }

    /// Last position per row only, `[b, 1, vocab]`: the batch-prefill head
    /// runs on `b` rows instead of `b * s`.
    pub fn forward_cached_batch_prefill_last(
        &self,
        cache: &mut Cache,
        ids: &[u32],
        b: usize,
        s: usize,
    ) -> Result<MlxArray, Error> {
        if b == 0 || s == 0 {
            return Err(Error::InvalidConfig(format!("empty batch {b} x {s}")));
        }
        if ids.len() != b * s {
            return Err(Error::InvalidConfig(format!(
                "batch prompt has {} ids, expected {b} x {s} = {}",
                ids.len(),
                b * s
            )));
        }
        Ok(self.run_cached(cache, ids, b, false, true)?.0)
    }

    /// [`Self::forward_cached`] plus the hidden streams before the final
    /// mixer, `[1, S, hc * d]`: the input of the MTP draft head.
    pub fn forward_cached_hidden(
        &self,
        cache: &mut Cache,
        ids: &[u32],
    ) -> Result<(MlxArray, MlxArray), Error> {
        let (logits, hidden) = self.run_cached(cache, ids, 1, true, false)?;
        let hidden = hidden.ok_or_else(|| {
            Error::InvalidConfig("hidden streams need the fused decode path".into())
        })?;
        Ok((logits, hidden))
    }

    fn run_cached(
        &self,
        cache: &mut Cache,
        ids: &[u32],
        b: usize,
        want_hidden: bool,
        head_last: bool,
    ) -> Result<(MlxArray, Option<MlxArray>), Error> {
        if ids.is_empty() {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        if b == 0 || !ids.len().is_multiple_of(b) {
            return Err(Error::InvalidConfig(format!(
                "batch of {b} rows cannot take {} ids",
                ids.len()
            )));
        }
        let s = ids.len() / b;
        if cache.layers.len() != self.layers.len() {
            return Err(Error::InvalidConfig(format!(
                "cache has {} layers, model has {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let total = cache.len + s;
        self.check_length(total)?;
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let ids_arr = i32_array(&[b, s], &host)?;

        let h = self.embed.forward(&ids_arr)?;
        let mut h = tile_last(&h, b, s, self.cfg.hidden, self.cfg.hc)?;
        let offset = cache.len;
        // The fused decode kernel is one position of one row; the fused prefill
        // kernel has no batch axis either. Anything else runs the layer stack
        // op by op, where every mixer carries `b` rows through the same cache.
        let (mixed, hidden) = if b == 1 && s == 1 && self.fused {
            let (mixed, hidden) = self.decode_fused(cache, StepToken::Host(ids), h, offset)?;
            cache.len = total;
            (mixed, Some(hidden))
        } else if b == 1 && self.fused {
            let (mixed, hidden) = self.prefill_fused(cache, ids, h, b, s, offset)?;
            cache.len = total;
            (mixed, Some(hidden))
        } else {
            for (index, layer) in self.layers.iter().enumerate() {
                crate::probe::set_layer(index);
                h = layer.forward_cached(&h, ids, b, s, &mut cache.layers[index], offset)?;
            }
            cache.len = total;
            let mixed = self.mixer.forward(&h, b, s)?.0;
            (mixed, want_hidden.then_some(h))
        };
        let mixed = if head_last && s > 1 {
            let rows = mixed.shape()[0] as i32;
            let d = mixed.shape()[2] as i32;
            mixed.slice(&[0, (s - 1) as i32, 0], &[rows, s as i32, d], &[1, 1, 1])?
        } else {
            mixed
        };
        Ok((self.head(&mixed)?, hidden.filter(|_| want_hidden)))
    }

    /// The LM head on mixed rows `[1, S, d]`.
    pub(crate) fn head(&self, mixed: &MlxArray) -> Result<MlxArray, Error> {
        match &self.lm_head {
            Some(head) => head.forward(mixed),
            None => self.embed.as_linear(mixed),
        }
    }

    /// Whether decode and prefill use the fused kernels. Probes and
    /// interventions need the op-by-op path, where the taps live.
    pub fn fused(&self) -> bool {
        self.fused
    }

    /// Switch between the fused kernels and the op-by-op path. Both read the
    /// same weights and cache layout.
    pub fn set_fused(&mut self, fused: bool) {
        self.fused = fused;
    }

    /// Whether [`Self::step_device`] can run this model.
    pub fn device_step_supported(&self) -> bool {
        self.fused && self.layers.iter().all(DecoderLayer::device_token_supported)
    }

    /// Logits `[1, 1, vocab]` for one more position whose token is `token`, a
    /// one-element u32 array that may still be on the device: the next step
    /// can be submitted before the previous one is read back. The n-gram
    /// histories keep a placeholder until [`Cache::resolve_lazy`] names it.
    pub fn step_device(&self, cache: &mut Cache, token: &MlxArray) -> Result<MlxArray, Error> {
        if !self.device_step_supported() {
            return Err(Error::InvalidConfig(
                "device-token steps need the fused decode path".into(),
            ));
        }
        if cache.layers.len() != self.layers.len() {
            return Err(Error::InvalidConfig(format!(
                "cache has {} layers, model has {}",
                cache.layers.len(),
                self.layers.len()
            )));
        }
        let total = cache.len + 1;
        self.check_length(total)?;
        let h = self.embed.forward(&reshape(token, &[1, 1])?)?;
        let h = tile_last(&h, 1, 1, self.cfg.hidden, self.cfg.hc)?;
        let offset = cache.len;
        let (mixed, _) = self.decode_fused(cache, StepToken::Device(token), h, offset)?;
        cache.len = total;
        self.head(&mixed)
    }

    /// The layer stack and the final mixer for one position, fused:
    /// `(mixed, hidden streams before the mixer)`.
    pub(crate) fn decode_fused(
        &self,
        cache: &mut Cache,
        token: StepToken<'_>,
        h: MlxArray,
        offset: usize,
    ) -> Result<(MlxArray, MlxArray), Error> {
        super::fused::with_shared(|fused| {
            let mut state = HyperState {
                hyper: h,
                pending: None,
            };
            match self.arena_cache() {
                Some(experts) => {
                    state =
                        self.layers_from_arenas(fused, &experts, cache, token, state, offset)?;
                }
                None => {
                    for (index, layer) in self.layers.iter().enumerate() {
                        state = layer.forward_fused(
                            fused,
                            state,
                            token,
                            &mut cache.layers[index],
                            offset,
                        )?;
                    }
                }
            }
            let (hidden, normed) = match state.pending {
                Some((x, inject)) => fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?,
                None => {
                    let normed = fused.norm(&self.mixer, &state.hyper)?;
                    (state.hyper, normed)
                }
            };
            Ok((fused.mix(&self.mixer, &normed)?.0, hidden))
        })
    }

    /// The expert cache when every layer's routed experts can be read from
    /// its slot arena through the fused kernels.
    fn arena_cache(&self) -> Option<Rc<RefCell<ExpertCache>>> {
        let experts = self.moe_cache.as_ref()?;
        let top_k = self.layers.first()?.mlp.top_k;
        let ready = experts.borrow().fused_ready(top_k)
            && self
                .layers
                .iter()
                .all(|l| super::fused::moe_cached_supported(&l.mlp));
        ready.then(|| experts.clone())
    }

    /// The fused layer stack for one position with the routed experts read
    /// from the expert cache's arenas; bit-identical to the resident stack.
    ///
    /// A layer that holds every expert, or whose recent steps hit
    /// ([`ExpertCache::speculate`]), runs speculatively: its expert ids are
    /// remapped to slots on the device and read back `spec_lag` layers later.
    /// A step that routed to a non-resident expert read a wrong slot: it and
    /// every layer after it are rolled back ([`LayerCache::mark`]), its
    /// experts are loaded and it runs again. Any other layer reads its ids
    /// before its experts run and loads the missing ones first.
    fn layers_from_arenas(
        &self,
        fused: &super::fused::Fused,
        experts: &RefCell<ExpertCache>,
        cache: &mut Cache,
        token: StepToken<'_>,
        mut state: HyperState,
        offset: usize,
    ) -> Result<HyperState, Error> {
        let n = self.layers.len();
        let lag = experts.borrow().spec_lag();
        let mut queue: VecDeque<SpecStep> = VecDeque::new();
        let mut counted: Option<usize> = None;
        let mut reruns = 0usize;
        let mut j = 0;
        loop {
            while j < n {
                let layer = &self.layers[j];
                let (certain, spec) = if reruns > n {
                    (false, false)
                } else if counted == Some(j) {
                    (false, true)
                } else {
                    let c = experts.borrow();
                    let certain = c.certain(j);
                    (certain, certain || c.speculate(j))
                };
                if !spec && let Some((step, ids)) = verify_specs(cache, &mut queue, None, experts)?
                {
                    state = step.input.clone();
                    j = rewind(experts, cache, step, &ids)?;
                    counted = Some(j);
                    reruns += 1;
                    continue;
                }
                let saved = if spec {
                    Some((state.clone(), cache.layers[j].mark()?))
                } else {
                    None
                };
                let mode = if spec { MoeStep::Spec } else { MoeStep::Sync };
                let (next, ids) = layer.forward_fused_step(
                    fused,
                    state,
                    token,
                    &mut cache.layers[j],
                    offset,
                    mode,
                )?;
                state = next;
                if let Some((input, mark)) = saved {
                    let idx = if certain {
                        experts.borrow_mut().note_certain(j, layer.mlp.top_k);
                        None
                    } else {
                        let idx = ids.ok_or_else(|| {
                            Error::InvalidConfig(format!("layer {j}: speculative step without ids"))
                        })?;
                        tachyon_mlx::async_eval(&[&idx])?;
                        Some(idx)
                    };
                    queue.push_back(SpecStep {
                        layer: j,
                        idx,
                        counted: counted == Some(j),
                        input,
                        mark,
                    });
                }
                if counted == Some(j) {
                    counted = None;
                }
                j += 1;
                if let Some((step, ids)) = verify_specs(cache, &mut queue, Some((j, lag)), experts)?
                {
                    state = step.input.clone();
                    j = rewind(experts, cache, step, &ids)?;
                    counted = Some(j);
                    reruns += 1;
                }
            }
            match verify_specs(cache, &mut queue, None, experts)? {
                Some((step, ids)) => {
                    state = step.input.clone();
                    j = rewind(experts, cache, step, &ids)?;
                    counted = Some(j);
                    reruns += 1;
                }
                None => return Ok(state),
            }
        }
    }

    /// The layer stack and the final mixer for a run of positions, the
    /// mixers fused.
    fn prefill_fused(
        &self,
        cache: &mut Cache,
        ids: &[u32],
        h: MlxArray,
        b: usize,
        s: usize,
        offset: usize,
    ) -> Result<(MlxArray, MlxArray), Error> {
        super::fused::with_shared(|fused| {
            let mut state = HyperState {
                hyper: h,
                pending: None,
            };
            for (index, layer) in self.layers.iter().enumerate() {
                super::profile::stage_layer(index);
                state = layer.forward_rows(
                    fused,
                    state,
                    ids,
                    b,
                    s,
                    &mut cache.layers[index],
                    offset,
                )?;
            }
            let (hidden, normed) = match state.pending {
                Some((x, inject)) => fused.inject_norm(&self.mixer, &state.hyper, &x, &inject)?,
                None => {
                    let normed = fused.norm(&self.mixer, &state.hyper)?;
                    (state.hyper, normed)
                }
            };
            Ok((fused.mix_rows(&self.mixer, &normed)?.0, hidden))
        })
    }

    /// `(after attention, after MLP)` for one layer; parity debugging only.
    pub fn layer_stages(
        &self,
        index: usize,
        h: &MlxArray,
        ids: &[u32],
        b: usize,
        s: usize,
    ) -> Result<(MlxArray, MlxArray), Error> {
        let layer = self
            .layers
            .get(index)
            .ok_or_else(|| Error::InvalidConfig(format!("no layer {index}")))?;
        layer.forward_stages(h, ids, b, s)
    }

    /// Logits plus the hidden state after each decoder layer.
    pub fn forward_with_hidden(&self, ids: &[u32]) -> Result<(MlxArray, Vec<MlxArray>), Error> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        if s > self.cfg.indexer_budget && s > dense_long_cap() {
            return Err(Error::Mlx(format!(
                "prompt length {s} exceeds the indexer budget {}: the `cache = None` \
                 path has no sparse (picked-key) attention, use the cached forward; set \
                 TACHYON_DENSE_LONG=<max tokens> for a bounded dense fallback",
                self.cfg.indexer_budget
            )));
        }
        let b = 1usize;
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let ids_arr = i32_array(&[b, s], &host)?;

        let h = self.embed.forward(&ids_arr)?;
        let mut h = tile_last(&h, b, s, self.cfg.hidden, self.cfg.hc)?;
        let mut states = Vec::with_capacity(self.layers.len());
        for (index, layer) in self.layers.iter().enumerate() {
            crate::probe::set_layer(index);
            h = layer.forward(&h, ids, b, s)?;
            states.push(h.try_clone()?);
        }
        let (mixed, _) = self.mixer.forward(&h, b, s)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward(&mixed)?,
            None => self.embed.as_linear(&mixed)?,
        };
        Ok((logits, states))
    }

    /// Logits from a hyper state `[1, S, hc*d]` taken after any layer: the
    /// final mixer and the head applied early. Self-drafting probes only.
    pub fn head_logits(&self, h: &MlxArray, s: usize) -> Result<MlxArray, Error> {
        let (mixed, _) = self.mixer.forward(h, 1, s)?;
        match &self.lm_head {
            Some(head) => Ok(head.forward(&mixed)?),
            None => Ok(self.embed.as_linear(&mixed)?),
        }
    }

    /// Logits of the op-by-op forward that runs only the layers `keep` accepts;
    /// a skipped layer passes its hyper state through. Self-drafting probes only.
    pub fn forward_keeping(
        &self,
        ids: &[u32],
        keep: impl Fn(usize) -> bool,
    ) -> Result<MlxArray, Error> {
        let s = ids.len();
        if s == 0 {
            return Err(Error::InvalidConfig("empty prompt".into()));
        }
        let host: Vec<i32> = ids.iter().map(|&v| v as i32).collect();
        let ids_arr = i32_array(&[1, s], &host)?;
        let h = self.embed.forward(&ids_arr)?;
        let mut h = tile_last(&h, 1, s, self.cfg.hidden, self.cfg.hc)?;
        for (index, layer) in self.layers.iter().enumerate() {
            if keep(index) {
                h = layer.forward(&h, ids, 1, s)?;
            }
        }
        self.head_logits(&h, s)
    }
}

/// Re-pack one linear and evaluate the new arrays right away, so the bf16
/// intermediate is released before the next linear starts.
fn requant_linear(lin: &mut QuantLinear, group_size: i32, bits: i32) -> Result<(), Error> {
    lin.requant(group_size, bits)?;
    tachyon_mlx::eval(std::slice::from_ref(&lin.weight))?;
    tachyon_mlx::eval(std::slice::from_ref(&lin.scales))?;
    if let Some(biases) = &lin.biases {
        tachyon_mlx::eval(std::slice::from_ref(biases))?;
    }
    Ok(())
}

/// A draft model (`TACHYON_DFLASH`) or MTP head (`TACHYON_MTP`) is named:
/// the engine loads it after the model and warms the expert cache then.
fn drafter_from_env() -> bool {
    ["TACHYON_DFLASH", "TACHYON_MTP"]
        .iter()
        .any(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty()))
}

/// Sidecar named by `TACHYON_ABLATION`; empty and unset mean "no ablation".
fn env_ablation() -> Option<std::path::PathBuf> {
    std::env::var_os("TACHYON_ABLATION")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// PEFT LoRA adapter directory named by `TACHYON_LORA`; empty and unset mean
/// no adapter.
fn env_lora() -> Option<std::path::PathBuf> {
    std::env::var_os(super::lora::LORA_ENV)
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
}

/// Longest sequence the dense fallback may serve, in tokens. `0` disables it;
/// `TACHYON_DENSE_LONG=1` means unlimited; a number is the cap. Exact below the
/// indexer budget; a documented divergence above it.
pub(crate) fn dense_long_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| match std::env::var("TACHYON_DENSE_LONG") {
        Ok(v) if v == "1" => usize::MAX,
        Ok(v) => v.parse().unwrap_or(0),
        Err(_) => 0,
    })
}

/// A speculative layer step awaiting verification: its routed ids (`None`
/// when the layer held every expert, so there is nothing to check), and
/// what rolls it back.
struct SpecStep {
    layer: usize,
    idx: Option<MlxArray>,
    counted: bool,
    input: HyperState,
    mark: LayerCache,
}

/// Verify queued speculative steps oldest first: all of them, or with
/// `Some((next, lag))` those at least `lag` layers before `next`. The first
/// that routed to a non-resident expert is returned with its ids, after
/// every later queued layer was rolled back and the commands already
/// submitted finished (so the arena it fills is free to be written in place).
fn verify_specs(
    cache: &mut Cache,
    queue: &mut VecDeque<SpecStep>,
    window: Option<(usize, usize)>,
    experts: &RefCell<ExpertCache>,
) -> Result<Option<(SpecStep, Vec<i32>)>, Error> {
    while let Some(front) = queue.front() {
        let Some(idx) = &front.idx else {
            queue.pop_front();
            continue;
        };
        if window.is_some_and(|(next, lag)| front.layer + lag >= next) {
            break;
        }
        let ids = idx.read_i32()?;
        let ok = experts
            .borrow_mut()
            .verify_step(front.layer, &ids, front.counted);
        let step = queue.pop_front().expect("front");
        if ok {
            continue;
        }
        if let Some(last) = queue.iter().rev().find_map(|s| s.idx.as_ref()) {
            last.eval()?;
        }
        experts.borrow_mut().note_rollback(1 + queue.len());
        for later in queue.drain(..).rev() {
            cache.layers[later.layer].rollback(later.mark);
        }
        return Ok(Some((step, ids)));
    }
    Ok(None)
}

/// Roll back a missed speculative step and make its routed experts
/// resident; returns its layer, to run again.
fn rewind(
    experts: &RefCell<ExpertCache>,
    cache: &mut Cache,
    step: SpecStep,
    ids: &[i32],
) -> Result<usize, Error> {
    let layer = step.layer;
    cache.layers[layer].rollback(step.mark);
    drop(step.input);
    experts.borrow_mut().fill(layer, ids)?;
    Ok(layer)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `forward_cached_batch` and `forward_cached_batch_prefill` with `b == 1`
    /// are `forward_cached` bit for bit (both take the fused path). Needs a
    /// checkpoint, so it skips when `TACHYON_QWEN4_DIR` (default
    /// `~/.cache/qwen4-35b`) has no index file.
    #[test]
    fn batch_of_one_matches_forward_cached() {
        if std::env::var_os("TACHYON_RUN_QWEN4").is_none() {
            eprintln!("batch_of_one: set TACHYON_RUN_QWEN4=1 to load the checkpoint");
            return;
        }
        let dir = std::env::var_os("TACHYON_QWEN4_DIR")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|h| std::path::PathBuf::from(h).join(".cache/qwen4-35b"))
            });
        let Some(dir) = dir else { return };
        if !dir.join("model.safetensors.index.json").is_file() {
            return;
        }
        let model = Model::load_dir(&dir).expect("load checkpoint");
        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let mut serial = model.new_cache();
        let mut batch = model.new_cache();

        let a = model.forward_cached(&mut serial, &prompt).unwrap();
        let b = model
            .forward_cached_batch_prefill(&mut batch, &prompt, 1, prompt.len())
            .unwrap();
        assert_eq!(a.shape(), b.shape(), "prefill shapes");
        assert_eq!(
            a.to_vec_f32().unwrap(),
            b.to_vec_f32().unwrap(),
            "prefill logits"
        );

        let a = model.forward_cached(&mut serial, &[42]).unwrap();
        let b = model.forward_cached_batch(&mut batch, &[42]).unwrap();
        assert_eq!(a.shape(), b.shape(), "decode shapes");
        assert_eq!(
            a.to_vec_f32().unwrap(),
            b.to_vec_f32().unwrap(),
            "decode logits"
        );
    }
}
