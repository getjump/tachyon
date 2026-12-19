//! What a decode graph exposes to the MCP tools beyond [`DecodeGraph`].
//!
//! Every method has a refusing default, so a new backend (the planned
//! `TorchGraph` in `tachyon-torch`) plugs into [`crate::engine::GraphEngine`]
//! with an empty `impl Introspect for TorchGraph {}` and gains tools one by
//! one. [`ModelGraph`] implements the MLX side.
//!
//! [`DecodeGraph`]: tachyon_engine::worker::DecodeGraph

use serde_json::{Value, json};
#[cfg(feature = "mlx")]
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::prefix_obs::PrefixReport;
#[cfg(feature = "mlx")]
use tachyon_model::probe;
use tachyon_model::probe::{CaptureSpec, Edit, Record};

/// `TACHYON_IDLE_CLEAR_CACHE=1`: return MLX's cache of freed buffers to the
/// system between requests (see [`clear_cache_when_idle`]). Read once.
pub fn idle_clear_cache_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TACHYON_IDLE_CLEAR_CACHE").is_ok_and(|v| v == "1"))
}

/// With [`idle_clear_cache_enabled`], drop the cache of freed buffers (up to
/// `TACHYON_CACHE_LIMIT_MB`, and wired under a wired limit); returns the bytes
/// released. Between requests, on the inference thread: the next request
/// allocates its scratch again.
#[cfg(feature = "mlx")]
fn clear_cache_when_idle() -> usize {
    if !idle_clear_cache_enabled() {
        return 0;
    }
    let cached = tachyon_mlx::memory().cache;
    if cached > 0 {
        tachyon_mlx::memory_clear_cache();
    }
    cached
}

/// Result of one probe forward.
pub struct ProbeOutput {
    pub records: Vec<Record>,
    pub expert_hits: Vec<u64>,
    /// Logits of the last prompt position.
    pub last_logits: Vec<f32>,
}

pub trait Introspect {
    /// Backend name for `runtime_stats`.
    fn backend_name(&self) -> &'static str {
        "graph"
    }

    /// Model, cache and memory state as JSON.
    fn runtime(&self) -> Value {
        json!({})
    }

    /// Prompt tokens the last prefill took from a cache.
    fn cached_tokens(&self) -> u32 {
        0
    }

    /// What the last prefill found in the prefix store (hit kind, miss
    /// reason); `None` for a backend without one.
    fn prefix_report(&self) -> Option<PrefixReport> {
        None
    }

    fn clear_prefix_cache(&mut self) -> Result<Value, String> {
        Err("this backend has no prefix cache".into())
    }

    /// Write the longest prefix snapshot to the disk store (`now`: at once,
    /// for shutdown; otherwise only after it stayed unchanged for the idle
    /// delay).
    fn persist_prefix(&mut self, _now: bool) -> Result<Value, String> {
        Ok(json!({"status": "off"}))
    }

    fn shed_memory(&mut self, _deep: bool) {}

    /// Run the prompt through the tapped (op-by-op) forward.
    fn probe(&mut self, _ids: &[u32], _spec: CaptureSpec) -> Result<ProbeOutput, String> {
        Err("this backend has no activation probes".into())
    }

    /// Replace the active interventions. While any is set, generation must
    /// take the logits path through the tapped forward.
    fn set_interventions(&mut self, _edits: Vec<Edit>) -> Result<(), String> {
        Err("this backend has no interventions".into())
    }

    fn interventions_active(&self) -> bool {
        false
    }

    /// Runtime switches: `prefix_cache`, `fused`, `moe_top_k`,
    /// `clear_moe_cache`.
    fn toggle(&mut self, name: &str, _value: &Value) -> Result<Value, String> {
        Err(format!("unknown or unsupported toggle '{name}'"))
    }

    /// Time the parts of one decode step on the loaded weights (the `profile`
    /// control op, used by `tachyon-cli report`). Blocks the engine for the
    /// duration; `args.reps` sets the repetitions per row.
    fn profile(&mut self, _args: &Value) -> Result<Value, String> {
        Err("this backend has no op profiler".into())
    }

    /// Width of the hyper-connection streams (for per-stream norms).
    fn streams(&self) -> usize {
        1
    }

    /// Whether an abliteration sidecar is loaded and can be switched.
    fn ablation_available(&self) -> bool {
        false
    }

    /// Whether the sidecar is applied right now.
    fn ablation_enabled(&self) -> bool {
        false
    }

    /// Apply or remove the sidecar for the following requests.
    fn set_ablation(&mut self, on: bool) -> Result<(), String> {
        if on {
            Err("this backend has no abliteration sidecar".into())
        } else {
            Ok(())
        }
    }
}

#[cfg(feature = "mlx")]
impl Introspect for tachyon_engine::zaya::ZayaGraph {
    fn backend_name(&self) -> &'static str {
        "mlx-zaya"
    }

    fn runtime(&self) -> Value {
        let cfg = &self.model().cfg;
        let memory = tachyon_mlx::memory();
        json!({
            "model": {
                "family": "zaya",
                "layers": cfg.n_layers,
                "hidden": cfg.hidden,
                "experts": cfg.n_experts,
                "vocab": cfg.vocab_size,
                "bits": self.model().opts.bits.map_or(16, u32::from),
            },
            "cache": {"tokens": self.cached_len()},
            "memory": {
                "active_bytes": memory.active,
                "cache_bytes": memory.cache,
                "peak_bytes": memory.peak,
            },
        })
    }

    fn cached_tokens(&self) -> u32 {
        self.last_reused as u32
    }
}

#[cfg(feature = "mlx")]
impl Introspect for tachyon_engine::glimmer::GlimmerGraph {
    fn backend_name(&self) -> &'static str {
        "mlx-glimmer"
    }

    fn runtime(&self) -> Value {
        let cfg = self.config();
        let memory = tachyon_mlx::memory();
        json!({
            "model": {
                "family": "glimmer",
                "layers": cfg.layers,
                "hidden": cfg.hidden,
                "vocab": cfg.vocab,
                "drafting": self.drafting(),
            },
            "cache": {"tokens": self.cached_len()},
            "memory": {
                "active_bytes": memory.active,
                "cache_bytes": memory.cache,
                "peak_bytes": memory.peak,
            },
        })
    }

    fn cached_tokens(&self) -> u32 {
        self.last_reused as u32
    }
}

#[cfg(feature = "mlx")]
impl Introspect for ModelGraph {
    fn backend_name(&self) -> &'static str {
        "mlx"
    }

    fn runtime(&self) -> Value {
        let model = self.model();
        let cfg = &model.cfg;
        let memory = tachyon_mlx::memory();
        json!({
            "model": {
                "layers": cfg.layer_types.len(),
                "hidden": cfg.hidden,
                "hyper_streams": cfg.hc,
                "experts_top_k": cfg.top_k,
                "layer_types": cfg.layer_types.iter().map(|t| format!("{t:?}")).collect::<Vec<_>>(),
                "indexer_budget": cfg.indexer_budget,
            },
            "fused": model.fused(),
            "device_step": model.device_step_supported(),
            "prefix_cache": {
                "enabled": self.prefix_enabled(),
                "snapshots_tokens": self.prefix_snapshots(),
                "last_hit_tokens": self.prefix_hit(),
            },
            "prefix_disk": self.prefix_disk_stats().map(|(s, dir, budget)| json!({
                "dir": dir.display().to_string(),
                "budget_bytes": budget,
                "written": s.written,
                "written_bytes": s.written_bytes,
                "last_write_ms": s.last_write_ms,
                "write_failures": s.write_failures,
                "restored": s.restored,
                "last_restore_tokens": s.last_restore_tokens,
                "last_restore_ms": s.last_restore_ms,
                "rejected": s.rejected,
            })),
            "decode_cache_tokens": self.cached_len(),
            "moe_cache": model.moe_cache_stats().map(|s| format!("{s:?}")),
            "moe_cache_budget": model.moe_cache_budget(),
            "mtp_drafts": self.draft_stats().map(|(p, a)| json!({"proposed": p, "accepted": a})),
            "mlx_memory": {
                "active_bytes": memory.active,
                "cache_bytes": memory.cache,
                "peak_bytes": memory.peak,
            },
            "interventions": probe::edits().len(),
        })
    }

    fn cached_tokens(&self) -> u32 {
        self.prefix_hit() as u32
    }

    fn profile(&mut self, args: &Value) -> Result<Value, String> {
        use tachyon_model::qwen4::profile;
        let reps = args
            .get("reps")
            .and_then(Value::as_u64)
            .unwrap_or(10)
            .clamp(1, 100) as usize;
        let model = self.model();
        let fused = model.fused();
        let row = |r: &profile::Row| {
            json!({
                "name": r.name,
                "build_ms": r.build_ms,
                "encode_ms": r.encode_ms,
                "wait_ms": r.wait_ms,
                "total_ms": r.total_ms,
            })
        };
        let parts = if fused {
            profile::fused_components(model, reps)
        } else {
            profile::components(model, reps)
        }
        .map_err(|e| e.to_string())?;
        let qmm =
            profile::qmm_rows(model, &[1, 4, 16, 64, 256], reps).map_err(|e| e.to_string())?;
        tachyon_mlx::memory_clear_cache();
        Ok(json!({
            "kind": "mlx-decode-parts",
            "fused": fused,
            "reps": reps,
            "note": "rows are timed in isolation over every layer that has the part; \
                     they do not add up to a full step",
            "decode_parts": parts.iter().map(row).collect::<Vec<_>>(),
            "qmm": qmm.iter().map(row).collect::<Vec<_>>(),
        }))
    }

    fn prefix_report(&self) -> Option<PrefixReport> {
        ModelGraph::prefix_report(self)
    }

    fn shed_memory(&mut self, deep: bool) {
        let (freed, dropped, kept) = ModelGraph::shed(self, deep);
        tachyon_engine::nice::record_shed(freed, dropped, kept, deep);
    }

    fn persist_prefix(&mut self, now: bool) -> Result<Value, String> {
        use tachyon_engine::decode::PrefixPersist as P;
        if let Some(deep) = tachyon_engine::nice::shed_due() {
            Introspect::shed_memory(self, deep);
        }
        let persisted = ModelGraph::persist_prefix(self, now);
        // The idle tick of `tachyon-cli serve` is the between-requests hook.
        if !now {
            clear_cache_when_idle();
        }
        Ok(match persisted {
            P::Off => json!({"status": "off"}),
            P::NoSnapshot => json!({"status": "no_snapshot"}),
            P::OnDisk => json!({"status": "on_disk"}),
            P::Waiting => json!({"status": "waiting"}),
            P::Busy => json!({"status": "busy"}),
            P::NoRoom => json!({"status": "no_room"}),
            P::Failed => json!({"status": "failed"}),
            P::Queued(tokens) => json!({"status": "queued", "tokens": tokens}),
        })
    }

    fn clear_prefix_cache(&mut self) -> Result<Value, String> {
        let dropped = self.prefix_snapshots().len();
        self.clear_prefix();
        tachyon_mlx::memory_clear_cache();
        Ok(json!({"dropped_snapshots": dropped}))
    }

    fn probe(&mut self, ids: &[u32], spec: CaptureSpec) -> Result<ProbeOutput, String> {
        probe::arm_capture(spec);
        let result = self.model().forward_with_hidden(ids);
        let (records, expert_hits) = probe::take_capture();
        let (logits, _) = result.map_err(|e| e.to_string())?;
        let shape = logits.shape();
        let vocab = *shape.last().unwrap_or(&0);
        let all = logits.to_vec_f32().map_err(|e| e.to_string())?;
        let last_logits = all[all.len().saturating_sub(vocab)..].to_vec();
        Ok(ProbeOutput {
            records,
            expert_hits,
            last_logits,
        })
    }

    fn set_interventions(&mut self, edits: Vec<Edit>) -> Result<(), String> {
        let active = !edits.is_empty();
        probe::set_edits(edits);
        // The taps live on the op-by-op path; snapshots computed under other
        // interventions would leak into later requests.
        self.model_mut().set_fused(!active && fused_default());
        self.clear_prefix();
        Ok(())
    }

    fn interventions_active(&self) -> bool {
        !probe::edits().is_empty()
    }

    fn toggle(&mut self, name: &str, value: &Value) -> Result<Value, String> {
        match name {
            "prefix_cache" => {
                let on = value.as_bool().ok_or("prefix_cache takes a boolean")?;
                self.set_prefix_enabled(on);
                Ok(json!({"prefix_cache": on}))
            }
            "fused" => {
                let on = value.as_bool().ok_or("fused takes a boolean")?;
                if on && !fused_default() {
                    return Err("fused kernels are disabled for this process (TACHYON_FUSED=0 or unsupported layers)".into());
                }
                if on && self.interventions_active() {
                    return Err("clear interventions before enabling the fused path".into());
                }
                self.model_mut().set_fused(on);
                self.clear_prefix();
                Ok(json!({"fused": on}))
            }
            "moe_top_k" => {
                let k = value.as_u64().ok_or("moe_top_k takes an integer")? as usize;
                let experts = self.model().cfg.n_experts;
                if !(1..=experts).contains(&k) {
                    return Err(format!("moe_top_k must be within 1..={experts}"));
                }
                self.model_mut().set_top_k(k).map_err(|e| e.to_string())?;
                self.clear_prefix();
                Ok(json!({"moe_top_k": k}))
            }
            "clear_moe_cache" => {
                self.model().clear_moe_cache();
                Ok(json!({"clear_moe_cache": true}))
            }
            other => Err(format!(
                "unknown toggle '{other}' (prefix_cache, fused, moe_top_k, clear_moe_cache)"
            )),
        }
    }

    fn streams(&self) -> usize {
        self.model().cfg.hc
    }

    fn ablation_available(&self) -> bool {
        ModelGraph::ablation_available(self)
    }

    fn ablation_enabled(&self) -> bool {
        ModelGraph::ablation_enabled(self)
    }

    fn set_ablation(&mut self, on: bool) -> Result<(), String> {
        self.set_ablation_enabled(on)
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

#[cfg(feature = "mlx")]
thread_local! {
    static FUSED_DEFAULT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the model came up fused; recorded on the engine thread at load.
#[cfg(feature = "mlx")]
fn fused_default() -> bool {
    FUSED_DEFAULT.with(|c| c.get().unwrap_or(false))
}

#[cfg(feature = "mlx")]
pub(crate) fn remember_fused_default(graph: &ModelGraph) {
    FUSED_DEFAULT.with(|c| {
        if c.get().is_none() {
            c.set(Some(graph.model().fused()));
        }
    });
}
