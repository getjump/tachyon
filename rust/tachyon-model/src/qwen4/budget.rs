//! Fat-free mode: `TACHYON_MEM_BUDGET=<GB>` bounds what the process holds
//! for the model, and the rest of the checkpoint is streamed from disk.
//!
//! The budget (GB = 1e9 bytes) covers MLX device memory, active plus the
//! reuse cache, the host buffers of in-flight expert reads and, on macOS, the
//! rest of the process footprint (allocator heap, tokenizer, driver):
//!
//! ```text
//! budget >= host + dense + live state + snapshots + scratch + MLX cache
//!           + prefetch + overhead + expert cache
//! ```
//!
//! - `host`: on macOS, `phys_footprint` minus MLX's bytes right after the
//!   load (unified memory: MLX buffers are part of the footprint). On Linux
//!   with a discrete GPU the budget bounds device memory and `host` is 0.
//! - `dense`: every non-routed weight, measured (`memory().active`) right
//!   after the load, when no expert is resident yet.
//! - `live state`: KV for `max_context` tokens plus the GDN/PLE recurrent
//!   state, twice (the decode step ahead keeps the previous state).
//! - `snapshots`: prefix-reuse slots, each a state plus a KV copy.
//! - `scratch`: activations of one prefill chunk plus the stacked union of
//!   one layer's experts (the gather needs one `[union, ...]` tensor).
//! - `expert cache`: the rest; LRU expert records, at least one layer's
//!   routed union.
//!
//! Not counted: the binary, the tokenizer and the PLE n-gram tables, which are
//! read through a file-backed mapping (clean page cache the kernel can drop,
//! never swap).
//!
//! The plan fails closed at load when the budget cannot hold the fixed part
//! plus one layer's union, and the expert cache checks MLX's counters before
//! every layer ([`super::moe_cache::ExpertCache::set_guard`]): a run that
//! outgrows its plan stops with an error instead of pushing the machine into
//! swap.

use tachyon_core::Error;
use tachyon_core::config::LayerType;

use super::config::Qwen4Config;
use super::moe_cache::{DEFAULT_PREFETCH_BYTES, ExpertLayout, SideMode};

type R<T> = Result<T, Error>;

/// Activation bytes one prefill row keeps live at the widest point of a
/// layer (hyper-connection stream, router, MoE rows, GDN chunk terms), with
/// headroom. Calibrated against `memory().peak`.
pub const ACT_BYTES_PER_ROW: usize = 192 << 10;
/// MLX small allocations, router logits, id tables, Metal command buffers.
pub const OVERHEAD_BYTES: usize = 96 << 20;
/// Default context reserve when the model has no smaller limit of its own.
pub const DEFAULT_MAX_CONTEXT: usize = 32_768;
/// Chunk sizes tried, largest first, when `TACHYON_PREFILL_CHUNK` is unset.
/// Under a budget the union of a 64+ row chunk is nearly every expert of a
/// layer, so a larger chunk means fewer passes over the experts per prompt.
const CHUNKS: [usize; 12] = [2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1];

/// What the user asked for.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BudgetRequest {
    pub budget: usize,
    pub max_context: Option<usize>,
    pub prefill_chunk: Option<usize>,
    pub prefix_slots: Option<usize>,
    pub mlx_cache: Option<usize>,
    pub prefetch: Option<usize>,
    pub side_mode: Option<SideMode>,
}

fn env_usize(name: &str) -> R<Option<usize>> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v
            .parse::<usize>()
            .map(Some)
            .map_err(|_| Error::InvalidConfig(format!("{name}={v} is not a count"))),
        _ => Ok(None),
    }
}

impl BudgetRequest {
    /// `TACHYON_MEM_BUDGET` (GB, required for fat-free mode), plus the knobs
    /// the plan would otherwise pick: `TACHYON_MAX_CONTEXT`,
    /// `TACHYON_PREFILL_CHUNK`, `TACHYON_PREFIX_SLOTS`, `TACHYON_CACHE_LIMIT_MB`,
    /// `TACHYON_MOE_PREFETCH_MB`, `TACHYON_MOE_SIDE`.
    pub fn from_env() -> R<Option<Self>> {
        let Ok(raw) = std::env::var("TACHYON_MEM_BUDGET") else {
            return Ok(None);
        };
        if raw.is_empty() {
            return Ok(None);
        }
        let gb = raw
            .parse::<f64>()
            .ok()
            .filter(|g| g.is_finite() && *g > 0.0)
            .ok_or_else(|| {
                Error::InvalidConfig(format!(
                    "TACHYON_MEM_BUDGET={raw} is not a positive GB value"
                ))
            })?;
        Ok(Some(Self {
            budget: (gb * 1e9) as usize,
            max_context: env_usize("TACHYON_MAX_CONTEXT")?,
            prefill_chunk: env_usize("TACHYON_PREFILL_CHUNK")?.map(|c| c.max(1)),
            prefix_slots: env_usize("TACHYON_PREFIX_SLOTS")?,
            mlx_cache: env_usize("TACHYON_CACHE_LIMIT_MB")?.map(|mb| mb << 20),
            prefetch: env_usize("TACHYON_MOE_PREFETCH_MB")?.map(|mb| mb << 20),
            side_mode: SideMode::from_env(),
        }))
    }
}

/// The model numbers a plan depends on; plain integers so the planner is a
/// pure function.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelSizes {
    pub dense: usize,
    /// Largest expert record with its own scales/biases.
    pub record_expert: usize,
    /// Largest record of packed weights only.
    pub record_layer: usize,
    pub total_side: usize,
    pub n_experts: usize,
    pub top_k: usize,
    /// MoE layers: each holds its own slot arena.
    pub n_layers: usize,
    pub kv_bytes_per_token: usize,
    pub state_bytes: usize,
    /// The longest context the model accepts without extra flags.
    pub context_cap: usize,
    /// Process memory outside MLX that the budget must also hold (macOS).
    pub host: usize,
}

impl ModelSizes {
    /// Everything but `dense`, from the config and the expert layout.
    pub fn from_model(
        cfg: &Qwen4Config,
        layout: &ExpertLayout,
        dense: usize,
        context_cap: usize,
        host: usize,
    ) -> R<Self> {
        let full = cfg
            .layer_types
            .iter()
            .filter(|t| **t == LayerType::FullAttention)
            .count();
        let linear = cfg.layer_types.len() - full;
        // bf16 keys and values, `[1, kv_heads, len, head_dim]` each.
        let kv_bytes_per_token = full * 2 * cfg.n_kv_heads * cfg.head_dim * 2;
        let la = &cfg.linear;
        let conv_dim =
            2 * la.num_key_heads * la.key_head_dim + la.num_value_heads * la.value_head_dim;
        // f32 `[1, Hv, Dv, Dk]` recurrent state plus the bf16 conv tail.
        let gdn = la.num_value_heads * la.value_head_dim * la.key_head_dim * 4
            + la.conv_kernel_dim.saturating_sub(1) * conv_dim * 2;
        // PLE short-conv tails, counted at f32 hidden width (an upper bound).
        let ple: usize = cfg.ple.iter().map(|p| p.state_len * cfg.hidden * 4).sum();
        Ok(Self {
            dense,
            record_expert: layout.max_record_bytes(SideMode::Expert)?,
            record_layer: layout.max_record_bytes(SideMode::Layer)?,
            total_side: layout.total_side_bytes()? as usize,
            n_experts: cfg.n_experts,
            top_k: cfg.top_k,
            n_layers: layout.layers(),
            kv_bytes_per_token,
            state_bytes: linear * gdn + ple,
            context_cap,
            host,
        })
    }
}

/// Where the budget goes. All sizes in bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub budget: usize,
    pub host: usize,
    pub dense: usize,
    pub state: usize,
    pub snapshots: usize,
    pub scratch: usize,
    pub mlx_cache: usize,
    /// Host read buffers: 2x the prefetch cap (prefetch in flight plus one
    /// group of synchronous misses).
    pub prefetch: usize,
    pub overhead: usize,
    pub experts: usize,
    pub side_mode: SideMode,
    pub prefill_chunk: usize,
    pub prefix_slots: usize,
    pub max_context: usize,
    /// Records one layer's routed union needs at `prefill_chunk` rows.
    pub union: usize,
    /// Expert records the cache holds at most.
    pub capacity: usize,
    /// MoE layers and routed experts per layer: the cache holds every expert
    /// when `capacity >= layers * layer_experts`.
    pub layers: usize,
    pub layer_experts: usize,
    /// The budget at which, with the other parts unchanged, every expert
    /// gets a slot.
    pub full_budget: usize,
}

/// This process's physical footprint (macOS `ri_phys_footprint`): what the
/// kernel charges the process, MLX's unified-memory buffers included.
#[cfg(target_os = "macos")]
pub fn process_footprint() -> Option<usize> {
    unsafe extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }
    // RUSAGE_INFO_V2: a 16-byte uuid, then u64 fields; 7 is ri_phys_footprint.
    let mut buf = [0u64; 64];
    let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 2, buf.as_mut_ptr()) };
    (rc == 0).then(|| buf[2 + 7] as usize)
}

/// Elsewhere the budget bounds MLX memory only (device memory on CUDA).
#[cfg(not(target_os = "macos"))]
pub fn process_footprint() -> Option<usize> {
    None
}

fn gb(b: usize) -> f64 {
    b as f64 / 1e9
}

impl Plan {
    /// One line for logs and bench output.
    pub fn summary(&self) -> String {
        format!(
            "budget {:.2} GB = host {:.2} + dense {:.2} + state {:.2} + snapshots {:.2} + scratch {:.2} + mlx cache {:.2} \
             + prefetch {:.2} + overhead {:.2} + experts {:.2} ({} records, {:?} side, union {}); \
             chunk {}, prefix slots {}, max context {}",
            gb(self.budget),
            gb(self.host),
            gb(self.dense),
            gb(self.state),
            gb(self.snapshots),
            gb(self.scratch),
            gb(self.mlx_cache),
            gb(self.prefetch),
            gb(self.overhead),
            gb(self.experts),
            self.capacity,
            self.side_mode,
            self.union,
            self.prefill_chunk,
            self.prefix_slots,
            self.max_context,
        )
    }

    /// The hard limit the cache's guard enforces: everything but host
    /// prefetch is MLX memory.
    pub fn guard(&self) -> usize {
        self.budget
    }

    /// Every layer's share holds all its experts: the cache can be filled at
    /// load (`TACHYON_MOE_WARM`) and decoding never waits for the disk.
    pub fn holds_all(&self) -> bool {
        self.capacity >= self.layers * self.layer_experts
    }

    /// The plan's MLX (GPU) memory: the budget less the host part and the
    /// host read buffers.
    pub fn gpu_bytes(&self) -> usize {
        self.budget.saturating_sub(self.host + self.prefetch)
    }

    /// Problems of this plan worth a line in the log at load. `working_set`
    /// is the GPU memory Metal recommends for the device
    /// (`tachyon_mlx::recommended_working_set`), `None` elsewhere.
    pub fn warnings(&self, working_set: Option<usize>) -> Vec<String> {
        let mut out = Vec::new();
        if !self.holds_all() {
            let all = self.layers * self.layer_experts;
            out.push(format!(
                "the expert cache holds {} of {all} experts ({} of {} a layer): a routed expert \
                 that is not resident is read from disk in the step that needs it, so decoding \
                 is bound by the disk; TACHYON_MEM_BUDGET={:.1} holds them all",
                self.capacity,
                self.capacity / self.layers.max(1),
                self.layer_experts,
                (gb(self.full_budget) * 10.0).ceil() / 10.0,
            ));
        }
        if let Some(ws) = working_set.filter(|&ws| self.gpu_bytes() > ws) {
            out.push(format!(
                "the plan keeps {:.2} GB in GPU memory, more than the {:.2} GB Metal recommends \
                 for this device: past that the GPU can slow down, more so when other apps \
                 need memory; a smaller TACHYON_MEM_BUDGET stays under it",
                gb(self.gpu_bytes()),
                gb(ws),
            ));
        }
        out
    }
}

fn union_records(m: &ModelSizes, rows: usize) -> usize {
    m.n_experts.min(rows.saturating_mul(m.top_k)).max(1)
}

/// Activations plus, for a union step, the stacked union and the copies of
/// missed experts the cache does not keep (at most one union of each).
fn scratch_bytes(m: &ModelSizes, rows: usize) -> usize {
    rows * ACT_BYTES_PER_ROW + 2 * union_records(m, rows) * m.record_expert
}

/// Slots the cache needs: a full top-k in every layer's arena, so that every
/// one-position step runs on the fused kernels.
fn min_records(m: &ModelSizes) -> usize {
    m.n_layers.max(1) * m.top_k.max(1)
}

/// The longest context a plan must hold ([`ModelSizes::context_cap`]).
/// With QSA serving past the indexer budget the model takes any length, so
/// the plan reserves [`DEFAULT_MAX_CONTEXT`] (or `TACHYON_MAX_CONTEXT`);
/// otherwise the indexer budget, or the dense fallback's cap
/// (`TACHYON_DENSE_LONG`) when that is larger.
pub fn context_cap(indexer_budget: usize, dense_long: usize, qsa: bool) -> usize {
    if qsa {
        return usize::MAX;
    }
    match dense_long {
        0 => indexer_budget,
        cap => cap.max(indexer_budget),
    }
}

/// Split `req.budget` over the model. Fails with the full breakdown when the
/// fixed part plus one layer's union does not fit.
pub fn plan(req: &BudgetRequest, m: &ModelSizes) -> R<Plan> {
    let budget = req.budget;
    let max_context = req
        .max_context
        .unwrap_or(m.context_cap.min(DEFAULT_MAX_CONTEXT))
        .max(1);
    let prefix_slots = req.prefix_slots.unwrap_or(1).max(1);
    let mlx_cache = req.mlx_cache.unwrap_or((256usize << 20).min(budget / 16));
    // Host read buffers: the prefetch cap in flight plus one group of
    // synchronous misses, which the cache reads in groups of the same size.
    let prefetch = 2 * req
        .prefetch
        .unwrap_or(DEFAULT_PREFETCH_BYTES.min(budget / 32));
    let kv = m.kv_bytes_per_token * max_context;
    let state = 2 * (m.state_bytes + kv);
    let snapshots = prefix_slots * (m.state_bytes + kv);
    let fixed = m.host + m.dense + state + snapshots + mlx_cache + prefetch + OVERHEAD_BYTES;

    let fits = |rows: usize| -> Option<usize> {
        let scratch = scratch_bytes(m, rows);
        let need = min_records(m) * m.record_expert;
        budget
            .checked_sub(fixed + scratch)
            .filter(|&left| left >= need)
    };
    let chunk = match req.prefill_chunk {
        Some(c) => fits(c).map(|_| c),
        None => CHUNKS.iter().copied().find(|&c| fits(c).is_some()),
    };
    let Some(prefill_chunk) = chunk else {
        let rows = req.prefill_chunk.unwrap_or(*CHUNKS.last().expect("chunks"));
        return Err(Error::InvalidConfig(format!(
            "TACHYON_MEM_BUDGET={:.2} GB is too small: host {:.2} + dense {:.2} + state {:.2} (max context {max_context}) \
             + snapshots {:.2} ({prefix_slots} slots) + mlx cache {:.2} + prefetch {:.2} + overhead {:.2} \
             + scratch {:.2} at chunk {rows} and {:.2} GB of expert slots (top-k per layer) need {:.2} GB; \
             lower TACHYON_MAX_CONTEXT / TACHYON_PREFIX_SLOTS / TACHYON_PREFILL_CHUNK or raise the budget",
            gb(budget),
            gb(m.host),
            gb(m.dense),
            gb(state),
            gb(snapshots),
            gb(mlx_cache),
            gb(prefetch),
            gb(OVERHEAD_BYTES),
            gb(scratch_bytes(m, rows)),
            gb(min_records(m) * m.record_expert),
            gb(fixed + scratch_bytes(m, rows) + min_records(m) * m.record_expert),
        )));
    };
    let scratch = scratch_bytes(m, prefill_chunk);
    let experts = budget - fixed - scratch;
    let union = union_records(m, prefill_chunk);
    // An arena slot holds a whole record either way, so pinned layer sides
    // only save read bytes, at the cost of slots: opt-in.
    let side_mode = req.side_mode.unwrap_or(SideMode::Expert);
    let record = m.record_expert;
    let pinned = match side_mode {
        SideMode::Layer => m.total_side,
        SideMode::Expert => 0,
    };
    if experts < pinned + min_records(m) * record {
        return Err(Error::InvalidConfig(format!(
            "TACHYON_MOE_SIDE=layer needs {:.2} GB of side stacks plus {:.2} GB of expert slots; \
             the expert cache has {:.2} GB",
            gb(pinned),
            gb(min_records(m) * record),
            gb(experts)
        )));
    }
    Ok(Plan {
        budget,
        host: m.host,
        dense: m.dense,
        state,
        snapshots,
        scratch,
        mlx_cache,
        prefetch,
        overhead: OVERHEAD_BYTES,
        experts,
        side_mode,
        prefill_chunk,
        prefix_slots,
        max_context,
        union,
        capacity: (experts - pinned) / record.max(1),
        layers: m.n_layers,
        layer_experts: m.n_experts,
        full_budget: budget - experts + pinned + m.n_layers * m.n_experts * record,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B's numbers (dense measured on the M-series run).
    fn qwen4() -> ModelSizes {
        ModelSizes {
            dense: 1_600_000_000,
            record_expert: 3 * 524_288 + 6 * 32_768,
            record_layer: 3 * 524_288,
            total_side: 40 * 256 * 6 * 32_768,
            n_experts: 256,
            top_k: 8,
            n_layers: 40,
            kv_bytes_per_token: 10 * 2 * 2 * 256 * 2,
            state_bytes: 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2),
            context_cap: 2048,
            host: 0,
        }
    }

    fn req(gb: f64) -> BudgetRequest {
        BudgetRequest {
            budget: (gb * 1e9) as usize,
            ..Default::default()
        }
    }

    fn total(p: &Plan) -> usize {
        p.host
            + p.dense
            + p.state
            + p.snapshots
            + p.scratch
            + p.mlx_cache
            + p.prefetch
            + p.overhead
            + p.experts
    }

    #[test]
    fn the_parts_sum_to_the_budget() {
        for gb in [3.0, 8.0, 16.0, 40.0] {
            let p = plan(&req(gb), &qwen4()).expect("plan");
            eprintln!("{gb} GB: {}", p.summary());
            assert_eq!(total(&p), p.budget, "{}", p.summary());
            assert!(p.capacity >= min_records(&qwen4()), "{}", p.summary());
        }
    }

    #[test]
    fn sides_stream_per_expert_unless_layer_sides_are_asked_for() {
        let small = plan(&req(3.0), &qwen4()).unwrap();
        assert_eq!(small.side_mode, SideMode::Expert, "{}", small.summary());
        let large = plan(&req(16.0), &qwen4()).unwrap();
        assert_eq!(large.side_mode, SideMode::Expert, "{}", large.summary());
        assert_eq!(large.prefill_chunk, 2048);
        assert!(large.capacity > 6000, "{}", large.summary());
        let mut r = req(16.0);
        r.side_mode = Some(SideMode::Layer);
        let pinned = plan(&r, &qwen4()).unwrap();
        assert_eq!(pinned.side_mode, SideMode::Layer);
        assert!(pinned.capacity < large.capacity, "{}", pinned.summary());
    }

    #[test]
    fn the_chunk_shrinks_to_fit_and_an_explicit_one_is_kept() {
        let small = plan(&req(3.0), &qwen4()).unwrap();
        assert!(small.prefill_chunk < 2048, "{}", small.summary());
        let mut r = req(16.0);
        r.prefill_chunk = Some(256);
        assert_eq!(plan(&r, &qwen4()).unwrap().prefill_chunk, 256);
    }

    #[test]
    fn the_host_part_comes_out_of_the_expert_cache() {
        let mut m = qwen4();
        let without = plan(&req(8.0), &m).unwrap();
        m.host = 1_000_000_000;
        let with = plan(&req(8.0), &m).unwrap();
        assert_eq!(total(&with), with.budget);
        assert_eq!(
            without.experts - with.experts,
            1_000_000_000,
            "{}",
            with.summary()
        );
    }

    #[test]
    fn the_full_budget_holds_every_expert() {
        let m = qwen4();
        let part = plan(&req(16.0), &m).unwrap();
        assert!(!part.holds_all(), "{}", part.summary());
        assert!(part.full_budget > part.budget, "{}", part.summary());
        let full = plan(
            &BudgetRequest {
                budget: part.full_budget,
                ..Default::default()
            },
            &m,
        )
        .unwrap();
        assert!(full.holds_all(), "{}", full.summary());
        assert_eq!(full.full_budget, part.full_budget);
        let less = plan(
            &BudgetRequest {
                budget: part.full_budget - m.record_expert,
                ..Default::default()
            },
            &m,
        )
        .unwrap();
        assert!(!less.holds_all(), "{}", less.summary());
    }

    #[test]
    fn warnings_name_experts_on_disk_and_gpu_memory_past_the_working_set() {
        let part = plan(&req(16.0), &qwen4()).unwrap();
        let w = part.warnings(None);
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("TACHYON_MEM_BUDGET="), "{w:?}");
        let full = plan(&req(30.0), &qwen4()).unwrap();
        assert!(full.warnings(None).is_empty());
        assert!(full.warnings(Some(full.gpu_bytes())).is_empty());
        let w = full.warnings(Some(full.gpu_bytes() - 1));
        assert_eq!(w.len(), 1, "{w:?}");
        assert!(w[0].contains("Metal recommends"), "{w:?}");
    }

    #[test]
    fn too_small_a_budget_fails_with_the_breakdown() {
        let err = plan(&req(1.5), &qwen4()).unwrap_err().to_string();
        assert!(err.contains("too small"), "{err}");
        assert!(err.contains("dense 1.60"), "{err}");
        let mut r = req(3.0);
        r.max_context = Some(1 << 20);
        assert!(
            plan(&r, &qwen4()).is_err(),
            "a 1M-token KV reserve cannot fit 3 GB"
        );
    }

    #[test]
    fn qsa_lifts_the_context_cap_to_the_default_reserve() {
        assert_eq!(context_cap(2048, 0, false), 2048);
        assert_eq!(context_cap(2048, 8192, false), 8192);
        assert_eq!(context_cap(2048, 1024, false), 2048);
        assert_eq!(context_cap(2048, 0, true), usize::MAX);
        let mut m = qwen4();
        let short = plan(&req(8.0), &m).unwrap();
        m.context_cap = context_cap(2048, 0, true);
        for gb in [6.0, 8.0, 16.0] {
            let p = plan(&req(gb), &m).unwrap();
            eprintln!("{gb} GB, QSA: {}", p.summary());
            assert_eq!(p.max_context, DEFAULT_MAX_CONTEXT, "{}", p.summary());
            assert_eq!(total(&p), p.budget, "{}", p.summary());
        }
        let long = plan(&req(8.0), &m).unwrap();
        assert!(
            long.experts < short.experts,
            "{} vs {}",
            long.summary(),
            short.summary()
        );
        let mut r = req(8.0);
        r.max_context = Some(2048);
        assert_eq!(
            plan(&r, &m).unwrap(),
            short,
            "TACHYON_MAX_CONTEXT still wins"
        );
    }

    #[test]
    fn forcing_layer_sides_into_a_small_budget_is_an_error() {
        let mut r = req(3.0);
        r.side_mode = Some(SideMode::Layer);
        assert!(plan(&r, &qwen4()).is_err());
    }
}
