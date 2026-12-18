//! Fat-free mode: `TACHYON_MEM_BUDGET=<GB>` bounds what the process holds
//! for the model, and the rest of the checkpoint is streamed from disk.
//!
//! The planner itself is pure integer math in
//! [`tachyon_core::memory_plan`] (read its docs for what the budget covers),
//! so tools without MLX, like the desktop app's model board, apply the same
//! numbers. This module adds what needs the MLX build: the environment
//! knobs, the sizes read from a loaded model and this process's footprint.

use tachyon_core::Error;
use tachyon_core::config::LayerType;
pub use tachyon_core::memory_plan::{
    ACT_BYTES_PER_ROW, BudgetRequest, DEFAULT_MAX_CONTEXT, ModelSizes, OVERHEAD_BYTES, Plan,
    context_cap, min_records,
};

use super::config::Qwen4Config;
use super::moe_cache::{ExpertLayout, SideMode};

type R<T> = Result<T, Error>;

fn env_usize(name: &str) -> R<Option<usize>> {
    match std::env::var(name) {
        Ok(v) if !v.is_empty() => v
            .parse::<usize>()
            .map(Some)
            .map_err(|_| Error::InvalidConfig(format!("{name}={v} is not a count"))),
        _ => Ok(None),
    }
}

/// `TACHYON_MEM_BUDGET` (GB, required for fat-free mode), plus the knobs
/// the plan would otherwise pick: `TACHYON_MAX_CONTEXT`,
/// `TACHYON_PREFILL_CHUNK`, `TACHYON_PREFIX_SLOTS`, `TACHYON_CACHE_LIMIT_MB`,
/// `TACHYON_MOE_PREFETCH_MB`, `TACHYON_MOE_SIDE`.
pub fn request_from_env() -> R<Option<BudgetRequest>> {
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
    Ok(Some(BudgetRequest {
        budget: (gb * 1e9) as usize,
        max_context: env_usize("TACHYON_MAX_CONTEXT")?,
        prefill_chunk: env_usize("TACHYON_PREFILL_CHUNK")?.map(|c| c.max(1)),
        prefix_slots: env_usize("TACHYON_PREFIX_SLOTS")?,
        mlx_cache: env_usize("TACHYON_CACHE_LIMIT_MB")?.map(|mb| mb << 20),
        prefetch: env_usize("TACHYON_MOE_PREFETCH_MB")?.map(|mb| mb << 20),
        side_mode: SideMode::from_env(),
    }))
}

/// KV bytes per token and recurrent state bytes one request holds.
pub fn per_request_bytes(cfg: &Qwen4Config) -> (usize, usize) {
    per_request_bytes_with(cfg, 16)
}

/// [`per_request_bytes`] for `kv_bits` (8 stores completed blocks as int8
/// with f32 per-block per-head scales, 16 keeps bf16).
pub fn per_request_bytes_with(cfg: &Qwen4Config, kv_bits: u8) -> (usize, usize) {
    let full = cfg
        .layer_types
        .iter()
        .filter(|t| **t == LayerType::FullAttention)
        .count();
    let linear = cfg.layer_types.len() - full;
    // Keys and values, `[1, kv_heads, len, head_dim]` each; int8 adds two f32
    // scales per head per 256-token block (rounded up per token so admission
    // never undercounts them).
    let (item, scale_bytes) = if kv_bits == 8 {
        let per_block = full * 2 * cfg.n_kv_heads * 4;
        (1, per_block.div_ceil(crate::qwen4::cache::KV_BLOCK))
    } else {
        (2, 0)
    };
    let kv_bytes_per_token = full * 2 * cfg.n_kv_heads * cfg.head_dim * item + scale_bytes;
    let la = &cfg.linear;
    let conv_dim = 2 * la.num_key_heads * la.key_head_dim + la.num_value_heads * la.value_head_dim;
    // f32 `[1, Hv, Dv, Dk]` recurrent state plus the bf16 conv tail.
    let gdn = la.num_value_heads * la.value_head_dim * la.key_head_dim * 4
        + la.conv_kernel_dim.saturating_sub(1) * conv_dim * 2;
    // PLE short-conv tails, counted at f32 hidden width (an upper bound).
    let ple: usize = cfg.ple.iter().map(|p| p.state_len * cfg.hidden * 4).sum();
    // Int8 mode also keeps at least one bf16 tail block per full-attention
    // layer: the partial block (or a spare row while the cache is aligned).
    let tail = if kv_bits == 8 {
        full * crate::qwen4::cache::KV_BLOCK * 2 * cfg.n_kv_heads * cfg.head_dim * 2
    } else {
        0
    };
    (kv_bytes_per_token, linear * gdn + ple + tail)
}

/// The plan's inputs from the config and the expert layout; `dense` is
/// measured or estimated by the caller.
pub fn sizes_from_model(
    cfg: &Qwen4Config,
    layout: &ExpertLayout,
    dense: usize,
    context_cap: usize,
    host: usize,
    kv_bits: u8,
) -> R<ModelSizes> {
    let (kv_bytes_per_token, state_bytes) = per_request_bytes_with(cfg, kv_bits);
    Ok(ModelSizes {
        dense,
        record_expert: layout.max_record_bytes(SideMode::Expert)?,
        record_layer: layout.max_record_bytes(SideMode::Layer)?,
        total_side: layout.total_side_bytes()? as usize,
        n_experts: cfg.n_experts,
        top_k: cfg.top_k,
        n_layers: layout.layers(),
        kv_bytes_per_token,
        state_bytes,
        context_cap,
        host,
    })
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

/// Split `req.budget` over the model; see [`tachyon_core::memory_plan::plan`].
pub fn plan(req: &BudgetRequest, m: &ModelSizes) -> R<Plan> {
    tachyon_core::memory_plan::plan(req, m).map_err(Error::InvalidConfig)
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
    fn int8_kv_bits_halve_the_kv_bytes_per_token() {
        let cfg = Qwen4Config::from_json_str(include_str!("golden/qwen4_35b_config.json"))
            .expect("config");
        let (bf16_kv, bf16_state) = per_request_bytes_with(&cfg, 16);
        let (int8_kv, int8_state) = per_request_bytes_with(&cfg, 8);
        assert!(bf16_kv > 0);
        // One bf16 tail block per full-attention layer is charged in state.
        assert_eq!(
            int8_state - bf16_state,
            10 * crate::qwen4::cache::KV_BLOCK * 2 * cfg.n_kv_heads * cfg.head_dim * 2
        );
        assert!(
            int8_kv * 2 <= bf16_kv + 4096,
            "int8 {int8_kv} vs bf16 {bf16_kv}"
        );
        assert!(int8_kv * 100 >= bf16_kv * 49);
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
