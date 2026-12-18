//! Reading a checkpoint's headers into the numbers [`super`] plans with. This
//! half needs the MLX build's model crate, so it is the only part of the plan
//! that is gated on `mlx`.

use std::path::Path;

use tachyon_core::config::LayerType;
use tachyon_engine::decode::{DEFAULT_PREFILL_CHUNK, MAX_PREFILL_CHUNK};
use tachyon_model::load::aligned::Sidecar;
use tachyon_model::load::{SanitizeOptions, Store, WeightMap, load_dir, sanitize};
use tachyon_model::qwen4::Qwen4Config;
use tachyon_model::qwen4::budget::{
    ACT_BYTES_PER_ROW, DEFAULT_MAX_CONTEXT, ModelSizes, OVERHEAD_BYTES, Plan as Split, context_cap,
    process_footprint, request_from_env, sizes_from_model,
};
use tachyon_model::qwen4::moe_cache::{ExpertLayout, SideMode};
use tachyon_model::qwen4::weights::{MMAP_MIN_BYTES, weights_mmap_enabled};

use super::{Budgeted, Machine, Plan, PlanError, Resident, machine};

/// MLX's cache of freed buffers without `TACHYON_CACHE_LIMIT_MB`, as the
/// engine caps it ([`tachyon_engine::decode`]).
const DEFAULT_CACHE_MB: usize = 1024;

/// What the checkpoint's headers say it needs, and the bytes of its routed
/// experts (the part a budget can keep on disk).
struct Sizes {
    model: ModelSizes,
    expert_bytes: usize,
}

/// The split over `TACHYON_MEM_BUDGET`, with what it keeps of the experts.
fn budgeted(split: Split, sizes: &Sizes, drafter: usize) -> Budgeted {
    let m = &sizes.model;
    let records = split.layers * split.layer_experts;
    let records_resident = split.capacity.min(records);
    let (record, pinned) = match split.side_mode {
        SideMode::Layer => (m.record_layer, m.total_side),
        SideMode::Expert => (m.record_expert, 0),
    };
    Budgeted {
        budget: split.budget,
        dense: split.dense,
        expert_bytes: sizes.expert_bytes,
        resident_experts: (pinned + records_resident * record).min(sizes.expert_bytes),
        drafter,
        records,
        records_resident,
        kv: m.kv_bytes_per_token * split.max_context,
        state: split.state,
        snapshots: split.snapshots,
        scratch: split.scratch,
        mlx_cache: split.mlx_cache,
        prefetch: split.prefetch,
        overhead: split.overhead,
        host: split.host,
        max_context: split.max_context,
        prefill_chunk: split.prefill_chunk,
        prefix_slots: split.prefix_slots,
        warnings: split.warnings(tachyon_mlx::recommended_working_set()),
    }
}

/// Every weight resident, from the model sizes and the knobs the engine reads.
fn resident(sizes: &Sizes, mapped: usize, drafter: usize) -> Resident {
    let m = &sizes.model;
    let max_context = m.context_cap.clamp(1, DEFAULT_MAX_CONTEXT);
    let prefix_slots = prefix_slots();
    let kv = m.kv_bytes_per_token * max_context;
    let prefill_chunk = prefill_chunk();
    Resident {
        dense: m.dense,
        expert_bytes: sizes.expert_bytes,
        mapped,
        drafter,
        host: m.host,
        records: m.n_layers * m.n_experts,
        kv,
        state: 2 * (m.state_bytes + kv),
        snapshots: prefix_slots * (m.state_bytes + kv),
        scratch: prefill_chunk * ACT_BYTES_PER_ROW,
        mlx_cache: cache_limit(),
        overhead: OVERHEAD_BYTES,
        max_context,
        prefill_chunk,
        prefix_slots,
    }
}

/// PLE n-gram tables the loader reads through a host file instead of MLX
/// (`TACHYON_PLE_HOST`, on by default): 11.5 GB of the checkpoint that is never
/// device memory. `TACHYON_PLE_HOST=0` keeps them on the device, so they count.
fn host_mapped_bytes(map: &WeightMap, host_rows: bool) -> u64 {
    if !host_rows {
        return 0;
    }
    map.tensors
        .iter()
        .filter(|(name, _)| name.contains(".ngram_embedding."))
        .map(|(_, view)| view.nbytes())
        .sum()
}

/// Bytes of device weights the loader serves as file-backed views with
/// `TACHYON_WEIGHTS_MMAP=1` (macOS): large single-segment tensors, at an
/// address their dtype allows or that the aligned sidecar holds a copy of.
/// The loader copies the rest.
fn mapped_bytes(map: &WeightMap, host_rows: bool, sidecar: Option<&Sidecar>) -> u64 {
    map.tensors
        .iter()
        .filter(|(name, _)| !host_rows || !name.contains(".ngram_embedding."))
        .filter_map(|(_, view)| {
            let [seg] = view.segments.as_slice() else {
                return None;
            };
            if seg.len < MMAP_MIN_BYTES {
                return None;
            }
            let aligned = seg.offset.is_multiple_of(view.dtype.bytes() as u64)
                || sidecar.is_some_and(|s| {
                    matches!(s.locate(seg.file, seg.offset, seg.len), Ok(Some(_)))
                });
            aligned.then_some(seg.len)
        })
        .sum()
}

/// The aligned sidecar the loader would open with `TACHYON_WEIGHTS_MMAP=1`:
/// `TACHYON_WEIGHTS_ALIGNED`, else `<checkpoint>/.tachyon-aligned`. One that is
/// stale or damaged is ignored there, so it is here.
fn open_sidecar(store: &Store) -> Option<Sidecar> {
    let dir = std::env::var_os("TACHYON_WEIGHTS_ALIGNED")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| store.dir.join(".tachyon-aligned"));
    Sidecar::open(&dir, store).ok().flatten()
}

/// The draft model the engine loads next to the checkpoint: `TACHYON_DFLASH`,
/// else `TACHYON_MTP`, the same precedence as the loader. Its on-disk size is
/// an upper bound of what it holds: `TACHYON_DFLASH_BITS` below 16 quantizes
/// its projections at load.
fn drafter_bytes() -> (usize, Option<String>) {
    let dir = ["TACHYON_DFLASH", "TACHYON_MTP"]
        .into_iter()
        .find_map(|name| std::env::var_os(name).filter(|v| !v.is_empty()));
    let Some(dir) = dir else {
        return (0, None);
    };
    let dir = std::path::PathBuf::from(dir);
    let bytes = std::fs::read_dir(&dir).map(|entries| {
        entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
            .filter_map(|e| e.metadata().ok())
            .map(|m| m.len() as usize)
            .sum::<usize>()
    });
    match bytes {
        Ok(bytes) if bytes > 0 => (bytes, None),
        _ => (
            0,
            Some(format!(
                "the draft model directory {} has no readable .safetensors files; the plan does not count it",
                dir.display()
            )),
        ),
    }
}

fn context_for(cfg: &Qwen4Config, map: &WeightMap) -> usize {
    context_cap(cfg.indexer_budget, dense_long_cap(), qsa_active(cfg, map))
}

/// `TACHYON_DENSE_LONG`, as the model reads it.
fn dense_long_cap() -> usize {
    match std::env::var("TACHYON_DENSE_LONG") {
        Ok(v) if v == "1" => usize::MAX,
        Ok(v) => v.parse().unwrap_or(0),
        Err(_) => 0,
    }
}

/// Every full-attention layer has its QSA indexer and QSA is on.
fn qsa_active(cfg: &Qwen4Config, map: &WeightMap) -> bool {
    if !tachyon_model::qwen4::qsa::enabled() {
        return false;
    }
    let mut full = 0;
    for (index, layer) in cfg.layer_types.iter().enumerate() {
        if *layer != LayerType::FullAttention {
            continue;
        }
        full += 1;
        if map
            .get(&format!(
                "model.layers.{index}.self_attn.indexer.index_qk_proj.weight"
            ))
            .is_none()
        {
            return false;
        }
    }
    full > 0
}

/// `TACHYON_PREFILL_CHUNK`, as the engine reads it.
fn prefill_chunk() -> usize {
    match std::env::var("TACHYON_PREFILL_CHUNK") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if (1..=MAX_PREFILL_CHUNK).contains(&n) => n,
            Ok(n) if n > MAX_PREFILL_CHUNK => MAX_PREFILL_CHUNK,
            _ => DEFAULT_PREFILL_CHUNK,
        },
        Err(_) => DEFAULT_PREFILL_CHUNK,
    }
}

/// Prefix snapshots the engine keeps without a budget (`TACHYON_PREFIX_SLOTS`,
/// default 8), none with `TACHYON_PREFIX=0`.
fn prefix_slots() -> usize {
    if std::env::var("TACHYON_PREFIX").is_ok_and(|v| v == "0") {
        return 0;
    }
    std::env::var("TACHYON_PREFIX_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8)
        .max(1)
}

/// `TACHYON_CACHE_LIMIT_MB` (default 1024), as the engine reads it.
fn cache_limit() -> usize {
    std::env::var("TACHYON_CACHE_LIMIT_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_MB)
        << 20
}

/// The checkpoint's header problems are the planner's gaps, not verdicts: they
/// map to [`PlanError::Unavailable`].
fn gap(error: impl std::fmt::Display) -> PlanError {
    PlanError::Unavailable(error.to_string())
}

/// Read the checkpoint's headers and split the plan.
pub fn resolve(dir: &Path) -> Result<Plan, PlanError> {
    let cfg = Qwen4Config::from_dir(dir).map_err(gap)?;
    let store = load_dir(dir).map_err(|e| gap(format!("{}: {e}", dir.display())))?;
    let map = sanitize(&store, &SanitizeOptions::default())
        .map_err(|e| gap(format!("{}: {e}", dir.display())))?;
    let layout = ExpertLayout::from_store(&store, &map, &cfg).map_err(gap)?;
    let expert_bytes = usize::try_from(
        layout
            .total_weight_bytes()
            .map_err(gap)?
            .checked_add(layout.total_side_bytes().map_err(gap)?)
            .ok_or_else(|| gap("the checkpoint's expert bytes overflow"))?,
    )
    .map_err(|_| gap("the checkpoint's expert bytes do not fit this build"))?;
    let host_rows = std::env::var("TACHYON_PLE_HOST").map_or(true, |v| v != "0");
    let dense = usize::try_from(
        map.total_bytes
            .saturating_sub(expert_bytes as u64)
            .saturating_sub(host_mapped_bytes(&map, host_rows)),
    )
    .map_err(|_| gap("the checkpoint's dense bytes do not fit this build"))?;
    let host = process_footprint().unwrap_or(0);
    let sizes = sizes_from_model(
        &cfg,
        &layout,
        dense,
        context_for(&cfg, &map),
        host,
        tachyon_model::qwen4::cache::kv_bits_from_env(),
    )
    .map_err(gap)?;
    let sizes = Sizes {
        model: sizes,
        expert_bytes,
    };
    let machine = machine();
    let (drafter, drafter_note) = drafter_bytes();
    let mut plan = plan_for(&sizes, (&store, &map), host_rows, drafter, machine)?;
    plan.warnings.extend(drafter_note);
    Ok(plan)
}

fn plan_for(
    sizes: &Sizes,
    (store, map): (&Store, &WeightMap),
    host_rows: bool,
    drafter: usize,
    machine: Machine,
) -> Result<Plan, PlanError> {
    // A malformed knob is the user's to fix, and the loader would reject it
    // too; a budget the model cannot fit is a computed verdict.
    match request_from_env().map_err(|e| PlanError::Invalid(e.to_string()))? {
        Some(request) => {
            let split = tachyon_model::qwen4::budget::plan(&request, &sizes.model)
                .map_err(|e| PlanError::DoesNotFit(e.to_string()))?;
            Ok(Plan::budgeted(budgeted(split, sizes, drafter), machine))
        }
        None => {
            let mapped = if weights_mmap_enabled() {
                usize::try_from(mapped_bytes(map, host_rows, open_sidecar(store).as_ref()))
                    .unwrap_or(0)
            } else {
                0
            };
            Ok(Plan::resident(resident(sizes, mapped, drafter), machine))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tachyon_model::qwen4::budget::BudgetRequest;

    /// Qwen4-35B-A3B's numbers, as `budget.rs` tests them.
    fn sizes() -> Sizes {
        Sizes {
            model: ModelSizes {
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
            },
            expert_bytes: 40 * 256 * (3 * 524_288 + 6 * 32_768),
        }
    }

    fn view(bytes: &[u64]) -> tachyon_model::load::TensorView {
        view_at(bytes, 0)
    }

    fn view_at(bytes: &[u64], offset: u64) -> tachyon_model::load::TensorView {
        tachyon_model::load::TensorView {
            dtype: tachyon_core::DType::U32,
            shape: vec![bytes.iter().map(|b| (b / 4) as usize).sum()],
            segments: bytes
                .iter()
                .map(|b| tachyon_model::load::Segment {
                    file: 0,
                    offset,
                    len: *b,
                })
                .collect(),
            fold: Default::default(),
        }
    }

    fn weight_map(entries: Vec<(&str, tachyon_model::load::TensorView)>) -> WeightMap {
        let total_bytes = entries.iter().map(|(_, v)| v.nbytes()).sum();
        WeightMap {
            total_bytes,
            tensors: entries.into_iter().map(|(n, v)| (n.into(), v)).collect(),
            source_tensors: 4,
            skipped_vision: 0,
            skipped_vision_bytes: 0,
            merged: 1,
        }
    }

    #[test]
    fn host_mapped_ngram_tables_are_not_device_memory() {
        let map = weight_map(vec![
            (
                "model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                view(&[100, 200]),
            ),
            (
                "model.layers.1.ple.ple_embedding.ngram_embedding.scales",
                view(&[10]),
            ),
            ("model.layers.1.ple.key_proj.weight", view(&[7])),
        ]);
        assert_eq!(host_mapped_bytes(&map, true), 310);
        assert_eq!(host_mapped_bytes(&map, false), 0);
    }

    #[test]
    fn only_large_aligned_single_segment_tensors_are_mapped() {
        let big = 4 << 20;
        let map = weight_map(vec![
            ("a.weight", view(&[big])),
            // Copied: spread over two segments.
            ("b.weight", view(&[big, big])),
            // Copied: below the mapping threshold.
            ("c.weight", view(&[4096])),
            // Copied: its dtype (4 bytes) does not divide the offset.
            ("d.weight", view_at(&[big], 2)),
            ("e.ngram_embedding.weight", view(&[big])),
        ]);
        assert_eq!(mapped_bytes(&map, true, None), big);
        assert_eq!(mapped_bytes(&map, false, None), 2 * big);
    }

    #[test]
    fn a_budgeted_plan_keeps_the_sum_inside_the_budget() {
        let sizes = sizes();
        let request = BudgetRequest {
            budget: 8_000_000_000,
            ..Default::default()
        };
        let split = tachyon_model::qwen4::budget::plan(&request, &sizes.model).unwrap();
        let plan = Plan::budgeted(budgeted(split, &sizes, 0), Machine::default());
        assert!(plan.fits, "{}", plan.summary());
        assert!(plan.total <= plan.budget, "{}", plan.summary());
        assert_eq!(plan.records, 40 * 256);
        assert!(plan.records_resident < plan.records, "{}", plan.summary());
        assert!(plan.streamed_weights > 0, "{}", plan.summary());
        assert!(plan.summary().contains("read on demand"));
        assert_eq!(
            plan.streamed_weights,
            plan.dense + sizes.expert_bytes - plan.resident_weights
        );
    }

    #[test]
    fn an_over_budget_resident_plan_names_the_number_and_the_flag() {
        let mut sizes = sizes();
        // A 32 GB checkpoint on a 16 GB machine.
        sizes.expert_bytes = 30_500_000_000;
        let machine = Machine {
            total: Some(16_000_000_000),
            available: None,
        };
        let plan = Plan::resident(resident(&sizes, 0, 0), machine);
        assert!(!plan.fits);
        assert_eq!(plan.records_resident, plan.records);
        let failure = plan.failure();
        assert!(failure.contains("32.1"), "{failure}");
        assert!(failure.contains("14.00"), "{failure}");
        assert!(failure.contains("TACHYON_MEM_BUDGET"), "{failure}");
    }

    #[test]
    fn the_context_sets_the_kv_bytes() {
        let mut sizes = sizes();
        sizes.model.context_cap = 8192;
        let plan = Plan::resident(resident(&sizes, 0, 0), Machine::default());
        assert_eq!(plan.max_context, 8192);
        assert_eq!(plan.kv, sizes.model.kv_bytes_per_token * 8192);
        assert!(
            plan.summary().contains("KV at 8192 tokens"),
            "{}",
            plan.summary()
        );
    }
}
