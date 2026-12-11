//! Hot-set expert cache for the routed (`switch_mlp`) experts.
//!
//! The 18.12 GB of routed experts is 92% of the Qwen4 checkpoint and cannot be
//! resident under a small budget. This module keeps a per-layer share of the
//! experts on the device and reads the rest from the checkpoint on demand.
//!
//! Each layer owns a slot arena: per projection one `[slots, out, packed]`
//! array (weights, scales, biases) with the layout of the resident
//! `[experts, out, packed]` tensors, so the same kernels read it with slot
//! numbers in place of expert ids. A one-position step runs the fused decode
//! kernels straight on the arena: the router's ids go through a device table
//! (`expert -> slot`) and only a miss involves the host
//! ([`ExpertCache::device_slots`], [`ExpertCache::step_slots`], and the
//! verification loop in `Model::decode_fused`). A longer step (prefill,
//! verify rows) stacks the union of its experts from the arena plus
//! transient copies of the misses the policy does not keep
//! ([`ExpertCache::prepare`]) and runs the resident path's gather over it.
//! Either way each routed row is the same quantized product against the same
//! packed expert, so the output is bit-identical to the resident path.
//!
//! The budget is split evenly over the layers ([`ExpertCache::quotas`]); it
//! can change at any time ([`ExpertCache::set_budget`]). Inside a layer the
//! replacement policy ([`Policy`], `TACHYON_MOE_POLICY`) is LRU by default,
//! or LFU with an exponentially decayed count. Decode routing is mostly
//! recency: replayed on a 512-token routing trace, LRU's decode hit rate is
//! 0.874 at 77 slots a layer against 0.838 for LFU with a 512-position
//! half-life, and the two meet from about 134 slots.
//!
//! Disk path ([`tachyon_io`]): one reader pool over the shards, opened with
//! the page cache bypassed (a streamed expert is copied into a device buffer
//! right away; a page-cache copy would double its footprint). All misses of
//! one layer go out as one batch, so adjacent experts coalesce into large
//! reads. With a router lookahead, layer `l` scores layer `l + depth`'s router
//! on its own MoE input and queues the predicted experts at low priority;
//! when layer `l + depth` arrives, a miss that is still queued is promoted.
//!
//! The default path never touches this module: [`SwitchGlu`] holds a resident
//! [`QuantLinear`] and only stores `cache: None`. `TACHYON_MEM_BUDGET` (see
//! [`super::budget`]) swaps the switch to a zero-expert placeholder and routes
//! through the cache.
//!
//! [`SwitchGlu`]: super::layers::SwitchGlu
//! [`QuantLinear`]: super::weights::QuantLinear

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tachyon_core::{DType, Error};
use tachyon_io::{CacheMode, Chunk, IoPool, IoStats, Priority, ReadFile, Segment, Ticket};
use tachyon_mlx::MlxArray;

use crate::load::{Store, TensorView, WeightMap};

use super::config::Qwen4Config;
use super::weights::{QuantLinear, i32_bytes};

pub type R<T> = Result<T, Error>;

/// Projection slots inside one expert record.
pub const PROJ_GATE: usize = 0;
pub const PROJ_UP: usize = 1;
pub const PROJ_DOWN: usize = 2;
const PROJS: [usize; 3] = [PROJ_GATE, PROJ_UP, PROJ_DOWN];

/// Bytes one expert cache holds until [`ExpertCache::set_budget`] sizes it.
///
/// 8.6 GB leaves ~1.6 GB for the dense weights under the 16 GB profile's
/// ~10.5 GB working set.
pub const DEFAULT_CACHE_BYTES: usize = 8_600_000_000;

fn io_error(context: &str, e: std::io::Error) -> Error {
    Error::Io(format!("{context}: {e}"))
}

fn load_error(context: &str, e: crate::load::LoadError) -> Error {
    Error::Io(format!("{context}: {e}"))
}

fn dtype_from_name(name: &str) -> DType {
    match name {
        "bfloat16" => DType::BF16,
        "float16" => DType::F16,
        "int32" => DType::I32,
        "uint32" => DType::U32,
        _ => DType::F32,
    }
}

/// Where a record's scales/biases come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideMode {
    /// Each layer's full scales/biases stacks (~50 MB a layer, ~2 GB for 40
    /// layers) are read once and stay resident; a record holds only its
    /// packed weights, so a miss is three large reads.
    Layer,
    /// Every record carries its own scales/biases rows. Nothing is pinned per
    /// layer, so the budget can go below the stacks' 2 GB; a miss costs six
    /// extra small reads (~192 KB together).
    Expert,
}

impl SideMode {
    /// `TACHYON_MOE_SIDE=layer|expert`; unset means "let the budget decide".
    pub fn from_env() -> Option<Self> {
        match std::env::var("TACHYON_MOE_SIDE").ok()?.as_str() {
            "layer" => Some(Self::Layer),
            "expert" => Some(Self::Expert),
            _ => None,
        }
    }
}

/// Shape, dtype and quant parameters of one expert's projection. The leading
/// expert axis is absent from the stored shapes (they are `[out, packed]`).
#[derive(Clone, Debug)]
pub struct ProjMeta {
    pub weight_shape: Vec<usize>,
    pub weight_dtype: DType,
    pub scales_shape: Vec<usize>,
    pub scales_dtype: DType,
    pub biases: Option<(Vec<usize>, DType)>,
    pub group_size: i32,
    pub bits: i32,
    pub mode: String,
}

impl ProjMeta {
    fn from_views(
        weight: &TensorView,
        scales: &TensorView,
        biases: Option<&TensorView>,
    ) -> R<Self> {
        let tail = |v: &TensorView| -> R<Vec<usize>> {
            if v.shape.len() != 3 {
                return Err(Error::InvalidConfig(format!(
                    "expert cache needs [expert, out, packed] tensors, got {:?}",
                    v.shape
                )));
            }
            Ok(v.shape[1..].to_vec())
        };
        Ok(Self {
            weight_shape: tail(weight)?,
            weight_dtype: weight.dtype,
            scales_shape: tail(scales)?,
            scales_dtype: scales.dtype,
            biases: match biases {
                Some(b) => Some((tail(b)?, b.dtype)),
                None => None,
            },
            group_size: 0,
            bits: 0,
            mode: String::new(),
        })
    }

    /// A `[0, out, packed]` stand-in: the right inner shape, no experts.
    pub fn placeholder(&self) -> R<QuantLinear> {
        let empty = |shape: &[usize], dtype: DType| -> R<MlxArray> {
            let mut s = vec![0usize];
            s.extend_from_slice(shape);
            MlxArray::from_bytes(&s, dtype, &[])
        };
        Ok(QuantLinear {
            weight: empty(&self.weight_shape, self.weight_dtype)?,
            scales: empty(&self.scales_shape, self.scales_dtype)?,
            biases: match &self.biases {
                Some((shape, dtype)) => Some(empty(shape, *dtype)?),
                None => None,
            },
            group_size: self.group_size,
            bits: self.bits,
            mode: self.mode.clone(),
        })
    }

    /// Decode a weight's checkpoint bytes into one `[out, packed]` matrix.
    pub fn into_weight(&self, bytes: &[u8]) -> R<MlxArray> {
        MlxArray::from_bytes(&self.weight_shape, self.weight_dtype, bytes)
    }

    fn weight_bytes(&self) -> usize {
        self.weight_shape.iter().product::<usize>() * self.weight_dtype.bytes()
    }

    fn side_bytes(&self) -> usize {
        self.scales_shape.iter().product::<usize>() * self.scales_dtype.bytes()
            + self
                .biases
                .as_ref()
                .map_or(0, |(s, d)| s.iter().product::<usize>() * d.bytes())
    }
}

/// One layer's full `scales` / `biases` stacks, resident in
/// [`SideMode::Layer`]. `[experts, out, in/group]`.
pub struct Side {
    pub scales: MlxArray,
    pub biases: Option<MlxArray>,
    pub bytes: usize,
}

/// Byte ranges of one projection of one layer.
#[derive(Clone, Debug)]
struct ProjLayout {
    /// Per expert.
    weight: Vec<Segment>,
    scales: Vec<Segment>,
    biases: Option<Vec<Segment>>,
    /// The whole `[experts, ...]` stacks.
    scales_full: Segment,
    biases_full: Option<Segment>,
    scales_full_shape: Vec<usize>,
    biases_full_shape: Option<Vec<usize>>,
    meta: ProjMeta,
}

/// Where every routed expert's bytes sit in the checkpoint files.
#[derive(Clone, Debug)]
pub struct ExpertLayout {
    paths: Vec<PathBuf>,
    /// `[layer][proj]`
    layers: Vec<Vec<ProjLayout>>,
    experts: usize,
}

fn io_segment(view: &TensorView) -> R<Segment> {
    match view.segments.as_slice() {
        [seg] => Ok(Segment {
            file: seg.file,
            offset: seg.offset,
            len: seg.len as usize,
        }),
        other => Err(Error::InvalidConfig(format!(
            "expert cache: a tensor stitched from {} segments",
            other.len()
        ))),
    }
}

fn per_expert(view: &TensorView) -> R<Vec<Segment>> {
    view.split_experts()
        .map_err(|e| load_error("expert cache: one expert tensor slice", e))?
        .iter()
        .map(io_segment)
        .collect()
}

fn proj_name(proj: usize) -> &'static str {
    match proj {
        PROJ_GATE => "gate_proj",
        PROJ_UP => "up_proj",
        _ => "down_proj",
    }
}

impl ExpertLayout {
    pub fn from_store(store: &Store, map: &WeightMap, cfg: &Qwen4Config) -> R<Self> {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for layer in 0..cfg.n_layers {
            let mut projs = Vec::with_capacity(3);
            for proj in PROJS {
                let base = format!("model.layers.{layer}.mlp.switch_mlp.{}", proj_name(proj));
                let get = |suffix: &str| -> R<TensorView> {
                    map.get(&format!("{base}.{suffix}"))
                        .cloned()
                        .ok_or_else(|| {
                            Error::InvalidConfig(format!("expert cache: missing {base}.{suffix}"))
                        })
                };
                let weight = get("weight")?;
                let scales = get("scales")?;
                let biases = map.get(&format!("{base}.biases")).cloned();
                let mut meta = ProjMeta::from_views(&weight, &scales, biases.as_ref())?;
                meta.group_size = cfg.quant.group_size as i32;
                meta.bits = cfg.quant.bits as i32;
                meta.mode = cfg.quant.mode.clone();
                let layout = ProjLayout {
                    weight: per_expert(&weight)?,
                    scales: per_expert(&scales)?,
                    biases: biases.as_ref().map(per_expert).transpose()?,
                    scales_full: io_segment(&scales)?,
                    biases_full: biases.as_ref().map(io_segment).transpose()?,
                    scales_full_shape: scales.shape.clone(),
                    biases_full_shape: biases.as_ref().map(|b| b.shape.clone()),
                    meta,
                };
                if layout.weight.len() != cfg.n_experts {
                    return Err(Error::InvalidConfig(format!(
                        "expert cache: layer {layer} has {} expert slices, config says {}",
                        layout.weight.len(),
                        cfg.n_experts
                    )));
                }
                projs.push(layout);
            }
            layers.push(projs);
        }
        Ok(Self {
            paths: store.shards.iter().map(|s| s.path.clone()).collect(),
            layers,
            experts: cfg.n_experts,
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    fn proj(&self, layer: usize, proj: usize) -> R<&ProjLayout> {
        self.layers
            .get(layer)
            .and_then(|l| l.get(proj))
            .ok_or_else(|| Error::InvalidConfig(format!("expert cache: layer {layer} proj {proj}")))
    }

    pub fn meta(&self, layer: usize, proj: usize) -> R<&ProjMeta> {
        Ok(&self.proj(layer, proj)?.meta)
    }

    /// Reads of one expert: the three weights, then (expert side) scales and
    /// biases of each projection, in [`PROJS`] order.
    pub fn expert_segments(&self, layer: usize, expert: usize, side: SideMode) -> R<Vec<Segment>> {
        if expert >= self.experts {
            return Err(Error::InvalidConfig(format!(
                "expert cache: expert {expert} of {}",
                self.experts
            )));
        }
        let mut out = Vec::with_capacity(9);
        for proj in PROJS {
            out.push(self.proj(layer, proj)?.weight[expert]);
        }
        if side == SideMode::Expert {
            for proj in PROJS {
                let p = self.proj(layer, proj)?;
                out.push(p.scales[expert]);
                if let Some(b) = &p.biases {
                    out.push(b[expert]);
                }
            }
        }
        Ok(out)
    }

    /// Device bytes of one record in `side` mode.
    pub fn record_bytes(&self, layer: usize, side: SideMode) -> R<usize> {
        let mut bytes = 0;
        for proj in PROJS {
            let m = self.meta(layer, proj)?;
            bytes += m.weight_bytes();
            if side == SideMode::Expert {
                bytes += m.side_bytes();
            }
        }
        Ok(bytes)
    }

    /// Bytes of one layer's resident scales/biases stacks ([`SideMode::Layer`]).
    pub fn layer_side_bytes(&self, layer: usize) -> R<usize> {
        let mut bytes = 0;
        for proj in PROJS {
            let p = self.proj(layer, proj)?;
            bytes += p.scales_full.len + p.biases_full.map_or(0, |b| b.len);
        }
        Ok(bytes)
    }

    /// The largest record over all layers.
    pub fn max_record_bytes(&self, side: SideMode) -> R<usize> {
        let mut max = 0;
        for layer in 0..self.layers() {
            max = max.max(self.record_bytes(layer, side)?);
        }
        Ok(max)
    }

    /// Every routed expert's packed weights.
    pub fn total_weight_bytes(&self) -> R<u64> {
        let mut total = 0u64;
        for layer in 0..self.layers() {
            total += (self.record_bytes(layer, SideMode::Layer)? * self.experts) as u64;
        }
        Ok(total)
    }

    /// All layers' scales/biases stacks.
    pub fn total_side_bytes(&self) -> R<u64> {
        let mut total = 0u64;
        for layer in 0..self.layers() {
            total += self.layer_side_bytes(layer)? as u64;
        }
        Ok(total)
    }

    /// One reader pool over the checkpoint shards.
    pub fn open_pool(&self, mode: CacheMode, threads: usize) -> R<IoPool> {
        let files = self
            .paths
            .iter()
            .map(|p| {
                ReadFile::open(p, mode).map_err(|e| io_error(&format!("open {}", p.display()), e))
            })
            .collect::<R<Vec<_>>>()?;
        Ok(IoPool::new(files, threads))
    }
}

/// Free slot / non-resident expert in the slot maps.
const NONE: u32 = u32::MAX;

/// Default LFU half-life in positions (tokens) of the per-expert counts.
pub const DEFAULT_HALF_LIFE: f32 = 512.0;

/// Replacement policy inside one layer's arena (`TACHYON_MOE_POLICY`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Policy {
    /// Evict the least recently routed expert.
    Lru,
    /// Evict the expert with the fewest routed rows, counts halved every
    /// `half_life` positions (LFU with aging); ties go to the least recent.
    /// A missed expert is admitted only over a colder resident one, so a
    /// one-off expert of a long prefill does not push out the hot set.
    Lfu { half_life: f32 },
}

impl Policy {
    /// `TACHYON_MOE_POLICY=lru|lfu` (default lru), `TACHYON_MOE_HALF_LIFE`
    /// in positions (default [`DEFAULT_HALF_LIFE`]).
    pub fn from_env() -> Self {
        let half_life = std::env::var("TACHYON_MOE_HALF_LIFE")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .filter(|h| *h > 0.0)
            .unwrap_or(DEFAULT_HALF_LIFE);
        match std::env::var("TACHYON_MOE_POLICY").as_deref() {
            Ok("lfu") => Self::Lfu { half_life },
            _ => Self::Lru,
        }
    }
}

/// Whether one-position steps remap on the device without reading the router
/// ids first (`TACHYON_MOE_SPECULATE=0|1|auto`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Speculate {
    /// Every layer reads its ids before its experts run (40 syncs a token).
    Off,
    /// A layer speculates while its recent miss rate is below the threshold.
    Auto,
    /// Every layer with an arena speculates (tests, measurements).
    On,
}

/// Default miss-rate bound under which a layer speculates
/// (`TACHYON_MOE_SPEC_MISS`). Re-running a layer after a miss costs less than
/// waiting for the GPU at every layer until nearly every step misses: on a
/// 34-token prompt, 128 tokens, LRU, `auto` at 0.8 decodes at 12.7 / 21.6 /
/// 36.9 tok/s with 8 / 12 / 16 GB budgets, against 10.0 / 13.2 / 19.7 for
/// reading every layer's ids first and 8.9 / 19.2 / 36.6 for speculating
/// everywhere.
pub const DEFAULT_SPEC_MISS: f32 = 0.8;

/// One layer's slot arena: up to `cap` experts' gate/up/down matrices in the
/// resident `[experts, out, packed]` layout, so the resident kernels read a
/// slot where they read an expert id and get that expert's bits.
struct Arena {
    /// `[proj]`, each `[cap, out, ...]`.
    mats: Vec<QuantLinear>,
    cap: usize,
}

fn with_leading(n: usize, shape: &[usize]) -> Vec<usize> {
    let mut s = Vec::with_capacity(shape.len() + 1);
    s.push(n);
    s.extend_from_slice(shape);
    s
}

/// Replace `a` by `f(a)`, dropping the old handle so MLX may donate its
/// buffer to the update (an in-place write) when nothing else holds it.
fn update(a: &mut MlxArray, f: impl FnOnce(&MlxArray) -> R<MlxArray>) -> R<()> {
    let next = f(a)?;
    *a = next;
    Ok(())
}

impl Arena {
    fn zeros(layout: &ExpertLayout, layer: usize, cap: usize) -> R<Self> {
        let mut mats = Vec::with_capacity(3);
        for proj in PROJS {
            let m = layout.meta(layer, proj)?;
            let biases = match &m.biases {
                Some((shape, dtype)) => Some(MlxArray::zeros(&with_leading(cap, shape), *dtype)?),
                None => None,
            };
            mats.push(QuantLinear {
                weight: MlxArray::zeros(&with_leading(cap, &m.weight_shape), m.weight_dtype)?,
                scales: MlxArray::zeros(&with_leading(cap, &m.scales_shape), m.scales_dtype)?,
                biases,
                group_size: m.group_size,
                bits: m.bits,
                mode: m.mode.clone(),
            });
        }
        Ok(Self { mats, cap })
    }

    /// Write one expert's `[out, packed]` matrices into `slot`.
    fn write(&mut self, slot: usize, record: &[QuantLinear]) -> R<()> {
        let at = slot as i32;
        for (dst, src) in self.mats.iter_mut().zip(record) {
            let w = with_expert_axis(&src.weight)?;
            update(&mut dst.weight, |a| a.slice_update(&w, 0, at))?;
            let s = with_expert_axis(&src.scales)?;
            update(&mut dst.scales, |a| a.slice_update(&s, 0, at))?;
            if let (Some(dst_b), Some(src_b)) = (dst.biases.as_mut(), src.biases.as_ref()) {
                let b = with_expert_axis(src_b)?;
                update(dst_b, |a| a.slice_update(&b, 0, at))?;
            }
        }
        Ok(())
    }

    /// Materialize the arena, then wait up to `patience` until no command
    /// still holds its buffers, so the next writes reuse them in place
    /// instead of copying the arena. Returns whether they will.
    fn settle(&self, patience: Duration) -> R<bool> {
        let arrays: Vec<&MlxArray> = self
            .mats
            .iter()
            .flat_map(|q| [Some(&q.weight), Some(&q.scales), q.biases.as_ref()])
            .flatten()
            .collect();
        for a in &arrays {
            a.eval()?;
        }
        let start = Instant::now();
        loop {
            let mut free = true;
            for a in &arrays {
                if !a.is_donatable()? {
                    free = false;
                    break;
                }
            }
            if free {
                return Ok(true);
            }
            if start.elapsed() >= patience {
                return Ok(false);
            }
            std::thread::sleep(Duration::from_micros(20));
        }
    }

    /// Slot `slot` of projection `proj` as a `[1, out, ...]` union member.
    fn member(&self, proj: usize, slot: usize) -> R<[Option<MlxArray>; 3]> {
        let one = |a: &MlxArray| -> R<MlxArray> {
            let s = a.shape();
            let mut start = vec![0i32; s.len()];
            let mut stop: Vec<i32> = s.iter().map(|&v| v as i32).collect();
            start[0] = slot as i32;
            stop[0] = slot as i32 + 1;
            a.slice(&start, &stop, &vec![1; s.len()])
        };
        let q = &self.mats[proj];
        Ok([
            Some(one(&q.weight)?),
            Some(one(&q.scales)?),
            q.biases.as_ref().map(one).transpose()?,
        ])
    }

    /// The arena with only `keep` (old slot numbers, in their new order) and
    /// `cap` slots in all, the tail zero.
    fn compact(&self, keep: &[usize], cap: usize) -> R<Self> {
        let idx = super::weights::i32_array(
            &[keep.len()],
            &keep.iter().map(|&s| s as i32).collect::<Vec<_>>(),
        )?;
        let fit = |a: &MlxArray| -> R<MlxArray> {
            let tail = a.shape()[1..].to_vec();
            let dtype = dtype_from_name(&a.dtype());
            let kept = if keep.is_empty() {
                None
            } else {
                Some(a.take(&idx, 0)?)
            };
            let pad = if cap > keep.len() {
                Some(MlxArray::zeros(
                    &with_leading(cap - keep.len(), &tail),
                    dtype,
                )?)
            } else {
                None
            };
            match (kept, pad) {
                (Some(k), Some(p)) => tachyon_mlx::concatenate(&[&k, &p], 0),
                (Some(k), None) => Ok(k),
                (None, Some(p)) => Ok(p),
                (None, None) => MlxArray::zeros(&with_leading(0, &tail), dtype),
            }
        };
        let mut mats = Vec::with_capacity(3);
        for q in &self.mats {
            mats.push(QuantLinear {
                weight: fit(&q.weight)?,
                scales: fit(&q.scales)?,
                biases: q.biases.as_ref().map(fit).transpose()?,
                group_size: q.group_size,
                bits: q.bits,
                mode: q.mode.clone(),
            });
        }
        Ok(Self { mats, cap })
    }
}

/// One layer's residency and policy state.
struct LayerSlots {
    arena: Option<Arena>,
    /// Slots this layer may hold (its share of the budget).
    quota: usize,
    /// `[experts]`: slot of each resident expert, else [`NONE`].
    slot_of: Vec<u32>,
    /// `[cap]`: expert in each slot, else [`NONE`].
    expert_of: Vec<u32>,
    /// Device copy of `slot_of` (`u32 [experts]`, absent experts at slot 0);
    /// `None` after any change.
    table: Option<MlxArray>,
    /// Decayed routed-row count per expert at `stamp`.
    freq: Vec<f32>,
    stamp: Vec<u64>,
    /// Global tick of the last step that routed to the expert.
    last_used: Vec<u64>,
    /// Positions this layer has processed (the LFU clock).
    clock: u64,
    /// Exponential average of "this layer's step missed".
    miss_rate: f32,
}

impl LayerSlots {
    fn new(experts: usize) -> Self {
        Self {
            arena: None,
            quota: 0,
            slot_of: vec![NONE; experts],
            expert_of: Vec::new(),
            table: None,
            freq: vec![0.0; experts],
            stamp: vec![0; experts],
            last_used: vec![0; experts],
            clock: 0,
            miss_rate: 1.0,
        }
    }

    fn cap(&self) -> usize {
        self.arena.as_ref().map_or(0, |a| a.cap)
    }

    fn resident(&self, expert: usize) -> bool {
        self.slot_of.get(expert).is_some_and(|&s| s != NONE)
    }

    fn occupied(&self) -> usize {
        self.expert_of.iter().filter(|&&e| e != NONE).count()
    }

    fn decayed(&self, expert: usize, half_life: f32) -> f32 {
        let dt = self.clock.saturating_sub(self.stamp[expert]) as f32;
        self.freq[expert] * (-dt / half_life).exp2()
    }

    /// Eviction order: smaller is colder.
    fn key(&self, expert: usize, policy: Policy) -> (f32, u64) {
        match policy {
            Policy::Lru => (0.0, self.last_used[expert]),
            Policy::Lfu { half_life } => (self.decayed(expert, half_life), self.last_used[expert]),
        }
    }

    fn drop_slot(&mut self, slot: usize) {
        if let Some(e) = self.expert_of.get_mut(slot) {
            if *e != NONE {
                self.slot_of[*e as usize] = NONE;
                *e = NONE;
                self.table = None;
            }
        }
    }

    fn place(&mut self, slot: usize, expert: usize) {
        self.drop_slot(slot);
        self.expert_of[slot] = expert as u32;
        self.slot_of[expert] = slot as u32;
        self.table = None;
    }

    fn reset(&mut self) {
        let experts = self.slot_of.len();
        let quota = self.quota;
        *self = Self::new(experts);
        self.quota = quota;
    }

    /// Count one step that routed `rows[e]` rows to each expert of `union`
    /// over `positions` positions, at global step `tick`; returns the experts
    /// that were not resident.
    fn touch(
        &mut self,
        union: &[usize],
        rows: &[u32],
        positions: usize,
        tick: u64,
        policy: Policy,
    ) -> u64 {
        self.clock += positions as u64;
        let mut misses = 0u64;
        for &e in union {
            if !self.resident(e) {
                misses += 1;
            }
            if let Policy::Lfu { half_life } = policy {
                self.freq[e] = self.decayed(e, half_life) + rows[e] as f32;
                self.stamp[e] = self.clock;
            }
            self.last_used[e] = tick;
        }
        self.miss_rate = 0.9 * self.miss_rate + 0.1 * f32::from(u8::from(misses > 0));
        misses
    }

    /// Slots for the `missing` experts of `union` (sorted): free slots
    /// first, then residents outside the union, coldest first; the hottest
    /// missed experts claim slots first. Without `force` a resident gives
    /// way only to a hotter expert; the experts left out are used once.
    fn placement(
        &self,
        union: &[usize],
        missing: &[usize],
        force: bool,
        policy: Policy,
    ) -> Vec<(usize, usize)> {
        let cap = self.expert_of.len();
        let mut free: Vec<usize> = (0..cap)
            .filter(|&slot| self.expert_of[slot] == NONE)
            .collect();
        free.reverse();
        let mut victims: Vec<usize> = (0..cap)
            .filter(|&slot| {
                let e = self.expert_of[slot];
                e != NONE && union.binary_search(&(e as usize)).is_err()
            })
            .collect();
        victims.sort_by(|a, b| {
            let ka = self.key(self.expert_of[*a] as usize, policy);
            let kb = self.key(self.expert_of[*b] as usize, policy);
            kb.partial_cmp(&ka).unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut order = missing.to_vec();
        order.sort_by(|a, b| {
            self.key(*b, policy)
                .partial_cmp(&self.key(*a, policy))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut placed = Vec::new();
        for &e in &order {
            if let Some(slot) = free.pop() {
                placed.push((e, slot));
                continue;
            }
            let Some(&slot) = victims.last() else {
                break;
            };
            if !force && self.key(self.expert_of[slot] as usize, policy) >= self.key(e, policy) {
                break;
            }
            victims.pop();
            placed.push((e, slot));
        }
        placed
    }
}

/// Hit counts of a replacement policy replayed over a routing trace.
#[derive(Clone, Copy, Debug, Default)]
pub struct Replay {
    /// Unique-expert lookups per layer step, as [`CacheStats`] counts them.
    pub hits: u64,
    pub misses: u64,
    /// One-position layer steps, and those whose experts were all resident
    /// (a speculative step that would not have rolled back).
    pub decode_steps: u64,
    pub decode_clean: u64,
    pub decode_hits: u64,
    pub decode_misses: u64,
}

impl Replay {
    pub fn hit_rate(&self) -> f64 {
        self.hits as f64 / (self.hits + self.misses).max(1) as f64
    }

    pub fn decode_hit_rate(&self) -> f64 {
        self.decode_hits as f64 / (self.decode_hits + self.decode_misses).max(1) as f64
    }

    pub fn clean_rate(&self) -> f64 {
        self.decode_clean as f64 / self.decode_steps.max(1) as f64
    }
}

/// Replay a routing trace ([`TRACE_MAGIC`]) against `quota` slots per layer
/// under `policy`, admitting as the cache did: a forced step makes every
/// routed expert resident, any other only those the policy keeps.
pub fn replay(trace: &[u8], experts: usize, quota: usize, policy: Policy) -> R<Replay> {
    let bad = |what: &str| Error::InvalidConfig(format!("moe trace: {what}"));
    let body = trace
        .strip_prefix(TRACE_MAGIC.as_slice())
        .ok_or_else(|| bad("bad magic"))?;
    let word = |at: usize| -> R<u32> {
        body.get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| bad("truncated"))
    };
    let mut layers: Vec<LayerSlots> = Vec::new();
    let mut out = Replay::default();
    let mut rows = vec![0u32; experts];
    let mut at = 0usize;
    let mut tick = 0u64;
    while at < body.len() {
        let (layer, tagged, n) = (word(at)? as usize, word(at + 4)?, word(at + 8)? as usize);
        let positions = (tagged & !TRACE_FORCED) as usize;
        let forced = tagged & TRACE_FORCED != 0;
        at += 12;
        let ids = body
            .get(at..at + 2 * n)
            .ok_or_else(|| bad("truncated ids"))?;
        at += 2 * n;
        while layers.len() <= layer {
            let mut s = LayerSlots::new(experts);
            s.expert_of = vec![NONE; quota];
            layers.push(s);
        }
        rows.iter_mut().for_each(|r| *r = 0);
        for id in ids.chunks_exact(2) {
            let e = u16::from_le_bytes([id[0], id[1]]) as usize;
            if e < experts {
                rows[e] += 1;
            }
        }
        let union: Vec<usize> = (0..experts).filter(|&e| rows[e] > 0).collect();
        tick += 1;
        let s = &mut layers[layer];
        let misses = s.touch(&union, &rows, positions, tick, policy);
        let hits = union.len() as u64 - misses;
        out.hits += hits;
        out.misses += misses;
        if positions == 1 {
            out.decode_steps += 1;
            out.decode_clean += u64::from(misses == 0);
            out.decode_hits += hits;
            out.decode_misses += misses;
        }
        if misses > 0 {
            let missing: Vec<usize> = union.iter().copied().filter(|&e| !s.resident(e)).collect();
            let force = forced && union.len() <= quota;
            for (e, slot) in s.placement(&union, &missing, force, policy) {
                s.place(slot, e);
            }
        }
    }
    Ok(out)
}

/// Counters the bench reports. `bytes_read` counts expert bytes brought from
/// disk (sync misses, consumed prefetches and layer sides); `hits` and
/// `misses` count unique-expert lookups per layer step, `rows` the routed
/// rows behind them.
#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub resident: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
    pub bytes_read: u64,
    pub prefetch_hits: u64,
    pub prefetch_bytes: u64,
    /// Bytes of fully read prefetch batches dropped unused (mispredicted
    /// experts). `io.bytes` counts every byte the readers fetched.
    pub prefetch_wasted: u64,
    pub rows: u64,
    /// Lookahead quality: predicted experts that the target layer then used,
    /// over the experts it used (recall) and over the predictions (precision).
    pub predicted: u64,
    pub predicted_used: u64,
    pub used_unique: u64,
    /// Wall time `prepare` spent blocked on reads.
    pub stall_ns: u64,
    /// One-position layer steps through the fused kernels: read the ids
    /// first (`sync_steps`) or remapped on the device and verified after
    /// (`spec_steps`); `spec_misses` speculative steps found a non-resident
    /// expert and ran again, `spec_wasted` layers were rolled back for them.
    pub sync_steps: u64,
    pub spec_steps: u64,
    pub spec_misses: u64,
    pub spec_wasted: u64,
    /// Speculative steps of layers holding every expert: nothing to verify.
    pub certain_steps: u64,
    /// Arena writes that could not reuse the arena's buffers (a command
    /// still held them), so MLX copied the arena.
    pub arena_copies: u64,
    /// Layer steps through the union stack (prefill, verify rows, or a layer
    /// whose arena cannot hold a full top-k).
    pub union_steps: u64,
    /// Missed experts written into an arena, and missed experts served from
    /// a transient copy the policy did not keep.
    pub admitted: u64,
    pub transient: u64,
    pub io: IoStats,
}

impl CacheStats {
    pub fn lookups(&self) -> u64 {
        self.hits + self.misses
    }

    /// Fraction of expert lookups served from memory (prefetch hits count as
    /// misses: their bytes still came from disk).
    pub fn hit_rate(&self) -> f64 {
        if self.lookups() == 0 {
            0.0
        } else {
            self.hits as f64 / self.lookups() as f64
        }
    }

    pub fn bytes_per_lookup(&self) -> f64 {
        if self.lookups() == 0 {
            0.0
        } else {
            self.bytes_read as f64 / self.lookups() as f64
        }
    }

    pub fn recall(&self) -> f64 {
        if self.used_unique == 0 {
            0.0
        } else {
            self.predicted_used as f64 / self.used_unique as f64
        }
    }

    pub fn precision(&self) -> f64 {
        if self.predicted == 0 {
            0.0
        } else {
            self.predicted_used as f64 / self.predicted as f64
        }
    }

    /// Per-worker read throughput: bytes over summed busy time (MB/s).
    pub fn io_worker_mb_s(&self) -> f64 {
        if self.io.busy_ns == 0 {
            0.0
        } else {
            self.io.bytes as f64 / 1e6 / (self.io.busy_ns as f64 / 1e9)
        }
    }

    /// Counters of `self` minus `earlier` (gauges keep `self`'s value).
    pub fn since(&self, earlier: &CacheStats) -> CacheStats {
        CacheStats {
            hits: self.hits - earlier.hits,
            misses: self.misses - earlier.misses,
            evictions: self.evictions - earlier.evictions,
            resident: self.resident,
            used_bytes: self.used_bytes,
            budget_bytes: self.budget_bytes,
            bytes_read: self.bytes_read - earlier.bytes_read,
            prefetch_hits: self.prefetch_hits - earlier.prefetch_hits,
            prefetch_bytes: self.prefetch_bytes - earlier.prefetch_bytes,
            prefetch_wasted: self.prefetch_wasted - earlier.prefetch_wasted,
            rows: self.rows - earlier.rows,
            predicted: self.predicted - earlier.predicted,
            predicted_used: self.predicted_used - earlier.predicted_used,
            used_unique: self.used_unique - earlier.used_unique,
            stall_ns: self.stall_ns - earlier.stall_ns,
            sync_steps: self.sync_steps - earlier.sync_steps,
            spec_steps: self.spec_steps - earlier.spec_steps,
            spec_misses: self.spec_misses - earlier.spec_misses,
            spec_wasted: self.spec_wasted - earlier.spec_wasted,
            certain_steps: self.certain_steps - earlier.certain_steps,
            arena_copies: self.arena_copies - earlier.arena_copies,
            union_steps: self.union_steps - earlier.union_steps,
            admitted: self.admitted - earlier.admitted,
            transient: self.transient - earlier.transient,
            io: IoStats {
                reads: self.io.reads - earlier.io.reads,
                bytes: self.io.bytes - earlier.io.bytes,
                requested: self.io.requested - earlier.io.requested,
                busy_ns: self.io.busy_ns - earlier.io.busy_ns,
            },
        }
    }
}

/// Experts of one layer queued as one low-priority read.
struct PrefetchBatch {
    layer: usize,
    experts: Vec<usize>,
    /// Segments per expert in the ticket (3 or 9).
    per: usize,
    ticket: Arc<Ticket>,
    chunks: Option<Vec<Chunk>>,
    bytes: usize,
    taken: HashSet<usize>,
}

/// Router lookahead: layer `l` predicts layer `l + depth`'s experts with
/// that layer's router applied to its own MoE input.
struct Lookahead {
    /// `gate.T` per layer, `[hidden, experts]`.
    routers: Vec<MlxArray>,
    depth: usize,
    k: usize,
    /// Predicted union per target layer, pending until that layer runs.
    pending: HashMap<usize, Vec<usize>>,
}

/// Defaults: one layer ahead, the router's own top-k plus a margin.
const DEFAULT_LOOKAHEAD_DEPTH: usize = 1;
const DEFAULT_LOOKAHEAD_EXTRA: usize = 4;
/// Prefetch never holds more than this many host bytes in flight.
pub const DEFAULT_PREFETCH_BYTES: usize = 256 << 20;

/// The union of experts one forward routes to, plus the cache's copies of
/// their packed matrices.
pub struct Prepared {
    pub gate: QuantLinear,
    pub up: QuantLinear,
    pub down: QuantLinear,
    /// Expert ids remapped to positions in the union (`idx.shape`).
    pub idx: MlxArray,
}

/// The routed experts under a byte budget: per layer a slot arena on the
/// device plus the policy state, the rest read from the checkpoint on demand.
/// All access is single-threaded; the reader pool's workers only fill host
/// buffers.
pub struct ExpertCache {
    layout: ExpertLayout,
    pool: IoPool,
    side_mode: SideMode,
    layers: usize,
    experts: usize,
    budget: usize,
    slots: Vec<LayerSlots>,
    policy: Policy,
    speculate: Speculate,
    /// One-position steps read the arena through the fused kernels
    /// (`TACHYON_FUSED=0` keeps them on the union stack).
    fused: bool,
    spec_miss: f32,
    spec_lag: usize,
    tick: u64,
    stats: CacheStats,
    stats_io_base: IoStats,
    /// `[layer][proj]`: the layer's full scales/biases ([`SideMode::Layer`]).
    side: Vec<Vec<Option<Side>>>,
    prefetch: Vec<PrefetchBatch>,
    prefetch_cap: usize,
    lookahead: Option<Lookahead>,
    /// `Some(limit)`: fail closed when MLX active + cache exceeds it.
    guard: Option<usize>,
    /// `TACHYON_MOE_TRACE=<file>`: every counted layer step's routed ids.
    trace: Option<std::io::BufWriter<std::fs::File>>,
}

/// Magic of a routing trace: then per layer step `u32 layer, u32 positions,
/// u32 n` and `n` expert ids as `u16`, little endian. [`TRACE_FORCED`] in
/// `positions` marks a step that made every routed expert resident (a
/// one-position step on the fused kernels).
pub const TRACE_MAGIC: &[u8; 8] = b"TQMOETR1";
pub const TRACE_FORCED: u32 = 1 << 31;

/// How long an arena write waits for the commands reading the arena to
/// release it before MLX copies the arena instead.
const SETTLE: Duration = Duration::from_millis(5);

impl ExpertCache {
    /// Build the cache over the real checkpoint with [`DEFAULT_CACHE_BYTES`].
    /// Every routed expert tensor is validated and split into per-expert
    /// views; no expert byte is read.
    pub fn from_store(store: &Store, map: &WeightMap, cfg: &Qwen4Config) -> R<Self> {
        Self::from_store_with_budget(store, map, cfg, DEFAULT_CACHE_BYTES)
    }

    pub fn from_store_with_budget(
        store: &Store,
        map: &WeightMap,
        cfg: &Qwen4Config,
        budget: usize,
    ) -> R<Self> {
        let layout = ExpertLayout::from_store(store, map, cfg)?;
        Self::from_layout(
            layout,
            budget,
            SideMode::from_env().unwrap_or(SideMode::Expert),
        )
    }

    /// `TACHYON_IO_THREADS` readers (default 8),
    /// `TACHYON_IO_DIRECT=0` for buffered reads, `TACHYON_MOE_PREFETCH_MB`
    /// prefetch cap, plus the policy and speculation knobs.
    pub fn from_layout(layout: ExpertLayout, budget: usize, side_mode: SideMode) -> R<Self> {
        let threads = IoPool::threads_from_env();
        let pool = layout.open_pool(CacheMode::from_env(), threads)?;
        let prefetch_cap = std::env::var("TACHYON_MOE_PREFETCH_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DEFAULT_PREFETCH_BYTES, |mb| mb << 20);
        let layers = layout.layers();
        let experts = layout.experts();
        let speculate = match std::env::var("TACHYON_MOE_SPECULATE").as_deref() {
            Ok("0") => Speculate::Off,
            Ok("1") => Speculate::On,
            _ => Speculate::Auto,
        };
        let spec_miss = std::env::var("TACHYON_MOE_SPEC_MISS")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(DEFAULT_SPEC_MISS);
        let fused = super::fused::enabled();
        let spec_lag = std::env::var("TACHYON_MOE_SPEC_LAG")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        let trace = match std::env::var_os("TACHYON_MOE_TRACE") {
            Some(path) => {
                let mut f = std::io::BufWriter::new(
                    std::fs::File::create(&path).map_err(|e| io_error("TACHYON_MOE_TRACE", e))?,
                );
                f.write_all(TRACE_MAGIC)
                    .map_err(|e| io_error("TACHYON_MOE_TRACE", e))?;
                Some(f)
            }
            None => None,
        };
        let mut cache = Self {
            layout,
            pool,
            side_mode,
            layers,
            experts,
            budget,
            slots: (0..layers).map(|_| LayerSlots::new(experts)).collect(),
            policy: Policy::from_env(),
            speculate,
            fused,
            spec_miss,
            spec_lag,
            tick: 0,
            stats: CacheStats::default(),
            stats_io_base: IoStats::default(),
            side: (0..layers).map(|_| vec![None, None, None]).collect(),
            prefetch: Vec::new(),
            prefetch_cap,
            lookahead: None,
            guard: None,
            trace,
        };
        cache.plan_quotas();
        Ok(cache)
    }

    pub fn layout(&self) -> &ExpertLayout {
        &self.layout
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    /// Device bytes the cache holds: allocated arena slots (full or not) plus
    /// the resident layer sides.
    pub fn used_bytes(&self) -> usize {
        let arenas: usize = self
            .slots
            .iter()
            .enumerate()
            .map(|(l, s)| s.cap() * self.slot_bytes(l))
            .sum();
        arenas + self.side_bytes()
    }

    fn side_bytes(&self) -> usize {
        self.side
            .iter()
            .flat_map(|l| l.iter().flatten())
            .map(|s| s.bytes)
            .sum()
    }

    /// Device bytes of one arena slot of `layer`: the expert's packed weights
    /// and its scales/biases (the fused kernels index both by slot).
    fn slot_bytes(&self, layer: usize) -> usize {
        self.layout
            .record_bytes(layer, SideMode::Expert)
            .unwrap_or(0)
    }

    pub fn side_mode(&self) -> SideMode {
        self.side_mode
    }

    pub fn policy(&self) -> Policy {
        self.policy
    }

    pub fn set_policy(&mut self, policy: Policy) {
        self.policy = policy;
    }

    pub fn set_speculate(&mut self, speculate: Speculate) {
        self.speculate = speculate;
    }

    /// Spec layers a step may run ahead of their verification.
    pub fn spec_lag(&self) -> usize {
        self.spec_lag
    }

    pub fn prefetch_cap(&self) -> usize {
        self.prefetch_cap
    }

    pub fn reader_threads(&self) -> usize {
        self.pool.threads()
    }

    /// Slots per layer the current budget gives.
    pub fn quotas(&self) -> Vec<usize> {
        self.slots.iter().map(|s| s.quota).collect()
    }

    /// Change the side mode; drops every resident expert (slots are filled
    /// from the sides).
    pub fn set_side_mode(&mut self, mode: SideMode) {
        if mode != self.side_mode {
            self.clear();
            self.side_mode = mode;
            self.plan_quotas();
        }
    }

    /// New budget, at any time (nice mode shrinks it under pressure): the
    /// per-layer quotas are recomputed, arenas over their quota keep their
    /// hottest experts and are compacted one layer at a time (the transient
    /// is one layer's arena), arenas under it grow at their next miss.
    pub fn set_budget(&mut self, budget: usize) -> R<()> {
        self.budget = budget;
        if self.side_mode == SideMode::Layer && self.layout.total_side_bytes()? as usize > budget {
            self.drop_sides();
        }
        self.plan_quotas();
        for layer in 0..self.layers {
            if self.slots[layer].cap() > self.slots[layer].quota {
                self.resize(layer, self.slots[layer].quota)?;
            }
        }
        if self.used_bytes() > self.budget {
            return Err(Error::InvalidConfig(format!(
                "expert cache: {} bytes still resident over a {} byte budget",
                self.used_bytes(),
                self.budget
            )));
        }
        Ok(())
    }

    pub fn set_prefetch_cap(&mut self, bytes: usize) {
        self.prefetch_cap = bytes;
    }

    /// Fail closed (an error from the next `prepare`) once MLX's active plus
    /// cached bytes, plus host prefetch buffers, pass `limit`.
    pub fn set_guard(&mut self, limit: Option<usize>) {
        self.guard = limit;
    }

    /// Enable the router lookahead with each layer's `gate.T`.
    /// `TACHYON_MOE_LOOKAHEAD` is the depth in layers (0 = off, default 1);
    /// `TACHYON_MOE_LOOKAHEAD_K` the predicted experts per row (default
    /// `top_k + 4`).
    pub fn set_lookahead(&mut self, routers: Vec<MlxArray>, top_k: usize) {
        let depth = std::env::var("TACHYON_MOE_LOOKAHEAD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(DEFAULT_LOOKAHEAD_DEPTH);
        let k = std::env::var("TACHYON_MOE_LOOKAHEAD_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(top_k + DEFAULT_LOOKAHEAD_EXTRA)
            .clamp(1, self.experts.max(1));
        self.lookahead = if depth == 0 || routers.len() != self.layers {
            None
        } else {
            Some(Lookahead {
                routers,
                depth,
                k,
                pending: HashMap::new(),
            })
        };
    }

    /// `(depth, k)` of the active lookahead.
    pub fn lookahead(&self) -> Option<(usize, usize)> {
        self.lookahead.as_ref().map(|l| (l.depth, l.k))
    }

    /// The zero-expert stand-in the resident structs hold in cache mode.
    pub fn placeholder(&self, layer: usize, proj: usize) -> R<QuantLinear> {
        self.layout.meta(layer, proj)?.placeholder()
    }

    /// Drop every resident expert, arena, policy count and pending prefetch
    /// (the budget stays). Used to measure a cold pass after a warm-up.
    pub fn clear(&mut self) {
        for s in &mut self.slots {
            s.reset();
        }
        self.drop_sides();
        self.pool.cancel_low();
        for b in self.prefetch.drain(..) {
            let _ = b.ticket.wait();
        }
        if let Some(l) = &mut self.lookahead {
            l.pending.clear();
        }
    }

    fn drop_sides(&mut self) {
        for layer in &mut self.side {
            for slot in layer.iter_mut() {
                slot.take();
            }
        }
    }

    pub fn reset_stats(&mut self) {
        self.stats = CacheStats::default();
        self.stats_io_base = self.pool.stats();
    }

    pub fn stats(&self) -> CacheStats {
        let io = self.pool.stats();
        let base = self.stats_io_base;
        CacheStats {
            resident: self.slots.iter().map(LayerSlots::occupied).sum(),
            used_bytes: self.used_bytes(),
            budget_bytes: self.budget,
            io: IoStats {
                reads: io.reads - base.reads,
                bytes: io.bytes - base.bytes,
                requested: io.requested - base.requested,
                busy_ns: io.busy_ns - base.busy_ns,
            },
            ..self.stats
        }
    }

    /// Split the slots the budget pays for evenly over the layers (each layer
    /// is one cyclic step of the token loop, so a layer starved of slots
    /// misses every token whatever the others hold).
    fn plan_quotas(&mut self) {
        let pinned = match self.side_mode {
            SideMode::Layer => self.layout.total_side_bytes().unwrap_or(0) as usize,
            SideMode::Expert => 0,
        };
        let slot = self
            .layout
            .max_record_bytes(SideMode::Expert)
            .unwrap_or(1)
            .max(1);
        let total = self.budget.saturating_sub(pinned) / slot;
        let layers = self.layers.max(1);
        let (base, rem) = (total / layers, total % layers);
        for (l, s) in self.slots.iter_mut().enumerate() {
            s.quota = (base + usize::from(l < rem)).min(self.experts);
        }
    }

    /// Whether every layer can serve a one-position step from its arena: the
    /// fused kernels read all routed experts from one buffer, so each layer's
    /// quota must hold a full top-k.
    pub fn fused_ready(&self, top_k: usize) -> bool {
        self.fused && self.slots.iter().all(|s| s.quota >= top_k)
    }

    /// Whether `layer`'s next one-position step should remap on the device
    /// without reading the ids first.
    pub fn speculate(&self, layer: usize) -> bool {
        let Some(s) = self.slots.get(layer) else {
            return false;
        };
        if s.arena.is_none() {
            return false;
        }
        match self.speculate {
            Speculate::Off => false,
            Speculate::On => true,
            Speculate::Auto => s.miss_rate < self.spec_miss,
        }
    }

    /// Whether a speculative step of `layer` cannot miss: the layer holds
    /// every expert, so the step needs no verification. Tracing reads every
    /// step's ids, so nothing is certain while a trace is written.
    pub fn certain(&self, layer: usize) -> bool {
        self.trace.is_none()
            && self
                .slots
                .get(layer)
                .is_some_and(|s| s.arena.is_some() && s.occupied() == self.experts)
    }

    /// Count a step of a [`Self::certain`] layer, whose ids are not read:
    /// `top_k` hits. The policy state of a full layer does not matter until
    /// it evicts, so it is left as is.
    pub fn note_certain(&mut self, layer: usize, top_k: usize) {
        self.stats.certain_steps += 1;
        self.stats.rows += top_k as u64;
        self.stats.hits += top_k as u64;
        let s = &mut self.slots[layer];
        s.clock += 1;
        s.miss_rate *= 0.9;
    }

    /// The arena matrices `[gate, up, down]` of `layer` for the fused kernels.
    pub(crate) fn arena(&self, layer: usize) -> R<Vec<QuantLinear>> {
        let arena = self.slots[layer].arena.as_ref().ok_or_else(|| {
            Error::InvalidConfig(format!("expert cache: layer {layer} has no arena"))
        })?;
        arena
            .mats
            .iter()
            .map(|q| {
                Ok(QuantLinear {
                    weight: q.weight.try_clone()?,
                    scales: q.scales.try_clone()?,
                    biases: q.biases.as_ref().map(MlxArray::try_clone).transpose()?,
                    group_size: q.group_size,
                    bits: q.bits,
                    mode: q.mode.clone(),
                })
            })
            .collect()
    }

    /// `ids` (router output, any 32-bit integer dtype) remapped to slots on
    /// the device through `layer`'s table; experts not resident map to slot
    /// 0, so the step must be verified ([`Self::verify_step`]).
    pub fn device_slots(&mut self, layer: usize, idx: &MlxArray) -> R<MlxArray> {
        self.ensure_arena(layer)?;
        let s = &mut self.slots[layer];
        if s.table.is_none() {
            let table: Vec<u8> = s
                .slot_of
                .iter()
                .flat_map(|&v| (if v == NONE { 0 } else { v }).to_le_bytes())
                .collect();
            s.table = Some(MlxArray::from_bytes(&[self.experts], DType::U32, &table)?);
        }
        let table = s.table.as_ref().expect("built");
        table.take(idx, 0)
    }

    /// Whether every expert of a speculative step of `layer` was resident.
    /// If so the step is counted (stats, policy, trace) unless `counted`
    /// (a rerun after [`Self::fill`] counted it already).
    pub fn verify_step(&mut self, layer: usize, ids: &[i32], counted: bool) -> bool {
        let s = &self.slots[layer];
        let ok = ids
            .iter()
            .all(|&e| e >= 0 && (e as usize) < self.experts && s.resident(e as usize));
        if ok && !counted {
            let positions = 1;
            let union = self.count_step(layer, ids, positions, true);
            debug_assert!(union.iter().all(|&e| self.slots[layer].resident(e)));
            self.stats.spec_steps += 1;
        }
        ok
    }

    /// After a failed verification: count the step and make every routed
    /// expert of `ids` resident, so the rerun hits.
    pub fn fill(&mut self, layer: usize, ids: &[i32]) -> R<()> {
        self.check_guard(layer)?;
        self.stats.spec_misses += 1;
        let union = self.count_step(layer, ids, 1, true);
        self.ensure_side(layer)?;
        let transient = self.admit(layer, &union, true)?;
        debug_assert!(transient.is_empty());
        Ok(())
    }

    pub fn note_rollback(&mut self, layers: usize) {
        self.stats.spec_wasted += layers as u64;
    }

    /// One-position step of `layer` that reads its ids first: count it, make
    /// every routed expert resident (prefetched, then read), and return the
    /// slots of `idx` (`u32`, `idx`'s shape) for the fused kernels. `x` is
    /// the MoE input, for the router lookahead.
    pub fn step_slots(
        &mut self,
        layer: usize,
        idx: &MlxArray,
        x: Option<&MlxArray>,
    ) -> R<MlxArray> {
        self.check_guard(layer)?;
        let shape = idx.shape();
        let (ids, guess, target) = self.read_ids(layer, idx, x)?;
        self.stats.sync_steps += 1;
        let positions = (ids.len() / shape.last().copied().unwrap_or(1).max(1)).max(1);
        let union = self.count_step(layer, &ids, positions, true);
        if let Some(target) = target {
            self.hint(target, &guess)?;
        }
        self.ensure_side(layer)?;
        let transient = self.admit(layer, &union, true)?;
        debug_assert!(transient.is_empty());
        let s = &self.slots[layer];
        let slots: Vec<u8> = ids
            .iter()
            .flat_map(|&e| {
                let slot = usize::try_from(e)
                    .ok()
                    .and_then(|e| s.slot_of.get(e))
                    .copied();
                slot.filter(|&v| v != NONE).unwrap_or(0).to_le_bytes()
            })
            .collect();
        MlxArray::from_bytes(&shape, DType::U32, &slots)
    }

    /// The union of experts `idx` names, as cache positions, plus the device
    /// map from expert id to position, and the stacked matrices. `x` is the
    /// MoE input of this layer; with a lookahead it predicts the experts of
    /// `layer + depth`, read in the background while this layer computes.
    /// Resident experts come from the arena, missed ones are admitted where
    /// the policy keeps them and otherwise used once from a transient copy.
    pub fn prepare(&mut self, layer: usize, idx: &MlxArray, x: Option<&MlxArray>) -> R<Prepared> {
        if layer >= self.layers {
            return Err(Error::InvalidConfig(format!(
                "expert cache: layer {layer} of {}",
                self.layers
            )));
        }
        self.check_guard(layer)?;
        let shape = idx.shape();
        let idtype = idx.astype(DType::I32)?;
        let (ids, guess, target) = self.read_ids(layer, idx, x)?;
        self.stats.union_steps += 1;
        let top_k = shape.last().copied().unwrap_or(1).max(1);
        let union = self.count_step(layer, &ids, (ids.len() / top_k).max(1), false);
        if let Some(target) = target {
            self.hint(target, &guess)?;
        }
        if union.is_empty() {
            return Err(Error::InvalidConfig(
                "expert cache: empty routed union".into(),
            ));
        }
        self.ensure_side(layer)?;
        let transient = self.admit(layer, &union, false)?;

        let mut positions = vec![0i32; self.experts];
        for (pos, &expert) in union.iter().enumerate() {
            positions[expert] = pos as i32;
        }
        let table = MlxArray::from_bytes(&[self.experts], DType::I32, &i32_bytes(&positions))?;
        let remapped = table.take(&idtype, 0)?;

        let mut projs = Vec::with_capacity(3);
        for proj in PROJS {
            projs.push(self.stack(layer, &union, &transient, proj)?);
        }
        let down = projs.pop().expect("three projections");
        let up = projs.pop().expect("three projections");
        let gate = projs.pop().expect("three projections");
        Ok(Prepared {
            gate,
            up,
            down,
            idx: remapped,
        })
    }

    /// A synchronous warm-up (used by the bench to fill a layer): admit
    /// `experts` into `layer`'s arena, up to its quota.
    pub fn prefetch(&mut self, layer: usize, experts: &[usize]) -> R<()> {
        self.ensure_side(layer)?;
        let mut union: Vec<usize> = experts
            .iter()
            .copied()
            .filter(|&e| e < self.experts)
            .collect();
        union.sort_unstable();
        union.dedup();
        let _ = self.admit(layer, &union, false)?;
        Ok(())
    }

    /// Load every expert of each layer whose quota holds them all, so those
    /// layers never miss and their steps need no verification
    /// (`TACHYON_MOE_WARM=1` at load). Synchronous; returns the layers warmed.
    pub fn warm(&mut self) -> R<usize> {
        let all: Vec<usize> = (0..self.experts).collect();
        let mut warmed = 0;
        for layer in 0..self.layers {
            if self.slots[layer].quota < self.experts {
                continue;
            }
            for group in all.chunks(32) {
                self.prefetch(layer, group)?;
            }
            warmed += 1;
        }
        Ok(warmed)
    }

    /// The host ids of `idx` and, with a lookahead, the predicted experts of
    /// a later layer, in one read: `(ids, guess, target layer)`.
    fn read_ids(
        &mut self,
        layer: usize,
        idx: &MlxArray,
        x: Option<&MlxArray>,
    ) -> R<(Vec<i32>, Vec<usize>, Option<usize>)> {
        let rows: usize = idx.shape().iter().product();
        let idtype = idx.astype(DType::I32)?.reshape(&[rows as i64])?;
        let predict = self.predict_array(layer, x)?;
        let host = match &predict {
            Some((_, pred)) => {
                let pn: usize = pred.shape().iter().product();
                let b = pred.astype(DType::I32)?.reshape(&[pn as i64])?;
                tachyon_mlx::concatenate(&[&idtype, &b], 0)?.read_i32()?
            }
            None => idtype.read_i32()?,
        };
        let (ids, guess) = host.split_at(rows.min(host.len()));
        let mut guess: Vec<usize> = guess
            .iter()
            .map(|&e| e as usize)
            .filter(|&e| e < self.experts)
            .collect();
        guess.sort_unstable();
        guess.dedup();
        Ok((ids.to_vec(), guess, predict.map(|(t, _)| t)))
    }

    /// Count one layer step of routed `ids` covering `positions` positions:
    /// rows, unique hits and misses, the policy's counts, the speculation
    /// miss rate, the lookahead score and the trace. Returns the sorted union.
    fn count_step(
        &mut self,
        layer: usize,
        ids: &[i32],
        positions: usize,
        forced: bool,
    ) -> Vec<usize> {
        let mut rows = vec![0u32; self.experts];
        for &e in ids {
            if e >= 0 && (e as usize) < self.experts {
                rows[e as usize] += 1;
            }
        }
        let union: Vec<usize> = (0..self.experts).filter(|&e| rows[e] > 0).collect();
        self.stats.rows += ids.len() as u64;
        self.score_prediction(layer, &union);
        self.tick += 1;
        let misses = self.slots[layer].touch(&union, &rows, positions, self.tick, self.policy);
        self.stats.hits += union.len() as u64 - misses;
        self.stats.misses += misses;
        if let Some(trace) = &mut self.trace {
            let mut buf = Vec::with_capacity(12 + 2 * ids.len());
            buf.extend_from_slice(&(layer as u32).to_le_bytes());
            let flag = if forced { TRACE_FORCED } else { 0 };
            buf.extend_from_slice(&((positions as u32 & !TRACE_FORCED) | flag).to_le_bytes());
            buf.extend_from_slice(&(ids.len() as u32).to_le_bytes());
            for &e in ids {
                buf.extend_from_slice(&(e.clamp(0, u16::MAX as i32) as u16).to_le_bytes());
            }
            if trace.write_all(&buf).is_err() {
                self.trace = None;
            }
        }
        union
    }

    /// Bring `layer`'s arena to its quota: allocate it, or grow it in place
    /// of the old one (slots keep their numbers).
    fn ensure_arena(&mut self, layer: usize) -> R<()> {
        let quota = self.slots[layer].quota;
        let cap = self.slots[layer].cap();
        if quota == 0 || cap >= quota {
            return Ok(());
        }
        let keep: Vec<usize> = (0..cap).collect();
        let arena = match &self.slots[layer].arena {
            Some(old) => old.compact(&keep, quota)?,
            None => Arena::zeros(&self.layout, layer, quota)?,
        };
        let s = &mut self.slots[layer];
        s.arena = Some(arena);
        s.expert_of.resize(quota, NONE);
        s.table = None;
        Ok(())
    }

    /// Shrink `layer`'s arena to `cap` slots, keeping its hottest experts.
    fn resize(&mut self, layer: usize, cap: usize) -> R<()> {
        let policy = self.policy;
        let s = &mut self.slots[layer];
        let mut live: Vec<(usize, usize)> = s
            .expert_of
            .iter()
            .enumerate()
            .filter(|&(_, &e)| e != NONE)
            .map(|(slot, &e)| (slot, e as usize))
            .collect();
        live.sort_by(|a, b| {
            s.key(b.1, policy)
                .partial_cmp(&s.key(a.1, policy))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let evicted = live.len().saturating_sub(cap) as u64;
        live.truncate(cap);
        if cap == 0 {
            let experts = s.slot_of.len();
            s.arena = None;
            s.expert_of.clear();
            s.slot_of = vec![NONE; experts];
            s.table = None;
            self.stats.evictions += evicted;
            return Ok(());
        }
        let keep: Vec<usize> = live.iter().map(|&(slot, _)| slot).collect();
        let arena = match &s.arena {
            Some(old) => old.compact(&keep, cap)?,
            None => return Ok(()),
        };
        let experts = s.slot_of.len();
        s.arena = Some(arena);
        s.slot_of = vec![NONE; experts];
        s.expert_of = vec![NONE; cap];
        for (slot, &(_, e)) in live.iter().enumerate() {
            s.slot_of[e] = slot as u32;
            s.expert_of[slot] = e as u32;
        }
        s.table = None;
        self.stats.evictions += evicted;
        Ok(())
    }

    /// Make the missed experts of `union` (sorted, already counted) resident
    /// where the policy keeps them; with `force` every one of them (the
    /// fused kernels read all routed experts from the arena). Returns the
    /// records of missed experts the arena did not take.
    fn admit(
        &mut self,
        layer: usize,
        union: &[usize],
        force: bool,
    ) -> R<HashMap<usize, Vec<QuantLinear>>> {
        let missing: Vec<usize> = union
            .iter()
            .copied()
            .filter(|&e| !self.slots[layer].resident(e))
            .collect();
        if missing.is_empty() {
            return Ok(HashMap::new());
        }
        self.ensure_arena(layer)?;
        let policy = self.policy;
        let s = &self.slots[layer];
        if force && s.cap() < union.len() {
            return Err(Error::InvalidConfig(format!(
                "expert cache: layer {layer} holds {} slots, a step routes to {} experts; \
                 raise the budget",
                s.cap(),
                union.len()
            )));
        }
        let placed = s.placement(union, &missing, force, policy);
        if force && placed.len() < missing.len() {
            return Err(Error::InvalidConfig(format!(
                "expert cache: layer {layer} cannot place {} routed experts",
                missing.len()
            )));
        }
        let records = self.load(layer, &missing)?;
        if !placed.is_empty() {
            let arena = self.slots[layer].arena.as_ref().expect("ensured");
            if !arena.settle(SETTLE)? {
                self.stats.arena_copies += 1;
            }
        }
        let mut transient = HashMap::new();
        let target: HashMap<usize, usize> = placed.iter().copied().collect();
        for (e, record) in records {
            match target.get(&e) {
                Some(&slot) => {
                    let s = &mut self.slots[layer];
                    if s.expert_of[slot] != NONE {
                        self.stats.evictions += 1;
                    }
                    s.arena.as_mut().expect("ensured").write(slot, &record)?;
                    s.place(slot, e);
                    self.stats.admitted += 1;
                }
                None => {
                    self.stats.transient += 1;
                    transient.insert(e, record);
                }
            }
        }
        Ok(transient)
    }

    /// Records of `missing` experts of `layer`: prefetched bytes first, the
    /// rest as high-priority reads in groups of the prefetch cap.
    fn load(&mut self, layer: usize, missing: &[usize]) -> R<Vec<(usize, Vec<QuantLinear>)>> {
        let t0 = Instant::now();
        let mut sync = Vec::with_capacity(missing.len());
        let mut staged = Vec::new();
        for &expert in missing {
            match self.take_prefetched(layer, expert)? {
                Some(chunks) => staged.push((expert, chunks)),
                None => sync.push(expert),
            }
        }
        self.stats.stall_ns += t0.elapsed().as_nanos() as u64;
        let record = self.layout.record_bytes(layer, self.side_mode)?;
        self.retire_prefetch(layer);
        let mut out = Vec::with_capacity(missing.len());
        for (expert, chunks) in staged {
            self.stats.prefetch_hits += 1;
            self.stats.prefetch_bytes += record as u64;
            self.stats.bytes_read += record as u64;
            out.push((expert, self.record_from_chunks(layer, expert, &chunks)?));
        }
        // Synchronous misses in groups of at most the prefetch cap, so host
        // read buffers stay within what the plan reserves for them even
        // when a prefill chunk misses all 256 experts of a layer (400 MB).
        let group = (self.prefetch_cap / record.max(1)).max(1);
        for part in sync.chunks(group) {
            let mut segs = Vec::new();
            for &e in part {
                segs.extend(self.layout.expert_segments(layer, e, self.side_mode)?);
            }
            let per = segs.len() / part.len();
            let t1 = Instant::now();
            let chunks = self
                .pool
                .read(&segs, Priority::High)
                .map_err(|e| io_error("expert cache: read", e))?;
            self.stats.stall_ns += t1.elapsed().as_nanos() as u64;
            for (i, &expert) in part.iter().enumerate() {
                self.stats.bytes_read += record as u64;
                out.push((
                    expert,
                    self.record_from_chunks(layer, expert, &chunks[i * per..(i + 1) * per])?,
                ));
            }
        }
        Ok(out)
    }

    fn check_guard(&self, layer: usize) -> R<()> {
        if let Some(limit) = self.guard {
            let m = tachyon_mlx::memory();
            let held = m.active + m.cache + self.prefetch_held();
            // On macOS the process footprint holds MLX's buffers too; it is
            // the number the kernel pages against (it runs 1.5-2.3 GB above
            // MLX's bytes during a cached prefill).
            if let Some(footprint) = super::budget::process_footprint().filter(|&f| f > limit) {
                return Err(Error::InvalidConfig(format!(
                    "fat-free budget exceeded at layer {layer}: process footprint {:.2} GB > {:.2} GB \
                     (MLX active {:.2} + cache {:.2}); lower TACHYON_MAX_CONTEXT / TACHYON_PREFILL_CHUNK \
                     or raise TACHYON_MEM_BUDGET",
                    footprint as f64 / 1e9,
                    limit as f64 / 1e9,
                    m.active as f64 / 1e9,
                    m.cache as f64 / 1e9
                )));
            }
            if held > limit {
                return Err(Error::InvalidConfig(format!(
                    "fat-free budget exceeded at layer {layer}: MLX active {:.2} GB + cache {:.2} GB + prefetch {:.2} GB > {:.2} GB; \
                     lower TACHYON_MAX_CONTEXT / TACHYON_PREFILL_CHUNK or raise TACHYON_MEM_BUDGET",
                    m.active as f64 / 1e9,
                    m.cache as f64 / 1e9,
                    self.prefetch_held() as f64 / 1e9,
                    limit as f64 / 1e9
                )));
            }
        }
        Ok(())
    }

    fn prefetch_held(&self) -> usize {
        self.prefetch.iter().map(|b| b.bytes).sum()
    }

    /// `(target layer, [rows, k] predicted ids)` when a lookahead applies.
    fn predict_array(&self, layer: usize, x: Option<&MlxArray>) -> R<Option<(usize, MlxArray)>> {
        let (Some(look), Some(x)) = (&self.lookahead, x) else {
            return Ok(None);
        };
        let target = layer + look.depth;
        if target >= self.layers {
            return Ok(None);
        }
        let shape = x.shape();
        let d = *shape.last().unwrap_or(&0);
        if d == 0 {
            return Ok(None);
        }
        let rows = shape.iter().product::<usize>() / d;
        let router = &look.routers[target];
        let x2 = x.reshape(&[rows as i64, d as i64])?;
        let rdt = router.dtype();
        let x2 = if x2.dtype() != rdt {
            x2.astype(dtype_from_name(&rdt))?
        } else {
            x2
        };
        let logits = x2.matmul(router)?;
        let k = look.k.min(self.experts);
        let neg = logits.multiply_scalar(-1.0)?;
        let part = neg.argpartition(k as i32 - 1, 1)?;
        let top = part.slice(&[0, 0], &[rows as i32, k as i32], &[1, 1])?;
        Ok(Some((target, top)))
    }

    fn score_prediction(&mut self, layer: usize, union: &[usize]) {
        let Some(look) = &mut self.lookahead else {
            return;
        };
        if let Some(pred) = look.pending.remove(&layer) {
            let used: HashSet<usize> = union.iter().copied().collect();
            self.stats.predicted += pred.len() as u64;
            self.stats.predicted_used += pred.iter().filter(|e| used.contains(e)).count() as u64;
            self.stats.used_unique += union.len() as u64;
        }
    }

    /// Queue the predicted experts of `layer` that are neither resident nor
    /// already queued, as one low-priority batch, within the prefetch cap.
    fn hint(&mut self, layer: usize, guess: &[usize]) -> R<()> {
        if let Some(look) = &mut self.lookahead {
            look.pending.insert(layer, guess.to_vec());
        }
        let queued: HashSet<usize> = self
            .prefetch
            .iter()
            .filter(|b| b.layer == layer)
            .flat_map(|b| b.experts.iter().copied())
            .collect();
        let record = self.layout.record_bytes(layer, self.side_mode)?;
        let mut room = self.prefetch_cap.saturating_sub(self.prefetch_held()) / record.max(1);
        let mut experts = Vec::new();
        for &e in guess {
            if room == 0 {
                break;
            }
            if self.slots[layer].resident(e) || queued.contains(&e) {
                continue;
            }
            experts.push(e);
            room -= 1;
        }
        if experts.is_empty() {
            return Ok(());
        }
        let mut segs = Vec::new();
        for &e in &experts {
            segs.extend(self.layout.expert_segments(layer, e, self.side_mode)?);
        }
        let per = segs.len() / experts.len();
        let bytes = record * experts.len();
        let ticket = self.pool.submit(&segs, Priority::Low);
        self.prefetch.push(PrefetchBatch {
            layer,
            experts,
            per,
            ticket,
            chunks: None,
            bytes,
            taken: HashSet::new(),
        });
        Ok(())
    }

    /// The prefetched bytes of `(layer, expert)`, waiting for (and promoting)
    /// its batch if needed.
    fn take_prefetched(&mut self, layer: usize, expert: usize) -> R<Option<Vec<Chunk>>> {
        let Some(b) = self.prefetch.iter_mut().find(|b| {
            b.layer == layer && b.experts.contains(&expert) && !b.taken.contains(&expert)
        }) else {
            return Ok(None);
        };
        if b.chunks.is_none() {
            if !b.ticket.is_done() {
                self.pool.promote(&b.ticket);
            }
            match b.ticket.wait() {
                Ok(chunks) => b.chunks = Some(chunks),
                // A cancelled or failed prefetch is just a miss.
                Err(_) => {
                    b.taken.extend(b.experts.iter().copied());
                    return Ok(None);
                }
            }
        }
        let pos = b.experts.iter().position(|&e| e == expert).expect("member");
        let chunks = b.chunks.as_ref().expect("filled");
        let out = chunks[pos * b.per..(pos + 1) * b.per].to_vec();
        b.taken.insert(expert);
        Ok(Some(out))
    }

    /// Drop the prefetch batches of `layer` (whatever was not taken was a
    /// misprediction) and any aimed at a layer already well behind.
    fn retire_prefetch(&mut self, layer: usize) {
        let record = self.layout.record_bytes(layer, self.side_mode).unwrap_or(0);
        let mut keep = Vec::with_capacity(self.prefetch.len());
        for b in std::mem::take(&mut self.prefetch) {
            let stale = b.layer == layer || b.layer + 4 < layer;
            if stale {
                if b.chunks.is_some() || b.ticket.is_done() {
                    let unused = b.experts.len() - b.taken.len();
                    self.stats.prefetch_wasted += (unused * record) as u64;
                } else {
                    // Nobody will read it: drop what has not started (the
                    // reader stats count what had).
                    self.pool.cancel(&b.ticket);
                }
            } else {
                keep.push(b);
            }
        }
        self.prefetch = keep;
    }

    /// Read and admit this layer's full scales/biases stacks once
    /// ([`SideMode::Layer`] only). ~50 MB a layer, one coalesced batch.
    fn ensure_side(&mut self, layer: usize) -> R<()> {
        if self.side_mode != SideMode::Layer || self.side[layer].iter().all(Option::is_some) {
            return Ok(());
        }
        let mut segs = Vec::new();
        for proj in PROJS {
            let p = self.layout.proj(layer, proj)?;
            segs.push(p.scales_full);
            if let Some(b) = p.biases_full {
                segs.push(b);
            }
        }
        let bytes: usize = segs.iter().map(|s| s.len).sum();
        if bytes > self.budget {
            return Err(Error::InvalidConfig(format!(
                "expert cache: layer {layer} side is {bytes} bytes, budget is {}",
                self.budget
            )));
        }
        let t0 = Instant::now();
        let chunks = self
            .pool
            .read(&segs, Priority::High)
            .map_err(|e| io_error("expert cache: side read", e))?;
        self.stats.stall_ns += t0.elapsed().as_nanos() as u64;
        let mut it = chunks.into_iter();
        for proj in PROJS {
            let p = self.layout.proj(layer, proj)?;
            let s = it.next().expect("scales chunk");
            let scales =
                MlxArray::from_bytes(&p.scales_full_shape, p.meta.scales_dtype, s.as_slice())?;
            let mut side_bytes = s.len();
            let biases = match (&p.biases_full_shape, &p.meta.biases) {
                (Some(shape), Some((_, dtype))) => {
                    let b = it.next().expect("biases chunk");
                    side_bytes += b.len();
                    Some(MlxArray::from_bytes(shape, *dtype, b.as_slice())?)
                }
                _ => None,
            };
            self.stats.bytes_read += side_bytes as u64;
            self.side[layer][proj] = Some(Side {
                scales,
                biases,
                bytes: side_bytes,
            });
        }
        Ok(())
    }

    /// Build one expert's record from its read chunks.
    fn record_from_chunks(
        &self,
        layer: usize,
        expert: usize,
        chunks: &[Chunk],
    ) -> R<Vec<QuantLinear>> {
        let mut out = Vec::with_capacity(3);
        let mut side_it = chunks.iter().skip(3);
        for proj in PROJS {
            let meta = self.layout.meta(layer, proj)?;
            let weight = meta.into_weight(chunks[proj].as_slice())?;
            let (scales, biases) = match self.side_mode {
                SideMode::Expert => {
                    let s = side_it.next().ok_or_else(|| {
                        Error::InvalidConfig("expert cache: scales chunk missing".into())
                    })?;
                    let scales =
                        MlxArray::from_bytes(&meta.scales_shape, meta.scales_dtype, s.as_slice())?;
                    let biases = match &meta.biases {
                        Some((shape, dtype)) => {
                            let b = side_it.next().ok_or_else(|| {
                                Error::InvalidConfig("expert cache: biases chunk missing".into())
                            })?;
                            Some(MlxArray::from_bytes(shape, *dtype, b.as_slice())?)
                        }
                        None => None,
                    };
                    (scales, biases)
                }
                SideMode::Layer => self.side_rows(layer, proj, expert)?,
            };
            out.push(QuantLinear {
                weight,
                scales,
                biases,
                group_size: meta.group_size,
                bits: meta.bits,
                mode: meta.mode.clone(),
            });
        }
        Ok(out)
    }

    /// This expert's `[out, in/group]` rows of the layer's resident stacks.
    fn side_rows(
        &self,
        layer: usize,
        proj: usize,
        expert: usize,
    ) -> R<(MlxArray, Option<MlxArray>)> {
        let side = self.side[layer][proj]
            .as_ref()
            .ok_or_else(|| Error::InvalidConfig("expert cache: side tensor not loaded".into()))?;
        let row = |a: &MlxArray| -> R<MlxArray> {
            let s = a.shape();
            a.slice(
                &[expert as i32, 0, 0],
                &[expert as i32 + 1, s[1] as i32, s[2] as i32],
                &[1, 1, 1],
            )?
            .reshape(&[s[1] as i64, s[2] as i64])
        };
        Ok((
            row(&side.scales)?,
            side.biases.as_ref().map(row).transpose()?,
        ))
    }

    /// One projection of `union` stacked `[union, out, ...]` in union order:
    /// arena slots for resident experts, `transient` records for the rest.
    fn stack(
        &self,
        layer: usize,
        union: &[usize],
        transient: &HashMap<usize, Vec<QuantLinear>>,
        proj: usize,
    ) -> R<QuantLinear> {
        let has_biases = self.layout.meta(layer, proj)?.biases.is_some();
        let s = &self.slots[layer];
        let mut parts: [Vec<MlxArray>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for &expert in union {
            let member = if s.resident(expert) {
                let arena = s.arena.as_ref().expect("resident implies an arena");
                arena.member(proj, s.slot_of[expert] as usize)?
            } else {
                let q = &transient.get(&expert).ok_or_else(|| {
                    Error::InvalidConfig("expert cache: union member missing".into())
                })?[proj];
                [
                    Some(with_expert_axis(&q.weight)?),
                    Some(with_expert_axis(&q.scales)?),
                    q.biases.as_ref().map(with_expert_axis).transpose()?,
                ]
            };
            for (i, m) in member.into_iter().enumerate() {
                if let Some(m) = m {
                    parts[i].push(m);
                }
            }
        }
        if has_biases && parts[2].len() != union.len() {
            return Err(Error::InvalidConfig(
                "expert cache: mixed biases in one union".into(),
            ));
        }
        let cat = |v: &Vec<MlxArray>| -> R<MlxArray> {
            let refs: Vec<&MlxArray> = v.iter().collect();
            tachyon_mlx::concatenate(&refs, 0)
        };
        let meta = self.layout.meta(layer, proj)?;
        Ok(QuantLinear {
            weight: cat(&parts[0])?,
            scales: cat(&parts[1])?,
            biases: if has_biases {
                Some(cat(&parts[2])?)
            } else {
                None
            },
            group_size: meta.group_size,
            bits: meta.bits,
            mode: meta.mode.clone(),
        })
    }
}

/// One expert's `[out, packed]` matrix as a single-expert `[1, out, packed]`
/// stack member.
fn with_expert_axis(a: &MlxArray) -> R<MlxArray> {
    let shape = a.shape();
    if shape.len() != 2 {
        return Err(Error::InvalidConfig(format!(
            "expert cache: a record slice has shape {shape:?}, expected [out, packed]"
        )));
    }
    a.reshape(&[1, shape[0] as i64, shape[1] as i64])
}

/// The resident `mx.gather_qmm` call, over a union stack and its remapped idx.
pub fn gather_prepared(x: &MlxArray, q: &QuantLinear, idx: &MlxArray) -> R<MlxArray> {
    tachyon_mlx::gather_qmm(
        x,
        &q.weight,
        &q.scales,
        q.biases.as_ref(),
        Some(idx),
        true,
        q.group_size,
        q.bits,
        &q.mode,
        false,
    )
}

/// The cache handle one [`SwitchGlu`](super::layers::SwitchGlu) keeps.
#[derive(Clone)]
pub struct CachedExperts {
    pub cache: Rc<RefCell<ExpertCache>>,
    pub layer: usize,
}

impl CachedExperts {
    pub fn prepare(&self, idx: &MlxArray, x: Option<&MlxArray>) -> R<Prepared> {
        self.cache.borrow_mut().prepare(self.layer, idx, x)
    }

    fn experts(&self) -> usize {
        self.cache.borrow().experts
    }
}

/// One position of a cached MoE block through the resident fused kernels:
/// the fused router, then the experts over the layer's slot arena with slot
/// ids in place of expert ids. With `spec` the ids are remapped on the device
/// and not read: the returned ids must be checked with
/// [`ExpertCache::verify_step`] before the result is trusted (a non-resident
/// expert reads slot 0). Without it the ids are read here and every routed
/// expert is made resident first, so the result is exact.
/// One position of a cached block through the fused kernels, the routed
/// experts read from `cached`'s arena by slot. With `spec` the ids are
/// remapped on the device and returned for the caller to verify; without it
/// they are read first and every routed expert is made resident.
pub(crate) fn fused_step(
    fused: &super::fused::Fused,
    m: &super::layers::Moe,
    cached: &CachedExperts,
    x: &MlxArray,
    spec: bool,
) -> R<(MlxArray, Option<MlxArray>)> {
    let (idx, weight) = fused.moe_route(m, x)?;
    let (slots, keep) = if spec {
        let slots = cached.cache.borrow_mut().device_slots(cached.layer, &idx)?;
        (slots, Some(idx))
    } else {
        let slots = cached
            .cache
            .borrow_mut()
            .step_slots(cached.layer, &idx, Some(x))?;
        (slots, None)
    };
    let mats = cached.cache.borrow().arena(cached.layer)?;
    let w = super::fused::RoutedWeights {
        gate: &mats[PROJ_GATE],
        up: &mats[PROJ_UP],
        down: &mats[PROJ_DOWN],
    };
    let y = fused.moe_experts_with(m, w, x, &slots, &weight)?;
    Ok((y, keep))
}

/// One product over a union stack with the resident path's kernel choice:
/// the short-tile kernel when `rows` were prepared, else MLX's gather.
fn union_gather(
    q: &QuantLinear,
    x: &MlxArray,
    idx: &MlxArray,
    rows: Option<&super::moe_qmm::SortedGather>,
    sorted: bool,
) -> R<MlxArray> {
    if let Some(rows) = rows {
        if let Some(y) = super::moe_qmm::forward(&q.into(), x, rows)? {
            return Ok(y);
        }
    }
    tachyon_mlx::gather_qmm(
        x,
        &q.weight,
        &q.scales,
        q.biases.as_ref(),
        Some(idx),
        true,
        q.group_size,
        q.bits,
        &q.mode,
        sorted,
    )
}

/// The routed gate/up/down of [`SwitchGlu::forward_rows`] for a cached layer,
/// with the kernels the resident branch runs on the full matrix.
///
/// `gather_idx` is in sorted order when `sorted_qmm`. The union stack holds
/// only the routed experts (ids remapped, order kept), so each expert's rows
/// and their order are the resident's; what could differ is MLX's choice of
/// kernel. `gather_qmm_rhs` is picked by `rows / experts >= 4`, with the
/// expert count of the weight it is handed. The union is smaller than the
/// resident `E`, so MLX alone would switch to the tiled kernel for row counts
/// where the resident model runs the per-row one. The choice is therefore
/// made here with the resident expert count; the tiled kernel's output
/// depends only on each expert's own rows, so running it over the union gives
/// the resident bits, and when the resident would not tile, `sorted=false`
/// keeps MLX from tiling over the union. The fused gate/up is built per call
/// from the stacked gate and up (one copy), never kept.
///
/// `x` is the layer's MoE input `[b, s, d]`; with a router lookahead it
/// predicts a later layer's experts ([`ExpertCache::prepare`]). It does not
/// enter this layer's product.
pub(crate) fn forward_union(
    cached: &CachedExperts,
    x: Option<&MlxArray>,
    x_in: &MlxArray,
    gather_idx: &MlxArray,
    policy: &super::moe::RouterPolicy,
    sorted_qmm: bool,
) -> R<MlxArray> {
    let prepared = cached.prepare(gather_idx, x)?;
    let union = prepared.gate.weight.shape().first().copied().unwrap_or(0);
    let routed: usize = gather_idx.shape().iter().product();
    let tiled = sorted_qmm && super::moe_qmm::mlx_runs_rhs(routed, cached.experts());
    let rows = if tiled {
        super::moe_qmm::prepare(&prepared.idx, union)?
    } else {
        None
    };
    let Prepared {
        gate,
        up,
        down,
        idx,
    } = prepared;
    let (gate, up) = if policy.fuse_gate_up {
        let hidden = gate.weight.shape().get(1).copied().unwrap_or(0);
        let fused = super::moe::FusedGateUp::build(
            &super::layers::SwitchLinear { w: gate, hidden },
            &super::layers::SwitchLinear { w: up, hidden },
        )?;
        fused.gate_up_rows(x_in, &idx, tiled, rows.as_ref())?
    } else {
        let up = union_gather(&up, x_in, &idx, rows.as_ref(), tiled)?;
        let gate = union_gather(&gate, x_in, &idx, rows.as_ref(), tiled)?;
        (gate, up)
    };
    let act = gate.silu()?.multiply(&up)?;
    union_gather(&down, &act, &idx, rows.as_ref(), tiled)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;
    use tachyon_core::DType;
    use tachyon_mlx::MlxArray;

    use crate::qwen4::layers::{SwitchGlu, SwitchLinear};
    use crate::qwen4::moe::{synthetic_switch, synthetic_values};

    /// Host bytes of an MLX array of `u32`/`f32` values (tests only).
    fn host_bytes(a: &MlxArray) -> Vec<u8> {
        match a.dtype().as_str() {
            "uint32" | "int32" => a
                .astype(DType::I32)
                .expect("bits")
                .to_vec_i32()
                .expect("i32")
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            "float32" => a
                .to_vec_f32()
                .expect("f32")
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
            "bfloat16" | "float16" => a.to_bytes().expect("bytes"),
            other => panic!("test serializer: dtype {other}"),
        }
    }

    /// Write the switch's three projections, expert-stacked, into one file
    /// in a checkpoint-like order (all weights, then scales, then biases),
    /// repeated for `layers` layers, and describe it as an [`ExpertLayout`].
    pub(crate) fn file_layout(switches: &[&SwitchGlu], tag: &str) -> ExpertLayout {
        let dir = std::env::temp_dir().join(format!("tachyon-moe-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let path = dir.join(format!("{tag}.bin"));
        let mut file = std::fs::File::create(&path).expect("file");
        let mut offset = 0u64;
        let mut write = |bytes: &[u8]| -> Segment {
            // A little padding so segments are not 4K-aligned.
            file.write_all(&[0u8; 24]).expect("pad");
            offset += 24;
            file.write_all(bytes).expect("write");
            let seg = Segment {
                file: 0,
                offset,
                len: bytes.len(),
            };
            offset += bytes.len() as u64;
            seg
        };
        let experts = switches[0].gate.w.weight.shape()[0];
        let split = |seg: Segment| -> Vec<Segment> {
            let block = seg.len / experts;
            (0..experts)
                .map(|e| Segment {
                    file: 0,
                    offset: seg.offset + (e * block) as u64,
                    len: block,
                })
                .collect()
        };
        let mut layers = Vec::new();
        for switch in switches {
            let lins: [&SwitchLinear; 3] = [&switch.gate, &switch.up, &switch.down];
            let weights: Vec<Segment> = lins
                .iter()
                .map(|l| write(&host_bytes(&l.w.weight)))
                .collect();
            let scales: Vec<Segment> = lins
                .iter()
                .map(|l| write(&host_bytes(&l.w.scales)))
                .collect();
            let biases: Vec<Option<Segment>> = lins
                .iter()
                .map(|l| l.w.biases.as_ref().map(|b| write(&host_bytes(b))))
                .collect();
            let mut projs = Vec::new();
            for (p, l) in lins.iter().enumerate() {
                let ws = l.w.weight.shape();
                let ss = l.w.scales.shape();
                let meta = ProjMeta {
                    weight_shape: ws[1..].to_vec(),
                    weight_dtype: dtype_from_name(&l.w.weight.dtype()),
                    scales_shape: ss[1..].to_vec(),
                    scales_dtype: dtype_from_name(&l.w.scales.dtype()),
                    biases: l
                        .w
                        .biases
                        .as_ref()
                        .map(|b| (b.shape()[1..].to_vec(), dtype_from_name(&b.dtype()))),
                    group_size: l.w.group_size,
                    bits: l.w.bits,
                    mode: l.w.mode.clone(),
                };
                projs.push(ProjLayout {
                    weight: split(weights[p]),
                    scales: split(scales[p]),
                    biases: biases[p].map(split),
                    scales_full: scales[p],
                    biases_full: biases[p],
                    scales_full_shape: ss.clone(),
                    biases_full_shape: l.w.biases.as_ref().map(|b| b.shape()),
                    meta,
                });
            }
            layers.push(projs);
        }
        drop(file);
        ExpertLayout {
            paths: vec![path],
            layers,
            experts,
        }
    }

    pub(crate) fn resident_with_seed(experts: usize, seed: u64) -> SwitchGlu {
        SwitchGlu::new(
            synthetic_switch(experts, 32, 64, 32, 4, 11 + seed),
            synthetic_switch(experts, 32, 64, 32, 4, 22 + seed),
            synthetic_switch(experts, 64, 32, 32, 4, 33 + seed),
        )
    }

    pub(crate) fn resident(experts: usize) -> SwitchGlu {
        resident_with_seed(experts, 0)
    }

    fn cached_layer(
        cache: &Rc<RefCell<ExpertCache>>,
        resident: &SwitchGlu,
        layer: usize,
    ) -> SwitchGlu {
        let placeholder = |proj| {
            cache
                .borrow()
                .placeholder(layer, proj)
                .expect("placeholder")
        };
        SwitchGlu {
            gate: SwitchLinear {
                w: placeholder(PROJ_GATE),
                hidden: resident.gate.hidden,
            },
            up: SwitchLinear {
                w: placeholder(PROJ_UP),
                hidden: resident.up.hidden,
            },
            down: SwitchLinear {
                w: placeholder(PROJ_DOWN),
                hidden: resident.down.hidden,
            },
            fused: std::cell::OnceCell::new(),
            cache: Some(CachedExperts {
                cache: cache.clone(),
                layer,
            }),
        }
    }

    fn cached_glu(resident: &SwitchGlu, budget: usize, side: SideMode, tag: &str) -> SwitchGlu {
        let layout = file_layout(&[resident], tag);
        let cache = Rc::new(RefCell::new(
            ExpertCache::from_layout(layout, budget, side).expect("cache"),
        ));
        cached_layer(&cache, resident, 0)
    }

    #[test]
    fn placeholder_has_no_experts() {
        let resident = resident(6);
        let cached = cached_glu(&resident, 1 << 30, SideMode::Layer, "placeholder");
        assert_eq!(cached.gate.w.weight.shape()[0], 0);
        assert_eq!(cached.gate.w.weight.shape()[1], 32);
        assert_eq!(cached.gate.w.weight.shape()[2], 8);
        assert!(cached.fused.get().is_none());
    }

    /// Routed ids: `top_k` distinct experts per position drawn from `pool`.
    fn routed(seed: u64, positions: usize, top_k: usize, pool: &[i32]) -> Vec<i32> {
        let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(7);
        let mut ids = Vec::with_capacity(positions * top_k);
        for _ in 0..positions {
            let mut picked: Vec<i32> = Vec::new();
            while picked.len() < top_k {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let e = pool[(state >> 33) as usize % pool.len()];
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            ids.extend(picked);
        }
        ids
    }

    /// The cached layer against the resident one on the same routed rows.
    /// Shapes satisfy the short-tile kernel (4-bit, group 64, n % 32, k % 64)
    /// so that where MLX tiles the gather, so does the resident path here.
    /// Both side modes: the stacked scales/biases come from the layer's
    /// resident side or from each expert's own record.
    fn check_parity(
        experts: usize,
        (b, s, top_k): (usize, usize, usize),
        pool: &[i32],
        fuse_gate_up: bool,
        sort_rows: bool,
        label: &str,
    ) {
        for side in [SideMode::Layer, SideMode::Expert] {
            check_parity_side(
                experts,
                (b, s, top_k),
                pool,
                fuse_gate_up,
                sort_rows,
                side,
                label,
            );
        }
    }

    fn check_parity_side(
        experts: usize,
        (b, s, top_k): (usize, usize, usize),
        pool: &[i32],
        fuse_gate_up: bool,
        sort_rows: bool,
        side: SideMode,
        label: &str,
    ) {
        let resident = crate::qwen4::layers::SwitchGlu::new(
            synthetic_switch(experts, 64, 128, 64, 4, 11),
            synthetic_switch(experts, 64, 128, 64, 4, 22),
            synthetic_switch(experts, 128, 64, 64, 4, 33),
        );
        let tag: String = format!("parity-{label}-{side:?}-{fuse_gate_up}-{sort_rows}")
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let cached = cached_glu(&resident, 1 << 30, side, &tag);
        let x = MlxArray::from_f32(&[b, s, 128], &synthetic_values(b * s * 128, 99))
            .expect("x")
            .astype(DType::BF16)
            .expect("bf16 x");
        let ids = routed(5, b * s, top_k, pool);
        let idx = crate::qwen4::weights::i32_array(&[b, s, top_k], &ids).expect("idx");
        let mut policy = super::super::moe::RouterPolicy::parity();
        policy.fuse_gate_up = fuse_gate_up;
        policy.sort_rows = sort_rows;
        let (want, _) = resident
            .forward_rows(&x, &idx, b, s, top_k, &policy)
            .expect("resident rows");
        let (got, _) = cached
            .forward_rows(&x, &idx, b, s, top_k, &policy)
            .expect("cached rows");
        assert_eq!(want.shape(), got.shape());
        let (a, c) = (
            want.astype(DType::F32).unwrap().to_vec_f32().expect("want"),
            got.astype(DType::F32).unwrap().to_vec_f32().expect("got"),
        );
        let bad = a
            .iter()
            .zip(&c)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count();
        let diff = a
            .iter()
            .zip(&c)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(
            bad,
            0,
            "{label} ({side:?} side, fuse={fuse_gate_up} sort={sort_rows}): {bad} of {} values differ, max abs {diff:e}",
            a.len()
        );
    }

    #[test]
    fn cached_forward_matches_the_resident_path() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let experts = 6;
        // The original case: 6 experts, 4 routed, 12 rows, unsorted.
        let policy = super::super::moe::RouterPolicy::parity();
        let resident = crate::qwen4::layers::SwitchGlu::new(
            synthetic_switch(experts, 32, 64, 32, 4, 11),
            synthetic_switch(experts, 32, 64, 32, 4, 22),
            synthetic_switch(experts, 64, 32, 32, 4, 33),
        );
        let cached = cached_glu(&resident, 1 << 30, SideMode::Layer, "match-original");
        let (b, s, top_k) = (2usize, 3usize, 2usize);
        let x = MlxArray::from_f32(&[b, s, 64], &synthetic_values(b * s * 64, 99))
            .expect("x")
            .astype(DType::BF16)
            .expect("bf16 x");
        let ids = [0i32, 2, 2, 5, 1, 0, 4, 4, 2, 3, 1, 5];
        let idx = crate::qwen4::weights::i32_array(&[b, s, top_k], &ids).expect("idx");
        let (want, _) = resident
            .forward_rows(&x, &idx, b, s, top_k, &policy)
            .expect("resident rows");
        let (got, _) = cached
            .forward_rows(&x, &idx, b, s, top_k, &policy)
            .expect("cached rows");
        assert_eq!(want.to_vec_f32().unwrap(), got.to_vec_f32().unwrap());
    }

    /// Above the sorted threshold (rows > 4 x experts) the cached layer must
    /// run the resident kernels: sorted rows, the short-tile gather, the
    /// fused gate/up.
    #[test]
    fn cached_forward_matches_the_resident_path_at_prefill_sizes() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let all6: Vec<i32> = (0..6).collect();
        let some8 = [0i32, 1, 2, 3, 5, 6];
        for fuse in [false, true] {
            // 64 rows over 6 experts: MLX tiles in both.
            check_parity(6, (1, 32, 2), &all6, fuse, true, "b1 s32 k2 e6");
            // Experts 4 and 7 never routed.
            check_parity(8, (1, 48, 2), &some8, fuse, true, "b1 s48 k2 e8 unrouted");
            // 24 rows: resident 24/8 < 4 (per-row gather), union 24/5 >= 4.
            check_parity(
                8,
                (1, 12, 2),
                &[0, 1, 3, 5, 6],
                fuse,
                true,
                "union tiles, resident does not",
            );
            // Several batches.
            check_parity(6, (2, 20, 2), &all6, fuse, true, "b2 s20 k2 e6");
        }
    }

    /// Decode-sized calls: no sorting, one position, the policy's fusion.
    #[test]
    fn cached_forward_matches_the_resident_path_at_decode_sizes() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let all6: Vec<i32> = (0..6).collect();
        for fuse in [false, true] {
            check_parity(6, (1, 1, 2), &all6, fuse, false, "decode s1");
            check_parity(6, (1, 3, 2), &all6, fuse, false, "verify s3");
        }
    }

    /// The production policy (`MoeConfig` as the engine resolves it) at a
    /// prefill chunk.
    #[test]
    fn cached_forward_matches_under_the_production_policy() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use super::super::moe::{GateUpFusion, MoeConfig, SortPolicy};
        let cfg = MoeConfig {
            gate_up_fusion: GateUpFusion::Fused,
            sort_policy: SortPolicy::WhenBatchAtLeast64,
            ..Default::default()
        };
        let p = cfg.policy(64);
        assert!(p.fuse_gate_up && p.sort_rows);
        check_parity(
            6,
            (1, 32, 2),
            &[0, 1, 2, 3, 4, 5],
            p.fuse_gate_up,
            p.sort_rows,
            "production",
        );
        let p = cfg.policy(2);
        assert!(p.fuse_gate_up && !p.sort_rows);
        check_parity(
            6,
            (1, 1, 2),
            &[0, 1, 2, 3, 4, 5],
            p.fuse_gate_up,
            p.sort_rows,
            "production decode",
        );
    }

    /// Cost of the union forward for one layer at a prefill chunk, against the
    /// plain gather it replaces. `cargo test --release -- --ignored --nocapture
    /// union_forward_cost` (under the GPU lock).
    #[test]
    #[ignore]
    fn union_forward_cost() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (experts, s, top_k, hidden, moe) = (128usize, 1024usize, 8usize, 2048usize, 512usize);
        let resident = crate::qwen4::layers::SwitchGlu::new(
            synthetic_switch(experts, moe, hidden, 64, 4, 11),
            synthetic_switch(experts, moe, hidden, 64, 4, 22),
            synthetic_switch(experts, hidden, moe, 64, 4, 33),
        );
        let cached = cached_glu(&resident, 1 << 34, SideMode::Layer, "union-cost");
        let x = MlxArray::from_f32(&[1, s, hidden], &synthetic_values(s * hidden, 99))
            .unwrap()
            .astype(DType::BF16)
            .unwrap();
        let pool: Vec<i32> = (0..experts as i32).collect();
        let ids = routed(5, s, top_k, &pool);
        let idx = crate::qwen4::weights::i32_array(&[1, s, top_k], &ids).unwrap();
        let sorted = crate::qwen4::moe::sort_routed_rows(&idx, 1, s, top_k).unwrap();
        let source = sorted.order.floor_divide_scalar(top_k as f32).unwrap();
        let rows = crate::qwen4::ops::reshape(&x, &[s, 1, hidden])
            .unwrap()
            .take(&source, 0)
            .unwrap();
        let x_in = crate::qwen4::ops::reshape(&rows, &[1, s, top_k, 1, hidden]).unwrap();
        let handle = cached.cache.as_ref().unwrap();
        let policy = {
            let mut p = super::super::moe::RouterPolicy::parity();
            p.fuse_gate_up = true;
            p.sort_rows = true;
            p
        };
        let old = || -> R<Vec<f32>> {
            let p = handle.prepare(&sorted.indices, None)?;
            let up = gather_prepared(&x_in, &p.up, &p.idx)?;
            let gate = gather_prepared(&x_in, &p.gate, &p.idx)?;
            let act = gate.silu()?.multiply(&up)?;
            gather_prepared(&act, &p.down, &p.idx)?
                .astype(DType::F32)?
                .to_vec_f32()
        };
        let new = || -> R<Vec<f32>> {
            forward_union(handle, None, &x_in, &sorted.indices, &policy, true)?
                .astype(DType::F32)?
                .to_vec_f32()
        };
        let time = |f: &dyn Fn() -> R<Vec<f32>>| {
            f().unwrap();
            let t = std::time::Instant::now();
            for _ in 0..5 {
                f().unwrap();
            }
            t.elapsed().as_secs_f64() * 1000.0 / 5.0
        };
        let (t_old, t_new) = (time(&old), time(&new));
        eprintln!(
            "union forward, 1 layer, s={s} top_k={top_k} experts={experts} hidden={hidden} moe={moe}: plain gather {t_old:.2} ms, resident kernels {t_new:.2} ms"
        );
    }

    fn input(b: usize, s: usize) -> MlxArray {
        MlxArray::from_f32(&[b, s, 64], &synthetic_values(b * s * 64, 99))
            .expect("x")
            .astype(DType::BF16)
            .expect("bf16 x")
    }

    fn forward_both(resident: &SwitchGlu, cached: &SwitchGlu) {
        let (b, s, top_k) = (2usize, 3usize, 2usize);
        let x = input(b, s);
        // Route 5 of 6 experts, with repeats across rows.
        let ids = [0i32, 2, 2, 5, 1, 0, 4, 4, 2, 3, 1, 5];
        let idx = crate::qwen4::weights::i32_array(&[b, s, top_k], &ids).expect("idx");
        let policy = super::super::moe::RouterPolicy::parity();
        let (want, _) = resident
            .forward_rows(&x, &idx, b, s, top_k, &policy)
            .expect("resident rows");
        for pass in 0..2 {
            let (got, _) = cached
                .forward_rows(&x, &idx, b, s, top_k, &policy)
                .expect("cached rows");
            assert_eq!(want.shape(), got.shape());
            assert_eq!(
                want.to_vec_f32().expect("want"),
                got.to_vec_f32().expect("got"),
                "pass {pass}: the union gather reproduces the resident gather"
            );
        }
    }

    #[test]
    fn cached_forward_matches_the_resident_path_layer_side() {
        let resident = resident(6);
        let cached = cached_glu(&resident, 1 << 30, SideMode::Layer, "match-layer");
        forward_both(&resident, &cached);
    }

    #[test]
    fn cached_forward_matches_the_resident_path_expert_side() {
        let resident = resident(6);
        let cached = cached_glu(&resident, 1 << 30, SideMode::Expert, "match-expert");
        forward_both(&resident, &cached);
        let stats = cached.cache.as_ref().unwrap().cache.borrow().stats();
        assert!(stats.hits > 0 && stats.misses > 0);
        assert!(stats.io.reads > 0);
    }

    #[test]
    fn tight_budget_evicts_but_stays_exact() {
        let resident = resident(6);
        let layout = file_layout(&[&resident], "tight-probe");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        // Exactly the 6-expert union of the routed ids, nothing more.
        let cached = cached_glu(&resident, 6 * record, SideMode::Expert, "tight");
        forward_both(&resident, &cached);
        let cache = cached.cache.as_ref().unwrap().cache.clone();
        assert!(cache.borrow().used_bytes() <= 6 * record);
    }

    #[test]
    fn evicts_and_counts() {
        let resident = resident(6);
        let layout = file_layout(&[&resident], "evict-probe");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let side = layout.layer_side_bytes(0).unwrap();
        let budget = side + 2 * record;
        for policy in [
            Policy::Lru,
            Policy::Lfu {
                half_life: DEFAULT_HALF_LIFE,
            },
        ] {
            let cached = cached_glu(&resident, budget, SideMode::Layer, "evict");
            let cache = cached.cache.as_ref().expect("cache").cache.clone();
            let mut c = cache.borrow_mut();
            c.set_policy(policy);
            assert_eq!(
                c.quotas(),
                vec![2],
                "the layer sides are pinned, two slots remain"
            );
            for e in [0, 1, 0, 2] {
                let idx = crate::qwen4::weights::i32_array(&[1, 1], &[e]).expect("idx");
                c.prepare(0, &idx, None).expect("prepare");
            }
            let stats = c.stats();
            assert_eq!(stats.hits, 1, "{policy:?}: a repeated expert is a hit");
            assert_eq!(
                stats.evictions, 1,
                "{policy:?}: only one record left the cache"
            );
            assert!(
                c.slots[0].resident(0) && c.slots[0].resident(2),
                "{policy:?}: 1 was coldest"
            );
            assert!(stats.used_bytes <= budget, "never exceeds the hard budget");
            c.set_budget(side + record).expect("shrink");
            assert!(c.used_bytes() <= side + record);
            assert!(
                c.slots[0].resident(2) != c.slots[0].resident(0),
                "one expert stays"
            );
        }
    }

    #[test]
    fn lfu_keeps_a_hot_set_through_a_scan() {
        // Experts 0 and 1 are routed every step; 2..6 pass by once each. With
        // two slots LRU lets the scan evict the hot pair, LFU keeps it.
        let resident = resident(6);
        let layout = file_layout(&[&resident], "lfu-scan");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let mut rates = Vec::new();
        for policy in [
            Policy::Lru,
            Policy::Lfu {
                half_life: DEFAULT_HALF_LIFE,
            },
        ] {
            let mut c = ExpertCache::from_layout(layout.clone(), 2 * record, SideMode::Expert)
                .expect("cache");
            c.set_policy(policy);
            let mut trace = TRACE_MAGIC.to_vec();
            for t in 0..40 {
                let ids: Vec<i32> = if t % 4 == 3 {
                    vec![2 + (t / 4 % 4) as i32]
                } else {
                    vec![0, 1]
                };
                let idx = crate::qwen4::weights::i32_array(&[ids.len()], &ids).expect("idx");
                c.prepare(0, &idx, None).expect("prepare");
                for w in [0, 1, ids.len() as u32] {
                    trace.extend_from_slice(&w.to_le_bytes());
                }
                for &e in &ids {
                    trace.extend_from_slice(&(e as u16).to_le_bytes());
                }
            }
            assert!(c.used_bytes() <= 2 * record);
            let st = c.stats();
            let r = replay(&trace, 6, 2, policy).expect("replay");
            assert_eq!(
                (r.hits, r.misses),
                (st.hits, st.misses),
                "{policy:?}: the replay is the cache"
            );
            rates.push(st.hit_rate());
        }
        assert!(
            rates[1] > rates[0],
            "lfu {:.3} vs lru {:.3}",
            rates[1],
            rates[0]
        );
    }

    #[test]
    fn a_warm_hot_set_stays_resident_and_a_shrink_keeps_the_hottest() {
        let resident = resident(6);
        let cached = cached_glu(&resident, 1 << 30, SideMode::Expert, "hot-set");
        let mut c = cached.cache.as_ref().expect("cache").cache.borrow_mut();
        let idx = crate::qwen4::weights::i32_array(&[2], &[0, 1]).expect("idx");
        for _ in 0..5000 {
            c.prepare(0, &idx, None).expect("prepare");
        }
        assert_eq!(c.stats().hits, 2 * 4999);
        let one = crate::qwen4::weights::i32_array(&[1], &[1]).expect("idx");
        c.prepare(0, &one, None).expect("touch 1");
        let record = c.layout.record_bytes(0, SideMode::Expert).unwrap();
        c.set_budget(record).expect("shrink to one record");
        assert_eq!(c.quotas(), vec![1]);
        assert!(c.slots[0].resident(1) && !c.slots[0].resident(0));
    }

    #[test]
    fn a_cyclic_layer_scan_below_one_steps_working_set_still_hits() {
        // 4 layers route 3 experts a token, two of them stable. The budget
        // holds 9 records, less than the 12 of one token: under LFU each
        // layer keeps its stable pair and streams the third.
        let layers: Vec<SwitchGlu> = (0..4).map(|i| resident_with_seed(6, i)).collect();
        let refs: Vec<&SwitchGlu> = layers.iter().collect();
        let layout = file_layout(&refs, "cyclic");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let mut c = ExpertCache::from_layout(layout, 9 * record, SideMode::Expert).expect("cache");
        c.policy = Policy::Lfu {
            half_life: DEFAULT_HALF_LIFE,
        };
        for t in 0..30 {
            for l in 0..4 {
                let ids = [0, 1, 2 + (t % 3) as i32];
                let idx = crate::qwen4::weights::i32_array(&[3], &ids).expect("idx");
                c.prepare(l, &idx, None).expect("prepare");
            }
        }
        let s = c.stats();
        assert!(s.used_bytes <= 9 * record);
        assert!(s.hit_rate() > 0.5, "hit rate {:.3}", s.hit_rate());
        assert!(s.transient > 0, "the third expert is streamed");
    }

    #[test]
    fn a_union_larger_than_the_arena_streams_the_rest_exactly() {
        let resident = resident(6);
        let layout = file_layout(&[&resident], "union-probe");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let cached = cached_glu(&resident, 2 * record, SideMode::Expert, "union");
        forward_both(&resident, &cached);
        let c = cached.cache.as_ref().expect("cache").cache.borrow();
        assert!(c.stats().transient > 0);
        assert!(c.used_bytes() <= 2 * record);
        drop(c);
        let streamed = cached_glu(&resident, 16, SideMode::Expert, "tiny");
        forward_both(&resident, &streamed);
        assert_eq!(
            streamed.cache.as_ref().unwrap().cache.borrow().used_bytes(),
            0
        );
    }

    #[test]
    fn an_arena_write_reuses_the_arena_buffer() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let resident = resident(6);
        let layout = file_layout(&[&resident], "in-place");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let mut c = ExpertCache::from_layout(layout, 2 * record, SideMode::Expert).expect("cache");
        c.fill(0, &[0, 1]).expect("fill");
        let arena = || c.slots[0].arena.as_ref().expect("arena");
        assert!(arena().settle(SETTLE).expect("settle"));
        let before = arena().mats[PROJ_DOWN].weight.buffer_id().expect("id");
        c.fill(0, &[2]).expect("evict one");
        let arena = c.slots[0].arena.as_ref().expect("arena");
        assert!(arena.settle(SETTLE).expect("settle"));
        assert_eq!(
            arena.mats[PROJ_DOWN].weight.buffer_id().expect("id"),
            before
        );
        assert_eq!(c.stats().arena_copies, 0);
        assert_eq!(c.stats().evictions, 1);
    }

    /// A block over an expert cache: the routed matrices are the cache's
    /// placeholders, everything else shares `moe`'s arrays.
    fn cached_moe(
        cache: &Rc<RefCell<ExpertCache>>,
        moe: &super::super::layers::Moe,
    ) -> super::super::layers::Moe {
        let lin = |q: &QuantLinear| QuantLinear {
            weight: q.weight.try_clone().unwrap(),
            scales: q.scales.try_clone().unwrap(),
            biases: q.biases.as_ref().map(|b| b.try_clone().unwrap()),
            group_size: q.group_size,
            bits: q.bits,
            mode: q.mode.clone(),
        };
        super::super::layers::Moe {
            top_k: moe.top_k,
            gate: moe.gate.try_clone().unwrap(),
            gate_t: moe.gate_t.try_clone().unwrap(),
            switch: cached_layer(cache, &moe.switch, 0),
            shared: super::super::layers::Mlp {
                gate: lin(&moe.shared.gate),
                up: lin(&moe.shared.up),
                down: lin(&moe.shared.down),
            },
            shared_gate: lin(&moe.shared_gate),
            cfg: moe.cfg,
        }
    }

    /// One-position steps through the fused kernels from a 12-slot arena
    /// (top-k 8 of 256 experts, so nearly every step evicts) against the
    /// resident fused block, bit for bit: ids read first, and speculative
    /// steps verified after (a miss is filled and run again).
    #[test]
    fn fused_steps_from_the_arena_match_the_resident_kernels() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        use crate::qwen4::fused::tests::{Rng, mismatches, moe_layer, rand_bf16};
        use crate::qwen4::fused::{moe_cached_supported, with_shared};
        let mut rng = Rng(41);
        let moe = moe_layer(&mut rng, 256, false);
        let layout = file_layout(&[&moe.switch], "fused-step");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let side = layout.layer_side_bytes(0).unwrap();
        let xs: Vec<MlxArray> = (0..12)
            .map(|i| {
                let spread = [0.05f32, 1.0, 3.0, 12.0][i % 4];
                rand_bf16(&[1, 1, 2048], &mut rng, -spread, spread)
            })
            .collect();
        for side_mode in [SideMode::Expert, SideMode::Layer] {
            let budget = 12 * record
                + if side_mode == SideMode::Layer {
                    side
                } else {
                    0
                };
            for spec in [false, true] {
                let cache = Rc::new(RefCell::new(
                    ExpertCache::from_layout(layout.clone(), budget, side_mode).expect("cache"),
                ));
                assert_eq!(cache.borrow().quotas(), vec![12]);
                let block = cached_moe(&cache, &moe);
                assert!(moe_cached_supported(&block));
                assert!(cache.borrow().fused_ready(8));
                let cached = block.switch.cache.as_ref().expect("cached");
                with_shared(|fused| {
                    for (step, x) in xs.iter().enumerate() {
                        let at = format!("{side_mode:?} spec={spec} step {step}");
                        let want = fused.moe(&moe, x)?;
                        let (got, ids) = fused_step(fused, &block, cached, x, spec)?;
                        let got = match ids {
                            Some(idx) => {
                                let routed = idx.read_i32()?;
                                if cache.borrow_mut().verify_step(0, &routed, false) {
                                    got
                                } else {
                                    drop(got);
                                    cache.borrow_mut().fill(0, &routed)?;
                                    let (again, idx) = fused_step(fused, &block, cached, x, true)?;
                                    assert_eq!(
                                        idx.expect("ids").read_i32()?,
                                        routed,
                                        "{at}: same routing"
                                    );
                                    assert!(
                                        cache.borrow_mut().verify_step(0, &routed, true),
                                        "{at}"
                                    );
                                    again
                                }
                            }
                            None => got,
                        };
                        assert_eq!(mismatches(&got, &want), 0, "{at}");
                    }
                    Ok(())
                })
                .unwrap();
                let st = cache.borrow().stats();
                eprintln!(
                    "{side_mode:?} spec={spec}: sync {} spec {} misses {} evictions {} copies {}",
                    st.sync_steps, st.spec_steps, st.spec_misses, st.evictions, st.arena_copies
                );
                if spec {
                    assert_eq!(st.spec_steps + st.spec_misses, xs.len() as u64);
                    assert!(st.spec_misses > 0, "a 12-slot arena misses");
                } else {
                    assert_eq!(st.sync_steps, xs.len() as u64);
                }
                assert!(st.evictions > 0);
                assert_eq!(st.arena_copies, 0, "every arena write was in place");
                assert!(cache.borrow().used_bytes() <= budget);
            }
        }
        let _ = std::fs::remove_file(&layout.paths[0]);
    }

    /// Two layers: layer 0's prepare predicts layer 1 with layer 1's router,
    /// the prediction is read at low priority and consumed by layer 1, and the
    /// output stays bit-identical.
    #[test]
    fn lookahead_prefetch_is_consumed_and_exact() {
        let experts = 6;
        let r0 = resident_with_seed(experts, 0);
        let r1 = resident_with_seed(experts, 100);
        let layout = file_layout(&[&r0, &r1], "lookahead");
        let cache = Rc::new(RefCell::new(
            ExpertCache::from_layout(layout, 1 << 30, SideMode::Expert).expect("cache"),
        ));
        // Router of layer 1: [hidden 64, experts 6], bf16, deterministic.
        let router = |seed| {
            MlxArray::from_f32(&[64, experts], &synthetic_values(64 * experts, seed))
                .expect("router")
                .astype(DType::BF16)
                .expect("bf16")
        };
        // SAFETY of the test: env defaults (depth 1, k = top_k + 4 >= 6) mean
        // the whole layer is predicted, so layer 1 must be all prefetch hits.
        cache
            .borrow_mut()
            .set_lookahead(vec![router(5), router(6)], 2);
        assert_eq!(cache.borrow().lookahead().map(|l| l.0), Some(1));
        let c0 = cached_layer(&cache, &r0, 0);
        let c1 = cached_layer(&cache, &r1, 1);
        let (b, s, top_k) = (1usize, 2usize, 2usize);
        let x = input(b, s);
        let policy = super::super::moe::RouterPolicy::parity();
        let idx0 = crate::qwen4::weights::i32_array(&[b, s, top_k], &[0, 1, 2, 3]).expect("idx");
        let idx1 = crate::qwen4::weights::i32_array(&[b, s, top_k], &[4, 5, 0, 4]).expect("idx");
        let (_, _) = c0
            .forward_rows(&x, &idx0, b, s, top_k, &policy)
            .expect("layer 0");
        let (got1, _) = c1
            .forward_rows(&x, &idx1, b, s, top_k, &policy)
            .expect("layer 1");
        let (want1, _) = r1
            .forward_rows(&x, &idx1, b, s, top_k, &policy)
            .expect("resident 1");
        assert_eq!(got1.to_vec_f32().unwrap(), want1.to_vec_f32().unwrap());
        let st = cache.borrow().stats();
        assert_eq!(
            st.prefetch_hits, 3,
            "layer 1's three experts came from the prefetch"
        );
        assert_eq!(st.used_unique, 3);
        assert_eq!(st.predicted_used, 3);
        assert!(
            st.prefetch_wasted > 0,
            "three predicted experts went unused"
        );
    }
}
