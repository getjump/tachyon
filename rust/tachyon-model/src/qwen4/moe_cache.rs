//! Hot-set expert cache for the routed (`switch_mlp`) experts.
//!
//! The 18.12 GB of routed experts is 92% of the Qwen4 checkpoint and cannot be
//! resident under a small budget. This module keeps only an LRU set of expert
//! *records* on the device and reads the rest from the checkpoint on demand.
//! A record is one expert's gate, up and down packed weights (plus, in
//! [`SideMode::Expert`], its scales/biases rows) with the quantized values
//! unchanged, so a gather over the cached records feeds the same
//! `mx.gather_qmm` the resident path uses.
//!
//! The hit path is bit-identical by construction: each routed row is the same
//! quantized matrix-vector product against the same packed expert, so only the
//! *set* of matrices in the gather changes. [`gather_prepared`] runs the exact
//! resident call over the union of experts a step routes to;
//! [`ExpertCache::prepare`] maps the router's expert ids to that union's
//! positions on the device.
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
//! [`QuantLinear`] and only stores `cache: None`. `TACHYON_MOE_CACHE=1` (or a
//! `TACHYON_MEM_BUDGET`, see [`super::budget`]) swaps the switch to a
//! zero-expert placeholder and routes through the cache.
//!
//! [`SwitchGlu`]: super::layers::SwitchGlu
//! [`QuantLinear`]: super::weights::QuantLinear

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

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

/// Bytes one expert cache may hold when `TACHYON_MOE_CACHE_GB` is unset.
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
                    map.get(&format!("{base}.{suffix}")).cloned().ok_or_else(|| {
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
            .map(|p| ReadFile::open(p, mode).map_err(|e| io_error(&format!("open {}", p.display()), e)))
            .collect::<R<Vec<_>>>()?;
        Ok(IoPool::new(files, threads))
    }
}

/// One resident expert: gate/up/down packed matrices. `bytes` counts device
/// bytes the record owns: weights, plus scales/biases in expert side mode.
struct Record {
    projs: Vec<QuantLinear>,
    bytes: usize,
    last_used: u64,
    /// Lookups that found or brought this record, saturating: the
    /// per-layer eviction below keeps experts reused across tokens.
    uses: u32,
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

/// A bounded LRU of expert records. All access is single-threaded; the reader
/// pool's workers only fill host buffers.
pub struct ExpertCache {
    layout: ExpertLayout,
    pool: IoPool,
    side_mode: SideMode,
    layers: usize,
    experts: usize,
    budget: usize,
    used: usize,
    entries: HashMap<(usize, usize), Record>,
    lru: VecDeque<(u64, (usize, usize))>,
    tick: u64,
    /// `[layer]`: size of the layer's last routed union; their sum is one
    /// step's working set (see [`ExpertCache::evict_for`]).
    last_union: Vec<usize>,
    stats: CacheStats,
    stats_io_base: IoStats,
    /// `[layer][proj]`: the layer's full scales/biases ([`SideMode::Layer`]).
    side: Vec<Vec<Option<Side>>>,
    prefetch: Vec<PrefetchBatch>,
    prefetch_cap: usize,
    lookahead: Option<Lookahead>,
    /// `Some(limit)`: fail closed when MLX active + cache exceeds it.
    guard: Option<usize>,
}

impl ExpertCache {
    /// Cache budget in bytes from `TACHYON_MOE_CACHE_GB` (GB = 1e9), or
    /// [`DEFAULT_CACHE_BYTES`].
    pub fn budget_from_env() -> usize {
        std::env::var("TACHYON_MOE_CACHE_GB")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .filter(|g| *g > 0.0)
            .map(|g| (g * 1e9) as usize)
            .unwrap_or(DEFAULT_CACHE_BYTES)
    }

    /// Whether `TACHYON_MOE_CACHE=1` asked for the cached expert path.
    pub fn enabled_from_env() -> bool {
        std::env::var("TACHYON_MOE_CACHE")
            .map(|v| v == "1")
            .unwrap_or(false)
    }

    /// Build the cache over the real checkpoint. Every routed expert tensor is
    /// validated and split into per-expert views; no expert byte is read.
    pub fn from_store(store: &Store, map: &WeightMap, cfg: &Qwen4Config) -> R<Self> {
        Self::from_store_with_budget(store, map, cfg, Self::budget_from_env())
    }

    pub fn from_store_with_budget(
        store: &Store,
        map: &WeightMap,
        cfg: &Qwen4Config,
        budget: usize,
    ) -> R<Self> {
        let layout = ExpertLayout::from_store(store, map, cfg)?;
        Self::from_layout(layout, budget, SideMode::from_env().unwrap_or(SideMode::Layer))
    }

    /// `TACHYON_MOE_READ_THREADS` / `TACHYON_IO_THREADS` readers (default 8),
    /// `TACHYON_IO_DIRECT=0` for buffered reads, `TACHYON_MOE_PREFETCH_MB`
    /// prefetch cap.
    pub fn from_layout(layout: ExpertLayout, budget: usize, side_mode: SideMode) -> R<Self> {
        let threads = std::env::var("TACHYON_MOE_READ_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(IoPool::threads_from_env);
        let pool = layout.open_pool(CacheMode::from_env(), threads)?;
        let prefetch_cap = std::env::var("TACHYON_MOE_PREFETCH_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(DEFAULT_PREFETCH_BYTES, |mb| mb << 20);
        let layers = layout.layers();
        let experts = layout.experts();
        Ok(Self {
            layout,
            pool,
            side_mode,
            layers,
            experts,
            budget,
            used: 0,
            entries: HashMap::new(),
            lru: VecDeque::new(),
            tick: 0,
            last_union: vec![0; layers],
            stats: CacheStats::default(),
            stats_io_base: IoStats::default(),
            side: (0..layers).map(|_| vec![None, None, None]).collect(),
            prefetch: Vec::new(),
            prefetch_cap,
            lookahead: None,
            guard: None,
        })
    }

    pub fn layout(&self) -> &ExpertLayout {
        &self.layout
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    pub fn side_mode(&self) -> SideMode {
        self.side_mode
    }

    pub fn prefetch_cap(&self) -> usize {
        self.prefetch_cap
    }

    pub fn reader_threads(&self) -> usize {
        self.pool.threads()
    }

    /// Change the side mode; drops every record (they are shaped by it).
    pub fn set_side_mode(&mut self, mode: SideMode) {
        if mode != self.side_mode {
            self.clear();
            self.side_mode = mode;
        }
    }

    /// New budget; records are evicted until it holds.
    pub fn set_budget(&mut self, budget: usize) -> R<()> {
        self.budget = budget;
        while self.used > self.budget {
            if self.evict_one().is_err() {
                // Only layer sides remain: drop them too.
                self.drop_sides();
                break;
            }
        }
        if self.used > self.budget {
            return Err(Error::InvalidConfig(format!(
                "expert cache: {} bytes still resident over a {} byte budget",
                self.used, self.budget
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

    /// Drop every resident record and pending prefetch (the budget stays).
    /// Used to measure a cold pass after a warm-up.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.drop_sides();
        self.used = 0;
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
                if let Some(s) = slot.take() {
                    self.used = self.used.saturating_sub(s.bytes);
                }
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
            resident: self.entries.len(),
            used_bytes: self.used,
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

    /// The union of experts `idx` names, as cache positions, plus the device
    /// map from expert id to position, and the stacked matrices. `x` is the
    /// MoE input of this layer; with a lookahead it predicts the experts of
    /// `layer + depth`, read in the background while this layer computes.
    pub fn prepare(&mut self, layer: usize, idx: &MlxArray, x: Option<&MlxArray>) -> R<Prepared> {
        if layer >= self.layers {
            return Err(Error::InvalidConfig(format!(
                "expert cache: layer {layer} of {}",
                self.layers
            )));
        }
        self.check_guard(layer)?;
        let idtype = idx.astype(DType::I32)?;
        let rows: usize = idx.shape().iter().product();
        let predict = self.predict_array(layer, x)?;
        // One host read for this layer's ids and the lookahead's guess.
        let host = match &predict {
            Some((_, pred)) => {
                let a = idtype.reshape(&[rows as i64])?;
                let pn: usize = pred.shape().iter().product();
                let b = pred.astype(DType::I32)?.reshape(&[pn as i64])?;
                tachyon_mlx::concatenate(&[&a, &b], 0)?.to_vec_i32()?
            }
            None => idtype.to_vec_i32()?,
        };
        let (ids, guess) = host.split_at(rows.min(host.len()));
        self.stats.rows += rows as u64;
        let mut union: Vec<usize> = ids
            .iter()
            .map(|&e| e as usize)
            .filter(|&e| e < self.experts)
            .collect();
        union.sort_unstable();
        union.dedup();
        self.score_prediction(layer, &union);
        if let Some((target, _)) = predict {
            let mut guess: Vec<usize> = guess
                .iter()
                .map(|&e| e as usize)
                .filter(|&e| e < self.experts)
                .collect();
            guess.sort_unstable();
            guess.dedup();
            self.hint(target, &guess)?;
        }

        self.ensure_side(layer)?;
        self.load_union(layer, &union)?;

        let mut positions = vec![0i32; self.experts];
        for (pos, &expert) in union.iter().enumerate() {
            positions[expert] = pos as i32;
        }
        let table = MlxArray::from_bytes(&[self.experts], DType::I32, &i32_bytes(&positions))?;
        let remapped = table.take(&idtype, 0)?;

        let mut projs = Vec::with_capacity(3);
        for proj in PROJS {
            projs.push(self.stack(layer, &union, proj)?);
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

    /// A synchronous warm-up (used by the bench to fill a layer).
    pub fn prefetch(&mut self, layer: usize, experts: &[usize]) -> R<()> {
        self.ensure_side(layer)?;
        let mut union = experts.to_vec();
        union.sort_unstable();
        union.dedup();
        self.load_union(layer, &union)
    }

    fn check_guard(&self, layer: usize) -> R<()> {
        if let Some(limit) = self.guard {
            let m = tachyon_mlx::memory();
            let held = m.active + m.cache + self.prefetch_held();
            // On macOS the process footprint holds MLX's buffers too; it is
            // the number the kernel pages against. `TACHYON_MEM_GUARD=mlx`
            // checks MLX bytes only (the footprint still runs 1.5-2.3 GB
            // above them during a cached prefill).
            let footprint_guard = std::env::var("TACHYON_MEM_GUARD").map_or(true, |v| v != "mlx");
            if let Some(footprint) = super::budget::process_footprint()
                .filter(|&f| footprint_guard && f > limit)
            {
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
            if self.entries.contains_key(&(layer, e)) || queued.contains(&e) {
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
        let Some(b) = self
            .prefetch
            .iter_mut()
            .find(|b| b.layer == layer && b.experts.contains(&expert) && !b.taken.contains(&expert))
        else {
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

    /// Count the hits and fill the misses for one layer's union: prefetched
    /// bytes first, the rest as one high-priority batch.
    fn load_union(&mut self, layer: usize, union: &[usize]) -> R<()> {
        self.last_union[layer] = union.len();
        let mut missing = Vec::new();
        for &expert in union {
            if self.touch(layer, expert) {
                self.stats.hits += 1;
            } else {
                missing.push(expert);
            }
        }
        self.stats.misses += missing.len() as u64;
        let t0 = Instant::now();
        let mut sync = Vec::with_capacity(missing.len());
        let mut staged = Vec::new();
        for &expert in &missing {
            match self.take_prefetched(layer, expert)? {
                Some(chunks) => staged.push((expert, chunks)),
                None => sync.push(expert),
            }
        }
        self.stats.stall_ns += t0.elapsed().as_nanos() as u64;
        let record = self.layout.record_bytes(layer, self.side_mode)?;
        self.retire_prefetch(layer);
        for (expert, chunks) in staged {
            self.stats.prefetch_hits += 1;
            self.stats.prefetch_bytes += record as u64;
            let projs = self.record_from_chunks(layer, expert, &chunks)?;
            self.insert_record(layer, expert, projs, union)?;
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
                let projs = self.record_from_chunks(layer, expert, &chunks[i * per..(i + 1) * per])?;
                self.insert_record(layer, expert, projs, union)?;
            }
        }
        Ok(())
    }

    /// Mark an already-resident record as used; `false` on a miss.
    fn touch(&mut self, layer: usize, expert: usize) -> bool {
        let key = (layer, expert);
        if let Some(record) = self.entries.get_mut(&key) {
            self.tick += 1;
            let tick = self.tick;
            record.last_used = tick;
            record.uses = record.uses.saturating_add(1);
            self.lru.push_back((tick, key));
            self.compact_lru();
            true
        } else {
            false
        }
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
        while self.used + bytes > self.budget {
            self.evict_one()?;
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
            self.used += side_bytes;
            self.stats.bytes_read += side_bytes as u64;
            self.side[layer][proj] = Some(Side {
                scales,
                biases,
                bytes: side_bytes,
            });
        }
        Ok(())
    }

    /// Build one resident record from its read chunks.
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
        Ok((row(&side.scales)?, side.biases.as_ref().map(row).transpose()?))
    }

    /// Admit one decoded record under the budget, evicting LRU records first.
    /// Records of `protect` (the union being assembled, sorted) are never
    /// evicted for it.
    fn insert_record(
        &mut self,
        layer: usize,
        expert: usize,
        projs: Vec<QuantLinear>,
        protect: &[usize],
    ) -> R<()> {
        let bytes = self.layout.record_bytes(layer, self.side_mode)?;
        if bytes > self.budget {
            return Err(Error::InvalidConfig(format!(
                "expert cache: one expert record is {bytes} bytes, budget is {}",
                self.budget
            )));
        }
        while self.used + bytes > self.budget {
            self.evict_for(layer, protect, bytes)?;
        }
        self.used += bytes;
        self.stats.bytes_read += bytes as u64;
        self.tick += 1;
        let tick = self.tick;
        let key = (layer, expert);
        self.lru.push_back((tick, key));
        self.entries.insert(
            key,
            Record {
                projs,
                bytes,
                last_used: tick,
                uses: 1,
            },
        );
        Ok(())
    }

    /// Touches append to the LRU queue and leave the older entry stale;
    /// evictions drop stale entries from the front. When nothing is evicted
    /// for long (a warm hot set), rebuild the queue from the live records so
    /// it stays O(records) instead of growing with every routed token.
    fn compact_lru(&mut self) {
        if self.lru.len() <= 4 * self.entries.len() + 4096 {
            return;
        }
        let mut live: Vec<(u64, (usize, usize))> =
            self.entries.iter().map(|(k, r)| (r.last_used, *k)).collect();
        live.sort_unstable();
        self.lru = live.into();
    }

    /// Make room for one record of `layer`. With a budget above about two
    /// steps' working set (every layer's last routed union) this is global
    /// LRU. Below it the layer loop is a cyclic scan and global LRU evicts
    /// exactly the records the next layers need: hit rate 0 at 3 GB (256
    /// records, 320 lookups a token). There records are shared out per
    /// layer instead: a layer at its fair share replaces its own coldest
    /// record outside the current union, otherwise the layer holding the
    /// most records (the most recently stepped on a tie, as it runs again
    /// last) gives one up. Cold = fewest uses (capped); among equals, the
    /// least recent of a layer's own stale records, but the most recent of
    /// another layer's: that layer's records were all just touched and are
    /// next needed together, so recency says nothing and evicting the
    /// newest keeps the scan from always discarding the same expert.
    fn evict_for(&mut self, layer: usize, protect: &[usize], record: usize) -> R<()> {
        let working = self.last_union.iter().sum::<usize>().saturating_mul(record);
        if self.layers < 2 || working.saturating_mul(2) <= self.budget {
            return self.evict_unprotected(layer, protect);
        }
        let fair = (self.budget / record.max(1) / self.layers).max(1);
        let mut held = vec![(0usize, 0u64); self.layers];
        for (&(l, _), r) in &self.entries {
            held[l].0 += 1;
            held[l].1 = held[l].1.max(r.last_used);
        }
        if held[layer].0 >= fair && self.evict_coldest_of(layer, protect, false) {
            return Ok(());
        }
        let fattest = (0..self.layers)
            .filter(|&v| v != layer && held[v].0 > 0)
            .max_by_key(|&v| held[v]);
        match fattest {
            Some(v) if self.evict_coldest_of(v, &[], true) => Ok(()),
            _ => self.evict_unprotected(layer, protect),
        }
    }

    fn evict_coldest_of(&mut self, layer: usize, protect: &[usize], newest: bool) -> bool {
        let victim = self
            .entries
            .iter()
            .filter(|(k, _)| k.0 == layer && protect.binary_search(&k.1).is_err())
            .min_by_key(|(_, r)| {
                let age = if newest { u64::MAX - r.last_used } else { r.last_used };
                (r.uses.min(4), age)
            })
            .map(|(k, _)| *k);
        let Some(record) = victim.and_then(|k| self.entries.remove(&k)) else {
            return false;
        };
        self.used = self.used.saturating_sub(record.bytes);
        self.stats.evictions += 1;
        true
    }

    fn evict_one(&mut self) -> R<()> {
        self.evict_unprotected(usize::MAX, &[])
    }

    fn evict_unprotected(&mut self, layer: usize, protect: &[usize]) -> R<()> {
        let mut skipped = Vec::new();
        let mut result = Err(Error::InvalidConfig(
            "expert cache: budget too small for this layer's routed union; \
             raise the budget or lower TACHYON_PREFILL_CHUNK"
                .into(),
        ));
        while let Some((tick, key)) = self.lru.pop_front() {
            let live = self.entries.get(&key).is_some_and(|r| r.last_used == tick);
            if !live {
                continue;
            }
            if key.0 == layer && protect.binary_search(&key.1).is_ok() {
                skipped.push((tick, key));
                continue;
            }
            if let Some(record) = self.entries.remove(&key) {
                self.used = self.used.saturating_sub(record.bytes);
                self.stats.evictions += 1;
            }
            result = Ok(());
            break;
        }
        for item in skipped.into_iter().rev() {
            self.lru.push_front(item);
        }
        result
    }

    fn stack(&self, layer: usize, union: &[usize], proj: usize) -> R<QuantLinear> {
        if union.is_empty() {
            return Err(Error::InvalidConfig(
                "expert cache: empty routed union".into(),
            ));
        }
        let mut weights: Vec<MlxArray> = Vec::with_capacity(union.len());
        let mut scales: Vec<MlxArray> = Vec::with_capacity(union.len());
        let mut biases: Vec<MlxArray> = Vec::with_capacity(union.len());
        let has_biases = self.layout.meta(layer, proj)?.biases.is_some();
        for &expert in union {
            let record = self
                .entries
                .get(&(layer, expert))
                .ok_or_else(|| Error::InvalidConfig("expert cache: union member missing".into()))?;
            let q = &record.projs[proj];
            weights.push(with_expert_axis(&q.weight)?);
            scales.push(with_expert_axis(&q.scales)?);
            if has_biases {
                let b = q.biases.as_ref().ok_or_else(|| {
                    Error::InvalidConfig("expert cache: mixed biases in one union".into())
                })?;
                biases.push(with_expert_axis(b)?);
            }
        }
        let wrefs: Vec<&MlxArray> = weights.iter().collect();
        let srefs: Vec<&MlxArray> = scales.iter().collect();
        let brefs: Vec<&MlxArray> = biases.iter().collect();
        let meta = self.layout.meta(layer, proj)?;
        Ok(QuantLinear {
            weight: tachyon_mlx::concatenate(&wrefs, 0)?,
            scales: tachyon_mlx::concatenate(&srefs, 0)?,
            biases: if has_biases {
                Some(tachyon_mlx::concatenate(&brefs, 0)?)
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
            let weights: Vec<Segment> =
                lins.iter().map(|l| write(&host_bytes(&l.w.weight))).collect();
            let scales: Vec<Segment> =
                lins.iter().map(|l| write(&host_bytes(&l.w.scales))).collect();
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

    fn cached_layer(cache: &Rc<RefCell<ExpertCache>>, resident: &SwitchGlu, layer: usize) -> SwitchGlu {
        let placeholder = |proj| cache.borrow().placeholder(layer, proj).expect("placeholder");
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
            check_parity_side(experts, (b, s, top_k), pool, fuse_gate_up, sort_rows, side, label);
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
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' { c } else { '_' })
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
            bad, 0,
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
            check_parity(8, (1, 12, 2), &[0, 1, 3, 5, 6], fuse, true, "union tiles, resident does not");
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
        check_parity(6, (1, 32, 2), &[0, 1, 2, 3, 4, 5], p.fuse_gate_up, p.sort_rows, "production");
        let p = cfg.policy(2);
        assert!(p.fuse_gate_up && !p.sort_rows);
        check_parity(6, (1, 1, 2), &[0, 1, 2, 3, 4, 5], p.fuse_gate_up, p.sort_rows, "production decode");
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
            gather_prepared(&act, &p.down, &p.idx)?.astype(DType::F32)?.to_vec_f32()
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
    fn lru_evicts_and_counts() {
        let resident = resident(6);
        let layout = file_layout(&[&resident], "lru-probe");
        let record = layout.record_bytes(0, SideMode::Layer).unwrap();
        let side = layout.layer_side_bytes(0).unwrap();
        let budget = side + 2 * record;
        let cached = cached_glu(&resident, budget, SideMode::Layer, "lru");
        let cache = cached.cache.as_ref().expect("cache").cache.clone();
        let mut c = cache.borrow_mut();
        for e in [0, 1, 0, 2] {
            let idx = crate::qwen4::weights::i32_array(&[1, 1], &[e]).expect("idx");
            c.prepare(0, &idx, None).expect("prepare");
        }
        let stats = c.stats();
        assert_eq!(stats.hits, 1, "a repeated expert is a hit");
        assert_eq!(stats.evictions, 1, "only one record left the cache");
        assert!(stats.used_bytes <= budget, "never exceeds the hard budget");
        c.set_budget(side + record).expect("shrink");
        assert!(c.used_bytes() <= side + record);
    }

    #[test]
    fn the_lru_queue_stays_bounded_on_a_warm_hot_set() {
        let resident = resident(6);
        let cached = cached_glu(&resident, 1 << 30, SideMode::Expert, "lru-bound");
        let mut c = cached.cache.as_ref().expect("cache").cache.borrow_mut();
        let idx = crate::qwen4::weights::i32_array(&[2], &[0, 1]).expect("idx");
        for _ in 0..5000 {
            c.prepare(0, &idx, None).expect("prepare");
        }
        assert!(c.lru.len() <= 4 * c.entries.len() + 4096 + 2, "{}", c.lru.len());
        assert_eq!(c.stats().hits, 2 * 4999);
        // The rebuilt queue still evicts the least recently used record.
        let one = crate::qwen4::weights::i32_array(&[1], &[1]).expect("idx");
        c.prepare(0, &one, None).expect("touch 1");
        let record = c.layout.record_bytes(0, SideMode::Expert).unwrap();
        c.set_budget(record).expect("shrink to one record");
        assert!(c.entries.contains_key(&(0, 1)) && !c.entries.contains_key(&(0, 0)));
    }

    #[test]
    fn a_cyclic_layer_scan_below_one_steps_working_set_still_hits() {
        // 4 layers route 3 experts a token, two of them stable. The budget
        // holds 9 records, less than the 12 of one token, and each layer's
        // records are 9 lookups old when it runs again: global LRU would
        // evict exactly those and never hit.
        let layers: Vec<SwitchGlu> = (0..4).map(|i| resident_with_seed(6, i)).collect();
        let refs: Vec<&SwitchGlu> = layers.iter().collect();
        let layout = file_layout(&refs, "cyclic");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let mut c = ExpertCache::from_layout(layout, 9 * record, SideMode::Expert).expect("cache");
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
    }

    #[test]
    fn a_union_larger_than_the_budget_is_an_error() {
        let resident = resident(6);
        let layout = file_layout(&[&resident], "union-probe");
        let record = layout.record_bytes(0, SideMode::Expert).unwrap();
        let cached = cached_glu(&resident, 2 * record, SideMode::Expert, "union");
        let mut c = cached.cache.as_ref().expect("cache").cache.borrow_mut();
        let idx = crate::qwen4::weights::i32_array(&[3], &[0, 1, 2]).expect("idx");
        assert!(c.prepare(0, &idx, None).is_err());
        let small = cached_glu(&resident, 16, SideMode::Expert, "tiny");
        let mut c = small.cache.as_ref().expect("cache").cache.borrow_mut();
        let idx = crate::qwen4::weights::i32_array(&[1], &[0]).expect("idx");
        assert!(c.prepare(0, &idx, None).is_err());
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
        let (_, _) = c0.forward_rows(&x, &idx0, b, s, top_k, &policy).expect("layer 0");
        let (got1, _) = c1.forward_rows(&x, &idx1, b, s, top_k, &policy).expect("layer 1");
        let (want1, _) = r1.forward_rows(&x, &idx1, b, s, top_k, &policy).expect("resident 1");
        assert_eq!(got1.to_vec_f32().unwrap(), want1.to_vec_f32().unwrap());
        let st = cache.borrow().stats();
        assert_eq!(st.prefetch_hits, 3, "layer 1's three experts came from the prefetch");
        assert_eq!(st.used_unique, 3);
        assert_eq!(st.predicted_used, 3);
        assert!(st.prefetch_wasted > 0, "three predicted experts went unused");
    }
}
