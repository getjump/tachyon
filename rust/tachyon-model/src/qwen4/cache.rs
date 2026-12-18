//! Decode state for the Qwen4 graph, mirroring `mlx_lm.model.make_cache`.
//!
//! The reference allocates one entry per layer: a `CacheList(KVCache, KVCache)`
//! for full attention (the second element is the indexer's KV cache, unused
//! below the key budget) and an `ArraysCache` for the linear-attention layers
//! (conv state + recurrent state), with two more slots on a PLE layer (short
//! conv state + n-gram history).
//!
//! Attention KV lives in fixed-size blocks ([`KV_BLOCK`] positions) in a
//! per-layer [`KvPool`] shared by every cache cloned from it. A sequence holds
//! a block table (logical block -> physical block); blocks are reference
//! counted, so a prefix snapshot or a second sequence that continues the same
//! prefix shares the prefix's blocks. The first write to a shared block copies
//! it into a fresh block (copy-on-write) before the row is written.
//!
//! The indexer's cache ([`IndexerCache`]) rides in [`KvCache`]; while QSA is
//! on (`TACHYON_QSA`, see `super::qsa`) it is updated on every step, below the
//! key budget too, as the reference does.

use std::cell::RefCell;
use std::rc::Rc;

use tachyon_core::config::LayerType;
use tachyon_core::{DType, Error};
use tachyon_mlx::MlxArray;

use super::config::Qwen4Config;
use super::ops::reshape;

mod image;
mod paged;
pub use image::{CacheImage, DATA_ALIGN, pad_to_align};

pub type R<T> = Result<T, Error>;

/// Positions in one KV block. Fixed: a block is the unit of allocation,
/// reference counting and copy-on-write.
pub const KV_BLOCK: usize = 256;

/// `TACHYON_KV_BITS`: 8 for an int8 attention KV cache (per-block scales),
/// 16 (the default) for bf16. Any other value means 16.
pub fn kv_bits_from_env() -> u8 {
    match std::env::var("TACHYON_KV_BITS") {
        Ok(v) if v.trim() == "8" => 8,
        _ => 16,
    }
}

/// Stands in an n-gram history for a token that is still on the device.
pub const LAZY_TOKEN: u32 = u32::MAX;

fn share(a: &Option<MlxArray>) -> R<Option<MlxArray>> {
    a.as_ref().map(MlxArray::try_clone).transpose()
}

/// Positions added to a cache buffer per growth, as `mlx_lm`'s
/// `KVCache.step`.
pub const KV_STEP: usize = 256;

/// Largest slack, in positions, a growth past the reserved capacity adds on
/// top of the new length (`len / 16`, capped here).
pub const KV_GROW_MAX: usize = 4096;

/// Spare rows required before compaction shrinks a slab. It exceeds the
/// largest growth slack (`KV_GROW_MAX / KV_BLOCK` blocks); `truncate`/rollback
/// never compacts because a mark may be followed by an append that regrows
/// the same slack.
const KV_SHRINK_MIN_SPARE_BLOCKS: usize = KV_GROW_MAX / KV_BLOCK + 1;

/// Positions [`Cache::reserve`] callers add to the prompt length for decode.
pub const KV_DECODE_HEADROOM: usize = 2048;

fn dtype_of(a: &MlxArray) -> Option<DType> {
    match a.dtype().as_str() {
        "bfloat16" => Some(DType::BF16),
        "float16" => Some(DType::F16),
        "float32" => Some(DType::F32),
        _ => None,
    }
}

/// One layer's KV blocks: the slab `[cap, B, H, KV_BLOCK, D]` for keys and
/// values plus a handle indirection, reference counts and free lists.
///
/// A cache's block table holds stable handle ids; `phys[handle]` is the row
/// in the slab. Compaction can move live rows to the front and shrink the slab
/// without changing any cache's block table.
const KIND_PLAIN: u8 = 0;
const KIND_I8: u8 = 1;

#[derive(Default)]
struct KvPool {
    b: usize,
    heads: usize,
    dim: usize,
    dtype: Option<DType>,
    /// `TACHYON_KV_BITS=8`: `keys`/`values` hold only the partial bf16 tail
    /// block, and `i8_keys`/`i8_values` with per-block per-head scales hold the
    /// completed 256-token blocks.
    quant: bool,
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    i8_keys: Option<MlxArray>,
    i8_values: Option<MlxArray>,
    k_scales: Option<MlxArray>,
    v_scales: Option<MlxArray>,
    /// Plain slab capacity in blocks (`keys.shape()[0]` when allocated).
    cap: usize,
    /// Int8 slab capacity in blocks (`i8_keys.shape()[0]` when allocated).
    i8_cap: usize,
    /// Handles below this have been handed out at least once.
    allocated: usize,
    /// Reference count per handle; zero means free.
    refs: Vec<u32>,
    /// Handles with `refs == 0`, ready to reuse.
    free: Vec<u32>,
    /// Handle -> physical slab row (in the slab its kind names).
    phys: Vec<u32>,
    /// Per-handle block kind (`KIND_PLAIN` or `KIND_I8`).
    kind: Vec<u8>,
    /// Plain slab rows not in use, ready to reuse.
    phys_free: Vec<u32>,
    /// Int8 slab rows not in use, ready to reuse.
    i8_phys_free: Vec<u32>,
    /// Extra blocks reserved across the caches sharing this pool.
    reserved: usize,
    /// Bumped when compaction moves rows, invalidating cached block tables.
    generation: u64,
}

impl KvPool {
    fn new(b: usize, heads: usize, dim: usize, dtype: DType, quant: bool) -> Self {
        Self {
            b,
            heads,
            dim,
            dtype: Some(dtype),
            quant,
            ..Self::default()
        }
    }

    fn live_blocks(&self) -> usize {
        self.allocated - self.free.len()
    }

    fn plain_live_blocks(&self) -> usize {
        self.cap - self.phys_free.len()
    }

    fn i8_live_blocks(&self) -> usize {
        self.i8_cap - self.i8_phys_free.len()
    }

    /// Bytes of one plain (bf16/f16/f32) key/value block row.
    fn plain_block_bytes(&self) -> usize {
        let item = self.dtype.map_or(2, |d| d.bytes());
        KV_BLOCK * self.b * self.heads * self.dim * item * 2
    }

    /// Bytes of one int8 block row: keys and values plus both f32 scales.
    fn i8_block_bytes(&self) -> usize {
        KV_BLOCK * self.b * self.heads * self.dim * 2 + self.b * self.heads * 4 * 2
    }

    fn refs(&self, id: u32) -> u32 {
        self.refs.get(id as usize).copied().unwrap_or(0)
    }

    fn kind_of(&self, id: u32) -> u8 {
        self.kind.get(id as usize).copied().unwrap_or(KIND_PLAIN)
    }

    fn alloc_slack(&self, need: usize) -> usize {
        if self.reserved > 0 {
            need + self.reserved
        } else {
            let new_len = need * KV_BLOCK;
            let slack = (new_len / 16).min(KV_GROW_MAX);
            need + slack.div_ceil(KV_BLOCK)
        }
    }

    /// Make room for `target` blocks in the plain slab. Copies the live rows once.
    fn grow_plain(&mut self, target: usize) -> R<()> {
        if target <= self.cap {
            return Ok(());
        }
        let dtype = self
            .dtype
            .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
        let old_cap = self.cap;
        let (keys, values) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => {
                let extra = target - old_cap;
                let z = MlxArray::zeros(&[extra, self.b, self.heads, KV_BLOCK, self.dim], dtype)?;
                let keys = tachyon_mlx::concatenate(&[k, &z], 0)?;
                let values = tachyon_mlx::concatenate(&[v, &z], 0)?;
                // Materialize the copy now: later appends update the new slab
                // in place, and an unevaluated chain of grows would keep every
                // older slab alive.
                tachyon_mlx::eval(&[keys.try_clone()?, values.try_clone()?])?;
                (keys, values)
            }
            _ => {
                let shape = [target, self.b, self.heads, KV_BLOCK, self.dim];
                (
                    MlxArray::zeros(&shape, dtype)?,
                    MlxArray::zeros(&shape, dtype)?,
                )
            }
        };
        self.keys = Some(keys);
        self.values = Some(values);
        self.cap = target;
        self.phys_free.extend(old_cap as u32..target as u32);
        Ok(())
    }

    /// Make room for `target` blocks in the int8 slab and scales.
    fn grow_i8(&mut self, target: usize) -> R<()> {
        if target <= self.i8_cap {
            return Ok(());
        }
        let old_cap = self.i8_cap;
        let shape = [target, self.b, self.heads, KV_BLOCK, self.dim];
        let sshape = [target, self.b, self.heads];
        let (keys, values, ks, vs) = match (
            &self.i8_keys,
            &self.i8_values,
            &self.k_scales,
            &self.v_scales,
        ) {
            (Some(k), Some(v), Some(sk), Some(sv)) => {
                let extra = target - old_cap;
                let zk =
                    MlxArray::zeros(&[extra, self.b, self.heads, KV_BLOCK, self.dim], DType::I8)?;
                let zv =
                    MlxArray::zeros(&[extra, self.b, self.heads, KV_BLOCK, self.dim], DType::I8)?;
                let zs = MlxArray::zeros(&[extra, self.b, self.heads], DType::F32)?;
                (
                    tachyon_mlx::concatenate(&[k, &zk], 0)?,
                    tachyon_mlx::concatenate(&[v, &zv], 0)?,
                    tachyon_mlx::concatenate(&[sk, &zs], 0)?,
                    tachyon_mlx::concatenate(&[sv, &zs], 0)?,
                )
            }
            _ => (
                MlxArray::zeros(&shape, DType::I8)?,
                MlxArray::zeros(&shape, DType::I8)?,
                MlxArray::zeros(&sshape, DType::F32)?,
                MlxArray::zeros(&sshape, DType::F32)?,
            ),
        };
        tachyon_mlx::eval(&[
            keys.try_clone()?,
            values.try_clone()?,
            ks.try_clone()?,
            vs.try_clone()?,
        ])?;
        self.i8_keys = Some(keys);
        self.i8_values = Some(values);
        self.k_scales = Some(ks);
        self.v_scales = Some(vs);
        self.i8_cap = target;
        self.i8_phys_free.extend(old_cap as u32..target as u32);
        Ok(())
    }

    fn phys_of(&self, id: u32) -> u32 {
        self.phys[id as usize]
    }

    fn alloc_plain_row(&mut self, _dtype: DType) -> R<u32> {
        if let Some(row) = self.phys_free.pop() {
            return Ok(row);
        }
        let need = self.plain_live_blocks() + 1;
        let target = if self.quant {
            // A quant pool holds at most one partial tail row and one backup
            // row per cache; admission charges two state copies of the tail
            // block, so do not add growth slack here.
            need
        } else {
            self.alloc_slack(need)
        };
        self.grow_plain(target)?;
        self.phys_free
            .pop()
            .ok_or_else(|| Error::InvalidConfig("KV grow left no free row".into()))
    }

    fn alloc_i8_row(&mut self) -> R<u32> {
        if let Some(row) = self.i8_phys_free.pop() {
            return Ok(row);
        }
        let need = self.i8_live_blocks() + 1;
        let target = self.alloc_slack(need);
        self.grow_i8(target)?;
        self.i8_phys_free
            .pop()
            .ok_or_else(|| Error::InvalidConfig("KV grow left no free row".into()))
    }

    fn alloc_block(&mut self, dtype: DType, kind: u8) -> R<u32> {
        match self.dtype {
            None => self.dtype = Some(dtype),
            Some(d) if d == dtype => {}
            Some(d) => {
                return Err(Error::InvalidConfig(format!(
                    "KV pool dtype {d:?} cannot take {dtype:?}"
                )));
            }
        }
        let row = if kind == KIND_I8 {
            self.alloc_i8_row()?
        } else {
            self.alloc_plain_row(dtype)?
        };
        let id = if let Some(id) = self.free.pop() {
            id as usize
        } else {
            let id = self.allocated;
            self.allocated += 1;
            id
        };
        if id >= self.refs.len() {
            self.refs.resize(self.allocated, 0);
            self.phys.resize(self.allocated, 0);
            self.kind.resize(self.allocated, KIND_PLAIN);
        }
        self.phys[id] = row;
        self.kind[id] = kind;
        self.refs[id] = 1;
        Ok(id as u32)
    }

    fn inc_ref(&mut self, id: u32) {
        self.refs[id as usize] += 1;
    }

    fn release_block(&mut self, id: u32) {
        let r = &mut self.refs[id as usize];
        debug_assert!(*r > 0, "release of a free KV block {id}");
        *r -= 1;
        if *r == 0 {
            let kind = self.kind_of(id);
            let row = self.phys[id as usize];
            if kind == KIND_I8 {
                self.i8_phys_free.push(row);
            } else {
                self.phys_free.push(row);
            }
            self.free.push(id);
        }
    }

    /// Copy block `id` into a fresh handle of the same kind, release the old
    /// handle, and return the new one (copy-on-write for a shared block).
    fn cow_block(&mut self, id: u32) -> R<u32> {
        let kind = self.kind_of(id);
        let dtype = self
            .dtype
            .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
        let new_id = self.alloc_block(dtype, kind)?;
        if let Err(e) = self.copy_block(id, new_id) {
            self.release_block(new_id);
            return Err(e);
        }
        self.release_block(id);
        Ok(new_id)
    }

    /// A fresh handle owning an already allocated plain slab row (a saved
    /// backup row handed back to the block table).
    fn adopt_plain_row(&mut self, row: u32) -> u32 {
        let id = if let Some(id) = self.free.pop() {
            id as usize
        } else {
            let id = self.allocated;
            self.allocated += 1;
            id
        };
        if id >= self.refs.len() {
            self.refs.resize(self.allocated, 0);
            self.phys.resize(self.allocated, 0);
            self.kind.resize(self.allocated, KIND_PLAIN);
        }
        self.phys[id] = row;
        self.kind[id] = KIND_PLAIN;
        self.refs[id] = 1;
        id as u32
    }

    /// Copy physical block `from` into the fresh block `to`.
    fn copy_block(&mut self, from: u32, to: u32) -> R<()> {
        let from_row = self.phys_of(from);
        let to_row = self.phys_of(to);
        let kind = self.kind_of(from);
        if kind == KIND_I8 {
            copy_slab_row(
                &mut self.i8_keys,
                from_row,
                to_row,
                self.b,
                self.heads,
                KV_BLOCK,
                self.dim,
            )?;
            copy_slab_row(
                &mut self.i8_values,
                from_row,
                to_row,
                self.b,
                self.heads,
                KV_BLOCK,
                self.dim,
            )?;
            copy_scale_row(&mut self.k_scales, from_row, to_row, self.b, self.heads)?;
            copy_scale_row(&mut self.v_scales, from_row, to_row, self.b, self.heads)?;
            return Ok(());
        }
        copy_slab_row(
            &mut self.keys,
            from_row,
            to_row,
            self.b,
            self.heads,
            KV_BLOCK,
            self.dim,
        )?;
        copy_slab_row(
            &mut self.values,
            from_row,
            to_row,
            self.b,
            self.heads,
            KV_BLOCK,
            self.dim,
        )?;
        Ok(())
    }

    /// Move the live rows to the front and shrink the slab when the pool holds
    /// far more capacity than live blocks plus reservations. Handle ids do not
    /// change; only `phys` moves.
    fn shrink_if_sparse(&mut self) -> R<()> {
        if self.quant {
            self.shrink_plain_tail()?;
            self.shrink_i8()?;
            if self.live_blocks() == 0 && self.cap == 0 && self.i8_cap == 0 {
                self.allocated = 0;
                self.free.clear();
                self.refs.clear();
                self.phys.clear();
                self.kind.clear();
            }
            return Ok(());
        }
        let live = self.live_blocks();
        let desired = live + self.reserved;
        if self.cap <= desired {
            return Ok(());
        }
        if desired == 0 {
            self.keys = None;
            self.values = None;
            self.cap = 0;
            self.phys_free.clear();
            self.allocated = 0;
            self.free.clear();
            self.refs.clear();
            self.phys.clear();
            self.kind.clear();
            self.generation = self.generation.wrapping_add(1);
            return Ok(());
        }
        if self.cap < desired + KV_SHRINK_MIN_SPARE_BLOCKS {
            return Ok(());
        }
        let mut order = Vec::with_capacity(live);
        for id in 0..self.allocated {
            if self.refs[id] > 0 {
                order.push(id);
            }
        }
        debug_assert_eq!(order.len(), live);
        let mut idx_bytes = Vec::with_capacity(live * 4);
        for &id in &order {
            idx_bytes.extend_from_slice(&(self.phys[id] as i32).to_le_bytes());
        }
        let idx = MlxArray::from_bytes(&[live], DType::I32, &idx_bytes)?;
        let (keys, values) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => (k.take(&idx, 0)?, v.take(&idx, 0)?),
            _ => return Err(Error::InvalidConfig("KV pool has no slab".into())),
        };
        let (keys, values) = if desired > live {
            let dtype = self
                .dtype
                .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
            let z = MlxArray::zeros(
                &[desired - live, self.b, self.heads, KV_BLOCK, self.dim],
                dtype,
            )?;
            (
                tachyon_mlx::concatenate(&[&keys, &z], 0)?,
                tachyon_mlx::concatenate(&[&values, &z], 0)?,
            )
        } else {
            (keys, values)
        };
        tachyon_mlx::eval(&[keys.try_clone()?, values.try_clone()?])?;
        for (row, &id) in order.iter().enumerate() {
            self.phys[id] = row as u32;
        }
        self.phys_free = (live..desired).map(|r| r as u32).collect();
        self.keys = Some(keys);
        self.values = Some(values);
        self.cap = desired;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn shrink_plain_tail(&mut self) -> R<()> {
        let live = self.plain_live_blocks();
        if live == 0 {
            if self.cap > 0 {
                self.keys = None;
                self.values = None;
                self.cap = 0;
                self.phys_free.clear();
                self.generation = self.generation.wrapping_add(1);
            }
            return Ok(());
        }
        let mut order = Vec::with_capacity(live);
        for id in 0..self.allocated {
            if self.refs[id] > 0 && self.kind_of(id as u32) == KIND_PLAIN {
                order.push(id);
            }
        }
        if order.len() != live {
            // Backup rows (plain rows with no handle) are live but not tied to
            // a handle, so compaction cannot move them; keep the slab until
            // they are freed.
            return Ok(());
        }
        if self.cap < live + KV_SHRINK_MIN_SPARE_BLOCKS {
            return Ok(());
        }
        let mut idx_bytes = Vec::with_capacity(live * 4);
        for &id in &order {
            idx_bytes.extend_from_slice(&(self.phys[id] as i32).to_le_bytes());
        }
        let idx = MlxArray::from_bytes(&[live], DType::I32, &idx_bytes)?;
        let (keys, values) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => (k.take(&idx, 0)?, v.take(&idx, 0)?),
            _ => return Err(Error::InvalidConfig("KV pool has no slab".into())),
        };
        tachyon_mlx::eval(&[keys.try_clone()?, values.try_clone()?])?;
        for (row, &id) in order.iter().enumerate() {
            self.phys[id] = row as u32;
        }
        self.phys_free.clear();
        self.keys = Some(keys);
        self.values = Some(values);
        self.cap = live;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    fn shrink_i8(&mut self) -> R<()> {
        let live = self.i8_live_blocks();
        let desired = live + self.reserved;
        if self.i8_cap <= desired {
            return Ok(());
        }
        if desired == 0 {
            self.i8_keys = None;
            self.i8_values = None;
            self.k_scales = None;
            self.v_scales = None;
            self.i8_cap = 0;
            self.i8_phys_free.clear();
            self.generation = self.generation.wrapping_add(1);
            return Ok(());
        }
        if self.i8_cap < desired + KV_SHRINK_MIN_SPARE_BLOCKS {
            return Ok(());
        }
        let mut order = Vec::with_capacity(live);
        for id in 0..self.allocated {
            if self.refs[id] > 0 && self.kind_of(id as u32) == KIND_I8 {
                order.push(id);
            }
        }
        debug_assert_eq!(order.len(), live);
        let mut idx_bytes = Vec::with_capacity(live * 4);
        for &id in &order {
            idx_bytes.extend_from_slice(&(self.phys[id] as i32).to_le_bytes());
        }
        let idx = MlxArray::from_bytes(&[live], DType::I32, &idx_bytes)?;
        let (mut keys, mut values, mut ks, mut vs) = match (
            &self.i8_keys,
            &self.i8_values,
            &self.k_scales,
            &self.v_scales,
        ) {
            (Some(k), Some(v), Some(sk), Some(sv)) => (
                k.take(&idx, 0)?,
                v.take(&idx, 0)?,
                sk.take(&idx, 0)?,
                sv.take(&idx, 0)?,
            ),
            _ => return Err(Error::InvalidConfig("KV pool has no int8 slab".into())),
        };
        if desired > live {
            let extra = desired - live;
            let zk = MlxArray::zeros(&[extra, self.b, self.heads, KV_BLOCK, self.dim], DType::I8)?;
            let zv = MlxArray::zeros(&[extra, self.b, self.heads, KV_BLOCK, self.dim], DType::I8)?;
            let zs = MlxArray::zeros(&[extra, self.b, self.heads], DType::F32)?;
            keys = tachyon_mlx::concatenate(&[&keys, &zk], 0)?;
            values = tachyon_mlx::concatenate(&[&values, &zv], 0)?;
            ks = tachyon_mlx::concatenate(&[&ks, &zs], 0)?;
            vs = tachyon_mlx::concatenate(&[&vs, &zs], 0)?;
        }
        tachyon_mlx::eval(&[
            keys.try_clone()?,
            values.try_clone()?,
            ks.try_clone()?,
            vs.try_clone()?,
        ])?;
        for (row, &id) in order.iter().enumerate() {
            self.phys[id] = row as u32;
        }
        self.i8_phys_free = (live..desired).map(|r| r as u32).collect();
        self.i8_keys = Some(keys);
        self.i8_values = Some(values);
        self.k_scales = Some(ks);
        self.v_scales = Some(vs);
        self.i8_cap = desired;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Write `rows` (`[b, H, rows, D]`) at position `pos` of plain block `id`.
    fn write_rows(&mut self, id: u32, pos: usize, keys: &MlxArray, values: &MlxArray) -> R<()> {
        let ks = keys.shape();
        let (b, h, s, d) = (ks[0], ks[1], ks[2], ks[3]);
        let row = self.phys_of(id) as i32;
        let starts = [row, 0, 0, pos as i32, 0];
        let stops = [row + 1, b as i32, h as i32, (pos + s) as i32, d as i32];
        let strides = [1, 1, 1, 1, 1];
        for (slot, x) in [(&mut self.keys, keys), (&mut self.values, values)] {
            let slab = slot
                .take()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no slab".into()))?;
            let update = reshape(x, &[1, b, h, s, d])?;
            match slab.slice_update_region(&update, &starts, &stops, &strides) {
                Ok(next) => *slot = Some(next),
                Err(e) => {
                    *slot = Some(slab);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Write a quantized full block (`[1, b, H, S, D]` int8, scales `[1, b, H]`)
    /// into physical row `row` of the int8 slabs.
    fn write_i8_rows(
        &mut self,
        row: u32,
        keys: &MlxArray,
        values: &MlxArray,
        k_scale: &MlxArray,
        v_scale: &MlxArray,
    ) -> R<()> {
        let ks = keys.shape();
        let (b, h, s, d) = (ks[1], ks[2], ks[3], ks[4]);
        let row = row as i32;
        let starts = [row, 0, 0, 0, 0];
        let stops = [row + 1, b as i32, h as i32, s as i32, d as i32];
        let strides = [1, 1, 1, 1, 1];
        for (slot, x) in [(&mut self.i8_keys, keys), (&mut self.i8_values, values)] {
            let slab = slot
                .take()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no int8 slab".into()))?;
            match slab.slice_update_region(x, &starts, &stops, &strides) {
                Ok(next) => *slot = Some(next),
                Err(e) => {
                    *slot = Some(slab);
                    return Err(e);
                }
            }
        }
        let sstarts = [row, 0, 0];
        let sstops = [row + 1, b as i32, h as i32];
        let sstrides = [1, 1, 1];
        for (slot, x) in [(&mut self.k_scales, k_scale), (&mut self.v_scales, v_scale)] {
            let slab = slot
                .take()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no scales".into()))?;
            match slab.slice_update_region(x, &sstarts, &sstops, &sstrides) {
                Ok(next) => *slot = Some(next),
                Err(e) => {
                    *slot = Some(slab);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    fn kv_bytes(&self) -> usize {
        if self.quant {
            self.i8_cap * self.i8_block_bytes() + self.cap * self.plain_block_bytes()
        } else {
            self.cap * self.plain_block_bytes()
        }
    }
}

fn copy_slab_row(
    slot: &mut Option<MlxArray>,
    from_row: u32,
    to_row: u32,
    b: usize,
    heads: usize,
    block: usize,
    dim: usize,
) -> R<()> {
    let idx = MlxArray::from_bytes(&[1], DType::I32, &(from_row as i32).to_le_bytes())?;
    let slab = slot
        .take()
        .ok_or_else(|| Error::InvalidConfig("KV pool has no slab".into()))?;
    let row = match slab.take(&idx, 0) {
        Ok(r) => r,
        Err(e) => {
            *slot = Some(slab);
            return Err(e);
        }
    };
    row.eval()?;
    let starts = [to_row as i32, 0, 0, 0, 0];
    let stops = [
        to_row as i32 + 1,
        b as i32,
        heads as i32,
        block as i32,
        dim as i32,
    ];
    let strides = [1, 1, 1, 1, 1];
    match slab.slice_update_region(&row, &starts, &stops, &strides) {
        Ok(next) => {
            *slot = Some(next);
            Ok(())
        }
        Err(e) => {
            *slot = Some(slab);
            Err(e)
        }
    }
}

fn copy_scale_row(
    slot: &mut Option<MlxArray>,
    from_row: u32,
    to_row: u32,
    b: usize,
    heads: usize,
) -> R<()> {
    let idx = MlxArray::from_bytes(&[1], DType::I32, &(from_row as i32).to_le_bytes())?;
    let slab = slot
        .take()
        .ok_or_else(|| Error::InvalidConfig("KV pool has no scales".into()))?;
    let row = match slab.take(&idx, 0) {
        Ok(r) => r,
        Err(e) => {
            *slot = Some(slab);
            return Err(e);
        }
    };
    row.eval()?;
    let starts = [to_row as i32, 0, 0];
    let stops = [to_row as i32 + 1, b as i32, heads as i32];
    let strides = [1, 1, 1];
    match slab.slice_update_region(&row, &starts, &stops, &strides) {
        Ok(next) => {
            *slot = Some(next);
            Ok(())
        }
        Err(e) => {
            *slot = Some(slab);
            Err(e)
        }
    }
}

/// Quantize one `[B, H, S, D]` block half to int8 with one f32 scale per
/// `(B, H)` block (max-abs / 127, symmetric).
fn quantize_half(x: &MlxArray) -> R<(MlxArray, MlxArray)> {
    let xs = x.shape();
    let (b, h, s, d) = (xs[0], xs[1], xs[2], xs[3]);
    let xf = x.astype(DType::F32)?;
    let amax = xf.abs()?.max(&[2, 3], true)?;
    let scale = amax.divide_scalar(127.0)?;
    let safe = scale.maximum_scalar(1e-30)?;
    let q = xf
        .divide(&safe)?
        .round()?
        .maximum_scalar(-127.0)?
        .minimum_scalar(127.0)?
        .astype(DType::I8)?;
    Ok((reshape(&q, &[1, b, h, s, d])?, reshape(&scale, &[1, b, h])?))
}

fn quantize_block(k: &MlxArray, v: &MlxArray) -> R<(MlxArray, MlxArray, MlxArray, MlxArray)> {
    let (kq, ks) = quantize_half(k)?;
    let (vq, vs) = quantize_half(v)?;
    Ok((kq, vq, ks, vs))
}

/// Write `[1, b, h, s, d]` plain rows at position `pos` of physical row `row`.
fn write_plain_rows_at(
    pool: &mut KvPool,
    row: u32,
    pos: usize,
    keys: &MlxArray,
    values: &MlxArray,
) -> R<()> {
    let ks = keys.shape();
    let (b, h, s, d) = (ks[1], ks[2], ks[3], ks[4]);
    let row = row as i32;
    let starts = [row, 0, 0, pos as i32, 0];
    let stops = [row + 1, b as i32, h as i32, (pos + s) as i32, d as i32];
    let strides = [1, 1, 1, 1, 1];
    for (slot, x) in [(&mut pool.keys, keys), (&mut pool.values, values)] {
        let slab = slot
            .take()
            .ok_or_else(|| Error::InvalidConfig("KV pool has no slab".into()))?;
        match slab.slice_update_region(x, &starts, &stops, &strides) {
            Ok(next) => *slot = Some(next),
            Err(e) => {
                *slot = Some(slab);
                return Err(e);
            }
        }
    }
    Ok(())
}

/// Convert a plain tail block to int8 once it holds all `KV_BLOCK` rows.
/// With `keep_plain`, the old bf16 row is returned instead of freed so a
/// partial rollback into the block can restore the exact rows.
fn convert_plain_to_i8_opt(pool: &mut KvPool, id: u32, keep_plain: bool) -> R<Option<u32>> {
    let old_row = pool.phys_of(id);
    let (b, h, d) = (pool.b, pool.heads, pool.dim);
    let (k, v) = match (&pool.keys, &pool.values) {
        (Some(k), Some(v)) => {
            let starts = [old_row as i32, 0, 0, 0, 0];
            let stops = [
                old_row as i32 + 1,
                b as i32,
                h as i32,
                KV_BLOCK as i32,
                d as i32,
            ];
            let strides = [1, 1, 1, 1, 1];
            let kpart = k.slice(&starts, &stops, &strides)?;
            let vpart = v.slice(&starts, &stops, &strides)?;
            (
                reshape(&kpart, &[b, h, KV_BLOCK, d])?,
                reshape(&vpart, &[b, h, KV_BLOCK, d])?,
            )
        }
        _ => return Err(Error::InvalidConfig("KV pool has no slab".into())),
    };
    let (kq, vq, ks, vs) = quantize_block(&k, &v)?;
    let new_row = pool.alloc_i8_row()?;
    if let Err(e) = pool.write_i8_rows(new_row, &kq, &vq, &ks, &vs) {
        pool.i8_phys_free.push(new_row);
        return Err(e);
    }
    if !keep_plain {
        pool.phys_free.push(old_row);
    }
    pool.phys[id as usize] = new_row;
    pool.kind[id as usize] = KIND_I8;
    pool.generation = pool.generation.wrapping_add(1);
    Ok(keep_plain.then_some(old_row))
}

/// Convert a partially used int8 block back to a plain tail block, keeping its
/// first `used` rows (dequantized).
fn convert_i8_to_plain(pool: &mut KvPool, id: u32, used: usize) -> R<()> {
    let old_row = pool.phys_of(id);
    let (b, h, d) = (pool.b, pool.heads, pool.dim);
    let dtype = pool
        .dtype
        .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
    let new_row = pool.alloc_plain_row(dtype)?;
    if used > 0 {
        let dequant = |slab: &Option<MlxArray>, scales: &Option<MlxArray>| -> R<MlxArray> {
            let slab = slab
                .as_ref()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no int8 slab".into()))?;
            let scales = scales
                .as_ref()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no scales".into()))?;
            let part = slab.slice(
                &[old_row as i32, 0, 0, 0, 0],
                &[
                    old_row as i32 + 1,
                    b as i32,
                    h as i32,
                    used as i32,
                    d as i32,
                ],
                &[1, 1, 1, 1, 1],
            )?;
            let s = scales.slice(
                &[old_row as i32, 0, 0],
                &[old_row as i32 + 1, b as i32, h as i32],
                &[1, 1, 1],
            )?;
            let s = reshape(&s, &[1, b, h, 1, 1])?;
            part.astype(DType::F32)?.multiply(&s)?.astype(dtype)
        };
        let k = dequant(&pool.i8_keys, &pool.k_scales)?;
        let v = dequant(&pool.i8_values, &pool.v_scales)?;
        if let Err(e) = write_plain_rows_at(pool, new_row, 0, &k, &v) {
            pool.phys_free.push(new_row);
            return Err(e);
        }
    }
    pool.i8_phys_free.push(old_row);
    pool.phys[id as usize] = new_row;
    pool.kind[id as usize] = KIND_PLAIN;
    pool.generation = pool.generation.wrapping_add(1);
    Ok(())
}

/// Write one chunk into a quantized cache's block `id`: plain tail writes stay
/// bf16 until the block fills, then become int8; a partial int8 block (after a
/// rollback) becomes a plain tail first.
fn write_quant_chunk(
    pool: &mut KvPool,
    id: u32,
    pos: usize,
    kpart: &MlxArray,
    vpart: &MlxArray,
    _dtype: DType,
    protect: bool,
) -> R<(bool, Option<u32>)> {
    let mut changed = false;
    if pool.kind_of(id) == KIND_I8 {
        convert_i8_to_plain(pool, id, pos)?;
        changed = true;
    }
    let s = kpart.shape()[2];
    let ks = reshape(kpart, &[1, pool.b, pool.heads, s, pool.dim])?;
    let vs = reshape(vpart, &[1, pool.b, pool.heads, s, pool.dim])?;
    let row = pool.phys_of(id);
    write_plain_rows_at(pool, row, pos, &ks, &vs)?;
    let mut backup = None;
    if pos + s == KV_BLOCK {
        backup = convert_plain_to_i8_opt(pool, id, protect)?;
        changed = true;
    }
    Ok((changed, backup))
}

fn adjust_reservation(pool: &mut KvPool, slot: &mut usize, new_extra: usize) {
    let old = *slot;
    if new_extra >= old {
        pool.reserved += new_extra - old;
    } else {
        pool.reserved -= old - new_extra;
    }
    *slot = new_extra;
}

fn alloc_reserved(
    pool: &mut KvPool,
    reserved_extra: &mut usize,
    dtype: DType,
    kind: u8,
) -> R<(u32, bool)> {
    let consumed = *reserved_extra > 0;
    if consumed {
        *reserved_extra -= 1;
        pool.reserved -= 1;
    }
    match pool.alloc_block(dtype, kind) {
        Ok(id) => Ok((id, consumed)),
        Err(e) => {
            if consumed {
                *reserved_extra += 1;
                pool.reserved += 1;
            }
            Err(e)
        }
    }
}

fn restore_reservation(pool: &mut KvPool, reserved_extra: &mut usize, consumed: bool) {
    if consumed {
        *reserved_extra += 1;
        pool.reserved += 1;
    }
}

/// `KVCache`: the appended keys/values, `[B, n_kv_heads, len, head_dim]`,
/// held in fixed-size blocks of a shared [`KvPool`], plus the indexer's cache
/// of the same layer (`CacheList` slot 1).
pub struct KvCache {
    pool: Rc<RefCell<KvPool>>,
    /// Logical block index -> pool block handle.
    blocks: Vec<u32>,
    offset: usize,
    pub indexer: IndexerCache,
    /// Whether this cache stores completed blocks as int8 (per-block scales).
    quant: bool,
    /// Cached int32 block table for the paged kernel.
    table_arr: Option<MlxArray>,
    /// Pool generation the cached table was built for.
    table_gen: u64,
    /// Logical blocks this cache has reserved room for (`reserve`).
    reserve_target: usize,
    /// Extra blocks this cache may still allocate under its reservation.
    reserved_extra: usize,
    /// Live partial rollback marks (offsets inside a block) taken from this
    /// cache; an int8 conversion keeps the plain bf16 row while one can return
    /// into its block.
    marks: Rc<RefCell<Vec<usize>>>,
    /// For a mark object: the owner's mark list and the offset to remove when
    /// the mark is dropped or consumed.
    mark_owner: Option<(Rc<RefCell<Vec<usize>>>, usize)>,
    /// Logical block index -> plain slab row saved before that block became
    /// int8 while a live partial mark could roll back into it.
    backups: std::collections::HashMap<usize, u32>,
}

impl Default for KvCache {
    fn default() -> Self {
        Self {
            pool: Rc::new(RefCell::new(KvPool::default())),
            blocks: Vec::new(),
            offset: 0,
            indexer: IndexerCache::default(),
            quant: false,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        }
    }
}

impl KvCache {
    /// An empty cache in bf16 (`quant = false`) or int8 (`quant = true`) mode.
    pub fn new(quant: bool) -> Self {
        Self {
            pool: Rc::new(RefCell::new(KvPool {
                quant,
                ..KvPool::default()
            })),
            blocks: Vec::new(),
            offset: 0,
            indexer: IndexerCache::default(),
            quant,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        }
    }

    /// Whether this cache stores completed blocks as int8.
    pub fn is_quantized(&self) -> bool {
        self.quant
    }
}

impl Drop for KvCache {
    fn drop(&mut self) {
        let mark = self.is_mark() || self.mark_owner.is_some();
        if let Some((owner, offset)) = self.mark_owner.take() {
            let mut list = owner.borrow_mut();
            if let Some(pos) = list.iter().position(|&o| o == offset) {
                list.remove(pos);
            }
        }
        let mut pool = self.pool.borrow_mut();
        if self.reserved_extra > 0 {
            pool.reserved -= self.reserved_extra;
            self.reserved_extra = 0;
        }
        for (_, row) in self.backups.drain() {
            pool.phys_free.push(row);
        }
        for id in self.blocks.drain(..) {
            pool.release_block(id);
        }
        if !mark {
            let _ = pool.shrink_if_sparse();
        }
    }
}

impl KvCache {
    /// A cache that already holds `keys`/`values` (`[B, H, len, D]`).
    pub fn from_arrays(keys: MlxArray, values: MlxArray) -> Self {
        Self::from_arrays_with(keys, values).expect("KvCache::from_arrays")
    }

    /// Build a block cache from `keys`/`values` (`[B, H, len, D]`). The copy
    /// into the slabs is evaluated before returning, so the source arrays can
    /// be dropped (a mapped disk restore does not pin its mapping here).
    pub(crate) fn from_arrays_with(keys: MlxArray, values: MlxArray) -> R<Self> {
        let ks = keys.shape();
        let vs = values.shape();
        if ks.len() != 4 || ks != vs {
            return Err(Error::InvalidConfig(format!(
                "KV arrays must both be [B, H, len, D], got {ks:?} and {vs:?}"
            )));
        }
        let (b, h, len, d) = (ks[0], ks[1], ks[2], ks[3]);
        let dtype = dtype_of(&keys).ok_or_else(|| {
            Error::InvalidConfig(format!("unsupported KV dtype {}", keys.dtype()))
        })?;
        if dtype_of(&values) != Some(dtype) {
            return Err(Error::InvalidConfig(format!(
                "KV keys and values dtypes differ: {} vs {}",
                keys.dtype(),
                values.dtype()
            )));
        }
        let mut pool = KvPool::new(b, h, d, dtype, false);
        if len == 0 {
            return Ok(Self {
                pool: Rc::new(RefCell::new(pool)),
                blocks: Vec::new(),
                offset: 0,
                indexer: IndexerCache::default(),
                quant: false,
                table_arr: None,
                table_gen: 0,
                reserve_target: 0,
                reserved_extra: 0,
                marks: Rc::new(RefCell::new(Vec::new())),
                mark_owner: None,
                backups: std::collections::HashMap::new(),
            });
        }
        let nblocks = len.div_ceil(KV_BLOCK);
        pool.grow_plain(nblocks)?;
        let mut blocks = Vec::with_capacity(nblocks);
        for i in 0..nblocks {
            let id = pool.alloc_block(dtype, KIND_PLAIN)?;
            let start = i * KV_BLOCK;
            let rows = KV_BLOCK.min(len - start);
            let kpart = keys.slice(
                &[0, 0, start as i32, 0],
                &[b as i32, h as i32, (start + rows) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            let vpart = values.slice(
                &[0, 0, start as i32, 0],
                &[b as i32, h as i32, (start + rows) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            pool.write_rows(id, 0, &kpart, &vpart)?;
            blocks.push(id);
        }
        let mut arrays = Vec::with_capacity(2);
        if let Some(k) = &pool.keys {
            arrays.push(k.try_clone()?);
        }
        if let Some(v) = &pool.values {
            arrays.push(v.try_clone()?);
        }
        tachyon_mlx::eval(&arrays)?;
        Ok(Self {
            pool: Rc::new(RefCell::new(pool)),
            blocks,
            offset: len,
            indexer: IndexerCache::default(),
            quant: false,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        })
    }

    /// Build an int8-mode cache from a quantized image: `keys`/`values` hold
    /// the raw int8 rows of the full blocks (`[B, H, n_i8 * KV_BLOCK, D]`),
    /// `k_scales`/`v_scales` their `[n_i8, B, H]` f32 scales, and the optional
    /// tail arrays the plain `[B, H, tail_rows, D]` rows of the partial block.
    pub(crate) fn from_quant_image(
        keys: MlxArray,
        values: MlxArray,
        k_scales: MlxArray,
        v_scales: MlxArray,
        tail_keys: Option<MlxArray>,
        tail_values: Option<MlxArray>,
        offset: usize,
    ) -> R<Self> {
        let ks = keys.shape();
        if ks.len() != 4 || ks != values.shape() {
            return Err(Error::InvalidConfig(format!(
                "int8 KV arrays must both be [B, H, len, D], got {ks:?} and {:?}",
                values.shape()
            )));
        }
        let (b, h, len, d) = (ks[0], ks[1], ks[2], ks[3]);
        let n_i8 = offset / KV_BLOCK;
        let tail_rows = offset % KV_BLOCK;
        if len != n_i8 * KV_BLOCK {
            return Err(Error::InvalidConfig(format!(
                "int8 KV image has {len} rows, expected {n_i8} x {KV_BLOCK}"
            )));
        }
        if keys.dtype() != "int8" || values.dtype() != "int8" {
            return Err(Error::InvalidConfig(format!(
                "int8 KV image has dtypes {} / {}",
                keys.dtype(),
                values.dtype()
            )));
        }
        if k_scales.shape() != [n_i8, b, h] || v_scales.shape() != [n_i8, b, h] {
            return Err(Error::InvalidConfig(format!(
                "int8 KV scales {:?} / {:?} do not match [{n_i8}, {b}, {h}]",
                k_scales.shape(),
                v_scales.shape()
            )));
        }
        let dtype = match (&tail_keys, &tail_values) {
            (Some(k), Some(v)) => {
                if k.shape() != [b, h, tail_rows, d] || v.shape() != [b, h, tail_rows, d] {
                    return Err(Error::InvalidConfig(format!(
                        "int8 KV tail {:?} / {:?} do not match [{b}, {h}, {tail_rows}, {d}]",
                        k.shape(),
                        v.shape()
                    )));
                }
                dtype_of(k).ok_or_else(|| {
                    Error::InvalidConfig(format!("unsupported KV tail dtype {}", k.dtype()))
                })?
            }
            (None, None) if tail_rows == 0 => DType::BF16,
            _ => {
                return Err(Error::InvalidConfig(
                    "int8 KV image tail rows do not match its offset".into(),
                ));
            }
        };
        let mut pool = KvPool::new(b, h, d, dtype, true);
        if tail_rows > 0 {
            pool.grow_plain(1)?;
        }
        if n_i8 > 0 {
            pool.grow_i8(n_i8)?;
        }
        let mut blocks = Vec::with_capacity(n_i8 + usize::from(tail_rows > 0));
        for i in 0..n_i8 {
            let id = pool.alloc_block(dtype, KIND_I8)?;
            let row = pool.phys_of(id);
            let kpart = keys.slice(
                &[0, 0, (i * KV_BLOCK) as i32, 0],
                &[b as i32, h as i32, ((i + 1) * KV_BLOCK) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            let vpart = values.slice(
                &[0, 0, (i * KV_BLOCK) as i32, 0],
                &[b as i32, h as i32, ((i + 1) * KV_BLOCK) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            let sk = k_scales.slice(
                &[i as i32, 0, 0],
                &[i as i32 + 1, b as i32, h as i32],
                &[1, 1, 1],
            )?;
            let sv = v_scales.slice(
                &[i as i32, 0, 0],
                &[i as i32 + 1, b as i32, h as i32],
                &[1, 1, 1],
            )?;
            pool.write_i8_rows(
                row,
                &reshape(&kpart, &[1, b, h, KV_BLOCK, d])?,
                &reshape(&vpart, &[1, b, h, KV_BLOCK, d])?,
                &sk,
                &sv,
            )?;
            blocks.push(id);
        }
        if tail_rows > 0 {
            let k = tail_keys.as_ref().expect("checked");
            let v = tail_values.as_ref().expect("checked");
            let id = pool.alloc_block(dtype, KIND_PLAIN)?;
            pool.write_rows(id, 0, k, v)?;
            blocks.push(id);
        }
        let mut arrays = Vec::new();
        for a in [
            &pool.keys,
            &pool.values,
            &pool.i8_keys,
            &pool.i8_values,
            &pool.k_scales,
            &pool.v_scales,
        ]
        .into_iter()
        .flatten()
        {
            arrays.push(a.try_clone()?);
        }
        tachyon_mlx::eval(&arrays)?;
        Ok(Self {
            pool: Rc::new(RefCell::new(pool)),
            blocks,
            offset,
            indexer: IndexerCache::default(),
            quant: true,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        })
    }

    /// Build an int8-mode cache from a tail-only image (fewer than
    /// [`KV_BLOCK`] positions, no completed int8 block yet).
    pub(crate) fn from_quant_tail(
        tail_keys: MlxArray,
        tail_values: MlxArray,
        offset: usize,
    ) -> R<Self> {
        let ks = tail_keys.shape();
        if ks.len() != 4 || ks != tail_values.shape() {
            return Err(Error::InvalidConfig(format!(
                "int8 KV tail arrays must both be [B, H, len, D], got {ks:?} and {:?}",
                tail_values.shape()
            )));
        }
        if offset == 0 || offset >= KV_BLOCK || ks[2] != offset {
            return Err(Error::InvalidConfig(format!(
                "int8 KV tail length {} does not match offset {offset}",
                ks[2]
            )));
        }
        let (b, h, _, d) = (ks[0], ks[1], ks[2], ks[3]);
        let dtype = dtype_of(&tail_keys).ok_or_else(|| {
            Error::InvalidConfig(format!("unsupported KV tail dtype {}", tail_keys.dtype()))
        })?;
        if dtype_of(&tail_values) != Some(dtype) {
            return Err(Error::InvalidConfig(format!(
                "int8 KV tail dtypes differ: {} vs {}",
                tail_keys.dtype(),
                tail_values.dtype()
            )));
        }
        let mut pool = KvPool::new(b, h, d, dtype, true);
        pool.grow_plain(1)?;
        let id = pool.alloc_block(dtype, KIND_PLAIN)?;
        pool.write_rows(id, 0, &tail_keys, &tail_values)?;
        let mut arrays = Vec::new();
        for a in [&pool.keys, &pool.values].into_iter().flatten() {
            arrays.push(a.try_clone()?);
        }
        tachyon_mlx::eval(&arrays)?;
        Ok(Self {
            pool: Rc::new(RefCell::new(pool)),
            blocks: vec![id],
            offset,
            indexer: IndexerCache::default(),
            quant: true,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        })
    }

    /// `self` with `indexer` as its indexer cache.
    pub fn with_indexer(mut self, indexer: IndexerCache) -> Self {
        self.indexer = indexer;
        self
    }

    /// Cached positions.
    pub fn len(&self) -> usize {
        self.offset
    }

    pub fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Allocated positions per tensor (`>= len`, a multiple of [`KV_BLOCK`]).
    pub fn capacity(&self) -> usize {
        if self.is_mark() {
            0
        } else {
            self.blocks.len() * KV_BLOCK
        }
    }

    /// The logical block table: physical block id per [`KV_BLOCK`] positions.
    pub fn block_table(&self) -> &[u32] {
        &self.blocks
    }

    /// Reference count of each logical block in this cache.
    pub fn block_refcounts(&self) -> Vec<u32> {
        let pool = self.pool.borrow();
        self.blocks.iter().map(|&id| pool.refs(id)).collect()
    }

    /// Reserve room for `total` positions: the pool grows its slab once
    /// instead of copying it on every block the sequence adds. Reservations
    /// are summed across the caches sharing the pool; this allocates no blocks
    /// here.
    pub fn reserve(&mut self, total: usize) {
        if self.is_mark() {
            return;
        }
        let target = total.div_ceil(KV_BLOCK);
        self.reserve_target = self.reserve_target.max(target);
        let new_extra = self.reserve_target.saturating_sub(self.blocks.len());
        let mut pool = self.pool.borrow_mut();
        adjust_reservation(&mut pool, &mut self.reserved_extra, new_extra);
        let _ = pool.shrink_if_sparse();
    }

    fn invalidate_table(&mut self) {
        self.table_arr = None;
    }

    fn table_array(&mut self) -> R<MlxArray> {
        let pool = self.pool.borrow();
        if let Some(t) = &self.table_arr
            && self.table_gen == pool.generation
        {
            return t.try_clone();
        }
        let generation = pool.generation;
        let mut bytes = Vec::with_capacity(self.blocks.len() * 4);
        for &id in &self.blocks {
            let row = pool.phys_of(id);
            bytes.extend_from_slice(&(row as i32).to_le_bytes());
        }
        drop(pool);
        let t = MlxArray::from_bytes(&[self.blocks.len()], DType::I32, &bytes)?;
        self.table_arr = Some(t.try_clone()?);
        self.table_gen = generation;
        Ok(t)
    }

    fn check_shape(&self, k: &MlxArray, v: &MlxArray) -> R<(usize, usize, usize, usize)> {
        let ks = k.shape();
        if ks.len() != 4 || ks != v.shape() {
            return Err(Error::InvalidConfig(format!(
                "KV append needs matching [B, H, S, D] arrays, got {ks:?} and {:?}",
                v.shape()
            )));
        }
        let dtype = dtype_of(k)
            .ok_or_else(|| Error::InvalidConfig(format!("unsupported KV dtype {}", k.dtype())))?;
        if dtype_of(v) != Some(dtype) {
            return Err(Error::InvalidConfig(format!(
                "KV keys and values dtypes differ: {} vs {}",
                k.dtype(),
                v.dtype()
            )));
        }
        Ok((ks[0], ks[1], ks[2], ks[3]))
    }

    /// Store `k`/`v` after the cached positions without returning views.
    /// A shared block touched by the append is copied first (copy-on-write).
    pub fn append_paged(&mut self, k: &MlxArray, v: &MlxArray) -> R<()> {
        if self.is_mark() {
            return Err(Error::InvalidConfig(
                "KV append to a rollback mark: roll a live cache back to it instead".into(),
            ));
        }
        let (b, h, s, d) = self.check_shape(k, v)?;
        if s == 0 {
            return Ok(());
        }
        if self.quant {
            return self.append_paged_quant(k, v, b, h, s, d);
        }
        let dtype = dtype_of(k).expect("checked");
        let mut pool = self.pool.borrow_mut();
        if pool.b == 0 {
            pool.b = b;
            pool.heads = h;
            pool.dim = d;
        } else if (pool.b, pool.heads, pool.dim) != (b, h, d) {
            return Err(Error::InvalidConfig(format!(
                "KV append shape [{b}, {h}, S, {d}] does not match the pool [{}, {}, S, {}]",
                pool.b, pool.heads, pool.dim
            )));
        }
        let mut changed = false;
        let mut written = 0usize;
        while written < s {
            let at = self.offset + written;
            let lb = at / KV_BLOCK;
            let pos = at % KV_BLOCK;
            let chunk = (s - written).min(KV_BLOCK - pos);
            let kpart = k.slice(
                &[0, 0, written as i32, 0],
                &[b as i32, h as i32, (written + chunk) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            let vpart = v.slice(
                &[0, 0, written as i32, 0],
                &[b as i32, h as i32, (written + chunk) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            if lb >= self.blocks.len() {
                let (id, consumed) =
                    alloc_reserved(&mut pool, &mut self.reserved_extra, dtype, KIND_PLAIN)?;
                if let Err(e) = pool.write_rows(id, pos, &kpart, &vpart) {
                    pool.release_block(id);
                    restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                    return Err(e);
                }
                self.blocks.push(id);
                changed = true;
            } else {
                let cur = self.blocks[lb];
                if pool.refs(cur) > 1 {
                    let (new_id, consumed) =
                        alloc_reserved(&mut pool, &mut self.reserved_extra, dtype, KIND_PLAIN)?;
                    if let Err(e) = pool.copy_block(cur, new_id) {
                        pool.release_block(new_id);
                        restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                        return Err(e);
                    }
                    if let Err(e) = pool.write_rows(new_id, pos, &kpart, &vpart) {
                        pool.release_block(new_id);
                        restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                        return Err(e);
                    }
                    pool.release_block(cur);
                    self.blocks[lb] = new_id;
                    changed = true;
                } else {
                    pool.write_rows(cur, pos, &kpart, &vpart)?;
                }
            }
            written += chunk;
        }
        self.offset += s;
        drop(pool);
        if changed {
            self.invalidate_table();
        }
        Ok(())
    }

    fn append_paged_quant(
        &mut self,
        k: &MlxArray,
        v: &MlxArray,
        b: usize,
        h: usize,
        s: usize,
        d: usize,
    ) -> R<()> {
        let dtype = dtype_of(k).expect("checked");
        let stale = self.take_stale_backups();
        let mut pool = self.pool.borrow_mut();
        for row in stale {
            pool.phys_free.push(row);
        }
        pool.quant = true;
        if pool.b == 0 {
            pool.b = b;
            pool.heads = h;
            pool.dim = d;
            pool.dtype = Some(dtype);
        } else if (pool.b, pool.heads, pool.dim) != (b, h, d) {
            return Err(Error::InvalidConfig(format!(
                "KV append shape [{b}, {h}, S, {d}] does not match the pool [{}, {}, S, {}]",
                pool.b, pool.heads, pool.dim
            )));
        } else if pool.dtype != Some(dtype) {
            return Err(Error::InvalidConfig(format!(
                "KV pool dtype {:?} cannot take {dtype:?}",
                pool.dtype
            )));
        }
        if pool.cap == 0 {
            pool.grow_plain(1)?;
        }
        let mut changed = false;
        let mut written = 0usize;
        while written < s {
            let at = self.offset + written;
            let lb = at / KV_BLOCK;
            let pos = at % KV_BLOCK;
            let chunk = (s - written).min(KV_BLOCK - pos);
            let protect = self.protected_block(lb);
            let kpart = k.slice(
                &[0, 0, written as i32, 0],
                &[b as i32, h as i32, (written + chunk) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            let vpart = v.slice(
                &[0, 0, written as i32, 0],
                &[b as i32, h as i32, (written + chunk) as i32, d as i32],
                &[1, 1, 1, 1],
            )?;
            if lb >= self.blocks.len() {
                if pos == 0 && chunk == KV_BLOCK && !protect {
                    let (kq, vq, ks, vs) = quantize_block(&kpart, &vpart)?;
                    let (id, consumed) =
                        alloc_reserved(&mut pool, &mut self.reserved_extra, dtype, KIND_I8)?;
                    let row = pool.phys_of(id);
                    if let Err(e) = pool.write_i8_rows(row, &kq, &vq, &ks, &vs) {
                        pool.release_block(id);
                        restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                        return Err(e);
                    }
                    self.blocks.push(id);
                } else {
                    let (id, consumed) =
                        alloc_reserved(&mut pool, &mut self.reserved_extra, dtype, KIND_PLAIN)?;
                    if let Err(e) = pool.write_rows(id, pos, &kpart, &vpart) {
                        pool.release_block(id);
                        restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                        return Err(e);
                    }
                    if pos + chunk == KV_BLOCK {
                        match convert_plain_to_i8_opt(&mut pool, id, protect) {
                            Ok(Some(row)) => {
                                self.backups.insert(lb, row);
                            }
                            Ok(None) => {}
                            Err(e) => {
                                pool.release_block(id);
                                restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                                return Err(e);
                            }
                        }
                    }
                    self.blocks.push(id);
                }
                changed = true;
            } else {
                let cur = self.blocks[lb];
                let id = if pool.refs(cur) > 1 {
                    let kind = pool.kind_of(cur);
                    let (new_id, consumed) =
                        alloc_reserved(&mut pool, &mut self.reserved_extra, dtype, kind)?;
                    if let Err(e) = pool.copy_block(cur, new_id) {
                        pool.release_block(new_id);
                        restore_reservation(&mut pool, &mut self.reserved_extra, consumed);
                        return Err(e);
                    }
                    pool.release_block(cur);
                    self.blocks[lb] = new_id;
                    changed = true;
                    new_id
                } else {
                    cur
                };
                let (converted, backup) =
                    write_quant_chunk(&mut pool, id, pos, &kpart, &vpart, dtype, protect)?;
                if let Some(row) = backup
                    && let Some(old) = self.backups.insert(lb, row)
                {
                    pool.phys_free.push(old);
                }
                if converted {
                    changed = true;
                }
            }
            written += chunk;
        }
        self.offset += s;
        drop(pool);
        if changed {
            self.invalidate_table();
        }
        Ok(())
    }

    /// `update_and_fetch`: store `k`/`v` after the cached positions and return
    /// contiguous views over all of them. The gather is for prefill and the
    /// opt-in `TACHYON_VERIFY_EXACT=0` batched verification path; decode,
    /// exact verification rows and batched decode read the block table through
    /// [`Self::dense_decode_attention`] or [`Self::sparse_decode_attention`].
    pub fn append(&mut self, k: &MlxArray, v: &MlxArray) -> R<(MlxArray, MlxArray)> {
        self.append_paged(k, v)?;
        self.views()?
            .ok_or_else(|| Error::InvalidConfig("KV append left no rows to view".into()))
    }

    /// Contiguous views over the cached keys and values, `[B, H, len, D]`.
    pub fn views(&self) -> R<Option<(MlxArray, MlxArray)>> {
        if self.offset == 0 || self.blocks.is_empty() {
            return Ok(None);
        }
        if self.quant {
            return self.quant_views().map(Some);
        }
        let pool = self.pool.borrow();
        let (keys, values) = match (&pool.keys, &pool.values) {
            (Some(k), Some(v)) => (k, v),
            _ => return Ok(None),
        };
        let (b, h, d) = (pool.b, pool.heads, pool.dim);
        let gather = |slab: &MlxArray| -> R<MlxArray> {
            let mut parts = Vec::with_capacity(self.blocks.len());
            for (i, &id) in self.blocks.iter().enumerate() {
                let start = i * KV_BLOCK;
                let used = KV_BLOCK.min(self.offset - start);
                let row = pool.phys_of(id) as i32;
                parts.push(slab.slice(
                    &[row, 0, 0, 0, 0],
                    &[row + 1, b as i32, h as i32, used as i32, d as i32],
                    &[1, 1, 1, 1, 1],
                )?);
            }
            let refs: Vec<&MlxArray> = parts.iter().collect();
            let all = if refs.len() == 1 {
                refs[0].try_clone()?
            } else {
                tachyon_mlx::concatenate(&refs, 3)?
            };
            reshape(&all, &[b, h, self.offset, d])
        };
        Ok(Some((gather(keys)?, gather(values)?)))
    }

    /// Gather the first `len` rows of a quantized cache, dequantizing full
    /// int8 blocks to the plain dtype (`[B, H, len, D]`). A partial block that
    /// is stored int8 (verification appends past `len`) uses its saved plain
    /// bf16 row so the prefix has the bits plain decoding would have had.
    fn quant_views_prefix(&self, len: usize) -> R<(MlxArray, MlxArray)> {
        let pool = self.pool.borrow();
        let dtype = pool
            .dtype
            .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
        let (b, h, d) = (pool.b, pool.heads, pool.dim);
        let gather = |plain: &Option<MlxArray>,
                      i8: &Option<MlxArray>,
                      scales: &Option<MlxArray>|
         -> R<MlxArray> {
            let nblocks = len.div_ceil(KV_BLOCK);
            let mut parts = Vec::with_capacity(nblocks);
            for (i, &id) in self.blocks.iter().take(nblocks).enumerate() {
                let start = i * KV_BLOCK;
                let used = KV_BLOCK.min(len - start);
                let kind = pool.kind_of(id);
                if kind == KIND_I8 && used == KV_BLOCK {
                    let slab = i8
                        .as_ref()
                        .ok_or_else(|| Error::InvalidConfig("KV pool has no int8 slab".into()))?;
                    let sc = scales
                        .as_ref()
                        .ok_or_else(|| Error::InvalidConfig("KV pool has no scales".into()))?;
                    let row = pool.phys_of(id) as i32;
                    let part = slab.slice(
                        &[row, 0, 0, 0, 0],
                        &[row + 1, b as i32, h as i32, used as i32, d as i32],
                        &[1, 1, 1, 1, 1],
                    )?;
                    let s = sc.slice(&[row, 0, 0], &[row + 1, b as i32, h as i32], &[1, 1, 1])?;
                    let s = reshape(&s, &[1, b, h, 1, 1])?;
                    parts.push(part.astype(DType::F32)?.multiply(&s)?.astype(dtype)?);
                } else {
                    let slab = plain
                        .as_ref()
                        .ok_or_else(|| Error::InvalidConfig("KV pool has no slab".into()))?;
                    let row = if kind == KIND_I8 {
                        *self.backups.get(&i).ok_or_else(|| {
                            Error::InvalidConfig("partial int8 KV block has no plain backup".into())
                        })? as i32
                    } else {
                        pool.phys_of(id) as i32
                    };
                    parts.push(slab.slice(
                        &[row, 0, 0, 0, 0],
                        &[row + 1, b as i32, h as i32, used as i32, d as i32],
                        &[1, 1, 1, 1, 1],
                    )?);
                }
            }
            let refs: Vec<&MlxArray> = parts.iter().collect();
            let all = if refs.len() == 1 {
                refs[0].try_clone()?
            } else {
                tachyon_mlx::concatenate(&refs, 3)?
            };
            reshape(&all, &[b, h, len, d])
        };
        let keys = gather(&pool.keys, &pool.i8_keys, &pool.k_scales)?;
        let values = gather(&pool.values, &pool.i8_values, &pool.v_scales)?;
        Ok((keys, values))
    }

    /// Gather the live rows of a quantized cache, dequantizing int8 blocks to
    /// the plain dtype (`[B, H, len, D]`).
    fn quant_views(&self) -> R<(MlxArray, MlxArray)> {
        self.quant_views_prefix(self.offset)
    }

    /// Number of leading int8 blocks in this cache's block table.
    fn n_i8_blocks(&self) -> usize {
        let pool = self.pool.borrow();
        self.blocks
            .iter()
            .take_while(|&&id| pool.kind_of(id) == KIND_I8)
            .count()
    }

    /// Block table and int8 block count for the prefix `len` in plain-decoding
    /// order: blocks fully inside `len` are int8, the block cut by `len` is
    /// plain (its backup row when the block already became int8). `None` when
    /// a cut int8 block has no plain row.
    fn prefix_table(&self, len: usize) -> R<Option<(MlxArray, usize)>> {
        let pool = self.pool.borrow();
        let n_i8 = len / KV_BLOCK;
        let partial = !len.is_multiple_of(KV_BLOCK);
        let mut bytes = Vec::with_capacity(self.blocks.len() * 4);
        for (lb, &id) in self.blocks.iter().enumerate() {
            let row = if lb < n_i8 {
                if pool.kind_of(id) != KIND_I8 {
                    return Ok(None);
                }
                pool.phys_of(id)
            } else if pool.kind_of(id) == KIND_I8 {
                if let Some(&row) = self.backups.get(&lb) {
                    row
                } else if partial && lb == n_i8 {
                    return Ok(None);
                } else {
                    0
                }
            } else {
                pool.phys_of(id)
            };
            bytes.extend_from_slice(&(row as i32).to_le_bytes());
        }
        Ok(Some((
            MlxArray::from_bytes(&[self.blocks.len()], DType::I32, &bytes)?,
            n_i8,
        )))
    }

    /// One-position dense decode attention over the first `len` cached
    /// positions. Falls back to MLX SDPA over gathered views when the geometry
    /// or device has no paged kernel.
    pub(crate) fn dense_decode_attention_prefix(
        &mut self,
        q: &MlxArray,
        scale: f32,
        len: usize,
    ) -> R<MlxArray> {
        if len == 0 {
            return Err(Error::InvalidConfig(
                "decode attention with an empty KV cache".into(),
            ));
        }
        let paged = if self.quant {
            let plan = if len == self.offset {
                Some((self.table_array()?, self.n_i8_blocks()))
            } else {
                self.prefix_table(len)?
            };
            match plan {
                Some((table, n_i8)) if n_i8 > 0 => {
                    let pool = self.pool.borrow();
                    match (
                        &pool.i8_keys,
                        &pool.i8_values,
                        &pool.k_scales,
                        &pool.v_scales,
                        &pool.keys,
                        &pool.values,
                    ) {
                        (Some(ik), Some(iv), Some(ks), Some(vs), Some(tk), Some(tv)) => {
                            paged::dense_decode_i8(
                                q, ik, iv, ks, vs, tk, tv, &table, len, n_i8, scale,
                            )?
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        } else {
            let table = self.table_array()?;
            let pool = self.pool.borrow();
            match (&pool.keys, &pool.values) {
                (Some(k), Some(v)) => paged::dense_decode(q, k, v, &table, len, scale)?,
                _ => None,
            }
        };
        if let Some(out) = paged {
            return Ok(out);
        }
        let (keys, values) = if self.quant {
            self.quant_views_prefix(len)?
        } else {
            let (keys, values) = self
                .views()?
                .ok_or_else(|| Error::InvalidConfig("empty KV cache".into()))?;
            if len == self.offset {
                (keys, values)
            } else {
                let (b, h, d) = (keys.shape()[0], keys.shape()[1], keys.shape()[3]);
                let slice = |a: &MlxArray| {
                    a.slice(
                        &[0, 0, 0, 0],
                        &[b as i32, h as i32, len as i32, d as i32],
                        &[1, 1, 1, 1],
                    )
                };
                (slice(&keys)?, slice(&values)?)
            }
        };
        q.scaled_dot_product_attention(&keys, &values, scale, None, "")
    }

    /// [`Self::dense_decode_attention_prefix`] over the whole cache.
    pub fn dense_decode_attention(&mut self, q: &MlxArray, scale: f32) -> R<MlxArray> {
        self.dense_decode_attention_prefix(q, scale, self.offset)
    }

    /// One-position sparse decode attention (QSA selection) over the first
    /// `len` cached positions: gather only the picked rows from the block
    /// table, then SDPA over them.
    pub(crate) fn sparse_decode_attention_prefix(
        &mut self,
        q: &MlxArray,
        sel: &super::qsa::Selection,
        scale: f32,
        len: usize,
    ) -> R<MlxArray> {
        if len == 0 {
            return Err(Error::InvalidConfig(
                "decode attention with an empty KV cache".into(),
            ));
        }
        let b = q.shape()[0];
        let picks = sel.tok.shape()[2];
        let own = sel
            .tok
            .slice(&[0, 0, 0], &[b as i32, 1, picks as i32], &[1, 1, 1])?;
        if self.quant {
            let plan = if len == self.offset {
                Some((self.table_array()?, self.n_i8_blocks()))
            } else {
                self.prefix_table(len)?
            };
            if let Some((table, n_i8)) = plan
                && n_i8 > 0
            {
                let own_valid =
                    sel.valid
                        .slice(&[0, 0, 0], &[b as i32, 1, picks as i32], &[1, 1, 1])?;
                let pool = self.pool.borrow();
                if let (Some(ik), Some(iv), Some(ks), Some(vs), Some(tk), Some(tv)) = (
                    &pool.i8_keys,
                    &pool.i8_values,
                    &pool.k_scales,
                    &pool.v_scales,
                    &pool.keys,
                    &pool.values,
                ) && let Some(out) = paged::sparse_decode_i8(
                    q, ik, iv, ks, vs, tk, tv, &table, len, n_i8, &own, &own_valid, scale,
                )? {
                    return Ok(out);
                }
            }
            let (keys, values) = self.quant_views_prefix(len)?;
            return super::qsa::sparse_decode(q, &keys, &values, sel, scale);
        }
        let table = self.table_array()?;
        let gathered = {
            let pool = self.pool.borrow();
            match (&pool.keys, &pool.values) {
                (Some(k), Some(v)) => paged::gather_paged(k, v, &table, len, &own)?,
                _ => None,
            }
        };
        let (k, v) = match gathered {
            Some(kv) => kv,
            None => {
                let (keys, values) = self
                    .views()?
                    .ok_or_else(|| Error::InvalidConfig("empty KV cache".into()))?;
                let (keys, values) = if len == self.offset {
                    (keys, values)
                } else {
                    let (b, h, d) = (keys.shape()[0], keys.shape()[1], keys.shape()[3]);
                    let slice = |a: &MlxArray| {
                        a.slice(
                            &[0, 0, 0, 0],
                            &[b as i32, h as i32, len as i32, d as i32],
                            &[1, 1, 1, 1],
                        )
                    };
                    (slice(&keys)?, slice(&values)?)
                };
                return super::qsa::sparse_decode(q, &keys, &values, sel, scale);
            }
        };
        let mask = reshape(&sel.valid, &[b, 1, 1, picks])?;
        q.scaled_dot_product_attention(&k, &v, scale, Some(&mask), "")
    }

    /// [`Self::sparse_decode_attention_prefix`] over the whole cache.
    pub fn sparse_decode_attention(
        &mut self,
        q: &MlxArray,
        sel: &super::qsa::Selection,
        scale: f32,
    ) -> R<MlxArray> {
        self.sparse_decode_attention_prefix(q, sel, scale, self.offset)
    }

    /// Empty the keys and values and return contiguous views over what they
    /// held; the indexer cache stays.
    pub fn take_views(&mut self) -> R<Option<(MlxArray, MlxArray)>> {
        let views = self.views()?;
        {
            let mut pool = self.pool.borrow_mut();
            if self.reserved_extra > 0 {
                pool.reserved -= self.reserved_extra;
                self.reserved_extra = 0;
            }
            for (_, row) in self.backups.drain() {
                pool.phys_free.push(row);
            }
            for id in self.blocks.drain(..) {
                pool.release_block(id);
            }
            let _ = pool.shrink_if_sparse();
        }
        self.offset = 0;
        self.table_arr = None;
        self.table_gen = 0;
        self.reserve_target = 0;
        self.pool = Rc::new(RefCell::new(KvPool {
            quant: self.quant,
            ..KvPool::default()
        }));
        Ok(views)
    }

    /// Drop every position from `len` on; extra blocks are released.
    pub fn truncate(&mut self, len: usize) -> R<()> {
        let keep = len.min(self.offset);
        let keep_blocks = keep.div_ceil(KV_BLOCK);
        let mut pool = self.pool.borrow_mut();
        while self.blocks.len() > keep_blocks {
            let id = self.blocks.pop().expect("block");
            pool.release_block(id);
        }
        let dropped: Vec<usize> = self
            .backups
            .keys()
            .copied()
            .filter(|&lb| lb >= keep_blocks)
            .collect();
        for lb in dropped {
            if let Some(row) = self.backups.remove(&lb) {
                pool.phys_free.push(row);
            }
        }
        if self.quant
            && keep > 0
            && !keep.is_multiple_of(KV_BLOCK)
            && let Some(&id) = self.blocks.last()
            && pool.kind_of(id) == KIND_I8
        {
            let lb = keep_blocks - 1;
            let used = keep % KV_BLOCK;
            if let Some(row) = self.backups.remove(&lb) {
                // The block became int8 while a partial mark could still roll
                // back into it: restore the exact bf16 rows, not a dequantized
                // approximation. Other owners of the int8 handle (snapshots)
                // keep their block.
                if pool.refs(id) > 1 {
                    let new_id = pool.adopt_plain_row(row);
                    pool.release_block(id);
                    self.blocks[lb] = new_id;
                } else {
                    let old_row = pool.phys_of(id);
                    pool.i8_phys_free.push(old_row);
                    pool.phys[id as usize] = row;
                    pool.kind[id as usize] = KIND_PLAIN;
                    pool.generation = pool.generation.wrapping_add(1);
                }
            } else {
                let id = if pool.refs(id) > 1 {
                    let new_id = pool.cow_block(id)?;
                    self.blocks[lb] = new_id;
                    new_id
                } else {
                    id
                };
                convert_i8_to_plain(&mut pool, id, used)?;
            }
        }
        let new_extra = self.reserve_target.saturating_sub(self.blocks.len());
        adjust_reservation(&mut pool, &mut self.reserved_extra, new_extra);
        // A rollback mark may be followed by another append with the same
        // growth slack; do not compact here. Drop and take_views still shrink.
        drop(pool);
        if self.blocks.len() < self.blocks.capacity() || keep != self.offset {
            self.invalidate_table();
        }
        self.offset = keep;
        Ok(())
    }

    /// A rollback mark: the length and the indexer cache, without the block
    /// table. Holding a mark does not keep the blocks shared, so the live
    /// cache keeps appending in place; [`Self::rollback`] restores it. A mark
    /// is not a cache: appending to one is an error.
    pub fn mark(&self) -> R<Self> {
        let indexer = self.indexer.try_clone()?;
        Ok(self.mark_at_live(self.offset, indexer))
    }

    /// [`Self::mark_at`] registered on this cache's live mark list, so an int8
    /// conversion keeps the plain bf16 row while this mark can return into
    /// its block.
    pub fn mark_at_live(&self, offset: usize, indexer: IndexerCache) -> Self {
        let mut mark = Self::mark_at(offset, indexer);
        mark.pool = self.pool.clone();
        mark.quant = self.quant;
        if offset > 0 && !offset.is_multiple_of(KV_BLOCK) {
            self.marks.borrow_mut().push(offset);
            mark.mark_owner = Some((self.marks.clone(), offset));
        }
        mark
    }

    /// The mark of this cache's lineage at `offset` positions.
    pub fn mark_at(offset: usize, indexer: IndexerCache) -> Self {
        Self {
            pool: Rc::new(RefCell::new(KvPool::default())),
            blocks: Vec::new(),
            offset,
            indexer,
            quant: false,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        }
    }

    /// Whether a live partial mark can return into logical block `lb`.
    fn protected_block(&self, lb: usize) -> bool {
        self.marks
            .borrow()
            .iter()
            .any(|&m| m / KV_BLOCK == lb && !m.is_multiple_of(KV_BLOCK))
    }

    /// Take backup rows of blocks no live partial mark can return into.
    fn take_stale_backups(&mut self) -> Vec<u32> {
        let live = self.marks.borrow();
        let stale: Vec<usize> = self
            .backups
            .keys()
            .copied()
            .filter(|&lb| {
                !live
                    .iter()
                    .any(|&m| m / KV_BLOCK == lb && !m.is_multiple_of(KV_BLOCK))
            })
            .collect();
        drop(live);
        stale
            .into_iter()
            .filter_map(|lb| self.backups.remove(&lb))
            .collect()
    }

    /// The live arrays (slabs, scales and indexer cache), for an eval.
    pub fn arrays(&self) -> Vec<MlxArray> {
        let pool = self.pool.borrow();
        let mut out: Vec<MlxArray> = [
            pool.keys.as_ref(),
            pool.values.as_ref(),
            pool.i8_keys.as_ref(),
            pool.i8_values.as_ref(),
            pool.k_scales.as_ref(),
            pool.v_scales.as_ref(),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect();
        out.extend(self.indexer.arrays().into_iter().cloned());
        out
    }

    /// Physical slab bytes this cache's pool holds (keys and values, at the
    /// pool's slab capacity), counted once per pool by [`bytes_for_caches`].
    pub fn kv_bytes(&self) -> usize {
        self.pool.borrow().kv_bytes()
    }

    /// Identity of the pool shared by caches cloned from each other.
    pub(crate) fn pool_id(&self) -> usize {
        Rc::as_ptr(&self.pool) as usize
    }

    /// Bytes of the live rows an image would carry for this layer's KV.
    pub(crate) fn image_bytes(&self) -> usize {
        let pool = self.pool.borrow();
        let item = pool.dtype.map_or(2, |d| d.bytes());
        if pool.quant {
            let (b, h, d) = (pool.b, pool.heads, pool.dim);
            let mut total = 0usize;
            for (i, &id) in self.blocks.iter().enumerate() {
                if pool.kind_of(id) == KIND_I8 {
                    total += KV_BLOCK * b * h * d * 2 + b * h * 4 * 2;
                } else {
                    let used = KV_BLOCK.min(self.offset - i * KV_BLOCK);
                    total += used * b * h * d * item * 2;
                }
            }
            return total;
        }
        self.offset * pool.b * pool.heads * pool.dim * item * 2
    }

    /// Whether this is a [`Self::mark`] (positions but no block table).
    pub fn is_mark(&self) -> bool {
        self.blocks.is_empty() && self.offset > 0
    }

    /// Restore `to`: a mark taken from this cache earlier, or any full cache,
    /// which replaces this one.
    pub fn rollback(&mut self, mut to: Self) {
        if !to.is_mark() {
            *self = to;
            return;
        }
        assert!(
            to.offset <= self.offset,
            "KV rollback mark at {} is past the live cache at {}",
            to.offset,
            self.offset
        );
        self.truncate(to.offset)
            .expect("KV rollback truncate failed");
        self.indexer = std::mem::take(&mut to.indexer);
    }

    /// A second handle on the same blocks: every block's reference count is
    /// raised, and the first write to a shared block copies it. Snapshots are
    /// therefore free and a restored snapshot shares its prefix with the
    /// cache it was taken from.
    pub(crate) fn try_clone(&self) -> R<Self> {
        let mut pool = self.pool.borrow_mut();
        for &id in &self.blocks {
            pool.inc_ref(id);
        }
        drop(pool);
        Ok(Self {
            pool: self.pool.clone(),
            blocks: self.blocks.clone(),
            offset: self.offset,
            indexer: self.indexer.try_clone()?,
            quant: self.quant,
            table_arr: None,
            table_gen: 0,
            reserve_target: 0,
            reserved_extra: 0,
            marks: Rc::new(RefCell::new(Vec::new())),
            mark_owner: None,
            backups: std::collections::HashMap::new(),
        })
    }

    /// Raw image tensors of an int8 cache: the int8 rows of the full blocks
    /// (`[B, H, n_i8 * KV_BLOCK, D]`), their scales (`[n_i8, B, H]`), and the
    /// plain tail rows (`[B, H, tail_rows, D]`) when the offset is inside a
    /// block.
    #[allow(clippy::type_complexity)]
    pub(crate) fn quant_image_tensors(
        &self,
    ) -> R<(
        Option<MlxArray>,
        Option<MlxArray>,
        Option<MlxArray>,
        Option<MlxArray>,
        Option<MlxArray>,
        Option<MlxArray>,
    )> {
        if self.offset == 0 || self.blocks.is_empty() {
            return Ok((None, None, None, None, None, None));
        }
        let pool = self.pool.borrow();
        let dtype = pool
            .dtype
            .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
        let (b, h, d) = (pool.b, pool.heads, pool.dim);
        let n_i8 = self.n_i8_blocks();
        let tail_rows = self.offset - n_i8 * KV_BLOCK;
        let mut k_parts = Vec::with_capacity(n_i8);
        let mut v_parts = Vec::with_capacity(n_i8);
        let mut ks_parts = Vec::with_capacity(n_i8);
        let mut vs_parts = Vec::with_capacity(n_i8);
        for i in 0..n_i8 {
            let id = self.blocks[i];
            let row = pool.phys_of(id) as i32;
            let starts = [row, 0, 0, 0, 0];
            let stops = [row + 1, b as i32, h as i32, KV_BLOCK as i32, d as i32];
            let strides = [1, 1, 1, 1, 1];
            k_parts.push(
                pool.i8_keys
                    .as_ref()
                    .expect("int8 slab")
                    .slice(&starts, &stops, &strides)?,
            );
            v_parts.push(
                pool.i8_values
                    .as_ref()
                    .expect("int8 slab")
                    .slice(&starts, &stops, &strides)?,
            );
            let ss = [row, 0, 0];
            let st = [row + 1, b as i32, h as i32];
            let sstr = [1, 1, 1];
            ks_parts.push(
                pool.k_scales
                    .as_ref()
                    .expect("scales")
                    .slice(&ss, &st, &sstr)?,
            );
            vs_parts.push(
                pool.v_scales
                    .as_ref()
                    .expect("scales")
                    .slice(&ss, &st, &sstr)?,
            );
        }
        let cat = |parts: Vec<MlxArray>, axis: i32| -> R<Option<MlxArray>> {
            if parts.is_empty() {
                return Ok(None);
            }
            let refs: Vec<&MlxArray> = parts.iter().collect();
            let all = if refs.len() == 1 {
                refs[0].try_clone()?
            } else {
                tachyon_mlx::concatenate(&refs, axis)?
            };
            Ok(Some(all))
        };
        let keys = cat(k_parts, 3)?
            .map(|a| reshape(&a, &[b, h, n_i8 * KV_BLOCK, d]))
            .transpose()?;
        let values = cat(v_parts, 3)?
            .map(|a| reshape(&a, &[b, h, n_i8 * KV_BLOCK, d]))
            .transpose()?;
        let k_scales = cat(ks_parts, 0)?
            .map(|a| reshape(&a, &[n_i8, b, h]))
            .transpose()?;
        let v_scales = cat(vs_parts, 0)?
            .map(|a| reshape(&a, &[n_i8, b, h]))
            .transpose()?;
        let (tail_keys, tail_values) = if tail_rows > 0 {
            let id = *self.blocks.last().expect("tail block");
            let row = pool.phys_of(id) as i32;
            let starts = [row, 0, 0, 0, 0];
            let stops = [row + 1, b as i32, h as i32, tail_rows as i32, d as i32];
            let strides = [1, 1, 1, 1, 1];
            let k = reshape(
                &pool
                    .keys
                    .as_ref()
                    .expect("slab")
                    .slice(&starts, &stops, &strides)?,
                &[b, h, tail_rows, d],
            )?;
            let v = reshape(
                &pool
                    .values
                    .as_ref()
                    .expect("slab")
                    .slice(&starts, &stops, &strides)?,
                &[b, h, tail_rows, d],
            )?;
            (Some(k), Some(v))
        } else {
            (None, None)
        };
        let _ = dtype;
        Ok((keys, values, k_scales, v_scales, tail_keys, tail_values))
    }
}
/// `QSAIndexer`'s `KVCache`, holding only the rows the reference reads back.
///
/// The reference appends every raw indexer key to `keys` and writes, at each
/// row, the RoPE'd `k_layernorm` of the mean of the `r` rows ending there to
/// `values`; later steps read only the last `r - 1` keys (the next windows)
/// and the `values` rows `r - 1, 2r - 1, ...` (complete blocks). Those are
/// what is kept here, so every array the selection reads has the reference's
/// bits. Arrays stay `None` until QSA first runs on this layer.
#[derive(Default)]
pub struct IndexerCache {
    /// The last `min(len, r - 1)` raw keys, `[B, rows, indexer_head_dim]`.
    pub tail: Option<MlxArray>,
    /// One key per complete block, `[B, len / r, indexer_head_dim]`.
    pub blocks: Option<MlxArray>,
    /// Tokens seen (the reference's `cache.offset`).
    pub len: usize,
}

impl IndexerCache {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            tail: share(&self.tail)?,
            blocks: share(&self.blocks)?,
            len: self.len,
        })
    }

    /// The live arrays, for an eval or a `depends`.
    pub fn arrays(&self) -> Vec<&MlxArray> {
        [self.tail.as_ref(), self.blocks.as_ref()]
            .into_iter()
            .flatten()
            .collect()
    }
}

/// `GatedDeltaNet`'s two `ArraysCache` slots.
#[derive(Default)]
pub struct GdnState {
    /// The last `conv_kernel - 1` rows of the convolution input.
    pub conv: Option<MlxArray>,
    /// The recurring `[B, Hv, Dv, Dk]` f32 state.
    pub recurrent: Option<MlxArray>,
}

impl GdnState {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            conv: share(&self.conv)?,
            recurrent: share(&self.recurrent)?,
        })
    }
}

/// `PLELayer`'s two `ArraysCache` slots.
#[derive(Default)]
pub struct PleState {
    /// The `ngram_size - 1` tokens before the next ones; a new sequence starts
    /// at EOS, `NGramEmbedding` supplies that history when this is empty.
    /// Used by the `b = 1` path.
    pub history: Vec<u32>,
    /// One n-gram history per batch row for `b > 1`; empty until the first
    /// batched forward, which seeds every row from `history` (EOS when empty).
    pub histories: Vec<Vec<u32>>,
    /// The last `(k - 1) * dilation` rows of the dilated short-conv input.
    pub conv: Option<MlxArray>,
}

impl PleState {
    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            history: self.history.clone(),
            histories: self.histories.clone(),
            conv: share(&self.conv)?,
        })
    }
}

/// One layer's cache entries; unused ones are `None`.
#[derive(Default)]
pub struct LayerCache {
    pub kv: Option<KvCache>,
    pub gdn: Option<GdnState>,
    pub ple: Option<PleState>,
}

impl LayerCache {
    pub(crate) fn new(cfg: &Qwen4Config, index: usize) -> Self {
        Self::new_with_bits(cfg, index, false)
    }

    pub(crate) fn new_with_bits(cfg: &Qwen4Config, index: usize, quant: bool) -> Self {
        let layer_type = cfg.layer_types.get(index).copied();
        Self {
            kv: (layer_type == Some(LayerType::FullAttention)).then(|| KvCache::new(quant)),
            gdn: (layer_type == Some(LayerType::LinearAttention)).then(GdnState::default),
            ple: cfg.ple_at(index).map(|_| PleState::default()),
        }
    }

    pub(crate) fn try_clone(&self) -> R<Self> {
        Ok(Self {
            kv: self.kv.as_ref().map(KvCache::try_clone).transpose()?,
            gdn: self.gdn.as_ref().map(GdnState::try_clone).transpose()?,
            ple: self.ple.as_ref().map(PleState::try_clone).transpose()?,
        })
    }

    /// [`Self::try_clone`] with the attention cache as a [`KvCache::mark`]:
    /// the other states are replaced, never written in place, so sharing them
    /// is enough.
    pub(crate) fn mark(&self) -> R<Self> {
        Ok(Self {
            kv: self.kv.as_ref().map(KvCache::mark).transpose()?,
            gdn: self.gdn.as_ref().map(GdnState::try_clone).transpose()?,
            ple: self.ple.as_ref().map(PleState::try_clone).transpose()?,
        })
    }

    /// Restore a [`Self::mark`] of this layer (or replace it with a full one).
    pub(crate) fn rollback(&mut self, to: Self) {
        match (&mut self.kv, to.kv) {
            (Some(live), Some(mark)) => live.rollback(mark),
            (slot, kv) => *slot = kv,
        }
        self.gdn = to.gdn;
        self.ple = to.ple;
    }
}

/// The whole model's cache plus the number of tokens already consumed.
pub struct Cache {
    pub layers: Vec<LayerCache>,
    pub len: usize,
}

impl Cache {
    /// An empty cache for `cfg`, matching `Model.make_cache`.
    pub fn new(cfg: &Qwen4Config) -> Self {
        Self::new_span(cfg, 0..cfg.n_layers)
    }

    /// An empty cache for the decoder layers `span` (global indices) of a
    /// model loaded as one pipeline stage.
    pub fn new_span(cfg: &Qwen4Config, span: std::ops::Range<usize>) -> Self {
        Self::new_span_bits(cfg, span, false)
    }

    /// [`Self::new_span`] with attention KV in int8 (`quant`) or bf16 mode.
    pub fn new_span_bits(cfg: &Qwen4Config, span: std::ops::Range<usize>, quant: bool) -> Self {
        Self {
            layers: span
                .map(|i| LayerCache::new_with_bits(cfg, i, quant))
                .collect(),
            len: 0,
        }
    }

    /// Reserve KV capacity for `total` positions in every full-attention
    /// layer ([`KvCache::reserve`]); call once before a prefill with the
    /// prompt length plus [`KV_DECODE_HEADROOM`].
    pub fn reserve(&mut self, total: usize) {
        for layer in &mut self.layers {
            if let Some(kv) = &mut layer.kv {
                kv.reserve(total);
            }
        }
    }

    /// A second handle on the same state: the linear-attention and indexer
    /// arrays are shared, and the attention cache shares its KV blocks with
    /// reference counts ([`KvCache::try_clone`]); the clone carries no
    /// reservation of its own.
    pub fn try_clone(&self) -> R<Self> {
        Ok(Self {
            layers: self
                .layers
                .iter()
                .map(LayerCache::try_clone)
                .collect::<R<Vec<_>>>()?,
            len: self.len,
        })
    }

    /// A rollback point for this cache: [`LayerCache::mark`] per layer. Unlike
    /// [`Self::try_clone`] it does not share the attention buffers, so the
    /// live cache keeps appending in place while the mark is held.
    pub fn mark(&self) -> R<Self> {
        Ok(Self {
            layers: self
                .layers
                .iter()
                .map(LayerCache::mark)
                .collect::<R<Vec<_>>>()?,
            len: self.len,
        })
    }

    /// Return to `to`, a [`Self::mark`] of this cache taken earlier or a
    /// full cache (which replaces it). Marks are restored newest first or
    /// dropped: a mark is invalid once the live cache was rolled back below it
    /// and appended again.
    pub fn rollback(&mut self, to: Cache) {
        assert_eq!(self.layers.len(), to.layers.len(), "rollback across models");
        for (live, layer) in self.layers.iter_mut().zip(to.layers) {
            live.rollback(layer);
        }
        self.len = to.len;
    }

    /// Every live array of the cache (KV slabs, indexer, GDN and PLE states).
    /// Evaluating them materializes the state after the last forward without
    /// holding any extra handle once the eval returns.
    pub fn arrays(&self) -> Vec<MlxArray> {
        let mut out = Vec::new();
        for layer in &self.layers {
            if let Some(kv) = &layer.kv {
                out.extend(kv.arrays());
            }
            if let Some(gdn) = &layer.gdn {
                out.extend(gdn.conv.iter().chain(gdn.recurrent.iter()).cloned());
            }
            if let Some(ple) = &layer.ple {
                out.extend(ple.conv.iter().cloned());
            }
        }
        out
    }

    /// Physical bytes this cache's KV pools hold plus its per-sequence indexer,
    /// GDN and PLE states. A KV pool slab is counted once per pool, even when
    /// several layers or caches share it.
    pub fn bytes(&self) -> usize {
        self.bytes_with_seen(&mut std::collections::HashSet::new())
    }

    /// Physical bytes of the attention KV pools only (no indexer, GDN or PLE
    /// state), counted once per shared pool.
    pub fn attention_kv_bytes(&self) -> usize {
        let mut seen = std::collections::HashSet::new();
        self.layers
            .iter()
            .filter_map(|l| l.kv.as_ref())
            .filter(|kv| seen.insert(kv.pool_id()))
            .map(|kv| kv.kv_bytes())
            .sum()
    }

    /// Per-sequence arrays other than KV blocks (indexer, GDN and PLE state).
    fn state_bytes(&self) -> usize {
        let mut total = 0usize;
        for layer in &self.layers {
            if let Some(kv) = &layer.kv {
                total += kv
                    .indexer
                    .arrays()
                    .into_iter()
                    .map(array_bytes)
                    .sum::<usize>();
            }
            if let Some(gdn) = &layer.gdn {
                total += gdn
                    .conv
                    .iter()
                    .chain(gdn.recurrent.iter())
                    .map(array_bytes)
                    .sum::<usize>();
            }
            if let Some(ple) = &layer.ple {
                total += ple.conv.iter().map(array_bytes).sum::<usize>();
            }
        }
        total
    }

    fn bytes_with_seen(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        let mut total = self.state_bytes();
        for layer in &self.layers {
            if let Some(kv) = &layer.kv
                && seen.insert(kv.pool_id())
            {
                total += kv.kv_bytes();
            }
        }
        total
    }

    /// Bytes an image of this cache would carry (live KV rows, not slab
    /// capacity, plus the other arrays).
    pub fn image_bytes(&self) -> usize {
        let mut total = self.state_bytes();
        for layer in &self.layers {
            if let Some(kv) = &layer.kv {
                total += kv.image_bytes();
            }
        }
        total
    }

    /// Name the token a device step left as [`LAZY_TOKEN`] in the n-gram
    /// histories.
    pub fn resolve_lazy(&mut self, token: u32) {
        for layer in &mut self.layers {
            if let Some(ple) = &mut layer.ple {
                for slot in &mut ple.history {
                    if *slot == LAZY_TOKEN {
                        *slot = token;
                    }
                }
            }
        }
    }
}

/// Physical bytes held by a set of caches, counting each shared KV pool slab
/// once across all of them.
pub fn bytes_for_caches<'a>(caches: impl IntoIterator<Item = &'a Cache>) -> usize {
    let mut seen = std::collections::HashSet::new();
    caches
        .into_iter()
        .map(|cache| cache.bytes_with_seen(&mut seen))
        .sum()
}

/// A pool's snapshot charge: blocks referenced by snapshots but by no live or
/// parked cache, plus the pool's free slab rows once.
struct SnapshotPool {
    quant: bool,
    plain_block_bytes: usize,
    i8_block_bytes: usize,
    plain_cap: usize,
    i8_cap: usize,
    plain_live: usize,
    i8_live: usize,
    /// Unallocated reservation rows of the live/parked caches in this pool,
    /// already charged to their requests' reservations.
    live_reserved: usize,
    live_handles: std::collections::HashSet<u32>,
    snapshot_handles: std::collections::HashSet<u32>,
    /// Per-handle block kinds at the time the pool was read.
    kinds: Vec<u8>,
    charged: bool,
}

impl SnapshotPool {
    fn of(pool: &KvPool) -> Self {
        Self {
            quant: pool.quant,
            plain_block_bytes: pool.plain_block_bytes(),
            i8_block_bytes: pool.i8_block_bytes(),
            plain_cap: pool.cap,
            i8_cap: pool.i8_cap,
            plain_live: if pool.quant {
                pool.plain_live_blocks()
            } else {
                pool.live_blocks()
            },
            i8_live: pool.i8_live_blocks(),
            live_reserved: 0,
            live_handles: std::collections::HashSet::new(),
            snapshot_handles: std::collections::HashSet::new(),
            kinds: pool.kind.clone(),
            charged: false,
        }
    }

    fn refresh(&mut self, pool: &KvPool) {
        self.quant = pool.quant;
        self.plain_block_bytes = pool.plain_block_bytes();
        self.i8_block_bytes = pool.i8_block_bytes();
        self.plain_cap = pool.cap;
        self.i8_cap = pool.i8_cap;
        self.plain_live = if pool.quant {
            pool.plain_live_blocks()
        } else {
            pool.live_blocks()
        };
        self.i8_live = pool.i8_live_blocks();
        self.kinds.clone_from(&pool.kind);
    }
}

/// Physical bytes the prefix snapshots hold beyond the live and parked
/// caches: each shared KV pool charges the blocks only snapshots reference
/// plus its free slab rows once, and every snapshot's non-KV state is counted
/// per snapshot. A snapshot sharing all its blocks with a live cache is
/// therefore charged only the pool's free rows, not the live blocks already
/// charged to that request.
pub fn bytes_for_snapshots<'s, 'l>(
    snapshots: impl IntoIterator<Item = &'s Cache>,
    live: impl IntoIterator<Item = &'l Cache>,
) -> usize {
    let mut pools: std::collections::HashMap<usize, SnapshotPool> =
        std::collections::HashMap::new();
    let record =
        |cache: &Cache, live: bool, pools: &mut std::collections::HashMap<usize, SnapshotPool>| {
            for layer in &cache.layers {
                let Some(kv) = &layer.kv else { continue };
                let id = kv.pool_id();
                let pool = kv.pool.borrow();
                let entry = pools.entry(id).or_insert_with(|| SnapshotPool::of(&pool));
                entry.refresh(&pool);
                if live {
                    entry.live_handles.extend(kv.blocks.iter().copied());
                    entry.live_reserved += kv.reserved_extra;
                } else {
                    entry.snapshot_handles.extend(kv.blocks.iter().copied());
                }
            }
        };
    for cache in live {
        record(cache, true, &mut pools);
    }
    let mut total = 0usize;
    for cache in snapshots {
        total += cache.state_bytes();
        for layer in &cache.layers {
            if let Some(kv) = &layer.kv {
                let id = kv.pool_id();
                let pool = kv.pool.borrow();
                let entry = pools.entry(id).or_insert_with(|| SnapshotPool::of(&pool));
                entry.refresh(&pool);
                entry.charged = true;
                entry.snapshot_handles.extend(kv.blocks.iter().copied());
            }
        }
    }
    for entry in pools.values() {
        if !entry.charged {
            continue;
        }
        let mut snapshot_only_plain = 0usize;
        let mut snapshot_only_i8 = 0usize;
        for id in &entry.snapshot_handles {
            if entry.live_handles.contains(id) {
                continue;
            }
            if entry.quant {
                if entry.kinds.get(*id as usize) == Some(&KIND_I8) {
                    snapshot_only_i8 += 1;
                } else {
                    snapshot_only_plain += 1;
                }
            } else {
                snapshot_only_plain += 1;
            }
        }
        if entry.quant {
            let reserved = entry.live_reserved.min(entry.i8_cap);
            let plain_free = entry.plain_cap.saturating_sub(entry.plain_live);
            let i8_free = entry
                .i8_cap
                .saturating_sub(entry.i8_live.saturating_add(reserved));
            total += (snapshot_only_plain + plain_free) * entry.plain_block_bytes
                + (snapshot_only_i8 + i8_free) * entry.i8_block_bytes;
        } else {
            let reserved = entry.live_reserved.min(entry.plain_cap);
            let free_rows = entry
                .plain_cap
                .saturating_sub(entry.plain_live.saturating_add(reserved));
            total += (snapshot_only_plain + free_rows) * entry.plain_block_bytes;
        }
    }
    total
}

/// Bytes of `a`'s elements.
fn array_bytes(a: &MlxArray) -> usize {
    let item = match a.dtype().as_str() {
        "bool" | "int8" | "uint8" => 1,
        "bfloat16" | "float16" | "int16" | "uint16" => 2,
        "int64" | "uint64" | "float64" | "complex64" => 8,
        _ => 4,
    };
    a.shape().iter().product::<usize>() * item
}

/// `mx.contiguous(x[:, -n:])` for a `[B, L, D]` array.
pub fn keep_last(x: &MlxArray, n: usize) -> R<MlxArray> {
    let shape = x.shape();
    if shape.len() != 3 {
        return Err(Error::InvalidConfig(format!(
            "keep_last expects [B, L, D], got {shape:?}"
        )));
    }
    let start = shape[1].saturating_sub(n);
    let part = x.slice(
        &[0, start as i32, 0],
        &[shape[0] as i32, shape[1] as i32, shape[2] as i32],
        &[1, 1, 1],
    )?;
    part.contiguous()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tests that read MLX buffer ids (in-place appends) or run heavy
    /// allocations hold this, so the allocator's reuse is not disturbed by
    /// another test thread.
    pub(crate) fn alloc_guard() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        LOCK.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn splitmix(seed: u64, i: u64) -> u64 {
        let mut z = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(i.wrapping_add(0x9E37_79B9_7F4A_7C15));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `[B, H, S, D]` bf16 values in `[-scale, scale]`.
    fn bf16(seed: u64, shape: &[usize], scale: f32) -> MlxArray {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n as u64)
            .map(|i| {
                let top = (splitmix(seed, i) >> 40) as i64 - (1 << 23);
                top as f32 / (1u32 << 23) as f32 * scale
            })
            .collect();
        MlxArray::from_f32(shape, &vals)
            .unwrap()
            .astype(DType::BF16)
            .unwrap()
    }

    fn bits(a: &MlxArray) -> Vec<u32> {
        a.astype(DType::F32)
            .unwrap()
            .to_vec_f32()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn block_table_refcounts_cow_and_free() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut a = KvCache::default();
        let k = bf16(1, &[1, h, 600, d], 1.0);
        let v = bf16(2, &[1, h, 600, d], 1.0);
        a.reserve(600 + KV_DECODE_HEADROOM);
        a.append_paged(&k, &v).unwrap();
        assert_eq!(a.len(), 600);
        assert_eq!(a.block_table().len(), 3);
        assert_eq!(a.capacity(), 3 * KV_BLOCK);
        assert_eq!(a.block_refcounts(), vec![1, 1, 1]);

        // A clone shares every block; the first write to a shared block
        // copies it and leaves the original cache untouched.
        let mut b = a.try_clone().unwrap();
        assert_eq!(b.block_table(), a.block_table());
        assert_eq!(b.block_refcounts(), vec![2, 2, 2]);
        let extra = bf16(3, &[1, h, 1, d], 1.0);
        let extra_v = bf16(4, &[1, h, 1, d], 1.0);
        a.append_paged(&extra, &extra_v).unwrap();
        assert_eq!(a.len(), 601);
        assert_eq!(b.len(), 600);
        assert_eq!(a.block_table()[0], b.block_table()[0]);
        assert_eq!(a.block_table()[1], b.block_table()[1]);
        assert_ne!(
            a.block_table()[2],
            b.block_table()[2],
            "the shared tail block was not copied"
        );
        assert_eq!(b.block_refcounts(), vec![2, 2, 1]);
        assert_eq!(a.block_refcounts(), vec![2, 2, 1]);
        let (bk, _) = b.views().unwrap().unwrap();
        assert_eq!(bk.shape(), vec![1, h, 600, d]);
        let (ak, _) = a.views().unwrap().unwrap();
        assert_eq!(ak.shape(), vec![1, h, 601, d]);

        // Truncating both below the old tail block frees it, and the next
        // block allocation reuses a freed physical slot.
        let old = [a.block_table()[1], a.block_table()[2], b.block_table()[2]];
        a.truncate(256).unwrap();
        b.truncate(256).unwrap();
        assert_eq!(a.block_refcounts(), vec![2]);
        assert_eq!(b.block_refcounts(), vec![2]);
        let kept = a.block_table()[0];
        let k2 = bf16(5, &[1, h, 300, d], 1.0);
        let v2 = bf16(6, &[1, h, 300, d], 1.0);
        a.append_paged(&k2, &v2).unwrap();
        assert_eq!(a.len(), 556);
        assert_eq!(a.block_table().len(), 3);
        assert_eq!(a.block_table()[0], kept);
        assert!(
            old.contains(&a.block_table()[1]),
            "a freed slot was not reused: {:?} vs old {old:?}",
            a.block_table()
        );
        assert_eq!(a.block_refcounts(), vec![2, 1, 1]);
    }

    #[test]
    fn prefix_sharing_keeps_shared_blocks_and_copies_only_the_tail() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let prefix = bf16(10, &[1, h, 512, d], 1.0);
        let prefix_v = bf16(11, &[1, h, 512, d], 1.0);
        let mut first = KvCache::default();
        first.append_paged(&prefix, &prefix_v).unwrap();
        let snap = first.try_clone().unwrap();
        // Two sequences continue the same snapshot with different tails.
        let mut s1 = snap.try_clone().unwrap();
        let mut s2 = snap.try_clone().unwrap();
        let t1 = bf16(12, &[1, h, 40, d], 1.0);
        let t1v = bf16(13, &[1, h, 40, d], 1.0);
        let t2 = bf16(14, &[1, h, 70, d], 1.0);
        let t2v = bf16(15, &[1, h, 70, d], 1.0);
        s1.append_paged(&t1, &t1v).unwrap();
        s2.append_paged(&t2, &t2v).unwrap();
        // The two full prefix blocks are shared by all three caches; each
        // sequence copied only its own partial tail block.
        assert_eq!(s1.block_table()[0], s2.block_table()[0]);
        assert_eq!(s1.block_table()[1], s2.block_table()[1]);
        assert_eq!(s1.block_table()[1], snap.block_table()[1]);
        assert_ne!(s1.block_table()[2], s2.block_table()[2]);
        assert_eq!(s1.block_refcounts()[0], 4);
        assert_eq!(s2.block_refcounts()[0], 4);
        assert_eq!(snap.len(), 512);
        // The prefix bytes are identical in both tails' gathered views.
        let (v1, _) = s1.views().unwrap().unwrap();
        let (v2, _) = s2.views().unwrap().unwrap();
        let p = |a: &MlxArray, n: usize| {
            a.slice(
                &[0, 0, 0, 0],
                &[1, h as i32, n as i32, d as i32],
                &[1, 1, 1, 1],
            )
            .unwrap()
        };
        assert_eq!(bits(&p(&v1, 512)), bits(&p(&v2, 512)));
        assert_eq!(bits(&p(&v1, 512)), bits(&p(&prefix, 512)));
    }

    #[test]
    fn rollback_and_truncate_release_extra_blocks() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut kv = KvCache::default();
        kv.append_paged(
            &bf16(20, &[1, h, 300, d], 1.0),
            &bf16(21, &[1, h, 300, d], 1.0),
        )
        .unwrap();
        let mark = kv.mark().unwrap();
        kv.append_paged(
            &bf16(22, &[1, h, 300, d], 1.0),
            &bf16(23, &[1, h, 300, d], 1.0),
        )
        .unwrap();
        assert_eq!(kv.len(), 600);
        assert_eq!(kv.block_table().len(), 3);
        kv.rollback(mark);
        assert_eq!(kv.len(), 300);
        assert_eq!(kv.block_table().len(), 2);
        let (k, _) = kv
            .append(&bf16(24, &[1, h, 1, d], 1.0), &bf16(25, &[1, h, 1, d], 1.0))
            .unwrap();
        assert_eq!(k.shape(), vec![1, h, 301, d]);
    }

    #[test]
    fn sparse_decode_attention_matches_gathered_sdpa_bits() {
        if crate::qwen4::skip_without_metal() {
            return;
        }
        let (b, hkv, hq, d) = (1usize, 2usize, 4usize, 256usize);
        let n = KV_BLOCK * 3 + 77;
        let mut kv = KvCache::default();
        let k = bf16(301, &[b, hkv, n, d], 1.0);
        let v = bf16(302, &[b, hkv, n, d], 1.0);
        kv.append_paged(&k, &v).unwrap();
        let q = bf16(303, &[b, hq, 1, d], 1.0);
        let scale = 1.0 / (d as f32).sqrt();
        let picks = 19usize;
        let mut tok = Vec::with_capacity(picks * 4);
        let mut x = 0x1234_5678u64;
        for _ in 0..picks {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            tok.extend_from_slice(&(((x >> 33) as usize % n) as i32).to_le_bytes());
        }
        let sel = super::super::qsa::Selection {
            tok: MlxArray::from_bytes(&[b, 1, picks], DType::I32, &tok).unwrap(),
            valid: MlxArray::full_bool(&[b, 1, picks], true).unwrap(),
        };
        let got = kv.sparse_decode_attention(&q, &sel, scale).unwrap();
        let (keys, values) = kv.views().unwrap().unwrap();
        let want = super::super::qsa::sparse_decode(&q, &keys, &values, &sel, scale).unwrap();
        assert_eq!(bits(&got), bits(&want));
    }

    /// A copy-on-write block carries the original rows, not zeros or stale
    /// data, for prefixes ending inside a block and at a block boundary.
    #[test]
    fn cow_copy_preserves_block_contents_for_unaligned_prefixes() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        for (i, &n) in [1usize, 255, 256, 300, 600].iter().enumerate() {
            let seed = 40 + i as u64 * 10;
            let k = bf16(seed, &[1, h, n, d], 1.0);
            let v = bf16(seed + 1, &[1, h, n, d], 1.0);
            let tail = bf16(seed + 2, &[1, h, 1, d], 1.0);
            let tail_v = bf16(seed + 3, &[1, h, 1, d], 1.0);
            let mut source = KvCache::default();
            source.append_paged(&k, &v).unwrap();
            let snapshot = source.try_clone().unwrap();
            let mut clone = source.try_clone().unwrap();
            let shared_tail = source.block_table()[n.div_ceil(KV_BLOCK) - 1];
            clone.append_paged(&tail, &tail_v).unwrap();
            if !n.is_multiple_of(KV_BLOCK) {
                assert_ne!(
                    clone.block_table()[n.div_ceil(KV_BLOCK) - 1],
                    shared_tail,
                    "prefix {n} did not copy the shared tail block"
                );
            }
            let prefix_bits = |cache: &KvCache| {
                let (ck, cv) = cache.views().unwrap().unwrap();
                let cut = |a: &MlxArray| {
                    a.slice(
                        &[0, 0, 0, 0],
                        &[1, h as i32, n as i32, d as i32],
                        &[1, 1, 1, 1],
                    )
                    .unwrap()
                };
                (bits(&cut(&ck)), bits(&cut(&cv)))
            };
            assert_eq!(prefix_bits(&source), (bits(&k), bits(&v)), "source n={n}");
            assert_eq!(
                prefix_bits(&snapshot),
                (bits(&k), bits(&v)),
                "snapshot n={n}"
            );
            assert_eq!(prefix_bits(&clone), (bits(&k), bits(&v)), "clone n={n}");
            let (ck, cv) = clone.views().unwrap().unwrap();
            let last = |a: &MlxArray| {
                a.slice(
                    &[0, 0, n as i32, 0],
                    &[1, h as i32, n as i32 + 1, d as i32],
                    &[1, 1, 1, 1],
                )
                .unwrap()
            };
            assert_eq!(bits(&last(&ck)), bits(&tail));
            assert_eq!(bits(&last(&cv)), bits(&tail_v));
        }
    }

    /// A short snapshot must not keep a slab grown for a long sibling alive,
    /// and the cache's byte accounting must report the physical slab.
    #[test]
    fn small_snapshot_shrinks_shared_slab_and_reports_physical_bytes() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let prefix = bf16(50, &[1, h, KV_BLOCK, d], 1.0);
        let prefix_v = bf16(51, &[1, h, KV_BLOCK, d], 1.0);
        let mut live = KvCache::default();
        live.reserve(22_048);
        live.append_paged(&prefix, &prefix_v).unwrap();
        let snapshot = live.try_clone().unwrap();
        let one_block = KV_BLOCK * h * d * 2 * 2;
        assert!(live.kv_bytes() > one_block);
        let long = bf16(52, &[1, h, 19_456, d], 1.0);
        let long_v = bf16(53, &[1, h, 19_456, d], 1.0);
        live.append_paged(&long, &long_v).unwrap();
        assert_eq!(live.len(), 19_712);
        drop(live);
        assert_eq!(snapshot.block_table().len(), 1);
        assert_eq!(snapshot.kv_bytes(), one_block);
        let (k, v) = snapshot.views().unwrap().unwrap();
        assert_eq!(bits(&k), bits(&prefix));
        assert_eq!(bits(&v), bits(&prefix_v));
    }

    /// Reservations from sibling sessions in one pool are summed, so filling
    /// one reservation does not force a grow that copies the other's blocks.
    #[test]
    fn shared_reservations_do_not_grow_pool() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut base = KvCache::default();
        base.append_paged(
            &bf16(60, &[1, h, KV_BLOCK, d], 1.0),
            &bf16(61, &[1, h, KV_BLOCK, d], 1.0),
        )
        .unwrap();
        let mut s1 = base.try_clone().unwrap();
        let mut s2 = base.try_clone().unwrap();
        let total = KV_BLOCK + 8 * KV_BLOCK;
        s1.reserve(total);
        s2.reserve(total);
        let k = bf16(62, &[1, h, 8 * KV_BLOCK, d], 1.0);
        let v = bf16(63, &[1, h, 8 * KV_BLOCK, d], 1.0);
        s1.append_paged(&k, &v).unwrap();
        let cap = s1.pool.borrow().cap;
        assert_eq!(cap, 1 + 16);
        s2.append_paged(&k, &v).unwrap();
        assert_eq!(s2.pool.borrow().cap, cap);
        assert_eq!(s1.len(), total);
        assert_eq!(s2.len(), total);
    }

    /// Pool slabs are charged once across snapshots that share them.
    #[test]
    fn shared_pool_bytes_are_counted_once() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut kv = KvCache::default();
        kv.append_paged(
            &bf16(70, &[1, h, 300, d], 1.0),
            &bf16(71, &[1, h, 300, d], 1.0),
        )
        .unwrap();
        let one = Cache {
            layers: vec![LayerCache {
                kv: Some(kv.try_clone().unwrap()),
                ..LayerCache::default()
            }],
            len: 300,
        };
        let two = Cache {
            layers: vec![LayerCache {
                kv: Some(kv.try_clone().unwrap()),
                ..LayerCache::default()
            }],
            len: 300,
        };
        let slab = kv.kv_bytes();
        assert_eq!(one.bytes(), slab);
        assert_eq!(bytes_for_caches([&one, &two]), slab);
    }

    /// Snapshot accounting excludes blocks referenced by a live or parked
    /// cache and counts a pool's free rows once across snapshots.
    #[test]
    fn snapshot_bytes_charge_only_blocks_outside_live_caches() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut base = KvCache::default();
        base.append_paged(
            &bf16(72, &[1, h, 2 * KV_BLOCK, d], 1.0),
            &bf16(73, &[1, h, 2 * KV_BLOCK, d], 1.0),
        )
        .unwrap();
        let live_kv = base.try_clone().unwrap();
        let mut snap_kv = base.try_clone().unwrap();
        drop(base);
        snap_kv
            .append_paged(
                &bf16(74, &[1, h, KV_BLOCK, d], 1.0),
                &bf16(75, &[1, h, KV_BLOCK, d], 1.0),
            )
            .unwrap();
        let (block, cap, live_blocks) = {
            let pool = snap_kv.pool.borrow();
            (pool.plain_block_bytes(), pool.cap, pool.live_blocks())
        };
        assert_eq!((cap, live_blocks), (4, 3));
        let live = Cache {
            layers: vec![LayerCache {
                kv: Some(live_kv),
                ..LayerCache::default()
            }],
            len: 2 * KV_BLOCK,
        };
        let snap = Cache {
            layers: vec![LayerCache {
                kv: Some(snap_kv.try_clone().unwrap()),
                ..LayerCache::default()
            }],
            len: 3 * KV_BLOCK,
        };
        let snap2 = Cache {
            layers: vec![LayerCache {
                kv: Some(snap_kv.try_clone().unwrap()),
                ..LayerCache::default()
            }],
            len: 3 * KV_BLOCK,
        };
        let slab = snap_kv.kv_bytes();
        assert_eq!(slab, 4 * block);
        // Two blocks are shared with live, one is snapshot-only and one row is free.
        assert_eq!(bytes_for_snapshots([&snap], [&live]), 2 * block);
        assert_eq!(
            bytes_for_snapshots([&snap, &snap2], [&live]),
            2 * block,
            "shared snapshot blocks and free rows are charged once"
        );
        assert_eq!(bytes_for_caches([&snap]), slab);
        assert_eq!(bytes_for_snapshots([&snap], []), slab);
    }

    /// Reservation rows of live/parked caches are already charged to their
    /// requests, so snapshot accounting does not charge them again; an idle
    /// cache with no reservation does not exempt its shared blocks.
    #[test]
    fn snapshot_bytes_exclude_live_reservations_but_not_idle_cache() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut live_kv = KvCache::default();
        live_kv.reserve(4 * KV_BLOCK);
        live_kv
            .append_paged(
                &bf16(80, &[1, h, 2 * KV_BLOCK, d], 1.0),
                &bf16(81, &[1, h, 2 * KV_BLOCK, d], 1.0),
            )
            .unwrap();
        let snap_kv = live_kv.try_clone().unwrap();
        let (block, cap, live_blocks, reserved) = {
            let pool = live_kv.pool.borrow();
            (
                pool.plain_block_bytes(),
                pool.cap,
                pool.live_blocks(),
                pool.reserved,
            )
        };
        assert_eq!((cap, live_blocks, reserved), (4, 2, 2));
        let live = Cache {
            layers: vec![LayerCache {
                kv: Some(live_kv),
                ..LayerCache::default()
            }],
            len: 2 * KV_BLOCK,
        };
        let snap = Cache {
            layers: vec![LayerCache {
                kv: Some(snap_kv.try_clone().unwrap()),
                ..LayerCache::default()
            }],
            len: 2 * KV_BLOCK,
        };
        let slab = snap_kv.kv_bytes();
        assert_eq!(slab, 4 * block);
        // All snapshot blocks are live and the two spare rows are reserved:
        // the live request's reservation already pays for them.
        assert_eq!(bytes_for_snapshots([&snap], [&live]), 0);
        // Idle cache: its blocks are shared but it has no live reservation, so
        // the snapshot pays for the whole slab.
        assert_eq!(bytes_for_snapshots([&snap], []), slab);
    }

    /// Rollback after appending past the reservation keeps the slab large
    /// enough for the next append's growth slack instead of shrinking and
    /// regrowing on every step.
    #[test]
    fn rollback_past_reservation_does_not_shrink_and_regrow() {
        let _alloc = alloc_guard();
        let (h, d) = (1usize, 8usize);
        let total = 61_440usize;
        let mut kv = KvCache::default();
        kv.append_paged(
            &bf16(76, &[1, h, total, d], 1.0),
            &bf16(77, &[1, h, total, d], 1.0),
        )
        .unwrap();
        let cap = kv.pool.borrow().cap;
        assert!(cap > total / KV_BLOCK);
        // Fill the growth slack so the next append must grow the slab; a
        // rollback then has spare rows above the shrink threshold.
        let pad = (cap - total / KV_BLOCK) * KV_BLOCK;
        kv.append_paged(
            &bf16(82, &[1, h, pad, d], 1.0),
            &bf16(83, &[1, h, pad, d], 1.0),
        )
        .unwrap();
        {
            let pool = kv.pool.borrow();
            assert_eq!(pool.cap, pool.live_blocks(), "slab is filled to cap");
        }
        let short = bf16(78, &[1, h, 17, d], 1.0);
        let short_v = bf16(79, &[1, h, 17, d], 1.0);
        for _ in 0..16 {
            let mark = kv.mark().unwrap();
            kv.append_paged(&short, &short_v).unwrap();
            let grown = kv.pool.borrow().cap;
            assert!(grown >= cap);
            kv.rollback(mark);
            assert_eq!(
                kv.pool.borrow().cap,
                grown,
                "rollback shrank the growth slack after a short append"
            );
        }
        let tail = bf16(80, &[1, h, 1024, d], 1.0);
        let tail_v = bf16(81, &[1, h, 1024, d], 1.0);
        for _ in 0..12 {
            let mark = kv.mark().unwrap();
            kv.append_paged(&tail, &tail_v).unwrap();
            let grown = kv.pool.borrow().cap;
            assert!(grown >= cap);
            kv.rollback(mark);
            assert_eq!(
                kv.pool.borrow().cap,
                grown,
                "rollback shrank the growth slack after a long append"
            );
        }
    }

    /// The paged kernel also reproduces MLX SDPA for the 128-wide ZAYA
    /// geometry.
    #[test]
    fn paged_decode_128_matches_mlx_sdpa_bits() {
        if !tachyon_mlx::metal_available() {
            return;
        }
        let _alloc = alloc_guard();
        let (hq, hkv, d) = (8usize, 2usize, 128usize);
        let scale = (d as f32).powf(-0.5);
        for (i, &n) in [1usize, 255, 256, 1024, 4096, 8192].iter().enumerate() {
            let seed = 400 + i as u64 * 10;
            let k = bf16(seed, &[1, hkv, n, d], 1.0);
            let v = bf16(seed + 1, &[1, hkv, n, d], 1.0);
            let mut kv = KvCache::default();
            kv.append_paged(&k, &v).unwrap();
            let q = bf16(seed + 2, &[1, hq, 1, d], 1.0);
            let got = kv.dense_decode_attention(&q, scale).unwrap();
            let (keys, values) = kv.views().unwrap().unwrap();
            let want = q
                .scaled_dot_product_attention(&keys, &values, scale, None, "")
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "paged 128 decode differs at n={n}");
        }
    }

    /// The paged decode kernel has MLX SDPA's bits across the single-pass and
    /// two-pass dispatch boundaries and a non-contiguous block table.
    #[test]
    fn paged_decode_matches_mlx_sdpa_bits() {
        if !tachyon_mlx::metal_available() {
            return;
        }
        let _alloc = alloc_guard();
        let (hq, hkv, d) = (16usize, 2usize, 256usize);
        let scale = (d as f32).powf(-0.5);
        for (i, &n) in [
            1usize, 33, 255, 256, 257, 1023, 1024, 1025, 2048, 4096, 8192, 16384,
        ]
        .iter()
        .enumerate()
        {
            let seed = 100 + i as u64 * 10;
            let k = bf16(seed, &[1, hkv, n, d], 1.0);
            let v = bf16(seed + 1, &[1, hkv, n, d], 1.0);
            let mut kv = KvCache::default();
            kv.append_paged(&k, &v).unwrap();
            if n >= KV_BLOCK * 3 {
                // Rebuild with a non-monotonic block table: free the middle
                // block of a shared pair, then let the surviving cache reuse
                // that slot for its third logical block.
                let part = |start: usize, end: usize| {
                    (
                        k.slice(
                            &[0, 0, start as i32, 0],
                            &[1, hkv as i32, end as i32, d as i32],
                            &[1, 1, 1, 1],
                        )
                        .unwrap(),
                        v.slice(
                            &[0, 0, start as i32, 0],
                            &[1, hkv as i32, end as i32, d as i32],
                            &[1, 1, 1, 1],
                        )
                        .unwrap(),
                    )
                };
                let (k0, v0) = part(0, KV_BLOCK);
                let mut a = KvCache::default();
                a.append_paged(&k0, &v0).unwrap();
                let mut b = a.try_clone().unwrap();
                let (k1, v1) = part(KV_BLOCK, 2 * KV_BLOCK);
                a.append_paged(&k1, &v1).unwrap();
                let (k2, v2) = part(KV_BLOCK, 2 * KV_BLOCK);
                b.append_paged(&k2, &v2).unwrap();
                drop(a);
                let (rest_k, rest_v) = part(2 * KV_BLOCK, n);
                b.append_paged(&rest_k, &rest_v).unwrap();
                assert!(
                    b.block_table()[2] < b.block_table()[1],
                    "block table is not scrambled: {:?}",
                    b.block_table()
                );
                kv = b;
            }
            let q = bf16(seed + 2, &[1, hq, 1, d], 1.0);
            let got = kv.dense_decode_attention(&q, scale).unwrap();
            let (keys, values) = kv.views().unwrap().unwrap();
            let want = q
                .scaled_dot_product_attention(&keys, &values, scale, None, "")
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "paged decode differs at n={n}");
        }
    }

    fn max_abs_diff(a: &MlxArray, b: &MlxArray) -> f32 {
        let a = a.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        let b = b.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        a.iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn int8_blocks_quantize_full_blocks_keep_the_tail_and_cow() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let n = KV_BLOCK + 40;
        let k = bf16(501, &[1, h, n, d], 1.0);
        let v = bf16(502, &[1, h, n, d], 1.0);
        let mut kv = KvCache::new(true);
        kv.append_paged(&k, &v).unwrap();
        assert_eq!(kv.len(), n);
        assert_eq!(kv.block_table().len(), 2);
        {
            let pool = kv.pool.borrow();
            assert!(pool.quant);
            assert_eq!(pool.kind_of(kv.blocks[0]), KIND_I8);
            assert_eq!(pool.kind_of(kv.blocks[1]), KIND_PLAIN);
            assert!(pool.i8_cap >= 1);
            assert_eq!(pool.plain_live_blocks(), 1);
            // Int8 data plus scales is about half of bf16 for a block.
            assert!(
                pool.i8_block_bytes() * 2 < pool.plain_block_bytes() + 64,
                "int8 {} vs bf16 {}",
                pool.i8_block_bytes(),
                pool.plain_block_bytes()
            );
        }
        let (keys, values) = kv.views().unwrap().unwrap();
        assert_eq!(keys.shape(), vec![1, h, n, d]);
        // Quantized rows stay close to the original (max-abs/127 scale).
        let (orig_k, orig_v) = {
            let kf = k.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            let vf = v.astype(DType::F32).unwrap().to_vec_f32().unwrap();
            (kf, vf)
        };
        let kf = keys.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        let vf = values.astype(DType::F32).unwrap().to_vec_f32().unwrap();
        let max_err = kf
            .iter()
            .zip(&orig_k)
            .chain(vf.iter().zip(&orig_v))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.02, "int8 dequant error {max_err}");

        // Clone shares both blocks; appending to the clone copies only the
        // shared plain tail block and leaves the source unchanged.
        let before = bits(&keys);
        let mut clone = kv.try_clone().unwrap();
        assert_eq!(clone.block_table(), kv.block_table());
        assert_eq!(clone.block_refcounts(), vec![2, 2]);
        let tk = bf16(503, &[1, h, 1, d], 1.0);
        let tv = bf16(504, &[1, h, 1, d], 1.0);
        clone.append_paged(&tk, &tv).unwrap();
        assert_eq!(clone.len(), n + 1);
        assert_eq!(clone.block_table()[0], kv.block_table()[0]);
        assert_ne!(clone.block_table()[1], kv.block_table()[1]);
        let (k_after, _) = kv.views().unwrap().unwrap();
        assert_eq!(bits(&k_after), before);
    }

    #[test]
    fn int8_rollback_and_truncate_convert_partial_blocks() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let mut kv = KvCache::new(true);
        let k = bf16(511, &[1, h, 600, d], 1.0);
        let v = bf16(512, &[1, h, 600, d], 1.0);
        kv.append_paged(&k, &v).unwrap();
        assert_eq!(kv.block_table().len(), 3);
        kv.truncate(300).unwrap();
        assert_eq!(kv.len(), 300);
        assert_eq!(kv.block_table().len(), 2);
        {
            let pool = kv.pool.borrow();
            assert_eq!(pool.kind_of(kv.blocks[0]), KIND_I8);
            assert_eq!(pool.kind_of(kv.blocks[1]), KIND_PLAIN);
        }
        let extra_k = bf16(513, &[1, h, 300, d], 1.0);
        let extra_v = bf16(514, &[1, h, 300, d], 1.0);
        kv.append_paged(&extra_k, &extra_v).unwrap();
        assert_eq!(kv.len(), 600);
        assert_eq!(kv.block_table().len(), 3);
        {
            let pool = kv.pool.borrow();
            assert_eq!(pool.kind_of(kv.blocks[0]), KIND_I8);
            assert_eq!(pool.kind_of(kv.blocks[1]), KIND_I8);
            assert_eq!(pool.kind_of(kv.blocks[2]), KIND_PLAIN);
        }
        let (keys, values) = kv.views().unwrap().unwrap();
        assert_eq!(keys.shape(), vec![1, h, 600, d]);
        assert_eq!(values.shape(), vec![1, h, 600, d]);
        // A rollback mark inside a block that later filled works the same way.
        let mark = kv.mark().unwrap();
        let more_k = bf16(515, &[1, h, 100, d], 1.0);
        let more_v = bf16(516, &[1, h, 100, d], 1.0);
        kv.append_paged(&more_k, &more_v).unwrap();
        assert_eq!(kv.len(), 700);
        kv.rollback(mark);
        assert_eq!(kv.len(), 600);
        assert_eq!(kv.block_table().len(), 3);
    }

    #[test]
    fn int8_truncate_shared_block_copies_before_dequantizing() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let n = 2 * KV_BLOCK;
        let k = bf16(801, &[1, h, n, d], 1.0);
        let v = bf16(802, &[1, h, n, d], 1.0);
        let mut live = KvCache::new(true);
        live.append_paged(&k, &v).unwrap();
        let snap = live.try_clone().unwrap();
        let (snap_k, snap_v) = snap.views().unwrap().unwrap();
        let (snap_k_bits, snap_v_bits) = (bits(&snap_k), bits(&snap_v));
        live.truncate(KV_BLOCK + 44).unwrap();
        assert_eq!(live.len(), KV_BLOCK + 44);
        {
            let pool = live.pool.borrow();
            assert_eq!(pool.kind_of(live.blocks[0]), KIND_I8);
            assert_eq!(pool.kind_of(live.blocks[1]), KIND_PLAIN);
        }
        assert_ne!(live.block_table()[1], snap.block_table()[1]);
        let (sk, sv) = snap.views().unwrap().unwrap();
        assert_eq!(bits(&sk), snap_k_bits);
        assert_eq!(bits(&sv), snap_v_bits);
        let (lk, lv) = live.views().unwrap().unwrap();
        assert_eq!(lk.shape(), vec![1, h, KV_BLOCK + 44, d]);
        assert_eq!(lv.shape(), vec![1, h, KV_BLOCK + 44, d]);
        let extra_k = bf16(803, &[1, h, 10, d], 1.0);
        let extra_v = bf16(804, &[1, h, 10, d], 1.0);
        live.append_paged(&extra_k, &extra_v).unwrap();
        assert_eq!(live.len(), KV_BLOCK + 54);
        assert_eq!(snap.len(), n);
    }

    #[test]
    fn int8_backup_rows_do_not_break_slab_shrink() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let prefix = bf16(601, &[1, h, 250, d], 1.0);
        let pv = bf16(602, &[1, h, 250, d], 1.0);
        let mut base = KvCache::new(true);
        base.append_paged(&prefix, &pv).unwrap();
        let mut clones = Vec::new();
        for i in 0..20u64 {
            let mut c = base.try_clone().unwrap();
            let tk = bf16(700 + i, &[1, h, 1, d], 1.0);
            let tv = bf16(800 + i, &[1, h, 1, d], 1.0);
            c.append_paged(&tk, &tv).unwrap();
            clones.push(c);
        }
        let mark = base.mark().unwrap();
        let tk = bf16(901, &[1, h, 10, d], 1.0);
        let tv = bf16(902, &[1, h, 10, d], 1.0);
        base.append_paged(&tk, &tv).unwrap();
        assert!(!base.backups.is_empty(), "no backup row was kept");
        // Dropping the clones shrinks the pool while the backup row is live.
        drop(clones);
        base.rollback(mark);
        assert!(base.backups.is_empty());
        assert_eq!(base.pool.borrow().plain_live_blocks(), 1);
    }

    #[test]
    fn int8_plain_slab_stays_within_two_tail_blocks() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let k = bf16(611, &[1, h, 254, d], 1.0);
        let v = bf16(612, &[1, h, 254, d], 1.0);
        let mut kv = KvCache::new(true);
        kv.reserve(2304);
        kv.append_paged(&k, &v).unwrap();
        let marks: Vec<_> = (1..8)
            .map(|keep| kv.mark_at_live(254 + keep, IndexerCache::default()))
            .collect();
        let k2 = bf16(613, &[1, h, 8, d], 1.0);
        let v2 = bf16(614, &[1, h, 8, d], 1.0);
        kv.append_paged(&k2, &v2).unwrap();
        {
            let pool = kv.pool.borrow();
            assert_eq!(pool.plain_live_blocks(), 2);
            assert_eq!(
                pool.cap, 2,
                "plain slab grew past the two charged tail blocks"
            );
        }
        drop(marks);
    }

    #[test]
    fn int8_paged_and_sparse_decode_match_dequantized_views() {
        if !tachyon_mlx::metal_available() {
            return;
        }
        let _alloc = alloc_guard();
        let cases: [(usize, usize, usize, &[usize]); 3] = [
            (4, 2, 256, &[1, 255, 256, 257, 1100]),
            (16, 2, 256, &[256, 257, 1100, 4096, 32768]),
            (8, 2, 128, &[257, 1100]),
        ];
        for (hq, hkv, d, lengths) in cases {
            let scale = (d as f32).powf(-0.5);
            for (i, &n) in lengths.iter().enumerate() {
                let seed = 600 + i as u64 * 10 + (hq * d) as u64;
                let k = bf16(seed, &[1, hkv, n, d], 1.0);
                let v = bf16(seed + 1, &[1, hkv, n, d], 1.0);
                let mut kv = KvCache::new(true);
                kv.append_paged(&k, &v).unwrap();
                let q = bf16(seed + 2, &[1, hq, 1, d], 1.0);
                let got = kv.dense_decode_attention(&q, scale).unwrap();
                let (keys, values) = kv.views().unwrap().unwrap();
                let want = q
                    .scaled_dot_product_attention(&keys, &values, scale, None, "")
                    .unwrap();
                let diff = max_abs_diff(&got, &want);
                assert!(
                    diff < 0.05,
                    "int8 paged decode ({hq}x{hkv}x{d}) differs by {diff} at n={n}"
                );
            }
            // Sparse decode (QSA picked rows, with masked-out picks) also
            // dequantizes from the table.
            let n = KV_BLOCK * 2 + 77;
            let k = bf16(650 + hq as u64, &[1, hkv, n, d], 1.0);
            let v = bf16(651 + hq as u64, &[1, hkv, n, d], 1.0);
            let mut kv = KvCache::new(true);
            kv.append_paged(&k, &v).unwrap();
            let q = bf16(652 + hq as u64, &[1, hq, 1, d], 1.0);
            let picks = 1024usize.min(n);
            let mut tok = Vec::with_capacity(picks * 4);
            let mut x = 0x1234_5678u64 ^ (hq as u64);
            for _ in 0..picks {
                x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                tok.extend_from_slice(&(((x >> 33) as usize % n) as i32).to_le_bytes());
            }
            let valid: Vec<bool> = (0..picks).map(|i| i % 37 != 0).collect();
            let sel = super::super::qsa::Selection {
                tok: MlxArray::from_bytes(&[1, 1, picks], DType::I32, &tok).unwrap(),
                valid: MlxArray::from_bool(&[1, 1, picks], &valid).unwrap(),
            };
            let got = kv.sparse_decode_attention(&q, &sel, scale).unwrap();
            let (keys, values) = kv.views().unwrap().unwrap();
            let want = super::super::qsa::sparse_decode(&q, &keys, &values, &sel, scale).unwrap();
            let diff = max_abs_diff(&got, &want);
            assert!(
                diff < 0.05,
                "int8 sparse decode ({hq}x{hkv}x{d}) differs by {diff}"
            );
        }
    }

    #[test]
    fn int8_image_roundtrip_keeps_bits_and_bytes_drop_about_half() {
        let _alloc = alloc_guard();
        let (h, d) = (2usize, 8usize);
        let n = KV_BLOCK * 8 + 44;
        let k = bf16(701, &[1, h, n, d], 1.0);
        let v = bf16(702, &[1, h, n, d], 1.0);
        let mut quant = KvCache::new(true);
        quant.append_paged(&k, &v).unwrap();
        let (keys, values, ks, vs, tk, tv) = quant.quant_image_tensors().unwrap();
        let restored = KvCache::from_quant_image(
            keys.unwrap(),
            values.unwrap(),
            ks.unwrap(),
            vs.unwrap(),
            tk,
            tv,
            quant.len(),
        )
        .unwrap();
        assert_eq!(restored.len(), n);
        assert!(restored.is_quantized());
        {
            let pool = restored.pool.borrow();
            assert_eq!(pool.i8_cap, 8, "int8 slab allocated once for 8 blocks");
            assert_eq!(pool.cap, 1, "one plain tail block, not two");
        }
        let (qk, qv) = quant.views().unwrap().unwrap();
        let (rk, rv) = restored.views().unwrap().unwrap();
        assert_eq!(bits(&qk), bits(&rk));
        assert_eq!(bits(&qv), bits(&rv));

        let mut plain = KvCache::default();
        plain.append_paged(&k, &v).unwrap();
        let ratio = quant.kv_bytes() as f64 / plain.kv_bytes() as f64;
        assert!(ratio < 0.55, "int8 KV bytes ratio {ratio}");
        let image_ratio = quant.image_bytes() as f64 / plain.image_bytes() as f64;
        assert!(
            image_ratio < 0.55,
            "int8 KV image bytes ratio {image_ratio}"
        );
    }
}
