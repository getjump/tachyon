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
/// values plus the reference count and free list of each physical block.
#[derive(Default)]
struct KvPool {
    b: usize,
    heads: usize,
    dim: usize,
    dtype: Option<DType>,
    keys: Option<MlxArray>,
    values: Option<MlxArray>,
    /// Slab capacity in blocks (`keys.shape()[0]` when allocated).
    cap: usize,
    /// Ids below this have been handed out at least once.
    allocated: usize,
    /// Reference count per physical block; zero means free.
    refs: Vec<u32>,
    /// Physical block ids with `refs == 0`, ready to reuse.
    free: Vec<u32>,
    /// Blocks the pool should be able to hold before it has to grow (set by
    /// `reserve`, so a prefill allocates its slab once).
    cap_target: usize,
    /// Source arrays handed to [`KvCache::from_arrays`], kept alive so a
    /// mapped disk restore keeps its file mapping as long as the cache.
    keep: Vec<MlxArray>,
}

impl KvPool {
    fn new(b: usize, heads: usize, dim: usize, dtype: DType) -> Self {
        Self {
            b,
            heads,
            dim,
            dtype: Some(dtype),
            ..Self::default()
        }
    }

    fn live_blocks(&self) -> usize {
        self.allocated - self.free.len()
    }

    fn refs(&self, id: u32) -> u32 {
        self.refs.get(id as usize).copied().unwrap_or(0)
    }

    /// Make room for `target` blocks in the slab. Copies the live blocks once.
    fn grow(&mut self, target: usize) -> R<()> {
        if target <= self.cap {
            return Ok(());
        }
        let dtype = self
            .dtype
            .ok_or_else(|| Error::InvalidConfig("KV pool has no dtype".into()))?;
        let (keys, values) = match (&self.keys, &self.values) {
            (Some(k), Some(v)) => {
                let extra = target - self.cap;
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
        self.refs.resize(target, 0);
        Ok(())
    }

    /// Reserve room for `additional` new blocks on top of the live ones.
    fn reserve_additional(&mut self, additional: usize) {
        let need = self.live_blocks() + additional;
        self.cap_target = self.cap_target.max(need);
    }

    fn alloc_block(&mut self, dtype: DType) -> R<u32> {
        match self.dtype {
            None => self.dtype = Some(dtype),
            Some(d) if d == dtype => {}
            Some(d) => {
                return Err(Error::InvalidConfig(format!(
                    "KV pool dtype {d:?} cannot take {dtype:?}"
                )));
            }
        }
        if let Some(id) = self.free.pop() {
            self.refs[id as usize] = 1;
            return Ok(id);
        }
        let id = self.allocated;
        if id >= self.cap {
            let needed = self.live_blocks() + 1;
            let target = if self.cap_target > self.cap {
                self.cap_target
            } else {
                let new_len = needed * KV_BLOCK;
                let slack = (new_len / 16).min(KV_GROW_MAX);
                (new_len + slack).div_ceil(KV_BLOCK)
            };
            self.grow(target.max(id + 1))?;
        }
        if id >= self.refs.len() {
            self.refs.resize(self.cap, 0);
        }
        self.allocated = id + 1;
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
            self.free.push(id);
        }
    }

    /// Copy physical block `from` into the fresh block `to`.
    fn copy_block(&mut self, from: u32, to: u32) -> R<()> {
        let idx = MlxArray::from_bytes(&[1], DType::I32, &(from as i32).to_le_bytes())?;
        let starts = [to as i32, 0, 0, 0, 0];
        let stops = [
            to as i32 + 1,
            self.b as i32,
            self.heads as i32,
            KV_BLOCK as i32,
            self.dim as i32,
        ];
        let strides = [1, 1, 1, 1, 1];
        for slot in [&mut self.keys, &mut self.values] {
            let slab = slot
                .take()
                .ok_or_else(|| Error::InvalidConfig("KV pool has no slab".into()))?;
            let block = match slab.take(&idx, 0) {
                Ok(b) => b,
                Err(e) => {
                    *slot = Some(slab);
                    return Err(e);
                }
            };
            block.eval()?;
            match slab.slice_update_region(&block, &starts, &stops, &strides) {
                Ok(next) => *slot = Some(next),
                Err(e) => {
                    *slot = Some(slab);
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// Write `rows` (`[b, H, rows, D]`) at position `pos` of physical block
    /// `id` in both slabs.
    fn write_rows(&mut self, id: u32, pos: usize, keys: &MlxArray, values: &MlxArray) -> R<()> {
        let ks = keys.shape();
        let (b, h, s, d) = (ks[0], ks[1], ks[2], ks[3]);
        let starts = [id as i32, 0, 0, pos as i32, 0];
        let stops = [
            id as i32 + 1,
            b as i32,
            h as i32,
            (pos + s) as i32,
            d as i32,
        ];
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
}

/// `KVCache`: the appended keys/values, `[B, n_kv_heads, len, head_dim]`,
/// held in fixed-size blocks of a shared [`KvPool`], plus the indexer's cache
/// of the same layer (`CacheList` slot 1).
pub struct KvCache {
    pool: Rc<RefCell<KvPool>>,
    /// Logical block index -> physical block id.
    blocks: Vec<u32>,
    offset: usize,
    pub indexer: IndexerCache,
    /// Cached int32 block table for the paged kernel.
    table_arr: Option<MlxArray>,
}

impl Default for KvCache {
    fn default() -> Self {
        Self {
            pool: Rc::new(RefCell::new(KvPool::default())),
            blocks: Vec::new(),
            offset: 0,
            indexer: IndexerCache::default(),
            table_arr: None,
        }
    }
}

impl Drop for KvCache {
    fn drop(&mut self) {
        let mut pool = self.pool.borrow_mut();
        for id in self.blocks.drain(..) {
            pool.release_block(id);
        }
    }
}

impl KvCache {
    /// A cache that already holds `keys`/`values` (`[B, H, len, D]`).
    pub fn from_arrays(keys: MlxArray, values: MlxArray) -> Self {
        Self::from_arrays_with(keys, values, false).expect("KvCache::from_arrays")
    }

    /// [`Self::from_arrays`], optionally keeping the source arrays alive
    /// (a mapped disk restore keeps its file mapping with the cache).
    pub(crate) fn from_arrays_with(keys: MlxArray, values: MlxArray, keep: bool) -> R<Self> {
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
        let mut pool = KvPool::new(b, h, d, dtype);
        if keep {
            pool.keep.push(keys.try_clone()?);
            pool.keep.push(values.try_clone()?);
        }
        if len == 0 {
            return Ok(Self {
                pool: Rc::new(RefCell::new(pool)),
                blocks: Vec::new(),
                offset: 0,
                indexer: IndexerCache::default(),
                table_arr: None,
            });
        }
        let nblocks = len.div_ceil(KV_BLOCK);
        pool.cap_target = nblocks;
        let mut blocks = Vec::with_capacity(nblocks);
        for i in 0..nblocks {
            let id = pool.alloc_block(dtype)?;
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
        Ok(Self {
            pool: Rc::new(RefCell::new(pool)),
            blocks,
            offset: len,
            indexer: IndexerCache::default(),
            table_arr: None,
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
    /// instead of copying it on every block the sequence adds. Never shrinks
    /// and allocates no blocks here.
    pub fn reserve(&mut self, total: usize) {
        if self.is_mark() {
            return;
        }
        let target = total.div_ceil(KV_BLOCK);
        let additional = target.saturating_sub(self.blocks.len());
        self.pool.borrow_mut().reserve_additional(additional);
    }

    fn invalidate_table(&mut self) {
        self.table_arr = None;
    }

    fn table_array(&mut self) -> R<MlxArray> {
        if let Some(t) = &self.table_arr {
            return t.try_clone();
        }
        let mut bytes = Vec::with_capacity(self.blocks.len() * 4);
        for &id in &self.blocks {
            bytes.extend_from_slice(&(id as i32).to_le_bytes());
        }
        let t = MlxArray::from_bytes(&[self.blocks.len()], DType::I32, &bytes)?;
        self.table_arr = Some(t.try_clone()?);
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
    pub(crate) fn append_paged(&mut self, k: &MlxArray, v: &MlxArray) -> R<()> {
        if self.is_mark() {
            return Err(Error::InvalidConfig(
                "KV append to a rollback mark: roll a live cache back to it instead".into(),
            ));
        }
        let (b, h, s, d) = self.check_shape(k, v)?;
        if s == 0 {
            return Ok(());
        }
        let dtype = dtype_of(k).expect("checked");
        {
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
                if lb >= self.blocks.len() {
                    let id = pool.alloc_block(dtype)?;
                    self.blocks.push(id);
                    changed = true;
                } else {
                    let id = self.blocks[lb];
                    if pool.refs(id) > 1 {
                        let new_id = pool.alloc_block(dtype)?;
                        pool.copy_block(id, new_id)?;
                        pool.release_block(id);
                        self.blocks[lb] = new_id;
                        changed = true;
                    }
                }
                let id = self.blocks[lb];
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
                pool.write_rows(id, pos, &kpart, &vpart)?;
                written += chunk;
            }
            self.offset += s;
            drop(pool);
            if changed {
                self.invalidate_table();
            }
        }
        Ok(())
    }

    /// `update_and_fetch`: store `k`/`v` after the cached positions and return
    /// contiguous views over all of them. The gather is for prefill and
    /// multi-row verification; decode reads the block table through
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
                parts.push(slab.slice(
                    &[id as i32, 0, 0, 0, 0],
                    &[id as i32 + 1, b as i32, h as i32, used as i32, d as i32],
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

    /// One-position dense decode attention over this cache's block table.
    /// Falls back to MLX SDPA over gathered views when the geometry or device
    /// has no paged kernel.
    pub(crate) fn dense_decode_attention(&mut self, q: &MlxArray, scale: f32) -> R<MlxArray> {
        if self.offset == 0 {
            return Err(Error::InvalidConfig(
                "decode attention with an empty KV cache".into(),
            ));
        }
        let table = self.table_array()?;
        let paged = {
            let pool = self.pool.borrow();
            match (&pool.keys, &pool.values) {
                (Some(k), Some(v)) => paged::dense_decode(q, k, v, &table, self.offset, scale)?,
                _ => None,
            }
        };
        if let Some(out) = paged {
            return Ok(out);
        }
        let (keys, values) = self
            .views()?
            .ok_or_else(|| Error::InvalidConfig("empty KV cache".into()))?;
        q.scaled_dot_product_attention(&keys, &values, scale, None, "")
    }

    /// One-position sparse decode attention (QSA selection): gather only the
    /// picked rows from the block table, then SDPA over them.
    pub(crate) fn sparse_decode_attention(
        &mut self,
        q: &MlxArray,
        sel: &super::qsa::Selection,
        scale: f32,
    ) -> R<MlxArray> {
        if self.offset == 0 {
            return Err(Error::InvalidConfig(
                "decode attention with an empty KV cache".into(),
            ));
        }
        let table = self.table_array()?;
        let b = q.shape()[0];
        let picks = sel.tok.shape()[2];
        let own = sel
            .tok
            .slice(&[0, 0, 0], &[b as i32, 1, picks as i32], &[1, 1, 1])?;
        let gathered = {
            let pool = self.pool.borrow();
            match (&pool.keys, &pool.values) {
                (Some(k), Some(v)) => paged::gather_paged(k, v, &table, self.offset, &own)?,
                _ => None,
            }
        };
        let (k, v) = match gathered {
            Some(kv) => kv,
            None => {
                let (keys, values) = self
                    .views()?
                    .ok_or_else(|| Error::InvalidConfig("empty KV cache".into()))?;
                return super::qsa::sparse_decode(q, &keys, &values, sel, scale);
            }
        };
        let mask = reshape(&sel.valid, &[b, 1, 1, picks])?;
        q.scaled_dot_product_attention(&k, &v, scale, Some(&mask), "")
    }

    /// Empty the keys and values and return contiguous views over what they
    /// held; the indexer cache stays.
    pub fn take_views(&mut self) -> R<Option<(MlxArray, MlxArray)>> {
        let views = self.views()?;
        {
            let mut pool = self.pool.borrow_mut();
            for id in self.blocks.drain(..) {
                pool.release_block(id);
            }
        }
        self.offset = 0;
        self.table_arr = None;
        self.pool = Rc::new(RefCell::new(KvPool::default()));
        Ok(views)
    }

    /// Drop every position from `len` on; extra blocks are released.
    pub fn truncate(&mut self, len: usize) {
        let keep = len.min(self.offset);
        let keep_blocks = keep.div_ceil(KV_BLOCK);
        let mut pool = self.pool.borrow_mut();
        while self.blocks.len() > keep_blocks {
            let id = self.blocks.pop().expect("block");
            pool.release_block(id);
        }
        drop(pool);
        if self.blocks.len() < self.blocks.capacity() || keep != self.offset {
            self.invalidate_table();
        }
        self.offset = keep;
    }

    /// A rollback mark: the length and the indexer cache, without the block
    /// table. Holding a mark does not keep the blocks shared, so the live
    /// cache keeps appending in place; [`Self::rollback`] restores it. A mark
    /// is not a cache: appending to one is an error.
    pub fn mark(&self) -> R<Self> {
        Ok(Self::mark_at(self.offset, self.indexer.try_clone()?))
    }

    /// The mark of this cache's lineage at `offset` positions.
    pub fn mark_at(offset: usize, indexer: IndexerCache) -> Self {
        Self {
            pool: Rc::new(RefCell::new(KvPool::default())),
            blocks: Vec::new(),
            offset,
            indexer,
            table_arr: None,
        }
    }

    /// The live arrays (slab keys/values, indexer cache), for an eval.
    pub fn arrays(&self) -> Vec<MlxArray> {
        let pool = self.pool.borrow();
        let mut out: Vec<MlxArray> = [pool.keys.as_ref(), pool.values.as_ref()]
            .into_iter()
            .flatten()
            .cloned()
            .collect();
        out.extend(self.indexer.arrays().into_iter().cloned());
        out
    }

    /// Logical KV bytes this cache's block table references (keys and
    /// values, a full block per logical block).
    pub(crate) fn kv_bytes(&self) -> usize {
        let pool = self.pool.borrow();
        let item = pool.dtype.map_or(2, |d| d.bytes());
        self.blocks.len() * KV_BLOCK * pool.b * pool.heads * pool.dim * item * 2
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
        self.truncate(to.offset);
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
            table_arr: None,
        })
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
        let layer_type = cfg.layer_types.get(index).copied();
        Self {
            kv: (layer_type == Some(LayerType::FullAttention)).then(KvCache::default),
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
        Self {
            layers: span.map(|i| LayerCache::new(cfg, i)).collect(),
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
    /// arrays are shared; attention buffers with slack are copied to exact
    /// size ([`KvCache::try_clone`]).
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

    /// Logical bytes the cache references (KV block tables, indexer, GDN and
    /// PLE states). Shared blocks are counted once per cache that references
    /// them.
    pub fn bytes(&self) -> usize {
        let mut total = 0usize;
        for layer in &self.layers {
            if let Some(kv) = &layer.kv {
                total += kv.kv_bytes();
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
        a.truncate(256);
        b.truncate(256);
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

    /// The paged decode kernel has MLX SDPA's bits across the single-pass and
    /// two-pass dispatch boundaries and a non-contiguous block table.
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
}
