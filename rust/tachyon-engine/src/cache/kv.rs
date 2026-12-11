//! Paged KV block table: refcounts, copy-on-write, fork for prefix reuse.
//!
//! # Physical shape
//!
//! Metadata only; no MLX arrays exist here. The slabs it describes:
//!
//! ```text
//! k_slab: [max_blocks, layers, kv_heads, block_tokens, head_dim]
//! v_slab: [max_blocks, layers, kv_heads, block_tokens, head_dim]
//! ```
//!
//! `layers` counts KV-bearing full-attention layers only. A [`BlockId`]'s
//! `index()` is the first axis of both slabs; `epoch()` distinguishes reused
//! slots, so a stale id is rejected instead of silently addressing another
//! sequence's block.
//!
//! A sequence holds `Vec<BlockId>` in token order. Token `t` lives at
//! `blocks[t / block_tokens]`, offset `t % block_tokens` (see
//! [`BlockTable::slot`]). Attention gathers the ids of
//! [`BlockTable::view`] and masks the last block to `len % block_tokens`.
//!
//! Ownership:
//! - a fresh [`BlockTable`] owns one refcount per block;
//! - `fork()` / `fork_prefix(n)` add one refcount per shared block, so prefix
//!   reuse is O(blocks) and never copies KV data;
//! - `rollback(n)` drops refs to blocks fully past the new length;
//! - [`BlockTable::ensure_writable`] allocates a new block and releases the
//!   shared one when the block being written has `ref_count() > 1`; the caller
//!   then memcpys `layout.bytes_per_block()` from `from` to `to`.
//!
//! The pool is shared through `Rc<RefCell<_>>`: tables live on the single
//! inference-owner thread (the same thread that owns `MlxStream`), so there is
//! no locking and no cross-task array movement.

use std::cell::RefCell;
use std::fmt;
use std::ops::Range;
use std::rc::Rc;

use super::error::{CacheError, CacheResult};
use super::layout::KvLayout;

/// Stable physical block identity: slab slot plus reuse epoch.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockId {
    index: u32,
    epoch: u32,
}

impl BlockId {
    /// Slot index: first axis of the K/V slabs.
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Reuse epoch: a slot's epoch changes on every allocation.
    pub const fn epoch(self) -> u32 {
        self.epoch
    }

    /// `(epoch << 32) | index`, for hashing and prefix-cache keys.
    pub const fn raw(self) -> u64 {
        ((self.epoch as u64) << 32) | self.index as u64
    }
}

impl fmt::Debug for BlockId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BlockId({}:{})", self.index, self.epoch)
    }
}

/// One physical KV block: identity plus refcount.
///
/// Copy-on-write allocates a fresh `KvBlock` and releases the shared one; the
/// snapshot returned by [`BlockPool::block`] is how an allocator observes a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvBlock {
    id: BlockId,
    refs: u32,
}

impl KvBlock {
    pub const fn id(self) -> BlockId {
        self.id
    }

    pub const fn ref_count(self) -> u32 {
        self.refs
    }

    pub const fn is_live(self) -> bool {
        self.refs > 0
    }
}

/// Preallocated pool of physical KV blocks.
///
/// Slots are allocated once in [`BlockPool::new`]; `alloc` pops a free slot,
/// `release` returns it. No `Vec` grows after construction.
pub struct BlockPool {
    block_tokens: usize,
    block_bytes: usize,
    reserved_bytes: usize,
    slots: Vec<KvBlock>,
    free: Vec<u32>,
}

impl BlockPool {
    /// Create `max_blocks` slots sized for one [`KvLayout`] block.
    pub fn new(layout: &KvLayout, max_blocks: usize) -> CacheResult<Self> {
        if max_blocks == 0 {
            return Err(CacheError::InvalidLayout("max_blocks = 0"));
        }
        if max_blocks > u32::MAX as usize {
            return Err(CacheError::InvalidLayout("max_blocks > u32::MAX"));
        }
        let block_bytes = layout.bytes_per_block()?;
        let reserved_bytes = block_bytes
            .checked_mul(max_blocks)
            .ok_or(CacheError::ArithmeticOverflow("kv pool bytes"))?;

        let mut slots = Vec::new();
        slots
            .try_reserve_exact(max_blocks)
            .map_err(|_| CacheError::AllocationFailed {
                bytes: reserved_bytes,
            })?;
        for i in 0..max_blocks {
            slots.push(KvBlock {
                refs: 0,
                id: BlockId {
                    index: i as u32,
                    epoch: 0,
                },
            });
        }

        let mut free = Vec::new();
        free.try_reserve_exact(max_blocks)
            .map_err(|_| CacheError::AllocationFailed {
                bytes: max_blocks.saturating_mul(4),
            })?;
        for i in (0..max_blocks).rev() {
            free.push(i as u32);
        }

        Ok(Self {
            block_tokens: layout.block_tokens,
            block_bytes,
            reserved_bytes,
            slots,
            free,
        })
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Bytes of one physical block (K + V, all KV layers).
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Bytes reserved by the whole slab; constant for the pool's life.
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes
    }

    pub fn capacity_blocks(&self) -> usize {
        self.slots.len()
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub fn in_use_blocks(&self) -> usize {
        self.slots.len() - self.free.len()
    }

    /// Allocate one block with refcount 1.
    pub fn alloc(&mut self) -> CacheResult<BlockId> {
        let index = self
            .free
            .pop()
            .ok_or(CacheError::OutOfBlocks { free: 0, needed: 1 })?;
        let slot = &mut self.slots[index as usize];
        let epoch = slot
            .id
            .epoch
            .checked_add(1)
            .ok_or(CacheError::ArithmeticOverflow("block epoch"))?;
        slot.id = BlockId { index, epoch };
        slot.refs = 1;
        Ok(slot.id)
    }

    /// Add one reference to a live block.
    pub fn retain(&mut self, id: BlockId) -> CacheResult<u32> {
        let index = self.validate(id)?;
        let slot = &mut self.slots[index];
        slot.refs = slot
            .refs
            .checked_add(1)
            .ok_or(CacheError::ArithmeticOverflow("block refcount"))?;
        Ok(slot.refs)
    }

    /// Drop one reference; the slot returns to the free list at zero.
    pub fn release(&mut self, id: BlockId) -> CacheResult<u32> {
        let index = self.validate(id)?;
        let slot = &mut self.slots[index];
        slot.refs -= 1;
        if slot.refs == 0 {
            self.free.push(id.index);
        }
        Ok(slot.refs)
    }

    /// Current refcount of a live block. Stale ids error.
    pub fn ref_count(&self, id: BlockId) -> CacheResult<u32> {
        Ok(self.block(id)?.refs)
    }

    /// Snapshot of a live block's identity and refcount. Stale ids error.
    pub fn block(&self, id: BlockId) -> CacheResult<KvBlock> {
        let index = self.validate(id)?;
        Ok(self.slots[index])
    }

    fn validate(&self, id: BlockId) -> CacheResult<usize> {
        let index = id.index as usize;
        match self.slots.get(index) {
            Some(slot) if slot.id == id && slot.refs > 0 => Ok(index),
            _ => Err(CacheError::StaleBlock {
                index: id.index,
                epoch: id.epoch,
            }),
        }
    }
}

/// Result of [`BlockTable::ensure_writable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoW {
    /// Refcount was 1: write in place.
    Exclusive,
    /// Block was copied; memcpy `block_bytes` from `from` to `to` first.
    Copied { from: BlockId, to: BlockId },
}

/// Physical write position of one token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub block: BlockId,
    /// Token offset inside the block, `0..block_tokens`.
    pub offset: usize,
}

/// Block table of one sequence.
pub struct BlockTable {
    pool: Rc<RefCell<BlockPool>>,
    blocks: Vec<BlockId>,
    tokens: usize,
    capacity_tokens: usize,
    block_tokens: usize,
}

impl BlockTable {
    /// Create a table with a fresh pool sized for `capacity_tokens`.
    ///
    /// The block vector and the pool are both preallocated: appends inside
    /// `capacity_tokens` never reallocate.
    pub fn new(layout: &KvLayout, capacity_tokens: usize) -> CacheResult<Self> {
        if capacity_tokens == 0 {
            return Err(CacheError::InvalidLayout("capacity_tokens = 0"));
        }
        let max_blocks = layout.blocks_for_tokens(capacity_tokens)?;
        let pool = Rc::new(RefCell::new(BlockPool::new(layout, max_blocks)?));
        Self::from_pool(pool, capacity_tokens)
    }

    /// Create a table on an existing pool (prefix cache / admission sharing).
    pub fn from_pool(pool: Rc<RefCell<BlockPool>>, capacity_tokens: usize) -> CacheResult<Self> {
        if capacity_tokens == 0 {
            return Err(CacheError::InvalidLayout("capacity_tokens = 0"));
        }
        let block_tokens = pool.borrow().block_tokens();
        let max_blocks = capacity_tokens.div_ceil(block_tokens);
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(max_blocks)
            .map_err(|_| CacheError::AllocationFailed {
                bytes: max_blocks.saturating_mul(std::mem::size_of::<BlockId>()),
            })?;
        Ok(Self {
            pool,
            blocks,
            tokens: 0,
            capacity_tokens,
            block_tokens,
        })
    }

    /// Clone the pool handle for building another table on the same blocks.
    pub fn pool_handle(&self) -> Rc<RefCell<BlockPool>> {
        Rc::clone(&self.pool)
    }

    pub fn len(&self) -> usize {
        self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }

    pub fn capacity_tokens(&self) -> usize {
        self.capacity_tokens
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn blocks(&self) -> &[BlockId] {
        &self.blocks
    }

    /// Block vector capacity. Stays constant for the table's life; the
    /// zero-reallocation test asserts this across an 8k-token fill.
    pub fn blocks_capacity(&self) -> usize {
        self.blocks.capacity()
    }

    pub fn free_blocks(&self) -> usize {
        self.pool.borrow().free_blocks()
    }

    pub fn reserved_bytes(&self) -> usize {
        self.pool.borrow().reserved_bytes()
    }

    /// Grow the sequence by `tokens` and allocate the blocks it needs.
    ///
    /// Returns the number of newly allocated blocks. Zero-token appends are a
    /// no-op. Exceeding `capacity_tokens` or the pool's free blocks is an
    /// error; on a partial pool failure already-allocated blocks are released.
    ///
    /// This only updates metadata. Before writing into the last, partially
    /// filled block of a forked sequence, call
    /// [`BlockTable::ensure_writable`] (or copy on write if a full `fork()`
    /// shares that block): otherwise two tables would write the same slots.
    pub fn append(&mut self, tokens: usize) -> CacheResult<usize> {
        if tokens == 0 {
            return Ok(0);
        }
        let new_len = self
            .tokens
            .checked_add(tokens)
            .ok_or(CacheError::ArithmeticOverflow("sequence length"))?;
        if new_len > self.capacity_tokens {
            return Err(CacheError::CapacityExceeded {
                requested: new_len,
                limit: self.capacity_tokens,
            });
        }
        let needed = new_len.div_ceil(self.block_tokens);
        let alloc = needed - self.blocks.len();
        if alloc == 0 {
            self.tokens = new_len;
            return Ok(0);
        }

        let mut pool = self.pool.borrow_mut();
        if pool.free_blocks() < alloc {
            return Err(CacheError::OutOfBlocks {
                free: pool.free_blocks(),
                needed: alloc,
            });
        }
        let mut pushed = 0;
        for _ in 0..alloc {
            match pool.alloc() {
                Ok(id) => {
                    self.blocks.push(id);
                    pushed += 1;
                }
                Err(e) => {
                    for _ in 0..pushed {
                        if let Some(id) = self.blocks.pop() {
                            let _ = pool.release(id);
                        }
                    }
                    return Err(e);
                }
            }
        }
        self.tokens = new_len;
        Ok(alloc)
    }

    /// Drop `n` trailing tokens, releasing blocks fully past the new length.
    ///
    /// The partially filled block at the boundary is kept; its now-unused tail
    /// is overwritten by the next append. Returns the number of released
    /// blocks.
    pub fn rollback(&mut self, n: usize) -> CacheResult<usize> {
        if n > self.tokens {
            return Err(CacheError::RollbackUnderflow {
                requested: n,
                len: self.tokens,
            });
        }
        let new_len = self.tokens - n;
        let keep = new_len.div_ceil(self.block_tokens);
        let released = self.blocks.len() - keep;
        if released > 0 {
            let mut pool = self.pool.borrow_mut();
            for _ in 0..released {
                if let Some(id) = self.blocks.pop() {
                    let _ = pool.release(id);
                }
            }
        }
        self.tokens = new_len;
        Ok(released)
    }

    /// Read-only view of a token range.
    ///
    /// The view borrows the tables' block ids: no allocation, no refcount
    /// change. Attention kernels can take `block_ids()` plus `len()` and the
    /// first/last block token counts for masking.
    pub fn view(&self, range: Range<usize>) -> CacheResult<BlockView<'_>> {
        let start = range.start;
        let end = range.end;
        if start > end || end > self.tokens {
            return Err(CacheError::InvalidRange {
                start,
                end,
                len: self.tokens,
            });
        }
        if start == end {
            return Ok(BlockView {
                ids: &[],
                start_token: start,
                len: 0,
                first_offset: 0,
                block_tokens: self.block_tokens,
            });
        }
        let first = start / self.block_tokens;
        let last = (end - 1) / self.block_tokens;
        Ok(BlockView {
            ids: &self.blocks[first..=last],
            start_token: start,
            len: end - start,
            first_offset: start % self.block_tokens,
            block_tokens: self.block_tokens,
        })
    }

    /// Physical position of `token`; `token` must already be in the sequence.
    pub fn slot(&self, token: usize) -> CacheResult<Slot> {
        if token >= self.tokens {
            return Err(CacheError::TokenOutOfRange {
                token,
                len: self.tokens,
            });
        }
        Ok(Slot {
            block: self.blocks[token / self.block_tokens],
            offset: token % self.block_tokens,
        })
    }

    /// Physical block holding `token`.
    pub fn block_at(&self, token: usize) -> CacheResult<BlockId> {
        Ok(self.slot(token)?.block)
    }

    /// Make the block holding `token` safe to overwrite.
    ///
    /// If the block is shared (refcount > 1), a fresh block is allocated and
    /// the shared reference released; the caller must copy `block_bytes` from
    /// `from` to `to` before writing. The new block has refcount 1.
    pub fn ensure_writable(&mut self, token: usize) -> CacheResult<CoW> {
        let idx = {
            if token >= self.tokens {
                return Err(CacheError::TokenOutOfRange {
                    token,
                    len: self.tokens,
                });
            }
            token / self.block_tokens
        };
        let old = self.blocks[idx];
        let mut pool = self.pool.borrow_mut();
        if pool.ref_count(old)? == 1 {
            return Ok(CoW::Exclusive);
        }
        let new = pool.alloc()?;
        pool.release(old)?;
        self.blocks[idx] = new;
        Ok(CoW::Copied { from: old, to: new })
    }

    /// Share every block with a new table (prefix reuse / parallel decode).
    ///
    /// O(blocks) refcount bumps; no KV copy. Each shared block's refcount
    /// increases by one.
    pub fn fork(&self) -> CacheResult<Self> {
        self.fork_inner(self.tokens)
    }

    /// Fork only the first `tokens` tokens, sharing the blocks they cover.
    ///
    /// This is the prefix-cache entry point: tokens after the prefix are not
    /// retained, and a later append copies on write if it extends the shared
    /// tail block.
    pub fn fork_prefix(&self, tokens: usize) -> CacheResult<Self> {
        if tokens > self.tokens {
            return Err(CacheError::TokenOutOfRange {
                token: tokens,
                len: self.tokens,
            });
        }
        self.fork_inner(tokens)
    }

    fn fork_inner(&self, tokens: usize) -> CacheResult<Self> {
        let keep = tokens.div_ceil(self.block_tokens);
        let mut child = Self::from_pool(Rc::clone(&self.pool), self.capacity_tokens)?;
        let mut pool = self.pool.borrow_mut();
        for &id in &self.blocks[..keep] {
            pool.retain(id)?;
            child.blocks.push(id);
        }
        child.tokens = tokens;
        // `child` drops (and releases every retained ref) on the ? path.
        Ok(child)
    }

    /// Release every block and reset the sequence.
    pub fn reset(&mut self) {
        let mut pool = self.pool.borrow_mut();
        for id in self.blocks.drain(..) {
            let _ = pool.release(id);
        }
        self.tokens = 0;
    }
}

impl Drop for BlockTable {
    fn drop(&mut self) {
        if self.blocks.is_empty() {
            return;
        }
        if let Ok(mut pool) = self.pool.try_borrow_mut() {
            for id in self.blocks.drain(..) {
                let _ = pool.release(id);
            }
        }
    }
}

/// Read-only token range over a block table.
#[derive(Clone, Copy, Debug)]
pub struct BlockView<'a> {
    ids: &'a [BlockId],
    start_token: usize,
    len: usize,
    first_offset: usize,
    block_tokens: usize,
}

impl<'a> BlockView<'a> {
    /// Physical block ids covering the view, in token order.
    pub fn block_ids(&self) -> &'a [BlockId] {
        self.ids
    }

    pub fn num_blocks(&self) -> usize {
        self.ids.len()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn start_token(&self) -> usize {
        self.start_token
    }

    pub fn end_token(&self) -> usize {
        self.start_token + self.len
    }

    /// Tokens skipped in the first block (`start_token % block_tokens`).
    pub fn first_offset(&self) -> usize {
        self.first_offset
    }

    /// Tokens of this view stored in the first block.
    pub fn first_block_tokens(&self) -> usize {
        self.len.min(self.block_tokens - self.first_offset)
    }

    /// Tokens of this view stored in the last block (0 for an empty view).
    pub fn last_block_tokens(&self) -> usize {
        if self.len == 0 {
            0
        } else {
            (self.first_offset + self.len - 1) % self.block_tokens + 1
        }
    }
}
