//! Prefix cache over the paged KV block pool.
//!
//! Model-free bookkeeping, tested on its own (`tachyon-testkit`); the live
//! decode path keeps its MLX caches in `tachyon-model` and does not use it yet.
//!
//! # Scope
//!
//! This module is **geometry and bookkeeping only**. It builds on
//! [`crate::cache`] and adds two indexes over shared KV prefixes:
//!
//! - [`PrefixCache`], hash-addressed by `(hash, tokens)` for callers that
//!   already hash their prompt block by block; and
//! - [`RadixCache`], a path-compressed trie keyed by token paths, with
//!   longest-prefix match and RAM/SSD tier descriptors.
//!
//! The sections below describe the hash-addressed store; see [`radix`] for
//! the radix invariant and tier rules.
//!
//! - [`PrefixCache::insert`] registers the first `n` tokens of a live
//!   [`BlockTable`] under a caller-computed prefix hash. Registration is one
//!   `retain` per block: no KV bytes are copied, no block is allocated.
//! - [`PrefixCache::fork_prefix`] hands out a [`BlockTable`] that shares the
//!   cached blocks of an exact `(hash, n)` entry. The child owns one refcount
//!   per shared block; its first write into a shared partial tail goes through
//!   [`BlockTable::ensure_writable`] (copy-on-write), so the cached prefix and
//!   every other fork stay byte-identical.
//! - [`PrefixCache::evict_lru`] / [`PrefixCache::remove`] drop the cache's
//!   refcounts. A block only returns to the free list when nothing else — a
//!   live sequence or another fork — still references it.
//!
//! # Keys and hashing
//!
//! An entry is keyed by `(hash, tokens)`: the hash of the first `tokens` token
//! ids and their count. Hash collisions with equal token counts are the only
//! aliasing risk, so a 64-bit hash is trusted; unequal token counts never
//! alias. [`hash_tokens`] chains FNV-1a over little-endian `u32` ids, and
//! [`PrefixCache::insert_chain`] registers every complete block boundary of a
//! sequence under chained hashes:
//!
//! ```text
//! h0 = seed
//! h1 = hash_tokens(h0, &tokens[0..block_tokens])
//! h2 = hash_tokens(h1, &tokens[block_tokens..2*block_tokens])
//! ...
//! ```
//!
//! so a caller that hashes its own prompt the same way finds the longest
//! cached prefix with one map lookup.
//!
//! # Accounting
//!
//! [`PrefixStats`] counts hits, misses, reused tokens, blocks saved (blocks a
//! hit shared instead of re-prefilling), and LRU evictions. Every registered
//! block is charged to the cache's `max_blocks` budget; an entry that does not
//! fit evicts least-recently-used entries first.
//!
//! # Threading
//!
//! The cache holds `Rc<RefCell<BlockPool>>` and is **not** `Send`: it lives on
//! the inference-owner thread next to [`crate::cache::BlockTable`]. Tokio never
//! touches it; it sends commands.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::rc::Rc;

use crate::cache::{BlockId, BlockPool, BlockTable, CacheError, CacheResult};

/// FNV-1a offset basis for prefix hashing.
pub const PREFIX_HASH_SEED: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a prime for prefix hashing.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Chain `tokens` into `parent` and return the new prefix hash.
///
/// Prefix hashing must be deterministic across processes: token ids are hashed
/// as little-endian `u32` bytes. Start a chain with [`PREFIX_HASH_SEED`].
pub fn hash_tokens(parent: u64, tokens: &[u32]) -> u64 {
    let mut hash = parent;
    for &token in tokens {
        for byte in token.to_le_bytes() {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(FNV_PRIME);
        }
    }
    hash
}

/// Prefix cache counters.
///
/// `hits` counts [`PrefixCache::fork_prefix`] calls that shared blocks;
/// `blocks_saved` is the number of blocks that reuse avoided prefilling or
/// allocating; `evicted_blocks` counts cache refcounts released by LRU
/// eviction (the blocks themselves may still be live in a sequence).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefixStats {
    hits: u64,
    misses: u64,
    inserts: u64,
    reused_tokens: u64,
    blocks_saved: u64,
    evictions: u64,
    evicted_blocks: u64,
}

impl PrefixStats {
    /// Successful prefix lookups.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Lookups for an absent `(hash, n)` entry.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Successfully registered prefixes (replacement included).
    pub const fn inserts(&self) -> u64 {
        self.inserts
    }

    /// Sum of `n` over hits: prompt tokens that skipped prefill.
    pub const fn reused_tokens(&self) -> u64 {
        self.reused_tokens
    }

    /// Sum of shared blocks over hits: allocations / prefill blocks avoided.
    pub const fn blocks_saved(&self) -> u64 {
        self.blocks_saved
    }

    /// Entries dropped by LRU eviction.
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Block refcounts released by LRU eviction.
    pub const fn evicted_blocks(&self) -> u64 {
        self.evicted_blocks
    }

    /// `hits / (hits + misses)`, `None` before any lookup.
    pub fn hit_rate(&self) -> Option<f64> {
        let lookups = self.hits + self.misses;
        if lookups == 0 {
            None
        } else {
            Some(self.hits as f64 / lookups as f64)
        }
    }
}

/// One cached prefix: the token count and the blocks that hold it.
pub struct PrefixEntry {
    hash: u64,
    tokens: usize,
    last_used: u64,
    table: BlockTable,
}

impl PrefixEntry {
    /// Prefix hash the entry was registered under.
    pub const fn hash(&self) -> u64 {
        self.hash
    }

    /// Tokens covered by the entry.
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// Physical blocks holding the prefix, in token order.
    pub fn blocks(&self) -> &[BlockId] {
        self.table.blocks()
    }

    /// Monotone use stamp; higher is more recent.
    pub const fn last_used(&self) -> u64 {
        self.last_used
    }
}

/// LRU heap record. Stale records are skipped on pop.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LruMark {
    last_used: u64,
    hash: u64,
    tokens: usize,
}

/// Hash-addressed cache of shared KV prefixes over one [`BlockPool`].
///
/// See the module docs. Each entry owns one refcount per block it covers, so
/// the pool's free list shrinks only when a block is first allocated and grows
/// only after the cache and every sequence/fork referencing it are gone.
pub struct PrefixCache {
    pool: Rc<RefCell<BlockPool>>,
    block_tokens: usize,
    max_blocks: usize,
    blocks_held: usize,
    entries: HashMap<(u64, usize), PrefixEntry>,
    lru: BinaryHeap<Reverse<LruMark>>,
    tick: u64,
    stats: PrefixStats,
}

impl PrefixCache {
    /// Create a cache on `pool` holding at most `cache_blocks` block refs.
    ///
    /// The cache and every source table must share the same pool; cross-pool
    /// inserts fail with [`CacheError::InvalidLayout`].
    pub fn new(pool: Rc<RefCell<BlockPool>>, cache_blocks: usize) -> CacheResult<Self> {
        if cache_blocks == 0 {
            return Err(CacheError::InvalidLayout("prefix cache_blocks = 0"));
        }
        let block_tokens = pool.borrow().block_tokens();
        Ok(Self {
            pool,
            block_tokens,
            max_blocks: cache_blocks,
            blocks_held: 0,
            entries: HashMap::new(),
            lru: BinaryHeap::new(),
            tick: 0,
            stats: PrefixStats::default(),
        })
    }

    /// Clone the pool handle (same blocks as every source table).
    pub fn pool_handle(&self) -> Rc<RefCell<BlockPool>> {
        Rc::clone(&self.pool)
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    /// Block-ref budget of the cache.
    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    /// Block refs currently charged to the cache.
    pub fn blocks_held(&self) -> usize {
        self.blocks_held
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn stats(&self) -> PrefixStats {
        self.stats
    }

    /// Lookup without touching LRU order or stats.
    ///
    /// This is the pure "hash → block list" view, e.g. for admission checks
    /// that decide whether a hit is worth taking.
    pub fn entry(&self, hash: u64, tokens: usize) -> Option<&PrefixEntry> {
        self.entries.get(&(hash, tokens))
    }

    pub fn contains(&self, hash: u64, tokens: usize) -> bool {
        self.entries.contains_key(&(hash, tokens))
    }

    /// Every registered `(hash, tokens)` key.
    pub fn keys(&self) -> impl Iterator<Item = (u64, usize)> + '_ {
        self.entries.keys().copied()
    }

    /// Register the first `tokens` tokens of `source` under `hash`.
    ///
    /// The count must not exceed the source length, and `source` must live on
    /// this cache's pool. One refcount per covered block is retained; the
    /// source's own refs are untouched. Re-registering the same `(hash,
    /// tokens)` replaces the entry. Capacity for the new entry is made by LRU
    /// eviction, and a prefix larger than the cache budget is an error.
    pub fn insert(&mut self, hash: u64, source: &BlockTable, tokens: usize) -> CacheResult<()> {
        if tokens == 0 {
            return Err(CacheError::InvalidLayout("prefix tokens = 0"));
        }
        if tokens > source.len() {
            return Err(CacheError::TokenOutOfRange {
                token: tokens,
                len: source.len(),
            });
        }
        if !Rc::ptr_eq(&source.pool_handle(), &self.pool) {
            return Err(CacheError::InvalidLayout("prefix source pool mismatch"));
        }
        let keep = tokens.div_ceil(self.block_tokens);
        if keep > self.max_blocks {
            return Err(CacheError::CapacityExceeded {
                requested: keep,
                limit: self.max_blocks,
            });
        }

        let key = (hash, tokens);
        if let Some(old) = self.entries.remove(&key) {
            self.blocks_held -= old.table.block_count();
            // Dropping the old table releases its refs.
        }
        self.evict_to_fit(keep)?;

        let table = source.fork_prefix(tokens)?;
        self.tick = self.tick.saturating_add(1);
        let last_used = self.tick;
        self.entries.insert(
            key,
            PrefixEntry {
                hash,
                tokens,
                last_used,
                table,
            },
        );
        self.lru.push(Reverse(LruMark {
            last_used,
            hash,
            tokens,
        }));
        self.blocks_held += keep;
        self.stats.inserts += 1;
        Ok(())
    }

    /// Register every complete block boundary of `source` under chained
    /// hashes starting at `seed`.
    ///
    /// `token_ids` must be the source's token ids (`len` tokens). A partial
    /// trailing block is not registered, so every key is block-aligned and
    /// [`PrefixCache::fork_prefix`] can satisfy any boundary prefix. Returns
    /// the number of boundaries registered.
    pub fn insert_chain(
        &mut self,
        source: &BlockTable,
        seed: u64,
        token_ids: &[u32],
    ) -> CacheResult<usize> {
        if token_ids.len() != source.len() {
            return Err(CacheError::InvalidLayout("prefix token ids mismatch"));
        }
        let mut hash = seed;
        let mut inserted = 0;
        for (index, chunk) in token_ids.chunks(self.block_tokens).enumerate() {
            hash = hash_tokens(hash, chunk);
            if chunk.len() < self.block_tokens {
                break;
            }
            self.insert(hash, source, (index + 1) * self.block_tokens)?;
            inserted += 1;
        }
        Ok(inserted)
    }

    /// Share the cached prefix `(hash, tokens)` with a new table.
    ///
    /// On a hit the child owns one refcount per cached block and `tokens`
    /// tokens; physical blocks are neither allocated nor copied. The caller
    /// must call [`BlockTable::ensure_writable`] before mutating a shared
    /// partial tail block. An absent nonzero key is a miss (and counts as one);
    /// a hit updates LRU order and [`PrefixStats`].
    pub fn fork_prefix(&mut self, hash: u64, tokens: usize) -> CacheResult<Option<BlockTable>> {
        if tokens == 0 {
            return Ok(None);
        }
        let key = (hash, tokens);
        let Some(entry) = self.entries.get(&key) else {
            self.stats.misses += 1;
            return Ok(None);
        };
        let child = entry.table.fork_prefix(tokens)?;
        let shared_blocks = entry.table.block_count();

        self.tick = self.tick.saturating_add(1);
        let last_used = self.tick;
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.last_used = last_used;
        }
        self.lru.push(Reverse(LruMark {
            last_used,
            hash,
            tokens,
        }));
        self.stats.hits += 1;
        self.stats.reused_tokens += tokens as u64;
        self.stats.blocks_saved += shared_blocks as u64;
        Ok(Some(child))
    }

    /// Drop one entry, releasing its refs. Returns whether it existed.
    pub fn remove(&mut self, hash: u64, tokens: usize) -> bool {
        match self.entries.remove(&(hash, tokens)) {
            Some(entry) => {
                self.blocks_held -= entry.table.block_count();
                true
            }
            None => false,
        }
    }

    /// Evict least-recently-used entries until at least `blocks` block refs
    /// are released. Returns the number of block refs released.
    ///
    /// Releasing a ref frees a physical block only if no sequence or fork
    /// still references it.
    pub fn evict_lru(&mut self, blocks: usize) -> usize {
        let mut released = 0;
        while released < blocks {
            let Some(table) = self.pop_lru_table() else {
                break;
            };
            let count = table.block_count();
            drop(table);
            released += count;
            self.stats.evictions += 1;
            self.stats.evicted_blocks += count as u64;
        }
        released
    }

    /// Drop every entry and release its refs. Stats are preserved.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.lru.clear();
        self.blocks_held = 0;
    }

    fn evict_to_fit(&mut self, extra: usize) -> CacheResult<()> {
        while self.blocks_held.saturating_add(extra) > self.max_blocks {
            let Some(table) = self.pop_lru_table() else {
                return Err(CacheError::CapacityExceeded {
                    requested: self.blocks_held.saturating_add(extra),
                    limit: self.max_blocks,
                });
            };
            let count = table.block_count();
            drop(table);
            self.stats.evictions += 1;
            self.stats.evicted_blocks += count as u64;
        }
        Ok(())
    }

    /// Pop the least-recently-used live entry. Stale heap marks are skipped.
    fn pop_lru_table(&mut self) -> Option<BlockTable> {
        loop {
            let Reverse(mark) = self.lru.pop()?;
            let key = (mark.hash, mark.tokens);
            match self.entries.get(&key) {
                Some(entry) if entry.last_used == mark.last_used => {
                    let entry = self.entries.remove(&key)?;
                    self.blocks_held -= entry.table.block_count();
                    return Some(entry.table);
                }
                _ => continue,
            }
        }
    }
}

/// Path-keyed radix trie with RAM and SSD tiers, longest-prefix match, and
/// epoch-guarded forks. See [`radix`] for the invariant.
pub mod radix;

pub use radix::{PrefixMatch, RadixCache, RadixError, RadixStats, SsdSpan, Tier};

#[cfg(test)]
mod tests;
