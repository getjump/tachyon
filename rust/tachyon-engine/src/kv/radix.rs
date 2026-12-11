//! Radix (path-compressed trie) prefix cache with RAM and SSD tiers.
//!
//! # Scope
//!
//! Geometry and bookkeeping only. This module adds a second index next to
//! [`super::PrefixCache`]: the cache is keyed by **token paths**, not by
//! caller-computed hashes, so it can answer "what is the longest cached
//! prefix of this prompt" without hashing every block boundary. It never
//! copies KV bytes and performs no IO.
//!
//! - A [`RadixCache::insert`] registers the first `n` tokens of a live
//!   [`BlockTable`] under the exact token path `path[..n]`, splitting edges
//!   as needed. Registration is one `retain` per block: no allocation.
//! - [`RadixCache::match_prefix`] walks the trie once and returns the deepest
//!   payload that is a prefix of the query.
//! - [`RadixCache::fork_prefix`] shares the matched RAM blocks with a new
//!   table; the child's first write into a shared partial tail goes through
//!   [`BlockTable::ensure_writable`] (copy-on-write).
//! - [`RadixCache::insert_ssd`] registers an [`SsdSpan`] descriptor for a
//!   cold prefix. A demoted prefix keeps its span; blocks are released.
//!   Promotion re-attaches RAM blocks from a caller-supplied source table.
//!
//! # Tiers
//!
//! A payload is either:
//!
//! - [`Tier::Ram`]: a forked [`BlockTable`] holding block refcounts, charged
//!   to `max_ram_blocks`; or
//! - [`Tier::Ssd`]: an [`SsdSpan`] (`offset`, `bytes`) descriptor, charged to
//!   `max_ssd_bytes`. No block refs are held. This module does not read or
//!   write the device; the descriptor is the contract the IO layer fills.
//!
//! Eviction is per tier: RAM eviction returns block refs to the pool, SSD
//! eviction drops descriptors. [`RadixCache::evict_lru_entries`] drains RAM
//! before SSD: RAM is the scarce resource and SSD spans are cheap restorable
//! metadata.
//!
//! # Radix invariant
//!
//! For every live node (checked by [`RadixCache::check_invariants`]):
//!
//! 1. every non-root node has a non-empty edge label (`tokens`), exactly one
//!    parent, and `depth == parent.depth + tokens.len()`; the parent's child
//!    map is keyed by the label's first token;
//! 2. a node carries at most one payload, and the payload sits exactly at the
//!    node whose root path equals the cached token path;
//! 3. a node without payload has at least two children (path compression:
//!    unary and leaf payload-less nodes are merged or pruned);
//! 4. `ram_blocks_held` equals the sum over RAM payloads of
//!    `ceil(tokens / block_tokens)` and every such block is live in the pool;
//! 5. `ssd_bytes_held` equals the sum of SSD span bytes;
//! 6. [`RadixCache::match_prefix`] returns the deepest payload whose path is
//!    a prefix of the query — the longest-prefix match.
//!
//! # Epochs
//!
//! Every install (insert, promotion, demotion) gets a fresh monotone epoch.
//! [`RadixCache::match_prefix`] reports it; [`RadixCache::fork_prefix_checked`]
//! rejects a caller holding a stale epoch instead of silently handing out a
//! different generation's blocks. Removing an entry and re-registering the
//! same path therefore invalidates old handles.
//!
//! # Threading
//!
//! Like [`super::PrefixCache`], the cache holds `Rc<RefCell<BlockPool>>` and is
//! **not** `Send`: it lives on the inference-owner thread, next to the tables
//! it shares blocks with.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;
use std::rc::Rc;

use crate::cache::{BlockId, BlockPool, BlockTable, CacheError, CacheResult};

/// Storage tier of a cached prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// Resident: block refs held in the pool.
    Ram,
    /// Cold descriptor: span on the SSD tier, no block refs held.
    Ssd,
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Tier::Ram => f.write_str("ram"),
            Tier::Ssd => f.write_str("ssd"),
        }
    }
}

/// SSD-tier descriptor for one cached prefix: byte span and length.
///
/// The cache never reads or writes the device; the offset is opaque to it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SsdSpan {
    offset: u64,
    bytes: u64,
}

impl SsdSpan {
    /// A span at `offset` covering `bytes` bytes.
    pub const fn new(offset: u64, bytes: u64) -> Self {
        Self { offset, bytes }
    }

    pub const fn offset(self) -> u64 {
        self.offset
    }

    pub const fn bytes(self) -> u64 {
        self.bytes
    }
}

/// Errors specific to the radix prefix cache.
///
/// Budget and bounds failures stay [`CacheError`]; this type adds generation
/// and tier mismatches, which only a path-keyed store can detect.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RadixError {
    /// The caller's expected payload epoch is not the live one.
    StaleEpoch { expected: u64, actual: u64 },
    /// The longest match lives on the SSD tier; promote it before forking.
    NotResident { tokens: usize, epoch: u64 },
    /// No payload exists at exactly this path.
    Missing { tokens: usize },
    /// The exact payload is on the wrong tier for this operation.
    WrongTier { expected: Tier, actual: Tier },
    /// A cache-layer error (capacity, pool, bounds).
    Cache(CacheError),
}

impl From<CacheError> for RadixError {
    fn from(err: CacheError) -> Self {
        Self::Cache(err)
    }
}

impl fmt::Display for RadixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RadixError::StaleEpoch { expected, actual } => {
                write!(f, "stale prefix epoch: expected {expected}, live {actual}")
            }
            RadixError::NotResident { tokens, epoch } => {
                write!(
                    f,
                    "prefix of {tokens} tokens (epoch {epoch}) is on the SSD tier"
                )
            }
            RadixError::Missing { tokens } => write!(f, "no radix payload at {tokens} tokens"),
            RadixError::WrongTier { expected, actual } => {
                write!(f, "radix payload tier {actual}, expected {expected}")
            }
            RadixError::Cache(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for RadixError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            RadixError::Cache(err) => Some(err),
            _ => None,
        }
    }
}

/// Longest-prefix match snapshot.
///
/// Valid until the next mutation of the cache; pair it with its [`epoch`] and
/// [`RadixCache::fork_prefix_checked`] to guard against staleness. Use
/// [`RadixCache::blocks`] / [`RadixCache::span`] for the payload descriptor.
///
/// [`epoch`]: PrefixMatch::epoch
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefixMatch {
    node: usize,
    tokens: usize,
    epoch: u64,
    tier: Tier,
}

impl PrefixMatch {
    /// Cached prefix length in tokens.
    pub const fn tokens(&self) -> usize {
        self.tokens
    }

    /// Payload generation; see [`RadixCache::fork_prefix_checked`].
    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Storage tier of the matched payload.
    pub const fn tier(&self) -> Tier {
        self.tier
    }
}

/// One cached payload: blocks on RAM or a span on SSD.
struct Payload {
    tier: Tier,
    epoch: u64,
    last_used: u64,
    table: Option<BlockTable>,
    span: Option<SsdSpan>,
}

impl Payload {
    fn ram(table: BlockTable) -> Self {
        Self {
            tier: Tier::Ram,
            epoch: 0,
            last_used: 0,
            table: Some(table),
            span: None,
        }
    }

    fn ssd(span: SsdSpan) -> Self {
        Self {
            tier: Tier::Ssd,
            epoch: 0,
            last_used: 0,
            table: None,
            span: Some(span),
        }
    }

    fn blocks(&self) -> usize {
        self.table.as_ref().map_or(0, BlockTable::block_count)
    }

    fn bytes(&self) -> usize {
        self.span.map_or(0, |span| span.bytes as usize)
    }
}

/// One radix node: edge label from the parent plus an optional payload.
struct Node {
    parent: Option<usize>,
    children: BTreeMap<u32, usize>,
    /// Edge label from the parent; empty only at the root.
    tokens: Vec<u32>,
    /// Token depth of this node's end.
    depth: usize,
    payload: Option<Payload>,
}

impl Node {
    fn root() -> Self {
        Self {
            parent: None,
            children: BTreeMap::new(),
            tokens: Vec::new(),
            depth: 0,
            payload: None,
        }
    }
}

/// LRU heap record; versioned by payload epoch.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LruMark {
    last_used: u64,
    node: usize,
    epoch: u64,
}

/// Radix cache counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RadixStats {
    lookups: u64,
    hits: u64,
    ram_hits: u64,
    ssd_hits: u64,
    misses: u64,
    inserts: u64,
    ssd_inserts: u64,
    promotions: u64,
    demotions: u64,
    forks: u64,
    reused_tokens: u64,
    blocks_saved: u64,
    splits: u64,
    stale_epochs: u64,
    evictions: u64,
    evicted_blocks: u64,
    evicted_ssd_bytes: u64,
}

impl RadixStats {
    /// Explicit `lookup` / `fork_prefix` calls.
    pub const fn lookups(&self) -> u64 {
        self.lookups
    }

    /// Lookups that matched a payload on either tier.
    pub const fn hits(&self) -> u64 {
        self.hits
    }

    /// Hits whose payload was RAM-resident.
    pub const fn ram_hits(&self) -> u64 {
        self.ram_hits
    }

    /// Hits whose payload was an SSD descriptor.
    pub const fn ssd_hits(&self) -> u64 {
        self.ssd_hits
    }

    /// Lookups with no payload prefix.
    pub const fn misses(&self) -> u64 {
        self.misses
    }

    /// Successful RAM registrations (replacement included).
    pub const fn inserts(&self) -> u64 {
        self.inserts
    }

    /// Successful SSD descriptor registrations.
    pub const fn ssd_inserts(&self) -> u64 {
        self.ssd_inserts
    }

    /// SSD → RAM promotions.
    pub const fn promotions(&self) -> u64 {
        self.promotions
    }

    /// RAM → SSD demotions.
    pub const fn demotions(&self) -> u64 {
        self.demotions
    }

    /// Forked tables handed out from RAM entries.
    pub const fn forks(&self) -> u64 {
        self.forks
    }

    /// Prompt tokens skipped on forks.
    pub const fn reused_tokens(&self) -> u64 {
        self.reused_tokens
    }

    /// Blocks shared on forks (allocations / prefill avoided).
    pub const fn blocks_saved(&self) -> u64 {
        self.blocks_saved
    }

    /// Edge splits during insertion.
    pub const fn splits(&self) -> u64 {
        self.splits
    }

    /// Checked operations rejected for a stale epoch.
    pub const fn stale_epochs(&self) -> u64 {
        self.stale_epochs
    }

    /// Payloads dropped by eviction.
    pub const fn evictions(&self) -> u64 {
        self.evictions
    }

    /// Block refs released by RAM eviction.
    pub const fn evicted_blocks(&self) -> u64 {
        self.evicted_blocks
    }

    /// Descriptor bytes released by SSD eviction.
    pub const fn evicted_ssd_bytes(&self) -> u64 {
        self.evicted_ssd_bytes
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

/// Path-keyed prefix cache with RAM and SSD tiers over one [`BlockPool`].
///
/// See the module docs for the radix invariant and the tier contract.
pub struct RadixCache {
    pool: Rc<RefCell<BlockPool>>,
    block_tokens: usize,
    max_ram_blocks: usize,
    max_ssd_bytes: usize,
    ram_blocks_held: usize,
    ssd_bytes_held: usize,
    nodes: Vec<Node>,
    free_nodes: Vec<usize>,
    lru_ram: BinaryHeap<Reverse<LruMark>>,
    lru_ssd: BinaryHeap<Reverse<LruMark>>,
    payload_count: usize,
    tick: u64,
    next_epoch: u64,
    stats: RadixStats,
}

const ROOT: usize = 0;

impl RadixCache {
    /// Create a radix cache on `pool` with a RAM block budget and an SSD byte
    /// budget.
    ///
    /// `max_ram_blocks` must be nonzero; `max_ssd_bytes` may be zero to
    /// disable the SSD tier. Every source table must share `pool`.
    pub fn new(
        pool: Rc<RefCell<BlockPool>>,
        max_ram_blocks: usize,
        max_ssd_bytes: usize,
    ) -> CacheResult<Self> {
        if max_ram_blocks == 0 {
            return Err(CacheError::InvalidLayout("radix max_ram_blocks = 0"));
        }
        let block_tokens = pool.borrow().block_tokens();
        Ok(Self {
            pool,
            block_tokens,
            max_ram_blocks,
            max_ssd_bytes,
            ram_blocks_held: 0,
            ssd_bytes_held: 0,
            nodes: vec![Node::root()],
            free_nodes: Vec::new(),
            lru_ram: BinaryHeap::new(),
            lru_ssd: BinaryHeap::new(),
            payload_count: 0,
            tick: 0,
            next_epoch: 0,
            stats: RadixStats::default(),
        })
    }

    /// Clone the shared pool handle.
    pub fn pool_handle(&self) -> Rc<RefCell<BlockPool>> {
        Rc::clone(&self.pool)
    }

    pub fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    pub fn max_ram_blocks(&self) -> usize {
        self.max_ram_blocks
    }

    pub fn max_ssd_bytes(&self) -> usize {
        self.max_ssd_bytes
    }

    /// Block refs currently charged to the RAM tier.
    pub fn ram_blocks_held(&self) -> usize {
        self.ram_blocks_held
    }

    /// Descriptor bytes currently charged to the SSD tier.
    pub fn ssd_bytes_held(&self) -> usize {
        self.ssd_bytes_held
    }

    /// Number of cached payloads (both tiers).
    pub fn len(&self) -> usize {
        self.payload_count
    }

    pub fn is_empty(&self) -> bool {
        self.payload_count == 0
    }

    /// Live trie nodes, root included.
    pub fn node_count(&self) -> usize {
        self.nodes.len() - self.free_nodes.len()
    }

    pub fn stats(&self) -> RadixStats {
        self.stats
    }

    /// Blocks of a RAM match; `None` for an SSD descriptor.
    pub fn blocks(&self, matched: PrefixMatch) -> Option<&[BlockId]> {
        self.nodes
            .get(matched.node)?
            .payload
            .as_ref()?
            .table
            .as_ref()
            .map(|table| table.blocks())
    }

    /// Descriptor of an SSD match; `None` for a RAM payload.
    pub fn span(&self, matched: PrefixMatch) -> Option<SsdSpan> {
        self.nodes.get(matched.node)?.payload.as_ref()?.span
    }

    /// Longest-prefix match without LRU or stats updates.
    ///
    /// Returns the deepest payload whose token path is a prefix of `path`.
    pub fn match_prefix(&self, path: &[u32]) -> Option<PrefixMatch> {
        let mut cur = ROOT;
        let mut pos = 0;
        let mut best = None;
        loop {
            if let Some(payload) = &self.nodes[cur].payload {
                best = Some(PrefixMatch {
                    node: cur,
                    tokens: pos,
                    epoch: payload.epoch,
                    tier: payload.tier,
                });
            }
            if pos == path.len() {
                break;
            }
            let Some(&child) = self.nodes[cur].children.get(&path[pos]) else {
                break;
            };
            let label = &self.nodes[child].tokens;
            if path.len() - pos < label.len() || path[pos..pos + label.len()] != label[..] {
                break;
            }
            pos += label.len();
            cur = child;
        }
        best
    }

    /// Longest-prefix match, updating LRU order and hit/miss counters.
    pub fn lookup(&mut self, path: &[u32]) -> Option<PrefixMatch> {
        self.stats.lookups += 1;
        match self.match_prefix(path) {
            Some(matched) => {
                self.stats.hits += 1;
                match matched.tier {
                    Tier::Ram => self.stats.ram_hits += 1,
                    Tier::Ssd => self.stats.ssd_hits += 1,
                }
                self.touch(matched.node);
                Some(matched)
            }
            None => {
                self.stats.misses += 1;
                None
            }
        }
    }

    /// Register `tokens` tokens of `path` as a RAM prefix of `source`.
    ///
    /// `source` must be at least `tokens` long and live on this cache's pool;
    /// `tokens <= path.len()`. The first `tokens` tokens of `path` form the
    /// radix key and an existing payload at exactly that path is replaced.
    /// Capacity is made by RAM LRU eviction. Returns the new epoch.
    pub fn insert(&mut self, path: &[u32], source: &BlockTable, tokens: usize) -> CacheResult<u64> {
        if tokens == 0 {
            return Err(CacheError::InvalidLayout("radix prefix tokens = 0"));
        }
        if tokens > path.len() {
            return Err(CacheError::TokenOutOfRange {
                token: tokens,
                len: path.len(),
            });
        }
        if tokens > source.len() {
            return Err(CacheError::TokenOutOfRange {
                token: tokens,
                len: source.len(),
            });
        }
        if !Rc::ptr_eq(&source.pool_handle(), &self.pool) {
            return Err(CacheError::InvalidLayout("radix source pool mismatch"));
        }
        let keep = tokens.div_ceil(self.block_tokens);
        if keep > self.max_ram_blocks {
            return Err(CacheError::CapacityExceeded {
                requested: keep,
                limit: self.max_ram_blocks,
            });
        }

        let table = source.fork_prefix(tokens)?;
        let key = &path[..tokens];
        if let Some((_, old)) = self.take_exact_payload(key) {
            drop(old);
        }
        self.evict_ram_to_fit(keep)?;
        let node = self.ensure_node(key);
        let epoch = self.install(node, Payload::ram(table));
        self.stats.inserts += 1;
        Ok(epoch)
    }

    /// Register an SSD tier descriptor for the exact token path.
    ///
    /// No blocks are held. Capacity is made by SSD LRU eviction; a span larger
    /// than `max_ssd_bytes` is an error.
    pub fn insert_ssd(&mut self, path: &[u32], span: SsdSpan) -> CacheResult<u64> {
        if path.is_empty() {
            return Err(CacheError::InvalidLayout("radix path = 0"));
        }
        if span.bytes == 0 {
            return Err(CacheError::InvalidLayout("radix ssd span bytes = 0"));
        }
        if span.bytes as usize > self.max_ssd_bytes {
            return Err(CacheError::CapacityExceeded {
                requested: span.bytes as usize,
                limit: self.max_ssd_bytes,
            });
        }
        if let Some((_, old)) = self.take_exact_payload(path) {
            drop(old);
        }
        self.evict_ssd_to_fit(span.bytes as usize)?;
        let node = self.ensure_node(path);
        let epoch = self.install(node, Payload::ssd(span));
        self.stats.ssd_inserts += 1;
        Ok(epoch)
    }

    /// Fork the longest RAM prefix shared with a new table.
    ///
    /// A miss returns `Ok(None)`; an SSD match is counted as an SSD hit but
    /// also returns `Ok(None)` because nothing is resident. Promote first.
    pub fn fork_prefix(&mut self, path: &[u32]) -> CacheResult<Option<BlockTable>> {
        match self.lookup(path) {
            Some(matched) => self.fork_match(matched),
            None => Ok(None),
        }
    }

    /// Fork the longest prefix only if it is still at `expected_epoch`.
    ///
    /// A stale epoch is rejected before any refcount is taken; an SSD match
    /// is [`RadixError::NotResident`]; a miss is `Ok(None)`.
    pub fn fork_prefix_checked(
        &mut self,
        path: &[u32],
        expected_epoch: u64,
    ) -> Result<Option<BlockTable>, RadixError> {
        let Some(matched) = self.lookup(path) else {
            return Ok(None);
        };
        if matched.epoch != expected_epoch {
            self.stats.stale_epochs += 1;
            return Err(RadixError::StaleEpoch {
                expected: expected_epoch,
                actual: matched.epoch,
            });
        }
        if matched.tier != Tier::Ram {
            return Err(RadixError::NotResident {
                tokens: matched.tokens,
                epoch: matched.epoch,
            });
        }
        Ok(self.fork_match(matched)?)
    }

    /// Promote an SSD prefix to RAM, re-attaching blocks from `source`.
    ///
    /// `source` must cover `path.len()` tokens on this pool; its blocks are
    /// forked (zero copy). `expected_epoch` guards against a stale descriptor.
    pub fn promote(
        &mut self,
        path: &[u32],
        source: &BlockTable,
        expected_epoch: u64,
    ) -> Result<u64, RadixError> {
        let matched = self
            .match_prefix(path)
            .ok_or(RadixError::Missing { tokens: path.len() })?;
        if matched.tokens != path.len() {
            return Err(RadixError::Missing { tokens: path.len() });
        }
        if matched.epoch != expected_epoch {
            self.stats.stale_epochs += 1;
            return Err(RadixError::StaleEpoch {
                expected: expected_epoch,
                actual: matched.epoch,
            });
        }
        if matched.tier != Tier::Ssd {
            return Err(RadixError::WrongTier {
                expected: Tier::Ssd,
                actual: matched.tier,
            });
        }
        if !Rc::ptr_eq(&source.pool_handle(), &self.pool) {
            return Err(RadixError::Cache(CacheError::InvalidLayout(
                "radix source pool mismatch",
            )));
        }

        let table = source.fork_prefix(path.len()).map_err(RadixError::Cache)?;
        let keep = table.block_count();
        if keep > self.max_ram_blocks {
            return Err(RadixError::Cache(CacheError::CapacityExceeded {
                requested: keep,
                limit: self.max_ram_blocks,
            }));
        }
        let Some((_, old)) = self.take_exact_payload(path) else {
            return Err(RadixError::Missing { tokens: path.len() });
        };
        drop(old);
        self.evict_ram_to_fit(keep).map_err(RadixError::Cache)?;
        let node = self.ensure_node(path);
        let epoch = self.install(node, Payload::ram(table));
        self.stats.promotions += 1;
        Ok(epoch)
    }

    /// Demote a RAM prefix to an SSD descriptor, releasing its block refs.
    ///
    /// `span.bytes` is charged to the SSD budget (SSD LRU eviction first).
    /// Returns the new epoch.
    pub fn demote(
        &mut self,
        path: &[u32],
        span: SsdSpan,
        expected_epoch: u64,
    ) -> Result<u64, RadixError> {
        if span.bytes == 0 {
            return Err(RadixError::Cache(CacheError::InvalidLayout(
                "radix ssd span bytes = 0",
            )));
        }
        if span.bytes as usize > self.max_ssd_bytes {
            return Err(RadixError::Cache(CacheError::CapacityExceeded {
                requested: span.bytes as usize,
                limit: self.max_ssd_bytes,
            }));
        }
        let matched = self
            .match_prefix(path)
            .ok_or(RadixError::Missing { tokens: path.len() })?;
        if matched.tokens != path.len() {
            return Err(RadixError::Missing { tokens: path.len() });
        }
        if matched.epoch != expected_epoch {
            self.stats.stale_epochs += 1;
            return Err(RadixError::StaleEpoch {
                expected: expected_epoch,
                actual: matched.epoch,
            });
        }
        if matched.tier != Tier::Ram {
            return Err(RadixError::WrongTier {
                expected: Tier::Ram,
                actual: matched.tier,
            });
        }

        let Some((_, old)) = self.take_exact_payload(path) else {
            return Err(RadixError::Missing { tokens: path.len() });
        };
        drop(old);
        self.evict_ssd_to_fit(span.bytes as usize)
            .map_err(RadixError::Cache)?;
        let node = self.ensure_node(path);
        let epoch = self.install(node, Payload::ssd(span));
        self.stats.demotions += 1;
        Ok(epoch)
    }

    /// Drop the payload at exactly `path`. Returns whether it existed.
    pub fn remove(&mut self, path: &[u32]) -> bool {
        self.take_exact_payload(path).is_some()
    }

    /// Evict LRU payloads of one tier until `amount` units are released.
    ///
    /// Units are block refs for [`Tier::Ram`] and descriptor bytes for
    /// [`Tier::Ssd`]. Returns the units actually released.
    pub fn evict_tier(&mut self, tier: Tier, amount: usize) -> usize {
        let mut released = 0;
        while released < amount {
            let Some(payload) = self.pop_lru(tier) else {
                break;
            };
            match tier {
                Tier::Ram => {
                    let blocks = payload.blocks();
                    released += blocks;
                    self.stats.evicted_blocks += blocks as u64;
                }
                Tier::Ssd => {
                    let bytes = payload.bytes();
                    released += bytes;
                    self.stats.evicted_ssd_bytes += bytes as u64;
                }
            }
            self.stats.evictions += 1;
        }
        released
    }

    /// Evict `entries` payloads, entire RAM tier before the SSD tier.
    ///
    /// Within a tier the least recently used payload goes first. Returns the
    /// number of payloads evicted.
    pub fn evict_lru_entries(&mut self, entries: usize) -> usize {
        let mut evicted = 0;
        while evicted < entries {
            let Some(payload) = self.pop_lru(Tier::Ram) else {
                let Some(payload) = self.pop_lru(Tier::Ssd) else {
                    break;
                };
                self.stats.evicted_ssd_bytes += payload.bytes() as u64;
                self.stats.evictions += 1;
                evicted += 1;
                continue;
            };
            self.stats.evicted_blocks += payload.blocks() as u64;
            self.stats.evictions += 1;
            evicted += 1;
        }
        evicted
    }

    /// Drop every payload and release its refs; the trie returns to the root.
    /// Stats are preserved.
    pub fn clear(&mut self) {
        self.nodes.clear();
        self.nodes.push(Node::root());
        self.free_nodes.clear();
        self.lru_ram.clear();
        self.lru_ssd.clear();
        self.ram_blocks_held = 0;
        self.ssd_bytes_held = 0;
        self.payload_count = 0;
    }

    /// Every cached path with its tier and epoch, for inspection and tests.
    pub fn payload_paths(&self) -> Vec<(Vec<u32>, Tier, u64)> {
        let mut out = Vec::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let Some(payload) = &node.payload else {
                continue;
            };
            let mut path = Vec::with_capacity(node.depth);
            let mut chunks = Vec::new();
            let mut cur = index;
            while cur != ROOT {
                let node = &self.nodes[cur];
                chunks.push(node.tokens.as_slice());
                cur = node.parent.expect("non-root node has a parent");
            }
            for chunk in chunks.iter().rev() {
                path.extend_from_slice(chunk);
            }
            out.push((path, payload.tier, payload.epoch));
        }
        out
    }

    /// Verify the radix invariant documented at the module level.
    ///
    /// `Ok(())` when the tree is consistent; `Err(reason)` otherwise.
    pub fn check_invariants(&self) -> Result<(), String> {
        if self.nodes.is_empty() {
            return Err("radix has no root".to_string());
        }
        let root = &self.nodes[ROOT];
        if root.parent.is_some() || !root.tokens.is_empty() || root.depth != 0 {
            return Err("root node has an edge or parent".to_string());
        }
        if root.payload.is_some() {
            return Err("root node carries a payload".to_string());
        }

        let pool = self.pool.borrow();
        let mut visited = vec![false; self.nodes.len()];
        let mut stack = vec![ROOT];
        let mut ram_blocks = 0usize;
        let mut ssd_bytes = 0usize;
        let mut payloads = 0usize;
        while let Some(index) = stack.pop() {
            if visited[index] {
                return Err(format!("node {index} reachable twice"));
            }
            visited[index] = true;
            let node = &self.nodes[index];
            if index != ROOT {
                if node.tokens.is_empty() {
                    return Err(format!("node {index} has an empty edge label"));
                }
                let parent = node
                    .parent
                    .ok_or_else(|| format!("node {index} has no parent"))?;
                if parent >= self.nodes.len() {
                    return Err(format!("node {index} has out-of-range parent {parent}"));
                }
                if self.nodes[parent].children.get(&node.tokens[0]) != Some(&index) {
                    return Err(format!("node {index} is not linked from parent {parent}"));
                }
                if node.depth != self.nodes[parent].depth + node.tokens.len() {
                    return Err(format!(
                        "node {index} depth {} != parent depth + label",
                        node.depth
                    ));
                }
                if node.payload.is_none() && node.children.len() < 2 {
                    return Err(format!("node {index} is unary or a leaf without a payload"));
                }
            }
            for (&first, &child) in &node.children {
                if child >= self.nodes.len() {
                    return Err(format!("node {index} links out-of-range child {child}"));
                }
                let child_node = &self.nodes[child];
                if child_node.tokens.first() != Some(&first) {
                    return Err(format!(
                        "child {child} first token does not match key {first}"
                    ));
                }
                if child_node.parent != Some(index) {
                    return Err(format!("child {child} does not point back to node {index}"));
                }
                stack.push(child);
            }
            if let Some(payload) = &node.payload {
                payloads += 1;
                let expected = node.depth.div_ceil(self.block_tokens);
                match payload.tier {
                    Tier::Ram => {
                        let table = payload
                            .table
                            .as_ref()
                            .ok_or_else(|| format!("ram node {index} has no table"))?;
                        if payload.span.is_some() {
                            return Err(format!("ram node {index} also holds a span"));
                        }
                        if !Rc::ptr_eq(&table.pool_handle(), &self.pool) {
                            return Err(format!("ram node {index} uses a foreign pool"));
                        }
                        if table.block_count() != expected {
                            return Err(format!(
                                "ram node {index} holds {} blocks, path depth {} needs {expected}",
                                table.block_count(),
                                node.depth
                            ));
                        }
                        for &id in table.blocks() {
                            if pool.ref_count(id).is_err() {
                                return Err(format!("ram node {index} holds stale block {id:?}"));
                            }
                        }
                        ram_blocks += table.block_count();
                    }
                    Tier::Ssd => {
                        let span = payload
                            .span
                            .ok_or_else(|| format!("ssd node {index} has no span"))?;
                        if payload.table.is_some() {
                            return Err(format!("ssd node {index} also holds a table"));
                        }
                        if span.bytes == 0 {
                            return Err(format!("ssd node {index} has a zero-byte span"));
                        }
                        ssd_bytes += span.bytes as usize;
                    }
                }
            }
        }

        if ram_blocks != self.ram_blocks_held {
            return Err(format!(
                "ram_blocks_held {} != payload sum {ram_blocks}",
                self.ram_blocks_held
            ));
        }
        if ssd_bytes != self.ssd_bytes_held {
            return Err(format!(
                "ssd_bytes_held {} != payload sum {ssd_bytes}",
                self.ssd_bytes_held
            ));
        }
        if payloads != self.payload_count {
            return Err(format!(
                "payload_count {} != live payloads {payloads}",
                self.payload_count
            ));
        }

        let live = visited.iter().filter(|seen| **seen).count();
        if live + self.free_nodes.len() != self.nodes.len() {
            return Err(format!(
                "{live} live + {} free != {} nodes",
                self.free_nodes.len(),
                self.nodes.len()
            ));
        }
        let mut freed = vec![false; self.nodes.len()];
        for &index in &self.free_nodes {
            if index >= self.nodes.len() || visited[index] || freed[index] {
                return Err(format!("free list slot {index} is invalid or duplicate"));
            }
            freed[index] = true;
            let node = &self.nodes[index];
            if node.parent.is_some() || !node.tokens.is_empty() || !node.children.is_empty() {
                return Err(format!("free node {index} still carries an edge"));
            }
        }
        Ok(())
    }

    // -- internals ---------------------------------------------------------

    fn fork_match(&mut self, matched: PrefixMatch) -> CacheResult<Option<BlockTable>> {
        if matched.tier != Tier::Ram {
            return Ok(None);
        }
        let (child, blocks) = {
            let payload = self.nodes[matched.node]
                .payload
                .as_ref()
                .expect("matched node must carry a payload");
            let table = payload
                .table
                .as_ref()
                .expect("ram payload must hold a table");
            (table.fork_prefix(matched.tokens)?, table.block_count())
        };
        self.stats.forks += 1;
        self.stats.reused_tokens += matched.tokens as u64;
        self.stats.blocks_saved += blocks as u64;
        Ok(Some(child))
    }

    fn touch(&mut self, node: usize) {
        self.tick = self.tick.saturating_add(1);
        let tick = self.tick;
        let payload = self.nodes[node]
            .payload
            .as_mut()
            .expect("touched node must carry a payload");
        payload.last_used = tick;
        let mark = LruMark {
            last_used: tick,
            node,
            epoch: payload.epoch,
        };
        match payload.tier {
            Tier::Ram => self.lru_ram.push(Reverse(mark)),
            Tier::Ssd => self.lru_ssd.push(Reverse(mark)),
        }
    }

    fn install(&mut self, node: usize, mut payload: Payload) -> u64 {
        self.tick = self.tick.saturating_add(1);
        self.next_epoch += 1;
        payload.epoch = self.next_epoch;
        payload.last_used = self.tick;
        match payload.tier {
            Tier::Ram => self.ram_blocks_held += payload.blocks(),
            Tier::Ssd => self.ssd_bytes_held += payload.bytes(),
        }
        let epoch = payload.epoch;
        let mark = LruMark {
            last_used: self.tick,
            node,
            epoch,
        };
        match payload.tier {
            Tier::Ram => self.lru_ram.push(Reverse(mark)),
            Tier::Ssd => self.lru_ssd.push(Reverse(mark)),
        }
        self.nodes[node].payload = Some(payload);
        self.payload_count += 1;
        epoch
    }

    fn release_budget(&mut self, payload: &Payload) {
        match payload.tier {
            Tier::Ram => self.ram_blocks_held -= payload.blocks(),
            Tier::Ssd => self.ssd_bytes_held -= payload.bytes(),
        }
        self.payload_count -= 1;
    }

    /// Take the payload at exactly `path`, release its budget, and prune.
    fn take_exact_payload(&mut self, path: &[u32]) -> Option<(usize, Payload)> {
        let node = self.find_exact(path)?;
        let payload = self.nodes[node].payload.take()?;
        self.release_budget(&payload);
        self.prune(node);
        Some((node, payload))
    }

    fn evict_ram_to_fit(&mut self, extra: usize) -> CacheResult<()> {
        while self.ram_blocks_held.saturating_add(extra) > self.max_ram_blocks {
            let Some(payload) = self.pop_lru(Tier::Ram) else {
                return Err(CacheError::CapacityExceeded {
                    requested: self.ram_blocks_held.saturating_add(extra),
                    limit: self.max_ram_blocks,
                });
            };
            self.stats.evicted_blocks += payload.blocks() as u64;
            self.stats.evictions += 1;
        }
        Ok(())
    }

    fn evict_ssd_to_fit(&mut self, extra: usize) -> CacheResult<()> {
        while self.ssd_bytes_held.saturating_add(extra) > self.max_ssd_bytes {
            let Some(payload) = self.pop_lru(Tier::Ssd) else {
                return Err(CacheError::CapacityExceeded {
                    requested: self.ssd_bytes_held.saturating_add(extra),
                    limit: self.max_ssd_bytes,
                });
            };
            self.stats.evicted_ssd_bytes += payload.bytes() as u64;
            self.stats.evictions += 1;
        }
        Ok(())
    }

    /// Pop the least-recently-used payload of one tier. Stale marks are
    /// skipped by epoch; the payload is detached and its budget released.
    fn pop_lru(&mut self, tier: Tier) -> Option<Payload> {
        loop {
            let Reverse(mark) = match tier {
                Tier::Ram => self.lru_ram.pop()?,
                Tier::Ssd => self.lru_ssd.pop()?,
            };
            if mark.node >= self.nodes.len() {
                continue;
            }
            let live = self.nodes[mark.node]
                .payload
                .as_ref()
                .is_some_and(|payload| {
                    payload.epoch == mark.epoch
                        && payload.last_used == mark.last_used
                        && payload.tier == tier
                });
            if !live {
                continue;
            }
            let payload = self.nodes[mark.node]
                .payload
                .take()
                .expect("live payload must exist");
            self.release_budget(&payload);
            self.prune(mark.node);
            return Some(payload);
        }
    }

    /// Locate the node whose root path equals `path`, if it ends on a node
    /// boundary.
    fn find_exact(&self, path: &[u32]) -> Option<usize> {
        let mut cur = ROOT;
        let mut pos = 0;
        while pos < path.len() {
            let child = *self.nodes[cur].children.get(&path[pos])?;
            let label = &self.nodes[child].tokens;
            if path.len() - pos < label.len() || path[pos..pos + label.len()] != label[..] {
                return None;
            }
            pos += label.len();
            cur = child;
        }
        Some(cur)
    }

    /// Find or create the node at exactly `path`, splitting edges as needed.
    fn ensure_node(&mut self, path: &[u32]) -> usize {
        let mut cur = ROOT;
        let mut pos = 0;
        while pos < path.len() {
            let first = path[pos];
            let Some(&child) = self.nodes[cur].children.get(&first) else {
                let depth = self.nodes[cur].depth + (path.len() - pos);
                let node = self.alloc_node(cur, path[pos..].to_vec(), depth);
                self.nodes[cur].children.insert(first, node);
                return node;
            };
            let label_len = self.nodes[child].tokens.len();
            let common = common_prefix(&self.nodes[child].tokens, &path[pos..]);
            debug_assert!(common >= 1, "child was selected by its first token");
            if common == label_len {
                pos += common;
                cur = child;
                continue;
            }
            let branch = self.split_edge(child, common);
            pos += common;
            if pos == path.len() {
                return branch;
            }
            let depth = self.nodes[branch].depth + (path.len() - pos);
            let node = self.alloc_node(branch, path[pos..].to_vec(), depth);
            self.nodes[branch].children.insert(path[pos], node);
            return node;
        }
        cur
    }

    /// Split `child` at `common`; returns the new branch node that now sits
    /// between the old parent and `child`.
    fn split_edge(&mut self, child: usize, common: usize) -> usize {
        let parent = self.nodes[child].parent.expect("root cannot split");
        let branch_tokens = self.nodes[child].tokens[..common].to_vec();
        let suffix = self.nodes[child].tokens[common..].to_vec();
        let suffix_len = suffix.len();
        let depth = self.nodes[child].depth;
        let branch = self.alloc_node(parent, branch_tokens, depth - suffix_len);

        self.nodes[child].tokens = suffix;
        self.nodes[child].parent = Some(branch);
        let suffix_first = self.nodes[child].tokens[0];
        self.nodes[branch].children.insert(suffix_first, child);

        let branch_first = self.nodes[branch].tokens[0];
        self.nodes[parent].children.insert(branch_first, branch);
        self.stats.splits += 1;
        branch
    }

    fn alloc_node(&mut self, parent: usize, tokens: Vec<u32>, depth: usize) -> usize {
        let node = Node {
            parent: Some(parent),
            children: BTreeMap::new(),
            tokens,
            depth,
            payload: None,
        };
        match self.free_nodes.pop() {
            Some(index) => {
                self.nodes[index] = node;
                index
            }
            None => {
                self.nodes.push(node);
                self.nodes.len() - 1
            }
        }
    }

    /// Detach a payload-less leaf and return its slot to the free list.
    fn detach(&mut self, node: usize) {
        let parent = self.nodes[node].parent.expect("root cannot be detached");
        let first = self.nodes[node].tokens[0];
        self.nodes[parent].children.remove(&first);
        self.recycle(node);
    }

    /// Fold a payload-less unary node into its only child.
    fn merge_into_child(&mut self, node: usize, child: usize) {
        let parent = self.nodes[node].parent.expect("root cannot be merged");
        let mut tokens = std::mem::take(&mut self.nodes[node].tokens);
        tokens.extend_from_slice(&self.nodes[child].tokens);
        self.nodes[child].tokens = tokens;
        self.nodes[child].parent = Some(parent);
        let first = self.nodes[child].tokens[0];
        self.nodes[parent].children.insert(first, child);
        self.recycle(node);
    }

    fn recycle(&mut self, node: usize) {
        let entry = &mut self.nodes[node];
        entry.parent = None;
        entry.children.clear();
        entry.tokens.clear();
        entry.depth = 0;
        entry.payload = None;
        self.free_nodes.push(node);
    }

    /// Restore path compression above `node`: merge unary payload-less nodes
    /// and prune empty leaves.
    fn prune(&mut self, mut node: usize) {
        while node != ROOT {
            if self.nodes[node].payload.is_some() {
                break;
            }
            match self.nodes[node].children.len() {
                0 => {
                    let parent = self.nodes[node].parent.expect("non-root node has a parent");
                    self.detach(node);
                    node = parent;
                }
                1 => {
                    let child = *self.nodes[node]
                        .children
                        .values()
                        .next()
                        .expect("one child");
                    self.merge_into_child(node, child);
                    node = child;
                }
                _ => break,
            }
        }
    }
}

fn common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests;
