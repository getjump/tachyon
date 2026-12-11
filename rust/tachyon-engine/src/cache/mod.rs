//! Cache: paged KV blocks and per-sequence GDN/PLE state.
//!
//! Model-free bookkeeping, tested on its own (`tachyon-testkit`); the live
//! decode path keeps its MLX caches in `tachyon-model` and does not use it yet.
//!
//! # Scope
//!
//! This module owns **geometry and bookkeeping only**. There are no MLX arrays
//! here: a slab allocator would own the slabs and attention kernels would read
//! them. What this module fixes is the contract:
//!
//! - [`KvLayout`] — full-attention KV shape, bytes per token/block, slab shape.
//! - [`BlockTable`] — per-sequence `Vec<BlockId>`, refcounts, copy-on-write,
//!   `append` / `rollback` / `view` / `fork`, fork-from-prefix.
//! - [`BlockPool`] — preallocated physical blocks shared by every table; one
//!   free list, no growth after construction.
//! - [`StateLayout`] / [`ByteState`] — flat, checked GDN conv/recurrent and
//!   PLE conv/ngram regions with no overlapping writes.
//!
//! # Block table shape
//!
//! ```text
//! k_slab: [max_blocks, layers, kv_heads, block_tokens, head_dim]
//! v_slab: [max_blocks, layers, kv_heads, block_tokens, head_dim]
//! table:  Vec<BlockId>   // logical token order
//! token t -> table[t / block_tokens].index(), offset t % block_tokens
//! ```
//!
//! `layers` counts KV-bearing full-attention layers only. `BlockId::epoch()`
//! invalidates stale ids after slot reuse. Prefix reuse is
//! `fork_prefix(n)`: O(blocks) refcount bumps, zero KV copies; the shared tail
//! block is copied by `ensure_writable` on the first write.
//!
//! # Threading
//!
//! Tables and pools use `Rc<RefCell<_>>` and are **not** `Send`: they live on
//! the inference-owner thread, the same thread that owns `MlxStream`. Tokio
//! never touches a table; it sends commands.

mod error;
mod kv;
mod layout;
mod quant;
mod state;

pub use error::{CacheError, CacheResult};
pub use kv::{BlockId, BlockPool, BlockTable, BlockView, CoW, KvBlock, Slot};
pub use layout::{
    GdnStateLayout, KvLayout, PleStateLayout, StateKind, StateLayout, StateRegionDesc,
};
pub use quant::{KvQuantFormat, QuantError, QuantGranularity, QuantParams, QuantResult};
pub use state::{ByteState, RegionId};

#[cfg(test)]
mod tests;
