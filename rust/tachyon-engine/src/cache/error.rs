//! Cache-side errors.
//!
//! Every capacity, overflow, and bounds violation is a value: the cache never
//! panics on user-controlled sizes, token counts, or offsets.

use std::fmt;

/// Errors raised by KV layout, block-table, and byte-state operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CacheError {
    /// A layout or capacity parameter is zero or otherwise unusable.
    InvalidLayout(&'static str),
    /// Checked arithmetic would overflow `usize` (layout math, byte offsets).
    ArithmeticOverflow(&'static str),
    /// A sequence, block, or pool request exceeds the preallocated capacity.
    CapacityExceeded { requested: usize, limit: usize },
    /// `rollback(n)` with `n > len`.
    RollbackUnderflow { requested: usize, len: usize },
    /// A token index is outside `0..len`.
    TokenOutOfRange { token: usize, len: usize },
    /// A token range is outside `0..len`, or `start > end`.
    InvalidRange {
        start: usize,
        end: usize,
        len: usize,
    },
    /// The block pool has no free physical block.
    OutOfBlocks { free: usize, needed: usize },
    /// A `BlockId` refers to a recycled or never-allocated slot.
    StaleBlock { index: u32, epoch: u32 },
    /// A read/write crosses its region boundary.
    RegionOutOfBounds {
        region: u32,
        offset: usize,
        len: usize,
        region_len: usize,
    },
    /// A `RegionId` does not exist in this state.
    RegionNotFound { region: u32 },
    /// No region of that kind exists for that layer.
    MissingRegion { kind: &'static str, layer: usize },
    /// Two state regions overlap (or are unsorted).
    RegionOverlap { first: u32, second: u32, at: usize },
    /// Host allocation for a state buffer failed.
    AllocationFailed { bytes: usize },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::InvalidLayout(what) => write!(f, "invalid cache layout: {what}"),
            CacheError::ArithmeticOverflow(what) => {
                write!(f, "cache arithmetic overflow: {what}")
            }
            CacheError::CapacityExceeded { requested, limit } => write!(
                f,
                "cache capacity exceeded: requested {requested}, limit {limit}"
            ),
            CacheError::RollbackUnderflow { requested, len } => {
                write!(f, "rollback {requested} exceeds sequence length {len}")
            }
            CacheError::TokenOutOfRange { token, len } => {
                write!(f, "token {token} outside sequence length {len}")
            }
            CacheError::InvalidRange { start, end, len } => {
                write!(f, "token range {start}..{end} invalid for length {len}")
            }
            CacheError::OutOfBlocks { free, needed } => {
                write!(f, "out of KV blocks: {free} free, {needed} needed")
            }
            CacheError::StaleBlock { index, epoch } => {
                write!(f, "stale KV block index {index} epoch {epoch}")
            }
            CacheError::RegionOutOfBounds {
                region,
                offset,
                len,
                region_len,
            } => write!(
                f,
                "state region {region}: write {offset}+{len} exceeds region length {region_len}"
            ),
            CacheError::RegionNotFound { region } => write!(f, "state region {region} not found"),
            CacheError::MissingRegion { kind, layer } => {
                write!(f, "no {kind} state region for layer {layer}")
            }
            CacheError::RegionOverlap { first, second, at } => {
                write!(f, "state regions {first} and {second} overlap at byte {at}")
            }
            CacheError::AllocationFailed { bytes } => {
                write!(f, "state allocation of {bytes} bytes failed")
            }
        }
    }
}

impl std::error::Error for CacheError {}

/// Shorthand for cache operations.
pub type CacheResult<T> = Result<T, CacheError>;
