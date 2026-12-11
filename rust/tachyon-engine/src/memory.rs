//! Host memory budget, admission, eviction, and prefetch planning.
//!
//! # Scope
//!
//! Bookkeeping only. No MLX arrays, no file descriptors, no `pread` syscalls:
//! the caller issues the reads this module plans. What is fixed here is the
//! contract:
//!
//! - [`MemoryBudget`] — a hard, zero-swap split of a device's memory into
//!   weights, KV cache, prefix reuse, and JIT/prefetch scratch.
//! - [`Usage`] — committed bytes per class. `swapped` is always zero; any
//!   nonzero value fails [`MemoryBudget::check_usage`].
//! - [`EvictionLedger`] — evictable prefix/JIT entries with LRU order and
//!   pinned/hot protection.
//! - [`HotExpertSet`] — bounded LRU accounting of resident MoE experts.
//! - [`PrefetchPlan`] — ordered, coalesced `pread` ranges for the next decode
//!   step, admitted against the JIT scratch cap.
//! - [`PreadPlan`] — aligned, coalesced descriptors derived from a prefetch
//!   plan, for the IO layer that issues the actual reads.
//! - [`LayerPrefetchSchedule`] — per-layer waves ordered by distance from the
//!   current layer, staged as one JIT admission.
//! - [`OffloadAdmission`] — LRU, unpinned-only expert offload selection.
//! - [`SpillLog`] — append-only, checksummed KV spill block log with
//!   compaction, held to a byte budget.
//! - [`ArtifactStore`] — byte-capped artifact keys with LRU eviction.
//! - [`WiredLimit`] — policy for non-pageable bytes (weights, optionally
//!   staged experts).
//!
//! # Budget equation
//!
//! ```text
//! usable       = total - reserve
//! committed    = weights + kv_used + prefix_used + jit_used
//! invariant    : committed <= usable  and  swapped == 0
//! cap(class)   : per-class ceiling, caps sum <= usable
//! ```
//!
//! A profile never exceeds its caps: weights are resident for the whole
//! process, KV is bounded by the slab budget, prefix and JIT are bounded by
//! their caps and reclaimable. Because every class is capped and the caps fit
//! inside `usable`, no allocation may depend on the OS swap file. Admission
//! errors instead of overcommitting.
//!
//! # Eviction order
//!
//! Only [`Class::Prefix`] and [`Class::Jit`] entries are evictable. JIT
//! scratch is reclaimed first (it has no reuse value), then prefix entries,
//! and within a class least-recently-used first. Pinned and hot entries are
//! never candidates; if they are all that remains, eviction fails closed.
//!
//! # Device profiles
//!
//! `reserve = total / 8`, weights are given by the caller, and the remainder
//! splits 1/2 KV, 1/4 prefix, 1/4 JIT. Wired ceiling is `3/4 * total`.
//!
//! | profile | total | reserve | weights | KV    | prefix | JIT   |
//! |---------|-------|---------|---------|-------|--------|-------|
//! | 8 GiB   | 8     | 1       | 4       | 1.5   | 0.75   | 0.75  |
//! | 16 GiB  | 16    | 2       | 8       | 3     | 1.5    | 1.5   |
//! | 48 GiB  | 48    | 6       | 32      | 5     | 2.5    | 2.5   |
//!
//! All values are GiB. A 32 GiB checkpoint is rejected on the 8 and 16 GiB
//! profiles (`WeightsTooLarge`) and fits the 48 GiB profile with 10 GiB of
//! cache headroom.

use std::fmt;

/// Gibibyte, the unit every profile and test uses.
pub const GIB: u64 = 1 << 30;
/// Mebibyte.
pub const MIB: u64 = 1 << 20;

/// Result alias for this module.
pub type MemoryResult<T> = Result<T, MemoryError>;

/// Errors from budget, ledger, hot-set, and prefetch operations.
///
/// Every capacity, alignment, and arithmetic violation is a value; no
/// user-controlled size panics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MemoryError {
    /// A construction parameter is zero or otherwise unusable.
    InvalidConfig(&'static str),
    /// Checked byte arithmetic would overflow `u64`.
    ArithmeticOverflow(&'static str),
    /// The fixed model weights alone exceed `usable`.
    WeightsTooLarge { weights: u64, usable: u64 },
    /// Per-class caps do not fit into `usable`.
    CapsExceedUsable { caps: u64, usable: u64 },
    /// An allocation would push a class past its cap.
    OverBudget {
        class: Class,
        requested: u64,
        cap: u64,
    },
    /// Freeing more bytes than a class currently holds.
    AccountUnderflow { class: Class, held: u64, freed: u64 },
    /// Wired bytes exceed the wired ceiling.
    WiredExceeded { wired: u64, limit: u64 },
    /// The zero-swap invariant was violated.
    SwapNonZero { swapped: u64 },
    /// Not enough unpinned, cold bytes to satisfy an eviction request.
    CannotEvict { need: u64, freeable: u64 },
    /// The class has no evictable entries (weights, KV).
    NotEvictable(Class),
    /// An entry id is not present in the ledger.
    UnknownEntry { id: u64 },
    /// A prefetch read of zero bytes.
    EmptyRead,
    /// An expert id is outside the configured layer/expert grid.
    ExpertOutOfRange { layer: u32, index: u32 },
    /// A hot-set observation needs more resident experts than are evictable.
    HotSetFull {
        capacity: usize,
        missing: usize,
        evictable: usize,
    },
    /// Not enough unpinned experts to satisfy an offload request under policy.
    CannotOffload { need: u64, freeable: u64 },
    /// An offload plan does not match the resident, unpinned experts.
    OffloadMismatch { freed: u64 },
    /// A spill record has a damaged magic or length field.
    SpillCorrupt { at: u64 },
    /// A spill record is cut short by the end of the log.
    SpillTruncated { at: u64 },
    /// A spill record's checksum does not match its body.
    SpillChecksum { at: u64, expected: u32, actual: u32 },
    /// Spill records must be appended with strictly increasing sequence numbers.
    SpillSequence { last: u64, next: u64 },
    /// Appending would exceed the spill log's byte budget.
    SpillFull {
        max_bytes: u64,
        used: u64,
        append: u64,
    },
    /// The artifact key is already resident.
    ArtifactExists { namespace: u32, id: u64 },
    /// The artifact key is not resident.
    ArtifactMissing { namespace: u32, id: u64 },
    /// Artifact insertion needs more evictable bytes than the store holds.
    ArtifactEvictionBlocked { need: u64, freeable: u64 },
}

impl fmt::Display for MemoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryError::InvalidConfig(what) => write!(f, "invalid memory config: {what}"),
            MemoryError::ArithmeticOverflow(what) => {
                write!(f, "memory arithmetic overflow: {what}")
            }
            MemoryError::WeightsTooLarge { weights, usable } => {
                write!(f, "weights {weights} exceed usable {usable} bytes")
            }
            MemoryError::CapsExceedUsable { caps, usable } => {
                write!(f, "class caps {caps} exceed usable {usable} bytes")
            }
            MemoryError::OverBudget {
                class,
                requested,
                cap,
            } => write!(
                f,
                "{class:?} allocation would reach {requested} bytes, cap is {cap}"
            ),
            MemoryError::AccountUnderflow { class, held, freed } => {
                write!(f, "freeing {freed} {class:?} bytes but only {held} held")
            }
            MemoryError::WiredExceeded { wired, limit } => {
                write!(f, "wired bytes {wired} exceed limit {limit}")
            }
            MemoryError::SwapNonZero { swapped } => {
                write!(f, "zero-swap invariant: {swapped} bytes reported swapped")
            }
            MemoryError::CannotEvict { need, freeable } => {
                write!(
                    f,
                    "cannot evict {need} bytes, {freeable} unpinned cold bytes"
                )
            }
            MemoryError::NotEvictable(class) => write!(f, "{class:?} is not evictable"),
            MemoryError::UnknownEntry { id } => write!(f, "unknown ledger entry {id}"),
            MemoryError::EmptyRead => write!(f, "prefetch read of zero bytes"),
            MemoryError::ExpertOutOfRange { layer, index } => {
                write!(f, "expert (layer {layer}, index {index}) out of range")
            }
            MemoryError::HotSetFull {
                capacity,
                missing,
                evictable,
            } => write!(
                f,
                "hot set capacity {capacity}: {missing} new experts, {evictable} evictable"
            ),
            MemoryError::CannotOffload { need, freeable } => {
                write!(
                    f,
                    "cannot offload {need} bytes, {freeable} admissible bytes"
                )
            }
            MemoryError::OffloadMismatch { freed } => {
                write!(f, "offload plan freeing {freed} bytes is inconsistent")
            }
            MemoryError::SpillCorrupt { at } => {
                write!(f, "spill record at {at} is corrupt")
            }
            MemoryError::SpillTruncated { at } => {
                write!(f, "spill record at {at} is truncated")
            }
            MemoryError::SpillChecksum {
                at,
                expected,
                actual,
            } => write!(
                f,
                "spill record at {at} checksum {actual:#010x}, expected {expected:#010x}"
            ),
            MemoryError::SpillSequence { last, next } => {
                write!(f, "spill sequence {next} does not follow {last}")
            }
            MemoryError::SpillFull {
                max_bytes,
                used,
                append,
            } => write!(
                f,
                "spill log at {used}/{max_bytes} bytes cannot append {append}"
            ),
            MemoryError::ArtifactExists { namespace, id } => {
                write!(f, "artifact {namespace}:{id} already resident")
            }
            MemoryError::ArtifactMissing { namespace, id } => {
                write!(f, "artifact {namespace}:{id} not resident")
            }
            MemoryError::ArtifactEvictionBlocked { need, freeable } => write!(
                f,
                "artifact store cannot free {need} bytes, {freeable} evictable"
            ),
        }
    }
}

impl std::error::Error for MemoryError {}

/// The four memory classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Class {
    /// Resident model weights; immutable for the process lifetime.
    Weights,
    /// Paged KV cache blocks owned by sequences.
    Kv,
    /// Reusable prefix KV entries.
    Prefix,
    /// JIT compile scratch and expert prefetch staging.
    Jit,
}

impl Class {
    /// All classes in reporting order.
    pub const ALL: [Class; 4] = [Class::Weights, Class::Kv, Class::Prefix, Class::Jit];

    /// Whether entries of this class may be reclaimed.
    pub const fn is_evictable(self) -> bool {
        matches!(self, Class::Prefix | Class::Jit)
    }

    /// Eviction rank: lower is reclaimed first.
    pub const fn eviction_rank(self) -> u8 {
        match self {
            Class::Jit => 0,
            Class::Prefix => 1,
            Class::Weights | Class::Kv => 2,
        }
    }
}

/// Committed bytes per class.
///
/// `swapped` exists to make the zero-swap invariant explicit: the engine never
/// places model state in the swap file, so any nonzero value is rejected by
/// [`MemoryBudget::check_usage`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub weights: u64,
    pub kv: u64,
    pub prefix: u64,
    pub jit: u64,
    /// Bytes the accounting believes are in swap. Must stay zero.
    pub swapped: u64,
}

impl Usage {
    /// A usage with the given resident classes and zero swap.
    pub const fn new(weights: u64, kv: u64, prefix: u64, jit: u64) -> Self {
        Self {
            weights,
            kv,
            prefix,
            jit,
            swapped: 0,
        }
    }

    /// Bytes committed to `class`.
    pub const fn get(&self, class: Class) -> u64 {
        match class {
            Class::Weights => self.weights,
            Class::Kv => self.kv,
            Class::Prefix => self.prefix,
            Class::Jit => self.jit,
        }
    }

    /// Overwrite the byte count of `class`.
    pub fn set(&mut self, class: Class, bytes: u64) {
        match class {
            Class::Weights => self.weights = bytes,
            Class::Kv => self.kv = bytes,
            Class::Prefix => self.prefix = bytes,
            Class::Jit => self.jit = bytes,
        }
    }

    /// Checked `class += bytes`. Returns the new value.
    pub fn add(&mut self, class: Class, bytes: u64) -> MemoryResult<u64> {
        let next = self
            .get(class)
            .checked_add(bytes)
            .ok_or(MemoryError::ArithmeticOverflow("usage add"))?;
        self.set(class, next);
        Ok(next)
    }

    /// Checked `class -= bytes`, failing closed on underflow.
    pub fn remove(&mut self, class: Class, bytes: u64) -> MemoryResult<u64> {
        let held = self.get(class);
        let next = held
            .checked_sub(bytes)
            .ok_or(MemoryError::AccountUnderflow {
                class,
                held,
                freed: bytes,
            })?;
        self.set(class, next);
        Ok(next)
    }

    /// Total committed bytes, checked.
    pub fn used(&self) -> MemoryResult<u64> {
        let mut total = 0u64;
        for class in Class::ALL {
            total = total
                .checked_add(self.get(class))
                .ok_or(MemoryError::ArithmeticOverflow("usage total"))?;
        }
        Ok(total)
    }
}

/// Machine memory profiles with fixed reserve and wired ceilings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceProfile {
    /// 8 GiB unified memory.
    Gb8,
    /// 16 GiB unified memory.
    Gb16,
    /// 48 GiB unified memory.
    Gb48,
}

impl DeviceProfile {
    /// Every profile, ascending.
    pub const ALL: [DeviceProfile; 3] =
        [DeviceProfile::Gb8, DeviceProfile::Gb16, DeviceProfile::Gb48];

    /// Total unified memory.
    pub const fn total_bytes(self) -> u64 {
        match self {
            DeviceProfile::Gb8 => 8 * GIB,
            DeviceProfile::Gb16 => 16 * GIB,
            DeviceProfile::Gb48 => 48 * GIB,
        }
    }

    /// Memory kept out of every model class for the OS, drivers, and allocator.
    pub const fn reserve_bytes(self) -> u64 {
        self.total_bytes() / 8
    }

    /// Hard ceiling on non-pageable bytes.
    pub const fn wired_max_bytes(self) -> u64 {
        self.total_bytes() / 4 * 3
    }

    /// Canonical weights that fit this profile.
    pub const fn default_weights(self) -> u64 {
        match self {
            DeviceProfile::Gb8 => 4 * GIB,
            DeviceProfile::Gb16 => 8 * GIB,
            DeviceProfile::Gb48 => 32 * GIB,
        }
    }
}

/// What the engine is allowed to wire (make non-pageable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WirePolicy {
    /// Never wire anything.
    Off,
    /// Wire resident weights only.
    Weights,
    /// Wire resident weights plus staged expert bytes.
    WeightsAndHot,
}

/// Wired-memory policy and its hard ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WiredLimit {
    /// Maximum non-pageable bytes.
    pub max_bytes: u64,
    /// Which bytes the policy wires.
    pub policy: WirePolicy,
}

impl WiredLimit {
    /// Profile default: wire weights, ceiling `3/4 * total`.
    pub const fn for_profile(profile: DeviceProfile) -> Self {
        Self {
            max_bytes: profile.wired_max_bytes(),
            policy: WirePolicy::Weights,
        }
    }

    /// Reject a wired total above the ceiling.
    pub fn check(&self, wired: u64) -> MemoryResult<()> {
        if wired > self.max_bytes {
            return Err(MemoryError::WiredExceeded {
                wired,
                limit: self.max_bytes,
            });
        }
        Ok(())
    }

    /// Wired bytes the policy selects, checked against the ceiling.
    pub fn target(&self, resident: u64, staging: u64) -> MemoryResult<u64> {
        let wired = match self.policy {
            WirePolicy::Off => 0,
            WirePolicy::Weights => resident,
            WirePolicy::WeightsAndHot => resident
                .checked_add(staging)
                .ok_or(MemoryError::ArithmeticOverflow("wired target"))?,
        };
        self.check(wired)?;
        Ok(wired)
    }
}

/// Hard split of device memory with zero swap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryBudget {
    total: u64,
    reserve: u64,
    weights: u64,
    kv: u64,
    prefix: u64,
    jit: u64,
    wired: WiredLimit,
}

impl MemoryBudget {
    /// Build a budget from explicit class caps.
    ///
    /// Fails closed when the reserve is not inside `total`, the weights do not
    /// fit `usable`, the caps do not fit `usable`, or the wired ceiling exceeds
    /// `total`.
    pub fn new(
        total: u64,
        reserve: u64,
        weights: u64,
        kv: u64,
        prefix: u64,
        jit: u64,
        wired: WiredLimit,
    ) -> MemoryResult<Self> {
        if total == 0 {
            return Err(MemoryError::InvalidConfig("total = 0"));
        }
        if reserve > total {
            return Err(MemoryError::InvalidConfig("reserve exceeds total"));
        }
        let usable = total - reserve;
        if usable == 0 {
            return Err(MemoryError::InvalidConfig("usable = 0"));
        }
        if weights > usable {
            return Err(MemoryError::WeightsTooLarge { weights, usable });
        }
        let caps = weights
            .checked_add(kv)
            .and_then(|v| v.checked_add(prefix))
            .and_then(|v| v.checked_add(jit))
            .ok_or(MemoryError::ArithmeticOverflow("class caps"))?;
        if caps > usable {
            return Err(MemoryError::CapsExceedUsable { caps, usable });
        }
        if wired.max_bytes > total {
            return Err(MemoryError::InvalidConfig("wired limit exceeds total"));
        }
        Ok(Self {
            total,
            reserve,
            weights,
            kv,
            prefix,
            jit,
            wired,
        })
    }

    /// Derive the profile split: `usable - weights` split 1/2 KV, 1/4 prefix,
    /// 1/4 JIT, with any integer remainder assigned to JIT.
    pub fn for_profile(profile: DeviceProfile, weights: u64) -> MemoryResult<Self> {
        let total = profile.total_bytes();
        let reserve = profile.reserve_bytes();
        let usable = total - reserve;
        if weights > usable {
            return Err(MemoryError::WeightsTooLarge { weights, usable });
        }
        let rest = usable - weights;
        let kv = rest / 2;
        let prefix = rest / 4;
        let jit = rest - kv - prefix;
        Self::new(
            total,
            reserve,
            weights,
            kv,
            prefix,
            jit,
            WiredLimit::for_profile(profile),
        )
    }

    /// Derive a budget for the profile's canonical weights.
    pub fn for_device(profile: DeviceProfile) -> MemoryResult<Self> {
        Self::for_profile(profile, profile.default_weights())
    }

    /// Total unified memory.
    pub const fn total(&self) -> u64 {
        self.total
    }

    /// Bytes excluded from every class.
    pub const fn reserve(&self) -> u64 {
        self.reserve
    }

    /// Bytes available to model classes.
    pub const fn usable(&self) -> u64 {
        self.total - self.reserve
    }

    /// Ceiling for `class`.
    pub const fn cap(&self, class: Class) -> u64 {
        match class {
            Class::Weights => self.weights,
            Class::Kv => self.kv,
            Class::Prefix => self.prefix,
            Class::Jit => self.jit,
        }
    }

    /// Sum of all class caps.
    pub fn caps_committed(&self) -> MemoryResult<u64> {
        self.weights
            .checked_add(self.kv)
            .and_then(|v| v.checked_add(self.prefix))
            .and_then(|v| v.checked_add(self.jit))
            .ok_or(MemoryError::ArithmeticOverflow("class caps"))
    }

    /// Wired-memory policy.
    pub const fn wired(&self) -> WiredLimit {
        self.wired
    }

    /// Usage with the fixed weights preloaded.
    pub const fn initial_usage(&self) -> Usage {
        Usage {
            weights: self.weights,
            kv: 0,
            prefix: 0,
            jit: 0,
            swapped: 0,
        }
    }

    /// Validate class caps, arithmetic, and the zero-swap invariant.
    pub fn check_usage(&self, usage: &Usage) -> MemoryResult<()> {
        if usage.swapped != 0 {
            return Err(MemoryError::SwapNonZero {
                swapped: usage.swapped,
            });
        }
        usage.used()?;
        for class in Class::ALL {
            let used = usage.get(class);
            let cap = self.cap(class);
            if used > cap {
                return Err(MemoryError::OverBudget {
                    class,
                    requested: used,
                    cap,
                });
            }
        }
        Ok(())
    }

    /// Admission check for `bytes` more in `class`; does not mutate.
    pub fn admit(&self, usage: &Usage, class: Class, bytes: u64) -> MemoryResult<()> {
        self.check_usage(usage)?;
        let requested = usage
            .get(class)
            .checked_add(bytes)
            .ok_or(MemoryError::ArithmeticOverflow("admit bytes"))?;
        let cap = self.cap(class);
        if requested > cap {
            return Err(MemoryError::OverBudget {
                class,
                requested,
                cap,
            });
        }
        Ok(())
    }

    /// Bytes still free under `usable`, checked.
    pub fn free(&self, usage: &Usage) -> MemoryResult<u64> {
        self.check_usage(usage)?;
        let committed = usage.used()?;
        Ok(self.usable() - committed)
    }

    /// Validate usage and wired bytes and return an audit snapshot.
    pub fn audit(&self, usage: &Usage, wired: u64) -> MemoryResult<Audit> {
        self.check_usage(usage)?;
        self.wired.check(wired)?;
        let committed = usage.used()?;
        Ok(Audit {
            total: self.total,
            reserve: self.reserve,
            usable: self.usable(),
            committed,
            free: self.usable() - committed,
            wired,
            swapped: usage.swapped,
        })
    }
}

/// Validated budget snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Audit {
    pub total: u64,
    pub reserve: u64,
    pub usable: u64,
    pub committed: u64,
    pub free: u64,
    pub wired: u64,
    pub swapped: u64,
}

/// Flags that exclude an entry from eviction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EntryFlags {
    /// Explicitly protected (in-flight prefill, served sequence, ...).
    pub pinned: bool,
    /// Part of the hot working set.
    pub hot: bool,
}

impl EntryFlags {
    /// A pinned entry.
    pub const fn pinned() -> Self {
        Self {
            pinned: true,
            hot: false,
        }
    }

    /// A hot entry (never evicted).
    pub const fn hot() -> Self {
        Self {
            pinned: false,
            hot: true,
        }
    }
}

/// One entry in the prefix/JIT eviction ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionEntry {
    pub id: u64,
    pub class: Class,
    pub bytes: u64,
    /// Monotonic last-use tick; larger is more recent.
    pub recency: u64,
    pub pinned: bool,
    pub hot: bool,
}

impl EvictionEntry {
    fn is_evictable(&self) -> bool {
        !self.pinned && !self.hot
    }
}

/// Prefix/JIT entries with LRU eviction and pinned/hot protection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EvictionLedger {
    entries: Vec<EvictionEntry>,
    next_id: u64,
    tick: u64,
}

impl EvictionLedger {
    /// An empty ledger.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            next_id: 1,
            tick: 0,
        }
    }

    /// Insert an evictable-class entry and return its id.
    pub fn insert(&mut self, class: Class, bytes: u64, flags: EntryFlags) -> MemoryResult<u64> {
        if !class.is_evictable() {
            return Err(MemoryError::NotEvictable(class));
        }
        if bytes == 0 {
            return Err(MemoryError::InvalidConfig("empty eviction entry"));
        }
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(MemoryError::ArithmeticOverflow("ledger id"))?;
        self.tick = self
            .tick
            .checked_add(1)
            .ok_or(MemoryError::ArithmeticOverflow("ledger tick"))?;
        self.entries.push(EvictionEntry {
            id,
            class,
            bytes,
            recency: self.tick,
            pinned: flags.pinned,
            hot: flags.hot,
        });
        Ok(id)
    }

    /// Mark an entry most recently used.
    pub fn touch(&mut self, id: u64) -> MemoryResult<()> {
        self.tick = self
            .tick
            .checked_add(1)
            .ok_or(MemoryError::ArithmeticOverflow("ledger tick"))?;
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(MemoryError::UnknownEntry { id })?;
        entry.recency = self.tick;
        Ok(())
    }

    /// Set the pinned flag.
    pub fn set_pinned(&mut self, id: u64, pinned: bool) -> MemoryResult<()> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(MemoryError::UnknownEntry { id })?;
        entry.pinned = pinned;
        Ok(())
    }

    /// Set the hot flag.
    pub fn set_hot(&mut self, id: u64, hot: bool) -> MemoryResult<()> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.id == id)
            .ok_or(MemoryError::UnknownEntry { id })?;
        entry.hot = hot;
        Ok(())
    }

    /// Remove an entry unconditionally and return its bytes.
    ///
    /// Explicit removal is caller-driven (sequence completion, JIT arena
    /// rewind) and is not subject to pinned/hot protection; eviction is.
    pub fn remove(&mut self, id: u64) -> MemoryResult<u64> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.id == id)
            .ok_or(MemoryError::UnknownEntry { id })?;
        Ok(self.entries.remove(pos).bytes)
    }

    /// All entries, insertion order.
    pub fn entries(&self) -> &[EvictionEntry] {
        &self.entries
    }

    /// Whether `id` is present.
    pub fn contains(&self, id: u64) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    /// Bytes held in `class`.
    pub fn used_in(&self, class: Class) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.class == class)
            .map(|e| e.bytes)
            .sum()
    }

    /// Total bytes held.
    pub fn used(&self) -> u64 {
        self.entries.iter().map(|e| e.bytes).sum()
    }

    /// Bytes reclaimable without touching pinned or hot entries.
    pub fn evictable(&self) -> u64 {
        self.entries
            .iter()
            .filter(|e| e.is_evictable())
            .map(|e| e.bytes)
            .sum()
    }

    /// Ordered ids that would be freed to release at least `need` bytes.
    ///
    /// JIT entries come before prefix entries; within a class, least recently
    /// used first. Pinned and hot entries are never listed.
    pub fn plan(&self, need: u64) -> MemoryResult<Vec<u64>> {
        if need == 0 {
            return Ok(Vec::new());
        }
        let freeable = self.evictable();
        if freeable < need {
            return Err(MemoryError::CannotEvict { need, freeable });
        }
        let mut candidates: Vec<&EvictionEntry> =
            self.entries.iter().filter(|e| e.is_evictable()).collect();
        candidates.sort_by_key(|e| (e.class.eviction_rank(), e.recency, e.id));
        let mut ids = Vec::new();
        let mut freed = 0u64;
        for entry in candidates {
            if freed >= need {
                break;
            }
            ids.push(entry.id);
            freed += entry.bytes;
        }
        Ok(ids)
    }

    /// Evict in [`plan`](Self::plan) order and return the removed entries.
    pub fn evict(&mut self, need: u64) -> MemoryResult<Vec<EvictionEntry>> {
        let ids = self.plan(need)?;
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            let pos = self
                .entries
                .iter()
                .position(|e| e.id == id)
                .ok_or(MemoryError::UnknownEntry { id })?;
            removed.push(self.entries.remove(pos));
        }
        Ok(removed)
    }
}

/// A MoE expert address: layer and expert index in that layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertId {
    pub layer: u32,
    pub index: u32,
}

/// Expert-payload geometry in the weight shard.
///
/// Expert `(layer, index)` starts at
/// `layer * layer_stride + index * expert_stride` and spans `expert_stride`
/// bytes. Expert payloads within a layer are contiguous.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLayout {
    pub layers: u32,
    pub experts_per_layer: u32,
    pub layer_stride: u64,
    pub expert_stride: u64,
}

impl ExpertLayout {
    /// Validate and build a layout.
    pub fn new(
        layers: u32,
        experts_per_layer: u32,
        layer_stride: u64,
        expert_stride: u64,
    ) -> MemoryResult<Self> {
        if layers == 0 {
            return Err(MemoryError::InvalidConfig("expert layers = 0"));
        }
        if experts_per_layer == 0 {
            return Err(MemoryError::InvalidConfig("experts_per_layer = 0"));
        }
        if layer_stride == 0 {
            return Err(MemoryError::InvalidConfig("layer_stride = 0"));
        }
        if expert_stride == 0 {
            return Err(MemoryError::InvalidConfig("expert_stride = 0"));
        }
        let used = (experts_per_layer as u64)
            .checked_mul(expert_stride)
            .ok_or(MemoryError::ArithmeticOverflow("expert layer bytes"))?;
        if used > layer_stride {
            return Err(MemoryError::InvalidConfig(
                "expert payload exceeds layer_stride",
            ));
        }
        Ok(Self {
            layers,
            experts_per_layer,
            layer_stride,
            expert_stride,
        })
    }

    /// Bytes of one expert payload.
    pub const fn len(&self) -> u64 {
        self.expert_stride
    }

    /// File offset of `id`, rejecting out-of-grid ids.
    pub fn offset(&self, id: ExpertId) -> MemoryResult<u64> {
        if id.layer >= self.layers || id.index >= self.experts_per_layer {
            return Err(MemoryError::ExpertOutOfRange {
                layer: id.layer,
                index: id.index,
            });
        }
        (id.layer as u64)
            .checked_mul(self.layer_stride)
            .and_then(|v| {
                (id.index as u64)
                    .checked_mul(self.expert_stride)
                    .and_then(|o| v.checked_add(o))
            })
            .ok_or(MemoryError::ArithmeticOverflow("expert offset"))
    }

    /// Whether `id` lies on this grid.
    pub fn contains(&self, id: ExpertId) -> bool {
        id.layer < self.layers && id.index < self.experts_per_layer
    }
}

/// One resident hot expert.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotEntry {
    pub id: ExpertId,
    pub pinned: bool,
}

/// Bounded LRU set of resident MoE experts.
///
/// Recency order: index 0 is the most recently observed expert. The set never
/// exceeds `capacity`; pinned experts are never displaced. If an observation
/// cannot be satisfied without evicting a pinned expert, the call fails closed
/// before mutating the set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HotExpertSet {
    layers: u32,
    experts_per_layer: u32,
    bytes_per_expert: u64,
    capacity: usize,
    entries: Vec<HotEntry>,
}

impl HotExpertSet {
    /// Build an empty set.
    pub fn new(
        layers: u32,
        experts_per_layer: u32,
        bytes_per_expert: u64,
        capacity: usize,
    ) -> MemoryResult<Self> {
        if layers == 0 || experts_per_layer == 0 {
            return Err(MemoryError::InvalidConfig("hot set grid = 0"));
        }
        if bytes_per_expert == 0 {
            return Err(MemoryError::InvalidConfig("bytes_per_expert = 0"));
        }
        let total = (layers as u64) * (experts_per_layer as u64);
        if capacity == 0 {
            return Err(MemoryError::InvalidConfig("hot set capacity = 0"));
        }
        if capacity as u64 > total {
            return Err(MemoryError::InvalidConfig(
                "hot set capacity exceeds expert grid",
            ));
        }
        Ok(Self {
            layers,
            experts_per_layer,
            bytes_per_expert,
            capacity,
            entries: Vec::with_capacity(capacity),
        })
    }

    /// Resident experts, most recent first.
    pub fn entries(&self) -> &[HotEntry] {
        &self.entries
    }

    /// Resident expert count.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of resident experts allowed.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Layer count of the expert grid.
    pub const fn layers(&self) -> u32 {
        self.layers
    }

    /// Experts per layer of the expert grid.
    pub const fn experts_per_layer(&self) -> u32 {
        self.experts_per_layer
    }

    /// Bytes of one resident expert payload.
    pub const fn bytes_per_expert(&self) -> u64 {
        self.bytes_per_expert
    }

    /// Bytes held by unpinned residents, checked.
    pub fn unpinned_bytes(&self) -> MemoryResult<u64> {
        (self.entries.iter().filter(|e| !e.pinned).count() as u64)
            .checked_mul(self.bytes_per_expert)
            .ok_or(MemoryError::ArithmeticOverflow("unpinned hot bytes"))
    }

    /// Resident bytes, checked.
    pub fn hot_bytes(&self) -> MemoryResult<u64> {
        (self.entries.len() as u64)
            .checked_mul(self.bytes_per_expert)
            .ok_or(MemoryError::ArithmeticOverflow("hot bytes"))
    }

    /// Pinned resident bytes, checked.
    pub fn pinned_bytes(&self) -> MemoryResult<u64> {
        (self.entries.iter().filter(|e| e.pinned).count() as u64)
            .checked_mul(self.bytes_per_expert)
            .ok_or(MemoryError::ArithmeticOverflow("pinned hot bytes"))
    }

    /// Whether `id` is resident.
    pub fn contains(&self, id: ExpertId) -> bool {
        self.entries.iter().any(|e| e.id == id)
    }

    /// Pin a resident expert.
    pub fn pin(&mut self, id: ExpertId) -> MemoryResult<()> {
        let entry =
            self.entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or(MemoryError::ExpertOutOfRange {
                    layer: id.layer,
                    index: id.index,
                })?;
        entry.pinned = true;
        Ok(())
    }

    /// Unpin a resident expert.
    pub fn unpin(&mut self, id: ExpertId) -> MemoryResult<()> {
        let entry =
            self.entries
                .iter_mut()
                .find(|e| e.id == id)
                .ok_or(MemoryError::ExpertOutOfRange {
                    layer: id.layer,
                    index: id.index,
                })?;
        entry.pinned = false;
        Ok(())
    }

    /// Record a routing decision: mark every id resident, in order.
    ///
    /// Duplicates are observed once. The pre-check counts missing experts
    /// against unpinned residents, so an impossible observation changes
    /// nothing.
    pub fn observe(&mut self, ids: &[ExpertId]) -> MemoryResult<()> {
        let mut unique: Vec<ExpertId> = Vec::with_capacity(ids.len());
        for &id in ids {
            if id.layer >= self.layers || id.index >= self.experts_per_layer {
                return Err(MemoryError::ExpertOutOfRange {
                    layer: id.layer,
                    index: id.index,
                });
            }
            if !unique.contains(&id) {
                unique.push(id);
            }
        }
        let missing = unique.iter().filter(|id| !self.contains(**id)).count();
        let evictable = self.entries.iter().filter(|e| !e.pinned).count();
        let slack = self.capacity - self.entries.len();
        if missing.saturating_sub(slack) > evictable {
            return Err(MemoryError::HotSetFull {
                capacity: self.capacity,
                missing,
                evictable,
            });
        }
        for id in unique {
            if let Some(pos) = self.entries.iter().position(|e| e.id == id) {
                let entry = self.entries.remove(pos);
                self.entries.insert(0, entry);
            } else {
                self.entries.insert(0, HotEntry { id, pinned: false });
                if self.entries.len() > self.capacity {
                    let pos = self.entries.iter().rposition(|e| !e.pinned).ok_or(
                        MemoryError::HotSetFull {
                            capacity: self.capacity,
                            missing: 1,
                            evictable: 0,
                        },
                    )?;
                    self.entries.remove(pos);
                }
            }
        }
        Ok(())
    }

    /// Prefetch plan for every resident expert, most recent first.
    pub fn plan(
        &self,
        layout: &ExpertLayout,
        priority: PrefetchPriority,
    ) -> MemoryResult<PrefetchPlan> {
        if layout.layers != self.layers || layout.experts_per_layer != self.experts_per_layer {
            return Err(MemoryError::InvalidConfig(
                "hot set and expert layout mismatch",
            ));
        }
        let mut plan = PrefetchPlan::new();
        for entry in &self.entries {
            plan.push_expert(layout, entry.id, priority)?;
        }
        plan.sort();
        Ok(plan)
    }

    /// Wired bytes for weights plus this hot set, checked against `limit`.
    pub fn admit_wired(&self, limit: &WiredLimit, resident: u64) -> MemoryResult<u64> {
        limit.target(resident, self.hot_bytes()?)
    }
}

/// Scheduling priority for a prefetch read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PrefetchPriority {
    /// Fill when idle.
    Background,
    /// Normal decode-step lookahead.
    Normal,
    /// Must land before the next forward pass.
    Urgent,
}

/// One `pread` range.
///
/// When produced by [`PrefetchPlan::coalesce`], `expert` names the first
/// expert of a contiguous run and `len` covers the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchOp {
    pub expert: ExpertId,
    pub offset: u64,
    pub len: u64,
    pub priority: PrefetchPriority,
}

impl PrefetchOp {
    /// End offset, checked.
    pub fn end(&self) -> MemoryResult<u64> {
        self.offset
            .checked_add(self.len)
            .ok_or(MemoryError::ArithmeticOverflow("prefetch end"))
    }
}

/// Ordered set of `pread` ranges for a decode step.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefetchPlan {
    ops: Vec<PrefetchOp>,
}

impl PrefetchPlan {
    /// An empty plan.
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Append a range. Zero-length and overflowing ranges fail closed.
    pub fn push(&mut self, op: PrefetchOp) -> MemoryResult<()> {
        if op.len == 0 {
            return Err(MemoryError::EmptyRead);
        }
        op.end()?;
        self.ops.push(op);
        Ok(())
    }

    /// Append the range of one expert.
    pub fn push_expert(
        &mut self,
        layout: &ExpertLayout,
        id: ExpertId,
        priority: PrefetchPriority,
    ) -> MemoryResult<()> {
        let offset = layout.offset(id)?;
        self.push(PrefetchOp {
            expert: id,
            offset,
            len: layout.len(),
            priority,
        })
    }

    /// Ranges in plan order.
    pub fn ops(&self) -> &[PrefetchOp] {
        &self.ops
    }

    /// Number of ranges.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the plan is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Total staged bytes, checked.
    pub fn total_bytes(&self) -> MemoryResult<u64> {
        let mut total = 0u64;
        for op in &self.ops {
            total = total
                .checked_add(op.len)
                .ok_or(MemoryError::ArithmeticOverflow("prefetch total"))?;
        }
        Ok(total)
    }

    /// Order by priority (urgent first), then file offset, then expert.
    pub fn sort(&mut self) {
        self.ops.sort_by_key(|op| {
            (
                std::cmp::Reverse(op.priority),
                op.offset,
                op.expert.layer,
                op.expert.index,
            )
        });
    }

    /// Sort and merge adjacent same-priority ranges in one layer.
    ///
    /// Total staged bytes are unchanged.
    pub fn coalesce(&mut self) -> MemoryResult<()> {
        self.sort();
        let drained = std::mem::take(&mut self.ops);
        let mut merged: Vec<PrefetchOp> = Vec::with_capacity(drained.len());
        for op in drained {
            if let Some(last) = merged.last_mut() {
                let adjacent = last.priority == op.priority
                    && last.expert.layer == op.expert.layer
                    && last.end()? == op.offset;
                if adjacent {
                    last.len = last
                        .len
                        .checked_add(op.len)
                        .ok_or(MemoryError::ArithmeticOverflow("coalesced len"))?;
                    continue;
                }
            }
            merged.push(op);
        }
        self.ops = merged;
        Ok(())
    }

    /// Admission check against the JIT scratch cap; returns staged bytes.
    pub fn admit(&self, budget: &MemoryBudget, usage: &Usage) -> MemoryResult<u64> {
        let staged = self.total_bytes()?;
        budget.admit(usage, Class::Jit, staged)?;
        Ok(staged)
    }

    /// Aligned, coalesced descriptors for the IO layer.
    pub fn preads(&self, align: u64, max_gap: u64) -> MemoryResult<PreadPlan> {
        PreadPlan::from_prefetch(self, align, max_gap)
    }
}

/// One aligned `pread` descriptor.
///
/// A descriptor is pure geometry: offset and length inside the weight shard.
/// The IO layer issues it; this module never opens a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreadOp {
    /// Aligned start offset.
    pub offset: u64,
    /// Bytes to read, including alignment slack and merged gaps.
    pub len: u64,
}

impl PreadOp {
    /// End offset, checked.
    pub fn end(&self) -> MemoryResult<u64> {
        self.offset
            .checked_add(self.len)
            .ok_or(MemoryError::ArithmeticOverflow("pread end"))
    }
}

/// Sorted, non-overlapping `pread` descriptors covering a prefetch plan.
///
/// Built with [`PreadPlan::from_prefetch`]: every range is rounded out to
/// `align`, then ranges closer than `max_gap` bytes are merged. Reading the
/// plan covers every byte of the source prefetch plan. Priority is deliberately
/// absent: the scheduler orders prefetch waves, the IO layer just reads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreadPlan {
    ops: Vec<PreadOp>,
}

impl PreadPlan {
    /// An empty descriptor set.
    pub fn new() -> Self {
        Self { ops: Vec::new() }
    }

    /// Append a descriptor. Zero-length and overflowing ranges fail closed.
    pub fn push(&mut self, offset: u64, len: u64) -> MemoryResult<()> {
        if len == 0 {
            return Err(MemoryError::EmptyRead);
        }
        let op = PreadOp { offset, len };
        op.end()?;
        self.ops.push(op);
        Ok(())
    }

    /// Round every prefetch range out to `align`, then merge ranges whose gap
    /// is at most `max_gap`.
    pub fn from_prefetch(plan: &PrefetchPlan, align: u64, max_gap: u64) -> MemoryResult<Self> {
        if align == 0 || !align.is_power_of_two() {
            return Err(MemoryError::InvalidConfig(
                "pread alignment must be a power of two",
            ));
        }
        let mask = align - 1;
        let mut out = Self::new();
        for op in plan.ops() {
            let start = op.offset & !mask;
            let aligned_end = op
                .end()?
                .checked_add(mask)
                .ok_or(MemoryError::ArithmeticOverflow("pread align"))?
                & !mask;
            out.push(start, aligned_end - start)?;
        }
        out.coalesce(max_gap)?;
        Ok(out)
    }

    /// Descriptors in ascending offset order.
    pub fn ops(&self) -> &[PreadOp] {
        &self.ops
    }

    /// Descriptor count.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether the plan is empty.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Total bytes read, checked.
    pub fn total_bytes(&self) -> MemoryResult<u64> {
        let mut total = 0u64;
        for op in &self.ops {
            total = total
                .checked_add(op.len)
                .ok_or(MemoryError::ArithmeticOverflow("pread total"))?;
        }
        Ok(total)
    }

    /// Sort and merge descriptors separated by at most `max_gap` bytes.
    ///
    /// Merging a gap reads the bytes between two ranges; it never drops a
    /// source byte, overlaps, or leaves two descriptors closer than `max_gap`.
    pub fn coalesce(&mut self, max_gap: u64) -> MemoryResult<()> {
        self.ops.sort_by_key(|op| (op.offset, op.len));
        let drained = std::mem::take(&mut self.ops);
        let mut merged: Vec<PreadOp> = Vec::with_capacity(drained.len());
        for op in drained {
            if let Some(last) = merged.last_mut() {
                let last_end = last.end()?;
                if op.offset <= last_end.saturating_add(max_gap) {
                    let op_end = op.end()?;
                    if op_end > last_end {
                        last.len = op_end - last.offset;
                    }
                    continue;
                }
            }
            merged.push(op);
        }
        self.ops = merged;
        Ok(())
    }
}

/// One layer's prefetch wave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerWave {
    /// Layer this wave fills.
    pub layer: u32,
    /// Forward passes until the layer is needed; 0 is the current layer.
    pub distance: u32,
    /// Priority implied by `distance`.
    pub priority: PrefetchPriority,
    /// Coalesced reads for this layer, ordered by offset.
    pub ops: Vec<PrefetchOp>,
    /// Bytes staged by this wave.
    pub bytes: u64,
}

/// Per-layer prefetch waves, ordered by distance from the current layer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerSchedule {
    waves: Vec<LayerWave>,
    staged: u64,
}

impl LayerSchedule {
    /// Waves in execution order.
    pub fn waves(&self) -> &[LayerWave] {
        &self.waves
    }

    /// Total bytes staged by every wave.
    pub fn staged_bytes(&self) -> u64 {
        self.staged
    }

    /// Wave count.
    pub fn len(&self) -> usize {
        self.waves.len()
    }

    /// Whether the schedule is empty.
    pub fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }

    /// Staged bytes, recomputed and checked.
    pub fn total_bytes(&self) -> MemoryResult<u64> {
        let mut total = 0u64;
        for wave in &self.waves {
            total = total
                .checked_add(wave.bytes)
                .ok_or(MemoryError::ArithmeticOverflow("layer schedule total"))?;
        }
        Ok(total)
    }
}

/// Layer-ordered expert prefetch planner.
///
/// The current layer is urgent, the next `lookahead` layers are normal, and
/// every later pass is background. Waves are ordered by distance, so the
/// schedule is the order the IO layer should fill them in. The whole schedule
/// is one JIT staging admission: if it does not fit, nothing is planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerPrefetchSchedule {
    layout: ExpertLayout,
    lookahead: u32,
}

impl LayerPrefetchSchedule {
    /// Build a schedule; `lookahead` must be nonzero.
    pub fn new(layout: ExpertLayout, lookahead: u32) -> MemoryResult<Self> {
        if lookahead == 0 {
            return Err(MemoryError::InvalidConfig("layer lookahead = 0"));
        }
        Ok(Self { layout, lookahead })
    }

    /// Expert geometry the schedule reads.
    pub const fn layout(&self) -> ExpertLayout {
        self.layout
    }

    /// Normal-priority layer count ahead of the current layer.
    pub const fn lookahead(&self) -> u32 {
        self.lookahead
    }

    /// Plan one decode step's expert prefetch from the hot set.
    ///
    /// Fail-closed on a grid or expert-size mismatch, an out-of-range current
    /// layer, or staging above the JIT cap. The zero-swap invariant is enforced
    /// by the admission check.
    pub fn plan(
        &self,
        current_layer: u32,
        hot: &HotExpertSet,
        budget: &MemoryBudget,
        usage: &Usage,
    ) -> MemoryResult<LayerSchedule> {
        if current_layer >= self.layout.layers {
            return Err(MemoryError::ExpertOutOfRange {
                layer: current_layer,
                index: 0,
            });
        }
        if hot.layers != self.layout.layers
            || hot.experts_per_layer != self.layout.experts_per_layer
        {
            return Err(MemoryError::InvalidConfig(
                "hot set and expert layout mismatch",
            ));
        }
        if hot.bytes_per_expert != self.layout.len() {
            return Err(MemoryError::InvalidConfig(
                "hot set expert size and layout mismatch",
            ));
        }

        let mut layers: Vec<u32> = hot.entries().iter().map(|e| e.id.layer).collect();
        layers.sort_unstable();
        layers.dedup();

        let mut waves = Vec::with_capacity(layers.len());
        for layer in layers {
            let distance = ((layer as u64 + self.layout.layers as u64 - current_layer as u64)
                % self.layout.layers as u64) as u32;
            let priority = if distance == 0 {
                PrefetchPriority::Urgent
            } else if distance <= self.lookahead {
                PrefetchPriority::Normal
            } else {
                PrefetchPriority::Background
            };
            let mut plan = PrefetchPlan::new();
            for entry in hot.entries() {
                if entry.id.layer == layer {
                    plan.push_expert(&self.layout, entry.id, priority)?;
                }
            }
            plan.coalesce()?;
            let bytes = plan.total_bytes()?;
            waves.push(LayerWave {
                layer,
                distance,
                priority,
                ops: plan.ops().to_vec(),
                bytes,
            });
        }
        waves.sort_by_key(|wave| wave.distance);

        let mut staged = 0u64;
        for wave in &waves {
            staged = staged
                .checked_add(wave.bytes)
                .ok_or(MemoryError::ArithmeticOverflow("layer schedule total"))?;
        }
        budget.admit(usage, Class::Jit, staged)?;
        Ok(LayerSchedule { waves, staged })
    }
}

/// Experts chosen for offload and the bytes they free.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OffloadPlan {
    offloaded: Vec<ExpertId>,
    freed: u64,
}

impl OffloadPlan {
    /// Experts to remove, least recently observed first.
    pub fn offloaded(&self) -> &[ExpertId] {
        &self.offloaded
    }

    /// Bytes the plan frees.
    pub fn freed(&self) -> u64 {
        self.freed
    }

    /// Whether the plan offloads nothing.
    pub fn is_empty(&self) -> bool {
        self.offloaded.is_empty()
    }
}

/// Admission policy for offloading resident experts.
///
/// Only unpinned experts are candidates, least recently observed first. The
/// policy caps how many experts one offload may remove, so a large request
/// cannot drain the whole hot set in one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffloadAdmission {
    max_experts: usize,
}

impl OffloadAdmission {
    /// Build a policy; `max_experts` must be nonzero.
    pub fn new(max_experts: usize) -> MemoryResult<Self> {
        if max_experts == 0 {
            return Err(MemoryError::InvalidConfig("offload max_experts = 0"));
        }
        Ok(Self { max_experts })
    }

    /// Experts one plan may offload.
    pub const fn max_experts(&self) -> usize {
        self.max_experts
    }

    /// Select experts to offload until at least `need` bytes are freed.
    ///
    /// `freeable` in the error is the bytes admissible under this policy, so a
    /// request larger than the policy allows is rejected even when the set holds
    /// more unpinned experts.
    pub fn plan(&self, hot: &HotExpertSet, need: u64) -> MemoryResult<OffloadPlan> {
        let stride = hot.bytes_per_expert();
        let unpinned = hot.entries().iter().filter(|e| !e.pinned).count() as u64;
        let admissible = unpinned
            .min(self.max_experts as u64)
            .checked_mul(stride)
            .ok_or(MemoryError::ArithmeticOverflow("offload admissible bytes"))?;
        if need > admissible {
            return Err(MemoryError::CannotOffload {
                need,
                freeable: admissible,
            });
        }
        let mut offloaded = Vec::new();
        let mut freed = 0u64;
        for entry in hot.entries().iter().rev() {
            if freed >= need {
                break;
            }
            if entry.pinned {
                continue;
            }
            offloaded.push(entry.id);
            freed = freed
                .checked_add(stride)
                .ok_or(MemoryError::ArithmeticOverflow("offload freed"))?;
        }
        Ok(OffloadPlan { offloaded, freed })
    }
}

impl HotExpertSet {
    /// Remove every expert in `plan`, validating the plan first.
    ///
    /// All-or-nothing: a pinned, unknown, duplicated, or mispriced id rejects
    /// the plan without mutating the set.
    pub fn apply_offload(&mut self, plan: &OffloadPlan) -> MemoryResult<()> {
        let mut freed = 0u64;
        for (position, id) in plan.offloaded.iter().enumerate() {
            if plan.offloaded[..position].contains(id) {
                return Err(MemoryError::OffloadMismatch { freed: plan.freed });
            }
            let entry = self
                .entries
                .iter()
                .find(|e| e.id == *id)
                .ok_or(MemoryError::OffloadMismatch { freed: plan.freed })?;
            if entry.pinned {
                return Err(MemoryError::OffloadMismatch { freed: plan.freed });
            }
            freed = freed
                .checked_add(self.bytes_per_expert)
                .ok_or(MemoryError::ArithmeticOverflow("offload freed"))?;
        }
        if freed != plan.freed {
            return Err(MemoryError::OffloadMismatch { freed: plan.freed });
        }
        self.entries.retain(|e| !plan.offloaded.contains(&e.id));
        Ok(())
    }
}

/// Magic prefix of every spill record.
pub const SPILL_MAGIC: [u8; 4] = *b"TKV1";
/// Bytes of the record header: magic and body length.
pub const SPILL_HEADER_LEN: usize = 8;
/// Bytes of the trailing checksum.
pub const SPILL_TRAILER_LEN: usize = 4;
/// Fixed bytes of the record body before the payload.
pub const SPILL_BODY_FIXED: usize = 28;

fn push_u32(buffer: &mut Vec<u8>, value: u32) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(buffer: &mut Vec<u8>, value: u64) {
    buffer.extend_from_slice(&value.to_le_bytes());
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(raw)
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// CRC-32 (IEEE 802.3), bitwise so no lookup table is needed.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}

/// One KV spill record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillBlock {
    /// Log-wide sequence number; strictly increasing.
    pub seq: u64,
    /// Sequence whose KV state this block holds.
    pub sequence_id: u64,
    /// First token covered by the block.
    pub token_start: u32,
    /// Tokens covered by the block.
    pub token_len: u32,
    /// Opaque KV payload.
    pub payload: Vec<u8>,
}

impl SpillBlock {
    /// Build a block.
    pub fn new(
        seq: u64,
        sequence_id: u64,
        token_start: u32,
        token_len: u32,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            seq,
            sequence_id,
            token_start,
            token_len,
            payload,
        }
    }
}

/// Encode one record: `magic | body_len | body | crc32(body)`.
fn encode_record(block: &SpillBlock) -> MemoryResult<Vec<u8>> {
    let payload_len = u32::try_from(block.payload.len())
        .map_err(|_| MemoryError::InvalidConfig("spill payload exceeds u32"))?;
    let body_len = u32::try_from(
        (SPILL_BODY_FIXED as u64)
            .checked_add(payload_len as u64)
            .ok_or(MemoryError::ArithmeticOverflow("spill body"))?,
    )
    .map_err(|_| MemoryError::InvalidConfig("spill body exceeds u32"))?;

    let mut out = Vec::with_capacity(SPILL_HEADER_LEN + body_len as usize + SPILL_TRAILER_LEN);
    out.extend_from_slice(&SPILL_MAGIC);
    push_u32(&mut out, body_len);
    let body_start = out.len();
    push_u64(&mut out, block.seq);
    push_u64(&mut out, block.sequence_id);
    push_u32(&mut out, block.token_start);
    push_u32(&mut out, block.token_len);
    push_u32(&mut out, payload_len);
    out.extend_from_slice(&block.payload);
    let checksum = crc32(&out[body_start..]);
    push_u32(&mut out, checksum);
    Ok(out)
}

/// Decode one record at `at`; returns the block and the next record offset.
fn parse_record(bytes: &[u8], at: usize) -> MemoryResult<(SpillBlock, usize)> {
    let at64 = at as u64;
    if bytes.len() < at + SPILL_HEADER_LEN {
        return Err(MemoryError::SpillTruncated { at: at64 });
    }
    if bytes[at..at + 4] != SPILL_MAGIC {
        return Err(MemoryError::SpillCorrupt { at: at64 });
    }
    let body_len = read_u32(bytes, at + 4) as usize;
    if body_len < SPILL_BODY_FIXED {
        return Err(MemoryError::SpillCorrupt { at: at64 });
    }
    let body_start = at + SPILL_HEADER_LEN;
    let end = body_start
        .checked_add(body_len)
        .and_then(|v| v.checked_add(SPILL_TRAILER_LEN))
        .ok_or(MemoryError::ArithmeticOverflow("spill record end"))?;
    if bytes.len() < end {
        return Err(MemoryError::SpillTruncated { at: at64 });
    }
    let stored = read_u32(bytes, body_start + body_len);
    let actual = crc32(&bytes[body_start..body_start + body_len]);
    if stored != actual {
        return Err(MemoryError::SpillChecksum {
            at: at64,
            expected: stored,
            actual,
        });
    }
    let payload_len = read_u32(bytes, body_start + 24) as usize;
    if SPILL_BODY_FIXED as u64 + payload_len as u64 != body_len as u64 {
        return Err(MemoryError::SpillCorrupt { at: at64 });
    }
    let block = SpillBlock {
        seq: read_u64(bytes, body_start),
        sequence_id: read_u64(bytes, body_start + 8),
        token_start: read_u32(bytes, body_start + 16),
        token_len: read_u32(bytes, body_start + 20),
        payload: bytes[body_start + SPILL_BODY_FIXED..body_start + body_len].to_vec(),
    };
    Ok((block, end))
}

/// Result of compacting a spill log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompactReport {
    /// Log bytes before compaction.
    pub before: u64,
    /// Log bytes after compaction.
    pub after: u64,
    /// Superseded records removed.
    pub dropped: usize,
    /// Records retained.
    pub kept: usize,
}

impl CompactReport {
    /// Bytes reclaimed by compaction.
    pub const fn reclaimed(&self) -> u64 {
        self.before - self.after
    }
}

/// Append-only, checksummed KV spill log held to a byte budget.
///
/// Record layout: `magic | body_len | body | crc32(body)`, where the body is
/// `seq | sequence_id | token_start | token_len | payload_len | payload`. All
/// integers are little-endian. Appends are monotonic in `seq` and never
/// overwrite; [`compact`](Self::compact) rewrites the log keeping the latest
/// record per sequence. The codec is in-memory only: the caller maps the byte
/// slice to whatever backing store it uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpillLog {
    max_bytes: u64,
    records: usize,
    last_seq: Option<u64>,
    bytes: Vec<u8>,
}

impl SpillLog {
    /// An empty log bounded by `max_bytes`.
    pub fn new(max_bytes: u64) -> MemoryResult<Self> {
        if max_bytes == 0 {
            return Err(MemoryError::InvalidConfig("spill max_bytes = 0"));
        }
        Ok(Self {
            max_bytes,
            records: 0,
            last_seq: None,
            bytes: Vec::new(),
        })
    }

    /// Append a record and return its byte offset.
    ///
    /// Fails closed on a non-increasing `seq`, an oversized payload, or a
    /// record that would exceed the byte budget. Nothing is written on error.
    pub fn append(&mut self, block: &SpillBlock) -> MemoryResult<u64> {
        if let Some(last) = self.last_seq {
            if block.seq <= last {
                return Err(MemoryError::SpillSequence {
                    last,
                    next: block.seq,
                });
            }
        }
        let record = encode_record(block)?;
        let used = self.bytes.len() as u64;
        let total = used
            .checked_add(record.len() as u64)
            .ok_or(MemoryError::ArithmeticOverflow("spill append"))?;
        if total > self.max_bytes {
            return Err(MemoryError::SpillFull {
                max_bytes: self.max_bytes,
                used,
                append: record.len() as u64,
            });
        }
        self.bytes.extend_from_slice(&record);
        self.records += 1;
        self.last_seq = Some(block.seq);
        Ok(used)
    }

    /// Byte budget of the log.
    pub const fn max_bytes(&self) -> u64 {
        self.max_bytes
    }

    /// Raw log bytes, in append order.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Log size in bytes.
    pub fn byte_len(&self) -> u64 {
        self.bytes.len() as u64
    }

    /// Record count.
    pub fn records(&self) -> usize {
        self.records
    }

    /// Record count, for collection symmetry.
    pub fn len(&self) -> usize {
        self.records
    }

    /// Whether the log holds no records.
    pub fn is_empty(&self) -> bool {
        self.records == 0
    }

    /// Decode every record, verifying magic, lengths, and checksums.
    pub fn decode_all(&self) -> MemoryResult<Vec<SpillBlock>> {
        let mut blocks = Vec::with_capacity(self.records);
        let mut at = 0usize;
        while at < self.bytes.len() {
            let (block, next) = parse_record(&self.bytes, at)?;
            blocks.push(block);
            at = next;
        }
        Ok(blocks)
    }

    /// Drop superseded records, keeping the last record per sequence.
    ///
    /// Retained records keep their original order and sequence numbers, so the
    /// compacted log is itself a valid append-only log. Idempotent.
    pub fn compact(&mut self) -> MemoryResult<CompactReport> {
        let blocks = self.decode_all()?;
        let before = self.bytes.len() as u64;
        let mut keep = vec![false; blocks.len()];
        let mut seen: Vec<u64> = Vec::with_capacity(blocks.len());
        for (index, block) in blocks.iter().enumerate().rev() {
            if !seen.contains(&block.sequence_id) {
                seen.push(block.sequence_id);
                keep[index] = true;
            }
        }

        let mut bytes = Vec::with_capacity(self.bytes.len());
        let mut records = 0usize;
        let mut last_seq = None;
        for (index, block) in blocks.iter().enumerate() {
            if !keep[index] {
                continue;
            }
            bytes.extend_from_slice(&encode_record(block)?);
            records += 1;
            last_seq = Some(block.seq);
        }
        let after = bytes.len() as u64;
        self.bytes = bytes;
        self.records = records;
        self.last_seq = last_seq;
        Ok(CompactReport {
            before,
            after,
            dropped: blocks.len() - records,
            kept: records,
        })
    }
}

/// Stable key for an artifact-store object.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ArtifactKey {
    /// Namespace: weights, spill blocks, expert shards, ...
    pub namespace: u32,
    /// Object id within the namespace.
    pub id: u64,
}

impl ArtifactKey {
    /// Build a key.
    pub const fn new(namespace: u32, id: u64) -> Self {
        Self { namespace, id }
    }
}

/// One resident artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactEntry {
    /// Store key.
    pub key: ArtifactKey,
    /// Resident bytes.
    pub bytes: u64,
    /// Pinned entries are never evicted.
    pub pinned: bool,
    /// Monotonic use stamp; lower is older.
    pub last_used: u64,
}

/// Byte-capped artifact store with LRU eviction.
///
/// Keys are unique. Every mutation keeps `used <= capacity`; an insert that
/// cannot fit even after evicting every unpinned entry fails closed without
/// changing the store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactStore {
    cap: u64,
    used: u64,
    clock: u64,
    entries: Vec<ArtifactEntry>,
}

impl ArtifactStore {
    /// An empty store bounded by `cap`.
    pub fn new(cap: u64) -> MemoryResult<Self> {
        if cap == 0 {
            return Err(MemoryError::InvalidConfig("artifact cap = 0"));
        }
        Ok(Self {
            cap,
            used: 0,
            clock: 0,
            entries: Vec::new(),
        })
    }

    /// Byte ceiling.
    pub const fn capacity(&self) -> u64 {
        self.cap
    }

    /// Resident bytes.
    pub const fn used(&self) -> u64 {
        self.used
    }

    /// Bytes below the ceiling.
    pub fn free(&self) -> u64 {
        self.cap - self.used
    }

    /// Resident entries.
    pub fn entries(&self) -> &[ArtifactEntry] {
        &self.entries
    }

    /// Whether `key` is resident.
    pub fn contains(&self, key: ArtifactKey) -> bool {
        self.entries.iter().any(|e| e.key == key)
    }

    /// Resident entry for `key`.
    pub fn get(&self, key: ArtifactKey) -> Option<&ArtifactEntry> {
        self.entries.iter().find(|e| e.key == key)
    }

    /// Bytes of unpinned entries, checked.
    pub fn freeable(&self) -> MemoryResult<u64> {
        let mut total = 0u64;
        for entry in self.entries.iter().filter(|e| !e.pinned) {
            total = total
                .checked_add(entry.bytes)
                .ok_or(MemoryError::ArithmeticOverflow("artifact freeable"))?;
        }
        Ok(total)
    }

    fn stamp(&mut self) -> MemoryResult<u64> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or(MemoryError::ArithmeticOverflow("artifact clock"))?;
        Ok(self.clock)
    }

    /// Insert a new artifact, evicting LRU unpinned entries if needed.
    ///
    /// Duplicate keys and zero-byte artifacts are rejected. If the store cannot
    /// make room, nothing changes.
    pub fn insert(&mut self, key: ArtifactKey, bytes: u64) -> MemoryResult<()> {
        if bytes == 0 {
            return Err(MemoryError::InvalidConfig("artifact size = 0"));
        }
        if self.contains(key) {
            return Err(MemoryError::ArtifactExists {
                namespace: key.namespace,
                id: key.id,
            });
        }
        let last_used = self.stamp()?;
        let required = self
            .used
            .checked_add(bytes)
            .ok_or(MemoryError::ArithmeticOverflow("artifact bytes"))?;
        if required > self.cap {
            let need = required - self.cap;
            let freeable = self.freeable()?;
            if freeable < need {
                return Err(MemoryError::ArtifactEvictionBlocked { need, freeable });
            }
            self.evict(need)?;
        }
        self.used = self
            .used
            .checked_add(bytes)
            .ok_or(MemoryError::ArithmeticOverflow("artifact bytes"))?;
        self.entries.push(ArtifactEntry {
            key,
            bytes,
            pinned: false,
            last_used,
        });
        Ok(())
    }

    /// Mark `key` as most recently used.
    pub fn touch(&mut self, key: ArtifactKey) -> MemoryResult<()> {
        let last_used = self.stamp()?;
        let entry =
            self.entries
                .iter_mut()
                .find(|e| e.key == key)
                .ok_or(MemoryError::ArtifactMissing {
                    namespace: key.namespace,
                    id: key.id,
                })?;
        entry.last_used = last_used;
        Ok(())
    }

    /// Pin or unpin `key`.
    pub fn pin(&mut self, key: ArtifactKey, pinned: bool) -> MemoryResult<()> {
        let entry =
            self.entries
                .iter_mut()
                .find(|e| e.key == key)
                .ok_or(MemoryError::ArtifactMissing {
                    namespace: key.namespace,
                    id: key.id,
                })?;
        entry.pinned = pinned;
        Ok(())
    }

    /// Remove `key` regardless of pinning; returns its bytes.
    pub fn remove(&mut self, key: ArtifactKey) -> MemoryResult<u64> {
        let index =
            self.entries
                .iter()
                .position(|e| e.key == key)
                .ok_or(MemoryError::ArtifactMissing {
                    namespace: key.namespace,
                    id: key.id,
                })?;
        let entry = self.entries.remove(index);
        self.used -= entry.bytes;
        Ok(entry.bytes)
    }

    /// Evict least-recently-used unpinned artifacts until `need` bytes are free.
    ///
    /// Fails closed before mutating when `need` exceeds the unpinned bytes.
    pub fn evict(&mut self, need: u64) -> MemoryResult<Vec<ArtifactKey>> {
        let freeable = self.freeable()?;
        if need > freeable {
            return Err(MemoryError::ArtifactEvictionBlocked { need, freeable });
        }
        let mut removed = Vec::new();
        let mut freed = 0u64;
        while freed < need {
            let index = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, e)| !e.pinned)
                .min_by_key(|(_, e)| e.last_used)
                .map(|(i, _)| i)
                .ok_or(MemoryError::ArtifactEvictionBlocked { need, freeable })?;
            let entry = self.entries.remove(index);
            freed = freed
                .checked_add(entry.bytes)
                .ok_or(MemoryError::ArithmeticOverflow("artifact evict"))?;
            self.used -= entry.bytes;
            removed.push(entry.key);
        }
        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = GIB;
    const M: u64 = MIB;

    fn profile_caps(profile: DeviceProfile) -> (u64, u64, u64) {
        let b = MemoryBudget::for_device(profile).unwrap();
        (b.cap(Class::Kv), b.cap(Class::Prefix), b.cap(Class::Jit))
    }

    #[test]
    fn profile_table_8_16_48() {
        let b8 = MemoryBudget::for_device(DeviceProfile::Gb8).unwrap();
        assert_eq!(b8.total(), 8 * G);
        assert_eq!(b8.reserve(), 1 * G);
        assert_eq!(b8.usable(), 7 * G);
        assert_eq!(b8.cap(Class::Weights), 4 * G);
        assert_eq!(
            profile_caps(DeviceProfile::Gb8),
            (3 * G / 2, 3 * G / 4, 3 * G / 4)
        );
        assert_eq!(b8.wired().max_bytes, 6 * G);
        assert_eq!(
            b8.caps_committed().unwrap(),
            b8.usable(),
            "8 GiB profile assigns every usable byte"
        );

        let b16 = MemoryBudget::for_device(DeviceProfile::Gb16).unwrap();
        assert_eq!(b16.total(), 16 * G);
        assert_eq!(b16.reserve(), 2 * G);
        assert_eq!(b16.usable(), 14 * G);
        assert_eq!(b16.cap(Class::Weights), 8 * G);
        assert_eq!(
            profile_caps(DeviceProfile::Gb16),
            (3 * G, 3 * G / 2, 3 * G / 2)
        );
        assert_eq!(b16.wired().max_bytes, 12 * G);
        assert_eq!(b16.caps_committed().unwrap(), b16.usable());

        let b48 = MemoryBudget::for_device(DeviceProfile::Gb48).unwrap();
        assert_eq!(b48.total(), 48 * G);
        assert_eq!(b48.reserve(), 6 * G);
        assert_eq!(b48.usable(), 42 * G);
        assert_eq!(b48.cap(Class::Weights), 32 * G);
        assert_eq!(
            profile_caps(DeviceProfile::Gb48),
            (5 * G, 5 * G / 2, 5 * G / 2)
        );
        assert_eq!(b48.wired().max_bytes, 36 * G);
        assert_eq!(b48.caps_committed().unwrap(), b48.usable());
        assert_eq!(b48.free(&b48.initial_usage()).unwrap(), 10 * G);
    }

    #[test]
    fn over_budget_rejected() {
        let b = MemoryBudget::for_device(DeviceProfile::Gb8).unwrap();
        let mut usage = b.initial_usage();

        assert!(b.admit(&usage, Class::Kv, 3 * G / 2).is_ok());
        assert_eq!(
            b.admit(&usage, Class::Kv, 3 * G / 2 + 1),
            Err(MemoryError::OverBudget {
                class: Class::Kv,
                requested: 3 * G / 2 + 1,
                cap: 3 * G / 2,
            })
        );

        usage.add(Class::Kv, 3 * G / 2).unwrap();
        usage.add(Class::Prefix, 3 * G / 4).unwrap();
        usage.add(Class::Jit, 3 * G / 4).unwrap();
        assert_eq!(b.free(&usage).unwrap(), 0);
        assert!(b.admit(&usage, Class::Prefix, 1).is_err());
        assert!(matches!(
            b.admit(&usage, Class::Jit, 1),
            Err(MemoryError::OverBudget {
                class: Class::Jit,
                ..
            })
        ));

        // A 32 GiB checkpoint does not fit the 8 or 16 GiB profiles.
        assert_eq!(
            MemoryBudget::for_profile(DeviceProfile::Gb8, 32 * G),
            Err(MemoryError::WeightsTooLarge {
                weights: 32 * G,
                usable: 7 * G,
            })
        );
        assert_eq!(
            MemoryBudget::for_profile(DeviceProfile::Gb16, 32 * G),
            Err(MemoryError::WeightsTooLarge {
                weights: 32 * G,
                usable: 14 * G,
            })
        );
        assert!(MemoryBudget::for_profile(DeviceProfile::Gb48, 32 * G).is_ok());
    }

    #[test]
    fn budget_configuration_fails_closed() {
        let wired = WiredLimit {
            max_bytes: 4 * G,
            policy: WirePolicy::Weights,
        };
        assert!(MemoryBudget::new(0, 0, 0, 0, 0, 0, wired).is_err());
        assert!(matches!(
            MemoryBudget::new(4 * G, 5 * G, 0, 0, 0, 0, wired),
            Err(MemoryError::InvalidConfig(_))
        ));
        let wired = WiredLimit {
            max_bytes: 3 * G,
            policy: WirePolicy::Weights,
        };
        assert_eq!(
            MemoryBudget::new(4 * G, 1 * G, 4 * G, 0, 0, 0, wired),
            Err(MemoryError::WeightsTooLarge {
                weights: 4 * G,
                usable: 3 * G,
            })
        );
        assert_eq!(
            MemoryBudget::new(4 * G, 1 * G, 1 * G, 1 * G, 1 * G, 1 * G, wired),
            Err(MemoryError::CapsExceedUsable {
                caps: 4 * G,
                usable: 3 * G,
            })
        );
        assert!(matches!(
            MemoryBudget::new(
                4 * G,
                1 * G,
                1 * G,
                1 * G,
                0,
                0,
                WiredLimit {
                    max_bytes: 5 * G,
                    policy: WirePolicy::Weights,
                }
            ),
            Err(MemoryError::InvalidConfig(_))
        ));
    }

    #[test]
    fn zero_swap_invariant_accounting() {
        let b = MemoryBudget::for_device(DeviceProfile::Gb48).unwrap();
        let mut usage = b.initial_usage();
        usage.add(Class::Kv, 4 * G).unwrap();
        usage.add(Class::Prefix, 2 * G).unwrap();
        usage.add(Class::Jit, 1 * G).unwrap();

        let audit = b.audit(&usage, 32 * G).unwrap();
        assert_eq!(audit.committed, 39 * G);
        assert_eq!(audit.free, 3 * G);
        assert_eq!(audit.swapped, 0);
        assert_eq!(audit.usable, 42 * G);

        usage.swapped = 1;
        assert_eq!(
            b.check_usage(&usage),
            Err(MemoryError::SwapNonZero { swapped: 1 })
        );
        assert_eq!(
            b.admit(&usage, Class::Kv, 1),
            Err(MemoryError::SwapNonZero { swapped: 1 })
        );
        assert!(b.audit(&usage, 32 * G).is_err());
    }

    #[test]
    fn usage_arithmetic_checked() {
        let mut usage = Usage::new(1, 2, 3, 4);
        assert_eq!(usage.used().unwrap(), 10);
        usage.add(Class::Kv, 8).unwrap();
        assert_eq!(usage.kv, 10);
        assert_eq!(
            usage.remove(Class::Kv, 11),
            Err(MemoryError::AccountUnderflow {
                class: Class::Kv,
                held: 10,
                freed: 11,
            })
        );
        usage.kv = u64::MAX;
        assert_eq!(
            usage.add(Class::Kv, 1),
            Err(MemoryError::ArithmeticOverflow("usage add"))
        );
        usage.weights = u64::MAX;
        assert_eq!(
            usage.used(),
            Err(MemoryError::ArithmeticOverflow("usage total"))
        );
    }

    #[test]
    fn eviction_order_prefix_after_jit() {
        let mut ledger = EvictionLedger::new();
        let jit_old = ledger
            .insert(Class::Jit, 100, EntryFlags::default())
            .unwrap();
        let jit_new = ledger
            .insert(Class::Jit, 100, EntryFlags::default())
            .unwrap();
        let prefix_old = ledger
            .insert(Class::Prefix, 200, EntryFlags::default())
            .unwrap();
        let prefix_new = ledger
            .insert(Class::Prefix, 200, EntryFlags::default())
            .unwrap();

        assert_eq!(ledger.plan(0).unwrap(), Vec::<u64>::new());
        assert_eq!(ledger.plan(150).unwrap(), vec![jit_old, jit_new]);
        assert_eq!(
            ledger.plan(350).unwrap(),
            vec![jit_old, jit_new, prefix_old]
        );
        assert_eq!(
            ledger.plan(400).unwrap(),
            vec![jit_old, jit_new, prefix_old],
            "exactly 400 bytes is enough"
        );
        assert_eq!(
            ledger.plan(401).unwrap(),
            vec![jit_old, jit_new, prefix_old, prefix_new]
        );

        // Touching the older prefix entry makes the newer one LRU.
        ledger.touch(prefix_old).unwrap();
        assert_eq!(
            ledger.plan(401).unwrap(),
            vec![jit_old, jit_new, prefix_new, prefix_old]
        );

        // JIT is always reclaimed before prefix, even when prefix is older.
        ledger.touch(prefix_new).unwrap();
        assert_eq!(ledger.plan(100).unwrap(), vec![jit_old]);
        let evicted = ledger.evict(300).unwrap();
        assert_eq!(
            evicted.iter().map(|e| e.id).collect::<Vec<_>>(),
            vec![jit_old, jit_new, prefix_old]
        );
        assert_eq!(ledger.used_in(Class::Jit), 0);
        assert_eq!(ledger.used_in(Class::Prefix), 200);
    }

    #[test]
    fn eviction_never_frees_pinned_or_hot() {
        let mut ledger = EvictionLedger::new();
        let pinned = ledger
            .insert(Class::Jit, 100, EntryFlags::pinned())
            .unwrap();
        let hot = ledger
            .insert(Class::Prefix, 100, EntryFlags::hot())
            .unwrap();
        let cold = ledger
            .insert(Class::Prefix, 50, EntryFlags::default())
            .unwrap();

        assert_eq!(ledger.evictable(), 50);
        assert_eq!(ledger.plan(50).unwrap(), vec![cold]);
        assert_eq!(
            ledger.plan(51),
            Err(MemoryError::CannotEvict {
                need: 51,
                freeable: 50,
            })
        );

        let evicted = ledger.evict(50).unwrap();
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].id, cold);
        assert!(ledger.contains(pinned));
        assert!(ledger.contains(hot));
        assert_eq!(ledger.used(), 200);

        // Marking the last cold entry hot also makes it un-evictable.
        let other = ledger
            .insert(Class::Jit, 10, EntryFlags::default())
            .unwrap();
        ledger.set_hot(other, true).unwrap();
        assert_eq!(
            ledger.plan(1),
            Err(MemoryError::CannotEvict {
                need: 1,
                freeable: 0,
            })
        );

        // Explicit removal is allowed regardless of protection.
        assert_eq!(ledger.remove(pinned).unwrap(), 100);
        assert!(!ledger.contains(pinned));
        assert_eq!(
            ledger.plan(1),
            Err(MemoryError::CannotEvict {
                need: 1,
                freeable: 0,
            })
        );
    }

    #[test]
    fn ledger_rejects_non_evictable_classes() {
        let mut ledger = EvictionLedger::new();
        assert_eq!(
            ledger.insert(Class::Weights, 1, EntryFlags::default()),
            Err(MemoryError::NotEvictable(Class::Weights))
        );
        assert_eq!(
            ledger.insert(Class::Kv, 1, EntryFlags::default()),
            Err(MemoryError::NotEvictable(Class::Kv))
        );
        assert_eq!(
            ledger.insert(Class::Jit, 0, EntryFlags::default()),
            Err(MemoryError::InvalidConfig("empty eviction entry"))
        );
        assert_eq!(ledger.touch(99), Err(MemoryError::UnknownEntry { id: 99 }));
    }

    #[test]
    fn hot_expert_accounting_and_pinning() {
        let layout = ExpertLayout::new(2, 4, 1024, 256).unwrap();
        assert_eq!(layout.offset(ExpertId { layer: 0, index: 0 }).unwrap(), 0);
        assert_eq!(layout.offset(ExpertId { layer: 0, index: 3 }).unwrap(), 768);
        assert_eq!(
            layout.offset(ExpertId { layer: 1, index: 2 }).unwrap(),
            1536
        );
        assert_eq!(
            layout.offset(ExpertId { layer: 2, index: 0 }),
            Err(MemoryError::ExpertOutOfRange { layer: 2, index: 0 })
        );

        let mut hot = HotExpertSet::new(2, 4, 256, 3).unwrap();
        let a = ExpertId { layer: 0, index: 0 };
        let b = ExpertId { layer: 0, index: 1 };
        let c = ExpertId { layer: 0, index: 2 };
        let d = ExpertId { layer: 0, index: 3 };
        hot.observe(&[a, b, c]).unwrap();
        assert_eq!(hot.len(), 3);
        assert_eq!(hot.hot_bytes().unwrap(), 768);
        assert_eq!(hot.entries()[0].id, c);

        hot.pin(a).unwrap();
        assert_eq!(hot.pinned_bytes().unwrap(), 256);
        // a is pinned and LRU; b must go instead.
        hot.observe(&[d]).unwrap();
        assert_eq!(hot.len(), 3);
        assert!(hot.contains(a));
        assert!(!hot.contains(b));
        assert!(hot.contains(c));
        assert!(hot.contains(d));

        assert_eq!(
            hot.observe(&[ExpertId { layer: 0, index: 4 }]),
            Err(MemoryError::ExpertOutOfRange { layer: 0, index: 4 })
        );

        hot.pin(c).unwrap();
        hot.pin(d).unwrap();
        let before = hot.entries().to_vec();
        assert_eq!(
            hot.observe(&[b]),
            Err(MemoryError::HotSetFull {
                capacity: 3,
                missing: 1,
                evictable: 0,
            })
        );
        assert_eq!(
            hot.entries(),
            before.as_slice(),
            "failed observe must not mutate"
        );

        let plan = hot.plan(&layout, PrefetchPriority::Urgent).unwrap();
        assert_eq!(plan.len(), 3);
        assert_eq!(plan.total_bytes().unwrap(), 768);
        // Sorted by offset: a (0), c (512), d (768).
        assert_eq!(plan.ops()[0].expert, a);
        assert_eq!(plan.ops()[2].expert, d);
        assert_eq!(plan.ops()[0].priority, PrefetchPriority::Urgent);
        assert!(plan.ops().iter().all(|op| op.len == 256));
    }

    #[test]
    fn wired_limit_policy() {
        let limit = WiredLimit {
            max_bytes: 1000,
            policy: WirePolicy::WeightsAndHot,
        };
        assert_eq!(limit.target(200, 768).unwrap(), 968);
        assert_eq!(
            limit.target(200, 900),
            Err(MemoryError::WiredExceeded {
                wired: 1100,
                limit: 1000,
            })
        );
        assert_eq!(
            limit.target(1001, 0).unwrap_err(),
            MemoryError::WiredExceeded {
                wired: 1001,
                limit: 1000,
            }
        );

        let off = WiredLimit {
            max_bytes: 0,
            policy: WirePolicy::Off,
        };
        assert_eq!(off.target(999, 999).unwrap(), 0);

        let b = MemoryBudget::for_device(DeviceProfile::Gb48).unwrap();
        let mut hot = HotExpertSet::new(2, 4, 5 * G / 2, 2).unwrap();
        hot.observe(&[
            ExpertId { layer: 0, index: 0 },
            ExpertId { layer: 0, index: 1 },
        ])
        .unwrap();
        // The default policy wires weights only.
        assert_eq!(hot.admit_wired(&b.wired(), 32 * G).unwrap(), 32 * G);
        let and_hot = WiredLimit {
            max_bytes: 36 * G,
            policy: WirePolicy::WeightsAndHot,
        };
        assert_eq!(
            hot.admit_wired(&and_hot, 32 * G),
            Err(MemoryError::WiredExceeded {
                wired: 37 * G,
                limit: 36 * G,
            })
        );
    }

    #[test]
    fn prefetch_plan_order_coalesce_and_admission() {
        let layout = ExpertLayout::new(1, 4, 4096, 256).unwrap();
        let mut plan = PrefetchPlan::new();
        plan.push_expert(
            &layout,
            ExpertId { layer: 0, index: 1 },
            PrefetchPriority::Urgent,
        )
        .unwrap();
        plan.push_expert(
            &layout,
            ExpertId { layer: 0, index: 0 },
            PrefetchPriority::Urgent,
        )
        .unwrap();
        plan.push_expert(
            &layout,
            ExpertId { layer: 0, index: 2 },
            PrefetchPriority::Urgent,
        )
        .unwrap();
        plan.push_expert(
            &layout,
            ExpertId { layer: 0, index: 3 },
            PrefetchPriority::Background,
        )
        .unwrap();
        assert_eq!(plan.total_bytes().unwrap(), 1024);

        plan.sort();
        assert_eq!(plan.ops()[0].expert, ExpertId { layer: 0, index: 0 });
        assert_eq!(plan.ops()[1].expert, ExpertId { layer: 0, index: 1 });
        assert_eq!(plan.ops()[2].expert, ExpertId { layer: 0, index: 2 });
        assert_eq!(plan.ops()[3].expert, ExpertId { layer: 0, index: 3 });

        plan.coalesce().unwrap();
        assert_eq!(plan.len(), 2, "urgent experts 0..3 form one contiguous run");
        assert_eq!(plan.total_bytes().unwrap(), 1024);
        assert_eq!(plan.ops()[0].offset, 0);
        assert_eq!(plan.ops()[0].len, 768);
        assert_eq!(plan.ops()[0].priority, PrefetchPriority::Urgent);
        assert_eq!(plan.ops()[1].len, 256);

        // Staging is admitted against the JIT scratch cap only.
        let b = MemoryBudget::for_device(DeviceProfile::Gb48).unwrap();
        let usage = b.initial_usage();
        assert_eq!(plan.admit(&b, &usage).unwrap(), 1024);
        let mut full = usage;
        full.jit = b.cap(Class::Jit);
        assert_eq!(
            plan.admit(&b, &full),
            Err(MemoryError::OverBudget {
                class: Class::Jit,
                requested: b.cap(Class::Jit) + 1024,
                cap: b.cap(Class::Jit),
            })
        );

        // Empty and overflowing reads fail closed.
        assert_eq!(
            plan.push(PrefetchOp {
                expert: ExpertId { layer: 0, index: 0 },
                offset: 0,
                len: 0,
                priority: PrefetchPriority::Normal,
            }),
            Err(MemoryError::EmptyRead)
        );
        assert_eq!(
            plan.push(PrefetchOp {
                expert: ExpertId { layer: 0, index: 0 },
                offset: u64::MAX - 1,
                len: 2,
                priority: PrefetchPriority::Normal,
            }),
            Err(MemoryError::ArithmeticOverflow("prefetch end"))
        );
        assert_eq!(plan.total_bytes().unwrap(), 1024);
    }

    #[test]
    fn expert_layout_validated() {
        assert!(ExpertLayout::new(0, 4, 1024, 256).is_err());
        assert!(ExpertLayout::new(1, 0, 1024, 256).is_err());
        assert!(ExpertLayout::new(1, 4, 0, 256).is_err());
        assert!(ExpertLayout::new(1, 4, 1024, 0).is_err());
        assert_eq!(
            ExpertLayout::new(1, 4, 1000, 256),
            Err(MemoryError::InvalidConfig(
                "expert payload exceeds layer_stride"
            ))
        );
        assert!(ExpertLayout::new(1, 4, 1024, 256).is_ok());
        let id = ExpertId { layer: 0, index: 1 };
        assert_eq!(
            ExpertLayout::new(1, 4, 1024, 256)
                .unwrap()
                .offset(id)
                .unwrap(),
            256
        );
    }

    /// Deterministic xorshift64* generator for the randomized property test.
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed | 1)
        }

        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x.wrapping_mul(0x2545_f491_4f6c_dd1d)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    #[test]
    fn property_random_allocations_keep_invariants() {
        let budget = MemoryBudget::for_device(DeviceProfile::Gb8).unwrap();
        let mut usage = budget.initial_usage();
        let mut ledger = EvictionLedger::new();
        let mut rng = Rng::new(0x9e37_79b9_7f4a_7c15);
        let mut protected: Vec<u64> = Vec::new();
        let mut accepted = 0u32;
        let mut rejected = 0u32;

        for step in 0..3000 {
            if step % 7 == 0 && !ledger.entries().is_empty() {
                let entries = ledger.entries();
                let id = entries[rng.below(entries.len() as u64) as usize].id;
                ledger.touch(id).unwrap();
            }
            match rng.below(4) {
                0 | 1 => {
                    let class = match rng.below(3) {
                        0 => Class::Kv,
                        1 => Class::Prefix,
                        _ => Class::Jit,
                    };
                    let bytes = 1 + rng.below(8 * M);
                    match budget.admit(&usage, class, bytes) {
                        Ok(()) => {
                            usage.add(class, bytes).unwrap();
                            if class.is_evictable() {
                                let mut flags = EntryFlags::default();
                                if rng.below(4) == 0 {
                                    flags.pinned = true;
                                }
                                if rng.below(4) == 0 {
                                    flags.hot = true;
                                }
                                let id = ledger.insert(class, bytes, flags).unwrap();
                                if flags.pinned || flags.hot {
                                    protected.push(id);
                                }
                            }
                            accepted += 1;
                        }
                        Err(MemoryError::OverBudget { .. }) => rejected += 1,
                        Err(err) => panic!("unexpected admission error: {err}"),
                    }
                }
                _ => {
                    let need = rng.below(16 * M);
                    match ledger.evict(need) {
                        Ok(entries) => {
                            for entry in entries {
                                assert!(!entry.pinned && !entry.hot, "evicted a protected entry");
                                usage.remove(entry.class, entry.bytes).unwrap();
                            }
                        }
                        Err(MemoryError::CannotEvict { .. }) => {}
                        Err(err) => panic!("unexpected eviction error: {err}"),
                    }
                }
            }

            budget.check_usage(&usage).unwrap();
            assert!(budget.audit(&usage, budget.cap(Class::Weights)).is_ok());
            assert_eq!(ledger.used_in(Class::Prefix), usage.prefix);
            assert_eq!(ledger.used_in(Class::Jit), usage.jit);
            assert_eq!(usage.swapped, 0);
            assert!(usage.prefix <= budget.cap(Class::Prefix));
            assert!(usage.jit <= budget.cap(Class::Jit));
            assert!(usage.kv <= budget.cap(Class::Kv));
            for &id in &protected {
                assert!(ledger.contains(id), "protected entry {id} disappeared");
            }
        }

        assert!(accepted > 0, "random run admitted nothing");
        assert!(rejected > 0, "random run never exercised rejection");
        assert!(!protected.is_empty(), "random run never protected an entry");
        // Every protected entry is still resident and still protected.
        for entry in ledger.entries() {
            if protected.contains(&entry.id) {
                assert!(entry.pinned || entry.hot);
            }
        }
    }

    #[test]
    fn property_random_eviction_matches_brute_force() {
        let mut rng = Rng::new(0xdead_beef_cafe_f00d);
        let mut ledger = EvictionLedger::new();
        for i in 0..64 {
            let class = if i % 2 == 0 {
                Class::Jit
            } else {
                Class::Prefix
            };
            let mut flags = EntryFlags::default();
            if rng.below(5) == 0 {
                flags.pinned = true;
            }
            if rng.below(5) == 0 {
                flags.hot = true;
            }
            ledger.insert(class, 1 + rng.below(64), flags).unwrap();
        }
        for _ in 0..8 {
            let entries = ledger.entries();
            let id = entries[rng.below(entries.len() as u64) as usize].id;
            ledger.touch(id).unwrap();
        }

        for need in 1..=ledger.evictable() {
            let plan = ledger.plan(need).unwrap();
            // Brute force: repeatedly take the minimum (rank, recency, id)
            // among evictable entries.
            let mut pool: Vec<EvictionEntry> = ledger
                .entries()
                .iter()
                .filter(|e| e.is_evictable())
                .cloned()
                .collect();
            let mut expected = Vec::new();
            let mut freed = 0u64;
            while freed < need {
                let idx = pool
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, e)| (e.class.eviction_rank(), e.recency, e.id))
                    .map(|(i, _)| i)
                    .unwrap();
                let entry = pool.remove(idx);
                freed += entry.bytes;
                expected.push(entry.id);
            }
            assert_eq!(plan, expected, "plan disagrees with brute force for {need}");
        }
    }

    #[test]
    fn pread_descriptors_align_and_coalesce() {
        let mut prefetch = PrefetchPlan::new();
        prefetch
            .push(PrefetchOp {
                expert: ExpertId { layer: 0, index: 0 },
                offset: 100,
                len: 50,
                priority: PrefetchPriority::Normal,
            })
            .unwrap();
        let aligned = prefetch.preads(64, 0).unwrap();
        assert_eq!(
            aligned.ops(),
            &[PreadOp {
                offset: 64,
                len: 128
            }]
        );
        assert_eq!(aligned.total_bytes().unwrap(), 128);
        assert_eq!(aligned.ops()[0].offset % 64, 0);
        assert_eq!(aligned.ops()[0].end().unwrap() % 64, 0);

        let mut gap = PreadPlan::new();
        gap.push(0, 64).unwrap();
        gap.push(100, 50).unwrap();
        let mut merged = gap.clone();
        merged.coalesce(64).unwrap();
        assert_eq!(
            merged.ops(),
            &[PreadOp {
                offset: 0,
                len: 150
            }]
        );
        let mut split = gap.clone();
        split.coalesce(0).unwrap();
        assert_eq!(split.len(), 2);
        assert_eq!(split.total_bytes().unwrap(), 114);

        let mut idempotent = merged.clone();
        idempotent.coalesce(64).unwrap();
        assert_eq!(idempotent, merged);

        // Overlapping ranges merge even with no gap.
        let mut overlap = PreadPlan::new();
        overlap.push(0, 100).unwrap();
        overlap.push(50, 100).unwrap();
        overlap.coalesce(0).unwrap();
        assert_eq!(
            overlap.ops(),
            &[PreadOp {
                offset: 0,
                len: 150
            }]
        );

        // Alignment must be a power of two; zero reads and overflow fail closed.
        assert_eq!(
            prefetch.preads(48, 0),
            Err(MemoryError::InvalidConfig(
                "pread alignment must be a power of two"
            ))
        );
        assert_eq!(
            prefetch.preads(0, 0),
            Err(MemoryError::InvalidConfig(
                "pread alignment must be a power of two"
            ))
        );
        assert_eq!(PreadPlan::new().push(0, 0), Err(MemoryError::EmptyRead));
        assert_eq!(
            PreadPlan::new().push(u64::MAX, 1),
            Err(MemoryError::ArithmeticOverflow("pread end"))
        );

        let mut near = PrefetchPlan::new();
        near.push(PrefetchOp {
            expert: ExpertId { layer: 0, index: 0 },
            offset: u64::MAX - 8,
            len: 8,
            priority: PrefetchPriority::Normal,
        })
        .unwrap();
        assert_eq!(
            near.preads(64, 0),
            Err(MemoryError::ArithmeticOverflow("pread align"))
        );
    }

    #[test]
    fn layer_prefetch_schedule_order() {
        let layout = ExpertLayout::new(3, 4, 4 * 256, 256).unwrap();
        let mut hot = HotExpertSet::new(3, 4, 256, 8).unwrap();
        hot.observe(&[
            ExpertId { layer: 2, index: 0 },
            ExpertId { layer: 1, index: 0 },
            ExpertId { layer: 1, index: 1 },
            ExpertId { layer: 0, index: 3 },
        ])
        .unwrap();

        let schedule = LayerPrefetchSchedule::new(layout, 1).unwrap();
        let budget = MemoryBudget::for_device(DeviceProfile::Gb8).unwrap();
        let usage = budget.initial_usage();
        let plan = schedule.plan(1, &hot, &budget, &usage).unwrap();

        assert_eq!(
            plan.waves().iter().map(|w| w.layer).collect::<Vec<_>>(),
            vec![1, 2, 0],
            "waves are ordered by distance from the current layer"
        );
        assert_eq!(plan.waves()[0].distance, 0);
        assert_eq!(plan.waves()[0].priority, PrefetchPriority::Urgent);
        assert_eq!(plan.waves()[1].priority, PrefetchPriority::Normal);
        assert_eq!(plan.waves()[2].priority, PrefetchPriority::Background);
        assert_eq!(plan.waves()[0].bytes, 512);
        assert_eq!(plan.waves()[0].ops.len(), 1, "contiguous experts coalesce");
        assert_eq!(plan.staged_bytes(), 1024);
        assert_eq!(plan.staged_bytes(), hot.hot_bytes().unwrap());
        assert_eq!(plan.total_bytes().unwrap(), 1024);

        // The whole schedule is one JIT admission, fail closed and zero-swap clean.
        assert_eq!(
            schedule.plan(3, &hot, &budget, &usage),
            Err(MemoryError::ExpertOutOfRange { layer: 3, index: 0 })
        );
        let mut swapped = usage;
        swapped.swapped = 1;
        assert_eq!(
            schedule.plan(1, &hot, &budget, &swapped),
            Err(MemoryError::SwapNonZero { swapped: 1 })
        );
        let tight = MemoryBudget::new(
            1024,
            0,
            0,
            0,
            0,
            1000,
            WiredLimit {
                max_bytes: 1024,
                policy: WirePolicy::Off,
            },
        )
        .unwrap();
        assert!(matches!(
            schedule.plan(1, &hot, &tight, &tight.initial_usage()),
            Err(MemoryError::OverBudget {
                class: Class::Jit,
                ..
            })
        ));

        // Config and grid mismatches fail closed.
        assert!(LayerPrefetchSchedule::new(layout, 0).is_err());
        let other_grid = HotExpertSet::new(2, 4, 256, 4).unwrap();
        assert!(schedule.plan(0, &other_grid, &budget, &usage).is_err());
        let other_size = HotExpertSet::new(3, 4, 128, 4).unwrap();
        assert!(schedule.plan(0, &other_size, &budget, &usage).is_err());
    }

    #[test]
    fn hot_expert_offload_admission() {
        let mut hot = HotExpertSet::new(2, 4, 256, 4).unwrap();
        let a = ExpertId { layer: 0, index: 0 };
        let b = ExpertId { layer: 0, index: 1 };
        let c = ExpertId { layer: 0, index: 2 };
        let d = ExpertId { layer: 0, index: 3 };
        hot.observe(&[a, b, c, d]).unwrap();
        // Recency is d, c, b, a; d is hot and pinned.
        hot.pin(d).unwrap();
        assert_eq!(hot.unpinned_bytes().unwrap(), 768);

        let admission = OffloadAdmission::new(4).unwrap();
        let plan = admission.plan(&hot, 256).unwrap();
        assert_eq!(
            plan.offloaded(),
            &[a],
            "least recently observed unpinned first"
        );
        assert_eq!(plan.freed(), 256);
        let wider = admission.plan(&hot, 512).unwrap();
        assert_eq!(wider.offloaded(), &[a, b]);
        assert_eq!(wider.freed(), 512);

        hot.apply_offload(&plan).unwrap();
        assert_eq!(hot.len(), 3);
        assert!(hot.contains(d), "pinned hot expert stays resident");
        assert!(!hot.contains(a));
        assert_eq!(hot.hot_bytes().unwrap(), 768);

        // The policy cap is part of admission, not just of selection.
        let one = OffloadAdmission::new(1).unwrap();
        assert_eq!(
            one.plan(&hot, 512),
            Err(MemoryError::CannotOffload {
                need: 512,
                freeable: 256,
            })
        );

        // Pin everything left: nothing is admissible.
        hot.pin(b).unwrap();
        hot.pin(c).unwrap();
        assert_eq!(
            admission.plan(&hot, 1),
            Err(MemoryError::CannotOffload {
                need: 1,
                freeable: 0,
            })
        );

        // A plan touching a pinned, unknown, or mispriced expert is rejected whole.
        let pinned_plan = OffloadPlan {
            offloaded: vec![d],
            freed: 256,
        };
        assert_eq!(
            hot.apply_offload(&pinned_plan),
            Err(MemoryError::OffloadMismatch { freed: 256 })
        );
        let ghost = OffloadPlan {
            offloaded: vec![ExpertId { layer: 1, index: 0 }],
            freed: 256,
        };
        assert_eq!(
            hot.apply_offload(&ghost),
            Err(MemoryError::OffloadMismatch { freed: 256 })
        );
        let wrong_size = OffloadPlan {
            offloaded: vec![b],
            freed: 128,
        };
        assert_eq!(
            hot.apply_offload(&wrong_size),
            Err(MemoryError::OffloadMismatch { freed: 128 })
        );
        let duplicate = OffloadPlan {
            offloaded: vec![b, b],
            freed: 512,
        };
        assert_eq!(
            hot.apply_offload(&duplicate),
            Err(MemoryError::OffloadMismatch { freed: 512 })
        );
        assert_eq!(hot.len(), 3);
        assert!(OffloadAdmission::new(0).is_err());
    }

    #[test]
    fn spill_block_roundtrip_and_corruption() {
        let mut log = SpillLog::new(1 * M).unwrap();
        let a = SpillBlock::new(1, 7, 0, 4, vec![1, 2, 3, 4]);
        let b = SpillBlock::new(2, 7, 4, 2, vec![5, 6]);
        let c = SpillBlock::new(3, 9, 0, 1, vec![9]);
        assert_eq!(log.append(&a).unwrap(), 0);
        log.append(&b).unwrap();
        log.append(&c).unwrap();
        assert_eq!(log.len(), 3);
        assert_eq!(log.records(), 3);
        assert!(log.byte_len() > 3 * SPILL_BODY_FIXED as u64);
        assert_eq!(
            log.decode_all().unwrap(),
            vec![a.clone(), b.clone(), c.clone()]
        );

        // Sequence numbers must strictly increase.
        assert_eq!(
            log.append(&SpillBlock::new(3, 9, 1, 1, vec![0])),
            Err(MemoryError::SpillSequence { last: 3, next: 3 })
        );

        // A flipped payload byte breaks the checksum; a damaged magic or short
        // record is rejected before decoding.
        let mut checksum = log.clone();
        checksum.bytes[SPILL_HEADER_LEN + 2] ^= 0x01;
        assert!(matches!(
            checksum.decode_all(),
            Err(MemoryError::SpillChecksum { at: 0, .. })
        ));
        let mut magic = log.clone();
        magic.bytes[0] = b'X';
        assert_eq!(magic.decode_all(), Err(MemoryError::SpillCorrupt { at: 0 }));
        let mut truncated = log.clone();
        truncated.bytes.truncate(truncated.bytes.len() - 2);
        assert!(matches!(
            truncated.decode_all(),
            Err(MemoryError::SpillTruncated { .. })
        ));
        let mut short_body = log.clone();
        short_body.bytes[4..8].copy_from_slice(&(SPILL_BODY_FIXED as u32 - 1).to_le_bytes());
        assert_eq!(
            short_body.decode_all(),
            Err(MemoryError::SpillCorrupt { at: 0 })
        );

        // Byte budget and configuration fail closed without writing.
        let mut tiny = SpillLog::new(16).unwrap();
        assert!(matches!(
            tiny.append(&a),
            Err(MemoryError::SpillFull { .. })
        ));
        assert_eq!(tiny.records(), 0);
        assert_eq!(tiny.byte_len(), 0);
        assert_eq!(
            SpillLog::new(0),
            Err(MemoryError::InvalidConfig("spill max_bytes = 0"))
        );
        assert_eq!(log.max_bytes(), 1 * M);

        // Empty payloads are valid blocks.
        let mut empty = SpillLog::new(1 * M).unwrap();
        empty
            .append(&SpillBlock::new(1, 0, 0, 0, Vec::new()))
            .unwrap();
        assert_eq!(empty.decode_all().unwrap()[0].payload, Vec::<u8>::new());
    }

    #[test]
    fn spill_compaction_reclaims_superseded_blocks() {
        let mut log = SpillLog::new(1 * M).unwrap();
        log.append(&SpillBlock::new(1, 7, 0, 4, vec![1; 4]))
            .unwrap();
        log.append(&SpillBlock::new(2, 8, 0, 2, vec![2; 2]))
            .unwrap();
        log.append(&SpillBlock::new(3, 7, 4, 4, vec![3; 4]))
            .unwrap();

        let before = log.byte_len();
        let report = log.compact().unwrap();
        assert_eq!(report.dropped, 1);
        assert_eq!(report.kept, 2);
        assert_eq!(report.after, log.byte_len());
        assert!(report.after < report.before);
        assert_eq!(report.reclaimed(), before - log.byte_len());

        let decoded = log.decode_all().unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].sequence_id, 8);
        assert_eq!(decoded[1].sequence_id, 7);
        assert_eq!(decoded[1].payload, vec![3; 4], "latest spill state wins");
        assert_eq!(log.records(), 2);

        // Compaction is idempotent and the log stays appendable.
        let again = log.compact().unwrap();
        assert_eq!(again.dropped, 0);
        assert_eq!(again.after, report.after);
        log.append(&SpillBlock::new(4, 9, 0, 1, vec![4])).unwrap();
        assert_eq!(log.decode_all().unwrap().len(), 3);
    }

    #[test]
    fn artifact_store_keys_and_eviction() {
        let mut store = ArtifactStore::new(1000).unwrap();
        let k1 = ArtifactKey::new(0, 1);
        let k2 = ArtifactKey::new(0, 2);
        let k3 = ArtifactKey::new(0, 3);
        let k4 = ArtifactKey::new(1, 4);
        store.insert(k1, 300).unwrap();
        store.insert(k2, 300).unwrap();
        store.insert(k3, 300).unwrap();
        assert_eq!(store.used(), 900);
        assert_eq!(store.free(), 100);

        store.touch(k1).unwrap();
        assert_eq!(store.evict(300).unwrap(), vec![k2]);
        assert_eq!(store.used(), 600);
        assert!(store.contains(k1) && store.contains(k3) && !store.contains(k2));
        assert_eq!(store.evict(300).unwrap(), vec![k3], "k1 was touched");
        assert_eq!(store.used(), 300);

        // Pinned artifacts are never evicted, and an impossible insert is atomic.
        store.pin(k1, true).unwrap();
        assert_eq!(
            store.evict(1),
            Err(MemoryError::ArtifactEvictionBlocked {
                need: 1,
                freeable: 0,
            })
        );
        assert_eq!(
            store.insert(k4, 800),
            Err(MemoryError::ArtifactEvictionBlocked {
                need: 100,
                freeable: 0,
            })
        );
        assert_eq!(store.used(), 300);
        assert_eq!(store.freeable().unwrap(), 0);

        // Unpinning makes room; insertion evicts automatically.
        store.pin(k1, false).unwrap();
        store.insert(k4, 800).unwrap();
        assert_eq!(store.used(), 800);
        assert!(!store.contains(k1));
        assert!(store.contains(k4));

        // Keys are unique, non-empty, and must exist to be touched.
        assert_eq!(
            store.insert(k4, 1),
            Err(MemoryError::ArtifactExists {
                namespace: 1,
                id: 4,
            })
        );
        assert_eq!(
            store.insert(ArtifactKey::new(2, 9), 0),
            Err(MemoryError::InvalidConfig("artifact size = 0"))
        );
        let missing = ArtifactKey::new(9, 9);
        assert_eq!(
            store.touch(missing),
            Err(MemoryError::ArtifactMissing {
                namespace: 9,
                id: 9,
            })
        );
        assert_eq!(
            store.remove(missing),
            Err(MemoryError::ArtifactMissing {
                namespace: 9,
                id: 9,
            })
        );
        assert_eq!(store.remove(k4).unwrap(), 800);
        assert_eq!(store.used(), 0);
        assert!(ArtifactStore::new(0).is_err());
    }

    #[test]
    fn plans_scale_across_8_16_48() {
        for profile in DeviceProfile::ALL {
            let budget = MemoryBudget::for_device(profile).unwrap();
            let usage = budget.initial_usage();
            let jit = budget.cap(Class::Jit);
            let (total, expected_jit) = match profile {
                DeviceProfile::Gb8 => (8 * G, 3 * G / 4),
                DeviceProfile::Gb16 => (16 * G, 3 * G / 2),
                DeviceProfile::Gb48 => (48 * G, 5 * G / 2),
            };
            assert_eq!(budget.total(), total);
            assert_eq!(jit, expected_jit);

            let stride = jit / 16;
            let layout = ExpertLayout::new(4, 4, 4 * stride, stride).unwrap();
            let mut hot = HotExpertSet::new(4, 4, stride, 8).unwrap();
            hot.observe(&[
                ExpertId { layer: 0, index: 0 },
                ExpertId { layer: 0, index: 1 },
                ExpertId { layer: 1, index: 0 },
                ExpertId { layer: 2, index: 0 },
            ])
            .unwrap();
            let schedule = LayerPrefetchSchedule::new(layout, 1).unwrap();
            let plan = schedule.plan(0, &hot, &budget, &usage).unwrap();
            assert_eq!(plan.staged_bytes(), 4 * stride);
            assert_eq!(plan.staged_bytes(), hot.hot_bytes().unwrap());
            assert!(plan.staged_bytes() <= jit);
            assert_eq!(plan.waves()[0].layer, 0);
            assert_eq!(plan.waves()[0].priority, PrefetchPriority::Urgent);

            // Offload half the residents and restage what is left.
            let admission = OffloadAdmission::new(4).unwrap();
            let offload = admission.plan(&hot, 2 * stride).unwrap();
            assert_eq!(offload.freed(), 2 * stride);
            let mut hot = hot;
            hot.apply_offload(&offload).unwrap();
            assert_eq!(hot.hot_bytes().unwrap(), 2 * stride);
            assert_eq!(
                schedule
                    .plan(0, &hot, &budget, &usage)
                    .unwrap()
                    .staged_bytes(),
                2 * stride
            );

            // The artifact store shares the same JIT ceiling.
            let mut store = ArtifactStore::new(jit).unwrap();
            store.insert(ArtifactKey::new(0, 0), jit / 2).unwrap();
            store.insert(ArtifactKey::new(0, 1), jit / 2).unwrap();
            assert_eq!(store.used(), jit);
            assert_eq!(store.free(), 0);
            store.pin(ArtifactKey::new(0, 0), true).unwrap();
            store.pin(ArtifactKey::new(0, 1), true).unwrap();
            assert_eq!(
                store.insert(ArtifactKey::new(0, 2), 1),
                Err(MemoryError::ArtifactEvictionBlocked {
                    need: 1,
                    freeable: 0,
                })
            );
            store.pin(ArtifactKey::new(0, 0), false).unwrap();
            assert_eq!(store.evict(1).unwrap(), vec![ArtifactKey::new(0, 0)]);

            // A hot set larger than JIT scratch fails closed on every profile.
            let big_stride = jit / 2 + 1;
            let big_layout = ExpertLayout::new(1, 4, 4 * big_stride, big_stride).unwrap();
            let mut big = HotExpertSet::new(1, 4, big_stride, 4).unwrap();
            big.observe(&[
                ExpertId { layer: 0, index: 0 },
                ExpertId { layer: 0, index: 1 },
                ExpertId { layer: 0, index: 2 },
            ])
            .unwrap();
            let big_schedule = LayerPrefetchSchedule::new(big_layout, 1).unwrap();
            assert!(matches!(
                big_schedule.plan(0, &big, &budget, &usage),
                Err(MemoryError::OverBudget {
                    class: Class::Jit,
                    ..
                })
            ));
            assert_eq!(usage.swapped, 0);
            assert_eq!(
                budget
                    .audit(&usage, budget.cap(Class::Weights))
                    .unwrap()
                    .swapped,
                0
            );
        }
    }

    #[test]
    fn property_pread_coalesce_covers_source() {
        let mut rng = Rng::new(0x0bad_c0de_1234_5678);
        for _ in 0..200 {
            let align = 1u64 << rng.below(10);
            let max_gap = rng.below(2048);
            let space = 1u64 << 20;
            let mut prefetch = PrefetchPlan::new();
            let mut ranges = Vec::new();
            for _ in 0..(1 + rng.below(20)) {
                let offset = rng.below(space);
                let len = 1 + rng.below(4096);
                let Some(end) = offset.checked_add(len) else {
                    continue;
                };
                if end > space {
                    continue;
                }
                prefetch
                    .push(PrefetchOp {
                        expert: ExpertId { layer: 0, index: 0 },
                        offset,
                        len,
                        priority: PrefetchPriority::Normal,
                    })
                    .unwrap();
                ranges.push((offset, end));
            }

            let plan = prefetch.preads(align, max_gap).unwrap();
            for window in plan.ops().windows(2) {
                let end = window[0].end().unwrap();
                assert!(end <= window[1].offset, "descriptors overlap");
                assert!(
                    window[1].offset > end.saturating_add(max_gap),
                    "mergeable descriptors left split"
                );
            }
            for op in plan.ops() {
                assert_eq!(op.offset % align, 0);
                assert_eq!(op.end().unwrap() % align, 0);
            }
            for (start, end) in ranges {
                assert!(
                    plan.ops()
                        .iter()
                        .any(|op| op.offset <= start && op.end().unwrap() >= end),
                    "source range {start}..{end} not covered"
                );
            }
            let mut again = plan.clone();
            again.coalesce(max_gap).unwrap();
            assert_eq!(again, plan, "coalescing is idempotent");
        }
    }

    #[test]
    fn property_spill_roundtrip_and_compaction() {
        let mut rng = Rng::new(0xfeed_face_9876_5432);
        for _ in 0..40 {
            let mut log = SpillLog::new(1 << 20).unwrap();
            let mut blocks = Vec::new();
            let mut seq = 0u64;
            for _ in 0..rng.below(24) {
                seq += 1;
                let payload_len = rng.below(64) as usize;
                let payload = (0..payload_len).map(|i| (i as u8) ^ (seq as u8)).collect();
                let block = SpillBlock::new(
                    seq,
                    rng.below(4),
                    rng.below(1024) as u32,
                    payload_len as u32,
                    payload,
                );
                log.append(&block).unwrap();
                blocks.push(block);
            }
            assert_eq!(log.decode_all().unwrap(), blocks);
            assert_eq!(log.records(), blocks.len());

            let report = log.compact().unwrap();
            let decoded = log.decode_all().unwrap();
            let mut expected: Vec<SpillBlock> = Vec::new();
            for block in &blocks {
                if let Some(position) = expected
                    .iter()
                    .position(|e| e.sequence_id == block.sequence_id)
                {
                    expected.remove(position);
                }
                expected.push(block.clone());
            }
            assert_eq!(decoded, expected);
            assert_eq!(log.records(), expected.len());
            assert_eq!(report.after, log.byte_len());
            assert!(report.after <= report.before);
            assert_eq!(report.kept, expected.len());
            assert_eq!(report.dropped, blocks.len() - expected.len());
            assert_eq!(report.reclaimed(), report.before - report.after);
        }
    }

    #[test]
    fn property_artifact_store_stays_bounded() {
        let mut rng = Rng::new(0x1234_5678_9abc_def0);
        for _ in 0..20 {
            let cap = 1 + rng.below(4096);
            let mut store = ArtifactStore::new(cap).unwrap();
            let mut next_key = 0u64;
            let mut pinned: Vec<ArtifactKey> = Vec::new();
            for _ in 0..300 {
                match rng.below(6) {
                    0 | 1 | 2 => {
                        let key = ArtifactKey::new(0, next_key);
                        next_key += 1;
                        let bytes = 1 + rng.below(cap);
                        match store.insert(key, bytes) {
                            Ok(()) => assert!(store.contains(key)),
                            Err(MemoryError::ArtifactEvictionBlocked { .. }) => {}
                            Err(err) => panic!("unexpected insert error: {err}"),
                        }
                    }
                    3 => {
                        if !store.entries().is_empty() {
                            let key = store.entries()
                                [rng.below(store.entries().len() as u64) as usize]
                                .key;
                            store.touch(key).unwrap();
                        }
                    }
                    4 => {
                        if !store.entries().is_empty() {
                            let key = store.entries()
                                [rng.below(store.entries().len() as u64) as usize]
                                .key;
                            let flag = !store.get(key).unwrap().pinned;
                            store.pin(key, flag).unwrap();
                            if flag {
                                if !pinned.contains(&key) {
                                    pinned.push(key);
                                }
                            } else {
                                pinned.retain(|k| *k != key);
                            }
                        }
                    }
                    _ => {
                        let need = rng.below(cap + 1);
                        match store.evict(need) {
                            Ok(_) => {}
                            Err(MemoryError::ArtifactEvictionBlocked { .. }) => {}
                            Err(err) => panic!("unexpected eviction error: {err}"),
                        }
                    }
                }

                assert!(store.used() <= cap);
                let mut total = 0u64;
                for entry in store.entries() {
                    total += entry.bytes;
                }
                assert_eq!(store.used(), total);
                for (index, entry) in store.entries().iter().enumerate() {
                    assert!(
                        store.entries()[..index].iter().all(|e| e.key != entry.key),
                        "duplicate artifact key"
                    );
                }
                for key in &pinned {
                    assert!(store.contains(*key), "pinned artifact {key:?} disappeared");
                }
            }
        }
    }
}
