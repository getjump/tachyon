//! Repack descriptors: what a quantized checkpoint maps onto, without doing it.
//!
//! A [`RepackPlan`] is the output of every quant format loader. It records the
//! source tensor, the target dtype/shape, the permutation (identity,
//! transposed or an explicit gather) and the block parameters, plus a stable
//! cache key. No kernel runs and no weight payload is read: the plan is a
//! validated description that the loader can execute or key a cache with.
//!
//! [`RepackPlan::new`] enforces the invariants that make a plan safe to
//! execute: every source byte count matches its header entry, every target
//! stores exactly `logical_elements * bits_per_element` bits, every gather is a
//! bijection of its logical axis, and tensor names are unique on each side.

use std::collections::HashSet;
use std::fmt;

use crate::error::FormatError;
use crate::safetensors::StDtype;

/// Quantization families this crate plans repacks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Gptq,
    Awq,
    Exl2,
    Fp8,
    Nf4,
}

impl Format {
    pub const fn name(self) -> &'static str {
        match self {
            Format::Gptq => "gptq",
            Format::Awq => "awq",
            Format::Exl2 => "exl2",
            Format::Fp8 => "fp8",
            Format::Nf4 => "nf4",
        }
    }

    pub const fn tag(self) -> u8 {
        match self {
            Format::Gptq => 1,
            Format::Awq => 2,
            Format::Exl2 => 3,
            Format::Fp8 => 4,
            Format::Nf4 => 5,
        }
    }
}

impl fmt::Display for Format {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Storage dtype of a repacked tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetDtype {
    F16,
    F32,
    Bf16,
    U8,
    U32,
    F8E4M3,
    F8E5M2,
}

impl TargetDtype {
    pub const fn bit_width(self) -> u8 {
        match self {
            TargetDtype::F16 | TargetDtype::Bf16 => 16,
            TargetDtype::F32 | TargetDtype::U32 => 32,
            TargetDtype::U8 | TargetDtype::F8E4M3 | TargetDtype::F8E5M2 => 8,
        }
    }

    pub const fn byte_width(self) -> u8 {
        self.bit_width() / 8
    }

    pub const fn name(self) -> &'static str {
        match self {
            TargetDtype::F16 => "F16",
            TargetDtype::F32 => "F32",
            TargetDtype::Bf16 => "BF16",
            TargetDtype::U8 => "U8",
            TargetDtype::U32 => "U32",
            TargetDtype::F8E4M3 => "F8_E4M3",
            TargetDtype::F8E5M2 => "F8_E5M2",
        }
    }
}

impl fmt::Display for TargetDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A native quantization block the target can be repacked onto.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QuantTarget {
    /// MLX affine: `group` elements share one scale and one bias.
    Affine { group: u32, bits: u8 },
    /// MLX `mxfp8`: 32 elements, E8M0 scale, 8-bit E4M3 payload.
    Mxfp8,
    /// MLX `nvfp4`: 16 elements, E4M3 scale, 4-bit payload.
    Nvfp4 { group: u32 },
}

impl QuantTarget {
    pub const fn name(self) -> &'static str {
        match self {
            QuantTarget::Affine { .. } => "affine",
            QuantTarget::Mxfp8 => "mxfp8",
            QuantTarget::Nvfp4 { .. } => "nvfp4",
        }
    }

    pub const fn bits(self) -> u8 {
        match self {
            QuantTarget::Affine { bits, .. } => bits,
            QuantTarget::Mxfp8 => 8,
            QuantTarget::Nvfp4 { .. } => 4,
        }
    }

    pub const fn group(self) -> u32 {
        match self {
            QuantTarget::Affine { group, .. } => group,
            QuantTarget::Mxfp8 => 32,
            QuantTarget::Nvfp4 { group } => group,
        }
    }
}

/// How the source maps onto the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PlanMode {
    /// Source blocks map 1:1 onto the target layout; weights are bit-exact.
    ExactRepack(QuantTarget),
    /// Decode to `to`; no quantization step and no drift.
    Dequantize { to: TargetDtype },
    /// Decode then requantize onto `to`; bounded drift.
    Requantize(QuantTarget),
}

impl PlanMode {
    pub const fn is_exact(self) -> bool {
        matches!(self, PlanMode::ExactRepack(_) | PlanMode::Dequantize { .. })
    }

    pub const fn name(self) -> &'static str {
        match self {
            PlanMode::ExactRepack(_) => "exact-repack",
            PlanMode::Dequantize { .. } => "dequantize",
            PlanMode::Requantize(_) => "requantize",
        }
    }
}

/// The logical role a source tensor plays in its module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntryRole {
    Weight,
    Scales,
    ZeroPoints,
    GroupIndex,
    Permutation,
    InversePermutation,
    GroupMap,
    ScaleMax,
    AbsMax,
    QuantMap,
    QuantState,
    Bias,
    InputScale,
    ActivationScale,
}

impl EntryRole {
    pub const fn tag(self) -> u8 {
        match self {
            EntryRole::Weight => 1,
            EntryRole::Scales => 2,
            EntryRole::ZeroPoints => 3,
            EntryRole::GroupIndex => 4,
            EntryRole::Permutation => 5,
            EntryRole::InversePermutation => 6,
            EntryRole::GroupMap => 7,
            EntryRole::ScaleMax => 8,
            EntryRole::AbsMax => 9,
            EntryRole::QuantMap => 10,
            EntryRole::QuantState => 11,
            EntryRole::Bias => 12,
            EntryRole::InputScale => 13,
            EntryRole::ActivationScale => 14,
        }
    }
}

/// How logical elements are reordered when the target is written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Permutation {
    /// Stored order is already target order.
    Identity,
    /// A 2-D logical matrix is transposed (rows and columns swap).
    Transpose2d,
    /// `target[i] = source[indices[i]]` along one logical axis.
    Gather { axis: u32, indices: Vec<u32> },
    /// Transpose a 2-D logical matrix and gather its rows:
    /// `target[o, i] = source[indices[i], o]`.
    TransposeGather { indices: Vec<u32> },
}

impl Permutation {
    pub fn is_identity(&self) -> bool {
        matches!(self, Permutation::Identity)
    }

    /// Number of indices a gather reorders.
    pub fn gather_len(&self) -> Option<usize> {
        match self {
            Permutation::Gather { indices, .. } | Permutation::TransposeGather { indices } => {
                Some(indices.len())
            }
            _ => None,
        }
    }

    /// True when the gather visits every index in `0..len` exactly once.
    pub fn is_bijection(&self) -> bool {
        match self {
            Permutation::Gather { indices, .. } | Permutation::TransposeGather { indices } => {
                is_bijection(indices)
            }
            _ => true,
        }
    }
}

pub(crate) fn is_bijection(indices: &[u32]) -> bool {
    if indices.is_empty() {
        return true;
    }
    let len = indices.len();
    if len > u32::MAX as usize {
        return false;
    }
    let mut seen = vec![false; len];
    for &index in indices {
        let index = index as usize;
        if index >= len || seen[index] {
            return false;
        }
        seen[index] = true;
    }
    true
}

/// Target dtype, shape and logical bit width of one repacked tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetSpec {
    pub dtype: TargetDtype,
    pub shape: Vec<u64>,
    /// Bits of logical value per stored element (`4` for a packed 4-bit
    /// weight stored in `u32`, `16` for an `f16` scale table).
    pub bits_per_element: u8,
}

impl TargetSpec {
    pub fn n_elements(&self) -> Result<u64, FormatError> {
        product(&self.shape, "")
    }

    pub fn n_bytes(&self) -> Result<u64, FormatError> {
        self.n_elements()?
            .checked_mul(u64::from(self.dtype.byte_width()))
            .ok_or(FormatError::Overflow {
                what: "target tensor byte size",
            })
    }
}

/// One source tensor and its target description.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlanEntry {
    /// Safetensors tensor name in the source checkpoint.
    pub source: String,
    pub role: EntryRole,
    pub source_dtype: StDtype,
    /// Stored source shape exactly as the header declares it.
    pub source_shape: Vec<u64>,
    /// Stored source byte count exactly as the header declares it.
    pub source_bytes: u64,
    /// Unpacked logical shape the permutation acts on.
    pub logical_shape: Vec<u64>,
    /// Unpacked element count (`logical_shape` product).
    pub logical_elements: u64,
    /// Tensor name in the repacked artifact.
    pub target_name: String,
    pub target: TargetSpec,
    pub permutation: Permutation,
}

/// Repack description for one linear module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModulePlan {
    /// Module prefix, e.g. `model.layers.0.mlp.down_proj`.
    pub name: String,
    pub in_features: u64,
    pub out_features: u64,
    pub group_size: u32,
    pub bits: u8,
    pub mode: PlanMode,
    pub entries: Vec<PlanEntry>,
}

/// A deterministic, non-cryptographic cache fingerprint.
///
/// The fingerprint covers the format and every source/target name, shape,
/// dtype, block parameter and permutation, so two checkpoints with the same
/// plan bucket together. A real cache key must also include the checkpoint
/// content digest; pass it via [`RepackPlan::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey {
    hi: u64,
    lo: u64,
}

impl CacheKey {
    pub const fn from_parts(hi: u64, lo: u64) -> Self {
        Self { hi, lo }
    }

    pub const fn hi(self) -> u64 {
        self.hi
    }

    pub const fn lo(self) -> u64 {
        self.lo
    }

    pub fn as_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&self.hi.to_le_bytes());
        out[8..].copy_from_slice(&self.lo.to_le_bytes());
        out
    }
}

impl fmt::Display for CacheKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}{:016x}", self.hi, self.lo)
    }
}

/// A validated repack description for a whole checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackPlan {
    format: Format,
    modules: Vec<ModulePlan>,
    cache_key: CacheKey,
    source_digest: Option<[u8; 32]>,
}

impl RepackPlan {
    /// Validate `modules` and derive the cache key.
    pub fn new(
        format: Format,
        modules: Vec<ModulePlan>,
        source_digest: Option<[u8; 32]>,
    ) -> Result<Self, FormatError> {
        validate_modules(&modules)?;
        let mut fingerprint = Fingerprint::new();
        fingerprint.str("tachyon-formats/repack/v1");
        fingerprint.u8(format.tag());
        match source_digest {
            Some(digest) => {
                fingerprint.u8(1);
                for byte in digest {
                    fingerprint.u8(byte);
                }
            }
            None => fingerprint.u8(0),
        }
        for module in &modules {
            fingerprint.str(&module.name);
            fingerprint.u64(module.in_features);
            fingerprint.u64(module.out_features);
            fingerprint.u64(u64::from(module.group_size));
            fingerprint.u8(module.bits);
            fingerprint.u8(module.mode.name().as_bytes()[0]);
            for entry in &module.entries {
                fingerprint.str(&entry.source);
                fingerprint.str(&entry.target_name);
                fingerprint.u8(entry.role.tag());
                fingerprint.str(entry.source_dtype.name());
                fingerprint.shape(&entry.source_shape);
                fingerprint.u64(entry.source_bytes);
                fingerprint.shape(&entry.logical_shape);
                fingerprint.u64(entry.logical_elements);
                fingerprint.str(entry.target.dtype.name());
                fingerprint.shape(&entry.target.shape);
                fingerprint.u8(entry.target.bits_per_element);
                match &entry.permutation {
                    Permutation::Identity => fingerprint.u8(0),
                    Permutation::Transpose2d => fingerprint.u8(1),
                    Permutation::Gather { axis, indices } => {
                        fingerprint.u8(2);
                        fingerprint.u64(u64::from(*axis));
                        fingerprint.indices(indices);
                    }
                    Permutation::TransposeGather { indices } => {
                        fingerprint.u8(3);
                        fingerprint.indices(indices);
                    }
                }
            }
        }
        Ok(Self {
            format,
            modules,
            cache_key: fingerprint.finish(),
            source_digest,
        })
    }

    pub fn format(&self) -> Format {
        self.format
    }

    /// Rebuild the plan with a checkpoint content digest folded into the cache
    /// key.
    pub fn with_source_digest(self, digest: [u8; 32]) -> Result<Self, FormatError> {
        Self::new(self.format, self.modules, Some(digest))
    }

    pub fn modules(&self) -> &[ModulePlan] {
        &self.modules
    }

    pub fn cache_key(&self) -> CacheKey {
        self.cache_key
    }

    pub fn source_digest(&self) -> Option<[u8; 32]> {
        self.source_digest
    }

    pub fn entry_count(&self) -> usize {
        self.modules.iter().map(|module| module.entries.len()).sum()
    }

    pub fn total_source_bytes(&self) -> Result<u64, FormatError> {
        self.modules
            .iter()
            .flat_map(|module| module.entries.iter())
            .try_fold(0u64, |acc, entry| {
                acc.checked_add(entry.source_bytes)
                    .ok_or(FormatError::Overflow {
                        what: "plan source bytes",
                    })
            })
    }

    pub fn total_target_bytes(&self) -> Result<u64, FormatError> {
        self.modules
            .iter()
            .flat_map(|module| module.entries.iter())
            .try_fold(0u64, |acc, entry| {
                acc.checked_add(entry.target.n_bytes()?)
                    .ok_or(FormatError::Overflow {
                        what: "plan target bytes",
                    })
            })
    }

    /// Re-check every invariant; used by property tests and callers that build
    /// plans by hand.
    pub fn validate(&self) -> Result<(), FormatError> {
        validate_modules(&self.modules)
    }
}

fn validate_modules(modules: &[ModulePlan]) -> Result<(), FormatError> {
    if modules.is_empty() {
        return Err(FormatError::PlanInvalid {
            what: "plan has no modules",
        });
    }
    let mut module_names: HashSet<&str> = HashSet::new();
    let mut sources: HashSet<&str> = HashSet::new();
    let mut targets: HashSet<&str> = HashSet::new();
    for module in modules {
        if module.name.is_empty() {
            return Err(FormatError::PlanInvalid {
                what: "module name is empty",
            });
        }
        if !module_names.insert(module.name.as_str()) {
            return Err(FormatError::PlanInvalid {
                what: "duplicate module name",
            });
        }
        if module.in_features == 0 || module.out_features == 0 {
            return Err(FormatError::PlanInvalid {
                what: "module has zero features",
            });
        }
        if module.bits == 0 || module.bits > 8 {
            return Err(FormatError::PlanInvalid {
                what: "module bit width outside 1..=8",
            });
        }
        if module.group_size == 0 {
            return Err(FormatError::PlanInvalid {
                what: "module group size is zero",
            });
        }
        if module.in_features % u64::from(module.group_size) != 0 {
            return Err(FormatError::PlanInvalid {
                what: "module group size does not divide in_features",
            });
        }
        if module.entries.is_empty() {
            return Err(FormatError::PlanInvalid {
                what: "module has no entries",
            });
        }
        for entry in &module.entries {
            if !sources.insert(entry.source.as_str()) {
                return Err(FormatError::PlanInvalid {
                    what: "duplicate source tensor",
                });
            }
            if !targets.insert(entry.target_name.as_str()) {
                return Err(FormatError::PlanInvalid {
                    what: "duplicate target tensor",
                });
            }
            let source_elements = product(&entry.source_shape, &entry.source)?;
            let source_bytes = source_elements
                .checked_mul(u64::from(entry.source_dtype.byte_width()))
                .ok_or(FormatError::Overflow {
                    what: "source tensor byte size",
                })?;
            if source_bytes != entry.source_bytes {
                return Err(FormatError::PlanInvalid {
                    what: "source byte count disagrees with shape and dtype",
                });
            }
            let logical_elements = product(&entry.logical_shape, &entry.source)?;
            if logical_elements != entry.logical_elements {
                return Err(FormatError::PlanInvalid {
                    what: "logical element count disagrees with logical shape",
                });
            }
            let target_elements = entry.target.n_elements()?;
            let target_bits = target_elements
                .checked_mul(u64::from(entry.target.dtype.bit_width()))
                .ok_or(FormatError::Overflow {
                    what: "target tensor bit size",
                })?;
            let logical_bits = entry
                .logical_elements
                .checked_mul(u64::from(entry.target.bits_per_element))
                .ok_or(FormatError::Overflow {
                    what: "logical tensor bit size",
                })?;
            if target_bits != logical_bits {
                return Err(FormatError::PlanInvalid {
                    what: "target stores a different number of bits than the logical tensor",
                });
            }
            match &entry.permutation {
                Permutation::Identity => {}
                Permutation::Transpose2d => {
                    if entry.logical_shape.len() != 2 {
                        return Err(FormatError::PlanInvalid {
                            what: "transpose on a non-2-D logical tensor",
                        });
                    }
                }
                Permutation::Gather { axis, indices } => {
                    let axis = *axis as usize;
                    let extent =
                        *entry
                            .logical_shape
                            .get(axis)
                            .ok_or(FormatError::PlanInvalid {
                                what: "gather axis outside the logical shape",
                            })?;
                    if extent != indices.len() as u64 {
                        return Err(FormatError::PlanInvalid {
                            what: "gather length disagrees with the logical axis",
                        });
                    }
                    if !is_bijection(indices) {
                        return Err(FormatError::PermutationInvalid {
                            name: entry.source.clone(),
                            at: 0,
                        });
                    }
                }
                Permutation::TransposeGather { indices } => {
                    if entry.logical_shape.len() != 2 {
                        return Err(FormatError::PlanInvalid {
                            what: "transpose-gather on a non-2-D logical tensor",
                        });
                    }
                    if entry.logical_shape[0] != indices.len() as u64 {
                        return Err(FormatError::PlanInvalid {
                            what: "transpose-gather length disagrees with the row count",
                        });
                    }
                    if !is_bijection(indices) {
                        return Err(FormatError::PermutationInvalid {
                            name: entry.source.clone(),
                            at: 0,
                        });
                    }
                }
            }
        }
    }
    Ok(())
}

fn product(shape: &[u64], name: &str) -> Result<u64, FormatError> {
    shape
        .iter()
        .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| FormatError::TensorShapeOverflow {
            name: name.to_owned(),
        })
}

/// FNV-1a over a second independent mixing function.
struct Fingerprint {
    a: u64,
    b: u64,
}

impl Fingerprint {
    fn new() -> Self {
        Self {
            a: 0xcbf2_9ce4_8422_2325,
            b: 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn u8(&mut self, byte: u8) {
        self.a = (self.a ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        self.b = (self.b ^ u64::from(byte).wrapping_add(0x9e37_79b9_7f4a_7c15))
            .rotate_left(5)
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }

    fn u64(&mut self, value: u64) {
        for byte in value.to_le_bytes() {
            self.u8(byte);
        }
    }

    fn str(&mut self, value: &str) {
        self.u64(value.len() as u64);
        for byte in value.bytes() {
            self.u8(byte);
        }
    }

    fn shape(&mut self, shape: &[u64]) {
        self.u64(shape.len() as u64);
        for &dim in shape {
            self.u64(dim);
        }
    }

    fn indices(&mut self, indices: &[u32]) {
        self.u64(indices.len() as u64);
        for &index in indices {
            self.u64(u64::from(index));
        }
    }

    fn finish(&self) -> CacheKey {
        // One more avalanche step so nearby plans do not share high bits.
        let hi = self.a ^ self.b.rotate_left(17);
        let lo = self.b ^ self.a.rotate_left(31);
        CacheKey {
            hi: mix(hi),
            lo: mix(lo),
        }
    }
}

fn mix(mut value: u64) -> u64 {
    value ^= value >> 33;
    value = value.wrapping_mul(0xff51_afd7_ed55_8ccd);
    value ^= value >> 33;
    value = value.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    value ^ (value >> 33)
}
