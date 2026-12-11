use std::fmt;

use crate::safetensors::StDtype;

/// Every failure mode of [`crate::GgufFile::parse`].
///
/// Errors carry the field name and, where it is cheap, the offending values.
/// No error variant is produced by a panic path: all input bytes are validated
/// before use.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GgufError {
    /// The buffer ended before `need` bytes could be read for `field`.
    Truncated {
        field: &'static str,
        /// Offset of the first missing byte.
        at: usize,
        /// Bytes required.
        need: u64,
        /// Bytes remaining at `at`.
        remaining: u64,
    },
    /// An arithmetic operation on an untrusted length or offset overflowed.
    Overflow { what: &'static str },
    /// The first four bytes are not `GGUF`.
    BadMagic { found: [u8; 4] },
    /// A GGUF version outside [`crate::MIN_VERSION`]..=[`crate::MAX_VERSION`].
    UnsupportedVersion(u32),
    /// A key or string value exceeds [`crate::MAX_STRING_LEN`].
    StringTooLong { len: u64, max: u64 },
    /// A string is not valid UTF-8.
    InvalidUtf8 {
        field: &'static str,
        valid_up_to: usize,
    },
    /// More metadata key/value pairs than [`crate::MAX_METADATA_KV`].
    TooManyMetadata { count: u64, max: u64 },
    /// More tensors than [`crate::MAX_TENSORS`].
    TooManyTensors { count: u64, max: u64 },
    /// More array elements than [`crate::MAX_ARRAY_LEN`].
    TooManyArrayElements { count: u64, max: u64 },
    /// Metadata arrays nested deeper than [`crate::MAX_ARRAY_DEPTH`].
    ArrayTooDeep { depth: u32, max: u32 },
    /// Metadata value type id is not part of GGUF v2/v3.
    UnknownValueType(u32),
    /// Tensor GGML type id is not in the known layout table.
    UnknownTensorType(u32),
    /// The same metadata key appeared twice.
    DuplicateMetadataKey(String),
    /// The same tensor name appeared twice.
    DuplicateTensorName(String),
    /// Tensor rank is zero or greater than [`crate::MAX_DIMS`].
    InvalidTensorDims { name: String, n_dims: u32 },
    /// The product of the tensor dimensions overflowed `u64`.
    TensorShapeOverflow { name: String },
    /// Element count is not a whole number of quantization blocks.
    TensorElementsNotBlockAligned {
        name: String,
        nelements: u64,
        block: u64,
    },
    /// `general.alignment` is zero, not a power of two, or too large.
    InvalidAlignment(u64),
    /// `general.alignment` is present but not an unsigned integer.
    InvalidAlignmentType,
    /// A bool metadata value is not `0` or `1`.
    InvalidBool(u8),
    /// The aligned data section starts past the end of the buffer.
    MissingDataSection { required: u64, actual: u64 },
    /// A tensor's byte range is not fully inside the data section.
    TensorExtentOutOfBounds {
        name: String,
        offset: u64,
        len: u64,
        available: u64,
    },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::Truncated {
                field,
                at,
                need,
                remaining,
            } => write!(
                f,
                "truncated {field} at offset {at}: need {need} bytes, {remaining} remaining"
            ),
            GgufError::Overflow { what } => write!(f, "arithmetic overflow while reading {what}"),
            GgufError::BadMagic { found } => {
                write!(f, "bad magic {found:02x?}, expected GGUF")
            }
            GgufError::UnsupportedVersion(v) => write!(
                f,
                "unsupported GGUF version {v} (supported: {}..={})",
                crate::MIN_VERSION,
                crate::MAX_VERSION
            ),
            GgufError::StringTooLong { len, max } => {
                write!(f, "string length {len} exceeds cap {max}")
            }
            GgufError::InvalidUtf8 { field, valid_up_to } => {
                write!(f, "invalid UTF-8 in {field} at byte {valid_up_to}")
            }
            GgufError::TooManyMetadata { count, max } => {
                write!(f, "metadata count {count} exceeds cap {max}")
            }
            GgufError::TooManyTensors { count, max } => {
                write!(f, "tensor count {count} exceeds cap {max}")
            }
            GgufError::TooManyArrayElements { count, max } => {
                write!(f, "array length {count} exceeds cap {max}")
            }
            GgufError::ArrayTooDeep { depth, max } => {
                write!(f, "metadata array nesting depth {depth} exceeds cap {max}")
            }
            GgufError::UnknownValueType(t) => write!(f, "unknown metadata value type {t}"),
            GgufError::UnknownTensorType(t) => write!(f, "unknown GGML tensor type {t}"),
            GgufError::DuplicateMetadataKey(k) => write!(f, "duplicate metadata key {k:?}"),
            GgufError::DuplicateTensorName(n) => write!(f, "duplicate tensor name {n:?}"),
            GgufError::InvalidTensorDims { name, n_dims } => write!(
                f,
                "tensor {name:?} has invalid rank {n_dims} (1..={})",
                crate::MAX_DIMS
            ),
            GgufError::TensorShapeOverflow { name } => {
                write!(f, "tensor {name:?} element count overflows u64")
            }
            GgufError::TensorElementsNotBlockAligned {
                name,
                nelements,
                block,
            } => write!(
                f,
                "tensor {name:?} has {nelements} elements, not a multiple of block size {block}"
            ),
            GgufError::InvalidAlignment(v) => write!(f, "invalid general.alignment {v}"),
            GgufError::InvalidAlignmentType => {
                write!(f, "general.alignment is not an unsigned integer")
            }
            GgufError::InvalidBool(v) => write!(f, "bool metadata value {v} is not 0 or 1"),
            GgufError::MissingDataSection { required, actual } => write!(
                f,
                "data section starts at {required}, file is only {actual} bytes"
            ),
            GgufError::TensorExtentOutOfBounds {
                name,
                offset,
                len,
                available,
            } => write!(
                f,
                "tensor {name:?} bytes [{offset}, {offset}+{len}) exceed data section of {available} bytes"
            ),
        }
    }
}

impl std::error::Error for GgufError {}

/// Every failure mode of [`crate::SafeTensors::parse`] and the quantization
/// format planners.
///
/// The conventions match [`GgufError`]: field names are static, untrusted
/// lengths and offsets are reported with their required and available values,
/// and no variant is produced from a panic path.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// The buffer ended before `need` bytes could be read for `field`.
    Truncated {
        field: &'static str,
        /// Offset of the first missing byte.
        at: usize,
        /// Bytes required.
        need: u64,
        /// Bytes remaining at `at`.
        remaining: u64,
    },
    /// An arithmetic operation on an untrusted length or offset overflowed.
    Overflow { what: &'static str },
    /// A string or header exceeds its cap.
    StringTooLong { len: u64, max: u64 },
    /// A string is not valid UTF-8.
    InvalidUtf8 {
        field: &'static str,
        valid_up_to: usize,
    },
    /// The safetensors header length exceeds [`crate::safetensors::MAX_HEADER_BYTES`].
    HeaderTooLarge { len: u64, max: u64 },
    /// The header is not valid JSON.
    InvalidJson { at: usize, what: &'static str },
    /// A required object is not an object.
    NotAnObject { field: &'static str },
    /// A required field is absent.
    MissingField { field: &'static str },
    /// An unexpected field appears in a strict object.
    UnexpectedField { field: String },
    /// A field has the wrong JSON shape or value.
    InvalidField {
        field: &'static str,
        what: &'static str,
    },
    /// A `dtype` string is not a known safetensors dtype.
    UnknownDtype { name: String },
    /// The same tensor name appeared twice.
    DuplicateTensorName(String),
    /// The same metadata key appeared twice.
    DuplicateMetadataKey(String),
    /// More tensors than [`crate::safetensors::MAX_TENSORS`].
    TooManyTensors { count: u64, max: u64 },
    /// More `__metadata__` entries than [`crate::safetensors::MAX_METADATA`].
    TooManyMetadata { count: u64, max: u64 },
    /// A tensor rank exceeds [`crate::safetensors::MAX_TENSOR_DIMS`].
    InvalidTensorRank { name: String, rank: usize },
    /// A tensor has a rank the format does not accept.
    UnexpectedRank {
        name: String,
        expected: usize,
        found: usize,
    },
    /// The product of the tensor shape overflowed `u64`.
    TensorShapeOverflow { name: String },
    /// `data_offsets[0]` is greater than `data_offsets[1]`.
    DataOffsetsReversed { name: String, begin: u64, end: u64 },
    /// The declared `data_offsets` span disagrees with `shape * dtype size`.
    TensorSizeMismatch {
        name: String,
        declared: u64,
        computed: u64,
    },
    /// A tensor's byte range is not fully inside the data section.
    TensorExtentOutOfBounds {
        name: String,
        begin: u64,
        end: u64,
        available: u64,
    },
    /// No recognizable quantization format signature.
    UnknownFormat,
    /// The tensor signatures fit several formats and no config disambiguates.
    AmbiguousFormat { candidates: &'static [&'static str] },
    /// A quantization field names a format this crate does not repack.
    UnsupportedQuantType { field: &'static str, value: String },
    /// A bit width outside the supported range or incompatible with packing.
    UnsupportedBits { bits: u8 },
    /// A group size of zero or above the supported cap.
    UnsupportedGroupSize { group: u32 },
    /// A config field disagrees with what the tensor shapes imply.
    ConfigMismatch {
        field: &'static str,
        expected: String,
        found: String,
    },
    /// A config value required by the format is absent.
    ConfigMissing { field: &'static str },
    /// A module lacks a tensor the format requires.
    MissingTensor { module: String, role: &'static str },
    /// A tensor appears where the format does not allow it.
    UnexpectedTensor { name: String },
    /// A tensor has the wrong dtype.
    UnexpectedDtype {
        name: String,
        expected: &'static str,
        found: StDtype,
    },
    /// A tensor has the wrong shape.
    ShapeMismatch {
        name: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// `in_features` is not divisible by the group size.
    GroupNotDivisible {
        module: String,
        in_features: u64,
        group: u32,
    },
    /// The configured bit width is incompatible with the packed column count.
    BitsIncompatible {
        module: String,
        bits: u8,
        in_features: u64,
        packed_columns: u64,
    },
    /// A group index points outside the group table.
    GroupIndexInvalid {
        module: String,
        index: i64,
        groups: u64,
    },
    /// A group holds a different number of rows than `group_size`.
    GroupCountMismatch {
        module: String,
        group: u64,
        expected: u64,
        found: u64,
    },
    /// A permutation tensor is not a bijection of `0..len`.
    PermutationInvalid { name: String, at: usize },
    /// A permutation tensor and its inverse disagree.
    PermutationMismatch { name: String },
    /// An opaque quant-state blob exceeds its cap.
    QuantStateTooLarge { name: String, len: u64, max: u64 },
    /// A plan invariant failed while the plan was built.
    PlanInvalid { what: &'static str },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Truncated {
                field,
                at,
                need,
                remaining,
            } => write!(
                f,
                "truncated {field} at offset {at}: need {need} bytes, {remaining} remaining"
            ),
            FormatError::Overflow { what } => write!(f, "arithmetic overflow while reading {what}"),
            FormatError::StringTooLong { len, max } => {
                write!(f, "string length {len} exceeds cap {max}")
            }
            FormatError::InvalidUtf8 { field, valid_up_to } => {
                write!(f, "invalid UTF-8 in {field} at byte {valid_up_to}")
            }
            FormatError::HeaderTooLarge { len, max } => {
                write!(f, "safetensors header length {len} exceeds cap {max}")
            }
            FormatError::InvalidJson { at, what } => write!(f, "invalid JSON at byte {at}: {what}"),
            FormatError::NotAnObject { field } => write!(f, "{field} must be a JSON object"),
            FormatError::MissingField { field } => write!(f, "missing required field {field}"),
            FormatError::UnexpectedField { field } => write!(f, "unexpected field {field}"),
            FormatError::InvalidField { field, what } => write!(f, "invalid field {field}: {what}"),
            FormatError::UnknownDtype { name } => write!(f, "unknown safetensors dtype {name:?}"),
            FormatError::DuplicateTensorName(n) => write!(f, "duplicate tensor name {n:?}"),
            FormatError::DuplicateMetadataKey(k) => write!(f, "duplicate metadata key {k:?}"),
            FormatError::TooManyTensors { count, max } => {
                write!(f, "tensor count {count} exceeds cap {max}")
            }
            FormatError::TooManyMetadata { count, max } => {
                write!(f, "metadata count {count} exceeds cap {max}")
            }
            FormatError::InvalidTensorRank { name, rank } => write!(
                f,
                "tensor {name:?} has rank {rank}, exceeding cap {}",
                crate::safetensors::MAX_TENSOR_DIMS
            ),
            FormatError::UnexpectedRank {
                name,
                expected,
                found,
            } => write!(f, "tensor {name:?} has rank {found}, expected {expected}"),
            FormatError::TensorShapeOverflow { name } => {
                write!(f, "tensor {name:?} element count overflows u64")
            }
            FormatError::DataOffsetsReversed { name, begin, end } => write!(
                f,
                "tensor {name:?} has reversed data_offsets [{begin}, {end})"
            ),
            FormatError::TensorSizeMismatch {
                name,
                declared,
                computed,
            } => write!(
                f,
                "tensor {name:?} declares {declared} bytes but shape and dtype need {computed}"
            ),
            FormatError::TensorExtentOutOfBounds {
                name,
                begin,
                end,
                available,
            } => write!(
                f,
                "tensor {name:?} bytes [{begin}, {end}) exceed data section of {available} bytes"
            ),
            FormatError::UnknownFormat => write!(f, "no recognized quantization format"),
            FormatError::AmbiguousFormat { candidates } => write!(
                f,
                "ambiguous quantization format; candidates: {}",
                candidates.join(", ")
            ),
            FormatError::UnsupportedQuantType { field, value } => {
                write!(f, "unsupported {field} value {value:?}")
            }
            FormatError::UnsupportedBits { bits } => write!(f, "unsupported bit width {bits}"),
            FormatError::UnsupportedGroupSize { group } => {
                write!(f, "unsupported group size {group}")
            }
            FormatError::ConfigMismatch {
                field,
                expected,
                found,
            } => write!(f, "config {field} expected {expected}, found {found}"),
            FormatError::ConfigMissing { field } => write!(f, "config is missing {field}"),
            FormatError::MissingTensor { module, role } => {
                write!(f, "module {module:?} is missing {role}")
            }
            FormatError::UnexpectedTensor { name } => {
                write!(f, "unexpected tensor {name:?}")
            }
            FormatError::UnexpectedDtype {
                name,
                expected,
                found,
            } => write!(f, "tensor {name:?} has dtype {found}, expected {expected}"),
            FormatError::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                "tensor {name:?} has shape {found:?}, expected {expected:?}"
            ),
            FormatError::GroupNotDivisible {
                module,
                in_features,
                group,
            } => write!(
                f,
                "module {module:?} has in_features {in_features}, not divisible by group {group}"
            ),
            FormatError::BitsIncompatible {
                module,
                bits,
                in_features,
                packed_columns,
            } => write!(
                f,
                "module {module:?}: {bits} bits do not fit {packed_columns} packed columns over {in_features} inputs"
            ),
            FormatError::GroupIndexInvalid {
                module,
                index,
                groups,
            } => write!(
                f,
                "module {module:?} group index {index} outside 0..{groups}"
            ),
            FormatError::GroupCountMismatch {
                module,
                group,
                expected,
                found,
            } => write!(
                f,
                "module {module:?} group {group} holds {found} rows, expected {expected}"
            ),
            FormatError::PermutationInvalid { name, at } => {
                write!(
                    f,
                    "permutation {name:?} is not a bijection at position {at}"
                )
            }
            FormatError::PermutationMismatch { name } => {
                write!(f, "permutation {name:?} and its inverse disagree")
            }
            FormatError::QuantStateTooLarge { name, len, max } => {
                write!(f, "quant state {name:?} is {len} bytes, cap {max}")
            }
            FormatError::PlanInvalid { what } => write!(f, "invalid repack plan: {what}"),
        }
    }
}

impl std::error::Error for FormatError {}

impl From<GgufError> for FormatError {
    fn from(error: GgufError) -> Self {
        match error {
            GgufError::Truncated {
                field,
                at,
                need,
                remaining,
            } => FormatError::Truncated {
                field,
                at,
                need,
                remaining,
            },
            GgufError::Overflow { what } => FormatError::Overflow { what },
            GgufError::StringTooLong { len, max } => FormatError::StringTooLong { len, max },
            GgufError::InvalidUtf8 { field, valid_up_to } => {
                FormatError::InvalidUtf8 { field, valid_up_to }
            }
            // The bounds-checked reader only produces the variants above.
            _ => FormatError::PlanInvalid {
                what: "unexpected reader error",
            },
        }
    }
}
