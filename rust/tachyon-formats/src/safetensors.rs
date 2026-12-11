//! Safe `safetensors` header parser.
//!
//! A safetensors file is an 8-byte little-endian header length, a JSON header
//! of that length and the concatenated tensor payload. [`SafeTensors::parse`]
//! validates the whole header without touching tensor payloads: dtype names,
//! rank and shape products, duplicate names, `data_offsets` ordering and
//! storage-size agreement, and every tensor extent against the data section.
//! The tensor index borrows names from the input buffer.
//!
//! The payload is never read by this module; callers that need a tensor use
//! [`SafeTensors::data`], which returns a slice already proven in bounds.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::error::FormatError;
use crate::json::{self, Json};
use crate::reader::Reader;

/// Maximum accepted header length. No real header is close; this only bounds a
/// corrupt length before it is allocated against.
pub const MAX_HEADER_BYTES: u64 = 64 << 20;

/// Maximum number of tensor descriptors.
pub const MAX_TENSORS: u64 = 1 << 20;

/// Maximum number of `__metadata__` entries.
pub const MAX_METADATA: u64 = 1 << 16;

/// Maximum tensor rank accepted. Real checkpoints use at most 5.
pub const MAX_TENSOR_DIMS: usize = 8;

/// A safetensors element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StDtype {
    F64,
    F32,
    F16,
    Bf16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    Bool,
    F8E4M3,
    F8E5M2,
}

impl StDtype {
    /// Map the header `dtype` string. Unknown spellings are rejected, never
    /// guessed, because their element width drives every bounds check.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => StDtype::F64,
            "F32" => StDtype::F32,
            "F16" => StDtype::F16,
            "BF16" => StDtype::Bf16,
            "I64" => StDtype::I64,
            "I32" => StDtype::I32,
            "I16" => StDtype::I16,
            "I8" => StDtype::I8,
            "U64" => StDtype::U64,
            "U32" => StDtype::U32,
            "U16" => StDtype::U16,
            "U8" => StDtype::U8,
            "BOOL" => StDtype::Bool,
            "F8_E4M3" => StDtype::F8E4M3,
            "F8_E5M2" => StDtype::F8E5M2,
            _ => return None,
        })
    }

    pub const fn name(self) -> &'static str {
        match self {
            StDtype::F64 => "F64",
            StDtype::F32 => "F32",
            StDtype::F16 => "F16",
            StDtype::Bf16 => "BF16",
            StDtype::I64 => "I64",
            StDtype::I32 => "I32",
            StDtype::I16 => "I16",
            StDtype::I8 => "I8",
            StDtype::U64 => "U64",
            StDtype::U32 => "U32",
            StDtype::U16 => "U16",
            StDtype::U8 => "U8",
            StDtype::Bool => "BOOL",
            StDtype::F8E4M3 => "F8_E4M3",
            StDtype::F8E5M2 => "F8_E5M2",
        }
    }

    pub const fn byte_width(self) -> u8 {
        match self {
            StDtype::F64 | StDtype::I64 | StDtype::U64 => 8,
            StDtype::F32 | StDtype::I32 | StDtype::U32 => 4,
            StDtype::F16 | StDtype::Bf16 | StDtype::I16 | StDtype::U16 => 2,
            StDtype::I8 | StDtype::U8 | StDtype::Bool | StDtype::F8E4M3 | StDtype::F8E5M2 => 1,
        }
    }

    pub const fn bit_width(self) -> u8 {
        self.byte_width() * 8
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            StDtype::F64
                | StDtype::F32
                | StDtype::F16
                | StDtype::Bf16
                | StDtype::F8E4M3
                | StDtype::F8E5M2
        )
    }

    pub const fn is_fp8(self) -> bool {
        matches!(self, StDtype::F8E4M3 | StDtype::F8E5M2)
    }
}

impl fmt::Display for StDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One tensor descriptor from the safetensors header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StTensor<'a> {
    name: &'a str,
    dtype: StDtype,
    shape: Vec<u64>,
    begin: u64,
    end: u64,
    n_elements: u64,
    n_bytes: u64,
    data_offset: usize,
}

impl<'a> StTensor<'a> {
    pub fn name(&self) -> &'a str {
        self.name
    }

    pub fn dtype(&self) -> StDtype {
        self.dtype
    }

    pub fn shape(&self) -> &[u64] {
        &self.shape
    }

    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Element count of the declared shape (1 for a scalar).
    pub fn n_elements(&self) -> u64 {
        self.n_elements
    }

    /// Stored byte count.
    pub fn n_bytes(&self) -> u64 {
        self.n_bytes
    }

    /// Relative `data_offsets[0]` as stored in the header.
    pub fn begin(&self) -> u64 {
        self.begin
    }

    /// Relative `data_offsets[1]` as stored in the header.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// Absolute offset of the first payload byte in the file.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }
}

/// A validated safetensors file borrowing tensor names and payload bytes.
#[derive(Clone)]
pub struct SafeTensors<'a> {
    buf: &'a [u8],
    header_len: u64,
    data_start: usize,
    tensors: Vec<StTensor<'a>>,
    index: HashMap<&'a str, usize>,
    metadata: Vec<(&'a str, Cow<'a, str>)>,
}

impl fmt::Debug for SafeTensors<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafeTensors")
            .field("header_len", &self.header_len)
            .field("data_start", &self.data_start)
            .field("tensor_count", &self.tensors.len())
            .field("metadata_count", &self.metadata.len())
            .field("file_len", &self.buf.len())
            .finish()
    }
}

impl<'a> SafeTensors<'a> {
    /// Parse and validate a whole in-memory safetensors image.
    pub fn parse(buf: &'a [u8]) -> Result<Self, FormatError> {
        let mut reader = Reader::new(buf);
        let header_len = reader
            .u64("safetensors header length")
            .map_err(FormatError::from)?;
        if header_len > MAX_HEADER_BYTES {
            return Err(FormatError::HeaderTooLarge {
                len: header_len,
                max: MAX_HEADER_BYTES,
            });
        }
        let header_len_usize = usize::try_from(header_len).map_err(|_| FormatError::Overflow {
            what: "safetensors header length",
        })?;
        let header_bytes = reader
            .take(header_len_usize, "safetensors header")
            .map_err(FormatError::from)?;
        let data_start = reader.position();
        let header = std::str::from_utf8(header_bytes).map_err(|e| FormatError::InvalidUtf8 {
            field: "safetensors header",
            valid_up_to: e.valid_up_to(),
        })?;
        let document = json::parse(header).map_err(|e| FormatError::InvalidJson {
            at: e.at,
            what: e.what,
        })?;
        let entries = document.as_object().ok_or(FormatError::InvalidJson {
            at: 0,
            what: "safetensors header must be a JSON object",
        })?;

        let data_len = (buf.len() - data_start) as u64;
        let mut tensors: Vec<StTensor<'a>> = Vec::new();
        let mut index: HashMap<&'a str, usize> = HashMap::new();
        let mut metadata: Vec<(&'a str, Cow<'a, str>)> = Vec::new();
        let mut metadata_keys: HashSet<&'a str> = HashSet::new();
        let mut saw_metadata = false;

        for (key, value) in entries {
            let key_ref = borrowed_key(key).ok_or(FormatError::InvalidField {
                field: "safetensors header",
                what: "escaped tensor names are not supported",
            })?;
            if key_ref == "__metadata__" {
                if saw_metadata {
                    return Err(FormatError::DuplicateMetadataKey(key_ref.to_owned()));
                }
                saw_metadata = true;
                let fields = value.as_object().ok_or(FormatError::InvalidField {
                    field: "__metadata__",
                    what: "must be an object of strings",
                })?;
                if fields.len() as u64 > MAX_METADATA {
                    return Err(FormatError::TooManyMetadata {
                        count: fields.len() as u64,
                        max: MAX_METADATA,
                    });
                }
                for (name, entry) in fields {
                    let name_ref = borrowed_key(name).ok_or(FormatError::InvalidField {
                        field: "__metadata__",
                        what: "escaped metadata keys are not supported",
                    })?;
                    let text = entry.as_str().ok_or(FormatError::InvalidField {
                        field: "__metadata__",
                        what: "metadata values must be strings",
                    })?;
                    if text.len() as u64 > crate::MAX_STRING_LEN {
                        return Err(FormatError::StringTooLong {
                            len: text.len() as u64,
                            max: crate::MAX_STRING_LEN,
                        });
                    }
                    if !metadata_keys.insert(name_ref) {
                        return Err(FormatError::DuplicateMetadataKey(name_ref.to_owned()));
                    }
                    metadata.push((name_ref, Cow::Owned(text.to_owned())));
                }
                continue;
            }

            let tensor = parse_tensor(key_ref, value, data_start, data_len)?;
            if index.contains_key(tensor.name) {
                return Err(FormatError::DuplicateTensorName(tensor.name.to_owned()));
            }
            if tensors.len() as u64 >= MAX_TENSORS {
                return Err(FormatError::TooManyTensors {
                    count: (tensors.len() as u64) + 1,
                    max: MAX_TENSORS,
                });
            }
            index.insert(tensor.name, tensors.len());
            tensors.push(tensor);
        }

        Ok(Self {
            buf,
            header_len,
            data_start,
            tensors,
            index,
            metadata,
        })
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.buf
    }

    /// Header length in bytes, excluding the 8-byte prefix.
    pub fn header_len(&self) -> u64 {
        self.header_len
    }

    /// Absolute offset of the first data byte (`8 + header_len`).
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    pub fn data_len(&self) -> u64 {
        (self.buf.len() - self.data_start) as u64
    }

    pub fn tensors(&self) -> &[StTensor<'a>] {
        &self.tensors
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn names(&self) -> impl Iterator<Item = &'a str> + '_ {
        self.tensors.iter().map(|tensor| tensor.name)
    }

    pub fn tensor(&self, name: &str) -> Option<&StTensor<'a>> {
        self.index.get(name).map(|&index| &self.tensors[index])
    }

    pub fn metadata(&self) -> &[(&'a str, Cow<'a, str>)] {
        &self.metadata
    }

    pub fn get_metadata(&self, key: &str) -> Option<&str> {
        self.metadata
            .iter()
            .find(|(name, _)| *name == key)
            .map(|(_, value)| value.as_ref())
    }

    /// Payload bytes of a named tensor, or `None` if it does not exist.
    pub fn data(&self, name: &str) -> Option<&'a [u8]> {
        let tensor = self.tensor(name)?;
        self.data_at(tensor)
    }

    /// Payload bytes of a tensor descriptor.
    pub fn data_at(&self, tensor: &StTensor<'a>) -> Option<&'a [u8]> {
        let end = tensor
            .data_offset
            .checked_add(usize::try_from(tensor.n_bytes).ok()?)?;
        self.buf.get(tensor.data_offset..end)
    }
}

impl<'a> TryFrom<&'a [u8]> for SafeTensors<'a> {
    type Error = FormatError;

    fn try_from(bytes: &'a [u8]) -> Result<Self, Self::Error> {
        Self::parse(bytes)
    }
}

fn borrowed_key<'s, 'a>(key: &'s Cow<'a, str>) -> Option<&'a str> {
    if let Cow::Borrowed(name) = key {
        Some(*name)
    } else {
        None
    }
}

fn parse_tensor<'a>(
    name: &'a str,
    value: &Json<'a>,
    data_start: usize,
    data_len: u64,
) -> Result<StTensor<'a>, FormatError> {
    let object = value.as_object().ok_or(FormatError::InvalidField {
        field: "tensor",
        what: "must be an object",
    })?;

    let mut dtype = None;
    let mut shape = None;
    let mut offsets = None;
    for (key, entry) in object {
        match key.as_ref() {
            "dtype" => {
                if dtype.is_some() {
                    return Err(FormatError::UnexpectedField {
                        field: format!("duplicate dtype in tensor {name:?}"),
                    });
                }
                dtype = Some(entry);
            }
            "shape" => {
                if shape.is_some() {
                    return Err(FormatError::UnexpectedField {
                        field: format!("duplicate shape in tensor {name:?}"),
                    });
                }
                shape = Some(entry);
            }
            "data_offsets" => {
                if offsets.is_some() {
                    return Err(FormatError::UnexpectedField {
                        field: format!("duplicate data_offsets in tensor {name:?}"),
                    });
                }
                offsets = Some(entry);
            }
            other => {
                return Err(FormatError::UnexpectedField {
                    field: format!("tensor {name:?} field {other:?}"),
                });
            }
        }
    }

    let dtype_name = dtype
        .and_then(Json::as_str)
        .ok_or(FormatError::MissingField { field: "dtype" })?;
    let dtype = StDtype::from_name(dtype_name).ok_or_else(|| FormatError::UnknownDtype {
        name: dtype_name.to_owned(),
    })?;

    let shape_values = shape
        .and_then(Json::as_array)
        .ok_or(FormatError::MissingField { field: "shape" })?;
    if shape_values.len() > MAX_TENSOR_DIMS {
        return Err(FormatError::InvalidTensorRank {
            name: name.to_owned(),
            rank: shape_values.len(),
        });
    }
    let mut dims = Vec::with_capacity(shape_values.len());
    for dim in shape_values {
        let value = dim.as_u64().ok_or(FormatError::InvalidField {
            field: "shape",
            what: "dimensions must be non-negative integers",
        })?;
        dims.push(value);
    }
    let n_elements = dims
        .iter()
        .try_fold(1u64, |acc, dim| acc.checked_mul(*dim))
        .ok_or_else(|| FormatError::TensorShapeOverflow {
            name: name.to_owned(),
        })?;
    let n_bytes = n_elements
        .checked_mul(u64::from(dtype.byte_width()))
        .ok_or_else(|| FormatError::TensorShapeOverflow {
            name: name.to_owned(),
        })?;

    let pair = offsets
        .and_then(Json::as_array)
        .ok_or(FormatError::MissingField {
            field: "data_offsets",
        })?;
    if pair.len() != 2 {
        return Err(FormatError::InvalidField {
            field: "data_offsets",
            what: "must hold exactly two integers",
        });
    }
    let begin = pair[0].as_u64().ok_or(FormatError::InvalidField {
        field: "data_offsets",
        what: "offset must be a non-negative integer",
    })?;
    let end = pair[1].as_u64().ok_or(FormatError::InvalidField {
        field: "data_offsets",
        what: "offset must be a non-negative integer",
    })?;
    if begin > end {
        return Err(FormatError::DataOffsetsReversed {
            name: name.to_owned(),
            begin,
            end,
        });
    }
    if end - begin != n_bytes {
        return Err(FormatError::TensorSizeMismatch {
            name: name.to_owned(),
            declared: end - begin,
            computed: n_bytes,
        });
    }
    if end > data_len {
        return Err(FormatError::TensorExtentOutOfBounds {
            name: name.to_owned(),
            begin,
            end,
            available: data_len,
        });
    }
    let data_offset = data_start
        .checked_add(usize::try_from(begin).map_err(|_| FormatError::Overflow {
            what: "tensor data offset",
        })?)
        .ok_or(FormatError::Overflow {
            what: "tensor data offset",
        })?;

    Ok(StTensor {
        name,
        dtype,
        shape: dims,
        begin,
        end,
        n_elements,
        n_bytes,
        data_offset,
    })
}
