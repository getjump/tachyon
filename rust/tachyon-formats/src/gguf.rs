use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::error::GgufError;
use crate::ggml::GgmlType;
use crate::reader::Reader;
use crate::value::{self, GgufValue};
use crate::{
    DEFAULT_ALIGNMENT, MAX_ALIGNMENT, MAX_DIMS, MAX_METADATA_KV, MAX_TENSORS, MAX_VERSION,
    MIN_VERSION,
};

/// Byte order detected from the magic. GGUF is defined little-endian; a
/// byte-swapped file (`FUGG`) is parsed as big-endian.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

/// Minimum encoded size of a metadata entry (empty key + value type).
const MIN_METADATA_ENTRY_BYTES: u64 = 8 + 4;

/// Minimum encoded size of a tensor descriptor (empty name + rank + type +
/// offset).
const MIN_TENSOR_ENTRY_BYTES: u64 = 8 + 4 + 4 + 8;

/// One metadata key and its parsed value.
#[derive(Clone, Debug, PartialEq)]
pub struct MetadataEntry<'a> {
    pub key: &'a str,
    pub value: GgufValue<'a>,
}

/// A tensor descriptor from the header index. Payload bytes live in the data
/// section and are exposed through [`GgufFile::tensor_data`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo<'a> {
    name: &'a str,
    dims: [u64; MAX_DIMS as usize],
    n_dims: u32,
    ggml_type: GgmlType,
    offset: u64,
    n_elements: u64,
    n_bytes: u64,
}

impl<'a> TensorInfo<'a> {
    pub fn name(&self) -> &'a str {
        self.name
    }

    /// Dimensions in GGUF order (fastest varying first, as stored).
    pub fn dims(&self) -> &[u64] {
        &self.dims[..self.n_dims as usize]
    }

    pub fn n_dims(&self) -> u32 {
        self.n_dims
    }

    pub fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Byte offset relative to the start of the data section.
    pub fn offset(&self) -> u64 {
        self.offset
    }

    pub fn n_elements(&self) -> u64 {
        self.n_elements
    }

    /// Payload size derived from the layout table.
    pub fn n_bytes(&self) -> u64 {
        self.n_bytes
    }
}

/// A parsed GGUF file borrowing from the original buffer.
///
/// [`GgufFile::parse`] validates the whole header, every metadata value and
/// every tensor extent, so all accessors below are total and allocation-free
/// after parsing.
pub struct GgufFile<'a> {
    buf: &'a [u8],
    endianness: Endianness,
    version: u32,
    alignment: u64,
    data_offset: usize,
    metadata: Vec<MetadataEntry<'a>>,
    tensors: Vec<TensorInfo<'a>>,
    tensor_index: HashMap<&'a str, usize>,
}

impl fmt::Debug for GgufFile<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("endianness", &self.endianness)
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .field("metadata_count", &self.metadata.len())
            .field("tensor_count", &self.tensors.len())
            .field("file_len", &self.buf.len())
            .finish()
    }
}

impl<'a> GgufFile<'a> {
    /// Parse and fully validate a GGUF image held in memory.
    pub fn parse(buf: &'a [u8]) -> Result<Self, GgufError> {
        let mut reader = Reader::new(buf);

        let magic = reader.take(4, "magic")?;
        let endianness = if magic == crate::MAGIC {
            Endianness::Little
        } else if magic == b"FUGG" {
            Endianness::Big
        } else {
            let mut found = [0u8; 4];
            found.copy_from_slice(magic);
            return Err(GgufError::BadMagic { found });
        };
        reader.set_endian(endianness);

        let version = reader.u32("version")?;
        if !(MIN_VERSION..=MAX_VERSION).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = reader.u64("tensor_count")?;
        let kv_count = reader.u64("metadata_kv_count")?;

        if kv_count > MAX_METADATA_KV {
            return Err(GgufError::TooManyMetadata {
                count: kv_count,
                max: MAX_METADATA_KV,
            });
        }
        if tensor_count > MAX_TENSORS {
            return Err(GgufError::TooManyTensors {
                count: tensor_count,
                max: MAX_TENSORS,
            });
        }

        // A count that cannot possibly fit the remaining bytes is rejected
        // before any allocation is attempted.
        if kv_count > reader.remaining_bytes() / MIN_METADATA_ENTRY_BYTES {
            return Err(GgufError::Truncated {
                field: "metadata key",
                at: reader.position(),
                need: kv_count.saturating_mul(MIN_METADATA_ENTRY_BYTES),
                remaining: reader.remaining_bytes(),
            });
        }
        if tensor_count > reader.remaining_bytes() / MIN_TENSOR_ENTRY_BYTES {
            return Err(GgufError::Truncated {
                field: "tensor name",
                at: reader.position(),
                need: tensor_count.saturating_mul(MIN_TENSOR_ENTRY_BYTES),
                remaining: reader.remaining_bytes(),
            });
        }

        let kv_capacity = usize::try_from(kv_count).map_err(|_| GgufError::Overflow {
            what: "metadata count",
        })?;
        let mut metadata = Vec::with_capacity(kv_capacity);
        let mut seen_keys: HashSet<&'a str> = HashSet::with_capacity(kv_capacity);
        for _ in 0..kv_count {
            let key = reader.string("metadata key")?;
            let value = value::read_value(&mut reader, 0)?;
            if !seen_keys.insert(key) {
                return Err(GgufError::DuplicateMetadataKey(key.to_owned()));
            }
            metadata.push(MetadataEntry { key, value });
        }

        let tensor_capacity = usize::try_from(tensor_count).map_err(|_| GgufError::Overflow {
            what: "tensor count",
        })?;
        let mut tensors: Vec<TensorInfo<'a>> = Vec::with_capacity(tensor_capacity);
        let mut seen_names: HashSet<&'a str> = HashSet::with_capacity(tensor_capacity);
        for _ in 0..tensor_count {
            let name = reader.string("tensor name")?;

            let n_dims = reader.u32("tensor rank")?;
            if n_dims == 0 || n_dims > MAX_DIMS {
                return Err(GgufError::InvalidTensorDims {
                    name: name.to_owned(),
                    n_dims,
                });
            }
            let mut dims = [0u64; MAX_DIMS as usize];
            let mut n_elements: u64 = 1;
            for dim in dims.iter_mut().take(n_dims as usize) {
                let value = reader.u64("tensor dimension")?;
                *dim = value;
                n_elements = n_elements.checked_mul(value).ok_or_else(|| {
                    GgufError::TensorShapeOverflow {
                        name: name.to_owned(),
                    }
                })?;
            }

            let type_id = reader.u32("tensor type")?;
            let ggml_type =
                GgmlType::from_id(type_id).ok_or(GgufError::UnknownTensorType(type_id))?;
            let offset = reader.u64("tensor offset")?;

            let block = ggml_type.block_size();
            if !n_elements.is_multiple_of(block) {
                return Err(GgufError::TensorElementsNotBlockAligned {
                    name: name.to_owned(),
                    nelements: n_elements,
                    block,
                });
            }
            let n_bytes = (n_elements / block)
                .checked_mul(ggml_type.block_bytes())
                .ok_or(GgufError::Overflow {
                    what: "tensor byte size",
                })?;

            if !seen_names.insert(name) {
                return Err(GgufError::DuplicateTensorName(name.to_owned()));
            }
            tensors.push(TensorInfo {
                name,
                dims,
                n_dims,
                ggml_type,
                offset,
                n_elements,
                n_bytes,
            });
        }

        let alignment = alignment_from(&metadata)?;
        let data_offset = align_up(reader.position(), alignment)?;
        if data_offset > buf.len() {
            return Err(GgufError::MissingDataSection {
                required: data_offset as u64,
                actual: buf.len() as u64,
            });
        }

        let data_len = (buf.len() - data_offset) as u64;
        for tensor in &tensors {
            let end = tensor
                .offset
                .checked_add(tensor.n_bytes)
                .ok_or(GgufError::Overflow {
                    what: "tensor extent",
                })?;
            if end > data_len {
                return Err(GgufError::TensorExtentOutOfBounds {
                    name: tensor.name.to_owned(),
                    offset: tensor.offset,
                    len: tensor.n_bytes,
                    available: data_len,
                });
            }
        }

        let mut tensor_index = HashMap::with_capacity(tensors.len());
        for (index, tensor) in tensors.iter().enumerate() {
            tensor_index.insert(tensor.name, index);
        }

        Ok(Self {
            buf,
            endianness,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    /// The validated source buffer.
    pub fn bytes(&self) -> &'a [u8] {
        self.buf
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn endianness(&self) -> Endianness {
        self.endianness
    }

    /// Effective `general.alignment` (default [`DEFAULT_ALIGNMENT`]).
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// Absolute offset of the tensor data section in the buffer.
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    pub fn metadata(&self) -> &[MetadataEntry<'a>] {
        &self.metadata
    }

    pub fn metadata_count(&self) -> usize {
        self.metadata.len()
    }

    /// Metadata value for an exact key match.
    pub fn get_metadata(&self, key: &str) -> Option<&GgufValue<'a>> {
        self.metadata
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| &entry.value)
    }

    pub fn tensors(&self) -> &[TensorInfo<'a>] {
        &self.tensors
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo<'a>> {
        self.tensor_index
            .get(name)
            .map(|&index| &self.tensors[index])
    }

    /// Payload bytes of the named tensor, or `None` if no such tensor exists.
    pub fn tensor_data(&self, name: &str) -> Option<&'a [u8]> {
        let index = *self.tensor_index.get(name)?;
        self.tensor_data_at(index)
    }

    /// Payload bytes of the tensor at `index`, or `None` if out of range.
    pub fn tensor_data_at(&self, index: usize) -> Option<&'a [u8]> {
        let tensor = self.tensors.get(index)?;
        let start = self
            .data_offset
            .checked_add(usize::try_from(tensor.offset).ok()?)?;
        let end = start.checked_add(usize::try_from(tensor.n_bytes).ok()?)?;
        self.buf.get(start..end)
    }
}

impl<'a> TryFrom<&'a [u8]> for GgufFile<'a> {
    type Error = GgufError;

    fn try_from(bytes: &'a [u8]) -> Result<Self, Self::Error> {
        Self::parse(bytes)
    }
}

fn alignment_from(metadata: &[MetadataEntry<'_>]) -> Result<u64, GgufError> {
    let Some(entry) = metadata
        .iter()
        .find(|entry| entry.key == "general.alignment")
    else {
        return Ok(DEFAULT_ALIGNMENT);
    };
    let value = entry
        .value
        .as_u64()
        .ok_or(GgufError::InvalidAlignmentType)?;
    if value == 0 || !value.is_power_of_two() || value > MAX_ALIGNMENT {
        return Err(GgufError::InvalidAlignment(value));
    }
    Ok(value)
}

fn align_up(position: usize, alignment: u64) -> Result<usize, GgufError> {
    let align = usize::try_from(alignment).map_err(|_| GgufError::Overflow {
        what: "data offset",
    })?;
    let remainder = position % align;
    if remainder == 0 {
        return Ok(position);
    }
    position
        .checked_add(align - remainder)
        .ok_or(GgufError::Overflow {
            what: "data offset",
        })
}
