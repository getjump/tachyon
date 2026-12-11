use crate::error::GgufError;
use crate::reader::Reader;
use crate::{MAX_ARRAY_DEPTH, MAX_ARRAY_LEN};

/// GGUF metadata value type ids (`gguf_type`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    pub const fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => ValueType::U8,
            1 => ValueType::I8,
            2 => ValueType::U16,
            3 => ValueType::I16,
            4 => ValueType::U32,
            5 => ValueType::I32,
            6 => ValueType::F32,
            7 => ValueType::Bool,
            8 => ValueType::String,
            9 => ValueType::Array,
            10 => ValueType::U64,
            11 => ValueType::I64,
            12 => ValueType::F64,
            _ => return None,
        })
    }

    pub const fn id(self) -> u32 {
        match self {
            ValueType::U8 => 0,
            ValueType::I8 => 1,
            ValueType::U16 => 2,
            ValueType::I16 => 3,
            ValueType::U32 => 4,
            ValueType::I32 => 5,
            ValueType::F32 => 6,
            ValueType::Bool => 7,
            ValueType::String => 8,
            ValueType::Array => 9,
            ValueType::U64 => 10,
            ValueType::I64 => 11,
            ValueType::F64 => 12,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            ValueType::U8 => "u8",
            ValueType::I8 => "i8",
            ValueType::U16 => "u16",
            ValueType::I16 => "i16",
            ValueType::U32 => "u32",
            ValueType::I32 => "i32",
            ValueType::F32 => "f32",
            ValueType::Bool => "bool",
            ValueType::String => "string",
            ValueType::Array => "array",
            ValueType::U64 => "u64",
            ValueType::I64 => "i64",
            ValueType::F64 => "f64",
        }
    }

    /// Smallest encoded size of one element of this type, used to reject array
    /// counts that cannot fit the remaining buffer before allocating.
    pub(crate) const fn min_encoded_bytes(self) -> u64 {
        match self {
            ValueType::U8 | ValueType::I8 | ValueType::Bool => 1,
            ValueType::U16 | ValueType::I16 => 2,
            ValueType::U32 | ValueType::I32 | ValueType::F32 => 4,
            ValueType::U64 | ValueType::I64 | ValueType::F64 => 8,
            ValueType::String => 8,
            ValueType::Array => 12,
        }
    }
}

/// A parsed metadata value. Strings and array elements borrow the input buffer.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue<'a> {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(&'a str),
    Array(Vec<GgufValue<'a>>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl<'a> GgufValue<'a> {
    pub fn value_type(&self) -> ValueType {
        match self {
            GgufValue::U8(_) => ValueType::U8,
            GgufValue::I8(_) => ValueType::I8,
            GgufValue::U16(_) => ValueType::U16,
            GgufValue::I16(_) => ValueType::I16,
            GgufValue::U32(_) => ValueType::U32,
            GgufValue::I32(_) => ValueType::I32,
            GgufValue::F32(_) => ValueType::F32,
            GgufValue::Bool(_) => ValueType::Bool,
            GgufValue::String(_) => ValueType::String,
            GgufValue::Array(_) => ValueType::Array,
            GgufValue::U64(_) => ValueType::U64,
            GgufValue::I64(_) => ValueType::I64,
            GgufValue::F64(_) => ValueType::F64,
        }
    }

    /// Unsigned integer value, if the value is an unsigned integer.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            GgufValue::U8(v) => Some(u64::from(v)),
            GgufValue::U16(v) => Some(u64::from(v)),
            GgufValue::U32(v) => Some(u64::from(v)),
            GgufValue::U64(v) => Some(v),
            _ => None,
        }
    }

    /// Signed integer value, if the value is a signed integer.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            GgufValue::I8(v) => Some(i64::from(v)),
            GgufValue::I16(v) => Some(i64::from(v)),
            GgufValue::I32(v) => Some(i64::from(v)),
            GgufValue::I64(v) => Some(v),
            _ => None,
        }
    }

    /// Floating point value, if the value is `f32` or `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            GgufValue::F32(v) => Some(f64::from(v)),
            GgufValue::F64(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Borrowed string, if the value is a string.
    pub fn as_str(&self) -> Option<&'a str> {
        match self {
            GgufValue::String(v) => Some(v),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue<'a>]> {
        match self {
            GgufValue::Array(v) => Some(v),
            _ => None,
        }
    }
}

/// Read one tagged value (the `type` field is part of the stream).
pub(crate) fn read_value<'a>(
    reader: &mut Reader<'a>,
    depth: u32,
) -> Result<GgufValue<'a>, GgufError> {
    let type_id = reader.u32("metadata value type")?;
    let value_type = ValueType::from_id(type_id).ok_or(GgufError::UnknownValueType(type_id))?;
    read_typed_value(reader, value_type, depth)
}

/// Read one value whose type is known from the enclosing array or key.
pub(crate) fn read_typed_value<'a>(
    reader: &mut Reader<'a>,
    value_type: ValueType,
    depth: u32,
) -> Result<GgufValue<'a>, GgufError> {
    Ok(match value_type {
        ValueType::U8 => GgufValue::U8(reader.u8("u8 value")?),
        ValueType::I8 => GgufValue::I8(reader.i8("i8 value")?),
        ValueType::U16 => GgufValue::U16(reader.u16("u16 value")?),
        ValueType::I16 => GgufValue::I16(reader.i16("i16 value")?),
        ValueType::U32 => GgufValue::U32(reader.u32("u32 value")?),
        ValueType::I32 => GgufValue::I32(reader.i32("i32 value")?),
        ValueType::F32 => GgufValue::F32(reader.f32("f32 value")?),
        ValueType::F64 => GgufValue::F64(reader.f64("f64 value")?),
        ValueType::U64 => GgufValue::U64(reader.u64("u64 value")?),
        ValueType::I64 => GgufValue::I64(reader.i64("i64 value")?),
        ValueType::Bool => match reader.u8("bool value")? {
            0 => GgufValue::Bool(false),
            1 => GgufValue::Bool(true),
            other => return Err(GgufError::InvalidBool(other)),
        },
        ValueType::String => GgufValue::String(reader.string("string value")?),
        ValueType::Array => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::ArrayTooDeep {
                    depth,
                    max: MAX_ARRAY_DEPTH,
                });
            }
            let elem_id = reader.u32("array element type")?;
            let elem_type =
                ValueType::from_id(elem_id).ok_or(GgufError::UnknownValueType(elem_id))?;
            let count = reader.u64("array length")?;
            if count > MAX_ARRAY_LEN {
                return Err(GgufError::TooManyArrayElements {
                    count,
                    max: MAX_ARRAY_LEN,
                });
            }
            let min = elem_type.min_encoded_bytes();
            if count > reader.remaining_bytes() / min {
                return Err(GgufError::Truncated {
                    field: "array elements",
                    at: reader.position(),
                    need: count.saturating_mul(min),
                    remaining: reader.remaining_bytes(),
                });
            }
            let len = usize::try_from(count).map_err(|_| GgufError::Overflow {
                what: "array length",
            })?;
            let mut items = Vec::with_capacity(len);
            for _ in 0..len {
                items.push(read_typed_value(reader, elem_type, depth + 1)?);
            }
            GgufValue::Array(items)
        }
    })
}
