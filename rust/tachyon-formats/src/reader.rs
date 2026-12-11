use crate::MAX_STRING_LEN;
use crate::error::GgufError;
use crate::gguf::Endianness;

macro_rules! fixed {
    ($name:ident, $ty:ty, $n:expr) => {
        pub(crate) fn $name(&mut self, field: &'static str) -> Result<$ty, GgufError> {
            let src = self.take($n, field)?;
            let mut arr = [0u8; $n];
            arr.copy_from_slice(src);
            Ok(match self.endian {
                Endianness::Little => <$ty>::from_le_bytes(arr),
                Endianness::Big => <$ty>::from_be_bytes(arr),
            })
        }
    };
}

/// Bounds-checked cursor over the whole file.
///
/// `pos` is always `<= buf.len()`: [`Reader::take`] advances it only after the
/// range has been validated, so slicing never panics.
pub(crate) struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
    endian: Endianness,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            endian: Endianness::Little,
        }
    }

    pub(crate) fn set_endian(&mut self, endian: Endianness) {
        self.endian = endian;
    }

    pub(crate) fn position(&self) -> usize {
        self.pos
    }

    pub(crate) fn remaining_bytes(&self) -> u64 {
        (self.buf.len() - self.pos) as u64
    }

    pub(crate) fn take(&mut self, n: usize, field: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::Overflow { what: field })?;
        if end > self.buf.len() {
            return Err(GgufError::Truncated {
                field,
                at: self.pos,
                need: n as u64,
                remaining: self.remaining_bytes(),
            });
        }
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    pub(crate) fn u8(&mut self, field: &'static str) -> Result<u8, GgufError> {
        Ok(self.take(1, field)?[0])
    }

    fixed!(i8, i8, 1);
    fixed!(u16, u16, 2);
    fixed!(i16, i16, 2);
    fixed!(u32, u32, 4);
    fixed!(i32, i32, 4);
    fixed!(u64, u64, 8);
    fixed!(i64, i64, 8);
    fixed!(f32, f32, 4);
    fixed!(f64, f64, 8);

    /// Length-prefixed UTF-8 string, borrowed from the source buffer.
    pub(crate) fn string(&mut self, field: &'static str) -> Result<&'a str, GgufError> {
        let len = self.u64(field)?;
        if len > MAX_STRING_LEN {
            return Err(GgufError::StringTooLong {
                len,
                max: MAX_STRING_LEN,
            });
        }
        let n = usize::try_from(len).map_err(|_| GgufError::Overflow { what: field })?;
        let bytes = self.take(n, field)?;
        std::str::from_utf8(bytes).map_err(|e| GgufError::InvalidUtf8 {
            field,
            valid_up_to: e.valid_up_to(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn take_never_advances_on_truncation() {
        let mut r = Reader::new(&[1, 2, 3]);
        r.set_endian(Endianness::Little);
        assert_eq!(r.u8("tag").unwrap(), 1);
        assert_eq!(
            r.take(4, "block").unwrap_err(),
            GgufError::Truncated {
                field: "block",
                at: 1,
                need: 4,
                remaining: 2,
            }
        );
        assert_eq!(r.position(), 1);
        assert_eq!(r.take(2, "rest").unwrap(), &[2, 3]);
    }
}
