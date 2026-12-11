//! Minimal JSON reader for safetensors headers and quantization configs.
//!
//! The parser accepts RFC 8259 values, bounds nesting depth and value count,
//! rejects control characters and malformed escapes, and keeps number text so
//! integer fields are parsed with checked arithmetic instead of a lossy `f64`
//! round-trip. Strings are borrowed from the source buffer when they contain no
//! escape; escaped strings are decoded into an owned `String`.

use std::borrow::Cow;

use crate::MAX_STRING_LEN;

/// Maximum nesting depth accepted by [`parse`].
pub(crate) const MAX_DEPTH: u32 = 64;

/// Maximum number of JSON values in one document.
pub(crate) const MAX_VALUES: u64 = 1 << 20;

/// A parsed JSON value borrowing up to the source document.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json<'a> {
    Null,
    Bool(bool),
    /// The number's source text (`-0.5e3`), parsed on demand.
    Number(&'a str),
    String(Cow<'a, str>),
    Array(Vec<Json<'a>>),
    Object(Vec<(Cow<'a, str>, Json<'a>)>),
}

impl<'a> Json<'a> {
    /// First value for `key`; later duplicates are ignored by this accessor
    /// (callers that care about duplicates inspect [`Json::as_object`]).
    pub(crate) fn get(&self, key: &str) -> Option<&Json<'a>> {
        match self {
            Json::Object(entries) => entries
                .iter()
                .find(|(name, _)| name.as_ref() == key)
                .map(|(_, value)| value),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(value) => Some(value.as_ref()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(value) => Some(*value),
            _ => None,
        }
    }

    /// Parsed only if the text is a plain unsigned integer.
    pub(crate) fn as_u64(&self) -> Option<u64> {
        let raw = self.number_text()?;
        if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        raw.bytes().try_fold(0u64, |acc, b| {
            acc.checked_mul(10)?.checked_add(u64::from(b - b'0'))
        })
    }

    /// Finite `f64` view of a JSON number.
    pub(crate) fn as_f64(&self) -> Option<f64> {
        let value: f64 = self.number_text()?.parse().ok()?;
        value.is_finite().then_some(value)
    }

    pub(crate) fn as_array(&self) -> Option<&[Json<'a>]> {
        match self {
            Json::Array(values) => Some(values),
            _ => None,
        }
    }

    pub(crate) fn as_object(&self) -> Option<&[(Cow<'a, str>, Json<'a>)]> {
        match self {
            Json::Object(entries) => Some(entries),
            _ => None,
        }
    }

    fn number_text(&self) -> Option<&'a str> {
        match self {
            Json::Number(raw) => Some(raw),
            _ => None,
        }
    }
}

/// A parse failure with the byte offset of the offending input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JsonError {
    pub(crate) at: usize,
    pub(crate) what: &'static str,
}

fn error(at: usize, what: &'static str) -> JsonError {
    JsonError { at, what }
}

/// Parse one JSON document from `src`.
pub(crate) fn parse(src: &str) -> Result<Json<'_>, JsonError> {
    let mut parser = Parser {
        src,
        bytes: src.as_bytes(),
        pos: 0,
        depth: 0,
        values: 0,
    };
    parser.skip_ws();
    let value = parser.value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(error(parser.pos, "trailing bytes after JSON value"));
    }
    Ok(value)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: u32,
    values: u64,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Result<u8, JsonError> {
        self.bytes
            .get(self.pos)
            .copied()
            .ok_or_else(|| error(self.pos, "unexpected end of input"))
    }

    fn expect(&mut self, byte: u8) -> Result<(), JsonError> {
        if self.peek()? == byte {
            self.pos += 1;
            Ok(())
        } else {
            Err(error(self.pos, "unexpected byte"))
        }
    }

    fn skip_ws(&mut self) {
        while matches!(self.bytes.get(self.pos), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn value(&mut self) -> Result<Json<'a>, JsonError> {
        self.values += 1;
        if self.values > MAX_VALUES {
            return Err(error(self.pos, "too many JSON values"));
        }
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            b'"' => Ok(Json::String(self.string()?)),
            b't' => {
                self.literal(b"true")?;
                Ok(Json::Bool(true))
            }
            b'f' => {
                self.literal(b"false")?;
                Ok(Json::Bool(false))
            }
            b'n' => {
                self.literal(b"null")?;
                Ok(Json::Null)
            }
            b'-' | b'0'..=b'9' => self.number(),
            _ => Err(error(self.pos, "unexpected byte")),
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<(), JsonError> {
        if self.bytes[self.pos..].starts_with(word) {
            self.pos += word.len();
            Ok(())
        } else {
            Err(error(self.pos, "invalid literal"))
        }
    }

    fn object(&mut self) -> Result<Json<'a>, JsonError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(error(self.pos, "JSON nesting too deep"));
        }
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek()? == b'}' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.string()?;
            self.skip_ws();
            self.expect(b':')?;
            self.skip_ws();
            let value = self.value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Object(entries));
                }
                _ => return Err(error(self.pos, "expected ',' or '}'")),
            }
        }
    }

    fn array(&mut self) -> Result<Json<'a>, JsonError> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(error(self.pos, "JSON nesting too deep"));
        }
        self.expect(b'[')?;
        let mut values = Vec::new();
        self.skip_ws();
        if self.peek()? == b']' {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Array(values));
        }
        loop {
            self.skip_ws();
            values.push(self.value()?);
            self.skip_ws();
            match self.peek()? {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Array(values));
                }
                _ => return Err(error(self.pos, "expected ',' or ']'")),
            }
        }
    }

    fn number(&mut self) -> Result<Json<'a>, JsonError> {
        let start = self.pos;
        if self.peek()? == b'-' {
            self.pos += 1;
        }
        let int_start = self.pos;
        while matches!(self.peek(), Ok(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err(error(self.pos, "expected digit"));
        }
        let int_digits = &self.bytes[int_start..self.pos];
        if int_digits.len() > 1 && int_digits[0] == b'0' {
            return Err(error(int_start, "leading zero in number"));
        }
        if self.peek() == Ok(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Ok(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(error(self.pos, "expected fraction digit"));
            }
        }
        if matches!(self.peek(), Ok(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Ok(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Ok(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(error(self.pos, "expected exponent digit"));
            }
        }
        Ok(Json::Number(&self.src[start..self.pos]))
    }

    fn string(&mut self) -> Result<Cow<'a, str>, JsonError> {
        self.expect(b'"')?;
        let start = self.pos;
        let mut escaped = false;
        loop {
            let byte = self
                .bytes
                .get(self.pos)
                .copied()
                .ok_or_else(|| error(self.pos, "unterminated string"))?;
            match byte {
                b'"' => {
                    let end = self.pos;
                    self.pos += 1;
                    if (end - start) as u64 > MAX_STRING_LEN {
                        return Err(error(start, "string exceeds length cap"));
                    }
                    if escaped {
                        return Ok(Cow::Owned(self.unescape(start, end)?));
                    }
                    return Ok(Cow::Borrowed(&self.src[start..end]));
                }
                b'\\' => {
                    escaped = true;
                    self.pos += 1;
                    let escape_at = self.pos;
                    let escape = self
                        .bytes
                        .get(self.pos)
                        .copied()
                        .ok_or_else(|| error(self.pos, "unterminated escape"))?;
                    match escape {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.pos += 1,
                        b'u' => {
                            self.pos += 1;
                            for _ in 0..4 {
                                let digit = self
                                    .bytes
                                    .get(self.pos)
                                    .copied()
                                    .ok_or_else(|| error(self.pos, "short \\u escape"))?;
                                if !digit.is_ascii_hexdigit() {
                                    return Err(error(self.pos, "invalid \\u escape"));
                                }
                                self.pos += 1;
                            }
                        }
                        _ => return Err(error(escape_at, "invalid escape")),
                    }
                }
                0x00..=0x1f => return Err(error(self.pos, "control character in string")),
                _ => self.pos += 1,
            }
        }
    }

    /// Decode the escaped string body `src[start..end]`.
    fn unescape(&self, start: usize, end: usize) -> Result<String, JsonError> {
        let mut out = String::with_capacity(end - start);
        let mut chunk = start;
        let mut i = start;
        while i < end {
            if self.bytes[i] != b'\\' {
                i += 1;
                continue;
            }
            out.push_str(&self.src[chunk..i]);
            let escape_at = i;
            let escape = self.bytes[i + 1];
            match escape {
                b'"' => {
                    out.push('"');
                    i += 2;
                }
                b'\\' => {
                    out.push('\\');
                    i += 2;
                }
                b'/' => {
                    out.push('/');
                    i += 2;
                }
                b'b' => {
                    out.push('\u{8}');
                    i += 2;
                }
                b'f' => {
                    out.push('\u{c}');
                    i += 2;
                }
                b'n' => {
                    out.push('\n');
                    i += 2;
                }
                b'r' => {
                    out.push('\r');
                    i += 2;
                }
                b't' => {
                    out.push('\t');
                    i += 2;
                }
                b'u' => {
                    let high = self.hex4(i + 2, end)?;
                    let mut next = i + 6;
                    let code = if (0xd800..=0xdbff).contains(&high) {
                        if self.bytes.get(next) != Some(&b'\\')
                            || self.bytes.get(next + 1) != Some(&b'u')
                        {
                            return Err(error(escape_at, "unpaired surrogate"));
                        }
                        let low = self.hex4(next + 2, end)?;
                        if !(0xdc00..=0xdfff).contains(&low) {
                            return Err(error(next, "unpaired surrogate"));
                        }
                        next += 6;
                        0x1_0000 + ((u32::from(high) - 0xd800) << 10) + (u32::from(low) - 0xdc00)
                    } else if (0xdc00..=0xdfff).contains(&high) {
                        return Err(error(escape_at, "unpaired surrogate"));
                    } else {
                        u32::from(high)
                    };
                    let ch = char::from_u32(code)
                        .ok_or_else(|| error(escape_at, "invalid code point"))?;
                    out.push(ch);
                    i = next;
                }
                _ => return Err(error(escape_at, "invalid escape")),
            }
            chunk = i;
        }
        out.push_str(&self.src[chunk..end]);
        Ok(out)
    }

    fn hex4(&self, at: usize, end: usize) -> Result<u16, JsonError> {
        if at + 4 > end {
            return Err(error(at, "short \\u escape"));
        }
        let mut value = 0u16;
        for offset in 0..4 {
            let byte = self.bytes[at + offset];
            let digit = (byte as char)
                .to_digit(16)
                .ok_or_else(|| error(at + offset, "invalid \\u escape"))?;
            value = (value << 4) | digit as u16;
        }
        Ok(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scalars_and_nesting() {
        assert_eq!(parse("null").unwrap(), Json::Null);
        assert_eq!(parse("true").unwrap(), Json::Bool(true));
        assert_eq!(parse("-12").unwrap(), Json::Number("-12"));
        assert_eq!(parse("3.5").unwrap().as_u64(), None);
        assert_eq!(parse("3.5").unwrap().as_f64(), Some(3.5));
        assert_eq!(
            parse("{\"a\":[1,2,{\"b\":\"c\"}]}").unwrap().get("a"),
            Some(&Json::Array(vec![
                Json::Number("1"),
                Json::Number("2"),
                Json::Object(vec![(Cow::Borrowed("b"), Json::String(Cow::Borrowed("c")))])
            ]))
        );
    }

    #[test]
    fn decodes_escapes_and_surrogates() {
        assert_eq!(
            parse("\"a\\u0041\\n\\ud83d\\ude00\"").unwrap().as_str(),
            Some("aA\n😀")
        );
        assert_eq!(parse("\"\\u0000\"").unwrap().as_str(), Some("\u{0}"));
    }

    #[test]
    fn rejects_malformed_documents() {
        for bad in [
            "",
            "[",
            "{\"a\":}",
            "[1,]",
            "01",
            "1 2",
            "\"\\q\"",
            "\"\\ud800\"",
            "\"\u{0}\"",
            "{\"a\":1",
        ] {
            assert!(parse(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn rejects_deep_nesting_and_huge_counts() {
        let deep = "[".repeat(MAX_DEPTH as usize + 1);
        assert!(parse(&deep).is_err());
        assert_eq!(
            parse("18446744073709551615").unwrap().as_u64(),
            Some(u64::MAX)
        );
        assert_eq!(parse("18446744073709551616").unwrap().as_u64(), None);
    }
}
