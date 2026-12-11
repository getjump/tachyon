//! Hand-built safetensors fixtures and a malformed/truncated/overflow corpus.
//!
//! The crate has no encoder, so every fixture is assembled byte by byte here;
//! the tests independently pin the on-disk header layout.

#![forbid(unsafe_code)]

use tachyon_formats::{FormatError, MAX_HEADER_BYTES, MAX_TENSOR_DIMS, SafeTensors, StDtype};

// ---------------------------------------------------------------- encoders

struct Spec {
    name: &'static str,
    dtype: &'static str,
    shape: Vec<u64>,
    data: Vec<u8>,
}

fn dtype_size(dtype: &str) -> usize {
    StDtype::from_name(dtype)
        .expect("fixture dtype")
        .byte_width() as usize
}

fn spec(name: &'static str, dtype: &'static str, shape: &[u64]) -> Spec {
    let elements: usize = shape.iter().product::<u64>() as usize;
    Spec {
        name,
        dtype,
        shape: shape.to_vec(),
        data: vec![0u8; elements * dtype_size(dtype)],
    }
}

fn with_data(mut spec: Spec, data: Vec<u8>) -> Spec {
    assert_eq!(spec.data.len(), data.len(), "fixture data length");
    spec.data = data;
    spec
}

fn json_shape(shape: &[u64]) -> String {
    let dims: Vec<String> = shape.iter().map(|dim| dim.to_string()).collect();
    format!("[{}]", dims.join(","))
}

/// Build a valid file: header length, JSON header, concatenated payload.
fn build(specs: &[Spec], metadata: Option<&str>) -> Vec<u8> {
    let mut header = String::from("{");
    let mut first = true;
    if let Some(metadata) = metadata {
        header.push_str("\"__metadata__\":");
        header.push_str(metadata);
        first = false;
    }
    let mut offset = 0usize;
    for spec in specs {
        if !first {
            header.push(',');
        }
        first = false;
        let n = spec.data.len();
        header.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":{},\"data_offsets\":[{},{}]}}",
            spec.name,
            spec.dtype,
            json_shape(&spec.shape),
            offset,
            offset + n
        ));
        offset += n;
    }
    header.push('}');

    let mut out = Vec::with_capacity(8 + header.len() + offset);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for spec in specs {
        out.extend_from_slice(&spec.data);
    }
    out
}

/// A file from a raw header string and a payload of `payload_len` zero bytes.
fn raw(header: &str, payload_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header.len() + payload_len);
    out.extend_from_slice(&(header.len() as u64).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(&vec![0u8; payload_len]);
    out
}

fn one(name: &str, dtype: &str, shape: &str, offsets: &str) -> String {
    format!("{{\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":{offsets}}}}}")
}

// ---------------------------------------------------------------- fixtures

fn two_tensor_file() -> Vec<u8> {
    let first = spec("a.weight", "F32", &[2, 2]);
    let second = with_data(spec("b.weight", "F16", &[3]), vec![1u8; 6]);
    build(&[first, second], Some("{\"format\":\"pt\"}"))
}

// ---------------------------------------------------------------- tests

#[test]
fn parses_header_and_borrows_payload() {
    let bytes = two_tensor_file();
    let file = SafeTensors::parse(&bytes).expect("valid fixture");

    assert_eq!(file.tensor_count(), 2);
    assert_eq!(file.get_metadata("format"), Some("pt"));

    let a = file.tensor("a.weight").expect("a");
    assert_eq!(a.dtype(), StDtype::F32);
    assert_eq!(a.shape(), &[2, 2]);
    assert_eq!(a.n_elements(), 4);
    assert_eq!(a.n_bytes(), 16);
    assert_eq!(a.begin(), 0);
    assert_eq!(a.end(), 16);
    assert_eq!(file.data("a.weight").unwrap().len(), 16);
    assert!(file.data("a.weight").unwrap().iter().all(|&b| b == 0));

    let b = file.tensor("b.weight").expect("b");
    assert_eq!(b.begin(), 16);
    assert_eq!(file.data("b.weight"), Some(&[1u8; 6][..]));
    assert_eq!(file.data_start(), 8 + file.header_len() as usize);
    assert!(file.data("missing").is_none());

    let from_try: SafeTensors<'_> = bytes.as_slice().try_into().expect("TryFrom");
    assert_eq!(from_try.tensor_count(), 2);
}

#[test]
fn accepts_scalar_and_empty_shapes() {
    let scalar = build(&[spec("scalar", "F32", &[])], None);
    let file = SafeTensors::parse(&scalar).expect("scalar");
    assert_eq!(file.tensor("scalar").unwrap().n_elements(), 1);

    let empty = build(&[spec("empty", "F32", &[0])], None);
    let file = SafeTensors::parse(&empty).expect("empty");
    assert_eq!(file.tensor("empty").unwrap().n_elements(), 0);
    assert_eq!(file.data("empty"), Some(&[][..]));
}

#[test]
fn rejects_duplicate_names_and_metadata() {
    let duplicate = raw(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]},\
         \"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[4,8]}}",
        8,
    );
    assert!(matches!(
        SafeTensors::parse(&duplicate),
        Err(FormatError::DuplicateTensorName(_))
    ));

    let duplicate_meta = raw("{\"__metadata__\":{\"a\":\"1\",\"a\":\"2\"}}", 0);
    assert!(matches!(
        SafeTensors::parse(&duplicate_meta),
        Err(FormatError::DuplicateMetadataKey(_))
    ));

    let duplicate_meta_section = raw("{\"__metadata__\":{},\"__metadata__\":{}}", 0);
    assert!(matches!(
        SafeTensors::parse(&duplicate_meta_section),
        Err(FormatError::DuplicateMetadataKey(_))
    ));
}

#[test]
fn rejects_bad_offsets_and_extents() {
    let reversed = raw(&one("a", "F32", "[1]", "[4,0]"), 4);
    assert!(matches!(
        SafeTensors::parse(&reversed),
        Err(FormatError::DataOffsetsReversed { .. })
    ));

    let size_mismatch = raw(&one("a", "F32", "[2]", "[0,4]"), 8);
    assert!(matches!(
        SafeTensors::parse(&size_mismatch),
        Err(FormatError::TensorSizeMismatch { .. })
    ));

    let out_of_bounds = raw(&one("a", "F32", "[2]", "[0,8]"), 4);
    assert!(matches!(
        SafeTensors::parse(&out_of_bounds),
        Err(FormatError::TensorExtentOutOfBounds { .. })
    ));

    let arity = raw(&one("a", "F32", "[1]", "[0]"), 4);
    assert!(matches!(
        SafeTensors::parse(&arity),
        Err(FormatError::InvalidField {
            field: "data_offsets",
            ..
        })
    ));
}

#[test]
fn rejects_bad_shapes_and_dtypes() {
    let unknown_dtype = raw(&one("a", "I4", "[1]", "[0,1]"), 1);
    assert!(matches!(
        SafeTensors::parse(&unknown_dtype),
        Err(FormatError::UnknownDtype { .. })
    ));

    let nine_dims = "[1,1,1,1,1,1,1,1,1]";
    let rank = raw(&one("a", "F32", nine_dims, "[0,4]"), 4);
    assert!(matches!(
        SafeTensors::parse(&rank),
        Err(FormatError::InvalidTensorRank { rank, .. }) if rank == MAX_TENSOR_DIMS + 1
    ));

    let overflow = raw(&one("a", "F32", "[18446744073709551615,2]", "[0,4]"), 4);
    assert!(matches!(
        SafeTensors::parse(&overflow),
        Err(FormatError::TensorShapeOverflow { .. })
    ));

    let negative = raw(&one("a", "F32", "[-1]", "[0,4]"), 4);
    assert!(matches!(
        SafeTensors::parse(&negative),
        Err(FormatError::InvalidField { field: "shape", .. })
    ));

    let float_dim = raw(&one("a", "F32", "[1.5]", "[0,4]"), 4);
    assert!(matches!(
        SafeTensors::parse(&float_dim),
        Err(FormatError::InvalidField { field: "shape", .. })
    ));
}

#[test]
fn rejects_malformed_headers() {
    let not_json = raw("not json", 0);
    assert!(matches!(
        SafeTensors::parse(&not_json),
        Err(FormatError::InvalidJson { .. })
    ));

    let array_root = raw("[1,2]", 0);
    assert!(matches!(
        SafeTensors::parse(&array_root),
        Err(FormatError::InvalidJson { .. })
    ));

    let missing_dtype = raw("{\"a\":{\"shape\":[1],\"data_offsets\":[0,4]}}", 4);
    assert!(matches!(
        SafeTensors::parse(&missing_dtype),
        Err(FormatError::MissingField { field: "dtype" })
    ));

    let extra_field = raw(
        "{\"a\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4],\"x\":1}}",
        4,
    );
    assert!(matches!(
        SafeTensors::parse(&extra_field),
        Err(FormatError::UnexpectedField { .. })
    ));

    let duplicate_field = raw(
        "{\"a\":{\"dtype\":\"F32\",\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
    );
    assert!(matches!(
        SafeTensors::parse(&duplicate_field),
        Err(FormatError::UnexpectedField { .. })
    ));

    let metadata_not_object = raw("{\"__metadata__\":1}", 0);
    assert!(matches!(
        SafeTensors::parse(&metadata_not_object),
        Err(FormatError::InvalidField {
            field: "__metadata__",
            ..
        })
    ));

    let metadata_not_string = raw("{\"__metadata__\":{\"a\":1}}", 0);
    assert!(matches!(
        SafeTensors::parse(&metadata_not_string),
        Err(FormatError::InvalidField {
            field: "__metadata__",
            ..
        })
    ));

    let escaped_name = raw(
        "{\"a\\u0062\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}",
        4,
    );
    assert!(matches!(
        SafeTensors::parse(&escaped_name),
        Err(FormatError::InvalidField { .. })
    ));
}

#[test]
fn rejects_truncated_and_oversized_headers() {
    let short_prefix = vec![0u8; 4];
    assert!(matches!(
        SafeTensors::parse(&short_prefix),
        Err(FormatError::Truncated {
            field: "safetensors header length",
            ..
        })
    ));

    let mut header_longer_than_file = Vec::new();
    header_longer_than_file.extend_from_slice(&64u64.to_le_bytes());
    header_longer_than_file.extend_from_slice(b"{}");
    assert!(matches!(
        SafeTensors::parse(&header_longer_than_file),
        Err(FormatError::Truncated {
            field: "safetensors header",
            ..
        })
    ));

    let mut oversized = Vec::new();
    oversized.extend_from_slice(&(MAX_HEADER_BYTES + 1).to_le_bytes());
    assert!(matches!(
        SafeTensors::parse(&oversized),
        Err(FormatError::HeaderTooLarge { .. })
    ));
}

#[test]
fn empty_header_is_valid() {
    let empty = raw("{}", 0);
    let file = SafeTensors::parse(&empty).expect("empty header");
    assert_eq!(file.tensor_count(), 0);
    assert!(file.metadata().is_empty());
}

// ---------------------------------------------------------------- property

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

#[test]
fn random_bytes_never_panic() {
    let mut rng = Rng::new(0x5afe_7e57);
    for _ in 0..1000 {
        let len = rng.below(256) as usize;
        let bytes: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        let _ = SafeTensors::parse(&bytes);
        tachyon_formats::fuzz_parse_safetensors(&bytes);
    }
}

#[test]
fn mutated_fixtures_never_panic() {
    let base = two_tensor_file();
    let mut rng = Rng::new(0xdead_beef);
    for _ in 0..500 {
        let mut bytes = base.clone();
        let flips = 1 + rng.below(4) as usize;
        for _ in 0..flips {
            let at = rng.below(bytes.len() as u64) as usize;
            bytes[at] ^= 1 << rng.below(8);
        }
        let _ = SafeTensors::parse(&bytes);
        tachyon_formats::fuzz_parse_safetensors(&bytes);
    }
}
