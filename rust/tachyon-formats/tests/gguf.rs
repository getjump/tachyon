//! Hand-built GGUF fixtures and a malformed/truncated/overflow corpus.
//!
//! Every fixture below is assembled byte by byte in this file; the crate has no
//! encoder, so the tests independently pin the on-disk format.

#![forbid(unsafe_code)]

use tachyon_formats::{
    DEFAULT_ALIGNMENT, Endianness, GgmlType, GgufError, GgufFile, GgufValue, MAX_ARRAY_LEN,
    MAX_METADATA_KV, MAX_TENSORS,
};

// ---------------------------------------------------------------- encoders

fn put_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, value: f32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Length-prefixed string exactly as GGUF stores it.
fn put_str(out: &mut Vec<u8>, value: &str) {
    put_u64(out, value.len() as u64);
    out.extend_from_slice(value.as_bytes());
}

/// Header: magic, version, tensor count, metadata count.
fn start(version: u32, tensor_count: u64, kv_count: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(b"GGUF");
    put_u32(&mut out, version);
    put_u64(&mut out, tensor_count);
    put_u64(&mut out, kv_count);
    out
}

/// Metadata key plus explicit value type id.
fn kv_key(out: &mut Vec<u8>, key: &str, value_type: u32) {
    put_str(out, key);
    put_u32(out, value_type);
}

fn kv_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    kv_key(out, key, 4);
    put_u32(out, value);
}

fn kv_u64(out: &mut Vec<u8>, key: &str, value: u64) {
    kv_key(out, key, 10);
    put_u64(out, value);
}

fn kv_i64(out: &mut Vec<u8>, key: &str, value: i64) {
    kv_key(out, key, 11);
    out.extend_from_slice(&value.to_le_bytes());
}

fn kv_f64(out: &mut Vec<u8>, key: &str, value: f64) {
    kv_key(out, key, 12);
    out.extend_from_slice(&value.to_le_bytes());
}

fn kv_str(out: &mut Vec<u8>, key: &str, value: &str) {
    kv_key(out, key, 8);
    put_str(out, value);
}

/// Tensor descriptor: name, rank, dims, ggml type id, offset.
fn tensor(out: &mut Vec<u8>, name: &str, dims: &[u64], ggml_type: u32, offset: u64) {
    put_str(out, name);
    put_u32(out, dims.len() as u32);
    for dim in dims {
        put_u64(out, *dim);
    }
    put_u32(out, ggml_type);
    put_u64(out, offset);
}

/// Pad the descriptor section to `alignment`, then append the data section.
fn finish(mut out: Vec<u8>, alignment: usize, data: &[u8]) -> Vec<u8> {
    assert!(alignment > 0, "test fixtures must use positive alignment");
    while !out.len().is_multiple_of(alignment) {
        out.push(0);
    }
    out.extend_from_slice(data);
    out
}

// ---------------------------------------------------------------- fixtures

/// Minimal valid file: alignment + string metadata, one F32 [2,2] tensor.
///
/// Layout: 24-byte header, 33-byte alignment KV, 47-byte name KV,
/// 57-byte tensor descriptor, padding to 192, 16 bytes of tensor data.
fn minimal_gguf() -> Vec<u8> {
    let mut out = start(3, 1, 2);
    kv_u32(&mut out, "general.alignment", 32);
    kv_str(&mut out, "general.name", "tachyon-fixture");
    tensor(&mut out, "token_embd.weight", &[2, 2], 0, 0);
    let mut data = Vec::new();
    for value in [1.0f32, -2.0, 3.5, 0.25] {
        put_f32(&mut data, value);
    }
    finish(out, 32, &data)
}

/// One file exercising every metadata value type, including arrays.
fn all_types_gguf() -> Vec<u8> {
    let mut out = start(3, 0, 15);

    kv_key(&mut out, "u8", 0);
    out.push(250);
    kv_key(&mut out, "i8", 1);
    out.push((-5i8) as u8);
    kv_key(&mut out, "u16", 2);
    out.extend_from_slice(&60_000u16.to_le_bytes());
    kv_key(&mut out, "i16", 3);
    out.extend_from_slice(&(-30_000i16).to_le_bytes());
    kv_u32(&mut out, "u32", 4_000_000_000);
    kv_key(&mut out, "i32", 5);
    out.extend_from_slice(&(-2_000_000_000i32).to_le_bytes());
    kv_key(&mut out, "f32", 6);
    put_f32(&mut out, 1.5);
    kv_key(&mut out, "bool", 7);
    out.push(1);
    kv_str(&mut out, "string", "hello");

    // array<u32> [1, 2, 3]
    kv_key(&mut out, "array_u32", 9);
    put_u32(&mut out, 4);
    put_u64(&mut out, 3);
    for value in 1..=3u32 {
        put_u32(&mut out, value);
    }
    // array<string> ["a", "bb"]
    kv_key(&mut out, "array_strings", 9);
    put_u32(&mut out, 8);
    put_u64(&mut out, 2);
    put_str(&mut out, "a");
    put_str(&mut out, "bb");
    // array<array<u8>> [[7, 8]]
    kv_key(&mut out, "nested", 9);
    put_u32(&mut out, 9);
    put_u64(&mut out, 1);
    put_u32(&mut out, 0);
    put_u64(&mut out, 2);
    out.push(7);
    out.push(8);

    kv_u64(&mut out, "u64", 1 << 40);
    kv_i64(&mut out, "i64", -5);
    kv_f64(&mut out, "f64", 2.25);

    finish(out, 32, &[])
}

/// Header-only big-endian file: magic `FUGG` and all fields byte-swapped.
fn big_endian_gguf() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"FUGG");
    out.extend_from_slice(&3u32.to_be_bytes());
    out.extend_from_slice(&0u64.to_be_bytes());
    out.extend_from_slice(&0u64.to_be_bytes());
    while out.len() < 32 {
        out.push(0);
    }
    out
}

// ---------------------------------------------------------------- parser tests

#[test]
fn minimal_fixture_parses_with_exact_layout() {
    let bytes = minimal_gguf();
    assert_eq!(bytes.len(), 208, "fixture size is pinned");
    assert_eq!(&bytes[..4], b"GGUF");

    let file = GgufFile::parse(&bytes).expect("minimal fixture is valid");
    assert_eq!(file.version(), 3);
    assert_eq!(file.endianness(), Endianness::Little);
    assert_eq!(file.alignment(), 32);
    assert_eq!(file.data_offset(), 192);
    assert_eq!(file.metadata_count(), 2);
    assert_eq!(file.tensor_count(), 1);
    assert_eq!(file.bytes().len(), 208);

    assert_eq!(
        file.get_metadata("general.alignment"),
        Some(&GgufValue::U32(32))
    );
    assert_eq!(
        file.get_metadata("general.name")
            .and_then(GgufValue::as_str),
        Some("tachyon-fixture")
    );
    assert!(file.get_metadata("missing").is_none());

    let keys: Vec<&str> = file.metadata().iter().map(|entry| entry.key).collect();
    assert_eq!(keys, ["general.alignment", "general.name"]);

    let info = file.tensor("token_embd.weight").expect("tensor indexed");
    assert_eq!(info.name(), "token_embd.weight");
    assert_eq!(info.n_dims(), 2);
    assert_eq!(info.dims(), &[2, 2]);
    assert_eq!(info.ggml_type(), GgmlType::F32);
    assert_eq!(info.offset(), 0);
    assert_eq!(info.n_elements(), 4);
    assert_eq!(info.n_bytes(), 16);
    assert!(file.tensor_data("missing").is_none());

    let payload = file
        .tensor_data("token_embd.weight")
        .expect("payload in bounds");
    assert_eq!(payload.len(), 16);
    let values: Vec<f32> = payload
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    assert_eq!(values, [1.0, -2.0, 3.5, 0.25]);
    assert_eq!(file.tensor_data_at(0), Some(payload));
    assert_eq!(file.tensor_data_at(1), None);

    let via_try_from = GgufFile::try_from(bytes.as_slice()).expect("TryFrom delegates");
    assert_eq!(via_try_from.tensor_count(), 1);
}

#[test]
fn all_metadata_types_round_trip() {
    let bytes = all_types_gguf();
    let file = GgufFile::parse(&bytes).expect("all-types fixture is valid");
    assert_eq!(file.metadata_count(), 15);
    assert_eq!(file.tensor_count(), 0);
    assert_eq!(file.alignment(), DEFAULT_ALIGNMENT);

    assert_eq!(file.get_metadata("u8"), Some(&GgufValue::U8(250)));
    assert_eq!(file.get_metadata("i8"), Some(&GgufValue::I8(-5)));
    assert_eq!(file.get_metadata("u16"), Some(&GgufValue::U16(60_000)));
    assert_eq!(file.get_metadata("i16"), Some(&GgufValue::I16(-30_000)));
    assert_eq!(
        file.get_metadata("u32"),
        Some(&GgufValue::U32(4_000_000_000))
    );
    assert_eq!(
        file.get_metadata("i32"),
        Some(&GgufValue::I32(-2_000_000_000))
    );
    assert_eq!(file.get_metadata("f32"), Some(&GgufValue::F32(1.5)));
    assert_eq!(file.get_metadata("bool"), Some(&GgufValue::Bool(true)));
    assert_eq!(
        file.get_metadata("string").and_then(GgufValue::as_str),
        Some("hello")
    );
    assert_eq!(file.get_metadata("u64"), Some(&GgufValue::U64(1 << 40)));
    assert_eq!(file.get_metadata("i64"), Some(&GgufValue::I64(-5)));
    assert_eq!(file.get_metadata("f64"), Some(&GgufValue::F64(2.25)));

    let array_u32 = file.get_metadata("array_u32").unwrap().as_array().unwrap();
    assert_eq!(
        array_u32,
        [GgufValue::U32(1), GgufValue::U32(2), GgufValue::U32(3)]
    );

    let array_strings = file.get_metadata("array_strings").unwrap();
    let strings: Vec<&str> = array_strings
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_str().unwrap())
        .collect();
    assert_eq!(strings, ["a", "bb"]);

    let nested = file.get_metadata("nested").unwrap().as_array().unwrap();
    assert_eq!(nested.len(), 1);
    assert_eq!(
        nested[0].as_array().unwrap(),
        [GgufValue::U8(7), GgufValue::U8(8)]
    );

    // Accessors are strict about signedness and floating point types.
    assert_eq!(file.get_metadata("i32").unwrap().as_u64(), None);
    assert_eq!(file.get_metadata("u32").unwrap().as_i64(), None);
    assert_eq!(file.get_metadata("f64").unwrap().as_f64(), Some(2.25));
}

#[test]
fn big_endian_magic_is_detected_and_parsed() {
    let bytes = big_endian_gguf();
    let file = GgufFile::parse(&bytes).expect("big-endian header is supported");
    assert_eq!(file.endianness(), Endianness::Big);
    assert_eq!(file.version(), 3);
    assert_eq!(file.alignment(), DEFAULT_ALIGNMENT);
    assert_eq!(file.data_offset(), 32);
    assert_eq!(file.metadata_count(), 0);
    assert_eq!(file.tensor_count(), 0);
}

#[test]
fn custom_alignment_is_applied() {
    let mut out = start(3, 1, 1);
    kv_u32(&mut out, "general.alignment", 64);
    tensor(&mut out, "w", &[2], 0, 0);
    let bytes = finish(out, 64, &[0u8; 8]);
    let file = GgufFile::parse(&bytes).unwrap();
    assert_eq!(file.alignment(), 64);
    assert_eq!(file.data_offset() % 64, 0);
    assert_eq!(file.tensor_data("w").unwrap().len(), 8);
}

#[test]
fn tensor_offsets_are_relative_to_data_section() {
    let mut out = start(3, 1, 0);
    tensor(&mut out, "shifted", &[2], 0, 32);
    let mut data = vec![0xAAu8; 32];
    data.extend_from_slice(&[0u8; 8]);
    let bytes = finish(out, 32, &data);
    let file = GgufFile::parse(&bytes).unwrap();
    assert_eq!(file.tensor("shifted").unwrap().offset(), 32);
    assert_eq!(file.tensor_data("shifted").unwrap(), &[0u8; 8]);
}

// ---------------------------------------------------------------- truncation

#[test]
fn every_truncated_prefix_is_rejected() {
    let full = minimal_gguf();
    for len in 0..full.len() {
        let result = GgufFile::parse(&full[..len]);
        assert!(result.is_err(), "prefix of {len} bytes unexpectedly parsed");
    }
    assert!(GgufFile::parse(&full).is_ok());
}

#[test]
fn data_section_must_exist() {
    let full = minimal_gguf();
    // 161 bytes = header + metadata + descriptors, before alignment padding.
    let err = GgufFile::parse(&full[..161]).unwrap_err();
    assert_eq!(
        err,
        GgufError::MissingDataSection {
            required: 192,
            actual: 161,
        }
    );
}

// ---------------------------------------------------------------- bad inputs

#[test]
fn magic_gate_rejects_pickle_and_other_formats() {
    assert!(matches!(
        GgufFile::parse(&[]).unwrap_err(),
        GgufError::Truncated { field: "magic", .. }
    ));

    // Python pickle protocol 2 header: 0x80 0x02, then a BINUNICODE opcode.
    let pickle = [0x80u8, 0x02, 0x8c, 0x03, b'f', b'o', b'o'];
    assert_eq!(
        GgufFile::parse(&pickle).unwrap_err(),
        GgufError::BadMagic {
            found: [0x80, 0x02, 0x8c, 0x03]
        }
    );

    assert_eq!(
        GgufFile::parse(b"GGUX\0\0\0\0").unwrap_err(),
        GgufError::BadMagic { found: *b"GGUX" }
    );
}

#[test]
fn unsupported_versions_are_rejected() {
    for version in [0u32, 1, 4, 5, u32::MAX] {
        let bytes = finish(start(version, 0, 0), 32, &[]);
        assert_eq!(
            GgufFile::parse(&bytes).unwrap_err(),
            GgufError::UnsupportedVersion(version),
            "version {version}"
        );
    }
    for version in [2u32, 3] {
        let bytes = finish(start(version, 0, 0), 32, &[]);
        assert_eq!(GgufFile::parse(&bytes).unwrap().version(), version);
    }
}

#[test]
fn counts_are_capped_before_allocation() {
    let mut header = start(3, 0, MAX_METADATA_KV + 1);
    assert_eq!(header.len(), 24);
    assert_eq!(
        GgufFile::parse(&header).unwrap_err(),
        GgufError::TooManyMetadata {
            count: MAX_METADATA_KV + 1,
            max: MAX_METADATA_KV,
        }
    );

    header = start(3, MAX_TENSORS + 1, 0);
    assert_eq!(
        GgufFile::parse(&header).unwrap_err(),
        GgufError::TooManyTensors {
            count: MAX_TENSORS + 1,
            max: MAX_TENSORS,
        }
    );
}

#[test]
fn alignments_are_validated() {
    for bad in [0u32, 3, 12] {
        let mut out = start(3, 0, 1);
        kv_u32(&mut out, "general.alignment", bad);
        let bytes = finish(out, 32, &[]);
        assert_eq!(
            GgufFile::parse(&bytes).unwrap_err(),
            GgufError::InvalidAlignment(u64::from(bad)),
            "alignment {bad}"
        );
    }

    let mut out = start(3, 0, 1);
    kv_u32(&mut out, "general.alignment", (1 << 20) + 1);
    let bytes = finish(out, 32, &[]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::InvalidAlignment((1 << 20) + 1)
    );

    let mut out = start(3, 0, 1);
    kv_str(&mut out, "general.alignment", "32");
    let bytes = finish(out, 32, &[]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::InvalidAlignmentType
    );
}

#[test]
fn string_lengths_are_capped_and_validated() {
    let mut out = start(3, 0, 1);
    put_u64(&mut out, u64::MAX);
    out.extend_from_slice(&[0u8; 32]);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::StringTooLong {
            len: u64::MAX,
            max: tachyon_formats::MAX_STRING_LEN,
        }
    );

    let mut out = start(3, 0, 1);
    put_u64(&mut out, 2);
    out.extend_from_slice(&[0xFF, 0xFE]);
    out.extend_from_slice(&[0u8; 32]);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::InvalidUtf8 {
            field: "metadata key",
            valid_up_to: 0,
        }
    );

    // Length within the cap but far past the end of the buffer.
    let mut out = start(3, 0, 1);
    put_u64(&mut out, 100);
    out.extend_from_slice(b"short");
    assert!(matches!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::Truncated {
            field: "metadata key",
            ..
        }
    ));
}

#[test]
fn metadata_values_are_validated() {
    let mut out = start(3, 0, 1);
    kv_key(&mut out, "k", 13);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::UnknownValueType(13)
    );

    let mut out = start(3, 0, 1);
    kv_key(&mut out, "k", 7);
    out.push(2);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::InvalidBool(2)
    );

    let mut out = start(3, 0, 1);
    kv_key(&mut out, "k", 9);
    put_u32(&mut out, 13);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::UnknownValueType(13)
    );
}

#[test]
fn array_counts_are_capped_and_feasibility_checked() {
    let mut out = start(3, 0, 1);
    kv_key(&mut out, "k", 9);
    put_u32(&mut out, 0);
    put_u64(&mut out, MAX_ARRAY_LEN + 1);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::TooManyArrayElements {
            count: MAX_ARRAY_LEN + 1,
            max: MAX_ARRAY_LEN,
        }
    );

    let mut out = start(3, 0, 1);
    kv_key(&mut out, "k", 9);
    put_u32(&mut out, 0);
    put_u64(&mut out, 1000);
    assert!(matches!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::Truncated {
            field: "array elements",
            ..
        }
    ));
}

#[test]
fn array_nesting_depth_is_capped() {
    let mut out = start(3, 0, 1);
    kv_key(&mut out, "deep", 9);
    for _ in 0..10 {
        put_u32(&mut out, 9);
        put_u64(&mut out, 1);
    }
    assert!(matches!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::ArrayTooDeep { .. }
    ));
}

#[test]
fn duplicate_metadata_keys_are_rejected() {
    let mut out = start(3, 0, 2);
    kv_str(&mut out, "general.name", "a");
    kv_str(&mut out, "general.name", "b");
    let bytes = finish(out, 32, &[]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::DuplicateMetadataKey("general.name".to_owned())
    );
}

#[test]
fn duplicate_tensor_names_are_rejected() {
    let mut out = start(3, 2, 0);
    tensor(&mut out, "w", &[2], 0, 0);
    tensor(&mut out, "w", &[2], 0, 8);
    let bytes = finish(out, 32, &[0u8; 16]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::DuplicateTensorName("w".to_owned())
    );
}

#[test]
fn tensor_descriptors_are_validated() {
    // rank 0 and rank 5 are both invalid (GGML_MAX_DIMS = 4).
    for rank in [0usize, 5] {
        let mut out = start(3, 1, 0);
        put_str(&mut out, "t");
        put_u32(&mut out, rank as u32);
        for _ in 0..rank {
            put_u64(&mut out, 1);
        }
        put_u32(&mut out, 0);
        put_u64(&mut out, 0);
        assert_eq!(
            GgufFile::parse(&out).unwrap_err(),
            GgufError::InvalidTensorDims {
                name: "t".to_owned(),
                n_dims: rank as u32,
            }
        );
    }

    // Type id 4 (removed Q4_2) is rejected rather than guessed.
    let mut out = start(3, 1, 0);
    tensor(&mut out, "t", &[2], 4, 0);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::UnknownTensorType(4)
    );

    // Dimension product overflow.
    let mut out = start(3, 1, 0);
    tensor(&mut out, "t", &[u64::MAX, 2], 0, 0);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::TensorShapeOverflow {
            name: "t".to_owned()
        }
    );

    // 3 elements is not a whole number of Q4_0 blocks.
    let mut out = start(3, 1, 0);
    tensor(&mut out, "t", &[3], 2, 0);
    assert_eq!(
        GgufFile::parse(&out).unwrap_err(),
        GgufError::TensorElementsNotBlockAligned {
            name: "t".to_owned(),
            nelements: 3,
            block: 32,
        }
    );
}

#[test]
fn tensor_extents_are_checked() {
    let mut out = start(3, 1, 0);
    tensor(&mut out, "huge", &[2, 2], 0, u64::MAX);
    let bytes = finish(out, 32, &[0u8; 16]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::Overflow {
            what: "tensor extent"
        }
    );

    let mut out = start(3, 1, 0);
    tensor(&mut out, "past", &[2, 2], 0, 64);
    let bytes = finish(out, 32, &[0u8; 16]);
    assert_eq!(
        GgufFile::parse(&bytes).unwrap_err(),
        GgufError::TensorExtentOutOfBounds {
            name: "past".to_owned(),
            offset: 64,
            len: 16,
            available: 16,
        }
    );
}

#[test]
fn ggml_type_table_is_consistent() {
    for id in 0u32..=30 {
        if let Some(ggml_type) = GgmlType::from_id(id) {
            assert_eq!(ggml_type.id(), id);
            assert!(ggml_type.block_size() > 0);
            assert!(ggml_type.block_bytes() > 0);
            assert!(!ggml_type.name().is_empty());
            assert_eq!(ggml_type.is_quantized(), ggml_type.block_size() != 1);
        } else {
            assert!(id == 4 || id == 5, "unexpected gap at type id {id}");
        }
    }
}

// ---------------------------------------------------------------- fuzz-ish

struct XorShift(u64);

impl XorShift {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

#[test]
fn mutated_fixtures_never_panic() {
    let base = minimal_gguf();
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    for _ in 0..4000 {
        let mut bytes = base.clone();
        let edits = 1 + (rng.next() % 4) as usize;
        for _ in 0..edits {
            let index = (rng.next() as usize) % bytes.len();
            bytes[index] = rng.next() as u8;
        }
        if rng.next().is_multiple_of(8) {
            let len = (rng.next() as usize) % (bytes.len() + 1);
            bytes.truncate(len);
        }
        if rng.next().is_multiple_of(16) {
            bytes.extend_from_slice(&[0xAA, 0x55]);
        }
        tachyon_formats::fuzz_parse(&bytes);
    }
}
