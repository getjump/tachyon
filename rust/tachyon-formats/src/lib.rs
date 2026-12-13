//! Safe GGUF (GGML Universal File) header, metadata and tensor-index parser.
//!
//! [`GgufFile::parse`] validates a whole in-memory file without copying tensor
//! payloads: metadata strings borrow from the input buffer and tensor data is
//! returned as `&'a [u8]` slices of that same buffer. Every length, count,
//! offset and extent is checked for overflow and bounds; string and array
//! sizes are capped; duplicate metadata keys and duplicate tensor names are
//! rejected.
//!
//! Supported versions are GGUF v2 and v3, little- or big-endian. GGUF v1
//! (32-bit counts) and every other version are rejected, as is any magic
//! prefix that is not `GGUF` (for example a Python pickle).
//!
//! Quantized tensor payloads are size-checked through the block layout table
//! in [`ggml`]. [`dequant`] adds byte-exact scalar reference decoders for the
//! Q4_K and Q6_K super-blocks; they are an oracle for kernels, not the
//! inference path.
//!
//! [`safetensors`] adds a header-only reader for the `safetensors` container,
//! and the format planners ([`gptq`], [`awq`], [`exl2`], [`fp8`], [`nf4`])
//! validate a checkpoint and emit a [`RepackPlan`]: target dtype, shape,
//! permutation and cache key, with no kernel execution and no weight payload
//! read. [`detect`] picks the format from a config document or tensor names,
//! and refuses to guess between GPTQ and AWQ without one.

#![forbid(unsafe_code)]

pub mod awq;
mod config;
pub mod dequant;
mod detect;
mod error;
pub mod exl2;
pub mod fp8;
pub mod ggml;
mod gguf;
pub mod gptq;
mod json;
mod layout;
pub mod nf4;
mod reader;
pub mod repack;
pub mod safetensors;
mod value;

pub use awq::AwqConfig;
pub use dequant::{
    DequantError, IQ4_NL_BLOCK_BYTES, IQ4_XS_BLOCK_BYTES, KVALUES_IQ4NL, Q4_K_BLOCK_BYTES,
    Q4KBlocks, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q6KBlocks, Q8_0_BLOCK_BYTES, QK_32, QK_K,
    bf16_to_f32, dequantize_iq4_nl, dequantize_iq4_xs, dequantize_q4_k, dequantize_q5_k,
    dequantize_q6_k, dequantize_q8_0, dequantize_row_into, dequantize_tensor, f16_to_f32,
};
pub use detect::{detect, plan, plan_with_digest};
pub use error::{FormatError, GgufError};
pub use exl2::Exl2Config;
pub use fp8::{Fp8Config, Fp8Format};
pub use ggml::GgmlType;
pub use gguf::{Endianness, GgufFile, MetadataEntry, TensorInfo};
pub use gptq::GptqConfig;
pub use nf4::{MAX_QUANT_STATE, NF4_BLOCK_SIZE, Nf4Config};
pub use repack::{
    CacheKey, EntryRole, Format, ModulePlan, Permutation, PlanEntry, PlanMode, QuantTarget,
    RepackPlan, TargetDtype, TargetSpec,
};
pub use safetensors::{
    MAX_HEADER_BYTES, MAX_METADATA, MAX_TENSOR_DIMS, SafeTensors, StDtype, StTensor,
};
pub use value::{GgufValue, ValueType};

/// File magic, little-endian encoding of `0x46554747`.
pub const MAGIC: [u8; 4] = *b"GGUF";

/// First supported GGUF version (v1 uses 32-bit counts and is rejected).
pub const MIN_VERSION: u32 = 2;

/// Last supported GGUF version.
pub const MAX_VERSION: u32 = 3;

/// Maximum encoded length of a single metadata key or string value, in bytes.
pub const MAX_STRING_LEN: u64 = 1 << 20;

/// Maximum element count of one metadata array (nested arrays are counted
/// separately). Keeps the parsed `Vec` bounded at roughly 24 MiB.
pub const MAX_ARRAY_LEN: u64 = 1 << 20;

/// Maximum nesting depth of metadata arrays.
pub const MAX_ARRAY_DEPTH: u32 = 8;

/// Maximum number of metadata key/value pairs.
pub const MAX_METADATA_KV: u64 = 1 << 20;

/// Maximum number of tensor descriptors.
pub const MAX_TENSORS: u64 = 1 << 20;

/// Maximum tensor rank (`GGML_MAX_DIMS`).
pub const MAX_DIMS: u32 = 4;

/// Alignment used when `general.alignment` is absent.
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Maximum accepted `general.alignment` value.
pub const MAX_ALIGNMENT: u64 = 1 << 20;

/// Parse `bytes`, discarding the result: the entry point for fuzz targets.
///
/// A malformed input must always produce `Err` (or a valid file), never a
/// panic, so this is a safe body for `fuzz_target!`.
pub fn fuzz_parse(bytes: &[u8]) {
    let _ = GgufFile::parse(bytes);
}

/// Parse `bytes` as safetensors and plan every recognizable quant format,
/// discarding the result: the entry point for the container fuzz target.
///
/// A malformed input must always produce `Err` (or a valid plan), never a
/// panic.
pub fn fuzz_parse_safetensors(bytes: &[u8]) {
    if let Ok(file) = SafeTensors::parse(bytes) {
        for config in [None, Some(b"{}".as_slice())] {
            let _ = detect(&file, config);
            let _ = plan(&file, config);
        }
    }
}
