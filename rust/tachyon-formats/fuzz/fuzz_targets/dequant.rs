#![no_main]

use libfuzzer_sys::fuzz_target;
use tachyon_formats::{GgmlType, GgufFile, dequantize_tensor};

/// Skip tensors whose encoded payload exceeds this, so one iteration stays fast
/// even when a header describes a huge tensor. It is also the total budget for
/// one input: overlapping tensor extents cannot multiply the work.
const MAX_DEQUANT_BYTES: u64 = 1 << 20;

fuzz_target!(|data: &[u8]| {
    let Ok(file) = GgufFile::parse(data) else {
        return;
    };
    let mut budget = MAX_DEQUANT_BYTES;
    for (index, tensor) in file.tensors().iter().enumerate() {
        let ggml_type = tensor.ggml_type();
        // The crate carries scalar decoders for these two K-quant types only.
        if !matches!(ggml_type, GgmlType::Q4K | GgmlType::Q6K) {
            continue;
        }
        let bytes = tensor.n_bytes();
        if bytes > budget {
            continue;
        }
        budget -= bytes;
        if let Some(payload) = file.tensor_data_at(index) {
            let _ = dequantize_tensor(ggml_type, tensor.dims(), payload);
        }
    }
});
