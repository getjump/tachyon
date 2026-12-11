#![no_main]

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    tachyon_formats::fuzz_parse_safetensors(data);
});
