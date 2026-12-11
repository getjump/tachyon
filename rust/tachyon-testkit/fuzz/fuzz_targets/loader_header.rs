#![no_main]
//! Fuzz safetensors shard headers: length prefix, JSON header, dtype/shape
//! checks, offset validation. Reads header bytes only.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    tachyon_testkit::fuzz::check_loader_header(data);
});
