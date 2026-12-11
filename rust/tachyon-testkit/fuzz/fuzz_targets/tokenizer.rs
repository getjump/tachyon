#![no_main]
//! Fuzz HF `tokenizer.json` parsing plus encode/decode on a loaded tokenizer.

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    tachyon_testkit::fuzz::check_tokenizer_json(data);
});
