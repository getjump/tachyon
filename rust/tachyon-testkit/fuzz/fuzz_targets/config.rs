#![no_main]
//! Fuzz Qwen4 `config.json` parsing (bare text config and vision wrapper).

use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    tachyon_testkit::fuzz::check_config_json(data);
});
