//! `tachyon-cli probe` as the desktop app reads it: one JSON object that
//! names the build and the API level, so a stale binary can be told apart.

use serde_json::Value;

#[test]
fn probe_names_its_build_and_api_level() {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tachyon-cli"))
        .arg("probe")
        .output()
        .expect("run tachyon-cli probe");
    assert!(out.status.success());
    let line = String::from_utf8_lossy(&out.stdout);
    let v: Value = serde_json::from_str(line.lines().last().expect("probe prints a line"))
        .expect("probe prints one JSON object");
    assert!(
        v["backends"].as_array().is_some_and(|b| !b.is_empty()),
        "{v}"
    );
    assert!(v["api"].as_u64().is_some_and(|n| n >= 1), "{v}");
    assert!(v["build"].as_str().is_some_and(|b| !b.is_empty()), "{v}");
}
