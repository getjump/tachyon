//! Compile test: every `.metal` source compiles with `xcrun metal` and the
//! archive links into a library.
//!
//! `build.rs` does this for the crate artifact; this test proves the sources
//! compile in isolation, so a broken source names itself instead of surfacing as
//! a whole-crate build failure. Artifacts go to a temporary directory.

use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

const SOURCES: &[&str] = &[
    "src/probe.metal",
    "src/kernels/swiglu_gate_up.metal",
    "src/kernels/qmm_tile.metal",
    "src/kernels/kv_dequant.metal",
];

fn workspace() -> PathBuf {
    PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap())
}

/// `xcrun` developer directory that has the Metal compiler, if any.
fn metal_developer_dir() -> Option<Option<PathBuf>> {
    let mut candidates: Vec<Option<PathBuf>> = vec![
        env::var_os("DEVELOPER_DIR").map(PathBuf::from),
        Some(PathBuf::from("/Applications/Xcode.app/Contents/Developer")),
        None,
    ];
    candidates.dedup();

    candidates.into_iter().find_map(|dir| {
        let mut command = Command::new("xcrun");
        command.args(["-sdk", "macosx", "--find", "metal"]);
        if let Some(dir) = &dir {
            command.env("DEVELOPER_DIR", dir);
        }
        command
            .status()
            .ok()
            .filter(|status| status.success())
            .map(|_| dir)
    })
}

fn run(developer_dir: &Option<PathBuf>, tool: &str, args: &[&OsStr]) -> String {
    let mut command = Command::new("xcrun");
    command.args(["-sdk", "macosx", tool]).args(args);
    if let Some(dir) = developer_dir {
        command.env("DEVELOPER_DIR", dir);
    }
    let output = command
        .output()
        .unwrap_or_else(|error| panic!("cannot spawn xcrun {tool}: {error}"));
    assert!(
        output.status.success(),
        "xcrun {tool} {args:?} failed with {}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

#[test]
fn every_metal_source_compiles() {
    let Some(developer_dir) = metal_developer_dir() else {
        eprintln!("SKIP compile test: no Metal compiler found for xcrun");
        return;
    };

    let root = workspace();
    let out = env::temp_dir().join(format!("tachyon-kernels-compile-{}", std::process::id()));
    std::fs::create_dir_all(&out).expect("temp dir");

    let mut air: Vec<PathBuf> = Vec::with_capacity(SOURCES.len());
    for source in SOURCES {
        let src = root.join(source);
        assert!(src.is_file(), "missing source {}", src.display());
        let stem = Path::new(source)
            .file_stem()
            .unwrap_or_else(|| panic!("no stem for {source}"));
        let air_path = out.join(format!("{}.air", stem.to_string_lossy()));
        run(
            &developer_dir,
            "metal",
            &[
                OsStr::new("-c"),
                OsStr::new("-o"),
                air_path.as_os_str(),
                src.as_os_str(),
            ],
        );
        air.push(air_path);
    }

    let library = out.join("compile-test.metallib");
    let mut args: Vec<&OsStr> = vec![OsStr::new("-o"), library.as_os_str()];
    for path in &air {
        args.push(path.as_os_str());
    }
    run(&developer_dir, "metallib", &args);

    let bytes = std::fs::read(&library).expect("read metallib");
    assert!(
        bytes.starts_with(b"MTLB"),
        "linked archive is not a Metal library"
    );
    for symbol in [
        "swiglu_gate_up",
        "qmm_tile_m8",
        "qmm_tile_m16",
        "kv_dequant_8bit",
    ] {
        assert!(
            bytes
                .windows(symbol.len())
                .any(|window| window == symbol.as_bytes()),
            "linked archive has no {symbol} symbol"
        );
    }
    eprintln!("compile test: {} bytes", bytes.len());

    std::fs::remove_dir_all(&out).ok();
}
