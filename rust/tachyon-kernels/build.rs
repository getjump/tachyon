//! Compiles the crate's `.metal` sources into a single `tachyon.metallib`.
//!
//! The Metal toolchain is resolved through `xcrun`. When the selected developer
//! directory (`xcode-select -p`) has no Metal compiler — the usual case on a
//! machine that only has Command Line Tools selected — the compiler bundled with
//! `/Applications/Xcode.app` is used instead.

use std::env;
use std::ffi::OsStr;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Metal sources compiled into the artifact, in link order.
const SOURCES: &[&str] = &[
    "src/probe.metal",
    "src/kernels/swiglu_gate_up.metal",
    "src/kernels/qmm_tile.metal",
    "src/kernels/kv_dequant.metal",
];

/// Kernel bodies shared with the `metal_kernel` source path; `#include`d by the
/// wrappers above, so they are part of the artifact's inputs too.
const BODIES: &[&str] = &[
    "src/kernels/swiglu_body.inc",
    "src/kernels/qmm_tile_body.inc",
    "src/kernels/kv_dequant_body.inc",
];

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    for body in BODIES {
        println!("cargo:rerun-if-changed={body}");
    }

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        // No Metal toolchain: an empty library keeps `METALLIB` defined; the
        // Metal device module and its tests are macOS-only.
        std::fs::write(out.join("tachyon.metallib"), []).unwrap();
        link_mlx_rpath();
        return;
    }

    let toolchain = Toolchain::discover();
    let mut air = Vec::with_capacity(SOURCES.len());

    for source in SOURCES {
        let src = manifest.join(source);
        println!("cargo:rerun-if-changed={source}");

        let stem = src
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or_else(|| panic!("metal source has no stem: {src:?}"));
        let air_path = out.join(format!("{stem}.air"));
        toolchain.run(
            "metal",
            &[OsStr::new("-c"), OsStr::new("-o")],
            &air_path,
            &[&src],
        );
        air.push(air_path);
    }

    let lib = out.join("tachyon.metallib");
    let air_refs: Vec<&Path> = air.iter().map(PathBuf::as_path).collect();
    toolchain.run("metallib", &[OsStr::new("-o")], &lib, &air_refs);

    compile_shim();
    link_mlx_rpath();
}

/// Adds the MLX rpath to this package's test binaries.
///
/// `tachyon-mlx` records the rpath for its own targets only, so a dependent
/// crate links but aborts at startup with
/// `Library not loaded: @rpath/libmlx.dylib`.
fn link_mlx_rpath() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    let lib = std::env::var_os("MLX_ROOT")
        .map(PathBuf::from)
        .map(|root| root.join("lib"))
        .filter(|dir| dir.join("libmlx.dylib").exists() || dir.join("libmlx.so").exists())
        .unwrap_or_else(|| {
            let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
            let repo = manifest
                .parent()
                .and_then(|path| path.parent())
                .unwrap_or(Path::new("."));
            let site = repo.join(".venv/lib");
            let py = std::fs::read_dir(&site)
                .ok()
                .and_then(|rd| {
                    rd.filter_map(Result::ok).map(|e| e.path()).find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("python3."))
                    })
                })
                .unwrap_or_else(|| site.join("python3.15"));
            py.join("site-packages/mlx/lib")
        });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}

/// Builds the Objective-C dispatch shim and links the Metal frameworks.
///
/// The shim is what lets the parity tests run a kernel without a Rust
/// Objective-C binding crate: two C functions, shared-storage buffers.
fn compile_shim() {
    println!("cargo:rerun-if-changed=src/metal_shim.m");
    cc::Build::new()
        .file("src/metal_shim.m")
        .flag("-fobjc-arc")
        .flag("-Wno-deprecated-declarations")
        .compile("tachyon_metal_shim");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

/// The `xcrun` invocation that can compile Metal.
struct Toolchain {
    developer_dir: Option<PathBuf>,
}

impl Toolchain {
    /// Picks the first developer directory whose `xcrun` finds `metal`.
    fn discover() -> Self {
        let mut candidates = vec![env::var_os("DEVELOPER_DIR").map(PathBuf::from)];
        candidates.push(Some(PathBuf::from(
            "/Applications/Xcode.app/Contents/Developer",
        )));
        candidates.push(None);

        for developer_dir in candidates {
            let toolchain = Toolchain { developer_dir };
            if toolchain.has_metal() {
                return toolchain;
            }
        }

        panic!(
            "no Metal compiler found: install Xcode or the Metal toolchain component \
             (`xcodebuild -downloadComponent MetalToolchain`)"
        );
    }

    fn has_metal(&self) -> bool {
        self.command()
            .args(["--find", "metal"])
            .output()
            .is_ok_and(|output| output.status.success())
    }

    fn command(&self) -> Command {
        let mut command = Command::new("xcrun");
        command.arg("-sdk").arg("macosx");
        if let Some(dir) = &self.developer_dir {
            command.env("DEVELOPER_DIR", dir);
        }
        command
    }

    /// Runs `xcrun -sdk macosx <tool> <flags> <output> <inputs...>`.
    fn run(&self, tool: &str, flags: &[&OsStr], output: &Path, inputs: &[&Path]) {
        let result = self
            .command()
            .arg(tool)
            .args(flags)
            .arg(output)
            .args(inputs)
            .output()
            .unwrap_or_else(|error| panic!("failed to spawn xcrun {tool}: {error}"));

        if !result.status.success() {
            panic!(
                "xcrun {tool} failed with {}\nstdout:\n{}\nstderr:\n{}",
                result.status,
                String::from_utf8_lossy(&result.stdout),
                String::from_utf8_lossy(&result.stderr),
            );
        }
    }
}
