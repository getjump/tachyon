//! Embed an rpath to the MLX dylib (and libtorch, with the `torch` feature) for
//! this package's test binaries.
//!
//! `tachyon-mlx` sets the rpath only on its own targets, and `cargo:rustc-link-arg`
//! does not propagate to dependents. Without this, `cargo test -p tachyon-serve`
//! builds but aborts at startup with `Library not loaded: @rpath/libmlx.dylib`.

use std::path::{Path, PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");

    link_torch();

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let mlx = std::env::var_os("MLX_ROOT")
        .map(PathBuf::from)
        .or_else(|| default_mlx_root(&manifest));

    if let Some(mlx) = mlx {
        let lib = mlx.join("lib");
        if lib.join("libmlx.dylib").is_file() {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
        }
    }
}

fn default_mlx_root(manifest: &Path) -> Option<PathBuf> {
    let repo = manifest.parent()?.parent()?;
    let site = repo.join(".venv/lib");
    let py = std::fs::read_dir(&site)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("python3."))
        })
        .unwrap_or_else(|| site.join("python3.15"));
    Some(py.join("site-packages/mlx"))
}

/// The libtorch link settings of `tachyon-torch`, repeated for this target:
/// link arguments do not propagate to dependents.
fn link_torch() {
    for key in ["DEP_TACHYON_TORCH_LIBDIR", "DEP_TACHYON_TORCH_CUDA_LIBDIR"] {
        if let Some(dir) = std::env::var_os(key) {
            println!(
                "cargo:rustc-link-arg=-Wl,-rpath,{}",
                PathBuf::from(dir).display()
            );
        }
    }
    if let Some(libs) = std::env::var_os("DEP_TACHYON_TORCH_GPU_LIBS") {
        let flags: Vec<String> = libs
            .to_string_lossy()
            .split(',')
            .filter(|l| !l.is_empty())
            .map(|l| format!("-l{l}"))
            .collect();
        if !flags.is_empty() {
            println!(
                "cargo:rustc-link-arg=-Wl,--no-as-needed,{},--as-needed",
                flags.join(",")
            );
        }
    }
}
