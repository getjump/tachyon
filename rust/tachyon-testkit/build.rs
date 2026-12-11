//! Link-arg plumbing for the test binaries.
//!
//! `tachyon-mlx`'s build script records the MLX rpath for *its* targets only;
//! downstream test binaries that link `tachyon-model` still need the path to
//! `libmlx.dylib` at load time. This mirrors the MLX discovery in
//! `tachyon-mlx/build.rs` and adds it to every test/binary of this crate.

use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest.parent().unwrap().parent().unwrap();
    let mlx = std::env::var("MLX_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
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
            py.join("site-packages/mlx")
        });

    let lib = mlx.join("lib");
    if lib.join("libmlx.dylib").is_file() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    }
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
}
