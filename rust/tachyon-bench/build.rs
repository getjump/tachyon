use std::path::PathBuf;

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest.parent().unwrap().parent().unwrap();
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
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    let lib = std::env::var_os("MLX_ROOT")
        .map(|root| PathBuf::from(root).join("lib"))
        .unwrap_or_else(|| py.join("site-packages/mlx/lib"));
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}
