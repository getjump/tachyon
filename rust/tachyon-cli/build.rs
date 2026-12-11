use std::path::PathBuf;

fn main() {
    if let Some(dir) = std::env::var_os("DEP_TACHYON_TORCH_LIBDIR") {
        println!(
            "cargo:rustc-link-arg=-Wl,-rpath,{}",
            PathBuf::from(dir).display()
        );
    }
    if std::env::var_os("CARGO_FEATURE_MLX").is_none() {
        return;
    }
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
    let lib = match std::env::var("MLX_ROOT") {
        Ok(root) => PathBuf::from(root).join("lib"),
        Err(_) => py.join("site-packages/mlx/lib"),
    };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
}
