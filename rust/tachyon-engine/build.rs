use std::path::{Path, PathBuf};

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
    let lib = match std::env::var("MLX_ROOT") {
        Ok(root) => PathBuf::from(root).join("lib"),
        Err(_) => py.join("site-packages/mlx/lib"),
    };
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo:rerun-if-env-changed=MLX_ROOT");

    // Prefix snapshots on disk are keyed by the sources that decide their
    // bits (see `prefix_store`): the model, the kernels and the MLX bridge.
    let mut files = Vec::new();
    for dir in [
        "tachyon-model/src",
        "tachyon-kernels/src",
        "tachyon-mlx/src",
    ] {
        let dir = repo.join("rust").join(dir);
        println!("cargo:rerun-if-changed={}", dir.display());
        collect(&dir, &mut files);
    }
    files.sort();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in &files {
        let rel = f.strip_prefix(repo).unwrap_or(f);
        for b in rel
            .to_string_lossy()
            .bytes()
            .chain(std::fs::read(f).unwrap_or_default())
        {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    println!("cargo:rustc-env=TACHYON_NUMERICS_SRC={h:016x}");
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            collect(&p, out);
        } else {
            out.push(p);
        }
    }
}
