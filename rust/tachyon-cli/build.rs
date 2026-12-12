use std::path::PathBuf;

fn main() {
    link_torch();
    build_info();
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

fn git(args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git").args(args).output().ok()?;
    let text = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !text.is_empty()).then_some(text)
}

/// Commit, compiler and target of this build, for `tachyon-cli report`.
/// Outside a git checkout (a source tarball) the commit is left out.
fn build_info() {
    if let Some(rev) = git(&["rev-parse", "--short=12", "HEAD"]) {
        println!("cargo:rustc-env=BUILD_GIT_REV={rev}");
        for path in ["HEAD", "packed-refs"] {
            if let Some(p) = git(&["rev-parse", "--git-path", path]) {
                println!("cargo:rerun-if-changed={p}");
            }
        }
        if let Some(head) = git(&["symbolic-ref", "-q", "HEAD"])
            && let Some(p) = git(&["rev-parse", "--git-path", &head])
        {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    if let Ok(out) = std::process::Command::new(rustc).arg("--version").output() {
        let v = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if !v.is_empty() {
            println!("cargo:rustc-env=BUILD_RUSTC={v}");
        }
    }
    if let Ok(target) = std::env::var("TARGET") {
        println!("cargo:rustc-env=BUILD_TARGET={target}");
    }
    println!("cargo:rerun-if-changed=build.rs");
}
