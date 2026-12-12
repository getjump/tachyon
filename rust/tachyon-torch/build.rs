//! Finds libtorch and compiles the ATen bridge; without libtorch, builds the stub.
//!
//! Resolution order: `TORCH_ROOT` (the `torch` package directory, with `include/`
//! and `lib/`), else the first Python that imports torch among
//! `TACHYON_TORCH_PYTHON`, `<repo>/.venv-torch/bin/python` and `python3`.
//! `TACHYON_TORCH_DISABLE=1` forces the stub.

use std::path::{Path, PathBuf};
use std::process::Command;

struct Torch {
    root: PathBuf,
    /// `torch._C._GLIBCXX_USE_CXX11_ABI`; only meaningful with libstdc++.
    cxx11_abi: bool,
    cuda: bool,
    /// A ROCm build: the GPU libraries are `torch_hip`/`c10_hip`, the device
    /// string is still `cuda`.
    hip: bool,
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(tachyon_torch)");
    println!("cargo:rerun-if-env-changed=TORCH_ROOT");
    println!("cargo:rerun-if-env-changed=TACHYON_TORCH_PYTHON");
    println!("cargo:rerun-if-env-changed=TACHYON_TORCH_DISABLE");
    println!("cargo:rerun-if-env-changed=TACHYON_TORCH_CXX11_ABI");
    println!("cargo:rerun-if-env-changed=TACHYON_TORCH_HIP_GRAPH");
    println!("cargo:rerun-if-changed=src/torch_bridge.cc");
    println!("cargo:rerun-if-changed=src/torch_bridge.h");
    println!("cargo:rerun-if-changed=src/ffi.rs");

    if std::env::var_os("CARGO_FEATURE_ENGINE").is_some() {
        link_mlx_rpath();
    }
    if std::env::var("TACHYON_TORCH_DISABLE").is_ok_and(|v| v == "1") {
        println!("cargo:warning=tachyon-torch: TACHYON_TORCH_DISABLE=1, building the stub");
        return;
    }
    let Some(torch) = find_torch() else {
        println!(
            "cargo:warning=tachyon-torch: libtorch not found (set TORCH_ROOT or \
             TACHYON_TORCH_PYTHON); building the stub"
        );
        return;
    };
    println!("cargo:rustc-cfg=tachyon_torch");

    let include = torch.root.join("include");
    let lib = torch.root.join("lib");
    let linux = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux");

    let mut cuda_runtime = None;
    let mut build = cxx_build::bridge("src/ffi.rs");
    build
        .file("src/torch_bridge.cc")
        .include("src")
        .include(&include)
        .include(include.join("torch/csrc/api/include"))
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-fexceptions")
        .warnings(false)
        .define(
            "TACHYON_TORCH_LIB_DIR",
            Some(format!("\"{}\"", lib.display()).as_str()),
        );
    if linux {
        build.define(
            "_GLIBCXX_USE_CXX11_ABI",
            Some(if torch.cxx11_abi { "1" } else { "0" }),
        );
    }
    if torch.cuda {
        build.define("TACHYON_TORCH_CUDA", Some("1"));
        if let Some(root) = cuda_root().filter(|_| linux && !torch.hip) {
            build.include(root.join("include"));
            build.define("TACHYON_TORCH_CUDA_GRAPH", Some("1"));
            cuda_runtime = Some(root.join("lib64"));
        }
    }
    let mut hip_graph = false;
    if torch.hip && linux {
        let rocm = ["ROCM_PATH", "ROCM_HOME"]
            .iter()
            .find_map(|v| std::env::var_os(v))
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("/opt/rocm"));
        if rocm.join("include/hip/hip_runtime_api.h").exists()
            && std::env::var_os("TACHYON_TORCH_HIP_GRAPH").is_some_and(|v| v == "1")
        {
            build.include(rocm.join("include"));
            build.define("__HIP_PLATFORM_AMD__", Some("1"));
            build.define("USE_ROCM", Some("1"));
            build.define("TACHYON_TORCH_HIP", Some("1"));
            build.define("TACHYON_TORCH_CUDA_GRAPH", Some("1"));
            hip_graph = true;
        }
    }
    let (c10_gpu, torch_gpu) = if torch.hip {
        ("c10_hip", "torch_hip")
    } else {
        ("c10_cuda", "torch_cuda")
    };
    build.define(
        "TACHYON_TORCH_GPU_LIB",
        Some(format!("\"lib{torch_gpu}.so\"").as_str()),
    );
    build.compile("tachyon_torch_bridge");

    println!("cargo:rustc-link-search=native={}", lib.display());
    if hip_graph {
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    }
    for name in ["c10", "torch_cpu", "torch"] {
        println!("cargo:rustc-link-lib=dylib={name}");
    }
    if torch.cuda {
        if linux {
            // Nothing references torch_cuda's symbols directly: its static
            // initializers register the CUDA backend. With the default
            // --as-needed the linker drops it and torch reports "no CUDA".
            println!(
                "cargo:rustc-link-arg=-Wl,--no-as-needed,-l{c10_gpu},-l{torch_gpu},--as-needed"
            );
        } else {
            for name in [c10_gpu, torch_gpu] {
                println!("cargo:rustc-link-lib=dylib={name}");
            }
        }
    }
    let cuda_runtime_dir = cuda_runtime.clone();
    if let Some(dir) = cuda_runtime {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    if linux {
        println!("cargo:rustc-link-lib=dylib=dl");
    }
    // Own tests and binaries find libtorch without a loader path. Dependents
    // read the directory as DEP_TACHYON_TORCH_LIBDIR and add their own rpath.
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo::metadata=libdir={}", lib.display());
    // Link arguments do not reach dependents, so they get what they need to
    // repeat them: the GPU libraries the linker must keep, and the toolkit dir.
    let gpu_libs = if torch.cuda && linux {
        format!("{c10_gpu},{torch_gpu}")
    } else {
        String::new()
    };
    println!("cargo::metadata=gpu_libs={gpu_libs}");
    if let Some(dir) = &cuda_runtime_dir {
        println!("cargo::metadata=cuda_libdir={}", dir.display());
    }
}

/// The CUDA toolkit (`include/cuda_runtime_api.h`, `lib64/libcudart`) that
/// ATen's CUDA graph API needs: `CUDA_HOME`/`CUDA_PATH`, else `/usr/local/cuda`.
/// Without it the bridge builds without graph support.
fn cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let roots = ["CUDA_HOME", "CUDA_PATH"]
        .iter()
        .filter_map(|v| std::env::var_os(v).map(PathBuf::from))
        .chain(std::iter::once(PathBuf::from("/usr/local/cuda")));
    roots
        .into_iter()
        .find(|r| r.join("include/cuda_runtime_api.h").exists() && r.join("lib64").exists())
}

/// The MLX rpath for this package's tests and binaries: `tachyon-mlx` records
/// it for its own targets only (same as `tachyon-kernels/build.rs`).
fn link_mlx_rpath() {
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    let lib = std::env::var_os("MLX_ROOT")
        .map(|root| PathBuf::from(root).join("lib"))
        .unwrap_or_else(|| {
            let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
            let site = manifest
                .parent()
                .and_then(Path::parent)
                .unwrap_or(Path::new("."))
                .join(".venv/lib");
            std::fs::read_dir(&site)
                .ok()
                .and_then(|rd| {
                    rd.filter_map(Result::ok).map(|e| e.path()).find(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .is_some_and(|n| n.starts_with("python3."))
                    })
                })
                .unwrap_or_else(|| site.join("python3.15"))
                .join("site-packages/mlx/lib")
        });
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
}

fn find_torch() -> Option<Torch> {
    if let Ok(root) = std::env::var("TORCH_ROOT") {
        let root = PathBuf::from(root);
        if !valid_root(&root) {
            println!("cargo:warning=tachyon-torch: TORCH_ROOT {root:?} has no libtorch");
            return None;
        }
        let hip = has_lib(&root.join("lib"), "torch_hip");
        let cuda = hip || has_lib(&root.join("lib"), "torch_cuda");
        let cxx11_abi = std::env::var("TACHYON_TORCH_CXX11_ABI").map_or(true, |v| v != "0");
        return Some(Torch {
            root,
            cxx11_abi,
            cuda,
            hip,
        });
    }
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo = manifest
        .parent()
        .and_then(Path::parent)
        .unwrap_or(Path::new("."));
    let mut pythons: Vec<PathBuf> = Vec::new();
    if let Ok(p) = std::env::var("TACHYON_TORCH_PYTHON") {
        pythons.push(PathBuf::from(p));
    }
    pythons.push(repo.join(".venv-torch/bin/python"));
    pythons.push(PathBuf::from("python3"));
    pythons.into_iter().find_map(|python| query(&python))
}

fn query(python: &Path) -> Option<Torch> {
    let script = "import os, torch\n\
                  print(os.path.dirname(torch.__file__))\n\
                  print(int(torch._C._GLIBCXX_USE_CXX11_ABI))\n\
                  print(torch.version.cuda or '')\n\
                  print(torch.version.hip or '')";
    let out = Command::new(python).args(["-c", script]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8(out.stdout).ok()?;
    let mut lines = text.lines();
    let root = PathBuf::from(lines.next()?.trim());
    let cxx11_abi = lines.next()?.trim() == "1";
    let cuda_version = lines.next().unwrap_or("").trim().to_owned();
    let hip_version = lines.next().unwrap_or("").trim().to_owned();
    if !valid_root(&root) {
        return None;
    }
    let hip = !hip_version.is_empty() && has_lib(&root.join("lib"), "torch_hip");
    let cuda = hip || (!cuda_version.is_empty() && has_lib(&root.join("lib"), "torch_cuda"));
    Some(Torch {
        root,
        cxx11_abi,
        cuda,
        hip,
    })
}

fn valid_root(root: &Path) -> bool {
    root.join("include/ATen/ATen.h").exists() && has_lib(&root.join("lib"), "torch_cpu")
}

fn has_lib(dir: &Path, name: &str) -> bool {
    ["so", "dylib"]
        .iter()
        .any(|ext| dir.join(format!("lib{name}.{ext}")).exists())
}
