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
    /// `torch.__version__` or libtorch's `build-version`; compared with the
    /// headers in `model_finalize`.
    version: Option<String>,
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
    println!("cargo:rerun-if-changed=src/zaya_bridge.cc");
    println!("cargo:rerun-if-changed=src/zaya_bridge.h");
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
        .file("src/zaya_bridge.cc")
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
    if let Some(version) = &torch.version {
        build.define(
            "TACHYON_TORCH_PKG_VERSION",
            Some(format!("\"{version}\"").as_str()),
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
            .find_map(std::env::var_os)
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
    // The fused decode kernels (src/tk) need the device compiler of the
    // toolkit the graph build uses: nvcc for CUDA, hipcc for ROCm.
    let tk = if !linux || std::env::var("TACHYON_TORCH_TK_BUILD").is_ok_and(|v| v == "0") {
        None
    } else if hip_graph {
        tk_hipcc().map(Tk::Hip)
    } else if !torch.hip {
        cuda_runtime
            .as_ref()
            .and_then(|lib| lib.parent())
            .and_then(tk_nvcc)
            .map(Tk::Cuda)
    } else {
        None
    };
    // Compiled before the bridge, so that a compiler failure only leaves the
    // bridge without them; linked after it (below).
    let tk_lib = match tk {
        Some(Tk::Cuda(nvcc)) => build_tk_cuda(&nvcc),
        Some(Tk::Hip(hipcc)) => build_tk_hip(&hipcc),
        None => None,
    };
    if tk_lib.is_some() {
        build.include("src/tk");
        build.define("TACHYON_TORCH_TK", Some("1"));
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
    // After the bridge: its archive references the kernels, and a static
    // library must follow the one that uses it on the link line.
    if let Some(dir) = tk_lib {
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static=tachyon_tk");
    }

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

/// The device compiler of the fused decode kernels.
enum Tk {
    Cuda(PathBuf),
    Hip(PathBuf),
}

fn tk_rerun() {
    for f in ["src/tk/tk_kernels.cu", "src/tk/tk_port.h", "src/tk/tk.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
    for v in [
        "TACHYON_TORCH_TK_BUILD",
        "TACHYON_TORCH_CUDA_ARCH",
        "TACHYON_TORCH_HIP_ARCH",
        "TACHYON_TORCH_TK_WARP",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }
}

fn tk_nvcc(root: &Path) -> Option<PathBuf> {
    tk_rerun();
    let nvcc = root.join("bin/nvcc");
    if nvcc.exists() {
        Some(nvcc)
    } else {
        println!("cargo:warning=tachyon-torch: no {nvcc:?}, building without the fused kernels");
        None
    }
}

fn tk_hipcc() -> Option<PathBuf> {
    tk_rerun();
    let rocm = ["ROCM_PATH", "ROCM_HOME"]
        .iter()
        .find_map(std::env::var_os)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/opt/rocm"));
    let hipcc = rocm.join("bin/hipcc");
    if hipcc.exists() {
        Some(hipcc)
    } else {
        println!("cargo:warning=tachyon-torch: no {hipcc:?}, building without the fused kernels");
        None
    }
}

/// src/tk with nvcc for `TACHYON_TORCH_CUDA_ARCH` (`sm_120`, `sm_90`, ...;
/// default `native`: the GPU of the build machine).
fn build_tk_cuda(nvcc: &Path) -> Option<PathBuf> {
    let arch = std::env::var("TACHYON_TORCH_CUDA_ARCH").unwrap_or_else(|_| "native".into());
    let args = vec![
        "-O3".to_string(),
        "-std=c++17".into(),
        format!("-arch={arch}"),
        "-Xcompiler".into(),
        "-fPIC".into(),
    ];
    tk_compile(nvcc, &args, "TACHYON_TORCH_CUDA_ARCH")
}

/// src/tk with hipcc for `TACHYON_TORCH_HIP_ARCH` (`gfx942`, ...; default
/// `native`). Wave32 targets (RDNA) also set `TACHYON_TORCH_TK_WARP=32`.
fn build_tk_hip(hipcc: &Path) -> Option<PathBuf> {
    let arch = std::env::var("TACHYON_TORCH_HIP_ARCH").unwrap_or_else(|_| "native".into());
    let mut args = vec![
        "-x".to_string(),
        "hip".into(),
        "-O3".into(),
        "-std=c++17".into(),
        format!("--offload-arch={arch}"),
        "-fPIC".into(),
        "-D__HIP_PLATFORM_AMD__=1".into(),
    ];
    if let Ok(w) = std::env::var("TACHYON_TORCH_TK_WARP") {
        args.push(format!("-DTK_WARP={w}"));
    }
    tk_compile(hipcc, &args, "TACHYON_TORCH_HIP_ARCH")
}

/// Compiles src/tk/tk_kernels.cu with the device compiler (which takes its
/// own flags, not a host compiler's) into libtachyon_tk.a in OUT_DIR. The
/// kernels are optional: on a failure the build goes on without them, with a
/// warning.
fn tk_compile(compiler: &Path, args: &[String], arch_var: &str) -> Option<PathBuf> {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let obj = out.join("tk_kernels.o");
    let lib = out.join("libtachyon_tk.a");
    let skip = |what: String| {
        println!(
            "cargo:warning=tachyon-torch: {what}; building without the fused kernels \
             (TACHYON_TORCH_TK=1 will refuse to load). Set {arch_var} on a build machine \
             without the GPU, or TACHYON_TORCH_TK_BUILD=0 to skip them"
        );
        None
    };
    let status = Command::new(compiler)
        .args(args)
        .arg("-c")
        .arg("src/tk/tk_kernels.cu")
        .arg("-o")
        .arg(&obj)
        .status();
    if !status.is_ok_and(|s| s.success()) {
        return skip(format!(
            "{} failed on src/tk/tk_kernels.cu",
            compiler.display()
        ));
    }
    let _ = std::fs::remove_file(&lib);
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".into());
    let status = Command::new(&ar).arg("crs").arg(&lib).arg(&obj).status();
    if !status.is_ok_and(|s| s.success()) {
        return skip(format!("{ar} could not archive {}", obj.display()));
    }
    Some(out)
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
/// it for its own targets only (same as `tachyon-engine/build.rs`).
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
        let version = read_version(&root);
        return Some(Torch {
            root,
            version,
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
                  print(torch.version.hip or '')\n\
                  print(torch.__version__)";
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
    let version = lines
        .next()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned);
    if !valid_root(&root) {
        return None;
    }
    let hip = !hip_version.is_empty() && has_lib(&root.join("lib"), "torch_hip");
    let cuda = hip || (!cuda_version.is_empty() && has_lib(&root.join("lib"), "torch_cuda"));
    Some(Torch {
        root,
        version,
        cxx11_abi,
        cuda,
        hip,
    })
}

/// The torch version next to `include/`: libtorch puts it in `build-version`,
/// a pip `torch` package in `version.py` (the `TORCH_ROOT` path); the Python
/// lookup returns `torch.__version__` directly.
fn read_version(root: &Path) -> Option<String> {
    let build = root.join("build-version");
    println!("cargo:rerun-if-changed={}", build.display());
    if let Ok(v) = std::fs::read_to_string(&build) {
        let v = v.trim();
        if !v.is_empty() {
            return Some(v.to_owned());
        }
    }
    let py = root.join("version.py");
    println!("cargo:rerun-if-changed={}", py.display());
    let text = std::fs::read_to_string(py).ok()?;
    let line = text
        .lines()
        .find(|l| l.trim_start().starts_with("__version__"))?;
    let v = line.split('"').nth(1).or_else(|| line.split('\'').nth(1))?;
    (!v.is_empty()).then(|| v.to_owned())
}

fn valid_root(root: &Path) -> bool {
    root.join("include/ATen/ATen.h").exists() && has_lib(&root.join("lib"), "torch_cpu")
}

fn has_lib(dir: &Path, name: &str) -> bool {
    ["so", "dylib"]
        .iter()
        .any(|ext| dir.join(format!("lib{name}.{ext}")).exists())
}
