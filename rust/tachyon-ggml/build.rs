use std::env;
use std::path::{Path, PathBuf};

const ANDROID_ARM_ARCH: &str = "armv8.2-a+dotprod+fp16";
const ANDROID_PLATFORM: &str = "android-24";

fn ndk_root() -> PathBuf {
    for key in [
        "ANDROID_NDK_HOME",
        "NDK_HOME",
        "ANDROID_NDK_ROOT",
        "ANDROID_NDK",
    ] {
        if let Some(v) = env::var_os(key) {
            let p = PathBuf::from(v);
            if p.join("build/cmake/android.toolchain.cmake").exists() {
                return p;
            }
        }
    }
    panic!("building for Android needs the NDK: set NDK_HOME (or ANDROID_NDK_HOME) to its root");
}

fn on(cfg: &mut cmake::Config, keys: &[&str], value: &str) {
    for k in keys {
        cfg.define(k, value);
    }
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    for key in [
        "TACHYON_GGML_VENDOR",
        "TACHYON_GGML_ARM_ARCH",
        "NDK_HOME",
        "ANDROID_NDK_HOME",
    ] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-changed=src/opencl.c");
    println!("cargo:rerun-if-changed=src/npu.cpp");
    println!("cargo::rustc-check-cfg=cfg(tg_npu)");

    let vendor = env::var_os("TACHYON_GGML_VENDOR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("vendor"));
    let llama = vendor.join("llama.cpp");
    if !llama.join("include/llama.h").exists() {
        panic!(
            "llama.cpp sources are missing at {}: run rust/tachyon-ggml/fetch.sh first",
            llama.display()
        );
    }
    let android = env::var("CARGO_CFG_TARGET_OS").unwrap() == "android";
    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    if android && target_arch != "aarch64" {
        // ANDROID_ABI below is arm64-v8a and the kernels need armv8.2: any other ABI would build
        // an arm64 llama.cpp and fail at link, minutes in.
        panic!(
            "tachyon-ggml builds for 64-bit ARM Android only, not {target_arch}: pass --target aarch64 to `cargo tauri android build`, or leave out the `ondevice` feature"
        );
    }
    // A fetch.sh bump changes the checkout's HEAD and its headers; either rebuilds llama.cpp.
    let head = llama.join(".git/HEAD");
    if head.exists() {
        println!("cargo:rerun-if-changed={}", head.display());
    }
    println!("cargo:rerun-if-changed={}", llama.join("include").display());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    let mut cfg = cmake::Config::new(&llama);
    cfg.profile("Release").build_target("llama");
    on(
        &mut cfg,
        &[
            "BUILD_SHARED_LIBS",
            "LLAMA_BUILD_COMMON",
            "LLAMA_BUILD_TESTS",
            "LLAMA_BUILD_TOOLS",
            "LLAMA_BUILD_EXAMPLES",
            "LLAMA_BUILD_SERVER",
            "LLAMA_BUILD_APP",
            "LLAMA_CURL",
            "LLAMA_OPENSSL",
            "GGML_NATIVE",
            "GGML_LLAMAFILE",
            "GGML_OPENMP",
            "GGML_METAL",
            "GGML_BLAS",
            "GGML_ACCELERATE",
            "GGML_VULKAN",
            "GGML_BACKEND_DL",
        ],
        "OFF",
    );
    if vendor.join("kleidiai/CMakeLists.txt").exists() {
        cfg.define("FETCHCONTENT_SOURCE_DIR_KLEIDIAI", vendor.join("kleidiai"));
    }

    let mut libs = vec!["llama", "ggml", "ggml-cpu", "ggml-base"];
    if android {
        let headers = vendor.join("OpenCL-Headers");
        if !headers.join("CL/cl.h").exists() {
            panic!(
                "OpenCL headers are missing at {}: run rust/tachyon-ggml/fetch.sh first",
                headers.display()
            );
        }
        cc::Build::new()
            .file("src/opencl.c")
            .include(&headers)
            .warnings(false)
            .compile("tachyon_opencl");
        let ndk = ndk_root();
        let arch =
            env::var("TACHYON_GGML_ARM_ARCH").unwrap_or_else(|_| ANDROID_ARM_ARCH.to_string());
        cfg.define(
            "CMAKE_TOOLCHAIN_FILE",
            ndk.join("build/cmake/android.toolchain.cmake"),
        )
        .define("ANDROID_ABI", "arm64-v8a")
        .define("ANDROID_PLATFORM", ANDROID_PLATFORM)
        .define("ANDROID_STL", "c++_static")
        .define("GGML_CPU_KLEIDIAI", "ON")
        .define("GGML_CPU_ARM_ARCH", &arch)
        .define("GGML_OPENCL", "ON")
        .define("GGML_OPENCL_USE_ADRENO_KERNELS", "ON")
        .define("GGML_OPENCL_EMBED_KERNELS", "ON")
        .define("OpenCL_INCLUDE_DIR", &headers)
        .define("OpenCL_LIBRARY", out.join("libtachyon_opencl.a"));
        libs.insert(2, "ggml-opencl");
        libs.push("kleidiai");
        println!("cargo:rustc-env=TACHYON_GGML_ARM_ARCH={arch}");
    } else {
        cfg.define("GGML_OPENCL", "OFF");
    }
    let dst = cfg.build();
    let build = dst.join("build");

    for lib in &libs {
        let dir = find_lib(&build, lib)
            .unwrap_or_else(|| panic!("lib{lib}.a was not built under {}", build.display()));
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={lib}");
    }

    let npu = android && env::var_os("CARGO_FEATURE_HEXAGON").is_some();
    let mut htp = String::from("pub static HTP: &[(&str, &[u8])] = &[\n");
    if npu {
        for (name, path) in hexagon(&vendor, &llama) {
            htp += &format!(
                "    ({name:?}, include_bytes!({:?})),\n",
                path.display().to_string()
            );
        }
    }
    htp += "];\n";
    std::fs::write(out.join("htp.rs"), htp).unwrap();

    let mut shim = cc::Build::new();
    shim.cpp(true)
        .std("c++17")
        .file("src/shim.cpp")
        .include(llama.join("include"))
        .include(llama.join("ggml/include"))
        .warnings(false);
    if android {
        shim.cpp_link_stdlib(Some("c++_static"));
        println!("cargo:rustc-link-lib=c++abi");
        println!("cargo:rustc-link-lib=dylib=log");
    }
    shim.compile("tachyon_ggml_shim");
}

/// Builds the ARM side of ggml's Hexagon backend from the files hexagon.sh
/// made, and returns the NPU libraries to embed, one per Hexagon version.
fn hexagon(vendor: &Path, llama: &Path) -> Vec<(String, PathBuf)> {
    let hex = vendor.join("hexagon");
    let stub = hex.join("gen/htp_iface_stub.c");
    let made_for = std::fs::read_to_string(hex.join("llama-commit")).unwrap_or_default();
    let commit = std::process::Command::new("git")
        .arg("-C")
        .arg(llama)
        .args(["rev-parse", "HEAD"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    if !stub.exists() || made_for.trim() != commit {
        panic!(
            "the Hexagon files at {} are missing or were made for other llama.cpp sources: run rust/tachyon-ggml/hexagon.sh",
            hex.display()
        );
    }
    println!("cargo:rerun-if-changed={}", hex.display());
    let src = llama.join("ggml/src/ggml-hexagon");
    let includes = [
        llama.join("ggml/include"),
        llama.join("ggml/src"),
        src.clone(),
        src.join("htp"),
        hex.join("gen"),
        hex.join("sdk/incs"),
        hex.join("sdk/incs/stddef"),
    ];
    cc::Build::new()
        .file(&stub)
        .includes(&includes)
        .warnings(false)
        .compile("tachyon_htp_stub");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .files(
            [
                "ggml-hexagon.cpp",
                "htp-drv.cpp",
                "htp-fusion.cpp",
                "htp-kparams.cpp",
                "htp-lower.cpp",
                "htp-opnode.cpp",
                "htp-repack.cpp",
            ]
            .map(|f| src.join(f)),
        )
        .file("src/npu.cpp")
        .includes(&includes)
        .define("NDEBUG", None)
        .cpp_link_stdlib(Some("c++_static"))
        .warnings(false)
        .compile("tachyon_hexagon");
    let mut skels: Vec<(String, PathBuf)> = std::fs::read_dir(hex.join("lib"))
        .map(|d| {
            d.flatten()
                .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
                .collect()
        })
        .unwrap_or_default();
    skels.retain(|(n, _)| n.starts_with("libggml-htp-") && n.ends_with(".so"));
    skels.sort();
    if skels.is_empty() {
        panic!(
            "no NPU libraries under {}: run rust/tachyon-ggml/hexagon.sh",
            hex.join("lib").display()
        );
    }
    println!("cargo:rustc-cfg=tg_npu");
    skels
}

fn find_lib(root: &Path, name: &str) -> Option<PathBuf> {
    let file = format!("lib{name}.a");
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                if !p.ends_with("CMakeFiles") {
                    stack.push(p);
                }
            } else if p.file_name().is_some_and(|f| f == file.as_str()) {
                return Some(dir);
            }
        }
    }
    None
}
