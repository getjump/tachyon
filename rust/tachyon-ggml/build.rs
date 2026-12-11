use std::env;
use std::path::{Path, PathBuf};

const ANDROID_ARM_ARCH: &str = "armv8.2-a+dotprod+fp16";
const ANDROID_PLATFORM: &str = "android-24";

fn ndk_root() -> PathBuf {
    for key in ["ANDROID_NDK_HOME", "NDK_HOME", "ANDROID_NDK_ROOT", "ANDROID_NDK"] {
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
    for key in ["TACHYON_GGML_VENDOR", "TACHYON_GGML_ARM_ARCH", "NDK_HOME", "ANDROID_NDK_HOME"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-changed=src/opencl.c");

    let vendor = env::var_os("TACHYON_GGML_VENDOR").map(PathBuf::from).unwrap_or_else(|| manifest.join("vendor"));
    let llama = vendor.join("llama.cpp");
    if !llama.join("include/llama.h").exists() {
        panic!("llama.cpp sources are missing at {}: run rust/tachyon-ggml/fetch.sh first", llama.display());
    }
    let android = env::var("CARGO_CFG_TARGET_OS").unwrap() == "android";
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
            panic!("OpenCL headers are missing at {}: run rust/tachyon-ggml/fetch.sh first", headers.display());
        }
        cc::Build::new()
            .file("src/opencl.c")
            .include(&headers)
            .warnings(false)
            .compile("tachyon_opencl");
        let ndk = ndk_root();
        let arch = env::var("TACHYON_GGML_ARM_ARCH").unwrap_or_else(|_| ANDROID_ARM_ARCH.to_string());
        cfg.define("CMAKE_TOOLCHAIN_FILE", ndk.join("build/cmake/android.toolchain.cmake"))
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
        let dir = find_lib(&build, lib).unwrap_or_else(|| panic!("lib{lib}.a was not built under {}", build.display()));
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={lib}");
    }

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

fn find_lib(root: &Path, name: &str) -> Option<PathBuf> {
    let file = format!("lib{name}.a");
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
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
