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

    let include = mlx.join("include");
    let lib = mlx.join("lib");
    // macOS links MLX's Metal backend; elsewhere the same C++ API runs on
    // whatever libmlx.so was built with (CUDA or CPU).
    let metal = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let libmlx = if metal { "libmlx.dylib" } else { "libmlx.so" };
    assert!(
        include.join("mlx/mlx.h").exists(),
        "MLX headers not found in {include:?}"
    );
    assert!(lib.join(libmlx).exists(), "{libmlx} not found in {lib:?}");

    println!("cargo:rustc-link-search=native={}", lib.display());
    println!("cargo:rustc-link-lib=dylib=mlx");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib.display());
    println!("cargo:rerun-if-env-changed=MLX_ROOT");
    println!("cargo:rustc-env=TACHYON_MLX_ROOT={}", mlx.display());
    println!("cargo:rerun-if-changed=src/bridge.cc");
    println!("cargo:rerun-if-changed=src/bridge.h");
    println!("cargo:rerun-if-changed=src/direct.cc");
    println!("cargo:rerun-if-changed=src/fused.cc");
    println!("cargo:rerun-if-changed=src/no_metal.cc");

    let mut build = cxx_build::bridge("src/lib.rs");
    build.file("src/bridge.cc");
    if metal {
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=QuartzCore");
        write_metal_sources(&include);
        build
            .file("src/direct.cc")
            .file("src/fused.cc")
            .include(include.join("metal_cpp"))
            .define("TACHYON_METAL", "1");
    } else {
        write_empty_metal_sources();
        build.file("src/no_metal.cc");
    }
    build
        .include(&include)
        .include("src")
        .flag_if_supported("-std=c++20")
        .flag_if_supported("-Wno-unused-parameter")
        .flag_if_supported("-fexceptions")
        .compile("tachyon_mlx_bridge");
}

/// Without Metal there is no MSL preamble; the constants stay empty so the
/// crate compiles and every Metal-only path reports itself unavailable.
fn write_empty_metal_sources() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for name in ["mlx_preamble.metal", "mlx_quantized.metal", "mlx_qmm.metal"] {
        std::fs::write(out_dir.join(name), "").unwrap();
    }
}

const KERNELS: &str = "mlx/backend/metal/kernels";

/// Inline one MLX kernel header and the MLX headers it includes, once each.
fn flatten(
    include: &std::path::Path,
    rel: &str,
    seen: &mut std::collections::HashSet<String>,
    out: &mut String,
) {
    if !seen.insert(rel.to_owned()) {
        return;
    }
    let path = include.join(rel);
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#pragma once") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#include \"") {
            flatten(include, rest.trim_end_matches('"'), seen, out);
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
}

/// The MSL the fused kernels build on, taken from the headers of the MLX this
/// crate links, so helper arithmetic is the linked version's own.
fn write_metal_sources(include: &std::path::Path) {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut seen = std::collections::HashSet::new();
    let mut preamble = String::new();
    for header in ["utils.h", "unary_ops.h", "binary_ops.h"] {
        flatten(
            include,
            &format!("{KERNELS}/{header}"),
            &mut seen,
            &mut preamble,
        );
    }
    std::fs::write(out_dir.join("mlx_preamble.metal"), preamble).unwrap();

    let path = include.join(format!("{KERNELS}/quantized.h"));
    println!("cargo:rerun-if-changed={}", path.display());
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let lines: Vec<&str> = text.lines().collect();
    let start = lines
        .iter()
        .position(|l| l.starts_with("#define MLX_MTL_CONST"))
        .expect("quantized.h: MLX_MTL_CONST");
    let marker = lines
        .iter()
        .position(|l| l.contains("void qmm_t_impl("))
        .expect("quantized.h: qmm_t_impl");
    let end = (0..marker)
        .rev()
        .find(|&i| lines[i].starts_with("template <"))
        .expect("quantized.h: qmm_t_impl template");
    let mut quantized = lines[start..end].join("\n");
    quantized.push('\n');
    std::fs::write(out_dir.join("mlx_quantized.metal"), quantized).unwrap();

    let mut seen = std::collections::HashSet::new();
    let mut qmm = String::new();
    for header in [
        "utils.h",
        "steel/gemm/gemm.h",
        "quantized_utils.h",
        "quantized.h",
    ] {
        flatten(include, &format!("{KERNELS}/{header}"), &mut seen, &mut qmm);
    }
    std::fs::write(out_dir.join("mlx_qmm.metal"), qmm).unwrap();
}
