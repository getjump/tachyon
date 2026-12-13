fn main() {
    #[cfg(feature = "vulkan")]
    {
        let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        println!("cargo:rerun-if-changed=src/vulkan/matvec.comp");
        println!("cargo:rerun-if-changed=src/vulkan/runtime.cpp");
        for (file, shuffle) in [("matvec.spv", false), ("matvec_shuffle.spv", true)] {
            let mut cmd = std::process::Command::new("glslc");
            if shuffle {
                cmd.arg("-DMATVEC_SHUFFLE");
            }
            let status = cmd
                .args([
                    "--target-env=vulkan1.2",
                    "-O",
                    "src/vulkan/matvec.comp",
                    "-o",
                ])
                .arg(out.join(file))
                .status()
                .expect("the Vulkan feature requires glslc on PATH");
            assert!(status.success(), "failed to compile {file}");
        }
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .file("src/vulkan/runtime.cpp")
            .compile("tachyon_vulkan");
        println!("cargo:rustc-link-lib=vulkan");
    }
}
