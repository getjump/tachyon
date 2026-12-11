# tachyon-ggml

The runtime behind the Android app's on-device mode: llama.cpp built from
source and linked statically, a small C shim (`src/shim.cpp`) and a Rust API
(`src/lib.rs`, `src/chat.rs`). It is apart from the tachyon engine: no MLX,
its own workspace, and only `tachyon-desktop` uses it, with
`--features ondevice`.

## What runs where

- **CPU:** ggml's CPU backend with KleidiAI micro-kernels. The build targets
  Armv8.2 with dot product and fp16; KleidiAI picks i8mm and SME kernels at
  run time on CPUs that have them, so a newer `-march` gains nothing.
  `cpu_check()` refuses a CPU without the build's features before anything
  runs.
- **GPU:** the OpenCL backend with the Adreno kernels built in.
  `libOpenCL.so` is opened at run time (`src/opencl.c`, generated from the
  OpenCL headers), so a phone without it gets the CPU; the app's manifest
  declares it as an optional native library. Kernels compile on the first GPU
  load (about 45 s); `set_kernel_cache` keeps them for the next loads.
- **Both:** a `Prefill` is a second copy of the model on the GPU that reads
  long prompts; `Engine::set_prefill` hands it to an engine on the CPU, which
  moves the sequence state over, lets the GPU read the prompt, takes the state
  back and generates. The app's default compute is this.

Each load runs one short batch and one decode step and clears them, so the
first request does not pay for lazy setup.

## Prompt cache

Qwen3.5 mixes recurrent layers with attention, and the recurrent state cannot
be cut back to an earlier position. `Engine` keeps the prompt text its cache
holds and reuses the cache only when the next prompt extends that text, or
shares a token prefix the cache can keep. `chat::chatml(.., as_generated:
true)` renders earlier answers the way the model produced them (with the empty
thinking block), so each turn of a chat extends the last one and only the new
message is read.

## Numbers

Qwen3.5 2B Q4_0 on a Snapdragon 8 Elite Gen 5 phone (8 Oryon cores, Adreno
840), 6 threads, `llama-bench` tokens/s, each run after the CPU cooled below
42 C:

| build | prompt (512) | generation (128) |
|---|---|---|
| CPU, Armv8.6 build | 163 | 35.9 |
| CPU, Armv8.2 build | 159 | 37.9 |
| GPU, OpenCL with flash attention | 637 | 16 to 30 |
| GPU, Vulkan (NDK `glslc`) | 74 | 27 |

The GPU reads prompts four times faster; the CPU generates faster and more
steadily. With `examples/run.rs` and an 863-token prompt: CPU, first token
after 6.3 s and 23 tokens/s; GPU, 1.3 s and 26; GPU reading and CPU
generating, 1.8 s and 31. Loads take 5 s on the CPU and 9 s on the GPU with
the kernel cache. Vulkan is slow because the NDK's shader compiler lacks the
cooperative matrix and integer dot product extensions. The Hexagon NPU
backend of llama.cpp is not built: it needs the Hexagon SDK.

## Build

```sh
./fetch.sh       # llama.cpp, KleidiAI and OpenCL-Headers at pinned commits, into vendor/
cargo test       # host build, CPU only
```

For Android set `NDK_HOME` (or `ANDROID_NDK_HOME`) and the C toolchain of the
target; the Tauri CLI does both when it builds the app. The example runs on a
phone over `adb`:

```sh
T=$NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin
export CC_aarch64_linux_android=$T/aarch64-linux-android24-clang \
  CXX_aarch64_linux_android=$T/aarch64-linux-android24-clang++ \
  AR_aarch64_linux_android=$T/llvm-ar \
  CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$T/aarch64-linux-android24-clang
cargo build --release --target aarch64-linux-android --example run
adb push target/aarch64-linux-android/release/examples/run /data/local/tmp/t/
adb shell 'cd /data/local/tmp/t && mkdir -p lib && ln -sf /vendor/lib64/libOpenCL.so lib/ &&
  LD_LIBRARY_PATH=$PWD/lib ./run Qwen3.5-2B-Q4_0.gguf hybrid:GPUOpenCL @long'
```

The second argument is a device (`CPU`, `GPUOpenCL`) or `hybrid:<GPU>`;
`@long` is a built-in long prompt. Point `LD_LIBRARY_PATH` at a folder with a
link to the vendor `libOpenCL.so`, not at `/vendor/lib64` itself, which breaks
the linker for system libraries.

| variable | default | meaning |
|---|---|---|
| `TACHYON_GGML_VENDOR` | `vendor/` | where `fetch.sh` puts the sources and `build.rs` reads them |
| `TACHYON_GGML_ARM_ARCH` | `armv8.2-a+dotprod+fp16` | `-march` of ggml's CPU code on Android; `cpu_check()` follows it |
| `NDK_HOME`, `ANDROID_NDK_HOME` | unset | the NDK for Android builds |
| `TACHYON_GGML_KERNEL_CACHE` | unset | example only: folder for compiled OpenCL kernels |
| `TACHYON_GGML_VERBOSE` | unset | example only: `1` prints llama.cpp's log |
