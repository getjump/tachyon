# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process. The same crate builds an Android app, a client for a server another computer shares that can also run a small model on the phone itself (see [Phones](#phones)).

## What it does

- Tray / menu-bar icon with a short menu: server status, start/stop/restart, copy the API address, switch profile, open a coding agent, download progress, quit. A click on the icon opens the full window; closing the window keeps the app in the tray.
- Server: preflight before start (binary found, port free, checkpoint on disk, memory against the checkpoint size), live metrics from `/metrics`, logs, a test prompt. The server is stopped with SIGTERM so it can write prefix snapshots, then SIGKILL after 15 s.
- One copy of the weights: the app takes the same `/tmp/tachyon-qwen4.lock` as the on-demand launcher, refuses a busy port, and shows a server it did not start as "External".
- Models: downloads from Hugging Face (or `HF_ENDPOINT`) with resume, sha256 check against the LFS id, a free-space check and safe delete. Supported checkpoints and DFlash drafts are built in; any other repo can be added and is probed for its architecture.
- Settings: every `tachyon-cli serve` flag and `TACHYON_*` variable in profiles (Default, Coding agents, Low memory, Mock). A test checks that each key is still read by the engine sources.
- Agents: opens Claude Code, Codex, OpenCode, omp or Aider in a terminal with environment variables pointed at the local server; their global configs are not changed. Snippets for editors and MCP clients.

The engine runs on Apple Silicon Macs only. On other systems the app downloads models, runs the Mock profile, or connects to a server on a Mac (Preferences, Remote server).

## Build and run

```sh
cd rust
cargo build --release -p tachyon-cli
cd tachyon-desktop
cargo run
```

`cargo run -- --hidden` starts in the tray without opening the window. The app finds `tachyon-cli` next to its own executable, in `../target/release`, on `PATH`, or at the path set in Preferences.

Bundles (`.app`/`.dmg`, `.msi`, `.deb`/`.AppImage`) need the Tauri CLI:

```sh
cargo install tauri-cli --version "^2"
cargo tauri build
```

Linux needs `webkit2gtk-4.1` and `libayatana-appindicator3` (Debian/Ubuntu: `libwebkit2gtk-4.1-dev libayatana-appindicator3-dev`).

## Phones

A phone is a client of a tachyon server that runs on a Mac in the same network; an Android build with the `ondevice` feature can also run a small model on the phone (see [Model on the phone](#model-on-the-phone)). Both ways in use the same page (`ui/mobile.html`, `mobile.css`, `mobile.js`): chat with streaming and a thinking section, and a status tab with readiness, model id and the server's metrics.

**On the Mac:** Preferences, Share on the network. The app shows an address, the token, and a QR code that encodes `http://<mac-ip>:<port>/#token=<token>`. Anyone with the token can use the server; make a new token to cut off a phone.

**Android app.** It looks for servers announced as `_tachyon._tcp` over mDNS (the app holds a Wi-Fi multicast lock while it is open) and lists them. Pair by scanning the QR code with the app, or enter the address and paste the token; a pasted link with `#token=` fills both. The app checks the pair against the server before it keeps it. The link is stored in the app's private storage (`phone.json`, mode 0600, excluded from Android backups), and the page never sees the token: the app adds it to every request. On an emulator mDNS does not cross the virtual network; enter `10.0.2.2:<port>`, which is the host machine.

**Notification.** While an answer runs, from the Mac or from the model on the phone, the Android app shows an ongoing notification and runs as a foreground service, so the answer goes on with the app in the background. Collapsed, it shows tokens and speed; expanded, also the time to the first token and where the answer runs, and for a model on the phone the app's memory (in RAM and in swap), the phone's free memory, the app's share of the CPU and the phone's heat. **Stop** ends the answer, and so does swiping the app away from recent apps. On Android 13 and newer the app asks for the notification permission with the first answer; without it the answer still runs, with no notification in the shade.

**iPhone, or any browser.** Point the Camera at the QR code and open the link in Safari, or type `http://<mac-ip>:<port>/` and paste the token. The share listener serves the page itself, so there is nothing to install. The page reads the token from the URL fragment, which a browser does not send to any server, keeps it in `localStorage`, and removes it from the address bar. The page talks to the same origin, so there is no CORS or mixed content. Notes: the page is plain `http` on the local network; Safari may clear site storage after a week without a visit, then scan the code again; a home-screen copy may keep its storage apart from Safari's, so paste the token once there.

**What the share listener answers without a token:** `GET` and `HEAD` of `/`, `/mobile.css`, `/mobile.js`, `/tokens.css`, `/chat-core.js`, `/icon.png` and `/favicon.ico`, which are fixed files built into the app (`src/web.rs`). Every other request needs the token, and the token is checked on every request (the proxy closes the connection after one answer). `docs/API.md` has the list.

**Trust.** The token is a bearer secret and travels in plain `http` on the local network, like for any other client of the share address, so share only on a network you trust. Another device on that network can announce `_tachyon._tcp` too: pair with the QR code (it carries the address and the token together), or compare the address in the list with the one the Mac shows before you paste the token, and make a new token if a phone or a network is in doubt. Connections that have not shown a token are limited in total and per address, and are cut after 10 seconds.

### Model on the phone

Android builds with the `ondevice` feature also show a **Run on this phone** card on the connect screen. It downloads Qwen3.5 2B (Q4_0 GGUF, 1.2 GB) from Hugging Face into the app's private storage and checks its SHA-256; a download pauses and resumes. **Start** opens the chat on the phone, without a Mac and, once the model is there, without a network; the menu switches between the phone and a Mac. The runtime is `rust/tachyon-ggml` (llama.cpp): the tachyon engine and its models do not run on a phone.

**Compute.** In builds with the `npu` feature, on a Snapdragon phone whose Hexagon NPU the build supports (Snapdragon 8 Gen 2 to 8 Elite Gen 5), *Fastest* (the default) runs everything on the NPU: on the test phone it read an 863-token prompt in 0.15 s and generated 47 tokens/s, against 1.3 s and 25 on the GPU and 4.5 s and 28 on the CPU, and loaded in under 2 s. The NPU's session opens with the first load there and stays open until the app exits. Elsewhere, or when the NPU fails to start, *Fastest* answers on the CPU and, when the phone has an OpenCL GPU (Adreno), loads a second copy on the GPU in the background that reads prompts of 96 tokens or more and hands the state back; the GPU reads prompts about four times faster, the CPU generates faster. *CPU*, *GPU* and *NPU* run everything on one of them. The first GPU load compiles kernels (about 45 s) and keeps them in the app's cache folder; later loads take seconds. Fastest holds two copies of the model: on the test phone Android counted about 2.7 GB for the app, besides the GPU's copy, and moved part of it to swap between messages, which costs the next answer a few hundred milliseconds.

**Status.** In on-device mode the status tab shows answer and prompt speed (and where the prompt was read), time to first token, how much of the prompt came from the cache, context use, and load time. Each chat turn reuses the cache of the previous one, so only the new message is read.

**Limits.** The model needs a 64-bit ARM CPU with dot product instructions (Snapdragon 855 and newer, and alike); on others the card says so and the app stays a client. Context is 8192 tokens; a longer chat asks to start a new one. Reasoning effort turns on the model's thinking.

To skip the download, copy the file into the app's external folder. Before the first answer the app checks its SHA-256 while it moves it into private storage, so a wrong or changed file is never loaded:

```sh
adb push Qwen3.5-2B-Q4_0.gguf /sdcard/Android/data/dev.tachyon.mobile/files/Download/
adb shell chmod 644 /sdcard/Android/data/dev.tachyon.mobile/files/Download/Qwen3.5-2B-Q4_0.gguf
```

The file `adb` writes belongs to the shell user, so without `chmod` the app cannot read it. Checking and moving the file takes about 12 s on a recent phone.

### Build the Android app

Needs the Android SDK (a platform and build tools for the `compileSdk` in `gen/android/app/build.gradle.kts`), an NDK (r27 or newer), JDK 17 or newer, and the Rust targets and Tauri CLI:

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
cargo install tauri-cli --version "^2" --locked
export ANDROID_HOME=/path/to/android-sdk
export NDK_HOME=$ANDROID_HOME/ndk/<version>
export JAVA_HOME=/path/to/jdk
```

`rustup` must provide `cargo` and `rustc` (a distribution `rustc` has no Android standard library). Then, in this folder:

```sh
cargo tauri android build --debug --apk --target aarch64
adb install -r gen/android/app/build/outputs/apk/universal/debug/app-universal-debug.apk
```

For the model on the phone, fetch llama.cpp once and add the feature (64-bit ARM only):

```sh
../tachyon-ggml/fetch.sh
cargo tauri android build --apk --target aarch64 --features ondevice
```

`--features npu` adds the Hexagon NPU of Snapdragon phones; it needs `../tachyon-ggml/hexagon.sh` (Docker) once after `fetch.sh`, and makes the app about 8 MB larger. Without either feature the app is the client alone and does not build llama.cpp. A build without `--debug` is unsigned: sign it with `apksigner` from the build tools (the debug key is fine for testing) before `adb install`.

`--target aarch64` builds for 64-bit ARM phones only; leave it out to include all four ABIs. The Android project in `gen/android` is committed (it was made by `cargo tauri android init`); Gradle is capped there at `-Xmx2048m` and two workers, so a build does not take more than a few GB. `tauri.android.conf.json` points the window at `mobile.html` and sets the app id `dev.tachyon.mobile`; `capabilities/mobile.json` allows the camera for the QR scanner. The desktop build does not use any of this: `cargo build` and `cargo tauri build` are unchanged.

## Test

```sh
cd rust/tachyon-desktop
cargo test
```

## Files

| path | what |
|---|---|
| `src/server.rs` | child process, phases, lock, logs, metrics parser |
| `src/settings.rs` | the settings schema, validation, command line |
| `src/hf.rs` | Hugging Face downloader |
| `src/catalog.rs` | built-in models, paths and status |
| `src/agents.rs` | agent launchers and snippets |
| `src/tray.rs` | tray icon and menu |
| `src/app.rs` | commands for the UI, start preflight, poll loop |
| `src/share.rs` | sharing on the network: token proxy, mDNS announce and discovery, QR code |
| `src/web.rs` | the phone page's files, built in and served by the share listener |
| `src/mobile.rs` | the Android app's side: link storage, discovery, status and chat requests with the token |
| `src/local.rs` | the model on the phone: download, compute choice, loading and chat through `tachyon-ggml` (`ondevice` feature) |
| `src/lib.rs` | app entry: the tray app on desktop, `mobile.rs` on Android (`src/main.rs` only calls it) |
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js`; the phone page: `mobile.html`, `mobile.css`, `mobile.js` |
| `src/work.rs` | the notification while the Android app answers: progress and load once a second, Stop |
| `gen/android/` | the Android Studio project (Gradle, manifest, the multicast lock in `MainActivity.kt`, the notification's foreground service in `WorkService.kt` and `WorkPlugin.kt`) |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`dev.tachyon.desktop/config.json`, mode 0600 on Unix); agent profiles that need a directory go in the app data directory.
