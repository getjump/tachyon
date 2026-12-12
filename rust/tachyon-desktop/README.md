# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process. The same crate builds an Android app, a client for a server another computer shares that can also run a small model on the phone itself (see [Phones](#phones)).

## What it does

- Tray / menu-bar icon with a short menu: server status, start/stop/restart, chat, quick prompt, copy the API address, switch profile, open a coding agent, download progress, quit. A click on the icon opens the full window; closing the window keeps the app in the tray.
- Server: preflight before start (binary found, port free, checkpoint on disk, memory against the checkpoint size), live metrics from `/metrics`, logs, a test prompt. The server is stopped with SIGTERM so it can write prefix snapshots, then SIGKILL after 15 s.
- One copy of the weights: the app takes the same `/tmp/tachyon-qwen4.lock` as the on-demand launcher, refuses a busy port, and shows a server it did not start as "External".
- Chat: a plain chat tab over `/v1/chat/completions` with streaming, folded reasoning, Markdown and code copy, per-chat temperature, max tokens and reasoning effort. Sending starts the server if it is stopped. Chats stay in memory unless Keep chats is on.
- Quick prompt: a global shortcut opens a small window over any app; Enter asks, Enter again copies the answer and closes, Esc stops or closes.
- Memory guard: watches swap growth while the server runs and warns at 1 GB a minute; at 3 GB a minute, or with almost no memory left, it warns again or, if set to, stops a server the app started. Idle stop frees the model's memory after a set time without requests. With nice mode on (Settings, Nice mode) the server backs off by itself, the guard only warns, and a server that gave its memory back under pressure (exit code 75) shows as stopped with a notice; the Server page shows the nice level and its reasons.
- Start on the first request: the app listens at the profile's address and runs the server on a loopback port of its own. A request that needs the model starts it and waits for it; health checks and model lists get an answer from the app while it is stopped, so polling clients do not load it. Idle stop unloads it again (turning this on sets 15 min when idle stop was off).
- Clients: every request through the app's proxies carries `x-tachyon-client`: the name of the client token it brought, else its `x-tachyon-client` or the product in its `User-Agent`. The Server page lists the clients with requests, prompt, cached and output tokens and time to first token from the server's per-client metrics. Each named client has its own token for the network share. Pin keeps a client's last generation request (in the app data, `pins/`, readable only by its owner) and sends it again with one output token after every start, so the prefix cache already holds its system prompt.
- Benchmark: one click measures prefill at about 4k and 16k tokens and decode of 256 tokens, behind a random prefix so the prefix cache cannot answer, then an agent trace: a 6k-token coding-agent prompt (rules, tool definitions, code) over three turns of one conversation, with the first token of the cold first turn against the warm later ones and the share of the prompt the cache served. The last 30 runs are kept. The Server page also draws memory and swap over the last hour.
- Best open models: a table of open-weight models joined from public benchmark data (OpenRouter's catalog with Artificial Analysis indices, Epoch AI's benchmark hub, LMArena), grouped into coding, agentic, reasoning and chat, with a fit check against this computer's memory and a link to find an MLX build. The data is cached for a day in `board.json`; each source is shown with its license.
- Models: search Hugging Face for MLX repos with size, quantization and a fits-in-memory check against this computer; downloads with resume, sha256 check against the LFS id, a free-space check and safe delete. Supported checkpoints and DFlash drafts are built in; any other repo can be added and is probed for its architecture. Storage shows the models, the prefix snapshots (cleared only while the server is stopped) and the app data. Copies other apps downloaded are used where they are, never copied: a model missing at its own path shows a copy in the Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`) or LM Studio's models folder, and Found on this computer lists every MLX 4-bit Qwen4 MoE checkpoint there. Ollama's GGUF files are not readable by the MLX engine and are not searched.
- Settings: every `tachyon-cli serve` flag and `TACHYON_*` variable in profiles (Default, Coding agents, Low memory on Apple Silicon, Mock; elsewhere Coding agents sets only the sampling defaults, the one knob of it the cpu backend reads). A test checks that each key is still read by the engine sources. The page lists the settings the profile's backend reads (on mock, only the server and MCP ones); a value set for another backend stays listed with a warning and is left out of the command. The mesh worker's settings (its address, memory and disk, and the mesh token) are listed on every backend, since the worker the Server page starts runs on any of them; of these the server's command gets only the token, and only when it runs a mesh. A second test checks the cpu rows against the sources of a build with only the `portable` feature: a key listed for cpu must be read there, and a hidden one must not be, apart from a few keys read there without effect, each named with its reason; a third checks the backends of each `TACHYON_*` key against the engine's knob registry (`rust/tachyon-core/src/knobs.json`). On the mlx backend the memory budget shows the decode speed to expect on this computer, interpolated from decode measured with budgets of 3, 8 and 16 GB (about 5, 9-14 and 14-17 tok/s, cold) and fully resident (about 90 tok/s). On the cpu backend the backend row says whether the checkpoint fits in memory or is partly read from disk on every token; a memory budget does not apply to it.
- Mesh: Settings, Mesh splits the model across this computer and others running `tachyon-cli worker` or `tachyon-worker`. List the workers, generate a token and copy it to them, and move one slider from speed (keep every layer that fits here; the workers stay idle while the model fits) to save memory (keep as few layers here as the workers can take). The app passes `--mesh`, `--mesh-balance` and `TACHYON_MESH_TOKEN` (in the environment, masked in the preview) and skips its memory check, since the head plans to its own budget; the plan shows in the server log. Find next to Workers lists the workers announced on the network, this computer's own left out, and adds the ticked ones in the order they are ticked, which is the pipeline order.
- Mesh worker: the Server page shares this computer as a worker for a head elsewhere. The app runs `tachyon-cli worker --listen <Address as a worker> [--model <checkpoint>] --cache <app data>/mesh-cache [--cache-gb N] [--mem-gb N]` (on a computer without MLX, `tachyon-worker` found next to `tachyon-cli` or on `PATH`) with `TACHYON_MESH_TOKEN` in the environment only. `--model` is passed when the profile's checkpoint is on this computer; without it, or for a head with another checkpoint, the head sends the layers it assigns and the worker keeps them in the cache for the next time. The card shows from the worker's output whether it listens, which head it serves, the layers it holds or is receiving (with the share received), the space received layers take and the last connection it turned away, with the last lines of its log. Forget, while the worker is stopped, deletes the received layers. The worker is a second process beside the server, not a mode of it: it answers no HTTP, so none of the server's readiness, metrics, idle stop or proxies apply. It takes the same model lock, so a computer serves the model or holds layers for another, not both. While it listens beyond loopback it is announced over mDNS as `_tachyon-mesh._tcp` under `tachyon-worker-<host>.local`, with `v`, `model` (the checkpoint folder name) and `backend` in TXT and no secret. Quitting the app stops it.
- Agents: opens Claude Code, Codex, OpenCode, omp or Aider in a terminal with environment variables pointed at the local server, without changing their configs. The terminal is a Preferences choice (`terminal`): automatic, one of the terminals found on this computer, or a command of your own. Make default writes the server into the agent's own config (`~/.claude/settings.json`, `$CODEX_HOME/config.toml`, `opencode.json`, omp's `models.yml` and `config.yml` in `$PI_CODING_AGENT_DIR`, else `~/.omp/agent`) after a confirmation, keeps a `.before-tachyon` copy, leaves the file readable only by its owner (it can hold an API key) and records the values it replaced; Disconnect puts them back. For omp it adds a `tachyon` provider between marker comments, comments out a `tachyon` provider of the user's own until Disconnect, and sets the `default` role; Disconnect restores that role only while it still names tachyon. Until then the omp entry runs with a separate profile in the app data (`agents/omp`); afterwards it runs with the user's own. An agent that already uses tachyon shows a dimmed Active button, as does the model the active profile serves on the Models page. Add to Tern registers omp and Claude Code as ACP agents in Tern; `tachyon-desktop agents --json` prints the same agents for any other ACP host (see `docs/API.md`, "Desktop app"). Snippets for editors and MCP clients.
- Share on the network: an optional proxy on all interfaces (default port 9001) that accepts requests with the share token or a client token as `Authorization: Bearer` or `x-api-key` and passes them to the server, which stays on loopback. Each request gets a connection of its own, so each one is checked. It announces itself over mDNS as `_tachyon._tcp` under its own host name (`tachyon-<host>.local`), so it never claims the computer's name. Preferences shows the URL, the token and a QR code; Find lists other shared servers for the Remote server setting.
- Engine: the app does not carry the engine. It runs the `tachyon-cli` it finds (see Build and run); when there is none, Preferences, Engine downloads the engine archive of the app's own version from the release, checks its signature against the release key built into the app and keeps it in the app data folder (`engine/VERSION`). After an app update the same button brings the engine to the new version.
- Updates: with a release channel built in, a daily check of the latest GitHub release and a notice when it is newer. A build that also carries the release key installs the update in place (Tauri updater: it stops a server the app started, installs and restarts); other builds link to the release page.

The MLX engine runs on Apple Silicon Macs. On other systems the profiles use the `cpu` backend, the plain-Rust engine of a `tachyon-cli` built with `--features portable`; the app checks with `tachyon-cli probe` that the build has the chosen backend before it starts it. The cpu backend maps the checkpoint instead of loading it, so a checkpoint larger than memory starts without a memory check and reads the part that does not fit from disk on every token; the Models page marks such models "Reads from disk". The Mock profile and a server on another computer (Preferences, Remote server) work everywhere.

## Build and run

```sh
cd rust
cargo build --release -p tachyon-cli
cd tachyon-desktop
cargo run
```

`cargo run -- --hidden` starts in the tray without opening the window; Open at login registers the app with that flag. The app finds `tachyon-cli` at the path set in Preferences, in `$TACHYON_CLI`, next to its own executable, in `../target/release`, in the engine it installed, or on `PATH` (the login shell's, plus `~/.local/bin` and, on macOS, Homebrew's folders).

## From a terminal

The same binary controls the running app, for scripts and SSH sessions:

```sh
tachyon-desktop status            # phase, model, address, speed, memory
tachyon-desktop start [--force]   # waits until the model is loaded
tachyon-desktop stop
tachyon-desktop restart
tachyon-desktop clients           # per-client requests, prompt tokens, cache hits
tachyon-desktop clients add laptop    # prints the new client's token
tachyon-desktop clients remove laptop
tachyon-desktop bench             # the Server page benchmark, agent trace included
tachyon-desktop agents [--json]   # ACP agents on this server, for other apps to start
tachyon-desktop quit
```

`--json` prints the answer as JSON. On macOS the binary is `Tachyon.app/Contents/MacOS/tachyon-desktop`; start the app without a window with `open -a Tachyon --args --hidden`. The app listens for these commands on a loopback port and writes the port and a random token to `control.json` in its data folder, readable only by its owner; the file goes away when the app quits. Exit codes: 0 done, 1 the app refused or failed, 2 the app is not running.

Bundles (`.app`/`.dmg`, `.msi`, `.deb`/`.AppImage`) need the Tauri CLI:

```sh
cargo install tauri-cli --version "^2"
cargo tauri build
```

Linux needs `webkit2gtk-4.1` and `libayatana-appindicator3` (Debian/Ubuntu: `libwebkit2gtk-4.1-dev libayatana-appindicator3-dev`).

On Linux the window's app id (Wayland) and `WM_CLASS` class (X11) are `Tachyon`, the name of the `Tachyon.desktop` entry the `.deb`, `.rpm` and AppImage install, so the desktop shows the app's icon and name. A copy run without a package, such as a downloaded binary or `cargo run`, writes that entry and its icons into `~/.local/share` (`$XDG_DATA_HOME`) at start and keeps its `Exec` pointing at the binary; the entry carries `X-Tachyon-Managed=true` and is removed once a package provides `Tachyon.desktop`. An entry there without that line is left alone.

## Preferences

Preferences are in `config.json` (see below); a key that is missing takes its default.

| key | default | what |
|---|---|---|
| `start_server_on_launch` | `false` | start the server when the app starts |
| `idle_stop_min` | `0` (never) | stop a server the app started after this many minutes without requests |
| `memory_guard` | `warn` | `warn`, `stop` (also stops the server at the critical level) or `off` |
| `quick_shortcut` | `CmdOrCtrl+Shift+Space` | global shortcut for the quick prompt; empty turns it off |
| `terminal` | empty (automatic) | terminal for Open in terminal: a known id (macOS `ghostty`, `iterm`, `wezterm`, `kitty`, `alacritty`, `terminal`; Linux `x-terminal-emulator`, `ghostty`, `gnome-terminal`, `konsole`, `xfce4-terminal`, `kitty`, `alacritty`, `wezterm`, `foot`, `xterm`; Windows `wt`, `cmd`) or a command with `{script}` and `{cwd}`, split like a shell line; without `{script}` the script is the last word. Automatic takes a running known terminal, then an installed one, Terminal last on macOS; `$TERMINAL`, then the first known one on `PATH` on Linux; Windows Terminal, then `cmd` on Windows |
| `chat_save` | `false` | keep chats in the app data directory (`chats.json`) |
| `share`, `share_port`, `share_token` | `false`, `9001`, random | network sharing; a new token is made on first use |
| `on_demand` | `false` | listen at the server's address and start the server on the first request that needs the model |
| `clients` | empty | named client tokens: `name`, `token`, `created` |
| `remote_token` | empty | API key for a remote server shared from another Tachyon app; cleared when the address changes without a new token |
| `update_check` | `true` | daily release check, when the build has a release channel |

Open at login is kept by the OS (a LaunchAgent on macOS), not in the config.

`TACHYON_RELEASES_REPO=owner/name`, set at build time or at run time, names the GitHub repository the update check reads; without it the build has no release channel and makes no update requests. `TACHYON_UPDATE_PUBKEY`, set at build time only, is the release key (the public key of `cargo tauri signer generate`, as printed); with it the app installs updates in place and can download the engine, and both refuse anything the key did not sign. Release builds set both.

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
adb push Qwen3.5-2B-Q4_0.gguf /sdcard/Android/data/me.getjump.tachyon/files/Download/
adb shell chmod 644 /sdcard/Android/data/me.getjump.tachyon/files/Download/Qwen3.5-2B-Q4_0.gguf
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

`--features npu` adds the Hexagon NPU of Snapdragon phones; it needs `../tachyon-ggml/hexagon.sh` (Docker) once after `fetch.sh`, and makes the app about 8 MB larger. Without either feature the app is the client alone and does not build llama.cpp. A build without `--debug` is unsigned unless `gen/android/keystore.properties` (git ignores it) names a keystore with `storeFile` (absolute, or relative to `gen/android`), `storePassword`, `keyAlias` and `keyPassword`; otherwise sign it with `apksigner` from the build tools (the debug key is fine for testing) before `adb install`. Tauri builds the Android app as version 1.0 (`versionCode` 1) unless the version is set: `--config '{"version": "X.Y.Z"}'` gives it the crate's version, as release builds do.

`--target aarch64` builds for 64-bit ARM phones only; leave it out to include all four ABIs. The Android project in `gen/android` is committed (it was made by `cargo tauri android init`); Gradle is capped there at `-Xmx2048m` and two workers, so a build does not take more than a few GB. `tauri.android.conf.json` points the window at `mobile.html` and sets the app id `me.getjump.tachyon`; `capabilities/mobile.json` allows the camera for the QR scanner. The desktop build does not use any of this: `cargo build` and `cargo tauri build` are unchanged.

## Settings for the mesh worker

The profile's Settings, Mesh group holds them next to the head's; `serve` never gets these flags.

| setting | flag | default |
|---|---|---|
| Address as a worker | `--listen` | `0.0.0.0:9101` |
| Memory offered as a worker, GB (Advanced) | `--mem-gb` | three quarters of physical memory |
| Disk for received layers, GB (Advanced) | `--cache-gb` | the memory offered |
| Mesh token | `TACHYON_MESH_TOKEN` | none; a worker refuses to start without one of 16 characters or more |

The checkpoint is the profile's, as for the server, when it is on this computer; the worker starts without one too. A worker on the same port as the server's address is noted in Settings; it cannot start while the server, or the app's listener for Start on the first request, holds that port.

## Test

```sh
cd rust/tachyon-desktop
cargo test
```

## Files

| path | what |
|---|---|
| `src/server.rs` | child process (the server, and the mesh worker), phases, lock, logs, metrics parser |
| `src/settings.rs` | the settings schema, validation, command line |
| `src/hf.rs` | Hugging Face downloader |
| `src/catalog.rs` | built-in models, paths and status |
| `src/agents.rs` | agent launchers and snippets |
| `src/connect.rs` | Make default: agent config edits with backup and undo |
| `src/tern.rs` | Tern ACP agent entries |
| `src/chat.rs` | chat streaming, chat storage |
| `src/quick.rs` | quick prompt window and global shortcut |
| `src/watch.rs` | memory guard, idle detection, memory history |
| `src/bench.rs` | benchmark and its history |
| `src/control.rs` | control port and the terminal commands |
| `src/gate.rs` | the proxy: client names, head rewrite, answers while the server is stopped |
| `src/front.rs` | start on the first request, client tokens, per-client usage, pins and warm-up |
| `src/share.rs` | network share on the proxy, the phone page without a token, mDNS announce and discovery, QR code |
| `src/mesh.rs` | this computer as a mesh worker: its state from the worker's output, mDNS announce and the Find of workers |
| `src/caches.rs` | copies in the Hugging Face cache and LM Studio |
| `src/board.rs` | the best open models table: sources, join, fit |
| `src/storage.rs` | disk use of models and prefix snapshots |
| `src/update.rs` | release check and in-place updates |
| `src/engine.rs` | engine download: release archive, signature check, unpack |
| `src/tray.rs` | tray icon and menu |
| `src/app.rs` | commands for the UI, start preflight, poll loop |
| `src/web.rs` | the phone page's files, built in and served by the share listener |
| `src/mobile.rs` | the Android app's side: link storage, discovery, status and chat requests with the token |
| `src/local.rs` | the model on the phone: download, compute choice, loading and chat through `tachyon-ggml` (`ondevice` feature) |
| `src/work.rs` | the notification while the Android app answers: progress and load once a second, Stop |
| `src/lib.rs` | app entry: the tray app on desktop, `mobile.rs` on Android (`src/main.rs` only calls it) |
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js`; `chat-core.js` (streaming, Markdown) shared with the quick prompt (`quick.html`, `quick.js`, `quick.css`) and the phone page (`mobile.html`, `mobile.css`, `mobile.js`) |
| `gen/android/` | the Android Studio project (Gradle, manifest, the multicast lock in `MainActivity.kt`, the notification's foreground service in `WorkService.kt` and `WorkPlugin.kt`) |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`me.getjump.tachyon/config.json`, mode 0600 on Unix; builds before 0.1 used `dev.tachyon.desktop`, and the app moves that folder on first start); agent profiles that need a directory go in the app data directory.
