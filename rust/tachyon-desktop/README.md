# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process.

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
- Agents: opens Claude Code, Codex, OpenCode, omp or Aider in a terminal with environment variables pointed at the local server, without changing their configs. Make default writes the server into the agent's own config (`~/.claude/settings.json`, `$CODEX_HOME/config.toml`, `opencode.json`) after a confirmation, keeps a `.before-tachyon` copy, leaves the file readable only by its owner (it can hold an API key) and records the values it replaced; Disconnect puts them back. Add to Tern registers omp and Claude Code as ACP agents in Tern; `tachyon-desktop agents --json` prints the same agents for any other ACP host (see `docs/API.md`, "Desktop app"). Snippets for editors and MCP clients.
- Share on the network: an optional proxy on all interfaces (default port 9001) that accepts requests with the share token or a client token as `Authorization: Bearer` or `x-api-key` and passes them to the server, which stays on loopback. Each request gets a connection of its own, so each one is checked. It announces itself over mDNS as `_tachyon._tcp` under its own host name (`tachyon-<host>.local`), so it never claims the computer's name. Preferences shows the URL, the token and a QR code; Find lists other shared servers for the Remote server setting.
- Updates: with a release channel built in, a daily check of the latest GitHub release and a notice when it is newer.

The MLX engine runs on Apple Silicon Macs. On other systems the profiles use the `cpu` backend, the plain-Rust engine of a `tachyon-cli` built with `--features portable`; the app checks with `tachyon-cli probe` that the build has the chosen backend before it starts it. The cpu backend maps the checkpoint instead of loading it, so a checkpoint larger than memory starts without a memory check and reads the part that does not fit from disk on every token; the Models page marks such models "Reads from disk". The Mock profile and a server on another computer (Preferences, Remote server) work everywhere.

## Build and run

```sh
cd rust
cargo build --release -p tachyon-cli
cd tachyon-desktop
cargo run
```

`cargo run -- --hidden` starts in the tray without opening the window; Open at login registers the app with that flag. The app finds `tachyon-cli` next to its own executable, in `../target/release`, on `PATH`, or at the path set in Preferences.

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
| `chat_save` | `false` | keep chats in the app data directory (`chats.json`) |
| `share`, `share_port`, `share_token` | `false`, `9001`, random | network sharing; a new token is made on first use |
| `on_demand` | `false` | listen at the server's address and start the server on the first request that needs the model |
| `clients` | empty | named client tokens: `name`, `token`, `created` |
| `remote_token` | empty | API key for a remote server shared from another Tachyon app; cleared when the address changes without a new token |
| `update_check` | `true` | daily release check, when the build has a release channel |

Open at login is kept by the OS (a LaunchAgent on macOS), not in the config.

`TACHYON_RELEASES_REPO=owner/name`, set at build time or at run time, names the GitHub repository the update check reads; without it the build has no release channel and makes no update requests.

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
| `src/share.rs` | network share on the proxy, mDNS announce and discovery, QR code |
| `src/mesh.rs` | this computer as a mesh worker: its state from the worker's output, mDNS announce and the Find of workers |
| `src/caches.rs` | copies in the Hugging Face cache and LM Studio |
| `src/board.rs` | the best open models table: sources, join, fit |
| `src/storage.rs` | disk use of models and prefix snapshots |
| `src/update.rs` | release check |
| `src/tray.rs` | tray icon and menu |
| `src/app.rs` | commands for the UI, start preflight, poll loop |
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js`; `chat-core.js` (streaming, Markdown) shared with the quick prompt (`quick.html`, `quick.js`, `quick.css`) |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`dev.tachyon.desktop/config.json`, mode 0600 on Unix); agent profiles that need a directory go in the app data directory.
