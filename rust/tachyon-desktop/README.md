# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process.

## What it does

- Tray / menu-bar icon with a short menu: server status, start/stop/restart, chat, quick prompt, copy the API address, switch profile, open a coding agent, download progress, quit. A click on the icon opens the full window; closing the window keeps the app in the tray.
- Server: preflight before start (binary found, port free, checkpoint on disk, memory against the checkpoint size), live metrics from `/metrics`, logs, a test prompt. The server is stopped with SIGTERM so it can write prefix snapshots, then SIGKILL after 15 s.
- One copy of the weights: the app takes the same `/tmp/tachyon-qwen4.lock` as the on-demand launcher, refuses a busy port, and shows a server it did not start as "External".
- Chat: a plain chat tab over `/v1/chat/completions` with streaming, folded reasoning, Markdown and code copy, per-chat temperature, max tokens and reasoning effort. Sending starts the server if it is stopped. Chats stay in memory unless Keep chats is on.
- Quick prompt: a global shortcut opens a small window over any app; Enter asks, Enter again copies the answer and closes, Esc stops or closes.
- Memory guard: watches swap growth while the server runs and warns at 1 GB a minute; at 3 GB a minute, or with almost no memory left, it warns again or, if set to, stops a server the app started. Idle stop frees the model's memory after a set time without requests.
- Benchmark: one click measures prefill at about 4k and 16k tokens and decode of 256 tokens, behind a random prefix so the prefix cache cannot answer; the last 30 runs are kept. The Server page also draws memory and swap over the last hour.
- Models: search Hugging Face for MLX repos with size, quantization and a fits-in-memory check against this computer; downloads with resume, sha256 check against the LFS id, a free-space check and safe delete. Supported checkpoints and DFlash drafts are built in; any other repo can be added and is probed for its architecture. Storage shows the models, the prefix snapshots (cleared only while the server is stopped) and the app data.
- Settings: every `tachyon-cli serve` flag and `TACHYON_*` variable in profiles (Default, Coding agents, Low memory, Mock). A test checks that each key is still read by the engine sources.
- Agents: opens Claude Code, Codex, OpenCode, omp or Aider in a terminal with environment variables pointed at the local server, without changing their configs. Make default writes the server into the agent's own config (`~/.claude/settings.json`, `$CODEX_HOME/config.toml`, `opencode.json`) after a confirmation, keeps a `.before-tachyon` copy and records the values it replaced; Disconnect puts them back. Add to Tern registers omp and Claude Code as ACP agents in Tern. Snippets for editors and MCP clients.
- Share on the network: an optional proxy on all interfaces (default port 9001) that accepts requests with the share token as `Authorization: Bearer` or `x-api-key` and passes them to the server, which stays on loopback. It announces itself over mDNS as `_tachyon._tcp` under its own host name (`tachyon-<host>.local`), so it never claims the computer's name. Preferences shows the URL, the token and a QR code; Find lists other shared servers for the Remote server setting.
- Updates: with a release channel built in, a daily check of the latest GitHub release and a notice when it is newer.

The engine runs on Apple Silicon Macs only. On other systems the app downloads models, runs the Mock profile, or connects to a server on a Mac (Preferences, Remote server).

## Build and run

```sh
cd rust
cargo build --release -p tachyon-cli
cd tachyon-desktop
cargo run
```

`cargo run -- --hidden` starts in the tray without opening the window; Open at login registers the app with that flag. The app finds `tachyon-cli` next to its own executable, in `../target/release`, on `PATH`, or at the path set in Preferences.

Bundles (`.app`/`.dmg`, `.msi`, `.deb`/`.AppImage`) need the Tauri CLI:

```sh
cargo install tauri-cli --version "^2"
cargo tauri build
```

Linux needs `webkit2gtk-4.1` and `libayatana-appindicator3` (Debian/Ubuntu: `libwebkit2gtk-4.1-dev libayatana-appindicator3-dev`).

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
| `remote_token` | empty | API key for a remote server shared from another Tachyon app |
| `update_check` | `true` | daily release check, when the build has a release channel |

Open at login is kept by the OS (a LaunchAgent on macOS), not in the config.

`TACHYON_RELEASES_REPO=owner/name`, set at build time or at run time, names the GitHub repository the update check reads; without it the build has no release channel and makes no update requests.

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
| `src/connect.rs` | Make default: agent config edits with backup and undo |
| `src/tern.rs` | Tern ACP agent entries |
| `src/chat.rs` | chat streaming, chat storage |
| `src/quick.rs` | quick prompt window and global shortcut |
| `src/watch.rs` | memory guard, idle detection, memory history |
| `src/bench.rs` | benchmark and its history |
| `src/share.rs` | sharing proxy, mDNS announce and discovery, QR code |
| `src/storage.rs` | disk use of models and prefix snapshots |
| `src/update.rs` | release check |
| `src/tray.rs` | tray icon and menu |
| `src/app.rs` | commands for the UI, start preflight, poll loop |
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js`; `chat-core.js` (streaming, Markdown) shared with the quick prompt (`quick.html`, `quick.js`, `quick.css`) |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`dev.tachyon.desktop/config.json`, mode 0600 on Unix); agent profiles that need a directory go in the app data directory.
