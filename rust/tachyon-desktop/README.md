# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process.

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
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js` |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`dev.tachyon.desktop/config.json`, mode 0600 on Unix); agent profiles that need a directory go in the app data directory.
