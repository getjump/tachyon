# Install

tachyon comes in two parts; install either or both.

- **Engine (CLI):** `tachyon-cli` serves the model over an OpenAI- and
  Anthropic-compatible HTTP API, and `tachyon-worker` runs layers for a
  mesh. Everything else talks to it: coding agents, scripts, the desktop
  app.
- **Desktop app:** a tray app that downloads models, starts and stops the
  server with a chosen profile, and opens coding agents pointed at it. It
  carries no engine of its own: on first start it offers to download the
  engine of its own version, or uses a `tachyon-cli` it finds on `PATH`.
  It updates itself.

## Which file

| platform | engine (CLI) | desktop app |
|---|---|---|
| macOS, Apple Silicon | install script, Homebrew, `tachyon-X.Y.Z-aarch64-apple-darwin.tar.gz` | install script `--desktop`, `Tachyon-X.Y.Z-aarch64-apple-darwin.dmg` |
| macOS, Intel | install script, Homebrew, `tachyon-X.Y.Z-x86_64-apple-darwin.tar.gz` | none |
| Linux, x86_64 | install script, Homebrew, `tachyon-X.Y.Z-x86_64-unknown-linux-gnu.tar.gz` | install script `--desktop` (AppImage), `.deb`, `.rpm`, `.AppImage` |
| Linux, arm64 | install script, Homebrew, `tachyon-X.Y.Z-aarch64-unknown-linux-gnu.tar.gz` | none |
| Windows, x86_64 | `tachyon-X.Y.Z-x86_64-pc-windows-msvc.zip` | `Tachyon-X.Y.Z-x86_64-pc-windows-msvc-setup.exe` or `.msi` |

All files are on the [latest release](https://github.com/getjump/tachyon/releases/latest).
Apple Silicon builds run models on the GPU (MLX, bundled in `lib/`); the
other targets run the portable CPU backend.

## Install script (macOS, Linux)

```bash
# engine
curl -fsSL https://tachyon.getjump.me/install.sh | sh
# desktop app
curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --desktop
# both
curl -fsSL https://tachyon.getjump.me/install.sh | sh -s -- --cli --desktop
```

The script verifies every file's minisign signature against the release key
embedded in the script, so `minisign` must be installed. A mirror
(`TACHYON_DOWNLOAD_BASE`) must serve the `.sig` files beside the files. An
install swaps into place atomically: a failed unpack or move leaves the
installed version untouched.

- `--cli` (the default) unpacks the engine into
  `~/.local/share/tachyon/VERSION`, points `current` at it, links
  `tachyon-cli` and `tachyon-worker` into `~/.local/bin` and keeps the newest
  `TACHYON_KEEP_VERSIONS` versions (default 2), removing older ones.
- `--desktop` puts `Tachyon.app` into `/Applications` (`~/Applications` when
  that is not writable) on macOS. On Linux it puts the AppImage at
  `~/.local/share/tachyon/Tachyon.AppImage` and links it as
  `~/.local/bin/tachyon-desktop`; the AppImage needs FUSE 2 (`libfuse2`).

Files fetched with curl carry no quarantine flag, so macOS runs them without a
Gatekeeper prompt.

| variable | default | what |
|---|---|---|
| `TACHYON_VERSION` | latest release | version to install, e.g. `0.1.0` |
| `TACHYON_PREFIX` | `~/.local/share/tachyon` | where versions are unpacked |
| `TACHYON_BIN_DIR` | `~/.local/bin` | where the binaries are linked |
| `TACHYON_APP_DIR` | `/Applications` | where `Tachyon.app` goes on macOS |
| `TACHYON_KEEP_VERSIONS` | `2` | engine versions kept under `TACHYON_PREFIX`; older ones are removed, newest first |
| `TACHYON_DOWNLOAD_BASE` | GitHub release downloads | a mirror with `vVERSION/FILE` paths; needs `TACHYON_VERSION`, and each `FILE` must have its `FILE.sig` |

## Homebrew (engine)

```bash
brew install getjump/tap/tachyon
```

The formula installs the same engine archive. The desktop app is not in
Homebrew: a cask for an app without a notarized signature would be blocked
by Gatekeeper.

## By hand

Unpack the engine archive anywhere and run `bin/tachyon-cli serve`; keep
`bin/` and `lib/` together. The desktop bundles install the usual way for
their platform.

The macOS app and the Windows installers are not signed by a known developer
yet. A `.dmg` downloaded in a browser opens after System Settings, Privacy &
Security, Open Anyway; on Windows, SmartScreen asks for More info, Run anyway.
The install script avoids the macOS prompt.

## Checking a download

Every file has a `FILE.sig` beside it, a base64-encoded minisign signature
by the release key (`tools/release/release-key.pub`, also base64), and build
provenance from GitHub:

```bash
base64 -d tools/release/release-key.pub > release.pub
base64 -d tachyon-X.Y.Z-TARGET.tar.gz.sig > file.sig
minisign -V -p release.pub -x file.sig -m tachyon-X.Y.Z-TARGET.tar.gz
gh attestation verify tachyon-X.Y.Z-TARGET.tar.gz --repo getjump/tachyon
```

## Build from source

[Running](RUN.md) describes the build; the desktop app's build is in
`rust/tachyon-desktop/README.md`.
