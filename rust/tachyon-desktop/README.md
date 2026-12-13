# tachyon desktop

A small tray app for macOS, Windows and Linux that downloads models, configures and runs `tachyon-cli serve`, and connects coding agents to it. Tauri 2 shell, plain HTML/CSS/JS UI, no bundler. The app never links MLX: it runs the server as a child process. The same crate builds an Android app, a client for a server another computer shares that can also run a small model on the phone itself (see [Phones](#phones)).

## What it does

- Tray / menu-bar icon with a short menu: server status, start/stop/restart, chat, quick prompt, copy the API address, switch profile, open a coding agent, download progress, quit. A click on the icon opens the full window; closing the window keeps the app running, in the tray and, on macOS, in the Dock and the app switcher (a start at login has neither until the window is first shown). The icon turns to a warning triangle while the memory guard sees swap growing, and back once it stops.
- Server: preflight before start (binary found, port free, checkpoint on disk, memory against the checkpoint size), live metrics from `/metrics`, logs, a test prompt. The server is stopped with SIGTERM so it can write prefix snapshots, then SIGKILL after 15 s.
- One copy of the weights: the app takes the same `/tmp/tachyon-qwen4.lock` as the on-demand launcher, refuses a busy port, and shows a server it did not start as "External".
- Chat: a chat page over `/v1/chat/completions` with streaming, folded reasoning (open while the model thinks, closed once the answer starts), Markdown and code copy, and a history of chats beside it. The message box is one card: the text, a button with the model and its thinking level (it opens the model list, with a link to add cloud models, and the levels), a microphone for dictation, the talk button when OpenAI voice is set up, and Send, which becomes Stop while the answer runs. The chat's menu (**...** in its header) holds temperature, max tokens, Search and Delete. Sending starts the server if it is stopped. Chats stay in memory unless Keep chats is on.
- Notifications: the app tells you, in the window and, while the window is not in front, as a system notification, when the server is ready after a start you asked for (Start or Restart in the window, the tray or `tachyon-desktop` control; not the start on launch, a client's request that wakes an idle server, a chat or an agent launch, which show their own progress), when it stops unexpectedly, and once when a model download finishes or fails.
- Logs: the Logs page shows the server's output. Copy diagnostics puts a text for a bug report on the clipboard: the app and engine versions, the OS, chip and memory, the backend and the active profile's settings with secrets (the MCP and mesh tokens) masked, the launch command, the engine's `probe` line and the last 200 log lines. The home folder is written as `~`; other paths and the log lines can still name folders and models, so read it before you paste it. Hugging Face, remote and client tokens and the pins are not in it.
- Quick prompt: a global shortcut opens a small window over any app; Enter asks, Enter again copies the answer and closes, Esc stops or closes.
- Memory guard: watches swap growth while the server runs and warns at 1 GB a minute; at 3 GB a minute, or with almost no memory left, it warns again or, if set to, stops a server the app started. Idle stop frees the model's memory after a set time without requests (a request in the queue, a generation that finished since the last look, new latency figures or CPU use of the server all count as activity). With nice mode on (Settings, Nice mode) the server backs off by itself, the guard only warns, and a server that gave its memory back under pressure (exit code 75) shows as stopped with a notice; the Server page shows the nice level and its reasons.
- Start on the first request: the app listens at the profile's address and runs the server on a loopback port of its own. A request that needs the model starts it and waits for it; health checks and model lists get an answer from the app while it is stopped, so polling clients do not load it. Idle stop unloads it again (turning this on sets 15 min when idle stop was off).
- Clients: every request through the app's proxies carries `x-tachyon-client`: the name of the client token it brought, else its `x-tachyon-client` or the product in its `User-Agent`. The Server page lists the clients with requests, prompt, cached and output tokens and time to first token from the server's per-client metrics. Each named client has its own token for the network share. Pin keeps a client's last generation request and sends it again with one output token after every start, so the prefix cache already holds its system prompt (see [Pinned prompts](#pinned-prompts)).
- Benchmark: one click measures prefill at about 4k and 16k tokens and decode of 256 tokens, behind a random prefix so the prefix cache cannot answer, then an agent trace: a 6k-token coding-agent prompt (rules, tool definitions, code) over three turns of one conversation, with the first token of the cold first turn against the warm later ones and the share of the prompt the cache served. The last 30 runs are kept and charted per profile (prefill 4k and 16k, decode, cold first token; a run without a value leaves a gap, a lone sample is a dot). The Server page also draws memory and swap over the last hour.
- Best open models: a table of open-weight models joined from public benchmark data (OpenRouter's catalog with Artificial Analysis indices, Epoch AI's benchmark hub, LMArena), grouped into coding, agentic, reasoning and chat. The Runs here column says what tachyon does with each model on this computer, and Runs on this computer (on by default, with "N of M run here") keeps the rows that run; hover a badge for the numbers behind it. A row with a Hugging Face repo is looked up (one call to the Hugging Face API, through the endpoint mirror and token of Settings) for its architecture and parameter count; the size line under a model's name comes from that, and from the name only when there is no repo. A row that no source gave a repo (the Epoch and LMArena entries) gets one by a search on Hugging Face by name, accepted only when the repo has the model's name under the model's own organization: a copy under another user, a quantization or a fine-tune does not count, and the tooltip says the repo was found by name. The board keeps what an earlier build learned for a week, so a rebuild asks Hugging Face only about what is new or failed (without a token Hugging Face allows 500 calls in 5 minutes; a board built while some calls were refused is rebuilt after 15 minutes). The states: Runs here (every weight in memory); Experts from SSD (a Qwen4 model whose routed experts do not all fit, with the share kept in memory at a memory budget of three quarters of RAM); With mesh and Mesh possible (the profile's mesh workers hold the rest, or have not said how much memory they offer); cpu backend and cpu, from disk (a Qwen3.5 model, which the plain-Rust engine serves, with its checkpoint in memory or mostly read from disk); Too big; Not supported (an architecture tachyon does not serve, named in the tooltip); No MLX weights (served, but no 4-bit MLX repo exists to load); Size unknown (no repo, or the repo is private or gated, or Hugging Face did not answer). Qwen4 goes through the engine's own memory planner (`TACHYON_MEM_BUDGET`) with the numbers from the repo's `config.json`, so the board and the server agree. A speed shows only for a checkpoint of the size the settings page's measurements cover. For a model of an architecture tachyon serves, the page looks its quantized builds up when the row is first shown (one request lists the repo's quantizations, then the files of the chosen repos give the sizes; kept in memory for an hour): the 4-bit MLX conversion, `mlx-community`'s plain conversion first, then LM Studio's and then others, only a repo named after the model with nothing but conversion words added and 4 bits in its config, and a single-file 4-bit GGUF for the phone. Until then the size is an estimate (marked `~`); after it the verdict counts the real size, and the row offers Download with the repo and its size. Download adds the repo to My models and starts the download, the two steps of Find a model on Hugging Face, and the row then shows the progress with Cancel, and On disk with a button to My models; a row whose download would not fit the free disk keeps the button off. The GGUF is a chip that opens its repo; the phone downloads it from its own Models page. Rows without a Download keep an MLX button that searches Hugging Face. Separate chips say when the download does not fit the free disk of the models folder and, for a model small enough for one, how much RAM a phone needs for a 4-bit GGUF (of the file that was found, else of the estimate). Under the table, Not supported yet (collapsed) groups the rows of unsupported architectures by the architecture their repos name, the one with most models first, then by its best-ranked model, as a roadmap of what supporting an architecture would unlock. The data is cached for a day in `board.json`; each source is shown with its license.
- Models: search Hugging Face for MLX repos with size, quantization and a fits-in-memory check against this computer; downloads with resume, sha256 check against the LFS id, a free-space check and safe delete. Supported checkpoints and DFlash drafts are built in; any other repo can be added and is probed for its architecture. Storage shows the models, the prefix snapshots (cleared only while the server is stopped) and the app data. Copies other apps downloaded are used where they are, never copied: a model missing at its own path shows a copy in the Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else `~/.cache/huggingface/hub`) or LM Studio's models folder, and Found on this computer lists there every Qwen4 MoE checkpoint in MLX 4-bit and, on a single-machine MLX profile, every bf16 ZAYA checkpoint. Ollama's GGUF files are not readable by the MLX engine and are not searched.
- Server settings: every `tachyon-cli serve` flag and `TACHYON_*` variable in profiles (Default, Coding agents, Low memory on Apple Silicon, Mock; elsewhere Coding agents sets only the sampling defaults, the one knob of it the cpu backend reads). A test checks that each key is still read by the engine sources. The page lists the settings the profile's backend reads (on mock, only the server and MCP ones); a value set for another backend stays listed with a warning and is left out of the command. The mesh worker's settings (its address, memory and disk, and the mesh token) are listed on every backend, since the worker the Server page starts runs on any of them; of these the server's command gets only the token, and only when it runs a mesh. A second test checks the cpu rows against the sources of a build with only the `portable` feature: a key listed for cpu must be read there, and a hidden one must not be, apart from a few keys read there without effect, each named with its reason; a third checks the backends of each `TACHYON_*` key against the engine's knob registry (`rust/tachyon-core/src/knobs.json`). On the mlx backend the memory budget shows the decode speed to expect on this computer, interpolated from decode measured with budgets of 3, 8 and 16 GB (about 5, 9-14 and 14-17 tok/s, cold) and fully resident (about 90 tok/s). On the cpu backend the backend row says whether the checkpoint fits in memory or is partly read from disk on every token; a memory budget does not apply to it.
- Mesh: Server settings, Mesh splits the model across this computer and others running `tachyon-cli worker` or `tachyon-worker`. List the workers, generate a token and copy it to them, and move one slider from speed (keep every layer that fits here; the workers stay idle while the model fits) to save memory (keep as few layers here as the workers can take). The app passes `--mesh`, `--mesh-balance` and `TACHYON_MESH_TOKEN` (in the environment, masked in the preview) and skips its memory check, since the head plans to its own budget; the plan shows in the server log. Find next to Workers lists the workers announced on the network, this computer's own left out, and adds the ticked ones in the order they are ticked, which is the pipeline order.
- Mesh worker: the Server page shares this computer as a worker for a head elsewhere. The app runs `tachyon-cli worker --listen <Address as a worker> [--model <checkpoint>] --cache <app data>/mesh-cache [--cache-gb N] [--mem-gb N]` (on a computer without MLX, `tachyon-worker` found next to `tachyon-cli` or on `PATH`) with `TACHYON_MESH_TOKEN` in the environment only. `--model` is passed when the profile's checkpoint is on this computer; without it, or for a head with another checkpoint, the head sends the layers it assigns and the worker keeps them in the cache for the next time. The card shows from the worker's output whether it listens, which head it serves, the layers it holds or is receiving (with the share received), the space received layers take and the last connection it turned away, with the last lines of its log. Forget, while the worker is stopped, deletes the received layers. The worker is a second process beside the server, not a mode of it: it answers no HTTP, so none of the server's readiness, metrics, idle stop or proxies apply. It takes the same model lock, so a computer serves the model or holds layers for another, not both. While it listens beyond loopback it is announced over mDNS as `_tachyon-mesh._tcp` under `tachyon-worker-<host>.local`, with `v`, `model` (the checkpoint folder name) and `backend` in TXT and no secret. Quitting the app stops it.
- Integrations: opens Claude Code, Codex, OpenCode, [omp](https://omp.sh) (a terminal coding agent from Stencil Labs) or Aider in a terminal with environment variables pointed at the local server, without changing their configs. The terminal is a Settings choice (`terminal`): automatic, one of the terminals found on this computer, or a command of your own. Make default writes the server into the agent's own config (`~/.claude/settings.json`, `$CODEX_HOME/config.toml`, `opencode.json`, omp's `models.yml` and `config.yml` in `$PI_CODING_AGENT_DIR`, else `~/.omp/agent`) after a confirmation, keeps a `.before-tachyon` copy, leaves the file readable only by its owner (it can hold an API key) and records the values it replaced; Disconnect puts them back. For omp it adds a `tachyon` provider between marker comments, comments out a `tachyon` provider of the user's own until Disconnect, and sets the `default` role; Disconnect restores that role only while it still names tachyon. Until then the omp entry runs with a separate profile in the app data (`agents/omp`); afterwards it runs with the user's own. An agent that already uses tachyon shows a dimmed Active button, as does the model the active profile serves on the Models page. Add to Tern registers omp and Claude Code as ACP agents in [Tern](https://stencil.so/tern) (Stencil's native terminal with agent chats over ACP, in closed beta); `tachyon-desktop agents --json` prints the same agents for any other ACP host (see `docs/API.md`, "Desktop app"). Snippets for editors and MCP clients.
- Agent: a page that runs an ACP coding agent in the window instead of a terminal: omp (`omp --mode acp` with the app's omp profile) or Claude Code through its ACP adapter, whichever `tachyon-desktop agents --json` would list, or the Tachyon agent (see below). Pick the agent and a folder, then type: the first message starts the agent there (and the server, if it is stopped). The transcript shows the answer, folded reasoning, each tool call as a card with its output, edits as line diffs, the agent's plan and how full its context is; a shell command waits for Allow once, Always allow or Reject. The agent's own options (mode, model, thinking level) are selects above the transcript, and Send turns into Stop while it works. The agent gets no access through the app: it reads, writes and runs commands in the folder with its own tools, and omp edits files there without asking. When the server runs with `--mcp` or `--mcp-control`, the session also gets the server's own MCP tools (its `/mcp`, passed in ACP's `session/new` to an agent that takes HTTP MCP servers). Sessions live in the app until it quits; End stops the agent and the tools it started. With Coding agents on under Share on the network, the phone app and the phone page get an Agent tab that opens, follows and answers the same sessions over the share token (`/agent/...`, see `docs/API.md`, "Desktop app"); other client tokens cannot. The **Tachyon agent** is the phone's own agent running in the app (`src/builtin_agent.rs`), so it needs nothing installed: it answers with the server's model or a cloud model picked under Cloud models (its Model choice, with the Thinking levels the model takes; both show on the start card before the first message, every session of it shares the model, and a new one starts at the level picked last, both kept in `agent-model.json` in the config folder), lists, reads and edits files in the folder, fetches pages, runs JavaScript in a sandbox (`run_js`) and asks before it writes, edits or deletes a file; it runs no commands. With an OpenAI key the wave button by the box talks to it by voice, as on the phone (see Cloud models).
- Tachy: the phone's creature on the computer too, a small window over every app with a panel that talks to omp, Claude Code or the Tachyon agent, by voice or by typing, and can use the Mac's screen (see [Tachy on the computer](#tachy-on-the-computer)).
- Share on the network: an optional proxy on all interfaces (default port 9001) that accepts requests with the share token or a client token as `Authorization: Bearer` or `x-api-key` and passes them to the server, which stays on loopback. Each request gets a connection of its own, so each one is checked. It announces itself over mDNS as `_tachyon._tcp` under its own host name (`tachyon-<host>.local`), so it never claims the computer's name. Settings shows the URL, the token and a QR code; Find lists other shared servers for the Remote server setting.
- Engine: the app does not carry the engine. It runs the `tachyon-cli` it finds (see Build and run); when there is none, Settings, Engine downloads the engine archive of the app's own version from the release, checks its signature against the release key built into the app and keeps it in the app data folder (`engine/VERSION`). After an app update the same button brings the engine to the new version.
- Updates: with a release channel built in, a daily check of the latest GitHub release and a notice when it is newer. A build that also carries the release key installs the update in place (Tauri updater: it stops a server the app started, installs and restarts); other builds link to the release page.

The MLX engine runs on Apple Silicon Macs. On other systems the profiles use the `cpu` backend, the plain-Rust engine of a `tachyon-cli` built with `--features portable`; the app checks with `tachyon-cli probe` that the build has the chosen backend before it starts it. The cpu backend maps the checkpoint instead of loading it, so a checkpoint larger than memory starts without a memory check and reads the part that does not fit from disk on every token; the Models page marks such models "Reads from disk". The Mock profile and a server on another computer (Settings, Remote server) work everywhere.

## Build and run

```sh
cd rust
cargo build --release -p tachyon-cli
cd tachyon-desktop
cargo run
```

`cargo run -- --hidden` starts in the tray without opening the window; Open at login registers the app with that flag. The app finds `tachyon-cli` at the path set in Settings, in `$TACHYON_CLI`, next to its own executable, in `../target/release`, in the engine it installed, or on `PATH` (the login shell's, plus `~/.local/bin` and, on macOS, Homebrew's folders). A path set in Settings is the one used, and the app refuses to start a `tachyon-cli` older than itself: its `probe` line carries an integer `api` and the `build` it came from (`docs/RUN.md`), and an older build names itself in Settings, Engine, with the way out (rebuild it, install the engine, or pick another path). While the login shell is still being asked for its `PATH` at start, the lookup already includes `~/.local/bin` and, on macOS, Homebrew's folders.

On a Mac, a plain `cargo run` is not the app: it runs as a child of the terminal, so macOS gives it the terminal's microphone and Accessibility grants, and the microphone can read silence when the terminal has none. Test Tachy's voice and the screen tools from a bundle with a stable signature (below), for example `cargo tauri build --debug --bundles app`.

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
tachyon-desktop mac-mcp           # the Mac's screen as an MCP server on stdio (see Tachy on the computer)
```

`--json` prints the answer as JSON. On macOS the binary is `Tachyon.app/Contents/MacOS/tachyon-desktop`; start the app without a window with `open -a Tachyon --args --hidden`. The app listens for these commands on a loopback port and writes the port and a random token to `control.json` in its data folder, readable only by its owner; the file goes away when the app quits. Exit codes: 0 done, 1 the app refused or failed, 2 the app is not running.

Bundles (`.app`/`.dmg`, `.msi`, `.deb`/`.AppImage`) need the Tauri CLI:

```sh
cargo install tauri-cli --version "=2.13.0" --locked
cargo tauri build
```

The tauri-cli version is the one `.github/workflows/release.yml` builds releases with.

The macOS bundle is signed with the hardened runtime and `Tachyon.entitlements`, whose `com.apple.security.device.audio-input` lets it use the microphone (with `NSMicrophoneUsageDescription` from `Info.plist`): without it macOS refuses Tachy's ears and voice conversations without asking. macOS asks once, the first time the app opens the microphone; a refusal is changed under System Settings, Privacy & Security, Microphone. `Info.plist` also has `NSLocalNetworkUsageDescription` and `NSBonjourServices` (`_tachyon._tcp`, `_tachyon-mesh._tcp`), which macOS needs to let the app find and serve other computers on the local network.

**Sign local builds with a stable identity.** `tauri.conf.json` signs with `-`, an ad-hoc signature. macOS ties the Microphone, Accessibility and Screen Recording grants (and the Keychain access of the saved API keys) to the app's code identity, and the identity of an ad-hoc signature is the hash of that very build: after a rebuild macOS no longer matches the grant it holds, shows the old switch as on, and hands the app silence from the microphone without asking again. A certificate gives the app an identity that survives rebuilds. Any code-signing certificate does, including a free Apple Development one (Xcode, Settings, Accounts, Manage Certificates) or a self-signed one made in Keychain Access (Certificate Assistant, Create a Certificate, type Code Signing). List what is usable and pass its name:

```sh
security find-identity -v -p codesigning
APPLE_SIGNING_IDENTITY="Apple Development: Your Name (TEAMID)" cargo tauri build
```

`APPLE_SIGNING_IDENTITY` overrides the config's `-`, so no certificate name belongs in the repository; for a local default put `{"bundle": {"macOS": {"signingIdentity": "..."}}}` in a file git ignores and pass it with `cargo tauri build --config FILE`. Sign every build you test with the same identity. Once, after changing from ad-hoc to a certificate or when the microphone reads silence although Tachyon is switched on, drop the stale grant and allow it again at the next prompt:

```sh
tccutil reset Microphone me.getjump.tachyon
```

The certificate the released app is signed with is in this Mac's Keychain:
`tools/dev/build-macos-app.sh` imports it into a keychain of its own, checks
its fingerprint against `tools/release/macos-cert.sha256`, builds with it and
prints its designated requirement next to the released app's (`docs/RUN.md`,
"The desktop app's signature"); `--adhoc` builds the old way.

`tccutil reset Accessibility me.getjump.tachyon` and `tccutil reset ScreenCapture me.getjump.tachyon` do the same for the screen tools; Settings, Screen control shows both grants and asks for them.

The speech engine (sherpa-onnx) downloads its static library, about 21 MB, from GitHub at the first build. To build offline, point `SHERPA_ONNX_ARCHIVE_DIR` at a folder that holds the archive the build asks for (`sherpa-onnx-vX.Y.Z-osx-arm64-static-lib.tar.bz2` on an Apple Silicon Mac, with the version of `sherpa-onnx-sys` in `Cargo.lock`; the error names it on other targets), or `SHERPA_ONNX_LIB_DIR` at the `lib` folder of an unpacked one.

Linux needs `webkit2gtk-4.1`, `libayatana-appindicator3` and ALSA (Debian/Ubuntu: `libwebkit2gtk-4.1-dev libayatana-appindicator3-dev libasound2-dev`).

On Linux the window's app id (Wayland) and `WM_CLASS` class (X11) are `Tachyon`, the name of the `Tachyon.desktop` entry the `.deb`, `.rpm` and AppImage install, so the desktop shows the app's icon and name. A copy run without a package, such as a downloaded binary or `cargo run`, writes that entry and its icons into `~/.local/share` (`$XDG_DATA_HOME`) at start and keeps its `Exec` pointing at the binary; the entry carries `X-Tachyon-Managed=true` and is removed once a package provides `Tachyon.desktop`. An entry there without that line is left alone.

## Pinned prompts

A pin keeps a client's last generation request and sends it again after every
start, so the server's prefix cache already holds that client's system prompt
and history. Pinning writes the request body whole, as the client sent it, to
`pins/<client>.json` in the app data folder (characters other than letters,
digits and `-` become `_`), readable only by its owner where the system has
file modes (mode 0600 on Unix; elsewhere it takes the folder's permissions).
The Storage panel shows the folder and the pinned clients with their sizes.
It is not encrypted: whatever text the client sent, source code and secrets
included, is on disk in plain JSON.

A pin is used only while its request body is at most 1 MiB and the file is
at most 30 days old. The app keeps only the latest request of a client for
pinning; when that request declares a body over 1 MiB it is not held, and
Pin refuses with an error that names its size instead of pinning an older
request. A pin file may be larger than 1 MiB on disk, because quotes and
newlines in the body are escaped, but never more than six times that; a pin
over either limit (an older version allowed larger bodies) or past the age
limit no longer shows as pinned and is deleted when Storage is opened and
when the server starts. Unpin, or removing the client, deletes the file at
once, and Storage's Clear deletes every pin, and the leftover of an
interrupted write, whether the server runs or not.

The app does not copy pins anywhere else: neither the server log on the Logs
page, which holds only a line saying how many pinned prefixes were warmed, nor
Copy diagnostics includes them.

## Tachy on the computer

Tachy, the phone's creature, also lives on the computer: a small transparent window over every app and every desktop, in the bottom right corner at first and outside the window lists (the Window menu, the Dock's list, Mission Control and Cmd-`), which the tray menu's **Show or hide Tachy** puts away and brings back (the choice stays). Drag it anywhere; a click opens a panel above it with the talk, a box to type in and the choices; hold it to talk. It talks to an agent the way the Agent page does, omp or Claude Code through its ACP adapter, whichever `tachyon-desktop agents --json` lists, or the Tachyon agent on the server's model or a cloud model (the **Agent** choice picks one; the Tachyon agent is last, so it is the one when no other is installed), in a folder of its own in the app data (`tachy/`). The first message opens the session and the next ones go on in it; **+** starts over. Tool calls show as cards, an agent's question for permission as Allow and Reject buttons, and its own options (mode, model, thinking) as choices; the Tachyon agent's Model and Thinking can be picked before the first message. The window button in the panel's head opens Tachyon.

Its session also gets the Mac's screen as tools: `tachyon-desktop mac-mcp --config DIR`, an MCP server on stdio passed in ACP's `session/new` (`src/mac_mcp.rs`; `DIR` is the app's config folder, where it reads which model looks at the screen). It reads the screen through macOS Accessibility, every window on it front to back (`CGWindowListCopyWindowInfo` gives the order and places), as a numbered list of their buttons, fields, links, checkboxes and text, and acts on an element by its number. Tachyon's own windows are left out, so Tachy's panel and the main window are not what it sees; what a window in front covers is not shown, and the front window gets most of the room:

| tool | what |
|---|---|
| `screen_read` | each window, front first, with its app, and the numbered elements (at most 8 windows and 300 elements, the front one up to 200; 24 KB of text) |
| `screen_click {element}` | presses the element (its Accessibility action, else a click at its middle) |
| `screen_type {element?, text, enter?}` | sets a field's text, else types it as keys; without an element, at the cursor |
| `screen_key {key}` | a key or a shortcut: `return`, `escape`, `tab`, the arrows, `f1`..`f12`, `cmd+c`, `cmd+shift+t` |
| `screen_scroll {direction, element?}` | scrolls the element, or the window, down, up, left or right |
| `open_app {name}` | opens an app by name (`open -a`) |
| `screen_look {question?, part?}` | the screen as a picture: what the model chosen under **Eyes** sees in a screenshot of the display the front window is on, or of that window alone (`part: "window"`), answering the question or describing it, with positions as percents of the picture |

`screen_look` is for what has no text for Accessibility: pictures, videos, games, drawings. It takes the screenshot with `screencapture`, makes it at most 1600 pixels on its longer side with `sips`, sends it as a JPEG to the chosen cloud model in the chat request (`image_url` with a `data:` URL) with the question, and deletes it; the agent gets the model's words, so its own model need not take pictures. Tachy's panel may show in the picture, and the model is told to leave it out. The model is chosen in Tachy's choices (**Eyes**) or in Settings, Cloud models, **Seeing the screen**, among the picked cloud models, less those the provider lists as text only (OpenRouter says, per model, from `architecture.input_modalities`) and DeepSeek's; it is kept as `screen` in `cloud.json`, and None turns the tool into a note asking for one. It needs Screen Recording for Tachyon (System Settings, Privacy and Security, Screen and System Audio Recording): the first look asks macOS to show its dialog, and until it is allowed the tool says so.

Each action answers with the screen read again after it. Keys and typing go to the app in front, so with Tachy's panel just used they first bring forward the app of the element, or the front window read last. The tools work once the app that runs them is allowed in System Settings, Privacy and Security, Accessibility; until then they say so. The agent asks before it runs them as it asks before any tool, unless its own settings allow them. The Tachyon agent has the same seven tools in the app itself (`src/mac_screen.rs`, no MCP server) with Tachy's own prompt, and asks before a click, typing or a key; it also has `calculate`, `run_js`, `fetch_url`, `list_files` and `read_file`.

**Voice.** Tachy listens and speaks with voices downloaded in Settings, **Voice**, or from its own choices (**Ears**, **Voice**); they run on the computer with [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Once a listening voice is downloaded Tachy listens all the time; the microphone button in the panel's head turns that off and on, and the choice stays (`listening_chosen` in its preferences). A speech detector (Silero) cuts what the microphone hears into phrases and the listening voice turns each into a message; while Tachy speaks it does not listen, so it does not answer itself. Saying only "stop" (or "стоп", "хватит", "отмена", "cancel") stops the answer. Held to talk, the phrase ends when the creature is let go. A microphone that fails while Tachy listens all the time (unplugged, taken by another app) is tried again after 2, 5 and 15 seconds, then every minute; Tachy says so once, and a phrase heard starts the count over. The speaker button mutes and unmutes its reading; answers are read a sentence at a time while they are written, without code, links or markup. The mouth follows the loudness of what the speakers play, so it moves only while the voice is heard. Without a speaking voice macOS's `say` reads (Milena for Cyrillic, when installed); without a listening voice Tachy cannot listen on the computer and says so. macOS asks once for the microphone (`NSMicrophoneUsageDescription` in `Info.plist`).

| voice | does | languages | size | license |
|---|---|---|---|---|
| GigaAM v4 | listens | Russian, English, with punctuation | 250 MB | MIT |
| Whisper small | listens | 99 languages | 378 MB | MIT |
| Piper Dmitri, Piper Denis | speaks | Russian | 72 MB each | MIT; dataset CC0 |
| Kokoro | speaks | English | 175 MB | Apache-2.0 |

**Listen** plays a speaking voice before you choose it: the Piper voices' own recordings (70 KB, from `rhasspy/piper-voices`, pinned and checked like the voices) before they are downloaded, and on the computer a phrase read by any downloaded speaking voice (`voice_sample`; the page plays it as a `blob:` URL, which the CSP's `media-src` allows).

**Dictation.** The microphone button beside Send on the Chat and Agent pages types what you say into the message box where the cursor is, phrase by phrase, with the listening voice (`voice_dictate`, `voice_dictate_stop`); tap it to start and tap again to stop, or hold it and let go to stop. Nothing is sent until you send it. The button shows the same states everywhere (listening, hearing you, stopping) and an error, such as a silent microphone, appears as a message and on the button. While dictating, what the microphone hears goes to the box, not to Tachy.

Every file is pinned to a Hugging Face revision and its SHA-256 (`src/voice.rs`); a listening voice also downloads the Silero speech detector (2 MB). The voices are kept in the app data's `voice/` folder and the choice in `voice.json` in the config folder. The phone app has the same voices (see [Tachy](#tachy)). sherpa-onnx stays at 1.13: version 2.0 dropped espeak-ng, which the Piper and Kokoro voices read with. The desktop build gets its static library through the `sherpa-onnx` crate, which downloads the release's archive (21 MB for macOS on Apple Silicon) once.

## Settings

Settings are in `config.json` (see below); a key that is missing takes its default.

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

### Search for the next reply

In Desktop Chat, **Search** (in the chat's **...** menu) applies to the next Send or Regenerate only.
It resets to Off after sending, changing chats or switching models. It
does not run on agent actions, voice sessions or the quick prompt.

- **Tokens x2, x4, x8**: one streaming request to a Tachyon MLX server
  with [token trajectory search](../../docs/API.md#requests). Requires a
  server build that acknowledges `trajectory_width`; Chat rejects unconfirmed replies.
  This overrides Temp and can change the greedy answer.
- **Answers x2, x4, x8**: local, remote or cloud. The same model tries
  different approaches to the question. Two answers first; if they disagree,
  the pool doubles until a strict majority agrees (matching text after
  trimming) or the chosen limit is reached. With no majority the same model
  gets the distinct answers and picks a number. If a branch fails, further
  expansion stops. If selection fails, the most frequent complete answer
  wins, earliest first on ties. No valid answer is an error. Only the winner
  enters the chat, after selection, not a stream of intermediate drafts.

Answers uses up to **3, 5 or 9 separately billable requests** including
selection. Max applies to each request. Stop drops the in-flight requests;
the provider may still charge for work it has started. The report shows
valid candidates, selection method, request count, and reported input,
output and cached tokens across all calls including selection. The normal
token count below it is for the winner. Missing usage is not a cache miss.

On cloud targets the first answer warms the shared prefix before the
other calls. History and question stay first; only the suffix varies.
OpenAI gets a stable `prompt_cache_key` for the model and first message.
Claude gets an ephemeral cache breakpoint on the question before the suffix,
through OpenRouter or, for Anthropic directly, the native Messages API.
Other compatible targets get plain Chat Completions and can reuse the
prefix automatically. Cache eligibility, retention, pricing and hits depend
on the provider. This caches prompt computation, not answers.

### Cloud models

Settings, Cloud models (on the phone: the Models tab) adds models of a cloud provider with the user's own API key: OpenRouter, OpenAI, Anthropic (its OpenAI-compatible endpoint), Groq, DeepSeek, or any server with OpenAI's chat API given by its address (LM Studio, a llama.cpp server; a key is optional there). Models lists what the provider offers (`GET /models`; OpenRouter's key is checked at `/key`), and it opens by itself once a key is saved; the picked ones appear as `cloud:<provider>/<model>` in the Chat page's Model list on the computer, in the Tachyon agent's Model choice on the Agent page and in Tachy, and on the phone beside its own models, for chats, the agent and Tachy. On the computer each of those Model lists ends with **Cloud models...**, which opens Settings there, and the Chat page shows its list before the first chat too, for the next one. A chat on a cloud model sends its messages to that provider; nothing goes there before a cloud model is chosen.

Keys are kept in the macOS Keychain (item "Tachyon cloud key", one per provider), in the Android Keystore (encrypted by `Secrets.kt` with a key that stays in the Keystore; the page itself cannot call the plugin), elsewhere in `cloud-keys.json` (mode 0600). `cloud.json` holds the providers and picked models (with whether each takes pictures, where the provider says), the voice conversation's model and voice, and on a Mac or a phone the model that looks at the screen (`screen`), never a key, and no key goes to a phone through the share token.

The thinking level maps to each API: `reasoning.effort` on OpenRouter (Off is `reasoning.enabled: false`), `reasoning_effort` on OpenAI and Groq (Off sends nothing, since some models refuse `none`), `thinking.type` plus `reasoning_effort` on DeepSeek; Anthropic's compatible endpoint ignores it. Each model offers only the levels it takes: OpenRouter's list says per model (`reasoning.supported_efforts`, and `mandatory` for a model that cannot stop thinking, which then has no Off), so DeepSeek V4.1 Flash there offers Off, Low, High and Max; a model with no choice shows none. The picks saved before the app read these get them the next time the provider's list is read (on the phone, once at start). OpenAI's and Groq's models offer the usual four, DeepSeek's own API Off, Low and High, and an Anthropic key none. A level a model does not take becomes the nearest it does, in every chat and session. OpenAI gets `max_completion_tokens`; OpenAI and Anthropic get no temperature, which their newer models refuse.

On a cloud model the agent leaves the answer's length to the provider (Anthropic, which needs one, gets 8192 tokens): the phone's own limits are for its own model, and a cloud model that thinks anyway would spend them on thinking. Its context meter shows the window the provider listed when the model was picked, or nothing for a model picked before that; an answer that comes back empty says so in the session, and why when the provider said (its length limit, or a filter). A model that writes its tool call while still thinking and stops there has the call made as if it had answered with it.

With an OpenAI key the chat also has Talk: a voice conversation with OpenAI's realtime model (`gpt-realtime-2.1-mini` by default or `gpt-realtime-2.1`, voice `marin` by default; set under Cloud models, OpenAI). The app makes a key for one session with the user's key (`POST /v1/realtime/client_secrets`, good for 60 seconds) and gives the page only that; the page connects over WebRTC (`ui/realtime.js`), so the web engine records, plays and cancels the echo, and the model stops when spoken over. The chat so far goes along as the session's instructions. The wave button by the box starts it, in the chat or on the Agent page on the computer, in the chat or the agent on the phone: while it runs the button lights up, its bars move with the voices, the box says what it does (Listening, Thinking...), and a second tap ends it; in the chat the words land as messages too. In the agent the voice speaks for the agent: its function `ask_agent` hands anything beyond conversation to the session on screen as if typed there; the agent's model and tools do it, its cards and permission questions show in the log as usual, and the voice says the answer. On a Mac the screen is Tachy's: in the chat and on the Agent page the voice also has `ask_tachy`, which hands anything about the screen or the other apps to Tachy's agent (`tachy_ask`, below) and shows Tachy's panel for its cards and questions. The page may reach `https://api.openai.com` (the CSP's `connect-src`) for this alone.

Tachy's panel on the computer has the wave button too, in its head: the voice is Tachy's, hands requests to Tachy's agent (`tachy_ask`, which sends them as if said and answers with the agent's words once its turn ends), and Tachy's own listening and reading wait while it runs, or while the main window's voice runs (`tachy_talk`); the agent can use the screen as usual. Tachy's bubble on the phone has the same conversation behind its waveform button, shown once an OpenAI key is saved. It runs inside the app (`TachyTalk.kt`): the user's key goes from the Keystore straight to OpenAI's realtime WebSocket (OkHttp), the phone's call mode and echo canceller keep Tachy's voice out of the microphone, and speaking over Tachy stops it and cuts what it had not said from the conversation. Tachy's own listening and voice wait while the conversation runs; holding Tachy stops it speaking. The voice hands requests to Tachy's agent the same way (`ask_agent`): the panel shows the agent at work and asks for permission as usual, and the voice says its answer. It takes the model and voice chosen in the app from `cloud.json`.

Commands: `cloud_state`, `cloud_key`, `cloud_server`, `cloud_remove`, `cloud_list`, `cloud_pick`, `cloud_talk_set`, `cloud_talk_key`; `chat_send` takes `model`.

`TACHYON_RELEASES_REPO=owner/name`, set at build time or at run time, names the GitHub repository the update check reads; without it the build has no release channel and makes no update requests. `TACHYON_UPDATE_PUBKEY`, set at build time only, is the release key (the public key of `cargo tauri signer generate`, as printed); with it the app installs updates in place and can download the engine, and both refuse anything the key did not sign. Release builds set both.

## Phones

A phone is a client of a tachyon server that runs on a Mac in the same network; an Android build with the `ondevice` feature can also run a small model on the phone (see [Model on the phone](#model-on-the-phone)). Both ways in use the same page (`ui/mobile.html`, `mobile.css`, `mobile.js`): chat with streaming and a thinking section, built from the same message and message-box components as the window's Chat (the bar at the top names the chat; a tap opens a sheet with the chats, kept on the phone when Keep chats is on, and the chat's thinking level, temperature and max tokens; the button in the message box opens the same choices; every answer has Copy and Regenerate), and a status tab with readiness, model id and the server's metrics. Connected to a Mac, an Agent tab runs a coding agent there (below); on the phone's own model it runs the phone agent (see [Phone agent](#phone-agent)) and takes the Chat tab's place: a turn without a tool call is a chat.

**On the Mac:** Settings, Share on the network. The app shows an address, the token, and a QR code that encodes `http://<mac-ip>:<port>/#token=<token>`. Anyone with the token can use the server; make a new token to cut off a phone.

**Android app.** It looks for servers announced as `_tachyon._tcp` over mDNS (the app holds a Wi-Fi multicast lock while it is open) and lists them. Pair by scanning the QR code with the app, or enter the address and paste the token; a pasted link with `#token=` fills both. The app checks the pair against the server before it keeps it. The link is stored in the app's private storage (`phone.json`, mode 0600, excluded from Android backups), and the page never sees the token: the app adds it to every request. On an emulator mDNS does not cross the virtual network; enter `10.0.2.2:<port>`, which is the host machine.

**Notification.** While an answer runs, from the Mac or from the model on the phone, the Android app shows an ongoing notification and runs as a foreground service, so the answer goes on with the app in the background. Collapsed, it shows tokens and speed; expanded, also the time to the first token and where the answer runs, and for a model on the phone the app's memory (in RAM and in swap), the phone's free memory, the app's share of the CPU and the phone's heat. **Stop** ends the answer, and so does swiping the app away from recent apps. On Android 13 and newer the app asks for the notification permission with the first answer; without it the answer still runs, with no notification in the shade.

**iPhone, or any browser.** Point the Camera at the QR code and open the link in Safari, or type `http://<mac-ip>:<port>/` and paste the token. The share listener serves the page itself, so there is nothing to install. The page reads the token from the URL fragment, which a browser does not send to any server, keeps it in `localStorage`, and removes it from the address bar. The page talks to the same origin, so there is no CORS or mixed content. Notes: the page is plain `http` on the local network; Safari may clear site storage after a week without a visit, then scan the code again; a home-screen copy may keep its storage apart from Safari's, so paste the token once there.

**Agent tab.** With Coding agents on under Share on the network on the Mac, the Agent tab opens omp or Claude Code in a folder on the Mac and shows its work as on the Mac's Agent page: the answer, tool calls with their output, edits as diffs, the plan, and Allow or Reject on a shell command. Sessions are the Mac's: the Mac's window and every phone see the same ones, and a phone that comes back reads on from where it left off. It uses the agent token, which Settings shows next to the share token and generates when Coding agents is switched on; a launch from a phone stays inside the Agents working folder and never carries trust, so the agent asks for permissions. With the switch off the tab says so. The microphone beside Send dictates one phrase into the message box at the cursor with Tachy's ears (the listening voice from the Models tab, or the phone's recognizer), stops on a pause or a second tap, and pauses Tachy's listening all the time meanwhile (`phone_dictate`, the device plugin's `dictate` and `dictateStop`). The agent works with the Mac user's rights in that folder, and the share is plain `http`: turn this on only on a network you trust, or over Tailscale.

In a phone browser over Share the microphone uses the browser's own speech recognizer (one phrase; browsers allow the microphone on https pages only, and the button says so otherwise) and is hidden when the browser has none. Talk needs the app, which makes the realtime key, so a browser has no Talk button.

**What the share listener answers without a token:** `GET` and `HEAD` of `/`, `/mobile.css`, `/mobile.js`, `/tokens.css`, `/chat.css`, `/chat-core.js`, `/agent-core.js`, `/composer.js`, `/toast.js`, `/voice.js`, `/voice.css`, `/cloud-ui.js`, `/realtime.js`, `/agent.css`, `/icon.png` and `/favicon.ico`, which are fixed files built into the app (`src/web.rs`). Every other request needs the token, and the token is checked on every request (the proxy closes the connection after one answer). `docs/API.md` has the list.

**Trust.** The token is a bearer secret and travels in plain `http` on the local network, like for any other client of the share address, so share only on a network you trust. Another device on that network can announce `_tachyon._tcp` too: pair with the QR code (it carries the address and the token together), or compare the address in the list with the one the Mac shows before you paste the token, and make a new token if a phone or a network is in doubt. Connections that have not shown a token are limited in total and per address, and are cut after 10 seconds.

### Model on the phone

Android builds with the `ondevice` feature also show a **Run on this phone** card on the connect screen. **Start** opens the chat on the phone, without a Mac and, once the model is there, without a network; the menu switches between the phone and a Mac. The runtime is `rust/tachyon-ggml` (llama.cpp) for GGUF files and, in builds with the `tachyon` feature, tachyon's own portable runtime (`rust/tachyon-portable`) for MLX checkpoints of Qwen3.5.

**Models.** The card's **Models** button, and the Models tab while the chat runs on the phone, list the models and pick the one chats run on (**Use**). Built in are Q4_0 builds of Qwen3.5 2B (the default), Qwen3.5 0.8B and 4B, Gemma 3 1B, LFM2 1.2B and Llama 3.2 3B, each pinned to a commit of its Hugging Face repo with its size and SHA-256. **Find on Hugging Face** searches public repos with GGUF files and lists a repo's files with their quantization and size; **Download** adds one to the list, pinned to the repo's current commit, with the size and SHA-256 Hugging Face gives for it. Split files and vision projectors are left out, and gated repos are refused: the phone has no Hugging Face token. Q4_0 runs fastest, since the CPU, GPU and NPU kernels below are made for it; other quantizations run, mostly on the CPU. Each model shows whether it fits the phone's memory, an estimate (the file plus 15% and 300 MB per 8192 tokens of context, against 40% of the RAM, or 60% for a tight fit). Downloads go into the app's private storage, one at a time; they pause, resume, refuse to start without the space they need and check the SHA-256 at the end. **Delete** removes a built-in model's file, **Remove** also takes an added one off the list. The page keeps the chosen model in `local.json` and the added ones in `models.json` (both in the app's config folder, mode 0600).

**tachyon's runtime.** Builds with the `tachyon` feature list two more models, Qwen3.5 0.8B and 2B as 4-bit MLX checkpoints from mlx-community, tagged *tachyon*. They run on tachyon's portable backend on the phone's CPU (int8 dot product kernels, `neon-i8`), with the same prompt format, Thinking setting, sampling (top-k 20, top-p 0.8, or 0.95 when thinking) and status as the GGUF models; the compute choice is llama.cpp's and does not apply. These repos ship the vision tower in the same file as the text weights, so the app downloads only the text part: it reads the safetensors header, writes a header of the text tensors alone, fetches their bytes with HTTP range requests (resumable from any byte) and checks the SHA-256 of the result, pinned per model (424 MB for 0.8B, 1.06 GB for 2B, plus `config.json` and `tokenizer.json`, each checked too). A model stays in memory between chats; switching to a GGUF model or another checkpoint unloads it. The runtime's threads run on the phone's fastest cores (those with the highest maximum frequency) and stay there: each of the ~170 matrix products of a step waits for its slowest thread, so the slower cores cost more than they add. On the test phone (Snapdragon, 2 cores at 4.6 GHz and 6 at 3.6) that took Qwen3.5 0.8B from 4 tokens/s on all eight cores to 19-30 on the two fast ones; its answers matched mlx_lm's token for token. On a computer, `TACHYON_CHECKPOINT=<folder> cargo test --lib --features tachyon a_chat_on_a_local_checkpoint -- --ignored --nocapture` runs the same chat path on a downloaded checkpoint.

**Qwen4 35B-A3B.** The same builds list Qwen4 35B-A3B, mlx-community's 4-bit MLX checkpoint: 32 GB in seven shards, with the shard index, `config.json` and `tokenizer.json`, each file pinned by SHA-256. It is larger than a phone's memory, so the Models tab marks it *Larger than memory: runs slowly from storage*: tachyon maps the checkpoint and each token reads the experts it routes to from storage (about 3 of its 35 billion parameters work per token). The shards are kept whole, the vision tower (0.9 GB) included, since cutting it out would rewrite every shard. It downloads like the others; to skip 32 GB over the phone's network, copy the repo's files into a folder named after it in the app's external folder:

```sh
adb shell mkdir -p /sdcard/Android/data/me.getjump.tachyon/files/Download/Qwen4-35B-A3B-4bit
adb push model.safetensors.index.json config.json tokenizer.json model-0000?-of-00007.safetensors /sdcard/Android/data/me.getjump.tachyon/files/Download/Qwen4-35B-A3B-4bit/
adb shell chmod -R a+rX /sdcard/Android/data/me.getjump.tachyon/files/Download/Qwen4-35B-A3B-4bit
```

Before the first answer the app checks each file's SHA-256 while it moves it into private storage, one file at a time, and drops a file that does not match; for 32 GB that takes minutes and needs room for one more shard (5.4 GB) meanwhile. Deleting the model also deletes that folder.

**Prompt format.** Models whose chat template is Qwen-style ChatML with `<think>` blocks get the app's own rendering of it, so each turn of a chat extends the cache of the last one and the Thinking setting sets how long it reasons; any other model gets its own template through llama.cpp, and Thinking does not apply. Qwen's models only think or don't, so a level is a budget of reasoning tokens: **Low** 512 and **Medium** 2048, after which the app closes the `<think>` block with Qwen's own words for a cut-short reasoning (they show at the end of the thinking section) and the model answers from what it has; **High** thinks until the model is done; **Off** answers at once. Closing the block costs no prompt reading: the next pass reads only those words, as the engine keeps the rest. Without a Max tokens setting an answer may take the budget plus 2048 tokens (8192 at High, 1024 with Thinking off). Temperature and Max tokens in the chat menu apply to the phone and to a Mac.

**Compute.** In builds with the `npu` feature, on a Snapdragon phone whose Hexagon NPU the build supports (Snapdragon 8 Gen 2 to 8 Elite Gen 5), *Fastest* (the default) runs everything on the NPU: on the test phone it read an 863-token prompt in 0.15 s and generated 47 tokens/s, against 1.3 s and 25 on the GPU and 4.5 s and 28 on the CPU, and loaded in under 2 s. The NPU's session opens with the first load there and stays open until the app exits. Elsewhere, or when the NPU fails to start, *Fastest* answers on the CPU and, when the phone has an OpenCL GPU (Adreno), loads a second copy on the GPU in the background that reads prompts of 96 tokens or more and hands the state back; the GPU reads prompts about four times faster, the CPU generates faster. *CPU*, *GPU* and *NPU* run everything on one of them. The first GPU load compiles kernels (about 45 s) and keeps them in the app's cache folder; later loads take seconds. Fastest holds two copies of the model: on the test phone Android counted about 2.7 GB for the app, besides the GPU's copy, and moved part of it to swap between messages, which costs the next answer a few hundred milliseconds.

**Status.** In on-device mode the status tab shows answer and prompt speed (and where the prompt was read), time to first token, how much of the prompt came from the cache, context use, and load time. Each chat turn reuses the cache of the previous one, so only the new message is read.

**Context.** The Models tab's **Context** select sets how many tokens a chat or an agent session holds: 4K, 8K (the default), 16K, 32K or 64K, kept in `local.json`. llama.cpp sets its cache aside when it loads, so a change unloads a GGUF model and the next answer loads it again; tachyon's runtime grows its cache as a chat grows and only checks the limit. A longer context costs memory (the fit estimate above counts it) and time: each token reads the whole cache. The select refuses a change while an answer runs.

**Limits.** The model needs a 64-bit ARM CPU with dot product instructions (Snapdragon 855 and newer, and alike); on others the card says so and the app stays a client. A chat longer than the context asks to start a new one. Reasoning effort sets the model's thinking budget (above).

### Phone agent

On the phone's own model the Agent tab runs an agent on the phone (`src/phone_agent.rs`): the model answers, calls tools, reads their results and goes on until it answers without a call, up to 16 model calls per message. Its tools:

- files in its own folder in the app's private storage (`workspace`): list, read (from a line on), write, edit one exact piece of text, delete;
- `fetch_url`: an `http` or `https` page or file as text (HTML without tags, scripts and styles);
- `calculate`: arithmetic, worked out exactly, so a small model does not guess sums;
- `run_js`: JavaScript in a sandbox of the session (`src/repl.rs`, QuickJS through `rquickjs`), see below;
- the phone: `phone_location` (latitude, longitude, accuracy; Android asks for the location permission the first time), `phone_status` (battery, charging, model), `speak` (text to speech);
- MCP servers listed in the sheet behind the session title, one per line: the address of a Streamable HTTP endpoint, then a bearer token if it needs one. The app lists their tools when the session starts and names them `<server>_<tool>`. It speaks both protocol eras: it asks `server/discover` (2026-07-28) and falls back to `initialize` with a session (2025-06-18). A server that cannot be reached shows as a note and is left out.

It asks before a web page, an MCP tool, the location or a deletion, with Allow, Always allow (that tool, for the rest of the session) and Deny; Stop answers an open question with no and ends the turn. The prompt is the one Qwen3.5's chat template makes for tools: the tools as JSON in the system message, calls as `<tool_call><function=...>` blocks (or the JSON form of earlier Qwen models), results as `<tool_response>` blocks in a user turn; with Thinking off each step extends the cache of the last. Sessions live until the app exits; a long one fills the context (the Models tab's setting), and the model call that does not fit ends the turn with a note.

**Long texts as variables.** A small context cannot hold a long text, so the agent works the way of recursive language models: a message or a tool result over 3000 characters reaches the model as its first 1500 characters and the name of a JavaScript variable that holds all of it, `prompt` (and `$1`) for the message, `$2`, `$3`... for results. The model looks into it with `run_js` (`$1.split("\n")`, `.match`, `.slice`) and can hand a part to `llm(text)`, which asks the same model with a fresh context and returns its answer, then combine the answers; `finish(text)` ends the turn with that text as the answer. `read_file` and `fetch_url` give up to 2 MB this way; other results are clipped to 6000 characters. The sandbox keeps its values between calls (top-level `const` and `let` act as `var`, as in a browser console, so code that failed can run again), reads and writes files only in the workspace, has no network and no phone access, and stops after 20 s of JavaScript (time in `llm()` not counted), at 64 MB of memory (which clears its values) or on Stop; a call makes at most 24 `llm()` calls. Each `llm()` call replaces the cached prompt of the conversation, so the next step reads the conversation again. A call that failed and comes again unchanged gets a note to change it.

**The tab.** A bar at the top names the session (its first message) and the agent; a tap opens a sheet with the sessions, the session's options, the MCP servers for new sessions and End; **+** starts a new session. The composer is one card: the message, a button with the model and its Thinking level, and Send, which becomes Stop while the agent works. A tap on the button opens the session's choices over the composer, one tap each: on the phone, the **Model** among the ones downloaded (the phone holds one model, so every session and the Chat tab switch to it, from their next message) and **Thinking** at the levels that model takes (Off, Low, Medium and High for the phone's own; a cloud model's own, see [Cloud models](#cloud-models); this session's, and a new session starts at the last level picked). Before the first message, when there is no session yet, the same choices set the phone's model and the level the session will start with. A computer's agent shows its own choices there (mode, model, thinking level); the agent decides what each does. Under it a bar shows how much of the context the last model call used. The transcript shows tool cards, edits as diffs and, under each answer, the time, how long it took and the tokens read and written.

To skip a download, copy the file, under its name on Hugging Face, into the app's external folder. Before the first answer the app checks its SHA-256 while it moves it into private storage, so a wrong or changed file is never loaded:

```sh
adb push Qwen3.5-2B-Q4_0.gguf /sdcard/Android/data/me.getjump.tachyon/files/Download/
adb shell chmod 644 /sdcard/Android/data/me.getjump.tachyon/files/Download/Qwen3.5-2B-Q4_0.gguf
```

The file `adb` writes belongs to the shell user, so without `chmod` the app cannot read it. Checking and moving the file takes about 12 s on a recent phone.

### Set up this phone

The app's first start, and the first start on the phone's own model, open a checklist of what the app needs on the phone; the menu opens it again (**Set up this phone**). Each item says why and has one button that goes straight to the switch:

| Item | Button |
|---|---|
| A model on this phone | the Models tab |
| Notifications (an answer running in the background) | Android's question; once refused, the app's notification settings |
| Run in the background (so the phone does not stop the app and Tachy) | Android's "ignore battery optimization?" question (`REQUEST_IGNORE_BATTERY_OPTIMIZATIONS`) |
| Tachy over other apps | Tachy's own Accessibility page (`ACCESSIBILITY_DETAILS_SETTINGS`), else the list of services; on Android 13 and newer a link to App info for restricted settings |
| Local network (Android 17 and later only) | Android's question (`ACCESS_LOCAL_NETWORK`, alias `local_network` in `DevicePlugin.kt`); once refused, App info |
| Microphone (optional; talking to Tachy) | Android's question (`RECORD_AUDIO`); once refused, App info |
| Location (optional) | Android's question; once refused, App info |

The list reads the state again whenever the app comes back to the front. The page asks the Android side through the command `phone_setup` (`state`, `ask`, `open`; `DevicePlugin.kt`).

### Tachy

Tachy is the phone agent in a bubble over the other apps: a small round creature drawn after its board in Claude Design, in the tachyon design system's colors. It breathes, blinks and looks about at rest; opens its eyes wide with rings around it while it listens; glances up with a spark circling while it thinks; squints with its tail spinning while it uses the screen; moves its mouth while it speaks; leans with a question mark when it needs an OK; hops once an answer is done; and dozes off after three minutes with nothing to do. A badge shows when it is muted.

Tap it for a panel at the top of the screen with the last message, the answer, what it does now and a box to type in; drag it to either edge. In the panel's head the **+** starts over, the box with an arrow opens Tachyon, and the arrow down closes the panel back to the bubble; above the box to type in are the model, the voice conversation, listening all the time and mute. To put Tachy away, drag it onto the cross that shows at the bottom of the screen while it moves; the Agent tab's **Show** brings it back. It can see the screen and use it, so "turn on Wi-Fi", "find the last photo in Telegram" or "what does this page say" work in any app.

To talk to it, hold the bubble and speak, and let go to send; or tap the mic in the panel, and tap it again to send (it also sends when you stop talking). The mic needs the app's microphone permission (**Set up this phone**). With a listening voice downloaded on the Models tab (**Tachy's voice**, the same voices as [on the computer](#tachy-on-the-computer)), Tachy hears on the phone without a network, and it listens all the time once that voice is there and the microphone is allowed; the microphone button above the panel's box turns that off and on, and the choice stays. Each phrase is a message, and it does not listen while it speaks. When the microphone fails (a call, another app's dictation, or Android giving an app in the background only silence), Tachy says so once and tries again after 2, 5 and 15 seconds, then every minute. A speaking voice downloaded there reads the answers instead of the phone's text-to-speech; **Listen** plays a Piper voice's own recording before it is downloaded. While Tachy speaks it holds the audio focus (transient, ducking other sound); if Android stops its voice anyway, Tachy says so and drops the rest of that answer instead of waiting on it, and its mouth moves only while the voice is heard. Without them, the phone's speech recognizer hears for it: on the phone (Android 12 and newer) when it has the language, otherwise through the phone's speech service, which may send the audio to its maker. Tachy reads its answers aloud with the phone's text-to-speech, a sentence at a time while the answer is still being written, in Russian for Cyrillic text and the phone's language otherwise, without code, links or markup; the speaker button mutes and unmutes it, and the choice stays. A new message, the mic or muting stops the reading. The chip over the text box shows the phone's model and how long it thinks, and opens the same choices as the Agent tab's composer: a model among those downloaded, switched for every session, and the thinking levels that model takes, which stay for the next sessions.

It is an accessibility service of the app (`TachyService.kt`), which one switch gives a window over every app, the text of the screen, gestures and screenshots: Settings, Accessibility, Tachy (**Set up this phone** opens Tachy's own switch). Android 13 and newer may grey the switch out for an app that was not installed from a store; then App info, the menu, **Allow restricted settings**, and the switch works.

The model reads text, so the screen reaches it as text: the open app's name, then its buttons, fields, switches, lists and texts, each with a number (`[12] Button "Send"`, `[3] Field "" (hint: Search, in focus)`, `[7] Switch "Wi-Fi" (on)`). A row of a list that has no text of its own is named after the texts in it. Up to 150 elements and about 5,500 characters; passwords read as `(password)`. Its tools, on top of `calculate`, `run_js`, `fetch_url`, the phone's location, battery and speech:

- `screen_read`: the screen as above;
- `screen_look`: the screen as a picture, for what has no text there (a map, a game, a photo): a screenshot (Android 11 and later, `takeScreenshot`, at most 1600 pixels on its longer side) goes to the cloud model chosen on the Models tab under **Seeing the screen**, as on the computer (see [Tachy on the computer](#tachy-on-the-computer)), and the agent gets its words, with places as percents of the screen;
- `screen_tap` (an element, or a place as percents of the screen from the top left, `x` and `y`; `long` presses and holds), `screen_type` (text into a field, replacing what is there or after it with `mode: add`; a field that refuses the text gets it pasted through the clipboard; `enter` presses the keyboard's action key), `screen_scroll` (up, down, left, right; a list or the biggest one), `screen_swipe` (a finger from one place to another, by percents, 300 ms or `ms`; with `hold` it presses first and drags), `screen_pinch` (two fingers in or out around a place, the middle by default), `screen_key` (back, home, recents, notifications, quick_settings, enter for the keyboard's action key, screenshot, lock), `open_app` (by its name on the home screen).

Each action answers with what it did and the screen after it, read about a second later, so a small model sees the effect without being told to look again. A tap uses the element's click action, or a gesture at its middle when it has none; Tachy's own windows let gestures through meanwhile. It asks before a tap, a swipe or typing, in the panel, with Allow, Always allow (for the rest of the session) and Deny; it never types into a password field, and the prompt tells it to ask before it sends, pays, deletes or changes a setting unless asked for exactly that. Stop in the panel ends the turn. What Tachy does goes to the phone's log without the user's words: `adb logcat -s tachyon Tachy` shows each step of the agent (the functions the model called, failures, how the turn ended) and each screen read, action and screenshot.

The panel talks to an agent session like the Agent tab does (`src/pet.rs`): the app waits for the panel's messages (`petNext` of `DevicePlugin`, answered when the user sends or after 25 s with nothing) and paints the panel from the session's events (`petShow`) and its choices (`petChoices`, asked for when the panel opens and after each change). So Tachy's session, with its tool cards, is also in the Agent tab's list, as *Tachy*. Tachy needs the app's process: after the app is swiped away from recent apps, open it once for Tachy to answer again.

### Build the Android app

Needs the Android SDK (a platform and build tools for the `compileSdk` in `gen/android/app/build.gradle.kts`), an NDK (r30 is the one the release job pins and the one tried; r27 or newer is expected to work), JDK 17 or newer (the release job uses 21), the Rust targets and the Tauri CLI at the version `gen/android` was made with. The ggml build (`--features ondevice`) also needs `cmake`, `git` and `curl` (`../tachyon-ggml/fetch.sh`), and `--features npu` needs Docker (`hexagon.sh`).

```sh
rustup target add aarch64-linux-android armv7-linux-androideabi i686-linux-android x86_64-linux-android
cargo install tauri-cli --version "=2.13.0" --locked
export ANDROID_HOME=/path/to/android-sdk
export NDK_HOME=$ANDROID_HOME/ndk/<version>   # or wherever the NDK is, e.g. a package manager's `android-ndk`
export JAVA_HOME=/path/to/jdk
export PATH=$HOME/.cargo/bin:$PATH
```

`rustup` must provide `cargo` and `rustc` (a distribution `rustc` has no Android standard library): with a `cargo` from Homebrew or another package manager on the `PATH`, `~/.cargo/bin` has to come first, as in the last line above, and the toolchain rustup uses has to have the Android targets (`rustup target list --installed`). Then, in this folder:

```sh
cargo tauri android build --debug --apk --target aarch64
adb install -r gen/android/app/build/outputs/apk/universal/debug/app-universal-debug.apk
```

For the model on the phone, fetch llama.cpp once and add the feature (64-bit ARM only):

```sh
../tachyon-ggml/fetch.sh
cargo tauri android build --apk --target aarch64 --features ondevice
```

The build downloads sherpa-onnx's Android library (1.13.8, the variant with onnxruntime linked in, 38 MB) once into `gen/android/app/libs/`, which git ignores, and checks it against the SHA-256 in `gen/android/app/build.gradle.kts`; Tachy's downloaded voices run on it. `--target aarch64` packages only its 64-bit ARM library.

`--features ondevice,tachyon` adds tachyon's runtime for the Qwen3.5 checkpoints (pure Rust, about 3.5 MB more); without it the app lists only GGUF models.

The phone agent's JavaScript engine (`rquickjs`) has no prebuilt bindings for Android, so the Android build makes them with bindgen from the NDK's headers. That needs the NDK's libclang and its sysroot with a versioned target:

```sh
export LIBCLANG_PATH=$NDK_HOME/toolchains/llvm/prebuilt/<host>/lib
export BINDGEN_EXTRA_CLANG_ARGS_aarch64_linux_android="--target=aarch64-linux-android24 --sysroot=$NDK_HOME/toolchains/llvm/prebuilt/<host>/sysroot"
```

`<host>` is the folder under `$NDK_HOME/toolchains/llvm/prebuilt/` (`darwin-x86_64` on a Mac of either kind, `linux-x86_64` on Linux); the NDK ships `libclang` there. Neither `cargo tauri` nor Gradle sets these two variables.

`--features npu` adds the Hexagon NPU of Snapdragon phones; it needs `../tachyon-ggml/hexagon.sh` (Docker) once after `fetch.sh`, and makes the APK about 5 MB larger (about 8 MB more once installed). Without either feature the app is the client alone and does not build llama.cpp.

The APK keeps its native libraries compressed (`packaging.jniLibs.useLegacyPackaging` in `gen/android/app/build.gradle.kts`), which the installer unpacks: the client with `--features ondevice,tachyon` is about 20 MB and with `npu` about 25 MB, where stored libraries made the same app 50 MB. That is below the 30 MB that IzzyOnDroid takes, and the phone keeps the unpacked libraries next to the APK, so an install takes about 70 MB. Most of the size is two libraries, sherpa-onnx's JNI library (24 MB unpacked, onnxruntime linked in; the Piper, Kokoro, GigaAM and Whisper voices run on it) and the app's own Rust library (24 MB, 31 MB with `npu`; Cargo already builds it with `opt-level = "s"`, LTO, one codegen unit and `strip`). A smaller app would need a sherpa-onnx build with only the operators the voices use.

#### Sign a build for your phone

A build without `--debug` is unsigned unless `gen/android/keystore.properties` (git ignores it, keep it out of commits) names a keystore:

```properties
storeFile=/absolute/path/to/release.keystore
storePassword=...
keyAlias=tachyon
keyPassword=...
```

`storeFile` is absolute or relative to `gen/android`; the four fields are all Gradle reads, and the passwords stay in this file only. With it, `cargo tauri android build` writes `app-universal-release.apk`, already signed, next to the unsigned name Gradle uses without it. Which key goes there decides what the phone accepts:

- **The release key**, the one CI signs releases with (`tools/release/android-cert.sha256` holds its certificate's SHA-256). A build signed with it installs over a CI release and the other way round, and keeps the app's data. Check the result with `apksigner verify --print-certs app-universal-release.apk` and compare the `certificate SHA-256 digest`.
- **A local key** for builds only you install: `keytool -genkeypair -keystore gen/android/dev.keystore -alias tachyon -keyalg RSA -keysize 2048 -validity 10000` (git ignores `*.keystore`). Use it every time.
- **The debug key** (`~/.android/debug.keystore`, alias `androiddebugkey`, password `android`) with `apksigner sign` after the build, only for a phone that already has a debug-signed install.

CI signs with build-tools 36.0.0: the release workflow installs it and exports `ANDROID_BUILD_TOOLS_VERSION`, which `tools/release/android-sign.sh` reads (without it the script takes the newest build-tools). CI's signing self-test runs on the same version.

A phone keeps the app's data (downloaded models, keys) only across updates signed by the same key, and Android refuses to update over an app with another signer. So moving a phone from a debug or local key to the release key takes one `adb uninstall me.getjump.tachyon`, which deletes the downloaded models and keys, and a fresh `adb install`; after that, `adb install -r` of every build signed with the release key keeps the data. (Uninstalling also switches the Tachy accessibility service off: turn it on again in the setup page.)

#### Version, symbols and ABIs

Tauri builds the Android app as version 1.0 (`versionCode` 1) unless the version is set: `--config '{"version": "X.Y.Z"}'` gives it that version and a `versionCode` made from it, as release builds do; a dev build left at `versionCode` 1 cannot be installed over a newer one.

A release build is stripped twice, by Cargo (`strip = true`) and by Gradle, so a native crash or ANR trace shows `(???)` for the app's own frames. For a build to debug with, set `CARGO_PROFILE_RELEASE_STRIP=none` for the `cargo tauri android build` run: the unstripped `libtachyon_desktop_lib.so` stays at `target/aarch64-linux-android/release/` (Gradle strips the copy it packs, so the APK is the same size) for `ndk-stack` and `llvm-addr2line`, and the Kotlin shrinker's `mapping.txt` for the Kotlin frames is at `gen/android/app/build/outputs/mapping/universalRelease/`. Keep both next to the APK you install; traces carry the build's id and cannot be read without them. The desktop build keeps `strip = true`.

`--target aarch64` builds for 64-bit ARM phones only; leave it out to include all four ABIs (not with `--features ondevice`: llama.cpp is built for 64-bit ARM only, and the build stops at once with a message for the other three). Tachy listens from its accessibility service, which is not a foreground service, and the app declares no microphone-type foreground service: a phone that silences the microphone of background apps silences Tachy's listening too, and Tachy then says it heard only silence. The Android project in `gen/android` is committed (it was made by `cargo tauri android init`); Gradle is capped there at `-Xmx2048m` and two workers, so a build does not take more than a few GB. `tauri.android.conf.json` points the window at `mobile.html` and sets the app id `me.getjump.tachyon`; `capabilities/mobile.json` allows the camera for the QR scanner. The desktop build does not use any of this: `cargo build` and `cargo tauri build` are unchanged.

## Settings for the mesh worker

The profile's Server settings, Mesh group holds them next to the head's; `serve` never gets these flags.

| setting | flag | default |
|---|---|---|
| Address as a worker | `--listen` | `0.0.0.0:9101` |
| Memory offered as a worker, GB (Advanced) | `--mem-gb` | three quarters of physical memory |
| Disk for received layers, GB (Advanced) | `--cache-gb` | the memory offered |
| Mesh token | `TACHYON_MESH_TOKEN` | none; a worker refuses to start without one of 16 characters or more |

The checkpoint is the profile's, as for the server, when it is on this computer; the worker starts without one too. A worker on the same port as the server's address is noted in Server settings; it cannot start while the server, or the app's listener for Start on the first request, holds that port.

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
| `src/acp_host.rs` | the Agent page's ACP host: runs an agent over stdio, permission answers, cancel, options; the server's MCP passed in `session/new` |
| `src/journal.rs` | an agent session's numbered event log that readers follow and wait on (the ACP host's and the phone agent's) |
| `src/phone_agent.rs` | the phone agent: its loop on the phone's model, tools, MCP servers, permission questions; the `/agent` calls answered on the phone |
| `src/mcp_client.rs` | MCP client over Streamable HTTP for the phone agent (both protocol eras, JSON and SSE answers) |
| `src/pet.rs` | Tachy: the bubble's messages to an agent session with the screen tools, and the session's answer, questions and progress back to the bubble |
| `src/tachy.rs` | Tachy on the computer: its window, its ACP session with the Mac's screen tools, the talk and choices it shows, reading answers aloud |
| `src/voice.rs` | Tachy's voices: the pinned catalog, downloads, the choice, and the files each voice runs with (desktop and phone) |
| `src/voice_engine.rs` | Tachy's ears and voice on the computer: microphone and speakers (cpal), speech detector, recognizer and speech (sherpa-onnx), macOS `say` |
| `src/mac_mcp.rs`, `src/mac_screen.rs` | `tachyon-desktop mac-mcp`: the Mac's screen through Accessibility as MCP tools on stdio |
| `src/repl.rs` | the phone agent's JavaScript sandbox (QuickJS): values kept between runs, workspace files, `llm()` and `finish()`, time, memory and stack limits |
| `src/device.rs` | the phone's location, battery and speech for the phone agent, through `DevicePlugin.kt` |
| `src/chat.rs` | chat streaming, chat storage |
| `src/cloud.rs` | cloud models with the user's key: providers, the key store (Keychain, Android Keystore, a private file), model lists, answers |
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
| `src/storage.rs` | disk use of models, prefix snapshots and pins |
| `src/update.rs` | release check and in-place updates |
| `src/engine.rs` | engine download: release archive, signature check, unpack |
| `src/tray.rs` | tray icon and menu |
| `src/app.rs` | commands for the UI, start preflight, poll loop |
| `src/web.rs` | the phone page's files, built in and served by the share listener |
| `src/mobile.rs` | the Android app's side: link storage, discovery, status and chat requests with the token |
| `src/local.rs` | the model on the phone: download, compute choice, loading and chat through `tachyon-ggml` (`ondevice` feature) |
| `src/work.rs` | the notification while the Android app answers: progress and load once a second, Stop |
| `src/lib.rs` | app entry: the tray app on desktop, `mobile.rs` on Android (`src/main.rs` only calls it) |
| `ui/` | the window: `tokens.css` (brand tokens), `app.css`, `app.js`; `agent-core.js` and `agent.css` (an agent session: events to transcript, tool cards, diffs, plan; shared with the phone page); `toast.js` (the one notice component, same markup and behaviour in the window and on the phone page), `chat.css`, `chat-core.js` and `composer.js` (messages, thinking, Markdown, the message box and its model button, and the DOM reconciliation that keeps a streaming reply from repainting the rest; the window and the phone page share them); `voice.js` and `voice.css` (dictation and talk on every surface: one state machine and one error path over the computer's, the phone app's and a browser's way of hearing; the window, the phone page and Tachy's panel share them, with `realtime.js` for the OpenAI call) shared with the quick prompt (`quick.html`, `quick.js`, `quick.css`) and the phone page (`mobile.html`, `mobile.css`, `mobile.js`); Tachy's window on the computer (`tachy.html`, `tachy.css`, `tachy.js`) |
| `gen/android/` | the Android Studio project (Gradle, manifest, the multicast lock in `MainActivity.kt`, the notification's foreground service in `WorkService.kt` and `WorkPlugin.kt`, the phone agent's location, battery and speech in `DevicePlugin.kt`, Tachy's accessibility service, bubble, voice and screen in `TachyService.kt`, `TachyView.kt`, `TachyVoice.kt` and `Pet.kt`, its voice conversations in `TachyTalk.kt`, the cloud keys in `Secrets.kt`) |
| `brand/` | logo sources; `brand/render.sh` renders `icons/` (needs `rsvg-convert`, and `iconutil` on macOS) |

Config is stored in the OS config directory (`me.getjump.tachyon/config.json`, mode 0600 on Unix; builds before 0.1 used `dev.tachyon.desktop`, and the app moves that folder on first start); agent profiles that need a directory go in the app data directory.
