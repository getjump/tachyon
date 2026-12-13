// Answers of the fake backend, one per Tauri command the UI invokes. One
// expression (see bridge.js). Everything is fixed data: the same run draws the
// same pages. A new command in the UI needs a line here, or the smoke test
// fails naming it; a command with no result lists its name in ACK below.
(() => {
  const GB = 1e9;
  const NOW = Math.floor(Date.now() / 1000);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  const snapshot = {
    version: "0.0.0", profile: "default", profiles: ["default", "work"], cli_found: true, cli: "/opt/tachyon/tachyon-cli", engine_installable: false,
    remote: null, on_demand: false, client_url: null, share_url: null, guard: "ok", swap_growth: 0, idle_left_s: null, lock_present: false,
    cli_build: "0123456789ab", cli_api: 1, cli_stale: null,
    downloads: [], notices: [],
    system: { mem_total: 64 * GB, mem_available: 30 * GB, server_rss: 0, swap_used: 0, server_mapped: 0, engine_supported: true },
    server: { phase: "stopped", owned: false, base_url: "http://127.0.0.1:9411", metrics: {}, model_id: "", uptime_s: null, load_s: null, detail: "", crash: null, nice_reasons: "" },
    worker: { phase: "stopped", status: {}, issues: [{ key: "--mesh-token", error: true, message: "a worker needs the head's mesh token, at least 16 characters" }], log: [], command: "tachyon-cli worker --listen 0.0.0.0:9500", cache_bytes: 0, addr: "", announced: false },
  };
  const profile = {
    values: {}, command: "tachyon-cli serve --model qwen4-35b --backend mlx --port 9411", issues: [], checkpoint: "qwen4-35b",
    plan: { summary: "Fits in memory: about 60 tok/s." }, speed: null,
  };

  // Best open models: enough rows for every verdict badge the table draws.
  const metric = (key, label, group, source) => ({ key, label, group, unit: "", source, url: "https://example.invalid/" + key });
  const board = {
    at: NOW - 3600, version: 1,
    sources: [{ name: "Fixture board", url: "https://example.invalid/board", license: "CC-BY-4.0", rows: 5, error: null }],
    machine: { mem_total: 64 * GB, backend: "mlx", disk_free: 400 * GB, workers: 0 },
    metrics: [
      metric("aa_intelligence", "Intelligence", "general", "Fixture"), metric("arena_text", "Arena", "chat", "Fixture"),
      metric("gpqa_diamond", "GPQA", "reasoning", "Fixture"), metric("swe_bench_verified", "SWE-bench", "coding", "Fixture"),
      metric("aa_coding", "Coding", "coding", "Fixture"), metric("aider_polyglot", "Aider", "coding", "Fixture"),
      metric("webdev_arena", "WebDev", "coding", "Fixture"), metric("aa_agentic", "Agentic", "agents", "Fixture"),
      metric("terminal_bench", "Terminal", "agents", "Fixture"), metric("hle", "HLE", "reasoning", "Fixture"),
      metric("aime", "AIME", "reasoning", "Fixture"), metric("math_level_5", "MATH-5", "reasoning", "Fixture"),
      metric("livebench", "LiveBench", "reasoning", "Fixture"),
    ],
    models: [
      ["qwen4-35b", "org/qwen4-35b", "Qwen4 35B A3B", "Fixture Org", 35, 3, 71, 1290, 84, 62, { state: "runs", family: "qwen4", size_gb: 19.2, tip: "Fits in memory." }],
      ["big-moe", "org/big-moe", "Big MoE 400B", "Fixture Org", 400, 30, 79, 1350, 88, 70, { state: "too_big", size_gb: 210, disk: false, disk_need_gb: 210, disk_free_gb: 150, phone_min_gb: 0, tip: "Needs 210 GB." }],
      ["zaya-8b", "org/zaya-8b", "Zaya 8B", "Fixture Org", 8, null, 55, 1180, 64, 40, { state: "runs_ssd", family: "zaya", size_gb: 5, resident_pct: 60, speed: "about 20 tok/s", tip: "Experts stream from the SSD." }],
      ["odd-arch", "org/odd-arch", "Odd Arch 30B", "Other Org", 30, null, 60, 1200, 70, 50, { state: "unsupported", tip: "Architecture not served." }],
      ["no-repo", null, "Closed-name 70B", "Other Org", null, null, 58, null, 66, null, { state: "unknown", tip: "No repository to check." }],
    ].map(([key, hf, name, org, params_b, active_b, aa, arena, gpqa, swe, verdict]) => ({
      key, hf, name, org, params_b, active_b, context: 131072, license: "apache-2.0",
      scores: Object.fromEntries(Object.entries({ aa_intelligence: aa, arena_text: arena, gpqa_diamond: gpqa, swe_bench_verified: swe }).filter(([, v]) => v != null)),
      weights: hf ? { public: true, archs: [], params: params_b ? params_b * 1e9 : null, mlx4: verdict.state === "runs" ? { repo: "org/qwen4-35b-4bit", bytes: 19.2e9 } : null } : null,
      verdict,
    })),
  };

  const ANSWER = "Here is a quick way to **reverse a list** in Python:\n\n```python\nitems = [1, 2, 3]\nitems.reverse()\nprint(items)  # [3, 2, 1]\n```\n\n- `reverse()` works in place\n- `reversed()` returns an iterator\n- slicing `items[::-1]` makes a copy\n\nPick slicing when you need the original intact.";
  const THINK = "The user wants list reversal. Mention reverse, reversed and slicing.";

  // Commands whose result the UI ignores.
  const ACK = ["open_url", "reveal", "notice_dismiss", "quick_hide", "open_page", "clipboard_set", "chats_store", "tachy_ready", "tachy_layout"];

  const fixtures = {
    snapshot: () => snapshot,
    logs: () => ({ lines: [{ t: NOW, stream: "out", text: "fixture log line" }], next: 1 }),
    prefs_get: () => ({ chat_save: false, agent_cwd: "", terminal: "", binary: "", binary_resolved: "/opt/tachyon/tachyon-cli", config_path: "/cfg/config.json", idle_stop_min: 0, memory_guard: "warn", models_dir: "", models_dir_resolved: "/models", hf_token_source: "", hf_token_set: false, hf_endpoint: "", remote_url: "", remote_token_set: false, quick_shortcut: "", launch_at_login: false, start_server_on_launch: false, on_demand: false, stop_on_quit: true }),
    profile_get: () => profile,
    profile_check: () => profile,
    schema: () => [
      { key: "--model", label: "Checkpoint", group: "Model", type: "path", help: "Folder of the weights.", default: "", backends: ["mlx"], advanced: false },
      { key: "--backend", label: "Backend", group: "Model", type: "choice", options: ["mlx", "cpu"], default: "mlx", help: "Which engine runs the model.", backends: ["mlx", "cpu"], advanced: false },
      { key: "--mesh-token", label: "Mesh token", group: "Mesh", type: "secret", help: "Shared secret of the mesh.", default: "", backends: ["mlx"], advanced: false, worker: true },
    ],
    models: () => [
      { id: "a", name: "Qwen4 35B", repo: "org/qwen4-35b", status: "ready", kind: "checkpoint", supported: true, in_use: true, builtin: true, size_gb: 19, on_disk: 19e9, path: "/models/qwen4", description: "Main model", download: null, found: [] },
      { id: "b", name: "Zaya 8B", repo: "org/zaya-8b", status: "missing", kind: "checkpoint", supported: true, in_use: false, builtin: false, size_gb: 5, on_disk: 0, path: "/models/zaya", description: "", download: null, found: [] },
      { id: "c", name: "DFlash draft", repo: "org/draft", status: "partial", kind: "dflash", supported: true, in_use: false, builtin: false, size_gb: 1, on_disk: 3e8, path: "/models/draft", description: "", download: { phase: "downloading", done: 3e8, total: 1e9, bps: 5e6, eta_s: 120, files_done: 1, files_total: 4, current: "model.safetensors" }, found: [] },
    ],
    caches_scan: () => [],
    storage_get: () => ({ low: false, models_free: 400 * GB, models: [{ name: "Qwen4 35B", bytes: 19 * GB }], prefix: { name: "Prefix cache", bytes: 0, path: "/cache/prefix" }, pins: [], pins_total: 0, pins_dir: "/cache/pins", app: { name: "App data", bytes: 1e6, path: "/data" } }),
    board_get: () => board,
    // The lazy quant lookup of a served row: the same row with the found
    // 4-bit MLX build and GGUF filled in.
    board_quants: ({ repo }) => {
      const m = board.models.find((x) => x.hf === repo);
      return { ...m, weights: { ...m.weights, quants_checked: true, mlx4: { repo: `${repo}-4bit`, bytes: 19.2e9 }, gguf4: { repo: `${repo}-GGUF`, file: "model-Q4_0.gguf", bytes: 18.9e9 } } };
    },
    clients_get: () => [{ name: "laptop", stats: { requests: 12, prompt_tokens: 3400, cached_tokens: 1200, output_tokens: 800, ttft_ms: 210 }, last_used: NOW - 60, token: "fixture", pinned: false, can_pin: false }],
    history_get: () => Array.from({ length: 30 }, (_, i) => ({ t: NOW - (30 - i) * 10, used: (20 + i * 0.2) * GB, swap: 0 })),
    bench_history: () => [],
    agents_list: () => [{ id: "omp", name: "omp", wire: "openai", binary: "omp", installed: true, launch: true, note: "A terminal coding agent.", snippets: [{ title: "Env", text: "export X=1" }] }],
    tern_state: () => null,
    connect_list: () => [{ id: "omp", connected: false, stale: false, file: "/cfg/omp.json", blocked: null }],
    terminals: () => ({ terminals: [], auto: null }),
    chats_load: () => [],
    cloud_state: () => ({ providers: [], place: "fixture", talk: { ready: false } }),
    voice_state: () => ({ voices: [] }),
    share_get: () => ({ on: false }),
    screen_access: () => ({ accessibility: false, screen: true }),
    acp_agents: () => ({ agents: [{ id: "omp", name: "omp" }], missing: [], cwd: "/work" }),
    acp_sessions: () => [],
    builtin_choices: () => [],
    engine_get: () => ({ version: "0.0.0", target: "aarch64-apple-darwin", available: true, cli: "/opt/tachyon/tachyon-cli", managed: null, managed_version: null, progress: { phase: "idle", done: 0, total: 0, error: null } }),
    update_check: () => null,
    mesh_discover: () => [],
    share_discover: () => [],

    // The model's answer arrives as a stream: reasoning words, then the answer.
    chat_send: async ({ onEvent }) => {
      for (const w of THINK.split(" ")) { onEvent.send({ kind: "delta", content: "", reasoning: `${w} ` }); await sleep(8); }
      for (let i = 0; i < ANSWER.length; i += 4) { onEvent.send({ kind: "delta", content: ANSWER.slice(i, i + 4), reasoning: "" }); await sleep(8); }
      onEvent.send({ kind: "done", tokens: 120, ms: 3100, ttft_ms: 210, tps: 41.2 });
    },
    chat_stop: null,
  };
  for (const name of ACK) fixtures[name] = null;
  return fixtures;
})()
